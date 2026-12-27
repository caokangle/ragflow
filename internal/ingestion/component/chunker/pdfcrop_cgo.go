//go:build cgo

//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

// Package chunker — on-demand PDF section cropping.
//
// When the upstream Parser forwards storage references (doc_id / bucket /
// path) for a PDF, the chunker re-acquires the source bytes and crops
// image/table sections on demand, instead of carrying the rendered images
// (or the raw binary) across the component boundary. This matches the
// pipeline, where pdf_parser.crop() runs at tokenize time, and keeps
// peak memory bounded to one page render per cropped section.
package chunker

import (
	"context"
	"encoding/base64"
	"image"
	"sync"
	"sync/atomic"

	"go.uber.org/zap"

	agentruntime "ragflow/internal/agent/runtime"
	"ragflow/internal/common"
	deepdocpdf "ragflow/internal/deepdoc/parser/pdf"
	"ragflow/internal/deepdoc/parser/pdf/util"
	deepdoctype "ragflow/internal/deepdoc/parser/type"
	"ragflow/internal/ingestion/component"
	"ragflow/internal/ingestion/component/progress"
	"ragflow/internal/ingestion/component/schema"
	"ragflow/internal/utility"

	"gorm.io/gorm"
)

// newPDFEngineFromUpstream re-acquires the source PDF from storage using the
// same resolution the Parser uses, then opens a native engine. It returns
// (nil, nil) when no storage reference is present or the bytes are not a PDF,
// so callers can treat a nil engine as "no cropping".
func newPDFEngineFromUpstream(ctx context.Context, db *gorm.DB, up schema.ChunkerFromUpstream) (deepdoctype.PDFEngine, error) {
	var data []byte
	var err error
	switch {
	case up.Bucket != "" && up.Path != "":
		data, err = component.FetchBinary(ctx, up.Bucket, up.Path)
	case up.DocID != "":
		var ref *component.DocumentStorageRef
		ref, err = component.ResolveDocumentStorage(ctx, db, up.DocID)
		if err == nil && ref != nil {
			data, err = component.FetchBinary(ctx, ref.Bucket, ref.Path)
		}
	default:
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	// Only PDFs can be cropped. Guard against other binary types so a
	// non-PDF pipeline that happens to forward doc_id stays a no-op.
	if len(data) < 5 || string(data[:5]) != "%PDF-" {
		return nil, nil
	}
	return deepdocpdf.NewEngine(data)
}

// cropJob is one chunk's crop + PNG-encode work.
type cropJob func(context.Context)

const (
	cropPoolQueueFactor  = 4
	maxChunkPreviewPages = 5
)

var (
	cropPoolOnce sync.Once
	cropPool     *utility.WorkerPool[cropJob, struct{}]
)

// cropWorkerPool returns the process-wide crop worker pool. Concurrent
// documents share this pool, so crop concurrency is capped globally instead of
// per cropImageChunks call. It is created lazily so its default size sees the
// page concurrency registered at server start (pdf.SetPageConcurrency); package
// initialization would freeze the pre-config default.
func cropWorkerPool() *utility.WorkerPool[cropJob, struct{}] {
	cropPoolOnce.Do(func() {
		n := cropConcurrency()
		cropPool = utility.NewWorkerPool[cropJob, struct{}](
			n, n*cropPoolQueueFactor,
			func(ctx context.Context, job cropJob) (struct{}, error) {
				job(ctx)
				return struct{}{}, nil
			},
		)
	})
	return cropPool
}

// cropConcurrency returns the process-wide crop worker count. The CGO pdfium
// render is serialized by pdfsync.Mu inside the engine, so raising this mostly
// parallelises the pure-Go crop + PNG-encode path (CropSectionImage ->
// image/png), which was the dominant cost in the serial loop. Crop reuses the
// existing process-wide PDF page budget (pdf.SetPageConcurrency, resolved from
// CLI > env > config), so there is one source of truth for PDF concurrency.
func cropConcurrency() int {
	if n := deepdocpdf.PageConcurrency(); n > 0 {
		return n
	}
	return 1
}

// cropImageChunks crops image/table chunks and renders text previews (for
// text chunks that carry PDF positions, mirroring
// restore_pdf_text_previews). Each spanned page is rendered at most once and
// cached; the cache is shared across chunks so two chunks on the same page
// reuse one render.
//
// Concurrency: the per-chunk crop + PNG-encode (the dominant CPU cost,
// CropSectionImage -> image/png) is dispatched to the process-wide crop worker
// pool. The pdfium CGO render is serialized by pdfsync.Mu inside the engine, so
// concurrent renders are safe — only the Go-side encode runs in parallel.
func cropImageChunks(ctx context.Context, engine deepdoctype.PDFEngine, chunks []schema.ChunkDoc) []schema.ChunkDoc {
	if engine == nil || !hasCropCandidates(chunks) {
		return chunks
	}

	out := make([]schema.ChunkDoc, len(chunks))
	var candidateIndices []int
	for i := range chunks {
		ck := chunks[i]
		out[i] = ck
		if !chunkNeedsCropWork(ck) {
			continue
		}
		candidateIndices = append(candidateIndices, i)
	}
	if len(candidateIndices) == 0 {
		return out
	}

	// cache bounds peak memory (reference counting + LRU, see lruPageCache)
	// so a thousands-of-pages PDF no longer spills every rendered page into
	// RAM. This replaces the serial code's sliding-window eviction, which
	// relied on in-order processing and is unsafe under fan-out. render is
	// called outside the lock; the warning on failure is logged here so the
	// cache stays render-agnostic and unit-testable.
	cache := newLRUPageCache(pageCacheLimit(), pageCacheBytes())
	render := func(pn int) (image.Image, bool) {
		img, rerr := deepdocpdf.RenderPageToImage(engine, pn)
		if rerr != nil || img == nil {
			common.Warn("cropImageChunks: render failed, skipping page",
				zap.Int("page", pn), zap.Error(rerr))
			return nil, false
		}
		return img, true
	}

	total := int64(len(candidateIndices))
	// Establish the crop unit up front so the progress snapshot has an Active
	// position while the (potentially slow) render/upload loop runs. One counter
	// drives both the fraction and detail channels; a cancelled run reports none.
	var cropCounter *progress.Counter
	if ctx.Err() == nil {
		cropCounter = progress.NewCounter(ctx, progress.UnitImageCrop, uint32(total), progress.Window{Span: 1})
	}
	var settled atomic.Int64
	pool := cropWorkerPool()
	futs := make([]utility.WorkerPoolFuture[cropJob, struct{}], 0, len(candidateIndices))
	for _, idx := range candidateIndices {
		if ctx.Err() != nil {
			break
		}
		chunkIdx := idx
		fut, err := pool.Submit(ctx, func(jobCtx context.Context) {
			if jobCtx.Err() != nil {
				return
			}
			defer func() {
				if jobCtx.Err() == nil {
					done := settled.Add(1)
					if cropCounter != nil {
						cropCounter.Report(uint32(done), uint32(total))
					}
				}
			}()

			ck := out[chunkIdx]
			chunkType := cropChunkType(ck)
			var matrix [][]any
			if chunkType == "text" {
				matrix = mergePositionMatrix(ck.PDFPositions, ck.Positions)
			} else {
				raw := cropPositionMatrix(ck)
				matrix, _ = decodePositionRows(raw)
			}
			if len(matrix) == 0 {
				return
			}
			positions := limitCropPositions(util.PositionsFromMatrix(matrix), maxChunkPreviewPages)
			if len(positions) == 0 {
				return
			}

			img := cropChunkPreview(cache, render, chunkType, positions)
			if img == "" {
				return
			}
			out[chunkIdx].Image = "data:image/png;base64," + img

			// Stream the freshly cropped preview to object storage and drop
			// the in-memory base64 immediately, instead of carrying every
			// chunk's image until the later batch upload pass
			// (imageUploadDecorator). The batch pass is idempotent: it skips
			// any chunk whose img_id is already set, so an upload that fails
			// here simply falls through to that retry path.
			if kbID, docID := resolveImageUploadContext(jobCtx, nil); kbID != "" {
				if rawBytes, derr := base64.StdEncoding.DecodeString(img); derr == nil {
					// Key the streamed upload under the chunk's canonical id,
					// so the MinIO object is stored under exactly the key the
					// decorator (imageUploadDecorator) later exposes as
					// ck["id"] and the persist/retrieval path looks it up by.
					// Preserve a pre-stamped position-only media id; otherwise
					// derive it from canonical text (folded media context and
					// stripped position tags), matching the decorator's text.
					chunkID := canonicalChunkID(docID, out[chunkIdx])
					if imgID, uerr := uploadOneImage(jobCtx, ChunkImageUploader, kbID, chunkID, rawBytes); uerr == nil {
						out[chunkIdx].ImgID = imgID
						out[chunkIdx].Image = ""
						out[chunkIdx].ID = chunkID
					} else {
						// Note: the document text is intentionally NOT logged
						// here (CWE-532). The upload is retried at the persist
						// stage, so the error is enough to diagnose.
						common.Warn("cropImageChunks: preview upload failed; will retry at persist stage",
							zap.Error(uerr))
					}
				}
			}
		})
		if err != nil {
			break
		}
		futs = append(futs, fut)
	}
	for _, fut := range futs {
		// Wait with a non-canceled context: a canceled job is skipped by the
		// pool, but an already-running job must finish before out is returned.
		res, _ := fut.Wait(context.Background())
		if res.Err != nil && ctx.Err() == nil {
			common.Warn("cropImageChunks: crop worker failed", zap.Error(res.Err))
		}
	}
	if ctx.Err() == nil {
		agentruntime.ReportComponentFraction(ctx, 1.0)
	}
	return out
}

// cropChunkPreview crops the preview of one chunk from the pages its positions
// span and returns it PNG-encoded in base64, or "" when no page resolved.
// The pages are released when cropping ends, even if it panics: the crop pool
// recovers the panic, and a page left referenced would stay pinned in cache.
func cropChunkPreview(cache *lruPageCache, render func(int) (image.Image, bool), chunkType string, positions []deepdoctype.Position) string {
	pages := make(map[int]image.Image, len(positions))
	defer func() {
		for pn := range pages {
			cache.Release(pn)
		}
	}()
	for _, pos := range positions {
		for _, pn := range pos.PageNumbers {
			if _, ok := pages[pn]; ok {
				continue
			}
			if img, ok := cache.Acquire(render, pn); ok {
				pages[pn] = img
			}
		}
	}
	// Proceed whenever at least one spanned page resolved to an image —
	// freshly rendered or served from the page cache.
	if len(pages) == 0 {
		return ""
	}
	if chunkType == "text" {
		return util.CropTextSectionPositions(positions, pages, deepdoctype.DlaScale)
	}
	// Media previews are clean position-only crops ( cropout): no 120pt
	// context bands, no edge dimming. The text path above is the only one that
	// keeps context.
	return util.CropMediaSectionPositions(positions, pages, deepdoctype.DlaScale)
}

// needsCrop reports whether a chunk should be cropped to a page-region
// preview from its PDF positions. Image and table chunks get their media region
// cropped; text chunks crop only when RAGFLOW_PDF_CROP_TEXT_CHUNKS is enabled.
// A pre-existing Image is never re-cropped — cropImageChunks honors that
// separately.
func needsCrop(ck schema.ChunkDoc) bool {
	return shouldCropChunk(ck)
}

// hasCropRegion reports whether the chunk carries a position with a
// positive-area box.
func hasCropRegion(ck schema.ChunkDoc) bool {
	return hasCropPositionRegion(ck)
}

// limitCropPositions keeps only valid positive-area crop boxes and caps the
// preview to at most maxPages distinct pages so multi-page chunks never pin an
// entire long document in lruPageCache or stitch an unbounded image.
func limitCropPositions(positions []deepdoctype.Position, maxPages int) []deepdoctype.Position {
	if len(positions) == 0 {
		return nil
	}
	seen := make(map[int]struct{}, max(0, maxPages))
	out := make([]deepdoctype.Position, 0, len(positions))
	for _, pos := range positions {
		if !(pos.Right > pos.Left && pos.Bottom > pos.Top) {
			continue
		}
		validPages := make([]int, 0, len(pos.PageNumbers))
		for _, pn := range pos.PageNumbers {
			if pn >= 0 {
				validPages = append(validPages, pn)
			}
		}
		if len(validPages) == 0 {
			continue
		}
		if maxPages <= 0 {
			pos.PageNumbers = validPages
			out = append(out, pos)
			continue
		}
		kept := make([]int, 0, len(validPages))
		for _, pn := range validPages {
			if _, exists := seen[pn]; !exists {
				if len(seen) >= maxPages {
					continue
				}
				seen[pn] = struct{}{}
			}
			kept = append(kept, pn)
		}
		if len(kept) == 0 {
			continue
		}
		pos.PageNumbers = kept
		out = append(out, pos)
	}
	return out
}
