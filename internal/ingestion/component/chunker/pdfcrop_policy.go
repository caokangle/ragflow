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

package chunker

import (
	"context"
	"encoding/json"
	"os"
	"strings"

	"go.uber.org/zap"
	"gorm.io/gorm"

	"ragflow/internal/common"
	deepdoctype "ragflow/internal/deepdoc/parser/type"
	"ragflow/internal/ingestion/component/schema"
	"ragflow/internal/parser/parser"
)

// cropTextChunksEnabled reports whether plain "text" chunks with PDF positions
// should render and upload cropped PNG previews. Defaults to false so large
// electronic PDFs do not download, lock pdfium, and upload thousands of text
// preview PNGs; enabled when RAGFLOW_PDF_CROP_TEXT_CHUNKS is "1", "true", or
// "yes" (case-insensitive). Image and table chunks always crop when they carry
// a valid PDF region.
func cropTextChunksEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("RAGFLOW_PDF_CROP_TEXT_CHUNKS"))) {
	case "1", "true", "yes":
		return true
	default:
		return false
	}
}

// shouldCropChunk reports whether a chunk's content type and geometry qualify
// for PDF preview cropping under the active RAGFLOW_PDF_CROP_TEXT_CHUNKS
// setting. Image and table chunks always qualify when they carry a positive-area
// crop region; plain text chunks qualify only when RAGFLOW_PDF_CROP_TEXT_CHUNKS
// is explicitly enabled.
func shouldCropChunk(ck schema.ChunkDoc) bool {
	switch cropChunkType(ck) {
	case "image", "table":
		return hasCropPositionRegion(ck)
	case "text":
		return cropTextChunksEnabled() && hasCropPositionRegion(ck)
	default:
		return false
	}
}

// chunkNeedsCropWork reports whether cropImageChunks would actually render and
// crop ck (skipping already-imaged chunks, unretrievable empty-text media
// chunks, and chunks without positive-area crop geometry).
func chunkNeedsCropWork(ck schema.ChunkDoc) bool {
	if !shouldCropChunk(ck) || ck.Image != "" {
		return false
	}
	if isMediaChunk(ck) && canonicalChunkText(ck) == "" {
		return false
	}
	return len(cropPositionMatrix(ck)) > 0
}

// hasCropCandidates reports whether at least one chunk in chunks requires
// PDF preview cropping. Callers use this to short-circuit before fetching the
// source PDF from object storage or opening a native PDF engine.
func hasCropCandidates(chunks []schema.ChunkDoc) bool {
	for i := range chunks {
		if chunkNeedsCropWork(chunks[i]) {
			return true
		}
	}
	return false
}

// cropPositionMatrix selects _pdf_positions when it contains a positive-area
// box, otherwise positions. Inspect every row so a page-only first row does
// not hide a crop region in a later row. Return nil if neither has a region.
func cropPositionMatrix(ck schema.ChunkDoc) json.RawMessage {
	for _, raw := range []json.RawMessage{ck.PDFPositions, ck.Positions} {
		for _, row := range parser.PDFPositionRowsFromJSON(raw) {
			if row[2] > row[1] && row[4] > row[3] {
				return raw
			}
		}
	}
	return nil
}

// hasCropPositionRegion reports whether the chunk carries a position with a
// positive-area box. A page-only position (page number, no geometry) carries
// page identity for the indexer but no region, so it must not trigger a crop.
func hasCropPositionRegion(ck schema.ChunkDoc) bool {
	return len(cropPositionMatrix(ck)) > 0
}

// cropChunkType returns the content type that selects the crop. Callers must
// pass normalized chunks: General/Token clear structural layout before
// cropping, so passing raw parser items would lose their block-kind
// distinction here.
func cropChunkType(ck schema.ChunkDoc) string {
	return itemDocType(ck)
}

// cropChunksWithOpener short-circuits before opening the PDF engine (and before
// fetching the PDF binary from object storage) whenever no chunk needs cropping.
func cropChunksWithOpener(
	ctx context.Context,
	chunks []schema.ChunkDoc,
	open func() (deepdoctype.PDFEngine, error),
	crop func(context.Context, deepdoctype.PDFEngine, []schema.ChunkDoc) []schema.ChunkDoc,
	caller string,
) []schema.ChunkDoc {
	if !hasCropCandidates(chunks) {
		return chunks
	}
	engine, err := open()
	if err != nil {
		common.Warn(caller+": could not open PDF for on-demand cropping", zap.Error(err))
	}
	if engine == nil {
		return chunks
	}
	defer engine.Close()
	return crop(ctx, engine, chunks)
}

// cropImageChunksFromUpstream crops PDF preview images only when at least one
// chunk actually needs cropping, avoiding both the storage fetch and PDFium
// document open for text-only PDFs.
func cropImageChunksFromUpstream(
	ctx context.Context,
	db *gorm.DB,
	upstream schema.ChunkerFromUpstream,
	chunks []schema.ChunkDoc,
	caller string,
) []schema.ChunkDoc {
	return cropChunksWithOpener(
		ctx,
		chunks,
		func() (deepdoctype.PDFEngine, error) {
			return newPDFEngineFromUpstream(ctx, db, upstream)
		},
		cropImageChunks,
		caller,
	)
}

// cropTitleChunksFromUpstream is the Title/Group/Hierarchy counterpart of
// cropImageChunksFromUpstream: when no chunk needs cropping, it normalizes
// structural layout fields and returns without fetching or opening the PDF.
func cropTitleChunksFromUpstream(
	ctx context.Context,
	db *gorm.DB,
	upstream schema.ChunkerFromUpstream,
	chunks []map[string]any,
	caller string,
) []map[string]any {
	if len(chunks) == 0 {
		return chunks
	}
	docs, _, err := schema.ChunkDocsFromAny(chunks)
	if err != nil || len(docs) == 0 || !hasCropCandidates(docs) {
		normalizeTitleChunkMaps(chunks)
		return chunks
	}
	engine, eErr := newPDFEngineFromUpstream(ctx, db, upstream)
	if eErr != nil {
		common.Warn(caller+": could not open PDF for on-demand cropping", zap.Error(eErr))
	}
	if engine == nil {
		normalizeTitleChunkMaps(chunks)
		return chunks
	}
	defer engine.Close()
	return cropTitleChunks(ctx, engine, chunks)
}
