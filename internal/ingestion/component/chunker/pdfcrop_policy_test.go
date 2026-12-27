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
	"sync/atomic"
	"testing"

	deepdoctype "ragflow/internal/deepdoc/parser/type"
	"ragflow/internal/ingestion/component/schema"
)

type stubCropPolicyEngine struct {
	deepdoctype.PDFEngine
	closed atomic.Int32
}

func (s *stubCropPolicyEngine) Close() error { s.closed.Add(1); return nil }

func cropPolicyPosJSON(t *testing.T, rows ...[]float64) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(rows)
	if err != nil {
		t.Fatalf("marshal positions: %v", err)
	}
	return b
}

func TestCropTextChunksEnabled_EnvValues(t *testing.T) {
	cases := []struct {
		env  string
		want bool
	}{
		{"", false},
		{"0", false},
		{"false", false},
		{"FALSE", false},
		{"no", false},
		{"invalid", false},
		{"1", true},
		{"true", true},
		{"TRUE", true},
		{"yes", true},
		{" Yes ", true},
	}
	for _, tc := range cases {
		t.Run("env_"+tc.env, func(t *testing.T) {
			t.Setenv("RAGFLOW_PDF_CROP_TEXT_CHUNKS", tc.env)
			if got := cropTextChunksEnabled(); got != tc.want {
				t.Fatalf("cropTextChunksEnabled(%q) = %v, want %v", tc.env, got, tc.want)
			}
		})
	}
}

func TestShouldCropChunk_DefaultSkipsTextAndKeepsTableImage(t *testing.T) {
	pos := cropPolicyPosJSON(t, []float64{1, 10, 100, 10, 100})
	textChunk := schema.ChunkDoc{Text: "plain body", DocType: "text", PDFPositions: pos}
	implicitTextChunk := schema.ChunkDoc{Text: "implicit text", PDFPositions: pos}
	tableChunk := schema.ChunkDoc{Text: "<table><tr><td>a</td></tr></table>", DocType: "table", PDFPositions: pos}
	imageChunk := schema.ChunkDoc{Text: "figure caption", DocType: "image", PDFPositions: pos}

	t.Run("default false skips text chunks", func(t *testing.T) {
		t.Setenv("RAGFLOW_PDF_CROP_TEXT_CHUNKS", "")
		if shouldCropChunk(textChunk) {
			t.Fatal("expected text chunk to be skipped by default")
		}
		if shouldCropChunk(implicitTextChunk) {
			t.Fatal("expected implicit text chunk to be skipped by default")
		}
		if !shouldCropChunk(tableChunk) {
			t.Fatal("expected table chunk to require crop by default")
		}
		if !shouldCropChunk(imageChunk) {
			t.Fatal("expected image chunk to require crop by default")
		}
	})

	t.Run("explicit true restores text chunk cropping", func(t *testing.T) {
		t.Setenv("RAGFLOW_PDF_CROP_TEXT_CHUNKS", "true")
		if !shouldCropChunk(textChunk) {
			t.Fatal("expected text chunk to crop when RAGFLOW_PDF_CROP_TEXT_CHUNKS=true")
		}
		if !shouldCropChunk(implicitTextChunk) {
			t.Fatal("expected implicit text chunk to crop when RAGFLOW_PDF_CROP_TEXT_CHUNKS=true")
		}
		if !shouldCropChunk(tableChunk) || !shouldCropChunk(imageChunk) {
			t.Fatal("expected table and image chunks to keep cropping when RAGFLOW_PDF_CROP_TEXT_CHUNKS=true")
		}
	})
}

func TestCropChunksWithOpener_ShortCircuitsAllTextWithoutDownload(t *testing.T) {
	pos := cropPolicyPosJSON(t, []float64{1, 10, 100, 10, 100})
	textOnly := []schema.ChunkDoc{
		{Text: "chunk 1", DocType: "text", PDFPositions: pos, Positions: pos},
		{Text: "chunk 2", DocType: "text", PDFPositions: pos, Positions: pos},
	}

	t.Run("default false short-circuits without opening PDF engine", func(t *testing.T) {
		t.Setenv("RAGFLOW_PDF_CROP_TEXT_CHUNKS", "")
		var openCalls, cropCalls atomic.Int32
		out := cropChunksWithOpener(
			context.Background(),
			textOnly,
			func() (deepdoctype.PDFEngine, error) {
				openCalls.Add(1)
				return &stubCropPolicyEngine{}, nil
			},
			func(_ context.Context, _ deepdoctype.PDFEngine, chunks []schema.ChunkDoc) []schema.ChunkDoc {
				cropCalls.Add(1)
				return chunks
			},
			"test",
		)
		if openCalls.Load() != 0 {
			t.Fatalf("openCalls = %d, want 0 for all-text PDF when text cropping is disabled", openCalls.Load())
		}
		if cropCalls.Load() != 0 {
			t.Fatalf("cropCalls = %d, want 0", cropCalls.Load())
		}
		if len(out) != 2 || len(out[0].PDFPositions) == 0 || len(out[0].Positions) == 0 || out[0].Text != "chunk 1" {
			t.Fatalf("text chunks must preserve text and coordinates intact: %+v", out)
		}
	})

	t.Run("mixed document with table opens PDF engine", func(t *testing.T) {
		t.Setenv("RAGFLOW_PDF_CROP_TEXT_CHUNKS", "")
		mixed := []schema.ChunkDoc{
			textOnly[0],
			{Text: "<table><tr><td>v</td></tr></table>", DocType: "table", PDFPositions: pos},
		}
		eng := &stubCropPolicyEngine{}
		var openCalls, cropCalls atomic.Int32
		_ = cropChunksWithOpener(
			context.Background(),
			mixed,
			func() (deepdoctype.PDFEngine, error) {
				openCalls.Add(1)
				return eng, nil
			},
			func(_ context.Context, _ deepdoctype.PDFEngine, chunks []schema.ChunkDoc) []schema.ChunkDoc {
				cropCalls.Add(1)
				return chunks
			},
			"test",
		)
		if openCalls.Load() != 1 || cropCalls.Load() != 1 || eng.closed.Load() != 1 {
			t.Fatalf("open=%d crop=%d closed=%d, want 1/1/1", openCalls.Load(), cropCalls.Load(), eng.closed.Load())
		}
	})

	t.Run("explicit true opens PDF engine for text-only document", func(t *testing.T) {
		t.Setenv("RAGFLOW_PDF_CROP_TEXT_CHUNKS", "true")
		eng := &stubCropPolicyEngine{}
		var openCalls, cropCalls atomic.Int32
		_ = cropChunksWithOpener(
			context.Background(),
			textOnly,
			func() (deepdoctype.PDFEngine, error) {
				openCalls.Add(1)
				return eng, nil
			},
			func(_ context.Context, _ deepdoctype.PDFEngine, chunks []schema.ChunkDoc) []schema.ChunkDoc {
				cropCalls.Add(1)
				return chunks
			},
			"test",
		)
		if openCalls.Load() != 1 || cropCalls.Load() != 1 || eng.closed.Load() != 1 {
			t.Fatalf("open=%d crop=%d closed=%d, want 1/1/1", openCalls.Load(), cropCalls.Load(), eng.closed.Load())
		}
	})
}
