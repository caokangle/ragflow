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

package component

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"ragflow/internal/ingestion/component/schema"
)

type concurrentRecordingEmbedder struct {
	batchSize        int
	delay            time.Duration
	failOnText       string
	cancelOnFirst    context.CancelFunc
	cancelAfterCalls int32
	callCount        atomic.Int32
	mu               sync.Mutex
	calls            [][]string
	inFlight         atomic.Int32
	maxInFlight      atomic.Int32
}

func (e *concurrentRecordingEmbedder) MaxTokens() int { return 8192 }
func (e *concurrentRecordingEmbedder) BatchSize() int {
	if e.batchSize > 0 {
		return e.batchSize
	}
	return 64
}

func (e *concurrentRecordingEmbedder) Encode(ctx context.Context, texts []string) ([]EmbeddingResult, error) {
	callNum := e.callCount.Add(1)
	cur := e.inFlight.Add(1)
	for {
		prev := e.maxInFlight.Load()
		if cur <= prev || e.maxInFlight.CompareAndSwap(prev, cur) {
			break
		}
	}
	defer e.inFlight.Add(-1)

	if e.cancelOnFirst != nil {
		threshold := e.cancelAfterCalls
		if threshold <= 0 {
			threshold = 1
		}
		if callNum >= threshold {
			e.cancelOnFirst()
		}
	}

	if e.delay > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(e.delay):
		}
	}

	e.mu.Lock()
	e.calls = append(e.calls, append([]string(nil), texts...))
	e.mu.Unlock()

	out := make([]EmbeddingResult, len(texts))
	for i, text := range texts {
		if e.failOnText != "" && text == e.failOnText {
			return nil, errors.New("boom on " + text)
		}
		sum := 0.0
		for _, r := range text {
			sum += float64(r)
		}
		out[i] = EmbeddingResult{
			Vector:     []float64{sum, float64(len(text))},
			TokenCount: len(text),
		}
	}
	return out, nil
}

func TestTokenizer_EncodesAllRowsIncludingCompileKwdWithTitleBlendingAndSingleBatch(t *testing.T) {
	t.Setenv("TOKENIZER_EMBEDDING_CONCURRENCY", "2")
	emb := &concurrentRecordingEmbedder{batchSize: 64}
	c, err := NewTokenizerComponentWithResolver(map[string]any{
		"search_method":        []any{"embedding"},
		"filename_embd_weight": 0.1,
	}, func(_ context.Context, _, _ string) (Embedder, string, error) {
		return emb, "emb-test", nil
	})
	if err != nil {
		t.Fatalf("NewTokenizerComponentWithResolver: %v", err)
	}

	compilerVec := []float64{42.5, -7.25}
	graphText := `{"name":"Alice","description":"Engineer"}`
	out, err := c.Invoke(context.Background(), nil, map[string]any{
		"name":  "report.pdf",
		"kb_id": "kb-1",
		"chunks": []map[string]any{
			{"id": "c1", "text": "source one"},
			{"id": "g1", "text": graphText, "compile_kwd": "graph", "q_2_vec": compilerVec},
			{"id": "c2", "text": "source two"},
		},
	})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	// 1 separate title call + 1 content batch covering all 3 chunks (including compile_kwd row).
	if len(emb.calls) != 2 {
		t.Fatalf("Encode calls = %d, want 2 (1 title + 1 content batch): %#v", len(emb.calls), emb.calls)
	}
	if len(emb.calls[0]) != 1 || emb.calls[0][0] != "report.pdf" {
		t.Fatalf("title call inputs = %#v, want [report.pdf]", emb.calls[0])
	}
	wantInputs := []string{"source one", graphText, "source two"}
	if len(emb.calls[1]) != len(wantInputs) {
		t.Fatalf("content batch inputs = %#v, want %#v", emb.calls[1], wantInputs)
	}
	for i := range wantInputs {
		if emb.calls[1][i] != wantInputs[i] {
			t.Fatalf("content batch input[%d] = %q, want %q", i, emb.calls[1][i], wantInputs[i])
		}
	}

	chunks, ok := schema.ChunkCarrierToMaps(out["chunks"])
	if !ok || len(chunks) != 3 {
		t.Fatalf("chunks len = %d, want 3", len(chunks))
	}
	// Graph row MUST be re-embedded in dataset retrieval vector space with 0.1*title + 0.9*content.
	titleSum := 0.0
	for _, r := range "report.pdf" {
		titleSum += float64(r)
	}
	graphSum := 0.0
	for _, r := range graphText {
		graphSum += float64(r)
	}
	wantG1 := []float64{0.1*titleSum + 0.9*graphSum, 0.1*float64(len("report.pdf")) + 0.9*float64(len(graphText))}
	gotG1, _ := chunks[1]["q_2_vec"].([]float64)
	if len(gotG1) != 2 || math.Abs(gotG1[0]-wantG1[0]) > 1e-9 || math.Abs(gotG1[1]-wantG1[1]) > 1e-9 {
		t.Fatalf("graph row vector = %v, want title-blended %v", gotG1, wantG1)
	}

	wantTokens := len("report.pdf") + len("source one") + len(graphText) + len("source two")
	if got := out["embedding_token_consumption"]; got != wantTokens {
		t.Fatalf("embedding_token_consumption = %v, want %d", got, wantTokens)
	}
}

func TestTokenizer_ConcurrentBatchingPreservesOrderAndRespectsConcurrencyBound(t *testing.T) {
	t.Setenv("TOKENIZER_EMBEDDING_CONCURRENCY", "4")
	emb := &concurrentRecordingEmbedder{
		batchSize: 2,
		delay:     25 * time.Millisecond,
	}
	c, err := NewTokenizerComponentWithResolver(map[string]any{
		"search_method":        []any{"embedding"},
		"filename_embd_weight": 0.1,
	}, func(_ context.Context, _, _ string) (Embedder, string, error) {
		return emb, "emb-concurrent", nil
	})
	if err != nil {
		t.Fatalf("NewTokenizerComponentWithResolver: %v", err)
	}

	const numChunks = 12 // 1 title call + 6 concurrent content batches of 2
	chunks := make([]map[string]any, numChunks)
	for i := 0; i < numChunks; i++ {
		chunks[i] = map[string]any{"id": fmt.Sprintf("c-%d", i), "text": fmt.Sprintf("chunk-body-%02d", i)}
	}
	out, err := c.Invoke(context.Background(), nil, map[string]any{
		"name":   "big.pdf",
		"kb_id":  "kb-1",
		"chunks": chunks,
	})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if len(emb.calls) != 7 {
		t.Fatalf("Encode calls = %d, want 7 (1 title + 6 content batches)", len(emb.calls))
	}
	if got := emb.maxInFlight.Load(); got < 2 || got > 4 {
		t.Fatalf("maxInFlight = %d, want in [2, 4]", got)
	}

	outChunks, _ := schema.ChunkCarrierToMaps(out["chunks"])
	titleSum := 0.0
	for _, r := range "big.pdf" {
		titleSum += float64(r)
	}
	for i := 0; i < numChunks; i++ {
		txt := fmt.Sprintf("chunk-body-%02d", i)
		sum := 0.0
		for _, r := range txt {
			sum += float64(r)
		}
		want0 := 0.1*titleSum + 0.9*sum
		gotVec, _ := outChunks[i]["q_2_vec"].([]float64)
		if len(gotVec) != 2 || math.Abs(gotVec[0]-want0) > 1e-9 {
			t.Fatalf("chunk[%d] vec = %v, want vec[0]=%v (order mismatch)", i, gotVec, want0)
		}
	}
}

func TestTokenizer_ConcurrentBatchingPropagatesError(t *testing.T) {
	t.Setenv("TOKENIZER_EMBEDDING_CONCURRENCY", "4")
	emb := &concurrentRecordingEmbedder{
		batchSize:  2,
		delay:      10 * time.Millisecond,
		failOnText: "chunk-04",
	}
	c, err := NewTokenizerComponentWithResolver(map[string]any{
		"search_method": []any{"embedding"},
	}, func(_ context.Context, _, _ string) (Embedder, string, error) {
		return emb, "emb-err", nil
	})
	if err != nil {
		t.Fatalf("NewTokenizerComponentWithResolver: %v", err)
	}
	chunks := make([]map[string]any, 8)
	for i := range chunks {
		chunks[i] = map[string]any{"id": fmt.Sprintf("id-%d", i), "text": fmt.Sprintf("chunk-%02d", i)}
	}
	_, err = c.Invoke(context.Background(), nil, map[string]any{
		"name":   "fail.pdf",
		"kb_id":  "kb-1",
		"chunks": chunks,
	})
	if err == nil {
		t.Fatal("expected error from failing batch, got nil")
	}
}

func TestTokenizer_ParentContextCancelDoesNotPanicOnPartialBatches(t *testing.T) {
	t.Setenv("TOKENIZER_EMBEDDING_CONCURRENCY", "4")
	ctx, cancel := context.WithCancel(context.Background())
	// Pre-canceled and mid-flight canceled cases must return context.Canceled, never panic.
	t.Run("pre-canceled", func(t *testing.T) {
		preCtx, preCancel := context.WithCancel(context.Background())
		preCancel()
		emb := &concurrentRecordingEmbedder{batchSize: 2}
		c, err := NewTokenizerComponentWithResolver(map[string]any{
			"search_method": []any{"embedding"},
		}, func(_ context.Context, _, _ string) (Embedder, string, error) {
			return emb, "emb-cancel", nil
		})
		if err != nil {
			t.Fatal(err)
		}
		chunks := []map[string]any{
			{"id": "1", "text": "one"},
			{"id": "2", "text": "two"},
			{"id": "3", "text": "three"},
		}
		_, err = c.Invoke(preCtx, nil, map[string]any{"name": "doc.pdf", "kb_id": "kb-1", "chunks": chunks})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
	})

	t.Run("mid-flight canceled during concurrent content batches", func(t *testing.T) {
		t.Setenv("TOKENIZER_EMBEDDING_CONCURRENCY", "4")
		emb := &concurrentRecordingEmbedder{
			batchSize:        2,
			delay:            10 * time.Millisecond,
			cancelOnFirst:    cancel,
			cancelAfterCalls: 6, // call 1 = title, calls 2..5 = first wave of 4 content batches, call 6 cancels after >=1 content batch finishes
		}
		c, err := NewTokenizerComponentWithResolver(map[string]any{
			"search_method": []any{"embedding"},
		}, func(_ context.Context, _, _ string) (Embedder, string, error) {
			return emb, "emb-cancel-mid", nil
		})
		if err != nil {
			t.Fatal(err)
		}
		chunks := make([]map[string]any, 20)
		for i := range chunks {
			chunks[i] = map[string]any{"id": fmt.Sprintf("c-%d", i), "text": fmt.Sprintf("body-%d", i)}
		}
		_, err = c.Invoke(ctx, nil, map[string]any{"name": "doc.pdf", "kb_id": "kb-1", "chunks": chunks})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if got := emb.callCount.Load(); got < 6 {
			t.Fatalf("callCount = %d, want >= 6 (title + at least 1 completed content batch before cancel)", got)
		}
		emb.mu.Lock()
		completedCalls := len(emb.calls)
		emb.mu.Unlock()
		if completedCalls < 2 {
			t.Fatalf("completed Encode calls = %d, want >= 2 (title + >=1 content batch)", completedCalls)
		}
	})
}
