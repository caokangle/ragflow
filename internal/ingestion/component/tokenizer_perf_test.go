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
	batchSize   int
	delay       time.Duration
	failOnText  string
	mu          sync.Mutex
	calls       [][]string
	inFlight    atomic.Int32
	maxInFlight atomic.Int32
}

func (e *concurrentRecordingEmbedder) MaxTokens() int { return 8192 }
func (e *concurrentRecordingEmbedder) BatchSize() int {
	if e.batchSize > 0 {
		return e.batchSize
	}
	return 64
}

func (e *concurrentRecordingEmbedder) Encode(ctx context.Context, texts []string) ([]EmbeddingResult, error) {
	cur := e.inFlight.Add(1)
	for {
		prev := e.maxInFlight.Load()
		if cur <= prev || e.maxInFlight.CompareAndSwap(prev, cur) {
			break
		}
	}
	defer e.inFlight.Add(-1)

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
		// Deterministic text-specific vector so ordering verification is exact.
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

func TestTokenizer_SkipsPreEmbeddedCompileRowsAndMergesTitleAndUpstreamTokens(t *testing.T) {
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

	preVec := []float64{42.5, -7.25}
	out, err := c.Invoke(context.Background(), nil, map[string]any{
		"name":                        "report.pdf",
		"kb_id":                       "kb-1",
		"embedding_token_consumption": 1000, // upstream Compiler tokens
		"chunks": []map[string]any{
			{"id": "c1", "text": "source one"},
			{"id": "g1", "text": `{"name":"Alice","description":"Engineer"}`, "compile_kwd": "graph", "q_2_vec": preVec},
			{"id": "c2", "text": "source two"},
			{"id": "g2", "text": `{"from":"Alice","to":"Bob"}`, "compile_kwd": "graph"}, // no vector yet -> must embed
		},
	})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	// Title + c1 + c2 + g2 fit into a single batch of 4; g1 (pre-embedded compile_kwd) is skipped.
	if len(emb.calls) != 1 {
		t.Fatalf("Encode calls = %d, want 1 (title merged with non-preembedded chunks): %#v", len(emb.calls), emb.calls)
	}
	wantInputs := []string{"report.pdf", "source one", "source two", `{"from":"Alice","to":"Bob"}`}
	if len(emb.calls[0]) != len(wantInputs) {
		t.Fatalf("batch inputs = %#v, want %#v", emb.calls[0], wantInputs)
	}
	for i := range wantInputs {
		if emb.calls[0][i] != wantInputs[i] {
			t.Fatalf("batch input[%d] = %q, want %q", i, emb.calls[0][i], wantInputs[i])
		}
	}

	chunks, ok := schema.ChunkCarrierToMaps(out["chunks"])
	if !ok || len(chunks) != 4 {
		t.Fatalf("chunks len = %d, want 4", len(chunks))
	}
	// Pre-embedded graph row keeps its exact Compiler vector untouched (not title-blended).
	gotPreVec, _ := chunks[1]["q_2_vec"].([]float64)
	if len(gotPreVec) != 2 || gotPreVec[0] != preVec[0] || gotPreVec[1] != preVec[1] {
		t.Fatalf("pre-embedded graph vector = %v, want %v", gotPreVec, preVec)
	}

	// Source chunk vector equals 0.1*title + 0.9*content.
	titleSum := 0.0
	for _, r := range "report.pdf" {
		titleSum += float64(r)
	}
	c1Sum := 0.0
	for _, r := range "source one" {
		c1Sum += float64(r)
	}
	wantC1 := []float64{0.1*titleSum + 0.9*c1Sum, 0.1*float64(len("report.pdf")) + 0.9*float64(len("source one"))}
	gotC1, _ := chunks[0]["q_2_vec"].([]float64)
	if len(gotC1) != 2 || math.Abs(gotC1[0]-wantC1[0]) > 1e-9 || math.Abs(gotC1[1]-wantC1[1]) > 1e-9 {
		t.Fatalf("c1 vector = %v, want %v", gotC1, wantC1)
	}

	// Token consumption equals upstream Compiler tokens (1000) + Tokenizer tokens.
	wantTokens := 1000 + len("report.pdf") + len("source one") + len("source two") + len(`{"from":"Alice","to":"Bob"}`)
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

	const numChunks = 11 // +1 title = 12 inputs -> 6 batches of 2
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
	if len(emb.calls) != 6 {
		t.Fatalf("Encode calls = %d, want 6", len(emb.calls))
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
