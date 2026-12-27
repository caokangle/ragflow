package knowledge_compiler

import (
	"context"
	"sync/atomic"
	"testing"

	"gorm.io/gorm"

	"ragflow/internal/ingestion/component"
	"ragflow/internal/ingestion/component/knowledge_compiler/common"
	"ragflow/internal/ingestion/component/schema"
)

type tokenCountingEmbedder struct {
	dim    int
	tokens atomic.Int64
}

func (e *tokenCountingEmbedder) Encode(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, text := range texts {
		e.tokens.Add(int64(len(text)))
		vec := make([]float32, e.dim)
		vec[0] = float32(len(text))
		vec[1] = 1.0
		out[i] = vec
	}
	return out, nil
}

func (e *tokenCountingEmbedder) Dimensions() int   { return e.dim }
func (e *tokenCountingEmbedder) TokensUsed() int64 { return e.tokens.Load() }

type simpleTokenizerEmbedder struct {
	calls atomic.Int32
}

func (e *simpleTokenizerEmbedder) MaxTokens() int { return 8192 }
func (e *simpleTokenizerEmbedder) BatchSize() int { return 64 }
func (e *simpleTokenizerEmbedder) Encode(_ context.Context, texts []string) ([]component.EmbeddingResult, error) {
	e.calls.Add(1)
	out := make([]component.EmbeddingResult, len(texts))
	for i, text := range texts {
		out[i] = component.EmbeddingResult{
			Vector:     []float64{float64(len(text)), 0.5},
			TokenCount: len(text),
		}
	}
	return out, nil
}

type fixedStructureChat struct{}

func (fixedStructureChat) Chat(_ context.Context, req common.ChatRequest) (*common.ChatResponse, error) {
	if req.SystemPrompt != "" && (len(req.UserPrompt) > 0) {
		// Node extraction vs edge extraction.
		if len(req.SystemPrompt) > 0 && containsWord(req.SystemPrompt, "Known entities") {
			return &common.ChatResponse{Content: `{"items":[]}`}, nil
		}
	}
	return &common.ChatResponse{
		Content: `{"items":[{"name":"GraphNode","type":"Concept","description":"A compiled entity"}]}`,
	}, nil
}

func containsWord(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

func TestCompilerToTokenizer_1xEmbeddingAndExactTokenSummation(t *testing.T) {
	kcEmb := &tokenCountingEmbedder{dim: 2}
	t.Cleanup(func() {
		common.SetDepsResolver(nil)
		common.SetTemplateResolver(testTemplateResolver)
	})
	common.SetDepsResolver(func(_ context.Context, tenantID, _, _ string) (common.Deps, error) {
		return common.Deps{
			Chat:            fixedStructureChat{},
			Embed:           kcEmb,
			TenantID:        tenantID,
			ModelContextLen: common.DefaultLLMContextLength,
		}, nil
	})
	common.SetTemplateResolver(func(_ context.Context, _ *gorm.DB, _, id string) (common.TemplateInfo, error) {
		return common.TemplateInfo{
			ID:     id,
			Kind:   "knowledge_graph",
			Config: map[string]any{"compile_type": "hypergraph"},
		}, nil
	})

	comp, err := NewKnowledgeCompilerComponent("Compiler", map[string]any{
		"compilation_template_id": "tpl-graph",
	})
	if err != nil {
		t.Fatalf("NewKnowledgeCompilerComponent: %v", err)
	}
	compilerOut, err := comp.Invoke(context.Background(), nil, map[string]any{
		"name":      "paper.pdf",
		"tenant_id": "t1",
		"kb_id":     "kb1",
		"doc_id":    "doc1",
		"chunks": []map[string]any{
			{"id": "src-1", "text": "Source paragraph one."},
			{"id": "src-2", "text": "Source paragraph two."},
		},
	})
	if err != nil {
		t.Fatalf("Compiler.Invoke: %v", err)
	}

	compilerTokens := int(kcEmb.TokensUsed())
	if compilerTokens <= 0 {
		t.Fatalf("expected Compiler to consume >0 embedding tokens, got %d", compilerTokens)
	}
	if got := compilerOut["embedding_token_consumption"]; got != compilerTokens {
		t.Fatalf("Compiler embedding_token_consumption = %v, want %d", got, compilerTokens)
	}

	// Chain Compiler output directly into Tokenizer.
	tokEmb := &simpleTokenizerEmbedder{}
	tokComp, err := component.NewTokenizerComponentWithResolver(map[string]any{
		"search_method": []any{"embedding"},
	}, func(_ context.Context, _, _ string) (component.Embedder, string, error) {
		return tokEmb, "emb-1", nil
	})
	if err != nil {
		t.Fatalf("NewTokenizerComponentWithResolver: %v", err)
	}
	tokOut, err := tokComp.Invoke(context.Background(), nil, compilerOut)
	if err != nil {
		t.Fatalf("Tokenizer.Invoke: %v", err)
	}

	// Tokenizer must embed only title + 2 source chunks in 1 batch (skipping the compiled graph row).
	if got := tokEmb.calls.Load(); got != 1 {
		t.Fatalf("Tokenizer embed calls = %d, want 1", got)
	}
	wantTokenizerTokens := len("paper.pdf") + len("Source paragraph one.") + len("Source paragraph two.")
	wantTotalTokens := compilerTokens + wantTokenizerTokens
	if got := tokOut["embedding_token_consumption"]; got != wantTotalTokens {
		t.Fatalf("final embedding_token_consumption = %v, want %d (compiler=%d + tokenizer=%d)",
			got, wantTotalTokens, compilerTokens, wantTokenizerTokens)
	}

	// Verify compiled row kept its Compiler vector untouched.
	chunks, ok := schema.ChunkCarrierToMaps(tokOut["chunks"])
	if !ok || len(chunks) != 3 {
		t.Fatalf("output chunks len = %d, want 3 (2 source + 1 graph)", len(chunks))
	}
	graphVec, _ := chunks[2]["q_2_vec"].([]float64)
	if len(graphVec) != 2 || graphVec[1] != 1.0 {
		t.Fatalf("graph chunk vector was altered or missing: %v", graphVec)
	}
}
