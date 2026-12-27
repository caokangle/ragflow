package structure

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"

	"ragflow/internal/ingestion/component/knowledge_compiler/common"
)

type countingBatchEmbedder struct {
	mu          sync.Mutex
	batchSizes  []int
	encodedRows []string
}

func (e *countingBatchEmbedder) Encode(_ context.Context, texts []string) ([][]float32, error) {
	e.mu.Lock()
	e.batchSizes = append(e.batchSizes, len(texts))
	e.encodedRows = append(e.encodedRows, texts...)
	e.mu.Unlock()
	return hashEmbedder{dim: 8}.Encode(context.Background(), texts)
}

func (e *countingBatchEmbedder) Dimensions() int { return 8 }

type multiBatchDuplicateChat struct {
	mu      sync.Mutex
	batches int
}

func (c *multiBatchDuplicateChat) Chat(_ context.Context, req common.ChatRequest) (*common.ChatResponse, error) {
	// Edge extraction prompt contains known nodes; node extraction does not.
	if req.SystemPrompt == "" {
		return &common.ChatResponse{Content: `{"items":[]}`}, nil
	}
	// Check if this is an edge extraction call vs node extraction call.
	if containsAny(req.UserPrompt, "relationships", "relations", "edges") || containsAny(req.SystemPrompt, "relationships", "relation") {
		c.mu.Lock()
		n := c.batches
		c.mu.Unlock()
		name := "CoreEntity"
		if n%2 == 0 {
			name = "coreentity" // case variant to exercise alias recording + relation rewrite
		}
		payload := fmt.Sprintf(`{"items":[{"from":%q,"to":"PeerEntity","type":"uses","description":"Core uses Peer"}]}`, name)
		return &common.ChatResponse{Content: payload}, nil
	}
	c.mu.Lock()
	c.batches++
	n := c.batches
	c.mu.Unlock()
	name := "CoreEntity"
	if n%2 == 0 {
		name = "coreentity"
	}
	payload := fmt.Sprintf(
		`{"items":[{"name":%q,"type":"Concept","description":"Fact %d"},{"name":"PeerEntity","type":"Tool","description":"Peer tool"}]}`,
		name, n,
	)
	return &common.ChatResponse{Content: payload}, nil
}

func containsAny(s string, subs ...string) bool {
	for _, sub := range subs {
		if len(sub) > 0 && len(s) >= len(sub) {
			for i := 0; i <= len(s)-len(sub); i++ {
				if s[i:i+len(sub)] == sub {
					return true
				}
			}
		}
	}
	return false
}

func TestStructureRun_PreMergesSameNameEntitiesEliminatingBatch1ReEmbedStorm(t *testing.T) {
	t.Setenv("STRUCT_MAX_CHUNKS_PER_BATCH", "1")
	chat := &multiBatchDuplicateChat{}
	embed := &countingBatchEmbedder{}
	chunks := make([]common.Chunk, 6)
	for i := range chunks {
		chunks[i] = common.Chunk{
			ID:   fmt.Sprintf("chunk-%d", i+1),
			Text: fmt.Sprintf("CoreEntity uses PeerEntity in section %d.", i+1),
		}
	}

	out, err := Run(context.Background(), common.Deps{
		Chat:            chat,
		Embed:           embed,
		TenantID:        "t1",
		DatasetID:       "kb1",
		ModelContextLen: 4000,
	}, common.Param{
		LLMID:               "llm-1",
		Language:            "English",
		SimilarityThreshold: 0.99,
		TemplateID:          "tpl-1",
	}, common.Inputs{
		DocID:  "doc-1",
		Chunks: chunks,
		VariantSpecific: map[string]any{
			"parser_config": map[string]any{
				"compile_type": "hypergraph",
			},
		},
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	// Only 2 unique entities ("CoreEntity", "PeerEntity") + 1 relation after alias rewrite.
	var entities, relations []common.Product
	for _, p := range out.Products {
		switch p.Meta["kind"] {
		case "entity":
			entities = append(entities, p)
		case "relation":
			relations = append(relations, p)
		}
	}
	if len(entities) != 2 {
		t.Fatalf("entities = %d, want 2: %+v", len(entities), entities)
	}

	// Find CoreEntity and verify provenance union + merged facts + preserved canonical name.
	var core *common.Product
	for i := range entities {
		if entities[i].Meta["name"] == "CoreEntity" {
			core = &entities[i]
			break
		}
	}
	if core == nil {
		t.Fatalf("CoreEntity not found in entities: %+v", entities)
	}
	srcChunks := common.MetaStringSlice(core.Meta, "source_chunk_ids")
	if len(srcChunks) != 6 {
		t.Fatalf("CoreEntity source_chunk_ids = %v (len %d), want all 6 chunks", srcChunks, len(srcChunks))
	}
	var corePayload map[string]any
	if err := json.Unmarshal([]byte(core.Content), &corePayload); err != nil {
		t.Fatalf("unmarshal CoreEntity content: %v", err)
	}
	desc, _ := corePayload["description"].(string)
	for i := 1; i <= 6; i++ {
		wantFact := fmt.Sprintf("Fact %d", i)
		if !containsAny(desc, wantFact) {
			t.Fatalf("CoreEntity description %q missing %q", desc, wantFact)
		}
	}

	// Verify alias rewrite resolved "coreentity" -> "CoreEntity" on all surviving relations.
	for _, rel := range relations {
		if from, _ := rel.Meta["from"].(string); from != "CoreEntity" {
			t.Fatalf("relation from = %q, want canonical %q", from, "CoreEntity")
		}
	}

	// Verify pre-merge eliminated the batch=1 same-name re-embed storm:
	// First Encode call embeds only the pre-merged unique rows (2 entities + 2 case-variant relations = 4 rows),
	// NOT 18 raw rows + 10 serial batch=1 BuildReplacement calls!
	if len(embed.batchSizes) == 0 {
		t.Fatal("expected at least 1 Encode call")
	}
	if embed.batchSizes[0] > 4 {
		t.Fatalf("first Encode batch size = %d, want <= 4 (pre-merged unique rows); all batches = %v", embed.batchSizes[0], embed.batchSizes)
	}
	// At most 1 initial batch + 1 RewriteRelations re-embed batch (for "coreentity" -> "CoreEntity"),
	// zero same-name entity batch=1 storm!
	if len(embed.batchSizes) > 2 {
		t.Fatalf("Encode calls = %v (count %d), expected <= 2 (no same-name batch=1 re-embed storm)", embed.batchSizes, len(embed.batchSizes))
	}
	if out.DuplicatesDropped < 10 {
		t.Fatalf("DuplicatesDropped = %d, want >= 10 (5 CoreEntity + 5 PeerEntity duplicates folded)", out.DuplicatesDropped)
	}
}
