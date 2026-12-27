package structure

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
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
	if req.SystemPrompt == "" {
		return &common.ChatResponse{Content: `{"items":[]}`}, nil
	}
	if strings.Contains(req.SystemPrompt, "## Known Entities:") {
		c.mu.Lock()
		n := c.batches
		c.mu.Unlock()
		name := "CoreEntity"
		if n%2 == 0 {
			name = "coreentity"
		}
		// Distinct year attribute per batch to verify relation attributes are NEVER collapsed.
		payload := fmt.Sprintf(`{"items":[{"from":%q,"to":"PeerEntity","type":"uses","description":"Core uses Peer","year":%d}]}`, name, 2020+n)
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
		`{"items":[{"name":%q,"type":"Concept","description":"Fact %d"},{"name":"PeerEntity","type":"Tool","description":"Peer tool %d"}]}`,
		name, n, n,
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

func TestStructureRun_DeferredBatchReembedEliminatesBatch1StormAndPreservesRelationAttributes(t *testing.T) {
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
			"parser_config": graphParserConfig(),
		},
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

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

	// Verify both surviving merged entities received final re-embedded vectors
	// matching their merged payload descriptions (not stale batch-1 vectors).
	for _, ent := range entities {
		wantVecs, err := (hashEmbedder{dim: 8}).Encode(context.Background(), []string{payloadDescription(parsePayload(ent.Content))})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(ent.Vector, wantVecs[0]) {
			t.Fatalf("entity %q vector = %v, want final merged vector %v", ent.Meta["name"], ent.Vector, wantVecs[0])
		}
	}

	// Verify CoreEntity has all 6 provenance chunks and all 6 facts.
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
	if srcChunks := common.MetaStringSlice(core.Meta, "source_chunk_ids"); len(srcChunks) != 6 {
		t.Fatalf("CoreEntity source_chunk_ids = %v (len %d), want all 6", srcChunks, len(srcChunks))
	}
	var corePayload map[string]any
	if err := json.Unmarshal([]byte(core.Content), &corePayload); err != nil {
		t.Fatal(err)
	}
	desc, _ := corePayload["description"].(string)
	for i := 1; i <= 6; i++ {
		if !containsAny(desc, fmt.Sprintf("Fact %d", i)) {
			t.Fatalf("CoreEntity description %q missing Fact %d", desc, i)
		}
	}

	// Verify distinct year attributes on relations were NOT lost/pre-collapsed,
	// and alias rewrite resolved "coreentity" -> "CoreEntity".
	years := map[int]bool{}
	for _, rel := range relations {
		if from, _ := rel.Meta["from"].(string); from != "CoreEntity" {
			t.Fatalf("relation from = %q, want canonical %q", from, "CoreEntity")
		}
		var rp map[string]any
		if err := json.Unmarshal([]byte(rel.Content), &rp); err != nil {
			t.Fatal(err)
		}
		if y, ok := rp["year"].(float64); ok {
			years[int(y)] = true
		}
	}
	if len(years) != 6 {
		t.Fatalf("preserved relation years = %v (len %d), want all 6 distinct years", years, len(years))
	}

	// Verify ZERO batch=1 Encode calls occurred!
	// 6 MAP buildRows batches (3 rows each) + 1 FlushPendingReembeds batch (2 merged entities)
	// + 1 RewriteRelations batch (3 rewritten relations) = 8 calls, NONE with size 1!
	for i, sz := range embed.batchSizes {
		if sz == 1 {
			t.Fatalf("Encode call[%d] had batch size 1 (all batchSizes=%v); deferred batch re-embed must eliminate exact-name batch=1 storm", i, embed.batchSizes)
		}
	}
	if out.DuplicatesDropped != 10 {
		t.Fatalf("DuplicatesDropped = %d, want 10 (5 CoreEntity + 5 PeerEntity exact-name merges)", out.DuplicatesDropped)
	}
}

type scriptableEmbedder struct {
	mu      sync.Mutex
	calls   [][]string
	vecFunc func(text string) []float32
}

func (e *scriptableEmbedder) Encode(_ context.Context, texts []string) ([][]float32, error) {
	e.mu.Lock()
	e.calls = append(e.calls, append([]string(nil), texts...))
	e.mu.Unlock()
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = e.vecFunc(t)
	}
	return out, nil
}

func (e *scriptableEmbedder) Dimensions() int { return 2 }

type alwaysMergeChat struct {
	mergeCalls int
}

func (c *alwaysMergeChat) Chat(_ context.Context, _ common.ChatRequest) (*common.ChatResponse, error) {
	c.mergeCalls++
	return &common.ChatResponse{
		Content: `{"duplicated":true,"merged":{"name":"Alpha","type":"Concept","description":"merged with alias"}}`,
	}, nil
}

func TestGroupedDeduper_FlushesDirtyEntitiesBeforeCrossNameCosineLookup(t *testing.T) {
	// Scenario: A1 and A2 share the exact name "Alpha". After A1+A2 merge, the
	// combined description moves Alpha's vector from [1, 0] to [0, 1]. Then a
	// differently-named entity B ("AlphaAlias") arrives with vector [0, 1].
	// Flushing dirty vectors BEFORE B's cosine lookup guarantees B sees the
	// fresh [0, 1] vector (cosine = 1.0 >= 0.99) and triggers mergePair —
	// 100% mathematically equivalent to baseline eager re-embedding.
	emb := &scriptableEmbedder{
		vecFunc: func(text string) []float32 {
			if strings.Contains(text, "second detail") {
				return []float32{0, 1}
			}
			return []float32{1, 0}
		},
	}
	chat := &alwaysMergeChat{}
	decider := NewLLMMergeDecider(chat, "llm-1", emb, 0.99)
	decider.SetDeferExactNameReembed(true)
	deduper := NewGroupedDeduper(decider)

	a1 := common.Product{
		ID:      "e-a1",
		Content: `{"name":"Alpha","type":"Concept","description":"first detail"}`,
		Vector:  []float32{1, 0},
		Meta:    map[string]any{"kind": "entity", "name": "Alpha", "source_chunk_ids": []string{"c1"}},
	}
	a2 := common.Product{
		ID:      "e-a2",
		Content: `{"name":"Alpha","type":"Concept","description":"second detail"}`,
		Vector:  []float32{0, 1},
		Meta:    map[string]any{"kind": "entity", "name": "Alpha", "source_chunk_ids": []string{"c2"}},
	}
	b := common.Product{
		ID:      "e-b",
		Content: `{"name":"AlphaAlias","type":"Concept","description":"alias description"}`,
		Vector:  []float32{0, 1},
		Meta:    map[string]any{"kind": "entity", "name": "AlphaAlias", "source_chunk_ids": []string{"c3"}},
	}

	if err := deduper.Add(context.Background(), a1); err != nil {
		t.Fatal(err)
	}
	if err := deduper.Add(context.Background(), a2); err != nil {
		t.Fatal(err)
	}
	// A1+A2 exact-name merge must be deferred (0 Encode calls yet).
	if len(emb.calls) != 0 {
		t.Fatalf("expected 0 Encode calls during exact-name merge, got %d", len(emb.calls))
	}
	if !decider.HasPendingReembeds() {
		t.Fatal("expected pending dirty entity after exact-name merge")
	}
	// Adding cross-name entity B must flush A1+A2 FIRST, so cosine matches [0,1] == [0,1].
	if err := deduper.Add(context.Background(), b); err != nil {
		t.Fatal(err)
	}
	if chat.mergeCalls != 1 {
		t.Fatalf("mergeCalls = %d, want 1 (cross-name entity B must see flushed post-merge vector of Alpha)", chat.mergeCalls)
	}
	if got := len(deduper.Rows()); got != 1 {
		t.Fatalf("surviving rows = %d, want 1 after Alpha+AlphaAlias merge", got)
	}
}
