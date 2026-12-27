package knowledge_compile

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
)

type twoPhaseTrackingEngine struct {
	*fakeEngine
	mu                 sync.Mutex
	events             []string
	noRefreshActive    atomic.Int32
	refreshWhileNR     atomic.Bool
	failNoRefreshAt    int // 1-based batch index to fail, 0 = never fail
	failRefreshErr     error
	failMetaInsertErr  error
	cancelOnNoRefresh  context.CancelFunc
	noRefreshCalls     atomic.Int32
	insertRefreshCalls atomic.Int32
	indexRefreshCalls  atomic.Int32
	indexRefreshCtxErr error
}

func batchHasBuildMeta(chunks []map[string]interface{}) bool {
	for _, row := range chunks {
		if row["type_kwd"] == "kg_build_meta" {
			return true
		}
	}
	return false
}

func (e *twoPhaseTrackingEngine) InsertChunksNoRefresh(_ context.Context, chunks []map[string]interface{}, _, _, _ string) ([]string, error) {
	e.noRefreshActive.Add(1)
	defer e.noRefreshActive.Add(-1)

	callNum := int(e.noRefreshCalls.Add(1))
	hasMeta := batchHasBuildMeta(chunks)

	e.mu.Lock()
	e.events = append(e.events, fmt.Sprintf("norefresh:%d:%v", len(chunks), hasMeta))
	if e.cancelOnNoRefresh != nil && callNum == 1 {
		e.cancelOnNoRefresh()
	}
	if e.failNoRefreshAt > 0 && callNum == e.failNoRefreshAt {
		e.mu.Unlock()
		return nil, errors.New("simulated phase-1 write failure")
	}
	for _, ck := range chunks {
		e.fakeEngine.insertedChunks = append(e.fakeEngine.insertedChunks, ck)
	}
	e.mu.Unlock()
	return nil, nil
}

func (e *twoPhaseTrackingEngine) DeleteChunks(_ context.Context, condition map[string]interface{}, _, _ string) (int64, error) {
	e.mu.Lock()
	e.events = append(e.events, "delete_stale")
	e.mu.Unlock()
	return e.fakeEngine.DeleteChunks(context.Background(), condition, "", "")
}

func (e *twoPhaseTrackingEngine) RefreshIndex(ctx context.Context, baseName string, _ string) error {
	if e.noRefreshActive.Load() > 0 {
		e.refreshWhileNR.Store(true)
	}
	e.indexRefreshCalls.Add(1)
	e.mu.Lock()
	e.indexRefreshCtxErr = ctx.Err()
	e.events = append(e.events, "refresh_index:"+baseName)
	err := e.failRefreshErr
	e.mu.Unlock()
	return err
}

func (e *twoPhaseTrackingEngine) InsertChunks(_ context.Context, chunks []map[string]interface{}, _, _, _ string) ([]string, error) {
	if e.noRefreshActive.Load() > 0 {
		e.refreshWhileNR.Store(true)
	}
	e.insertRefreshCalls.Add(1)
	hasMeta := batchHasBuildMeta(chunks)

	e.mu.Lock()
	e.events = append(e.events, fmt.Sprintf("insert_wait_for:%d:%v", len(chunks), hasMeta))
	if hasMeta && e.failMetaInsertErr != nil {
		err := e.failMetaInsertErr
		e.mu.Unlock()
		return nil, err
	}
	for _, ck := range chunks {
		e.fakeEngine.insertedChunks = append(e.fakeEngine.insertedChunks, ck)
	}
	e.mu.Unlock()
	return nil, nil
}

// noRefresherOnlyEngine implements InsertChunksNoRefresh WITHOUT RefreshIndex.
// WriteMergedStructure must NOT use InsertChunksNoRefresh on it because it
// cannot uphold the full-index refresh barrier.
type noRefresherOnlyEngine struct {
	*fakeEngine
	noRefreshCalls atomic.Int32
	insertCalls    atomic.Int32
}

func (e *noRefresherOnlyEngine) InsertChunksNoRefresh(_ context.Context, chunks []map[string]interface{}, _, _, _ string) ([]string, error) {
	e.noRefreshCalls.Add(1)
	return nil, nil
}

func (e *noRefresherOnlyEngine) InsertChunks(_ context.Context, chunks []map[string]interface{}, _, _, _ string) ([]string, error) {
	e.insertCalls.Add(1)
	return nil, nil
}

func makeStructureBuckets(n int) []StructureBucket {
	buckets := make([]StructureBucket, n)
	for i := 0; i < n; i++ {
		buckets[i] = StructureBucket{
			Name:           fmt.Sprintf("Entity-%04d", i),
			Type:           "concept",
			Description:    fmt.Sprintf("Description %d", i),
			CompileKwd:     "hypergraph",
			TemplateID:     "tpl-1",
			TemplateKind:   "knowledge_graph",
			SourceDocIDs:   []string{"doc-1"},
			SourceChunkIDs: []string{fmt.Sprintf("chunk-%d", i)},
		}
	}
	return buckets
}

func TestWriteMergedStructure_FourStepNoRefreshDeleteExplicitRefreshThenMeta(t *testing.T) {
	eng := &twoPhaseTrackingEngine{
		fakeEngine: &fakeEngine{
			engineType: "elasticsearch",
			searchChunks: []map[string]interface{}{
				{
					"id":                            "stale_old_entity_id",
					"compile_kwd":                   "hypergraph",
					"compilation_template_ids":      []string{"tpl-1"},
					"compilation_template_kind_kwd": "knowledge_graph",
					"knowledge_graph_kwd":           "entity",
					"name_kwd":                      "entity-0000",
					"entity_type_kwd":               "other",
					"content_with_weight":           `{"name":"Entity-0000","type":"other","description":"old"}`,
					"source_doc_ids":                []string{"doc-0"},
					"source_chunk_ids":              []string{"chunk-0"},
				},
			},
		},
	}
	w := engineWriter{eng: eng}
	// 450 buckets -> 3 NoRefresh data batches (200+200+50) -> delete stale -> explicit RefreshIndex -> 1 InsertChunks(wait_for) kg_build_meta.
	buckets := makeStructureBuckets(450)
	if err := w.WriteMergedStructure(context.Background(), "t1", "kb1", buckets); err != nil {
		t.Fatalf("WriteMergedStructure: %v", err)
	}

	if got := eng.noRefreshCalls.Load(); got != 3 {
		t.Fatalf("noRefreshCalls = %d, want 3", got)
	}
	if got := eng.indexRefreshCalls.Load(); got != 1 {
		t.Fatalf("indexRefreshCalls = %d, want 1 (explicit full-index refresh)", got)
	}
	if got := eng.insertRefreshCalls.Load(); got != 1 {
		t.Fatalf("insertRefreshCalls = %d, want 1 (trailing kg_build_meta wait_for)", got)
	}
	if eng.refreshWhileNR.Load() {
		t.Fatal("RefreshIndex or InsertChunks ran concurrently with InsertChunksNoRefresh")
	}

	// Verify exact strict ordering: 3 norefresh -> delete_stale -> refresh_index -> insert_wait_for(kg_build_meta).
	if len(eng.events) != 6 {
		t.Fatalf("events = %v, want 6 events", eng.events)
	}
	for i := 0; i < 3; i++ {
		if eng.events[i][:len("norefresh:")] != "norefresh:" || eng.events[i][len(eng.events[i])-4:] == "true" {
			t.Fatalf("event[%d] = %q, want data-only norefresh batch", i, eng.events[i])
		}
	}
	if eng.events[3] != "delete_stale" {
		t.Fatalf("event[3] = %q, want delete_stale before full-index refresh", eng.events[3])
	}
	if eng.events[4] != "refresh_index:ragflow_t1" {
		t.Fatalf("event[4] = %q, want refresh_index:ragflow_t1 before kg_build_meta", eng.events[4])
	}
	if eng.events[5] != "insert_wait_for:1:true" {
		t.Fatalf("event[5] = %q, want insert_wait_for:1:true (kg_build_meta last)", eng.events[5])
	}
}

func TestWriteMergedStructure_Phase1FailureRefreshesIndexWithLiveCleanupCtxAndSkipsMeta(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	eng := &twoPhaseTrackingEngine{
		fakeEngine:        &fakeEngine{engineType: "elasticsearch"},
		failNoRefreshAt:   2,
		cancelOnNoRefresh: cancel, // simulate parent ctx canceled mid-write (e.g. dataset deleted!)
	}
	w := engineWriter{eng: eng}
	buckets := makeStructureBuckets(450)
	err := w.WriteMergedStructure(ctx, "t1", "kb1", buckets)
	if err == nil {
		t.Fatal("expected error when Phase 1 batch fails, got nil")
	}
	// Crucial delete_by_query visibility invariant: RefreshIndex MUST run on
	// error/cancel using a non-canceled cleanup context so consumer.go's
	// subsequent delete_by_query sees 100% of partially written NoRefresh docs!
	if got := eng.indexRefreshCalls.Load(); got != 1 {
		t.Fatalf("indexRefreshCalls = %d, want 1 cleanup RefreshIndex after Phase 1 failure", got)
	}
	if eng.indexRefreshCtxErr != nil {
		t.Fatalf("cleanup RefreshIndex received canceled ctx: %v", eng.indexRefreshCtxErr)
	}
	if got := eng.insertRefreshCalls.Load(); got != 0 {
		t.Fatalf("insertRefreshCalls = %d, want 0 (kg_build_meta must NEVER be written after Phase 1 failure)", got)
	}
	for _, row := range eng.insertedChunks {
		if row["type_kwd"] == "kg_build_meta" {
			t.Fatalf("kg_build_meta row was written despite Phase 1 failure: %+v", row)
		}
	}
}

func TestWriteMergedStructure_FallsBackToInsertChunksWithoutIndexRefresher(t *testing.T) {
	eng := &noRefresherOnlyEngine{
		fakeEngine: &fakeEngine{engineType: "elasticsearch"},
	}
	w := engineWriter{eng: eng}
	if err := w.WriteMergedStructure(context.Background(), "t1", "kb1", makeStructureBuckets(5)); err != nil {
		t.Fatalf("WriteMergedStructure: %v", err)
	}
	if got := eng.noRefreshCalls.Load(); got != 0 {
		t.Fatalf("noRefreshCalls = %d, want 0 when engine lacks RefreshIndex", got)
	}
	if got := eng.insertCalls.Load(); got != 2 {
		t.Fatalf("insertCalls = %d, want 2 (data batch + meta batch)", got)
	}
}

func TestWriteMergedStructure_RefreshFailureSkipsBuildMeta(t *testing.T) {
	eng := &twoPhaseTrackingEngine{
		fakeEngine:     &fakeEngine{engineType: "elasticsearch"},
		failRefreshErr: errors.New("elasticsearch refresh index ragflow_t1: 1 shard(s) failed to refresh"),
	}
	w := engineWriter{eng: eng}
	err := w.WriteMergedStructure(context.Background(), "t1", "kb1", makeStructureBuckets(10))
	if err == nil {
		t.Fatal("expected error when Step 3 RefreshIndex fails, got nil")
	}
	if got := eng.insertRefreshCalls.Load(); got != 0 {
		t.Fatalf("insertRefreshCalls = %d, want 0 (kg_build_meta must NOT be written when RefreshIndex fails)", got)
	}
}

func TestWriteMergedStructure_MetaInsertFailureStillTriggersCleanupRefresh(t *testing.T) {
	eng := &twoPhaseTrackingEngine{
		fakeEngine:        &fakeEngine{engineType: "elasticsearch"},
		failMetaInsertErr: errors.New("meta write canceled"),
	}
	w := engineWriter{eng: eng}
	err := w.WriteMergedStructure(context.Background(), "t1", "kb1", makeStructureBuckets(10))
	if err == nil {
		t.Fatal("expected error when kg_build_meta insert fails, got nil")
	}
	// Step 3 RefreshIndex + defer cleanup RefreshIndex = 2 calls, proving
	// cleanupRefreshNeeded stays armed until kg_build_meta succeeds.
	if got := eng.indexRefreshCalls.Load(); got != 2 {
		t.Fatalf("indexRefreshCalls = %d, want 2 (Step 3 + defer cleanup after kg_build_meta error)", got)
	}
}
