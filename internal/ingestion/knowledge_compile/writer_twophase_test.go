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
	mu              sync.Mutex
	events          []string // "norefresh:<count>:<has_meta>" or "refresh:<count>:<has_meta>"
	noRefreshActive atomic.Int32
	refreshWhileNR  atomic.Bool
	failNoRefreshAt int // 1-based batch index to fail, 0 = never fail
	noRefreshCalls  atomic.Int32
	refreshCalls    atomic.Int32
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

func (e *twoPhaseTrackingEngine) InsertChunks(_ context.Context, chunks []map[string]interface{}, _, _, _ string) ([]string, error) {
	if e.noRefreshActive.Load() > 0 {
		e.refreshWhileNR.Store(true)
	}
	e.refreshCalls.Add(1)
	hasMeta := batchHasBuildMeta(chunks)

	e.mu.Lock()
	e.events = append(e.events, fmt.Sprintf("refresh:%d:%v", len(chunks), hasMeta))
	for _, ck := range chunks {
		e.fakeEngine.insertedChunks = append(e.fakeEngine.insertedChunks, ck)
	}
	e.mu.Unlock()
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

func TestWriteMergedStructure_TwoPhaseNoRefreshThenSingleWaitForMeta(t *testing.T) {
	eng := &twoPhaseTrackingEngine{
		fakeEngine: &fakeEngine{engineType: "elasticsearch"},
	}
	w := engineWriter{eng: eng}
	// 450 buckets -> 3 NoRefresh data batches (200 + 200 + 50), then 1 InsertChunks (wait_for) meta batch (1).
	buckets := makeStructureBuckets(450)
	if err := w.WriteMergedStructure(context.Background(), "t1", "kb1", buckets); err != nil {
		t.Fatalf("WriteMergedStructure: %v", err)
	}

	if got := eng.noRefreshCalls.Load(); got != 3 {
		t.Fatalf("noRefreshCalls = %d, want 3 (450 rows / 200 batch size)", got)
	}
	if got := eng.refreshCalls.Load(); got != 1 {
		t.Fatalf("refreshCalls = %d, want exactly 1 (single final wait_for refresh)", got)
	}
	if eng.refreshWhileNR.Load() {
		t.Fatal("InsertChunks (wait_for) ran concurrently with InsertChunksNoRefresh; Phase 1 must settle first")
	}

	// Verify strict ordering: all 3 NoRefresh events (without kg_build_meta) happen before the single refresh event (with kg_build_meta).
	if len(eng.events) != 4 {
		t.Fatalf("events = %v, want 4 events", eng.events)
	}
	for i := 0; i < 3; i++ {
		if eng.events[i][:len("norefresh:")] != "norefresh:" {
			t.Fatalf("event[%d] = %q, want norefresh batch before final refresh", i, eng.events[i])
		}
		if eng.events[i][len(eng.events[i])-4:] == "true" {
			t.Fatalf("event[%d] = %q, Phase 1 batch must not contain kg_build_meta", i, eng.events[i])
		}
	}
	if eng.events[3] != "refresh:1:true" {
		t.Fatalf("final event = %q, want %q", eng.events[3], "refresh:1:true")
	}
	if len(eng.insertedChunks) != 451 {
		t.Fatalf("insertedChunks = %d, want 451 (450 entities + 1 kg_build_meta)", len(eng.insertedChunks))
	}
}

func TestWriteMergedStructure_Phase1FailureNeverWritesBuildMeta(t *testing.T) {
	eng := &twoPhaseTrackingEngine{
		fakeEngine:      &fakeEngine{engineType: "elasticsearch"},
		failNoRefreshAt: 2,
	}
	w := engineWriter{eng: eng}
	buckets := makeStructureBuckets(450)
	err := w.WriteMergedStructure(context.Background(), "t1", "kb1", buckets)
	if err == nil {
		t.Fatal("expected error when Phase 1 batch fails, got nil")
	}
	if got := eng.refreshCalls.Load(); got != 0 {
		t.Fatalf("refreshCalls = %d, want 0 (kg_build_meta must NEVER be written after Phase 1 failure)", got)
	}
	for _, row := range eng.insertedChunks {
		if row["type_kwd"] == "kg_build_meta" {
			t.Fatalf("kg_build_meta row was written despite Phase 1 failure: %+v", row)
		}
	}
}
