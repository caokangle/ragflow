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

package knowledge_compile

import (
	"context"
	"errors"
	"net/url"
	"sync"
	"testing"
	"time"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	"ragflow/internal/dao"
	"ragflow/internal/entity"
	kccommon "ragflow/internal/ingestion/component/knowledge_compiler/common"
	"ragflow/internal/service/nav"
)

func newDeletedDatasetTestDB(t *testing.T) (*gorm.DB, *mysqlScheduler) {
	t.Helper()
	db, err := gorm.Open(sqlite.Open("file:"+url.QueryEscape(t.Name())+"?mode=memory&cache=shared"), &gorm.Config{})
	if err != nil {
		t.Fatal(err)
	}
	pool, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = pool.Close() })
	if err := db.AutoMigrate(
		&entity.Knowledgebase{},
		&entity.KnowledgeCompileDataset{},
		&entity.KnowledgeCompileBacklog{},
		&entity.KnowledgeCompileInflight{},
		&entity.WikiDocumentDirty{},
		&entity.PipelineOperationLog{},
		&entity.IngestionTaskLog{},
	); err != nil {
		t.Fatal(err)
	}
	return db, newScheduler(db, nil, "worker", time.Minute)
}

func seedTestKnowledgebase(t *testing.T, db *gorm.DB, kbID, tenantID string) {
	t.Helper()
	if err := db.Exec(
		"INSERT INTO knowledgebase (id, tenant_id, name, embd_id, permission, created_by, parser_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
		kbID, tenantID, "KB "+kbID, "embd", "me", tenantID, "general",
	).Error; err != nil {
		t.Fatalf("seed knowledgebase %s: %v", kbID, err)
	}
}

func deleteTestDatasetRows(t *testing.T, db *gorm.DB, kbID string) {
	t.Helper()
	for _, model := range []interface{}{
		&entity.Knowledgebase{},
	} {
		if err := db.Where("id = ?", kbID).Delete(model).Error; err != nil {
			t.Fatalf("delete knowledgebase %s: %v", kbID, err)
		}
	}
	for _, model := range []interface{}{
		&entity.KnowledgeCompileInflight{},
		&entity.KnowledgeCompileBacklog{},
		&entity.KnowledgeCompileDataset{},
		&entity.WikiDocumentDirty{},
	} {
		if err := db.Where("dataset_id = ?", kbID).Delete(model).Error; err != nil {
			t.Fatalf("delete compile state %T for %s: %v", model, kbID, err)
		}
	}
}

func assertCompileTablesZero(t *testing.T, db *gorm.DB, kbID string) {
	t.Helper()
	for _, item := range []struct {
		name  string
		model interface{}
	}{
		{"knowledge_compile_docs", &entity.KnowledgeCompileDataset{}},
		{"knowledge_compile_docs_backlog", &entity.KnowledgeCompileBacklog{}},
		{"knowledge_compile_docs_inflight", &entity.KnowledgeCompileInflight{}},
		{"wiki_document_dirty", &entity.WikiDocumentDirty{}},
	} {
		var count int64
		if err := db.Model(item.model).Where("dataset_id = ?", kbID).Count(&count).Error; err != nil || count != 0 {
			t.Fatalf("%s count for %s = %d, want 0 (err=%v)", item.name, kbID, count, err)
		}
	}
}

func TestSQLSchedulerSkipsPublishForDeletedDataset(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	if err := s.Publish(t.Context(), "tenant-1", "kb-deleted", "doc-1", string(EventTypeCompleted), []string{"structure"}, []string{"Graph"}); err != nil {
		t.Fatalf("Publish for deleted dataset: %v", err)
	}
	assertCompileTablesZero(t, db, "kb-deleted")
}

func TestSQLSchedulerClaimCleansOrphanDeletedDatasetState(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	if err := db.Create(&entity.KnowledgeCompileDataset{
		DatasetID: "kb-orphan",
		TenantID:  "tenant-1",
		State:     DatasetStatePending,
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&entity.KnowledgeCompileBacklog{
		KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
			DatasetID: "kb-orphan", DocID: "doc-1", QueuePosition: 1,
			EventType: string(EventTypeCompleted), Variants: []string{"structure"}, TaskTypes: []string{"Graph"},
		},
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&entity.KnowledgeCompileInflight{
		KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
			DatasetID: "kb-orphan", DocID: "doc-0", QueuePosition: 1,
			EventType: string(EventTypeCompleted), Variants: []string{"structure"}, TaskTypes: []string{"Graph"},
		},
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&entity.WikiDocumentDirty{
		DocumentID: "doc-1", DatasetID: "kb-orphan", TenantID: "tenant-1",
		Revision: 1, AffectedChunkIDs: `[]`, RunAfter: time.Now(), State: entity.WikiDirtyStatePending,
	}).Error; err != nil {
		t.Fatal(err)
	}

	if _, ok, err := s.TryClaim(t.Context()); err != nil || ok {
		t.Fatalf("TryClaim on deleted dataset: ok=%v err=%v, want false/nil", ok, err)
	}
	assertCompileTablesZero(t, db, "kb-orphan")
}

func TestSQLSchedulerWithDatasetLockAbortsWithoutGhostRowWhenDatasetDeleted(t *testing.T) {
	t.Run("knowledgebase and scheduling row deleted", func(t *testing.T) {
		db, s := newDeletedDatasetTestDB(t)
		called := false
		err := s.WithDatasetLock(t.Context(), "kb-deleted", func(string) error {
			called = true
			return nil
		})
		if !errors.Is(err, errDatasetDeleted) {
			t.Fatalf("WithDatasetLock err = %v, want errDatasetDeleted", err)
		}
		if called {
			t.Fatal("WithDatasetLock executed callback for a deleted dataset")
		}
		assertCompileTablesZero(t, db, "kb-deleted")
	})

	t.Run("knowledgebase deleted leaving orphan scheduling row", func(t *testing.T) {
		db, s := newDeletedDatasetTestDB(t)
		if err := db.Create(&entity.KnowledgeCompileDataset{
			DatasetID:  "kb-orphan",
			TenantID:   "tenant-1",
			ClaimOwner: "worker",
			ClaimToken: "tok-1",
			State:      DatasetStateRunning,
		}).Error; err != nil {
			t.Fatal(err)
		}
		if err := db.Create(&entity.KnowledgeCompileInflight{
			KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
				DatasetID: "kb-orphan", DocID: "doc-1", QueuePosition: 1, EventType: string(EventTypeCompleted),
			},
		}).Error; err != nil {
			t.Fatal(err)
		}

		called := false
		err := s.WithDatasetLock(t.Context(), "kb-orphan", func(string) error {
			called = true
			return nil
		})
		if !errors.Is(err, errDatasetDeleted) {
			t.Fatalf("WithDatasetLock err = %v, want errDatasetDeleted", err)
		}
		if called {
			t.Fatal("WithDatasetLock executed callback when knowledgebase row was missing")
		}
		assertCompileTablesZero(t, db, "kb-orphan")
	})

	t.Run("scheduling row deleted in table without knowledgebase creates no ghost row", func(t *testing.T) {
		s := newSQLTestScheduler(t)
		c := &Consumer{scheduler: s}
		called := false
		err := c.withWriteLock(t.Context(), "kb-1", "tok-live", func() error {
			called = true
			return nil
		})
		if !errors.Is(err, errClaimSuperseded) {
			t.Fatalf("withWriteLock err = %v, want errClaimSuperseded", err)
		}
		if called {
			t.Fatal("withWriteLock executed callback after scheduling row disappeared")
		}
		var count int64
		if err := s.db.Model(&entity.KnowledgeCompileDataset{}).Where("dataset_id = ?", "kb-1").Count(&count).Error; err != nil || count != 0 {
			t.Fatalf("withWriteLock recreated ghost knowledge_compile_docs row: count=%d err=%v", count, err)
		}
	})
}

type hookReader struct {
	products []kccommon.Product
	onLoad   func()
}

func (r *hookReader) LoadDocProducts(context.Context, string, string, string) ([]kccommon.Product, error) {
	return r.products, nil
}

func (r *hookReader) LoadDocProductsByDocs(_ context.Context, _, _ string, docIDs []string) (map[string][]kccommon.Product, error) {
	if r.onLoad != nil {
		r.onLoad()
	}
	out := make(map[string][]kccommon.Product, len(docIDs))
	for _, id := range docIDs {
		out[id] = nil
	}
	for _, p := range r.products {
		out[p.DocID] = append(out[p.DocID], p)
	}
	return out, nil
}

func (r *hookReader) LoadDocumentWikiPagesBySlugs(context.Context, string, string, []string) ([]kccommon.Product, error) {
	var pages []kccommon.Product
	for _, p := range r.products {
		if p.Variant == kccommon.VariantWiki && kccommon.MetaString(p.Meta, "kind") == "page" {
			pages = append(pages, p)
		}
	}
	return pages, nil
}

func (r *hookReader) LoadMergedWikiPages(context.Context, string, string) ([]kccommon.Product, error) {
	return nil, nil
}

func (r *hookReader) SearchSimilar(context.Context, string, string, kccommon.Variant, []float64, int, float64) (kccommon.Product, float64, error) {
	return kccommon.Product{}, 0, nil
}

type recordingContributionStore struct {
	mu          sync.Mutex
	puts        int
	deletes     int
	items       map[string]wikiDocumentContribution
	onBeforePut func()
}

func (s *recordingContributionStore) Get(_ context.Context, _, datasetID, documentID string) (wikiDocumentContribution, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	item, ok := s.items[datasetID+"\x00"+documentID]
	return item, ok, nil
}

func (s *recordingContributionStore) Put(_ context.Context, _, datasetID string, contribution wikiDocumentContribution) error {
	if s.onBeforePut != nil {
		s.onBeforePut()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.puts++
	if s.items == nil {
		s.items = map[string]wikiDocumentContribution{}
	}
	s.items[datasetID+"\x00"+contribution.DocumentID] = contribution
	return nil
}

func (s *recordingContributionStore) Delete(_ context.Context, _, datasetID, documentID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.deletes++
	delete(s.items, datasetID+"\x00"+documentID)
	return nil
}

func (s *recordingContributionStore) ClearDataset(context.Context, string, string) error {
	return nil
}

type noopBatchDeduper struct{}

func (noopBatchDeduper) Dedup(_ context.Context, candidates []kccommon.Product) ([]kccommon.Product, error) {
	return candidates, nil
}
func (noopBatchDeduper) Decide(_ context.Context, existing, _ kccommon.Product, _ float64) (kccommon.Product, bool, error) {
	return existing, false, nil
}
func (noopBatchDeduper) DecideBatch(_ context.Context, groups []MergeGroup) ([]MergeGroup, error) {
	return groups, nil
}

type hookWriter struct {
	fakeWriter
	writeStructureCalls int
}

func (w *hookWriter) WriteMergedStructure(ctx context.Context, tenant, kb string, buckets []StructureBucket) error {
	w.writeStructureCalls++
	return w.fakeWriter.WriteMergedStructure(ctx, tenant, kb, buckets)
}

func (w *hookWriter) DeleteMergedWikiPages(context.Context, string, string, []string) error {
	return nil
}

// TestConsumerProcessClaimAbortsWithoutGhostWritesWhenDatasetDeletedMidMerge
// reproduces the deprovision race: a batch is claimed while the dataset exists,
// then DELETE dataset commits before the consumer reaches its engine writes.
// None of the dataset-level writers or contribution stores may write to the
// engine, and no scheduling row may be recreated.
func TestConsumerProcessClaimAbortsWithoutGhostWritesWhenDatasetDeletedMidMerge(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-race", "tenant-1")

	if err := s.Publish(t.Context(), "tenant-1", "kb-race", "doc-1", string(EventTypeCompleted),
		[]string{"structure", "wiki"}, []string{kccommon.TaskTypeGraph, kccommon.TaskTypeWiki}); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	cr, ok, err := s.Claim(t.Context(), "kb-race")
	if err != nil || !ok {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}

	previousNav := nav.GetNavService()
	nav.SetNavService(&recordingNavService{})
	t.Cleanup(func() { nav.SetNavService(previousNav) })

	writer := &hookWriter{}
	contrib := &recordingContributionStore{}
	deletedOnce := sync.Once{}
	reader := &hookReader{
		products: []kccommon.Product{
			{
				ID:       "p-struct",
				TenantID: "tenant-1",
				DocID:    "doc-1",
				Variant:  kccommon.VariantStructure,
				Kind:     "knowledge_graph",
				Content:  `{"name":"EntityA","description":"desc"}`,
				Meta:     map[string]any{"name": "EntityA", "entity_type": "entity", "source_chunk_ids": []string{"c1"}},
			},
			wikiContributionTestProduct("entity-a", "body", "c1"),
		},
		onLoad: func() {
			deletedOnce.Do(func() {
				deleteTestDatasetRows(t, db, "kb-race")
			})
		},
	}

	consumer := NewConsumer(
		s,
		WithReader(reader),
		WithWriter(writer),
		withWikiContributionStore(contrib),
		WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
	)
	consumer.db = db

	consumer.processClaim(t.Context(), cr)

	if writer.writeStructureCalls != 0 {
		t.Fatalf("WriteMergedStructure ran %d times after dataset delete, want 0", writer.writeStructureCalls)
	}
	if writer.writeMergedCalls != 0 {
		t.Fatalf("WriteMerged ran %d times after dataset delete, want 0", writer.writeMergedCalls)
	}
	if writer.projectWikiGraphCalls != 0 {
		t.Fatalf("ProjectWikiGraph ran %d times after dataset delete, want 0", writer.projectWikiGraphCalls)
	}
	if contrib.puts != 0 || contrib.deletes != 0 {
		t.Fatalf("wiki contributions mutated after dataset delete: puts=%d deletes=%d", contrib.puts, contrib.deletes)
	}
	assertCompileTablesZero(t, db, "kb-race")
}

// afterLockClaimer wraps a Claimer and runs a hook immediately after a
// WithDatasetLock call commits, simulating DeleteDatasetTx landing between two
// locked write sections without re-entering SQLite inside an open transaction.
type afterLockClaimer struct {
	Claimer
	afterLock func()
}

func (a *afterLockClaimer) WithDatasetLock(ctx context.Context, datasetID string, fn func(claimToken string) error) error {
	err := a.Claimer.WithDatasetLock(ctx, datasetID, fn)
	if a.afterLock != nil {
		a.afterLock()
	}
	return err
}

// TestConsumerCommitWikiContributionsGuardedByWriteLock pins that even if a
// dataset is deleted right after ProjectWikiGraph completes, commitWikiContributions
// cannot ghost-write wiki_contribution_state rows into the engine.
func TestConsumerCommitWikiContributionsGuardedByWriteLock(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-contrib-race", "tenant-1")

	if err := s.Publish(t.Context(), "tenant-1", "kb-contrib-race", "doc-1", string(EventTypeCompleted),
		[]string{"wiki"}, []string{kccommon.TaskTypeWiki}); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	cr, ok, err := s.Claim(t.Context(), "kb-contrib-race")
	if err != nil || !ok {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}

	previousNav := nav.GetNavService()
	nav.SetNavService(&recordingNavService{})
	t.Cleanup(func() { nav.SetNavService(previousNav) })

	contrib := &recordingContributionStore{}
	writer := &hookWriter{}
	deletedAfterGraph := false
	wrapped := &afterLockClaimer{
		Claimer: s,
		afterLock: func() {
			if writer.projectWikiGraphCalls > 0 && !deletedAfterGraph {
				deletedAfterGraph = true
				deleteTestDatasetRows(t, db, "kb-contrib-race")
			}
		},
	}
	reader := &hookReader{
		products: []kccommon.Product{
			wikiContributionTestProduct("entity-b", "body", "c1"),
		},
	}

	consumer := NewConsumer(
		wrapped,
		WithReader(reader),
		WithWriter(writer),
		withWikiContributionStore(contrib),
		WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
	)
	consumer.db = db

	consumer.processClaim(t.Context(), cr)

	if !deletedAfterGraph {
		t.Fatal("test setup did not trigger dataset delete right after ProjectWikiGraph")
	}
	if contrib.puts != 0 || contrib.deletes != 0 {
		t.Fatalf("commitWikiContributions wrote to engine after dataset delete: puts=%d deletes=%d", contrib.puts, contrib.deletes)
	}
	assertCompileTablesZero(t, db, "kb-contrib-race")
}

func TestConsumerHeartbeatCancelsInflightBatchWhenDatasetDeleted(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-hb", "tenant-1")
	if err := s.Publish(t.Context(), "tenant-1", "kb-hb", "doc-1", string(EventTypeCompleted),
		[]string{"structure"}, []string{kccommon.TaskTypeGraph}); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	cr, ok, err := s.Claim(t.Context(), "kb-hb")
	if err != nil || !ok {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}

	started := make(chan struct{})
	ctxCancelled := make(chan struct{}, 1)
	slowReader := &blockingReader{
		onStart: func(ctx context.Context) {
			close(started)
			<-ctx.Done()
			ctxCancelled <- struct{}{}
		},
	}
	writer := &hookWriter{}
	consumer := NewConsumer(
		s,
		WithHeartbeat(15*time.Millisecond),
		WithReader(slowReader),
		WithWriter(writer),
		withWikiContributionStore(&recordingContributionStore{}),
	)
	consumer.db = db

	done := make(chan struct{})
	go func() {
		defer close(done)
		consumer.processClaim(t.Context(), cr)
	}()

	<-started
	deleteTestDatasetRows(t, db, "kb-hb")

	select {
	case <-ctxCancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("heartbeat loss did not cancel in-flight batch context")
	}
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("processClaim did not return promptly after dataset delete")
	}
	if writer.writeStructureCalls != 0 || writer.writeMergedCalls != 0 {
		t.Fatalf("cancelled batch still wrote to engine: struct=%d merged=%d", writer.writeStructureCalls, writer.writeMergedCalls)
	}
	assertCompileTablesZero(t, db, "kb-hb")
}

type blockingReader struct {
	onStart func(ctx context.Context)
}

func (r *blockingReader) LoadDocProducts(context.Context, string, string, string) ([]kccommon.Product, error) {
	return nil, nil
}
func (r *blockingReader) LoadDocProductsByDocs(ctx context.Context, _, _ string, _ []string) (map[string][]kccommon.Product, error) {
	r.onStart(ctx)
	return nil, ctx.Err()
}
func (r *blockingReader) SearchSimilar(context.Context, string, string, kccommon.Variant, []float64, int, float64) (kccommon.Product, float64, error) {
	return kccommon.Product{}, 0, nil
}

func TestSQLSchedulerAckRejectsDeletedDatasetAndCleansOrphan(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-ack", "tenant-1")
	if err := s.Publish(t.Context(), "tenant-1", "kb-ack", "doc-1", string(EventTypeCompleted), nil, nil); err != nil {
		t.Fatal(err)
	}
	cr, ok, err := s.Claim(t.Context(), "kb-ack")
	if err != nil || !ok {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}
	// Delete only knowledgebase to simulate an orphan scheduling row surviving until Ack.
	if err := db.Where("id = ?", "kb-ack").Delete(&entity.Knowledgebase{}).Error; err != nil {
		t.Fatal(err)
	}
	if _, err := s.Ack(t.Context(), "kb-ack", cr.Token, cr.Entries); !errors.Is(err, errDatasetDeleted) {
		t.Fatalf("Ack err = %v, want errDatasetDeleted", err)
	}
	assertCompileTablesZero(t, db, "kb-ack")
}

func TestWikiDirtySkipsAndCleansDeletedDataset(t *testing.T) {
	db, _ := newDeletedDatasetTestDB(t)
	prevDB := dao.DB
	dao.DB = db
	t.Cleanup(func() { dao.DB = prevDB })

	if err := MarkWikiDocumentDirty(t.Context(), "tenant-1", "kb-deleted", "doc-1", []string{"c1"}, 1); err != nil {
		t.Fatalf("MarkWikiDocumentDirty for deleted dataset: %v", err)
	}
	assertCompileTablesZero(t, db, "kb-deleted")

	// Seed an orphan wiki_document_dirty row for a deleted dataset and verify claimWikiDirty cleans it.
	if err := db.Create(&entity.WikiDocumentDirty{
		DocumentID:       "doc-orphan",
		DatasetID:        "kb-deleted",
		TenantID:         "tenant-1",
		Revision:         1,
		AffectedChunkIDs: `["c1"]`,
		RunAfter:         time.Now().Add(-time.Second),
		State:            entity.WikiDirtyStatePending,
	}).Error; err != nil {
		t.Fatal(err)
	}
	if _, ok, err := claimWikiDirty(t.Context(), db, "worker-1"); err != nil || ok {
		t.Fatalf("claimWikiDirty on deleted dataset: ok=%v err=%v, want false/nil", ok, err)
	}
	assertCompileTablesZero(t, db, "kb-deleted")
}
