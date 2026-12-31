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
	"fmt"
	"net/url"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	"ragflow/internal/common"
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
		&entity.Document{},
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

func seedTestDocument(t *testing.T, db *gorm.DB, kbID, tenantID, docID string) {
	t.Helper()
	if err := db.Exec(
		"INSERT INTO document (id, kb_id, name, parser_id, parser_config, type, created_by, suffix, location) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
		docID, kbID, "Doc "+docID, "general", "{}", "pdf", tenantID, "pdf", "",
	).Error; err != nil {
		t.Fatalf("seed document %s/%s: %v", kbID, docID, err)
	}
}

func deleteTestDatasetRows(t *testing.T, db *gorm.DB, kbID string) {
	t.Helper()
	var logIDs []string
	if err := db.Model(&entity.PipelineOperationLog{}).Where("kb_id = ?", kbID).Pluck("id", &logIDs).Error; err != nil {
		t.Fatalf("list dataset pipeline logs %s: %v", kbID, err)
	}
	if len(logIDs) > 0 {
		if err := db.Where("task_id IN ? OR pipeline_log_id IN ?", logIDs, logIDs).Delete(&entity.IngestionTaskLog{}).Error; err != nil {
			t.Fatalf("delete dataset task logs %s: %v", kbID, err)
		}
		if err := db.Where("id IN ?", logIDs).Delete(&entity.PipelineOperationLog{}).Error; err != nil {
			t.Fatalf("delete dataset pipeline logs %s: %v", kbID, err)
		}
	}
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

	t.Run("scheduling row deleted on live dataset creates no ghost row", func(t *testing.T) {
		s := newSQLTestScheduler(t)
		seedSQLSchedulerKBAndDocs(t, s.db, "tenant-1", "kb-1")
		c := &Consumer{scheduler: s}
		called := false
		err := c.runGuardedWrite(t.Context(), "tenant-1", "kb-1", "tok-live", func() error {
			called = true
			return nil
		})
		if !errors.Is(err, errClaimSuperseded) {
			t.Fatalf("runGuardedWrite err = %v, want errClaimSuperseded", err)
		}
		if called {
			t.Fatal("runGuardedWrite executed callback after scheduling row disappeared")
		}
		var count int64
		if err := s.db.Model(&entity.KnowledgeCompileDataset{}).Where("dataset_id = ?", "kb-1").Count(&count).Error; err != nil || count != 0 {
			t.Fatalf("runGuardedWrite recreated ghost knowledge_compile_docs row: count=%d err=%v", count, err)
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
	seedTestDocument(t, db, "kb-race", "tenant-1", "doc-1")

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
	seedTestDocument(t, db, "kb-contrib-race", "tenant-1", "doc-1")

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
	seedTestDocument(t, db, "kb-hb", "tenant-1", "doc-1")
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
	seedTestDocument(t, db, "kb-ack", "tenant-1", "doc-1")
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

// TestSQLSchedulerPublishFiltersNonDeleteEventsForDeletedOrForeignDocument pins
// that Publish silently drops late non-delete events (doc_completed/doc_enabled/
// doc_disabled) when the document no longer exists in the target dataset, while
// still allowing doc_deleted events for already-deleted documents.
func TestSQLSchedulerPublishFiltersNonDeleteEventsForDeletedOrForeignDocument(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-1", "tenant-1")
	seedTestKnowledgebase(t, db, "kb-2", "tenant-1")
	seedTestDocument(t, db, "kb-1", "tenant-1", "doc-live")
	seedTestDocument(t, db, "kb-2", "tenant-1", "doc-other")

	for _, eventType := range []EventType{EventTypeCompleted, EventTypeEnabled, EventTypeDisabled} {
		if err := s.Publish(t.Context(), "tenant-1", "kb-1", "doc-deleted", string(eventType), []string{"structure"}, []string{"Graph"}); err != nil {
			t.Fatalf("Publish %s for deleted doc returned error: %v", eventType, err)
		}
	}
	// Document belonging to a different dataset must also be dropped.
	if err := s.Publish(t.Context(), "tenant-1", "kb-1", "doc-other", string(EventTypeCompleted), []string{"structure"}, []string{"Graph"}); err != nil {
		t.Fatalf("Publish doc_completed for foreign doc returned error: %v", err)
	}
	assertCompileTablesZero(t, db, "kb-1")

	// doc_deleted for an already-deleted document must still enqueue so the
	// consumer can retract dataset-level products via StripMergedSources.
	if err := s.Publish(t.Context(), "tenant-1", "kb-1", "doc-deleted", string(EventTypeDeleted), []string{"structure"}, []string{"Graph"}); err != nil {
		t.Fatalf("Publish doc_deleted failed: %v", err)
	}
	// A late doc_completed arriving after doc_deleted must be ignored so it
	// cannot overwrite doc_deleted when reconciled in the same batch.
	if err := s.Publish(t.Context(), "tenant-1", "kb-1", "doc-deleted", string(EventTypeCompleted), []string{"structure"}, []string{"Graph"}); err != nil {
		t.Fatalf("late Publish doc_completed returned error: %v", err)
	}
	// Live document in the same dataset still publishes normally.
	if err := s.Publish(t.Context(), "tenant-1", "kb-1", "doc-live", string(EventTypeCompleted), []string{"structure"}, []string{"Graph"}); err != nil {
		t.Fatalf("Publish doc_completed for live doc failed: %v", err)
	}

	cr, ok, err := s.Claim(t.Context(), "kb-1")
	if err != nil || !ok {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}
	if len(cr.Entries) != 2 {
		t.Fatalf("claimed entries = %+v, want [doc-deleted/doc_deleted, doc-live/doc_completed]", cr.Entries)
	}
	if cr.Entries[0].DocID != "doc-deleted" || cr.Entries[0].EventType != string(EventTypeDeleted) {
		t.Fatalf("first entry = %+v, want doc-deleted/doc_deleted", cr.Entries[0])
	}
	if cr.Entries[1].DocID != "doc-live" || cr.Entries[1].EventType != string(EventTypeCompleted) {
		t.Fatalf("second entry = %+v, want doc-live/doc_completed", cr.Entries[1])
	}
}

// TestKnowledgeCompileHotPathsEmitNoHasTableQueries verifies that production
// scheduler, consumer, and wiki_dirty hot paths never issue GORM Migrator().HasTable
// reflection queries (sqlite_master / sqlite_schema / information_schema / SHOW TABLES).
func TestKnowledgeCompileHotPathsEmitNoHasTableQueries(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	prevDB := dao.DB
	dao.DB = db
	t.Cleanup(func() { dao.DB = prevDB })

	seedTestKnowledgebase(t, db, "kb-1", "tenant-1")
	seedTestDocument(t, db, "kb-1", "tenant-1", "doc-1")

	var schemaQueries []string
	recordSchemaSQL := func(tx *gorm.DB) {
		sqlStr := strings.ToLower(tx.Statement.SQL.String())
		if strings.Contains(sqlStr, "sqlite_master") ||
			strings.Contains(sqlStr, "sqlite_schema") ||
			strings.Contains(sqlStr, "information_schema") ||
			strings.Contains(sqlStr, "show tables") {
			schemaQueries = append(schemaQueries, tx.Statement.SQL.String())
		}
	}
	if err := db.Callback().Query().After("gorm:query").Register("detect_has_table_query", recordSchemaSQL); err != nil {
		t.Fatal(err)
	}
	if err := db.Callback().Raw().After("gorm:raw").Register("detect_has_table_raw", recordSchemaSQL); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = db.Callback().Query().Remove("detect_has_table_query")
		_ = db.Callback().Raw().Remove("detect_has_table_raw")
	})

	if err := s.Publish(t.Context(), "tenant-1", "kb-1", "doc-1", string(EventTypeCompleted), []string{"structure"}, []string{"Graph"}); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	cr, ok, err := s.TryClaim(t.Context())
	if err != nil || !ok {
		t.Fatalf("TryClaim: ok=%v err=%v", ok, err)
	}
	if alive, err := s.TouchClaim(t.Context(), "kb-1", cr.Token, time.Minute); err != nil || !alive {
		t.Fatalf("TouchClaim: alive=%v err=%v", alive, err)
	}
	if err := s.WithDatasetLock(t.Context(), "kb-1", func(string) error { return nil }); err != nil {
		t.Fatalf("WithDatasetLock: %v", err)
	}
	consumer := &Consumer{scheduler: s, db: db}
	if alive, err := consumer.datasetExists(t.Context(), "kb-1"); err != nil || !alive {
		t.Fatalf("datasetExists: alive=%v err=%v", alive, err)
	}
	if _, err := s.Ack(t.Context(), "kb-1", cr.Token, cr.Entries); err != nil {
		t.Fatalf("Ack: %v", err)
	}
	if err := MarkWikiDocumentDirtyNow(t.Context(), "tenant-1", "kb-1", "doc-1", []string{"c1"}, 1); err != nil {
		t.Fatalf("MarkWikiDocumentDirtyNow: %v", err)
	}
	if _, ok, err := claimWikiDirty(t.Context(), db, "worker-1"); err != nil || !ok {
		t.Fatalf("claimWikiDirty: ok=%v err=%v", ok, err)
	}
	if len(schemaQueries) != 0 {
		t.Fatalf("hot paths emitted HasTable reflection SQL: %v", schemaQueries)
	}
}

type lockStateObserverClaimer struct {
	Claimer
	inLock atomic.Bool
}

func (o *lockStateObserverClaimer) WithDatasetLock(ctx context.Context, datasetID string, fn func(claimToken string) error) error {
	return o.Claimer.WithDatasetLock(ctx, datasetID, func(claimToken string) error {
		o.inLock.Store(true)
		defer o.inLock.Store(false)
		return fn(claimToken)
	})
}

type lockAssertingWriter struct {
	fakeWriter
	t        *testing.T
	inLock   *atomic.Bool
	calls    int
	onWrite  func()
	onCommit func()
}

func (w *lockAssertingWriter) assertUnlocked(op string) {
	w.calls++
	if w.inLock.Load() {
		w.t.Errorf("%s executed while DB dataset lock was held", op)
	}
}

func (w *lockAssertingWriter) DeleteDocLevelForDocs(ctx context.Context, tenant, kb string, docs []string) error {
	w.assertUnlocked("DeleteDocLevelForDocs")
	return w.fakeWriter.DeleteDocLevelForDocs(ctx, tenant, kb, docs)
}
func (w *lockAssertingWriter) StripMergedSources(ctx context.Context, tenant, kb string, docs []string) error {
	w.assertUnlocked("StripMergedSources")
	return w.fakeWriter.StripMergedSources(ctx, tenant, kb, docs)
}
func (w *lockAssertingWriter) DeleteStructureForDocs(ctx context.Context, tenant, kb string, docs []string) error {
	w.assertUnlocked("DeleteStructureForDocs")
	return w.fakeWriter.DeleteStructureForDocs(ctx, tenant, kb, docs)
}
func (w *lockAssertingWriter) WriteMergedStructure(ctx context.Context, tenant, kb string, buckets []StructureBucket) error {
	w.assertUnlocked("WriteMergedStructure")
	return w.fakeWriter.WriteMergedStructure(ctx, tenant, kb, buckets)
}
func (w *lockAssertingWriter) WriteMerged(ctx context.Context, tenant, kb string, products []kccommon.Product) error {
	w.assertUnlocked("WriteMerged")
	if w.onWrite != nil {
		w.onWrite()
	}
	return w.fakeWriter.WriteMerged(ctx, tenant, kb, products)
}
func (w *lockAssertingWriter) ProjectWikiGraph(ctx context.Context, tenant, kb string) error {
	w.assertUnlocked("ProjectWikiGraph")
	return w.fakeWriter.ProjectWikiGraph(ctx, tenant, kb)
}
func (w *lockAssertingWriter) DeleteMergedWikiPages(context.Context, string, string, []string) error {
	w.assertUnlocked("DeleteMergedWikiPages")
	return nil
}

type purgeTrackingEngine struct {
	fakeEngine
	mu       sync.Mutex
	rows     []map[string]interface{}
	delCalls []struct {
		cond      map[string]interface{}
		indexName string
		datasetID string
	}
}

func (e *purgeTrackingEngine) InsertChunks(_ context.Context, chunks []map[string]interface{}, indexName, datasetID, _ string) ([]string, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, ch := range chunks {
		cp := make(map[string]interface{}, len(ch)+1)
		for k, v := range ch {
			cp[k] = v
		}
		cp["_index"] = indexName
		if _, ok := cp["kb_id"]; !ok {
			cp["kb_id"] = datasetID
		}
		e.rows = append(e.rows, cp)
	}
	return nil, nil
}

func (e *purgeTrackingEngine) DeleteChunks(_ context.Context, condition map[string]interface{}, indexName, datasetID string) (int64, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.delCalls = append(e.delCalls, struct {
		cond      map[string]interface{}
		indexName string
		datasetID string
	}{cond: condition, indexName: indexName, datasetID: datasetID})
	kept := e.rows[:0]
	var removed int64
	for _, row := range e.rows {
		if row["_index"] == indexName && row["kb_id"] == datasetID {
			if wantKB, ok := condition["kb_id"].(string); ok && len(condition) == 1 && wantKB == datasetID {
				removed++
				continue
			}
		}
		kept = append(kept, row)
	}
	e.rows = kept
	return removed, nil
}

func (e *purgeTrackingEngine) countForKB(kbID string) int {
	e.mu.Lock()
	defer e.mu.Unlock()
	n := 0
	for _, row := range e.rows {
		if row["kb_id"] == kbID {
			n++
		}
	}
	return n
}

// TestConsumerGuardedWritesReleaseDBLockBeforeEngineIO pins that no remote ES
// writer or wiki contribution commit executes while the DB WithDatasetLock
// transaction/row lock is held.
func TestConsumerGuardedWritesReleaseDBLockBeforeEngineIO(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-unlocked", "tenant-1")
	seedTestDocument(t, db, "kb-unlocked", "tenant-1", "doc-1")

	if err := s.Publish(t.Context(), "tenant-1", "kb-unlocked", "doc-1", string(EventTypeCompleted),
		[]string{"structure", "wiki"}, []string{kccommon.TaskTypeGraph, kccommon.TaskTypeWiki}); err != nil {
		t.Fatal(err)
	}
	if err := s.Publish(t.Context(), "tenant-1", "kb-unlocked", "doc-gone", string(EventTypeDeleted),
		[]string{"structure"}, []string{kccommon.TaskTypeGraph}); err != nil {
		t.Fatal(err)
	}
	cr, ok, err := s.Claim(t.Context(), "kb-unlocked")
	if err != nil || !ok {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}

	previousNav := nav.GetNavService()
	nav.SetNavService(&recordingNavService{})
	t.Cleanup(func() { nav.SetNavService(previousNav) })

	observer := &lockStateObserverClaimer{Claimer: s}
	writer := &lockAssertingWriter{t: t, inLock: &observer.inLock}
	contrib := &recordingContributionStore{
		onBeforePut: func() {
			if observer.inLock.Load() {
				t.Errorf("commitWikiContributions Put executed while DB dataset lock was held")
			}
		},
	}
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
	}

	consumer := NewConsumer(
		observer,
		WithReader(reader),
		WithWriter(writer),
		withWikiContributionStore(contrib),
		WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
	)
	consumer.db = db

	consumer.processClaim(t.Context(), cr)

	if writer.calls == 0 || contrib.puts == 0 {
		t.Fatalf("expected writer and contribution writes to run unlocked: writerCalls=%d contribPuts=%d", writer.calls, contrib.puts)
	}
}

// TestConsumerPurgesGhostEngineDataWhenDatasetDeletedDuringEngineWrite verifies
// the segmented short-tx fence + fallback exact-kb_id ES purge: when a dataset
// is deleted concurrently WHILE an unlocked ES write (WriteMerged or
// commitWikiContributions) is executing, the post-write DB fence detects
// errDatasetDeleted, immediately runs DeleteChunks({"kb_id": kb}) outside any
// DB lock to wipe the ghost rows (leaving sibling datasets intact), and
// finalizes the running dataset_log.
func TestConsumerPurgesGhostEngineDataWhenDatasetDeletedDuringEngineWrite(t *testing.T) {
	for _, phase := range []string{"during_write_merged", "during_commit_wiki_contributions"} {
		t.Run(phase, func(t *testing.T) {
			db, s := newDeletedDatasetTestDB(t)
			seedTestKnowledgebase(t, db, "kb-ghost", "tenant-1")
			seedTestKnowledgebase(t, db, "kb-sibling", "tenant-1")
			seedTestDocument(t, db, "kb-ghost", "tenant-1", "doc-1")

			if err := s.Publish(t.Context(), "tenant-1", "kb-ghost", "doc-1", string(EventTypeCompleted),
				[]string{"wiki"}, []string{kccommon.TaskTypeWiki}); err != nil {
				t.Fatal(err)
			}
			cr, ok, err := s.Claim(t.Context(), "kb-ghost")
			if err != nil || !ok {
				t.Fatalf("Claim: ok=%v err=%v", ok, err)
			}

			previousNav := nav.GetNavService()
			nav.SetNavService(&recordingNavService{})
			t.Cleanup(func() { nav.SetNavService(previousNav) })

			eng := &purgeTrackingEngine{
				rows: []map[string]interface{}{
					{"_index": "ragflow_tenant-1", "id": "sibling-row", "kb_id": "kb-sibling"},
				},
			}
			observer := &lockStateObserverClaimer{Claimer: s}
			writer := &lockAssertingWriter{t: t, inLock: &observer.inLock}
			contrib := &recordingContributionStore{}
			if phase == "during_write_merged" {
				writer.onWrite = func() {
					// Simulate an ES row landing in the shared tenant index while
					// DeleteDatasetTx commits concurrently (possible with 0ms lock
					// wait because no DB transaction is held during WriteMerged).
					_, _ = eng.InsertChunks(t.Context(), []map[string]interface{}{
						{"id": "ghost-merged", "kb_id": "kb-ghost"},
					}, "ragflow_tenant-1", "kb-ghost", "")
					deleteTestDatasetRows(t, db, "kb-ghost")
				}
			} else {
				contrib.onBeforePut = func() {
					_, _ = eng.InsertChunks(t.Context(), []map[string]interface{}{
						{"id": "ghost-contrib", "kb_id": "kb-ghost"},
					}, "ragflow_tenant-1", "kb-ghost", "")
					deleteTestDatasetRows(t, db, "kb-ghost")
				}
			}

			reader := &hookReader{
				products: []kccommon.Product{
					wikiContributionTestProduct("entity-ghost", "body", "c1"),
				},
			}
			consumer := NewConsumer(
				observer,
				WithReader(reader),
				WithWriter(writer),
				withWikiContributionStore(contrib),
				WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
			)
			consumer.db = db
			consumer.docEngine = eng

			consumer.processClaim(t.Context(), cr)

			if eng.countForKB("kb-ghost") != 0 {
				t.Fatalf("ghost rows for deleted kb-ghost survived after fallback purge: count=%d", eng.countForKB("kb-ghost"))
			}
			if eng.countForKB("kb-sibling") != 1 {
				t.Fatalf("sibling dataset rows were damaged: count=%d, want 1", eng.countForKB("kb-sibling"))
			}
			foundExactPurge := false
			for _, call := range eng.delCalls {
				if call.indexName == "ragflow_tenant-1" && call.datasetID == "kb-ghost" &&
					len(call.cond) == 1 && call.cond["kb_id"] == "kb-ghost" {
					foundExactPurge = true
				}
			}
			if !foundExactPurge {
				t.Fatalf("expected exact kb_id fallback DeleteChunks sweep, got calls=%+v", eng.delCalls)
			}
			assertCompileTablesZero(t, db, "kb-ghost")
			assertNoRunningDatasetLogs(t, db, "kb-ghost")
		})
	}
}

func assertNoRunningDatasetLogs(t *testing.T, db *gorm.DB, kbID string) {
	t.Helper()
	var plogCount int64
	if err := db.Model(&entity.PipelineOperationLog{}).Where("kb_id = ?", kbID).Count(&plogCount).Error; err != nil {
		t.Fatalf("query dataset logs for %s: %v", kbID, err)
	}
	if plogCount != 0 {
		t.Fatalf("expected 0 orphan PipelineOperationLog rows for deleted dataset %s, got %d", kbID, plogCount)
	}
	var tlogCount int64
	if err := db.Model(&entity.IngestionTaskLog{}).Count(&tlogCount).Error; err != nil {
		t.Fatalf("query ingestion task logs for %s: %v", kbID, err)
	}
	if tlogCount != 0 {
		t.Fatalf("expected 0 orphan IngestionTaskLog rows after deleted dataset %s exit, got %d", kbID, tlogCount)
	}
}

// TestConsumerFinalizesDatasetLogWhenDatasetDeleted verifies that all three
// deleted-dataset early-exit paths in processClaim (heartbeat loss, mid-batch
// errDatasetDeleted, and Ack errDatasetDeleted) purge any raced dataset log rows
// and never re-insert orphan PipelineOperationLog or IngestionTaskLog rows.
func TestConsumerFinalizesDatasetLogWhenDatasetDeleted(t *testing.T) {
	t.Run("mid-batch errDatasetDeleted", func(t *testing.T) {
		db, s := newDeletedDatasetTestDB(t)
		seedTestKnowledgebase(t, db, "kb-log-batch", "tenant-1")
		seedTestDocument(t, db, "kb-log-batch", "tenant-1", "doc-1")
		if err := s.Publish(t.Context(), "tenant-1", "kb-log-batch", "doc-1", string(EventTypeCompleted),
			[]string{"structure"}, []string{kccommon.TaskTypeGraph}); err != nil {
			t.Fatal(err)
		}
		cr, ok, err := s.Claim(t.Context(), "kb-log-batch")
		if err != nil || !ok {
			t.Fatalf("Claim: ok=%v err=%v", ok, err)
		}
		previousNav := nav.GetNavService()
		nav.SetNavService(&recordingNavService{})
		t.Cleanup(func() { nav.SetNavService(previousNav) })

		reader := &hookReader{
			products: []kccommon.Product{{
				ID: "p-1", TenantID: "tenant-1", DocID: "doc-1",
				Variant: kccommon.VariantStructure, Kind: "knowledge_graph",
				Content: `{"name":"E","description":"d"}`,
				Meta:    map[string]any{"name": "E", "entity_type": "entity"},
			}},
			onLoad: func() { deleteTestDatasetRows(t, db, "kb-log-batch") },
		}
		consumer := NewConsumer(
			s,
			WithReader(reader),
			WithWriter(&hookWriter{}),
			withWikiContributionStore(&recordingContributionStore{}),
			WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
		)
		consumer.db = db
		consumer.processClaim(t.Context(), cr)
		assertNoRunningDatasetLogs(t, db, "kb-log-batch")
	})

	t.Run("heartbeat loss after dataset delete", func(t *testing.T) {
		db, s := newDeletedDatasetTestDB(t)
		seedTestKnowledgebase(t, db, "kb-log-hb", "tenant-1")
		seedTestDocument(t, db, "kb-log-hb", "tenant-1", "doc-1")
		if err := s.Publish(t.Context(), "tenant-1", "kb-log-hb", "doc-1", string(EventTypeCompleted),
			[]string{"structure"}, []string{kccommon.TaskTypeGraph}); err != nil {
			t.Fatal(err)
		}
		cr, ok, err := s.Claim(t.Context(), "kb-log-hb")
		if err != nil || !ok {
			t.Fatalf("Claim: ok=%v err=%v", ok, err)
		}
		started := make(chan struct{})
		slowReader := &blockingReader{
			onStart: func(ctx context.Context) {
				close(started)
				<-ctx.Done()
			},
		}
		consumer := NewConsumer(
			s,
			WithHeartbeat(15*time.Millisecond),
			WithReader(slowReader),
			WithWriter(&hookWriter{}),
			withWikiContributionStore(&recordingContributionStore{}),
		)
		consumer.db = db
		done := make(chan struct{})
		go func() {
			defer close(done)
			consumer.processClaim(t.Context(), cr)
		}()
		<-started
		deleteTestDatasetRows(t, db, "kb-log-hb")
		<-done
		assertNoRunningDatasetLogs(t, db, "kb-log-hb")
	})

	t.Run("ack errDatasetDeleted", func(t *testing.T) {
		db, s := newDeletedDatasetTestDB(t)
		seedTestKnowledgebase(t, db, "kb-log-ack", "tenant-1")
		seedTestDocument(t, db, "kb-log-ack", "tenant-1", "doc-1")
		if err := s.Publish(t.Context(), "tenant-1", "kb-log-ack", "doc-1", string(EventTypeCompleted),
			[]string{"wiki"}, []string{kccommon.TaskTypeWiki}); err != nil {
			t.Fatal(err)
		}
		cr, ok, err := s.Claim(t.Context(), "kb-log-ack")
		if err != nil || !ok {
			t.Fatalf("Claim: ok=%v err=%v", ok, err)
		}
		previousNav := nav.GetNavService()
		nav.SetNavService(&recordingNavService{})
		t.Cleanup(func() { nav.SetNavService(previousNav) })

		// Delete the dataset right before Ack runs.
		ackHook := &beforeAckClaimer{
			Claimer:   s,
			beforeAck: func() { deleteTestDatasetRows(t, db, "kb-log-ack") },
		}
		consumer := NewConsumer(
			ackHook,
			WithReader(&hookReader{}),
			WithWriter(&hookWriter{}),
			withWikiContributionStore(&recordingContributionStore{}),
			WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
		)
		consumer.db = db
		consumer.processClaim(t.Context(), cr)
		assertNoRunningDatasetLogs(t, db, "kb-log-ack")
	})
}

type beforeAckClaimer struct {
	Claimer
	beforeAck func()
}

func (b *beforeAckClaimer) Ack(ctx context.Context, datasetID, token string, batch []BacklogEntry) (int, error) {
	if b.beforeAck != nil {
		b.beforeAck()
	}
	return b.Claimer.Ack(ctx, datasetID, token, batch)
}

type retractionRecordingWriter struct {
	fakeWriter
	deletedDocLevel []string
	strippedSources []string
	deletedStruct   []string
}

func (w *retractionRecordingWriter) DeleteDocLevelForDocs(_ context.Context, _, _ string, docs []string) error {
	w.deletedDocLevel = append(w.deletedDocLevel, docs...)
	return nil
}

func (w *retractionRecordingWriter) StripMergedSources(_ context.Context, _, _ string, docs []string) error {
	w.strippedSources = append(w.strippedSources, docs...)
	return nil
}

func (w *retractionRecordingWriter) DeleteStructureForDocs(_ context.Context, _, _ string, docs []string) error {
	w.deletedStruct = append(w.deletedStruct, docs...)
	return nil
}

func (w *retractionRecordingWriter) DeleteMergedWikiPages(context.Context, string, string, []string) error {
	return nil
}

// TestConsumerProcessBatchTombstoneWinsOverLateCompletedInSameBatch pins that
// once doc_deleted appears for a document in a batch, no subsequent non-delete
// event (such as a late doc_completed published before document row deletion)
// in the same batch can overwrite it and bypass StripMergedSources.
func TestConsumerProcessBatchTombstoneWinsOverLateCompletedInSameBatch(t *testing.T) {
	cases := []struct {
		name    string
		entries []BacklogEntry
	}{
		{
			name: "doc_deleted followed by late doc_completed",
			entries: []BacklogEntry{
				{DocID: "doc-del", EventType: string(EventTypeDeleted), Variants: []string{"structure"}},
				{DocID: "doc-del", EventType: string(EventTypeCompleted), Variants: []string{"structure"}},
				{DocID: "doc-live", EventType: string(EventTypeCompleted), Variants: []string{"structure"}},
			},
		},
		{
			name: "doc_completed then doc_deleted then late doc_completed and doc_enabled",
			entries: []BacklogEntry{
				{DocID: "doc-del", EventType: string(EventTypeCompleted), Variants: []string{"structure"}},
				{DocID: "doc-del", EventType: string(EventTypeDeleted), Variants: []string{"structure"}},
				{DocID: "doc-del", EventType: string(EventTypeCompleted), Variants: []string{"structure"}},
				{DocID: "doc-del", EventType: string(EventTypeEnabled), Variants: []string{"structure"}},
				{DocID: "doc-live", EventType: string(EventTypeCompleted), Variants: []string{"structure"}},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			db, _ := newDeletedDatasetTestDB(t)
			seedTestKnowledgebase(t, db, "kb-tomb", "tenant-1")
			// Seed BOTH docs in DB to emulate the exact narrow window where
			// document_crud.go published doc_deleted before deleting the document row.
			seedTestDocument(t, db, "kb-tomb", "tenant-1", "doc-del")
			seedTestDocument(t, db, "kb-tomb", "tenant-1", "doc-live")

			previousNav := nav.GetNavService()
			navRec := &recordingNavService{}
			nav.SetNavService(navRec)
			t.Cleanup(func() { nav.SetNavService(previousNav) })

			writer := &retractionRecordingWriter{}
			reader := &hookReader{
				products: []kccommon.Product{
					{
						ID: "p-del", TenantID: "tenant-1", DocID: "doc-del",
						Variant: kccommon.VariantStructure, Kind: "knowledge_graph",
						Content: `{"name":"DeletedEntity","description":"must not merge"}`,
						Meta:    map[string]any{"name": "DeletedEntity", "entity_type": "entity", "source_chunk_ids": []string{"c-del"}},
					},
					{
						ID: "p-live", TenantID: "tenant-1", DocID: "doc-live",
						Variant: kccommon.VariantStructure, Kind: "knowledge_graph",
						Content: `{"name":"LiveEntity","description":"must merge"}`,
						Meta:    map[string]any{"name": "LiveEntity", "entity_type": "entity", "source_chunk_ids": []string{"c-live"}},
					},
				},
			}
			consumer := NewConsumer(
				NewFakeScheduler(),
				WithReader(reader),
				WithWriter(writer),
				withWikiContributionStore(&recordingContributionStore{}),
				WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
			)
			consumer.db = db

			if err := consumer.processBatch(t.Context(), "tenant-1", "kb-tomb", "", tc.entries, nil); err != nil {
				t.Fatalf("processBatch: %v", err)
			}

			if !slices.Equal(writer.deletedDocLevel, []string{"doc-del"}) {
				t.Fatalf("DeleteDocLevelForDocs = %v, want [doc-del]", writer.deletedDocLevel)
			}
			if !slices.Equal(writer.strippedSources, []string{"doc-del"}) {
				t.Fatalf("StripMergedSources = %v, want [doc-del]", writer.strippedSources)
			}
			if !slices.Equal(writer.deletedStruct, []string{"doc-del"}) {
				t.Fatalf("DeleteStructureForDocs = %v, want [doc-del]", writer.deletedStruct)
			}
			if len(writer.buckets) != 1 || writer.buckets[0].Name != "LiveEntity" {
				t.Fatalf("WriteMergedStructure buckets = %+v, want only LiveEntity", writer.buckets)
			}
		})
	}
}

// TestConsumerProcessBatchTreatsMissingDocumentRowAsDeleted pins that when a
// batch carries a non-delete event (doc_completed/doc_enabled) for a document
// whose row no longer exists in the document table, processBatch treats it as
// deleted (runs StripMergedSources and retraction instead of merging stale
// contributions).
func TestConsumerProcessBatchTreatsMissingDocumentRowAsDeleted(t *testing.T) {
	db, _ := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-missing-doc", "tenant-1")
	seedTestDocument(t, db, "kb-missing-doc", "tenant-1", "doc-live")
	// Deliberately do NOT seed doc-gone or doc-gone-enabled in document table.

	previousNav := nav.GetNavService()
	navRec := &recordingNavService{}
	nav.SetNavService(navRec)
	t.Cleanup(func() { nav.SetNavService(previousNav) })

	writer := &retractionRecordingWriter{}
	reader := &hookReader{
		products: []kccommon.Product{
			{
				ID: "p-gone", TenantID: "tenant-1", DocID: "doc-gone",
				Variant: kccommon.VariantStructure, Kind: "knowledge_graph",
				Content: `{"name":"GhostEntity","description":"must not merge"}`,
				Meta:    map[string]any{"name": "GhostEntity", "entity_type": "entity", "source_chunk_ids": []string{"c-gone"}},
			},
			{
				ID: "p-live", TenantID: "tenant-1", DocID: "doc-live",
				Variant: kccommon.VariantStructure, Kind: "knowledge_graph",
				Content: `{"name":"LiveEntity","description":"must merge"}`,
				Meta:    map[string]any{"name": "LiveEntity", "entity_type": "entity", "source_chunk_ids": []string{"c-live"}},
			},
		},
	}
	consumer := NewConsumer(
		NewFakeScheduler(),
		WithReader(reader),
		WithWriter(writer),
		withWikiContributionStore(&recordingContributionStore{}),
		WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
	)
	consumer.db = db

	entries := []BacklogEntry{
		{DocID: "doc-gone", EventType: string(EventTypeCompleted), Variants: []string{"structure"}},
		{DocID: "doc-gone-enabled", EventType: string(EventTypeEnabled), Variants: []string{"structure"}},
		{DocID: "doc-live", EventType: string(EventTypeCompleted), Variants: []string{"structure"}},
	}
	if err := consumer.processBatch(t.Context(), "tenant-1", "kb-missing-doc", "", entries, nil); err != nil {
		t.Fatalf("processBatch: %v", err)
	}

	wantDeleted := []string{"doc-gone", "doc-gone-enabled"}
	if !slices.Equal(writer.deletedDocLevel, wantDeleted) {
		t.Fatalf("DeleteDocLevelForDocs = %v, want %v", writer.deletedDocLevel, wantDeleted)
	}
	if !slices.Equal(writer.strippedSources, wantDeleted) {
		t.Fatalf("StripMergedSources = %v, want %v", writer.strippedSources, wantDeleted)
	}
	if !slices.Equal(writer.deletedStruct, wantDeleted) {
		t.Fatalf("DeleteStructureForDocs = %v, want %v", writer.deletedStruct, wantDeleted)
	}
	if len(writer.buckets) != 1 || writer.buckets[0].Name != "LiveEntity" {
		t.Fatalf("WriteMergedStructure buckets = %+v, want only LiveEntity", writer.buckets)
	}
}

type drainOrderTrackingEngine struct {
	purgeTrackingEngine
	activeInserts     atomic.Int32
	insertCalls       atomic.Int32
	deleteCalls       atomic.Int32
	activeAtDelete    atomic.Int32
	twoStarted        chan struct{}
	twoStartedOnce    sync.Once
	cancelObserved    chan struct{}
	cancelOnce        sync.Once
	allowInsertFinish chan struct{}
}

func (e *drainOrderTrackingEngine) GetType() string { return "elasticsearch" }

func (e *drainOrderTrackingEngine) InsertChunks(ctx context.Context, chunks []map[string]interface{}, indexName, datasetID, _ string) ([]string, error) {
	e.activeInserts.Add(1)
	defer e.activeInserts.Add(-1)
	if e.insertCalls.Add(1) >= 2 {
		e.twoStartedOnce.Do(func() { close(e.twoStarted) })
	}
	// Simulate an in-flight ES HTTP bulk write that has already been sent on the
	// wire: wait until ctx cancels (if it does) and then finish writing after
	// allowInsertFinish closes, modelling a write landing tens of milliseconds
	// after batchCtx cancellation.
	select {
	case <-ctx.Done():
		e.cancelOnce.Do(func() { close(e.cancelObserved) })
	case <-e.allowInsertFinish:
	}
	<-e.allowInsertFinish
	return e.purgeTrackingEngine.InsertChunks(ctx, chunks, indexName, datasetID, "")
}

func (e *drainOrderTrackingEngine) DeleteChunks(ctx context.Context, condition map[string]interface{}, indexName, datasetID string) (int64, error) {
	e.activeAtDelete.Store(e.activeInserts.Load())
	e.deleteCalls.Add(1)
	return e.purgeTrackingEngine.DeleteChunks(ctx, condition, indexName, datasetID)
}

// TestConsumerDrainsInFlightEngineWritesBeforeDeletedDatasetPurge verifies that
// when heartbeat loss / dataset deletion cancels batchCtx mid-WriteMergedStructure,
// queued write shards are evicted immediately, already-started in-flight
// InsertChunks workers are deterministically drained first, and the fallback
// DeleteChunks({"kb_id": kb}) sweep runs strictly AFTER the last in-flight
// InsertChunks returns — leaving 0 ghost rows.
func TestConsumerDrainsInFlightEngineWritesBeforeDeletedDatasetPurge(t *testing.T) {
	prevWorkers := compilerPool.Stats().DesiredWorkers
	SetCompilerConcurrency(2)
	t.Cleanup(func() { SetCompilerConcurrency(prevWorkers) })

	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-drain", "tenant-1")
	seedTestKnowledgebase(t, db, "kb-sibling", "tenant-1")
	seedTestDocument(t, db, "kb-drain", "tenant-1", "doc-1")

	if err := s.Publish(t.Context(), "tenant-1", "kb-drain", "doc-1", string(EventTypeCompleted),
		[]string{"structure"}, []string{kccommon.TaskTypeGraph}); err != nil {
		t.Fatal(err)
	}
	cr, ok, err := s.Claim(t.Context(), "kb-drain")
	if err != nil || !ok {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}

	previousNav := nav.GetNavService()
	nav.SetNavService(&recordingNavService{})
	t.Cleanup(func() { nav.SetNavService(previousNav) })

	// 450 distinct entities -> 451 rows (including kg_build_meta) -> 3 shards of
	// 200+200+51 on the 2-worker compilerPool (2 in-flight, 1 queued).
	products := make([]kccommon.Product, 0, 450)
	for i := range 450 {
		name := fmt.Sprintf("Entity_%03d", i)
		products = append(products, kccommon.Product{
			ID:       fmt.Sprintf("p-%03d", i),
			TenantID: "tenant-1",
			DocID:    "doc-1",
			Variant:  kccommon.VariantStructure,
			Kind:     "knowledge_graph",
			Content:  fmt.Sprintf(`{"name":%q,"description":"desc %d"}`, name, i),
			Meta:     map[string]any{"name": name, "entity_type": "entity", "source_chunk_ids": []string{"c1"}},
		})
	}

	eng := &drainOrderTrackingEngine{
		purgeTrackingEngine: purgeTrackingEngine{
			rows: []map[string]interface{}{
				{"_index": "ragflow_tenant-1", "id": "sibling-row", "kb_id": "kb-sibling"},
			},
		},
		twoStarted:        make(chan struct{}),
		cancelObserved:    make(chan struct{}),
		allowInsertFinish: make(chan struct{}),
	}
	t.Cleanup(func() {
		select {
		case <-eng.allowInsertFinish:
		default:
			close(eng.allowInsertFinish)
		}
	})

	writer := engineWriter{
		eng:             eng,
		db:              db,
		resolveLanguage: func(context.Context, string) (string, error) { return "English", nil },
	}
	consumer := NewConsumer(
		s,
		WithHeartbeat(15*time.Millisecond),
		WithReader(&hookReader{products: products}),
		WithWriter(writer),
		withWikiContributionStore(&recordingContributionStore{}),
		WithDeduperFactory(func(context.Context, string) (Deduper, error) { return noopBatchDeduper{}, nil }),
	)
	consumer.db = db
	consumer.docEngine = eng

	done := make(chan struct{})
	go func() {
		defer close(done)
		consumer.processClaim(t.Context(), cr)
	}()

	// Wait until both pool workers are actively inside InsertChunks (shard 3 is queued).
	select {
	case <-eng.twoStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for 2 InsertChunks workers to start")
	}

	// Delete dataset so heartbeat TouchClaim fails and cancels batchCtx.
	deleteTestDatasetRows(t, db, "kb-drain")

	select {
	case <-eng.cancelObserved:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for heartbeat cancellation to reach in-flight InsertChunks")
	}

	// Keep in-flight InsertChunks blocked for 50ms after cancellation: the
	// fallback DeleteChunks sweep MUST NOT fire yet!
	time.Sleep(50 * time.Millisecond)
	if got := eng.deleteCalls.Load(); got != 0 {
		t.Fatalf("DeleteChunks ran %d times BEFORE in-flight InsertChunks drained", got)
	}

	// Allow the 2 in-flight InsertChunks workers to finish writing their delayed
	// ghost chunks and return.
	close(eng.allowInsertFinish)

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("processClaim did not finish after in-flight writes returned")
	}

	if got := eng.deleteCalls.Load(); got == 0 {
		t.Fatal("expected exact kb_id fallback DeleteChunks sweep to run after drain")
	}
	if got := eng.activeAtDelete.Load(); got != 0 {
		t.Fatalf("active InsertChunks at DeleteChunks time = %d, want 0", got)
	}
	if got := eng.insertCalls.Load(); got != 2 {
		t.Fatalf("InsertChunks calls = %d, want 2 (queued 3rd shard must be evicted)", got)
	}
	if got := eng.countForKB("kb-drain"); got != 0 {
		t.Fatalf("ghost rows for deleted kb-drain survived after drain+purge: count=%d", got)
	}
	if got := eng.countForKB("kb-sibling"); got != 1 {
		t.Fatalf("sibling dataset rows were damaged: count=%d, want 1", got)
	}
	assertCompileTablesZero(t, db, "kb-drain")
	assertNoRunningDatasetLogs(t, db, "kb-drain")
}

func TestDatasetCompileLogSkipsInsertOrReviveWhenKnowledgebaseDeleted(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	consumer := NewConsumer(s)
	consumer.db = db

	entries := []BacklogEntry{{
		DocID:     "doc-1",
		EventType: string(EventTypeCompleted),
		Variants:  []string{"wiki"},
		TaskTypes: []string{kccommon.TaskTypeWiki},
	}}
	if err := consumer.startDatasetCompileLog(t.Context(), "tenant-1", "kb-already-gone", "tok-1", entries); err != nil {
		t.Fatalf("startDatasetCompileLog on deleted kb: %v", err)
	}
	if err := consumer.updateDatasetCompileLog(t.Context(), "tok-1", []string{kccommon.TaskTypeWiki}, 0.5, "midway"); err != nil {
		t.Fatalf("updateDatasetCompileLog on deleted kb: %v", err)
	}
	if err := consumer.finishDatasetCompileLog(t.Context(), "tok-1", []string{kccommon.TaskTypeWiki}, common.STOPPED, "stopped", -1); err != nil {
		t.Fatalf("finishDatasetCompileLog on deleted kb: %v", err)
	}
	assertNoRunningDatasetLogs(t, db, "kb-already-gone")
}

func TestRecordDatasetCompileLogEventSkipsEventInsertWhenUpdateRowsAffectedZero(t *testing.T) {
	db, s := newDeletedDatasetTestDB(t)
	seedTestKnowledgebase(t, db, "kb-race", "tenant-1")

	now := time.Now()
	logID := datasetCompileLogID("tok-race", kccommon.TaskTypeWiki)
	if err := db.Create(&entity.PipelineOperationLog{
		ID:              logID,
		DocumentID:      entity.DatasetLogDocumentID,
		TenantID:        "tenant-1",
		KbID:            "kb-race",
		ParserID:        "knowledge_compile",
		DocumentName:    kccommon.TaskTypeWiki,
		DocumentType:    "dataset",
		SourceFrom:      "knowledgebase",
		ProcessBeginAt:  &now,
		TaskType:        kccommon.TaskTypeWiki,
		OperationStatus: common.RUNNING,
	}).Error; err != nil {
		t.Fatalf("seed pipeline log: %v", err)
	}

	// Simulate DeleteDatasetTx physically removing the pipeline_operation_log
	// row right after First(&log) and knowledgebaseExists succeeded, so Updates
	// observes RowsAffected == 0 without taking a KB FOR UPDATE lock.
	cbName := "test_delete_plog_before_update"
	if err := db.Callback().Update().Before("gorm:update").Register(cbName, func(tx *gorm.DB) {
		if tx.Statement != nil && tx.Statement.Table == "pipeline_operation_log" {
			_ = tx.Session(&gorm.Session{NewDB: true}).Exec("DELETE FROM pipeline_operation_log WHERE id = ?", logID).Error
		}
	}); err != nil {
		t.Fatalf("register callback: %v", err)
	}
	defer func() { _ = db.Callback().Update().Remove(cbName) }()

	consumer := NewConsumer(s)
	consumer.db = db
	if err := consumer.recordDatasetCompileLogEvent(t.Context(), logID, 1, "DONE", dao.EventTypeTerminal, "completed"); err != nil {
		t.Fatalf("recordDatasetCompileLogEvent: %v", err)
	}

	var eventCount int64
	if err := db.Model(&entity.IngestionTaskLog{}).Count(&eventCount).Error; err != nil {
		t.Fatal(err)
	}
	if eventCount != 0 {
		t.Fatalf("expected 0 IngestionTaskLog rows when pipeline_operation_log update matched 0 rows, got %d", eventCount)
	}
}
