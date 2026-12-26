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

package dataset

import (
	"context"
	"errors"
	"testing"
	"time"

	"ragflow/internal/common"
	"ragflow/internal/dao"
	"ragflow/internal/entity"
	"ragflow/internal/storage"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"
)

func seedDatasetCompileState(t *testing.T, db *gorm.DB, tenantID, kbID, docID string) {
	t.Helper()
	now := time.Now()
	expires := now.Add(time.Minute)
	if err := db.Create(&entity.KnowledgeCompileDataset{
		DatasetID:      kbID,
		TenantID:       tenantID,
		ClaimOwner:     "worker-1",
		ClaimToken:     "token-" + kbID,
		ClaimExpiresAt: &expires,
		State:          entity.DatasetStateRunning,
	}).Error; err != nil {
		t.Fatalf("seed knowledge_compile_docs for %s: %v", kbID, err)
	}
	if err := db.Create(&entity.KnowledgeCompileBacklog{
		KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
			DatasetID:     kbID,
			DocID:         docID,
			QueuePosition: 1,
			EventType:     "doc_completed",
			Variants:      []string{"structure"},
			TaskTypes:     []string{"Graph"},
		},
	}).Error; err != nil {
		t.Fatalf("seed knowledge_compile_docs_backlog for %s: %v", kbID, err)
	}
	if err := db.Create(&entity.KnowledgeCompileInflight{
		KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
			DatasetID:     kbID,
			DocID:         docID,
			QueuePosition: 1,
			EventType:     "doc_completed",
			Variants:      []string{"structure"},
			TaskTypes:     []string{"Graph"},
		},
	}).Error; err != nil {
		t.Fatalf("seed knowledge_compile_docs_inflight for %s: %v", kbID, err)
	}
	if err := db.Create(&entity.WikiDocumentDirty{
		DocumentID:       docID,
		DatasetID:        kbID,
		TenantID:         tenantID,
		Revision:         1,
		AffectedChunkIDs: `["chunk-1"]`,
		RunAfter:         now,
		State:            entity.WikiDirtyStatePending,
	}).Error; err != nil {
		t.Fatalf("seed wiki_document_dirty for %s: %v", kbID, err)
	}
}

func assertDatasetCompileStateCounts(t *testing.T, db *gorm.DB, kbID string, want int64) {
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
		if err := db.Model(item.model).Where("dataset_id = ?", kbID).Count(&count).Error; err != nil || count != want {
			t.Fatalf("%s count for %s = %d, want %d (err=%v)", item.name, kbID, count, want, err)
		}
	}
}

// TestDeleteDatasetsRemovesKnowledgeCompileAndWikiDirtyState pins that deleting
// a dataset (both with remaining documents and after all documents were already
// deleted) physically removes every compile-state row of the deleted dataset
// while leaving sibling datasets in the same tenant untouched.
func TestDeleteDatasetsRemovesKnowledgeCompileAndWikiDirtyState(t *testing.T) {
	const (
		kbID    = "11111111111111111111111111111111"
		otherID = "22222222222222222222222222222222"
	)
	for _, tc := range []struct {
		name         string
		withDocument bool
	}{
		{"with remaining documents", true},
		{"after all documents were deleted", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupServiceTestDB(t)
			pushServiceDB(t, db)
			ensureDatasetTestMembership(t, "tenant-1", "tenant-1", "owner")
			insertDatasetUpdateKB(t, kbID, "tenant-1", "Dataset")
			insertDatasetUpdateKB(t, otherID, "tenant-1", "Other")
			if tc.withDocument {
				if err := db.Exec("INSERT INTO document (id, kb_id, name, parser_id, parser_config, type, created_by, suffix, location) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", "doc-1", kbID, "Doc", "general", "{}", "pdf", "tenant-1", "pdf", "").Error; err != nil {
					t.Fatal(err)
				}
			}
			seedDatasetCompileState(t, db, "tenant-1", kbID, "doc-1")
			seedDatasetCompileState(t, db, "tenant-1", otherID, "doc-2")
			useMemoryStorage(t)

			eng := &datasetRowEngine{rows: append(seedDatasetRows("ragflow_tenant-1", kbID, "a"), seedDatasetRows("ragflow_tenant-1", otherID, "b")...)}
			svc := testDatasetUpdateService(t)
			svc.docEngine = eng
			ctx := withDatasetTestContext(t.Context(), "tenant-1", "tenant-1")

			if _, code, err := svc.DeleteDatasets(ctx, []string{kbID}, false); err != nil || code != common.CodeSuccess {
				t.Fatalf("DeleteDatasets: code=%v err=%v", code, err)
			}

			assertDatasetCompileStateCounts(t, db, kbID, 0)
			assertDatasetCompileStateCounts(t, db, otherID, 1)
		})
	}
}

// TestDeleteDatasetTxRollbackRestoresKnowledgeCompileState verifies all compile
// table deletes execute inside the caller's transaction handle and roll back
// cleanly when the enclosing transaction aborts.
func TestDeleteDatasetTxRollbackRestoresKnowledgeCompileState(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)
	insertDatasetUpdateKB(t, "kb-1", "tenant-1", "Dataset")
	seedDatasetCompileState(t, db, "tenant-1", "kb-1", "doc-1")

	kb, err := dao.NewKnowledgebaseDAO().GetByID(t.Context(), db, "kb-1")
	if err != nil {
		t.Fatal(err)
	}
	svc := testDatasetUpdateService(t)
	err = db.Transaction(func(tx *gorm.DB) error {
		if _, e := svc.DeleteDatasetTx(t.Context(), tx, kb); e != nil {
			return e
		}
		return errForceRollback
	})
	if !errors.Is(err, errForceRollback) {
		t.Fatalf("expected forced rollback, got %v", err)
	}
	assertDatasetCompileStateCounts(t, db, "kb-1", 1)
}

// TestDeleteDatasetTxLocksKnowledgeCompileRow pins that DeleteDatasetTx takes
// the FOR UPDATE lock on knowledge_compile_docs inside the same transaction
// used to delete knowledgebase, serializing against in-flight compile writes.
func TestDeleteDatasetTxLocksKnowledgeCompileRow(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)
	insertDatasetUpdateKB(t, "kb-1", "tenant-1", "Dataset")
	seedDatasetCompileState(t, db, "tenant-1", "kb-1", "doc-1")

	kb, err := dao.NewKnowledgebaseDAO().GetByID(t.Context(), db, "kb-1")
	if err != nil {
		t.Fatal(err)
	}
	var lockedCompileRow bool
	if err := db.Callback().Query().Before("gorm:query").Register("test_dataset_compile_lock", func(query *gorm.DB) {
		lock, ok := query.Statement.Clauses["FOR"].Expression.(clause.Locking)
		if !ok || lock.Strength != "UPDATE" {
			return
		}
		if query.Statement.Table == (entity.KnowledgeCompileDataset{}).TableName() {
			lockedCompileRow = true
		}
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Callback().Query().Remove("test_dataset_compile_lock") })

	svc := testDatasetUpdateService(t)
	if _, err := svc.DeleteDatasetTx(t.Context(), db, kb); err != nil {
		t.Fatalf("DeleteDatasetTx: %v", err)
	}
	if !lockedCompileRow {
		t.Fatal("DeleteDatasetTx must lock knowledge_compile_docs FOR UPDATE before deleting compile state")
	}
	assertDatasetCompileStateCounts(t, db, "kb-1", 0)
}

type failingDatasetCleanupStorage struct {
	storage.Storage
	objectErr   error
	bucketErr   error
	objectCalls int
	bucketCalls int
}

func (s *failingDatasetCleanupStorage) ObjectExists(_ context.Context, _, _ string) (bool, error) {
	s.objectCalls++
	return false, s.objectErr
}

func (s *failingDatasetCleanupStorage) Remove(_ context.Context, _, _ string, _ ...string) error {
	return s.objectErr
}

func (s *failingDatasetCleanupStorage) BucketExistsWithError(_ context.Context, _ string) (bool, error) {
	s.bucketCalls++
	return false, s.bucketErr
}

func (s *failingDatasetCleanupStorage) RemoveBucket(_ context.Context, _ string) error {
	return s.bucketErr
}

type deadlineRecordingEngine struct {
	datasetRowEngine
	chunkDeadlines    []time.Time
	metadataDeadlines []time.Time
	chunkCtxErrs      []error
	metadataCtxErrs   []error
}

func (e *deadlineRecordingEngine) DeleteChunks(ctx context.Context, cond map[string]interface{}, index, datasetID string) (int64, error) {
	if dl, ok := ctx.Deadline(); ok {
		e.chunkDeadlines = append(e.chunkDeadlines, dl)
	}
	e.chunkCtxErrs = append(e.chunkCtxErrs, ctx.Err())
	return e.datasetRowEngine.DeleteChunks(ctx, cond, index, datasetID)
}

func (e *deadlineRecordingEngine) DeleteMetadata(ctx context.Context, cond map[string]interface{}, tenantID string) (int64, error) {
	if dl, ok := ctx.Deadline(); ok {
		e.metadataDeadlines = append(e.metadataDeadlines, dl)
	}
	e.metadataCtxErrs = append(e.metadataCtxErrs, ctx.Err())
	return e.datasetRowEngine.DeleteMetadata(ctx, cond, tenantID)
}

// TestCleanupDatasetExternalRunsEngineCleanupIndependentlyOfStorage pins that
// engine cleanup always runs with its own detached timeout budget even when
// object storage is nil, returns errors, or the request context was canceled.
func TestCleanupDatasetExternalRunsEngineCleanupIndependentlyOfStorage(t *testing.T) {
	const (
		kbID    = "kb-1"
		otherID = "kb-2"
		index   = "ragflow_tenant-1"
	)
	plan := DatasetCleanupPlan{
		KBID:         kbID,
		TenantID:     "tenant-1",
		DatasetName:  "Dataset (kb-1)",
		DocLocations: []string{"doc-a.pdf", "doc-b.pdf"},
	}

	t.Run("storage nil still cleans engine", func(t *testing.T) {
		factory := storage.GetStorageFactory()
		previous := factory.GetStorage()
		factory.SetStorage(nil)
		t.Cleanup(func() { factory.SetStorage(previous) })

		eng := &deadlineRecordingEngine{
			datasetRowEngine: datasetRowEngine{
				rows: append(seedDatasetRows(index, kbID, "a"), seedDatasetRows(index, otherID, "b")...),
			},
		}
		svc := &DatasetService{docEngine: eng}
		reqCtx, cancel := context.WithCancel(t.Context())
		cancel()
		svc.CleanupDatasetExternal(reqCtx, plan)

		if len(eng.chunkCalls) != 1 || eng.chunkCalls[0].cond["kb_id"] != kbID {
			t.Fatalf("engine DeleteChunks calls = %+v, want 1 exact kb_id delete", eng.chunkCalls)
		}
		if len(eng.metadataCalls) != 1 || eng.metadataCalls[0].cond["kb_id"] != kbID {
			t.Fatalf("engine DeleteMetadata calls = %+v, want 1 exact kb_id delete", eng.metadataCalls)
		}
		if len(eng.chunkDeadlines) != 1 || eng.chunkCtxErrs[0] != nil {
			t.Fatalf("engine DeleteChunks did not receive live detached deadline ctx: deadlines=%v errs=%v", eng.chunkDeadlines, eng.chunkCtxErrs)
		}
		for _, id := range eng.rowIDs() {
			if id[0] == 'a' {
				t.Fatalf("deleted dataset row survived when storage was nil: %v", eng.rowIDs())
			}
		}
	})

	t.Run("storage errors do not skip engine cleanup", func(t *testing.T) {
		failingStore := &failingDatasetCleanupStorage{
			objectErr: errors.New("minio object timeout"),
			bucketErr: errors.New("minio bucket timeout"),
		}
		factory := storage.GetStorageFactory()
		previous := factory.GetStorage()
		factory.SetStorage(failingStore)
		t.Cleanup(func() { factory.SetStorage(previous) })

		eng := &deadlineRecordingEngine{
			datasetRowEngine: datasetRowEngine{
				rows: append(seedDatasetRows(index, kbID, "a"), seedDatasetRows(index, otherID, "b")...),
			},
		}
		svc := &DatasetService{docEngine: eng}
		svc.CleanupDatasetExternal(t.Context(), plan)

		if failingStore.objectCalls != 2 || failingStore.bucketCalls != 1 {
			t.Fatalf("storage cleanup calls = objects:%d bucket:%d, want 2/1", failingStore.objectCalls, failingStore.bucketCalls)
		}
		if len(eng.chunkCalls) != 1 || len(eng.metadataCalls) != 1 {
			t.Fatalf("engine cleanup calls = chunks:%d meta:%d, want 1/1", len(eng.chunkCalls), len(eng.metadataCalls))
		}
		if len(eng.chunkDeadlines) != 1 || len(eng.metadataDeadlines) != 1 || eng.chunkCtxErrs[0] != nil || eng.metadataCtxErrs[0] != nil {
			t.Fatalf("engine cleanup did not run with live independent deadline context")
		}
		for _, id := range eng.rowIDs() {
			if id[0] == 'a' {
				t.Fatalf("deleted dataset row survived when storage failed: %v", eng.rowIDs())
			}
		}
	})
}
