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

package document

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"sync"
	"testing"

	"gorm.io/gorm"

	"ragflow/internal/common"
	"ragflow/internal/engine/types"
	"ragflow/internal/entity"
	"ragflow/internal/storage"
)

type statefulDeleteOrderEngine struct {
	fakeChatDocEngine
	mu     sync.Mutex
	chunks []map[string]interface{}
	events *[]string
}

func (e *statefulDeleteOrderEngine) ChunkStoreExists(context.Context, string, string) (bool, error) {
	return true, nil
}

func (e *statefulDeleteOrderEngine) Search(_ context.Context, req *types.SearchRequest) (*types.SearchResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	isImageSearch := req != nil && slices.Contains(req.SelectFields, "img_id")
	if isImageSearch && e.events != nil {
		*e.events = append(*e.events, "search_source_chunks")
	}
	if req != nil && req.Offset > 0 {
		return &types.SearchResult{Chunks: nil, Total: int64(len(e.chunks))}, nil
	}
	if !isImageSearch {
		return &types.SearchResult{Chunks: nil, Total: 0}, nil
	}
	copied := make([]map[string]interface{}, len(e.chunks))
	copy(copied, e.chunks)
	return &types.SearchResult{Chunks: copied, Total: int64(len(copied))}, nil
}

func (e *statefulDeleteOrderEngine) DeleteChunks(_ context.Context, condition map[string]interface{}, _, _ string) (int64, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.events != nil {
		*e.events = append(*e.events, "delete_es_chunks")
	}
	docID, _ := condition["doc_id"].(string)
	if docID == "" {
		return 0, nil
	}
	kept := e.chunks[:0]
	var deleted int64
	for _, ck := range e.chunks {
		if ck["doc_id"] == docID {
			deleted++
			continue
		}
		kept = append(kept, ck)
	}
	e.chunks = kept
	return deleted, nil
}

type orderRecordingStorage struct {
	storage.Storage
	mu        sync.Mutex
	events    *[]string
	removeErr error
}

func (s *orderRecordingStorage) Remove(ctx context.Context, bucket, fnm string, tenantID ...string) error {
	s.mu.Lock()
	if s.events != nil {
		*s.events = append(*s.events, "remove_image:"+bucket+"/"+fnm)
	}
	err := s.removeErr
	s.mu.Unlock()
	if err != nil {
		return err
	}
	return s.Storage.Remove(ctx, bucket, fnm, tenantID...)
}

func TestDeleteDocumentFullPurgesChunkImagesBeforeESAndCleansLogsAndTasks(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)

	insertTestKB(t, "kb-1", "tenant-1", 2, 40, 20)
	insertTestDoc(t, "doc-1", "kb-1", 30, 15)
	insertTestDoc(t, "doc-2", "kb-1", 10, 5)

	var events []string
	memStore := storage.NewMemoryStorage()
	for _, key := range []string{"img-1", "chunk-no-imgid", "compiled-1", "doc2-img"} {
		if err := memStore.Put(t.Context(), "kb-1", key, []byte("png")); err != nil {
			t.Fatal(err)
		}
	}
	recStore := &orderRecordingStorage{Storage: memStore, events: &events}
	factory := storage.GetStorageFactory()
	prevStore := factory.GetStorage()
	factory.SetStorage(recStore)
	t.Cleanup(func() { factory.SetStorage(prevStore) })

	eng := &statefulDeleteOrderEngine{
		events: &events,
		chunks: []map[string]interface{}{
			{"id": "chunk-1", "doc_id": "doc-1", "img_id": "kb-1-img-1"},
			{"id": "chunk-no-imgid", "doc_id": "doc-1"},
			{"id": "compiled-1", "doc_id": "doc-1", "img_id": "kb-1-compiled-1", "compile_kwd": "wiki_page"},
		},
	}

	curPLog := "plog-doc1-cur"
	histPLog := "plog-doc1-hist"
	doc2PLog := "plog-doc2-cur"
	run1, run2 := 1, 2

	if err := db.Create(&[]entity.IngestionTask{
		{ID: "task-doc1", UserID: "user-1", DocumentID: "doc-1", DatasetID: "kb-1", Status: common.COMPLETED, PipelineLogID: &curPLog},
		{ID: "task-doc2", UserID: "user-1", DocumentID: "doc-2", DatasetID: "kb-1", Status: common.COMPLETED, PipelineLogID: &doc2PLog},
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&[]entity.PipelineOperationLog{
		{
			ID: histPLog, DocumentID: "doc-1", RunCount: &run1, TenantID: "tenant-1", KbID: "kb-1",
			ParserID: "naive", DocumentName: "doc-1.pdf", DocumentSuffix: ".pdf", DocumentType: "pdf",
			SourceFrom: "local", OperationStatus: "DONE",
		},
		{
			ID: curPLog, DocumentID: "doc-1", RunCount: &run2, TenantID: "tenant-1", KbID: "kb-1",
			ParserID: "naive", DocumentName: "doc-1.pdf", DocumentSuffix: ".pdf", DocumentType: "pdf",
			SourceFrom: "local", OperationStatus: "DONE",
		},
		{
			ID: doc2PLog, DocumentID: "doc-2", RunCount: &run1, TenantID: "tenant-1", KbID: "kb-1",
			ParserID: "naive", DocumentName: "doc-2.pdf", DocumentSuffix: ".pdf", DocumentType: "pdf",
			SourceFrom: "local", OperationStatus: "DONE",
		},
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&[]entity.IngestionTaskLog{
		{TaskID: "task-doc1", PipelineLogID: &curPLog, Checkpoint: entity.JSONMap{}},
		{TaskID: "deleted-old-task-doc1", PipelineLogID: &histPLog, Checkpoint: entity.JSONMap{}},
		{TaskID: "task-doc2", PipelineLogID: &doc2PLog, Checkpoint: entity.JSONMap{}},
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&[]entity.Task{
		{ID: "legacy-task-doc1", DocID: "doc-1"},
		{ID: "legacy-task-doc2", DocID: "doc-2"},
	}).Error; err != nil {
		t.Fatal(err)
	}

	svc := testDocumentService(t)
	svc.docEngine = eng
	svc.purgeTaskState = func(context.Context, string) error { return nil }

	if err := svc.deleteDocumentFull(t.Context(), "doc-1"); err != nil {
		t.Fatalf("deleteDocumentFull: %v", err)
	}

	wantOrder := []string{
		"search_source_chunks",
		"remove_image:kb-1/img-1",
		"remove_image:kb-1/chunk-no-imgid",
		"delete_es_chunks",
	}
	if !reflect.DeepEqual(events, wantOrder) {
		t.Fatalf("cleanup event order = %v, want %v (MinIO chunk images must be deleted before ES chunks)", events, wantOrder)
	}
	if memStore.ObjExist(t.Context(), "kb-1", "img-1") || memStore.ObjExist(t.Context(), "kb-1", "chunk-no-imgid") {
		t.Fatal("doc-1 source chunk images survived deleteDocumentFull")
	}
	if !memStore.ObjExist(t.Context(), "kb-1", "doc2-img") {
		t.Fatal("sibling doc-2 image must remain untouched")
	}

	var remainingPLogs []string
	if err := db.Model(&entity.PipelineOperationLog{}).Order("id").Pluck("id", &remainingPLogs).Error; err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(remainingPLogs, []string{doc2PLog}) {
		t.Fatalf("remaining pipeline_operation_log = %v, want [%s]", remainingPLogs, doc2PLog)
	}

	var remainingTaskLogs []string
	if err := db.Model(&entity.IngestionTaskLog{}).Order("task_id").Pluck("task_id", &remainingTaskLogs).Error; err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(remainingTaskLogs, []string{"task-doc2"}) {
		t.Fatalf("remaining ingestion_task_log = %v, want [task-doc2]", remainingTaskLogs)
	}

	var remainingLegacyTasks []string
	if err := db.Model(&entity.Task{}).Order("id").Pluck("id", &remainingLegacyTasks).Error; err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(remainingLegacyTasks, []string{"legacy-task-doc2"}) {
		t.Fatalf("remaining legacy task rows = %v, want [legacy-task-doc2]", remainingLegacyTasks)
	}
}

func TestDeleteDocumentFullToleratesNonFatalChunkImageRemovalError(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)

	insertTestKB(t, "kb-1", "tenant-1", 1, 10, 5)
	insertTestDoc(t, "doc-1", "kb-1", 10, 5)

	memStore := storage.NewMemoryStorage()
	if err := memStore.Put(t.Context(), "kb-1", "img-1", []byte("png")); err != nil {
		t.Fatal(err)
	}
	recStore := &orderRecordingStorage{
		Storage:   memStore,
		removeErr: errors.New("transient minio remove failure"),
	}
	factory := storage.GetStorageFactory()
	prevStore := factory.GetStorage()
	factory.SetStorage(recStore)
	t.Cleanup(func() { factory.SetStorage(prevStore) })

	eng := &statefulDeleteOrderEngine{
		chunks: []map[string]interface{}{
			{"id": "chunk-1", "doc_id": "doc-1", "img_id": "kb-1-img-1"},
		},
	}
	svc := testDocumentService(t)
	svc.docEngine = eng
	svc.purgeTaskState = func(context.Context, string) error { return nil }

	if err := svc.deleteDocumentFull(t.Context(), "doc-1"); err != nil {
		t.Fatalf("deleteDocumentFull should tolerate non-fatal image removal error, got: %v", err)
	}
	var docCount int64
	if err := db.Model(&entity.Document{}).Where("id = ?", "doc-1").Count(&docCount).Error; err != nil {
		t.Fatal(err)
	}
	if docCount != 0 {
		t.Fatalf("document row survived: count=%d, want 0", docCount)
	}
}

func TestDeleteDocumentFullDeletesDocumentRowBeforeLogTables(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)

	insertTestKB(t, "kb-1", "tenant-1", 1, 10, 5)
	insertTestDoc(t, "doc-1", "kb-1", 10, 5)

	plogID := "plog-order-1"
	run1 := 1
	if err := db.Create(&entity.PipelineOperationLog{
		ID: plogID, DocumentID: "doc-1", RunCount: &run1, TenantID: "tenant-1", KbID: "kb-1",
		ParserID: "naive", DocumentName: "doc-1.pdf", DocumentSuffix: ".pdf", DocumentType: "pdf",
		SourceFrom: "local", OperationStatus: "DONE",
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&entity.IngestionTaskLog{
		TaskID: plogID, PipelineLogID: &plogID, Checkpoint: entity.JSONMap{},
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&entity.Task{ID: "legacy-order-1", DocID: "doc-1"}).Error; err != nil {
		t.Fatal(err)
	}

	var deleteOrder []string
	cbName := "test_doc_delete_lock_order"
	if err := db.Callback().Delete().Before("gorm:delete").Register(cbName, func(tx *gorm.DB) {
		if tx.Statement != nil && tx.Statement.Table != "" {
			deleteOrder = append(deleteOrder, tx.Statement.Table)
		}
	}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Callback().Delete().Remove(cbName) }()

	svc := testDocumentService(t)
	svc.purgeTaskState = func(context.Context, string) error { return nil }

	if err := svc.deleteDocumentFull(t.Context(), "doc-1"); err != nil {
		t.Fatalf("deleteDocumentFull: %v", err)
	}

	indexOf := func(table string) int {
		for i, name := range deleteOrder {
			if name == table {
				return i
			}
		}
		return -1
	}
	docIdx := indexOf("document")
	if docIdx < 0 {
		t.Fatalf("document delete not recorded in %v", deleteOrder)
	}
	for _, afterTable := range []string{"ingestion_task_log", "pipeline_operation_log", "task"} {
		idx := indexOf(afterTable)
		if idx < 0 || docIdx >= idx {
			t.Fatalf("expected document delete (idx=%d) strictly before %s (idx=%d), full order=%v",
				docIdx, afterTable, idx, deleteOrder)
		}
	}
}
