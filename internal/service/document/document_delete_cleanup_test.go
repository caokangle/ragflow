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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"gorm.io/gorm"

	"ragflow/internal/common"
	"ragflow/internal/dao"
	esengine "ragflow/internal/engine/elasticsearch"
	"ragflow/internal/engine/types"
	"ragflow/internal/entity"
	"ragflow/internal/ingestion"
	"ragflow/internal/ingestion/component"
	taskpkg "ragflow/internal/ingestion/task"
	"ragflow/internal/server/config"
	"ragflow/internal/service"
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
	t.Cleanup(func() { _ = db.Callback().Delete().Remove(cbName) })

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

func TestDeleteDocumentFull_LegacyTaskIDOnlyMigratedLogClearedAcrossCacheFailAndRetry(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)

	insertTestKB(t, "kb-1", "tenant-1", 1, 10, 5)
	insertTestDoc(t, "doc-1", "kb-1", 10, 5)

	emptyPLog := ""
	if err := db.Create(&entity.IngestionTask{
		ID: "task-legacy-1", UserID: "user-1", DocumentID: "doc-1",
		DatasetID: "kb-1", Status: common.COMPLETED, PipelineLogID: nil,
	}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&[]entity.IngestionTaskLog{
		{TaskID: "task-legacy-1", PipelineLogID: &emptyPLog, Checkpoint: entity.JSONMap{}},
		{TaskID: "unrelated-preexisting-orphan", PipelineLogID: &emptyPLog, Checkpoint: entity.JSONMap{}},
	}).Error; err != nil {
		t.Fatal(err)
	}

	svc := testDocumentService(t)
	var failPurge atomic.Bool
	failPurge.Store(true)
	svc.purgeTaskState = func(context.Context, string) error {
		if failPurge.Load() {
			return errors.New("kvrocks cache purge failed on first attempt")
		}
		return nil
	}

	// First attempt fails at cache purge AFTER DeleteIfTerminal removed task-legacy-1.
	if err := svc.deleteDocumentFull(t.Context(), "doc-1"); err == nil {
		t.Fatal("expected first deleteDocumentFull attempt to fail on purgeTaskState")
	}

	// Second attempt succeeds.
	failPurge.Store(false)
	if err := svc.deleteDocumentFull(t.Context(), "doc-1"); err != nil {
		t.Fatalf("second deleteDocumentFull retry failed: %v", err)
	}

	var docCount, taskCount, docTaskLogCount, unrelatedOrphanCount int64
	if err := db.Model(&entity.Document{}).Where("id = ?", "doc-1").Count(&docCount).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Model(&entity.IngestionTask{}).Where("document_id = ?", "doc-1").Count(&taskCount).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Model(&entity.IngestionTaskLog{}).Where("task_id = ?", "task-legacy-1").Count(&docTaskLogCount).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Model(&entity.IngestionTaskLog{}).Where("task_id = ?", "unrelated-preexisting-orphan").Count(&unrelatedOrphanCount).Error; err != nil {
		t.Fatal(err)
	}
	if docCount != 0 || taskCount != 0 || docTaskLogCount != 0 {
		t.Fatalf("expected document/ingestion_task/ingestion_task_log = 0/0/0 after retry, got %d/%d/%d",
			docCount, taskCount, docTaskLogCount)
	}
	if unrelatedOrphanCount != 1 {
		t.Fatalf("unrelated pre-existing orphan log count = %d, want 1 (must not blind-sweep unowned logs)", unrelatedOrphanCount)
	}
}

func TestDeleteDocumentFull_WalksPast10000MaxResultWindowAndCleans10001stChunkImage(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)

	insertTestKB(t, "kb-1", "tenant-1", 1, 10001, 10001)
	insertTestDoc(t, "doc-1", "kb-1", 10001, 10001)

	memStore := storage.NewMemoryStorage()
	if err := memStore.Put(t.Context(), "kb-1", "img-1", []byte("png-first")); err != nil {
		t.Fatal(err)
	}
	if err := memStore.Put(t.Context(), "kb-1", "img-10001", []byte("png-10001")); err != nil {
		t.Fatal(err)
	}
	if err := memStore.Put(t.Context(), "kb-1", "sibling-img", []byte("png-sibling")); err != nil {
		t.Fatal(err)
	}
	factory := storage.GetStorageFactory()
	prevStore := factory.GetStorage()
	factory.SetStorage(memStore)
	t.Cleanup(func() { factory.SetStorage(prevStore) })

	const totalChunks = 10001
	const scrollPageSize = 1000
	var scrollCursor atomic.Int32
	var clearScrollCalls atomic.Int32

	writeScrollBatch := func(w http.ResponseWriter, start, end int) {
		hits := make([]map[string]interface{}, 0, max(0, end-start))
		for i := start; i < end; i++ {
			id := fmt.Sprintf("chunk-%d", i+1)
			src := map[string]interface{}{"id": id}
			switch i {
			case 0:
				src["img_id"] = "kb-1-img-1"
			case totalChunks - 1:
				src["img_id"] = "kb-1-img-10001"
			}
			hits = append(hits, map[string]interface{}{
				"_id":     id,
				"_index":  "ragflow_tenant-1",
				"_source": src,
			})
		}
		resp := map[string]interface{}{
			"_scroll_id": "scroll-10001",
			"hits": map[string]interface{}{
				"total": map[string]interface{}{"value": totalChunks},
				"hits":  hits,
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Elastic-Product", "Elasticsearch")
		w.Header().Set("Content-Type", "application/json")

		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/":
			_, _ = w.Write([]byte(`{"version":{"number":"8.11.0"}}`))
		case r.Method == http.MethodPut:
			_, _ = w.Write([]byte(`{"acknowledged":true}`))
		case r.Method == http.MethodHead:
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodDelete && strings.HasPrefix(r.URL.Path, "/_search/scroll"):
			clearScrollCalls.Add(1)
			_, _ = w.Write([]byte(`{"succeeded":true}`))
		case r.Method == http.MethodPost && r.URL.Path == "/_search/scroll":
			pageIdx := int(scrollCursor.Add(1))
			start := pageIdx * scrollPageSize
			if start >= totalChunks {
				writeScrollBatch(w, totalChunks, totalChunks)
				return
			}
			writeScrollBatch(w, start, min(totalChunks, start+scrollPageSize))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/_search"):
			raw, _ := io.ReadAll(r.Body)
			var body map[string]interface{}
			_ = json.Unmarshal(raw, &body)
			from, _ := body["from"].(float64)
			size, _ := body["size"].(float64)
			// Enforce ES default index.max_result_window = 10000 strictly.
			if int(from)+int(size) > 10000 {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"error":{"type":"search_phase_execution_exception","reason":"Result window is too large, from + size must be less than or equal to: [10000]"},"status":400}`))
				return
			}
			// Compile-product aggregation check returns empty buckets; scroll open streams page 0.
			if r.URL.Query().Get("scroll") != "" {
				scrollCursor.Store(0)
				writeScrollBatch(w, 0, scrollPageSize)
				return
			}
			_, _ = w.Write([]byte(`{"hits":{"total":{"value":0},"hits":[]},"aggregations":{"chunk_groups":{"buckets":[]}}}`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/_delete_by_query"):
			_, _ = w.Write([]byte(`{"deleted":10001,"version_conflicts":0,"timed_out":false,"failures":[]}`))
		default:
			t.Errorf("unexpected ES request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(server.Close)

	esEng, err := esengine.NewEngine(t.Context(), config.ElasticsearchConfig{Hosts: server.URL})
	if err != nil {
		t.Fatalf("esengine.NewEngine: %v", err)
	}
	t.Cleanup(func() { _ = esEng.Close() })

	svc := testDocumentService(t)
	svc.docEngine = esEng
	svc.metadataSvc = service.NewMetadataServiceForTest(dao.NewKnowledgebaseDAO(), esEng)
	svc.purgeTaskState = func(context.Context, string) error { return nil }

	if err := svc.deleteDocumentFull(t.Context(), "doc-1"); err != nil {
		t.Fatalf("deleteDocumentFull on 10,001-chunk document: %v", err)
	}
	if memStore.ObjExist(t.Context(), "kb-1", "img-1") {
		t.Fatal("1st chunk image img-1 was not deleted")
	}
	if memStore.ObjExist(t.Context(), "kb-1", "img-10001") {
		t.Fatal("10,001st chunk image img-10001 survived past max_result_window=10000")
	}
	if !memStore.ObjExist(t.Context(), "kb-1", "sibling-img") {
		t.Fatal("sibling image must remain untouched")
	}
	if clearScrollCalls.Load() == 0 {
		t.Fatal("expected Elasticsearch scroll cursor to be closed via DELETE /_search/scroll")
	}
}

func TestDeleteDocuments_ESShardNotFoundAbortsAndPreservesDocumentRow(t *testing.T) {
	type deleteResp struct {
		status int
		body   string
	}
	failureModes := []struct {
		name  string
		steps []deleteResp
	}{
		{
			name: "initial 404 shard_not_found_exception",
			steps: []deleteResp{
				{
					status: http.StatusNotFound,
					body:   `{"error":{"root_cause":[{"type":"shard_not_found_exception","reason":"no such shard"}],"type":"shard_not_found_exception","reason":"no such shard"},"status":404}`,
				},
			},
		},
		{
			name: "conflict retry 404 shard_not_found_exception",
			steps: []deleteResp{
				{
					status: http.StatusOK,
					body:   `{"deleted":2,"version_conflicts":1,"timed_out":false,"failures":[]}`,
				},
				{
					status: http.StatusNotFound,
					body:   `{"error":{"root_cause":[{"type":"shard_not_found_exception","reason":"no such shard"}],"type":"shard_not_found_exception","reason":"no such shard"},"status":404}`,
				},
			},
		},
		{
			name: "nested 500 shard_not_found_exception",
			steps: []deleteResp{
				{
					status: http.StatusInternalServerError,
					body:   `{"error":{"root_cause":[{"type":"shard_not_found_exception","reason":"no such shard"}],"type":"search_phase_execution_exception","reason":"all shards failed"},"status":500}`,
				},
			},
		},
	}

	for _, mode := range failureModes {
		t.Run(mode.name, func(t *testing.T) {
			db := setupServiceTestDB(t)
			pushServiceDB(t, db)
			insertUserTenantForAccessCheck(t, "user-1", "tenant-1")
			insertTestKB(t, "kb-1", "tenant-1", 1, 10, 5)
			insertTestDoc(t, "doc-1", "kb-1", 10, 5)

			var deleteIdx atomic.Int32
			var returnIndexNotFound atomic.Bool

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("X-Elastic-Product", "Elasticsearch")
				w.Header().Set("Content-Type", "application/json")
				switch {
				case r.Method == http.MethodGet && r.URL.Path == "/":
					_, _ = w.Write([]byte(`{"version":{"number":"8.11.0"}}`))
				case r.Method == http.MethodPut:
					_, _ = w.Write([]byte(`{"acknowledged":true}`))
				case r.Method == http.MethodHead:
					w.WriteHeader(http.StatusOK)
				case r.Method == http.MethodDelete && strings.HasPrefix(r.URL.Path, "/_search/scroll"):
					_, _ = w.Write([]byte(`{"succeeded":true}`))
				case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/_search"):
					_, _ = w.Write([]byte(`{"_scroll_id":"s0","hits":{"total":{"value":0},"hits":[]},"aggregations":{"chunk_groups":{"buckets":[]}}}`))
				case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/_delete_by_query"):
					if returnIndexNotFound.Load() {
						w.WriteHeader(http.StatusNotFound)
						_, _ = w.Write([]byte(`{"error":{"root_cause":[{"type":"index_not_found_exception","reason":"no such index"}],"type":"index_not_found_exception","reason":"no such index"},"status":404}`))
						return
					}
					idx := int(deleteIdx.Add(1)) - 1
					if idx >= len(mode.steps) {
						idx = len(mode.steps) - 1
					}
					w.WriteHeader(mode.steps[idx].status)
					_, _ = w.Write([]byte(mode.steps[idx].body))
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			t.Cleanup(server.Close)

			esEng, err := esengine.NewEngine(t.Context(), config.ElasticsearchConfig{Hosts: server.URL})
			if err != nil {
				t.Fatalf("esengine.NewEngine: %v", err)
			}
			t.Cleanup(func() { _ = esEng.Close() })

			svc := testDocumentService(t)
			svc.docEngine = esEng
			svc.metadataSvc = service.NewMetadataServiceForTest(dao.NewKnowledgebaseDAO(), esEng)
			svc.purgeTaskState = func(context.Context, string) error { return nil }

			ctx := documentTestContext(t.Context())
			if err := svc.deleteDocumentFull(ctx, "doc-1"); err == nil {
				t.Fatalf("deleteDocumentFull must fail on %s instead of swallowing shard error", mode.name)
			}
			deleted, err := svc.DeleteDocuments(ctx, []string{"doc-1"}, false, "kb-1")
			if err != nil {
				t.Fatalf("DeleteDocuments wrapper returned unexpected error: %v", err)
			}
			if deleted != 0 {
				t.Fatalf("DeleteDocuments deleted = %d, want 0 when ES shard_not_found_exception aborts delete", deleted)
			}
			if _, err := dao.NewDocumentDAO().GetByID(ctx, db, "doc-1"); err != nil {
				t.Fatalf("DB document row was prematurely deleted despite ES shard failure: %v", err)
			}

			// Now switch ES response to genuine 404 index_not_found_exception: retry succeeds idempotently.
			returnIndexNotFound.Store(true)
			deleted, err = svc.DeleteDocuments(ctx, []string{"doc-1"}, false, "kb-1")
			if err != nil || deleted != 1 {
				t.Fatalf("retry with 404 index_not_found_exception: deleted=%d err=%v, want deleted=1 nil", deleted, err)
			}
			if _, err := dao.NewDocumentDAO().GetByID(ctx, db, "doc-1"); !errors.Is(err, gorm.ErrRecordNotFound) {
				t.Fatalf("expected doc-1 deleted after genuine 404 index_not_found_exception, got err=%v", err)
			}
		})
	}
}

func TestMidStageCancelCleansUploadedImagesThenDeleteDocumentFullPreservesSibling(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)

	insertTestKB(t, "kb-1", "tenant-1", 2, 0, 0)
	insertTestDoc(t, "doc-1", "kb-1", 0, 0)
	insertTestDoc(t, "doc-2", "kb-1", 10, 5)

	memStore := storage.NewMemoryStorage()
	// Seed sibling doc-2 original file and crop image in the same kb-1 bucket.
	if err := memStore.Put(t.Context(), "kb-1", "doc2-original.pdf", []byte("doc2-pdf")); err != nil {
		t.Fatal(err)
	}
	if err := memStore.Put(t.Context(), "kb-1", "doc2-crop-1", []byte("doc2-crop")); err != nil {
		t.Fatal(err)
	}
	factory := storage.GetStorageFactory()
	prevStore := factory.GetStorage()
	factory.SetStorage(memStore)
	t.Cleanup(func() { factory.SetStorage(prevStore) })

	plog1 := "plog-cancel-doc1"
	run1 := 1
	if err := db.Create(&entity.PipelineOperationLog{
		ID: plog1, DocumentID: "doc-1", RunCount: &run1, TenantID: "tenant-1", KbID: "kb-1",
		ParserID: "naive", DocumentName: "doc-1.pdf", DocumentSuffix: ".pdf", DocumentType: "pdf",
		SourceFrom: "local", OperationStatus: "CANCEL",
	}).Error; err != nil {
		t.Fatal(err)
	}
	task := &entity.IngestionTask{
		ID: "task-cancel-doc1", UserID: "user-1", DocumentID: "doc-1",
		DatasetID: "kb-1", Status: common.RUNNING, PipelineLogID: &plog1,
	}
	if err := db.Create(task).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&entity.IngestionTaskLog{
		TaskID: task.ID, PipelineLogID: &plog1, Checkpoint: entity.JSONMap{},
	}).Error; err != nil {
		t.Fatal(err)
	}

	docName := "doc-1.pdf"
	execTaskCtx := &taskpkg.TaskContext{
		Doc:           entity.Document{ID: "doc-1", KbID: "kb-1", Name: &docName, ParserID: "naive", ParserConfig: entity.JSONMap{}},
		KB:            entity.Knowledgebase{ID: "kb-1", TenantID: "tenant-1"},
		Tenant:        entity.Tenant{ID: "tenant-1"},
		IngestionTask: task,
	}
	executor, err := taskpkg.NewPipelineExecutor(execTaskCtx, "naive", 0, &ingestion.Deps{DB: db})
	if err != nil {
		t.Fatalf("NewPipelineExecutor: %v", err)
	}
	runCtx, cancelRun := context.WithCancel(t.Context())
	t.Cleanup(cancelRun)
	executor.
		WithLoadDSLFunc(func(context.Context, string) (string, string, error) {
			return `{"components":{}}`, "", nil
		}).
		WithRunPipelineFunc(func(ctx context.Context, _ string) (map[string]any, string, error) {
			if _, uerr := component.DefaultImageUploader(ctx, "kb-1", "doc1-half-crop-1", []byte("crop1")); uerr != nil {
				return nil, "", uerr
			}
			if _, uerr := component.DefaultImageUploader(ctx, "kb-1", "doc1-half-crop-2", []byte("crop2")); uerr != nil {
				return nil, "", uerr
			}
			cancelRun()
			return nil, "", context.Canceled
		})

	if _, err := executor.Execute(runCtx); !errors.Is(err, context.Canceled) {
		t.Fatalf("Execute err = %v, want context.Canceled", err)
	}
	// Mark task STOPPED as Ingestor does on cancel, then delete doc-1 (ES has 0 chunks for doc-1).
	if err := db.Model(&entity.IngestionTask{}).Where("id = ?", task.ID).Update("status", common.STOPPED).Error; err != nil {
		t.Fatal(err)
	}

	eng := &statefulDeleteOrderEngine{} // 0 ES chunks for doc-1
	svc := testDocumentService(t)
	svc.docEngine = eng
	svc.purgeTaskState = func(context.Context, string) error { return nil }

	if err := svc.deleteDocumentFull(t.Context(), "doc-1"); err != nil {
		t.Fatalf("deleteDocumentFull after mid-stage cancel: %v", err)
	}

	var docCount, taskCount, plogCount, tlogCount int64
	_ = db.Model(&entity.Document{}).Where("id = ?", "doc-1").Count(&docCount).Error
	_ = db.Model(&entity.IngestionTask{}).Where("document_id = ?", "doc-1").Count(&taskCount).Error
	_ = db.Model(&entity.PipelineOperationLog{}).Where("document_id = ?", "doc-1").Count(&plogCount).Error
	_ = db.Model(&entity.IngestionTaskLog{}).Where("task_id = ?", task.ID).Count(&tlogCount).Error
	if docCount != 0 || taskCount != 0 || plogCount != 0 || tlogCount != 0 {
		t.Fatalf("expected doc/task/plog/tlog = 0/0/0/0, got %d/%d/%d/%d", docCount, taskCount, plogCount, tlogCount)
	}
	for _, key := range []string{"doc1-half-crop-1", "doc1-half-crop-2"} {
		if memStore.ObjExist(t.Context(), "kb-1", key) {
			t.Fatalf("doc-1 aborted crop %s survived mid-stage cancel + deleteDocumentFull", key)
		}
	}
	if !memStore.ObjExist(t.Context(), "kb-1", "doc2-original.pdf") || !memStore.ObjExist(t.Context(), "kb-1", "doc2-crop-1") {
		t.Fatal("sibling doc-2 original file or crop image in kb-1 was damaged")
	}
}
