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

package task

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"ragflow/internal/dao"
	"ragflow/internal/engine"
	esengine "ragflow/internal/engine/elasticsearch"
	enginetypes "ragflow/internal/engine/types"
	"ragflow/internal/entity"
	"ragflow/internal/ingestion"
	"ragflow/internal/ingestion/component"
	"ragflow/internal/server/config"
	"ragflow/internal/storage"
)

type recordingExecutorCleanupEngine struct {
	engine.DocEngine
	events         []string
	sawCanceledCtx bool
	liveChunks     []map[string]any
	searchErr      error
}

func (e *recordingExecutorCleanupEngine) Search(_ context.Context, req *enginetypes.SearchRequest) (*enginetypes.SearchResult, error) {
	if e.searchErr != nil {
		return nil, e.searchErr
	}
	if req != nil && req.Offset > 0 {
		return &enginetypes.SearchResult{Chunks: nil, Total: int64(len(e.liveChunks))}, nil
	}
	if len(e.liveChunks) == 0 {
		return nil, nil
	}
	return &enginetypes.SearchResult{Chunks: e.liveChunks, Total: int64(len(e.liveChunks))}, nil
}

func (e *recordingExecutorCleanupEngine) RefreshIndex(ctx context.Context, baseName, datasetID string) error {
	if ctx.Err() != nil {
		e.sawCanceledCtx = true
	}
	e.events = append(e.events, "refresh:"+baseName+"/"+datasetID)
	return nil
}

func (e *recordingExecutorCleanupEngine) DeleteMetadata(ctx context.Context, condition map[string]interface{}, tenantID string) (int64, error) {
	if ctx.Err() != nil {
		e.sawCanceledCtx = true
	}
	docID, _ := condition["id"].(string)
	kbID, _ := condition["kb_id"].(string)
	e.events = append(e.events, "delete_metadata:"+tenantID+"/"+kbID+"/"+docID)
	return 1, nil
}

func TestProcessOutput_DeletedDocumentSkipsIndexWriteAndCleansImagesWithoutRecreatingBucket(t *testing.T) {
	t.Run("document deleted while kb bucket still exists", func(t *testing.T) {
		cleanup := setupPipelineExecutorTestDB(t)
		t.Cleanup(cleanup)

		if err := dao.DB.Create(&entity.Knowledgebase{
			ID: "kb-1", TenantID: "tenant-1", Name: "kb-1",
			CreatedBy: "tenant-1", Permission: "me", EmbdID: "embd-1",
		}).Error; err != nil {
			t.Fatalf("seed knowledgebase: %v", err)
		}

		store := storage.NewMemoryStorage()
		if err := store.Put(t.Context(), "kb-1", "img-a", []byte("crop-a")); err != nil {
			t.Fatal(err)
		}
		if err := store.Put(t.Context(), "kb-1", "sibling-img", []byte("crop-b")); err != nil {
			t.Fatal(err)
		}
		factory := storage.GetStorageFactory()
		prevStore := factory.GetStorage()
		factory.SetStorage(store)
		t.Cleanup(func() { factory.SetStorage(prevStore) })

		insertCalled := false
		taskCtx := makeTaskCtx()
		svc := mustNewPipelineExecutor(t, taskCtx, "flow-1", 0).
			WithInsertFunc(func(context.Context, []map[string]any, string, string) ([]string, error) {
				insertCalled = true
				return nil, nil
			})

		// Note: doc-1 is NOT in dao.DB (simulating concurrent single-doc deletion
		// completing before processOutput's pre-write document status reload).
		_, err := svc.processOutput(t.Context(), map[string]any{
			"chunks": []map[string]any{
				{"text": "hello world", "img_id": "kb-1-img-a"},
			},
			"_wiki_active_states": []any{
				map[string]any{
					"dataset_id": "kb-1",
					"tenant_id":  "tenant-1",
					"scope_key":  "global",
					"map_doc_id": "map-1",
				},
			},
		}, time.Now())

		if !errors.Is(err, ErrDocumentDeleted) {
			t.Fatalf("processOutput err = %v, want ErrDocumentDeleted", err)
		}
		if insertCalled {
			t.Fatal("indexWriter.Write must not run when document is already deleted")
		}
		if store.ObjExist(t.Context(), "kb-1", "img-a") {
			t.Fatal("uploaded chunk image img-a was not cleaned up")
		}
		if !store.ObjExist(t.Context(), "kb-1", "sibling-img") {
			t.Fatal("sibling image in kb-1 must not be removed")
		}
	})

	t.Run("dataset deleted and kb bucket already removed never recreates bucket", func(t *testing.T) {
		cleanup := setupPipelineExecutorTestDB(t)
		t.Cleanup(cleanup)

		store := storage.NewMemoryStorage()
		factory := storage.GetStorageFactory()
		prevStore := factory.GetStorage()
		factory.SetStorage(store)
		t.Cleanup(func() { factory.SetStorage(prevStore) })

		insertCalled := false
		taskCtx := makeTaskCtx()
		taskCtx.Doc.KbID = "kb-gone"
		taskCtx.KB.ID = "kb-gone"
		svc := mustNewPipelineExecutor(t, taskCtx, "flow-1", 0).
			WithInsertFunc(func(context.Context, []map[string]any, string, string) ([]string, error) {
				insertCalled = true
				return nil, nil
			})

		_, err := svc.processOutput(t.Context(), map[string]any{
			"chunks": []map[string]any{
				{"text": "hello world", "img_id": "kb-gone-img-a"},
			},
		}, time.Now())

		if !errors.Is(err, ErrDocumentDeleted) {
			t.Fatalf("processOutput err = %v, want ErrDocumentDeleted", err)
		}
		if insertCalled {
			t.Fatal("indexWriter.Write must not run when document/dataset is already deleted")
		}
		if store.BucketExists(t.Context(), "kb-gone") {
			t.Fatal("deleted dataset bucket kb-gone must never be recreated during aborted parse cleanup")
		}
	})
}

func TestProcessOutput_ConcurrentDeleteMidWriteRunsDocIDDeleteFallback(t *testing.T) {
	cleanup := setupPipelineExecutorTestDB(t)
	t.Cleanup(cleanup)

	if err := dao.DB.Create(&entity.Document{
		ID:           "doc-1",
		KbID:         "kb-1",
		ParserID:     "naive",
		ParserConfig: entity.JSONMap{},
		SourceType:   "local",
		Type:         "pdf",
		CreatedBy:    "tenant-1",
		Suffix:       ".pdf",
	}).Error; err != nil {
		t.Fatalf("seed document: %v", err)
	}

	store := storage.NewMemoryStorage()
	if err := store.Put(t.Context(), "kb-1", "img-race", []byte("crop")); err != nil {
		t.Fatal(err)
	}
	factory := storage.GetStorageFactory()
	prevStore := factory.GetStorage()
	factory.SetStorage(store)
	t.Cleanup(func() { factory.SetStorage(prevStore) })

	var deletedCond map[string]any
	eng := &recordingExecutorCleanupEngine{}
	taskCtx := makeTaskCtx()
	svc, err := NewPipelineExecutor(taskCtx, "flow-1", 0, &ingestion.Deps{DB: dao.DB, Engine: eng})
	if err != nil {
		t.Fatalf("NewPipelineExecutor: %v", err)
	}
	writeCtx, cancelWrite := context.WithCancel(t.Context())
	defer cancelWrite()
	svc = svc.
		WithInsertFunc(func(ctx context.Context, _ []map[string]any, _, _ string) ([]string, error) {
			// Simulate concurrent document deletion + pollCancel cancelling ctx mid-write.
			if err := dao.DB.Where("id = ?", "doc-1").Delete(&entity.Document{}).Error; err != nil {
				t.Errorf("delete doc mid-write: %v", err)
			}
			cancelWrite()
			return nil, context.Canceled
		}).
		WithDeleteChunksFunc(func(ctx context.Context, cond map[string]any, baseName, _ string) (int64, error) {
			if ctx.Err() != nil {
				eng.sawCanceledCtx = true
			}
			deletedCond = cond
			docID, _ := cond["doc_id"].(string)
			eng.events = append(eng.events, "delete_chunks:"+baseName+"/"+docID)
			return 1, nil
		})

	_, err = svc.processOutput(writeCtx, map[string]any{
		"chunks": []map[string]any{
			{"text": "hello world", "img_id": "kb-1-img-race"},
		},
	}, time.Now())

	if !errors.Is(err, ErrDocumentDeleted) {
		t.Fatalf("processOutput err = %v, want ErrDocumentDeleted", err)
	}
	if eng.sawCanceledCtx {
		t.Fatal("cleanup calls inherited cancelled context instead of detached cleanupCtx")
	}
	if deletedCond == nil || deletedCond["doc_id"] != "doc-1" {
		t.Fatalf("expected fallback DeleteChunks({doc_id: doc-1}), got %v", deletedCond)
	}
	wantEvents := "refresh:ragflow_tenant-1/kb-1,delete_chunks:ragflow_tenant-1/doc-1,delete_metadata:tenant-1/kb-1/doc-1"
	gotEvents := ""
	for i, ev := range eng.events {
		if i > 0 {
			gotEvents += ","
		}
		gotEvents += ev
	}
	if gotEvents != wantEvents {
		t.Fatalf("cleanup call order = %q, want %q", gotEvents, wantEvents)
	}
	if store.ObjExist(t.Context(), "kb-1", "img-race") {
		t.Fatal("uploaded image img-race was not cleaned up on mid-write document deletion")
	}
}

type bucketLifecycleRecordingStorage struct {
	storage.Storage
	makeBucketCalls   int
	removeBucketCalls int
}

func (s *bucketLifecycleRecordingStorage) Put(ctx context.Context, bucket, fnm string, binary []byte, tenantID ...string) error {
	exists, err := s.Storage.BucketExistsWithError(ctx, bucket)
	if err != nil {
		return err
	}
	if !exists {
		s.makeBucketCalls++
	}
	return s.Storage.Put(ctx, bucket, fnm, binary, tenantID...)
}

func (s *bucketLifecycleRecordingStorage) RemoveBucket(ctx context.Context, bucket string) error {
	s.removeBucketCalls++
	return s.Storage.RemoveBucket(ctx, bucket)
}

func TestExecute_MidStageCancelCleansTrackedImagesAndPreservesSiblings(t *testing.T) {
	cleanup := setupPipelineExecutorTestDB(t)
	t.Cleanup(cleanup)

	if err := dao.DB.Create(&entity.Knowledgebase{
		ID: "kb-1", TenantID: "tenant-1", Name: "kb-1",
		CreatedBy: "tenant-1", Permission: "me", EmbdID: "embd-1",
	}).Error; err != nil {
		t.Fatalf("seed knowledgebase: %v", err)
	}
	if err := dao.DB.Create(&entity.Document{
		ID: "doc-1", KbID: "kb-1", ParserID: "naive", ParserConfig: entity.JSONMap{},
		SourceType: "local", Type: "pdf", CreatedBy: "tenant-1", Suffix: ".pdf",
	}).Error; err != nil {
		t.Fatalf("seed document: %v", err)
	}

	store := storage.NewMemoryStorage()
	if err := store.Put(t.Context(), "kb-1", "sibling-source.pdf", []byte("sibling-pdf")); err != nil {
		t.Fatal(err)
	}
	if err := store.Put(t.Context(), "kb-1", "sibling-crop-1", []byte("sibling-png")); err != nil {
		t.Fatal(err)
	}
	factory := storage.GetStorageFactory()
	prevStore := factory.GetStorage()
	factory.SetStorage(store)
	t.Cleanup(func() { factory.SetStorage(prevStore) })

	runCtx, cancelRun := context.WithCancel(t.Context())
	t.Cleanup(cancelRun)

	insertCalled := false
	svc := mustNewPipelineExecutor(t, makeTaskCtx(), "flow-1", 0).
		WithLoadDSLFunc(func(context.Context, string) (string, string, error) {
			return `{"components":{}}`, "", nil
		}).
		WithRunPipelineFunc(func(ctx context.Context, _ string) (map[string]any, string, error) {
			// Real DefaultImageUploader uploads two chunk images before cancellation hits.
			if _, err := component.DefaultImageUploader(ctx, "kb-1", "doc1-crop-1", []byte("png1")); err != nil {
				return nil, "", err
			}
			if _, err := component.DefaultImageUploader(ctx, "kb-1", "doc1-crop-2", []byte("png2")); err != nil {
				return nil, "", err
			}
			cancelRun()
			return nil, "", context.Canceled
		}).
		WithInsertFunc(func(context.Context, []map[string]any, string, string) ([]string, error) {
			insertCalled = true
			return nil, nil
		})

	_, err := svc.Execute(runCtx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Execute err = %v, want context.Canceled", err)
	}
	if insertCalled {
		t.Fatal("indexWriter.Write must not run after mid-stage cancel")
	}
	for _, key := range []string{"doc1-crop-1", "doc1-crop-2"} {
		if store.ObjExist(t.Context(), "kb-1", key) {
			t.Fatalf("half-uploaded crop %s survived mid-stage cancellation", key)
		}
	}
	if !store.ObjExist(t.Context(), "kb-1", "sibling-source.pdf") || !store.ObjExist(t.Context(), "kb-1", "sibling-crop-1") {
		t.Fatal("sibling document source file or crop image in kb-1 was damaged")
	}
}

func TestExecute_DeletedDatasetLatePutResurrectsBucketAndColdExitRemovesBucket(t *testing.T) {
	cleanup := setupPipelineExecutorTestDB(t)
	t.Cleanup(cleanup)

	recStore := &bucketLifecycleRecordingStorage{Storage: storage.NewMemoryStorage()}
	// Initial dataset bucket existed, then dataset deletion removed both KB row and bucket.
	if err := recStore.Storage.Put(t.Context(), "kb-deleted", "old-obj", []byte("old")); err != nil {
		t.Fatal(err)
	}
	if err := recStore.Storage.RemoveBucket(t.Context(), "kb-deleted"); err != nil {
		t.Fatal(err)
	}
	if recStore.BucketExists(t.Context(), "kb-deleted") {
		t.Fatal("precondition: kb-deleted bucket should be removed before late Put")
	}

	factory := storage.GetStorageFactory()
	prevStore := factory.GetStorage()
	factory.SetStorage(recStore)
	t.Cleanup(func() { factory.SetStorage(prevStore) })

	runCtx, cancelRun := context.WithCancel(t.Context())
	t.Cleanup(cancelRun)

	taskCtx := makeTaskCtx()
	taskCtx.Doc.KbID = "kb-deleted"
	taskCtx.KB.ID = "kb-deleted"

	svc := mustNewPipelineExecutor(t, taskCtx, "flow-1", 0).
		WithLoadDSLFunc(func(context.Context, string) (string, string, error) {
			return `{"components":{}}`, "", nil
		}).
		WithRunPipelineFunc(func(ctx context.Context, _ string) (map[string]any, string, error) {
			// Late uncancelled Put runs after dataset deletion & RemoveBucket,
			// triggering auto-MakeBucket + PutObject before noticing cancellation.
			if _, err := component.DefaultImageUploader(ctx, "kb-deleted", "late-crop-1", []byte("png")); err != nil {
				return nil, "", err
			}
			cancelRun()
			return nil, "", context.Canceled
		})

	_, err := svc.Execute(runCtx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Execute err = %v, want context.Canceled", err)
	}
	if recStore.makeBucketCalls != 1 {
		t.Fatalf("makeBucketCalls = %d, want 1 (late Put must have auto-created bucket)", recStore.makeBucketCalls)
	}
	if recStore.removeBucketCalls != 1 {
		t.Fatalf("removeBucketCalls = %d, want 1 (cold exit must call RemoveBucket for deleted dataset)", recStore.removeBucketCalls)
	}
	if recStore.ObjExist(t.Context(), "kb-deleted", "late-crop-1") {
		t.Fatal("late-crop-1 survived cold exit after dataset deletion")
	}
	if recStore.BucketExists(t.Context(), "kb-deleted") {
		t.Fatal("resurrected empty bucket kb-deleted survived cold exit after dataset deletion")
	}
}

func TestExecute_NonClearingRerunFailurePreservesLiveESReferencedImageAndCleansNewOrphan(t *testing.T) {
	t.Run("preserves deterministic key still referenced in ES while cleaning unreferenced new key", func(t *testing.T) {
		cleanup := setupPipelineExecutorTestDB(t)
		t.Cleanup(cleanup)

		if err := dao.DB.Create(&entity.Knowledgebase{
			ID: "kb-1", TenantID: "tenant-1", Name: "kb-1",
			CreatedBy: "tenant-1", Permission: "me", EmbdID: "embd-1",
		}).Error; err != nil {
			t.Fatalf("seed knowledgebase: %v", err)
		}
		if err := dao.DB.Create(&entity.Document{
			ID: "doc-1", KbID: "kb-1", ParserID: "naive", ParserConfig: entity.JSONMap{},
			SourceType: "local", Type: "pdf", CreatedBy: "tenant-1", Suffix: ".pdf",
		}).Error; err != nil {
			t.Fatalf("seed document: %v", err)
		}

		store := storage.NewMemoryStorage()
		// Previous completed parse left chunk-same-hash active in ES and MinIO.
		if err := store.Put(t.Context(), "kb-1", "chunk-same-hash", []byte("v1-png")); err != nil {
			t.Fatal(err)
		}
		factory := storage.GetStorageFactory()
		prevStore := factory.GetStorage()
		factory.SetStorage(store)
		t.Cleanup(func() { factory.SetStorage(prevStore) })

		eng := &recordingExecutorCleanupEngine{
			liveChunks: []map[string]any{
				{"id": "chunk-same-hash", "doc_id": "doc-1", "img_id": "kb-1-chunk-same-hash"},
			},
		}
		svc, err := NewPipelineExecutor(makeTaskCtx(), "flow-1", 0, &ingestion.Deps{DB: dao.DB, Engine: eng})
		if err != nil {
			t.Fatalf("NewPipelineExecutor: %v", err)
		}
		svc = svc.
			WithLoadDSLFunc(func(context.Context, string) (string, string, error) {
				return `{"components":{}}`, "", nil
			}).
			WithRunPipelineFunc(func(ctx context.Context, _ string) (map[string]any, string, error) {
				// Non-clearing rerun uploads deterministic key chunk-same-hash + a new chunk-new-orphan,
				// then fails in the Embedding stage before reaching processOutput.
				if _, uerr := component.DefaultImageUploader(ctx, "kb-1", "chunk-same-hash", []byte("v2-png")); uerr != nil {
					return nil, "", uerr
				}
				if _, uerr := component.DefaultImageUploader(ctx, "kb-1", "chunk-new-orphan", []byte("orphan-png")); uerr != nil {
					return nil, "", uerr
				}
				return nil, "", errors.New("embedding model request failed")
			})

		if _, err := svc.Execute(t.Context()); err == nil {
			t.Fatal("expected Execute to return embedding failure")
		}
		if !store.ObjExist(t.Context(), "kb-1", "chunk-same-hash") {
			t.Fatal("live ES-referenced image chunk-same-hash was deleted on non-clearing rerun failure")
		}
		if store.ObjExist(t.Context(), "kb-1", "chunk-new-orphan") {
			t.Fatal("unreferenced new image chunk-new-orphan was not cleaned up")
		}
	})

	t.Run("ES lookup failure conservatively skips image deletion to protect live index references", func(t *testing.T) {
		cleanup := setupPipelineExecutorTestDB(t)
		t.Cleanup(cleanup)

		if err := dao.DB.Create(&entity.Knowledgebase{
			ID: "kb-1", TenantID: "tenant-1", Name: "kb-1",
			CreatedBy: "tenant-1", Permission: "me", EmbdID: "embd-1",
		}).Error; err != nil {
			t.Fatalf("seed knowledgebase: %v", err)
		}
		if err := dao.DB.Create(&entity.Document{
			ID: "doc-1", KbID: "kb-1", ParserID: "naive", ParserConfig: entity.JSONMap{},
			SourceType: "local", Type: "pdf", CreatedBy: "tenant-1", Suffix: ".pdf",
		}).Error; err != nil {
			t.Fatalf("seed document: %v", err)
		}

		store := storage.NewMemoryStorage()
		factory := storage.GetStorageFactory()
		prevStore := factory.GetStorage()
		factory.SetStorage(store)
		t.Cleanup(func() { factory.SetStorage(prevStore) })

		eng := &recordingExecutorCleanupEngine{searchErr: errors.New("es cluster unreachable")}
		svc, err := NewPipelineExecutor(makeTaskCtx(), "flow-1", 0, &ingestion.Deps{DB: dao.DB, Engine: eng})
		if err != nil {
			t.Fatalf("NewPipelineExecutor: %v", err)
		}
		svc = svc.
			WithLoadDSLFunc(func(context.Context, string) (string, string, error) {
				return `{"components":{}}`, "", nil
			}).
			WithRunPipelineFunc(func(ctx context.Context, _ string) (map[string]any, string, error) {
				if _, uerr := component.DefaultImageUploader(ctx, "kb-1", "chunk-same-hash", []byte("png")); uerr != nil {
					return nil, "", uerr
				}
				return nil, "", errors.New("embedding model request failed")
			})

		if _, err := svc.Execute(t.Context()); err == nil {
			t.Fatal("expected Execute to return embedding failure")
		}
		if !store.ObjExist(t.Context(), "kb-1", "chunk-same-hash") {
			t.Fatal("expected conservative skip when ES check fails so live indexed image is never broken")
		}
	})

	for _, tc := range []struct {
		name           string
		openStatus     int
		openBody       string
		wantNewCleaned bool
	}{
		{
			name:           "real ES Walk partial_200 (_shards.failed>0) conservatively preserves active same-key image",
			openStatus:     http.StatusOK,
			openBody:       `{"_scroll_id":"s-partial","_shards":{"total":2,"successful":1,"failed":1},"timed_out":false,"hits":{"total":{"value":0,"relation":"eq"},"hits":[]}}`,
			wantNewCleaned: false,
		},
		{
			name:           "real ES Walk timeout_200 (timed_out=true) conservatively preserves active same-key image",
			openStatus:     http.StatusOK,
			openBody:       `{"_scroll_id":"s-timeout","_shards":{"total":1,"successful":1,"failed":0},"timed_out":true,"hits":{"total":{"value":0,"relation":"eq"},"hits":[]}}`,
			wantNewCleaned: false,
		},
		{
			name:           "real ES Walk empty_404 conservatively preserves active same-key image",
			openStatus:     http.StatusNotFound,
			openBody:       "",
			wantNewCleaned: false,
		},
		{
			name:           "real ES Walk healthy live reference preserves active same-key image and cleans new orphan",
			openStatus:     http.StatusOK,
			openBody:       `{"_scroll_id":"s-ok","_shards":{"total":1,"successful":1,"failed":0},"timed_out":false,"hits":{"total":{"value":1,"relation":"eq"},"hits":[{"_id":"chunk-same-hash","_source":{"id":"chunk-same-hash","doc_id":"doc-1","kb_id":"kb-1","img_id":"kb-1-chunk-same-hash"}}]}}`,
			wantNewCleaned: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cleanup := setupPipelineExecutorTestDB(t)
			t.Cleanup(cleanup)

			if err := dao.DB.Create(&entity.Knowledgebase{
				ID: "kb-1", TenantID: "tenant-1", Name: "kb-1",
				CreatedBy: "tenant-1", Permission: "me", EmbdID: "embd-1",
			}).Error; err != nil {
				t.Fatalf("seed knowledgebase: %v", err)
			}
			if err := dao.DB.Create(&entity.Document{
				ID: "doc-1", KbID: "kb-1", ParserID: "naive", ParserConfig: entity.JSONMap{},
				SourceType: "local", Type: "pdf", CreatedBy: "tenant-1", Suffix: ".pdf",
			}).Error; err != nil {
				t.Fatalf("seed document: %v", err)
			}

			store := storage.NewMemoryStorage()
			if err := store.Put(t.Context(), "kb-1", "chunk-same-hash", []byte("v1-png")); err != nil {
				t.Fatal(err)
			}
			if err := store.Put(t.Context(), "kb-1", "sibling-img", []byte("sibling-v1")); err != nil {
				t.Fatal(err)
			}
			factory := storage.GetStorageFactory()
			prevStore := factory.GetStorage()
			factory.SetStorage(store)
			t.Cleanup(func() { factory.SetStorage(prevStore) })

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("X-Elastic-Product", "Elasticsearch")
				switch {
				case r.URL.Path == "/" || strings.HasSuffix(r.URL.Path, "/_mapping") || strings.HasPrefix(r.URL.Path, "/_index_template/") || strings.HasPrefix(r.URL.Path, "/_component_template/"):
					_, _ = w.Write([]byte(`{"acknowledged":true}`))
				case strings.HasPrefix(r.URL.Path, "/_cat/indices/"):
					_, _ = w.Write([]byte(`[]`))
				case strings.HasPrefix(r.URL.Path, "/_search/scroll"):
					if r.Method == http.MethodDelete {
						_, _ = w.Write([]byte(`{"succeeded":true}`))
						return
					}
					_, _ = w.Write([]byte(`{"_scroll_id":"s-end","hits":{"hits":[]}}`))
				case strings.HasSuffix(r.URL.Path, "/_search"):
					w.WriteHeader(tc.openStatus)
					if tc.openBody != "" {
						_, _ = w.Write([]byte(tc.openBody))
					}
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

			svc, err := NewPipelineExecutor(makeTaskCtx(), "flow-1", 0, &ingestion.Deps{DB: dao.DB, Engine: esEng})
			if err != nil {
				t.Fatalf("NewPipelineExecutor: %v", err)
			}
			svc = svc.
				WithLoadDSLFunc(func(context.Context, string) (string, string, error) {
					return `{"components":{}}`, "", nil
				}).
				WithRunPipelineFunc(func(ctx context.Context, _ string) (map[string]any, string, error) {
					if _, uerr := component.DefaultImageUploader(ctx, "kb-1", "chunk-same-hash", []byte("v2-png")); uerr != nil {
						return nil, "", uerr
					}
					if _, uerr := component.DefaultImageUploader(ctx, "kb-1", "chunk-new-orphan", []byte("orphan-png")); uerr != nil {
						return nil, "", uerr
					}
					return nil, "", errors.New("embedding model request failed")
				})

			if _, err := svc.Execute(t.Context()); err == nil {
				t.Fatal("expected Execute to return embedding failure")
			}
			if !store.ObjExist(t.Context(), "kb-1", "chunk-same-hash") {
				t.Fatal("active same-key image chunk-same-hash was deleted after degraded ES Walk")
			}
			if !store.ObjExist(t.Context(), "kb-1", "sibling-img") {
				t.Fatal("sibling image sibling-img was modified")
			}
			if store.ObjExist(t.Context(), "kb-1", "chunk-new-orphan") == tc.wantNewCleaned {
				t.Fatalf("chunk-new-orphan exists = %t, want %t", !tc.wantNewCleaned, !tc.wantNewCleaned)
			}
		})
	}
}
