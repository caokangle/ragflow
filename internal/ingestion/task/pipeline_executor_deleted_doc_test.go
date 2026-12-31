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
	"testing"
	"time"

	"ragflow/internal/dao"
	"ragflow/internal/engine"
	enginetypes "ragflow/internal/engine/types"
	"ragflow/internal/entity"
	"ragflow/internal/ingestion"
	"ragflow/internal/storage"
)

type recordingExecutorCleanupEngine struct {
	engine.DocEngine
	events         []string
	sawCanceledCtx bool
}

func (e *recordingExecutorCleanupEngine) Search(context.Context, *enginetypes.SearchRequest) (*enginetypes.SearchResult, error) {
	return nil, nil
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
