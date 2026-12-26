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
	"testing"
	"time"

	"ragflow/internal/dao"
	"ragflow/internal/entity"
	"ragflow/internal/ingestion/knowledge_compile"
)

func TestDeleteDocRecordWithCountersCleansWikiDirtyAndStaleBacklogPreservingDocDeleted(t *testing.T) {
	db := setupServiceTestDB(t)
	pushServiceDB(t, db)

	insertTestKB(t, "kb-1", "tenant-1", 2, 20, 10)
	insertTestDoc(t, "doc-1", "kb-1", 10, 5)
	insertTestDoc(t, "doc-2", "kb-1", 10, 5)

	now := time.Now()
	if err := db.Create(&entity.KnowledgeCompileDataset{
		DatasetID: "kb-1",
		TenantID:  "tenant-1",
		State:     entity.DatasetStatePending,
	}).Error; err != nil {
		t.Fatal(err)
	}
	backlog := []entity.KnowledgeCompileBacklog{
		{KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
			DatasetID: "kb-1", DocID: "doc-1", QueuePosition: 1,
			EventType: string(knowledge_compile.EventTypeCompleted), Variants: []string{"structure"}, TaskTypes: []string{"Graph"},
		}},
		{KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
			DatasetID: "kb-1", DocID: "doc-1", QueuePosition: 2,
			EventType: string(knowledge_compile.EventTypeDeleted), Variants: []string{"structure"}, TaskTypes: []string{"Graph"},
		}},
		{KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
			DatasetID: "kb-1", DocID: "doc-2", QueuePosition: 3,
			EventType: string(knowledge_compile.EventTypeCompleted), Variants: []string{"wiki"}, TaskTypes: []string{"Wiki"},
		}},
	}
	if err := db.Create(&backlog).Error; err != nil {
		t.Fatal(err)
	}
	dirty := []entity.WikiDocumentDirty{
		{DocumentID: "doc-1", DatasetID: "kb-1", TenantID: "tenant-1", Revision: 1, AffectedChunkIDs: `["c1"]`, RunAfter: now, State: entity.WikiDirtyStatePending},
		{DocumentID: "doc-2", DatasetID: "kb-1", TenantID: "tenant-1", Revision: 1, AffectedChunkIDs: `["c2"]`, RunAfter: now, State: entity.WikiDirtyStatePending},
	}
	if err := db.Create(&dirty).Error; err != nil {
		t.Fatal(err)
	}

	ctx := t.Context()
	doc, err := dao.NewDocumentDAO().GetByID(ctx, db, "doc-1")
	if err != nil {
		t.Fatal(err)
	}
	svc := testDocumentService(t)
	if _, err := svc.deleteDocRecordWithCounters(ctx, doc, "kb-1", false); err != nil {
		t.Fatalf("deleteDocRecordWithCounters: %v", err)
	}

	var dirtyIDs []string
	if err := db.Model(&entity.WikiDocumentDirty{}).Order("document_id").Pluck("document_id", &dirtyIDs).Error; err != nil {
		t.Fatal(err)
	}
	if len(dirtyIDs) != 1 || dirtyIDs[0] != "doc-2" {
		t.Fatalf("remaining wiki_document_dirty = %v, want [doc-2]", dirtyIDs)
	}

	var remaining []entity.KnowledgeCompileBacklog
	if err := db.Order("queue_position ASC").Find(&remaining).Error; err != nil {
		t.Fatal(err)
	}
	if len(remaining) != 2 {
		t.Fatalf("remaining backlog count = %d, want 2: %+v", len(remaining), remaining)
	}
	if remaining[0].DocID != "doc-1" || remaining[0].EventType != string(knowledge_compile.EventTypeDeleted) {
		t.Fatalf("expected doc-1 doc_deleted to survive for retraction, got %+v", remaining[0])
	}
	if remaining[1].DocID != "doc-2" || remaining[1].EventType != string(knowledge_compile.EventTypeCompleted) {
		t.Fatalf("expected doc-2 event to survive, got %+v", remaining[1])
	}

	var row entity.KnowledgeCompileDataset
	if err := db.Where("dataset_id = ?", "kb-1").First(&row).Error; err != nil {
		t.Fatal(err)
	}
	if row.State != entity.DatasetStatePending {
		t.Fatalf("compile state with remaining backlog = %q, want %q", row.State, entity.DatasetStatePending)
	}
}

func TestDeleteDocRecordWithCountersResetsPendingStateWhenBacklogEmpties(t *testing.T) {
	now := time.Now()
	for _, tc := range []struct {
		name            string
		lastCompletedAt *time.Time
		wantState       string
	}{
		{"never completed resets to idle", nil, entity.DatasetStateIdle},
		{"previously completed resets to completed", &now, entity.DatasetStateCompleted},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupServiceTestDB(t)
			pushServiceDB(t, db)

			insertTestKB(t, "kb-1", "tenant-1", 1, 10, 5)
			insertTestDoc(t, "doc-1", "kb-1", 10, 5)
			if err := db.Create(&entity.KnowledgeCompileDataset{
				DatasetID:       "kb-1",
				TenantID:        "tenant-1",
				State:           entity.DatasetStatePending,
				LastCompletedAt: tc.lastCompletedAt,
			}).Error; err != nil {
				t.Fatal(err)
			}
			if err := db.Create(&entity.KnowledgeCompileBacklog{
				KnowledgeCompileEntry: entity.KnowledgeCompileEntry{
					DatasetID: "kb-1", DocID: "doc-1", QueuePosition: 1,
					EventType: string(knowledge_compile.EventTypeCompleted),
				},
			}).Error; err != nil {
				t.Fatal(err)
			}

			ctx := t.Context()
			doc, err := dao.NewDocumentDAO().GetByID(ctx, db, "doc-1")
			if err != nil {
				t.Fatal(err)
			}
			svc := testDocumentService(t)
			if _, err := svc.deleteDocRecordWithCounters(ctx, doc, "kb-1", false); err != nil {
				t.Fatalf("deleteDocRecordWithCounters: %v", err)
			}

			var backlogCount int64
			if err := db.Model(&entity.KnowledgeCompileBacklog{}).Where("dataset_id = ?", "kb-1").Count(&backlogCount).Error; err != nil || backlogCount != 0 {
				t.Fatalf("backlog count = %d, want 0 (err=%v)", backlogCount, err)
			}
			var row entity.KnowledgeCompileDataset
			if err := db.Where("dataset_id = ?", "kb-1").First(&row).Error; err != nil {
				t.Fatal(err)
			}
			if row.State != tc.wantState {
				t.Fatalf("compile state = %q, want %q", row.State, tc.wantState)
			}
		})
	}
}
