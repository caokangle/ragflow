package service

import (
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/dao"
	"ragflow/internal/entity"
	"ragflow/internal/ingestion/testutil"
)

func TestRecordTerminalPipelineLogPreservesRunIdentity(t *testing.T) {
	db := testutil.SetupTestDB(t)
	cleanup := testutil.ReplaceDBForTest(t, db)
	defer cleanup()

	status := string(entity.StatusValid)
	if err := db.Create(&entity.Knowledgebase{
		ID: "kb-1", TenantID: "tenant-1", Name: "kb-1", EmbdID: "embd-1",
		CreatedBy: "user-1", Permission: string(entity.TenantPermissionMe), Status: &status,
	}).Error; err != nil {
		t.Fatalf("seed knowledgebase: %v", err)
	}

	docName := "doc.txt"
	newPipelineID := "new-canvas"
	newVersionID := "new-ver"
	if err := db.Create(&entity.Document{
		ID: "doc-1", KbID: "kb-1", ParserID: "naive", ParserConfig: entity.JSONMap{},
		Name: &docName, Suffix: ".txt", Type: "txt", Status: &status,
		PipelineID: &newPipelineID, PipelineVersionID: &newVersionID,
	}).Error; err != nil {
		t.Fatalf("seed document: %v", err)
	}

	runCount := 1
	oldPipelineID := "old-canvas"
	oldVersionID := "old-ver"
	if err := db.Create(&entity.PipelineOperationLog{
		ID: "run-1", DocumentID: "doc-1", TenantID: "tenant-1", KbID: "kb-1",
		ParserID: "naive", DocumentName: docName, DocumentSuffix: ".txt",
		DocumentType: "txt", SourceFrom: "local", TaskType: string(entity.PipelineTaskTypeParse),
		OperationStatus: string(entity.TaskStatusRunning), RunCount: &runCount,
		PipelineID: &oldPipelineID, PipelineVersionID: &oldVersionID,
	}).Error; err != nil {
		t.Fatalf("seed pipeline log: %v", err)
	}

	pipelineLogID := "run-1"
	task := &entity.IngestionTask{
		ID: "task-1", DocumentID: "doc-1", DatasetID: "kb-1", PipelineLogID: &pipelineLogID,
		UserID: "user-1", Status: common.RUNNING,
	}
	if err := db.Create(task).Error; err != nil {
		t.Fatalf("seed ingestion task: %v", err)
	}
	ingestor := newUnitIngestor("test", 1)
	ingestor.recordTerminalPipelineLog(t.Context(), task, string(entity.TaskStatusFail), "boom")

	var run entity.PipelineOperationLog
	if err := db.First(&run, "id = ?", "run-1").Error; err != nil {
		t.Fatalf("load pipeline log: %v", err)
	}
	if run.OperationStatus != string(entity.TaskStatusFail) {
		t.Fatalf("OperationStatus = %q, want FAIL", run.OperationStatus)
	}
	if run.PipelineID == nil || *run.PipelineID != oldPipelineID {
		t.Fatalf("PipelineID = %v, want the run's %q", run.PipelineID, oldPipelineID)
	}
	if run.PipelineVersionID == nil || *run.PipelineVersionID != oldVersionID {
		t.Fatalf("PipelineVersionID = %v, want the run's %q", run.PipelineVersionID, oldVersionID)
	}

	var terminal entity.IngestionTaskLog
	if err := db.Where("pipeline_log_id = ? AND event_type = ?", "run-1", dao.EventTypeTerminal).
		First(&terminal).Error; err != nil {
		t.Fatalf("terminal event missing: %v", err)
	}
}

func TestRecordTerminalPipelineLogSkipsDeletedDocumentOrDataset(t *testing.T) {
	for _, tc := range []struct {
		name      string
		deleteDoc bool
		deleteKB  bool
	}{
		{name: "deleted document", deleteDoc: true},
		{name: "deleted dataset", deleteDoc: true, deleteKB: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := testutil.SetupTestDB(t)
			cleanup := testutil.ReplaceDBForTest(t, db)
			defer cleanup()

			status := string(entity.StatusValid)
			if err := db.Create(&entity.Knowledgebase{
				ID: "kb-1", TenantID: "tenant-1", Name: "kb-1", EmbdID: "embd-1",
				CreatedBy: "user-1", Permission: string(entity.TenantPermissionMe), Status: &status,
			}).Error; err != nil {
				t.Fatalf("seed knowledgebase: %v", err)
			}
			docName := "doc.txt"
			if err := db.Create(&entity.Document{
				ID: "doc-1", KbID: "kb-1", ParserID: "naive", ParserConfig: entity.JSONMap{},
				Name: &docName, Suffix: ".txt", Type: "txt", Status: &status,
			}).Error; err != nil {
				t.Fatalf("seed document: %v", err)
			}

			pipelineLogID := "run-deleted-1"
			task := &entity.IngestionTask{
				ID: "task-deleted-1", DocumentID: "doc-1", DatasetID: "kb-1",
				PipelineLogID: &pipelineLogID, UserID: "user-1", Status: common.RUNNING,
			}

			// Simulate RF-1 / RF-2 having already deleted the target rows and logs.
			if tc.deleteDoc {
				if err := db.Where("id = ?", "doc-1").Delete(&entity.Document{}).Error; err != nil {
					t.Fatal(err)
				}
			}
			if tc.deleteKB {
				if err := db.Where("id = ?", "kb-1").Delete(&entity.Knowledgebase{}).Error; err != nil {
					t.Fatal(err)
				}
			}

			// Even if a raced open PipelineOperationLog row still existed, no
			// terminal event row may be inserted and a deleted log row is never revived.
			ingestor := newUnitIngestor("test", 1)
			ingestor.deps.DB = db
			ingestor.recordTerminalPipelineLog(t.Context(), task, string(entity.TaskStatusCancel), "Task stopped by user.")

			var plogCount, tlogCount int64
			if err := db.Model(&entity.PipelineOperationLog{}).Where("id = ?", pipelineLogID).Count(&plogCount).Error; err != nil {
				t.Fatal(err)
			}
			if err := db.Model(&entity.IngestionTaskLog{}).Count(&tlogCount).Error; err != nil {
				t.Fatal(err)
			}
			if plogCount != 0 || tlogCount != 0 {
				t.Fatalf("expected 0 orphan logs after target deletion, got pipeline_logs=%d task_logs=%d", plogCount, tlogCount)
			}

			// Even if an open PipelineOperationLog row survived a narrow window,
			// recordTerminalPipelineLog must NOT insert a new IngestionTaskLog row.
			if err := db.Create(&entity.PipelineOperationLog{
				ID: pipelineLogID, DocumentID: "doc-1", TenantID: "tenant-1", KbID: "kb-1",
				ParserID: "naive", DocumentName: docName, DocumentSuffix: ".txt",
				DocumentType: "txt", SourceFrom: "local", TaskType: string(entity.PipelineTaskTypeParse),
				OperationStatus: string(entity.TaskStatusRunning),
			}).Error; err != nil {
				t.Fatal(err)
			}
			if err := db.Create(task).Error; err != nil {
				t.Fatal(err)
			}
			ingestor.recordTerminalPipelineLog(t.Context(), task, string(entity.TaskStatusFail), "late failure")
			if err := db.Model(&entity.IngestionTaskLog{}).Count(&tlogCount).Error; err != nil {
				t.Fatal(err)
			}
			if tlogCount != 0 {
				t.Fatalf("expected 0 IngestionTaskLog rows inserted for deleted target, got %d", tlogCount)
			}
		})
	}
}
