package service

import (
	"context"
	"errors"
	"testing"

	"gorm.io/gorm"

	"ragflow/internal/common"
	"ragflow/internal/entity"
	"ragflow/internal/ingestion/testutil"
)

// TestDefaultCancelCheckReadsStoppingStoppedAndDeletedTask verifies cancel
// detection covers STOPPING, STOPPED (dataset stop-wait timeout fallback), and
// ErrRecordNotFound (task row physically deleted), while transient DB errors
// still return false so temporary DB blips never kill active parse tasks.
func TestDefaultCancelCheckReadsStoppingStoppedAndDeletedTask(t *testing.T) {
	db := testutil.SetupTestDB(t)
	cleanup := testutil.ReplaceDBForTest(t, db)
	defer cleanup()
	_, _, _, taskID := testutil.SeedTestData(t, db)
	ingestor := newUnitIngestor("cancel-check", 1)

	for _, tc := range []struct {
		status string
		want   bool
	}{
		{common.CREATED, false},
		{common.SCHEDULED, false},
		{common.RUNNING, false},
		{common.STOPPING, true},
		{common.COMPLETED, false},
		{common.STOPPED, true},
		{common.FAILED, false},
	} {
		if err := db.Model(&entity.IngestionTask{}).Where("id = ?", taskID).Update("status", tc.status).Error; err != nil {
			t.Fatalf("set status %s: %v", tc.status, err)
		}
		if got := ingestor.defaultCancelCheck(context.Background(), taskID); got != tc.want {
			t.Fatalf("defaultCancelCheck(%s) = %v, want %v", tc.status, got, tc.want)
		}
	}

	if !ingestor.defaultCancelCheck(context.Background(), "missing-task") {
		t.Fatal("defaultCancelCheck(missing) = false, want true on gorm.ErrRecordNotFound")
	}

	// Transient DB connection/timeout errors must NOT cancel a running task.
	if err := db.Model(&entity.IngestionTask{}).Where("id = ?", taskID).Update("status", common.RUNNING).Error; err != nil {
		t.Fatalf("restore RUNNING: %v", err)
	}
	transientErr := errors.New("driver: bad connection")
	cbName := "test_transient_cancel_check_err"
	if err := db.Callback().Query().Before("gorm:query").Register(cbName, func(tx *gorm.DB) {
		if tx.Statement != nil && tx.Statement.Table == "ingestion_task" {
			_ = tx.AddError(transientErr)
		}
	}); err != nil {
		t.Fatalf("register callback: %v", err)
	}
	defer func() { _ = db.Callback().Query().Remove(cbName) }()

	if ingestor.defaultCancelCheck(context.Background(), taskID) {
		t.Fatal("defaultCancelCheck(transient DB error) = true, want false")
	}
}
