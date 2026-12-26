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
	"reflect"
	"sort"
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/storage"
)

// engineDeleteCall is one DeleteChunks or DeleteMetadata call as received by
// datasetRowEngine.
type engineDeleteCall struct {
	cond    map[string]interface{}
	scope   string // chunk index name or metadata tenant id
	dataset string
}

// datasetRowEngine keeps chunk rows of a tenant's shared index in memory and
// applies DeleteChunks the way the ES engine does: the datasetID argument is
// forced into the condition as an exact kb_id term, and every condition key
// must match exactly. It lets the dataset delete tests assert what survives in
// the shared index, not only which condition was sent.
type datasetRowEngine struct {
	fakeChatDocEngine
	rows          []map[string]interface{}
	chunkCalls    []engineDeleteCall
	metadataCalls []engineDeleteCall
}

func (e *datasetRowEngine) DeleteChunks(_ context.Context, cond map[string]interface{}, index, datasetID string) (int64, error) {
	e.chunkCalls = append(e.chunkCalls, engineDeleteCall{cond: cond, scope: index, dataset: datasetID})
	if datasetID == "" {
		return 0, errors.New("dataset_id is required")
	}
	scoped := make(map[string]interface{}, len(cond)+1)
	for k, v := range cond {
		scoped[k] = v
	}
	scoped["kb_id"] = datasetID
	kept := e.rows[:0]
	var deleted int64
	for _, row := range e.rows {
		if row["_index"] == index && rowMatches(row, scoped) {
			deleted++
			continue
		}
		kept = append(kept, row)
	}
	e.rows = kept
	return deleted, nil
}

func (e *datasetRowEngine) DeleteMetadata(_ context.Context, cond map[string]interface{}, tenantID string) (int64, error) {
	e.metadataCalls = append(e.metadataCalls, engineDeleteCall{cond: cond, scope: tenantID})
	return 0, nil
}

func rowMatches(row, cond map[string]interface{}) bool {
	for k, want := range cond {
		got, _ := row[k].(string)
		switch w := want.(type) {
		case string:
			if got != w {
				return false
			}
		case []string:
			found := false
			for _, item := range w {
				if item == got {
					found = true
					break
				}
			}
			if !found {
				return false
			}
		default:
			return false
		}
	}
	return true
}

func (e *datasetRowEngine) rowIDs() []string {
	ids := make([]string, 0, len(e.rows))
	for _, row := range e.rows {
		ids = append(ids, row["id"].(string))
	}
	sort.Strings(ids)
	return ids
}

// seedDatasetRows returns the chunk rows a compiled dataset leaves in the
// tenant index: a document chunk, a per-document compiled row, and
// dataset-scope compiled rows whose doc_id names no document row.
func seedDatasetRows(index, kbID, prefix string) []map[string]interface{} {
	return []map[string]interface{}{
		{"_index": index, "id": prefix + "-chunk", "kb_id": kbID, "doc_id": prefix + "-doc"},
		{"_index": index, "id": prefix + "-doc-graph", "kb_id": kbID, "doc_id": prefix + "-doc", "compile_kwd": "graph", "scope_kwd": "doc"},
		{"_index": index, "id": prefix + "-kb-graph", "kb_id": kbID, "doc_id": "graph:" + kbID, "compile_kwd": "graph", "scope_kwd": "dataset"},
		{"_index": index, "id": prefix + "-kb-tree", "kb_id": kbID, "doc_id": "tree:" + kbID, "compile_kwd": "tree", "scope_kwd": "dataset"},
		{"_index": index, "id": prefix + "-wiki-contribution", "kb_id": kbID, "doc_id": "wiki_contribution:" + prefix + "-doc", "scope_kwd": "doc"},
	}
}

func useMemoryStorage(t *testing.T) {
	t.Helper()
	factory := storage.GetStorageFactory()
	previous := factory.GetStorage()
	factory.SetStorage(storage.NewMemoryStorage())
	t.Cleanup(func() { factory.SetStorage(previous) })
}

// TestDeleteDatasetEngineDataScopesByDataset pins the conditions sent to the
// engine when a dataset is deleted: chunks and metadata are both selected by
// the exact kb_id alone. A doc_id list misses dataset-scope compiled rows,
// whose doc_id names no document row; an id list risks index.max_terms_count.
func TestDeleteDatasetEngineDataScopesByDataset(t *testing.T) {
	eng := &datasetRowEngine{}
	svc := &DatasetService{docEngine: eng}
	svc.deleteDatasetEngineData(context.Background(), "kb-1", "tenant-1")

	want := map[string]interface{}{"kb_id": "kb-1"}
	if len(eng.chunkCalls) != 1 {
		t.Fatalf("chunk delete calls = %d, want 1", len(eng.chunkCalls))
	}
	if call := eng.chunkCalls[0]; !reflect.DeepEqual(call.cond, want) || call.scope != "ragflow_tenant-1" || call.dataset != "kb-1" {
		t.Fatalf("chunk delete = %+v, want cond %v on ragflow_tenant-1 for kb-1", call, want)
	}
	if len(eng.metadataCalls) != 1 {
		t.Fatalf("metadata delete calls = %d, want 1", len(eng.metadataCalls))
	}
	if call := eng.metadataCalls[0]; !reflect.DeepEqual(call.cond, want) || call.scope != "tenant-1" {
		t.Fatalf("metadata delete = %+v, want cond %v for tenant-1", call, want)
	}
}

// TestDeleteDatasetEngineDataRejectsEmptyIDs pins the guard against an
// unscoped delete: without a dataset id the condition would select the whole
// tenant index, and without a tenant id the index name is wrong.
func TestDeleteDatasetEngineDataRejectsEmptyIDs(t *testing.T) {
	for _, tc := range []struct{ name, kbID, tenantID string }{
		{"empty dataset id", "", "tenant-1"},
		{"blank dataset id", "  ", "tenant-1"},
		{"empty tenant id", "kb-1", ""},
		{"blank tenant id", "kb-1", " \t"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			eng := &datasetRowEngine{rows: seedDatasetRows("ragflow_tenant-1", "kb-1", "a")}
			svc := &DatasetService{docEngine: eng}
			svc.deleteDatasetEngineData(context.Background(), tc.kbID, tc.tenantID)
			if len(eng.chunkCalls) != 0 || len(eng.metadataCalls) != 0 {
				t.Fatalf("engine deletes ran without a full scope: chunk=%v metadata=%v", eng.chunkCalls, eng.metadataCalls)
			}
			if len(eng.rows) != 5 {
				t.Fatalf("rows after a rejected delete = %v, want all 5 kept", eng.rowIDs())
			}
		})
	}
}

// TestDeleteDatasetsRemovesDatasetScopeArtifacts covers the reported residue:
// dataset-scope compiled rows (scope_kwd=dataset graph/tree buckets) carry
// synthetic doc_ids, so a doc_id-driven cleanup left them in the shared tenant
// index — and skipped the engine entirely once the dataset had no document.
// The delete must clear every row of the dataset and keep the other dataset of
// the same tenant intact.
func TestDeleteDatasetsRemovesDatasetScopeArtifacts(t *testing.T) {
	const (
		kbID    = "11111111111111111111111111111111"
		otherID = "22222222222222222222222222222222"
		index   = "ragflow_tenant-1"
	)
	for _, tc := range []struct {
		name         string
		withDocument bool
	}{
		{"dataset with documents", true},
		{"dataset with no document rows", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupServiceTestDB(t)
			pushServiceDB(t, db)
			ensureDatasetTestMembership(t, "tenant-1", "tenant-1", "owner")
			insertDatasetUpdateKB(t, kbID, "tenant-1", "Dataset")
			insertDatasetUpdateKB(t, otherID, "tenant-1", "Other")
			if tc.withDocument {
				if err := db.Exec("INSERT INTO document (id, kb_id, name, parser_id, parser_config, type, created_by, suffix, location) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", "a-doc", kbID, "Document", "general", "{}", "pdf", "tenant-1", "pdf", "").Error; err != nil {
					t.Fatal(err)
				}
			}
			useMemoryStorage(t)

			eng := &datasetRowEngine{rows: append(seedDatasetRows(index, kbID, "a"), seedDatasetRows(index, otherID, "b")...)}
			svc := testDatasetUpdateService(t)
			svc.docEngine = eng
			ctx := withDatasetTestContext(t.Context(), "tenant-1", "tenant-1")
			if _, code, err := svc.DeleteDatasets(ctx, []string{kbID}, false); err != nil || code != common.CodeSuccess {
				t.Fatalf("delete datasets: code=%v err=%v", code, err)
			}

			want := []string{"b-chunk", "b-doc-graph", "b-kb-graph", "b-kb-tree", "b-wiki-contribution"}
			if got := eng.rowIDs(); !reflect.DeepEqual(got, want) {
				t.Fatalf("rows after deleting %s = %v, want only the other dataset's rows %v", kbID, got, want)
			}
			if len(eng.chunkCalls) != 1 || !reflect.DeepEqual(eng.chunkCalls[0].cond, map[string]interface{}{"kb_id": kbID}) {
				t.Fatalf("chunk delete calls = %+v, want one exact kb_id delete", eng.chunkCalls)
			}
		})
	}
}

// TestDeleteDatasetsBatchScopesEachDataset pins a multi-dataset delete: each
// deleted dataset gets its own exact kb_id delete, and a dataset of the same
// tenant outside the request keeps every row.
func TestDeleteDatasetsBatchScopesEachDataset(t *testing.T) {
	const index = "ragflow_tenant-1"
	ids := []string{"11111111111111111111111111111111", "22222222222222222222222222222222"}
	keptID := "33333333333333333333333333333333"

	db := setupServiceTestDB(t)
	pushServiceDB(t, db)
	ensureDatasetTestMembership(t, "tenant-1", "tenant-1", "owner")
	insertDatasetUpdateKB(t, ids[0], "tenant-1", "First")
	insertDatasetUpdateKB(t, ids[1], "tenant-1", "Second")
	insertDatasetUpdateKB(t, keptID, "tenant-1", "Kept")
	useMemoryStorage(t)

	var rows []map[string]interface{}
	rows = append(rows, seedDatasetRows(index, ids[0], "a")...)
	rows = append(rows, seedDatasetRows(index, ids[1], "b")...)
	rows = append(rows, seedDatasetRows(index, keptID, "c")...)
	eng := &datasetRowEngine{rows: rows}
	svc := testDatasetUpdateService(t)
	svc.docEngine = eng
	ctx := withDatasetTestContext(t.Context(), "tenant-1", "tenant-1")
	result, code, err := svc.DeleteDatasets(ctx, ids, false)
	if err != nil || code != common.CodeSuccess {
		t.Fatalf("delete datasets: code=%v err=%v", code, err)
	}
	if result["success_count"] != len(ids) {
		t.Fatalf("success_count = %v, want %d", result["success_count"], len(ids))
	}

	want := []string{"c-chunk", "c-doc-graph", "c-kb-graph", "c-kb-tree", "c-wiki-contribution"}
	if got := eng.rowIDs(); !reflect.DeepEqual(got, want) {
		t.Fatalf("rows after the batch delete = %v, want only the kept dataset's rows %v", got, want)
	}
	deletedKBs := make([]string, 0, len(eng.chunkCalls))
	for _, call := range eng.chunkCalls {
		if len(call.cond) != 1 || call.cond["kb_id"] != call.dataset || call.scope != index {
			t.Fatalf("chunk delete %+v is not an exact kb_id delete on %s", call, index)
		}
		deletedKBs = append(deletedKBs, call.dataset)
	}
	sort.Strings(deletedKBs)
	if !reflect.DeepEqual(deletedKBs, ids) {
		t.Fatalf("chunk deletes targeted %v, want %v", deletedKBs, ids)
	}
}
