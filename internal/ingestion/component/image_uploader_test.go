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

package component

import (
	"testing"

	"ragflow/internal/storage"
)

func TestCleanupUploadedChunkImagesRemovesKeysOnlyWhenBucketExists(t *testing.T) {
	store := storage.NewMemoryStorage()
	prev := SetStorageFactoryOverride
	SetStorageFactoryOverride = func() storage.Storage { return store }
	t.Cleanup(func() { SetStorageFactoryOverride = prev })

	// Missing bucket must never be created.
	CleanupUploadedChunkImages(t.Context(), "kb-missing", []string{"chunk-1", "chunk-2"})
	if store.BucketExists(t.Context(), "kb-missing") {
		t.Fatal("CleanupUploadedChunkImages recreated missing bucket kb-missing")
	}

	// Existing bucket: only listed keys are removed; sibling keys remain.
	if err := store.Put(t.Context(), "kb-live", "chunk-1", []byte("a")); err != nil {
		t.Fatal(err)
	}
	if err := store.Put(t.Context(), "kb-live", "sibling", []byte("b")); err != nil {
		t.Fatal(err)
	}
	CleanupUploadedChunkImages(t.Context(), "kb-live", []string{"chunk-1", "chunk-1", "nonexistent"})
	if store.ObjExist(t.Context(), "kb-live", "chunk-1") {
		t.Fatal("chunk-1 was not removed from kb-live")
	}
	if !store.ObjExist(t.Context(), "kb-live", "sibling") {
		t.Fatal("sibling object must remain intact")
	}
}
