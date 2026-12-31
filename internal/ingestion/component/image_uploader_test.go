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
	"fmt"
	"sync"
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

func TestUploadedImageTrackerAndCleanupAbortedChunkImages(t *testing.T) {
	store := storage.NewMemoryStorage()
	prev := SetStorageFactoryOverride
	SetStorageFactoryOverride = func() storage.Storage { return store }
	t.Cleanup(func() { SetStorageFactoryOverride = prev })

	// Seed sibling document assets in kb-live before concurrent uploads.
	if err := store.Put(t.Context(), "kb-live", "sibling-doc.pdf", []byte("pdf")); err != nil {
		t.Fatal(err)
	}
	if err := store.Put(t.Context(), "kb-live", "sibling-crop-1", []byte("png")); err != nil {
		t.Fatal(err)
	}

	ctx, tracker := WithUploadedImageTracker(t.Context())
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		chunkID := fmt.Sprintf("aborted-crop-%d", i)
		go func() {
			defer wg.Done()
			if _, err := DefaultImageUploader(ctx, "kb-live", chunkID, []byte("crop")); err != nil {
				t.Errorf("DefaultImageUploader(%s): %v", chunkID, err)
			}
		}()
	}
	wg.Wait()

	keys := tracker.Keys()
	if len(keys) != 16 {
		t.Fatalf("tracked keys = %d, want 16", len(keys))
	}

	// Dataset still alive: remove only tracked keys, keep sibling assets & bucket.
	CleanupAbortedChunkImages(t.Context(), "kb-live", false, keys)
	for _, k := range keys {
		if store.ObjExist(t.Context(), "kb-live", k) {
			t.Fatalf("aborted key %s survived CleanupAbortedChunkImages(datasetDeleted=false)", k)
		}
	}
	if !store.ObjExist(t.Context(), "kb-live", "sibling-doc.pdf") || !store.ObjExist(t.Context(), "kb-live", "sibling-crop-1") {
		t.Fatal("sibling assets in kb-live were damaged")
	}

	// Dataset deleted: late DefaultImageUploader resurrects bucket kb-deleted,
	// then CleanupAbortedChunkImages(..., datasetDeleted=true, ...) drops both
	// the late object and the resurrected bucket.
	ctxDel, delTracker := WithUploadedImageTracker(t.Context())
	if _, err := DefaultImageUploader(ctxDel, "kb-deleted", "late-crop-1", []byte("crop")); err != nil {
		t.Fatal(err)
	}
	if !store.BucketExists(t.Context(), "kb-deleted") {
		t.Fatal("expected late Put to auto-create bucket kb-deleted")
	}
	CleanupAbortedChunkImages(t.Context(), "kb-deleted", true, delTracker.Keys())
	if store.ObjExist(t.Context(), "kb-deleted", "late-crop-1") {
		t.Fatal("late-crop-1 survived CleanupAbortedChunkImages(datasetDeleted=true)")
	}
	if store.BucketExists(t.Context(), "kb-deleted") {
		t.Fatal("resurrected bucket kb-deleted survived CleanupAbortedChunkImages(datasetDeleted=true)")
	}
}
