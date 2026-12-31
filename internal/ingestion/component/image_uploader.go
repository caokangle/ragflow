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
	"context"
	"fmt"
	"strings"
	"sync"

	"ragflow/internal/common"

	"go.uber.org/zap"
)

type uploadedImageTrackerContextKey struct{}

// UploadedImageTracker records chunk image storage keys touched during one
// ingestion pipeline run in process memory so cold cancel/error/delete exits
// can reclaim orphan images (or a resurrected dataset bucket) with zero
// hot-path DB or storage calls. Safe for concurrent crop worker goroutines.
type UploadedImageTracker struct {
	mu   sync.Mutex
	seen map[string]struct{}
	keys []string
}

// WithUploadedImageTracker attaches a fresh UploadedImageTracker to ctx.
func WithUploadedImageTracker(ctx context.Context) (context.Context, *UploadedImageTracker) {
	tracker := &UploadedImageTracker{}
	return context.WithValue(ctx, uploadedImageTrackerContextKey{}, tracker), tracker
}

// Record appends key once in insertion order.
func (t *UploadedImageTracker) Record(key string) {
	if t == nil {
		return
	}
	key = strings.TrimSpace(key)
	if key == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.seen == nil {
		t.seen = make(map[string]struct{})
	}
	if _, dup := t.seen[key]; !dup {
		t.seen[key] = struct{}{}
		t.keys = append(t.keys, key)
	}
}

// Keys returns a snapshot copy of all recorded storage object keys.
func (t *UploadedImageTracker) Keys() []string {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.keys) == 0 {
		return nil
	}
	out := make([]string, len(t.keys))
	copy(out, t.keys)
	return out
}

func recordUploadedChunkImage(ctx context.Context, key string) {
	if ctx == nil {
		return
	}
	if tracker, ok := ctx.Value(uploadedImageTrackerContextKey{}).(*UploadedImageTracker); ok && tracker != nil {
		tracker.Record(key)
	}
}

// ImageUploader stores a chunk's raw image bytes and returns the img_id
// reference to persist in the index. It is the write-side counterpart to
// FetchBinary: injected into the chunker so the chunker can upload cropped /
// extracted images on the spot and drop the bytes, instead of carrying them
// across the component boundary.
type ImageUploader func(ctx context.Context, kbID, chunkID string, data []byte) (imgID string, err error)

// DefaultImageUploader stores image bytes at (bucket=kbID, key=chunkID) and
// returns img_id "<kb_id>-<chunk_id>". Mirrors image2id's storage_put +
// f"{bucket}-{objname}", minus re-encoding: the bytes are stored in whatever
// format the chunker produced.
func DefaultImageUploader(ctx context.Context, kbID, chunkID string, data []byte) (string, error) {
	storageImpl := resolveStorage()
	if storageImpl == nil {
		return "", fmt.Errorf("no storage backend registered")
	}
	if strings.TrimSpace(kbID) != "" {
		// Record before Put so even an upload cancelled mid-PutObject after
		// MakeBucket auto-created a deleted dataset's bucket is tracked for
		// cold-path reclamation.
		recordUploadedChunkImage(ctx, chunkID)
	}
	if err := storageImpl.Put(ctx, kbID, chunkID, data); err != nil {
		return "", fmt.Errorf("store chunk image (%q,%q): %w", kbID, chunkID, err)
	}
	return kbID + "-" + chunkID, nil
}

// CleanupAbortedChunkImages reclaims chunk image storage artifacts on cold
// abort or concurrent delete paths. When datasetDeleted is confirmed true
// (knowledgebase row physically absent with gorm.ErrRecordNotFound), it calls
// RemoveBucket so any dataset bucket auto-created by a late in-flight Put after
// dataset deletion is removed along with its objects. When the dataset still
// exists (or DB liveness could not confirm deletion), it removes only this
// run's imageKeys without touching sibling documents in the same bucket.
func CleanupAbortedChunkImages(ctx context.Context, kbID string, datasetDeleted bool, imageKeys []string) {
	kbID = strings.TrimSpace(kbID)
	if kbID == "" {
		return
	}
	if datasetDeleted {
		storageImpl := resolveStorage()
		if storageImpl == nil {
			return
		}
		if err := storageImpl.RemoveBucket(ctx, kbID); err != nil {
			common.Warn("failed to remove resurrected bucket for deleted dataset",
				zap.String("kb_id", kbID), zap.Error(err))
		}
		return
	}
	CleanupUploadedChunkImages(ctx, kbID, imageKeys)
}

// CleanupUploadedChunkImages best-effort removes chunk image objects uploaded
// during an aborted or concurrently deleted document parse run. It checks
// BucketExistsWithError first and only calls Remove — never Put or MakeBucket —
// so a dataset bucket already removed by dataset deletion is never recreated.
func CleanupUploadedChunkImages(ctx context.Context, kbID string, imageKeys []string) {
	kbID = strings.TrimSpace(kbID)
	if kbID == "" || len(imageKeys) == 0 {
		return
	}
	storageImpl := resolveStorage()
	if storageImpl == nil {
		return
	}
	exists, err := storageImpl.BucketExistsWithError(ctx, kbID)
	if err != nil {
		common.Warn("skip aborted chunk image cleanup: bucket check failed",
			zap.String("kb_id", kbID), zap.Error(err))
		return
	}
	if !exists {
		return
	}
	seen := make(map[string]struct{}, len(imageKeys))
	for _, key := range imageKeys {
		key = strings.TrimSpace(key)
		if key == "" {
			continue
		}
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		if rmErr := storageImpl.Remove(ctx, kbID, key); rmErr != nil {
			common.Warn("failed to remove orphan chunk image for deleted document",
				zap.String("kb_id", kbID), zap.String("key", key), zap.Error(rmErr))
		}
	}
}
