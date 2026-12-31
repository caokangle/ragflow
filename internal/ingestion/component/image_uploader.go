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

	"ragflow/internal/common"

	"go.uber.org/zap"
)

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
	if err := storageImpl.Put(ctx, kbID, chunkID, data); err != nil {
		return "", fmt.Errorf("store chunk image (%q,%q): %w", kbID, chunkID, err)
	}
	return kbID + "-" + chunkID, nil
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
