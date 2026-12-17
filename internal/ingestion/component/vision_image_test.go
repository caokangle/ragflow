//
// Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

package component

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/png"
	"strings"
	"testing"
)

func TestMaterializeInlineVisionImageNoEdgeLimitKeepsVLM(t *testing.T) {
	var encoded bytes.Buffer
	// Width exceeds the former 12000-edge guard. With the edge limit removed
	// (aligned to Python's picture.py, which imposes none) the inline image is
	// still materialized and its VLM payload preserved for the vision model.
	wide := image.NewRGBA(image.Rect(0, 0, 12001, 1))
	if err := png.Encode(&encoded, wide); err != nil {
		t.Fatalf("encode wide image: %v", err)
	}
	dataURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(encoded.Bytes())

	materialized, err := materializeInlineVisionImage(dataURI)
	if err != nil {
		t.Fatalf("materializeInlineVisionImage: %v", err)
	}
	if materialized == nil || materialized.VLMData != dataURI || !isUsableVisionImage(materialized.VLMData) {
		t.Fatalf("wide inline image must preserve its valid VLM payload (no edge limit): %#v", materialized)
	}
}

func TestIsUsableVisionImageRejectsPayloadOverVLMByteBudget(t *testing.T) {
	encodedLength := base64.StdEncoding.EncodedLen(maxVisionImageBytes + 3)
	payload := strings.Repeat("A", encodedLength)
	if isUsableVisionImage(payload) {
		t.Fatal("base64 payload above the VLM byte budget must be rejected")
	}
}

func TestVisionPageImageCache_BoundedLRUAndClear(t *testing.T) {
	// Nil receiver must be safe.
	var nilCache *visionPageImageCache
	if _, ok := nilCache.Get(0); ok {
		t.Fatal("nil cache must miss")
	}
	nilCache.Put(0, image.NewRGBA(image.Rect(0, 0, 1, 1)))
	nilCache.Clear()
	if nilCache.Len() != 0 {
		t.Fatalf("nil cache Len = %d, want 0", nilCache.Len())
	}

	cache := newVisionPageImageCache(4)
	img := func(w int) image.Image { return image.NewRGBA(image.Rect(0, 0, w, 1)) }

	// Nil images are never stored.
	cache.Put(0, nil)
	if cache.Len() != 0 {
		t.Fatalf("Len after nil Put = %d, want 0", cache.Len())
	}

	// Fill to capacity [1, 2, 3, 4].
	for p := 1; p <= 4; p++ {
		cache.Put(p, img(p))
	}
	if cache.Len() != 4 {
		t.Fatalf("Len = %d, want 4", cache.Len())
	}

	// Touch page 1 -> promotes 1 to MRU; order becomes [2, 3, 4, 1].
	got, ok := cache.Get(1)
	if !ok || got.Bounds().Dx() != 1 {
		t.Fatalf("Get(1) = (%v, %v), want width 1 hit", got, ok)
	}

	// Insert page 5 -> evicts LRU page 2; order becomes [3, 4, 1, 5].
	cache.Put(5, img(5))
	if cache.Len() != 4 {
		t.Fatalf("Len after eviction = %d, want 4", cache.Len())
	}
	if _, ok := cache.Get(2); ok {
		t.Fatal("expected LRU page 2 to be evicted")
	}
	for _, p := range []int{1, 3, 4, 5} {
		if g, ok := cache.Get(p); !ok || g.Bounds().Dx() != p {
			t.Fatalf("Get(%d) = (%v, %v), want hit with width %d", p, g, ok, p)
		}
	}

	// Updating an existing page replaces its image without growing Len.
	cache.Put(3, img(30))
	if cache.Len() != 4 {
		t.Fatalf("Len after update = %d, want 4", cache.Len())
	}
	if g, ok := cache.Get(3); !ok || g.Bounds().Dx() != 30 {
		t.Fatalf("Get(3) after update = (%v, %v), want width 30", g, ok)
	}

	// Clear releases all entries.
	cache.Clear()
	if cache.Len() != 0 {
		t.Fatalf("Len after Clear = %d, want 0", cache.Len())
	}
	if _, ok := cache.Get(3); ok {
		t.Fatal("expected miss after Clear")
	}
}
