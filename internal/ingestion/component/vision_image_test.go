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
	"image/color"
	"image/png"
	"math"
	"strings"
	"testing"

	"ragflow/internal/common"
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

func decodeDataURIImage(t *testing.T, dataURI string) (image.Image, string) {
	t.Helper()
	raw, err := decodeVisionPayload(dataURI)
	if err != nil {
		t.Fatalf("decodeVisionPayload: %v", err)
	}
	img, format, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("image.Decode: %v", err)
	}
	return img, format
}

func TestEffectiveVisionImageLimits(t *testing.T) {
	t.Run("defaults and context length budgets", func(t *testing.T) {
		t.Setenv(common.EnvVisionMaxImagePixels, "")
		t.Setenv(common.EnvVisionMaxImageEdge, "")

		cases := []struct {
			name          string
			contextLength int
			wantPixels    int64
			wantEdge      int
		}{
			{"unknown context uses default 6MP", 0, 6_000_000, 3200},
			{"16384 context capped by default 6MP", 16384, 6_000_000, 3200},
			{"8192 context tightens to 2.4576MP", 8192, 2_457_600, 3200},
			{"4096 context floors at 1MP", 4096, 1_000_000, 3200},
			{"2048 context floors at 1MP", 2048, 1_000_000, 3200},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				gotPixels, gotEdge := effectiveVisionImageLimits(tc.contextLength)
				if gotPixels != tc.wantPixels || gotEdge != tc.wantEdge {
					t.Fatalf("effectiveVisionImageLimits(%d) = (%d, %d), want (%d, %d)",
						tc.contextLength, gotPixels, gotEdge, tc.wantPixels, tc.wantEdge)
				}
			})
		}
	})

	t.Run("env overrides and invalid fallback", func(t *testing.T) {
		t.Setenv(common.EnvVisionMaxImagePixels, "8000000")
		t.Setenv(common.EnvVisionMaxImageEdge, "4000")
		gotPixels, gotEdge := effectiveVisionImageLimits(16384)
		// (16384 - 4096) * 600 = 7_372_800 < 8_000_000
		if gotPixels != 7_372_800 || gotEdge != 4000 {
			t.Fatalf("16384 with 8MP env = (%d, %d), want (7372800, 4000)", gotPixels, gotEdge)
		}

		t.Setenv(common.EnvVisionMaxImagePixels, "bad")
		t.Setenv(common.EnvVisionMaxImageEdge, "-10")
		gotPixels, gotEdge = effectiveVisionImageLimits(0)
		if gotPixels != defaultVisionMaxImagePixels || gotEdge != defaultVisionMaxImageEdge {
			t.Fatalf("invalid env fallback = (%d, %d), want (%d, %d)",
				gotPixels, gotEdge, defaultVisionMaxImagePixels, defaultVisionMaxImageEdge)
		}
	})
}

func TestPrepareVisionRasterForVLM_NormalA4UnchangedPNG(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	a4 := image.NewRGBA(image.Rect(0, 0, 1786, 2525))
	dataURI, stats, err := prepareVisionRasterForVLM(a4, 16384)
	if err != nil {
		t.Fatalf("prepareVisionRasterForVLM: %v", err)
	}
	if stats.Resized {
		t.Fatalf("normal A4 (1786x2525) must not be downsampled: %+v", stats)
	}
	if stats.OrigWidth != 1786 || stats.OrigHeight != 2525 || stats.SentWidth != 1786 || stats.SentHeight != 2525 {
		t.Fatalf("unexpected A4 stats: %+v", stats)
	}
	if !strings.HasPrefix(dataURI, "data:image/png;base64,") {
		t.Fatalf("normal A4 should stay lossless PNG, got prefix %q", dataURI[:min(32, len(dataURI))])
	}
	decoded, format := decodeDataURIImage(t, dataURI)
	if format != "png" || decoded.Bounds().Dx() != 1786 || decoded.Bounds().Dy() != 2525 {
		t.Fatalf("decoded A4 = %s %v, want png 1786x2525", format, decoded.Bounds())
	}
}

func TestPrepareVisionRasterForVLM_WideEngineeringBlueprintDownsampled(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	// Simulate C909 wide engineering blueprint: 6000x2800 = 16.8M px.
	blueprint := image.NewRGBA(image.Rect(0, 0, 6000, 2800))
	dataURI, stats, err := prepareVisionRasterForVLM(blueprint, 16384)
	if err != nil {
		t.Fatalf("prepareVisionRasterForVLM: %v", err)
	}
	if !stats.Resized {
		t.Fatalf("6000x2800 blueprint must be downsampled: %+v", stats)
	}
	if stats.OrigWidth != 6000 || stats.OrigHeight != 2800 {
		t.Fatalf("orig dimensions = %dx%d, want 6000x2800", stats.OrigWidth, stats.OrigHeight)
	}
	if stats.SentWidth > 3200 || stats.SentHeight > 3200 {
		t.Fatalf("sent dimensions %dx%d exceed max edge 3200", stats.SentWidth, stats.SentHeight)
	}
	if stats.SentPixels() > 6_000_000 {
		t.Fatalf("sent pixels %d exceed 6_000_000", stats.SentPixels())
	}
	origAspect := float64(6000) / float64(2800)
	gotAspect := float64(stats.SentWidth) / float64(stats.SentHeight)
	if math.Abs(origAspect-gotAspect) > 0.01 {
		t.Fatalf("aspect ratio drifted: got %.4f (%dx%d), want %.4f", gotAspect, stats.SentWidth, stats.SentHeight, origAspect)
	}
	decoded, _ := decodeDataURIImage(t, dataURI)
	if decoded.Bounds().Dx() != stats.SentWidth || decoded.Bounds().Dy() != stats.SentHeight {
		t.Fatalf("decoded bounds %v do not match stats %dx%d", decoded.Bounds(), stats.SentWidth, stats.SentHeight)
	}
}

func TestPrepareVisionRasterForVLM_SmallContextModelTightensBudget(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	// 1786x2525 (~4.51M px) fits under the default 6MP ceiling, but an 8192-token
	// VLM only allows (8192-4096)*600 = 2,457,600 px.
	img := image.NewRGBA(image.Rect(0, 0, 1786, 2525))
	dataURI, stats, err := prepareVisionRasterForVLM(img, 8192)
	if err != nil {
		t.Fatalf("prepareVisionRasterForVLM: %v", err)
	}
	if !stats.Resized {
		t.Fatalf("expected 1786x2525 to resize for 8192-token model: %+v", stats)
	}
	if stats.SentPixels() > 2_457_600 {
		t.Fatalf("sent pixels = %d, want <= 2457600", stats.SentPixels())
	}
	origAspect := float64(1786) / float64(2525)
	gotAspect := float64(stats.SentWidth) / float64(stats.SentHeight)
	if math.Abs(origAspect-gotAspect) > 0.01 {
		t.Fatalf("aspect ratio drifted: got %.4f (%dx%d), want %.4f", gotAspect, stats.SentWidth, stats.SentHeight, origAspect)
	}
	decoded, _ := decodeDataURIImage(t, dataURI)
	if decoded.Bounds().Dx() != stats.SentWidth || decoded.Bounds().Dy() != stats.SentHeight {
		t.Fatalf("decoded bounds %v do not match stats %dx%d", decoded.Bounds(), stats.SentWidth, stats.SentHeight)
	}
}

func TestEncodeVisionRaster_LargePNGFallsBackToJPEG(t *testing.T) {
	origThreshold := visionPNGFallbackThresholdBytes
	visionPNGFallbackThresholdBytes = 256
	t.Cleanup(func() { visionPNGFallbackThresholdBytes = origThreshold })

	// Patterned semi-transparent raster so PNG exceeds 256 bytes and exercises
	// alpha-to-white flattening on JPEG fallback.
	img := image.NewRGBA(image.Rect(0, 0, 120, 80))
	for y := 0; y < 80; y++ {
		for x := 0; x < 120; x++ {
			if x < 20 && y < 20 {
				img.SetRGBA(x, y, color.RGBA{0, 0, 0, 0})
			} else {
				img.SetRGBA(x, y, color.RGBA{uint8((x * 7) % 256), uint8((y * 13) % 256), uint8((x + y) % 256), 255})
			}
		}
	}

	dataURI, stats, err := encodeVisionRasterWithStats(img)
	if err != nil {
		t.Fatalf("encodeVisionRasterWithStats: %v", err)
	}
	if !strings.HasPrefix(dataURI, "data:image/jpeg;base64,") || stats.MIME != "image/jpeg" {
		t.Fatalf("expected JPEG fallback for PNG above threshold, got mime=%q prefix=%q",
			stats.MIME, dataURI[:min(32, len(dataURI))])
	}
	decoded, format := decodeDataURIImage(t, dataURI)
	if format != "jpeg" || decoded.Bounds().Dx() != 120 || decoded.Bounds().Dy() != 80 {
		t.Fatalf("decoded JPEG = %s %v, want jpeg 120x80", format, decoded.Bounds())
	}
	// Transparent corner must flatten onto white, not black.
	r, g, b, _ := decoded.At(5, 5).RGBA()
	if uint8(r>>8) < 220 || uint8(g>>8) < 220 || uint8(b>>8) < 220 {
		t.Fatalf("transparent corner flattened to (%d,%d,%d), want white", uint8(r>>8), uint8(g>>8), uint8(b>>8))
	}
}

func TestPrepareVisionPayloadForVLM_PreservesSmallAndResizesOversized(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	// Small inline image passes through byte-identical without re-encoding.
	var smallBuf bytes.Buffer
	if err := png.Encode(&smallBuf, image.NewRGBA(image.Rect(0, 0, 320, 240))); err != nil {
		t.Fatal(err)
	}
	smallURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(smallBuf.Bytes())
	gotSmall, smallStats, err := prepareVisionPayloadForVLM(smallURI, 16384)
	if err != nil {
		t.Fatalf("prepareVisionPayloadForVLM(small): %v", err)
	}
	if gotSmall != smallURI || smallStats.Resized || smallStats.SentWidth != 320 || smallStats.SentHeight != 240 {
		t.Fatalf("small inline image should pass through unchanged: resized=%v stats=%+v", smallStats.Resized, smallStats)
	}

	// Oversized inline image (4000x2000 = 8M px) is downsampled within 3200 edge & 6MP.
	var bigBuf bytes.Buffer
	if err := png.Encode(&bigBuf, image.NewRGBA(image.Rect(0, 0, 4000, 2000))); err != nil {
		t.Fatal(err)
	}
	bigURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(bigBuf.Bytes())
	gotBig, bigStats, err := prepareVisionPayloadForVLM(bigURI, 16384)
	if err != nil {
		t.Fatalf("prepareVisionPayloadForVLM(big): %v", err)
	}
	if !bigStats.Resized || bigStats.OrigWidth != 4000 || bigStats.OrigHeight != 2000 {
		t.Fatalf("oversized inline image must resize: %+v", bigStats)
	}
	if bigStats.SentWidth > 3200 || bigStats.SentHeight > 3200 || bigStats.SentPixels() > 6_000_000 {
		t.Fatalf("oversized inline image still above limits: %+v", bigStats)
	}
	decoded, _ := decodeDataURIImage(t, gotBig)
	if decoded.Bounds().Dx() != bigStats.SentWidth || decoded.Bounds().Dy() != bigStats.SentHeight {
		t.Fatalf("decoded resized inline image %v != stats %dx%d", decoded.Bounds(), bigStats.SentWidth, bigStats.SentHeight)
	}
}

func TestPrepareVisionImageForVLM_WhitespaceAroundInvalidBase64DoesNotValidate(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	cases := []struct {
		name    string
		raw     string
		wantVal bool
	}{
		{"invalid raw base64 with leading/trailing spaces", "  !!!not-base64!!!  ", false},
		{"invalid data URI with whitespace", "\t data:image/png;base64,!!!bad!!! \n", false},
		{"whitespace only clears payload", "   \t\n  ", false},
		{"valid base64 of non-image bytes with spaces", "  YWJjZA==  ", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := &visionImage{VLMData: tc.raw, VLMDataValidated: false}
			if err := prepareVisionImageForVLM(res, 16384); err != nil {
				t.Fatalf("prepareVisionImageForVLM: %v", err)
			}
			if res.VLMDataValidated != tc.wantVal {
				t.Fatalf("VLMDataValidated = %v, want %v (data=%q stats=%+v)",
					res.VLMDataValidated, tc.wantVal, res.VLMData, res.Stats)
			}
		})
	}

	// Valid PNG with surrounding whitespace still trims and validates cleanly.
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 32, 24))); err != nil {
		t.Fatal(err)
	}
	trimmedURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
	res := &visionImage{VLMData: "  " + trimmedURI + "\n", VLMDataValidated: false}
	if err := prepareVisionImageForVLM(res, 16384); err != nil {
		t.Fatalf("prepareVisionImageForVLM(valid png): %v", err)
	}
	if !res.VLMDataValidated || res.VLMData != trimmedURI {
		t.Fatalf("valid PNG with whitespace: validated=%v dataMatch=%v stats=%+v",
			res.VLMDataValidated, res.VLMData == trimmedURI, res.Stats)
	}
}
