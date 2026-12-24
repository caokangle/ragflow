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

package media

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"strings"
	"sync"
	"testing"

	"ragflow/internal/common"
)

func decodeTestDataURI(t *testing.T, dataURI string) (image.Image, string) {
	t.Helper()
	comma := strings.IndexByte(dataURI, ',')
	if comma < 0 {
		t.Fatalf("missing data URI comma in %q", dataURI[:min(32, len(dataURI))])
	}
	raw, err := base64.StdEncoding.DecodeString(dataURI[comma+1:])
	if err != nil {
		t.Fatalf("base64 decode: %v", err)
	}
	img, format, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("image.Decode: %v", err)
	}
	return img, format
}

func TestEffectiveVisionImageLimits(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	cases := []struct {
		name          string
		contextLength int
		wantPixels    int64
		wantEdge      int
	}{
		{"unknown context uses 6MP default", 0, 6_000_000, 3200},
		{"16384 context capped by 6MP default", 16384, 6_000_000, 3200},
		{"8192 context tightens to 2.4576MP", 8192, 2_457_600, 3200},
		{"4096 context floors at 1MP", 4096, 1_000_000, 3200},
		{"2048 context floors at 1MP", 2048, 1_000_000, 3200},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotPixels, gotEdge := EffectiveVisionImageLimits(tc.contextLength)
			if gotPixels != tc.wantPixels || gotEdge != tc.wantEdge {
				t.Fatalf("EffectiveVisionImageLimits(%d) = (%d, %d), want (%d, %d)",
					tc.contextLength, gotPixels, gotEdge, tc.wantPixels, tc.wantEdge)
			}
		})
	}

	t.Run("env overrides and invalid fallback", func(t *testing.T) {
		t.Setenv(common.EnvVisionMaxImagePixels, "8000000")
		t.Setenv(common.EnvVisionMaxImageEdge, "4000")
		gotPixels, gotEdge := EffectiveVisionImageLimits(16384)
		if gotPixels != 7_372_800 || gotEdge != 4000 {
			t.Fatalf("16384 with 8MP env = (%d, %d), want (7372800, 4000)", gotPixels, gotEdge)
		}

		t.Setenv(common.EnvVisionMaxImagePixels, "invalid")
		t.Setenv(common.EnvVisionMaxImageEdge, "0")
		gotPixels, gotEdge = EffectiveVisionImageLimits(0)
		if gotPixels != DefaultVisionMaxImagePixels || gotEdge != DefaultVisionMaxImageEdge {
			t.Fatalf("invalid env fallback = (%d, %d), want (%d, %d)",
				gotPixels, gotEdge, DefaultVisionMaxImagePixels, DefaultVisionMaxImageEdge)
		}
	})
}

func TestResizeAndEncodeVisionRaster_NormalA4UnchangedPNG(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	maxPixels, maxEdge := EffectiveVisionImageLimits(16384)
	a4 := image.NewRGBA(image.Rect(0, 0, 1786, 2525))
	resized, stats := ResizeVisionRaster(a4, maxPixels, maxEdge)
	if stats.Resized || resized != a4 {
		t.Fatalf("normal A4 (1786x2525) must remain untouched: %+v", stats)
	}
	dataURI, encStats, err := EncodeVisionRaster(resized, ImageMaxBytes(), DefaultVisionPNGFallbackThresholdBytes)
	if err != nil {
		t.Fatalf("EncodeVisionRaster: %v", err)
	}
	if !strings.HasPrefix(dataURI, "data:image/png;base64,") || encStats.MIME != "image/png" {
		t.Fatalf("expected PNG data URI, got mime=%q", encStats.MIME)
	}
	decoded, format := decodeTestDataURI(t, dataURI)
	if format != "png" || decoded.Bounds().Dx() != 1786 || decoded.Bounds().Dy() != 2525 {
		t.Fatalf("decoded = %s %v, want png 1786x2525", format, decoded.Bounds())
	}
}

func TestResizeAndEncodeVisionRaster_WideEngineeringBlueprintDownsampled(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	// Simulate C909 wide engineering blueprint: 6000x2800 = 16.8M px.
	maxPixels, maxEdge := EffectiveVisionImageLimits(16384)
	blueprint := image.NewRGBA(image.Rect(0, 0, 6000, 2800))
	resized, stats := ResizeVisionRaster(blueprint, maxPixels, maxEdge)
	if !stats.Resized {
		t.Fatalf("6000x2800 blueprint must be downsampled: %+v", stats)
	}
	if stats.OrigWidth != 6000 || stats.OrigHeight != 2800 {
		t.Fatalf("orig = %dx%d, want 6000x2800", stats.OrigWidth, stats.OrigHeight)
	}
	if stats.SentWidth > 3200 || stats.SentHeight > 3200 {
		t.Fatalf("sent %dx%d exceeds 3200 edge", stats.SentWidth, stats.SentHeight)
	}
	if stats.SentPixels() > 6_000_000 {
		t.Fatalf("sent pixels %d exceeds 6M", stats.SentPixels())
	}
	origAspect := float64(6000) / float64(2800)
	gotAspect := float64(stats.SentWidth) / float64(stats.SentHeight)
	if math.Abs(origAspect-gotAspect) > 0.01 {
		t.Fatalf("aspect ratio drifted: got %.4f (%dx%d), want %.4f", gotAspect, stats.SentWidth, stats.SentHeight, origAspect)
	}
	dataURI, _, err := EncodeVisionRaster(resized, ImageMaxBytes(), DefaultVisionPNGFallbackThresholdBytes)
	if err != nil {
		t.Fatalf("EncodeVisionRaster: %v", err)
	}
	decoded, _ := decodeTestDataURI(t, dataURI)
	if decoded.Bounds().Dx() != stats.SentWidth || decoded.Bounds().Dy() != stats.SentHeight {
		t.Fatalf("decoded bounds %v != stats %dx%d", decoded.Bounds(), stats.SentWidth, stats.SentHeight)
	}
}

func TestResizeVisionRaster_SmallContextModelTightensBudget(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	maxPixels, maxEdge := EffectiveVisionImageLimits(8192)
	if maxPixels != 2_457_600 {
		t.Fatalf("8192 maxPixels = %d, want 2457600", maxPixels)
	}
	a4 := image.NewRGBA(image.Rect(0, 0, 1786, 2525))
	resized, stats := ResizeVisionRaster(a4, maxPixels, maxEdge)
	if !stats.Resized || stats.SentPixels() > 2_457_600 {
		t.Fatalf("expected 1786x2525 to resize under 2457600 px for 8192 context: %+v", stats)
	}
	if resized.Bounds().Dx() != stats.SentWidth || resized.Bounds().Dy() != stats.SentHeight {
		t.Fatalf("resized bounds %v != stats %dx%d", resized.Bounds(), stats.SentWidth, stats.SentHeight)
	}
}

func TestEncodeVisionRaster_LargePNGFallsBackToJPEGAndConcurrentSafe(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 160, 120))
	for y := 0; y < 120; y++ {
		for x := 0; x < 160; x++ {
			if x < 20 && y < 20 {
				img.SetRGBA(x, y, color.RGBA{0, 0, 0, 0})
			} else {
				img.SetRGBA(x, y, color.RGBA{uint8((x * 11) % 256), uint8((y * 17) % 256), uint8((x ^ y) % 256), 255})
			}
		}
	}

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resized, stats := ResizeVisionRaster(img, 10_000, 100)
			if !stats.Resized || stats.SentWidth > 100 || stats.SentHeight > 100 || stats.SentPixels() > 10_000 {
				errs <- nil
				t.Errorf("unexpected concurrent resize stats: %+v", stats)
				return
			}
			uri, encStats, err := EncodeVisionRaster(resized, ImageMaxBytes(), 256)
			if err != nil {
				errs <- err
				return
			}
			if !strings.HasPrefix(uri, "data:image/jpeg;base64,") || encStats.MIME != "image/jpeg" {
				t.Errorf("expected JPEG fallback, got mime=%q", encStats.MIME)
			}
			decoded, format := decodeTestDataURI(t, uri)
			if format != "jpeg" {
				t.Errorf("decoded format = %q, want jpeg", format)
			}
			r, g, b, _ := decoded.At(2, 2).RGBA()
			if uint8(r>>8) < 220 || uint8(g>>8) < 220 || uint8(b>>8) < 220 {
				t.Errorf("transparent corner flattened to (%d,%d,%d), want white", uint8(r>>8), uint8(g>>8), uint8(b>>8))
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
}
