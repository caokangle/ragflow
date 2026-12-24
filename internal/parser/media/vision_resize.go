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
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"math"
	"strconv"
	"strings"

	xdraw "golang.org/x/image/draw"

	"ragflow/internal/common"
)

const (
	// DefaultVisionMaxImagePixels caps VLM input area at 6MP by default,
	// preserving wide engineering diagram legibility while keeping vision tokens
	// comfortably below 16k model context windows.
	DefaultVisionMaxImagePixels int64 = 6_000_000
	// DefaultVisionMaxImageEdge caps the longest image side at 3200px so 3:1
	// wide blueprints retain readable labels without overflowing token budgets.
	DefaultVisionMaxImageEdge int = 3200
	// DefaultVisionPNGFallbackThresholdBytes switches lossless PNG encoding to
	// quality-88 JPEG when the PNG exceeds 4 MiB to avoid oversized base64.
	DefaultVisionPNGFallbackThresholdBytes int = 4 * 1024 * 1024

	visionModelPromptReserveTokens int64 = 4096
	visionModelPixelsPerToken      int64 = 600
	minVisionModelBudgetPixels     int64 = 1_000_000
	visionFallbackJPEGQuality      int   = 88
)

// VisionImageStats captures original and dispatched image geometry/size for
// VLM observability and failure diagnostics.
type VisionImageStats struct {
	OrigWidth    int
	OrigHeight   int
	SentWidth    int
	SentHeight   int
	SentBytes    int
	EncodedBytes int
	Resized      bool
	MIME         string
}

// OrigPixels returns the original raster pixel count before any downsampling.
func (s VisionImageStats) OrigPixels() int64 {
	if s.OrigWidth <= 0 || s.OrigHeight <= 0 {
		return 0
	}
	return int64(s.OrigWidth) * int64(s.OrigHeight)
}

// SentPixels returns the pixel count of the image actually sent to the VLM.
func (s VisionImageStats) SentPixels() int64 {
	if s.SentWidth <= 0 || s.SentHeight <= 0 {
		return 0
	}
	return int64(s.SentWidth) * int64(s.SentHeight)
}

// Summary formats a concise single-line diagnostic summary for warning logs.
func (s VisionImageStats) Summary() string {
	if s.SentWidth > 0 && s.SentHeight > 0 {
		if s.Resized && s.OrigWidth > 0 && s.OrigHeight > 0 {
			return fmt.Sprintf("sent=%dx%d (%dpx, %dB, encoded=%dB), orig=%dx%d (%dpx)",
				s.SentWidth, s.SentHeight, s.SentPixels(), s.SentBytes, s.EncodedBytes,
				s.OrigWidth, s.OrigHeight, s.OrigPixels())
		}
		return fmt.Sprintf("sent=%dx%d (%dpx, %dB, encoded=%dB)",
			s.SentWidth, s.SentHeight, s.SentPixels(), s.SentBytes, s.EncodedBytes)
	}
	if s.EncodedBytes > 0 {
		return fmt.Sprintf("encoded=%dB", s.EncodedBytes)
	}
	return "unknown image size"
}

// VisionMaxImagePixels reads VISION_MAX_IMAGE_PIXELS, falling back to
// DefaultVisionMaxImagePixels on unset, malformed, or non-positive values.
func VisionMaxImagePixels() int64 {
	raw := strings.TrimSpace(common.GetEnv(common.EnvVisionMaxImagePixels))
	if raw == "" {
		return DefaultVisionMaxImagePixels
	}
	v, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || v <= 0 {
		return DefaultVisionMaxImagePixels
	}
	return v
}

// VisionMaxImageEdge reads VISION_MAX_IMAGE_EDGE, falling back to
// DefaultVisionMaxImageEdge on unset, malformed, or non-positive values.
func VisionMaxImageEdge() int {
	v := common.GetEnvInt(common.EnvVisionMaxImageEdge, DefaultVisionMaxImageEdge)
	if v <= 0 {
		return DefaultVisionMaxImageEdge
	}
	return v
}

// EffectiveVisionImageLimits combines the configured pixel/edge caps with the
// resolved VLM context window budget. When contextLength > 0, prompt+output
// headroom (4096 tokens) is reserved and remaining tokens map conservatively
// at 600 px/token with a 1M-pixel floor.
func EffectiveVisionImageLimits(contextLength int) (int64, int) {
	maxPixels := VisionMaxImagePixels()
	maxEdge := VisionMaxImageEdge()
	if contextLength > 0 {
		availTokens := int64(contextLength) - visionModelPromptReserveTokens
		var modelBudget int64
		switch {
		case availTokens <= 0:
			modelBudget = minVisionModelBudgetPixels
		case availTokens > math.MaxInt64/visionModelPixelsPerToken:
			modelBudget = math.MaxInt64
		default:
			modelBudget = availTokens * visionModelPixelsPerToken
			if modelBudget < minVisionModelBudgetPixels {
				modelBudget = minVisionModelBudgetPixels
			}
		}
		if modelBudget < maxPixels {
			maxPixels = modelBudget
		}
	}
	return maxPixels, maxEdge
}

// FitVisionImageDimensions computes aspect-ratio-preserving target dimensions
// bounded by both maxPixels and maxEdge. Images already within both bounds are
// returned unchanged with resized=false.
func FitVisionImageDimensions(w, h int, maxPixels int64, maxEdge int) (int, int, bool) {
	if w <= 0 || h <= 0 {
		return w, h, false
	}
	withinEdge := maxEdge <= 0 || (w <= maxEdge && h <= maxEdge)
	withinPixels := maxPixels <= 0 || int64(w)*int64(h) <= maxPixels
	if withinEdge && withinPixels {
		return w, h, false
	}

	scale := 1.0
	if maxEdge > 0 {
		if w > maxEdge {
			scale = min(scale, float64(maxEdge)/float64(w))
		}
		if h > maxEdge {
			scale = min(scale, float64(maxEdge)/float64(h))
		}
	}
	if maxPixels > 0 {
		area := float64(w) * float64(h)
		if area > float64(maxPixels) {
			scale = min(scale, math.Sqrt(float64(maxPixels)/area))
		}
	}

	dstW := max(1, int(math.Round(float64(w)*scale)))
	dstH := max(1, int(math.Round(float64(h)*scale)))
	if maxEdge > 0 {
		if dstW > maxEdge {
			dstW = maxEdge
		}
		if dstH > maxEdge {
			dstH = maxEdge
		}
	}
	for maxPixels > 0 && int64(dstW)*int64(dstH) > maxPixels && (dstW > 1 || dstH > 1) {
		if dstW >= dstH && dstW > 1 {
			dstW--
		} else if dstH > 1 {
			dstH--
		}
	}
	if dstW == w && dstH == h {
		return w, h, false
	}
	return dstW, dstH, true
}

// ResizeVisionRaster proportionally downsamples img using bilinear filtering
// only when it exceeds maxPixels or maxEdge; images within limits are returned
// untouched.
func ResizeVisionRaster(img image.Image, maxPixels int64, maxEdge int) (image.Image, VisionImageStats) {
	if img == nil {
		return nil, VisionImageStats{}
	}
	bounds := img.Bounds()
	origW, origH := bounds.Dx(), bounds.Dy()
	dstW, dstH, resized := FitVisionImageDimensions(origW, origH, maxPixels, maxEdge)
	stats := VisionImageStats{
		OrigWidth:  origW,
		OrigHeight: origH,
		SentWidth:  dstW,
		SentHeight: dstH,
		Resized:    resized,
	}
	if !resized {
		return img, stats
	}
	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	xdraw.BiLinear.Scale(dst, dst.Bounds(), img, bounds, xdraw.Src, nil)
	return dst, stats
}

// EncodeVisionRaster encodes img as a lossless PNG data URI when within
// pngFallbackThreshold, or falls back to quality-88 JPEG (compositing
// transparent pixels onto white) when lossless PNG exceeds the threshold.
func EncodeVisionRaster(img image.Image, maxBytes, pngFallbackThreshold int) (string, VisionImageStats, error) {
	if img == nil {
		return "", VisionImageStats{}, nil
	}
	if maxBytes <= 0 {
		maxBytes = ImageMaxBytes()
	}
	bounds := img.Bounds()
	stats := VisionImageStats{
		OrigWidth:  bounds.Dx(),
		OrigHeight: bounds.Dy(),
		SentWidth:  bounds.Dx(),
		SentHeight: bounds.Dy(),
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, img); err != nil {
		return "", stats, fmt.Errorf("vision image: encode raster: %w", err)
	}
	mimeType := "image/png"
	rawBytes := encoded.Bytes()
	if pngFallbackThreshold > 0 && len(rawBytes) > pngFallbackThreshold {
		var jpegBuf bytes.Buffer
		if err := jpeg.Encode(&jpegBuf, flattenImageToOpaqueWhite(img), &jpeg.Options{Quality: visionFallbackJPEGQuality}); err != nil {
			return "", stats, fmt.Errorf("vision image: encode fallback jpeg: %w", err)
		}
		mimeType = "image/jpeg"
		rawBytes = jpegBuf.Bytes()
	}
	if len(rawBytes) > maxBytes {
		stats.SentBytes = len(rawBytes)
		stats.MIME = mimeType
		return "", stats, fmt.Errorf("vision image: encoded raster exceeds %d bytes", maxBytes)
	}
	dataURI := "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(rawBytes)
	stats.SentBytes = len(rawBytes)
	stats.EncodedBytes = len(dataURI)
	stats.MIME = mimeType
	return dataURI, stats, nil
}

func flattenImageToOpaqueWhite(img image.Image) image.Image {
	type opaquer interface {
		Opaque() bool
	}
	if o, ok := img.(opaquer); ok && o.Opaque() {
		return img
	}
	bounds := img.Bounds()
	dst := image.NewRGBA(image.Rect(0, 0, bounds.Dx(), bounds.Dy()))
	xdraw.Draw(dst, dst.Bounds(), &image.Uniform{C: color.White}, image.Point{}, xdraw.Src)
	xdraw.Draw(dst, dst.Bounds(), img, bounds.Min, xdraw.Over)
	return dst
}
