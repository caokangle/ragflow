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
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	"io"
	"strings"
	"sync"

	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"

	"ragflow/internal/parser/media"
	parserlib "ragflow/internal/parser/parser"
)

var (
	maxVisionImageBytes = media.ImageMaxBytes()
	maxVLMEncodedBytes  = (maxVisionImageBytes+2)/3*4 + 256
	// visionPNGFallbackThresholdBytes switches lossless PNG encoding to high-quality
	// JPEG when the PNG payload exceeds 4 MiB so large rasters do not bloat base64.
	visionPNGFallbackThresholdBytes = media.DefaultVisionPNGFallbackThresholdBytes
)

const (
	// maxVLMCropPixels and maxVLMCropEdge bound the raster of PDF page crops
	// rendered for the vision model (see vision_enhancement_cgo.go). They are a
	// pixel budget for the VLM crop path and are intentionally separate from
	// the file/inline image parser, which now uses the opt-in raster-byte limit
	// (RAGFLOW_IMAGE_RASTER_MAX_BYTES, default 0 = unlimited). These keep their
	// historical values because a 0-byte ceiling would map to a 0-pixel crop
	// budget and reject every VLM crop.
	maxVLMCropPixels = 40_000_000
	maxVLMCropEdge   = 12_000

	defaultVisionMaxImagePixels = media.DefaultVisionMaxImagePixels
	defaultVisionMaxImageEdge   = media.DefaultVisionMaxImageEdge
)

type visionImageStats = media.VisionImageStats

func effectiveVisionImageLimits(contextLength int) (int64, int) {
	return media.EffectiveVisionImageLimits(contextLength)
}

func fitVisionImageDimensions(w, h int, maxPixels int64, maxEdge int) (int, int, bool) {
	return media.FitVisionImageDimensions(w, h, maxPixels, maxEdge)
}

func resizeVisionRaster(img image.Image, maxPixels int64, maxEdge int) (image.Image, visionImageStats) {
	return media.ResizeVisionRaster(img, maxPixels, maxEdge)
}

func materializeInlineVisionImage(raw string) (*visionImage, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	materialized := &visionImage{VLMData: raw}
	if strings.HasPrefix(raw, "http://") || strings.HasPrefix(raw, "https://") {
		materialized.VLMDataValidated = isUsableVisionImage(raw)
		return materialized, nil
	}

	isDataURI := strings.HasPrefix(strings.ToLower(raw), "data:image/")
	payload := raw
	if isDataURI {
		comma := strings.IndexByte(raw, ',')
		if comma <= 0 || !strings.HasSuffix(strings.ToLower(raw[:comma]), ";base64") {
			return materialized, nil
		}
		payload = raw[comma+1:]
	} else if strings.HasPrefix(strings.ToLower(raw), "data:") {
		return materialized, nil
	}
	format, err := inspectVisionImagePayload(payload)
	if err != nil {
		materialized.VLMDataValidated = false
		return materialized, nil
	}
	materialized.VLMDataValidated = true
	if strings.ContainsAny(payload, "\r\n \t") {
		if data, decodeErr := decodeVisionPayload(payload); decodeErr == nil {
			payload = base64.StdEncoding.EncodeToString(data)
		}
	}
	if isDataURI {
		if payload != raw[strings.IndexByte(raw, ',')+1:] {
			materialized.VLMData = raw[:strings.IndexByte(raw, ',')+1] + payload
		}
		return materialized, nil
	}
	if mimeType := imageMIMEForFormat(format); mimeType != "" {
		materialized.VLMData = "data:" + mimeType + ";base64," + payload
	}
	return materialized, nil
}

func inspectVisionImagePayload(payload string) (string, error) {
	if payload == "" || len(payload) > maxVLMEncodedBytes {
		return "", fmt.Errorf("vision image: encoded payload exceeds limit")
	}
	for _, encoding := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding} {
		decoder := base64.NewDecoder(encoding, &visionPayloadReader{source: payload})
		config, format, err := image.DecodeConfig(io.LimitReader(decoder, int64(maxVisionImageBytes)+1))
		if err != nil {
			continue
		}
		if config.Width <= 0 || config.Height <= 0 {
			return "", fmt.Errorf("vision image: image has invalid dimensions %dx%d", config.Width, config.Height)
		}
		if err := parserlib.CheckImageRasterLimit(config.Width, config.Height); err != nil {
			return "", fmt.Errorf("vision image: %w", err)
		}
		return format, nil
	}
	return "", fmt.Errorf("vision image: invalid image payload")
}

func decodeVisionPayload(raw string) ([]byte, error) {
	encoded := strings.TrimSpace(raw)
	if strings.HasPrefix(strings.ToLower(encoded), "data:") {
		comma := strings.IndexByte(encoded, ',')
		if comma < 0 || !strings.Contains(strings.ToLower(encoded[:comma]), ";base64") {
			return nil, fmt.Errorf("vision image: unsupported data URI")
		}
		encoded = encoded[comma+1:]
	}
	maxEncodedBytes := (maxVisionImageBytes+2)/3*4 + 256
	if len(encoded) == 0 || len(encoded) > maxEncodedBytes {
		return nil, fmt.Errorf("vision image: encoded payload exceeds limit")
	}
	for _, encoding := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding} {
		decoder := base64.NewDecoder(encoding, &visionPayloadReader{source: encoded})
		data, err := io.ReadAll(io.LimitReader(decoder, int64(maxVisionImageBytes)+1))
		if err != nil {
			continue
		}
		if len(data) > maxVisionImageBytes {
			return nil, fmt.Errorf("vision image: payload exceeds %d bytes", maxVisionImageBytes)
		}
		if len(data) == 0 {
			return nil, fmt.Errorf("vision image: empty base64 payload")
		}
		return data, nil
	}
	return nil, fmt.Errorf("vision image: decode base64 failed")
}

type visionPayloadReader struct {
	source string
	offset int
}

func (r *visionPayloadReader) Read(dst []byte) (int, error) {
	written := 0
	for written < len(dst) && r.offset < len(r.source) {
		b := r.source[r.offset]
		r.offset++
		if b == '\r' || b == '\n' || b == ' ' || b == '\t' {
			continue
		}
		dst[written] = b
		written++
	}
	if written > 0 {
		return written, nil
	}
	if r.offset == len(r.source) {
		return 0, io.EOF
	}
	return 0, nil
}

func imageWithinVisionLimits(img image.Image) bool {
	if img == nil {
		return false
	}
	bounds := img.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	if width <= 0 || height <= 0 {
		return false
	}
	// Edge is unbounded (mirrors ); only the opt-in raster-byte ceiling applies
	return parserlib.CheckImageRasterLimit(width, height) == nil
}

func imageMIMEForFormat(format string) string {
	switch strings.ToLower(format) {
	case "jpeg":
		return "image/jpeg"
	case "png":
		return "image/png"
	case "gif":
		return "image/gif"
	case "bmp":
		return "image/bmp"
	case "tiff":
		return "image/tiff"
	case "webp":
		return "image/webp"
	default:
		return ""
	}
}

func encodeVisionRaster(img image.Image) (string, error) {
	dataURI, _, err := encodeVisionRasterWithStats(img)
	return dataURI, err
}

func encodeVisionRasterWithStats(img image.Image) (string, visionImageStats, error) {
	if img == nil {
		return "", visionImageStats{}, nil
	}
	if !imageWithinVisionLimits(img) {
		return "", visionImageStats{}, fmt.Errorf("vision image: raster dimensions exceed limits")
	}
	return media.EncodeVisionRaster(img, maxVisionImageBytes, visionPNGFallbackThresholdBytes)
}

// prepareVisionRasterForVLM downsamples img to fit effectiveVisionImageLimits
// and encodes it as PNG (or quality-88 JPEG when lossless PNG exceeds 4 MiB).
func prepareVisionRasterForVLM(img image.Image, contextLength int) (string, visionImageStats, error) {
	if img == nil {
		return "", visionImageStats{}, nil
	}
	maxPixels, maxEdge := effectiveVisionImageLimits(contextLength)
	resizedImg, resizeStats := resizeVisionRaster(img, maxPixels, maxEdge)
	dataURI, encStats, err := encodeVisionRasterWithStats(resizedImg)
	resizeStats.SentBytes = encStats.SentBytes
	resizeStats.EncodedBytes = encStats.EncodedBytes
	resizeStats.MIME = encStats.MIME
	if err != nil {
		return "", resizeStats, err
	}
	return dataURI, resizeStats, nil
}

// prepareVisionPayloadForVLM ensures an inline or standalone image data URI
// fits within the VLM pixel/edge budget before dispatch. Payloads already
// within limits are returned unchanged without re-encoding (except lossless
// PNGs above the 4 MiB fallback threshold). Remote URLs and non-image test
// fixtures pass through unchanged.
func prepareVisionPayloadForVLM(raw string, contextLength int) (string, visionImageStats, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", visionImageStats{}, nil
	}
	if strings.HasPrefix(trimmed, "http://") || strings.HasPrefix(trimmed, "https://") {
		return trimmed, visionImageStats{EncodedBytes: len(trimmed)}, nil
	}
	rawBytes, err := decodeVisionPayload(trimmed)
	if err != nil {
		return trimmed, visionImageStats{EncodedBytes: len(trimmed)}, nil
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(rawBytes))
	if err != nil || cfg.Width <= 0 || cfg.Height <= 0 {
		return trimmed, visionImageStats{SentBytes: len(rawBytes), EncodedBytes: len(trimmed)}, nil
	}
	maxPixels, maxEdge := effectiveVisionImageLimits(contextLength)
	_, _, needsResize := fitVisionImageDimensions(cfg.Width, cfg.Height, maxPixels, maxEdge)
	needsJPEGReencode := strings.EqualFold(format, "png") && visionPNGFallbackThresholdBytes > 0 && len(rawBytes) > visionPNGFallbackThresholdBytes
	if !needsResize && !needsJPEGReencode {
		return trimmed, visionImageStats{
			OrigWidth:    cfg.Width,
			OrigHeight:   cfg.Height,
			SentWidth:    cfg.Width,
			SentHeight:   cfg.Height,
			SentBytes:    len(rawBytes),
			EncodedBytes: len(trimmed),
			Resized:      false,
			MIME:         imageMIMEForFormat(format),
		}, nil
	}
	img, _, err := image.Decode(bytes.NewReader(rawBytes))
	if err != nil {
		return "", visionImageStats{
			OrigWidth:    cfg.Width,
			OrigHeight:   cfg.Height,
			SentBytes:    len(rawBytes),
			EncodedBytes: len(trimmed),
		}, fmt.Errorf("vision image: decode for resize: %w", err)
	}
	return prepareVisionRasterForVLM(img, contextLength)
}

// prepareVisionImageForVLM prepares either a cropped raster or an inline image
// payload on resource before VLM dispatch.
func prepareVisionImageForVLM(resource *visionImage, contextLength int) error {
	if resource == nil {
		return nil
	}
	if resource.VLMData == "" && resource.Raster != nil {
		dataURI, stats, err := prepareVisionRasterForVLM(resource.Raster, contextLength)
		resource.Raster = nil
		resource.Stats = stats
		if err != nil {
			resource.VLMData = ""
			resource.VLMDataValidated = false
			return err
		}
		resource.VLMData = dataURI
		resource.VLMDataValidated = dataURI != ""
		return nil
	}
	if resource.VLMData != "" {
		dataURI, stats, err := prepareVisionPayloadForVLM(resource.VLMData, contextLength)
		resource.Stats = stats
		if err != nil {
			resource.VLMData = ""
			resource.VLMDataValidated = false
			return err
		}
		if dataURI == "" {
			resource.VLMData = ""
			resource.VLMDataValidated = false
			return nil
		}
		if dataURI != resource.VLMData {
			resource.VLMData = dataURI
		}
		// Only mark validated when the payload actually decoded/re-encoded as a
		// valid image; trimming whitespace around invalid base64 must not pass.
		if stats.SentWidth > 0 && stats.SentHeight > 0 && stats.MIME != "" {
			resource.VLMDataValidated = true
		}
	}
	return nil
}

const visionPageImageCacheCapacity = 4

type visionPageCacheEntry struct {
	page int
	img  image.Image
}

// visionPageImageCache is a small bounded LRU cache of rendered PDF page
// images scoped to a single visionPDFCropper lifetime. Multiple figures or
// tables on the same page hit the cache instead of re-rendering the page,
// while the fixed slot cap keeps peak raster memory strictly bounded.
type visionPageImageCache struct {
	mu       sync.Mutex
	capacity int
	entries  []visionPageCacheEntry // ordered LRU (index 0) -> MRU (len-1)
}

func newVisionPageImageCache(capacity int) *visionPageImageCache {
	if capacity <= 0 {
		capacity = visionPageImageCacheCapacity
	}
	return &visionPageImageCache{
		capacity: capacity,
		entries:  make([]visionPageCacheEntry, 0, capacity),
	}
}

func (c *visionPageImageCache) Get(page int) (image.Image, bool) {
	if c == nil {
		return nil, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := range c.entries {
		if c.entries[i].page == page {
			entry := c.entries[i]
			copy(c.entries[i:], c.entries[i+1:])
			c.entries[len(c.entries)-1] = entry
			return entry.img, true
		}
	}
	return nil, false
}

func (c *visionPageImageCache) Put(page int, img image.Image) {
	if c == nil || img == nil || c.capacity <= 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := range c.entries {
		if c.entries[i].page == page {
			copy(c.entries[i:], c.entries[i+1:])
			c.entries[len(c.entries)-1] = visionPageCacheEntry{page: page, img: img}
			return
		}
	}
	if len(c.entries) >= c.capacity {
		copy(c.entries, c.entries[1:])
		c.entries[len(c.entries)-1] = visionPageCacheEntry{page: page, img: img}
		return
	}
	c.entries = append(c.entries, visionPageCacheEntry{page: page, img: img})
}

func (c *visionPageImageCache) Clear() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	clear(c.entries)
	c.entries = c.entries[:0]
}

func (c *visionPageImageCache) Len() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries)
}
