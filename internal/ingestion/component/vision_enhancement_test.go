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
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/png"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/glebarez/sqlite"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
	"gorm.io/gorm"

	"ragflow/internal/common"
	"ragflow/internal/dao"
	deepdocpdf "ragflow/internal/deepdoc/parser/pdf"
	deepdoctype "ragflow/internal/deepdoc/parser/type"
	"ragflow/internal/entity"
	modelModule "ragflow/internal/entity/models"
	"ragflow/internal/ingestion/component/progress"
	"ragflow/internal/ingestion/component/schema"
	"ragflow/internal/parser/media"
	"ragflow/internal/parser/parser"
	"ragflow/internal/utility"
)

type visionEnhanceFakeDriver struct {
	modelModule.ModelDriver
}

type failingVisionImageCropper struct{ err error }

func (failingVisionImageCropper) Prepare(context.Context, map[string]any) error { return nil }

func (c failingVisionImageCropper) Crop(context.Context, map[string]any) (*visionImage, error) {
	return nil, c.err
}

func (failingVisionImageCropper) Close() error { return nil }

type admissionCheckingVisionCropper struct {
	prepared bool
	payload  string
}

func (c *admissionCheckingVisionCropper) Prepare(ctx context.Context, _ map[string]any) error {
	acquireCtx, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancel()
	release, err := parser.AcquireImageMedia(acquireCtx)
	if err != nil {
		return fmt.Errorf("source preparation ran while image materialization was admitted: %w", err)
	}
	release()
	c.prepared = true
	return nil
}

func (c *admissionCheckingVisionCropper) Crop(context.Context, map[string]any) (*visionImage, error) {
	return &visionImage{VLMData: c.payload, VLMDataValidated: true}, nil
}

func (*admissionCheckingVisionCropper) Close() error { return nil }

type visionEnhanceCaptureInvoker struct {
	mu       sync.Mutex
	images   []string
	captured []modelModule.Message
}

func (c *visionEnhanceCaptureInvoker) invoke(
	ctx context.Context,
	driver modelModule.ModelDriver,
	modelName string,
	messages []modelModule.Message,
	apiConfig *modelModule.APIConfig,
) (*modelModule.ChatResponse, error) {
	c.mu.Lock()
	c.captured = append(c.captured, messages...)
	if parts, ok := messages[0].Content.([]interface{}); ok && len(parts) >= 2 {
		if img, ok := parts[1].(map[string]any); ok {
			if url, ok := img["image_url"].(map[string]any); ok {
				if u, ok := url["url"].(string); ok {
					c.images = append(c.images, u)
				}
			}
		}
	}
	c.mu.Unlock()
	ans := "```markdown\na diagram of a pipeline\n```"
	return &modelModule.ChatResponse{Answer: &ans}, nil
}

// swapVisionGlobals replaces injectable vars and restores them on t.Cleanup.
func swapVisionGlobals(
	t *testing.T,
	resolver func(context.Context, *gorm.DB, string, entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error),
	invoker func(context.Context, modelModule.ModelDriver, string, []modelModule.Message, *modelModule.APIConfig) (*modelModule.ChatResponse, error),
	prompt func(string) (string, error),
) {
	t.Helper()
	origResolver := resolveTenantModelByType
	origInvoker := visionChatInvoker
	origPrompt := figureVisionPromptBuilder
	t.Cleanup(func() {
		resolveTenantModelByType = origResolver
		visionChatInvoker = origInvoker
		figureVisionPromptBuilder = origPrompt
	})
	if resolver != nil {
		resolveTenantModelByType = resolver
	}
	if invoker != nil {
		visionChatInvoker = invoker
	}
	if prompt != nil {
		figureVisionPromptBuilder = prompt
	}
}

func fakeResolver(_ context.Context, _ *gorm.DB, _ string, _ entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
	return &visionEnhanceFakeDriver{}, "vision-model", "", &modelModule.APIConfig{}, 0, nil
}

func fakePrompt(language string) (string, error) {
	return "describe the figure in " + language, nil
}

func visionTestPNGBase64(t *testing.T) string {
	t.Helper()
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, image.NewRGBA(image.Rect(0, 0, 20, 20))); err != nil {
		t.Fatalf("encode image: %v", err)
	}
	return base64.StdEncoding.EncodeToString(encoded.Bytes())
}

func TestParserComponent_VisionEnhancementSwitchGatesEmbeddedImage(t *testing.T) {
	previousAnalyzer := deepdoctype.NativeDocAnalyzerFactory
	t.Cleanup(func() { deepdoctype.NativeDocAnalyzerFactory = previousAnalyzer })
	deepdoctype.SetNativeDocAnalyzerFactory(func() (deepdoctype.DocAnalyzer, bool) {
		return &deepdocpdf.MockDocAnalyzer{Healthy: true}, true
	})

	resolverCalls := 0
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, func(ctx context.Context, db *gorm.DB, tenantID string, modelType entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
		resolverCalls++
		return fakeResolver(ctx, db, tenantID, modelType)
	}, invoker.invoke, fakePrompt)
	inputs := func() map[string]any {
		return map[string]any{
			"binary":    []byte(`<p><img src="data:image/png;base64,` + visionTestPNGBase64(t) + `" alt="figure"></p>`),
			"file_type": "html",
			"name":      "figure.html",
			"tenant_id": "tenant-1",
		}
	}
	ctx := media.WithCache(t.Context(), &materializeCache{data: picturePNG(t)})

	defaultComponent, err := NewParserComponent(nil)
	if err != nil {
		t.Fatalf("NewParserComponent(nil): %v", err)
	}
	withoutVision, err := defaultComponent.Invoke(ctx, nil, inputs())
	if err != nil {
		t.Fatalf("default Invoke: %v", err)
	}
	if resolverCalls != 0 || len(invoker.images) != 0 {
		t.Fatalf("default-off enhancement used model: %d resolves, %d VLM calls", resolverCalls, len(invoker.images))
	}
	jsonDocs, ok := withoutVision["json"].([]parser.DocItem)
	withoutItems := parser.ItemsToMaps(jsonDocs)
	if !ok || len(withoutItems) == 0 {
		t.Fatalf("default JSON = %T/%v", withoutVision["json"], withoutVision["json"])
	}

	enabledComponent, err := NewParserComponent(map[string]any{"enable_vision_enhancement": true})
	if err != nil {
		t.Fatalf("NewParserComponent(enabled): %v", err)
	}
	withVision, err := enabledComponent.Invoke(ctx, nil, inputs())
	if err != nil {
		t.Fatalf("enabled Invoke: %v", err)
	}
	if resolverCalls != 1 || len(invoker.images) != 1 {
		t.Fatalf("enabled enhancement used model %d/%d times, want 1/1", resolverCalls, len(invoker.images))
	}
	jsonDocs, ok = withVision["json"].([]parser.DocItem)
	withItems := parser.ItemsToMaps(jsonDocs)
	if !ok || len(withItems) == 0 {
		t.Fatalf("enabled JSON = %T/%v", withVision["json"], withVision["json"])
	}
	withoutText, _ := withoutItems[0]["text"].(string)
	withText, _ := withItems[0]["text"].(string)
	if strings.Contains(withoutText, "a diagram of a pipeline") || !strings.Contains(withText, "a diagram of a pipeline") {
		t.Fatalf("image texts without/with enhancement = %q / %q", withoutText, withText)
	}
}

func TestVisionEnhancement_MaterializesMediaRef(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)

	uri := "data:image/png;base64," + visionTestPNGBase64(t)
	html := `<p><img alt="figure" src="` + uri + `"></p>`
	imageBytes, err := base64.StdEncoding.DecodeString(visionTestPNGBase64(t))
	if err != nil {
		t.Fatal(err)
	}
	cache := &materializeCache{data: imageBytes}
	ctx := media.WithCache(t.Context(), cache)
	p := parser.NewHTMLParser()
	parsed := p.ParseWithResult(ctx, "ref.html", []byte(html))
	if parsed.Err != nil {
		t.Fatal(parsed.Err)
	}
	if _, ok := parsed.JSON[0].ToMap()["image"]; ok {
		t.Fatal("parser retained image bytes")
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		ctx, dao.DB, utility.FileTypeHTML, parsed,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !handled {
		t.Fatal("handled = false, want true")
	}
	if len(invoker.images) != 1 {
		t.Fatalf("VLM calls = %d, want 1", len(invoker.images))
	}
	text, _ := res.JSON[0].ToMap()["text"].(string)
	if !strings.Contains(text, "a diagram of a pipeline") {
		t.Fatalf("enhanced text = %q, missing the VLM description", text)
	}
}

func TestVisionEnhancement_MediaCacheMissFailsTask(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)

	cache := &materializeCache{err: media.ErrMediaNotFound}
	ctx := media.WithCache(t.Context(), cache)
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{{
			"text":         "figure",
			"doc_type_kwd": "image",
			"media_ref":    cacheMediaRef(),
		}}),
	}
	_, _, err := maybeDispatchVisionEnhancement(
		ctx, dao.DB, utility.FileTypeHTML, dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if !errors.Is(err, media.ErrMediaNotFound) {
		t.Fatalf("maybeDispatchVisionEnhancement error = %v, want cache miss", err)
	}
	if len(invoker.images) != 0 {
		t.Fatalf("VLM calls = %d, want none after cache miss", len(invoker.images))
	}
}

func TestVisionEnhancement_AppendsVLMToExistingText(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{{
			"text":         "Existing caption",
			"image":        visionTestPNGBase64(t),
			"doc_type_kwd": "image",
		}}),
	}
	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(), dao.DB, utility.FileTypeXLSX, dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !handled {
		t.Fatal("handled = false, want true")
	}
	want := "Existing caption\na diagram of a pipeline"
	if got := res.JSON[0].ToMap()["text"]; got != want {
		t.Errorf("enhanced text = %q, want %q", got, want)
	}
	if len(invoker.images) != 1 {
		t.Errorf("VLM calls = %d, want 1", len(invoker.images))
	}
}

func TestVisionEnhancementPreparesPDFSourceBeforeImageAdmission(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)

	cropper := &admissionCheckingVisionCropper{payload: visionTestPNGBase64(t)}
	originalFactory := visionImageCropperFactory
	visionImageCropperFactory = func(context.Context, *gorm.DB, map[string]any) (visionImageCropper, error) {
		return cropper, nil
	}
	t.Cleanup(func() { visionImageCropperFactory = originalFactory })

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{{
			"image":        cropper.payload,
			"doc_type_kwd": "image",
		}}),
	}
	if _, _, err := maybeDispatchVisionEnhancement(
		t.Context(), dao.DB, utility.FileTypePDF, dispatched,
		map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
	); err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !cropper.prepared {
		t.Fatal("PDF source preparation was not called before image admission")
	}
}

func TestVisionEnhancement_ReportsVLMInvocationFailure(t *testing.T) {
	swapVisionGlobals(t, fakeResolver, func(context.Context, modelModule.ModelDriver, string, []modelModule.Message, *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
		return nil, errors.New("VLM unavailable")
	}, fakePrompt)

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{{
			"image":        visionTestPNGBase64(t),
			"doc_type_kwd": "image",
		}}),
	}
	result, _, err := maybeDispatchVisionEnhancement(t.Context(), dao.DB, utility.FileTypeDOCX, dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !strings.Contains(strings.Join(result.Warnings, "\n"), "VLM unavailable") {
		t.Fatalf("warnings = %v, want the VLM failure", result.Warnings)
	}
}

func TestVisionEnhancement_CropFailureFallsBackToInlineImage(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)

	originalFactory := visionImageCropperFactory
	visionImageCropperFactory = func(context.Context, *gorm.DB, map[string]any) (visionImageCropper, error) {
		return failingVisionImageCropper{err: errors.New("crop failed")}, nil
	}
	t.Cleanup(func() { visionImageCropperFactory = originalFactory })

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{{
			"image":        visionTestPNGBase64(t),
			"doc_type_kwd": "image",
		}}),
	}
	result, handled, err := maybeDispatchVisionEnhancement(
		t.Context(), dao.DB, utility.FileTypePDF, dispatched,
		map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !handled {
		t.Fatal("handled = false, want inline VLM fallback")
	}
	if len(invoker.images) != 1 {
		t.Fatalf("VLM calls = %d, want 1", len(invoker.images))
	}
	if !strings.HasPrefix(invoker.images[0], "data:image/png;base64,") {
		t.Errorf("VLM image URL = %q, want inline PNG data URI", invoker.images[0])
	}
	if got, want := result.JSON[0].ToMap()["text"], "a diagram of a pipeline"; got != want {
		t.Errorf("enhanced text = %q, want %q", got, want)
	}
}

func TestVisionEnhancement_EnhancesPDFTablesRegardlessOfOCRProvider(t *testing.T) {
	for _, parseMethod := range []string{"deepdoc", "mineru"} {
		t.Run(parseMethod, func(t *testing.T) {
			invoker := &visionEnhanceCaptureInvoker{}
			swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)

			dispatched := parser.ParseResult{
				JSON: parser.MapsToItems([]map[string]any{{
					"text":         "Existing table",
					"image":        visionTestPNGBase64(t),
					"doc_type_kwd": "table",
				}}),
			}
			res, handled, err := maybeDispatchVisionEnhancement(
				t.Context(), dao.DB, utility.FileTypePDF, dispatched,
				map[string]any{"tenant_id": "t1"},
				visionSettings{}, progress.Window{})
			if err != nil {
				t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
			}
			if !handled {
				t.Fatal("handled = false, want VLM enhancement")
			}
			if got, want := res.JSON[0].ToMap()["text"], "Existing table\na diagram of a pipeline"; got != want {
				t.Errorf("enhanced text = %q, want %q", got, want)
			}
		})
	}
}

func TestVisionEnhancement_EnhancesTableAndCellImages(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
	imagePayload := visionTestPNGBase64(t)
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "<table><tr><td>figure</td></tr></table>", "image": imagePayload, "doc_type_kwd": "table"},
			{
				"text":            "cell alt",
				"image":           imagePayload,
				"doc_type_kwd":    "image",
				"parent_table_id": "html-table-1",
				"row_index":       1,
				"column_index":    1,
				"media_order":     1,
			},
		}),
	}

	result, handled, err := maybeDispatchVisionEnhancement(
		t.Context(), dao.DB, utility.FileTypePDF, dispatched,
		map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !handled {
		t.Fatal("handled = false, want table and cell image VLM processing")
	}
	if got, want := result.JSON[0].ToMap()["text"], "<table><tr><td>figure</td></tr></table>\na diagram of a pipeline"; got != want {
		t.Errorf("table text = %q, want %q", got, want)
	}
	cellWant := "cell alt\na diagram of a pipeline"
	if got := result.JSON[1].ToMap()["text"]; got != cellWant {
		t.Errorf("cell image text = %q, want %q", got, cellWant)
	}
	if len(invoker.images) != 2 {
		t.Errorf("VLM calls = %d, want table plus cell image", len(invoker.images))
	}
}

func TestVisionEnhancement_EnhancesExternalPDFImage(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{{"text": "existing", "image": visionTestPNGBase64(t), "doc_type_kwd": "image"}}),
	}

	result, handled, err := maybeDispatchVisionEnhancement(
		t.Context(), dao.DB, utility.FileTypePDF, dispatched,
		map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !handled {
		t.Fatal("handled = false, want VLM enhancement")
	}
	if got, want := result.JSON[0].ToMap()["text"], "existing\na diagram of a pipeline"; got != want {
		t.Errorf("image text = %q, want %q", got, want)
	}
	if len(invoker.images) != 1 {
		t.Errorf("VLM calls = %d, want 1", len(invoker.images))
	}
}

func TestVisionEnhancement_EnhancesJSONImagesAndTables(t *testing.T) {
	testCases := []struct {
		name     string
		fileType utility.FileType
	}{
		{"DOCX", utility.FileTypeDOCX},
		{"PDF", utility.FileTypePDF},
		{"Markdown", utility.FileTypeMarkdown},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var capturedLanguage string
			// Per-subtest invoker and prompt — avoids implicit coupling between subtests.
			invoker := &visionEnhanceCaptureInvoker{}
			swapVisionGlobals(t, fakeResolver, invoker.invoke, func(language string) (string, error) {
				capturedLanguage = language
				return "describe the figure in " + language, nil
			})

			dispatched := parser.ParseResult{
				JSON: parser.MapsToItems([]map[string]any{
					{"text": "Intro paragraph", "image": nil, "doc_type_kwd": "text"},
					{"text": "", "image": "aGVsbG8taW1hZ2U=", "doc_type_kwd": "image"},
					{"text": "existing table", "image": "dGFibGUtaW1hZ2U=", "doc_type_kwd": "table"},
					{"text": "<table></table>", "image": nil, "doc_type_kwd": "table"},
				}),
			}

			res, handled, err := maybeDispatchVisionEnhancement(
				t.Context(),
				dao.DB,
				tc.fileType,
				dispatched,
				map[string]any{"tenant_id": "t1", "lang": "Japanese"},
				visionSettings{}, progress.Window{})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !handled {
				t.Fatal("handled = false, want true")
			}
			if len(res.JSON) != 4 {
				t.Fatalf("JSON len = %d, want 4", len(res.JSON))
			}
			if got := res.JSON[0].ToMap()["text"].(string); got != "Intro paragraph" {
				t.Errorf("text item text = %q, want unchanged", got)
			}
			// image item: VLM description cleaned of ```markdown and appended
			if got, _ := res.JSON[1].ToMap()["text"].(string); got != "a diagram of a pipeline" {
				t.Errorf("image item text = %q, want 'a diagram of a pipeline'", got)
			}
			// table item with image: VLM description appended with single \n
			if got, _ := res.JSON[2].ToMap()["text"].(string); got != "existing table\na diagram of a pipeline" {
				t.Errorf("table item text = %q, want 'existing table\\na diagram of a pipeline'", got)
			}
			if got, _ := res.JSON[3].ToMap()["text"].(string); got != "<table></table>" {
				t.Errorf("table item without image text = %q, want unchanged", got)
			}
			if capturedLanguage != "Japanese" {
				t.Errorf("figure prompt language = %q, want Japanese", capturedLanguage)
			}
		})
	}
}

// TestVisionEnhancement_LanguagePriority pins the prompt-language chain:
// explicit enhancement language > run-level dataset language (inputs) > English.
// The family setup's lang is an OCR engine input, not a caption language.
func TestVisionEnhancement_LanguagePriority(t *testing.T) {
	tests := []struct {
		name   string
		inputs map[string]any
		setups map[string]schema.ParserSetup
		vision visionSettings
		want   string
	}{
		{
			name:   "explicit enhancement language wins over the dataset language",
			inputs: map[string]any{"tenant_id": "t1", "lang": "Japanese"},
			setups: map[string]schema.ParserSetup{"pdf": {"lang": "Chinese"}},
			vision: visionSettings{language: "French"},
			want:   "French",
		},
		{
			name:   "dataset language wins over setup lang",
			inputs: map[string]any{"tenant_id": "t1", "lang": "Japanese"},
			setups: map[string]schema.ParserSetup{"pdf": {"lang": "Chinese"}},
			want:   "Japanese",
		},
		{
			name:   "family lang no longer drives captions; without a dataset language it is English",
			inputs: map[string]any{"tenant_id": "t1"},
			setups: map[string]schema.ParserSetup{"pdf": {"lang": "Chinese"}},
			want:   "English",
		},
		{
			name:   "english when neither is set",
			inputs: map[string]any{"tenant_id": "t1"},
			setups: nil,
			want:   "English",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var capturedLanguage string
			swapVisionGlobals(t, fakeResolver, (&visionEnhanceCaptureInvoker{}).invoke,
				func(language string) (string, error) {
					capturedLanguage = language
					return "describe the figure in " + language, nil
				})

			dispatched := parser.ParseResult{
				JSON: parser.MapsToItems([]map[string]any{
					{"text": "", "image": "aGVsbG8taW1hZ2U=", "doc_type_kwd": "image"},
				}),
			}

			_, handled, err := maybeDispatchVisionEnhancement(
				t.Context(), dao.DB, utility.FileTypePDF, dispatched, tc.inputs,
				tc.vision, progress.Window{})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !handled {
				t.Fatal("handled = false, want true")
			}
			if capturedLanguage != tc.want {
				t.Errorf("figure prompt language = %q, want %q", capturedLanguage, tc.want)
			}
		})
	}
}

func TestVisionEnhancement_SendsCustomPromptWithLanguage(t *testing.T) {
	capture := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, capture.invoke, nil)
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": visionTestPNGBase64(t), "doc_type_kwd": "image"},
		}),
	}
	vision := visionSettings{systemPrompt: "Extract the key metrics.", language: "French"}
	inputs := map[string]any{"tenant_id": "t1", "lang": "Japanese"}
	_, handled, err := maybeDispatchVisionEnhancement(
		t.Context(), dao.DB, utility.FileTypePDF, dispatched, inputs, vision, progress.Window{},
	)
	if err != nil || !handled {
		t.Fatalf("maybeDispatchVisionEnhancement: handled=%t, err=%v", handled, err)
	}
	got, ok := firstUserText(capture.captured)
	if !ok || !strings.Contains(got, "Extract the key metrics.") || !strings.Contains(got, "Respond in French.") {
		t.Fatalf("VLM user text = %q, want the custom prompt and explicit response language", got)
	}
}

func TestVisionEnhancement_UsesVisualPayloadRegardlessOfFileType(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "caption", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypeOTHER,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !handled {
		t.Fatal("handled = false, want true for a visual payload in FileTypeOTHER")
	}
	if got, want := res.JSON[0].ToMap()["text"], "caption\na diagram of a pipeline"; got != want {
		t.Errorf("text = %q, want %q", got, want)
	}
	if len(invoker.images) != 1 {
		t.Fatalf("VLM calls = %d, want 1", len(invoker.images))
	}
}

func TestVisionEnhancement_EmptyOrNoTenantSkipped(t *testing.T) {
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	// No tenant_id
	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypeDOCX,
		dispatched,
		map[string]any{},
		visionSettings{}, progress.Window{})
	if err != nil || handled {
		t.Errorf("handled=%v, err=%v, want false, nil for missing tenant_id", handled, err)
	}
	if res.JSON[0].ToMap()["text"] != "" {
		t.Errorf("text = %q, want untouched", res.JSON[0].ToMap()["text"])
	}
}

// TestVisionEnhancement_DispatchedErrSkipped ensures a failed parse result is
// returned unchanged — enhancement must not touch items when dispatched.Err != nil.
func TestVisionEnhancement_DispatchedErrSkipped(t *testing.T) {
	parseErr := errors.New("parse failed")
	dispatched := parser.ParseResult{
		Err: parseErr,
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if handled {
		t.Error("handled = true, want false when dispatched.Err is set")
	}
	if res.Err != parseErr {
		t.Errorf("res.Err = %v, want original parse error preserved", res.Err)
	}
}

// TestVisionEnhancement_ContextCancellation verifies that a cancelled context
// propagates through visionChatInvoker and the enhancement is skipped without panic.
func TestVisionEnhancement_ContextCancellation(t *testing.T) {
	swapVisionGlobals(t, fakeResolver,
		func(ctx context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			return nil, ctx.Err()
		},
		fakePrompt,
	)

	ctx, cancel := context.WithCancel(t.Context())
	cancel() // pre-cancel

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		ctx,
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if handled {
		t.Error("handled = true with cancelled context, want false")
	}
	// text field should be untouched since invoker returned no answer.
	if got, _ := res.JSON[0].ToMap()["text"].(string); got != "" {
		t.Errorf("text = %q, want empty (no successful VLM response)", got)
	}
}

// TestVisionEnhancement_NonStringImageFieldFiltered verifies that items with a
// non-string image field (e.g., int) are silently skipped during target collection.
func TestVisionEnhancement_NonStringImageFieldFiltered(t *testing.T) {
	invokerCalled := false
	swapVisionGlobals(t, fakeResolver,
		func(_ context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			invokerCalled = true
			ans := "description"
			return &modelModule.ChatResponse{Answer: &ans}, nil
		},
		fakePrompt,
	)

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			// non-string image field — filtered by target collector
			{"text": "para", "image": 12345, "doc_type_kwd": "image"},
			// nil image — also filtered
			{"text": "para2", "image": nil, "doc_type_kwd": "image"},
		}),
	}

	_, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if handled {
		t.Error("handled = true, want false — no valid image targets")
	}
	if invokerCalled {
		t.Error("invoker was called despite no valid image targets")
	}
}

// TestVisionEnhancement_MoreThanConcurrencyItems verifies that N > visionEnhancementConcurrency
// items are all processed without deadlock.
func TestVisionEnhancement_MoreThanConcurrencyItems(t *testing.T) {
	n := visionEnhancementConcurrency + 5
	swapVisionGlobals(t, fakeResolver,
		func(_ context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			ans := "desc"
			return &modelModule.ChatResponse{Answer: &ans}, nil
		},
		fakePrompt,
	)

	items := make([]map[string]any, n)
	for i := range items {
		items[i] = map[string]any{
			"text":         fmt.Sprintf("item%d", i),
			"image":        "aGVsbG8=",
			"doc_type_kwd": "image",
		}
	}
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems(items),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !handled {
		t.Error("handled = false, want true")
	}
	// All n items should have received a description appended.
	for i, item := range parser.ItemsToMaps(res.JSON) {
		got, _ := item["text"].(string)
		if got == fmt.Sprintf("item%d", i) {
			t.Errorf("item[%d] text unchanged %q, expected description appended", i, got)
		}
	}
}

// TestVisionEnhancement_PlainTextResponseNotTruncated verifies that a plain-text
// (no fences) VLM response is returned verbatim — common.CleanMarkdownBlock
// must not truncate it.
func TestVisionEnhancement_PlainTextResponseNotTruncated(t *testing.T) {
	plain := "A pipeline diagram showing three stages."
	swapVisionGlobals(t, fakeResolver,
		func(_ context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			return &modelModule.ChatResponse{Answer: &plain}, nil
		},
		fakePrompt,
	)

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !handled {
		t.Error("handled = false, want true")
	}
	if got, _ := res.JSON[0].ToMap()["text"].(string); got != plain {
		t.Errorf("plain text response = %q, want %q (must not be truncated)", got, plain)
	}
}

// TestVisionEnhancement_PromptBuilderErrorSkipped verifies that a prompt build
// failure skips enhancement silently (best-effort, nilerr is intentional).
func TestVisionEnhancement_PromptBuilderErrorSkipped(t *testing.T) {
	swapVisionGlobals(t,
		fakeResolver,
		func(_ context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			t.Error("invoker should not be called when prompt builder fails")
			return nil, nil
		},
		func(_ string) (string, error) {
			return "", errors.New("prompt load failed")
		},
	)

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if handled {
		t.Error("handled = true, want false when prompt builder fails")
	}
	if got, _ := res.JSON[0].ToMap()["text"].(string); got != "" {
		t.Errorf("text = %q, want empty", got)
	}
}

// TestVisionEnhancement_ModelResolveFailureSkipped verifies that a resolver error
// (e.g., tenant has no IMAGE2TEXT model) skips enhancement silently.
func TestVisionEnhancement_ModelResolveFailureSkipped(t *testing.T) {
	swapVisionGlobals(t,
		func(_ context.Context, _ *gorm.DB, _ string, _ entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
			return nil, "", "", nil, 0, errors.New("no model")
		},
		func(_ context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			t.Error("invoker should not be called when model resolve fails")
			return nil, nil
		},
		fakePrompt,
	)

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if handled {
		t.Error("handled = true, want false when model resolve fails")
	}
	if got, _ := res.JSON[0].ToMap()["text"].(string); got != "" {
		t.Errorf("text = %q, want empty", got)
	}
}

// TestVisionEnhancement_CancellationStopsSchedulingWithManyItems verifies that
// cancellation stops scheduling when N > visionEnhancementConcurrency, without deadlock.
func TestVisionEnhancement_CancellationStopsSchedulingWithManyItems(t *testing.T) {
	n := visionEnhancementConcurrency + 5
	swapVisionGlobals(t, fakeResolver,
		func(ctx context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			// Simulate work that respects ctx.
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
			ans := "desc"
			return &modelModule.ChatResponse{Answer: &ans}, nil
		},
		fakePrompt,
	)

	items := make([]map[string]any, n)
	for i := range items {
		items[i] = map[string]any{
			"text":         fmt.Sprintf("item%d", i),
			"image":        "aGVsbG8=",
			"doc_type_kwd": "image",
		}
	}
	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems(items),
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel() // pre-cancel — dispatch loop should break immediately

	res, handled, err := maybeDispatchVisionEnhancement(
		ctx,
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if handled {
		t.Error("handled = true with cancelled context, want false")
	}
	// No item should be modified when dispatch is cancelled before scheduling.
	for i, item := range parser.ItemsToMaps(res.JSON) {
		if got, _ := item["text"].(string); got != fmt.Sprintf("item%d", i) {
			t.Errorf("item[%d] text = %q, want untouched after cancellation", i, got)
		}
	}
}

func TestBuildVisionMessages_PreventsDoublePrefix(t *testing.T) {
	cases := []struct {
		name    string
		input   string
		wantURL string
	}{
		{
			name:    "raw base64 gets png prefix",
			input:   "aGVsbG8=",
			wantURL: "data:image/png;base64,aGVsbG8=",
		},
		{
			name:    "already png data uri is preserved without double prefix",
			input:   "data:image/png;base64,aGVsbG8=",
			wantURL: "data:image/png;base64,aGVsbG8=",
		},
		{
			name:    "jpeg data uri is preserved as jpeg",
			input:   "data:image/jpeg;base64,/9j/4AAQ",
			wantURL: "data:image/jpeg;base64,/9j/4AAQ",
		},
		{
			name:    "https url is preserved",
			input:   "https://example.com/figure.png",
			wantURL: "https://example.com/figure.png",
		},
		{
			name:    "whitespace trimmed",
			input:   "  data:image/png;base64,abc  ",
			wantURL: "data:image/png;base64,abc",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			msgs := buildVisionMessages("describe", tc.input)
			if len(msgs) != 1 {
				t.Fatalf("len(msgs) = %d, want 1", len(msgs))
			}
			parts, ok := msgs[0].Content.([]interface{})
			if !ok || len(parts) < 2 {
				t.Fatalf("Content parts = %+v, want >= 2", msgs[0].Content)
			}
			img, ok := parts[1].(map[string]any)
			if !ok {
				t.Fatalf("parts[1] = %+v, want map[string]any", parts[1])
			}
			imgURL, ok := img["image_url"].(map[string]any)
			if !ok {
				t.Fatalf("img[image_url] = %+v, want map[string]any", img["image_url"])
			}
			got, _ := imgURL["url"].(string)
			if got != tc.wantURL {
				t.Errorf("image_url.url = %q, want %q", got, tc.wantURL)
			}
		})
	}
}

func TestExtractVisionAnswer_CleansMarkdownBlock(t *testing.T) {
	ans := "```markdown\n| Header 1 | Header 2 |\n| --- | --- |\n| Cell 1 | Cell 2 |\n```"
	resp := &modelModule.ChatResponse{Answer: &ans}
	got := extractVisionAnswer(resp)
	want := "| Header 1 | Header 2 |\n| --- | --- |\n| Cell 1 | Cell 2 |"
	if got != want {
		t.Errorf("extractVisionAnswer = %q, want %q", got, want)
	}
}

// TestExtractVisionAnswer_EdgeCases drives the shared
// common.CleanMarkdownBlock through the vision-answer path; the cleanup
// function itself is pinned in common.TestCleanMarkdownBlock.
func TestExtractVisionAnswer_EdgeCases(t *testing.T) {
	cases := []struct {
		name  string
		input string
		want  string
	}{
		{
			name:  "standard markdown block",
			input: "```markdown\nHello world\n```",
			want:  "Hello world",
		},
		{
			name:  "windows CRLF endings",
			input: "```markdown\r\nHello world\r\n```",
			want:  "Hello world",
		},
		{
			name:  "nested code blocks preserved",
			input: "```markdown\nText with ```nested``` blocks\n```",
			want:  "Text with ```nested``` blocks",
		},
		{
			name:  "mixed whitespace tabs",
			input: "\t```markdown\t\n\tContent with tabs\n\t```\t",
			want:  "Content with tabs",
		},
		{
			name:  "empty string",
			input: "",
			want:  "",
		},
		{
			name:  "only markdown tags",
			input: "```markdown```",
			want:  "",
		},
		{
			name:  "unwrapped text unchanged",
			input: "Just plain text without markdown block",
			want:  "Just plain text without markdown block",
		},
		{
			name:  "unwrapped python block",
			input: "```python\nprint('hello')\n```",
			want:  "```python\nprint('hello')\n```",
		},
		{
			name:  "unwrapped JSON block",
			input: "```json\n{\"value\": 1}\n```",
			want:  "```json\n{\"value\": 1}\n```",
		},
		{
			name:  "unlabeled code block",
			input: "```\ncode without a language\n```",
			want:  "```\ncode without a language\n```",
		},
		{
			name:  "prose ending with code block",
			input: "Example:\n```python\nprint('hello')\n```",
			want:  "Example:\n```python\nprint('hello')\n```",
		},
		{
			name:  "multiple unwrapped code blocks",
			input: "```python\nfirst()\n```\n\n```python\nsecond()\n```",
			want:  "```python\nfirst()\n```\n\n```python\nsecond()\n```",
		},
		{
			name:  "unwrapped CRLF block",
			input: "  ```python\r\nprint('hello')\r\n```  ",
			want:  "```python\r\nprint('hello')\r\n```",
		},
		{
			name:  "closing fence without markdown opener",
			input: "Unopened block\n```",
			want:  "Unopened block\n```",
		},
		{
			name:  "markdown wrapper around code example",
			input: "```markdown\nExample:\n```python\nprint('hello')\n```\n```",
			want:  "Example:\n```python\nprint('hello')\n```",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resp := &modelModule.ChatResponse{Answer: &tc.input}
			if got := extractVisionAnswer(resp); got != tc.want {
				t.Errorf("extractVisionAnswer(%q) = %q, want %q", tc.input, got, tc.want)
			}
		})
	}
}

func TestVisionEnhancement_GlobalModelPreferredOverPDFParser(t *testing.T) {
	origTenantResolver := resolveTenantModelByType
	origModelResolver := resolveModelConfig
	origInvoker := visionChatInvoker
	origPrompt := figureVisionPromptBuilder
	t.Cleanup(func() {
		resolveTenantModelByType = origTenantResolver
		resolveModelConfig = origModelResolver
		visionChatInvoker = origInvoker
		figureVisionPromptBuilder = origPrompt
	})

	tenantResolverCalled := false
	resolveTenantModelByType = func(context.Context, *gorm.DB, string, entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
		tenantResolverCalled = true
		return &visionEnhanceFakeDriver{}, "tenant-model", "", &modelModule.APIConfig{}, 0, nil
	}

	var gotRef string
	var gotType entity.ModelType
	resolveModelConfig = func(_ context.Context, _ *gorm.DB, _ string, modelType entity.ModelType, ref string) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
		gotRef = ref
		gotType = modelType
		return &visionEnhanceFakeDriver{}, "custom-model", "", &modelModule.APIConfig{}, 0, nil
	}

	invoker := &visionEnhanceCaptureInvoker{}
	visionChatInvoker = invoker.invoke
	figureVisionPromptBuilder = fakePrompt

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "", "image": "aGVsbG8=", "doc_type_kwd": "image"},
		}),
	}

	_, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{modelID: "custom-vlm@provider"}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if !handled {
		t.Fatal("handled = false, want true")
	}
	if gotRef != "custom-vlm@provider" {
		t.Errorf("resolveModelConfig modelRef = %q, want %q", gotRef, "custom-vlm@provider")
	}
	if gotType != entity.ModelTypeImage2Text {
		t.Errorf("resolveModelConfig modelType = %q, want %q", gotType, entity.ModelTypeImage2Text)
	}
	if tenantResolverCalled {
		t.Error("tenant default resolver must not be called when the global model is set")
	}
}

func TestVisionEnhancement_InvalidImageDataSkipped(t *testing.T) {
	invokerCalled := false
	swapVisionGlobals(t,
		fakeResolver,
		func(_ context.Context, _ modelModule.ModelDriver, _ string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			invokerCalled = true
			return nil, nil
		},
		fakePrompt,
	)

	dispatched := parser.ParseResult{
		JSON: parser.MapsToItems([]map[string]any{
			{"text": "keep", "image": "!!!not-base64!!!", "doc_type_kwd": "image"},
		}),
	}

	res, handled, err := maybeDispatchVisionEnhancement(
		t.Context(),
		dao.DB,
		utility.FileTypePDF,
		dispatched,
		map[string]any{"tenant_id": "t1"},
		visionSettings{}, progress.Window{})
	if err != nil {
		t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
	}
	if handled {
		t.Error("handled = true, want false when invalid image data is skipped")
	}
	if invokerCalled {
		t.Error("invoker must not be called for invalid image data")
	}
	if got, _ := res.JSON[0].ToMap()["text"].(string); got != "keep" {
		t.Errorf("text = %q, want unchanged %q", got, "keep")
	}
}

type deadlineCaptureDriver struct {
	modelModule.ModelDriver
	hasDeadline bool
	remaining   time.Duration
	config      *modelModule.ChatConfig
}

func (d *deadlineCaptureDriver) ChatWithMessages(
	ctx context.Context,
	_ string,
	_ []modelModule.Message,
	_ *modelModule.APIConfig,
	config *modelModule.ChatConfig,
	_ *common.ModelUsage,
) (*modelModule.ChatResponse, error) {
	deadline, ok := ctx.Deadline()
	d.hasDeadline = ok
	d.config = config
	if ok {
		d.remaining = time.Until(deadline)
	}
	ans := "ok"
	return &modelModule.ChatResponse{Answer: &ans}, nil
}

// The budget has to travel from VISION_CHAT_TIMEOUT to the request deadline.
// Each case compares the captured deadline with the configured value, so an
// invoker that ignored the setting and kept 30s would fail for both overrides.
func TestDefaultVisionChatInvoker_AppliesConfiguredDeadline(t *testing.T) {
	cases := []struct {
		name string
		env  string
		want time.Duration
	}{
		{"default budget", "", defaultVisionChatTimeout},
		{"one second", "1", time.Second},
		{"two minutes", "120", 120 * time.Second},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(common.EnvVisionChatTimeout, tc.env)
			drv := &deadlineCaptureDriver{}
			if _, err := defaultVisionChatInvoker(context.Background(), drv, "m", nil, nil); err != nil {
				t.Fatalf("defaultVisionChatInvoker: %v", err)
			}
			if !drv.hasDeadline {
				t.Fatal("vision chat context must have a deadline")
			}
			if drv.remaining <= 0 || drv.remaining > tc.want+time.Second || drv.remaining < tc.want-2*time.Second {
				t.Fatalf("deadline remaining = %v, want ~%v", drv.remaining, tc.want)
			}
			if drv.config == nil || drv.config.Vision == nil || !*drv.config.Vision {
				t.Fatal("vision chat must enable vision")
			}
			if drv.config.Thinking == nil || *drv.config.Thinking {
				t.Fatal("vision chat must disable thinking by default")
			}
		})
	}
}

func TestVisionChatTimeoutOverride(t *testing.T) {
	cases := []struct {
		name string
		env  string
		want time.Duration
	}{
		{"unset uses the default", "", defaultVisionChatTimeout},
		{"seconds override", "120", 120 * time.Second},
		{"malformed falls back", "abc", defaultVisionChatTimeout},
		{"zero falls back", "0", defaultVisionChatTimeout},
		{"negative falls back", "-5", defaultVisionChatTimeout},
		{"past time.Duration range falls back", fmt.Sprint(int64(math.MaxInt64/int64(time.Second)) + 1), defaultVisionChatTimeout},
		{"past int64 range falls back", "9223372036854775808", defaultVisionChatTimeout},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv(common.EnvVisionChatTimeout, tt.env)
			if got := visionChatTimeout(); got != tt.want {
				t.Fatalf("visionChatTimeout() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestParserComponent_VisionMediaCacheMissFails(t *testing.T) {
	invoker := &visionEnhanceCaptureInvoker{}
	swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
	cache := &materializeCache{err: media.ErrMediaNotFound}
	ctx := media.WithCache(t.Context(), cache)
	component, err := NewParserComponent(map[string]any{"enable_vision_enhancement": true})
	if err != nil {
		t.Fatal(err)
	}
	_, err = component.Invoke(ctx, nil, map[string]any{
		"binary":    []byte(`<img alt="figure" src="data:image/png;base64,` + visionTestPNGBase64(t) + `">`),
		"file_type": "html", "name": "figure.html", "tenant_id": "tenant-1",
	})
	if !errors.Is(err, media.ErrMediaNotFound) {
		t.Fatalf("Invoke error = %v, want cache miss", err)
	}
}

func TestDOCXVisionUsesCellContextWithinWindow(t *testing.T) {
	for _, size := range []int{0, 1, 64} {
		invoker := &visionEnhanceCaptureInvoker{}
		swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
		c, err := NewParserComponent(map[string]any{"_docx_image_context_size": size})
		if err != nil {
			t.Fatal(err)
		}
		items := parser.MapsToItems([]map[string]any{{"doc_type_kwd": "image", "text": "", "image": visionTestPNGBase64(t), "docx_cell_context": "Sample B"}})
		_, _, err = maybeDispatchVisionEnhancement(t.Context(), dao.DB, utility.FileTypeDOCX, parser.ParseResult{JSON: items}, map[string]any{"tenant_id": "t1"}, c.(*ParserComponent).vision, progress.Window{})
		if err != nil || len(invoker.captured) != 1 {
			t.Fatalf("VLM calls=%d err=%v", len(invoker.captured), err)
		}
		prompt := invoker.captured[0].Content.([]interface{})[0].(map[string]any)["text"].(string)
		if strings.Contains(prompt, "Sample") != (size > 0) || strings.Contains(prompt, "Sample B") != (size == 64) {
			t.Errorf("size %d prompt %q", size, prompt)
		}
	}
}

func TestHasCompleteExtractedTable(t *testing.T) {
	completePtr := &entity.TableData{
		HeaderRows: 1,
		Grid: [][]entity.TableCell{
			{{Text: "Metric"}, {Text: "Value"}},
			{{Text: "Revenue"}, {Text: "12345"}},
		},
	}
	completeVal := *completePtr
	sparseLongText := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "Annual Total"}, {Text: ""}, {Text: ""}},
			{{Text: ""}, {Text: "987654"}, {Text: ""}},
		},
	}
	sparseLongHeaders := &entity.TableData{
		HeaderRows: 1,
		Grid: [][]entity.TableCell{
			{{Text: "Metric"}, {Text: "Q1 Value"}, {Text: ""}},
			{{Text: ""}, {Text: ""}, {Text: ""}},
			{{Text: ""}, {Text: ""}, {Text: ""}},
		},
	}
	shortComplete := &entity.TableData{
		HeaderRows: 1,
		Grid: [][]entity.TableCell{
			{{Text: "A"}, {Text: "B"}},
			{{Text: "1"}, {Text: "2"}},
		},
	}
	sparseTooShort := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "A"}, {Text: ""}, {Text: ""}},
			{{Text: ""}, {Text: "B"}, {Text: ""}},
		},
	}
	mergedComplete := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "Header", ColSpan: 2}, {Covered: true}},
			{{Text: "Val1"}, {Text: "Val2"}},
		},
	}
	singleCell := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "Only one non-empty cell in the table"}},
			{{Text: "   "}},
		},
	}
	allEmpty := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: ""}, {Text: " \t "}},
			{{Text: "\n"}, {Text: ""}},
		},
	}
	garbledPUA := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "\uE001\uE002\uE003\uE004"}, {Text: "\uE005\uE006\uE007\uE008"}},
			{{Text: "\uE009\uE00A"}, {Text: "\uE00B\uE00C"}},
		},
	}
	garbledCID := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "Column"}, {Text: "(cid:123)"}},
			{{Text: "Row"}, {Text: "(cid:456)"}},
		},
	}
	garbledUnmappedHash := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "###"}, {Text: "###"}},
			{{Text: "###"}, {Text: "###"}},
		},
	}

	cases := []struct {
		name string
		item map[string]any
		want bool
	}{
		{"nil map", nil, false},
		{"nil table", map[string]any{"doc_type_kwd": "table"}, false},
		{"empty grid", map[string]any{"doc_type_kwd": "table", "table": &entity.TableData{}}, false},
		{"all empty cells", map[string]any{"doc_type_kwd": "table", "table": allEmpty}, false},
		{"single non-empty cell", map[string]any{"doc_type_kwd": "table", "table": singleCell}, false},
		{"sparse too short", map[string]any{"doc_type_kwd": "table", "table": sparseTooShort}, false},
		{"sparse with >=10 runes", map[string]any{"doc_type_kwd": "table", "table": sparseLongText}, false},
		{"sparse 3x3 grid with long headers", map[string]any{"doc_type_kwd": "table", "table": sparseLongHeaders}, false},
		{"garbled PUA", map[string]any{"doc_type_kwd": "table", "table": garbledPUA}, false},
		{"garbled CID", map[string]any{"doc_type_kwd": "table", "table": garbledCID}, false},
		{"garbled pdf_oxide unmapped hashes", map[string]any{"doc_type_kwd": "table", "table": garbledUnmappedHash}, false},
		{"image doc_type_kwd rejected", map[string]any{"doc_type_kwd": "image", "table": completePtr}, false},
		{"complete pointer TableData", map[string]any{"doc_type_kwd": "table", "table": completePtr}, true},
		{"complete value TableData", map[string]any{"doc_type_kwd": "table", "table": completeVal}, true},
		{"complete short-text 2x2 grid", map[string]any{"doc_type_kwd": "table", "table": shortComplete}, true},
		{"merged cells with covered skipped", map[string]any{"doc_type_kwd": "table", "table": mergedComplete}, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := hasCompleteExtractedTable(tc.item); got != tc.want {
				t.Errorf("hasCompleteExtractedTable() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestVisionEnhancement_PDFTableModes(t *testing.T) {
	pdfPos := [][]any{{1, 10.0, 100.0, 10.0, 100.0}}
	completeTable := &entity.TableData{
		HeaderRows: 1,
		Grid: [][]entity.TableCell{
			{{Text: "Metric"}, {Text: "Value"}},
			{{Text: "Revenue"}, {Text: "12345"}},
		},
	}
	emptyTable := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: ""}, {Text: ""}},
		},
	}
	sparseLongHeaderTable := &entity.TableData{
		HeaderRows: 1,
		Grid: [][]entity.TableCell{
			{{Text: "Metric"}, {Text: "Q1 Value"}, {Text: ""}},
			{{Text: ""}, {Text: ""}, {Text: ""}},
			{{Text: ""}, {Text: ""}, {Text: ""}},
		},
	}
	shortCompleteTable := &entity.TableData{
		HeaderRows: 1,
		Grid: [][]entity.TableCell{
			{{Text: "A"}, {Text: "B"}},
			{{Text: "1"}, {Text: "2"}},
		},
	}
	garbledTable := &entity.TableData{
		Grid: [][]entity.TableCell{
			{{Text: "###"}, {Text: "###"}},
			{{Text: "###"}, {Text: "###"}},
		},
	}

	installCropper := func(t *testing.T) {
		t.Helper()
		cropper := &admissionCheckingVisionCropper{payload: visionTestPNGBase64(t)}
		orig := visionImageCropperFactory
		visionImageCropperFactory = func(context.Context, *gorm.DB, map[string]any) (visionImageCropper, error) {
			return cropper, nil
		}
		t.Cleanup(func() { visionImageCropperFactory = orig })
	}

	t.Run("default fallback skips complete electronic table", func(t *testing.T) {
		t.Setenv("VISION_ENHANCE_PDF_TABLES", "")
		invoker := &visionEnhanceCaptureInvoker{}
		swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
		installCropper(t)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{
				{"doc_type_kwd": "table", "table": completeTable, "positions": pdfPos},
				{"doc_type_kwd": "table", "table": shortCompleteTable, "positions": pdfPos},
			}),
		}
		_, handled, err := maybeDispatchVisionEnhancement(
			t.Context(), dao.DB, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
		)
		if err != nil {
			t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
		}
		if handled || len(invoker.images) != 0 {
			t.Fatalf("handled=%v, VLM calls=%d, want complete electronic PDF tables skipped", handled, len(invoker.images))
		}
	})

	t.Run("fallback enhances empty sparse garbled and nil tables", func(t *testing.T) {
		t.Setenv("VISION_ENHANCE_PDF_TABLES", "fallback")
		invoker := &visionEnhanceCaptureInvoker{}
		swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
		installCropper(t)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{
				{"doc_type_kwd": "table", "table": emptyTable, "positions": pdfPos},
				{"doc_type_kwd": "table", "table": sparseLongHeaderTable, "positions": pdfPos},
				{"doc_type_kwd": "table", "table": garbledTable, "positions": pdfPos},
				{"doc_type_kwd": "table", "positions": pdfPos},
			}),
		}
		_, handled, err := maybeDispatchVisionEnhancement(
			t.Context(), dao.DB, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
		)
		if err != nil {
			t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
		}
		if !handled || len(invoker.images) != 4 {
			t.Fatalf("handled=%v, VLM calls=%d, want 4 calls for empty/sparse/garbled/nil tables", handled, len(invoker.images))
		}
	})

	t.Run("image and equation items always enhanced in every mode", func(t *testing.T) {
		for _, mode := range []string{"", "fallback", "always", "never"} {
			t.Run("mode_"+mode, func(t *testing.T) {
				t.Setenv("VISION_ENHANCE_PDF_TABLES", mode)
				invoker := &visionEnhanceCaptureInvoker{}
				swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
				installCropper(t)

				dispatched := parser.ParseResult{
					JSON: parser.MapsToItems([]map[string]any{
						{"doc_type_kwd": "image", "layout": "figure", "positions": pdfPos},
						{"doc_type_kwd": "image", "layout": "equation", "positions": pdfPos},
					}),
				}
				_, handled, err := maybeDispatchVisionEnhancement(
					t.Context(), dao.DB, utility.FileTypePDF, dispatched,
					map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
				)
				if err != nil {
					t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
				}
				if !handled || len(invoker.images) != 2 {
					t.Fatalf("mode=%q: handled=%v, VLM calls=%d, want 2 for figure+equation", mode, handled, len(invoker.images))
				}
			})
		}
	})

	t.Run("always mode restores VLM for complete table", func(t *testing.T) {
		t.Setenv("VISION_ENHANCE_PDF_TABLES", "always")
		invoker := &visionEnhanceCaptureInvoker{}
		swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
		installCropper(t)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{{
				"doc_type_kwd": "table",
				"table":        completeTable,
				"positions":    pdfPos,
			}}),
		}
		_, handled, err := maybeDispatchVisionEnhancement(
			t.Context(), dao.DB, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
		)
		if err != nil {
			t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
		}
		if !handled || len(invoker.images) != 1 {
			t.Fatalf("handled=%v, VLM calls=%d, want 1 in always mode", handled, len(invoker.images))
		}
	})

	t.Run("never mode skips all PDF tables", func(t *testing.T) {
		t.Setenv("VISION_ENHANCE_PDF_TABLES", "never")
		invoker := &visionEnhanceCaptureInvoker{}
		swapVisionGlobals(t, fakeResolver, invoker.invoke, fakePrompt)
		installCropper(t)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{
				{"doc_type_kwd": "table", "table": completeTable, "positions": pdfPos},
				{"doc_type_kwd": "table", "positions": pdfPos},
				{"doc_type_kwd": "table", "image": visionTestPNGBase64(t)},
			}),
		}
		_, handled, err := maybeDispatchVisionEnhancement(
			t.Context(), dao.DB, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
		)
		if err != nil {
			t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
		}
		if handled || len(invoker.images) != 0 {
			t.Fatalf("handled=%v, VLM calls=%d, want all PDF tables skipped in never mode", handled, len(invoker.images))
		}
	})
}

func TestVisionEnhancement_RespectsModelContextLengthAndLogsFailureStats(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 2400, 2000))); err != nil {
		t.Fatalf("encode test image: %v", err)
	}
	inlineURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())

	smallCtxResolver := func(_ context.Context, _ *gorm.DB, _ string, _ entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
		return &visionEnhanceFakeDriver{}, "qwen-vl-8k", "", &modelModule.APIConfig{}, 8192, nil
	}

	t.Run("downsamples inline image to fit 8192 context budget", func(t *testing.T) {
		invoker := &visionEnhanceCaptureInvoker{}
		swapVisionGlobals(t, smallCtxResolver, invoker.invoke, fakePrompt)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{{
				"text":         "",
				"image":        inlineURI,
				"doc_type_kwd": "image",
			}}),
		}
		_, handled, err := maybeDispatchVisionEnhancement(
			t.Context(), dao.DB, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
		)
		if err != nil || !handled {
			t.Fatalf("maybeDispatchVisionEnhancement: handled=%v err=%v", handled, err)
		}
		if len(invoker.images) != 1 {
			t.Fatalf("VLM calls = %d, want 1", len(invoker.images))
		}
		decoded, _ := decodeDataURIImage(t, invoker.images[0])
		gotPixels := int64(decoded.Bounds().Dx()) * int64(decoded.Bounds().Dy())
		if gotPixels > 2_457_600 {
			t.Fatalf("dispatched image %v (%d px) exceeds 8192 context budget 2457600", decoded.Bounds(), gotPixels)
		}
	})

	t.Run("failure warning includes sent and original dimensions", func(t *testing.T) {
		swapVisionGlobals(t, smallCtxResolver, func(context.Context, modelModule.ModelDriver, string, []modelModule.Message, *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			return nil, errors.New("context_length_exceeded")
		}, fakePrompt)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{{
				"text":         "",
				"image":        inlineURI,
				"doc_type_kwd": "image",
			}}),
		}
		res, _, err := maybeDispatchVisionEnhancement(
			t.Context(), dao.DB, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
		)
		if err != nil {
			t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
		}
		joined := strings.Join(res.Warnings, "\n")
		for _, want := range []string{"context_length_exceeded", "sent=", "orig=2400x2000", "px"} {
			if !strings.Contains(joined, want) {
				t.Fatalf("warnings %q missing %q", joined, want)
			}
		}
	})
}

type gatedInlineVisionCropper struct {
	gateSecond <-chan struct{}
	calls      atomic.Int32
}

func (c *gatedInlineVisionCropper) Prepare(ctx context.Context, _ map[string]any) error {
	if c.calls.Add(1) == 2 && c.gateSecond != nil {
		select {
		case <-c.gateSecond:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return nil
}

func (c *gatedInlineVisionCropper) Crop(_ context.Context, item map[string]any) (*visionImage, error) {
	payload, _ := item["image"].(string)
	return &visionImage{VLMData: payload, VLMDataValidated: true}, nil
}

func (*gatedInlineVisionCropper) Close() error { return nil }

func TestVisionEnhancement_GroupFailoverDownsamplesForTighterContextAndUpdatesState(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	db, err := gorm.Open(sqlite.Open(":memory:"), &gorm.Config{})
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	const groupRef = "gp-88b17c7a88b17c7a88b17c7a88b17c7a"

	// 2400x2000 = 4.8M px: fits 32768's default 6MP budget untouched, but exceeds
	// 8192's (8192-4096)*600 = 2,457,600 px budget and must be downsampled.
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 2400, 2000))); err != nil {
		t.Fatalf("encode test image: %v", err)
	}
	inlineURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())

	extractImageDims := func(t *testing.T, msgs []modelModule.Message) (int, int) {
		t.Helper()
		if len(msgs) == 0 {
			t.Fatal("expected non-empty VLM messages")
		}
		parts, ok := msgs[0].Content.([]interface{})
		if !ok || len(parts) < 2 {
			t.Fatalf("unexpected VLM message content: %#v", msgs[0].Content)
		}
		imgPart, _ := parts[1].(map[string]any)
		imgURL, _ := imgPart["image_url"].(map[string]any)
		uri, _ := imgURL["url"].(string)
		decoded, _ := decodeDataURIImage(t, uri)
		return decoded.Bounds().Dx(), decoded.Bounds().Dy()
	}

	t.Run("failover 32768 to 8192 re-downsamples retry and updates subsequent item context", func(t *testing.T) {
		origResolveModel := resolveModelConfig
		origCropper := visionImageCropperFactory
		t.Cleanup(func() {
			resolveModelConfig = origResolveModel
			visionImageCropperFactory = origCropper
		})

		item0FailedOver := make(chan struct{})
		var closeGateOnce sync.Once
		cropper := &gatedInlineVisionCropper{gateSecond: item0FailedOver}
		visionImageCropperFactory = func(context.Context, *gorm.DB, map[string]any) (visionImageCropper, error) {
			return cropper, nil
		}

		var resolveCalls atomic.Int32
		resolveModelConfig = func(context.Context, *gorm.DB, string, entity.ModelType, string) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
			if resolveCalls.Add(1) == 1 {
				return &visionEnhanceFakeDriver{}, "vlm-32k", "member-32k", &modelModule.APIConfig{}, 32768, nil
			}
			return &visionEnhanceFakeDriver{}, "vlm-8k", "member-8k", &modelModule.APIConfig{}, 8192, nil
		}

		type callRecord struct {
			model string
			w, h  int
		}
		var mu sync.Mutex
		var calls []callRecord

		swapVisionGlobals(t, nil, func(_ context.Context, _ modelModule.ModelDriver, modelName string, msgs []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			w, h := extractImageDims(t, msgs)
			mu.Lock()
			calls = append(calls, callRecord{model: modelName, w: w, h: h})
			mu.Unlock()
			if modelName == "vlm-32k" {
				return nil, errors.New("API request failed with status 503: upstream overloaded")
			}
			closeGateOnce.Do(func() { close(item0FailedOver) })
			ans := "described by " + modelName
			return &modelModule.ChatResponse{Answer: &ans}, nil
		}, fakePrompt)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{
				{"text": "", "image": inlineURI, "doc_type_kwd": "image"},
				{"text": "", "image": inlineURI, "doc_type_kwd": "image"},
			}),
		}
		res, handled, err := maybeDispatchVisionEnhancement(
			t.Context(), db, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"},
			visionSettings{modelID: groupRef},
			progress.Window{},
		)
		if err != nil || !handled {
			t.Fatalf("maybeDispatchVisionEnhancement: handled=%v err=%v", handled, err)
		}
		if len(res.Warnings) != 0 {
			t.Fatalf("unexpected warnings: %v", res.Warnings)
		}
		if len(calls) != 3 {
			t.Fatalf("VLM calls = %+v, want 3 (item0 on 32k fail, item0 retry on 8k, item1 on 8k)", calls)
		}
		// Call 0: item0 initial attempt on 32k member kept original 2400x2000.
		if calls[0].model != "vlm-32k" || calls[0].w != 2400 || calls[0].h != 2000 {
			t.Fatalf("call[0] = %+v, want vlm-32k 2400x2000", calls[0])
		}
		// Call 1: item0 failover retry on 8k member was re-downsampled <= 2,457,600 px.
		if calls[1].model != "vlm-8k" || int64(calls[1].w)*int64(calls[1].h) > 2_457_600 || calls[1].w >= 2400 {
			t.Fatalf("call[1] = %+v, want vlm-8k downsampled <= 2457600 px", calls[1])
		}
		// Call 2: subsequent item1 inherited updated activeContextLength=8192 directly.
		if calls[2].model != "vlm-8k" || int64(calls[2].w)*int64(calls[2].h) > 2_457_600 || calls[2].w >= 2400 {
			t.Fatalf("call[2] = %+v, want vlm-8k downsampled <= 2457600 px", calls[2])
		}
	})

	t.Run("failure after failover logs active 8192 context_length and final resized stats", func(t *testing.T) {
		origResolveModel := resolveModelConfig
		origLogger := common.Logger
		t.Cleanup(func() {
			resolveModelConfig = origResolveModel
			common.Logger = origLogger
		})

		obsCore, logs := observer.New(zapcore.WarnLevel)
		common.Logger = zap.New(obsCore)

		var resolveCalls atomic.Int32
		resolveModelConfig = func(context.Context, *gorm.DB, string, entity.ModelType, string) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
			switch resolveCalls.Add(1) {
			case 1:
				return &visionEnhanceFakeDriver{}, "vlm-32k", "member-32k", &modelModule.APIConfig{}, 32768, nil
			case 2:
				return &visionEnhanceFakeDriver{}, "vlm-8k", "member-8k", &modelModule.APIConfig{}, 8192, nil
			default:
				return nil, "", "", nil, 0, errors.New("no active group members left")
			}
		}

		swapVisionGlobals(t, func(context.Context, *gorm.DB, string, entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
			return nil, "", "", nil, 0, errors.New("no tenant default")
		}, func(_ context.Context, _ modelModule.ModelDriver, modelName string, msgs []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			w, h := extractImageDims(t, msgs)
			if modelName == "vlm-32k" {
				if w != 2400 || h != 2000 {
					t.Errorf("32k attempt received %dx%d, want 2400x2000", w, h)
				}
				return nil, errors.New("API request failed with status 503: member-32k down")
			}
			if int64(w)*int64(h) > 2_457_600 {
				t.Errorf("8k retry received %dx%d (%d px), want <= 2457600 px", w, h, int64(w)*int64(h))
			}
			return nil, errors.New("API request failed with status 502: member-8k down")
		}, fakePrompt)

		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{{
				"text":         "",
				"image":        inlineURI,
				"doc_type_kwd": "image",
			}}),
		}
		res, _, err := maybeDispatchVisionEnhancement(
			t.Context(), db, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"},
			visionSettings{modelID: groupRef},
			progress.Window{},
		)
		if err != nil {
			t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
		}

		entries := logs.FilterMessage("vision enhancement: VLM request failed").All()
		if len(entries) != 1 {
			t.Fatalf("expected 1 VLM failure warning log, got %d", len(entries))
		}
		fields := entries[0].ContextMap()
		if got, ok := fields["context_length"].(int64); !ok || got != 8192 {
			t.Fatalf("logged context_length = %#v, want 8192", fields["context_length"])
		}
		if got, ok := fields["orig_width"].(int64); !ok || got != 2400 {
			t.Fatalf("logged orig_width = %#v, want 2400", fields["orig_width"])
		}
		if got, ok := fields["orig_height"].(int64); !ok || got != 2000 {
			t.Fatalf("logged orig_height = %#v, want 2000", fields["orig_height"])
		}
		if got, ok := fields["sent_pixels"].(int64); !ok || got <= 0 || got > 2_457_600 {
			t.Fatalf("logged sent_pixels = %#v, want (0, 2457600]", fields["sent_pixels"])
		}
		if got, ok := fields["resized"].(bool); !ok || !got {
			t.Fatalf("logged resized = %#v, want true", fields["resized"])
		}
		joined := strings.Join(res.Warnings, "\n")
		if !strings.Contains(joined, "orig=2400x2000") {
			t.Fatalf("warnings %q missing original dimensions orig=2400x2000", joined)
		}
	})

	t.Run("local prepErr during failover retry does not flip healthy 8k member", func(t *testing.T) {
		origResolveModel := resolveModelConfig
		t.Cleanup(func() { resolveModelConfig = origResolveModel })

		var resolveCalls atomic.Int32
		resolveModelConfig = func(context.Context, *gorm.DB, string, entity.ModelType, string) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
			switch resolveCalls.Add(1) {
			case 1:
				return &visionEnhanceFakeDriver{}, "vlm-32k", "member-32k", &modelModule.APIConfig{}, 32768, nil
			case 2:
				return &visionEnhanceFakeDriver{}, "vlm-8k", "member-8k", &modelModule.APIConfig{}, 8192, nil
			default:
				return &visionEnhanceFakeDriver{}, "vlm-third", "member-third", &modelModule.APIConfig{}, 8192, nil
			}
		}

		var invokeCalls atomic.Int32
		swapVisionGlobals(t, nil, func(_ context.Context, _ modelModule.ModelDriver, modelName string, _ []modelModule.Message, _ *modelModule.APIConfig) (*modelModule.ChatResponse, error) {
			invokeCalls.Add(1)
			if modelName == "vlm-32k" {
				return nil, errors.New("API request failed with status 503: member-32k down")
			}
			t.Errorf("unexpected VLM invocation on %s after local prepErr", modelName)
			return nil, errors.New("unexpected")
		}, fakePrompt)

		// Corrupted 2400x2000 PNG passes 32768 prepare (no decode) then fails
		// locally on 8192 failover resize.
		corruptedURI := corruptedPNGDataURI(t, 2400, 2000)
		dispatched := parser.ParseResult{
			JSON: parser.MapsToItems([]map[string]any{{
				"text":         "",
				"image":        corruptedURI,
				"doc_type_kwd": "image",
			}}),
		}
		res, _, err := maybeDispatchVisionEnhancement(
			t.Context(), db, utility.FileTypePDF, dispatched,
			map[string]any{"tenant_id": "t1"},
			visionSettings{modelID: groupRef},
			progress.Window{},
		)
		if err != nil {
			t.Fatalf("maybeDispatchVisionEnhancement: %v", err)
		}
		if got := resolveCalls.Load(); got != 2 {
			t.Fatalf("resolveModelConfig calls = %d, want 2 (must not flip member-8k on local prepErr)", got)
		}
		if got := invokeCalls.Load(); got != 1 {
			t.Fatalf("invoker calls = %d, want 1", got)
		}
		joined := strings.Join(res.Warnings, "\n")
		if !strings.Contains(joined, "decode for resize") || strings.Contains(joined, "exhausted") {
			t.Fatalf("warnings = %q, want local decode error without group exhaustion", joined)
		}
	})
}

func TestVisionEnhancement_LogsCompletedImageDispatchInfo(t *testing.T) {
	t.Setenv(common.EnvVisionMaxImagePixels, "")
	t.Setenv(common.EnvVisionMaxImageEdge, "")

	encodePNG := func(w, h int) string {
		t.Helper()
		var buf bytes.Buffer
		if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, w, h))); err != nil {
			t.Fatalf("encode %dx%d png: %v", w, h, err)
		}
		return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
	}

	tests := []struct {
		name          string
		width         int
		height        int
		contextLength int
		wantResized   bool
	}{
		{
			name:          "normal image passes through lossless with resized=false",
			width:         640,
			height:        480,
			contextLength: 16384,
			wantResized:   false,
		},
		{
			name:          "wide diagram downsamples within budget with resized=true",
			width:         4000,
			height:        1200,
			contextLength: 8192,
			wantResized:   true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			origLogger := common.Logger
			t.Cleanup(func() { common.Logger = origLogger })
			obsCore, logs := observer.New(zapcore.InfoLevel)
			common.Logger = zap.New(obsCore)

			resolver := func(_ context.Context, _ *gorm.DB, _ string, _ entity.ModelType) (modelModule.ModelDriver, string, string, *modelModule.APIConfig, int, error) {
				return &visionEnhanceFakeDriver{}, "qwen3-vl", "", &modelModule.APIConfig{}, tt.contextLength, nil
			}
			invoker := &visionEnhanceCaptureInvoker{}
			swapVisionGlobals(t, resolver, invoker.invoke, fakePrompt)

			inlineURI := encodePNG(tt.width, tt.height)
			dispatched := parser.ParseResult{
				JSON: parser.MapsToItems([]map[string]any{{
					"text":         "",
					"image":        inlineURI,
					"doc_type_kwd": "image",
				}}),
			}
			res, handled, err := maybeDispatchVisionEnhancement(
				t.Context(), dao.DB, utility.FileTypePDF, dispatched,
				map[string]any{"tenant_id": "t1"}, visionSettings{}, progress.Window{},
			)
			if err != nil || !handled {
				t.Fatalf("maybeDispatchVisionEnhancement: handled=%v err=%v", handled, err)
			}
			if len(res.Warnings) != 0 {
				t.Fatalf("unexpected warnings: %v", res.Warnings)
			}

			entries := logs.FilterMessage("vision enhancement: VLM request completed").All()
			if len(entries) != 1 {
				t.Fatalf("expected 1 VLM completed info log, got %d", len(entries))
			}
			fields := entries[0].ContextMap()
			if got, ok := fields["orig_width"].(int64); !ok || got != int64(tt.width) {
				t.Fatalf("orig_width = %#v, want %d", fields["orig_width"], tt.width)
			}
			if got, ok := fields["orig_height"].(int64); !ok || got != int64(tt.height) {
				t.Fatalf("orig_height = %#v, want %d", fields["orig_height"], tt.height)
			}
			sentW, okW := fields["sent_width"].(int64)
			sentH, okH := fields["sent_height"].(int64)
			if !okW || !okH || sentW <= 0 || sentH <= 0 {
				t.Fatalf("sent_width=%#v sent_height=%#v, want positive ints", fields["sent_width"], fields["sent_height"])
			}
			if got, ok := fields["resized"].(bool); !ok || got != tt.wantResized {
				t.Fatalf("resized = %#v, want %v", fields["resized"], tt.wantResized)
			}
			if tt.wantResized {
				if sentW >= int64(tt.width) || sentH >= int64(tt.height) || sentW > 3200 || sentW*sentH > 2_457_600 {
					t.Fatalf("resized dims %dx%d not within 8192 budget / 3200 edge", sentW, sentH)
				}
			} else if sentW != int64(tt.width) || sentH != int64(tt.height) {
				t.Fatalf("unresized dims = %dx%d, want %dx%d", sentW, sentH, tt.width, tt.height)
			}
			if got, ok := fields["mime"].(string); !ok || got != "image/png" {
				t.Fatalf("mime = %#v, want image/png", fields["mime"])
			}
			if got, ok := fields["sent_bytes"].(int64); !ok || got <= 0 {
				t.Fatalf("sent_bytes = %#v, want > 0", fields["sent_bytes"])
			}
			if got, ok := fields["context_length"].(int64); !ok || got != int64(tt.contextLength) {
				t.Fatalf("context_length = %#v, want %d", fields["context_length"], tt.contextLength)
			}
			if got, ok := fields["desc_len"].(int64); !ok || got != int64(len("a diagram of a pipeline")) {
				t.Fatalf("desc_len = %#v, want %d", fields["desc_len"], len("a diagram of a pipeline"))
			}
			// Guard against leaking image base64 or description text in structured fields.
			if len(fields) != 9 {
				t.Fatalf("unexpected field count %d (want exactly 9 technical fields): %v", len(fields), fields)
			}
		})
	}
}
