package pdf

import (
	"context"
	"image"
	"sync/atomic"
	"testing"

	pdf "ragflow/internal/deepdoc/parser/pdf/type"
)

type countingDocAnalyzer struct {
	*MockDocAnalyzer
	dlaCalls          atomic.Int32
	tsrCalls          atomic.Int32
	ocrDetectCalls    atomic.Int32
	ocrRecognizeCalls atomic.Int32
}

func (c *countingDocAnalyzer) DLA(ctx context.Context, img image.Image) ([]pdf.DLARegion, error) {
	c.dlaCalls.Add(1)
	return c.MockDocAnalyzer.DLA(ctx, img)
}

func (c *countingDocAnalyzer) TSR(ctx context.Context, img image.Image) ([]pdf.TSRCell, error) {
	c.tsrCalls.Add(1)
	return c.MockDocAnalyzer.TSR(ctx, img)
}

func (c *countingDocAnalyzer) OCRDetect(ctx context.Context, img image.Image) ([]pdf.OCRBox, error) {
	c.ocrDetectCalls.Add(1)
	return c.MockDocAnalyzer.OCRDetect(ctx, img)
}

func (c *countingDocAnalyzer) OCRRecognize(ctx context.Context, img image.Image) ([]pdf.OCRText, error) {
	c.ocrRecognizeCalls.Add(1)
	return c.MockDocAnalyzer.OCRRecognize(ctx, img)
}

func TestSkipElectronicOCRDetect_EnvValues(t *testing.T) {
	cases := []struct {
		env  string
		want bool
	}{
		{"", true},
		{"invalid", true},
		{"1", true},
		{"true", true},
		{"TRUE", true},
		{"yes", true},
		{" Yes ", true},
		{"0", false},
		{"false", false},
		{"FALSE", false},
		{"no", false},
		{" No ", false},
	}
	for _, tc := range cases {
		t.Run("env_"+tc.env, func(t *testing.T) {
			t.Setenv("RAGFLOW_DEEPDOC_SKIP_ELECTRONIC_OCR_DETECT", tc.env)
			if got := skipElectronicOCRDetect(); got != tc.want {
				t.Fatalf("skipElectronicOCRDetect(%q) = %v, want %v", tc.env, got, tc.want)
			}
		})
	}
}

func TestProcessPage_SkipElectronicOCRDetectToggle(t *testing.T) {
	cleanChars := []pdf.TextChar{
		{X0: 100, X1: 140, Top: 220, Bottom: 235, Text: "Cell1", PageNumber: 0},
		{X0: 200, X1: 240, Top: 220, Bottom: 235, Text: "Cell2", PageNumber: 0},
		{X0: 100, X1: 140, Top: 260, Bottom: 275, Text: "Val1", PageNumber: 0},
		{X0: 200, X1: 240, Top: 260, Bottom: 275, Text: "Val2", PageNumber: 0},
	}
	tableRegions := []pdf.DLARegion{
		{X0: 250, Y0: 600, X1: 1500, Y1: 2300, Label: "table", Confidence: 0.95},
	}
	tsrCells := []pdf.TSRCell{
		{X0: 0, Y0: 0, X1: 600, Y1: 400, Text: "Cell1"},
		{X0: 600, Y0: 0, X1: 1240, Y1: 400, Text: "Cell2"},
		{X0: 0, Y0: 410, X1: 600, Y1: 800, Text: "Val1"},
		{X0: 600, Y0: 410, X1: 1240, Y1: 800, Text: "Val2"},
	}
	ocrBoxes := []pdf.OCRBox{
		{X0: 280, Y0: 650, X1: 750, Y1: 650, X2: 750, Y2: 720, X3: 280, Y3: 720},
	}

	t.Run("explicit false calls OCRDetect on clean electronic page", func(t *testing.T) {
		t.Setenv("RAGFLOW_DEEPDOC_SKIP_ELECTRONIC_OCR_DETECT", "false")
		eng := &MockEngine{
			NumPages: 1,
			RenderW:  2000,
			RenderH:  3000,
			Chars:    map[int][]pdf.TextChar{0: append([]pdf.TextChar(nil), cleanChars...)},
		}
		analyzer := &countingDocAnalyzer{
			MockDocAnalyzer: &MockDocAnalyzer{
				Healthy:    true,
				DLARegions: tableRegions,
				TSRCells:   tsrCells,
				OCRBoxes:   ocrBoxes,
				OCRTexts:   []pdf.OCRText{{Text: "OCR", Confidence: 0.95}},
			},
		}
		p := NewParser(pdf.DefaultParserConfig())
		res := p.processPage(t.Context(), eng, 0, analyzer, NewTableBuilderFor(analyzer))
		if analyzer.ocrDetectCalls.Load() != 1 {
			t.Fatalf("ocrDetectCalls = %d, want 1 when toggle is explicitly false", analyzer.ocrDetectCalls.Load())
		}
		if analyzer.dlaCalls.Load() != 1 {
			t.Fatalf("dlaCalls = %d, want 1", analyzer.dlaCalls.Load())
		}
		if !res.OCRUsed {
			t.Fatal("expected OCRUsed=true when toggle is explicitly false")
		}
		if len(res.Boxes) == 0 {
			t.Fatal("expected non-empty boxes")
		}
	})

	t.Run("default unset skips OCRDetect on clean page while keeping DLA and TSR", func(t *testing.T) {
		t.Setenv("RAGFLOW_DEEPDOC_SKIP_ELECTRONIC_OCR_DETECT", "")
		eng := &MockEngine{
			NumPages: 1,
			RenderW:  2000,
			RenderH:  3000,
			Chars:    map[int][]pdf.TextChar{0: append([]pdf.TextChar(nil), cleanChars...)},
		}
		analyzer := &countingDocAnalyzer{
			MockDocAnalyzer: &MockDocAnalyzer{
				Healthy:    true,
				DLARegions: tableRegions,
				TSRCells:   tsrCells,
				OCRBoxes:   ocrBoxes,
				OCRTexts:   []pdf.OCRText{{Text: "OCR", Confidence: 0.95}},
			},
		}
		p := NewParser(pdf.DefaultParserConfig())
		res := p.processPage(t.Context(), eng, 0, analyzer, NewTableBuilderFor(analyzer))
		if analyzer.ocrDetectCalls.Load() != 0 {
			t.Fatalf("ocrDetectCalls = %d, want 0 by default on clean electronic page", analyzer.ocrDetectCalls.Load())
		}
		if analyzer.ocrRecognizeCalls.Load() != 0 {
			t.Fatalf("ocrRecognizeCalls = %d, want 0", analyzer.ocrRecognizeCalls.Load())
		}
		if analyzer.dlaCalls.Load() != 1 {
			t.Fatalf("dlaCalls = %d, want 1 (DLA must stay active)", analyzer.dlaCalls.Load())
		}
		if analyzer.tsrCalls.Load() != 1 {
			t.Fatalf("tsrCalls = %d, want 1 (TSR must stay active)", analyzer.tsrCalls.Load())
		}
		if res.OCRUsed {
			t.Fatal("expected OCRUsed=false when OCRDetect is skipped")
		}
		if len(res.Boxes) == 0 {
			t.Fatal("expected CharsToBoxes to produce non-empty boxes")
		}
		for i, b := range res.Boxes {
			if b.IsOCR {
				t.Errorf("box[%d].IsOCR = true, want false on CharsToBoxes path", i)
			}
		}
		if len(res.Tables) != 1 {
			t.Fatalf("tables = %d, want 1 (TSR table extraction must remain intact)", len(res.Tables))
		}
	})

	t.Run("default still runs OCRDetect on sparse header or short garbled pages", func(t *testing.T) {
		t.Setenv("RAGFLOW_DEEPDOC_SKIP_ELECTRONIC_OCR_DETECT", "")

		shortGarbled := make([]pdf.TextChar, 18)
		for i := range shortGarbled {
			shortGarbled[i] = pdf.TextChar{
				X0:         float64(10 + i*5),
				X1:         float64(14 + i*5),
				Top:        10,
				Bottom:     22,
				Text:       "\uE001",
				PageNumber: 0,
			}
		}
		whitespaceOnly := []pdf.TextChar{
			{X0: 10, X1: 200, Top: 10, Bottom: 22, Text: "                    ", PageNumber: 0},
		}
		sparseHeader := []pdf.TextChar{
			{X0: 100, X1: 150, Top: 10, Bottom: 22, Text: "Page 1", PageNumber: 0},
		}

		for _, tc := range []struct {
			name  string
			chars []pdf.TextChar
		}{
			{"sparse page-number header", sparseHeader},
			{"whitespace-only chars", whitespaceOnly},
			{"short garbled below 20-char floor", shortGarbled},
		} {
			t.Run(tc.name, func(t *testing.T) {
				eng := &MockEngine{
					NumPages: 1,
					RenderW:  2000,
					RenderH:  3000,
					Chars:    map[int][]pdf.TextChar{0: tc.chars},
				}
				analyzer := &countingDocAnalyzer{
					MockDocAnalyzer: &MockDocAnalyzer{
						Healthy:  true,
						OCRBoxes: ocrBoxes,
						OCRTexts: []pdf.OCRText{{Text: "Recognized body", Confidence: 0.95}},
					},
				}
				p := NewParser(pdf.DefaultParserConfig())
				res := p.processPage(t.Context(), eng, 0, analyzer, NewTableBuilderFor(analyzer))
				if analyzer.ocrDetectCalls.Load() != 1 {
					t.Fatalf("ocrDetectCalls = %d, want 1 for %s", analyzer.ocrDetectCalls.Load(), tc.name)
				}
				if !res.OCRUsed {
					t.Fatalf("expected OCRUsed=true for %s", tc.name)
				}
			})
		}
	})

	t.Run("enabled still runs full OCR on scan and garbled pages", func(t *testing.T) {
		t.Setenv("RAGFLOW_DEEPDOC_SKIP_ELECTRONIC_OCR_DETECT", "1")

		garbledChars := make([]pdf.TextChar, 25)
		for i := range garbledChars {
			garbledChars[i] = pdf.TextChar{
				X0:         float64(10 + i*5),
				X1:         float64(14 + i*5),
				Top:        10,
				Bottom:     22,
				Text:       "\uE001",
				PageNumber: 0,
			}
		}

		for _, tc := range []struct {
			name  string
			chars []pdf.TextChar
		}{
			{"scan page", nil},
			{"garbled page", garbledChars},
		} {
			t.Run(tc.name, func(t *testing.T) {
				eng := &MockEngine{
					NumPages: 1,
					RenderW:  90,
					RenderH:  120,
					Chars:    map[int][]pdf.TextChar{0: tc.chars},
				}
				analyzer := &countingDocAnalyzer{
					MockDocAnalyzer: &MockDocAnalyzer{
						Healthy: true,
						OCRBoxes: []pdf.OCRBox{
							{X0: 0, Y0: 0, X1: 90, Y1: 0, X2: 90, Y2: 60, X3: 0, Y3: 60},
						},
						OCRTexts: []pdf.OCRText{{Text: "Recognized text", Confidence: 0.95}},
					},
				}
				p := NewParser(pdf.DefaultParserConfig())
				res := p.processPage(t.Context(), eng, 0, analyzer, NewTableBuilderFor(analyzer))
				if analyzer.ocrDetectCalls.Load() != 1 {
					t.Fatalf("ocrDetectCalls = %d, want 1 for %s", analyzer.ocrDetectCalls.Load(), tc.name)
				}
				if analyzer.ocrRecognizeCalls.Load() < 1 {
					t.Fatalf("ocrRecognizeCalls = %d, want >= 1 for %s", analyzer.ocrRecognizeCalls.Load(), tc.name)
				}
				if !res.OCRUsed {
					t.Fatalf("expected OCRUsed=true for %s", tc.name)
				}
			})
		}
	})
}
