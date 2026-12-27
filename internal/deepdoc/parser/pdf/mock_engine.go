package pdf

import (
	"image"

	pdf "ragflow/internal/deepdoc/parser/pdf/type"
)

// MockEngine is a minimal pdf.PDFEngine stub for unit/integration tests.
type MockEngine struct {
	Chars               map[int][]pdf.TextChar
	NumPages            int
	RenderW             int
	RenderH             int
	RenderPageImageFunc func(pg int, dpi float64) (image.Image, error)
	ImageCoverage       map[int][2]float64 // optional [maxObjRatio, totalRatio] per page
	ImageCoverageErr    error
}

func (m *MockEngine) PageImageCoverage(pg int) (float64, float64, error) {
	if m.ImageCoverageErr != nil {
		return 1, 1, m.ImageCoverageErr
	}
	if cov, ok := m.ImageCoverage[pg]; ok {
		return cov[0], cov[1], nil
	}
	return 0, 0, nil
}

func (m *MockEngine) ExtractChars(pg int) ([]pdf.TextChar, error) {
	return m.Chars[pg], nil
}
func (m *MockEngine) RenderPage(pg int, dpi float64) ([]byte, error) {
	return nil, ErrNoPDFData
}
func (m *MockEngine) RenderPageImage(pg int, dpi float64) (image.Image, error) {
	if m.RenderPageImageFunc != nil {
		return m.RenderPageImageFunc(pg, dpi)
	}
	w, h := m.RenderW, m.RenderH
	if w <= 0 {
		w = 100
	}
	if h <= 0 {
		h = 100
	}
	return image.NewRGBA(image.Rect(0, 0, w, h)), nil
}
func (m *MockEngine) PageCount() (int, error) {
	if m.NumPages <= 0 {
		return 1, nil
	}
	return m.NumPages, nil
}
func (m *MockEngine) RawData() []byte                  { return nil }
func (m *MockEngine) Close() error                     { return nil }
func (m *MockEngine) Outlines() ([]pdf.Outline, error) { return nil, nil }
