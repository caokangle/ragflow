package pdf

import (
	"image"
	pdf "ragflow/internal/deepdoc/parser/pdf/type"
	"reflect"
)

// PageRenderer renders pages for a single PDF document, reusing any native
// document handle across pages until Close is called.
type PageRenderer interface {
	RenderPage(pageNum int, dpi float64) (image.Image, error)
	Close() error
}

// PageImageCoverageInspector is an optional extension of PageRenderer or
// PDFEngine reporting raster-image coverage on a 0-based page: maxObjRatio is
// the largest single image object's fraction of page area and totalRatio is
// the summed image-object fraction.
type PageImageCoverageInspector interface {
	PageImageCoverage(pageNum int) (maxObjRatio, totalRatio float64, err error)
}

// pageImageCoverageBytesFn is wired by renderer_pdfium.go under CGO builds so
// callers without an open pdfiumPageRenderer can still inspect page images.
var pageImageCoverageBytesFn func(pdfData []byte, pageNum int) (float64, float64, error)

// inspectPageImageCoverage returns raster-image coverage ratios for pageNum.
// ok is false when image presence cannot be verified (missing inspector or
// error), in which case callers must conservatively assume images may exist.
func inspectPageImageCoverage(engine pdf.PDFEngine, renderer PageRenderer, pageNum int) (maxObjRatio, totalRatio float64, ok bool) {
	if insp, has := renderer.(PageImageCoverageInspector); has {
		maxR, totR, err := insp.PageImageCoverage(pageNum)
		if err != nil {
			return 1, 1, false
		}
		return maxR, totR, true
	}
	if insp, has := engine.(PageImageCoverageInspector); has {
		maxR, totR, err := insp.PageImageCoverage(pageNum)
		if err != nil {
			return 1, 1, false
		}
		return maxR, totR, true
	}
	if engine != nil && len(engine.RawData()) > 0 && pageImageCoverageBytesFn != nil {
		maxR, totR, err := pageImageCoverageBytesFn(engine.RawData(), pageNum)
		if err != nil {
			return 1, 1, false
		}
		return maxR, totR, true
	}
	return 1, 1, false
}

// renderFn is the active page-rendering function.  It defaults to
// fallbackRender (pure Go, engine-provided RenderPageImage).  When
// pdfium is available (*_cgo build), renderer_pdfium.go replaces it
// with pdfiumRender via its init().
var renderFn = fallbackRender

// openPageRendererFn opens a document-scoped PageRenderer. When pdfium is
// available (cgo build), renderer_pdfium.go replaces it with
// openPDFiumPageRenderer via its init().
var openPageRendererFn = openFallbackPageRenderer

// RenderPageToImage renders a page at 216 DPI for downstream DLA/TSR/OCR.
func RenderPageToImage(engine pdf.PDFEngine, pageNum int) (image.Image, error) {
	return renderFn(engine, pageNum)
}

// OpenPageRenderer opens a reusable PageRenderer for engine. Callers must call
// Close when done rendering pages for the document.
func OpenPageRenderer(engine pdf.PDFEngine) (PageRenderer, error) {
	return openPageRendererFn(engine)
}

type fallbackPageRenderer struct {
	engine pdf.PDFEngine
}

func openFallbackPageRenderer(engine pdf.PDFEngine) (PageRenderer, error) {
	if engine == nil {
		return nil, ErrNoPDFData
	}
	return &fallbackPageRenderer{engine: engine}, nil
}

func (r *fallbackPageRenderer) RenderPage(pageNum int, dpi float64) (image.Image, error) {
	return fallbackRenderAtDPI(r.engine, pageNum, dpi)
}

func (r *fallbackPageRenderer) Close() error { return nil }

// fallbackRender uses the engine's own RenderPageImage (no C dependency).
func fallbackRender(engine pdf.PDFEngine, pageNum int) (image.Image, error) {
	return fallbackRenderAtDPI(engine, pageNum, pdf.DlaDPI)
}

func fallbackRenderAtDPI(engine pdf.PDFEngine, pageNum int, dpi float64) (image.Image, error) {
	if engine == nil {
		return nil, ErrNoPDFData
	}
	img, err := engine.RenderPageImage(pageNum, dpi)
	if err != nil {
		return nil, err
	}
	// Guard against typed-nil (e.g. (*image.RGBA)(nil) returned as non-nil
	// interface).  The plain img==nil check misses that case.
	if img == nil {
		return nil, ErrNoPDFData
	}
	if rv := reflect.ValueOf(img); rv.Kind() == reflect.Ptr && rv.IsNil() {
		return nil, ErrNoPDFData
	}
	return img, nil
}

// ErrNoPDFData is returned when the engine has no raw PDF bytes to render.
var ErrNoPDFData = &pdfError{"engine has no raw PDF data"}

type pdfError struct{ msg string }

func (e *pdfError) Error() string { return e.msg }
