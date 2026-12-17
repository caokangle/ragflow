package pdf

import (
	"errors"
	"image"
	"testing"
)

func TestOpenPageRenderer_FallbackAndTypedNilGuard(t *testing.T) {
	if _, err := OpenPageRenderer(nil); !errors.Is(err, ErrNoPDFData) {
		t.Fatalf("OpenPageRenderer(nil) err = %v, want ErrNoPDFData", err)
	}

	var gotPage int
	var gotDPI float64
	eng := &MockEngine{
		RenderPageImageFunc: func(pg int, dpi float64) (image.Image, error) {
			gotPage = pg
			gotDPI = dpi
			return image.NewRGBA(image.Rect(0, 0, 64, 48)), nil
		},
	}

	r, err := OpenPageRenderer(eng)
	if err != nil {
		t.Fatalf("OpenPageRenderer: %v", err)
	}
	defer r.Close()

	img, err := r.RenderPage(3, 144)
	if err != nil {
		t.Fatalf("RenderPage: %v", err)
	}
	if gotPage != 3 || gotDPI != 144 {
		t.Fatalf("forwarded (page=%d, dpi=%v), want (3, 144)", gotPage, gotDPI)
	}
	if img.Bounds().Dx() != 64 || img.Bounds().Dy() != 48 {
		t.Fatalf("bounds = %v, want 64x48", img.Bounds())
	}

	// Guard against typed-nil (*image.RGBA)(nil) returned via image.Image.
	typedNilEng := &MockEngine{
		RenderPageImageFunc: func(int, float64) (image.Image, error) {
			var nilRGBA *image.RGBA
			return nilRGBA, nil
		},
	}
	rNil, err := OpenPageRenderer(typedNilEng)
	if err != nil {
		t.Fatalf("OpenPageRenderer(typedNil): %v", err)
	}
	defer rNil.Close()
	if img, err := rNil.RenderPage(0, 216); img != nil || !errors.Is(err, ErrNoPDFData) {
		t.Fatalf("typed-nil RenderPage = (%v, %v), want (nil, ErrNoPDFData)", img, err)
	}
}
