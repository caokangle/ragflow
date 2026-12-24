//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

package models

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
)

func unsetEmbeddingDimensionEnv(t *testing.T) {
	t.Helper()
	t.Setenv("RAGFLOW_EMBEDDING_DIMENSION", "")
	if err := os.Unsetenv("RAGFLOW_EMBEDDING_DIMENSION"); err != nil {
		t.Fatalf("unset RAGFLOW_EMBEDDING_DIMENSION: %v", err)
	}
}

func TestEffectiveEmbeddingDimension(t *testing.T) {
	tests := []struct {
		name   string
		envSet bool
		envVal string
		cfg    *EmbeddingConfig
		want   int
	}{
		{
			name: "unset env and nil config",
			cfg:  nil,
			want: 0,
		},
		{
			name: "unset env and zero config",
			cfg:  &EmbeddingConfig{Dimension: 0},
			want: 0,
		},
		{
			name: "unset env and explicit config",
			cfg:  &EmbeddingConfig{Dimension: 256},
			want: 256,
		},
		{
			name:   "valid env and nil config",
			envSet: true,
			envVal: "1024",
			cfg:    nil,
			want:   1024,
		},
		{
			name:   "valid env with whitespace and zero config",
			envSet: true,
			envVal: " 1024 ",
			cfg:    &EmbeddingConfig{Dimension: 0},
			want:   1024,
		},
		{
			name:   "explicit config overrides env",
			envSet: true,
			envVal: "1024",
			cfg:    &EmbeddingConfig{Dimension: 512},
			want:   512,
		},
		{
			name:   "negative config falls back to env",
			envSet: true,
			envVal: "1024",
			cfg:    &EmbeddingConfig{Dimension: -1},
			want:   1024,
		},
		{
			name:   "empty env ignored",
			envSet: true,
			envVal: "",
			cfg:    nil,
			want:   0,
		},
		{
			name:   "zero env ignored",
			envSet: true,
			envVal: "0",
			cfg:    nil,
			want:   0,
		},
		{
			name:   "negative env ignored",
			envSet: true,
			envVal: "-1",
			cfg:    nil,
			want:   0,
		},
		{
			name:   "non-numeric env ignored",
			envSet: true,
			envVal: "abc",
			cfg:    nil,
			want:   0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.envSet {
				t.Setenv("RAGFLOW_EMBEDDING_DIMENSION", tc.envVal)
			} else {
				unsetEmbeddingDimensionEnv(t)
			}
			if got := EffectiveEmbeddingDimension(tc.cfg); got != tc.want {
				t.Errorf("EffectiveEmbeddingDimension(%+v) = %d, want %d", tc.cfg, got, tc.want)
			}
		})
	}
}

func TestEmbeddingDimensionEnvForwarding(t *testing.T) {
	withSSRFBypass(t)

	drivers := []struct {
		name      string
		path      string
		isTEI     bool
		newDriver func(baseURL string) ModelDriver
	}{
		{
			name: "OpenAIAPICompatible",
			path: "/embeddings",
			newDriver: func(baseURL string) ModelDriver {
				return NewOpenAIAPICompatibleModel(
					map[string]string{"default": baseURL},
					URLSuffix{Embedding: "embeddings"},
				)
			},
		},
		{
			name: "OpenAI",
			path: "/embeddings",
			newDriver: func(baseURL string) ModelDriver {
				return NewOpenAIModel(
					map[string]string{"default": baseURL},
					URLSuffix{Embedding: "embeddings"},
				)
			},
		},
		{
			name:  "Builtin",
			path:  "/embed",
			isTEI: true,
			newDriver: func(baseURL string) ModelDriver {
				return NewBuiltinModel(baseURL, "test-embedding")
			},
		},
	}

	cases := []struct {
		name        string
		envSet      bool
		envVal      string
		cfg         *EmbeddingConfig
		wantDimKey  bool
		wantDim     int
		responseDim int
	}{
		{
			name:        "unset env with zero config omits dimensions",
			envSet:      false,
			cfg:         &EmbeddingConfig{Dimension: 0},
			wantDimKey:  false,
			responseDim: 4,
		},
		{
			name:        "unset env with nil config omits dimensions",
			envSet:      false,
			cfg:         nil,
			wantDimKey:  false,
			responseDim: 4,
		},
		{
			name:        "env 1024 with zero config sends dimensions 1024",
			envSet:      true,
			envVal:      "1024",
			cfg:         &EmbeddingConfig{Dimension: 0},
			wantDimKey:  true,
			wantDim:     1024,
			responseDim: 1024,
		},
		{
			name:        "env 1024 with nil config sends dimensions 1024",
			envSet:      true,
			envVal:      "1024",
			cfg:         nil,
			wantDimKey:  true,
			wantDim:     1024,
			responseDim: 1024,
		},
		{
			name:        "explicit 512 overrides env 1024",
			envSet:      true,
			envVal:      "1024",
			cfg:         &EmbeddingConfig{Dimension: 512},
			wantDimKey:  true,
			wantDim:     512,
			responseDim: 512,
		},
		{
			name:        "empty env omits dimensions",
			envSet:      true,
			envVal:      "",
			cfg:         &EmbeddingConfig{Dimension: 0},
			wantDimKey:  false,
			responseDim: 4,
		},
		{
			name:        "zero env omits dimensions",
			envSet:      true,
			envVal:      "0",
			cfg:         nil,
			wantDimKey:  false,
			responseDim: 4,
		},
		{
			name:        "negative env omits dimensions",
			envSet:      true,
			envVal:      "-1",
			cfg:         nil,
			wantDimKey:  false,
			responseDim: 4,
		},
		{
			name:        "non-numeric env omits dimensions",
			envSet:      true,
			envVal:      "abc",
			cfg:         nil,
			wantDimKey:  false,
			responseDim: 4,
		},
	}

	for _, drv := range drivers {
		t.Run(drv.name, func(t *testing.T) {
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					if tc.envSet {
						t.Setenv("RAGFLOW_EMBEDDING_DIMENSION", tc.envVal)
					} else {
						unsetEmbeddingDimensionEnv(t)
					}

					vec := make([]float64, tc.responseDim)
					for i := 0; i < tc.responseDim; i++ {
						vec[i] = float64(i) * 0.001
					}

					var capturedBody map[string]interface{}
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						if r.Method != http.MethodPost {
							t.Errorf("method = %s, want POST", r.Method)
						}
						if r.URL.Path != drv.path {
							t.Errorf("path = %s, want %s", r.URL.Path, drv.path)
						}
						if err := json.NewDecoder(r.Body).Decode(&capturedBody); err != nil {
							t.Errorf("decode request body: %v", err)
							http.Error(w, "bad request", http.StatusBadRequest)
							return
						}
						w.Header().Set("Content-Type", "application/json")
						if drv.isTEI {
							_ = json.NewEncoder(w).Encode([][]float64{vec})
							return
						}
						resp := openaiEmbeddingResponse{
							ID:     "emb-1",
							Object: "list",
							Model:  "test-embedding",
							Data: []openaiEmbeddingData{
								{
									Object:    "embedding",
									Index:     0,
									Embedding: vec,
								},
							},
							Usage: openaiUsage{
								PromptTokens: 2,
								TotalTokens:  2,
							},
						}
						_ = json.NewEncoder(w).Encode(resp)
					}))
					defer srv.Close()

					modelName := "test-embedding"
					apiKey := "test-key"
					driver := drv.newDriver(srv.URL)
					got, err := driver.Embed(
						t.Context(),
						&modelName,
						EmbedRequest{Texts: []string{"hello world"}},
						&APIConfig{ApiKey: &apiKey},
						tc.cfg,
						nil,
					)
					if err != nil {
						t.Fatalf("Embed failed: %v", err)
					}

					rawDim, hasDim := capturedBody["dimensions"]
					if hasDim != tc.wantDimKey {
						t.Fatalf("request body has dimensions=%v (val=%v), want hasDim=%v", hasDim, rawDim, tc.wantDimKey)
					}
					if tc.wantDimKey {
						gotDim, ok := rawDim.(float64)
						if !ok || int(gotDim) != tc.wantDim {
							t.Fatalf("request body dimensions = %v (%T), want %d", rawDim, rawDim, tc.wantDim)
						}
					}

					if len(got) != 1 {
						t.Fatalf("len(embeddings) = %d, want 1", len(got))
					}
					if len(got[0].Embedding) != tc.responseDim {
						t.Fatalf("len(embedding[0]) = %d, want %d", len(got[0].Embedding), tc.responseDim)
					}
				})
			}
		})
	}
}
