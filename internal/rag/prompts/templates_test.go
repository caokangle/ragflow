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

package prompts

import (
	"strings"
	"testing"
)

// TestEmbeddedLoaderCanonicalTemplates checks that templates are available
// without source files in the working directory and have whitespace trimmed.
func TestEmbeddedLoaderCanonicalTemplates(t *testing.T) {
	t.Chdir(t.TempDir())
	names := []string{
		"citation_prompt",
		"ask_summary",
		"keyword_prompt",
		"cross_languages_sys_prompt",
		"cross_languages_user_prompt",
		"meta_filter",
		"related_question",
		"vision_llm_describe_prompt",
		"vision_llm_figure_describe_prompt",
	}
	for _, name := range names {
		got, err := (EmbeddedPromptLoader{}).Load(name)
		if err != nil {
			t.Fatalf("Load(%q): %v", name, err)
		}
		if got == "" {
			t.Errorf("Load(%q) returned an empty template", name)
		}
		if strings.TrimSpace(got) != got {
			t.Errorf("Load(%q) returned surrounding whitespace", name)
		}
	}
}

// TestEmbeddedLoaderMissingName reports an error for templates we do not embed,
// so the caller's fallback engages exactly like load_prompt's FileNotFoundError.
func TestEmbeddedLoaderMissingName(t *testing.T) {
	if _, err := (EmbeddedPromptLoader{}).Load("no_such_template"); err == nil {
		t.Fatal("Load(no_such_template) succeeded, want error")
	}
}

func TestVisionLLMFigureDescribePromptContract(t *testing.T) {
	t.Chdir(t.TempDir())
	got, err := (EmbeddedPromptLoader{}).Load("vision_llm_figure_describe_prompt")
	if err != nil {
		t.Fatalf("Load(vision_llm_figure_describe_prompt): %v", err)
	}

	requiredSnippets := []string{
		"Write all descriptions and field values in {{ language }}.",
		"bar charts",
		"line graphs",
		"pie charts",
		"scatter plots",
		"data tables",
		"flowcharts",
		"technical schematics",
		"equipment layout diagrams",
		"network diagrams",
		"floorplans",
		"UI screenshots",
		"When in doubt, use MODE 2.",
		"- Visual Elements / Layout:",
		"left-to-right, top-to-bottom",
		"color",
		"shape",
		"icon or symbol",
		"relative spatial position",
		"connections, arrows, lines, pipes",
		"verbatim in their original language",
	}
	for _, want := range requiredSnippets {
		if !strings.Contains(got, want) {
			t.Errorf("vision_llm_figure_describe_prompt missing required guidance %q", want)
		}
	}

	forbiddenSnippets := []string{
		"Do NOT describe the figure as a chart, diagram, process, phase, or sequence",
		"Do NOT interpret intent, behavior, workflows, gameplay rules, or processes.",
	}
	for _, banned := range forbiddenSnippets {
		if strings.Contains(got, banned) {
			t.Errorf("vision_llm_figure_describe_prompt still contains obsolete ban %q", banned)
		}
	}
}
