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

package service

import (
	"strings"
	"testing"
)

func TestAgenticOnDeltaKeepsSingleThinkBlockAcrossEmptyDeltas(t *testing.T) {
	var emitted []AsyncChatResult
	var reasoning strings.Builder
	onDelta, closeThinking := newAgenticOnDelta(func(r AsyncChatResult) bool {
		emitted = append(emitted, r)
		return true
	}, &reasoning)

	onDelta("", "Checking doc A.")
	onDelta("", "") // tool-call-only chunk between ReAct rounds
	onDelta("", "Checking doc B.")
	onDelta("", "")
	onDelta("Final answer.", "")
	closeThinking()

	want := []AsyncChatResult{
		{StartToThink: true},
		{Reasoning: "Checking doc A."},
		{Reasoning: "Checking doc B."},
		{EndToThink: true},
		{Answer: "Final answer."},
	}
	if len(emitted) != len(want) {
		t.Fatalf("emitted %d chunks, want %d: %+v", len(emitted), len(want), emitted)
	}
	for i := range want {
		if emitted[i].StartToThink != want[i].StartToThink ||
			emitted[i].EndToThink != want[i].EndToThink ||
			emitted[i].Reasoning != want[i].Reasoning ||
			emitted[i].Answer != want[i].Answer {
			t.Errorf("emitted[%d] = %+v, want %+v", i, emitted[i], want[i])
		}
	}
	if reasoning.String() != "Checking doc A.Checking doc B." {
		t.Errorf("reasoning = %q", reasoning.String())
	}
}

func TestAgenticOnDeltaCloseThinkingEndsUnclosedBlock(t *testing.T) {
	var emitted []AsyncChatResult
	var reasoning strings.Builder
	onDelta, closeThinking := newAgenticOnDelta(func(r AsyncChatResult) bool {
		emitted = append(emitted, r)
		return true
	}, &reasoning)

	onDelta("", "Partial thought")
	onDelta("", "")
	closeThinking()
	closeThinking()

	if len(emitted) != 3 || !emitted[0].StartToThink || emitted[1].Reasoning != "Partial thought" || !emitted[2].EndToThink {
		t.Fatalf("unexpected emitted sequence: %+v", emitted)
	}
}

func TestConvertMessagesToEinoStripsAssistantHistoryCitations(t *testing.T) {
	turn1User := "请检查 [ID:0] 与 REF1"
	turn1Assistant := "参见 [2024] 文档，REF1 和 REF2 位于 H2 [ID:0][ID:1]、[ID:0-2] ##0$$ (ID:3) 【ID:4】。"
	turn2User := "请指出主图位置"

	messages := []map[string]interface{}{
		{"role": "user", "content": turn1User},
		{"role": "assistant", "content": turn1Assistant},
		{"role": "user", "content": turn2User},
	}

	got, err := (&ChatPipelineService{}).convertMessagesToEino(t.Context(), "chat", messages)
	if err != nil {
		t.Fatalf("convertMessagesToEino failed: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("len(got) = %d, want 3", len(got))
	}
	if got[0].Content != turn1User {
		t.Errorf("user turn 1 modified: got %q, want %q", got[0].Content, turn1User)
	}
	wantAssistant := "参见 [2024] 文档，REF1 和 REF2 位于 H2、。"
	if got[1].Content != wantAssistant {
		t.Errorf("assistant turn 1 = %q, want %q", got[1].Content, wantAssistant)
	}
	if got[2].Content != turn2User {
		t.Errorf("user turn 2 modified: got %q, want %q", got[2].Content, turn2User)
	}
	if messages[0]["content"] != turn1User || messages[1]["content"] != turn1Assistant || messages[2]["content"] != turn2User {
		t.Errorf("convertMessagesToEino mutated caller messages slice: %+v", messages)
	}
}
