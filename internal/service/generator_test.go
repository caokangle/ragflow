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
	"context"
	"strings"
	"testing"

	"ragflow/internal/common"
	modelModule "ragflow/internal/entity/models"
)

// TestAppendKeywordsSeparatesQuestionFromKeywords pins the delimiter used when
// keyword extraction output is appended to the retrieval question. The
// delimiter matters because without it the question's last token merges with
// the first keyword during tokenization.
func TestAppendKeywordsSeparatesQuestionFromKeywords(t *testing.T) {
	if got := AppendKeywords("什么是RAG", "RAG,检索,增强"); got != "什么是RAG,RAG,检索,增强" {
		t.Fatalf("AppendKeywords = %q", got)
	}
	if got := AppendKeywords("how do I reset my password", "password,reset"); got != "how do I reset my password,password,reset" {
		t.Fatalf("AppendKeywords = %q", got)
	}
}

// TestAppendKeywordsEmptyKeepsQuestion guards against a dangling delimiter when
// keyword extraction yields nothing (LLM error or empty reply).
func TestAppendKeywordsEmptyKeepsQuestion(t *testing.T) {
	if got := AppendKeywords("what is rag", ""); got != "what is rag" {
		t.Fatalf("AppendKeywords with empty keywords = %q, want the question unchanged", got)
	}
	if got := AppendKeywords("", "rag"); got != ",rag" {
		t.Fatalf("AppendKeywords with empty question = %q", got)
	}
}

// TestKeywordDelimiterIsComma keeps every Go callsite on the same delimiter;
// the value is asserted here so a drift shows up as a single failing test
// rather than three divergent concatenations.
func TestKeywordDelimiterIsComma(t *testing.T) {
	if KeywordDelimiter != "," {
		t.Fatalf("KeywordDelimiter = %q, want %q", KeywordDelimiter, ",")
	}
}

type chatSpyDriver struct {
	modelModule.ModelDriver
	captured []modelModule.Message
	reply    string
}

func (d *chatSpyDriver) ChatWithMessages(_ context.Context, _ string, messages []modelModule.Message, _ *modelModule.APIConfig, _ *modelModule.ChatConfig, _ *common.ModelUsage) (*modelModule.ChatResponse, error) {
	d.captured = append([]modelModule.Message(nil), messages...)
	ans := d.reply
	return &modelModule.ChatResponse{Answer: &ans}, nil
}

func TestFullQuestionStripsAssistantHistoryCitations(t *testing.T) {
	spy := &chatSpyDriver{reply: "U9 和 REF1 在 Plain 图中的位置是什么？"}
	modelName := "spy-chat"
	chatModel := modelModule.NewChatModel(spy, &modelName, nil)

	turn1User := "请解释 [ID:0] 与 REF1 的含义"
	turn1Assistant := "2024 版 [2024] 中 H2 [ID:0][ID:1]、K4 [ID:0-2] 与 REF1、REF2 相关 ##0$$ (ID:3) 【ID:4】。"
	turn2User := "那它们在主图中的位置呢？"

	messages := []map[string]interface{}{
		{"role": "user", "content": turn1User},
		{"role": "assistant", "content": turn1Assistant},
		{"role": "user", "content": turn2User},
	}

	got, err := FullQuestion(t.Context(), chatModel, messages, "")
	if err != nil {
		t.Fatalf("FullQuestion failed: %v", err)
	}
	if got != spy.reply {
		t.Fatalf("FullQuestion = %q, want %q", got, spy.reply)
	}
	if len(spy.captured) == 0 {
		t.Fatal("expected ChatWithMessages to be called")
	}
	systemPrompt, _ := spy.captured[0].Content.(string)

	wantAssistantLine := "ASSISTANT: 2024 版 [2024] 中 H2、K4 与 REF1、REF2 相关。"
	if !strings.Contains(systemPrompt, wantAssistantLine) {
		t.Errorf("system prompt missing cleaned assistant line %q:\n%s", wantAssistantLine, systemPrompt)
	}
	for _, forbidden := range []string{"[ID:1]", "[ID:0-2]", "##0$$", "(ID:3)", "【ID:4】"} {
		if strings.Contains(systemPrompt, forbidden) {
			t.Errorf("system prompt leaked historical citation %q:\n%s", forbidden, systemPrompt)
		}
	}
	wantUserLine := "USER: " + turn1User
	if !strings.Contains(systemPrompt, wantUserLine) {
		t.Errorf("user message must remain untouched, missing %q:\n%s", wantUserLine, systemPrompt)
	}
	if messages[0]["content"] != turn1User || messages[1]["content"] != turn1Assistant || messages[2]["content"] != turn2User {
		t.Errorf("FullQuestion mutated caller messages slice: %+v", messages)
	}
}
