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
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/glebarez/sqlite"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
	"gorm.io/gorm"

	"ragflow/internal/common"
	"ragflow/internal/dao"
	"ragflow/internal/entity"
	"ragflow/internal/tokenizer"
)

type recordedStreamFrame struct {
	answer       string
	reasoning    string
	startToThink bool
	endToThink   bool
}

func runStreamDeltaSequence(
	t *testing.T,
	frames []struct{ answer, reason *string },
) (*ThinkStreamState, []recordedStreamFrame) {
	t.Helper()
	ctx := t.Context()
	thinkState := &ThinkStreamState{}
	var fullAnswer string
	var emitted []recordedStreamFrame

	sendText := func(text string) bool {
		emitted = append(emitted, recordedStreamFrame{answer: text})
		return true
	}
	sendMarker := func(startToThink, endToThink bool) bool {
		emitted = append(emitted, recordedStreamFrame{startToThink: startToThink, endToThink: endToThink})
		return true
	}

	for i, f := range frames {
		if err := processChatStreamDelta(ctx, thinkState, &fullAnswer, f.answer, f.reason, sendText, sendMarker); err != nil {
			t.Fatalf("frame %d: processChatStreamDelta failed: %v", i, err)
		}
	}

	// Mirror AsyncChat / AsyncChatSolo end-of-stream tail flush order.
	hadThinkClose := false
	for _, d := range FlushRemaining(thinkState) {
		if d.Kind == ThinkDeltaMarker && d.Value == "</think>" {
			hadThinkClose = true
			sendMarker(false, true)
		} else if d.Kind == ThinkDeltaText && d.Value != "" {
			sendText(d.Value)
		}
	}
	if !hadThinkClose && thinkState.ExitReasoning() {
		sendMarker(false, true)
	}
	return thinkState, emitted
}

// buildPathA115Frames constructs the exact 115-frame DeepSeek streaming shape
// observed on 96:8317 (57 reasoning frames = 1846 runes, 56 content frames =
// 885 runes, 1 trailing 2-char whitespace reasoning frame "\n\n", plus [DONE]).
func buildPathA115Frames() (reasonFrames []string, contentFrames []string, wantReasoning string, wantContent string) {
	// 57 reasoning frames totaling 1,846 chars (56 * 32 + 54 = 1846).
	reasonFrames = make([]string, 0, 57)
	for i := 0; i < 56; i++ {
		chunk := fmt.Sprintf("推理步骤%02d：核对文档条目与数值关系并验证边界。", i+1) // 23 runes + pad below
		for utf8.RuneCountInString(chunk) < 32 {
			chunk += "。"
		}
		reasonFrames = append(reasonFrames, chunk)
	}
	tailReason := "最终核对完成，准备输出结构化结论与参考依据，确保无遗漏。"
	for utf8.RuneCountInString(tailReason) < 54 {
		tailReason += "。"
	}
	reasonFrames = append(reasonFrames, tailReason)

	// 56 content frames totaling 885 chars (55 * 16 + 5 = 885).
	contentFrames = make([]string, 0, 56)
	for i := 0; i < 55; i++ {
		chunk := fmt.Sprintf("第%02d条完整正文回答内容结论。", i+1) // 15 runes + pad to 16
		for utf8.RuneCountInString(chunk) < 16 {
			chunk += "！"
		}
		contentFrames = append(contentFrames, chunk)
	}
	contentFrames = append(contentFrames, "完结收尾。") // 5 runes

	wantReasoning = strings.Join(reasonFrames, "")
	wantContent = strings.Join(contentFrames, "")
	return reasonFrames, contentFrames, wantReasoning, wantContent
}

func setupOpenAICompatStreamTestDB(t *testing.T, baseURL string) *gorm.DB {
	t.Helper()
	db, err := gorm.Open(sqlite.Open(":memory:"), &gorm.Config{TranslateError: true})
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	if err := db.AutoMigrate(
		&entity.Tenant{},
		&entity.UserTenant{},
		&entity.TenantModelProvider{},
		&entity.TenantModelInstance{},
		&entity.TenantModel{},
		&entity.Knowledgebase{},
	); err != nil {
		t.Fatalf("migrate tables: %v", err)
	}

	origDB := dao.DB
	dao.DB = db
	t.Cleanup(func() { dao.DB = origDB })

	status := string(entity.StatusValid)
	activeStatus := "1"
	instanceExtra, err := json.Marshal(map[string]string{"base_url": baseURL})
	if err != nil {
		t.Fatalf("marshal instance extra: %v", err)
	}
	rows := []interface{}{
		&entity.Tenant{ID: "tenant-1", Status: &status},
		&entity.UserTenant{ID: "user-tenant-1", UserID: "user-1", TenantID: "tenant-1", Role: "owner", InvitedBy: "user-1", Status: &activeStatus, LLMID: "deepseek-flash@OpenAI-API-Compatible"},
		&entity.TenantModelProvider{ID: "provider-openai", UserID: "user-1", TenantID: "tenant-1", ProviderName: "OpenAI-API-Compatible"},
		&entity.TenantModelInstance{ID: "instance-openai", ProviderID: "provider-openai", InstanceName: "default", APIKey: "sk-test", Status: "active", Extra: string(instanceExtra)},
		&entity.TenantModel{ID: "model-deepseek", ProviderID: "provider-openai", InstanceID: "instance-openai", ModelName: "deepseek-flash", ModelType: int(entity.ModelTypeChat), Status: "active", Extra: `{}`},
		&entity.Knowledgebase{ID: "kb-1", TenantID: "tenant-1", CreatedBy: "user-1", Name: "Knowledge"},
	}
	for _, row := range rows {
		if err := db.Create(row).Error; err != nil {
			t.Fatalf("seed %T: %v", row, err)
		}
	}
	return db
}

func writeOpenAISSEChunk(t *testing.T, w http.ResponseWriter, delta map[string]interface{}, finishReason interface{}, usage map[string]interface{}) {
	t.Helper()
	payload := map[string]interface{}{
		"id":      "chatcmpl-path-a",
		"object":  "chat.completion.chunk",
		"created": 1700000000,
		"model":   "deepseek-flash",
		"choices": []map[string]interface{}{{
			"index":         0,
			"delta":         delta,
			"finish_reason": finishReason,
		}},
	}
	if usage != nil {
		payload["usage"] = usage
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal SSE chunk: %v", err)
	}
	_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
}

func TestAsyncChat_PathA115FrameTrailingWhitespaceReasoningReplay(t *testing.T) {
	reasonFrames, contentFrames, wantReasoning, wantContent := buildPathA115Frames()
	if got := utf8.RuneCountInString(wantReasoning); got != 1846 {
		t.Fatalf("fixture reasoning runes = %d, want 1846", got)
	}
	if got := utf8.RuneCountInString(wantContent); got != 885 {
		t.Fatalf("fixture content runes = %d, want 885", got)
	}

	t.Run("direct 115-frame delta replay preserves 885-char answer with single think block", func(t *testing.T) {
		frames := make([]struct{ answer, reason *string }, 0, 115)
		for _, r := range reasonFrames {
			frames = append(frames, struct{ answer, reason *string }{reason: strPtr(r)})
		}
		for _, c := range contentFrames {
			frames = append(frames, struct{ answer, reason *string }{answer: strPtr(c)})
		}
		// Frame #114: 2-char whitespace-only trailing reasoning_content.
		frames = append(frames, struct{ answer, reason *string }{reason: strPtr("\n\n")})
		// Frame #115: [DONE] sentinel.
		frames = append(frames, struct{ answer, reason *string }{answer: strPtr("[DONE]")})

		if len(frames) != 115 {
			t.Fatalf("frame count = %d, want 115", len(frames))
		}

		thinkState, emitted := runStreamDeltaSequence(t, frames)

		startCount, endCount := 0, 0
		for _, ev := range emitted {
			if ev.startToThink {
				startCount++
			}
			if ev.endToThink {
				endCount++
			}
		}
		if startCount != 1 || endCount != 1 {
			t.Fatalf("think markers = (start=%d, end=%d), want (1, 1)", startCount, endCount)
		}

		gotVisible := thinkState.VisibleAnswer()
		if gotVisible != wantContent {
			t.Fatalf("VisibleAnswer() runes=%d, want %d", utf8.RuneCountInString(gotVisible), utf8.RuneCountInString(wantContent))
		}
		if tok := tokenizer.NumTokensFromString(gotVisible); tok <= 0 {
			t.Fatalf("CompletionTokens = %d, want > 0", tok)
		}
	})

	t.Run("end-to-end AsyncChatSolo SSE 115-frame replay", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			for _, rf := range reasonFrames {
				writeOpenAISSEChunk(t, w, map[string]interface{}{"reasoning_content": rf}, nil, nil)
			}
			for _, cf := range contentFrames {
				writeOpenAISSEChunk(t, w, map[string]interface{}{"content": cf}, nil, nil)
			}
			// Frame #114: trailing 2-char whitespace reasoning_content.
			writeOpenAISSEChunk(t, w, map[string]interface{}{"reasoning_content": "\n\n"}, nil, nil)
			// Frame #115: stop + usage, then [DONE].
			writeOpenAISSEChunk(t, w, map[string]interface{}{}, "stop", map[string]interface{}{
				"prompt_tokens":     3000,
				"completion_tokens": 512,
				"total_tokens":      3512,
			})
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		}))
		defer srv.Close()

		setupOpenAICompatStreamTestDB(t, srv.URL)
		chat := dialForTest("deepseek-flash@OpenAI-API-Compatible")
		chat.KBIDs = nil
		ctx := serviceTestContext(t, "user-1", "tenant-1")

		results, err := NewChatPipelineService().AsyncChatSolo(ctx, chat,
			[]map[string]interface{}{{"role": "user", "content": "请总结关键要点"}}, true, nil)
		if err != nil {
			t.Fatalf("AsyncChatSolo error: %v", err)
		}

		startCount, endCount := 0, 0
		var final AsyncChatResult
		for res := range results {
			if res.StartToThink {
				startCount++
			}
			if res.EndToThink {
				endCount++
			}
			if res.Final {
				final = res
			}
		}
		if startCount != 1 || endCount != 1 {
			t.Fatalf("AsyncChatSolo think markers = (start=%d, end=%d), want (1, 1)", startCount, endCount)
		}
		if !final.Final {
			t.Fatal("AsyncChatSolo did not emit a final result")
		}
		if final.Answer != wantContent {
			t.Fatalf("AsyncChatSolo final.Answer runes=%d, want %d", utf8.RuneCountInString(final.Answer), utf8.RuneCountInString(wantContent))
		}
		if tok := tokenizer.NumTokensFromString(final.Answer); tok <= 0 {
			t.Fatalf("CompletionTokens = %d, want > 0", tok)
		}
	})

	t.Run("end-to-end AsyncChat KB path SSE 115-frame replay", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			for _, rf := range reasonFrames {
				writeOpenAISSEChunk(t, w, map[string]interface{}{"reasoning_content": rf}, nil, nil)
			}
			for _, cf := range contentFrames {
				writeOpenAISSEChunk(t, w, map[string]interface{}{"content": cf}, nil, nil)
			}
			writeOpenAISSEChunk(t, w, map[string]interface{}{"reasoning_content": "\n\n"}, nil, nil)
			writeOpenAISSEChunk(t, w, map[string]interface{}{}, "stop", map[string]interface{}{
				"prompt_tokens":     3000,
				"completion_tokens": 512,
				"total_tokens":      3512,
			})
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		}))
		defer srv.Close()

		setupOpenAICompatStreamTestDB(t, srv.URL)
		chat := dialForTest("deepseek-flash@OpenAI-API-Compatible")
		chat.KBIDs = entity.JSONSlice{"kb-1"}
		chat.PromptConfig["system"] = "Answer using {knowledge}"
		chat.PromptConfig["empty_response"] = ""
		ctx := serviceTestContext(t, "user-1", "tenant-1")

		results, err := NewChatPipelineService().AsyncChat(ctx, chat,
			[]map[string]interface{}{{"role": "user", "content": "请总结关键要点"}}, true,
			map[string]interface{}{"quote": false})
		if err != nil {
			t.Fatalf("AsyncChat error: %v", err)
		}

		startCount, endCount := 0, 0
		var final AsyncChatResult
		for res := range results {
			if res.StartToThink {
				startCount++
			}
			if res.EndToThink {
				endCount++
			}
			if res.Final {
				final = res
			}
		}
		if startCount != 1 || endCount != 1 {
			t.Fatalf("AsyncChat think markers = (start=%d, end=%d), want (1, 1)", startCount, endCount)
		}
		if !final.Final {
			t.Fatal("AsyncChat did not emit a final result")
		}
		if final.Answer != wantContent {
			t.Fatalf("AsyncChat final.Answer runes=%d, want %d", utf8.RuneCountInString(final.Answer), utf8.RuneCountInString(wantContent))
		}
		if tok := tokenizer.NumTokensFromString(final.Answer); tok <= 0 {
			t.Fatalf("CompletionTokens = %d, want > 0", tok)
		}
	})
}

func TestOnDelta_InterleavedNonWhitespaceReasoningFlushesAnswerTailBeforeStartToThink(t *testing.T) {
	t.Run("late reasoning after short answer tail flushes answer before second StartToThink", func(t *testing.T) {
		frames := []struct{ answer, reason *string }{
			{reason: strPtr("first thought")},
			{answer: strPtr("short answer tail")}, // < 16 tokens: remains in answerBuffer
			{reason: strPtr("late")},              // non-whitespace reasoning after content
		}

		thinkState, emitted := runStreamDeltaSequence(t, frames)

		wantSequence := []recordedStreamFrame{
			{startToThink: true},
			{answer: "first thought"},
			{endToThink: true},
			{answer: "short answer tail"}, // MUST flush before second StartToThink
			{startToThink: true},
			{answer: "late"}, // MUST flush before second EndToThink
			{endToThink: true},
		}
		if len(emitted) != len(wantSequence) {
			t.Fatalf("emitted len=%d %+v, want len=%d %+v", len(emitted), emitted, len(wantSequence), wantSequence)
		}
		for i := range wantSequence {
			if emitted[i] != wantSequence[i] {
				t.Fatalf("emitted[%d] = %+v, want %+v (full=%+v)", i, emitted[i], wantSequence[i], emitted)
			}
		}
		if got := thinkState.VisibleAnswer(); got != "short answer tail" {
			t.Fatalf("VisibleAnswer() = %q, want %q", got, "short answer tail")
		}
	})

	t.Run("content resuming after late reasoning keeps both content segments", func(t *testing.T) {
		frames := []struct{ answer, reason *string }{
			{reason: strPtr("r1")},
			{answer: strPtr("part1 ")},
			{reason: strPtr("late")},
			{answer: strPtr("part2")},
		}
		thinkState, _ := runStreamDeltaSequence(t, frames)
		if got := thinkState.VisibleAnswer(); got != "part1 part2" {
			t.Fatalf("VisibleAnswer() = %q, want %q", got, "part1 part2")
		}
	})
}

func TestOnDelta_SingleFrameCombinedReasoningAndContent(t *testing.T) {
	t.Run("initial transition frame carrying both reasoning and content", func(t *testing.T) {
		frames := []struct{ answer, reason *string }{
			{reason: strPtr("r1 ")},
			{reason: strPtr("r2"), answer: strPtr("hello ")},
			{answer: strPtr("world")},
		}
		thinkState, emitted := runStreamDeltaSequence(t, frames)

		want := []recordedStreamFrame{
			{startToThink: true},
			{answer: "r1 r2"},
			{endToThink: true},
			{answer: "hello world"},
		}
		if len(emitted) != len(want) {
			t.Fatalf("emitted = %+v, want %+v", emitted, want)
		}
		for i := range want {
			if emitted[i] != want[i] {
				t.Fatalf("emitted[%d] = %+v, want %+v", i, emitted[i], want[i])
			}
		}
		if got := thinkState.VisibleAnswer(); got != "hello world" {
			t.Fatalf("VisibleAnswer() = %q, want %q", got, "hello world")
		}
	})

	t.Run("mid-stream interleaved frame carrying non-whitespace reasoning and content", func(t *testing.T) {
		frames := []struct{ answer, reason *string }{
			{reason: strPtr("r1")},
			{answer: strPtr("part1 ")},
			{reason: strPtr("mid"), answer: strPtr("part2")},
		}
		thinkState, emitted := runStreamDeltaSequence(t, frames)

		want := []recordedStreamFrame{
			{startToThink: true},
			{answer: "r1"},
			{endToThink: true},
			{answer: "part1 "},
			{startToThink: true},
			{answer: "mid"},
			{endToThink: true},
			{answer: "part2"},
		}
		if len(emitted) != len(want) {
			t.Fatalf("emitted = %+v, want %+v", emitted, want)
		}
		for i := range want {
			if emitted[i] != want[i] {
				t.Fatalf("emitted[%d] = %+v, want %+v", i, emitted[i], want[i])
			}
		}
		if got := thinkState.VisibleAnswer(); got != "part1 part2" {
			t.Fatalf("VisibleAnswer() = %q, want %q", got, "part1 part2")
		}
	})

	t.Run("mid-stream frame with whitespace reasoning and content ignores whitespace reasoning", func(t *testing.T) {
		frames := []struct{ answer, reason *string }{
			{reason: strPtr("r1")},
			{answer: strPtr("part1 ")},
			{reason: strPtr("  "), answer: strPtr("part2")},
		}
		thinkState, emitted := runStreamDeltaSequence(t, frames)

		startCount, endCount := 0, 0
		for _, ev := range emitted {
			if ev.startToThink {
				startCount++
			}
			if ev.endToThink {
				endCount++
			}
		}
		if startCount != 1 || endCount != 1 {
			t.Fatalf("think markers = (start=%d, end=%d), want (1, 1); emitted=%+v", startCount, endCount, emitted)
		}
		if got := thinkState.VisibleAnswer(); got != "part1 part2" {
			t.Fatalf("VisibleAnswer() = %q, want %q", got, "part1 part2")
		}
	})
}

func TestAsyncChat_PureThinkingStreamLogsSanitizedWarningAndKeepsEmptyAnswer(t *testing.T) {
	origLogger := common.Logger
	t.Cleanup(func() { common.Logger = origLogger })
	obsCore, logs := observer.New(zapcore.WarnLevel)
	common.Logger = zap.New(obsCore)

	secretReasoning := "sensitive internal reasoning only"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		writeOpenAISSEChunk(t, w, map[string]interface{}{"reasoning_content": secretReasoning}, nil, nil)
		writeOpenAISSEChunk(t, w, map[string]interface{}{"reasoning_content": "\n"}, nil, nil)
		writeOpenAISSEChunk(t, w, map[string]interface{}{"reasoning_content": "\n"}, nil, nil)
		writeOpenAISSEChunk(t, w, map[string]interface{}{}, "stop", nil)
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	setupOpenAICompatStreamTestDB(t, srv.URL)
	chat := dialForTest("deepseek-flash@OpenAI-API-Compatible")
	chat.ID = "chat-pure-think"
	chat.KBIDs = entity.JSONSlice{"kb-1"}
	chat.PromptConfig["system"] = "Answer using {knowledge}"
	chat.PromptConfig["empty_response"] = ""
	ctx := serviceTestContext(t, "user-1", "tenant-1")

	results, err := NewChatPipelineService().AsyncChat(ctx, chat,
		[]map[string]interface{}{{"role": "user", "content": "问题"}}, true,
		map[string]interface{}{"quote": false})
	if err != nil {
		t.Fatalf("AsyncChat error: %v", err)
	}

	startCount, endCount := 0, 0
	var final AsyncChatResult
	for res := range results {
		if res.StartToThink {
			startCount++
		}
		if res.EndToThink {
			endCount++
		}
		if res.Final {
			final = res
		}
	}
	if startCount != 1 || endCount != 1 {
		t.Fatalf("think markers = (start=%d, end=%d), want (1, 1)", startCount, endCount)
	}
	if !final.Final || final.Answer != "" {
		t.Fatalf("final = %+v, want Final=true and empty Answer for pure-thinking stream", final)
	}

	entries := logs.FilterMessage("AsyncChat: empty visible answer after non-empty stream").All()
	if len(entries) != 1 {
		t.Fatalf("expected 1 sanitized empty-answer warning, got %d", len(entries))
	}
	fields := entries[0].ContextMap()
	if got, _ := fields["chat_id"].(string); got != "chat-pure-think" {
		t.Fatalf("chat_id = %#v, want chat-pure-think", fields["chat_id"])
	}
	if got, _ := fields["llm_id"].(string); got != "deepseek-flash@OpenAI-API-Compatible" {
		t.Fatalf("llm_id = %#v, want deepseek-flash@OpenAI-API-Compatible", fields["llm_id"])
	}
	if got, ok := fields["full_text_bytes"].(int64); !ok || got <= 0 {
		t.Fatalf("full_text_bytes = %#v, want > 0", fields["full_text_bytes"])
	}
	if got, ok := fields["answer_text_bytes"].(int64); !ok || got != 0 {
		t.Fatalf("answer_text_bytes = %#v, want 0", fields["answer_text_bytes"])
	}
	if got, ok := fields["has_content"].(bool); !ok || got {
		t.Fatalf("has_content = %#v, want false", fields["has_content"])
	}
	for k, v := range fields {
		if s, ok := v.(string); ok && strings.Contains(s, secretReasoning) {
			t.Fatalf("warning field %q leaked reasoning text", k)
		}
	}
}

func TestOnDelta_StandardMonotonicAndEmbeddedLiteralThinkTags(t *testing.T) {
	t.Run("standard monotonic reasoning then content", func(t *testing.T) {
		frames := []struct{ answer, reason *string }{
			{reason: strPtr("reasoning step 1 ")},
			{reason: strPtr("reasoning step 2")},
			{answer: strPtr("final visible ")},
			{answer: strPtr("answer")},
		}
		thinkState, emitted := runStreamDeltaSequence(t, frames)
		startCount, endCount := 0, 0
		for _, ev := range emitted {
			if ev.startToThink {
				startCount++
			}
			if ev.endToThink {
				endCount++
			}
		}
		if startCount != 1 || endCount != 1 {
			t.Fatalf("think markers = (start=%d, end=%d), want (1, 1)", startCount, endCount)
		}
		if got := thinkState.VisibleAnswer(); got != "final visible answer" {
			t.Fatalf("VisibleAnswer() = %q, want %q", got, "final visible answer")
		}
	})

	t.Run("content with embedded literal think tags strips think portion", func(t *testing.T) {
		frames := []struct{ answer, reason *string }{
			{answer: strPtr("<think>literal ")},
			{answer: strPtr("reasoning</think>")},
			{answer: strPtr("正文内容")},
		}
		thinkState, _ := runStreamDeltaSequence(t, frames)
		if got := thinkState.VisibleAnswer(); got != "正文内容" {
			t.Fatalf("VisibleAnswer() = %q, want %q", got, "正文内容")
		}
	})
}

func TestOnToolDelta_PersistsInThinkAndPopulatesVisibleAnswer(t *testing.T) {
	ctx := t.Context()
	thinkState := &ThinkStreamState{}
	toolInThink := false
	var fullAnswer string
	var emitted []AsyncChatResult
	send := func(res AsyncChatResult) bool {
		emitted = append(emitted, res)
		return true
	}

	deltas := []string{
		"<think>",
		"tool thought 1 ",
		"tool thought 2",
		"</think>",
		"answer part 1 ",
		"answer part 2",
		// Simulate a trailing think block after content on a later tool round.
		"<think>",
		"  ",
		"</think>",
	}
	for i, text := range deltas {
		if err := processToolStreamDelta(ctx, thinkState, &toolInThink, &fullAnswer, strPtr(text), send); err != nil {
			t.Fatalf("delta %d (%q) failed: %v", i, text, err)
		}
	}

	if toolInThink {
		t.Fatal("toolInThink should be false after closing </think>")
	}
	if remaining := FlushRemaining(thinkState); len(remaining) != 0 {
		t.Fatalf("FlushRemaining should be empty for direct-stream tool path, got %+v", remaining)
	}

	// Verify inThink persisted across consecutive reasoning frames.
	var gotReasoning, gotAnswer strings.Builder
	startCount, endCount := 0, 0
	for _, ev := range emitted {
		if ev.StartToThink {
			startCount++
		}
		if ev.EndToThink {
			endCount++
		}
		gotReasoning.WriteString(ev.Reasoning)
		gotAnswer.WriteString(ev.Answer)
	}
	if startCount != 2 || endCount != 2 {
		t.Fatalf("markers = (start=%d, end=%d), want (2, 2)", startCount, endCount)
	}
	if gotReasoning.String() != "tool thought 1 tool thought 2  " {
		t.Fatalf("routed Reasoning = %q, want %q", gotReasoning.String(), "tool thought 1 tool thought 2  ")
	}
	if gotAnswer.String() != "answer part 1 answer part 2" {
		t.Fatalf("routed Answer = %q, want %q", gotAnswer.String(), "answer part 1 answer part 2")
	}
	if got := thinkState.VisibleAnswer(); got != "answer part 1 answer part 2" {
		t.Fatalf("thinkState.VisibleAnswer() = %q, want %q", got, "answer part 1 answer part 2")
	}
}
