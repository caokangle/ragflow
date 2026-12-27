package task

import (
	"context"
	"testing"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	"ragflow/internal/dao"
	"ragflow/internal/entity"
	"ragflow/internal/entity/models"
	kc "ragflow/internal/ingestion/component/knowledge_compiler/common"
)

func TestResolveCompilerContextLength_CatalogPrioritySmallModelAndCap(t *testing.T) {
	db, err := gorm.Open(sqlite.Open(":memory:"), &gorm.Config{})
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	if err := db.AutoMigrate(&entity.TenantLLM{}); err != nil {
		t.Fatalf("migrate tenant_llm: %v", err)
	}

	// Find a real static-catalog chat model with ContextLength > 32768 to verify
	// static catalog values are returned verbatim and never overridden by env cap.
	pm := dao.GetModelProviderManager()
	var knownProvider, knownModel string
	var knownCtx int
	for _, prov := range pm.Providers {
		for _, m := range prov.Models {
			if m.ContextLength != nil && *m.ContextLength > kcDefaultInferredContextCap {
				knownProvider = prov.Name
				knownModel = m.Name
				knownCtx = *m.ContextLength
				break
			}
		}
		if knownModel != "" {
			break
		}
	}
	if knownModel == "" {
		t.Fatal("expected at least one static catalog model with context_length > 32768")
	}

	customBig := "dsapi/deepseek-flash"
	customMid := "custom/mid-16k"
	customSmall := "custom/small-4k"
	otherFactorySameName := "dsapi/deepseek-flash"
	rows := []entity.TenantLLM{
		{TenantID: "t1", LLMFactory: "OpenAI-API-Compatible", LLMName: &customBig, MaxTokens: 131072, Status: "1"},
		{TenantID: "t1", LLMFactory: "OtherFactory", LLMName: &otherFactorySameName, MaxTokens: 262144, Status: "1"},
		{TenantID: "t1", LLMFactory: "OpenAI-API-Compatible", LLMName: &customMid, MaxTokens: 16384, Status: "1"},
		{TenantID: "t1", LLMFactory: "OpenAI-API-Compatible", LLMName: &customSmall, MaxTokens: 4096, Status: "1"},
	}
	for _, r := range rows {
		if err := db.Create(&r).Error; err != nil {
			t.Fatalf("seed tenant_llm: %v", err)
		}
	}

	t.Run("known static catalog model is never overridden by env cap", func(t *testing.T) {
		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "16384")
		got := resolveCompilerContextLength(context.Background(), db, "t1", knownModel, &models.ModelInfo{
			Name:          knownModel,
			ProviderName:  knownProvider,
			ContextLength: knownCtx,
		})
		if got != knownCtx {
			t.Fatalf("resolveCompilerContextLength(%s/%s) = %d, want %d", knownProvider, knownModel, got, knownCtx)
		}
	})

	t.Run("custom 4096 small model is preserved at 4096 (never inflated to 8192)", func(t *testing.T) {
		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customSmall, &models.ModelInfo{
			Name:          customSmall,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != 4096 {
			t.Fatalf("resolveCompilerContextLength(custom 4096) = %d, want 4096", got)
		}
	})

	t.Run("custom 131072 model with context_length=0 caps at default 32768", func(t *testing.T) {
		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customBig, &models.ModelInfo{
			Name:          customBig,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != kcDefaultInferredContextCap {
			t.Fatalf("resolveCompilerContextLength(custom 131072) = %d, want %d", got, kcDefaultInferredContextCap)
		}
	})

	t.Run("custom 131072 model with tenant_model extra also caps at 32768", func(t *testing.T) {
		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customBig, &models.ModelInfo{
			Name:          customBig,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 131072,
		})
		if got != kcDefaultInferredContextCap {
			t.Fatalf("resolveCompilerContextLength(custom extra 131072) = %d, want %d", got, kcDefaultInferredContextCap)
		}
	})

	t.Run("custom 16384 model keeps 16384", func(t *testing.T) {
		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customMid, &models.ModelInfo{
			Name:          customMid,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != 16384 {
			t.Fatalf("resolveCompilerContextLength(custom 16384) = %d, want 16384", got)
		}
	})

	t.Run("KC_MAX_INFERRED_CONTEXT_LENGTH adjusts cap within [8192, 65536]", func(t *testing.T) {
		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "49152")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customBig, &models.ModelInfo{
			Name:          customBig,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != 49152 {
			t.Fatalf("resolveCompilerContextLength(cap=49152) = %d, want 49152", got)
		}

		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "999999")
		got = resolveCompilerContextLength(context.Background(), db, "t1", customBig, &models.ModelInfo{
			Name:          customBig,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != kcMaxInferredContextCap {
			t.Fatalf("resolveCompilerContextLength(cap=999999) = %d, want clamped %d", got, kcMaxInferredContextCap)
		}

		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "2048")
		got = resolveCompilerContextLength(context.Background(), db, "t1", customBig, &models.ModelInfo{
			Name:          customBig,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != kcMinInferredContextCap {
			t.Fatalf("resolveCompilerContextLength(cap=2048) = %d, want clamped %d", got, kcMinInferredContextCap)
		}
	})

	t.Run("unknown model with no catalog or tenant_llm row falls back to 8192 without cross-factory leak", func(t *testing.T) {
		t.Setenv("KC_MAX_INFERRED_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customBig, &models.ModelInfo{
			Name:          customBig,
			ProviderName:  "UnmatchedFactory",
			ContextLength: 0,
		})
		if got != kc.DefaultLLMContextLength {
			t.Fatalf("resolveCompilerContextLength(unmatched factory) = %d, want %d", got, kc.DefaultLLMContextLength)
		}
	})
}
