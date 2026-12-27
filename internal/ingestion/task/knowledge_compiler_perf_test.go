package task

import (
	"context"
	"testing"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	appcommon "ragflow/internal/common"
	"ragflow/internal/entity"
	"ragflow/internal/entity/models"
	kc "ragflow/internal/ingestion/component/knowledge_compiler/common"
)

type usageReportingEmbedDriver struct {
	models.ModelDriver
	tokensPerText int
}

func (d usageReportingEmbedDriver) Embed(_ context.Context, _ *string, req models.EmbedRequest, _ *models.APIConfig, _ *models.EmbeddingConfig, usage *appcommon.ModelUsage) ([]models.EmbeddingData, error) {
	out := make([]models.EmbeddingData, len(req.Texts))
	total := 0
	for i := range req.Texts {
		out[i] = models.EmbeddingData{
			Index:     i,
			Embedding: []float64{float64(i + 1), 0.5},
		}
		total += d.tokensPerText
	}
	if usage != nil {
		usage.InputTokens = total
		usage.TotalTokens = total
	}
	return out, nil
}

func TestKCEncodeBatches_CollectsRealInputTokenUsageAcrossConcurrentBatches(t *testing.T) {
	t.Setenv("TOKENIZER_EMBEDDING_BATCH_SIZE", "2")
	mdlName := "test-emb"
	mdl := &models.EmbeddingModel{
		ModelName:   &mdlName,
		ModelDriver: usageReportingEmbedDriver{tokensPerText: 11},
	}
	vecs, tokens, err := kcEncodeBatches(context.Background(), mdl, []string{"a", "b", "c", "d", "e"})
	if err != nil {
		t.Fatalf("kcEncodeBatches: %v", err)
	}
	if len(vecs) != 5 {
		t.Fatalf("len(vecs) = %d, want 5", len(vecs))
	}
	if tokens != 55 {
		t.Fatalf("tokens = %d, want 55 (5 texts * 11 tokens)", tokens)
	}
}

func TestResolveCompilerContextLength_FallbackAndOverrides(t *testing.T) {
	db, err := gorm.Open(sqlite.Open(":memory:"), &gorm.Config{})
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	if err := db.AutoMigrate(&entity.TenantLLM{}); err != nil {
		t.Fatalf("migrate tenant_llm: %v", err)
	}
	customModelName := "dsapi/deepseek-flash"
	mediumModelName := "custom/mid-16k"
	smallModelName := "custom/small-4k"
	rows := []entity.TenantLLM{
		{TenantID: "t1", LLMFactory: "OpenAI-API-Compatible", LLMName: &customModelName, MaxTokens: 131072, Status: "1"},
		{TenantID: "t1", LLMFactory: "OpenAI-API-Compatible", LLMName: &mediumModelName, MaxTokens: 16384, Status: "1"},
		{TenantID: "t1", LLMFactory: "OpenAI-API-Compatible", LLMName: &smallModelName, MaxTokens: 4096, Status: "1"},
	}
	for _, r := range rows {
		if err := db.Create(&r).Error; err != nil {
			t.Fatalf("seed tenant_llm: %v", err)
		}
	}

	t.Run("env KC_DEFAULT_CONTEXT_LENGTH overrides everything", func(t *testing.T) {
		t.Setenv("KC_DEFAULT_CONTEXT_LENGTH", "24576")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customModelName, &models.ModelInfo{
			Name:          customModelName,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != 24576 {
			t.Fatalf("resolveCompilerContextLength = %d, want 24576", got)
		}
	})

	t.Run("custom model context_length=0 falls back to min(tenant_llm.max_tokens, 32768)", func(t *testing.T) {
		t.Setenv("KC_DEFAULT_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customModelName, &models.ModelInfo{
			Name:          customModelName,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != kcFallbackMaxContextLength {
			t.Fatalf("resolveCompilerContextLength(131072) = %d, want %d", got, kcFallbackMaxContextLength)
		}
	})

	t.Run("custom model context_length=0 with 16384 keeps 16384", func(t *testing.T) {
		t.Setenv("KC_DEFAULT_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", mediumModelName, &models.ModelInfo{
			Name:          mediumModelName,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != 16384 {
			t.Fatalf("resolveCompilerContextLength(16384) = %d, want 16384", got)
		}
	})

	t.Run("custom model with tenant_model extra max_tokens=131072 is capped at 32768", func(t *testing.T) {
		t.Setenv("KC_DEFAULT_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", customModelName, &models.ModelInfo{
			Name:          customModelName,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 131072,
		})
		if got != kcFallbackMaxContextLength {
			t.Fatalf("resolveCompilerContextLength(custom extra 131072) = %d, want %d", got, kcFallbackMaxContextLength)
		}
	})

	t.Run("small or missing max_tokens falls back to DefaultLLMContextLength", func(t *testing.T) {
		t.Setenv("KC_DEFAULT_CONTEXT_LENGTH", "")
		got := resolveCompilerContextLength(context.Background(), db, "t1", smallModelName, &models.ModelInfo{
			Name:          smallModelName,
			ProviderName:  "OpenAI-API-Compatible",
			ContextLength: 0,
		})
		if got != kc.DefaultLLMContextLength {
			t.Fatalf("resolveCompilerContextLength(4096) = %d, want %d", got, kc.DefaultLLMContextLength)
		}
	})
}
