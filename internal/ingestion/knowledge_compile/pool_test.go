package knowledge_compile

import (
	"context"
	"os"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	kccommon "ragflow/internal/ingestion/component/knowledge_compiler/common"
)

// TestKCCompileConcurrencyOverride locks the KC_COMPILE_CONCURRENCY env
// override: unset / zero / negative / non-numeric all mean "no override" (0),
// and a positive value is returned as-is. Mirrors TestStructureBatchCap.
func TestKCCompileConcurrencyOverride(t *testing.T) {
	const key = "KC_COMPILE_CONCURRENCY"
	cases := []struct {
		name string
		set  string // "" means unset
		want int
	}{
		{"unset", "", 0},
		{"zero", "0", 0},
		{"negative", "-2", 0},
		{"non-numeric", "xyz", 0},
		{"positive", "8", 8},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			orig, had := os.LookupEnv(key)
			if c.set == "" {
				os.Unsetenv(key)
			} else {
				os.Setenv(key, c.set)
			}
			t.Cleanup(func() {
				if had {
					os.Setenv(key, orig)
				} else {
					os.Unsetenv(key)
				}
			})
			if got := kcCompileConcurrencyOverride(); got != c.want {
				t.Fatalf("kcCompileConcurrencyOverride() = %d, want %d (env=%q)", got, c.want, c.set)
			}
		})
	}
}

func TestKCEmbedConcurrencyOverrideAndSetCompilerConcurrency(t *testing.T) {
	const key = "KC_EMBED_CONCURRENCY"
	origLLM := compilerPool.Stats().DesiredWorkers
	origEmbed := compilerEmbedPool.Stats().DesiredWorkers
	t.Cleanup(func() {
		compilerPool.Resize(origLLM)
		compilerEmbedPool.Resize(origEmbed)
	})

	t.Run("default follows max(base, 8) when env unset", func(t *testing.T) {
		t.Setenv(key, "")
		if got := compilerEmbedConcurrency(4); got != 8 {
			t.Fatalf("compilerEmbedConcurrency(4) = %d, want 8", got)
		}
		if got := compilerEmbedConcurrency(16); got != 16 {
			t.Fatalf("compilerEmbedConcurrency(16) = %d, want 16", got)
		}

		SetCompilerConcurrency(3)
		if got := compilerPool.Stats().DesiredWorkers; got != 3 {
			t.Fatalf("compilerPool desired = %d, want 3", got)
		}
		if got := compilerEmbedPool.Stats().DesiredWorkers; got != 8 {
			t.Fatalf("compilerEmbedPool desired = %d, want max(3, 8)=8", got)
		}

		SetCompilerConcurrency(12)
		if got := compilerPool.Stats().DesiredWorkers; got != 12 {
			t.Fatalf("compilerPool desired = %d, want 12", got)
		}
		if got := compilerEmbedPool.Stats().DesiredWorkers; got != 12 {
			t.Fatalf("compilerEmbedPool desired = %d, want max(12, 8)=12", got)
		}
	})

	t.Run("explicit KC_EMBED_CONCURRENCY stays pinned on SetCompilerConcurrency", func(t *testing.T) {
		t.Setenv(key, "10")
		if got := compilerEmbedConcurrency(4); got != 10 {
			t.Fatalf("compilerEmbedConcurrency(4) with env=10 = %d, want 10", got)
		}
		compilerEmbedPool.Resize(10)
		SetCompilerConcurrency(4)
		if got := compilerPool.Stats().DesiredWorkers; got != 4 {
			t.Fatalf("compilerPool desired = %d, want 4", got)
		}
		if got := compilerEmbedPool.Stats().DesiredWorkers; got != 10 {
			t.Fatalf("compilerEmbedPool desired = %d, want pinned 10", got)
		}
	})
}

func TestCompilerDualPools_EmbedIsolatedFromSaturatedLLMPool(t *testing.T) {
	origLLM := compilerPool.Stats().DesiredWorkers
	origEmbed := compilerEmbedPool.Stats().DesiredWorkers
	t.Cleanup(func() {
		compilerPool.Resize(origLLM)
		compilerEmbedPool.Resize(origEmbed)
	})
	t.Setenv("KC_EMBED_CONCURRENCY", "")
	SetCompilerConcurrency(2)

	block := make(chan struct{})
	var busy atomic.Int32
	ready := make(chan struct{})
	var once sync.Once

	largeDone := make(chan error, 1)
	go func() {
		largeCtx := WithCompilerDocID(context.Background(), "doc-big-pool-test")
		jobs := make([]CompilerJob, 4)
		for i := range jobs {
			jobs[i] = func() error {
				if busy.Add(1) >= 2 {
					once.Do(func() { close(ready) })
				}
				<-block
				return nil
			}
		}
		largeDone <- SubmitCompilerJobs(largeCtx, jobs)
	}()
	<-ready

	// Embed job on SubmitCompilerEmbedJobs must finish immediately even while
	// every LLM worker slot is blocked.
	smallCtx := WithCompilerDocID(context.Background(), "doc-small-pool-test")
	var embedRan atomic.Int32
	embedStart := time.Now()
	err := SubmitCompilerEmbedJobs(smallCtx, []CompilerJob{
		func() error {
			embedRan.Add(1)
			return nil
		},
	})
	embedElapsed := time.Since(embedStart)
	close(block)
	if lerr := <-largeDone; lerr != nil {
		t.Fatalf("large LLM batch error: %v", lerr)
	}
	if err != nil {
		t.Fatalf("SubmitCompilerEmbedJobs error: %v", err)
	}
	if embedRan.Load() != 1 {
		t.Fatalf("embed job ran %d times, want 1", embedRan.Load())
	}
	if embedElapsed > 500*time.Millisecond {
		t.Fatalf("embed job took %v, expected immediate completion on isolated embed pool", embedElapsed)
	}
}

type captureWikiRewriteChat struct {
	mu   sync.Mutex
	reqs []kccommon.ChatRequest
}

func (c *captureWikiRewriteChat) Chat(_ context.Context, req kccommon.ChatRequest) (*kccommon.ChatResponse, error) {
	c.mu.Lock()
	c.reqs = append(c.reqs, req)
	c.mu.Unlock()
	return &kccommon.ChatResponse{Content: "# Merged Page\nRewritten content"}, nil
}

func TestRewriteMergedWikiPages_SetsDisableThinking(t *testing.T) {
	chat := &captureWikiRewriteChat{}
	kccommon.SetDepsResolver(func(_ context.Context, _, _, _ string) (kccommon.Deps, error) {
		return kccommon.Deps{Chat: chat}, nil
	})
	t.Cleanup(func() { kccommon.SetDepsResolver(nil) })

	pages := []kccommon.Product{{
		Content: "Evidence body",
		Meta: map[string]any{
			"slug":         "page-1",
			"title":        "Page 1",
			"page_type":    "concept",
			"topic":        "core",
			"summary":      "summary",
			"entity_names": []string{"Alpha"},
		},
	}}
	if err := rewriteMergedWikiPages(context.Background(), "tenant-1", pages, []int{0}); err != nil {
		t.Fatalf("rewriteMergedWikiPages: %v", err)
	}
	if len(chat.reqs) != 1 {
		t.Fatalf("chat requests = %d, want 1", len(chat.reqs))
	}
	if !chat.reqs[0].DisableThinking {
		t.Fatal("rewriteMergedWikiPages must set DisableThinking=true by default")
	}
}
