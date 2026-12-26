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

package knowledge_compile

import (
	"context"
	"runtime"
	"time"

	"ragflow/internal/common"
	"ragflow/internal/ingestion/knowledge_compile/fairpool"
)

// CompilerJob is one unit of knowledge-compilation work (an I/O- or
// LLM-bounded task) executed on the shared global pool. It is an exported type
// alias for func() error so callers (including lower-level packages such as the
// knowledge_compiler wiring) can pass plain []func() error slices without a cast.
type CompilerJob = func() error

const (
	defaultMinEmbedConcurrency = 8
	defaultWriteDrainTimeout   = 15 * time.Second
)

// compilerPool is the process-wide bounded fair scheduler that drives cross-doc
// LLM and docengine concurrency for knowledge compilation. Per-document
// Least-In-Flight / Round-Robin scheduling prevents a large document's queued
// LLM work from head-of-line blocking small concurrent documents while keeping
// 100% worker saturation when a single document compiles alone.
//
// compilerEmbedPool physically isolates embedding batches from LLM traffic so
// finished extractions do not queue behind slow LLM calls waiting to embed.
var (
	compilerPool      = fairpool.New("llm", compilerConcurrency())
	compilerEmbedPool = fairpool.New("embed", compilerEmbedConcurrency(compilerConcurrency()))
)

// WithCompilerDocID attaches docID to ctx so compilerPool and compilerEmbedPool
// schedule this document's work on its own fairness queue. When unset, each
// batch/job call receives a unique fallback key.
func WithCompilerDocID(ctx context.Context, docID string) context.Context {
	return fairpool.WithDocID(ctx, docID)
}

// CompilerDocIDFromContext returns the document ID attached by WithCompilerDocID.
func CompilerDocIDFromContext(ctx context.Context) string {
	return fairpool.DocIDFromContext(ctx)
}

// kcCompileConcurrencyOverride returns the optional KC_COMPILE_CONCURRENCY
// override (0 means off). common.GetEnvInt falls back to 0 on an unset or
// unparseable value, so the caller only needs to check v > 0.
func kcCompileConcurrencyOverride() int {
	v := common.GetEnvInt("KC_COMPILE_CONCURRENCY", 0)
	if v <= 0 {
		return 0
	}
	return v
}

// kcEmbedConcurrencyOverride returns the optional KC_EMBED_CONCURRENCY
// override (0 means off).
func kcEmbedConcurrencyOverride() int {
	v := common.GetEnvInt("KC_EMBED_CONCURRENCY", 0)
	if v <= 0 {
		return 0
	}
	return v
}

// compilerConcurrency resolves the global LLM pool size. It defaults to the
// host vCPU count, overridable via KC_COMPILE_CONCURRENCY.
func compilerConcurrency() int {
	if v := kcCompileConcurrencyOverride(); v > 0 {
		return v
	}
	n := runtime.NumCPU()
	if n <= 0 {
		return 1
	}
	return n
}

// compilerEmbedConcurrency resolves the dedicated embed pool size:
// KC_EMBED_CONCURRENCY when explicitly set, otherwise max(base, 8).
func compilerEmbedConcurrency(base int) int {
	if v := kcEmbedConcurrencyOverride(); v > 0 {
		return v
	}
	if base < defaultMinEmbedConcurrency {
		return defaultMinEmbedConcurrency
	}
	return base
}

// SetCompilerConcurrency overrides the global compiler pool size at runtime
// (e.g. from service init or tests). When KC_EMBED_CONCURRENCY is not
// explicitly configured, compilerEmbedPool follows max(n, 8).
func SetCompilerConcurrency(n int) {
	if n <= 0 {
		return
	}
	compilerPool.Resize(n)
	if kcEmbedConcurrencyOverride() == 0 {
		compilerEmbedPool.Resize(max(n, defaultMinEmbedConcurrency))
	}
}

// runCompilerJobs submits every job to the global LLM fair scheduler and waits
// for all to finish, returning the first non-nil error (if any). ctx
// cancellation immediately evicts still-queued tasks and returns ctx.Err().
func runCompilerJobs(ctx context.Context, jobs []CompilerJob) error {
	return compilerPool.RunBatch(ctx, jobs)
}

// runCompilerWriteJobs submits engine-write jobs to compilerPool and, on ctx
// cancellation, immediately evicts queued jobs while waiting up to
// defaultWriteDrainTimeout for already-started in-flight writes to return so
// a subsequent DeleteChunks({kb_id}) sweep always runs after the last write.
func runCompilerWriteJobs(ctx context.Context, jobs []CompilerJob) error {
	return compilerPool.RunBatchWaitInFlight(ctx, jobs, defaultWriteDrainTimeout)
}

// SubmitCompilerJob runs a single job on the global LLM fair scheduler and
// waits for it, returning its error.
func SubmitCompilerJob(ctx context.Context, fn CompilerJob) error {
	return compilerPool.Submit(ctx, fn)
}

// CompilerBatchSubmitter is the fan-out contract injected into lower-level
// knowledge_compiler variant packages (structure/mindmap) so every stage shares
// the one process-wide compiler pool. Implementations must submit every job to
// the shared pool, wait for all to finish, and return the first non-nil error
// (without StopWait-ing the global pool).
type CompilerBatchSubmitter func(ctx context.Context, jobs []CompilerJob) error

// SubmitCompilerJobs fans out a batch of jobs on the global LLM fair scheduler
// and returns the first error.
func SubmitCompilerJobs(ctx context.Context, jobs []CompilerJob) error {
	return runCompilerJobs(ctx, jobs)
}

// SubmitCompilerEmbedJobs fans out a batch of embedding jobs on the dedicated
// compilerEmbedPool, isolated from LLM traffic, and returns the first error.
func SubmitCompilerEmbedJobs(ctx context.Context, jobs []CompilerJob) error {
	return compilerEmbedPool.RunBatch(ctx, jobs)
}
