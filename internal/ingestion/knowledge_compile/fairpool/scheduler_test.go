package fairpool

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestFairScheduler_HOLPreemptionAndDualPoolIsolation(t *testing.T) {
	llmPool := New("llm", 4)
	embedPool := New("embed", 8)
	t.Cleanup(func() {
		llmPool.StopWait()
		embedPool.StopWait()
	})

	const (
		largeJobs = 64
		smallJobs = 2
	)

	largeOut := make([]int, largeJobs)
	smallOut := make([]int, smallJobs)
	var embedOut atomic.Int64

	var startedLarge atomic.Int32
	firstWaveReady := make(chan struct{})
	var waveOnce sync.Once

	largeFuncs := make([]Job, largeJobs)
	for i := range largeJobs {
		i := i
		largeFuncs[i] = func() error {
			if startedLarge.Add(1) >= 4 {
				waveOnce.Do(func() { close(firstWaveReady) })
			}
			time.Sleep(25 * time.Millisecond)
			largeOut[i] = i*10 + 1
			return nil
		}
	}

	largeDone := make(chan time.Duration, 1)
	largeErrCh := make(chan error, 1)
	go func() {
		t0 := time.Now()
		ctx := WithDocID(context.Background(), "doc-large")
		largeErrCh <- llmPool.RunBatch(ctx, largeFuncs)
		largeDone <- time.Since(t0)
	}()

	// Wait until all 4 LLM workers are occupied by doc-large and ~60 jobs are queued.
	select {
	case <-firstWaveReady:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for doc-large first wave to occupy all LLM workers")
	}

	// Small document concurrently submits 1 embed job (separate embed pool) and
	// 2 LLM jobs (shared fair LLM pool).
	smallCtx := WithDocID(context.Background(), "doc-small")

	embedStart := time.Now()
	if err := embedPool.RunBatch(smallCtx, []Job{
		func() error {
			time.Sleep(2 * time.Millisecond)
			embedOut.Store(42)
			return nil
		},
	}); err != nil {
		t.Fatalf("small doc embed failed: %v", err)
	}
	embedDur := time.Since(embedStart)

	smallLLMStart := time.Now()
	smallFuncs := make([]Job, smallJobs)
	for i := range smallJobs {
		i := i
		smallFuncs[i] = func() error {
			time.Sleep(5 * time.Millisecond)
			smallOut[i] = (i + 1) * 100
			return nil
		}
	}
	if err := llmPool.RunBatch(smallCtx, smallFuncs); err != nil {
		t.Fatalf("small doc LLM failed: %v", err)
	}
	smallLLMDur := time.Since(smallLLMStart)

	if err := <-largeErrCh; err != nil {
		t.Fatalf("large doc LLM failed: %v", err)
	}
	largeDur := <-largeDone

	// Embed pool must be completely unblocked by the saturated LLM pool.
	if embedOut.Load() != 42 {
		t.Fatalf("embed output = %d, want 42", embedOut.Load())
	}
	if embedDur > largeDur/4 {
		t.Fatalf("small doc embed (%v) appears blocked by large doc LLM (%v)", embedDur, largeDur)
	}

	// Per-doc Least-In-Flight must preempt doc-large's ~60 queued jobs so
	// doc-small finishes much faster than the full FIFO tail.
	if smallLLMDur >= largeDur/2 {
		t.Fatalf("small doc LLM (%v) did not preempt large doc (%v) as expected", smallLLMDur, largeDur)
	}

	// Verify 100% deterministic index alignment for every returned slot.
	for i, got := range largeOut {
		if want := i*10 + 1; got != want {
			t.Fatalf("largeOut[%d] = %d, want %d", i, got, want)
		}
	}
	for i, got := range smallOut {
		if want := (i + 1) * 100; got != want {
			t.Fatalf("smallOut[%d] = %d, want %d", i, got, want)
		}
	}
}

func TestFairScheduler_SingleDocFullUtilization(t *testing.T) {
	pool := New("llm", 4)
	t.Cleanup(pool.StopWait)

	var inFlight, maxSeen atomic.Int32
	allRunning := make(chan struct{})
	var once sync.Once

	jobs := make([]Job, 12)
	for i := range jobs {
		jobs[i] = func() error {
			cur := inFlight.Add(1)
			defer inFlight.Add(-1)
			for {
				prev := maxSeen.Load()
				if cur <= prev || maxSeen.CompareAndSwap(prev, cur) {
					break
				}
			}
			if cur >= 4 {
				once.Do(func() { close(allRunning) })
			} else {
				select {
				case <-allRunning:
				case <-time.After(500 * time.Millisecond):
				}
			}
			return nil
		}
	}

	if err := pool.RunBatch(WithDocID(context.Background(), "solo-doc"), jobs); err != nil {
		t.Fatalf("RunBatch: %v", err)
	}
	if got := maxSeen.Load(); got != 4 {
		t.Fatalf("solo doc max concurrency = %d, want 4 (100%% worker utilization)", got)
	}
}

func TestFairScheduler_DynamicResizeUpAndDown(t *testing.T) {
	pool := New("llm", 2)
	t.Cleanup(pool.StopWait)

	if st := pool.Stats(); st.LiveWorkers != 2 || st.DesiredWorkers != 2 {
		t.Fatalf("initial stats = %+v, want 2/2", st)
	}

	// Scale up to 6 and verify 6 jobs execute concurrently.
	pool.Resize(6)
	var inFlight, maxSeen atomic.Int32
	sixUp := make(chan struct{})
	var once sync.Once
	jobs := make([]Job, 6)
	for i := range jobs {
		jobs[i] = func() error {
			cur := inFlight.Add(1)
			defer inFlight.Add(-1)
			for {
				prev := maxSeen.Load()
				if cur <= prev || maxSeen.CompareAndSwap(prev, cur) {
					break
				}
			}
			if cur >= 6 {
				once.Do(func() { close(sixUp) })
			} else {
				select {
				case <-sixUp:
				case <-time.After(500 * time.Millisecond):
				}
			}
			return nil
		}
	}
	if err := pool.RunBatch(WithDocID(context.Background(), "doc-scale"), jobs); err != nil {
		t.Fatalf("RunBatch after scale-up: %v", err)
	}
	if maxSeen.Load() != 6 {
		t.Fatalf("max concurrent after Resize(6) = %d, want 6", maxSeen.Load())
	}

	// Scale down to 2 while idle and verify excess workers retire promptly (no leak).
	pool.Resize(2)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if pool.Stats().LiveWorkers == 2 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if st := pool.Stats(); st.LiveWorkers != 2 || st.DesiredWorkers != 2 {
		t.Fatalf("stats after Resize(2) = %+v, want 2 live/2 desired", st)
	}

	// Non-positive resize is ignored safely.
	pool.Resize(0)
	pool.Resize(-3)
	if st := pool.Stats(); st.DesiredWorkers != 2 {
		t.Fatalf("non-positive resize mutated desiredWorkers: %+v", st)
	}
}

func TestFairScheduler_ContextCancelEvictsQueuedTasks(t *testing.T) {
	pool := New("llm", 2)
	t.Cleanup(pool.StopWait)

	block := make(chan struct{})
	var busy atomic.Int32
	allBusy := make(chan struct{})
	var once sync.Once

	holderDone := make(chan error, 1)
	go func() {
		holderDone <- pool.RunBatch(WithDocID(context.Background(), "doc-holder"), []Job{
			func() error {
				if busy.Add(1) >= 2 {
					once.Do(func() { close(allBusy) })
				}
				<-block
				return nil
			},
			func() error {
				if busy.Add(1) >= 2 {
					once.Do(func() { close(allBusy) })
				}
				<-block
				return nil
			},
		})
	}()
	<-allBusy

	cancelCtx, cancel := context.WithCancel(WithDocID(context.Background(), "doc-canceled"))
	var executed atomic.Int32
	canceledJobs := make([]Job, 10)
	for i := range canceledJobs {
		canceledJobs[i] = func() error {
			executed.Add(1)
			return nil
		}
	}

	batchDone := make(chan error, 1)
	go func() {
		batchDone <- pool.RunBatch(cancelCtx, canceledJobs)
	}()

	// Wait until all 10 tasks are queued.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if pool.Stats().QueuedTasks == 10 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if got := pool.Stats().QueuedTasks; got != 10 {
		close(block)
		t.Fatalf("queued tasks = %d, want 10 before cancel", got)
	}

	cancel()
	err := <-batchDone
	if !errors.Is(err, context.Canceled) {
		close(block)
		t.Fatalf("RunBatch error = %v, want context.Canceled", err)
	}
	if got := pool.Stats().QueuedTasks; got != 0 {
		close(block)
		t.Fatalf("queued tasks after cancel = %d, want 0 (immediate eviction)", got)
	}

	// Single Submit cancellation while queued must also evict immediately.
	singleCtx, cancelSingle := context.WithCancel(WithDocID(context.Background(), "doc-single-cancel"))
	singleDone := make(chan error, 1)
	go func() {
		singleDone <- pool.Submit(singleCtx, func() error {
			executed.Add(1)
			return nil
		})
	}()
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if pool.Stats().QueuedTasks == 1 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	cancelSingle()
	if serr := <-singleDone; !errors.Is(serr, context.Canceled) {
		close(block)
		t.Fatalf("Submit error = %v, want context.Canceled", serr)
	}

	close(block)
	if herr := <-holderDone; herr != nil {
		t.Fatalf("holder batch error = %v", herr)
	}
	if got := executed.Load(); got != 0 {
		t.Fatalf("canceled queued jobs executed = %d, want 0", got)
	}
}

func TestFairScheduler_PanicRecoveryKeepsPoolHealthy(t *testing.T) {
	pool := New("llm", 2)
	t.Cleanup(pool.StopWait)

	var siblingRan atomic.Int32
	err := pool.RunBatch(WithDocID(context.Background(), "doc-panic"), []Job{
		func() error {
			panic("synthetic boom")
		},
		func() error {
			siblingRan.Add(1)
			return nil
		},
	})
	if err == nil || !strings.Contains(err.Error(), "synthetic boom") {
		t.Fatalf("RunBatch error = %v, want recovered panic containing 'synthetic boom'", err)
	}
	if siblingRan.Load() != 1 {
		t.Fatalf("sibling job ran %d times, want 1", siblingRan.Load())
	}

	// Pool must remain fully usable after panic recovery.
	var afterRan atomic.Int32
	if err := pool.Submit(context.Background(), func() error {
		afterRan.Add(1)
		return nil
	}); err != nil {
		t.Fatalf("post-panic Submit failed: %v", err)
	}
	if afterRan.Load() != 1 {
		t.Fatalf("post-panic job ran %d times, want 1", afterRan.Load())
	}
}

func TestFairScheduler_AnonymousFallbackAndErrorOrdering(t *testing.T) {
	pool := New("llm", 2)
	t.Cleanup(pool.StopWait)

	// Without WithDocID, distinct anonymous callers get isolated queues and
	// still return errors deterministically.
	sentinel := fmt.Errorf("job-failed")
	err := pool.RunBatch(context.Background(), []Job{
		func() error { return nil },
		func() error { return sentinel },
		func() error { return nil },
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("RunBatch error = %v, want %v", err, sentinel)
	}
}

func TestFairScheduler_StatsCleanImmediatelyOnReturn(t *testing.T) {
	pool := New("llm", 4)
	t.Cleanup(pool.StopWait)

	for i := range 200 {
		if err := pool.Submit(WithDocID(context.Background(), "doc-submit"), func() error {
			return nil
		}); err != nil {
			t.Fatalf("Submit iter %d: %v", i, err)
		}
		if st := pool.Stats(); st.ActiveWorkers != 0 || st.ActiveDocs != 0 || st.QueuedTasks != 0 {
			t.Fatalf("iter %d after Submit return: stale stats %+v, want ActiveWorkers=0 ActiveDocs=0 QueuedTasks=0", i, st)
		}
	}

	for i := range 50 {
		jobs := make([]Job, 8)
		for j := range jobs {
			jobs[j] = func() error { return nil }
		}
		if err := pool.RunBatch(WithDocID(context.Background(), "doc-batch"), jobs); err != nil {
			t.Fatalf("RunBatch iter %d: %v", i, err)
		}
		if st := pool.Stats(); st.ActiveWorkers != 0 || st.ActiveDocs != 0 || st.QueuedTasks != 0 {
			t.Fatalf("iter %d after RunBatch return: stale stats %+v, want ActiveWorkers=0 ActiveDocs=0 QueuedTasks=0", i, st)
		}
	}

	// Verify retiring a busy worker updates live/active counts before Submit wakes.
	started := make(chan struct{})
	release := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		done <- pool.Submit(WithDocID(context.Background(), "doc-retire"), func() error {
			close(started)
			<-release
			return nil
		})
	}()
	<-started
	pool.Resize(2)
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("retire Submit: %v", err)
	}
	if st := pool.Stats(); st.ActiveWorkers != 0 || st.ActiveDocs != 0 {
		t.Fatalf("after Resize+Submit return: stale stats %+v, want ActiveWorkers=0 ActiveDocs=0", st)
	}
}

func TestFairScheduler_RunBatchWaitInFlightDrainsActiveAndEvictsQueued(t *testing.T) {
	pool := New("llm", 2)
	t.Cleanup(pool.StopWait)

	var started, completed atomic.Int32
	bothRunning := make(chan struct{})
	var bothOnce sync.Once
	release := make(chan struct{})

	jobs := make([]Job, 6)
	for i := range jobs {
		jobs[i] = func() error {
			if started.Add(1) >= 2 {
				bothOnce.Do(func() { close(bothRunning) })
			}
			<-release
			completed.Add(1)
			return nil
		}
	}

	cancelCtx, cancel := context.WithCancel(WithDocID(context.Background(), "doc-drain"))
	batchDone := make(chan error, 1)
	go func() {
		batchDone <- pool.RunBatchWaitInFlight(cancelCtx, jobs, 5*time.Second)
	}()

	select {
	case <-bothRunning:
	case <-time.After(2 * time.Second):
		close(release)
		t.Fatal("timed out waiting for 2 in-flight jobs to start")
	}

	// Cancel ctx while 2 jobs are in-flight and 4 are queued.
	cancel()

	// Queued 4 tasks must be evicted promptly while RunBatchWaitInFlight keeps
	// blocking until the 2 already-started in-flight jobs finish.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if pool.Stats().QueuedTasks == 0 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if got := pool.Stats().QueuedTasks; got != 0 {
		close(release)
		t.Fatalf("queued tasks after cancel = %d, want 0", got)
	}

	select {
	case err := <-batchDone:
		close(release)
		t.Fatalf("RunBatchWaitInFlight returned early (%v) while in-flight jobs were still running", err)
	case <-time.After(40 * time.Millisecond):
	}

	close(release)
	select {
	case err := <-batchDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("RunBatchWaitInFlight error = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("RunBatchWaitInFlight did not return after in-flight jobs completed")
	}

	if got := started.Load(); got != 2 {
		t.Fatalf("started jobs = %d, want 2 (queued 4 must be evicted)", got)
	}
	if got := completed.Load(); got != 2 {
		t.Fatalf("completed in-flight jobs = %d, want 2", got)
	}
	if st := pool.Stats(); st.ActiveWorkers != 0 || st.QueuedTasks != 0 || st.ActiveDocs != 0 {
		t.Fatalf("post-drain stats = %+v, want all zero", st)
	}
}

func TestFairScheduler_RunBatchWaitInFlightRespectsDrainTimeout(t *testing.T) {
	pool := New("llm", 1)
	t.Cleanup(pool.StopWait)

	started := make(chan struct{})
	release := make(chan struct{})
	t.Cleanup(func() {
		select {
		case <-release:
		default:
			close(release)
		}
	})

	cancelCtx, cancel := context.WithCancel(WithDocID(context.Background(), "doc-timeout"))
	batchDone := make(chan error, 1)
	go func() {
		batchDone <- pool.RunBatchWaitInFlight(cancelCtx, []Job{
			func() error {
				close(started)
				<-release
				return nil
			},
		}, 35*time.Millisecond)
	}()

	<-started
	cancel()

	startWait := time.Now()
	select {
	case err := <-batchDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("RunBatchWaitInFlight error = %v, want context.Canceled", err)
		}
		if elapsed := time.Since(startWait); elapsed < 20*time.Millisecond {
			t.Fatalf("RunBatchWaitInFlight returned too early (%v), expected to wait up to drain timeout", elapsed)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("RunBatchWaitInFlight did not respect drain timeout")
	}

	close(release)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if pool.Stats().ActiveWorkers == 0 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if st := pool.Stats(); st.ActiveWorkers != 0 {
		t.Fatalf("worker failed to finish after release: %+v", st)
	}
}
