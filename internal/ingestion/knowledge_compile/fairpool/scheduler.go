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

// Package fairpool implements a lightweight, race-free, per-document
// Least-In-Flight / Round-Robin worker scheduler for knowledge compilation.
// It avoids head-of-line blocking when large and small documents compile
// concurrently while preserving 100% worker saturation for a single document.
package fairpool

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"go.uber.org/zap"

	"ragflow/internal/common"
)

// Job is one unit of compilation work executed by the scheduler.
type Job = func() error

// ErrSchedulerStopped is returned when submitting to a stopped scheduler.
var ErrSchedulerStopped = errors.New("fairpool: scheduler stopped")

type docIDContextKey struct{}

// WithDocID tags ctx with the owning document ID so concurrent compilation
// stages share a per-document fairness queue. Blank values leave ctx unchanged.
func WithDocID(ctx context.Context, docID string) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	trimmed := strings.TrimSpace(docID)
	if trimmed == "" {
		return ctx
	}
	return context.WithValue(ctx, docIDContextKey{}, trimmed)
}

// DocIDFromContext returns the document ID attached by WithDocID, or "".
func DocIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	id, _ := ctx.Value(docIDContextKey{}).(string)
	return id
}

// Stats captures a point-in-time snapshot of scheduler worker/queue state.
type Stats struct {
	DesiredWorkers int
	LiveWorkers    int
	ActiveWorkers  int
	QueuedTasks    int
	ActiveDocs     int
}

type taskOutcome struct {
	err       error
	queueWait time.Duration
	execTime  time.Duration
}

type queuedTask struct {
	ctx        context.Context
	docID      string
	fn         Job
	enqueuedAt time.Time
	done       chan taskOutcome
	removed    bool
	prev       *queuedTask
	next       *queuedTask
}

type docQueue struct {
	docID    string
	head     *queuedTask
	tail     *queuedTask
	queued   int
	inFlight int
}

func (q *docQueue) pushBack(t *queuedTask) {
	t.prev = q.tail
	t.next = nil
	if q.tail != nil {
		q.tail.next = t
	} else {
		q.head = t
	}
	q.tail = t
	q.queued++
}

func (q *docQueue) popFront() *queuedTask {
	t := q.head
	if t == nil {
		return nil
	}
	q.head = t.next
	if q.head != nil {
		q.head.prev = nil
	} else {
		q.tail = nil
	}
	t.prev = nil
	t.next = nil
	t.removed = true
	q.queued--
	return t
}

func (q *docQueue) unlink(t *queuedTask) {
	if t.prev != nil {
		t.prev.next = t.next
	} else {
		q.head = t.next
	}
	if t.next != nil {
		t.next.prev = t.prev
	} else {
		q.tail = t.prev
	}
	t.prev = nil
	t.next = nil
	t.removed = true
	q.queued--
}

// Scheduler dispatches compilation jobs across per-document queues using
// Least-In-Flight scheduling with Round-Robin tie-breaking.
type Scheduler struct {
	name string

	mu             sync.Mutex
	cond           *sync.Cond
	stopped        bool
	desiredWorkers int
	liveWorkers    int
	activeWorkers  int
	totalQueued    int
	docs           map[string]*docQueue
	rrOrder        []string
	rrCursor       int

	wg      sync.WaitGroup
	anonSeq atomic.Uint64
}

// New creates a Scheduler named name (e.g. "llm", "embed") with workers
// initial worker goroutines (clamped to >= 1).
func New(name string, workers int) *Scheduler {
	if workers <= 0 {
		workers = 1
	}
	s := &Scheduler{
		name:           name,
		desiredWorkers: workers,
		docs:           make(map[string]*docQueue),
	}
	s.cond = sync.NewCond(&s.mu)
	s.mu.Lock()
	s.spawnLocked(workers)
	s.mu.Unlock()
	return s
}

func (s *Scheduler) spawnLocked(n int) {
	for range n {
		s.liveWorkers++
		s.wg.Add(1)
		go s.worker()
	}
}

func (s *Scheduler) worker() {
	defer s.wg.Done()
	for {
		s.mu.Lock()
		for {
			if s.stopped && s.totalQueued == 0 {
				s.liveWorkers--
				s.mu.Unlock()
				return
			}
			if s.liveWorkers > s.desiredWorkers {
				s.liveWorkers--
				s.mu.Unlock()
				return
			}
			if s.totalQueued > 0 {
				break
			}
			s.cond.Wait()
		}
		task, dq := s.pickNextLocked()
		if task == nil {
			s.mu.Unlock()
			continue
		}
		s.activeWorkers++
		s.mu.Unlock()

		outcome := executeTask(task)

		s.mu.Lock()
		s.activeWorkers--
		dq.inFlight--
		if dq.inFlight == 0 && dq.queued == 0 {
			s.removeDocLocked(dq.docID)
		}
		retire := s.liveWorkers > s.desiredWorkers
		if retire {
			s.liveWorkers--
		}
		s.mu.Unlock()

		task.done <- outcome
		if retire {
			return
		}
	}
}

func executeTask(task *queuedTask) taskOutcome {
	queueWait := time.Since(task.enqueuedAt)
	if err := task.ctx.Err(); err != nil {
		return taskOutcome{err: err, queueWait: queueWait}
	}
	execStart := time.Now()
	var err error
	func() {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("knowledge_compile: worker panic: %v", r)
			}
		}()
		err = task.fn()
	}()
	return taskOutcome{
		err:       err,
		queueWait: queueWait,
		execTime:  time.Since(execStart),
	}
}

// pickNextLocked selects the head task from the active document queue with the
// fewest in-flight jobs, breaking ties via Round-Robin rotation.
func (s *Scheduler) pickNextLocked() (*queuedTask, *docQueue) {
	n := len(s.rrOrder)
	if n == 0 {
		return nil, nil
	}
	bestIdx := -1
	var bestDoc *docQueue
	for offset := 0; offset < n; offset++ {
		idx := (s.rrCursor + offset) % n
		dq := s.docs[s.rrOrder[idx]]
		if dq == nil || dq.queued == 0 {
			continue
		}
		if bestDoc == nil || dq.inFlight < bestDoc.inFlight {
			bestDoc = dq
			bestIdx = idx
			if bestDoc.inFlight == 0 {
				break
			}
		}
	}
	if bestDoc == nil {
		return nil, nil
	}
	task := bestDoc.popFront()
	s.totalQueued--
	bestDoc.inFlight++
	s.rrCursor = (bestIdx + 1) % n
	return task, bestDoc
}

func (s *Scheduler) removeDocLocked(docID string) {
	delete(s.docs, docID)
	for i, id := range s.rrOrder {
		if id == docID {
			s.rrOrder = append(s.rrOrder[:i], s.rrOrder[i+1:]...)
			if len(s.rrOrder) == 0 {
				s.rrCursor = 0
			} else if i < s.rrCursor {
				s.rrCursor--
			} else if s.rrCursor >= len(s.rrOrder) {
				s.rrCursor = 0
			}
			break
		}
	}
}

func (s *Scheduler) getOrCreateDocLocked(docID string) *docQueue {
	if dq, ok := s.docs[docID]; ok {
		return dq
	}
	dq := &docQueue{docID: docID}
	s.docs[docID] = dq
	s.rrOrder = append(s.rrOrder, docID)
	return dq
}

// Resize dynamically adjusts the worker count. Excess idle workers exit
// promptly; excess busy workers exit after completing their current job.
func (s *Scheduler) Resize(workers int) {
	if workers <= 0 {
		return
	}
	s.mu.Lock()
	if s.stopped {
		s.mu.Unlock()
		return
	}
	s.desiredWorkers = workers
	if s.desiredWorkers > s.liveWorkers {
		s.spawnLocked(s.desiredWorkers - s.liveWorkers)
	}
	s.cond.Broadcast()
	s.mu.Unlock()
}

// StopWait rejects new submissions, drains queued tasks, and waits for all
// workers to exit.
func (s *Scheduler) StopWait() {
	s.mu.Lock()
	if !s.stopped {
		s.stopped = true
		s.cond.Broadcast()
	}
	s.mu.Unlock()
	s.wg.Wait()
}

// Stats returns a thread-safe snapshot of worker and queue metrics.
func (s *Scheduler) Stats() Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Stats{
		DesiredWorkers: s.desiredWorkers,
		LiveWorkers:    s.liveWorkers,
		ActiveWorkers:  s.activeWorkers,
		QueuedTasks:    s.totalQueued,
		ActiveDocs:     len(s.docs),
	}
}

func (s *Scheduler) resolveDocKey(ctx context.Context) string {
	if id := DocIDFromContext(ctx); id != "" {
		return id
	}
	return fmt.Sprintf("anon-%d", s.anonSeq.Add(1))
}

func (s *Scheduler) cancelTasks(tasks []*queuedTask) []*queuedTask {
	if len(tasks) == 0 {
		return nil
	}
	var inFlight []*queuedTask
	s.mu.Lock()
	for _, t := range tasks {
		if t.removed {
			inFlight = append(inFlight, t)
			continue
		}
		if dq, ok := s.docs[t.docID]; ok {
			dq.unlink(t)
			s.totalQueued--
			if dq.inFlight == 0 && dq.queued == 0 {
				s.removeDocLocked(t.docID)
			}
		} else {
			t.removed = true
		}
	}
	s.mu.Unlock()
	return inFlight
}

// Submit enqueues a single job and waits for its completion or ctx cancellation.
func (s *Scheduler) Submit(ctx context.Context, fn Job) error {
	if fn == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	docID := s.resolveDocKey(ctx)
	task := &queuedTask{
		ctx:        ctx,
		docID:      docID,
		fn:         fn,
		enqueuedAt: time.Now(),
		done:       make(chan taskOutcome, 1),
	}

	s.mu.Lock()
	if s.stopped {
		s.mu.Unlock()
		return ErrSchedulerStopped
	}
	dq := s.getOrCreateDocLocked(docID)
	dq.pushBack(task)
	s.totalQueued++
	s.cond.Signal()
	s.mu.Unlock()

	select {
	case out := <-task.done:
		return out.err
	case <-ctx.Done():
		s.cancelTasks([]*queuedTask{task})
		return ctx.Err()
	}
}

// RunBatch submits all jobs under the caller's document queue, waits for them
// to complete (or aborts queued tasks immediately on ctx cancellation), logs
// batch queue/execution telemetry, and returns the first non-nil error.
func (s *Scheduler) RunBatch(ctx context.Context, jobs []Job) error {
	return s.runBatch(ctx, jobs, 0)
}

// RunBatchWaitInFlight behaves like RunBatch, except that on ctx cancellation
// it evicts still-queued tasks immediately and waits up to drainTimeout for any
// tasks from this batch that were already popped by workers to finish before
// returning.
func (s *Scheduler) RunBatchWaitInFlight(ctx context.Context, jobs []Job, drainTimeout time.Duration) error {
	return s.runBatch(ctx, jobs, drainTimeout)
}

func (s *Scheduler) runBatch(ctx context.Context, jobs []Job, drainTimeout time.Duration) error {
	if len(jobs) == 0 {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	batchStart := time.Now()
	docID := s.resolveDocKey(ctx)
	tasks := make([]*queuedTask, 0, len(jobs))
	now := time.Now()
	for _, j := range jobs {
		if j == nil {
			continue
		}
		tasks = append(tasks, &queuedTask{
			ctx:        ctx,
			docID:      docID,
			fn:         j,
			enqueuedAt: now,
			done:       make(chan taskOutcome, 1),
		})
	}
	if len(tasks) == 0 {
		return nil
	}

	s.mu.Lock()
	if s.stopped {
		s.mu.Unlock()
		return ErrSchedulerStopped
	}
	dq := s.getOrCreateDocLocked(docID)
	for _, t := range tasks {
		dq.pushBack(t)
		s.totalQueued++
	}
	if len(tasks) == 1 {
		s.cond.Signal()
	} else {
		s.cond.Broadcast()
	}
	s.mu.Unlock()

	queueWaitsMS := make([]int64, 0, len(tasks))
	var maxQueueWaitMS, maxExecMS int64
	var firstErr error
	for i, t := range tasks {
		select {
		case out := <-t.done:
			qw := out.queueWait.Milliseconds()
			em := out.execTime.Milliseconds()
			queueWaitsMS = append(queueWaitsMS, qw)
			if qw > maxQueueWaitMS {
				maxQueueWaitMS = qw
			}
			if em > maxExecMS {
				maxExecMS = em
			}
			if out.err != nil && firstErr == nil {
				firstErr = out.err
			}
		case <-ctx.Done():
			inFlight := s.cancelTasks(tasks[i:])
			if firstErr == nil {
				firstErr = ctx.Err()
			}
			if drainTimeout > 0 && len(inFlight) > 0 {
				timer := time.NewTimer(drainTimeout)
				for _, running := range inFlight {
					select {
					case <-running.done:
					case <-timer.C:
						common.Warn("knowledge_compile: timed out draining in-flight pool jobs after cancel",
							zap.String("doc_id", docID),
							zap.String("pool", s.name),
							zap.Int("in_flight", len(inFlight)),
							zap.Duration("drain_timeout", drainTimeout))
						goto drainDone
					}
				}
			drainDone:
				timer.Stop()
			}
			goto done
		}
	}

done:
	var p50QueueWaitMS int64
	if len(queueWaitsMS) > 0 {
		slices.Sort(queueWaitsMS)
		p50QueueWaitMS = queueWaitsMS[len(queueWaitsMS)/2]
	}
	common.Info("knowledge_compile: pool batch done",
		zap.String("doc_id", docID),
		zap.String("pool", s.name),
		zap.Int("jobs", len(tasks)),
		zap.Int64("total_ms", time.Since(batchStart).Milliseconds()),
		zap.Int64("p50_queue_wait_ms", p50QueueWaitMS),
		zap.Int64("max_queue_wait_ms", maxQueueWaitMS),
		zap.Int64("max_exec_ms", maxExecMS),
	)
	return firstErr
}
