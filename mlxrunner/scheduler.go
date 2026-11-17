package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// snapshotAlignedPrefill keeps prefill batch widths consistent across restores.
type snapshotAlignedPrefill interface {
	AlignPrefillToSnapshots()
}

type batchSlot struct {
	id          int
	cache       *prefixCache
	targets     []cache.Cache
	speculation *speculation
	request     *batchRequest
	evaluation  *activeEvaluation
	speech      *speechRequest
	scoreCache  *prefixCache
	scoreHidden *cache.HiddenCache
}

func (slot *batchSlot) busy() bool {
	return slot.request != nil || slot.evaluation != nil || slot.speech != nil
}

// activeCache identifies state still owned by an executing session. A response
// waiting for a slow reader no longer needs the completed session's cache.
func (slot *batchSlot) activeCache() *prefixCache {
	if slot.request != nil && !slot.request.finished {
		return slot.cache
	}
	if slot.evaluation != nil {
		return slot.scoreCache
	}
	return nil
}

type batchRequest struct {
	request request
	// ctx is the request's context without its caller's cancellation, which
	// a round applies instead, so every rank of a split stops it in the same
	// round.
	ctx       context.Context //nolint:containedctx // Carries the request's values through its rounds.
	session   *cacheSession
	media     *requestMedia
	spec      *speculationSession
	prefill   *prefillCursor
	decoder   decoder
	grammar   *grammar
	output    *generationOutput
	grounding model.GroundingState
	responses []CompletionResponse
	finished  bool
	restore   *checkpointRestore
	// admittedConstrained marks a grammar-constrained request during the
	// round that admits it, before any round has observed its compile.
	admittedConstrained bool

	// Captured before waiting for grammar compilation.
	promptEval time.Duration
}

type batchScheduler struct {
	r                 *Runner
	slots             []*batchSlot
	nextPrefill       int
	keepScratch       bool
	drafting          batchDrafting
	snapshotWorkspace int64
	snapshotTimer     *time.Timer
	memory            memoryObserver
	// releases are the idle slots, numbered as cacheSlots, whose saved state a
	// split's leader proposes the next round release, last at releaseAsked.
	releases     []int
	releaseAsked time.Time

	// Half of MLX's resource limit, or -1 if there is none. Zero until read.
	arrayLimit int
}

// memoryObserver samples host memory for history retention. Tests substitute
// fixed observations so assertions do not depend on the machine's free memory.
type memoryObserver interface {
	Read() (discover.MemoryHeadroom, error)
	Close()
}

// round is what one scheduler iteration decides from what a single process
// observes: requests arriving, callers leaving, readers falling behind,
// grammars compiling or failing, and what its disk holds. The scheduler plans
// a round, then applies it. A split's leader also sends it to the other ranks,
// which apply the same rounds in the same order, so every rank runs the same
// forwards on the same caches.
type round struct {
	// Admit holds the admitted completions as their callers sent them, for
	// the other ranks of a split; requests holds them prepared, in order.
	Admit    []CompletionRequest `json:",omitempty"`
	requests []request
	// Evaluate holds the admitted evaluations as the other ranks of a split
	// rebuild them; pending holds them, and speech, ready to admit, in order.
	Evaluate []evaluationWire `json:",omitempty"`
	pending  []queuedRequest
	// Release names idle cache slots, numbered as cacheSlots, whose state the
	// leader has saved to disk; those every rank has saved leave memory.
	Release []int `json:",omitempty"`

	Cancel     []int       `json:",omitempty"` // slots whose caller left
	CancelEval []int       `json:",omitempty"` // evaluation slots whose caller left
	Fail       []slotError `json:",omitempty"` // slots whose grammar failed
	Free       []int       `json:",omitempty"` // finished slots whose reader took every response
	Blocked    []int       `json:",omitempty"` // slots whose reader has not taken every response
	Waiting    []int       `json:",omitempty"` // prefilled slots whose grammar is still compiling

	// flushed reports responses delivered while planning, which is progress.
	flushed bool
	// trim asks this process to reclaim memory when the round admits nothing.
	trim bool
}

type slotError struct {
	Slot  int
	Error api.StatusError
}

type draftBatchSize struct {
	rows, drafting int
}

// batchDrafting learns shared-verification costs for each batch width and mix
// of drafting and plain rows. A round spans consecutive decode calls, including
// pipelined GPU work. Prefill, backpressure and shape transitions break samples.
type batchDrafting struct {
	depths         map[draftBatchSize]*depthController
	requests       []*batchRequest
	started        time.Time
	drafts         int
	previousDrafts int
}

func (b *batchDrafting) reset() {
	b.requests = nil
	b.interrupt()
}

// Interleaved work invalidates the timing sample. The same ready requests
// can still finish their scheduled probe on the next complete decode round.
func (b *batchDrafting) interrupt() {
	b.started = time.Time{}
}

func (b *batchDrafting) begin(slots []*batchSlot) *depthController {
	requests := make([]*batchRequest, len(slots))
	size := draftBatchSize{rows: len(slots)}
	block := false
	for i, slot := range slots {
		req := slot.request
		// A split's steered sessions learn too: its leader's controller picks
		// the batch's depth within their fixed plan.
		if req.spec == nil || req.spec.fixedDepth && req.spec.steer == nil {
			b.reset()
			return nil
		}
		requests[i] = req
		if req.spec.enabled {
			size.drafting++
			block = req.spec.depth.block
		}
	}
	if size.drafting == 0 {
		b.reset()
		return nil
	}
	if b.depths == nil {
		b.depths = make(map[draftBatchSize]*depthController)
	}
	c := b.depths[size]
	if c == nil {
		c = newDepthController()
		c.plainTokens = float64(size.rows-size.drafting) / float64(size.drafting)
		c.drafterLimit = slots[0].speculation.drafter.draftLimit()
		b.depths[size] = c
	}
	same := slices.Equal(requests, b.requests)
	if block && !same {
		// The batch shape keeps its measured costs. A different group starts
		// a fresh probe schedule; each request's acceptance stays with its slot.
		c = c.forBlock()
		b.depths[size] = c
	}
	now := time.Now()
	if !b.started.IsZero() && same {
		if b.drafts == b.previousDrafts {
			c.cost.observe(b.drafts, now.Sub(b.started))
		}
		b.previousDrafts = b.drafts
	} else {
		b.previousDrafts = -1
	}
	b.requests, b.started, b.drafts = requests, now, c.scheduled
	if slog.Default().Enabled(context.Background(), logutil.LevelTrace) {
		logutil.Trace("mlx batch draft depth", "rows", len(slots), "drafting", size.drafting, "depth", b.drafts, "cost", c.cost.sampleString())
	}
	return c
}

// A block verifier uses one width for all drafting rows. Its throughput is the
// sum of their expected committed tokens plus one for each plain row, divided
// by the measured cost of the whole batch at that width.
func (b *batchDrafting) next(c *depthController) {
	if !c.block {
		c.next()
		return
	}
	frontier := 0
	for _, req := range b.requests {
		if req.spec.enabled {
			frontier = max(frontier, req.spec.depth.frontier())
		}
	}
	c.nextFor(min(frontier+1, c.drafterLimit), func(n int) float64 {
		var tokens float64
		for _, req := range b.requests {
			if req.spec.enabled {
				tokens += req.spec.depth.acc.expectedCommitted(n)
			} else {
				tokens++
			}
		}
		return tokens
	})
}

func (r *Runner) onMLX(ctx context.Context, f func() error) error {
	if r.mlxThread != nil {
		return r.mlxThread.Do(ctx, f)
	}
	return f()
}

// stop is a local shutdown request, accepted only at the top of a round so an
// in-flight forward completes as one unit. A split's other ranks pass nil and
// run until their leader ends its round stream.
func (r *Runner) runBatchRequests(ctx context.Context, stop <-chan struct{}) error {
	s := &batchScheduler{r: r, slots: make([]*batchSlot, max(1, r.parallel))}
	defer func() {
		if s.snapshotTimer != nil {
			s.snapshotTimer.Stop()
		}
		if s.memory != nil {
			s.memory.Close()
		}
		r.snapshotLimitBytes = 0
	}()
	defer skipCleanupOnPanic(func() {
		_ = r.onMLX(context.Background(), func() error {
			mlx.Scoped(func() {
				for _, slot := range s.slots {
					if slot == nil {
						continue
					}
					if slot.request != nil {
						s.finish(slot, context.Canceled)
						s.release(slot)
					}
					if slot.evaluation != nil {
						s.finishEvaluation(slot, context.Canceled)
					}
					if slot.speech != nil {
						s.finishSpeech(slot, context.Canceled)
					}
				}
			})
			return nil
		})
		// Completed idle state must survive until its queued checkpoint is
		// published. Drain outside the worker: flush dispatches staging onto it.
		// Each rank of a split drains its own writes.
		drain, cancel := context.WithTimeout(context.Background(), checkpointShutdownTimeout)
		if err := r.flushCheckpoints(drain); err != nil {
			slog.Debug("KV checkpoint drain incomplete at shutdown", "error", err)
		}
		cancel()
		_ = r.onMLX(context.Background(), func() error {
			mlx.Scoped(func() {
				for _, slot := range s.slots {
					if slot == nil {
						continue
					}
					if slot.cache != nil {
						slot.cache.close()
					}
					if slot.scoreCache != nil {
						slot.scoreCache.close()
					}
				}
			})
			return nil
		})
	})
	if r.control != nil {
		// End the round stream before the cleanup above: the other ranks join
		// its collectives once their stream ends.
		defer r.control.close()
	}
	slog.Info("MLX request scheduler", "parallel", r.parallel, "drafting", "shared-verification", "attention", "per-request")
	for {
		var rd *round
		var err error
		if r.follows() {
			rd, err = r.control.receive(ctx, r.checkpoints.wake(), s.checkpointTimer())
		} else {
			rd, err = s.plan(ctx, stop)
		}
		if errors.Is(err, errSplitEnded) {
			// The leader stopped; so does this rank.
			return nil
		}
		if err != nil {
			return err
		}
		if rd == nil {
			// Only this rank's disk writes advanced: no forward runs.
			if err := r.onMLX(ctx, func() error {
				mlx.Scoped(s.maintainCheckpoints)
				return nil
			}); err != nil {
				return err
			}
			continue
		}
		if !r.follows() && r.control != nil {
			if err := r.control.send(rd); err != nil {
				rd.reject(err)
				return err
			}
		}
		progressed := false
		applyCtx := ctx
		if r.control != nil {
			// Every rank applies a round once sent, or the others would wait
			// in its collectives.
			applyCtx = context.WithoutCancel(ctx)
		}
		err = r.onMLX(applyCtx, func() error {
			measure := false
			var before, peak int
			mlx.Scoped(func() {
				apply := func() {
					progressed = s.apply(rd)
					s.maintainCheckpoints()
				}
				measure = s.hasPrefixCache() && s.memory != nil
				if measure {
					before = mlx.ActiveMemory()
					peak = mlx.MeasurePeakMemory(apply)
				} else {
					apply()
				}
			})
			if measure {
				// Reserve transient workspace and growth of live cache buffers.
				// Prefill buffers can be larger than their decode-time state.
				s.snapshotWorkspace = max(s.snapshotWorkspace, int64(peak-before))
			}
			// Release unused allocator buffers after the round's temporaries
			// are freed, once all responses have drained.
			if s.busy() {
				return nil
			}
			if s.keepScratch && mlx.MetalIsAvailable() {
				mlx.DefaultStream().Synchronize()
				if mlx.CacheMemory() <= scoreScratchLimit {
					return nil
				}
			}
			mlx.ClearCache()
			return nil
		})
		if err != nil {
			// Dispatch failed before admission; no slot owns these requests yet.
			rd.reject(err)
			return err
		}
		if !progressed && !r.follows() && s.busy() {
			// Only backpressure or a grammar compile can leave an admitted request
			// idle. This bounded wait also notices cancellation without GPU work.
			// With no active request, planning already waits for work or disk I/O.
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-stop:
			case <-time.After(2 * time.Millisecond):
			}
		}
	}
}

// plan decides the next round: what observe notes, the idle slots to release,
// and the requests to take. With nothing to do it waits for a request, disk
// I/O or memory pressure; then it takes those already waiting, as many as the
// round leaves slots free, without delaying the first.
func (s *batchScheduler) plan(ctx context.Context, stop <-chan struct{}) (*round, error) {
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-stop:
		return nil, context.Canceled
	default:
	}
	rd := s.observe()
	rd.Release, s.releases = s.releases, nil
	free := s.freeAfter(rd)
	var maintenance <-chan time.Time
	if s.snapshotTimer != nil {
		maintenance = s.snapshotTimer.C
	}
	if free == len(s.slots) && rd.quiet() {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-stop:
			return nil, context.Canceled
		case req := <-s.r.Requests:
			s.take(rd, req)
		case <-s.r.checkpoints.wake():
		case <-s.checkpointTimer():
		case <-maintenance:
			rd.trim = true
		}
	} else {
		select {
		case <-maintenance:
			rd.trim = true
		default:
		}
	}
	for len(rd.requests)+len(rd.pending) < free {
		select {
		case req := <-s.r.Requests:
			s.take(rd, req)
			continue
		default:
		}
		break
	}
	return rd, nil
}

// observe delivers what each request has produced, then notes what changed:
// callers that left, readers still behind, and grammars compiling or failed.
func (s *batchScheduler) observe() *round {
	rd := &round{}
	for _, slot := range s.slots {
		if slot != nil && slot.evaluation != nil && slot.evaluation.request.ctx.Err() != nil {
			rd.CancelEval = append(rd.CancelEval, slot.id)
		}
		if slot == nil || slot.request == nil {
			continue
		}
		req := slot.request
		if req.request.Ctx.Err() != nil {
			// The caller left, so whatever it has not read goes nowhere.
			rd.Cancel = append(rd.Cancel, slot.id)
			continue
		}
		rd.flushed = req.deliver() || rd.flushed
		if req.finished {
			if len(req.responses) == 0 {
				rd.Free = append(rd.Free, slot.id)
			}
			continue
		}
		if len(req.responses) > 0 {
			rd.Blocked = append(rd.Blocked, slot.id)
		}
		if err := req.failure(); err != nil {
			rd.Fail = append(rd.Fail, slotError{Slot: slot.id, Error: *completionStatusError(err)})
		} else if req.compiling() {
			rd.Waiting = append(rd.Waiting, slot.id)
		}
	}
	return rd
}

// take adds a request to the round unless its caller has already left. A
// split's other ranks rebuild evaluations from their wire form; speech never
// reaches a split (unsplitOnly).
func (s *batchScheduler) take(rd *round, pending queuedRequest) {
	if eval, ok := pending.(*evaluationRequest); ok {
		if err := eval.ctx.Err(); err != nil {
			eval.reject(err)
			return
		}
		if s.r.control != nil {
			if eval.wire == nil {
				eval.reject(errors.New("an evaluation without a wire form cannot run on a split"))
				return
			}
			rd.Evaluate = append(rd.Evaluate, *eval.wire)
		}
	}
	req, generation := pending.(request)
	if !generation {
		rd.pending = append(rd.pending, pending)
		return
	}
	if err := req.Ctx.Err(); err != nil {
		req.reject(err)
		return
	}
	req.constrained = constrained(req.CompletionRequest)
	rd.requests = append(rd.requests, req)
	rd.Admit = append(rd.Admit, req.CompletionRequest)
}

// reject releases the round's requests when it cannot be applied.
func (rd *round) reject(err error) {
	for _, req := range rd.requests {
		if req.Responses != nil {
			req.reject(err)
		}
	}
	for _, pending := range rd.pending {
		pending.reject(err)
	}
	rd.requests, rd.pending = nil, nil
}

// quiet reports whether the round changes nothing on its own.
func (rd *round) quiet() bool {
	return !rd.flushed && len(rd.Cancel) == 0 && len(rd.CancelEval) == 0 && len(rd.Fail) == 0 && len(rd.Free) == 0 && len(rd.Release) == 0
}

// constrained reports whether a grammar constrains a completion, judged as
// Prepare does. Every rank judges the wire copy: an absent format crosses to
// the other ranks as null, and followers drop the format they never apply.
func constrained(c CompletionRequest) bool {
	source, err := parseGrammar(c.Format)
	return err != nil || source != ""
}

// freeAfter counts the slots free once the round ends its requests.
func (s *batchScheduler) freeAfter(rd *round) int {
	free := 0
	for _, slot := range s.slots {
		ending := slot != nil && (slot.request != nil && (slices.Contains(rd.Cancel, slot.id) || slices.Contains(rd.Free, slot.id)) ||
			slot.evaluation != nil && slices.Contains(rd.CancelEval, slot.id))
		if slot == nil || !slot.busy() || ending {
			free++
		}
	}
	return free
}

// busy reports whether any slot holds work.
func (s *batchScheduler) busy() bool {
	for _, slot := range s.slots {
		if slot != nil && slot.busy() {
			return true
		}
	}
	return false
}

// deliver sends the request's pending responses until its reader stops
// taking them, and reports whether it sent any.
func (req *batchRequest) deliver() bool {
	sent := false
	for len(req.responses) > 0 {
		select {
		case req.request.Responses <- req.responses[0]:
			req.responses = req.responses[1:]
			sent = true
		default:
			return sent
		}
	}
	return sent
}

// failure is the request's grammar failure, which only the process holding
// the grammar sees: a failed compile, or a decoder's deferred grammar fault.
func (req *batchRequest) failure() error {
	if c := req.request.Grammar; c != nil && req.prefill != nil {
		select {
		case <-c.done:
			if _, err := c.resolve(req.ctx); err != nil {
				return err
			}
		default:
		}
	}
	switch d := req.decoder.(type) {
	case *pipelinedDecoder:
		return d.err
	case *speculativeDecoder:
		if d.inner != nil {
			return d.inner.err
		}
	}
	return nil
}

// compiling reports whether a prefilling request's grammar is still compiling.
func (req *batchRequest) compiling() bool {
	c := req.request.Grammar
	if c == nil || req.prefill == nil {
		return false
	}
	select {
	case <-c.done:
		return false
	default:
		return true
	}
}

// apply runs a round: it ends and frees the slots the round names, releases
// the idle state it names, admits its requests, then advances restore,
// prefill, evaluation, speech and decode.
func (s *batchScheduler) apply(rd *round) bool {
	progressed := rd.flushed
	for _, id := range rd.CancelEval {
		s.finishEvaluation(s.slots[id], context.Canceled)
		progressed = true
	}
	for _, id := range rd.Cancel {
		slot := s.slots[id]
		s.finish(slot, context.Canceled)
		s.release(slot)
		progressed = true
	}
	for _, f := range rd.Fail {
		s.finish(s.slots[f.Slot], f.Error)
		progressed = true
	}
	for _, id := range rd.Free {
		s.release(s.slots[id])
		progressed = true
	}
	if len(rd.Release) > 0 {
		s.releaseIdle(rd.Release)
		progressed = true
	}
	admitted := s.admitRound(rd)
	// Admission trims with the incoming prefix in view. Do not let a
	// simultaneous timer wake discard it before lookup.
	if rd.trim && !admitted {
		s.trimSnapshots(nil, -1)
	}
	progressed = admitted || progressed
	progressed = s.advance(rd) || progressed
	for _, slot := range s.slots {
		if slot == nil || slot.request == nil {
			continue
		}
		slot.request.admittedConstrained = false
		if s.r.follows() {
			// No caller reads a follower's responses.
			slot.request.responses = nil
		}
	}
	return progressed
}

// admitRound gives the round's requests their slots, in order, and reports
// whether it admitted any.
func (s *batchScheduler) admitRound(rd *round) bool {
	admitted := false
	for _, req := range rd.requests {
		if !s.busy() {
			mlx.ResetPeakMemory()
		}
		admitted = s.admit(req) || admitted
	}
	for _, pending := range rd.pending {
		admitted = s.admit(pending) || admitted
	}
	return admitted
}

// admit places a request in the slot selectSlot picks. A runner alone rejects
// a caller who has already left; a split admits what its round names on every
// rank and cancels such a caller in the next round.
func (s *batchScheduler) admit(pending queuedRequest) bool {
	if s.r.distributed == nil {
		if err := pending.context().Err(); err != nil {
			pending.reject(err)
			return false
		}
	}
	// Choose the destination before trimming so retention uses the same local
	// cache and peer-checkpoint rules as the request that follows.
	index := s.selectSlot(pending)
	s.trimSnapshots(pending, index)
	switch req := pending.(type) {
	case request:
		s.admitGeneration(req, index)
	case *evaluationRequest:
		s.admitEvaluation(req, index)
	case *speechRequest:
		s.admitSpeech(req)
	default:
		panic("unknown scheduler request type")
	}
	// The first prefix cache is created during admission. Seed the observation
	// before its first forward so that any resulting compression remains visible.
	if s.snapshotTimer == nil {
		s.trimSnapshots(pending, index)
	}
	return true
}

// release returns a finished slot to the pool, closing its responses on the
// rank that took its request.
func (s *batchScheduler) release(slot *batchSlot) {
	if responses := slot.request.request.Responses; responses != nil {
		close(responses)
	}
	slot.request = nil
}

// Generation prefers the longest local match; other requests use the first
// available slot. A completed response still draining to its reader is busy.
// Every rank of a split holds the same tries and picks the same slot.
func (s *batchScheduler) selectSlot(pending queuedRequest) int {
	var keys []uint32
	req, generation := pending.(request)
	if generation {
		keys = effectiveKeyTokens(req.Tokens, req.MediaItems)
	}
	best, bestMatch := -1, -1
	for i, slot := range s.slots {
		if slot != nil && slot.busy() {
			continue
		}
		matched := 0
		if len(keys) > 0 && slot != nil && slot.cache != nil && slot.cache.root != nil {
			plan := slot.cache.prefillPlan(len(req.Tokens), req.MediaItems)
			_, matched = findBestMatch(slot.cache.root, plan.tag(slot.cache.key(keys)))
			matched = plan.restoreOffset(matched)
		}
		if matched > bestMatch {
			best, bestMatch = i, matched
		}
	}
	return best
}

func (s *batchScheduler) admitGeneration(request request, best int) {
	s.keepScratch = false
	if s.r.distributed == nil {
		if err := request.Ctx.Err(); err != nil {
			request.reject(err)
			return
		}
	}
	slot := s.slots[best]
	if slot == nil {
		slot = &batchSlot{id: best}
		s.slots[best] = slot
	}
	if slot.cache == nil {
		targets := s.r.split.Caches(s.r.Model.NewCaches())
		var draft []cache.Cache
		if s.r.spec != nil {
			draft = newDraftCaches(s.r.spec.draft)
		}
		slot.targets = targets
		slot.cache = newPrefixCache(slices.Concat(targets, draft))
		_, slot.cache.alignPrefill = s.r.Model.(snapshotAlignedPrefill)
		slot.cache.limitBytes = s.r.snapshotLimit()
		slot.cache.ranks = s.r.cacheRanks()
		if s.r.spec != nil {
			slot.speculation = s.r.newSlotSpeculation(slot.id, targets, draft)
			slot.cache.draftLookahead = s.r.cache.draftLookahead
		}
	}
	req := &batchRequest{request: request, ctx: context.Background(), admittedConstrained: request.constrained}
	if request.Ctx != nil {
		req.ctx = context.WithoutCancel(request.Ctx)
	}
	if request.JSONDocument {
		m, ok := s.r.Model.(model.GroundingModel)
		if !ok {
			request.reject(fmt.Errorf("model does not support grounding document output"))
			return
		}
		items := make([]*model.PreparedItem, len(request.MediaItems))
		for i, item := range request.MediaItems {
			items[i] = item.item
		}
		var err error
		req.grounding, err = m.NewGrounding(request.Tokens, items)
		if err != nil {
			if req.grounding != nil {
				req.grounding.Close()
			}
			request.reject(err)
			return
		}
	}
	var peers []*prefixCache
	for _, other := range s.slots {
		if other != nil && other != slot && other.cache != nil {
			peers = append(peers, other.cache)
		}
	}
	if req.grounding != nil && len(request.MediaItems) > 0 {
		req.session = slot.cache.beginAt(request.Tokens, request.MediaItems, 0)
	} else {
		req.session = slot.cache.begin(request.Tokens, request.MediaItems, peers...)
	}
	slot.request = req
	if !s.resume(slot) {
		s.startPrefill(slot)
	}
}

// resume starts restoring an admitted slot's prompt from a saved checkpoint
// and reports whether it did; otherwise the caller begins its prompt work.
func (s *batchScheduler) resume(slot *batchSlot) bool {
	if s.r.distributed != nil {
		return s.resumeSplit(slot)
	}
	event, ok := s.chooseRestore(slot)
	if !ok {
		return false
	}
	if err := s.startRestore(event); err != nil {
		slog.Debug("KV disk restore missed; recomputing", "error", err)
		return false
	}
	return true
}

// resumeSplit restores a split's admitted slot from the checkpoint its leader
// finds, reading each rank's layers at once. Ranks read their own disks, so
// they resume only if all of them read it; otherwise all begin the prompt from
// what their tries hold, as after a failed restore. It reports whether the
// slot's prompt work has begun.
func (s *batchScheduler) resumeSplit(slot *batchSlot) bool {
	tokens := 0
	if !s.r.follows() {
		if event, ok := s.chooseRestore(slot); ok {
			tokens = event.Tokens
		}
	}
	if tokens = s.r.leaderInt(tokens); tokens == 0 {
		return false
	}
	index := 2 * slot.id
	c := slot.cache
	if slot.evaluation != nil {
		index, c = index+1, slot.scoreCache
	}
	read := false
	if err := s.startRestore(checkpointRestoreStart{Slot: index, Tokens: tokens}); err == nil {
		event, _ := s.restoreProgress(slot)
		read = event.Restored
	} else {
		slog.Debug("KV disk restore missed; recomputing", "error", err)
		c.freeAll()
		c.activePath = []*trieNode{c.root}
	}
	if err := s.finishRestore(checkpointRestoreFinished{Slot: index, Restored: s.r.everyRank(read)}); err != nil {
		if slot.evaluation != nil {
			s.finishEvaluation(slot, err)
		} else {
			s.finish(slot, err)
		}
	}
	return true
}

// splitCheckpointInterval paces a split's disk upkeep. Its ranks release idle
// state only on the leader's proposal, so a due release would otherwise wake
// them at once, round after round, until every rank has saved it.
const splitCheckpointInterval = time.Second

// checkpointTimer is when this rank's disk upkeep next needs it: on a split,
// at most once a splitCheckpointInterval while any is due. I/O completions
// still wake it at once.
func (s *batchScheduler) checkpointTimer() <-chan time.Time {
	timer := s.r.checkpoints.timer()
	if timer != nil && s.r.control != nil {
		return time.After(splitCheckpointInterval)
	}
	return timer
}

// maintainCheckpoints advances this rank's disk writes. A runner alone
// releases the idle state they made restorable; a split's leader proposes it
// for the next round, at most once an interval while other ranks still write,
// and the other ranks wait for that.
func (s *batchScheduler) maintainCheckpoints() {
	p := s.r.checkpoints
	if p == nil {
		return
	}
	caches := s.cacheSlots()
	release := p.maintain(caches)
	switch {
	case s.r.control == nil:
		p.release(caches, release)
	case !s.r.follows() && len(release) > 0 && time.Since(s.releaseAsked) >= splitCheckpointInterval:
		s.releases, s.releaseAsked = release, time.Now()
	}
}

// releaseIdle releases those of a split leader's proposed idle slots that
// every rank has saved. A slot a rank is still saving waits for the leader to
// propose it again; one a rank cannot save stays in memory.
func (s *batchScheduler) releaseIdle(proposed []int) {
	caches := s.cacheSlots()
	states := make([]int, len(proposed))
	for i, index := range proposed {
		states[i] = s.r.checkpoints.releaseState(caches, index)
	}
	states = s.r.leastEach(states)
	var agreed, kept []int
	for i, index := range proposed {
		switch states[i] {
		case releaseSaved:
			agreed = append(agreed, index)
		case releaseNever:
			kept = append(kept, index)
		}
	}
	s.r.checkpoints.release(caches, agreed)
	s.r.checkpoints.keep(caches, kept)
}

// A checkpoint is identified by a prefix of the already admitted request, not
// by a rank-local filename. Request identity and slot assignment are shared by
// ranks; the prefix length selects the same tokens and media on each one.
// Slot uses cacheSlots numbering: generation at slot*2, scoring at slot*2+1.
type checkpointRestoreStart struct {
	Slot   int
	Tokens int
}

type checkpointRestoreFinished struct {
	Slot     int
	Restored bool
}

func (s *batchScheduler) chooseRestore(slot *batchSlot) (checkpointRestoreStart, bool) {
	index := 2 * slot.id
	var session *cacheSession
	var maxReuse int
	if slot.evaluation != nil {
		session = slot.evaluation.state.session
		if session == nil {
			return checkpointRestoreStart{}, false
		}
		index++
		maxReuse = len(session.inputs)
	} else {
		// Grounding must capture image features during prefill; KV alone
		// cannot restore that request state.
		if slot.request.grounding != nil && len(slot.request.request.MediaItems) > 0 {
			return checkpointRestoreStart{}, false
		}
		session = slot.request.session
		maxReuse = len(session.inputs) - 1
	}
	d := s.r.checkpoints.open(session.cache)
	saved := d.findRestore(session.cache, session.inputs, session.items, maxReuse, len(session.inputs)-len(session.remaining))
	if saved == nil {
		return checkpointRestoreStart{}, false
	}
	return checkpointRestoreStart{Slot: index, Tokens: len(saved.record.Keys)}, true
}

func (s *batchScheduler) startRestore(event checkpointRestoreStart) error {
	slot := s.slots[event.Slot/2]
	var session *cacheSession
	if event.Slot%2 == 0 {
		session = slot.request.session
	} else {
		session = slot.evaluation.state.session
	}
	d := s.r.checkpoints.open(session.cache)
	p := d.restore(session.cache, session.inputs, session.items, event.Tokens, event.Tokens-1)
	if p == nil {
		return fmt.Errorf("checkpoint for cache slot %d at token %d unavailable", event.Slot, event.Tokens)
	}
	if event.Slot%2 == 0 {
		slot.request.restore = p
	} else {
		slot.evaluation.state.restore = p
	}
	return nil
}

// restoreProgress reports only local readiness. A split must combine all ranks'
// reports before applying one shared completion; a local miss cannot authorize
// one rank to prefill while another rank resumes decoding.
func (s *batchScheduler) restoreProgress(slot *batchSlot) (checkpointRestoreFinished, bool) {
	index := 2 * slot.id
	var p *checkpointRestore
	var ctx context.Context
	if slot.evaluation != nil {
		index++
		p, ctx = slot.evaluation.state.restore, slot.evaluation.request.ctx
	} else {
		p, ctx = slot.request.restore, slot.request.request.Ctx
	}
	var done bool
	var err error
	if s.r.restoreAllLayers {
		done, err = p.stepAll(ctx)
	} else {
		done, err = p.step(ctx)
	}
	if done && err != nil {
		slog.Debug("KV disk restore missed; recomputing", "error", err)
	}
	return checkpointRestoreFinished{Slot: index, Restored: err == nil}, done
}

// finishRestore applies one completion for a slot's restore, then begins its
// prompt work. A caller who left is noticed by the next round, alike on every
// rank of a split.
func (s *batchScheduler) finishRestore(event checkpointRestoreFinished) error {
	slot := s.slots[event.Slot/2]
	var p *checkpointRestore
	if event.Slot%2 == 0 {
		p = slot.request.restore
	} else {
		p = slot.evaluation.state.restore
	}
	if event.Restored {
		if err := p.commit(); err != nil {
			return fmt.Errorf("checkpoint for cache slot %d: %w", event.Slot, err)
		}
	}
	p.close(event.Restored)
	if event.Slot%2 != 0 {
		evaluation := slot.evaluation.state
		evaluation.restore = nil
		evaluation.session = slot.scoreCache.beginScore(evaluation.input.Tokens, evaluation.session.items)
		evaluation.preparePrefill()
		return nil
	}
	req := slot.request
	req.restore = nil
	req.session = slot.cache.begin(req.request.Tokens, req.request.MediaItems)
	s.startPrefill(slot)
	return nil
}

func (s *batchScheduler) startPrefill(slot *batchSlot) {
	req := slot.request
	req.media = s.r.openMedia(req.request)
	req.spec = slot.speculation.open(req.request, req.media.rowLayout())
	req.prefill = s.r.newPrefill(req.session, req.spec, req.media)
	if req.grounding != nil && len(req.request.MediaItems) > 0 {
		req.media.grounding = req.grounding
		req.prefill.grounding = req.grounding
	}
}

func (s *batchScheduler) finish(slot *batchSlot, err error) {
	req := slot.request
	if req.finished {
		return
	}
	if req.restore != nil {
		req.restore.close(false)
		req.restore = nil
	}
	if req.decoder != nil {
		results, _, drainErr := req.decoder.drain()
		if req.grounding != nil && err == nil {
			err = drainErr
		}
		for _, result := range results {
			req.session.outputs = append(req.session.outputs, result.Token.Int())
		}
		req.decoder.close()
	} else if req.prefill != nil {
		req.prefill.stop()
	}
	if req.output != nil {
		s.r.Sampler.Remove(slot.id)
	}
	req.spec.close()
	if req.spec != nil && req.spec.failedVerification {
		// Discard uncommitted writes. Previously saved prefixes remain available on retry.
		slot.cache.switchToPath([]*trieNode{slot.cache.root}, 0)
	} else {
		if req.grounding != nil && len(req.request.MediaItems) > 0 {
			// Generated embeddings depend on selections absent from token keys.
			// Retain only prompt KV, including the drafter's look-ahead boundary.
			limit := min(slot.cache.minCacheOffset(), max(0, len(req.session.inputs)-slot.cache.draftLookahead))
			slot.cache.rewind(limit)
			slot.cache.alignCaches()
		}
		req.session.close()
		if err == nil {
			s.r.checkpoints.completed(req.session)
		}
	}
	if slog.Default().Enabled(req.ctx, logutil.LevelTrace) {
		slot.cache.dumpTree()
	}
	req.media.close()
	req.request.Grammar.close()
	var responses []CompletionResponse
	if err == nil && req.grounding != nil {
		err = req.request.Ctx.Err()
	}
	if err == nil {
		final := req.output.finish()
		if req.grounding != nil {
			var document string
			document, err = req.grounding.Document(req.session.outputs[:req.output.generated], final.DoneReason != 0)
			if err == nil {
				responses, err = documentResponses(document, final)
			}
		} else {
			responses = []CompletionResponse{final}
		}
	}
	if req.grounding != nil {
		req.grounding.Close()
		req.grounding = nil
	}
	req.finished = true
	if err != nil {
		req.responses = append(req.responses, CompletionResponse{Error: completionStatusError(err)})
	} else {
		req.responses = append(req.responses, responses...)
	}
	slog.Debug("MLX batch request finished", "slot", slot.id, "memory", mlx.Memory{})
}

// advance runs restore, prefill, evaluation, speech and decode under the
// round's decisions.
func (s *batchScheduler) advance(rd *round) bool {
	progressed := false
	// At most one generation prompt chunk, disk restore step or
	// scoring/embedding forward per decode round. Rotate across both kinds so
	// neither can starve the other.
	for n := range len(s.slots) {
		i := (s.nextPrefill + n) % len(s.slots)
		slot := s.slots[i]
		if slot != nil && slot.evaluation != nil {
			s.nextPrefill = (i + 1) % len(s.slots)
			s.drafting.interrupt()
			s.stepEvaluation(slot)
			progressed = true
			break
		}
		if slot != nil && slot.request != nil && slot.request.restore != nil {
			if event, ready := s.restoreProgress(slot); ready {
				if err := s.finishRestore(event); err != nil {
					s.finish(slot, err)
				}
			}
			progressed = true
			s.nextPrefill = (i + 1) % len(s.slots)
			break
		}
		if slot == nil || slot.request == nil || slot.request.finished || slot.request.prefill == nil {
			continue
		}
		req := slot.request
		s.drafting.interrupt()
		before := req.prefill.progress()
		ready, err := req.prefill.step()
		progressed = progressed || req.prefill.progress() != before
		s.nextPrefill = (i + 1) % len(s.slots)
		if err != nil {
			s.finish(slot, err)
			break
		}
		if ready {
			if req.promptEval == 0 {
				req.promptEval = time.Since(req.prefill.started)
			}
			// Compilation runs concurrently; do not block the MLX worker waiting
			// on it. A round only learns a compile's state for the slots it
			// observed, so a constrained request waits out its admission round.
			if slices.Contains(rd.Waiting, slot.id) || req.admittedConstrained {
				break
			}
			progressed = true
			req.grammar, err = req.request.Grammar.resolve(req.ctx)
			if err != nil {
				s.finish(slot, err)
				break
			}
			// Include final cache settlement, but exclude the grammar wait.
			started := time.Now()
			seed := req.prefill.seed()
			req.promptEval += time.Since(started)
			s.r.Sampler.Add(slot.id, req.request.SamplerOpts, req.request.Tokens)
			if req.grounding != nil && len(req.request.MediaItems) > 0 {
				req.decoder = newGroundingDecoder(s.r, slot.id, req.spec, slot.targets, seed, req.prefill.position, req.media.rowLayout(), req.grounding)
			} else if req.spec != nil {
				req.decoder = req.spec.decoder(seed, req.prefill.position, req.grammar)
			} else {
				req.decoder = s.r.pipelinedDecoder(slot.id, nil, slot.targets, seed.ExpandDims(-1), req.prefill.position, req.media.rowLayout(), req.grammar)
			}
			req.output = newGenerationOutput(s.r, req.request, req.session, req.promptEval)
			req.prefill = nil
		}
		break
	}
	if s.decodeSpeech() {
		s.drafting.interrupt()
		progressed = true
	}
	var ready []*batchSlot
	active := 0
	hasGrounding := false
	for _, slot := range s.slots {
		if slot == nil || slot.request == nil || slot.request.finished {
			continue
		}
		active++
		req := slot.request
		if req.prefill == nil && req.restore == nil && !slices.Contains(rd.Blocked, slot.id) {
			ready = append(ready, slot)
			if _, ok := slot.request.decoder.(*groundingDecoder); ok {
				hasGrounding = true
			}
		}
	}
	if len(ready) == 0 {
		s.drafting.reset()
		return progressed
	}
	var err error
	if hasGrounding {
		err = s.decodeWithGrounding(ready, active)
	} else {
		err = s.decode(ready, active)
	}
	if err != nil {
		// Cache compatibility is checked before a shared forward writes state.
		// Fail this cohort without leaving an idle HTTP server waiting forever.
		for _, slot := range ready {
			s.finish(slot, err)
		}
	}
	return true
}

func (s *batchScheduler) emit(slot *batchSlot, results []sample.Result, err error) {
	req := slot.request
	if err != nil {
		s.finish(slot, err)
		return
	}
	before := req.output.generated
	responses, done := req.output.consume(results)
	req.responses = append(req.responses, responses...)
	if done {
		s.finish(slot, nil)
	} else if req.output.generated/256 != before/256 {
		mlx.ClearCache()
	}
}

// decodeWithGrounding advances grounding rows individually before ordinary rows.
// Keep ready intact so the caller can fail the complete cohort on an error.
func (s *batchScheduler) decodeWithGrounding(ready []*batchSlot, active int) error {
	ordinary := make([]*batchSlot, 0, len(ready))
	for _, slot := range ready {
		if d, ok := slot.request.decoder.(*groundingDecoder); ok {
			s.drafting.interrupt()
			results, err := d.next(slot.request.output.limit - slot.request.output.generated)
			s.emit(slot, results, err)
		} else {
			ordinary = append(ordinary, slot)
		}
	}
	if len(ordinary) == 0 {
		s.drafting.reset()
		return nil
	}
	return s.decode(ordinary, active)
}

// decode advances ordinary ready requests, grouping equal-length speculative
// rounds for a shared target forward when multiple requests are active.
// Proposals, sampling and rollback still belong to each request. Plain rows keep
// their pipelined forward; no request waits for a peer to choose the same depth.
func (s *batchScheduler) decode(ready []*batchSlot, active int) error {
	// A prefilling or backpressured peer still affects decode costs. Only a
	// request running alone may use and train its isolated depth controller.
	if active == 1 {
		s.drafting.reset()
		slot := ready[0]
		req := slot.request
		results, err := req.decoder.next(req.output.limit - req.output.generated)
		s.emit(slot, results, err)
		return nil
	}
	if s.r.spec == nil {
		return s.decodePlain(ready)
	}
	type group struct {
		slots  []*batchSlot
		rounds []draftRound
	}
	controller := s.drafting.begin(ready)
	depth := 0
	if controller != nil {
		depth = controller.scheduled
		if s.r.distributed != nil {
			// Each rank times rounds on its own clock; the leader's picks the
			// batch's depth for all of them.
			depth = s.r.leaderInt(depth)
		}
	}
	var groups []group
	var plain []*batchSlot
	for _, slot := range ready {
		req := slot.request
		d, ok := req.decoder.(*speculativeDecoder)
		limit := 0
		if ok {
			limit = d.s.limit
			if controller != nil && d.s.enabled {
				limit = depth
			}
		}
		if !ok || limit == 0 {
			plain = append(plain, slot)
			continue
		}
		// Keep the isolated depth controller's timings free of peer work.
		// Batch depth selection never changes the isolated controller's limit.
		d.s.lastRoundStart = time.Time{}
		d.s.prevDrafts, d.s.roundDrafts = -1, -1
		if d.inner != nil {
			s.drafting.interrupt()
			results, err := d.resume()
			if err == nil {
				d.advance(results[len(results)-1])
			}
			s.emit(slot, results, err)
			continue
		}
		remaining := req.output.limit - req.output.generated
		candidates := d.s.drafter.propose(d.current.Token, min(limit, remaining-1))
		if candidates == nil {
			s.drafting.interrupt()
			plain = append(plain, slot)
			continue
		}
		mlx.AsyncEval(candidates.Arrays()...)
		n := candidates.tokens.Dim(1)
		if n != limit {
			s.drafting.interrupt()
		}
		i := slices.IndexFunc(groups, func(g group) bool { return g.rounds[0].candidates.tokens.Dim(1) == n })
		if i < 0 {
			i = len(groups)
			groups = append(groups, group{})
		}
		groups[i].slots = append(groups[i].slots, slot)
		groups[i].rounds = append(groups[i].rounds, draftRound{d.s, &d.position, d.current, candidates, d.grammar})
	}
	for _, g := range groups {
		cutRounds(g.rounds)
		outcomes := s.r.acceptDrafts(g.rounds)
		for i, out := range outcomes {
			d := g.slots[i].request.decoder.(*speculativeDecoder)
			if out.err == nil {
				d.s.recordRound(g.rounds[i].candidates.tokens.Dim(1), out.accepted)
				if controller != nil {
					evidence := controller.acc
					if controller.block {
						evidence = d.s.depth.acc
					}
					evidence.observe(out.observed, out.accepted)
				}
				d.advance(out.results[len(out.results)-1])
			}
			s.emit(g.slots[i], out.results, out.err)
		}
	}
	err := s.decodePlain(plain)
	if err != nil {
		s.drafting.reset()
	}
	if controller != nil && !s.drafting.started.IsZero() {
		// Draining a parked pipeline does not execute the scheduled probe.
		// Hold its depth until a complete round consumes it.
		s.drafting.next(controller)
	}
	return err
}

// decodePlain advances pipelined rows together, including requests whose draft
// head is parked or disabled by their sampling options.
func (s *batchScheduler) decodePlain(ready []*batchSlot) error {
	var slots []*batchSlot
	var decoders []*pipelinedDecoder
	for _, slot := range ready {
		var d *pipelinedDecoder
		switch decoder := slot.request.decoder.(type) {
		case *speculativeDecoder:
			d = decoder.pipeline()
		case *pipelinedDecoder:
			d = decoder
		}
		if d.err != nil {
			s.finish(slot, d.err)
			continue
		}
		slots = append(slots, slot)
		decoders = append(decoders, d)
	}
	if len(slots) == 0 {
		return nil
	}
	ids := make([]*mlx.Array, len(slots))
	offsets, lengths := make([]int32, len(slots)), make([]int32, len(slots))
	owners := make([][]cache.Cache, len(slots))
	slotIDs := make([]int, len(slots))
	var layout []any
	for i, d := range decoders {
		ids[i] = d.pending.Token
		offsets[i], lengths[i] = int32(d.position), 1
		owners[i], slotIDs[i] = d.caches, d.slotID
		if len(d.layout) > 0 {
			if layout == nil {
				layout = make([]any, len(slots))
			}
			layout[i] = d.layout[0]
		}
	}
	layers, err := cache.Batch(owners)
	if err != nil {
		return err
	}
	tokens := mlx.Concatenate(ids, 0).Reshape(len(slots), 1)
	b := &batch.Batch{InputIDs: tokens, SeqOffsets: offsets, SeqQueryLens: lengths, Layout: layout}
	hidden, aux := s.r.Model.Forward(b, layers)
	masked := false
	for _, d := range decoders {
		masked = masked || s.r.grammarEngine.hasGrammar(d.grammars)
	}
	logits := s.r.shortListUnembed(hidden, masked, slotIDs...)
	constrained := false
	for i, d := range decoders {
		if d.spec != nil {
			d.spec.committed(tokens.Slice(mlx.Slice(i, i+1), mlx.Slice()), aux.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()), d.position, nil)
		}
		d.position++
		constrained = constrained || s.r.grammarEngine.hasGrammar(d.grammars)
	}
	if constrained {
		rows := make([]*mlx.Array, len(decoders))
		for i, d := range decoders {
			rows[i] = d.constrain(logits.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()), d.pending.Token)
		}
		logits = mlx.Concatenate(rows, 0)
	}
	next := s.r.sampleTokens(slotIDs, logits.Squeeze(1))
	arrays := next.Arrays()
	for _, layer := range layers {
		if layer != nil {
			arrays = append(arrays, layer.State()...)
		}
	}
	// Finish compact state copies even if a reader stalls before its next round.
	mlx.AsyncEval(arrays...)
	logutil.Trace("mlx batch decode", "rows", len(slots), "slots", slotIDs, "offsets", offsets)
	for i, slot := range slots {
		d := decoders[i]
		previous := d.pending
		d.pending = sampleRow(next, i)
		d.scope.Attach(d.pending.Arrays()...)
		d.scope.Detach(previous.Arrays()...)
		if spec, ok := slot.request.decoder.(*speculativeDecoder); ok {
			spec.batched(previous)
		}
		s.emit(slot, []sample.Result{previous}, nil)
	}
	return nil
}

func sampleRow(result sample.Result, row int) sample.Result {
	slice := func(a *mlx.Array) *mlx.Array {
		if a == nil {
			return nil
		}
		return a.Slice(mlx.Slice(row, row+1), mlx.Slice())
	}
	return sample.Result{Token: result.Token.Slice(mlx.Slice(row, row+1)), Logprob: slice(result.Logprob), TopTokens: slice(result.TopTokens), TopLogprobs: slice(result.TopLogprobs)}
}

// New slots use the last successful observation or its failure fallback.
// Until retention has observed memory, preserve the fixed per-slot allowance.
func (r *Runner) snapshotLimit() int64 {
	if r.snapshotLimitBytes != 0 {
		return r.snapshotLimitBytes
	}
	return maxPagedOutBytes / int64(max(1, r.parallel))
}

// cacheSlots keeps stable addresses for generation and scoring caches, even
// before a slot has been allocated. A replay uses slot*2 and slot*2+1.
func (s *batchScheduler) cacheSlots() []*prefixCache {
	caches := make([]*prefixCache, 2*len(s.slots))
	for i, slot := range s.slots {
		if slot != nil {
			caches[2*i], caches[2*i+1] = slot.cache, slot.scoreCache
		}
	}
	return caches
}

func (s *batchScheduler) hasPrefixCache() bool {
	for _, slot := range s.slots {
		if slot != nil && (slot.cache != nil || slot.scoreCache != nil) {
			return true
		}
	}
	return false
}
