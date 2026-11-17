package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// admitPending admits the requests already waiting, as many as slots are free.
func (s *batchScheduler) admitPending() bool {
	admitted := false
	for range s.freeAfter(&round{}) {
		select {
		case pending := <-s.r.Requests:
			admitted = s.admit(pending) || admitted
		default:
			return admitted
		}
	}
	return admitted
}

// step runs one scheduler iteration with the requests already admitted,
// then advances checkpoint writes as the scheduler loop does.
func (s *batchScheduler) step() bool {
	rd := s.observe()
	rd.Release, s.releases = s.releases, nil
	progressed := s.apply(rd)
	s.maintainCheckpoints()
	return progressed
}

// A round learns a grammar's compile state only for the slots it observed, so
// a constrained request ready in the round that admits it waits that round
// instead of blocking on the compile, on every rank alike.
func TestConstrainedAdmissionWaitsARound(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{
			Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 1, contextLength: 4096,
			Requests: make(chan queuedRequest, 1),
		}
		r.cache = newPrefixCache(m.NewCaches())
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer func() {
			if slot := s.slots[0]; slot != nil {
				mlx.Scoped(func() {
					s.finish(slot, context.Canceled)
					s.release(slot)
				})
				slot.cache.close()
			}
			r.Sampler.Free()
		}()

		req := request{
			CompletionRequest: CompletionRequest{Prompt: "3", Options: api.Options{NumPredict: 4}},
			Ctx:               context.Background(), Responses: make(chan CompletionResponse, 8),
		}
		req.SamplerOpts = samplerOptions(req.CompletionRequest)
		if err := r.Prepare(&req); err != nil {
			t.Fatal(err)
		}
		// The test runner has no grammar engine; the round's format is what
		// every rank decides on.
		req.Format = json.RawMessage(`{"type":"json_schema","json_schema":{"type":"object"}}`)
		r.Requests <- req

		rd, err := s.plan(context.Background(), nil)
		if err != nil {
			t.Fatal(err)
		}
		mlx.Scoped(func() { s.apply(rd) })
		if s.slots[0].request.decoder != nil {
			t.Fatal("a constrained request decoded in the round that admitted it")
		}
		mlx.Scoped(func() { s.step() })
		if s.slots[0].request.decoder == nil {
			t.Fatal("a constrained request never left prefill")
		}
	})
}

// A follower rebuilds an evaluation from its wire form, so a split's leader
// turns away one that has none instead of running it alone.
func TestSplitRejectsAnEvaluationWithoutAWireForm(t *testing.T) {
	s := &batchScheduler{r: &Runner{control: &httpRounds{}}, slots: make([]*batchSlot, 1)}
	eval := &evaluationRequest{ctx: context.Background(), done: make(chan error, 1)}
	rd := &round{}
	s.take(rd, eval)
	select {
	case err := <-eval.done:
		if err == nil {
			t.Fatal("the evaluation was told it finished")
		}
	default:
		t.Fatal("the evaluation was not turned away")
	}
	if len(rd.Evaluate) != 0 || len(rd.pending) != 0 {
		t.Fatalf("the round took the evaluation: %+v", rd)
	}
}

// replayModel records every forward's rows.
type replayModel struct {
	schedulingModel
	forwards []string
}

func (m *replayModel) Forward(b *batch.Batch, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	m.forwards = append(m.forwards, fmt.Sprint(b.SeqOffsets, b.SeqQueryLens))
	return m.schedulingModel.Forward(b, cs)
}

// A split's follower applies its leader's rounds, as JSON, to its own
// scheduler. Every decision a round leaves out would let the follower's
// forwards drift from the leader's, so they must match exactly through
// admission, batching, a reader falling behind, and a caller leaving.
func TestFollowerReplaysLeaderRounds(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		newRunner := func() (*Runner, *replayModel, *batchScheduler) {
			m := &replayModel{schedulingModel: schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}}
			r := &Runner{
				Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2, contextLength: 4096,
				Requests: make(chan queuedRequest, 4),
			}
			r.cache = newPrefixCache(m.NewCaches())
			return r, m, &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		}
		leader, leaderModel, leaderScheduler := newRunner()
		follower, followerModel, followerScheduler := newRunner()
		defer func() {
			for _, s := range []*batchScheduler{leaderScheduler, followerScheduler} {
				for _, slot := range s.slots {
					if slot != nil {
						slot.cache.close()
					}
				}
				s.r.Sampler.Free()
			}
		}()

		submit := func(ctx context.Context, prompt string, n int) request {
			req := request{
				CompletionRequest: CompletionRequest{Prompt: prompt, Options: api.Options{NumPredict: n}},
				Ctx:               ctx, Responses: make(chan CompletionResponse, 1),
			}
			req.SamplerOpts = samplerOptions(req.CompletionRequest)
			if err := leader.Prepare(&req); err != nil {
				t.Fatal(err)
			}
			leader.Requests <- req
			return req
		}
		step := func() {
			rd, err := leaderScheduler.plan(context.Background(), nil)
			if err != nil {
				t.Fatal(err)
			}
			line, err := json.Marshal(rd)
			if err != nil {
				t.Fatal(err)
			}
			var copied round
			if err := json.Unmarshal(line, &copied); err != nil {
				t.Fatal(err)
			}
			if err := follower.prepareRound(&copied); err != nil {
				t.Fatal(err)
			}
			mlx.Scoped(func() { leaderScheduler.apply(rd) })
			mlx.Scoped(func() { followerScheduler.apply(&copied) })
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		a := submit(ctx, "3333", 30)
		for range 3 {
			step()
		}
		b := submit(context.Background(), "55555", 4)
		for i := 0; i < 40 && (leaderScheduler.busy() || len(leader.Requests) > 0); i++ {
			step()
			// Read b throughout, a only at first, so a's reader falls behind.
			select {
			case <-b.Responses:
			default:
			}
			if i < 2 {
				select {
				case <-a.Responses:
				default:
				}
			}
			if i == 12 {
				cancel()
			}
		}
		if leaderScheduler.busy() {
			t.Fatal("requests never finished")
		}
		if !slices.Equal(leaderModel.batches, followerModel.batches) || !slices.Equal(leaderModel.forwards, followerModel.forwards) {
			t.Fatalf("follower forwards %v %v, leader %v %v", followerModel.batches, followerModel.forwards, leaderModel.batches, leaderModel.forwards)
		}
		if !slices.ContainsFunc(leaderModel.batches, func(rows int) bool { return rows > 1 }) {
			t.Fatalf("the requests never decoded together: %v", leaderModel.batches)
		}
	})
}

// A split's other ranks rebuild the leader's evaluations from their wire form
// and run the same forwards, one prompt chunk a round, and a caller who leaves
// mid-prompt ends its evaluation on every rank in the same round.
func TestFollowerReplaysLeaderEvaluations(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		newRunner := func() (*Runner, *replayModel, *batchScheduler) {
			m := &replayModel{schedulingModel: schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}}
			r := &Runner{
				Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2, contextLength: 8192,
				Requests: make(chan queuedRequest, 4),
			}
			r.cache = newPrefixCache(m.NewCaches())
			return r, m, &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		}
		leader, leaderModel, leaderScheduler := newRunner()
		follower, followerModel, followerScheduler := newRunner()
		// The leader sends rounds; the test carries them.
		leader.control = &httpRounds{}
		leader.embedBudget.Store(1 << 40)
		defer func() {
			for _, s := range []*batchScheduler{leaderScheduler, followerScheduler} {
				for _, slot := range s.slots {
					if slot != nil {
						slot.cache.close()
						if slot.scoreCache != nil {
							slot.scoreCache.close()
						}
					}
				}
				s.r.Sampler.Free()
			}
		}()

		// Prompts longer than a prefill chunk take several rounds.
		long := func(n, seed int) []int32 {
			tokens := make([]int32, n)
			for i := range tokens {
				tokens[i] = int32((i*3 + seed) % 7)
			}
			return tokens
		}
		var wg sync.WaitGroup
		var scores [][]float32
		var scoreErr, embedErr, leftErr error
		var embedding embedWireResponse
		wg.Go(func() {
			rows := []scoreRow{{tokens: long(prefillChunkSize()+100, 1), candidates: []int32{2, 5}}, {tokens: []int32{3, 4}, candidates: []int32{1}}}
			scores, _, scoreErr = leader.scoreRows(context.Background(), rows, 0)
		})
		wg.Go(func() { embedding, embedErr = leader.runEmbed(context.Background(), embeddingRequest{Content: "123"}) })
		leaves, leave := context.WithCancel(context.Background())
		defer leave()
		leaving := long(2*prefillChunkSize()+100, 2)
		wg.Go(func() {
			_, _, leftErr = leader.scoreRows(leaves, []scoreRow{{tokens: leaving, candidates: []int32{3}}}, 0)
		})
		// An idle plan waits for a request; the callers returning ends that wait.
		planning, stopPlanning := context.WithCancel(context.Background())
		defer stopPlanning()
		go func() { wg.Wait(); stopPlanning() }()

		cancelled := 0
		for i := 0; ; i++ {
			if i == 200 {
				t.Fatal("evaluations never finished")
			}
			rd, err := leaderScheduler.plan(planning, nil)
			if err != nil {
				break
			}
			line, err := json.Marshal(rd)
			if err != nil {
				t.Fatal(err)
			}
			var copied round
			if err := json.Unmarshal(line, &copied); err != nil {
				t.Fatal(err)
			}
			if err := follower.prepareRound(&copied); err != nil {
				t.Fatal(err)
			}
			cancelled += len(copied.CancelEval)
			mlx.Scoped(func() { leaderScheduler.apply(rd) })
			mlx.Scoped(func() { followerScheduler.apply(&copied) })
			// Leave once the long evaluation has run a chunk.
			for _, slot := range leaderScheduler.slots {
				if slot != nil && slot.evaluation != nil && len(slot.evaluation.state.input.Tokens) == len(leaving) && slot.evaluation.state.position > 0 {
					leave()
				}
			}
		}
		if scoreErr != nil || embedErr != nil {
			t.Fatal(scoreErr, embedErr)
		}
		if !errors.Is(leftErr, context.Canceled) {
			t.Fatalf("the caller who left got %v", leftErr)
		}
		if cancelled != 1 {
			t.Fatalf("rounds ended %d evaluations, want 1", cancelled)
		}
		if len(scores) != 2 || len(scores[0]) != 2 || len(scores[1]) != 1 || len(embedding.Embedding) == 0 {
			t.Fatalf("scores %v, embedding %v", scores, embedding.Embedding)
		}
		if !slices.Equal(leaderModel.forwards, followerModel.forwards) {
			t.Fatalf("follower forwards %v, leader %v", followerModel.forwards, leaderModel.forwards)
		}
		if len(leaderModel.forwards) < 4 {
			t.Fatalf("evaluations ran in %d forwards, want them chunked", len(leaderModel.forwards))
		}
		for _, s := range []*batchScheduler{leaderScheduler, followerScheduler} {
			if s.busy() {
				t.Fatal("an evaluation still holds a slot")
			}
		}
	})
}
