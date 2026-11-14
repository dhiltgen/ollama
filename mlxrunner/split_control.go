package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

// controlTimeout bounds how long a split's ranks wait to connect, which they
// do once each has loaded its share of the model.
func controlTimeout() time.Duration { return envconfig.LoadTimeout() }

// listenControl opens the leader's control address before any rank loads, so
// the others can connect as soon as they finish.
func listenControl(addr string) (net.Listener, error) {
	return net.Listen("tcp", addr)
}

// connectControl links the leader to every other rank, after this rank has
// loaded. The leader serves on ln; the others connect to addr.
func (r *Runner) connectControl(ln net.Listener, addr string) error {
	if r.follows() {
		link, err := followRounds(addr, r.distributed.Rank(), r.prepareRound)
		if err != nil {
			return fmt.Errorf("connect to split leader: %w", err)
		}
		r.control = link
	} else {
		link, err := serveRounds(ln, r.leader(), splitRankLost)
		if err != nil {
			return fmt.Errorf("connect split ranks: %w", err)
		}
		r.control = link
	}
	slog.Info("split rounds connected", "leads", !r.follows())
	return nil
}

// httpRounds carries a split's rounds from its leader to the other ranks,
// which apply them in the order the leader sent them. The leader sends each
// round before applying it and never waits for the others to take it, so a
// round reaches them while the previous one still runs. The ranks' tensors
// move over NCCL, but a rank waiting in an NCCL collective spins its GPU, so
// the rounds that wake an idle split travel on the host: over HTTP, the way
// the API streams responses, each follower GETs the leader's /rounds and reads
// one JSON line per round.
type httpRounds struct {
	// The leader's side.
	server *http.Server
	mu     sync.Mutex
	// streams are the followers' open responses, written only by send.
	streams []*roundStream
	// joined marks the follower ranks that have connected.
	joined []bool
	closed bool

	// A follower's side: its leader's rounds, prepared to apply.
	rounds chan received
	body   io.Closer
}

type roundStream struct {
	w  http.ResponseWriter
	rc *http.ResponseController
	// done ends the follower's handler; only the leader's side closes it.
	done chan struct{}
}

type received struct {
	round *round
	err   error
}

// splitRankLost stops a leader whose follower has gone: every collective would
// wait on it, possibly on another machine where its process no longer runs.
func splitRankLost(rank int) {
	slog.Error("split rank disconnected; stopping the split", "rank", rank)
	// The server reports a runner's last status-error line as its failure.
	fmt.Fprintf(os.Stderr, "error: split rank %d disconnected\n", rank)
	os.Exit(1)
}

// serveRounds serves rounds on ln until follower ranks 0 through followers-1
// have each connected once. lost hears of a follower that drops its stream
// before the leader ends it.
func serveRounds(ln net.Listener, followers int, lost func(rank int)) (*httpRounds, error) {
	l := &httpRounds{joined: make([]bool, followers)}
	joined := make(chan *roundStream)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /rounds", func(w http.ResponseWriter, req *http.Request) {
		rank, err := strconv.Atoi(req.URL.Query().Get("rank"))
		if err != nil || rank < 0 || rank >= followers {
			http.Error(w, "unknown split rank", http.StatusBadRequest)
			return
		}
		l.mu.Lock()
		taken := l.joined[rank]
		l.joined[rank] = true
		l.mu.Unlock()
		if taken {
			http.Error(w, "split rank already connected", http.StatusConflict)
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		s := &roundStream{w: w, rc: http.NewResponseController(w), done: make(chan struct{})}
		if s.rc.Flush() != nil {
			return
		}
		select {
		case joined <- s:
		case <-req.Context().Done():
			return
		}
		// The leader writes this response until it closes done, so the
		// handler outlives every write.
		select {
		case <-s.done:
		case <-req.Context().Done():
			l.mu.Lock()
			ended := l.closed
			l.mu.Unlock()
			if !ended {
				lost(rank)
			}
			<-s.done
		}
	})
	l.server = &http.Server{Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	go func() { _ = l.server.Serve(ln) }()
	timeout := time.After(controlTimeout())
	for len(l.streams) < followers {
		select {
		case s := <-joined:
			l.streams = append(l.streams, s)
		case <-timeout:
			l.close()
			return nil, fmt.Errorf("%d of %d split ranks connected", len(l.streams), followers)
		}
	}
	return l, nil
}

// followRounds connects rank to the leader's rounds and prepares each one
// ahead of the scheduler, off the MLX thread.
func followRounds(addr string, rank int, prepare func(*round) error) (*httpRounds, error) {
	client := &http.Client{Transport: &http.Transport{ResponseHeaderTimeout: controlTimeout()}}
	url := fmt.Sprintf("http://%s/rounds?rank=%d", addr, rank)
	deadline := time.Now().Add(controlTimeout())
	var resp *http.Response
	for {
		var err error
		resp, err = client.Get(url)
		if err == nil {
			break
		}
		if time.Now().After(deadline) {
			return nil, err
		}
		time.Sleep(100 * time.Millisecond)
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("split leader: %s", resp.Status)
	}
	// A follower prepares rounds up to 64 ahead of its scheduler.
	l := &httpRounds{rounds: make(chan received, 64), body: resp.Body}
	go l.follow(resp.Body, prepare)
	return l, nil
}

// follow reads the leader's rounds until its stream ends. A follower without
// its leader has nothing left to run.
func (l *httpRounds) follow(body io.Reader, prepare func(*round) error) {
	dec := json.NewDecoder(body)
	for {
		var rd round
		err := dec.Decode(&rd)
		if err == io.EOF {
			l.rounds <- received{err: errSplitEnded}
			return
		}
		if err == nil {
			err = prepare(&rd)
		}
		if err != nil {
			slog.Info("split leader disconnected", "error", err)
			l.rounds <- received{err: errors.Join(errSplitLeaderLost, err)}
			return
		}
		l.rounds <- received{round: &rd}
	}
}

var (
	errSplitLeaderLost = errors.New("lost the split's leader")
	// errSplitEnded is a leader ending its stream as it stops.
	errSplitEnded = errors.New("the split's leader stopped")
)

// send writes rd to every follower's stream.
func (l *httpRounds) send(rd *round) error {
	line, err := json.Marshal(rd)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return errors.New("split rounds closed")
	}
	for _, s := range l.streams {
		_, err := s.w.Write(line)
		if err == nil {
			err = s.rc.Flush()
		}
		if err != nil {
			return fmt.Errorf("send split round: %w", err)
		}
	}
	return nil
}

// receive returns the leader's next round, prepared to apply, or none once
// wake or timer fires first: this rank's own disk writes need a turn.
func (l *httpRounds) receive(ctx context.Context, wake <-chan struct{}, timer <-chan time.Time) (*round, error) {
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case got := <-l.rounds:
		return got.round, got.err
	case <-wake:
	case <-timer:
	}
	return nil, nil
}

func (l *httpRounds) close() {
	if l == nil {
		return
	}
	if l.body != nil {
		l.body.Close()
	}
	if l.server == nil {
		return
	}
	l.mu.Lock()
	if !l.closed {
		l.closed = true
		for _, s := range l.streams {
			close(s.done)
		}
	}
	l.mu.Unlock()
	// Let the handlers end their responses, so followers read a stopping
	// leader rather than a lost one.
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if l.server.Shutdown(ctx) != nil {
		l.server.Close()
	}
}

// prepareRound readies a follower's copies of the round's requests. Only the
// leader constrains output, so a follower compiles no grammar.
func (r *Runner) prepareRound(rd *round) error {
	for _, admit := range rd.Admit {
		req := request{CompletionRequest: admit, Ctx: context.Background(), SamplerOpts: samplerOptions(admit), constrained: constrained(admit)}
		req.Format = nil
		if err := r.Prepare(&req); err != nil {
			return fmt.Errorf("prepare the leader's request: %w", err)
		}
		rd.requests = append(rd.requests, req)
	}
	for _, wire := range rd.Evaluate {
		eval, err := r.followEvaluation(wire)
		if err != nil {
			return fmt.Errorf("prepare the leader's evaluation: %w", err)
		}
		rd.pending = append(rd.pending, eval)
	}
	return nil
}

// followEvaluation is a follower's copy of the leader's evaluation: the same
// input and forwards, with nothing to deliver. It evaluates what it consumes,
// so the forward's collectives run on this rank too.
func (r *Runner) followEvaluation(wire evaluationWire) (*evaluationRequest, error) {
	var open func(*batchSlot, []*prefixCache) (*evaluationState, error)
	var tokens []int32
	var items []mediaItem
	switch {
	case wire.Embed != nil:
		prepared, embedItems, err := r.prepareEmbed(*wire.Embed)
		if err != nil {
			return nil, err
		}
		tokens, items = prepared.Tokens, embedItems
		open = func(slot *batchSlot, peers []*prefixCache) (*evaluationState, error) {
			return r.openEvaluation(slot, prepared, items, func(hidden *mlx.Array) error {
				mlx.Eval(hidden)
				return nil
			}, peers...), nil
		}
	case wire.Score != nil:
		row := *wire.Score
		tokens = row.Tokens
		input := &model.PreparedRequest{Tokens: row.Tokens, ScorePrefix: row.Prefix}
		open = func(slot *batchSlot, peers []*prefixCache) (*evaluationState, error) {
			p := r.openEvaluation(slot, input, nil, func(hidden *mlx.Array) error {
				mlx.Eval(r.scoreCandidates(hidden, row.Tokens, row.Candidates))
				return nil
			}, peers...)
			p.keepScratch = true
			return p, nil
		}
	default:
		return nil, errors.New("evaluation of an unknown kind")
	}
	// No caller waits on a follower's evaluation; done holds its one result.
	return &evaluationRequest{ctx: context.Background(), tokens: tokens, items: items, open: open, done: make(chan error, 1)}, nil
}
