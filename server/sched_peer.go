package server

import (
	"context"
	"errors"
	"math"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/x/cluster"
)

// A rank this daemon serves for another primary is scheduled like any local
// model: its load goes through the pending queue, so the usual fit check and
// eviction apply, and each rank request holds a reference while it runs. It
// keeps no timer of its own; the primary unloads it, or a local load evicts it
// like any idle model.

var errPeerRankUnloaded = errors.New("peer rank was unloaded")

// peerRankModel is the scheduler identity of a served rank. The name is unique
// per run so it never shares a slot with a local load of the same model.
func peerRankModel(runID, name string) *Model {
	return &Model{Name: "peer-rank/" + runID, ShortName: name, Runner: manifest.RunnerMLX}
}

// loadPeerRank schedules a prebuilt rank runner. Like a local request, it
// waits in the queue while the scheduler makes room. It returns once the rank
// process has started, because a rank only becomes ready when every rank in
// its group connects, which includes ranks not yet started. ready receives the
// load's outcome. Ending ctx before the process starts withdraws the load;
// ending life withdraws it at any point, including the wait for the group.
func (s *Scheduler) loadPeerRank(ctx, life context.Context, m *Model, server llm.LlamaServer, numCtx int) (ready <-chan error, err error) {
	loadCtx, cancel := context.WithCancel(life)
	opts := api.DefaultOptions()
	opts.NumCtx = numCtx
	forever := api.Duration{Duration: time.Duration(math.MaxInt64)}
	req := &LlmRequest{
		ctx:             loadCtx,
		model:           m,
		opts:            opts,
		sessionDuration: &forever,
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		server:          server,
		spawned:         make(chan struct{}),
	}
	select {
	case s.pendingReqCh <- req:
	default:
		cancel()
		return nil, ErrMaxQueue
	}
	done := make(chan error, 1)
	go func() {
		// Ending the load's context releases its reference, leaving the rank
		// idle until a rank request uses it.
		defer cancel()
		select {
		case <-req.successCh:
			done <- nil
		case err := <-req.errCh:
			done <- err
		case <-loadCtx.Done():
			done <- loadCtx.Err()
		}
	}()
	select {
	case <-req.spawned:
		return done, nil
	case err := <-done:
		if err == nil {
			err = errors.New("peer rank finished loading before it started")
		}
		return nil, err
	case <-ctx.Done():
		cancel()
		return nil, ctx.Err()
	}
}

// usePeerRank holds a reference on a served rank for one request, like a
// local request on a loaded model; release returns it.
func (s *Scheduler) usePeerRank(ctx context.Context, m *Model) (release func(), err error) {
	s.loadedMu.Lock()
	runner := s.loaded[schedulerModelKey(m)]
	s.loadedMu.Unlock()
	if runner == nil {
		return nil, errPeerRankUnloaded
	}
	useCtx, cancel := context.WithCancel(ctx)
	req := &LlmRequest{ctx: useCtx, model: m, successCh: make(chan *runnerRef, 1), errCh: make(chan error, 1)}
	req.useLoadedRunner(runner, s.finishedReqCh)
	<-req.successCh
	if runner.llama == nil || runner.llama.HasExited() {
		cancel()
		return nil, errPeerRankUnloaded
	}
	return cancel, nil
}

// expireServer unloads the loaded runner served by server as soon as its
// requests finish.
func (s *Scheduler) expireServer(server llm.LlamaServer) {
	s.loadedMu.Lock()
	var runner *runnerRef
	for _, r := range s.loaded {
		if r.llama == server {
			runner = r
			break
		}
	}
	s.loadedMu.Unlock()
	if runner != nil {
		s.expireNow(runner)
	}
}

// peerCapacity is the model memory a new rank for another primary could use
// here: what its GPU has free now plus what loaded models hold there, since a
// rank load evicts them like a local load would (busy ones once their requests
// finish). It is the scheduler's estimate unless read asks for a reading of
// the devices, which a primary does before it refuses a model.
func (s *Scheduler) peerCapacity(ctx context.Context, read bool) cluster.Capacity {
	s.loadedMu.Lock()
	discovery := make([]ml.FilteredRunnerDiscovery, 0, len(s.loaded))
	for _, r := range s.loaded {
		discovery = append(discovery, r)
	}
	s.loadedMu.Unlock()
	gpus, _ := s.freeGPUs(ctx, discovery, read)
	systemInfo := s.getSystemInfoFn()
	// Counted the way freeGPUs counts it, so a runner is never both free and reclaimable
	held := s.usedByGPU(gpus)
	var capacity cluster.Capacity
	capacity.Free, capacity.Reclaimable = mlxrunner.RankRoom(systemInfo, gpus, func(id ml.DeviceID) uint64 { return held[id] })
	for _, gpu := range gpus {
		capacity.Devices = append(capacity.Devices, cluster.Device{
			Library: gpu.Library, Description: gpu.Description,
			Total: gpu.TotalMemory, Free: availableMemoryForGPU(systemInfo, gpu),
		})
	}
	return capacity
}

// requeue schedules req again once after closes, unless its caller gives up
// first.
func (s *Scheduler) requeue(req *LlmRequest, after <-chan struct{}) {
	select {
	case <-after:
	case <-req.ctx.Done():
		return
	}
	select {
	case s.pendingReqCh <- req:
	case <-req.ctx.Done():
	}
}

// splitAcross makes the scheduler split models this device cannot hold, or
// OLLAMA_SCHED_SPREAD spreads, across node's peers.
func (s *Scheduler) splitAcross(node *cluster.Node) {
	s.yieldedFn = node.Yielded
	s.splitFn = func(name string, numCtx int, room uint64) (llm.LlamaServer, error) {
		split, err := newClusterRunner(node, name, numCtx, room, envconfig.SchedSpread())
		if err != nil {
			return nil, err
		}
		split.lost = func() { s.expireServer(split) }
		return split, nil
	}
}

// splitsAcrossPeers reports whether req's load is, or with OLLAMA_SCHED_SPREAD
// will become, a split across peers. A split starts ranks on other machines
// before this device's own, so it is planned and loaded only on a reading of
// this device's GPUs.
func (s *Scheduler) splitsAcrossPeers(req *LlmRequest) bool {
	if s.splitFn == nil || req.server != nil {
		return false
	}
	return req.peerSplit || (req.model.IsMLX() && req.opts.NumGPU != 0 && envconfig.SchedSpread())
}

// splitAcrossPeers replaces local, the unstarted runner being loaded, with a
// split of the model across this device's peers. Planning asks every peer, so
// it runs outside loadedMu.
func (s *Scheduler) splitAcrossPeers(local llm.LlamaServer, req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo) (llm.LlamaServer, error) {
	room, _ := mlxrunner.RankRoom(systemInfo, gpus, nil)
	split, err := s.splitFn(req.model.ShortName, req.opts.NumCtx, room)
	if err != nil {
		return nil, err
	}
	local.Close()
	s.loadedMu.Lock()
	s.activeLoading = split
	s.loadedMu.Unlock()
	req.peerSplit = true
	return split, nil
}
