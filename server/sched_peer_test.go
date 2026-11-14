package server

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster"
)

func peerRankScheduler(t *testing.T, ctx context.Context, maxLoaded string) *Scheduler {
	t.Helper()
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", maxLoaded)
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	s.Run(ctx)
	return s
}

func loadedRunner(s *Scheduler, m *Model) *runnerRef {
	s.loadedMu.Lock()
	defer s.loadedMu.Unlock()
	return s.loaded[schedulerModelKey(m)]
}

func refCount(r *runnerRef) int {
	r.refMu.Lock()
	defer r.refMu.Unlock()
	return int(r.refCount)
}

func TestPeerRankIsScheduledLikeAModel(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "3")

	rank := &mockLlm{vramSize: 10}
	m := peerRankModel("run-1", "gemma4:31b")
	ready, err := s.loadPeerRank(ctx, ctx, m, rank, 4096)
	if err != nil {
		t.Fatal(err)
	}
	if err := <-ready; err != nil {
		t.Fatal(err)
	}
	runner := loadedRunner(s, m)
	if runner == nil {
		t.Fatal("peer rank is not a loaded runner")
	}
	// Once loaded the rank is idle, like a model between requests.
	require.Eventually(t, func() bool { return refCount(runner) == 0 }, 2*time.Second, 5*time.Millisecond, "the load's reference to drop")

	release, err := s.usePeerRank(ctx, m)
	if err != nil {
		t.Fatal(err)
	}
	if refCount(runner) != 1 {
		t.Fatalf("rank request holds %d references, want 1", refCount(runner))
	}
	release()
	require.Eventually(t, func() bool { return refCount(runner) == 0 }, 2*time.Second, 5*time.Millisecond, "the rank request to finish")

	// A local model loads beside it when there is room.
	local := newScenarioRequest(t, ctx, "local-model", 10, &api.Duration{Duration: time.Minute}, nil)
	s.newServerFn = local.newServer
	s.pendingReqCh <- local.req
	select {
	case <-local.req.successCh:
	case err := <-local.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout loading a local model beside a peer rank")
	}
	if rank.closeCalled.Load() || loadedRunner(s, m) == nil {
		t.Fatal("loading a local model that fits evicted the peer rank")
	}

	if _, err := s.usePeerRank(ctx, peerRankModel("run-2", "gemma4:31b")); !errors.Is(err, errPeerRankUnloaded) {
		t.Fatalf("using an unknown rank = %v, want %v", err, errPeerRankUnloaded)
	}
}

func TestIdlePeerRankIsEvictedForALocalModel(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "1")

	rank := &mockLlm{vramSize: 10}
	m := peerRankModel("run-1", "gemma4:31b")
	ready, err := s.loadPeerRank(ctx, ctx, m, rank, 4096)
	if err != nil {
		t.Fatal(err)
	}
	if err := <-ready; err != nil {
		t.Fatal(err)
	}
	runner := loadedRunner(s, m)
	require.Eventually(t, func() bool { return refCount(runner) == 0 }, 2*time.Second, 5*time.Millisecond, "the rank to go idle")

	local := newScenarioRequest(t, ctx, "local-model", 10, &api.Duration{Duration: time.Minute}, nil)
	s.newServerFn = local.newServer
	s.pendingReqCh <- local.req
	select {
	case <-local.req.successCh:
	case err := <-local.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout: the local model never loaded")
	}
	if !rank.closeCalled.Load() || loadedRunner(s, m) != nil {
		t.Fatal("the idle peer rank was not evicted for the local model")
	}
}

func TestPeerRankWaitsForABusyLocalModel(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "1")

	local := newScenarioRequest(t, ctx, "local-model", 10, &api.Duration{Duration: time.Minute}, nil)
	s.newServerFn = local.newServer
	s.pendingReqCh <- local.req
	select {
	case <-local.req.successCh:
	case err := <-local.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout loading the local model")
	}

	// A rank load whose primary gives up while the local request runs is withdrawn.
	withdrawn, withdraw := context.WithCancel(ctx)
	go func() { time.Sleep(50 * time.Millisecond); withdraw() }()
	if _, err := s.loadPeerRank(withdrawn, ctx, peerRankModel("run-1", "gemma4:31b"), &mockLlm{vramSize: 10}, 4096); !errors.Is(err, context.Canceled) {
		t.Fatalf("withdrawn rank load = %v, want %v", err, context.Canceled)
	}

	// Otherwise it queues like a local load: it waits for the busy model's
	// request to finish, then evicts it.
	rank := &mockLlm{vramSize: 10}
	started := make(chan error, 1)
	go func() {
		ready, err := s.loadPeerRank(ctx, ctx, peerRankModel("run-2", "gemma4:31b"), rank, 4096)
		if err == nil {
			err = <-ready
		}
		started <- err
	}()
	select {
	case err := <-started:
		t.Fatalf("rank loaded over a busy local model: %v", err)
	case <-time.After(100 * time.Millisecond):
	}
	if local.srv.closeCalled.Load() {
		t.Fatal("the rank evicted a busy local model")
	}
	local.ctxDone()
	select {
	case err := <-started:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal("the rank never loaded after the local request finished")
	}
	if !local.srv.closeCalled.Load() {
		t.Fatal("the finished local model was not evicted for the rank")
	}
}

// groupWaitLlm is a rank runner whose group never forms: it stays loading
// until its load is withdrawn.
type groupWaitLlm struct{ *mockLlm }

func (groupWaitLlm) WaitUntilRunning(ctx context.Context) error {
	<-ctx.Done()
	return ctx.Err()
}

func TestStopRankEndsARankWaitingForItsGroup(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "3")

	life, withdraw := context.WithCancel(ctx)
	released := make(chan struct{})
	rank := &peerRank{model: peerRankModel("run-1", "gemma4:31b"), withdraw: withdraw}
	rank.server = &peerRankServer{Client: &mlxrunner.Client{}, onClose: func() { close(released) }}
	host := &clusterRankHost{scheduler: s, ranks: map[string]*peerRank{rankKey("primary", "run-1"): rank}}

	// The scheduler holds a stand-in: a real rank runner needs a process.
	ready, err := s.loadPeerRank(ctx, life, rank.model, groupWaitLlm{&mockLlm{vramSize: 10}}, 4096)
	if err != nil {
		t.Fatal(err)
	}
	require.Eventually(t, func() bool { return loadedRunner(s, rank.model) != nil }, 2*time.Second, 5*time.Millisecond, "the rank to be loading")

	stopped := make(chan struct{})
	go func() {
		host.StopRank("primary", "run-1")
		close(stopped)
	}()
	select {
	case <-stopped:
	case <-time.After(2 * time.Second):
		t.Fatal("stopping a rank that waits for its group blocked")
	}
	if err := <-ready; !errors.Is(err, context.Canceled) {
		t.Fatalf("stopped rank load = %v, want %v", err, context.Canceled)
	}
	select {
	case <-released:
	default:
		t.Fatal("stopping the rank did not close its runner")
	}
	require.Eventually(t, func() bool { return loadedRunner(s, rank.model) == nil }, 2*time.Second, 5*time.Millisecond, "the stopped rank to unload")
}

// tooLargeLlm is a runner whose model this device's GPUs cannot hold.
type tooLargeLlm struct{ *mockLlm }

func (tooLargeLlm) Load(_ context.Context, _ ml.SystemInfo, _ []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	if requireFull {
		return nil, llm.ErrLoadRequiredFull
	}
	return nil, fmt.Errorf("model requires 100 GiB: %w", mlxrunner.ErrDoesNotFit)
}

// tooLargeRequest is a request for a model too large for this device, which
// s loads next.
func tooLargeRequest(t *testing.T, ctx context.Context, s *Scheduler) *reqBundle {
	t.Helper()
	big := newScenarioRequest(t, ctx, "big-model", 10, &api.Duration{Duration: time.Minute}, nil)
	big.req.model.ShortName = "big:latest"
	s.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, model string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		big.srv.modelPath = model
		return tooLargeLlm{big.srv}, nil
	}
	return big
}

func TestModelTooLargeForThisDeviceIsSplitAcrossPeers(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "3")

	other := newScenarioRequest(t, ctx, "other-model", 10, &api.Duration{Duration: time.Minute}, nil)
	split := &mockLlm{vramSize: 10}
	var name string
	var numCtx int
	var room uint64
	var evictedFirst bool
	s.splitFn = func(n string, c int, r uint64) (llm.LlamaServer, error) {
		name, numCtx, room = n, c, r
		evictedFirst = other.srv.closeCalled.Load()
		return split, nil
	}

	s.newServerFn = other.newServer
	s.pendingReqCh <- other.req
	select {
	case <-other.req.successCh:
	case err := <-other.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout loading the other model")
	}
	other.ctxDone()

	big := tooLargeRequest(t, ctx, s)
	s.pendingReqCh <- big.req
	var runner *runnerRef
	select {
	case runner = <-big.req.successCh:
	case err := <-big.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout: the model was never split across peers")
	}
	if runner.llama != split {
		t.Fatalf("loaded %T, want the split across peers", runner.llama)
	}
	// Peers are the last resort: the other model is evicted first.
	if !evictedFirst {
		t.Error("peers were asked before the other model was evicted")
	}
	if !big.srv.closeCalled.Load() {
		t.Error("the local runner the split replaced was left open")
	}
	wantRoom := uint64(12*format.GigaByte - 512*format.MebiByte)
	if name != "big:latest" || numCtx != big.req.opts.NumCtx || room != wantRoom {
		t.Errorf("split planned for %q, context %d, %d bytes of room here; want %q, %d, %d",
			name, numCtx, room, "big:latest", big.req.opts.NumCtx, wantRoom)
	}
}

// A split starts ranks on other machines before this device's own. If its own
// rank then does not fit, the load fails; a second split is not planned.
func TestSplitWhoseOwnRankDoesNotFitIsNotSplitAgain(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "3")
	plans := 0
	s.splitFn = func(string, int, uint64) (llm.LlamaServer, error) {
		plans++
		return &mockLlm{}, nil
	}

	big := tooLargeRequest(t, ctx, s)
	big.req.peerSplit = true
	s.pendingReqCh <- big.req
	select {
	case <-big.req.successCh:
		t.Fatal("a split whose own rank does not fit loaded")
	case err := <-big.req.errCh:
		if !errors.Is(err, mlxrunner.ErrDoesNotFit) {
			t.Fatalf("load = %v, want %v", err, mlxrunner.ErrDoesNotFit)
		}
	case <-ctx.Done():
		t.Fatal("timeout: the load never failed")
	}
	if plans != 0 {
		t.Errorf("planned %d more splits, want none", plans)
	}
}

// A split is planned and loaded only on a reading of this device's GPUs.
func TestSplitsAcrossPeersAskForAReading(t *testing.T) {
	s := InitScheduler(t.Context())
	mlx := &LlmRequest{model: &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}, opts: api.DefaultOptions()}
	if s.splitsAcrossPeers(mlx) {
		t.Error("a load without a cluster asks for a reading")
	}
	s.splitFn = func(string, int, uint64) (llm.LlamaServer, error) { return nil, errors.New("unused") }
	if s.splitsAcrossPeers(mlx) {
		t.Error("a load that fits here and is not spread asks for a reading")
	}
	mlx.peerSplit = true
	if !s.splitsAcrossPeers(mlx) {
		t.Error("a load whose runner is a split asks for no reading")
	}
	mlx.peerSplit = false
	t.Setenv("OLLAMA_SCHED_SPREAD", "1")
	if !s.splitsAcrossPeers(mlx) {
		t.Error("a spread load asks for no reading")
	}
	gguf := &LlmRequest{model: &Model{}, opts: api.DefaultOptions()}
	rank := &LlmRequest{model: mlx.model, opts: api.DefaultOptions(), server: &mockLlm{}}
	if s.splitsAcrossPeers(gguf) || s.splitsAcrossPeers(rank) {
		t.Error("a GGUF load or a peer's rank asks for a reading")
	}
}

func TestModelTooLargeThatCannotBeSplitFails(t *testing.T) {
	for _, tt := range []struct {
		name    string
		splitFn func(string, int, uint64) (llm.LlamaServer, error)
		reason  string
	}{
		{name: "without a cluster"},
		{
			name:    "no peer to split across",
			splitFn: func(string, int, uint64) (llm.LlamaServer, error) { return nil, errors.New("no trusted peers") },
			reason:  "it cannot be split across peers: no trusted peers",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
			defer done()
			s := peerRankScheduler(t, ctx, "3")
			s.splitFn = tt.splitFn

			big := tooLargeRequest(t, ctx, s)
			s.pendingReqCh <- big.req
			var err error
			select {
			case <-big.req.successCh:
				t.Fatal("a model too large for this device loaded")
			case err = <-big.req.errCh:
			case <-ctx.Done():
				t.Fatal("timeout: the load never failed")
			}
			if !errors.Is(err, mlxrunner.ErrDoesNotFit) {
				t.Fatalf("load = %v, want %v", err, mlxrunner.ErrDoesNotFit)
			}
			if strings.Contains(err.Error(), "peers") != (tt.reason != "") || !strings.Contains(err.Error(), tt.reason) {
				t.Fatalf("load = %q, want the reason %q", err, tt.reason)
			}
			if !big.srv.closeCalled.Load() {
				t.Error("the runner that failed to load was left open")
			}
			s.loadedMu.Lock()
			loading := s.activeLoading
			s.loadedMu.Unlock()
			if loading != nil {
				t.Errorf("the scheduler is still loading %T", loading)
			}
		})
	}
}

func TestSplitAcrossPeersReplacesTheLocalRunner(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	s := InitScheduler(t.Context())
	local := &mockLlm{}
	s.activeLoading = local
	req := &LlmRequest{model: &Model{ShortName: "big:latest"}, opts: api.DefaultOptions()}
	req.opts.NumCtx = 8192
	gpu := func(id string, room uint64) ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: id, Library: "CUDA"}}
		g.FreeMemory = room + g.MinimumMemory()
		return g
	}
	gpus := []ml.DeviceInfo{gpu("0", 10*format.GibiByte), gpu("1", 24*format.GibiByte)}

	s.splitFn = func(string, int, uint64) (llm.LlamaServer, error) { return nil, errors.New("no trusted peers") }
	if _, err := s.splitAcrossPeers(local, req, ml.SystemInfo{}, gpus); err == nil {
		t.Fatal("a split no peer could join was planned")
	}
	if local.closeCalled.Load() || s.activeLoading != local {
		t.Fatal("a plan that failed replaced the local runner")
	}

	split := &mockLlm{}
	s.splitFn = func(name string, numCtx int, room uint64) (llm.LlamaServer, error) {
		// This device's rank loads on one GPU, so it offers its roomiest, not their sum.
		if name != "big:latest" || numCtx != 8192 || room != 24*format.GibiByte {
			t.Errorf("split planned for %q, context %d, %s of room here", name, numCtx, format.HumanBytes2(room))
		}
		return split, nil
	}
	got, err := s.splitAcrossPeers(local, req, ml.SystemInfo{}, gpus)
	if err != nil {
		t.Fatal(err)
	}
	if got != split || s.activeLoading != split || !local.closeCalled.Load() {
		t.Fatal("the split did not replace the local runner")
	}
}

func TestPeerCapacityIsOneRanksRoom(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	s := InitScheduler(t.Context())
	a, b := ml.DeviceID{ID: "0", Library: "CUDA"}, ml.DeviceID{ID: "1", Library: "CUDA"}
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return []ml.DeviceInfo{
			{DeviceID: a, Description: "GPU A", TotalMemory: 48 * format.GibiByte, FreeMemory: 40 * format.GibiByte},
			{DeviceID: b, Description: "GPU B", TotalMemory: 32 * format.GibiByte, FreeMemory: 24 * format.GibiByte},
		}
	}
	s.getSystemInfoFn = getSystemInfoFn
	// The driver has not caught up with a model that holds 30 GiB of GPU A.
	s.loaded["loaded"] = &runnerRef{modelKey: "loaded", llama: &mockLlm{vramByGPU: map[ml.DeviceID]uint64{a: 30 * format.GibiByte}}}

	got := s.peerCapacity(t.Context(), false)
	overhead := (&ml.DeviceInfo{DeviceID: a}).MinimumMemory()
	// GPU A wins: evicting the loaded model leaves a rank more room than GPU B has.
	if got.Free != 18*format.GibiByte-overhead || got.Reclaimable != 30*format.GibiByte {
		t.Errorf("capacity = %s free, %s reclaimable; want %s, %s",
			format.HumanBytes2(got.Free), format.HumanBytes2(got.Reclaimable),
			format.HumanBytes2(18*format.GibiByte-overhead), format.HumanBytes2(30*format.GibiByte))
	}
	want := []cluster.Device{
		{Library: "CUDA", Description: "GPU A", Total: 48 * format.GibiByte, Free: 18 * format.GibiByte},
		{Library: "CUDA", Description: "GPU B", Total: 32 * format.GibiByte, Free: 24 * format.GibiByte},
	}
	if !slices.Equal(got.Devices, want) {
		t.Errorf("devices = %+v, want %+v", got.Devices, want)
	}
}

func TestPeerCapacityCreditsARunnerThatExited(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	s := InitScheduler(t.Context())
	gpu := ml.DeviceID{ID: "0", Library: "CUDA"}
	// The driver shows the rank's exit only at the third reading
	reads := 0
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		reads++
		free := uint64(36 * format.GibiByte)
		if reads >= 3 {
			free = 96 * format.GibiByte
		}
		return []ml.DeviceInfo{{DeviceID: gpu, TotalMemory: 96 * format.GibiByte, FreeMemory: free}}
	}
	s.getSystemInfoFn = getSystemInfoFn
	s.loaded["rank"] = &runnerRef{modelKey: "rank", llama: &mockLlm{vramByGPU: map[ml.DeviceID]uint64{gpu: 60 * format.GibiByte}}}
	overhead := (&ml.DeviceInfo{DeviceID: gpu}).MinimumMemory()

	got := s.peerCapacity(t.Context(), false)
	if got.Free != 36*format.GibiByte-overhead || got.Reclaimable != 60*format.GibiByte {
		t.Fatalf("capacity = %s free, %s reclaimable", format.HumanBytes2(got.Free), format.HumanBytes2(got.Reclaimable))
	}

	// The rank exits. The devices would still show its memory in use, but no
	// primary is told so: what it held is free for the next rank.
	delete(s.loaded, "rank")
	s.runnerExited = time.Now()
	got = s.peerCapacity(t.Context(), false)
	if got.Free != 96*format.GibiByte-overhead || got.Reclaimable != 0 {
		t.Errorf("capacity after the rank exited = %s free, %s reclaimable; want %s, 0 B",
			format.HumanBytes2(got.Free), format.HumanBytes2(got.Reclaimable), format.HumanBytes2(96*format.GibiByte-overhead))
	}
	if reads != 1 {
		t.Errorf("read the devices %d times, want once", reads)
	}

	// A primary about to refuse a model asks for a reading. So soon after
	// the rank's exit, the devices are read until they show it.
	got = s.peerCapacity(t.Context(), true)
	if got.Free != 96*format.GibiByte-overhead || reads != 3 {
		t.Errorf("capacity on a reading = %s free after %d reads, want %s after 3",
			format.HumanBytes2(got.Free), reads, format.HumanBytes2(96*format.GibiByte-overhead))
	}
}

func TestRankHostCapacityNeedsTheMLXRuntime(t *testing.T) {
	s := InitScheduler(t.Context())
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	host := &clusterRankHost{scheduler: s}

	got, err := host.Capacity(false)
	if runtimeErr := mlxrunner.CheckRuntime(); runtimeErr != nil {
		// A rank is an MLX runner: without one this device offers a split nothing.
		if !errors.Is(err, mlxrunner.ErrRuntimeUnavailable) || got.Free != 0 || len(got.Devices) != 0 {
			t.Fatalf("capacity without the MLX runtime = %+v, %v; want %v", got, err, mlxrunner.ErrRuntimeUnavailable)
		}
		return
	}
	if err != nil || len(got.Devices) != 1 {
		t.Fatalf("capacity = %+v, %v; want this device's GPU", got, err)
	}
}

// yieldingLlm yields its first load to a peer's split load.
type yieldingLlm struct {
	*mockLlm
	loads int
}

func (y *yieldingLlm) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	y.loads++
	if y.loads == 1 {
		return nil, cluster.ErrYield
	}
	return y.mockLlm.Load(ctx, systemInfo, gpus, requireFull)
}

func TestLoadThatYieldsToAPeerIsQueuedAgain(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "3")
	a := newScenarioRequest(t, ctx, "model-a", 10, &api.Duration{Duration: time.Minute}, nil)
	yielding := &yieldingLlm{mockLlm: a.srv}
	s.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, model string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		a.srv.modelPath = model
		return yielding, nil
	}

	placed := make(chan struct{})
	s.yieldedFn = func() <-chan struct{} { return placed }

	s.pendingReqCh <- a.req
	// The peer's rank is placed first, so the retry waits for it.
	select {
	case <-a.req.successCh:
		t.Fatal("the load ran again before the peer's rank was placed")
	case err := <-a.req.errCh:
		t.Fatal(err)
	case <-time.After(50 * time.Millisecond):
	}
	close(placed)
	select {
	case <-a.req.successCh:
	case err := <-a.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout: the load that yielded never ran again")
	}
	if yielding.loads != 2 {
		t.Fatalf("loaded %d times, want a second load after the yield", yielding.loads)
	}
}

// A split that yields to a peer's split is closed. When its load runs again
// the model still does not fit here, and is split again.
func TestSplitThatYieldsIsSplitAgain(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "3")
	split := &yieldingLlm{mockLlm: &mockLlm{vramSize: 10}}
	plans := 0
	s.splitFn = func(string, int, uint64) (llm.LlamaServer, error) {
		plans++
		return split, nil
	}
	placed := make(chan struct{})
	close(placed)
	s.yieldedFn = func() <-chan struct{} { return placed }

	big := tooLargeRequest(t, ctx, s)
	s.pendingReqCh <- big.req
	select {
	case <-big.req.successCh:
	case err := <-big.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout: the split that yielded never loaded")
	}
	if plans != 2 || split.loads != 2 {
		t.Fatalf("planned %d splits and loaded %d times, want 2 and 2", plans, split.loads)
	}
}

func TestRequeueGivesUpWithItsRequest(t *testing.T) {
	s := InitScheduler(t.Context())
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() {
		s.requeue(&LlmRequest{ctx: ctx}, make(chan struct{}))
		close(done)
	}()
	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("a cancelled request still waits to be queued again")
	}
	if queued := len(s.pendingReqCh); queued != 0 {
		t.Fatalf("a cancelled request was queued again (%d pending)", queued)
	}
}

func TestLosingAPeerUnloadsTheSplit(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 10*time.Second)
	defer done()
	s := peerRankScheduler(t, ctx, "3")

	// The split's own rank never started and it has no peers to tell.
	split := &clusterRunner{
		modelName: "big:latest", closed: make(chan struct{}),
		members: []cluster.RankMember{{Hostname: "self"}},
	}
	split.lost = func() { s.expireServer(split) }
	s.loadedMu.Lock()
	s.loaded["big"] = &runnerRef{modelKey: "big", llama: split, sessionDuration: time.Minute}
	s.loadedMu.Unlock()

	split.lose(cluster.RankMember{Hostname: "peer", Rank: 1})
	select {
	case <-split.closed:
	default:
		t.Fatal("losing a peer left the split's runner open")
	}
	require.Eventually(t, func() bool {
		s.loadedMu.Lock()
		defer s.loadedMu.Unlock()
		return len(s.loaded) == 0
	}, 2*time.Second, 5*time.Millisecond, "the scheduler to unload the split")
	if err := split.Close(); err != nil {
		t.Fatalf("closing a lost split again = %v", err)
	}
}

func TestClosingASplitEndsItsRelays(t *testing.T) {
	relays, stop := context.WithCancel(t.Context())
	split := &clusterRunner{
		closed: make(chan struct{}), stopRelays: stop,
		members: []cluster.RankMember{{Hostname: "self"}},
	}
	if err := split.Close(); err != nil {
		t.Fatal(err)
	}
	if relays.Err() == nil {
		t.Fatal("closing the split left its relays running")
	}
}
