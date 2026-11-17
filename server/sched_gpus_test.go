package server

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
)

var testGPU = ml.DeviceID{Library: "CUDA", ID: "0"}

// gpuReader stands in for the device query: one 24 GiB CUDA GPU whose free
// memory the test sets, counting the reads. While lagging is positive a read
// still shows stale, like a driver that has not caught up with an exit.
type gpuReader struct {
	free    atomic.Uint64
	stale   atomic.Uint64
	lagging atomic.Int32
	reads   atomic.Int32
}

func (g *gpuReader) read(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
	g.reads.Add(1)
	free := g.free.Load()
	if g.lagging.Add(-1) >= 0 {
		free = g.stale.Load()
	}
	return []ml.DeviceInfo{{DeviceID: testGPU, TotalMemory: 24 * format.GigaByte, FreeMemory: free}}
}

// lag makes the next reads show stale before they show free.
func (g *gpuReader) lag(reads int32, stale, free uint64) {
	g.stale.Store(stale)
	g.free.Store(free)
	g.lagging.Store(reads)
}

// newGPUScheduler is a scheduler on a gpuReader. A runner's exit stays recent
// for the whole test unless the test ages it.
func newGPUScheduler(ctx context.Context, free uint64) (*Scheduler, *gpuReader) {
	g := &gpuReader{}
	g.free.Store(free)
	s := InitScheduler(ctx)
	s.waitForRecovery = time.Minute
	s.getGpuFn = g.read
	s.getSystemInfoFn = getSystemInfoFn
	return s, g
}

// exitedAt sets when the scheduler last saw a runner exit.
func exitedAt(s *Scheduler, t time.Time) {
	s.gpuMu.Lock()
	s.runnerExited = t
	s.gpuMu.Unlock()
}

// newGPURequest is a request for a model that holds size on the GPU and whose
// runner answers a load like the MLX client.
func newGPURequest(t *testing.T, ctx context.Context, name string, size uint64) *reqBundle {
	t.Helper()
	b := newScenarioRequest(t, ctx, name, size, &api.Duration{Duration: time.Minute}, map[ml.DeviceID]uint64{testGPU: size})
	b.srv.mlx = true
	return b
}

// schedule queues the request and waits for its runner or its error, then
// ends the request so its runner sits idle.
func schedule(t *testing.T, ctx context.Context, s *Scheduler, b *reqBundle) error {
	t.Helper()
	s.newServerFn = b.newServer
	s.pendingReqCh <- b.req
	defer b.ctxDone()
	select {
	case <-b.req.successCh:
		return nil
	case err := <-b.req.errCh:
		return err
	case <-ctx.Done():
		t.Fatal("timeout")
		return nil
	}
}

func loadedCount(s *Scheduler) int {
	s.loadedMu.Lock()
	defer s.loadedMu.Unlock()
	return len(s.loaded)
}

// unloadAll expires the models and waits until their runners are gone.
func unloadAll(t *testing.T, s *Scheduler, models ...*reqBundle) {
	t.Helper()
	for _, b := range models {
		s.expireRunner(b.req.model)
	}
	require.Eventually(t, func() bool { return loadedCount(s) == 0 }, time.Second, 5*time.Millisecond)
}

func TestFreeGPUs(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()
	s, g := newGPUScheduler(ctx, 20*format.GigaByte)
	free := func(read bool) (uint64, bool) {
		gpus, read := s.freeGPUs(ctx, nil, read)
		require.Len(t, gpus, 1)
		return gpus[0].FreeMemory, read
	}
	load := func(key string, llama *mockLlm) {
		s.loadedMu.Lock()
		s.loaded[key] = &runnerRef{llama: llama}
		s.loadedMu.Unlock()
	}

	// Nothing is loaded and nothing exited lately: the devices are read
	got, read := free(false)
	require.True(t, read)
	require.Equal(t, uint64(20*format.GigaByte), got)

	// A runner that holds no GPU memory tells nothing about the GPUs
	load("cpu", &mockLlm{})
	_, read = free(false)
	require.True(t, read)

	// A runner loads 8 GiB: worked out, not read
	load("a", &mockLlm{vramByGPU: map[ml.DeviceID]uint64{testGPU: 8 * format.GigaByte}})
	reads := g.reads.Load()
	got, read = free(false)
	require.False(t, read)
	require.Equal(t, uint64(12*format.GigaByte), got)

	// A reading beside it shows another program took 2 GiB, and stands
	g.free.Store(10 * format.GigaByte)
	got, read = free(true)
	require.True(t, read)
	require.Equal(t, uint64(10*format.GigaByte), got)

	// The runner exits: what it held is free again without a reading
	s.loadedMu.Lock()
	delete(s.loaded, "a")
	s.loadedMu.Unlock()
	s.runnerGone()
	got, read = free(false)
	require.False(t, read)
	require.Equal(t, uint64(18*format.GigaByte), got)
	require.Equal(t, reads+1, g.reads.Load())

	// A reading so soon after the exit that still counts the runner decides
	// nothing: the devices are read until they show what is expected
	g.lag(2, 10*format.GigaByte, 18*format.GigaByte)
	got, read = free(true)
	require.True(t, read)
	require.Equal(t, uint64(18*format.GigaByte), got)
	require.Equal(t, reads+4, g.reads.Load())

	// Idle for a while: the devices are read again, and what they show stands
	exitedAt(s, time.Now().Add(-time.Hour))
	g.free.Store(6 * format.GigaByte)
	got, read = free(false)
	require.True(t, read)
	require.Equal(t, uint64(6*format.GigaByte), got)

	// After a failed load the devices are read. If they keep showing less
	// than expected, that stands once the failed runner's memory had time
	// to return.
	s.waitForRecovery = 300 * time.Millisecond
	load("b", &mockLlm{vramByGPU: map[ml.DeviceID]uint64{testGPU: 1 * format.GigaByte}})
	g.free.Store(3 * format.GigaByte)
	s.rereadGPUs()
	got, read = free(false)
	require.True(t, read)
	require.Equal(t, uint64(3*format.GigaByte), got)
}

// A runner that exits while the devices are being re-read is no longer
// expected to hold memory, so the reading that shows it gone is not waited out.
func TestFreeGPUsSeesAnExitWhileItWaits(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()
	s, g := newGPUScheduler(ctx, 24*format.GigaByte)
	s.freeGPUs(ctx, nil, false)
	held := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{testGPU: 10 * format.GigaByte}}
	s.loaded["a"] = &runnerRef{llama: held}
	s.loaded["b"] = &runnerRef{llama: &mockLlm{vramByGPU: map[ml.DeviceID]uint64{testGPU: 4 * format.GigaByte}}}
	s.runnerGone()

	// The first reading lags behind an earlier exit. While it is repeated,
	// a goes too; the second reading shows both gone but for b.
	g.lag(1, 2*format.GigaByte, 20*format.GigaByte)
	go func() {
		time.Sleep(100 * time.Millisecond)
		s.loadedMu.Lock()
		delete(s.loaded, "a")
		s.loadedMu.Unlock()
		s.runnerGone()
	}()
	gpus, read := s.freeGPUs(ctx, nil, true)
	require.True(t, read)
	require.Equal(t, uint64(20*format.GigaByte), gpus[0].FreeMemory)

	// What b holds is still known afterwards
	gpus, read = s.freeGPUs(ctx, nil, false)
	require.False(t, read)
	require.Equal(t, uint64(20*format.GigaByte), gpus[0].FreeMemory)
}

// A wait for the driver that is cut short answers with what it read, and the
// arithmetic keeps what it knew.
func TestFreeGPUsKeepsNothingFromAWaitCutShort(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()
	s, g := newGPUScheduler(ctx, 24*format.GigaByte)
	s.freeGPUs(ctx, nil, false)
	s.runnerGone()
	g.free.Store(4 * format.GigaByte)

	short, cancel := context.WithTimeout(ctx, 300*time.Millisecond)
	defer cancel()
	gpus, read := s.freeGPUs(short, nil, true)
	require.True(t, read)
	require.Equal(t, uint64(4*format.GigaByte), gpus[0].FreeMemory)

	gpus, read = s.freeGPUs(ctx, nil, false)
	require.False(t, read)
	require.Equal(t, uint64(24*format.GigaByte), gpus[0].FreeMemory)
}

func TestFreeGPUsReadsMetalEveryTime(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), time.Second)
	defer done()
	s := InitScheduler(ctx)
	reads := 0
	metal := ml.DeviceID{Library: "Metal"}
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		reads++
		return []ml.DeviceInfo{{DeviceID: metal, TotalMemory: 24 * format.GigaByte, FreeMemory: 20 * format.GigaByte}}
	}
	s.loaded["a"] = &runnerRef{llama: &mockLlm{vramByGPU: map[ml.DeviceID]uint64{metal: 8 * format.GigaByte}}}

	for range 2 {
		gpus, read := s.freeGPUs(ctx, nil, false)
		require.True(t, read)
		require.Equal(t, uint64(16*format.GigaByte), gpus[0].FreeMemory)
	}
	require.Equal(t, 2, reads)
}

func TestSchedLoadsBesideOrAfterARunnerDoNotReadTheGPUs(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 3*time.Second)
	defer done()
	s, g := newGPUScheduler(ctx, 24*format.GigaByte)
	s.Run(ctx)

	a := newGPURequest(t, ctx, "a", 10*format.GigaByte)
	b := newGPURequest(t, ctx, "b", 10*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, a))
	require.NoError(t, schedule(t, ctx, s, b))
	require.Equal(t, 2, loadedCount(s))
	require.EqualValues(t, 1, g.reads.Load(), "the load from idle reads the devices, the one beside it does not")

	// Both exit while the driver still shows their memory in use. A model
	// that needs it loads all the same.
	g.free.Store(4 * format.GigaByte)
	unloadAll(t, s, a, b)
	c := newGPURequest(t, ctx, "c", 20*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, c))
	require.EqualValues(t, 1, g.reads.Load())

	// Once nothing has been loaded for a while the next load reads again
	g.free.Store(24 * format.GigaByte)
	unloadAll(t, s, c)
	exitedAt(s, time.Now().Add(-time.Hour))
	d := newGPURequest(t, ctx, "d", 20*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, d))
	require.EqualValues(t, 2, g.reads.Load())
}

func TestSchedReadsTheGPUsBeforeEvicting(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 3*time.Second)
	defer done()
	// Another program holds half the GPU when the first model loads
	s, g := newGPUScheduler(ctx, 12*format.GigaByte)
	s.Run(ctx)

	a := newGPURequest(t, ctx, "a", 10*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, a))
	require.EqualValues(t, 1, g.reads.Load())

	// It exits. The estimate has no room for a second model, the devices do:
	// one reading, and nothing is evicted.
	g.free.Store(14 * format.GigaByte)
	b := newGPURequest(t, ctx, "b", 10*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, b))
	require.EqualValues(t, 2, g.reads.Load())
	require.Equal(t, 2, loadedCount(s))

	// A third does not fit. One reading confirms it and a model is evicted;
	// what that model held is not read back.
	g.free.Store(4 * format.GigaByte)
	c := newGPURequest(t, ctx, "c", 10*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, c))
	require.EqualValues(t, 3, g.reads.Load())
	require.Equal(t, 2, loadedCount(s))
}

func TestSchedALaggingReadingAfterAnEvictionRefusesNothing(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()
	s, g := newGPUScheduler(ctx, 24*format.GigaByte)
	s.Run(ctx)
	a := newGPURequest(t, ctx, "a", 12*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, a))

	// The driver charges the loaded model half a GiB more than it reports.
	// A model that needs nearly the whole GPU evicts it, and still falls
	// just short of what the arithmetic then expects. The devices are read
	// to confirm, twice too early for the driver to show the exit. The
	// model fits and must load.
	g.lag(3, 11500*format.MegaByte, 24*format.GigaByte)
	b := newGPURequest(t, ctx, "b", 23800*format.MegaByte)
	require.NoError(t, schedule(t, ctx, s, b))
	require.Equal(t, 1, loadedCount(s))
	require.EqualValues(t, 5, g.reads.Load())
}

func TestSchedReadsTheGPUsBeforeRefusing(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()
	// Another program holds half the GPU when the first model loads
	s, g := newGPUScheduler(ctx, 12*format.GigaByte)
	s.Run(ctx)
	a := newGPURequest(t, ctx, "a", 10*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, a))

	// That program and the model both exit. The estimate would refuse a
	// larger model, the devices hold it.
	unloadAll(t, s, a)
	g.free.Store(24 * format.GigaByte)
	b := newGPURequest(t, ctx, "b", 20*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, b))
	require.EqualValues(t, 2, g.reads.Load())

	// A model the GPU cannot hold is refused, on readings: one before the
	// loaded model is evicted, and after it those it takes the driver to
	// show the eviction.
	g.lag(3, 4*format.GigaByte, 24*format.GigaByte)
	big := newGPURequest(t, ctx, "big", 30*format.GigaByte)
	err := schedule(t, ctx, s, big)
	require.ErrorIs(t, err, mlxrunner.ErrDoesNotFit)
	require.EqualValues(t, 6, g.reads.Load())
}

func TestSchedReadsTheGPUsAfterAFailedLoad(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()
	s, g := newGPUScheduler(ctx, 24*format.GigaByte)
	s.Run(ctx)

	a := newGPURequest(t, ctx, "a", 10*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, a))
	failed := newGPURequest(t, ctx, "failed", 10*format.GigaByte)
	failed.srv.waitResp = errors.New("out of memory")
	require.Error(t, schedule(t, ctx, s, failed))
	require.EqualValues(t, 1, g.reads.Load())

	// The next load reads the devices. The failed runner's memory still
	// shows as used at first; that evicts nothing.
	g.lag(2, 2*format.GigaByte, 14*format.GigaByte)
	b := newGPURequest(t, ctx, "b", 4*format.GigaByte)
	require.NoError(t, schedule(t, ctx, s, b))
	require.EqualValues(t, 4, g.reads.Load())
	require.Equal(t, 2, loadedCount(s))
}
