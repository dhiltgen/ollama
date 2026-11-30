package nn

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// This file measures what quantized KV attention costs per call: the bf16 fast
// SDPA of today's cache, attention composed directly over the quantized planes,
// and the dequantize + fast-SDPA fallback, each at decode and verify query
// lengths over growing contexts.
//
// Run on an idle machine with pinned fans (see metal-gpu-profiling.md):
//
//	go test ./mlxrunner/nn/ -run '^$' -bench 'BenchmarkKVAttention' -count=1 -v
//
// Every timed sample chains benchLayers attention calls in one graph, as one
// decode step does, and each of those calls reads its own cache tensors. A
// single-call sample spends most of its time in the fixed mlx.Eval round trip
// and a shared buffer spends most of the plane read in cache, so neither says
// what a forward pays. Per-call figures below divide the sample by the layer
// count; the eval floor is reported alone so it can be subtracted.
const (
	benchWarmup = 3
	benchRounds = 31
	// benchLayers is the number of full-attention layers in one qwen3.8 decode
	// step, the number of attention calls each timed sample chains.
	benchLayers = 16
)

// evalFloor is the cost of one mlx.Eval on a 64-element tensor. Each sample
// pays it once, so the marginal figures subtract it: at short contexts the
// floor, not the kernels, is most of the time.
var evalFloor time.Duration

type benchShape struct {
	name    string
	Hq, Hkv int
	D       int
}

var benchShapes = []benchShape{
	{"qwen3.8-27b", 24, 4, 256},
	{"llama-3-8b", 32, 8, 128},
	{"gqa8-d64", 64, 8, 64},
	{"mha-16h", 16, 16, 128},
}

// benchContexts are the cache lengths, and benchQueryLens the query chunks: one
// row is a decode step, and a verify block is the draft plus one, so qwen3.8's
// MTP at its usual five to eight drafted tokens runs six to nine rows. Each
// length sits a few entries past a power of two because a live cache rarely
// holds a multiple of 64 entries, and MLX picks a different value-product
// kernel when it does.
var (
	benchContexts  = []int{1024 + 37, 4096 + 37, 16384 + 37, 32768 + 37, 65536 + 37}
	benchQueryLens = []int{1, 2, 3, 4, 5, 6, 7, 8, 9}
)

// benchModes is a fixed order so an A/B run lines up arm by arm.
var benchModes = []string{"affine8", "affine4", "mxfp8", "mxfp4", "nvfp4"}

func BenchmarkKVAttention(b *testing.B) {
	worker := mlxtest.Worker(b)
	err := worker.Do(context.Background(), func() error {
		// Printed rather than logged: a log line is buffered until the
		// benchmark function returns, and this grid takes minutes.
		fmt.Println(provenanceLine())
		gpuWarmup()
		evalFloor = timeCall(func() *mlx.Array { return mlx.Zeros(mlx.DTypeBFloat16, 64) })
		fmt.Printf("eval floor: %.1f us per sample (%.2f us per call at %d layers)\n",
			float64(evalFloor.Microseconds()), float64(evalFloor.Microseconds())/benchLayers, benchLayers)
		for _, shape := range benchShapes {
			for _, T := range benchContexts {
				tag := fmt.Sprintf("%s/T%d", shape.name, T)
				if want := os.Getenv("MLXKV_BENCH"); want != "" && !strings.Contains(tag, want) {
					continue
				}
				benchContext(shape, T)
			}
		}
		fmt.Println(peakCopyLine())
		return nil
	})
	if err != nil {
		b.Fatal(err)
	}
}

// benchCaches holds one context's cache tensors: benchLayers independent views
// of the bf16 history and of each mode's quantized planes. They are built once
// per context and shared by every query length, because quantizing a 64K cache
// costs far more than the measurement.
type benchCaches struct {
	bf16K, bf16V []*mlx.Array
	quant        map[string][]quantizedKV
}

// benchContext measures every mode and query length at one context.
func benchContext(shape benchShape, T int) {
	held := mlx.NewScope()
	defer held.Close()

	caches := benchNewCaches(held, shape, T)
	for _, L := range benchQueryLens {
		if L > T {
			continue
		}
		benchQueryLen(held, shape, T, L, caches)
	}
}

// benchNewCaches allocates one independent cache tensor set per layer. Caches
// are device zeros: the kernels these arms run have no data-dependent control
// flow, and materializing benches of distinct bf16 histories from the host
// would cost more than the grid.
func benchNewCaches(held *mlx.Scope, shape benchShape, T int) benchCaches {
	out := benchCaches{quant: map[string][]quantizedKV{}}
	allK := mlx.Zeros(mlx.DTypeBFloat16, benchLayers, shape.Hkv, T, shape.D)
	allV := mlx.Zeros(mlx.DTypeBFloat16, benchLayers, shape.Hkv, T, shape.D)
	held.Attach(allK, allV)
	out.bf16K = make([]*mlx.Array, benchLayers)
	out.bf16V = make([]*mlx.Array, benchLayers)
	for l := range out.bf16K {
		out.bf16K[l] = sliceLayer(allK, l)
		out.bf16V[l] = sliceLayer(allV, l)
	}

	for _, mode := range benchModes {
		q := testKVQuantizations[mode]
		kq := q.Quantize(allK)
		vq := q.Quantize(allV)
		held.Attach(kq.Arrays()...)
		held.Attach(vq.Arrays()...)
		rows := make([]quantizedKV, benchLayers)
		for l := range rows {
			rows[l] = quantizedKV{
				k:     sliceQuantized(kq, l),
				v:     sliceQuantized(vq, l),
				kq:    q,
				vq:    q,
				dtype: mlx.DTypeBFloat16,
			}
		}
		out.quant[mode] = rows
	}
	return out
}

// benchQueryLen measures every arm for one shape, context and query length,
// interleaved in one sitting so thermal drift lands on all arms alike.
func benchQueryLen(held *mlx.Scope, shape benchShape, T, L int, caches benchCaches) {
	Hq, Hkv, D := shape.Hq, shape.Hkv, shape.D
	scale := float32(1 / math.Sqrt(float64(D)))
	offsets := []int32{int32(T - L)}
	tag := fmt.Sprintf("%-12s T=%5d L=%d", shape.name, T, L)

	queries := make([]*mlx.Array, benchLayers)
	for l := range queries {
		queries[l] = testNormal(uint64(l+1), 1, Hq, L, D)
	}
	held.Attach(queries...)

	// Every sample gets its own batch, as one forward does: the dispatch memo —
	// including any materialized mask — lives no longer than the forward.
	perForward := func(fn func(*batch.Batch) []*mlx.Array) func() {
		return func() {
			mlx.Scoped(func() {
				mlx.Eval(fn(newBatch(offsets, L, nil))...)
			})
		}
	}

	var arms []benchArm
	full := int64(2) * int64(Hkv) * int64(T) * int64(D) * 2 // K + V, bf16
	arms = append(arms, benchArm{"bf16", full, perForward(func(b *batch.Batch) []*mlx.Array {
		out := make([]*mlx.Array, benchLayers)
		for l := range out {
			history := NewKVHistory(caches.bf16K[l], caches.bf16V[l], nil)
			out[l] = ScaledDotProductAttention(b, layerQuery(queries, out, l), scale, WithKVHistory(history), WithMask(CausalMask()))
		}
		return out
	})})

	composedArm := map[string]int{}
	hostMaskArm := -1
	for _, mode := range benchModes {
		q := testKVQuantizations[mode]
		quantBytes := quantizedBytes(q, Hkv, T, D) * 2
		qkv := caches.quant[mode]

		// Composed reads the planes directly. The mask is resolved once per
		// sample, exactly as the memoized dispatch does for the forward's
		// layers, so its build cost lands on the composed arm only.
		composedArm[mode] = len(arms)
		arms = append(arms, benchArm{mode + "/composed", quantBytes, perForward(func(b *batch.Batch) []*mlx.Array {
			d := dispatchInputs{batch: b, mask: CausalMask(), K: T, dtype: mlx.DTypeBFloat16, quantized: true}.resolve()
			out := make([]*mlx.Array, benchLayers)
			for l := range out {
				out[l] = composedAttention(layerQuery(queries, out, l), &qkv[l], scale, d.arr, d.queryValid, nil)
			}
			return out
		})})

		// The fallback dequantizes inside the call, as a cache does when the
		// query chunk is too long to compose.
		arms = append(arms, benchArm{mode + "/dequant+sdpa", quantBytes + 2*full, perForward(func(b *batch.Batch) []*mlx.Array {
			out := make([]*mlx.Array, benchLayers)
			for l := range out {
				kv := &qkv[l]
				h := NewKVHistory(q.Dequantize(kv.k, mlx.DTypeBFloat16), q.Dequantize(kv.v, mlx.DTypeBFloat16), nil)
				out[l] = ScaledDotProductAttention(b, layerQuery(queries, out, l), scale, WithKVHistory(h), WithMask(CausalMask()))
			}
			return out
		})})
	}

	// The same composed graph with the mask built on the host instead of by
	// resolve, which isolates what device mask construction saves.
	if L > 1 {
		hostMaskArm = len(arms)
		arms = append(arms, benchArm{
			"affine4/composed-hostmask", quantizedBytes(testKVQuantizations["affine4"], Hkv, T, D) * 2,
			perForward(func(b *batch.Batch) []*mlx.Array {
				qkv := caches.quant["affine4"]
				mask := CausalMask().AsArray(b, T, mlx.DTypeFloat32)
				out := make([]*mlx.Array, benchLayers)
				for l := range out {
					out[l] = composedAttention(layerQuery(queries, out, l), &qkv[l], scale, mask, nil, nil)
				}
				return out
			}),
		})
	}

	// Cumulative composed stages, differenced below so each kernel's share is
	// visible without the eval floor.
	stageModes := []string{"affine4", "affine8"}
	stageArms := map[string]int{}
	for _, mode := range stageModes {
		for _, stage := range []string{"qk", "qk+softmax"} {
			stageArms[mode+"/"+stage] = len(arms)
			arms = append(arms, benchArm{mode + "/" + stage, 0, perForward(composedStage(queries, caches.quant[mode], T, L, scale, stage))})
		}
	}

	times := runArms(arms)
	for i, arm := range arms {
		median := times[i][benchRounds/2]
		spread := float64(times[i][benchRounds*3/4]-times[i][benchRounds/4]) / float64(median) * 100
		perCall := float64(median.Microseconds()) / benchLayers
		marginal := max(median-evalFloor, 0)
		perCallMarginal := float64(marginal.Microseconds()) / benchLayers
		gbps := "      -"
		if marginal > 0 {
			gbps = fmt.Sprintf("%7.1f", float64(arm.bytes)*benchLayers/marginal.Seconds()/1e9)
		}
		fmt.Printf("%s %-20s %9.1f us/call %9.1f us/call net %s GB/s  spread %4.1f%%\n",
			tag, arm.name, perCall, perCallMarginal, strings.TrimSpace(gbps), spread)
	}

	if L > 1 {
		marginal := func(i int) float64 {
			return float64(max(times[i][benchRounds/2]-evalFloor, 0).Microseconds()) / benchLayers
		}
		for _, mode := range stageModes {
			qk := marginal(stageArms[mode+"/qk"])
			qkSm := marginal(stageArms[mode+"/qk+softmax"])
			fmt.Printf("%s %-20s %9.1f us/call\n", tag, mode+"/piece-qk", qk)
			fmt.Printf("%s %-20s %9.1f us/call\n", tag, mode+"/piece-softmax", qkSm-qk)
			fmt.Printf("%s %-20s %9.1f us/call\n", tag, mode+"/piece-pv", marginal(composedArm[mode])-qkSm)
		}
		fmt.Printf("%s %-20s %9.1f us/call\n", tag, "affine4/mask-device-vs-host", marginal(composedArm["affine4"])-marginal(hostMaskArm))
	}
}

// layerQuery returns layer l's queries with a zero term taken from the previous
// layer's output. The layers then run one after another, as in a forward pass;
// independent layers would overlap on the GPU and hide the latency of kernels
// that launch few threadgroups. The first element of every output is finite.
func layerQuery(queries, out []*mlx.Array, l int) *mlx.Array {
	if l == 0 {
		return queries[0]
	}
	prev := out[l-1]
	start := make([]int32, prev.NumDims())
	stop := make([]int32, prev.NumDims())
	for i := range stop {
		stop[i] = 1
	}
	dep := mlx.Reshape(mlx.SliceStartStop(prev, start, stop), 1, 1, 1, 1).AsType(queries[l].DType())
	return mlx.Add(queries[l], mlx.MulScalar(dep, 0))
}

// sliceLayer selects one layer from a tensor whose leading axis is the layer.
func sliceLayer(a *mlx.Array, l int) *mlx.Array {
	switch a.NumDims() {
	case 4:
		return a.Slice(mlx.Slice(l, l+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
	case 3:
		return a.Slice(mlx.Slice(l, l+1), mlx.Slice(), mlx.Slice())
	default:
		panic("sliceLayer: unexpected tensor rank")
	}
}

// sliceQuantized selects one layer from quantized planes whose leading axis is
// the layer.
func sliceQuantized(kv QuantizedKV, l int) QuantizedKV {
	out := QuantizedKV{}
	if kv.Data != nil {
		out.Data = sliceLayer(kv.Data, l)
	}
	if kv.Scales != nil {
		out.Scales = sliceLayer(kv.Scales, l)
	}
	if kv.Biases != nil {
		out.Biases = sliceLayer(kv.Biases, l)
	}
	return out
}

// composedStage builds the cumulative composed graph up to a named stage, so
// differencing adjacent stages isolates one kernel without the eval floor.
func composedStage(queries []*mlx.Array, qkv []quantizedKV, T, L int, scale float32, stage string) func(*batch.Batch) []*mlx.Array {
	return func(b *batch.Batch) []*mlx.Array {
		d := dispatchInputs{batch: b, mask: CausalMask(), K: T, dtype: mlx.DTypeBFloat16, quantized: true}.resolve()
		out := make([]*mlx.Array, benchLayers)
		for l := range out {
			kv := &qkv[l]
			B, Hq, Dl := queries[l].Dim(0), queries[l].Dim(1), queries[l].Dim(3)
			Hkv := kv.k.Data.Dim(1)
			R := Hq / Hkv
			rows := mlx.Reshape(mlx.MulScalar(layerQuery(queries, out, l), scale), int32(B), int32(Hkv), int32(R*L), int32(Dl))
			scores := mlx.QuantizedMatmul(rows, kv.k.Data, kv.k.Scales, kv.k.Biases,
				true, kv.kq.GroupSize, kv.kq.Bits, kv.kq.Mode, nil)
			scores = mlx.Reshape(scores, int32(B), int32(Hkv), int32(R), int32(L), int32(T))
			if d.arr != nil {
				scores = mlx.Add(scores, mlx.ExpandDims(d.arr, 2))
			}
			if stage == "qk" {
				out[l] = scores
				continue
			}
			out[l] = mlx.Reshape(mlx.SoftmaxAxis(scores, 4, true), int32(B), int32(Hkv), int32(R*L), int32(T))
		}
		return out
	}
}

type benchArm struct {
	name  string
	bytes int64
	fn    func()
}

// runArms warms each arm, then times one sample per arm per round, returning
// sorted per-arm durations.
func runArms(arms []benchArm) [][]time.Duration {
	for range benchWarmup {
		for _, arm := range arms {
			arm.fn()
		}
	}
	times := make([][]time.Duration, len(arms))
	for range benchRounds {
		for i, arm := range arms {
			start := time.Now()
			arm.fn()
			times[i] = append(times[i], time.Since(start))
		}
	}
	for _, ts := range times {
		slices.Sort(ts)
	}
	return times
}

// quantizedBytes is the K (or V) plane footprint in bytes: packed values plus
// per-group scales and, in affine mode, biases at the compute dtype.
func quantizedBytes(q KVQuantization, Hkv, T, D int) int64 {
	rows := int64(Hkv) * int64(T)
	bytes := rows * int64(D) * int64(q.Bits) / 8
	groups := rows * int64(D) / int64(q.GroupSize)
	bytes += groups * 2
	if q.Mode == "affine" {
		bytes += groups * 2
	}
	return bytes
}

func timeCall(fn func() *mlx.Array) time.Duration {
	call := func() { mlx.Scoped(func() { mlx.Eval(fn()) }) }
	for range benchWarmup {
		call()
	}
	samples := make([]time.Duration, 0, benchRounds)
	for range benchRounds {
		start := time.Now()
		call()
		samples = append(samples, time.Since(start))
	}
	slices.Sort(samples)
	return samples[len(samples)/2]
}

// peakCopyLine measures this machine's achievable copy bandwidth, the ceiling
// every GB/s figure above should be read against.
func peakCopyLine() string {
	held := mlx.NewScope()
	defer held.Close()
	const n = 128 << 20 // 512 MiB of bfloat16
	src := mlx.Zeros(mlx.DTypeBFloat16, n)
	held.Attach(src)
	dst := mlx.Zeros(mlx.DTypeBFloat16, n)
	held.Attach(dst)

	// Add reads both operands and writes the result: 3 buffers of traffic.
	bytes := int64(3) * n * 2
	add := func() *mlx.Array { return mlx.Add(src, dst) }
	for range benchWarmup {
		mlx.Scoped(func() { mlx.Eval(add()) })
	}
	samples := make([]time.Duration, 0, benchRounds)
	for range benchRounds {
		start := time.Now()
		mlx.Scoped(func() { mlx.Eval(add()) })
		samples = append(samples, time.Since(start))
	}
	slices.Sort(samples)
	median := samples[len(samples)/2]
	gbps := float64(bytes) / median.Seconds() / 1e9
	return strings.Repeat("-", 8) + fmt.Sprintf(" peak copy: %.1f GB/s (3 x 512 MiB traffic, median %v)", gbps, median)
}

// provenanceLine names the MLX library this run loaded and hashes it, so a
// result can be attributed to one arm of an A/B.
func provenanceLine() string {
	path, err := mlx.LoadedLibraryPath()
	if err != nil {
		return "mlx library: unknown (" + err.Error() + ")"
	}
	lib := filepath.Join(filepath.Dir(path), "libmlx.dylib")
	sum := "missing"
	if data, err := os.ReadFile(lib); err == nil {
		sum = fmt.Sprintf("%x", sha256.Sum256(data))
	}
	return fmt.Sprintf("mlx library: %s libmlx.dylib sha256:%s", path, sum)
}

// gpuWarmup brings clocks up and settles the allocator before the grid runs.
func gpuWarmup() {
	held := mlx.NewScope()
	defer held.Close()
	const n = 64 << 20
	a := mlx.Zeros(mlx.DTypeBFloat16, n)
	b := mlx.Zeros(mlx.DTypeBFloat16, n)
	held.Attach(a, b)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mlx.Scoped(func() { mlx.Eval(mlx.Add(a, b)) })
	}
}
