package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// Composed attention reads the same quantized values as every reference below,
// so the paths differ only in reduction order and in the precision the scores
// are held at. On scores of order sqrt(D) that is a relative 2^-8 (bfloat16
// epsilon) wobble, which after softmax moves an output of order 1 by well under
// attentionTolerance.
const attentionTolerance = 0.02

// composedParityShapes covers every requested head ratio, query length, key
// length and head dim.
func composedParityShapes() []struct{ R, L, T, D int } {
	var out []struct{ R, L, T, D int }
	for _, R := range []int{1, 2, 6, 8} {
		for _, L := range []int{1, 2, 8} {
			for _, T := range []int{37, 300} {
				for _, D := range []int{64, 128, 256} {
					out = append(out, struct{ R, L, T, D int }{R, L, T, D})
				}
			}
		}
	}
	return out
}

// TestComposedQuantizedAttentionParity checks composed attention against a host
// attention oracle, and against the dequantize + fast-SDPA reference wherever
// that kernel is known to compute the same math. Decode-length MHA calls go
// through ScaledDotProductAttention, which is where the policy selects the
// composed path; every other shape calls composedAttention directly, so shapes
// the policy routes to the dequantize path are checked too (see
// composedQuantized).
func TestComposedQuantizedAttentionParity(t *testing.T) {
	const Hkv = 2
	for name, q := range testKVQuantizations {
		if q.Mode != "affine" && !mlx.GPUIsAvailable() {
			continue
		}
		for _, s := range composedParityShapes() {
			shape := s
			mlxtest.RunSubtest(t, fmt.Sprintf("%s/R%d/L%d/T%d/D%d", name, shape.R, shape.L, shape.T, shape.D), func(t *mlxtest.T) {
				Hq := Hkv * shape.R
				off := int32(shape.T - shape.L)
				queries := testNormal(1, 1, Hq, shape.L, shape.D)
				keys := testNormal(2, 1, Hkv, shape.T, shape.D)
				values := testNormal(3, 1, Hkv, shape.T, shape.D)
				scale := float32(1 / math.Sqrt(float64(shape.D)))

				history := NewQuantizedKVHistory(q.Quantize(keys), q.Quantize(values), q, q, mlx.DTypeBFloat16, nil)
				reference := quantizedReference(q, q, history, mlx.DTypeBFloat16)
				b := newBatch([]int32{off}, shape.L, nil)
				hostQ, hostK, hostV := hostFloats(queries), hostFloats(reference.K()), hostFloats(reference.V())

				for _, m := range parityMasks(shape.L, shape.T, int(off)) {
					// The policy composes exactly M == 1 decode calls.
					throughPolicy := shape.R == 1 && shape.L == 1
					var got *mlx.Array
					if throughPolicy {
						got = ScaledDotProductAttention(b, queries, scale, WithKVHistory(history), WithMask(m.mask))
						if !dispatchIsComposed(b, m.mask, nil, shape.T) {
							t.Fatalf("%s: composed path was not taken", m.name)
						}
					} else {
						got = composedDirect(b, queries, history, m.mask, scale)
					}
					maskVals := hostFloats(m.mask.AsArray(b, shape.T, mlx.DTypeFloat32))
					oracle := mlx.FromValues(hostAttention(hostQ, hostK, hostV, maskVals, Hq, Hkv, shape.L, shape.T, shape.D, scale), 1, Hq, shape.L, shape.D)
					if diff := maxAbsDiff(got, oracle); diff > attentionTolerance {
						t.Fatalf("%s: composed vs host attention: max abs diff %g exceeds %g", m.name, diff, attentionTolerance)
					}
					want := ScaledDotProductAttention(b, queries, scale, WithKVHistory(reference), WithMask(m.mask))
					if diff := maxAbsDiff(got, want); diff > attentionTolerance {
						t.Fatalf("%s: composed vs fast SDPA: max abs diff %g exceeds %g", m.name, diff, attentionTolerance)
					}
				}
			})
		}
	}
}

// TestComposedQuantizedAttentionLongCacheParity pins composed attention against
// dequantize + fast SDPA at cache lengths long enough for the quantized
// products to take their long-reduction dispatch, and through the policy
// wherever the policy now selects it, so a wrong dispatch shows up as a value
// error rather than as a timing.
func TestComposedQuantizedAttentionLongCacheParity(t *testing.T) {
	const Hkv = 2
	for name, q := range testKVQuantizations {
		if q.Mode != "affine" && !mlx.GPUIsAvailable() {
			continue
		}
		for _, tc := range []struct{ R, L, T, D int }{
			{17, 1, 4096, 128},
			{6, 2, 4096 + 37, 256},
			{4, 4, 4096 + 37, 128},
			{8, 4, 4096, 128},
			{6, 4, 4096 + 37, 256},
			{4, 8, 4096 + 37, 128},
			{6, 8, 4096, 256},
			{8, 8, 4096 + 37, 128},
			{6, 8, 8192 + 37, 256},
			{6, 9, 8192, 256},
			{8, 9, 4096 + 37, 128},
			{6, 1, 32768 + 37, 256},
		} {
			shape := tc
			mlxtest.RunSubtest(t, fmt.Sprintf("%s/R%d/L%d/T%d/D%d", name, shape.R, shape.L, shape.T, shape.D), func(t *mlxtest.T) {
				Hq := Hkv * shape.R
				queries := testNormal(1, 1, Hq, shape.L, shape.D)
				keys := testNormal(2, 1, Hkv, shape.T, shape.D)
				values := testNormal(3, 1, Hkv, shape.T, shape.D)
				scale := float32(1 / math.Sqrt(float64(shape.D)))

				history := NewQuantizedKVHistory(q.Quantize(keys), q.Quantize(values), q, q, mlx.DTypeBFloat16, nil)
				reference := quantizedReference(q, q, history, mlx.DTypeBFloat16)
				b := newBatch([]int32{int32(shape.T - shape.L)}, shape.L, nil)
				var got *mlx.Array
				if history.composedQuantized(Hq, shape.L, shape.D) != nil {
					got = ScaledDotProductAttention(b, queries, scale, WithKVHistory(history), WithMask(CausalMask()))
					if !dispatchIsComposed(b, CausalMask(), nil, shape.T) {
						t.Fatal("composed path was not taken")
					}
				} else {
					got = composedDirect(b, queries, history, CausalMask(), scale)
				}
				want := ScaledDotProductAttention(b, queries, scale, WithKVHistory(reference), WithMask(CausalMask()))
				if diff := maxAbsDiff(got, want); diff > attentionTolerance {
					t.Fatalf("composed vs dequantize + fast SDPA: max abs diff %g exceeds %g", diff, attentionTolerance)
				}
			})
		}
	}
}

// composedDirect runs the composed kernel for a history whose shape the policy
// keeps on the dequantize path, mirroring what resolveComposed would pass.
func composedDirect(b *batch.Batch, q *mlx.Array, history *KVHistory, mask AttentionMask, scale float32) *mlx.Array {
	var arr *mlx.Array
	if !mask.IsZero() {
		arr = mask.AsArray(b, history.quant.k.Data.Dim(2), mlx.DTypeFloat32)
	}
	return composedAttention(q, history.quant, scale, arr, nil, nil)
}

// TestComposedDispatchResolution pins resolve's composed branch: masks
// materialize (the native window is never taken), an applier's contribution
// lands in the tensor, and query padding exposes queryValid.
func TestComposedDispatchResolution(t *testing.T) {
	for _, tc := range []struct {
		name      string
		L         int
		mask      AttentionMask
		withApp   bool
		qLens     []int32
		wantArr   bool
		wantValid bool
	}{
		{name: "zero-decode", L: 1},
		{name: "causal-decode", L: 1, mask: CausalMask()},
		{name: "causal-multi-row", L: 4, mask: CausalMask(), wantArr: true},
		{name: "relaxed", L: 4, mask: CausalMask().Relax(0, 0, 4, 0, 2), wantArr: true},
		{name: "applier", L: 4, mask: CausalMask(), withApp: true, wantArr: true},
		{name: "q-padding", L: 4, mask: CausalMask(), qLens: []int32{3}, wantArr: true, wantValid: true},
	} {
		test := tc
		mlxtest.RunSubtest(t, test.name, func(t *mlxtest.T) {
			const T = 16
			calls := 0
			var applier MaskApplier = recordingApplier{w: 3, l: test.L, K: T, calls: &calls}
			if !test.withApp {
				applier = nil
			}
			b := newBatch([]int32{int32(T - test.L)}, test.L, test.qLens)
			inputs := dispatchInputs{batch: b, mask: test.mask, applier: applier, K: T, dtype: mlx.DTypeBFloat16, quantized: true}
			d := inputs.resolve()
			if !d.quantized {
				t.Fatal("resolve dropped the composed path")
			}
			if d.window != 0 || d.mode != "" {
				t.Fatalf("dispatch = {mode:%q window:%d}, want no kernel mask", d.mode, d.window)
			}
			if (d.arr != nil) != test.wantArr {
				t.Fatalf("arr set = %v, want %v", d.arr != nil, test.wantArr)
			}
			if (d.queryValid != nil) != test.wantValid {
				t.Fatalf("queryValid set = %v, want %v", d.queryValid != nil, test.wantValid)
			}
			if test.withApp && calls == 0 {
				t.Fatal("applier was not consulted")
			}
		})
	}
}

// TestComposedPolicy pins which calls the policy composes: the whole
// group-query row block up to a verify block's worth of query rows, once the
// cache is long enough for the plane traffic to dominate.
func TestComposedPolicy(t *testing.T) {
	// Hkv is 2 throughout, so the head ratio is Hq/2 and the row cap is D/2.
	for _, tc := range []struct {
		name        string
		mode        string
		Hq, L, T, D int
		composed    bool
	}{
		{"mha-decode", "affine8", 2, 1, 64, 64, true},
		{"gqa-decode-short-cache", "affine8", 4, 1, 1024, 64, true},
		{"gqa-decode", "affine8", 4, 1, 32768, 64, true},
		{"gqa-decode-4bit", "affine4", 4, 1, 32768, 64, true},
		{"gqa-decode-fp", "mxfp8", 4, 1, 32768, 64, true},
		{"gqa-decode-wide-block", "affine8", 34, 1, 32768, 64, true},
		{"gqa-decode-block-above-cap", "affine8", 66, 1, 32768, 64, false},
		{"mha-verify", "affine8", 2, 2, 8192, 64, true},
		{"gqa-verify", "affine4", 4, 4, 32768, 64, true},
		{"gqa-verify-fp", "nvfp4", 4, 4, 32768, 64, true},
		{"gqa-verify-8bit", "affine8", 4, 8, 32768, 64, true},
		{"gqa-verify-fp-8bit", "mxfp4", 4, 8, 32768, 64, true},
		{"gqa-verify-narrow-head", "mxfp4", 12, 8, 32768, 64, false},
		{"gqa-verify-wide-head", "mxfp4", 12, 8, 32768, 256, true},
		{"gqa-verify-max-block", "affine4", 12, 9, 8192, 256, true},
		{"gqa-verify-at-cap", "affine8", 16, 8, 8192, 128, true},
		{"gqa-verify-above-cap", "affine8", 16, 9, 8192, 128, false},
		{"gqa-verify-short-cache", "affine8", 4, 4, 1024, 64, false},
		{"decode-short-cache", "affine8", 4, 1, 1024, 64, true},
		{"mha-prefill-chunk", "affine8", 2, 10, 8192, 64, false},
	} {
		test := tc
		mlxtest.RunSubtest(t, test.name, func(t *mlxtest.T) {
			q := testKVQuantizations[test.mode]
			const Hkv = 2
			D := test.D
			keys := testNormal(21, 1, Hkv, test.T, D)
			values := testNormal(22, 1, Hkv, test.T, D)
			history := NewQuantizedKVHistory(q.Quantize(keys), q.Quantize(values), q, q, mlx.DTypeBFloat16, nil)
			queries := testNormal(23, 1, test.Hq, test.L, D)
			b := newBatch([]int32{int32(test.T - test.L)}, test.L, nil)
			ScaledDotProductAttention(b, queries, 0.125, WithKVHistory(history))
			if got := dispatchIsComposed(b, AttentionMask{}, nil, test.T); got != test.composed {
				t.Fatalf("composed = %v, want %v", got, test.composed)
			}
		})
	}
}

// hostFloats reads a in row-major order. Floats reads raw storage, and some
// kernels return strided outputs.
func hostFloats(a *mlx.Array) []float32 {
	a = mlx.Contiguous(a.AsType(mlx.DTypeFloat32), false)
	mlx.Eval(a)
	return a.Floats()
}

// hostAttention is the float32 attention oracle: softmax(q kT * scale + mask) v
// with query head h reading KV head h/R.
func hostAttention(q, k, v, mask []float32, Hq, Hkv, L, T, D int, scale float32) []float32 {
	R := Hq / Hkv
	out := make([]float32, Hq*L*D)
	scores := make([]float32, T)
	for h := range Hq {
		kh := h / R
		for l := range L {
			best := float32(math.Inf(-1))
			for tk := range T {
				var s float32
				for d := range D {
					s += q[(h*L+l)*D+d] * k[(kh*T+tk)*D+d]
				}
				s = s*scale + mask[l*T+tk]
				scores[tk] = s
				best = max(best, s)
			}
			var denom float32
			for tk := range T {
				scores[tk] = float32(math.Exp(float64(scores[tk] - best)))
				denom += scores[tk]
			}
			for d := range D {
				var acc float32
				for tk := range T {
					acc += scores[tk] / denom * v[(kh*T+tk)*D+d]
				}
				out[(h*L+l)*D+d] = acc
			}
		}
	}
	return out
}

// parityMasks builds the four mask shapes SDPA must reproduce.
func parityMasks(L, T, off int) []struct {
	name string
	mask AttentionMask
} {
	// A finite additive mask keeps every row attendable, so both paths
	// produce real values instead of the NaN an all-blocked row would give.
	vals := make([]float32, L*T)
	for i := range vals {
		if (i*7)%5 == 0 {
			vals[i] = -2
		}
	}
	array := mlx.FromValues(vals, 1, 1, L, T)
	relax := CausalMask().Relax(0, off, off+L, off, off+2)
	return []struct {
		name string
		mask AttentionMask
	}{
		{"zero", AttentionMask{}},
		{"causal", CausalMask()},
		{"array", ArrayMask(array)},
		{"relax", relax},
	}
}

// quantizedReference builds the dequantize + fast-SDPA reference over the same
// quantized planes as history.
func quantizedReference(kq, vq KVQuantization, history *KVHistory, dtype mlx.DType) *KVHistory {
	if history.quant == nil {
		panic("quantizedReference: history is not quantized")
	}
	return NewKVHistory(kq.Dequantize(history.quant.k, dtype), vq.Dequantize(history.quant.v, dtype), nil)
}

// dispatchIsComposed proves the memoized dispatch for this call composed
// attention rather than falling back to the fast kernel.
func dispatchIsComposed(b *batch.Batch, mask AttentionMask, applier MaskApplier, T int) bool {
	key := dispatchInputs{batch: b, mask: mask, applier: applier, K: T, dtype: mlx.DTypeBFloat16, quantized: true}
	d, ok := b.Memo.Get(key)
	return ok && d.(sdpaDispatch).quantized
}

// TestComposedQuantizedAttentionSinks pins that sink logits join the composed
// softmax denominator exactly as the fast-SDPA sinks argument does, for a
// policy-selected decode call and for a GQA query block composed directly.
func TestComposedQuantizedAttentionSinks(t *testing.T) {
	for name, q := range testKVQuantizations {
		for _, tc := range []struct {
			name    string
			Hq, Hkv int
			L       int
			policy  bool
		}{
			{"mha-decode", 4, 4, 1, true},
			{"gqa-verify", 4, 2, 2, false},
		} {
			shape := tc
			mlxtest.RunSubtest(t, name+"/"+shape.name, func(t *mlxtest.T) {
				const T, D = 41, 64
				scale := float32(0.1)
				queries := testNormal(4, 1, shape.Hq, shape.L, D)
				keys := testNormal(5, 1, shape.Hkv, T, D)
				values := testNormal(6, 1, shape.Hkv, T, D)
				sinks := mlx.FromValues([]float32{0.5, -0.25, 1, -1.5}, shape.Hq).AsType(mlx.DTypeBFloat16)
				history := NewQuantizedKVHistory(q.Quantize(keys), q.Quantize(values), q, q, mlx.DTypeBFloat16, nil)
				reference := quantizedReference(q, q, history, mlx.DTypeBFloat16)

				b := newBatch([]int32{int32(T - shape.L)}, shape.L, nil)
				want := ScaledDotProductAttention(b, queries, scale, WithKVHistory(reference), WithSinks(sinks))
				var got *mlx.Array
				if shape.policy {
					got = ScaledDotProductAttention(b, queries, scale, WithKVHistory(history), WithSinks(sinks))
					if !dispatchIsComposed(b, AttentionMask{}, nil, T) {
						t.Fatal("composed path was not taken")
					}
				} else {
					got = composedAttention(queries, history.quant, scale, nil, nil, sinks)
				}
				if diff := maxAbsDiff(got, want); diff > attentionTolerance {
					t.Fatalf("sink parity: max abs diff %g exceeds %g", diff, attentionTolerance)
				}
			})
		}
	}
}

// TestComposedQuantizedAttentionApplier pins that a cache applier's
// materialized mask reaches composed attention. The applier offers a native
// window that composed must ignore, and its keys are stored ring-rotated, so a
// wrong coordinate system shows up as a mismatch.
func TestComposedQuantizedAttentionApplier(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		q := testKVQuantizations["affine8"]
		const Hq, Hkv, L, T, D = 1, 1, 1, 8, 64
		const rotated = 3

		keys := testNormal(7, 1, Hkv, T, D)
		values := testNormal(8, 1, Hkv, T, D)
		// Ring-ordered storage: columns [T-rotated, T) then [0, T-rotated).
		rotK := mlx.Concatenate([]*mlx.Array{keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(T-rotated, T), mlx.Slice()), keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, T-rotated), mlx.Slice())}, 2)
		rotV := mlx.Concatenate([]*mlx.Array{values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(T-rotated, T), mlx.Slice()), values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, T-rotated), mlx.Slice())}, 2)

		// The mask lives in the rotated layout: allow only the last `rotated`
		// ring columns (the newest positions).
		vals := make([]float32, L*T)
		for i := range vals {
			vals[i] = float32(math.Inf(-1))
		}
		for row := range L {
			for k := L - row; k < rotated; k++ {
				vals[row*T+k] = 0
			}
		}
		ringMask := mlx.FromValues(vals, 1, 1, L, T)
		applier := arrayApplier{arr: ringMask}

		queries := testNormal(9, 1, Hq, L, D)
		history := NewQuantizedKVHistory(q.Quantize(rotK), q.Quantize(rotV), q, q, mlx.DTypeBFloat16, applier)
		reference := quantizedReference(q, q, history, mlx.DTypeBFloat16)

		b := newBatch([]int32{int32(T - L)}, L, nil)
		got := ScaledDotProductAttention(b, queries, 0.125, WithKVHistory(history), WithMask(CausalMask()))
		want := ScaledDotProductAttention(b, queries, 0.125, WithMask(ArrayMask(ringMask)),
			WithKVHistory(NewKVHistory(reference.K(), reference.V(), nil)))
		if !dispatchIsComposed(b, CausalMask(), applier, T) {
			t.Fatal("composed path was not taken")
		}
		if diff := maxAbsDiff(got, want); diff > attentionTolerance {
			t.Fatalf("applier parity: max abs diff %g exceeds %g", diff, attentionTolerance)
		}
	})
}

// arrayApplier stands in for a cache applier: it replaces the logical mask with
// its own storage-layout tensor and offers a native window that the composed
// path must not use.
type arrayApplier struct{ arr *mlx.Array }

func (a arrayApplier) ApplyMask(AttentionMask) AttentionMask { return ArrayMask(a.arr) }
func (a arrayApplier) NativeWindow() int                     { return 4 }

// TestComposedQuantizedAttentionRows pins that per-request quantized histories
// compose independently and join back into one output.
func TestComposedQuantizedAttentionRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		q := testKVQuantizations["affine4"]
		const Hq, Hkv, L, D = 2, 2, 1, 64
		lengths := []int{37, 300}
		queries := testNormal(10, 2, Hq, L, D)

		rows := make([]*KVHistory, len(lengths))
		var outputs []*mlx.Array
		for i, T := range lengths {
			keys := testNormal(uint64(11+i), 1, Hkv, T, D)
			values := testNormal(uint64(13+i), 1, Hkv, T, D)
			rows[i] = NewQuantizedKVHistory(q.Quantize(keys), q.Quantize(values), q, q, mlx.DTypeBFloat16, nil)
			reference := quantizedReference(q, q, rows[i], mlx.DTypeBFloat16)
			b := newBatch([]int32{int32(T - L)}, L, nil)
			outputs = append(outputs, ScaledDotProductAttention(b, queries.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice()), 0.125,
				WithKVHistory(reference), WithMask(CausalMask())))
		}

		b := newBatch([]int32{int32(lengths[0] - L), int32(lengths[1] - L)}, L, nil)
		got := ScaledDotProductAttention(b, queries, 0.125, WithKVHistory(NewRowKVHistory(rows)), WithMask(CausalMask()))
		want := mlx.Concatenate(outputs, 0)
		if !dispatchIsComposed(b.Row(0), CausalMask(), nil, lengths[0]) {
			t.Fatal("composed path was not taken for row 0")
		}
		if diff := maxAbsDiff(got, want); diff > attentionTolerance {
			t.Fatalf("row parity: max abs diff %g exceeds %g", diff, attentionTolerance)
		}
	})
}

// TestQuantizedMLAHistory covers MLA caches: keys quantized, the zero-width
// value placeholder kept as stored, and V derived from the dequantized keys.
func TestQuantizedMLAHistory(t *testing.T) {
	for _, name := range []string{"affine8", "nvfp4"} {
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			q := testKVQuantizations[name]
			if q.Mode != "affine" && !mlx.GPUIsAvailable() {
				t.Skip("floating-point quantization modes require a GPU backend")
			}
			const Hq, Hkv, L, T, Dk, valueDim = 2, 1, 1, 53, 576, 512
			keys := testNormal(16, 1, Hkv, T, Dk)
			placeholder := mlx.Zeros(mlx.DTypeFloat32, 1, Hkv, T, 0)
			var none KVQuantization
			history := NewQuantizedKVHistory(q.Quantize(keys), none.Quantize(placeholder), q, none, mlx.DTypeBFloat16, nil)
			if history.composedQuantized(Hq, L, Dk) != nil {
				t.Fatal("history with unquantized values took the composed path")
			}

			dequantized := q.Dequantize(q.Quantize(keys), mlx.DTypeBFloat16)
			reference := NewKVHistory(dequantized, dequantized.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, valueDim)), nil)
			queries := testNormal(17, 1, Hq, L, Dk)
			b := newBatch([]int32{int32(T - L)}, L, nil)
			const scale = float32(0.04)
			got := ScaledDotProductAttention(b, queries, scale, WithMLAHistory(history, valueDim))
			want := ScaledDotProductAttention(b, queries, scale, WithKVHistory(reference))
			if diff := maxAbsDiff(got, want); diff != 0 {
				t.Fatalf("MLA attention differs from dequantized reference by %g", diff)
			}
		})
	}
}

// TestComposedQuantizedLargeLFallsBack pins the length threshold: a chunk above
// composedAttentionMaxL keeps the dequantize path, even at one row per KV head.
func TestComposedQuantizedLargeLFallsBack(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		q := testKVQuantizations["affine8"]
		L := composedAttentionMaxL + 1
		const Hq, Hkv, T, D = 2, 2, 64, 64
		queries := testNormal(18, 1, Hq, L, D)
		keys := testNormal(19, 1, Hkv, T, D)
		values := testNormal(20, 1, Hkv, T, D)
		history := NewQuantizedKVHistory(q.Quantize(keys), q.Quantize(values), q, q, mlx.DTypeBFloat16, nil)
		b := newBatch([]int32{int32(T - L)}, L, nil)
		ScaledDotProductAttention(b, queries, 0.125, WithKVHistory(history))
		if dispatchIsComposed(b, AttentionMask{}, nil, T) {
			t.Fatal("long query chunk composed instead of dequantizing")
		}
	})
}
