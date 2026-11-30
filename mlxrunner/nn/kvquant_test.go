package nn

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var testKVQuantizations = map[string]KVQuantization{
	"affine8": {Mode: "affine", GroupSize: 64, Bits: 8},
	"affine4": {Mode: "affine", GroupSize: 64, Bits: 4},
	"mxfp8":   {Mode: "mxfp8", GroupSize: 32, Bits: 8},
	"mxfp4":   {Mode: "mxfp4", GroupSize: 32, Bits: 4},
	"nvfp4":   {Mode: "nvfp4", GroupSize: 16, Bits: 4},
}

func TestKVQuantizationForDim(t *testing.T) {
	affine := testKVQuantizations["affine8"]
	tests := []struct {
		name  string
		q     KVQuantization
		dim   int
		group int
		ok    bool
	}{
		{"disabled", KVQuantization{}, 128, 0, false},
		{"affine fits", affine, 128, 64, true},
		{"affine falls back to 32", affine, 96, 32, true},
		{"affine indivisible", affine, 80, 0, false},
		{"mxfp8 fits", testKVQuantizations["mxfp8"], 96, 32, true},
		{"mxfp8 indivisible", testKVQuantizations["mxfp8"], 80, 0, false},
		{"nvfp4 fits 80", testKVQuantizations["nvfp4"], 80, 16, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := tt.q.ForDim(tt.dim)
			if ok != tt.ok || got.GroupSize != tt.group {
				t.Fatalf("ForDim(%d) = (%+v, %v), want group %d ok %v", tt.dim, got, ok, tt.group, tt.ok)
			}
		})
	}
}

// TestQuantizedKVHistoryAttention checks that attention over a quantized
// history equals attention over its dequantized keys and values, and that
// quantization error stays within each format's expected range.
func TestQuantizedKVHistoryAttention(t *testing.T) {
	for name, q := range testKVQuantizations {
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			if q.Mode != "affine" && !mlx.GPUIsAvailable() {
				t.Skip("floating-point quantization modes require a GPU backend")
			}
			const B, Hq, Hkv, L, T, D = 1, 4, 2, 3, 40, 64
			queries := testNormal(1, B, Hq, L, D)
			keys := testNormal(2, B, Hkv, T, D)
			values := testNormal(3, B, Hkv, T, D)

			kq, vq := q.Quantize(keys), q.Quantize(values)
			for _, kv := range []QuantizedKV{kq, vq} {
				for _, a := range kv.Arrays() {
					if a.Dim(2) != T {
						t.Fatalf("quantized array %v does not keep the sequence axis", a.Dims())
					}
				}
			}
			history := NewQuantizedKVHistory(kq, vq, q, q, mlx.DTypeBFloat16, nil)
			if history.K().DType() != mlx.DTypeBFloat16 || history.K().Dim(2) != T || history.K().Dim(3) != D {
				t.Fatalf("dequantized keys %v %v, want bfloat16 [..., %d, %d]", history.K().DType(), history.K().Dims(), T, D)
			}

			b := newBatch([]int32{int32(T - L)}, L, nil)
			scale := float32(0.125)
			got := ScaledDotProductAttention(b, queries, scale, WithKVHistory(history), WithMask(CausalMask()))
			reference := NewKVHistory(q.Dequantize(kq, mlx.DTypeBFloat16), q.Dequantize(vq, mlx.DTypeBFloat16), nil)
			want := ScaledDotProductAttention(b, queries, scale, WithKVHistory(reference), WithMask(CausalMask()))
			// Short query chunks compose over the quantized planes, so the two
			// paths differ by reduction order rather than bit for bit.
			if diff := maxAbsDiff(got, want); diff > attentionTolerance {
				t.Fatalf("quantized history attention differs from dequantized reference by %g", diff)
			}

			roundTrip := maxAbsDiff(q.Dequantize(kq, mlx.DTypeFloat32), keys.AsType(mlx.DTypeFloat32))
			// Values reach about 3.5. E4M3 keeps 3 mantissa bits and the 4-bit
			// formats at most 1, so their bounds follow relative precision.
			limit := map[string]float64{"affine8": 0.05, "mxfp8": 0.25}[name]
			if q.Bits == 4 {
				limit = 1.0
			}
			if roundTrip > limit {
				t.Fatalf("round-trip error %g exceeds %g", roundTrip, limit)
			}
		})
	}
}

// testNormal returns deterministic, roughly unit-variance bfloat16 values.
func testNormal(seed uint64, dims ...int) *mlx.Array {
	n := 1
	for _, d := range dims {
		n *= d
	}
	vals := make([]float32, n)
	state := seed*0x9e3779b97f4a7c15 + 1
	for i := range vals {
		var sum float32
		for range 4 {
			state = state*6364136223846793005 + 1442695040888963407
			sum += float32(state>>40) / float32(1<<24)
		}
		vals[i] = (sum - 2) * 1.73
	}
	return mlx.FromValues(vals, dims...).AsType(mlx.DTypeBFloat16)
}

// maxAbsDiff compares element by element. Floats reads raw storage, and some
// kernels (fast SDPA's split path) return strided outputs, so copy to row-major
// first.
func maxAbsDiff(a, b *mlx.Array) float64 {
	x := mlx.Contiguous(a.AsType(mlx.DTypeFloat32), false)
	y := mlx.Contiguous(b.AsType(mlx.DTypeFloat32), false)
	mlx.Eval(x, y)
	var diff float64
	ys := y.Floats()
	for i, v := range x.Floats() {
		diff = max(diff, math.Abs(float64(v-ys[i])))
	}
	return diff
}
