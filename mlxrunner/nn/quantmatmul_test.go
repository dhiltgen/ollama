package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestQuantizedMatmulFewRowsParity pins the non-transposed quantized product
// against dequantize + matmul at the batched row counts a verify block's value
// product has, across the row and reduction sizes where MLX switches kernels.
// Float32 inputs keep the comparison free of output rounding; the bfloat16
// shapes cover 16-bit inputs, mostly at reductions that end inside a 64-wide
// tile, as a live cache does.
func TestQuantizedMatmulFewRowsParity(t *testing.T) {
	type shape struct{ M, K, N, B int }
	for _, set := range []struct {
		dtype     mlx.DType
		tolerance float64
		shapes    []shape
	}{
		{mlx.DTypeFloat32, 1e-3, []shape{
			{8, 4096, 256, 2},
			{16, 4096, 256, 2},
			{17, 4096, 256, 2},
			{24, 4096, 256, 1},
			{32, 4096, 256, 1},
			{24, 4096, 256, 2},
			{32, 4096, 256, 2},
			{32, 4096, 4096, 2},
			{48, 4096, 2048, 2},
			{48, 8192, 256, 2},
			{64, 8192, 256, 2},
			{24, 4200, 256, 1},
			{32, 1000, 256, 3},
		}},
		{mlx.DTypeBFloat16, 1e-2, []shape{
			{8, 2048 + 37, 256, 2},
			{8, 2048 - 27, 256, 2},
			{7, 4096 + 37, 256, 2},
			{6, 32768 + 37, 256, 1},
			{5, 32768 + 37, 256, 1},
			{64, 4096 + 37, 256, 2},
			{65, 4096 + 37, 256, 1},
			{33, 32768, 256, 1},
			{32, 32768, 256, 1},
		}},
	} {
		for name, q := range testKVQuantizations {
			if q.Mode != "affine" {
				continue
			}
			for _, tc := range set.shapes {
				shape := tc
				mlxtest.RunSubtest(t, fmt.Sprintf("%s/%s/M%d/K%d/N%d/B%d", set.dtype, name, shape.M, shape.K, shape.N, shape.B), func(t *mlxtest.T) {
					x := testNormal(1, 1, shape.B, shape.M, shape.K).AsType(set.dtype)
					w := testNormal(2, 1, shape.B, shape.K, shape.N).AsType(set.dtype)
					wq := q.Quantize(w)
					got := mlx.QuantizedMatmul(x, wq.Data, wq.Scales, wq.Biases, false, q.GroupSize, q.Bits, q.Mode, nil)
					want := mlx.Matmul(x.AsType(mlx.DTypeFloat32), q.Dequantize(wq, mlx.DTypeFloat32))
					diff := maxAbsDiff(got, want)
					magnitude := maxAbs(want)
					if diff > set.tolerance*magnitude {
						t.Fatalf("quantized product differs from dequantize + matmul by %g (magnitude %g)", diff, magnitude)
					}
				})
			}
		}
	}
}

// maxAbs is the largest absolute value in a.
func maxAbs(a *mlx.Array) float64 {
	var out float64
	for _, v := range hostFloats(a) {
		out = max(out, math.Abs(float64(v)))
	}
	return out
}
