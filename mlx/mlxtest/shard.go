package mlxtest

import (
	"fmt"
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// Weight is a bf16 [rows, cols] matrix of small values that vary with seed.
func Weight(rows, cols, seed int) *mlx.Array {
	values := make([]float32, rows*cols)
	for i := range values {
		values[i] = float32((i*7+seed*13)%29-14) * .01
	}
	return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
}

// shardTolerance is how far a tensor split's summed shards may stray from the
// whole computation whose largest output is scale: summing bf16 partial
// products reorders the reduction.
func shardTolerance(scale float64) float64 { return .02*scale + 1e-3 }

// CheckShardSums reports each output, named in order by names, whose sum over
// the ranks of a size-way tensor split strays from want, the whole
// computation's outputs. rank returns one rank's outputs.
func CheckShardSums(t *T, names []string, want []*mlx.Array, size int, rank func(rank int) []*mlx.Array) {
	t.Helper()
	if len(want) != len(names) {
		t.Fatalf("the whole computation has %d outputs, want %d", len(want), len(names))
	}
	sums := make([]*mlx.Array, len(names))
	for r := range size {
		parts := rank(r)
		if len(parts) != len(names) {
			t.Fatalf("rank %d has %d outputs, want %d", r, len(parts), len(names))
		}
		for i, part := range parts {
			if r == 0 {
				sums[i] = part
			} else {
				sums[i] = mlx.Add(sums[i], part)
			}
		}
	}
	for i, name := range names {
		if problem := shardDifference(sums[i], want[i]); problem != "" {
			t.Errorf("%s: %s", name, problem)
		}
	}
}

// shardDifference describes how got, the ranks' sum, differs from want; empty
// when it matches within shardTolerance.
func shardDifference(got, want *mlx.Array) string {
	if !slices.Equal(got.Dims(), want.Dims()) {
		return fmt.Sprintf("shards sum to shape %v, the whole is %v", got.Dims(), want.Dims())
	}
	got, want = got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mlx.Eval(got, want)
	gv, wv := got.Floats(), want.Floats()
	if len(wv) == 0 {
		return "the whole computation is empty"
	}
	var worst, scale float64
	for j := range wv {
		worst = math.Max(worst, math.Abs(float64(gv[j]-wv[j])))
		scale = math.Max(scale, math.Abs(float64(wv[j])))
	}
	if math.IsNaN(scale) || math.IsInf(scale, 0) {
		return "the whole computation is not finite"
	}
	if math.IsNaN(worst) || worst > shardTolerance(scale) {
		return fmt.Sprintf("shards differ from the whole by %g (output scale %g)", worst, scale)
	}
	return ""
}
