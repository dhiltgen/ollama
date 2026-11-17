package mlx

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// Ordering a value after another must not change it, whatever the other's
// shape or type.
func TestAfterKeepsTheValue(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		x := FromValues([]float32{1.5, -2, 3, 4}, 2, 2)
		for name, dep := range map[string]*Array{
			"ints":   FromValues([]int32{7, 8, 9}, 3),
			"floats": FromValues([]float32{0.25}, 1, 1, 1),
		} {
			got := After(x, dep)
			if got.DType() != x.DType() || !slices.Equal(got.Dims(), x.Dims()) || !slices.Equal(got.Floats(), x.Floats()) {
				t.Errorf("after %s: %v %v %v, want x unchanged", name, got.DType(), got.Dims(), got.Floats())
			}
		}
		tokens := After(FromValues([]int32{4, 5}, 2), x)
		if tokens.DType() != DTypeInt32 || !slices.Equal(tokens.Ints(), []int32{4, 5}) {
			t.Errorf("ints after floats: %v %v, want int32 [4 5]", tokens.DType(), tokens.Ints())
		}
		zero := ZerosAfter(FromValues([]int32{7, 8, 9}, 3))
		if zero.DType() != DTypeInt32 || !slices.Equal(zero.Ints(), []int32{0, 0, 0}) {
			t.Errorf("ZerosAfter = %v %v, want three int32 zeros", zero.DType(), zero.Ints())
		}
	})
}
