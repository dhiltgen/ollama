package mlxtest

import (
	"math"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
)

func TestShardDifference(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	whole := []float32{1, 2, 3, 4}
	tests := []struct {
		name      string
		got, want []float32
		gotDims   []int
		problem   string
	}{
		{name: "identical", got: whole, want: whole},
		{name: "within tolerance", got: []float32{1, 2, 3, 4.07}, want: whole},
		{name: "over tolerance", got: []float32{1, 2, 3, 4.09}, want: whole, problem: "differ"},
		{name: "reshaped", got: whole, gotDims: []int{2, 2}, want: whole, problem: "shape"},
		{name: "longer", got: []float32{1, 2, 3, 4, 5, 6}, want: whole, problem: "shape"},
		{name: "NaN in the shards", got: []float32{1, nan, 3, 4}, want: whole, problem: "differ"},
		{name: "Inf in the shards", got: []float32{1, inf, 3, 4}, want: whole, problem: "differ"},
		{name: "NaN in the whole", got: whole, want: []float32{1, nan, 3, 4}, problem: "not finite"},
		{name: "Inf in the whole", got: whole, want: []float32{1, inf, 3, 4}, problem: "not finite"},
		{name: "NaN in both", got: []float32{1, nan, 3, 4}, want: []float32{1, nan, 3, 4}, problem: "not finite"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			Run(t, func(t *T) {
				gotDims := tt.gotDims
				if gotDims == nil {
					gotDims = []int{len(tt.got)}
				}
				problem := shardDifference(mlx.FromValues(tt.got, gotDims...), mlx.FromValues(tt.want, len(tt.want)))
				if tt.problem == "" && problem != "" {
					t.Errorf("problem %q, want none", problem)
				}
				if tt.problem != "" && !strings.Contains(problem, tt.problem) {
					t.Errorf("problem %q, want one about %q", problem, tt.problem)
				}
			})
		})
	}
	t.Run("empty", func(t *testing.T) {
		Run(t, func(t *T) {
			empty := mlx.Zeros(mlx.DTypeFloat32, 0)
			if problem := shardDifference(empty, empty); !strings.Contains(problem, "empty") {
				t.Errorf("problem %q, want one about an empty whole", problem)
			}
		})
	})
}
