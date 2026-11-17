package model

import (
	"cmp"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/placement"
)

// An unsplit model holds a nil split, and its hooks must leave the forward
// exactly as it was.
func TestNilLayerSplitChangesNothing(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		var split *Split
		h := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 2, 2)
		for i := range 3 {
			if !split.Owns(i) {
				t.Errorf("Owns(%d) = false", i)
			}
			if got := split.Handoff(i, h); got != h {
				t.Errorf("Handoff(%d) replaced the hidden state", i)
			}
		}
		if !split.Leads() {
			t.Error("Leads() = false")
		}
		caches := []cache.Cache{cache.NewKVCache(), cache.NewKVCache()}
		if got := split.Caches(caches); len(got) != 2 || got[0] == nil || got[1] == nil {
			t.Error("Caches dropped a cache")
		}

		if hidden, aux := split.Taps(h, nil, nil); hidden != h || aux != h {
			t.Error("Taps without tapped layers did not return the output twice")
		}
		tap := mlx.FromValues([]float32{5, 6, 7, 8}, 1, 2, 2)
		hidden, aux := split.Taps(h, []int{0, 1}, []*mlx.Array{h, tap})
		mlx.Eval(aux)
		if hidden != h || aux.Dim(2) != 4 {
			t.Errorf("Taps = %v %v, want the output and the taps concatenated", hidden, aux.Dims())
		}
	})
}

// Every rank's top k of its share, joined in rank order as Gather joins them,
// merge to the top k of the whole axis, including shares narrower than k.
func TestTopKSharesMergeToTheWholeAxis(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const rows, k = 3, 5
		for _, vocab := range []int{24, 8} {
			values := make([]float32, rows*vocab)
			for i := range values {
				values[i] = float32((i*37)%101) - 50
			}
			whole := mlx.FromValues(values, 1, rows, vocab)
			// The values in a row are distinct, so its top k is one set of ids.
			want := make([][]int32, rows)
			for row := range want {
				ids := make([]int32, vocab)
				for i := range ids {
					ids[i] = int32(i)
				}
				slices.SortFunc(ids, func(a, b int32) int {
					return cmp.Compare(values[row*vocab+int(b)], values[row*vocab+int(a)])
				})
				want[row] = slices.Sorted(slices.Values(ids[:k]))
			}
			for _, ranks := range []int{1, 2, 4} {
				width := vocab / ranks
				packed := make([]*mlx.Array, ranks)
				for r := range packed {
					share := mlx.SliceStartStop(whole, []int32{0, 0, int32(r * width)}, []int32{1, rows, int32((r + 1) * width)})
					ids, vals := topK(share, min(k, width))
					packed[r] = packTopK(ids.Add(mlx.FromValues([]int32{int32(r * width)}, 1)), vals)
				}
				ids, vals := mergeTopK(mlx.Concatenate(packed, -1), ranks, k)
				mlx.Eval(ids, vals)
				got := ids.Ints()
				for row := range rows {
					if g := slices.Sorted(slices.Values(got[row*k : (row+1)*k])); !slices.Equal(g, want[row]) {
						t.Errorf("vocab %d, %d ranks, row %d: ids %v, want %v", vocab, ranks, row, g, want[row])
					}
					for j, id := range got[row*k : (row+1)*k] {
						if v := vals.Floats()[row*k+j]; v != values[row*vocab+int(id)] {
							t.Errorf("vocab %d, %d ranks, row %d: id %d carries %g, want %g", vocab, ranks, row, id, v, values[row*vocab+int(id)])
						}
					}
				}
			}
		}
	})
}

// A tensor split rank evaluates a layer's share as it cuts it and drops the
// layer's whole tensors, keeping those the layer holds uncut.
func TestMaterializeKeepsOnlyTheLayersShare(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		split := &Split{plan: placement.Plan{Tensor: true}}
		norm := mlx.FromValues([]float32{1, 2}, 2)
		proj := mlx.FromValues([]float32{1, 2, 3, 4}, 2, 2)
		next := mlx.FromValues([]float32{9}, 1)
		tensors := map[string]*mlx.Array{"layers.1.norm": norm, "layers.1.proj": proj, "layers.10.proj": next}
		layer := &struct{ Norm, Proj *mlx.Array }{}

		split.materialize(tensors, "layers.1.", func() []*mlx.Array {
			layer.Norm = tensors["layers.1.norm"]
			whole := mlx.Reshape(tensors["layers.1.proj"], 2, 2)
			layer.Proj = mlx.SliceStartStop(whole, []int32{0, 0}, []int32{1, 2})
			return mlx.Collect(layer)
		})

		if len(tensors) != 1 || tensors["layers.10.proj"] != next {
			t.Errorf("%d tensors left, want only layers.10.proj", len(tensors))
		}
		if got := layer.Norm.Floats(); !slices.Equal(got, []float32{1, 2}) {
			t.Errorf("norm = %v, want [1 2]", got)
		}
		if got := layer.Proj.Floats(); !slices.Equal(got, []float32{1, 2}) {
			t.Errorf("projection share = %v, want [1 2]", got)
		}
	})
}
