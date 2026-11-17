package nn

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// A tensor split's shards rebuild the whole projection: column shards
// concatenate to its outputs, and row shards sum to them with the bias added
// once.
func TestTensorShardsRebuildTheProjection(t *testing.T) {
	for _, mode := range []string{"dense", "affine", "nvfp4"} {
		mlxtest.RunSubtest(t, mode, func(t *mlxtest.T) {
			if mode == "nvfp4" && !mlx.GPUIsAvailable() {
				t.Skip("FP quantized matmul requires a GPU backend")
			}
			const out, in, size = 8, 128, 2
			weightVals := make([]float32, out*in)
			for i := range weightVals {
				weightVals[i] = float32((i*7)%13-6) / 9
			}
			inputVals := make([]float32, 3*in)
			for i := range inputVals {
				inputVals[i] = float32((i*5)%11-5) / 6
			}
			biasVals := make([]float32, out)
			for i := range biasVals {
				biasVals[i] = float32(i) / 4
			}
			weight := mlx.FromValues(weightVals, out, in).AsType(mlx.DTypeBFloat16)
			bias := mlx.FromValues(biasVals, out).AsType(mlx.DTypeBFloat16)
			input := mlx.FromValues(inputVals, 3, in).AsType(mlx.DTypeBFloat16)
			mlx.Eval(weight, bias, input)

			var layer LinearLayer = NewLinear(weight, bias)
			switch mode {
			case "affine":
				layer = NewQuantizedLinear(weight, bias, 64, 4, "affine")
			case "nvfp4":
				layer = NewQuantizedLinear(weight, bias, 16, 4, "nvfp4")
			}
			want := layer.Forward(input).AsType(mlx.DTypeFloat32)

			var outputs, partials []*mlx.Array
			for rank := range size {
				s := &Shard{Rank: rank, Size: size}
				rows := s.Column(layer, Channels(out))
				cols := s.Row(layer, Channels(in).Aligned(InputAlign(layer)))
				if err := s.Err(); err != nil {
					t.Fatal(err)
				}
				outputs = append(outputs, rows.Forward(input))
				start, stop := rank*in/size, (rank+1)*in/size
				slice := mlx.Contiguous(input.Slice(mlx.Slice(), mlx.Slice(start, stop)), false)
				partials = append(partials, cols.Forward(slice).AsType(mlx.DTypeFloat32))
			}
			gathered := mlx.Concatenate(outputs, -1).AsType(mlx.DTypeFloat32)
			summed := mlx.Add(partials[0], partials[1])
			mlx.Eval(want, gathered, summed)
			for i, w := range want.Floats() {
				if g := gathered.Floats()[i]; g != w {
					t.Fatalf("output shards [%d] = %v, want %v", i, g, w)
				}
				// Summing partial products reorders the reduction.
				if s := summed.Floats()[i]; !approxEqual(s, w, 0.05) {
					t.Fatalf("input shards [%d] = %v, want %v", i, s, w)
				}
			}
		})
	}
}

func TestSliceInputsRejectsSplitGroups(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		weight := mlx.Zeros(mlx.DTypeBFloat16, 4, 128)
		ql := NewQuantizedLinear(weight, nil, 64, 4, "affine")
		if _, err := sliceInputs(ql, 0, 32, true); err == nil {
			t.Fatal("a slice inside a quantization group was accepted")
		}
	})
}
