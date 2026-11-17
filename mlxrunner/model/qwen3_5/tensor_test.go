package qwen3_5

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// tensorTestConfig's heads cut two ways, and four with pairs of ranks sharing
// each KV head and linear key head.
func tensorTestConfig() *Config {
	return &Config{
		HiddenSize: 32, NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 16, RMSNormEps: 1e-6,
		RopeDim: 16, RopeTheta: 10000, Scale: .25,
		LinearNumKeyHeads: 2, LinearNumValueHeads: 4, LinearKeyHeadDim: 16, LinearValueHeadDim: 16, LinearConvKernelDim: 4,
		NumExperts: 4, NumExpertsPerTok: 2,
	}
}

func tensorTestBlocks(cfg *Config, quantized bool) (*FullAttention, *GatedDeltaNet, *DenseMLP, *SparseMoE) {
	w := mlxtest.Weight
	norm := func(n int) *nn.RMSNorm { return nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, n), 1), 1e-6) }
	hidden := int(cfg.HiddenSize)
	keys, values := int(cfg.LinearNumKeyHeads*cfg.LinearKeyHeadDim), int(cfg.LinearNumValueHeads*cfg.LinearValueHeadDim)
	attn := &FullAttention{
		QProj: nn.NewLinear(w(int(cfg.NumAttentionHeads*cfg.HeadDim*2), hidden, 1), nil),
		KProj: nn.NewLinear(w(int(cfg.NumKeyValueHeads*cfg.HeadDim), hidden, 2), nil),
		VProj: nn.NewLinear(w(int(cfg.NumKeyValueHeads*cfg.HeadDim), hidden, 3), nil),
		OProj: nn.NewLinear(w(hidden, int(cfg.NumAttentionHeads*cfg.HeadDim), 4), nil),
		QNorm: norm(int(cfg.HeadDim)), KNorm: norm(int(cfg.HeadDim)),
	}
	heads := int(cfg.LinearNumValueHeads)
	aLog := mlx.MulScalar(mlx.FromValues([]float32{1, 2, 3, 4}, heads), .1)
	gdn := &GatedDeltaNet{
		InProjQKVZ: nn.NewLinear(w(2*keys+2*values, hidden, 5), nil),
		InProjBA:   nn.NewLinear(w(2*heads, hidden, 6), nil),
		OutProj:    nn.NewLinear(w(hidden, values, 7), nil),
		Conv1D:     nn.NewConv1d(w(2*keys+values, int(cfg.LinearConvKernelDim), 8).ExpandDims(2), nil, 1, 0, 1, int32(2*keys+values)),
		NormWeight: norm(int(cfg.LinearValueHeadDim)).Weight,
		DtBias:     mlx.MulScalar(mlx.FromValues([]float32{1, -1, 2, -2}, heads), .1),
		ALog:       aLog,
		AExp:       mlx.Exp(aLog),
	}
	mlp := &DenseMLP{
		GateProj: nn.NewLinear(w(64, hidden, 9), nil),
		UpProj:   nn.NewLinear(w(64, hidden, 10), nil),
		DownProj: nn.NewLinear(w(hidden, 64, 11), nil),
	}
	// 128 channels give each of 4 ranks two of the nvfp4 down projection's
	// 16-wide groups: MLX's CUDA kernels take no share cut down to one group.
	const experts, inter = 4, 128
	stack := func(rows, cols, seed int) *mlx.Array {
		parts := make([]*mlx.Array, experts)
		for e := range parts {
			parts[e] = w(rows, cols, seed+e)
		}
		return mlx.Stack(parts, 0)
	}
	switchMLP := &SwitchMLP{}
	gateUp, down := stack(2*inter, hidden, 20), stack(hidden, inter, 30)
	if quantized {
		q, s, _ := mlx.Quantize(gateUp, 16, 4, "nvfp4")
		switchMLP.GateUpWeightQ, switchMLP.GateUpScales = q, s
		switchMLP.GateUpBits, switchMLP.GateUpGroupSize, switchMLP.GateUpMode = 4, 16, "nvfp4"
		q, s, _ = mlx.Quantize(down, 16, 4, "nvfp4")
		switchMLP.DownWeightQ, switchMLP.DownScales = q, s
		switchMLP.DownBits, switchMLP.DownGroupSize, switchMLP.DownMode = 4, 16, "nvfp4"
	} else {
		switchMLP.GateUpWeight = model.TransposeExpertWeightForGatherMM(gateUp)
		switchMLP.DownWeight = model.TransposeExpertWeightForGatherMM(down)
	}
	moe := &SparseMoE{
		Gate:      nn.NewLinear(w(experts, hidden, 40), nil),
		SwitchMLP: switchMLP,
		SharedExpert: &DenseMLP{
			GateProj: nn.NewLinear(w(32, hidden, 41), nil),
			UpProj:   nn.NewLinear(w(32, hidden, 42), nil),
			DownProj: nn.NewLinear(w(hidden, 32, 43), nil),
		},
		SharedExpertGate: nn.NewLinear(w(1, hidden, 44), nil),
	}
	return attn, gdn, mlp, moe
}

// Each block's tensor split shards, run on the same input, sum to the whole
// block's output.
func TestTensorShardsSumToTheWholeBlock(t *testing.T) {
	for _, quantized := range []bool{false, true} {
		for _, size := range []int{2, 4} {
			mlxtest.RunSubtest(t, fmt.Sprintf("quantized=%v/%d ranks", quantized, size), func(t *mlxtest.T) {
				if quantized && !mlx.GPUIsAvailable() {
					t.Skip("FP quantized matmul requires a GPU backend")
				}
				testTensorShardsSum(t, quantized, size)
			})
		}
	}
}

func testTensorShardsSum(t *mlxtest.T, quantized bool, size int) {
	const length = 5
	cfg := tensorTestConfig()
	local := localConfig(cfg, &nn.Shard{Size: size})
	x := mlx.MulScalar(mlxtest.Weight(length, int(cfg.HiddenSize), 50), 3).Reshape(1, length, int(cfg.HiddenSize))
	b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, length), SeqOffsets: []int32{0}, SeqQueryLens: []int32{length}}
	positions := mlx.FromValues(b.SeqOffsets, 1)

	run := func(c *Config, attn *FullAttention, gdn *GatedDeltaNet, mlp *DenseMLP, moe *SparseMoE) []*mlx.Array {
		return []*mlx.Array{
			attn.Forward(x, b, nil, positions, 1, length, c, nil, nil),
			gdn.Forward(x, b, nil, 1, length, c),
			mlp.Forward(x, c),
			moe.Forward(x, c),
		}
	}
	attn, gdn, mlp, moe := tensorTestBlocks(cfg, quantized)
	want := run(cfg, attn, gdn, mlp, moe)
	mlxtest.CheckShardSums(t, []string{"attention", "gated delta net", "mlp", "moe"}, want, size, func(rank int) []*mlx.Array {
		attn, gdn, mlp, moe := tensorTestBlocks(cfg, quantized)
		s := &nn.Shard{Rank: rank, Size: size}
		attn.shard(cfg, s)
		gdn.shard(cfg, s)
		mlp.shard(s)
		moe.shard(s)
		if err := s.Err(); err != nil {
			t.Fatal(err)
		}
		return run(local, attn, gdn, mlp, moe)
	})
}

func TestTensorShardRejectsUnevenHeads(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := tensorTestConfig()
		attn, _, _, _ := tensorTestBlocks(cfg, false)
		s := &nn.Shard{Size: 3}
		if attn.shard(cfg, s); s.Err() == nil {
			t.Fatal("4 attention heads were cut into 3 shares")
		}
	})
}
