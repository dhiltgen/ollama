package gemma4

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// tensorTestConfig has sliding and global (K=V) attention with different head
// sizes, and two KV heads, so two shares each keep one.
func tensorTestConfig() *TextConfig {
	return &TextConfig{
		HiddenSize: 32, NumAttentionHeads: 4, NumKeyValueHeads: 2, NumGlobalKeyValueHeads: 2,
		HeadDim: 8, GlobalHeadDim: 16, AttentionKEqV: true, RMSNormEps: 1e-6,
		SlidingScale: .35, FullScale: .25, SlidingRopeDims: 8, FullRopeDims: 16,
		SlidingRopeBase: 10000, FullRopeBase: 10000, SlidingWindow: 8,
		NumExperts: 4, TopKExperts: 2, ExpertIntermediateSize: 64,
	}
}

// tensorWidths are the intermediate widths of a test layer's experts and dense
// MLP, and whether the quantized experts carry global scales.
type tensorWidths struct {
	experts, mlp int
	global       bool
}

// tensorTestLayers returns a sliding layer with a dense MLP and a global K=V
// layer with dense and expert paths.
func tensorTestLayers(cfg *TextConfig, quantized bool, widths tensorWidths) (*DecoderLayer, *DecoderLayer) {
	w := mlxtest.Weight
	ones := func(n int) *mlx.Array { return mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, n), 1) }
	hidden, heads, kv := int(cfg.HiddenSize), int(cfg.NumAttentionHeads), int(cfg.NumKeyValueHeads)
	mlp := func(seed int) *MLP {
		return &MLP{
			GateProj: nn.NewLinear(w(widths.mlp, hidden, seed), nil),
			UpProj:   nn.NewLinear(w(widths.mlp, hidden, seed+1), nil),
			DownProj: nn.NewLinear(w(hidden, widths.mlp, seed+2), nil),
		}
	}
	sliding := &DecoderLayer{IsSliding: true, MLP: mlp(10), Attention: &Attention{
		QProj:       nn.NewLinear(w(heads*8, hidden, 1), nil),
		KProj:       nn.NewLinear(w(kv*8, hidden, 2), nil),
		VProj:       nn.NewLinear(w(kv*8, hidden, 3), nil),
		OProj:       nn.NewLinear(w(hidden, heads*8, 4), nil),
		QNormScaled: ones(8), KNormScaled: ones(8),
	}}

	const experts = 4
	inter := widths.experts
	stack := func(rows, cols, seed int) *mlx.Array {
		parts := make([]*mlx.Array, experts)
		for e := range parts {
			parts[e] = w(rows, cols, seed+e)
		}
		return mlx.Stack(parts, 0)
	}
	moe := &MoEBlock{PerExpertScale: ones(experts), UseFusedGateUp: true}
	gateUp, down := stack(2*inter, hidden, 20), stack(hidden, inter, 30)
	if quantized {
		moe.UseQuantized, moe.QuantMode = true, "nvfp4"
		moe.GateUpWeightQ, moe.GateUpScales, _ = mlx.Quantize(gateUp, 16, 4, "nvfp4")
		moe.GateUpBits, moe.GateUpGroupSize = 4, 16
		moe.DownWeightQ, moe.DownScales, _ = mlx.Quantize(down, 16, 4, "nvfp4")
		moe.DownBits, moe.DownGroupSize = 4, 16
		if widths.global {
			// Identity scales change no value but take the global-scale kernels,
			// as ModelOpt checkpoints' experts do.
			identity := model.PrepareGatherQMMGlobalScale(model.GatherQMMIdentityScale(), experts)
			moe.GateUpGlobalScales, moe.DownGlobalScales = identity, identity
		}
	} else {
		moe.GateUpWeight, moe.DownWeight = model.TransposeExpertWeightForGatherMM(gateUp), model.TransposeExpertWeightForGatherMM(down)
	}
	global := &DecoderLayer{MLP: mlp(40), MoE: moe, Attention: &Attention{
		QProj:       nn.NewLinear(w(heads*16, hidden, 5), nil),
		KProj:       nn.NewLinear(w(kv*16, hidden, 6), nil),
		OProj:       nn.NewLinear(w(hidden, heads*16, 7), nil),
		QNormScaled: ones(16), KNormScaled: ones(16),
	}}
	return sliding, global
}

// Each block's tensor split shards, run on the same input, sum to the whole
// block's output: attention of both kinds, the dense MLP and the experts. At 4
// ranks pairs of ranks share each KV head. Gemma 4 26B's widths (704 expert and
// 2112 MLP channels, global-scaled experts) cut into uneven kernel blocks.
func TestTensorShardsSumToTheWholeBlock(t *testing.T) {
	for _, widths := range []tensorWidths{{experts: 128, mlp: 128}, {experts: 704, mlp: 2112, global: true}} {
		for _, quantized := range []bool{false, true} {
			for _, size := range []int{2, 4} {
				name := fmt.Sprintf("widths=%d,%d/quantized=%v/%d ranks", widths.experts, widths.mlp, quantized, size)
				mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
					if quantized && !mlx.GPUIsAvailable() {
						t.Skip("FP quantized matmul requires a GPU backend")
					}
					testTensorShardsSum(t, quantized, size, widths)
				})
			}
		}
	}
}

func testTensorShardsSum(t *mlxtest.T, quantized bool, size int, widths tensorWidths) {
	const length = 5
	cfg := tensorTestConfig()
	local := localConfig(cfg, &nn.Shard{Size: size})
	hidden := int(cfg.HiddenSize)
	x := mlx.MulScalar(mlxtest.Weight(length, hidden, 50), 3).Reshape(1, length, hidden)
	b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, length), SeqOffsets: []int32{0}, SeqQueryLens: []int32{length}}
	positions := mlx.FromValues(b.SeqOffsets, 1)
	router := &Router{Proj: nn.NewLinear(mlxtest.Weight(int(cfg.NumExperts), hidden, 60), nil), Scale: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, hidden), 1)}
	scores, inds := router.Forward(x, cfg)

	run := func(c *TextConfig, sliding, global *DecoderLayer) []*mlx.Array {
		slidingOut, _ := sliding.Attention.Forward(x, b, nil, positions, 1, length, true, c, nil, nn.CausalMask())
		globalOut, _ := global.Attention.Forward(x, b, nil, positions, 1, length, false, c, nil, nn.CausalMask())
		return []*mlx.Array{slidingOut, globalOut, sliding.MLP.Forward(x), global.MoE.Forward(x, scores, inds, c)}
	}
	sliding, global := tensorTestLayers(cfg, quantized, widths)
	want := run(cfg, sliding, global)
	mlxtest.CheckShardSums(t, []string{"sliding attention", "global k=v attention", "mlp", "experts"}, want, size, func(rank int) []*mlx.Array {
		sliding, global := tensorTestLayers(cfg, quantized, widths)
		for _, l := range []*DecoderLayer{sliding, global} {
			if err := l.shard(cfg, &nn.Shard{Rank: rank, Size: size}); err != nil {
				t.Fatal(err)
			}
		}
		return run(local, sliding, global)
	})
}

// An assistant layer's shards, each attending only the target KV heads its
// rank holds, sum to the whole layer's attention and MLP, including when
// ranks outnumber KV heads and share them.
func TestAssistantShardsReadTheirRanksKVHeads(t *testing.T) {
	for _, size := range []int{2, 4} {
		mlxtest.RunSubtest(t, fmt.Sprintf("%d ranks", size), func(t *mlxtest.T) {
			const history = 6
			cfg := tensorTestConfig()
			hidden, heads, kv := int(cfg.HiddenSize), int(cfg.NumAttentionHeads), int(cfg.NumKeyValueHeads)
			ones := func(n int) *mlx.Array { return mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, n), 1) }
			layer := func(sliding bool) *AssistantLayer {
				dim := int(cfg.HeadDim)
				if !sliding {
					dim = int(cfg.GlobalHeadDim)
				}
				return &AssistantLayer{IsSliding: sliding, Attention: &AssistantAttention{
					QProj:       nn.NewLinear(mlxtest.Weight(heads*dim, hidden, 70), nil),
					OProj:       nn.NewLinear(mlxtest.Weight(hidden, heads*dim, 71), nil),
					QNormScaled: ones(dim),
				}, MLP: &MLP{
					GateProj: nn.NewLinear(mlxtest.Weight(64, hidden, 72), nil),
					UpProj:   nn.NewLinear(mlxtest.Weight(64, hidden, 73), nil),
					DownProj: nn.NewLinear(mlxtest.Weight(hidden, 64, 74), nil),
				}}
			}
			kvHistory := func(dim, seed int) (k, v *mlx.Array) {
				return mlxtest.Weight(kv*history, dim, seed).Reshape(1, kv, history, dim), mlxtest.Weight(kv*history, dim, seed+1).Reshape(1, kv, history, dim)
			}
			slidingK, slidingV := kvHistory(int(cfg.HeadDim), 80)
			fullK, fullV := kvHistory(int(cfg.GlobalHeadDim), 82)
			x := mlx.MulScalar(mlxtest.Weight(1, hidden, 84), 3).Reshape(1, 1, hidden)
			b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 1), SeqOffsets: []int32{history - 1}, SeqQueryLens: []int32{1}}
			positions := mlx.FromValues(b.SeqOffsets, 1)

			// run returns both layers' attention and the sliding layer's MLP over
			// the KV heads s keeps.
			run := func(c *TextConfig, s *nn.Shard, sliding, global *AssistantLayer) []*mlx.Array {
				keep := func(a *mlx.Array) *mlx.Array { return s.Take(a, 1, 1, nn.Heads(kv, 1)) }
				slidingKV := nn.NewKVHistory(keep(slidingK), keep(slidingV), nil)
				fullKV := nn.NewKVHistory(keep(fullK), keep(fullV), nil)
				return []*mlx.Array{
					sliding.Attention.Forward(x, b, positions, 1, 1, true, c, slidingKV, fullKV),
					global.Attention.Forward(x, b, positions, 1, 1, false, c, slidingKV, fullKV),
					sliding.MLP.Forward(x),
				}
			}
			want := run(cfg, &nn.Shard{Size: 1}, layer(true), layer(false))
			local := localConfig(cfg, &nn.Shard{Size: size})
			mlxtest.CheckShardSums(t, []string{"sliding attention", "global attention", "mlp"}, want, size, func(rank int) []*mlx.Array {
				sliding, global := layer(true), layer(false)
				for _, l := range []*AssistantLayer{sliding, global} {
					if err := l.shard(cfg, &nn.Shard{Rank: rank, Size: size}); err != nil {
						t.Fatal(err)
					}
				}
				return run(local, &nn.Shard{Rank: rank, Size: size}, sliding, global)
			})
		})
	}
}

// A split rank that holds no head, as when a separate draft cannot cut and
// drafts whole on the leader, has no raw logits for the draft's fit probe.
func TestRawLogitsWithoutAHeadIsNil(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if logits := (&Model{}).RawLogits(mlxtest.Weight(1, 32, 0)); logits != nil {
			t.Errorf("raw logits %v from a rank without a head", logits.Dims())
		}
	})
}

// A middle rank of a layer split holds no embedding table; a separate draft's
// fit probe reads nil there.
func TestTokenEmbeddingsWithoutATableIsNil(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if emb := (&Model{}).TokenEmbeddings(mlx.FromValues([]int32{0}, 1, 1)); emb != nil {
			t.Errorf("token embeddings %v from a rank without a table", emb.Dims())
		}
	})
}
