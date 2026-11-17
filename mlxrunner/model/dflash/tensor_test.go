package dflash

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// A draft layer's tensor split shards, run on the same input, sum to the whole
// layer's attention over context and block rows and to its MLP, including when
// ranks outnumber KV heads and share them.
func TestTensorShardsSumToTheWholeLayer(t *testing.T) {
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
	const hidden, heads, kv, dim, inter, context, length = 32, 4, 2, 16, 64, 3, 4
	cfg := &Config{HiddenSize: hidden, NumAttentionHeads: heads, NumKeyValueHeads: kv, HeadDim: dim, RMSNormEps: 1e-6, RopeTheta: 10000, Scale: float32(1 / math.Sqrt(dim))}
	norm := func() *nn.RMSNorm {
		return nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, dim), 1), cfg.RMSNormEps)
	}
	layer := func() *Layer {
		linear := func(rows, cols, seed int) nn.LinearLayer {
			if quantized {
				return nn.NewQuantizedLinear(mlxtest.Weight(rows, cols, seed), nil, 16, 4, "nvfp4")
			}
			return nn.NewLinear(mlxtest.Weight(rows, cols, seed), nil)
		}
		stack := func(a, b nn.LinearLayer) nn.LinearLayer {
			l, err := stackLinears(a, b)
			if err != nil {
				t.Fatal(err)
			}
			return l
		}
		return &Layer{
			Attention: &Attention{
				QProj:  linear(heads*dim, hidden, 1),
				KVProj: stack(linear(kv*dim, hidden, 2), linear(kv*dim, hidden, 3)),
				GProj:  linear(heads, hidden, 4),
				OProj:  linear(hidden, heads*dim, 5),
				QNorm:  norm(),
				KNorm:  norm(),
			},
			MLP: &MLP{GateUpProj: stack(linear(inter, hidden, 6), linear(inter, hidden, 7)), DownProj: linear(hidden, inter, 8)},
		}
	}
	x := mlx.MulScalar(mlxtest.Weight(length, hidden, 50), 3).Reshape(1, length, hidden)
	features := mlx.MulScalar(mlxtest.Weight(context, hidden, 60), 3).Reshape(1, context, hidden)
	var caches []cache.Cache
	defer func() {
		for _, c := range caches {
			c.Free()
		}
	}()
	// run returns the attention of the block rows after the context rows,
	// written to a fresh cache as a draft forward writes them, and the MLP.
	run := func(c *Config, l *Layer) []*mlx.Array {
		kvCache := cache.NewKVCache()
		caches = append(caches, kvCache)
		ctxK, ctxV := l.Attention.contextKV(features, mlx.FromValues([]int32{0}, 1), c)
		bb := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, length), SeqOffsets: []int32{context}, SeqQueryLens: []int32{length}}
		attention := l.Attention.Forward(x, ctxK, ctxV, kvCache, bb, mlx.FromValues([]int32{context}, 1), nn.AttentionMask{}, 1, length, c)
		return []*mlx.Array{attention, l.MLP.Forward(x)}
	}

	want := run(cfg, layer())
	local := localConfig(cfg, &nn.Shard{Size: size})
	mlxtest.CheckShardSums(t, []string{"attention", "mlp"}, want, size, func(rank int) []*mlx.Array {
		l := layer()
		if err := l.shard(cfg, &nn.Shard{Rank: rank, Size: size}); err != nil {
			t.Fatal(err)
		}
		return run(local, l)
	})
}

// A draft's heads must divide by the ranks, or a group of ranks share a KV
// head; otherwise the target runs without it.
func TestCanShardChecksHeads(t *testing.T) {
	config := []byte(`{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":8,"block_size":8,"dflash_config":{"mask_token_id":1,"target_layer_ids":[1]}}`)
	for ranks, ok := range map[int]bool{2: true, 3: false, 4: true, 8: true, 16: false} {
		cfg, err := parseConfig(config)
		if err != nil {
			t.Fatal(err)
		}
		if err := canShard(cfg, &nn.Shard{Size: ranks}); (err == nil) != ok {
			t.Errorf("%d ranks: err %v, want ok %v", ranks, err, ok)
		}
	}
}

// Ranks gather candidates by token id, which the gather's axis bounds.
func TestCanShardChecksVocabulary(t *testing.T) {
	cfg := &Config{NumAttentionHeads: 8, NumKeyValueHeads: 2, HeadDim: 8}
	for vocab, ok := range map[int32]bool{model.TopKAxis - 1: true, model.TopKAxis: false} {
		cfg.VocabSize = vocab
		if err := canShard(cfg, &nn.Shard{Size: 2}); (err == nil) != ok {
			t.Errorf("%d tokens: err %v, want ok %v", vocab, err, ok)
		}
	}
}
