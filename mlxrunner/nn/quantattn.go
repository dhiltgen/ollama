package nn

import "github.com/ollama/ollama/mlx"

// composedAttentionMaxL is the longest query chunk the composed path takes, in
// rows per query head. An MTP verify block is the drafted tokens plus one, so a
// draft depth of eight runs nine rows.
const composedAttentionMaxL = 9

// The row count of each quantized product, M = (Hq/Hkv)*L, is capped at half the
// head dimension. Composing writes an M x T score tensor that the fused kernel
// never builds, and saves the 16-bit copy of every cached key and value; per
// cached token the first grows with M and the second with the head dimension.
// At caches of 4096 entries and up, every shape in quantattn_bench_test.go at or
// under the cap beat dequantize + fast SDPA in every mode, while 64-dim heads at
// M = 48 and 64 lost to it.

// composedAttentionMultiQueryMinK is the shortest cache a multi-row chunk
// composes over. On a short cache the score tensor is a larger share of the
// work than the plane traffic composition saves: at 1024 entries a two-row
// chunk of the floating-point modes lost up to 20% to the fallback, and every
// shape at 4096 entries and up won. Single-row decode keeps composing at any
// length.
const composedAttentionMultiQueryMinK = 4096

// composedQuantized returns the storage for a composed attention call, or nil
// when the history is unquantized or the call's shape is outside the measured
// win. D is the query head dimension.
func (h *KVHistory) composedQuantized(Hq, qLen, D int) *quantizedKV {
	if h.quant == nil || !h.quant.kq.Enabled() || !h.quant.vq.Enabled() || qLen > composedAttentionMaxL {
		return nil
	}
	if Hq/h.quant.k.Data.Dim(1)*qLen > D/2 {
		return nil
	}
	if qLen > 1 && h.quant.k.Data.Dim(2) < composedAttentionMultiQueryMinK {
		return nil
	}
	return h.quant
}

// composedAttention multiplies queries against the quantized keys and values
// without dequantizing them. scores and probabilities stay [B, Hkv, R, L, ...]
// so a GQA query block shares one key/value read across its R heads.
func composedAttention(q *mlx.Array, qkv *quantizedKV, scale float32, mask, queryValid, sinks *mlx.Array) *mlx.Array {
	B, Hq, L, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	Hkv := qkv.k.Data.Dim(1)
	T := qkv.k.Data.Dim(2)
	R := Hq / Hkv

	queries := mlx.Reshape(mlx.MulScalar(q, scale), int32(B), int32(Hkv), int32(R*L), int32(D))
	scores := mlx.QuantizedMatmul(queries, qkv.k.Data, qkv.k.Scales, qkv.k.Biases,
		true, qkv.kq.GroupSize, qkv.kq.Bits, qkv.kq.Mode, nil)
	// The scores stay in the product's dtype: it already rounded them, and the
	// precise softmax accumulates in float32. A float32 copy of an M x T tensor
	// would only add passes over the largest buffer in the call.
	scores = mlx.Reshape(scores, int32(B), int32(Hkv), int32(R), int32(L), int32(T))
	if mask != nil {
		scores = mlx.Add(scores, mlx.ExpandDims(mask, 2))
	}
	if sinks != nil {
		// The sink carries no value vector, so it joins the softmax as one
		// extra logit column that is dropped again afterwards.
		sink := mlx.BroadcastTo(mlx.Reshape(sinks.AsType(scores.DType()), 1, int32(Hkv), int32(R), 1, 1),
			int32(B), int32(Hkv), int32(R), int32(L), 1)
		scores = mlx.Concatenate([]*mlx.Array{scores, sink}, 4)
	}

	probs := mlx.SoftmaxAxis(scores, 4, true)
	if sinks != nil {
		probs = probs.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, T))
	}
	// The value product reads [B, Hkv, R*L, T] rows against [B, Hkv, T, Dv]
	// planes, so fold the head ratio back into the query rows first.
	probs = mlx.Reshape(probs, int32(B), int32(Hkv), int32(R*L), int32(T))

	out := mlx.QuantizedMatmul(probs.AsType(qkv.dtype), qkv.v.Data, qkv.v.Scales, qkv.v.Biases,
		false, qkv.vq.GroupSize, qkv.vq.Bits, qkv.vq.Mode, nil)
	out = mlx.Reshape(out, int32(B), int32(Hq), int32(L), int32(out.Dim(3)))
	if queryValid != nil {
		out = mlx.Where(queryValid, out, mlx.FromValue(float32(0)).AsType(out.DType()))
	}
	return out
}
