package nn

import "github.com/ollama/ollama/mlx"

// KVQuantization describes how an attention cache stores keys and values.
// The zero value stores them unquantized.
type KVQuantization struct {
	// Mode is an MLX quantization mode: "affine", "mxfp8", "mxfp4" or "nvfp4".
	Mode      string
	GroupSize int
	Bits      int
}

// Enabled reports whether entries are stored quantized.
func (q KVQuantization) Enabled() bool { return q.Mode != "" }

// ForDim returns the quantization for vectors of length dim. Affine mode falls
// back to 32-element groups when the configured group does not divide dim. It
// returns false when dim cannot be split into whole groups.
func (q KVQuantization) ForDim(dim int) (KVQuantization, bool) {
	if !q.Enabled() || dim <= 0 {
		return KVQuantization{}, false
	}
	if dim%q.GroupSize == 0 {
		return q, true
	}
	if q.Mode == "affine" && dim%32 == 0 {
		q.GroupSize = 32
		return q, true
	}
	return KVQuantization{}, false
}

// QuantizedKV holds one side (keys or values) of a quantized cache: packed
// values, per-group scales and, in affine mode, biases. The arrays share the
// leading [B, H, T] axes, so slicing axis 2 selects the same positions in each.
// A side stored unquantized holds only Data.
type QuantizedKV struct {
	Data, Scales, Biases *mlx.Array
}

// Quantize quantizes x along its last axis. A disabled quantization keeps x.
func (q KVQuantization) Quantize(x *mlx.Array) QuantizedKV {
	if !q.Enabled() {
		return QuantizedKV{Data: x}
	}
	data, scales, biases := mlx.Quantize(x, q.GroupSize, q.Bits, q.Mode)
	return QuantizedKV{Data: data, Scales: scales, Biases: biases}
}

// Dequantize restores kv to dtype. A disabled quantization returns Data as
// stored.
func (q KVQuantization) Dequantize(kv QuantizedKV, dtype mlx.DType) *mlx.Array {
	if !q.Enabled() {
		return kv.Data
	}
	out := mlx.Dequantize(kv.Data, kv.Scales, kv.Biases, q.GroupSize, q.Bits, q.Mode, nil)
	if out.DType() != dtype {
		out = out.AsType(dtype)
	}
	return out
}

// Arrays returns the non-nil arrays in kv.
func (kv QuantizedKV) Arrays() []*mlx.Array {
	var arrays []*mlx.Array
	for _, a := range []*mlx.Array{kv.Data, kv.Scales, kv.Biases} {
		if a != nil {
			arrays = append(arrays, a)
		}
	}
	return arrays
}

// NewQuantizedKVHistory constructs a KVHistory over quantized keys and values.
// k and v may use different quantizations when their head dimensions differ,
// and a zero-width placeholder side (MLA values) may stay unquantized. dtype is
// the precision attention computes in, normally the model's activation dtype
// before quantization.
func NewQuantizedKVHistory(k, v QuantizedKV, kq, vq KVQuantization, dtype mlx.DType, applier MaskApplier) *KVHistory {
	return &KVHistory{
		quant:   &quantizedKV{k: k, v: v, kq: kq, vq: vq, dtype: dtype},
		applier: applier,
	}
}

// quantizedKV is a KVHistory's quantized storage. K and V dequantize lazily,
// at most once per history.
type quantizedKV struct {
	k, v   QuantizedKV
	kq, vq KVQuantization
	dtype  mlx.DType
}

func (h *KVHistory) dequantize() {
	if h.quant != nil && h.k == nil {
		h.k = dequantizeRowAligned(h.quant.kq, h.quant.k, h.quant.dtype)
		h.v = dequantizeRowAligned(h.quant.vq, h.quant.v, h.quant.dtype)
	}
}

// historyRowAlign is the row multiple a dequantized history is allocated in.
// Fast SDPA over dense 256-dim keys and values is about 15% slower when their
// length is not a multiple of 32 than over the same rows viewed in a longer
// buffer, which is how a 16-bit cache hands them over.
const historyRowAlign = 64

// dequantizeRowAligned dequantizes kv into a buffer padded to whole
// historyRowAlign-row blocks and returns a view of its live rows.
func dequantizeRowAligned(q KVQuantization, kv QuantizedKV, dtype mlx.DType) *mlx.Array {
	T := kv.Data.Dim(2)
	pad := (historyRowAlign - T%historyRowAlign) % historyRowAlign
	if !q.Enabled() || pad == 0 {
		return q.Dequantize(kv, dtype)
	}
	grow := func(a *mlx.Array) *mlx.Array {
		if a == nil {
			return nil
		}
		return mlx.PadConstant(a, []int{2}, []int{0}, []int{pad})
	}
	padded := QuantizedKV{Data: grow(kv.Data), Scales: grow(kv.Scales), Biases: grow(kv.Biases)}
	return q.Dequantize(padded, dtype).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, T), mlx.Slice())
}
