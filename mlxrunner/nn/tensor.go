package nn

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
)

// takeOutputs keeps the listed output rows of a projection, for a rank that
// computes only some of its outputs.
func takeOutputs(layer LinearLayer, rows []int32) (LinearLayer, error) {
	index := mlx.NewArrayInt32(rows, []int32{int32(len(rows))})
	take := func(a *mlx.Array) *mlx.Array {
		if a == nil {
			return nil
		}
		return mlx.Contiguous(mlx.Take(a, index, 0), false)
	}
	switch l := layer.(type) {
	case *Linear:
		return &Linear{Weight: take(l.Weight), Bias: take(l.Bias)}, nil
	case *QuantizedLinear:
		shard := *l
		shard.Weight, shard.Scales, shard.QBiases, shard.Bias = take(l.Weight), take(l.Scales), take(l.QBiases), take(l.Bias)
		if l.GlobalScale != nil && l.GlobalScale.Size() > 1 {
			shard.GlobalScale = take(l.GlobalScale)
		}
		return &shard, nil
	}
	return nil, fmt.Errorf("cannot shard the outputs of %T", layer)
}

// sliceInputs keeps input features [start, stop) of a projection, for a rank
// whose partial output is summed with the other ranks'. Only the rank that
// keeps the bias adds it, so the sum adds it once.
func sliceInputs(layer LinearLayer, start, stop int, keepBias bool) (LinearLayer, error) {
	columns := func(a *mlx.Array, from, to int) *mlx.Array {
		return mlx.Contiguous(a.Slice(mlx.Slice(), mlx.Slice(from, to)), false)
	}
	switch l := layer.(type) {
	case *Linear:
		shard := &Linear{Weight: columns(l.Weight, start, stop)}
		if keepBias {
			shard.Bias = l.Bias
		}
		return shard, nil
	case *QuantizedLinear:
		perWord := 32 / l.Bits
		if start%l.GroupSize != 0 || stop%l.GroupSize != 0 || start%perWord != 0 || stop%perWord != 0 {
			return nil, fmt.Errorf("input range [%d, %d) splits a %d-wide quantization group", start, stop, l.GroupSize)
		}
		shard := *l
		shard.Weight = columns(l.Weight, start/perWord, stop/perWord)
		shard.Scales = columns(l.Scales, start/l.GroupSize, stop/l.GroupSize)
		if l.QBiases != nil {
			shard.QBiases = columns(l.QBiases, start/l.GroupSize, stop/l.GroupSize)
		}
		if !keepBias {
			shard.Bias = nil
		}
		return &shard, nil
	}
	return nil, fmt.Errorf("cannot shard the inputs of %T", layer)
}

// inputDim is the number of input features a projection reads.
func inputDim(layer LinearLayer) (int, error) {
	switch l := layer.(type) {
	case *Linear:
		return l.Weight.Dim(1), nil
	case *QuantizedLinear:
		return l.Weight.Dim(1) * 32 / l.Bits, nil
	}
	return 0, fmt.Errorf("unknown input width of %T", layer)
}
