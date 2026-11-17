package qwen3_5

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// UnembedCandidates scores one hidden position in FP32, gathering candidate rows
// before conversion to avoid an FP32 copy of the full vocabulary head.
func (m *Model) UnembedCandidates(hidden, candidates *mlx.Array) *mlx.Array {
	if logits := candidateLogits(m.LMHead, hidden, candidates); logits != nil {
		return logits
	}
	return m.Unembed(hidden).Reshape(-1).TakeAxis(candidates, 0)
}

// UnembedCandidatesShared is UnembedCandidates where a tensor split shares the
// head: each rank projects the candidates in its vocabulary share, and the sum
// leaves every rank every candidate's logit. Every rank calls it alike.
func (m *Model) UnembedCandidatesShared(hidden, candidates *mlx.Array) *mlx.Array {
	share := candidateShare(m.HeadShare, hidden, candidates, m.Split.ShareStart(int(m.HeadShare.OutputDim())))
	if share == nil {
		return m.UnembedShared(hidden).Reshape(-1).TakeAxis(candidates, 0)
	}
	return m.Split.Reduce(share)
}

// candidateShare is candidateLogits for the candidates in the vocabulary share
// of head that starts at start, zero for the rest.
func candidateShare(head nn.LinearLayer, hidden, candidates *mlx.Array, start int) *mlx.Array {
	scalar := func(v int32) *mlx.Array { return mlx.FromValues([]int32{v}, 1) }
	local := candidates.Subtract(scalar(int32(start)))
	clamped := mlx.Minimum(mlx.Maximum(local, scalar(0)), scalar(head.OutputDim()-1))
	logits := candidateLogits(head, hidden, clamped)
	if logits == nil {
		return nil
	}
	return mlx.Where(clamped.Equal(local), logits, mlx.FromValue(float32(0)))
}

// candidateLogits projects one hidden position onto the candidate rows of head
// in FP32; nil for a head it cannot slice by row.
func candidateLogits(head nn.LinearLayer, hidden, candidates *mlx.Array) *mlx.Array {
	var weight, bias *mlx.Array
	switch head := head.(type) {
	case *nn.Linear:
		weight, bias = head.Weight.TakeAxis(candidates, 0), head.Bias
	case *nn.QuantizedLinear:
		var qbiases *mlx.Array
		if head.QBiases != nil {
			qbiases = head.QBiases.TakeAxis(candidates, 0)
		}
		scale := head.GlobalScale
		if scale != nil && scale.Size() > 1 {
			scale = scale.TakeAxis(candidates, 0)
		}
		weight = mlx.Dequantize(head.Weight.TakeAxis(candidates, 0), head.Scales.TakeAxis(candidates, 0), qbiases,
			head.GroupSize, head.Bits, head.Mode, scale)
		bias = head.Bias
	default:
		return nil
	}
	logits := hidden.AsType(mlx.DTypeFloat32).Matmul(weight.AsType(mlx.DTypeFloat32).Transpose(1, 0)).Reshape(-1)
	if bias != nil {
		logits = logits.Add(bias.TakeAxis(candidates, 0).AsType(mlx.DTypeFloat32))
	}
	return logits
}
