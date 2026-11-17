// Package qwen3_5_moe registers Qwen 3.5 MoE architecture aliases.
package qwen3_5_moe

import (
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/placement"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
)

func init() {
	for _, arch := range []string{"Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM", "Qwen3NextMoeForConditionalGeneration", "Qwen3NextMoeForCausalLM"} {
		model.Register(arch, qwen3_5.NewModel)
		placement.RegisterLayerSplit(arch, true)
		placement.RegisterTensorSplit(arch, qwen3_5.TensorDivides)
	}
}
