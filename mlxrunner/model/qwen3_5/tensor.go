package qwen3_5

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// A tensor split runs every layer on every rank. Each rank keeps whole
// attention and linear-attention heads and an equal share of every MLP and
// expert's intermediate channels; the projection that ends each block keeps
// only its input share, so Layer.Forward sums the ranks' partial outputs.

// shard cuts l to s's share.
func (l *Layer) shard(cfg *Config, s *nn.Shard) error {
	if l.IsLinear {
		l.Linear.shard(cfg, s)
	} else {
		l.FullAttn.shard(cfg, s)
	}
	switch mlp := l.MLP.(type) {
	case *DenseMLP:
		mlp.shard(s)
	case *SparseMoE:
		mlp.shard(s)
	default:
		return fmt.Errorf("cannot shard %T", l.MLP)
	}
	return s.Err()
}

// TensorDivides reports why a config's heads cannot be cut into ranks shares.
// Channel cuts are checked against quantization when the layers load.
func TensorDivides(config []byte, ranks int) error {
	cfg, err := parseConfig(config)
	if err != nil {
		return err
	}
	s := &nn.Shard{Size: ranks}
	localConfig(&cfg, s)
	return s.Err()
}

// localConfig is cfg as one rank of a tensor split sees it: its share of the
// heads.
func localConfig(cfg *Config, s *nn.Shard) *Config {
	local := *cfg
	local.NumAttentionHeads = int32(s.Own(int(cfg.NumAttentionHeads)))
	local.NumKeyValueHeads = int32(s.Local(int(cfg.NumKeyValueHeads)))
	local.LinearNumKeyHeads = int32(s.Local(int(cfg.LinearNumKeyHeads)))
	local.LinearNumValueHeads = int32(s.Own(int(cfg.LinearNumValueHeads)))
	return &local
}

func (a *FullAttention) shard(cfg *Config, s *nn.Shard) {
	heads, dim := int(cfg.NumAttentionHeads), int(cfg.HeadDim)
	kv := nn.Heads(int(cfg.NumKeyValueHeads), dim)
	// q_proj rows hold each head's query then its output gate.
	a.QProj = s.Column(a.QProj, nn.Heads(heads, 2*dim))
	a.KProj = s.Column(a.KProj, kv)
	a.VProj = s.Column(a.VProj, kv)
	a.OProj = s.Row(a.OProj, nn.Heads(heads, dim))
}

// Value heads group under key heads, and equal shares of both keep each key
// head with its values.
func (g *GatedDeltaNet) shard(cfg *Config, s *nn.Shard) {
	k := nn.Heads(int(cfg.LinearNumKeyHeads), int(cfg.LinearKeyHeadDim))
	v := nn.Heads(int(cfg.LinearNumValueHeads), int(cfg.LinearValueHeadDim))
	perHead := nn.Channels(int(cfg.LinearNumValueHeads))
	// InProjQKVZ rows are [q | k | v | z], InProjBA [beta | alpha], and the
	// causal conv reads [q | k | v].
	g.InProjQKVZ = s.Column(g.InProjQKVZ, k, k, v, v)
	g.InProjBA = s.Column(g.InProjBA, perHead, perHead)
	conv := *g.Conv1D
	conv.Weight = s.Take(g.Conv1D.Weight, 0, 1, k, k, v)
	conv.Groups = int32(conv.Weight.Dim(0))
	g.Conv1D = &conv
	g.DtBias = s.Take(g.DtBias, 0, 1, perHead)
	g.ALog = s.Take(g.ALog, 0, 1, perHead)
	g.AExp = mlx.Exp(g.ALog.AsType(mlx.DTypeFloat32))
	g.OutProj = s.Row(g.OutProj, v)
}

func (m *DenseMLP) shard(s *nn.Shard) {
	inter := nn.Channels(int(m.GateProj.OutputDim())).Aligned(nn.InputAlign(m.DownProj))
	m.GateProj = s.Column(m.GateProj, inter)
	m.UpProj = s.Column(m.UpProj, inter)
	m.DownProj = s.Row(m.DownProj, inter)
}

// The router and the shared expert's gate stay whole.
func (m *SparseMoE) shard(s *nn.Shard) {
	if m.SharedExpert != nil {
		m.SharedExpert.shard(s)
	}
	m.SwitchMLP.shard(s)
}

// shard keeps each expert's share of its intermediate channels. Quantized stacks are [experts,
// out, in] with input packed; dense ones are [experts, in, out] for GatherMM.
func (e *SwitchMLP) shard(s *nn.Shard) {
	s.Experts(
		nn.ExpertStack{Weight: &e.GateUpWeightQ, Scales: &e.GateUpScales, Biases: &e.GateUpBias, GlobalScales: &e.GateUpGlobalScales, Dense: &e.GateUpWeight},
		nn.ExpertStack{Weight: &e.GateWeightQ, Scales: &e.GateScales, Biases: &e.GateBiases, GlobalScales: &e.GateGlobalScales, Dense: &e.GateWeight},
		nn.ExpertStack{Weight: &e.UpWeightQ, Scales: &e.UpScales, Biases: &e.UpBiases, GlobalScales: &e.UpGlobalScales, Dense: &e.UpWeight},
		nn.ExpertStack{Weight: &e.DownWeightQ, Scales: &e.DownScales, Biases: &e.DownBiases, Dense: &e.DownWeight, Bits: e.DownBits, GroupSize: e.DownGroupSize})
}
