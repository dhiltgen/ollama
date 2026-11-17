package gemma4

import "github.com/ollama/ollama/mlxrunner/nn"

// A tensor split runs every layer on every rank, each on its share of the
// attention heads and of the MLP and expert channels. DecoderLayer.Forward
// sums each block's partial output before that block's post-norm. Routers,
// norms and the per-layer-input path stay whole.

func (l *DecoderLayer) shard(cfg *TextConfig, s *nn.Shard) error {
	a := l.Attention
	heads, dim, kv := int(cfg.NumAttentionHeads), int(cfg.HeadDim), int(cfg.NumKeyValueHeads)
	if !l.IsSliding {
		dim = int(cfg.GlobalHeadDim)
		if a.VProj == nil && cfg.NumGlobalKeyValueHeads > 0 {
			kv = int(cfg.NumGlobalKeyValueHeads)
		}
	}
	a.QProj = s.Column(a.QProj, nn.Heads(heads, dim))
	a.KProj = s.Column(a.KProj, nn.Heads(kv, dim))
	a.VProj = s.Column(a.VProj, nn.Heads(kv, dim))
	a.OProj = s.Row(a.OProj, nn.Heads(heads, dim))

	l.MLP.shard(s)

	if e := l.MoE; e != nil {
		s.Experts(
			nn.ExpertStack{Weight: &e.GateUpWeightQ, Scales: &e.GateUpScales, Biases: &e.GateUpBiases, GlobalScales: &e.GateUpGlobalScales, Dense: &e.GateUpWeight},
			nn.ExpertStack{Weight: &e.GateWeightQ, Scales: &e.GateScales, Biases: &e.GateBiases, GlobalScales: &e.GateGlobalScales, Dense: &e.GateWeight},
			nn.ExpertStack{Weight: &e.UpWeightQ, Scales: &e.UpScales, Biases: &e.UpBiases, GlobalScales: &e.UpGlobalScales, Dense: &e.UpWeight},
			nn.ExpertStack{Weight: &e.DownWeightQ, Scales: &e.DownScales, Biases: &e.DownBiases, Dense: &e.DownWeight, Bits: e.DownBits, GroupSize: e.DownGroupSize})
	}
	return s.Err()
}

// shard cuts an assistant layer to s's share when every rank drafts. Its
// query heads are cut as the target's KV heads are, so each rank's queries
// read the KV heads its own target caches hold.
func (l *AssistantLayer) shard(cfg *TextConfig, s *nn.Shard) error {
	dim := int(cfg.HeadDim)
	if !l.IsSliding {
		dim = int(cfg.GlobalHeadDim)
	}
	heads := nn.Heads(int(cfg.NumAttentionHeads), dim)
	l.Attention.QProj = s.Column(l.Attention.QProj, heads)
	l.Attention.OProj = s.Row(l.Attention.OProj, heads)

	l.MLP.shard(s)
	return s.Err()
}

// shard cuts the MLP to s's share of its intermediate channels.
func (m *MLP) shard(s *nn.Shard) {
	inter := nn.Channels(int(m.GateProj.OutputDim())).Aligned(nn.InputAlign(m.DownProj))
	m.GateProj = s.Column(m.GateProj, inter)
	m.UpProj = s.Column(m.UpProj, inter)
	m.DownProj = s.Row(m.DownProj, inter)
}

// tensorDivides reports why a config's heads cannot be cut into ranks shares.
// It skips parseTextConfig, which builds MLX arrays, because the server plans
// too. Channel cuts are checked against quantization when the layers load.
func tensorDivides(config []byte, ranks int) error {
	cfg, err := decodeTextConfig(config)
	if err != nil {
		return err
	}
	s := &nn.Shard{Size: ranks}
	localConfig(&cfg, s)
	return s.Err()
}

// localConfig is cfg as one rank of a tensor split sees it: its share of the
// attention heads.
func localConfig(cfg *TextConfig, s *nn.Shard) *TextConfig {
	local := *cfg
	local.NumAttentionHeads = int32(s.Own(int(cfg.NumAttentionHeads)))
	local.NumKeyValueHeads = int32(s.Local(int(cfg.NumKeyValueHeads)))
	if cfg.NumGlobalKeyValueHeads > 0 {
		local.NumGlobalKeyValueHeads = int32(s.Local(int(cfg.NumGlobalKeyValueHeads)))
	}
	return &local
}
