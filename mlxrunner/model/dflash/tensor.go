package dflash

import (
	"fmt"

	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// When every rank of a tensor split drafts in step, each runs every draft
// layer on its share of the attention heads and MLP channels, as the target
// runs its own. Layer.Forward sums each sublayer's partial output before the
// convolution that ends it. The feature fusion, norms, convolutions and
// selector stay whole; a draft's own head is cut by vocabulary and gathered.

// shard cuts the draft to this rank's share of split.
func (m *Model) shard(split *model.Split) error {
	for i, layer := range m.Layers {
		if err := layer.shard(m.Config, split.Cut()); err != nil {
			return fmt.Errorf("dflash layer %d of a tensor split: %w", i, err)
		}
		layer.split = split
	}
	if m.LMHead != nil {
		cut := split.Cut()
		m.LMHead = cut.Column(m.LMHead, nn.Channels(int(m.LMHead.OutputDim())))
		if err := cut.Err(); err != nil {
			return fmt.Errorf("dflash head of a tensor split: %w", err)
		}
	} else if sh, ok := m.target.(model.SharedHead); !ok || !sh.HeadShared() {
		return fmt.Errorf("dflash draft on a tensor split needs its target's shared head")
	}
	cut := split.Cut()
	config := localConfig(m.Config, cut)
	if err := cut.Err(); err != nil {
		return fmt.Errorf("dflash config of a tensor split: %w", err)
	}
	m.split, m.Config = split, config
	return nil
}

func (l *Layer) shard(cfg *Config, s *nn.Shard) error {
	a := l.Attention
	heads := nn.Heads(int(cfg.NumAttentionHeads), int(cfg.HeadDim))
	kv := nn.Heads(int(cfg.NumKeyValueHeads), int(cfg.HeadDim))
	a.QProj = s.Column(a.QProj, heads)
	// KVProj rows are [k | v]; GProj has one output gate per head.
	a.KVProj = s.Column(a.KVProj, kv, kv)
	a.GProj = s.Column(a.GProj, nn.Channels(int(cfg.NumAttentionHeads)))
	a.OProj = s.Row(a.OProj, heads)

	// GateUpProj rows are [gate | up].
	inter := nn.Channels(int(l.MLP.GateUpProj.OutputDim()) / 2).Aligned(nn.InputAlign(l.MLP.DownProj))
	l.MLP.GateUpProj = s.Column(l.MLP.GateUpProj, inter, inter)
	l.MLP.DownProj = s.Row(l.MLP.DownProj, inter)
	return s.Err()
}

// canShard reports why a draft with cfg cannot draft on its share cut.
// Channel cuts are checked against quantization when the layers load.
func canShard(cfg *Config, cut *nn.Shard) error {
	if cfg.VocabSize >= model.TopKAxis {
		return fmt.Errorf("it picks candidates from at most %d tokens, not %d", model.TopKAxis, cfg.VocabSize)
	}
	localConfig(cfg, cut)
	return cut.Err()
}

// localConfig is cfg as one rank of a tensor split sees it: its share of the
// attention heads.
func localConfig(cfg *Config, s *nn.Shard) *Config {
	local := *cfg
	local.NumAttentionHeads = int32(s.Own(int(cfg.NumAttentionHeads)))
	local.NumKeyValueHeads = int32(s.Local(int(cfg.NumKeyValueHeads)))
	return &local
}
