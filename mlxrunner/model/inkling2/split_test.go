package inkling2

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// miniConfigJSON is the published Inkling 2 Mini's text_config, the shape the
// split's hand-off layout is golden-tested against.
const miniConfigJSON = `{"architectures":["Inkling2LoopForConditionalGeneration"],"text_config":{
	"hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,"unpadded_vocab_size":200058,
	"model_max_length":1048576,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,
	"d_rel":16,"rel_extent":1024,"q_bias":false,"o_bias":false,"log_scaling_n_floor":8192,
	"log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"use_value_norm_no_gamma":true,
	"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
	"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
	"sconv_kernel_size":4,"final_logit_softcapping":30.0,"swa_head_dim":128,
	"swa_num_attention_heads":24,"swa_num_key_value_heads":8,"sliding_window_size":1024,
	"n_layers_per_attn_res_block":6,"attn_res_normalize_values":true,
	"n_routed_experts":128,"num_experts_per_tok":8,"n_shared_experts":0,
	"intermediate_size":1152,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,
	"use_gate_bias":true,
	"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":false}}}`

func miniModel(t *testing.T) *targetModel {
	t.Helper()
	var cfg struct {
		Text textConfig `json:"text_config"`
	}
	if err := json.Unmarshal([]byte(miniConfigJSON), &cfg); err != nil {
		t.Fatal(err)
	}
	if err := cfg.Text.validate(); err != nil {
		t.Fatal(err)
	}
	plan, err := cfg.Text.executionPlan()
	if err != nil {
		t.Fatal(err)
	}
	return &targetModel{config: cfg.Text, plan: plan}
}

// The published loop walks 48 visits: layers 0..17, layers 6..17 for each
// further pass, then layers 18..23.
func TestVisitPlanWalksThePublishedLoop(t *testing.T) {
	visits, err := visitPlan([]byte(miniConfigJSON))
	if err != nil {
		t.Fatal(err)
	}
	want := make([]int, 0, 48)
	want = append(want, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
	want = append(want, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
	want = append(want, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
	want = append(want, 18, 19, 20, 21, 22, 23)
	if !slices.Equal(visits, want) {
		t.Errorf("visitPlan = %v, want %v", visits, want)
	}
}

// Every rank computes the same hand-off counts from the plan alone. The
// stream entering a visit is its closed blocks plus the partial; previous is
// dead at a pass start, which recomputes it, and off a pass; prelude is dead
// once the last pass start has run.
func TestSplitHandoffCountsTheWalkState(t *testing.T) {
	m := miniModel(t)
	want := []splitHandoff{
		{1, 0, 0},
		{2, 0, 0},
		{2, 0, 0},
		{2, 0, 0},
		{2, 0, 0},
		{2, 0, 0},
		{2, 0, 0},
		{3, 0, 2},
		{3, 0, 2},
		{3, 0, 2},
		{3, 0, 2},
		{3, 0, 2},
		{3, 0, 2},
		{4, 0, 2},
		{4, 0, 2},
		{4, 0, 2},
		{4, 0, 2},
		{4, 0, 2},
		{4, 0, 2},
		{3, 2, 2},
		{3, 2, 2},
		{3, 2, 2},
		{3, 2, 2},
		{3, 2, 2},
		{3, 2, 2},
		{4, 2, 2},
		{4, 2, 2},
		{4, 2, 2},
		{4, 2, 2},
		{4, 2, 2},
		{4, 0, 2},
		{3, 2, 0},
		{3, 2, 0},
		{3, 2, 0},
		{3, 2, 0},
		{3, 2, 0},
		{3, 2, 0},
		{4, 2, 0},
		{4, 2, 0},
		{4, 2, 0},
		{4, 2, 0},
		{4, 2, 0},
		{4, 0, 0},
		{5, 0, 0},
		{5, 0, 0},
		{5, 0, 0},
		{5, 0, 0},
		{5, 0, 0},
	}
	if len(want) != len(m.plan) {
		t.Fatalf("the golden table has %d entries, the plan has %d visits", len(want), len(m.plan))
	}
	for i := range m.plan {
		if got := m.splitHandoffAt(i); got != want[i] {
			t.Errorf("splitHandoffAt(%d) = %+v, want %+v", i, got, want[i])
		}
	}
	// The four-rank split's boundaries carry at most seven arrays; the final
	// segment's stream reaches the width the residual mixer supports.
	for _, tt := range []struct {
		visit, total int
	}{
		{12, 5}, {24, 7}, {36, 5}, {42, 4},
	} {
		if got := m.splitHandoffAt(tt.visit).total(); got != tt.total {
			t.Errorf("hand-off into visit %d carries %d arrays, want %d", tt.visit, got, tt.total)
		}
	}
}

// Without a loop the walk is one visit per layer, and every hand-off carries
// the stream alone: no previous, no prelude.
func TestSplitHandoffCountsAWalkWithoutALoop(t *testing.T) {
	const config = `{"architectures":["Inkling2LoopForConditionalGeneration"],"text_config":{
		"hidden_size":64,"num_hidden_layers":6,"vocab_size":128,"unpadded_vocab_size":120,
		"model_max_length":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
		"d_rel":8,"rel_extent":32,"rms_norm_eps":1e-06,"use_value_norm_no_gamma":true,
		"qk_l2_clip_threshold":8,"rel_l2_clip_threshold":4,
		"local_layer_ids":[0,1,2,3,4,5],"sconv_kernel_size":4,"swa_head_dim":16,
		"swa_num_attention_heads":4,"swa_num_key_value_heads":2,"sliding_window_size":32,
		"n_layers_per_attn_res_block":2,"attn_res_normalize_values":true,
		"n_routed_experts":8,"num_experts_per_tok":2,"n_shared_experts":0,
		"intermediate_size":32,"route_scale":1}}`
	visits, err := visitPlan([]byte(config))
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{0, 1, 2, 3, 4, 5}; !slices.Equal(visits, want) {
		t.Fatalf("visitPlan = %v, want %v", visits, want)
	}
	var cfg struct {
		Text textConfig `json:"text_config"`
	}
	if err := json.Unmarshal([]byte(config), &cfg); err != nil {
		t.Fatal(err)
	}
	plan, err := cfg.Text.executionPlan()
	if err != nil {
		t.Fatal(err)
	}
	m := &targetModel{config: cfg.Text, plan: plan}
	want := []int{1, 2, 2, 3, 3, 4}
	for i := range m.plan {
		if got := m.splitHandoffAt(i); got.streams != want[i] || got.previous != 0 || got.prelude != 0 {
			t.Errorf("splitHandoffAt(%d) = %+v, want streams %d alone", i, got, want[i])
		}
	}
}

// A hand-off packs the stream, then the loop context, and the receiver's
// unpack returns exactly those arrays.
func TestHandoffPacksAndUnpacksTheWalkState(t *testing.T) {
	m := miniModel(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			values := func(seed float32) *mlx.Array {
				return mlx.FromValues([]float32{seed, seed + 1}, 1, 2).AsType(mlx.DTypeBFloat16)
			}
			state := residualStream{blocks: []*mlx.Array{values(1), values(2)}, partial: values(3)}
			prelude := residualStream{blocks: []*mlx.Array{values(4)}, partial: values(5)}
			previous := []*mlx.Array{values(6), values(7)}
			gotState, gotPrelude, gotPrevious := m.handoff(24, state, prelude, previous)
			if !slices.Equal(gotState.blocks, state.blocks) || gotState.partial != state.partial {
				t.Error("the unpacked stream is not the packed one")
			}
			if !slices.Equal(gotPrevious, previous) {
				t.Error("the unpacked previous is not the packed one")
			}
			if !slices.Equal(gotPrelude.blocks, prelude.blocks) || gotPrelude.partial != prelude.partial {
				t.Error("the unpacked prelude is not the packed one")
			}
			// Entering visit 42 the last pass start has run, so the hand-off
			// drops the prelude and the unpack keeps the receiver's own.
			state = residualStream{blocks: []*mlx.Array{values(1), values(2), values(3)}, partial: values(4)}
			gotState, gotPrelude, _ = m.handoff(42, state, prelude, nil)
			if !slices.Equal(gotState.blocks, state.blocks) || gotState.partial != state.partial {
				t.Error("the unpacked stream is not the packed one")
			}
			if gotPrelude.partial != prelude.partial {
				t.Error("a hand-off without prelude slots replaced the prelude")
			}
		})
	})
}

// A split rank that holds no head has no raw logits for a DFlash draft's fit
// probe, which runs on every rank.
func TestRawLogitsWithoutAHeadIsNil(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if logits := (&targetModel{}).RawLogits(mlxtest.Weight(1, 32, 0)); logits != nil {
			t.Errorf("raw logits %v from a rank without a head", logits.Dims())
		}
	})
}
