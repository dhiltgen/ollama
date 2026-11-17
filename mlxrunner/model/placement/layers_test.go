package placement

import (
	"maps"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
)

func TestNewSplitsDecoderLayersOfEachLayout(t *testing.T) {
	tests := []struct {
		name, config, layers string
		shared               []string // loaded on both ranks
		draft                string   // a draft tensor (separate or the model's own head), last rank only
	}{
		{
			"gemma4", `{"architectures":["Gemma4ForConditionalGeneration"],"text_config":{"num_hidden_layers":4}}`,
			"model.language_model.layers.",
			[]string{"model.language_model.embed_tokens.weight", "model.language_model.norm.weight"},
			"draft.model.layers.0.weight",
		},
		{
			"qwen3_5", `{"architectures":["Qwen3_5MoeForConditionalGeneration"],"text_config":{"num_hidden_layers":4}}`,
			"model.language_model.layers.",
			// The last rank drafts with the model's own head, which embeds.
			[]string{"model.language_model.embed_tokens.weight"},
			"mtp.layers.0.mlp.weight",
		},
		{
			"nemotron_h", `{"architectures":["NemotronH_Nano_VL_V2"],"llm_config":{"num_hidden_layers":4}}`,
			"language_model.backbone.layers.",
			[]string{"language_model.backbone.embeddings.weight", "language_model.mtp.layers.0.weight"},
			"",
		},
		{
			"qwen3", `{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":4}`,
			"model.layers.",
			[]string{"model.embed_tokens.weight", "lm_head.weight"},
			"",
		},
		{
			"cohere2_moe", `{"architectures":["Cohere2MoeForCausalLM"],"num_hidden_layers":4}`,
			"model.layers.",
			[]string{"model.norm.weight"},
			"",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// The heavy middle layers balance as 0-1 and 2-3.
			tensors := map[string]int64{tt.layers + "0.w": 3, tt.layers + "1.w": 7, tt.layers + "2.w": 8, tt.layers + "3.w": 2}
			for _, name := range tt.shared {
				tensors[name] = 5
			}
			if tt.draft != "" {
				tensors[tt.draft] = 1
			}
			plan, err := New(NewManifest(t, tt.config, "", tensors), 2, false)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(plan.Ends, []int{2, 4}) {
				t.Errorf("Ends = %v, want [2 4]", plan.Ends)
			}
			for _, name := range tt.shared {
				if !plan.WantsTensor(0, name) || !plan.WantsTensor(1, name) {
					t.Errorf("%s is not loaded on both ranks", name)
				}
			}
			if tt.draft != "" && (plan.WantsTensor(0, tt.draft) || !plan.WantsTensor(1, tt.draft)) {
				t.Errorf("%s is not loaded on the last rank alone", tt.draft)
			}
		})
	}
}

func TestNewRefusesModelsThatCannotSplit(t *testing.T) {
	tests := []struct{ name, config string }{
		{"no layer split support", `{"architectures":["LlamaForCausalLM"],"num_hidden_layers":2}`},
		{"cross-layer KV sharing", `{"architectures":["Gemma4ForConditionalGeneration"],"text_config":{"num_hidden_layers":2,"num_kv_shared_layers":1}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			source := NewManifest(t, tt.config, "", map[string]int64{"model.layers.0.w": 1, "model.layers.1.w": 1})
			if _, err := New(source, 2, false); err == nil {
				t.Fatal("New accepted a model that cannot split")
			}
		})
	}
}

func TestBalanceTilesLayersAndMinimizesLargestRank(t *testing.T) {
	for _, tt := range []struct {
		bytes []int64
		size  int
		want  []int
	}{
		{[]int64{5, 5, 5, 1, 1}, 2, []int{2, 5}},
		{[]int64{1, 1, 1, 1, 1, 1}, 3, []int{2, 4, 6}},
		{[]int64{4, 1, 1, 1, 1, 4}, 3, []int{1, 5, 6}},
		{[]int64{3, 3, 3, 3, 3, 3, 3, 3, 3, 3}, 4, []int{2, 4, 7, 10}},
		{[]int64{1, 1, 1, 1}, 4, []int{1, 2, 3, 4}},
	} {
		got, err := balance(tt.bytes, tt.size)
		if err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("balance(%v, %d) = %v, %v; want %v", tt.bytes, tt.size, got, err, tt.want)
		}
	}
	for _, bad := range []struct {
		bytes []int64
		size  int
	}{{[]int64{1, 1}, 3}, {[]int64{1, 1}, 1}} {
		if _, err := balance(bad.bytes, bad.size); err == nil {
			t.Errorf("balance(%v, %d) accepted", bad.bytes, bad.size)
		}
	}
}

var decoderLayerNames = map[string]int{
	"model.layers.3.mlp.down_proj.weight":                               3,
	"model.language_model.layers.12.self_attn.q_proj.weight":            12,
	"language_model.model.layers.0.input_layernorm.weight":              0,
	"backbone.layers.7.mixer.in_proj.weight":                            7,
	"model.language_model.backbone.layers.40.mixer.experts.0.up.weight": 40,
	"layers.1.attn.weight":                                              1,
}

var otherTensorNames = []string{
	"model.embed_tokens.weight",
	"model.vision_tower.encoder.layers.0.mlp.fc1.weight",
	"model.audio_tower.layers.2.attn.weight",
	"mtp.layers.0.self_attn.q_proj.weight",
	"draft.layers.0.weight",
	"model.layers.-1.mlp.weight",
	"model.layers.+2.mlp.weight",
	"model.layers..mlp.weight",
}

func TestLayerIndexRecognizesDecoderLayersOnly(t *testing.T) {
	for name, want := range decoderLayerNames {
		if got, ok := layerIndex(name); !ok || got != want {
			t.Errorf("layerIndex(%q) = %d, %v; want %d", name, got, ok, want)
		}
	}
	for _, name := range otherTensorNames {
		if index, ok := layerIndex(name); ok {
			t.Errorf("layerIndex(%q) = %d, want not a decoder layer", name, index)
		}
	}
}

// Tensor names come from manifests nobody reviewed: layerIndex must not panic,
// and a name it accepts names a non-negative layer.
func FuzzLayerIndex(f *testing.F) {
	for name := range decoderLayerNames {
		f.Add(name)
	}
	for _, name := range otherTensorNames {
		f.Add(name)
	}
	f.Fuzz(func(t *testing.T, name string) {
		if index, ok := layerIndex(name); ok && index < 0 {
			t.Errorf("layerIndex(%q) = %d, want a non-negative layer", name, index)
		}
	})
}

func TestPlanWantsTensor(t *testing.T) {
	plan := Plan{Ends: []int{2, 5}}
	for _, tt := range []struct {
		name  string
		rank  int
		wants bool
	}{
		{"model.layers.1.mlp.weight", 0, true},
		{"model.layers.1.mlp.weight", 1, false},
		{"model.layers.2.mlp.weight", 0, false},
		{"model.layers.4.mlp.weight", 1, true},
		{"model.embed_tokens.weight", 0, true},
		{"model.embed_tokens.weight", 1, true},
		{"mtp.layers.0.weight", 0, true},
		{"draft.fc.weight", 0, false},
		{"draft.fc.weight", 1, true},
	} {
		if got := plan.WantsTensor(tt.rank, tt.name); got != tt.wants {
			t.Errorf("rank %d WantsTensor(%q) = %v, want %v", tt.rank, tt.name, got, tt.wants)
		}
	}
}

// New places input and output weights by use only for opted-in models without
// per-layer inputs, and keeps on the last rank what its head or draft reads.
func TestNewPlacesInputByUse(t *testing.T) {
	layers := map[string]int64{"model.layers.0.w": 1, "model.layers.1.w": 1, "model.layers.2.w": 1, "model.layers.3.w": 1}
	with := func(extra ...string) map[string]int64 {
		tensors := maps.Clone(layers)
		for _, name := range extra {
			tensors[name] = 1
		}
		return tensors
	}
	for _, tt := range []struct {
		name, config            string
		tensors                 map[string]int64
		io, embeds, leadEncodes bool
	}{
		{"gemma4 tied, separate draft", `{"architectures":["Gemma4ForConditionalGeneration"],"text_config":{"num_hidden_layers":4,"tie_word_embeddings":true}}`, with("draft.fc.weight"), true, true, false},
		{"gemma4 per-layer inputs", `{"architectures":["Gemma4ForConditionalGeneration"],"text_config":{"num_hidden_layers":4,"hidden_size_per_layer_input":256}}`, layers, false, false, false},
		{"qwen3.5 own draft head", `{"architectures":["Qwen3_5ForConditionalGeneration"],"text_config":{"num_hidden_layers":4}}`, with("mtp.fc.weight"), true, true, true},
		{"qwen3.5 no draft", `{"architectures":["Qwen3_5ForCausalLM"],"num_hidden_layers":4}`, with("lm_head.weight"), true, false, false},
		// No lm_head tensor: the head is the embedding, untied flag or not.
		{"qwen3.5 head is the embedding", `{"architectures":["Qwen3_5ForCausalLM"],"num_hidden_layers":4}`, layers, true, true, false},
		{"not opted in", `{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":4}`, layers, false, false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			plan, err := New(NewManifest(t, tt.config, "", tt.tensors), 2, false)
			if err != nil {
				t.Fatal(err)
			}
			if plan.IO != tt.io || plan.LeaderEmbeds != tt.embeds || plan.LeaderEncodes != tt.leadEncodes {
				t.Errorf("IO %v LeaderEmbeds %v LeaderEncodes %v, want %v %v %v", plan.IO, plan.LeaderEmbeds, plan.LeaderEncodes, tt.io, tt.embeds, tt.leadEncodes)
			}
		})
	}
}

// A plan that places the embedding and head by use loads the embedding and
// media encoders on the first rank, which embeds, and the head and draft head
// on the last, which samples and drafts. The last keeps the embedding too when
// its head or draft needs it, and the media encoders when its own draft head
// reads media.
func TestPlanPlacesEmbeddingAndHeadByUse(t *testing.T) {
	io := func(embeds, encodes bool) Plan {
		return Plan{Ends: []int{2, 4, 6}, IO: true, LeaderEmbeds: embeds, LeaderEncodes: encodes}
	}
	for _, tt := range []struct {
		plan               Plan
		embed, media, head []bool // by rank 0, 1, 2
	}{
		{io(false, false), []bool{true, false, false}, []bool{true, false, false}, []bool{false, false, true}},
		{io(true, false), []bool{true, false, true}, []bool{true, false, false}, []bool{false, false, true}},
		{io(true, true), []bool{true, false, true}, []bool{true, false, true}, []bool{false, false, true}},
		{Plan{Ends: []int{2, 4, 6}}, []bool{true, true, true}, []bool{true, true, true}, []bool{true, true, true}},
	} {
		for rank := range 3 {
			if got := tt.plan.WantsTensor(rank, "language_model.model.embed_tokens.weight"); got != tt.embed[rank] {
				t.Errorf("%+v rank %d wants the embedding = %v, want %v", tt.plan, rank, got, tt.embed[rank])
			}
			for _, name := range []string{"vision_tower.blocks.0.attn.qkv.weight", "model.visual.blocks.0.attn.qkv.weight"} {
				if got := tt.plan.WantsTensor(rank, name); got != tt.media[rank] {
					t.Errorf("%+v rank %d wants %s = %v, want %v", tt.plan, rank, name, got, tt.media[rank])
				}
			}
			if got := tt.plan.WantsTensor(rank, "language_model.lm_head.scales"); got != tt.head[rank] {
				t.Errorf("%+v rank %d wants the head = %v, want %v", tt.plan, rank, got, tt.head[rank])
			}
			if got := tt.plan.WantsTensor(rank, "mtp.fc.weight"); got != tt.head[rank] {
				t.Errorf("%+v rank %d wants the draft head = %v, want %v", tt.plan, rank, got, tt.head[rank])
			}
		}
	}
}

func tensor(name string, size int64) manifest.Layer {
	return manifest.Layer{Name: name, MediaType: manifest.MediaTypeImageTensor, Size: size}
}

func TestPlanRankBytes(t *testing.T) {
	source := &manifest.Manifest{Layers: []manifest.Layer{
		tensor("model.embed_tokens.weight", 10),
		tensor("model.layers.0.weight", 5),
		tensor("model.layers.1.weight", 7),
		tensor("draft.fc.weight", 3),
	}}
	plan := Plan{Ends: []int{1, 2}}
	// Rank 0: embeddings 10 + layer 0's 5. Rank 1, the last: embeddings 10 +
	// layer 1's 7 + the draft's 3.
	if got := plan.RankBytes(source, 0); got != 10+5 {
		t.Errorf("rank 0 bytes = %d, want %d", got, 10+5)
	}
	if got := plan.RankBytes(source, 1); got != 10+7+3 {
		t.Errorf("rank 1 bytes = %d, want %d", got, 10+7+3)
	}
}

func TestLayerBytesRequiresEveryConfiguredLayer(t *testing.T) {
	source := &manifest.Manifest{Layers: []manifest.Layer{
		tensor("model.layers.0.weight", 5),
		tensor("model.layers.1.weight", 3),
		tensor("model.layers.1.bias", 2),
		tensor("model.vision_tower.layers.0.weight", 30),
	}}
	if got, err := layerBytes(source, 2); err != nil || !reflect.DeepEqual(got, []int64{5, 5}) {
		t.Fatalf("layerBytes = %v, %v; want [5 5]", got, err)
	}
	if _, err := layerBytes(source, 3); err == nil {
		t.Error("a configured layer with no weights was accepted")
	}
	if _, err := layerBytes(source, 1); err == nil {
		t.Error("a decoder tensor beyond the configured layers was accepted")
	}
	// A config's count is checked against the manifest before it sizes
	// anything; unchecked, this one panics in make.
	if _, err := layerBytes(source, 1<<62); err == nil || !strings.Contains(err.Error(), "tensors") {
		t.Errorf("layerBytes(1<<62) = %v, want the count rejected against the manifest's tensors", err)
	}
}

// A visit plan's runs are visits, not layers: a rank loads the union of the
// layers its visits run — a looped layer once however many times it runs —
// and its share's bytes count each layer once.
func TestNewSplitsVisitPlansByLayerUnion(t *testing.T) {
	const config = `{"architectures":["Inkling2LoopForConditionalGeneration"],"text_config":{
		"hidden_size":64,"num_hidden_layers":6,"vocab_size":128,"unpadded_vocab_size":120,
		"model_max_length":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
		"d_rel":8,"rel_extent":32,"rms_norm_eps":1e-06,"use_value_norm_no_gamma":true,
		"qk_l2_clip_threshold":8,"rel_l2_clip_threshold":4,
		"local_layer_ids":[0,1,2,3,4,5],"sconv_kernel_size":4,"swa_head_dim":16,
		"swa_num_attention_heads":4,"swa_num_key_value_heads":2,"sliding_window_size":32,
		"n_layers_per_attn_res_block":2,"attn_res_normalize_values":true,
		"n_routed_experts":8,"num_experts_per_tok":2,"n_shared_experts":0,
		"intermediate_size":32,"route_scale":1,
		"loop_config":{"core_start":2,"core_end":4,"num_passes":3,"gate_rank":8,"is_varloop":false}}}`
	sizes := map[string]int64{
		"model.llm.layers.0.w": 1, "model.llm.layers.1.w": 1,
		"model.llm.layers.2.w": 4, "model.llm.layers.3.w": 4,
		"model.llm.layers.4.w": 1, "model.llm.layers.5.w": 1,
		"model.llm.embed.weight":    2,
		"model.llm.unembed.weight":  2,
		"model.visual.patch.weight": 2,
		"draft.fuse_weight":         2,
	}
	source := NewManifest(t, config, "", sizes)
	plan, err := New(source, 2, false)
	if err != nil {
		t.Fatal(err)
	}
	// The walk is layers 0..3, layers 2..3 twice more, layers 4..5: ten visits
	// weighted by their layer's bytes, so the runs split at visit 5.
	if want := []int{0, 1, 2, 3, 2, 3, 2, 3, 4, 5}; !reflect.DeepEqual(plan.Visits, want) {
		t.Fatalf("Visits = %v, want %v", plan.Visits, want)
	}
	if !reflect.DeepEqual(plan.Ends, []int{5, 10}) {
		t.Errorf("Ends = %v, want [5 10]", plan.Ends)
	}
	if plan.CachesPerVisit != 5 {
		t.Errorf("CachesPerVisit = %d, want 5", plan.CachesPerVisit)
	}
	for rank, want := range map[int][]string{
		0: {"model.llm.layers.0.w", "model.llm.layers.2.w", "model.llm.layers.3.w", "model.llm.embed.weight", "model.visual.patch.weight"},
		1: {"model.llm.layers.2.w", "model.llm.layers.4.w", "model.llm.layers.5.w", "model.llm.embed.weight", "model.llm.unembed.weight", "draft.fuse_weight"},
	} {
		for _, name := range want {
			if !plan.WantsTensor(rank, name) {
				t.Errorf("rank %d does not load %s", rank, name)
			}
		}
	}
	for _, tt := range []struct {
		rank int
		name string
	}{
		{0, "model.llm.layers.4.w"},
		{0, "model.llm.layers.5.w"},
		{0, "model.llm.unembed.weight"},
		{0, "draft.fuse_weight"},
		{1, "model.llm.layers.0.w"},
		{1, "model.llm.layers.1.w"},
		{1, "model.visual.patch.weight"},
	} {
		if plan.WantsTensor(tt.rank, tt.name) {
			t.Errorf("rank %d loads %s", tt.rank, tt.name)
		}
	}
	// Each rank keeps its union of layers once, plus the input it places by
	// use: rank 0 the embedding and vision, the leader both heads and the draft.
	for rank, want := range map[int]uint64{0: 14, 1: 16} {
		if got := plan.RankBytes(source, rank); got != want {
			t.Errorf("RankBytes(%d) = %d, want %d", rank, got, want)
		}
	}
}
