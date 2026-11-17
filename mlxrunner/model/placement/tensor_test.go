package placement_test

import (
	"fmt"
	"testing"

	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
	"github.com/ollama/ollama/mlxrunner/model/placement"
)

// qwen35MoE is a Qwen 3.5 MoE config, formatted with its vocabulary size. Its
// heads cut 2 and 4 ways, the 2 KV heads replicating over 4 ranks, but not 3.
const qwen35MoE = `{"architectures":["Qwen3_5MoeForCausalLM"],"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":16,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":8,"linear_value_head_dim":8,"vocab_size":%d}`

// dflashDraft is a separate draft's config with heads attention heads.
func dflashDraft(arch string, heads int) string {
	return fmt.Sprintf(`{"architectures":[%q],"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":%d,"num_key_value_heads":2,"head_dim":8,"block_size":8,"dflash_config":{"mask_token_id":1,"target_layer_ids":[1,2]}}`, arch, heads)
}

var declineTests = []struct {
	name, config string
	tensor       map[int]bool
}{
	{
		// Global KV heads (2) replicate over 4 ranks.
		"gemma4", `{"architectures":["Gemma4ForConditionalGeneration"],"text_config":{"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":4,"num_global_key_value_heads":2}}`,
		map[int]bool{2: true, 3: false, 4: true},
	},
	{"qwen3_5 moe", fmt.Sprintf(qwen35MoE, 1024), map[int]bool{2: true, 3: false, 4: true}},
	{
		// An architecture without a tensor split says so.
		"qwen3", `{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":4}`,
		map[int]bool{2: false},
	},
}

// A requested tensor split whose heads do not divide across the ranks is
// planned as a layer split, so no rank refuses its cut at load.
func TestNewDeclinesTensorSplitsThatDoNotDivide(t *testing.T) {
	for _, tt := range declineTests {
		t.Run(tt.name, func(t *testing.T) {
			tensors := map[string]int64{}
			for i := range 4 {
				tensors[fmt.Sprintf("model.layers.%d.w", i)] = 10
			}
			source := placement.NewManifest(t, tt.config, "", tensors)
			for size, tensor := range tt.tensor {
				plan, err := placement.New(source, size, true)
				if err != nil {
					t.Fatal(err)
				}
				if plan.Tensor != tensor || (plan.TensorDeclined == nil) != tensor {
					t.Errorf("%d ranks: tensor %v (declined: %v), want tensor %v", size, plan.Tensor, plan.TensorDeclined, tensor)
				}
			}
		})
	}
}

// A tensor split shares its output head when the vocabulary divides, and then
// every rank drafts on its share of the draft; otherwise the leader keeps the
// head and the draft whole. Ranks size themselves by their shares.
func TestNewSharesTheHeadWhereTheVocabularyDivides(t *testing.T) {
	// tied models have no lm_head and cut their head from the embedding;
	// draftLayer names the draft's layer tensor.
	tests := []struct {
		name, draft string
		vocab, size int
		share, tied bool
		draftLayer  string
	}{
		{"no draft", "", 1024, 4, true, false, ""},
		{"vocabulary does not divide", "", 1001, 2, false, false, ""},
		{"tied head", "", 1024, 4, true, true, ""},
		{"tied head, vocabulary does not divide", "", 1001, 2, false, true, ""},
		{"dflash2 draft", dflashDraft("DFlash2DraftModel", 8), 1024, 4, true, false, "draft.layers.0.w"},
		{"draft layers under a container", dflashDraft("DFlash2DraftModel", 8), 1024, 4, true, false, "draft.model.layers.0.w"},
		{"draft, vocabulary does not divide", dflashDraft("DFlash2DraftModel", 8), 1001, 2, false, false, "draft.layers.0.w"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tensors := map[string]int64{}
			for i := range 4 {
				tensors[fmt.Sprintf("model.layers.%d.w", i)] = 400
			}
			if tt.tied {
				tensors["model.embed_tokens.weight"] = 400
			} else {
				tensors["lm_head.weight"] = 400
			}
			if tt.draft != "" {
				tensors[tt.draftLayer] = 400
				tensors["draft.fc.weight"] = 40
			}
			source := placement.NewManifest(t, fmt.Sprintf(qwen35MoE, tt.vocab), tt.draft, tensors)

			plan, err := placement.New(source, tt.size, true)
			if err != nil {
				t.Fatal(err)
			}
			if !plan.Tensor || plan.ShareHead != tt.share {
				t.Fatalf("tensor %v, share head %v; want share head %v", plan.Tensor, plan.ShareHead, tt.share)
			}

			n := uint64(tt.size)
			for rank := range tt.size {
				leads := rank == tt.size-1
				// Every rank keeps its share of the layers and of a shared head; a
				// leader that drafts alone keeps the head and the draft whole. A
				// tied head is the embedding, which every rank keeps whole. Each
				// rank also holds one whole layer at a time while it cuts.
				want := 4*400/n + 400
				if tt.share {
					want += 400 / n
				}
				if tt.tied || leads && !tt.share {
					want += 400
				}
				if tt.draft != "" && tt.share {
					want += 40 + 400/n
				}
				if tt.draft != "" && !tt.share && leads {
					want += 40 + 400
				}
				if got := plan.RankBytes(source, rank); got != want {
					t.Errorf("rank %d keeps %d bytes, want %d", rank, got, want)
				}
			}
		})
	}
}

// A tensor split architecture that cannot layer split would never be planned.
func TestTensorSplitArchitecturesAreSplittable(t *testing.T) {
	for _, arch := range placement.TensorSplits() {
		if _, ok := placement.LayerSplits()[arch]; !ok {
			t.Errorf("tensor split architecture %q is not splittable", arch)
		}
	}
}

// The server plans a split from the config.json of any model too large for one
// GPU, so no config may panic New or a registered check that a config cuts. A
// plan has an end per rank: the same one for a tensor split, and for a layer
// split, runs that give every rank layers and end at the last layer.
func FuzzNew(f *testing.F) {
	const layers = 4
	for _, tt := range declineTests {
		f.Add([]byte(tt.config), []byte(nil), uint8(2))
	}
	for _, draft := range []string{dflashDraft("DFlash2DraftModel", 8), dflashDraft("DFlash2DraftModel", 6), dflashDraft("UnknownDraftModel", 8)} {
		f.Add([]byte(fmt.Sprintf(qwen35MoE, 1024)), []byte(draft), uint8(2))
	}
	for arch := range placement.LayerSplits() {
		config := fmt.Sprintf(`{"architectures":[%q],"num_hidden_layers":%d,"text_config":{"num_hidden_layers":%d},"llm_config":{"num_hidden_layers":%d}}`, arch, layers, layers, layers)
		f.Add([]byte(config), []byte(nil), uint8(2))
	}
	f.Fuzz(func(t *testing.T, config, draft []byte, ranks uint8) {
		size := 2 + int(ranks%7)
		for _, divides := range placement.Divides() {
			_ = divides(config, size)
			_ = divides(draft, size)
		}
		tensors := map[string]int64{"model.embed_tokens.weight": 1, "lm_head.weight": 1, "mtp.layers.0.w": 1, "draft.layers.0.w": 1, "draft.fc.weight": 1}
		for i := range layers {
			tensors[fmt.Sprintf("model.layers.%d.w", i)] = int64(i + 1)
		}
		source := placement.NewManifest(t, string(config), string(draft), tensors)
		for _, tensor := range []bool{false, true} {
			plan, err := placement.New(source, size, tensor)
			if err != nil {
				continue
			}
			if len(plan.Ends) != size {
				t.Fatalf("tensor %v: %d ranks' ends %v", tensor, size, plan.Ends)
			}
			for rank, end := range plan.Ends {
				switch {
				case plan.Tensor && end != plan.Ends[0]:
					t.Fatalf("tensor split ends %v differ", plan.Ends)
				case !plan.Tensor && rank > 0 && end <= plan.Ends[rank-1]:
					t.Fatalf("layer split ends %v leave a rank no layers", plan.Ends)
				}
				plan.RankBytes(source, rank)
			}
			if !plan.Tensor && (plan.Ends[0] < 1 || plan.Ends[size-1] != layers) {
				t.Fatalf("layer split ends %v, want ranks over all %d layers", plan.Ends, layers)
			}
		}
	})
}
