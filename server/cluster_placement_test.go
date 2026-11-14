package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// splitManifest returns a manifest whose config.json blob is in the test's
// model store, plus one tensor per name with the given sizes.
func splitManifest(t *testing.T, config string, tensors map[string]int64) []byte {
	t.Helper()
	store := t.TempDir()
	t.Setenv("OLLAMA_MODELS", store)
	sum := sha256.Sum256([]byte(config))
	if err := os.MkdirAll(filepath.Join(store, "blobs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(store, "blobs", "sha256-"+hex.EncodeToString(sum[:])), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}
	source := manifest.Manifest{Layers: []manifest.Layer{{
		Name: "config.json", MediaType: "application/vnd.ollama.image.json",
		Digest: "sha256:" + hex.EncodeToString(sum[:]), Size: int64(len(config)),
	}}}
	for name, size := range tensors {
		source.Layers = append(source.Layers, manifest.Layer{Name: name, MediaType: manifest.MediaTypeImageTensor, Size: size})
	}
	data, err := json.Marshal(source)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestRankTensorsSplitsDecoderLayersOfEachLayout(t *testing.T) {
	tests := []struct {
		name, config, layers string
		shared               []string // loaded on both ranks
		draft                string   // a draft's tensor, last rank only
	}{
		{
			// The vision tower loads on the first stage only (placement's own tests).
			"gemma4", `{"architectures":["Gemma4ForConditionalGeneration"],"text_config":{"num_hidden_layers":4}}`,
			"model.language_model.layers.",
			[]string{"model.language_model.embed_tokens.weight"},
			"draft.model.layers.0.weight",
		},
		{
			"qwen3_5", `{"architectures":["Qwen3_5MoeForConditionalGeneration"],"text_config":{"num_hidden_layers":4}}`,
			"model.language_model.layers.",
			// The model's own draft head drafts on the leader alone.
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
			data := splitManifest(t, tt.config, tensors)
			first, _, err := rankTensors(data, 0, 2)
			if err != nil {
				t.Fatal(err)
			}
			second, _, err := rankTensors(data, 1, 2)
			if err != nil {
				t.Fatal(err)
			}
			if !first(tt.layers+"1.w") || first(tt.layers+"2.w") || second(tt.layers+"1.w") || !second(tt.layers+"2.w") {
				t.Error("decoder layers 0-1 and 2-3 did not go to ranks 0 and 1")
			}
			for _, name := range tt.shared {
				if !first(name) || !second(name) {
					t.Errorf("%s is not loaded on both ranks", name)
				}
			}
			if tt.draft != "" && (first(tt.draft) || !second(tt.draft)) {
				t.Errorf("%s is not loaded on the last rank alone", tt.draft)
			}
		})
	}
}

func TestRankTensorsRefusesModelsThatCannotSplit(t *testing.T) {
	tests := []struct{ name, config string }{
		{"no layer split support", `{"architectures":["LlamaForCausalLM"],"num_hidden_layers":2}`},
		{"cross-layer KV sharing", `{"architectures":["Gemma4ForConditionalGeneration"],"text_config":{"num_hidden_layers":2,"num_kv_shared_layers":1}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data := splitManifest(t, tt.config, map[string]int64{"model.layers.0.w": 1, "model.layers.1.w": 1})
			if _, _, err := rankTensors(data, 0, 2); err == nil {
				t.Fatal("rankTensors accepted a model that cannot split")
			}
		})
	}
}

func TestRankDetailsComeFromTheSourceConfig(t *testing.T) {
	store := t.TempDir()
	t.Setenv("OLLAMA_MODELS", store)
	config := `{"model_format":"safetensors","model_family":"gemma4","model_families":["gemma4"],"model_type":"31.3B","file_type":"nvfp4","capabilities":["completion"]}`
	sum := sha256.Sum256([]byte(config))
	digest := "sha256:" + hex.EncodeToString(sum[:])
	source := manifest.Manifest{Config: manifest.Layer{Digest: digest}}

	if got := rankDetails(source); !reflect.DeepEqual(got, model.ConfigV2{}) {
		t.Errorf("details without the config blob = %+v, want none", got)
	}

	if err := os.MkdirAll(filepath.Join(store, "blobs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(store, "blobs", "sha256-"+hex.EncodeToString(sum[:])), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}
	want := model.ConfigV2{ModelFormat: "safetensors", ModelFamily: "gemma4", ModelFamilies: []string{"gemma4"}, ModelType: "31.3B", FileType: "nvfp4"}
	if got := rankDetails(source); !reflect.DeepEqual(got, want) {
		t.Errorf("details = %+v, want %+v", got, want)
	}
}
