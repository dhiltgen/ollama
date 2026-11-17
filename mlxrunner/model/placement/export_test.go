package placement

import (
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
)

// LayerSplits exposes the registered architectures, and whether each places
// its input and output by use, to the external drift tests.
func LayerSplits() map[string]bool { return layerSplits }

// TensorSplits lists the architectures registered for tensor splits.
func TensorSplits() []string { return slices.Collect(maps.Keys(tensorSplits)) }

// Divides lists every registered check that a model's config cuts into shares.
func Divides() []func(config []byte, ranks int) error {
	return slices.Collect(maps.Values(tensorSplits))
}

// NewManifest returns a manifest whose config.json, and draft/config.json
// unless draft is empty, are blobs in the test's own model store, plus one
// tensor per name with the given size.
func NewManifest(t testing.TB, config, draft string, tensors map[string]int64) *manifest.Manifest {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	blob := func(content, mediaType string) manifest.Layer {
		layer, err := manifest.NewLayer(strings.NewReader(content), mediaType)
		if err != nil {
			t.Fatal(err)
		}
		return layer
	}
	source := &manifest.Manifest{Config: blob("{}", manifest.MediaTypeImageConfig)}
	add := func(name, content string) {
		layer := blob(content, manifest.MediaTypeImageJSON)
		layer.Name = name
		source.Layers = append(source.Layers, layer)
	}
	add("config.json", config)
	if draft != "" {
		add("draft/config.json", draft)
	}
	for name, size := range tensors {
		source.Layers = append(source.Layers, manifest.Layer{Name: name, MediaType: manifest.MediaTypeImageTensor, Size: size})
	}
	return source
}
