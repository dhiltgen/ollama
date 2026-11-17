package placement_test

import (
	"testing"

	"github.com/ollama/ollama/mlxrunner/model"
	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
	"github.com/ollama/ollama/mlxrunner/model/placement"
)

// A splittable name that matches no registered model would let a split plan a
// model its runners cannot load.
func TestSplittableArchitecturesAreRegistered(t *testing.T) {
	for arch := range placement.LayerSplits() {
		if !model.SupportsArchitecture(arch) {
			t.Errorf("splittable architecture %q is not registered", arch)
		}
	}
}
