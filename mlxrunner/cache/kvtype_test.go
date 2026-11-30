package cache

import (
	"os"
	"testing"

	"github.com/ollama/ollama/mlxrunner/nn"
)

// TestMain keeps the suite's 16-bit assertions independent of the environment:
// new caches take their storage from OLLAMA_KV_CACHE_TYPE.
func TestMain(m *testing.M) {
	os.Unsetenv("OLLAMA_KV_CACHE_TYPE")
	os.Exit(m.Run())
}

func TestParseKVCacheType(t *testing.T) {
	for _, tt := range []struct {
		name    string
		value   string
		want    nn.KVQuantization
		wantErr bool
	}{
		{"empty", "", nn.KVQuantization{}, false},
		{"float16", "f16", nn.KVQuantization{}, false},
		{"float16 alias", "fp16", nn.KVQuantization{}, false},
		{"bfloat16", "bf16", nn.KVQuantization{}, false},
		{"padded upper", "  FP16 ", nn.KVQuantization{}, false},
		{"q8_0", "q8_0", nn.KVQuantization{Mode: "affine", GroupSize: 64, Bits: 8}, false},
		{"q8_0 upper", "Q8_0", nn.KVQuantization{Mode: "affine", GroupSize: 64, Bits: 8}, false},
		{"q4_0", "q4_0", nn.KVQuantization{Mode: "affine", GroupSize: 64, Bits: 4}, false},
		{"mxfp8", "mxfp8", nn.KVQuantization{Mode: "mxfp8", GroupSize: 32, Bits: 8}, false},
		{"mxfp4", "mxfp4", nn.KVQuantization{Mode: "mxfp4", GroupSize: 32, Bits: 4}, false},
		{"nvfp4", "nvfp4", nn.KVQuantization{Mode: "nvfp4", GroupSize: 16, Bits: 4}, false},
		{"unsupported block", "q5_0", nn.KVQuantization{}, true},
		{"garbage", "not-a-type", nn.KVQuantization{}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseKVCacheType(tt.value)
			if (err != nil) != tt.wantErr {
				t.Fatalf("parseKVCacheType(%q) error = %v, want error %t", tt.value, err, tt.wantErr)
			}
			if got != tt.want {
				t.Fatalf("parseKVCacheType(%q) = %+v, want %+v", tt.value, got, tt.want)
			}
		})
	}
}
