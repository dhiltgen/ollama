package cache

import (
	"fmt"
	"log/slog"
	"strings"
	"sync"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/mlx/quant"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// kvTypes maps OLLAMA_KV_CACHE_TYPE names onto mlx/quant canonical types. An
// empty canonical type stores keys and values 16-bit.
var kvTypes = map[string]string{
	"":      "",
	"f16":   "",
	"fp16":  "",
	"bf16":  "",
	"q8_0":  "int8",
	"q4_0":  "int4",
	"mxfp8": "mxfp8",
	"mxfp4": "mxfp4",
	"nvfp4": "nvfp4",
}

// parseKVCacheType maps an OLLAMA_KV_CACHE_TYPE value onto the KV storage
// quantization. Empty and 16-bit names return the zero value, which stores
// unquantized; an unrecognized name returns an error.
func parseKVCacheType(s string) (nn.KVQuantization, error) {
	name, ok := kvTypes[strings.ToLower(strings.TrimSpace(s))]
	if !ok {
		return nn.KVQuantization{}, fmt.Errorf("unrecognized kv cache type %q", s)
	}
	if name == "" {
		return nn.KVQuantization{}, nil
	}
	groupSize, bits, mode := quant.Params(name)
	return nn.KVQuantization{Mode: mode, GroupSize: groupSize, Bits: bits}, nil
}

// defaultKVQuantization is the process-wide KV storage quantization. New caches
// take it before their first write.
var defaultKVQuantization = sync.OnceValue(func() nn.KVQuantization {
	value := envconfig.KvCacheType()
	q, err := parseKVCacheType(value)
	if err != nil {
		slog.Warn("kv cache: storing keys and values 16-bit", "error", err)
		return nn.KVQuantization{}
	}
	if q.Enabled() {
		slog.Info("kv cache: storing keys and values quantized",
			"type", strings.ToLower(strings.TrimSpace(value)), "mode", q.Mode, "group", q.GroupSize, "bits", q.Bits)
	}
	return q
})
