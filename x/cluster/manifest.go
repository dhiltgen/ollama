package cluster

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"

	"github.com/ollama/ollama/manifest"
)

// ManifestDigest identifies a distributed model by the SHA-256 of the
// canonical form of its runnable manifest, which peers exchange. It returns
// the "sha256:" digest and the bytes it covers. For a manifest list this is
// the variant the host selected, not the list.
func ManifestDigest(m *manifest.Manifest) (string, []byte, error) {
	data, err := json.Marshal(m)
	if err != nil {
		return "", nil, err
	}
	return digestOf(data), data, nil
}

func digestOf(data []byte) string {
	return fmt.Sprintf("sha256:%x", sha256.Sum256(data))
}
