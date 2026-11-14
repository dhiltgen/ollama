package cluster

import (
	"os"
	"path/filepath"
)

func KeyPath() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".ollama", "id_ed25519"), nil
}

func TrustPath() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".ollama", "cluster", "trusted_peers.json"), nil
}
