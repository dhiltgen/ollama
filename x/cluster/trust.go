package cluster

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
)

// TrustStore holds the peers this device trusts. Reading it at each connection
// attempt lets an Ollama CLI process grant or revoke a peer without restarting
// serve.
type TrustStore struct {
	path string
	mu   sync.Mutex
	// failure is the read error last reported by Trusted.
	failure string
}

func NewTrustStore(path string) *TrustStore { return &TrustStore{path: path} }

// trusted reports whether this device has granted the peer's key trust.
func (node *Node) trusted(fingerprint string) bool {
	return node.trust.Trusted(fingerprint)
}

func normalizeFingerprint(value string) (string, error) {
	value = strings.TrimPrefix(strings.ToLower(strings.TrimSpace(value)), "sha256:")
	decoded, err := hex.DecodeString(value)
	if err != nil || len(decoded) != sha256.Size {
		return "", errors.New("peer fingerprint must be a 64-character SHA-256 hex string")
	}
	return value, nil
}

func (store *TrustStore) read() ([]string, error) {
	data, err := os.ReadFile(store.path)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var fingerprints []string
	if err := json.Unmarshal(data, &fingerprints); err != nil {
		return nil, fmt.Errorf("parse cluster trust file: %w", err)
	}
	for i, fingerprint := range fingerprints {
		value, err := normalizeFingerprint(fingerprint)
		if err != nil {
			return nil, fmt.Errorf("cluster trust file entry %d: %w", i, err)
		}
		fingerprints[i] = value
	}
	return fingerprints, nil
}

func (store *TrustStore) Trusted(fingerprint string) bool {
	store.mu.Lock()
	defer store.mu.Unlock()
	grants, err := store.read()
	// An unusable file denies every grant, so say why, once per failure.
	failure := ""
	if err != nil {
		failure = err.Error()
		if failure != store.failure {
			slog.Error("cluster trust file is unusable; no manual grant applies until it is fixed", "path", store.path, "error", err)
		}
	}
	store.failure = failure
	return slices.Contains(grants, fingerprint)
}

func (store *TrustStore) Grants() ([]string, error) {
	store.mu.Lock()
	defer store.mu.Unlock()
	return store.read()
}

func (store *TrustStore) Grant(fingerprint string) error {
	return store.update(fingerprint, true)
}

func (store *TrustStore) Revoke(fingerprint string) error {
	return store.update(fingerprint, false)
}

func (store *TrustStore) update(fingerprint string, add bool) error {
	value, err := normalizeFingerprint(fingerprint)
	if err != nil {
		return err
	}
	store.mu.Lock()
	defer store.mu.Unlock()
	grants, err := store.read()
	if err != nil {
		return err
	}
	set := make(map[string]bool, len(grants)+1)
	for _, grant := range grants {
		set[grant] = true
	}
	if add {
		set[value] = true
	} else {
		delete(set, value)
	}
	grants = grants[:0]
	for grant := range set {
		grants = append(grants, grant)
	}
	sort.Strings(grants)
	data, err := json.MarshalIndent(grants, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(store.path), 0o700); err != nil {
		return err
	}
	file, err := os.CreateTemp(filepath.Dir(store.path), ".trusted-peers-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	if err := file.Chmod(0o600); err != nil {
		file.Close()
		return err
	}
	if _, err := file.Write(append(data, '\n')); err != nil {
		file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	return os.Rename(file.Name(), store.path)
}
