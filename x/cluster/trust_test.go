package cluster

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTrustStorePersistsAndRevokes(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cluster", "trusted_peers.json")
	store := NewTrustStore(path)
	fingerprint := sha256.Sum256([]byte("peer key"))
	value := hex.EncodeToString(fingerprint[:])
	if store.Trusted(value) {
		t.Fatal("peer trusted before grant")
	}
	if err := store.Grant("sha256:" + value); err != nil {
		t.Fatal(err)
	}
	if !NewTrustStore(path).Trusted(value) {
		t.Fatal("grant was not visible to a new process")
	}
	if err := store.Revoke(value); err != nil {
		t.Fatal(err)
	}
	if NewTrustStore(path).Trusted(value) {
		t.Fatal("revoked peer is still trusted")
	}
}

func TestUnusableTrustFileDeniesEveryGrantAndSaysSoOnce(t *testing.T) {
	const report = "cluster trust file is unusable"
	logs := captureLogs(t)
	path := filepath.Join(t.TempDir(), "trusted_peers.json")
	store := NewTrustStore(path)
	fingerprint := strings.Repeat("a", 64)
	reports := 0
	working := func(when string) {
		t.Helper()
		if err := os.RemoveAll(path); err != nil {
			t.Fatal(err)
		}
		if err := store.Grant(fingerprint); err != nil {
			t.Fatal(err)
		}
		if !store.Trusted(fingerprint) {
			t.Fatalf("%s: a usable trust file does not apply its grant", when)
		}
		if got := logs.count(report); got != reports {
			t.Fatalf("%s: a usable trust file was reported unusable", when)
		}
	}
	broken := func(when string, spoil func() error) {
		t.Helper()
		if err := spoil(); err != nil {
			t.Fatal(err)
		}
		reports++
		for range 3 {
			if store.Trusted(fingerprint) {
				t.Fatalf("%s: a grant applied from a trust file that cannot be used", when)
			}
		}
		if got := logs.count(report); got != reports {
			t.Fatalf("%s: reported %d times in all, want %d", when, got, reports)
		}
	}
	write := func(content string) func() error {
		return func() error { return os.WriteFile(path, []byte(content), 0o600) }
	}

	working("new file")
	broken("truncated", write(`["`+fingerprint+`"`))
	broken("entry that is not a fingerprint", write(`["`+fingerprint+`", "studio1"]`))
	broken("unreadable", func() error {
		if err := os.Remove(path); err != nil {
			return err
		}
		return os.Mkdir(path, 0o700)
	})
	working("repaired")
	broken("truncated again", write(`["`+fingerprint+`"`))
}
