package cluster

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestRankRequestsRequireCurrentTrust(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	peer := testIdentity(t)
	certificate, err := peer.certificate()
	if err != nil {
		t.Fatal(err)
	}
	store := testTrust(t)
	node := &Node{trust: store}
	data, err := json.Marshal(testSpec())
	if err != nil {
		t.Fatal(err)
	}
	spec := string(data)
	request := func(body string) *http.Request {
		r := httptest.NewRequest(http.MethodPost, "/v1/ranks/prepare", strings.NewReader(body))
		r.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{certificate.Leaf}}
		return r
	}
	prepare := func(body string) int {
		w := httptest.NewRecorder()
		node.handleRankPrepare(w, request(body))
		return w.Code
	}
	if got := prepare(spec); got != http.StatusForbidden {
		t.Fatalf("untrusted prepare = %d, want 403", got)
	}
	if err := store.Grant(peer.Fingerprint()); err != nil {
		t.Fatal(err)
	}
	if got := prepare(spec); got != http.StatusNoContent {
		t.Fatalf("trusted prepare = %d, want 204", got)
	}
	if got := prepare(spec); got != http.StatusNoContent {
		t.Fatalf("duplicate prepare = %d, want 204", got)
	}
	if got := prepare(spec + `{}`); got != http.StatusBadRequest {
		t.Fatalf("trailing JSON = %d, want 400", got)
	}
	if err := store.Revoke(peer.Fingerprint()); err != nil {
		t.Fatal(err)
	}
	if got := prepare(spec); got != http.StatusForbidden {
		t.Fatalf("prepare after revocation = %d, want 403", got)
	}
	w := httptest.NewRecorder()
	node.handleRankAbort(w, request(`{"run_id":"run-1"}`))
	if w.Code != http.StatusForbidden {
		t.Fatalf("abort after revocation = %d, want 403", w.Code)
	}
}

func TestRankPrepareRefusesAnotherSplitVersion(t *testing.T) {
	peer := testIdentity(t)
	certificate, err := peer.certificate()
	if err != nil {
		t.Fatal(err)
	}
	node := &Node{trust: testTrust(t, peer)}
	for _, version := range []int{SplitVersion - 1, SplitVersion + 1} {
		spec := testSpec()
		spec.SplitVersion = version
		data, err := json.Marshal(spec)
		if err != nil {
			t.Fatal(err)
		}
		r := httptest.NewRequest(http.MethodPost, "/v1/ranks/prepare", bytes.NewReader(data))
		r.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{certificate.Leaf}}
		w := httptest.NewRecorder()
		node.handleRankPrepare(w, r)
		want := fmt.Sprintf("split version %d does not match this device's version %d", version, SplitVersion)
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), want) {
			t.Errorf("prepare with split version %d = %d %q, want 400 with %q", version, w.Code, w.Body.String(), want)
		}
	}
	if len(node.ranks.runs) != 0 {
		t.Errorf("a refused prepare left %d ranks reserved", len(node.ranks.runs))
	}
}
