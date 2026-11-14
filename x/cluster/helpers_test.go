package cluster

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/tls"
	"encoding/json"
	"log"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	testBoot = "3333333333333333"
	testWait = 10 * time.Second
)

func testIdentity(t *testing.T) *Identity {
	t.Helper()
	_, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	identity, err := newIdentity(key)
	if err != nil {
		t.Fatal(err)
	}
	return identity
}

func testSpec() RankSpec {
	return RankSpec{
		RunID: "run-1", ModelDigest: "sha256:model", SplitVersion: SplitVersion,
		Backend: BackendMLX, WorldSize: 2, Rank: 1, ContextLength: 4096,
	}
}

func testTrust(t *testing.T, peers ...*Identity) *TrustStore {
	t.Helper()
	trust := NewTrustStore(filepath.Join(t.TempDir(), "trusted_peers.json"))
	for _, peer := range peers {
		if err := trust.Grant(peer.Fingerprint()); err != nil {
			t.Fatal(err)
		}
	}
	return trust
}

// testNode is a node that was never started: no listener, discovery, or retry loop.
func testNode(t *testing.T, trust *TrustStore, peers ...*sighting) *Node {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	node := &Node{
		identity: testIdentity(t), trust: trust, ctx: ctx, cancel: cancel,
		peers: make(map[string]*sighting), kick: make(chan struct{}, 1),
	}
	for _, peer := range peers {
		node.peers[peer.key()] = peer
	}
	return node
}

func waitFor[T any](t *testing.T, what string, done <-chan T) T {
	t.Helper()
	select {
	case value := <-done:
		return value
	case <-time.After(testWait):
		t.Fatalf("timed out waiting for %s", what)
		panic("unreachable")
	}
}

func loopbackDevice(t *testing.T) string {
	t.Helper()
	interfaces, err := net.Interfaces()
	if err != nil {
		t.Fatal(err)
	}
	for _, iface := range interfaces {
		if iface.Flags&net.FlagLoopback != 0 && iface.Flags&net.FlagUp != 0 {
			return iface.Name
		}
	}
	t.Skip("no loopback interface is up")
	return ""
}

func loopbackSighting(t *testing.T, identity *Identity, port int) *sighting {
	t.Helper()
	loopback := netip.MustParseAddr("127.0.0.1")
	return &sighting{
		fingerprint: identity.Fingerprint(), link: Link{Interface: loopbackDevice(t), Transport: TransportRing},
		local: loopback, remote: loopback, port: port, bootID: testBoot, seen: time.Now(),
	}
}

func requireSocketBinding(t *testing.T) {
	t.Helper()
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		t.Skipf("private-link socket binding is not supported on %s", runtime.GOOS)
	}
}

// fakePeer serves handler over mutual TLS as identity and returns the
// unauthenticated loopback sighting that reaches it.
func fakePeer(t *testing.T, identity *Identity, handler http.Handler) *sighting {
	t.Helper()
	requireSocketBinding(t)
	certificate, err := identity.certificate()
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewUnstartedServer(handler)
	server.TLS = &tls.Config{Certificates: []tls.Certificate{certificate}, ClientAuth: tls.RequireAnyClientCert}
	server.StartTLS()
	t.Cleanup(server.Close)
	return loopbackSighting(t, identity, server.Listener.Addr().(*net.TCPAddr).Port)
}

// closedPort is a loopback port that refuses connections.
func closedPort(t *testing.T) int {
	t.Helper()
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := listener.Addr().(*net.TCPAddr).Port
	if err := listener.Close(); err != nil {
		t.Fatal(err)
	}
	return port
}

// deadPeer is a loopback sighting whose port refuses connections.
func deadPeer(t *testing.T, identity *Identity) *sighting {
	t.Helper()
	requireSocketBinding(t)
	return loopbackSighting(t, identity, closedPort(t))
}

func helloHandler(identity *Identity) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(hello{protocolVersion, identity.Fingerprint(), testBoot, TransportRing, "", "peer"})
	}
}

type logCapture struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (capture *logCapture) Write(p []byte) (int, error) {
	capture.mu.Lock()
	defer capture.mu.Unlock()
	return capture.buf.Write(p)
}

func (capture *logCapture) count(text string) int {
	capture.mu.Lock()
	defer capture.mu.Unlock()
	return strings.Count(capture.buf.String(), text)
}

func captureLogs(t *testing.T) *logCapture {
	t.Helper()
	capture := &logCapture{}
	previous, output, flags := slog.Default(), log.Writer(), log.Flags()
	slog.SetDefault(slog.New(slog.NewTextHandler(capture, nil)))
	t.Cleanup(func() {
		slog.SetDefault(previous)
		// slog.SetDefault pointed the log package at the capture as well.
		log.SetOutput(output)
		log.SetFlags(flags)
	})
	return capture
}
