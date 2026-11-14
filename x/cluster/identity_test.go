package cluster

import (
	"crypto"
	"crypto/ecdsa"
	"crypto/ed25519"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/crypto/ssh"
)

// The device key is the one "ollama serve" writes on its first start.
func TestLoadIdentityReadsTheDeviceKey(t *testing.T) {
	write := func(key crypto.PrivateKey) string {
		t.Helper()
		block, err := ssh.MarshalPrivateKey(key, "")
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "id_ed25519")
		if err := os.WriteFile(path, pem.EncodeToMemory(block), 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}

	public, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	identity, err := LoadIdentity(write(private))
	if err != nil {
		t.Fatal(err)
	}
	if identity.Fingerprint() != keyFingerprint(public) {
		t.Errorf("loaded key %s, want %s", identity.Fingerprint(), keyFingerprint(public))
	}

	other, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LoadIdentity(write(other)); err == nil || !strings.Contains(err.Error(), "want Ed25519") {
		t.Errorf("an ECDSA key: %v, want it refused as not Ed25519", err)
	}
	garbled := filepath.Join(t.TempDir(), "id_ed25519")
	if err := os.WriteFile(garbled, []byte("not a key"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadIdentity(garbled); err == nil || !strings.Contains(err.Error(), "parse device key") {
		t.Errorf("a garbled key: %v, want a parse error", err)
	}
	if _, err := LoadIdentity(filepath.Join(t.TempDir(), "id_ed25519")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("a missing key: %v, want %v", err, os.ErrNotExist)
	}
}

// deviceCertificate certifies public with signer's signature for the window
// from..until.
func deviceCertificate(t *testing.T, public crypto.PublicKey, signer crypto.Signer, from, until time.Time) *x509.Certificate {
	t.Helper()
	template := &x509.Certificate{SerialNumber: big.NewInt(1), NotBefore: from, NotAfter: until}
	raw, err := x509.CreateCertificate(rand.Reader, template, template, public, signer)
	if err != nil {
		t.Fatal(err)
	}
	certificate, err := x509.ParseCertificate(raw)
	if err != nil {
		t.Fatal(err)
	}
	return certificate
}

func presenting(certificates ...*x509.Certificate) tls.ConnectionState {
	return tls.ConnectionState{PeerCertificates: certificates}
}

func TestIdentityCertificateProvesDeviceKey(t *testing.T) {
	identity := testIdentity(t)
	cert, err := identity.certificate()
	if err != nil {
		t.Fatal(err)
	}
	fingerprint, err := peerFingerprint(presenting(cert.Leaf))
	if err != nil {
		t.Fatal(err)
	}
	if fingerprint != identity.Fingerprint() {
		t.Fatalf("certificate fingerprint %s differs from identity %s", fingerprint, identity.Fingerprint())
	}
}

func TestPeerTLSRequiresMatchingTrustedDeviceKey(t *testing.T) {
	identity := testIdentity(t)
	certificate, err := identity.certificate()
	if err != nil {
		t.Fatal(err)
	}
	store := testTrust(t)
	node := &Node{trust: store}
	state := presenting(certificate.Leaf)
	if err := node.verifyConnection(identity.Fingerprint())(state); err == nil {
		t.Fatal("untrusted device key was accepted")
	}
	if err := store.Grant(identity.Fingerprint()); err != nil {
		t.Fatal(err)
	}
	if err := node.verifyConnection("wrong discovery key")(state); err == nil {
		t.Fatal("discovery identity mismatch was accepted")
	}
	if err := node.verifyConnection(identity.Fingerprint())(state); err != nil {
		t.Fatalf("trusted device key was rejected: %v", err)
	}
	if err := store.Revoke(identity.Fingerprint()); err != nil {
		t.Fatal(err)
	}
	if err := node.verifyConnection(identity.Fingerprint())(state); err == nil {
		t.Fatal("revoked device key was accepted")
	}
}

func TestPeerFingerprintRefusesUnprovenKeys(t *testing.T) {
	identity, other := testIdentity(t), testIdentity(t)
	from, until := time.Now().Add(-time.Hour), time.Now().Add(time.Hour)
	own := deviceCertificate(t, identity.key.Public(), identity.key, from, until)
	if got, err := peerFingerprint(presenting(own)); err != nil || got != identity.Fingerprint() {
		t.Fatalf("a self-signed device certificate = %s, %v; want %s", got, err, identity.Fingerprint())
	}
	curve, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	for name, state := range map[string]tls.ConnectionState{
		"no certificate":        presenting(),
		"the same one twice":    presenting(own, own),
		"a chain":               presenting(own, deviceCertificate(t, other.key.Public(), other.key, from, until)),
		"not Ed25519":           presenting(deviceCertificate(t, curve.Public(), curve, from, until)),
		"signed by another key": presenting(deviceCertificate(t, identity.key.Public(), other.key, from, until)),
	} {
		if got, err := peerFingerprint(state); err == nil {
			t.Errorf("%s: accepted as %s", name, got)
		}
	}
}

func TestPinnedKeyIsAcceptedOutsideItsCertificateWindow(t *testing.T) {
	identity, other := testIdentity(t), testIdentity(t)
	node := testNode(t, testTrust(t, identity, other))
	now := time.Now()
	for _, tt := range []struct {
		name        string
		from, until time.Time
	}{
		{"expired", now.Add(-48 * time.Hour), now.Add(-24 * time.Hour)},
		{"not yet valid", now.Add(24 * time.Hour), now.Add(48 * time.Hour)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			pinned := presenting(deviceCertificate(t, identity.key.Public(), identity.key, tt.from, tt.until))
			if got, err := peerFingerprint(pinned); err != nil || got != identity.Fingerprint() {
				t.Fatalf("fingerprint = %s, %v; want %s", got, err, identity.Fingerprint())
			}
			if err := node.verifyConnection(identity.Fingerprint())(pinned); err != nil {
				t.Fatalf("the pinned key was refused: %v", err)
			}
			if err := node.verifyConnection(identity.Fingerprint())(presenting(deviceCertificate(t, other.key.Public(), other.key, tt.from, tt.until))); err == nil {
				t.Fatal("another trusted device's key was accepted in place of the pinned one")
			}
			if err := node.verifyConnection(identity.Fingerprint())(presenting(deviceCertificate(t, identity.key.Public(), other.key, tt.from, tt.until))); err == nil {
				t.Fatal("a certificate naming the pinned key without its signature was accepted")
			}
		})
	}
}

// A device whose clock runs a day ahead issues certificates that are not yet
// valid anywhere else.
func TestTrustedPairAuthenticatesAcrossClockSkew(t *testing.T) {
	requireSocketBinding(t)
	serving, calling := testNode(t, testTrust(t)), testNode(t, testTrust(t))
	ahead := time.Now().Add(24 * time.Hour)
	for _, pair := range [][2]*Node{{serving, calling}, {calling, serving}} {
		node, peer := pair[0], pair[1]
		if err := node.trust.Grant(peer.identity.Fingerprint()); err != nil {
			t.Fatal(err)
		}
		certificate := deviceCertificate(t, node.identity.key.Public(), node.identity.key, ahead, ahead.Add(24*time.Hour))
		node.identity.cached = tls.Certificate{Certificate: [][]byte{certificate.Raw}, PrivateKey: node.identity.key, Leaf: certificate}
	}
	serving.bootID = testBoot
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := serving.peerServer(Link{Interface: loopbackDevice(t), Transport: TransportRing})
	served := make(chan error, 1)
	go func() { served <- server.Serve(serving.peerListener(listener)) }()
	t.Cleanup(func() {
		server.Close()
		waitFor(t, "the peer server to stop", served)
	})

	peer := loopbackSighting(t, serving.identity, listener.Addr().(*net.TCPAddr).Port)
	if _, answered, err := calling.contact(peer); err != nil {
		t.Fatalf("a trusted pair whose clocks disagree could not authenticate (answered=%v): %v", answered, err)
	}
	for _, node := range []*Node{serving, calling} {
		certificate, err := node.identity.certificate()
		if err != nil || !certificate.Leaf.NotBefore.After(time.Now()) {
			t.Fatalf("the handshake did not use the skewed certificate: %v", err)
		}
	}
}
