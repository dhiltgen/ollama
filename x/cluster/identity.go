package cluster

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"errors"
	"fmt"
	"math/big"
	"os"
	"sync"
	"time"

	"golang.org/x/crypto/ssh"
)

// Identity uses the existing Ollama device key for authenticated peer TLS.
type Identity struct {
	key         ed25519.PrivateKey
	fingerprint string
	mu          sync.Mutex
	cached      tls.Certificate
}

func LoadIdentity(path string) (*Identity, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	raw, err := ssh.ParseRawPrivateKey(data)
	if err != nil {
		return nil, fmt.Errorf("parse device key: %w", err)
	}
	var key ed25519.PrivateKey
	switch value := raw.(type) {
	case ed25519.PrivateKey:
		key = value
	case *ed25519.PrivateKey:
		key = *value
	default:
		return nil, fmt.Errorf("device key is %T, want Ed25519", raw)
	}
	return newIdentity(key)
}

func newIdentity(key ed25519.PrivateKey) (*Identity, error) {
	if len(key) != ed25519.PrivateKeySize {
		return nil, errors.New("invalid Ed25519 private key")
	}
	return &Identity{key: key, fingerprint: keyFingerprint(key.Public().(ed25519.PublicKey))}, nil
}

// keyFingerprint is the form in which a device key is pinned and trusted.
func keyFingerprint(public ed25519.PublicKey) string {
	digest := sha256.Sum256(public)
	return hex.EncodeToString(digest[:])
}

// publicKeyFingerprint fingerprints a device's public key as its
// id_ed25519.pub holds it.
func publicKeyFingerprint(line string) (string, error) {
	key, _, _, _, err := ssh.ParseAuthorizedKey([]byte(line))
	if err != nil {
		return "", err
	}
	crypto, ok := key.(ssh.CryptoPublicKey)
	if !ok {
		return "", errors.New("not an Ed25519 public key")
	}
	public, ok := crypto.CryptoPublicKey().(ed25519.PublicKey)
	if !ok {
		return "", errors.New("not an Ed25519 public key")
	}
	return keyFingerprint(public), nil
}

func (identity *Identity) Fingerprint() string { return identity.fingerprint }

// certificate rotates the short-lived self-signed certificate while keeping
// the device's public-key identity stable across Ollama restarts.
func (identity *Identity) certificate() (tls.Certificate, error) {
	identity.mu.Lock()
	defer identity.mu.Unlock()
	if identity.cached.Leaf != nil && time.Until(identity.cached.Leaf.NotAfter) > time.Hour {
		return identity.cached, nil
	}
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 128))
	if err != nil {
		return tls.Certificate{}, err
	}
	now := time.Now()
	template := &x509.Certificate{
		SerialNumber: serial,
		NotBefore:    now.Add(-time.Minute),
		NotAfter:     now.Add(24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	raw, err := x509.CreateCertificate(rand.Reader, template, template, identity.key.Public(), identity.key)
	if err != nil {
		return tls.Certificate{}, err
	}
	leaf, err := x509.ParseCertificate(raw)
	if err != nil {
		return tls.Certificate{}, err
	}
	identity.cached = tls.Certificate{Certificate: [][]byte{raw}, PrivateKey: identity.key, Leaf: leaf}
	return identity.cached, nil
}

func peerFingerprint(state tls.ConnectionState) (string, error) {
	if len(state.PeerCertificates) != 1 {
		return "", errors.New("expected one peer certificate")
	}
	cert := state.PeerCertificates[0]
	public, ok := cert.PublicKey.(ed25519.PublicKey)
	if !ok {
		return "", errors.New("peer certificate is not Ed25519")
	}
	if err := cert.CheckSignature(cert.SignatureAlgorithm, cert.RawTBSCertificate, cert.Signature); err != nil {
		return "", fmt.Errorf("peer certificate signature: %w", err)
	}
	// The validity window is not checked: the pinned key is the identity, and
	// clock skew between two devices must not break a trusted pair.
	return keyFingerprint(public), nil
}
