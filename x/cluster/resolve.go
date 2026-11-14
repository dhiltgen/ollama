package cluster

import (
	"errors"
	"fmt"
	"slices"
	"strings"
)

// RunStatus is one distributed run this daemon takes part in, as the primary
// (rank 0, which serves requests) or as a secondary rank.
type RunStatus struct {
	RunID string `json:"run_id"`
	Model string `json:"model"`
	// ModelDigest is the model's ID as the primary lists it.
	ModelDigest string `json:"model_digest,omitempty"`
	Role        string `json:"role"`
	// Rank is this device's rank in the run.
	Rank      int          `json:"rank"`
	Transport string       `json:"transport"`
	Ranks     []RankMember `json:"ranks"`
}

// TrustRequest names the peer to trust or revoke: its public key, a hostname,
// a device key, or a key prefix of at least six hex characters.
type TrustRequest struct {
	Peer string `json:"peer"`
}

// TrustResult is the peer a trust request resolved to.
type TrustResult struct {
	Hostname    string `json:"hostname,omitempty"`
	Fingerprint string `json:"fingerprint"`
}

const (
	RolePrimary   = "primary"
	RoleSecondary = "secondary"
)

// RankMember is one participant of a run, in rank order.
type RankMember struct {
	Rank        int    `json:"rank"`
	Hostname    string `json:"hostname"`
	Fingerprint string `json:"fingerprint"`
}

// Primary is the rank-0 member, which owns the run and serves its requests.
func (run RunStatus) Primary() RankMember {
	for _, member := range run.Ranks {
		if member.Rank == 0 {
			return member
		}
	}
	return RankMember{}
}

// Label names a peer for display: its hostname with a short key, or the
// short key alone when the name is unknown.
func Label(hostname, fingerprint string) string {
	if hostname == "" || fingerprint == "" {
		return hostname + ShortFingerprint(fingerprint)
	}
	return hostname + " (" + ShortFingerprint(fingerprint) + ")"
}

// PeerName names a peer where its key is shown elsewhere or not needed: its
// hostname, or the short key when the name is unknown.
func PeerName(hostname, fingerprint string) string {
	if hostname != "" {
		return hostname
	}
	return ShortFingerprint(fingerprint)
}

// ResolvePeer finds the one device key a user means by query: the device's
// public key (its id_ed25519.pub), a full fingerprint, a peer hostname, or a
// fingerprint prefix of at least six hex characters. Candidates are the
// discovered peers plus known keys (for example the trust store), so a peer
// that is offline can still be named by prefix.
func ResolvePeer(peers []PeerStatus, known []string, query string) (fingerprint, hostname string, err error) {
	full, err := publicKeyFingerprint(query)
	if err != nil {
		full, err = normalizeFingerprint(query)
	}
	if err == nil {
		for _, peer := range peers {
			if peer.Fingerprint == full {
				return full, peer.Hostname, nil
			}
		}
		return full, "", nil
	}
	query = strings.ToLower(strings.TrimSpace(query))
	if query == "" {
		return "", "", errors.New("name a peer by hostname or device key")
	}
	names := map[string]string{}
	for _, peer := range peers {
		if strings.EqualFold(peer.Hostname, query) {
			names[peer.Fingerprint] = peer.Hostname
		}
	}
	// A claimed hostname does not shadow the key prefix it spells.
	if len(query) >= 6 {
		for _, peer := range peers {
			if strings.HasPrefix(peer.Fingerprint, query) {
				names[peer.Fingerprint] = peer.Hostname
			}
		}
		for _, key := range known {
			if strings.HasPrefix(key, query) {
				if _, ok := names[key]; !ok {
					names[key] = ""
				}
			}
		}
	}
	switch len(names) {
	case 0:
		return "", "", fmt.Errorf("no discovered peer is named %q", query)
	case 1:
		for key, name := range names {
			return key, name, nil
		}
	}
	matches := make([]string, 0, len(names))
	for key, name := range names {
		matches = append(matches, Label(name, key))
	}
	slices.Sort(matches)
	return "", "", fmt.Errorf("%q matches several peers (%s); use a longer device key", query, strings.Join(matches, ", "))
}
