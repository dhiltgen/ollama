package cluster

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"time"
)

func (node *Node) activePeer(fingerprint string) (*sighting, error) {
	now := time.Now()
	node.mu.Lock()
	keys := make([]string, 0, len(node.peers))
	for key, peer := range node.peers {
		if peer.fingerprint == fingerprint && peer.live(now) {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)
	var peer *sighting
	if len(keys) > 0 {
		copy := *node.peers[keys[0]]
		peer = &copy
	}
	node.mu.Unlock()
	if peer == nil || !node.trusted(fingerprint) {
		return nil, errors.New("peer is not authenticated")
	}
	return peer, nil
}

// PreparePeer reserves a rank of a run on a peer for RankLease, or extends
// that reservation. While it lasts the peer serves this device the model's
// manifest and the rank's blobs, and accepts the rank's start.
func (node *Node) PreparePeer(fingerprint string, spec RankSpec) error {
	if err := spec.validate(); err != nil {
		return err
	}
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return err
	}
	payload, err := json.Marshal(spec)
	if err != nil {
		return err
	}
	body, status, err := node.call(peer, http.MethodPost, "/v1/ranks/prepare", payload)
	if err != nil {
		return err
	}
	if status != http.StatusNoContent {
		return fmt.Errorf("peer rank prepare returned HTTP %d: %s", status, body)
	}
	return nil
}

// AbortPeer releases a prepared remote rank. Repeating an abort is safe.
func (node *Node) AbortPeer(fingerprint, runID string) error {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return err
	}
	payload, err := json.Marshal(struct {
		RunID string `json:"run_id"`
	}{runID})
	if err != nil {
		return err
	}
	body, status, err := node.call(peer, http.MethodPost, "/v1/ranks/abort", payload)
	if err != nil {
		return err
	}
	if status != http.StatusNoContent {
		return fmt.Errorf("peer rank abort returned HTTP %d: %s", status, body)
	}
	return nil
}

// RenewPeer extends a prepared or running rank's bounded lease. A coordinator
// calls this while it is copying blobs, loading, or serving requests.
func (node *Node) RenewPeer(fingerprint, runID string) error {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return err
	}
	payload, err := json.Marshal(struct {
		RunID string `json:"run_id"`
	}{runID})
	if err != nil {
		return err
	}
	body, status, err := node.call(peer, http.MethodPost, "/v1/ranks/renew", payload)
	if err != nil {
		return err
	}
	if status != http.StatusNoContent {
		return fmt.Errorf("peer rank renewal returned HTTP %d: %s", status, body)
	}
	return nil
}
