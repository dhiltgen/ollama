package cluster

import (
	"encoding/json"
	"fmt"
	"net/http"
)

// Capacity is how much model memory a peer could give a new rank: Free now,
// plus Reclaimable from idle models its scheduler would evict to make room.
type Capacity struct {
	Free        uint64 `json:"free"`
	Reclaimable uint64 `json:"reclaimable"`
	// Devices is the GPUs behind those numbers, for status.
	Devices []Device `json:"devices,omitempty"`
}

// Device is one GPU a device discovered.
type Device struct {
	Library     string `json:"library"`
	Description string `json:"description"`
	Total       uint64 `json:"total"`
	Free        uint64 `json:"free"`
}

// Fits reports whether a rank needing bytes fits, evicting idle models if
// needed.
func (c Capacity) Fits(bytes uint64) bool { return bytes <= c.Free+c.Reclaimable }

func (node *Node) handleCapacity(w http.ResponseWriter, request *http.Request) {
	if _, ok := node.requestPeer(w, request); !ok {
		return
	}
	if node.rankHost == nil {
		http.Error(w, "rank runner unavailable", http.StatusServiceUnavailable)
		return
	}
	capacity, err := node.rankHost.Capacity(request.URL.Query().Has("read"))
	if err != nil {
		http.Error(w, err.Error(), http.StatusServiceUnavailable)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(capacity)
}

// PeerCapacity asks an authenticated peer how much memory a rank could use.
// The peer answers from its scheduler's estimate; with read it reads its
// devices first.
func (node *Node) PeerCapacity(fingerprint string, read bool) (Capacity, error) {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return Capacity{}, err
	}
	path := "/v1/capacity"
	if read {
		path += "?read"
	}
	body, status, err := node.call(peer, http.MethodGet, path, nil)
	if err != nil {
		return Capacity{}, err
	}
	if status != http.StatusOK {
		return Capacity{}, fmt.Errorf("peer capacity returned HTTP %d: %s", status, body)
	}
	var capacity Capacity
	if err := json.Unmarshal(body, &capacity); err != nil {
		return Capacity{}, err
	}
	return capacity, nil
}
