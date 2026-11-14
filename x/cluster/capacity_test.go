package cluster

import (
	"encoding/json"
	"net/http"
	"slices"
	"testing"
	"time"
)

// A peer reads its devices for a capacity answer only when the primary asks.
func TestPeerCapacityAsksForAReadingOnlyWhenTold(t *testing.T) {
	identity := testIdentity(t)
	var asked []string
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/capacity", func(w http.ResponseWriter, r *http.Request) {
		asked = append(asked, r.URL.RawQuery)
		capacity := Capacity{Free: 1}
		if r.URL.Query().Has("read") {
			capacity.Free = 2
		}
		_ = json.NewEncoder(w).Encode(capacity)
	})
	peer := fakePeer(t, identity, mux)
	peer.authenticated = time.Now()
	node := testNode(t, testTrust(t, identity), peer)

	for read, want := range map[bool]uint64{false: 1, true: 2} {
		got, err := node.PeerCapacity(identity.Fingerprint(), read)
		if err != nil {
			t.Fatal(err)
		}
		if got.Free != want {
			t.Errorf("capacity with read=%v = %d, want %d", read, got.Free, want)
		}
	}
	slices.Sort(asked)
	if !slices.Equal(asked, []string{"", "read"}) {
		t.Errorf("asked %q, want one plain request and one with read", asked)
	}
}
