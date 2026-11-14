package cluster

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// RankHost is implemented by the daemon that owns the local GPU and runner.
// The peer service authenticates and bounds requests before dispatching them.
type RankHost interface {
	AllowedTensors(RankSpec, *manifest.Manifest) (func(string) bool, error)
	StartRank(context.Context, *Node, string, RankStart) error
	StopRank(owner, runID string)
	ReadyRank(owner, runID string) error
	RankMemory(owner, runID string) (total, vram uint64, err error)
	// UseRank holds the rank in use for one of its primary's requests until
	// release; gone closes if the rank's runner exits first.
	UseRank(ctx context.Context, owner, runID string) (gone <-chan struct{}, release func(), err error)
	CloseRanks()
	// Capacity reports memory a new rank could use on this device, from the
	// scheduler's estimate or, with read, a reading of the devices.
	Capacity(read bool) (Capacity, error)
}

// RankStart asks a peer to launch its rank and join rank 0's MLX group. For
// JACCL, HostIP:Port is rank 0's coordinator relay on this peer's link; for
// the TCP ring, Port is the port every rank listens on at its RingIPs entry.
// HostIP:ControlPort relays to the round control of rank 0, which leads.
type RankStart struct {
	Spec        RankSpec `json:"spec"`
	HostIP      string   `json:"host_ip"`
	Port        int      `json:"port"`
	ControlPort int      `json:"control_port"`
	// Parallel is the split's request slots, which every rank shares.
	Parallel  int    `json:"parallel"`
	Transport string `json:"transport"`
	// Devices[r][p] is rank r's RDMA device toward rank p (JACCL only).
	Devices [][]string `json:"devices,omitempty"`
	// RingIPs[r] is the address rank r listens on (TCP ring only).
	RingIPs []string `json:"ring_ips,omitempty"`
	// Model and ModelID are the primary's name and listed ID for the model,
	// and Members every rank in order, so each participant can show the run.
	Model   string       `json:"model"`
	ModelID string       `json:"model_id,omitempty"`
	Members []RankMember `json:"members"`
}

// RankRoute is the authenticated private path to one peer.
type RankRoute struct {
	Local      string
	Remote     string
	Interface  string
	Transport  string
	LocalRDMA  string
	RemoteRDMA string
}

// checkRankMembers verifies that the member list puts the requesting peer at
// rank 0 and this device at its own rank.
func checkRankMembers(start RankStart, owner, self string) error {
	if len(start.Members) != start.Spec.WorldSize || len(start.Model) > 256 || !model.ParseName(start.Model).IsValid() {
		return errors.New("rank launch must name the model and every member")
	}
	if len(start.ModelID) > 64 || strings.Trim(start.ModelID, "0123456789abcdef") != "" {
		return errors.New("rank launch has an invalid model ID")
	}
	for i, member := range start.Members {
		if member.Rank != i {
			return errors.New("rank members are not in rank order")
		}
		if cleanHostname(member.Hostname) != member.Hostname {
			return errors.New("rank member has an invalid hostname")
		}
	}
	if start.Members[0].Fingerprint != owner || start.Members[start.Spec.Rank].Fingerprint != self {
		return errors.New("rank members do not match the authenticated peers")
	}
	return nil
}

// handleRankStart is a long poll: it returns once this device's scheduler has
// made room for the rank, as it would for a local model, and started it.
func (node *Node) handleRankStart(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	if node.rankHost == nil {
		http.Error(w, "rank runner unavailable", http.StatusServiceUnavailable)
		return
	}
	var start RankStart
	if err := readRankJSON(w, request, &start); err != io.EOF {
		http.Error(w, "invalid rank launch", http.StatusBadRequest)
		return
	}
	if err := start.Spec.validate(); err != nil || start.Spec.Rank == 0 ||
		start.Spec.WorldSize > MaxGroupSize || start.Spec.Backend != BackendMLX ||
		start.Port < 1 || start.Port > 65535 || start.ControlPort < 1 || start.ControlPort > 65535 ||
		start.Parallel < 1 || start.Parallel > 64 {
		http.Error(w, "unsupported rank launch", http.StatusBadRequest)
		return
	}
	if err := checkRankMembers(start, owner, node.identity.Fingerprint()); err != nil {
		http.Error(w, err.Error(), http.StatusForbidden)
		return
	}
	if err := checkGroupRow(start, start.Spec.Rank, node.Routes()); err != nil {
		http.Error(w, err.Error(), http.StatusForbidden)
		return
	}
	if err := node.ranks.start(owner, start.Spec); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	err := func() error {
		defer node.yieldTo(owner)()
		return node.rankHost.StartRank(request.Context(), node, owner, start)
	}()
	if err != nil {
		node.rankHost.StopRank(owner, start.Spec.RunID)
		_ = node.ranks.abort(owner, start.Spec.RunID)
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	if !node.ranks.running(owner, start.Spec.RunID) {
		node.rankHost.StopRank(owner, start.Spec.RunID)
		http.Error(w, "rank lease expired during launch", http.StatusConflict)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (node *Node) handleRankReady(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	runID := request.PathValue("runID")
	if !node.ranks.running(owner, runID) {
		http.Error(w, "rank is not running", http.StatusNotFound)
		return
	}
	if err := node.rankHost.ReadyRank(owner, runID); err != nil {
		http.Error(w, err.Error(), http.StatusServiceUnavailable)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (node *Node) handleRankMemory(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	runID := request.PathValue("runID")
	if node.rankHost == nil || !node.ranks.running(owner, runID) {
		http.Error(w, "rank is not running", http.StatusNotFound)
		return
	}
	total, vram, err := node.rankHost.RankMemory(owner, runID)
	if err != nil {
		http.Error(w, err.Error(), http.StatusServiceUnavailable)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(struct {
		Total uint64 `json:"total"`
		VRAM  uint64 `json:"vram"`
	}{total, vram})
}

// handleRankUse holds this device's rank of runID in use for one request on
// its primary, as a local request holds a loaded model, until the primary
// ends the call. Ending it early, when the rank's runner exits, tells the
// primary at once.
func (node *Node) handleRankUse(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	runID := request.PathValue("runID")
	if node.rankHost == nil || !node.ranks.running(owner, runID) {
		http.Error(w, "rank is not running", http.StatusNotFound)
		return
	}
	gone, release, err := node.rankHost.UseRank(request.Context(), owner, runID)
	if err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	defer release()
	w.WriteHeader(http.StatusOK)
	if http.NewResponseController(w).Flush() != nil {
		return
	}
	select {
	case <-request.Context().Done():
	case <-gone:
		slog.Warn("peer rank exited while its primary used it", "run_id", runID)
	}
}

// RankLink reports the authenticated private route used for both control and
// MLX group bootstrap, without requiring an open-network address.
func (node *Node) RankLink(fingerprint string) (RankRoute, error) {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return RankRoute{}, err
	}
	return RankRoute{
		Local:      peer.local.String(),
		Remote:     peer.remote.String(),
		Interface:  peer.link.Interface,
		Transport:  peer.link.Transport,
		LocalRDMA:  peer.link.RDMADevice,
		RemoteRDMA: peer.remoteRDMA,
	}, nil
}

func (node *Node) rankCall(ctx context.Context, fingerprint, method, path string, payload []byte, timeout time.Duration) ([]byte, int, error) {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return nil, 0, err
	}
	return node.callPeer(ctx, peer, method, path, payload, timeout)
}

func (node *Node) StartPeer(ctx context.Context, fingerprint string, start RankStart) error {
	data, err := json.Marshal(start)
	if err != nil {
		return err
	}
	// No timeout: the peer may wait for its own requests to finish before it
	// has room, as a local load would. ctx ends the wait.
	body, status, err := node.rankCall(ctx, fingerprint, http.MethodPost, "/v1/ranks/start", data, 0)
	if err != nil {
		return err
	}
	if status != http.StatusNoContent {
		return fmt.Errorf("peer rank start returned HTTP %d: %s", status, body)
	}
	return nil
}

func (node *Node) WaitPeerReady(ctx context.Context, fingerprint, runID string) error {
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()
	for {
		body, status, err := node.rankCall(ctx, fingerprint, http.MethodGet, "/v1/ranks/"+runID+"/ready", nil, 3*time.Second)
		if err == nil && status == http.StatusNoContent {
			return nil
		}
		if err == nil && status != http.StatusServiceUnavailable {
			return fmt.Errorf("peer rank readiness returned HTTP %d: %s", status, body)
		}
		select {
		case <-ctx.Done():
			if err != nil {
				return fmt.Errorf("peer rank readiness: %w", err)
			}
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

// UsePeer holds a peer's rank of runID in use for one request. It returns once
// the peer holds it. lost receives an error if the hold breaks before release,
// which means the rank or its peer is gone; release ends the hold.
func (node *Node) UsePeer(ctx context.Context, fingerprint, runID string) (release func(), lost <-chan error, err error) {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return nil, nil, err
	}
	client, transport, err := node.peerClient(peer, 0)
	if err != nil {
		return nil, nil, err
	}
	ctx, cancel := context.WithCancel(ctx)
	endpoint := net.JoinHostPort(peer.remote.String(), strconv.Itoa(peer.port))
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "https://"+endpoint+"/v1/ranks/"+runID+"/use", nil)
	if err != nil {
		cancel()
		return nil, nil, err
	}
	response, err := client.Do(req)
	if err != nil {
		cancel()
		transport.CloseIdleConnections()
		return nil, nil, err
	}
	broke := make(chan error, 1)
	if response.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(response.Body, maxPeerErrorText))
		response.Body.Close()
		cancel()
		transport.CloseIdleConnections()
		return nil, nil, fmt.Errorf("peer rank use returned HTTP %d: %s", response.StatusCode, body)
	}
	go awaitHoldEnd(ctx, response, transport, broke)
	return cancel, broke, nil
}

// awaitHoldEnd reads a rank hold's response until it ends, and reports an end
// that came before ctx did.
func awaitHoldEnd(ctx context.Context, response *http.Response, transport *http.Transport, broke chan<- error) {
	defer transport.CloseIdleConnections()
	defer response.Body.Close()
	_, err := io.Copy(io.Discard, response.Body)
	if ctx.Err() != nil {
		return
	}
	if err == nil {
		err = errors.New("peer rank stopped")
	}
	broke <- err
}

// ReleaseRank drops a rank this device serves that its runner already let go
// of (unloaded or evicted), so the primary's next renewal fails.
func (node *Node) ReleaseRank(owner, runID string) {
	_ = node.ranks.abort(owner, runID)
}

// PeerReady checks once that a peer still runs its rank of runID.
func (node *Node) PeerReady(ctx context.Context, fingerprint, runID string) error {
	body, status, err := node.rankCall(ctx, fingerprint, http.MethodGet, "/v1/ranks/"+runID+"/ready", nil, 3*time.Second)
	if err != nil {
		return err
	}
	if status != http.StatusNoContent {
		return fmt.Errorf("peer rank is not ready: HTTP %d: %s", status, body)
	}
	return nil
}

// PeerRankMemory asks the rank's authenticated host for its current resident
// memory. A failed request must not be treated as a zero-sized rank.
func (node *Node) PeerRankMemory(ctx context.Context, fingerprint, runID string) (total, vram uint64, err error) {
	body, status, err := node.rankCall(ctx, fingerprint, http.MethodGet, "/v1/ranks/"+runID+"/memory", nil, 3*time.Second)
	if err != nil {
		return 0, 0, err
	}
	if status != http.StatusOK {
		return 0, 0, fmt.Errorf("peer rank memory returned HTTP %d: %s", status, body)
	}
	var memory struct {
		Total uint64 `json:"total"`
		VRAM  uint64 `json:"vram"`
	}
	if err := json.Unmarshal(body, &memory); err != nil {
		return 0, 0, fmt.Errorf("decode peer rank memory: %w", err)
	}
	return memory.Total, memory.VRAM, nil
}
