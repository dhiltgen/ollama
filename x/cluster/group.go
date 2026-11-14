package cluster

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
)

// MaxGroupSize is the largest MLX group a split can form; JACCL's mesh
// supports at most eight ranks.
const MaxGroupSize = 8

// PeerRoute is one device's authenticated private route to a peer.
type PeerRoute struct {
	Fingerprint string `json:"fingerprint"`
	Hostname    string `json:"hostname,omitempty"`
	Transport   string `json:"transport"`
	Local       string `json:"local"`
	Remote      string `json:"remote"`
	LocalRDMA   string `json:"local_rdma,omitempty"`
	RemoteRDMA  string `json:"remote_rdma,omitempty"`
}

// Routes lists this device's authenticated routes, one per peer.
func (node *Node) Routes() []PeerRoute {
	node.mu.Lock()
	var fingerprints []string
	for _, peer := range node.peers {
		if !slices.Contains(fingerprints, peer.fingerprint) {
			fingerprints = append(fingerprints, peer.fingerprint)
		}
	}
	node.mu.Unlock()
	slices.Sort(fingerprints)
	routes := make([]PeerRoute, 0, len(fingerprints))
	for _, fingerprint := range fingerprints {
		peer, err := node.activePeer(fingerprint)
		if err != nil {
			continue
		}
		routes = append(routes, PeerRoute{
			Fingerprint: fingerprint, Hostname: peer.hostname, Transport: peer.link.Transport,
			Local: peer.local.String(), Remote: peer.remote.String(),
			LocalRDMA: peer.link.RDMADevice, RemoteRDMA: peer.remoteRDMA,
		})
	}
	return routes
}

func (node *Node) handleRoutes(w http.ResponseWriter, request *http.Request) {
	// A primary planning a split reads this list for its route back to
	// itself. requestPeer wakes the retry loop when that route is not live
	// yet; the answer is current state, so the primary asks again.
	if _, ok := node.requestPeer(w, request); !ok {
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(node.Routes())
}

// PeerRoutes asks an authenticated peer for its own routes, so a primary can
// plan links between peers it is not part of.
func (node *Node) PeerRoutes(fingerprint string) ([]PeerRoute, error) {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return nil, err
	}
	body, status, err := node.call(peer, http.MethodGet, "/v1/routes", nil)
	if err != nil {
		return nil, err
	}
	if status != http.StatusOK {
		return nil, fmt.Errorf("peer routes returned HTTP %d: %s", status, body)
	}
	var routes []PeerRoute
	if err := json.Unmarshal(body, &routes); err != nil {
		return nil, err
	}
	return routes, nil
}

func routeTo(routes []PeerRoute, fingerprint string) (PeerRoute, bool) {
	for _, route := range routes {
		if route.Fingerprint == fingerprint {
			return route, true
		}
	}
	return PeerRoute{}, false
}

// GroupPlan is how a group's ranks reach each other.
type GroupPlan struct {
	Transport string
	// Devices[r][p] is rank r's RDMA device toward rank p (JACCL).
	Devices [][]string
	// RingIPs[r] is the address rank r listens on: its end of the link from
	// rank r-1, the only rank that connects to it (ring).
	RingIPs []string
	// Coordinators[r] is rank 0's address on rank r's link (r > 0): the
	// bootstrap host each peer is told, and checks against its own route.
	Coordinators []string
}

// planGroup derives the group's transport and per-rank addresses from every
// member's own routes (routes[r] is rank r's view). JACCL needs RDMA between
// every pair and NCCL one shared subnet; otherwise the TCP ring needs a link
// between ring neighbors. Each pair's two views must describe the same link.
func planGroup(members []RankMember, routes [][]PeerRoute) (GroupPlan, error) {
	size := len(members)
	if size < 2 || size > MaxGroupSize || len(routes) != size {
		return GroupPlan{}, fmt.Errorf("cannot plan a group of %d members", size)
	}
	link := func(r, p int) (PeerRoute, bool) {
		forward, ok := routeTo(routes[r], members[p].Fingerprint)
		if !ok {
			return PeerRoute{}, false
		}
		back, ok := routeTo(routes[p], members[r].Fingerprint)
		if !ok || forward.Local != back.Remote || forward.Remote != back.Local ||
			forward.LocalRDMA != back.RemoteRDMA || forward.RemoteRDMA != back.LocalRDMA {
			return PeerRoute{}, false
		}
		return forward, true
	}

	mesh := true
	devices := make([][]string, size)
	for r := range size {
		devices[r] = make([]string, size)
		for p := range size {
			if r == p {
				continue
			}
			route, ok := link(r, p)
			if !ok || route.Transport != TransportJACCL || route.LocalRDMA == "" {
				mesh = false
				continue
			}
			devices[r][p] = route.LocalRDMA
		}
	}
	if mesh {
		coordinators := make([]string, size)
		for r := 1; r < size; r++ {
			route, _ := link(r, 0)
			coordinators[r] = route.Remote
		}
		return GroupPlan{Transport: TransportJACCL, Devices: devices, Coordinators: coordinators}, nil
	}

	// NCCL opens its own connections between every pair on one interface, so
	// each rank must reach all others from a single address: a shared subnet.
	// Every peer then sees rank 0 at the same bootstrap address.
	shared := true
	bootstrap := make([]string, size)
	for r := range size {
		local := ""
		for p := range size {
			if r == p {
				continue
			}
			route, ok := link(r, p)
			if !ok || route.Transport != TransportNCCL || (local != "" && route.Local != local) {
				shared = false
				break
			}
			local = route.Local
			if p == 0 {
				bootstrap[r] = route.Remote
			}
		}
	}
	if shared {
		return GroupPlan{Transport: TransportNCCL, Coordinators: bootstrap}, nil
	}

	ring := make([]string, size)
	for r := range size {
		previous := (r + size - 1) % size
		route, ok := link(r, previous)
		if !ok {
			return GroupPlan{}, fmt.Errorf("%s has no private link to %s", memberName(members[r]), memberName(members[previous]))
		}
		if route.Transport != TransportRing && route.Transport != TransportJACCL {
			return GroupPlan{}, fmt.Errorf("link %s-%s cannot carry the ring backend", memberName(members[r]), memberName(members[previous]))
		}
		ring[r] = route.Local
	}
	coordinators := make([]string, size)
	for r := 1; r < size; r++ {
		route, ok := link(r, 0)
		if !ok {
			return GroupPlan{}, fmt.Errorf("%s has no private link to %s", memberName(members[r]), memberName(members[0]))
		}
		coordinators[r] = route.Remote
	}
	return GroupPlan{Transport: TransportRing, RingIPs: ring, Coordinators: coordinators}, nil
}

// ChooseGroup picks the largest set of peers, up to limit members including
// self, whose links form a plannable group. self's routes are own; each
// peer's are in peers (peers that could not report are absent). Peers are
// ordered by hostname, then key, so the same machines get the same ranks.
func ChooseGroup(self RankMember, own []PeerRoute, peers map[string][]PeerRoute, limit int) ([]RankMember, GroupPlan, error) {
	var candidates []RankMember
	for _, route := range own {
		if _, ok := peers[route.Fingerprint]; ok {
			candidates = append(candidates, RankMember{Hostname: route.Hostname, Fingerprint: route.Fingerprint})
		}
	}
	if len(candidates) == 0 {
		return nil, GroupPlan{}, errors.New("no authenticated private-link peer is available")
	}
	slices.SortFunc(candidates, func(a, b RankMember) int {
		if a.Hostname != b.Hostname {
			return strings.Compare(a.Hostname, b.Hostname)
		}
		return strings.Compare(a.Fingerprint, b.Fingerprint)
	})
	limit = min(limit, MaxGroupSize, len(candidates)+1)
	lastErr := errors.New("no group could be planned")
	for size := limit; size >= 2; size-- {
		var found []RankMember
		var plan GroupPlan
		// Subsets of size-1 candidates in lexicographic order.
		var pick func(start int, chosen []int) bool
		pick = func(start int, chosen []int) bool {
			if len(chosen) == size-1 {
				members := []RankMember{{Rank: 0, Hostname: self.Hostname, Fingerprint: self.Fingerprint}}
				routes := [][]PeerRoute{own}
				for i, c := range chosen {
					member := candidates[c]
					member.Rank = i + 1
					members = append(members, member)
					routes = append(routes, peers[member.Fingerprint])
				}
				p, err := planGroup(members, routes)
				if err != nil {
					lastErr = err
					return false
				}
				found, plan = members, p
				return true
			}
			for c := start; c < len(candidates); c++ {
				if pick(c+1, append(chosen, c)) {
					return true
				}
			}
			return false
		}
		if pick(0, nil) {
			return found, plan, nil
		}
	}
	return nil, GroupPlan{}, lastErr
}

func memberName(member RankMember) string {
	return PeerName(member.Hostname, member.Fingerprint)
}

// checkGroupRow verifies the parts of a rank launch that concern this device
// against its own authenticated routes: the coordinator is rank 0's address
// on our link, and our row of the device matrix (or our ring neighbors) are
// links we actually have.
func checkGroupRow(start RankStart, self int, routes []PeerRoute) error {
	members, size := start.Members, start.Spec.WorldSize
	if len(members) != size || self < 0 || self >= size {
		return errors.New("rank launch does not list this rank's group")
	}
	own := func(p int) (PeerRoute, error) {
		route, ok := routeTo(routes, members[p].Fingerprint)
		if !ok {
			return PeerRoute{}, fmt.Errorf("no authenticated private link to %s", memberName(members[p]))
		}
		return route, nil
	}
	primary, err := own(0)
	if err != nil {
		return err
	}
	if start.HostIP != primary.Remote {
		return errors.New("rank bootstrap host is not the authenticated private peer")
	}
	switch start.Transport {
	case TransportJACCL:
		square := len(start.Devices) == size
		for _, row := range start.Devices {
			square = square && len(row) == size
		}
		if !square || len(start.RingIPs) != 0 {
			return errors.New("jaccl rank launch requires a device matrix")
		}
		for p := range size {
			if p == self {
				if start.Devices[self][self] != "" {
					return errors.New("rank device matrix names a device toward itself")
				}
				continue
			}
			route, err := own(p)
			if err != nil {
				return err
			}
			if route.Transport != TransportJACCL || start.Devices[self][p] != route.LocalRDMA || start.Devices[p][self] != route.RemoteRDMA {
				return errors.New("rank device matrix does not match the authenticated private link")
			}
		}
	case TransportRing:
		if len(start.RingIPs) != size || len(start.Devices) != 0 {
			return errors.New("ring rank launch requires every rank's address")
		}
		previous, err := own((self + size - 1) % size)
		if err != nil {
			return err
		}
		next, err := own((self + 1) % size)
		if err != nil {
			return err
		}
		if start.RingIPs[self] != previous.Local || start.RingIPs[(self+1)%size] != next.Remote {
			return errors.New("ring addresses do not match the authenticated private links")
		}
	case TransportNCCL:
		if len(start.RingIPs) != 0 || len(start.Devices) != 0 {
			return errors.New("nccl rank launch takes no ring addresses or devices")
		}
		for p := range size {
			if p == self {
				continue
			}
			route, err := own(p)
			if err != nil {
				return err
			}
			if route.Transport != TransportNCCL || route.Local != primary.Local {
				return errors.New("nccl ranks must share one private subnet")
			}
		}
	default:
		return fmt.Errorf("unknown rank transport %q", start.Transport)
	}
	return nil
}
