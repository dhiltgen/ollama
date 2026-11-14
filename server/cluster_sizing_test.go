package server

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/x/cluster"
)

// sizingMesh cables n hosts point to point with RDMA, as seen by each host.
func sizingMesh(n int) ([]cluster.RankMember, [][]cluster.PeerRoute) {
	members := make([]cluster.RankMember, n)
	for h := range n {
		members[h] = cluster.RankMember{Rank: h, Hostname: fmt.Sprintf("studio%d", h+1), Fingerprint: strings.Repeat(string(rune('a'+h)), 64)}
	}
	address := func(h, p int) string {
		end := 1
		if h > p {
			end = 2
		}
		return fmt.Sprintf("10.77.%d%d.%d", min(h, p), max(h, p), end)
	}
	routes := make([][]cluster.PeerRoute, n)
	for h := range n {
		for p := range n {
			if h != p {
				routes[h] = append(routes[h], cluster.PeerRoute{
					Fingerprint: members[p].Fingerprint, Hostname: members[p].Hostname, Transport: cluster.TransportJACCL,
					Local: address(h, p), Remote: address(p, h),
					LocalRDMA: fmt.Sprintf("rdma_en%d", p), RemoteRDMA: fmt.Sprintf("rdma_en%d", h),
				})
			}
		}
	}
	return members, routes
}

func TestSmallestFittingGroup(t *testing.T) {
	const gb = uint64(1 << 30)
	members, routes := sizingMesh(4)
	peers := map[string][]cluster.PeerRoute{}
	for h := 1; h < 4; h++ {
		peers[members[h].Fingerprint] = routes[h]
	}
	// A 120 GB model split evenly.
	share := func(rank, size int) (uint64, error) { return 120 * gb / uint64(size), nil }
	capacity := map[string]cluster.Capacity{
		members[1].Fingerprint: {Free: 30 * gb},
		members[2].Fingerprint: {Free: 50 * gb, Reclaimable: 20 * gb},
		members[3].Fingerprint: {Free: 45 * gb},
	}
	pick := func(local uint64) ([]string, error) {
		group, _, err := smallestFittingGroup(members[0], routes[0], peers, capacity, share, local)
		names := make([]string, len(group))
		for i, m := range group {
			names[i] = m.Hostname
		}
		return names, err
	}

	// Two hosts fit (60 GB each): the peer with the most room joins.
	if got, err := pick(64 * gb); err != nil || strings.Join(got, ",") != "studio1,studio3" {
		t.Fatalf("two-way group = %v, %v; want studio1,studio3", got, err)
	}
	// This device holds only 45 GB: three hosts (40 GB each), the two roomiest peers.
	if got, err := pick(45 * gb); err != nil || len(got) != 3 || strings.Contains(strings.Join(got, ","), "studio2") {
		t.Fatalf("three-way group = %v, %v; want studio1 with studio3 and studio4", got, err)
	}
	// 25 GB here: four hosts need 30 GB each.
	if got, err := pick(25 * gb); err == nil || !strings.Contains(err.Error(), "does not fit") {
		t.Fatalf("group = %v, %v; want a does-not-fit error", got, err)
	}
}
