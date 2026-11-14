package server

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/x/cluster"
)

// smallestFittingGroup tries groups of 2, 3, ... members, drawing peers with
// the most room first, and returns the first group whose every share fits:
// rank 0's within localHeadroom, each peer's within its capacity.
func smallestFittingGroup(self cluster.RankMember, own []cluster.PeerRoute, peers map[string][]cluster.PeerRoute,
	capacity map[string]cluster.Capacity, share func(rank, size int) (uint64, error), localHeadroom uint64,
) ([]cluster.RankMember, cluster.GroupPlan, error) {
	ranked := make([]string, 0, len(peers))
	for fingerprint := range peers {
		ranked = append(ranked, fingerprint)
	}
	slices.SortFunc(ranked, func(a, b string) int {
		ca, cb := capacity[a], capacity[b]
		if c := cmp.Compare(cb.Free+cb.Reclaimable, ca.Free+ca.Reclaimable); c != 0 {
			return c
		}
		return strings.Compare(a, b)
	})
	lastErr := errors.New("no private-link peer is available")
	for size := 2; size <= min(cluster.MaxGroupSize, len(ranked)+1); size++ {
		subset := make(map[string][]cluster.PeerRoute, size-1)
		for _, fingerprint := range ranked[:size-1] {
			subset[fingerprint] = peers[fingerprint]
		}
		members, plan, err := cluster.ChooseGroup(self, own, subset, size)
		if err != nil {
			lastErr = err
			continue
		}
		if len(members) != size {
			continue
		}
		if err := sharesFit(members, capacity, share, localHeadroom); err != nil {
			lastErr = err
			continue
		}
		return members, plan, nil
	}
	return nil, cluster.GroupPlan{}, fmt.Errorf("model does not fit across the available peers: %w", lastErr)
}

func sharesFit(members []cluster.RankMember, capacity map[string]cluster.Capacity, share func(rank, size int) (uint64, error), localHeadroom uint64) error {
	for _, member := range members {
		need, err := share(member.Rank, len(members))
		if err != nil {
			return err
		}
		if member.Rank == 0 {
			if need > localHeadroom {
				return fmt.Errorf("this device needs %s for %d-way rank 0 and has %s", format.HumanBytes2(need), len(members), format.HumanBytes2(localHeadroom))
			}
			continue
		}
		if room := capacity[member.Fingerprint]; !room.Fits(need) {
			return fmt.Errorf("%s needs %s for rank %d of %d and has %s", cluster.Label(member.Hostname, member.Fingerprint),
				format.HumanBytes2(need), member.Rank, len(members), format.HumanBytes2(room.Free+room.Reclaimable))
		}
	}
	return nil
}
