package cluster

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// meshFixture cables every pair of n hosts point to point: the link between
// hosts a < b is 10.77.<a><b>.0/30 with a at .1 and b at .2, and host h's RDMA
// device toward host p is rdma_en<p>. Only pairs accepted by linked exist.
func meshFixture(n int, transport string, linked func(a, b int) bool) ([]RankMember, [][]PeerRoute) {
	members := make([]RankMember, n)
	for h := range n {
		members[h] = RankMember{Rank: h, Hostname: fmt.Sprintf("studio%d", h+1), Fingerprint: strings.Repeat(string(rune('a'+h)), 64)}
	}
	address := func(h, p int) string {
		a, b := min(h, p), max(h, p)
		end := 1
		if h == b {
			end = 2
		}
		return fmt.Sprintf("10.77.%d%d.%d", a, b, end)
	}
	routes := make([][]PeerRoute, n)
	for h := range n {
		for p := range n {
			if h == p || !linked(min(h, p), max(h, p)) {
				continue
			}
			route := PeerRoute{Fingerprint: members[p].Fingerprint, Hostname: members[p].Hostname, Transport: transport, Local: address(h, p), Remote: address(p, h)}
			if transport == TransportJACCL {
				route.LocalRDMA, route.RemoteRDMA = fmt.Sprintf("rdma_en%d", p), fmt.Sprintf("rdma_en%d", h)
			}
			routes[h] = append(routes[h], route)
		}
	}
	return members, routes
}

func everyPair(int, int) bool { return true }

func TestChooseGroupTakesLargestPlannableSet(t *testing.T) {
	members, routes := meshFixture(4, TransportJACCL, everyPair)
	peers := map[string][]PeerRoute{}
	for r := 1; r < 4; r++ {
		peers[members[r].Fingerprint] = routes[r]
	}
	group, plan, err := ChooseGroup(members[0], routes[0], peers, MaxGroupSize)
	if err != nil || plan.Transport != TransportJACCL || len(group) != 4 {
		t.Fatalf("group = %+v, %s, %v", group, plan.Transport, err)
	}
	for r, member := range group {
		if member.Rank != r || member.Fingerprint != members[r].Fingerprint {
			t.Fatalf("rank %d = %+v, want %s", r, member, members[r].Hostname)
		}
	}
	if group, _, _ := ChooseGroup(members[0], routes[0], peers, 2); len(group) != 2 || group[1].Hostname != "studio2" {
		t.Fatalf("limited group = %+v", group)
	}

	// studio2 has no cable to studio4. They are not ring neighbors, so all
	// four still form a TCP ring: capacity beats RDMA.
	members, routes = meshFixture(4, TransportJACCL, func(a, b int) bool { return !(a == 1 && b == 3) })
	peers = map[string][]PeerRoute{}
	for r := 1; r < 4; r++ {
		peers[members[r].Fingerprint] = routes[r]
	}
	group, plan, err = ChooseGroup(members[0], routes[0], peers, MaxGroupSize)
	if err != nil || plan.Transport != TransportRing || len(group) != 4 {
		t.Fatalf("group = %+v, %s, %v", group, plan.Transport, err)
	}

	// studio2 has no cable to studio3, ring neighbors in hostname order: the
	// largest plannable set is a three-host mesh without one of them.
	members, routes = meshFixture(4, TransportJACCL, func(a, b int) bool { return !(a == 1 && b == 2) })
	peers = map[string][]PeerRoute{}
	for r := 1; r < 4; r++ {
		peers[members[r].Fingerprint] = routes[r]
	}
	group, plan, err = ChooseGroup(members[0], routes[0], peers, MaxGroupSize)
	if err != nil || plan.Transport != TransportJACCL || len(group) != 3 {
		t.Fatalf("group = %+v, %s, %v", group, plan.Transport, err)
	}
	if names := []string{group[1].Hostname, group[2].Hostname}; !slices.Equal(names, []string{"studio2", "studio4"}) {
		t.Fatalf("members = %v", names)
	}

	if _, _, err := ChooseGroup(members[0], routes[0], nil, MaxGroupSize); err == nil {
		t.Fatal("chose a group with no reachable peers")
	}
}

func TestPlanGroupTwoRanksMatchesPairwiseLink(t *testing.T) {
	members, routes := meshFixture(2, TransportJACCL, everyPair)
	plan, err := planGroup(members, routes)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]string{{"", "rdma_en1"}, {"rdma_en0", ""}}
	if plan.Transport != TransportJACCL || !slices.EqualFunc(plan.Devices, want, slices.Equal) || plan.Coordinators[1] != "10.77.01.1" {
		t.Fatalf("plan = %+v", plan)
	}

	members, routes = meshFixture(2, TransportRing, everyPair)
	plan, err = planGroup(members, routes)
	if err != nil || plan.Transport != TransportRing || !slices.Equal(plan.RingIPs, []string{"10.77.01.1", "10.77.01.2"}) {
		t.Fatalf("ring plan = %+v, %v", plan, err)
	}
}

func TestPlanGroupFourHostMesh(t *testing.T) {
	members, routes := meshFixture(4, TransportJACCL, everyPair)
	plan, err := planGroup(members, routes)
	if err != nil {
		t.Fatal(err)
	}
	if plan.Transport != TransportJACCL {
		t.Fatalf("transport = %s", plan.Transport)
	}
	for r := range 4 {
		for p := range 4 {
			want := ""
			if r != p {
				want = fmt.Sprintf("rdma_en%d", p)
			}
			if plan.Devices[r][p] != want {
				t.Fatalf("devices[%d][%d] = %q, want %q", r, p, plan.Devices[r][p], want)
			}
		}
	}
	// Each peer reaches rank 0 at rank 0's end of their own cable.
	if !slices.Equal(plan.Coordinators, []string{"", "10.77.01.1", "10.77.02.1", "10.77.03.1"}) {
		t.Fatalf("coordinators = %v", plan.Coordinators)
	}
	// Every rank accepts its own row of that plan.
	for self := 1; self < 4; self++ {
		start := RankStart{Spec: RankSpec{WorldSize: 4, Rank: self}, HostIP: plan.Coordinators[self], Transport: plan.Transport, Devices: plan.Devices, Members: members}
		if err := checkGroupRow(start, self, routes[self]); err != nil {
			t.Fatalf("rank %d rejected its row: %v", self, err)
		}
	}
}

func TestPlanGroupRingOverSeparateLinks(t *testing.T) {
	// Three hosts on TCP links: each listens at its end of the link from its
	// previous ring neighbor.
	members, routes := meshFixture(3, TransportRing, everyPair)
	plan, err := planGroup(members, routes)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"10.77.02.1", "10.77.01.2", "10.77.12.2"}; plan.Transport != TransportRing || !slices.Equal(plan.RingIPs, want) {
		t.Fatalf("ring = %v, want %v", plan.RingIPs, want)
	}
	for self := 1; self < 3; self++ {
		start := RankStart{Spec: RankSpec{WorldSize: 3, Rank: self}, HostIP: routes[self][0].Remote, Transport: plan.Transport, RingIPs: plan.RingIPs, Members: members}
		if err := checkGroupRow(start, self, routes[self]); err != nil {
			t.Fatalf("rank %d rejected its ring entry: %v", self, err)
		}
	}
}

func TestPlanGroupNCCLNeedsOneSharedSubnet(t *testing.T) {
	// Four hosts on one switch: each reaches every other from one address.
	members := make([]RankMember, 4)
	for h := range members {
		members[h] = RankMember{Rank: h, Hostname: fmt.Sprintf("spark%d", h+1), Fingerprint: strings.Repeat(string(rune('a'+h)), 64)}
	}
	routes := make([][]PeerRoute, 4)
	for h := range members {
		for p := range members {
			if h != p {
				routes[h] = append(routes[h], PeerRoute{Fingerprint: members[p].Fingerprint, Transport: TransportNCCL, Local: fmt.Sprintf("10.253.50.%d", h+1), Remote: fmt.Sprintf("10.253.50.%d", p+1)})
			}
		}
	}
	plan, err := planGroup(members, routes)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"", "10.253.50.1", "10.253.50.1", "10.253.50.1"}; plan.Transport != TransportNCCL || !slices.Equal(plan.Coordinators, want) {
		t.Fatalf("plan = %+v, want nccl bootstrapping from %v", plan, want)
	}
	for self := 1; self < 4; self++ {
		start := RankStart{Spec: RankSpec{WorldSize: 4, Rank: self}, HostIP: plan.Coordinators[self], Transport: plan.Transport, Members: members}
		if err := checkGroupRow(start, self, routes[self]); err != nil {
			t.Fatalf("rank %d rejected the nccl group: %v", self, err)
		}
	}

	// Separate point-to-point cables give each host a different address per
	// peer, which NCCL cannot use, and the ring cannot carry NCCL links.
	members, routes = meshFixture(3, TransportNCCL, everyPair)
	if plan, err := planGroup(members, routes); err == nil {
		t.Fatalf("planned %s over point-to-point NCCL links", plan.Transport)
	}
	start := RankStart{Spec: RankSpec{WorldSize: 3, Rank: 1}, HostIP: routes[1][0].Remote, Transport: TransportNCCL, Members: members}
	if err := checkGroupRow(start, 1, routes[1]); err == nil {
		t.Fatal("rank accepted an nccl group across separate links")
	}

	// A pair is one link, so it always qualifies.
	members, routes = meshFixture(2, TransportNCCL, everyPair)
	if plan, err := planGroup(members, routes); err != nil || plan.Transport != TransportNCCL {
		t.Fatalf("pair plan = %+v, %v; want nccl", plan, err)
	}
}

func TestPlanGroupRejectsIncompleteOrInconsistentLinks(t *testing.T) {
	// A missing cable between two peers: no JACCL mesh, and 1-2 are ring
	// neighbors, so no ring either.
	members, routes := meshFixture(3, TransportJACCL, func(a, b int) bool { return !(a == 1 && b == 2) })
	if _, err := planGroup(members, routes); err == nil {
		t.Fatal("planned a group without a link between ring neighbors")
	}
	// The two ends disagree about a link.
	members, routes = meshFixture(3, TransportJACCL, everyPair)
	routes[2][0].LocalRDMA = "rdma_en9"
	plan, err := planGroup(members, routes)
	if err == nil && plan.Transport == TransportJACCL {
		t.Fatal("planned a JACCL mesh over inconsistent link views")
	}
	if _, err := planGroup(members[:1], routes[:1]); err == nil {
		t.Fatal("planned a group of one")
	}
}

func TestCheckGroupRowRejectsForeignRows(t *testing.T) {
	members, routes := meshFixture(3, TransportJACCL, everyPair)
	plan, err := planGroup(members, routes)
	if err != nil {
		t.Fatal(err)
	}
	base := RankStart{Spec: RankSpec{WorldSize: 3, Rank: 2}, HostIP: plan.Coordinators[2], Transport: TransportJACCL, Devices: plan.Devices, Members: members}
	cases := map[string]func(*RankStart){
		"other coordinator": func(s *RankStart) { s.HostIP = "192.168.0.10" },
		"wrong own device": func(s *RankStart) {
			s.Devices = [][]string{{"", "rdma_en1", "rdma_en2"}, {"rdma_en0", "", "rdma_en2"}, {"rdma_en0", "rdma_en5", ""}}
		},
		"wrong peer device": func(s *RankStart) {
			s.Devices = [][]string{{"", "rdma_en1", "rdma_en7"}, {"rdma_en0", "", "rdma_en2"}, {"rdma_en0", "rdma_en1", ""}}
		},
		"short matrix":       func(s *RankStart) { s.Devices = s.Devices[:2] },
		"short own row":      func(s *RankStart) { s.Devices[2] = s.Devices[2][:2] },
		"short peer row":     func(s *RankStart) { s.Devices[0] = s.Devices[0][:2] },
		"empty peer row":     func(s *RankStart) { s.Devices[1] = nil },
		"long peer row":      func(s *RankStart) { s.Devices[1] = append(slices.Clone(s.Devices[1]), "rdma_en9") },
		"ring addresses too": func(s *RankStart) { s.RingIPs = []string{"a", "b", "c"} },
		"devices over nccl":  func(s *RankStart) { s.Transport = TransportNCCL },
		"unknown transport":  func(s *RankStart) { s.Transport = "carrier-pigeon" },
	}
	for name, mutate := range cases {
		start := base
		start.Devices = slices.Clone(base.Devices)
		mutate(&start)
		func() {
			defer func() {
				if failure := recover(); failure != nil {
					t.Errorf("%s: panicked: %v", name, failure)
				}
			}()
			if err := checkGroupRow(start, 2, routes[2]); err == nil {
				t.Errorf("%s: accepted", name)
			}
		}()
	}
	if err := checkGroupRow(base, 2, routes[2]); err != nil {
		t.Fatalf("valid row rejected: %v", err)
	}
}

// FuzzCheckGroupRow sends arbitrary launches at a rank of a fully cabled
// group. The matrix is rows joined by ';' of cells joined by ','; an empty row
// has no cells.
func FuzzCheckGroupRow(f *testing.F) {
	f.Add(uint8(3), 3, 2, TransportJACCL, "10.77.02.1", ",rdma_en1,rdma_en2;rdma_en0,,rdma_en2;rdma_en0,rdma_en1,", "")
	f.Add(uint8(3), 3, 2, TransportJACCL, "10.77.02.1", ",rdma_en1,rdma_en2;rdma_en0,;rdma_en0,rdma_en1,", "")
	f.Add(uint8(3), 3, 2, TransportJACCL, "10.77.02.1", ",rdma_en1,rdma_en2;rdma_en0,,rdma_en2;rdma_en0,rdma_en1", "")
	f.Add(uint8(2), 2, 1, TransportJACCL, "10.77.01.1", ",x;", "")
	f.Add(uint8(3), 3, 1, TransportRing, "10.77.01.1", "", "10.77.02.1,10.77.01.2,10.77.12.2")
	f.Add(uint8(2), 2, 1, TransportNCCL, "10.77.01.1", "", "")
	f.Add(uint8(4), 4, 3, TransportJACCL, "10.77.03.1", ";;;", "a,b,c,d")
	f.Add(uint8(0), -1, 7, "", "", ";", ",")
	f.Fuzz(func(t *testing.T, hosts uint8, world, self int, transport, hostIP, devices, ring string) {
		linked := TransportRing
		if transport == TransportJACCL || transport == TransportNCCL {
			linked = transport
		}
		members, routes := meshFixture(int(hosts%5), linked, everyPair)
		var own []PeerRoute
		if self >= 0 && self < len(routes) {
			own = routes[self]
		}
		start := RankStart{Spec: RankSpec{WorldSize: world, Rank: self}, HostIP: hostIP, Transport: transport, Members: members}
		if devices != "" {
			for row := range strings.SplitSeq(devices, ";") {
				var cells []string
				if row != "" {
					cells = strings.Split(row, ",")
				}
				start.Devices = append(start.Devices, cells)
			}
		}
		if ring != "" {
			start.RingIPs = strings.Split(ring, ",")
		}
		if err := checkGroupRow(start, self, own); err != nil {
			return
		}
		if world != len(members) || self <= 0 || self >= world {
			t.Fatalf("accepted rank %d of a %d-rank launch listing %d members", self, world, len(members))
		}
		if route, ok := routeTo(own, members[0].Fingerprint); !ok || hostIP != route.Remote {
			t.Fatalf("accepted bootstrap host %q, which is not rank 0 on this rank's link", hostIP)
		}
		switch transport {
		case TransportJACCL:
			if len(start.Devices) != world || len(start.RingIPs) != 0 {
				t.Fatalf("accepted a jaccl launch with %d device rows and %d ring addresses for %d ranks", len(start.Devices), len(start.RingIPs), world)
			}
			for r, row := range start.Devices {
				if len(row) != world {
					t.Fatalf("accepted a jaccl launch whose row %d has %d cells for %d ranks", r, len(row), world)
				}
			}
		case TransportRing:
			if len(start.RingIPs) != world || len(start.Devices) != 0 {
				t.Fatalf("accepted a ring launch with %d addresses and %d device rows for %d ranks", len(start.RingIPs), len(start.Devices), world)
			}
		case TransportNCCL:
			if len(start.RingIPs) != 0 || len(start.Devices) != 0 {
				t.Fatal("accepted an nccl launch that carries ring addresses or devices")
			}
		default:
			t.Fatalf("accepted unknown transport %q", transport)
		}
	})
}
