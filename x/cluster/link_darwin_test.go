package cluster

import (
	"net/netip"
	"slices"
	"testing"
)

func TestThunderboltLinkState(t *testing.T) {
	ip := netip.MustParseAddr("10.77.0.1")
	for _, tt := range []struct {
		name          string
		up            bool
		addresses     []netip.Addr
		defaultVia    bool
		device        string
		active        bool
		wantState     LinkState
		wantTransport string
	}{
		{"rdma ready", true, []netip.Addr{ip}, false, "rdma_en2", true, LinkReady, TransportJACCL},
		{"rdma disabled or thunderbolt 4", true, []netip.Addr{ip}, false, "", false, LinkReady, TransportRing},
		{"rdma port not active", true, []netip.Addr{ip}, false, "rdma_en2", false, LinkReady, TransportRing},
		{"no cable", false, []netip.Addr{ip}, false, "rdma_en2", true, LinkDown, ""},
		{"bridge member has no address", true, nil, false, "rdma_en2", true, LinkUnconfigured, ""},
		{"default route", true, []netip.Addr{ip}, true, "rdma_en2", true, LinkRouted, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := classifyThunderboltLink("en2", 9, tt.up, tt.addresses, tt.defaultVia, tt.device, tt.active)
			if got.State != tt.wantState || got.Transport != tt.wantTransport {
				t.Fatalf("state, transport = %q, %q, want %q, %q", got.State, got.Transport, tt.wantState, tt.wantTransport)
			}
			if (got.Transport == TransportJACCL) != (got.RDMADevice != "") {
				t.Fatalf("rdma device %q for transport %q", got.RDMADevice, got.Transport)
			}
		})
	}
}

func TestParseMediaActive(t *testing.T) {
	active := "en2: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n" +
		"\tinet 10.77.0.1 netmask 0xfffffffc broadcast 10.77.0.3\n" +
		"\tmedia: autoselect <full-duplex>\n\tstatus: active\n"
	unplugged := "en2: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500\n" +
		"\tmedia: autoselect <full-duplex>\n\tstatus: inactive\n"
	if !parseMediaActive(active) || parseMediaActive(unplugged) || parseMediaActive("") {
		t.Fatal("media status was misread")
	}
}

func TestParseThunderboltPorts(t *testing.T) {
	output := `
Hardware Port: Ethernet Adapter (en4)
Device: en4
Ethernet Address: 4e:8e:c9:7e:5a:4d

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: 36:ad:ee:8f:ba:40

Hardware Port: Wi-Fi
Device: en0
Ethernet Address: 60:3e:5f:49:c8:9f

Hardware Port: Thunderbolt 1
Device: en1
Ethernet Address: 36:ad:ee:8f:ba:40

Hardware Port: Thunderbolt 2
Device: en2
Ethernet Address: 36:ad:ee:8f:ba:44

VLAN Configurations
===================
`
	if got, want := parseThunderboltPorts(output), []string{"en1", "en2"}; !slices.Equal(got, want) {
		t.Fatalf("ports = %v, want %v", got, want)
	}
}

func TestParseIBVDevinfo(t *testing.T) {
	output := "hca_id:\trdma_en2\n" +
		"\ttransport:\t\t\tInfiniBand (0)\n" +
		"\tphys_port_cnt:\t\t\t1\n" +
		"\t\tport:\t1\n" +
		"\t\t\tstate:\t\t\tPORT_ACTIVE (4)\n" +
		"\t\t\tmax_mtu:\t\t4096 (5)\n" +
		"\n" +
		"hca_id:\trdma_en3\n" +
		"\ttransport:\t\t\tInfiniBand (0)\n" +
		"\t\tport:\t1\n" +
		"\t\t\tstate:\t\t\tPORT_DOWN (1)\n"
	got := parseIBVDevinfo(output)
	if len(got) != 2 || !got["rdma_en2"] || got["rdma_en3"] {
		t.Fatalf("devices = %v, want rdma_en2 active and rdma_en3 down", got)
	}
	if got := parseIBVDevinfo("No IB devices found\n"); len(got) != 0 {
		t.Fatalf("devices = %v, want none", got)
	}
}
