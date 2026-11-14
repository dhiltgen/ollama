package cluster

import (
	"net/netip"
	"testing"
)

func TestLinkState(t *testing.T) {
	ip := netip.MustParseAddr("10.253.50.11")
	for _, tt := range []struct {
		name          string
		up            bool
		addresses     []netip.Addr
		defaultVia    bool
		wantState     LinkState
		wantTransport string
	}{
		{"ready", true, []netip.Addr{ip}, false, LinkReady, TransportNCCL},
		{"link down", false, []netip.Addr{ip}, false, LinkDown, ""},
		{"no address", true, nil, false, LinkUnconfigured, ""},
		{"default route", true, []netip.Addr{ip}, true, LinkRouted, ""},
		{"down outranks default route", false, []netip.Addr{ip}, true, LinkDown, ""},
		{"default route outranks no address", true, nil, true, LinkRouted, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := classifyLink("enp1s0f0np0", 3, tt.up, tt.addresses, tt.defaultVia, TransportNCCL)
			if got.State != tt.wantState || got.Transport != tt.wantTransport {
				t.Fatalf("state, transport = %q, %q, want %q, %q", got.State, got.Transport, tt.wantState, tt.wantTransport)
			}
		})
	}
}

func TestSightingMustBeOnTheDiscoveredLink(t *testing.T) {
	link := Link{Subnets: []netip.Prefix{netip.MustParsePrefix("10.253.50.0/24")}}
	if !sameLinkSubnet(link, netip.MustParseAddr("10.253.50.12")) {
		t.Fatal("private-link peer was rejected")
	}
	if sameLinkSubnet(link, netip.MustParseAddr("192.168.0.119")) {
		t.Fatal("management-LAN address was accepted")
	}
}
