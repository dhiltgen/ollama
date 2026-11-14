// Package cluster contains the platform link probes and peer control plane.
package cluster

import (
	"errors"
	"net/netip"
)

// LinkState describes whether a private-link candidate can host a peer
// listener. A ready state is only a candidate; peer identity is verified later.
type LinkState string

const (
	LinkDown         LinkState = "down"
	LinkUnconfigured LinkState = "unconfigured"
	LinkRouted       LinkState = "default_route"
	LinkReady        LinkState = "ready"
)

// MLX distributed backends a link can carry.
const (
	TransportNCCL  = "nccl"  // NVIDIA, Linux
	TransportJACCL = "jaccl" // RDMA over Thunderbolt 5
	TransportRing  = "ring"  // TCP over the link's IP addresses
)

type Link struct {
	Interface string         `json:"interface"`
	Index     int            `json:"index"`
	State     LinkState      `json:"state"`
	Addresses []netip.Addr   `json:"addresses"`
	Subnets   []netip.Prefix `json:"subnets"`
	// Transport is the MLX backend that runs over this link.
	Transport string `json:"transport,omitempty"`
	// RDMADevice is the active verbs device when Transport is JACCL.
	RDMADevice string `json:"rdma_device,omitempty"`
}

// LinkOptions are development overrides for link discovery.
type LinkOptions struct {
	// DevLink names an interface to add as a ready ring link. It is for
	// development without private-link hardware: it skips the cable and
	// default-route checks, so peer control, model blobs, and collectives
	// cross whatever network that interface is on.
	DevLink string
	// DevRing makes RDMA-capable links carry the TCP ring, to compare the two
	// backends on the same cables. Every peer must set it alike.
	DevRing bool
}

// ErrUnsupported is returned by DiscoverPrivateLinks where no link probe
// exists and no development link is named.
var ErrUnsupported = errors.New("private-link clustering is not supported on this platform")

// DiscoverPrivateLinks reports this device's private-link candidates.
func DiscoverPrivateLinks(opts LinkOptions) ([]Link, error) {
	links, err := probeLinks(opts.DevRing)
	if err != nil && (opts.DevLink == "" || !errors.Is(err, ErrUnsupported)) {
		return nil, err
	}
	return withDevLink(links, opts.DevLink)
}

// classifyLink decides a candidate's state; only a ready link gets transport.
func classifyLink(name string, index int, up bool, addrs []netip.Addr, defaultRoute bool, transport string) Link {
	link := Link{Interface: name, Index: index, Addresses: addrs}
	switch {
	case !up:
		link.State = LinkDown
	case defaultRoute:
		link.State = LinkRouted
	case len(addrs) == 0:
		link.State = LinkUnconfigured
	default:
		link.State = LinkReady
		link.Transport = transport
	}
	return link
}
