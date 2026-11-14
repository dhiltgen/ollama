package cluster

import (
	"fmt"
	"log/slog"
	"net"
	"slices"
)

// withDevLink adds the named interface as a ready ring link, replacing any
// probed link on the same interface.
func withDevLink(links []Link, name string) ([]Link, error) {
	if name == "" {
		return links, nil
	}
	iface, err := net.InterfaceByName(name)
	if err != nil {
		return nil, fmt.Errorf("cluster development link %s: %w", name, err)
	}
	addrs, subnets, err := privateIPv4(iface)
	if err != nil {
		return nil, fmt.Errorf("cluster development link %s addresses: %w", name, err)
	}
	if len(addrs) == 0 {
		return nil, fmt.Errorf("cluster development link %s has no private IPv4 address", name)
	}
	slog.Warn("cluster development link override: peer traffic will use a shared network",
		"interface", name, "addresses", addrs)
	link := Link{
		Interface: name, Index: iface.Index, State: LinkReady,
		Addresses: addrs, Subnets: subnets, Transport: TransportRing,
	}
	links = slices.DeleteFunc(links, func(l Link) bool { return l.Interface == name })
	return append(links, link), nil
}
