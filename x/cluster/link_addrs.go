package cluster

import (
	"net"
	"net/netip"
)

// privateIPv4 returns an interface's private IPv4 addresses and their subnets.
func privateIPv4(iface *net.Interface) ([]netip.Addr, []netip.Prefix, error) {
	addrs, err := iface.Addrs()
	if err != nil {
		return nil, nil, err
	}
	var private []netip.Addr
	var subnets []netip.Prefix
	for _, addr := range addrs {
		ipNet, ok := addr.(*net.IPNet)
		if !ok {
			continue
		}
		ip, ok := netip.AddrFromSlice(ipNet.IP)
		if ok && ip.Unmap().Is4() && ip.Unmap().IsPrivate() {
			private = append(private, ip.Unmap())
			bits, _ := ipNet.Mask.Size()
			subnets = append(subnets, netip.PrefixFrom(ip.Unmap(), bits).Masked())
		}
	}
	return private, subnets, nil
}
