package cluster

import (
	"bufio"
	"context"
	"log/slog"
	"net"
	"net/netip"
	"os/exec"
	"strings"
	"syscall"
	"time"

	"golang.org/x/net/route"
)

// probeLinks reports Thunderbolt network ports on macOS. A port is ready when
// it has a cable link, its own private IPv4 address (so it is not a
// Thunderbolt Bridge member), and no default route. It carries JACCL when its
// RDMA verbs port is active, which needs Thunderbolt 5 and RDMA enabled on both
// ends, and the TCP ring backend otherwise or when devRing is set.
func probeLinks(devRing bool) ([]Link, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ports, err := exec.CommandContext(ctx, "/usr/sbin/networksetup", "-listallhardwareports").Output()
	if err != nil {
		return nil, err
	}
	thunderbolt := parseThunderboltPorts(string(ports))
	if len(thunderbolt) == 0 {
		return nil, nil
	}
	// ibv_devinfo fails when RDMA is disabled or no device exists; that is a
	// link state, not a discovery error.
	var rdma map[string]bool
	if devRing {
		slog.Warn("cluster development override: RDMA links will carry the TCP ring")
	} else if devinfo, err := exec.CommandContext(ctx, "/usr/bin/ibv_devinfo").Output(); err == nil {
		rdma = parseIBVDevinfo(string(devinfo))
	}
	routed, err := defaultRouteIndexes()
	if err != nil {
		return nil, err
	}

	var links []Link
	for _, name := range thunderbolt {
		iface, err := net.InterfaceByName(name)
		if err != nil {
			continue
		}
		addrs, subnets, err := privateIPv4(iface)
		if err != nil {
			return nil, err
		}
		device := "rdma_" + name
		active, present := rdma[device]
		if !present {
			device = ""
		}
		// Unplugged Thunderbolt ports still report UP|RUNNING; media status
		// is the cable signal.
		up := iface.Flags&net.FlagUp != 0 && mediaActive(ctx, name)
		link := classifyThunderboltLink(name, iface.Index, up, addrs, routed[iface.Index], device, active)
		link.Subnets = subnets
		links = append(links, link)
	}
	return links, nil
}

func classifyThunderboltLink(name string, index int, up bool, addrs []netip.Addr, defaultRoute bool, rdmaDevice string, rdmaActive bool) Link {
	if rdmaDevice == "" || !rdmaActive {
		return classifyLink(name, index, up, addrs, defaultRoute, TransportRing)
	}
	link := classifyLink(name, index, up, addrs, defaultRoute, TransportJACCL)
	if link.State == LinkReady {
		link.RDMADevice = rdmaDevice
	}
	return link
}

// mediaActive reports whether ifconfig shows the interface's media as active.
func mediaActive(ctx context.Context, name string) bool {
	out, err := exec.CommandContext(ctx, "/sbin/ifconfig", name).Output()
	return err == nil && parseMediaActive(string(out))
}

func parseMediaActive(output string) bool {
	scanner := bufio.NewScanner(strings.NewReader(output))
	for scanner.Scan() {
		if status, ok := strings.CutPrefix(strings.TrimSpace(scanner.Text()), "status:"); ok {
			return strings.TrimSpace(status) == "active"
		}
	}
	return false
}

// parseThunderboltPorts returns the devices of individual Thunderbolt ports
// from networksetup output, excluding the Thunderbolt Bridge.
func parseThunderboltPorts(output string) []string {
	var devices []string
	port := ""
	scanner := bufio.NewScanner(strings.NewReader(output))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if value, ok := strings.CutPrefix(line, "Hardware Port: "); ok {
			port = value
			continue
		}
		if value, ok := strings.CutPrefix(line, "Device: "); ok {
			if strings.HasPrefix(port, "Thunderbolt ") && port != "Thunderbolt Bridge" {
				devices = append(devices, value)
			}
			port = ""
		}
	}
	return devices
}

// parseIBVDevinfo maps each verbs device to whether its first port is
// PORT_ACTIVE. Apple Thunderbolt controllers expose one port per device.
func parseIBVDevinfo(output string) map[string]bool {
	devices := make(map[string]bool)
	device := ""
	scanner := bufio.NewScanner(strings.NewReader(output))
	for scanner.Scan() {
		key, value, ok := strings.Cut(strings.TrimSpace(scanner.Text()), ":")
		if !ok {
			continue
		}
		value = strings.TrimSpace(value)
		switch key {
		case "hca_id":
			device = value
			devices[device] = false
		case "state":
			if device != "" {
				devices[device] = strings.HasPrefix(value, "PORT_ACTIVE")
				device = ""
			}
		}
	}
	return devices
}

// defaultRouteIndexes returns the interface indexes that carry an IPv4 or
// IPv6 default route.
func defaultRouteIndexes() (map[int]bool, error) {
	rib, err := route.FetchRIB(syscall.AF_UNSPEC, route.RIBTypeRoute, 0)
	if err != nil {
		return nil, err
	}
	messages, err := route.ParseRIB(route.RIBTypeRoute, rib)
	if err != nil {
		return nil, err
	}
	routed := make(map[int]bool)
	for _, message := range messages {
		rm, ok := message.(*route.RouteMessage)
		if !ok || len(rm.Addrs) <= syscall.RTAX_DST {
			continue
		}
		if isDefaultDestination(rm.Addrs[syscall.RTAX_DST]) {
			routed[rm.Index] = true
		}
	}
	return routed, nil
}

func isDefaultDestination(addr route.Addr) bool {
	switch a := addr.(type) {
	case *route.Inet4Addr:
		return a.IP == [4]byte{}
	case *route.Inet6Addr:
		return a.IP == [16]byte{}
	}
	return false
}
