package cluster

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
)

// probeLinks reports live mlx5 interfaces on Linux. It does not assume that a
// device name, IP prefix, or NVIDIA Sync configuration file is proof of a
// private link. A caller must still verify the route to each peer.
func probeLinks(bool) ([]Link, error) {
	interfaces, err := net.Interfaces()
	if err != nil {
		return nil, err
	}
	routed, err := defaultRouteInterfaces()
	if err != nil {
		return nil, err
	}
	var links []Link
	for _, iface := range interfaces {
		device := filepath.Join("/sys/class/net", iface.Name, "device")
		vendor, err := os.ReadFile(filepath.Join(device, "vendor"))
		if os.IsNotExist(err) {
			continue // Virtual and non-PCI interfaces have no device/vendor.
		}
		if err != nil {
			return nil, fmt.Errorf("%s vendor: %w", iface.Name, err)
		}
		if strings.TrimSpace(string(vendor)) != "0x15b3" {
			continue
		}
		driver, err := os.Readlink(filepath.Join(device, "driver"))
		if err != nil {
			return nil, fmt.Errorf("%s driver: %w", iface.Name, err)
		}
		if filepath.Base(driver) != "mlx5_core" {
			continue
		}

		carrier, err := os.ReadFile(filepath.Join("/sys/class/net", iface.Name, "carrier"))
		if err != nil && !os.IsNotExist(err) {
			return nil, fmt.Errorf("%s carrier: %w", iface.Name, err)
		}
		addrs, subnets, err := privateIPv4(&iface)
		if err != nil {
			return nil, fmt.Errorf("%s addresses: %w", iface.Name, err)
		}
		link := classifyLink(iface.Name, iface.Index,
			iface.Flags&net.FlagUp != 0 && strings.TrimSpace(string(carrier)) == "1",
			addrs, routed[iface.Name], TransportNCCL)
		link.Subnets = subnets
		links = append(links, link)
	}
	return links, nil
}

func defaultRouteInterfaces() (map[string]bool, error) {
	routed := make(map[string]bool)
	file, err := os.Open("/proc/net/route")
	if err != nil {
		return nil, err
	}
	defer file.Close()
	if err := defaultRoutes(file, defaultRouteV4, routed); err != nil {
		return nil, err
	}
	file, err = os.Open("/proc/net/ipv6_route")
	if os.IsNotExist(err) {
		return routed, nil
	}
	if err != nil {
		return nil, err
	}
	defer file.Close()
	return routed, defaultRoutes(file, defaultRouteV6, routed)
}

// defaultRoutes adds the interface of each default route in a kernel route
// table to routed.
func defaultRoutes(table io.Reader, iface func(fields []string) string, routed map[string]bool) error {
	scanner := bufio.NewScanner(table)
	for scanner.Scan() {
		if name := iface(strings.Fields(scanner.Text())); name != "" {
			routed[name] = true
		}
	}
	return scanner.Err()
}

// defaultRouteV4 reads a /proc/net/route row: interface, destination, then
// the mask in the eighth field.
func defaultRouteV4(fields []string) string {
	if len(fields) >= 8 && fields[1] == "00000000" && fields[7] == "00000000" {
		return fields[0]
	}
	return ""
}

// defaultRouteV6 reads a /proc/net/ipv6_route row: destination, its prefix
// length as two hex digits, and the interface last.
func defaultRouteV6(fields []string) string {
	if len(fields) >= 10 && fields[0] == strings.Repeat("0", 32) && fields[1] == "00" {
		return fields[len(fields)-1]
	}
	return ""
}
