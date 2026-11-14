package cluster

import (
	"net"
	"syscall"

	"golang.org/x/sys/unix"
)

// bindToDevice pins an IPv4 socket to one interface, so peer traffic cannot
// fall back to Wi-Fi or the management LAN if the private route changes.
func bindToDevice(socket syscall.RawConn, device string) error {
	iface, err := net.InterfaceByName(device)
	if err != nil {
		return err
	}
	var bindErr error
	if err := socket.Control(func(fd uintptr) {
		bindErr = unix.SetsockoptInt(int(fd), unix.IPPROTO_IP, unix.IP_BOUND_IF, iface.Index)
	}); err != nil {
		return err
	}
	return bindErr
}
