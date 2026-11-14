package cluster

import (
	"context"
	"net"
	"syscall"
	"testing"
	"time"
)

func TestBindToDeviceRestrictsListener(t *testing.T) {
	listen := net.ListenConfig{Control: func(_ string, _ string, socket syscall.RawConn) error {
		return bindToDevice(socket, "lo0")
	}}
	listener, err := listen.Listen(context.Background(), "tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	conn, err := net.Dial("tcp4", listener.Addr().String())
	if err != nil {
		t.Fatalf("loopback dial to a lo0-bound listener: %v", err)
	}
	conn.Close()

	// A socket pinned to another interface must not fall back to loopback.
	if other := firstNonLoopbackUp(t); other != "" {
		dialer := net.Dialer{Timeout: 2 * time.Second, Control: func(_ string, _ string, socket syscall.RawConn) error {
			return bindToDevice(socket, other)
		}}
		if conn, err := dialer.Dial("tcp4", listener.Addr().String()); err == nil {
			conn.Close()
			t.Fatalf("socket bound to %s reached a loopback listener", other)
		}
	}

	if _, err := net.InterfaceByName("no-such-if0"); err == nil {
		t.Skip("unexpected interface name exists")
	}
	bad := net.ListenConfig{Control: func(_ string, _ string, socket syscall.RawConn) error {
		return bindToDevice(socket, "no-such-if0")
	}}
	if listener, err := bad.Listen(context.Background(), "tcp4", "127.0.0.1:0"); err == nil {
		listener.Close()
		t.Fatal("binding to a missing interface succeeded")
	}
}

func firstNonLoopbackUp(t *testing.T) string {
	interfaces, err := net.Interfaces()
	if err != nil {
		t.Fatal(err)
	}
	for _, iface := range interfaces {
		if iface.Flags&net.FlagUp != 0 && iface.Flags&net.FlagLoopback == 0 && iface.Flags&net.FlagRunning != 0 {
			return iface.Name
		}
	}
	return ""
}
