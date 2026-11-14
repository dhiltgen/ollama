package cluster

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/netip"
	"sync"
	"syscall"
	"time"
)

// Relay accepts a peer's connections on this device's end of that peer's
// private link and splices them to a service of rank 0 at upstream (loopback):
// the JACCL coordinator or the split's round control. Each binds one address,
// but on point-to-point links rank 0 has a different address toward each peer;
// relaying keeps these unauthenticated channels off every other network. It
// returns the relay port and runs until ctx ends.
func (node *Node) Relay(ctx context.Context, fingerprint, upstream string) (int, error) {
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return 0, err
	}
	listen := net.ListenConfig{Control: func(_ string, _ string, socket syscall.RawConn) error {
		return bindToDevice(socket, peer.link.Interface)
	}}
	listener, err := listen.Listen(ctx, "tcp4", net.JoinHostPort(peer.local.String(), "0"))
	if err != nil {
		return 0, err
	}
	go relayAccept(ctx, listener, peer.remote, upstream)
	return listener.Addr().(*net.TCPAddr).Port, nil
}

func relayAccept(ctx context.Context, listener net.Listener, remote netip.Addr, upstream string) {
	var conns sync.WaitGroup
	go func() {
		<-ctx.Done()
		listener.Close()
	}()
	defer conns.Wait()
	for {
		conn, err := listener.Accept()
		if err != nil {
			return
		}
		from, ok := conn.RemoteAddr().(*net.TCPAddr)
		if !ok || from.AddrPort().Addr().Unmap() != remote {
			conn.Close()
			continue
		}
		conns.Add(1)
		go func() {
			defer conns.Done()
			relay(ctx, conn, upstream)
		}()
	}
}

// relay waits for rank 0 to start listening (peers can connect first) and
// copies bytes both ways until either side closes or ctx ends.
func relay(ctx context.Context, downstream net.Conn, upstream string) {
	defer downstream.Close()
	var target net.Conn
	deadline := time.Now().Add(2 * time.Minute)
	for {
		var err error
		target, err = (&net.Dialer{Timeout: time.Second}).DialContext(ctx, "tcp4", upstream)
		if err == nil {
			break
		}
		if ctx.Err() != nil || time.Now().After(deadline) {
			slog.Warn("relay could not reach rank 0", "upstream", upstream, "error", err)
			return
		}
		select {
		case <-ctx.Done():
		case <-time.After(200 * time.Millisecond):
		}
	}
	defer target.Close()
	stop := context.AfterFunc(ctx, func() {
		downstream.Close()
		target.Close()
	})
	defer stop()
	done := make(chan struct{}, 2)
	pipe := func(dst, src net.Conn) {
		if _, err := io.Copy(dst, src); err != nil && !errors.Is(err, net.ErrClosed) {
			slog.Debug("coordinator relay closed", "error", err)
		}
		if tcp, ok := dst.(*net.TCPConn); ok {
			_ = tcp.CloseWrite()
		}
		done <- struct{}{}
	}
	go pipe(target, downstream)
	go pipe(downstream, target)
	<-done
	<-done
}
