package cluster

import (
	"bufio"
	"context"
	"errors"
	"net"
	"net/netip"
	"os"
	"strconv"
	"testing"
	"testing/synctest"
	"time"
)

// refusedRelay relays a peer's connection toward upstream, where nothing
// listens, and returns once the relay was refused there and waits to retry.
// It must run in a synctest bubble.
func refusedRelay(t *testing.T, upstream string) (peer net.Conn, cancel context.CancelFunc, done <-chan struct{}) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	peer, downstream := net.Pipe()
	t.Cleanup(func() { peer.Close() })
	returned := make(chan struct{})
	go func() {
		relay(ctx, downstream, upstream)
		close(returned)
	}()
	// The refused dial is real I/O, so this returns only once the relay waits on its timer.
	synctest.Wait()
	select {
	case <-returned:
		t.Fatal("the relay gave up on rank 0 after one refused connection")
	default:
	}
	return peer, cancel, returned
}

// Peers can connect before rank 0 listens: the relay holds the connection and
// keeps trying.
func TestRelayWaitsForRankZero(t *testing.T) {
	upstream := net.JoinHostPort("127.0.0.1", strconv.Itoa(closedPort(t)))
	synctest.Test(t, func(t *testing.T) {
		peer, _, _ := refusedRelay(t, upstream)
		rank0, err := net.Listen("tcp4", upstream)
		if err != nil {
			t.Fatal(err)
		}
		defer rank0.Close()
		deadline := time.Now().Add(testWait)
		if err := errors.Join(peer.SetDeadline(deadline), rank0.(*net.TCPListener).SetDeadline(deadline)); err != nil {
			t.Fatal(err)
		}
		if _, err := peer.Write([]byte("rank 2\n")); err != nil {
			t.Fatal(err)
		}
		accepted, err := rank0.Accept()
		if err != nil {
			t.Fatal(err)
		}
		defer accepted.Close()
		if err := accepted.SetDeadline(deadline); err != nil {
			t.Fatal(err)
		}
		line, err := bufio.NewReader(accepted).ReadString('\n')
		if err != nil || line != "rank 2\n" {
			t.Fatalf("rank 0 read %q, %v", line, err)
		}
		if _, err := accepted.Write([]byte("ok\n")); err != nil {
			t.Fatal(err)
		}
		reply, err := bufio.NewReader(peer).ReadString('\n')
		if err != nil || reply != "ok\n" {
			t.Fatalf("peer read %q, %v", reply, err)
		}
	})
}

func TestRelayStopsWaitingForRankZeroWhenItsRunEnds(t *testing.T) {
	upstream := net.JoinHostPort("127.0.0.1", strconv.Itoa(closedPort(t)))
	synctest.Test(t, func(t *testing.T) {
		_, cancel, done := refusedRelay(t, upstream)
		cancel()
		synctest.Wait()
		select {
		case <-done:
		default:
			t.Fatal("the relay kept waiting to redial rank 0 after its run ended")
		}
	})
}

// A relay listens on one peer's link and serves that peer only.
func TestRelayServesOnlyItsPeer(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	rank0, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer rank0.Close()
	deadline := time.Now().Add(testWait)
	if err := rank0.(*net.TCPListener).SetDeadline(deadline); err != nil {
		t.Fatal(err)
	}
	// connect dials a relay whose peer is at remote.
	connect := func(remote string) net.Conn {
		t.Helper()
		listener, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		go relayAccept(ctx, listener, netip.MustParseAddr(remote), rank0.Addr().String())
		conn, err := net.Dial("tcp4", listener.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { conn.Close() })
		if err := conn.SetDeadline(deadline); err != nil {
			t.Fatal(err)
		}
		return conn
	}

	stranger := connect("10.77.0.2")
	if _, err := stranger.Read(make([]byte, 1)); err == nil || errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("a connection from an address other than the peer's was not closed: %v", err)
	}

	peer := connect("127.0.0.1")
	if _, err := peer.Write([]byte("rank 2\n")); err != nil {
		t.Fatal(err)
	}
	accepted, err := rank0.Accept()
	if err != nil {
		t.Fatal(err)
	}
	defer accepted.Close()
	if err := accepted.SetDeadline(deadline); err != nil {
		t.Fatal(err)
	}
	line, err := bufio.NewReader(accepted).ReadString('\n')
	if err != nil || line != "rank 2\n" {
		t.Fatalf("rank 0 read %q, %v", line, err)
	}
	if _, err := accepted.Write([]byte("ok\n")); err != nil {
		t.Fatal(err)
	}
	reply, err := bufio.NewReader(peer).ReadString('\n')
	if err != nil || reply != "ok\n" {
		t.Fatalf("peer read %q, %v", reply, err)
	}
}
