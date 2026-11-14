package cluster

import (
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/enbility/zeroconf/v3"
)

const (
	testLinkLocal  = "10.253.50.11"
	testLinkRemote = "10.253.50.12"
	testLinkPort   = 7001
)

func testLink() Link {
	return Link{Interface: "private0", Subnets: []netip.Prefix{netip.MustParsePrefix("10.253.50.0/24")}}
}

// testEntry is the mDNS record a peer process publishes for its addresses on testLink.
func testEntry(fingerprint, bootID string, remotes ...string) *zeroconf.ServiceEntry {
	entry := &zeroconf.ServiceEntry{Port: testLinkPort, Text: advertisement(fingerprint, bootID, "")}
	entry.Instance = "ollama-" + fingerprint[:12]
	for _, remote := range remotes {
		entry.AddrIPv4 = append(entry.AddrIPv4, net.ParseIP(remote))
	}
	return entry
}

func testLinkKey(fingerprint, remote string) string {
	return sightingKey(fingerprint, testLink().Interface, netip.MustParseAddr(remote), testLinkPort)
}

func TestNewOrRestartedSightingWakesRetry(t *testing.T) {
	link := testLink()
	node := &Node{identity: testIdentity(t), peers: make(map[string]*sighting), kick: make(chan struct{}, 1)}
	entry := testEntry(strings.Repeat("b", 64), "1111111111111111", testLinkRemote)
	woke := func() bool {
		select {
		case <-node.kick:
			return true
		default:
			return false
		}
	}
	local := netip.MustParseAddr(testLinkLocal)
	node.observe(link, local, entry)
	if !woke() {
		t.Fatal("a new peer waited for the retry tick")
	}
	node.observe(link, local, entry)
	if woke() {
		t.Fatal("a repeated advertisement woke the retry loop")
	}
	node.observe(link, local, testEntry(strings.Repeat("b", 64), "2222222222222222", testLinkRemote))
	if !woke() {
		t.Fatal("a restarted peer waited for the retry tick")
	}
}

// A peer answers a routes query from what it has already authenticated and
// leaves a requester it has not verified to the retry loop.
func TestRoutesAnswerFromCurrentState(t *testing.T) {
	requester := testIdentity(t)
	requesterCert, err := requester.certificate()
	if err != nil {
		t.Fatal(err)
	}
	var hellos atomic.Int32
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hellos.Add(1)
		helloHandler(requester)(w, r)
	}))
	server.TLS = &tls.Config{Certificates: []tls.Certificate{requesterCert}, ClientAuth: tls.RequireAnyClientCert}
	server.StartTLS()
	defer server.Close()
	// Not fakePeer: nothing here dials, so this runs where socket binding is unsupported.
	node := testNode(t, testTrust(t, requester), loopbackSighting(t, requester, server.Listener.Addr().(*net.TCPAddr).Port))

	request := httptest.NewRequest(http.MethodGet, "/v1/routes", nil)
	request.RemoteAddr = "127.0.0.1:40000"
	request.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{requesterCert.Leaf}}
	w := httptest.NewRecorder()
	node.handleRoutes(w, request)
	if w.Code != http.StatusOK {
		t.Fatalf("routes returned HTTP %d: %s", w.Code, w.Body)
	}
	var routes []PeerRoute
	if err := json.Unmarshal(w.Body.Bytes(), &routes); err != nil {
		t.Fatal(err)
	}
	if _, ok := routeTo(routes, requester.Fingerprint()); ok {
		t.Fatalf("routes %+v list a requester that was never authenticated", routes)
	}
	if n := hellos.Load(); n != 0 {
		t.Fatalf("the routes handler made %d outbound hellos", n)
	}
	select {
	case <-node.kick:
	default:
		t.Fatal("an unverified requester did not wake the retry loop")
	}
}

func TestPeerRestartNeedsFreshAuthentication(t *testing.T) {
	identity := testIdentity(t)
	link := testLink()
	local := netip.MustParseAddr(testLinkLocal)
	peerKey := strings.Repeat("a", 64)
	node := &Node{identity: identity, peers: make(map[string]*sighting)}
	node.observe(link, local, testEntry(peerKey, "1111111111111111", testLinkRemote))
	if len(node.peers) != 1 {
		t.Fatalf("observed %d peers, want 1", len(node.peers))
	}
	var peer *sighting
	for _, value := range node.peers {
		peer = value
	}
	peer.authenticated = time.Now()
	node.observe(link, local, testEntry(peerKey, "2222222222222222", testLinkRemote))
	if !peer.authenticated.IsZero() {
		t.Fatal("restarted peer retained the previous process's authentication")
	}
	if peer.bootID != "2222222222222222" {
		t.Fatalf("boot ID = %q, want new process", peer.bootID)
	}
}

func deliver(t *testing.T, records chan<- *zeroconf.ServiceEntry, entry *zeroconf.ServiceEntry) {
	t.Helper()
	select {
	case records <- entry:
	case <-time.After(testWait):
		t.Fatal("the watch stopped reading discovery")
	}
}

func TestRemovedRecordWithdrawsSighting(t *testing.T) {
	node := testNode(t, testTrust(t))
	link, local := testLink(), netip.MustParseAddr(testLinkLocal)
	silent, answering, bystander := strings.Repeat("a", 64), strings.Repeat("b", 64), strings.Repeat("c", 64)
	node.observe(link, local, testEntry(silent, testBoot, "10.253.50.12"))
	node.observe(link, local, testEntry(answering, testBoot, "10.253.50.13"))
	node.observe(link, local, testEntry(bystander, testBoot, "10.253.50.14"))
	held := node.peers[testLinkKey(answering, "10.253.50.13")]
	if held == nil || len(node.peers) != 3 {
		t.Fatalf("observed %d sightings, want 3", len(node.peers))
	}
	held.authenticated = time.Now()

	entries, removed := make(chan *zeroconf.ServiceEntry), make(chan *zeroconf.ServiceEntry)
	browsed, watched := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(watched)
		node.watch(link, local, entries, removed, browsed)
	}()
	deliver(t, removed, testEntry(silent, testBoot))
	deliver(t, removed, testEntry(answering, testBoot))
	close(browsed)
	waitFor(t, "the watch to end", watched)

	if _, ok := node.peers[testLinkKey(silent, "10.253.50.12")]; ok {
		t.Fatal("a removed record left its unauthenticated sighting behind")
	}
	if node.peers[testLinkKey(answering, "10.253.50.13")] != held || !held.unlisted {
		t.Fatal("a removed record dropped a sighting that still answers")
	}
	if peer := node.peers[testLinkKey(bystander, "10.253.50.14")]; peer == nil || peer.unlisted {
		t.Fatal("removing one record withdrew another device's sighting")
	}
	held.authenticated = time.Now().Add(-RankLease - time.Second)
	node.retryPeers()
	node.wg.Wait()
	if _, ok := node.peers[testLinkKey(answering, "10.253.50.13")]; ok {
		t.Fatal("a withdrawn sighting outlived its last answer")
	}
}

func TestNewerBootSupersedesOlderSightings(t *testing.T) {
	node := testNode(t, testTrust(t))
	link, local := testLink(), netip.MustParseAddr(testLinkLocal)
	second := Link{Interface: "private1", Subnets: []netip.Prefix{netip.MustParsePrefix("10.253.51.0/24")}}
	restarted, bystander := strings.Repeat("a", 64), strings.Repeat("b", 64)
	node.observe(link, local, testEntry(restarted, "1111111111111111", "10.253.50.12"))
	node.observe(second, netip.MustParseAddr("10.253.51.11"), testEntry(restarted, "1111111111111111", "10.253.51.12"))
	node.observe(link, local, testEntry(bystander, "1111111111111111", "10.253.50.13"))
	if len(node.peers) != 3 {
		t.Fatalf("observed %d sightings, want 3", len(node.peers))
	}
	for _, peer := range node.peers {
		peer.authenticated = time.Now()
	}

	node.observe(link, local, testEntry(restarted, "2222222222222222", "10.253.50.14"))
	for key, peer := range node.peers {
		if peer.fingerprint == restarted && peer.bootID != "2222222222222222" {
			t.Errorf("sighting %s of the process that exited was kept", key)
		}
	}
	current := node.peers[testLinkKey(restarted, "10.253.50.14")]
	if current == nil || !current.authenticated.IsZero() {
		t.Fatalf("the restarted process's sighting = %+v, want one that is not yet authenticated", current)
	}
	if peer := node.peers[testLinkKey(bystander, "10.253.50.13")]; peer == nil || !peer.live(time.Now()) {
		t.Fatal("one device's restart disturbed another device's sighting")
	}
}

func TestUnreachableTrustedPeerIsRetried(t *testing.T) {
	identity := testIdentity(t)
	var offline atomic.Bool
	var calls atomic.Int32
	offline.Store(true)
	peer := fakePeer(t, identity, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if offline.Load() {
			panic(http.ErrAbortHandler)
		}
		helloHandler(identity)(w, r)
	}))
	peer.seen = time.Now().Add(-time.Hour)
	node := testNode(t, testTrust(t, identity), peer)
	for attempt := range int32(2) {
		node.retryPeers()
		node.wg.Wait()
		if node.peers[peer.key()] != peer {
			t.Fatalf("attempt %d: a trusted peer that did not answer was dropped", attempt)
		}
		if calls.Load() != attempt+1 || peer.lastError == "" || peer.live(time.Now()) {
			t.Fatalf("attempt %d: %d hellos, last error %q, live %v", attempt, calls.Load(), peer.lastError, peer.live(time.Now()))
		}
	}
	offline.Store(false)
	node.retryPeers()
	node.wg.Wait()
	if !peer.live(time.Now()) || peer.lastError != "" {
		t.Fatalf("the peer answered but is not live: last error %q", peer.lastError)
	}
}

func TestOnlyAnAnsweredRefusalEndsAuthentication(t *testing.T) {
	retry := func(t *testing.T, identity *Identity, peer *sighting) {
		t.Helper()
		peer.authenticated = time.Now().Add(-helloEvery - time.Second)
		node := testNode(t, testTrust(t, identity), peer)
		node.retryPeers()
		node.wg.Wait()
		if peer.lastError == "" {
			t.Fatal("the failed hello was not recorded")
		}
	}
	t.Run("unreachable", func(t *testing.T) {
		identity := testIdentity(t)
		peer := deadPeer(t, identity)
		retry(t, identity, peer)
		if !peer.live(time.Now()) {
			t.Fatalf("a peer that could not be reached inside its lease lost its authentication: %s", peer.lastError)
		}
	})
	t.Run("refused", func(t *testing.T) {
		identity := testIdentity(t)
		peer := fakePeer(t, identity, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			http.Error(w, "untrusted peer", http.StatusForbidden)
		}))
		retry(t, identity, peer)
		if !peer.authenticated.IsZero() {
			t.Fatalf("a peer that refused the hello stayed authenticated: %s", peer.lastError)
		}
	})
	t.Run("another process", func(t *testing.T) {
		identity := testIdentity(t)
		peer := fakePeer(t, identity, helloHandler(identity))
		peer.bootID = "4444444444444444"
		retry(t, identity, peer)
		if !peer.authenticated.IsZero() {
			t.Fatalf("a hello from another process kept the authentication: %s", peer.lastError)
		}
	})
}

func TestPeerServerClosesIdleConnections(t *testing.T) {
	server := testNode(t, testTrust(t)).peerServer(Link{})
	if peerIdleTimeout <= 0 || server.IdleTimeout != peerIdleTimeout {
		t.Fatalf("idle timeout = %v, want %v", server.IdleTimeout, peerIdleTimeout)
	}
}

// pipeListener accepts in-memory connections without limit until it is closed.
type pipeListener struct{ closed chan struct{} }

func (l pipeListener) Accept() (net.Conn, error) {
	select {
	case <-l.closed:
		return nil, net.ErrClosed
	default:
	}
	conn, _ := net.Pipe()
	return conn, nil
}

func (l pipeListener) Close() error {
	close(l.closed)
	return nil
}

func (pipeListener) Addr() net.Addr { return &net.TCPAddr{} }

func TestPeerListenerCapsOpenConnections(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		listener := testNode(t, testTrust(t)).peerListener(pipeListener{make(chan struct{})})
		defer listener.Close()
		conns := make([]net.Conn, maxPeerConns)
		for i := range conns {
			conn, err := listener.Accept()
			if err != nil {
				t.Fatal(err)
			}
			conns[i] = conn
		}
		extra := make(chan net.Conn, 1)
		go func() {
			if conn, err := listener.Accept(); err == nil {
				extra <- conn
			}
		}()
		synctest.Wait()
		select {
		case conn := <-extra:
			conn.Close()
			t.Fatalf("the listener accepted more than %d open connections", maxPeerConns)
		default:
		}
		conns[0].Close()
		synctest.Wait()
		select {
		case conns[0] = <-extra:
		default:
			t.Fatal("closing a connection did not let the next one in")
		}
		for _, conn := range conns {
			conn.Close()
		}
	})
}

func strangerKey(i int) string {
	return fmt.Sprintf("%012x", i+1) + strings.Repeat("0", 52)
}

func TestFullTableEvictsOldestUntrustedSighting(t *testing.T) {
	link, local := testLink(), netip.MustParseAddr(testLinkLocal)
	start := time.Now().Add(-time.Hour)
	// fill adds sightings in order of age, oldest first.
	fill := func(node *Node, i int, fingerprint string) string {
		peer := &sighting{
			fingerprint: fingerprint, link: link, local: local,
			remote: netip.AddrFrom4([4]byte{10, 253, 50, byte(20 + i)}), port: testLinkPort,
			bootID: testBoot, instance: "ollama-" + fingerprint[:12], seen: start.Add(time.Duration(i) * time.Minute),
		}
		node.peers[peer.key()] = peer
		return peer.key()
	}
	newcomer := func(node *Node, i int) bool {
		remote := netip.AddrFrom4([4]byte{10, 253, 50, byte(200 + i)}).String()
		node.observe(link, local, testEntry(strangerKey(1000+i), testBoot, remote))
		return node.peers[testLinkKey(strangerKey(1000+i), remote)] != nil
	}

	t.Run("untrusted", func(t *testing.T) {
		logs := captureLogs(t)
		granted := testIdentity(t)
		node := testNode(t, testTrust(t, granted))
		grantedKey := fill(node, 0, granted.Fingerprint())
		oldest := fill(node, 1, strangerKey(1))
		for i := 2; i < maxSightings; i++ {
			fill(node, i, strangerKey(i))
		}
		if !newcomer(node, 0) {
			t.Fatal("a full table turned a newcomer away")
		}
		if node.peers[oldest] != nil {
			t.Fatal("the oldest untrusted sighting was not the one evicted")
		}
		if node.peers[grantedKey] == nil {
			t.Fatal("a trusted sighting was evicted")
		}
		if !newcomer(node, 1) {
			t.Fatal("a full table turned a second newcomer away")
		}
		if len(node.peers) != maxSightings {
			t.Fatalf("table holds %d sightings, want %d", len(node.peers), maxSightings)
		}
		if n := logs.count("cluster peer table is full"); n != 1 {
			t.Fatalf("a full table was reported %d times within a minute, want once", n)
		}
	})
	t.Run("all trusted", func(t *testing.T) {
		logs := captureLogs(t)
		granted := testIdentity(t)
		node := testNode(t, testTrust(t, granted))
		for i := range maxSightings {
			fill(node, i, granted.Fingerprint())
		}
		if newcomer(node, 0) || len(node.peers) != maxSightings {
			t.Fatalf("a table of trusted sightings made room for a stranger: %d sightings", len(node.peers))
		}
		if logs.count("cluster peer table is full") != 1 {
			t.Fatal("turning a newcomer away was not reported")
		}
	})
}

// Browse's sends do not watch the node's context, so the watch has to keep
// reading after Close until Browse returns.
func TestCloseReturnsWhileBrowseStillDelivers(t *testing.T) {
	node := testNode(t, testTrust(t))
	entries, removed := make(chan *zeroconf.ServiceEntry), make(chan *zeroconf.ServiceEntry)
	browsed := make(chan struct{})
	entry := testEntry(strings.Repeat("a", 64), testBoot, testLinkRemote)
	node.wg.Add(2)
	go func() {
		defer node.wg.Done()
		defer close(browsed)
		<-node.ctx.Done()
		for range 4 {
			entries <- entry
			removed <- entry
		}
	}()
	go func() {
		defer node.wg.Done()
		node.watch(testLink(), netip.MustParseAddr(testLinkLocal), entries, removed, browsed)
	}()
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		node.Close()
	}()
	waitFor(t, "Close to return", closed)
}

func TestOversizedPeerResponseIsRefused(t *testing.T) {
	read := func(size int) ([]byte, error) {
		return readPeerResponse(&http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader(strings.Repeat("x", size))),
		})
	}
	if body, err := read(maxPeerResponse); err != nil || len(body) != maxPeerResponse {
		t.Errorf("a response of the largest allowed size read %d bytes: %v", len(body), err)
	}
	if _, err := read(maxPeerResponse + 1); err == nil || !strings.Contains(err.Error(), "larger than") {
		t.Errorf("a response one byte over the limit: %v", err)
	}

	routes, err := json.Marshal(make([]PeerRoute, 2048))
	if err != nil {
		t.Fatal(err)
	}
	if len(routes) <= maxPeerResponse {
		t.Fatalf("test body is %d bytes, not over the %d limit", len(routes), maxPeerResponse)
	}
	identity := testIdentity(t)
	peer := fakePeer(t, identity, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(routes)
	}))
	peer.authenticated = time.Now()
	node := testNode(t, testTrust(t, identity), peer)
	_, err = node.PeerRoutes(identity.Fingerprint())
	var syntax *json.SyntaxError
	if err == nil || errors.As(err, &syntax) || !strings.Contains(err.Error(), "larger than") {
		t.Fatalf("an oversized routes answer: %v, want the too-large error", err)
	}
}

func TestAuthenticatedTrafficOnlyRefreshesKnownRoute(t *testing.T) {
	remote := netip.MustParseAddr("10.253.50.12")
	peer := &sighting{
		fingerprint:   "trusted-key",
		remote:        remote,
		authenticated: time.Now().Add(-time.Minute),
	}
	node := &Node{peers: map[string]*sighting{"route": peer}}
	node.recordPeerTraffic("other-key", remote)
	if time.Since(peer.authenticated) < 30*time.Second {
		t.Fatal("traffic from another key refreshed the route")
	}
	node.recordPeerTraffic("trusted-key", netip.MustParseAddr("10.253.50.13"))
	if time.Since(peer.authenticated) < 30*time.Second {
		t.Fatal("traffic from another address refreshed the route")
	}
	node.recordPeerTraffic("trusted-key", remote)
	if time.Since(peer.authenticated) > time.Second {
		t.Fatal("authenticated traffic did not refresh the route")
	}
	peer.authenticated = time.Time{}
	node.recordPeerTraffic("trusted-key", remote)
	if !peer.authenticated.IsZero() {
		t.Fatal("traffic authenticated an unverified route")
	}
}
