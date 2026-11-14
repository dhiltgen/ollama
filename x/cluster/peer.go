package cluster

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/netip"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/enbility/zeroconf/v3"
	"golang.org/x/net/netutil"
)

// DefaultPort is where the peer service listens, on private links only.
const DefaultPort = 11435

const (
	peerService     = "_ollama-cluster._tcp"
	protocolVersion = 1

	// TXT keys of the mDNS advertisement.
	txtVersion = "version="
	txtKey     = "key="
	txtBoot    = "boot="
	txtHost    = "host="

	bootIDBytes = 8

	retryEvery = 5 * time.Second
	// helloEvery leaves a failed hello two more tries inside RankLease.
	helloEvery = 10 * time.Second

	maxSightings    = 64
	maxPeerConns    = 256
	peerIdleTimeout = 30 * time.Second
	// maxPeerResponse holds the routes or devices of a full sighting table.
	maxPeerResponse  = 64 << 10
	maxPeerErrorText = 4096
)

type Config struct {
	Identity *Identity
	Trust    *TrustStore
	Links    []Link
	Port     int
	Ranks    RankHost
	Forward  ForwardFunc
}

type PeerStatus struct {
	Fingerprint string `json:"fingerprint"`
	// Hostname is the peer's authenticated name, or its advertised one until
	// it authenticates.
	Hostname      string    `json:"hostname,omitempty"`
	Transport     string    `json:"transport,omitempty"`
	Interface     string    `json:"interface"`
	Address       string    `json:"address"`
	Trusted       bool      `json:"trusted"`
	Authenticated bool      `json:"authenticated"`
	LastSeen      time.Time `json:"last_seen"`
	LastError     string    `json:"last_error,omitempty"`
}

type Status struct {
	Hostname    string `json:"hostname,omitempty"`
	Fingerprint string `json:"fingerprint"`
	// Error is why the peer service is not running.
	Error string       `json:"error,omitempty"`
	Links []Link       `json:"links"`
	Peers []PeerStatus `json:"peers"`
	// Nodes and Runs are filled by the daemon, which owns the scheduler.
	Nodes []NodeStatus `json:"nodes,omitempty"`
	Runs  []RunStatus  `json:"runs,omitempty"`
}

// NodeStatus is the GPUs of this device or of a connected peer.
type NodeStatus struct {
	Hostname    string   `json:"hostname,omitempty"`
	Fingerprint string   `json:"fingerprint,omitempty"`
	Devices     []Device `json:"devices,omitempty"`
	Error       string   `json:"error,omitempty"`
}

type hello struct {
	Version     int    `json:"version"`
	Fingerprint string `json:"fingerprint"`
	BootID      string `json:"boot_id"`
	// Transport and RDMADevice describe the responder's end of the link that
	// served this hello.
	Transport  string `json:"transport"`
	RDMADevice string `json:"rdma_device,omitempty"`
	Hostname   string `json:"hostname,omitempty"`
}

type sighting struct {
	fingerprint string
	hostname    string
	link        Link
	local       netip.Addr
	remote      netip.Addr
	port        int
	bootID      string
	// instance is the mDNS record that listed this sighting; unlisted is set
	// once discovery has withdrawn it while the peer still answered.
	instance      string
	unlisted      bool
	remoteRDMA    string
	seen          time.Time
	authenticated time.Time
	lastError     string
	inflight      bool
}

func sightingKey(fingerprint, iface string, remote netip.Addr, port int) string {
	return fingerprint + "/" + iface + "/" + remote.String() + "/" + strconv.Itoa(port)
}

func (peer *sighting) key() string {
	return sightingKey(peer.fingerprint, peer.link.Interface, peer.remote, peer.port)
}

// live reports whether the peer's last authenticated answer is inside the lease.
func (peer *sighting) live(now time.Time) bool {
	return !peer.authenticated.IsZero() && now.Sub(peer.authenticated) < RankLease
}

type Node struct {
	identity *Identity
	hostname string
	trust    *TrustStore
	links    []Link
	bootID   string
	ctx      context.Context //nolint:containedctx // One lifetime for this node's listeners, discovery, and retry loop.
	cancel   context.CancelFunc
	servers  []*http.Server
	mdns     []*zeroconf.Server
	mu       sync.Mutex
	peers    map[string]*sighting
	// fullLogged is when a full sighting table was last reported; guarded by mu.
	fullLogged time.Time
	// kick wakes the retry loop when a peer needs contact before the next tick.
	kick     chan struct{}
	ranks    rankReservations
	rankHost RankHost
	splits   splitLoads
	forward  ForwardFunc
	wg       sync.WaitGroup
	once     sync.Once
}

func Start(parent context.Context, config Config) (*Node, error) {
	if config.Identity == nil || config.Trust == nil || config.Port < 0 || config.Port > 65535 {
		return nil, errors.New("invalid cluster peer configuration")
	}
	boot := make([]byte, bootIDBytes)
	if _, err := rand.Read(boot); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(parent)
	node := &Node{
		identity: config.Identity,
		hostname: Hostname(),
		trust:    config.Trust,
		links:    config.Links,
		bootID:   hex.EncodeToString(boot),
		ctx:      ctx,
		cancel:   cancel,
		peers:    make(map[string]*sighting),
		kick:     make(chan struct{}, 1),
		rankHost: config.Ranks,
		forward:  config.Forward,
	}
	for _, link := range config.Links {
		if link.State != LinkReady || len(link.Addresses) == 0 {
			continue
		}
		if err := node.startLink(link, link.Addresses[0], config.Port); err != nil {
			node.Close()
			return nil, err
		}
	}
	if len(node.servers) > 0 {
		node.wg.Add(1)
		go node.retryLoop()
	}
	return node, nil
}

func (node *Node) startLink(link Link, address netip.Addr, port int) error {
	iface, err := net.InterfaceByIndex(link.Index)
	if err != nil || iface.Name != link.Interface {
		return fmt.Errorf("private interface %s changed before listening", link.Interface)
	}
	listen := net.ListenConfig{Control: func(_ string, _ string, socket syscall.RawConn) error {
		return bindToDevice(socket, link.Interface)
	}}
	listener, err := listen.Listen(node.ctx, "tcp4", net.JoinHostPort(address.String(), strconv.Itoa(port)))
	if err != nil {
		return fmt.Errorf("listen on private link %s: %w", link.Interface, err)
	}
	actualPort := listener.Addr().(*net.TCPAddr).Port
	server := node.peerServer(link)
	node.servers = append(node.servers, server)
	node.wg.Add(1)
	go func() {
		defer node.wg.Done()
		if err := server.Serve(node.peerListener(listener)); err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Warn("cluster peer listener stopped", "interface", link.Interface, "error", err)
		}
	}()

	name := "ollama-" + node.identity.Fingerprint()[:12] + "-" + strconv.Itoa(link.Index)
	registration, err := zeroconf.RegisterProxy(name, peerService, "local.", actualPort,
		name, []string{address.String()},
		advertisement(node.identity.Fingerprint(), node.bootID, node.hostname),
		[]net.Interface{*iface})
	if err != nil {
		server.Close()
		return fmt.Errorf("advertise on %s: %w", link.Interface, err)
	}
	node.mdns = append(node.mdns, registration)
	entries := make(chan *zeroconf.ServiceEntry, 16)
	removed := make(chan *zeroconf.ServiceEntry, 16)
	browsed := make(chan struct{})
	node.wg.Add(2)
	go func() {
		defer node.wg.Done()
		defer close(browsed)
		if err := zeroconf.Browse(node.ctx, peerService, "local.", entries, removed,
			zeroconf.SelectIfaces([]net.Interface{*iface}), zeroconf.SelectIPTraffic(zeroconf.IPv4)); err != nil && node.ctx.Err() == nil {
			slog.Warn("cluster peer browse stopped", "interface", link.Interface, "error", err)
		}
	}()
	go func() {
		defer node.wg.Done()
		node.watch(link, address, entries, removed, browsed)
	}()
	slog.Info("cluster peer listening", "interface", link.Interface, "address", listener.Addr(), "fingerprint", node.identity.Fingerprint())
	return nil
}

// peerServer serves one link's peer routes. It sets no read or write
// deadline: rank start is a long poll, use is a held stream, and blobs are
// long.
func (node *Node) peerServer(link Link) *http.Server {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/hello", func(w http.ResponseWriter, request *http.Request) {
		if _, ok := node.requestPeer(w, request); !ok {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(hello{protocolVersion, node.identity.Fingerprint(), node.bootID, link.Transport, link.RDMADevice, node.hostname})
	})
	mux.HandleFunc("POST /v1/ranks/prepare", node.handleRankPrepare)
	mux.HandleFunc("POST /v1/ranks/abort", node.handleRankAbort)
	mux.HandleFunc("POST /v1/ranks/renew", node.handleRankRenew)
	mux.HandleFunc("POST /v1/ranks/start", node.handleRankStart)
	mux.HandleFunc("GET /v1/ranks/{runID}/ready", node.handleRankReady)
	mux.HandleFunc("GET /v1/ranks/{runID}/memory", node.handleRankMemory)
	mux.HandleFunc("POST /v1/ranks/{runID}/use", node.handleRankUse)
	mux.HandleFunc("GET /v1/blobs/{digest}", node.handleBlob)
	mux.HandleFunc("GET /v1/models/{digest}/manifest", node.handleModelManifest)
	mux.HandleFunc("POST /v1/api/{endpoint}", node.handleForward)
	mux.HandleFunc("GET /v1/routes", node.handleRoutes)
	mux.HandleFunc("GET /v1/capacity", node.handleCapacity)
	return &http.Server{Handler: mux, ReadHeaderTimeout: 3 * time.Second, IdleTimeout: peerIdleTimeout}
}

// peerListener caps a link's open connections and asks each for a device key.
func (node *Node) peerListener(listener net.Listener) net.Listener {
	return tls.NewListener(netutil.LimitListener(listener, maxPeerConns), &tls.Config{
		MinVersion: tls.VersionTLS13,
		ClientAuth: tls.RequireAnyClientCert,
		GetCertificate: func(*tls.ClientHelloInfo) (*tls.Certificate, error) {
			certificate, err := node.identity.certificate()
			return &certificate, err
		},
		// Any proven device key may connect; every handler requires trust.
		VerifyConnection: func(state tls.ConnectionState) error {
			_, err := peerFingerprint(state)
			return err
		},
	})
}

func (node *Node) verifyConnection(expected string) func(tls.ConnectionState) error {
	return func(state tls.ConnectionState) error {
		fingerprint, err := peerFingerprint(state)
		if err != nil {
			return err
		}
		if expected != "" && fingerprint != expected {
			return errors.New("peer key differs from discovery hint")
		}
		if !node.trusted(fingerprint) {
			return fmt.Errorf("untrusted peer key %s", fingerprint)
		}
		return nil
	}
}

// advertisement is the TXT record a node publishes; parseAdvertisement reads it.
func advertisement(fingerprint, bootID, hostname string) []string {
	return []string{txtVersion + strconv.Itoa(protocolVersion), txtKey + fingerprint, txtBoot + bootID, txtHost + hostname}
}

func parseAdvertisement(text []string) (fingerprint, bootID, hostname string, ok bool) {
	if textValue(text, txtVersion) != strconv.Itoa(protocolVersion) {
		return "", "", "", false
	}
	fingerprint, err := normalizeFingerprint(textValue(text, txtKey))
	if err != nil {
		return "", "", "", false
	}
	bootID = textValue(text, txtBoot)
	if len(bootID) != hex.EncodedLen(bootIDBytes) {
		return "", "", "", false
	}
	return fingerprint, bootID, cleanHostname(textValue(text, txtHost)), true
}

func textValue(items []string, prefix string) string {
	for _, item := range items {
		if value, ok := strings.CutPrefix(item, prefix); ok {
			return value
		}
	}
	return ""
}

// watch feeds a link's discovery into the sighting table until Browse has
// returned. It keeps receiving after the node is cancelled: Browse's sends
// do not watch the context, so an unread channel would block it for good.
func (node *Node) watch(link Link, local netip.Addr, entries, removed <-chan *zeroconf.ServiceEntry, browsed <-chan struct{}) {
	for {
		select {
		case entry, ok := <-entries:
			if !ok {
				entries = nil
				continue
			}
			node.observe(link, local, entry)
		case entry, ok := <-removed:
			if !ok {
				removed = nil
				continue
			}
			node.forget(link, entry)
		case <-browsed:
			return
		}
	}
}

// observe records the sightings one mDNS record lists. Discovery delivers a
// record again only when it changes, so a listed sighting never ages out.
func (node *Node) observe(link Link, local netip.Addr, entry *zeroconf.ServiceEntry) {
	if entry == nil || entry.Port < 1 || entry.Port > 65535 {
		return
	}
	fingerprint, bootID, hostname, ok := parseAdvertisement(entry.Text)
	if !ok || fingerprint == node.identity.Fingerprint() {
		return
	}
	now := time.Now()
	listed := make(map[string]bool, len(entry.AddrIPv4))
	changed := false
	node.mu.Lock()
	for _, ip := range entry.AddrIPv4 {
		remote, ok := netip.AddrFromSlice(ip)
		if !ok {
			continue
		}
		remote = remote.Unmap()
		if remote == local || !sameLinkSubnet(link, remote) {
			continue
		}
		key := sightingKey(fingerprint, link.Interface, remote, entry.Port)
		peer := node.peers[key]
		if peer == nil {
			if !node.makeRoomLocked(now) {
				continue
			}
			peer = &sighting{fingerprint: fingerprint, link: link, local: local, remote: remote, port: entry.Port}
			node.peers[key] = peer
		}
		if peer.bootID != bootID {
			peer.authenticated = time.Time{}
			peer.lastError = ""
			changed = true
		}
		if peer.authenticated.IsZero() {
			peer.hostname = hostname
		}
		peer.bootID, peer.instance, peer.unlisted, peer.seen = bootID, entry.Instance, false, now
		listed[key] = true
	}
	for key, peer := range node.peers {
		switch {
		case listed[key]:
		case peer.fingerprint == fingerprint && peer.bootID != bootID:
			// The device restarted; nothing of its earlier process is left.
			delete(node.peers, key)
		case peer.link.Interface == link.Interface && peer.instance == entry.Instance:
			node.withdrawLocked(key, now)
		}
	}
	node.mu.Unlock()
	if changed {
		node.wake()
	}
}

// forget handles the browser's report that a record is gone.
func (node *Node) forget(link Link, entry *zeroconf.ServiceEntry) {
	if entry == nil {
		return
	}
	now := time.Now()
	node.mu.Lock()
	defer node.mu.Unlock()
	for key, peer := range node.peers {
		if peer.link.Interface == link.Interface && peer.instance == entry.Instance {
			node.withdrawLocked(key, now)
		}
	}
}

// withdrawLocked drops a sighting discovery no longer lists. One that still
// answers stays until its last answer lapses, so a lost record cannot end a
// run.
func (node *Node) withdrawLocked(key string, now time.Time) {
	if peer := node.peers[key]; peer.live(now) {
		peer.unlisted = true
		return
	}
	delete(node.peers, key)
}

// makeRoomLocked reports whether the table can take another sighting. Records
// arrive unauthenticated, so a full table gives up its oldest untrusted
// sighting rather than turn a newcomer away.
func (node *Node) makeRoomLocked(now time.Time) bool {
	if len(node.peers) < maxSightings {
		return true
	}
	granted, _ := node.trust.Grants()
	oldest := ""
	for key, peer := range node.peers {
		if slices.Contains(granted, peer.fingerprint) {
			continue
		}
		if oldest == "" || peer.seen.Before(node.peers[oldest].seen) {
			oldest = key
		}
	}
	if now.Sub(node.fullLogged) >= time.Minute {
		node.fullLogged = now
		slog.Warn("cluster peer table is full", "limit", maxSightings, "evicted", oldest != "")
	}
	if oldest == "" {
		return false
	}
	delete(node.peers, oldest)
	return true
}

// wake asks the retry loop to contact peers now rather than at its next tick.
func (node *Node) wake() {
	select {
	case node.kick <- struct{}{}:
	default:
	}
}

func sameLinkSubnet(link Link, remote netip.Addr) bool {
	for _, subnet := range link.Subnets {
		if subnet.Contains(remote) {
			return true
		}
	}
	return false
}

func (node *Node) retryLoop() {
	defer node.wg.Done()
	ticker := time.NewTicker(retryEvery)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			node.retryPeers()
			node.stopExpiredRanks(time.Now())
		case <-node.kick:
			node.retryPeers()
		case <-node.ctx.Done():
			return
		}
	}
}

func (node *Node) stopExpiredRanks(now time.Time) {
	if node.rankHost == nil {
		return
	}
	for _, expired := range node.ranks.expiredRunning(now) {
		slog.Warn("peer rank lease expired", "run_id", expired.key.runID)
		node.rankHost.StopRank(expired.owner, expired.key.runID)
	}
}

func (node *Node) retryPeers() {
	var pending []*sighting
	now := time.Now()
	node.mu.Lock()
	for key, peer := range node.peers {
		if peer.unlisted && !peer.live(now) {
			delete(node.peers, key)
			continue
		}
		if !peer.inflight && now.Sub(peer.authenticated) > helloEvery && node.trusted(peer.fingerprint) {
			peer.inflight = true
			copy := *peer
			pending = append(pending, &copy)
		}
	}
	node.mu.Unlock()
	for _, peer := range pending {
		node.wg.Add(1)
		go func() {
			defer node.wg.Done()
			node.authenticate(peer)
		}()
	}
}

// authenticate contacts a copy of a sighting and records the outcome on the
// sighting it was copied from.
func (node *Node) authenticate(peer *sighting) {
	reply, answered, err := node.contact(peer)
	node.mu.Lock()
	defer node.mu.Unlock()
	current := node.peers[peer.key()]
	if current == nil {
		return
	}
	current.inflight = false
	if current.bootID != peer.bootID {
		return
	}
	switch {
	case err == nil:
		current.authenticated = time.Now()
		current.seen = current.authenticated
		current.lastError = ""
		current.remoteRDMA = reply.RDMADevice
		current.hostname = reply.Hostname
	case current.authenticated.After(peer.authenticated):
	case answered:
		current.authenticated = time.Time{}
		current.lastError = err.Error()
	default:
		// An unreachable peer keeps its last answer until the lease lapses.
		current.lastError = err.Error()
	}
}

// Authenticated traffic keeps a known private route live during long model
// transfers, even when a separate discovery hello is delayed by I/O. Traffic
// from a peer with a route that is not live wakes the retry loop, so both
// ends see the link at about the same time.
func (node *Node) recordPeerTraffic(fingerprint string, remote netip.Addr) {
	node.mu.Lock()
	now := time.Now()
	unverified := false
	for _, peer := range node.peers {
		if peer.fingerprint != fingerprint {
			continue
		}
		if !peer.authenticated.IsZero() && peer.remote == remote {
			peer.authenticated = now
			peer.seen = now
			peer.lastError = ""
		} else if !peer.live(now) {
			unverified = true
		}
	}
	node.mu.Unlock()
	if unverified {
		node.wake()
	}
}

// contact authenticates a sighting and returns the peer's hello on it.
// answered reports that a failure is the peer's own reply rather than a
// failure to reach it.
func (node *Node) contact(peer *sighting) (reply hello, answered bool, err error) {
	body, status, err := node.call(peer, http.MethodGet, "/v1/hello", nil)
	if err != nil {
		return hello{}, false, err
	}
	if status != http.StatusOK {
		return hello{}, true, fmt.Errorf("peer hello returned HTTP %d: %s", status, body)
	}
	if err := json.Unmarshal(body, &reply); err != nil {
		return hello{}, true, err
	}
	if reply.Version != protocolVersion || reply.Fingerprint != peer.fingerprint || reply.BootID != peer.bootID {
		return hello{}, true, errors.New("peer hello did not match discovery identity and version")
	}
	if reply.Transport != peer.link.Transport || (reply.Transport == TransportJACCL) != (reply.RDMADevice != "") {
		return hello{}, true, fmt.Errorf("peer link transport %q does not match local %q", reply.Transport, peer.link.Transport)
	}
	reply.Hostname = cleanHostname(reply.Hostname)
	return reply, true, nil
}

func (node *Node) call(peer *sighting, method, path string, payload []byte) ([]byte, int, error) {
	return node.callPeer(node.ctx, peer, method, path, payload, 5*time.Second)
}

// callPeer makes one control call on a sighting; timeout 0 leaves ctx to end it.
func (node *Node) callPeer(ctx context.Context, peer *sighting, method, path string, payload []byte, timeout time.Duration) ([]byte, int, error) {
	endpoint := net.JoinHostPort(peer.remote.String(), strconv.Itoa(peer.port))
	client, transport, err := node.peerClient(peer, timeout)
	if err != nil {
		return nil, 0, err
	}
	defer transport.CloseIdleConnections()
	request, err := http.NewRequestWithContext(ctx, method, "https://"+endpoint+path, bytes.NewReader(payload))
	if err != nil {
		return nil, 0, err
	}
	if payload != nil {
		request.Header.Set("Content-Type", "application/json")
	}
	response, err := client.Do(request)
	if err != nil {
		return nil, 0, err
	}
	defer response.Body.Close()
	body, err := readPeerResponse(response)
	return body, response.StatusCode, err
}

// readPeerResponse reads a control call's answer. An error status carries
// only text to quote; any other answer must arrive whole.
func readPeerResponse(response *http.Response) ([]byte, error) {
	if response.StatusCode >= http.StatusBadRequest {
		return io.ReadAll(io.LimitReader(response.Body, maxPeerErrorText))
	}
	body, err := io.ReadAll(io.LimitReader(response.Body, maxPeerResponse+1))
	if err == nil && len(body) > maxPeerResponse {
		return nil, fmt.Errorf("peer response is larger than %d bytes", maxPeerResponse)
	}
	return body, err
}

// peerClient pins the peer's device key and requires it to be trusted.
func (node *Node) peerClient(peer *sighting, timeout time.Duration) (*http.Client, *http.Transport, error) {
	certificate, err := node.identity.certificate()
	if err != nil {
		return nil, nil, err
	}
	transport := &http.Transport{
		TLSClientConfig: &tls.Config{
			MinVersion:         tls.VersionTLS13,
			Certificates:       []tls.Certificate{certificate},
			InsecureSkipVerify: true, // VerifyConnection pins the peer device key, not a CA or DNS name.
			VerifyConnection:   node.verifyConnection(peer.fingerprint),
		},
		DialContext: (&net.Dialer{
			LocalAddr: &net.TCPAddr{IP: net.IP(peer.local.AsSlice())},
			Timeout:   3 * time.Second,
			Control: func(_ string, _ string, socket syscall.RawConn) error {
				return bindToDevice(socket, peer.link.Interface)
			},
		}).DialContext,
	}
	return &http.Client{Transport: transport, Timeout: timeout}, transport, nil
}

// Self is this device as a run member at rank.
func (node *Node) Self(rank int) RankMember {
	return RankMember{Rank: rank, Hostname: node.hostname, Fingerprint: node.identity.Fingerprint()}
}

func (node *Node) Status() Status {
	status := Status{Hostname: node.hostname, Fingerprint: node.identity.Fingerprint(), Links: append([]Link(nil), node.links...)}
	now := time.Now()
	node.mu.Lock()
	for _, peer := range node.peers {
		status.Peers = append(status.Peers, PeerStatus{
			Fingerprint:   peer.fingerprint,
			Hostname:      peer.hostname,
			Transport:     peer.link.Transport,
			Interface:     peer.link.Interface,
			Address:       net.JoinHostPort(peer.remote.String(), strconv.Itoa(peer.port)),
			Authenticated: peer.live(now),
			LastSeen:      peer.seen,
			LastError:     peer.lastError,
		})
	}
	node.mu.Unlock()
	for i := range status.Peers {
		status.Peers[i].Trusted = node.trusted(status.Peers[i].Fingerprint)
		status.Peers[i].Authenticated = status.Peers[i].Authenticated && status.Peers[i].Trusted
	}
	sort.Slice(status.Peers, func(i, j int) bool {
		a, b := status.Peers[i], status.Peers[j]
		return a.Fingerprint+a.Interface+a.Address < b.Fingerprint+b.Interface+b.Address
	})
	return status
}

func (node *Node) Close() {
	node.once.Do(func() {
		node.cancel()
		if node.rankHost != nil {
			node.rankHost.CloseRanks()
		}
		for _, registration := range node.mdns {
			registration.Shutdown()
		}
		for _, server := range node.servers {
			_ = server.Close()
		}
		node.wg.Wait()
	})
}
