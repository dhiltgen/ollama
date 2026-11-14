package cluster

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

type memoryRankHost struct {
	rankBlobSelectionHost
	err error
}

func (h memoryRankHost) RankMemory(string, string) (uint64, uint64, error) {
	return 64 << 30, 60 << 30, h.err
}

func TestRankMemoryRequiresRunningOwnedRank(t *testing.T) {
	owner := testIdentity(t)
	other := testIdentity(t)
	certificate, err := owner.certificate()
	if err != nil {
		t.Fatal(err)
	}
	otherCertificate, err := other.certificate()
	if err != nil {
		t.Fatal(err)
	}
	trust := testTrust(t, owner, other)
	host := &memoryRankHost{}
	node := &Node{identity: testIdentity(t), trust: trust, rankHost: host, peers: map[string]*sighting{}}
	spec := testSpec()
	if err := node.ranks.prepare(owner.Fingerprint(), spec, nil); err != nil {
		t.Fatal(err)
	}
	request := func(cert *tls.Certificate, runID string) *http.Request {
		r := httptest.NewRequest(http.MethodGet, "/v1/ranks/"+runID+"/memory", nil)
		r.SetPathValue("runID", runID)
		if cert != nil {
			r.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{cert.Leaf}}
		}
		return r
	}
	call := func(cert *tls.Certificate, runID string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		node.handleRankMemory(w, request(cert, runID))
		return w
	}
	if got := call(nil, spec.RunID).Code; got != http.StatusUnauthorized {
		t.Fatalf("without TLS: HTTP %d, want 401", got)
	}
	if got := call(&otherCertificate, spec.RunID).Code; got != http.StatusNotFound {
		t.Fatalf("other trusted owner: HTTP %d, want 404", got)
	}
	if got := call(&certificate, spec.RunID).Code; got != http.StatusNotFound {
		t.Fatalf("prepared rank: HTTP %d, want 404", got)
	}
	if err := node.ranks.start(owner.Fingerprint(), spec); err != nil {
		t.Fatal(err)
	}
	if got := call(&certificate, "other-run").Code; got != http.StatusNotFound {
		t.Fatalf("different run: HTTP %d, want 404", got)
	}
	w := call(&certificate, spec.RunID)
	if w.Code != http.StatusOK {
		t.Fatalf("running rank: HTTP %d: %s", w.Code, w.Body.String())
	}
	var memory struct{ Total, VRAM uint64 }
	if err := json.Unmarshal(w.Body.Bytes(), &memory); err != nil {
		t.Fatal(err)
	}
	if memory.Total != 64<<30 || memory.VRAM != 60<<30 {
		t.Fatalf("rank memory = %+v, want 64/60 GiB", memory)
	}
	host.err = errors.New("runner unavailable")
	if got := call(&certificate, spec.RunID).Code; got != http.StatusServiceUnavailable {
		t.Fatalf("failed rank read: HTTP %d, want 503", got)
	}
	if err := trust.Revoke(owner.Fingerprint()); err != nil {
		t.Fatal(err)
	}
	if got := call(&certificate, spec.RunID).Code; got != http.StatusForbidden {
		t.Fatalf("revoked owner: HTTP %d, want 403", got)
	}
}

func TestStageOfLetsRankZeroLead(t *testing.T) {
	for size := 2; size <= MaxGroupSize; size++ {
		if got := StageOf(0, size); got != size-1 {
			t.Errorf("rank 0 of %d runs stage %d, want the last", size, got)
		}
		for rank := 1; rank < size; rank++ {
			if got := StageOf(rank, size); got != rank-1 {
				t.Errorf("rank %d of %d runs stage %d, want %d", rank, size, got, rank-1)
			}
		}
	}
}

type useRankHost struct {
	rankBlobSelectionHost
	gone     chan struct{}
	released chan struct{}
}

func (h useRankHost) UseRank(context.Context, string, string) (<-chan struct{}, func(), error) {
	return h.gone, func() { close(h.released) }, nil
}

// A peer holds its rank for a primary's request until the primary ends the
// call, and ends the call itself when the rank's runner exits.
func TestRankUseEndsWhenTheRankExits(t *testing.T) {
	owner := testIdentity(t)
	ownerCert, err := owner.certificate()
	if err != nil {
		t.Fatal(err)
	}
	trust := testTrust(t, owner)
	spec := testSpec()
	for _, exits := range []bool{true, false} {
		synctest.Test(t, func(t *testing.T) {
			host := useRankHost{gone: make(chan struct{}), released: make(chan struct{})}
			node := &Node{identity: testIdentity(t), trust: trust, rankHost: host, peers: map[string]*sighting{}}
			if err := node.ranks.prepare(owner.Fingerprint(), spec, nil); err != nil {
				t.Fatal(err)
			}
			if err := node.ranks.start(owner.Fingerprint(), spec); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			request := httptest.NewRequestWithContext(ctx, http.MethodPost, "/v1/ranks/"+spec.RunID+"/use", nil)
			request.SetPathValue("runID", spec.RunID)
			request.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{ownerCert.Leaf}}
			w := httptest.NewRecorder()
			done := make(chan struct{})
			go func() {
				node.handleRankUse(w, request)
				close(done)
			}()
			// ended settles the handler: it has returned or waits for the hold's end.
			ended := func() bool {
				synctest.Wait()
				select {
				case <-done:
					return true
				default:
					return false
				}
			}
			if ended() {
				t.Fatalf("exits=%v: the hold ended before the rank exited or the primary let go", exits)
			}
			if exits {
				close(host.gone)
			} else {
				cancel()
			}
			if !ended() {
				t.Fatalf("exits=%v: the hold outlived its end", exits)
			}
			select {
			case <-host.released:
			default:
				t.Errorf("exits=%v: the rank was not released", exits)
			}
			if w.Code != http.StatusOK {
				t.Errorf("exits=%v: hold returned HTTP %d", exits, w.Code)
			}
		})
	}
}

func TestRankMembersMustPlaceOwnerAndSelf(t *testing.T) {
	members := []RankMember{{Rank: 0, Hostname: "studio1", Fingerprint: "owner"}, {Rank: 1, Fingerprint: "other"}, {Rank: 2, Fingerprint: "self"}}
	start := func(rank int, model string, members []RankMember) RankStart {
		return RankStart{Spec: RankSpec{WorldSize: 3, Rank: rank}, Model: model, Members: members}
	}
	withID := func(id string) RankStart {
		valid := start(2, "gemma4:31b", members)
		valid.ModelID = id
		return valid
	}
	for _, tt := range []struct {
		name  string
		start RankStart
		ok    bool
	}{
		{"valid", start(2, "gemma4:31b", members), true},
		{"wrong own rank", start(1, "gemma4:31b", members), false},
		{"no model", start(2, "", members), false},
		{"short list", start(2, "gemma4:31b", members[:2]), false},
		{"owner not rank 0", start(2, "gemma4:31b", []RankMember{{Rank: 0, Fingerprint: "other"}, {Rank: 1, Fingerprint: "owner"}, {Rank: 2, Fingerprint: "self"}}), false},
		{"out of order", start(2, "gemma4:31b", []RankMember{{Rank: 0, Fingerprint: "owner"}, {Rank: 2, Fingerprint: "other"}, {Rank: 2, Fingerprint: "self"}}), false},
		{"unprintable hostname", start(2, "gemma4:31b", []RankMember{{Rank: 0, Fingerprint: "owner"}, {Rank: 1, Hostname: "\x1b[2Jstudio2", Fingerprint: "other"}, {Rank: 2, Fingerprint: "self"}}), false},
		{"unprintable model", start(2, "gemma4\x1b[2J:31b", members), false},
		{"listed ID", withID(strings.Repeat("ab", 32)), true},
		{"ID that is not hex", withID("\x1b[2Jab"), false},
		{"oversized ID", withID(strings.Repeat("a", 65)), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := checkRankMembers(tt.start, "owner", "self"); (err == nil) != tt.ok {
				t.Fatalf("checkRankMembers error = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

// yieldingRankHost notes whether a split load of this device had to yield
// while a rank start waited in it.
type yieldingRankHost struct {
	rankBlobSelectionHost
	panics  bool
	yielded bool
}

func (h *yieldingRankHost) StartRank(ctx context.Context, node *Node, _ string, _ RankStart) error {
	load, end := node.BeginSplitLoad(ctx)
	defer end()
	h.yielded = errors.Is(context.Cause(load), ErrYield)
	if h.panics {
		panic("runner launch failed")
	}
	return nil
}

func TestPanickingRankStartReleasesTheYield(t *testing.T) {
	owner, self := testIdentity(t), testIdentity(t)
	if owner.Fingerprint() > self.Fingerprint() {
		owner, self = self, owner
	}
	certificate, err := owner.certificate()
	if err != nil {
		t.Fatal(err)
	}
	spec := testSpec()
	body, err := json.Marshal(RankStart{
		Spec: spec, HostIP: testLinkRemote, Port: 7002, ControlPort: 7003, Parallel: 1,
		Transport: TransportNCCL, Model: "gemma4:31b",
		Members: []RankMember{{Rank: 0, Fingerprint: owner.Fingerprint()}, {Rank: 1, Fingerprint: self.Fingerprint()}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, panics := range []bool{false, true} {
		host := &yieldingRankHost{panics: panics}
		node := testNode(t, testTrust(t, owner), &sighting{
			fingerprint: owner.Fingerprint(), link: Link{Interface: "private0", Transport: TransportNCCL},
			local: netip.MustParseAddr(testLinkLocal), remote: netip.MustParseAddr(testLinkRemote),
			port: testLinkPort, bootID: testBoot, seen: time.Now(), authenticated: time.Now(),
		})
		node.identity, node.rankHost = self, host
		if err := node.ranks.prepare(owner.Fingerprint(), spec, nil); err != nil {
			t.Fatal(err)
		}
		request := httptest.NewRequest(http.MethodPost, "/v1/ranks/start", bytes.NewReader(body))
		request.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{certificate.Leaf}}
		w := httptest.NewRecorder()
		panicked := func() (recovered bool) {
			defer func() { recovered = recover() != nil }()
			node.handleRankStart(w, request)
			return false
		}()
		if panicked != panics || !host.yielded {
			t.Fatalf("panics=%v: the start did not wait in the runner as a lower key's (panicked=%v, yielded=%v): HTTP %d: %s",
				panics, panicked, host.yielded, w.Code, w.Body)
		}
		load, end := node.BeginSplitLoad(t.Context())
		if cause := context.Cause(load); cause != nil {
			t.Errorf("panics=%v: a split load begun after the rank start ended was told to yield: %v", panics, cause)
		}
		end()
	}
}

type stoppedRankHost struct {
	rankBlobSelectionHost
	stopped []string
}

func (h *stoppedRankHost) StopRank(owner, runID string) {
	h.stopped = append(h.stopped, owner+" "+runID)
}

// A primary that is lost stops renewing, and the rank it started here is
// stopped once the lease runs out.
func TestLapsedLeaseStopsTheRunningRank(t *testing.T) {
	host := &stoppedRankHost{}
	node := testNode(t, testTrust(t))
	node.rankHost = host
	running, prepared := testSpec(), testSpec()
	prepared.RunID = "run-2"
	for _, spec := range []RankSpec{running, prepared} {
		if err := node.ranks.prepare("primary", spec, nil); err != nil {
			t.Fatal(err)
		}
	}
	before := time.Now()
	if err := node.ranks.start("primary", running); err != nil {
		t.Fatal(err)
	}
	after := time.Now()

	node.stopExpiredRanks(before.Add(RankLease - time.Second))
	if len(host.stopped) != 0 || !node.ranks.running("primary", running.RunID) {
		t.Fatalf("a rank inside its lease was stopped: %v", host.stopped)
	}
	node.stopExpiredRanks(after.Add(RankLease))
	if want := []string{"primary " + running.RunID}; !slices.Equal(host.stopped, want) {
		t.Fatalf("at the end of the lease stopped %v, want %v", host.stopped, want)
	}
	if node.ranks.running("primary", running.RunID) {
		t.Fatal("a rank whose lease lapsed still counts as running")
	}
	node.stopExpiredRanks(after.Add(2 * RankLease))
	if len(host.stopped) != 1 {
		t.Fatalf("a lapsed rank was stopped again: %v", host.stopped)
	}
}

// A primary's hold on a peer's rank reports that it broke, whether the rank
// stopped or the peer went away, and stays quiet when the primary ends it.
func TestUsePeerReportsALostHold(t *testing.T) {
	identity := testIdentity(t)
	spec := testSpec()
	primary := func(t *testing.T, use http.HandlerFunc) *Node {
		t.Helper()
		mux := http.NewServeMux()
		mux.HandleFunc("POST /v1/ranks/"+spec.RunID+"/use", use)
		peer := fakePeer(t, identity, mux)
		peer.authenticated = time.Now()
		return testNode(t, testTrust(t, identity), peer)
	}
	held := func(w http.ResponseWriter) {
		w.WriteHeader(http.StatusOK)
		if err := http.NewResponseController(w).Flush(); err != nil {
			t.Errorf("flush: %v", err)
		}
	}

	for name, use := range map[string]http.HandlerFunc{
		"rank stopped": func(w http.ResponseWriter, _ *http.Request) { held(w) },
		"peer gone": func(w http.ResponseWriter, _ *http.Request) {
			held(w)
			conn, _, err := http.NewResponseController(w).Hijack()
			if err != nil {
				t.Errorf("hijack: %v", err)
				return
			}
			conn.Close()
		},
	} {
		t.Run(name, func(t *testing.T) {
			node := primary(t, use)
			release, lost, err := node.UsePeer(t.Context(), identity.Fingerprint(), spec.RunID)
			if err != nil {
				t.Fatal(err)
			}
			defer release()
			if err := waitFor(t, "the broken hold", lost); err == nil {
				t.Fatal("a hold that broke was reported without an error")
			}
		})
	}

	t.Run("released", func(t *testing.T) {
		ended := make(chan struct{})
		node := primary(t, func(w http.ResponseWriter, r *http.Request) {
			held(w)
			<-r.Context().Done()
			close(ended)
		})
		release, _, err := node.UsePeer(t.Context(), identity.Fingerprint(), spec.RunID)
		if err != nil {
			t.Fatal(err)
		}
		release()
		waitFor(t, "the peer to see the hold end", ended)

		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		broke := make(chan error, 1)
		awaitHoldEnd(ctx, &http.Response{Body: http.NoBody}, &http.Transport{}, broke)
		select {
		case err := <-broke:
			t.Fatalf("a hold the primary ended was reported lost: %v", err)
		default:
		}
	})

	t.Run("refused", func(t *testing.T) {
		node := primary(t, func(w http.ResponseWriter, _ *http.Request) {
			http.Error(w, "rank is not running", http.StatusNotFound)
		})
		if release, _, err := node.UsePeer(t.Context(), identity.Fingerprint(), spec.RunID); err == nil {
			release()
			t.Fatal("a hold the peer refused was reported as held")
		}
	})

	t.Run("silent peer", func(t *testing.T) {
		node := primary(t, func(http.ResponseWriter, *http.Request) {
			t.Error("a peer that had not answered for a lease was asked to hold a rank")
		})
		for _, peer := range node.peers {
			peer.authenticated = time.Now().Add(-RankLease)
		}
		if release, _, err := node.UsePeer(t.Context(), identity.Fingerprint(), spec.RunID); err == nil {
			release()
			t.Fatal("a peer that had not answered for a lease was used")
		}
	})
}
