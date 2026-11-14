package server

import (
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/x/cluster"
)

func TestSumResidentMemory(t *testing.T) {
	total, vram, err := sumResidentMemory([]residentMemory{{total: 40 << 30, vram: 38 << 30}, {total: 50 << 30, vram: 48 << 30}, {total: 60 << 30, vram: 58 << 30}})
	if err != nil || total != 150<<30 || vram != 144<<30 {
		t.Fatalf("three-rank memory = %d, %d, %v; want 150/144 GiB", total, vram, err)
	}
	for _, ranks := range [][]residentMemory{
		{{total: math.MaxInt64}, {total: 1}},
		{{vram: math.MaxInt64}, {vram: 1}},
	} {
		if total, vram, err := sumResidentMemory(ranks); err == nil || total != 0 || vram != 0 {
			t.Fatalf("overflow memory = %d, %d, %v; want zero sizes and error", total, vram, err)
		}
	}
}

func TestClusterStatusListsThisDevicesGPUs(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_CLUSTER", "1")
	sched := InitScheduler(t.Context())
	sched.getGpuFn = getGpuFn
	sched.getSystemInfoFn = getSystemInfoFn
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest(http.MethodGet, "/api/cluster/status", nil)
	(&Server{sched: sched}).ClusterStatusHandler(c)

	var body struct {
		Status cluster.Status `json:"status"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatalf("body %q: %v", w.Body.String(), err)
	}
	want := []cluster.NodeStatus{{
		Hostname: cluster.Hostname(),
		Devices:  []cluster.Device{{Library: "Metal", Total: 24 * format.GigaByte, Free: 12 * format.GigaByte}},
	}}
	if diff := cmp.Diff(want, body.Status.Nodes); diff != "" {
		t.Errorf("nodes mismatch (-want +got):\n%s", diff)
	}
}

func TestClusterStatusReportsWhetherClusteringIsEnabled(t *testing.T) {
	gin.SetMode(gin.TestMode)
	tests := []struct {
		name, env, startError string
		wantCode              int
		wantError, wantWhy    string
	}{
		{name: "off", wantCode: http.StatusNotFound, wantError: errClusterDisabled},
		{name: "on without a ready link", env: "1", wantCode: http.StatusOK},
		{name: "on but unavailable", env: "1", startError: cluster.ErrUnsupported.Error(), wantCode: http.StatusOK, wantWhy: cluster.ErrUnsupported.Error()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_CLUSTER", tt.env)
			w := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(w)
			c.Request = httptest.NewRequest(http.MethodGet, "/api/cluster/status", nil)
			(&Server{clusterError: tt.startError}).ClusterStatusHandler(c)

			var body struct {
				Error  string         `json:"error"`
				Status cluster.Status `json:"status"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
				t.Fatalf("body %q: %v", w.Body.String(), err)
			}
			if w.Code != tt.wantCode || body.Error != tt.wantError || body.Status.Error != tt.wantWhy {
				t.Errorf("got %d %q (status error %q), want %d %q (%q)", w.Code, body.Error, body.Status.Error, tt.wantCode, tt.wantError, tt.wantWhy)
			}
		})
	}
}

func TestResolveClusterTrust(t *testing.T) {
	stranger, sibling, granted := strings.Repeat("ab", 32), strings.Repeat("cd", 32), strings.Repeat("ef", 32)
	peers := []cluster.PeerStatus{
		{Hostname: "studio2", Fingerprint: stranger},
		{Hostname: "studio3", Fingerprint: sibling, Trusted: true},
		{Hostname: "studio4", Fingerprint: granted, Trusted: true},
	}
	tests := []struct {
		name, query string
		grant       bool
		want        cluster.TrustResult
		wantErr     string
	}{
		{name: "a new peer by name", query: "Studio2", grant: true, wantErr: "trust it by its public key"},
		{name: "a new peer by key", query: stranger, grant: true, want: cluster.TrustResult{Hostname: "studio2", Fingerprint: stranger}},
		{name: "a new peer by key prefix", query: "abababab", grant: true, want: cluster.TrustResult{Hostname: "studio2", Fingerprint: stranger}},
		{name: "a trusted peer by name", query: "studio3", grant: true, want: cluster.TrustResult{Hostname: "studio3", Fingerprint: sibling}},
		{name: "revoking by name", query: "studio4", want: cluster.TrustResult{Hostname: "studio4", Fingerprint: granted}},
		{name: "revoking a peer with no grant", query: "studio2", wantErr: "studio2 (abababab) has no trust grant on this device"},
		{name: "nobody", query: "studio9", grant: true, wantErr: "no discovered peer"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := resolveClusterTrust(peers, []string{granted}, tt.query, tt.grant)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got %+v, %v; want an error containing %q", got, err, tt.wantErr)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Errorf("got %+v, %v; want %+v", got, err, tt.want)
			}
		})
	}
}

func TestClusterTrustChangesTheDaemonsTrustFile(t *testing.T) {
	gin.SetMode(gin.TestMode)
	self, peer := strings.Repeat("12", 32), strings.Repeat("ab", 32)
	store := cluster.NewTrustStore(filepath.Join(t.TempDir(), "trusted_peers.json"))
	call := func(s *Server, grant bool, body string) (int, cluster.TrustResult, string) {
		w := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(w)
		c.Request = httptest.NewRequest(http.MethodPost, "/api/cluster/trust", strings.NewReader(body))
		c.Request.Header.Set("Content-Type", "application/json")
		s.clusterTrustHandler(c, grant)
		var reply struct {
			cluster.TrustResult
			Error string `json:"error"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &reply); err != nil {
			t.Fatalf("body %q: %v", w.Body.String(), err)
		}
		return w.Code, reply.TrustResult, reply.Error
	}
	request := `{"peer":"` + peer + `"}`

	t.Setenv("OLLAMA_CLUSTER", "")
	if code, _, why := call(&Server{clusterTrust: store}, true, request); code != http.StatusNotFound || why != errClusterDisabled {
		t.Errorf("with clustering off: %d %q, want 404 %q", code, why, errClusterDisabled)
	}
	t.Setenv("OLLAMA_CLUSTER", "1")
	if code, _, why := call(&Server{clusterError: "no links here"}, true, request); code != http.StatusServiceUnavailable || !strings.Contains(why, "no links here") {
		t.Errorf("without a trust file: %d %q, want 503 naming the cause", code, why)
	}
	s := &Server{clusterTrust: store, clusterKey: self}
	if code, _, why := call(s, true, `{"peer":"studio2"}`); code != http.StatusBadRequest || why == "" {
		t.Errorf("unknown name: %d %q, want 400 and a reason", code, why)
	}
	want := cluster.TrustResult{Fingerprint: peer}
	if code, got, why := call(s, true, request); code != http.StatusOK || got != want {
		t.Fatalf("grant: %d %+v %q, want 200 %+v", code, got, why, want)
	}
	if !store.Trusted(peer) {
		t.Fatal("grant did not reach the trust file")
	}
	if code, got, why := call(s, false, request); code != http.StatusOK || got != want {
		t.Fatalf("revoke: %d %+v %q, want 200 %+v", code, got, why, want)
	}
	if store.Trusted(peer) {
		t.Fatal("revoke did not reach the trust file")
	}
	if code, _, why := call(s, false, request); code != http.StatusBadRequest || !strings.Contains(why, "no trust grant") {
		t.Errorf("revoking a peer with no grant: %d %q, want 400 saying so", code, why)
	}
}
