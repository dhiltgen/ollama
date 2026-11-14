package server

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster"
)

func TestRunsIncludeOnlySecondariesOfThatModel(t *testing.T) {
	runs := []cluster.RunStatus{{
		Model: "gemma4:31b", Role: cluster.RolePrimary,
		Ranks: []cluster.RankMember{{Rank: 0, Fingerprint: "self"}, {Rank: 1, Fingerprint: "b"}, {Rank: 2, Fingerprint: "c"}},
	}}
	tests := []struct {
		peer, model string
		want        bool
	}{
		{"b", "gemma4:31b", true},
		{"c", "GEMMA4:31b", true},
		{"self", "gemma4:31b", false},
		{"d", "gemma4:31b", false},
		{"b", "qwen3:8b", false},
	}
	for _, tt := range tests {
		t.Run(tt.peer+" "+tt.model, func(t *testing.T) {
			if got := runsInclude(runs, tt.peer, model.ParseName(tt.model)); got != tt.want {
				t.Errorf("runsInclude = %v, want %v", got, tt.want)
			}
		})
	}
	secondary := []cluster.RunStatus{{Model: "gemma4:31b", Role: cluster.RoleSecondary, Ranks: runs[0].Ranks}}
	if runsInclude(secondary, "b", model.ParseName("gemma4:31b")) {
		t.Error("a secondary must not serve forwarded requests")
	}
}

// splitLlm is a loaded runner that leads a split.
type splitLlm struct {
	*mockLlm
	run cluster.RunStatus
}

func (s *splitLlm) runStatus() *cluster.RunStatus { return &s.run }

// leadingServer leads a split of name with peer as its only secondary.
func leadingServer(t *testing.T, name, peer string, api http.Handler) *Server {
	t.Helper()
	sched := InitScheduler(t.Context())
	m := &Model{Name: name, ShortName: name}
	runner := &runnerRef{modelKey: schedulerModelKey(m), llama: &splitLlm{mockLlm: &mockLlm{}, run: cluster.RunStatus{
		Model: name, Role: cluster.RolePrimary,
		Ranks: []cluster.RankMember{{Rank: 0, Fingerprint: "self"}, {Rank: 1, Fingerprint: peer}},
	}}}
	runner.model.Store(m)
	sched.loadedMu.Lock()
	sched.loaded[runner.modelKey] = runner
	sched.loadedMu.Unlock()
	return &Server{sched: sched, apiHandler: api}
}

func TestServeForwardedRejectsWhatThePeerMayNotAsk(t *testing.T) {
	s := leadingServer(t, "gemma4:31b", "b", http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("forwarded request reached the API")
	}))
	tests := []struct {
		name, peer, body string
		want             int
	}{
		{"model split with another peer", "c", `{"model":"gemma4:31b"}`, http.StatusForbidden},
		{"model not split", "b", `{"model":"qwen3:8b"}`, http.StatusForbidden},
		{"no model", "b", `{}`, http.StatusBadRequest},
		{"not json", "b", `not json`, http.StatusBadRequest},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := httptest.NewRecorder()
			s.serveForwarded(tt.peer, "chat", w, httptest.NewRequest(http.MethodPost, "/v1/api/chat", strings.NewReader(tt.body)))
			if w.Code != tt.want {
				t.Errorf("status %d, want %d", w.Code, tt.want)
			}
		})
	}
}

func TestServeForwardedRunsTheRequestOnThisDevice(t *testing.T) {
	const body = `{"model":"gemma4:31b","prompt":"hi"}`
	served := false
	s := leadingServer(t, "gemma4:31b", "b", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		served = true
		got, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		if r.URL.Path != "/api/generate" || string(got) != body {
			t.Errorf("served %s %q, want /api/generate %q", r.URL.Path, got, body)
		}
		// Marked, so this device answers even if it also serves a rank of the model.
		if (&Server{clusterRanks: hostingRank("gemma4:31b")}).secondaryRun(r.Context(), model.ParseName("gemma4:31b"), "") != nil {
			t.Error("a forwarded request would be forwarded again")
		}
	}))
	s.serveForwarded("b", "generate", httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/api/generate", strings.NewReader(body)))
	if !served {
		t.Fatal("the forwarded request never reached the API")
	}
}

// hostingRank is a rank host serving one rank of name.
func hostingRank(name string) *clusterRankHost {
	return &clusterRankHost{ranks: map[string]*peerRank{"a/run-1": {server: &peerRankServer{run: cluster.RunStatus{
		RunID: "run-1", Model: name, Role: cluster.RoleSecondary,
		Ranks: []cluster.RankMember{{Rank: 0, Fingerprint: "a"}, {Rank: 1, Fingerprint: "self"}},
	}}}}}
}

func TestSecondaryRunPicksRequestsForTheSplitModel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{clusterRanks: hostingRank("gemma4:31b")}
	tests := []struct {
		name, model, runner string
		want                bool
	}{
		{"the split model", "gemma4:31b", "", true},
		{"any case", "Gemma4:31B", "mlx", true},
		{"another model", "qwen3:8b", "", false},
		{"another runner", "gemma4:31b", "llamacpp", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			run := s.secondaryRun(t.Context(), model.ParseName(tt.model), tt.runner)
			if (run != nil) != tt.want {
				t.Fatalf("secondaryRun = %v, want a run: %v", run, tt.want)
			}
			if run != nil && run.Primary().Fingerprint != "a" {
				t.Errorf("primary = %q, want a", run.Primary().Fingerprint)
			}
		})
	}
	if (&Server{}).secondaryRun(t.Context(), model.ParseName("gemma4:31b"), "") != nil {
		t.Error("a server without a cluster found a run")
	}

	// This device's own model of that name is answered here, unless it is
	// the model the split serves.
	name := model.ParseName("Gemma4:31b")
	config, err := manifest.NewLayer(strings.NewReader("{}"), "application/vnd.docker.container.image.v1+json")
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifest(name, config, nil); err != nil {
		t.Fatal(err)
	}
	if s.secondaryRun(t.Context(), model.ParseName("gemma4:31b"), "") != nil {
		t.Error("a request for this device's own model was forwarded")
	}
	local, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	for _, rank := range s.clusterRanks.ranks {
		rank.server.run.ModelDigest = local.SelectedDigest()
	}
	if s.secondaryRun(t.Context(), model.ParseName("gemma4:31b"), "") == nil {
		t.Error("a request for the model the split serves was not forwarded")
	}
}

// writeLog records each write to the client.
type writeLog struct {
	*httptest.ResponseRecorder
	writes []string
}

func (w *writeLog) Write(data []byte) (int, error) {
	w.writes = append(w.writes, string(data))
	return w.ResponseRecorder.Write(data)
}

func TestRelayForwarded(t *testing.T) {
	gin.SetMode(gin.TestMode)
	const where = "gemma4:31b runs on studio-a, which"
	cut := func(sent string) io.Reader {
		return io.MultiReader(strings.NewReader(sent), iotest.ErrReader(io.ErrUnexpectedEOF))
	}
	errorLine := func(message string) string {
		data, err := json.Marshal(gin.H{"error": message})
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	tests := []struct {
		name        string
		status      int
		contentType string
		body        io.Reader
		wantStatus  int
		wantType    string
		wantWrites  []string
	}{
		{
			name: "one write per line however the bytes arrive", status: http.StatusOK, contentType: "application/x-ndjson",
			body:       iotest.OneByteReader(strings.NewReader("{\"response\":\"a\"}\n{\"response\":\"b\"}\n")),
			wantStatus: http.StatusOK, wantType: "application/x-ndjson",
			wantWrites: []string{"{\"response\":\"a\"}\n", "{\"response\":\"b\"}\n"},
		},
		{
			name: "a reply without a newline", status: http.StatusOK, contentType: "application/json; charset=utf-8",
			body:       strings.NewReader(`{"response":"whole"}`),
			wantStatus: http.StatusOK, wantType: "application/json; charset=utf-8",
			wantWrites: []string{`{"response":"whole"}`},
		},
		{
			name: "an API error passes through", status: http.StatusNotFound, contentType: "application/json; charset=utf-8",
			body:       strings.NewReader(`{"error":"model 'x' not found"}`),
			wantStatus: http.StatusNotFound, wantType: "application/json; charset=utf-8",
			wantWrites: []string{`{"error":"model 'x' not found"}`},
		},
		{
			name: "a peer refusal becomes a JSON error", status: http.StatusForbidden, contentType: "text/plain; charset=utf-8",
			body:       strings.NewReader("model is not split with this peer\n"),
			wantStatus: http.StatusBadGateway, wantType: "application/json; charset=utf-8",
			wantWrites: []string{errorLine(where + " refused the request: model is not split with this peer")},
		},
		{
			name: "a stream cut after a line reports it in the stream", status: http.StatusOK, contentType: "application/x-ndjson",
			body:       cut("{\"response\":\"a\"}\n{\"respo"),
			wantStatus: http.StatusOK, wantType: "application/x-ndjson",
			wantWrites: []string{"{\"response\":\"a\"}\n", errorLine(where+" stopped responding: unexpected EOF") + "\n"},
		},
		{
			name: "a reply cut before its first line is an error", status: http.StatusOK, contentType: "application/json; charset=utf-8",
			body:       cut(`{"respo`),
			wantStatus: http.StatusBadGateway, wantType: "application/json; charset=utf-8",
			wantWrites: []string{errorLine(where + " stopped responding: unexpected EOF")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := &writeLog{ResponseRecorder: httptest.NewRecorder()}
			c, _ := gin.CreateTestContext(w)
			c.Request = httptest.NewRequest(http.MethodPost, "/api/generate", nil)
			relayForwarded(c, &http.Response{
				StatusCode: tt.status,
				Header:     http.Header{"Content-Type": {tt.contentType}},
				Body:       io.NopCloser(tt.body),
			}, where)
			if w.Code != tt.wantStatus || w.Header().Get("Content-Type") != tt.wantType {
				t.Errorf("got %d %q, want %d %q", w.Code, w.Header().Get("Content-Type"), tt.wantStatus, tt.wantType)
			}
			if diff := cmp.Diff(tt.wantWrites, w.writes); diff != "" {
				t.Errorf("writes mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestReadForwardedLineIsBounded(t *testing.T) {
	long := strings.Repeat("x", 100) + "\n"
	read := func(limit int) ([]byte, error) {
		// A buffer smaller than the line, so it arrives in parts.
		return readForwardedLine(bufio.NewReaderSize(strings.NewReader(long+"next\n"), 16), limit)
	}
	line, err := read(len(long))
	if err != nil || string(line) != long {
		t.Errorf("line at the limit = %q, %v", line, err)
	}
	if line, err := read(len(long) - 1); err == nil {
		t.Errorf("line over the limit = %q, want an error", line)
	}
}

func TestForwardToPrimaryNeedsACluster(t *testing.T) {
	gin.SetMode(gin.TestMode)
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/api/generate", nil).WithContext(context.Background())
	name := "gemma4:31b"
	if (&Server{}).forwardToPrimary(c, "generate", model.ParseName(name), "", &name, nil) {
		t.Error("a server without a cluster forwarded a request")
	}
}
