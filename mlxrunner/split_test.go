package mlxrunner

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

// Only the leader's rounds reach every rank, so a split runner must refuse
// other forwards rather than wait forever on ranks that never join them.
func TestUnsplitRefusesOnSplitRanks(t *testing.T) {
	called := false
	handler := func(http.ResponseWriter, *http.Request) { called = true }

	rec := httptest.NewRecorder()
	(&Runner{}).unsplitOnly(handler)(rec, httptest.NewRequest(http.MethodPost, "/v1/audio/speech", nil))
	if !called {
		t.Error("an unsplit runner did not serve the request")
	}

	called = false
	rec = httptest.NewRecorder()
	(&Runner{distributed: &mlx.DistributedGroup{}}).unsplitOnly(handler)(rec, httptest.NewRequest(http.MethodPost, "/v1/audio/speech", nil))
	if called || rec.Code != http.StatusNotImplemented {
		t.Errorf("split runner served the request (called=%v, status %d)", called, rec.Code)
	}
}

// A split's requests go to its leader; a follower only replays its rounds.
func TestLeaderOnlyRefusesOnAFollower(t *testing.T) {
	for _, tt := range []struct {
		name   string
		runner *Runner
		want   int
	}{
		{"unsplit", &Runner{}, http.StatusOK},
		// A zero Split is rank 0, which never leads.
		{"follower", &Runner{split: &model.Split{}}, http.StatusMisdirectedRequest},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			tt.runner.leaderOnly(func(http.ResponseWriter, *http.Request) {})(rec, httptest.NewRequest(http.MethodPost, "/v1/score", nil))
			if rec.Code != tt.want {
				t.Errorf("status %d, want %d", rec.Code, tt.want)
			}
		})
	}
}

// A split releases an idle slot's state only once every rank has saved it. A
// rank still writing defers the release; one with nothing that will cover the
// state keeps it in memory on every rank.
func TestSplitReleaseStates(t *testing.T) {
	saved := filepath.Join(t.TempDir(), "saved.kv")
	if err := os.WriteFile(saved, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	// The slot holds the current conversation's tip and an earlier one's.
	c := newPrefixCache(nil)
	c.ensureRoot()
	tip := c.root.appendChild([]trieKey{1}, 1)
	earlier := c.root.appendChild([]trieKey{2}, 1)
	slots := []*prefixCache{nil, c}
	current := func(q pendingCheckpoint) *pendingCheckpoint {
		q.cache, q.tip, q.store = c, tip, &checkpointCache{}
		return &q
	}
	// Only the current conversation is in the trie unless a case adds the other.
	for _, tt := range []struct {
		name     string
		pending  []*pendingCheckpoint
		branched bool
		want     int
	}{
		{"nothing pending", nil, false, releaseNever},
		{"saved", []*pendingCheckpoint{current(pendingCheckpoint{epoch: c.epoch, saved: saved})}, false, releaseSaved},
		{"still writing", []*pendingCheckpoint{current(pendingCheckpoint{epoch: c.epoch, nodes: []*trieNode{tip}})}, false, releaseLater},
		{"saved file gone", []*pendingCheckpoint{current(pendingCheckpoint{epoch: c.epoch, saved: saved + ".gone"})}, false, releaseNever},
		{"slot reused since", []*pendingCheckpoint{current(pendingCheckpoint{epoch: c.epoch + 1, saved: saved})}, false, releaseNever},
		{"earlier conversation writing", []*pendingCheckpoint{
			current(pendingCheckpoint{epoch: c.epoch, saved: saved}),
			{cache: c, epoch: c.epoch + 1, tip: earlier, nodes: []*trieNode{earlier}, store: &checkpointCache{}},
		}, true, releaseLater},
		{"earlier conversation unsaved", []*pendingCheckpoint{current(pendingCheckpoint{epoch: c.epoch, saved: saved})}, true, releaseNever},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c.root.children = []*trieNode{tip}
			if tt.branched {
				c.root.children = append(c.root.children, earlier)
			}
			p := testRunnerCheckpoints(t.TempDir())
			p.pending = tt.pending
			if got := p.releaseState(slots, 1); got != tt.want {
				t.Errorf("releaseState = %d, want %d", got, tt.want)
			}
		})
	}
	if got := (*runnerCheckpoints)(nil).releaseState(slots, 1); got != releaseNever {
		t.Errorf("a rank without a disk cache says %d, want %d", got, releaseNever)
	}
}
