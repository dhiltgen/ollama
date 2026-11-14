package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

// listenRounds opens a leader's control address for one test, whose ranks
// give up waiting for each other within seconds.
func listenRounds(t *testing.T) net.Listener {
	t.Setenv("OLLAMA_LOAD_TIMEOUT", "10s")
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	return ln
}

func TestRoundsStreamInOrder(t *testing.T) {
	ln := listenRounds(t)
	type served struct {
		link *httpRounds
		err  error
	}
	leaderCh := make(chan served, 1)
	go func() {
		link, err := serveRounds(ln, 2, func(int) {})
		leaderCh <- served{link, err}
	}()
	var followers []*httpRounds
	for rank := range 2 {
		f, err := followRounds(ln.Addr().String(), rank, (&Runner{}).prepareRound)
		if err != nil {
			t.Fatal(err)
		}
		defer f.close()
		followers = append(followers, f)
	}
	got := <-leaderCh
	if got.err != nil {
		t.Fatal(got.err)
	}
	// Each follower rank connects once; a repeat or a stranger takes no place.
	for _, rank := range []int{1, 2} {
		if _, err := followRounds(ln.Addr().String(), rank, (&Runner{}).prepareRound); err == nil {
			t.Errorf("rank %d joined a full split", rank)
		}
	}
	leader := got.link

	sent := []*round{
		{Cancel: []int{1}, Free: []int{0}},
		{},
		{Blocked: []int{0}, Waiting: []int{1}, Fail: []slotError{{Slot: 1, Error: api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "bad grammar"}}}},
	}
	for _, rd := range sent {
		if err := leader.send(rd); err != nil {
			t.Fatal(err)
		}
	}
	leader.close()

	ctx := context.Background()
	for n, f := range followers {
		for i, want := range sent {
			rd, err := f.receive(ctx, nil, nil)
			if err != nil {
				t.Fatalf("follower %d round %d: %v", n, i, err)
			}
			if fmt.Sprint(rd.Cancel, rd.Free, rd.Blocked, rd.Waiting, rd.Fail) != fmt.Sprint(want.Cancel, want.Free, want.Blocked, want.Waiting, want.Fail) {
				t.Errorf("follower %d round %d = %+v, want %+v", n, i, rd, want)
			}
		}
		if _, err := f.receive(ctx, nil, nil); !errors.Is(err, errSplitEnded) {
			t.Errorf("follower %d after the leader stopped: %v, want %v", n, err, errSplitEnded)
		}
	}
	if err := leader.send(&round{}); err == nil {
		t.Error("a closed leader sent a round")
	}
}

// A follower that drops its round stream has left the split, which would
// leave the leader waiting in its next collective.
func TestLeaderHearsOfALostFollower(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	lost := make(chan int, 1)
	leaderCh := make(chan *httpRounds, 1)
	go func() {
		link, err := serveRounds(ln, 1, func(rank int) { lost <- rank })
		if err != nil {
			t.Error(err)
		}
		leaderCh <- link
	}()
	f, err := followRounds(ln.Addr().String(), 0, (&Runner{}).prepareRound)
	if err != nil {
		t.Fatal(err)
	}
	leader := <-leaderCh
	defer leader.close()
	f.close()
	select {
	case rank := <-lost:
		if rank != 0 {
			t.Errorf("lost rank %d, want 0", rank)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the leader never heard its follower leave")
	}
}

func TestFollowerLosesALeaderThatVanishes(t *testing.T) {
	ln := listenRounds(t)
	leaderCh := make(chan *httpRounds, 1)
	go func() {
		link, _ := serveRounds(ln, 1, func(int) {})
		leaderCh <- link
	}()
	f, err := followRounds(ln.Addr().String(), 0, (&Runner{}).prepareRound)
	if err != nil {
		t.Fatal(err)
	}
	defer f.close()
	leader := <-leaderCh
	if leader == nil {
		t.Fatal("the follower never joined")
	}
	// A leader that exits mid-stream ends no response.
	leader.server.Close()
	if _, err := f.receive(context.Background(), nil, nil); !errors.Is(err, errSplitLeaderLost) {
		t.Errorf("follower after the leader vanished: %v, want %v", err, errSplitLeaderLost)
	}
	if err := leader.send(&round{}); err == nil {
		t.Error("a round was sent down a broken stream")
	}
}

func TestLeaderGivesUpOnRanksThatNeverConnect(t *testing.T) {
	ln := listenRounds(t)
	t.Setenv("OLLAMA_LOAD_TIMEOUT", "50ms")
	link, err := serveRounds(ln, 1, func(int) {})
	if link != nil || err == nil || !strings.Contains(err.Error(), "0 of 1 split ranks connected") {
		t.Fatalf("got %v, %v; want an error counting the ranks that connected", link, err)
	}
}

// A due idle release wakes a runner alone at once, but a split rank releases
// only on its leader's next proposal, so its wakes are paced.
func TestSplitCheckpointTimerPaces(t *testing.T) {
	p := testRunnerCheckpoints(t.TempDir())
	c := newPrefixCache(nil)
	c.ensureRoot()
	tip := c.root.appendChild([]trieKey{1}, 1)
	saved := filepath.Join(t.TempDir(), "saved.kv")
	if err := os.WriteFile(saved, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	p.pending = append(p.pending, &pendingCheckpoint{cache: c, tip: tip, store: &checkpointCache{}, saved: saved, used: time.Now().Add(-2 * p.idleAge)})
	alone := &batchScheduler{r: &Runner{checkpoints: p}}
	select {
	case <-alone.checkpointTimer():
	case <-time.After(splitCheckpointInterval / 2):
		t.Fatal("a due release did not wake a runner alone at once")
	}
	split := &batchScheduler{r: &Runner{checkpoints: p, control: &httpRounds{}}}
	began := time.Now()
	<-split.checkpointTimer()
	if waited := time.Since(began); waited < splitCheckpointInterval*9/10 {
		t.Fatalf("a split rank woke after %s, want %s", waited, splitCheckpointInterval)
	}
}
