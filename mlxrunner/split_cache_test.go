package mlxrunner

import (
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// A split's ranks hold different layers, so their prefix caches size
// snapshots and restore offsets differently. Linked as peers they must still
// keep the same trie and restore the same prefix, or their forwards part. The
// ranks here are a rewindable cache (leader) and one that also holds recurrent
// state, which restores only at snapshots.
func TestSplitPrefixCachesStayInStep(t *testing.T) {
	ranks := []*testEnv{newRecurrentEnv(), newTransformerEnv()}
	system := []int32{1, 2, 3, 4, 5}
	var remaining [2][]int
	var paths [2][]uint64
	runPair(t, func(t *testing.T, x *pairExchange, side int) {
		pc := ranks[side].pc
		pc.ranks = pairRanks{x: x, side: side, leads: side == 1}
		request := func(inputs []int32, generated ...int32) {
			remaining[side] = append(remaining[side], len(simulateRequest(t, pc, inputs, generated).remaining))
		}
		for i := range 4 {
			request(append(slices.Clone(system), int32(100+i), int32(110+i), int32(120+i)), int32(200+i))
		}
		// Part mid-edge, where a rewindable cache reaches further than
		// recurrent state.
		request(append(slices.Clone(system), 100, 110, 999), 300)

		// Tie every node on age and give the ranks opposite snapshot
		// sizes, so each rank's own ordering would evict different leaves.
		var total int64
		walkNodes(pc.root, func(n *trieNode) bool {
			n.lastUsed = time.Unix(1, 0)
			if !n.hasSnapshots() || len(n.tokens) == 0 {
				return true
			}
			size := int64(n.tokens[0]) << 20
			if side == 0 {
				size = (1000 - int64(n.tokens[0])) << 20
			}
			snaps := make([]cache.Snapshot, len(n.snapshots))
			for i, s := range n.snapshots {
				if s != nil {
					snaps[i] = &fakeSnapshot{byteSize: int(size)}
				}
			}
			n.setSnapshots(snaps, &pc.pagedOutBytes)
			total += size
			return true
		})
		pc.limitBytes = pc.ranks.(pairRanks).sum(total) / 2
		pc.enforceEvictionPolicy()
		request(append(slices.Clone(system), 101, 111, 121), 201)

		walkNodes(pc.root, func(n *trieNode) bool {
			paths[side] = append(paths[side], pathID(n))
			return true
		})
		slices.Sort(paths[side])
		checkTrieInvariants(t, pc.root)
	})
	if !slices.Equal(remaining[0], remaining[1]) {
		t.Errorf("ranks left different prompt tails to prefill: %v and %v", remaining[0], remaining[1])
	}
	if !slices.Equal(paths[0], paths[1]) {
		t.Errorf("ranks' tries parted: %d and %d nodes", len(paths[0]), len(paths[1]))
	}
}

// Whether another slot's edges hold every snapshot depends on a rank's own
// layers, so a split borrows another slot's prefix only as far as every rank
// holds it, or its ranks would prefill different tails.
func TestSplitCrossSlotReuseAgrees(t *testing.T) {
	system := []int32{1, 2, 3, 4, 5}
	prompt := func(tail ...int32) []int32 { return append(slices.Clone(system), tail...) }
	for _, tt := range []struct {
		name string
		drop bool
		want int
	}{{"every rank holds it", false, 2}, {"one rank lacks it", true, 7}} {
		t.Run(tt.name, func(t *testing.T) {
			ranks := [2][2]*testEnv{{newRecurrentEnv(), newRecurrentEnv()}, {newTransformerEnv(), newTransformerEnv()}}
			var remaining [2]int
			runPair(t, func(t *testing.T, x *pairExchange, side int) {
				donor, slot := ranks[side][0].pc, ranks[side][1].pc
				for _, pc := range []*prefixCache{donor, slot} {
					pc.ranks = pairRanks{x: x, side: side, leads: side == 1}
				}
				simulateRequest(t, donor, prompt(100, 110), []int32{200})
				simulateRequest(t, donor, prompt(101, 111), []int32{201})
				path, matched := findBestMatch(donor.root, donor.key(effectiveKeyTokens(system, nil)))
				node := path[len(path)-1]
				if matched != len(system) || node.endOffset != len(system) || !hasAllSnapshots(node, donor.caches) {
					t.Fatalf("rank %d: the donor holds no complete edge at the shared prefix", side)
				}
				if tt.drop && side == 0 {
					snaps := slices.Clone(node.snapshots)
					snaps[1] = nil
					node.setSnapshots(snaps, &donor.pagedOutBytes)
				}
				remaining[side] = len(slot.begin(prompt(102, 112), nil, donor).remaining)
			})
			if remaining[0] != tt.want || remaining[1] != tt.want {
				t.Errorf("ranks left %v tokens to prefill, want %d each", remaining, tt.want)
			}
		})
	}
}

// pairExchange joins two ranks' collectives in a test. The ranks take turns,
// handing over only at a collective, so MLX, which runs one thread, never sees
// both: the first to reach a collective waits for the other to reach it, and
// both must run the same one.
type pairExchange struct {
	mu      sync.Mutex
	cond    *sync.Cond
	turn    int
	pending []int64
	results [][]int64
	// failure stops both ranks: each leaves its goroutine at its next wait.
	failure string
}

const (
	opSum = iota
	opMin
)

// runPair runs body for each of a split's two ranks on its own goroutine,
// joined by a pairExchange. In a synctest bubble, a rank left waiting on a
// collective the other never runs fails the test once both are stuck,
// instead of hanging it.
func runPair(t *testing.T, body func(t *testing.T, x *pairExchange, side int)) {
	synctest.Test(t, func(t *testing.T) {
		x := &pairExchange{}
		x.cond = sync.NewCond(&x.mu)
		var wg sync.WaitGroup
		for side := range 2 {
			wg.Go(func() {
				x.begin(side)
				defer x.finish(side)
				body(t, x, side)
			})
		}
		synctest.Wait()
		x.mu.Lock()
		if x.pending != nil {
			x.fail("the other split rank never ran this collective")
		}
		x.mu.Unlock()
		wg.Wait()
		if x.failure != "" {
			t.Error(x.failure)
		}
	})
}

// fail stops both ranks; x.mu must be held.
func (x *pairExchange) fail(reason string) {
	if x.failure == "" {
		x.failure = reason
	}
	x.cond.Broadcast()
}

// wait waits until ready, with x.mu held, and leaves the rank's goroutine
// once the pair has failed.
func (x *pairExchange) wait(ready func() bool) {
	for !ready() {
		if x.failure != "" {
			runtime.Goexit()
		}
		x.cond.Wait()
	}
}

// begin waits for side's first turn.
func (x *pairExchange) begin(side int) {
	x.mu.Lock()
	defer x.mu.Unlock()
	x.wait(func() bool { return x.turn == side })
}

// finish hands the turn over for good.
func (x *pairExchange) finish(side int) {
	x.mu.Lock()
	defer x.mu.Unlock()
	x.turn = 1 - side
	x.cond.Broadcast()
}

func (x *pairExchange) call(side int, values ...int64) []int64 {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.pending == nil {
		x.pending = values
		n := len(x.results)
		x.turn = 1 - side
		x.cond.Broadcast()
		x.wait(func() bool { return len(x.results) > n && x.turn == side })
		return x.results[n][1:]
	}
	a := x.pending
	if a[0] != values[0] || len(a) != len(values) {
		x.fail("split ranks ran different collectives")
		runtime.Goexit()
	}
	out := slices.Clone(a)
	for i := 1; i < len(a); i++ {
		if a[0] == opMin {
			out[i] = min(a[i], values[i])
		} else {
			out[i] = a[i] + values[i]
		}
	}
	x.pending = nil
	x.results = append(x.results, out)
	return out[1:]
}

type pairRanks struct {
	x     *pairExchange
	side  int
	leads bool
}

func (p pairRanks) evict(bytes int64, candidate uint64) (int64, uint64) {
	var named int64
	if p.leads {
		named = int64(candidate)
	}
	got := p.x.call(p.side, opSum, bytes, named)
	return got[0], uint64(got[1])
}

func (p pairRanks) offsets(offset int) (least, most int) {
	got := p.x.call(p.side, opMin, int64(offset), -int64(offset))
	return int(got[0]), int(-got[1])
}

func (p pairRanks) least(values []int) []int {
	args := []int64{opMin}
	for _, v := range values {
		args = append(args, int64(v))
	}
	got := p.x.call(p.side, args...)
	least := make([]int, len(got))
	for i, v := range got {
		least[i] = int(v)
	}
	return least
}

func (p pairRanks) sum(v int64) int64 {
	return p.x.call(p.side, opSum, v)[0]
}

// Whether a node already holds every snapshot depends on a rank's cache
// kinds, yet every rank must take part in the eviction exchange a page-out
// leads to.
func TestSplitPageOutExchangesOnEveryRank(t *testing.T) {
	ranks := []*testEnv{newRecurrentEnv(), newTransformerEnv()}
	runPair(t, func(t *testing.T, x *pairExchange, side int) {
		pc := ranks[side].pc
		pc.ranks = pairRanks{x: x, side: side, leads: side == 1}
		simulateRequest(t, pc, []int32{1, 2, 3, 4}, []int32{5})
		node := pc.activePath[len(pc.activePath)-1]
		snaps := make([]cache.Snapshot, len(pc.caches))
		for i := range snaps {
			if side == 1 || i > 0 {
				snaps[i] = &fakeSnapshot{byteSize: 1}
			}
		}
		node.setSnapshots(snaps, &pc.pagedOutBytes)
		pc.pageOut(node)
	})
}

// Ranks whose caches end a request at different offsets have parted, so every
// rank stops at close instead of deciding alone whether to page out.
func TestSplitRanksThatPartStopAtClose(t *testing.T) {
	var stopped [2]any
	runPair(t, func(t *testing.T, x *pairExchange, side int) {
		pc := newTransformerEnv().pc
		pc.ranks = pairRanks{x: x, side: side, leads: side == 1}
		defer func() { stopped[side] = recover() }()
		inputs := []int32{1, 2, 3, 4}
		session := pc.begin(inputs, nil)
		feedAll(pc.caches, inputs[:2+side])
		session.close()
	})
	for side, v := range stopped {
		if msg, _ := v.(string); !strings.Contains(msg, "at close") {
			t.Errorf("rank %d closed parted caches with %v, want them stopped", side, v)
		}
	}
}

// A split's ranks hold different memory, so memory-driven retention would trim
// their tries apart: a split rank keeps the fixed allowance.
func TestSplitRankSkipsRetention(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		s := &batchScheduler{r: &Runner{parallel: 2, distributed: &mlx.DistributedGroup{}}, slots: []*batchSlot{{cache: c}}}
		before := c.pagedOutBytes
		s.trimSnapshots(nil, -1)
		if s.memory != nil || s.snapshotTimer != nil || c.pagedOutBytes != before || s.r.snapshotLimit() != maxPagedOutBytes/2 {
			t.Fatal("a split rank ran memory-driven retention")
		}
	})
}
