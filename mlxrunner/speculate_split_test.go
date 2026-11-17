package mlxrunner

import (
	"testing"
	"time"

	"github.com/ollama/ollama/mlxrunner/model"
)

type candidateBlockDraft struct{ *fakeBlockDraft }

func (candidateBlockDraft) CandidateCount() int { return 12 }

// Every rank sizes its draft rounds from the leader's shape, so the shape
// must carry all a round's size depends on.
func TestShapeOf(t *testing.T) {
	for _, tt := range []struct {
		name string
		head model.DraftModel
		want draftShape
	}{
		{"no draft", nil, draftShape{}},
		{"token per forward", &fakeMTPDraft{}, draftShape{limit: splitDraftDepth}},
		{"short block", &fakeBlockDraft{blockSize: 4}, draftShape{limit: 3, block: true, blockLen: 3}},
		{"long block", &fakeBlockDraft{blockSize: 16}, draftShape{limit: dflash2Depth, block: true, blockLen: 15}},
		{"block selector", candidateBlockDraft{&fakeBlockDraft{blockSize: 8}}, draftShape{limit: 7, block: true, blockLen: 7, width: 12}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := shapeOf(tt.head); got != tt.want {
				t.Fatalf("shapeOf = %+v, want %+v", got, tt.want)
			}
		})
	}
}

// A parked split holds every rank at depth 0 for roundsToProbe rounds, so the
// count must be exactly the rounds until the leader's controller probes.
func TestRoundsToProbeCountsParkedRounds(t *testing.T) {
	c := newDepthController()
	steep := func(width int) float64 { return 16.0 + 15.0*float64(width-1) }
	mediocre := deterministicDraw(func(int) float64 { return 0.6 })
	driveDepthController(c, 600, steep, mediocre)
	if c.selected(c.limit(), c.expectedCommitted) != 0 {
		t.Fatalf("expected the controller to park at depth 0, got %d", c.selected(c.limit(), c.expectedCommitted))
	}
	step := 600
	next := func() int {
		depth := c.next()
		c.cost.observe(depth, time.Duration(steep(depth+1)*float64(time.Millisecond)))
		accepted := 0
		for accepted < depth && mediocre(accepted+1, step) {
			accepted++
		}
		c.acc.observe(depth, accepted)
		step++
		return depth
	}
	for cycle := range 4 {
		for c.scheduled != 0 {
			next()
		}
		hold := c.roundsToProbe()
		for round := 2; round <= hold; round++ {
			if depth := next(); depth != 0 {
				t.Fatalf("cycle %d: round %d of a %d-round hold drafted %d", cycle, round, hold, depth)
			}
		}
		if depth := next(); depth == 0 {
			t.Fatalf("cycle %d: no probe after a %d-round hold", cycle, hold)
		}
	}
}
