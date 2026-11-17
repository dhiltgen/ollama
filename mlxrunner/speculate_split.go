package mlxrunner

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

// splitDraftDepth caps the draft length of a head that drafts a token per
// forward on a split; the leader's depth controller picks within it each
// round, including no draft for a head that doesn't pay. Unlike one device, a
// split needs a cap because every rank sizes the round's plan before the
// leader drafts; at 7 split drafting matched one device's on the models tried.
const splitDraftDepth = 7

// draftShape is what every rank of a split sizes draft rounds from. Only the
// leader holds the draft, so it shares its shape at load. Zero when the model
// has no draft.
type draftShape struct {
	limit int // the draft length every rank plans for
	// block drafts propose up to blockLen tokens a forward; width is a block
	// selector's candidates per row, 0 for other drafts.
	block           bool
	blockLen, width int
}

// shapeOf is the shape of the draft head, nil for none.
func shapeOf(head model.DraftModel) draftShape {
	if head == nil {
		return draftShape{}
	}
	s := draftShape{limit: splitDraftDepth}
	if block, ok := head.(model.BlockDraft); ok {
		size, _ := block.BlockParams()
		s.limit, s.block, s.blockLen = min(size-1, dflash2Depth), true, size-1
		if selector, ok := head.(interface{ CandidateCount() int }); ok {
			s.width = selector.CandidateCount()
		}
	}
	return s
}

// shareDraftShape gives every rank the leader's draft shape.
func (r *Runner) shareDraftShape(s draftShape) draftShape {
	block := int32(0)
	if s.block {
		block = 1
	}
	v := r.distributed.BroadcastInts([]int32{int32(s.limit), block, int32(s.blockLen), int32(s.width)}, r.leader())
	return draftShape{limit: int(v[0]), block: v[1] == 1, blockLen: int(v[2]), width: int(v[3])}
}

// newSplitSpeculation builds a cache slot's speculation for a split rank. The leader drafts and validates; every rank runs the round's forward
// on the same tokens and keeps what the leader keeps. When every rank drafts
// in step, each runs the draft on its share and the leader's sampled tokens
// reach the others in a sum; otherwise the leader drafts alone and shares its
// tokens. draft is nil on a rank that does not draft.
func newSplitSpeculation(r *Runner, slotID int, shape draftShape, draft model.DraftModel, targets, draftKV []cache.Cache) *speculation {
	if shape.limit == 0 {
		return nil
	}
	s := &speculation{r: r, slotID: slotID, draft: draft, targets: targets, draftKV: draftKV, depth: newDepthController(), splitLimit: shape.limit}
	s.lockstep = r.split.SharesHead() && draft != nil
	d := &splitDrafter{group: r.distributed, leader: r.leader(), limit: shape.limit, block: shape.block, blockLen: shape.blockLen, width: shape.width, lockstep: s.lockstep}
	// The leader's controller picks within the plan every rank sizes alike.
	s.depth.drafterLimit = d.draftLimit()
	if s.lockstep || !r.follows() {
		if bd, ok := draft.(model.BlockDraft); ok {
			d.inner = newDFlashDrafter(s, bd)
		} else {
			d.inner = newMTPDrafter(s)
		}
	}
	s.drafter = d
	return s
}

type splitDrafter struct {
	group  *mlx.DistributedGroup
	leader int
	limit  int
	// block drafts propose up to blockLen tokens a forward; width is a block
	// selector's candidates per row, 0 for other drafts.
	block           bool
	blockLen, width int
	// lockstep: every rank drafts, so inner is set everywhere.
	lockstep bool
	inner    drafter // nil off the leader unless lockstep
}

func (d *splitDrafter) open(layout []any) draftSession {
	session := &splitDraftSession{splitDrafter: d}
	if d.inner != nil {
		session.inner = d.inner.open(layout)
	}
	return session
}

func (d *splitDrafter) draftLimit() int { return d.limit }

type splitDraftSession struct {
	*splitDrafter
	inner draftSession // nil off the leader
}

// steer returns the leader's draft length for the round, and how many rounds
// a park holds, on every rank.
func (d *splitDraftSession) steer(depth, hold int) (int, int) {
	choice := d.group.BroadcastInts([]int32{int32(depth), int32(hold)}, d.leader)
	return int(choice[0]), int(choice[1])
}

// propose runs on every rank each drafting round. The leader drafts and
// broadcasts the count and the drafted ids, padded to maxTokens; it validates
// its own proposal, and the other ranks get the tokens their forward embeds.
func (d *splitDraftSession) propose(current *mlx.Array, maxTokens int) *draftCandidates {
	if maxTokens <= 0 {
		return nil
	}
	if d.lockstep {
		// Every rank runs the same chain, so no plan crosses the host.
		return d.inner.propose(current, maxTokens)
	}
	if d.width > 0 {
		return d.proposeBlock(current, maxTokens)
	}
	plan := make([]int32, 1+maxTokens)
	var candidates *draftCandidates
	if d.inner != nil {
		if candidates = d.inner.propose(current, maxTokens); candidates != nil {
			ids := candidates.tokens.Ints()
			plan[0] = int32(len(ids))
			copy(plan[1:], ids)
		}
	}
	plan = d.group.BroadcastInts(plan, d.leader)
	n := int(plan[0])
	if n == 0 {
		return nil
	}
	if candidates != nil {
		return candidates
	}
	return &draftCandidates{tokens: mlx.FromValues(plan[1:1+n], 1, n)}
}

// proposeBlock drafts a block selector's round without a host round trip. Its
// length is fixed by config and request, so every rank builds the round up
// front, and the leader's tokens reach the others in a sum the forward reads:
// building the forward overlaps the draft, as on one machine.
func (d *splitDraftSession) proposeBlock(current *mlx.Array, maxTokens int) *draftCandidates {
	n, k := min(maxTokens, d.blockLen), d.width
	var tokens *mlx.Array // nil off the leader
	var candidates *draftCandidates
	if d.inner != nil {
		if candidates = d.inner.propose(current, maxTokens); candidates != nil {
			tokens = candidates.tokens.AsType(mlx.DTypeInt32)
		} else {
			// Nothing to draft from yet, but the others already build the round:
			// propose the current token as a point mass, which validation
			// rejects as needed.
			anchor := current.AsType(mlx.DTypeInt32).Reshape(1, 1)
			tokens = mlx.BroadcastTo(anchor, 1, int32(n))
			mass := make([]float32, n*k)
			for i := range n {
				mass[i*k] = 1
			}
			candidates = &draftCandidates{tokens: tokens}
			candidates.dist.IDs = mlx.BroadcastTo(anchor, int32(n), int32(k))
			candidates.dist.Probs = mlx.FromValues(mass, n, k)
		}
	}
	shared := shareTokens(d.group, tokens, nil, 1, n)
	if candidates == nil {
		return &draftCandidates{tokens: shared}
	}
	// The leader's forward reads the sum too, which orders it like the others'.
	candidates.tokens = shared
	return candidates
}

func (d *splitDraftSession) committed(tokens, hiddens *mlx.Array, position int, media []batch.MediaItem) {
	if d.inner != nil {
		d.inner.committed(tokens, hiddens, position, media)
	}
}

func (d *splitDraftSession) settle(next *mlx.Array) {
	if d.inner != nil {
		d.inner.settle(next)
	}
}

func (d *splitDraftSession) close() {
	if d.inner != nil {
		d.inner.close()
	}
}
