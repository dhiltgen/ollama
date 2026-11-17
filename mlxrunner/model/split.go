package model

import (
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/placement"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Split is this rank's part of a model split across ranks, each rank on its
// own device: a layer split runs a run of the decoder's layers on each rank, a
// tensor split every layer on each rank's share. A model calls its hooks from
// the layer loop:
//
//	for i, layer := range m.Layers {
//		h = m.Split.Handoff(i, h)
//		if !m.Split.Owns(i) {
//			continue
//		}
//		...
//	}
//	h = m.Split.Handoff(len(m.Layers), h)
//
// A nil Split runs the whole model here, and the hooks a forward calls change
// nothing; Gather, RunStage and Leader are for splits only.
type Split struct {
	group      *mlx.DistributedGroup
	plan       placement.Plan
	rank, size int
	start, end int

	// stage is set while RunStage runs a forward as one pipeline stage.
	stage *stage

	// hidden and dtype shape the decoder's input, which only the first rank
	// embeds when the plan places the embedding by use.
	hidden int
	dtype  mlx.DType
}

// Splittable is embedded by a model that can run split.
type Splittable struct {
	Split *Split
}

// SetSplit makes the model run only this rank's part. Call it before
// LoadWeights, so the other ranks' parts are not loaded.
func (s *Splittable) SetSplit(split *Split) { s.Split = split }

func (s *Splittable) split() *Split { return s.Split }

// SplitOf is the split m runs as, nil when it runs whole: a separate draft
// follows its target's.
func SplitOf(m Model) *Split {
	if s, ok := m.(interface{ split() *Split }); ok {
		return s.split()
	}
	return nil
}

// NewSplit is group's rank's part of plan, which must be planned for the
// group's size.
func NewSplit(group *mlx.DistributedGroup, plan placement.Plan) *Split {
	rank := group.Rank()
	start, end := plan.Range(rank)
	return &Split{group: group, plan: plan, rank: rank, size: group.Size(), start: start, end: end}
}

// Owns reports whether this rank runs decoder layer i.
func (s *Split) Owns(i int) bool {
	return s == nil || (i >= s.start && i < s.end)
}

// Tensor reports whether every rank runs every layer, each on its share of
// the layer's heads and channels.
func (s *Split) Tensor() bool { return s != nil && s.plan.Tensor }

// Cut is this rank's share of a tensor split, fresh for one block's cuts;
// anything else holds the whole model, one share of one.
func (s *Split) Cut() *nn.Shard {
	if !s.Tensor() {
		return &nn.Shard{Size: 1}
	}
	return &nn.Shard{Rank: s.rank, Size: s.size}
}

// Reduce sums a tensor split's partial outputs across its ranks; elsewhere x
// is already whole. Every rank calls it alike.
func (s *Split) Reduce(x *mlx.Array) *mlx.Array {
	if !s.Tensor() {
		return x
	}
	return s.group.AllSum(x)
}

// Gather joins every rank's share of x's last axis, cut by Cut, in rank order.
// Every rank calls it alike.
func (s *Split) Gather(x *mlx.Array) *mlx.Array {
	dims := x.Dims()
	n := dims[len(dims)-1]
	// all_gather joins along the first axis, so the shares go there and back.
	all := s.group.AllGather(mlx.Contiguous(x.Reshape(-1, n).Transpose(1, 0), false))
	dims[len(dims)-1] = n * s.size
	return all.Transpose(1, 0).Reshape(dims...)
}

// TopKAxis bounds the axis Split.TopK picks from: the ids cross the
// network as float32, exact below 2^24.
const TopKAxis = 1 << 24

// TopK returns the k largest values along x's last axis and their indices in
// the whole axis, where x is this rank's share cut by Cut. On a tensor
// split each rank keeps its share's k and one small gather picks among them, so
// the whole axis never crosses the network. Every rank calls it alike and must
// read values: a collective whose result a rank never reads is never run there.
func (s *Split) TopK(x *mlx.Array, k int) (ids, values *mlx.Array) {
	width := x.Dim(x.NumDims() - 1)
	local := min(k, width)
	ids, values = topK(x, local)
	if !s.Tensor() {
		return ids, values
	}
	ids = ids.Add(mlx.FromValues([]int32{int32(s.ShareStart(width))}, 1))
	// One gather carries both, so a rank that reads only values still runs it.
	ids, values = mergeTopK(s.Gather(packTopK(ids, values)), s.size, k)
	return ids, values.AsType(x.DType())
}

// packTopK lays a rank's candidates out as [values | ids] in float32.
func packTopK(ids, values *mlx.Array) *mlx.Array {
	return mlx.Concatenate([]*mlx.Array{values.AsType(mlx.DTypeFloat32), ids.AsType(mlx.DTypeFloat32)}, -1)
}

// mergeTopK picks the k largest of every rank's packed candidates, joined in
// rank order along the last axis.
func mergeTopK(packed *mlx.Array, ranks, k int) (ids, values *mlx.Array) {
	dims := packed.Dims()
	lead := slices.Clip(dims[:len(dims)-1])
	local := dims[len(dims)-1] / ranks / 2
	packed = packed.Reshape(append(lead, ranks, 2, local)...)
	part := func(i int) *mlx.Array {
		dims := packed.Dims()
		start, stop := make([]int32, len(dims)), make([]int32, len(dims))
		for d, n := range dims {
			stop[d] = int32(n)
		}
		start[len(dims)-2], stop[len(dims)-2] = int32(i), int32(i+1)
		return mlx.SliceStartStop(packed, start, stop).Reshape(append(lead, ranks*local)...)
	}
	top, values := topK(part(0), k)
	return part(1).TakeAlongAxis(top, -1).AsType(mlx.DTypeInt32), values
}

// topK returns the k largest values along x's last axis, unordered, and their
// indices.
func topK(x *mlx.Array, k int) (ids, values *mlx.Array) {
	ids = mlx.TopKIndices(x, k)
	return ids, x.TakeAlongAxis(ids, -1)
}

// ShareStart is where this rank's share of an axis cut by Cut begins, given
// the share's width; 0 where the axis is whole.
func (s *Split) ShareStart(width int) int {
	if !s.Tensor() {
		return 0
	}
	return s.rank * width
}

// SharesHead reports whether every rank of a tensor split holds a vocabulary
// share of the output head, which decode and verify gather. Every rank then
// also drafts, in step with the leader, on its share of the draft.
func (s *Split) SharesHead() bool { return s.Tensor() && s.plan.ShareHead }

// HoldsHead reports whether this rank holds the output head whole: the leader,
// which samples, unless every rank holds a share.
func (s *Split) HoldsHead() bool { return s.Leads() && !s.SharesHead() }

// PlaceHead returns what this rank keeps of a model's output head: the head
// whole where it holds it, and its vocabulary share where the split shares
// it; nil for either it keeps none of.
func (s *Split) PlaceHead(head nn.LinearLayer) (whole, share nn.LinearLayer, err error) {
	if s.HoldsHead() {
		whole = head
	}
	if s.SharesHead() {
		cut := s.Cut()
		share = cut.Column(head, nn.Channels(int(head.OutputDim())))
		if err := cut.Err(); err != nil {
			return nil, nil, fmt.Errorf("output head of a tensor split: %w", err)
		}
	}
	return whole, share, nil
}

// LoadLayer loads a layer, whose tensors are named under prefix, with load.
// Where cut is set it cuts the layer to this rank's share of a tensor split
// with shard, and evaluates the share at once, so a rank holds at most one
// layer's whole weights while it loads.
func LoadLayer[L any](s *Split, tensors map[string]*mlx.Array, prefix string, cut bool, load func() (L, error), shard func(L, *nn.Shard) error) (L, error) {
	if !cut {
		return load()
	}
	var layer L
	var err error
	s.materialize(tensors, prefix, func() []*mlx.Array {
		if layer, err = load(); err == nil {
			err = shard(layer, s.Cut())
		}
		if err != nil {
			return nil
		}
		return mlx.Collect(layer)
	})
	if err != nil {
		return layer, fmt.Errorf("%s of a tensor split: %w", strings.TrimSuffix(prefix, "."), err)
	}
	return layer, nil
}

// materialize evaluates a tensor split rank's share of one layer, which cut
// builds from tensors and returns, as soon as it is cut. Everything cut made
// on the way and the layer's whole tensors, named under prefix, are freed and
// leave tensors.
func (s *Split) materialize(tensors map[string]*mlx.Array, prefix string, cut func() []*mlx.Array) {
	var whole []*mlx.Array
	for name, t := range tensors {
		if strings.HasPrefix(name, prefix) {
			whole = append(whole, t)
		}
	}
	// Read the files before any GPU work waits on them, as the runner does.
	if mlx.MetalIsAvailable() {
		mlx.Eval(whole...)
	}
	share := mlx.ScopedArrays(cut)
	for name := range tensors {
		if strings.HasPrefix(name, prefix) {
			delete(tensors, name)
		}
	}
	mlx.Eval(share...)
	held := mlx.NewScope()
	for _, t := range whole {
		if !slices.Contains(share, t) {
			held.Attach(t)
		}
	}
	held.Close()
}

// Leads reports whether this rank leads: on a split, the last rank, which ends
// the decoder, samples, drafts with a separate draft's weights, and decides
// what every rank runs.
func (s *Split) Leads() bool {
	return s == nil || s.rank == s.Leader()
}

// Leader is the rank that leads the split.
func (s *Split) Leader() int { return s.size - 1 }

// Embeds reports whether this rank holds the token embedding.
func (s *Split) Embeds() bool {
	return s == nil || !s.plan.IO || s.rank == 0 || (s.Leads() && s.plan.LeaderEmbeds)
}

// Encodes reports whether this rank holds the media encoders.
func (s *Split) Encodes() bool {
	return s == nil || !s.plan.IO || s.rank == 0 || (s.Leads() && s.plan.LeaderEncodes)
}

// FromFirst returns the first rank's values on every rank, for what only the
// ranks holding some weights can read. Every rank calls it alike.
func (s *Split) FromFirst(values []int32) []int32 {
	if s == nil {
		return values
	}
	return s.group.BroadcastInts(values, 0)
}

// LearnInput gives every rank the shape of the decoder's input, which the
// first rank's embedding makes. Every rank calls it while loading.
func (s *Split) LearnInput(embed nn.EmbeddingLayer) {
	if s == nil || !s.plan.IO {
		return
	}
	shape := []int32{0, 0}
	if s.rank == 0 {
		mlx.Scoped(func() {
			x := embed.Forward(mlx.FromValues([]int32{0}, 1, 1))
			shape = []int32{int32(x.Dim(2)), int32(x.DType())}
		})
	}
	shape = s.FromFirst(shape)
	s.hidden, s.dtype = int(shape[0]), mlx.DType(shape[1])
}

// Input embeds ids on a rank that holds the embedding. Another rank gets a
// placeholder of the same shape, which the hand-off into its first layer
// replaces.
func (s *Split) Input(embed nn.EmbeddingLayer, ids *mlx.Array) *mlx.Array {
	if embed != nil {
		return embed.Forward(ids)
	}
	return mlx.Zeros(s.dtype, ids.Dim(0), ids.Dim(1), s.hidden)
}

// Caches drops the caches of the visits other ranks run; a model's cache i
// belongs to its visit i/CachesPerVisit.
func (s *Split) Caches(caches []cache.Cache) []cache.Cache {
	if s == nil {
		return caches
	}
	per := max(s.plan.CachesPerVisit, 1)
	for i := range caches {
		if !s.Owns(i / per) {
			caches[i] = nil
		}
	}
	return caches
}

// Visits reports whether the plan walks a visit plan, where one physical layer
// may run several times. A model whose visits hand off more than the hidden
// state runs no pipelined prefill, whose stages hand on one array.
func (s *Split) Visits() bool {
	return s != nil && s.plan.Visits != nil
}

// Boundary reports whether visit i ends a rank's run, where the decoder's state
// crosses to the next rank. Every rank answers alike.
func (s *Split) Boundary(i int) bool {
	return s != nil && !s.plan.Tensor && slices.Index(s.plan.Ends, i) >= 0
}

// HandoffStream passes a decoder's multi-array state into visit i: layout
// streams, all [batch, tokens, width]. Where a rank's visits end, every rank
// takes that rank's streams in one sum — the owner contributes its own, the
// others zeros of the boundary's layout, which every rank computes alike — and
// every rank gets the summed streams back. A rank that owns no visit before i
// passes any one array of the row shape. The last boundary, like Handoff's,
// crosses nothing: the leader keeps its own streams.
func (s *Split) HandoffStream(i int, streams []*mlx.Array, layout int) []*mlx.Array {
	if s == nil || s.plan.Tensor || layout <= 0 || len(streams) == 0 {
		return streams
	}
	owner := slices.Index(s.plan.Ends, i)
	if owner < 0 {
		return streams
	}
	if s.stage != nil {
		// A pipeline stage hands on one array; a model that hands off several
		// runs no pipeline.
		return streams
	}
	if owner == s.Leader() {
		return streams
	}
	var packed *mlx.Array
	if owner == s.rank {
		packed = mlx.Stack(streams[:layout], 0)
	} else {
		// Zeros of the boundary's layout, read after this rank's own state so
		// every rank runs its collectives in order.
		shape := append([]int{layout}, streams[0].Dims()...)
		packed = mlx.After(mlx.Zeros(streams[0].DType(), shape...), streams[0])
	}
	summed := s.group.AllSum(packed)
	return sliceStreams(summed, layout)
}

// sliceStreams splits a stacked hand-off back into layout streams, one row of
// the leading axis each.
func sliceStreams(stacked *mlx.Array, layout int) []*mlx.Array {
	streams := make([]*mlx.Array, layout)
	dims := stacked.Dims()
	start, stop := make([]int32, len(dims)), make([]int32, len(dims))
	for d, n := range dims[1:] {
		stop[d+1] = int32(n)
	}
	for i := range streams {
		start[0], stop[0] = int32(i), int32(i+1)
		streams[i] = mlx.SliceStartStop(stacked, start, stop).Squeeze(0)
	}
	return streams
}

// Handoff passes the hidden state into layer i, or out of the decoder when i
// is the layer count. Where a rank's layers end, every rank takes that rank's
// output: the owner contributes it, the others zeros, in one sum. The decoder's
// output stays on the last rank, the only one that reads it.
func (s *Split) Handoff(i int, h *mlx.Array) *mlx.Array {
	if s == nil || s.plan.Tensor {
		return h
	}
	owner := slices.Index(s.plan.Ends, i)
	if owner < 0 {
		return h
	}
	if s.stage != nil {
		return s.stage.handoff(s, owner, h)
	}
	if owner == s.Leader() {
		return h
	}
	if owner != s.rank {
		// Read the prior collective so every rank runs them in order.
		h = mlx.ZerosAfter(h)
	}
	return s.group.AllSum(h)
}

// Taps returns a forward's results with the outputs of the layers a draft
// reads (taps, of which this rank computed only those of its own layers,
// in order) concatenated, as an unsplit model does. layers must ascend, the
// order a model's loop appends taps in. On a split one sum fills in the other
// ranks' taps, and out depends on it so every rank runs it.
func (s *Split) Taps(out *mlx.Array, layers []int, taps []*mlx.Array) (hidden, aux *mlx.Array) {
	if s == nil || s.stage != nil || s.plan.Tensor || len(layers) == 0 {
		if len(taps) == 0 {
			return out, out
		}
		aux = mlx.Concatenate(taps, -1)
		if s.Tensor() {
			// A rank that reads only aux must still run every layer's reduction.
			aux = mlx.After(aux, out)
		}
		return out, aux
	}
	all := make([]*mlx.Array, len(layers))
	for i, layer := range layers {
		if s.Owns(layer) {
			all[i], taps = taps[0], taps[1:]
		} else {
			all[i] = mlx.Zeros(out.DType(), out.Dims()...)
		}
	}
	aux = s.group.AllSum(mlx.After(mlx.Concatenate(all, -1), out))
	return mlx.After(out, aux), aux
}

// stage is one pipeline stage's forward: in replaces the hidden state that
// enters this rank's layers (nil on the first rank), out records the one that
// leaves them, and no collectives run.
type stage struct {
	in, out *mlx.Array
}

func (st *stage) handoff(s *Split, owner int, h *mlx.Array) *mlx.Array {
	switch rank := s.rank; owner {
	case rank - 1:
		return st.in
	case rank:
		st.out = h
	}
	return h
}

// RunStage runs forward, a model forward over one prefill chunk, as this
// rank's pipeline stage: only this rank's layers run, starting from in (nil on
// the first rank, which embeds the chunk), and it returns their output.
func (s *Split) RunStage(in *mlx.Array, forward func()) *mlx.Array {
	st := &stage{in: in}
	s.stage = st
	defer func() { s.stage = nil }()
	forward()
	return st.out
}
