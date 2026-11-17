package mlxrunner

import (
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/placement"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// splitModel makes m run only this rank's part of a split across the runner's
// group, and returns which tensors this rank loads.
func (r *Runner) splitModel(m model.Model, source *manifest.Manifest) (func(string) bool, error) {
	splittable, ok := m.(interface{ SetSplit(*model.Split) })
	if !ok {
		return nil, errors.New("model does not support splits")
	}
	plan, err := placement.New(source, r.distributed.Size(), r.splitKind == splitTensor)
	if err != nil {
		return nil, err
	}
	if plan.TensorDeclined != nil {
		slog.Info("tensor split declined, splitting by layer", "reason", plan.TensorDeclined)
	}
	rank := r.distributed.Rank()
	r.split = model.NewSplit(r.distributed, plan)
	splittable.SetSplit(r.split)
	start, end := plan.Range(rank)
	slog.Info("split rank", "rank", rank, "size", r.distributed.Size(), "layers", fmt.Sprintf("%d-%d", start, end-1), "leads", r.split.Leads(), "tensor", plan.Tensor, "share_head", plan.ShareHead, "planned", mlx.PrettyBytes(int(plan.RankBytes(source, rank))))
	r.cacheLayout = splitLayout(rank, r.distributed.Size(), plan)
	// Ranks own different layers, so a disk restore reads all of a rank's
	// layers at once before the ranks agree whether to resume from it.
	r.restoreAllLayers = true
	return func(name string) bool { return plan.WantsTensor(rank, name) }, nil
}

// splitLayout tags a rank's saved KV state with its place in the split, so
// a checkpoint resumes only the same part of the same split.
func splitLayout(rank, size int, plan placement.Plan) cacheLayout {
	var b strings.Builder
	kind := splitLayer
	if plan.Tensor {
		kind = splitTensor
	}
	fmt.Fprintf(&b, "%s/%d/%d", kind, rank, size)
	for i := range size {
		start, end := plan.Range(i)
		fmt.Fprintf(&b, "/%d-%d", start, end)
	}
	if plan.ShareHead {
		b.WriteString("/shared-head")
	}
	return cacheLayout(b.String())
}

// leader is the rank that leads a split: the last, which ends the decoder.
func (r *Runner) leader() int { return r.split.Leader() }

// joinRanks returns state, with out on a split: a rank's own caches need not
// depend on every collective of a forward, but its output does, so evaluating
// it keeps every rank joined.
func (r *Runner) joinRanks(state []*mlx.Array, out *mlx.Array) []*mlx.Array {
	if r.distributed == nil {
		return state
	}
	return append(state, out)
}

// follows reports whether this runner is a split rank that replays its
// leader's rounds instead of deciding its own.
func (r *Runner) follows() bool {
	return r.split != nil && !r.split.Leads()
}

// newSlotSpeculation builds a cache slot's speculative decoding, nil when the
// model has no draft.
func (r *Runner) newSlotSpeculation(slotID int, targets, draftKV []cache.Cache) *speculation {
	if r.spec == nil {
		return nil
	}
	if r.split != nil {
		return newSplitSpeculation(r, slotID, r.splitHead, r.spec.draft, targets, draftKV)
	}
	return newSpeculation(r, slotID, r.spec.draft, targets, draftKV)
}

// unembed returns the logits a decode samples from. Only a split's leader
// samples, so the other ranks skip the head and pass on the hidden state,
// which their share of the token broadcast reads, unless every rank projects
// its share of a shared head.
func (r *Runner) unembed(hidden *mlx.Array) *mlx.Array {
	if r.sharedHead != nil {
		return r.sharedHead.UnembedShared(hidden)
	}
	if r.follows() {
		return hidden
	}
	return r.Model.Unembed(hidden)
}

// sampleTokens draws one token per row of logits ([rows, V]), row i for
// slotIDs[i]. On a split the leader samples and every rank receives its tokens
// in the same forward chain, since every rank embeds them.
func (r *Runner) sampleTokens(slotIDs []int, logits *mlx.Array) sample.Result {
	if r.distributed == nil {
		return r.Sampler.Sample(slotIDs, logits)
	}
	if r.follows() {
		return sample.Result{Token: shareTokens(r.distributed, nil, logits, logits.Dim(0))}
	}
	result := r.Sampler.Sample(slotIDs, logits)
	result.Token = shareTokens(r.distributed, result.Token, nil)
	return result
}

// shareTokens returns the leader's int32 tokens on every rank in one sum. A
// rank that does not lead passes nil tokens and adds zeros of shape, which
// follow prior when it is set so every rank runs its collectives in the same
// order.
func shareTokens(group *mlx.DistributedGroup, tokens, prior *mlx.Array, shape ...int) *mlx.Array {
	if tokens == nil {
		tokens = mlx.Zeros(mlx.DTypeInt32, shape...)
		if prior != nil {
			tokens = mlx.After(tokens, prior)
		}
	}
	return group.AllSum(tokens)
}

// cacheRanks keeps a slot's prefix cache in step with the same slot's cache
// on a split's other ranks, so their tries never part: the leader decides what
// to evict, and every rank restores and reuses what all of them can.
type cacheRanks interface {
	// evict returns the paged-out bytes over every rank and the leader's
	// candidate for eviction, by pathID.
	evict(bytes int64, candidate uint64) (int64, uint64)
	// offsets returns the least and the greatest of every rank's offset.
	offsets(offset int) (least, most int)
	// least returns each of values' least over every rank.
	least(values []int) []int
}

// cacheRanks links a slot's prefix cache to its ranks; nil when not split.
func (r *Runner) cacheRanks() cacheRanks {
	if r.distributed == nil {
		return nil
	}
	return rankGroup{group: r.distributed, leads: !r.follows()}
}

type rankGroup struct {
	group *mlx.DistributedGroup
	leads bool
}

func (p rankGroup) evict(bytes int64, candidate uint64) (int64, uint64) {
	// Kibibytes keep the sum within an int32; only the leader names a node.
	values := []int32{int32(bytes >> 10), 0, 0}
	if p.leads {
		values[1], values[2] = int32(uint32(candidate)), int32(uint32(candidate>>32))
	}
	values = p.group.AllSumInts(values)
	return int64(values[0]) << 10, uint64(uint32(values[1])) | uint64(uint32(values[2]))<<32
}

func (p rankGroup) offsets(offset int) (least, most int) {
	values := make([]int32, p.group.Size())
	values[p.group.Rank()] = int32(offset)
	values = p.group.AllSumInts(values)
	return int(slices.Min(values)), int(slices.Max(values))
}

func (p rankGroup) least(values []int) []int {
	return eachRank(p.group, values, slices.Min)
}

// eachRank combines each of values over every rank: every rank sums one row
// per rank, holding its own, and combine reduces each value's column.
func eachRank(group *mlx.DistributedGroup, values []int, combine func([]int32) int32) []int {
	n := len(values)
	rows := make([]int32, n*group.Size())
	for i, v := range values {
		rows[group.Rank()*n+i] = int32(v)
	}
	rows = group.AllSumInts(rows)
	out := make([]int, n)
	column := make([]int32, group.Size())
	for i := range out {
		for rank := range column {
			column[rank] = rows[rank*n+i]
		}
		out[i] = int(combine(column))
	}
	return out
}

// How far a rank has saved an idle slot's state, ordered so the least over a
// split's ranks decides for all of them.
const (
	releaseNever = iota // nothing saved will cover it
	releaseLater        // a write is still under way
	releaseSaved        // it can leave memory
)

// releaseState is how far this rank has saved the idle state of slots[index].
func (p *runnerCheckpoints) releaseState(slots []*prefixCache, index int) int {
	if p == nil {
		return releaseNever
	}
	c := slots[index]
	if c == nil || p.current(c) == nil {
		return releaseNever
	}
	if p.canRelease(c) {
		return releaseSaved
	}
	for _, q := range p.pending {
		if q.cache == c && q.err == nil && (len(q.nodes) > 0 || q.store.job != nil && q.store.job.pending == q) {
			return releaseLater
		}
	}
	return releaseNever
}

// keep forgets slots' current checkpoints, leaving their state in memory.
// Earlier conversations' writes still finish.
func (p *runnerCheckpoints) keep(slots []*prefixCache, indexes []int) {
	if p == nil {
		return
	}
	for _, index := range indexes {
		c := slots[index]
		p.pending = slices.DeleteFunc(p.pending, func(q *pendingCheckpoint) bool { return q.cache == c && q.epoch == c.epoch })
	}
}

// leaderInt returns the split leader's v on every rank.
func (r *Runner) leaderInt(v int) int {
	values := []int32{0}
	if !r.follows() {
		values[0] = int32(v)
	}
	return int(r.distributed.AllSumInts(values)[0])
}

// everyRank reports, on every rank of a split, whether ok holds on all of them.
func (r *Runner) everyRank(ok bool) bool {
	v := 0
	if ok {
		v = 1
	}
	return r.leastEach([]int{v})[0] == 1
}

// leastEach returns each of values' least over every rank of a split.
func (r *Runner) leastEach(values []int) []int {
	return eachRank(r.distributed, values, slices.Min)
}

// unsplitOnly serves handler only when the model is not split. Only the
// leader's scheduled rounds reach every rank, so another forward on one rank
// alone would wait forever on the others.
func (r *Runner) unsplitOnly(handler http.HandlerFunc) http.HandlerFunc {
	if r.distributed == nil {
		return handler
	}
	return func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "this request is not supported while the model is split across GPUs", http.StatusNotImplemented)
	}
}

// leaderOnly serves handler only on the rank that takes a split's requests.
func (r *Runner) leaderOnly(handler http.HandlerFunc) http.HandlerFunc {
	if !r.follows() {
		return handler
	}
	return func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "this rank follows its split's leader", http.StatusMisdirectedRequest)
	}
}

type prefillChunk struct{ start, n, position int }

// prefillPipeline runs a split's prompt chunks as a pipeline. In step k rank r
// runs its layers over chunk k-r, then one sum hands each rank's output on to
// the next rank, so every rank works on a different chunk at once. The
// scheduler advances it a step a round, so other requests decode in between.
// Every rank derives the same chunks, and each step evaluates a single
// collective, which keeps the collectives in order on every backend. It
// processes all but the prompt's last token.
type prefillPipeline struct {
	r      *Runner
	tokens []int32
	chunks []prefillChunk
	caches []cache.Cache
	spec   *speculationSession
	media  *requestMedia
	state  func() []*mlx.Array

	step   int
	hidden int
	dtype  mlx.DType
	done   int
	held   *mlx.Scope
	// pending is the previous rank's output for this rank's next chunk.
	pending *mlx.Array
}

func (p *prefillCursor) newPipeline() *prefillPipeline {
	tokens := p.session.remaining
	var chunks []prefillChunk
	for start, pos := 0, p.position; len(tokens)-start > 1; {
		n := p.chunkAt(pos, start)
		chunks = append(chunks, prefillChunk{start, n, pos})
		start, pos = start+n, pos+n
	}
	if len(chunks) > 1 {
		slog.Info("pipelined prefill", "rank", p.r.distributed.Rank(), "chunks", len(chunks))
	}
	return &prefillPipeline{
		r: p.r, tokens: tokens, chunks: chunks, caches: p.session.caches,
		spec: p.spec, media: p.media, state: p.cacheState, held: mlx.NewScope(),
	}
}

// advance runs the pipeline's next step and reports whether every chunk has
// left it.
func (p *prefillPipeline) advance() bool {
	group := p.r.distributed
	rank, last := group.Rank(), group.Size()-1
	if p.step >= len(p.chunks)+last {
		return true
	}
	valid := func(i int) bool { return i >= 0 && i < len(p.chunks) }
	mlx.Scoped(func() {
		var out, aux, received *mlx.Array
		var b *batch.Batch
		var state []*mlx.Array
		i := p.step - rank
		if valid(i) {
			in := p.pending
			if in != nil {
				p.held.Detach(in)
				p.pending = nil
			}
			c := p.chunks[i]
			b = &batch.Batch{
				InputIDs:     mlx.FromValues(p.tokens[c.start:c.start+c.n], 1, c.n),
				SeqOffsets:   []int32{int32(c.position)},
				SeqQueryLens: []int32{int32(c.n)},
				Media:        p.media.batchMedia(c.position, c.n),
				Layout:       p.media.rowLayout(),
			}
			out = p.r.split.RunStage(in, func() { _, aux = p.r.Model.Forward(b, cache.Layers(p.caches)) })
			state = p.state()
			if rank == last {
				state = append(state, aux)
			}
		}
		if p.step == 0 {
			p.hidden, p.dtype = stageShape(p.r.split, out)
		}

		// Rank s hands chunk step-s to rank s+1, each in its own slot, padded
		// to the longest chunk in flight.
		width := 0
		for s := range last {
			if j := p.step - s; valid(j) {
				width = max(width, p.chunks[j].n)
			}
		}
		if width > 0 {
			slots := make([]*mlx.Array, last)
			for s := range slots {
				if s == rank && out != nil {
					slots[s] = out
					if n := out.Dim(1); n < width {
						slots[s] = out.Concatenate(1, mlx.Zeros(p.dtype, 1, width-n, p.hidden))
					}
				} else {
					slots[s] = mlx.Zeros(p.dtype, 1, width, p.hidden)
				}
			}
			summed := group.AllSum(mlx.Stack(slots, 0))
			if rank > 0 && valid(p.step-rank+1) {
				n := p.chunks[p.step-rank+1].n
				received = summed.Slice(mlx.Slice(rank-1, rank), mlx.Slice(), mlx.Slice(0, n), mlx.Slice()).Reshape(1, n, p.hidden)
				state = append(state, received)
			} else {
				state = append(state, summed)
			}
		}
		mlx.Eval(state...)
		if received != nil {
			p.held.Attach(received)
			p.pending = received
		}
		if valid(i) {
			c := p.chunks[i]
			if rank == last {
				p.spec.committed(b.InputIDs, aux, c.position, b.Media)
			}
			p.media.free(c.position + c.n)
			p.done += c.n
			if rank == last {
				slog.Info("Prompt processing progress", "processed", p.done, "total", len(p.tokens))
			}
		}
	})
	mlx.ClearCache()
	p.step++
	return p.step >= len(p.chunks)+last
}

// stop drops the chunks no rank has started and finishes those in flight, so
// every rank stops with the same prefix in its caches.
func (p *prefillPipeline) stop() {
	p.chunks = p.chunks[:min(p.step, len(p.chunks))]
	for !p.advance() {
	}
}

func (p *prefillPipeline) close() {
	p.held.Close()
}

// stageShape gives every rank the width and type of the hidden state the
// stages hand on, from the first rank's first stage output.
func stageShape(split *model.Split, first *mlx.Array) (int, mlx.DType) {
	shape := []int32{0, 0}
	if first != nil {
		shape = []int32{int32(first.Dim(2)), int32(first.DType())}
	}
	shape = split.FromFirst(shape)
	return int(shape[0]), mlx.DType(shape[1])
}
