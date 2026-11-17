package nn

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
)

// Segment is a run of equal units along a weight's axis: Units heads of Size
// rows each, or Units single channels. A tensor split keeps each rank's
// contiguous share of every segment's units, so a packed projection
// ([q | k | v], [gate | up]) is declared as its segments in order.
type Segment struct{ Units, Size, Align int }

// Heads is n heads of dim rows each.
func Heads(n, dim int) Segment { return Segment{Units: n, Size: dim} }

// Channels is n single channels.
func Channels(n int) Segment { return Segment{Units: n, Size: 1} }

// Aligned cuts the segment's units in whole blocks of n, such as the
// quantization groups of the projection that reads them, so ranks' shares may
// differ by a block.
func (seg Segment) Aligned(n int) Segment {
	seg.Align = n
	return seg
}

// InputAlign is how many input columns of a projection a row-parallel cut
// must keep together: a quantization group and packed word, or one.
func InputAlign(l LinearLayer) int {
	q, ok := l.(*QuantizedLinear)
	if !ok {
		return 1
	}
	return quantAlign(q.GroupSize, q.Bits)
}

// quantAlign is the least common multiple of a quantization group and the
// values one packed 32-bit word holds.
func quantAlign(groupSize, bits int) int { return lcm(groupSize, 32/bits) }

// Shard is one rank's share of a tensor split: Rank of Size. A Shard of size
// one keeps everything, so a model declares its cuts on every load. Cuts record
// the first error and pass their input through after it: a block declares all
// of its cuts and checks Err once.
type Shard struct {
	Rank, Size int
	err        error
}

// Err is the first cut that could not be made.
func (s *Shard) Err() error { return s.err }

func (s *Shard) whole() bool { return s == nil || s.Size <= 1 || s.err != nil }

func (s *Shard) fail(err error) {
	if s.err == nil {
		s.err = err
	}
}

// units is the rank's share [u0, u1) of n units: an equal part, or, with fewer
// units than ranks, the one unit its group of ranks shares (KV heads).
func (s *Shard) units(n int) (int, int, error) {
	switch {
	case n%s.Size == 0:
		return s.Rank * n / s.Size, (s.Rank + 1) * n / s.Size, nil
	case n > 0 && n < s.Size && s.Size%n == 0:
		u := s.Rank * n / s.Size
		return u, u + 1, nil
	}
	return 0, 0, fmt.Errorf("%d units cannot be shared by %d ranks", n, s.Size)
}

// kernelBlock is the input width CUDA's quantized matmuls tile in. A share of
// another width runs prefill through a matrix-vector kernel, several times
// slower, so quantized shares keep whole kernel blocks where the units allow.
const kernelBlock = 64

// share is the rank's units [u0, u1) of seg: whole blocks when aligned.
func (s *Shard) share(seg Segment) (int, int, error) {
	if seg.Align <= 1 {
		return s.units(seg.Units)
	}
	align := seg.Align
	if b := lcm(align, kernelBlock); seg.Units%b == 0 && seg.Units/b >= s.Size {
		align = b
	}
	blocks := seg.Units / align
	if seg.Units%align != 0 || blocks < s.Size {
		return 0, 0, fmt.Errorf("%d units in blocks of %d cannot be shared by %d ranks", seg.Units, align, s.Size)
	}
	return s.Rank * blocks / s.Size * align, (s.Rank + 1) * blocks / s.Size * align, nil
}

func lcm(a, b int) int {
	x, y := a, b
	for y != 0 {
		x, y = y, x%y
	}
	return a / x * b
}

// Local is how many of n units this rank keeps, one shared with a group of
// ranks when there are fewer units than ranks (KV heads).
func (s *Shard) Local(n int) int {
	if s.whole() {
		return n
	}
	u0, u1, err := s.units(n)
	if err != nil {
		s.fail(err)
		return n
	}
	return u1 - u0
}

// Own is how many of n units this rank keeps when no rank may share one: the
// heads a row-parallel projection reads.
func (s *Shard) Own(n int) int {
	if s.whole() {
		return n
	}
	if n%s.Size != 0 {
		s.fail(fmt.Errorf("%d units cannot be cut into %d equal shares", n, s.Size))
		return n
	}
	return n / s.Size
}

type span struct{ start, stop int }

// spans are this rank's row ranges of segs laid end to end, and the rows
// they span in all.
func (s *Shard) spans(segs []Segment) ([]span, int) {
	var out []span
	base := 0
	for _, seg := range segs {
		u0, u1, err := s.share(seg)
		if err != nil {
			s.fail(err)
			return nil, 0
		}
		out = append(out, span{base + u0*seg.Size, base + u1*seg.Size})
		base += seg.Units * seg.Size
	}
	return out, base
}

func indices(spans []span, per int) []int32 {
	var idx []int32
	for _, sp := range spans {
		for i := sp.start / per; i < sp.stop/per; i++ {
			idx = append(idx, int32(i))
		}
	}
	return idx
}

// Column keeps this rank's output rows of a projection: a column-parallel
// projection, whose output each rank uses as is.
func (s *Shard) Column(l LinearLayer, segs ...Segment) LinearLayer {
	if s.whole() || l == nil {
		return l
	}
	spans, total := s.spans(segs)
	if s.err != nil {
		return l
	}
	if total != int(l.OutputDim()) {
		s.fail(fmt.Errorf("segments cover %d of %d output rows", total, l.OutputDim()))
		return l
	}
	out, err := takeOutputs(l, indices(spans, 1))
	if err != nil {
		s.fail(err)
		return l
	}
	return out
}

// Row keeps this rank's input columns of a projection: a row-parallel
// projection, whose partial outputs the ranks sum. Its input is one segment
// whose units divide evenly or in aligned blocks (no rank may share a unit),
// and rank 0 alone keeps the bias.
func (s *Shard) Row(l LinearLayer, seg Segment) LinearLayer {
	if s.whole() || l == nil {
		return l
	}
	if seg.Align <= 1 && seg.Units%s.Size != 0 {
		s.fail(fmt.Errorf("%d input units cannot be cut into %d equal shares", seg.Units, s.Size))
		return l
	}
	in, err := inputDim(l)
	if err == nil && in != seg.Units*seg.Size {
		err = fmt.Errorf("segment covers %d of %d input columns", seg.Units*seg.Size, in)
	}
	if err != nil {
		s.fail(err)
		return l
	}
	spans, _ := s.spans([]Segment{seg})
	if s.err != nil {
		return l
	}
	out, err := sliceInputs(l, spans[0].start, spans[0].stop, s.Rank == 0)
	if err != nil {
		s.fail(err)
		return l
	}
	return out
}

// Take keeps this rank's rows of segs along axis of a weight or parameter
// (expert stacks, per-head parameters, conv taps). per is how many rows one
// element of the axis holds (packed quantized words, quantization groups); a
// rank's rows must start and end on whole elements. A nil a stays nil.
func (s *Shard) Take(a *mlx.Array, axis, per int, segs ...Segment) *mlx.Array {
	if s.whole() || a == nil {
		return a
	}
	spans, total := s.spans(segs)
	if s.err != nil {
		return a
	}
	if total != a.Dim(axis)*per {
		s.fail(fmt.Errorf("segments cover %d of %d rows on axis %d", total, a.Dim(axis)*per, axis))
		return a
	}
	for _, sp := range spans {
		if sp.start%per != 0 || sp.stop%per != 0 {
			s.fail(fmt.Errorf("rows [%d, %d) split a %d-row element", sp.start, sp.stop, per))
			return a
		}
	}
	idx := indices(spans, per)
	return mlx.Contiguous(mlx.Take(a, mlx.NewArrayInt32(idx, []int32{int32(len(idx))}), axis), false)
}

// rowScales cuts a per-row scale bank along its last axis when it has one
// entry per row of segs; a per-tensor or per-expert scale applies to every row
// and stays whole.
func (s *Shard) rowScales(a *mlx.Array, segs ...Segment) *mlx.Array {
	if s.whole() || a == nil || a.NumDims() < 2 {
		return a
	}
	_, total := s.spans(segs)
	if a.Dim(a.NumDims()-1) != total {
		return a
	}
	return s.Take(a, a.NumDims()-1, 1, segs...)
}

// ExpertStack points at one stacked expert projection, quantized as
// [experts, out, in] with packed input (Weight, Scales, Biases, GlobalScales,
// Bits, GroupSize) or dense as [experts, in, out] for GatherMM (Dense). Nil
// fields are absent.
type ExpertStack struct {
	Weight, Scales, Biases, GlobalScales, Dense **mlx.Array
	Bits, GroupSize                             int
}

func deref(p **mlx.Array) *mlx.Array {
	if p == nil {
		return nil
	}
	return *p
}

func set(p **mlx.Array, a *mlx.Array) {
	if p != nil {
		*p = a
	}
}

func equalParts(n, parts, align int) []Segment {
	segs := make([]Segment, parts)
	for i := range segs {
		segs[i] = Channels(n / parts).Aligned(align)
	}
	return segs
}

// Experts keeps every expert's share of its intermediate channels: the output
// rows of a fused [gate | up] stack or of separate gate and up stacks, and the
// same input channels of down, whose partial outputs the ranks sum. Shares are
// whole blocks of down's quantization groups.
func (s *Shard) Experts(gateUp, gate, up, down ExpertStack) {
	align := 1
	if deref(down.Weight) != nil {
		align = quantAlign(down.GroupSize, down.Bits)
	}
	s.expertOutputs(gateUp, 2, align)
	s.expertOutputs(gate, 1, align)
	s.expertOutputs(up, 1, align)
	if q := deref(down.Weight); q != nil {
		perWord := 32 / down.Bits
		in := Channels(q.Dim(2) * perWord).Aligned(align)
		set(down.Weight, s.Take(q, 2, perWord, in))
		set(down.Scales, s.Take(deref(down.Scales), 2, down.GroupSize, in))
		set(down.Biases, s.Take(deref(down.Biases), 2, down.GroupSize, in))
	} else if d := deref(down.Dense); d != nil {
		set(down.Dense, s.Take(d, 1, 1, Channels(d.Dim(1)).Aligned(align)))
	}
}

// expertOutputs keeps every expert's share of the output channels of its
// stack, cut as parts equal segments.
func (s *Shard) expertOutputs(e ExpertStack, parts, align int) {
	if q := deref(e.Weight); q != nil {
		segs := equalParts(q.Dim(1), parts, align)
		set(e.Weight, s.Take(q, 1, 1, segs...))
		set(e.Scales, s.Take(deref(e.Scales), 1, 1, segs...))
		set(e.Biases, s.Take(deref(e.Biases), 1, 1, segs...))
		set(e.GlobalScales, s.rowScales(deref(e.GlobalScales), segs...))
	} else if d := deref(e.Dense); d != nil {
		set(e.Dense, s.Take(d, 2, 1, equalParts(d.Dim(2), parts, align)...))
	}
}
