package cache

import (
	"fmt"
	"log/slog"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// kvFormats are the quantizations cache tests drive. Floating-point modes need a
// GPU backend; affine runs everywhere.
var kvFormats = []struct {
	name string
	q    nn.KVQuantization
}{
	{"affine8", nn.KVQuantization{Mode: "affine", GroupSize: 64, Bits: 8}},
	{"mxfp8", nn.KVQuantization{Mode: "mxfp8", GroupSize: 32, Bits: 8}},
	{"nvfp4", nn.KVQuantization{Mode: "nvfp4", GroupSize: 16, Bits: 4}},
	{"affine4", nn.KVQuantization{Mode: "affine", GroupSize: 64, Bits: 4}},
	{"mxfp4", nn.KVQuantization{Mode: "mxfp4", GroupSize: 32, Bits: 4}},
}

const (
	kvTestHeads = 2
	kvTestDim   = 64
	kvTestDType = mlx.DTypeBFloat16
)

// skipUnlessSupported skips formats whose quantization kernels need a GPU.
func skipUnlessSupported(t *mlxtest.T, q nn.KVQuantization) {
	if q.Mode != "affine" && !mlx.GPUIsAvailable() {
		t.Skip("floating-point quantization modes require a GPU backend")
	}
}

// kvPair drives a quantized cache and an unquantized reference through the same
// operations. The reference is the oracle: after every step the quantized cache
// must hold exactly the reference's values round-tripped through quantization.
type kvPair struct {
	t          *mlxtest.T
	newCache   func() Cache
	q, kq, vq  nn.KVQuantization
	got, ref   Cache
	rng        *rand.Rand
	heads, dim int
}

func newKVPair(t *mlxtest.T, q nn.KVQuantization, newCache func() Cache) *kvPair {
	p := &kvPair{
		t:        t,
		newCache: newCache,
		q:        q,
		got:      newCache(),
		ref:      newCache(),
		rng:      rand.New(rand.NewPCG(uint64(q.GroupSize), uint64(q.Bits))),
		heads:    kvTestHeads,
		dim:      kvTestDim,
	}
	p.kq, _ = q.ForDim(p.dim)
	p.vq, _ = q.ForDim(p.dim)
	pinQuantization([]Cache{p.ref}, nn.KVQuantization{})
	pinQuantization([]Cache{p.got}, q)
	return p
}

// pinQuantization sets an explicit storage quantization on the attention caches
// in caches, overriding the process default.
func pinQuantization(caches []Cache, q nn.KVQuantization) {
	for _, c := range caches {
		switch c := c.(type) {
		case *KVCache:
			c.quant.requested = q
		case *RotatingKVCache:
			c.quant.requested = q
		}
	}
}

// peer returns a pair of fresh caches of the same kind, sharing this pair's
// random stream.
func (p *kvPair) peer() *kvPair {
	peer := newKVPair(p.t, p.q, p.newCache)
	peer.rng = p.rng
	return peer
}

func (p *kvPair) free() {
	p.got.Free()
	p.ref.Free()
}

// seededPeer returns a peer pair advanced to offset, so that an interior
// snapshot can restore into it.
func (p *kvPair) seededPeer(offset int) *kvPair {
	peer := p.peer()
	if offset > 0 {
		peer.write(offset)
	}
	return peer
}

// block returns one [1, H, L, D] keys/values write with per-channel variety, so
// quantization groups are never degenerate.
func (p *kvPair) block(L int) (*mlx.Array, *mlx.Array) {
	make := func(sign float32) *mlx.Array {
		values := make([]float32, p.heads*L*p.dim)
		for i := range values {
			values[i] = sign * (1 + p.rng.Float32())
		}
		return mlx.FromValues(values, 1, p.heads, L, p.dim).AsType(kvTestDType)
	}
	return make(1), make(-1)
}

func (p *kvPair) write(L int) {
	p.update(p.block(L))
}

// update writes the same block to both caches and checks the two histories.
func (p *kvPair) update(keys, values *mlx.Array) *nn.KVHistory {
	got := p.got.(Attention).Update(newKVBatch(p.got.Offset(), keys.Dim(2)), keys, values)
	ref := p.ref.(Attention).Update(newKVBatch(p.ref.Offset(), keys.Dim(2)), keys, values)
	compareHistory(p.t, "update", p.kq, p.vq, got, ref)
	return got
}

// check compares the caches' offsets, live storage, State and View.
func (p *kvPair) check(label string) {
	if p.got.Offset() != p.ref.Offset() {
		p.t.Fatalf("%s: offset %d, want %d", label, p.got.Offset(), p.ref.Offset())
	}
	compareCacheState(p.t, label, p.kq, p.vq, p.got, p.ref)
	if p.got.Offset() > 0 {
		b := newKVBatch(p.got.Offset(), 1)
		compareHistory(p.t, label+": view", p.kq, p.vq,
			p.got.(Attention).View(b), p.ref.(Attention).View(b))
	}
}

// restore runs one restore on both caches, requires them to agree, and checks
// the resulting state.
func (p *kvPair) restore(label string, got, ref Snapshot, target int) bool {
	gotOK := p.got.Restore(got, target)
	refOK := p.ref.Restore(ref, target)
	if gotOK != refOK {
		p.t.Fatalf("%s: Restore = %v, want %v", label, gotOK, refOK)
	}
	p.check(label)
	return gotOK
}

func (p *kvPair) requireLazy(label string, s Snapshot) {
	if k, _ := snapshotPlanes(s); k != nil {
		p.t.Fatalf("%s: snapshot owns data; want the no-copy path", label)
	}
}

// compareSnapshot requires a snapshot to own its data and to hold the reference
// snapshot's values round-tripped through quantization.
func (p *kvPair) compareSnapshot(label string, got, ref Snapshot) {
	copyOutSnapshot(got)
	copyOutSnapshot(ref)
	gk, gv := snapshotPlanes(got)
	rk, rv := snapshotPlanes(ref)
	if len(gk) == 0 || len(rk) == 0 {
		p.t.Fatalf("%s: snapshot owns no data", label)
	}
	if len(gk) == 1 {
		p.t.Fatalf("%s: snapshot holds %d key planes, want quantized planes", label, len(gk))
	}
	p.sameRange(label, got, ref)
	sameValues(p.t, label+": snapshot keys", dequantBuffer(gk, p.kq), roundTrip(rk[0], p.kq))
	sameValues(p.t, label+": snapshot values", dequantBuffer(gv, p.vq), roundTrip(rv[0], p.vq))
}

// sameRange requires two snapshots to cover the same offsets.
func (p *kvPair) sameRange(label string, got, ref Snapshot) {
	gfrom, gto := snapshotRange(got)
	rfrom, rto := snapshotRange(ref)
	if gfrom != rfrom || gto != rto {
		p.t.Fatalf("%s: range [%d,%d), want [%d,%d)", label, gfrom, gto, rfrom, rto)
	}
}

// compareHistory checks a history against the reference history round-tripped
// through the expected quantization. The test data never survives a round trip
// unchanged, so a history not stored that way cannot match.
func compareHistory(t *mlxtest.T, label string, kq, vq nn.KVQuantization, got, ref *nn.KVHistory) {
	sameValues(t, label+": K", got.K(), roundTrip(ref.K(), kq))
	sameValues(t, label+": V", got.V(), roundTrip(ref.V(), vq))
}

// compareCacheState checks a cache's live keys and values, and that State
// returns every plane of them, keys first.
func compareCacheState(t *mlxtest.T, label string, kq, vq nn.KVQuantization, got, ref Cache) {
	gk, gv := liveKV(got)
	rk, rv := liveKV(ref)
	if gk == nil || rk == nil {
		if gk != nil || rk != nil {
			t.Fatalf("%s: only one cache holds data", label)
		}
		return
	}
	state := got.State()
	if len(state) != len(gk)+len(gv) {
		t.Fatalf("%s: State has %d arrays, want %d planes", label, len(state), len(gk)+len(gv))
	}
	for i, a := range slices.Concat(gk, gv) {
		if !slices.Equal(state[i].Dims(), a.Dims()) {
			t.Fatalf("%s: State[%d] shape %v, want %v", label, i, state[i].Dims(), a.Dims())
		}
	}
	sameValues(t, label+": keys", dequantBuffer(gk, kq), roundTrip(rk[0], kq))
	sameValues(t, label+": values", dequantBuffer(gv, vq), roundTrip(rv[0], vq))
}

// sameValues requires bit-identical values, compared as float32.
func sameValues(t *mlxtest.T, label string, got, want *mlx.Array) {
	if !slices.Equal(got.Dims(), want.Dims()) {
		t.Fatalf("%s: shape %v, want %v", label, got.Dims(), want.Dims())
	}
	g, w := contiguousFloats(got), contiguousFloats(want)
	if len(g) != len(w) {
		t.Fatalf("%s: %d values, want %d", label, len(g), len(w))
	}
	for i := range w {
		if g[i] != w[i] {
			t.Fatalf("%s: element %d = %v, want %v", label, i, g[i], w[i])
		}
	}
}

func contiguousFloats(a *mlx.Array) []float32 {
	a = mlx.Contiguous(a.AsType(mlx.DTypeFloat32), false)
	mlx.Eval(a)
	return a.Floats()
}

// roundTrip is the oracle transformation for one side.
func roundTrip(x *mlx.Array, q nn.KVQuantization) *mlx.Array {
	return q.Dequantize(q.Quantize(x), kvTestDType)
}

// dequantBuffer returns a stored buffer in the compute dtype.
func dequantBuffer(b kvBuffer, q nn.KVQuantization) *mlx.Array {
	if len(b) == 1 {
		return b[0]
	}
	return q.Dequantize(b.quantized(), kvTestDType)
}

// liveKV returns a cache's key and value buffers.
func liveKV(c Cache) (k, v kvBuffer) {
	switch c := c.(type) {
	case *KVCache:
		return c.live()
	case *RotatingKVCache:
		return c.live()
	}
	panic(fmt.Sprintf("cache: %T has no attention buffers", c))
}

// snapshotPlanes returns a snapshot's owned key and value buffers.
func snapshotPlanes(s Snapshot) (k, v kvBuffer) {
	switch s := s.(type) {
	case *kvSnapshot:
		return s.keys, s.values
	case *rotatingSnapshot:
		return s.keys, s.values
	}
	panic(fmt.Sprintf("cache: %T has no attention buffers", s))
}

func snapshotRange(s Snapshot) (from, to int) {
	switch s := s.(type) {
	case *kvSnapshot:
		return s.fromOffset, s.toOffset
	case *rotatingSnapshot:
		return s.fromOffset, s.toOffset
	}
	panic(fmt.Sprintf("cache: %T has no range", s))
}

func copyOutSnapshot(s Snapshot) {
	switch s := s.(type) {
	case *kvSnapshot:
		s.copyOut()
	case *rotatingSnapshot:
		s.copyOut()
	}
}

// TestKVQuantizedFullCache drives a full-attention cache through writes that
// grow and refill its buffer, lazy and owned snapshots, split, merge, peer
// restore and free, checking the oracle after every step.
func TestKVQuantizedFullCache(t *testing.T) {
	for _, f := range kvFormats {
		mlxtest.RunSubtest(t, f.name, func(t *mlxtest.T) {
			skipUnlessSupported(t, f.q)
			p := newKVPair(t, f.q, func() Cache { c := NewKVCache(); c.step = 16; return c })
			defer p.free()

			p.write(5)
			p.check("write 5")
			p.write(20)
			p.check("write 20")
			p.write(3)
			p.check("write 3")

			// A from-zero lazy snapshot restores into an empty peer, which has
			// no way to infer the planes' quantization and must adopt it.
			gotAll, refAll := p.got.Snapshot(0), p.ref.Snapshot(0)
			peer := p.peer()
			defer peer.free()
			if !peer.restore("peer restore", gotAll, refAll, 28) {
				t.Fatal("peer restore of a from-zero snapshot failed")
			}

			// A second lazy snapshot, a rewind past its start, and a write over
			// its slots: the overwrite must copy both planes out first.
			gotSnap, refSnap := p.got.Snapshot(4), p.ref.Snapshot(4)
			p.requireLazy("snapshot", gotSnap)
			if !p.restore("rewind", nil, nil, 8) {
				t.Fatal("rewind failed")
			}
			p.write(3)
			p.check("overwrite")
			p.compareSnapshot("copy-out", gotSnap, refSnap)
			p.compareSnapshot("from-zero", gotAll, refAll)

			// Split the owned snapshot and merge the halves back.
			gp, gc := p.got.Split(gotSnap, 16)
			rp, rc := p.ref.Split(refSnap, 16)
			p.compareSnapshot("split parent", gp, rp)
			p.compareSnapshot("split child", gc, rc)
			gmerged, rmerged := p.got.Merge(gp, gc), p.ref.Merge(rp, rc)
			p.sameRange("merged", gmerged, rmerged)
			interior := p.seededPeer(16)
			defer interior.free()
			if !interior.restore("merged restore", gmerged, rmerged, 28) {
				t.Fatal("restore of a merged owned snapshot failed")
			}

			// Two adjacent lazy captures merge by arithmetic, and a peer reads
			// a lazy snapshot without copying it.
			o := p.got.Offset()
			p.got.PrepareSnapshots([]int{o + 4, o + 8})
			p.ref.PrepareSnapshots([]int{o + 4, o + 8})
			p.write(8)
			gsnaps, rsnaps := p.got.TakeSnapshots(), p.ref.TakeSnapshots()
			defer gsnaps[0].Close()
			defer gsnaps[1].Close()
			defer rsnaps[0].Close()
			defer rsnaps[1].Close()
			glazy, rlazy := p.got.Merge(gsnaps[0], gsnaps[1]), p.ref.Merge(rsnaps[0], rsnaps[1])
			p.requireLazy("lazy merge", glazy)
			reader := p.seededPeer(o)
			defer reader.free()
			if !reader.restore("lazy peer restore", glazy, rlazy, o+8) {
				t.Fatal("peer restore of a lazy snapshot failed")
			}
			p.requireLazy("lazy merge after peer read", glazy)
			p.compareSnapshot("lazy merge", glazy, rlazy)

			// Split a lazy snapshot: both halves stay lazy and can restore.
			p.got.PrepareSnapshots([]int{o + 12})
			p.ref.PrepareSnapshots([]int{o + 12})
			p.write(4)
			gsnaps, rsnaps = p.got.TakeSnapshots(), p.ref.TakeSnapshots()
			gp, gc = p.got.Split(gsnaps[0], o+10)
			rp, rc = p.ref.Split(rsnaps[0], o+10)
			p.requireLazy("lazy split parent", gp)
			p.requireLazy("lazy split child", gc)
			p.sameRange("lazy split", gp, rp)
			if !interior.restore("lazy split restore", gc, rc, o+12) {
				t.Fatal("restore of a lazy split child failed")
			}

			// Freeing with lazy snapshots outstanding must copy them out.
			p.got.PrepareSnapshots([]int{o + 16})
			p.ref.PrepareSnapshots([]int{o + 16})
			p.write(4)
			gsnaps, rsnaps = p.got.TakeSnapshots(), p.ref.TakeSnapshots()
			p.requireLazy("free snapshot", gsnaps[0])
			p.free()
			p.compareSnapshot("free", gsnaps[0], rsnaps[0])
			p.compareSnapshot("free outstanding", gp, rp)
			gsnaps[0].Close()
			rsnaps[0].Close()
			gp.Close()
			rp.Close()
		})
	}
}

// TestKVQuantizedRotatingCache drives a sliding-window cache through single-token
// ring writes past the wrap point, block writes that linearize it, scheduled lazy
// captures and a ring write that copies them out.
func TestKVQuantizedRotatingCache(t *testing.T) {
	for _, f := range kvFormats {
		mlxtest.RunSubtest(t, f.name, func(t *mlxtest.T) {
			skipUnlessSupported(t, f.q)
			p := newKVPair(t, f.q, func() Cache { return NewRotatingKVCache(8) })
			defer p.free()
			p.got.(*RotatingKVCache).step = 4
			p.ref.(*RotatingKVCache).step = 4

			for i := range 10 {
				p.write(1)
				p.check(fmt.Sprintf("ring write %d", i))
			}
			// L>1 linearizes the wrapped ring, trims to the window and concats.
			p.write(4)
			p.check("block write")

			// Captures interior to a block write are lazy; the next ring write
			// reorders the buffer and must copy them out.
			o := p.got.Offset()
			p.got.PrepareSnapshots([]int{o + 1, o + 3})
			p.ref.PrepareSnapshots([]int{o + 1, o + 3})
			p.write(4)
			gsnaps, rsnaps := p.got.TakeSnapshots(), p.ref.TakeSnapshots()
			defer gsnaps[0].Close()
			defer gsnaps[1].Close()
			defer rsnaps[0].Close()
			defer rsnaps[1].Close()
			p.requireLazy("capture", gsnaps[0])
			p.check("block write with captures")
			p.write(1)
			p.check("copy-out write")
			p.compareSnapshot("copy-out", gsnaps[0], rsnaps[0])
			p.compareSnapshot("copy-out last", gsnaps[1], rsnaps[1])

			// An owned snapshot restores into a peer, which adopts its storage.
			gotSnap, refSnap := p.got.Snapshot(0), p.ref.Snapshot(0)
			defer gotSnap.Close()
			defer refSnap.Close()
			peer := p.peer()
			defer peer.free()
			if !peer.restore("peer restore", gotSnap, refSnap, p.got.Offset()) {
				t.Fatal("peer restore failed")
			}

			// Rotating merges keep the child and cannot split, on both sides.
			gmerged := p.got.Merge(p.got.Snapshot(p.got.Offset()-2), gotSnap)
			rmerged := p.ref.Merge(p.ref.Snapshot(p.ref.Offset()-2), refSnap)
			if gp, gc := p.got.Split(gmerged, 0); gp != nil || gc == nil {
				t.Fatal("rotating split returned a parent")
			}
			p.compareSnapshot("merged", gmerged, rmerged)
			if !peer.restore("merged restore", gmerged, rmerged, p.got.Offset()) {
				t.Fatal("restore of a merged snapshot failed")
			}

			// Freeing with a lazy capture outstanding must copy it out.
			o = p.got.Offset()
			p.got.PrepareSnapshots([]int{o + 1})
			p.ref.PrepareSnapshots([]int{o + 1})
			p.write(2)
			gsnaps, rsnaps = p.got.TakeSnapshots(), p.ref.TakeSnapshots()
			p.requireLazy("free capture", gsnaps[0])
			p.free()
			p.compareSnapshot("free", gsnaps[0], rsnaps[0])
			gsnaps[0].Close()
			rsnaps[0].Close()
		})
	}
}

// TestKVQuantizedOrderedWindow drives an ordered window through compaction and
// in-place appends, with a lazy capture that compaction moves rather than copies.
func TestKVQuantizedOrderedWindow(t *testing.T) {
	for _, f := range kvFormats {
		mlxtest.RunSubtest(t, f.name, func(t *mlxtest.T) {
			skipUnlessSupported(t, f.q)
			p := newKVPair(t, f.q, func() Cache { return NewOrderedWindowKVCache(8) })
			defer p.free()
			p.got.(*RotatingKVCache).step = 8
			p.ref.(*RotatingKVCache).step = 8

			p.write(12)
			p.check("long write")
			// Short writes append in place until the buffer fills, then compact.
			for i := range 10 {
				p.write(1 + i%3)
				p.check(fmt.Sprintf("short write %d", i))
			}

			// A capture at the write boundary stays lazy while in-place appends
			// keep its rows, and moves with them when the buffer compacts.
			o := p.got.Offset()
			p.got.PrepareSnapshots([]int{o})
			p.ref.PrepareSnapshots([]int{o})
			p.write(2)
			gsnaps, rsnaps := p.got.TakeSnapshots(), p.ref.TakeSnapshots()
			defer gsnaps[0].Close()
			defer rsnaps[0].Close()
			p.requireLazy("boundary capture", gsnaps[0])
			for i := range 8 {
				p.write(2)
				p.check(fmt.Sprintf("append %d", i))
			}
			p.compareSnapshot("boundary capture", gsnaps[0], rsnaps[0])
		})
	}
}

// TestKVQuantizedBatchAttention checks two batched rows through the shared
// attention batch, both from empty caches and after a write.
func TestKVQuantizedBatchAttention(t *testing.T) {
	for _, f := range kvFormats[:2] {
		mlxtest.RunSubtest(t, f.name, func(t *mlxtest.T) {
			skipUnlessSupported(t, f.q)
			kq, _ := f.q.ForDim(kvTestDim)
			owners := [4]Cache{NewKVCache(), NewKVCache(), NewKVCache(), NewKVCache()}
			for _, c := range owners {
				defer c.Free()
			}
			pinQuantization(owners[2:], nn.KVQuantization{})
			pinQuantization(owners[:2], f.q)
			g0, g1, r0, r1 := owners[0], owners[1], owners[2], owners[3]

			layers, err := Batch([][]Cache{{g0}, {g1}})
			if err != nil {
				t.Fatal(err)
			}
			refLayers, err := Batch([][]Cache{{r0}, {r1}})
			if err != nil {
				t.Fatal(err)
			}

			for _, L := range []int{3, 1} {
				values := make([]float32, 2*kvTestHeads*L*kvTestDim)
				for i := range values {
					values[i] = float32(1+i%7) * .5
				}
				keys := mlx.FromValues(values, 2, kvTestHeads, L, kvTestDim).AsType(kvTestDType)
				b := &batch.Batch{
					InputIDs:     mlx.Zeros(mlx.DTypeInt32, 2, L),
					SeqOffsets:   []int32{int32(g0.Offset()), int32(g1.Offset())},
					SeqQueryLens: []int32{int32(L), int32(L)},
				}
				got := layers[0].(Attention).Update(b, keys, mlx.Neg(keys))
				ref := refLayers[0].(Attention).Update(b, keys, mlx.Neg(keys))
				for i := range 2 {
					compareHistory(t, fmt.Sprintf("L=%d row %d update", L, i), kq, kq, got.Rows()[i], ref.Rows()[i])
				}
				view := layers[0].(Attention).View(b)
				refView := refLayers[0].(Attention).View(b)
				for i := range 2 {
					compareHistory(t, fmt.Sprintf("L=%d row %d view", L, i), kq, kq, view.Rows()[i], refView.Rows()[i])
				}
				for i, pair := range [][2]Cache{{g0, r0}, {g1, r1}} {
					compareCacheState(t, fmt.Sprintf("L=%d row %d", L, i), kq, kq, pair[0], pair[1])
				}
			}
		})
	}
}

// TestKVQuantizedHeadDimFallback checks that a head dim which does not split into
// whole groups keeps the whole cache unquantized and warns once, while a format
// that fits the same dim quantizes.
func TestKVQuantizedHeadDimFallback(t *testing.T) {
	const dim = 80
	for _, tt := range []struct {
		name      string
		q         nn.KVQuantization
		quantized bool
	}{
		{"mxfp8", kvFormats[1].q, false},
		{"nvfp4", kvFormats[2].q, true},
	} {
		mlxtest.RunSubtest(t, tt.name, func(t *mlxtest.T) {
			skipUnlessSupported(t, tt.q)
			c := NewKVCache()
			defer c.Free()
			c.quant.requested = tt.q

			values := make([]float32, kvTestHeads*3*dim)
			for i := range values {
				values[i] = float32(1 + i%5)
			}
			keys := mlx.FromValues(values, 1, kvTestHeads, 3, dim).AsType(kvTestDType)

			var logs strings.Builder
			history := func() *nn.KVHistory {
				previous := slog.Default()
				defer slog.SetDefault(previous)
				slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
				return c.Update(newKVBatch(0, 3), keys, keys)
			}()
			if got := c.quant.keys.Enabled(); got != tt.quantized {
				t.Fatalf("quantized = %v, want %v for head dim %d", got, tt.quantized, dim)
			}
			warned := strings.Contains(logs.String(), "head dims do not quantize")
			if warned == tt.quantized {
				t.Fatalf("warned = %v; want only the unquantized fallback to warn\n%s", warned, logs.String())
			}
			if tt.quantized {
				sameValues(t, "keys", history.K(), roundTrip(keys, tt.q))
			} else {
				sameValues(t, "keys", history.K(), keys)
				if state := c.State(); len(state) != 2 {
					t.Fatalf("fallback State has %d arrays, want 2", len(state))
				}
			}
		})
	}
}

// TestKVQuantizedIntegerValues covers index caches that store exact integer
// positions as values: a quantized setting keeps them as written, without the
// head-dim fallback warning, even when the dims would split into groups.
func TestKVQuantizedIntegerValues(t *testing.T) {
	const dim = 64
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := NewKVCache()
		defer c.Free()
		c.quant.requested = kvFormats[0].q

		keys := mlx.Zeros(kvTestDType, 1, kvTestHeads, 3, dim)
		positions := make([]int32, kvTestHeads*3*dim)
		for i := range positions {
			positions[i] = 16777217 + int32(i)
		}
		var logs strings.Builder
		previous := slog.Default()
		slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
		history := c.Update(newKVBatch(0, 3), keys, mlx.FromValues(positions, 1, kvTestHeads, 3, dim))
		slog.SetDefault(previous)

		if c.quant.keys.Enabled() || logs.Len() != 0 {
			t.Fatalf("integer values: quantized = %v, logs %q; want 16-bit and silent", c.quant.keys.Enabled(), logs.String())
		}
		if v := mlx.Contiguous(history.V(), false); v.DType() != mlx.DTypeInt32 || !slices.Equal(v.Ints(), positions) {
			t.Fatal("integer values changed in storage")
		}
	})
}

// TestKVQuantizedMLACache covers MLA caches, which store [latent, rope] keys and
// a zero-width value placeholder: keys quantize, the placeholder stays as
// written, and owned snapshots split, merge and restore across the mixed plane
// counts.
func TestKVQuantizedMLACache(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const dim, prefix, more, at = 576, 96, 32, 40
		q := kvFormats[0].q
		got, ref := NewKVCache(), NewKVCache()
		defer got.Free()
		defer ref.Free()
		got.quant.requested = q
		ref.quant.requested = nn.KVQuantization{}

		rng := rand.New(rand.NewPCG(1, 2))
		write := func(L int) {
			values := make([]float32, L*dim)
			for i := range values {
				values[i] = 1 + rng.Float32()
			}
			keys := mlx.FromValues(values, 1, 1, L, dim).AsType(kvTestDType)
			placeholder := mlx.Zeros(mlx.DTypeFloat32, 1, 1, L, 0)
			got.Update(newKVBatch(got.Offset(), L), keys, placeholder)
			ref.Update(newKVBatch(ref.Offset(), L), keys, placeholder)
			if kq, vq := got.quant.keys, got.quant.values; !kq.Enabled() || vq.Enabled() {
				t.Fatalf("storage keys=%+v values=%+v; want quantized keys and raw values", kq, vq)
			}
		}
		checkKeys := func(label string) {
			b := newKVBatch(got.Offset(), 1)
			sameValues(t, label, got.View(b).K(), roundTrip(ref.View(b).K(), q))
		}

		write(prefix)
		checkKeys("prefix")
		snap, refSnap := got.Snapshot(0), ref.Snapshot(0)
		write(more)
		snap.(*kvSnapshot).copyOut()
		refSnap.(*kvSnapshot).copyOut()

		parent, child := got.Split(snap, at)
		refParent, refChild := ref.Split(refSnap, at)
		merged, refMerged := got.Merge(parent, child), ref.Merge(refParent, refChild)
		defer merged.Close()
		defer refMerged.Close()

		got.Free()
		ref.Free()
		got.quant.requested = q
		if !got.Restore(merged, prefix) || !ref.Restore(refMerged, prefix) {
			t.Fatal("restore of the merged snapshot failed")
		}
		checkKeys("restored")
	})
}

// TestKVQuantizedMemoryAccounting checks that accounting counts every plane, and
// that a quantized cache drops to its storage ratio.
func TestKVQuantizedMemoryAccounting(t *testing.T) {
	for _, f := range kvFormats[:2] {
		mlxtest.RunSubtest(t, f.name, func(t *mlxtest.T) {
			skipUnlessSupported(t, f.q)
			const heads, dim, tokens = 2, 128, 8
			got, ref := NewKVCache(), NewKVCache()
			defer got.Free()
			defer ref.Free()
			pinQuantization([]Cache{ref}, nn.KVQuantization{})
			pinQuantization([]Cache{got}, f.q)

			values := make([]float32, heads*tokens*dim)
			for i := range values {
				values[i] = float32(1+i%11) - 5
			}
			k := mlx.FromValues(values, 1, heads, tokens, dim).AsType(kvTestDType)
			got.Update(newKVBatch(0, tokens), k, mlx.Neg(k))
			ref.Update(newKVBatch(0, tokens), k, mlx.Neg(k))

			perToken := func(c Cache) int64 {
				k, v := liveKV(c)
				return int64(k.NumBytes()+v.NumBytes()) / int64(tokens)
			}
			// EstimateMemory charges the live bytes per token over 2 sides of an
			// exact multiple of the cache step.
			count := int64(2 * 1024)
			for _, tc := range []struct {
				name  string
				cache Cache
			}{{"quantized", got}, {"reference", ref}} {
				estimated, ok := EstimateMemory(tc.cache, 1024, 2)
				if !ok || estimated != perToken(tc.cache)*count {
					t.Fatalf("%s: EstimateMemory = %d, want %d", tc.name, estimated, perToken(tc.cache)*count)
				}
			}

			// 16-bit storage against 8.5 bits per element for affine 8-bit with
			// group 64, and 8.25 for mxfp8.
			bits := 8.25
			if f.name == "affine8" {
				bits = 8.5
			}
			want := bits / 16
			if ratio := float64(perToken(got)) / float64(perToken(ref)); math.Abs(ratio-want) > 1e-9 {
				t.Fatalf("live storage ratio %g, want %g", ratio, want)
			}
			if ratio := float64(CopyBytes(got)) / float64(CopyBytes(ref)); math.Abs(ratio-want) > 1e-9 {
				t.Fatalf("CopyBytes ratio %g, want %g", ratio, want)
			}

			gsnap, rsnap := got.Snapshot(0), ref.Snapshot(0)
			defer gsnap.Close()
			defer rsnap.Close()
			if ratio := float64(PendingCopyBytes(gsnap)) / float64(PendingCopyBytes(rsnap)); math.Abs(ratio-want) > 1e-9 {
				t.Fatalf("PendingCopyBytes ratio %g, want %g", ratio, want)
			}
		})
	}
}
