package cache

import (
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Attention is the contract for caches that back attention layers
// (KVCache, RotatingKVCache).
type Attention interface {
	Layer

	// Update appends (k, v) and returns an opaque nn.KVHistory for
	// this layer's SDPA.
	Update(b *batch.Batch, keys, values *mlx.Array) *nn.KVHistory

	// View returns the current attention history without writing.
	View(b *batch.Batch) *nn.KVHistory
}

type KVCache struct {
	keys, values kvBuffer
	quant        kvQuant
	scope        *mlx.Scope
	offset       int
	step         int

	snapshots pendingSnapshots

	// lazySnapshots index into the live keys/values buffer rather than owning a
	// copy (see kvSnapshot); the cache copies them out before overwriting or
	// freeing the slots they name.
	lazySnapshots []*kvSnapshot
}

func NewKVCache() *KVCache {
	return &KVCache{step: 256, scope: mlx.NewScope(), quant: kvQuant{requested: defaultKVQuantization()}}
}

// Assumes B = 1; heterogeneous batches are not supported.
func (c *KVCache) Update(_ *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	start := c.offset
	newK, newV := c.appendKV(c.quant.block(keys, values))
	c.captureLazySnapshots(start, c.offset)
	return c.quant.history(newK, newV, nil)
}

// appendKV is the raw write path shared by Update and Restore.
func (c *KVCache) appendKV(keys, values kvBuffer) (kvBuffer, kvBuffer) {
	L := keys.Dim(2)

	prev := c.offset

	// This write fills slots [prev, prev+L). Copy out any still-lazy snapshot
	// whose slots it would overwrite — only appends refilling after a rewind
	// find any, since ordinary appends stay above every snapshot. copyOut
	// removes the snapshot from c.lazySnapshots, so range over a clone to
	// avoid skipping entries as the slice shrinks.
	for _, s := range slices.Clone(c.lazySnapshots) {
		if s.fromOffset < prev+L && s.toOffset > prev {
			s.copyOut()
		}
	}

	// Grow buffer if needed
	if c.keys == nil || (prev+L) > c.keys.Dim(2) {
		steps := (c.step + L - 1) / c.step
		newKeys := keys.zeroCapacity(steps * c.step)
		newValues := values.zeroCapacity(steps * c.step)

		if c.keys != nil {
			if prev%c.step != 0 {
				c.keys.set(c.keys.slice(0, prev))
				c.values.set(c.values.slice(0, prev))
			}
			c.keys.set(c.keys.concat(newKeys))
			c.values.set(c.values.concat(newValues))
		} else {
			c.keys, c.values = newKeys, newValues
			c.scope.Attach(kvArrays(c.keys, c.values)...)
		}
	}

	c.offset += L
	c.keys.set(c.keys.sliceUpdate(keys, prev, c.offset))
	c.values.set(c.values.sliceUpdate(values, prev, c.offset))

	return c.keys.slice(0, c.offset), c.values.slice(0, c.offset)
}

// live returns the buffers sliced to the valid range.
func (c *KVCache) live() (k, v kvBuffer) {
	if c.keys == nil || c.values == nil {
		return nil, nil
	}
	return c.keys.slice(0, c.offset), c.values.slice(0, c.offset)
}

// View returns the current cache contents as attention history without writing.
func (c *KVCache) View(_ *batch.Batch) *nn.KVHistory {
	k, v := c.live()
	if k == nil {
		return nn.NewKVHistory(nil, nil, nil)
	}
	return c.quant.history(k, v, nil)
}

func (c *KVCache) State() []*mlx.Array {
	k, v := c.live()
	if k == nil {
		return nil
	}
	return kvArrays(k, v)
}

// StorageFormat names the configured KV storage, empty for 16-bit.
func (c *KVCache) StorageFormat() string { return c.quant.storageFormat() }

func (c *KVCache) PrepareSnapshots(offsets []int) { c.snapshots.prepare(c.offset, offsets) }
func (c *KVCache) TakeSnapshots() []Snapshot      { return c.snapshots.take() }

// captureLazySnapshots records edge-local snapshots for the scheduled offsets the
// write [start, end) reached. A KVCache snapshot is a pure index into the
// contiguous append-only buffer, so the write needs no segmenting: one appendKV
// lays down [start, end), then each scheduled offset o captures the edge
// [base, o) by arithmetic, where base is the previous boundary (running cursor).
// Offsets are ascending, so the edges match what segmentation would produce. An
// offset scheduled at start captures a zero-width range and stays nil; rolling
// back there is a live rewind.
func (c *KVCache) captureLazySnapshots(start, end int) {
	for _, o := range c.snapshots.scheduledIn(start, end) {
		c.snapshots.captureReached(o, func(int) Snapshot { return c.lazySnapshot(c.snapshots.base, o) })
	}
}

// kvSnapshot holds paged-out KV data for a range [fromOffset, toOffset).
//
// A snapshot is initially lazy: keys/values are nil and the data lives in the
// issuing cache's buffer at [fromOffset, toOffset). It costs nothing to capture
// and, holding no MLX handle on that buffer, never blocks the in-place append
// donation. The cache copies the range into owned keys/values (copyOut) before
// it overwrites or frees those slots, after which the snapshot is independent
// and cache is nil.
type kvSnapshot struct {
	keys, values         kvBuffer
	quant                kvQuantRecord // storage the planes were taken with
	scope                *mlx.Scope    // holds keys and values once copied out
	fromOffset, toOffset int
	cache                *KVCache // issuer while lazy; nil once copied out

	// onMaterialize, if set, is fired once from copyOut with the newly-owned
	// byte count so an owner (e.g. the trie's pagedOutBytes counter) can pick
	// up bytes that were free while the snapshot was lazy.
	onMaterialize func(delta int)
}

func (s *kvSnapshot) Size() int {
	if s.keys != nil {
		return s.keys.NumBytes() + s.values.NumBytes()
	}
	// Lazy snapshots own no extra memory: the range still lives in the
	// issuing cache's buffer.
	return 0
}

func (s *kvSnapshot) pendingBytes() int {
	if s.cache == nil || s.keys != nil {
		return 0
	}
	c := s.cache
	// A one-head slice is contiguous and can retain the full backing buffer.
	// Its next overwrite may therefore copy the whole live buffer.
	if c.keys.Dim(0)*c.keys.Dim(1) == 1 {
		return c.keys.NumBytes() + c.values.NumBytes()
	}
	return (c.keys.NumBytes() + c.values.NumBytes()) / c.keys.Dim(2) * (s.toOffset - s.fromOffset)
}

func (s *kvSnapshot) SetMaterializeHook(fn func(delta int)) { s.onMaterialize = fn }

func (s *kvSnapshot) Close() {
	s.scope.Close()
	if s.cache != nil {
		s.cache.dropLazySnapshot(s)
		s.cache = nil
	}
}

// copyOut converts a lazy snapshot into an owned [fromOffset, toOffset) copy. It
// is a no-op once the snapshot already owns its data. The copy is an independent
// MLX handle on its own bytes, so a following in-place write to the live buffer
// reallocates rather than mutating data the snapshot still names.
func (s *kvSnapshot) copyOut() {
	if s.keys != nil {
		return
	}
	c := s.cache
	copies := mlx.ScopedAsyncEval(func() []*mlx.Array {
		kSlice := c.keys.slice(s.fromOffset, s.toOffset)
		vSlice := c.values.slice(s.fromOffset, s.toOffset)
		return kvArrays(kSlice.contiguous(), vSlice.contiguous())
	})
	s.scope = mlx.NewScope()
	s.scope.Attach(copies...)

	s.keys, s.values = splitKV(copies, s.quant.keys, s.quant.values)
	c.dropLazySnapshot(s)
	s.cache = nil

	if s.onMaterialize != nil {
		s.onMaterialize(s.keys.NumBytes() + s.values.NumBytes())
		s.onMaterialize = nil
	}
}

func (c *KVCache) addLazySnapshot(s *kvSnapshot) { c.lazySnapshots = append(c.lazySnapshots, s) }

func (c *KVCache) dropLazySnapshot(s *kvSnapshot) {
	if i := slices.Index(c.lazySnapshots, s); i >= 0 {
		c.lazySnapshots = slices.Delete(c.lazySnapshots, i, i+1)
	}
}

func (c *KVCache) Snapshot(fromOffset int) Snapshot {
	return c.lazySnapshot(fromOffset, c.offset)
}

// lazySnapshot records a lazy [fromOffset, toOffset) snapshot indexing into the
// live buffer. It returns nil for an empty range (the zero-width edge of an
// offset scheduled at the current position).
func (c *KVCache) lazySnapshot(fromOffset, toOffset int) Snapshot {
	if c.keys == nil || toOffset <= fromOffset {
		return nil
	}
	s := &kvSnapshot{
		fromOffset: fromOffset,
		toOffset:   toOffset,
		cache:      c,
		quant:      c.quant.record(),
	}
	c.addLazySnapshot(s)
	return s
}

func (c *KVCache) Restore(snapshot Snapshot, target int) bool {
	if target < 0 {
		return false
	}

	if snapshot == nil {
		if target > c.offset {
			return false
		}
		c.offset = target
		return true
	}

	snap := snapshot.(*kvSnapshot)

	if target > snap.toOffset || c.offset < snap.fromOffset {
		return false
	}

	// A lazy snapshot still in our own set indexes data that is, by construction,
	// still live in our buffer at [fromOffset, toOffset): appendKV copies out any
	// lazy snapshot before overwriting its slots, so one that has stayed lazy was
	// never clobbered.
	if snap.cache == c && snap.keys == nil {
		c.offset = min(target, snap.toOffset)
		return true
	}

	// Copy into this cache directly. A lazy peer snapshot can remain lazy:
	// the slice holds its source arrays until our write has evaluated.
	c.quant.adopt(snap.quant)
	c.offset = snap.fromOffset
	mlx.Scoped(func() {
		keys, values := snap.keys, snap.values
		if snap.cache != nil {
			keys = snap.cache.keys.slice(snap.fromOffset, snap.toOffset)
			values = snap.cache.values.slice(snap.fromOffset, snap.toOffset)
		}
		c.appendKV(keys, values)
	})

	// Clamp to target if needed (target may be less than full snapshot).
	if target < c.offset {
		c.offset = target
	}

	return true
}

func (c *KVCache) Merge(parent, child Snapshot) Snapshot {
	if parent == nil || child == nil {
		if parent != nil {
			parent.Close()
		}
		if child != nil {
			child.Close()
		}
		return nil
	}
	p := parent.(*kvSnapshot)
	ch := child.(*kvSnapshot)

	// Two adjacent lazy snapshots into the same live buffer merge by arithmetic:
	// the combined range [p.from, ch.to) is a single contiguous snapshot, no copy.
	if p.keys == nil && ch.keys == nil && p.cache == ch.cache && p.toOffset == ch.fromOffset {
		merged := &kvSnapshot{fromOffset: p.fromOffset, toOffset: ch.toOffset, cache: p.cache, quant: p.quant}
		p.cache.addLazySnapshot(merged)
		p.Close()
		ch.Close()
		return merged
	}

	// At least one is an owned copy in its own buffer: concatenate so Restore's
	// single-array appendKV sees one buffer. Own both first.
	p.copyOut()
	ch.copyOut()

	merged := &kvSnapshot{
		scope:      mlx.NewScope(),
		fromOffset: p.fromOffset,
		toOffset:   ch.toOffset,
		quant:      p.quant,
	}
	joined := mlx.ScopedAsyncEval(func() []*mlx.Array {
		joined := kvArrays(p.keys.concat(ch.keys), p.values.concat(ch.values))
		p.Close()
		ch.Close()
		return joined
	})
	merged.scope.Attach(joined...)
	merged.keys, merged.values = splitKV(joined, merged.quant.keys, merged.quant.values)

	return merged
}

func (c *KVCache) Split(snapshot Snapshot, at int) (Snapshot, Snapshot) {
	if snapshot == nil {
		return nil, nil
	}
	snap := snapshot.(*kvSnapshot)
	splitIdx := at - snap.fromOffset
	seqLen := snap.toOffset - snap.fromOffset
	if splitIdx <= 0 {
		return nil, snapshot
	}
	if splitIdx >= seqLen {
		return snapshot, nil
	}

	// Lazy: split is pure arithmetic into two adjacent lazy snapshots.
	if snap.keys == nil {
		p := &kvSnapshot{fromOffset: snap.fromOffset, toOffset: at, cache: snap.cache, quant: snap.quant}
		ch := &kvSnapshot{fromOffset: at, toOffset: snap.toOffset, cache: snap.cache, quant: snap.quant}
		snap.cache.addLazySnapshot(p)
		snap.cache.addLazySnapshot(ch)
		snap.Close()
		return p, ch
	}

	p := &kvSnapshot{scope: mlx.NewScope(), fromOffset: snap.fromOffset, toOffset: at, quant: snap.quant}
	ch := &kvSnapshot{scope: mlx.NewScope(), fromOffset: at, toOffset: snap.toOffset, quant: snap.quant}
	planes := len(snap.keys) + len(snap.values)
	halves := mlx.ScopedAsyncEval(func() []*mlx.Array {
		var halves []*mlx.Array
		halves = append(halves, snap.keys.slice(0, splitIdx).contiguous()...)
		halves = append(halves, snap.values.slice(0, splitIdx).contiguous()...)
		halves = append(halves, snap.keys.slice(splitIdx, seqLen).contiguous()...)
		halves = append(halves, snap.values.slice(splitIdx, seqLen).contiguous()...)
		snap.Close()
		return halves
	})
	p.scope.Attach(halves[:planes]...)
	ch.scope.Attach(halves[planes:]...)
	p.keys, p.values = splitKV(halves[:planes], p.quant.keys, p.quant.values)
	ch.keys, ch.values = splitKV(halves[planes:], ch.quant.keys, ch.quant.values)

	return p, ch
}

func (c *KVCache) Free() {
	// Freeing drops the buffer every lazy snapshot indexes into; own their data
	// first so they survive independently. copyOut drops the snapshot from
	// c.lazySnapshots, so iterate over a clone to avoid skipping.
	for _, s := range slices.Clone(c.lazySnapshots) {
		s.copyOut()
	}
	c.scope.Close()
	c.keys, c.values = nil, nil
	c.offset = 0
	c.snapshots = pendingSnapshots{}
	c.quant.reset()
}

func (c *KVCache) Offset() int { return c.offset }
