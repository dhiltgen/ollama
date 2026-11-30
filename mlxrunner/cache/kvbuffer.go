package cache

import (
	"fmt"
	"log/slog"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// kvBuffer is one side of an attention cache's storage: a single array when
// unquantized, or a quantized data/scales/biases plane set. Every plane shares
// the [B, H, T] leading axes, so one axis-2 operation applies to them all.
type kvBuffer []*mlx.Array

// Dim returns dim of the first plane. Packed planes differ in dim 3 only.
func (b kvBuffer) Dim(dim int) int { return b[0].Dim(dim) }

// Dims returns the first plane's shape.
func (b kvBuffer) Dims() []int { return b[0].Dims() }

// headDim returns the width of the vectors one side holds. Packed data spans
// fewer columns than the vectors it stores, so a quantized side counts its
// groups from the scales plane instead.
func (b kvBuffer) headDim(q nn.KVQuantization) int {
	if !q.Enabled() {
		return b.Dim(3)
	}
	return b[1].Dim(3) * q.GroupSize
}

func (b kvBuffer) NumBytes() int {
	var bytes int
	for _, a := range b {
		bytes += a.NumBytes()
	}
	return bytes
}

func (b kvBuffer) slice(start, end int) kvBuffer {
	out := make(kvBuffer, len(b))
	for i, a := range b {
		out[i] = a.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice())
	}
	return out
}

func (b kvBuffer) sliceUpdate(other kvBuffer, start, end int) kvBuffer {
	b.checkPlanes(other)
	out := make(kvBuffer, len(b))
	for i, a := range b {
		out[i] = a.SliceUpdate(other[i], mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice())
	}
	return out
}

func (b kvBuffer) concat(other kvBuffer) kvBuffer {
	b.checkPlanes(other)
	out := make(kvBuffer, len(b))
	for i, a := range b {
		out[i] = a.Concatenate(2, other[i])
	}
	return out
}

func (b kvBuffer) contiguous() kvBuffer {
	out := make(kvBuffer, len(b))
	for i, a := range b {
		out[i] = mlx.Contiguous(a, false)
	}
	return out
}

func (b kvBuffer) clone() kvBuffer {
	out := make(kvBuffer, len(b))
	for i, a := range b {
		out[i] = a.Clone()
	}
	return out
}

// set replaces each plane in place, so the cache keeps its handles and scope.
func (b kvBuffer) set(other kvBuffer) {
	b.checkPlanes(other)
	for i, a := range b {
		a.Set(other[i])
	}
}

// zeroCapacity allocates n zero positions shaped like b, one per plane.
func (b kvBuffer) zeroCapacity(n int) kvBuffer {
	out := make(kvBuffer, len(b))
	for i, a := range b {
		out[i] = mlx.Zeros(a.DType(), a.Dim(0), a.Dim(1), n, a.Dim(3))
	}
	return out
}

// kvBufferFrom rebuilds one side's buffer from an ordered plane list stored
// with q.
func kvBufferFrom(arrays []*mlx.Array, q nn.KVQuantization) kvBuffer {
	n := planeCount(q)
	return kvBuffer(arrays[:n:n])
}

// planeCount is the number of arrays one side stored with q occupies.
func planeCount(q nn.KVQuantization) int {
	switch {
	case !q.Enabled():
		return 1
	case q.Mode == "affine":
		return 3
	default:
		return 2
	}
}

// quantized splits b into the plane set a quantized history takes. A side
// stored unquantized carries only Data.
func (b kvBuffer) quantized() nn.QuantizedKV {
	kv := nn.QuantizedKV{Data: b[0]}
	if len(b) > 1 {
		kv.Scales = b[1]
	}
	if len(b) > 2 {
		kv.Biases = b[2]
	}
	return kv
}

// checkPlanes refuses planes that would not line up position for position.
func (b kvBuffer) checkPlanes(other kvBuffer) {
	if len(b) != len(other) {
		panic(fmt.Sprintf("cache: kv buffer with %d planes used with %d", len(b), len(other)))
	}
}

// kvArrays flattens buffers into one array list. Each buffer's planes are in
// storage order: data, scales, then biases when the format has them.
func kvArrays(bufs ...kvBuffer) []*mlx.Array {
	var arrays []*mlx.Array
	for _, b := range bufs {
		arrays = append(arrays, b...)
	}
	return arrays
}

// splitKV divides a plane list, keys first, into its two buffers.
func splitKV(arrays []*mlx.Array, kq, vq nn.KVQuantization) (k, v kvBuffer) {
	k = kvBufferFrom(arrays, kq)
	return k, kvBufferFrom(arrays[len(k):], vq)
}

// quantizeKV stores one [B, H, L, D] block quantized. Groups lie inside a
// token's head axis, so quantizing a block matches quantizing its tokens apart.
func quantizeKV(x *mlx.Array, q nn.KVQuantization) kvBuffer {
	return kvBuffer(q.Quantize(x).Arrays())
}

// kvQuant is one attention cache's KV quantization: the setting requested before
// its first write and the storage resolved from that write.
type kvQuant struct {
	requested nn.KVQuantization
	kvQuantRecord
	resolved bool
}

// reset drops the resolution, keeping the requested setting, so a freed cache
// resolves again on its next write.
func (q *kvQuant) reset() {
	q.kvQuantRecord, q.resolved = kvQuantRecord{}, false
}

// block prepares one write for storage, quantized when both head dims split into
// whole groups. A dim that does not fit keeps both sides 16-bit. Zero-width
// values (MLA's placeholder, where V is a prefix of K) stay as written.
func (q *kvQuant) block(keys, values *mlx.Array) (kvBuffer, kvBuffer) {
	if !q.resolved {
		q.resolve(keys.Dim(3), values.Dim(3), keys.DType(), values.DType())
	}
	if !q.keys.Enabled() {
		return kvBuffer{keys}, kvBuffer{values}
	}
	return quantizeKV(keys, q.keys), quantizeKV(values, q.values)
}

func (q *kvQuant) resolve(kdim, vdim int, dtype, vdtype mlx.DType) {
	q.resolved, q.dtype = true, dtype
	// Index caches store exact integer positions as values; keep them as written.
	if vdtype != mlx.DTypeFloat16 && vdtype != mlx.DTypeBFloat16 && vdtype != mlx.DTypeFloat32 {
		return
	}
	k, v, ok := q.storage(kdim, vdim)
	if !ok {
		slog.Warn("kv cache: head dims do not quantize; keeping keys and values 16-bit",
			"mode", q.requested.Mode, "keys_dim", kdim, "values_dim", vdim)
		return
	}
	q.keys, q.values = k, v
}

// storage is the quantization requested resolves to for head dims kdim and
// vdim. A zero-width values side (MLA's placeholder, where V is a prefix of K)
// stays unquantized. ok is false when a head dim cannot split into whole
// groups; both sides are then 16-bit, which the returned zero values report.
func (q *kvQuant) storage(kdim, vdim int) (k, v nn.KVQuantization, ok bool) {
	if !q.requested.Enabled() {
		return nn.KVQuantization{}, nn.KVQuantization{}, true
	}
	k, ok = q.requested.ForDim(kdim)
	v, okV := q.requested.ForDim(vdim)
	if vdim == 0 {
		v, okV = nn.KVQuantization{}, true
	}
	if !ok || !okV {
		return nn.KVQuantization{}, nn.KVQuantization{}, false
	}
	return k, v, true
}

// history builds a cache's attention history over one stored buffer pair.
func (q *kvQuant) history(k, v kvBuffer, applier nn.MaskApplier) *nn.KVHistory {
	if !q.keys.Enabled() {
		return nn.NewKVHistory(k[0], v[0], applier)
	}
	return nn.NewQuantizedKVHistory(k.quantized(), v.quantized(), q.keys, q.values, q.dtype, applier)
}

// record captures the quantization a snapshot's planes are stored with.
func (q *kvQuant) record() kvQuantRecord { return q.kvQuantRecord }

// adopt takes the quantization of the planes a restore installs, which a cache
// that has not written yet cannot infer from them.
func (q *kvQuant) adopt(r kvQuantRecord) {
	if !q.resolved {
		q.kvQuantRecord, q.resolved = r, true
	}
}

// kvQuantRecord is how stored planes are quantized, per side, and the dtype
// attention computes in.
type kvQuantRecord struct {
	keys, values nn.KVQuantization
	dtype        mlx.DType
}

// accepts reports whether planes stored with r can be installed for head dims
// kdim and vdim. A cache that has written keeps its own storage; a fresh one
// takes r only when it is what this cache's setting resolves to for those
// dims, so a 16-bit fallback and a different affine width both miss.
func (q *kvQuant) accepts(r kvQuantRecord, kdim, vdim int) bool {
	if q.resolved {
		return q.record() == r
	}
	k, v, _ := q.storage(kdim, vdim)
	return r.keys == k && r.values == v
}

// storageFormat names the configured storage, empty for 16-bit.
func (q *kvQuant) storageFormat() string {
	if !q.requested.Enabled() {
		return ""
	}
	return sideFormat(q.requested)
}

// format names a record's storage for persisted state: each side's
// mode/group/bits, "-" for a 16-bit side, then the compute dtype. 16-bit
// storage is the empty default layout.
func (r kvQuantRecord) format() string {
	if !r.keys.Enabled() {
		return ""
	}
	return fmt.Sprintf("%s %s %s", sideFormat(r.keys), sideFormat(r.values), r.dtype)
}

func sideFormat(q nn.KVQuantization) string {
	if !q.Enabled() {
		return "-"
	}
	return fmt.Sprintf("%s/%d/%d", q.Mode, q.GroupSize, q.Bits)
}

// parseKVFormat reverses format for a quantized record.
func parseKVFormat(s string) (kvQuantRecord, bool) {
	f := strings.Fields(s)
	if len(f) != 3 {
		return kvQuantRecord{}, false
	}
	k, okK := parseSideFormat(f[0])
	v, okV := parseSideFormat(f[1])
	var dtype mlx.DType
	if !okK || !okV || !k.Enabled() || dtype.UnmarshalJSON([]byte(strconv.Quote(f[2]))) != nil || dtype.String() != f[2] {
		return kvQuantRecord{}, false
	}
	return kvQuantRecord{keys: k, values: v, dtype: dtype}, true
}

func parseSideFormat(s string) (nn.KVQuantization, bool) {
	if s == "-" {
		return nn.KVQuantization{}, true
	}
	parts := strings.Split(s, "/")
	if len(parts) != 3 || parts[0] == "" {
		return nn.KVQuantization{}, false
	}
	group, errG := strconv.Atoi(parts[1])
	bits, errB := strconv.Atoi(parts[2])
	if errG != nil || errB != nil || group <= 0 || bits <= 0 {
		return nn.KVQuantization{}, false
	}
	return nn.KVQuantization{Mode: parts[0], GroupSize: group, Bits: bits}, true
}

// restorePlanes splits persisted arrays into a cache's two sides, reporting
// false unless they form a plane set this cache can install.
func (q *kvQuant) restorePlanes(data SnapshotData) (k, v kvBuffer, r kvQuantRecord, ok bool) {
	if len(data.Arrays) == 0 || !snapshotArrays(data, len(data.Arrays)) {
		return nil, nil, r, false
	}
	if data.Format == "" {
		r = kvQuantRecord{dtype: data.Arrays[0].DType()}
	} else if r, ok = parseKVFormat(data.Format); !ok {
		return nil, nil, r, false
	}
	if len(data.Arrays) != planeCount(r.keys)+planeCount(r.values) {
		return nil, nil, r, false
	}
	k, v = splitKV(data.Arrays, r.keys, r.values)
	for _, a := range data.Arrays {
		if a.NumDims() != 4 || a.Dim(0) != 1 || a.Dim(1) != k.Dim(1) || a.Dim(2) != k.Dim(2) {
			return nil, nil, r, false
		}
	}
	if !q.accepts(r, k.headDim(r.keys), v.headDim(r.values)) {
		return nil, nil, r, false
	}
	return k, v, r, true
}
