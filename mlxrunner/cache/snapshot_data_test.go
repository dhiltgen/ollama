package cache

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// persistedData crosses the actual file/JSON boundary, so the tests exercise
// independently owned restored arrays rather than reusing live tensor handles.
func persistedData(t *mlxtest.T, dir string, data SnapshotData) SnapshotData {
	t.Helper()
	f, err := mlx.NewTensorFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var record struct {
		State   SnapshotData
		Tensors []mlx.TensorExtent
	}
	record.State = data
	for _, a := range data.Arrays {
		writer, err := f.BeginTensor(a)
		if err != nil {
			t.Fatal(err)
		}
		for !writer.Done() {
			chunk, err := writer.Stage(context.Background(), a)
			if err != nil {
				t.Fatal(err)
			}
			if err := writer.Write(context.Background(), chunk); err != nil {
				t.Fatal(err)
			}
		}
		record.Tensors = append(record.Tensors, writer.Extent())
	}
	b, err := json.Marshal(record)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Seal(b); err != nil {
		t.Fatal(err)
	}
	if err := f.Publish(); err != nil {
		t.Fatal(err)
	}
	reader, metadata, err := mlx.OpenTensorFile(f.Path())
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	record.State = SnapshotData{}
	if err := json.Unmarshal(metadata, &record); err != nil {
		t.Fatal(err)
	}
	for _, e := range record.Tensors {
		a, err := reader.Read(context.Background(), e)
		if err != nil {
			t.Fatal(err)
		}
		record.State.Arrays = append(record.State.Arrays, a)
	}
	return record.State
}

func TestPersistedKVPrefixContinuity(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			source, restored := NewKVCache(), NewKVCache()
			defer source.Free()
			defer restored.Free()
			source.PrepareSnapshots([]int{2, 4})
			k := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 1, 4, 1)
			source.Update(newKVBatch(0, 4), k, k.Multiply(mlx.FromValue(float32(2))))
			snaps := source.TakeSnapshots()
			head := persistedData(t, dir, source.SnapshotData(snaps[0]))
			tail := persistedData(t, dir, source.SnapshotData(snaps[1]))
			for _, s := range snaps {
				if s.Size() != 0 {
					t.Fatal("writing a lazy snapshot materialized it")
				}
				s.Close()
			}
			source.Free()
			if restored.RestoreData(tail, 4) {
				t.Fatal("restored suffix without its prefix")
			}
			if !restored.RestoreData(head, 2) || !restored.RestoreData(tail, 4) {
				t.Fatal("could not restore continuous history")
			}
			for i, want := range [][]float32{{1, 2, 3, 4}, {2, 4, 6, 8}} {
				if got := restored.State()[i].Floats(); !slices.Equal(got, want) {
					t.Fatalf("state %d = %v, want %v", i, got, want)
				}
			}
		})
	})
}

func TestPersistedKVMixedDTypes(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		source, restored := NewKVCache(), NewKVCache()
		defer source.Free()
		defer restored.Free()
		// Qwen4 stores floating-point index keys with exact integer positions.
		keys := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 1, 2, 2).AsType(mlx.DTypeBFloat16)
		positions := []int32{16777217, 2, 3, 16777219, 5, 6}
		source.Update(nil, keys, mlx.FromValues(positions, 1, 1, 2, 3))
		snapshot := source.Snapshot(0)
		data := persistedData(t, dir, source.SnapshotData(snapshot))
		snapshot.Close()
		source.Free()
		if !restored.RestoreData(data, 2) {
			t.Fatal("mixed-dtype history could not be restored")
		}
		state := restored.State()
		if state[0].DType() != mlx.DTypeBFloat16 || state[1].DType() != mlx.DTypeInt32 {
			t.Fatal("restoration changed the stored dtypes")
		}
		if !slices.Equal(state[0].AsType(mlx.DTypeFloat32).Floats(), []float32{1, 2, 3, 4}) || !slices.Equal(state[1].Ints(), positions) {
			t.Fatal("keys or exact integer positions changed during persistence")
		}
	})
}

func TestPersistedRotatingWindow(t *testing.T) {
	for _, lengths := range [][]int{{3}, {9}, {4, 1, 1, 1}, {9, 1, 1}, {3, 7}} {
		t.Run(fmt.Sprint(lengths), func(t *testing.T) {
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					source, restored := NewRotatingKVCache(4), NewRotatingKVCache(4)
					defer source.Free()
					defer restored.Free()
					for _, n := range lengths {
						values := make([]float32, n)
						for i := range values {
							values[i] = float32(source.Offset() + i)
						}
						a := mlx.FromValues(values, 1, 1, n, 1)
						source.Update(newKVBatch(source.Offset(), n), a, a)
					}
					snap := source.Snapshot(0)
					data := persistedData(t, dir, source.SnapshotData(snap))
					snap.Close()
					if !restored.RestoreData(data, source.Offset()) {
						t.Fatal("window restore failed")
					}
					// Advancing both exercises the persisted write cursor and ring
					// order, including an oversized prefill followed by decode.
					for range 5 {
						a := mlx.FromValues([]float32{float32(source.Offset())}, 1, 1, 1, 1)
						for _, c := range []*RotatingKVCache{source, restored} {
							c.Update(newKVBatch(c.Offset(), 1), a, a)
						}
						if !slices.Equal(source.State()[0].Floats(), restored.State()[0].Floats()) {
							t.Fatal("restored window diverged during decode")
						}
					}
					if data.End > 4 && restored.RestoreData(data, data.End-1) {
						t.Fatal("rewound a wrapped checkpoint")
					}
				})
			})
		})
	}
}

func TestPersistedQuantizedKV(t *testing.T) {
	kinds := []struct {
		name     string
		newCache func() Cache
	}{
		{"full", func() Cache { return NewKVCache() }},
		{"rotating", func() Cache { return NewRotatingKVCache(8) }},
	}
	for _, f := range kvFormats {
		for _, kind := range kinds {
			t.Run(f.name+"/"+kind.name, func(t *testing.T) {
				dir := t.TempDir()
				mlxtest.Run(t, func(t *mlxtest.T) {
					skipUnlessSupported(t, f.q)
					mlx.Scoped(func() {
						p := newKVPair(t, f.q, kind.newCache)
						defer p.free()
						p.write(12)
						snap := p.got.Snapshot(0)
						data := persistedData(t, dir, p.got.(SnapshotCodec).SnapshotData(snap))
						snap.Close()
						if _, ok := parseKVFormat(data.Format); !ok || len(data.Arrays) != 2*planeCount(f.q) {
							t.Fatalf("format %q with %d arrays does not describe the planes", data.Format, len(data.Arrays))
						}

						install := func(q nn.KVQuantization, d SnapshotData) (Cache, bool) {
							c := kind.newCache()
							pinQuantization([]Cache{c}, q)
							return c, c.(SnapshotCodec).RestoreData(d, p.got.Offset())
						}
						// The oracle is the 16-bit reference through the same
						// persistence, which also trims a window to its tail.
						refSnap := p.ref.Snapshot(0)
						dense := persistedData(t, dir, p.ref.(SnapshotCodec).SnapshotData(refSnap))
						refSnap.Close()
						ref, ok := install(nn.KVQuantization{}, dense)
						defer ref.Free()
						if !ok || dense.Format != "" {
							t.Fatalf("16-bit restore failed or carried format %q", dense.Format)
						}
						restored, ok := install(f.q, data)
						defer restored.Free()
						if !ok {
							t.Fatal("restore into a cache with the same storage failed")
						}
						compareCacheState(t, "restored", p.kq, p.vq, restored, ref)

						unquantized, ok := install(nn.KVQuantization{}, data)
						defer unquantized.Free()
						if ok {
							t.Fatal("a 16-bit cache took quantized planes")
						}
						quantized, ok := install(f.q, dense)
						defer quantized.Free()
						if ok {
							t.Fatal("a quantized cache took 16-bit planes")
						}
						short := data
						short.Arrays = data.Arrays[:len(data.Arrays)-1]
						truncated, ok := install(f.q, short)
						defer truncated.Free()
						if ok {
							t.Fatal("restored a plane set missing an array")
						}
						if f.q.Mode == "affine" {
							// Same mode, other width: the stored record carries
							// bits, so a cache pinned to the other width misses.
							other := nn.KVQuantization{Mode: "affine", GroupSize: 64, Bits: 4}
							if f.q.Bits == 4 {
								other.Bits = 8
							}
							width, ok := install(other, data)
							defer width.Free()
							if ok {
								t.Fatalf("an affine %d-bit cache took affine %d-bit planes", other.Bits, f.q.Bits)
							}
						}
					})
				})
			})
		}
	}
}

// TestPersistedKVUnquantizedFallback covers a configured type that cannot split
// a model's head dim: the cache stores 16-bit, so persistence must carry that
// layout and a cache with the same configuration must take it back.
func TestPersistedKVUnquantizedFallback(t *testing.T) {
	const dim, L = 48, 3
	q := kvFormats[0].q
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			source := NewKVCache()
			defer source.Free()
			pinQuantization([]Cache{source}, q)
			values := make([]float32, kvTestHeads*L*dim)
			for i := range values {
				values[i] = float32(1 + i%5)
			}
			keys := mlx.FromValues(values, 1, kvTestHeads, L, dim).AsType(kvTestDType)
			source.Update(newKVBatch(0, L), keys, keys)
			if source.quant.keys.Enabled() {
				t.Fatalf("head dim %d quantized; want the 16-bit fallback", dim)
			}
			snap := source.Snapshot(0)
			data := persistedData(t, dir, source.SnapshotData(snap))
			snap.Close()
			if data.Format != "" {
				t.Fatalf("fallback exported format %q, want the 16-bit layout", data.Format)
			}

			restored := NewKVCache()
			defer restored.Free()
			pinQuantization([]Cache{restored}, q)
			if !restored.RestoreData(data, L) {
				t.Fatal("a cache with the same configuration rejected its 16-bit planes")
			}
			sameValues(t, "restored keys", restored.State()[0], keys)
		})
	})
}

func TestPersistedRecurrentAndHiddenState(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			r := NewRecurrentCache(2, 3, 1, 2, 2)
			defer r.Free()
			b := newKVBatch(0, 4)
			r.Put(b, []*mlx.Array{mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat16, 1, 2, 3), 7)}, []*mlx.Array{mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 2), 8)})
			snap := r.Snapshot(0)
			data := persistedData(t, dir, r.SnapshotData(snap))
			snap.Close()
			r.Free()
			if r.RestoreData(data, 3) || !r.RestoreData(data, 4) {
				t.Fatal("recurrent restore lost its exact-endpoint restriction")
			}
			if r.State()[0].AsType(mlx.DTypeFloat32).Floats()[0] != 7 || r.State()[1].Floats()[0] != 8 {
				t.Fatal("recurrent state did not round trip")
			}
			wrong := NewRecurrentCache(2, 3, 2, 2, 2)
			defer wrong.Free()
			if wrong.RestoreData(data, 4) || wrong.Offset() != 0 {
				t.Fatal("accepted incompatible recurrent dimensions")
			}

			h := NewHiddenCache()
			defer h.Free()
			h.Append(mlx.FromValues([]float32{1, 2, 3, 4, 5, 6}, 1, 3, 2))
			head, tail := h.Split(h.Snapshot(0), 1)
			headData := persistedData(t, dir, h.SnapshotData(head))
			tailData := persistedData(t, dir, h.SnapshotData(tail))
			head.Close()
			tail.Close()
			h.Free()
			if h.RestoreData(tailData, 3) || !h.RestoreData(headData, 1) || !h.RestoreData(tailData, 3) {
				t.Fatal("hidden state did not preserve prefix continuity")
			}
			if !slices.Equal(h.State()[0].Floats(), []float32{1, 2, 3, 4, 5, 6}) {
				t.Fatal("hidden state did not round trip")
			}
		})
	})
}
