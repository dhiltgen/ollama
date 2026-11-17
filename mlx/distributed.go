package mlx

// #include "generated.h"
// #include <stdlib.h>
import "C"

import (
	"fmt"
	"unsafe"
)

// DistributedGroup is an MLX process group. Like the rest of mlx, it must be
// used and closed on the thread that initialized it.
type DistributedGroup struct {
	ctx C.mlx_distributed_group
}

// DistributedAvailable reports whether this MLX build includes backend.
func DistributedAvailable(backend string) bool {
	name := C.CString(backend)
	defer C.free(unsafe.Pointer(name))
	return bool(C.mlx_distributed_is_available(name))
}

// InitDistributed joins this process to the group described by backend's
// environment (MLX_RANK, MLX_WORLD_SIZE and the backend's bootstrap address),
// blocking until every rank joins.
func InitDistributed(backend string) (*DistributedGroup, error) {
	if !DistributedAvailable(backend) {
		return nil, fmt.Errorf("mlx: distributed backend %q is unavailable", backend)
	}
	name := C.CString(backend)
	defer C.free(unsafe.Pointer(name))

	group := &DistributedGroup{ctx: mlxCheck(C.mlx_distributed_group_new())}
	if err := mlxError(C.mlx_distributed_init(&group.ctx, true, name)); err != nil {
		group.Close()
		return nil, err
	}
	return group, nil
}

func (g *DistributedGroup) Close() {
	if g == nil || g.ctx.ctx == nil {
		return
	}
	mlxCheck(C.mlx_distributed_group_free(g.ctx))
	g.ctx.ctx = nil
}

func (g *DistributedGroup) Rank() int {
	var rank C.int
	mlxCheck(C.mlx_distributed_group_get_rank(&rank, g.ctx))
	return int(rank)
}

func (g *DistributedGroup) Size() int {
	var size C.int
	mlxCheck(C.mlx_distributed_group_get_size(&size, g.ctx))
	return int(size)
}

// Collectives must run in the same order on every rank. CUDA graphs order
// kernels only through the buffers they read, so ordering comes from data:
// ZerosAfter and After read their dependency and add exact zeros. A collective
// runs only when its result is evaluated, so every rank must read every
// collective's result, or the ranks it skips wait for it forever.

// ZerosAfter returns zeros shaped like x, computed from x, for a rank to
// contribute to a collective for a stage it does not run.
func ZerosAfter(x *Array) *Array {
	return Where(FromValue(false), x, Zeros(x.DType()))
}

// After returns x plus a zero read from dep, so whatever consumes it, a
// collective included, runs after dep.
func After(x, dep *Array) *Array {
	zero := Where(FromValue(false), Flatten(dep).Slice(Slice(0, 1)), Zeros(x.DType())).AsType(x.DType())
	return Add(x, zero)
}

// AllSum adds every rank's x elementwise; every rank passes the same shape
// and dtype.
func (g *DistributedGroup) AllSum(x *Array) *Array {
	out := New("ALL_SUM")
	mlxCheck(C.mlx_distributed_all_sum(&out.ctx, x.ctx, g.ctx, DefaultStream().ctx))
	return out
}

// AllGather joins every rank's x along the first axis in rank order.
func (g *DistributedGroup) AllGather(x *Array) *Array {
	out := New("ALL_GATHER")
	mlxCheck(C.mlx_distributed_all_gather(&out.ctx, x.ctx, g.ctx, DefaultStream().ctx))
	return out
}

// BroadcastInts returns root's values on every rank. Every rank must pass a
// slice of the same length; non-root values are ignored. It evaluates, so it
// orders against the other collectives like any blocking one.
func (g *DistributedGroup) BroadcastInts(values []int32, root int) []int32 {
	if g.Rank() != root {
		values = make([]int32, len(values))
	}
	return g.AllSumInts(values)
}

// AllSumInts returns the element-wise sum of values over every rank. Every rank
// must pass a slice of the same length. It evaluates, like BroadcastInts.
func (g *DistributedGroup) AllSumInts(values []int32) []int32 {
	var out []int32
	Scoped(func() {
		sum := g.AllSum(FromValues(values, len(values)))
		Eval(sum)
		out = sum.Ints()
	})
	return out
}
