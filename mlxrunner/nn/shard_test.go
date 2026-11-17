package nn

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// rowIDs is a [rows, 2] weight whose row i holds i, so a cut shows which rows
// it kept.
func rowIDs(rows int) *mlx.Array {
	values := make([]float32, 0, 2*rows)
	for i := range rows {
		values = append(values, float32(i), float32(i))
	}
	return mlx.FromValues(values, rows, 2)
}

func keptRows(a *mlx.Array) []float32 {
	values := a.Floats()
	var rows []float32
	for i := 0; i < len(values); i += 2 {
		rows = append(rows, values[i])
	}
	return rows
}

func TestShardKeepsEachRanksShareOfEverySegment(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// [q | k | v]: 4 query heads, 2 KV heads, 2 rows each, over 2 ranks.
		q, kv := Heads(4, 2), Heads(2, 2)
		for rank, want := range [][]float32{{0, 1, 2, 3, 8, 9, 12, 13}, {4, 5, 6, 7, 10, 11, 14, 15}} {
			s := &Shard{Rank: rank, Size: 2}
			got := s.Column(&Linear{Weight: rowIDs(16)}, q, kv, kv).(*Linear)
			if err := s.Err(); err != nil {
				t.Fatal(err)
			}
			if rows := keptRows(got.Weight); !slices.Equal(rows, want) {
				t.Errorf("rank %d kept rows %v, want %v", rank, rows, want)
			}
		}

		// Fewer KV heads than ranks: ranks 0-1 share head 0, ranks 2-3 head 1.
		for rank, want := range [][]float32{{0, 1}, {0, 1}, {2, 3}, {2, 3}} {
			s := &Shard{Rank: rank, Size: 4}
			if rows := keptRows(s.Take(rowIDs(4), 0, 1, kv)); !slices.Equal(rows, want) || s.Local(2) != 1 {
				t.Errorf("rank %d of 4 kept KV rows %v (local %d), want %v", rank, rows, s.Local(2), want)
			}
		}
	})
}

// Aligned channels go to ranks in whole blocks, so 5 blocks of 2 over 4
// ranks give one rank two blocks, and a row-parallel cut takes the same
// columns its column-parallel partner kept as rows.
func TestShardKeepsAlignedBlocksWhole(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		inter := Channels(10).Aligned(2)
		var all []float32
		for rank, want := range [][]float32{{0, 1}, {2, 3}, {4, 5}, {6, 7, 8, 9}} {
			s := &Shard{Rank: rank, Size: 4}
			rows := keptRows(s.Column(&Linear{Weight: rowIDs(10)}, inter).(*Linear).Weight)
			cols := s.Row(&Linear{Weight: rowIDs(10).Reshape(2, 10)}, inter).(*Linear).Weight
			if err := s.Err(); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(rows, want) || cols.Dim(1) != len(want) {
				t.Errorf("rank %d kept rows %v and %d columns, want %v", rank, rows, cols.Dim(1), want)
			}
			all = append(all, rows...)
		}
		if len(all) != 10 {
			t.Errorf("ranks kept %d of 10 channels", len(all))
		}
	})
}

// Quantized shares keep whole 64-channel kernel blocks where the channels
// allow, even unevenly: 704 channels halved are 352, which CUDA's tiled
// quantized kernels do not take. Widths the blocks cannot share fall back to
// the quantization groups.
func TestShardSharesWholeKernelBlocks(t *testing.T) {
	for _, tt := range []struct {
		seg  Segment
		size int
		want []int
	}{
		{Channels(704).Aligned(16), 2, []int{0, 320, 704}},
		{Channels(704).Aligned(16), 4, []int{0, 128, 320, 512, 704}},
		{Channels(1024).Aligned(16), 2, []int{0, 512, 1024}},
		{Channels(96).Aligned(16), 2, []int{0, 48, 96}},
		{Channels(64).Aligned(16), 2, []int{0, 32, 64}},
	} {
		for rank := range tt.size {
			u0, u1, err := (&Shard{Rank: rank, Size: tt.size}).share(tt.seg)
			if err != nil || u0 != tt.want[rank] || u1 != tt.want[rank+1] {
				t.Errorf("%d channels over %d ranks, rank %d: [%d, %d) %v, want [%d, %d)", tt.seg.Units, tt.size, rank, u0, u1, err, tt.want[rank], tt.want[rank+1])
			}
		}
	}
}

// ids is a [1, n, 1] or [1, 1, n] stack whose entries count up, so a cut
// shows which it kept.
func ids(n int, axis int) *mlx.Array {
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(i)
	}
	if axis == 1 {
		return mlx.FromValues(values, 1, n, 1)
	}
	return mlx.FromValues(values, 1, 1, n)
}

// Gemma 4 26B's 704 expert channels cut into whole quantization groups of
// down, whatever the group. Each rank's gate and up rows are the channels its
// down columns read.
func TestShardCutsExpertsInWholeGroups(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const inter = 704
		for _, tt := range []struct{ size, bits, group int }{{2, 4, 64}, {4, 8, 32}} {
			perWord := 32 / tt.bits
			next := 0
			for rank := range tt.size {
				gateUp := ids(2*inter, 1)
				down, scales := ids(inter/perWord, 2), ids(inter/tt.group, 2)
				s := &Shard{Rank: rank, Size: tt.size}
				s.Experts(ExpertStack{Weight: &gateUp, Scales: new(*mlx.Array)}, ExpertStack{}, ExpertStack{},
					ExpertStack{Weight: &down, Scales: &scales, Bits: tt.bits, GroupSize: tt.group})
				if err := s.Err(); err != nil {
					t.Fatalf("%d ranks, rank %d: %v", tt.size, rank, err)
				}
				rows, words, groups := gateUp.Floats(), down.Floats(), scales.Floats()
				gate := rows[:len(rows)/2]
				if int(gate[0]) != next || int(words[0])*perWord != next || int(groups[0])*tt.group != next ||
					len(gate) != len(words)*perWord || len(gate) != len(groups)*tt.group || len(gate)%tt.group != 0 {
					t.Fatalf("%d ranks, rank %d: gate rows from %v (%d), down words from %v (%d), groups from %v (%d); want from %d",
						tt.size, rank, gate[0], len(gate), words[0], len(words), groups[0], len(groups), next)
				}
				if up := rows[len(rows)/2:]; int(up[0]) != inter+next {
					t.Fatalf("%d ranks, rank %d: up rows from %v, want %d", tt.size, rank, up[0], inter+next)
				}
				next += len(gate)
			}
			if next != inter {
				t.Errorf("%d ranks kept %d of %d channels", tt.size, next, inter)
			}
		}
	})
}

func TestShardRefusesUnevenAndMisalignedCuts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		s := &Shard{Rank: 0, Size: 3}
		s.Column(&Linear{Weight: rowIDs(8)}, Heads(4, 2))
		if s.Err() == nil {
			t.Error("4 heads were cut into 3 shares")
		}

		// A row-parallel cut must not share replicated units.
		s = &Shard{Rank: 0, Size: 4}
		s.Row(&Linear{Weight: rowIDs(2).Reshape(2, 2)}, Heads(2, 1))
		if s.Err() == nil {
			t.Error("2 input heads were cut into 4 shares")
		}

		// One aligned block of input columns cannot be shared by 4 ranks.
		s = &Shard{Rank: 0, Size: 4}
		proj := &Linear{Weight: rowIDs(2).Reshape(2, 2)}
		if got := s.Row(proj, Channels(2).Aligned(2)); s.Err() == nil || got != proj {
			t.Error("one aligned input block was cut into 4 shares")
		}

		// 8 rows in elements of 4 rows each cannot be cut into 4 shares.
		s = &Shard{Rank: 1, Size: 4}
		s.Take(rowIDs(2), 0, 4, Channels(8))
		if s.Err() == nil {
			t.Error("a 4-row element was split")
		}

		// After an error every cut passes its input through.
		w := rowIDs(4)
		if got := s.Take(w, 0, 1, Channels(4)); got != w {
			t.Error("a cut ran after an error")
		}
	})
}
