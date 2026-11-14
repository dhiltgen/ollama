package mlxrunner

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"os"
	"slices"
	"strconv"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model/placement"
	"github.com/ollama/ollama/types/model"
)

// rank is one runner's place in a split across this machine's GPUs.
type rank struct {
	index, size int
	// port is rank 0's NCCL bootstrap port on loopback.
	port int
	// control is the address the leader sends its rounds from.
	control string
	kind    splitKind
}

// env is the rank's group bootstrap. Every rank is on this machine, so NCCL
// bootstraps over loopback.
func (r *rank) env() map[string]string {
	env := map[string]string{
		"MLX_RANK":           strconv.Itoa(r.index),
		"MLX_WORLD_SIZE":     strconv.Itoa(r.size),
		"NCCL_HOST_IP":       "127.0.0.1",
		"NCCL_PORT":          strconv.Itoa(r.port),
		"NCCL_SOCKET_IFNAME": "lo",
	}
	// MLX captures NCCL collectives into CUDA graphs, which costs ~1 ms at each
	// of a tensor split's two sums per layer (~30 us uncaptured).
	if _, set := os.LookupEnv("MLX_USE_CUDA_GRAPHS"); r.kind == splitTensor && !set {
		env["MLX_USE_CUDA_GRAPHS"] = "0"
	}
	return env
}

// splitKind is how a split cuts a model across ranks: a layer split runs a
// run of the decoder's layers on each rank, a tensor split every layer on
// each rank's share of its heads and channels, summing after each block.
type splitKind string

const (
	splitLayer  splitKind = "layer"
	splitTensor splitKind = "tensor"
)

// planSplit returns the GPUs, in rank order, to split the model across: the
// fewest whose room holds their share, or all of them with
// OLLAMA_SCHED_SPREAD, and the kind of split. The error is why the model
// cannot be split; there is none where there are not two GPUs to split across.
func (c *Client) planSplit(gpus []ml.DeviceInfo, room func(ml.DeviceInfo) uint64) ([]ml.DeviceInfo, splitKind, error) {
	var candidates []ml.DeviceInfo
	for _, gpu := range gpus {
		if gpu.Library == "CUDA" && !gpu.Integrated {
			candidates = append(candidates, gpu)
		}
	}
	if len(candidates) < 2 {
		return nil, "", nil
	}
	if !mlx.DistributedAvailable("nccl") {
		return nil, "", errors.New("MLX was built without NCCL")
	}
	source, err := manifest.ParseNamedManifest(model.ParseName(c.modelName))
	if err != nil {
		return nil, "", err
	}
	return fitSplit(source, candidates, room, envconfig.SchedSpread())
}

// fitSplit returns the fewest of gpus, roomiest first, whose room holds each
// rank's share of source, or all of them when spread, and the kind of that
// split. At each GPU count it prefers a tensor split, which runs faster, and
// falls back to a layer split where the model cannot be cut that many ways or
// the tensor shares do not fit. The error is why no split fits.
func fitSplit(source *manifest.Manifest, gpus []ml.DeviceInfo, room func(ml.DeviceInfo) uint64, spread bool) ([]ml.DeviceInfo, splitKind, error) {
	candidates := slices.Clone(gpus)
	slices.SortStableFunc(candidates, func(a, b ml.DeviceInfo) int { return cmp.Compare(room(b), room(a)) })
	first := 2
	if spread {
		first = len(candidates)
	}
	// why is the last reason a split was passed over.
	var why error
	for size := first; size <= len(candidates); size++ {
		for _, kind := range []splitKind{splitTensor, splitLayer} {
			plan, err := placement.New(source, size, kind == splitTensor)
			if err != nil {
				return nil, "", err
			}
			if kind == splitTensor && !plan.Tensor {
				why = plan.TensorDeclined
				continue
			}
			// short is the first rank whose share its GPU cannot hold.
			short := -1
			for r := range size {
				if plan.RankBytes(source, r) > room(candidates[r]) {
					short = r
					break
				}
			}
			if short < 0 {
				if kind == splitLayer && why != nil {
					slog.Info("splitting by layer", "reason", why)
				}
				return candidates[:size], kind, nil
			}
			why = fmt.Errorf("a %s split across %d GPUs needs %s on a GPU with room for %s", kind, size,
				format.HumanBytes2(plan.RankBytes(source, short)), format.HumanBytes2(room(candidates[short])))
		}
	}
	return nil, "", why
}

// loadSplit starts a runner on each of gpus: a follower client for every rank
// but the last, and this client's as the last, which leads the split and
// serves the model like a single runner.
func (c *Client) loadSplit(gpus []ml.DeviceInfo, kind splitKind) error {
	ports, err := loopbackPorts(2)
	if err != nil {
		return fmt.Errorf("select split ports: %w", err)
	}
	nccl, control := ports[0], ports[1]
	last := len(gpus) - 1
	newRank := func(index int) *rank {
		return &rank{index: index, size: len(gpus), port: nccl, control: net.JoinHostPort("127.0.0.1", strconv.Itoa(control)), kind: kind}
	}
	c.rank = newRank(last)
	for i := range last {
		c.followers = append(c.followers, &Client{
			modelName:         c.modelName,
			softContextLength: c.softContextLength,
			done:              make(chan struct{}),
			stopping:          make(chan struct{}),
			client:            c.client,
			rank:              newRank(i),
		})
	}
	slog.Info("splitting model across GPUs", "model", c.modelName, "gpus", len(gpus), "split", kind, "size", format.HumanBytes2(c.memory.Load()))
	for i, follower := range c.followers {
		if err := follower.start(gpus[i : i+1]); err != nil {
			c.Close()
			return err
		}
	}
	if err := c.start(gpus[last:]); err != nil {
		c.Close()
		return err
	}
	c.watch()
	return nil
}

// loopbackPorts returns n distinct free TCP ports on loopback, held together
// until all are chosen so none repeats. A port taken before its runner binds it
// makes that rank exit with an error; the launcher should retry the split with
// fresh ports (not yet implemented).
func loopbackPorts(n int) ([]int, error) {
	ports := make([]int, n)
	for i := range ports {
		listener, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			return nil, err
		}
		defer listener.Close()
		ports[i] = listener.Addr().(*net.TCPAddr).Port
	}
	return ports, nil
}

// watch stops the split when one of its ranks, the leader included, exits
// unasked, which would leave the others waiting on it forever.
func (c *Client) watch() {
	for _, r := range slices.Concat(c.followers, []*Client{c}) {
		go func() {
			<-r.done
			c.mu.Lock()
			closed := c.closed
			c.mu.Unlock()
			if !closed {
				slog.Warn("split rank exited; stopping the split", "model", c.modelName, "rank", r.rank.index, "error", r.status.LastError())
				c.Close()
			}
		}()
	}
}

// waitSplit waits for every rank. Ranks form their group as they start, so
// one that fails leaves the others waiting; its error ends the wait.
func (c *Client) waitSplit(ctx context.Context) error {
	g, ctx := errgroup.WithContext(ctx)
	for _, r := range slices.Concat(c.followers, []*Client{c}) {
		g.Go(func() error {
			if err := r.waitUntilRunning(ctx); err != nil {
				return fmt.Errorf("rank %d: %w", r.rank.index, err)
			}
			return nil
		})
	}
	return g.Wait()
}
