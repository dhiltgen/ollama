package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/mlxrunner/model/placement"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster"
)

// peerRank is a rank this daemon serves for another primary. Its runner is
// scheduled like a local model (model is its scheduler identity).
type peerRank struct {
	model  *Model
	server *peerRankServer
	// withdraw ends the rank's load while it is queued or waiting for its group.
	withdraw context.CancelFunc
}

// peerRankServer is a served rank's runner as the scheduler holds it. Closing
// it, whether the primary stopped the run or a local load evicted it, releases
// the rank's reservation, so the primary's next renewal fails and it reloads.
type peerRankServer struct {
	*mlxrunner.Client
	run       cluster.RunStatus
	closeOnce sync.Once
	onClose   func()
}

func (server *peerRankServer) runStatus() *cluster.RunStatus {
	run := server.run
	return &run
}

func (server *peerRankServer) Close() error {
	err := server.Client.Close()
	server.closeOnce.Do(server.onClose)
	return err
}

type clusterRankHost struct {
	scheduler *Scheduler
	mu        sync.Mutex
	ranks     map[string]*peerRank
	starting  map[string]context.CancelFunc
}

func rankKey(owner, runID string) string { return owner + "/" + runID }

// rankTensors reports which tensors of a split model rank loads and their
// bytes, from the same placement the rank's runner computes.
func rankTensors(data []byte, rank, size int) (func(string) bool, uint64, error) {
	var source manifest.Manifest
	if err := json.Unmarshal(data, &source); err != nil {
		return nil, 0, err
	}
	plan, err := placement.New(&source, size, false)
	if err != nil {
		return nil, 0, err
	}
	return func(name string) bool { return plan.WantsTensor(rank, name) }, plan.RankBytes(&source, rank), nil
}

func (host *clusterRankHost) AllowedTensors(spec cluster.RankSpec, source *manifest.Manifest) (func(string) bool, error) {
	if spec.Backend != cluster.BackendMLX || spec.SplitVersion != cluster.SplitVersion || spec.WorldSize < 2 || spec.WorldSize > cluster.MaxGroupSize {
		return nil, errors.New("unsupported source rank placement")
	}
	digest, data, err := cluster.ManifestDigest(source)
	if err != nil {
		return nil, err
	}
	if digest != spec.ModelDigest {
		return nil, errors.New("source manifest changed during rank preparation")
	}
	wantsTensor, _, err := rankTensors(data, cluster.StageOf(spec.Rank, spec.WorldSize), spec.WorldSize)
	return wantsTensor, err
}

func (host *clusterRankHost) StartRank(ctx context.Context, node *cluster.Node, owner string, start cluster.RankStart) (err error) {
	spec := start.Spec
	runCtx, cancel := context.WithCancel(ctx)
	key := rankKey(owner, spec.RunID)
	host.mu.Lock()
	if host.starting == nil {
		host.starting = make(map[string]context.CancelFunc)
	}
	host.starting[key] = cancel
	host.mu.Unlock()
	defer func() {
		host.mu.Lock()
		delete(host.starting, key)
		host.mu.Unlock()
		cancel()
	}()
	route, err := node.RankLink(owner)
	if err != nil {
		return fmt.Errorf("private route to the primary: %w", err)
	}
	if route.Remote != start.HostIP {
		return errors.New("private peer route changed before rank launch")
	}
	// The source grants this peer only its own rank's tensor blobs.
	if err = node.PreparePeer(owner, spec); err != nil {
		return err
	}
	defer node.AbortPeer(owner, spec.RunID)
	data, err := node.FetchModelManifest(runCtx, owner, spec.ModelDigest)
	if err != nil {
		return err
	}
	var source manifest.Manifest
	if err = json.Unmarshal(data, &source); err != nil {
		return fmt.Errorf("parse source manifest: %w", err)
	}
	metadata := cluster.RequiredBlobs(source, func(string) bool { return false })
	if _, err = node.FetchRankBlobs(runCtx, owner, spec, metadata); err != nil {
		return err
	}
	stage := cluster.StageOf(spec.Rank, spec.WorldSize)
	wantsTensor, tensorSize, err := rankTensors(data, stage, spec.WorldSize)
	if err != nil {
		return err
	}
	blobs := cluster.RequiredBlobs(source, wantsTensor)
	started := time.Now()
	transfer, err := node.FetchRankBlobs(runCtx, owner, spec, blobs)
	if transfer.Copied > 0 {
		slog.Info("fetched peer rank blobs", "copied", transfer.Copied, "bytes", transfer.Bytes, "duration", time.Since(started))
	}
	if err != nil {
		return err
	}
	client, err := mlxrunner.NewRankClient(spec.ModelDigest, spec.ContextLength, mlxrunner.RankLaunch{
		Manifest: data, Digest: spec.ModelDigest, TensorSize: tensorSize,
		Rank: spec.Rank, WorldSize: spec.WorldSize, Stage: stage, Backend: start.Transport,
		HostIP: start.HostIP, Port: start.Port, Interface: route.Interface, Devices: start.Devices,
		RankIPs: start.RingIPs, Control: net.JoinHostPort(start.HostIP, strconv.Itoa(start.ControlPort)),
		Parallel: start.Parallel,
	})
	if err != nil {
		return err
	}
	life, withdraw := context.WithCancel(context.Background())
	rank := &peerRank{model: peerRankModel(spec.RunID, start.Model), withdraw: withdraw}
	rank.model.Config = rankDetails(source)
	rank.server = &peerRankServer{
		Client: client,
		run: cluster.RunStatus{
			RunID: spec.RunID, Model: start.Model, ModelDigest: start.ModelID, Role: cluster.RoleSecondary,
			Rank: spec.Rank, Transport: start.Transport, Ranks: start.Members,
		},
		onClose: func() {
			host.mu.Lock()
			if host.ranks[key] == rank {
				delete(host.ranks, key)
			}
			host.mu.Unlock()
			node.ReleaseRank(owner, spec.RunID)
		},
	}
	// Registered before scheduling, so a stop or the runner's close finds it.
	host.mu.Lock()
	if host.ranks == nil {
		host.ranks = make(map[string]*peerRank)
	}
	host.ranks[key] = rank
	host.mu.Unlock()
	// The scheduler places the rank like a local model, evicting other models
	// if it does not fit beside them.
	ready, err := host.scheduler.loadPeerRank(runCtx, life, rank.model, rank.server, spec.ContextLength)
	if err != nil {
		withdraw()
		_ = rank.server.Close()
		return err
	}
	go func() {
		if err := <-ready; err != nil {
			slog.Warn("peer rank did not become ready", "model", start.Model, "error", err)
		}
	}()
	return nil
}

// hosted lists the ranks this daemon serves for other primaries.
func (host *clusterRankHost) hosted() []*peerRank {
	host.mu.Lock()
	defer host.mu.Unlock()
	ranks := make([]*peerRank, 0, len(host.ranks))
	for _, rank := range host.ranks {
		ranks = append(ranks, rank)
	}
	return ranks
}

func (host *clusterRankHost) StopRank(owner, runID string) {
	host.mu.Lock()
	key := rankKey(owner, runID)
	if cancel := host.starting[key]; cancel != nil {
		cancel()
		delete(host.starting, key)
	}
	rank := host.ranks[key]
	host.mu.Unlock()
	if rank == nil {
		return
	}
	// Ending the load and the runner first: a rank still waiting for its group
	// holds its runner's lock, which the unload below would wait on.
	rank.withdraw()
	_ = rank.server.Close()
	// Unload through the scheduler so its memory accounting sees the rank go.
	host.scheduler.expireRunner(rank.model)
}

func (host *clusterRankHost) rank(owner, runID string) (*peerRank, error) {
	host.mu.Lock()
	rank := host.ranks[rankKey(owner, runID)]
	host.mu.Unlock()
	if rank == nil {
		return nil, errors.New("peer rank is not running")
	}
	return rank, nil
}

func (host *clusterRankHost) ReadyRank(owner, runID string) error {
	rank, err := host.rank(owner, runID)
	if err != nil {
		return err
	}
	if rank.server.HasExited() {
		return errors.New("peer rank runner exited")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	return rank.server.Ping(ctx)
}

// RankMemory is the rank's memory as local ps reports it: its tensors' size
// until the runner answers, which it does only once every rank has joined.
func (host *clusterRankHost) RankMemory(owner, runID string) (total, vram uint64, err error) {
	rank, err := host.rank(owner, runID)
	if err != nil {
		return 0, 0, err
	}
	if rank.server.HasExited() {
		return 0, 0, errors.New("peer rank runner exited")
	}
	total, vram = rank.server.MemorySize()
	return total, vram, nil
}

// UseRank holds a served rank in use for one of its primary's requests, as a
// local request holds a loaded model, so a local load cannot evict it
// mid-request.
func (host *clusterRankHost) UseRank(ctx context.Context, owner, runID string) (<-chan struct{}, func(), error) {
	rank, err := host.rank(owner, runID)
	if err != nil {
		return nil, nil, err
	}
	release, err := host.scheduler.usePeerRank(ctx, rank.model)
	if err != nil {
		return nil, nil, err
	}
	return rank.server.Stopping(), release, nil
}

func (host *clusterRankHost) CloseRanks() {
	host.mu.Lock()
	keys := make([]string, 0, len(host.ranks)+len(host.starting))
	seen := make(map[string]bool, len(host.ranks)+len(host.starting))
	for key := range host.ranks {
		keys = append(keys, key)
		seen[key] = true
	}
	for key := range host.starting {
		if !seen[key] {
			keys = append(keys, key)
		}
	}
	host.mu.Unlock()
	for _, key := range keys {
		if owner, runID, ok := strings.Cut(key, "/"); ok {
			host.StopRank(owner, runID)
		}
	}
}

func (host *clusterRankHost) Capacity(read bool) (cluster.Capacity, error) {
	// A rank is an MLX runner, so a device that cannot run one offers no room.
	if err := mlxrunner.CheckRuntime(); err != nil {
		return cluster.Capacity{}, err
	}
	// Shorter than the primary's 5 s call: a reading that waits on a driver
	// still answers in time.
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	return host.scheduler.peerCapacity(ctx, read), nil
}

// rankDetails reads the model details ps shows from the source's config blob,
// which the rank fetched. Without it ps shows none.
func rankDetails(source manifest.Manifest) model.ConfigV2 {
	path, err := manifest.BlobsPath(source.Config.Digest)
	if err != nil {
		return model.ConfigV2{}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return model.ConfigV2{}
	}
	var config model.ConfigV2
	if err := json.Unmarshal(data, &config); err != nil {
		return model.ConfigV2{}
	}
	return model.ConfigV2{
		ModelFormat:   config.ModelFormat,
		ModelFamily:   config.ModelFamily,
		ModelFamilies: config.ModelFamilies,
		ModelType:     config.ModelType,
		FileType:      config.FileType,
	}
}
