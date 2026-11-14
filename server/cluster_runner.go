package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"strconv"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster"
)

// clusterRunner is rank 0 of a model split across this device and its
// private-link peers. It leads the split, serves requests, and owns the
// peers' ranks.
type clusterRunner struct {
	*mlxrunner.Client
	node      *cluster.Node
	runID     string
	modelName string
	// modelID is the model's ID as ollama list and ps show it.
	modelID    string
	manifest   []byte
	digest     string
	ctxLength  int
	tensorSize uint64
	members    []cluster.RankMember // rank order; members[0] is this device
	plan       cluster.GroupPlan
	// closed ends a load's rank starts when the runner closes.
	closed    chan struct{}
	closeOnce sync.Once
	// mu guards the renewal, and Client and stopRelays while Load hands them
	// over to Close.
	mu         sync.Mutex
	renewStop  context.CancelFunc
	renewDone  chan struct{}
	stopRelays context.CancelFunc
	// lost, set by the scheduler, unloads the runner after a peer is lost.
	lost func()
}

// renewEvery leaves a failed renewal two more tries inside cluster.RankLease.
const renewEvery = 10 * time.Second

// newClusterRunner plans a split of name. Unless spreadAll, it uses the
// fewest peers whose shares fit: this device's within localHeadroom, each
// peer's within what its scheduler can free.
func newClusterRunner(node *cluster.Node, name string, contextLength int, localHeadroom uint64, spreadAll bool) (*clusterRunner, error) {
	source, err := manifest.ParseNamedManifestForRunner(model.ParseName(name), manifest.RunnerMLX)
	if err != nil {
		return nil, err
	}
	digest, data, err := cluster.ManifestDigest(source)
	if err != nil {
		return nil, err
	}
	// A model that cannot split loads locally before any peer is asked.
	if _, _, err := rankTensors(data, 0, 2); err != nil {
		return nil, err
	}
	share := func(rank, size int) (uint64, error) {
		_, bytes, err := rankTensors(data, cluster.StageOf(rank, size), size)
		return bytes, err
	}
	members, plan, err := chooseClusterGroup(node, share, localHeadroom, spreadAll)
	if err != nil {
		return nil, err
	}
	tensorSize, err := share(0, len(members))
	if err != nil {
		return nil, err
	}
	runBytes := make([]byte, 16)
	if _, err := rand.Read(runBytes); err != nil {
		return nil, err
	}
	return &clusterRunner{
		node: node, runID: hex.EncodeToString(runBytes),
		modelName: name, modelID: source.SelectedDigest(),
		manifest: data, digest: digest, ctxLength: contextLength, tensorSize: tensorSize,
		members: members, plan: plan, closed: make(chan struct{}),
	}, nil
}

// errNoClusterPeers means no peer answered, so the model loads on this device
// alone.
var errNoClusterPeers = errors.New("no private-link peer is reachable")

// askPeers collects each connected peer's own links and its capacity, read
// from its devices when read is set.
func askPeers(node *cluster.Node, own []cluster.PeerRoute, read bool) (map[string][]cluster.PeerRoute, map[string]cluster.Capacity) {
	peers := make(map[string][]cluster.PeerRoute, len(own))
	capacity := make(map[string]cluster.Capacity, len(own))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, route := range own {
		wg.Go(func() {
			routes, err := node.PeerRoutes(route.Fingerprint)
			if err != nil {
				slog.Warn("peer did not report its private links", "peer", cluster.Label(route.Hostname, route.Fingerprint), "error", err)
				return
			}
			room, err := node.PeerCapacity(route.Fingerprint, read)
			if err != nil {
				slog.Warn("peer did not report its capacity", "peer", cluster.Label(route.Hostname, route.Fingerprint), "error", err)
				return
			}
			mu.Lock()
			peers[route.Fingerprint] = routes
			capacity[route.Fingerprint] = room
			mu.Unlock()
		})
	}
	wg.Wait()
	return peers, capacity
}

// chooseClusterGroup asks every connected peer for its own links and
// capacity. With spreadAll it takes the largest set of peers that can form a
// group; otherwise the smallest group whose shares fit, trying peers with the
// most room first. Peers answer from their schedulers' estimates; a model is
// refused only once they have read their devices.
func chooseClusterGroup(node *cluster.Node, share func(rank, size int) (uint64, error), localHeadroom uint64, spreadAll bool) ([]cluster.RankMember, cluster.GroupPlan, error) {
	own := node.Routes()
	peers, capacity := askPeers(node, own, false)
	if len(peers) == 0 {
		return nil, cluster.GroupPlan{}, errNoClusterPeers
	}
	var members []cluster.RankMember
	var plan cluster.GroupPlan
	var err error
	if spreadAll {
		members, plan, err = cluster.ChooseGroup(node.Self(0), own, peers, cluster.MaxGroupSize)
	} else {
		members, plan, err = smallestFittingGroup(node.Self(0), own, peers, capacity, share, localHeadroom)
		if err != nil {
			peers, capacity = askPeers(node, own, true)
			members, plan, err = smallestFittingGroup(node.Self(0), own, peers, capacity, share, localHeadroom)
		}
	}
	if err != nil {
		return nil, cluster.GroupPlan{}, err
	}
	if spreadAll && len(members) < len(own)+1 {
		slog.Warn("some connected peers cannot join the split", "joined", len(members)-1, "connected", len(own))
	}
	if plan.Transport == cluster.TransportRing && len(members) > 2 {
		for _, route := range own {
			if route.Transport == cluster.TransportJACCL {
				slog.Warn("RDMA links do not reach every pair of hosts; the split uses TCP")
				break
			}
		}
	}
	return members, plan, nil
}

func (runner *clusterRunner) ModelPath() string { return runner.modelName }

// runStatus describes this run as its primary.
func (runner *clusterRunner) runStatus() *cluster.RunStatus {
	return &cluster.RunStatus{
		RunID: runner.runID, Model: runner.modelName, ModelDigest: runner.modelID, Role: cluster.RolePrimary,
		Transport: runner.plan.Transport, Ranks: runner.members,
	}
}

func (runner *clusterRunner) peers() []cluster.RankMember { return runner.members[1:] }

func (runner *clusterRunner) spec(rank int) cluster.RankSpec {
	return cluster.RankSpec{
		RunID: runner.runID, ModelDigest: runner.digest, SplitVersion: cluster.SplitVersion,
		Backend: cluster.BackendMLX, WorldSize: len(runner.members), Rank: rank,
		ContextLength: runner.ctxLength,
	}
}

func (runner *clusterRunner) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) (_ []ml.DeviceID, err error) {
	ctx, end := runner.node.BeginSplitLoad(ctx)
	defer func() {
		if cause := context.Cause(ctx); err != nil && errors.Is(cause, cluster.ErrYield) {
			err = cause
		}
		end()
	}()
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	// Other models are loaded: have the scheduler evict them before any peer
	// starts a rank that this device's share could not join.
	if requireFull && len(gpus) > 0 {
		if room, _ := mlxrunner.RankRoom(systemInfo, gpus, nil); runner.tensorSize > room {
			return nil, llm.ErrLoadRequiredFull
		}
	}
	plan := runner.plan
	// JACCL: rank 0's coordinator listens on loopback, reached from each
	// peer through a relay on its own link. TCP ring: every rank listens on
	// this port at its ring address. NCCL: rank 0's address on the shared subnet.
	bind := "127.0.0.1"
	switch plan.Transport {
	case cluster.TransportRing:
		bind = plan.RingIPs[0]
	case cluster.TransportNCCL:
		bind = plan.Coordinators[1]
	}
	port, err := freePort(bind)
	if err != nil {
		return nil, fmt.Errorf("select %s bootstrap port: %w", plan.Transport, err)
	}
	// Rank 0 leads: its round control listens on loopback, reached from each
	// peer through a relay on its own link.
	controlPort, err := freePort("127.0.0.1")
	if err != nil {
		return nil, fmt.Errorf("select split control port: %w", err)
	}
	control := net.JoinHostPort("127.0.0.1", strconv.Itoa(controlPort))
	// Every rank replays the leader's slots, so all take this daemon's count.
	parallel := max(1, int(envconfig.NumParallel()))

	for _, peer := range runner.peers() {
		if err := runner.node.PreparePeer(peer.Fingerprint, runner.spec(peer.Rank)); err != nil {
			runner.abortPeers()
			return nil, fmt.Errorf("prepare %s: %w", cluster.Label(peer.Hostname, peer.Fingerprint), err)
		}
	}
	runner.startRenewal()
	// The relays outlive the load: a failed load or closing the runner ends them.
	relayCtx, stopRelays := context.WithCancel(context.Background())
	runner.mu.Lock()
	runner.stopRelays = stopRelays
	runner.mu.Unlock()
	// One failed start, or closing the runner, ends the other peers' starts.
	startCtx, stopStarts := context.WithCancel(ctx)
	defer stopStarts()
	go func() {
		select {
		case <-runner.closed:
			stopStarts()
		case <-startCtx.Done():
		}
	}()
	success := false
	defer func() {
		if !success {
			runner.stopRenewal()
			stopRelays()
			runner.abortPeers()
		}
	}()

	starts := make([]cluster.RankStart, len(runner.members))
	coordinator := net.JoinHostPort(bind, strconv.Itoa(port))
	for _, peer := range runner.peers() {
		start := &starts[peer.Rank]
		if plan.Transport == cluster.TransportJACCL {
			if start.Port, err = runner.node.Relay(relayCtx, peer.Fingerprint, coordinator); err != nil {
				return nil, fmt.Errorf("relay bootstrap for %s: %w", cluster.Label(peer.Hostname, peer.Fingerprint), err)
			}
		}
		if start.ControlPort, err = runner.node.Relay(relayCtx, peer.Fingerprint, control); err != nil {
			return nil, fmt.Errorf("relay split control for %s: %w", cluster.Label(peer.Hostname, peer.Fingerprint), err)
		}
	}
	for _, peer := range runner.peers() {
		start := &starts[peer.Rank]
		start.Spec = runner.spec(peer.Rank)
		start.HostIP = plan.Coordinators[peer.Rank]
		if start.Port == 0 {
			start.Port = port
		}
		start.Transport = plan.Transport
		start.Devices = plan.Devices
		start.RingIPs = plan.RingIPs
		start.Model = runner.modelName
		start.ModelID = runner.modelID
		start.Members = runner.members
		start.Parallel = parallel
	}

	// Each peer copies its blobs and spawns its rank; start them together so
	// the group can form whatever order they finish in.
	var failed error
	var failOnce sync.Once
	var wg sync.WaitGroup
	for _, peer := range runner.peers() {
		wg.Go(func() {
			if err := runner.node.StartPeer(startCtx, peer.Fingerprint, starts[peer.Rank]); err != nil {
				failOnce.Do(func() {
					failed = fmt.Errorf("start rank %d on %s: %w", peer.Rank, cluster.Label(peer.Hostname, peer.Fingerprint), err)
					stopStarts()
				})
			}
		})
	}
	wg.Wait()
	if failed != nil {
		return nil, failed
	}

	launch := mlxrunner.RankLaunch{
		Manifest: runner.manifest, Digest: runner.digest, TensorSize: runner.tensorSize,
		Rank: 0, WorldSize: len(runner.members), Stage: cluster.StageOf(0, len(runner.members)),
		Backend: plan.Transport, HostIP: bind, Port: port, Devices: plan.Devices, RankIPs: plan.RingIPs,
		Control: control, Parallel: parallel,
	}
	if plan.Transport == cluster.TransportNCCL {
		peer := runner.members[1]
		route, err := runner.node.RankLink(peer.Fingerprint)
		if err != nil {
			return nil, fmt.Errorf("link to %s: %w", cluster.Label(peer.Hostname, peer.Fingerprint), err)
		}
		launch.Interface = route.Interface
	}
	client, err := mlxrunner.NewRankClient(runner.modelName, runner.ctxLength, launch)
	if err != nil {
		return nil, err
	}
	// Close stops whichever client it finds, so it must not miss this one.
	runner.mu.Lock()
	select {
	case <-runner.closed:
		runner.mu.Unlock()
		return nil, errors.New("split was closed while it loaded")
	default:
	}
	runner.Client = client
	runner.mu.Unlock()
	ids, err := client.Load(ctx, systemInfo, gpus, requireFull)
	if err != nil {
		_ = client.Close()
		return nil, err
	}
	success = true
	return ids, nil
}

func (runner *clusterRunner) abortPeers() {
	for _, peer := range runner.peers() {
		_ = runner.node.AbortPeer(peer.Fingerprint, runner.runID)
	}
}

func (runner *clusterRunner) startRenewal() {
	runner.mu.Lock()
	defer runner.mu.Unlock()
	if runner.renewStop != nil {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	runner.renewStop = cancel
	runner.renewDone = done
	go func() {
		defer close(done)
		ticker := time.NewTicker(renewEvery)
		defer ticker.Stop()
		renewed := make(map[string]time.Time)
		for _, peer := range runner.peers() {
			renewed[peer.Fingerprint] = time.Now()
		}
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				for _, peer := range runner.peers() {
					err := runner.node.RenewPeer(peer.Fingerprint, runner.runID)
					if err == nil {
						renewed[peer.Fingerprint] = time.Now()
						continue
					}
					slog.Warn("could not renew peer rank", "run_id", runner.runID, "peer", cluster.Label(peer.Hostname, peer.Fingerprint), "error", err)
					if time.Since(renewed[peer.Fingerprint]) >= cluster.RankLease {
						// Close waits for this goroutine, so unload from another.
						go runner.lose(peer)
						return
					}
				}
			}
		}
	}()
}

// lose unloads the split after a peer stops answering: the peer drops its
// rank when its lease lapses, and this device serves models alone until the
// peer returns.
func (runner *clusterRunner) lose(peer cluster.RankMember) {
	slog.Warn("lost cluster peer; unloading split model", "model", runner.modelName, "peer", cluster.Label(peer.Hostname, peer.Fingerprint))
	_ = runner.Close()
	if runner.lost != nil {
		runner.lost()
	}
}

func (runner *clusterRunner) stopRenewal() {
	runner.mu.Lock()
	cancel, done := runner.renewStop, runner.renewDone
	runner.renewStop, runner.renewDone = nil, nil
	runner.mu.Unlock()
	if cancel != nil {
		cancel()
		<-done
	}
}

// Ping also checks every peer's rank: a peer may have evicted its rank to
// load a local model, and the scheduler reloads a runner whose ping fails.
func (runner *clusterRunner) Ping(ctx context.Context) error {
	if runner.Client == nil {
		return errors.New("distributed rank was not started")
	}
	if err := runner.Client.Ping(ctx); err != nil {
		return err
	}
	for _, peer := range runner.peers() {
		if err := runner.node.PeerReady(ctx, peer.Fingerprint, runner.runID); err != nil {
			return fmt.Errorf("rank %d on %s: %w", peer.Rank, cluster.Label(peer.Hostname, peer.Fingerprint), err)
		}
	}
	return nil
}

func (runner *clusterRunner) WaitUntilRunning(ctx context.Context) error {
	if runner.Client == nil {
		return errors.New("distributed rank was not started")
	}
	if err := runner.Client.WaitUntilRunning(ctx); err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	for _, peer := range runner.peers() {
		if err := runner.node.WaitPeerReady(ctx, peer.Fingerprint, runner.runID); err != nil {
			return fmt.Errorf("rank %d on %s: %w", peer.Rank, cluster.Label(peer.Hostname, peer.Fingerprint), err)
		}
	}
	return nil
}

func (runner *clusterRunner) Completion(ctx context.Context, request llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	return runner.holdingPeers(ctx, func(ctx context.Context) error {
		return runner.Client.Completion(ctx, request, fn)
	})
}

func (runner *clusterRunner) Embedding(ctx context.Context, input string, media [][]byte) (embedding []float32, tokens int, err error) {
	err = runner.holdingPeers(ctx, func(ctx context.Context) (err error) {
		embedding, tokens, err = runner.Client.Embedding(ctx, input, media)
		return err
	})
	if err != nil {
		return nil, 0, err
	}
	return embedding, tokens, nil
}

// holdingPeers runs request on this device's rank, which leads the split.
// Each peer holds its rank in use meanwhile, as this device holds the model; a
// hold that breaks means a rank is gone, which fails the request at once
// rather than when the leader's next collective waits on it.
func (runner *clusterRunner) holdingPeers(ctx context.Context, request func(context.Context) error) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	for _, peer := range runner.peers() {
		release, lost, err := runner.node.UsePeer(ctx, peer.Fingerprint, runner.runID)
		if err != nil {
			return fmt.Errorf("rank %d on %s: %w", peer.Rank, cluster.Label(peer.Hostname, peer.Fingerprint), err)
		}
		defer release()
		go func() {
			select {
			case err := <-lost:
				cancel(fmt.Errorf("rank %d on %s: %w", peer.Rank, cluster.Label(peer.Hostname, peer.Fingerprint), err))
			case <-ctx.Done():
			}
		}()
	}
	err := request(ctx)
	var status api.StatusError
	if err != nil && !errors.As(err, &status) && ctx.Err() == nil {
		// The leader exits when a follower drops, which can break the stream
		// just before that rank's hold reports; wait briefly for it to name the rank.
		timer := time.NewTimer(time.Second)
		select {
		case <-ctx.Done():
		case <-timer.C:
		}
		timer.Stop()
	}
	if cause := context.Cause(ctx); cause != nil && !errors.Is(cause, context.Canceled) {
		return cause
	}
	return err
}

// freePort returns a TCP port free on host now.
func freePort(host string) (int, error) {
	listener, err := net.Listen("tcp4", net.JoinHostPort(host, "0"))
	if err != nil {
		return 0, err
	}
	defer listener.Close()
	return listener.Addr().(*net.TCPAddr).Port, nil
}

func (runner *clusterRunner) Close() error {
	runner.closeOnce.Do(func() {
		close(runner.closed)
		runner.stopRenewal()
		runner.mu.Lock()
		client := runner.Client
		stopRelays := runner.stopRelays
		runner.mu.Unlock()
		if client != nil {
			_ = client.Close()
		}
		// The stopping leader ends its followers' round streams through the relays.
		if stopRelays != nil {
			stopRelays()
		}
		runner.abortPeers()
	})
	return nil
}

var _ llm.LlamaServer = (*clusterRunner)(nil)
