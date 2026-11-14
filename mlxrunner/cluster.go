package mlxrunner

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"

	"github.com/ollama/ollama/manifest"
)

// RankLaunch is one rank of a layer split across private-link peers: its
// group bootstrap, its place in the split, and the verified manifest it loads,
// which stays in memory rather than in the local model registry.
type RankLaunch struct {
	Manifest   []byte
	Digest     string
	TensorSize uint64
	// Rank and WorldSize place the process in the backend's group; Stage is
	// its place in the model's layer order, which the last stage leads.
	Rank      int
	WorldSize int
	Stage     int
	// Backend is the MLX distributed backend: "nccl", "jaccl", or "ring".
	Backend string
	// HostIP and Port are rank 0's private-link bootstrap address. The ring
	// backend listens on Port at every rank's address.
	HostIP string
	Port   int
	// Interface is the private-link interface NCCL must use.
	Interface string
	// Devices[r][p] is rank r's RDMA device toward rank p (JACCL only).
	Devices [][]string
	// RankIPs are every rank's link address in rank order (ring only).
	RankIPs []string
	// Control is the leader's round address: where it listens, or where the
	// others reach it.
	Control string
	// Parallel is the split's request slots, which every rank must share
	// whatever its own daemon's setting.
	Parallel int
}

func (launch RankLaunch) validate() error {
	if launch.Rank < 0 || launch.WorldSize < 2 || launch.Rank >= launch.WorldSize ||
		launch.Stage < 0 || launch.Stage >= launch.WorldSize || launch.Parallel < 1 ||
		launch.HostIP == "" || launch.Port < 1 || launch.Port > 65535 || launch.Control == "" ||
		launch.Digest == "" || len(launch.Manifest) == 0 {
		return errors.New("invalid distributed rank launch")
	}
	switch launch.Backend {
	case "nccl":
		if launch.Interface == "" {
			return errors.New("nccl rank launch requires a private interface")
		}
	case "jaccl":
		if len(launch.Devices) != launch.WorldSize {
			return errors.New("jaccl rank launch requires a full device matrix")
		}
		for r, row := range launch.Devices {
			if len(row) != launch.WorldSize {
				return errors.New("jaccl rank launch requires a full device matrix")
			}
			for p, device := range row {
				if (r == p) != (device == "") {
					return fmt.Errorf("jaccl device matrix entry %d,%d is invalid", r, p)
				}
			}
		}
	case "ring":
		if len(launch.RankIPs) != launch.WorldSize {
			return errors.New("ring rank launch requires every rank's address")
		}
		for _, ip := range launch.RankIPs {
			if net.ParseIP(ip) == nil {
				return fmt.Errorf("ring rank address %q is invalid", ip)
			}
		}
	default:
		return fmt.Errorf("unsupported distributed backend %q", launch.Backend)
	}
	return nil
}

// rankEnv returns the backend bootstrap environment for one rank. JACCL and
// the ring read their peers from a file, which is written under dir.
func (launch RankLaunch) rankEnv(dir string) (map[string]string, error) {
	env := map[string]string{
		"MLX_RANK":            strconv.Itoa(launch.Rank),
		"MLX_WORLD_SIZE":      strconv.Itoa(launch.WorldSize),
		"OLLAMA_NUM_PARALLEL": strconv.Itoa(launch.Parallel),
	}
	switch launch.Backend {
	case "nccl":
		env["NCCL_HOST_IP"] = launch.HostIP
		env["NCCL_PORT"] = strconv.Itoa(launch.Port)
		env["NCCL_SOCKET_IFNAME"] = launch.Interface
		env["NCCL_OOB_NET_IFNAME"] = launch.Interface
	case "jaccl":
		matrix := make([][]any, len(launch.Devices))
		for r, row := range launch.Devices {
			matrix[r] = make([]any, len(row))
			for p, device := range row {
				if device != "" {
					matrix[r][p] = device
				}
			}
		}
		data, err := json.Marshal(matrix)
		if err != nil {
			return nil, err
		}
		path := filepath.Join(dir, "jaccl-devices.json")
		if err := os.WriteFile(path, data, 0o600); err != nil {
			return nil, err
		}
		env["MLX_IBV_DEVICES"] = path
		env["MLX_JACCL_COORDINATOR"] = net.JoinHostPort(launch.HostIP, strconv.Itoa(launch.Port))
	case "ring":
		hosts := make([][]string, len(launch.RankIPs))
		for r, ip := range launch.RankIPs {
			hosts[r] = []string{net.JoinHostPort(ip, strconv.Itoa(launch.Port))}
		}
		data, err := json.Marshal(hosts)
		if err != nil {
			return nil, err
		}
		path := filepath.Join(dir, "ring-hosts.json")
		if err := os.WriteFile(path, data, 0o600); err != nil {
			return nil, err
		}
		env["MLX_HOSTFILE"] = path
	}
	// JACCL and the ring run collectives on the CPU stream. Metal's default
	// GPU-CPU fence costs ~0.1-0.4 ms at each one; the fast fence removes most of it.
	if launch.Backend != "nccl" {
		if _, ok := os.LookupEnv("MLX_METAL_FAST_SYNCH"); !ok {
			env["MLX_METAL_FAST_SYNCH"] = "1"
		}
	}
	return env, nil
}

// NewRankClient is a client for one rank of a split across private-link
// peers. The last stage's client leads the split and serves the model.
func NewRankClient(modelName string, contextLength int, launch RankLaunch) (*Client, error) {
	if err := CheckRuntime(); err != nil {
		return nil, err
	}
	if err := launch.validate(); err != nil {
		return nil, err
	}
	if fmt.Sprintf("sha256:%x", sha256.Sum256(launch.Manifest)) != launch.Digest {
		return nil, errors.New("distributed manifest digest mismatch")
	}
	c := &Client{
		modelName:         modelName,
		softContextLength: contextLength,
		done:              make(chan struct{}),
		stopping:          make(chan struct{}),
		client:            http.DefaultClient,
		launch:            &launch,
	}
	c.memory.Store(launch.TensorSize)
	return c, nil
}

// leadsCluster reports whether this client runs the leading rank of a split
// across peers.
func (c *Client) leadsCluster() bool {
	return c.launch != nil && c.launch.Stage == c.launch.WorldSize-1
}

// rankProcess is what a cluster rank's runner needs beyond a local runner's
// command: its bootstrap files and the pipe that ends it with this process.
type rankProcess struct {
	dir string
	// watch's read end goes to the runner; this process holds the write end,
	// whose close, at exit or crash, tells the runner to stop.
	watch, watchRead *os.File
}

// configure turns cmd into the launch's rank: the manifest in its private
// bootstrap directory, the backend's bootstrap environment, and its place in
// the split. Standard input stays the runner's stop pipe.
func (launch *RankLaunch) configure(cmd *exec.Cmd, port int) (*rankProcess, error) {
	p := &rankProcess{}
	var err error
	if p.dir, err = os.MkdirTemp("", "ollama-rank-"); err != nil {
		return nil, fmt.Errorf("create rank bootstrap directory: %w", err)
	}
	env, err := launch.rankEnv(p.dir)
	if err != nil {
		p.exited()
		return nil, fmt.Errorf("prepare rank bootstrap: %w", err)
	}
	for key, value := range env {
		setEnv(cmd, key, value)
	}
	manifestFile := filepath.Join(p.dir, "manifest.json")
	if err := os.WriteFile(manifestFile, launch.Manifest, 0o600); err != nil {
		p.exited()
		return nil, fmt.Errorf("write rank manifest: %w", err)
	}
	cmd.Args = []string{
		cmd.Args[0], "runner", "--port", strconv.Itoa(port), "--parent-pipe",
		"--distributed", launch.Backend, "--split-control", launch.Control,
		"--split-stage", strconv.Itoa(launch.Stage),
		"--manifest-file", manifestFile, "--model-digest", launch.Digest,
	}
	if runtime.GOOS == "linux" || runtime.GOOS == "darwin" {
		if p.watchRead, p.watch, err = os.Pipe(); err != nil {
			p.exited()
			return nil, fmt.Errorf("create rank parent watch: %w", err)
		}
		cmd.ExtraFiles = append(cmd.ExtraFiles, p.watchRead)
		cmd.Args = append(cmd.Args, "--parent-watch-fd", strconv.Itoa(3+len(cmd.ExtraFiles)-1))
	}
	return p, nil
}

// started releases this process's copy of the runner's end of the watch.
func (p *rankProcess) started() {
	if p != nil && p.watchRead != nil {
		p.watchRead.Close()
		p.watchRead = nil
	}
}

// exited releases what the rank's runner used.
func (p *rankProcess) exited() {
	if p == nil {
		return
	}
	p.started()
	if p.watch != nil {
		p.watch.Close()
	}
	if p.dir != "" {
		os.RemoveAll(p.dir)
	}
}

// watchParent stops this runner when the process that launched it goes away
// without closing it, so a daemon crash leaves no rank behind on a peer.
func watchParent(fd int) error {
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		return errors.New("parent watch is only supported on Linux and macOS")
	}
	pipe := os.NewFile(uintptr(fd), "runner-parent-watch")
	if pipe == nil {
		return errors.New("invalid parent watch file descriptor")
	}
	go func() {
		defer pipe.Close()
		var buffer [1]byte
		_, _ = pipe.Read(buffer[:])
		// Bypass native signal handlers, which a rank in a collective may not reach.
		if process, err := os.FindProcess(os.Getpid()); err == nil {
			_ = process.Kill()
		}
	}()
	return nil
}

// readManifest reads a manifest from r and checks it against digest.
func readManifest(r io.Reader, digest string) (*manifest.Manifest, error) {
	const maxManifestBytes = 16 << 20
	data, err := io.ReadAll(io.LimitReader(r, maxManifestBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxManifestBytes || fmt.Sprintf("sha256:%x", sha256.Sum256(data)) != digest {
		return nil, errors.New("model manifest size or digest mismatch")
	}
	source := new(manifest.Manifest)
	if err := json.Unmarshal(data, source); err != nil {
		return nil, fmt.Errorf("parse model manifest: %w", err)
	}
	return source, nil
}
