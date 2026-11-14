package mlxrunner

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// The scheduler splits a model across peers when its local load reports
// ErrDoesNotFit, so only a load that tried everything this device has may
// report it.
func TestLoadReportsAModelThatDoesNotFit(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "Metal"}, FreeMemory: 8 * format.GibiByte}}
	load := func(launch *RankLaunch, requireFull bool) error {
		c := &Client{launch: launch}
		c.memory.Store(16 * format.GibiByte)
		_, err := c.Load(t.Context(), ml.SystemInfo{}, gpus, requireFull)
		return err
	}

	err := load(nil, false)
	if !errors.Is(err, ErrDoesNotFit) {
		t.Fatalf("too large a model = %v, want %v", err, ErrDoesNotFit)
	}
	if want := "model requires 16.0 GiB but only 7.5 GiB are available"; !strings.Contains(err.Error(), want) {
		t.Fatalf("too large a model = %q, want it to say %q", err, want)
	}

	// Other models are loaded: the scheduler evicts them before it asks peers.
	if err := load(nil, true); !errors.Is(err, llm.ErrLoadRequiredFull) || errors.Is(err, ErrDoesNotFit) {
		t.Fatalf("too large a model beside others = %v, want only %v", err, llm.ErrLoadRequiredFull)
	}

	// A rank of a split across peers reports it too: its scheduler reads the
	// devices before refusing it, and does not split it again.
	launch := testRankLaunch("ring")
	if err := load(&launch, false); !errors.Is(err, ErrDoesNotFit) {
		t.Fatalf("too large a rank = %v, want %v", err, ErrDoesNotFit)
	}
}

func TestRankRoomIsTheBestGPUs(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	gpu := func(library, id string, room uint64) ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: id, Library: library}}
		g.FreeMemory = room + g.MinimumMemory()
		return g
	}
	integrated := gpu("Metal", "0", 64*format.GibiByte)
	integrated.Integrated = true
	short := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, FreeMemory: format.MebiByte}
	for _, tt := range []struct {
		name              string
		system            ml.SystemInfo
		gpus              []ml.DeviceInfo
		held              map[string]uint64
		free, reclaimable uint64
	}{
		{name: "no GPU"},
		{
			name: "a rank loads on one GPU, not their sum",
			gpus: []ml.DeviceInfo{gpu("CUDA", "0", 10*format.GibiByte), gpu("CUDA", "1", 24*format.GibiByte)},
			free: 24 * format.GibiByte,
		},
		{
			name: "what loaded models hold on a GPU counts as room there",
			gpus: []ml.DeviceInfo{gpu("CUDA", "0", 10*format.GibiByte), gpu("CUDA", "1", 24*format.GibiByte)},
			held: map[string]uint64{"0": 30 * format.GibiByte},
			free: 10 * format.GibiByte, reclaimable: 30 * format.GibiByte,
		},
		{
			name: "a GPU MLX does not run on offers nothing",
			gpus: []ml.DeviceInfo{gpu("Vulkan", "0", 48*format.GibiByte), gpu("CUDA", "1", 10*format.GibiByte)},
			free: 10 * format.GibiByte,
		},
		{
			name:   "an integrated GPU has no more than the system has free",
			system: ml.SystemInfo{FreeMemory: 16 * format.GibiByte},
			gpus:   []ml.DeviceInfo{integrated},
			free:   16*format.GibiByte - 512*format.MebiByte,
		},
		{name: "less free than the backend's overhead", gpus: []ml.DeviceInfo{short}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var held func(ml.DeviceID) uint64
			if tt.held != nil {
				held = func(id ml.DeviceID) uint64 { return tt.held[id.ID] }
			}
			free, reclaimable := RankRoom(tt.system, tt.gpus, held)
			if free != tt.free || reclaimable != tt.reclaimable {
				t.Fatalf("RankRoom = %s free, %s reclaimable; want %s, %s",
					format.HumanBytes2(free), format.HumanBytes2(reclaimable),
					format.HumanBytes2(tt.free), format.HumanBytes2(tt.reclaimable))
			}
		})
	}
}

// A rank's runner answers only once every rank has joined; until then ps
// reports the size of the tensors it is loading.
func TestMemorySizeBeforeTheRunnerAnswers(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	port := srv.Listener.Addr().(*net.TCPAddr).Port
	srv.Close()
	c := &Client{done: make(chan struct{}), port: port, client: http.DefaultClient}
	c.memory.Store(30 << 30)
	if total, vram := c.MemorySize(); total != 30<<30 || vram != 30<<30 {
		t.Fatalf("MemorySize = %d, %d, want the tensor size %d", total, vram, uint64(30<<30))
	}
}

func testRankLaunch(backend string) RankLaunch {
	manifest := []byte(`{"layers":[]}`)
	return RankLaunch{
		Manifest: manifest, Digest: fmt.Sprintf("sha256:%x", sha256.Sum256(manifest)),
		Rank: 1, WorldSize: 2, Stage: 0, Backend: backend,
		HostIP: "10.77.0.1", Port: 47631, Interface: "en2",
		Devices: [][]string{{"", "rdma_en2"}, {"rdma_en3", ""}},
		RankIPs: []string{"10.77.0.1", "10.77.0.2"},
		Control: "10.77.0.1:47632", Parallel: 4,
	}
}

// A following rank never stops on its control pipe, so its daemon ends it at
// once instead of waiting out the shutdown timeout.
func TestFollowingRankCloseDoesNotWait(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs a POSIX shell")
	}
	dir := t.TempDir()
	c := startScript(t, dir, `touch "$1/started"; while :; do sleep 0.05; done`)
	c.launch = &RankLaunch{Stage: 0, WorldSize: 2}
	awaitFiles(t, dir, "started")
	began := time.Now()
	c.Close()
	if took := time.Since(began); took >= runnerShutdownTimeout {
		t.Fatalf("Close took %s, want no shutdown timeout", took)
	}
	if !c.HasExited() {
		t.Fatal("the rank is still running")
	}
}

func TestRankLaunchValidate(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*RankLaunch)
		ok     bool
	}{
		{"nccl", func(l *RankLaunch) { l.Backend = "nccl" }, true},
		{"jaccl", func(*RankLaunch) {}, true},
		{"unknown backend", func(l *RankLaunch) { l.Backend = "mpi" }, false},
		{"nccl without interface", func(l *RankLaunch) { l.Backend = "nccl"; l.Interface = "" }, false},
		{"jaccl partial matrix", func(l *RankLaunch) { l.Devices = l.Devices[:1] }, false},
		{"jaccl device on diagonal", func(l *RankLaunch) { l.Devices = [][]string{{"rdma_en2", "rdma_en2"}, {"rdma_en3", ""}} }, false},
		{"jaccl missing peer device", func(l *RankLaunch) { l.Devices = [][]string{{"", ""}, {"rdma_en3", ""}} }, false},
		{"ring", func(l *RankLaunch) { l.Backend = "ring" }, true},
		{"ring missing a rank", func(l *RankLaunch) { l.Backend = "ring"; l.RankIPs = l.RankIPs[:1] }, false},
		{"ring address invalid", func(l *RankLaunch) { l.Backend = "ring"; l.RankIPs = []string{"10.77.0.1", "peer"} }, false},
		{"leading stage", func(l *RankLaunch) { l.Rank, l.Stage = 0, 1 }, true},
		{"stage outside the split", func(l *RankLaunch) { l.Stage = 2 }, false},
		{"no round control", func(l *RankLaunch) { l.Control = "" }, false},
		{"no request slots", func(l *RankLaunch) { l.Parallel = 0 }, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			launch := testRankLaunch("jaccl")
			tt.change(&launch)
			if err := launch.validate(); (err == nil) != tt.ok {
				t.Fatalf("validate error = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

func TestRankEnvJACCL(t *testing.T) {
	env, err := testRankLaunch("jaccl").rankEnv(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if env["MLX_RANK"] != "1" || env["MLX_JACCL_COORDINATOR"] != "10.77.0.1:47631" || env["OLLAMA_NUM_PARALLEL"] != "4" {
		t.Fatalf("env = %v", env)
	}
	if _, ok := env["NCCL_SOCKET_IFNAME"]; ok {
		t.Fatal("jaccl rank received NCCL settings")
	}
	if env["MLX_METAL_FAST_SYNCH"] != "1" {
		t.Fatalf("jaccl rank without the fast Metal fence: env = %v", env)
	}
	data, err := os.ReadFile(env["MLX_IBV_DEVICES"])
	if err != nil {
		t.Fatal(err)
	}
	var matrix [][]*string
	if err := json.Unmarshal(data, &matrix); err != nil {
		t.Fatal(err)
	}
	if len(matrix) != 2 || matrix[0][0] != nil || matrix[1][1] != nil ||
		*matrix[0][1] != "rdma_en2" || *matrix[1][0] != "rdma_en3" {
		t.Fatalf("device file = %s", data)
	}
}

func TestRankEnvNCCL(t *testing.T) {
	env, err := testRankLaunch("nccl").rankEnv(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if env["NCCL_HOST_IP"] != "10.77.0.1" || env["NCCL_PORT"] != "47631" || env["NCCL_SOCKET_IFNAME"] != "en2" {
		t.Fatalf("env = %v", env)
	}
	if _, ok := env["MLX_IBV_DEVICES"]; ok {
		t.Fatal("nccl rank received a JACCL device file")
	}
	if _, ok := env["MLX_METAL_FAST_SYNCH"]; ok {
		t.Fatal("nccl rank received a Metal setting")
	}
}

func TestRankEnvRing(t *testing.T) {
	env, err := testRankLaunch("ring").rankEnv(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(env["MLX_HOSTFILE"])
	if err != nil {
		t.Fatal(err)
	}
	var hosts [][]string
	if err := json.Unmarshal(data, &hosts); err != nil {
		t.Fatal(err)
	}
	if env["MLX_RANK"] != "1" || len(hosts) != 2 ||
		hosts[0][0] != "10.77.0.1:47631" || hosts[1][0] != "10.77.0.2:47631" {
		t.Fatalf("env = %v, hostfile = %s", env, data)
	}
}

// A cluster rank's runner takes its manifest from a private file, not a model
// name from a registry it may not have, and learns its place in the split.
func TestRankLaunchRunnerArgs(t *testing.T) {
	launch := testRankLaunch("jaccl")
	cmd := exec.Command("ollama", "runner", "--model", "gemma4:31b", "--port", "1")
	p, err := launch.configure(cmd, 40000)
	if err != nil {
		t.Fatal(err)
	}
	defer p.exited()
	for _, want := range [][]string{
		{"--distributed", "jaccl"},
		{"--split-control", "10.77.0.1:47632"},
		{"--split-stage", "0"},
		{"--model-digest", launch.Digest},
		{"--port", "40000"},
		{"--parent-pipe"},
	} {
		i := slices.Index(cmd.Args, want[0])
		if i < 0 || !slices.Equal(cmd.Args[i:min(i+len(want), len(cmd.Args))], want) {
			t.Errorf("runner args %q lack %q", cmd.Args, want)
		}
	}
	if slices.Contains(cmd.Args, "--model") {
		t.Errorf("runner args %q name a model", cmd.Args)
	}
	i := slices.Index(cmd.Args, "--manifest-file")
	if i < 0 || i+1 == len(cmd.Args) {
		t.Fatalf("runner args %q name no manifest file", cmd.Args)
	}
	if data, err := os.ReadFile(cmd.Args[i+1]); err != nil || !bytes.Equal(data, launch.Manifest) {
		t.Errorf("manifest file holds %q, %v; want the launch's manifest", data, err)
	}
	if cmd.Stdin != nil {
		t.Error("the runner's stdin is not left for its stop pipe")
	}
}

// A rank loads only the manifest its primary named.
func TestReadManifestChecksTheDigest(t *testing.T) {
	digest := func(data string) string { return fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(data))) }
	valid := `{"schemaVersion":2,"layers":[]}`
	oversized := valid + strings.Repeat(" ", 16<<20+1-len(valid))
	for _, tt := range []struct {
		name, data, digest, wantErr string
	}{
		{name: "the named manifest", data: valid, digest: digest(valid)},
		{name: "another manifest", data: valid, digest: digest("{}"), wantErr: "size or digest mismatch"},
		{name: "over the size limit", data: oversized, digest: digest(oversized), wantErr: "size or digest mismatch"},
		{name: "not a manifest", data: "{", digest: digest("{"), wantErr: "parse model manifest"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			source, err := readManifest(strings.NewReader(tt.data), tt.digest)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got %v, want an error containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil || source == nil {
				t.Fatalf("got %v, %v; want the manifest", source, err)
			}
		})
	}
}
