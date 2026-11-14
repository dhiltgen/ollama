package mlxrunner

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
)

// statusRunner serves a runner's status with memory bytes in use.
func statusRunner(t *testing.T, memory uint64) *Client {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(statusResponse{Memory: memory})
	}))
	t.Cleanup(srv.Close)
	return &Client{done: make(chan struct{}), port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client()}
}

// The server charges each GPU with VRAMByGPU, so a split's ranks count only on
// the GPUs they run on, as each reports.
func TestVRAMByGPUCountsEachRankOnItsGPU(t *testing.T) {
	gpu0, gpu1, idle := ml.DeviceID{ID: "0", Library: "CUDA"}, ml.DeviceID{ID: "1", Library: "CUDA"}, ml.DeviceID{ID: "2", Library: "CUDA"}
	follower := statusRunner(t, 30<<30)
	follower.gpu = &gpu0
	c := statusRunner(t, 40<<30)
	c.gpu, c.followers = &gpu1, []*Client{follower}
	for id, want := range map[ml.DeviceID]uint64{gpu0: 30 << 30, gpu1: 40 << 30, idle: 0} {
		if got := c.VRAMByGPU(id); got != want {
			t.Errorf("VRAMByGPU(%s) = %d, want %d", id.ID, got, want)
		}
	}
	if total, _ := c.MemorySize(); total != 70<<30 {
		t.Errorf("MemorySize = %d, want the ranks' sum %d", total, uint64(70<<30))
	}

	// A rank whose process has exited holds nothing; the others still do.
	follower.rank = &rank{index: 0, size: 2}
	close(follower.done)
	for id, want := range map[ml.DeviceID]uint64{gpu0: 0, gpu1: 40 << 30} {
		if got := c.VRAMByGPU(id); got != want {
			t.Errorf("VRAMByGPU(%s) after its rank exited = %d, want %d", id.ID, got, want)
		}
	}
}

// startScript runs script as a stand-in runner process, with dir as $1. The
// process ends with the test.
func startScript(t *testing.T, dir, script string) *Client {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), "sh", "-c", script, "sh", dir)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	c := &Client{done: make(chan struct{}), cmd: cmd, stdin: stdin}
	go func() {
		_ = cmd.Wait()
		close(c.done)
	}()
	t.Cleanup(func() { <-c.done })
	return c
}

// awaitFiles waits for the scripts in dir to create names, once their traps are set.
func awaitFiles(t *testing.T, dir string, names ...string) {
	for _, name := range names {
		for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(10 * time.Millisecond) {
			if _, err := os.Stat(filepath.Join(dir, name)); err == nil {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("the %s script never started", name)
			}
		}
	}
}

// split links leader and followers into one split, ranked in that order.
func split(leader *Client, followers ...*Client) {
	size := len(followers) + 1
	for i, f := range followers {
		f.rank = &rank{index: i, size: size}
	}
	leader.rank = &rank{index: size - 1, size: size}
	leader.followers = followers
}

// A rank that exits unasked takes the others down well within the grace
// period: they would wait on it inside a collective forever, and once any rank
// is gone no rank can leave its collectives.
func TestSplitStopsWhenARankExits(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs a POSIX shell")
	}
	for _, exits := range []string{"leader", "follower"} {
		t.Run(exits, func(t *testing.T) {
			dir := t.TempDir()
			stays := `touch "$1/started"; while :; do sleep 0.05; done`
			quits := `sleep 0.2; exit 1`
			leader, follower := startScript(t, dir, stays), startScript(t, dir, quits)
			if exits == "leader" {
				leader, follower = startScript(t, dir, quits), startScript(t, dir, stays)
			}
			awaitFiles(t, dir, "started")
			split(leader, follower)
			leader.watch()
			for _, r := range []*Client{leader, follower} {
				select {
				case <-r.done:
				case <-time.After(splitStopGrace / 2):
					t.Fatal("a rank outlived the one that exited")
				}
			}
		})
	}
}

// A peer's hold on its rank ends when the rank starts stopping, not when its
// killed process is reaped, which takes seconds for a CUDA process.
func TestStoppingClosesBeforeTheProcessIsReaped(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs sleep")
	}
	cmd := exec.Command("sleep", "60")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	c := &Client{done: make(chan struct{}), stopping: make(chan struct{}), cmd: cmd}
	closed := make(chan struct{})
	go func() {
		c.Close()
		close(closed)
	}()
	select {
	case <-c.Stopping():
	case <-time.After(5 * time.Second):
		t.Fatal("Stopping did not close when Close began")
	}
	select {
	case <-closed:
		t.Fatal("Close returned before the process was reaped")
	default:
	}
	_ = cmd.Wait()
	close(c.done)
	<-closed
}

// Close stops a split's leader first, which ends the other ranks' round
// stream, so every rank exits on its own outside any collective instead of
// being killed inside one.
func TestSplitCloseStopsTheLeaderFirst(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs a POSIX shell")
	}
	dir := t.TempDir()
	leader := startScript(t, dir, `touch "$1/leader"; cat > /dev/null; touch "$1/stopped"`)
	follower := startScript(t, dir, `touch "$1/follower"; while [ ! -e "$1/stopped" ]; do sleep 0.05; done`)
	split(leader, follower)
	awaitFiles(t, dir, "leader", "follower")

	cmds := map[string]*exec.Cmd{"leader": leader.cmd, "follower": follower.cmd}
	began := time.Now()
	leader.Close()
	if took := time.Since(began); took >= splitStopGrace {
		t.Fatalf("Close waited out the grace period: %s", took)
	}
	for name, cmd := range cmds {
		if !cmd.ProcessState.Success() {
			t.Errorf("the %s did not exit on its own: %s", name, cmd.ProcessState)
		}
	}
}

// A leader that does not stop within the grace period is killed, and so is
// every other rank.
func TestSplitCloseKillsAHungLeader(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs a POSIX shell")
	}
	grace := splitStopGrace
	splitStopGrace = 300 * time.Millisecond
	t.Cleanup(func() { splitStopGrace = grace })
	dir := t.TempDir()
	hung := `touch "$1/$$"; while :; do sleep 0.05; done`
	leader, follower := startScript(t, dir, hung), startScript(t, dir, hung)
	split(leader, follower)
	for deadline := time.Now().Add(5 * time.Second); len(mustReadDir(t, dir)) < 2; time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the hung scripts never started")
		}
	}

	began := time.Now()
	leader.Close()
	if took := time.Since(began); took < splitStopGrace || took > splitStopGrace+5*time.Second {
		t.Fatalf("Close took %s, want the %s grace period and then the kill", took, splitStopGrace)
	}
	for name, r := range map[string]*Client{"leader": leader, "follower": follower} {
		if !r.HasExited() {
			t.Errorf("the %s is still running", name)
		}
	}
}

func mustReadDir(t *testing.T, dir string) []os.DirEntry {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	return entries
}

func TestSetRunnerDeviceExposesOnlyItsGPU(t *testing.T) {
	cuda := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, FilterID: "1"}
	cmd := exec.Command("runner")
	cmd.Env = []string{"PATH=/bin", "CUDA_VISIBLE_DEVICES=0,1"}
	setRunnerDevice(cmd, []ml.DeviceInfo{cuda})
	if want := []string{"PATH=/bin", "CUDA_VISIBLE_DEVICES=1"}; !slices.Equal(cmd.Env, want) {
		t.Errorf("CUDA env = %q, want %q", cmd.Env, want)
	}

	metal := ml.DeviceInfo{
		DeviceID:           ml.DeviceID{ID: "0", Library: "Metal"},
		RunnerEnvOverrides: map[string]string{"GGML_METAL_TENSOR_DISABLE": "1"},
	}
	for _, gpus := range [][]ml.DeviceInfo{nil, {metal}} {
		cmd.Env = []string{"PATH=/bin"}
		setRunnerDevice(cmd, gpus)
		if !slices.Equal(cmd.Env, []string{"PATH=/bin"}) {
			t.Errorf("env with %v = %q, want it unchanged", gpus, cmd.Env)
		}
	}
}

// A tensor split's ranks run without CUDA graphs unless the environment says
// otherwise; a layer split's keep them.
func TestRankEnvTurnsGraphsOffForTensorRanks(t *testing.T) {
	for _, tt := range []struct {
		kind splitKind
		set  string
		want string
	}{{splitTensor, "", "0"}, {splitLayer, "", ""}, {splitTensor, "1", ""}} {
		t.Run(fmt.Sprint(tt.kind, " ", tt.set), func(t *testing.T) {
			t.Setenv("MLX_USE_CUDA_GRAPHS", tt.set)
			if tt.set == "" {
				os.Unsetenv("MLX_USE_CUDA_GRAPHS")
			}
			if got := (&rank{size: 2, kind: tt.kind}).env()["MLX_USE_CUDA_GRAPHS"]; got != tt.want {
				t.Errorf("MLX_USE_CUDA_GRAPHS = %q, want %q", got, tt.want)
			}
		})
	}
}

// An unsplit runner takes the roomiest GPU on its backend, which may hold a
// model the first GPU has no room for.
func TestUnsplitRunnerTakesTheRoomiestGPU(t *testing.T) {
	gpu := func(id, library string, room uint64) ml.DeviceInfo {
		return ml.DeviceInfo{DeviceID: ml.DeviceID{ID: id, Library: library}, FreeMemory: room}
	}
	for _, tt := range []struct {
		gpus []ml.DeviceInfo
		want string
	}{
		{[]ml.DeviceInfo{gpu("a", "CUDA", 5), gpu("b", "CUDA", 100), gpu("c", "CUDA", 100)}, "b"},
		{[]ml.DeviceInfo{gpu("a", "CUDA", 50), gpu("b", "ROCm", 100)}, "a"},
		{[]ml.DeviceInfo{gpu("a", "Metal", 50)}, "a"},
	} {
		if got := roomiest(tt.gpus, gpuRoom); got.ID != tt.want {
			t.Errorf("roomiest(%v) = %s, want %s", tt.gpus, got.ID, tt.want)
		}
	}
}

// splitTestSource is a manifest of config and tensors of the given sizes.
func splitTestSource(t *testing.T, config string, tensors map[string]int64) *manifest.Manifest {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layer, err := manifest.NewLayer(strings.NewReader(config), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "config.json"
	source := &manifest.Manifest{Layers: []manifest.Layer{layer}}
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for name := range tensors {
			if !yield(name) {
				return
			}
		}
	}) {
		source.Layers = append(source.Layers, manifest.Layer{Name: name, MediaType: manifest.MediaTypeImageTensor, Size: tensors[name]})
	}
	return source
}

func gpuIDs(gpus []ml.DeviceInfo) []string {
	var out []string
	for _, g := range gpus {
		out = append(out, g.ID)
	}
	return out
}

func roomyGPU(id string, room uint64) ml.DeviceInfo {
	return ml.DeviceInfo{DeviceID: ml.DeviceID{ID: id, Library: "CUDA"}, FreeMemory: room}
}

func gpuRoom(g ml.DeviceInfo) uint64 { return g.FreeMemory }

func TestFitSplitUsesFewestRoomiestGPUs(t *testing.T) {
	// 40 bytes of layers plus 4 on every rank: two ranks need 24 each, four
	// need 14.
	tensors := map[string]int64{"model.embed_tokens.weight": 4}
	for i := range 4 {
		tensors[fmt.Sprintf("model.layers.%d.w", i)] = 10
	}
	source := splitTestSource(t, `{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":4}`, tensors)
	for _, tt := range []struct {
		name   string
		gpus   []ml.DeviceInfo
		spread bool
		want   []string
		why    string
	}{
		{"two fit", []ml.DeviceInfo{roomyGPU("a", 20), roomyGPU("b", 30), roomyGPU("c", 25), roomyGPU("d", 15)}, false, []string{"b", "c"}, ""},
		{"needs four", []ml.DeviceInfo{roomyGPU("a", 20), roomyGPU("b", 15), roomyGPU("c", 23), roomyGPU("d", 14)}, false, []string{"c", "a", "b", "d"}, ""},
		{"spread uses all", []ml.DeviceInfo{roomyGPU("a", 30), roomyGPU("b", 30), roomyGPU("c", 30)}, true, []string{"a", "b", "c"}, ""},
		{"does not fit", []ml.DeviceInfo{roomyGPU("a", 30), roomyGPU("b", 10)}, false, nil, "a layer split across 2 GPUs needs 24 B on a GPU with room for 10 B"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, _, err := fitSplit(source, tt.gpus, gpuRoom, tt.spread)
			var why string
			if err != nil {
				why = err.Error()
			}
			if fmt.Sprint(gpuIDs(got)) != fmt.Sprint(tt.want) || why != tt.why {
				t.Errorf("fitSplit = %v, %q; want %v, %q", gpuIDs(got), why, tt.want, tt.why)
			}
		})
	}
}

// A split is a tensor split where one fits and a layer split where only that
// fits or the model cannot be cut that many ways. A tensor rank keeps half of each layer
// and of the head plus the whole embedding (1800 bytes with the layer it
// cuts); a layer rank keeps two layers plus the embedding or the head (1200).
// Three ranks cannot share the heads.
func TestFitSplitPrefersATensorSplitThatFits(t *testing.T) {
	tensors := map[string]int64{"model.embed_tokens.weight": 400, "lm_head.weight": 400}
	for i := range 4 {
		tensors[fmt.Sprintf("model.layers.%d.w", i)] = 400
	}
	source := splitTestSource(t, `{"architectures":["Qwen3_5MoeForCausalLM"],"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":16,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":8,"linear_value_head_dim":8,"vocab_size":1024}`, tensors)
	gpus := func(n int, room uint64) []ml.DeviceInfo {
		var out []ml.DeviceInfo
		for i := range n {
			out = append(out, roomyGPU(fmt.Sprint(i), room))
		}
		return out
	}
	for _, tt := range []struct {
		name   string
		gpus   []ml.DeviceInfo
		spread bool
		want   int
		kind   splitKind
	}{
		{"tensor fits", gpus(2, 2000), false, 2, splitTensor},
		{"only a layer split fits", gpus(2, 1700), false, 2, splitLayer},
		{"three ranks cannot share the heads", gpus(3, 1700), true, 3, splitLayer},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, kind, err := fitSplit(source, tt.gpus, gpuRoom, tt.spread)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != tt.want || kind != tt.kind {
				t.Errorf("fitSplit = %d GPUs, %q split; want %d, %q", len(got), kind, tt.want, tt.kind)
			}
		})
	}
}
