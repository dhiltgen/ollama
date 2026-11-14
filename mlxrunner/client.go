package mlxrunner

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/types/model"
)

// Client wraps an MLX runner subprocess to implement llm.LlamaServer for LLM models.
type Client struct {
	port                int
	modelName           string
	contextLength       atomic.Int64
	softContextLength   int // recommended limit to avoid poor performance
	numCtxAuto          bool
	memory              atomic.Uint64
	embeddingDimensions atomic.Value // []int
	done                chan struct{}
	doneErr             error // valid after done is closed
	stopping            chan struct{}
	stopOnce            sync.Once
	client              *http.Client
	status              *llm.StatusWriter
	mu                  sync.Mutex
	cmd                 *exec.Cmd
	stdin               io.WriteCloser
	closed              bool

	// rank is this runner's place in a split across GPUs; nil when it
	// runs the whole model.
	rank *rank
	// followers are the split's other ranks, held by its leader's client,
	// which serves the model.
	followers []*Client
	// gpu is the one GPU this runner computes on; nil when it uses none.
	gpu *ml.DeviceID
	// launch is this runner's rank of a split across private-link peers.
	launch *RankLaunch
}

var runnerShutdownTimeout = 5 * time.Second

var ErrRuntimeUnavailable = errors.New("MLX runtime is not available")

// ErrDoesNotFit marks a whole model refused because this device's GPUs cannot
// hold it, even split across them.
var ErrDoesNotFit = errors.New("model does not fit")

// doesNotFit keeps the load's own message and matches ErrDoesNotFit.
type doesNotFit struct{ error }

func (doesNotFit) Is(target error) bool { return target == ErrDoesNotFit }

// NewClient prepares a new MLX runner client for LLM models.
// The subprocess is not started until Load() is called.
func NewClient(modelName string, softContextLength int, numCtxAuto bool) (*Client, error) {
	if err := CheckRuntime(); err != nil {
		return nil, err
	}

	c := &Client{
		modelName:         modelName,
		softContextLength: softContextLength,
		numCtxAuto:        numCtxAuto,
		done:              make(chan struct{}),
		stopping:          make(chan struct{}),
		client:            http.DefaultClient,
	}

	modelManifest, err := manifest.ParseNamedManifest(model.ParseName(modelName))
	if err != nil {
		return nil, err
	}
	var tensorBytes int64
	for _, layer := range modelManifest.TensorLayers() {
		tensorBytes += layer.Size
	}
	c.memory.Store(uint64(tensorBytes))

	return c, nil
}

// CheckRuntime reports whether an MLX dynamic library was loaded successfully.
func CheckRuntime() error {
	if _, err := mlx.LoadedLibraryPath(); err != nil {
		return fmt.Errorf("%w: %v", ErrRuntimeUnavailable, err)
	}
	return nil
}

// WaitUntilRunning waits for the subprocess to be ready.
func (c *Client) WaitUntilRunning(ctx context.Context) error {
	if len(c.followers) > 0 {
		return c.waitSplit(ctx)
	}
	return c.waitUntilRunning(ctx)
}

func (c *Client) waitUntilRunning(ctx context.Context) error {
	timeout := time.After(envconfig.LoadTimeout())
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-c.done:
			if msg := c.status.LastError(); msg != "" {
				return fmt.Errorf("mlx runner failed: %s (exit: %v)", msg, c.doneErr)
			}
			return fmt.Errorf("mlx runner exited unexpectedly: %w", c.doneErr)
		case <-timeout:
			if msg := c.status.LastError(); msg != "" {
				return fmt.Errorf("timeout waiting for mlx runner: %s", msg)
			}
			return errors.New("timeout waiting for mlx runner to start")
		case <-ticker.C:
			if err := c.Ping(ctx); err == nil {
				slog.Info("mlx runner is ready", "port", c.port)
				return nil
			}
		}
	}
}

type CompletionRequest struct {
	Prompt       string
	Media        []llm.MediaData
	Format       json.RawMessage
	Options      api.Options
	Logprobs     bool
	TopLogprobs  int
	JSONDocument bool
}

type CompletionResponse struct {
	Content    string
	Done       bool
	DoneReason int

	PromptEvalCount       int
	PromptEvalCachedCount *int
	PromptEvalDuration    time.Duration
	EvalCount             int
	EvalDuration          time.Duration

	Logprobs []llm.Logprob

	Error *api.StatusError
}

// Close asks the subprocess to stop, with a deadline for unresponsive runners.
func (c *Client) Close() error {
	c.markStopping()
	if len(c.followers) > 0 || c.leadsCluster() {
		// Mark the split closing before its ranks exit, which would read as a crash.
		c.mu.Lock()
		c.closed = true
		c.mu.Unlock()
		// A rank killed inside a collective can leave its GPU spinning after it
		// exits. The leader stops at a round boundary once its control pipe
		// closes, and the others, which ignore their own pipes, exit once it
		// ends their round stream; ranks still running when the grace period
		// ends are killed. Once any rank has exited no collective can finish,
		// so the rest are killed at once.
		if !c.HasExited() && c.closeControl() {
			deadline := time.Now().Add(splitStopGrace)
			c.awaitExit(deadline)
			for _, follower := range c.followers {
				follower.awaitExit(deadline)
			}
		}
		for _, follower := range c.followers {
			follower.kill()
			follower.Close()
		}
		c.kill()
	} else if c.launch != nil {
		// A peer's following rank ignores its control pipe; it ends with its
		// leader's round stream, or now when its own daemon closes it.
		c.kill()
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	c.closed = true
	if c.cmd != nil && c.cmd.Process != nil {
		slog.Info("stopping mlx runner subprocess", "pid", c.cmd.Process.Pid)
		// EOF is a portable stop signal, including for Windows processes with
		// no console. It also notifies the runner when its parent exits.
		if c.stdin != nil {
			c.stdin.Close()
			c.stdin = nil
		}
		select {
		case <-c.done:
		case <-time.After(runnerShutdownTimeout):
			slog.Warn("mlx runner did not stop before deadline", "pid", c.cmd.Process.Pid)
			c.cmd.Process.Kill()
		}
		<-c.done
		c.cmd = nil
	}
	return nil
}

// splitStopGrace bounds how long a split's ranks get to stop on their own. The
// leader stops after its current round, well under a second even for a
// prefill chunk; only a hung leader waits it out.
var splitStopGrace = 5 * time.Second

// closeControl closes a started runner's control pipe, which asks it to stop,
// and reports whether it had one.
func (c *Client) closeControl() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.stdin == nil {
		return false
	}
	c.stdin.Close()
	c.stdin = nil
	return true
}

// kill ends a started runner process that has not exited.
func (c *Client) kill() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd == nil || c.cmd.Process == nil {
		return
	}
	select {
	case <-c.done:
	default:
		_ = c.cmd.Process.Kill()
	}
}

// awaitExit waits until deadline for a started runner process to exit.
func (c *Client) awaitExit(deadline time.Time) {
	c.mu.Lock()
	started := c.cmd != nil
	c.mu.Unlock()
	if !started {
		return
	}
	select {
	case <-c.done:
	case <-time.After(time.Until(deadline)):
	}
}

// requestGrammar returns the structural tag the runner decodes under: the
// API's format as a json_schema tag, behind the free thinking the response
// begins with when there is any.
func requestGrammar(req llm.CompletionRequest) json.RawMessage {
	if req.JSONDocument {
		return nil
	}
	schema := req.Format
	switch string(schema) {
	case ``, `null`, `""`:
		return nil
	case `"json"`:
		// The API documents "json" as producing a JSON object.
		schema = json.RawMessage(`{"type":"object"}`)
	}
	format := `{"type":"json_schema","json_schema":` + string(schema) + `}`
	if frames := req.FormatFrames; frames != nil {
		var elements []string
		if frames.ThinkingClose != "" {
			excludes := make([]string, len(frames.ThinkingExcludes))
			for i, marker := range frames.ThinkingExcludes {
				excludes[i] = jsonString(marker)
			}
			body := `{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]}`
			close := grammarLiteral(frames.ThinkingClose)
			if frames.ThinkingOpen == "" {
				elements = append(elements, body, close)
			} else {
				thought := grammarSequence(grammarLiteral(frames.ThinkingOpen), body, close)
				elements = append(elements, `{"type":"optional","content":`+thought+`}`)
			}
		}
		format = grammarSequence(append(elements, grammarLiteral(frames.ContentOpen), format)...)
	} else if len(req.ThinkingClose) > 0 {
		excludes := make([]string, len(req.ThinkingClose))
		closings := make([]string, len(req.ThinkingClose))
		for i, closing := range req.ThinkingClose {
			excludes[i] = jsonString(closing)
			closings[i] = `{"type":"const_string","value":` + excludes[i] + `}`
		}
		closing := closings[0]
		if len(closings) > 1 {
			closing = `{"type":"or","elements":[` + strings.Join(closings, ",") + `]}`
		}
		// The tail is optional so EOS stays legal mid-thinking.
		format = `{"type":"sequence","elements":[{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]},` +
			`{"type":"optional","content":{"type":"sequence","elements":[` + closing + `,` + format + `]}}]}`
	}
	return json.RawMessage(`{"type":"structural_tag","format":` + format + `}`)
}

func grammarLiteral(text string) string {
	return `{"type":"const_string","value":` + jsonString(text) + `}`
}

func grammarSequence(elements ...string) string {
	return `{"type":"sequence","elements":[` + strings.Join(elements, ",") + `]}`
}

// jsonString quotes s without escaping the HTML characters tags carry.
func jsonString(s string) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(s)
	return strings.TrimSuffix(b.String(), "\n")
}

// Completion implements llm.LlamaServer.
func (c *Client) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	creq := CompletionRequest{
		Prompt:       req.Prompt,
		Media:        req.Media,
		Format:       requestGrammar(req),
		Logprobs:     req.Logprobs,
		TopLogprobs:  req.TopLogprobs,
		JSONDocument: req.JSONDocument,
	}
	if req.Options != nil {
		creq.Options = *req.Options
	}

	body, err := json.Marshal(creq)
	if err != nil {
		return err
	}

	httpURL := fmt.Sprintf("http://127.0.0.1:%d/completion", c.port)
	httpReq, err := http.NewRequestWithContext(ctx, "POST", httpURL, strings.NewReader(string(body)))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(httpReq)
	if err != nil {
		if errMsg := c.status.LastError(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: strings.TrimSpace(string(respBody))}
	}

	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		var raw CompletionResponse
		if err := json.Unmarshal(scanner.Bytes(), &raw); err != nil {
			slog.Debug("mlx response parse error", "error", err, "line", string(scanner.Bytes()))
			continue
		}

		if raw.Error != nil {
			return *raw.Error
		}

		cresp := llm.CompletionResponse{
			Content:               raw.Content,
			Done:                  raw.Done,
			DoneReason:            llm.DoneReason(raw.DoneReason),
			PromptEvalCount:       raw.PromptEvalCount,
			PromptEvalCachedCount: raw.PromptEvalCachedCount,
			PromptEvalDuration:    raw.PromptEvalDuration,
			EvalCount:             raw.EvalCount,
			EvalDuration:          raw.EvalDuration,
			Logprobs:              raw.Logprobs,
		}

		fn(cresp)
		if cresp.Done {
			return nil
		}
	}

	if err := scanner.Err(); err != nil {
		if errMsg := c.status.LastError(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	return nil
}

func (c *Client) Chat(ctx context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
	return errors.New("MLX runner does not support native llama-server chat")
}

func (c *Client) ApplyChatTemplate(ctx context.Context, req llm.ChatRequest) (string, error) {
	return "", errors.New("MLX runner does not support native llama-server chat templates")
}

func (c *Client) ContextLength() int {
	return int(c.contextLength.Load())
}

func (c *Client) reportedContextLength(modelContextLength int) int {
	if c.softContextLength > 0 && (modelContextLength == 0 || c.softContextLength < modelContextLength) {
		return c.softContextLength
	}
	return modelContextLength
}

func (c *Client) parallelContextHint() int {
	// The VRAM-tier default is a soft limit. Only an explicitly configured
	// context should reduce the per-slot memory projection.
	if c.numCtxAuto {
		return 0
	}
	return c.softContextLength
}

// Detokenize implements llm.LlamaServer.
func (c *Client) Detokenize(ctx context.Context, tokens []int) (string, error) {
	ids32 := make([]int32, len(tokens))
	for i, t := range tokens {
		ids32[i] = int32(t)
	}
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(ids32); err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, "POST",
		fmt.Sprintf("http://127.0.0.1:%d/v1/detokenize", c.port), &buf)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return "", api.StatusError{
			StatusCode:   resp.StatusCode,
			ErrorMessage: strings.TrimSpace(string(body)),
		}
	}

	var s string
	if err := json.NewDecoder(resp.Body).Decode(&s); err != nil {
		return "", err
	}
	return s, nil
}

func (c *Client) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	wire := embedWireRequest{Content: input}
	for _, blob := range media {
		wire.Media = append(wire.Media, base64.StdEncoding.EncodeToString(blob))
	}

	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(wire); err != nil {
		return nil, 0, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST",
		fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", c.port), &buf)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, 0, api.StatusError{
			StatusCode:   resp.StatusCode,
			ErrorMessage: strings.TrimSpace(string(body)),
		}
	}

	var er embedWireResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		return nil, 0, err
	}
	return er.Embedding, er.PromptEvalCount, nil
}

// GetDeviceInfos implements llm.LlamaServer.
func (c *Client) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	return nil
}

// GetPort implements llm.LlamaServer.
func (c *Client) GetPort() int {
	return c.port
}

// Stopping closes once the runner is being stopped or its process has exited.
// A CUDA process can take seconds to exit after it is killed.
func (c *Client) Stopping() <-chan struct{} { return c.stopping }

func (c *Client) markStopping() {
	c.stopOnce.Do(func() {
		if c.stopping != nil {
			close(c.stopping)
		}
	})
}

// HasExited implements llm.LlamaServer.
func (c *Client) HasExited() bool {
	for _, follower := range c.followers {
		if follower.HasExited() {
			return true
		}
	}
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// Load checks whether the model fits in GPU memory and starts the subprocess
// on the roomiest GPU, or one per GPU when the model fits only split across
// several, or OLLAMA_SCHED_SPREAD spreads it.
func (c *Client) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	if runnable := runnableGPUs(gpus); len(runnable) > 0 {
		gpus = runnable
	}
	if len(gpus) > 0 {
		modelSize := c.memory.Load()
		room := func(gpu ml.DeviceInfo) uint64 {
			available, _ := loadMemory(systemInfo, gpu, requireFull)
			return available
		}
		gpu := roomiest(gpus, room)
		available, overhead := loadMemory(systemInfo, gpu, requireFull)
		var splitErr error
		if c.launch == nil && (modelSize > available || envconfig.SchedSpread()) {
			split, kind, err := c.planSplit(gpus, room)
			if err != nil {
				slog.Info("not splitting model across GPUs", "model", c.modelName, "reason", err)
				splitErr = err
			} else if split != nil {
				return nil, c.loadSplit(split, kind)
			}
		}
		if modelSize > available {
			if requireFull {
				return nil, llm.ErrLoadRequiredFull
			}
			err := fmt.Errorf("model requires %s but only %s are available (after %s overhead)", format.HumanBytes2(modelSize), format.HumanBytes2(available), format.HumanBytes2(overhead))
			if splitErr != nil {
				err = fmt.Errorf("%w; it cannot be split across GPUs: %v", err, splitErr)
			}
			return nil, doesNotFit{err}
		}
		gpus = []ml.DeviceInfo{gpu}
	}
	return nil, c.start(gpus)
}

// runnableGPUs drops the CUDA GPUs this MLX build has no code for, which a
// runner refuses at start (mlx.CheckCUDADeviceSupport), so neither the GPU
// choice nor a split's ranks land on one. A GPU is kept when its compute
// capability is unknown or the build cannot be asked; the runner then decides.
func runnableGPUs(gpus []ml.DeviceInfo) []ml.DeviceInfo {
	if _, err := mlx.LoadedLibraryPath(); err != nil {
		return gpus
	}
	return slices.DeleteFunc(slices.Clone(gpus), func(gpu ml.DeviceInfo) bool {
		if gpu.Library != "CUDA" || gpu.ComputeMajor <= 0 {
			return false
		}
		supported, err := mlx.CUDACapabilitySupported(gpu.ComputeMajor, gpu.ComputeMinor)
		if err != nil {
			slog.Debug("cannot tell whether MLX supports a GPU", "gpu", gpu.ID, "compute", gpu.Compute(), "error", err)
			return false
		}
		if !supported {
			slog.Info("skipping a GPU this MLX build does not support", "gpu", gpu.ID, "description", gpu.Description, "compute", gpu.Compute())
		}
		return !supported
	})
}

// roomiest is the GPU with the most room on the first GPU's backend, the one
// the runner uses; the earliest wins a tie.
func roomiest(gpus []ml.DeviceInfo, room func(ml.DeviceInfo) uint64) ml.DeviceInfo {
	best := gpus[0]
	for _, gpu := range gpus[1:] {
		if gpu.Library == best.Library && room(gpu) > room(best) {
			best = gpu
		}
	}
	return best
}

// RankRoom is the most memory one rank of a split across peers could load
// into here. A rank runs on one GPU, so it is the room on the best GPU MLX
// runs on: free now, plus reclaimable, what held says loaded models occupy
// there and a rank's load would evict.
func RankRoom(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, held func(ml.DeviceID) uint64) (free, reclaimable uint64) {
	for _, gpu := range runnableGPUs(gpus) {
		if gpu.Library != "Metal" && gpu.Library != "CUDA" {
			continue
		}
		room, _ := loadMemory(systemInfo, gpu, true)
		var evictable uint64
		if held != nil {
			evictable = held(gpu.DeviceID)
		}
		if room+evictable > free+reclaimable {
			free, reclaimable = room, evictable
		}
	}
	return free, reclaimable
}

// loadMemory is the memory available to load a model on gpu after the
// backend's overhead.
func loadMemory(systemInfo ml.SystemInfo, gpu ml.DeviceInfo, requireFull bool) (available, overhead uint64) {
	available = gpu.FreeMemory
	if requireFull && gpu.Integrated && systemInfo.FreeMemory > 0 && systemInfo.FreeMemory < available {
		available = systemInfo.FreeMemory
	}
	overhead = gpu.MinimumMemory() + envconfig.GpuOverhead()
	if available > overhead {
		return available - overhead, overhead
	}
	return 0, overhead
}

// start launches the runner subprocess on gpus, which holds the one GPU it
// uses, if any.
func (c *Client) start(gpus []ml.DeviceInfo) error {
	if len(gpus) == 1 {
		c.gpu = &gpus[0].DeviceID
	}
	// Find a free port. Another process can take it before the runner binds it; the runner then
	// exits with an error, and the launcher should retry with a fresh port (not yet implemented).
	port := 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		if l, err := net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		port = rand.Intn(65535-49152) + 49152
	}
	c.port = port

	// Get the current executable path
	exe, err := os.Executable()
	if err != nil {
		return fmt.Errorf("unable to lookup executable path: %w", err)
	}
	if eval, err := filepath.EvalSymlinks(exe); err == nil {
		exe = eval
	}

	// Spawn subprocess: ollama runner --model <name> --port <port>
	cmd := exec.Command(exe, "runner", "--model", c.modelName, "--port", strconv.Itoa(port), "--ctx-size", strconv.Itoa(c.parallelContextHint()), "--parent-pipe")
	cmd.Env = os.Environ()
	setRunnerDevice(cmd, gpus)
	if c.rank != nil {
		cmd.Args = append(cmd.Args, "--distributed", "nccl", "--split", string(c.rank.kind), "--split-control", c.rank.control)
		for k, v := range c.rank.env() {
			setEnv(cmd, k, v)
		}
	}
	var rankProc *rankProcess
	if c.launch != nil {
		if rankProc, err = c.launch.configure(cmd, port); err != nil {
			return err
		}
	}
	started := false
	defer func() {
		if !started {
			rankProc.exited()
		}
	}()
	loadedLibraryPath, err := mlx.LoadedLibraryPath()
	if err != nil {
		return fmt.Errorf("unable to determine loaded MLX library path: %w", err)
	}

	// Keep Metal weights resident between requests until MLX fixes idle eviction.
	if runtime.GOOS == "darwin" {
		if _, ok := os.LookupEnv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"); !ok {
			setEnv(cmd, "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
		}
	}

	// Set library path environment variable for MLX libraries
	// Linux: LD_LIBRARY_PATH, Windows: PATH
	var libPathEnvVar string
	switch runtime.GOOS {
	case "linux":
		libPathEnvVar = "LD_LIBRARY_PATH"
	case "windows":
		libPathEnvVar = "PATH"
	}

	if libPathEnvVar != "" {
		libraryPaths := mlx.LibraryPathsForLoadedLibrary(loadedLibraryPath)
		pathEnvVal := libraryPathEnv(libraryPaths, os.Getenv(libPathEnvVar))

		found := false
		for i := range cmd.Env {
			envName := cmd.Env[i]
			if runtime.GOOS == "windows" {
				envName = strings.ToUpper(envName)
			}
			if strings.HasPrefix(envName, libPathEnvVar+"=") {
				cmd.Env[i] = libPathEnvVar + "=" + pathEnvVal
				found = true
				break
			}
		}
		if !found {
			cmd.Env = append(cmd.Env, libPathEnvVar+"="+pathEnvVal)
		}
		slog.Debug("mlx subprocess library path", libPathEnvVar, pathEnvVal)
	}

	// Point MLX's JIT compiler at our bundled CUDA runtime headers.
	// MLX resolves headers via $CUDA_PATH/include/*.h (and checks CUDA_HOME first).
	// Always use bundled headers to avoid version mismatches with any
	// system-installed CUDA toolkit.
	if cudaPath, ok := mlx.CUDAToolkitDirForLoadedLibrary(loadedLibraryPath); ok {
		setEnv(cmd, "CUDA_PATH", cudaPath)
		setEnv(cmd, "CUDA_HOME", cudaPath)
		slog.Debug("mlx subprocess CUDA headers", "CUDA_PATH", cudaPath)
	}

	status := llm.NewStatusWriter(os.Stderr)
	// os/exec serializes Write calls when shared, which keeps the status writer
	// from seeing concurrent stdout/stderr fragments.
	cmd.Stdout = status
	cmd.Stderr = status

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return errors.New("mlx runner client is closed")
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("create mlx runner control pipe: %w", err)
	}

	c.status = status
	slog.Info("starting mlx runner subprocess", "model", c.modelName, "port", c.port)
	if err := cmd.Start(); err != nil {
		stdin.Close()
		return fmt.Errorf("failed to start mlx runner: %w", err)
	}
	if err := llm.AddRunnerToJob(cmd.Process.Pid); err != nil {
		stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("assign mlx runner to runner job: %w", err)
	}
	started = true
	rankProc.started()
	c.cmd = cmd
	c.stdin = stdin

	// Reap subprocess when it exits
	go func() {
		c.doneErr = cmd.Wait()
		rankProc.exited()
		close(c.done)
		c.markStopping()
	}()

	return nil
}

// ModelPath implements llm.LlamaServer.
func (c *Client) ModelPath() string {
	return c.modelName
}

// Pid implements llm.LlamaServer.
func (c *Client) Pid() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd != nil && c.cmd.Process != nil {
		return c.cmd.Process.Pid
	}
	return -1
}

type statusResponse struct {
	Status        int
	Progress      int
	ContextLength int
	Memory        uint64

	// EmbeddingDimensions lists the model's trained matryoshka truncation
	// sizes, when it declares any.
	EmbeddingDimensions []int
}

// EmbeddingDimensions returns the runner's declared matryoshka set, cached
// from the last successful status response. Empty when the runner doesn't
// advertise one.
func (c *Client) EmbeddingDimensions() []int {
	if v := c.embeddingDimensions.Load(); v != nil {
		return v.([]int)
	}
	return nil
}

// Ping implements llm.LlamaServer.
func (c *Client) Ping(ctx context.Context) error {
	for _, follower := range c.followers {
		if follower.HasExited() {
			// The other ranks would wait on it forever.
			return fmt.Errorf("mlx runner rank %d exited", follower.rank.index)
		}
	}
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/status", c.port)
	req, err := http.NewRequestWithContext(ctx, "GET", reqURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health check failed: %d", resp.StatusCode)
	}

	var status statusResponse
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		return err
	}

	c.contextLength.Store(int64(c.reportedContextLength(status.ContextLength)))
	c.memory.Store(status.Memory)
	c.embeddingDimensions.Store(status.EmbeddingDimensions)

	return nil
}

// Tokenize implements llm.LlamaServer.
func (c *Client) Tokenize(ctx context.Context, content string) ([]int, error) {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/tokenize", c.port)
	req, err := http.NewRequestWithContext(ctx, "POST", reqURL, strings.NewReader(content))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "text/plain")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, err
		}
		return nil, api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: strings.TrimSpace(string(body))}
	}

	var tokens []int
	if err := json.NewDecoder(resp.Body).Decode(&tokens); err != nil {
		return nil, err
	}

	return tokens, nil
}

func (c *Client) currentMemory() uint64 {
	memory := c.ownMemory()
	for _, follower := range c.followers {
		memory += follower.ownMemory()
	}
	return memory
}

// ownMemory is this runner's memory, without a split's other ranks. A runner
// whose process has exited holds none, though the scheduler lists it until it
// expires.
func (c *Client) ownMemory() uint64 {
	select {
	case <-c.done:
		return 0
	default:
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	c.Ping(ctx) //nolint:errcheck
	return c.memory.Load()
}

// MemorySize implements llm.LlamaServer.
func (c *Client) MemorySize() (total, vram uint64) {
	mem := c.currentMemory()
	return mem, mem
}

// VRAMByGPU implements llm.LlamaServer: the memory of the runners, a split's
// ranks included, that compute on GPU id.
func (c *Client) VRAMByGPU(id ml.DeviceID) uint64 {
	if c.gpu == nil {
		return c.currentMemory()
	}
	var memory uint64
	for _, runner := range slices.Concat([]*Client{c}, c.followers) {
		if runner.gpu != nil && *runner.gpu == id {
			memory += runner.ownMemory()
		}
	}
	return memory
}

var _ llm.LlamaServer = (*Client)(nil)

// setRunnerDevice exposes only the CUDA GPU a runner uses. MLX computes on one
// device, and a runner that sees others can switch the thread's current device
// away from the one that owns its buffers.
func setRunnerDevice(cmd *exec.Cmd, gpus []ml.DeviceInfo) {
	if len(gpus) != 1 || gpus[0].Library != "CUDA" {
		return
	}
	for k, v := range ml.GetDevicesEnv(gpus) {
		setEnv(cmd, k, v)
	}
}

// setEnv sets or replaces an environment variable in cmd.Env.
func setEnv(cmd *exec.Cmd, key, value string) {
	entry := key + "=" + value
	prefix := strings.ToUpper(key + "=")
	for i, e := range cmd.Env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			cmd.Env[i] = entry
			return
		}
	}
	cmd.Env = append(cmd.Env, entry)
}

func libraryPathEnv(preferred []string, existing string) string {
	var paths []string
	seen := map[string]bool{}
	add := func(path string) {
		if path == "" {
			return
		}
		path = filepath.Clean(path)
		key := path
		if runtime.GOOS == "windows" {
			key = strings.ToUpper(key)
		}
		if !seen[key] {
			seen[key] = true
			paths = append(paths, path)
		}
	}

	for _, path := range preferred {
		add(path)
	}
	for _, path := range filepath.SplitList(existing) {
		add(path)
	}

	return strings.Join(paths, string(filepath.ListSeparator))
}
