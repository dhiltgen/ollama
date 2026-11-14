package mlxrunner

import (
	"context"
	"errors"
	"log/slog"
	"maps"
	"math"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// request is a short-lived struct that carries a completion request through
// a channel from the HTTP handler to the runner goroutine. The ctx field
// must travel with the request so that cancellation propagates across the
// channel boundary.
type request struct {
	CompletionRequest
	Responses chan CompletionResponse

	Ctx         context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	Tokens      []int32
	MediaItems  []mediaItem
	Layout      any // opaque PrepareMedia layout state, stamped on every batch
	SamplerOpts sample.Options
	Grammar     *grammarCompilation
	// constrained is whether a grammar constrains the output, judged on the
	// round's copy so every rank of a split admits it alike.
	constrained bool
}

func (r request) context() context.Context { return r.Ctx }

func (r request) reject(err error) {
	r.Grammar.close()
	if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		// An unadmitted request has no queued responses, so the production
		// buffer accepts this error without blocking scheduler teardown.
		select {
		case r.Responses <- CompletionResponse{Error: completionStatusError(err)}:
		default:
		}
	}
	close(r.Responses)
}

func completionStatusError(err error) *api.StatusError {
	var statusErr api.StatusError
	if !errors.As(err, &statusErr) {
		statusErr = api.StatusError{
			StatusCode:   http.StatusInternalServerError,
			ErrorMessage: err.Error(),
		}
	}
	return &statusErr
}

// An evaluation computes embeddings or decision scores from the supplied input without
// entering the token decode loop. Its callback runs on the MLX worker.
type evaluationRequest struct {
	ctx    context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	tokens []int32
	items  []mediaItem
	wire   *evaluationWire
	open   func(*batchSlot, []*prefixCache) (*evaluationState, error)
	done   chan error
}

func (r *evaluationRequest) reject(err error) { r.done <- err }

func (r *evaluationRequest) context() context.Context { return r.ctx }

type speechRequest struct {
	ctx   context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	input llm.SpeechRequest
	state model.SpeechState
	queue *audioQueue
	done  chan error
}

func (r *speechRequest) reject(err error) { r.done <- err }

func (r *speechRequest) context() context.Context { return r.ctx }

// All request types share admission and the same slot limit. Once admitted,
// the scheduler advances each type using its own model operations.
type queuedRequest interface {
	context() context.Context
	// reject releases a request that has not acquired a slot.
	reject(error)
}

type Runner struct {
	parallel         int
	parallelContext  int
	fullContextBytes int64 // Estimated per-client storage at the projected context size.
	Model            model.Model
	weights          *mlx.Scope
	Tokenizer        *tokenizer.Tokenizer
	Requests         chan queuedRequest
	Sampler          *sample.Sampler
	cache            *prefixCache
	contextLength    int
	// embedBudget is EmbedCapacityBudget once read, or 0.
	embedBudget atomic.Int64
	mlxThread   *mlxthread.Thread
	// distributed is this rank's MLX group when the model is split across
	// ranks; nil for a single-process runner.
	distributed *mlx.DistributedGroup
	// splitKind is how the server cut the split this rank belongs to.
	splitKind splitKind
	split     *model.Split
	// sharedHead is the model when every rank of its tensor split projects a
	// vocabulary share of the output head; nil otherwise.
	sharedHead model.SharedHead
	// splitHead is the leader's draft shape, which every rank of a split sizes
	// draft rounds from; zero when the model has no draft.
	splitHead draftShape
	// control carries a split's rounds from its leader to the other ranks.
	control *httpRounds
	// pipelinePrefill overlaps ranks' prefill chunks.
	pipelinePrefill bool
	// grammarEngine is the structured-output subsystem; nil when the grammar
	// library or vocabulary failed to load.
	grammarEngine *grammarEngine
	// spec is the speculative-decoding subsystem. Nil when the model ships no
	// draft head.
	spec             *speculation
	checkpoints      *runnerCheckpoints
	cacheLayout      cacheLayout
	restoreAllLayers bool

	// Last retention observation for new slots; accessed on the MLX worker.
	snapshotLimitBytes int64
}

func (r *Runner) Load(modelName string) error {
	root, err := model.Open(modelName)
	if err != nil {
		return err
	}
	return r.load(root)
}

// LoadManifest loads a model from a manifest this device has not registered,
// as a cluster rank does.
func (r *Runner) LoadManifest(source *manifest.Manifest) error {
	root, err := model.OpenManifest(source)
	if err != nil {
		return err
	}
	return r.load(root)
}

func (r *Runner) load(root *model.Root) error {
	weights, err := r.loadModel(root)
	if err != nil {
		return err
	}
	mlx.Eval(weights...)
	slog.Debug("weights loaded", "peak", mlx.PrettyBytes(mlx.PeakMemory()), "held", mlx.PrettyBytes(mlx.ActiveMemory()))
	mlx.ClearCache()
	r.weights = mlx.NewScope()
	r.weights.Attach(weights...)
	configureWiredMemory()
	r.configureParallelism()
	if r.cache != nil {
		r.checkpoints.open(r.cache)
	}
	return nil
}

func (r *Runner) loadModel(root *model.Root) (weights []*mlx.Array, err error) {
	weights = mlx.ScopedArrays(func() []*mlx.Array {
		m, e := model.New(root)
		if e != nil {
			err = e
			return nil
		}

		var skippedTensors []string
		if s, ok := m.(model.SkippedTensorsModel); ok {
			skippedTensors = s.SkippedTensorNames()
		}
		// A split rank loads only its own part of the model.
		var wantsTensor func(string) bool
		if r.distributed != nil {
			if wantsTensor, err = r.splitModel(m, root.Manifest); err != nil {
				return nil
			}
		}
		tensors, e := loadTensorsFromManifest(root, skippedTensors, wantsTensor)
		if e != nil {
			err = e
			return nil
		}

		// On Metal, materialize the loaded tensors with CPU reads before any
		// weight graph exists, so the weight eval never commits a command buffer
		// that waits on file data. CUDA loads read at dispatch and need no pre-pass.
		// A tensor split rank reads each layer as it cuts it, and the rest after.
		if mlx.MetalIsAvailable() && !r.split.Tensor() {
			mlx.Eval(slices.Collect(maps.Values(tensors))...)
		}

		// Assign weights to model (model-specific logic). Target and draft weights
		// must be loaded before the load scope ends so tensors from a combined
		// manifest are not discarded before the draft model can retain them.
		if err = m.LoadWeights(tensors); err != nil {
			return nil
		}
		if mlx.MetalIsAvailable() && r.split.Tensor() {
			mlx.Eval(slices.Collect(maps.Values(tensors))...)
		}

		var draftModel model.DraftModel
		draft, e := model.NewDraft(root, m)
		if errors.Is(e, model.ErrDraftUnsupported) {
			slog.Info("running without the draft", "reason", e)
			draft, e = nil, nil
		}
		if e != nil {
			err = e
			return nil
		}
		// Only a split's leader holds a separate draft's weights, unless every
		// rank drafts.
		if draft != nil && (r.split.Leads() || r.split.SharesHead()) {
			e := draft.LoadWeights(tensors)
			switch {
			case errors.Is(e, model.ErrDraftUnsupported):
				slog.Info("running without the draft", "reason", e)
				draft = nil
				if t, ok := m.(interface{ SetAuxHiddenLayers([]int) }); ok {
					t.SetAuxHiddenLayers(nil)
				}
			case e != nil:
				err = e
				return nil
			default:
				draftModel = draft
			}
		}
		if sd, ok := m.(model.SelfDraft); ok && draft == nil {
			// Inline draft head: already loaded with the target; nil if none shipped.
			draftModel = sd.SelfDraft()
		}
		if !r.split.Leads() && !r.split.SharesHead() {
			draftModel = nil
		}

		w := mlx.Collect(m)
		if draftModel != nil && draft != nil {
			draftArrays := mlx.Collect(draft)
			w = append(w, draftArrays...)
			if root.Draft != nil {
				slog.Info("Loaded draft model", "tensor_prefix", root.Draft.TensorPrefix, "config", root.Draft.Config, "arrays", len(draftArrays))
			} else {
				slog.Info("Loaded draft model", "arrays", len(draftArrays))
			}
		}

		r.Model = m
		if sh, ok := m.(model.SharedHead); ok && sh.HeadShared() {
			r.sharedHead = sh
			slog.Info("output head shared by vocabulary", "rank", r.distributed.Rank())
		}
		r.checkpoints = newRunnerCheckpoints(root.Manifest)
		if r.checkpoints != nil {
			r.checkpoints.layout = r.cacheLayout
		}
		mlx.EnableCompile()
		// Speech-only models have no tokenizer; models that also chat need
		// the text pipeline.
		if _, ok := m.(model.SpeechModel); ok && m.Tokenizer() == nil {
			return w
		}
		r.Tokenizer = m.Tokenizer()
		r.contextLength = m.MaxContextLength()
		// Decision and embedding models read hidden states directly. They do
		// not need a text sampler or a synthetic generation forward for grammar.
		if _, ok := m.(model.Scorer); ok {
			return w
		}
		if _, ok := m.(interface{ EmbeddingDim() int }); ok {
			return w
		}
		caches := r.split.Caches(m.NewCaches())
		draftCaches := newDraftCaches(draftModel)
		r.cache = newPrefixCache(slices.Concat(caches, draftCaches))
		r.Sampler = sample.New(r.contextLength)
		if r.split != nil {
			// The others follow the leader's draft rounds, which they size from
			// its draft's shape; only the leader holds the draft.
			r.splitHead = r.shareDraftShape(shapeOf(draftModel))
			r.spec = newSplitSpeculation(r, pipelineSlot, r.splitHead, draftModel, caches, draftCaches)
			if r.spec != nil && r.spec.lockstep {
				slog.Info("drafting in step with the leader", "rank", r.distributed.Rank())
			}
			// The look-ahead moves prefill snapshot offsets, which segment
			// recurrent kernels and key the prefix trie, so every rank uses the
			// leader's.
			r.cache.draftLookahead = int(r.distributed.BroadcastInts([]int32{int32(r.cache.draftLookahead)}, r.leader())[0])
			// A pipeline stage hands on only its hidden state, not the layers
			// a block draft taps. A tensor split has no stages: every rank
			// prefills each chunk at once. A visit plan has none either: its
			// hand-off carries several streams, not one hidden state.
			r.pipelinePrefill = !r.splitHead.block && !r.split.Tensor() && !r.split.Visits()
		} else {
			r.spec = newSpeculation(r, pipelineSlot, draftModel, caches, draftCaches)
		}
		// Only a split's leader holds the head and samples, so only it
		// constrains output.
		if r.split.Leads() {
			var capacity int
			if r.parallel <= 0 && mlx.MetalIsAvailable() {
				capacity = parallelContextLength(r.contextLength, r.parallelContext)
			}
			width, fullContextBytes := modelShapes(m, draftModel, capacity)
			r.fullContextBytes = fullContextBytes
			r.grammarEngine = newGrammarEngine(width, r.Tokenizer)
		}

		return w
	})
	return weights, err
}

func (r *Runner) Close() {
	r.checkpoints.close()
	r.checkpoints = nil
	r.cache.close()
	r.cache = nil
	if r.grammarEngine != nil {
		r.grammarEngine.close()
		r.grammarEngine = nil
	}
	r.weights.Close()
	r.weights = nil
}

// newDraftCaches returns nil when the model ships no draft.
func newDraftCaches(draft model.DraftModel) []cache.Cache {
	if draft == nil {
		return nil
	}
	return draft.NewCaches()
}

// modelShapes inspects the existing one-token load graph without evaluating it.
// Cache dimensions come from the same forward used for inference, including the
// drafter, at the projected context size.
func modelShapes(m model.Model, draft model.DraftModel, tokens int) (width int, fullContextBytes int64) {
	mlx.Scoped(func() {
		caches := m.NewCaches()
		var draftCaches []cache.Cache
		if tokens > 0 {
			draftCaches = newDraftCaches(draft)
		}
		defer func() {
			for _, c := range slices.Concat(caches, draftCaches) {
				if c != nil {
					c.Free()
				}
			}
		}()
		b := &batch.Batch{
			InputIDs:     mlx.FromValues([]int32{0}, 1, 1),
			SeqOffsets:   []int32{0},
			SeqQueryLens: []int32{1},
		}
		hidden, aux := m.Forward(b, cache.Layers(caches))
		var logits *mlx.Array
		if sh, ok := m.(model.SharedHead); ok && sh.HeadShared() {
			logits = sh.UnembedShared(hidden)
		} else {
			logits = m.Unembed(hidden)
		}
		width = logits.Dim(logits.NumDims() - 1)
		if tokens <= 0 {
			return
		}
		if len(draftCaches) > 0 {
			if aux == nil {
				return
			}
			b.Hidden = aux
			draft.Forward(b, cache.Layers(caches), cache.Layers(draftCaches))
		}
		checkpoints := (tokens + prefillSnapshotInterval - 1) / prefillSnapshotInterval
		for _, c := range caches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		if fullContextBytes == 0 {
			return
		}
		// Scoring keeps the target's hidden outputs and briefly holds both
		// sides of a growing concatenation. It does not run the drafter.
		hiddenBytes := int64(hidden.NumBytes())
		if hiddenBytes > (math.MaxInt64-fullContextBytes)/int64(tokens)/2 {
			fullContextBytes = 0
			return
		}
		scoreBytes := fullContextBytes + 2*hiddenBytes*int64(tokens)
		for _, c := range draftCaches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		fullContextBytes = max(fullContextBytes, scoreBytes)
	})
	return width, fullContextBytes
}

func configureWiredMemory() {
	if !mlx.GPUIsAvailable() {
		return
	}

	active := mlx.ActiveMemory()
	maxRecommended, err := mlx.MaxRecommendedWorkingSetSize()
	if err != nil {
		slog.Warn("Unable to query MLX recommended working set; using pageable memory", "error", err)
		return
	}

	limit := min(active, maxRecommended)
	previous, err := mlx.SetWiredLimit(limit)
	if err != nil {
		slog.Warn("Unable to configure MLX wired memory; using pageable memory",
			"active", mlx.PrettyBytes(active),
			"limit", mlx.PrettyBytes(limit),
			"error", err)
		return
	}

	if active > maxRecommended {
		slog.Warn("MLX model exceeds the recommended working set; performance may be degraded",
			"active", mlx.PrettyBytes(active),
			"recommended", mlx.PrettyBytes(maxRecommended))
	}
	// Limiting residency to the loaded model's active allocations avoids
	// reserving the remaining capacity for growing KV caches.
	slog.Debug("Configured MLX wired memory",
		"active", mlx.PrettyBytes(active),
		"limit", mlx.PrettyBytes(limit),
		"previous", mlx.PrettyBytes(previous))
}

// loadTensorsFromManifest loads tensor blobs into a flat map, excluding specified
// tensors, deduplicating by digest and remapping key suffixes.
//
// Uses a two-phase approach: first loads all raw tensors, then remaps
// .bias → _qbias with complete knowledge of which base names have .scale
// entries. This avoids a race condition where Go map iteration order could
// cause .bias to be processed before .scale within the same blob.
//
// skippedTensors are left out by name; wantsTensor, when set, declines whole
// tensor layers, as a rank of a layer split does for the others' layers.
func loadTensorsFromManifest(root *model.Root, skippedTensors []string, wantsTensor func(string) bool) (map[string]*mlx.Array, error) {
	skip := make(map[string]bool, len(skippedTensors))
	for _, name := range skippedTensors {
		skip[name] = true
	}
	skipped, skippedBytes := 0, 0
	// Phase 1: Load all tensors raw from all blobs
	rawTensors := make(map[string]*mlx.Array)
	seen := make(map[string]bool)
	for _, layer := range root.Manifest.TensorLayers() {
		if wantsTensor != nil && !wantsTensor(layer.Name) {
			continue
		}
		if seen[layer.Digest] {
			continue
		}
		seen[layer.Digest] = true
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return nil, err
		}
		for name, arr := range mlx.Load(blobPath) {
			// Native safetensors loads are lazy. Filter excluded arrays before
			// the Metal pre-pass materializes their payloads, including when a
			// blob also contains tensors needed by the target or draft model.
			if skip[name] {
				skipped++
				skippedBytes += arr.NumBytes()
				continue
			}
			rawTensors[name] = arr
		}
	}

	// Phase 2: Identify all base names that have .scale tensors and remap them
	scaleBaseNames := make(map[string]bool)
	allTensors := make(map[string]*mlx.Array, len(rawTensors))
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			baseName := strings.TrimSuffix(name, ".scale")
			allTensors[baseName+"_scale"] = arr
			scaleBaseNames[baseName] = true
		}
	}

	// Phase 3: Process remaining tensors with complete scale knowledge
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			continue // already handled
		}
		if strings.HasSuffix(name, ".bias") && !strings.HasSuffix(name, ".weight_qbias") {
			baseName := strings.TrimSuffix(name, ".bias")
			if scaleBaseNames[baseName] {
				allTensors[baseName+"_qbias"] = arr
			} else {
				allTensors[name] = arr
			}
		} else {
			allTensors[name] = arr
		}
	}

	slog.Info("Loaded tensors from manifest", "count", len(allTensors))
	if skipped > 0 {
		slog.Debug("Skipped tensors from manifest", "count", skipped, "bytes", skippedBytes)
	}
	return allTensors, nil
}

func (r *Runner) Run(ctx context.Context, stop <-chan struct{}, host, port string, mux http.Handler) error {
	// A process stop is a scheduler input, not an asynchronous cancellation of
	// the current forward. Once the scheduler accepts it at a round boundary,
	// errgroup cancels HTTP handlers and the rest of runner teardown together.
	g, ctx := errgroup.WithContext(ctx)
	var handlers sync.RWMutex // keeps model state alive until admitted handlers finish
	server := &http.Server{
		Addr: net.JoinHostPort(host, port),
		Handler: http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			handlers.RLock()
			defer handlers.RUnlock()
			if ctx.Err() != nil {
				http.Error(w, "runner is shutting down", http.StatusServiceUnavailable)
				return
			}
			mux.ServeHTTP(w, req)
		}),
		BaseContext: func(net.Listener) context.Context { return ctx },
	}

	g.Go(func() error {
		// The runner ends with its scheduler, which a split's other ranks end
		// once their leader's rounds do; its server would keep it alive.
		if err := r.runBatchRequests(ctx, stop); err != nil {
			return err
		}
		return context.Canceled
	})

	g.Go(func() error {
		slog.Info("Starting HTTP server", "host", host, "port", port)
		err := server.ListenAndServe()
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	})
	g.Go(func() error {
		<-ctx.Done()
		slog.Info("stopping MLX runner")
		// Cancel stalled body reads as well as inference. Close alone does not
		// wait for handlers; preparation can still hold model/grammar state.
		err := server.Close()
		handlers.Lock()
		defer handlers.Unlock()
		slog.Debug("MLX request handlers stopped")
		return err
	})
	err := g.Wait()
	if errors.Is(err, context.Canceled) {
		return nil
	}
	return err
}
