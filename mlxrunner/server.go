package mlxrunner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/sample"
)

func Execute(args []string) error {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))

	var (
		modelName      string
		port           int
		contextHint    int
		parentPipe     bool
		backend        string
		kind           string
		control        string
		stage          int
		manifestFile   string
		manifestDigest string
		parentWatchFD  int
	)

	flagSet := flag.NewFlagSet("mlxrunner", flag.ExitOnError)
	flagSet.StringVar(&modelName, "model", "", "Model name")
	flagSet.IntVar(&port, "port", 0, "Port to listen on")
	flagSet.IntVar(&contextHint, "ctx-size", 0, "Context size for automatic parallelism estimation")
	flagSet.BoolVar(&parentPipe, "parent-pipe", false, "Stop when the parent closes stdin")
	flagSet.StringVar(&backend, "distributed", "", "Run one rank of a split with this MLX distributed backend (nccl, jaccl, ring)")
	flagSet.StringVar(&kind, "split", string(splitLayer), "How the split cuts the model: layer or tensor")
	flagSet.StringVar(&control, "split-control", "", "Address the split's leader sends its rounds from")
	flagSet.IntVar(&stage, "split-stage", -1, "This rank's place in the split's layer order, when it differs from its backend rank")
	flagSet.StringVar(&manifestFile, "manifest-file", "", "Load the model from this verified manifest file")
	flagSet.StringVar(&manifestDigest, "model-digest", "", "SHA-256 digest of the manifest file")
	flagSet.IntVar(&parentWatchFD, "parent-watch-fd", -1, "Internal parent-lifetime pipe")
	_ = flagSet.Bool("verbose", false, "Enable debug logging")
	flagSet.Parse(args)

	if parentWatchFD >= 0 {
		if err := watchParent(parentWatchFD); err != nil {
			return err
		}
	}
	switch backend {
	case "", "nccl", "jaccl", "ring":
	default:
		return fmt.Errorf("unsupported distributed backend %q", backend)
	}
	var source *manifest.Manifest
	if manifestFile != "" {
		if modelName != "" || manifestDigest == "" {
			return errors.New("manifest-file requires model-digest and no model name")
		}
		f, err := os.Open(manifestFile)
		if err != nil {
			return err
		}
		source, err = readManifest(f, manifestDigest)
		f.Close()
		if err != nil {
			return err
		}
	} else if manifestDigest != "" {
		return errors.New("model-digest requires manifest-file")
	}

	runnerCtx, cancelRunner := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancelRunner()
	if parentPipe {
		slog.Debug("watching MLX runner parent pipe")
		go func() {
			_, err := io.Copy(io.Discard, os.Stdin)
			slog.Debug("MLX runner parent pipe closed", "error", err)
			cancelRunner()
		}()
	}

	if err := run(runnerCtx, modelName, source, port, contextHint, backend, kind, control, stage); err != nil {
		return err
	}
	slog.Info("MLX runner stopped")
	return finishProcess()
}

func run(runnerCtx context.Context, modelName string, source *manifest.Manifest, port, contextHint int, backend, kind, control string, stage int) error {
	var group *mlx.DistributedGroup
	var controlListener net.Listener
	worker, err := mlxthread.Start("mlxrunner", func() error {
		if err := mlx.CheckInit(); err != nil {
			return fmt.Errorf("MLX not available: %w", err)
		}

		if mlx.GPUIsAvailable() {
			if mlx.CUDAIsAvailable() {
				if err := mlx.CheckCUDADeviceSupport(); err != nil {
					return fmt.Errorf("MLX CUDA initialization failed: %w", err)
				}
			}
			mlx.SetDefaultDeviceGPU()
			slog.Info("MLX engine initialized", "MLX version", mlx.Version(), "device", "gpu")
		} else {
			slog.Info("MLX engine initialized", "MLX version", mlx.Version(), "device", "cpu")
		}

		if backend != "" {
			if !mlx.GPUIsAvailable() {
				return errors.New("a split requires a GPU")
			}
			if k := splitKind(kind); k != splitLayer && k != splitTensor {
				return fmt.Errorf("unknown split %q", kind)
			}
			var err error
			if group, err = mlx.InitDistributed(backend); err != nil {
				return err
			}
			if stage >= 0 {
				if err := group.Renumber(stage); err != nil {
					return err
				}
			}
			slog.Info("MLX distributed group initialized", "backend", backend, "rank", group.Rank(), "size", group.Size())
			if control == "" {
				return errors.New("a split requires --split-control")
			}
			if group.Rank() == group.Size()-1 {
				if controlListener, err = listenControl(control); err != nil {
					return fmt.Errorf("listen for split ranks: %w", err)
				}
			}
		}

		return nil
	})
	if err != nil {
		return err
	}
	defer worker.Stop(context.Background(), func() {
		if group != nil {
			// Finish the collectives still queued, which every rank queued alike.
			mlx.DefaultStream().Synchronize()
		}
		group.Close()
		// MLX requires stream cleanup on the owning thread before it exits.
		slog.Debug("clearing MLX streams")
		mlx.ClearStreams()
		mlx.ClearCache()
	})

	runner := Runner{
		parallelContext: contextHint,
		parallel:        int(envconfig.NumParallel()),
		Requests:        make(chan queuedRequest),
		mlxThread:       worker,
		distributed:     group,
		splitKind:       splitKind(kind),
	}

	if err := worker.Do(runnerCtx, func() error {
		if source != nil {
			return runner.LoadManifest(source)
		}
		return runner.Load(modelName)
	}); err != nil {
		return err
	}
	defer worker.Do(context.Background(), func() error { runner.Close(); return nil })
	if group != nil {
		if err := runner.connectControl(controlListener, control); err != nil {
			return err
		}
		defer runner.control.close()
	}

	readMemory := func() (uint64, error) {
		return uint64(mlx.ActiveMemory() + mlx.CacheMemory()), nil
	}
	initialMemory, err := mlxthread.Call(context.Background(), worker, readMemory)
	if err != nil {
		return err
	}
	memoryCache := newStatusMemoryCache(
		runnerCtx,
		initialMemory,
		time.Now(),
		statusMemoryRefreshWait,
		func() (uint64, error) {
			return mlxthread.Call(runnerCtx, worker, readMemory)
		},
	)

	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/score", runner.leaderOnly(runner.scoreHandler))
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		resp := statusResponse{
			Status:        0,
			Progress:      100,
			ContextLength: runner.contextLength,
			Memory:        memoryCache.Memory(),
		}
		if em, ok := runner.Model.(interface{ EmbeddingDimensions() []int }); ok {
			resp.EmbeddingDimensions = em.EmbeddingDimensions()
		}
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			slog.Error("Failed to encode response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
			return
		}
	})

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case "POST":
			fallthrough
		case "GET":
			if err := json.NewEncoder(w).Encode(map[string]any{
				"Success": true,
			}); err != nil {
				slog.Error("Failed to encode response", "error", err)
				http.Error(w, "Internal Server Error", http.StatusInternalServerError)
				return
			}
		case "DELETE":
			// TODO: cleanup model and cache
		}
	})

	admission := make(chan struct{}, runner.parallel+int(envconfig.MaxQueue()))
	mux.HandleFunc("POST /v1/completions", runner.leaderOnly(func(w http.ResponseWriter, r *http.Request) {
		if runner.Sampler == nil {
			http.Error(w, "this model does not support text generation", http.StatusBadRequest)
			return
		}
		select {
		case admission <- struct{}{}:
			defer func() { <-admission }()
		default:
			http.Error(w, "runner queue is full", http.StatusServiceUnavailable)
			return
		}
		request := request{Responses: make(chan CompletionResponse, 8)}

		if err := json.NewDecoder(r.Body).Decode(&request.CompletionRequest); err != nil {
			slog.Error("Failed to decode request", "error", err)
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}

		request.SamplerOpts = samplerOptions(request.CompletionRequest)

		if err := runner.Prepare(&request); err != nil {
			var statusErr api.StatusError
			if errors.As(err, &statusErr) {
				http.Error(w, statusErr.ErrorMessage, statusErr.StatusCode)
			} else {
				http.Error(w, err.Error(), http.StatusBadRequest)
			}
			return
		}

		var cancel context.CancelFunc
		request.Ctx, cancel = context.WithCancel(r.Context())
		defer cancel()

		select {
		case <-r.Context().Done():
			// Never queued, so the runner will not close the grammar.
			request.Grammar.close()
			return
		case runner.Requests <- request:
		}

		w.Header().Set("Content-Type", "application/jsonl")
		w.WriteHeader(http.StatusOK)
		enc := json.NewEncoder(w)
		for {
			select {
			case <-r.Context().Done():
				return
			case response, ok := <-request.Responses:
				if !ok {
					return
				}

				if err := enc.Encode(response); err != nil {
					slog.Error("Failed to encode response", "error", err)
					return
				}

				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
			}
		}
	}))

	mux.HandleFunc("POST /v1/tokenize", func(w http.ResponseWriter, r *http.Request) {
		if runner.Tokenizer == nil {
			http.Error(w, "this model does not support text tokenization", http.StatusBadRequest)
			return
		}
		var b bytes.Buffer
		if _, err := io.Copy(&b, r.Body); err != nil {
			slog.Error("Failed to read request body", "error", err)
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}

		tokens := runner.Tokenizer.Encode(b.String(), runner.Tokenizer.AddBOS())

		if err := json.NewEncoder(w).Encode(tokens); err != nil {
			slog.Error("Failed to encode response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
			return
		}
	})

	mux.HandleFunc("POST /v1/detokenize", func(w http.ResponseWriter, r *http.Request) {
		if runner.Tokenizer == nil {
			http.Error(w, "this model does not support text tokenization", http.StatusBadRequest)
			return
		}
		var tokens []int32
		if err := json.NewDecoder(r.Body).Decode(&tokens); err != nil {
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}
		if err := json.NewEncoder(w).Encode(runner.Tokenizer.Decode(tokens)); err != nil {
			slog.Error("Failed to encode response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
		}
	})

	mux.HandleFunc("POST /v1/embeddings", runner.leaderOnly(runner.handleEmbed))
	mux.HandleFunc("POST /v1/audio/speech", runner.unsplitOnly(runner.speechHandler))

	for source, target := range map[string]string{
		"GET /health":      "/v1/status",
		"POST /load":       "/v1/models",
		"POST /completion": "/v1/completions",
	} {
		mux.Handle(source, http.RedirectHandler(target, http.StatusPermanentRedirect))
	}

	// This runner owns scheduling, so its local process stop ends the round
	// stream. A split follower instead runs until its leader ends that stream
	// and passes nil for the local stop channel.
	stop := runnerCtx.Done()
	if runner.follows() {
		stop = nil
	}
	return runner.Run(context.WithoutCancel(runnerCtx), stop, "127.0.0.1", strconv.Itoa(port), http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		recorder := &statusRecorder{ResponseWriter: w, code: http.StatusOK}
		t := time.Now()
		mux.ServeHTTP(recorder, r)

		var level slog.Level
		switch {
		case recorder.code >= 500:
			level = slog.LevelError
		case recorder.code >= 400:
			level = slog.LevelWarn
		case recorder.code >= 300:
			return
		}

		slog.Log(r.Context(), level, "ServeHTTP", "method", r.Method, "path", r.URL.Path, "took", time.Since(t), "status", recorder.Status())
	}))
}

// samplerOptions is how a completion samples.
func samplerOptions(request CompletionRequest) sample.Options {
	return sample.Options{
		Temperature:      request.Options.Temperature,
		TopP:             request.Options.TopP,
		MinP:             request.Options.MinP,
		TopK:             request.Options.TopK,
		RepeatLastN:      request.Options.RepeatLastN,
		RepeatPenalty:    request.Options.RepeatPenalty,
		PresencePenalty:  request.Options.PresencePenalty,
		FrequencyPenalty: request.Options.FrequencyPenalty,
		Seed:             request.Options.Seed,
		UseSeed:          request.Options.Seed >= 0,
		Logprobs:         request.Logprobs,
		TopLogprobs:      request.TopLogprobs,
	}
}

type statusRecorder struct {
	http.ResponseWriter
	code int
}

func (w *statusRecorder) WriteHeader(code int) {
	w.code = code
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusRecorder) Status() string {
	return strconv.Itoa(w.code) + " " + http.StatusText(w.code)
}

// Unwrap lets net/http's ResponseController reach deadlines and other controls.
func (w *statusRecorder) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *statusRecorder) FlushError() error {
	return http.NewResponseController(w.ResponseWriter).Flush()
}

func (w *statusRecorder) Flush() { _ = w.FlushError() }
