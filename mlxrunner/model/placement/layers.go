// Package placement plans how a model splits across ranks: runs of decoder
// layers for a layer split, or every layer cut into shares for a tensor split.
// It reads only the manifest, so the scheduler sizes a split with the same
// plan every rank later loads.
package placement

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/manifest"
)

// layerSplits maps the architectures whose models call model.Split's
// hooks in their layer loop to whether they also load the token embedding,
// media encoders and output head only on the ranks that use them: they embed
// with model.Split.Input and build their head only where the split leads.
var layerSplits = map[string]bool{}

// RegisterLayerSplit lets arch run as a layer split. placesIO says its model
// loads the embedding, media encoders and output head only where a split uses
// them.
func RegisterLayerSplit(arch string, placesIO bool) {
	if _, ok := layerSplits[arch]; ok {
		panic("placement: " + arch + " registered twice")
	}
	layerSplits[arch] = placesIO
}

// tensorSplits maps the architectures whose models can also run as a tensor
// split (every rank runs every layer on its share of the layer's heads and
// channels, and the ranks sum their partial outputs) to their check that a
// config cuts into a number of shares.
var tensorSplits = map[string]func(config []byte, ranks int) error{}

// RegisterTensorSplit lets arch run as a tensor split. divides returns why a
// model's config cannot be cut into ranks shares, so New plans a layer split
// before any rank loads. It must not touch MLX: the server plans too.
func RegisterTensorSplit(arch string, divides func(config []byte, ranks int) error) {
	if _, ok := tensorSplits[arch]; ok {
		panic("placement: " + arch + " registered twice")
	}
	tensorSplits[arch] = divides
}

// visitSplits maps the architectures whose decoder walks a visit plan, where
// one physical layer may run several times, to the plan read from the config
// alone. visitCaches is each such model's cache slots per visit.
var (
	visitSplits = map[string]func(config []byte) ([]int, error){}
	visitCaches = map[string]int{}
)

// RegisterVisitSplit lets arch run as a layer split whose decoder walks visits:
// ranks own runs of visits and load the union of the layers their visits run, so
// a looped layer's weights load once on a rank however many times it runs.
// visits returns the physical layer each visit runs, in walk order, from the
// config bytes; caches is the model's cache slots per visit.
func RegisterVisitSplit(arch string, placesIO bool, visits func(config []byte) ([]int, error), caches int) {
	RegisterLayerSplit(arch, placesIO)
	if _, ok := visitSplits[arch]; ok {
		panic("placement: " + arch + " registered twice")
	}
	visitSplits[arch] = visits
	visitCaches[arch] = caches
}

// embedStems name the token embedding; mediaStems the media encoders whose
// features the decoder's input carries; headStems the output head.
var (
	embedStems = []string{"embed_tokens", "backbone.embeddings", "llm.embed"}
	mediaStems = []string{"vision_tower", "visual", "embed_vision", "audio_tower", "embed_audio"}
	headStems  = []string{"lm_head", "llm.unembed"}
	// headOrMTPStems adds the tensors a tensor split's ranks keep whole only
	// where one of them samples or drafts.
	headOrMTPStems = []string{"mtp", "lm_head", "llm.unembed"}
)

// containers are the prefixes checkpoints nest a language model under.
var containers = []string{"", "model.", "model.llm.", "language_model.", "language_model.model.", "model.language_model.", "model.language_model.model."}

// Plan places contiguous runs of decoder layers on ranks, in rank order.
type Plan struct {
	// Ends[r] is one past the last layer rank r runs; rank r starts where
	// rank r-1 ends. For a model that walks visits, Ends and every visit
	// index count visits, not layers.
	Ends []int
	// IO places the token embedding and media encoders on the first rank,
	// which embeds, and the output head on the last, which samples.
	// LeaderEmbeds keeps the embedding on the last rank too, for a tied head
	// or a draft that embeds; LeaderEncodes keeps the media encoders there
	// for a model's own draft head, which reads media features.
	IO, LeaderEmbeds, LeaderEncodes bool
	// Tensor runs every layer on every rank, each on its share of the
	// layer's heads and channels. Every rank's end is then the layer count.
	Tensor bool
	// ShareHead gives every rank of a tensor split a vocabulary share of the
	// output head, whose logits the ranks gather, and every rank then drafts
	// on its share of the draft. Otherwise the leader keeps the head and the
	// draft whole and drafts alone.
	ShareHead bool
	// TensorDeclined is why a requested tensor split became a layer split.
	TensorDeclined error
	// Visits is the physical layer each decoder visit runs, in walk order,
	// nil when each layer runs once. A rank then loads the union of the
	// layers its visits run, however many times each runs.
	Visits []int
	// CachesPerVisit is the model's cache slots per visit; a model's cache i
	// belongs to visit i/CachesPerVisit.
	CachesPerVisit int

	// tied is whether the output head projects through the token embedding.
	tied bool
}

// Range returns the layers [start, end) that rank runs; for a model that walks
// visits, the visits.
func (p Plan) Range(rank int) (start, end int) {
	if rank > 0 && !p.Tensor {
		start = p.Ends[rank-1]
	}
	return start, p.Ends[rank]
}

// WantsTensor reports whether rank loads name: its own decoder layers, a
// separate draft model's weights on the last rank, or on every rank where
// every rank drafts, and every other weight everywhere.
func (p Plan) WantsTensor(rank int, name string) bool {
	last := len(p.Ends) - 1
	if isDraft(name) {
		return rank == last || p.ShareHead
	}
	if p.Tensor {
		// Without a shared head only the leader samples and drafts.
		return rank == last || p.ShareHead || !hasAnyStem(name, headOrMTPStems)
	}
	if p.IO && hasAnyStem(name, embedStems) {
		return rank == 0 || (rank == last && p.LeaderEmbeds)
	}
	if p.IO && hasAnyStem(name, mediaStems) {
		return rank == 0 || (rank == last && p.LeaderEncodes)
	}
	// The last rank samples and drafts; the others size draft rounds from the
	// shape it shares.
	if p.IO && (hasAnyStem(name, headStems) || hasStem(name, "mtp")) {
		return rank == last
	}
	index, ok := layerIndex(name)
	if !ok {
		return true
	}
	start, end := p.Range(rank)
	if p.Visits != nil {
		return slices.Contains(p.Visits[start:end], index)
	}
	return index >= start && index < end
}

// RankBytes returns the tensor bytes rank keeps from source. A tensor split
// rank keeps its share of each layer, and with a shared head its share of the
// head and of the draft's layers; otherwise the leader keeps both whole. A
// head tied to the embedding is cut from it, so every rank keeps that share
// besides the whole embedding. While it loads, a tensor split rank also holds
// the whole tensors of one cut at a time, a layer or a head it keeps only a
// share of, so the largest of those counts too. Shares count as equal, though
// a channel cut in kernel blocks can leave a rank one block over its share.
func (p Plan) RankBytes(source *manifest.Manifest, rank int) uint64 {
	var bytes, cutting uint64
	ranks := uint64(len(p.Ends))
	whole := map[int]uint64{}
	for _, tensor := range source.TensorLayers() {
		if !p.WantsTensor(rank, tensor.Name) {
			continue
		}
		size := uint64(tensor.Size)
		index, layer := layerIndex(tensor.Name)
		if p.Tensor && layer {
			whole[index] += size
		}
		switch {
		case !p.Tensor:
		case layer, p.ShareHead && isDraftLayer(tensor.Name):
			size /= ranks
		case p.ShareHead && hasAnyStem(tensor.Name, headStems):
			cutting = max(cutting, size)
			size /= ranks
		case p.ShareHead && p.tied && hasAnyStem(tensor.Name, embedStems):
			size += size / ranks
		}
		bytes += size
	}
	for _, b := range whole {
		cutting = max(cutting, b)
	}
	return bytes + cutting
}

type config struct {
	Architectures     []string `json:"architectures"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	TieWordEmbeddings bool     `json:"tie_word_embeddings"`
	PerLayerInput     int      `json:"hidden_size_per_layer_input"`
	VocabSize         int      `json:"vocab_size"`
	TextConfig        struct {
		NumHiddenLayers   int  `json:"num_hidden_layers"`
		NumKVSharedLayers int  `json:"num_kv_shared_layers"`
		TieWordEmbeddings bool `json:"tie_word_embeddings"`
		// PerLayerInput is set when every layer reads the embedding
		// (Gemma 4's per-layer inputs).
		PerLayerInput int `json:"hidden_size_per_layer_input"`
		VocabSize     int `json:"vocab_size"`
	} `json:"text_config"`
	LLMConfig struct {
		NumHiddenLayers int `json:"num_hidden_layers"`
	} `json:"llm_config"`
}

// New places source's decoder layers on size ranks, balancing their weight
// bytes; an architecture that walks visits balances each visit by the bytes of
// the layer it runs. Weights outside the decoder layers load on every rank, so
// they do not move the split. With tensor, every rank runs every layer instead
// where the architecture supports it and its config cuts size ways.
func New(source *manifest.Manifest, size int, tensor bool) (Plan, error) {
	data, err := source.ReadConfig("config.json")
	if err != nil {
		return Plan{}, err
	}
	var cfg config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Plan{}, err
	}
	var placesIO, splittable bool
	if len(cfg.Architectures) == 1 {
		placesIO, splittable = layerSplits[cfg.Architectures[0]]
	}
	if !splittable {
		return Plan{}, fmt.Errorf("architecture %v does not support splits", cfg.Architectures)
	}
	if cfg.TextConfig.NumKVSharedLayers > 0 {
		return Plan{}, errors.New("a model whose layers reuse other layers' KV caches cannot be split")
	}
	count := cfg.TextConfig.NumHiddenLayers
	if count == 0 {
		count = cfg.LLMConfig.NumHiddenLayers
	}
	if count == 0 {
		count = cfg.NumHiddenLayers
	}
	var visits []int
	if walk := visitSplits[cfg.Architectures[0]]; walk != nil {
		visits, err = walk(data)
		if err != nil {
			return Plan{}, err
		}
		if len(visits) == 0 || slices.Min(visits) < 0 || slices.Max(visits) >= count {
			return Plan{}, fmt.Errorf("architecture %s visit plan runs layers [0,%d), got %v", cfg.Architectures[0], count, visits)
		}
	}
	tensors := source.TensorLayers()
	has := func(match func(string) bool) bool {
		return slices.ContainsFunc(tensors, func(l manifest.Layer) bool { return match(l.Name) })
	}
	// Models without an output-head tensor project through the embedding,
	// whatever the config says.
	tied := cfg.TieWordEmbeddings || cfg.TextConfig.TieWordEmbeddings || !has(func(name string) bool { return hasAnyStem(name, headStems) })
	var declined error
	divides := tensorSplits[cfg.Architectures[0]]
	if divides == nil && tensor {
		declined = fmt.Errorf("architecture %s has no tensor split", cfg.Architectures[0])
	}
	if divides != nil && tensor {
		if declined = divides(data, size); declined == nil {
			ends := make([]int, size)
			for r := range ends {
				ends[r] = count
			}
			vocab := cmp.Or(cfg.TextConfig.VocabSize, cfg.VocabSize)
			return Plan{Ends: ends, Tensor: true, ShareHead: vocab > 0 && vocab%size == 0, tied: tied}, nil
		}
	}
	bytes, err := layerBytes(source, count)
	if err != nil {
		return Plan{}, err
	}
	// A visit plan balances each visit by the bytes of the physical layer it
	// runs; the admission a rank's share must fit counts each layer once,
	// which WantsTensor answers from the union of its visits.
	if visits != nil {
		visitBytes := make([]int64, len(visits))
		for i, layer := range visits {
			visitBytes[i] = bytes[layer]
		}
		bytes = visitBytes
	}
	ends, err := balance(bytes, size)
	if err != nil {
		return Plan{}, err
	}
	plan := Plan{Ends: ends, IO: placesIO && cfg.PerLayerInput == 0 && cfg.TextConfig.PerLayerInput == 0, TensorDeclined: declined, Visits: visits, CachesPerVisit: cmp.Or(visitCaches[cfg.Architectures[0]], 1), tied: tied}
	if plan.IO {
		ownDraft := has(func(name string) bool { return hasStem(name, "mtp") })
		plan.LeaderEmbeds = tied || ownDraft || has(isDraft)
		plan.LeaderEncodes = ownDraft
	}
	return plan, nil
}

// layerIndex returns the decoder layer a tensor belongs to.
func layerIndex(name string) (int, bool) {
	for _, container := range containers {
		for _, layers := range []string{"layers.", "backbone.layers."} {
			tail, ok := strings.CutPrefix(name, container+layers)
			if !ok {
				continue
			}
			indexText, _, ok := strings.Cut(tail, ".")
			if !ok || indexText == "" || strings.TrimLeft(indexText, "0123456789") != "" {
				return 0, false
			}
			index, err := strconv.Atoi(indexText)
			return index, err == nil
		}
	}
	return 0, false
}

// isDraft reports whether a tensor belongs to a separate draft model.
func isDraft(name string) bool {
	return hasStem(name, "draft")
}

// isDraftLayer reports whether a tensor belongs to a layer of a separate draft,
// at any depth under its prefix, or of the model's own draft head.
func isDraftLayer(name string) bool {
	return (isDraft(name) && strings.Contains(name, ".layers.")) || hasStem(name, "mtp.layers")
}

func hasAnyStem(name string, stems []string) bool {
	return slices.ContainsFunc(stems, func(stem string) bool { return hasStem(name, stem) })
}

// hasStem reports whether a tensor sits under stem in a language model's
// container.
func hasStem(name, stem string) bool {
	for _, container := range containers {
		if strings.HasPrefix(name, container+stem+".") {
			return true
		}
	}
	return false
}

// layerBytes sums each of count decoder layers' tensor blobs.
func layerBytes(source *manifest.Manifest, count int) ([]int64, error) {
	tensors := source.TensorLayers()
	// Every layer needs a tensor, which bounds the config's count before it
	// sizes anything.
	if count < 2 || count > len(tensors) {
		return nil, fmt.Errorf("cannot split %d decoder layers across %d tensors", count, len(tensors))
	}
	bytes := make([]int64, count)
	for _, tensor := range tensors {
		index, ok := layerIndex(tensor.Name)
		if !ok {
			continue
		}
		if index < 0 || index >= count || tensor.Size < 0 {
			return nil, fmt.Errorf("decoder tensor %s is outside the config's %d layers", tensor.Name, count)
		}
		bytes[index] += tensor.Size
	}
	for index, size := range bytes {
		if size == 0 {
			return nil, fmt.Errorf("decoder layer %d has no weights", index)
		}
	}
	return bytes, nil
}

// balance splits layers into size contiguous runs, minimizing the largest
// run's bytes: that run bounds the memory every rank must have. It returns
// each run's end.
func balance(bytes []int64, size int) ([]int, error) {
	count := len(bytes)
	if size < 2 || count < size {
		return nil, fmt.Errorf("cannot split %d layers across %d ranks", count, size)
	}
	prefix := make([]int64, count+1)
	for i, b := range bytes {
		prefix[i+1] = prefix[i] + b
	}
	// worst[k][i] is the smallest achievable largest run when the first i
	// layers go to k ranks; cut[k][i] is where the k-th run then starts.
	worst := make([][]int64, size+1)
	cut := make([][]int, size+1)
	for k := range worst {
		worst[k] = make([]int64, count+1)
		cut[k] = make([]int, count+1)
		for i := range worst[k] {
			worst[k][i] = -1
		}
	}
	worst[0][0] = 0
	for k := 1; k <= size; k++ {
		for i := k; i <= count; i++ {
			for j := k - 1; j < i; j++ {
				if worst[k-1][j] < 0 {
					continue
				}
				run := max(worst[k-1][j], prefix[i]-prefix[j])
				if worst[k][i] < 0 || run < worst[k][i] {
					worst[k][i], cut[k][i] = run, j
				}
			}
		}
	}
	ends := make([]int, size)
	end := count
	for k := size; k > 0; k-- {
		ends[k-1] = end
		end = cut[k][end]
	}
	return ends, nil
}
