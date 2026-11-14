package cluster

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/netip"

	"github.com/ollama/ollama/manifest"
)

func (node *Node) requestPeer(w http.ResponseWriter, request *http.Request) (string, bool) {
	if request.TLS == nil {
		http.Error(w, "peer TLS required", http.StatusUnauthorized)
		return "", false
	}
	owner, err := peerFingerprint(*request.TLS)
	if err != nil || !node.trusted(owner) {
		http.Error(w, "peer not trusted", http.StatusForbidden)
		return "", false
	}
	if host, _, err := net.SplitHostPort(request.RemoteAddr); err == nil {
		if remote, err := netip.ParseAddr(host); err == nil {
			node.recordPeerTraffic(owner, remote.Unmap())
		}
	}
	return owner, true
}

func readRankJSON(w http.ResponseWriter, request *http.Request, value any) error {
	decoder := json.NewDecoder(http.MaxBytesReader(w, request.Body, 64<<10))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(value); err != nil {
		return err
	}
	var extra json.RawMessage
	return decoder.Decode(&extra)
}

func (node *Node) handleRankPrepare(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	var spec RankSpec
	if err := readRankJSON(w, request, &spec); err != io.EOF {
		http.Error(w, "invalid rank specification", http.StatusBadRequest)
		return
	}
	if err := spec.validate(); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	model, _, err := modelManifest(spec.ModelDigest)
	if err != nil {
		http.Error(w, "model inventory unavailable", http.StatusInternalServerError)
		return
	}
	var wantsTensor func(string) bool
	if model != nil && node.rankHost != nil {
		wantsTensor, err = node.rankHost.AllowedTensors(spec, model)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if wantsTensor == nil {
			http.Error(w, "source rank has no tensor placement", http.StatusInternalServerError)
			return
		}
	}
	blobs, err := modelBlobs(model, wantsTensor)
	if err != nil {
		http.Error(w, "model inventory unavailable", http.StatusInternalServerError)
		return
	}
	if err := node.ranks.prepare(owner, spec, blobs); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// modelBlobs snapshots only the source blobs authorized for this rank.
// Without a source manifest or placement, a peer can prepare but cannot serve blobs.
func modelBlobs(model *manifest.Manifest, wantsTensor func(string) bool) (map[string]struct{}, error) {
	if model == nil || wantsTensor == nil {
		return nil, nil
	}
	blobs := make(map[string]struct{}, len(model.Layers)+1)
	for _, layer := range append(model.Layers, model.Config) {
		if layer.MediaType == manifest.MediaTypeImageTensor && !wantsTensor(layer.Name) {
			continue
		}
		if _, err := blobPath(layer.Digest); err != nil {
			return nil, err
		}
		blobs[layer.Digest] = struct{}{}
	}
	return blobs, nil
}

// modelManifest finds the local runnable manifest with this model digest and
// returns it with the exact bytes the digest covers.
func modelManifest(digest string) (*manifest.Manifest, []byte, error) {
	models, err := manifest.Manifests(true)
	if err != nil {
		return nil, nil, err
	}
	for _, model := range models {
		got, data, err := ManifestDigest(model)
		if err != nil {
			return nil, nil, err
		}
		if got == digest {
			return model, data, nil
		}
	}
	return nil, nil, nil
}

func (node *Node) handleModelManifest(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	digest := request.PathValue("digest")
	if _, err := blobPath(digest); err != nil {
		http.Error(w, "invalid model digest", http.StatusBadRequest)
		return
	}
	if !node.ranks.allowsModel(owner, digest) {
		http.Error(w, "model is not prepared", http.StatusForbidden)
		return
	}
	model, data, err := modelManifest(digest)
	if err != nil {
		http.Error(w, "model inventory unavailable", http.StatusInternalServerError)
		return
	}
	if model == nil {
		http.NotFound(w, request)
		return
	}
	w.Header().Set("Content-Type", "application/vnd.docker.distribution.manifest.v2+json")
	_, _ = w.Write(data)
}

func (node *Node) handleRankAbort(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	var body struct {
		RunID string `json:"run_id"`
	}
	if err := readRankJSON(w, request, &body); err != io.EOF {
		http.Error(w, "invalid abort request", http.StatusBadRequest)
		return
	}
	if err := node.ranks.abort(owner, body.RunID); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	if node.rankHost != nil {
		node.rankHost.StopRank(owner, body.RunID)
	}
	w.WriteHeader(http.StatusNoContent)
}

func (node *Node) handleRankRenew(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	var body struct {
		RunID string `json:"run_id"`
	}
	if err := readRankJSON(w, request, &body); err != io.EOF || body.RunID == "" {
		http.Error(w, "invalid rank renewal", http.StatusBadRequest)
		return
	}
	if err := node.ranks.renew(owner, body.RunID); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
