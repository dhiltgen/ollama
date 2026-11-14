package cluster

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/manifest"
	modeltypes "github.com/ollama/ollama/types/model"
)

type rankBlobSelectionHost struct{}

func (rankBlobSelectionHost) AllowedTensors(RankSpec, *manifest.Manifest) (func(string) bool, error) {
	return func(name string) bool { return name == "model.layers.1.weight" }, nil
}

func (rankBlobSelectionHost) StartRank(context.Context, *Node, string, RankStart) error { return nil }
func (rankBlobSelectionHost) StopRank(string, string)                                   {}
func (rankBlobSelectionHost) ReadyRank(string, string) error                            { return nil }

func (rankBlobSelectionHost) RankMemory(string, string) (uint64, uint64, error) { return 0, 0, nil }

func (rankBlobSelectionHost) UseRank(context.Context, string, string) (<-chan struct{}, func(), error) {
	return nil, func() {}, nil
}
func (rankBlobSelectionHost) CloseRanks()                     {}
func (rankBlobSelectionHost) Capacity(bool) (Capacity, error) { return Capacity{}, nil }

func TestInstallBlobChecksDigestBeforePublishing(t *testing.T) {
	data := []byte(strings.Repeat("private-link test blob", 4096))
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	dir := t.TempDir()
	path := filepath.Join(dir, strings.Replace(digest, ":", "-", 1))
	if err := installBlob(path, digest, int64(len(data)), strings.NewReader("wrong content")); err == nil {
		t.Fatal("accepted a truncated blob")
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("failed transfer published a blob: %v", err)
	}
	wrong := []byte(strings.Repeat("x", len(data)))
	if err := installBlob(path, digest, int64(len(data)), strings.NewReader(string(wrong))); err == nil {
		t.Fatal("accepted a same-size blob with the wrong digest")
	}
	if err := installBlob(path, digest, int64(len(data)), strings.NewReader(string(data))); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(data) {
		t.Fatal("published blob differs from source")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("left %d files after transfer, want final blob only", len(entries))
	}
}

func TestConcurrentInstallOfSameBlob(t *testing.T) {
	data := []byte(strings.Repeat("concurrent blob", 4096))
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	dir := t.TempDir()
	path := filepath.Join(dir, strings.Replace(digest, ":", "-", 1))
	var group sync.WaitGroup
	errors := make(chan error, 2)
	for range 2 {
		group.Add(1)
		go func() {
			defer group.Done()
			errors <- installBlob(path, digest, int64(len(data)), strings.NewReader(string(data)))
		}()
	}
	group.Wait()
	close(errors)
	for err := range errors {
		if err != nil {
			t.Fatalf("concurrent install failed: %v", err)
		}
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(data) {
		t.Fatal("concurrent install published wrong content")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("left %d files after concurrent transfer", len(entries))
	}
}

func TestFetchRankBlobsReportsNewCopies(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	serverIdentity := testIdentity(t)
	data := []byte("peer blob transfer accounting")
	digest := digestOf(data)
	peer := fakePeer(t, serverIdentity, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/ranks/prepare":
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodGet && r.URL.Path == "/v1/blobs/"+digest:
			_, _ = w.Write(data)
		default:
			http.NotFound(w, r)
		}
	}))
	peer.authenticated = time.Now()
	node := testNode(t, testTrust(t, serverIdentity), peer)
	for attempt, want := range []BlobTransfer{{Copied: 1, Bytes: int64(len(data))}, {}} {
		got, err := node.FetchRankBlobs(context.Background(), serverIdentity.Fingerprint(), testSpec(),
			[]BlobRef{{Digest: digest, Size: int64(len(data))}})
		if err != nil {
			t.Fatal(err)
		}
		if got != want {
			t.Fatalf("attempt %d: transfer = %+v, want %+v", attempt, got, want)
		}
	}
}

func TestFetchModelManifestChecksDigest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	serverIdentity := testIdentity(t)
	want := []byte(`{"schemaVersion":2,"layers":[]}`)
	other := digestOf([]byte("another model"))
	peer := fakePeer(t, serverIdentity, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models/" + digestOf(want) + "/manifest", "/v1/models/" + other + "/manifest":
			_, _ = w.Write(want)
		default:
			http.NotFound(w, r)
		}
	}))
	peer.authenticated = time.Now()
	node := testNode(t, testTrust(t, serverIdentity), peer)
	got, err := node.FetchModelManifest(t.Context(), serverIdentity.Fingerprint(), digestOf(want))
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(want) {
		t.Fatalf("manifest = %q, want the peer's bytes %q", got, want)
	}
	got, err = node.FetchModelManifest(t.Context(), serverIdentity.Fingerprint(), other)
	if err == nil || !strings.Contains(err.Error(), "digest") {
		t.Fatalf("a body that does not hash to the requested digest returned %q, error %v", got, err)
	}
}

func TestBlobDeadlineScalesWithSize(t *testing.T) {
	floor := int64(minBlobDeadline/time.Second) * minBlobRate
	for _, tt := range []struct {
		size int64
		want time.Duration
	}{
		{0, minBlobDeadline},
		{1, minBlobDeadline},
		{floor, minBlobDeadline},
		{floor + minBlobRate, minBlobDeadline + time.Second},
		{4 * floor, 4 * minBlobDeadline},
	} {
		if got := blobDeadline(tt.size); got != tt.want {
			t.Errorf("blobDeadline(%d) = %v, want %v", tt.size, got, tt.want)
		}
	}
}

func TestRequiredBlobsSelectsCompleteTensorBlobs(t *testing.T) {
	model := manifest.Manifest{
		Config: manifest.Layer{Digest: "config", Size: 1},
		Layers: []manifest.Layer{
			{Name: "tokenizer.json", Digest: "tokenizer", Size: 2},
			{Name: "model.layers.0.weight", MediaType: manifest.MediaTypeImageTensor, Digest: "shared", Size: 3},
			{Name: "model.layers.1.weight", MediaType: manifest.MediaTypeImageTensor, Digest: "shared", Size: 3},
			{Name: "model.layers.0.bias", MediaType: manifest.MediaTypeImageTensor, Digest: "unowned", Size: 4},
		},
	}
	wantsTensor := func(name string) bool { return name == "model.layers.1.weight" }
	got := RequiredBlobs(model, wantsTensor)
	want := []BlobRef{{"config", 1}, {"tokenizer", 2}, {"shared", 3}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("rank blobs = %v, want %v", got, want)
	}
}

func TestSourceBlobGrantKeepsOnlyRankTensors(t *testing.T) {
	digest := func(name string) string {
		return fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(name)))
	}
	model := &manifest.Manifest{
		Config: manifest.Layer{Digest: digest("config")},
		Layers: []manifest.Layer{
			{Name: "config.json", Digest: digest("metadata")},
			{Name: "model.layers.0.weight", MediaType: manifest.MediaTypeImageTensor, Digest: digest("rank-0")},
			{Name: "model.layers.1.weight", MediaType: manifest.MediaTypeImageTensor, Digest: digest("rank-1")},
		},
	}
	allowed, err := modelBlobs(model, func(name string) bool { return name == "model.layers.1.weight" })
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"config", "metadata", "rank-1"} {
		if _, ok := allowed[digest(name)]; !ok {
			t.Fatalf("required %s blob was not granted", name)
		}
	}
	if _, ok := allowed[digest("rank-0")]; ok {
		t.Fatal("another rank's tensor blob was granted")
	}
	if unplaced, err := modelBlobs(model, nil); err != nil || len(unplaced) != 0 {
		t.Fatalf("source without placement granted %d blobs: %v", len(unplaced), err)
	}
}

func TestBlobReadNeedsPreparedRank(t *testing.T) {
	models := t.TempDir()
	t.Setenv("OLLAMA_MODELS", models)
	data := []byte("synthetic model blob")
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	path, err := blobPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	other := []byte("unrelated model blob")
	otherDigest := fmt.Sprintf("sha256:%x", sha256.Sum256(other))
	otherPath, err := blobPath(otherDigest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(otherPath, other, 0o644); err != nil {
		t.Fatal(err)
	}
	rank0 := []byte("rank zero tensor")
	rank0Digest := fmt.Sprintf("sha256:%x", sha256.Sum256(rank0))
	rank0Path, err := blobPath(rank0Digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(rank0Path, rank0, 0o644); err != nil {
		t.Fatal(err)
	}
	rank1 := []byte("rank one tensor")
	rank1Digest := fmt.Sprintf("sha256:%x", sha256.Sum256(rank1))
	rank1Path, err := blobPath(rank1Digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(rank1Path, rank1, 0o644); err != nil {
		t.Fatal(err)
	}
	manifestPath := filepath.Join(models, "manifests", "registry.ollama.ai", "library", "probe", "latest")
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o755); err != nil {
		t.Fatal(err)
	}
	file, err := os.Create(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	model := manifest.Manifest{
		SchemaVersion: 2,
		Config:        manifest.Layer{Digest: digest, Size: int64(len(data))},
		Layers: []manifest.Layer{
			{Name: "model.layers.0.weight", MediaType: manifest.MediaTypeImageTensor, Digest: rank0Digest, Size: int64(len(rank0))},
			{Name: "model.layers.1.weight", MediaType: manifest.MediaTypeImageTensor, Digest: rank1Digest, Size: int64(len(rank1))},
		},
	}
	if err := json.NewEncoder(file).Encode(model); err != nil {
		file.Close()
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	// A coordinator identifies the model by the runnable manifest it parsed
	// from its store, not by the stored file's bytes.
	stored, err := manifest.ParseNamedManifest(modeltypes.ParseName("probe"))
	if err != nil {
		t.Fatal(err)
	}
	modelDigest, manifestBytes, err := ManifestDigest(stored)
	if err != nil {
		t.Fatal(err)
	}
	peer := testIdentity(t)
	certificate, err := peer.certificate()
	if err != nil {
		t.Fatal(err)
	}
	node := &Node{trust: testTrust(t, peer), rankHost: rankBlobSelectionHost{}}
	read := func(wantDigest string) *httptest.ResponseRecorder {
		request := httptest.NewRequest(http.MethodGet, "/v1/blobs/"+wantDigest, nil)
		request.SetPathValue("digest", wantDigest)
		request.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{certificate.Leaf}}
		w := httptest.NewRecorder()
		node.handleBlob(w, request)
		return w
	}
	readManifest := func(wantDigest string) *httptest.ResponseRecorder {
		request := httptest.NewRequest(http.MethodGet, "/v1/models/"+wantDigest+"/manifest", nil)
		request.SetPathValue("digest", wantDigest)
		request.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{certificate.Leaf}}
		w := httptest.NewRecorder()
		node.handleModelManifest(w, request)
		return w
	}
	if got := read(digest).Code; got != http.StatusForbidden {
		t.Fatalf("unprepared blob read = %d, want 403", got)
	}
	if got := readManifest(modelDigest).Code; got != http.StatusForbidden {
		t.Fatalf("unprepared manifest read = %d, want 403", got)
	}
	spec := testSpec()
	spec.ModelDigest = modelDigest
	prepareBody, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	prepareRequest := httptest.NewRequest(http.MethodPost, "/v1/ranks/prepare", strings.NewReader(string(prepareBody)))
	prepareRequest.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{certificate.Leaf}}
	prepared := httptest.NewRecorder()
	node.handleRankPrepare(prepared, prepareRequest)
	if prepared.Code != http.StatusNoContent {
		t.Fatalf("rank prepare = %d, body %q", prepared.Code, prepared.Body.String())
	}
	w := read(digest)
	if w.Code != http.StatusOK || w.Body.String() != string(data) {
		t.Fatalf("prepared blob read = %d, body %q", w.Code, w.Body.String())
	}
	if got := read(otherDigest).Code; got != http.StatusForbidden {
		t.Fatalf("unrelated blob read = %d, want 403", got)
	}
	if got := read(rank0Digest).Code; got != http.StatusForbidden {
		t.Fatalf("another rank's tensor read = %d, want 403", got)
	}
	if got := read(rank1Digest).Code; got != http.StatusOK {
		t.Fatalf("selected rank tensor read = %d, want 200", got)
	}
	manifestResponse := readManifest(modelDigest)
	if manifestResponse.Code != http.StatusOK || manifestResponse.Body.String() != string(manifestBytes) {
		t.Fatalf("prepared manifest read = %d, body %q", manifestResponse.Code, manifestResponse.Body.String())
	}
	if got := readManifest(otherDigest).Code; got != http.StatusForbidden {
		t.Fatalf("unrelated manifest read = %d, want 403", got)
	}
	if err := node.ranks.abort(peer.Fingerprint(), spec.RunID); err != nil {
		t.Fatal(err)
	}
	if got := read(digest).Code; got != http.StatusForbidden {
		t.Fatalf("blob read after abort = %d, want 403", got)
	}
	if got := readManifest(modelDigest).Code; got != http.StatusForbidden {
		t.Fatalf("manifest read after abort = %d, want 403", got)
	}
}
