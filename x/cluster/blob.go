package cluster

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/manifest"
	"golang.org/x/sync/errgroup"
)

// MaxManifestBytes bounds a model manifest sent between peers and ranks.
const MaxManifestBytes = 16 << 20

const (
	minBlobDeadline = 5 * time.Minute
	// minBlobRate is the slowest transfer, in bytes per second, that still
	// finishes inside a blob's deadline.
	minBlobRate = 1 << 20
)

func (node *Node) handleBlob(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	digest := request.PathValue("digest")
	path, err := blobPath(digest)
	if err != nil {
		http.Error(w, "invalid blob digest", http.StatusBadRequest)
		return
	}
	if !node.ranks.allowsBlob(owner, digest) {
		http.Error(w, "blob is not part of a prepared model", http.StatusForbidden)
		return
	}
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		http.NotFound(w, request)
		return
	}
	if err != nil || !info.Mode().IsRegular() {
		http.Error(w, "blob unavailable", http.StatusInternalServerError)
		return
	}
	file, err := os.Open(path)
	if err != nil {
		http.Error(w, "blob unavailable", http.StatusInternalServerError)
		return
	}
	defer file.Close()
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Content-Length", fmt.Sprint(info.Size()))
	_, _ = io.Copy(w, file)
}

func blobPath(digest string) (string, error) {
	if !strings.HasPrefix(digest, "sha256:") || len(digest) != len("sha256:")+sha256.Size*2 || strings.ToLower(digest) != digest {
		return "", manifest.ErrInvalidDigestFormat
	}
	return manifest.BlobsPath(digest)
}

// FetchModelManifest returns the exact source manifest for a prepared model.
// The caller keeps it in memory; fetching it does not register a local model.
func (node *Node) FetchModelManifest(ctx context.Context, fingerprint, digest string) ([]byte, error) {
	if _, err := blobPath(digest); err != nil {
		return nil, err
	}
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return nil, err
	}
	client, transport, err := node.peerClient(peer, 0)
	if err != nil {
		return nil, err
	}
	defer transport.CloseIdleConnections()
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	endpoint := net.JoinHostPort(peer.remote.String(), fmt.Sprint(peer.port))
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+endpoint+"/v1/models/"+digest+"/manifest", nil)
	if err != nil {
		return nil, err
	}
	response, err := client.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("peer manifest returned HTTP %d", response.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(response.Body, MaxManifestBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > MaxManifestBytes {
		return nil, errors.New("peer manifest is too large")
	}
	if digestOf(data) != digest {
		return nil, errors.New("peer manifest digest mismatch")
	}
	return data, nil
}

// blobDeadline gives a blob the time it needs at minBlobRate. It only bounds
// a peer that answers but stalls; a lost peer ends the transfer sooner.
func blobDeadline(size int64) time.Duration {
	return max(minBlobDeadline, time.Duration(size/minBlobRate)*time.Second)
}

// fetchBlob installs one complete missing source blob in Ollama's normal blob
// directory. A caller decides which digests a rank needs from the manifest.
func (node *Node) fetchBlob(ctx context.Context, fingerprint, digest string, size int64) (bool, error) {
	if size < 0 || size > 1<<40 {
		return false, errors.New("invalid blob size")
	}
	path, err := blobPath(digest)
	if err != nil {
		return false, err
	}
	if info, err := os.Lstat(path); err == nil {
		if info.Mode().IsRegular() && info.Size() == size {
			return false, nil
		}
		return false, errors.New("existing blob has an unexpected size or type")
	} else if !errors.Is(err, os.ErrNotExist) {
		return false, err
	}
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return false, err
	}
	client, transport, err := node.peerClient(peer, 0)
	if err != nil {
		return false, err
	}
	defer transport.CloseIdleConnections()
	ctx, cancel := context.WithTimeout(ctx, blobDeadline(size))
	defer cancel()
	endpoint := net.JoinHostPort(peer.remote.String(), fmt.Sprint(peer.port))
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+endpoint+"/v1/blobs/"+digest, nil)
	if err != nil {
		return false, err
	}
	response, err := client.Do(request)
	if err != nil {
		return false, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return false, fmt.Errorf("peer blob returned HTTP %d", response.StatusCode)
	}
	if response.ContentLength >= 0 && response.ContentLength != size {
		return false, fmt.Errorf("peer blob size %d, want %d", response.ContentLength, size)
	}
	if err := installBlob(path, digest, size, response.Body); err != nil {
		return false, err
	}
	node.recordPeerTraffic(fingerprint, peer.remote)
	return true, nil
}

type BlobRef struct {
	Digest string
	Size   int64
}

// RequiredBlobs keeps metadata and the complete tensor blobs selected by a
// model backend. A nil selector keeps every tensor. It preserves manifest order
// and fetches shared blobs once.
func RequiredBlobs(source manifest.Manifest, wantsTensor func(string) bool) []BlobRef {
	seen := make(map[string]bool, len(source.Layers)+1)
	blobs := make([]BlobRef, 0, len(source.Layers)+1)
	add := func(layer manifest.Layer) {
		if layer.Digest != "" && !seen[layer.Digest] {
			seen[layer.Digest] = true
			blobs = append(blobs, BlobRef{Digest: layer.Digest, Size: layer.Size})
		}
	}
	add(source.Config)
	for _, layer := range source.Layers {
		if layer.MediaType == manifest.MediaTypeImageTensor && wantsTensor != nil && !wantsTensor(layer.Name) {
			continue
		}
		add(layer)
	}
	return blobs
}

type BlobTransfer struct {
	Copied int
	Bytes  int64
}

// FetchRankBlobs copies a caller-selected set of whole source blobs. It keeps
// the source's rank reservation alive during a multi-blob transfer and leaves
// the reservation active for the caller to commit or abort; on an error it
// aborts the reservation itself. The transfer counts the blobs it installed
// whether or not err is nil.
func (node *Node) FetchRankBlobs(ctx context.Context, fingerprint string, spec RankSpec, blobs []BlobRef) (transfer BlobTransfer, err error) {
	if err = node.PreparePeer(fingerprint, spec); err != nil {
		return transfer, err
	}
	defer func() {
		if err != nil {
			_ = node.AbortPeer(fingerprint, spec.RunID)
		}
	}()
	transferCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	stopRenewal := make(chan struct{})
	renewal := make(chan error, 1)
	go func() {
		ticker := time.NewTicker(15 * time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-stopRenewal:
				renewal <- nil
				return
			case <-transferCtx.Done():
				renewal <- nil
				return
			case <-ticker.C:
				if renewErr := node.PreparePeer(fingerprint, spec); renewErr != nil {
					renewal <- fmt.Errorf("renew rank reservation: %w", renewErr)
					cancel()
					return
				}
			}
		}
	}()
	defer func() {
		close(stopRenewal)
		if renewErr := <-renewal; renewErr != nil {
			err = renewErr
		}
	}()
	group, fetchCtx := errgroup.WithContext(transferCtx)
	// Bound simultaneous writes and connections while overlapping disk and network I/O.
	group.SetLimit(8)
	var mu sync.Mutex
	for _, blob := range blobs {
		group.Go(func() error {
			copied, fetchErr := node.fetchBlob(fetchCtx, fingerprint, blob.Digest, blob.Size)
			if fetchErr != nil {
				return fmt.Errorf("fetch blob %s: %w", blob.Digest, fetchErr)
			}
			if copied {
				mu.Lock()
				transfer.Copied++
				transfer.Bytes += blob.Size
				mu.Unlock()
			}
			return nil
		})
	}
	err = group.Wait()
	return transfer, err
}

func installBlob(path, digest string, size int64, source io.Reader) error {
	temp, err := os.CreateTemp(filepath.Dir(path), ".cluster-blob-")
	if err != nil {
		return err
	}
	defer os.Remove(temp.Name())
	defer temp.Close()
	hash := sha256.New()
	n, err := io.Copy(io.MultiWriter(temp, hash), io.LimitReader(source, size+1))
	if err != nil {
		return err
	}
	if n != size || "sha256:"+hex.EncodeToString(hash.Sum(nil)) != digest {
		return errors.New("peer blob size or digest mismatch")
	}
	if err := temp.Sync(); err != nil {
		return err
	}
	if err := temp.Chmod(0o644); err != nil {
		return err
	}
	if err := temp.Close(); err != nil {
		return err
	}
	if info, err := os.Lstat(path); err == nil {
		if info.Mode().IsRegular() && info.Size() == size {
			return nil
		}
		return errors.New("existing blob has an unexpected size or type")
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.Rename(temp.Name(), path); err != nil {
		if info, statErr := os.Lstat(path); statErr == nil && info.Mode().IsRegular() && info.Size() == size {
			return nil // Another request installed the same verified digest.
		}
		return err
	}
	return nil
}
