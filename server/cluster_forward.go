package server

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/cluster"
)

// maxForwardedMessage bounds a forwarded request body and one line of its
// response.
const maxForwardedMessage = 256 << 20

// forwardedKey marks a request a peer forwarded to this device.
type forwardedKey struct{}

// secondaryRun returns the split run of name this device holds a rank of. A
// request a peer forwarded here is never forwarded again: this device leads
// that run.
func (s *Server) secondaryRun(ctx context.Context, name model.Name, runner string) *cluster.RunStatus {
	if s.clusterRanks == nil || ctx.Value(forwardedKey{}) != nil {
		return nil
	}
	if runner != "" && runner != manifest.RunnerMLX {
		return nil
	}
	for _, rank := range s.clusterRanks.hosted() {
		run := rank.server.run
		if model.ParseName(run.Model).EqualFold(name) && !holdsAnother(name, run.ModelDigest) {
			return rank.server.runStatus()
		}
	}
	return nil
}

// holdsAnother reports whether this device's own model called name is not the
// one a split serves, so requests for it are answered here.
func holdsAnother(name model.Name, digest string) bool {
	local, err := manifest.FindNamedManifestForRunner(name, manifest.RunnerMLX)
	if errors.Is(err, os.ErrNotExist) {
		return false
	}
	return err != nil || local.SelectedDigest() != digest
}

// forwardToPrimary serves a request on a secondary: when this daemon holds a
// rank of a split run of the requested model, the request goes to the run's
// primary over the private link and its response streams back.
// It reports whether the request was handled.
func (s *Server) forwardToPrimary(c *gin.Context, endpoint string, name model.Name, runner string, modelField *string, req any) bool {
	if s.clusterNode == nil {
		return false
	}
	run := s.secondaryRun(c.Request.Context(), name, runner)
	if run == nil {
		return false
	}
	primary := run.Primary()
	*modelField = run.Model
	body, err := json.Marshal(req)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return true
	}
	where := fmt.Sprintf("%s runs on %s, which", run.Model, cluster.Label(primary.Hostname, primary.Fingerprint))
	slog.Debug("forwarding request to split primary", "model", run.Model, "primary", primary.Hostname, "endpoint", endpoint)
	response, err := s.clusterNode.Forward(c.Request.Context(), primary.Fingerprint, endpoint, body)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": fmt.Sprintf("%s could not be reached: %v", where, err)})
		return true
	}
	defer response.Body.Close()
	relayForwarded(c, response, where)
	return true
}

// relayForwarded copies the primary's response to the client. where names
// the primary for errors, as "MODEL runs on PEER, which".
func relayForwarded(c *gin.Context, response *http.Response, where string) {
	contentType := response.Header.Get("Content-Type")
	if response.StatusCode >= http.StatusBadRequest && !strings.HasPrefix(contentType, "application/json") {
		// The peer port refuses in plain text; API clients expect a JSON error.
		text, _ := io.ReadAll(io.LimitReader(response.Body, 1024))
		c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": fmt.Sprintf("%s refused the request: %s", where, strings.TrimSpace(string(text)))})
		return
	}
	started := false
	start := func() {
		if started {
			return
		}
		started = true
		if contentType != "" {
			c.Header("Content-Type", contentType)
		}
		c.Status(response.StatusCode)
	}
	// Whole NDJSON lines per write: the OpenAI-compatible routes wrap the
	// writer and decode each write as one response object.
	reader := bufio.NewReaderSize(response.Body, 64*1024)
	for {
		line, err := readForwardedLine(reader, maxForwardedMessage)
		if err != nil && !errors.Is(err, io.EOF) {
			slog.Warn("forwarded response ended early", "error", err)
			failure := gin.H{"error": fmt.Sprintf("%s stopped responding: %v", where, err)}
			if !started {
				c.AbortWithStatusJSON(http.StatusBadGateway, failure)
				return
			}
			// The partial line is dropped; a stream reports errors in-band.
			if data, marshalErr := json.Marshal(failure); marshalErr == nil {
				_, _ = c.Writer.Write(append(data, '\n'))
				c.Writer.Flush()
			}
			return
		}
		start()
		if len(line) > 0 {
			if _, writeErr := c.Writer.Write(line); writeErr != nil {
				return
			}
			c.Writer.Flush()
		}
		if err != nil {
			return
		}
	}
}

// readForwardedLine returns the next line with its newline, or what precedes
// the end of the stream.
func readForwardedLine(reader *bufio.Reader, limit int) ([]byte, error) {
	var line []byte
	for {
		part, err := reader.ReadSlice('\n')
		if len(line)+len(part) > limit {
			return nil, fmt.Errorf("a response line exceeds %s", format.HumanBytes2(uint64(limit)))
		}
		line = append(line, part...)
		if !errors.Is(err, bufio.ErrBufferFull) {
			return line, err
		}
	}
}

// serveForwarded runs a request a secondary forwarded, through the normal API
// handlers, only for the model of a split run that includes that peer.
func (s *Server) serveForwarded(owner, endpoint string, w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxForwardedMessage))
	if err != nil {
		http.Error(w, "invalid forwarded request", http.StatusBadRequest)
		return
	}
	var named struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(body, &named); err != nil || named.Model == "" {
		http.Error(w, "forwarded request must name a model", http.StatusBadRequest)
		return
	}
	if !s.splitIncludes(owner, model.ParseName(named.Model)) {
		http.Error(w, "model is not split with this peer", http.StatusForbidden)
		return
	}
	handler := s.apiHandler
	if handler == nil {
		http.Error(w, "server is starting", http.StatusServiceUnavailable)
		return
	}
	local := r.Clone(context.WithValue(r.Context(), forwardedKey{}, true))
	local.URL.Path = "/api/" + endpoint
	local.RequestURI = ""
	local.Host = "127.0.0.1"
	local.RemoteAddr = "127.0.0.1:0"
	local.TLS = nil
	local.Body = io.NopCloser(bytes.NewReader(body))
	local.ContentLength = int64(len(body))
	handler.ServeHTTP(w, local)
}

func (s *Server) splitIncludes(peer string, name model.Name) bool {
	return runsInclude(s.clusterRuns(), peer, name)
}

// runsInclude reports whether peer holds a secondary rank of a run of name.
func runsInclude(runs []cluster.RunStatus, peer string, name model.Name) bool {
	for _, run := range runs {
		if run.Role != cluster.RolePrimary || !model.ParseName(run.Model).EqualFold(name) {
			continue
		}
		for _, member := range run.Ranks {
			if member.Rank != 0 && member.Fingerprint == peer {
				return true
			}
		}
	}
	return false
}
