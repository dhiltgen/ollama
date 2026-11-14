package cluster

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
)

// ForwardFunc serves an API request a trusted peer forwarded to this daemon
// because it holds a secondary rank of a model this daemon leads.
// endpoint is "generate", "chat" or "show".
type ForwardFunc func(owner, endpoint string, w http.ResponseWriter, r *http.Request)

func forwardEndpoint(endpoint string) bool {
	return endpoint == "generate" || endpoint == "chat" || endpoint == "show"
}

func (node *Node) handleForward(w http.ResponseWriter, request *http.Request) {
	owner, ok := node.requestPeer(w, request)
	if !ok {
		return
	}
	endpoint := request.PathValue("endpoint")
	if !forwardEndpoint(endpoint) {
		http.Error(w, "unsupported forwarded endpoint", http.StatusNotFound)
		return
	}
	if node.forward == nil {
		http.Error(w, "forwarding unavailable", http.StatusServiceUnavailable)
		return
	}
	node.forward(owner, endpoint, w, request)
}

// Forward sends an API request to a peer's daemon over the private link and
// returns its streaming response; the caller closes the body.
func (node *Node) Forward(ctx context.Context, fingerprint, endpoint string, body []byte) (*http.Response, error) {
	if !forwardEndpoint(endpoint) {
		return nil, fmt.Errorf("unsupported forwarded endpoint %q", endpoint)
	}
	peer, err := node.activePeer(fingerprint)
	if err != nil {
		return nil, err
	}
	client, transport, err := node.peerClient(peer, 0)
	if err != nil {
		return nil, err
	}
	endpointURL := "https://" + net.JoinHostPort(peer.remote.String(), strconv.Itoa(peer.port)) + "/v1/api/" + endpoint
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, endpointURL, bytes.NewReader(body))
	if err != nil {
		transport.CloseIdleConnections()
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := client.Do(request)
	if err != nil {
		transport.CloseIdleConnections()
		return nil, err
	}
	response.Body = &closeTransport{ReadCloser: response.Body, transport: transport}
	return response, nil
}

// closeTransport releases the per-call peer transport with the body.
type closeTransport struct {
	io.ReadCloser
	transport *http.Transport
}

func (body *closeTransport) Close() error {
	err := body.ReadCloser.Close()
	body.transport.CloseIdleConnections()
	return err
}
