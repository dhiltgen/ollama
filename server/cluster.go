package server

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/x/cluster"
)

// startCluster loads the trust file and device key before looking for links,
// so peers can be trusted before any cable is connected.
func (s *Server) startCluster(ctx context.Context) error {
	trustPath, err := cluster.TrustPath()
	if err != nil {
		return err
	}
	trust := cluster.NewTrustStore(trustPath)
	s.clusterTrust = trust
	keyPath, err := cluster.KeyPath()
	if err != nil {
		return err
	}
	identity, err := cluster.LoadIdentity(keyPath)
	if err != nil {
		return fmt.Errorf("cluster device key: %w", err)
	}
	s.clusterKey = identity.Fingerprint()
	links, err := cluster.DiscoverPrivateLinks(cluster.LinkOptions{
		DevLink: envconfig.ClusterDevLink(),
		DevRing: envconfig.ClusterDevRing(),
	})
	if errors.Is(err, cluster.ErrUnsupported) {
		s.clusterTrust = nil
		return err
	}
	if err != nil {
		return fmt.Errorf("discover private links: %w", err)
	}
	s.clusterLinks = links
	ready := false
	for _, link := range links {
		if link.State == cluster.LinkReady {
			ready = true
			break
		}
	}
	if !ready {
		return nil
	}
	s.clusterRanks = &clusterRankHost{scheduler: s.sched}
	s.clusterNode, err = cluster.Start(ctx, cluster.Config{
		Identity: identity,
		Trust:    trust,
		Links:    links,
		Port:     cluster.DefaultPort,
		Ranks:    s.clusterRanks,
		Forward:  s.serveForwarded,
	})
	return err
}

// errClusterDisabled answers the cluster routes on a server started without
// OLLAMA_CLUSTER, so a client can tell "off" from "no peers yet".
const errClusterDisabled = "clustering is not enabled on this server; start it with OLLAMA_CLUSTER=1"

func (s *Server) ClusterStatusHandler(c *gin.Context) {
	if !envconfig.Cluster() {
		c.JSON(http.StatusNotFound, gin.H{"error": errClusterDisabled})
		return
	}
	status := cluster.Status{Hostname: cluster.Hostname(), Fingerprint: s.clusterKey, Error: s.clusterError, Links: s.clusterLinks}
	if s.clusterNode != nil {
		status = s.clusterNode.Status()
		status.Runs = s.clusterRuns()
	}
	status.Nodes = s.clusterNodes(c.Request.Context(), status)
	c.JSON(http.StatusOK, gin.H{"status": status})
}

// clusterTrustHandler grants or revokes a peer's trust. The daemon owns the
// trust file, so the change lands where the peer service reads it.
func (s *Server) clusterTrustHandler(c *gin.Context, grant bool) {
	if !envconfig.Cluster() {
		c.JSON(http.StatusNotFound, gin.H{"error": errClusterDisabled})
		return
	}
	if s.clusterTrust == nil {
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "cluster unavailable: " + s.clusterError})
		return
	}
	var req cluster.TrustRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid request: " + err.Error()})
		return
	}
	known, err := s.clusterTrust.Grants()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	var peers []cluster.PeerStatus
	if s.clusterNode != nil {
		peers = s.clusterNode.Status().Peers
	}
	result, err := resolveClusterTrust(peers, known, req.Peer, grant)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if grant {
		err = s.clusterTrust.Grant(result.Fingerprint)
	} else {
		err = s.clusterTrust.Revoke(result.Fingerprint)
	}
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, result)
}

// resolveClusterTrust finds the peer a trust request names. Any device on the
// link can claim a hostname, so a peer that is not trusted yet is granted by
// key only.
func resolveClusterTrust(peers []cluster.PeerStatus, known []string, query string, grant bool) (cluster.TrustResult, error) {
	fingerprint, hostname, err := cluster.ResolvePeer(peers, known, query)
	if err != nil {
		return cluster.TrustResult{}, err
	}
	if grant && hostname != "" && strings.EqualFold(hostname, strings.TrimSpace(query)) {
		for _, peer := range peers {
			if peer.Fingerprint == fingerprint && !peer.Trusted {
				return cluster.TrustResult{}, fmt.Errorf("%s is not trusted yet and any device on the link can claim that name: "+
					"trust it by its public key, .ollama/id_ed25519.pub on that machine", hostname)
			}
		}
	}
	if !grant && !slices.Contains(known, fingerprint) {
		return cluster.TrustResult{}, fmt.Errorf("%s has no trust grant on this device", cluster.Label(hostname, fingerprint))
	}
	return cluster.TrustResult{Hostname: hostname, Fingerprint: fingerprint}, nil
}

// clusterNodes lists the GPUs of this device and of each connected peer.
func (s *Server) clusterNodes(ctx context.Context, status cluster.Status) []cluster.NodeStatus {
	var routes []cluster.PeerRoute
	if s.clusterNode != nil {
		routes = s.clusterNode.Routes()
	}
	nodes := make([]cluster.NodeStatus, 1+len(routes))
	nodes[0] = cluster.NodeStatus{Hostname: status.Hostname, Fingerprint: status.Fingerprint}
	var wg sync.WaitGroup
	if s.sched != nil {
		wg.Go(func() {
			ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
			defer cancel()
			nodes[0].Devices = s.sched.peerCapacity(ctx, false).Devices
		})
	}
	for i, route := range routes {
		node := &nodes[i+1]
		*node = cluster.NodeStatus{Hostname: route.Hostname, Fingerprint: route.Fingerprint}
		wg.Go(func() {
			capacity, err := s.clusterNode.PeerCapacity(route.Fingerprint, false)
			if err != nil {
				node.Error = err.Error()
			}
			node.Devices = capacity.Devices
		})
	}
	wg.Wait()
	return nodes
}

// clusterRuns lists the split runs this daemon leads or serves a rank of;
// both are scheduled runners.
func (s *Server) clusterRuns() []cluster.RunStatus {
	var runs []cluster.RunStatus
	if s.sched != nil {
		for _, loaded := range s.sched.loadedModels() {
			if loaded.cluster != nil {
				runs = append(runs, *loaded.cluster)
			}
		}
	}
	return runs
}

// rankMemoryFunc reads the memory a peer's rank of a run holds.
type rankMemoryFunc func(ctx context.Context, fingerprint, runID string) (total, vram uint64, err error)

type residentMemory struct {
	total, vram uint64
}

// clusterResidentSize is the memory a split this device leads holds on every
// rank. It fails rather than report the split smaller than it is.
func clusterResidentSize(ctx context.Context, run *cluster.RunStatus, localTotal, localVRAM int64, peerMemory rankMemoryFunc) (int64, int64, error) {
	if peerMemory == nil || len(run.Ranks) < 2 {
		return 0, 0, errors.New("cluster peers are unavailable")
	}
	memory := make([]residentMemory, len(run.Ranks))
	memory[0] = residentMemory{uint64(localTotal), uint64(localVRAM)}
	g, ctx := errgroup.WithContext(ctx)
	for i, member := range run.Ranks[1:] {
		g.Go(func() error {
			total, vram, err := peerMemory(ctx, member.Fingerprint, run.RunID)
			if err != nil {
				return fmt.Errorf("rank %d on %s: %w", member.Rank, cluster.Label(member.Hostname, member.Fingerprint), err)
			}
			if total == 0 {
				return fmt.Errorf("rank %d on %s reported no memory", member.Rank, cluster.Label(member.Hostname, member.Fingerprint))
			}
			memory[i+1] = residentMemory{total, vram}
			return nil
		})
	}
	if err := g.Wait(); err != nil {
		return 0, 0, err
	}
	return sumResidentMemory(memory)
}

func sumResidentMemory(ranks []residentMemory) (int64, int64, error) {
	var total, vram uint64
	for _, rank := range ranks {
		if rank.total > math.MaxInt64-total || rank.vram > math.MaxInt64-vram {
			return 0, 0, errors.New("cluster memory size exceeds API range")
		}
		total += rank.total
		vram += rank.vram
	}
	return int64(total), int64(vram), nil
}

func processCluster(run *cluster.RunStatus) *api.ProcessCluster {
	if run == nil {
		return nil
	}
	out := &api.ProcessCluster{Role: run.Role, Rank: run.Rank, Transport: run.Transport}
	for _, member := range run.Ranks {
		out.Ranks = append(out.Ranks, api.ProcessClusterRank{Rank: member.Rank, Host: cluster.PeerName(member.Hostname, member.Fingerprint)})
	}
	return out
}
