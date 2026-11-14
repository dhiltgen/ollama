package cmd

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/x/cluster"
)

func TestClusterStatusListsNodeGPUs(t *testing.T) {
	var out strings.Builder
	printClusterStatus(&out, cluster.Status{
		Hostname: "studio1",
		Nodes: []cluster.NodeStatus{
			{Hostname: "studio1", Devices: []cluster.Device{{Library: "Metal", Description: "Apple M5 Max", Total: 115 * format.GigaByte, Free: 100 * format.GigaByte}}},
			{Hostname: "rig", Devices: []cluster.Device{
				{Library: "CUDA", Description: "NVIDIA RTX 5090", Total: 32 * format.GigaByte, Free: 31 * format.GigaByte},
				{Library: "CUDA", Description: "NVIDIA RTX 5090", Total: 32 * format.GigaByte, Free: 30 * format.GigaByte},
			}},
			{Hostname: "studio3", Error: "peer is not connected"},
			{Hostname: "cpu"},
		},
	})
	_, nodes, ok := strings.Cut(out.String(), "NODE")
	if !ok {
		t.Fatalf("no node table in:\n%s", out.String())
	}
	want := []string{
		"GPU LIBRARY TOTAL AVAILABLE",
		"studio1 Apple M5 Max Metal 115 GB 100 GB",
		"rig NVIDIA RTX 5090 CUDA 32 GB 31 GB",
		"NVIDIA RTX 5090 CUDA 32 GB 30 GB",
		"studio3 peer is not connected",
		"cpu none found",
		"Total 179 GB 161 GB",
	}
	var got []string
	for line := range strings.Lines(nodes) {
		got = append(got, strings.Join(strings.Fields(line), " "))
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("node table mismatch (-want +got):\n%s", diff)
	}
}

func TestClusterStatusShowsHowToTrustAPeer(t *testing.T) {
	key := strings.Repeat("ab", 32)
	var out strings.Builder
	printClusterStatus(&out, cluster.Status{
		Hostname:    "studio1",
		Fingerprint: key,
		Links:       []cluster.Link{{Interface: "en5", State: cluster.LinkReady, Transport: "ring"}},
		Peers: []cluster.PeerStatus{
			{Hostname: "studio2", Fingerprint: strings.Repeat("cd", 32), Interface: "en5", LastError: "bad\x1b[2Jhello"},
			{Hostname: "studio3", Fingerprint: strings.Repeat("ef", 32), Interface: "en5", Trusted: true, Authenticated: true},
		},
	})
	got := out.String()
	for _, want := range []string{
		"Device key:  " + key,
		"not trusted",
		"bad[2Jhello",
		"connected",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("status lacks %q:\n%s", want, got)
		}
	}
	if strings.ContainsRune(got, '\x1b') {
		t.Errorf("status prints a peer's control characters:\n%q", got)
	}
}

func TestClusterStatusSaysWhyClusteringIsUnavailable(t *testing.T) {
	var out strings.Builder
	printClusterStatus(&out, cluster.Status{Hostname: "pc", Error: cluster.ErrUnsupported.Error()})
	got := out.String()
	if !strings.Contains(got, "Cluster unavailable: "+cluster.ErrUnsupported.Error()) {
		t.Errorf("status does not say why:\n%s", got)
	}
	if strings.Contains(got, "No private-link device found") {
		t.Errorf("status blames the cabling on an unsupported platform:\n%s", got)
	}
}

func TestClusterSummary(t *testing.T) {
	ranks := []api.ProcessClusterRank{{Rank: 0, Host: "studio1"}, {Rank: 1, Host: "studio2"}, {Rank: 2, Host: "studio3"}, {Rank: 3, Host: "studio4"}}
	if got, want := clusterSummary(&api.ProcessCluster{Role: cluster.RolePrimary, Transport: "jaccl", Ranks: ranks}),
		"primary + studio2, studio3, studio4 (jaccl)"; got != want {
		t.Errorf("primary = %q, want %q", got, want)
	}
	if got, want := clusterSummary(&api.ProcessCluster{Role: cluster.RoleSecondary, Rank: 2, Transport: "jaccl", Ranks: ranks}), "rank 2/4 of studio1 (jaccl)"; got != want {
		t.Errorf("secondary = %q, want %q", got, want)
	}
	if got := clusterSummary(nil); got != "" {
		t.Errorf("unsplit = %q, want empty", got)
	}
}
