package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"text/tabwriter"
	"time"
	"unicode"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/x/cluster"
)

func newClusterCmd() *cobra.Command {
	command := &cobra.Command{Use: "cluster", Short: "Inspect and trust private-link peers"}
	status := &cobra.Command{
		Use:   "status",
		Short: "Show private links, peers, and distributed runs",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			state, err := fetchClusterStatus(cmd.Context())
			if err != nil {
				return err
			}
			printClusterStatus(cmd.OutOrStdout(), state)
			return nil
		},
	}
	trust := &cobra.Command{
		Use:   "trust KEY",
		Short: "Trust another machine by its public key",
		Long: "Trust another machine by its public key, for example:\n\n" +
			"  ollama cluster trust $(ssh other-host cat .ollama/id_ed25519.pub)\n\n" +
			"The other machine must trust this one the same way.",
		Args: cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			var peer cluster.TrustResult
			if err := clusterRequest(cmd.Context(), http.MethodPost, "trust", cluster.TrustRequest{Peer: strings.Join(args, " ")}, &peer); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Trusted %s\n", cluster.Label(printable(peer.Hostname), printable(peer.Fingerprint)))
			return nil
		},
	}
	untrust := &cobra.Command{
		Use:   "untrust KEY",
		Short: "Stop trusting another machine",
		Args:  cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			var peer cluster.TrustResult
			if err := clusterRequest(cmd.Context(), http.MethodPost, "untrust", cluster.TrustRequest{Peer: strings.Join(args, " ")}, &peer); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Revoked %s\n", cluster.Label(printable(peer.Hostname), printable(peer.Fingerprint)))
			return nil
		},
	}
	command.AddCommand(status, trust, untrust)
	return command
}

// clusterRequest calls one of the server's cluster routes and decodes its
// answer into out. The server owns the trust file and the peer connections.
func clusterRequest(ctx context.Context, method, route string, body, out any) error {
	var payload io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return err
		}
		payload = bytes.NewReader(data)
	}
	// Status asks each peer for its GPUs, waiting up to 5s.
	client := &http.Client{Timeout: 10 * time.Second}
	request, err := http.NewRequestWithContext(ctx, method,
		strings.TrimRight(envconfig.Host().String(), "/")+"/api/cluster/"+route, payload)
	if err != nil {
		return err
	}
	if body != nil {
		request.Header.Set("Content-Type", "application/json")
	}
	response, err := client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		var failure struct {
			Error string `json:"error"`
		}
		_ = json.NewDecoder(io.LimitReader(response.Body, 64<<10)).Decode(&failure)
		switch {
		case failure.Error != "":
			return errors.New(printable(failure.Error))
		case response.StatusCode == http.StatusNotFound:
			// A server from before clustering has no such route.
			return errors.New("this server does not support clustering")
		}
		return fmt.Errorf("cluster %s: HTTP %d", route, response.StatusCode)
	}
	return json.NewDecoder(response.Body).Decode(out)
}

func fetchClusterStatus(ctx context.Context) (cluster.Status, error) {
	var reply struct {
		Status cluster.Status `json:"status"`
	}
	err := clusterRequest(ctx, http.MethodGet, "status", nil, &reply)
	return reply.Status, err
}

// printable drops control characters from text a peer supplied.
func printable(text string) string {
	return strings.Map(func(r rune) rune {
		if !unicode.IsPrint(r) {
			return -1
		}
		return r
	}, text)
}

func printClusterStatus(out io.Writer, state cluster.Status) {
	fmt.Fprintf(out, "This device: %s\n", cluster.Label(state.Hostname, state.Fingerprint))
	if state.Fingerprint != "" {
		fmt.Fprintf(out, "Device key:  %s\n", state.Fingerprint)
	}
	if state.Error != "" {
		fmt.Fprintf(out, "Cluster unavailable: %s\n", printable(state.Error))
	}

	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w)
	if len(state.Links) == 0 {
		if state.Error == "" {
			fmt.Fprintln(w, "No private-link device found")
		}
	} else {
		fmt.Fprintln(w, "LINK\tSTATE\tADDRESS\tTRANSPORT")
		for _, link := range state.Links {
			addresses := make([]string, len(link.Addresses))
			for i, address := range link.Addresses {
				addresses[i] = address.String()
			}
			transport := link.Transport
			if link.RDMADevice != "" {
				transport += " (" + link.RDMADevice + ")"
			}
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", link.Interface, strings.ReplaceAll(string(link.State), "_", " "), strings.Join(addresses, ", "), transport)
		}
	}

	if len(state.Peers) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "PEER\tKEY\tSTATE\tVIA")
		for _, peer := range state.Peers {
			status := "not trusted"
			switch {
			case peer.Authenticated:
				status = "connected"
			case peer.Trusted:
				status = "trusted, connecting"
			}
			name := peer.Hostname
			if name == "" {
				name = "?"
			}
			fmt.Fprintf(w, "%s\t%s\t%s\t%s %s (%s)\n", name, cluster.ShortFingerprint(peer.Fingerprint), status, peer.Interface, peer.Address, peer.Transport)
			if peer.LastError != "" && !peer.Authenticated {
				fmt.Fprintf(w, "\t\t%s\t\n", printable(peer.LastError))
			}
		}
	}

	if len(state.Nodes) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "NODE\tGPU\tLIBRARY\tTOTAL\tAVAILABLE")
		var total, free uint64
		for _, node := range state.Nodes {
			name := cluster.PeerName(node.Hostname, node.Fingerprint)
			switch {
			case node.Error != "":
				fmt.Fprintf(w, "%s\t%s\t\t\t\n", name, printable(node.Error))
			case len(node.Devices) == 0:
				fmt.Fprintf(w, "%s\tnone found\t\t\t\n", name)
			}
			for _, device := range node.Devices {
				fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\n", name, printable(device.Description), printable(device.Library), format.HumanBytes(int64(device.Total)), format.HumanBytes(int64(device.Free)))
				name = ""
				total += device.Total
				free += device.Free
			}
		}
		if len(state.Nodes) > 1 {
			fmt.Fprintf(w, "Total\t\t\t%s\t%s\n", format.HumanBytes(int64(total)), format.HumanBytes(int64(free)))
		}
	}

	if len(state.Runs) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "MODEL\tROLE\tRANKS\tTRANSPORT")
		for _, run := range state.Runs {
			ranks := make([]string, len(run.Ranks))
			for i, member := range run.Ranks {
				ranks[i] = fmt.Sprintf("%d:%s", member.Rank, cluster.PeerName(member.Hostname, member.Fingerprint))
			}
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", printable(run.Model), printable(run.Role), strings.Join(ranks, " "), printable(run.Transport))
		}
	}
	_ = w.Flush()
}

// clusterSummary describes a split model for ps: on the primary, the peers
// holding the rest; on a secondary, its rank and the primary it serves.
func clusterSummary(split *api.ProcessCluster) string {
	if split == nil {
		return ""
	}
	suffix := ""
	if split.Transport != "" {
		suffix = " (" + split.Transport + ")"
	}
	if split.Role == cluster.RolePrimary {
		peers := make([]string, 0, len(split.Ranks))
		for _, rank := range split.Ranks {
			if rank.Rank != 0 {
				peers = append(peers, rank.Host)
			}
		}
		return "primary + " + strings.Join(peers, ", ") + suffix
	}
	return fmt.Sprintf("rank %d/%d of %s%s", split.Rank, len(split.Ranks), clusterPrimary(split), suffix)
}

func clusterPrimary(split *api.ProcessCluster) string {
	for _, rank := range split.Ranks {
		if rank.Rank == 0 {
			return rank.Host
		}
	}
	return "primary"
}
