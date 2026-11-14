package cluster

import (
	"strings"
	"testing"

	"golang.org/x/crypto/ssh"
)

// publicKeyLine renders a device's public key as its id_ed25519.pub holds it.
func publicKeyLine(t *testing.T, identity *Identity) string {
	t.Helper()
	public, err := ssh.NewPublicKey(identity.key.Public())
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(ssh.MarshalAuthorizedKey(public)))
}

func TestResolvePeer(t *testing.T) {
	a := strings.Repeat("a", 64)
	b := "abcdef" + strings.Repeat("1", 58)
	c := "abcdef" + strings.Repeat("2", 58)
	seen, unseen := testIdentity(t), testIdentity(t)
	peers := []PeerStatus{
		{Fingerprint: a, Hostname: "studio1", Interface: "en2"},
		{Fingerprint: a, Hostname: "studio1", Interface: "en3"},
		{Fingerprint: b, Hostname: "Studio2"},
		{Fingerprint: c, Hostname: "studio3"},
		{Fingerprint: strings.Repeat("9", 64), Hostname: "abcdef2"},
		{Fingerprint: seen.Fingerprint(), Hostname: "studio4"},
	}
	tests := []struct {
		query, want, wantName, wantErr string
	}{
		{query: "studio1", want: a, wantName: "studio1"},
		{query: "STUDIO2", want: b, wantName: "Studio2"},
		{query: a, want: a, wantName: "studio1"},
		{query: strings.Repeat("d", 64), want: strings.Repeat("d", 64)},
		{query: "abcdef1", want: b, wantName: "Studio2"},
		{query: "abcdef", wantErr: "several peers"},
		{query: "abcdef2", wantErr: "several peers"},
		{query: "999999", want: strings.Repeat("9", 64), wantName: "abcdef2"},
		{query: "abc", wantErr: "no discovered peer"},
		{query: "studio9", wantErr: "no discovered peer"},
		{query: "eeeeee", want: "eeeeee" + strings.Repeat("0", 58)},
		{query: publicKeyLine(t, seen) + "\n", want: seen.Fingerprint(), wantName: "studio4"},
		{query: publicKeyLine(t, seen) + " user@studio4", want: seen.Fingerprint(), wantName: "studio4"},
		{query: publicKeyLine(t, unseen), want: unseen.Fingerprint()},
		{query: "ssh-ed25519 AAAA", wantErr: "no discovered peer"},
	}
	known := []string{"eeeeee" + strings.Repeat("0", 58)}
	for _, tt := range tests {
		got, name, err := ResolvePeer(peers, known, tt.query)
		if tt.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("%s: err = %v, want %q", tt.query, err, tt.wantErr)
			}
			continue
		}
		if err != nil || got != tt.want || name != tt.wantName {
			t.Errorf("%s = %s %q %v, want %s %q", tt.query, got, name, err, tt.want, tt.wantName)
		}
	}
}
