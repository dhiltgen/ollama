package cluster

import (
	"strings"
	"testing"
)

func TestCleanHostnameKeepsOnlyPrintableShortNames(t *testing.T) {
	longest := strings.Repeat("a", maxHostname)
	for _, tt := range []struct{ name, in, want string }{
		{"plain", "studio1", "studio1"},
		{"every allowed kind", "Mac-Studio_2.local", "Mac-Studio_2.local"},
		{"empty", "", ""},
		{"longest", longest, longest},
		{"too long", longest + "a", ""},
		{"newline", "studio\nrank", ""},
		{"carriage return", "studio\r", ""},
		{"tab", "studio\t1", ""},
		{"nul", "studio\x00", ""},
		{"delete", "studio\x7f", ""},
		{"ansi escape", "\x1b[31mstudio\x1b[0m", ""},
		{"space", "my studio", ""},
		{"non-ascii", "stüdio", ""},
		{"invalid utf-8", "studio\xff", ""},
		{"shell punctuation", "studio;id", ""},
		{"path", "../studio", ""},
	} {
		if got := cleanHostname(tt.in); got != tt.want {
			t.Errorf("%s: cleanHostname(%q) = %q, want %q", tt.name, tt.in, got, tt.want)
		}
	}
}

func TestPeerSuppliedHostnamesAreCleaned(t *testing.T) {
	fingerprint := strings.Repeat("a", 64)
	for _, tt := range []struct{ advertised, want string }{
		{"studio1", "studio1"},
		{"\x1b[2Jstudio1", ""},
		{strings.Repeat("a", maxHostname+1), ""},
	} {
		got, boot, hostname, ok := parseAdvertisement(advertisement(fingerprint, testBoot, tt.advertised))
		if !ok || got != fingerprint || boot != testBoot {
			t.Fatalf("advertisement naming %q was not parsed: %s %s %v", tt.advertised, got, boot, ok)
		}
		if hostname != tt.want {
			t.Errorf("advertised name %q was taken as %q, want %q", tt.advertised, hostname, tt.want)
		}
	}
}
