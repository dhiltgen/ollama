package cluster

import (
	"os"
	"strings"
)

const maxHostname = 64

// Hostname is this machine's name as peers display it: the host name up to
// the first dot.
func Hostname() string {
	name := localHostname()
	if name == "" {
		var err error
		if name, err = os.Hostname(); err != nil {
			return ""
		}
	}
	name, _, _ = strings.Cut(name, ".")
	return cleanHostname(name)
}

// cleanHostname returns a peer-supplied name only when it is safe to print
// and to match against: a short run of letters, digits, '-', '.', and '_'.
func cleanHostname(name string) string {
	if len(name) > maxHostname {
		return ""
	}
	for i := range len(name) {
		c := name[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9', c == '-', c == '.', c == '_':
		default:
			return ""
		}
	}
	return name
}

// ShortFingerprint is the prefix of a device key shown beside a hostname.
func ShortFingerprint(fingerprint string) string {
	return fingerprint[:min(8, len(fingerprint))]
}
