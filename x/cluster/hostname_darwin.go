package cluster

import (
	"os/exec"
	"strings"
	"sync"
)

// localHostname is the Mac's local network name from Sharing settings. The
// kernel host name comes from the network's DHCP and can be the same on every
// Mac, such as Mac.localdomain.
var localHostname = sync.OnceValue(func() string {
	out, err := exec.Command("/usr/sbin/scutil", "--get", "LocalHostName").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
})
