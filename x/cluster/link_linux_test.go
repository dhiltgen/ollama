package cluster

import (
	"maps"
	"strings"
	"testing"
)

func TestDefaultRoutes(t *testing.T) {
	zero := strings.Repeat("0", 32)
	v6Row := func(destination, prefix, iface string) string {
		return destination + " " + prefix + " " + zero + " 00 " + zero + " 00000400 00000001 00000000 00000003 " + iface + "\n"
	}
	for _, tt := range []struct {
		name  string
		row   func([]string) string
		table string
		want  map[string]bool
	}{
		{
			name: "ipv4",
			row:  defaultRouteV4,
			table: "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n" +
				"eth0\t00000000\t0100A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n" +
				"eth1\t0000FEA9\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n" +
				"eth2\t00000000\t00000000\t0001\t0\t0\t0\t000000FF\t0\t0\t0\n",
			want: map[string]bool{"eth0": true},
		},
		{
			name: "ipv6",
			row:  defaultRouteV6,
			table: v6Row("fe80"+strings.Repeat("0", 28), "40", "eth1") +
				v6Row(zero, "00", "eth0") +
				v6Row(zero, "80", "eth2") +
				"short row\n",
			want: map[string]bool{"eth0": true},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			routed := map[string]bool{}
			if err := defaultRoutes(strings.NewReader(tt.table), tt.row, routed); err != nil {
				t.Fatal(err)
			}
			if !maps.Equal(routed, tt.want) {
				t.Errorf("default-route interfaces = %v, want %v", routed, tt.want)
			}
		})
	}
}
