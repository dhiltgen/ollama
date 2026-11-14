//go:build !darwin

package cluster

func localHostname() string { return "" }
