//go:build !linux && !darwin

package cluster

import (
	"errors"
	"syscall"
)

func bindToDevice(syscall.RawConn, string) error {
	return errors.New("private-link socket binding is not supported on this platform")
}
