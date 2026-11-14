package cluster

import (
	"syscall"

	"golang.org/x/sys/unix"
)

func bindToDevice(socket syscall.RawConn, device string) error {
	var bindErr error
	if err := socket.Control(func(fd uintptr) {
		bindErr = unix.SetsockoptString(int(fd), unix.SOL_SOCKET, unix.SO_BINDTODEVICE, device)
	}); err != nil {
		return err
	}
	return bindErr
}
