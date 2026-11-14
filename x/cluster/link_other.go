//go:build !linux && !darwin

package cluster

// probeLinks has no adapter on this platform. Platforms supply their own
// private-link probe rather than guessing from interface names.
func probeLinks(bool) ([]Link, error) { return nil, ErrUnsupported }
