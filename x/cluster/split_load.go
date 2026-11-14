package cluster

import (
	"context"
	"errors"
	"sync"
)

// ErrYield ends this device's split load so that a peer's rank load can go
// first; the scheduler queues the load again behind it.
var ErrYield = errors.New("yielding to a peer's split load")

// splitLoads tracks this device's split load as primary. A rank start waits
// in the peer's scheduler, so two devices loading splits that need each other
// would each block on the other. The device with the higher key yields.
type splitLoads struct {
	mu      sync.Mutex
	cancel  context.CancelCauseFunc
	waiting int           // rank starts from lower keys waiting here
	settled chan struct{} // closed when the last of them is done
}

// BeginSplitLoad marks a split load as primary for the life of the returned
// context, which ends with ErrYield if a rank start from a peer with a lower
// key is or comes waiting here. Call end when the load returns.
func (node *Node) BeginSplitLoad(ctx context.Context) (_ context.Context, end func()) {
	ctx, cancel := context.WithCancelCause(ctx)
	node.splits.mu.Lock()
	node.splits.cancel = cancel
	if node.splits.waiting > 0 {
		cancel(ErrYield)
	}
	node.splits.mu.Unlock()
	return ctx, func() {
		node.splits.mu.Lock()
		node.splits.cancel = nil
		node.splits.mu.Unlock()
		cancel(nil)
	}
}

// Yielded returns a channel that is closed once no rank start that this
// device's split loads yield to is waiting here.
func (node *Node) Yielded() <-chan struct{} {
	node.splits.mu.Lock()
	defer node.splits.mu.Unlock()
	if node.splits.waiting == 0 {
		settled := make(chan struct{})
		close(settled)
		return settled
	}
	return node.splits.settled
}

// yieldTo is held while a rank start from owner waits here.
func (node *Node) yieldTo(owner string) (done func()) {
	if owner >= node.identity.Fingerprint() {
		return func() {}
	}
	node.splits.mu.Lock()
	if node.splits.waiting == 0 {
		node.splits.settled = make(chan struct{})
	}
	node.splits.waiting++
	if node.splits.cancel != nil {
		node.splits.cancel(ErrYield)
	}
	node.splits.mu.Unlock()
	return func() {
		node.splits.mu.Lock()
		node.splits.waiting--
		if node.splits.waiting == 0 {
			close(node.splits.settled)
		}
		node.splits.mu.Unlock()
	}
}
