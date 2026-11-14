package cluster

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"errors"
	"strings"
	"testing"
)

func TestSplitLoadYieldsToALowerKey(t *testing.T) {
	_, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	identity, err := newIdentity(key)
	if err != nil {
		t.Fatal(err)
	}
	node := &Node{identity: identity}
	self := identity.Fingerprint()
	lower, higher := strings.Repeat("0", len(self)), strings.Repeat("f", len(self))
	closed := func(ch <-chan struct{}) bool {
		select {
		case <-ch:
			return true
		default:
			return false
		}
	}

	// A rank start from a higher key waits behind this device's load.
	ctx, end := node.BeginSplitLoad(t.Context())
	done := node.yieldTo(higher)
	if err := context.Cause(ctx); err != nil {
		t.Fatalf("load yielded to a higher key: %v", err)
	}
	if !closed(node.Yielded()) {
		t.Fatal("a load that yielded to nothing has something to wait for")
	}
	done()

	// One from a lower key ends it.
	done = node.yieldTo(lower)
	if err := context.Cause(ctx); !errors.Is(err, ErrYield) {
		t.Fatalf("load cause = %v, want %v", err, ErrYield)
	}
	end()
	also := node.yieldTo(lower)
	yielded := node.Yielded()

	// A load begun while that rank start still waits yields at once.
	ctx, end = node.BeginSplitLoad(t.Context())
	if err := context.Cause(ctx); !errors.Is(err, ErrYield) {
		t.Fatalf("load begun behind a waiting rank start: cause %v", err)
	}
	end()
	done()
	if closed(yielded) {
		t.Fatal("the yield ended while a rank start still waits")
	}
	also()
	if !closed(yielded) || !closed(node.Yielded()) {
		t.Fatal("the yield outlived the rank starts it was for")
	}

	ctx, end = node.BeginSplitLoad(t.Context())
	defer end()
	if err := context.Cause(ctx); err != nil {
		t.Fatalf("load after the rank start finished: %v", err)
	}
}
