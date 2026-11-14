package cluster

import (
	"testing"
	"time"
)

func TestRankPrepareIsIdempotentPerRun(t *testing.T) {
	var ranks rankReservations
	spec := testSpec()
	blobs := map[string]struct{}{"model-blob": {}}
	if err := ranks.prepare("peer-a", spec, blobs); err != nil {
		t.Fatal(err)
	}
	if !ranks.allowsBlob("peer-a", "model-blob") || ranks.allowsBlob("peer-b", "model-blob") {
		t.Fatal("prepared blob was assigned to the wrong peer")
	}
	secondRank := spec
	secondRank.Rank = 0
	if err := ranks.prepare("peer-a", secondRank, nil); err != nil {
		t.Fatalf("second local rank in the same run failed: %v", err)
	}
	badSecondRank := secondRank
	badSecondRank.ContextLength = 8192
	if err := ranks.prepare("peer-a", badSecondRank, nil); err == nil {
		t.Fatal("same run accepted inconsistent context length")
	}
	if err := ranks.prepare("peer-a", spec, blobs); err != nil {
		t.Fatalf("retry of the same prepare failed: %v", err)
	}
	changed := spec
	changed.ModelDigest = "sha256:other"
	if err := ranks.prepare("peer-a", changed, nil); err == nil {
		t.Fatal("same run ID accepted different model")
	}
	if err := ranks.prepare("peer-b", spec, nil); err == nil {
		t.Fatal("another peer claimed the same rank")
	}
	// On a primary, each peer of a split prepares its own rank's blobs.
	split := spec
	split.RunID, split.WorldSize, split.Rank = "run-3", 3, 1
	if err := ranks.prepare("peer-c", split, nil); err != nil {
		t.Fatal(err)
	}
	second := split
	second.Rank = 2
	if err := ranks.prepare("peer-d", second, nil); err != nil {
		t.Fatalf("a second peer of the same run could not prepare its rank: %v", err)
	}
	inconsistent := split
	inconsistent.Rank, inconsistent.WorldSize = 0, 2
	if err := ranks.prepare("peer-e", inconsistent, nil); err == nil {
		t.Fatal("a rank of the same run prepared a different world size")
	}
	for _, peer := range []string{"peer-c", "peer-d"} {
		if err := ranks.abort(peer, split.RunID); err != nil {
			t.Fatal(err)
		}
	}
	// The scheduler decides whether a device has room for another run's rank.
	other := spec
	other.RunID = "run-2"
	if err := ranks.prepare("peer-b", other, nil); err != nil {
		t.Fatalf("another run's rank on the same device: %v", err)
	}
	if err := ranks.abort("peer-b", spec.RunID); err != nil || !ranks.allowsBlob("peer-a", "model-blob") {
		t.Fatal("another peer aborted the run")
	}
	if err := ranks.abort("peer-b", other.RunID); err != nil {
		t.Fatal(err)
	}
	if err := ranks.abort("peer-a", spec.RunID); err != nil {
		t.Fatal(err)
	}
	if len(ranks.runs) != 0 {
		t.Fatalf("abort left %d local ranks prepared", len(ranks.runs))
	}
	if ranks.allowsBlob("peer-a", "model-blob") {
		t.Fatal("aborted rank still permits blob reads")
	}
	if err := ranks.abort("peer-a", spec.RunID); err != nil {
		t.Fatalf("retry of abort failed: %v", err)
	}
	if err := ranks.prepare("peer-b", other, nil); err != nil {
		t.Fatalf("released device remained reserved: %v", err)
	}
}

func TestRankPrepareExpires(t *testing.T) {
	var ranks rankReservations
	spec := testSpec()
	if err := ranks.prepare("peer-a", spec, map[string]struct{}{"model-blob": {}}); err != nil {
		t.Fatal(err)
	}
	ranks.mu.Lock()
	ranks.expire(time.Now().Add(time.Minute))
	ranks.mu.Unlock()
	if ranks.allowsBlob("peer-a", "model-blob") {
		t.Fatal("expired rank still permits blob reads")
	}
	spec.RunID = "run-2"
	if err := ranks.prepare("peer-b", spec, nil); err != nil {
		t.Fatalf("expired reservation still held the device: %v", err)
	}
}

func TestRunningRankRequiresRenewalAndExpires(t *testing.T) {
	var ranks rankReservations
	spec := testSpec()
	if err := ranks.start("peer-a", spec); err == nil {
		t.Fatal("unprepared rank started")
	}
	if err := ranks.prepare("peer-a", spec, nil); err != nil {
		t.Fatal(err)
	}
	if err := ranks.start("peer-b", spec); err == nil {
		t.Fatal("another peer started the rank")
	}
	if err := ranks.start("peer-a", spec); err != nil {
		t.Fatal(err)
	}
	if err := ranks.prepare("peer-a", spec, nil); err == nil {
		t.Fatal("running rank accepted prepare instead of renewal")
	}
	if err := ranks.renew("peer-b", spec.RunID); err == nil {
		t.Fatal("another peer renewed the rank")
	}
	if err := ranks.renew("peer-a", spec.RunID); err != nil {
		t.Fatal(err)
	}
	if !ranks.running("peer-a", spec.RunID) {
		t.Fatal("renewed rank is not running")
	}
	ranks.mu.Lock()
	reservation := ranks.runs[rankKey{runID: spec.RunID, rank: spec.Rank}]
	reservation.expires = time.Now().Add(-time.Second)
	ranks.runs[rankKey{runID: spec.RunID, rank: spec.Rank}] = reservation
	ranks.mu.Unlock()
	expired := ranks.expiredRunning(time.Now())
	if len(expired) != 1 || expired[0].owner != "peer-a" || expired[0].key.runID != spec.RunID {
		t.Fatalf("expired running ranks = %+v", expired)
	}
	if ranks.running("peer-a", spec.RunID) {
		t.Fatal("expired rank is still running")
	}
}
