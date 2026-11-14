package cluster

import (
	"errors"
	"fmt"
	"sync"
	"time"
)

// RankSpec identifies one rank in a distributed run. Model and split inputs
// must be identical on every participant before a runner group can start.
type RankSpec struct {
	RunID         string `json:"run_id"`
	ModelDigest   string `json:"model_digest"`
	SplitVersion  int    `json:"split_version"`
	Backend       string `json:"backend"`
	WorldSize     int    `json:"world_size"`
	Rank          int    `json:"rank"`
	ContextLength int    `json:"context_length"`
}

func (spec RankSpec) validate() error {
	if spec.RunID == "" || spec.ModelDigest == "" || spec.Backend == "" ||
		spec.SplitVersion < 1 || spec.WorldSize < 2 || spec.Rank < 0 || spec.Rank >= spec.WorldSize || spec.ContextLength < 1 {
		return errors.New("invalid rank specification")
	}
	if spec.SplitVersion != SplitVersion {
		return fmt.Errorf("split version %d does not match this device's version %d; run the same Ollama version on every device", spec.SplitVersion, SplitVersion)
	}
	return nil
}

// SplitVersion is the layer-split protocol a run's ranks must share: version
// 2 is led by rank 0, which runs the model's last layers.
const SplitVersion = 2

// RankLease is how long a rank stays reserved or running without a renewal
// from its owner, and how long a peer counts as connected after its last
// authenticated answer.
const RankLease = 30 * time.Second

// BackendMLX is the only runner backend a rank can use.
const BackendMLX = "mlx"

// StageOf is where rank runs in the model's layer order in a split of size.
// Rank 0, the primary, forms the group and serves the model, so it runs the
// last stage, which leads; each peer runs the stage before its rank.
func StageOf(rank, size int) int {
	return (rank + size - 1) % size
}

type rankReservation struct {
	owner   string
	spec    RankSpec
	blobs   map[string]struct{}
	expires time.Time
	running bool
}

type rankKey struct {
	runID string
	rank  int
}

// rankReservations is the prepare/abort ledger for ranks served here. A
// reservation lives until abort or expiry; the scheduler decides whether the
// device has room, so one device may serve ranks of several runs.
type rankReservations struct {
	mu   sync.Mutex
	runs map[rankKey]rankReservation
}

func (r *rankReservations) prepare(owner string, spec RankSpec, blobs map[string]struct{}) error {
	if owner == "" {
		return errors.New("missing peer identity")
	}
	if err := spec.validate(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now()
	r.expire(now)
	key := rankKey{runID: spec.RunID, rank: spec.Rank}
	if existing, ok := r.runs[key]; ok {
		if existing.owner != owner || existing.spec != spec {
			return errors.New("rank is already prepared with different inputs")
		}
		if existing.running {
			return errors.New("running rank must use renewal")
		}
		existing.expires = now.Add(RankLease)
		existing.blobs = blobs
		r.runs[key] = existing
		return nil
	}
	// Ranks of one run can have different owners: on a primary, each peer
	// prepares its own rank to fetch that rank's blobs.
	for _, existing := range r.runs {
		if existing.spec.RunID == spec.RunID {
			if existing.spec.ModelDigest != spec.ModelDigest ||
				existing.spec.SplitVersion != spec.SplitVersion || existing.spec.Backend != spec.Backend ||
				existing.spec.WorldSize != spec.WorldSize || existing.spec.ContextLength != spec.ContextLength {
				return errors.New("ranks in the same run have different inputs")
			}
		}
	}
	if len(r.runs) >= 64 {
		return errors.New("too many prepared ranks")
	}
	if r.runs == nil {
		r.runs = make(map[rankKey]rankReservation)
	}
	r.runs[key] = rankReservation{owner: owner, spec: spec, blobs: blobs, expires: now.Add(RankLease)}
	return nil
}

func (r *rankReservations) start(owner string, spec RankSpec) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.expire(time.Now())
	key := rankKey{runID: spec.RunID, rank: spec.Rank}
	reservation, ok := r.runs[key]
	if !ok || reservation.owner != owner || reservation.spec != spec {
		return errors.New("rank was not prepared by this peer")
	}
	if reservation.running {
		return errors.New("rank is already running")
	}
	reservation.running = true
	reservation.expires = time.Now().Add(RankLease)
	r.runs[key] = reservation
	return nil
}

func (r *rankReservations) renew(owner, runID string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now()
	for key, reservation := range r.runs {
		if key.runID != runID || reservation.owner != owner {
			continue
		}
		if !now.Before(reservation.expires) {
			return errors.New("rank lease expired")
		}
		reservation.expires = now.Add(RankLease)
		r.runs[key] = reservation
		return nil
	}
	return errors.New("rank is not prepared by this peer")
}

func (r *rankReservations) expiredRunning(now time.Time) []rankKeyOwner {
	r.mu.Lock()
	defer r.mu.Unlock()
	var expired []rankKeyOwner
	for key, reservation := range r.runs {
		if reservation.running && !now.Before(reservation.expires) {
			expired = append(expired, rankKeyOwner{key: key, owner: reservation.owner})
			delete(r.runs, key)
		}
	}
	return expired
}

type rankKeyOwner struct {
	key   rankKey
	owner string
}

func (r *rankReservations) running(owner, runID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	for key, reservation := range r.runs {
		if key.runID == runID && reservation.owner == owner && reservation.running {
			return true
		}
	}
	return false
}

func (r *rankReservations) abort(owner, runID string) error {
	if owner == "" || runID == "" {
		return errors.New("missing peer identity or run ID")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	// Only the owner's ranks: other peers of the run may hold theirs here.
	for key, existing := range r.runs {
		if key.runID == runID && existing.owner == owner {
			delete(r.runs, key)
		}
	}
	return nil
}

func (r *rankReservations) allowsBlob(owner, digest string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.expire(time.Now())
	for _, reservation := range r.runs {
		if reservation.owner == owner {
			if _, ok := reservation.blobs[digest]; ok {
				return true
			}
		}
	}
	return false
}

func (r *rankReservations) allowsModel(owner, digest string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.expire(time.Now())
	for _, reservation := range r.runs {
		if reservation.owner == owner && reservation.spec.ModelDigest == digest {
			return true
		}
	}
	return false
}

func (r *rankReservations) expire(now time.Time) {
	for key, reservation := range r.runs {
		if !reservation.running && !now.Before(reservation.expires) {
			delete(r.runs, key)
		}
	}
}
