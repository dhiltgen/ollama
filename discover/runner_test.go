package discover

import (
	"context"
	"errors"
	"maps"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func TestFilterOverlapByLibrary(t *testing.T) {
	type testcase struct {
		name string
		inp  map[string]map[string]map[string]int
		exp  []bool
	}
	for _, tc := range []testcase{
		{
			name: "empty",
			inp:  map[string]map[string]map[string]int{},
			exp:  []bool{}, // needs deletion
		},
		{
			name: "single no overlap",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
				},
			},
			exp: []bool{false},
		},
		{
			name: "100% overlap pick 2nd",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 2,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 3,
					},
				},
			},
			exp: []bool{true, true, false, false},
		},
		{
			name: "100% overlap pick 1st",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 2,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 3,
					},
				},
			},
			exp: []bool{false, false, true, true},
		},
		{
			name: "partial overlap pick older",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 1,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 2,
					},
				},
			},
			exp: []bool{true, false, false},
		},
		{
			name: "no overlap",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
					"cuda_v12": {
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
				},
			},
			exp: []bool{false, false},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			needsDelete := make([]bool, len(tc.exp))
			filterOverlapByLibrary(tc.inp, needsDelete)
			for i, exp := range tc.exp {
				if needsDelete[i] != exp {
					t.Fatalf("expected: %v\ngot: %v", tc.exp, needsDelete)
				}
			}
		})
	}
}

func TestRecordPersistentRunnerEnv(t *testing.T) {
	devices := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "Metal", ID: "0"}},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "1"}},
	}

	recordPersistentRunnerEnv(devices, map[string]string{
		"GGML_METAL_TENSOR_DISABLE": "1",
		"CUDA_VISIBLE_DEVICES":      "1",
	})

	if got := devices[0].RunnerEnvOverrides["GGML_METAL_TENSOR_DISABLE"]; got != "1" {
		t.Fatalf("Metal RunnerEnvOverrides = %q, want %q", got, "1")
	}

	if _, ok := devices[0].RunnerEnvOverrides["CUDA_VISIBLE_DEVICES"]; ok {
		t.Fatal("unexpected CUDA_VISIBLE_DEVICES in Metal RunnerEnvOverrides")
	}

	if devices[1].RunnerEnvOverrides != nil {
		t.Fatalf("unexpected RunnerEnvOverrides recorded for non-Metal device: %#v", devices[1].RunnerEnvOverrides)
	}
}

func TestFilterIntegratedGPUs(t *testing.T) {
	devices := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, Description: "NVIDIA integrated", Integrated: true},
		{DeviceID: ml.DeviceID{Library: "Metal", ID: "0"}, Description: "Apple GPU", Integrated: true},
		{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"}, Description: "AMD Radeon(TM) Graphics", Integrated: true},
		{DeviceID: ml.DeviceID{Library: "ROCm", ID: "0"}, Description: "AMD Radeon 780M", Integrated: true, GFXTarget: "gfx1103"},
		{DeviceID: ml.DeviceID{Library: "ROCm", ID: "1"}, Description: "AMD Radeon 8060S Graphics", Integrated: true, GFXTarget: "gfx1151"},
		{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "1"}, Description: "AMD Radeon RX 6800"},
	}

	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		t.Setenv("OLLAMA_IGPU_ENABLE", "false")
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{
			{Library: "CUDA", ID: "0"},
			{Library: "Metal", ID: "0"},
			{Library: "Vulkan", ID: "0"},
			{Library: "ROCm", ID: "0"},
			{Library: "ROCm", ID: "1"},
			{Library: "Vulkan", ID: "1"},
		}
		assertDeviceIDs(t, got, want)
		return
	}

	t.Run("auto admits only allowlisted integrated GPUs", func(t *testing.T) {
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{
			{Library: "CUDA", ID: "0"},
			{Library: "ROCm", ID: "1"},
			{Library: "Vulkan", ID: "1"},
		}
		assertDeviceIDs(t, got, want)
	})

	t.Run("explicit true admits all integrated GPUs", func(t *testing.T) {
		t.Setenv("OLLAMA_IGPU_ENABLE", "true")
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{
			{Library: "CUDA", ID: "0"},
			{Library: "Metal", ID: "0"},
			{Library: "Vulkan", ID: "0"},
			{Library: "ROCm", ID: "0"},
			{Library: "ROCm", ID: "1"},
			{Library: "Vulkan", ID: "1"},
		}
		assertDeviceIDs(t, got, want)
	})

	t.Run("explicit false drops integrated GPUs", func(t *testing.T) {
		t.Setenv("OLLAMA_IGPU_ENABLE", "false")
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{{Library: "Vulkan", ID: "1"}}
		assertDeviceIDs(t, got, want)
	})
}

func assertDeviceIDs(t *testing.T, got []ml.DeviceInfo, want []ml.DeviceID) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d devices, want %d: %#v", len(got), len(want), got)
	}
	for i := range want {
		if got[i].DeviceID != want[i] {
			t.Fatalf("device %d = %#v, want %#v", i, got[i].DeviceID, want[i])
		}
	}
}

func TestRemapFilterIDForUserVisibleDevices(t *testing.T) {
	tests := []struct {
		name       string
		env        map[string]string
		device     ml.DeviceInfo
		wantID     string
		wantFilter string
	}{
		{
			name: "cuda numeric parent filter",
			env:  map[string]string{"CUDA_VISIBLE_DEVICES": "1"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				FilterID: "0",
			},
			wantID:     "0",
			wantFilter: "1",
		},
		{
			name: "cuda uuid parent filter",
			env:  map[string]string{"CUDA_VISIBLE_DEVICES": "GPU-f3a94ab8-b31d-61ff-9fbb-ce91ac1cdd95"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				FilterID: "0",
			},
			wantID:     "0",
			wantFilter: "GPU-f3a94ab8-b31d-61ff-9fbb-ce91ac1cdd95",
		},
		{
			name: "rocm hip parent filter",
			env:  map[string]string{"HIP_VISIBLE_DEVICES": "2,0"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "ROCm", ID: "1"},
				FilterID: "1",
			},
			wantID:     "1",
			wantFilter: "0",
		},
		{
			name: "vulkan parent filter",
			env:  map[string]string{"GGML_VK_VISIBLE_DEVICES": "1"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"},
				FilterID: "0",
			},
			wantID:     "0",
			wantFilter: "1",
		},
		{
			name: "no parent filter keeps internal filter id",
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				FilterID: "3",
			},
			wantID:     "0",
			wantFilter: "3",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for key, value := range tt.env {
				t.Setenv(key, value)
			}

			remapFilterIDForUserVisibleDevices(&tt.device)

			if tt.device.ID != tt.wantID {
				t.Fatalf("ID = %q, want %q", tt.device.ID, tt.wantID)
			}
			if tt.device.FilterID != tt.wantFilter {
				t.Fatalf("FilterID = %q, want %q", tt.device.FilterID, tt.wantFilter)
			}
		})
	}
}

func TestNormalizeROCmDiscoveryEnv(t *testing.T) {
	tests := []struct {
		name        string
		env         map[string]string
		extra       map[string]string
		wantROCR    string
		wantSource  string
		wantOrdinal string
		wantSame    bool
	}{
		{
			name:        "hip becomes rocr",
			env:         map[string]string{"HIP_VISIBLE_DEVICES": "2"},
			wantROCR:    "2",
			wantSource:  "HIP_VISIBLE_DEVICES",
			wantOrdinal: "0",
		},
		{
			name:        "gpu ordinal becomes rocr",
			env:         map[string]string{"GPU_DEVICE_ORDINAL": "3"},
			wantROCR:    "3",
			wantSource:  "GPU_DEVICE_ORDINAL",
			wantOrdinal: "0",
		},
		{
			name:        "cuda numeric becomes rocr",
			env:         map[string]string{"CUDA_VISIBLE_DEVICES": "2,0"},
			wantROCR:    "2,0",
			wantSource:  "CUDA_VISIBLE_DEVICES",
			wantOrdinal: "0,1",
		},
		{
			name:     "rocr wins",
			env:      map[string]string{"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "2"},
			wantSame: true,
		},
		{
			name:     "cuda uuid does not become rocr",
			env:      map[string]string{"CUDA_VISIBLE_DEVICES": "GPU-f3a94ab8-b31d-61ff-9fbb-ce91ac1cdd95"},
			wantSame: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for key, value := range tt.env {
				t.Setenv(key, value)
			}

			got := normalizeDiscoveryEnvForGOOS("linux", []string{"/lib/ollama", "/lib/ollama/rocm_v7_2"}, tt.extra)

			if tt.wantSame {
				if got != nil && got["ROCR_VISIBLE_DEVICES"] != "" {
					t.Fatalf("ROCR_VISIBLE_DEVICES = %q, want unset", got["ROCR_VISIBLE_DEVICES"])
				}
				return
			}
			if got["ROCR_VISIBLE_DEVICES"] != tt.wantROCR {
				t.Fatalf("ROCR_VISIBLE_DEVICES = %q, want %q", got["ROCR_VISIBLE_DEVICES"], tt.wantROCR)
			}
			if got[tt.wantSource] != tt.wantOrdinal {
				t.Fatalf("%s = %q, want %q", tt.wantSource, got[tt.wantSource], tt.wantOrdinal)
			}
		})
	}
}

func TestBootstrapDevicesWithStatusWatchdogReturnsResult(t *testing.T) {
	want := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}}}
	devices, _, err := runBootstrapDevicesWithStatusWatchdog(
		t.Context(),
		[]string{"/lib/ollama", "/lib/ollama/cuda_v12"},
		nil,
		func(context.Context, []string, map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
			return want, nil, nil
		},
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(devices) != 1 || devices[0].DeviceID != want[0].DeviceID {
		t.Fatalf("devices = %#v, want %#v", devices, want)
	}
}

func TestBootstrapDevicesWithStatusWatchdogReturnsOnDeadline(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()

	started := make(chan struct{})
	release := make(chan struct{})
	finished := make(chan struct{})

	_, _, err := runBootstrapDevicesWithStatusWatchdog(
		ctx,
		[]string{"/lib/ollama", "/lib/ollama/rocm_v7_2"},
		nil,
		func(context.Context, []string, map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
			close(started)
			defer close(finished)
			<-release
			return nil, nil, nil
		},
	)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want context deadline exceeded", err)
	}
	close(release)

	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("discovery function was not called")
	}
	select {
	case <-finished:
	case <-time.After(time.Second):
		t.Fatal("discovery function did not finish after release")
	}
}

const (
	testCUDADir   = "/lib/ollama/cuda_v12"
	testROCmDir   = "/lib/ollama/rocm"
	testVulkanDir = "/lib/ollama/vulkan"
)

// gpu is a 24564 MiB device with freeMiB free. With a dir it is a device
// bootstrap discovered there; without, one a listing or a runner reports.
func gpu(name, dir string, freeMiB uint64) ml.DeviceInfo {
	library := strings.TrimRight(name, "0123456789")
	dev := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: strings.TrimPrefix(name, library), Library: library},
		Name:        name,
		Description: "NVIDIA GeForce RTX 4090",
		TotalMemory: 24564 * format.MebiByte,
		FreeMemory:  freeMiB * format.MebiByte,
	}
	if dir != "" {
		dev.LibraryPath = []string{ml.LibOllamaPath, dir}
	}
	return dev
}

// setDiscovered makes discovered the devices bootstrap found.
func setDiscovered(t *testing.T, discovered []ml.DeviceInfo) {
	t.Helper()
	deviceMu.Lock()
	defer deviceMu.Unlock()
	oldDevices, oldLibDirs := devices, libDirs
	t.Cleanup(func() {
		deviceMu.Lock()
		defer deviceMu.Unlock()
		devices, libDirs = oldDevices, oldLibDirs
	})
	devices = slices.Clone(discovered)
	libDirs = make(map[string]struct{})
	for _, dev := range devices {
		if dir := dev.LibraryPath[len(dev.LibraryPath)-1]; dir != ml.LibOllamaPath {
			libDirs[dir] = struct{}{}
		}
	}
	if len(libDirs) == 0 {
		libDirs[""] = struct{}{}
	}
}

// refreshedMiB refreshes free memory and returns what each device now has free.
func refreshedMiB(t *testing.T, runners []ml.FilteredRunnerDiscovery, list deviceLister) []uint64 {
	t.Helper()
	deviceMu.Lock()
	defer deviceMu.Unlock()
	refreshFreeMemory(t.Context(), runners, list)
	free := make([]uint64, len(devices))
	for i, dev := range devices {
		free[i] = dev.FreeMemory / format.MebiByte
	}
	return free
}

// loadedRunner reports the free memory it saw on its devices when it loaded.
type loadedRunner []ml.DeviceInfo

func (r loadedRunner) GetPort() int    { return 0 }
func (r loadedRunner) HasExited() bool { return false }

func (r loadedRunner) GetActiveDeviceIDs() []ml.DeviceID {
	ids := make([]ml.DeviceID, len(r))
	for i, dev := range r {
		ids[i] = dev.DeviceID
	}
	return ids
}

func (r loadedRunner) GetDeviceInfos(context.Context) []ml.DeviceInfo {
	return r
}

func TestRefreshFreeMemory(t *testing.T) {
	resized := gpu("CUDA1", "", 22000)
	resized.TotalMemory = 16384 * format.MebiByte
	replaced := gpu("CUDA1", "", 22000)
	replaced.Description = "NVIDIA GeForce RTX 3090"
	// Filtering renumbers the devices bootstrap keeps; a listing is unfiltered.
	renumbered := gpu("ROCm1", testROCmDir, 8000)
	renumbered.ID, renumbered.FilterID = "0", "1"

	cuda := []ml.DeviceInfo{gpu("CUDA0", testCUDADir, 8000), gpu("CUDA1", testCUDADir, 8000)}
	mixed := []ml.DeviceInfo{gpu("CUDA0", testCUDADir, 8000), gpu("Vulkan0", testVulkanDir, 8000)}

	tests := []struct {
		name    string
		devices []ml.DeviceInfo
		// listings is what each library directory lists; the others fail to list.
		listings map[string][]ml.DeviceInfo
		// runner is the free memory a loaded runner saw when it loaded.
		runner  loadedRunner
		wantMiB []uint64
	}{
		{
			name:     "memory another process released",
			devices:  cuda,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000), gpu("CUDA1", "", 22000)}},
			wantMiB:  []uint64{24000, 22000},
		},
		{
			name:     "memory another process took",
			devices:  cuda,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 500), gpu("CUDA1", "", 8000)}},
			wantMiB:  []uint64{500, 8000},
		},
		{
			name:     "listing over a loaded runner's snapshot",
			devices:  cuda,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000), gpu("CUDA1", "", 22000)}},
			runner:   loadedRunner{gpu("CUDA0", "", 6000), gpu("CUDA1", "", 6000)},
			wantMiB:  []uint64{24000, 22000},
		},
		{
			name:    "loaded runner when the listing fails",
			devices: cuda,
			runner:  loadedRunner{gpu("CUDA0", "", 6000), gpu("CUDA1", "", 6000)},
			wantMiB: []uint64{6000, 6000},
		},
		{
			name:    "old values when nothing reports",
			devices: cuda,
			wantMiB: []uint64{8000, 8000},
		},
		{
			name:     "listing without a discovered device",
			devices:  cuda,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000)}},
			wantMiB:  []uint64{8000, 8000},
		},
		{
			name:     "listing with a resized device",
			devices:  cuda,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000), resized}},
			wantMiB:  []uint64{8000, 8000},
		},
		{
			name:     "listing with a replaced device",
			devices:  cuda,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000), replaced}},
			wantMiB:  []uint64{8000, 8000},
		},
		{
			name:     "listing with a repeated name",
			devices:  cuda,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000), gpu("CUDA1", "", 22000), gpu("CUDA1", "", 20000)}},
			wantMiB:  []uint64{8000, 8000},
		},
		{
			name:     "listing with a device bootstrap dropped",
			devices:  cuda[1:],
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000), gpu("CUDA1", "", 22000)}},
			wantMiB:  []uint64{22000},
		},
		{
			name:     "device renumbered after bootstrap dropped another",
			devices:  []ml.DeviceInfo{renumbered},
			listings: map[string][]ml.DeviceInfo{testROCmDir: {gpu("ROCm0", "", 24000), gpu("ROCm1", "", 22000)}},
			wantMiB:  []uint64{22000},
		},
		{
			name:    "each directory from its own listing",
			devices: mixed,
			listings: map[string][]ml.DeviceInfo{
				testCUDADir:   {gpu("CUDA0", "", 24000)},
				testVulkanDir: {gpu("Vulkan0", "", 12000)},
			},
			wantMiB: []uint64{24000, 12000},
		},
		{
			name:     "loaded runner only where the listing fails",
			devices:  mixed,
			listings: map[string][]ml.DeviceInfo{testCUDADir: {gpu("CUDA0", "", 24000)}},
			runner:   loadedRunner{gpu("CUDA0", "", 6000), gpu("Vulkan0", "", 6000)},
			wantMiB:  []uint64{24000, 6000},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setDiscovered(t, tt.devices)
			var runners []ml.FilteredRunnerDiscovery
			if tt.runner != nil {
				runners = append(runners, tt.runner)
			}
			got := refreshedMiB(t, runners, func(_ context.Context, dirs []string, _ map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
				listed, ok := tt.listings[dirs[len(dirs)-1]]
				if !ok {
					return nil, nil, errors.New("no devices listed")
				}
				return listed, nil, nil
			})
			if !slices.Equal(got, tt.wantMiB) {
				t.Fatalf("free MiB = %v, want %v", got, tt.wantMiB)
			}
		})
	}
}

func TestRefreshListsTheWayBootstrapDid(t *testing.T) {
	metal := gpu("Metal", "", 8000)
	metal.LibraryPath = []string{ml.LibOllamaPath}
	metal.RunnerEnvOverrides = map[string]string{"GGML_METAL_TENSOR_DISABLE": "1"}

	tests := []struct {
		name     string
		devices  []ml.DeviceInfo
		wantDirs []string
		wantEnv  map[string]string
	}{
		{
			name: "nothing discovered",
		},
		{
			name:     "library directory",
			devices:  []ml.DeviceInfo{gpu("CUDA0", testCUDADir, 8000)},
			wantDirs: []string{ml.LibOllamaPath, testCUDADir},
		},
		{
			name:     "default directory with a runner override",
			devices:  []ml.DeviceInfo{metal},
			wantDirs: []string{ml.LibOllamaPath},
			wantEnv:  metal.RunnerEnvOverrides,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setDiscovered(t, tt.devices)
			var dirs []string
			var env map[string]string
			refreshedMiB(t, nil, func(_ context.Context, libDirs []string, extraEnvs map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
				dirs, env = libDirs, extraEnvs
				return nil, nil, errors.New("no devices listed")
			})
			if !slices.Equal(dirs, tt.wantDirs) {
				t.Errorf("listed %v, want %v", dirs, tt.wantDirs)
			}
			if !maps.Equal(env, tt.wantEnv) {
				t.Errorf("listed with %v, want %v", env, tt.wantEnv)
			}
		})
	}
}

func TestRefreshMatchesWhatBootstrapParsed(t *testing.T) {
	const (
		bootstrap = "Available devices:\n" +
			"  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 8000 MiB free)\n" +
			"  CUDA1: NVIDIA GeForce RTX 4090 (24564 MiB, 8000 MiB free)\n"
		later = "Available devices:\n" +
			"  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 500 MiB free)\n" +
			"  CUDA1: NVIDIA GeForce RTX 4090 (24564 MiB, 23592 MiB free)\n"
	)
	discovered := parseLlamaServerDevicesWithNative(bootstrap, "", []string{ml.LibOllamaPath, testCUDADir}, nil)
	if len(discovered) != 2 {
		t.Fatalf("bootstrap parsed %+v, want two devices", discovered)
	}
	setDiscovered(t, discovered)
	got := refreshedMiB(t, nil, func(context.Context, []string, map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
		return parseListedDevices(later), nil, nil
	})
	if want := []uint64{500, 23592}; !slices.Equal(got, want) {
		t.Fatalf("free MiB = %v, want %v", got, want)
	}
}

func TestRefreshReportsWhyAListingWentUnused(t *testing.T) {
	unlisted := errors.New("no devices listed")
	tests := []struct {
		name   string
		listed []ml.DeviceInfo
		err    error
		want   error
	}{
		{name: "used", listed: []ml.DeviceInfo{gpu("CUDA0", "", 24000)}},
		{name: "failed", err: unlisted, want: unlisted},
		{name: "changed", listed: []ml.DeviceInfo{gpu("CUDA1", "", 24000)}, want: errListingChanged},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setDiscovered(t, []ml.DeviceInfo{gpu("CUDA0", testCUDADir, 8000)})
			deviceMu.Lock()
			defer deviceMu.Unlock()
			_, failure := refreshFromListings(t.Context(), func(context.Context, []string, map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
				return tt.listed, nil, tt.err
			})
			if !errors.Is(failure, tt.want) {
				t.Errorf("failure = %v, want %v", failure, tt.want)
			}
		})
	}
	t.Run("each directory", func(t *testing.T) {
		setDiscovered(t, []ml.DeviceInfo{gpu("CUDA0", testCUDADir, 8000), gpu("Vulkan0", testVulkanDir, 8000)})
		deviceMu.Lock()
		defer deviceMu.Unlock()
		_, failure := refreshFromListings(t.Context(), func(_ context.Context, dirs []string, _ map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
			if slices.Contains(dirs, testCUDADir) {
				return nil, nil, unlisted
			}
			return []ml.DeviceInfo{gpu("Vulkan1", "", 12000)}, nil, nil
		})
		if !errors.Is(failure, unlisted) || !errors.Is(failure, errListingChanged) {
			t.Errorf("failure = %v, want both directories' reasons", failure)
		}
	})
}
