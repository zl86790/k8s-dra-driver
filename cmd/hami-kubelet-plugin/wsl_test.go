/*
Copyright The Kubernetes Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package main

import (
	"encoding/json"
	"errors"
	"maps"
	"os"
	"slices"
	"testing"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/NVIDIA/nvidia-container-toolkit/pkg/nvcdi"
	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/types"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/dynamic-resource-allocation/kubeletplugin"
	cdiapi "tags.cncf.io/container-device-interface/pkg/cdi"
	cdispec "tags.cncf.io/container-device-interface/specs-go"

	"github.com/Project-HAMi/k8s-dra-driver/pkg/featuregates"
)

const testWSL2GPUUUID = "GPU-F81D4FAE-7DEC-4D0A-A765-00A0C91E6BF6"

// setWSL2SupportForTest toggles the WSL2Support feature gate for the duration
// of the test.
func setWSL2SupportForTest(t *testing.T, enabled bool) {
	t.Helper()
	featuregatetesting.SetFeatureGateDuringTest(t, featuregates.FeatureGates(), featuregates.WSL2Support, enabled)
}

// A WSL2 GPU has no usable minor number: its name must come from the UUID and
// survive the checkpoint round-trip, while native naming is unchanged.
func TestGpuInfoCanonicalNameWithWSL2Support(t *testing.T) {
	setWSL2SupportForTest(t, true)

	live := &GpuInfo{UUID: testWSL2GPUUUID}
	prepared := &PreparedDevice{Gpu: &PreparedGpu{Info: live, Device: &CheckpointedDevice{DeviceName: live.CanonicalName()}}}
	require.Equal(t, "gpu-wsl-f81d4fae-7dec-4d0a-a765-00a0c91e6bf6", string(live.CanonicalName()))

	restored := &PreparedDevice{}
	require.NoError(t, json.Unmarshal(mustMarshal(t, prepared), restored))
	require.Equal(t, live.CanonicalName(), DeviceName(restored.CanonicalName()))
	require.Equal(t, live.CanonicalName(), restored.Gpu.Info.CanonicalName())

	setWSL2SupportForTest(t, false)
	require.Equal(t, "gpu-0", string(restored.Gpu.Info.CanonicalName()))
	require.Equal(t, "gpu-7", string((&GpuInfo{minor: 7}).CanonicalName()))
}

func TestWsl2IgnoreUnsupportedMinor(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
		ret     nvml.Return
		ignore  bool
	}{
		{name: "disabled: NOT_SUPPORTED is an error", enabled: false, ret: nvml.ERROR_NOT_SUPPORTED, ignore: false},
		{name: "enabled: NOT_SUPPORTED is tolerated", enabled: true, ret: nvml.ERROR_NOT_SUPPORTED, ignore: true},
		{name: "enabled: NO_PERMISSION is an error", enabled: true, ret: nvml.ERROR_NO_PERMISSION, ignore: false},
		{name: "enabled: GPU_IS_LOST is an error", enabled: true, ret: nvml.ERROR_GPU_IS_LOST, ignore: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setWSL2SupportForTest(t, tc.enabled)
			require.Equal(t, tc.ignore, wsl2IgnoreUnsupportedMinor(tc.ret))
		})
	}
}

func TestWsl2ValidateGPU(t *testing.T) {
	setWSL2SupportForTest(t, true)

	for _, tc := range []struct {
		name    string
		gpu     *GpuInfo
		wantErr string
	}{
		{name: "canonical UUID", gpu: &GpuInfo{UUID: testWSL2GPUUUID}},
		{name: "missing GPU- prefix", gpu: &GpuInfo{UUID: "f81d4fae-7dec-4d0a-a765-00a0c91e6bf6"}, wantErr: "missing"},
		{name: "not a UUID", gpu: &GpuInfo{UUID: "GPU-not-a-uuid"}, wantErr: "invalid NVIDIA GPU UUID"},
		{name: "not canonical", gpu: &GpuInfo{UUID: "GPU-f81d4fae7dec4d0aa76500a0c91e6bf6"}, wantErr: "canonical form"},
		{name: "MIG enabled", gpu: &GpuInfo{UUID: testWSL2GPUUUID, migEnabled: true}, wantErr: "MIG mode enabled"},
		{name: "module ID is not a partition", gpu: &GpuInfo{UUID: testWSL2GPUUUID, gpuModuleID: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := wsl2ValidateGPU(tc.gpu)
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

// The WSL CDI backend returns the same spec for any UUID: it may only be used
// when it is exactly one spec exposing /dev/dxg and nothing else.
func TestValidateWSLDeviceSpecs(t *testing.T) {
	dxg := &cdispec.DeviceNode{Path: wslDXGDevicePath}
	nvidia := &cdispec.DeviceNode{Path: "/dev/nvidia0"}
	spec := func(nodes ...*cdispec.DeviceNode) cdispec.Device {
		return cdispec.Device{Name: "all", ContainerEdits: cdispec.ContainerEdits{DeviceNodes: nodes}}
	}

	for _, tc := range []struct {
		name    string
		devs    []cdispec.Device
		wantErr string
	}{
		{name: "single dxg spec", devs: []cdispec.Device{spec(dxg)}},
		{name: "empty", devs: nil, wantErr: "expected exactly one CDI device spec, got 0"},
		{name: "multiple", devs: []cdispec.Device{spec(dxg), spec(dxg)}, wantErr: "expected exactly one CDI device spec, got 2"},
		{name: "without dxg", devs: []cdispec.Device{spec()}, wantErr: "does not expose /dev/dxg"},
		{name: "extra GPU node", devs: []cdispec.Device{spec(dxg, nvidia)}, wantErr: "unexpected GPU device node /dev/nvidia0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := validateWSLDeviceSpecs(tc.devs)
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func allocatedFor(name DeviceName) *resourceapi.ResourceClaim {
	claim := &resourceapi.ResourceClaim{}
	claim.UID = testClaimUID
	claim.Status.Allocation = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{Results: []resourceapi.DeviceRequestAllocationResult{
			{Driver: DriverName, Pool: "node", Device: name, Request: "gpu"},
		}},
	}
	return claim
}

func newWSL2TestState(t *testing.T) (*DeviceState, *GpuInfo) {
	t.Helper()
	setHAMiCoreForTest(t, false)
	setWSL2SupportForTest(t, true)
	s := newTestDeviceState(t)
	gpu := &GpuInfo{UUID: testWSL2GPUUUID}
	s.perGPUAllocatable = &PerGPUAllocatableDevices{allocatablesMap: map[PCIBusID]AllocatableDevices{}}
	require.NoError(t, s.perGPUAllocatable.AddAllocatableDevice(&AllocatableDevice{Gpu: gpu}))
	return s, gpu
}

func TestWSL2ClaimIdentity(t *testing.T) {
	s, gpu := newWSL2TestState(t)
	name := gpu.CanonicalName()
	claim := allocatedFor(name)
	result := claim.Status.Allocation.Devices.Results[0]
	checkpoint := func(pool, device, uuid string) *PreparedClaim {
		prepared := &PreparedGpu{
			Info:   &GpuInfo{UUID: uuid},
			Device: &CheckpointedDevice{PoolName: pool, DeviceName: device},
		}
		return &PreparedClaim{
			CheckpointState: ClaimCheckpointStatePrepareCompleted,
			PreparedDevices: PreparedDevices{{Devices: PreparedDeviceList{{Gpu: prepared}}}},
		}
	}
	pc := checkpoint("node", name, gpu.UUID)
	require.NoError(t, s.validateWSL2Claim(claim, pc))
	require.ErrorContains(t, s.validateWSL2Claim(&resourceapi.ResourceClaim{}, pc), "no allocation")
	for _, bad := range []*PreparedClaim{
		checkpoint("other", name, gpu.UUID), checkpoint("node", "gpu-0", gpu.UUID),
		checkpoint("node", name, "other"), new(completedHAMiClaim()),
		{CheckpointState: ClaimCheckpointStatePrepareCompleted},
	} {
		require.Error(t, s.validateWSL2Claim(claim, bad))
	}

	otherDriver := resourceapi.DeviceRequestAllocationResult{Driver: "other.example.com", Device: "nic"}
	second := result
	second.Request = "second"
	claim.Status.Allocation.Devices.Results = []resourceapi.DeviceRequestAllocationResult{otherDriver, result, second}
	require.NoError(t, s.validateWSL2Claim(claim, pc))
	wrongPool, unknown, shared, partial := result, result, result, result
	wrongPool.Pool = "other"
	unknown.Device = "unknown"
	shared.ShareID = new(types.UID("share"))
	partial.ConsumedCapacity = map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse("1Gi")}
	for _, results := range [][]resourceapi.DeviceRequestAllocationResult{
		{otherDriver}, {wrongPool}, {unknown}, {result, wrongPool}, {result, unknown}, {shared}, {partial},
	} {
		claim.Status.Allocation.Devices.Results = results
		for _, prepared := range []*PreparedClaim{{}, pc} {
			require.Error(t, s.validateWSL2Claim(claim, prepared), "results: %v", results)
		}
	}
}

// Like the Toolkit WSL backend, this supplies a single dxg device for any UUID.
type fakeWSLCDI struct {
	nvcdi.Interface
	err error
}

func (c *fakeWSLCDI) GetCommonEdits() (*cdiapi.ContainerEdits, error) {
	return &cdiapi.ContainerEdits{ContainerEdits: &cdispec.ContainerEdits{Env: []string{"NVIDIA_VISIBLE_DEVICES=void"}}}, nil
}

func (c *fakeWSLCDI) GetDeviceSpecsByID(...string) ([]cdispec.Device, error) {
	return []cdispec.Device{{Name: "all", ContainerEdits: cdispec.ContainerEdits{
		DeviceNodes: []*cdispec.DeviceNode{{Path: wslDXGDevicePath}},
	}}}, c.err
}

func TestWSL2RestoreClaimSpec(t *testing.T) {
	ctx := t.Context()
	s, gpu := newWSL2TestState(t)
	require.NoError(t, s.createCheckpoint(ctx, &Checkpoint{V2: &CheckpointV2{NodeBootID: testBootID}}))
	backend := &fakeWSLCDI{}
	cdi, err := NewCDIHandler(WithCDIRoot(t.TempDir()), WithCDIMode(nvcdi.ModeWsl),
		func(h *CDIHandler) { h.nvcdiClaim = backend })
	require.NoError(t, err)
	s.cdi = cdi
	require.NoError(t, wsl2ValidateCDI(cdi, []string{gpu.UUID}))
	// The first Prepare should reuse the spec validated at startup.
	backend.err = errors.New("CDI backend unavailable")
	claim := allocatedFor(gpu.CanonicalName())
	path := claimSpecPath(s, testClaimUID)
	wrong := claim.DeepCopy()
	wrong.Status.Allocation.Devices.Results[0].Pool = "other"
	_, err = s.Prepare(ctx, wrong)
	require.ErrorContains(t, err, "pool")
	cp, err := s.getCheckpoint(ctx)
	require.NoError(t, err)
	require.Empty(t, cp.V2.PreparedClaims)

	first, err := s.Prepare(ctx, claim)
	require.NoError(t, err)
	spec, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Contains(t, string(spec), wslDXGDevicePath)
	cdi.specCache.Delete(gpu.UUID)
	// With a valid spec, Prepare must not call the backend again.
	again, err := s.Prepare(ctx, claim)
	require.NoError(t, err)
	require.Equal(t, first, again)

	require.NoError(t, os.Remove(path))
	_, err = s.Prepare(ctx, wrong)
	require.ErrorContains(t, err, "pool")
	_, err = s.Prepare(ctx, claim)
	require.ErrorIs(t, err, backend.err)
	require.NoFileExists(t, path)
	cp, err = s.getCheckpoint(ctx)
	require.NoError(t, err)
	require.Equal(t, ClaimCheckpointStatePrepareCompleted, cp.V2.PreparedClaims[testClaimUID].CheckpointState)

	backend.err = nil
	again, err = s.Prepare(ctx, claim)
	require.NoError(t, err)
	require.Equal(t, first, again)
	restored, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, spec, restored)

	// An older checkpoint can have a valid CDI file without a CUDA selection.
	legacy, err := cdiapi.ReadSpec(path, 0)
	require.NoError(t, err)
	legacy.ContainerEdits.Env = []string{"NVIDIA_VISIBLE_DEVICES=void"}
	data, err := json.Marshal(legacy.Spec)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, data, 0600))
	_, err = s.Prepare(ctx, claim)
	require.NoError(t, err)
	upgraded, err := cdiapi.ReadSpec(path, 0)
	require.NoError(t, err)
	require.Contains(t, upgraded.ContainerEdits.Env, "CUDA_VISIBLE_DEVICES="+gpu.UUID)
	require.NoError(t, s.Unprepare(ctx, kubeletplugin.NamespacedObject{UID: claim.UID}))
	require.NoFileExists(t, path)
	cp, err = s.getCheckpoint(ctx)
	require.NoError(t, err)
	require.Empty(t, cp.V2.PreparedClaims)
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	data, err := json.Marshal(v)
	require.NoError(t, err)
	return data
}

func TestWSL2WholeGPU(t *testing.T) {
	setHAMiCoreForTest(t, false)
	setWSL2SupportForTest(t, true)
	require.NoError(t, featuregates.ValidateFeatureGates())

	flags := &Flags{hostDriverRoot: "/", containerDriverRoot: "/", consumableShares: "disabled"}
	require.NoError(t, validateCLIFlags(flags))
	gpu := newTestGpuInfo(nil)
	gpu.UUID = testWSL2GPUUUID
	gpu.memoryBytes = new(uint64(8 << 30))
	dev := (&AllocatableDevice{Gpu: gpu}).GetDevice(&Config{flags: flags})
	require.Equal(t, "gpu", *dev.Attributes["type"].StringValue)
	require.Nil(t, dev.AllowMultipleAllocations)
	require.NotContains(t, dev.Capacity, resourceapi.QualifiedName("cores"))
	require.Contains(t, dev.Capacity, resourceapi.QualifiedName("memory"))
	require.Nil(t, dev.Capacity["memory"].RequestPolicy)
}

func TestWSL2DriverRoots(t *testing.T) {
	setWSL2SupportForTest(t, true)
	for _, roots := range [][2]string{{"/run/nvidia/driver", "/"}, {"/", "/driver-root"}} {
		flags := &Flags{hostDriverRoot: roots[0], containerDriverRoot: roots[1], consumableShares: "disabled"}
		require.ErrorContains(t, validateCLIFlags(flags), "WSL2Support")
	}
}

// Run on a WSL2 GPU host with WSL2_GPU_TEST=1 and LD_LIBRARY_PATH=/usr/lib/wsl/lib.
// Only the discovery libraries use the host. CDI and checkpoint files stay in temporary directories.
func TestWSL2PrepareOnGPU(t *testing.T) {
	if os.Getenv("WSL2_GPU_TEST") != "1" {
		t.Skip("requires a WSL2 GPU host")
	}
	setHAMiCoreForTest(t, false)
	setWSL2SupportForTest(t, true)
	ctx := t.Context()
	config := &Config{flags: &Flags{
		nodeName: "node", hostDriverRoot: "/", containerDriverRoot: "/", consumableShares: "disabled",
		nvidiaCDIHookPath: "/usr/bin/nvidia-cdi-hook",
		cdiRoot:           t.TempDir(), kubeletPluginsDirectoryPath: t.TempDir(),
	}}
	state, err := NewDeviceState(ctx, config)
	require.NoError(t, err)
	devices := state.perGPUAllocatable.GetAllDevices()
	require.NotEmpty(t, devices)
	name := slices.Sorted(maps.Keys(devices))[0]
	require.Equal(t, GpuDeviceType, devices[name].Type())

	first := allocatedFor(name)
	first.UID = "first"
	prepared, err := state.Prepare(ctx, first)
	require.NoError(t, err)
	require.Len(t, prepared, 1)
	require.NotEmpty(t, prepared[0].CDIDeviceIDs)
	path := claimSpecPath(state, string(first.UID))
	require.NoError(t, os.Remove(path))
	state, err = NewDeviceState(ctx, config)
	require.NoError(t, err)
	again, err := state.Prepare(ctx, first)
	require.NoError(t, err)
	require.Equal(t, prepared, again)
	restored, err := cdiapi.ReadSpec(path, 0)
	require.NoError(t, err)
	require.NoError(t, validateWSLDeviceSpecs(restored.Devices))
	require.Contains(t, restored.ContainerEdits.Env, "CUDA_VISIBLE_DEVICES="+devices[name].Gpu.UUID)
	require.Equal(t, restored.Kind+"="+restored.Devices[0].Name, again[0].CDIDeviceIDs[0])

	second := allocatedFor(name)
	second.UID = "second"
	_, err = state.Prepare(ctx, second)
	require.ErrorContains(t, err, "already allocated")
	require.NoError(t, state.Unprepare(ctx, kubeletplugin.NamespacedObject{UID: first.UID}))
	_, err = state.Prepare(ctx, second)
	require.NoError(t, err)
	require.NoError(t, state.Unprepare(ctx, kubeletplugin.NamespacedObject{UID: second.UID}))
}

type wslTestDevice struct {
	memoryTestDevice
	uuid string
}

func (d wslTestDevice) GetUUID() (string, nvml.Return)     { return d.uuid, nvml.SUCCESS }
func (d wslTestDevice) GetMinorNumber() (int, nvml.Return) { return 0, nvml.ERROR_NOT_SUPPORTED }

// Both adapters deliberately report the same PCI address and no minor number.
func TestWSL2MultiGPU(t *testing.T) {
	setHAMiCoreForTest(t, false)
	setWSL2SupportForTest(t, true)
	s := newTestDeviceState(t)
	left := wslTestDevice{uuid: testWSL2GPUUUID}
	right := wslTestDevice{uuid: "GPU-10101010-1234-4567-8123-0123456789ab"}
	_, err := memoryTestLibrary(left, left).enumerateAllPossibleDevices()
	require.ErrorContains(t, err, "duplicate WSL2 GPU UUID")
	lib := memoryTestLibrary(left, right)
	s.perGPUAllocatable, err = lib.enumerateAllPossibleDevices()
	require.NoError(t, err)
	require.Len(t, s.perGPUAllocatable.GetAllDevices(), 2)
	first, second := lib.gpuInfosByUUID[left.uuid], lib.gpuInfosByUUID[right.uuid]
	ctx := t.Context()
	require.NoError(t, s.createCheckpoint(ctx, &Checkpoint{V2: &CheckpointV2{NodeBootID: testBootID}}))
	cdi, err := NewCDIHandler(WithCDIRoot(t.TempDir()), WithCDIMode(nvcdi.ModeWsl),
		func(h *CDIHandler) { h.nvcdiClaim = &fakeWSLCDI{} })
	require.NoError(t, err)
	s.cdi = cdi
	require.ErrorContains(t, wsl2ValidateCDI(cdi, nil), "no NVIDIA GPU")
	require.NoError(t, wsl2ValidateCDI(cdi, []string{first.UUID, second.UUID}))

	checkSpec := func(claim *resourceapi.ResourceClaim, ids string, count int) {
		t.Helper()
		spec, err := cdiapi.ReadSpec(claimSpecPath(s, string(claim.UID)), 0)
		require.NoError(t, err)
		require.Equal(t, []string{"NVIDIA_VISIBLE_DEVICES=void", "CUDA_VISIBLE_DEVICES=" + ids}, spec.ContainerEdits.Env)
		require.Len(t, spec.Devices, count)
		for _, dev := range spec.Devices {
			require.NoError(t, validateWSLDeviceSpecs([]cdispec.Device{dev}))
		}
	}
	a, b := allocatedFor(first.CanonicalName()), allocatedFor(second.CanonicalName())
	a.UID, b.UID = "a", "b"
	both := a.DeepCopy()
	both.UID = "both"
	both.Status.Allocation.Devices.Results = append(both.Status.Allocation.Devices.Results, b.Status.Allocation.Devices.Results[0])
	split := both.DeepCopy()
	split.Status.Allocation.Devices.Results[1].Request = "other"
	_, err = s.Prepare(ctx, split)
	require.ErrorContains(t, err, "same GPUs")
	_, err = s.Prepare(ctx, a)
	require.NoError(t, err)
	_, err = s.Prepare(ctx, b)
	require.NoError(t, err)
	checkSpec(a, first.UUID, 1)
	checkSpec(b, second.UUID, 1)
	for _, claim := range []*resourceapi.ResourceClaim{a, b} {
		_, err = s.Prepare(ctx, both)
		require.ErrorContains(t, err, "already allocated")
		require.NoError(t, s.Unprepare(ctx, kubeletplugin.NamespacedObject{UID: claim.UID}))
	}

	got, err := s.Prepare(ctx, both)
	require.NoError(t, err)
	require.Len(t, got, 2)
	checkSpec(both, second.UUID+","+first.UUID, 2)
	require.NoError(t, os.Remove(claimSpecPath(s, "both")))
	subset := a.DeepCopy()
	subset.UID = both.UID
	_, err = s.Prepare(ctx, subset)
	require.ErrorContains(t, err, "checkpoint")
	slices.Reverse(both.Status.Allocation.Devices.Results)
	again, err := s.Prepare(ctx, both)
	require.NoError(t, err)
	require.Equal(t, got, again)
	checkSpec(both, second.UUID+","+first.UUID, 2)
	require.NoError(t, s.Unprepare(ctx, kubeletplugin.NamespacedObject{UID: both.UID}))
	_, err = s.Prepare(ctx, b)
	require.NoError(t, err)
	checkSpec(b, second.UUID, 1)
	require.NoError(t, s.Unprepare(ctx, kubeletplugin.NamespacedObject{UID: b.UID}))
}
