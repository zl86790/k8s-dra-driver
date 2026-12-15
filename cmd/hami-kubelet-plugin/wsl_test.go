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
	"testing"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	cdispec "tags.cncf.io/container-device-interface/specs-go"

	"github.com/Project-HAMi/k8s-dra-driver/pkg/featuregates"
)

const testWSL2GPUUUID = "GPU-F81D4FAE-7DEC-4D0A-A765-00A0C91E6BF6"

// setWSL2SupportForTest toggles the WSL2Support feature gate for the duration
// of the test.
func setWSL2SupportForTest(t *testing.T, enabled bool) {
	t.Helper()
	previous := featuregates.Enabled(featuregates.WSL2Support)
	require.NoError(t, featuregates.FeatureGates().SetFromMap(map[string]bool{
		string(featuregates.WSL2Support): enabled,
	}))
	t.Cleanup(func() {
		require.NoError(t, featuregates.FeatureGates().SetFromMap(map[string]bool{
			string(featuregates.WSL2Support): previous,
		}))
	})
}

type fakeWSL2NVML struct {
	nvml.Interface
	count int
	ret   nvml.Return
}

func (l fakeWSL2NVML) DeviceGetCount() (int, nvml.Return) {
	return l.count, l.ret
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

// The WSL CDI spec exposes every GPU at once, so anything but exactly one
// visible GPU has to be rejected.
func TestWsl2ValidateSingleGPU(t *testing.T) {
	for _, tc := range []struct {
		name    string
		count   int
		ret     nvml.Return
		wantErr string
	}{
		{name: "exactly one", count: 1, ret: nvml.SUCCESS},
		{name: "none", count: 0, ret: nvml.SUCCESS, wantErr: "no NVIDIA GPU is visible"},
		{name: "two", count: 2, ret: nvml.SUCCESS, wantErr: "2 NVIDIA GPUs are visible"},
		{name: "count unavailable", count: 1, ret: nvml.ERROR_UNKNOWN, wantErr: "error getting device count"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := wsl2ValidateSingleGPU(fakeWSL2NVML{count: tc.count, ret: tc.ret})
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tc.wantErr)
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
		{name: "partitioned", gpu: &GpuInfo{UUID: testWSL2GPUUUID, partitionsBySize: map[int]int{2: 1}}, wantErr: "partitioned"},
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

// The idempotent Prepare path returns checkpointed devices without preparing
// again; they may only be reused when they still describe the one GPU that is
// allocated and discovered right now.
func TestWsl2VerifyPreparedIdentity(t *testing.T) {
	setWSL2SupportForTest(t, true)

	uuidA := testWSL2GPUUUID
	uuidB := "GPU-00000000-0000-0000-0000-000000000001"
	nameA := wslGPUDeviceName(uuidA)
	nameB := wslGPUDeviceName(uuidB)
	state := &DeviceState{
		perGPUAllocatable: &PerGPUAllocatableDevices{
			allocatablesMap: map[PCIBusID]AllocatableDevices{
				"0000:01:00.0": {string(nameA): &AllocatableDevice{Gpu: &GpuInfo{UUID: uuidA}}},
			},
		},
	}
	claim := &resourceapi.ResourceClaim{Status: resourceapi.ResourceClaimStatus{Allocation: &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{Results: []resourceapi.DeviceRequestAllocationResult{
			{Driver: DriverName, Device: string(nameA), Request: "gpu"},
		}},
	}}}
	prepared := func(name DeviceName, uuid string) *PreparedClaim {
		return &PreparedClaim{PreparedDevices: PreparedDevices{{
			Devices: PreparedDeviceList{{Gpu: &PreparedGpu{Info: &GpuInfo{UUID: uuid}, Device: &CheckpointedDevice{DeviceName: string(name)}}}},
		}}}
	}

	require.NoError(t, state.wsl2VerifyPreparedIdentity(claim, prepared(nameA, uuidA)))

	for _, tc := range []struct {
		name    string
		claim   *resourceapi.ResourceClaim
		pc      *PreparedClaim
		wantErr string
	}{
		{name: "not in allocation", claim: claim, pc: prepared(nameB, uuidB), wantErr: "not part of the current allocation"},
		{name: "not discovered", claim: unallocatedFor(nameB), pc: prepared(nameB, uuidB), wantErr: "not currently discovered"},
		{name: "different GPU", claim: claim, pc: prepared(nameA, uuidB), wantErr: "prepared for a different GPU"},
		{name: "no prepared devices", claim: claim, pc: &PreparedClaim{}, wantErr: "no prepared devices"},
		{name: "no allocation", claim: &resourceapi.ResourceClaim{}, pc: prepared(nameA, uuidA), wantErr: "no allocation"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.ErrorContains(t, state.wsl2VerifyPreparedIdentity(tc.claim, tc.pc), tc.wantErr)
		})
	}
}

func unallocatedFor(name DeviceName) *resourceapi.ResourceClaim {
	return &resourceapi.ResourceClaim{Status: resourceapi.ResourceClaimStatus{Allocation: &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{Results: []resourceapi.DeviceRequestAllocationResult{
			{Driver: DriverName, Device: string(name), Request: "gpu"},
		}},
	}}}
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	data, err := json.Marshal(v)
	require.NoError(t, err)
	return data
}
