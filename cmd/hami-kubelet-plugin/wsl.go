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
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/google/uuid"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/klog/v2"
	cdispec "tags.cncf.io/container-device-interface/specs-go"

	"github.com/Project-HAMi/k8s-dra-driver/pkg/featuregates"
)

// WSL2 exposes every adapter through /dev/dxg. Its CDI backend cannot select
// a GPU by UUID. CUDA_VISIBLE_DEVICES selects whole GPUs for cooperating
// workloads. Topology must stay fixed until the plugin restarts.
const (
	wslDXGDevicePath = "/dev/dxg"
	wslDriverLibDir  = "/usr/lib/wsl/lib"
	wslGPUUUIDPrefix = "GPU-"
)

func wsl2Enabled() bool {
	return featuregates.Enabled(featuregates.WSL2Support)
}

func validateWSL2Platform() error {
	release, err := os.ReadFile("/proc/sys/kernel/osrelease")
	if err != nil {
		return err
	}
	if !strings.Contains(string(release), "microsoft-standard-WSL2") {
		return errors.New("kernel release does not identify WSL2")
	}

	info, err := os.Stat(wslDXGDevicePath)
	if err != nil {
		return fmt.Errorf("unable to access %s: %w", wslDXGDevicePath, err)
	}
	if info.Mode()&os.ModeCharDevice == 0 {
		return fmt.Errorf("%s is not a character device", wslDXGDevicePath)
	}

	// NVML and nvidia-smi are checked by the driver root lookups.
	_, err = os.Stat(wslDriverLibDir + "/libdxcore.so")
	return err
}

// wslGPUDeviceName derives the announced device name from the GPU UUID. Unlike
// a minor number the UUID is available on WSL2 and is part of the checkpointed
// GpuInfo, so the name survives a checkpoint round-trip.
func wslGPUDeviceName(gpuUUID string) DeviceName {
	return "gpu-wsl-" + strings.ToLower(strings.TrimPrefix(gpuUUID, wslGPUUUIDPrefix))
}

// wsl2IgnoreUnsupportedMinor reports whether an NVML error from GetMinorNumber
// may be ignored: only NOT_SUPPORTED, and only with WSL2Support enabled. The
// minor number is then left at zero; it is never substituted by the index.
func wsl2IgnoreUnsupportedMinor(ret nvml.Return) bool {
	if ret != nvml.ERROR_NOT_SUPPORTED || !wsl2Enabled() {
		return false
	}
	klog.V(2).Infof("WSL2: NVML does not report minor numbers; device names are derived from the GPU UUID")
	return true
}

// WSL device names require a hyphenated NVIDIA UUID. Keep the original UUID
// for NVML and checkpoint comparisons.
func wsl2ValidateGPU(gpuInfo *GpuInfo) error {
	id, ok := strings.CutPrefix(gpuInfo.UUID, wslGPUUUIDPrefix)
	if !ok {
		return errors.New("invalid NVIDIA GPU UUID: missing GPU- prefix")
	}
	if len(id) != 36 || uuid.Validate(id) != nil {
		return errors.New("invalid NVIDIA GPU UUID: expected canonical form")
	}
	if gpuInfo.migEnabled {
		return fmt.Errorf("%s has MIG mode enabled", gpuInfo.CanonicalName())
	}
	return nil
}

// validateWSLDeviceSpecs checks the device specs returned by the WSL CDI
// backend before they are used: exactly one spec that exposes /dev/dxg and no
// other GPU device node. The backend ignores the requested UUID and always
// returns the same spec, so the spec name is only logged and is never treated
// as proof of which GPU was selected.
func validateWSLDeviceSpecs(devs []cdispec.Device) error {
	if len(devs) != 1 {
		return fmt.Errorf("expected exactly one CDI device spec, got %d", len(devs))
	}

	hasDXG := false
	for _, node := range devs[0].ContainerEdits.DeviceNodes {
		switch {
		case node.Path == wslDXGDevicePath:
			hasDXG = true
		case strings.HasPrefix(node.Path, "/dev/nvidia"):
			return fmt.Errorf("CDI device spec %q exposes unexpected GPU device node %s", devs[0].Name, node.Path)
		}
	}
	if !hasDXG {
		return fmt.Errorf("CDI device spec %q does not expose %s", devs[0].Name, wslDXGDevicePath)
	}

	klog.V(4).Infof("WSL2 CDI device spec %q exposes %s", devs[0].Name, wslDXGDevicePath)
	return nil
}

// wsl2ValidateCDI proves at startup that the WSL CDI spec can be generated in
// this container, so that a broken spec is detected before any device is
// announced. The common edits require DXCore to enumerate the adapter and the
// driver store; the device spec must be the single /dev/dxg spec.
func wsl2ValidateCDI(cdi *CDIHandler, fullGPUuuids []string) error {
	if len(fullGPUuuids) == 0 {
		return errors.New("no NVIDIA GPU is visible")
	}
	if len(fullGPUuuids) > 1 {
		klog.Warning("WSL2 uses CUDA_VISIBLE_DEVICES for GPU selection. All GPUs remain accessible through /dev/dxg. Use only with trusted workloads.")
	}
	if _, err := cdi.GetCommonEditsCached(); err != nil {
		return fmt.Errorf("unable to get common CDI edits: %w", err)
	}
	for _, id := range fullGPUuuids {
		if _, err := cdi.GetDeviceSpecsByUUIDCached(id); err != nil {
			return fmt.Errorf("unable to get WSL CDI device spec: %w", err)
		}
	}
	return nil
}

// Multiple requests can refer to the same GPU. Other drivers handle their
// own results. Check the entire allocation before writing or reusing state.
func (s *DeviceState) validateWSL2Claim(claim *resourceapi.ResourceClaim, pc *PreparedClaim) error {
	if claim.Status.Allocation == nil {
		return errors.New("claim has no allocation")
	}
	pool := s.config.flags.nodeName
	expected := make(map[string]string)
	requests := make(map[string]map[string]bool)
	for _, result := range claim.Status.Allocation.Devices.Results {
		if result.Driver != DriverName {
			continue
		}
		if result.Pool != pool {
			return fmt.Errorf("allocated pool %q does not match node %q", result.Pool, pool)
		}
		if result.ShareID != nil || len(result.ConsumedCapacity) != 0 {
			return errors.New("WSL2 requires a whole GPU allocation")
		}
		current := s.perGPUAllocatable.GetAllocatableDevice(result.Device)
		if current == nil || current.Gpu == nil {
			return fmt.Errorf("GPU %q was not discovered at startup", result.Device)
		}
		expected[result.Device] = current.Gpu.UUID
		if requests[result.Request] == nil {
			requests[result.Request] = make(map[string]bool)
		}
		requests[result.Request][result.Device] = true
	}
	if len(expected) == 0 {
		return errors.New("claim has no WSL2 GPU allocation")
	}
	// CDI common edits apply to every consumer of this claim, including
	// containers selecting just one request. Never widen that selection.
	for _, devices := range requests {
		if len(devices) != len(expected) {
			return errors.New("WSL2 requires the same GPUs for every request in a claim; use one request with count for multiple GPUs")
		}
	}
	if pc.CheckpointState != ClaimCheckpointStatePrepareCompleted {
		return nil
	}
	for _, group := range pc.PreparedDevices {
		if group == nil || len(group.Devices) == 0 {
			return errors.New("empty WSL2 checkpoint group")
		}
		for _, dev := range group.Devices {
			if dev.Type() != GpuDeviceType || dev.Gpu.Device == nil || dev.Gpu.Info == nil {
				return errors.New("expected a checkpointed full GPU")
			}
			d := dev.Gpu.Device
			id, ok := expected[d.DeviceName]
			if !ok || d.PoolName != pool || dev.Gpu.Info.UUID != id {
				return fmt.Errorf("unexpected checkpointed GPU %s/%s", d.PoolName, d.DeviceName)
			}
			delete(expected, d.DeviceName)
		}
	}
	if len(expected) != 0 {
		return errors.New("checkpoint is missing allocated WSL2 GPUs")
	}
	return nil
}

// Use one stable selection per claim, independent of enumeration and map order.
func wslCUDASelection(devices PreparedDevices) string {
	var ids []string
	for _, group := range devices {
		for _, dev := range group.Devices {
			ids = append(ids, dev.Gpu.Info.UUID)
		}
	}
	slices.Sort(ids)
	return "CUDA_VISIBLE_DEVICES=" + strings.Join(ids, ",")
}
