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
	"path/filepath"
	"strings"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/google/uuid"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/klog/v2"
	cdispec "tags.cncf.io/container-device-interface/specs-go"

	"github.com/Project-HAMi/k8s-dra-driver/pkg/featuregates"
)

// WSL2 support: allocating the single NVIDIA GPU of a Windows Subsystem for
// Linux 2 node as a full GPU.
//
// WSL2 exposes the Windows NVIDIA driver through one device node (/dev/dxg)
// and a set of shims under /usr/lib/wsl/lib (NVML, libdxcore.so, nvidia-smi,
// libcuda) backed by the Windows driver store mounted at /usr/lib/wsl/drivers.
// There are no per-GPU /dev/nvidia* nodes and NVML reports no minor numbers,
// so a GPU is identified by its UUID and its CDI spec is the Toolkit's WSL
// spec: a single "all" device exposing /dev/dxg plus the driver libraries.
// That spec cannot select a GPU, which is why every code path below insists on
// exactly one GPU.
//
// Everything in this file is only in effect when the WSL2Support feature gate
// is enabled explicitly; wsl2Enabled() is the only place the gate is read.

const (
	// wslDXGDevicePath is the only GPU device node WSL2 exposes.
	wslDXGDevicePath = "/dev/dxg"
	// wslDriverDir holds the driver shims and the driver store mount. The chart
	// mounts it at the same path inside the plugin container, so host paths and
	// container paths are identical.
	wslDriverDir = "/usr/lib/wsl"
	// wslDriverLibDir holds NVML, libdxcore.so and nvidia-smi.
	wslDriverLibDir = wslDriverDir + "/lib"
	// wslKernelReleaseFile and wslKernelReleaseMarker identify the WSL2 kernel.
	wslKernelReleaseFile   = "/proc/sys/kernel/osrelease"
	wslKernelReleaseMarker = "microsoft-standard-WSL2"
	// wslGPUUUIDPrefix is the prefix of an NVIDIA GPU UUID.
	wslGPUUUIDPrefix = "GPU-"
	// wslDeviceNamePrefix prefixes the UUID-derived device name.
	wslDeviceNamePrefix = "gpu-wsl-"
)

// wsl2Enabled reports whether WSL2 support was explicitly enabled.
func wsl2Enabled() bool {
	return featuregates.Enabled(featuregates.WSL2Support)
}

// wsl2ExtraSearchPaths returns the directories to search in addition to the
// regular ones for the NVML library and nvidia-smi.
func wsl2ExtraSearchPaths() []string {
	if !wsl2Enabled() {
		return nil
	}
	return []string{wslDriverLibDir}
}

// validateWSL2Platform verifies that the plugin container sees the WSL2
// environment this mode relies on: the WSL2 kernel, /dev/dxg and the driver
// shims at their host paths.
func validateWSL2Platform() error {
	release, err := os.ReadFile(wslKernelReleaseFile)
	if err != nil {
		return fmt.Errorf("unable to read %s: %w", wslKernelReleaseFile, err)
	}
	if !strings.Contains(string(release), wslKernelReleaseMarker) {
		return fmt.Errorf("%s does not identify the WSL2 kernel (%q missing)", wslKernelReleaseFile, wslKernelReleaseMarker)
	}

	info, err := os.Stat(wslDXGDevicePath)
	if err != nil {
		return fmt.Errorf("unable to access %s: %w", wslDXGDevicePath, err)
	}
	if info.Mode()&os.ModeCharDevice == 0 {
		return fmt.Errorf("%s is not a character device", wslDXGDevicePath)
	}

	for _, name := range []string{"libnvidia-ml.so.1", "libdxcore.so", "nvidia-smi"} {
		if _, err := os.Stat(filepath.Join(wslDriverLibDir, name)); err != nil {
			return fmt.Errorf("unable to access %s: %w", filepath.Join(wslDriverLibDir, name), err)
		}
	}

	return nil
}

// wslNormalizeUUID validates an NVIDIA GPU UUID and returns it in canonical
// lowercase form without the "GPU-" prefix.
func wslNormalizeUUID(gpuUUID string) (string, error) {
	if !strings.HasPrefix(gpuUUID, wslGPUUUIDPrefix) {
		return "", fmt.Errorf("invalid NVIDIA GPU UUID: missing %q prefix", wslGPUUUIDPrefix)
	}
	parsed, err := uuid.Parse(strings.TrimPrefix(gpuUUID, wslGPUUUIDPrefix))
	if err != nil {
		return "", fmt.Errorf("invalid NVIDIA GPU UUID: %w", err)
	}
	return parsed.String(), nil
}

// wslGPUDeviceName derives the announced device name from the GPU UUID. Unlike
// a minor number the UUID is available on WSL2 and is part of the checkpointed
// GpuInfo, so the name survives a checkpoint round-trip.
func wslGPUDeviceName(gpuUUID string) DeviceName {
	return DeviceName(wslDeviceNamePrefix + strings.ToLower(strings.TrimPrefix(gpuUUID, wslGPUUUIDPrefix)))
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

// wsl2ValidateSingleGPU rejects anything but exactly one visible NVIDIA GPU.
// It runs before any index filtering, because the WSL CDI spec exposes the
// only /dev/dxg node and therefore every GPU at once.
func wsl2ValidateSingleGPU(nvmllib nvml.Interface) error {
	count, ret := nvmllib.DeviceGetCount()
	if ret != nvml.SUCCESS {
		return fmt.Errorf("error getting device count: %w", ret)
	}
	switch count {
	case 1:
		return nil
	case 0:
		return errors.New("no NVIDIA GPU is visible")
	default:
		return fmt.Errorf("%d NVIDIA GPUs are visible", count)
	}
}

// wsl2ValidateGPU rejects a discovered GPU that cannot be announced as the
// single full GPU: an unusable UUID, MIG mode, or a hardware partition.
func wsl2ValidateGPU(gpuInfo *GpuInfo) error {
	normalized, err := wslNormalizeUUID(gpuInfo.UUID)
	if err != nil {
		return err
	}
	if string(wslGPUDeviceName(gpuInfo.UUID)) != wslDeviceNamePrefix+normalized {
		return fmt.Errorf("GPU UUID is not in canonical form")
	}
	if gpuInfo.migEnabled {
		return fmt.Errorf("%s has MIG mode enabled", gpuInfo.CanonicalName())
	}
	if gpuInfo.gpuModuleID != 0 || len(gpuInfo.partitionsBySize) != 0 {
		return fmt.Errorf("%s is partitioned", gpuInfo.CanonicalName())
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
	if len(fullGPUuuids) != 1 {
		return fmt.Errorf("expected exactly one full GPU to announce, found %d", len(fullGPUuuids))
	}
	if _, err := cdi.GetCommonEditsCached(); err != nil {
		return fmt.Errorf("unable to get common CDI edits: %w", err)
	}
	for _, gpuUUID := range fullGPUuuids {
		if _, err := cdi.GetDeviceSpecsByUUIDCached(gpuUUID); err != nil {
			return fmt.Errorf("unable to get CDI device spec for %s: %w", wslGPUDeviceName(gpuUUID), err)
		}
	}
	return nil
}

// wsl2VerifyPreparedIdentity guards the idempotent Prepare path, where
// checkpointed devices are returned without preparing again. The WSL CDI spec
// never fails for an unknown UUID, so a stale checkpoint entry (GPU replaced,
// mode switched) would otherwise be reused silently. Each prepared device must
// be part of the current allocation, be discovered right now, and carry the
// UUID of that discovered GPU.
func (s *DeviceState) wsl2VerifyPreparedIdentity(claim *resourceapi.ResourceClaim, pc *PreparedClaim) error {
	if claim.Status.Allocation == nil {
		return errors.New("claim has no allocation")
	}

	allocated := make(map[string]bool)
	for _, result := range claim.Status.Allocation.Devices.Results {
		if result.Driver == DriverName {
			allocated[result.Device] = true
		}
	}

	prepared := 0
	for _, group := range pc.PreparedDevices {
		for _, dev := range group.Devices {
			prepared++
			if dev.Type() != GpuDeviceType || dev.Gpu == nil || dev.Gpu.Device == nil || dev.Gpu.Info == nil {
				return fmt.Errorf("prepared device %d is not a checkpointed full GPU", prepared)
			}
			name := dev.Gpu.Device.DeviceName
			if !allocated[name] {
				return fmt.Errorf("prepared device %q is not part of the current allocation", name)
			}
			current := s.perGPUAllocatable.GetAllocatableDevice(name)
			if current == nil || current.Gpu == nil {
				return fmt.Errorf("prepared device %q is not currently discovered", name)
			}
			if current.Gpu.UUID != dev.Gpu.Info.UUID {
				return fmt.Errorf("prepared device %q was prepared for a different GPU", name)
			}
		}
	}
	if prepared == 0 {
		return errors.New("claim has no prepared devices")
	}
	return nil
}
