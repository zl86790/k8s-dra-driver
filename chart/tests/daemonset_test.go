package chart_test

import (
	"bytes"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/util/yaml"
)

func TestPodLabelPatchRBAC(t *testing.T) {
	for _, enabled := range []string{"false", "true"} {
		t.Run("monitor="+enabled, func(t *testing.T) {
			output, err := templateChart(t, "--set", "monitor.enabled="+enabled,
				"--show-only", "templates/rbac-kubeletplugin.yaml.yaml")
			if err != nil {
				t.Fatalf("helm template: %v\n%s", err, output)
			}
			assertPodLabelPatchRBAC(t, output)
		})
	}
}

func TestDemoPodLabelPatchRBAC(t *testing.T) {
	manifest, err := os.ReadFile(filepath.Join("..", "..", "demo", "yaml", "rbac.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	assertPodLabelPatchRBAC(t, manifest)
}

func assertPodLabelPatchRBAC(t *testing.T, manifest []byte) {
	t.Helper()
	decoder := yaml.NewYAMLOrJSONDecoder(bytes.NewReader(manifest), 4096)
	for {
		var role rbacv1.ClusterRole
		if err := decoder.Decode(&role); err != nil {
			if err == io.EOF {
				t.Fatal("ClusterRole missing required Pod get/list/watch/patch permissions")
			}
			t.Fatal(err)
		}
		if role.Kind != "ClusterRole" {
			continue
		}
		for _, rule := range role.Rules {
			if !reflect.DeepEqual(rule.APIGroups, []string{""}) || !reflect.DeepEqual(rule.Resources, []string{"pods"}) {
				continue
			}
			if !reflect.DeepEqual(rule.Verbs, []string{"get", "list", "watch", "patch"}) {
				t.Fatalf("Pod permissions = %v, want read plus patch only", rule.Verbs)
			}
			return
		}
	}
}

func templateChart(t *testing.T, args ...string) ([]byte, error) {
	t.Helper()
	if _, err := exec.LookPath("helm"); err != nil {
		t.Skip("helm is required for chart rendering tests")
	}
	baseArgs := []string{"template", "test", "../hami-dra-driver", "--namespace", "hami-system", "--kube-version", "1.34.0"}
	return exec.Command("helm", append(baseArgs, args...)...).CombinedOutput()
}

func renderDaemonSet(t *testing.T, args ...string) appsv1.DaemonSet {
	t.Helper()
	output, err := templateChart(t, append([]string{"--show-only", "templates/daemonset.yaml"}, args...)...)
	if err != nil {
		t.Fatalf("helm template: %v\n%s", err, output)
	}
	var ds appsv1.DaemonSet
	if err := yaml.Unmarshal(output, &ds); err != nil {
		t.Fatal(err)
	}
	if ds.Kind != "DaemonSet" {
		t.Fatalf("rendered kind = %q, want DaemonSet", ds.Kind)
	}
	return ds
}

func TestMonitorRuntimeInjectionAndCacheMount(t *testing.T) {
	for _, root := range []string{"/", "/run/nvidia/driver"} {
		for _, hook := range []string{"/usr/local", "/var/lib/hami"} {
			t.Run(root+hook, func(t *testing.T) {
				ds := renderDaemonSet(t, "--set", "monitor.enabled=true",
					"--set", "nvidiaDriverRoot="+root, "--set", "driver.hostHookPath="+hook)
				var monitor *corev1.Container
				for i := range ds.Spec.Template.Spec.Containers {
					if ds.Spec.Template.Spec.Containers[i].Name == "monitor" {
						monitor = &ds.Spec.Template.Spec.Containers[i]
					}
				}
				if monitor == nil {
					t.Fatal("monitor not rendered")
				}
				mounted := map[string]corev1.VolumeMount{}
				for _, mount := range monitor.VolumeMounts {
					mounted[mount.Name] = mount
				}
				if _, found := mounted["driver-root"]; found {
					t.Fatal("monitor must use runtime injection, not a driver-root mount")
				}
				if mounted["host-vgpu"].MountPath != "/usr/local/vgpu" {
					t.Fatal("monitor cache mount must remain fixed inside the container")
				}
				for _, volume := range ds.Spec.Template.Spec.Volumes {
					switch volume.Name {
					case "driver-root":
						if volume.HostPath.Path != root {
							t.Fatal("wrong NVIDIA driver root")
						}
					case "host-vgpu":
						if volume.HostPath.Path != filepath.Join(hook, "vgpu") {
							t.Fatal("wrong host cache root")
						}
					}
				}
				if !reflect.DeepEqual(monitor.Command, []string{"vGPUmonitor"}) || len(monitor.Args) != 0 {
					t.Fatal("monitor must run directly without a library preload wrapper")
				}
				variables := map[string]string{}
				for _, variable := range monitor.Env {
					variables[variable.Name] = variable.Value
				}
				for name, want := range map[string]string{
					"NVIDIA_VISIBLE_DEVICES": "all", "NVIDIA_DRIVER_CAPABILITIES": "utility",
					"HOOK_PATH": "/usr/local/vgpu",
				} {
					if variables[name] != want {
						t.Errorf("%s = %q, want %q", name, variables[name], want)
					}
				}
				for _, name := range []string{"LD_PRELOAD", "LD_LIBRARY_PATH", "NVIDIA_DRIVER_ROOT", "DRA_MODE"} {
					if _, found := variables[name]; found {
						t.Errorf("unexpected monitor library override %s", name)
					}
				}
				// Runtime injection must stay disabled for the driver itself; its
				// existing explicit driver-root loading remains unchanged.
				for _, container := range ds.Spec.Template.Spec.Containers {
					if container.Name != "gpus" {
						continue
					}
					var visible, mountPath string
					for _, variable := range container.Env {
						if variable.Name == "NVIDIA_VISIBLE_DEVICES" {
							visible = variable.Value
						}
					}
					for _, mount := range container.VolumeMounts {
						if mount.Name == "driver-root" {
							mountPath = mount.MountPath
						}
					}
					if visible != "void" || mountPath != "/driver-root" {
						t.Fatal("driver library loading changed")
					}
				}
			})
		}
	}
}

func TestMonitorDisabled(t *testing.T) {
	ds := renderDaemonSet(t, "--set", "monitor.enabled=false")
	for _, container := range ds.Spec.Template.Spec.Containers {
		if container.Name == "monitor" {
			t.Fatal("disabled monitor was rendered")
		}
	}
}

func TestDeviceMemoryEnv(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{name: "default", want: "0"},
		{
			name: "missing from merged values",
			// A null override removes the key, as with reused defaults from an older chart.
			args: []string{"--set", "driver.preConfiguredDeviceMemory=null"},
			want: "0",
		},
		{
			name: "uppercase feature gate",
			args: []string{"--set-string", "featureGates.HAMiCoreSupport=TRUE,driver.preConfiguredDeviceMemory=64Gi"},
			want: "64Gi",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ds := renderDaemonSet(t, tc.args...)
			var budgets []string
			for _, container := range ds.Spec.Template.Spec.Containers {
				for _, env := range container.Env {
					if env.Name == "PRE_CONFIGURED_DEVICE_MEMORY" {
						if container.Name != "gpus" {
							t.Errorf("found PRE_CONFIGURED_DEVICE_MEMORY in %q, want gpus", container.Name)
						}
						budgets = append(budgets, env.Value)
					}
				}
			}
			if len(budgets) != 1 || budgets[0] != tc.want {
				t.Errorf("PRE_CONFIGURED_DEVICE_MEMORY values = %q, want [%q]", budgets, tc.want)
			}
		})
	}
}

func TestDeviceMemoryRejectsNonStringDefault(t *testing.T) {
	output, err := templateChart(t, "--set", "featureGates.HAMiCoreSupport=false,driver.preConfiguredDeviceMemory=0")
	if err == nil || !strings.Contains(string(output), "driver.preConfiguredDeviceMemory must be a Kubernetes Quantity string") {
		t.Fatalf("expected Helm to reject the numeric memory budget, got %v\n%s", err, output)
	}
}

func TestWSL2WholeGPU(t *testing.T) {
	for _, gates := range []string{"WSL2Support=true", "WSL2Support=true,featureGates.HAMiCoreSupport=false"} {
		pod := renderDaemonSet(t, "--set", "featureGates."+gates).Spec.Template.Spec
		require.Len(t, pod.InitContainers, 1)
		require.Len(t, pod.Containers, 1)
		volumes := map[string]corev1.Volume{}
		for _, volume := range pod.Volumes {
			volumes[volume.Name] = volume
		}
		require.NotNil(t, volumes["host-wsl-driver"].HostPath)
		require.Equal(t, "/usr/lib/wsl", volumes["host-wsl-driver"].HostPath.Path)
		for _, name := range []string{"driver-root", "driver-root-parent", "host-root", "sysfs", "procfs", "host-vgpu", "host-tmp"} {
			require.NotContains(t, volumes, name)
		}
		for _, c := range []corev1.Container{pod.InitContainers[0], pod.Containers[0]} {
			require.Contains(t, c.VolumeMounts, corev1.VolumeMount{Name: "host-wsl-driver", MountPath: "/usr/lib/wsl", ReadOnly: true})
			env := map[string]string{}
			for _, v := range c.Env {
				require.NotContains(t, env, v.Name)
				env[v.Name] = v.Value
			}
			if c.Name == "init-container" {
				require.Equal(t, "true", env["WSL2_SUPPORT"])
				continue
			}
			require.Equal(t, "gpus", c.Name)
			require.Nil(t, c.Lifecycle)
			require.Equal(t, "/", env["NVIDIA_DRIVER_ROOT"])
			require.Equal(t, "/", env["DRIVER_ROOT_CTR_PATH"])
			require.Equal(t, "/usr/lib/wsl/lib", env["LD_LIBRARY_PATH"])
			require.NotContains(t, env, "HAMI_HOST_HOOK_PATH")
			require.NotContains(t, env, "PRE_CONFIGURED_DEVICE_MEMORY")
			require.ElementsMatch(t, []string{"HAMiCoreSupport=false", "WSL2Support=true"},
				strings.Split(strings.TrimSuffix(env["FEATURE_GATES"], ","), ","))
		}
	}
}

func TestWSL2DeviceClass(t *testing.T) {
	for setting, deviceType := range map[string]string{
		"featureGates.WSL2Support=true":  "gpu",
		"featureGates.WSL2Support=false": "hami-gpu",
		"featureGates=null":              "hami-gpu",
	} {
		output, err := templateChart(t, "--set", setting, "--show-only", "templates/deviceclass-hami-gpu.yaml")
		require.NoError(t, err, "%s", output)
		var class resourceapi.DeviceClass
		require.NoError(t, yaml.Unmarshal(output, &class))
		require.Len(t, class.Spec.Selectors, 1)
		require.NotNil(t, class.Spec.Selectors[0].CEL)
		require.Contains(t, class.Spec.Selectors[0].CEL.Expression, ".type == '"+deviceType+"'")
	}
}

func TestWSL2Disabled(t *testing.T) {
	pod := renderDaemonSet(t, "--set", "nvidiaDriverRoot=/run/nvidia/driver").Spec.Template.Spec
	driver := pod.Containers[0]
	require.NotNil(t, driver.Lifecycle)
	require.Contains(t, driver.Lifecycle.PostStart.Exec.Command, "/usr/bin/vgpu-init.sh /usr/local/vgpu")
	for _, v := range driver.Env {
		require.NotEqual(t, "FEATURE_GATES", v.Name)
	}
	for _, volume := range pod.Volumes {
		require.NotEqual(t, "host-wsl-driver", volume.Name)
	}
}

func TestWSL2InvalidSettings(t *testing.T) {
	const wsl = "featureGates.WSL2Support=true"
	for _, gate := range []string{
		"HAMiCoreSupport", "TimeSlicingSettings", "MPSSupport", "PassthroughSupport", "NVMLDeviceHealthCheck",
		"DynamicMIG", "ComputeDomainCliques", "ConsumableShares", "FabricManagerPartitioning", "DeviceMetadata",
	} {
		output, err := templateChart(t, "--set", wsl+",featureGates."+gate+"=true")
		require.Error(t, err, gate)
		require.Contains(t, string(output), "featureGates."+gate)
	}
	for _, gate := range []string{"WSL2Support", "PassthroughSupport", "MPSSupport", "HAMiCoreSupport"} {
		output, err := templateChart(t, "--set", wsl, "--set-string", "featureGates."+gate+"=false")
		require.Error(t, err, gate)
		require.Contains(t, string(output), "featureGates."+gate+" must be a boolean")
	}
	output, err := templateChart(t, "--set", wsl, "--set", "kubeletPlugin.containers.gpus.env[0].name=FEATURE_GATES")
	require.Error(t, err)
	require.Contains(t, string(output), "FEATURE_GATES")
	for _, setting := range []string{"nvidiaDriverRoot=/run/nvidia/driver", "monitor.enabled=true", "maskNvidiaDriverParams=true"} {
		output, err := templateChart(t, "--set", wsl, "--set", setting)
		require.Error(t, err, setting)
		require.Contains(t, string(output), strings.SplitN(setting, "=", 2)[0])
	}
}
