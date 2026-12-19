// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp.Cuda;
using TensorSharp.GGML;

namespace TensorSharp.Models
{
    /// <summary>
    /// The backend a host runs when it is not told one (no <c>--backend</c>, no <c>BACKEND</c>, no config-file key), and why.
    /// <see cref="Warning"/> is set when a GPU was found but could not be used, so the host says once what it gave up and what
    /// runs instead; <see cref="Hint"/> when a faster backend may exist that is not chosen automatically (a Vulkan device).
    /// </summary>
    public sealed record AutomaticBackendChoice(string Backend, string Reason, string Warning = null, string Hint = null)
    {
        /// <summary>"ggml_cuda (auto: CUDA device found: NVIDIA RTX A5000; --backend overrides)".</summary>
        public string Describe() => $"{Backend} (auto: {Reason}; --backend overrides)";
    }

    /// <summary>
    /// What <see cref="AutomaticBackend.Choose"/> asks of the machine, as delegates so the choice is tested without a GPU
    /// (as <c>BackendCatalog.GetSupportedBackends</c> takes its probes). <see cref="Machine"/> holds the real ones.
    /// </summary>
    public sealed class AutomaticBackendProbes
    {
        /// <summary>True on macOS (Metal is the GPU there).</summary>
        public Func<bool> IsMacOS { get; init; }

        /// <summary>True when the native GGML library was built with this backend (a compile-time check: no device starts).</summary>
        public Func<GgmlBackendType, bool> GgmlBackendBuilt { get; init; }

        /// <summary>The CUDA driver's reading (<see cref="CudaPresence.Probe"/>); may throw.</summary>
        public Func<CudaPresence> ProbeCuda { get; init; }

        /// <summary>The Vulkan devices a Vulkan-enabled build sees (names), for the hint only; may throw.</summary>
        public Func<IReadOnlyList<string>> ProbeVulkanDevices { get; init; }

        /// <summary>The real probes: the OS, the native library's compile flags, the CUDA driver, ggml-vulkan's device list.</summary>
        public static AutomaticBackendProbes Machine { get; } = new()
        {
            IsMacOS = OperatingSystem.IsMacOS,
            GgmlBackendBuilt = GgmlBasicOps.CanInitializeBackend,
            ProbeCuda = CudaPresence.Probe,
            ProbeVulkanDevices = () =>
            {
                int count = GgmlBasicOps.GetVulkanDeviceCount();
                var names = new List<string>(count);
                for (int i = 0; i < count; i++)
                    names.Add(GgmlBasicOps.GetVulkanDeviceDescription(i) ?? $"device {i}");
                return names;
            },
        };
    }

    /// <summary>
    /// The default backend of TensorSharp.Server.Host and TensorSharp.Cli, decided in one place: <c>ggml_metal</c> on macOS;
    /// elsewhere <see cref="CudaBackend"/> when the native library was built with CUDA and the driver reports a CUDA device
    /// TensorSharp runs on, else <c>ggml_cpu</c>. A CUDA device that is there but cannot be used (a driver older than CUDA 13,
    /// a GPU below compute capability 7.5, a CPU-only build, a driver call that fails) is not a quiet fallback: the choice
    /// carries a warning naming what was given up and what runs instead. A Vulkan device does not change the choice (release
    /// archives are built without Vulkan, and an integrated GPU can be slower than the CPU); it adds a hint.
    /// An explicit <c>--backend</c> is never second-guessed: the hosts ask this only when none was named.
    /// </summary>
    public static class AutomaticBackend
    {
        /// <summary>
        /// THE CUDA backend chosen automatically. <c>ggml_cuda</c> is the CUDA backend every family loads on with its fast
        /// executor: the direct <c>cuda</c> backend refuses MiniMax-M3.1 and runs GLM 5.x (<c>glm-dsa</c>) and Muse Spark
        /// through slower managed per-op paths, while ggml_cuda runs their native whole-model executors. Change this one
        /// constant to change the automatic flavour.
        /// </summary>
        public const string CudaBackend = "ggml_cuda";

        /// <summary>The backend without a usable GPU.</summary>
        public const string CpuBackend = "ggml_cpu";

        /// <summary>The backend on macOS.</summary>
        public const string MacBackend = "ggml_metal";

        private static readonly Lazy<AutomaticBackendChoice> s_machine = new(() => Choose(AutomaticBackendProbes.Machine));

        /// <summary>This machine's choice, probed once per process (so its warning is said once).</summary>
        public static AutomaticBackendChoice ForThisMachine => s_machine.Value;

        /// <summary>Decide from <paramref name="probes"/> (see the class summary).</summary>
        public static AutomaticBackendChoice Choose(AutomaticBackendProbes probes)
        {
            ArgumentNullException.ThrowIfNull(probes);
            if (probes.IsMacOS())
                return new AutomaticBackendChoice(MacBackend, "macOS, Metal");

            CudaPresence cuda;
            try
            {
                cuda = probes.ProbeCuda() ?? CudaPresence.NoDriver;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                return Cpu("the CUDA driver probe failed",
                    $"Automatic backend: the CUDA driver is installed but probing it failed ({ex.Message}); {CudaBackend} is not " +
                    $"used and {CpuBackend} runs instead. Pass --backend {CudaBackend} to try the GPU anyway.");
            }

            if (!cuda.DriverFound || cuda.DeviceCount == 0)
                return Cpu(cuda.DriverFound ? "the CUDA driver reports no device" : "no CUDA device", warning: null);

            string device = Name(cuda);
            if (cuda.UsableDeviceCount == 0)
                return Cpu($"{device} cannot run TensorSharp's CUDA backends",
                    $"Automatic backend: found {device}, but {cuda.UnusableReason ?? "it is not usable"} {CudaBackend} is not " +
                    $"used and {CpuBackend} runs instead.");

            if (!BuiltWith(probes, GgmlBackendType.Cuda))
                return Cpu($"{device} found, but this build has no CUDA",
                    $"Automatic backend: found {device}, but this build of the native library has no CUDA backend (a CPU-only " +
                    $"build or archive), so {CudaBackend} is not available and {CpuBackend} runs instead. Use a CUDA build (the " +
                    "*-cuda release archive) to run on the GPU.");

            string count = cuda.UsableDeviceCount > 1 ? $" (and {cuda.UsableDeviceCount - 1} more)" : string.Empty;
            return new AutomaticBackendChoice(CudaBackend, $"CUDA device found: {device}{count}");

            AutomaticBackendChoice Cpu(string reason, string warning)
                => new(CpuBackend, reason, warning, VulkanHint(probes));
        }

        private static string Name(CudaPresence cuda)
            => string.IsNullOrWhiteSpace(cuda.DeviceName) ? "a CUDA device" : cuda.DeviceName.Trim();

        private static bool BuiltWith(AutomaticBackendProbes probes, GgmlBackendType type)
        {
            try { return probes.GgmlBackendBuilt(type); }
            catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException
                                        or MarshalDirectiveException)
            {
                return false;
            }
        }

        /// <summary>One line naming a Vulkan device a Vulkan-enabled build sees, or null.</summary>
        private static string VulkanHint(AutomaticBackendProbes probes)
        {
            if (probes.ProbeVulkanDevices == null || !BuiltWith(probes, GgmlBackendType.Vulkan))
                return null;
            IReadOnlyList<string> devices;
            try { devices = probes.ProbeVulkanDevices(); }
            catch (Exception ex) when (ex is not OutOfMemoryException) { return null; }
            if (devices == null || devices.Count == 0)
                return null;
            return $"A Vulkan device was found ({devices[0]}{(devices.Count > 1 ? $" and {devices.Count - 1} more" : "")}); " +
                   "--backend ggml_vulkan may be faster than ggml_cpu. It is not chosen automatically.";
        }
    }
}
