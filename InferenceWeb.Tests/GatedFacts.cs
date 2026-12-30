using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;
using Xunit.Sdk;

namespace InferenceWeb.Tests
{
    /// <summary>
    /// Environment probes shared by the gated fact attributes below. Probe
    /// results are cached: attributes run at discovery time for every test.
    /// </summary>
    internal static class TestGates
    {
        // The probes are banned from test code (BannedSymbols.txt) so gating
        // can't silently regress to in-test checks; this is the one caller.
#pragma warning disable RS0030
        private static readonly Lazy<bool> CudaAvailable = new(() =>
        {
            if (Environment.GetEnvironmentVariable("TS_TEACHER_TOKEN_EXPORT") == "1") return false;
            try { return TensorSharp.Cuda.CudaBackend.IsAvailable(); }
            catch { return false; }
        });

        private static readonly Lazy<bool> MlxAvailable = new(() =>
        {
            if (Environment.GetEnvironmentVariable("TS_TEACHER_TOKEN_EXPORT") == "1") return false;
            try { return TensorSharp.MLX.MlxBackend.IsAvailable(); }
            catch { return false; }
        });
#pragma warning restore RS0030

        public static string CudaSkip =>
            CudaAvailable.Value ? null : "Requires a CUDA device.";

        private static readonly Lazy<int> CudaDevices = new(() =>
        {
            if (!CudaAvailable.Value) return 0;
            try { return TensorSharp.Cuda.CudaDevice.GetDeviceCount(); }
            catch { return 0; }
        });

        /// <summary>The CUDA devices the process sees: GPUs, whatever GGML_CUDA_DEVICES makes of them for ggml-cuda (0 without
        /// the CUDA backend).</summary>
        public static int CudaDeviceCount => CudaDevices.Value;

        /// <summary>Skip reason for a test that spreads work over <paramref name="count"/> CUDA devices.</summary>
        public static string CudaDevicesSkip(int count) =>
            CudaSkip ?? (CudaDevices.Value >= count ? null : $"Requires {count} CUDA devices; {CudaDevices.Value} visible.");

        /// <summary>
        /// Skip reason for a test about a file nvcc writes into the test output's cuda_kernels
        /// folder (a kernel module's PTX or fatbin), or null when this build wrote it. A build
        /// without nvcc copies the committed PTX baseline there instead, and writes no fatbin and
        /// no module that has no baseline (tensorsharp_fp4_kernels), which would leave such a
        /// test nothing to check.
        /// </summary>
        public static string NvccOutputSkip(string fileName)
        {
            string built = Path.Combine(AppContext.BaseDirectory, "cuda_kernels", fileName);
            if (!File.Exists(built))
                return $"Requires an nvcc build: the test output has no cuda_kernels/{fileName}.";
            for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
            {
                string committed = Path.Combine(dir.FullName, "TensorSharp.Backends.Cuda", "native", "ptx", fileName);
                if (File.Exists(committed))
                    return File.ReadAllBytes(built).AsSpan().SequenceEqual(File.ReadAllBytes(committed))
                        ? $"Requires an nvcc build: cuda_kernels/{fileName} is the committed baseline."
                        : null;
            }
            return null;
        }

        /// <summary>
        /// Skip reason for a test that launches a direct-CUDA kernel whose body is guarded by
        /// <c>__CUDA_ARCH__ &gt;= 800</c> (tensor-core MMA, cp.async), or null when the
        /// <paramref name="module"/> the test loads keeps those bodies on device 0. The committed
        /// compute_75 baseline (what a build without nvcc loads) and an nvcc build for an sm_7x
        /// GPU compile them to nothing or to a trap. The engines never launch them there
        /// (<c>CudaKernels.ArchGuardedKernelsUsable</c>), and a test that did would read
        /// unwritten output. The arch is the module PTX's <c>.target</c>, which an nvcc build's
        /// fatbin shares.
        /// </summary>
        public static string TensorCoreKernelsSkip(string module)
        {
            if (CudaSkip != null)
                return CudaSkip;
            try
            {
                string path = TensorSharp.Cuda.CudaKernels.LocatePtxPath(module + ".ptx");
                if (path == null)
                    return $"Requires {module}.ptx.";
                int arch = TensorSharp.Cuda.CudaModule.ParsePtxTargetArch(File.ReadAllBytes(path));
                var device = TensorSharp.Cuda.CudaDevice.GetDevice(0);
                int sm = device.ComputeCapabilityMajor * 10 + device.ComputeCapabilityMinor;
                return TensorSharp.Cuda.CudaKernels.ArchGuardedKernelsUsable(arch, device.ComputeCapabilityMajor) && sm >= arch
                    ? null
                    : $"Requires sm_80+ tensor-core kernel bodies: {module} is compiled for sm_{arch} and GPU 0 is sm_{sm}. " +
                      "The committed compute_75 baseline (a build without nvcc) and an nvcc build for an older GPU compile them to nothing.";
            }
            catch (Exception ex)
            {
                return $"Requires a readable {module} module and GPU 0 ({ex.GetType().Name}: {ex.Message}).";
            }
        }

        private static readonly Lazy<(int Cc, int ImageArch, bool Current, bool FromFatbin, bool Attn8, string Error)> FlashPrefillImage = new(() =>
        {
            try
            {
                var device = TensorSharp.Cuda.CudaDevice.GetDevice(0);
                int cc = device.ComputeCapabilityMajor * 10 + device.ComputeCapabilityMinor;
                using var context = TensorSharp.Cuda.CudaContext.Create(0);
                context.MakeCurrent();
                using var kernels = TensorSharp.Cuda.CudaFlashPrefillKernels.Create();
                return (cc, kernels.ImageArch, kernels.IsCurrent, kernels.FromFatbin, kernels.Runs8BitPrompt(256), null);
            }
            catch (Exception ex)
            {
                return (0, 0, false, false, false, $"{ex.GetType().Name}: {ex.Message}");
            }
        });

        /// <summary>
        /// Skip reason for a test that launches the 8-bit prompt attention (tensorsharp_flash_prefill's
        /// ts_flash_prompt_i8e4_d256), or null when the module this process loads carries it on GPU 0: an sm_120a /
        /// sm_121a image on an RTX Blackwell GPU. Everywhere else its kernels trap and the executor never takes them.
        /// </summary>
        public static string PromptAttention8Skip
        {
            get
            {
                if (CudaSkip != null) return CudaSkip;
                var image = FlashPrefillImage.Value;
                if (image.Error != null) return $"Requires a loadable tensorsharp_flash_prefill module on GPU 0 ({image.Error}).";
                return image.Attn8 ? null
                    : $"Requires the 8-bit prompt attention (an sm_120a / sm_121a tensorsharp_flash_prefill image on an RTX Blackwell GPU): " +
                      $"GPU 0 is sm_{image.Cc}, the loaded image is arch {image.ImageArch} (current: {image.Current}), and its attn8 probe reports 0.";
            }
        }

        /// <summary>Skip reason for a test about an RTX Blackwell build (GPU 0 of CC 12.x running the fatbin's sm_12Xa code of
        /// tensorsharp_flash_prefill), or null on one.</summary>
        public static string RtxBlackwellImageSkip
        {
            get
            {
                if (CudaSkip != null) return CudaSkip;
                var image = FlashPrefillImage.Value;
                if (image.Error != null) return $"Requires a loadable tensorsharp_flash_prefill module on GPU 0 ({image.Error}).";
                return RtxBlackwellImageSkipFor(image.Cc, image.ImageArch, image.Current, image.FromFatbin);
            }
        }

        /// <summary>
        /// <see cref="RtxBlackwellImageSkip"/> for GPU 0 of compute capability <paramref name="cc"/> (major x 10 + minor) and a
        /// loaded image of <paramref name="imageArch"/> (its __CUDA_ARCH__ / 10): null only when the image is current and is
        /// the fatbin's code for exactly this GPU's arch, which the build compiles for the arch-specific sm_12Xa target. The
        /// arch number alone cannot tell: a PTX file (CudaEmitFatbin=false) or the fatbin's own compute_120 PTX that a
        /// different 12.x GPU JITs (an RTX 50xx build copied to a GB10) read 120 as sm_120a code does, and carry no 'a' code.
        /// </summary>
        internal static string RtxBlackwellImageSkipFor(int cc, int imageArch, bool current, bool fromFatbin)
        {
            if (cc / 10 != 12) return $"Requires an RTX Blackwell GPU (CC 12.x); GPU 0 is sm_{cc}.";
            if (!current) return $"Requires a current tensorsharp_flash_prefill image for this build (the loaded one is stale, arch {imageArch}).";
            if (!fromFatbin || imageArch != cc)
                return $"Requires the build's fatbin with sm_{cc}a code for this GPU: the loaded tensorsharp_flash_prefill image is " +
                       $"{(fromFatbin ? "the fatbin's" : "a PTX file's")} arch {imageArch} code (a PTX-only build, a fatbin without {cc} in " +
                       "CudaFatbinArchitectures, or one built for another 12.x GPU carries no sm_12Xa code).";
            return null;
        }

        private static readonly Lazy<string> Fp4TensorCoresRefusal = new(() =>
        {
            try
            {
                using var context = TensorSharp.Cuda.CudaContext.Create(0);
                context.MakeCurrent();
                if (!TensorSharp.Cuda.CudaFp4Kernels.TryCreate(out TensorSharp.Cuda.CudaFp4Kernels kernels, out string reason))
                    return reason;
                kernels.Dispose();
                return null;
            }
            catch (Exception ex)
            {
                return $"{ex.GetType().Name}: {ex.Message}";
            }
        });

        /// <summary>
        /// Skip reason for a test that launches the FP4 tensor-core products (tensorsharp_fp4_kernels' W4A4 GEMMs, the planar NVFP4
        /// matvec), or null when the module this process loads carries them on GPU 0: a current sm_120a / sm_121a image. Everywhere
        /// else <c>CudaAllocator.Fp4Kernels</c> is null, NVFP4 weights stay ggml blocks and none of those routes exists.
        /// </summary>
        public static string Fp4TensorCoresSkip
        {
            get
            {
                if (CudaSkip != null) return CudaSkip;
                string refusal = Fp4TensorCoresRefusal.Value;
                return refusal == null ? null : $"Requires the FP4 tensor-core products of tensorsharp_fp4_kernels on GPU 0: {refusal.TrimEnd('.')}.";
            }
        }

        /// <summary>
        /// Skip reason for a test about the page locks the host-expert streams take (host_pin_range), or null to run: they are
        /// taken only on Linux, where the process's pin budget is known (cgroup limit or MemTotal); elsewhere the budget is
        /// zero and every stream copies pageable memory.
        /// </summary>
        public static string HostPageLocksSkip =>
            OperatingSystem.IsLinux() ? null : "Requires Linux: the host-expert streams lock pages only where the pin budget is known.";

        public static string MlxSkip =>
            MlxAvailable.Value ? null : "Requires the MLX native backend.";

        // Video tests synthesise their own clip rather than carry a binary fixture, so
        // they need an OpenCV build that can ENCODE. The slim runtimes ship videoio
        // without every encoder; probe once by actually writing a tiny clip.
        private static readonly Lazy<bool> VideoWritable = new(() =>
        {
            if (Environment.GetEnvironmentVariable("TS_TEACHER_TOKEN_EXPORT") == "1") return false;
            string dir = Path.Combine(Path.GetTempPath(), "ts-video-gate-" + Guid.NewGuid().ToString("N"));
            try { return VideoFixture.TryWrite(Path.Combine(dir, "probe.mp4"), frames: 4) != null; }
            catch { return false; }
            finally { try { Directory.Delete(dir, recursive: true); } catch { /* best effort */ } }
        });

        public static string VideoSkip =>
            VideoWritable.Value ? null : "Requires an OpenCV build that can encode video.";

        /// <summary>
        /// The GGML backend <see cref="GgmlBackendTestInitializer"/> pins for this
        /// process, from <c>TS_TEST_GGML_BACKEND</c> (default cpu). One place, so the
        /// initializer, the gates below and tests that follow the pin agree. A name it does not know ends the run at its
        /// start: <c>ggml_cuda</c> had pinned ggml_cpu, and a machine's CUDA suite had run on its CPU.
        /// </summary>
        public static TensorSharp.GGML.GgmlBackendType PinnedGgmlBackendType =>
            (Environment.GetEnvironmentVariable("TS_TEST_GGML_BACKEND") ?? "cpu").Trim().ToLowerInvariant() switch
            {
                "metal" => TensorSharp.GGML.GgmlBackendType.Metal,
                "cuda" => TensorSharp.GGML.GgmlBackendType.Cuda,
                "vulkan" => TensorSharp.GGML.GgmlBackendType.Vulkan,
                "cpu" or "" => TensorSharp.GGML.GgmlBackendType.Cpu,
                var other => throw new InvalidOperationException($"TS_TEST_GGML_BACKEND={other}: the tests know cpu, metal, cuda and vulkan."),
            };

        /// <summary>The pinned GGML backend as the model-level <see cref="BackendType"/>.</summary>
        public static BackendType PinnedGgmlBackend => PinnedGgmlBackendType switch
        {
            TensorSharp.GGML.GgmlBackendType.Metal => BackendType.GgmlMetal,
            TensorSharp.GGML.GgmlBackendType.Cuda => BackendType.GgmlCuda,
            TensorSharp.GGML.GgmlBackendType.Vulkan => BackendType.GgmlVulkan,
            _ => BackendType.GgmlCpu,
        };

        /// <summary>The native GGML backend of a model-level GGML <see cref="BackendType"/>; any other backend is an error
        /// (never a silent ggml-cpu, which a process pinned to another GGML backend cannot initialize).</summary>
        public static TensorSharp.GGML.GgmlBackendType GgmlBackendTypeOf(BackendType backend) => backend switch
        {
            BackendType.GgmlCpu => TensorSharp.GGML.GgmlBackendType.Cpu,
            BackendType.GgmlMetal => TensorSharp.GGML.GgmlBackendType.Metal,
            BackendType.GgmlCuda => TensorSharp.GGML.GgmlBackendType.Cuda,
            BackendType.GgmlVulkan => TensorSharp.GGML.GgmlBackendType.Vulkan,
            _ => throw new ArgumentOutOfRangeException(nameof(backend), backend, "not a GGML backend"),
        };

        /// <summary>
        /// Skip reason for a test that constructs <paramref name="required"/> in a
        /// process pinned to another GGML backend, or null to run. The native bridge
        /// allows one GGML backend per process, so such a test can only ever fail
        /// with "A different GGML backend was already initialized"; it belongs to
        /// the lane that pins its backend. Non-GGML backends never conflict.
        /// </summary>
        public static string GgmlPinSkip(BackendType required)
        {
            if (required is not (BackendType.GgmlCpu or BackendType.GgmlMetal or BackendType.GgmlCuda or BackendType.GgmlVulkan))
                return null;
            BackendType pinned = PinnedGgmlBackend;
            if (required == pinned)
                return null;
            string name = required switch
            {
                BackendType.GgmlMetal => "metal",
                BackendType.GgmlCuda => "cuda",
                BackendType.GgmlVulkan => "vulkan",
                _ => "cpu",
            };
            return $"Requires TS_TEST_GGML_BACKEND={name}: this test constructs {required}, and this process pins {pinned} (one GGML backend per process).";
        }

        /// <summary>
        /// Skip reason for a test that runs <paramref name="architecture"/> on the pinned GGML
        /// backend (<see cref="PinnedGgmlBackend"/>), or null to run. The architecture's serving
        /// contract lists the backends it runs on (<c>Serving.Backends</c>) and its model refuses
        /// the others at load, so in a lane that pins another backend such a test could only see
        /// that refusal. The gate reads the contract itself: a backend the architecture comes to
        /// declare is tested in its lane from then on.
        /// </summary>
        public static string PinnedGgmlServesSkip(string architecture)
        {
            if (!TensorSharp.Models.Architecture.ModelArchitectureRegistry.TryGet(architecture, out var descriptor))
                throw new ArgumentException($"No architecture '{architecture}' is registered.", nameof(architecture));
            BackendType pinned = PinnedGgmlBackend;
            if (descriptor.Serving.Backends.Contains(pinned))
                return null;
            return $"{descriptor.DisplayName ?? descriptor.Id} runs on " +
                $"{TensorSharp.Models.Architecture.BackendNames.Describe(descriptor.Serving.Backends)}; this process pins " +
                $"{TensorSharp.Models.Architecture.BackendNames.OptionName(pinned)} (TS_TEST_GGML_BACKEND), which its model refuses at load.";
        }

        /// <summary>The devices the pinned GGML backend addresses (ggml-cuda's GGML_CUDA_DEVICES=N makes N of fewer GPUs); 0
        /// without one.</summary>
        public static int GgmlDeviceCount => PinnedGgmlDevices.Value;

        private static readonly Lazy<int> PinnedGgmlDevices = new(() =>
        {
            if (Environment.GetEnvironmentVariable("TS_TEACHER_TOKEN_EXPORT") == "1") return 0;
            try { return TensorSharp.GGML.GgmlBasicOps.GetGpuDeviceCount(PinnedGgmlBackendType); }
            catch { return 0; }
        });

        /// <summary>
        /// Skip reason for a test that spreads a <paramref name="backend"/> model over
        /// <paramref name="count"/> devices (a tensor-parallel group), or null to run. The
        /// process must pin that backend (<see cref="GgmlPinSkip"/>), which must address that
        /// many devices - the count ModelBase checks before it builds the group. Unlike
        /// <see cref="CudaDevicesSkip"/> this follows ggml-cuda's GGML_CUDA_DEVICES=N, which
        /// emulates N devices on fewer GPUs, so one GPU can run such a test.
        /// </summary>
        public static string GgmlDevicesSkip(BackendType backend, int count)
        {
            string skip = GgmlPinSkip(backend);
            if (skip != null)
                return skip;
            int visible = PinnedGgmlDevices.Value;
            if (visible >= count)
                return null;
            return backend == BackendType.GgmlCuda
                ? $"Requires {count} ggml-cuda devices; {visible} visible (GGML_CUDA_DEVICES={count} emulates them on one GPU)."
                : $"Requires {count} {backend} devices; {visible} visible.";
        }

        /// <summary>Skip reason for a test of TensorSharp's own kernels on ggml_metal (<see cref="GgmlMetalStepKernels"/>), or null
        /// to run: not every Apple GPU takes each of them. (In another lane the pin's reason stands.)</summary>
        public static string MetalKernelsSkip(BackendType backend, MetalKernels kernels)
        {
            if (kernels == MetalKernels.None || backend != BackendType.GgmlMetal || GgmlPinSkip(backend) != null)
                return null;
            return s_metalKernels.GetOrAdd(kernels, static part =>
            {
                TensorSharp.GGML.GgmlBasicOps.EnsureBackendAvailable(TensorSharp.GGML.GgmlBackendType.Metal);
                bool runs = part switch
                {
                    MetalKernels.Steps => TensorSharp.GGML.GgmlMetalStepKernels.Available,
                    MetalKernels.DeltaNets => TensorSharp.GGML.GgmlMetalStepKernels.DeltaNetsAvailable,
                    MetalKernels.DeltaNetBlocks => TensorSharp.GGML.GgmlMetalStepKernels.PromptBlocksAvailable,
                    MetalKernels.Attention => TensorSharp.GGML.GgmlMetalStepKernels.AttentionAvailable,
                    MetalKernels.FullAttention => TensorSharp.GGML.GgmlMetalStepKernels.FullAttentionAvailable,
                    MetalKernels.PromptAttention => TensorSharp.GGML.GgmlMetalStepKernels.PromptAttentionAvailable,
                    MetalKernels.PromptExperts => TensorSharp.GGML.GgmlMetalPromptExperts.Available,
                    _ => throw new ArgumentOutOfRangeException(nameof(kernels)),
                };
                return runs ? null : $"This GPU does not run TensorSharp's {part} kernels on ggml_metal.";
            });
        }

        private static readonly System.Collections.Concurrent.ConcurrentDictionary<MetalKernels, string> s_metalKernels = new();

        /// <summary>
        /// Skip reason for weight-gated tests, or null to run. The env var may
        /// name a file or a directory; with <paramref name="ggufContains"/> the
        /// directory must hold a matching GGUF (see <see cref="FindGguf"/>).
        /// </summary>
        public static string ModelSkip(string envVar, string ggufContains = null)
        {
            string value = Environment.GetEnvironmentVariable(envVar);
            if (string.IsNullOrEmpty(value))
                return $"Requires model weights ({envVar} not set).";
            if (File.Exists(value))
                return null;
            if (!Directory.Exists(value))
                return $"Requires model weights ({envVar} points to a missing path).";
            if (ggufContains != null && FindGguf(value, ggufContains) == null)
                return $"Requires model weights (no '*{ggufContains}*' GGUF under {envVar}).";
            return null;
        }

        /// <summary>
        /// File name of the GGML native library on this OS, for tests that pin the
        /// mapped module's identity (Windows loads GgmlOps.dll; Linux and macOS load
        /// the lib-prefixed .so/.dylib).
        /// </summary>
        public static string NativeGgmlOpsFileName =>
            OperatingSystem.IsWindows() ? "GgmlOps.dll"
            : OperatingSystem.IsMacOS() ? "libGgmlOps.dylib"
            : "libGgmlOps.so";

        public static bool IsNativeGgmlOps(string path)
            => string.Equals(Path.GetFileName(path), NativeGgmlOpsFileName, StringComparison.OrdinalIgnoreCase);

        /// <summary>
        /// Identify the actual loaded library after native execution. macOS
        /// Process.Modules omits dlopen-loaded libraries, so query dyld's mapped
        /// image table there. Never substitute an unobserved on-disk candidate.
        /// </summary>
        public static string MappedNativeGgmlOpsPath()
        {
            IEnumerable<string> paths;
            if (OperatingSystem.IsMacOS())
                paths = MacMappedImagePaths();
            else
            {
                using var process = Process.GetCurrentProcess();
                paths = process.Modules.Cast<ProcessModule>().Select(module => module.FileName).ToArray();
            }
            string[] matches = paths.Where(IsNativeGgmlOps).Distinct(StringComparer.Ordinal).ToArray();
            if (matches.Length != 1)
                throw new InvalidOperationException($"Expected one mapped {NativeGgmlOpsFileName}; observed {matches.Length}: {string.Join(", ", matches)}");
            return matches[0];
        }

        private static IEnumerable<string> MacMappedImagePaths()
        {
            uint count = DyldImageCount();
            for (uint index = 0; index < count; ++index)
            {
                string path = Marshal.PtrToStringUTF8(DyldGetImageName(index));
                if (!string.IsNullOrEmpty(path)) yield return path;
            }
        }

        [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "_dyld_image_count")]
        private static extern uint DyldImageCount();

        [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "_dyld_get_image_name")]
        private static extern IntPtr DyldGetImageName(uint index);

        /// <summary>
        /// An explicit model file, or the first GGUF in <paramref name="dir"/> whose name contains
        /// <paramref name="contains"/> (case-insensitive; '|' separates
        /// accepted alternatives, e.g. "gpt-oss|gpt_oss"), skipping companion
        /// files (mmproj / assistant and DFlash drafters). Shared by the attributes and the
        /// per-class loaders so the skip decision and the load pick the same file.
        /// </summary>
        public static string FindGguf(string dir, string contains)
            => MatchingGgufs(dir, contains).FirstOrDefault();

        /// <summary>
        /// Same match rule as <see cref="FindGguf"/>, smallest file first. For a
        /// test that only needs SOME model of a family, the smallest quant loads
        /// fastest and leaves the most room beside it — which matters on a Mac
        /// where a 27B Q8_0 is 27 GB against a 40 GB Metal working set. The
        /// predicate is deliberately shared: the gate and the loader may disagree
        /// about WHICH match to take, never about what counts as a match.
        /// </summary>
        public static string FindSmallestGguf(string dir, string contains)
            => MatchingGgufs(dir, contains)
                .OrderBy(p => new FileInfo(p).Length)
                .FirstOrDefault();

        private static IEnumerable<string> MatchingGgufs(string dir, string contains)
        {
            // ModelSkip accepts an explicit file without applying the directory
            // name filter. Keep the loader aligned with that discovery contract.
            if (File.Exists(dir)) return new[] { dir };
            string[] alternatives = contains.ToLowerInvariant().Split('|');
            return Directory.GetFiles(dir, "*.gguf").Where(p =>
            {
                string n = Path.GetFileName(p).ToLowerInvariant();
                return alternatives.Any(n.Contains)
                    && !n.Contains("mmproj") && !n.Contains("assistant") && !n.Contains("dflash");
            });
        }
    }

    /// <summary>
    /// Emits the Requires trait(s) declared by a gated fact attribute, so
    /// --filter "Requires!=..." lanes work without a separate [Trait] line.
    /// </summary>
    public sealed class RequiresTraitDiscoverer : ITraitDiscoverer
    {
        public IEnumerable<KeyValuePair<string, string>> GetTraits(IAttributeInfo traitAttribute)
        {
            foreach (string value in traitAttribute.GetNamedArgument<string>("RequiresValue").Split(','))
                yield return new KeyValuePair<string, string>("Requires", value);
        }
    }

    /// <summary>
    /// [Fact] that needs a CUDA device: skips visibly when none is present and
    /// carries Requires=Cuda. Passing a model env var adds the Requires=Models
    /// gate on the same test.
    /// </summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class CudaFactAttribute : FactAttribute, ITraitAttribute
    {
        public string RequiresValue { get; }

        public CudaFactAttribute(string modelEnvVar = null, string ggufContains = null)
        {
            RequiresValue = modelEnvVar == null ? "Cuda" : "Cuda,Models";
            Skip = TestGates.CudaSkip
                ?? (modelEnvVar == null ? null : TestGates.ModelSkip(modelEnvVar, ggufContains));
        }

        /// <summary>A file the test needs nvcc to have written into cuda_kernels; skips without it (<see cref="TestGates.NvccOutputSkip"/>).</summary>
        public string NvccOutput
        {
            get => _nvccOutput;
            set { _nvccOutput = value; Skip ??= TestGates.NvccOutputSkip(value); }
        }
        private string _nvccOutput;

        /// <summary>The kernel module whose sm_80+ tensor-core kernels the test launches; skips where they have no body (<see cref="TestGates.TensorCoreKernelsSkip"/>).</summary>
        public string TensorCoreModule
        {
            get => _tensorCoreModule;
            set { _tensorCoreModule = value; Skip ??= TestGates.TensorCoreKernelsSkip(value); }
        }
        private string _tensorCoreModule;

        /// <summary>The GGML backend the test constructs; skips unless the process pins it (<see cref="TestGates.GgmlPinSkip"/>).</summary>
        public BackendType GgmlBackend
        {
            get => _ggmlBackend;
            set { _ggmlBackend = value; Skip ??= TestGates.GgmlPinSkip(value); }
        }
        private BackendType _ggmlBackend;

        /// <summary>The test launches the 8-bit prompt attention; skips where the loaded image has none (<see cref="TestGates.PromptAttention8Skip"/>).</summary>
        public bool PromptAttention8
        {
            get => _promptAttention8;
            set { _promptAttention8 = value; if (value) Skip ??= TestGates.PromptAttention8Skip; }
        }
        private bool _promptAttention8;

        /// <summary>The test is about an RTX Blackwell build; skips elsewhere (<see cref="TestGates.RtxBlackwellImageSkip"/>).</summary>
        public bool RtxBlackwellImage
        {
            get => _rtxBlackwellImage;
            set { _rtxBlackwellImage = value; if (value) Skip ??= TestGates.RtxBlackwellImageSkip; }
        }
        private bool _rtxBlackwellImage;

        /// <summary>The test launches the FP4 tensor-core products; skips where the loaded image has none (<see cref="TestGates.Fp4TensorCoresSkip"/>).</summary>
        public bool Fp4TensorCores
        {
            get => _fp4TensorCores;
            set { _fp4TensorCores = value; if (value) Skip ??= TestGates.Fp4TensorCoresSkip; }
        }
        private bool _fp4TensorCores;

        /// <summary>The test counts the page locks the host-expert streams take; skips where they take none (<see cref="TestGates.HostPageLocksSkip"/>).</summary>
        public bool HostPageLocks
        {
            get => _hostPageLocks;
            set { _hostPageLocks = value; if (value) Skip ??= TestGates.HostPageLocksSkip; }
        }
        private bool _hostPageLocks;
    }

    /// <summary>
    /// [Fact] that needs at least <c>devices</c> CUDA devices (a layer split, a tensor-parallel
    /// group): skips visibly on a box with fewer. Carries Requires=Cuda (and Models with a model
    /// env var).
    /// </summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class MultiCudaFactAttribute : FactAttribute, ITraitAttribute
    {
        public string RequiresValue { get; }

        public MultiCudaFactAttribute(int devices, string modelEnvVar = null, string ggufContains = null)
        {
            RequiresValue = modelEnvVar == null ? "Cuda" : "Cuda,Models";
            Skip = TestGates.CudaDevicesSkip(devices)
                ?? (modelEnvVar == null ? null : TestGates.ModelSkip(modelEnvVar, ggufContains));
        }

        /// <summary>The GGML backend the test constructs; skips unless the process pins it (<see cref="TestGates.GgmlPinSkip"/>).</summary>
        public BackendType GgmlBackend
        {
            get => _ggmlBackend;
            set { _ggmlBackend = value; Skip ??= TestGates.GgmlPinSkip(value); }
        }
        private BackendType _ggmlBackend;
    }

    /// <summary>[Theory] variant of <see cref="MultiCudaFactAttribute"/>.</summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class MultiCudaTheoryAttribute : TheoryAttribute, ITraitAttribute
    {
        public string RequiresValue { get; }

        public MultiCudaTheoryAttribute(int devices, string modelEnvVar = null, string ggufContains = null)
        {
            RequiresValue = modelEnvVar == null ? "Cuda" : "Cuda,Models";
            Skip = TestGates.CudaDevicesSkip(devices)
                ?? (modelEnvVar == null ? null : TestGates.ModelSkip(modelEnvVar, ggufContains));
        }
    }

    /// <summary>[Theory] variant of <see cref="CudaFactAttribute"/>.</summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class CudaTheoryAttribute : TheoryAttribute, ITraitAttribute
    {
        public string RequiresValue { get; }

        public CudaTheoryAttribute(string modelEnvVar = null, string ggufContains = null)
        {
            RequiresValue = modelEnvVar == null ? "Cuda" : "Cuda,Models";
            Skip = TestGates.CudaSkip
                ?? (modelEnvVar == null ? null : TestGates.ModelSkip(modelEnvVar, ggufContains));
        }

        /// <summary>The kernel module whose sm_80+ tensor-core kernels the test launches; skips where they have no body (<see cref="TestGates.TensorCoreKernelsSkip"/>).</summary>
        public string TensorCoreModule
        {
            get => _tensorCoreModule;
            set { _tensorCoreModule = value; Skip ??= TestGates.TensorCoreKernelsSkip(value); }
        }
        private string _tensorCoreModule;

        /// <summary>The GGML backend the test constructs (a reference model); skips unless the process pins it (<see cref="TestGates.GgmlPinSkip"/>). See <see cref="CudaFactAttribute.GgmlBackend"/>.</summary>
        public BackendType GgmlBackend
        {
            get => _ggmlBackend;
            set { _ggmlBackend = value; Skip ??= TestGates.GgmlPinSkip(value); }
        }
        private BackendType _ggmlBackend;

        /// <summary>The test launches the 8-bit prompt attention; skips where the loaded image has none (<see cref="TestGates.PromptAttention8Skip"/>).</summary>
        public bool PromptAttention8
        {
            get => _promptAttention8;
            set { _promptAttention8 = value; if (value) Skip ??= TestGates.PromptAttention8Skip; }
        }
        private bool _promptAttention8;

        /// <summary>The test launches the FP4 tensor-core products; skips where the loaded image has none (<see cref="TestGates.Fp4TensorCoresSkip"/>).</summary>
        public bool Fp4TensorCores
        {
            get => _fp4TensorCores;
            set { _fp4TensorCores = value; if (value) Skip ??= TestGates.Fp4TensorCoresSkip; }
        }
        private bool _fp4TensorCores;

        /// <summary>The test counts the page locks the host-expert streams take; skips where they take none (<see cref="TestGates.HostPageLocksSkip"/>).</summary>
        public bool HostPageLocks
        {
            get => _hostPageLocks;
            set { _hostPageLocks = value; if (value) Skip ??= TestGates.HostPageLocksSkip; }
        }
        private bool _hostPageLocks;
    }

    /// <summary>
    /// [Fact] about a file nvcc writes into the test output's cuda_kernels folder: skips
    /// visibly in a build without nvcc (<see cref="TestGates.NvccOutputSkip"/>). It needs no
    /// GPU, so it carries no Requires trait.
    /// </summary>
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class NvccFactAttribute : FactAttribute
    {
        public NvccFactAttribute(string fileName)
        {
            Skip = TestGates.NvccOutputSkip(fileName);
        }
    }

    /// <summary>
    /// One row of theory data that spreads a <c>backend</c> model over <c>devices</c> devices: skips visibly unless the
    /// pinned backend addresses that many (<see cref="TestGates.GgmlDevicesSkip"/>), while the theory's rows that need
    /// fewer run. The row form of <see cref="GgmlTheoryAttribute.Devices"/>, for a theory whose rows place the model
    /// differently (--tp 2 beside --tp 4, or a layer split beside the hybrid).
    /// </summary>
    [AttributeUsage(AttributeTargets.Method, AllowMultiple = true)]
    public sealed class GgmlDevicesInlineDataAttribute : DataAttribute
    {
        private readonly object[] _data;

        public GgmlDevicesInlineDataAttribute(BackendType backend, int devices, params object[] data)
        {
            _data = data;
            Skip = TestGates.GgmlDevicesSkip(backend, devices);
        }

        public override IEnumerable<object[]> GetData(System.Reflection.MethodInfo testMethod) => new[] { _data };
    }

    /// <summary>[InlineData] for a row of a theory on ggml_metal that is about TensorSharp's own kernels, which skips alone on a GPU that
    /// does not take them: the row form of <see cref="GgmlTheoryAttribute.Kernels"/>.</summary>
    [AttributeUsage(AttributeTargets.Method, AllowMultiple = true)]
    public sealed class MetalKernelsInlineDataAttribute : DataAttribute
    {
        private readonly object[] _data;

        public MetalKernelsInlineDataAttribute(MetalKernels kernels, params object[] data)
        {
            _data = data;
            Skip = TestGates.MetalKernelsSkip(BackendType.GgmlMetal, kernels);
        }

        public override IEnumerable<object[]> GetData(System.Reflection.MethodInfo testMethod) => new[] { _data };
    }

    /// <summary>
    /// [Fact] that needs the MLX native backend: skips visibly when it is
    /// absent and carries Requires=Mlx.
    /// </summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class MlxFactAttribute : FactAttribute, ITraitAttribute
    {
        public string RequiresValue => "Mlx";

        public MlxFactAttribute() => Skip = TestGates.MlxSkip;
    }

    /// <summary>[Theory] variant of <see cref="MlxFactAttribute"/>.</summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class MlxTheoryAttribute : TheoryAttribute, ITraitAttribute
    {
        public string RequiresValue => "Mlx";

        public MlxTheoryAttribute() => Skip = TestGates.MlxSkip;
    }

    /// <summary>
    /// [Fact] that needs to synthesise a video clip: skips visibly when this
    /// machine's OpenCV cannot encode one, and carries Requires=Video.
    /// </summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class VideoFactAttribute : FactAttribute, ITraitAttribute
    {
        public string RequiresValue => "Video";

        public VideoFactAttribute() => Skip = TestGates.VideoSkip;
    }

    /// <summary>[Theory] variant of <see cref="VideoFactAttribute"/>.</summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class VideoTheoryAttribute : TheoryAttribute, ITraitAttribute
    {
        public string RequiresValue => "Video";

        public VideoTheoryAttribute() => Skip = TestGates.VideoSkip;
    }

    /// <summary>
    /// [Fact] that needs no model weights but constructs a fixed GGML backend
    /// (a GgmlContext, or ModelBase.Create with a Ggml* backend). The native bridge
    /// allows one GGML backend per process, so the test runs in the lane whose
    /// TS_TEST_GGML_BACKEND pins that backend (cpu by default) and skips visibly in
    /// every other lane (<see cref="TestGates.GgmlPinSkip"/>). Carries
    /// Requires=&lt;backend&gt;, e.g. Requires=GgmlCpu.
    /// </summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class GgmlFactAttribute : FactAttribute, ITraitAttribute
    {
        public string RequiresValue { get; }

        /// <summary>The GGML backend the test constructs.</summary>
        public BackendType GgmlBackend { get; }

        public GgmlFactAttribute(BackendType backend)
        {
            GgmlBackend = backend;
            RequiresValue = backend.ToString();
            Skip = TestGates.GgmlPinSkip(backend);
        }

        /// <summary>Devices the test spreads the model over (a tensor-parallel group or whole-layer stages); also skips
        /// unless the pinned backend addresses that many (<see cref="TestGates.GgmlDevicesSkip"/>).</summary>
        public int Devices
        {
            get => _devices;
            set { _devices = value; Skip ??= TestGates.GgmlDevicesSkip(GgmlBackend, value); }
        }
        private int _devices;

        /// <summary>The kernels on ggml_metal the test is about; also skips on a GPU that does not take them
        /// (<see cref="TestGates.MetalKernelsSkip"/>).</summary>
        public MetalKernels Kernels
        {
            get => _kernels;
            set { _kernels = value; Skip ??= TestGates.MetalKernelsSkip(GgmlBackend, value); }
        }
        private MetalKernels _kernels;
    }

    /// <summary>TensorSharp's own kernels on ggml_metal, by what a test needs of them (<see cref="GgmlFactAttribute.Kernels"/>).</summary>
    public enum MetalKernels
    {
        None, Steps, DeltaNets, DeltaNetBlocks, Attention, FullAttention, PromptAttention, PromptExperts,
    }

    /// <summary>[Theory] variant of <see cref="GgmlFactAttribute"/>. A skipped theory
    /// reports once, not per data row; keep managed rows (which never conflict) in a
    /// separate plain [Theory] so they run in every lane.</summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class GgmlTheoryAttribute : TheoryAttribute, ITraitAttribute
    {
        public string RequiresValue { get; }

        /// <summary>The GGML backend the test constructs.</summary>
        public BackendType GgmlBackend { get; }

        public GgmlTheoryAttribute(BackendType backend)
        {
            GgmlBackend = backend;
            RequiresValue = backend.ToString();
            Skip = TestGates.GgmlPinSkip(backend);
        }

        /// <summary>Devices the test spreads the model over (a tensor-parallel group); also skips
        /// unless the pinned backend addresses that many (<see cref="TestGates.GgmlDevicesSkip"/>).</summary>
        public int Devices
        {
            get => _devices;
            set { _devices = value; Skip ??= TestGates.GgmlDevicesSkip(GgmlBackend, value); }
        }
        private int _devices;

        /// <summary>The kernels on ggml_metal the test is about; also skips on a GPU that does not take them
        /// (<see cref="TestGates.MetalKernelsSkip"/>).</summary>
        public MetalKernels Kernels
        {
            get => _kernels;
            set { _kernels = value; Skip ??= TestGates.MetalKernelsSkip(GgmlBackend, value); }
        }
        private MetalKernels _kernels;
    }

    /// <summary>[Theory] of kernels that TensorSharp has for both ggml_metal and ggml_cuda: it runs where the process pins one of them, on Metal
    /// unless the GPU does not take <paramref name="metal"/>, and skips visibly in the other lanes.</summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class StepKernelsTheoryAttribute : TheoryAttribute, ITraitAttribute
    {
        public string RequiresValue => $"{BackendType.GgmlMetal},{BackendType.GgmlCuda}";

        public StepKernelsTheoryAttribute(MetalKernels metal)
            => Skip = TestGates.PinnedGgmlBackend == BackendType.GgmlCuda ? null
                : TestGates.GgmlPinSkip(BackendType.GgmlMetal)?.Replace("=metal", "=metal or cuda") ?? TestGates.MetalKernelsSkip(BackendType.GgmlMetal, metal);
    }

    /// <summary>
    /// [Fact] that runs an architecture on the pinned GGML backend (<c>TestGates.PinnedGgmlBackend</c>) without
    /// needing weights: it runs in every lane whose pinned backend the architecture's serving contract lists, and
    /// skips visibly in the others (<see cref="TestGates.PinnedGgmlServesSkip"/>), where the model refuses to load.
    /// </summary>
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class PinnedGgmlServesFactAttribute : FactAttribute
    {
        /// <param name="architecture">The architecture id (<c>ModelArchitectureDescriptor.Id</c>) the test runs.</param>
        public PinnedGgmlServesFactAttribute(string architecture) => Skip = TestGates.PinnedGgmlServesSkip(architecture);
    }

    /// <summary>
    /// [Fact] that needs real GGUF weights: skips visibly when the env var is
    /// unset or the weights are absent, and carries Requires=Models.
    /// </summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class ModelFactAttribute : FactAttribute, ITraitAttribute
    {
        public string RequiresValue => "Models";

        public ModelFactAttribute(string envVar, string ggufContains = null)
            => Skip = TestGates.ModelSkip(envVar, ggufContains);

        /// <summary>The GGML backend the test constructs; skips unless the process pins it (<see cref="TestGates.GgmlPinSkip"/>).</summary>
        public BackendType GgmlBackend
        {
            get => _ggmlBackend;
            set { _ggmlBackend = value; Skip ??= TestGates.GgmlPinSkip(value); }
        }
        private BackendType _ggmlBackend;
    }

    /// <summary>[Theory] variant of <see cref="ModelFactAttribute"/>.</summary>
    [TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
    [AttributeUsage(AttributeTargets.Method)]
    public sealed class ModelTheoryAttribute : TheoryAttribute, ITraitAttribute
    {
        public string RequiresValue => "Models";

        public ModelTheoryAttribute(string envVar, string ggufContains = null)
            => Skip = TestGates.ModelSkip(envVar, ggufContains);

        /// <summary>The GGML backend the test constructs; skips unless the process pins it (<see cref="TestGates.GgmlPinSkip"/>).</summary>
        public BackendType GgmlBackend
        {
            get => _ggmlBackend;
            set { _ggmlBackend = value; Skip ??= TestGates.GgmlPinSkip(value); }
        }
        private BackendType _ggmlBackend;
    }
}
