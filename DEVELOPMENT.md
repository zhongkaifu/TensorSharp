# Development
[English](DEVELOPMENT.md) | [中文](DEVELOPMENT_zh-cn.md)

> Part of the [TensorSharp](README.md) documentation: how to build TensorSharp, the repository layout, package boundaries, internal architecture, and the test harness.

## Prerequisites

### Install the .NET 11 SDK

Every TensorSharp project targets `net11.0`. To build from source, install the full **.NET 11 SDK**; a runtime-only installation is not sufficient. Installing the SDK also installs the .NET and ASP.NET Core runtimes needed by the CLI and server.

| Platform | Recommended installation |
|---|---|
| **Windows** | Open PowerShell and run `winget install Microsoft.DotNet.SDK.11`. Alternatively, choose the .NET 11 **SDK** installer for your architecture in Microsoft's [Windows installation guide](https://learn.microsoft.com/en-us/dotnet/core/install/windows). |
| **macOS** | Download and run the [.NET 11 SDK installer](https://dotnet.microsoft.com/en-us/download/dotnet/11.0). Choose **Arm64** for Apple silicon or **x64** for an Intel Mac; see Microsoft's [macOS installation guide](https://learn.microsoft.com/en-us/dotnet/core/install/macos). |
| **Linux** | Use Microsoft's [Linux installation guide](https://learn.microsoft.com/en-us/dotnet/core/install/linux) to select your distribution and release, configure its package source, and install the .NET 11 SDK package (commonly `dotnet-sdk-11.0`). Package feeds and supported architectures vary by distribution, so follow the linked distro-specific steps. |

After installation, open a new terminal and verify that the SDK selected by `global.json` is available:

```bash
dotnet --list-sdks
```

See Microsoft's [cross-platform .NET installation overview](https://learn.microsoft.com/en-us/dotnet/core/install/) for installer, package-manager, manual, and non-admin options.

### Other build prerequisites

- **`git` and network access:** the GGML native build clones upstream ggml into `ExternalProjects/ggml/` with `eng/fetch-ggml.sh` or `eng/fetch-ggml.ps1`, and every build takes ggml's **newest stable release** (the highest `vX.Y.Z` tag; v1.3.0, `1b7fc2e968acd728a254926a97e673ce375e0942`, when this was written): a `dotnet build` runs the fetch before its incremental check, so a new release rebuilds the native library. The fetch prints the release and its commit, CMake prints them when it configures (`TensorSharp: building against ggml 1.3.0 (v1.3.0, <commit>)`), and a model logs them when it loads (`Native: ggml 1.3.0 (v1.3.0, <commit>)`). A new upstream release can change a build's results; TensorSharp adapts its own code to it and never patches ggml. To reproduce a build, pin its ggml with `TENSORSHARP_GGML_GIT_REF` (a tag such as `v1.3.0`, a branch or a commit). For an offline rebuild of an existing upstream checkout, set `TENSORSHARP_GGML_NO_UPDATE=1`. The native build refuses a checkout older than ggml 1.3.0, the release its code is written for, and says how to fetch a newer one
- **macOS (Metal backend):** CMake 3.20+ and the Xcode command-line tools for building the native GGML library — it embeds its Metal kernels as source and compiles them at run time, so it needs no Metal compiler at build time. The MLX backend additionally builds `libmlxc` from `TensorSharp.Backends.MLX/Native/` via `bash TensorSharp.Backends.MLX/build-native-macos.sh`, and that build *does* compile Metal shaders, so it needs a **full Xcode plus the Metal toolchain** — the command-line tools alone are not enough. `eng/ensure-metal-toolchain.sh` provisions this automatically on first build; see [Build the native MLX library](#build-the-native-mlx-library-macos-only)
- **Windows (GGML CPU / CUDA backends):** CMake 3.20+ and Visual Studio 2022 or 2026 C++ build tools; for `ggml_cuda` or `cuda`, install an NVIDIA driver plus a CUDA 13 toolkit with cuBLAS. TensorSharp builds only with CUDA 13 (the releases use 13.4): it needs a Turing or newer GPU (compute capability 7.5+, the oldest target CUDA 13 compiles) and a CUDA 13 driver (R580 or newer), and the build stops with an error on a CUDA 12 `nvcc`. The pure-C# `cuda` backend's kernels are then compiled to PTX plus a fatbin of SASS for the detected GPU (`CudaFatbinArchitectures` lists more, e.g. `75,86,89,90,120`), so they also load on a driver older than the toolkit, which cannot JIT the toolkit's newer PTX. With several toolkits installed, `CUDACXX` (or `-DCMAKE_CUDA_COMPILER=`) selects which `nvcc` to build with (the `cuda` backend's PTX build follows `CUDACXX` too, unless `-p:CudaNvcc` pins one); `build-windows.ps1` honours it ahead of `PATH`/`CUDA_PATH`, prints the choice in the `Configuring ...` line, and discards a build tree that was configured against a different one (CMake caches the CUDA compiler on the first configure and otherwise ignores `CUDACXX` from then on). Note CMake reads `CUDACXX` only for non-Visual-Studio generators; under a `Visual Studio NN` generator use `-T cuda=<version-or-path>` instead. With Visual Studio 2026, whose MSVC 14.5x toolset is newer than current CUDA toolkits officially accept as a host compiler, the build passes `-allow-unsupported-compiler` to `nvcc` automatically; include the "C++ CMake tools for Windows" component so the build can use the Ninja generator (the Visual Studio generator additionally needs a CUDA toolkit that ships MSBuild integration for your VS version). **cuDNN is provisioned automatically** by `eng/fetch-cudnn.ps1` into `ExternalProjects/cudnn/` on the first CUDA build (~1.8 GB download, ~1.1 GB on disk; only `include/` and `bin/` are kept) so the Wan / Qwen-Image VAE convolutions can use it instead of ggml's im2col+GEMM lowering. An existing install (`TS_CUDNN_DIR`, `CUDNN_DIR`, `CUDA_PATH`) is used ahead of the download, `TENSORSHARP_CUDNN=OFF` skips it, and nothing is linked against it — the runtime resolves it with `LoadLibrary`, so the build and the resulting binaries work with or without it
- **Windows on Arm (ARM64):** the native library is built for the machine's own architecture, so on Windows on Arm it is an ARM64 `GgmlOps.dll` that the ARM64 .NET runtime loads. Add Visual Studio's "MSVC ARM64/ARM64EC build tools" component (`Microsoft.VisualStudio.Component.VC.Tools.ARM64`) to the prerequisites above; `build-windows.ps1` then imports `vcvarsarm64` instead of `vcvars64`. NVIDIA publishes the CUDA 13 toolkit for Windows on Arm only as redistributable archives, which `eng/install-cuda-redist.py` assembles into a toolkit root (`python eng/install-cuda-redist.py --version 13.4.3 --dest <dir>`, then point `CUDA_PATH` at `<dir>`); at run time TensorSharp finds `cublas64_13.dll` and the rest of the runtime in `<dir>\bin\arm64` through `CUDA_PATH` (or `CUDA_HOME`), the way it finds `bin\x64` on x64, or that folder can be put on `PATH`. `eng/fetch-cudnn.ps1` downloads the ARM64 cuDNN. An ARM64 library has to be built on an ARM64 machine (ggml probes the CPU at configure time); `TENSORSHARP_GGML_NATIVE_ARCH=x64` builds an x64 one there instead, with ggml's portable x86 kernels, for an x64 .NET running under emulation. Two things are missing on Windows on Arm: video input, because OpenCvSharp ships no ARM64 build of its native library (images are unaffected), and the TensorAgent desktop app, which is built for `win-x64` only. Generating video also needs FFmpeg on `PATH` or at `TS_FFMPEG`, an ARM64 build such as `winget install BtbN.FFmpeg.GPL.8.1 --architecture arm64`: MP4 export tries FFmpeg first and then OpenCvSharp, so without FFmpeg the CLI and the server refuse a video request before generating it (the CLI's `--output <name>.png` writes the frames as PNG files instead)
- **Linux (GGML CPU / CUDA backends):** CMake 3.20+; for `ggml_cuda` or `cuda`, install an NVIDIA driver plus a CUDA 13 toolkit with cuBLAS. TensorSharp builds only with CUDA 13 (the releases use 13.4): it needs a Turing or newer GPU (compute capability 7.5+, the oldest target CUDA 13 compiles) and a CUDA 13 driver (R580 or newer), and the build stops with an error on a CUDA 12 `nvcc`. The pure-C# `cuda` backend's kernels are then compiled to PTX plus a fatbin of SASS for the detected GPU (`CudaFatbinArchitectures` lists more, e.g. `75,86,89,90,120`), so they also load on a driver older than the toolkit, which cannot JIT the toolkit's newer PTX. **cuDNN is provisioned automatically**: `eng/fetch-cudnn.sh` downloads the pinned redistributable from NVIDIA's public redist channel into `ExternalProjects/cudnn/` on the first CUDA build (no account or licence click needed), and the Wan / Qwen-Image VAE then runs its convolutions through cuDNN instead of ggml's im2col+GEMM lowering. An already-installed cuDNN (`libcudnn9-dev-cuda-13`, `CUDA_HOME`, `TS_CUDNN_DIR`) is used ahead of the download; at run time a cuDNN built for another CUDA major (a `-cuda-12` package) is ignored with a warning. It is strictly optional: the fetch never fails the build, only the headers are needed to compile, and the library itself is resolved with `dlopen` at run time, so a binary built with cuDNN still runs on a machine without it. `TENSORSHARP_CUDNN=OFF` skips it entirely; the configure step prints which path applies
- **Windows (GGML Vulkan backend):** CMake 3.20+ and the Visual Studio 2022 or 2026 C++ build tools are required here too — the Vulkan toolchain is provisioned *and* the backend is compiled with CMake, so a machine without it fails early in `eng/fetch-vulkan-toolchain.ps1`. Visual Studio's "C++ CMake tools for Windows" component ships both `cmake.exe` and `ninja.exe`, and `build-windows.ps1` falls back to that copy when neither is on `PATH`; otherwise install CMake from [cmake.org/download](https://cmake.org/download/). The native build is **64-bit only** (x64, or ARM64 on Windows on Arm) — `build-windows.ps1` imports the `vcvars64` (or `vcvarsarm64`) environment itself, including over an already-active *x86* one (a plain "Developer PowerShell for VS" defaults to x86, and ggml's Vulkan backend does not compile 32-bit). The backend is enabled automatically when the machine has a Vulkan runtime (`System32\vulkan-1.dll`, shipped by every recent GPU driver). With a [LunarG Vulkan SDK](https://vulkan.lunarg.com/) installed it is used directly; without one the build auto-provisions a portable toolchain (Vulkan-Headers, a vulkan-1 import library generated from the system loader, glslc, SPIRV-Headers) into `ExternalProjects/vulkan-toolchain/` via `eng/fetch-vulkan-toolchain.ps1`. Opt out with `build-windows.ps1 --no-vulkan` or `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=OFF`. A GPU driver with Vulkan 1.3 support is required at runtime
- **Linux (GGML Vulkan backend):** enabled automatically when a Vulkan loader (`libvulkan.so.1`) is installed. Distro dev packages are used when present (`apt install libvulkan-dev glslc spirv-headers`); otherwise the build auto-provisions the missing pieces (Vulkan-Headers, glslc from the shaderc CI prebuilts, SPIRV-Headers) into `ExternalProjects/vulkan-toolchain/` via `eng/fetch-vulkan-toolchain.sh`. Opt out with `build-linux.sh --no-vulkan` or `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=OFF`
- GGUF model files (e.g., from [Hugging Face](https://huggingface.co))

## Building

Install the .NET 11 SDK selected by [global.json](global.json) (11.0.101 or a later patch in its feature band). Source projects and NuGet packages now target `net11.0`. Framework-dependent apps require .NET 11; self-contained release archives carry the runtime.

### Build the entire solution

```bash
dotnet build TensorSharp.slnx
```

The solution build defaults to the `Any CPU` platform (`Directory.Solution.props`), so it also works from Visual Studio developer prompts, which export `Platform=x64` into the environment and would otherwise steer the build to a nonexistent `Release|x64` solution configuration. An explicit `-p:Platform=...` still takes precedence.

The solution also builds TensorAgent. Its platform-neutral projects (`TensorAgent.Core`, `TensorAgent.Sharing` and `TensorAgent.Tests`) are listed in it and build on every OS. The app itself, `TensorAgent/src/TensorAgent.Maui`, needs the .NET MAUI workloads, so it is not listed: after the rest of the solution has built, `Directory.Solution.targets` builds it in a separate `dotnet build`, the way `TensorAgent/scripts/build-mac.sh`, `build-sim.sh` and `build-windows.ps1` do (`-p:TensorSharpAppleTargets=true` and `-m:1`; `win-x64` on Windows), with the solution build's configuration and a separately selected app SDK:

| Host | App heads built | Needs |
| --- | --- | --- |
| macOS | the Mac app (`net11.0-maccatalyst`) and, on Apple silicon, the iOS simulator app (`net11.0-ios`) | `maui-maccatalyst` and `maui-ios` in the selected app SDK (the head restores both); for the simulator app also `GgmlOps.xcframework` and the staged CPython ([TensorAgent/README.md](TensorAgent/README.md#build-and-run)) |
| Windows | the Windows app (`net11.0-windows10.0.19041.0`, `win-x64`); none on Windows on Arm, whose engine library is ARM64 | `maui-windows` |
| Linux | none | |

On macOS, the app workload check and build try `DOTNET_ROOT/dotnet`, `~/.dotnet/tensoragent/dotnet`, then `~/.dotnet/dotnet` if the installation has the solution SDK version, and otherwise use the solution SDK. Run `bash TensorAgent/scripts/setup-macos-sdk.sh` to install a user-owned copy with both Apple MAUI workloads. `-p:TensorAgentDotnet=/path/to/dotnet` overrides that choice; its architecture must match the solution SDK and its Apple workloads must support the installed Xcode.

A missing workload skips the app, and a missing simulator prerequisite skips that head, each with a warning that names it; with `-p:TensorSharpSkipGgmlNative=true`, a desktop head whose engine library was never built is skipped the same way. Anything else that stops a head (no Xcode, an Xcode the installed workload does not accept, a compile or link error) fails the solution build and names the script that builds that head on its own. `-p:TensorSharpSkipTensorAgentApp=true`, or `TensorSharpSkipTensorAgentApp=true` in the environment, leaves the app out. A rebuild (`--no-incremental`) and `dotnet clean` of the solution include the app, which lands under `TensorAgent/src/TensorAgent.Maui/bin/<Configuration>/`.

The app's build takes only the configuration and `-p:TensorSharpSkipGgmlNative` from the solution build's command line, and it rebuilds the engine projects it references wherever its own properties differ, so a switch that changes how those compile (for example `-p:Version=...`) is undone in their outputs; leave the app out of such builds. Only the command-line solution build builds the app: a `-graph` build and Visual Studio's own solution build do not. Device builds, which need signing, stay with `build-device.sh` and `deploy-device.sh`.

To check compiler and analyzer warnings in the platform-neutral solution and build the native backends available on this host, run:

```bash
dotnet build TensorSharp.slnx -c Release --no-incremental -warnaserror -p:TensorSharpSkipTensorAgentApp=true
```

This command does not validate the separate MAUI app build. Keep its workload, simulator prerequisites, and Apple SDK diagnostics visible when building that app.

### Build individual applications

```bash
# Console application
dotnet build TensorSharp.Cli/TensorSharp.Cli.csproj

# Web application
dotnet build TensorSharp.Server.Host/TensorSharp.Server.Host.csproj
```

### Build the native GGML library

The native library is built automatically during the first `dotnet build` if it doesn't exist. To build it manually:

```bash
cd TensorSharp.GGML.Native
```

macOS:

```bash
bash build-macos.sh
```

Linux (CPU-only):

```bash
bash build-linux.sh
```

Linux (GGML_CUDA enabled):

```bash
bash build-linux.sh --cuda
```

Windows (CPU-only):

```powershell
.\build-windows.ps1 --no-cuda
```

Windows (GGML_CUDA enabled):

```powershell
.\build-windows.ps1 --cuda
```

On Windows and Linux, the native build script auto-detects the visible NVIDIA GPU compute capability and passes a narrow `CMAKE_CUDA_ARCHITECTURES` value to ggml-cuda (for example `86-real` on an RTX 3080), which cuts CUDA build time substantially. The native build also runs in parallel by default, with the job count bounded by RAM (`nvcc` peaks around 3 GB per translation unit) so it does not overwhelm typical developer machines.

On Windows, `build-windows.ps1` prefers the **Ninja** generator, falling back to the `Visual Studio NN` generator and finally to whatever CMake picks. This matters for build time: Ninja parallelises across every translation unit at once, while the Visual Studio generator only parallelises across CMake projects, so ggml-cuda's ~190 `nvcc` compilations run one at a time. The script finds `ninja.exe` on `PATH` or in the Visual Studio installation (the "C++ CMake tools for Windows" component ships one) and imports the MSVC `vcvars64` environment itself (`vcvarsarm64` on Windows on Arm), so no "x64 Native Tools" prompt is needed. It also imports it **over an already-active x86 environment**: the plain "Developer PowerShell for VS" and "Developer Command Prompt" shortcuts default to the x86 toolset, and a 32-bit build fails deep inside ggml's Vulkan backend with errors that never mention 32-bit. An already-active environment for the build's own architecture is left alone, so a pinned toolset (`vcvarsall.bat x64 -vcvars_ver=...`) survives. `cmake.exe` is resolved the same way as `ninja.exe` — `PATH` first, then the VS "C++ CMake tools for Windows" copy — and a missing CMake is reported up front rather than as "the term 'cmake' is not recognized". The generator and the effective job count are printed in the `Configuring TensorSharp.GGML.Native (...)` line; if the script warns that it may fall back to the serial `NMake Makefiles` generator, install that VS component or put `ninja.exe` on `PATH`.

Visual Studio is located with `eng/vs-locate.ps1`, which tolerates an installation the VS installer has flagged incomplete (`vswhere -latest` silently reports *no* installation for those, which is what made CMake fall back to the serial generator). Set `TENSORSHARP_VS_INSTALL_DIR` to override the detected installation directory. To force a generator explicitly, set `CMAKE_GENERATOR` or pass `-G` through to the script.

If you want to override the auto-detected architecture list or the default build parallelism, use either environment variables or explicit build flags:

```bash
TENSORSHARP_GGML_NATIVE_CUDA_ARCHITECTURES='86-real;89-real' bash build-linux.sh --cuda
bash build-linux.sh --cuda --cuda-arch='86-real;89-real'
TENSORSHARP_GGML_NATIVE_BUILD_PARALLEL_LEVEL=2 bash build-linux.sh --cuda
```

```powershell
$env:TENSORSHARP_GGML_NATIVE_CUDA_ARCHITECTURES='86-real;89-real'; .\build-windows.ps1 --cuda
.\build-windows.ps1 --cuda --cuda-arch='86-real;89-real'
$env:TENSORSHARP_GGML_NATIVE_BUILD_PARALLEL_LEVEL=2; .\build-windows.ps1 --cuda
```

You can also request a CUDA-enabled native build from `dotnet build`:

```bash
TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON dotnet build TensorSharp.Cli/TensorSharp.Cli.csproj -c Release
```

```powershell
$env:TENSORSHARP_GGML_NATIVE_ENABLE_CUDA='ON'; dotnet build TensorSharp.Cli/TensorSharp.Cli.csproj -c Release
```

On macOS this compiles `libGgmlOps.dylib` with Metal GPU support. On Windows and Linux, the native scripts preserve an existing CUDA-enabled build and auto-enable GGML_CUDA when a CUDA toolchain is detected; `build-windows.ps1 --cuda`, `build-linux.sh --cuda`, and `TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON` force CUDA explicitly. The GGML Vulkan backend is auto-enabled the same way when the machine has a Vulkan runtime, downloading its build toolchain on first use; `--vulkan` / `--no-vulkan` or `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=ON/OFF` force the choice explicitly, and an explicit choice sticks across rebuilds (see [Prerequisites](#prerequisites) for the Vulkan toolchain the build auto-provisions). The build output is automatically copied to the application's output directory.

By default ggml's CPU backend is compiled for the instruction set of the machine that builds it, so the library may not run on another computer: one built on an AVX-512 host dies with an illegal instruction (`0xc000001d` on Windows, `SIGILL` on Linux) on a CPU without AVX-512. **For a build you give to others**, set `TENSORSHARP_GGML_NATIVE_PORTABLE_CPU=ON` for `dotnet build` / `dotnet publish`, or pass `--portable-cpu` to `build-windows.ps1` / `build-linux.sh`. It selects AVX2, FMA, F16C and BMI2 on x64 and the Apple M1 on macOS, works in an existing build tree, and stops the configure if the baseline did not take effect; the next build without it returns to the local CPU. Prefer it to `-DGGML_NATIVE=OFF`: in a tree already configured for the local CPU, that alone leaves AVX2 off as well. Windows on Arm has no portable build, because ggml requires `GGML_NATIVE` with MSVC there. The baseline covers ggml's own CPU kernels; the managed `cpu` backend still picks AVX-512 or AVX2 at run time.

The direct `cuda` backend is built as managed C# plus PTX kernels. During `dotnet build`, `TensorSharp.Backends.Cuda` compiles `native/kernels/*.cu` to PTX in its intermediate directory (`obj/cuda_ptx/ptx/`) when `nvcc` is available, and that locally compiled PTX is what lands in every output's `cuda_kernels/` folder — building never modifies the git-tracked files under `native/ptx/`. Next to each `.ptx` the build also writes a `.fatbin` with SASS for the resolved GPU architecture (or for every entry of `CudaFatbinArchitectures`, e.g. `75,86,89,90,120`, each at or above the PTX target) and a `.fatbin.sha256` naming the PTX it was built from. The loader prefers the fatbin only beside that PTX: SASS from a CUDA 13.x toolkit loads on any CUDA 13 driver, while the driver can JIT-compile PTX only from a toolkit no newer than itself (13.4 PTX fails on a 13.2 driver with `CUDA error 222`). `CudaEmitFatbin=false` builds PTX only. If `nvcc` is missing, the committed PTX baseline in `native/ptx/` is used instead; if that also fails to load, PTX-backed ops use CPU fallbacks. cuBLAS-backed GEMM still requires the CUDA runtime libraries to be discoverable at run time.

After editing a `.cu` kernel, refresh the committed PTX baseline explicitly and commit the diff — machines without `nvcc` run the committed PTX, so an unrefreshed kernel change ships silently-stale kernels to them:

```bash
python3 eng/install-cuda-redist.py --version 13.0.3 --dest /opt/cuda-13.0.3   # once, side by side
dotnet build TensorSharp.Backends.Cuda/TensorSharp.Backends.Cuda.csproj -c Release \
  -p:TensorSharpUpdateCommittedPtx=true -p:CudaNvcc=/opt/cuda-13.0.3/bin/nvcc
```

The committed baseline targets `compute_75`, the oldest architecture CUDA 13 compiles,
and is built by `nvcc` 13.0 on Linux, whose PTX (ISA 9.0) every CUDA 13 driver (R580 or
newer) can JIT; a driver rejects PTX newer than itself. The refresh resolves
`CudaArch=auto` and `native` to that target and rejects any other explicit
target; it fails before compiling unless the `nvcc` it runs (`-p:CudaNvcc`,
else `CUDACXX`, else the one on `PATH`) reports release 13.0, and before copying unless every
produced PTX reads `release 13.0`, `.version 9.0` and `.target sm_75`. The FP4
tensor-core kernels (`tensorsharp_fp4_kernels.cu`, sm_120a / sm_121a only) are never copied. Refresh on
Linux: Windows `nvcc` makes `long` 32-bit. Ordinary builds keep automatic GPU
detection (with no GPU detected they fall back to `compute_75`) and stop with an
error on a CUDA 12 `nvcc`; GPU-specific local builds should omit
`TensorSharpUpdateCommittedPtx`.

#### Metal 4 tensor API on Apple silicon

On M5 and newer GPUs ggml can route matmuls through the Metal 4 tensor API, which measured **2.6× prefill throughput** on an M5 Pro (807 → 2107 tok/s, Gemma 4 E4B Q8_0, 2048-token prefill). Decode is unchanged, as expected — single-sequence decode is memory-bandwidth bound.

ggml enables it only if a probe kernel including `<metal_tensor>` compiles at run time, and it compiles that probe at the *default* Metal Shading Language version. Metal derives that default from the SDK recorded in the **main executable**, not from `libGgmlOps.dylib`. Microsoft ships the .NET apphost — and the `dotnet` muxer — prebuilt against the macOS 15.5 SDK, so a .NET process defaults to MSL 3.2 where `<metal_tensor>` declares nothing, and ggml disables the tensor API on perfectly capable hardware:

```
ggml_metal_device_init: - the tensor API is not supported in this environment - disabling
ggml_metal_device_init: has tensor            = false
```

`tsg_metal_msl_default.m` corrects the default from inside our own library, which is where the fix has to live: `ExternalProjects/ggml` is git-ignored and `eng/fetch-ggml.sh` hard-resets it to upstream on every build, so an edit there would be erased by the next build. It raises the process-wide default to MSL 4.0 — the value a natively linked host already gets — only when the GPU advertises the Metal 4 family and only when the inherited default is older. Code that sets `languageVersion` itself keeps its own choice, so the MLX backend is unaffected (MLX always sets it explicitly). When it acts it logs one line, and `has tensor` becomes `true`.

| Environment variable | Effect |
|---|---|
| `TENSORSHARP_METAL_MSL_DEFAULT=off` | Leave the host's stale default in place (restores `has tensor = false`) |
| `TENSORSHARP_METAL_MSL_DEFAULT=<major>.<minor>` | Force a specific default MSL version, for example `4.0` |

ggml's own switches still apply on top: `GGML_METAL_TENSOR_DISABLE=1` turns the tensor API off, and `GGML_METAL_TENSOR_ENABLE=1` bypasses ggml's allowlist that restricts it to M5/M6/A19/A20 devices.

##### Wan video and the tensor API

ggml's tensor-API `mul_mm` intermittently misreads operand columns inside the Wan VAE's conv GEMMs on M5 — first pass over a graph only, buffer-layout dependent (historically the "32×32 latent decodes to a black frame while 33×33 works" bug), immune to every runtime kill switch, while the same GEMMs are bit-correct in isolation and LLM/DiT-style graphs never corrupt. It is an upstream ggml-metal/driver defect, and `has_tensor` is fixed at device init, so the kernel choice cannot be scoped per op.

When the tensor API is on, the VAE stays **correct** by routing its convolutions through `ggml_conv_2d_direct` instead of im2col+`mul_mat` on tensor-API devices (`wan_vae_gemm_budget` in `ggml_ops_wan.cpp`), which decodes within F16 rounding of the CPU backend but slower — a **fixed** per-video cost, while the tensor API's DiT speedup **scales** with step count and model size. Measured at 480×480×9f / 6 steps on an M5 Pro:

| | DiT step (tensor on / off) | VAE enc+dec (direct / GEMM) | break-even |
|---|---|---|---|
| A14B I2V Q4_K_M | **17.1s** / 30.2s (1.77×) | 135s / 19s | ~9 steps → the 40-step recipe is **~33% faster** with the tensor API (~13.7 vs ~20.5 min) |
| TI2V-5B Q8_0 | **1.6s** / 2.9s (1.8×) | 179s / 13s | ~128 steps → never wins |

The default therefore follows the DiT class (`WanVideoArchitecture.ApplyNativeTunables`): tensor API **enabled** for A14B/14B-class models (`patch_embedding` output dim ≥ 5120), **disabled** for smaller ones. When upstream fixes the tensor-API `mul_mm`, enable it everywhere and drop the direct-conv carve-out.

| Environment variable | Effect |
|---|---|
| `TS_WAN_METAL_TENSOR_API=1` / `=0` | Force the tensor API on/off for the Wan process, overriding the model-class default |
| `TS_WAN_VAE_GEMM_MAX_MB=<n>` | Force the im2col+GEMM VAE path with an `n` MB im2col budget (0 forces direct conv) — overrides the automatic choice in both directions |

#### MiniMax-H3 and the FP16 flash-attention numerator

Unlike the note above, this one is not Apple-specific: it applies to every backend whose flash-attention kernel keeps the softmax numerator in FP16, which includes CUDA (ggml-metal's F16/F32 kernels accumulate the output in F32).

MiniMax-H3 attends bidirectionally over **one** packed sequence with no mask — text, conditioning frames, target audio and target video are all in it — so the key count *is* the clip: 2364 packed tokens at 22 frames, 8646 at 107. The CUDA flash-attention kernels in the vendored ggml accumulate `sum_j exp(s_j - max) * V_j` in FP16 registers on GPUs with fast FP16 (`T_C_VKQ = tile<…, half2>` in `ggml-cuda/fattn-mma-f16.cuh`). Requesting an F32 accumulator with `ggml_prec_set_acc(out, GGML_PREC_F32)` (the replacement for the deprecated `ggml_flash_attn_ext_set_prec`) has no effect there, because nothing under `ggml-cuda/` reads that precision request for `GGML_OP_FLASH_ATTN_EXT`. ggml-metal does not read it either, but its F16/F32 kernels already accumulate the output in F32 (`o_t = float` in `ggml-metal/kernels/fa.metal`); ggml-vulkan reads it and selects an F32 accumulator (all three checked against the vendored ggml at `353b63b`). What the CUDA kernels do grant the accumulator is three bits of headroom (`FATTN_KQ_MAX_OFFSET` inflates the running maximum by log(8), capping every softmax weight at 1/8), so a row of N keys reaches N/8 × |V| and overflows to Inf once N × |V| > 8 × 65504. H3 walks into that ceiling and no other model here does, because `q_norm` and `k_norm` exist in the checkpoint and `v_norm` does not — the value stream is the one carrying unbounded magnitudes. Measured at 640×384: 73 frames rendered correctly, 107 frames came back with every pixel black and every audio sample clamped, from a single Inf on the **first** denoise step. Video and audio share one trunk, so the overflow takes the soundtrack down with the picture.

`h3_attend` (`ggml_h3_attention.h`) keeps the accumulator in range by pre-scaling V by the smallest power of two that brings the key count down to `kH3FlashKeyBudget`, and undoing that scale on the output. Attention is linear in V, so the correction is **exact** — and a power of two is exact through the F16 cast as well, being nothing but an exponent shift, which is why short sequences (every oracle fixture in the test suite among them) stay bit-identical. `h3_mm` does the same for the two quantized matmuls whose activations are unbounded (the attention output feeding `o_proj`, the SwiGLU hidden state feeding `down_proj`), where the ceiling is q8_1's per-block FP16 sum instead.

| Environment variable | Effect |
|---|---|
| `TS_H3_NO_FLASH=1` | Force the explicit softmax path, to separate a flash-attention kernel problem from a modelling one |

The sampler no longer trusts the result either. A non-finite velocity fails the request naming the step it appeared at (`RequireFinite` in `MiniMaxH3Requests.cs`) rather than writing out a file of the right length, frame rate and soundtrack duration that is uniformly black — the failure mode is silent by construction, because the RGB clamp pins a NaN pixel at 0 and the WAV writer clamps a NaN sample to -1.

#### Flash attention on shapes a backend has no kernel for

`ggml_backend_graph_compute` never asks `ggml_backend_supports_op`. A `GGML_OP_FLASH_ATTN_EXT` node that ggml-cuda has no kernel for therefore reaches `ggml_cuda_flash_attn_ext`, which ends the process with `ggml-cuda/fattn.cu:730: fatal error` (`BEST_FATTN_KERNEL_NONE`). At ggml 456172ec, `ggml_cuda_get_best_fattn_kernel` returns none when:

- the K head size is not 40, 64, 72, 80, 96, 112, 128 or 256 (with an equal V head size), nor 192 (V 128), 320 (V 256), 512 or 576 (V 512);
- the head size is 192, 320, 512 or 576 and the grouped-query path does not apply: that needs a query/KV head ratio of at least 2 (a multiple of 8 for 192, of 32 for 320), a mask, no ALiBi, a KV length that is a multiple of 256 (`FATTN_KQ_STRIDE`) and every `nb[1..3]` of the unquantized Q/K/V/mask divisible by 16;
- K or V is not F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1 or Q8_0, or the mask has `ne[2] != 1`.

`ggml_backend_supports_op` answers exactly that predicate (it calls the same function), and Metal and Vulkan report their own limits the same way. Two things reached it in practice: the synthetic `mistral3` model of `HunyuanDenseServingTests` has a head size of 16, and its batched prefill chunk went through `TSGgml_PagedAttentionForward`; and a Gemma 4 global cache started from `TS_KV_INITIAL_TOKENS=8` grew to 16 rows, so the 512-dim global layers read a 16-row window (`flash_attn_kv_length` pads to 256 but never past the cache). The same clamp applies to any 512/576-dim cache whose length is not a multiple of 256, for example a `MAX_CONTEXT` like 4000 once the context passes 3840 tokens.

Graphs that `TensorSharp.GGML.Native` computes directly on a backend build flash attention through `tsg_flash_attn_ext_guarded` (`ggml_ops_flash_attn_guard.h`, `tsg::flash_attn_ext_guarded` for the active backend). It builds the flash node and returns it whenever the backend has a kernel for it, so a supported shape produces the same graph as before. Otherwise it returns the same attention as explicit ops - F32 `mul_mat`, `soft_max_ext` with the mask, ALiBi, sinks and logit softcap, `mul_mat` - with the flash node's output layout, processing query rows in chunks that keep the score matrix under 256 MiB, and prints one warning per call site:

```
[TensorSharp] warning: CUDA0 has no flash-attention kernel for paged attention (K head 16, V head 16, KV rows 64, query rows 8, heads 4/2, K/V f32/f32, mask yes); running this attention as explicit F32 mul_mat + soft_max instead (same math, slower, more memory). Reported once per call site.
```

`TSGgml_FlashAttnFallbackCount` (`GgmlBasicOps.FlashAttnFallbackCount()`) counts the graph builds that took the explicit path. Covered call sites: paged attention (both variants) and the paged KV pool; the shared decoder runtime's GGML graphs (`ggml_ops_graph_builder.cpp`: the Qwen 3.5 / 3.6 / 3.8 family, Qwen 3.8 Flash Next and the other families on the runtime); Gemma 4 dense and MoE decode and batched decode; the DFlash drafter; GLM 5.x decode and forward (asked of the layer's own device); and the CPU/Metal vision attention. The call sites that already asked the backend keep their own handling: Gemma 4 verify returns an error to the managed caller (now checked for every tile and every layer, not only the first), and the vision, diffusion, Wan, Qwen-Image, MiniMax-H3 and embedding graphs fall back as they did. DeepSeek V4.1 attention is unchanged: its sliding-window ring and compressed-row caches are padded to 256 rows by construction, and it runs TensorSharp's own F32 attention.

`GgmlOpsFlashAttnGuardTest` (ctest `flash-attn-unsupported-shape-fallback`) checks the explicit path against a double-precision reference on the CPU backend (masks, GQA, strided F16 windows, sinks, softcap, ALiBi, query chunking) and, on the first GPU device, that head-16 and short or unaligned 512-dim windows fall back with the same result while supported shapes stay on the kernel. On CUDA it also fails if ggml-cuda's kernel availability for those shapes changes after a ggml bump. `GgmlOpsFlashAttnGuardTest --unguarded` computes the bare head-16 node on the GPU and reproduces the abort. `FlashAttnUnsupportedShapeTests` (`Requires=Cuda`) drives `TSGgml_PagedAttentionForward` with head size 16 against a managed reference.

### Build the native MLX library (macOS only)

The MLX backend depends on `libmlxc` (the C bindings for [MLX](https://github.com/ml-explore/mlx)). The repository pins a known-good tag of `mlx-c` in `TensorSharp.Backends.MLX/Native/MLX_C_VERSION` and a helper script fetches and builds it:

```bash
bash TensorSharp.Backends.MLX/build-native-macos.sh
```

The script writes the resulting libraries (`libmlxc.dylib`, `libmlx.dylib`, and any backend deps) into `TensorSharp.Backends.MLX/Native/dist/`, and the build copies them to the output directory alongside `mlx.metallib`. That metallib holds MLX's precompiled Metal kernels and is large (~150 MB) but not optional: MLX locates it by `dladdr` on its own code, so it must sit **in the same directory as `libmlx.dylib`**. Its only fallback is a path baked in at compile time that points into the build tree, so a deployment that omits it loads fine and then throws `Failed to load the default metallib` on the first GPU operation. Keep it next to the dylibs in any hand-rolled packaging. At run time the backend probes the application directory first; you can also point it to a custom install with `TENSORSHARP_MLX_LIBRARY=<path-to-libmlxc.dylib>` or `TENSORSHARP_MLX_LIBRARY_DIR=<dir-with-libmlxc>`. If the library cannot be located the backend reports unavailable and `--backend mlx` is rejected at startup.

#### Metal toolchain (provisioned automatically)

MLX compiles Metal shaders during the build, so `xcrun metal` has to work. Two things commonly stop that, and `build-native-macos.sh` repairs both by calling `eng/ensure-metal-toolchain.sh` before configuring:

1. **The active developer directory is the command-line tools.** `/Library/Developer/CommandLineTools` ships no Metal compiler at all, so `xcode-select -p` pointing there gives `xcrun: error: unable to find utility "metal", not a developer tool or in PATH`. The script locates an installed `Xcode.app` and builds with `DEVELOPER_DIR` set to it. It does **not** run `sudo xcode-select -s` — the override applies to the build only. Run that command yourself if you want it machine-wide.
2. **Xcode 16 and later do not bundle the Metal compiler.** It is a separately downloadable ~700 MB component; without it `metal` exists but refuses to run (`cannot execute tool 'metal' due to missing Metal Toolchain`). The script downloads it with `xcodebuild -downloadComponent MetalToolchain`, which needs no `sudo` and installs into the system asset store, so it is shared with every other project and survives Xcode updates.

Either problem surfaces from MLX as the much less obvious `error Metal compiler header resolution failed for .../reduce_utils.h`.

Xcode itself cannot be fetched unattended (the App Store and developer.apple.com both require a signed-in Apple ID), so if no `Xcode.app` is present the script stops with install instructions. Relevant knobs:

| Variable | Effect |
| --- | --- |
| `TENSORSHARP_XCODE_DEVELOPER_DIR` | Use this `<Xcode.app>/Contents/Developer` instead of autodetecting (useful for side-by-side or beta Xcode installs) |
| `TENSORSHARP_MLX_SKIP_METAL_SETUP` | `1`/`true` — skip the toolchain check entirely, for machines provisioned out of band |
| `TENSORSHARP_MLX_NATIVE_SKIP` | `true` — skip the MLX native build altogether, to build the rest of TensorSharp without a Metal toolchain |

Switching developer directories invalidates the CMake cache (the previous SDK is frozen into `CMakeCache.txt`), so the script discards the stale build tree and reconfigures. The fetched `_deps/*-src` checkouts are preserved, so this costs a reconfigure rather than a re-clone of MLX.

#### macOS SDK 27

The macOS 27 SDK compiles Metal shaders as Metal 4.1 by default, and its address-space rules reject the pinned MLX kernels. When the SDK reported by `xcrun --sdk macosx --show-sdk-version` is 27.0 or newer, `TensorSharp.Backends.MLX/Native/CMakeLists.txt` therefore sets `CMAKE_OSX_DEPLOYMENT_TARGET=26.2`, which selects Metal 4.0 and keeps MLX's NAX kernels. An explicit `CMAKE_OSX_DEPLOYMENT_TARGET` or `MACOSX_DEPLOYMENT_TARGET` takes precedence, and older SDKs keep their defaults.

### GB10 / DGX Spark build container (experimental)

`eng/Dockerfile.gb10` builds this checkout's main solution and native GGML/CUDA
code on a **native Linux ARM64 Docker builder**. It pins CUDA 13.4.3 components and .NET SDK
11.0.101, and builds unmodified upstream ggml at its newest release like every other build:
the `GGML_REF` build argument defaults to `latest-release`, and the release workflow resolves
the release on the runner and passes its commit, so a new release also invalidates the
cached native layer (pass `--build-arg GGML_REF=<tag or commit>` to pin one). The build
checks that the fetched ggml working tree is unchanged and records its commit in the
image's build log. Precision kernels remain in TensorSharp-owned code.
The SDK and clean Ubuntu images are pinned by digest; NVIDIA's signed repository
supplies explicitly versioned compiler, runtime and cuBLAS packages. This avoids
pulling a full CUDA devel image's profilers and unused math libraries onto small
hosted runners. Unused cuBLAS static archives are removed in the installation
layer; dynamically linked CUDA libraries and their notices remain intact.
Ubuntu build prerequisites are installed from the Ubuntu repositories.
This is a build/development image, not the deployment image; the `runtime` and
`artifacts` targets below produce and validate the deployment layout.

Run from the repository root on an available ARM64 builder:

```bash
docker build --platform linux/arm64 -f eng/Dockerfile.gb10 \
  --build-arg SOURCE_REVISION="$(git describe --always --dirty)" \
  --build-arg GGML_BUILD_JOBS=2 \
  -t tensorsharp-gb10-build .
```

The image includes local source edits, not a fresh clone of upstream TensorSharp.
Its Dockerfile-specific ignore file excludes Git metadata, common local
credentials, model downloads and generated outputs without changing other
Docker builds. Review the context before using a remote builder; the ignore file
is not a secret scanner. `SOURCE_REVISION` is caller-supplied provenance, and
`git describe --dirty` does not detect untracked files.

For a remote build, the `source` target exports the same filtered checkout
without compiling anything or requiring ARM64. Transfer this archive rather
than an unfiltered working directory, and retain the original checkout's
`SOURCE_REVISION` when building the extracted sources:

```bash
docker build -f eng/Dockerfile.gb10 --target source \
  --output type=tar,dest=../tensorsharp-gb10-source.tar .
```

GB10 reports compute capability 12.1: GGML targets `121a-real`, and the direct
CUDA backend compiles `compute_121` PTX. The build rejects CUDA versions outside
13.x and rejects x64/QEMU builders. GPU discovery and GPU access are unnecessary
for compilation. `GGML_NATIVE=OFF` prevents build-host CPU instructions leaking
into the output; NCCL, Vulkan and optional cuDNN acceleration are disabled. Native
compilation defaults to two jobs, configurable with `GGML_BUILD_JOBS`.

The resulting development image contains the checkout and build outputs under
`/src`; its default command is Bash. It does not download models, run inference,
publish release archives, or install/change the host NVIDIA driver. Before
building or testing on a shared Spark, arrange downtime for competing workloads
such as vLLM; even a GPU-free build consumes CPU and shared memory.

The focused container-contract check runs on any development host with Python,
Bash and a local Docker daemon, without CUDA, model downloads or GPU access:

```bash
python eng/tests/gb10-container.py
```

#### GB10 archives and clean runtime

The `artifacts` target publishes self-contained CLI and Server.Host applications
for `linux-arm64`, bundles the CUDA 13 runtime/cuBLAS libraries and ARM64 native
media libraries, and verifies the extracted archives in plain Ubuntu 24.04.
No SDK, CUDA toolkit, source checkout, build cache or `LD_LIBRARY_PATH` is used
by that verification. GGML uses `$ORIGIN` to locate its companion libraries.
Missing required assets fail the build; the NVIDIA driver is never bundled.
The release path skips the full development/test solution build and processes
the two app bundles sequentially, including clean-runtime verification. It does
not retain duplicate unpacked apps in the release build cache; the optional
`runtime` target still keeps both apps for interactive use.

```bash
docker build --platform linux/arm64 -f eng/Dockerfile.gb10 \
  --build-arg SOURCE_REVISION="$(git describe --always --dirty)" \
  --target artifacts --output type=local,dest=artifacts/gb10 .
```

The version defaults to `Directory.Build.props`; use
`--build-arg RELEASE_VERSION=2.8.6-gb10.1` for a candidate version. The output is
`tensorsharp-cli-<version>-linux-arm64-cuda13-GB10.tar.gz`,
`tensorsharp-server-<version>-linux-arm64-cuda13-GB10.tar.gz`, `SHA256SUMS`, and a
headless-validation record. Archive startup loads the real packaged cuBLAS and
OpenCV bindings and encodes one pixel through ImageMagick before invoking each
application's `--help`. This checks dependency loading, not model inference.

Extract either archive and run `./TensorSharp.Cli` or
`./TensorSharp.Server.Host`; no .NET install or CUDA toolkit is needed. On
Ubuntu 24.04, install `ca-certificates libgomp1 libgssapi-krb5-2 libicu74
libssl3t64 libstdc++6 zlib1g`. GPU execution additionally requires a compatible
NVIDIA driver of the CUDA 13 family (R580 or newer; the builder uses CUDA 13.4.3,
and the `cuda_kernels` fatbins carry sm_121 SASS, which DGX OS's CUDA 13.0 driver
loads without JIT-compiling the 13.4 PTX). Preserve the bundled license
notices and the media dependencies' redistribution/source obligations.

To keep the clean environment as an image, replace the export arguments with
`--target runtime -t tensorsharp-gb10-runtime`. It contains the extracted apps
under `/opt/tensorsharp/cli` and `/opt/tensorsharp/server`. The image's default
command is Bash. For subsequent GPU checks, provide `--gpus all`; building the
image itself never needs GPU access. The headless build permits the host's
`libcuda.so.1` to be missing. It also reports, without failing, an unavailable
`liblttng-ust.so.0` for .NET's optional LTTng tracing provider, matching
[CoreCLR's optional loading behavior](https://github.com/dotnet/runtime/blob/v10.0.12/src/coreclr/pal/src/misc/tracepointprovider.cpp).
All other native dependencies are required. A driver-required recheck can be run
after arranging Spark availability:

```bash
docker run --rm --gpus all --network none \
  -v "$PWD/artifacts/gb10:/archives:ro" tensorsharp-gb10-runtime \
  bash /validation/verify-gb10-release.sh /archives /tmp/gb10-check --require-driver
```

The default Docker target remains the development image. Existing x64/macOS
release workflows and their CUDA versions are unchanged.

Hosted GB10 builds use a fresh `docker-container` BuildKit worker rather than
loading development images into the runner's Docker image store. The complete
pre-upstream-integration cold archive build was verified with a **hard 10 GiB build-storage cap**:
peak filesystem use was **8,970,973,184 bytes**, exports used **1,313,840,034
bytes**, and the run took **691.7 seconds** on four CPUs. CI reserves 10 GiB for
Docker plus 2 GiB for exports, or 12 GiB when those share a filesystem, and fails
clearly if the runner lacks that space. It does not delete unrelated tools or
fall back to a self-hosted Spark. The worker memory limit is 8 GiB; hosted-job
execution remains a separate check after the workflow reaches GitHub.
For a fork or branch CI rehearsal, dispatch **Release Binaries** with a version
and `gb10_only=true`. That runs only the GB10 build/validation/upload job and
does not create a GitHub Release or run the existing platform matrix.
On a newly created fork, enable workflows in the repository's Actions tab first.
Manual dispatch requires GitHub to register the workflow on the fork's default
branch before selecting a different branch for a test run.

#### Validated GB10 configuration and limits

Historical baseline, verified on **2026-09-17** before the upstream reintegration:
NVIDIA GB10 (compute capability 12.1), Ubuntu 24.04.5
ARM64, NVIDIA driver **580.178.04**, CUDA **13.0.2**, and .NET SDK **11.0.101**.
The clean runtime contains no SDK or CUDA toolkit. Both extracted apphosts passed
native dependency checks and produced text on `ggml_cuda`, including the server's
OpenAI-compatible chat endpoint.

That correctness pass ran **3,908 CPU-lane tests**, **129 managed CUDA tests**,
and **3 native CUDA tests**, all passing with zero skips. The native checks cover
explicit-F32 matmul precision, sparse flash attention, and activation quantization.
The CPU lane used a separately built CPU-only GGML library. Its existing shell
tests need Python with pip/venv and Node.js; one pip-install regression accesses
the package index, so this lane is not an offline test suite.

The smoke model was
[`ISTA-DASLab/Qwen3.5-4B-GGUF-GSQ`](https://huggingface.co/ISTA-DASLab/Qwen3.5-4B-GGUF-GSQ),
file `Qwen3.5-4B-Q2_K_XL.gguf`, revision
`3fd6825d7b0f014adb03d3981074a43753c0b8be`.
Its SHA-256 is `b7d9ec51fb4d726d31e6bfd47062fb74574a974b93951da6a435b5e35185cb5a`.
GSQ retains the standard GGUF K-Quant encoding; no model-specific loader was added.

Five isolated CLI runs used the built-in prompt, `--max-tokens 16 --temperature 0
--seed 123 --warmup-runs 1`, with four CPUs and a 16 GiB container limit. Each run
reset the KV cache after its four-token warmup and measured 19 input / 16 output
tokens. Median prefill was **440.4 tokens/s** (438.5–451.7); median decode was
**76.9 tokens/s** (76.3–77.5). Maximum container `memory.peak` was **737,058,816
bytes** (about 703 MiB). That cgroup counter is **not total GPU/unified-memory
usage**; the runtime separately reported 1,836 MB of device-resident quantized
weights. Do not add the two counters. These short warm runs are a reproducibility
baseline, not a long-context benchmark or a CPU-versus-GPU speedup claim.

These checks cover the single-device GB10 Qwen text smoke and the listed
kernel/media contracts, not every model family. Other ARM64 NVIDIA products,
multi-GPU/multi-Spark operation, Vulkan/MLX, optional cuDNN acceleration and full
image/video generation are outside this validation. A generic integrated-GPU
performance warning may appear on GB10; it is not a measured comparison against
the CPU on this machine. Reserve the Spark explicitly before hardware checks;
normal CI must not take resources from a running vLLM instance.
The upstream reintegration changed inference and precision implementations, so
these historical hardware counts and timings do not certify the rebased code.
Hosted CI rechecks the current CPU and archive paths; hardware qualification
must be repeated before carrying these measurements forward.


## Project Structure

```
TensorSharp/
├── TensorSharp.Core/            # Core tensor library (Tensor, Ops, memory, device abstraction, CPU SIMD/managed quantized kernels)
├── TensorSharp.Runtime/         # GGUF, tokenizers, templates, sampling, protocol parsing
│   ├── Paged/                   # Paged KV cache primitives (BlockPool, BlockTable, KvBlock, PagedKvStorage, PagedKvBatchOps, ManagedPagedAttention)
│   ├── Scheduling/              # Continuous batching engine (InferenceEngine, BatchExecutor, ContinuousBatchScheduler, SequenceState, SchedulerConfig/Output, InferenceRequestHandle); PrefixCache/ holds the default radix prefix cache (PrefixTree, PrefixCacheCoordinator, the IPrefixCacheModel contract), and PrefixCheckpointFileStore persists prefix checkpoints
│   ├── Speculative/             # Speculative decoding: the draft/verify/rollback core (SpeculativeExecution), the ISpeculator algorithms (DraftHeadSpeculator, BlockDraftSpeculator, NGramSpeculator) + SpeculatorRegistry, the model-side contracts (ISpecTrunk, SpeculativeModelContracts), shared flag parsing (SpeculativeCliFlags, SpeculationOptions) and the runtime cost governor
│   ├── PrefillChunking.cs       # Chunked-prefill helper used by SWA / very long prompts
│   └── Logging/                 # JSON-line file logger + per-turn telemetry
├── TensorSharp.Knowledge/       # Host-neutral durable originals, bounded text/Office/PDF extraction, chunks, BM25/hybrid retrieval and versioned source references; no inference or app dependency
├── TensorSharp.AgentHost/       # Agentic layer on top of the runtime: Agent Skills, code execution and sub-agent delegation
│   ├── Knowledge/              # Scoped knowledge tools, evidence budgets, reranking contracts and citation binding
│   ├── Agents/                  # Sub-agents: the request-scoped limits (MultiAgentOptions), the spawn_agent / wait_agent / send_input / close_agent / list_agents declarations (MultiAgentTools), the request-owned agent tree with its roles, read-only tool gating and serialized host tools (MultiAgentSession), the coordination prompt (MultiAgentPrompt), the rendered child profiles a host checkpoints before prefill (MultiAgentPromptProfile) and the progress snapshots the Web UI shows (MultiAgentProgress); see docs/multi_agent.md
│   ├── Skills/                  # Agent Skills: SKILL.md frontmatter parsing (YamlFrontmatter, SkillManifest), the repository skill roots used when no root is configured — every existing .agents/skills from the working directory up to the Git root, nearest first, ahead of <binary dir>/skills (SkillDiscovery) — discovery / install / lookup (SkillRegistry, SkillArchive), the containment boundary (SkillPathGuard), prompt planning (SkillPrompt), the built-in skills_list / skills_read / skills_run tools and the in-process disclosure loop (SkillTools, SkillAgentLoop, SkillScriptRunner), the OS sandboxes (SkillSandbox, SkillSandboxWindows) and their violation monitor, per-session workspaces (SessionWorkspace), shared flag parsing (SkillHostOptions) and the public client (SkillsChatClient)
│   └── CodeExec/                # The file surface (read_file, write_file), the shell and apply_patch: the engine (ShellRunner), the four declarations the model is offered — read_file, apply_patch, write_file (create-only) and shell — and the lenient argument reading a small model needs (ShellTools), reading the command argument — splitting a line into its simple commands, classifying which of them are package installs (that is what decides whether the line gets a socket at all) and intercepting an apply_patch heredoc before the shell ever sees it (ShellCommand), the per-session working directory and exported environment, persisted through files because there is no long-lived shell process (ShellSession), shell discovery and dialect (ShellProgram), the patch envelope parser (CodePatch) and its matcher, a line-for-line port of the reference V4A applier (V4ADiff), turning a failure into the next command to type (CodeDiagnostics), reading the real API out of an installed package when a run failed because the model guessed one (ApiProbe), checking that a file a command wrote or a patch changed still parses (SyntaxCheck), rewriting the host's absolute paths out of everything a command printed (OutputPaths), the string-replacement editor and its tolerance ladder, no longer advertised and kept only so a legacy edit call from an older client still dispatches (FileEdit), the one numbered-listing renderer every tool and every refusal shows a file through (NumberedListing), the eight editing rules injected into the system prompt (CodePrompt), noticing a whole file re-typed to change two lines of it (RewriteWatch), host-initiated installs for a skill script whose import failed (PackageInstaller), the host's terms (CodeExecOptions), the confined launch, which can also start a process and not wait for it — that is how background jobs work (ConfinedProcess), interpreter discovery (CodeEnvironment), produced-file capture (CodeArtifactStore), the install-time registry proxy (EgressProxy), the result record (CodeExecResult) and the ICodeRunner seam the skills layer sees (CodeRunnerAdapter)
├── TensorSharp.Models/          # Model architectures and multimodal encoders/injectors
│   ├── Models/<Family>/         # Family implementations and descriptors registered in Architecture/BuiltInArchitectures.cs
│   │   ├── <Family>Architecture.cs         # The plug-in descriptor listed in Architecture/BuiltInArchitectures.cs
│   │   └── <Family>Model.cs / <Family>RuntimeModel.cs # See SharedDecoder/StandardDecoderModel for the shared runtime and each descriptor’s ServingContract for supported execution modes
│   ├── Models/DeepSeek4/        # DeepSeek V4.1 Flash on the shared decoder runtime (the directory keeps the name of the removed V4)
│   │   ├── DeepSeek41Architecture.cs       # The descriptor: GGUF checks, load refusals, chat protocol
│   │   ├── Dsv41EngramData.cs              # Engram metadata and n-gram hashing read from the GGUF
│   │   └── Runtime/                        # DeepSeek4RuntimeModel (hyper-connections, compressors, attention, TP, DSpark family blocks) and DeepSeek41RuntimeModel (V4.1's gates, quantization rounding, Engram, stages, vision through DeepSeek41VisionTower)
│   ├── Models/GlmDsa/           # GLM 5.x: glm-dsa's native-executor driver, MLA + DSA indexer per-op reference, sequence slots, NextN/MTP draft head; Runtime/ is GLM-5.3-Flash on the shared decoder runtime (Glm5NextRuntimeModel)
│   ├── Models/MuseGlimmer/      # Muse-Glimmer on the shared decoder runtime (MuseGlimmerRuntimeModel) and its graph vision tower (also Muse Spark's)
│   ├── Models/Nemotron/         # Nemotron-H on the shared decoder runtime: NemotronRuntimeModel.cs (blocks and weights), .Graph.cs (Mamba-2 mixer and experts), .State.cs (recurrent state), .Multimodal.cs; the RADIO vision encoder and image processor, the Parakeet audio preprocessor and encoder
│   ├── Models/MuseSpark/        # Muse Spark: managed driver for the native whole-model executor in layer split and `--tp` (MuseSparkModel.Native.cs), the per-op reference forward with attention/expert tensor parallelism and layer placement (`TS_MUSE_SPARK_NATIVE=0`, `--tp` on Vulkan), vision, prefix cache
│   ├── Models/MiniMaxH3/        # MiniMax-H3 video + joint 32 kHz stereo audio: packed-sequence DiT, Qwen3-VL text encoder + vision tower, video and audio VAEs, flow-match scheduler, pipeline
│   ├── Models/WanVideo/         # Wan 2.1/2.2, video only: DiT, UMT5-XXL text encoder, causal 3D VAE, UniPC scheduler, plus the ggml-independent WanDirect* `cuda`/`cpu` path
│   ├── Models/Video/            # The seam both video families implement: IVideoGenerationModel, VideoGenerationParams/Progress, GeneratedVideoAudio, WAV writing
│   ├── KvBlockTransfer.cs       # Helpers for extract/inject of KV blocks across sequences
│   ├── SpeculativeDecoder.cs    # Standalone single-sequence speculative generate loop (CLI, tests, offline callers) around the shared SpeculativeExecution core; algorithm-agnostic (NextN/MTP heads, DSpark/DFlash block drafters, n-gram)
│   ├── SpeculativeDraftHeadLoader.cs # Attaches a separate --draft-model GGUF (Gemma 4 gemma4-assistant, DFlash/DFlash2, the Qwen 3.8 Flash Next shared MTP head) to the trunk; block drafters loaded during model construction (DSpark) count as attached
│   └── ModelMultimodalInjector.cs # Vision / audio / video embedding injection
├── TensorSharp.Backends.GGML/   # GGML backend bindings (Metal/CUDA/Vulkan/CPU via native library)
├── TensorSharp.Backends.Cuda/   # Direct CUDA backend using CUDA Driver API, cuBLAS, and PTX kernels
│   └── Dsv4/                    # Dsv4Kernels: the shared MoE and dense direct-CUDA kernels (the DeepSeek direct-CUDA engine that first used them was removed in stage S11)
├── TensorSharp.Backends.MLX/    # Apple Silicon MLX backend (mlx-c / Metal). Native bridge is built via `build-native-macos.sh`.
├── TensorSharp.GGML.Native/     # Native C++ bridge to ggml (builds libGgmlOps, split into focused source files)
│   ├── ggml_ops_core.cpp                  # Element-wise, reductions, basic shape ops
│   ├── ggml_ops_elementwise.cpp           # Element-wise / activation fusions
│   ├── ggml_ops_matmul.cpp                # GEMM / quantized matmul
│   ├── ggml_ops_{attention,matmul,q8}_precision.* # TensorSharp-owned explicit-F32 attention, matmul and Q8_0 matmul kernels (ggml itself stays unmodified)
│   ├── ggml_ops_fused.cpp                 # Cross-cutting fused per-layer kernels
│   ├── ggml_ops_norm_attn.cpp             # Norm + attention fusions
│   ├── ggml_ops_flash_attn_guard.cpp      # Flash attention, or explicit attention with a one-time warning when the backend has no kernel for the shape
│   ├── ggml_ops_transformer_common.h      # Shared transformer helpers + C# layer-descriptor structs
│   ├── ggml_ops_qwen35_gdn_tp.cpp         # Qwen 3.5/3.6 per-rank packed GatedDeltaNet kernel (tensor parallel)
│   ├── ggml_ops_dsv4_fused.{h,cu}, ggml_ops_dsv4_fused_cpu.cpp # TensorSharp-owned graph nodes V4.1's runtime graphs use (exact F32 attention, row-invariant products, wide top-k, stage hand-off) and their CPU references
│   ├── ggml_ops_glm_dsa.cpp               # GLM-5.2 / GLM-5.3 (glm-dsa) native whole-model executor (MLA + DSA indexer, tensor parallelism, sequence slots, NextN/MTP verify + draft graphs)
│   ├── ggml_ops_dflash.cpp                # the DFlash block drafter fused into one graph per speculative step (draft blocks + the trunk's borrowed LM head)
│   ├── ggml_ops_muse_spark_exec.cpp       # Muse Spark native whole-model executor: split-GGUF load, layer and per-stack expert placement on up to 16 GPUs, NUMA-local host experts, per-slot F16 KV with sliding rings, one graph per micro-batch, pipelined layer-split prefill, batched decode/prefill, slot checkpoints, tensor parallelism on ggml's meta backend
│   ├── ggml_ops_muse_spark_tp.cpp         # Muse Spark native tensor-parallel split plan: attention by KV group, routed experts along n_ff, output head by vocabulary rows (ctest `muse-spark-tp-split-plan`)
│   ├── ggml_ops_cuda_vmm_peer_guard.cpp   # Linux `--wrap=cuMemSetAccess` guard: keeps ggml-cuda's VMM scratch pool private to its GPU when CUDA's 8-peer limit refuses a grant (ctest `cuda-vmm-peer-guard`)
│   ├── ggml_ops_muse_spark{,_attention}.cpp # Muse Spark per-op path: Q/K preparation, norm/gate and post-norm residual graphs, explicit-F32 CUDA attention
│   ├── ggml_ops_dsv4_fused.cu / _cpu.cpp  # DeepSeek V4.1 fused custom ops on ggml-cuda's stream (and their CPU counterparts)
│   ├── ggml_ops_moe.cpp                   # Mixture-of-Experts forward / fused router
│   ├── ggml_ops_gated_delta_net.cpp       # Qwen 3.5/3.6 GatedDeltaNet kernels (per-seq + batched)
│   ├── ggml_ops_bonsai.cpp                # Bonsai2 PRISM signed-Hadamard (FWHT) transforms around its matmuls and row gathers
│   ├── ggml_ops_paged_attention.cpp       # Paged-attention native kernel (host block tables, drives ggml_flash_attn_ext)
│   ├── ggml_ops_tensor_parallel.cpp       # Multi-rank TP group, segmented fused graph execution, collectives
│   ├── ggml_ops_tp_probe.cu               # Pre-flight peer-copy / NCCL AllReduce probe that picks the TP transport
│   ├── ggml_ops_diffusion.cpp             # DiffusionGemma fused decode-layer / whole-model / lm-head kernels
│   ├── ggml_ops_qwen_image.cpp            # Qwen-Image shared kernels: fused Qwen3-VL text-encoder trunk, whole-VAE graph, VAE attention and 2D convolution entry points
│   ├── ggml_ops_minimax_h3.cpp            # MiniMax-H3 whole-network graphs: the packed audio+video DiT, the Qwen3-VL text encoder and vision tower, and the video / audio VAE encode + decode (seven entry points, weights bound resident from the caller's mmap)
│   ├── ggml_ops_wan.cpp                   # Wan 2.1/2.2 whole-graph entry points: UMT5-XXL text encoder, per-step DiT velocity prediction (persistent per shape for CUDA-graph capture), causal 3D video VAE encode + decode
│   ├── ggml_ops_embeddings.cpp            # BERT / XLM-RoBERTa sentence-encoder graph (GGUF `bert`)
│   ├── ggml_ops_training.cpp              # Training-only kernels (unused at runtime)
│   └── tests/                              # Native unit + smoke tests
├── TensorSharp.Chat/            # Host-neutral chat pipeline shared by the Server, the CLI and TensorAgent (no ASP.NET Core, no Distributed)
│   ├── Knowledge/              # KnowledgeRuntime, request retrieval/context fitting, GGUF embeddings/reranking, loaded-model media extraction and platform/managed PDF OCR adapters
│   ├── ModelService.cs          # Facade over model load/unload, the InferenceEngineHost and the generation pipeline (TensorParallelGroupFactory, SchedulerConfigOverride, UnloadModel)
│   ├── ModelLifecycleService.cs # Model load/dispose and backend selection; the tensor-parallel group is handed in by the host
│   ├── InferenceEngineHost.cs   # Per-model InferenceEngine singleton (continuous batching entry point)
│   ├── ChatGenerationPipeline.cs # Prompt rendering, submits to InferenceEngine, streams tokens, stop handling
│   ├── DiffusionBatchScheduler.cs # DiffusionGemma continuous batching: every in-flight chat request denoised together, admitted and retired at block boundaries
│   ├── InferenceTelemetry.cs    # Prompt/eval timing, TTFT, tokens/sec, bounded input summaries and output logging
│   ├── ChatHistoryPreparer.cs   # History normalization, raw-token splice helpers, multimodal order helpers
│   ├── ChatSession.cs / SessionManager.cs # Per-conversation tracked history and the thread-safe session registry
│   ├── ConversationTranscriptStore.cs # Raw output tokens of the assistant turns this server generated, so the next request of a conversation renders what the KV cache holds
│   ├── ModelService.Agents.cs   # Sub-agent delegation over the pipeline: one fresh ChatSession per child, with the parent's rendered child profiles offered as public prefix checkpoints
│   ├── WebUiChatService.cs      # The Web UI request/stream contract (sessions, models, upload, image generation and editing, video, chat frames) with the transport taken out
│   ├── WebUiChatPolicy.cs       # Web UI chat request validation (models are chosen through /api/models/load, not per message)
│   ├── TextUploadHelper.cs      # Lossless text-upload normalization (no upload-time character or token budget)
│   ├── SkillsService.cs         # The /api/skills and /v1/skills management surface, transport-free
│   ├── BackendCatalog.cs        # Backend vocabulary and canonical names; the availability probes stay in the Server
│   ├── Jev/                     # Jev (POST /v1/systemone): structured one-step reads over DiffusionGemma, with optional image input
│   ├── Skills/                  # SkillRequestPlan, SkillChatLoop, RequestWorkspaceLease: the in-process disclosure loop over the pipeline, which also offers the sub-agent tools
│   ├── Hosting/                 # ServerHostingOptions, sampling defaults, upload storage/content policy, hosted-model guard, startup loader
│   ├── RequestParsers/          # JSON request parsing (chat messages, sampling, tool functions, skills, video params, upload references)
│   ├── ResponseSerializers/     # WebUiSseEvents (the Web UI frame shapes) + shared JSON options
│   └── ProtocolAdapters/        # ChatStreamCollector + FinishReasonMapper (pipeline vocabulary -> protocol vocabulary)
├── TensorSharp.Server/          # Web chatbot + API server library (ASP.NET Core); TensorSharp.Server.Host is the runnable app
│   ├── Knowledge/              # Per-request compatibility-protocol scope and cited-source/tool-step metadata
│   ├── BackendCatalogProbes.cs  # CUDA / MLX / GGML availability probes behind TensorSharp.Chat's BackendCatalog
│   ├── OpenAIResponseFormatParser.cs  # OpenAI response_format (json_object / json_schema) parsing
│   ├── Hosting/                 # Startup-time concerns: options builder (ServerOptionsBuilder, which also parses the sub-agent limits), web root, /uploads static files and cleanup, embedding hosting, the multi-node tensor-parallel factory, continuous-batching CLI translation
│   ├── ResponseSerializers/     # Per-protocol response shape factories (Ollama, OpenAI)
│   ├── Responses/               # Stored /v1/responses records (in-memory, or Redis via --redis-url)
│   ├── StreamingWriters/        # SSE + NDJSON wire-format helpers
│   ├── ProtocolAdapters/        # Per-protocol request handlers (OllamaAdapter, OpenAIChatAdapter, OpenAIResponsesAdapter, JevAdapter, EmbeddingAdapter; WebUiAdapter and SkillsAdapter are thin HTTP shells over TensorSharp.Chat)
│   ├── Endpoints/               # ASP.NET Core endpoint mapping (one extension method per protocol), including /api/knowledge management/search/read/original downloads
│   └── Logging/                 # Request logging middleware + low-noise path support
├── TensorSharp.Server.Host/     # The runnable web application
│   ├── Program.cs               # Slim bootstrap: config-file expansion, DI wiring, middleware, endpoint mapping, continuous-batching CLI translation
│   ├── Hosting/                 # --help text (ServerUsage), startup banner, logging setup
│   ├── wwwroot/index.html       # Chat UI
│   ├── testdata/                # Integration test suites (bash + Python)
│   ├── Dockers/                 # Hugging Face Space Dockerfiles (CPU and GPU) and their README
│   └── API_EXAMPLES.md          # Detailed API documentation
├── TensorSharp.Cli/             # CLI application (one-shot generation, interactive REPL, batch JSONL, benchmarks)
├── TensorSharp.TestMatrix/      # Test / benchmark matrix runner, default prompts, env-var sweeps, and per-host baselines
├── TensorAgent/                 # Local AI app for iPhone / iPad / Mac / Windows: shared chat page, saved conversations, text/multimodal/agent and image/video turns
│   ├── src/TensorAgent.Core/    # Platform-neutral: the model catalog and store, resumable downloads, saved conversations, settings, the loopback server and its route table, and AgentAppHost, which assembles all of it (built here rather than in the iOS head so it can be started, driven over HTTP and torn down by a test)
│   │   ├── Catalog/ Downloads/ Sessions/ Settings/ # ModelCatalog + ModelStore, ModelDownloadManager + ResumableDownloader, ChatTurnManager + ConversationStore, AppSettings
│   │   ├── Hosting/             # AgentAppHost, LoopbackServer + WebUiRoutes, EngineMemoryPolicy, SpeculationPolicy, TensorAgentSkillRouter, ProcessMemory
│   │   ├── Sharing/             # Intake of what the share extension hands over
│   │   ├── Interop/             # Native library resolvers
│   │   ├── Shell/               # An in-process POSIX shell -- pipelines, redirections, heredocs, globs, functions, and the coreutils a coding model reaches for, awk included -- plus the IShellBackend that lets the agent host run code where Process.Start is unsupported, and DesktopShellBackend, which runs native processes under the OS sandbox when the host runs on macOS, Linux or Windows
│   │   ├── Sandbox/             # ExecutionPolicy and ConfinedPaths: the one set of rules the shell, Python and JavaScript all enforce, since there is no OS sandbox to lean on
│   │   ├── Python/              # CPython 3.13 embedded by P/Invoke, its audit-hook sandbox, and a pure-wheel installer
│   │   ├── JavaScript/          # JavaScriptCore over its C API, with Node-shaped console/process/require/fs/timers
│   │   └── WebUi/               # tensoragent.js, the script the loopback server appends to the app's own page
│   ├── src/TensorAgent.Maui/    # .NET MAUI heads: net11.0-ios, net11.0-maccatalyst and net11.0-windows10.0.19041.0; shared WebView/composer, native models / chats / settings screens and platform services
│   ├── src/TensorAgent.Sharing/ # Share envelope contract and the eight UI languages shared by the app and iOS extension
│   ├── src/TensorAgent.ShareExtension/ # The "Ask TensorAgent" iOS share extension
│   ├── tests/TensorAgent.Tests/ # App-host tests (not part of PR CI)
│   ├── skills/                  # The 12 skills (the desktop hosts' skill root); verdicts.json records verify-skills.py's static verdict for each (Python imports resolved against the staged interpreter, shell scripts checked for npm/npx/pnpm/yarn/parcel/vite). Ten pass and are bundled into the iOS app; playwright and web-artifacts-builder fail and TensorAgent.Maui.csproj excludes them
│   └── scripts/                 # Desktop build/run, simulator/device build/deploy/verify, background/share probes, Python staging, skill checks and chat/media validation
├── InferenceWeb.Tests/          # xUnit unit tests covering ops, KV cache, paged scheduler, batched-model correctness, web/server helpers
├── TensorSharp.Knowledge.Tests/ # Portable store/extraction/retrieval tests and fixtures; integration tests also live in InferenceWeb.Tests and TensorAgent.Tests
├── AdvUtils/                    # Utility library (logger)
├── docs/                        # Developer reference
│   ├── models/                  # Per-model architecture cards (one .md per model, EN + 中文)
│   ├── PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md  # Paged KV cache, prefix sharing, scheduler, per-model batched-forward status
│   ├── speculative_decoding.md  # Draft-and-verify design: the ISpeculativeTarget / ISpeculator / IDraftHead layering and the draft-head, block and ngram algorithms
│   ├── agent_skills.md          # Agent Skills: the SKILL.md format, progressive disclosure and its budget, the in-process tool loop, the path / ZIP / script-execution security model, and the HTTP + C# surfaces
│   ├── multi_agent.md           # Sub-agent delegation: tools, roles and read-only children, limits, prefix sharing with the parent, host integration
│   ├── knowledge-system.md      # Knowledge collections, extraction coverage, OCR, retrieval/agent scope, citations, SDK/HTTP contracts and validation limits (EN + 中文)
│   ├── playwright_agent.md      # The Playwright browser skill: required flags, macOS sandbox configuration, account handoff, validated hosts
│   └── env_var_feature_matrix.md  # Runtime flag × model/backend/feature coverage for TestMatrix
├── benchmarks/                  # Reproducible benchmark harnesses
└── ExternalProjects/            # ggml/ is cloned from github.com/ggml-org/ggml at build time (not committed)
```

## Project / NuGet Package Boundaries

The repository is split along package boundaries so consumers can depend on only the layers they actually need.

**Status verified 2026-11-30.** The publish set is **sixteen** packages — every row of the table below. `eng/verify-packages.ps1` is the authoritative list. It gates the publish workflow, and PR CI's *Managed package verification* job runs the same script, so adding a `ProjectReference` between two packable projects without updating that script fails the pull request rather than the release.

What is on [NuGet.org](https://www.nuget.org/profiles/monkeyfu): all sixteen ids at **2026.11.29**, published from tag `v2026.11.29`. It is the first version of `TensorSharp.Studio` and `TensorSharp.Telemetry`. The version before it, **2026.10.11** (tag `v2026.10.11`), covers the other fourteen ids and is the first with `TensorSharp.Knowledge`; 2026.10.10, 2026.10.8, 2026.10.3, 2026.9.29 and 2026.9.1 cover the thirteen before that. Tag `v2026.10.23` has no packages: its publish run stopped at the verification step, because `TensorSharp.Chat` had gained a `TensorSharp.Studio` dependency the script did not list yet. **3.4.0** (2026-09-12, tag `v3.4.0.0`) was the first version to include `TensorSharp.Runtime.Logging`, `TensorSharp.AgentHost`, `TensorSharp.Chat`, `TensorSharp.Server.Host`, and `TensorSharp.Distributed`. The older **3.1.2** (2026-07-21) covers only eight ids — `TensorSharp.Tensors`, `TensorSharp.Runtime`, `TensorSharp.Models`, `TensorSharp.Backends.GGML`, `TensorSharp.Backends.Cuda`, `TensorSharp.Backends.MLX`, `TensorSharp.Server`, and `TensorSharp.Cli` — and its `TensorSharp.Server` predates the logging and chat splits, so it does not match the layering described here. Each package version is a snapshot of its tag; source changes made after `v2026.11.29` reach NuGet.org only with the next version tag.

| Project | NuGet package | Public namespace | Responsibility |
|---|---|---|---|
| `TensorSharp.Core` | `TensorSharp.Tensors` | `TensorSharp` | Tensor primitives, ops, allocators, storage, and device abstraction |
| `TensorSharp.Runtime.Logging` | `TensorSharp.Runtime.Logging` | `TensorSharp.Runtime.Logging` | Logging abstractions and sinks shared by every host, factored out so the engine layers do not carry a host's logging stack |
| `TensorSharp.Runtime` | `TensorSharp.Runtime` | `TensorSharp.Runtime` | GGUF parsing, tokenizers, prompt rendering, sampling, output protocol parsing, paged KV cache, continuous-batching scheduler |
| `TensorSharp.Knowledge` | `TensorSharp.Knowledge` (packable current source) | `TensorSharp.Knowledge` | Durable local collections, retained originals, bounded extraction/chunking, BM25/hybrid retrieval, embedding/extractor contracts and versioned references; no runtime, model, ASP.NET Core or TensorAgent project dependency |
| `TensorSharp.AgentHost` | `TensorSharp.AgentHost` | `TensorSharp.AgentHost` | Agent Skills, code execution (`read_file` + `write_file` + `shell` + `apply_patch`) with OS sandboxing, per-Web/CLI-session and per-HTTP-request workspaces, and host-classified package installs, and the sub-agent delegation primitives (`MultiAgentSession`, `MultiAgentTools`, `MultiAgentOptions`) — built on `TensorSharp.Runtime` |
| `TensorSharp.Models` | `TensorSharp.Models` | `TensorSharp.Models` | `ModelBase`, architecture implementations, multimodal encoders, batched / paged forward passes, and model-side execution helpers |
| `TensorSharp.Backends.GGML` | `TensorSharp.Backends.GGML` | `TensorSharp.GGML` | GGML-backed execution and native interop |
| `TensorSharp.Backends.Cuda` | `TensorSharp.Backends.Cuda` | `TensorSharp.Cuda` | Direct CUDA allocator, storage, cuBLAS GEMM, PTX kernels, and quantized CUDA ops |
| `TensorSharp.Backends.MLX` | `TensorSharp.Backends.MLX` | `TensorSharp.MLX` | Apple Silicon MLX backend (mlx-c / Metal) with quantized / fused / compiled kernels and MoE expert offload |
| `TensorSharp.Distributed` | `TensorSharp.Distributed` | `TensorSharp.Distributed` | Peer-to-peer TCP coordination for multi-node tensor parallelism |
| `TensorSharp.Studio` | `TensorSharp.Studio` | `TensorSharp.Studio` | Shared local Video Studio services: projects, commands, jobs and rendering |
| `TensorSharp.Chat` | `TensorSharp.Chat` | `TensorSharp.Chat` (new types); the moved pipeline keeps its `TensorSharp.Server.*` namespaces | Host-neutral chat pipeline: `ModelService`, sessions, generation, the skills loop and the Web UI request/stream contract (`WebUiChatService`, `SkillsService`) — no ASP.NET Core, no `TensorSharp.Distributed`; shared by the Server, the CLI and TensorAgent |
| `TensorSharp.Server` | `TensorSharp.Server` | `TensorSharp.Server` | ASP.NET Core server, OpenAI/Ollama adapters, HTTP transport over TensorSharp.Chat, web UI |
| `TensorSharp.Server.Host` | `TensorSharp.Server.Host` | `TensorSharp.Server.Host` | The **runnable** web application: `Program.cs`, host wiring, `wwwroot/`, and the command line. `TensorSharp.Server` is the library it builds on — building or running `TensorSharp.Server` alone produces no executable |
| `TensorSharp.Cli` | `TensorSharp.Cli` | `TensorSharp.Cli` | Console host and debugging / batch tooling |
| `TensorSharp.Telemetry` | `TensorSharp.Telemetry` | `TensorSharp.Telemetry` | Opt-in OpenTelemetry for the two hosts: settings, OTLP and Azure Monitor exporters, log redaction. Host-only, so library consumers never get the SDK; the libraries record on in-box `ActivitySource` / `Meter` (`TensorSharp.Runtime/Telemetry`) |

This split keeps engine users off the web stack, keeps API-layer changes from leaking into core/runtime packages, and makes future benchmark or eval-harness projects easier to publish independently.

`TensorSharp.Chat` is the seam between the pipeline and its hosts. Everything that used to sit inside `TensorSharp.Server` without touching ASP.NET Core — `ModelService`, `ModelLifecycleService`, `InferenceEngineHost`, `ChatGenerationPipeline`, sessions, the skills loop, the request parsers and the Web UI frame builders — moved there verbatim (same namespaces), and the Web UI handlers became `WebUiChatService` / `SkillsService`: JSON payload objects in and out, refusals thrown as `WebUiRequestRejectedException(StatusCode, Payload)`, streams as `IAsyncEnumerable<object>` of frames. The Server's `WebUiAdapter` and `SkillsAdapter` are now a few lines per route (read the `HttpContext`, call the service, write status + JSON or `data:` events), so an in-process loopback server or a native view model drives the identical contract. Two things the library deliberately does not reference: `TensorSharp.Distributed` (it references the CUDA backend, which an iOS build cannot link — the Server hands multi-node tensor parallelism in through `ModelService.TensorParallelGroupFactory`) and the CUDA/MLX backend probes (`BackendCatalogProbes` stays in the Server). Hosts without a shell size the KV pool through `ModelService.SchedulerConfigOverride` and free a model without disposing the service through `ModelService.UnloadModel()`. `ChatLayeringTests` fails if any of that direction inverts.

> **Note:** the core layer ships as **`TensorSharp.Tensors`**, not `TensorSharp.Core`. The `TensorSharp.Core` id on NuGet.org is registered to an unrelated, abandoned project (all versions unlisted, source repo deleted), so pushing to it returns 403. Only the NuGet id differs — the project, assembly, and `TensorSharp` namespace are unchanged, so `using` statements are unaffected and only the `dotnet add package` line differs.

Validate package metadata and README dependency boundaries before publishing:

```powershell
pwsh ./eng/verify-packages.ps1
```

The verifier runs `dotnet pack` for the public packages above and fails if an internal dependency such as `AdvUtils` leaks into the `.nuspec`, or if a TensorSharp package depends on a layer outside this table.

### Publishing a package release (maintainers)

The [`Publish NuGet`](.github/workflows/publish-nuget.yml) workflow packs the public projects above on a version tag and pushes them to NuGet.org and GitHub Packages. This describes the release process, not current package availability:

```bash
git tag vX.Y.Z.W      # the tag drives package version X.Y.Z.W
git push origin vX.Y.Z.W
```

- The tag (with the leading `v` stripped) overrides `TensorSharpVersion` for every package, so all packages ship with a single coordinated version. You do not need to edit `Directory.Build.props` first.
- Packing is managed-only — the native GGML/CUDA/MLX libraries are not embedded in the packages — so the workflow runs on a stock runner with `eng/verify-packages.ps1 -SkipNativeBuild` (which also sets `TensorSharpSkipGgmlNative=true` / `TensorSharpSkipMlxNative=true`).
- NuGet.org publishing uses [Trusted Publishing](https://learn.microsoft.com/en-us/nuget/nuget-org/trusted-publishing) (OIDC) — there is no API key secret to manage. `NuGet/login@v1` exchanges the job's GitHub OIDC token for a key valid for one hour. The policy on nuget.org pins the repository owner, repository, workflow **file name** (`publish-nuget.yml`), and the `production` environment, so renaming this workflow file, or removing `environment: production` from the job, breaks publishing until the policy is updated to match.
- Packages are pushed individually rather than by glob: a package id owned by a different NuGet.org account returns 403, which `--skip-duplicate` does *not* absorb, so the run reports exactly which packages were rejected instead of stopping at the first one.
- Packages ship with Source Link and a companion `.snupkg` symbol package. `ContinuousIntegrationBuild` is set only under GitHub Actions, so local packs keep their normal source paths.
- To rehearse without publishing, run the workflow manually (`workflow_dispatch`) with a `version` input and `dry_run` checked — it packs, verifies, and uploads the `.nupkg` files as a build artifact without pushing.

### Platform binary release status

**Status verified 2026-09-25:** the latest release is [v2026.09.01](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.09.01) (2026-09-17), after [v3.4.0.0](https://github.com/zhongkaifu/TensorSharp/releases/tag/v3.4.0.0) (2026-09-12) and [v3.3.0.0](https://github.com/zhongkaifu/TensorSharp/releases/tag/v3.3.0.0) (2026-08-30). Each publishes ten self-contained application archives of the server and **TensorSharp.Cli**, including the .NET 11 runtime and native libraries: one Server archive and one CLI archive for each of the five platform/backend suffixes below. Check the [Releases page](https://github.com/zhongkaifu/TensorSharp/releases) for newer versions instead of assuming that this stamped version remains latest.

Tags v2026.10.03, v2026.10.11 and v2026.10.23 followed, still built with a CUDA 12.6 runtime.
The published archive matrix (v3.3.0.0 through v2026.10.23) is:

| Archive suffix | Native backend(s) bundled | Format |
|---|---|---|
| `win-x64-cpu` | GGML CPU | `.zip` |
| `win-x64-cuda` | GGML CUDA + pure-C# CUDA (PTX) + CUDA 12.x runtime | `.zip` |
| `linux-x64-cpu` | GGML CPU | `.tar.gz` |
| `linux-x64-cuda` | GGML CUDA + pure-C# CUDA (PTX) + CUDA 12.x runtime | `.tar.gz` |
| `osx-arm64` | GGML Metal + MLX | `.tar.gz` |

These `-cuda` archives (through v2026.10.23) bundle a CUDA 12 runtime and are no
longer supported. From the next release on, the `-cuda` archives are built with
CUDA 13.4: they bundle its runtime (`*.so.13` / `*64_13.dll`), ship compute_75 PTX
with SASS fatbins for sm_75/80/86/89/90/120, and need a Turing or newer GPU and a
CUDA 13 driver (R580 or newer).

The additional experimental GB10 target produces
`linux-arm64-cuda13-GB10` CLI and Server.Host archives via the
[GB10 Docker pipeline](#gb10--dgx-spark-build-container-experimental).
No published release carries it yet (v3.3.0.0 through v2026.09.01 have only the
five suffixes above); check the assets of a specific release rather than
assuming it is there.

- The current workflow publishes `TensorSharp.Server.Host` (the runnable server) as the server app; the archives keep the `tensorsharp-server-…` name. v3.4.0.0 and later ship `TensorSharp.Server.Host`; v3.3.0.0 predates the Server / Server.Host split, so its server archives contain `TensorSharp.Server`.
- Pushing a `v*` tag triggers the archive and NuGet workflows; publication is conditional on every required job succeeding.
- The `-cuda` archives bundle the CUDA runtime libraries (`cudart` / `cublas` / `cublasLt`) but still require an NVIDIA GPU and a compatible driver at run time; the `-cpu` archives need no GPU. The x64 archives require a CPU with AVX2: the release workflow sets `TENSORSHARP_GGML_NATIVE_PORTABLE_CPU=ON`. Archives up to v2026.12.09 were compiled for whichever CPU the hosted runner had, so whether one needs AVX-512 varies by release and archive; both Windows variants of v2026.12.09 do ([issue #491](https://github.com/zhongkaifu/TensorSharp/issues/491)). The macOS archive requires Apple Silicon.
- On Blackwell GPUs (GeForce RTX 50, RTX PRO) the CUDA archives run `ggml_cuda` with programmatic dependent launch on, ggml's default: a kernel starts while the one before it still runs. A build does that only if its CUDA compiler was checked for it, which 13.0, 13.2 and 13.4 (the archives' compiler) were; the release workflow also checks the libraries it ships. On GB10, and with any other compiler, it is off (`GGML_CUDA_PDL=0`, reported in a startup line). See [what the check is](eng/validation/README-qwen-native-scales.md#programmatic-dependent-launch-pdl).
- To rehearse, run the workflow manually (`workflow_dispatch`) with a `version` input — it builds every platform and creates a **draft** Release. Override the target GPU architectures for the CUDA build with the `cuda_arch` input.


## Architecture

TensorSharp is structured as a layered system:

1. **TensorSharp.Core** provides the core `Tensor` type, storage abstraction, and the extensible operation registry (`Ops`). CPU implementations use `System.Numerics.Vectors` for SIMD acceleration.

2. **TensorSharp.Runtime** owns runtime-facing contracts and services: GGUF parsing, tokenization (SentencePiece / BPE), chat template rendering, configurable token sampling, output parsing, paged KV cache (`Runtime/Paged/*`), the continuous-batching scheduler / engine (`Runtime/Scheduling/*`), and reusable contracts such as `IModelArchitecture`, `IBatchedPagedModel`, `IPromptRenderer`, `IOutputProtocolParser`, `IMultimodalInjector`, and `IBackendExecutionPlan`. It deliberately carries none of the agentic layer: skills, code execution and sub-agent delegation live in **TensorSharp.AgentHost**, which references the runtime and is never referenced back, so a host that serves plain OpenAI/Ollama chat completions takes the runtime alone and ships no skill registry, no sandbox and no code runner. (`AgentHostLayeringTests` fails if that direction ever inverts.)

3. **TensorSharp.Models** implements `ModelBase`, family-specific loaders, execution and multimodal processing. The [built-in registry](TensorSharp.Models/Architecture/BuiltInArchitectures.cs) lists the descriptors for text, diffusion, image, video and audio models. Several models can share a descriptor. For example, Qwen4 and Qwen 3.8 Flash Next both use `qwen4exp`. DeepSeek V4.1 Flash and GLM-5.3-Flash use the shared decoder runtime. GLM-5.2 and GLM-5.3 retain the separate `glm-dsa` implementation. See the [model cards](docs/models/README.md) for backend, batching and placement limits.

   DiffusionGemma is intentionally different: `Forward()` is unsupported, and generation goes through `DiffusionGemmaSampler` over fixed-length denoising canvases. Qwen-Image-2.1 (`QwenImage21DiffusionModel`, `Models/QwenImage21/`) is likewise not autoregressive — `Forward()` throws, and image generation and editing run through `GenerateImage()` / `EditImage()`, which hand the request to the shared diffusion runtime (`SharedDiffusion/DiffusionPipeline`, the runtime MiniMax-H3-Image also uses): the Qwen3-VL-8B conditioner, the dedicated 2.1 VAE, and the diffusion transformer (`QwenImage21Denoiser`), emitted as graph programs that the GGML graph executor runs on the GGML backends and the managed tensor executor runs on `cpu`. LoRA plug-ins (`--lora` / `--lora-scale` / `--lora-config`, parsed by `TensorSharp.Runtime/LoraSpec.cs` for both hosts) are applied unmerged inside the diffusion transformer (`QwenImage21LoraSet`); `config/lora/` ships sixteen presets for it. The video families go one step further out: `Ltx25Model`, `MiniMaxH3Model` and `WanVideoModel` throw from `ForwardCore()` and generate through `GenerateVideo(prompt, VideoGenerationParams)` behind the shared `IVideoGenerationModel` seam in `Models/Video/`, so the CLI and the server drive all three through a single path instead of type-testing the concrete model. LTX 2.5 uses the dedicated Gemma 4 encoder, joint 48 kHz AV denoiser, x2 latent upscaler and video/audio VAEs in a two-stage distilled pipeline (CUDA/MLX/direct CPU executors). MiniMax-H3 denoises video and 32 kHz stereo audio *together* in one packed latent and drives seven native whole-network graphs (DiT, Qwen3-VL text encoder, vision tower, video and audio VAE encode + decode); Wan 2.1/2.2 is the video-only family and runs its DiT, UMT5-XXL encoder and causal 3D VAE the same way. Models are loaded via `ModelBase.Create()` which auto-detects the architecture from GGUF metadata — except files that carry no architecture metadata, which are detected from their tensors: MiniMax-H3, whose published GGUFs carry no metadata at all (`LooksLikeMiniMaxH3`, wired through `MiniMaxH3Architecture.DetectFromTensors`), and metadata-free Qwen-Image-2.1 GGUFs such as Unsloth's Q8_0 (`QwenImage21Architecture.DetectFromTensors`). A file published under a generic `llama` label is claimed per file by a descriptor's `RecognizeRelabelledFile`, which only Mistral 3 implements (for example a `llama`-labelled Mistral Small 3.1).

4. **TensorSharp.Backends.GGML** registers accelerated implementations of the same operations via a native C++ bridge (`libGgmlOps` / `GgmlOps.dll`) that links against [ggml](https://github.com/ggml-org/ggml). On macOS this provides Metal GPU compute, and on Windows/Linux it can expose GGML CUDA for NVIDIA GPUs. Operations include native quantized matmul (Q4_K_M, Q8_0, etc.) without dequantizing to FP32, plus paged-attention (`TSGgml_PagedAttentionForward`, with and without attention sinks) and architecture-specific batched kernels (Mamba2, GatedDeltaNet).

5. **TensorSharp.Backends.Cuda** is the direct CUDA path. It uses the CUDA Driver API for device/context/storage management, cuBLAS for float32 GEMM, PTX kernels for hot scalar and transformer helper ops, and CPU fallbacks where native kernels are not implemented yet. Float32 GEMMs keep float32 operands at every shape and row count unless the call site names an approximation: the shared cuBLAS handle stays in `CUBLAS_DEFAULT_MATH`, and the engines' F32 projections (routers, hyper-connection mixers, gates) name `CUBLAS_COMPUTE_32F_PEDANTIC`. An approximation is opted into per call site, which documents why: TF32 for the embedding encoders' TF32 policy and MiniMax-H3's large mapped dense GEMMs, and half-precision operands (`CUBLAS_COMPUTE_32F_FAST_16F` through `CudaHalfOperandGemm`) for the bulk attention, vision-encoder and VAE GEMMs that ggml also runs on half operands. Nothing whose output selects experts or gates uses either. F16/BF16-operand GEMMs run on tensor cores with F32 accumulation.

6. **TensorSharp.Backends.MLX** is the Apple Silicon MLX path. It wraps [mlx-c](https://github.com/ml-explore/mlx-c) (`libmlxc`) with allocator, storage, async worker dispatch, quantized + fused + compiled kernels, MoE expert offload, and a CPU fallback layer for ops that aren't yet wired up.

7. **TensorSharp.Server** is the HTTP/application layer: Ollama-compatible and OpenAI-compatible REST APIs, the browser-based chat UI, multipart upload handling, middleware and SSE writers. The pipeline it serves lives in **TensorSharp.Chat** — the `ModelService`, the `InferenceEngineHost` that owns the per-model continuous-batching engine for autoregressive models, the `DiffusionBatchScheduler` that denoises every DiffusionGemma chat turn (Web UI, OpenAI and Ollama alike), sessions, the skills loop and the Web UI request/stream contract (`WebUiChatService`, `SkillsService`) — so the CLI and the iOS app drive the same code without ASP.NET Core; a thin queue-status surface is kept for backward compatibility.

8. **TensorSharp.Cli** is the console/application layer for local prompts, multimodal experiments, prompt inspection, JSONL batch workflows, the interactive REPL, and the built-in prefill / decode benchmarks.

9. **TensorSharp.Knowledge** is the independent source/index layer. **AgentHost**
   adds scoped tools and citation/evidence handling; **Chat** wires model-backed
   extraction, embeddings, reranking and platform OCR. **Server** exposes HTTP
   management and inference extensions, while **TensorAgent** provides folder and
   saved-chat imports, previews and per-chat collection selection. These knowledge
   additions describe source after `v2026.10.10`; a packable project does not by
   itself establish availability in a published package. See the
   [knowledge guide](docs/knowledge-system.md) for the exact host contracts.

### Adding a model, a modality, or a chat format

Everything an architecture needs to declare about itself lives in three tables,
so adding a family touches its own directory plus one line per table -- and
nothing else in the loader, planner, CLI or server.

**1. The architecture plug-in.** Write `Models/<Family>/<Family>Architecture.cs`
next to the model:

```csharp
internal static class MyFamilyArchitecture
{
    public static ModelArchitectureDescriptor Descriptor { get; } = new()
    {
        Id = "myfamily",
        DisplayName = "My Family",
        Aliases = new[] { "myfamily", "myfamily_moe" },   // general.architecture values
        Factory = c => new MyFamilyModel(c.GgufPath, c.Backend, c.TpDegree, c.TpGroup),
        // Optional, all defaulted:
        //   MultiGpu / MultiGpuLimitation   how it uses more than one GPU, and why not
        //   ProjectorFileHints              mmproj companion names to auto-discover
        //   DetectFromTensors               for GGUFs that declare no architecture
        //   RecognizeRelabelledFile         claim a file a converter labelled with a generic architecture
        //                                   (needs RelabelledFileDescription for the refusal message)
        //   ApplyNativeTunables             process-wide ggml switches to set before load
    };
}
```

Then add one line to `Architecture/BuiltInArchitectures.cs`. `ModelBase.Create`
resolves through `ModelArchitectureRegistry`; there is no switch to extend, and
`ModelArchitectureDescriptor.Validate()` refuses a descriptor that declares a
degraded multi-GPU mode without saying why.

**2. Modalities are capability interfaces, not type tests.** A model that can see
implements `IVisionCapableModel` (load the tower, receive an embedding span) and
`IMultimodalPromptExpander` (expand its own placeholders). Audio adds
`IAudioCapableModel` / `IAudioEncoderLoader`; per-axis rotary positions add
`IMRoPEPositionSink`. `ModelMultimodalInjector` owns everything generic --
per-request buckets, span bookkeeping, prefix clamping, trimming, slicing -- and
never names a model type. The CLI, the interactive REPL and the server all drive
that one injector, so a modality wired once works everywhere.

**3. The chat format is a `ChatProtocol`.** Prompt framing, whether to bypass the
GGUF's Jinja template, media placeholder tokens, the output parser, whether that
parser is mandatory, where a structured-output grammar may arm, the KV-cache
generation suffix, and video-frame capping are ONE entry in
`ChatProtocolRegistry`. These used to be roughly two dozen separate
architecture-name comparisons across `ChatTemplate`, `OutputParser`,
`KVCachePromptRenderer` and the server; forgetting one of them failed quietly
(an unparsed reply streams its own reasoning tags to the client; a missing media
placeholder discards the image; a missing generation suffix drops multi-turn
prefix reuse to zero while still answering correctly).

Runtime routing is unchanged and still capability-driven:
`ExecutionCapabilities.FromModel` reads `IBatchedPagedModel`,
`ISpeculativeTarget` and friends once per step. None of the three tables above is
consulted on a per-token path.

### Performance Optimizations

The list below is the cross-architecture summary; each per-model card under
[`docs/models/`](docs/models/README.md) walks through the same kernels in
context, with the exact GGML graph dispatched and the conditions under which
the fused path engages.

- **Fused GPU decode** (Gemma 4): all transformer layers are executed in a single GGML compute graph dispatch on Metal, reducing CPU-GPU round-trips from hundreds per token to one. This achieves ~2.6x speedup over per-operation dispatch.
- **Fused GPU prefill** (Gemma 4): for dense (non-MoE, non-shared, non-PLE/multimodal) layers, `Gemma4LayerPrefill` runs the entire transformer block (RMSNorm + QKV + QK-norm + RoPE + attention + output projection + post-attn norm + GeGLU FFN + post-FFN norm + residual + layer scalar) as a single GGML graph dispatch per layer during prefill, extending the fused approach from decode to multi-token prefill.
- **Chunked prefill** (Gemma 4): long prompts are split into bounded chunks (2x sliding window, max 2048 tokens) to avoid O(n^2) attention score tensors for SWA layers. Chunking is applied automatically when text-only (no multimodal embeddings) and keeps each chunk within the SWA window budget.
- **Fused Qwen 3.5/3.6-family attention layer decode**: a single GGML graph performs RMSNorm + fused QKV + Q/gate deinterleave + per-head QK norm + RoPE + KV cache append + flash attention + sigmoid-gated mix + output projection + residual add for each FullAttention layer. Replaces ~2 standalone GGML calls and ~6 small CPU/GPU sync points per attention layer, at every cached sequence length.
- **Fused prefill attention** (Qwen 3.5/3.6-family): `FusedPrefillAttention` combines Q*K^T, causal mask, softmax, and *V into a single GGML graph dispatch during multi-token prefill, eliminating ~5 separate C#-to-GGML round-trips per attention layer. Handles both initial prefill and continuation with existing KV cache entries.
- **Whole-model Metal prefill and decode** (Qwen 3.5/3.6-family): supported dense single-device models execute all attention and GatedDeltaNet layers, final RMSNorm, and the LM head in one GGML graph. Prefill uses the fused multi-token verify graph; decode retains a per-sequence graph, reads quantized token embeddings directly, moves Metal KV-copy views within a 64-token attention bucket, and overlaps graph submission with logits readback.
- **In-place Metal GatedDeltaNet state** (Qwen 3.5/3.6-family): single-token decode aliases each recurrent layer's fused GDN result with its state input, removing 48 state-copy dispatches and about 302 MB of state read/write traffic per token on the 64-layer Qwen 3.6-27B layout.
- **Fused output-projection + FFN** (Qwen 3.5/3.6-family): for both FullAttention and GatedDeltaNet layers with dense FFN, `FusedOutProjFFN` merges the output projection, residual add, post-attention RMSNorm, and the full SwiGLU FFN (gate_up matmul + SiLU + down matmul + residual) into a single GGML graph dispatch, reducing two GPU round-trips to one per layer.
- **Fused output-projection + norm + router** (Qwen 3.5/3.6-family MoE): `FusedOutProjNormRouter` merges the GatedDeltaNet output projection, residual add, post-attention RMSNorm, and MoE router projection into one dispatch. The pre-computed router logits are then consumed directly by the batched MoE kernel, eliminating a separate router dispatch per MoE layer.
- **Vision tower as one graph program** (Qwen 3.5/3.6/3.8, Qwen3-VL, the Qwen-Image-2.1 conditioner): `QwenVLVisionTower` runs the patch embedding, every block, the merger and Qwen3-VL's DeepStack taps as one `NetworkGraph` program on every executor (GGML, MLX, direct CUDA, managed CPU). On `ggml_cuda` its linears lower to TensorSharp's `tsg_linear_f16` (F16 operands, F32 accumulation, bias / tanh GELU / residual in the epilogue) and its attention to the tensor-core vision attention kernel.
- **Fused weight projections**: same-type Q/K/V projections are fused into a single QKV matmul; mixed-type importance-matrix/UD quant projections remain separate to avoid multi-gigabyte FP32 expansion. Gate and up projections are fused into a single gate_up matmul.
- **Native quantized compute**: quantized weights (Q4_K_M, Q6_K, Q8_0, IQ2_XXS, MXFP4, NVFP4, etc.) are used directly in matmul without expanding to FP32, saving memory and bandwidth. A batched `AddmmQuantBatch` kernel handles multiple sub-weight matmuls against a single quantized blob in one dispatch.
- **Direct CUDA kernels**: the `cuda` backend accelerates fill/copy, unary ops, activation fusions, RMSNorm, softmax, index select, causal masking, RoPE/RoPEEx, cuBLAS GEMM, and supported quantized matmul/get-rows while safely falling back for incomplete op coverage.
- **Batched GPU MoE**: `MoEExpertsSwiGLUResidual` (Qwen 3.5/3.6-family) collapses all selected experts -- and the optional shared expert and the residual add -- into a single GGML graph dispatch per MoE layer. Nemotron-H runs its routed experts as `ggml_mul_mat_id` products inside each step's graph on the shared decoder runtime.
- **Whole-forward step graphs** (the shared decoder runtime: Gemma 4, GPT OSS, Qwen 3.5/3.6, Nemotron-H, Mistral 3 and the other `StandardDecoderModel` families): an entire step — every layer, the MoE router and experts, the final norm, and the LM head — is one graph program, which the GGML graph builder submits as ONE GGML graph rather than one dispatch per layer. A decode step writes K/V by index (`set_rows`) and attends to a window padded to a bucket under a mask, so every token of a bucket has the same graph signature and replays the cached graph, which is what lets ggml-cuda capture it as a CUDA graph (see [docs/design/unified-execution.md](docs/design/unified-execution.md)). Padded attention windows must be zeroed, not left uninitialized — stale VRAM read as F16 produces NaNs that survive a `-inf` mask.
- **GLM 5.x whole-model executor**: `glm-dsa` follows the same shape. The native ggml executor (`ggml_ops_glm_dsa.cpp`) loads the split GGUF itself (six shards for GLM-5.2, seven for GLM-5.3's UD-Q2_K_XL) and owns the MLA cache (one 576-wide row per token per layer, the per-head K/V decompression folded into the query and the output) plus the DSA lightning-indexer cache, which only 21 of the 78 layers refresh. It either layer-splits across the visible GPUs or, under `--tp N`, runs every layer on every rank: attention heads column/row-parallel, and the routed experts split row-wise *inside* each expert, because `ggml_mul_mat_id` needs a token's selected expert ids to stay distinct. Concurrency is native sequence slots rather than paged KV, with a default-on batched fused decode over them (`TS_BATCHED_FUSED_DECODE=0` disables it). `TensorSharp.Models/Models/GlmDsa/` holds the managed per-op reference the native path is checked against. The trailing NextN block (`blk.78`) drives [MTP speculative decoding](docs/models/glm.md#nextn--mtp-speculative-decoding) under `--spec`: the trunk graph gains an `h_nextn` output, a second graph runs the draft block, and the block is only loaded when speculation was requested because it is a whole extra decoder layer competing with the KV cache for VRAM. GLM-5.3-Flash (`glm5next`) is not on this executor: it runs on the shared decoder runtime (`Glm5NextRuntimeModel`, `TensorSharp.Models/Models/GlmDsa/Runtime/`). Its previous engine (the Flash code of this executor and of the managed path, and a direct-CUDA engine) was deleted in stage S11 (2026-12-17), and the executor refuses a `glm5next` GGUF.
- **DeepSeek V4.1 on the shared decoder runtime**: `deepseek41` runs as `DeepSeek41RuntimeModel`, one graph program per step on every executor (GGML backends, MLX, the CUDA graph executor and the managed one), with the shared slots, unified step, radix prefix cache, layer split, tensor parallelism, hybrid and multi-node placement. Its family code declares hyper-connections, the compressors and their state rings, the lightning indexer and candidate filter, the trained cache quantization (`QuantRound`), Engram and YOCO (as the runtime's row replay); TensorSharp-owned graph nodes (`ggml_ops_dsv4_fused.cu`) give `ggml_cuda` exact F32 attention and row-invariant products without changing ggml. The native whole-model ggml executor, the direct-CUDA engine and the pure-C# executor it used to run on were removed in stage S11 (design record: `docs/design/deepseek-unified.md`).
- **DSpark block speculative decoding** (DeepSeek V4.1, every backend): a separate drafter GGUF (`--draft-model`: a `deepseek41-dspark` file or the 1017 `dflash` export) proposes a whole block of tokens per step and the trunk verifies the block in one batched forward. The drafter runs as the shared block drafter whose stages are the target family's own blocks (`StandardDecoderModel.FamilyBlockDraft.cs`), on the head's stage.
- **GEMM-based vision patch embedding** (Qwen 3.5/3.6-family): the patch embedding step is reformulated as parallel im2col + matrix multiplication, replacing a single-threaded scalar quintuple-nested loop with a GPU-accelerated matmul.
- **Parallelized Q/gate deinterleave** (Qwen 3.5/3.6-family): the Q + sigmoid-gate deinterleave in FullAttention prefill is parallelized across tokens, scaling linearly with CPU core count for long prompts.
- **Optimized pure C# CPU path**: managed GEMM fast paths and contiguous float32 kernels accelerate decode, softmax, RMSNorm, RoPE, fused activations, and other hot paths while keeping quantized GGUF weights compressed during CPU loading.
- **Circular KV cache**: sliding-window attention layers use a fixed-size circular buffer, bounding memory usage regardless of sequence length.
- **KV-cache prefix reuse**: multi-turn conversations reuse the longest matching token prefix across turns. Truncation is automatically backed off by the sliding-window size for SWA models so the suffix can rebuild the SWA context.
- **Paged KV cache & radix prefix cache**: the continuous-batching engine partitions KV into fixed-size blocks and, by default, reuses prompt prefixes across concurrent and sequential requests through a radix tree; `--no-prefix-cache` / `TS_SCHED_PREFIX_CACHE=0` disables reuse. DiffusionGemma and the media models do not take part. Models that have not implemented `IBatchedPagedModel` still use the engine's isolated per-sequence KV-swap fallback.
- **Native paged-attention kernel**: `TSGgml_PagedAttentionForward` does a C++ gather of K/V from the paged buffer, builds a small GGML graph per sequence, and dispatches `ggml_flash_attn_ext` — the same fused GPU flash-attention kernel (Metal/CUDA/Vulkan) the single-sequence path uses. On Ministral-3-14B long-context (4×~800 tokens) it is **~21 % faster than the per-sequence GGML path**.
- **Batched / paged forward passes**: the shared decoder runtime's Qwen families (Qwen 3.5/3.6/3.8, Qwen 3.8 Flash Next), Nemotron-H and GPT OSS run every running request's rows in one forward over per-request slots (K/V, with sliding-window rings for GPT OSS, plus GatedDeltaNet or Mamba-2 state). Mistral 3, Gemma 4 and Hunyuan Dense pack N sequences into a single `ForwardBatch` call with one batched linear-projection matmul per layer, paged K/V scatter via `slotMapping`, and per-sequence attention via the native kernel. Gemma 4 batched path reaches **1.5×** legacy throughput at batch=8 short prompts and **1.6×** at 4×800-token prompts; on the server, 8 concurrent Nemotron 3.5 Lightning prompts finish in 2.4 s on the runtime against 33.3 s on the removed legacy Nemotron-H model (one A40). See [docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md).
- **MTP / NextN speculative decoding**: solo sequences can run a multi-token-prediction draft head (Qwen 3.6 and Qwen 3.8-27B embedded NextN block; GLM 5.2 and GLM-5.3 embedded NextN block - only without `--tp`, since neither ships its own head and the draft block borrows the column-parallel trunk LM head; Gemma 4 separate `gemma4-assistant` draft GGUF; Qwen 3.8 Flash Next shared MTP head GGUF via `--draft-model`, on every backend it loads on; the Nemotron 3.5 MTP head, the trunk's NextN block or an MTP GGUF via `--draft-model`). The draft proposes up to `--spec-draft` tokens and the trunk verifies them in one batched forward, with the request's own sampler driving both, so decode is accelerated without changing the output. On ggml backends, fused single-graph multi-token-verify and draft-step kernels (`NativeGemma4ModelVerify` / `TryFusedMoEModelVerify` / `NativeGemma4DraftStep`) amortize the verify, and the shared runtime verifies a Qwen window in one graph; the Gemma 4 path also adds gallocr verify scratch and a dense fast-rollback that avoids re-running the kept prefix on partial acceptance. The pure-C# `cuda` backend runs a fully GPU-resident per-op verify/draft (donor-cache attention, GQA decode kernel, GPU RoPE) so the verify layer loop issues zero host-sync stalls. Off by default; enable it with `--spec`, or with `--draft-model` for a drafter that ships as its own GGUF (the Gemma 4 assistant or the Qwen 3.8 Flash Next MTP head) — naming the file enables speculation by itself.
- **DiffusionGemma prompt-KV caching and fused denoising**: on GPU backends, the prompt side of `[prompt | canvas]` is prefetched once per block and reused across denoising steps; GGML backends default to fused whole-model diffusion decode plus a fused lm-head tail. Concurrent DiffusionGemma chat requests from every protocol are batched at block boundaries through `DiffusionBatchScheduler`; the Web UI also streams the denoising previews.
- **Kernel warmup**: both CLI and Server run a tiny forward pass at startup to pre-compile GPU kernels (Metal pipeline states, CUDA JIT) and warm the memory pool, avoiding cold-start latency on the first real inference request.
- **Prefill caching** (Gemma 4): per-forward-pass SWA mask cache, NeoX RoPE cos/sin lookup table cache across global layers, and RoPE position tensor cache across layers eliminate redundant recomputation during prefill.
- **In-place QK RMSNorm** (Qwen 3.5/3.6-family): per-head QK normalization is performed in-place using a `View`, avoiding one tensor allocation and copy per Q/K per layer.

### Memory Optimizations

- **Zero-copy file-mapped quantized weights** (direct CUDA, GGML CUDA, GGML Metal, GGML CPU): the GGUF model file is memory-mapped and quantized tensors are bound directly into native ops via host-pointer buffers. This removes the per-tensor copy from disk into a freshly-allocated native heap buffer that previously roughly doubled the resident set on Apple Silicon for large quantized models. For example, `Qwen3.5-35B-A3B-IQ2_XXS` (~10 GB GGUF) now runs with ~7 GB peak working memory under Metal instead of ~17 GB. The OS keeps the mapped file in its page cache and pages it out under memory pressure without any inference penalty on Apple Silicon (unified memory).
- **Best-fit memory pool**: the GGML host allocator uses a best-fit search across pooled blocks instead of first-fit, which avoids handing out a large scratch block to satisfy a tiny intermediate-tensor request and keeps the working-set tightly bounded across long-running inference.
- **Bounded pool retention**: the integrated-GPU / CPU memory pool now caps individual retained blocks at 64 MB and the total pool at 32 blocks. Combined with mmap-backed weights, this keeps short-lived intermediate tensors recycled fast while bounding the peak resident set.
- **Memory-efficient model loading**: large tensors are streamed directly to native memory without intermediate managed allocations. F32 weights and norms still load on demand; quantized weights are mmap-backed when supported by the backend.
- **Paged KV block pool**: on the serving path, paged KV blocks live in a per-engine `BlockPool`; the radix prefix cache evicts cached prefix blocks under its byte budget.

## Testing

### Unit tests (xUnit)

`InferenceWeb.Tests` exercises in-process behavior that doesn't require a running server: managed quantized ops, direct CUDA backend kernels when a CUDA device is available, MLX backend kernels when MLX is available, paged KV cache scheduling (`ContinuousBatchSchedulerTests`), batched executor correctness (`BatchedExecutorTests`), per-model batched-forward correctness against the legacy path (`Qwen35BatchedCorrectnessTests`, `Mistral3BatchedForwardTests`, `Gemma4BatchedForwardTests`, `GptOssRuntimeTests`, `NemotronBatchedCorrectnessTests`), MTP / NextN speculative-decoding correctness and opt-in end-to-end probes (`SpeculativeExecutionTests`, `Qwen36SpeculativeTests`, `Gemma4SpeculativeTests`), DiffusionGemma denoising / prompt-KV / batched-generation probes (`DiffusionGemmaTests`), per-model batched perf microbenchmarks (`*BatchedPerfBench.cs`), prefill chunking, KV cache policies, KV-cache prompt rendering / multi-turn integration, chat-session and session-manager isolation, model service history plumbing, request-logging middleware and file-logger provider, image preprocessing, media helpers, structured-output validation, text-upload helpers, model-service upload logging, web UI chat policy, model context length parsing, backend catalog resolution, the server CLI options builder (`ServerOptionsBuilderTests`), Agent Skills — `SKILL.md` frontmatter parsing with its warning cases (`SkillManifestParserTests`) and registry discovery, precedence, ZIP install guards and path containment (`SkillRegistryTests`) — and sub-agent delegation — tool schemas, limits, host wiring and progress snapshots (`MultiAgentTests`, `MultiAgentHostTests`, `MultiAgentToolSchemaTests`, `MultiAgentProgressTests`, `MultiAgentClientTests`).

```bash
dotnet test InferenceWeb.Tests/InferenceWeb.Tests.csproj
```

TensorAgent's shared app host has its own project, `TensorAgent/tests/TensorAgent.Tests` (see [TensorAgent/README.md](TensorAgent/README.md)), which is part of `TensorSharp.slnx`; PR CI does not run it, although `InferenceWeb.Tests` does check the app's project, plist, entitlement and native-export manifests (`TensorAgentMauiProjectTests`) and how the solution build builds the app (`TensorAgentSolutionBuildTests`).

#### Knowledge validation

The portable core, protocol/agent integration and app-host workflows have separate
test projects. Run from the repository root:

```bash
dotnet test TensorSharp.Knowledge.Tests/TensorSharp.Knowledge.Tests.csproj -c Release
dotnet test InferenceWeb.Tests/InferenceWeb.Tests.csproj -c Release --filter 'FullyQualifiedName~Knowledge'
dotnet test TensorAgent/tests/TensorAgent.Tests/TensorAgent.Tests.csproj -c Release --filter 'FullyQualifiedName~Knowledge'
```

For real-host protocol, media, answer-quality and PDF OCR checks, follow the
[knowledge validation guide](eng/validation/knowledge/README.md). Use an isolated
test deployment and a dedicated data root under ignored `artifacts/` or
`docs/validation/`. Copy a library into that root before starting the host; never
point mutating probes at the live application's library. Reports, raw transcripts,
screenshots and generated source snapshots stay ignored. Reusable tools belong
in `eng/`; required fixtures belong in the relevant test project, including
`InferenceWeb.Tests/Fixtures/Knowledge` and `TensorSharp.Knowledge.Tests/Fixtures`.

Record the model/backend, OCR provider, selected protocols and actual checks run;
unavailable models, devices or OCR providers are skipped/unavailable coverage.
Native bridge changes must be checked against unchanged upstream ggml with its
revision recorded. Citation identity checks alone do not establish answer quality.
The [knowledge benchmark](eng/validation/KnowledgeBench/README.md) separates
lexical and real embedding runs and documents its fixture and performance limits.

#### Test lanes

Tests are tagged on two axes. The base taxonomy is described in `InferenceWeb.Tests/TestAssemblyConfig.cs`; `Video` and `NativeTestHooks` come from the gated attributes, and some suites add their own `Category` values. `Category=Bench` marks the timing/throughput benchmark classes with a plain `[Trait]`; the prefix-cache suites carry `Category=PrefixCacheUnit`, `PrefixCacheModel` or `PrefixCacheProperty` (the radix-tree property harness below) instead. `Requires=Cuda|Mlx|Models|Video|NativeTestHooks|GgmlCpu|GgmlMetal|GgmlCuda|GgmlVulkan` marks what a test needs from the environment (`Models` = real GGUF weights via the test model directory; `Video` = an OpenCV build that can encode video; `NativeTestHooks` = a native library built with test hooks, for the GLM snapshot-boundary theories). Environment-gated tests are written with the gated attributes from `InferenceWeb.Tests/GatedFacts.cs` — `[CudaFact]`/`[CudaTheory]`, `[MlxFact]`/`[MlxTheory]`, `[VideoFact]`/`[VideoTheory]`, `[ModelFact("ENV_VAR", "gguf-substring")]`/`[ModelTheory(...)]` — which apply the matching `Requires` trait automatically and skip visibly when the prerequisite is missing. A test that constructs a fixed GGML backend without needing weights uses `[GgmlFact(BackendType.GgmlCpu)]`/`[GgmlTheory(...)]` (trait `Requires=GgmlCpu` and so on): the native bridge allows one GGML backend per process, so it skips visibly unless `TS_TEST_GGML_BACKEND` pins that backend. Calling `CudaBackend.IsAvailable()`/`MlxBackend.IsAvailable()` directly from a test is a build error (`BannedSymbols.txt`): use the attribute instead. Untagged `[Fact]`/`[Theory]` tests are self-contained correctness tests that run anywhere. An unfiltered `dotnet test` runs everything; `--filter` selects a lane:

```bash
# Inner loop while editing: environment-independent correctness tests, runs anywhere in seconds.
# This is also the lane PR CI runs (.github/workflows/pr-unit-tests.yml).
dotnet test InferenceWeb.Tests/InferenceWeb.Tests.csproj --filter "Category!=Bench&Requires!=Cuda&Requires!=Mlx&Requires!=Models"

# Full correctness (pre-push on a box with a GPU and model files): everything except benchmarks.
dotnet test InferenceWeb.Tests/InferenceWeb.Tests.csproj --filter "Category!=Bench"

# Benchmarks only, run deliberately on quiet hardware — their assertions are timing-sensitive.
dotnet test InferenceWeb.Tests/InferenceWeb.Tests.csproj --filter "Category=Bench"
```

Gated tests report as **Skipped** when their prerequisite is missing (a skipped `[Theory]` counts once, not per data row), so a green run on a bare box reads "N passed, M skipped" rather than silently passing tests that never executed. A few classes with compound prerequisites (multiple env vars, per-method model choice) still gate inside the test body and keep explicit `[Trait("Requires", ...)]` lines.

Tests that spread a ggml_cuda model over several devices (a tensor-parallel group or layer-split stages) declare how many (`[GgmlFact(BackendType.GgmlCuda, Devices = N)]`, `[GgmlTheory(..., Devices = N)]`, `[GgmlDevicesInlineData]`) and skip unless ggml-cuda addresses that many devices. That count follows ggml's `GGML_CUDA_DEVICES=N`, which deals N devices out over the visible GPUs in turn, so a box with fewer GPUs still runs them: `GGML_CUDA_DEVICES=4 TS_TEST_GGML_BACKEND=cuda dotnet test InferenceWeb.Tests/InferenceWeb.Tests.csproj --filter "Category!=Bench"` runs the four-device tests on two GPUs, and with `CUDA_VISIBLE_DEVICES=0` on one. TensorSharp's own CUDA code takes a ggml device index to its GPU through `tsg_cuda_ordinal` (`TensorSharp.GGML.Native/tsg_cuda_device.cuh`; `GgmlCudaDeviceOrdinalSourceTests` fails a `cudaSetDevice` given a ggml index), and devices that share a GPU hand stage rows over within it and run their tensor-parallel exchanges without NCCL or peer access. Such a run checks placement and numerics, not multi-GPU speed. Direct CUDA's multi-GPU tests (`[MultiCudaFact]`, `[MultiCudaTheory]`) count physical GPUs and still need them.

PR CI (`.github/workflows/pr-unit-tests.yml`) runs the first lane on GitHub-hosted x64 (`ubuntu-latest`) and ARM64 (`ubuntu-24.04-arm`) runners, on pull requests and pushes to `main`. It forces the GPU native builds off (`TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=OFF`, `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=OFF`, `TENSORSHARP_CUDNN=OFF`), pins `TS_TEST_GGML_BACKEND=cpu`, and first runs the GPU-free GB10 container-contract check `eng/tests/gb10-container.py`. It downloads no models and needs no GPU. The x64 job pins the AVX2 path on every run, whichever runner CPU GitHub assigns (see "Rounding by row count" below). A job of its own tests the scripts of the Web UI's and TensorAgent's pages, `node --test $(git ls-files '*.test.mjs')`, in seconds and without a browser.

The CUDA code has a workflow of its own, `.github/workflows/cuda-native-build.yml`. It runs once a day, and on pull requests that change the native CUDA code or the scripts that fetch what it builds with. On Linux and Windows it builds the native library and the C# backend's kernels from ggml's newest release, with the CUDA toolkit and the build scripts of the release workflow: on x64 for the oldest and the newest GPU generation of the release packages, on ARM64 for GB10. Then it loads the library (Linux) and, on x64, runs the release's check of the Blackwell machine code. On Linux x64 it also checks that Windows gets the same CUDA code (`eng/validation/cuda-windows-templates.py`): nvcc reads templates in another way there, and a branch of an `if constexpr` that is not taken, has no braces and ends in one (a loop with a body, a `switch`) takes the next statement with it, so give such a branch braces. The workflow uses no GPU, so it says nothing about results: those are for the GPU lanes above. To try another ggml, start it by hand with a tag, branch or commit as `ggml_ref`.

#### MLX expert-stack retirement

The [MLX lifetime validation guide](eng/validation/mlx-expert-stack-lifecycle.md)
covers models sharing a retained `BackendSession` and models on sessions of
their own. Managed ownership regressions run in the regular PR lane. Native
validation requires real Apple Silicon with MLX and five passing tests: a Gemma
MoE conversation that continues across peer unloads, distinct live stacks at a
reused host address, lazy IQ4_NL stack retirement, a conversation that continues
while another model's own session retires, and the device's last session
allocator clearing its resident weights. The guide records the commit, working
tree, platform, dependency pin, logs and TRX in a fresh evidence directory. Its
TRX verifier rejects missing, skipped, duplicate or failed tests; a green Linux
run is not MLX hardware evidence.

#### Rounding by row count

Some tests run one computation in steps of different row counts and compare the results: a prompt in pieces against the whole prompt, a continued prompt against a fresh one, a lane beside others against the same lane alone. Those rows go through different kernels. No CPU executor gives a row the same bits whatever the rows beside it:

- **Managed GEMM** (`CpuSgemm`): a product of up to `CpuSgemm.SkinnyMaxM` (4) rows takes the unpacked skinny path. It sums in another order than the packed tile or narrow dot path of a wider product, with the AVX-512, AVX2 and portable kernels alike.
- **Managed attention on ARM64**: a step of up to `ManagedGraphExecutor.HostWindowRows` (16) query rows runs each row through the decode kernel. A wider step goes through the tiled `HostFlashAttention`.
- **ggml-cpu**: an F32 product of several rows takes llamafile's tinyBLAS (2 or more rows on x86, 4 or more on ARM NEON); a narrower one takes `ggml_vec_dot`. Even two wide steps can round apart: a 23-row piece of the dense Gemma 4 fixture does. A BF16 product of 2 or more rows takes tinyBLAS on x86 as well (one row takes `ggml_vec_dot_bf16`); on ARM64 TensorSharp computes BF16 products itself (`ggml_ops_cpu_products.cpp`), a row at a time (on Apple through Accelerate's sgemm from 64 rows). On x86 a K-quant or i-quant product (Q2_K to Q6_K, IQ1_S, IQ1_M, the IQ2 and IQ3 types, IQ4_XS) of 8 or more rows takes ggml-cpu's tiled kernel (`ggml-cpu/tiled`) and a narrower one `ggml_vec_dot`; in the experts' product (MUL_MAT_ID) the rows are each expert's, the routes it is given, so a token's routes round apart when more tokens pick its experts.
- **GPUs**: ggml_cuda's quantized products pick MMQ or MMVQ by row count, and its F32 products of many rows run on the TF32 tensor cores. ggml-metal's products of more than 8 rows take its half-precision tiles.

Which of these a step meets depends on the host's ISA. An AVX-512 host can round a split equal that an AVX2 or ARM64 host rounds apart. Synthetic fixtures with quantized weights amplify such a difference, because the managed quantized products quantize activations to 8 bits and a one-ulp change can move a code by a whole step: the Gemma 4 fixtures part by up to 4.9e-3 relL2 across a row-count switch. The PR lane's CPU jobs failed run after run on tests that held such comparisons to what an AVX-512 developer host gave (1e-5, 1e-4), while GitHub assigns the x64 job runners with and without AVX-512, and the ARM64 runner takes none of the x64 kernels.

Rules for these tests (`InferenceWeb.Tests/RowCountRounding.cs`):

1. **Bits only where every CI ISA has shown them.** On any CPU executor, a computation repeated with the same steps qualifies (a second run after a reset, a lane beside copies of itself). Across step shapes, steps of at least `RowCountRounding.ManagedWideRows` (17) rows on the managed backend are necessary but not sufficient. They gave the Gemma 4 runtime's prompt pieces the whole prompt's bits on x64 and on the ARM64 runner, but a 32-row DiffusionGemma continuation still rounds 3.7e-3 apart from the fresh prompt on ARM64, where x64 gives its bits.
2. **A measured noise bound across a row-count switch.** Hold rows to the fixture's measured row-count noise (`RowCountRounding.GemmaFixtureNoise`, 1e-2, for the Gemma 4 family's fixtures), set well below what a real fault moves them (a cache row lost or written twice: 3.2e-2 to 6.9e-2), and hold a clear top token to the reference's.
3. **Measure every bound under every profile before relying on it.** `eng/cpu-lane-isa.sh` runs the lane (or a part of it, with `--filter`) as the AVX-512 (`native`), AVX2 (`avx2`) and portable 128-bit (`portable`, ARM64's managed paths) hosts would, with logs under `artifacts/cpu-lane-isa/`. The ARM64-only kernels run only on an ARM64 host or in the ARM64 CI job. The same goes for a bound between two executors: GPT-OSS's mixed-type fixture parts ggml-cpu from the managed backend by 1.3e-2 at most on x64 but by 2.7e-2 on the ARM64 runner and under `portable`.

The x64 CI job pins the AVX2 path on every run: `TS_CPU_DISABLE_AVX512=1` and `DOTNET_EnableAVX512=0` for the managed kernels and the JIT, and ggml-cpu compiled for the x86-64-v3 baseline the release packages ship (`TENSORSHARP_GGML_NATIVE_PORTABLE_CPU=ON`), with no change to ggml's sources. Its result therefore no longer depends on which runner it gets. `eng/cpu-lane-isa.sh --ggml-baseline avx2` reproduces it on any x64 Linux host; the native library stays on the baseline until the next build without that option. .NET 11 ignores `DOTNET_EnableAVX512F`; the switch is `DOTNET_EnableAVX512=0`.

The radix prefix-cache tree harness (`InferenceWeb.Tests/PrefixCache/TreeTraceHarnessTests.cs`, trait `Category=PrefixCacheProperty`) runs 1,000 seeded traces by default and is part of the portable lane. Three test-only variables control it: `PREFIX_CACHE_TREE_SEEDS=20000` runs the full 20,000-seed run, `PREFIX_CACHE_TREE_SEED_START=<n>` offsets the seed range, and `PREFIX_CACHE_SEED=<n>` replays one seed that failed. The tree's latency and allocation gates live in [`benchmarks/RadixTreeBench`](benchmarks/RadixTreeBench/README.md), which needs no model.

### Server integration tests

Integration tests for the server are in `TensorSharp.Server.Host/testdata/`. They cover all three API styles (Web UI SSE, Ollama, OpenAI), multi-turn conversations, thinking mode, tool calling, structured outputs, queue-status compatibility, concurrent requests, and abort support. Architecture-specific features (thinking, tool calling) are auto-detected and skipped when the active model does not support them.

```bash
# Start the server (dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ...), then run:
python3 TensorSharp.Server.Host/testdata/test_multiturn.py
# or
bash TensorSharp.Server.Host/testdata/test_multiturn.sh
```

See [TensorSharp.Server.Host/testdata/README.md](TensorSharp.Server.Host/testdata/README.md) for the full test matrix.

### Native regression tests (CTest)

The C++ tests under `TensorSharp.GGML.Native/tests/` are built only when `TENSORSHARP_GGML_NATIVE_BUILD_TESTS=ON` (default `OFF`): pass `--tests` to `build-linux.sh` or `build-windows.ps1` (both also read the environment variable). `build-macos.sh` builds only the library, so on macOS configure CMake yourself with `-DTENSORSHARP_GGML_NATIVE_BUILD_TESTS=ON`. Run the tests with `ctest --test-dir <build-directory> -R <name> --output-on-failure`. Tests registered with a skip return code (the Qwen-Image-2.1 set among them) report a missing device as skipped, not passed.

Examples: `flash-attn-unsupported-shape-fallback` (above), and the Qwen-Image-2.1 VAE set — `qwen-image21-vae-shortcuts-{cpu,cuda}`, `qwen-image21-vae-f32-convolution-metal[-no-mps]` (which run the shortcut fixtures on Metal too) and, on a cuDNN-enabled Windows build, `qwen-image21-vae-{missing,cuda12}-cudnn-cuda`. Each GPU variant is registered only when that backend is enabled in the build. The Qwen-Image-2.1 transformer has no CTest of its own any more: the `qwen-image21-whole-graph-{cpu,metal,vulkan,cuda}` tests went with the native whole-graph forward when the model moved onto the diffusion runtime, whose programs `InferenceWeb.Tests/QwenImage21DenoiserTests.cs` checks against that graph's frozen outputs. See [TensorSharp.GGML.Native/tests/qwen_image21_tests.md](TensorSharp.GGML.Native/tests/qwen_image21_tests.md); these are numerical regressions, not image-quality or speed checks.

### Inference matrix runner

`TensorSharp.TestMatrix` is the broader CLI-driven harness for long-running model/backend coverage. It discovers GGUF files, filters unavailable backends and unsupported prompt types, runs baseline plus env-var sweep cells, writes one JSON result per cell, emits an aggregate Markdown report, and compares results with per-host baselines when requested.

```bash
dotnet build TensorSharp.TestMatrix/TensorSharp.TestMatrix.csproj -c Release
dotnet run --project TensorSharp.TestMatrix -c Release -- --dry-run
```

See [TensorSharp.TestMatrix/README.md](TensorSharp.TestMatrix/README.md) and [docs/env_var_feature_matrix.md](docs/env_var_feature_matrix.md) for the current runner contract.

### Current model and skill validation entry points

- [LTX 2.5](eng/validation/README-ltx25.md): independent component references, two-stage generation, conditioning, exports, precision and CUDA data-movement checks. Earlier single-pass/incorrect gate oracles do not establish the corrected recipe.
- [MiniMax-H3](eng/validation/README-minimax-h3.md): component oracles, corrected AV sampling, equal-precision before/after measurements and exact-output preservation. Cache state and limited prompt/device coverage constrain performance claims.
- [EmbeddingGemma 2](docs/embeddings.md): six implemented backends, text/media fixtures and batch scheduling/quality probes. Strict numerical failures remain failures; successful smoke runs do not establish equal latency or quality on every backend.
- [Native skill discovery](eng/validation/FindSkillsProbe/README.md): search, immutable inspection, pinned installation, same-request use and real model probes. Installation and static compatibility do not establish end-to-end device support.

### Validation tools and evidence

Two repository rules ([AGENTS.md](AGENTS.md)) govern native and validation work:

- **ggml stays unmodified.** There are no ggml patches and no rewritten fetched files; behavior ggml does not provide is implemented in TensorSharp-owned code (`TensorSharp.GGML.Native`). Native changes are validated against an unchanged upstream checkout, recording the ggml revision, the tests that actually ran and the benchmark limits; skipped or unavailable model/device scenarios do not count as passing.
- **Generated evidence stays out of Git.** Logs, reports and snapshots go to the ignored `docs/validation/` or `artifacts/` directories and are never force-added. Reusable tools live under `eng/` (`eng/tests/`, `eng/validation/`), and fixtures a test needs live in its test project (for example `InferenceWeb.Tests/Fixtures/`).

The Qwen-Image-2.1 tools illustrate the split (their generated records belong in `docs/validation/` or `artifacts/`):

| Tool | What it checks |
|---|---|
| `InferenceWeb.Tests/QwenImage21DenoiserTests.cs` (with `Fixtures/QwenImage21/LegacyGoldens`) | The diffusion transformer's graph programs on the backend `TS_TEST_GGML_BACKEND` pins, against the retired native graph's frozen velocities (bytes on the lane that froze them, 2e-3 relative L2 elsewhere) and, on `cpu`, the retired pure-C# transformer's (1e-4), through the prefix cache and with LoRA plug-ins; no model weights. It replaced the NumPy oracle `eng/tests/qwen-image21-dit.py`, removed with the native graph |
| `eng/tests/qwen-image21-vae-attention.py` | NumPy oracle for the VAE spatial attention |
| `eng/validation/qwen-image21-bench.py` | Runs TensorSharp and stable-diffusion.cpp serially on matched inputs; reports wall time, engine phases, per-step times, peak RSS and output hashes |
| `eng/validation/qwen-image21-ab.py` | A/B of builds or settings in rotated order; an identical PNG SHA-256 shows a bit-exact change |
| `eng/validation/qwen-image21-http.py` | Drives a real `TensorSharp.Server.Host` over HTTP (transport, state reuse, previews, alpha, errors); not a quality or throughput benchmark |
| [`eng/QwenImage21CompanionProbe`](eng/QwenImage21CompanionProbe/README.md) | Compares the Qwen3-VL-8B conditioning from the managed operator chain with the fused native trunk; also the VAE and vision encoder on real weights, transformer timing (`dit`) and `dit-parity`: the whole-sequence graph against the prefix cache's extract and cached graphs, then the transformer sharded over a two-rank loopback group, writing every prediction beside its report (`<report>.d/*.f32`) for byte comparisons between builds |
| [`eng/validation/QwenImage21DenoiserAB`](eng/validation/QwenImage21DenoiserAB/README.md) | Times and compares the transformer's steps on real weights (`--engines runtime,runtime2`; `--out` / `--against` across backends or builds) and whole requests end to end (`--e2e`) |
