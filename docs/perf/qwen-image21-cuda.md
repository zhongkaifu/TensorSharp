# Qwen-Image-2.1 CUDA execution

> **Historical for the transformer.** The diffusion-transformer sections below
> ("Graph and input lifetimes", "Attention and managed preparation", "Projections on
> cuBLAS and attention on cuDNN" and the transformer part of "Validation") describe the
> retired native whole-graph forward (`ggml_ops_qwen_image21.cpp`,
> `TSGgml_QwenImage21Forward[Tp]`), its managed wrapper (`QwenImage21DiT`) and its
> switches. They were removed when Qwen-Image-2.1 moved onto the shared diffusion
> runtime, where the transformer runs as graph programs
> ([Implementation and validation](../models/qwenimage21.md#implementation-and-validation)).
> Their measurements are kept as history. On `ggml_cuda` the runtime reproduces the
> retired graph's routing per program: each program carries the family's wide-token
> profile (`GraphWideTokenProfile`), and the GGML backend lowers it to the routes the
> family registered (`GgmlWideTokenLowering` / `QwenImage21Tuning`, native
> `TSGgml_GraphWideTokenRoutes` in `ggml_ops_graph_builder.cpp`, served by the DiT
> offload in `ggml_ops_dit_offload.cpp`): Q4_K and Q6_K products of 256 rows or more
> on cuBLAS BF16, unmasked attention on cuDNN, BF16 weights on ggml's own products. The runtime keeps two compiled plans a
> device across steps. On an RTX 4000 Ada (CUDA 13.2, sm_89, ggml `d9fe7bff`) its
> whole requests gave the retired pipeline's PNGs byte for byte, in the retired
> pipeline's time or less
> ([Implementation and validation](../models/qwenimage21.md#implementation-and-validation)).
> The A40 measurements below have not been repeated with it. The VAE,
> vision-encoder and conditioning-encoder sections still describe the current code.

The retired implementation kept a complete Qwen-Image-2.1 velocity-prediction
graph alive across denoising steps. This removed repeated graph construction,
allocation planning, weight binding, and mask generation, and supplied stable
tensor and device addresses to unchanged upstream ggml's CUDA graph
implementation.

The same graph-lifetime optimization was enabled by default on Metal. Metal
retained ggml metadata and scratch allocations; CUDA capture and executable
replay discussed below are specific to CUDA.

The implementation was in `ggml_ops_qwen_image21.cpp` (removed). It changed
execution and storage, without skipping denoising steps, transformer layers, or
attention tokens. Floating-point differences between attention kernels still
require numerical and image validation.

## Graph and input lifetimes

This section describes the retired native graph. Each CUDA or Metal device had at
most two retained graphs, allowing positive and negative
CFG layouts to coexist. Each graph owns its ggml context and a dedicated gallocr
allocation. The key includes every weight pointer, type, shape and byte count;
normalization epsilon; token and head dimensions; all segment boundaries and
source offsets; backend identity; and the attention controls below. Host addresses
of dynamic inputs are not keys. Images, text conditioning, timestep embeddings,
and RoPE tables are uploaded from the current caller on every invocation.

The key also records the prefix-cache mode, the cache a graph reads, the
tensor-parallel rank count, and each applied LoRA's factor buffers (its scales
are folded into them), so a graph built for another adapter, or for none, is
never reused. With the default
[prefix KV cache](../models/qwenimage21.md#prefix-kv-cache)
(the retired `TS_QWEN21_PREFIX_CACHE=0` disabled it; the runtime's cache is always
on), a request's first step runs the whole
sequence and stores the text and reference-image prefix in a graph that is built
for that step and freed afterwards; it is never retained. Later steps run only
the target tokens against that stored prefix in the retained cached-step graph.
When the cache is declined or disabled, the full-sequence graph is the retained
one. A CFG run keeps one cache per branch. Under `--tp`, each rank retains its
own graphs; see
[CUDA graphs and tensor parallelism](../models/qwenimage21.md#cuda-graphs-and-tensor-parallelism).

Resident weight bindings are checked against the live weight-cache maps before
reuse. Weights denied a resident-cache allocation remain in that graph's own
allocation. These constant leaves and masks are marked as outputs as well as
inputs: ggml's allocator can recycle an ordinary input after its last consumer,
which would otherwise corrupt constants on the next execution.

Host-weight invalidation retires graphs using that pointer even when no shared
resident copy exists. Global host-cache clearing, reusable-scratch release and
backend shutdown retire all Qwen-Image-2.1 graphs. Native callers must invalidate
immutable weight pointers before changing or freeing their storage.

Before allocating another graph, TensorSharp measures its scratch requirement.
If current free device memory cannot cover it with 512 MiB of headroom, the other
slot is released. Consequently, CFG shapes may rebuild repeatedly on a device
that cannot hold both. Two slots do not guarantee that a model and its scratch
fit the GPU; Windows shared-memory spill and allocation failure remain possible.
Cached streamed weights also consume device memory outside the shared weight-cache
budget. This path does not implement layer streaming or CPU offload.

Upstream ggml performs CUDA capture after compatible graph executions stabilize.
Its CUDA graph map sweeps every five seconds and removes graphs unused for ten
seconds, so recently retired shapes can retain CUDA executable metadata briefly.
TensorSharp's trace confirms its own ggml graph reuse, not that CUDA capture or
replay actually occurred. Establish capture with upstream debug logging or a CUDA
profiler when making capture-specific claims.

## Attention and managed preparation

The runtime's programs keep this section's attention forms (exact image-segment
key lengths without a padding mask, causal text masks, one F16 K/V copy shared by
the segment views on CUDA); the managed preparation it describes belonged to the
retired `QwenImage21DiT`.

Image segments are bidirectional within their existing causal-prefix boundary.
CUDA flash attention can consume their exact KV lengths without padding, so these
segments no longer allocate or upload a quadratic all-valid/padding mask. Text
segments retain their causal masks.

CUDA flash attention already converts F32 K/V to F16 internally. TensorSharp
performs those conversions once per layer and shares the resulting K/V across
segment views, avoiding repeated copies and conversions of overlapping prefixes.
Attention retains F32 accumulation. Unsupported flash shapes still use the explicit
attention path with the original F32 Q/K/V. No quantization or approximate
attention method is added.

The retired `QwenImage21DiT.cs` retained at most two segment/RoPE layouts keyed by
text length, image slots and reference/target geometry. Keys copied caller arrays,
so later array mutation could not return stale layouts. Text-to-image prediction
pinned the existing latent-token array directly; editing assembled reference and
target tokens together.

| Control | Default | Purpose |
| --- | --- | --- |
| `TS_QWEN21_GRAPH_REUSE` | removed (was `1` on CUDA and Metal) | `0` rebuilt the native graph for each prediction. CPU and Vulkan retained transient execution. The runtime keeps its compiled plans. |
| `TS_QWEN21_PAD_MASK` | removed (was `0`) | `1` restored the prior CUDA padded-mask/F32-KV preparation for attention comparisons. |
| `TS_QWEN21_FLASH` | removed (was `1`) | `0` used explicit attention as a numerical reference. |
| `TS_QWEN21_GRAPH_TRACE` | removed (was `0`) | `1` logged graph builds, scratch size and execution counts; it was not CUDA capture instrumentation. |
| `TS_QWEN21_PREFIX_CACHE` | removed (was on) | `0` recomputed the text/reference prefix on every step. The runtime's cache is always on. |
| `TS_GGML_LOG_DEBUG` | `0` | `1` exposes upstream debug messages, including CUDA graph warmup and reset decisions. |
| `GGML_CUDA_DISABLE_GRAPHS` | unset | Upstream presence-based switch to disable CUDA graphs independently of TensorSharp's retained graphs or plans. |

Setting one of the removed `TS_QWEN21_*` controls now stops the CLI and the server
at startup with `<NAME> was removed: <advice> Unset it.`

Use fresh processes for upstream environment controls, which ggml may read only
once. Keep prompts, model quantization, resolution, steps, CFG, seed, sampler and
sigma schedule fixed when comparing modes.

## Projections on cuBLAS and attention on cuDNN

On `ggml_cuda` with an sm_80 or newer GPU, the DiT's wide Q4_K and Q6_K projections
leave ggml's MMQ kernels for the route MiniMax-H3's DiT uses: the weight is expanded
to BF16 per call and multiplied by one cuBLAS GEMM with F32 accumulation
(`tsg_cuda_q4k_gemm.cu`). Where cuDNN is available, the unmasked attentions (the image
segments) run on cuDNN's fused SDPA instead of ggml-cuda's flash-attention kernel; Q may
be the permuted view the graph already has. The graph and its allocation stay ggml's:
`graph_compute_offload` runs these nodes into their own buffers, and a node either
library declines runs on ggml as before. Text segments keep their causal masks and
ggml's kernel.

The retired graph turned these routes on with `TS_QWEN21_CUBLAS_MATMUL`,
`TS_QWEN21_CUBLAS_MIN_ROWS` (256 rows) and `TS_QWEN21_CUDNN_ATTENTION`, all removed.
The runtime's programs get the same routes: each carries the family's wide-token
profile, which the GGML backend lowers to the `GgmlWideTokenRoutes` the family
registered (`QwenImage21Tuning`): 256 rows, Q6_K included, strided queries on cuDNN and
BF16 weights on ggml's products, run through `dit_offload_compute`
(`ggml_ops_dit_offload.cpp`). `--diffusion-products` still selects int8 products there.

Measured with the retired graph on an A100 80 GB (Linux, sm_80 build),
`qwen_image_2.1_Q4_K_M.gguf`, 1344x768, 25 steps, warm server, the same prompt and
seed:

| Build | Cached denoising step | Denoise | Whole picture |
|---|---:|---:|---:|
| MMQ and ggml flash attention (the removed `TS_QWEN21_CUBLAS_MATMUL=0`, `TS_QWEN21_CUDNN_ATTENTION=0`) | 0.99 s | 28.4 s | 31.0 s |
| + Q4_K projections on cuBLAS BF16 | 0.62 s | 17.1 s | 19.1 s |
| + Q6_K projections on cuBLAS BF16 | 0.58 s | 16.2 s | 18.1 s |
| + attention on cuDNN SDPA (the default) | 0.47 s | 14.0 s | 15.9 s |
| + `--diffusion-products int8` (opt-in; measured as `TS_H3_INT8_MATMUL=1`) | 0.44 s | 12.7 s | 14.6 s |

With `TS_GGML_NODE_PROFILE=shapes`, a step's attention went from 188 ms to 68 ms and
its 32 Q6_K products from 66 ms to 25 ms; the Q4_K products are 268 ms of the remaining
506 ms, at about 245 TFLOP/s for the widest. The pictures differ from the MMQ build's
by rounding only: 34.5 dB PSNR for the default route and 28.8 dB between it and the
INT8 one, which rounds each weight row and each token's activations to 8 bits
([MiniMax-H3](../models/minimax-h3.md#long-clips-on-ggml_cuda)). ComfyUI's INT8 Qwen-Image-2.1
makes the same picture in 7.6 s on that GPU.

## VAE execution

The CUDA Qwen-Image-2.1 VAE can emit its complete encoder or decoder into the
existing TensorSharp-owned VAE graph interpreter. Intermediate features stay on
the device between convolution, normalization, activation, attention and shortcut
operations. The new average-down shortcut includes the causal front-padding
zeros in its divisor; duplicate-up retains the final temporal sample, matching
the single-frame managed path. Neither shortcut changes the learned topology.

Real Qwen-Image-2.1 decoder activations can exceed the F16 maximum before the
final normalization. Both the fused graph and its per-convolution fallback
therefore request TensorSharp-owned F32 im2col and F32 matrix accumulation.
Changing GEMM accumulation alone is insufficient: conversion of a finite
activation above 65504 into F16 already creates infinity. The existing generic
convolution API keeps its previous behavior; the 2.1 call chain uses a scoped
precision selection and accounts for four-byte im2col scratch when tiling.

The op lists and stable unmanaged weight buffers are retained with the VAE
weights. Their device-cache entries are invalidated before the buffers are freed.
Each invocation still constructs a ggml execution graph; this VAE path does not
claim persistent CUDA graph replay. Allocation or unsupported-op failures fall
back to the existing per-convolution path. Non-finite fused outputs also trigger
that fallback, and non-finite final RGBA is rejected before pixel conversion.

On CUDA and Metal the VAE always takes the whole-VAE graph, falling back only as
described above. The switches that selected the per-convolution path instead
(`TS_QWEN21_VAE_FUSED=0`, `TS_QWEN_VAE_FUSED=0`, `TS_QWEN_VAE_GPU=0`) were removed,
as was `TS_QWEN21_VAE_TRACE`, which reported fused execution or per-convolution
tensor statistics. The per-convolution path still runs on `ggml_cpu` and
`ggml_vulkan`, so a per-convolution baseline now comes from another backend (the
companion probe's `vae` on `Cpu`) and includes that backend's rounding.
Qwen-Image-2.1 uses cuDNN automatically when its runtime is available.
`TS_VAE_CUDNN_CONV=0` disables it; `1` explicitly enables it. Other VAEs retain
their existing opt-in behavior.
Qwen-Image-2.1 requests cuDNN FMA math to prevent implicit F16/TF32 conversion.
Without cuDNN, the interpreter lowers a convolution to ggml im2col/GEMM up to a
fixed 2 GiB of scratch, and to a direct convolution above that.

Whole-VAE graphs may need substantial activation scratch at large resolutions.
Paired real-weight encode/decode validation is required in addition to the native
shortcut tests; passing the shortcut tests alone does not validate image quality.

On Metal the encoder now runs fused as well. Unchanged upstream ggml-metal pads
only at the end of a dimension, and the average-down shortcut front-pads time, so
until 2026-09-30 that single PAD node refused the whole encoder graph and every
Metal edit encoded its reference image on the per-convolution path (the decoder's
duplicate-up needs no pad and was already fused). Where the backend refuses the
leading pad, the same tensor is now built as `ggml_fill` zeros concatenated before
the frame; CPU and CUDA keep `ggml_pad_ext`. Measured on an Apple M5 Pro with the
Q4_K_M DiT, one 1253x836 reference edited at 1248x832 and 40 steps: VAE encode
3.6 s to 1.9 s and peak footprint 16.2 to 14.3 GB in the CLI; the edited image is
63.2 dB PSNR from the per-convolution result (mean absolute difference 0.03 of
a level). Text-to-image is unaffected (pixel-identical before and after).

## Reference-image vision encoder

On GGML CUDA, Qwen-Image-2.1 runs a fused transformer range through each
deepstack tap, projects that tap, then starts the next range. This preserves all
three intermediate image embeddings while avoiding a host synchronization for
every block. The MLPs use upstream `ggml_gelu_erf`, as required by Qwen3-VL;
the main and deepstack projectors also use the native erf activation. Older
Qwen3.5 callers retain their existing ABI and tanh-GELU behavior.

CPU and Metal retain their previous execution: the per-block vision path with its
managed erf approximation. The `TS_QWEN21_VISION_FUSED=0` switch that selected that
path on CUDA was removed. The fused kernel evaluates erf directly, so the two paths
agree numerically rather than bitwise. To compare them, run the companion probe's
`vision` command on `Cuda` and on another backend, which applies identical image
preprocessing, and compare the main embedding and all three deepstack embeddings;
the difference then also includes the other backend's rounding.

That per-block path's linear layers pass each weight to the native matrix multiply
as a transposed view of its stored rows, the layout `ggml_mul_mat` consumes, on every
GGML backend. It used to build a contiguous transposed copy first, which on a GGML
allocator is a single-threaded element loop, and the native side then packed that
copy back on every call. The result is bit-identical (an edit's output matched to
the pixel); on Metal the reference-image encode fell from 7.3 s to 3.7 s in the CLI.

## Conditioning encoder precision

Qwen3-VL layers in the fused conditioning encoder now use ordinary quantized
matrix multiplication, matching the per-operation implementation. The older
trunk divided every quantized projection input by 1024 and restored the scale
after multiplication. That transformation can underflow CUDA's F16 activation
quantization scales for small normalized inputs. Layers with Q/K head norms
identify the Qwen3-VL path.
The switch back to the former scaling (`TS_QWEN21_TE_PRESCALE=1`), the switch to
the per-operation path on a GGML backend (`TS_QWEN_TE_FUSED=0`) and the per-layer
trace (`TS_QWEN_TE_TRACE_DIR`, `TS_QWEN_TE_TRACE_LAYER`) were removed. Every GGML
backend runs the fused trunk, falling back to the per-operation path only when
the graph cannot be built, and the `cpu` backend runs the per-operation path. A
per-operation reference therefore comes from another backend (the companion
probe's `text` on `Cpu` against `GgmlCuda`), and the difference includes each
backend's quantization. The per-operation head normalization uses a host
double-precision sum while the CUDA graph uses device reductions, so subsequent
quantization can amplify initially small rounding differences. Raw conditioning
agreement alone does not validate image quality.

Measured conditioning errors and their limitations are recorded in the ignored
validation report `docs/validation/qwen-image21-cuda/REPORT.md` (local validation
evidence, not committed).

## Reference implementations inspected

| Repository revision | Relevant source | Lesson and benchmark scope |
| --- | --- | --- |
| stable-diffusion.cpp `c678dfe704a2230342376b46add9c8ca736a653d` | `src/model/diffusion/qwen_image_2_1.hpp`, `src/core/compute_workspace.cpp`, `src/core/ggml_runner.cpp` | Complete segmented single-stream DiT graphs; mask-free image segments; reused allocation workspace and graph cuts for memory management. Supports Qwen-Image-2.1 text-to-image and editing with the dedicated VAE and Qwen3-VL encoder. |
| llama.cpp `ce8caa6e60a03093351d6016a818720e0d46f0fb` | `src/llama-context.cpp:process_ubatch`, `src/llama-context.h`, `ggml/src/ggml-cuda/ggml-cuda.cu` | Reuse a graph only when all topology parameters match; retain separate arenas for distinct graph variants; preserve addresses for CUDA capture. Provides encoder/kernel comparisons, not an end-to-end Qwen-Image-2.1 diffusion pipeline. |
| ComfyUI-GGUF `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` | `ops.py:GGMLOps.Linear`, `GGMLLayer.cast_bias_weight`, `dequant.py`, `nodes.py:UnetLoaderGGUF` | Quantized weights are dequantized for PyTorch linear operations, with device casting and optional compilation delegated to PyTorch/ComfyUI. The plugin alone is not a standalone Qwen-Image-2.1 benchmark; record the host ComfyUI revision and workflow before comparing. |

TensorSharp's inspected ggml revision is
`456172ec733a135778adcd32d00e576a58232e45`, with an unchanged working tree.
The inspected stable-diffusion.cpp checkout had its ggml submodule at
`8e800cef2948046cc47f9db6090491c6128ca42c`, differing from the top-level index.
The llama.cpp checkout had a local edit to `examples/eval-callback/eval-callback.cpp`.
Record working-tree state alongside commit IDs for reproducible comparisons.

## Validation

Configure the native build with
`-DTENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON`
and `-DTENSORSHARP_GGML_NATIVE_BUILD_TESTS=ON`, then build
`GgmlOpsQwenImage21VaeShortcutTest`.
Given the configured build directory in `$nativeBuild`:

```powershell
ctest --test-dir $nativeBuild -C Release -R qwen-image21-vae-shortcuts --output-on-failure
$env:TS_TEST_GGML_BACKEND = 'cuda'
dotnet test InferenceWeb.Tests --filter QwenImage21
```

The transformer has no native test of its own any more. The retired graph's
`GgmlOpsQwenImage21Test` (CTests `qwen-image21-whole-graph-{cpu,metal,vulkan,cuda}`)
and the NumPy operator oracle `eng/tests/qwen-image21-dit.py` were removed with it.
`InferenceWeb.Tests/QwenImage21DenoiserTests.cs` checks the runtime's programs on the
backend `TS_TEST_GGML_BACKEND` pins (`ggml_cpu` by default; `cuda` above) against the
retired native graph's velocities frozen before it was deleted
(`InferenceWeb.Tests/Fixtures/QwenImage21/LegacyGoldens`): byte for byte on the lane
that froze them (x64 `ggml_cpu`), within 2e-3 relative L2 on another lane such as a
CUDA GPU, through the prefix cache and with LoRA plug-ins. Those synthetic weights test
execution correctness; they cannot establish full-model image quality. The CUDA lane
has not been run yet. On real weights, `eng/validation/QwenImage21DenoiserAB` compares
a CUDA run's velocities with another backend's (`--out` on one, `--against` on the
other) and times whole requests with `--e2e`; `eng/QwenImage21CompanionProbe`
`dit-parity` (cache and loopback tensor-parallel parity) runs on `ggml_cpu` and
`ggml_metal`.

The end-to-end runner accepts exact model paths and writes generated evidence to
ignored `docs/validation/` by default:

```powershell
python eng/validation/qwen-image21-bench.py --backend ggml_cuda --engine tensorsharp --models-dir C:\Works\models\qwen-image-2.1 --prompt "A red ceramic teapot on a wooden table." --width 1024 --height 1024 --steps 40 --cfg 1 --repeat 3
```

Override `--vae`, `--text-encoder`, `--mmproj` and `--cli` when their paths differ.
For a stable-diffusion.cpp comparison use `--engine both --sd-cli <binary>` and
`--match-sigmas`; matching CLI step counts alone does not ensure matching flow
schedules. Run `--mode edit --image <file>` and multi-reference cases separately.
Record warm-step and total time, memory, output inspection, failures and skipped
scenarios. Pixel statistics or a smoke-test image alone do not establish semantic
quality or performance parity.

The runner records Windows process peak working set and samples whole-device
NVIDIA memory, utilization and temperature when available. Device memory
includes the desktop and other processes, and sampling can miss brief peaks.
Cold process times include loading and uncontrolled OS file-cache effects.
Use cooldowns between engines on laptops and inspect the recorded temperatures.
For the local Windows reference build, the matched comparison command is:

```powershell
python eng/validation/qwen-image21-bench.py --backend ggml_cuda --engine both --sd-cli artifacts/qwen-image21-sd-cuda/bin/Release/sd-cli.exe --sd-ggml-repo ExternalProjects/ggml --match-sigmas --sd-extra=--offload-to-cpu --cooldown-seconds 90 --width 1024 --height 1024 --steps 40 --cfg 1
```

The reference's CPU offload option releases staged model weights between phases
while keeping CUDA compute enabled. Check its logs for the actual placement and
whether decoding required automatic tiling. Runs that recovered through a tiled
VAE fallback are recorded separately from runs that completed the requested path.

Local measurements, model hashes, images, coverage and known limitations belong
in ignored `docs/validation/` or `artifacts/`. This session's evidence and results
are in `docs/validation/qwen-image21-cuda/REPORT.md` (local validation evidence, not
committed).
No unavailable model/device scenario counts as a pass.
