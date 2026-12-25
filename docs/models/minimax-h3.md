# MiniMax-H3

[English](minimax-h3.md) | [中文](minimax-h3_zh-cn.md)

## License and legal disclaimer

> **Important — MiniMax-H3 is subject to a separate third-party license.** Before downloading, running, deploying, modifying, redistributing, or using MiniMax-H3 or its outputs with TensorSharp, you must review and comply with the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), its Acceptable Use Policy, and all applicable laws and regulations.
>
> The community license expressly excludes the **United States, European Union, United Kingdom, and Republic of Korea (South Korea)** from its licensed territory. It does **not** authorize covered use in those territories. If you are in an excluded territory, obtain separate authorization from MiniMax before undertaking any use that requires a license. Consult the official license for the full terms and any changes.
>
> TensorSharp is an independent inference engine. Its technical compatibility with MiniMax-H3 does **not** grant a license, waive restrictions, or imply authorization or endorsement by MiniMax. **You are solely responsible for determining whether your intended use is permitted and for all risks, consequences, claims, penalties, damages, and other liabilities arising from your use or noncompliance. To the fullest extent permitted by applicable law, TensorSharp, its authors, contributors, and maintainers disclaim any responsibility or liability for your use of MiniMax-H3, its outputs, or any violation of its license or applicable law.** This notice does not override the MiniMax license or limit liability where such limitation is prohibited by law.

MiniMax-H3 generates video and native 32 kHz stereo audio in one packed diffusion
sequence. TensorSharp exposes it through `MiniMaxH3Model.GenerateVideo`, the CLI
and the video HTTP routes. FL2VA handles text and keyframes; Ref2VA handles text
and reference media.

A clip runs on the shared diffusion runtime's video pipeline
(`SharedDiffusion/DiffusionVideoPipeline`, with the MiniMax-H3 family's hooks in
`MiniMaxH3Family`), and the diffusion transformer is the runtime's denoiser
(`MiniMaxH3Denoiser`): each step is one graph program (the token refiner a program
of its own, run once a prompt), which the GGML graph executor runs on `ggml_metal`,
`ggml_cuda` and `ggml_cpu` (with the CUDA offload's fused modulation, attention and
cuBLAS/cuDNN routes) and the tensor executors run on `cpu` (managed C#), `cuda` and
`mlx`, each with the products, attention and row kernels the retired direct DiT took
on its backend. The text encoder and VAEs are
the runtime's components: TensorSharp-owned native graphs against unchanged ggml on
the GGML backends, direct tensor implementations on `mlx`, `cuda` and `cpu`. The vision
tower is the Qwen-VL family's graph tower, loaded from the text encoder's GGUF: one graph
program on every executor ([Vision tower](#vision-tower)). The
residency plan keeps what fits on the device between phases and clips (on
`ggml_metal` the denoiser and both VAEs release after each phase instead); the 17 GB
text encoder is always released after its phase, so it never sits beside the
denoiser.

```sh
TensorSharp.Cli --model minimax_h3_fl2va_pruned-Q4_K.gguf --backend cuda \
  --prompt "A red fox walks through a quiet forest. Forest birds chirp." \
  --width 256 --height 160 --video-frames 5 --diffusion-steps 1 --cfg 1.0 \
  --diffusion-seed 42 --output fox.mp4
```

This is a small execution smoke example, not a quality preset. It writes video
and a stereo WAV sidecar. The larger 640×384×22, eight-step workload is a separate
validation case.

## Current validation

### Denoiser on ggml_vulkan (2026-12-18)

`MiniMaxH3Denoiser` runs on `ggml_vulkan` too: the GGML graph executor takes the step's diffusion-transformer regions as
their ops there (nothing serves them on Vulkan). Measured on an NVIDIA A40 (driver 595.112.07) against unchanged upstream
ggml `bb877c0c`, with `MiniMaxH3DenoiserTests` and `MiniMaxH3LoraParityTests` pinned to `ggml_vulkan`: the synthetic
fixture's eight steps lie within 5.0e-4 to 1.4e-3 of the largest value from the frozen `ggml_cpu` steps on BF16 and 4.2e-3
to 6.7e-3 on Q8_0 and Q4_K, where `ggml_metal` (M5 Pro) lies within 4.9e-4 to 2.1e-3 and 4.3e-3 to 7.4e-3; with a LoRA
set the step is 4.7e-4 from the managed executor's at most (1.9e-4 without one), update cosine 0.9999985 or higher. The
model's serving contract does not list `ggml_vulkan` (`--backend ggml_vulkan` is refused at load): no whole clip has been
validated there.

### Diffusion-runtime migration (2026-11-25)

The clip moved to the diffusion runtime's video pipeline and the denoiser to one graph program a step
([above](#minimax-h3)). Validated on an NVIDIA A40 (46 GB, driver 595.112.07, CUDA 13.2) with an Intel Xeon Gold 6342
(96 threads) and .NET 10.0.404, against unchanged upstream ggml `2ca32666e16586ff4e8008b8c92f2e534b8e4f51`; the retired
pipeline is the migration's base commit `d23ee0be` built with the same ggml. The direct `cuda` figures are the final
binary's; the `ggml_cuda` and CPU ones are the build before it, whose successor changed only code those backends do not
run (the CUDA executor's attention grouping and its pool trim after the denoise).

- **Steps against the retired DiT** (`MiniMaxH3DenoiserTests`, the synthetic fixture's eight cases: text with vision
  spans, keyframes, Ref2VA's picture and sound references, two sigmas, BF16, Q8_0 and Q4_K projections, two with the
  LoRA). The retired steps are frozen per lane in `InferenceWeb.Tests/Fixtures/MiniMaxH3/LegacyGoldens/`. `ggml_cuda`
  gives their bytes in all eight; `ggml_cpu` in the six without LoRA, and the LoRA cases within 7.6e-4 of the largest
  value (ggml-cpu runs q, k and v's three updates as three products where the retired graph stacked them into one;
  against the direct CUDA F32 steps the runtime and the retired graph are as far: 1.46e-3/1.15e-3 against
  1.29e-3/1.26e-3, video/audio, on BF16, 6.46e-3 both on Q4_K). Direct `cuda` lands within 3.1e-7 of the retired direct
  DiT in every case, managed `cpu` within 5.3e-7 in seven and 7.6e-4 on Q8_0 (its block-format products quantize their
  activations, as the retired direct CPU DiT's did, and a last-bit difference upstream flips one rounding).
- **Whole clips on `ggml_cuda`** (FL2VA Q4_K, 640×384×22; Ref2VA on its checkpoint with a picture and a sound): t2v at 20
  steps, i2v, fl2v and Ref2VA at 8 gave the retired pipeline's decoded RGB and WAV byte for byte, in every round.

Wall time (`eng/validation/minimax-h3-ab.py`, alternating rounds, the retired binary without `TS_H3_PHASE`; whole CLI
processes, model loading and codecs included):

| `ggml_cuda`, 640×384×22 | Decoded media | Retired median | Runtime median | Ratio (rounds) |
|---|---|---:|---:|---|
| t2v, 20 steps | identical, 4/4 | 28.11 s | 28.41 s | 0.989× (0.986, 0.995, 0.993, 1.009) |
| fl2v, 8 steps | identical, 4/4 | 26.73 s | 26.34 s | 1.015× (1.033, 1.023, 1.001, 1.011) |
| Ref2VA, 8 steps | identical, 6/6 | 21.99 s | 21.90 s | 1.004× (1.067, 0.973, 1.004, 0.983, 0.989, 1.025) |
| Turbo-8 t2v | changed (below) | 21.77 s | 21.37 s | 1.019× (1.082, 0.984, 1.079, 1.026) |
| Turbo-4 i2v | changed (below) | 20.92 s | 20.44 s | 1.023× (1.022, 1.014, 1.005, 1.070) |

The t2v median ratio over three sessions of four rounds was 1.006×, 1.007× and 0.989× (the retired binary itself moved
by 2% between sessions): within run-to-run noise. Steady steps are the retired ones without a plug-in (0.89 s at 1,768
tokens, 1.12 s at 2,250, 1.55 s at 2,735) and faster with one (0.92 against 1.15 s, Turbo-8; 1.17 against 1.37 s, Turbo-4
i2v). Peak device memory was the retired pipeline's without a plug-in and 110 MiB more with one (the K-concatenated
product's scratch). The runtime's first step varies more from run to run (2.5–4.5 s against 2.7–3.6 s).

- **Turbo plug-ins on `ggml_cuda`** take the runtime's unmerged route: a Q4_K projection's update rides in its cuBLAS
  GEMM as `[W | up] [x ; down x]`, where the retired graph added it to the dequantized weight before the BF16 rounding.
  The clips therefore changed (Turbo-8 t2v min frame PSNR 25.2 dB, WAV cosine 0.968 from the retired one; Turbo-4 i2v
  32.0 dB, 0.989). Against two F32 references (direct `cuda`, the retired DiT and the runtime), neither route is
  closer: Turbo-8 video 22.14/22.52 dB mean PSNR (runtime) against 22.29/22.65 (retired), WAV cosine 0.943 against
  0.967; Turbo-4 i2v 32.36/32.24 dB against 32.67/32.47, WAV cosine 0.976 against 0.958. An eight-step distilled
  sampler amplifies rounding: the two F32 implementations are themselves 29 dB apart on Turbo-8. The final binary's
  Turbo clips are those clips' bytes.

Direct `cuda` (one pair a case, the retired run first; then three alternating rounds of a three-step i2v):

| Direct `cuda`, 640×384×22 | Retired | Runtime | Steady step | Peak VRAM | Min frame PSNR, WAV cosine |
|---|---:|---:|---|---|---|
| t2v, 20 steps | 140.8 s | 122.7 s | 5.78–5.94 → 4.96–5.02 s | 23,289 → 22,417 MiB | 63.6 dB, 0.999996 |
| Turbo-8 t2v | 77.7 s | 69.7 s | 6.12–6.18 → 5.19–5.24 s | 25,825 → 24,721 MiB | 39.2 dB, 0.9977 |
| Turbo-4 i2v | 60.2 s | 55.0 s | 6.48–6.51 → 6.35–6.38 s | 27,387 → 25,495 MiB | 41.6 dB, 0.99997 |
| i2v, 8 steps | 78.8 s | 77.2 s | 6.15–6.21 → 6.04–6.08 s | 24,753 → 23,191 MiB | 52.5 dB, 0.999997 |
| i2v, 3 steps, ×3 | 46.8, 46.3, 45.4 s | 48.6, 45.2, 46.1 s | 6.16–6.18 → 6.01–6.03 s | | |

The runtime's first step on direct CUDA is 0.1–0.3 s longer than the retired one at 2,250 tokens without a plug-in and
shorter at 1,768 and with one. The peak is the decode's, beside the resident denoiser: the runtime hands the step's
pooled intermediates back to the driver before it (`CudaAllocator.TrimPool`), where the retired pipeline kept them, so
its peak is 0.9–1.9 GB lower; a server's next clip allocates them again in its first step (each CLI run here is one
clip, so that cost is not measured).

CPU (one pair a case):

| CPU | Retired | Runtime | Steps | Decoded media |
|---|---:|---:|---|---|
| `ggml_cpu`, 256×160×5, 1 step | 22.77 s | 22.60 s | 4.05 → 4.01 s | identical |
| `cpu`, 256×160×5, 2 steps | 35.67 s | 35.11 s | 4.93, 4.51 → 4.74, 3.97 s | min frame PSNR 37.1 dB, WAV cosine 0.992 |
| `cpu`, 640×384×22, 2 steps | 241.9 s | 226.7 s | 72.3, 67.0 → 62.1, 63.3 s | 43.3 dB, 0.956 |

Managed `cpu` and the retired direct CPU DiT both quantize their block-format products' activations, so their clips
part with run-to-run rounding; against an F32 reference (direct `cuda`, whose retired and runtime clips agree at 74.8
dB) they are as far: 640×384×22 mean frame PSNR 38.51 dB (runtime) against 37.65 dB (retired), WAV cosine 0.944 against
0.942; 256×160×5 32.59 against 34.33 dB, 0.930 against 0.919.

Found and fixed on the tensor executors during the migration, each measured against the retired direct DiT: the
step's attention held every head's scores at once (0.7 GB at 1,768 tokens, 274 GB at a 1280×768×107 clip's 35K; now
served in bounded scratch, on CUDA as strided-batched GEMMs that read the heads where they lie); the LoRA update ran
an add over a strided view on the host (175 s a step); the denoiser's device copies outlived it in the resident-weight
cache (a later file mapped at a reused address computed with them); the managed executor multiplied F32 copies of every
weight (4.5× slower a step than the retired DiT's quantized products, which it now takes); its intermediates faulted
their pages in again every block (now recycled); the modulation, gated residual and q/k rotation ran as many
elementwise passes where the retired DiT had one kernel (now its kernels); the token refiner ran every step (now once a
prompt, as the retired DiT cached it); CUDA's `neg` ran on the host; the step's pooled device memory stayed beside the
decode (now returned to the driver before it).

Not validated here: `ggml_metal` and `mlx` (no Apple hardware on this host); the MLX DiT's fused packed-modulation
kernel was deleted with the direct DiT, and the `mlx` tensor executor runs the modulation, attention and rotation
regions as their ops (their cost there is not measured); the real-checkpoint component oracles (their PyTorch
reference fixtures are not on this host); long clips (1280×768 and longer) and multi-clip server sessions.

**`mlx` after the migration (2026-12-02).** On `mlx` every clip stopped at its first step ("the video velocity is NaN
at step 1"). The step programs ask for F32 activations in their block-format products (`GraphProgram.FloatProducts`).
The direct CUDA executor honors that, but the MLX executor did not read it: its Q4_K products rounded the rows to half,
and the feed-forward outputs, which pass F16's 65,504, overflowed. The MLX executor now takes its F32-activation routes
in such a program (compressed weights with F32 affine parameters, F16 weights on an F32 GEMM) and declines its
half-precision SwiGLU region there. The Muse-Glimmer and Inkling 2 vision towers set the flag for direct CUDA, and they
keep MLX's own products. M5 Pro, FL2VA Q4_K, 640×384×22, seed 42, against `ggml_metal` with the same arguments:

| Mode | Steps | Step, `mlx` | Step, `ggml_metal` | Frame PSNR vs `ggml_metal` (mean / min) | WAV cosine | Peak wired, `mlx` |
|---|---:|---:|---:|---:|---:|---:|
| t2v | 20 | 5.02 s | 5.03 s | 35.8 / 34.6 dB | 0.997 | 33.2 GB |
| i2v (1254² keyframe) | 20 | 6.57 s | 7.24 s | 39.9 / 38.1 dB | 0.976 | 33.4 GB |
| fl2v (384² keyframes) | 20 | 8.15 s | 8.93 s | 38.2 / 33.3 dB | 0.975 | 33.2 GB |
| Turbo-4 fl2v | 4 | 9.39 s | 10.03 s | 31.9 / 26.2 dB | 0.958 | 35.8 GB |
| Ref2VA, 3 pictures and a sound | 8 | 8.95 s | 9.51 s | 39.3 / 31.4 dB | 0.991 | 33.7 GB |

- The two lanes' arithmetic differs (MLX's F32 GEMM rounds its operands to TF32 on the M5), so the clips agree rather
  than match. Contact sheets of t2v and Turbo-4 show the same subject, motion and framing on both.
- Whole runs took longer on `mlx` (t2v 142.5 s against 113.1 s, Turbo-4 100.5 s against 55.0 s). That time is outside
  the steps (loading, the codecs, the plug-in) and was not measured further.
- Tests: `MlxFloatProductsTests` (Q4_K, Q8_0 and F16 products of rows past half range), the synthetic step cases on
  `mlx` (`MiniMaxH3DenoiserTests.MlxExecutorStepsMatchTheFrozenLegacySteps`), and the real checkpoint's step
  (`TheRealCheckpointsStepOnMlxIsFinite`, with `TS_MINIMAX_H3_DIR`).

The latest 2026-10-15 preservation checks use unchanged upstream ggml
`3612c0af93f2cfc8f048295300a61187723b12ae`, an Apple M5 Pro with 48 GiB and an
NVIDIA A40 with 46,068 MiB VRAM. Final candidate 7 passed 36 focused CPU/MLX
tests locally and 29 focused tests remotely; all nine component oracles on each
of direct MLX, native Metal, direct CUDA and native CUDA passed without skips.
Full-generation preservation pairs reproduced decoded RGB and stereo audio
exactly on those four GPU routes, including native CUDA first/last-keyframe and
MLX image-plus-canonical-audio Ref2VA cases. The independent synthetic all-50-block
CUDA F32 gate passes with relative L2 `0.0001258906` (audio) and `0.0000847537`
(video). This is a separate 19-token sigma-one input, not a multi-step or
natural-media quality oracle. CPU whole-generation pairs remain pending.

The [validation workflow](../../eng/validation/README-minimax-h3.md) records the
latest evidence and older comparisons separately. The following detailed
cross-engine checks were recorded on 2026-10-13–14 and are historical coverage;
the latest before/after performance measurements appear under
[Performance and precision](#performance-and-precision).

The earlier validation uses an Apple M5 Pro with 48 GB for the local
Metal/MLX lanes and an NVIDIA A40 with about 46 GB VRAM for the remote CUDA/CPU
lanes. The remote worker has about 46.5 GB RAM and a 7.65-core CPU quota; CPU
runs use eight threads.

The dependency is unchanged ggml
`3612c0af93f2cfc8f048295300a61187723b12ae`. The independent clean
stable-diffusion.cpp baseline is
`d637cfb935feb2254898a8f1524046c958f3df80`, with its official pinned ggml
`d25b121ce1d6ae0c7e62ad080460d9fc1e46dd93`. The five weight files and tokenizer
were hash-verified from `unsloth/MiniMax-H3-GGUF` revision
`d629413c2e5b51b38c453668b75ca3b06ca92703`.

| Backend | Recorded 2026-10-13–14 component coverage | Whole-generation coverage |
|---|---|---|
| `ggml_metal` | Corrected DiT oracle 1/1, zero skips; other unchanged component gates exercised | Matched 640×384×22, eight-step generation and sampled-frame inspection completed |
| `mlx` | Final 39-case device/cache/pipeline suite, post-repacking text/DiT oracles and three final reader/VAE oracles; zero skips | Final matched eight-step generation; RGB and WAV bit-identical across optimization versions; I2V technical smoke completed |
| `ggml_cuda` | Nine final component oracle cases with automatic CUDA prefault active; zero skips | Final default: two alternating 640×384×22, 20-step pairs; exact decoded RGB/WAV preservation; synthetic FL2VA and canonical mixed Ref2VA completed |
| `cuda` | Nine component oracle cases, 16 device primitives, 30 cache/pipeline/argument regressions and four final reader/VAE cases; zero skips | Matched 640×384×22, 20-step generation completed; whole-process performance remains behind SD |
| `ggml_cpu` | Corrected DiT oracle 1/1, zero skips; unchanged component gates exercised | Corrected paired generation pending |
| `cpu` | Corrected DiT oracle 1/1, zero skips; lazy decoder encode/decode gates 4/4, zero skips | Corrected paired generation pending |

Component gates cover a two-layer text slice, two-block DiT slice, full vision
tower, video/audio VAE encode and decode, and five-/17-frame causal video encode.
These small fixtures do not establish all resolutions, conditioning routes or
whole-generation performance. The corrected DiT fixtures replaced outputs from
the earlier oracle that also incorrectly applied refiner RoPE. Skips, absent
models and unavailable devices are not passes.

Three whole-path corrections invalidate the earlier generation benchmarks:
text refinement has no RoPE; the sampler includes audio carrier drift; and the
final audio carrier is scaled by `audioShift/videoShift`. Earlier 2.4×/1.7× Metal
claims and historical generation-quality comparisons are superseded.

### Independent full-depth F32 reference

A streaming PyTorch oracle dequantizes the **same GGUF weights**, uses IEEE F32
with TF32 disabled and math SDPA, and runs all 50 blocks. Inputs are the exact
projection inputs captured through the unchanged SD CLI's public eval callback:
256×160×5, 22 text tokens, 118 packed tokens, sigma 1. This does not independently
validate the whole text encoder, every sampler step or the original dense weights
before quantization.

| Raw output versus independent F32 | Current direct CUDA relative L2 / cosine | Clean SD relative L2 / cosine |
|---|---|---|
| Audio prediction | 0.00007429 / 0.999999997 | 0.0177564 / 0.9998424 |
| Video prediction | 0.00031502 / 0.999999960 | 0.0199001 / 0.9998021 |

The corrected text-refiner output has relative L2 0.0001601 against F32 truth,
versus 0.0110527 for the clean baseline on the same input. Matching the baseline's
approximation would reduce this numerical accuracy.

The one-step physical endpoint `input + raw_prediction` was passed through the
real public stereo VAE. Direct CUDA versus the independent full-depth endpoint
has waveform cosine 0.999999745 and relative L2 0.0007782 before encoding. After
both outputs pass through PCM16, cosine is 0.99998837 and the maximum difference
is one PCM16 LSB. Clean SD PCM16 versus that same reference has cosine 0.686735.
This is a matched-input **one-denoiser-step** waveform check, not an oracle for
an eight-step clip or perceptual quality.

### Actual whole-process smoke

The corrected default CUDA CLI and clean SD CLI both exited zero and produced
256×160, five-frame video with finite 32 kHz stereo at seed 42, one Euler step,
shift 12, CFG 1 and independently verified CUDA Philox noise. Decoded video PSNR
was 34.71 dB; waveform cosine between engines was 0.69447. Clipping is fixed and
levels are close, but cross-engine waveform parity is not established. The
independent F32 tests above explain why agreement with SD alone is insufficient
as a correctness criterion.

The larger eight-step Metal pair has decoded RGB PSNR 35.54 dB and shared-prefix
stereo waveform cosine 0.99814. Sampled frames show matching fox/forest composition,
motion and tree occlusion without obvious seams or black/saturated output. In
the earlier 20-step A40 runs, native CUDA versus SD has RGB PSNR 35.01 dB and waveform
cosine 0.95177; direct CUDA has RGB PSNR 29.88 dB and waveform cosine 0.95102.
Those waveform differences are not an independent multi-step correctness oracle.

Structural validity, independent numerical agreement and perceptual quality are
reported separately. Tiny 256×160 two-step runs produce coarse texture in all
three compared engines; successful smoke execution is not a quality preset.
Long clips, multiple natural prompts/seeds and a formal perceptual audio/video
evaluation remain unestablished. The inspected llama.cpp and vLLM revisions have
MiniMax language models but no identified H3 AV diffusion route; neither supplies
an executable H3-generation performance baseline here. SGLang's base H3 and
separately trained eight-step FastH3 checkpoints must not be conflated.

## Performance and precision

The latest before/after comparison (2026-10-17) uses FL2VA Q4_K at 640×384×22
and 24 fps, with 20 Euler steps, seed 42, CFG 1 and shift 12. It ran four
alternating rounds per host with `eng/validation/minimax-h3-ab.py`; each run
includes model loading, generation and codecs. Every pair kept the decoded RGB
and audio identical. Both frozen binaries on a host were built from the same
unchanged ggml revision: a05c9922 on the M5 Pro and 03f0267b on the A40. The
newer upstream ggml no longer builds TensorSharp's DSV4 CUDA kernels. File
caches were not controlled.

| Backend / host | Baseline median | Candidate median | Preserved output |
|---|---:|---:|---|
| M5 Pro `ggml_metal` | 117.920 s | 105.697 s | Exact RGB/audio, 4 pairs; 10.4% lower latency |
| A40 `ggml_cuda` | 69.363 s | 58.864 s | Exact RGB/audio, 4 pairs; 15.1% lower latency |

Two exact changes account for these results:

- **RoPE rewrite.** In the DiT, text encoder, video VAE and (until it became the
  Qwen-VL graph tower) the vision tower, RoPE now reads the half-swapped head straight out of the projection. It multiplies
  that head by a sine table with the sign folded in, built once per graph, because
  (−a)·b and a·(−b) round identically. A rotation therefore takes five
  elementwise passes instead of ten, and q, k and v stay views of the fused
  projection. The median Metal step went from 5.44 to 4.85 s and the median A40
  step from 1.39 to 1.31 s.
- **Read-ahead on `ggml_cuda`.** The text-encoder and denoiser files are read
  ahead by sixteen concurrent 8 MiB readers (`TS_VIDEO_READAHEAD`). The upload previously warmed their pages one fault
  at a time, at ~1 GB/s on the A40 pod's network volume. With the read-ahead,
  the median encoder trunk went from 13.3 to 6.4 s and the median first denoise
  step from 11.5 to 7.6 s.

The 2026-10-15 before/after comparison below uses the same recipe with two
alternating rounds and the ggml revision recorded above.

| Backend / host | Baseline median | Candidate median | Preserved output / scope |
|---|---:|---:|---|
| M5 Pro `ggml_metal` | 151.246 s | 143.622 s | Exact RGB/audio; 5.0% lower latency |
| M5 Pro `mlx` | 143.264 s | 125.426 s | Exact RGB/audio; 12.5% lower latency |
| A40 `ggml_cuda` | 68.029 s | 67.174 s | Exact RGB/audio; 1.3% does not establish a meaningful gain |
| A40 `cuda`, equal precision | 220.456 s | 178.667 s | Exact RGB/audio; 19.0% lower latency |

The direct CUDA comparison explicitly applies pedantic BF16-weight projection
math to both versions. It does not compare the candidate's stricter default
against the old approximate default. Final-build preservation pairs are
additional quality checks, not new two-round speed measurements. Ref2VA with
one image and canonical audio at 256×160×5/eight steps improved from 82.037 to
43.630 s across two alternating pairs with exact RGB/audio; this synthetic
case does not establish natural-reference quality or long-clip throughput.

The changes avoid repeated token-row copies and RoPE construction, fuse exact
MLX modulation/residual and SwiGLU operations, and cache native CUDA graph
storage and weight bindings. MLX VAE F32 weights upload directly to owned
device arrays, avoiding 9.02 GiB of duplicate retained host weights for this
decoder. A fixed-latent check reduced sampled warm process RSS from 23.048 to
14.024 GiB with identical output; this is sampled process residency rather
than peak unified/device memory. See the
[validation workflow](../../eng/validation/README-minimax-h3.md) for frozen
binary reports, coverage and reproduction commands.

The earlier cross-engine measurements below use different schedules or binaries
and must not be combined with the new before/after table.

Actual new-process measurements include loading and output encoding. They do
not control the OS file cache or establish warm-model service latency.

| Device/backend | Geometry / steps | TensorSharp process | Clean SD process |
|---|---|---:|---:|
| M5 Pro `ggml_metal` | 640×384×22 / 8 | 70.019 s | 102.262 s |
| M5 Pro `mlx`, final | 640×384×22 / 8 | 87.054 s | 102.262 s |
| A40 `ggml_cuda`, initial pair | 640×384×22 / 20 | 110.93 s | 112.21 s |
| A40 `ggml_cuda`, earlier binary, warm-cache repeat | 640×384×22 / 20 | 108.299 s | 47.932 s |
| A40 `ggml_cuda`, final automatic-prefault default | 640×384×22 / 20 | 71.899 / 64.904 s | 145.020 / 50.238 s, corresponding alternating rounds |
| A40 `cuda` | 640×384×22 / 20 | 228.98 s | 112.21 s |

The native Metal pair is about 1.46× faster. Final MLX uses the same inputs as
that saved SD run, but its timing was measured later, not in a new alternating
pair. The initial native CUDA results were near parity, but the alternating
two-round run included SD at 47.932 s against TensorSharp at 108.299 s. This
supersedes an inference of general CUDA parity from the initial result.
Direct CUDA's strict F32 arithmetic also remains slower at the larger token
count despite the projection improvement below.

Native CUDA now reads immutable pending weight pages in parallel before the
original calling-thread uploads. Automatic warming selects bindings of at least
1 MiB only when their aggregate fits within half the smaller physical/cgroup
memory capacity. Unknown capacity disables it. `TS_H3_UPLOAD_PREFAULT=0` disables
warming, `1` forces it, and `TS_H3_UPLOAD_WORKERS` accepts 1–8 (default 8).
The independent managed denoiser read retains its existing default policy.
This TensorSharp-owned code uses public ggml backend APIs and never registers,
rewrites or copies the complete mapped source into private storage.

The final default passed nine component oracles and both alternating generation
pairs. Its 64.904–71.899 s processes improve on the earlier 108.299–109.218 s
TensorSharp repetitions, with decoded RGB and WAV identical across all eight
before/experimental/final runs. File-cache states were uncontrolled: the final
warm SD repetition still took 50.238 s against TensorSharp's 64.904 s, so general
CUDA whole-process parity remains unestablished. Upload profiling is opt-in via
`TS_H3_UPLOAD_PROFILE=1` and was excluded from these generation timings.

On the direct `cuda` backend, H3 quantized projections default to bounded
Q4_K/Q6_K/Q8_0/Q4_0 conversion followed by
per-call **pedantic F32** GEMM (69). Raw quantized weights retain lease-owned
device residency; converted scratch is capped at 64 MiB. Inputs and outputs
retain F32 range, and the near-cancellation regression also checks default
dispatch. `TS_H3_CUDA_F32_BANDS=0` restores the original F32 kernels;
`1` or `tf32` explicitly selects approximate TF32 products for large matrices.
Other model dispatch and the shared cuBLAS math mode are unchanged. BF16 dense
weight projections now also use pedantic F32 by default; set
`TS_H3_CUDA_BF16_PEDANTIC=0` only to diagnose the historical TF32 approximation.
On the separate 19-token synthetic full50 case, this change reduced relative L2
from `0.0070538` to `0.0001258906` for audio and from `0.0046911` to
`0.0000847537` for video, both below the strict `0.001` gate.

An experimental batched-attention model route passed that synthetic component
gate but failed complete-generation RGB/audio equivalence. Its model opt-in
was removed, and the probe rejects obsolete `TS_H3_CUDA_BATCHED_ATTENTION`
overrides. Standalone helper tests and timings are research evidence only.

On an exclusive A40, identical 118-token inputs through the same frozen full50
probe gave these actual trace-free forwards, with bit-identical repeats per mode:

| CUDA DiT mode | First forward | Warm median, three repeats |
|---|---:|---:|
| Original quantized F32 kernels | 51.092 s | 5.515 s |
| Default bounded, pedantic F32 bands | 33.199 s | 0.604 s |

The roughly 9.1× warm gain covers DiT `Forward`, including returned host arrays.
It excludes text encoding, the sampler loop, VAEs and codecs. File-cache state
was not controlled, and the first forward includes device weight upload.

The default's same-input full50 errors against saved independent F32 truth are
0.00007429 audio / 0.00031502 video relative L2, essentially unchanged from the
original F32 kernels. The comparator verifies input hashes and the probe's
saved velocity digest. The probe rejects inherited layer-truncation overrides.
The 16 primitive gates include quantization types, rows 1/16/33/256, tiny/large
activations, partial bands and near cancellation. The optional TF32 mode's prior
full50 errors were 0.0003162 / 0.0007305; it can lose adversarial cancellation
residuals and is not the default.

The direct DiT (since retired) retained one exact, device-resident refined prompt,
following SGLang's separation of request-static text refinement; the runtime's
token-refiner program keeps the same contract (run once a prompt and LoRA set,
byte comparison of the text rows, invalidated by another set). Real checkpoint
miss/hit tests preserve every F32 output value. MLX also fuses per-frame centered
GroupNorm, affine and SiLU in the causal reference encoder: representative
operator medians improve 1.25–3.00×, with five-/17-frame independent encoder
oracles passing. These operator/refiner figures are not whole-generation gains.

MLX Q4_K loading now repacks GGML nibbles directly, in independent rows, avoiding
generic bit-pack loops and redundant zero initialization. Independent CPU tests
compare every packed byte and affine-parameter bit, and actual text/DiT device
oracles pass. Full MLX generation took 158.333 s before packing changes, 86.318 s
after packing and 87.054 s after the final reader change. Decoded RGB **and WAV
are bit-identical across all three frozen versions**, an observed 1.82×
before-to-final process improvement on this input. File/JIT caches were
uncontrolled, so every stage-time reduction cannot be attributed solely to
packing, and the reader change alone did not establish another process gain.

Safetensors F16 conversion uses vectorized widening in bounded spans. All 65,536
Half encodings match the original scalar F32 bits, including signed zero,
subnormals and NaN payloads. Hot CPU conversion medians improve 2.62–2.65×;
actual decoder and five-/17-frame encoder oracles pass. This conversion alone
does not establish another whole-generation speedup.

Reference audio comparisons require preprocessing care: TensorSharp caps inputs
to the selected output duration and a whole 800-sample hop; the inspected SD
version retains the complete standalone reference soundtrack. The original
one-second/five-frame mixed-reference pair therefore compared different packed
contexts and is not parity evidence. With an explicit 6,400-sample canonical
reference in both engines, Ref2VA achieved RGB PSNR 37.674 dB and stereo waveform
cosine 0.999423. The five-frame synthetic FL2VA first/last-frame and mixed Ref2VA
requests both completed; these are conditioning execution/diagnostic cases,
not a natural-media perceptual benchmark.

The CUDA mapped-F16 VAE option `TS_H3_CUDA_MAPPED_VAE_WEIGHTS=1` also remains
opt-in: measured cold construction plus first decode improved from about 31.5 s
to 20.9 s, while warm decode regressed from about 0.213 s to 0.253 s in two
reversed pairs. The default keeps expanded F32 decoder weights. Decoder loading
is lazy on direct backends, so encoder-only requests avoid that expansion; the
first decode's deferred loading must be included in cold timing.

These A40 runs used locally compiled sm86 PTX. The committed PTX snapshot of that
time, built with CUDA 12.8 for sm120, kept all 160 preceding entry bodies unchanged
and appended one H3 conversion entry. The committed modules have since become a
compute_75 baseline built by CUDA 13.0 (see [Development](../../DEVELOPMENT.md)).
No ggml patches are applied.

### Long clips on ggml_cuda

A 480x864, 158-frame FL2VA clip with the eight-step Turbo plug-in packs 20,511
tokens. On the CUDA GPU it was measured on, a denoising step took 67.7 s on ggml
alone: 53% in ggml-cuda's MMA F16 flash attention (16.6 TFLOP/s at this
shape, against 80-83 TFLOP/s for cuDNN's SDPA), 22% in MMQ Q4_K projections (52
TOPS, against 89 TFLOP/s for a cuBLAS BF16 GEMM) and 22% in F32 elementwise passes.
ggml is unchanged; `graph_compute_offload` runs selected nodes of H3's own graphs
outside it, into the buffers ggml's allocator gave them:

- **Attention** runs on cuDNN's fused SDPA (backend `CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR`,
  cuDNN 9.13+, resolved at run time like the VAE convolutions), F16 in with F32
  accumulation (`tsg_cuda_cudnn_sdpa.cu`).
- **The wide Q4_K projections** dequantize to BF16 per call and run one cuBLAS GEMM
  with F32 accumulation (`tsg_cuda_q4k_gemm.cu`; sm_80 or newer). BF16 keeps F32's exponent range, so
  these matmuls drop the q8_1 overflow guard's two scale passes. A LoRA update is
  merged into the expanded weight (W + up*down, one BF16 rounding) instead of running
  shrink, expand and a full-size add per projection.
- **Fused stages** (`tsg_cuda_h3_fused.cu`) stand in the graph as `GGML_OP_CUSTOM`
  nodes: the qkv bias, q/k RMSNorm, RoPE and F16 narrowing in front of the attention
  (DiT and video VAE), the per-segment AdaLN modulation, and the gated residuals with
  their bias and LoRA terms.

| Same clip (pj keyframe, seed 1) | Clip | Denoising step |
|---|---:|---:|
| ggml only | 678 s | 67.7 s |
| + cuDNN attention | 484 s | 39.9 s |
| + cuBLAS BF16 projections | 431 s | 34.4 s |
| + no guard passes, raw-RGB ffmpeg pipe | 376 s | 32.0 s |
| + fused stages | 337 s | 27.1 s |
| + merged LoRA | 303 s | 22.8 s |
| + fused video VAE attention (decode 61.6 to 54.9 s) | 293 s | 22.8 s |

Times are whole requests on a freshly started server (the first step also uploads
the denoiser). A second clip on the same server took 294 s: its denoiser stays
resident, but the 17 GB text encoder, which is loaded again for every request,
took 50 s instead of 28 s. ComfyUI's W6A8 H3 makes the same clip in 163 s warm. Output is not bit-identical to the ggml-only path: decoded RGB stays
at 30.7-31.8 dB PSNR from it, most of which comes from the attention's F32 rather than
F16 accumulation (the first change alone gives 31.8 dB); successive changes agree with
each other at 38-39 dB. The MP4 writer now pipes raw RGB24 to ffmpeg instead of
writing a PNG per frame through ImageMagick (identical pixels; ~33 s to ~1 s here).

A second round trims what was left around the denoiser:

- **The denoise loop's buffers go back after the last step.** On `ggml_cuda` the
  pipeline now releases the reuse compute buffer the DiT graph grew and the CUDA
  attention and projection scratch before the decode. Previously they stayed
  allocated into the next request's 17 GB text encoder load. Where the driver backs
  allocations past local memory with host RAM, they took the memory that encoder's
  mapped file needs: a second request's text conditioning took 33 s instead of 50 s.
- **fc2 reads fc1's output directly.** Its projection applies the SwiGLU to fc1's
  `[gate | value]` rows as it narrows them to BF16, so the GLU node and its F32 result
  leave the graph.
- **The video VAE decoder is fused too.**
  - Its projections run on cuBLAS F16, the same F16 input ggml-cuda's own cuBLAS path
    converts activations to.
  - The qkv bias joins the attention prep (the VAE interleaves q, k and v per head).
  - w1's bias and the SwiGLU join w2's input narrowing.
  - out's and w2's biases join the layer scales in one residual kernel.
  - The tile loop's CPU passes (unpacking and blending) run in parallel.
  - A second request's decode took 32.9 s instead of 44.4 s. The decoded RGB is
    within 46-47 dB of the previous build, and the parallel tiling is bit-identical.

Same clip, whole requests to one server, measured back to back:

| Build | First request | Second request |
|---|---:|---:|
| After the changes above | 296.8 s | 283.8 s |
| + the second round | 277.4 s | 251.6 s |

A third round, measured later the same day on the same clip and server, leaves the
default output byte-identical to the second round's:

- **Weight uploads read the file instead of the mapping** (`ggml_ops_direct_read.cpp`).
  Unbuffered, sector-aligned reads on 8 threads go into a small pool of page-locked
  buffers, which are uploaded as they arrive. The page cache is bypassed, so the
  denoiser's pages are not evicted, and the pipeline's read-ahead of the encoder and
  denoiser files is skipped. The text encoder's upload went from 0.7 GB/s through the
  mapping to 2.8 GB/s, and text conditioning from 28-33 s to 8-10 s. This is
  implemented on Windows with `ggml_cuda`; elsewhere uploads are unchanged.
- **Device memory is the adapter's own.** Under WDDM, `cudaMemGetInfo` can count the
  shared system memory the driver may back allocations with. `TSGgml_DeviceMemoryInfo`
  now reports the adapter's dedicated memory less what is in use, so a full device
  stops showing room.
- **The VAEs leave the device only when the encoder would not fit.** Before the text
  encoder runs on `ggml_cuda`, the pipeline releases the video and audio VAEs only if
  the spare memory is less than the encoder file. Otherwise they stay, which keeps the
  second-round decode time.
- **The gated residual runs one block per token.** It looks up the segment's gate row
  once per block, and the segment lookup is unrolled. A denoising step went from
  22.4 s to 20.8 s.
- **Opt-in FP8 projections (`TS_H3_FP8_MATMUL`).** These run E4M3 operands through
  cuBLASLt with one power-of-two scale per operand, falling back to BF16/F16 for any
  shape without an FP8 kernel. They change the result, since E4M3 keeps 4 significant
  bits: the DiT's projection products come out 27-37 dB (31 on average) above their
  own rounding error. With `TS_H3_FP8_MATMUL=1` a step takes 16.4 s instead of 20.8 s.
  `vae` and `all` (the video VAE's F16 projections) are not measured end to end.

| Build | First request | Second request |
|---|---:|---:|
| + the third round | 223.4 s | 214.3 s |
| + `TS_H3_FP8_MATMUL=1` | 188.8 s | 181.0 s |

**Opt-in INT8 projections (`--diffusion-products int8`)** are the same idea for a GPU without
FP8 kernels (sm_80: A100, RTX 30). Each row of the merged weight and each token's
activations are rounded to int8 against their own peak, cuBLASLt multiplies them with an
exact int32 sum, and the sums times the two scales are the F32 product. A shape cuBLASLt
has no int8 kernel for runs on BF16.

Since 2026-12 the option holds the denoiser's block projections as rotated INT8 rows made once
at load (the ConvRot form of ComfyUI's `*_int8_convrot` files; see
[MiniMax-H3-Image](minimax-h3-image.md#int8-products-as-rotated-int8-rows)), on `ggml_cuda`
and `ggml_metal`, at any clip size: before, a short clip's products stayed as stored and the
option changed nothing (a 384x256, 22-frame clip made the same bytes with and without it). On
an RTX PRO 4000 Blackwell that clip's denoising step went from 0.46 s to 0.24 s (one request an
arm). On an A40 a 640x384, 22-frame clip (20 steps; one warm-up and two measured requests an
arm) steps in 0.48 s with the option, as it did before the rows (0.88 s by default;
stable-diffusion.cpp `--linear-type dit=i8` on the same GGUF 0.74 s), and frame 10 is 28.2 dB
(SSIM 0.890) from the default clip's where it was 20.7 dB (0.673). The rows are a byte a weight, 1.8 times a Q4_K file's; where they and a phase's memory do
not fit the device, the denoiser keeps its weights as stored and says so on stderr.
`minimax_h3_fl2va_pruned_int8_convrot.safetensors` and `minimax_h3_fl2va_pruned_w6a8.safetensors`
are accepted as `--model`.

`--diffusion-products int8-all` (the DiT and the VAE) does the same for the F16 projections of the
video VAE decoder, keeping the int8 rows of each weight on the device between tiles. On an
A100 80 GB the 196 tiles of a 1344x768, 124-frame clip took 11.6 s instead of 15.5 s (13.7 s
before the passes around the multiplies were folded, below), and the clip was 41 to 45 dB
PSNR from the F16 decode. A tile's int8 multiplies take 24 ms alone against 40 ms in F16.

Measured on an A100 80 GB (Linux, sm_80 build) with a 1344x768, 124-frame FL2VA clip and
the eight-step Turbo plug-in (39,844 tokens), warm server, times per DiT block from
`TS_H3_STAGE_PROFILE`:

| Projection (in x out) | BF16 multiply | INT8 multiply | INT8 with its rounding and scaling passes |
|---|---:|---:|---:|
| fc1, 5376 x 28672 | 50.3 ms | 31.8 ms | 41.0 ms |
| qkv, 5376 x 21504 | 39.2 ms | 24.6 ms | 31.9 ms |
| fc2, 14336 x 5376 (SwiGLU input) | 26.5 ms | 16.6 ms | 25.5 ms |
| out, 7168 x 5376 | 11.7 ms | 7.6 ms | 11.1 ms |

A denoising step went from 21.7 s to 20.2 s and a warm request from 203 s to 191-193 s
(three clips). The decoded clip is 30.6 dB PSNR from the BF16 route's and identical
between runs. The attention (cuDNN SDPA, 273 ms a block at this length) is unchanged
and is now two thirds of a step. ComfyUI's W6A8 H3 makes the same clip in 159-167 s on
that GPU; its int8 projections take 29.1, 22.6 and 8.9 ms for fc1, qkv and out, and its
attention 254 ms.

**The passes around an int8 multiply.** As first written, the route merged the LoRA into
the weight and rounded it on every call, read each token's activations twice to round
them, and ran a pass over the product to scale it back to F32. On a block's four
projections that was 30 ms beside 83 ms of multiplies. Three changes remove most of it,
and none changes a value: a clip is byte-identical with all three on or off.

- **A product stays int32 until it is read.** In the fused DiT and VAE graphs every
  projection's result has exactly one reader, a kernel of ours: q, k and v go to the
  attention prep, fc1 to fc2's rounding, out and fc2 to the gated residual (the VAE's to
  its scaled residual). Each applies the two scales as it loads an element, with the same
  two multiplications the pass made. The graph is checked before it runs
  (`h3_deferrable`): a product with any other reader, or more than one, is scaled as
  before. `TS_H3_INT8_DEFER=0` turns this off.
- **Activations are rounded in one pass.** A token's values wait in shared memory between
  finding the peak and rounding (57 KB for fc2's 14,336 values, which sm_80 and newer
  allow a block on request), so a row is read and its SwiGLU evaluated once.
  `TS_H3_INT8_ONE_PASS=0` turns this off.
- **The DiT's int8 rows are kept between steps** while 8 GB of device memory stays free.
  For H3's DiT that is 19 GB, which took the peak on the A100 from 30 GB to 49 GB. The
  rows are freed with the projection scratch after the last step and dropped whenever a
  weight or LoRA factor is uploaded again. From the second step on the LoRA merge and the
  rounding are skipped; the first step is half a second slower for the allocation.
  `TS_H3_INT8_KEEP_WEIGHTS=0` turns this off.

Per block on the same A100 and clip, with FlashAttention (`TS_H3_STAGE_PROFILE`):

| Stage | Before | After |
|---|---:|---:|
| fc1, 5376 x 28672 | 42.4 ms | 34.6 ms |
| qkv, 5376 x 21504 | 33.2 ms | 27.0 ms |
| fc2, 14336 x 5376 (SwiGLU input) | 26.3 ms | 23.0 ms |
| out, 7168 x 5376 | 11.4 ms | 9.5 ms |
| attention prep (now also scales qkv) | 3.4 ms | 4.8 ms |

| Products (measured as `TS_H3_INT8_MATMUL`, the option's earlier spelling) | Denoising step | VAE decode | Warm request |
|---|---:|---:|---:|
| `1` (`int8`), before | 19.1-19.2 s | 16.4 s | 177.9, 178.5 s |
| `1` (`int8`) | 18.1 s | 16.4 s | 169.8, 170.0 s |
| `all` (`int8-all`) | 18.1 s | 12.4 s | 165.7, 166.0, 166.6 s |

ComfyUI's template made the same clip in 157.5 and 162.5 s in the same session.

**FlashAttention-2 for the DiT attention (build option `TENSORSHARP_FLASH_ATTENTION`).**
PyTorch runs that attention on [FlashAttention-2](https://github.com/Dao-AILab/flash-attention)'s
forward kernel, which is faster than cuDNN's SDPA engine at this shape. A native build
configured with `-DTENSORSHARP_FLASH_ATTENTION=ON` fetches the pinned flash-attention and
CUTLASS sources, compiles the one kernel this model uses (head size 128, F16, no mask;
about a minute of nvcc) and runs the fused attention node's product on it, between the
same prep and widen passes and on the same F16 operands. It needs the cuDNN headers (the
node is the cuDNN one, and cuDNN still runs shapes the kernel does not cover, such as
the video VAE's 64-wide heads) and a GPU of sm_80 or newer. It is the default engine on
sm_8x only (below); `TS_H3_FLASH_ATTENTION=0` puts the attention back on cuDNN there, and
`TS_H3_FLASH_ATTENTION=1` asks for the kernel on a newer GPU.

On the same A100 and clip (39,875 tokens, 56 heads x 128), with `--diffusion-products int8`:

| Attention | Per block | Denoising step | Warm request |
|---|---:|---:|---:|
| cuDNN SDPA | 278-281 ms | 20.5-20.7 s | 188.0, 188.1 s |
| FlashAttention-2 | 251 ms | 19.1-19.2 s | 177.9, 178.5 s |

Alone on that GPU the kernel takes 245 ms, and its output is 73 dB above its difference
from a double-precision reference (36 sampled rows of 128), which is F16 rounding. The
two engines round differently, and eight denoising steps amplify that: the clips are
31.6 and 24.8 dB PSNR from the cuDNN ones (the same seeds), the size of change the int8
projections make. The option is off by default because it downloads sources at
configure time; it has been built with CUDA 13 on Linux only.

The kernel is Ampere code, and cuDNN has a Hopper engine. On an H100 NVL (sm_90 build, the
same clip, `--diffusion-products int8-all`) the kernel is the slower of the two, so a build with
it still runs cuDNN there unless `TS_H3_FLASH_ATTENTION=1`:

| Attention, H100 NVL | Per block | Warm request |
|---|---:|---:|
| cuDNN SDPA | 114 ms | 76.7, 77.1 s |
| FlashAttention-2 | 165 ms | 97.4, 97.4 s |

MiniMax-H3-Image shows the same on that GPU: a 4096x4096 picture with int8 projections
takes 13.7 s on cuDNN and 16.4 s on the kernel.

That A100 runs at its 300 W power cap during a step, and the cap sets the multiply
times: cuBLASLt's int8 fc1 takes 29.5 ms on constant operands at 1350 MHz and 35.6 ms on
random ones at 1125 MHz, so a kernel timed alone on easy data understates its cost here.

### Long-sequence attention on Metal

A 1280×768×107 first/last-frame clip on FL2VA is 34,991 packed tokens, and at that
length attention dominates each step. On an M5 Pro with `ggml_metal`, unchanged ggml
`a05c9922613c6a2230dbb1d0de679519ecafb4f0`, 20 steps and seed 42, the whole run
went from 11,553.8 s to 5,438.5 s (2.12×), about 570 s to 263 s per step. One
flash-attention call went from 8.05 s to 3.24 s:

- ggml-metal runs a long flash attention on its Metal 4 tensor-API kernel only when
  the key count is a multiple of 64. TensorSharp pads the keys with zero rows up to
  the next multiple and masks them, which leaves the attention unchanged (a masked
  key adds nothing to the softmax or the output). The padding applies only where
  the tensor API is live; `TS_METAL_FLASH_KV_PAD=0` turns it off for A/B runs.
- The mask needs a row per query, 2.45 GB at this length. Every row is the same, so
  the queries run in chunks that share one mask of about 4 MB.

The video VAE then decoded in 146–148 s. On `ggml_metal` the denoiser's weights and
its step's compute buffer are released before the decode (on the diffusion runtime the
denoiser declares it: it releases after every denoise on Metal). Without that, only 3.3 GB of the
38.3 GB Metal budget stayed free, and the decode could fail with
`kIOGPUCommandBufferCallbackErrorOutOfMemory`. For comparison, MLX's fused SDPA at
the same shape took 4.08 s per call in F32 and 1.68 s in F16; it was not adopted.
These are single runs on one machine, timed as the CLI reports a whole clip; the
before run's log is in `artifacts/minimax-h3/fl2v-face-investigation/` and the
after run's in `artifacts/minimax-h3/speed/hr/` (local validation evidence, not
committed).

### Multiple GPUs

`--layer-split N` (`cuda`, `ggml_cuda`) runs the denoiser's 50 blocks as whole-block stages, one a GPU,
balanced by weight bytes: each GPU holds its stage's weights and LoRA factors, the residual stream goes
from stage to stage through host memory in F32, and the text encoder, the VAEs and the token refiner stay
on the first GPU. It is a capacity mode: the stages run one after another, so a step is no faster than
one GPU that holds every block. `--tp N` (`cuda` only) shards every block Megatron-style: each GPU holds
heads / N of the stacked q, k and v, FFN / N of fc1's gate and value rows, and the matching input
columns of the attention output and fc2, whose partials are summed after each product (two exact F32
all-reduces a block, device-ordered over peer memory). The AdaLN projections, norms, patch projections,
final layer and heads are whole on every GPU; the token refiner runs on the first. A Turbo plug-in's
trunk factors are cut the same way (up rows for qkv and fc1, down columns for the output projection and
fc2). `N` must divide the heads and the FFN, and a row-parallel split must keep quantized blocks whole;
anything else is refused at load. `--tp` on `ggml_cuda` (its ranked runner takes no DiT regions) and
`--tp` with `--layer-split` are refused.

Measured on 2026-11-28 on two NVIDIA RTX PRO 4000 Blackwell (24 GB each, PCIe, no NCCL; ggml `bb877c0c`
unchanged, CUDA 13.2): `config/minimax-h3-fl2va.json`, 17 frames at 640x384, `--diffusion-seed 7`,
"a red fox trotting through falling snow, cinematic", one run each. Time is the denoising loop (in
parentheses the median step after the first, which also compiles and uploads); peak is
each GPU's used memory sampled every 0.5 s (the first GPU also holds the text encoder and the VAEs); PSNR
is over the 22 decoded frames:

| Backend, plug-in | 1 GPU | `--layer-split 2` | `--tp 2` | PSNR vs 1 GPU: split / TP |
|---|---:|---:|---:|---|
| `ggml_cuda` | 21.9 s (1.03 s), 16.4 GB | 22.0 s (1.01 s), 15.2 + 6.5 GB | refused | identical / - |
| `ggml_cuda`, Turbo 4-step | 6.4 s, 18.0 GB | 6.3 s, 15.2 + 7.2 GB | refused | identical / - |
| `cuda` | 110.0 s (5.42 s a step), 21.9 GB | 113.3 s (5.61 s), 16.6 + 6.6 GB | 62.5 s (2.93 s), 16.7 + 6.4 GB | identical / 42.0 dB |
| `cuda`, Turbo 4-step | out of memory | 24.9 s (5.88 s), 17.9 + 8.2 GB | 17.3 s (3.16 s), 18.2 + 8.4 GB | - / 40.8 dB against the split |

The stages give one GPU's frames byte for byte. `--tp 2` makes a direct-CUDA step 1.85x faster; its
frames differ from one GPU's in the order the partials are summed (the fox and its gait the same). The
Turbo plug-in does not fit one 24 GB GPU on `cuda` and runs over two. Direct CUDA is about five times
slower than `ggml_cuda` on this model on one GPU (110 s against 21.9 s), so where `ggml_cuda` fits, it
stays the faster choice; that gap is not addressed here. The two-GPU tests
(`MiniMaxH3DenoiserTests.WholeBlockStagesOnTwoCudaDevicesMatchOneDevice`,
`WholeBlockStagesOnTwoGgmlCudaGpusMatchOneGpu` and `TensorParallelOnTwoCudaDevicesMatchesOneDevice`, the
eight frozen cases each, two of them with a plug-in) pass on the same machine.

## Files

Five model files cooperate: two denoisers and three shared networks. The two
denoisers are **separate checkpoints, not settings**; TensorSharp chooses the
partition that matches each request when both files are present.

| File | Size | Source |
|---|---|---|
| `minimax_h3_fl2va_pruned-Q4_K.gguf` | 10.64 GiB | [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) — text + keyframes |
| `minimax_h3_ref2va_pruned-Q4_K.gguf` | 10.60 GiB | same repo — text + references |
| `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | 16.97 GiB | same repo — the text encoder, shared (`-Q2_K_M.gguf`, 12.20 GiB, pairs with a smaller denoiser) |
| `minimax_h3_video_vae_fp16.safetensors` | 5.21 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (also mirrored under `vae/` in the unsloth repo) |
| `minimax_h3_audio_vae_fp32.safetensors` | 0.61 GB | same repo — omit for silent video |
| `vocab.json`, `merges.txt`, `tokenizer_config.json` | ~4.2 MB | [MiniMaxAI/MiniMax-H3/processor](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe/processor) — the config downloads these pinned files beside the text encoder |

One denoiser plus the shared components occupies about 35.5 GB; both denoisers
and shared components occupy about 46.1 GB on disk. Device residency is handed
off between stages when needed; activation buffers, temporary weights and other
live contexts also contribute to memory use.

Companions resolve automatically next to the denoiser, or with `--video-vae`,
`--video-text-encoder`, `--audio-vae`.

The shipped config downloads the complete set on first run, including both mode-specific
denoisers. The loaded model chooses the matching checkpoint for each mode without restarting:

```sh
TensorSharp.Server.Host --config config/minimax-h3-fl2va.json # frames or references
TensorSharp.Cli         --config config/minimax-h3-fl2va.json --video-mode ref \
  --ref-image person.png --prompt "…" --output out.mp4        # references
```

The config names `"backend": "ggml_cuda"` (a `--backend` on the command line wins) and sets
22 frames at 24 fps. It leaves size to the model, so text-to-video
runs at 640×384 and a keyframe gets its
[recipe canvas](#sizes-and-settings). It leaves steps and guidance unset: a shipped
config has to parse on both hosts, and the two spell steps differently
(`--video-steps N` on the server, `--diffusion-steps N` on the CLI), while the
server takes no `--cfg` at all — so the model's own defaults apply.

> **The text-encoder GGUF carries no tokenizer.** The config fetches the pinned three
> files from the `processor/` folder of
> [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe/processor)
> beside the encoder — `vocab.json`, `merges.txt` and `tokenizer_config.json`. Manual
> installs can place them beside it or point `TS_VIDEO_TOKENIZER` at their folder. (The TensorAgent Mac app's single catalog entry also downloads all three; see
> [TensorAgent](../../TensorAgent/README.md).) Neither
> published GGUF has any metadata at all, so TensorSharp identifies H3 by its tensors
> rather than by an architecture string (arch keys `minimax-h3` / `minimax_h3` are
> accepted when a file does declare one).

> **`tokenizer_config.json` is the easy one to leave out, and pictures need it.** It
> alone defines `<|vision_start|>`, `<|image_pad|>` and `<|vision_end|>`; they are not
> in `vocab.json`. Without it each marker is split into ordinary pieces, the prompt
> comes out *longer* than the placeholders it was built from, and the one-to-one check
> after tokenizing — which only caught a shorter prompt — passed, so the vision features
> were written over the wrong positions and the clip quietly ignored the picture. A
> keyframe request, or a reference request with a photo or a clip in it, is now refused
> before the vision tower runs, with an error naming the file. Text-to-video never
> needed it, and neither do references that are all sound recordings: a soundtrack
> reaches the prompt only as its `<Audio N>:` label.

> **`--cfg 1.0` is required.** H3 is CFG-distilled and TensorSharp refuses other
> values. The model defaults to 20 steps. The smaller examples below describe
> supported requests; their presence is not a current perceptual-quality gate.

## Conditioning modes

| Inputs | Mode | Checkpoint |
|---|---|---|
| Text | `t2v` | FL2VA or Ref2VA |
| First photo | `i2v` | FL2VA |
| Last photo, with or without a first | `fl2v` | FL2VA |
| Reference images, clips or soundtracks | `ref` | Ref2VA |

`--video-mode` makes the choice explicit; otherwise inputs select it. Keep
`ref2va` in a reference checkpoint's filename. Requests mixing keyframes and
named references, or using the wrong checkpoint partition, are rejected.
The shared config includes both denoisers, so either conditioning mode works in one host.
Synthetic first/last-frame and canonical image-plus-audio reference runs have
completed. Natural-media reference quality, reference clips and broader prompt/
seed coverage remain unestablished.

```sh
TensorSharp.Cli --model minimax_h3_fl2va_pruned-Q4_K.gguf --backend ggml_metal \
  --image start.png --end-image end.png --video-mode fl2v \
  --prompt "A slow cinematic push-in" --diffusion-seed 42 \
  --width 640 --height 384 --video-frames 22 --diffusion-steps 20 --cfg 1.0 \
  --output morph.mp4

TensorSharp.Cli --config config/minimax-h3-fl2va.json --backend ggml_metal \
  --ref-image person.jpg --ref-audio song.wav --video-mode ref \
  --prompt "She performs on a small club stage" --diffusion-seed 42 \
  --width 640 --height 384 --video-frames 22 --diffusion-steps 20 --cfg 1.0 \
  --output stage.mp4
```

A keyframe is encoded both as a video latent and as Qwen3-VL vision features.
When the output aspect differs, it is centre-cropped to fit; leaving size unset
uses its aspect. Ref2VA references keep their own aspect and do not choose the
output canvas. `--ref-image` can repeat up to nine times. Each reference adds
vision/prompt or latent tokens to the same attended sequence.

`--ref-video` accepts a file or a frame directory. Pair its soundtrack separately
with `--ref-video-audio`, by index; use `--ref-audio` for standalone soundtracks.
Clips are sampled at 24 fps, fitted to the 17k+5 frame grid and capped by output
length. Standalone sound is resampled to 32 kHz stereo, capped or zero-padded to
the output duration, then floored to a whole 800-sample VAE hop. A reference
video's paired soundtrack uses that reference clip's duration. The inspected
SD baseline instead retains the full standalone reference soundtrack; identical
input files therefore do not automatically give matched reference context.
Temporary extracted frames are removed; supplied frame directories are preserved.

## Sizes and settings

- Spatial dimensions round up to multiples of 32. Text-to-video and named
  Ref2VA references default to 640×384; on Ref2VA a plain `--image` (how the
  Web UI attaches a picture) keeps that area at the image's aspect.
- i2v and fl2v keep the keyframe's framing, so with no size given the canvas
  comes from the first keyframe (the last one when it is the only one) by
  MiniMax's released recipe: its aspect at a 768-pixel short edge, under
  768×1344's area, each side on the nearest multiple of 32. A 3:2 photo gets
  1152×768, a 2:3 portrait 768×1152, 4:3 1024×768 and 16:9 1344×768, matching
  vllm-omni and sglang. Beyond 1:4 or 4:1 the aspect is clamped and the rest is
  centre-cropped. The video VAE downsamples 16× in each direction: fitted to
  640×384, a full-body photo leaves a face about 60 px tall, and an encode then
  decode alone already smears it, with no denoiser involved. Measured on such a
  photo as whole-frame VAE round trips: 27.6 dB at 640×384 and 29.5 dB on the
  1152×768 canvas a 3:2 first keyframe gives, where the face (compared by eye)
  survives. The recipe has about 2.4× (square) to 4.2× (16:9) the video tokens
  per frame of 640×384 (3.6× for 3:2), so it takes several times longer.
- An explicit `--width` and `--height` still win, and pin that size for every
  mode. A keyframe that is centre-cropped gets a warning saying how much of it
  is kept; one scaled further down than its own recipe canvas gets a warning
  naming that size. The TensorAgent app keeps the compact 640×384-area canvas
  until the recipe's peak memory is measured on its 32 GB tier.
- Frame counts round up to 5, 22, 39, 56, … (`17k+5`); the default is 22.
- H3 uses 24 fps, CFG 1 and its own Euler flow schedule. The default is 20 steps.
  A [Turbo plug-in](#turbo-plug-ins) replaces that schedule with the 8 or 4 steps
  it was distilled for.
  Wan-specific negative-prompt, sampler and guidance-cache options do not change H3.
- `--diffusion-seed` selects generation noise. `--seed` controls text sampling
  and is not the H3 noise seed.
- Video decode is spatially tiled and temporally chunked. Long-clip finiteness
  and perceptual quality still require current full-generation gates.

## Turbo plug-ins

LightX2V's Turbo LoRAs distill the FL2VA checkpoint to 8 or 4 transformer passes
instead of the base 20. TensorSharp ships them as two plug-in configs in
[`config/lora/`](../../config/lora/), which download their weights on first use:

```sh
TensorSharp.Cli --config config/minimax-h3-fl2va.json \
  --lora config/lora/minimax-h3-fl2v-turbo-8step.json \
  --prompt "A red fox walks through a quiet forest. Forest birds chirp." --output fox.mp4

TensorSharp.Server.Host --config config/minimax-h3-fl2va.json \
  --lora config/lora/minimax-h3-fl2v-turbo-8step.json
```

| Config | Plug-in and weights | Steps | Where the recipe comes from |
|---|---|---|---|
| `minimax-h3-fl2v-turbo-8step.json` | LightX2V Turbo 8-step (FL2V v1.0, 768p), `minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors` | 8 | The ModelTC/Minimax-H3-Turbo README: "8 NFE, video shift 6, audio shift 3" |
| `minimax-h3-fl2v-turbo-4step.json` | LightX2V Turbo 4-step (FL2V v1.2, 768p), `minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors` | 4 | **Inferred.** The README has no v1.2 row and the file records no shift, so the linspace grid and shift 6/3 of its 4-step v1.0 768p row are carried over. It stays labelled inferred until a shift A/B or the publisher settles it |

Both weights files come from
[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/a29e57d195f80ead07c89f89e55ecf2911e893c5)
at revision `a29e57d195f80ead07c89f89e55ecf2911e893c5`, 1,383,677,808 bytes each,
SHA-256-checked (the values are in [MODEL_DOWNLOADS.md](../../MODEL_DOWNLOADS.md)),
under Apache-2.0. They land in `minimax-h3/loras/` under the models root.

### The sampling contract

A plug-in samples N Euler steps on the endpoint-inclusive linspace grid
q_i = (N − i)/N, shifted by 6 for video and 3 for audio and ending in 0, at CFG 1
and strength 1. That is a different grid from the base checkpoint's
stable-diffusion.cpp schedule at shift 12, so a base run with fewer steps is not
the distilled schedule.

| Steps | Video sigmas (shift 6) | Audio sigmas (shift 3) |
|---|---|---|
| 8 | 1, 0.97674, 0.94737, 0.90909, 0.85714, 0.78261, 0.66667, 0.46154, 0 | 1, 0.95455, 0.9, 0.83333, 0.75, 0.64286, 0.5, 0.3, 0 |
| 4 | 1, 0.94737, 0.85714, 0.66667, 0 | 1, 0.9, 0.75, 0.5, 0 |

Every clip logs the plug-in, its recipe and both sigma lists
(`[lora] sampling recipe (...)`).

### Locked settings and refusals

The recipe is a contract, not a default. Steps, video flow shift, sampler and CFG
may be left unset (0) or repeat the plug-in's own values; any other value is
refused with a message that names the plug-in, never overridden.

| Where | What is checked | A contradicting value gives |
|---|---|---|
| CLI | `--diffusion-steps`, `--flow-shift`, `--sampler`, `--cfg` | One `Configuration error:` line and exit code 1, before anything downloads |
| Server startup | `--video-steps` | The same, before anything downloads |
| `--config` on either host | The merged options, before the config's own files download | The same; a refused run downloads nothing, not even the ~46 GB model set |
| A request | `"steps"`, `"flowShift"`, `"sampler"` (a `"cfg"` other than 1 is refused for every H3 model) | 400 on `/api/video-generate` and `/v1/videos/generations`; a `{done, error}` event on `/api/video-generate/stream` |
| Video Studio | A shot planned for another recipe | 409 `sampling_recipe_conflict`, and no job ([Video Studio](../video-studio.md#sampling-recipes)) |

Both hosts hold a plug-in inherited through `TS_LORAS` to the same checks when the
command line names none. For example, the 8-step plug-in with `--diffusion-steps 20`
stops with:

```text
Configuration error: --diffusion-steps 20 contradicts minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors: LightX2V Turbo 8-step (FL2V v1.0, 768p) samples exactly 8 steps on its own schedule. Drop --diffusion-steps or pass 8.
```

The plug-in itself is also refused, with the reason:

- on the Ref2VA checkpoint, recognized by `ref2va` in its file name (Ref2VA Turbo is
  not supported);
- as a bare `.safetensors`: H3 takes only the plug-in config, which declares the
  checkpoint partition and the contract;
- on another model, or as a Qwen-Image-2.1 plug-in on H3; two H3 plug-ins at once;
- with a negative `--lora-scale`;
- as `--lora <weights> --lora-config <plug-in config>` when the weights file is not
  the one that config names.

### How it is applied

- **Unmerged**, `y = W x + B (A x)`, on top of the quantized GGUF weights, with
  strength × alpha / rank folded into B. This is how the publisher's inference script
  applies it through PEFT (its `--fuse-lora` is off by default). Both files declare
  alpha 8 at rank 128, a scale of 0.0625; a loader that assumed alpha = rank would
  apply the update 16× too strong.
- **312 terms** (624 tensors): q, k, v, out, fc1 and fc2 in the 50 DiT blocks and the
  2 token-refiner blocks. The q/k/v updates land before the q/k RMSNorm and RoPE,
  fc1's before SwiGLU, and out's and fc2's after their projections. The Diffusers
  file stores fc1 as [value; gate]; the halves are swapped into the checkpoint's
  [gate | value] order.
- **Memory.** The factors take 1.38 GB as F16 on `ggml_metal` and `ggml_cuda` (a
  group with a value too large for F16 stays F32) and 2.77 GB as F32 on `ggml_cpu`.
  The tensor executors (`cpu`, `mlx`, `cuda`) hold the exact F32 factors as read
  (2.77 GB), unbalanced and unpadded.
- **Strength.** `--lora-scale` (default the config's 1.0) multiplies the update and
  must be ≥ 0. Any other strength than 1 logs that the schedule was distilled at
  strength 1. Strength 0 keeps every term with zero up factors, so each forward
  equals the base checkpoint's on the same input while the clip still samples the
  plug-in's schedule: an identity probe.
- **Canvas.** No default changes. Text-to-video still runs at 640×384 and keyframes
  take the [recipe canvas](#sizes-and-settings). The adapters were trained at 768p,
  so a clip whose short edge is not 768 logs one line saying so, and still runs.
- **Backends.** The denoiser's step program applies the adapter as `LoraLinear` regions
  (`y = W x + up (down x)` per slot: q, k and v are the three slots of the qkv
  projection) on every executor; on `ggml_cuda` a region over a Q4_K weight on a wide
  step is served as one K-concatenated cuBLAS product, and the `cpu` and `cuda` tensor
  executors add each part's update into its slot of the product in place. Which of them
  have run is listed below.

On the server the startup `--lora` applies to every clip, and a request cannot
choose plug-ins; send requests without `steps`, as the Web UI does
([API examples](../../TensorSharp.Server.Host/API_EXAMPLES.md#minimax-h3--video-and-native-32-khz-stereo-audio)).
[Video Studio](../video-studio.md#sampling-recipes) shows the recipe, fixes the step
count and binds each job to it. The [TensorAgent app](../../TensorAgent/README.md)
offers both plug-ins on the MiniMax-H3 entry for FL2VA clips, applied per clip in
chat and in Studio, and never sends steps, a flow shift or a sampler.

### Turbo validation status

Recorded for this change on 2026-10-17, against unchanged ggml
`a05c9922613c6a2230dbb1d0de679519ecafb4f0` on an Apple M5 Pro:

- **Contracts and hosts.** Managed CPU tests cover the manifests, the recipe and
  sigma grids, every refusal above on the CLI, the server, `--config`, the request
  routes and Studio, and process tests in which each refusal prints one
  `Configuration error:` line, exits 1 and starts no download.
- **Native helpers** (`eng/validation/minimax-h3-lora.cpp`, ctest `minimax-h3-lora`; retired
  with the native DiT on 2026-11-25, the runtime's LoRA regions are covered by
  `MiniMaxH3LoraParityTests`)
  on `cpu` and `metal`: the stacked q/k/v shrink, the folds, the split fc1 and the
  zero-up identity are bit-equal, and a rank-0 adapter builds the unchanged graph.
- **Synthetic two-block parity** with tiny random weights through the real code:
  direct CPU with the plug-in matches a GGUF with the update merged in at relative
  error ≤ 1.3e-7 in five cases, while a merge without the fc1 half swap differs by
  0.17. Native `ggml_cpu` against direct CPU: ≤ 3.0e-7 with the explicit softmax and
  ≤ 2.05e-4 with flash attention's F16 K/V. `ggml_metal`: ≤ 5.0e-4, update cosine
  ≥ 0.9999993. Strength 0 is bit-identical to no plug-in on `ggml_cpu`, `ggml_metal`
  and direct CPU. The fixture's head size of 8 keeps Metal off its flash kernel, so
  that kernel has not run with an adapter.
- **The real adapter files** on CPU: both load as 624 tensors and 312 terms at rank
  128 and scale 0.0625, and Ref2VA refuses them. Block 10's rows match the
  publisher's ComfyUI-format twins bit for bit
  (`InferenceWeb.Tests/Fixtures/MiniMaxH3/turbo-comfy-reference-rows.json`), which
  pins the fc1 half swap and the stacked q/k/v layout against data rather than
  against TensorSharp. Packing took 0.7 s as F32 (2.77 GB) and 0.5 s as F16 (1.38 GB).

Measured on `ggml_metal` with the real weights (one run each, so a sample rather
than a benchmark):

- **Step-0 identity** (384×256×22, seed 42). Turbo-8 at `--lora-scale 0` gives a
  first-step video velocity bit-identical to base H3; both runs start at σ = 1. The
  audio velocity differs by design: the plug-in moves the video shift from 12 to 6,
  which rescales the audio carrier. At strength 1 the update moves the video velocity
  to cosine 0.943 against base.
- **Wall clock.** FL2VA with a first and a last keyframe, 1280×768×107 (34,991 packed
  tokens), seed 42:

  | Run | DiT steps | s/step | VAE decode | Total |
  |---|---:|---:|---:|---:|
  | Base, before the attention fix | 20 | ~570 | — | 11,553.8 s |
  | Base | 20 | 262.8 | 148.0 s | 5,438.5 s |
  | Turbo-8 | 8 | 264.7 | 146.6 s | 2,298.7 s |
  | Turbo-4 | 4 | 264.7 | 146.2 s | 1,238.6 s |

  The unmerged adapter costs under 1% per step. Peak memory with an adapter was not
  measured. A base step leaves 3.3 GB of the 38.3 GB Metal budget free, and the
  adapter adds 1.38 GB of F16 factors.
- **Quality on the 768p keyframe canvas** (the same runs, judged by eye on full-size
  frame crops, plus whole-frame statistics):
  - Faces stay sharp and undistorted in both Turbo clips, mid-clip and next to the
    pinned last frame, and the prompted gesture reads more clearly than in base.
  - The clips drift from base 20 as a distilled model should. Mean whole-frame PSNR
    against it is 17.5 dB for Turbo-8 and 19.8 dB for Turbo-4. For scale, base runs
    before and after the attention fix agree at 41.6 dB.
  - Most of the difference is the transition between two dissimilar keyframes: base
    dissolves around frame 13, while both Turbo variants hold the first frame and cut.
  - Turbo is somewhat more saturated (mean 0.20 against 0.17) and moves more (mean
    frame-to-frame change 7.3 and 5.1 against 2.0). Its soundtrack is louder (RMS 0.21
    and 0.25 against 0.15).
- **4-step shift A/B** (video shift 6 against 12, same keyframes and seed). Both are
  clean and close to each other: 19.8 against 19.3 dB against base 20, saturation
  0.197 against 0.199, motion 5.1 against 5.3. One seed does not decide between them,
  so the 4-step recipe stays inferred. It keeps shift 6, the value the published 768p
  rows use.

Not run, so not validated:

- Text-to-video at 640×384 with either plug-in, and more than one seed.
- Real-weight update parity of `ggml_metal` against direct `mlx`.
- `ggml_cuda`, direct `cuda` and `mlx` with an adapter, the TensorAgent app, and a
  Diffusers + PEFT reference velocity, which has no local reference to run.

Logs and reports are in ignored `artifacts/minimax-h3/turbo-*` and
`artifacts/minimax-h3/lora-native/` (local validation evidence, not committed).

## HTTP API

Three routes share one parser: `POST /api/video-generate`,
`POST /api/video-generate/stream` (same body, SSE progress ticks) and the
OpenAI-shaped `POST /v1/videos/generations`.

```sh
curl -s localhost:5000/api/video-generate -H 'content-type: application/json' -d '{
  "prompt": "a red fox trotting through falling snow, cinematic",
  "width": 640, "height": 384, "frames": 22, "steps": 8, "cfg": 1.0,
  "imagePath": "card.jpeg", "videoMode": "i2v"
}'
```

Reference conditioning uses the same route against the Ref2VA checkpoint:

```sh
curl -s localhost:5000/api/video-generate -H 'content-type: application/json' -d '{
  "prompt": "the same woman sits at a table in a sunlit cafe by a window, wide shot",
  "width": 640, "height": 384, "frames": 22, "steps": 20, "cfg": 1.0,
  "referenceImages": ["person.jpg", "bottle.png"], "videoMode": "ref"
}'
```

Returns `{ ok, url, audioUrl, audioMuxed, width, height, frames, fps, seed, codec, elapsedSeconds }`.
`audioUrl` is null when the model produced no track; `audioMuxed` says whether the MP4
carries the soundtrack as well ([below](#audio-output)). The full field set is `prompt`,
`width`, `height`, `frames`, `steps`, `cfg`, `fps`, `seed`, `flowShift`,
`imagePath` (or inline base64 `image`), `videoMode`, `generateAudio`, `endImage`, `continueFromVideos`,
`referenceImages`, `referenceVideos`, `referenceAudios`, `referenceVideoAudios`;
the Wan fields `negativePrompt`, `sampler`, `cfgCacheStride` and `cfg2` are
accepted and ignored by H3. Most of them are **camelCase only** —
`videoMode`, `generateAudio`, `endImage`, `continueFromVideos` and the four `reference*` lists are the
only ones that also accept a snake_case spelling (`video_mode`, `generate_audio`,
`end_image`, `continue_from_videos`, `reference_images`, …), and camelCase wins when both are present.
Sending `image_path` or `flow_shift` is silently ignored rather than rejected, so
prefer camelCase everywhere. `referenceVideoAudios` pairs **by index** with
`referenceVideos`, the same positional rule `--ref-video-audio` follows. `imagePath` / `endImage` /
`referenceImages` name files previously uploaded through `/api/upload`; paths
outside the upload directory are rejected. `/v1/videos/generations` shares the same
parser, so the same fields accept snake_case there too (`video_mode`,
`reference_images`, …); it returns `audio_url` rather than `audioUrl`, and no mux flag.

`continueFromVideos` takes one or two previously uploaded video files and uses their
exact final frames as the new take's first frame and, optionally, its last frame. The
first clip starts the take; the second clip's ending pins the take's end. This uses
FL2VA frame conditioning; `referenceVideos` continues to provide full-clip Ref2VA context.

A model rejection — the wrong checkpoint for the mode, or keyframes together with
references — comes back as a **400 carrying the model's own message**, not a generic
500, so the file to load instead is in the response body.

`GET /api/models` answers with a `video` object (null for every non-video model)
carrying `family` (`minimax-h3`), `supportsAudio`, `supportsImageConditioning`,
`supportsEndImageConditioning`, `supportsReferenceConditioning` and
`maxReferenceImages`. That is how the Web UI decides whether to offer a first frame,
a last frame or up to nine references, instead of pattern-matching an architecture
string.

### Audio output

The soundtrack is always written as a sidecar WAV beside the MP4. The desktop
provider muxes audio when FFmpeg is available; its OpenCV/OS fallback writes
video alone and reports `audioMuxed: false`. To combine the sidecar manually:

```sh
ffmpeg -i fox.mp4 -i fox.wav -c:v copy -c:a aac fox_with_audio.mp4
```

Where the encoder can mux — AVAssetWriter on Apple, which is what the
[TensorAgent Mac app](../../TensorAgent/README.md) writes with — the MP4 also carries the
soundtrack as an AAC track (2 channels, 32 kHz, 128 kbit/s) with the index at the front
of the file, and the reply says `audioMuxed: true`. Codec differences are included when comparing exported soundtracks.

`--no-audio` (`"generateAudio": false`) skips the audio decode entirely, saving the
audio VAE's time and memory; video-only models ignore it.

## Architecture

Recorded here because none of it is inferable from the checkpoints, which carry no
metadata. Cross-checked against stable-diffusion.cpp, the upstream reference
PyTorch, and the GGUF tensor tables.

### Diffusion transformer

50 blocks, ~19.3 B parameters, single-stream: text, conditioning frames, target
audio and target video are ONE sequence under full bidirectional attention. There
is **no cross-attention**.

| | |
|---|---|
| hidden | 5376 |
| attention | 56 heads × 128 = **7168 inner**, wider than the 5376 residual stream |
| MLP | SwiGLU, gate first |
| patch | (t, h, w) = (1, 2, 2); video 24 ch → 96-element patch |
| audio | 32 ch, one token per latent frame per stereo channel |

Within a token the 96 video values are **channel-major, patch-minor**
(`c*4 + ky*2 + kx`). The transposed order has identical statistics and silently
scrambles every token.

**AdaLN** uses a learned curve table, not a timestep MLP: `adaln_t_table` is
`[8, 1025]`, interpolated at the timestep, and one `Linear(8 → 96768)` per block
emits 6 modulation vectors for each of 3 modalities (0 = visual, 1 = text,
2 = audio). A token run picks `timestep*3 + modality`.

**RoPE** is 3-axis with a learned 16-entry `inv_freq`, so 96 of 128 head dims
rotate. Positions are **continuous floats**: time is measured in audio-latent units
(1/40 s) so both streams share one timeline, and the spatial axes are normalized by
the frame's geometric mean extent.

### Text refinement and the dual audio schedule

The two text-refiner blocks use bidirectional QK-normalized attention **without
RoPE**. The later packed trunk applies the continuous three-axis positional table.
Earlier TensorSharp and fixture-oracle code incorrectly rotated the refiner;
those DiT outputs are superseded.

Video uses shift 12 and audio shift 3. The sampler carries
`carrier = (sigma_video / sigma_audio) * physical_audio`. Before DiT, the pipeline
restores physical audio. The DiT component still returns the raw prediction
multiplied by the negative shift derivative, as its component oracle specifies.
The sampler converts that prediction into a carrier velocity, including the
noise-cancelling drift term. At the final endpoint it multiplies the carrier by
`audioShift / videoShift` before the VAE's channel mean/std normalization.

At sigma 1 with shifts 12/3, one Euler step simplifies to
`physical_clean = physical_input + raw_prediction`. Independent trajectory,
custom-shift and nonzero clean-endpoint tests cover these conversions.

### Text encoder

Qwen3-VL-32B truncated to 50 language layers **with the final norm removed** — the
DiT consumes the raw layer-50 hidden state, whose massive-activation outliers
(absmax ~15 000) are load-bearing rather than a bug. **There is no chat template**:
the prompt is the raw text. Applying one shifts every hidden state.

### Vision tower

Ref2VA's reference pictures, keyframe conditioning and MiniMax-H3-Image's edits pass through the
Qwen3-VL-32B vision tower stored in the text encoder's GGUF: 27 blocks of 1152 (16 heads of 72),
a 2 x 2 merger to 5120 and DeepStack mergers after blocks 8, 16 and 24 (5, 11 and 17 in a 24-block
tower), all BF16 under the Hugging Face `visual.*` names with no metadata. It is the Qwen-VL
family's graph tower (`QwenVLVisionTower.FromMiniMaxH3`, which maps the names, splits the Conv3d
patch kernel into its two temporal slices and reads the sizes from the shapes), one graph program
on every executor; `MiniMaxH3VisionEncoder` keeps H3's sizing rules and pixel mapping (channel
first, clamped to [0, 1], then to [-1, 1]). The product weights stay in the encoder file's mapping
on `ggml_metal`, `ggml_cuda`, `mlx`, `cuda` and `cpu`; `ggml_cpu` and `ggml_vulkan` hold F32 copies
(ggml-cpu's BF16 products round the activations to BF16). Per backend:

- `cuda`: F32 activations in every product over the mapped BF16 weights (the retired direct
  engine's pedantic F32 GEMM) and TensorSharp's tensor-core vision attention, as the per-op tower ran.
- `ggml_cuda`, `ggml_metal` and `mlx`: the patch product with F32 operands (ggml-cuda multiplies F32
  weights at TF32, ggml-metal's matrix kernel rounds F32 to F16, M5's MLX GEMM truncates to TF32);
  on a 576 x 704 photograph the rounded patch product alone put the rows 1.5e-2, 1.1e-2 and 1.1e-2
  from the reference instead of 3.9e-3, 6.6e-3 and 5.9e-3. The rest is the Qwen-VL towers'
  arithmetic on those backends.
- `mlx`: the program finishes each block before it builds the next (a waiting boundary), which holds
  0.4-1.5 GB less than building ahead at the same speed.

Measured against transformers' `Qwen3VLVisionModel` in F32 with the same weights and pixels
([`eng/minimax-h3-vision-reference.py`](../../eng/minimax-h3-vision-reference.py)), median of five
encodes after one, relative L2 distance of the merged rows (the DeepStack rows track it). To
reproduce one cell, `benchmarks/VisionEncoderBench` with `TS_VBENCH_TYPE=minimax-h3` (and
`TS_VBENCH_MMPROJ` the text encoder's GGUF) times the encode and writes the pixels it read
(`TS_VBENCH_PIXELS_OUT`) and the rows (`TS_VBENCH_DUMP`, the layout `TS_QWEN_VISION_DUMP` writes in a
run); the script turns the pixels into the reference rows and
`eng/validation/compare-vision-embeddings.py --width 5120` compares the two.

| Machine, backend | 576 x 704 (1,584 patches) | 1024 x 1024 (4,096) | 1792 x 1344 (9,408) |
|---|---|---|---|
| A40, `ggml_cuda` | 134 -> 122 ms; 3.0e-2 -> 3.3e-3 | 346 -> 271 ms; 2.0e-2 -> 2.7e-3 | 813 -> 560 ms; 3.9e-2 -> 5.4e-3 |
| A40, `cuda` | 198 -> 160 ms; 1.3e-3 -> 1.3e-3 | 522 -> 401 ms; 1.1e-3 -> 1.2e-3 | 3,274 -> 975 ms; 1.7e-3 -> 1.6e-3 |
| M5 Pro, `ggml_metal` | 219 -> 189 ms; 1.2e-2 -> 6.6e-3 | 887 -> 766 ms; 4.4e-3 -> 4.3e-3 | 3,455 -> 3,156 ms; 8.1e-3 -> 7.7e-3 |
| M5 Pro, `mlx` | 236 -> 196 ms; 1.1e-2 -> 5.9e-3 | 709 -> 659 ms; 4.4e-3 -> 4.3e-3 | 2,621 -> 2,533 ms; 7.6e-3 -> 7.7e-3 |
| M5 Pro, `cpu` | 2,903 -> 2,516 ms; 4.4e-5 -> 5.0e-5 | 10,232 -> 8,890 ms; 2.3e-5 -> 2.9e-5 | 38,460 -> 27,556 ms; 6.1e-5 -> 9.7e-5 |
| M5 Pro, `ggml_cpu` | 23,579 -> 3,248 ms; 3.0e-2 -> 2.8e-3 | 62,040 -> 10,261 ms; 2.1e-2 -> 1.8e-3 | not run |

Each cell is the per-op tower it replaced, then the graph tower (ggml `bb877c0c`, unchanged). Device
memory on the A40 is within 0.2 GB of the per-op tower's and host memory lower. On the M5 Pro the
process's peak footprint for the 4,096-patch encode is 1.56 GB on `ggml_metal` (1.23 before), 2.84
on `mlx` (2.01), 1.66 on `cpu` (1.30) and 3.82 on `ggml_cpu` (1.08: the F32 copies).

End to end, each run once per tree in alternation (A40 runs twice): a two-picture
MiniMax-H3-Image edit at 1024 x 1024 and a 640 x 384 x 22, 8-step Ref2VA clip. The vision phase of
the edit takes 1.49-1.53 s on `ggml_cuda` where the per-op tower took 1.15-1.29 (its first encode
uploads the tower's 1.2 GB again each time the conditioner opens it; the edits, 43.4-45.7 s, are
within run-to-run spread) and 1.81 s on `cuda` (2.20). Ref2VA's conditioning phase is 5.5 s on
`ggml_cuda` (5.1-6.0), 9.1-9.2 s on `cuda` (8.6-9.3) and 1.65 s on `ggml_metal` (1.52); the clips'
totals are within run-to-run spread on all three. Peak device memory changes by under 0.1 GB, peak
wired memory on the Mac not at all; the Mac process's peak footprint is 0.4-0.7 GB higher. The
pictures and clips differ from the per-op tower's (18.5-31.4 dB PSNR; reruns of one tree are bit
identical), as different conditioning rows do, and are equivalent on inspection. Not covered:
`ggml_vulkan` (no device), MLX end to end (the 17 GB text encoder is over this Mac's MLX limit for
wired memory) and `MiniMaxH3VisionOracleTests` (its stable-diffusion.cpp fixtures are not in the
repository; the test returns early without them). `MiniMaxH3VisionTowerTests` checks the loader
against a double-precision reference on synthetic 24-block towers in H3's layout on every executor.

### Video VAE

16× spatial, 4× temporal. The decoder is a **pure 36-layer transformer** — no
deconvolutions. Each latent voxel is one token, and a final `Linear(2048 → 3072)`
plus depth-to-space does the whole upsample in one step.

Decoding is **tiled at 256 px, and that is a correctness requirement, not an
optimization**: the decoder's RoPE coordinates are length-normalized over whatever
extent it is handed, and it only works over the extent it was trained on. Decoding
a 640×384 frame in one call produces visibly sheared output even though every
individual tile is exact.

The encoder is a causal 3-D CNN, but for the single frame image conditioning needs,
the causal padding is two leading *zero* frames — so only the last temporal slice
of each kernel contributes and the network reduces **exactly** to 2-D convolutions.

### Audio VAE

DAC/BigVGAN, 32 latent channels → stereo 32 kHz. Upsample rates {5,5,2,2,2,2,2}
multiply to 800, and 32000/800 = the 40 Hz latent rate. Uses alias-free snake
activations: every nonlinearity is wrapped in a 2× upsample / activate / 2×
downsample sandwich so it cannot fold high frequencies back into the band.

Like the video latent, the audio latent is **un-normalized before it is decoded**. The
denoiser works in a whitened space, so each channel plane is mapped back with
`x * latents_std + latents_mean` on its way into the decoder, and a reference
soundtrack's encoded latent is whitened the opposite way before the denoiser sees it.
`latents_std` averages about 1.9, so skipping the step gives neither silence nor noise
but a track that is spectrally plausible and merely wrong.

## Environment variables

| Variable | Scope |
|---|---|
| `TS_H3_CUDA_F32_BANDS` | Direct CUDA H3 quantized projections (the denoiser's step on the CUDA tensor executor, and the encoders and VAEs): default pedantic F32 bands; `0` selects legacy F32 kernels, `1`/`tf32` opts into approximate large TF32 products |
| `TS_H3_CUDA_MAPPED_VAE_WEIGHTS=1` | Opt-in direct CUDA mapped F16 VAE weights; cold/warm tradeoff above |
| `TS_H3_CUDA_BF16_PEDANTIC` | Pedantic F32 for H3 BF16 dense projections by default; `0` restores the historical TF32 approximation |
| `TS_VIDEO_READAHEAD=0` | Disables the `ggml_cuda` text-encoder read-ahead (concurrent reads ahead of the upload's page warming); shared with LTX 2.5 |
| `TS_VIDEO_READAHEAD_WORKERS` | Readers for that read-ahead, 1–32; default 16 on Linux, 1 elsewhere |
| `TS_H3_TE_GROUP` | Optional grouped native text-encoder trunk; off by default |
| `TS_METAL_FLASH_KV_PAD=0` | Turns off the key padding that puts long `ggml_metal` flash attention on the tensor-API kernel ([above](#long-sequence-attention-on-metal)); for A/B runs |
| `TS_H3_UPLOAD_PREFAULT` | Native CUDA bulk page-prefault policy: automatic half-memory/cgroup guard; `0` disables, `1` forces; final default coverage is recorded above |
| `TS_H3_UPLOAD_WORKERS` | Native bulk-prefault workers (1–8, default 8); distinct from the pipeline's denoiser file-read streams |
| `TS_H3_UPLOAD_PROFILE=1` | Native weight-upload and graph-compute diagnostics; record separately from trace-free performance runs |
| `TS_H3_CUDNN_ATTENTION=0` | `ggml_cuda`: keeps every attention on ggml's flash-attention kernel instead of cuDNN's fused SDPA ([below](#long-clips-on-ggml_cuda)); `TS_H3_CUDNN_ATTENTION_VERBOSE=1` prints the cuDNN plans and declines |
| `TS_H3_FLASH_ATTENTION` | `ggml_cuda`, builds with `-DTENSORSHARP_FLASH_ATTENTION=ON` only: `0` keeps the DiT attention on cuDNN's SDPA instead of FlashAttention-2, `1` uses FlashAttention-2 on a GPU newer than sm_8x too. Unset: FlashAttention-2 on sm_8x, cuDNN on newer GPUs |
| `TS_H3_CUBLAS_MATMUL=0` | `ggml_cuda`: keeps the DiT's wide Q4_K projections on MMQ instead of cuBLAS BF16; `TS_H3_CUBLAS_MIN_ROWS` (default 1024) is the token threshold |
| `TS_H3_FUSED=0` | `ggml_cuda`: runs the denoiser program's diffusion-transformer regions as their unfused ops, and builds the unfused VAE graphs |
| `TS_H3_LINEAR_TRACE_FILE` | Direct CUDA: appends one JSON line per H3 projection (its route and shapes); a synchronizing diagnostic, excluded from formal timings |
| `TS_H3_CUDA_F32_PRODUCTS=1` | `ggml_cuda`: runs the denoiser step's weight products (F32/F16/BF16 weights and LoRA factors, and Q4_K/Q5_K/Q6_K/Q8_0 weights dequantized per call without rounding; the attention's own products excluded) on TensorSharp's F32 GEMM over a pedantic cuBLAS handle instead of ggml-cuda's TF32 cuBLAS and the BF16, int8 or MMQ routes. Off by default (a reference to measure those routes against, several times slower a step); on the all-F32 LoRA parity fixture the native-vs-direct-CPU floor went from 6.08e-4 to 8.07e-6. A product that cannot take the path is named once on stderr and runs on ggml |
| `TS_H3_DIRECT_READ=0` | `ggml_cuda` on Windows: uploads weights from the mapping instead of reading the file unbuffered; `TS_H3_DIRECT_READ_THREADS` (1–32, default 8) is the reader count |
| `TS_H3_FP8_MATMUL` | `ggml_cuda`: opt-in FP8 (E4M3) projections through cuBLASLt; `1` for the DiT, `vae` for the video VAE, `all` for both. Changes the output |
| `TS_H3_INT8_MATMUL` | **Removed** (stage S10, design D4): the option `--diffusion-products` (config key `diffusion-products`, variable `TS_DIFFUSION_PRODUCTS`) replaces it, `int8` for the DiT's projections (the variable's `1`), `int8-all` with the VAE decoders' too (its `all`); its `vae` alone has no replacement. Both hosts refuse to start with it set. The option also covers Qwen-Image-2.1's Q4_K projections on cuBLAS and MiniMax-H3-Image's BF16 ones ([its card](minimax-h3-image.md)). Changes the output |
| `TS_H3_INT8_DEFER=0`, `TS_H3_INT8_ONE_PASS=0`, `TS_H3_INT8_KEEP_WEIGHTS=0` | `ggml_cuda` with `--diffusion-products int8` or `int8-all`: scale every int8 product to F32 with its own pass, round activations in two passes, round the DiT's weights on every call. The output is the same either way; the switches are for A/B timing and for a device short of memory |
| `TS_H3_STAGE_PROFILE=1` | Synchronizing per-stage timings inside the fused CUDA attention and GEMM nodes, printed when the scratch is released; exclude from formal timings |

The switches of the retired pipeline and DiTs (`TS_H3_PHASE`, `TS_H3_TRACE`,
`TS_H3_DIT_LAYERS`, `TS_H3_DIT_TRACE_DIR`, `TS_H3_DUMP_VEL_V` / `_A`, `TS_H3_PREFAULT`,
`TS_H3_PREFAULT_THREADS`, `TS_H3_KEEP_RESIDENT`) were removed with it: both hosts refuse
to start with one set and say what replaces it. The runtime logs every phase's and every
step's time (`[diffusion]` lines) without a switch, reads the denoiser file ahead of its
upload after the text encoder runs, and its residency plan decides what stays on the
device.

## Reproducing validation

Use `eng/validation/minimax-h3-oracles.py` to select an actual backend and reject
missing inputs, skipped cases or incomplete counts:

```sh
python3 eng/validation/minimax-h3-oracles.py --backend cuda \
  --models /path/to/minimax-h3 --primitives --output artifacts/h3/cuda-primitives
python3 eng/validation/minimax-h3-oracles.py --backend ggml_cpu \
  --models /path/to/minimax-h3 --output artifacts/h3/ggml-cpu-components
```

Regenerate independent component fixtures with the scripts in
`InferenceWeb.Tests/tools/`. DiT fixture generation must use the corrected
no-RoPE refiner. `MiniMaxH3GeometryTests` and `MiniMaxH3NoiseTests` cover geometry,
carrier conversions and independently generated SD Philox vectors.

`eng/validation/minimax-h3-generation.py` runs matched CLI inputs with explicit
seed, sigma list and SD CUDA RNG, records dependency revisions, binary hashes,
actual hardware and source cleanliness, and checks geometry, samples and finite
media. Its structural pass is **not** a quality-parity pass. It supports the small
smoke and a separate 640×384×22/eight-step case; use `--steps 20` for the default
schedule. `minimax-h3-canonicalize-reference-audio.py` creates an explicit common
PCM16 reference and provenance manifest for conditioning comparisons. A short
source can still be padded differently by the engines, so inspect effective
reference lengths as well as file hashes.

`minimax-h3-sdcpp-trace.cpp` uses the public eval callback and links unchanged
baseline objects. `minimax-h3-refiner-reference.py` and
`minimax-h3-full-dit-reference.py` arbitrate exact saved inputs with PyTorch F32;
`minimax-h3-endpoint-arbitration.py` runs those endpoints through the real stereo
VAE and PCM16. Trace downloads/callbacks are excluded from formal timings.

Logs, reports and snapshots stay in ignored `docs/validation/minimax-h3/` or
`artifacts/minimax-h3/`. Reusable tools and required test fixtures remain in
`eng/` and `InferenceWeb.Tests/Fixtures/`. Unrun workloads are recorded as pending,
not as passing coverage. See [the validation workflow](../../eng/validation/README-minimax-h3.md)
for reproduction commands and the current evidence index.
