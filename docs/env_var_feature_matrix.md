# Environment Variable x Feature Matrix

[English](env_var_feature_matrix.md) | [中文](env_var_feature_matrix_zh-cn.md)

This document is the curated runtime-flag reference used by
[`TensorSharp.TestMatrix`](../TensorSharp.TestMatrix/README.md). It focuses on
environment variables that materially change correctness, throughput, memory
use, or model routing for real inference workloads.

The code source of truth is
[`TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs`](../TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs).
The default sweep list is configured in
[`TensorSharp.TestMatrix/Defaults/matrix-config.json`](../TensorSharp.TestMatrix/Defaults/matrix-config.json).

## How TestMatrix Uses This

- Every applicable `(model, backend, feature)` cell first runs a **baseline**
  case with no forced sweep variable.
- For each selected env var, the runner creates one case per listed value and
  passes only that variable to the `TensorSharp.Cli` subprocess.
- Before each subprocess starts, inherited `TS_*`, `GDN_*`, `QWEN35_*`,
  `FUSED_*`, `KV_CACHE_DTYPE`, `MAX_CONTEXT`, `MAX_TOKENS`,
  `VIDEO_MAX_FRAMES`, and `VIDEO_SAMPLE_FPS` variables are scrubbed so the
  matrix value is authoritative.
- `--env-vars none` disables sweep cases. If a config file has an empty
  `default_env_vars` list and the CLI does not override it, the runner uses all
  registered `EnvVarMatrix.All` entries — each still only where it applies.

The "Runtime baseline" column below describes the behavior when the variable is
unset. The "Swept by default" column describes the current default config, not
the full set of registered variables.

DiffusionGemma is currently outside the registered TestMatrix feature catalog:
there is no diffusion prompt type, no diffusion-specific env sweep, and inherited
`DIFFUSION_*` variables are not scrubbed by the runner. Use explicit model
configs plus a dedicated feature/env registration before treating diffusion
results as part of the standard matrix.

## Continuous Batching / Batched Forward

The legacy Nemotron-H model (`NemotronModel`) was removed in 2026-11 (Nemotron-H runs on the shared decoder runtime on
every backend); its switches `TS_NEMOTRON_MAMBA2_BATCHED_NATIVE`, `TS_NEMOTRON_MAMBA2_NATIVE_PREFILL_MIN_TOKENS`,
`TS_MAMBA2_PREFILL_CACHE_MB`, `TS_NEMOTRON_ATTN_SCORE_BUDGET_MB`, `TS_NEMOTRON_MOE_PREFILL_BATCHED_MIN_TOKENS`,
`TS_NEMOTRON_MULTIMODAL_WARMUP`, `TS_NEMOTRON_MULTIMODAL_WARMUP_TILES` and `TS_TP_SNAPSHOT_TRACE` now stop the server or
CLI at startup with a message naming the change. `TS_NEMOTRON_IMAGE_MAX_TILES` and `TS_NEMOTRON_AUDIO_MMPROJ` still apply.

The legacy GPT-OSS model (`GptOssModel`) was removed in 2026-11 (GPT-OSS runs on the shared decoder runtime on every
backend); its switches `TS_GPTOSS_FUSED_DECODE_MAX_CTX`, `TS_GPTOSS_FUSED_ATTN_MAX_SEQ`, `TS_GPTOSS_PREFILL_F16` and
`TS_GPTOSS_PREFILL_CHUNK` now stop the server or CLI at startup with a message naming the change. GPT-OSS prompt steps
follow `TS_PREFILL_CHUNK`, and its sliding-window rings cap a step at 512 rows.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_PER_SEQ_FUSED` | fused-capable models on the per-sequence executor (GLM-5.2 / GLM-5.3, `glm-dsa`, on its native executor). Models on the shared decoder runtime (DeepSeek V4.1, GLM-5.3-Flash, Qwen 3.5 / 3.6 / 3.8, Qwen 3.8 Flash Next, Gemma 4, GPT-OSS, Nemotron-H, Mistral 3, Hunyuan Dense, LFM3, Qwen3-VL, Muse-Glimmer, ...) always run the unified step on per-request slots and do not read it | Per-request fused Forward for concurrent (N>=2) sequences, each on its own device K/V holder; `0` serves them on the op-by-op batched paged path, whose K/V lives in the shared host block pool (less device memory, a lower decode rate, no retained holders) | ON | not registered | no |
| `TS_BATCHED_FUSED_DECODE` | models with a token-batched fused decode on the per-sequence executor (GLM-5.2 / GLM-5.3, `glm-dsa`, on its native executor); the shared decoder runtime's unified step always batches its slots and does not read it | True token-batched fused decode inside the per-seq fused path (one graph for all N). On GLM-5.2 this is 1.81x aggregate decode at 4 concurrent requests (the removed DeepSeek V4.1 native engine measured 2.0x at Q4_K_M; V4.1 now runs on the shared runtime and does not read it). Batching changes GEMM shapes and a 2-bit MoE can turn that into different expert picks; set `0` for a serial-path A/B. | ON | not registered | no |
| `TS_RETAINED_FUSED_CACHE_MAX` | models with retainable request-owned fused holders (Gemma 4; Qwen 3.5/3.6/3.8; Qwen 3.8 Flash Next; DeepSeek V4.1; GLM-5.2 / GLM-5.3, `glm-dsa`, on its native executor, a donated native slot per conversation) | How many finished conversations' end states (holders, native slots) stay retained for an exact-prefix continuation on their next turn; Qwen's holder includes attention K/V and matching GatedDeltaNet recurrent state. Unset, it follows `TS_SCHED_MAX_RUNNING_SEQS` (at least 4), so every request that can run in parallel keeps its own; memory, not this count, bounds the bytes. `0` turns retention off | the running-request limit (16), at least `4` | n/a | no |
| `TS_PREFIX_CHECKPOINTS_MAX` | Gemma 4 on GGML backends; Qwen 3.5/3.6/3.8 and Qwen 3.8 Flash Next on the shared decoder runtime, wherever their per-request slots run and their recurrent states can be copied (not a multi-node pipeline). Needs `TS_PER_SEQ_FUSED` on | Checkpoint the model's complete state where the prompt every conversation shares ends (system prompt, tools, skills) and start each NEW chat from a clone of it, so a new chat re-prefills only its own message. The value is how many distinct shared prefixes stay checkpointed (each holds one copy of the prefix's K/V and, for Qwen, recurrent state); `0` turns checkpoints off. It is the budget of public checkpoints the Radix prefix cache keeps; a prompt publishes one per boundary (system instructions, whole shared prefix), so 4 covers a host that warms both thinking modes | `4` | n/a | no |
| `TS_KV_INITIAL_TOKENS` | families that size their cache through `ModelBase.ResolveInitialCacheAllocationLength` (Qwen 3.5/3.6, Gemma 4, GPT-OSS, DeepSeek V4.1, GLM-5.3-Flash and the other ModelBase families; not GLM-5.2 / GLM-5.3, `glm-dsa`, which sizes its own) | Tokens of K/V a cache is given when created (the primary cache at load, every per-request holder) before any request declares a budget; `0` keeps the engine policy (whole window when `MAX_CONTEXT` is explicit, else a backend default). On the shared decoder runtime (Qwen 3.5/3.6/3.8, Qwen 3.8 Flash Next, Mistral 3, Hunyuan Dense, GPT-OSS) it sizes the primary cache only: a request's own slot is made for its reservation (prompt, generation budget and verify window, a multiple of 256 cells, at least 512 cells, 1,024 on `--backend cuda`; on one GPU with `--backend cuda`, the reservation's capacity class where the device has room, else the largest slot that fits, grown a cache tensor at a time) and grows past it on demand, and on one `ggml_metal` or `ggml_cuda` device, or one GPU with `--backend cuda`, a new concurrent request waits when the device has no room for its slot (on `--backend cuda` a lone request whose slot cannot fit is refused before its prompt runs). On `--backend cuda`, with `0`, the primary cache starts at a fresh slot (1,024 cells) whatever `MAX_CONTEXT` says: every request runs in its own slot, so `MAX_CONTEXT` only bounds the window there. The cache still grows on demand. Memory-constrained devices set this small because every kept holder is paid at this size, host and device mirror both | `0` | n/a | no |
| `TS_KV_GENERATION_RESERVE_MAX` | all | Cap on the generation share of the K/V a request reserves up front (prompt + max_new_tokens); a reply limit at or above the window otherwise reserves the whole window per request. Past the cap the cache grows on demand. `0` = no cap. A request without an output limit (none from it or `--max-tokens`) reserves its prompt and 4,096 tokens of generation (or this cap, if smaller) whatever this says, and grows the share as it generates (doubling, by at most 32,768 at a time); where the device has no room for that share it grows only as far as its steps need; with no room for that either it waits with its slot kept, and when every running request waits the youngest is preempted and, re-admitted, recomputes its prompt and output. Only a request whose prompt and output need more than the device holds alone fails, with the numbers. | `0` | n/a | no |
| `TS_KV_HOLDER_POOL_MAX` | models with per-request fused holders (Qwen 3.5/3.6/3.8, Qwen 3.8 Flash Next and GPT-OSS on the shared runtime, Gemma 4) | How many released holders may be parked for reuse instead of freed; each parked holder costs its whole K/V allocation. The shared runtime parks at most 4 slots whatever the value; `0` parks none | `64` | n/a | no |
| `TS_SCHED_DISABLE_BATCHED` | models on the per-sequence executor (not the shared decoder runtime, whose requests always run in their own slots in the unified step) | `1` forces the per-sequence KV-swap path, speculation included (`--no-continuous-batching`) | OFF | `0`, `1` | yes |
| `TS_SCHED_PREFIX_CACHE` | all autoregressive models | `0` disables every form of admission-time prompt reuse (the radix prefix cache: pages, retained end states and public checkpoints in one index). `--no-prefix-cache` (CLI and server) sets it and also skips the startup warm-up of the shared prompt and, on the server, the checkpoint files | ON (`1`) | not registered | no |
| `TS_SCHED_MAX_BATCHED_TOKENS` / `TS_SCHED_MAX_RUNNING_SEQS` / `TS_SCHED_PREFILL_CHUNK` / `TS_SCHED_SOLO_PREFILL_CHUNK` / `TS_SCHED_NUM_BLOCKS` / `TS_SCHED_BLOCK_SIZE` / `TS_SCHED_DECODE_QUANTUM` | all | Scheduler budgets: per-step tokens, in-flight sequences, prefill chunk while a decode runs (server `--prefill-chunk-size`), solo prefill chunk, pool blocks, tokens per block (16 for a family whose only cross-request reuse is its pages, else 256), decode quantum. A model with its own lone-prompt steps — Muse Spark with pipelined prefill, the shared decoder runtime's pipelined `--layer-split` stages: 8192 — sizes them unless `TS_SCHED_SOLO_PREFILL_CHUNK` is set; a set value applies as documented and turns the model's steps off, while `TS_SCHED_MAX_BATCHED_TOKENS` alone does not. See the [configuration table](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#configuration) | `4096` / `16` / `256` / `8192` / `256` / `16` or `256` / `256` | not registered | no |
| `TS_SCHED_STOP_REPETITION` | all | `0` lets a generation that has locked into a loop run to its token limit instead of ending with finish reason `repetition`, and leaves reasoning that repeats a templated line open | ON (`1`) | not registered | no |

The executor-level switches in this section (`TS_SCHED_DISABLE_BATCHED`,
`TS_PER_SEQ_FUSED`, `TS_BATCHED_FUSED_DECODE`, the retained-holder, checkpoint
and `TS_KV_*` budgets) are read through
`ExecutionOptions.FromEnvironment()` and consumed by `ExecutionPlanner`
(see `docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md`, "Execution Planning");
the `TS_SCHED_*` values are read by `SchedulerConfig.FromEnvironment()`; the MoE switches are
read by the model or its native kernel.

TensorAgent writes its own values before every model load
(`EngineMemoryPolicy`): `TS_KV_INITIAL_TOKENS=2048`,
`TS_KV_GENERATION_RESERVE_MAX=1024`, `TS_KV_HOLDER_POOL_MAX=0`,
`TS_RETAINED_FUSED_CACHE_MAX=1`, and `MAX_CONTEXT` / `KV_CACHE_DTYPE` from the
catalog entry or the user's setting. The iOS app (`TensorAgent.Maui`) also defaults
`TS_SCHED_SOLO_PREFILL_CHUNK=1024`, `TS_PREFIX_CHECKPOINTS_MAX=1` and
`GGML_METAL_NO_RESIDENCY=1` when they are not already set.

## KV Cache / Context

The direct-CUDA engines of the Qwen 3.5 / 3.6 / 3.8 family and of Qwen 3.8 Flash Next, and NInfer support, were
removed in 2026-11; `--backend cuda` now runs those families on the shared decoder runtime. Their variables went with
them and now stop the server or CLI at startup: the engines' own variables (except `TS_Q4E_HC_Q8` and
`TS_Q4E_MTP_EXPERTS`, which the runtime still reads), `TS_MOE_TIER_ADAPT_SWAPS`, `TS_MOE_TIER_ADAPT_EVERY`,
`TS_MOE_TIER_ADAPT_ASYNC`, `TS_MOE_TIER_ADAPT_PROMPT_SWAPS` and `TS_NINFER_GGUF_DIR`. The complete list is
`RemovedEnvironmentVariables` in `TensorSharp.Runtime/RemovedCliFlags.cs`. `TS_PLE_EXPLICIT_READ` is not read any more
either: the runtime always reads a gather of 1024 or more PLE rows from a file-backed table explicitly (one `pread`
each on the native I/O team, sized by `TS_PLE_IO_THREADS`). It has no entry there, so setting it does nothing.

The legacy Gemma 4 model was removed in 2026-11 (Gemma 4 runs on the shared decoder runtime on every backend); its
switches `TS_GGML_FUSED_PLE`, `TS_GEMMA4_TP_FUSED_MOE`, `TS_BATCHED_FUSED_MOE`, `TS_GMTP_PROFILE` and
`TS_MLX_LOCAL_KV_MATERIALIZE_INTERVAL` now stop the server or CLI at startup.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `KV_CACHE_DTYPE` | all except DeepSeek V4.1, whose caches are F16 on every backend: `q8_0` / `q4_0` are **refused at load** with a message naming DeepSeek V4.1, `f32` runs F16 with a notice | KV cache element type | auto (model-aligned: `f16` when the model's weights are below F32, else `f32`) | `f32`, `f16`, `q8_0` (runtime also accepts `q4_0`, not swept) | yes |
| `TS_N_CPU_MOE` | MoE models | Routed experts of the first N layers stay in system RAM: multiplied on the host at decode, streamed to the accelerator for one graph at prefill. Unset on `ggml_metal`, Qwen 3.8 Flash Next (`qwen4exp`) plans it from the Metal working set and RAM when its experts do not fit: every layer at a host seam with a profile-ranked accelerator tier plus explicitly read window slots (see `TS_MOE_HOT_TIER`) | off (`0`) | `0`, `16`, `all` | no (registered for the GGML GPU backends and MoE families, but not in the default config's list) |
| `TS_CPU_MOE` | MoE models | Offload every layer's routed experts (equivalent to `TS_N_CPU_MOE=all`) | off | not registered | no |
| `TS_CPU_MOE_THREADS` | MoE models | Worker threads for the host-side expert matmul. Above 8 usable CPUs (hardware threads clamped by the affinity mask and the cgroup CPU quota) the default is half of them, capped at 64: the decode-side matmul is one token wide, so past a few dozen workers each extra thread only adds a barrier participant (measured 7x slower at 192 threads than at 32 on a 2-socket Xeon). Smaller hosts keep almost every CPU. | 1 at ≤2 usable CPUs, usable−1 at ≤8, else min(usable/2, 64) | - | no |
| `TS_HOST_MOE_DEVICE_MIN_BATCH` | MoE models with offload | Batch size at or above which an offloaded layer is computed on the accelerator with its experts streamed in, rather than on the host. `0` restores host-only offload | `128` | not registered | no |
| `TS_HOST_MOE_PIN` | MoE models with offload | Page-lock (`cudaHostRegister`) the offloaded expert ranges so the streamed prefill DMAs instead of staging through the driver (9.3 -> 55.6 GB/s on PCIe 5.0). `0` disables it for every architecture | ON | not registered | no |
| `TS_HOST_MOE_PIN_MAX_MB` | MoE models with offload | Budget for the pinned expert ranges | 60% of the cgroup/host memory limit | - | no |
| `TS_HOST_MOE_DECODE` | MoE models with offload | `0` runs one-token offloaded layers as a ggml CPU graph instead of TensorSharp's decode kernel (ggml's own CPU dot products on a team woken once per layer; 0.6 -> 0.32 ms a layer on Qwen3.8-Flash-Next on an M5 Pro). For A/B runs | ON | not registered | no |
| `TS_HOST_MOE_SPIN_US` | MoE models with offload | How long the one-token decode kernel's worker team spins for the next host layer before it sleeps, in microseconds; `0` sleeps at once. A team that slept through the GPU segment between two host layers ran the next layer at about twice its time (Qwen4-35B-A3B on an RTX A5000 + Xeon Gold 6342: 346 us a layer back to back, 634 us after 500 us asleep). Apple keeps 0: there the cores and the GPU share the package's power, and a spinning team slowed the GPU segments | 2000 (0 on Apple) | not registered | no |
| `TS_HOST_MOE_TIMING` | MoE models with offload | Diagnostics: `1` host per-call setup vs matmul and the streamed prefill's bytes, transfer rate and GPU time; `2` per-weight copy rate (synchronizes, changes what it measures); `3` per decode pass (over 32 passes of a width) and per prompt pass: accelerator segments, host experts, upload; `4` the one-token kernel's phases and worker wake-up | off | not registered | no |
| `TS_HOST_MOE_EXPERT_FILTER` | MoE models with offload | Stream only the experts the batch actually routes to, grouped into consecutive runs | ON | not registered | no |
| `TS_MOE_HOT_TIER` | Qwen 3.8 Flash Next (`qwen4exp`) on `ggml_metal`, or single-device `ggml_cuda`, when its experts do not fit | `0` keeps the old plan (whole trailing layers' experts wired). Default: every layer runs its routed experts at a host seam, and each layer keeps a compact accelerator tier: fixed slots for its most-routed experts (ranked by the routing profile) plus, on unified memory, a window of slots filled on demand by explicit reads, so the accelerator computes the routes and the host only remaps ids and reads misses (on discrete VRAM the routes outside the fixed slots run on the host decode kernel). Without a profile covering the model, a Metal load uses window slots only (within 3-5% of a profiled load) and records one; a CUDA or discrete Vulkan load keeps the layer plan and records every layer's routing (resident layers included), so a later load is tiered: once the profile's busiest layer has 20,000 routes and every other layer 8 routes a routed expert (at most 20,000), so a layer that computes fewer rows (DeepSeek V4.1's YOCO layers, which prefill only a prompt call's last 140 positions) is not held to the full bar. On `ggml_metal` the whole-layer plan is kept instead when, under the same memory cap as a tier, it keeps at least 85% of the layers resident (fewer host seams); `1` keeps the tier anyway | ON | not registered | no |
| `TS_Q4E_MTP_EXPERTS` | Qwen 3.8 Flash Next with the shared MTP head (`--draft-model`), GGML backends and `--backend cuda` | `q2_0` (or, on the GGML backends, `q4_0`) requantizes the head's 512 routed experts at load with ggml's quantizer, as Strata ships its draft layer. The shared head's Q8_0 experts, 2,550 MiB, become 675 MiB, which the target's expert tiers or VRAM slots then hold; a 5090 run on the removed direct-CUDA engine went from 95.0% to 96.8% of routes in VRAM. Drafts only: the verify decides every token, and acceptance on long generation stayed at 85-87%. `q8_0` or `file` (the default) keeps the stored experts. |
| `TS_Q2_0_EXPERTS_INT8` | Q2_0 routed experts (ISTA's Qwen 3.8 Flash Next pack) on `--backend cuda`, prompt ubatches of more than 16 rows, sm_80 and newer | `0` keeps the F16 tensor-core kernel (weights widened to F16, F32 accumulation). Default: Strata's int8 kernels, ported. The codes are int8 `mma.m16n8k32` operands against activations rounded to int8 per 32 values (F32 scales); SwiGLU and the down product's int8 input stay in registers; the GGUF blocks are read in place through the residency table. The activations round as the decode kernels' q8_1 rows (ggml-cuda's MMQ) do: against the expert block in double the error is 9.8e-3, the q8_1 kernels' 9.7e-3 and F16's 1.9e-4. RTX 5090, on the removed Qwen 3.8 Flash Next direct-CUDA engine: a 512-expert layer over 1,024 rows 1.64 -> 0.85 ms; 4K TTFT 0.70 -> 0.55 s, 16K 3.03 -> 2.47 s. A module built for compute_75 (the committed baseline) has no int8 body; the F16 kernel runs there | on | - | no |
| `TS_DENSE_FAST` | the direct-CUDA kernels' decode-size dense projections (the CUDA graph executor's decode products; 1-16 rows: decode steps, verify windows, batched steps) in Q8_0, Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS or IQ4_NL | `0` returns them to the per-row kernels (and Q3_K/Q6_K/Q8_0 to the shared q8_1 kernels). Default: each weight unit is decoded once (the IQ4 table applied with `__byte_perm` in registers) and dotted against every activation row, with 1, 2 or 4 warps an output row by shape; a row's sums depend on the shape alone, so a verify window's row is its own decode step's bit for bit. A window of up to 8 rows runs the kernel of its own width (every width 1-8 since 2026-11-09; 3 rows had run the 4-row kernel and 5-7 rows the 8-row one: on Flash Next a 5-row verify window 12.4 -> 11.3 ms, long generation at `--spec-draft 4` 221-231 -> 234-236 tok/s). RTX 5090, 4 rows, cold weights: Flash Next's 2560 -> 10240 IQ4_XS projection 33.4 -> 11.1 us, Q3_K 32.8 -> 15.4 us, the 2560 -> 151643 Q5_K LM head 298 -> 208 us. Since 2026-11-09 a window of 4+ rows sums its rows' warp partials as one reduce-scatter of the same xor butterfly (the same bits): Flash Next's 4-row verify window 10.02-10.03 -> 9.89-9.94 ms. The Flash Next figures were measured on its removed direct-CUDA engine | on | - | no |
| `TS_MOE_GATEUP_HALF` | the direct-CUDA engines' decode-size expert gate/up projections | `0` keeps a warp per gate/up row. Default: sixteen lanes a row and two rows a warp (Q2_0 rows in 32-value units). Qwen3.8 Flash Next's ten Q2_0 experts of a decode step on its removed direct-CUDA engine: 22.7 -> 4.4 us on the RTX 5090; a 4-row window's 40 slots 44 -> 23 us | on | - | no |
| `TS_MOE_ROUTE_TAIL_SKIP` | MoE layers with host experts: every model's accelerator expert tiers on the shared runtime (`ggml_metal`, `ggml_cuda`, `cuda`); decode steps and verify windows (up to 8 rows) | Strata's route-tail skip (`STRATA_ROUTE_TAIL_SKIP=7`, its default): in a decode step or verify window a missed expert (no VRAM slot) that every row routes at this 0-based rank or lower (7: the 8th to 10th of Flash Next's 10) is neither computed by the CPU nor waited for; its routes add nothing and the weights are not renormalized, so answers become approximate. Not applied when every expert is resident, when `TS_MOE_TAIL_SKIP_MAX_CACHED` percent or more of the experts have slots, to prompts (the tensor executors' expert host too: steps of up to 8 rows only), or to Nemotron-H's one-projection ReLU^2 experts, which GGML keeps no tier for (on the tensor executors the skip had left 15 of Super VL's 22 routes a token out: NLL 2.210 against 2.116 exact). `0` computes every route. On the removed Qwen 3.8 Flash Next direct-CUDA engine (`--backend cuda` before 2026-11), RTX 5090, ISTA `Q2_0`, MTP, on vs `0` (same build, same client): long generation 153-188 vs 140-175 tok/s, 4K 128-176 vs 119-144, 16K 163-183 vs 150-170; CPU experts a verify window after 4K prompts 128-140 vs 185-242. On the GGML tiers a skipped expert is not read into a window slot either: Flash Next, ISTA `Q2_0`, M5 Pro, DFlash2, interleaved off/on pairs: window reads per decode pass 88-114 -> 33, short chat 22.4-24.6 -> 23.5-25.9 tok/s, long generation mean 42.1 -> 43.4 tok/s. On by default by the user's decision of 2026-11-08. | `7` | not registered | no |
| `TS_MOE_TAIL_SKIP_MAX_CACHED` | as above | The route-tail skip is off when at least this percent of the routed experts have VRAM / tier slots (Strata's rule: the skip pays where the cache misses). Flash Next ISTA `Q2_0` on a 32 GB RTX 5090 keeps 69% resident | `90` | not registered | no |
| `TS_Q4E_HC_Q8` | Qwen 3.8 Flash Next on the GGML backends and `--backend cuda` | `1` reads the BF16 down/up matrices of the hyper-connection mixers as Q8_0, converted once at load (Strata's default read, `STRATA_HC_Q8`): 1.26 GB a token becomes 0.67 GB. Changes the arithmetic (Strata: mean KL 0.0007 against BF16). M5 Pro, ISTA Q2_0, plain decode: 22.8/16.3/23.1 to 24.1/16.8/24.5 tok/s (code/prose/list), text identical on 3 of 4 prompts; the Metal expert plan counts the Q8_0 copies, which stay resident beside the file's pages. RTX 5090, `--backend cuda` on the removed direct-CUDA engine: 94.6/65.6/97.3 to 106.0/70.4/109.1 tok/s. Files that store these matrices as Q8_0 already (Unsloth's UD packs) are unchanged | off | - | no |
| `TS_Q4E_CUDA_PACKED_HC_DECODE` | Qwen4 / Qwen 3.8 (`qwen4exp`) on `ggml_cuda`, one GPU | On by default; `0` turns it off. Adjacent Q8_0 hyper-connection down and injection rows stay in one weight binding at load, read with one product at a decode row (the original quantized bytes; other step shapes take the two slices of the same binding). Unsloth's UD GGUFs store the pairs together (UD-Q4_K_M: 80 pairs); on those it is the only one of the three default layouts that applies. UD-Q4_K_M, every expert resident: RTX 4090 (SM89) decode 134.2-134.8 to 138.5-138.6 tok/s, RTX A5000 (SM86) 97.1-98.3 to 98.7; prefill, a 14.5K prompt, 4 requests at once and the greedy text unchanged. Any value other than `0`/`1` warns once and keeps the default | on | - | no |
| `TS_Q4E_CUDA_PACKED_GDN_DECODE` | Qwen4 / Qwen 3.8 (`qwen4exp`) on `ggml_cuda`, one GPU | On by default; `0` turns it off. A Gated DeltaNet layer's adjacent Q5_K QKV/gate rows and Q8_0 beta/alpha rows become one binding each (two products a decode row instead of four). Only where the file stores each pair in that order: the UD GGUFs order their tensors alphabetically and bind none | on | - | no |
| `TS_Q4E_CUDA_GDN_Q5_MATVEC` | `TS_Q4E_CUDA_PACKED_GDN_DECODE` pairs on SM120 | On by default; `0` turns it off. The two packed products of a decode row share one Q8_1 activation in a specialized Q5_K matvec (implies `TS_Q4E_CUDA_SHARE_GDN_ACTIVATION`). The kernel serves compute capability 12.0 only; elsewhere the two products run as before | on | - | no |
| `TS_Q4E_CUDA_GDN_C1_BATCH` | Qwen4 / Qwen 3.8 (`qwen4exp`) on `ggml_cuda`, one GPU, resident experts | Off by default; `1` turns it on. A lone request's Gated DeltaNet decode convolutions and scans run as one dispatch each, as several requests' steps already do (`TS_GDN_DECODE_BATCH`). UD-Q4_K_M, every expert resident: decode +5% on an RTX 4090 (134.2-134.8 to 140.9-142.1 tok/s) and, with the packed hyper-connections, 97.1-98.3 to 104.7-105.1 on an RTX A5000; but on the 4090 a 14.5K prompt prefilled 13% slower and steps beside four requests at once were refused compute memory, each in 5 of 6 launches with it on (0 of 6 without) (24 GB card, ~0.75 GB free after the weights), so it stays opt-in. With `TS_GGML_ROW_INVARIANT_DECODE=1` a decode row keeps the verify windows' kernels and this has no effect | off | - | no |
| `TS_METAL_MOE` | Qwen 3.8 Flash Next on `ggml_metal`, tiered experts (a decode step or verify window of 1-8 rows) | On by default; `0` keeps ggml-metal's MUL_MAT_ID for the routes a layer's accelerator tier holds. When on, each MoE seam computes those routes with TensorSharp's grouped expert kernels (ported from Strata's MIT Metal kernels, `TensorSharp.GGML.Native/tsm/`): every distinct slot's gate/up/down rows read once for all rows of the window that route to it, encoded on ggml-metal's own command queue. Agrees with MUL_MAT_ID to 1e-6 relative and with a double-precision reference to 2e-7. M5 Pro, ISTA `Q2_0`: a 4-row verify window 69.9 -> 59.8 ms, text identical | on | - | no |
| `TS_METAL_MOE_TIMING` | `TS_METAL_MOE` | `1` prints the grouped expert kernels' GPU time per layer every 96 layers (diagnostic) | off | - | no |
| `TS_METAL_SEAM_EVENTS` | `TS_METAL_MOE` (a tiered decode step or verify window) | On by default; `0` ends each tiered seam with a submit and a wait. When on, the pass's segments are enqueued ahead on ggml-metal's queue and each seam hands over on a shared event (the host reads the routes, computes the ones no slot holds, writes the plan and releases the GPU); logits bit-identical. M5 Pro, ISTA `Q2_0`, with `TS_METAL_KEEPALIVE`: a 1-row pass 38 -> 33 ms | on | - | no |
| `TS_METAL_KEEPALIVE` | `TS_METAL_SEAM_EVENTS` | On by default; `0` turns it off. While seamed passes run, short spin kernels on a second Metal queue keep the GPU awake, so a seam's handshake costs ~83 us instead of ~190 us (M5 Pro) | on | - | no |
| `TS_METAL_SEAM_PROFILE` | `TS_METAL_SEAM_EVENTS` | `1` prints every 32 passes, on the GPU's clock, the time in ggml's segments and in the seams (their kernels and the wait for the host) (diagnostic) | off | - | no |
| `TS_MOE_HOT_TIER_GB` | as above | Byte budget of the fixed (profile-ranked) slots, in GB | the bytes the old plan would have wired (14.4 GB on a 48 GiB Mac) | - | no |
| `TS_MOE_WINDOW_SHARE` | as above, unified memory (`ggml_metal`) | Share of the tier budget given to window slots (least recently used, filled as the text routes) instead of profile-ranked fixed slots, 0 to 0.9. An explicit `TS_MOE_HOT_TIER_GB` keeps its own split. ISTA `Q2_0`, 48 GB M5 Pro: 0.3 -> 3.1 GB of window took a 4-row verify pass from 52.8-59.0 to 49.4-51.0 ms (14-19 window reads instead of 26-47, none on the host) | 0.12 | - | no |
| `TS_HOST_MOE_IO_CACHE_GB` | MoE models with offload, Apple | RAM for explicitly read experts (parallel `pread`, `F_NOCACHE`): with tiers it becomes their window slots (7/8) plus a host cache for overflow routes; without, the host cache that host-computed layers read from. Also enables prefill streaming by `pread` into the accelerator's staging memory. Off by default for models that fit in RAM (the page cache serves them); `0` reads the mapping | 3/4 of the RAM left after the host reserve and everything wired | - | no |
| `TS_HOST_MOE_STREAM_PREAD` | MoE models with offload, Apple | `0` streams prefill experts by faulting the mapping in and copying instead of reading them straight into CPU-visible accelerator memory | ON | not registered | no |
| `TS_HOST_MOE_STAGE_PREFETCH` | MoE models with offload on `ggml_metal`, prompt-sized batches | On by default; `0` stages each offloaded layer's experts when its MoE runs. When on, the next offloaded layer's expert stacks are staged whole (tier copies and explicit reads) on a thread while the accelerator runs the current layer, into one buffer, and its MoE binds them; logits bit-identical. Qwen 3.8 Flash Next, ISTA `Q2_0`, M5 Pro: staging on the critical path ~600 -> 24 ms per 30 layers, 0.5-0.7 s off each 4096-token chunk | on | - | no |
| `TS_HOST_MOE_TIER_MAX_ROWS` | MoE models with accelerator expert tiers (Qwen 3.8 Flash Next) | Widest span a tiered layer still splits between its slots (fixed, plus window reads of the misses) and the host; a wider span streams the whole layer into staging. Default 2048 for a tier with window slots in host-writable memory (unified memory). Otherwise (a discrete GPU's tier has no window, so a wide span's misses run on the host) one row below the width the seam streams from (127 by default, `TS_HOST_MOE_DEVICE_MIN_BATCH` - 1), and never below 64: a span neither split nor streamed ran every route on the host (ggml_cuda Flash Next on an RTX 5090: 76-token prompts 1.1-1.4 s and 120 tokens 2.2 s to their first token with the split ending at 64; 0.55-0.77 s split up to 127; four concurrent 77-token requests 5.2-6.1 s -> about 1-1.7 s). ISTA `Q2_0`, M5 Pro, cold TTFT: 88-473 token prompts 1.35-1.4 s streamed -> 0.33-0.76 s split; 900 / 1770 / 3500 tokens 1.76-2.0 / 2.7 / 5.2 s -> 1.33-1.55 / 2.55 / 5.1-5.3 s | 2048 / 127 | not registered | no |
| `TS_MOE_TIER_PREFETCH` | MoE models with accelerator expert tiers that have a window (Qwen 3.8 Flash Next on `ggml_metal`) | Strata's read-ahead: at each decode/verify seam the next layer's router, applied to this layer's FFN input, names the experts that layer will likely miss; each row's top N are read into the next tier's window slots in the background while the GPU works, and the next seam waits for them. Exact (a slot holds the expert's bytes). M5 Pro, ISTA `Q2_0`: synchronous window reads -45-70% and host time per pass -40-60% at 1-5 rows; throughput unchanged there because the pass is GPU-bound. `0` turns it off | `6` | not registered | no |
| `TS_METAL_SEAM_N_CB` | MoE models with accelerator expert tiers on `ggml_metal` (Qwen 3.8 Flash Next decode/verify passes) | Extra command buffers ggml-metal encodes each segment of a seamed pass with. The segments are enqueued two ahead, so a second encoding thread hides nothing, and ggml-metal's split of a ~120-node segment at node 64 fell between a GDN layer's delta net and its state write-back, which its GDN cache fusion cannot cross. Other graphs keep ggml-metal's own setting (1). M5 Pro, ISTA `Q2_0`: one-row passes -1.9 ms; verify widths and 4K prompts unchanged | `0` | not registered | no |
| `TS_METAL_MOE_MM` | MoE models with Q2_0 experts on `ggml_metal` with the Metal 4 tensor API (Qwen 3.8 Flash Next prompts on an M5) | A prompt chunk's routed experts (the streamed layers) run on Strata's grouped expert GEMM instead of three `MUL_MAT_ID`: the (token, expert) entries sorted by expert into 16-row tiles, gate + up + SwiGLU in one pass on the matrix units, down, then each token's weighted sum in route order. Activations and the SwiGLU product go through fp16 as the matrix units take them (vs a double reference: 2-3e-4), so greedy text can differ at near-ties. Its scratch (~0.8 GB at a 4096-row chunk) is freed after each prompt pass. M5 Pro, ISTA `Q2_0`: experts 1.66-1.70 -> 1.28-1.30 s a 4K chunk; long_prompt_4k TTFT 5.74/5.58 -> 5.18/5.01 s, long_prompt_16k 22.9/22.7 -> 20.9/20.9 s; decode unchanged. `0` keeps `MUL_MAT_ID` | on | not registered | no |
| `TS_METAL_MOE_MM_SEAM` | MoE models with Q2_0 experts on `ggml_metal` with the Metal 4 tensor API whose prompt-width offloaded layers take `TS_METAL_MOE_MM` (Qwen 3.8 Flash Next prompts on an M5) | On by default; `0` keeps the round trip. When on, a layer whose expert stacks the staging prefetch holds runs its experts at the seam, reading the router's ids and weights and the FFN input from the span graph and writing its MoE output in place. The round trip instead downloaded the input, uploaded it into a streamed graph of its own, downloaded the output and uploaded it as the MoE output: four copies of the activations a layer, ~4 ms at 4096 rows. Same kernels on the same bytes: bit-identical. M5 Pro, ISTA `Q2_0` + DFlash2: a 4K pass 4.28-4.42 -> 3.79-4.10 s; long_prompt_4k TTFT 5.14/4.86 -> 4.45/4.33 s, long_prompt_16k 19.7/19.6 -> 18.4/17.9 s | on | - | no |
| `TS_DFLASH_METAL_FUSE` | DFlash2 drafters on `ggml_metal` | Runs the drafter's grouped dynamic convolution with every tap in each kernel (one gather of the shifted rows, one kernel build, one product, an ADD chain over the taps) instead of one chain per tap: the same products summed in the same order, so drafts are bit-identical. ~44 kernels fewer per draft with 3 taps; Qwen3.8 Flash Next DFlash2 on an M5 Pro: draft 6.62 -> 6.47 ms. `0` keeps one chain per tap | on | not registered | no |
| `TS_DFLASH_DRAFT_VOCAB` | Fused DFlash / DFlash2 drafters (not DSpine) | A file of token ids (little-endian int32, ascending: Strata's `data/draft_vocab*.bin` format) that the draft scores instead of the whole vocabulary. The target's LM-head rows and the selector tables are gathered into subset order once at load, and drafted ids are mapped back. Output stays exact, because the target verifies every token, but a token outside the subset is never drafted. On Flash Next (ISTA Q2_0 + DFlash2, 48 GiB Mac), Strata's 106K default set made an 8-row draft 3.8 ms instead of 5.0-5.4. Decode moved: English long generation +4.5%, 4K prompt +0.9%, Chinese long generation -6.1% (acceptance 51% -> 46-49%), code -1.9%. Strata's 40K English set ran erratically | unset (the full vocabulary) | not registered | no |
| `TS_DFLASH_RING_BLOCK` | Fused DFlash / DFlash2 drafters (every backend) | Writes the draft block's keys and values into the drafter's ring at the block's own slots (`position % ring_rows`) and attends over the ring alone, instead of concatenating the whole ring with the block in every layer. The ring has a block and an anchor of headroom past the sliding window, so a block slot only ever held a position no query can see; the committed positions' injects overwrite those rows. Drafts equal the concatenation's within float rounding (same picks, live ring rows bit-identical; `GgmlOpsDFlashRingBlockTest`). Qwen3.8 Flash Next DFlash2 on an M5 Pro: draft 6.47-6.53 -> 5.39-5.43 ms, long_generation 47.5-47.6 -> 48.1-48.3 tok/s. `0` keeps the concatenation | on | not registered | no |
| `TS_METAL_DF_TAIL` | DFlash2 drafters on `ggml_metal` with a q5_K target head, q4_K selector codebooks of rank 256 and top-16 (Qwen3.8 Flash Next) | On by default; `0` keeps ggml's ops. When on, the draft graph ends at the final rows and the selector's hidden projection, and TensorSharp's kernels (`tsm/kernels/tsm_df_tail.metal`) run the rest in one command buffer: the head over the proposal rows on the matrix units (ggml's own q5_K blocks, activations in fp16), the top-16 of each row in two passes (after Strata's `df2_topk_part` / `df2_topk_merge`), and the selector's whole transition lattice in one kernel. The candidates and lattice are the ggml path's up to the fp16 rounding of the head's activations (`TsmDfTailTests`: within 1e-7 of a double reference over ggml's dequantization). M5 Pro, Flash Next ISTA Q2_0 + DFlash2: head 2.47 -> 1.96 ms, top-k ~0.4 -> 0.14 ms; draft 5.37-5.42 -> 4.95-4.99 ms, long_generation 48.1-48.3 -> 48.7-49.1 tok/s, identical outputs and acceptance | on | not registered | no |
| `TS_METAL_DF_TAIL_PROF` | `TS_METAL_DF_TAIL` | `1` prints the draft tail's accelerator time every 64 drafts; `2` runs each of its passes in its own command buffer and prints them apart (xprep, head, top-k, lattice) (diagnostic) | off | - | no |
| `TS_PLE_IO_THREADS` | Qwen 3.8 Flash Next, PLE n-gram rows read explicitly from a file-backed table (gathers of 1024+ rows) | Reads in flight for the PLE rows, on a team of their own (the seams' team keeps `TS_HOST_MOE_IO_THREADS`: every call wakes its whole team). Each read waits ~90 us on the SSD, so the rate is the reads in flight: M5 Pro, a 4K prompt's 65K rows 506 ms at 12 -> 272 ms at 32 (250 ms at 64); 4K TTFT -0.23 s, 16K TTFT 24.2 -> 22.5 s | `32` | - | no |
| `TS_METAL_GDN_PROMPT` | Qwen 3.8 Flash Next on `ggml_metal`, prompt-width spans (`TS_METAL_PROMPT_OPS_MIN_ROWS`) | On by default; `0` keeps ggml's ops. When on, a GDN layer's recurrence (conv + SiLU, q/k L2 norms, gates, the state scan, the gated norm) runs on TensorSharp's kernels ported from Strata's `gdn_prompt.metal`, between two graph segments, in place of ggml's transpose, concat, conv, q/k/v copies, head repeat, gated delta net and norm; the state stays in ggml's layout. Rounding only (6.4e-5 on the test fixture). M5 Pro, ISTA `Q2_0`: a 4096-token chunk's compute 7.6 -> 6.3 s | on | - | no |
| `TS_METAL_HC_PROMPT` | Qwen 3.8 Flash Next on `ggml_metal`, prompt-width spans | On by default; `0` keeps ggml's ops. When on, every half-layer's hyper-connection mix (sigmoid gate, product, stream mean) and scatter (`res + b * 2 sigmoid(inject / hc)`) are one pass each on TensorSharp's kernels instead of ggml's chains over `[hc * n, T]`. Rounding only (5.3e-5 on the test fixture). M5 Pro: a 4096-token chunk's compute 6.3 -> 5.2 s with the GDN kernels | on | - | no |
| `TS_METAL_HC_READ` | Qwen 3.8 Flash Next on `ggml_metal` with the Metal 4 tensor API (an M5), prompt-width spans with `TS_METAL_HC_PROMPT` on | On by default; `0` keeps ggml's norm and matmuls with the separate mix pass. When on, each half-layer's hyper-connection read is one pass on TensorSharp's kernels (after Strata's `gr_norm_h` / `gemm_f16` / `gemm_hc_up`): the stream norms written once in fp16, the down projection and the injection weights in one fp16 GEMM, and the up projection whose epilogue mixes the streams, so neither the F32 norm output nor the up projection's output is written. The weights (F32, F16, BF16 or Q8_0) are dequantized to fp16 for each chunk. fp16 operands: within 3.1e-4 of a double reference; greedy text can differ at near-ties. M5 Pro, ISTA `Q2_0` + DFlash2: dense time 3.09-3.40 -> 2.72-3.02 s a 4K chunk; long_prompt_4k TTFT 5.42/5.39 -> 4.71/4.71 s, long_prompt_16k 21.4/20.9 -> 19.4/19.4 s; decode unchanged | on | - | no |
| `TS_METAL_QSA_SELECT` | Qwen 3.8 Flash Next on `ggml_metal`, prompt-width spans whose window is wider than a QSA layer's top-k | On by default; `0` keeps ggml's ops. When on, a QSA layer's cell selection (the heads' relu score sum and bias per block, then the best `top_k + ratio - 1` allowed cells per token) runs on TensorSharp's kernels as a per-token radix select that writes the attention mask, in place of ggml's gather of every cell's score into `[cells, T]`, two transposes, the mask's cast and add and a top-k over every row. Same cells but at the cutoff, where tied cells are taken lowest index first (ggml's top-k takes them in atomic order) | on | - | no |
| `TS_METAL_QSA_ATTN` | Qwen 3.8 Flash Next on `ggml_metal`, prompt-width spans with the QSA selection kernels, F16 KV cache, windows of `TS_METAL_QSA_ATTN_MIN_CELLS`+ | On by default; `0` keeps ggml's flash attention over the selected mask. When on, a QSA layer's attention reads only each token's chosen cells (the selection writes them as ascending lists): one threadgroup per (token, kv head), the kv head's query heads as the rows of the products, the cells gathered 32 at a time. Its cost is flat in the window; ggml's grows with it. Rounding only against ggml over the same cells (4.7e-5 on the test fixture) | on | - | no |
| `TS_METAL_QSA_ATTN_MIN_CELLS` | Qwen 3.8 Flash Next on `ggml_metal` | Narrowest window (cells) the attention over the chosen cells runs for: default 8192 on the tensor-API kernel, 12288 on the simdgroup kernel. M5 Pro, a 4096-token chunk's 12 QSA layers against ggml's flash attention: tensor API +0.18 s at a 4K window, -0.20 s at 8K, -0.57 s at 12K, -0.97 s at 16K; simdgroup +0.40 / +0.20 / -0.23 / -0.62 s | 8192 / 12288 | - | no |
| `TS_METAL_QSA_ATTN_MM` | Qwen 3.8 Flash Next on `ggml_metal`, Metal 4 devices with the tensor API (M5, M6, A19, A20; `TS_METAL_TENSOR_ENABLE=1` tries it on other Metal 4 devices) | On by default; `0` runs the attention over the chosen cells on the simdgroup kernel. When on, it runs on the Metal 4 tensor API (MetalPerformancePrimitives `matmul2d`, the structure of ggml's tensor flash attention, the chosen cells' keys and values gathered into threadgroup memory), compiled as its own library so a device or SDK without it keeps every other kernel: one layer of a 4096-token chunk at a 16K window 79 -> 42 ms (M5 Pro) | on | - | no |
| `TS_METAL_TENSOR_ENABLE` | TensorSharp's Metal tensor-API kernels | `1` tries the tensor-API kernels on a Metal 4 device older than the M5 (ggml's rule: they pay from the M5 on) | - | - | no |
| `TS_METAL_PROMPT_OPS_MIN_ROWS` | Qwen 3.8 Flash Next on `ggml_metal` | Rows from which a span runs the prompt kernels above (default 64). Below, and for verify-width spans, ggml's ops | 64 | - | no |
| `TS_HOST_MOE_IO_THREADS` | as above | Readers of the explicit-I/O team (they sleep between calls) | `12` | - | no |
| `TS_HOST_MOE_IO_WIRE` | as above | `0` leaves the explicitly read expert cache pageable. Default on macOS (iOS is unchanged): its slots are wired (`mlock`), as Strata wires its arena. Expert weights barely compress (1.2:1), so a slot macOS compresses frees little and turns every later hit into a decompression; wired, macOS takes the room from the file cache and other programs' compressible memory instead. DeepSeek V4.1 UD-IQ2_XXS on the removed native engine's host lane, 48 GiB Mac with other apps open: unwired 15-17 GB of the 21 GB cache sat in the compressor and decode took 1,000-1,300 ms a token; wired 0.15 GB and 453 ms | ON | not registered | no |
| `TENSORSHARP_MOE_PROFILE_DIR` / `TENSORSHARP_MOE_PROFILE` | MoE models whose experts reach a host seam | Where routing profiles (per-layer expert selection counts, merged across runs) are kept: a directory of per-model files, or one explicit file (which may come from another quantization of the same model) | `$XDG_CACHE_HOME/tensorsharp/moe-routing` or `~/.cache/tensorsharp/moe-routing` | - | no |
| `TS_MOE_TIER_STATS` | as above | Diagnostics: `1` prints the expert slots' hits, window reads (and how many a batched verify read in the background) and overflow steps, the host cache's counts and the adaptive slots' swaps, when the model is unloaded | off | not registered | no |
| `TS_MOE_TIER_ADAPT` | Expert tiers on discrete VRAM on the shared runtime (Qwen 3.8 Flash Next on `ggml_cuda` and `cuda`) | On by default; `0` keeps each layer's fixed slots where the routing profile put them. It lets each layer's fixed slots follow the conversation (Strata's adaptive expert cache): the seams keep a decayed route count per expert and every 32 calls swap up to two clearly hotter host-served experts into the coldest slots, copied from the warm mapping between segments; a swap takes only an expert whose source pages are all in memory (one the page cache dropped would be read from disk on the seam's critical path), and on a discrete `ggml_vulkan` device its copy goes through pinned memory on the device's copy engine (ggml-vulkan's own write into ReBAR-mapped VRAM took 25-40 ms a 9.1 MB DeepSeek V4.1 expert on the A40 VM, the queued copy 1.5 ms: decode 4.35 -> 5.75 tok/s, the same as adaptation off). The removed Qwen 3.8 Flash Next direct-CUDA engine ran its own rounds (tuned by `TS_MOE_TIER_ADAPT_EVERY`, `_SWAPS`, `_ASYNC` and `_PROMPT_SWAPS`, removed with it); on it, RTX 5090, UD-Q2_K_XL, frozen profile: 56-62 vs 47-53 tok/s plain decode, and ISTA `Q2_0` with MTP: CPU-computed experts per 4-row verify window 229 -> 123, long generation 115-125 -> 132-167 tok/s. A route's numerics follow its placement, so greedy text depends on what was generated before; `0` gives reproducible output. Unified-memory tiers already fill window slots on demand | on | not registered | no |
| `TS_HOST_MOE_OVERLAP` | MoE models with tiered host seams | `0` runs a seam's accelerator-tier routes after the host has computed the cold routes. Default: the hot routes' graph part is launched asynchronously first and the host computes the cold routes meanwhile; the result is bit-identical (RTX 5090: 52 vs 50 tok/s) | ON | not registered | no |
| `TS_HOST_WARM_WAIT` | Qwen 3.8 Flash Next load | `1` waits for the background warm of the PLE table and the host-served experts (most-routed first, within the RAM headroom) before the first request, instead of serving while it reads | off | not registered | no |
| `MAX_CONTEXT` | long text / uploaded text | Hard context cap. Set, it is a requirement: honoured if the caches fit and refused with the numbers if not. Unset, the GGUF's advertised length is a ceiling the loader may cap to what the devices hold — GLM-5.2 advertises 1M tokens, which is ~93 GiB of KV. On the command line it is `--max-context N` (CLI and server), which wins over the variable | model default (a ceiling, not a promise) | `4096`, `8192`, `16384` | yes |

## Prefill / Decode Tuning

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_PREFILL_CHUNK` | swept on GPT OSS, Qwen 3.5 / 3.6 family long-context features; honored at runtime by Gemma 4, Nemotron-H and every shared-decoder-runtime family (Mistral 3, Hunyuan Dense, GPT OSS, whose sliding-window rings cap a step at 512 rows) as well | Chunked prefill block size | architecture default | `256`, `512`, `1024` | yes |
| `TS_PIPELINED_PROMPT` | shared-decoder-runtime families over local `--layer-split` stages on `ggml_cuda`, `ggml_vulkan` and `cuda` (no `--tp`, no host experts, no LoRA, no draft layer or DFlash ring following the prompt, no media) | `0` runs a long prompt's chunks one stage after another. Default: the chunks pipeline, stage s working on chunk k - s while stage s + 1 works on chunk k - s - 1, for the engine's lone prompt steps and for refills; the result is the bits of the same chunks one after another | ON | not registered | no |
| `TS_PIPELINED_CHUNK` | as above | Rows of a pipelined prompt's chunks; a step pipelines from two chunks on, and a model whose lone prompts pipeline asks for 8,192-token steps (unless `TS_SCHED_SOLO_PREFILL_CHUNK` is set). On `ggml_cuda` 256 was the fastest of 128-1,024 for every model measured on two RTX 2000 Ada; on direct CUDA, unset, the chunks are its own lone prompt step (at most 2,048 rows), since its products of a few hundred rows cost about as much as of 2,048 | `256`; direct CUDA: its prompt step | not registered | no |
| `TS_GGML_ASYNC_COMPUTE` | GGML backends | Async compute submission | ON on `ggml_metal` (`0` disables), OFF on other GGML backends | `0`, `1` | yes |

## Multimodal

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `VIDEO_SAMPLE_FPS` | video features | Time-based frame sampling rate | `1` | `1`, `2` | yes |
| `VIDEO_MAX_FRAMES` | video features | Upper bound on sampled video frames | no cap | `8`, `16` | yes |
| `TS_NEMOTRON_IMAGE_MAX_TILES` | Nemotron-H image features | Maximum image tiles | architecture default | `4`, `8`, `12` | yes |

## MLX-Specific

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_MLX_HALF_MATMUL_MIN_ROWS` | MLX affine quantized matmuls | Rows from which a matmul with F16 scales runs with F16 activations; `0` keeps every matmul F32 | `1` (all) | `0`, `1`, `32` | no |
| `TS_MLX_Q6K_MATVEC_MAX_ROWS` | exact Q6_K matmuls on MLX | Row count up to which Q6_K runs as matrix-vector products (a port of ggml-metal's `kernel_mul_mv_q6_K_f32`); larger row counts up to `TS_MLX_IQ_FEWROW_MAX_ROWS` take the few-row kernel, beyond that Q6_K is dequantized to F16 (in slices of at most 256 MB) and multiplied with MLX's GEMM | `4` | integer >= 0 | no |
| `TS_MLX_IQ4XS_MATVEC_MAX_ROWS` | IQ4_XS matmuls on MLX | Row count up to which IQ4_XS runs as matrix-vector products (a port of ggml-metal's `kernel_mul_mv_iq4_xs_f32`); larger row counts up to `TS_MLX_IQ_FEWROW_MAX_ROWS` take the few-row kernel, beyond that IQ4_XS is dequantized to F16 (in slices of at most 256 MB) and multiplied with MLX's GEMM | `4` | integer >= 0 | no |
| `TS_MLX_IQ_FEWROW_MAX_ROWS` | raw i-quant / K-quant matmuls on MLX (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_XS, Q2_K, Q3_K, Q6_K) | Largest row count (from 2) the few-row kernels take - a speculative verify window, a short prompt or prompt chunk. Up to 8 rows (and every row count without the tensor API): ggml-metal's few-row MMA layout, the simdgroups of a threadgroup splitting K and each lane decoding its weights once into simdgroup-matrix registers (F32); Qwen3.8-27B-UD-IQ3_XXS on an M5 Pro, an 8-row forward 128 -> 79 ms (ggml_metal 87). From 9 rows, where `TS_MLX_FEWROW_TENSOR` applies, the same split with the products on the tensor API (F16 operands, F32 sums): 16 rows 151 -> 82 ms (ggml_metal 153), 32 rows 599 -> 104 (291), 512 rows 1377 -> 1205 (1289). `0` sends those rows to the older simdgroup and per-output kernels | `1024` with the tensor API, else `31` | integer >= 0 | no |
| `TS_MLX_FEWROW_TENSOR` | the few-row matmuls above from 9 rows, on Apple GPUs with the Metal 4 tensor API (M5 and later; MLX 0.32+) | Runs them on the GPU cores' matrix units, which the F32 simdgroup products past 8 rows and the per-call F16 weight copy of the dequant GEMM are not: each simdgroup decodes its 64-value chunk of 32 weight rows into a tile of its own and multiplies it against 16, 32 or 64 input rows. Decided once by building and running one kernel; a device or SDK without the API keeps the simdgroup kernel (and the 31/32-row defaults). `0` keeps it everywhere | ON (`1`) | `0`, `1` | no |
| `TS_MLX_GDN_ROWS_FUSED` | Qwen 3.5-3.8 GatedDeltaNet on MLX when a forward needs every row's recurrent state (a speculative verify window) | One kernel runs the recurrence over the window and writes each row's state as it goes, instead of one recurrence call per row; the per-row states are what a partly accepted verify rolls back to. `0` returns to a call per row | ON (`1`) | `0`, `1` | no |
| `TS_MLX_IQ_DEQUANT_GEMM_MIN_ROWS` | the same raw types on MLX (Q6_K and IQ4_XS keep their own switches) | Row count from which the weight is dequantized to F16 (in slices) and multiplied with MLX's GEMM instead of the few-row kernels: a 2.3K-token Qwen3.8-27B-UD-IQ3_XXS prefill 74 s -> 6 s; at 2048 rows it is 5% ahead of the tensor-API few-row kernel, at 1024 even. `0` keeps the simdgroup kernel | one past `TS_MLX_IQ_FEWROW_MAX_ROWS` (`1025` with the tensor API, else `32`) | integer >= 0 | no |
| `TS_MLX_AFFINE_FEWROW_MAX_ROWS` | MLX affine weights (Q4_K, Q8_0, Q4_0/Q4_1 and MLX-native 4- and 8-bit files, F16 scales) | Largest row count (from 2) such a matmul takes the few-row kernels above for, decoding the packed values with their group's scale and bias, instead of MLX's `quantized_matmul` (which read them at ~120 GB/s for a handful of rows on an M5 Pro). Qwen3.8-27B DFlash2 drafter (Q4_K): a draft 17.6 -> 13.4 ms and long generation 27-28 -> 29-32 tok/s; Gemma 4 E2B Q8_0: 8 rows 28 -> 22 ms, 128 rows 87 -> 68 (MLX ahead from 256). `0` leaves every row count to MLX | `128` with the tensor API, else `8` | integer >= 0 | no |

## Out-of-Matrix Pure-C# CPU Backend Knobs

These tune the persistent worker pool, the quantized-weight handling and the
managed SIMD kernels behind `--backend cpu`. They are real runtime knobs but are
not registered in `EnvVarMatrix.All` and are not swept by the default TestMatrix
config. The `0` switches restore the previous code path in the same binary, for
A/B runs; none of them is needed for correct output. Measurements quoted below
were taken on an i7-11800H (8 cores / 16 threads, AVX-512, 32 GB) unless a row
names another machine.

**Which instruction sets run.** Every hand-written kernel of this backend takes
its instruction set from one decision (`TensorSharp.Cpu.CpuIsa`), so a host never
runs AVX-512 in one kernel family and AVX2 in another: AVX-512 where the CPU has
AVX-512 F/BW/DQ and the runtime accelerates `Vector512` (the JIT leaves that off on
some parts where 512-bit vectors are slower, and under `DOTNET_EnableAVX512=0`),
AVX2+FMA otherwise, and the portable Vector128 / scalar code without AVX2 (ARM64
included, where the quantized matmuls keep the per-row path).

**Testing the AVX2 path.** `TS_CPU_DISABLE_AVX512=1` runs the hand-written
AVX-512 kernels in their AVX2 form on an AVX-512 host. It does not narrow the
.NET runtime itself (`TensorPrimitives`, plain copies,
`Vector512.IsHardwareAccelerated`). To emulate an AVX2-only host, start the
process with `DOTNET_EnableAVX512=0`; on .NET 10 the older
`DOTNET_EnableAVX512F=0` is ignored. `DOTNET_EnableAVX2=0` (or
`DOTNET_EnableHWIntrinsic=0`) leaves only the portable tier; the unit tests that
compare the GEMM kernels report themselves as skipped there instead of passing
with nothing to compare. The AVX2 kernels have been exercised this way on an
AVX-512 machine, not on AVX2-only hardware.

**What stays native.** With `--backend cpu` the model compute loads no native
library (no GgmlOps, no CUDA). Outside the model compute, image files are read
and written through Magick.NET on desktop (a native ImageMagick build), and the
server probes the GGML and CUDA backends at startup to list what the machine can
run, whatever `--backend` says; both predate these kernels.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_CPU_THREADS` | `cpu` backend (100% pure C#) | Width of the persistent worker pool that runs the managed matmuls; the Core CPU kernels (F32 SGEMM, elementwise, norm, softmax, RoPE on `CpuStorage` tensors, through the `CpuParallel` hook `TensorSharp.Models` installs at module load); the DiffusionGemma and Qwen-Image-2.1 transformer kernels; and the Qwen-Image text encoder and vision tower. The Qwen-Image VAE has a wider pool of its own (`TS_CPU_GEMM_THREADS`). Default is HALF the usable CPUs above 8, deliberately not all of them. That width was tuned when the pool ran only the quantized matmuls and the rest of the CPU path used the ThreadPool: pool workers spin between jobs, so taking every core starved that other work. Measured on a 122-CPU quota, two interleaved runs per cell (prefill / decode tok/s): pool off 21.7,21.0 / 2.0,2.4; 32 threads 24.9,24.1 / 4.9,5.0; 48 threads 25.6,28.5 / 5.4,6.0; 61 threads 24.2,24.9 / 6.3,5.9; 122 threads 13.5 / 4.8. At 122 only prefill regresses - decode still beats the pool-off baseline. Re-measured with everything on the pool, 16 threads against the default 8 on the 8-core / 16-thread i7-11800H, two runs each: Qwen-Image-2.1 256x256 in 2 steps 15.7 / 16.5 s against 16.9 / 17.1 s (the transformer steps faster, 9.2-9.9 s against 11.0-11.1 s; the text and vision encode phase, which includes loading the text encoder, slower, 3.4-3.6 s against 3.1 s; the text-encoder forward alone, a 37-token prompt in `QwenImageStagesBench`, 1.65-2.26 s against 1.24-1.26 s on its first call and 0.72-1.42 s against 0.68-0.72 s after that, with identical outputs); a DiffusionGemma Jev read of a new prompt 1.80 s against 1.54-1.62 s on average; a read of a cached prompt 209-223 ms against 218-231 ms. No clear win, so the default stays | every core at <=8 CPUs, else max(8, usable/2) | not registered | no |
| `TS_CPU_DECODE_THREADS` | `cpu` backend | Width of the same pool on decode-sized steps (a step whose weight products read at most 4 activation rows: one sequence's token, or a few sequences' tokens in one step); the managed graph executor picks it at each step's first weight product. The workers past it park until a wider step, so the process's other threads (a server's request, streaming and scheduling threads) find a free core instead of taking one from a pool worker in the middle of a job: a decode step is a few hundred jobs of tens of microseconds, each ended by its last block. No result depends on the width: most kernels size their task splits from the pool's full size, and the ARM64 products whose column blocks follow the width compute every column the same way in any block. LFM3-1.7B Q4_K_M on an M5 Pro (6 + 12 cores), interleaved, the round's final build with the shipped hosts (3 rounds; 2 at 18, whose third ran beside other load): engine decode 129.1 tok/s at 18 threads against 142.1 at 16; served at one stream 103.9 against 124.9 tok/s. A value above the pool's width counts as the pool's width; no effect under `TS_CPU_POOL=0` (no pool) | every core but two on a Mac with performance and efficiency cores (`hw.perflevel0` / `hw.perflevel1`), never fewer than the performance cores; the pool's width elsewhere, and whenever `TS_CPU_THREADS` is set alone | not registered | no |
| `TS_CPU_POOL` | `cpu` backend | `0` reverts to ThreadPool `Parallel.For`, for hosts that cannot afford dedicated spinning threads and to A/B the two in one binary. It covers every managed kernel that forks through `CpuWorkers`, the quantized matmuls' `RunParallelBlocks` or the Core `CpuParallel` hook (whose binding is skipped): the quantized and float-panel GEMMs, the Core CPU kernels, the DiffusionGemma and Qwen-Image-2.1 transformer kernels, and the Qwen-Image packed GEMM behind the VAE, text encoder and vision tower (the VAE's wide pool becomes `Parallel.For` capped at `TS_CPU_GEMM_THREADS`). The kernels do not change results with the split, so outputs are the same either way. Still on a pool: the row loops of the Direct video networks (`DirectOps`, MiniMax-H3's own loops) | ON | not registered | no |
| `TS_CPU_SPIN` | `cpu` backend | Spin iterations a pool worker takes before parking. Parking is the expensive part at this width (waking N workers costs more than the ~60 us of work being handed out), so the default spins long enough that the steady state never parks: at 256 the same model measured 0.1 tok/s against 7.0 at 4096 | `4096` | not registered | no |
| `TS_CPU_TASK_BYTES` / `TS_CPU_TASKS_PER_WORKER` | `cpu` backend | Chunking of a managed matmul: weight bytes per work item, and the cap on work items per worker. Sized from the WORK rather than the thread count - the old thread-count-scaled rule built 1024 tiny tasks per matmul at 122 threads and stopped scaling past 8 | `131072` / `4` | not registered | no |
| `TS_CPU_QGEMM_MIN_ROWS` | quantized matmuls on `cpu` (diagnostic) | Calls and batch jobs with fewer rows take the per-row path. Unset, every row count takes the GEMM, which makes a row's result independent of how many rows share the call (decode, speculative verify, continuous batching and MoE batches all give the same bits); a value above 1 gives that up | unset (1) | not registered | no |
| `TS_CPU_QGEMM_TASK_MACS` / `TS_CPU_QGEMM_L2_BYTES` | quantized matmuls on `cpu` (tuning) | Minimum multiply-accumulates per parallel task (about 50 us on one core), and the activation bytes one row block may hold; the block is re-read once per decoded column pair, so it has to stay in L2 | `1048576` / `524288` | not registered | no |
| `TS_CPU_QGEMM_VERIFY` | quantized matmuls on `cpu` (diagnostic) | `1` re-runs every GEMM through the per-row path and prints the largest relative difference seen so far to stderr, which checks the kernels on a real model's weights and activations. Slow | OFF | not registered | no |
| `TS_CPU_SGEMM_KERNEL` | F32 matmuls on `cpu` (`Ops.Addmm` / `AddmmBatch`, the Direct video networks' GEMMs) | Pins a micro-kernel: `avx512`, `avx2wide` (8x24 on the 32 EVEX registers, AVX-512 hardware only), `avx2` or `portable`. An unsupported choice falls back to the default | widest supported | not registered | no |
| `TS_CPU_SGEMM_KC` / `TS_CPU_SGEMM_MC` / `TS_CPU_SGEMM_NC` | F32 matmuls on `cpu` (tuning) | Cache-blocking overrides; MC and NC are rounded up to the register tile | 256 / 144 / 1024 (AVX-512, AVX2) | not registered | no |
| `TS_CPU_SGEMM_DOT_MAXN` | F32 matmuls on `cpu` | Widest N routed to the narrow dot path (small N, A rows and B columns contiguous along K); `0` turns the path off | 64 (AVX-512, AVX2), 40 (`avx2wide`) | not registered | no |
| `TS_CPU_DISABLE_AVX512` | every hand-written AVX-512 kernel of the pure-C# CPU path (quantized GEMM and its quantizer, per-row Q4_0 / Q8_0 dots, SGEMM, elementwise, DiffusionGemma attention, Qwen-Image DiT / VAE / text-encoder / vision kernels) | `1` runs their AVX2 form, so the AVX2 path can be tested on an AVX-512 host (see "Which instruction sets run" and "Testing the AVX2 path" above). All of them read it through the same decision, so none keeps AVX-512 while another drops it | OFF | not registered | no |

## Out-of-Matrix DiffusionGemma Knobs

These variables are real runtime knobs, but they are not registered in
`EnvVarMatrix.All` today and are not swept by the default TestMatrix config.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `DIFFUSION_STEPS` | DiffusionGemma Web UI | Denoising steps per block in the server path | `48` | not registered | no |
| `DIFFUSION_MAX_BATCH` | DiffusionGemma Web UI | Max active requests in `DiffusionBatchScheduler` | `2` | not registered | no |

## Out-of-Matrix Qwen-Image-2.1 Knobs

These tune Qwen-Image-2.1 generation and editing on the CLI and the server. The
matrix feature catalog has no image-generation feature, so none of them is
registered in `EnvVarMatrix.All`. On the pure-C# `cpu` backend a request that
names no size renders at the 1 MP automatic area (1024x1024, the first
reference's aspect ratio for an edit) rather than the native 2048x2048; `ggml_cpu`
and the GPU backends keep 2048x2048. The [Qwen-Image-2.1 card](models/qwenimage21.md)
has the measurements and the remaining diagnostic switches.

Qwen-Image-2.1 moved onto the shared diffusion runtime in 2026-11, and the switches of
the two transformers it retired (the native whole-graph forward and the pure-C#
transformer) were removed with them. Setting one stops the server or CLI at startup with
`<NAME> was removed: <advice> Unset it.` (`RemovedEnvironmentVariables` in
`TensorSharp.Runtime/RemovedCliFlags.cs`):

- `TS_QWEN21_FLASH`, `TS_QWEN21_PAD_MASK`, `TS_QWEN21_CUDNN_ATTENTION`,
  `TS_QWEN21_CUBLAS_MATMUL`, `TS_QWEN21_CUBLAS_MIN_ROWS`, `TS_QWEN21_GRAPH_REUSE`,
  `TS_QWEN21_GRAPH_TRACE`: the transformer runs as the runtime's graph programs, which
  choose their kernels per backend (on `ggml_cuda`, cuBLAS from 256 rows and cuDNN
  attention, as the removed native graph did) and keep their compiled plans.
- `TS_QWEN21_PREFIX_CACHE`: the prefix KV cache is always on; a cache larger than half
  the device's free memory is declined automatically, and that request recomputes the
  prefix every step.
- `TS_QWEN21_PREFIX_CACHE_TYPE`: the cache stores what attention reads (F16 on Metal and
  CUDA, F32 elsewhere), so cached steps equal uncached ones; the 8-bit storage (`q8_0`,
  `q8_0_v`) was removed.
- `TS_QWEN21_PREFIX_CACHE_MAX_MIB`: no replacement (the half-of-free-memory rule remains).
- `TS_QWEN21_CPU_MATMUL`, `TS_QWEN21_CPU_GATHER_V`, `TS_QWEN21_CPU_DEPTH`,
  `TS_QWEN21_CPU_MLP_ROWS`, `TS_QWEN21_CPU_ROUND_ACTIVATIONS`, `TS_QWEN21_CPU_GELU_FP16`,
  `TS_QWEN21_CPU_PROFILE`: the `cpu` backend runs the transformer's graph programs on the
  managed tensor executor; the pure-C# transformer these tuned was removed.
- `TS_QWEN21_MEMORY`: the run logs each phase's seconds and the residency plan
  (`[diffusion]` lines); the per-phase process memory report has no replacement.

The switches that chose between the paths of Qwen-Image-2.1's companions (the VAE, the
Qwen3-VL-8B text encoder and its vision encoder), or traced and profiled them, were removed
as well. Each companion keeps the path that was its default, and setting one of these stops
the server or CLI at startup in the same way:

- `TS_QWEN_VAE_GPU`, `TS_QWEN_VAE_FUSED`, `TS_QWEN21_VAE_FUSED`, `TS_QWEN21_VAE_ATTN`: the
  VAE runs its whole-VAE graph on `ggml_cuda` and `ggml_metal`, per convolution on the device
  on `ggml_cpu` and `ggml_vulkan` (Vulkan never ran the whole graph), and in managed code
  (packed GEMM) on `cpu`. On the GGML backends its attention always runs the device kernel;
  the managed one is used only if the device call fails.
- `TS_QWEN_VAE_CONV_TILE_BYTES`: a device convolution is split into horizontal bands once
  its im2col estimate passes a fixed 1 GiB.
- `TS_QWEN_VAE_FUSED_IM2COL_BUDGET`: the whole-VAE graph lowers a convolution to im2col up
  to a fixed 2 GiB of scratch, and above that to input-channel groups whose im2col fits it
  (ggml's direct convolution stages F16 on `ggml_metal` and `ggml_cuda`).
- `TS_QWEN_TE_FUSED`: the text encoder runs its whole trunk as one graph on every GGML
  backend (per operation only when that graph cannot be built), and per operation on `cpu`.
- `TS_QWEN_TE_CPU_MATMUL`: on `cpu` the text encoder's projections quantize their
  activations to 8 bits and run the multi-row integer GEMM (0.76-0.88 s for the 37-token
  default prompt on an i7-11800H, against 1.8-1.9 s for the packed F32 GEMM that `f32`
  selected, and about 1.4 s on `ggml_cpu`); the F32 GEMM was removed.
- `TS_QWEN21_TE_PRESCALE`: the text encoder's fused trunk multiplies without pre-scaling its
  activations; the older scaling was removed.
- `TS_QWEN21_VISION_FUSED`: the vision encoder in Qwen-Image mode is the Qwen-VL vision tower's
  graph program on every backend (see [Qwen 3.5, § 4.5](models/qwen35.md#45-vision-encoder-qwenvlvisiontower)).
- `TS_QWEN21_VAE_TRACE`, `TS_QWEN_VAE_PROFILE`, `TS_QWEN_VAE_POOL_TRACE`,
  `TS_QWEN_TE_TRACE_DIR`, `TS_QWEN_TE_TRACE_LAYER`, `TS_QWEN_TE_PROFILE`: no replacement;
  the run's `[diffusion]` line still reports each phase's seconds.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_QWEN21_EDIT_NOISE` | Qwen-Image-2.1 edits | `references` (or unset): an edit's initial noise is drawn on a Philox stream keyed to its reference images (8-bit pixels, SHA-256), so it never restarts from the noise that drew its source at the same seed and size. `seed`: edits draw the seed's text-to-image noise, as stable-diffusion.cpp does, for matched-noise comparisons; each such edit prints a line. Any other value fails the request. Text-to-image noise is the same either way | `references` | not registered | no |
| `TS_QWEN_IMAGE_CPU_MEMORY_CHECK` | Qwen-Image-2.1 on `cpu` | Before any work, a size whose estimated peak (the VAE decode: 2304 bytes per output pixel plus about 1.8 GiB; the denoise: 128 KiB per token plus 2.5 GiB and the mapped transformer) exceeds the machine's memory is refused with the largest square size that fits; one that only exceeds the memory free right now gets a warning. `0` skips the refusal | ON | not registered | no |
| `TS_CPU_GEMM_THREADS` | Qwen-Image-2.1 VAE on `cpu` | Width of the dedicated pool the managed VAE runs on. One thread per logical CPU by default: the convolutions are FMA-bound, and two SMT threads per core keep the single 512-bit FMA port busier (512x512 decode 7.9 -> 7.0 s). The text encoder and vision tower stay on the shared pool, where the extra spinning workers cost more than they give. Under `TS_CPU_POOL=0` the VAE runs `Parallel.For` capped at this width instead of its own pool | logical CPUs, at most 64 (clamped 1-512) | not registered | no |
| `TS_CPU_GEMM_KC` / `TS_CPU_GEMM_NT` | Qwen-Image packed GEMM on `cpu` (VAE, vision) | K chunk and N tile of the packed GEMM, for tuning; the result does not depend on them | `256` / `256` (clamped 16-4096 / 32-2048) | not registered | no |

On `cpu`, the prefix KV cache is a managed cache in host memory, and the free memory it
may take half of is the physical memory not in use.

## Out-of-Matrix MiniMax-H3-Image Knobs

MiniMax-H3-Image runs on the shared diffusion runtime, whose residency plan, VAE program and
refusals need no variable. These are the names it reads, and two removed ones; none is
registered in `EnvVarMatrix.All`. The [model guide](models/minimax-h3-image.md) has the
measurements.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_VIDEO_TEXT_ENCODER` / `TS_VIDEO_VAE` / `TS_VIDEO_TOKENIZER` | MiniMax-H3-Image (and MiniMax-H3) | The text encoder GGUF, the image VAE, and the folder holding `vocab.json`, `merges.txt` and `tokenizer_config.json`, as `--video-text-encoder` and `--video-vae` set them; TensorAgent publishes them from its catalog entry | found beside the denoiser (and its parent folder) by file name | not registered | no |
| `TS_DIFFUSION_PRODUCTS` | A diffusion model's wide products on `ggml_cuda` that run on cuBLAS: MiniMax-H3-Image and MiniMax-H3 DiTs (BF16 weights, and Q4_K projections, which take that route), the VAE decoders' F16 projections, Qwen-Image 2.1's Q4_K products; on `ggml_metal`, the same DiTs' products of Q4_K, Q5_K, Q6_K, Q8_0 and BF16 weights (an M5-class GPU) | What `--diffusion-products` (config key `diffusion-products`) sets and the native products read. `int8` rounds each DiT weight row and token to int8 and multiplies on int8 tensor cores: 17% faster at 16 MP on an H100 (bf16), 13-16% less per step on an A40 (Q4_K_M), 17.5-19.8 dB from the bf16 picture; on an M5 Pro the same arithmetic on the Metal 4 tensor API (59-61 TOPS against ggml-metal's 20-24 TFLOP/s) takes 45% off a MiniMax-H3-Image 2048x2048 step, 31-34% off a pDMD edit's and 21% off a Qwen-Image 2.1 Turbo step (docs/models/minimax-h3-image.md); `int8-all` does the same for the VAE decoders' F16 projections too (`ggml_cuda` only). An unknown value is a configuration error before a model loads. It replaces **`TS_H3_INT8_MATMUL`**, removed (stage S10, design D4): both hosts refuse to start with it set and name the option (`1` = `int8`, `all` = `int8-all`; `vae` alone has no replacement) | `bf16` (unset: the weights' own products) | not registered | no |
| `TS_H3_TE_GROUP` | the MiniMax-H3 text encoder trunk (both models) | `N` runs the trunk N layers at a time and drops each group's device copies (bit-identical conditioning). MiniMax-H3-Image no longer needs it on a 20 GB card: the pipeline releases the whole encoder before the denoise | off (one call) | not registered | no |
| `TS_H3_IMAGE_VAE_BATCH` | removed (stage S10) | The earlier native MiniMax-H3-Image decoder's tiles a call; the decoder and the variable were deleted with the legacy model (the runtime's VAE program sizes its own graph, one row of up to 64 tiles). Both hosts refuse to start with it set (`RemovedCliFlags`) | - | not registered | no |

## Out-of-Matrix Speculative-Decoding Knobs

These gate the optional speculative decode path in `TensorSharp.Cli` and
`TensorSharp.Server` (the NextN block embedded in Qwen 3.6, Qwen 3.8 27B, GLM 5.2
and GLM-5.3, Flash included; Gemma 4's separate `gemma4-assistant` draft GGUF; Qwen 3.8 Flash
Next's shared MTP head GGUF; DFlash / DFlash2 block
drafters for Muse-Glimmer and the Qwen 3.5 family; the gpt-oss-20b DFlash drafter; the DeepSeek V4.1
DSpark drafters; the weight-free n-gram
speculator). Speculation engages only for solo (non-concurrent) sequences and only
where the model declares it profitable, which is decided per model: Qwen
3.5/3.6/3.8 and GLM 5.2 / GLM-5.3 on every backend, GLM-5.3-Flash on every
backend (its NextN head and n-gram), Gemma 4 on the ggml backends and `cuda`, Qwen
3.8 Flash Next on every backend it loads on, Muse-Glimmer on every backend, DeepSeek V4.1
on every backend (n-gram and DSpark), Nemotron-H on every backend (n-gram and the Nemotron 3.5
MTP head), and GPT OSS on every backend (n-gram and the gpt-oss-20b DFlash drafter). Mistral 3
and Hunyuan Dense have no speculative trunk, so not even
n-gram runs there. They are not registered in `EnvVarMatrix.All` and are not
swept by the default TestMatrix config — the matrix feature catalog has no
speculative-decode feature today, so use explicit runs to exercise these.

Each knob has one `TS_SPEC_*` name, which the glm-dsa **native** loader reads too:
`TS_SPEC_DRAFT` from C++ while the model is loading (it sizes its graph cache from
it), and `TS_SPEC` on its managed side to decide whether to page a whole extra
256-expert decoder layer into VRAM. All are also settable via the `--spec*` flags
and `--draft-model` on both hosts. The old `--mtp-*` flags (and
`--spec-draft-model`, `--spec-draft-n-max`, `--spec-draft-conf-min`) and the old
`TS_MTP_*` variables were removed and now fail at startup naming their
replacement.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_SPEC` | Qwen 3.5/3.6/3.8, GLM 5.2, GLM-5.3, GLM-5.3-Flash (NextN head and n-gram), Gemma 4, Qwen 3.8 Flash Next, DeepSeek V4.1, Muse-Glimmer, Muse Spark (n-gram only, not under its native `--tp`), MiniMax-M3.1 (DSpark or n-gram, layer split only) (CLI + server) | Enable speculative decode for solo sequences | OFF (`0`) | not registered | no |
| `TS_SPEC_TYPE` | all of the above | Speculation algorithm: `auto` \| `draft-head` \| `block` \| `ngram` | `auto` | not registered | no |
| `TS_SPEC_DRAFT` | all of the above | Max tokens drafted per speculative step (1-64) | `8` | not registered | no |
| `TS_SPEC_PMIN` | all of the above | Draft-confidence gate; meaning is per algorithm | per algorithm (`0.15` / `0.35` / `0`) | not registered | no |
| `TS_SPEC_DRAFT_MODEL` | models whose drafter ships as its own GGUF (CLI + server) | Path to a separate drafter, recognised from the file's architecture: Gemma 4's `gemma4-assistant`, Qwen 3.8 Flash Next's shared MTP head, a DeepSeek V4.1 DSpark drafter (`deepseek41-dspark` or the 1017 `dflash` export), a DFlash / DFlash2 drafter (Muse-Glimmer, Qwen 3.5 family, GPT-OSS), or MiniMax-M3.1's DSpark `dflash` drafter, which only its native executor loads (layer split). Set by `--draft-model`, which also enables speculation unless `--no-spec` is given | none | not registered | no |

The design behind these — the three-layer split of model architecture,
speculation algorithm and speculator weights — is documented in
[Speculative Decoding in TensorSharp](speculative_decoding.md).

## Out-of-Matrix Muse-Glimmer & DFlash Knobs

The DFlash block drafter's knobs below are read by the shared drafter; none are registered in `EnvVarMatrix.All`. The
legacy Muse-Glimmer model's switches (`TS_MUSE_GLIMMER_PREFILL_CHUNK`, `_SWA_RING`, `_SWA_ROWS`, the layer and vision
traces, `TS_MUSE_GLIMMER_MLX_STAGE_PROFILE`, `TS_MLX_KV_MATERIALIZE_INTERVAL`) were removed with it in 2026-11: setting one
stops the server or CLI at startup with a message naming the replacement (`RemovedEnvironmentVariables` in
`TensorSharp.Runtime/RemovedCliFlags.cs`); see the [Muse-Glimmer card](models/muse-glimmer.md#7-environment-variables).
`TS_DFLASH_BATCHED_INJECT` was removed in 2026-11 and now stops the server or CLI at startup: it was read only by a
ggml_cuda deferred inject that nothing started. A batched speculative step drafts every request's block in one program and
writes every request's ring catch-up in one, wherever the drafter runs as graph programs.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_DFLASH_PREFILL_CHUNK` | any DFlash drafter | Tokens per speculative prefill forward (drives the TRUNK, not only the drafter) | `1024`, capped by the drafter ring and the trunk's own window | not registered | no |
| `TS_DFLASH_SELECTOR` | DFlash2 drafter | `0` drafts by per-position argmax instead of the candidate lattice (attribution only - the weights were trained with it) | ON | not registered | no |
| `TS_DFLASH_CONV` | DFlash2 drafter | `0` drops the grouped dynamic convolution (attribution only, as above) | ON | not registered | no |
| `TS_DFLASH_SELECTOR_DEBUG` | DFlash2 drafter (per-op path) | `1` prints the first blocks' lattice attribution: unary spread, transition spread, and whether the walk left the unary argmax | OFF | not registered | no |
| `TS_DSPINE_DUMP` | DSpine drafter | A directory: writes the first four drafts' inputs (every context feature row the ring holds, with its position, and the block) and outputs (candidates, lattice, chain) as `draftN.bin`, for `eng/dspine-reference.py real` to recompute from the checkpoint (diagnostic) | unset | not registered | no |
| `TS_DSPINE_BF16_POINTS` | DSpine drafter | `1` rounds the code bridge's activations to BF16 where the reference rounds them (raw, normalized rows, read projection, codes, packed projection, message, write delta, written row, next norm) instead of keeping F32 - to measure what TensorSharp's F32 activations change (diagnostic) | off | not registered | no |
| `TS_PREFIX_RELEASE_DEBUG` | Qwen 3.5 / 3.8 prefix cache | `1` logs retain/plan/settle decisions, demotions (`[prefix-demote]`) and their host syncs (`[prefix-sync]`), and on `--backend cuda` the prompt-end checkpoints that share their request's rows, the slots a next turn takes over and the copies (`[prefix-share]`) | OFF | not registered | no |
| `TS_GGML_HOST_POOL_MB` | GGML CUDA host allocations | Byte budget for keeping freed host blocks of any size for reuse (fresh mappings page-fault on first touch); `0` keeps only the small count-bounded pool | `min(8 GiB, RAM/16)` | not registered | no |
| `TS_BATCHED_SPEC_LOG` | Batched speculative decoding | `1` prints each batched step's kept tokens and draft / verify / commit / drafter-commit milliseconds (`[batched-spec]`) | OFF | not registered | no |
| `TS_SCHED_STEP_LOG` | Continuous batching executor | `1` prints one line per step: the idle gap since the previous step, the serving path's milliseconds and each sequence's prefill/decode tokens (`[step]`) | OFF | not registered | no |
| `TS_SCHED_PARALLEL_SAMPLE` | Continuous batching executor | `0` samples a batched decode step's rows one after another. On, a step of four or more rows samples them in parallel, each with its own sampler (its own RNG and buffers), so the draws are the same; a full-vocabulary top-k over Qwen's 248K tokens is ~0.3 ms a row on the host | ON | not registered | no |
| `TS_SCHED_PIPELINE_DECODE` | removed | Was `0` = decode a layer-split model's two in-flight decode groups as one batch (`IPipelinedBatchedDecode`, which no model has implemented since the Qwen 3.8 Flash Next direct-CUDA engine was removed). Setting it now stops the host with advice | — | not registered | no |
| `TS_GPU_LOCK_YIELD_MS` | Continuous batching executor | Longest a step waits for a request thread already waiting on the model's GPU lock (prompt media preparation) before taking the lock itself; `0` takes it first | `100` | not registered | no |
| `TS_PREFIX_ASYNC_SAVE` | Prefix checkpoint persistence | `0` writes shared-prefix checkpoint files on the engine worker (inline export, write and fsync) instead of in the background; background saves need 32 GB of host memory | ON | not registered | no |
| `TS_SCHED_PREFILL_FCFS` | Continuous batching scheduler | `1` gives a step with no decode in flight to prompts oldest first instead of an even share per prompt | OFF | not registered | no |
| `TS_SCHED_MIXED_PREFILL_TOKENS` / `TS_SCHED_MIXED_PREFILL_FCFS` | Continuous batching scheduler | Prompt tokens a step that also decodes may carry across all its prefilling sequences (`0`: only the per-sequence chunk bound); FCFS keeps that budget on the oldest prompt. | none / OFF | not registered | no |
| `TS_SCHED_MIXED_STEP` | removed | Was `0` = keep a step's prompt chunk out of its batched speculative verify (`IMixedStepPrefillTarget`, which no model has implemented since the Qwen 3.5 / 3.8 direct-CUDA engine was removed). Setting it now stops the host with advice; `TS_SCHED_MIXED_PREFILL_TOKENS` still bounds a mixed step's prompt tokens | — | not registered | no |
| `TS_QWEN_VISION_DUMP` | Qwen-VL vision tower (Qwen 3.5 / 3.8, Qwen3-VL, MiniMax-H3) | Directory to write each image's (each video pair's) projected rows (int32 count + float32 values) for `eng/validation/compare-vision-embeddings.py` | unset | not registered | no |
| `TS_QWEN_VISION_WARMUP` | Qwen-VL vision tower | `0` skips the blank-frame encode at projector load on a GPU backend (about 0.4 s; the first image or clip then pays the tower's one-time device setup) | ON | not registered | no |
| `TS_QWEN_VISION_BATCH_PATCHES` | Qwen-VL vision tower (video) | Patches of a clip's frame pairs stacked per program (`0`: one pair a program) | `8192` | not registered | no |
| `TS_SPEC_ADAPTIVE` | Speculative decoding (all drafters) | `0` disables the cost governor, so drafting is never measured against a plain baseline and never parked. For A/B measurement: a governor round's baseline steps are plain decodes and they are not free | ON | not registered | no |
| `TS_SPEC_TURNS` | Speculative decoding with concurrent decoders on a trunk without a batched verify | `0` never takes speculative turns, `1` takes them wherever the trunk can. A turn: one sequence takes solo speculative steps on its own holder (up to 64) while the others wait, then the one served longest ago takes it, instead of every sequence decoding one token per batched step. Unset: where the trunk prefers it (`ISpeculativeTarget.SpecTurnsPreferred`; no model prefers it now - Qwen 3.8 Flash Next on `ggml_metal` did until its arena batched the attention halves over the slots: M5 Pro, ISTA `Q2_0`, parallel_2 38.4 tok/s batched against 37.0-37.9 in turns, parallel_4 44.7-44.9 against 38.1-39.7) | off (model preference) | not registered | no |
| `TS_GGML_LOG_DEBUG` | GGML backends | `1` passes ggml's DEBUG log channel through instead of dropping it. Carries the CUDA backend's "CUDA graph warmup complete"/"reset" lines, which are the only way to see whether a graph is actually being CUDA-graph-captured | OFF | not registered | no |
| `TS_GGML_ROW_INVARIANT_DECODE` | Speculative verify windows and batched decode, `ggml_cuda` | `1` computes every row of a step of 2 to 64 rows (a verify window, several sequences' decode rows) as the one-row decode step at its position computes it, bit for bit, so greedy speculative decoding and batched greedy decoding answer exactly as plain greedy decoding: quantized products past the matrix's one-layout width in one pass with ggml-cuda's one-column mat-vec arithmetic, float products a row each, each token's experts as one-token routes, each attention row as ggml-cuda's one-row flash attention, and the norm's fused weight-add/rotation kept unfused at decode size; a drafter's steps keep ggml's kernels. Only a decoder's decode steps and verify windows change: prompt chunks, diffusion and vision networks and speech heads keep ggml's kernels and fusions. Every prompt is computed alone, in chunks of 2,048 tokens in steps of its own (a lone request's too): prompts prefilled together, or beside other requests' decode rows, rounded apart from a lone run's, so concurrent greedy requests parted from their lone runs (four Qwen4-35B-A3B requests: 3 or 4 of 4; Gemma 4 E4B: 1 of 4); alone, 4 of 4 answer as their lone runs, for the last of four short prompts' first token 228 to 276 ms against 137 to 249 ms and 1 to 5% of the four requests' total time. A synthetic Qwen3.5 MoE's four-request decode still parted from its lone runs at one request (GGML_CUDA_DISABLE_FUSION=1 holds it: one of ggml-cuda's fusions rounds a row by the step's sequences); Qwen4-35B-A3B's did not. The mode's one-row step keeps the norm's weight multiply unfused, so its greedy text can differ from the default one-row step's. Without it a verify row rounds apart from the decode row and greedy speculative text can part from plain greedy text at near-ties. A40, ggml v1.3.0: verify rows of 2 / 4 / 8 / 16 bit-exact on Qwen4-35B-A3B UD-Q4_K_XL and Gemma 4 E4B Q8_0 (off: no row of 96 exact; Qwen4 top-1 flips 5 to 8 of 96); 160-token greedy text matched plain greedy on every prompt with DFlash2 on Qwen4 (off: 3 of 4 parted) and n-gram on Gemma 4 (off: 2 of 4 parted), and four requests decoding together matched their lone runs (off: 2 to 4 of 4 parted); so did Qwen4's MTP head and DFlash2 at three drafts on every prompt, forced and governed, once verify buffers given back drop the plans traced over them (#507; before it one MTP prompt in three parted in both modes, its windows running over freed device copies). Cost: one-row decode Qwen4 10.5 ms in both modes, Gemma 4 11.3 vs 11.5 ms; verify windows of 2 / 4 / 8 / 16 rows Qwen4 12.7 / 16.1 / 22.0 / 28.2 ms off vs 13.7 / 18.2 / 33.1 / 62.2 ms on, Gemma 4 11.9 / 12.8 / 14.7 / 18.7 vs 12.6 / 14.3 / 29.2 / 62.2 ms (mat-vec arithmetic where ggml takes tensor cores); speculative tokens/s Qwen4 DFlash2 -13% at 4 drafts and -3 to -14% at 3, its MTP head (3 drafts) -4 to -10%, Gemma 4 n-gram -9 to -19% at 8 drafts and -1 to -4% at 3 | off | not registered | no |

## Out-of-Matrix Muse Spark Knobs

Muse Spark's native whole-model executor is selected and sized by these switches.
None are registered in `EnvVarMatrix.All`. The full list, including the per-op
path's opt-in optimizations, is in the
[Muse Spark card](models/muse-spark.md#options).

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_MUSE_SPARK_NATIVE` | Muse Spark | `0` selects the per-op path; `1` also runs the native executor on `ggml_cpu`. `--tp N` on `ggml_cuda` runs the native executor tensor-parallel over the first N CUDA GPUs through ggml's meta backend (choose them with `CUDA_VISIBLE_DEVICES`; `TENSORSHARP_TP_DEVICES` is refused); `0` keeps the per-op TP path, which `--tp` on `ggml_vulkan` always uses | ON for `ggml_cuda` / `ggml_vulkan` | not registered | no |
| `TS_MUSE_SPARK_CPU_MOE` | Muse Spark (native) | `auto` places each expert stack separately, keeping as many on the GPUs as fit and as few bytes as possible on the host; overrides `--n-cpu-moe`. Under native `--tp` every expert stays in GPU memory | OFF | not registered | no |
| `TS_MUSE_SPARK_PLAN_SLOTS` | Muse Spark (native) | Sliding-window rings reserved in the placement plan; set to the concurrency plus one for the shared-prefix checkpoint | `1` | not registered | no |
| `TS_MUSE_SPARK_UBATCH` | Muse Spark (native) | Prefill micro-batch rows; a graph that does not fit runs that call in halved micro-batches | `2048` | not registered | no |
| `TS_MUSE_SPARK_DEV0_RESERVE_MB` | Muse Spark (native) | Extra memory kept free on GPU 0, e.g. for the vision encoder | `0` | not registered | no |
| `TS_MUSE_SPARK_HOST_NUMA` | Muse Spark (native) | `0` keeps host experts in the GGUF mapping instead of NUMA-local copies with pinned workers | ON with two or more NUMA nodes | not registered | no |
| `TS_MUSE_SPARK_WARM_POOLS` | Muse Spark (native, GPUs) | `0` skips the full-size prefill at load that grows ggml-cuda's kernel-scratch pools to their peak before slots take the memory; with pipelined prefill on, the load also runs a short pipelined prefill (which `0` skips too) that builds the pipeline's scheduler and checks that it engages | ON with GPUs | not registered | no |
| `TS_MUSE_SPARK_PIPELINE` | Muse Spark (native, layer split) | Pipelined prefill: a prompt call is cut into micro-batches, and GPU k works on one while GPU k+1 works on the one before. Unset = automatic (on with two or more GPUs, all CUDA-family, no host experts, `TS_MUSE_SPARK_PROFILE` unset, not `--tp`); `1` forces it (refused on a multi-GPU non-CUDA backend and under `--tp`); `0` turns it off; any other value refuses the load. The load log prints `pipelined prefill: on (...)` or `off (reason)` | automatic | not registered | no |
| `TS_MUSE_SPARK_PIPELINE_UBATCH` | Muse Spark (native, pipelined prefill) | Fixed micro-batch rows for pipelined prefill, an integer in [1, `TS_MUSE_SPARK_UBATCH`]; anything else refuses the load. Unset = adaptive: about a quarter of each call, between 512 rows and the prefill ubatch, smaller (down to 128 rows) where a long context's masks would exceed the staging budget | adaptive | not registered | no |

## Out-of-Matrix MiniMax-M3.1 Knobs

MiniMax-M3.1-Flash (`minimax-m3`) runs only on its native whole-model executor
(`ggml_cuda`, with `ggml_cpu` as a correctness path), and these variables are
every `TS_MINIMAX_M3_*` setting the executor and its managed glue read. None
are registered in `EnvVarMatrix.All`. The managed side hands `_LAYER_SPLIT`,
`_UBATCH`, `_THREADS` and `_CPU_MOE` to the executor as load arguments and
forwards the others, so values set inside the .NET process reach it too. The
placement flags themselves (`--layer-split N`, `--tp N`, `--n-cpu-moe N`,
`--draft-model`) are documented in the
[MiniMax-M3.1 card](models/minimax-m3.md#running-it).

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_MINIMAX_M3_MSA` | MiniMax-M3.1 | Attention path. `auto`: micro-batches whose last position is below 2048 run dense flash attention (exactly the sparse result there), others run sparse attention through TensorSharp's MSA kernels on CUDA GPUs and through upstream ggml ops elsewhere (always the ggml ops under `--tp`). `dense`: dense everywhere (debugging; changes results from position 2048 on). `ggml`: sparse attention through upstream ggml ops for every micro-batch. `kernel`: TensorSharp's kernels for every micro-batch (on a CPU-only load, their CPU reference); refused on a GPU that cannot run them and under `--tp`. Any other value refuses the load | `auto` | not registered | no |
| `TS_MINIMAX_M3_MSA_CHUNK_MB` | MiniMax-M3.1 (sparse prompt segments on the ggml path) | Byte budget of one token chunk of a sparse prompt segment's masked attention; also added to each GPU's placement reserve. Must be a positive number of MiB, or the load is refused | `256` | not registered | no |
| `TS_MINIMAX_M3_INDEXER_F16` | MiniMax-M3.1 | F16 copies of the F32 indexer projections for decode-shaped graphs (at most 8 rows), which halves the indexer bytes a decode step reads; prompts keep reading the F32 originals. `0` keeps F32 only | on with GPUs, off on a CPU-only load | not registered | no |
| `TS_MINIMAX_M3_FUSE_QKV` | MiniMax-M3.1 | Concatenate the same-typed Q, K and V projections, and the indexer's q and k projections, into one matrix each (one weight read and one launch). `0` keeps them separate | on | not registered | no |
| `TS_MINIMAX_M3_LAYER_SPLIT` | MiniMax-M3.1 (layer split) | Explicit layers per GPU, comma-separated non-negative counts summing to 60 and at most one per GPU; a longer list raises the GPU count. A malformed list, or one that does not fit, refuses the load. Refused with `--tp` | automatic placement | not registered | no |
| `TS_MINIMAX_M3_UBATCH` | MiniMax-M3.1 | Prefill micro-batch rows; also bounds one speculative verify (draft plus anchor) | `2048` | not registered | no |
| `TS_MINIMAX_M3_THREADS` | MiniMax-M3.1 | CPU backend threads of a GPU-only load. CPU-only loads use the available parallelism; host experts beside GPUs use half of it (their decode is memory-bandwidth bound, and the other half keeps the serving process's own threads off the expert workers' cores); `--cpu-moe-threads N` / `TS_CPU_MOE_THREADS` override both | available parallelism (half with host experts) | not registered | no |
| `TS_MINIMAX_M3_CPU_MOE` | MiniMax-M3.1 (layer split) | `auto` places only the routed-expert stacks (gate, up and down separately) that do not fit on the GPUs in system RAM, and overrides `--n-cpu-moe`. It does not cap the context (it moves experts to the host instead), so set `MAX_CONTEXT` with it. Under `--tp` every expert stays in GPU memory | off | not registered | no |
| `TS_MINIMAX_M3_PLAN_CTX_TOKENS` | MiniMax-M3.1 | K/V tokens the placement reserves across all slots; set to the context times the concurrent requests plus one (the shared-prefix checkpoint). A value that is not a positive token count is said and replaced by the default | one full context | not registered | no |
| `TS_MINIMAX_M3_VRAM_RESERVE_MB` | MiniMax-M3.1 | Per-GPU memory the placement keeps for compute buffers and ggml-cuda's scratch pool, on top of which come the sparse chunk budget and, under `--tp`, the reduction buffers | `2048` + ubatch / 4 | not registered | no |
| `TS_MINIMAX_M3_DEV0_RESERVE_MB` | MiniMax-M3.1 | Extra memory kept free on GPU 0, e.g. for the vision encoder | `0` | not registered | no |
| `TS_MINIMAX_M3_KV_PAD` | MiniMax-M3.1 | Granularity, in rows, of the attention windows a graph is built for: decode reuses one graph shape over a stretch of this many positions. Rounded up to a multiple of the 128-row MSA block, with a warning | `256` | not registered | no |
| `TS_MINIMAX_M3_BD_KV_PAD` | MiniMax-M3.1 (batched decode) | The window granularity of batched decode graphs, where N sequences cross window boundaries N times as often; kept a multiple of `TS_MINIMAX_M3_KV_PAD` | 2 × `TS_MINIMAX_M3_KV_PAD` | not registered | no |
| `TS_MINIMAX_M3_SLOT_INIT_ROWS` | MiniMax-M3.1 | Initial K/V rows of a sequence slot (rounded to the KV pad, at most the context); rows double on demand | `4096` | not registered | no |
| `TS_MINIMAX_M3_SLOT_HEADROOM_MB` | MiniMax-M3.1 | Free memory a new slot or KV growth must leave on each GPU | `256` | not registered | no |
| `TS_MINIMAX_M3_ADMIT_GRAPH_MB` | MiniMax-M3.1 | Most graph memory a new slot or KV growth keeps free on top of the headroom, so one long prefill's graph does not make every later slot evict retained prefix state | `512` | not registered | no |
| `TS_MINIMAX_M3_GRAPH_CACHE` | MiniMax-M3.1 | Built graphs kept in the shape-keyed LRU. Under `--tp` the cache keeps one graph, and a value above 1 refuses the load | `12` | not registered | no |
| `TS_MINIMAX_M3_NODES_PER_LAYER` | MiniMax-M3.1 (diagnostic) | Override the graph node budget per layer that the executor otherwise derives from the graph's segments | derived | not registered | no |
| `TS_MINIMAX_M3_PIPELINE` | MiniMax-M3.1 (layer split) | Pipelined prefill: a prompt call is cut into micro-batches, and GPU k works on one while GPU k+1 works on the one before. Unset = automatic (on with two or more GPUs, all CUDA-family, no host experts, `TS_MINIMAX_M3_PROFILE` unset, not `--tp`); `1` forces it (refused on a multi-GPU non-CUDA backend and under `--tp`); `0` turns it off; any other value refuses the load. The load log prints `pipelined prefill: on (...)` or `off (reason)` | automatic | not registered | no |
| `TS_MINIMAX_M3_PIPELINE_UBATCH` | MiniMax-M3.1 (pipelined prefill) | Fixed micro-batch rows for pipelined prefill, an integer in [1, `TS_MINIMAX_M3_UBATCH`]; anything else refuses the load. Unset = adaptive: the micro-batch count that minimizes the pipeline's estimated time (2 for 2,048 tokens, 3 for 4,096, 4 for 8,192 on eight A40s), between 256 rows and the prefill ubatch, smaller (down to 128 rows) where a long context's masks would exceed the 96 MiB staging budget | adaptive | not registered | no |
| `TS_MINIMAX_M3_WARM_POOLS` | MiniMax-M3.1 (GPUs) | `0` skips the full-size prefill at load that grows ggml-cuda's kernel-scratch pools to their peak before slots take the memory; with pipelined prefill on, the load also runs a short pipelined prefill (which `0` skips too) that builds the pipeline's scheduler and checks that it engages | on with GPUs | not registered | no |
| `TS_MINIMAX_M3_HOST_NUMA` | MiniMax-M3.1 (host experts, Linux) | With two or more NUMA nodes, copy every host expert stack into memory beside the pinned worker that reads it; `0` serves them from the GGUF mapping | on with two or more NUMA nodes | not registered | no |
| `TS_MINIMAX_M3_NUMA_BATCH_GB` | MiniMax-M3.1 (NUMA host experts) | GiB of host expert stacks the NUMA copy reads per batch before it drops that batch's file pages | `16` | not registered | no |
| `TS_MINIMAX_M3_HOST_MOE_TOKENS` | MiniMax-M3.1 (host experts) | Batches of 2 to N tokens run host experts through TensorSharp's static-row kernel (ggml's quantization and dot products); `0` keeps ggml's `mul_mat_id` | `16` | not registered | no |
| `TS_MINIMAX_M3_CPU_REPACK` | MiniMax-M3.1 (host experts) | `1` repacks host expert stacks into ggml's CPU_REPACK layout instead of serving them from the mapping; only without NUMA placement. Refused under `--tp` | off | not registered | no |
| `TS_MINIMAX_M3_OP_OFFLOAD` | MiniMax-M3.1 | Let ggml's scheduler copy host weights to a GPU for large batches | on only without host experts | not registered | no |
| `TS_MINIMAX_M3_WARM_HOST` | MiniMax-M3.1 (host experts) | Prefault the host-mapped expert weights at load when they plus 8 GiB fit the host allowance (the cgroup limit); otherwise the load logs that it skipped the prefault. `0` never prefaults | on | not registered | no |
| `TS_MINIMAX_M3_LOAD_CHUNK_MB` | MiniMax-M3.1 | Weight-upload chunk size | `64` | not registered | no |
| `TS_MINIMAX_M3_LOAD_THREADS` | MiniMax-M3.1 | Weight-upload reader threads (also the host-prefault threads) | `16` | not registered | no |
| `TS_MINIMAX_M3_DROP_UPLOAD_CACHE` | MiniMax-M3.1 | Release each uploaded chunk's page cache once it is on the device (`posix_fadvise` on Linux, `F_NOCACHE` on macOS; a warned no-op elsewhere). `0` keeps the pages cached | on | not registered | no |
| `TS_MINIMAX_M3_DSPARK_GRAPHS` | MiniMax-M3.1 DSpark drafter | Draft graphs kept (one per sequence slot, least recently used first) | `4` | not registered | no |
| `TS_MINIMAX_M3_EXEC_DEBUG` | MiniMax-M3.1 (diagnostic) | `1` logs one stderr line per state-changing executor call (what the scheduler asked for, the active slot's head and the wall time), plus slot growth, graph builds and host time per phase | off | not registered | no |
| `TS_MINIMAX_M3_PROFILE` | MiniMax-M3.1 (diagnostic) | `N` > 0 times every graph node synchronously and prints a per-backend, per-op summary every N graph computations. Defeats CUDA graphs, turns pipelined prefill off, and is refused under `--tp` | `0` | not registered | no |

## Out-of-Matrix DeepSeek V4.1 Knobs

DeepSeek V4.1 runs on the shared decoder runtime on every backend since stage S11 (2026-12) and reads the shared
runtime's variables (KV cache, host experts, speculation, placement). The engines it ran on before were removed with
their variables: the native whole-model ggml graph, the direct-CUDA engine and the pure-C# executor. Setting one of those
variables stops the server or CLI at startup with `<NAME> was removed: <advice> Unset it.` (`RemovedEnvironmentVariables`
in `TensorSharp.Runtime/RemovedCliFlags.cs`); the [V4.1 card](models/deepseek41.md#environment-variables) lists them. The
three loader variables were renamed: `TS_DSV4_LOAD_THREADS`, `TS_DSV4_LOAD_CHUNK_MB` and `TS_DSV4_LOAD_STATS` stop the host
with "renamed to" and the name below. None are registered in `EnvVarMatrix.All`.

| Variable | Applies to | Effect | Baseline | In matrix |
|---|---|---|---|---|
| `TS_DSV41_YOCO_KEEP` | V4.1 prompt calls, every backend | YOCO bounded replay, after DeepInfer's YOCO prefill truncation. From the first ratio-1 layer on (layer 20 of 40) a prompt call computes only its last N positions, so prefill is **approximate**; `0` runs every layer over every position. Calls that carry an image, verify windows and one-row steps always run every row; a DSpark drafter whose target layers come at or before the replay layer turns it off; a rewind into a call's skipped positions re-prefills. The 1017 UD-IQ2_XXS on four A40s, paired wikitext-2 NLL: +0.60% perplexity against exact prefill | `140` (on) | no |
| `TS_LOAD_THREADS`, `TS_LOAD_CHUNK_MB`, `TS_LOAD_STATS` | removed (GLM-5.3-Flash stage S11) | Were the reader threads, read size and timing printout of `CudaWeightArena`, the direct-CUDA engines' weight uploader, deleted in S11 with its last user (the GLM-5.3-Flash direct-CUDA engine); they had replaced `TS_DSV4_LOAD_*`. Setting one now stops the host with advice: every family loads on the shared decoder runtime, whose loader sizes its own reads | - | no |

## Out-of-Matrix GLM 5.x (`glm-dsa`) Knobs

These configure the GLM-5.2 / GLM-5.3 (`glm-dsa`) executor — the native whole-model ggml
path used by `ggml_cuda` / `ggml_vulkan` / `ggml_cpu` / `ggml_metal`, and the
managed per-op path used by `cpu` and `cuda`. None are registered in
`EnvVarMatrix.All`, so the default TestMatrix sweep does not touch them; the
full list with context is in the [GLM card](models/glm.md#environment-knobs).
GLM-5.3-Flash (`glm5next`) runs only on the shared decoder runtime, which reads
no `TS_GLM_*` variable: it follows the shared runtime's settings (`TS_SCHED_*`,
`TS_CPU_THREADS` on `cpu`, `--cpu-moe-threads` / `TS_CPU_MOE_THREADS`, `MAX_CONTEXT`,
`KV_CACHE_DTYPE`). Stage S11 (2026-12-17) deleted its previous engine, and with it
the four variables only that engine read; they are the `removed` rows below, and
setting one stops the server or CLI at startup with advice
(`RemovedEnvironmentVariables` in `TensorSharp.Runtime/RemovedCliFlags.cs`). The
tensor-parallel knobs (`TS_GLM_TP_SHARD`, `TS_GLM_TP_OVERSUBSCRIBE`) live in the
TP table below.

| Variable | Applies to | Effect | Baseline | Values swept | In matrix |
|---|---|---|---|---|---|
| `TS_GLM_NATIVE` | GLM 5.x | `0` runs the managed per-op path on a GGML backend instead of the native whole-model graph — the A/B that proves the two agree | `1` (native) | `0`, `1` | no |
| `TS_GLM_UBATCH` | GLM 5.x | Prefill micro-batch. `2048` is faster on long prompts when VRAM allows: pp2048 1145.8 vs 918.9 t/s on 3x RTX PRO 6000 | `1024` | `512`, `1024`, `2048` | no |
| `TS_GLM_THREADS` | GLM 5.x on `ggml_cpu` | CPU-backend thread count; every usable CPU instead with `--n-cpu-moe` / `--cpu-moe` or no GPU, and `--cpu-moe-threads` (then an inherited `TS_CPU_MOE_THREADS`) overrides either | min(cores, 32) | — | no |
| `TS_GLM_OP_OFFLOAD` | GLM 5.x on GGML | Scheduler op-offload; turned off automatically once any layer's experts are host-resident | auto | `0`, `1` | no |
| `TS_GLM_VRAM_RESERVE_MB` | GLM 5.x on GGML | Per-device headroom the layer split leaves for compute buffers before it starts placing layers | `3072` | — | no |
| `TS_GLM_GRAPH_CACHE` | GLM 5.x on GGML | How many built+allocated graphs are kept, so a repeated shape replays instead of rebuilding | `8` | — | no |
| `TS_GLM_PLAN_SLOTS` | GLM 5.x on GGML without `MAX_CONTEXT` | How many sequence slots the automatic context size leaves room for; each slot holds a whole context, so N concurrent requests at full context need N | `1` | `1`-`256` | no |
| `TS_GLM_SLOT_HEADROOM_MB` | GLM 5.x on GGML | Memory a sequence slot beyond the planned ones must leave on each device besides room for another graph as large as the largest cached one; a slot that does not fit is refused and its request waits | `1024` | — | no |
| `TS_GLM_NODES_PER_LAYER` | GLM 5.x on GGML | Graph node budget per layer per rank | `256` | — | no |
| `TS_GLM_MOE_MMAP` | GLM 5.x with `--n-cpu-moe` | `0` copies host-resident experts into a private buffer instead of multiplying them in place out of the GGUF mapping | `1` (mapped) | `0`, `1` | no |
| `TS_GLM_LOAD_THREADS` / `TS_GLM_LOAD_CHUNK_MB` | GLM 5.x | Weight-load parallelism and chunk size — 16 reader threads across the six shards move 218 GiB in ~37 s (5.9 GiB/s) from a warm page cache | `16` / `64` | — | no |
| `TS_GLM_TRACE` | GLM 5.x (diagnostic) | Layer list (or `all`) to dump per-layer activation sums in `llama-eval-callback`'s layout, for diffing against llama.cpp | unset | — | no |
| `TS_GLM_BD_DEBUG` | GLM 5.x (diagnostic) | `1` narrates each batched decode step: which slots took part, whether the graph was reused or rebuilt, and how far it got | `0` | `0`, `1` | no |
| `TS_GLM_DEBUG` / `TS_GLM_DEBUG_LAYERS` | GLM 5.x on the managed per-op path (`cpu` / `cuda` / `TS_GLM_NATIVE=0`, diagnostic) | Per-layer activation trace: shape, sum and leading values of every named intermediate, tagged to match `llama-eval-callback` so the two can be diffed tag by tag. `TS_GLM_DEBUG=1` traces layer 0 only; `TS_GLM_DEBUG_LAYERS` takes a layer list. For the native executor use `TS_GLM_TRACE` instead | unset | — | no |
| `TS_GLM_PERF` | removed (stage S11) | Was the stage timer of the GLM-5.3-Flash direct-CUDA engine, deleted in S11. Setting it now stops the host with advice: `TS_CUDA_PROFILE` on `--backend cuda`, `TS_GGML_NODE_PROFILE` on the GGML backends | — | removed (hard error) | no |
| `TS_GLM_GRAPHS` | removed (stage S11) | Was that engine's decode-step CUDA graph capture; the shared runtime's executors capture and cache their own graphs. Setting it now stops the host with advice | — | removed (hard error) | no |
| `TS_KDA_SCAN_R4` | removed (stage S11) | Was `1` = that engine's KDA (gated-delta) scan with four state rows a warp for every scan; the runtime's executors run the KDA scan measured fastest on the device. Setting it now stops the host with advice | — | removed (hard error) | no |
| `TS_GLM_TP_GRAPH_OPTIMIZE` | removed (stage S11) | Was `0` = skip the graph optimizer pass of GLM-5.3-Flash's segmented tensor-parallel graphs in the native executor, which S11 deleted; GLM-5.3-Flash's `--tp` runs on the shared runtime, and `glm-dsa`'s `--tp` never used those graphs. Setting it now stops the host with advice | — | removed (hard error) | no |

## Out-of-Matrix Tensor Parallelism & Distributed Inference Knobs

These variables configure tensor parallelism (splitting a model across multiple
GPUs) and distributed multi-node TP over a peer-to-peer TCP mesh. They are
not registered in `EnvVarMatrix.All` and are not swept by the default TestMatrix
config — TP requires multiple GPUs, which the standard single-GPU test harness
does not exercise. TP runs on the direct `cuda` backend and on the GGML CUDA /
Vulkan backends (`ggml_cuda`, `ggml_vulkan`). `TENSORSHARP_TP_DEGREE`,
`TENSORSHARP_TP_NODE_ID`, and `TENSORSHARP_TP_PEERS` are also settable via the
`--tp`, `--tp-node-id`, and `--tp-peers` flags on both `TensorSharp.Cli` and
`TensorSharp.Server`.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TENSORSHARP_TP_DEGREE` | all autoregressive models; `cuda`, `ggml_cuda`, `ggml_vulkan` backends | Number of local GPUs to split the model across (Megatron-LM column/row-parallel) | `1` (single GPU) | not registered | no |
| `TENSORSHARP_LAYER_SPLIT_DEGREE` | architectures supporting layer split | Local whole-layer placement GPU count, equivalent to `--layer-split N`; mutually exclusive with TP | `1` | not registered | no |
| `TENSORSHARP_LAYER_SPLIT_DEVICES` | Shared GGML layer executors, including Mistral 3 and Qwen 3.8 Flash Next | Comma-separated device ordinals, e.g. `0,2`; independent of `TENSORSHARP_TP_DEVICES`; the native `glm-dsa` executor uses `CUDA_VISIBLE_DEVICES` | `0..N-1` | not registered | no |
| `TENSORSHARP_TP_DEVICES` | local TP on the GGML backends | Comma-separated GPU ordinals the ranks map to (e.g. `0,2`). Muse Spark's native `--tp` uses the first N CUDA GPUs and refuses a load with this set; use `CUDA_VISIBLE_DEVICES` there | `0..tp-1` | not registered | no |
| `TENSORSHARP_TP_NODE_ID` | Architectures/backends supporting distributed TP or layer split | This node's 0-based ID; must be set with `TENSORSHARP_TP_PEERS` | unset (disabled) | not registered | no |
| `TENSORSHARP_TP_PEERS` | Architectures/backends supporting distributed TP or layer split | Comma-separated `host:port` list of all nodes; must be set with `TENSORSHARP_TP_NODE_ID`; IPv6 uses `[address]:port` | unset (disabled) | not registered | no |
| `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS` | distributed TP and layer split | Deadline for connection retries, inbound accepts and mesh handshakes | `120` seconds | not registered | no |
| `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS` | distributed TP and layer split | Read/write inactivity timeout on peer sockets; heartbeats keep idle control waits alive | `300` seconds | not registered | no |
| `TENSORSHARP_TP_OPERATION_TIMEOUT_SECONDS` | distributed TP and layer split | Complete data-frame deadline, including heartbeat-only waits and partial transfers; idle controls and load barriers exempt | receive timeout | not registered | no |
| `TENSORSHARP_TP_SOCKET_BUFFER_BYTES` | distributed TP and layer split | Optional socket send/receive buffer budget, at least 4096 bytes; tune only against measured routes | OS default | not registered | no |
| `TENSORSHARP_TP_DISABLE_P2P` | local TP, `cuda` backend | `1` forces every cross-GPU transfer through host staging instead of CUDA peer-to-peer DMA (matches no-peer hardware such as A16 vGPU profiles) | off (P2P used when the pair passes the DMA self-test) | not registered | no |
| `TENSORSHARP_TP_HOST_ALLREDUCE` | local TP, `cuda` backend | `1` runs the local AllReduce through host memory (device→host, sum, host→device) instead of the device-to-device path — diagnostic fallback | off (device-to-device) | not registered | no |
| `TS_GGML_TP_PARALLEL` | local TP, GGML backends | `0` drives the ranks sequentially instead of concurrently (diagnostic) | on (concurrent rank workers) | not registered | no |
| `TS_GGML_TP_FUSED_MATMUL` | removed | Was `1` = submit both ranks' linears from one thread (never the default; measured 2.3× slower on Qwen 3.5 35B). Setting it now stops the host with advice | — | removed (hard error) | no |
| `TS_GGML_TP_DEVICE_AR_THRESHOLD` | local TP, GGML backends | Element count above which AllReduce uses the device collective instead of the host reduction | `262144` | not registered | no |
| `TS_GGML_F32_RESIDENT` | GGML backends | `0` binds F32 linear weights per call instead of keeping them device-resident (diagnostic) | on (device-resident) | not registered | no |
| `TS_GLM_TP_SHARD` | GLM 5.x under TP on GGML (`glm-dsa`) | Which halves of the split are applied: `1` heads, `2` routed experts, `3` both. The experts are split row-wise inside every expert rather than by expert id, because `ggml_mul_mat_id` needs a token's selected expert ids to stay distinct | `3` (both) | `1`, `2`, `3` | no |
| `TS_GLM_TP_OVERSUBSCRIBE` | GLM 5.x under TP on GGML (`glm-dsa`) | `1` packs several ranks onto one GPU so the split can be checked for correctness on a single-GPU machine | `0` (one rank per GPU) | `0`, `1` | no |
| `TS_Q80_PAIR_SWAP` | The direct `cuda` backend's Q8_0 pair matvec (`CudaKernels`), sm_80+ | `0` packs nothing and the pair keeps its three kernels over the GGUF layout. On, each dense Q8_0 weight the pair takes gets a packed copy at load (its bytes again) and the tuning may pick the swapped tensor-core kernel over it, with the same bits: 1.1-2.0x the others at 8 rows on an H100 NVL. Measured on Qwen 3.8 Flash Next's removed direct-CUDA engine (2.4 GB of packed copies on the last of two H100 NVL), which called the pair. |
| `TS_CUDA_PDL` | Direct CUDA kernels (`tensorsharp_kernels`, `dsv4` modules) on sm_90+ with sm_90 code | `0` launches every kernel plainly. On, they launch with programmatic dependent launch (each waits for the grid before it at its first instruction); the outputs are the same. +21% for one Flash Next stream on two H100 NVL, measured on the removed Flash Next direct-CUDA engine (its `q4e` module is gone). |
| `TS_PROMPT_ATTENTION` | Prompt chunks on `--backend cuda` (the CUDA executor) | `int8`, `f16` or `f32acc`: the arithmetic of a prompt chunk's attention, read when the model loads; `--prompt-attention` on the CLI and the server sets it and wins. Unset, the default is `int8` where it runs (an `sm_120a` / `sm_121a` build, 256-wide heads, an F16 cache) and `f16` elsewhere, silently; an explicit `int8` that cannot run warns once and runs `f16`. `f16` restores the kernels of the earlier default bit for bit. `int8` and `f32acc` move a few long code windows of issue #376's quality gates. An unknown value is refused at startup. See `USAGE.md` (`--prompt-attention`). |
| `TS_MOE_Q80_LANES` | The direct-CUDA expert kernels' Q8_0 decode experts (`Dsv4Kernels`; written for the removed Qwen 3.8 Flash Next direct-CUDA engine, whose H100 NVL figures these are) | `0` runs a warp on every weight row at every slot count. On, a row takes eight lanes (four rows a warp) and a lane reads whole 34-byte blocks as aligned 64-bit words: the down projection at every slot count, gate/up from 40 slots (four decode rows of ten experts) with a slot's gate and up rows in the same lanes. The sums and their order are the warp-a-row kernels', so answers do not change. H100 NVL, 2560 <-> 640, us a layer for 10 / 40 / 160 slots: down 20.2 / 46.7 / 188.0 -> 13.4 / 30.4 / 111.6, gate/up 17.4 / 56.1 / 232.7 -> 17.4 / 52.0 / 186.3 | ON | not registered | no |
| `TS_MOE_GATEUP_Q80_PAIR` | The direct-CUDA expert kernels' Q8_0 decode experts (`Dsv4Kernels`; written for the removed Qwen 3.8 Flash Next direct-CUDA engine, whose H100 NVL figures these are) | `0` keeps a slot's gate and up rows in separate warps at every slot count. On, a slot's gate row and its up row are computed together, loading the activation blocks once for both: in eight lanes a row from 40 slots (`TS_MOE_Q80_LANES`), or without those in one warp from 32 slots (four decode rows of ten experts); each row sums as before, so answers do not change. H100 NVL, 2560 -> 640, one warp for the two rows: 200 against 233 us a layer for 160 slots, 51 against 56 for 40 | ON | not registered | no |
| `GGML_CUDA_ALLREDUCE` | local TP, `ggml_cuda` | `nccl` / `internal` / `none` — passed through to ggml's collective selection; setting it explicitly also skips the pre-flight probe | auto (NCCL when the build finds it and it passes the probe) | not registered | no |
| `TS_GGML_TP_CUDA_GRAPHS` | local TP, `ggml_cuda` | `0` turns CUDA graph capture off for multi-GPU runs. Capture is ON by default under TP because a tensor-parallel token is dozens of small per-rank submissions that replay far more cheaply than they re-issue (4×A40: Qwen3.5-9B tp4 88 → 128.5 tok/s, Qwen3.5-35B-A3B tp2 71.3 → 104.1). It was historically disabled over a capture-poisoning hazard that no longer applies — ggml captures with `cudaStreamCaptureModeRelaxed`. The opt-out is translated into a native `GGML_CUDA_DISABLE_GRAPHS` before the first backend call, because ggml latches that value on first use | capture enabled | not registered | no |
| `TS_GGML_TP_AR_PROBE` | local TP, `ggml_cuda` | `0` skips both pre-flight probes; `force` re-probes, ignoring the cached verdicts (`~/.cache/tensorsharp/tp-collective-probe`). Before model load the group checks that peer copies between advertised device pairs actually deliver bytes, and that one small NCCL AllReduce completes end to end — some cloud hosts advertise P2P that never arrives, and NCCL's first collective then spins every GPU forever. A failed peer check keeps NCCL but takes peer transport away from it (`NCCL_P2P_DISABLE=1`), which is what preserves a device collective past 2 GPUs | probes on, verdicts cached per driver/NCCL/GPU set | not registered | no |
| `TS_GGML_TP_AR_PROBE_MS` | local TP, `ggml_cuda` | Deadline for each probe (peer copy, then AllReduce) before that transport is declared broken; the collective then falls back to the pinned-host `internal` pipeline at 2 GPUs, or to the host reduction beyond it. `0` disables the probes | `10000` ms | not registered | no |
| `TS_GGML_TP_F32_NCCL` | Precision-sensitive local TP, `ggml_cuda` | `0` disables TensorSharp's F32 NCCL transport for diagnosis. Precision-sensitive generic plans retain F32 chunks or host reduction. The default uses uncompressed NCCL operations and honors an explicit `GGML_CUDA_ALLREDUCE=internal/none`. Ordinary TP plans are unchanged. | on when NCCL is available | not registered | no |
| `GGML_CUDA_AR_BF16_THRESHOLD` | local TP, `ggml_cuda` | Payload size above which ggml converts F32 collectives to BF16; TensorSharp raises ggml's default to 1 MB so decode-sized reductions stay exact | `1 MB` (set by `TSGgml_TensorParallelInit`) | not registered | no |

## Out-of-Matrix Redis Shared-State Knobs

This variable configures optional Redis-backed state. It is not registered in
`EnvVarMatrix.All`, and `--redis-url` sets it. Redis holds no KV state.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_RESPONSES_STORE_REDIS_URL` | `TensorSharp.Server` | Redis connection string for the OpenAI Responses API store; when set, `RedisResponsesStore` replaces the in-memory store | unset (disabled, in-memory) | not registered | no |

## Out-of-Matrix Telemetry (OpenTelemetry) Knobs

These variables configure the opt-in OpenTelemetry export of traces, metrics and logs from
`TensorSharp.Server.Host` and `TensorSharp.Cli`. They change what leaves the process, not what a
model computes. They are not registered in `EnvVarMatrix.All` and are not swept. The runner does
not scrub them either, so one set in the runner's own environment reaches every `TensorSharp.Cli`
subprocess, which then exports its own telemetry. `--otel-endpoint <url>` on either host sets
`OTEL_EXPORTER_OTLP_ENDPOINT`. Switches accept `1`, `true`, `yes` or `on`. The full reference,
including what is traced and what is redacted, is
[Telemetry (OpenTelemetry)](../USAGE.md#telemetry-opentelemetry).

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | server, CLI | Turns telemetry on and sends all three signals over OTLP to this absolute `http://` / `https://` URL; with `http/protobuf` the SDK appends `/v1/traces`, `/v1/metrics`, `/v1/logs`. Anything else is a configuration error (exit code 1) | unset (off) | not registered | no |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT` | server, CLI | OTLP for that one signal, to this URL exactly as given; turns telemetry on | unset | not registered | no |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | server, CLI | `grpc` or `http/protobuf`; when a signal exports over OTLP, any other value is a configuration error, and otherwise it is not read | `grpc` | not registered | no |
| `OTEL_EXPORTER_OTLP_HEADERS` | server, CLI | `key=value,...` headers on every OTLP export (e.g. `x-otlp-api-key=<key>` for the Aspire dashboard); never logged | none | not registered | no |
| `OTEL_EXPORTER_OTLP_TIMEOUT` | server, CLI | OTLP export timeout in milliseconds, read by the SDK | `10000` | not registered | no |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_{HEADERS,PROTOCOL,TIMEOUT}` | server, CLI | Per-signal overrides of the three settings above, read only while that signal exports over OTLP; then a bad protocol or a timeout that is not a positive number of milliseconds is a configuration error | the general setting | not registered | no |
| `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` | server, CLI | Comma-separated sinks of one signal besides Application Insights: `otlp`, `console`, `none`. `otlp` or `console` turns telemetry on; `none` turns the signal off everywhere, Application Insights included; unknown names are ignored with a warning | OTLP when an endpoint or `TENSORSHARP_OTEL` is set | not registered | no |
| `OTEL_SDK_DISABLED` | server, CLI | `true` keeps telemetry off whatever else is set | unset | not registered | no |
| `OTEL_SERVICE_NAME` | server, CLI | Service name on every signal (`cloud_RoleName` in Application Insights) | `tensorsharp-server` / `tensorsharp-cli` | not registered | no |
| `OTEL_RESOURCE_ATTRIBUTES` | server, CLI | Extra resource attributes; they win over TensorSharp's own (`service.instance.id` = `<machine>:<pid>`, `host.name`, `process.pid`, `tensorsharp.tp.*`) | none | not registered | no |
| `OTEL_TRACES_SAMPLER` / `OTEL_TRACES_SAMPLER_ARG` | server, CLI | Trace sampling. Read by the SDK for OTLP; while Application Insights receives traces, mapped onto its sampler, which then decides for every trace exporter (`traceidratio` / `microsoft.fixed_percentage` take a 0-1 fraction, `microsoft.rate_limited` traces per second) | `parentbased_always_on` (every trace) | not registered | no |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | server, CLI | Turns telemetry on and sends every enabled signal to Application Insights from inside the process; never logged | unset | not registered | no |
| `TENSORSHARP_AZURE_MONITOR_AAD` | server, CLI, with the connection string | Authenticate to Application Insights with Entra ID (`DefaultAzureCredential`) instead of the connection string's key | off | not registered | no |
| `TENSORSHARP_OTEL` | server, CLI | Turns telemetry on with OTLP to the default endpoint (`http://localhost:4317`, or `http://localhost:4318` for `http/protobuf`) | off | not registered | no |
| `TENSORSHARP_OTEL_LOG_LEVEL` | server, CLI | Lowest level of exported logs (`Trace` ... `Critical`, `None`); console and file logs keep their own level. While telemetry is on, any other value is a configuration error | the console / file level | not registered | no |
| `Logging__OpenTelemetry__LogLevel__Default` | server only | The same level through ASP.NET Core configuration (also per category); set this or `TENSORSHARP_OTEL_LOG_LEVEL`, not both | the console / file level | not registered | no |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | server, CLI | `true` exports content: unredacted logs, prompt and output messages on chat spans, video prompts, tool arguments and results, commands, upload paths | off (content redacted) | not registered | no |
| `TENSORSHARP_OTEL_TRACE_STEPS` | server, CLI | One `inference.step` span per engine step, linked to the requests it ran; for profiling a single run | off | not registered | no |

## Out-of-Matrix GGML CPU Backend Knobs

These tune `--backend ggml_cpu` (ggml-cpu under TensorSharp's graph runtime, `TensorSharp.GGML.Native/ggml_ops_cpu_graph.cpp`).
They are not registered in `EnvVarMatrix.All` and are not swept by the default TestMatrix config. Measurements were taken
on an Apple M5 Pro (6 performance + 12 efficiency cores, 48 GB) with LFM3-1.7B, every arm interleaved on a quiet machine.

Two of ggml-cpu's gaps on ARM64 are filled by TensorSharp's own products, with no knob. BF16 weights (ggml-cpu's BF16 dot
has no NEON body there and runs a scalar loop) are widened to F32 exactly and multiplied with the F32 activations as they
are (decode 54 vs 12 tok/s), and on Apple, BF16 products of prompt width (from 64 activation rows) go to one Accelerate
`sgemm` after the weight is widened, as llama.cpp's BLAS backend does; both read the activations unrounded (ggml rounds
them to BF16). NVFP4 products of 2 activation rows and more (ARM64 builds compiled for the dot-product instructions: Apple silicon
Macs, the iOS simulator and, through `GGML_CPU_ARM_ARCH`, the iOS device slice; a default ARM64 Linux or Windows build keeps
ggml's own product) run TensorSharp's GEMM with ggml's own NVFP4 arithmetic: the activations are ggml-cpu's Q8_0 rows and every output has the bits ggml's
one-row product gives it, while each weight block is decoded once for every four rows instead of once a row (LFM3-1.7B
NVFP4 on an M5 Pro: 128-token prompts 382 -> 972 tok/s, 512-token prompts 612 -> 1,038 tok/s, against Accelerate's
`sgemm` over the dequantized weight, which took prompts from 256 rows before). The per-op ggml computes outside the graph
runtime (the per-op paths' linear layers and fused quantized ops) take the same products, so a per-op path and a graph
multiply a weight the same way.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_GGML_CPU_THREADS` | `ggml_cpu` backend | Width of ggml-cpu's prompt thread pool: every step whose weight products read more than 4 activation rows (prompt chunks, verify windows, encoders). A per-op ggml compute outside the graph runtime picks its pool the same way, from the most activation rows its own products read; a graph step or a per-op compute without products runs on the pool the last step left set. Families that still decode through per-op graphs therefore decode on the decode pool (Gemma 4 E2B Q8_0 on an M5 Pro, interleaved, 3 rounds: tg64 63.3 -> 69.5 tok/s at depth 0, 60.9 -> 62.4 at depth 1,024; greedy replies part at near-ties, as any change of the pool's width can make them). Set alone, it is the decode pool's width too, as `llama-bench -t` sets both. The pool's workers wait for each other at every node, so a worker that loses its core to one of the host's own threads (the .NET runtime, the server) stalls the step; on an Apple CPU with performance and efficiency cores the default leaves one physical core to them. LFM3-1.7B Q4_K_M on an M5 Pro, 18 -> 17 threads, interleaved: a served 512-token prompt's time to first token 628 -> 568 ms (p50, 3 rounds; llama-server 612). Engine prompts move within their run-to-run spread: Q4_K_M pp128 / pp512 909 -> 923 / 933 -> 922 tok/s and Q8_0 1107 -> 1122 / 1173 -> 1128 (3-4 rounds); an earlier 4-round session measured Q4_K_M 812 -> 893 / 893 -> 899 (824 at pp128 without a round run beside Spotlight) and Q8_0 1149 -> 1170 / 1115 -> 1170. Q4_K_M pp512 ran 667 / 763 / 881 / 874 tok/s on 12 / 14 / 16 / 18 threads | on Apple platforms with performance and efficiency cores (`hw.perflevel0` / `hw.perflevel1`; measured on macOS only): every physical core but one (`hw.physicalcpu` - 1, 17 on an M5 Pro); elsewhere every physical core (`hw.physicalcpu` on Apple platforms) | not registered | no |
| `TS_GGML_CPU_DECODE_THREADS` | `ggml_cpu` backend | Width of the decode pool: steps whose weight products read at most 4 activation rows (one sequence's token, or a few sequences' in one step) run on a persistent pool of their own while the prompt pool sleeps. A decode step reads every weight once and ends a few hundred small nodes at barriers every thread must reach, so one descheduled worker stalls it: with a worker on every core the host's own threads take cores from the pool. LFM3-1.7B tg128 at depth 0 / 4096: Q4_K_M 166.6 / 139.6 tok/s on 10 threads, 157.3 / 134.4 on 12, 166.2 / 143.7 on 14, 168.6 / 147.6 on 16, 124.5 / 128.4 on 18; Q4_0 and Q8_0 within 4 % of their best at 16 | on Apple platforms with performance and efficiency cores (`hw.perflevel0` / `hw.perflevel1`; measured on macOS only): every physical core but two (16 on an M5 Pro); elsewhere the prompt pool's width; `TS_GGML_CPU_THREADS` when only that is set | not registered | no |
| `TS_GGML_CPU_REPACK` | `ggml_cpu` backend | `0` keeps quantized weights in their GGUF layout; `1` repacks where it is off by default. A weight the graph reads only as a product's weight (MUL_MAT over F32 rows, whole or in 8-row-aligned row blocks) of a type ggml-cpu repacks (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, MXFP4) is copied once into ggml-cpu's `CPU_REPACK` buffer type - its interleaved i8mm / dotprod GEMM and GEMV layouts, the ones llama.cpp loads its weights into - and every graph reading it binds that copy; a weight read any other way (a row gather, a copy) keeps its own bytes in that graph. The copies are anonymous memory the size of those weights (1.04 GB for LFM3-1.7B Q4_K_M, made in ~90 ms on 18 threads at the first step) while the file's mapped pages go cold. It roughly doubles prompt throughput (LFM3-1.7B Q4_K_M pp512 at 18 threads: 462 -> 874 tok/s; Q8_0 and Q4_0 alike) and keeps single-sequence decode where it was. A copy that cannot be allocated or bound leaves its weight in the GGUF layout, with a one-time warning naming it. On by default on ARM64, where it was measured | ON on ARM64 (Apple Silicon, ARM64 Linux and Windows), OFF elsewhere | not registered | no |

## Out-of-Matrix General Runtime Knobs

These variables are real runtime knobs, but they are not registered in
`EnvVarMatrix.All` today and are not swept by the default TestMatrix config.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TENSORSHARP_UPLOAD_DIR` | `TensorSharp.Server` | Directory for uploaded media and extracted video frames; set an absolute path outside the application directory for immutable deployments | `uploads` beside the server binary | not registered | no |
| `TS_UPLOAD_MAX_MB` / `TS_UPLOAD_QUOTA_MB` / `TS_UPLOAD_TTL_HOURS` | `TensorSharp.Server` (also `--upload-max-mb`, `--upload-quota-mb`, `--upload-ttl-hours`) | Per-file cap on client uploads (HTTP 413 above it), total budget for the upload directory (HTTP 507 when exhausted), and the age after which files there are deleted. Jev's inline images are covered by the same limits | `500` / off / off | not registered | no |
| `TS_LORAS_DIR` | `TensorSharp.Server` (also `--loras-dir`, which wins) | Directory of text-model LoRA adapters (llama.cpp `.gguf` adapters, or `.safetensors` with `<tensor>.lora_a` / `.lora_b` tensors). Every top-level adapter loads at startup, after the model; `POST /v1/loras` loads more, only from inside this directory and named relative to it; at most 32 are held. A path that is not an existing directory is a startup error. An empty value means unset; an embedding server ignores it | unset (no adapters; `POST /v1/loras` answers 403) | not registered | no |
| `TENSORSHARP_PREFIX_CACHE_DIR` | `TensorSharp.Server` | Root for the shared-prefix checkpoint files that let a restart skip the shared prompt's prefill; each model gets its own `<model-file-stem>-<hash>` subdirectory with at most two files. `--no-prefix-cache` turns persistence off. TensorAgent keeps its own under the app's cache directory; the CLI keeps checkpoints in memory only | `prefix-cache` beside the server binary | not registered | no |
| `TS_GEMMA4_AUDIO_GGML_CUDA_PEDANTIC` | Gemma 4 / EmbeddingGemma 2 audio graphs on `ggml_cuda` (read at process start) | Unset: the conformer, attention, depthwise and SSCP graphs compute their F32 matrix products on TensorSharp's pedantic cuBLAS handle. ggml-cuda's own handles use TF32 tensor-op math, which put the conformer fixture 5.8e-4 from its double reference. Q8_0 projections keep ggml's integer kernels. `1` also replaces Q8_0 projections with dense F32 ones (EmbeddingGemma 2's validated default). `0` keeps ggml's TF32 cuBLAS products and turns EmbeddingGemma 2's validated F32 policy off | pedantic F32 products | not registered | no |
| `TS_H3_CUDA_F32_PRODUCTS` | MiniMax-H3 DiT forward on `ggml_cuda` (read per graph) | `1` runs the DiT forward's weight products (F32/F16/BF16 weights and LoRA plug-in factors, including row views of them) on TensorSharp's F32 GEMM over a private pedantic cuBLAS handle instead of ggml-cuda's TF32 tensor-op cuBLAS; quantized weights keep their kernels and the attention's own products keep ggml's. On the all-F32 LoRA parity fixture it took the native step's floor against the direct CPU path from 6.08e-4 to 8.07e-6 (the LoRA products alone left it at 6.08e-4). A product without an F32 path, or a device that cannot create the handle, is named once on stderr and runs on ggml-cuda. Cost on a real checkpoint not measured | unset (ggml-cuda's TF32/BF16 products) | not registered | no |
| `TS_CONTEXT_COMPACTION` | `TensorSharp.Server` chat endpoints and the CLI's interactive chat (also `--context-compaction`, which wins) | What happens to a conversation that no longer fits the context window: `summarize` has the model write a handoff summary of the oldest part (cached per conversation, so later requests reuse it and its KV prefix); `drop` removes the oldest turns with no record. An invalid value stops the server or the CLI at startup | `summarize` | not registered | no |
| `TS_MCP` | `TensorSharp.Server`, `TensorSharp.Cli` (also `--mcp`, which wins; ignored with `--embeddings`) | Comma-separated ids from the built-in MCP catalog to start (`fetch,time`); see [mcp.md](mcp.md#the-built-in-catalog). `TensorSharp.Cli --list-mcp` prints the ids. | unset (no catalog servers) | not registered | no |
| `TS_MCP_CONFIG` | `TensorSharp.Server`, `TensorSharp.Cli` (also `--mcp-config`, which wins; ignored with `--embeddings`) | JSON file of MCP servers (`mcpServers`) whose tools are offered to the model beside the host's own, named `mcp__<server>__<tool>`; see [mcp.md](mcp.md). A malformed file stops startup | unset (no MCP servers) | not registered | no |
| `TS_NO_MULTI_AGENT` | `TensorSharp.Server` chat endpoints | Any value except `0` turns off sub-agent delegation, like `--no-multi-agent` | unset (delegation on) | not registered | no |
| `TS_THINKING_BUDGET` | chat turns with thinking on, in `TensorSharp.Server` and the interactive CLI | Tokens a reasoning block may run. Families with a trained closing token (DeepSeek V4.1, Nemotron 3.5 / Omni, Qwen 3.5-3.8, GLM 5.x) then close it and answer inside `max_tokens`; Qwen and GLM first write Qwen's hand-over sentence. Other families stop the turn with finish reason `thinking_budget`. Whatever the cap, the families with a closing token also close the reasoning, instead of ending the turn, when the model draws a stop token inside it or it repeats a templated line (`ReasoningLoopDetector`, 32 lines); a turn that still ends with reasoning and no answer reports `thinking_budget` (issue #338). `0` removes the cap only | 75% of `max_tokens` when the request (or `--max-tokens`) sets one of at least 512, else none (a request's own `thinking.budget_tokens` lowers it): the answer keeps a quarter, so a client's reasoning stops before its `max_tokens`; none for a request without an output limit (the context window bounds it) | not registered | no |
| `TS_JEV_MAX_BODY_MB` / `TS_JEV_MAX_CANVAS` / `TS_JEV_MAX_PENDING` | `POST /v1/systemone` (Jev, DiffusionGemma) | Request-body limit in MiB (1-64), answer-canvas width per question chunk in tokens (8-4096, also bounded by the checkpoint), and how many requests may be admitted at once (1-1024) before the endpoint answers HTTP 529. An out-of-range value is an error, not clamped | `8` / `64` / `32` | not registered | no |
| `TS_NEMOTRON_AUDIO_MMPROJ` | Nemotron-H with an `--mmproj` | Audio companion GGUF (NVIDIA `sound_encoder.*` / `sound_projection.*` tensors) to load the Parakeet audio tower from instead of the `--mmproj` file, so a vision mmproj and an audio companion can be used together. Audio stays refused (HTTP 400) unless the file's tensors validate; see `docs/models/nemotron.md` §4.7 | unset (audio tower read from `--mmproj` when it has the tensors) | not registered | no |
| `TS_PDF_MAX_PAGES` | PDF document input (CLI `--pdf`, server `/api/upload`) | Cap on the number of PDF pages read for text extraction and page-image rendering | `0` (all pages) | not registered | no |
| `TS_GGUF_PREFAULT` / `TS_GGUF_PREFAULT_THREADS` / `TS_GGUF_PREFAULT_RESIDENT` | Model load through `GgufReader` | `PREFAULT=0` skips parallel page-cache warming. The selected tensor ranges across all shards share one half-of-process-memory-budget limit; sparse Qwen PLE tables are excluded. When the selection is over that limit, a model may still warm a subset the load reads at once: by default every tensor except the routed experts (`*_exps*`), which a larger-than-RAM MoE reads later and only in part (Qwen3.8-Flash-Next on a geesefs mount: 3.7 GiB in 13 s instead of 137 s of serial page faults). Every read goes through a pool of 32 handles per file opened once, before any tensor data is read, and kept for the file's lifetime: a FUSE mount such as geesefs drops a file's whole page cache at each `open()`. Readers do not follow the CPU quota (they wait on storage); `THREADS` caps them at 32. Linux checks page residency without copying cached ranges; `RESIDENT=0` forces reads for A/B measurement. Other platforms read selected ranges normally; iOS/tvOS skip warming. The memory budget is not a measurement of currently free host RAM. | on, 32, residency check on | not registered | no |
| `TS_DUMP_LOGITS` | all models, all backends, CLI and server | Path the logits that choose the run's FIRST GENERATED TOKEN are written to, once per process, as raw float32 (little-endian): the last prompt row after the WHOLE prompt has been processed, whichever path ran it - one forward or several chunks (prefix-cache checkpoint or recurrent block boundaries, chunk caps), per-sequence, fused or batched prefill, `--tp` / `--layer-split`, a model's own engine (q4e, GLM, ...), or the CLI `--benchmark` (`Forward`, or `ForwardRefill` with `--bench-chunked`). It is taken where the engine samples a request's first token (and after the benchmark's / `--test`'s prompt forward), so it is never a warm-up forward, never a decode forward, and never a warm-up request: requests submitted inside a warm-up (`--warmup-runs`, the server's and TensorAgent's prefix-cache warm-up, the benchmarks' warm-up passes) are excluded for their whole life, even when a cancelled warm-up is still in the engine, while a real request submitted alongside one is not. Under concurrent requests the first request to sample is the one dumped, so compare single-request runs. A `<path>.json` sidecar records the vector's SHA-256, the prompt length and token-id fingerprint, the number of media spans and the LoRA adapter (media CONTENT is not fingerprinted), prefix-cache reuse, the scheduler plan path each prefill forward ran under (a label, not the kernel; the CLI's direct loops record one step for the whole prompt, so do not assert forward counts from it), and the first token. Both files are removed when a process starts (CLI start-up, each inference engine) so a run that never reaches its first token leaves none. `eng/validation/compare-parallel-logits.py` refuses to compare two vectors whose sidecars name different prompts, media counts or adapters, a sidecar that does not describe the vector beside it (a stale sidecar: hash, count or argmax mismatch) and an unreadable sidecar; `--require-sidecar` also refuses a vector with none. (Before this, the dump held the first non-warm-up `ModelBase.Forward`, which is a prompt CHUNK - or the first decode step when the prompt never ran through `Forward` - whenever the prompt took more than one forward, so two configurations could compare different computations.) Lets two backends be compared by logit vector instead of by generated text, where greedy decoding turns a near-tie into a visibly different sentence. Not written by DiffusionGemma (no autoregressive first token) | unset (no dump) | not registered | no |
| `TS_CUDA_QMM_F16GEMM_MIN_ROWS` | direct `cuda` backend | Activation-row threshold above which quantized matmuls dequantize the weight once to F16 and run a tensor-core cuBLAS GEMM (the ggml-style prefill route) instead of the block-tile quant kernels | `32` | not registered | no |
| `TS_CUDA_QMM_F16GEMM_MAX_MB` | direct `cuda` backend | F16 weight-scratch cap in MB; weights above it (e.g. the LM head) keep the quant kernels | `768` | not registered | no |
| `TS_CUDA_Q80_VEC_MIN_OUT` | direct `cuda` backend | Minimum output width for the Q8_0 dp4a matvec (diagnostic gate) | `0` | not registered | no |
| `TS_CUDA_Q80_MMQ_MAX_ROWS` | direct `cuda` backend | Q8_0 matmuls with 32 to this many activation rows run the direct int8 tensor-core GEMM over raw Q8_0 blocks (mma.m16n8k32, ggml MMQ-style); above it the F16 GEMM route wins (MMQ weight sweeps grow as ceil(rows/128)) | `512` | not registered | no |
| `TS_CUDA_PREFILL_GRAPH_MAX` | direct `cuda` backend | Cached prefill + decode CUDA graphs kept (LRU-evicted; each pins its captured working-set pool blocks). Qwen 3.5 / 3.6 text-only prefill and decode capture their per-op layer loop as a graph and replay it (bit-identical results; any capture failure falls back to the plain run) | `4` | not registered | no |
| `TS_CUDA_PREFILL_GRAPH_LOG` | direct `cuda` backend | Log graph capture/replay/abort events (`1`) | OFF | not registered | no |
| `TENSORSHARP_CUDA_POOL_LARGE_MB` | direct `cuda` backend | Budget for the global large-block (≥ 2 MB) device-memory cache; keeps prefill-sized activations pooled instead of re-issuing cuMemAlloc/cuMemFree per layer (each free synchronizes the device). A returned block that would pass the budget first gives back cached large blocks the work stopped using (the least recently used sizes among those not used since its own size was last used, never its own size; not while a CUDA graph is recorded on the device or is taking its blocks) and is then cached; otherwise, and for a block larger than the budget, it goes back to the driver | a quarter of the device memory, at least `1024` | not registered | no |
| `TENSORSHARP_CUDA_POOL_MIN_FREE_MB` | direct `cuda` backend | Free device memory (MB) the allocator's block cache leaves. Below it, a returned block first gives back cached large blocks the work stopped using (the least recently used sizes, never its own size) and is cached when they restored this much free memory; otherwise it goes back to the driver. No cached block is given back that way while a CUDA graph is recorded on the device or is taking its blocks. An allocation that finds the device full gives back cached large blocks, least recently used first, until the allocation, 64 MB and this reserve are free, then the cached small blocks. Short of that, it asks the model on that device for memory (the shared decoder runtime on one GPU with the prefix cache attached, on the thread that runs its steps, never while a CUDA graph is captured): finished requests' pooled slots, the verify-window buffers retained slots keep, then the finished conversations the prefix cache keeps, the oldest first, whose next turns prefill again (one stderr line says how many went). Only when all that is not enough does it run a full GC and drain the whole cache (a warning, once per process). `0` turns the reserve off: returned blocks are cached up to the pool's budgets, and a full device frees the allocation plus 64 MB | `256` | not registered | no |
| `TENSORSHARP_CUDA_DEVICE_BUDGET_MB` | direct `cuda` backend | The device memory (MB) the allocator and the models' room checks count on: their total is at most this, their free memory at most this less the device-wide use (NVML's where it knows the device, else cuMemGetInfo's). The pool's large-block budget, the models' headroom (1/32, at least 1 GB) and every slot, checkpoint and copy room check derive from it. An allocation that would pass it first gives back cached large blocks, the cached small blocks, then what the model on that device can release (as on an out-of-memory error); short of that it goes ahead. Without it the dedicated memory is read automatically: NVML (nvml.dll / libnvidia-ml.so.1, loaded where present) bounds cuMemGetInfo, whose total on Windows (WDDM) counts shared system memory and whose free there counts only the calling process, and on Windows an allocation that would pass dedicated memory gives memory back the same way instead of spilling into shared memory (warned once when nothing is left to give back). On Linux the guard is off unless this is set: a full device fails the allocation there, and the out-of-memory ladder runs as before. Set it a little under the dedicated memory where NVML is missing (on Windows a warning says so) or the device is shared; it is the only spelling (no CLI or server flag) | unset (the device's dedicated memory) | not registered | no |
| `TENSORSHARP_CUDA_NVML` | direct `cuda` backend | `0` does not load NVML: room checks read cuMemGetInfo alone (bounded by `TENSORSHARP_CUDA_DEVICE_BUDGET_MB` where set) | unset (NVML used where present) | not registered | no |
| `TS_CUDA_PROFILE` | direct `cuda` backend | Print CPU-fallback op and host↔device sync counters at exit (`1`), with call-site attribution (`2`) | OFF | not registered | no |
| none: `--nvfp4-prompt-activations fp4\|q8` only | NVFP4 models on CC 12.x GPUs: `--backend cuda` (every family) and `ggml_cuda` (families on the shared decoder runtime, their MXFP4 products too), CLI and server | Activations of the prompt rows' NVFP4 products (and MXFP4 ones on `ggml_cuda`): `fp4` runs them W4A4 on the FP4 tensor cores, `q8` runs them W4A8 with 8-bit activations as decode rows do. Read by each model when it is loaded; elsewhere `q8` logs that it has no effect. ggml's own `GGML_CUDA_MMQ_PREC` (`q4` / `q8`), when set, overrides it on `ggml_cuda` for the whole process | `fp4` | not registered | no |

## Out-of-Matrix Knowledge Configuration

These host settings are not registered or swept by TestMatrix. They configure
the [personal knowledge library](knowledge-system.md), rather than changing the
chat model's numerical backend. Set them before starting the host; reindex when
the extractor or embedding identity changes. The standalone server opts in with
`TS_KNOWLEDGE_DIRECTORY`; TensorAgent has its own persistent library directory.

| Env var | Applies to | Feature impact | Runtime baseline | Sweep values | Swept by default |
|---|---|---|---|---|---|
| `TS_KNOWLEDGE_DIRECTORY` | standalone server | Enables the local library and `/api/knowledge`; chat requests still select `knowledgeCollections` explicitly | unset (disabled) | not registered | no |
| `TS_KNOWLEDGE_EMBEDDING_MODEL` | knowledge runtime | Local sentence-embedding GGUF, owned separately from the chat model | unset (BM25 only) | not registered | no |
| `TS_KNOWLEDGE_EMBEDDING_BACKEND` | knowledge encoder | Encoder backend | `CPU` | not registered | no |
| `TS_KNOWLEDGE_QUERY_PREFIX` / `TS_KNOWLEDGE_DOCUMENT_PREFIX` | knowledge encoder | Model-required prefixes; changing them changes vector-space identity | empty / empty | not registered | no |
| `TS_KNOWLEDGE_RERANK` | knowledge-enabled chat | `0` disables the one bounded model relevance pass; invalid output or timeout retains retrieval order | enabled when a chat model is available and there are at least three candidates | not registered | no |
| `TS_KNOWLEDGE_PDF_OCR` | PDF knowledge extraction | `auto`, `apple`, `tesseract`, or `none`; `none` preserves selectable text | `auto` | not registered | no |
| `TS_KNOWLEDGE_PDFTOPPM_PATH` / `TS_KNOWLEDGE_TESSERACT_PATH` | portable PDF OCR | Explicit absolute tool paths; opts out of TensorAgent's managed installation | resolve installed tools or use the supplied managed provisioner | not registered | no |
| `TS_KNOWLEDGE_TESSDATA_DIRECTORY` | portable PDF OCR | Explicit language-data directory; opts out of managed installation | provider configuration | not registered | no |
| `TS_KNOWLEDGE_OCR_LANGUAGES` | portable PDF OCR | Installed Tesseract language names | managed `eng+chi_sim`; `eng+chi_tra` available | not registered | no |

Standalone Windows/Linux hosts need installed tools or an explicitly supplied
`PdfOcrProvisioner`; configuring `auto` alone does not provision TensorAgent's
private OCR runtime. Platform, media-model and validation limits are in the
[knowledge guide](knowledge-system.md#validation-and-current-boundaries).

## Feature Coverage

The matrix feature catalog lives in
[`TensorSharp.TestMatrix/Matrix/FeatureCatalog.cs`](../TensorSharp.TestMatrix/Matrix/FeatureCatalog.cs).
The current feature set is:

| Feature | Driver | Capability gate |
|---|---|---|
| `pp512` | `--benchmark --bench-prefill 512 --bench-decode 0` | all models |
| `pp2048` | `--benchmark --bench-prefill 2048 --bench-decode 0` | all models |
| `tg128` | `--benchmark --bench-prefill 32 --bench-decode 128` | all models |
| `short_text` | `--input prompts/short_text.txt --max-tokens 64` | all models |
| `long_text` | `--input prompts/long_text.txt --max-tokens 64` | all models |
| `uploaded_text` | `--input prompts/upload_text.txt --max-tokens 64` | all models |
| `multi_turn` | `--multi-turn-jsonl multi_turn/three_turn.jsonl` | all models |
| `tools` | `--tools tools/weather_tools.json` | models whose matrix capability says tool calling is supported |
| `thinking` | `--think` | models whose matrix capability says thinking is supported |
| `image` | `--image media/apple.png --mmproj ...` | image-capable models with an mmproj |
| `audio` | `--audio media/sample.mp3 --mmproj ...` | audio-capable models with an mmproj |
| `video` | `--video media/sample.mp4 --mmproj ...` | video-capable models with an mmproj |

Default semantic checks are intentionally weak and catch catastrophic failures:
`blue`, `paged`, `08:01:12`, `alex` + `teal`,
`get_current_weather` + `tokyo`, `10:38`, and `apple` for the relevant text,
multi-turn, tools, thinking, and image features. Audio and video have no default
expected substring because the sample media is runner-provided.

## Filters

The runner filters the combinatorial product before execution:

1. Backend availability: CUDA and Vulkan backends are skipped on macOS (Metal
   is the GPU backend there); MLX requires Apple Silicon; GGML Metal requires
   macOS.
2. Model capability: image/audio/video/tool/thinking features are skipped when
   the discovered or configured model does not advertise that capability.
3. Projector availability: multimodal features require an mmproj path.
4. Env-var applicability: each `EnvVarSpec.AppliesTo` predicate decides whether
   a variable is meaningful for the `(model, backend, feature)` cell.

## Updating The Matrix

To add a new high-impact env var:

1. Register an `EnvVarSpec` in
   [`TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs`](../TensorSharp.TestMatrix/Matrix/EnvVarMatrix.cs).
2. Add it to `default_env_vars` in
   [`Defaults/matrix-config.json`](../TensorSharp.TestMatrix/Defaults/matrix-config.json)
   if it should run in the default sweep.
3. Add or update the row in this document and its Chinese counterpart.
4. If the variable changes feature applicability, update
   [`FeatureCatalog.cs`](../TensorSharp.TestMatrix/Matrix/FeatureCatalog.cs)
   or model discovery capability heuristics as needed.
