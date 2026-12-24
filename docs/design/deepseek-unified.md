# DeepSeek V4 / V4.1 on the unified runtime and tensor executors

> **DeepSeek V4 was removed; this work now covers DeepSeek V4.1 only ([D16](#8-decisions), 2026-12-04).** The user ruled V4
> (`deepseek4`, the V4-Flash-0731 checkpoints) a legacy model and asked for all of its code, options, configs and switches to
> be deleted. Stage RV4 (`wip/dsv4-rm-v4`) removed its descriptor (a `deepseek4` GGUF is now refused at load, exit 2, naming
> the removal and that V4.1 is supported), its chat protocol, its non-DSpark test cases, its preset, catalog entries and model
> cards; stage S6 removes V4 DSpark (the `mtp.*` drafter, its fixture, goldens, tests and conversion), after which V4's
> remaining synthetic fixture and frozen cases go. Only V4.1 (`deepseek41`, the 1017 included) moves onto the runtime. The
> sections below keep the V4 design, measurements and stage history as the record; rows and gates that served V4 only are
> marked "removed (D16)". V4 branches inside the legacy files V4.1 still runs on, inside the runtime base class
> `DeepSeek4RuntimeModel` and in native code go with the legacy in S11 (done).

Status: **stages S10 (switch) and S11 (deletion) are done on `wip/dsv4-s10`** ([§7.11](#711-s10-and-s11-status-the-switch-and-the-deletion)):
V4.1 runs only on `DeepSeek41RuntimeModel`, on every backend, and the legacy engines, their exports, eng tools and
variables are deleted ([§9](#9-options-and-settings)). The sections below are the design and the stage record. Written 2026-12-02 on `feature/deepseek-unified`, cut from `origin/main` b3eff80e.
ggml is upstream bb877c0c (v1.1.1), unchanged (AGENTS.md), built with `TENSORSHARP_GGML_NO_UPDATE=1`. Every statement about
TensorSharp comes from the code at b3eff80e; statements about the CUDA lanes come from earlier campaigns' records
(`docs/models/deepseek41.md`, `docs/deepseek41_validation.md`) until stage S0's VM part re-measures them on 2x (4x A40).

This document covers one piece of work, in stages:

1. Move DeepSeek V4 (GGUF `deepseek4`) and V4.1 (`deepseek41`, the 1017 checkpoints included) onto the shared decoder
   runtime ([unified-execution.md](unified-execution.md): `StandardDecoderModel`, the graph IR in `TensorSharp.Core/Graph`,
   the executor plugins): text, vision, DSpark speculation, layer split, tensor parallelism, host experts, multi-node,
   KV reuse, concurrent requests, every serving surface.
2. Show that it has no quality or performance regression against today's engines on every backend they serve.
3. Delete the legacy engines (managed, native ggml, direct CUDA), their exports, switches and settings; retired names go
   through the removed-names registry as hard errors naming the replacement.

[§1](#1-todays-deepseek-path) is today's path, [§2](#2-inventory-and-gaps) the inventory and gaps,
[§3](#3-design) the design per gap, [§4](#4-per-executor-lowering) the lowering per executor,
[§5](#5-the-legacy-baseline-stage-s0) the baseline, [§6](#6-gates) the gates, [§7](#7-stages) the stages,
[§8](#8-decisions) the decisions, [§9](#9-options-and-settings) the option clean-up, [§10](#10-tests) the test plan and
[§11](#11-hardware-risks-and-open-questions) hardware, risks and open questions.

---

## 1. Today's DeepSeek path

Both architectures are served by one bespoke family, `DeepSeek4Model` (`DeepSeek41Model` adds vision), which hands the
whole forward to one of three engines picked by `--backend` alone (`DeepSeek4Model.cs:148-295`; there is no switch):

| `--backend` | Engine | V4 | V4.1 |
|---|---|---|---|
| `cpu` | `DeepSeek4CpuExecutor` (pure C#, one sequence, no slots) | yes | yes; no truncation, retention, DSpark, YOCO, vision |
| `ggml_cpu` | native `ggml_ops_deepseek4.cpp` (`TSGgml_Dsv4*`) on one CPU device | yes (DSpark ignored) | yes, DSpark and vision included |
| `ggml_cuda` | native, layer split up to 8 GPUs, fused custom ops, owned F32 attention | layer split, DSpark, `--n-cpu-moe`, slots | the serving path: layer split, routed-MoE `--tp 2..8`, multi-node, DSpark, vision, YOCO |
| `ggml_vulkan` | native, arch ops on the CPU backend | layer split | refused unless `TS_DSV41_ALLOW_NON_CUDA_GPU=1` |
| `ggml_metal` | native, arch ops on the CPU backend; the managed side opens a ggml_cpu context | not refused (contract omits it) | refused unless `TS_DSV41_ALLOW_NON_CUDA_GPU=1` |
| `cuda` | `DeepSeek4CudaExecutor` -> `Dsv4CudaEngine` (direct CUDA) | layer split, slots, V4 DSpark | layer split, multi-node layer split, slots, truncation, retention; V4.1 DSpark and YOCO refused |
| `mlx` | none (V4 falls through to the native loader, unrefused; V4.1 refused) | - | - |

Sizes: managed family 7,834 lines (`TensorSharp.Models/Models/DeepSeek4/`, 17 files), GGML bindings 427, DeepSeek-only
native code 16,478 lines (+ 10,936 in 22 native test files), the direct-CUDA engine 7,579 (`Dsv4Kernels.cs` 1,557 of
them is shared), the `tensorsharp_dsv4_kernels.cu` module 7,297 (mostly shared, [§3.15](#315-the-direct-cuda-engine-and-the-shared-kernels)),
about 45 DeepSeek test classes, 30 `eng/` tools. The chat surface (`ChatTemplate.DeepSeek41.cs`, the V4 renderer in
`ChatTemplate.cs`, `DeepSeek41OutputParser.cs`, `DeepSeek4OutputParser`, `DeepSeek41ToolGrammar.cs`, the protocols in
`ChatProtocolRegistry.cs`, `OpenAIChatAdapter.DeepSeek41Tools.cs`, image/video/audio request plumbing) is host-side and
stays unchanged.

Real checkpoints: V4 Flash (284B parameters, 256 routed experts top 6 + 1 shared, compress ratios 0/4/128, hash-routed
first layers, the HC head mixer); V4.1 Flash and Flash-1017 (40 layers, 384 experts top 6 + shared, 2 raw + 18 ratio-2 + 20 ratio-1
layers, Engram on layers 1 and 14, delayed HC gates, cache quantization, candidate filtering). Both use one 512-wide shared
K=V head with sinks, a 128-token raw window, a lightning indexer (64 heads of 128) and 4 hyper-connection streams.

## 2. Inventory and gaps

"Runtime today" is `StandardDecoderModel` + the IR at b3eff80e. Gap ids point at [§3](#3-design).

| Mechanism | Legacy (where) | Runtime today | Gap |
|---|---|---|---|
| **mHC**: 4 streams; per block `mixes = fn · rms(flat)`, pre = σ(·)+ε, post = 2σ(·), comb = softmax + ε then Sinkhorn (20 iterations); collapse; post = x·post + comb·residual | native `build_hc_pre` (ggml `dsv4_hc_comb` always; `dsv4_hc_pre/post` after a load probe) + fused `HC_GATES`; managed `HcPre/HcPost`; CUDA `HcMixPartials`/`HcPreFinish` | HC hooks (`EmitStreamInput`, `EmitBlockInput/Output`, `EmitStreamOutput`, `StreamWidth`), Qwen4Exp's low-rank sigmoid HC as ops + `HcRead/HcScatter/HcMix` fusions; no Sinkhorn | G1 |
| V4 HC head mixer (`output_hc_fn/base/scale`); V4.1 delayed gates (a block collapses with the previous block's pre gate; layer 0 the stream mean; the head with the last FFN gate) | native `build_hc_head`, `delayed_pre`; crosses pipeline boundaries as "gates" | stage carry hooks (`EmitStageCarry`/`TakeStageCarry`) | G1 |
| **Attention**: q low-rank (`wq_a`, norm, `wq_b`), V4 per-head weightless q RMS, one 512-wide K=V head (`wkv`, `kv_a_norm`), RoPE on the last 64 dims (raw: base, no YaRN; compressed: `compress_rope_freq_base` + YaRN), sinks, inverse RoPE on the output, grouped output LoRA (`wo_a` by group, `wo_b`) | native `build_attention(_v41)` + fused `ATTN_PREP/FINISH`; owned F32 attention (`TSG_ATTN_F32_*`, `mqa_partial_kernel`) on CUDA | `EmitQueryKey`, `AttentionSinksWeight`, `EmitAttentionProjections/Core/Output` seams, `FlashAttnExt` (sinks), `RopeExt`; K and V are separate caches | G2 |
| **Raw SWA ring** (`pad256(window + ubatch)` rows, F16; V4.1 FP8-rounded) | native `raw_k` per layer | sliding rings (`SlidingRings.cs`, R = W + 512) | G3 (K=V: one tensor) |
| **Compressed caches**: V4 CSA (ratio 4, overlapping coff 2, APE, `n_ctx/4` rows) and HCA (ratio 128); V4.1 ratio 1/2 shared by KV-source layers; indexer key caches (`lid_k`) | native `run_compressor`, fused `COMPRESS`; `csa_k`, `hca_k`, `lid_k` | `KvSourceLayer` (KV sharing), `ExtraKeyCacheWidth` (QSA's extra key cache) | G3, G4 |
| **Compressor state rings** (`[2·head, 9+extra]` kv/score F32 per CSA layer; `[head, 129+extra]` HCA; V4.1 `[head, 3+extra]`) with a -inf score row | native `comp_state_*`, persisted per ubatch | recurrent state beside the KV cache (`CreateRecurrentState`, `DeviceGdnState`) | G3, G4 |
| **Lightning indexer + top-k**; V4.1 MXFP4 indexer queries; skipped below the budget | ggml `lightning_indexer`, `argsort_top_k`; `TOPK_MASK` fused or decomposed | `GraphOp.LightningIndexer`, `TopK`, `TopKMask` (Qwen4Exp QSA), `AttentionKvMax` | G5 |
| **V4.1 candidate block filtering** (block max-pool, newest block +inf, top 2048 blocks of 8, mask for later index layers) | fused `CANDIDATE_SCORES/MASK` | none | G5 |
| Sparse decode gather (`KGATHER`, raw compaction), owned sparse prefill | fused, CUDA only | none (masked dense attention; Metal's `tsm_qsa_attn` compact attention for QSA) | G5 (perf) |
| **V4.1 cache/activation quantization**: mode 0 FP8 E4M3/E8M0 block 32 (raw K, DSpark rings), 1 MXFP4 (indexer q/k), 2 NVFP4 E4M3-scaled block 16 (compressed K); BF16 rounding around; stored F16 | `dsv41_quant.h`, fused `DSV41_FUSED_QUANT` (CPU, CUDA) | `Cast` F16/F32 only | G6 |
| **MoE**: sqrt(softplus) routing in F32, bias for selection only, weights from the unbiased scores, normalized (floor 6.1e-5), x`expert_weights_scale`; hash layers route by `ffn_gate_tid2eid[token]`; clamped SwiGLU (`swiglu_clamp_exp/shexp`); ungated shared expert | native `build_moe` + fused `MOE_TOPK/WEIGHTS/EXPERT_REDUCE/SWIGLU_CLAMP`; CUDA `MoeSelect(RouterSqrtSoftplus)` | `EmitMoe`: softmax, `TopK`, renormalize; `RoutedExperts`/`MoeSelect` fusions softmax-only; host experts kinds SwiGLU/OAI/GeGLU/relu² | G7 |
| V4.1 visual router bias (`exp_probs_b_vl`: image rows select with another bias) | native, image ubatches unfused | none | G7, G11 |
| **Engram** (V4.1 layers 1/14): n-gram hashes of compressed token ids (per-slot history, -1 for image rows), table rows (host mmap or device `get_rows` on Q2_K..Q5_K rows), q/k gate, `x + value·gate`; combined llama.cpp layout sliced per layer; background warming | native `build_engram`, `dsv41_engram*.h`; managed `Dsv41EngramData` | Qwen4Exp PLE: host rows as a step input, n-gram history as slot state (`EmitLayerPrologue`, `StepTokens`) | G8 |
| **YOCO** bounded replay (V4.1 default, keep 140: replay layers prefill only a call's last 140 rows; approximate, +0.6% ppl) | native `dsv41_yoco.h` | `PruneStepRows` (last-layer pruning) | G9 |
| **DSpark**: V4 `mtp.*` drafter (HC stages, `main_proj` over target features, Markov + confidence heads, V4 `hc_head`); V4.1 `deepseek41-dspark` and the 1017's `dflash`-arch MoE drafter | native `build_dspark_*` (ring update in the trunk graph); CUDA `Dsv4CudaEngine.Dspark` (V4) | shared DFlash/DSpark block drafter (dense backbone, Markov head, sinks), `FamilyBlockDrafter` (Inkling 2), batched verify | G10 |
| **Vision** (V4.1): ViT (2D RoPE, BF16 rounding), aligner, span = START + rows·(cols+NEWLINE) + END; image token 129264; companion or llama.cpp mmproj | native `ggml_ops_deepseek41_vision.cpp`, `DeepSeek41ImageProcessor` (managed, stays) | media queue (`StandardDecoderModel.Media.cs`), graph towers (Glimmer/Muse Spark `NetworkGraph`) | G11 |
| Video (frames as timestamped images), audio (refused) | chat level | chat level | none |
| **Tensor parallelism**: V4.1 routed-MoE TP (experts' width sharded, attention/shared expert on the layer device, host-staged exchange, `TSG_DSV41_TP_MOE`); V4 refuses `--tp` | `ggml_ops_deepseek41_tp*.{cpp,cu}` | per-rank graphs (`EmitRankedStep`, `AllReduce`), heads + experts sharded, replicated HC/indexer (Flash Next) | G12 |
| **Layer split** (up to 8 GPUs) with V4.1 cross-stage state (delayed gates, KV mirrors of shared caches, top-k, candidate mask); multi-node layer split (`TSLAYER1` wire) and V4.1 multi-node TP | native `pack`, `layer_pipeline/transfer.inc`, mirrors; CUDA `LayerSplit.cs`, `Distributed.cs` | whole-layer stages (`DeviceMesh`, `PlanCudaStages`), stage carry, distributed layer split (`ForwardLayerPipeline`, mixed node shapes) | G12 |
| **Host experts** `--n-cpu-moe` / auto; V4.1 CPU lane with lookahead; Engram and experts priced into the split | native `build_moe_host`, `dsv41_host_lane_cpu`, `dsv4_ubatch_plan.h` | `GraphOp.MoeHostExperts` (GGML `HostMoeSegment`, tiers, read-ahead), `ExpertPlacement` planner | G12 |
| **Slots** + token-batched decode (2..16 rows), rewind checkpoints, truncation alignment (lcm of ratios), retention (`TS_DSV41_RETAINED_CACHE_MB`), radix prefix cache (`CanRewindPrimary`, `MinTailPrefillTokens` 2) | native slots; `PerSeqCache/RetainedCache/PrefixCache` partials | the unified step (slots, batching, checkpoints, prefix cache, retention, checkpoint files) | G13 |
| KV dtype: F16 forced, q8_0/q4_0 refused | `DeepSeek4Architecture` | runtime KV dtypes (F16, F32, q8_0, q4_0 with executor support) | G13 |
| Thinking budget, tool calling, JSON grammar | chat level | chat level | none |
| Graph cache (LRU by bytes), device-OOM avoidance (a ggml OOM is a segfault) | native `dsv4_trim_graph_cache` | runtime graph caches, `GpuMemoryBudget`, device room checks | G14 |
| Load: contiguous per-thread reads, page-cache drop, pread warming of host experts and Engram, `MADV_RANDOM` after warming | native loader, `dsv4_file_warm.h` (shared with GLM/MiniMax/Muse Spark) | shared GGUF loading, `MappedTableWarm`, weight preload | G14 |
| Direct CUDA engine | `Dsv4CudaEngine` + `Dsv4Kernels` | `CudaGraphExecutor` (uses `Dsv4Kernels` for MoE, dense rows, GEMV already) | G15 |

## 3. Design

Two runtime families replace `DeepSeek4Model`: `DeepSeek4RuntimeModel` (V4) and `DeepSeek41RuntimeModel : DeepSeek4RuntimeModel`
(V4.1, vision through `IVisionCapableModel`), under `TensorSharp.Models/Models/DeepSeek4/Runtime/`. They declare
`RequiresGraphs` (as Flash Next and Inkling 2 do: no per-op layers for a family the per-op path does not implement; every
executor plugin runs graphs) and `ServingContract.SharedRuntime(hasRoutedExperts: true)`. Everything below is either a
family hook, a new IR op that every executor lowers, or a fused region whose ops stay the reference.

### 3.1 G1: hyper-connections with Sinkhorn mixing

New IR ops with ggml's semantics (upstream bb877c0c has them on CPU, CUDA, Metal, Vulkan and SYCL; OpenCL lacks
`DSV4_HC_COMB`):

| Op | Semantics (ggml.h) | GGML | managed / MLX | CUDA executor |
|---|---|---|---|---|
| `HcComb(mixes, scale, base, eps, iters)` | `[(2+hc)·hc, n]` -> `[hc, hc, n]`: softmax over dst + ε, then column/row normalization `iters - 1` times | `ggml_dsv4_hc_comb` | host loop (Core reference; MLX: a small Metal kernel or the host loop, measured) | `ts_dsv4_hc_gates_comb` (shared with GLM) |
| `HcPre(x, weights)` | `[n_embd, hc, n] x [hc, n] -> [n_embd, n]` | `ggml_dsv4_hc_pre` | `Mul` + `SumRows` view composite | `ts_dsv4_hc_collapse` |
| `HcPost(x, residual, post, comb)` | `x·post[dst] + Σ_src residual·comb[dst,src]` | `ggml_dsv4_hc_post` | composite (`Mul`, `MulMat` over the stream axis, `Add`) | `ts_dsv4_hc_post` |

The family writes, on the existing HC hooks: `EmitStreamInput` = hc copies of the embedding; `EmitBlockInput` = flat RMS
norm, `fn` product (F32 accumulation), the gate affine (`hc_*_scale` [3], `hc_*_base`), `Sigmoid`/`ScaleBias`, `HcComb`,
`HcPre` (V4: this block's pre gate; V4.1: the previous block's, the stream mean for layer 0), then the block's norm;
`EmitBlockOutput` = `HcPost`; `EmitStreamOutput` = V4's head mixer (`output_hc_*`) or V4.1's collapse with the last FFN
gate. A decode/prefill fused region `GraphFusion.DsvHcPre` (rms + fn + gates + comb + collapse, the two-kernel
`HcMixPartials`/`HcPreFinish` form that was 19% of direct-CUDA decode) is added only where S5 measures a win; the ops are
the reference. V4.1's delayed gate crosses a stage boundary through `EmitStageCarry`/`TakeStageCarry` (`[hc, rows]`), and
the multi-node pipeline's payload carries it (G12). Prerequisite check in S1: ggml's `supports_op` for `DSV4_HC_*` per
shape on Metal and Vulkan (the legacy's comments say CPU/CUDA only; they predate bb877c0c). The legacy uses upstream
`dsv4_hc_comb` always and `dsv4_hc_pre/post` after a load-time probe, so the GGML lowering is the legacy's own arithmetic.

### 3.2 G2: attention

Family hooks over the existing seams, no new op:

* **Query:** `wq_a` -> `RmsNorm(attn_q_a_norm)` -> `wq_b`; V4 adds a weightless per-head RMS. RoPE (`RopeExt`, NeoX on the
  last 64 dims through a view) with the layer's parameter set: raw layers `rope.freq_base` without YaRN, compressed
  layers `compress_rope_freq_base` + YaRN. The family keeps `q_a` (the low-rank row) as a named value: the indexer reads it.
* **Key = value:** one 512-wide head (`wkv`, `kv_a_norm`, RoPE on the tail; V4.1 `QuantRound` mode 0, G6). A new runtime
  flag `ValueIsKey` makes a layer's V cache a view of its K cache (no second tensor; slot sizing, copies, checkpoints and
  `KvBlockTransfer` count one), and `FlashAttnExt` reads K for V (ggml accepts the same tensor; the tensor executors get
  the same view). This halves the cache against a naive port and matches the legacy's bytes.
* **Sinks:** `AttentionSinksWeight` (`attn_sinks`), already lowered (`flash_attn_ext_add_sinks`, the managed/MLX
  `FlashAttentionWithSinks`).
* **Inverse RoPE on the output:** `RopeExt` at negated positions. ggml's `rope_ext_back` (what the legacy calls) is
  `mscale·R(-θ)`, and `rope(-p)` is the same rotation with the same YaRN mscale; S1 proves them equal per executor
  (positions are I32, negative values are accepted by every lowering - checked in S1, else a `Inverse` flag on `RopeExt`
  lowered to `ggml_rope_ext_back` on GGML).
* **Grouped output LoRA:** `wo_a` viewed `[group_dim, o_lora, groups]`, a batched `MulMat` per group (`Permute`/`Cont`),
  then `wo_b`. Under TP a rank owns whole groups (G12).

### 3.3 G3: the caches as slot state

Per layer the slot holds (shapes as the legacy, sizes from §1's geometry):

| State | Layers | Runtime home | Notes |
|---|---|---|---|
| raw ring K (=V) | all | sliding ring (`SlidingRings.cs`), K only (`ValueIsKey`) | legacy `pad256(128 + ubatch)` = 512 rows at ubatch 256; the runtime's ring is W + `RingStepRows` (512) cells, aligned; D1 |
| compressed K (`csa_k`/`hca_k`; V4.1 shared by `KvSourceLayer`) | V4 ratio 4/128; V4.1 KV sources | a **second cache of the layer with its own row geometry**: new `CompressedCacheRows(layer)` (rows = ctx / ratio, padded) beside the ring; slot growth, copies, checkpoints, files, `KvBlockTransfer` move it | consumers read the source's tensor (`KvSourceLayer`), as Gemma 4's KV sharing |
| indexer keys (`lid_k`) | V4 CSA; V4.1 KV sources | the same mechanism, `ExtraKeyCacheWidth`-style second extra cache | V4: 128 wide; V4.1 MXFP4-rounded |
| compressor state rings (kv + score, F32, `ratio·coff` rows + a -inf row) | compressed layers (V4.1: sources) | recurrent state (`CreateRecurrentState`): a small per-(slot, layer) tensor, snapshot/commit like a conv window | V4.1 rewinds restore it (checkpoint) |
| Engram n-gram history (last `max_ngram - 1` compressed ids; -1 image rows) | Engram layers | slot state as floats in a tensor (Qwen4Exp PLE's form), one level of undo for twice-emitted steps | G8 |
| DSpark ring K (FP8) | drafter stages | the shared drafter's ring slot (G10) | |

Truncation: a V4.1 slot rewinds to a multiple of the lcm of its ratios (2 on the released checkpoints) within the raw
ring's reach, else to its last checkpoint; the runtime's `RingsKeepTruncation` decides, extended by the compressed caches'
granularity (`TruncationGranularity = lcm(ratios)`) and the state rings (restored from the checkpoint, as the legacy's
shadow rings). V4 gains truncation it never had (legacy align 0): the compressors' state ring is restorable the same way.
The radix prefix cache keeps `ModelDecides` truncation with the runtime's `CanRewindPrimary` (the 2026-09-29 lesson:
thinking turns re-render the answer without its reasoning, so reuse means rewinding the primary past the slack).

### 3.4 G4: compressors

Emitted from IR ops (the legacy's unfused form, already ggml ops): per committed block, `Concat(state rows, this step's
rows)` -> `GetRows` (the window: `coff·ratio` rows, half 0 for the previous-block role and half 1 for the current one in
V4's overlap) -> `SoftMaxExt` over the window per dimension (+APE on V4: `GetRows(ape, pos mod ratio)`) -> `Mul` ->
`SumRows` -> `RmsNorm(norm)` -> `RopeExt` at the block start (compress parameters) -> V4.1 `QuantRound` -> `SetRows` into
the compressed cache; then `SetRows` of the step's tail into the state ring. The block rows of a step are a per-run input
(which positions close a block, padded so decode replays: a non-boundary step writes a masked scratch row, as the
legacy's), so decode steps stay replayable (`DecodeStepsAdvance` with an `InputKind` for the block schedule). A fused
region `GraphFusion.DsvCompress` (ops = reference) is served by the CUDA executor with `ts_dsv4_compress/persist`
(`ts_dsv41_compress/commit/persist` for V4.1) and by ggml_cuda with the legacy's `TSG_DSV4_FUSED_COMPRESS` kernel moved
into the graph builder's TensorSharp-owned fused nodes, only where S5 measures it faster.

### 3.5 G5: indexer, top-k, candidate filter, sparse attention

* **Indexer:** `iq = indexer.attn_q_b · q_a` (+RoPE compress set, V4.1 `QuantRound` mode 1), `iw = indexer.proj · x /
  sqrt(idx_dim · idx_heads)`, `LightningIndexer(iq, lid_k[0:n], iw, mask)` (upstream op on every GGML backend; host loops
  on managed/MLX; CUDA kernel exists for d <= 256), then `Argsort`/`TopK` (descending; `ggml_argsort_top_k` for
  determinism, the legacy's choice and Qwen4Exp's). Skipped while the compressed rows fit the budget (`n <= top_k`: the
  mask alone is exact; `EmissionVariant` names dense vs selecting, as QSA).
* **Selection mask:** `TopKMask(mask, top, score?, blocks: null, extra: the raw window cells)`; `FlashAttnExt` over
  `[raw ring | compressed rows]` with the mask; decode/verify pass the selection's width (`AttentionKvMax` ->
  `ggml_flash_attn_ext_set_n_kv_max`). V4.1 index-source sharing: the selection is computed on the index source layer and
  reused by its consumers (a named value of the step; across a stage boundary it rides the stage carry).
* **V4.1 candidate filter:** a new IR op `PoolMax1d(x, block, pin_last)` (block max-pool; GGML lowering `ggml_pool_1d`
  MAX on the scores' rows plus a `Fill` of the newest block, or a TensorSharp-owned kernel where `pool_1d` lacks the
  backend - S1 checks), then `TopK(candidate_topk)` and `TopKMask(blocks: candidate block cells)` to a 0/-inf mask added
  to later index layers' indexer masks. All other pieces exist.
* **Speed (S5):** the legacy's decode gather (`KGATHER`: attend `[raw | top-k rows]` instead of the masked window) and the
  owned sparse prefill (`TSG_ATTN_F32_*`, `mqa_partial_kernel`, CUDA) become a fused region `GraphFusion.DsvSparseAttention`
  (ops = masked `FlashAttnExt`) served by ggml_cuda's TensorSharp fused nodes and the CUDA executor
  (`ts_dsv4_attention_f32` mode 1); Metal reuses the QSA compact attention path (`tsm_qsa_compact/attn`) if it covers the
  512-wide MQA shape (S5 measures; else masked FA with the `n_kv_max` hint).

### 3.6 G6: V4.1 quantization rounding

New IR op `QuantRound(x, mode)` (output F32, the value after BF16 -> block scale -> encode -> decode -> BF16, exactly
`dsv41_quant.h`): mode 0 FP8 E4M3 / E8M0 block 32, mode 1 MXFP4 E2M1 / E8M0 block 32, mode 2 NVFP4 E2M1 / E4M3 block 16.
GGML lowering: a TensorSharp-owned custom node (the existing CPU and CUDA kernels move from `ggml_ops_dsv4_fused*` into the
graph builder's custom-op set; ggml has no such op and stays unpatched); **new Metal and Vulkan kernels** are needed for
Metal/Vulkan to run V4.1 on the device (today those lanes run it on the CPU backend, a host round trip per node; D4).
Managed: the C# port in `DeepSeek4CpuExecutor.V41.cs` moves to Core. MLX: a Metal kernel (`mx.fast.metal_kernel`) or an
ops composite, measured. CUDA executor: a standalone kernel (built as `ts_graph_quant_round_f32`). Bit-exactness across executors is
required (the rounding is deterministic integer math on BF16 values), and is the test.

### 3.7 G7: MoE routing, experts, visual bias

`EmitMoe` gains a family router hook `EmitRouter(step, layer, x, tokens, imageRows) -> (ids, weights)`; DeepSeek emits:
F32 router product; non-hash layers `Sqrt(Softplus(logits))`, `+ bias` (the image rows' bias from
`exp_probs_b_vl` through `GetRows(bias pair, token types)`), `Argsort`/`TopK`, weights `GetRows` of the unbiased scores,
`SumRows`, `Clamp(min 6.1035e-5)`, `Div`, `Scale(expert_weights_scale)`; hash layers `GetRows(tid2eid, tokens)`.
Experts: `MulMatId` up/gate, **clamped SwiGLU** (new activation kind on `SwigluSplit`'s neighbours: `Clamp` of gate (max
limit) and up (±limit) then SwiGLU, as `swiglu_clamped`; added as activation kind 4 of `MoeHostExperts` and a parameter of
the `RoutedExperts` fusion, whose CUDA kernels already take a clamp that the executor passes as 0 today), weighted sum, plus
the ungated shared expert (plain ops; `ConcurrentBranch` where the executor overlaps it). The `MoeSelect` fusion gains a
gating kind (softmax | sigmoid | sqrt-softplus), a selection bias and hash ids: the CUDA executor's `dk.MoeSelect` already
implements `RouterSqrtSoftplus` with keys. Tensor-executor gap: `Argsort` has no kernel in `TensorGraphExecutor` today
(S1 adds it, or the family uses `TopK`, whose order is defined descending).

### 3.8 G8: Engram

As Flash Next's PLE ([qwen4exp-on-shared-runtime.md §2.4](qwen4exp-on-shared-runtime.md#24-ple)):

* `StepTokens` gives the family each row's token; it hashes on the host (`Dsv41EngramData`, kept: layouts, combined-table
  slicing, hashing, the tokenizer fingerprint) against the slot's n-gram history (slot state, G3), image rows as -1.
* **Device table** (fits): the program takes the hashed row ids `[columns, rows]` (I32, a per-run input) and gathers
  `GetRows(engram_embd, ids)` on the quantized table in VRAM (the 2.5x prefill win of 2026-09-11 needs this). **Host
  table**: the family gathers and dequantizes rows on the host before the step (a prefetching worker pool, `pread` for a
  prompt, as PLE's 1.7 -> 0.35 ms/token change) and hands them as an F32 input. The placement is the runtime planner's
  (G12), the table priced like experts.
* The gate (`EmitLayerPrologue`): `wkv` product -> keys `[dim, hc, rows]` and value, `RmsNorm`/`Mul` by `engram_q/k` (or the
  fused `engram_gate`), `SumRows(q·k)/sqrt(dim)`, `sigmoid(sign·sqrt(clamp|·|))`, image rows masked, `x + value·gate`
  (all existing ops).
* Warming: `MappedTableWarm` (shared with PLE) after load, `MADV_RANDOM` after warming.

### 3.9 G9: YOCO

A runtime row-pruning policy: from the family's replay layer on, a prompt step computes only its last `keep` rows, after the
replay layer's cache writes ran over every row (`v41_source_writes`). The runtime already prunes the last layer's rows
(`PruneStepRows`); this generalizes it to "from layer L on, keep the step's last K rows" with the cache writes of layer L
emitted before the pruning, and the conditions of `dsv41_yoco.h` (replay layer = first ratio-1 layer owning its cache; no
later cache owner; Engram, candidate source and drafter targets before it; not for verify, image or one-row steps; the
skipped spans block rewinds into them). Default and knob per D5. Exact (`keep = 0`) is the quality reference in every gate.

### 3.10 G10: DSpark in the shared speculation layer

One implementation, in the shared block-drafter code (user rule): the DFlash/DSpark drafter
(`StandardDecoderModel.BlockDraft*.cs`, `DFlashConfig`) learns a **family-block backbone**: a drafter stage is emitted
with the target family's own block emission (HC hooks, the attention of G2 over the drafter's ring + block, non-causal,
the MoE of G7) instead of the dense DFlash layer, configured by the drafter GGUF:

| | V4 `mtp.*` (`deepseek4-dspark`) | V4.1 `deepseek41-dspark` | 1017 `dflash` MoE drafter |
|---|---|---|---|
| features | `hc_mean` of the target layers' outputs | `hc_mean` of the target layers' attention inputs | same as V4.1 |
| `fc` | `main_proj` + `main_norm` | same | `fc` -> `main_proj`, `enc.output_norm` -> `main_norm` |
| head | `hc_head` mixer, `norm`, trunk LM head | delayed-gate collapse, `norm`, trunk head | same, `output_norm` -> `norm` |
| Markov / confidence | `markov_w1/w2`, `confidence_head` | same | noise token / Markov rank from the target's `deepseek41.dspark.*`, else the drafter's `tokenizer.ggml.mask_token_id` / `markov_w1` rows |

The ring update (`main_proj` over the captured features, per-stage `wkv` + norm + RoPE + V4.1 FP8 round, `SetRows`) is the
shared "catch-up" program; `EmitCaptureRow` gives `hc_mean`. The Markov head and confidences are the shared DSpark head's
(Nemotron 3.5's), extended with the confidence projection. Verify, rewind, batched verify, governor, n-gram: shared, as for
every family. Not reused: Inkling 2's `FamilyBlockDrafter`, which is a family-owned drafter; if the generalized backbone
also covers Inkling 2's DSpark, that family moves onto it later (not in this series).

### 3.11 G11: vision, video, audio

The V4.1 tower becomes a graph program (`NetworkGraph`, as Muse-Glimmer's and Muse Spark's towers): patch linear, blocks
(RMS 1e-6, `wqkv`, 2D RoPE from host tables, attention, `wo`, SwiGLU MLP), final norm, ratio² merge, aligner (`w1`,
GELU-erf, `w2`), BF16 activation rounding when the patch weight is BF16; the span (START, rows + NEWLINE, END) is the
family's (`DeepSeek41MultimodalPrompt`, kept). Both companion formats load (TensorSharp `deepseek41_vision` and llama.cpp
`clip`/`deepseek41v` mmproj with the router biases from the text GGUF). Image rows go through the media queue
(`StandardDecoderModel.Media.cs`) and mark the Engram history (-1) and the router's visual bias (G7). Video stays frames
as timestamped images; audio stays refused (`AudioInputSupport`). `DeepSeek41ImageProcessor` (Pillow-exact) stays.

### 3.12 G12: placement - TP, layer split, hybrid, multi-node, host experts

* **Tensor parallelism** (per-rank graphs, every executor that has them): query heads and the indexer's heads are split
  across ranks only where the head count divides (64 / T); the single K=V head, the compressors, the indexer keys and the
  HC mixes run whole on every rank from replicated weights (Flash Next's rule: every rank selects the same rows); the
  output LoRA by whole groups (8 / T) then `wo_b` rows -> `AllReduce`; routed experts split by width (the runtime's expert
  TP) -> `AllReduce`; the shared expert by width. **Engram under TP** is row-sharded: rank r holds table rows
  `[r·N/T, (r+1)·N/T)`, gathers its own (zeros elsewhere) and the partial goes through the block's `AllReduce` (D6;
  replicating 60-126 GiB of tables per rank is impossible). V4 gets `--tp` for the first time (D2); V4.1's `--tp` changes
  meaning from "routed experts only" to full per-rank TP (D3).
* **Layer split:** whole-layer stages; the planner keeps a V4.1 KV-source group (its source and consumers) on one stage
  where the balance allows, and otherwise mirrors the source's newly committed compressed rows to the consumer's stage
  through the stage carry (the legacy's KV mirrors, without a switch). Stage carry: delayed gates, the index source's
  top-k and candidate mask, mirrored rows. Engram tables and host experts are priced in the stage plan.
* **Multi-node:** the distributed layer split (`ForwardLayerPipeline`) carries the same stage carry in its payload; the
  legacy's V4.1 multi-node TP (`TSGgml_Dsv4LoadModelDistributed`) maps onto the runtime's nested distributed TP
  (`INestedTensorParallelGroup`) if it has one for graphs, else is a declared gap (D12).
* **Host experts:** `MoeHostExperts` + `ExpertPlacement` (explicit `--n-cpu-moe`/`--cpu-moe` win; auto planning with
  Engram priced); the legacy's V4.1 "CPU lane" lookahead is the runtime's read-ahead (`pred_next`). `--n-cpu-moe` on
  `--backend cuda` (refused by the legacy contract although the engine had it) works through the runtime.

### 3.13 G13: serving

Nothing DeepSeek-specific beyond G3's state: the unified step serves slots, token-batched decode (any count, not 2..16),
chunked prompts, batched verify, prefix reuse (radix, `ModelDecides`, checkpoints, checkpoint files), retention (the
runtime's, replacing `TS_DSV41_RETAINED_CACHE_MB`), concurrency through the engine. KV dtype: F16 (D7). The CLI/server
`MAX_CONTEXT` default (the legacy caps at 65536) becomes the runtime's per-request slot sizing.

### 3.14 G14: loading and device memory

The legacy loader's measured wins move to the shared loader used by every family: per-thread contiguous byte ranges
(`GgufReader` already records the lesson), optional page-cache release after upload, `pread` warming of host-mapped experts
and tables (`dsv4_file_warm.h` is already shared with GLM/MiniMax/Muse Spark and stays). The graph cache is bounded by
bytes, not entries (the legacy's segfault lesson: ggml's allocator cannot survive a device OOM), through
`GpuMemoryBudget`/device-room checks; S5 verifies four concurrent 10K-token prefills on 4x A40.

### 3.15 The direct-CUDA engine and the shared kernels

`Dsv4CudaEngine` (and its partials, `IDsv4StageLink`, `IDsv41EngramSource`, `IDsv4HostMatMul`) is replaced by the CUDA
graph executor; its DeepSeek kernels become that executor's kernels for the new ops and fusions (HC, compressors, sparse
MQA attention, indexer prep/scores, candidate, Engram gather/gate, quant commit, DSpark prep/gather/argmax/conf). The
`tensorsharp_dsv4_kernels` module and `Dsv4Kernels` **stay**: `CudaGraphExecutor` (MoE select, grouped experts, dense rows,
GEMV), `CudaMoe`, `CudaWeightArena`, the GLM engine and ~25 test classes use them. `Dsv4CudaEngine.Ptr` moves to a neutral
helper. `TS_DSV4_LOAD_*` read by `CudaWeightArena` (GLM too) are renamed, not dropped (§9). Kernels with no caller after
the deletion (the DeepSeek-only ones and the already-dead `ts_moe_doorbell_*`, `ts_dense_bf16_rows*`) are removed with a
PTX regeneration (CUDA 13.0.88, the committed baseline reproduced byte for byte first).

**Done (2026-12-09, `wip/dsv4-kernels`; PTX regenerated 2026-12-10).** The CUDA graph executor took
none of the engine's DeepSeek-only kernels (its `QuantRound` and `PoolMax1d` run on `ts_graph_quant_round_f32` /
`ts_graph_pool_max1d_f32`, which stay in this module). With the engine deleted, 31 kernels had no caller
and are removed from `tensorsharp_dsv4_kernels.cu` together with their `Dsv4Kernels` wrappers and the device helpers only
they used: V4's `hc_head`, `attn_prep`, `ape_add`, `compress`, `persist`, `idx_prep`, `idx_scores`, `attn_finish` and
`regroup`; V4 DSpark's `dspark_prep/gather/argmax/conf`; V4.1's `attn_prep`, `compress`, `commit`, `persist`, `idx_prep`,
`idx_scores`, `candidate`, `engram_gate` and `engram_gather`; and the already-dead `ts_moe_doorbell_*` (six),
`ts_dense_bf16_rows*` (two) and the int8 experts' row map. Every other kernel's source is unchanged. The committed PTX
was regenerated with nvcc 13.0.88 after the committed baseline was reproduced byte for byte; the kept entries are
unchanged and the removed ones are gone.

### 3.16 What stays

Chat templates, parsers, tool grammar, protocols, request plumbing, `DeepSeek41ImageProcessor`,
`DeepSeek41MultimodalPrompt`, `Dsv41EngramData` (moved under the runtime family), `GgufShardSet`, `MappedTableWarm`,
`dsv4_file_warm.h`/`dsv4_exact_read.h`, `dsv41_engram_io.h` (used by `ggml_ops_moe.cpp`), the fused-op backend wrapper and
`tsg_dsv4_fused_desc` infrastructure with kinds 15-24/27-29 and Inkling's 40-49 (used by Inkling, Gemma 4 audio, GLM,
MiniMax, Muse Spark, the graph builder), `ggml_ops_attention_precision`/`matmul_precision` shared entry points.

## 4. Per-executor lowering

| IR (new or changed) | GGML (cpu, metal, cuda, vulkan) | managed (`cpu`) | MLX | CUDA executor |
|---|---|---|---|---|
| `HcComb`, `HcPre`, `HcPost` | upstream `ggml_dsv4_hc_*` (check `supports_op` on Metal/Vulkan in S1) | host reference | host/Metal kernel | `ts_dsv4_hc_*` |
| `QuantRound(mode)` | TensorSharp custom node: CPU, CUDA kernels exist; **Metal, Vulkan kernels new** | C# port | Metal kernel or composite | `ts_graph_quant_round_f32` kernel |
| `PoolMax1d` | `ggml_pool_1d` MAX + `Fill` (or owned kernel) | host | composite | small kernel |
| `Argsort` / `TopK` | `ggml_argsort_top_k` | **add kernel** (missing today) | MLX argsort | device `TopK` (2048 picks) |
| `RopeExt` at negative positions | `ggml_rope_ext` (check negative positions) | check | check | check |
| `LightningIndexer`, `TopKMask` | upstream ops | host loops (exist) | host loops (exist) | kernels (exist) |
| `MoeSelect` gating kinds, bias, hash ids | ops (fusion served on Metal only if measured) | ops | ops / batched kernel | `dk.MoeSelect(RouterSqrtSoftplus)` |
| clamped SwiGLU (`RoutedExperts`, `MoeHostExperts` kind 4) | `ggml_clamp` + `swiglu_split`; `HostMoeSegment` kind | ops | ops | `CudaMoe.Experts(clamp)` |
| `ValueIsKey` caches | same tensor for K and V | view | view | view |
| fusions `DsvHcPre`, `DsvCompress`, `DsvSparseAttention` (ops = reference; served only where measured faster) | ggml_cuda fused nodes (legacy kernels moved); Metal QSA compact path | ops | ops | Dsv4 kernels |

Facts verified against bb877c0c: `GGML_OP_LIGHTNING_INDEXER`, `DSV4_HC_COMB/PRE/POST` and `TOP_K_MASK` exist and are
dispatched in the CPU, CUDA, Metal and Vulkan sources (by file grep; per-shape `supports_op` is S1's check). SYCL lacks
`TOP_K_MASK`, OpenCL lacks `HC_COMB`, Hexagon has `HC_PRE/POST`, the indexer and `TOP_K_MASK`.
`ggml_dsv4_hc_pre_gated` is Flash Next's. There is no ggml op for FP8/FP4 rounding, candidate filtering, compressors or
Engram; those are TensorSharp code (AGENTS.md).

## 5. The legacy baseline (stage S0)

### 5.1 Synthetic fixtures and frozen goldens (Mac, done)

`InferenceWeb.Tests/Fixtures/DeepSeek/LegacyGoldens/<lane>.json`, read by `DeepSeekGoldens.cs`, checked by
`DeepSeekFrozenGoldensTests`, written by `eng/validation/freeze-deepseek-goldens.sh` (deleted with the legacy in S11; the
files are the record now; README beside the files):

* Fixtures written in process (no Python, no download; a missing fixture cannot skip): `Dsv4SyntheticFixture` (new, the
  first `deepseek4` fixture: ratios `[0,4,128,4,0]`, CSA + indexer, HCA, a hash-routed layer, the HC head mixer),
  `Dsv41PrefillSplitFixture` (the released attention geometry, Engram, candidate filter) with block outputs x0.25, F32
  variants of both, and the `Dsv41DsparkFixture` drafter. At gain 1 the Q8_0 lanes were 3-5e-2 apart with single outputs
  to 0.84 (the residual stack amplifies rounding); 0.25 keeps them near 2e-2.
* 20 cases: prompt + decode; a prompt past every sparse budget in one call, in uneven calls and in micro-batch-aligned
  calls; a rewind; 40 greedy steps; DSpark by hand (drafts, confidences, verify rows, acceptance) and through the shared
  block speculator (lossless against plain greedy). V4.1 on GGML lanes frozen exact (`TS_DSV41_YOCO_KEEP=0`) and as
  served (`@yoco`).
* Lanes: `cpu`, `ggml_cpu`, `ggml_metal` on the M5 Pro (ggml bb877c0c). Every case ran twice in the writer and again in
  a second process: **byte for byte on every lane** (run-to-run noise 0).

Measured spreads (relative L2 of the logits, worst output):

| lane | uneven calls vs one call: Q8_0 v4 / v41 | F32 v4 / v41 | aligned calls | YOCO default vs exact: Q8_0 / F32 |
|---|---|---|---|---|
| `cpu` | 0 / 0 | 6.5e-6 / 4.4e-7 | bit-equal | - |
| `ggml_cpu` | 2.2e-2 / 2.6e-2 | 6.4e-6 / 2.6e-5 | bit-equal | 0.9-1.1e-2 / 1.0-4.4e-3 |
| `ggml_metal` | 7.8e-4 / 6.5e-3 | 4.6e-4 / 5.4e-3 | bit-equal | 1.0-4.6e-3 / 1.1-4.4e-3 |

Cross-backend (recorded, never gated): Q8_0 medians 1.7-2.7e-2; F32 `cpu`~`ggml_cpu` 1.3e-5..2.7e-4, Metal~CPU lanes
3e-4..6e-3; single outputs to 0.53 where a router or indexer near-tie flips; greedy tokens diverge between backends after
6-20 steps. Not on the Mac: V4 DSpark (refused on every Mac lane), V4.1 DSpark on Metal and `cpu` (refused), vision (the
model-level path needs image token 129264, so a 129K-vocabulary fixture: S7's first step), every CUDA/Vulkan lane (the VM
freezes them with the same script; also the linux-x64 `cpu`/`ggml_cpu` lanes CI compares with).

### 5.2 Real weights (VM, running in parallel)

Stage S0's VM agent freezes the legacy on real weights on 2x (4x A40): V4.1-Flash-1017 UD-IQ2_XXS (+ Q8_0 DSpark,
mmproj BF16) on both VMs, V4-Flash-0731 UD-Q2_K_XL (+ DSpark) on VM2; lanes `ggml_cuda` (`--layer-split 4`, V4.1 `--tp 4`),
`cuda`, `ggml_vulkan` (if it runs); greedy continuations, teacher-forced top-10, paired NLL (>= 20 chunks, ctx >= 4,608),
images, DSpark lossless + acceptance, prefill/decode/TTFT at 512/4K/16K(/32K), server C = 1/2/4/8, multi-turn reuse, load
time, memory, refusals, and main's known full-suite failures on the cuda and vulkan pins. Its report
(a local validation record, kept outside the repository like `docs/validation/`) supplies the CUDA numbers of [§6](#6-gates). Earlier records for context
(5x A40, 1017 UD-IQ2_XXS, 2026-10-23): pp512/2048/8192 353/464/443 tok/s layer split exact, 780/1047/1083 TP with YOCO;
decode 34.4 at depth 2048; DSpark 55-60 tok/s at 80% acceptance; perplexity 2.4811 (ctx 4,608 x 10, exact).

## 6. Gates

V4's lanes and gates were removed with V4 (D16); the rules below hold V4.1, and the V4 figures in them are the record the
allowances were derived from.

All logs, reports and snapshots go to the ignored `artifacts/` or `docs/validation/`; every report records ggml bb877c0c,
the device, the driver and file sha256s; a skipped or unavailable scenario is reported as **not run**. Tests never set
process environment variables; options vary through model seams.

### 6.1 Quality (per lane, against that lane's frozen legacy; lanes are never compared with each other)

* **Synthetic, F32 fixtures** (`v4-f32`, `v41-f32`): runtime vs frozen legacy per output, relative L2 and largest
  difference over the largest value, bound **max(10 x the lane's legacy uneven-chunking spread, 1e-4)**: `cpu` 1e-4,
  `ggml_cpu` 2.6e-4, `ggml_metal` 5.4e-2 (V4.1; V4 4.6e-3). Where the runtime emits the legacy's ops in the legacy's order
  (`ggml_cpu` aligned steps), byte equality is the goal and is reported. S2 measures the runtime's own chunking spread
  on the same fixtures; a bound may tighten from it, never widen.
* **Synthetic, Q8_0 fixtures** (`v4`, `v41`, `@yoco` where YOCO is ported): median relative L2 <= the lane's legacy
  uneven-chunking spread (2.6e-2 `ggml_cpu`, 6.5e-3 Metal, 1e-3 floor on `cpu`), worst output <= 4x that; argmax equal on
  every output whose frozen top-2 margin is above the near-tie bound; greedy tokens equal up to the first near-tie
  (below), the continuation then teacher-forced on the frozen tokens. DSpark cases: drafts equal up to a near-tie of the
  drafter's own logits, speculative output = plain greedy (lossless, both arms).
* **Near-tie rule:** a parting is a near-tie when our token is in the legacy's frozen top 4 at that step and less than
  the lane's tie bound below legacy's token: synthetic 2x the lane's chunking spread times the largest logit; real
  weights 0.05 nat (Glimmer's rule) until the VM's F32 reference (`eng/validation` F32 seam) gives a TieBound per lane
  (the p99 margin error at reference margins < 1 nat, fixed before the runtime arm is measured).
* **Real weights** (VM): per lane greedy continuations (>= 8 prompts x 128-256 tokens) token-identical to legacy or parting
  at a near-tie; teacher-forced top-10 |dlogprob| paired non-inferiority against legacy's (Glimmer §4.2: fail if
  mean(d) - 2.33 SE > 0.10 x legacy's lane mean, McNemar p < 0.01 on argmax); paired NLL over >= 20 chunks at ctx >= 4,608
  (crossing the 2,048-key sparse gate and the compressed caches), |t| < 2 and |ppl ratio - 1| <= 0.3%; image answers equal
  legacy's (agreement >= frozen legacy - 1 point on quantized-activation lanes). YOCO-default runs are compared with the
  legacy's YOCO-default runs, exact with exact.

**S2 allowances** (accepted by the coordinator 2026-12-03; encoded in `DeepSeek4RuntimeGoldensTests`, which prints the
verdict of the gate as written above beside each):

1. **F32 outputs the legacy cannot reproduce itself.** At an output where the legacy's own two CPU implementations (the
   managed executor and `ggml_cpu`, both frozen on the Mac) disagree by more than the lane's F32 bound, the runtime is
   held to twice that disagreement instead. Evidence: the `sparse` and `steps-uneven` cases' last decode output, 1.41e-4
   between the legacy's lanes; the runtime 1.40-1.43e-4 from each lane's frozen values (the V4 F32 bound is 1e-4 on both
   CPU lanes). Every other output holds the bound as written.
2. **Q8_0 on the managed lane: non-inferiority against the exact arithmetic.** The legacy's chunking spread there is 0
   by construction, so the 1e-3 floor holds only for an implementation equal to the legacy bit for bit. **Known
   managed-lane difference:** the legacy's managed executor takes float dots (dequantized weights times F32 rows) for the
   prompt's expert groups of 4 or more rows (`DequantGroupMin`) and integer dots over Q8 activations elsewhere; the
   runtime's shared executor takes integer Q8 dots everywhere, and Q8 activation rounding turns a 1e-7 difference upstream
   into ~2e-2 at the logits (the legacy's own `cpu`~`ggml_cpu` median is 1.9e-2). Gate: the runtime's median distance
   from the exact arithmetic (`FloatProductsForTests`) within **1.2x** the legacy's. Measured 1.06-1.16x over the four
   cases (decode 1.11x, sparse 1.16x, steps-uneven 1.10x, greedy 1.06x); the bound is the worst rounded up.
3. **Q8_0 router or indexer flips.** A routing or top-k choice that flips inside the network moves one output's logits by
   0.2-0.33; every pair of the legacy's own lanes shows such spikes (up to 0.53). At most max(2, 10%) of a case's outputs
   may pass 4x the lane spread, none past 0.6; those outputs are exempt from the argmax check, and a greedy parting at one
   is accepted (our token in the frozen top 4).
4. **MLX, a new lane** (no legacy lane; held to the managed lane's frozen values): F32 within 2.1e-2, twice the widest
   F32 distance between two frozen legacy lanes (`ggml_cuda`~`ggml_metal` 1.06e-2 on `v4-f32/steps-uneven`); MLX's F32
   products run at TF32 on M5. Q8_0 median within the recorded cross-backend median 2.7e-2.

**S3 allowances (V4.1)** (encoded in `DeepSeek41RuntimeGoldensTests` through the shared `VerifyCase`, each printed beside
the gate as written). V4.1 rounds every cache commit to the checkpoint's trained formats (FP8 raw rows, MXFP4 indexer rows,
NVFP4 compressed rows, BF16 around them), so every output is a step function of its inputs: a 1e-7 difference between two
implementations flips a bin, and a flip cascades through the later layers and the sparse selection. Evidence: after a
37-token prompt the runtime on the managed executor and on `ggml_cpu` hold 0 / 1 / 6 / 43 / 73 of 18,944 raw-key values
apart in layers 0-4 (the compressed rows 0 / 0 / 0 / 2 values), from per-op differences of 1e-7; the legacy's own frozen
lanes differ by up to 1.8e-2 on the F32 fixture (`v41-f32/sparse`: `ggml_cuda`~`ggml_vulkan`) and by 0.43 at a router flip
(`v41/steps-uneven` output 1: `ggml_metal` against every other lane; the runtime on `ggml_cpu` lands on `ggml_metal`'s
side); the legacy's Metal lane has a 5.4e-3 F32 chunking spread of its own.

5. **Per output: twice the legacy implementations' widest distance there** (S2 allowance 1 with every frozen lane in the
   comparison, counted where both lanes ran the same fixture and chose the same greedy tokens before the output). It applies
   to the F32 bound and to the spike rule's outputs; the median gates stand.
6. **MLX and the direct-CUDA lane on V4.1:** the Q8_0 median no tighter than the median over the outputs of allowance 5's
   legacy distance. MLX has no legacy lane (its fixed 2.7e-2 sat below the greedy case's 2.78e-2); the legacy direct-CUDA
   engine's V4.1 products are row-independent, so its chunking spread is 0 (the managed lane's situation; the runtime's CUDA
   executor takes Q8 activations, ~2e-2 from any other implementation).

**Precision the gates exposed:** the legacy V4.1 kept every F32 product exact on GPU backends - every F32 `MUL_MAT` and
`MUL_MAT_ID` (`precise_matmul`: "TF32 truncation can move cache quantization and sparse routing across bin boundaries") and,
on CUDA, its attention (TensorSharp's F32 attention, `tsg_attention_f32*`: split-key decode, sparse prefill past 2,048 keys,
tiled F32 SGEMM otherwise). The runtime's GGML products had run F32 weights at reduced precision (ggml-cuda's cuBLAS at TF32
and its F32 `MUL_MAT_ID` on TF32 MMA tiles, even for one row; ggml-metal and ggml-vulkan over F16 tiles), and its V4.1
attention on ggml_cuda took the graph builder's explicit F32 `mul_mat` + softmax (ggml-cuda has no D=512 flash attention
without 256-aligned keys) at TF32. Now, for V4.1 only:

* `ExactFloatRowProducts` (family hook): a dense F32 weight's product over any columns (the step's rows, the head's rows, a
  source's blocks) runs a column at a time (one batched mat-vec, F32 throughout) on the GGML GPU backends, and an F32
  routed-expert stack gathers each row's experts and applies them as batched mat-vecs (memory per row: F32 stacks are the
  fixture's; real checkpoints quantize their experts and keep `MUL_MAT_ID`).
* `GraphAttentionPrecision.ExactF32` (the attention op's ip[0] = 11, TensorSharp's value beside ggml's 10): on ggml_cuda the
  graph builder runs TensorSharp's F32 attention on the fused-op backend with the legacy's policy (the op's `KV_MAX` = window +
  top-k picks the sparse prefill); elsewhere it is F32 accumulation (programs of every other family unchanged).

Effect on ggml_cuda `v41-f32` (VM1): medians 3.2e-3..9.3e-3 (9 of 10 cases failing) -> 3.5e-5..8.8e-4 (all pass), the
runtime's own chunking spread 1.3e-2 -> 7.9e-5 (the legacy's: 2.28e-4), one token against the managed lane 7.5e-3 ->
3.9e-7. NVIDIA_TF32_OVERRIDE=0 alone did not close it (MMA kernels ignore it). On ggml_metal the experts alone took the F32
medians 3.3e-3..6.6e-3 -> 6.0e-4..2.4e-3 (the dense products earlier: Q8_0 7.7e-3 -> 5.0e-3), and a sqrt(2) median
allowance first drafted for Metal was dropped as unneeded. On the real 1017 the attention was the one product whose
precision differed from the legacy's (the HC mixers and the router are F32 and were already exact; BF16 compressor and
indexer weights and every quantized weight take the same ggml kernels in both).

### 6.2 Performance (same lane, ABBA)

Interleave arms ABBA x 3 rounds on a quiet box, evict the page cache before each load arm (`posix_fadvise`, the VMs'
`evict.py`), a different prompt body per prefill repeat (Engram page-cache trap), matched decode depth. Bands derive from
the legacy's own repeat spread on the VM (S0-VM): **x0.98** where the legacy's run-to-run spread is <= 1% (Mac
synthetic arms, ggml_cuda decode), else **x(1 - 2 x its spread)**, and never wider than x0.95. Gates per lane against that
lane's legacy: prefill at 512/4K/16K(/32K) >= band; decode at matched depth >= band; TTFT <= legacy x 1.02 + 5 ms;
concurrency aggregate at C = 1/2/4/8 >= band (the legacy batches 2..16 rows); DSpark tok/s >= band and acceptance within 2
points on >= 4 prompts; load time <= legacy x 1.05 (cold, evicted); `--tp 4` (V4.1) >= legacy `--tp 4` (D3); layer split
>= legacy layer split. Direct CUDA: >= the legacy `cuda` lane (the engine outran ggml_cuda: tg 41.0 vs 37.3, pp512 599 vs
295 in 2026-09).

### 6.3 Memory

Peak VRAM per GPU and host RSS / cgroup usage at 512, 16K and 32K contexts and at C = 4: <= legacy + 5% (+ the runtime's
per-request slot sizing should give less). The KV per token must not exceed legacy's (one K=V tensor, `ValueIsKey`).

### 6.4 Full suites

Before any push: the full chunked `InferenceWeb.Tests` suites on the exact head - cpu + metal pins on the Mac, cuda +
vulkan pins on the VM - every failure checked against main's known list (S0-VM records it), and classes run alone where
chunk order could hide a failure. Plus the native ctest targets that remain.

## 7. Stages

Each stage is reviewable on its own, leaves main-quality code (tests green, docs for what it changes) and records its
validation in the ignored `docs/validation/`. Estimates are agent-days including GPU runs. "Mac" = M5 Pro (synthetic
lanes cpu/ggml_cpu/ggml_metal/MLX); "VM" = 4x A40 (real weights; ggml_cuda, cuda, ggml_vulkan).

| Stage | Scope | Main files | Must prove (gates) | Machine | Size |
|---|---|---|---|---|---:|
| **S0** Oracles | this design; synthetic fixtures + frozen goldens on the Mac lanes (done); real-weight legacy baselines + known failures (VM, running); the CUDA/Vulkan/linux-x64 synthetic lanes frozen with `freeze-deepseek-goldens.sh` | `docs/design/deepseek-unified.md`, `Dsv4SyntheticFixture.cs`, `DeepSeekGoldens.cs`, `Fixtures/DeepSeek/` | files byte-reproducible per lane (done on the Mac) | Mac + VM | 2 |
| **S1** IR and runtime hooks | ops `HcComb/HcPre/HcPost`, `QuantRound`, `PoolMax1d`, `Argsort` kernels on tensor executors, inverse RoPE check; hooks `ValueIsKey`, `CompressedCacheRows` (+ second extra cache), `EmitRouter`, clamped SwiGLU kind, `MoeSelect` gating kinds; generalized row pruning (YOCO) | `TensorSharp.Core/Graph`, `ggml_ops_graph_builder.cpp` (+ custom quant node, Metal/Vulkan kernels), executors, `StandardDecoderModel*.cs` | op conformance per executor vs ggml CPU (bit-exact for `QuantRound`; 1e-6 for HC); every runtime family's digest unchanged (`RuntimeFamilyDigestTests`) | Mac (Vulkan kernel on VM) | 6 |
| **S2** V4 text decoder (removed, D16: the class stays as V4.1's base until S11) | `DeepSeek4RuntimeModel` one device: HC, attention, CSA/HCA compressors + state rings, indexer, hash MoE, head mixer; behind a test seam (descriptor still builds legacy) | `Models/DeepSeek4/Runtime/` | §6.1 synthetic on cpu, ggml_cpu, ggml_metal, MLX (new lane); V4 real weights greedy/NLL on ggml_cuda (1 GPU + host experts if needed) | Mac + VM | 5 |
| **S3** V4.1 text decoder | `DeepSeek41RuntimeModel`: delayed gates, ratio 1/2 compressors with KV/index-source sharing, candidate filter, `QuantRound` caches, Engram (host + device), YOCO | same | §6.1 synthetic incl. `@yoco`; real 1017 greedy/NLL/top-10 on ggml_cuda | Mac + VM | 6 |
| **S4** Serving | slots, unified step, batched decode, prefix cache (`CanRewindPrimary`, lcm truncation, checkpoints, files), retention, concurrency; V4 truncation (new) | runtime + family | content independence (batched == alone), rewind == re-prefill, multi-turn thinking reuse >= legacy's per turn, c4 = sequential text | Mac + VM | 4 |
| **S5** CUDA and performance | ggml_cuda fused regions (sparse MQA attention, compressors, HC, quant) only where faster; direct-CUDA executor kernels for every new op/fusion (from `Dsv4CudaEngine`); Vulkan (quant kernel), Metal sparse attention; graph cache by bytes | `ggml_ops_graph_builder.cpp`, `CudaGraphExecutor*.cs`, kernels (+PTX) | §6.2/6.3 on ggml_cuda, cuda, ggml_vulkan vs legacy (1 GPU + layer split 4); Metal/MLX synthetic speed recorded (no legacy Metal speed gate: D4) | VM (+ Mac) | 8 |
| **S6** DSpark | the shared block drafter's family-block backbone; V4 `mtp.*`, V4.1 `deepseek41-dspark`, 1017 `dflash` layouts; batched verify | `StandardDecoderModel.BlockDraft*.cs`, `DFlashConfig.cs` | §6.1 DSpark goldens (ggml_cpu synthetic), lossless on every lane, §6.2 DSpark speed/acceptance on ggml_cuda and cuda (V4 + V4.1) | Mac + VM | 5 |
| **S7** Vision | V4.1 tower as graph program; companion + mmproj; visual router bias; image spans in Engram history; first a 129K-vocabulary synthetic fixture and its legacy goldens (ggml_cpu, Metal) | `DeepSeek41VisionTower.cs`, family `.Multimodal.cs` | tower rows vs legacy rows (cos >= 0.99999 F32 lanes; 1.25x legacy's summed 1-cos on quantized lanes), image answers §6.1, encode time <= legacy x 1.02 | Mac + VM | 4 |
| **S8** Multi-GPU and host experts | TP per-rank (V4 new, V4.1 full TP), Engram row-sharding, layer split with stage carry and mirrors, hybrid, multi-node layer split (relay through the Mac, correctness only), `--n-cpu-moe` + auto placement, Engram placement in the plan | `StandardDecoderModel.Placement.cs`, family | TP/layer split == 1 GPU within legacy's own TP-vs-1-GPU spread (legacy LS-vs-TP KLD 0.0005); §6.2 vs legacy `--tp 4` and `--layer-split 4`; host-expert runs == accelerator within bound | VM | 7 |
| **S9** Loading and memory | contiguous reads/page cache/warming in the shared loader; Engram/experts pricing; device-OOM avoidance under 4x concurrent long prefills | shared loader, `GpuMemoryBudget` | load time <= legacy x 1.05 cold; memory §6.3; no OOM at C = 4 x 10K | VM | 3 |
| **S10** Switch | descriptors build the runtime families with `ServingContract.SharedRuntime(true)`; `ServingContractConformanceTests` (`LegacyBespokeFamilies`, `KnownGaps`), `SharedRuntimeConformanceTests` dedicated suite, prefix-cache family coverage; docs, usage, presets (`config/deepseek-*.json`), TensorAgent catalog re-measured | `DeepSeek4Architecture.cs`, `DeepSeek41Architecture.cs`, docs, configs | §6 on every lane through the real surfaces (CLI, server OpenAI/Ollama, Web UI) on the VM; Mac synthetic E2E; full suites | Mac + VM | 3 |
| **S11** Deletion | legacy managed family/executors, native `ggml_ops_deepseek4*`/`dsv4*`/`dsv41*` (but §3.16), DeepSeek fused kinds 1-14/26, exports + `GgmlDeepSeek4Native*`, `Dsv4CudaEngine*`, DeepSeek-only kernels (PTX regen), legacy-only tests (figures frozen first), env names -> removed registry (§9), docs rewritten (`deepseek4.md`, `deepseek41.md` + zh-cn, matrices, FEATURES/USAGE) | §1's files | full suites on all four pins vs main's known list; final real-weight smoke (text, image, DSpark, TP, multi-turn) | Mac + VM | 4 |

Order: S0 -> S1 -> S2 -> S3 -> S4, then S5 / S6 / S7 in parallel (S6 and S7 on the Mac first), then S8, S9, S10, S11.
Total about **57 agent-days**; the VM is the bottleneck from S5 on (two 4x A40 boxes: one runs suites while the other
measures). Legacy stays reachable only through the oracle test seam between S10 and S11 (no user switch).

### 7.1 S1b and S2 status (Mac part)

(S2's V4 family was removed with V4, D16; the S1b hooks and S2's shared mechanisms serve V4.1.)

**S1b, the runtime hooks** (shared code; every existing family's program unchanged, `RuntimeFamilyDigestTests`):

| Hook | Where | What it does |
|---|---|---|
| `ValueIsKey(layer)` | `StandardDecoderModel.cs`, `.Graph.cs` | a layer's values are its rotated keys: no V tensor (slot sizing, growth, copies, checkpoints and files count one), no V writes, the attention reads the K window for V; `FlatValueCaches` hands the K tensor to `KvBlockTransfer`, which moves each storage once; graph-only |
| `ExtraCaches(layer)` -> `ExtraCache(Width, Ratio)` | `StandardDecoderModel.cs`, `.Checkpoints.cs`, `.Slots.cs`, `.SlidingRings.cs` | generalizes `ExtraKeyCacheWidth`: any number of extra caches a layer, each one row per `Ratio` cells (`ceil(cells / ratio)` rows); `CacheCells` sizes them, growth/copies clamp to the rows both sides hold, checkpoint files carry each cache's own rows (format 7 when a ratio exceeds 1); a model with extra caches offers no K/V block snapshots (they are not pages) |
| `LayerStatesKeepTruncation(cached, target)` | `.Recurrent.cs`, `StandardDecoderModel.cs` | a stack whose per-sequence states are addressed by position rewinds where the family says its states still hold the target's window (default: length or zero only, as before) |
| `ExpertRouter` + `MoeRouter(layer)`, `EmitRouter`, `EmitGivenRoutes` | `.Graph.cs`, `TensorSharp.Core/Graph/GraphMoeRouting.cs` | the router's gating (`GraphMoeGating`: softmax, sigmoid, sqrt-softplus), a selection bias (ranks only; the weights are the unbiased scores), given routes (hash layers), a weight scale after renormalization; `RoutedExperts` / `MoeSelect` regions carry them (Ip[2..4], Fp[0..1], `GraphMoeRoutingParams`) only for a non-default router, so every existing region is unchanged, and MLX and CUDA decline those regions (their ops run) until S5 serves them |
| `ExpertSwigluLimit` / `SharedExpertSwigluLimit` (`ClampedSwiglu`) | `.Graph.cs` | `swiglu_clamped`: gate `min(gate, L)`, up `clamp(up, -L, L)`; host-served experts with a clamp are refused at the first step (the host seam's kind 4 is not written yet) |
| `AttentionOutputWeight(layer)` | `.Graph.cs` | the output projection's weight (DeepSeek: `attn_output_b` after its grouped `attn_output_a` in `EmitAttentionOutput`) |

**S2, `DeepSeek4RuntimeModel`** (`TensorSharp.Models/Models/DeepSeek4/Runtime/`, reachable through
`DeepSeek4Architecture.CreateRuntimeModel`; the descriptor still builds the legacy): HC streams with Sinkhorn mixing and
the V4 head mixer; q low-rank + weightless per-head RMS; one 512-wide K=V head (F16-rounded in the graph, as the cache
holds it); NORM rotary on the last 64 dims (raw / compressed parameter sets, YaRN with its magnitude cancelled); sinks;
the inverse rotary as `S R(theta) S` (odd elements negated around the forward rotary: bit for bit `rope_ext_back`, no
negative positions); grouped output LoRA (`attn_output_a` split per group at load, views of the quantized bytes);
the raw window read from the slot's sliding ring with the family's own cell -> position mask; CSA (ratio 4, overlapping,
APE) and HCA (ratio 128) compressors writing compressed caches (`ExtraCaches`), their last window rows a per-sequence
state (`CompressorState`, F32, by position); the lightning indexer's top-k over the CSA rows (dense while every visible
row fits, `EmissionVariant`); sqrt-softplus routing with the selection bias, hash-routed layers from `ffn_gate_tid2eid`
(read at load, routes per step from `StepTokens`), clamped SwiGLU on routed and shared experts. Rewinds within the
compressors' reach (`LayerStatesKeepTruncation`) are bit-exact against a fresh prefill.

Gates and numbers: s2-report (scratch) and the PR body; the bounds adopted beyond the gates as written are §6.1's
"S2 allowances", with their evidence.

### 7.2 S3 status: `DeepSeek41RuntimeModel` (V4.1 text)

**Runtime (shared, every other family's programs unchanged, `RuntimeFamilyDigestTests`):**

| Piece | Where | What it does |
|---|---|---|
| Row replay (`RowReplay` -> `RowReplayPolicy(Layer, Keep)`, `CutReplayRows`) | `StandardDecoderModel.RowReplay.cs`, `.Graph.cs` | G9 as a runtime policy: from the family's replay layer on, a forward call's steps compute the rows of its last `Keep` positions only, after that layer's attention input ran over every row; `GraphStep.PruneToTailRows` (generalizing `PruneToLastRows`) / `KeptRowsOf`; the call is the outermost `ForwardCore`/`ForwardRefillCore` (`Slot.ReplayCallStart/End`); the skipped spans ride the slot (`Slot.ReplaySkipped`, copied with it) and a rewind whose next window reaches one is refused (`CanTruncateKVCache`, `TryTruncateKVCacheCore`); never for verify windows, media rows, position tables, captures past the replay layer, draft follows, one-row sequences; over a layer split the replay layer's stage cuts and later stages run the kept rows; TP ranks and slot-engine prompt chunks run exact prefill, said once (S4/S8) |
| `EmitStageExtra` / `TakeStageExtra` | `.Graph.cs` | a family's values of any size handed from one stage to the next beside the stream and the carry (on the host) |
| Stage-ownership guard | `GraphStep.State` | binding another stage's state throws (a stage's graph runs on its own device and would read a stale copy) |
| `ExactFloatRowProducts(weight)` | `GraphStep.MatMul(weight, x, columns)`, `EmitMoe` | a family's dense F32 weight multiplied with any columns runs a column at a time on GGML GPU backends (batched mat-vec, F32 throughout) instead of ggml-cuda's TF32 cuBLAS/MMA, Metal's and Vulkan's F16-tile matrix kernels; an F32 routed-expert stack gathers each row's experts into batched mat-vecs (every row count) |
| `GraphAttentionPrecision.ExactF32` | `GraphEmitter.FlashAttention(exactF32:)`, `ggml_ops_graph_builder.cpp` | the attention op's ip[0] = 11: on ggml_cuda TensorSharp's F32 attention (`tsg_attention_f32`, sparse with the op's `KV_MAX` past 2,048 keys) on the fused-op backend; elsewhere F32 accumulation |

**Family:** `DeepSeek41RuntimeModel : DeepSeek4RuntimeModel` (`TensorSharp.Models/Models/DeepSeek4/Runtime/DeepSeek41RuntimeModel*.cs`,
reachable through `DeepSeek41Architecture.CreateRuntimeModel`; the descriptor still builds the legacy). S2's class opened
for it (protected constructor, `HcGates`, `PoolCompressorBlocks`, `RawMask(floor)`, `RoundKey`; V4's programs are the same
ops in the same order). What V4.1 adds: delayed HC gates (a block collapses with the previous block's pre gate, layer 0 with
the streams' mean, the head with the last FFN gate; no `output_hc_*`); no per-head q norm; `QuantRound` at every legacy
call site (FP8 raw keys, MXFP4 indexer queries and keys, NVFP4 compressed rows); ratio 1/2 compressors owned by the KV
sources (ratio 2's first pair row in a per-sequence ring), every later layer of the ratio reading the source's caches; the
index sources' selection reused by the layers after them (dense while every visible row fits); the candidate filter
(`PoolMax1d` pinned at each row's position / block as the legacy, `TopK` of blocks, `TopKMask` over the block cells)
masking every later index layer's keys; the legacy's `build_top_k_mask` semantics (a pick keeps the visibility mask's
value); Engram on the layers the GGUF names (`Dsv41EngramData.HashLayer` over the sequence's token history, kept by
position in the layer's state, both table layouts; rows gathered in the graph from the quantized table, or on the host
when the tables exceed a quarter of the device; host-only tables warmed by the runtime); YOCO as the row replay (replay
layer = the first ratio-1 layer under `dsv41_yoco.h`'s conditions, keep 140 by default, `TS_DSV41_YOCO_KEEP`, the same on
every backend); rewinds within the compressors' and the history's reach. Vision router bias (`exp_probs_b_vl`) not
loaded (S7). Per-layer owned-node count for S5: each layer's raw keys add one `QuantRound`; each KV source two a sequence
(compressed + indexer rows); each selecting index source one (its queries); the candidate source one `PoolMax1d` a
selecting sequence: on the 1017 about 57 owned nodes a prompt step (each splits the graph: a Metal command buffer, a
Vulkan host round trip).

**Layer split (the smallest piece of S8 the real-weight run needed):** the delayed gate and, where a boundary falls inside
an index group, its index source's MXFP4 queries and head weights ride the stage carry (`hc + heads x (dim + 1)` floats a
row; the next stage scores its copy of the keys again, to the same selection); each later stage keeps a mirror of a KV
source's two caches (extra caches of its first reader there) and writes the rows the source wrote this step, handed on
by `EmitStageExtra` (every row, a replay's skipped positions included); a YOCO cut runs inside the replay layer's stage.
Two and five stages answer as one device bit for bit on the managed CPU (with YOCO).

**Open for S8 (must be implemented there):** ~~the **candidate filter's mask across a stage boundary**~~ (S3-6) - done in
S5 (S5-4, 4b910c61): the candidate source's pooled block scores cross in `EmitStageExtra` and a later stage keeps the same
blocks, so a layer split serves contexts past 16K tokens; TP (per-rank graphs: the replay cut, Engram rows and the index-group carry on ranks; ranks run exact
prefill today, said once); host experts with the clamp (the seam's kind 4, and S1a's refusal of owned nodes beside host
pauses); the Engram tables priced by the placement planner (today the family's rule, S3-4).

**Real weights (VM1, the 1017 UD-IQ2_XXS, ggml_cuda, runtime layer split over 4 A40s at the legacy's cuts 0-11 / 12-21 /
22-30 / 31-39, every routed expert on the GPUs, Engram tables gathered on the host; head 9d99bb25 with S4's pipelined-prompt
and emission-variant fixes):**

| comparison | runtime | legacy's own second arithmetic (2 layers' experts on the host) | verdict |
|---|---|---|---|
| paired NLL, YOCO default vs the legacy's YOCO default (20 x 4,608) | ppl 2.684037 vs 2.683904: ratio 1.00005, t 0.04 | - | PASS |
| paired NLL, exact vs the legacy's exact | ppl 2.667963 vs 2.670885: ratio 0.99891, t -1.00 | - | PASS |
| top-10 non-inferiority on the NLL tokens (noise: the legacy at ubatch 128, 5 chunks) | forced d -0.0002, top-10 d -0.003, McNemar p 0.43 | - | PASS |
| teacher-forced on the legacy server's 14 texts (2,637 tokens), YOCO | equal 5, near-tie 1, hard 8; mean abs dlp 0.034; top-1 97.9% | equal 5, near-tie 1, hard 8; 0.036; 97.95% | non-inferiority PASS (McNemar p 0.89) |
| the same, exact | equal 5, near-tie 1, hard 8; 0.035; 97.8% | the same; 0.037; 97.9% | PASS (p 0.79) |

The legacy's own arms part from each other at hard positions too as soon as any arithmetic differs (its ubatch-128 arm is the
same computation below 128 prompt tokens, so it is no noise estimate); the legacy server texts are penalised samples (S4:
top_k 40, top_p 0.9, repeat_penalty 1.1 by default), so only the paired teacher-forced comparison is valid. YOCO's default
costs perplexity on both: runtime +0.60% (t 6.0), legacy +0.49% (t 5.6) against their exact runs (D5's question).
Speed (not an S3 gate): about 100 s a 4,608-token chunk against the legacy's 71 (S5).

**Open for S4 (done in S4, §7.3):** the slot engine's prompt chunks (`TryForwardSlots`, the unified step) carry no call bounds yet, so they run
exact prefill (noted once); checkpoint files do not carry the Engram token history (in-memory copies do); the skipped
spans of a slot restored from a checkpoint file are unknown (treated as none).

### 7.3 S4 status: serving (slots, unified step, prefix cache, concurrency)

**Runtime (shared; every other family's caches, capabilities, checkpoint format and programs unchanged):**

| Piece | Where | What it does |
|---|---|---|
| Slot-engine calls of a row replay | `StandardDecoderModel.RowReplay.cs` (`BeginSlotReplayCalls`), `.Slots.cs` (`TryForwardSlots`) | each request's chunk of more than one row in a unified step is a call of the family's row replay (a step split into ring rounds or halves stays one call), as a model forward's tokens are: YOCO now runs in the engine's prompt chunks (S3 had run them exact, said once) |
| `StatesRewindByPosition` | `.Recurrent.cs`, `.PrefixCache.cs` | a family whose per-sequence states are addressed by position publishes class P with `TruncationKind.ModelDecides` and no rewind cap (it was class R, no truncation); `CanMaterialize` checks the payload's own row-replay skipped spans (`CanTruncateSlot`; it had read the active cache's); `CanRewindPrimary` answers for the primary the same way |
| Checkpoint files, format 8 | `.Checkpoints.cs`, `RecurrentState.HasHostCheckpointBytes` / `HostCheckpointBytes` / `RestoreHostCheckpointBytes` | where a slot holds a row replay's skipped spans or states with host values, the file carries both after the extra caches; a format-7 file of such a model is refused (S3's files lost the Engram history and the spans) |
| `ExtraCache.RowAlignment` | `StandardDecoderModel.cs` | an extra cache's rows in whole multiples, so a family's padded views of them do not depend on the slot's capacity |
| `RingCells(layer)` | `.SlidingRings.cs` | a family sizes a state that must reach as far back as the rings by them |
| Exact float rows for F16 / BF16 matrices | `.Graph.cs` (`ExactFloatRowProducts`, `TryFloatMatrix`, `GraphStep.MatMul`) | a family's float weight held as an F16 / BF16 matrix (not only a dense F32 one) takes each column as its own mat-vec over F32 activations on the GGML GPU backends: a row's product no longer depends on how many rows share its step (ggml-cuda rounds a BF16 product's activations to BF16 from 2 rows, runs F32 on TF32 tiles from 4); every other family's programs unchanged (the hook is DeepSeek's alone) |
| Pipelined prompts over local stages | `.PipelinedPrompt.cs` (`RunPipelinedChunks`) | each chunk's stage extra goes on to the next stage (V4.1's KV-source rows for the later stages' mirrors: the wavefronts had dropped them, so a layer split's ratio-2 layers attended stale compressed rows, 8e-2 on the fixture), and each chunk takes its row-replay plan within its call (the pipelined steps had run every row: S3's real-weight "YOCO default" runs were exact prefill for their prompts, said once in their logs); the pipelined prompt equals the stages stepped one after another bit for bit, exact and under YOCO |

**Family (`DeepSeek4RuntimeModel`, and V4.1 through it):** the compressor state rings (V4's CSA and HCA, V4.1's ratio-2 sources)
hold their window plus the raw ring's slack (768 - 128 cells), so a rewind reaches 641 positions on every layer, as the raw
ring does (window-sized rings had kept a CSA layer's rewinds within 4: S2's open issue; S6's verify can now reject any draft
block); a step reads only the window's rows before it from the ring (one `GetRows`), so the larger ring costs no graph work. The
raw keys are read in 256-cell multiples by the step's end, the compressed rows in 16-row multiples (the caches'
`RowAlignment`): a row's arithmetic no longer depends on its slot's capacity (a fresh 512-cell slot's linear cache and a presized
768-cell ring attended 512 and 768 cells; a small slot's HCA cache 4 rows where a large one read 16: 1.2e-2 apart on the managed
executor, 3.4e-3 on MLX). `StatesRewindByPosition`: the prefix cache truncates where the raw rings, the compressor rings, the
Engram history and YOCO's skipped spans allow, at any target (no lcm alignment: position-addressed rings make any rewind exact).
V4.1's Engram token history rides checkpoint files. V4.1's `EmissionVariant` says which index-source ratios select (one flag had
let a step past 1,024 positions, where the ratio-2 sources start selecting, run on the graph of a same-shaped step before it:
the managed executor's plan freed a node it then read; a replayed GGML graph would have attended the ratio-2 rows densely). Float projections: V4 declares exact rows on ggml_cuda (its F32 hyper-connection mixes and router), V4.1 on every GGML GPU backend (its F32 ones and the 1017's BF16 compressors and indexer projections), S4-11. Memory: the rings cost V4-0731 about 202 MB a slot (21 CSA x 6.6 MB + 20
HCA x 3.1 MB, F32; 12 MB with window-sized rings), V4.1-1017 about 8 MB (3 ratio-2 sources).

**Serving through the real surfaces before S10:** `eng/validation/DeepSeekRuntimeHost` runs `TensorSharp.Server.Host` / the
CLI with the internal seam `DeepSeek4Architecture.DescriptorBuildsTheRuntimeFamily` set (both descriptors build the runtime
families; a `--draft-model` is refused through it). No option, switch or environment variable reaches the seam; S10 deletes it
and the tool.

**Mac gates** (`DeepSeekRuntimeServingTests`, synthetic fixtures, both families; cpu + metal pins: managed, ggml_cpu,
ggml_metal, MLX):

| Gate | Result |
|---|---|
| content independence: a batched row beside other requests == beside copies of itself (8, 4, 2 a step; prompts past every sparse budget, 12 decode steps) | bit for bit on managed and ggml_cpu (both families); MLX: decode batched bit for bit on V4.1; V4's hash-routed layer and prompt steps past 16 rows take MLX's host-routed expert products (per-expert runs whose shapes follow the companions' routes): 6-7e-4 (V4), prompts batched 3.9-7.7e-3 (V4.1), within MLX's 2.7e-2 |
| batched == alone (the first request with 2, 4, 8 a step vs alone) | Q8_0: bit-equal on managed and ggml_cpu; F32 managed 1.4e-6 (V4) / 1.6e-6 (V4.1), bound 1e-4 |
| caches grown mid-sequence (primary from 256 cells, a slot reserved for 1 token) vs presized | bit for bit on managed, ggml_cpu, MLX (both families, 35 forwards past the rings' lap) |
| concurrent requests through the engine vs sequential (C = 2, 4, 8; prompts 37-700 tokens in 256-row chunks) | managed C=4 4/4 identical (both); ggml_cpu V4 2/2, 4/4, 7/8 (one near-tie, gap 5e-3); V4.1 (YOCO) 2/2, 3/4, 4/8 (near-ties, gaps 1.7e-3-1.8e-2); MLX V4 4/4, V4.1 2/4 (near-ties 9.8e-4, 5.6e-3); near-tie bound 5.6e-2 relative |
| rewinds as far as the rings (900 -> 401 and -> 400, a 16-row block rejected) == fresh prefill of the same calls | bit for bit on managed (v4, v41, both F32) and ggml_cpu; 645 back refused |
| YOCO in the slot engine's chunks == YOCO in the model's calls (the long prompt in one call and in 37 / 300 / rest) | bit for bit (managed, ggml_cpu); the replay layers cut in the slot steps; a rewind into the skipped rows refused (the prefix cache's `CanMaterialize` too) |
| checkpoints past the rings' lap (900 positions; clones, device copies, pooled slots, files) | continue bit for bit (managed, ggml_cpu, MLX; V4.1 exact and YOCO); a V4.1 file (format 8) restores the Engram history (the next rows equal the in-memory clone's) and the skipped spans (rewinds into them refused); format 7 refused |
| multi-turn reuse through the engine (4 turns + identical resend) | plain: every turn reuses the previous turn whole; thinking (the answer re-rendered without reasoning, the closing tag in place of the prompt's last token): every turn reuses the previous prompt but its last token (legacy V4: 0); a 700-token reasoning reply (past the rings' reach) still reuses its prompt from the prompt-end checkpoint; identical resend all but one; every reply a cold run's up to a near-tie |
| S2/S3 frozen goldens after the changes | same verdicts on cpu, ggml_cpu, ggml_metal, MLX (the K-extent change moved ggml_cpu V4 decode from 9.8e-3 to 9e-8 median, others within noise) |
| over two stages (managed): content independence, YOCO in slot chunks, engine C=4 | bit for bit; 4/4 both families |
| the pipelined prompt over two stages == the stages step by step (1,025 tokens, 256-row steps) | bit for bit, exact and YOCO (4 cut steps each) |
| each ratio's selection boundary (1,537-token prompt in 512-row rounds; decode past a 1,025-token prompt) vs other chunkings | managed 3e-7 / 0, ggml_cpu 0 (F32 fixture); no failure |

**Full suites** (Bench excluded) at 13aa34cb: cpu pin 14,832 passed / 0 failed / 1,314 skipped; metal pin 14,780 / 1 / 1,353 - the
one failure this stage's own new bound (`SelectionBoundariesOfEachRatioRunTheirOwnGraphs` on ggml_metal, 7.0e-3 against a fixed
5e-3, the lane's own F32 chunking spread), fixed in the test (6bb6961f; that class passes on both pins). `RuntimeFamilyDigestTests`
unchanged.

**VM real weights** (VM2, 4x A40, ggml_cuda `--layer-split 4`, the real server through `DeepSeekRuntimeHost` at 13aa34cb; the
driver and the conversations are S0's: `multiturn-reuse.py --surface openai`, 5 turns, 1,024 tokens a reply, the same nonces;
legacy numbers from S0's server runs on the same lane):

| | V4-0731 UD-Q2_K_XL | V4.1-1017 UD-IQ2_XXS |
|---|---|---|
| thinking on, reused per turn (runtime / legacy) | 0, 576, 1,058, 1,827, 2,357 / 0, 0, 0, 0, 0 | 0, 602, 850, 1,215, 1,423 / 0, 0, 840, 1,216, 1,410 |
| identical resend of turn 5 (x2) | 2,776 of 2,777, both texts equal / 0 of 3,308 | 1,599 of 1,600, equal / 1,574 of 1,577 |
| thinking off, reused per turn | 0, 767, 944, 1,312, 1,538 / 0, 774, 956, 1,342, 1,551 (the whole previous turn both) | 0, 820, 1,005, 1,390, 1,633 / 0, 0, 0, 1,393, 1,638 (legacy's retention budget refused turns 2-3) |
| identical resend (off) | 1,547 of 1,548, equal | 1,642 of 1,643 (legacy 1,646 of 1,648), equal |
| 14 prompts sent twice, each a fresh conversation | 14/14 identical | 14/14 identical |

Every thinking turn reuses the previous prompt but its last token (the template's closing tag replaces it) - the prompt-end
checkpoint rewound by one - where the legacy V4 reused nothing and the legacy V4.1 nothing on turn 2. A fresh server replays turn 1 (no
reuse) identically.

**Greedy equality on real weights (plain greedy requests; first partings classified by teacher forcing the reference on the
runtime: near-tie <= 0.05 nat, S4-7).** f80b2c7b (S4-11) took out the precision-class changes (F32 on TF32 tiles, BF16
activations); what remains is that ggml-cuda's quantized products pick their kernel and reduction by the step's column count
(MMVQ, few-row MMQ past Q5_K 3 / Q6_K 4 / Q8_0 5 columns, MMQ's tiling), and the 1017's FP4 indexer keys / FP8 caches and the
top-k selections turn their last-bit differences into whole bins. Every arm below changes a request's step shapes:

| arm (tree f80b2c7b unless said) | V4.1-1017 | V4-0731 |
|---|---|---|
| concurrent vs sequential, C = 2 / 3 | 0/2, 0/3 equal; first partings 0.84-1.34 nat (5 HARD) | - |
| concurrent vs sequential, C = 4 / 8 | 0/4, 0/8; 1 at 0.135 nat, 11 HARD (0.26-2.47) | 0/4, 0/8; 12 HARD (0.30-1.28), partings at characters 1-30 |
| the same, tree 13aa34cb (before S4-11) | 0/4, 0/8; 3 NEAR-TIE, 1 at 0.078, 8 HARD (0.21-1.23) | - |
| the legacy's own arm (context, S4-7) | 0/4, 0/8 (partings at characters 2-403; several where the runtime's part: 2, 76, 201, 395) | 0/4, 0/8 (partings at characters 8-189; several where the runtime's part: 8, 15, 16) |
| reused turn vs a fresh server, YOCO off (S4-8's gate) | turn 1 equal both modes; turns 2-5 part: 1 NEAR-TIE (0.034), 2 at 0.10 / 0.17, 2 HARD (0.30, 1.13), 3 where the reused run's token is not the fresh argmax (0.09, 0.47, 0.91) | thinking on: turns 1-3 equal, 4-5 part; off: turn 1 equal, 2-5 part (1 not the fresh argmax by 0.38, 2 HARD 0.33 / 0.35, 1 at 0.065; thinking-on cases void: the classifier's V4 rendering) |
| reused turn vs a fresh server, YOCO on (context, S4-8) | runtime: turn 1 equal; turns 2-5 (all reused) part in both modes (content characters 21-435). The legacy's own (its S0 conversations on a fresh legacy server): the turns it had not reused equal (on 1-2, off 1-3), every turn it reused parts (on 3-5, off 4-5) | - |

Synthetic (ggml_cuda, f80b2c7b): a batched row beside other requests == beside copies of itself, bit for bit (V4, V4.1, host
Engram); batched vs alone bit for bit at 2 and 4 requests a step for V4 (2.2e-2 before S4-11), V4.1 and V4.1 with BF16 sparse
weights, 2e-2 at 8 (V4.1's Q8_0 products past 5 columns). The step shapes a server builds besides lockstep batches (`ARowBesideAPromptChunkOrInShortBatchedPromptsAnswersAsAlone`, ggml_cuda):
a decoding request whose step also runs another request's 300-row prompt chunk is 1.4e-2 .. 2.3e-2 from alone at every later
step (V4, V4.1, V4.1 BF16; ggml_metal 1.2e-3 .. 4.8e-3; ggml_cpu bit for bit); V4.1's 40-token prompts batched 2 a step are
9.7e-3 from alone at the prompt step already (V4's bit for bit); content independence over two CUDA stages is bit for bit. So S4-7's gate fails on real weights for a reason
outside S4's scope (coordinator S4-Q5 case 3: no kernels in S4): a batch-invariant quantized product (fixed per-row reduction at
any column count, weights read once per tile) is S5's; the runtime's rows are content-independent and S4-11 holds the
precision class. Cost of S4-11 (ABBA on ggml_cuda `--layer-split 4`, servers on 13aa34cb / f80b2c7b in the order
old, new, new, old; prefill the median of 4 fresh prompts a size, decode the aggregate tokens/s of 3 rounds of 256 tokens):

| | prefill 2k | prefill 8k | decode C = 4 | decode C = 8 |
|---|---|---|---|---|
| V4.1-1017 new / old | 0.964 | 0.979 | 1.000 | 0.999 |
| V4-0731 new / old | 0.973 | 0.925 | 1.004 | 0.994 |

Prefill is outside the x0.98 band on both (the per-row mat-vecs re-read V4.1's BF16 indexer and compressor matrices, V4's F32 router
and hyper-connection mixes, once a prompt row), decode within: per S4-Q5 item 2 no kernel in S4; S5's first item is a
TensorSharp-owned batch-invariant float-weight x F32-activation product (fixed per-row reduction order at any row count, weights
read once per tile) to replace S4-11's mat-vecs.

### 7.4 S7 status: V4.1 vision (`DeepSeek41VisionTower`, `DeepSeek41RuntimeModel.Multimodal.cs`)

**Oracle first (Mac):** the `v41v` fixture (the v41 values with the released 129,280-id vocabulary: the image placeholder at
129264, zero embedding and output rows past id 256 so every output keeps the 256 text logits; `exp_probs_b_vl`; the Engram
token map folded onto 256 ids, since the hash multipliers must not overflow 64 bits) and `Dsv41VisionFixture`'s small tower
(2 blocks of 64, 4 heads, SwiGLU 96, 4 x 4 patches, 2 x 2 merge into rows of 256) in three companions: TensorSharp's
`deepseek41_vision` in F32 and in BF16, and llama.cpp's `clip`/`deepseek41v` mmproj (BF16 matrices, F32 patch kernel and
vectors). Nine `v41v/*` cases frozen exact and `@yoco` on `ggml_cpu`, `ggml_metal` (M5 Pro) and `ggml_cuda` (A40), byte for
byte in a second process: the three towers' span rows, and image answers (a span inside a prompt + decode through each
companion, greedy, spans after a 200-token call and in later calls, a rewind before a span). The legacy runs vision on those
three lanes only; **legacy defects (D13):** `LoadVisionEncoder` names the Metal backend "Metal", which no ggml registry
matches ("MTL"), so it fails on `ggml_metal` (the freeze attaches the legacy encoder under the registry's name there); on
`ggml_vulkan` the encoder asks for F32 operands (`ggml_prec_set_src`), which ggml-vulkan's `supports_op` refuses ("backend
does not support MUL_MAT"), so the legacy has no Vulkan vision at all: the runtime's `ggml_vulkan` vision lane is a new lane.

**Runtime (shared, every other family's programs unchanged):**

| Piece | Where | What it does |
|---|---|---|
| `Cast` to `GraphFormat.BF16`, `NetworkBuilder.RoundBf16` | `TensorGraphExecutor`, CUDA/MLX executors, `NetworkBuilder.Layers.cs` | BF16 activation rounding: GGML `ggml_cast` (as the legacy), the tensor executors F32-held values rounded to nearest-even (host, `ts_ltx25_round_bf16`, an MLX kernel); bit for bit on every executor (ggml-metal flushes F32 subnormals, as the legacy's casts did) |
| `MulMat` ip[2] `SrcPrecision` | `graph-ops.json` (regenerated), `ggml_ops_graph_builder.cpp` | `ggml_prec_set_src` on src[1]: `GGML_PREC_F32` keeps ggml-metal on its F32 matrix kernels (the legacy encoder's `precise`); on ggml_cuda, whose ggml refuses it on Ampere+, the builder lowers it to TensorSharp's exact F32 product (`tsg_matmul_require_f32` on the fused-op backend, the legacy's `precise_matmul`); ggml-vulkan refuses it |
| graphs with exact F32 products are not captured | `ggml_ops_graph_builder.cpp` | the exact product's cuBLAS scratch grows on demand, which a CUDA stream capture cannot do: such a graph, and one whose exact attention (6c424ded) runs as tiled SGEMM past 8 queries, runs on the fused-op backend uncaptured (the latter had aborted V4.1 image prompts on the A40) |
| `EmitSelectionBias` | `.Graph.cs` | a family's per-row selection bias [E, rows] (the routing regions' input documents the shape) |
| media in a streamed step's kind | `.Graph.cs` | a step whose family reads its media rows never shares a stream template with a text step |
| a media call replays nothing | `.RowReplay.cs` | YOCO off for a forward call carrying media (its windows would read rows a cut step skipped; the legacy's visual-call rule) |

**Family:** the tower is one `NetworkGraph` program on the model's executor (patch linear; blocks with RMS 1e-6, `wqkv`, the
2-D rotary from the legacy's host tables bit for bit, attention as F32 products in query pieces under a 1 GiB score budget
instead of the legacy's whole [n, n, heads] matrix, `wo`, SwiGLU; final norm; the channel-major merge; aligner), BF16
rounding where the patch weight is BF16, the legacy's precision requests on GGML (on ggml_cuda its exact F32 products), and on
the executors whose F32 products round their operands (MLX on M5 to TF32, ggml-vulkan to F16) the attention probabilities
split hi + lo into the values' product. Both companion formats
load with the legacy's checks and wording; each routed layer's text and visual biases form one [E, 2] weight that image rows
gather by row type. Image rows (the media queue's rows, delimiters included) take no Engram (gate 0, history -1). Video is
frames as images through the injector; audio stays refused.

**Gates (Mac):** tower rows - `ggml_metal` every row bit-exact against its legacy (all three companions), `ggml_cpu` F32 tower
bit-exact and BF16 towers 38/39 rows (summed 1 - cos 6.8e-6; TensorSharp's ARM64 BF16 product), managed (new lane, against
legacy `ggml_cpu`) cos 1 - 5e-12 / 38 of 39 rows, MLX (new lane) worst cos 0.9999966 / summed 9.8e-5 (bound 1.244e-4 = 1.25 x
the legacy lanes' 9.95e-5). Image answers within the Q8_0 rules at the lane's spread on every lane (Metal medians 1-2.7e-3,
CPU lanes 1.4-2.6e-2, the S3 text decoder's own distance from legacy). The runtime's own rules: an image call under YOCO equals
YOCO off bit for bit; rewinds into, at and past a span equal a fresh prefill bit for bit; a follow-up past an image equals a
cold prefill; the engine's prefix cache reuses past an image (82 of 82 tokens) and not past another one (40, the text before
the span), streams equal to a cold engine's; video frames through the injector equal the tower's rows; the visual bias reaches
image rows only; mismatched companions refuse; image cases on a layer split (2 and 5 stages, the real-weight run's placement)
answer as one device bit for bit.

**Gates (A40 VMs, ggml bb877c0c, CUDA 13.2):** `ggml_cuda` against its frozen legacy (exact and `@yoco`): all three towers 39
of 39 rows bit-exact; image answers medians 1.0-1.45e-2 at the lane's V4.1 spread 2.8e-2. New lanes against legacy
`ggml_cpu`: direct `cuda` towers cos 1 - 2e-12 / summed 3.1e-4 (bound 3.83e-4 = 1.25x the legacy lanes' widest,
ggml_cpu~ggml_cuda), answers medians 1.85-2.37e-2 (bound 2.7e-2); `ggml_vulkan` (with the split) F32 tower worst cos
0.9999996, BF16 towers 1.7e-4, answers 1.87-2.42e-2; managed on x86 as on the Mac; `RoundBf16` bit-exact on every executor.

**Real weights (the 1017's `mmproj-BF16`, the six server images, `eng/Dsv41VisionProbe`, ABBA):** the runtime's span rows
are bit-equal to the legacy encoder's on every row of all six images (184 to 1,010 rows) on `ggml_metal` (M5 Pro) and on
`ggml_cuda` (A40). Two legacy details made that: its table loop takes `std::cos` and `std::sin` of one angle, which clang pairs
into one `sincosf` (Apple's `__sincosf_stret` parts from `cosf`/`sinf` in about 1% of the entries; glibc's does not), so the
tables come from `MathF.SinCos`; and on CUDA its F32 products are cuBLAS at full F32, which the builder's lowering now runs too
(ggml's TF32 attention had put a shapes image 1.28x the legacy lanes' widest spread away). Encode time against the legacy:
ggml_cuda 0.92x on the four small images, 0.96x / 0.99x on the banner / chart (1 GiB pieces; 256 MiB pieces cost 1.14x /
1.19x); ggml_metal 0.97-0.99x small, 0.96x / 1.03x. The legacy runs out of device memory on the chart in the layer-split
server (its 4.9 GB score matrix); the runtime's pieces do not. Lanes that cannot be equal, against the legacy lanes' widest
pairwise spread on the same image (legacy CPU, Metal and CUDA: 1.9e-2..2.8e-1): `ggml_cpu` (TensorSharp's ARM64 BF16
product) 0.3-0.9x; MLX (split) 0.7-0.9x, 0.72-0.76x the legacy Metal encoder's time on the small images and 1.36x / 1.45x on
the banner / chart (the split's second product); `ggml_vulkan` (split; the legacy cannot run there) 0.5-0.8x.

**Real-weight image answers** (the 1017 UD-IQ2_XXS + `mmproj-BF16`, `ggml_cuda --layer-split 4`, the real server on both arms,
greedy: top_k 1, top_p 1, repeat penalty 1; the runtime through S4's DeepSeekRuntimeHost seam; six images x 2): the runtime's
answers equal the legacy's text for text on all ten requests the legacy answers ("7319", "Red", "OCEAN", "There are 3 green
squares in this image.", "TensorSharp"; the same prompt token counts), and it also answers the 1900x1100 chart, where the
legacy server fails both times (cudaMalloc of its 4.9 GB score matrix on device 0). Agreement 10/10 where both answer, 12/12
answered against the legacy's 10/12. The tower reserves 4.0 GB on stage 0's device (0.9 GB of weights, 3.1 GB of compute).

**Open after S7:** MLX encodes the two large images at 1.36x / 1.45x the legacy Metal encoder's time (the split's second
product; `ggml_metal` is bit-exact at 0.96-1.03x on the same Mac); Vulkan's split costs 1.3-1.7x its plain product (no legacy
time exists there); S4's prefix checkpoint files do not carry the Engram n-gram history, so whether a prefix restored from
one keeps an image span's -1 rows is S4's to check (in-memory reuse past an image is tested here); `eng/Dsv41VisionProbe`'s
legacy-encoder modes go with the legacy (S11).

### 7.5 S5 status: CUDA and performance (in progress)

**Runtime and family changes:**

| Piece | Where | What it does |
|---|---|---|
| Decode steps advance | `DeepSeek4RuntimeModel.Advance.cs`, refills at every family input (`.Attention.cs`, `DeepSeek41RuntimeModel*.cs`), `StandardDecoderModel.StageExtraOfRun` | DeepSeek declares `DecodeStepsAdvance`: a decode step runs as the kept step of its shape a position on (no emission, signature or build). Every family input of a step of few rows follows its sequences' positions (`Follow`/`FollowF16`/`FollowF32`/`FollowRows`/`Stays` over `RefillOnAdvance`); where a trace would make another graph (another raw extent or compressed-row bucket, a selection or V4.1's candidate filter turning on, the first compressed row becoming visible: the inputs' lengths and `AdvanceKey`) the step is traced. A one-row step pools one compressor block at every position (the window ending at its row, into its block's cache row, which no row sees before the boundary step writes it again) and the ring read is a whole window, so the steps between boundaries share a graph; V4.1 over a layer split refills its mirrors from the run's stage extra (`StageExtraOfRun`). Advanced == traced bit for bit (`DeepSeekRuntimeDecodeAdvanceTests`, managed, ggml_cpu, ggml_metal; one, two and three stages; eight sequences at their own positions) |
| `GraphProductPrecision.ExactRows` | `GraphProgram.cs`, `GraphStep.MatMul`, `ggml_ops_graph_builder.cpp` (`exact_rows_product`), `ggml_ops_dsv4_fused.{h,cu}`, `ggml_ops_dsv4_fused_cpu.cpp` | S4-11's exact float rows on ggml_cuda through a TensorSharp-owned node (`TSG_GRAPH_ROWS_PRODUCT`, the fused-op backend): every output reduced in one order fixed by K (2,048-input parts; lane l of 32 sums its input pairs 2l, 2l+1, 2l+64, ... with fmaf; a shuffle-down tree; the parts in order) at any column count, decode rows included; a tile of up to 32 columns reads each weight once (up to 4 columns: a warp a row and part, no tile). F32, F16 and BF16 weights; the CPU reference is the same order. The other GGML backends keep the per-column form (unchanged) |
| Compressed rows in 256-row multiples on ggml_cuda | `DeepSeek4RuntimeModel.Attention.cs` (`CompressedRowAlignment`) | the keys [raw cells \| compressed rows] are a whole number of ggml-cuda's flash-attention strides, so V4 takes ggml's D=512 flash attention (as the legacy's power-of-two buckets did) instead of the explicit F32 product, and a decode graph changes every 256 compressed rows instead of 16. Elsewhere 16 (the Mac lanes' numbers unchanged) |
| V4's selecting layers bound their keys on ggml_cuda | same | `KV_MAX` = window + top-k on a selecting CSA layer: ggml's sparse flash attention attends a decode row's finite keys only, from 4,096 keys (the legacy's decode gathered [raw \| top-k] rows) |
| V4.1's candidate filter across stages | `DeepSeek41RuntimeModel.Stages.cs` (`CandidateRecords`, `CarriedCandidateMask`), `.Attention.cs` | the candidate source's pooled block scores reach the later stages in the stage extra; a layer split serves contexts past 16,384 compressed rows (S3 refused them, S3-6) |
| Wide multi-row TopK on ggml_cuda | `ggml_ops_dsv4_fused.{h,cu}` (`TSG_GRAPH_TOP_K`), `ggml_ops_graph_builder.cpp` (OP_TOP_K) | rows of more than 1,024 columns, more than one row: TensorSharp's radix-select top-k (stable descending, ties to the lower column; no host round trip) instead of ggml's argsort, whose CUB segmented sort reads a count back mid-graph: a pipelined prompt's stages had run one after another behind it (nsys, 4K V4.1 on four A40s). Reached by DeepSeek's indexer selections and Qwen4Exp's QSA block selection over prompt chunks, the draft and DFlash candidate top-k over the vocabulary, DiffusionGemma's top-k sampling; not by MoE routers (<= 512 experts), greedy heads or k = 1 past 4,096 columns |
| Stage hand-off on the devices for the GGML executor | `GgmlGraphExecutor` (`IGraphStageHandoff`, `IGraphStageOutputs`), `GgmlHandedRows.cs`, `ggml_ops_graph_builder.cpp` (`TSGgml_GraphKeepOutputs` / `HandOff` / `DeviceRows*`), `ggml_ops_dsv4_fused.cu` (links) | a layer split's rows, carry and (V4.1) stage extra stay on the stage's device and cross through one reused page-locked buffer a pair (events, no host wait; never peer to peer: S5-10); a stage that hands the host nothing returns with its work queued, so the host launches the next stage's graph while this one runs (nsys: ~1.4 ms of host launch a stage had followed each stage's download). Every GGML layer-split family takes it |
| V4.1's stage extra on the devices | `DeepSeek41RuntimeModel.Stages.cs` (`ExtraGroup`, `TakeStageExtraOnDevice`), `StandardDecoderModel` (`StageExtraOnDevice`, `GraphStep.StageExtraLayout`) | the extra is the third handed output; the family's layout groups (rows refreshed by the emitter's header refill on an advance) let the next stage write its mirrors and read the candidate scores from the device copy |
| V4.1 decode gather on ggml_cuda | `DeepSeek41RuntimeModel.Attention.cs` (`GathersDecodeKeys`) | a decode row past top-k attends [raw cells | its selection's rows gathered] (the legacy's KGATHER) instead of every compressed row under the mask: the keys a step copies stop growing with the context |
| ExactRows kernels, faster | `ggml_ops_dsv4_fused.cu` | decode columns: a lane's pair one load, four rows a block; prompt columns: a pair-tiled kernel (float2 shared tile, four rows a warp): the same reduction order, so the same values |
| Pipelined stages submitted from a thread a device | `ggml_ops_graph_builder.cpp` (`TSGgml_GraphRunRanked`) | a wavefront's stage graphs (one segment each, nothing summed between devices) on ggml_cuda: one host thread had waited in `cudaLaunchKernel` on a full launch queue while the next stage's device sat idle (nsys, 4K V4.1 over four A40s: 2.75 s of launches); tensor-parallel runs keep one thread |
| Stage hand-off without host waits | `ggml_ops_dsv4_fused.cu`, `ggml_ops_graph_builder.cpp` | a kept-output graph's next run waits on an upload event instead of synchronizing its stream (which waits on the stage before); released rows buffers pooled (a cudaFree synchronized the device); the page-locked staging buffer doubles when it grows |
| Rotary tails and compressor halves as views | `DeepSeek4RuntimeModel.Attention.cs` (`RotateTail`, `InverseRotateTail`, `PoolCompressorBlocks`) | the rotated and plain parts read as strided views (the legacy's reading), not copied out first: two copy kernels a rotation (with 64 heads the whole query) and four a compressor block fewer; the same values |
| Hyper-connection gates in one chain | `DeepSeek4RuntimeModel.cs` (`HcGates`) | pre and post logits scaled by a column's scale, biased and passed through one sigmoid together: 5 kernels a site instead of 8; the same products, so the same values |
| Clamped SwiGLU as ggml's `swiglu_clamp` on ggml_cuda | `ggml_ops_graph_builder.cpp` (OP_SWIGLU_SPLIT) | two Clamps then SwigluSplit lower to `ggml_swiglu_clamp` (the same fminf/fmaxf and silu), which ggml-cuda fuses with the gate and up products (one mat-vec for both in decode); other backends keep the three ops |
| Route weights first on ggml_cuda | `DeepSeek4RuntimeModel.cs` (`EmitRouter`, `GgmlCudaBackendFusions`) | the route weights' chain enters the graph before the experts, so ggml-cuda's top-k MoE kernel (sqrt-softplus, bias, top-k, normalization, scale in one launch) matches it; not for a step whose rows rank with their own biases (V4.1 image rows) |
| Grouped output LoRA as one batched product on ggml_cuda | `DeepSeek4RuntimeModel.cs` (`SplitGroupedOutput`), `.Attention.cs` (`EmitAttentionOutput`), `ggml_ops_graph_builder.cpp` (row-invariant split of batched weight leaves) | without tensor parallelism the LoRA stays one weight [group dim, rank x groups] (an external view with its true row count) and runs as the legacy's single batched product over the groups: 280 of a decode step's 723 mat-vecs and 280 of its joins went |
| Optimizer dependencies past the graph's end kept to the end | `ggml_ops_graph_optimize.cpp` | ggml-cuda's top-k MoE fusion keeps its chain's inputs until the node after the chain; a chain that closes a graph named nodes[n_nodes] and the step failed (S9: V4.1 32K on ggml_cuda ls4). The slot is cleared; a target outside the graph keeps its tensors to the end, said once. Test `RoutingChainClosingABackendFusionsProgramRuns` |
| V4.1's indexer keys F16 on ggml_cuda | `DeepSeek41RuntimeModel.Attention.cs` (`Selection`) | an F16 cache's keys go to ggml-cuda's tensor-core lightning indexer as they are (the legacy's kernel); widened to F32 they took the vector kernel (5x over a prompt) |
| 512-row pipelined chunks on ggml_cuda | `DeepSeek4RuntimeModel.cs` (`PipelinedPromptChunkRows`) | a chunk's routed experts spread over 384 experts: at 256 rows a 4K prompt ran twice the legacy's MMQ products |
| ExactRows decode parts preloaded | `ggml_ops_dsv4_fused.cu` | a whole part's 32 weight pairs a lane in flight before its chain (same order); 2 to 16 parts in one launch |
| Queued device work ordered before the next upload on ggml_cuda (shared: every GGML layer-split family) | `ggml_ops_dsv4_fused.cu` (`tsg_cuda_oneshot_mark` / `tsg_cuda_oneshot_wait`), `ggml_ops_graph_builder.cpp` (`TSGgml_GraphRun`, `TSGgml_GraphRunRanked`, `TSGgml_GraphHandOff`), `ggml_ops_core.cpp` (`alloc_graph_in_gallocr_slot`) | one-shot graphs share their device's reused compute memory and upload their inputs with `ggml_backend_tensor_set`, which goes through a stream the device's queued work is not ordered with. A kept-output stage that returned with its work queued (every family's stages since 13f58ade, V4.1's since ceec5b45 moved its stage extra to the devices) or a hand-off copy still reading its kept output could have its memory overwritten by the next one-shot graph's inputs: V4.1's garbage short answers on real weights, Qwen 3.5's DFlash2 NaN over two stages. Such work now marks its device, and the next user of that memory waits for it before uploading (graph runs, ranked runs, and the per-op, fused-FFN and fused-DFlash paths through the allocator); a replaying graph's next run waits for a hand-off copy out of it as for its own end. Test `GgmlOneShotOrderingTests`: a 256-product chain queued, its kept output handed off, a NaN input over the same memory at once; the handed rows exact |

**Asynchronous paths on ggml_cuda and what orders each** (audit after the one-shot ordering fix; the device's work runs on one
stream a device, host uploads through `ggml_backend_tensor_set` on another, so every host write into memory queued work may
still use needs an explicit wait):

| Path | Work left queued | Ordering that protects it |
|---|---|---|
| Kept outputs (a stage that hands the host nothing returns at once, 13f58ade) | the stage graph, its kept output in its memory | its own next run: the graph's upload fence (an event after its compute; for a replaying graph re-recorded after a hand-off of its output). Another one-shot graph on the device: the device's one-shot event, waited before uploading (run, ranked run, the reused allocator). Later device work: the stream's order. The host: a kept output has no host values (`GgmlKeptOutputStorage` throws). Ranked runs (pipelined wavefronts) never return queued: `tp_execute_plans` synchronizes every rank. The overlap-steps return (`TSGgml_GraphOverlapSteps`) marks the host-read gate, drained before the next run, allocation or host read |
| Hand-off copies (`tsg_cuda_rows_hand_off`) | a copy out of the kept output (same device, peer, or through the link's page-locked buffer) | the source stream records `produced` after the graph; the target stream waits for it, copies, records `consumed` and the rows' `written`; the source stream waits for `consumed`, so the source's later compute cannot overwrite the rows or the staging buffer first. Host uploads into the source's memory: the one-shot event (one-shot graph) or the graph's fence (replaying graph), both recorded behind that wait. The next stage binds the rows on its own stream behind `written` (`tsg_cuda_rows_bind`, then `read`) |
| Deferred frees (`tsg_cuda_rows_free`) | copies into the rows (`written`) and out of them (`read`, the latest bind's; binds share the target stream, so the latest ends last) | destroyed only when both events have completed (queried, never waited); otherwise parked and swept at the next hand-off or release. A host read (`EnsureHostReadable`) waits for `written`, then copies synchronously |
| Pooled rows buffers (2d3696a0) | none in a pooled buffer | a buffer enters the pool only from a destroyed rows object (both events complete); reuse writes on the target stream; an evicted buffer (16 a device, the smallest goes) is freed with `cudaFree`, which synchronizes the device |
| Stage threads of a ranked run (2b878051) | none after the call | uploads and the one-shot waits run on the calling thread before the threads start; each thread runs one device's single-segment plan (its own rank's backend, allocator slot and ggml-cuda context), which ends synchronizing that device and reading its host results; the threads are joined and their errors collected (dc097e8c) before the call returns |
| A link's creation (the process's first hand-off of a pair) | the stage the hand-off follows | nothing toggles device state under it any more: the peer self-test that enabled and disabled peer access with that stage in flight corrupted its results on the A40 VMs (S5-10); the link now only makes its two events and staging |
| Page-locked staging growth | the link's last copies through the old buffer | before the old buffer is freed the host waits for the link's `consumed` (the copy out of it; the copy into it precedes it on the event chain), and `cudaFreeHost` synchronizes too; the new size at least doubles (the old size read before it is cleared) |
| A replaying graph's staged inputs (pinned block) | the block's copy, queued on the graph's stream | rewritten only after the graph's fence (its last run's end, or a later hand-off copy out of it) |
| Device-operation IO buffers (`device_io`, served regions) | operands written and read by device operations | the graph's stream only (no host upload into them) |

**Exact F32 on ggml_cuda, one table** (the three mechanisms after the S4/S7 merge; one lowering point each, kept apart because
their bit targets differ):

| Request | Who asks | Lowering on ggml_cuda | Bits held to | CUDA-graph capture |
|---|---|---|---|---|
| `GraphAttentionPrecision.ExactF32` (S3-7) | V4.1's attention | `try_exact_f32_attention`: split-key online softmax up to 8 queries, the compacted sparse kernel where a row's finite keys are bounded, else tiled F32 SGEMM | the legacy V4.1 engine's kernels | yes up to 8 queries; a tiled (SGEMM) one is never captured (d022df3d) |
| `GraphProductPrecision.ExactRows` (S4-11 -> S5-2) | `ExactFloatRowProducts` weights: V4 on ggml_cuda, V4.1 everywhere | `exact_rows_product`: `TSG_GRAPH_ROWS_PRODUCT`, one order fixed by K at any column count | row invariance: a row's value whatever rows run beside it (S4's content independence) | yes (plain launches into the node's own memory) |
| `MulMat` operand precision F32 (S7-2/S7-7) | the V4.1 vision tower | `weight_product` -> `tsg_matmul_require_f32` (cuBLAS at full F32) | the legacy encoder's `precise_matmul`, bit for bit | never (its cuBLAS scratch grows on demand) |

They cannot share one kernel without moving a frozen target: cuBLAS's order follows the column count (no row invariance), and
the row-invariant order is not `precise_matmul`'s (the vision goldens are bit-equal to the legacy encoder). The other GGML
GPU backends keep S4-11's per-column mat-vec form for `ExactRows`.

Measurements, before/after per lane, memory and quality: §6.2/§6.3 tables in the S5 report (scratch `dsv4/s5-report.md`),
summarised here when the stage closes.

### 7.6 S6 status: DSpark on the runtime (the shared block drafter's family-block backbone)

**Runtime (shared; a family without a family-block drafter runs the programs it ran, `RuntimeFamilyDigestTests`):**

| Piece | Where | What it does |
|---|---|---|
| Family-block backbone | `StandardDecoderModel.FamilyBlockDraft.cs`, `DFlashConfig.FromFamilyDrafter` / `FamilyShape` | G10's one implementation: a DSpark drafter whose stages are the target family's own blocks. V4.1's two layouts (`deepseek41-dspark`, its stages spelled `mtp.*` or `dspark.*`, and the 1017's llama.cpp `dflash` export, whose noise token and Markov rank come from the target's `{arch}.dspark.*` record) are parsed against the family's shape and refused, naming why, where they do not fit; V4's `deepseek4-dspark` left with V4 (a V4.1 target refuses it by name). The stages load through the trunk's loader as layers past the stack (`blk.{NumLayers + s}`), the heads under `dflash.`. Context rows: `fc` (`main_proj`) and `enc.output_norm` (`main_norm`) as DFlash's, then each stage's ring key from the family. The block: the family's stream input, each stage as the family's layer (block input / output, projections and rotary, attention over the window before the anchor plus the whole block, non-causal, the shared MoE at the drafter's expert counts), the family's head collapse, the drafter's norm, the shared Markov head and the confidence projection (`conf_proj` over [pre-norm row; w1[prev]]) |
| Family hooks | `FamilyDrafterShape`, `PrepareFamilyDrafterWeights`, `EmitCaptureRow`, `EmitFamilyDraftKey`, `EmitFamilyDraftAttention`, `EmitFamilyDraftHeadInput`, `CapturesFollowLayerPrologue` | what a family declares; nothing DeepSeek-named in the shared code |
| Verify over position-addressed states | `.Recurrent.cs` (`VerifyKeepsStateWindows`), `.RowReplay.cs` | states rewound by position (DeepSeek's compressor rings, the Engram history) take no verify snapshots (they had refused); a speculating request's prompt chunk is a row-replay call (V4.1's YOCO runs as the legacy's speculative forward did); a verify is never cut; a cut step's follow writes the kept rows |
| Placement (Qwen 3.5 too) | `.FamilyBlockDraft.cs`, `.Placement.cs`, `ModelBase.LayerSplit.cs` | the drafter, its rings and heads on the head's stage of a whole-layer split (its follow tapped there). The whole-layer balance weighs a drafter named for the load on that stage (`LastStageExtraBalanceBytes`: its file and ring allowance) and keeps its first target layer there (no stage starts after it; a split that cannot is refused before any device memory). Routed experts the explicit placement keeps in host memory still weigh (a prompt chunk streams a layer's stack to the device: weighed as nothing, V4.1's two offloaded layers left stage 0 no room for the 3.1 GB staging buffer of a 2048-row chunk). Tensor parallelism and multi-node pipelines refused, named; the drafter stages' experts never offloaded. The balance change also moves Qwen 3.5's stages when a DFlash / DSpine drafter is named (it set `_pendingDraftBytes` already; e.g. Qwen3.8-27B UD-IQ3_XXS + DFlash2 at --layer-split 2: [0,38) [38,65) -> [0,42) [42,65)); without a drafter no plan changes. Checked on an A40 pair against main: decode 42.3 vs 42.5 tok/s, a greedy DFlash2 generation the same text at 69.0 vs 70.1 tok/s, peak VRAM 12.3 / 7.1 GB vs 11.3 / 7.9 GB, no OOM; the two-stage DFlash / DFlash2 tests pass on ggml_cuda |
| Host experts with DeepSeek's clamped SwiGLU | `MoeHostExperts` activation 4 (fp[1] = the limit): `ggml_ops_graph_builder.cpp`, `ggml_ops_moe.cpp`, `ggml_ops_host_moe_decode.cpp` (`TSGgml_HostExpertRowsClamped`), `TensorGraphExecutor.HostExperts`, `IGraphExpertHost.ComputeClamped` | brief item 4 (the legacy's V4.1 DSpark placement is `--n-cpu-moe 2`): GGML's host segment computes it as activation 0 at `HostMoeSegment::swiglu_limit` (the decode kernel honoured it already; the general host evaluation and its prompt graph now clamp; Metal's grouped expert GEMM and the accelerator tiers declined a clamped layer until 2026-12-13, when the tier's ggml part clamped with `ggml_clamp` and Strata's tier kernels and grouped GEMM took the limit in their arguments); the tensor executors clamp their device routes and the expert host computes the rest; the CUDA executor's doorbell / staged paths have no clamps (generic path, one warning) |
| Owned nodes beside host pauses on ggml_cuda | `TSGgml_GraphRun` | a graph holding TensorSharp's own nodes (V4.1's `QuantRound` / `PoolMax1d`, the exact F32 attention and products) runs its host-MoE segments on the fused-op backend (same stream); Metal and Vulkan still refuse such a graph, named |
| Timing-free greedy schedule | `ISpeculativeTarget.SpecGreedyScheduleIsTimingFree`, `SpeculationGovernorFactory` | the coordinator's determinism gate: a qualified greedy request's own family-block drafter runs without the cost governor (whose wall-clock verdicts chose which steps verify, so the legacy's sends of one prompt emitted different texts); sampled requests, other heads and an explicit `TS_SPEC_ADAPTIVE` keep the governor |
| Graph cache with a drafter | `StandardDecoderModel.Graph.cs` (`TrimGraphCache`, `ReleaseDrafterGraphs`), `GraphPlanCensus.ComputeBytes` (`TSGgml_GraphCensus` out[6]) | with a block drafter each whole-layer stage keeps up to 64 compiled graphs, those past 8 only while its device keeps the memory budget's headroom free (a replayable GGML graph keeps its own compute buffer there; the free bytes less the headroom, signed: a device already inside the headroom keeps 8), and a slot short of room releases them to 8 a stage; without a drafter 32 in all, as before. One budget of 32 for every stage held fewer graphs than a DSpark request steps through at --layer-split 4 (windows of 1-6 rows on every stage), so most DSpark steps traced and compiled their graphs again (S6-13) |

**Family** (`DeepSeek4RuntimeModel.Dspark.cs`, V4.1 only since V4 left the project): features `hc_mean` of the streams at the
target layers' attention inputs after Engram; ring keys `attn_kv` -> its norm -> the raw rotary at the rows' positions -> the
FP8 round -> F16; attention with the sinks in exact F32 (the trunk's); head the delayed-gate collapse; the stages' SwiGLU clamps
the last layer's (the legacy padded them so). V4.1 keeps YOCO only where every
drafter target is after the replay layer (the legacy's `dsv41_yoco.h`; the 1017 drafter's targets 37-39 are, so YOCO stays on).

**Gates on the Mac (synthetic; `DeepSeekRuntimeDsparkTests`; V4's rows left with V4 on 12-04):**

| Gate | Result |
|---|---|
| Drafter vs the frozen legacy drafter (ggml_cpu; `*-fresh`: each block after a fresh one-call prefill) | F32 twins strict: V4.1 30/30 drafts equal, confidences 6.6e-5 from the frozen; 1017 dflash 24/24, 2.5e-3 (trunk outputs 2-3e-4, inside S3's V4.1 F32 1.1e-3). Q8: V4.1 24/24 and 24/24, the 1017 dflash 21/23 and 25/27 equal before a parting at the drafter's own near-tie (Q8 trunks ~2e-2 apart move its features); outputs within the lanes' Q8 rules |
| The legacy's DSpark scripts (`dspark`, teacher-forced on the frozen anchors) | the first block after the prompt call: 4/4 and 5/5 drafts equal; later rounds reported (the legacy's drafter state is call-shaped, S6-3); verify rows within the Q8 rules |
| DSpark == the runtime's plain greedy (block drafter and scripted partial accepts, 24 tokens) | ggml_cpu, the managed executor (tie 0.1, S6-7), ggml_metal, MLX: V4.1 and 1017 dflash, exact and YOCO |
| Through the engine (1 and 3 requests at once: the batched verify) | equal on every Mac lane |
| A rejection leaves no trace (a 6-row verify keeps 2 and rewinds) | against a run that rejected other drafts: bit for bit on every lane; against a fresh prefill: bit for bit where a row's arithmetic does not follow its call's width (ggml_cpu, the managed executor on arm64), within 1e-4 on ggml_metal |
| The steps replay their graphs (a teacher-forced DSpark request run again on the engine's unified-slot path) | no graph built the second time, its rows bit for bit the first run's (greedy ids and sampled logits; ggml_cpu, ggml_metal; over two stages on ggml_cuda); with a drafter the cache keeps every graph a request steps through while the device has room, 8 a stage without room, and 32 in all without a drafter; a slot short of room releases the drafter's graphs to 8 a stage (S6-13) |
| Over two whole-layer stages (managed) | plain greedy alone and through the engine; a target on an earlier stage refused, named |
| Host experts with the clamped SwiGLU (clamp 0.5, binding: it moves every row by > 0.5) | host rows == device rows on ggml_cpu and managed (0 apart), MLX 1.6-2.6e-3 (one route flip 5.1e-2); DSpark over host experts == plain greedy (managed, ggml_cpu, MLX); V4.1 + host experts on ggml_metal refused, named (until 2026-12-13: V4.1's own graph ops now run between the pauses through the owned-node offload; ggml_metal host rows 7.5e-3..4.2e-2 from the device's, one route flip, and DSpark over host experts == plain greedy; clamped tiers 1.1e-4..3.4e-4 from the device's with every route held, Strata's tier kernels on the event seams 2.8e-5 from ggml's MUL_MAT_ID, `ClampedTiersAnswerAsTheDevice*`) |
| Timing-free greedy schedule | governor policy tests; the DSpark model declares it, the plain model does not |
| Regression (targeted, merged head): DeepSeek classes, block drafter, digest, schema, every host-expert / offload test, vision | cpu 627 / 526 passed / 0 failed / 101 skipped; metal 627 / 542 / 0 / 85 |
| Full suites (849b5a3f, Category!=Bench) | cpu 16,171: 14,842 passed, 0 failed, 1,329 skipped; metal 16,143: 14,773 / 0 / 1,370 (`BothHosts_DeepSeekV4Checkpoint_IsRefusedAsRemoved` failed first on host binaries built before the V4 removal, passed with the hosts rebuilt, with the other host-process classes) |

**Real weights (VM1, V4.1 1017 UD-IQ2_XXS + its dspark Q8_0 drafter, ggml_cuda --layer-split 4 --n-cpu-moe 2 - the legacy's
DSpark placement; every request greedy on both arms, 256 tokens; S4-Q6: DSpark text == plain greedy is information on real
weights, the gate is run-to-run determinism). V4's column (VM2) left with V4; the S6 report keeps it:**

| | runtime / legacy |
|---|---|
| DSpark tok/s (acceptance) on each engine's own text: code | 36.8 (0.81) / 37.2 (0.80) |
| prose | 24.6 (0.67) / 26.6 (0.75) |
| quote-back | 35.4 (0.85) / 34.9 (0.85) |
| Chinese | 24.8 (0.68) / 24.4 (0.63) |
| random digits (S6's low-acceptance probe) | 25.6 (0.79) / 38.7 (0.86) |
| plain greedy tok/s | 23.7-24.1 / 21.2-21.7 |
| DSpark / own plain | x1.03-1.53 / x1.12-1.81 |
| determinism: distinct texts of 7 sends a prompt | 1,1,1,1,1 / 2,4,1,5,2 |
| DSpark == own plain greedy (information) | 4/15 / 5/15 |
| C=2 / C=4 aggregate, DSpark / plain | x0.74 / x0.56 ; x0.68 / x0.53 |

The engines' greedy texts differ, so per-prompt speed on them is not a like-for-like gate (the legacy's digits answer falls
into a ten-digit cycle after its first line, the runtime's stays varied): the gate is text-matched (below). V4.1 with the
drafter fits one 65,536-token slot on the 4 A40s (concurrent DSpark requests run one after another). V4.1 partings from plain
greedy at the first differing token (TeacherForcedNll, single rows): 4 under 0.05 nat, 5 under 0.6 (the verify rows' own
spread, S0's tf B5), 2 above (prose 0.98, long_summary 1.31) - information under S4-Q6.

**Text-matched DSpark gate (coordinator, 12-04; S6-10).** `eng/DsparkTeacherForced` forces each engine's speculation over the
legacy's own DSpark outputs (the five prompts, rep 1 of the legacy's greedy DSpark run): the drafter proposes under the server's
gate (0.35, 5 drafts), the verify runs as each engine's server runs it (the runtime on its unified per-request slots, the legacy
on the linear trunk), every row draws the text's next token. VM1, ggml_cuda --layer-split 4 --n-cpu-moe 2, MAX_CONTEXT 65,536,
second pass. The runtime drafted the same blocks, accepted the same drafts and drew the same rows at every step in every
runtime arm below (VM2 too, any graph cache, 16- or 256-row compressed views), so acceptance is one table:

| prompt | acceptance runtime / legacy | verify / plain steps | same drafts at common anchors | target argmax != text (runtime / legacy) |
|---|---|---|---|---|
| code | 187/221 = 0.846 / 186/219 = 0.849 | 68/0 vs 69/0 | 53 of 62 | 2 / 2 |
| prose | 108/157 = 0.688 / 108/153 = 0.706 | 120/27 vs 119/28 | 107 of 115 | 13 / 5 |
| quote-back | 109/127 = 0.858 / 108/127 = 0.850 | 42/0 vs 43/0 | 26 of 36 | 0 / 0 |
| Chinese | 76/119 = 0.639 / 76/118 = 0.644 | 77/24 vs 76/25 | 71 of 75 | 8 / 5 |
| random digits | 181/207 = 0.874 / 179/209 = 0.856 | 63/11 vs 64/12 | 43 of 49 | 4 / 0 |

Acceptance over identical text agrees within 0.02 a prompt (-0.018 to +0.018) and the drafters' blocks are the same at 72-95% of
the anchors both reach; where they part it is a draft deep in the block (code at 53: the fifth draft) or one token of a short
one. A draft's own logit margin is not exposed, so those partings are not classified individually; the trunks' features differ
by the engines' rounding (S3: within the lanes' rules).

Graph builds (the runtime; the harness looks at the decoder's graph cache between steps: a first build is a signature not
seen in the cache before, a build again one seen before, a clear `ClearGraphCache`'s epoch):

| | 16-row views, 64 graphs a stage (f3fbb8d4: the byte bound never trimmed) | 16-row views, byte bound (849b5a3f) | 256-row views, byte bound (scratch: 849b5a3f with S5's ggml_cuda value) |
|---|---|---|---|
| builds, first request (all first builds) | 176 | 176 | 39 |
| first builds over the five requests | 361 | 386 (the stage held at 8 drops some between looks) | 67 |
| builds a request, second pass (all built before) | 107 / 113 / 82 / 137 / 74 | 107 / 132 / 82 / 137 / 92 | 1 / 8 / 13 / 6 / 3 |
| cache clears inside / between the 20 requests (10 DSpark, 10 plain) | 0 / 0 | 0 / 0 | 0 / 0 |
| graphs kept after a request | 256 (64 on each stage) | 200 (64, 8, 64, 64) | 57 (every signature on three stages; 8 on the second) |
| peak VRAM MiB, GPU 0 / 1 / 2 / 3 of 46,068 | 41,918 / 44,797 / 42,123 / 40,033 | 41,918 / 43,937 / 42,125 / 40,033 | 41,504 / 43,915 / 41,471 / 39,501 |

No build came from a cleared cache: these requests run on unified slots as the server's do and never reset the KV cache (the
CLI's per-request `ResetKVCacheCore` clear, S8's, is not on this path), and no staging shortfall cleared it (S9's). With the
16-row views a request's windows of 1-6 rows step through new signatures as their compressed views grow, more than 64 a stage
over five requests, so every graph of the second pass was built again. With the 256-row views the five requests need at most 67
in all, and what is built again is the second stage's: its device is inside the memory budget's headroom from the load on (43.5
of 46.1 GB used), so the byte bound keeps 8 graphs there.

Per step (median ms over the five prompts' steps past the first 8 positions; steps counted in parentheses):

| step | head, 16-row views, all steps | 256-row views, all steps | 256-row views, steps that replayed | legacy | legacy / runtime (256, all) |
|---|---|---|---|---|---|
| the plain step inside DSpark (1 row) | 49.9 (58) | 39.1 (58) | 38.9 (52) | 34.6 (61) | x0.89 |
| verify of 1 / 2 / 3 / 4 / 5 drafts | 54.5 / 81.1 / 96.4 / 119.0 / 103.6 | 50.9 / 62.3 / 75.5 / 89.3 / 93.5 (158 / 81 / 39 / 21 / 54) | 50.9 / 61.8 / 74.4 / 84.3 / 93.4 (155 / 73 / 36 / 16 / 51) | 45.5 / 56.0 / 65.9 / 75.8 / 82.9 (161 / 82 / 34 / 25 / 52) | x0.89 / 0.90 / 0.87 / 0.85 / 0.89 |
| draft | 6.1 (411) | 6.7 (411) | 6.7 | 5.4 (415) | x0.81 |
| plain decode (no drafter, reference) | 37.3-38.1 | | | 34.3-34.9 | x0.92 (16-row) |

The per-step gate (>= x0.98 each) fails. With S5's 256-row views 28 of the 411 steps still build (the second stage's 8
graphs), and the steps that replay run 9-11% behind the legacy's on the same VM (the draft 19%): plain step +4.3 ms, verify of 1-5 drafts
+5.4 / +5.8 / +8.5 / +8.5 / +10.5 ms, draft +1.3 ms (S5's kernel gaps; the 256-row views add 1.3 ms to a replayed one-row step
and 0.65 ms to a draft against the 16-row views). The legacy's plain decode through the harness is 34.5 ms against 46 ms
through its server (the legacy server's per-token cost outside the model), which is why the runtime's server decoded faster.
A second DSpark request at once finds no slot on this placement, before and after the drafter's graphs are released (297 MB
slot, 686 MB short beside the headroom after the release, 880 MB before): the engine runs it after the first.

**S6-10 closed (12-04) on S9's balance.** The same measurement on a scratch merge of wip/dsv4-dspark e02c3d36 with
wip/dsv4-mem 9057284e (S9: grouped staging of the offloaded experts, `LayerBalanceBytes`), the compressed-row views at 256
rows (S5's ggml_cuda value), two passes and two requests at once (never committed; tfres/rtmem-vm1.json):

| | runtime (scratch) | legacy |
|---|---|---|
| acceptance code / prose / quote-back / Chinese / digits | 0.847 / 0.695 / 0.831 / 0.655 / 0.862 | 0.849 / 0.706 / 0.850 / 0.644 / 0.856 |
| graph builds a request, first pass / second pass | 39, 12, 6, 0, 0 / 0, 0, 0, 0, 0 (no step past the first 8 positions built: 0 of 410) | none (its own graph cache) |
| graphs kept per stage (GPU 0 / 1 / 2 / 3) | 18 / 18 / 12 / 21: every signature, the second stage included | |
| cache clears inside / between requests | 0 / 0 | |
| two DSpark requests at once | admitted together, all three pairs (acceptance 188/222 + 106/151, 109/122 + 77/121, 180/206 + 188/224); 17-83 graphs built a request for the two-request windows | |
| peak VRAM MiB, one request / two at once | 42,478 / 40,051 / 41,343 / 39,431; 42,794 / 40,595 / 41,643 / 39,733 of 46,068 | |
| the plain step inside DSpark | 38.6 (61) | 34.6 (61), x0.90 |
| verify of 1 / 2 / 3 / 4 / 5 drafts | 49.7 / 60.6 / 71.3 / 83.3 / 89.2 (150 / 86 / 35 / 20 / 58) | 45.5 / 56.0 / 65.9 / 75.8 / 82.9, x0.92 / 0.92 / 0.92 / 0.91 / 0.93 |
| draft | 6.1 (349) | 5.4 (354), x0.90 |
| plain decode (reference) | 38.2-38.9 | 34.3-34.9, x0.89-0.90 |

Acceptance over the legacy's texts is within 0.02 a prompt (-0.019 to +0.011; the merge's drafts are not the head's - its
prompt rows round differently with the offloaded experts staged in groups - and agree with the legacy's at 55/63, 103/114,
32/41, 67/74, 45/50 common anchors). With the second device out of the headroom (40.1 GB, from 43.5 at load before S9's
balance) the byte bound keeps every graph, so after the first requests no DSpark step builds, and a second request is
admitted at once (S9 measured TTFT 0.67 / 0.67 s against the legacy's 0.95 and 30.9 against 20.4 tok/s aggregate). That
closes S6-10's parts that are the drafter's and the cache's: acceptance, rebuilds, admission. Every step that remains runs
4.0-7.5 ms (7-10%) behind the legacy's with nothing built: the trunk's verify and decode rows and the draft (+0.6 ms), handed
to S5 (S6-14).

### 7.7 S9 status: loading and memory (V4.1; S9's own gates on wip/dsv4-mem; the 32K arms wait for S5's ggml_cuda fix)

V4 0731 left the project on 12-04: every gate below is V4.1 1017 UD-IQ2_XXS, on `ggml_cuda --layer-split 4` (VM1) and direct
CUDA `--layer-split 4` (VM2), against the legacy on the same VM, cold (model files evicted), `MAX_CONTEXT` 65536.

**What the runtime did (d08f3148):** on `ggml_cuda` the routed-expert stacks were not uploaded at load: the first step that bound
them copied them out of the GGUF mapping one stack after another (61 s of a 70 s start in the first warm-up decode step), and the
pages they faulted stayed mapped. V4.1's 125.9 GiB host Engram table was copied into anonymous memory (Flash Next's PLE rule):
185.6 GiB resident, the 200 GB cgroup at 186.3 before the first request. Direct CUDA uploaded its expert members one at a time
out of the mapping (56.9 s to ready, 129.3 GiB resident).

**Runtime (shared):**

| Piece | Where | What it does |
|---|---|---|
| Weights from the files (GGML) | `ggml_ops_weight_files.cpp` (`TSGgml_PreloadWeightFiles`), `GgmlWeightFiles` | the legacy loader's algorithm without its model or variables: 64 MiB jobs sorted by file and offset, up to 16 readers each one contiguous run by bytes (stealing from the back of the furthest-behind run), `pread` (Windows: `_wfopen` + `fread_at`) into staging memory of the device's host buffer type (page-locked on CUDA, a mapped buffer on Vulkan), then `ggml_backend_tensor_set`, on CUDA an asynchronous copy while the reader fills the other half of its staging (`tsg_cuda_slice_copies.h`); each device's new copies are slices of a few shared buffers (one per run up to the buffer type's limit); never-written copies are dropped on failure; a device that cannot allocate is an error at load |
| Weights from the files (direct CUDA) | `CudaQuantizedOps.PreloadQuantizedWeightsFromFiles` | the same on the CUDA executor: arena blocks first, adjacent weights joined into 64 MiB reads into page-locked buffers, published only when all are written |
| One upload batch | `ModelBase.DefersWeightFileUpload` / `UploadDeferredWeightFiles`, `StandardDecoderModel.UploadDeviceWeights` | on GGML (TP 1) the expert plan runs first (counting the file-backed weights still to go up as pending), then one batch takes every file-backed weight, every projection fused at load (from the parts of the file it is made of, `QuantizedWeight.TryGetFileRanges`: no host copy is made), every weight no file holds (from its host bytes) and every routed-expert stack its devices run (tiers, host layers, TP and distributed splits keep their own residency) |
| A new cache's first device copy | `ggml_ops_unwritten_pages.cpp` (`tsg::never_written`), `GgmlMemoryPool` (`NoteMapping`), `ggml_ops_graph_builder.cpp` | a state none of whose host pages was ever touched (`/proc/self/pagemap`, only inside the pool's own anonymous mappings) is zeroed on the device; it was copied up as zeros, 552 MiB for a 32,768-cell Gemma 4 E4B slot, 0.47 s of the first step of a start on an A40, and again for each slot a request adds. A state with a page touched, and every state off Linux, is copied. The same check spares a new cache the fill of a block another slot gave back untouched (`GgmlStorage.TakeAllocationZeroGuarantee`): the fill was the first to write its pages, about 70 ms for a 115 MB slot of Gemma 4 26B-A4B |
| Page-cache rule | `tsg_load_page_cache.h` (`tsg_files::decide_drop_cache`), `MappedTableWarm.DropsUploadedPageCache` | an uploaded range's page cache is dropped exactly when the whole load's upload + host-mapped bytes + 8 GiB exceed the host allowance (the cgroup limit): the legacy's automatic rule, Linux only (posix_fadvise), without `TS_DSV4_LOAD_DROP_CACHE` |
| Expert prefetch | `StandardDecoderModel.StartExpertPrefetch` | the device-bound stacks read into the page cache in the background from the moment the weights are mapped, within what the page-cache rule keeps |
| Host-only tables mapped or copied | `StandardDecoderModel.CopiesHostOnlyTables` | a family declares whether a host-only table is copied (Flash Next's and Qwen4's PLE) or stays a mapping warmed by parallel reads (V4.1's Engram). The copy runs beside the rest of the load and the first requests, its readers held to a quarter of the cores together (`BackgroundReaders`) |
| Host experts in expert groups | `ggml_ops_moe.cpp` (`moe_ffn_stream_grouped_impl`) | a prompt-width offloaded layer whose stacks exceed 512 MiB streams to a discrete device a group of experts at a time through one 512 MiB staging buffer a rank (rows gathered per route, each route's weighted output written to its row, the routes summed in the whole-stack graph's order); the whole stacks had been leaves of a persistent allocator, ~4.8 GiB more on each hosting stage |
| Layer balance | `ModelBase.LayerBalanceBytes` / `LayerBalanceTable`, `StandardDecoderModel.ExpertBalanceBytes` | an offloaded stack that streams in groups weighs the group's staging, not its stack (whole stacks still weigh where a layout keeps the whole-stack graph); the plan is printed at load, with the resident-bytes plan where they differ |
| Neutral headers | `tsg_file_reads.h`, `tsg_load_page_cache.h` | the shared loader's file reads and page-cache rule, TensorSharp-owned; `dsv4_exact_read.h` / `dsv4_file_warm.h` alias them until S11 |
| Diagnostics | slot refusals; `ReportRequestGraphs`; `DeepSeekRuntimeHost` SIGUSR1 | a refused slot names the device short of room with its numbers (the first at Information); a request that lost the warm graphs says how many drops and builds; the validation host prints the managed heap and JIT totals on SIGUSR1 |

**Family:** `DeepSeek41RuntimeModel.CopiesHostOnlyTables => false`; `GgmlPrefillChunkWarmupLength` = the ring step (512 rows).

**Measured (V4.1 1017, cold, the lane's legacy VM; runtime tree s9q = 9057284e, legacy = the frozen base):**

| Gate | ggml_cuda ls4 (VM1) | direct CUDA ls4 (VM2) |
|---|---|---|
| S9-7 first token after a cold launch (ready + first 512-token prefill, each side its default Engram warm) | runtime 21.32 s (ready 18.79) vs legacy 22.47 / 23.97 (two runs, ready 15.5 / 16.3): x0.89-0.95 | runtime 23.36 s (ready 20.28) vs legacy 23.55 (ready 16.78): x0.99 |
| before S9 (d08f3148) | 71.3 s (ready 70.1: experts copied out of the mapping in the warm-up) | 59.9 s (ready 56.9) |
| host RSS at 512 (anon) | 4.32 GiB (2.35) vs legacy 3.71-4.33 (1.24-1.75) | 3.85 (1.83) vs 5.0 (2.26) |
| VRAM per GPU at 512 | 40870, 40135, 40357, 40923 vs 40996, 40183, 40409, 40989 | 42177, 41759, 40865, 41367 vs 40435, 39793, 40541, 41113 (+4.3/+4.9/+0.8/+0.6%) |
| VRAM at 16,000 tokens | 41362, 40809, 40713, 41181 vs 43850, 42403, 40263, 40841 | pre-S5b (s9q has none of S5b's direct-CUDA work): 45239, 45273, 43017, 43507 vs 40435, 39793, 40541, 41113 (+5.8 to +13.8%; no OOM); pp16000 246 vs 627 tok/s, decode 12.9 vs 27.3. V4.1 attention on direct CUDA had no sparse bound (every visible compressed row under a mask, scores past the explicit-rows budget): S5b's lane, re-measured on its head and in final validation |
| VRAM at C = 4 short (server) | 40450, 39745, 40415, 40973 vs 40784, 40387, 40961, 41539 | 40893, 40271, 40885, 41417 vs 40829, 40515, 40899, 41485 (+0.2 / -0.6 / -0.0 / -0.2%); anon RSS 1.81 vs 2.32 GiB; pre-S5b aggregate 29.5 vs 59.0 tok/s |
| C = 4 x ~10K concurrent prefills | no OOM; 44488, 42963, 41341, 41843 vs 44460, 43369, 41263, 41847 (s9c) | (a12m, VM2) |
| a second 32K prefill in one process | legacy OOMs (cudaMalloc 2086 MiB on device 0 after run 1); the runtime's arm waits for S5's ggml_cuda fix on feature (its scratch merge with wip/dsv4-perf was void) | legacy 2 x 32K ok (577 tok/s); runtime: final validation |
| long decode (4K + 4K) | 41268, 40581, 40587, 41095 vs 44378, 42869, 40223, 40801; RSS 21.5 vs 24.3 | |
| retention: 30 two-turn conversations | runtime reused every second turn (30 of 30), legacy 14 of 30; VRAM after 41088, 40327, 40725, 41241 vs 42162, 42309, 41627, 42207; RSS 21.8 vs 21.5 | (a12m, VM2) |
| DSpark (drafter, --n-cpu-moe 2): concurrent requests | C=2 admitted at once: TTFT 0.67 / 0.67 s vs legacy 0.95 / 0.95, 30.9 vs 20.4 tok/s; peak 43646, 40559, 41409, 39495 vs 42088, 40359, 41687, 39717 (before: the second request waited, TTFT 11.8 s, GPU1 1142 MB free) | |
| quality: paired NLL (wikitext-2, 20 x 4,608 tokens) vs the legacy's arm A | ppl 2.684071 vs 2.683904: ratio 1.00006, t = 0.06 (chunk max 0.0097), top-1 agreement 0.963 | |
| prompt with host experts (--n-cpu-moe 2), vs s9j | pp512 400/405 vs 409/410 (x0.983), pp2048 474/466 vs 479/472 (x0.988); peak 39614, 40489, 40877, 36371 (legacy 40682, 41689, 40733, 36243) | |

Host memory (S9-8): after load the runtime's anonymous memory is 1.87 GiB against the legacy's 0.42: the .NET GC heap 0.82 vs 0.04 (758 MB
of heap, 1.27 GB committed, server GC), native malloc 0.45 vs 0.25, other anonymous mappings 0.57 vs 0.10; GPU driver mappings 0.25 and
JIT code 0.02 alike. Four concurrent requests add 0.43 GiB (legacy 0.56); 16,000 tokens add 0.10 (legacy 0). Under the amended gate
(legacy + max(5%, 1.5 GiB)) every arm passes.

Prompt chunks of an offloaded layer: at --n-cpu-moe 2 the runtime prompts in 512-row chunks and streams each chunk's routed experts
(170 of 384 a layer, ~1.8 GB) at 3.8-4.6 GB/s, about 0.4 s a call; the legacy runs those layers' experts on the ggml CPU backend.
Running them on the runtime's CPU path instead is slower (pp512 292-325, pp2048 367-369 tok/s), so streaming stays. The runtime's
prompt at that placement is x0.74 of the legacy's at 2,048 tokens (649 tok/s): the H2D rate and the stage-0 seam, not S9's staging.

The other family (Qwen3.8-27B dense, qwen35, ggml_cuda on one A40; no non-DeepSeek MoE GGUF is on either VM): before (d08f3148 = the
feature at d4b3fa7c on the GPU lanes) / after: ready 52.83 / 52.84 s, first token 53.28 / 53.27, VRAM 16490 / 16200 MiB, RSS 3.98 / 3.66
GiB; the 422 weights went to one shared buffer, 8.0 GiB from the files in 1.3 s. On ggml_vulkan (one A40, s9q) it loads in 51.2 s (plan and file uploads
4.2 s) and runs pp512 at 714 tok/s, decode 32.9 tok/s.

Layer plans of V4.1 on four A40s (printed at load): default placement [0, 12) [12, 22) [22, 31) [31, 40) (unchanged); --n-cpu-moe 2
[0, 13) [13, 23) [23, 32) [32, 40) (stacks weighed whole: [0, 12) [12, 22) [22, 31) [31, 40)); with the drafter [0, 14) [14, 24)
[24, 33) [33, 40) (whole: [0, 13) [13, 24) [24, 33) [33, 40)).

Platforms: the GGML readers open UTF-8 paths with `_wfopen` (`\\?\` past 248 characters) and read with `fread_at` on Windows; the
page cache is dropped on Linux only (posix_fadvise), elsewhere kept, the log saying whether the rule would have dropped it; the host
allowance is unknown off Linux, so the rule keeps the cache. The direct-CUDA readers use `RandomAccess` and call posix_fadvise on
Linux only. CI's windows-latest job compiles the `_WIN32` path; macOS builds and its suites ran.

**Open:** the runtime's second-32K arms (both lanes) wait for S5's ggml_cuda fix on feature; the direct-CUDA lane's peak VRAM at 512
is +4.3-4.9% on two GPUs (within the gate, close to it); DeepSeek's prefill warm-up is a net loss on ggml_cuda ls4 (1.9 s for 0.3 s
of the first request) and a gain on direct CUDA (0.85 s for 1.4 s), kept (S9-7 met either way); the runtime's prompt with host
experts is below the legacy's (above).

### 7.8 S8 status: tensor parallelism and the hybrid on the runtime

**Runtime (shared; every other family's programs, shard plans and residency are unchanged - each hook defaults to the old
behaviour):**

| Piece | Where | What it does |
|---|---|---|
| `ReplicatesKvHeads` | `StandardDecoderModel.cs`, `.Placement.cs` | a family keeps every KV head on every rank (DeepSeek's one K=V latent head, which no degree divides) |
| the output projection's spec by `AttentionOutputWeight` | `.Placement.cs` (`DescribeStageWeights`) | DeepSeek's `attn_output_b` row-parallel like `attn_output.weight` |
| exact float rows on ranks | `.Graph.cs` (`GraphStep.MatMul`) | a family's `ExactFloatRowProducts` holds on a rank for a weight the ranks read whole (HC mixes, router, compressors, indexer) |
| row replay and stage extra on ranks | `.Graph.cs` (`EmitRankedStep`, `TryRunStagedGraphStep`) | YOCO cuts every rank's rows at the replay layer as one device's; the hybrid plans the replay over its stages and hands the kept rows on; a ranked span takes and hands on V4.1's stage extra (the KV sources' rows for the mirrors) |
| a layer prologue the ranks sum | `.Graph.cs` (`EmitLayerProloguePartial`) | each rank's share, the AllReduce, then the prologue given the sum (V4.1's Engram row shares, D6) |
| `FamilyShardSpecs`, `WeightRole.GatheredTable`, `RankReadingWeight` | `.Placement.cs`, `WeightShardSpec.cs` | a family's own weights its ranks split (the Engram tables by rows); a whole weight one rank reads is resident there only (the output groups) |
| the gathered layout (`PlanGatheredExperts`, `TensorParallelKeepsOneDevicesRows`) | `.GatheredExperts.cs` | a MoE layer whose down projection's input does not split into whole quantization blocks over the ranks (the 1017's IQ3_XXS down, 9 blocks of 256) gathers the SwiGLU shares and each rank computes its output rows over the whole activation: the layer answers as one device; DeepSeek asks for it on every layer |
| exchanges as contiguous blocks; the devices' pinned exchange (ggml-cuda) | `.Graph.cs` (`ExchangeShares` / `UnlayShares`), `ggml_ops_tp_probe.cu` | each rank's share one block, every rank's exchange emitted before any rank reads a sum; events order the devices, small exchanges take a ring of block sets (no read waits), a large gather uploads only the peers' blocks; state per device group (the hybrid's stage groups) |
| `GraphOp.MulMat` ip `RowShareOf` | `graph-ops.json`, `TensorGraphExecutor.cs`, `CpuSgemm.cs` | a rank's rows of a product split by output rows take the whole product's narrow-dot-or-packed path on the managed CPU (x86's dot path starts at N <= 64) |
| `CpuSgemm` edge tiles | `CpuSgemm.cs` | an edge tile runs the micro kernel on a scratch tile holding C (the kernel's fused update), so a row rounds alike in an edge and a full tile (x86; ARM64 unchanged) |
| `WholeLayerBalance`, `StageCutAllowed` / `StageCutsForTests` | `ModelBase.LayerSplit.cs` | one weight balance for the layer split and the hybrid (a host-only weight weighs nothing); one cut rule every planner keeps, with a test seam that names cuts |
| the rank-graph fit check | `.Placement.cs` (`RefuseRankGraphWeightsThatCannotFit`) | a device whose rank-graph weights exceed its free memory refuses the load before any upload (exit 2, the placement and the short devices named) |
| a KV reset keeps the cached graphs | `StandardDecoderModel.cs` (`ResetKVCacheCore`) | where the caches and states kept their device copies (GgmlCuda K/V, Metal, Vulkan), as a pooled slot's next request replays them |

**Family (`DeepSeek4RuntimeModel.TensorParallel.cs`; V4.1 through it):** `RanksLower`; `ReplicatesKvHeads`; `attn_q_b` by head
blocks with the sinks; the grouped output projection by whole groups (a degree that does not divide the groups is refused),
each group resident on its rank only; `TensorParallelKeepsOneDevicesRows`; `ExactTensorParallelSums`. The indexer is
replicated. The Engram tables split by rows under TP where they are gathered on the device (D6), on the host otherwise (the
1017's 126 GiB table) and always under the hybrid.

**Speed (1017 UD-IQ2_XXS, 4x A40 without peer access, every sum host-staged; CLI bench, legacy `--tp 4` 697.6 / 977.8 /
36.5):**

| exchange mechanics | pp512 | pp4096 | decode |
|---|---|---|---|
| chunked host staging | 111.7 | 136.6 | 14.1 |
| one host pass, pinned async | 468.3 | 502.9 | 16.2 |
| shares straight into double-buffered totals | 555.0 | 638.9 | 17.4 |
| devices drive the exchange (events) + block layout | 559.1 | 638.0 | 18.8 |
| + ring of block sets, KV reset keeps graphs | 539.0 | | 36.6 |
| + a large gather uploads only the peers' blocks | 612.8 | 696.7 | 37.4 |

Prefill is still x0.88 / x0.71 of the legacy's; the re-measure on S5's kernels (ExactRows) is pending S5's green branch.

**The hybrid (`--layer-split 2 --tp 2`).** Its own planner had counted the 126 GB host-gathered Engram table as the last
stage's head bytes (stage 0 needed 71,932 MiB a GPU, stage 1 6,679); with the shared balance it plans 22 + 18 layers and holds
38,731 / 39,881 MiB of weights a GPU (`--tp 4`: 39,660; peak device memory 41.0-41.7 GB vs 42.4-43.1). It was refused at load
while one bench prompt (random tokens) sampled other tokens than `--tp 4`; those were near-ties (the same prompt parts `--tp 4`
from `--layer-split 4`: first-row relL2 0.166, argmax 1248 vs 223), and on real text every placement answers alike (first-token
relL2 to `--layer-split 4` without YOCO: `--tp 4` 0.066, the hybrid 0.092). The fixtures place the hybrid's cut inside every
span a later stage reads (`v41-hybspan`, the 1017's last group in miniature): bit for bit against one device on the managed
backend, within the TP rules on ggml_cuda.

**Real-weight quality gate (S3-8's rule; 1017 UD-IQ2_XXS, ggml_cuda, paired teacher-forced NLL over wikitext-2, 20 chunks of
4,608 = 46,080 scored tokens, YOCO default on every arm):**

| candidate | reference | ppl | ratio | t | top-1 agreement | top-10 KL |
|---|---|---|---|---|---|---|
| runtime `--tp 4` | legacy `--tp 4` (S0 base-A, 2.68390) | 2.68655 | 1.00099 | 1.12 | 0.9615 | 0.0130 |
| runtime `--layer-split 4` | legacy `--layer-split 4` (S0 base-A, 2.68390) | 2.68407 | 1.00006 | 0.06 | 0.9628 | 0.0127 |
| runtime `--tp 4` | runtime `--layer-split 4` | 2.68655 | 1.00092 | 0.83 | 0.9627 | 0.0131 |
| runtime hybrid (`--layer-split 2 --tp 2`) | runtime `--layer-split 4` | 2.68506 | 1.00037 | 0.27 | 0.9625 | 0.0131 |
| (legacy's own chunking arm C) | legacy base-A | | 1.00146 | 0.73 | 0.9604 | 0.0129 |

All pass (|t| < 2, ratio within 0.3%; the hybrid's top-10 agreement is the tp4-vs-ls4 bar's within 0.0002): the hybrid is
served again on V4.1.

**x86 managed TP (CI's linux-x64 lane):** two causes made the managed ranks answer apart from one device on x86 where ARM64
was exact: a 64-row share of a 256-row product took CpuSgemm's narrow dot path (x86's threshold 64, ARM64's 7) where the whole
took the packed tile (4.2e-3; `RowShareOf`), and a per-head attention product's edge rows merged without the fused update its
full tiles use (4.2e-7; edge tiles). Both fixed; v41-f32 `--tp 4` is bit for bit on x86. The managed goldens on x86 keep their
verdicts (622 / 626; the one failure, the legacy's v41/greedy, is S0's known x86 case with identical numbers before the change).

### 7.10 S8b status: multi-node on the unified runtime (D12)

**Multi-node layer split as graphs** (`StandardDecoderModel.NodePipeline.cs`, hooks in `TryRunStagedGraphStep`): every node
runs the driver's forward calls (ModelBase mirrors forward / prompt forward / refill / reset / truncate; the prompt flag now
reaches the workers, `TpControlForwardPrompt`), so a node takes the one-process code path: the same prompt chunks, row replay
calls and step shapes. A node runs its own local stages as graphs; a node boundary carries what a local stage boundary
carries, as a header (rows, stream width, carry width, extra floats) and one body: the residual stream (V4.1: hc x hidden),
the family's stage carry (V4.1: the delayed gate, a crossing index group's queries and weights) and its stage extra (V4.1:
the KV sources' newly written rows for the later stages' mirrors). A row replay (YOCO) cuts on the node that holds the replay
layer; later nodes run the kept rows. Only the first stage's node embeds; the head's node returns the logits, to node 0 when
another node runs the head. A family compares stages over the pipeline with `PipelineStageOf` (another node's layer: before
or after every local stage) and `SplitsWholeLayers` (V4.1's `Staged`/`StageOf` take them). Media: the driver's span reaches
every node (place and length: prompt chunks, replay calls, V4.1's visual router bias and Engram mask), the embedding node its
rows; every node loads the companion's router biases for its own layers. Graph-only families (`RequiresGraphs`: DeepSeek
V4.1, gpt-oss, Qwen3.8 Flash Next; Gemma 4 and the others are not multi-node tested) run so; a family with per-op layers keeps the per-op stage protocol. A node
whose stages are tensor-parallel groups runs them as per-rank graphs (the multi-node hybrid). Generic: no family code beyond
the stage carry / extra hooks the local layer split already had.

**Multi-node tensor parallelism on the managed executor** (`RankGraphsServe` -> `DistributedRanksServe`): a distributed group's
local ranks run their shards of the global degree (S8's `ShardRank`, 818dd29e) as per-rank graphs; each stage collective is
the group's hierarchical all-reduce (the node's ranks, then the nodes in node order). DeepSeek's gathered layout makes every
exchange one value and zeros, so the sum is exact (Engram's row shares over the global ranks too). The nodes vote on the
model and settings first. Refused at load, named: a graph-only family with one rank a node, and an executor that reduces no
ranks across nodes (direct CUDA's tensor executor keeps per-op across nodes).

**Multi-node tensor parallelism on GGML** (scope 3, ab376d55; TensorSharp-owned native, ggml unchanged):
`TSGgml_GraphRunRankedDistributed` is `TSGgml_GraphRunRanked` with a cross-node callback that `tp_execute_plans` calls after
each exchange's local rank-order sum and before any rank reads it (S8's mechanics hook: the node's sum leaves, the nodes' sum
in node order comes back, every local rank reads it). `GgmlGraph.RunRanked` passes the distributed group's
`CrossNodeAllReduce` as an `[UnmanagedCallersOnly]` callback (a managed failure is carried out and rethrown after the run);
`IRankedGraphExecutor.RunsRanksAcrossNodes` says which executors take it (GGML yes, the default refuses). DeepSeek's gathered
exchanges ("one value and zeros") stay exact across nodes; a partial-sum exchange sums (local pair, then nodes), as the
managed hierarchy does.

**DSpark across the nodes of a layer split** (scope 5, 56b2f859 + ff0b638a): the drafter attaches on node 0, which runs the
last stage and must hold every target layer. Before the layer plan the nodes vote what any node was given
(`AgreeOnDrafterTargets`: target layers one count a layer, the drafter's MiB at each node's id), so every node plans the
drafter's cut rule (no stage after its first target), its bytes on the head's stage, the trunk embedding on the head's node,
and the row replay with the drafter's targets; a node that does not draft takes the family's own drafter rules
(`DrafterReadsOnAnotherNode`: V4.1's YOCO-off where a target is at or before the replay layer, the hook S5's file got). The
CLI's verify (and a speculating prompt) on graph nodes is a model control (`SpecControlGraphVerify`: flags, capture layers,
tokens) run as `SpecForwardCall`'s graph step on every node; the server's batched verify and its commit are slot ops
(`SlotOpVerify`, `SlotOpCommitVerify`), and a slot step that returns drafter features carries the capture layers and each
sequence's rows, so a worker captures alike (`StepFeatureLayers`) and plans the same rows. No DFlash ring retry across nodes.
Refused by name: a driver that does not run the last stage, a trunk draft layer (its plain-prompt follow is the driver's
alone), and multi-node tensor parallelism (its verify is not mirrored to the other nodes' ranks; before ff0b638a a drafter on
the driver let a verify run on the driver's ranks alone, whose cross-node sums then waited forever).

**Serving over the nodes** (`StandardDecoderModel.NodeMirror.cs`): the driver mirrors every slot operation the engine drives
(slots, slot steps, media forwards, releases, rewinds, the prefix cache's retain / discard / clone / rebind / capture /
materialize / convert) to the workers before running it; after each operation that adds, drops or moves a slot the nodes vote
on what they hold (a node whose own memory evicted a slot stops the group). Off across nodes: greedy ids, row IO, idle
slices, checkpoint files, a node's own retry of a step that found no memory; speculation only across tensor parallelism.

**Validation (Mac; artifacts/s8b in the worktree):** in-process nodes over TCP loopback (managed): V4.1 layer split 2-4
nodes, two-stage nodes, YOCO, teacher-forced greedy, the hybrid, a vision request, TP 2 nodes x 2 ranks with YOCO and Engram
row shares, serving (three conversations at once, then their follow-up turns from the prefix cache; layer split exact and
YOCO, TP): bit for bit one device (serving: token for token, the same reuse); gpt-oss layer split == one device, hybrid ==
the local hybrid bit for bit, TP within its reordered-sum bound; Qwen3.8 Flash Next nodes == its local stages bit for bit.
One process a node (`dotnet InferenceWeb.Tests.dll multinode-worker`): ggml-cpu and managed layer splits bit for bit one
device. The candidate mask across nodes is a skipped placeholder until S5's 4b910c61 reaches feature.
Scopes 3 and 5 (wip/dsv4-mn 56b2f859..de129b3e): GGML TP over two ggml-cpu processes of two loopback ranks each == four
loopback ranks in one process bit for bit (9 outputs; exact and YOCO). DSpark over two nodes (managed in-process: V4.1 + the
DFlash layout exact and YOCO, + the DSpark layout, and the hybrid of two-rank stages; ggml-cpu processes: V4.1 + DFlash): the
CLI's speculative greedy (block drafter, scripted drafts) and the served batched verify (alone and three requests at once)
equal plain greedy within the lane's near-tie allowance (managed 0.1, ggml-cpu 5e-2, as on one device). Serving over two
ggml-cpu processes == one device's engine token for token with the same reuse; it found a worker crash the managed lane could
not (a slot's device copy asked the mesh for other nodes' layers, f4f43b7f). Not covered: the hybrid and vision on GGML nodes
(ggml-cpu has one device; the vision request runs on the managed lane only), DSpark across multi-node TP (refused).
Real-weight multi-node smoke: two processes on one 4-GPU VM over TCP loopback; the VMs cannot reach each other, and the user
kept that. V4.1 1017 UD-IQ2_XXS on ggml_cuda (VM1, eng/validation/DeepSeek41DistributedProbe --family runtime), node 0 on GPUs
0-1 and node 1 on GPUs 2-3, each arm against one process on the same four GPUs; all 15 logit vectors of every arm (a 22-token
prefill, 4 decode steps, the prompt in 5-token chunks, 4 refills, a reset prefill) bit for bit, the same argmax at every step:
- whole-layer split, 2 nodes x 2 stages vs `--layer-split 4` (tree b3cebb23, and again on the scratch tree below);
- tensor parallelism, 2 nodes x 2 ranks vs `--tp 4` (scratch tree s8bs: wip/dsv4-mn 049c6cb0 + wip/dsv4-mem dfb45f6c, the
  merge 3ef07929/0a29a2e8 made, with the descriptor's declaration): host memory a node peak RSS 95.5 / 94.1 GiB (anon 73.9 /
  73.9, file 43.1 / 43.6) against one process's 184.6 (anon 145.0, file 79.4); the Engram table is one shared file mapping
  (S9's 5c6d2b61); the container's cgroup peaked at 186.3 GiB in both (page cache included);
- the hybrid, 2 nodes x (one stage of 2 ranks) vs `--layer-split 2 --tp 2` (same scratch tree, S8's hybrid fix in): node RSS 99.1
  / 90.2 GiB (anon 75.4 / 71.4) against 185.0 (anon 144.1); node 0, holding no Engram layer, loads no table (5f1b6e00).
Before S9's mapping, every node copied the 126 GiB table into anonymous memory, and two copies did not fit the VM (TP was
undeclared until this run). A relayed VM1 + VM2 attempt held one VM's GPU lock while waiting for the other's and was stopped
(coordinator 12-03).

### 7.11 S10 and S11 status: the switch and the deletion

* **Switch (S10).** `DeepSeek41Architecture` builds `DeepSeek41RuntimeModel` with `ServingContract.SharedRuntime`, on
  `cpu`, `ggml_cpu`, `ggml_metal`, `ggml_vulkan`, `ggml_cuda`, `cuda` and `mlx`. TP, layer split and the hybrid run on the
  multi-device backends; multi-node layer split and TP run on `ggml_cuda` only (the `--backend cuda` distributed layer
  split went with the direct-CUDA engine). n-gram speculation needs no drafter; DSpark runs on every backend. A q8_0 /
  q4_0 KV cache is refused and F32 narrows to F16 with a notice. `--n-cpu-moe` / `--cpu-moe` use the shared host-expert
  path, and `--cpu-moe-threads` behaves as for every other family (GLM-5.x stays the one exception). Vision works through
  the companion or `--mmproj`. Real weights were measured on `ggml_cuda` (§7.5-7.10) and direct `cuda` (below).
* **Deletion (S11).** The legacy managed family and executors, the native whole-model graph and its exports, the
  direct-CUDA engine, the legacy-only tests and the eng tools that drove them are deleted; the frozen goldens
  (`InferenceWeb.Tests/Fixtures/DeepSeek/`) keep the legacy's outputs as the oracle. The eng tools refuse `--runtime`,
  `--deepseek-runtime` and `--family` with exit 2. Every variable §9 marks removed is in
  `RemovedCliFlags.RemovedEnvironmentVariables` with its advice; the three loader variables were renamed.
* **Final validation (2026-12-10, after merging `main` `bf5effec`; ggml `bb877c0c` v1.1.1, unchanged).** Six A40s
  (lanes on GPUs 0-3; peer access fails its self-test on every pair, so stage hand-offs and NCCL go through the host) and an
  M5 Pro Mac; DeepSeek V4.1 Flash 1017 UD-IQ2_XXS (+ DSpark Q8_0, mmproj BF16); legacy = `main` `bf5effec`. The Linux
  CUDA and Vulkan natives build; the regenerated PTX (§3.15) matches nvcc 13.0.88's output. Mac cpu 15,020 passed / 0
  failed, metal 14,969 / 1 (`Qwen35RuntimeTests.HostExpertScaleSidecars` nvfp4, failing on `main` too); the VM's full
  cuda pin 16,794 / 2 (MuseSpark FiveRanks packed F32 and Qwen3.5's dense direct-CUDA TP replay, both failing on `main`
  too). Qwen3.5's `AdvancedRankedDecodeStepsMatchTracedOnes(moe-tp)` crashes the cuda test host on `main` as well; the
  classes it took down were run on their own and counted.
  - Quality, paired NLL (20 x 4,608 tokens, wikitext-2): ggml_cuda layer split 4 x1.0025 (t 1.93); direct CUDA exact
    (`TS_DSV41_YOCO_KEEP=0`) against the legacy direct engine, which had no YOCO, x1.00035 (t 0.26). With the default YOCO
    direct CUDA is x1.0057, YOCO's designed cost (S3-1, D5).
  - Speed, runtime / legacy, layer split 4, prefill (decode x0.98-0.99 on direct CUDA, x1.05-1.06 on ggml_cuda):
    ggml_cuda 512 / 4,096 tokens x1.06 / x1.06; direct CUDA exact x0.91 / x1.07 / x1.22 / x1.43 at 512 / 1,024 / 2,048 /
    4,096, with YOCO x1.04 / x1.25 / x1.48 / x1.63; direct-CUDA serving (same-time ABBA, C = 1 / 2 / 4 / 8) x1.01 / x1.00 /
    x1.05 / x1.08, ggml_cuda TP 4 x1.00 / x0.98 / x1.05 / x1.11. The exact 512-token prompt runs the legacy's schedule (two 256-row
    chunks over four stages) with each chunk 7-9 % slower on the first three GPUs: the batch-invariant exact products
    (S5-2, +3.4 ms a chunk on GPU 0), 205 layout copies (5.6 ms) and the split norms (+1.7 ms).
  - The final round's direct-CUDA prompt fixes: a short prompt pipelines in 256-row chunks (it was one chunk, its stages
    one after another: exact 512 tokens x0.77); the hand-offs run from the last stage down, so a stage's hand-off no longer
    queues behind the next one's chunk on the host thread (the third GPU waited 62 ms for the first GPU's second chunk);
    a staged hand-off waits for its buffer only before the next copy down; and the chunks widen to 512 rows from 2,000
    prompt rows, or 1,000 with YOCO (`DeepSeek4RuntimeModel.PipelinedPromptChunkRows`, with the grid it was chosen from).
  - Not validated: real weights on ggml_vulkan (the VM's Vulkan ICD exposes no instance entry point; synthetic fixtures
    only); the TensorAgent catalog entry (no 512 GB device); direct-CUDA TP 4 runs but slowly on this VM (decode 5.2 tok/s,
    every exchange host-staged; the legacy refused it), a follow-up.
* **Docs.** The V4.1 card (+ zh-cn) was rewritten for the runtime; the env matrices, USAGE, FEATURES, MODEL_DOWNLOADS,
  PROJECT_STATUS, DEVELOPMENT, PAGED_ATTENTION, the capability reference, benchmarks, qwen38-flash-next (+ zh-cn) and the
  website were swept; `deepseek41_validation.md` stays as a dated record of the removed engines.

## 8. Decisions

Decided by the coordinator on 2026-12-02/03 (binding for every stage): D1-D15 as recommended, with D3's fallback (an
expert-only placement becomes a runtime TP variant for every MoE family, never a DeepSeek switch), D8 removing
`TS_DSV41_ENGRAM_DEVICE` (automatic placement only, Engram priced like experts), D12 ported onto the runtime's distributed
groups (stop and estimate if the extension is far larger than a few agent-days); no CPU lanes on the VMs (CI compares
linux-x64 against the arm64 frozen lanes within the provisional bound, justified from the PR's CI run); the VM agent froze
the synthetic `ggml_cuda`, `ggml_vulkan` and `cuda` lanes.

| # | Decision | Recommendation (decided as recommended) |
|---|---|---|
| D1 | Raw ring geometry: the runtime's `128 + 512`-row rings (512-row prompt steps) or the legacy's `pad256(128 + ubatch)` with ubatch 256 (V4.1) / 1024 (V4) | **Measure in S5, choose per backend** (Glimmer D1's rule): keep the runtime's unless prefill is > 2% slower on a lane; a family hook sets the step width in a DEFAULT CHANGE commit |
| D2 | V4 `--tp` (legacy refuses) | Removed (D16). Was: **Enable** through per-rank graphs (a SharedRuntime contract cannot declare less); validated in S8 on 4x A40 with the 0731 checkpoint |
| D3 | V4.1 `--tp` changes from routed-experts-only TP to full per-rank TP | **Full TP**, gated against the legacy's `--tp 4` speed and its LS-vs-TP KLD; if the PCIe/SYS boxes make full TP slower than legacy's expert-only exchange, an expert-only placement is a runtime TP variant for every MoE family, not a DeepSeek switch |
| D4 | Metal and MLX as new lanes (legacy: Metal behind a switch with arch ops on the CPU; MLX none) | **Yes, both**, with synthetic gates only: neither real checkpoint fits a 48 GB Mac (V4 0731 UD-Q2_K_XL is 97 GB). Optional real-weight proxy: the "1017-lite" layer subset (`eng/validation/dsv41-truncate-gguf.py`). Needs the Metal `QuantRound` kernel (S1) |
| D5 | YOCO (legacy V4.1 default on, keep 140, approximate: ppl 2.4820 -> 2.4970, t = 4.85; pp8192 x1.67 with TP) | **Port it (S3) with the legacy's default and knob** (`TS_DSV41_YOCO_KEEP`, the one DeepSeek knob that survives: an algorithm parameter of this model, not a per-family copy of a generic concept); gates compare like with like. Flag the quality cost to the user as a separate default question. **Owner, 2026-12-10: the default stays on** (keep 140; about +0.5-0.6 % ppl for about half the long-prompt prefill; `TS_DSV41_YOCO_KEEP=0` for the exact path) |
| D6 | Engram under TP | **Row-sharded tables** across ranks + the block's all-reduce (each rank holds 1/T of the rows; replication cannot fit) |
| D7 | KV dtype | **F16 as legacy** (the V4.1 caches already hold FP8/FP4-rounded values); q8_0/q4_0 stay refused with the legacy's message; a follow-up may measure q8_0 for the raw ring |
| D8 | Retired switches (§9) | **All DeepSeek switches retire through the removed-names registry** except `TS_DSV41_YOCO_KEEP` (D5); loader knobs shared with GLM get neutral names |
| D9 | When legacy goes | **S11, after the S10 switch** (Glimmer D2); between them legacy is reachable only through the test seam |
| D10 | Validation weights | V4.1-1017 UD-IQ2_XXS (+Q8_0 DSpark, mmproj BF16) and V4-0731 UD-Q2_K_XL (+DSpark; removed, D16) on the 4x A40 VMs (S0-VM); the Q4_K_M/Q2_K V4.1 checkpoints of 2026-09 are not on the VMs (8x A40 era) and are not re-run unless the user asks |
| D11 | Capabilities the legacy lacked (V4 TP and truncation/prefix rewind, `--n-cpu-moe` on `cuda`, continuous batching on `cpu`, V4.1 DSpark/YOCO on `cuda`, Metal/MLX, any batch width) | **Turn them on at S10**, each with its gate; a SharedRuntime contract cannot declare less |
| D12 | V4.1 multi-node TP (legacy `TSGgml_Dsv4LoadModelDistributed`) | **Port onto the runtime's distributed groups if they cover graphs; otherwise declare a gap** (`MechanismSupport.None` with the reason) and ask the user: VM-to-VM TCP does not work here, so only a relayed correctness run is possible |
| D13 | Legacy defects found in S0 (`LoadVisionEncoder` throws `ObjectDisposedException` on `cpu`/`cuda`; V4 on Metal/MLX not refused; the V4 model card claims `cuda` host experts the contract refuses) | **Do not fix the legacy** (it is the oracle and is deleted); the runtime is right by construction; record them in the doc |
| D14 | `tensorsharp_dsv4_kernels` / `Dsv4Kernels` names after the deletion (they serve every MoE family on direct CUDA) | **Keep the module name** (a rename forces a PTX regeneration and touches 25 tests for no behaviour); rename the C# helper `Dsv4CudaEngine.Ptr` only |
| D15 | Inkling 2's `FamilyBlockDrafter` vs the generalized shared drafter | **Leave Inkling 2 as is in this series**; move it onto the family-block backbone later if it fits (user rule: one implementation per algorithm) |
| D16 (user, 2026-12-04) | DeepSeek V4 (`deepseek4`, the V4-Flash-0731 checkpoints) is a legacy model: "请直接删除所有关于这个模型的代码，选项，配置和开关" (delete all of its code, options, configs and switches) | **Deleted** (stage RV4). Only V4.1 (`deepseek41`, the 1017 included) migrates; V4.1's legacy goes in S11. Consequences: the `deepseek4` descriptor goes and `ModelArchitectureRegistry.RemovedArchitectures` refuses a `deepseek4` GGUF at load (exit 2, one line: V4 support removed, V4.1 supported; no fallback); V4's chat protocol and renderer (`ChatTemplate.RenderDeepSeek4`; `DeepSeek4OutputParser` keeps V4.1's DSML form only), every non-DSpark V4 test case, `config/deepseek-v4-flash-0731.json`, the TensorAgent catalog entry, the V4 rows of the regression / release catalogs, the V4 benchmark config and `docs/models/deepseek4*.md` go. V4 DSpark (the `mtp.*` drafter, `Dsv4DsparkFixture`, its goldens and tests, its conversion in `eng/dsv4-dspark-to-gguf.py`) is S6's to remove; its gates read V4's target fixture (`Dsv4SyntheticFixture`), the `v4` / `v4-f32` frozen cases and `DeepSeek4Architecture.CreateRuntimeModel`, which go with it. D2 and V4's lanes, gates and real-weight runs are void; S5, S5b, S6, S8 and S9 dropped V4. No switch retires: every `TS_DSV4_*` name is still read by V4.1's executors (§9). V4-only branches inside the legacy files V4.1 inherits, inside `DeepSeek4RuntimeModel*` (V4.1's base class) and in native code stay until S11 |

**Taken in S3** (stage agent, for the coordinator's review):

| # | Decision | Why |
|---|---|---|
| S3-1 | YOCO's default (keep 140) applies on **every** backend, the managed and direct-CUDA ones included (the legacy's had no YOCO) | one runtime policy (D5's default), not a per-engine accident; gates compare like with like (exact against the legacy's exact on the lanes without YOCO) |
| S3-2 | YOCO is a runtime **row replay** keyed to the forward call, not to the legacy's 256-row micro-batches | the replay start (call end - keep) and the masked window are call-level; the runtime's step geometry (D1) then needs no YOCO-specific width; the legacy's own `@yoco` cases hold (aligned, uneven and one-call prompts) |
| S3-3 | The V4.1 gate allowances 5 and 6 of §6.1 | the trained cache rounding makes outputs step functions (evidence there); the design's F32 bounds assumed agreement to float rounding, which no second implementation of V4.1 has |
| S3-4 | Engram tables: gathered in the graph (quantized `GetRows`) when they total at most 1 GiB or a quarter of the device, else on the host (dequantized F32 rows, the table host-only and warmed) | D8 removed the override; until S8/S9 price the tables in the plan this is the family's rule (host on the 1017's 135 GB table, device on the fixtures); both paths are bit-identical (test) |
| S3-5 | The 4-GPU quality run uses the runtime's **layer split** with the V4.1 stage state (carry + mirrors), not host experts | host experts with the clamp need the seam's kind 4 and lifting S1a's refusal of owned nodes beside host pauses; the layer split needed only family code plus two small runtime hooks |
| S3-6 | The candidate filter's mask across a stage boundary is **refused** (NotSupportedException naming the layers) | it is inactive below 16,384 compressed rows on the released checkpoints (the quality run's 4,608 context never needs it); carrying 2,048 block ids a row is S8's. **Done in S5 (S5-4)** |
| S3-7 | V4.1's attention on ggml_cuda is TensorSharp's exact F32 attention (`GraphAttentionPrecision.ExactF32`, the legacy's kernels and sparse-prefill policy); F32 checkpoints take exact expert, head and indexer-key products too (`ExactFloatRowProducts`) | the one real-weight product whose precision differed from the legacy's; with it the F32 gate passes as written and the runtime's CUDA chunking spread equals the legacy's |
| S3-8 | Real-weight greedy behaviour is judged by the paired teacher-forced comparison against a legacy arm that changes arithmetic (2 layers' experts on the host), not by the 0.05-nat first-parting rule | the legacy's own arms part hard on 8 of 14 texts as soon as their arithmetic differs; the frozen server texts are penalised samples |
| S3-9 | On ggml_cuda the host- and device-gathered Engram placements are compared to F32 rounding on the F32 fixture (bit for bit elsewhere) | ggml-cuda fuses by node order between TensorSharp's own nodes; with fusion off the placements are bit-equal |

**Taken in S4** (stage agent, for the coordinator's review):

| # | Decision | Why |
|---|---|---|
| S4-1 | The slot engine's row-replay call is each request's chunk of a unified step | the legacy's YOCO call was each forward, and the engine forwarded a prompt to it in the chunks it scheduled; a whole-prompt call would need the engine to hand the prompt's end to the model (a new engine contract) for the same quality where a prompt's last chunk is at least 140 rows |
| S4-2 | Compressor rings of window + the raw ring's slack (641-position rewinds), not window + a verify block | the brief's reach (S6's rejections and a re-rendered turn's tail both covered); costs V4-0731 ~190 MB more a slot (V4.1 ~8 MB). If memory is tight at high concurrency, window + 32 rows (13 MB) still serves S6, and prompt-end checkpoints serve thinking turns |
| S4-3 | Truncation granularity 1 for both families (the design said lcm of the ratios) | the runtime's compressor rings are addressed by position: a rewind to any target is exact (tested at odd targets); the lcm was the legacy's limitation |
| S4-4 | Raw keys attended in 256-cell multiples by position; compressed rows in 16-row multiples | a request's arithmetic must not depend on its slot's capacity (pooled or fresh slots of other sizes moved Q8 logits by 1e-2); the S2/S3 gates keep their verdicts |
| S4-5 | DeepSeek's prefix cache: class P, `ModelDecides`, prompt-end checkpoints at the whole prompt | thinking turns rewind past the answer: from the end state where the rings reach, else from the prompt-end checkpoint (a slot copy, its rows not shared: ring caches cannot share rows) |
| S4-6 | The MLX content-independence gate bounds host-routed expert products (V4's hash layer, prompt steps past 16 rows) by MLX's 2.7e-2 | a per-expert run's shape follows the companions' routes (rounding, not a leak); device-read routes (V4.1 decode) stay bit for bit. S5 may give given routes MLX's device path |
| S4-7 (coordinator) | Real-weight C = 4 / 8 concurrent == sequential on ggml_cuda: equal, or the first parting a near-tie (<= 0.05 nat on the raw teacher-forced logits, both arms plain greedy); a first parting above that is a bug to investigate, not an allowance; the legacy's own arm is context, not the bound; synthetic content independence stays bit-exact | the IQ2 / Q2 checkpoints part greedy texts at near-ties under any change of step shape; a larger parting means the arithmetic itself moved (S4-11 is what one was) |
| S4-8 (coordinator) | "A reused turn is greedy-equal to a fresh run" is gated with YOCO off (keep 0); YOCO-on reused turns are judged by the quality gates, their parting stats reported beside the legacy's; the call-boundary dependence goes into the user's D5 question | YOCO's approximation follows the forward calls (S4-1): a reused prefix + a tail call is a different approximation from one whole-prompt prefill, for the legacy as for the runtime |
| S4-9 (coordinator) | Keep the 641-position compressor-ring reach (S4-2); it counts in S9's memory gate (<= legacy + 5% at the same context and slot count), and S9 trims it if over | S6's rejections and re-rendered turns need the reach; the cost is V4-0731's (~190 MB a slot) |
| S4-10 (coordinator) | Merges: S3 cherry-picks 8b80d41e + 9b5b26da and re-runs its real-weight verdicts; then wip/dsv41, wip/dsv4-serve and S7's branch merge in that order, the full suites at the merged head. The S0 driver's sampling (dsdrv sent only temperature 0: the server's top_k 40 / top_p 0.9 / repeat_penalty 1.1 applied) is documented by the baseline agent, with no legacy re-runs | the pipelined-prompt fixes change S3's layer-split runs; S4's serving runs send plain greedy requests (s4drv `GREEDY`) |
| S4-11 | Every float projection's rows exact where a backend's product changes precision with the step's row count: `ExactFloatRowProducts` takes F16 / BF16 matrices too (each column its own mat-vec over F32 activations); V4 declares it on ggml_cuda, V4.1 on every GGML GPU backend (as S3 had it) | the first real-weight concurrency arm parted at 0.2-1.2 nat (S4-7's bug): on ggml_cuda an F32 product of 4+ rows runs on TF32 tiles (1-3 rows: F32 mat-vecs) and a BF16 product of 2+ rows rounds its activations to BF16 (the 1017's compressors and indexer projections are BF16), so a request's arithmetic followed its companions'; content independence was bit-exact throughout. V4 on Metal / Vulkan keeps the legacy's products (coordinator, S4-Q5: exact there moved V4's frozen Metal gates to 1e-3 .. 4e-3, and the synthetic content independence holds within the near-tie rule; V4's real-weight concurrency on ggml_vulkan stays open for S5 / S8). The rule stays if its cost is within the x0.98 ABBA band (prefill, C = 4 / 8 decode on ggml_cuda layer split 4); otherwise S5's first item is a TensorSharp-owned batch-invariant BF16 / F16-weight x F32-activation kernel (fixed per-row reduction order at any row count, weights read once per tile): measured prefill outside the band (V4.1 0.964 / 0.979, V4 0.973 / 0.925 at 2k / 8k), decode within (0.994-1.004): S5's kernel item |
| S4-12 | On ggml_cpu an exact F32 attention (`GraphAttentionPrecision.ExactF32`, V4.1's) of a single query row runs as explicit F32 products (K and V widened, each score one dot product, the masked softmax with sinks each row's own, the values one dot product an output) instead of ggml-cpu's flash attention | ggml-cpu splits one query row's 512+ keys across the pool's threads and reduces the partial softmaxes, and the CPU runtime picks the pool by the step's width (`cpu_pool_for_step`: <= 4 product rows on the decode pool, 16 threads on an M5 Pro; wider steps on the prompt pool, 17): V4.1 decoding alone and 8 a step answered 2.04e-1 apart at the default thread counts (bit-equal under any forced count), now bit for bit. Prompt rows keep ggml's attention (per row there). V4's attention (not ExactF32) keeps ggml's: its decode rows over 512+ keys still follow the pool on ggml_cpu (no gate covers it; S5 with the pools) |

**Taken in S5** (stage agent, for the coordinator's review):

| # | Decision | Why |
|---|---|---|
| S5-1 | A one-row step pools one compressor block at every position, into the cache row of the block its row is in | the decode steps between block boundaries share one graph and advance; a traced step's logits are unchanged bit for bit (that row is attended by no row before its boundary step writes it again) |
| S5-2 | ExactRows: one reduction order fixed by K (2,048-input parts, 32 fmaf lanes on input pairs, shuffle-down tree, parts in order) for every column count, decode rows included, on a TensorSharp-owned ggml_cuda node | S4-11's property (a request's row computes what it computes alone) at a weight read once a tile of columns instead of once a column (the 1017's router, 7.5 MB F32, had been read 512 times a 512-row step); the launch shape never changes the bits (tested at 1-37 columns against the order in C#) |
| S5-3 | Compressed rows read in 256-row multiples on ggml_cuda only | ggml-cuda's D=512 flash attention needs n_kv % 256 (V4's explicit F32 fallback was the slow path) and decode graphs change 16x less often; the Mac lanes' frozen numbers stay |
| S5-4 | V4.1's candidate filter crosses a layer split's stages: the candidate source's pooled block scores [blocks, count] ride the stage extra (records of the mirror rows' width, source field -1); a later stage's index layers keep the same best blocks of them (S3-6's open item, moved from S8 to S5 by the coordinator: the 16K bench on ggml_cuda ls4 aborted there) | the scores are what the source's TopK + TopKMask read, so the later stage's mask is the source's bit for bit (staged == one device on the sparse case at five stages, YOCO on and off); the block ids alone could not drop a block of -inf rows as the mask does |
| S5-5 | Wide multi-row TopK on ggml_cuda runs TensorSharp's kernel, ties to the lower column | ggml's CUB segmented sort waits on the host mid-graph (pipelined stages serialized); the IR's TopK promises descending ids and the families' comments a tie to the lower id, which the kernel gives (ggml's sort did not guarantee it) |
| S5-6 | GGML layer splits hand stage rows over on the devices, for every family (page-locked staging and events as CudaStageLink's; no peer path, S5-10) | the host round trip per stage cost more than its bytes (the next stage's ~1.4 ms graph launch waited for it) |
| S5-7 | V4.1's decode attention on ggml_cuda gathers its selection's rows | the legacy's arithmetic for decode (KGATHER); attention cost flat in the context; summed in another order (goldens and the real-weight paired NLL decide) |
| S5-8 | ggml_cuda's own fusions for DeepSeek's MoE (swiglu_clamp lowering, route weights ordered first, backend fusions on) | the legacy's fused swiglu-clamp and MoE top-k had become 10+ small launches a layer; ggml-cuda already carries DeepSeek V4's top-k MoE (sqrt-softplus) and clamped-GLU fusions, which only needed llama.cpp's node order and op. Values: the same arithmetic; the fused top-k normalizes in its own order (real-weight paired NLL decides) |
| S5-9 | Device work a ggml_cuda graph leaves queued is ordered by events before any host upload into memory it may still use: one-shot graphs by a per-device event (marked by a queued kept run and by a hand-off copy out of one-shot memory, waited before uploading and in the reused allocator), replaying graphs by their fence re-recorded after a hand-off | 13f58ade's queued return assumed the next graph's uploads went in the device's stream order; `ggml_backend_tensor_set` uses another stream. The wait costs only where a device starts new one-shot work before its previous work ends (the next chunk's first stage). The alternative, V4.1's stage extra back through the host (`StageExtraOnDevice` false), would only have hidden the race for V4.1: every family's stages return queued since 13f58ade (Qwen 3.5's DFlash2 NaN) |
| S5-10 | ggml_cuda's stage links never enable peer access: every pair crosses through the reused page-locked buffer | the peer self-test they ran at the process's first hand-off (peer access enabled both ways while the first stage's work was in flight, a round trip, disabled again when it failed) corrupted that stage's results on the A40 VMs, whose pairs report peer access and fail the round trip: Qwen 3.5 over two stages gave NaN prompt logits in 4 of 6 and 2 of 3 processes whose first CUDA work it was, 0 of 10 with the probe skipped; initcheck found no uninitialized read. The A40s took the staged path anyway, so their speed is unchanged; a machine whose pairs pass the round trip loses peer copies for GGML layer splits (main's GGML split crossed through managed arrays). Alternative for later: one self-test at mesh setup with every device idle, the result cached. The direct-CUDA executor's CudaStageLink probes the same way (its first test failed once in ten): S5b |

**Taken in S7** (stage agent, for the coordinator's review):

| # | Decision | Why |
|---|---|---|
| S7-1 | BF16 activation rounding is `Cast` to BF16 and back (not a new `QuantRound` mode) | GGML lowers it to the legacy's own `ggml_cast` pair (no owned node, no graph split); the tensor executors hold BF16 values in F32 storage |
| S7-2 | `MulMat` gains the operand-precision slot (`SrcPrecision`) | the legacy encoder asked ggml for F32 operands; ggml-metal otherwise runs F32 x F32 products on its tensor-API kernels, 8.8x the legacy lanes' own BF16-tower spread |
| S7-3 | Where F32 products round their operands (MLX on M5 to TF32, ggml-vulkan to F16) a BF16 tower's attention probabilities enter the values' product as BF16 hi + lo (`SplitsProbabilities`); ggml_cuda multiplies exactly instead (S7-7) | MLX without the split sits 4-10x further from the legacy (1.7e-1 vs 1.8e-2 summed 1 - cos); Vulkan's BF16 towers 7.7e-4 without, 1.7e-4 with (bound 3.8e-4); on ggml_cuda the split cost 1.3-2.1x and still missed the chart, the exact product is bit-equal at 0.92-0.99x |
| S7-4 | The vision lanes the legacy never had (managed, MLX, direct CUDA, and `ggml_vulkan`, where the legacy encoder refuses the backend) are held to the legacy `ggml_cpu` lane's frozen cases | the S2 allowance-4 rule (a new lane against a frozen one, at the recorded cross-backend median) |
| S7-5 | A forward call that carries media runs YOCO exact (the shared row replay replays nothing in it) | the legacy's rule, now enforced for any family with a row replay |
| S7-6 | The real-weight tower gate is the spread rule (summed 1 - cos <= 1.25x the legacy's own widest cross-lane spread on the same images), with equality expected where the runtime runs the legacy's kernels | `ggml_metal` and `ggml_cuda` reach equality on all six images; the CPU lane (TensorSharp's ARM64 BF16 product), MLX and Vulkan (rounded operands) cannot be equal by construction, and the legacy's own lanes sit 1.9e-2..2.8e-1 apart |
| S7-7 | On ggml_cuda an F32-operand `MulMat` is TensorSharp's exact F32 product (`tsg_matmul_require_f32`), and graphs holding exact products (or a tiled exact attention) are not CUDA-graph captured | the legacy's `precise_matmul`; bit-equal real-weight rows; the capture exclusion fixes an abort wip/dsv41's exact attention also had on replayable prompt-size graphs (d022df3d belongs on wip/dsv41) |
| S7-8 | The attention's score budget is 1 GiB a piece (was 256 MiB) | pieces cost time with exact products (chart 1.19x -> 0.99x on ggml_cuda, 1.18x -> 1.03x on Metal); still a fifth of the legacy's whole matrix, which ran out of memory |
| S7-9 | Real-weight image answers are compared through the real server on both arms with greedy sampling (top_k 1, top_p 1, repeat penalty 1) | the S0 `dsimg` answers ran with the server's defaults (repeat penalty 1.1); the runtime arm goes through S4's DeepSeekRuntimeHost seam (applied to the VM tree only) |

**Taken in S6** (stage agent, for the coordinator's review):

| # | Decision | Why |
|---|---|---|
| S6-1 | A family-block drafter's stages are layers past the stack (`blk.{NumLayers + s}`), loaded, classified and emitted as the trunk's own | one block emission and one weight path for trunk and drafter (G10); the layer index is the only thing a hook needs to tell them apart; no DeepSeek-only drafter |
| S6-2 | The drafter's ring is the shared F32 ring with the key as the value (DeepSeek's K=V), the block's keys written into the slots after the anchor; the mask is the window before the anchor plus the whole block, non-causal | the legacy's `build_dspark_*` attention, expressed with the shared ring and mask builders |
| S6-3 | Drafter goldens: `*-fresh` cases (each block after a fresh one-call prefill of a fixed context) hold the drafter; the `dspark` cases' rounds after the first verify are reported, their verify rows gated by §6.1's Q8 rules; F32 twins hold the drafts strictly | the legacy's drafter state is call-shaped (its ring row of a position differs between a 6-row verify and a prompt call by its chunking spread, 2.2e-2 on ggml_cpu Q8, and the next block flips with it); the runtime's is call-independent on ggml_cpu, so only a fresh call is a common reference |
| S6-4 | A verify over states rewound by position takes no snapshots | DeepSeek's compressor rings and Engram history keep every row by position (S4's class P): the kept prefix is a position rewind |
| S6-5 | V4.1 keeps YOCO with a drafter whose targets are after the replay layer (the legacy's rule), a speculating prompt chunk is a row-replay call, a verify is never cut | the legacy's behaviour, and the real 1017 drafter (targets 37-39 > replay layer 20) keeps YOCO on |
| S6-6 | The drafter runs on the head's stage of a whole-layer split, which the balance keeps for it: its bytes weigh there and no stage starts after its first target; TP and multi-node pipelines are refused, named | the real 1017 drafter (7.6 GB) left the last A40 no memory for its programs at the legacy's placement (every DSpark request failed: cudaMalloc on device 3) and, weighed there, could have pushed a target off it; carrying features across stages, and per-rank drafters, are S8's |
| S6-7 (coordinator: accepted 12-04, on this evidence) | The managed lane's lossless tie is 0.1 of the largest logit | the managed executor's multi-row products round apart from its one-row ones: on the V4.1 fixtures a 6-row verify window's rows are up to 2.2e-2 of the largest logit (relL2 1.9e-2) from the decode rows of the same tokens (5 prompts x 6 rows), and a near-tied route can flip on that. Over the checks' 24 tokens DSpark is plain greedy within the tie on every managed case. Past them (48 tokens, 5 prompts) two streams part at near-ties (the DSpark token the plain runner-up, 4.4e-3 and 1.35e-2) and one at 0.153 with a third token: there every window width of the runtime's one-call forward (1, 2, 4 or 6 rows after the 36-token context in one call) gives the DSpark token, and the decode-step context differs by 0.54 of the largest logit at that row - the context's call shape (one call vs 14 decode steps), not speculation, decides it; ggml_cpu (row-invariant products) parts the same streams only at near-ties (1.15e-2, 7.7e-3). The tie covers the checks' horizon; a longer managed stream follows its call shapes |
| S6-8 | Host experts with DeepSeek's clamped SwiGLU are `MoeHostExperts` activation 4 (fp[1] the limit), computed by the host kernels at `swiglu_limit`; no accelerator tier serves a clamped layer | brief item 4: the legacy's V4.1 DSpark placement is `--n-cpu-moe 2`; the tiers' gated products have no clamps (as for GPT-OSS's activation 1) |
| S6-9 | On ggml_cuda a graph with TensorSharp's own nodes and host-expert pauses runs its segments on the fused-op backend | the owned nodes (QuantRound, PoolMax1d, exact F32 attention / products) run only there; same stream, so the pauses' reads and writes stay ordered |
| S6-10 (coordinator: accepted with conditions; closed 12-04, S6-14) | A qualified greedy request's family-block drafter runs without the cost governor (`SpecGreedyScheduleIsTimingFree`) | the coordinator's determinism gate: the governor's wall-clock verdicts choose which steps verify, and on the GPU lanes the text follows that choice (S0: identical schedules gave identical texts, the legacy's did not); sampled requests keep the governor. Conditions: determinism met (7 sends a prompt identical on V4.1; the legacy 2/4/1/5/2 distinct), with it on the runtime's DSpark never fell below its own plain (x1.03 at worst, the low-acceptance probe included). The perf condition became text-matched on 12-04 (the engines' greedy texts differ, so per-prompt speed on them is not comparable): acceptance over the legacy's own texts equal within near-ties, and each step's cost (the plain step, a verify of k drafts, the draft) >= the legacy's x0.98 - see "Text-matched DSpark gate" in §7.6. Other families' greedy speculative text also follows the governor's timing on GGML GPUs; the flag stays opt-in (DeepSeek) - a follow-up question for the user. Closed on S9's balance (S6-14): acceptance, rebuilds and admission met; the trunk's per-step gap is S5's |
| S6-12 | (moot, 12-04: V4 left the project; its 0.35 engine tie on ggml_cuda went with V4's cases) | |
| S6-13 | With a block drafter the decoder's graph cache keeps 64 graphs a whole-layer stage, those past 8 only while the stage's device keeps the memory budget's headroom free (a replayable GGML graph's compute bytes from its census; free less headroom and reservations, signed, so a device inside the headroom from the load keeps 8); a sequence slot short of room releases those graphs (down to 8 a stage) after the kept arenas and the idle slots' device copies, before it refuses. Without a drafter 32 in all, as before | the 12-04 diagnosis of the DSpark per-step gap: a DSpark request steps through a window of every width on every stage, and one budget of 32 for all stages evicted them between uses, so 60-70% of the steps traced and compiled their graphs again (+30-50 ms each; a replayed one-row step costs what plain decode does). Bounded by bytes because the cached graphs hold device memory (coordinator); on VM1 the kept graphs left a second concurrent request's slot 880 MB short until the slot admission released them |
| S6-14 (coordinator, 12-04) | S6-10 closes on acceptance, rebuilds and admission; the per-step trunk gap goes to S5 | on S9's balance with 256-row views (§7.6, "S6-10 closed"): acceptance within 0.02 of the legacy's over its texts, no DSpark step builds after the first requests (18 / 18 / 12 / 21 graphs kept, the second stage included), two requests admitted at once. What remains is kernel speed with every graph replayed, S5's: the plain step 38.6 vs 34.6 ms, a verify of 1-5 drafts 49.7 / 60.6 / 71.3 / 83.3 / 89.2 vs 45.5 / 56.0 / 65.9 / 75.8 / 82.9 ms, the draft 6.1 vs 5.4 ms, plain decode 38.2-38.9 vs 34.3-34.9 ms (VM1, ggml_cuda --layer-split 4 --n-cpu-moe 2) |

**Taken in S9** (stage agent, for the coordinator's review):

| # | Decision | Why |
|---|---|---|
| S9-1 | The shared loader uploads every file-backed weight it preloads straight from the model files (GGML discrete backends and direct CUDA), for every family | the legacy DeepSeek loader's measured algorithm (contiguous per-thread ranges, 12.5 GiB/s on the A40 VMs' local disks) belongs to the loader every family shares (design §3.14); the bytes on the devices are the same, only how they get there changes; the mapping is never touched, so nothing the device holds stays resident in the process |
| S9-2 | On the discrete GGML backends the runtime makes a layer's routed experts resident at load (after the plan), not at the first step that binds them | a lazily bound stack was copied out of the mapping inside the warm-up's first step (V4.1: 61 s; V4: 31.5 s) and its pages stayed resident; a device that cannot allocate is now an error at load, naming the weight |
| S9-3 | Whether a host-only table is copied into process memory is the family's declaration (`CopiesHostOnlyTables`); DeepSeek V4.1 keeps its Engram tables mapped | Flash Next measured its 28.8 GB PLE copy faster on a 50 GB cgroup and keeps it; V4.1's 125.9 GiB copy was memory nothing can reclaim in a 200 GB container (the legacy kept the mapping) |
| S9-4 | The load's page-cache rule is the legacy's automatic one (drop an uploaded range's cache when the whole load's upload + host-mapped bytes + 8 GiB exceed the host allowance), without `TS_DSV4_LOAD_DROP_CACHE` | D8 (no new switches; the variable retires with the legacy); judged over the whole load, as the legacy's single pass did |
| S9-5 | Where the page cache keeps the load, the device-bound experts are read into it in the background from the moment the weights are mapped | the experts' upload only starts after the GGML plan; the prefetch lets it follow the disk instead of starting the disk: V4 0731 experts 6.7 -> 6.0-6.2 s; on V4.1, whose 126 GiB Engram table does not fit beside the experts, the first ~45 GiB |
| S9-6 | DeepSeek's kernel warm-up prompt is its ring step (512 rows), not 2,048 tokens | the default ran four identical 512-row steps (3.4-3.8 s on four A40s); the allocators and kernels reach the step's shape at the first: 1.5-1.6 s instead of 3.4-3.8 |
| S9-7 | Readiness is gated as cold launch to the first token of the first request (ready + the first 512-token prefill), page cache evicted, each side in its default Engram warm (background on both for V4.1), <= legacy x1.05; ready alone is reported beside it | coordinator 12-04: gating ready alone against S0's synchronous warm was rejected; measured x0.89-0.95 (gc ls4) and x0.99 (cuda ls4) |
| S9-8 | The runtime process's ~1.45 GiB more anonymous memory is fixed overhead (the .NET GC heap +0.78, native malloc +0.20, other anonymous mappings +0.47); the host-memory gate is <= legacy + max(5%, 1.5 GiB) | coordinator 12-04, on the smaps + [gcinfo] breakdown; it does not grow faster than the legacy's with slots (C=4 +0.43 vs +0.56) or context (16K +0.10 vs 0) |
| S9-9 | On GGML (TP 1) the expert plan runs before the file-backed weights' residency and one GgmlWeightFiles batch takes every weight; each device's new copies are slices of a few shared buffers | approved option (c): one pass as the legacy's; one allocation a weight had cost ~0.9 ms (0.7 s for 791 weights) |
| S9-10 | The shared loader's file reads and page-cache rule are TensorSharp-owned (`tsg_file_reads.h`, `tsg_load_page_cache.h`); the dsv4 headers alias them until S11 | coordinator 12-04: no shared code depends on `dsv4_*` |
| S9-11 | A prompt-width offloaded layer whose stacks exceed 512 MiB streams to a discrete device a group of experts at a time (routes compacted, each route's output written to its row, summed in the whole-stack order); every other layout keeps the whole-stack graph | the whole stacks had been leaves of a persistent allocator: ~4.8 GiB more on each hosting stage (legacy 0.45); measured x0.983 / x0.988 prompt at --n-cpu-moe 2 |
| S9-12 | The layer balance weighs a tensor at what its device holds (`LayerBalanceBytes`): an offloaded stack that streams in groups weighs the group's staging, not its stack | weighed whole, V4.1's 7.3 GB of host experts put a layer on stage 1 of four A40s, whose 1.1 GB left fitted no second DSpark slot (the legacy served four); S8 builds its planner fix on it |
| S9-13 | Tests: the host's spare memory a test's model sees is not the machine's (set once by the test assembly; a test opts into the pressure path per flow or per model) | on the Mac every reuse test failed with "reused 0" whenever other programs held the memory |
| S8b-1 | A multi-node pipeline of a graph-only family runs its nodes' stages as graphs; families with per-op layers keep the per-op stage protocol | D12: generic for graph-only families; the per-op families' multi-node verify is per op and validated as it is |
| S8b-2 | A node boundary carries the local stage boundary's payload (stream, carry, stage extra) as header + one body; the replay cut is planned alike on every node | the local layer split's carry and mirrors were already exact; the nodes take the same steps because they run the same calls |
| S8b-3 | Multi-node TP: managed executor first (hierarchical sum through `DistributedTensorParallelGroup`); one local rank a node refused for graph-only families; GGML after S8's exchange mechanics | the rank graphs shard by local ranks; a one-rank node would hold every weight whole (a silent replication) |
| S8b-4 | Serving across nodes mirrors the slot API from the driver; the nodes vote on their slots after structural operations and stop on a difference | memory-driven evictions are per node; a node answering from other rows must not go unnoticed |
| S8b-5 | (Superseded by S8b-7/8.) Speculation on graph nodes refused by name until a graph verify across nodes existed | the per-op distributed verify cannot run beside graph-only nodes |
| S8b-6 | Mac multi-node tests: managed nodes in one process (TCP loopback), GGML nodes one process each (the test assembly's own entry point as the worker) | GGML's native state is per process |
| S8b-7 | DSpark across a multi-node layer split: the drafter on node 0 (the last stage); the nodes vote the drafter's targets and bytes before the layer plan; verifies and speculating prompts run as graphs on every node | the drafter's cut rule, balance bytes and YOCO rule change the plan: a node that weighed them alone split the layers otherwise |
| S8b-8 | The server's batched verify and its commit are slot ops; a slot step's drafter-feature shape is mirrored so workers capture alike | the replay plan reads the request's captures; mirroring the shape keeps every node's rows the same without a per-step collective |
| S8b-9 | Speculation across multi-node tensor parallelism is refused by name (a documented gap) | the driver's drafter follows change its ranks' steps; mirroring them is not built (it hung before the refusal). The legacy refused it too: `ValidateLoad` refused `--draft-model` on any multi-node group ("does not mirror DSpark operations") and `TSGgml_Dsv4LoadModelDistributed` loaded no drafter, so DSpark across a multi-node layer split is new |
| S8b-10 | V4.1's serving-seam descriptor declares the multi-node layer split (and its hybrid) and multi-node tensor parallelism on `ggml_cuda` only (coordinator decisions 12-03 / 12-04) | declare only what the real-weight smoke ran: two processes on one VM, every arm bit for bit its one-process control (TP once S9's Engram mapping let two nodes share the table); S10 carries it into the switched descriptor |

**Taken in S8** (stage agent, for the coordinator's review):

| # | Decision | Why |
|---|---|---|
| S8-1 | The indexer is replicated on every rank, not split by heads | its top-k selection must be every rank's; split heads would need a gather before the top-k for a small layer |
| S8-2 (coordinator) | DeepSeek takes the gathered layout on every layer (`TensorParallelKeepsOneDevicesRows`); other MoE families take it only where the down projection's input does not split into whole quantization blocks | one device's reduction order on every rank: TP answers as one device (managed fixtures bit for bit); the 1017 needs it anyway (IQ3_XXS down, 9 blocks of 256) |
| S8-3 (coordinator) | A KV reset keeps the cached graphs where the device copies stay | the CLI's every request rebuilt its programs (decode 18.8 -> 36.6 tok/s on `--tp 4`); after a reset the steps answer bit for bit as a fresh build's |
| S8-4 (coordinator) | A placement whose rank-graph weights exceed a device's free memory is refused at load (exit 2) | the hybrid had aborted part way through its preload with a CUDA out-of-memory |
| S8-5 | The load planner checks the hybrid gap before the multi-node layer-split declaration | a node of tensor-parallel stages is the hybrid over nodes; a family's hybrid gap must refuse both forms alike |
| S8-6 (coordinator: gate passed 12-04) | V4.1's hybrid is served after the paired NLL gate (the table in §7.8); ggml_cuda placements are compared by that gate, not bit for bit | `--tp 4` and `--layer-split 4` differ by relL2 0.07-0.17 on the first prompt row (ggml-cuda's kernels by shape); the managed fixtures hold every placement bit for bit |
| S8-7 (coordinator) | x86 managed products: a rank's rows take the whole product's path (`RowShareOf`), and edge tiles round as full tiles | x86 CI compares the managed ranks with one device bit for bit, as ARM64 does |

## 9. Options and settings

No CLI flag is DeepSeek-specific; the generic flags keep their spelling (`--backend`, `--tp`, `--layer-split`,
`--tp-node-id`/`--tp-peers`, `--n-cpu-moe`/`--cpu-moe`/`--cpu-moe-threads`, `--draft-model`, `--spec-*`, `--mmproj`,
`--kv-cache-dtype`, `--think`); `--tp` on V4.1 changes meaning (D3) and V4 gains it (D2). Environment variables (all read
sites in [§2](#2-inventory-and-gaps)'s engines); "removed" = an entry in `RemovedCliFlags.RemovedEnvironmentVariables` whose
advice names the replacement, added in S11 once no source file reads the name (done) (`NoSourceFile_StillReadsARemovedEnvironmentVariable`):

| Variable | Today | Action | Replacement / advice |
|---|---|---|---|
| `TS_DSV41_YOCO_KEEP` | V4.1 YOCO keep (140; 0 off) | **kept** (D5) | read by the runtime family; still refused where YOCO cannot apply, with the legacy's message |
| `TS_DSV4_UBATCH` | prefill micro-batch | removed (S11) | the runtime's prompt step width (family hook, D1); scheduler budgets `TS_SCHED_*` |
| `TS_DSV4_THREADS` | CPU threads | removed (S11) | `TS_CPU_THREADS` (managed), the ggml CPU thread setting of the runtime |
| `TS_DSV4_PERF`, `TS_DSV4_NODE_DUMP(_LIMIT)`, `TS_DSV41_TRACE_DIR`, `TS_DSV4_CPU_TRACE_DIR/_NT`, `TS_DSV4_CPU_DEBUG`, `TS_DSV4_CUDA_TRACE_DIR/_DEBUG/_SYNCDBG`, `TS_DSV41_VISION_TRACE_DIR` | observers of deleted engines | removed (S11) | the runtime's node profile / step census and `ForcedLogitProbe` (nothing would implement a DeepSeek-only trace; Glimmer D8) |
| `TS_DSV4_VRAM_RESERVE_MB`, `TS_DSV4_GRAPH_CACHE`, `TS_DSV4_GRAPH_CACHE_HEADROOM_MB` | native reserve / graph LRU | removed (S11) | runtime device budget (`GpuMemoryBudget`) and graph caches |
| `TS_DSV4_FUSED`, `TS_DSV4_FA`, `TS_DSV4_GATHER`, `TS_DSV41_SPARSE_FA`, `TS_DSV41_COMPACT_RAW_GATHER`, `TS_DSV41_MQA_DECODE` | kernel/path selectors | removed (S11) | "the runtime picks the faster kernel per device (measured)" |
| `TS_DSV41_ALLOW_NON_CUDA_GPU` | Metal/Vulkan opt-in | removed (S11) | "not needed: V4.1 runs on every GGML backend" |
| `TS_DSV41_KV_MIRRORS`, `TS_DSV41_TP_HOST_TOKENS`, `TS_DSV41_HOST_LANE`, `TS_DSV41_LOOKAHEAD` | layer split / TP / host-lane internals | removed (S11) | runtime placement, host experts read-ahead (`--n-cpu-moe`) |
| `TS_DSV41_REWIND_CHECKPOINT` | native shadow rings | removed (S11) | runtime checkpoints |
| `TS_DSV41_RETAINED_CACHE_MB` | native slot retention budget | removed (S11) | `TS_RETAINED_FUSED_CACHE_MAX` and the prefix cache budget |
| `TS_DSV41_ENGRAM_DEVICE` | Engram placement override | removed (S11) | the runtime's placement plan (Engram priced like experts); D8 asks whether a generic "table placement" override is wanted |
| `TS_DSV41_ENGRAM_WARM`, `_THREADS`, `_RANDOM` | Engram warming | removed (S11) | `MappedTableWarm` policy shared with Flash Next's PLE (generic name if a knob is needed) |
| `TS_DSV41_VISION_BF16_GEMM`, `TS_DSV41_VISION_FA` | vision kernel selectors | removed (S11) | graph tower (faster kernel by measurement) |
| `TS_DSV4_MMAP`, `TS_DSV4_MLOCK`, `TS_DSV4_SPINPOOL`, `TS_DSV4_BUFFER_SHARDS` | managed executor I/O | removed (S11) | the runtime's weight loading |
| `TS_DSV4_LOAD_CONTIGUOUS`, `_LOAD_DROP_CACHE`, `TS_DSV4_WARM_PREAD`, `TS_DSV4_MOE_MMAP` | native loader | removed (S11) | shared loader policy (S9) |
| `TS_DSV4_LOAD_THREADS`, `_LOAD_CHUNK_MB`, `_LOAD_STATS` | native loader **and** `CudaWeightArena` (GLM engine) | renamed (S11) | neutral `TS_LOAD_THREADS` / `TS_LOAD_CHUNK_MB` / `TS_LOAD_STATS` (one spelling for every family's uploader) |
| `TS_DSV4_SELECT_KEYS`, `TS_DSV4_GEMV_BLOCK` | `Dsv4Kernels` A/B switches (graph executor, GLM) | removed (S11) | always on: no faster path remained to switch to |
| `MAX_CONTEXT` 65536 cap | DeepSeek default | done | runtime per-request slot sizing; `MAX_CONTEXT` keeps its generic meaning |
| `TS_DSV41_TEST_*`, `TS_DSV4_TEST_ENDPOINT_LAYOUT`, `TS_DSV41_ENV_PROBE_*` | native test hooks | died with the code (S11) | - |
| `TS_TEST_DSV41_*`, `TS_DSV41_FIXTURE_*`, `TS_TEACHER_*` | test/tool inputs | died with their tests (S11; teacher tools stay where the VM harness keeps them) | - |
| `TS_DSV41_QUANT_VECTORS` | test input | **kept**: `eng/tests/dsv41-quant-vectors.py` points it at its vectors, and `Dsv41QuantizationTests` rounds them through the runtime's `QuantRounding` for the driver's PyTorch comparison (unset, the test returns at once) | - |

Already removed and unchanged: `TS_DSV41_RETAINED_CACHE`, `TS_DSV4_BF16_MATVEC`, `TS_DSV4_MMA_EXPERTS`,
`TS_DSV4_STAGED_EXPERTS`, `TS_DSV4_DSPARK_CAPTURE`, `TS_DSV4_HC_NATIVE`, `TS_DSV41_TP`, `TS_DSV4_NGPU`, `TS_DSV4_DSPARK`
(-> `--draft-model`). Generic settings DeepSeek uses stay (`KV_CACHE_DTYPE`, `TS_N_CPU_MOE`, `TS_CPU_MOE`,
`TS_CPU_MOE_THREADS`, `TS_HOST_MOE_PIN*`, `TS_HOST_MOE_IO_CACHE_GB`, `TS_MOE_TIER_STATS`, `TS_BATCHED_FUSED_DECODE`,
`TS_RETAINED_FUSED_CACHE_MAX`, `TENSORSHARP_LAYER_SPLIT_DRIVER_STAGE`). Docs swept in S11: `env_var_feature_matrix*.md`
(DeepSeek section), `deepseek4*.md`, `deepseek41*.md`, `deepseek41_validation.md` (kept as a dated record),
USAGE/FEATURES/MODEL_DOWNLOADS/PROJECT_STATUS/benchmarks/PAGED_ATTENTION/qwen38-flash-next (+ zh-cn): done.

V4's removal (D16) retires no name: every `TS_DSV4_*` / `TS_DSV41_*` variable above is read by V4.1's executors, and no CLI
flag was V4's own. RV4 swept the docs' V4 rows and deleted `deepseek4*.md` already.

## 10. Tests

| Class(es) | Today | After |
|---|---|---|
| `DeepSeekFrozenGoldensTests` (new) | files, spreads, legacy reproduces its goldens | + `Runtime*MatchesFrozenLegacy` per lane from S2; the legacy self-checks go in S11 |
| `DeepSeek41ChatTests`, `DeepSeek4ToolCallTests`, `DeepSeek41ToolGrammarTests`, `DeepSeek41ToolHistoryTests`, `DeepSeek41ObservedToolMarkupTests`, `DeepSeek41GrammarTriggerTests`, `DeepSeek41ThinkingBudgetTests`, `DeepSeek41MultiTurnKvReuseTests`, `DeepSeek41ChatReferenceFixtures`, `DeepSeek41ByteFixtureTokenizerTests`, `DeepSeek41AudioInputTests`, `DeepSeek41ResponsesAudioTests`, `DeepSeek41ImageRequestTests`, `DeepSeek41VideoRequestTests`, `DeepSeekTeacherTokenExporter(Tests)` | host side | **stay unchanged** |
| `DeepSeek41VisionTests` (processor oracle, plan limits, projector hint) | host + legacy statics | stay; `ResolveVisionBackendName` rows move to the runtime family |
| `Dsv41EngramDataTests` | model semantics | **stay** (the class stays) |
| `DeepSeek41ThinkingTurnReuseTests`, `DeepSeekSlotRetentionTests` (policy), `DeepSeek41SchedulerCapacityTests` | engine/fake + 1 native-fixture test | **port** to the runtime family (the native-fixture test on the frozen fixtures) |
| `Dsv41PrefillSplitTests` | legacy native, CI | **port**: the runtime's aligned-chunk bit-equality on ggml_cpu/ggml_cuda |
| `DeepSeek41ArchitectureTests`, `DeepSeek41KvCacheDtypeFixtureTests`, `DeepSeek41DistributedTests`, `DistributedNativeArchitectureGateTests`, `TensorParallelSupportGateTests`, `ExplicitModelParallelismTests`, `ModelLoadRefusalTests`, `HostLoadRefusalProcessTests` | descriptor/refusal rules (+ legacy ubatch) | **rewrite** for the SharedRuntime contract (refusal wording kept where the behaviour is) |
| `DeepSeek41DsparkIntegrationTests`, `DeepSeek4NativeSpecBoundaryTests` | native DSpark (Python fixture, env-pinned) | **die**; their behaviour is in the frozen `dspark` goldens and S6's lossless tests |
| `DeepSeekNativeRetentionFixtureTests`, `DeepSeekSequenceReleaseTests`, `Dsv41CpuExecutorTests`, `Dsv41QuantizationTests` (vectors move to the `QuantRound` conformance test), `Dsv41CombinedEngramFixtureTests` (layout equality ports), `DeepSeek41ManagedExecutorLayoutTests`, `Dsv41MetalCpuLaneTests`, `DeepSeek41PrefillDefaultsDocsTests`, `DeepSeek4LoadStageDocumentationTests` (its `RepoRoot()` helper moves first: three other classes call it) | legacy internals / drift guards | **die** in S11 (drift guards rewritten for the surviving names) |
| `Dsv41CudaEngineParityTests`, `Dsv41CudaSlotTests`, `Dsv41CudaDistributedTests(+HandOver)`, `Dsv4CudaEngineLoadTests`, `CudaF32GemmPrecisionTests.Dsv4Engine_*` | direct-CUDA engine | **die**; the runtime's CUDA lane takes the frozen `cuda` goldens |
| `Dsv4DenseFast*`, `Dsv4DenseRowInvarianceTests`, `Dsv4ExpertKernelTests`, `Dsv4RouterKernelTests` + the 13 `Cuda*`/`Q80*` kernel classes | shared kernels | **stay** (re-point `Dsv4CudaEngine.DenseMatMul` uses at the executor) |
| `Dsv41SyntheticModelBuilder` | 1017-shaped in-process builder | **stay** (its `Encode` is used by Gemma 4 / MLX tests); becomes the runtime's 1017-shape fixture |
| `ServingContractConformanceTests`, `SharedRuntimeConformanceTests`, `PrefixCacheFamilyCoverageTests`, `PrefixCacheContractConformanceTests.Models`, `KvStateFingerprintNonEmptyTests`, `TextLoraPlanTests`, `GgmlBackendPinGateTests`, `EnvVarMatrix` | lists | **edit at S10/S11** (remove from `LegacyBespokeFamilies`/`KnownGaps`, add the dedicated runtime suite) |
| native `tests/dsv4*`, `tests/dsv41*` (22 files) | legacy native | **die** with the code; the quant vectors survive as `QuantRound` conformance |

S11 as done (where it differs from the plan above):

* **Dropped, not ported.** `Dsv41PrefillSplitTests` and `DeepSeekSlotRetentionTests`, and the `ResolveVisionBackendName`
  rows of `DeepSeek41VisionTests`, have no runtime counterpart: the runtime has no native slots or backend-name mapping,
  and its chunking is reported per lane (`DeepSeek41RuntimeGoldensTests.RuntimeChunkingSpread*`), not held to bit
  equality.
* **Ported.** `DeepSeek41ThinkingTurnReuseTests` runs its native-fixture test on the runtime (the managed `cpu` backend,
  the frozen `v41` fixture). `KvStateFingerprintNonEmptyTests` loads the real fixture, and
  `PrefixCacheContractConformanceTests.Models` runs the conformance script on it.
* **Kept, re-pointed.** `Dsv41QuantizationTests` checks `QuantRounding` (its vector file stays). `Dsv4DenseRowInvarianceTests`
  composes its own dense route from the shared kernels: re-pointing it at the executor needs a CUDA box.
* **Native.** 16 test files die. `dsv41_engram_io_test` now covers the I/O pool alone (CTest `host-io-pool`) and
  `dsv41_quant_test` covers `QUANT_ROUND` and `POOL_MAX_1D` (CTest `deepseek41-activation-quant`). `dsv41_sparse_fa_test`,
  `dsv4_exact_read_test` and `dsv4_file_warm_test` (CTest `host-file-warm`) and the warm benchmark stay.

Removed with V4 (D16, stage RV4): `DeepSeek4ToolCallTests` (V4's DSML form), the `v4` / `v4-f32` rows of
`DeepSeekRuntimeServingTests`, the V4 theories of `DeepSeek4RuntimeGoldensTests` (now a static holder of the section 6.1 gates
the V4.1 classes and S6's DSpark gates run), the V4 legacy self-checks of `DeepSeekFrozenGoldensTests` (but V4 DSpark's), and
the `deepseek4` rows of the conformance lists; `DeepSeek41ArchitectureTests.DeepSeekV4IsRefusedAtLoadAsRemoved` and a host
process test hold the refusal. V4 DSpark's tests and the V4 golden data they read go with S6's removal of V4 DSpark.

## 11. Hardware, risks and open questions

* **Mac** (M5 Pro 48 GB): every synthetic lane (cpu, ggml_cpu, ggml_metal, MLX); no real DeepSeek checkpoint fits (D4).
  Never two `dotnet build`s at once; real-weight runs are not possible here.
* **VMs** (2x (4x A40 46 GB), CUDA 13.2, driver 595, Vulkan ICD, 200 GB cgroup, no VM-to-VM TCP): every real-weight gate;
  one VM runs suites while the other measures. 4x A40 is half the 8x A40 the 2026-09 records used: V4.1 needs host
  experts and a host-mapped Engram (125.9 GiB Q5_K table) at UD-IQ2_XXS, so its numbers are not comparable with the docs'.
* **Risks.** (1) The runtime's masked dense attention over `[ring | compressed]` before S5's fused sparse attention may be far
  slower at long context on CUDA (legacy's owned sparse prefill was the 8K win); S2/S3 gates are quality-only, S5 owns
  speed. (2) Full TP on PCIe/SYS A40s may lose to the legacy's expert-only exchange (D3). (3) The 125.9 GiB host Engram on
  a 200 GB cgroup: warming and page-cache pressure dominate load and prefill (the VM baseline will show). (4) Metal/Vulkan
  `supports_op` for the upstream DSV4 ops may reject some shapes. (5) Greedy comparisons on V4.1 are near-tie heavy (FP4
  cache rounding amplifies tiny differences; S0's synthetic greedy tokens part across backends after 6-20 steps), so
  teacher-forced and NLL gates carry the weight.
* **Open questions for the coordinator / VM.** Is V4 `--tp` wanted at all on the user's boxes (D2)? Does the user accept
  YOCO's default staying on (D5; yes, 2026-12-10)? Should the S0-VM job also freeze the synthetic `ggml_cuda`/`cuda`/`ggml_vulkan` and
  linux-x64 `cpu`/`ggml_cpu` lanes (`eng/validation/freeze-deepseek-goldens.sh <lanes>`, seconds each; moot since S11 deleted
  the legacy and the script) - needed before CI
  runs `DeepSeekFrozenGoldensTests` on linux, which compares an unfrozen device with the same backend's arm64 lane within
  a provisional 3e-2? Does the legacy V4 DSpark run on the VMs' `cuda`/`ggml_cuda` with the 0731 drafter (no Mac lane
  covers V4 DSpark)?
