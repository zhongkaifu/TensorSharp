# GLM-5.3 Flash on the unified runtime and tensor executors

Status (2026-12-17): **every stage is done; stage S11 deleted the legacy** (its managed path, the native executor's Flash code and
exports, the direct-CUDA engine, the hold list, the oracle seam, the legacy-only tests, tools and switches:
[§7.12](#712-s11-status-the-legacy-deleted)). GLM-5.3 Flash runs only on `Glm5NextRuntimeModel`; `GlmDsaModel` and the native
executor serve glm-dsa only. The rest of this paragraph is the status as first written. **Stages S0 (Mac and VM parts), S1, S2, S4 (Mac part), S4b, S5 (Mac part) and S7 (Mac part) done on
`feature/glm53flash-unified`**, cut from `main` 94e7ffdc (after #487): the legacy frozen on the Mac's synthetic lanes and on the
A40 VM's (`ggml_cuda`, `ggml_vulkan`, `cuda`) and the legacy's real-weight baselines on the VM (S0,
[§5.2](#52-real-weights-vm-s0-vm-measured)), the shared runtime pieces (S1), `Glm5NextRuntimeModel`, the
text family on one device, behind a test seam and held to the frozen legacy on cpu, ggml_cpu, ggml_metal and MLX
([§7.1](#71-s2-status-the-text-family-on-one-device)), its serving on those lanes: slots, batched steps, checkpoints,
multi-turn reuse and concurrency ([§7.2](#72-s4-status-serving-mac-part)), MLX's KDA kernel ([§7.3](#73-s4b-status-the-mlx-kda-kernel))
and speculation: n-gram and the NextN head, lossless on every Mac lane, the saved-input KDA commit
([§7.4](#74-s5-status-speculation-mac-part); the NextN block loads only when the run drafts with it, D25),
and vision: the GLM-OCR tower as a Qwen-VL graph-tower variant, images through the family ([§7.5](#75-s7-status-vision-mac-part),
merged from `wip/glm53-s7`), and **S3 with the VM parts of S4, S5 and S7** on the 4x A40 (`wip/glm53-s3`,
[§7.6](#76-s3--vm-parts-status-s4-s5-s7-on-the-4x-a40)): the runtime's real-weight quality equals the legacy's on ggml_cuda layer
split 4, its serving is faster but for ~512-token prompts, NextN accepts 56-61%, images answer as the legacy's; eight fixes found
there. Written 2026-12-13. ggml is upstream bb877c0c (v1.1.1), unchanged
(AGENTS.md), built with `TENSORSHARP_GGML_NO_UPDATE=1`. Every statement about TensorSharp comes from the code at 94e7ffdc unless
it names a record or a stage; the legacy's real-weight quality and speed come from §5.2's measurements (earlier campaigns'
records, `docs/models/glm.md` and the 2026-09-30 direct-CUDA campaign, are context only).

This document covers one piece of work, in stages:

1. Move GLM-5.3 Flash (GGUF `glm5next`, alias `glm5-next`) onto the shared decoder runtime ([unified-execution.md](unified-execution.md):
   `StandardDecoderModel`, the graph IR in `TensorSharp.Core/Graph`, the executor plugins): text, vision, n-gram speculation,
   layer split, tensor parallelism, multi-node, host experts, KV reuse, concurrent requests, every serving surface.
2. Show that it has no quality or performance regression against today's engines on every backend they serve.
3. Delete the Flash-only legacy (managed, native ggml, direct CUDA), its exports, switches and settings; retired names go
   through the removed-names registry as hard errors naming the replacement.

**Out of scope: `glm-dsa`** (GLM-5.2 and the non-Flash GLM-5.3). The same managed class (`GlmDsaModel`) and the same native
executor (`ggml_ops_glm_dsa.cpp`) serve it; they stay, minus their Flash-only branches. A later campaign may migrate glm-dsa
too; nothing here should make that harder (the pooled indexer, Sinkhorn HC and sigmoid MoE pieces are written as shared
runtime pieces, not Flash-private code).

[§1](#1-todays-glm-53-flash-path) is today's path, [§2](#2-inventory-of-the-legacy-surface) the inventory,
[§3](#3-mapping-onto-the-shared-runtime) the mapping per feature, [§4](#4-per-backend-lanes) the lanes,
[§5](#5-the-legacy-baseline-stage-s0) the baseline, [§6](#6-gates) the gates, [§7](#7-stages) the stages,
[§8](#8-decisions) the decisions, [§9](#9-options-and-settings) the switch clean-up, [§10](#10-tests) the tests and
[§11](#11-hardware-risks-and-open-questions) hardware, risks and open questions.

---

## 1. Today's GLM-5.3 Flash path

`GlmDsaArchitecture.FlashDescriptor` (id `glm5next`, aliases `glm5next`/`glm5-next`) builds `GlmDsaModel`, a bespoke family
(`ServingImplementation.Bespoke`) shared with `glm-dsa`. The constructor (`GlmDsaModel.cs:167-244`) picks one of three engines
by `--backend` and one switch:

| `--backend` | Engine | Notes |
|---|---|---|
| `cpu` | managed per-op path (`GlmDsaModel.Glm5Next.cs` `ForwardCoreGlm5Next`, shared `Attention`/`Moe`) | "correct rather than fast"; one sequence (no slots); n-gram speculation with host-array KDA snapshots. **Not the native algorithm past the sparse budget** (below) |
| `ggml_cpu`, `ggml_metal`, `ggml_cuda`, `ggml_vulkan` | native whole-model executor `ggml_ops_glm_dsa.cpp` (`build_g5n`, `TSGgml_Glm*`) | slots, fused batched decode (2-16 rows), graph LRU, local `--tp` (segmented rank graphs, NCCL/host reduce), `--layer-split` (CUDA/Vulkan), multi-node TP and layer split (ggml_cuda), `--n-cpu-moe`, vision row override, n-gram verify with device KDA snapshots. `TS_GLM_NATIVE=0` selects the managed path on a GGML backend instead |
| `cuda` | direct CUDA `GlmDsaCudaExecutor` -> `GlmCudaEngine` (`TensorSharp.Backends.Cuda/Glm/*`, `tensorsharp_glm_kernels.cu`) | local layer split, slots, batched decode, CUDA-graph decode, F16 prefill weight copies; every routed expert in VRAM; vision encoded on the managed CPU path; n-gram verify (<= 65 rows) |
| `mlx` | none (refused: not in the contract's backends) | - |

The model (records: `docs/models/glm.md` §"GLM-5.3-Flash", the benchmark config's GGUF notes): 320B parameters, 46 blocks = 45
trunk + 1 NextN (the NextN block is **not built** by any engine; llama.cpp leaves it unimplemented too), vocabulary 154,880.

* **KDA** on 34 of 45 trunk layers (`attention.head_count_kv[l] == 0`): 64 heads x 128; separate `attn_q/k/v`, each through
  its own short causal conv (kernel 4, `ssm_conv1d_q/k/v`) and SiLU; per-head L2 norm (eps 1e-6); beta = sigmoid(`ssm_beta·x`);
  **per-channel** decay `g = exp(lb · sigmoid((f_b·f_a·x + dt) · exp(A_log)))`, `lb` = `kda.gate_lower_bound` (-5),
  `ssm_a` = -exp(A_log); the gated delta rule; per-head RMS norm (`ssm_norm`) times sigmoid of a low-rank gate
  (`ssm_g_b·ssm_g_a·x`); `attn_output`.
* **MLA + pooled DSA** on 11 layers (3, 7, ..., 43): **NoPE** (`rope.dimension_count` 0), absorbed form: the 512-wide latent is
  the whole cache row (K = V), scale `1/sqrt(key_length_mla)` = 1/16. Per layer a lightning indexer whose keys
  (`LayerNorm(indexer.attn_k·x)`, weight + bias) and compressor gate (`indexer_compressor_gate·x`) are cached per cell; a pool
  of `kpool` = 4 cells is compressed by a softmax over its members' gates plus a per-slot position embedding
  (`indexer_compressor_ape`); queries `indexer.attn_q_b·q_a` (NoPE), head weights `indexer.proj·x / sqrt(D·H)`; **top-k over
  pools** (`top_k / kpool` = 512 pools) expanded to their cells, the query's own incomplete trailing pool always attended;
  dense while a row sees at most `top_k + kpool - 1` = 2,051 cells.
* **Sinkhorn hyper-connections** around every sublayer, 4 streams (the DeepSeek-V4 mHC recipe: `hc_*_fn/scale/base`, pre =
  sigmoid + eps, post = 2·sigmoid, comb = softmax + eps then 20 Sinkhorn iterations), embedding replicated x4, head = the
  **unweighted stream mean** before `output_norm`.
* **MoE**: 288 routed experts top-8, sigmoid gating with a selection bias (`exp_probs_b`), weights renormalized and scaled
  x2.5, one shared expert; leading dense layers; **clamped SwiGLU** (limit 10: `up` in [-L, L], `gate` <= L) on every FFN,
  dense and shared included (`swiglu_clamp_exp/shexp`).
* **Vision**: a GLM-OCR ViT companion (`mmproj-BF16.gguf`, `clip.projector_type = glm5next`, 24 blocks, 448 px, patch 14);
  image rows override `<|image|>` placeholders (the text tower is NoPE: no MRoPE bookkeeping).

Published files (Hugging Face `unsloth/GLM-5.3-Flash-GGUF`, sizes read from the hub API on 2026-12-13, `main`): UD-Q2_K_XL
108,720,071,427 bytes (101.3 GiB, 4 shards; the repo's pinned preset), UD-Q3_K_XL 147,535,922,080 (137.4 GiB, 4 shards),
**UD-Q4_K_XL 199,707,321,472 (186.0 GiB, 6 shards)**, mmproj-BF16 1,164,010,080.

## 2. Inventory of the legacy surface

Paths are relative to the repository root. "Flash-only" = deletable after the switch; "shared" = kept for glm-dsa (its Flash
branches removed); line ranges are at 94e7ffdc. **Stage S11 deleted every Flash-only item below** ([§7.12](#712-s11-status-the-legacy-deleted));
this inventory is the record of what existed.

### 2.1 Managed model (`TensorSharp.Models/Models/GlmDsa/`, 22 files, 6,179 lines)

| File (lines) | Verdict | What / Flash parts |
|---|---|---|
| `GlmDsaArchitecture.cs` (105) | shared | `FlashDescriptor` (33-45), `CreateFlash` (84-86) and the `flash:` branches of `GlmServing` are Flash-only; registry entry `Architecture/BuiltInArchitectures.cs:53` |
| `GlmDsaModel.cs` (826) | shared | Flash-only members: `Config.Architecture = "glm5next"` (196), `ParseGlm5NextConfig` call (215), `SupportsKVCacheTruncation => !IsGlm5NextArch` (252), the `kda=…|hc=…` part of `KVStateFingerprint` (272), `ResolveIndexerTypes` Flash branch (370-384), recurrent skip in `BuildLayerNames` (481-482), `_ropeDim > 0` guard in `InitCaches` (558), `ResetKdaState`/`Glm5NextInvalidateSnapshot` in `ResetKVCacheCore` (639-647), `IsGlm5Next` dispatch in `ForwardCore` (671) and `PrefillWithoutLogits` (763-771) |
| `GlmDsaModel.Glm5Next.cs` (736) | **Flash-only** | config + KDA state (42-125), hyper-connected block and forward (144-242), Sinkhorn HC (257-525), `KdaLayer`/`KdaConvStep`/`L2NormPerHead` (528-736) |
| `GlmDsaModel.Glm5NextSpeculative.cs` (256) | **Flash-only** | KDA snapshot/restore/rewind for managed and native paths, `SpecForwardGlm5Next`; `IsFlashArchitecture` (53) is called by shared code and moves before deletion |
| `GlmDsaModel.Cuda.cs` (54), `GlmDsaCudaExecutor.cs` (243) | **Flash-only** | `DirectCudaApplies`, `ValidateDirectCuda` (65,536 context cap), `IGlmExecutor` over `GlmCudaEngine` |
| `GlmDsaModel.Vision.cs` (83), `GlmDsaModel.Multimodal.cs` (24), `GlmNextVisionEncoder.cs` (732), `GlmNextImageProcessor.cs` (257), `GlmNextMultimodalPrompt.cs` (80) | **Flash-only** (glm-dsa has no vision) | encoder (managed per block, or one native graph `TSGgml_GlmVisionEncoderF32` under a `GgmlAllocator`), Pillow-style processor, `<|image|>` expansion. **The processor and the prompt expander stay** (moved under the runtime family) |
| `GlmDsaModel.Distributed.cs` (106) | mixed | `LoadDistributedNative` (62-99) and `ValidateNativeDistributedGroup` (44-60) Flash-only; `CleanupFailedConstruction`, `RefuseUnmirroredGlmOperation`, `IsDistributedGlm` become trivial |
| `GlmDsaModel.Native.cs` (318), `IGlmExecutor.cs` (106) | shared | native load/forward/reset/rewind; `QueueVisionRows`, `ClearVisionRows`, `KdaStateCapture/Restore` and executor kind "cuda" are Flash-only |
| `GlmDsaModel.Attention.cs` (584) | shared (glm-dsa core) | NoPE branches for glm5next (`nopeOnly` 118-~215, `_ropeDim > 0` guards 279-285, 322-327) |
| `GlmDsaModel.Moe.cs` (320), `.PerSeqCache.cs` (293), `.PrefixCache.cs` (244), `.TensorParallel.cs` (55), `.Debug.cs` (89), `.Speculative.cs` (527), `.SpeculativeNative.cs` (141) | shared | `.Speculative.cs` has `IsGlm5NextArch` branches (176, 186, 231-250, 279-283); NextN/MTP is glm-dsa only |

**Legacy defect found in S0 (D13-style, not fixed):** the managed Flash path parses `attention.indexer.kpool` but never uses
it. `Attention()` runs glm-dsa's per-cell indexer and ignores `indexer_compressor_gate` and `indexer_compressor_ape`, and the
FFNs apply no `swiglu_clamp_*`. Past the sparse budget the managed `cpu` lane is therefore a different algorithm from the
native executor, and so is any FFN whose activations reach the clamp. The frozen goldens measure the consequence
([§5.1](#51-synthetic-fixtures-and-frozen-goldens-mac-done)).

### 2.2 Native whole-model executor (`TensorSharp.GGML.Native/ggml_ops_glm_dsa.cpp`, 7,336 lines)

| Lines | Section | Verdict |
|---|---|---|
| 123-317 | `glm_hparams`, `glm_layer_weights`, `glm_layer`, `glm_slot` | shared; g5n block (151-166), KDA (210-225), HC (227-233), compressor (235-237) fields and slot KDA state Flash-only |
| 372-415, 740-798 | `glm_tp_comm`, `init_glm_tp_comm` (NCCL/host reduce for segmented TP) | **Flash-only** |
| 491-726 | `glm_model` | shared; `cross_node`, `pipeline`, `replicated_tp_attention`, `kda_snapshot`, `hc_native`, `tp_fused`, `tp_comm`, `embd_ovr` Flash-only |
| 802-1580 | GGUF helpers, shard resolution, loader/mmap/upload (`glm_file_strip.h`), slot sizing/alloc | shared; KDA slot state (1376-1410) Flash-only |
| 1598-3331 | `glm_load` | shared; g5n hparams 1786-1843, KDA/HC/compressor weights 2637-~2833, HC native-op probe 3089-3104, segmented TP enable 3107-3135 Flash-only |
| 3642-3981 | `build_kda_bd`, `build_indexer_g5n_bd`, `build_topk_mask_g5n_1`, `build_batched_g5n` (batched decode) | **Flash-only** |
| 4278-4620 | MLA attention, SwiGLU (clamp 4424-4427 Flash), dense/shared/routed MoE | shared |
| 4620-4983 | HC (`hc_affine`, `build_hc_pre(_op)`, `build_hc_post`, `hc_mean`), `build_kda`, `build_indexer_g5n`, `build_topk_mask_g5n` | **Flash-only** |
| 4993-5386 | `build_g5n_rank` (segmented rank-local TP), `build_g5n` (one device, layer split, monolithic TP, vision override at 5213) | **Flash-only** |
| 5983-6587 | graph cache, `fused_rank_graph`, `glm_tp_host_reduce`, `execute_fused_tp` (6211-6347), `glm_pipeline_hidden` (6347-6378), `forward_ubatch` | shared; the fused-TP, multi-node pipeline and sparse-g5n branches Flash-only |
| 6672-7066 | exports | see §2.3 |
| 7068-7322 | KDA snapshot arena (capture/restore, test fault hook) | **Flash-only** |

Ops it calls (upstream ggml): KDA `ggml_gated_delta_net_ext(q, k, v, g[hd,H,T,1], beta, s, NULL x4, false)` (3710, 4807);
short conv `tsg::ssm_conv_any` (wraps `ggml_ssm_conv`, shared helper) + `ggml_silu`; HC `ggml_dsv4_hc_comb` always,
`ggml_dsv4_hc_pre/post` after a load probe, else a mul_mat decomposition; indexer `ggml_lightning_indexer` (pooled keys F32
with a pool-bias mask) + `ggml_top_k`, pooling composed (`get_rows`, softmax over gate + ape, `sum_rows`, top-k over pools,
`get_rows` expand); the top-k mask composed from `ggml_fill`/`set_rows` (upstream `ggml_top_k_mask` is not used);
`ggml_argsort_top_k` (routing), `ggml_mul_mat_id`, `ggml_l2_norm`, `ggml_clamp`. TensorSharp-owned: `tsg_flash_attn_ext_guarded`,
`tsg_matmul_id_quant_strip` (exact expert strips; retired 2026-12-18 with its tests, no caller left), `tsg_dsv4_fused_backend_init` / `tsg_dsv4_fused_desc` TP matmuls,
`tsg_optimize_graph_with_alloc_dependencies`, `tsg_dsv4::warm_file_ranges`, `tsg_layer_pipeline::channel`.

Other native: the vision tower graph `ggml_ops_fused.cpp:2335-2625` (`TSGgml_GlmVisionEncoderF32`, **Flash-only**);
`glm_file_strip.h` + `tests/glm_file_strip_test.cpp` (shared); `CMakeLists.txt:351, 802, 863-864` (shared); the iOS export list
`TensorAgent/src/TensorAgent.Maui/GgmlExportedSymbols.targets:120-147` (28 `TSGgml_Glm*`; Flash-only entries go);
`tests/cuda_matmul_precision_test.cpp` `--quant-strip-glm-only` (288-expert geometry; retired 2026-12-18 with the quant strip).

### 2.3 Bindings (`TensorSharp.Backends.GGML/GgmlGlmNative.cs`, 307 lines)

Shared: `TSGgml_GlmLoadModel`, `VocabSize`, `CtxSize`, `NPast`, `HiddenSize`, `Free`, `Forward`, `Reset`, `ResetChecked`,
`Rewind`, slots (`SlotAlloc`, `SetActiveSlot`, `SlotFree`, `SetReclaimableSlots`, `TakeReclaimedSlots`),
`ForwardBatchedDecode`, `SpecForward`; glm-dsa only: `HasMtp`, `MtpDraftStep`, `MtpCatchUp`. **Flash-only**: `KdaStateCapture`,
`KdaStateRestore`, `QueueVisionRows`, `ClearVisionRows`, `LoadModelDistributed`, `LoadModelLayerPipeline`, `SetPipelineDriver`
and the `CrossNodeAllReduce`/`LayerTransfer` delegates; `TSGgml_GlmVisionEncoderF32` (`GgmlNative.cs:1208/2928`,
`GgmlBasicOps.cs:1040`); test hook `TSGgml_GlmTestKdaSnapshotFault` (`TSGgml_GlmTestFailGraphAllocs` is shared).

### 2.4 Direct-CUDA engine (all Flash-only)

`TensorSharp.Backends.Cuda/Glm/`: `GlmCudaEngine.cs` (686: descriptors, placement, `CudaWeightArena` upload, F16 prefill copies),
`.Forward.cs` (719: `RunLayer`, `HcPre`, `Kda`, `Mla` pooled sparse, FFN, MoE, head), `.Graphs.cs` (167: captured decode per
(slot, sparse regime); `TS_GLM_GRAPHS`), `.Slots.cs` (314: slots, batched decode, vision row queue), `.Spec.cs` (117: KDA
snapshot/restore, `SpecForward` <= 65 rows), `GlmKernels.cs` (234). Kernels `native/kernels/tensorsharp_glm_kernels.cu` (688
lines) + committed `native/ptx/tensorsharp_glm_kernels.ptx` (7,871): `ts_glm_kda_prep/scan/scan_r1/out/conv_update_f32`,
`mla_kv_store`, `indexer_store`, `pool_keys`, `pool_scores`, `expand_cells_i32`, `head_gemv_{1,4,8,16}`, `set_stream_rows`.
Shared modules it uses stay: `Dsv4Kernels` (HC, attention, top-k, MoE select, GEMV, embed), `CudaMoe`, `CudaWeightArena`,
`CudaQuantizedOps`, `CudaPdl`, `CudaStageTimer`, `GgufShardSet`. The csproj globs `native/kernels/*.cu`, so deleting the `.cu`
and the `.ptx` removes the module. Non-GLM references to edit at deletion: `Qwen4ExpPrefillKernelTests` (uses `GlmKernels` as a
KDA reference), `CudaKernelAvailabilityTests:135`, `CudaMoeQ5_1ExpertTests:450-461` (`GlmCudaEngine.ModelDesc`),
`CudaF32GemmPrecisionTests:607` (`GlmCudaEngine.Ptr`).

### 2.5 Vision

GLM-OCR ViT + GLM4V merger (`GlmNextVisionEncoder.cs`): patch 14 (two patch kernels summed), hidden 1024, 16 heads, 24 blocks:
RMS `ln1`, fused qkv + bias, per-head RMS q/k norms, NeoX 2D vision RoPE (blocked Y|X), SDPA, output + bias, RMS `ln2`,
clamped-SwiGLU FFN with biases; no position table; tail: RMS `post_ln`, 2x2 merge as a linear (`mm.patch_merger`), `mm.model.fc`,
LayerNorm (`mm.post_norm`), GELU-erf, clamped SwiGLU (`mm.gate/up/down`) -> 4096-wide rows. Runs as one native graph on the GGML
backends; the managed per-block loop elsewhere; under direct CUDA on the managed CPU path. The managed `cpu` text path drops
images ("requires the native executor"); distributed mode refuses media.

### 2.6 Speculation

Only the weight-free n-gram drafter (`--spec --spec-type ngram`). `SpecVerifyPersistsAcceptedKv = false`: before a verify the
engine snapshots every KDA layer's conv tail and delta state (native: a device arena, ~150 MB on the real model; managed:
arrays; direct CUDA: `GlmCudaEngine.Spec.cs`), verifies `[last, d1..dK]` with every row's logits, and on a partial rejection
restores, rewinds and re-forwards the accepted prefix. `SpecPreferredDraftWindow` = 3. Native verify rows use single-token
projection, expert and attention arithmetic (the IQ1_S verification-width fix), windows over 8 rows in bounded graphs. NextN:
not built (`--spec` alone prints a notice). Plain KV truncation: only to 0 or to the head (`GlmTruncateRefusalTests`).

### 2.7 Switches and options

No GLM-specific CLI or server flag exists (help text only: `TensorSharp.Cli/CliUsage.cs:288,326,483-504,536,597`,
`TensorSharp.Server.Host/Hosting/ServerUsage.cs:260,343-378`). Environment switches (`docs/env_var_feature_matrix.md` "Out-of-Matrix
GLM 5.x (glm-dsa) Knobs" 495-520 and the TP table 552-559) - every one listed is read today:

| Variable | Read at | Default / effect | Reaches Flash via |
|---|---|---|---|
| `TS_GLM_NATIVE` | `GlmDsaModel.Native.cs:100`, `GlmDsaArchitecture.cs:48` | `0` = managed per-op path on a GGML backend | managed |
| `TS_GLM_UBATCH` | `GlmDsaModel.Native.cs:158`, `GlmDsaModel.Cuda.cs:43` | prefill micro-batch 1024 | native, direct CUDA |
| `TS_GLM_THREADS` | `GlmDsaModel.Native.cs:160` | min(cores, 32); ignored when no GPU (pool = all cores) | native |
| `TS_GLM_TP_SHARD` | `Native.cs:75`, cpp:1676, `Distributed.cs:74` | 3 (heads + experts) | native TP |
| `TS_GLM_TP_OVERSUBSCRIBE` | `Native.cs:69`, `Distributed.cs:47`, `GlmDsaArchitecture.cs:49`, cpp:1665 | `1`: more ranks than GPUs, ggml_cpu loopback TP | native |
| `TS_GLM_TP_GRAPH_OPTIMIZE` | cpp:1536, `Distributed.cs:75` | on; `0` old allocation (undocumented in the matrix) | native TP |
| `TS_GLM_DEBUG`, `TS_GLM_DEBUG_LAYERS` | `GlmDsaModel.Debug.cs:30-40` | managed tracer | managed |
| `TS_GLM_TRACE`, `TS_GLM_BD_DEBUG` | cpp:4082/2583/3116, cpp:98 | native tracers (TRACE also disables fused TP and rank embeddings) | native |
| `TS_GLM_SLOT_HEADROOM_MB`, `TS_GLM_PLAN_SLOTS` | cpp:1297, cpp:3152 | 1024 MB; 1 slot | native |
| `TS_GLM_GRAPH_CACHE`, `TS_GLM_NODES_PER_LAYER` | cpp:1716-1718 (+ TS_SPEC_DRAFT at 1980), cpp:5792/6040 | 8 graphs; 256 nodes | native |
| `TS_GLM_VRAM_RESERVE_MB` | cpp:2172 | 3072 MB per device | native |
| `TS_GLM_MOE_MMAP` | cpp:2857 | host experts mapped; `0` copies | native |
| `TS_GLM_LOAD_CHUNK_MB`, `TS_GLM_LOAD_THREADS` | cpp:2911, 2913 | 64 MB, 16 threads | native |
| `TS_GLM_OP_OFFLOAD` | cpp:3138, `Distributed.cs:74` | `n_cpu_moe == 0` | native |
| `TS_GLM_PERF`, `TS_GLM_GRAPHS` | `GlmCudaEngine.cs:209`, `GlmCudaEngine.Graphs.cs:34` | 0; graphs on (both undocumented) | direct CUDA |
| `TS_KDA_SCAN_R4` | `GlmKernels.cs:34` | direct-CUDA KDA scan variant | direct CUDA |

Every native variable is also read for glm-dsa (one executor). Test/tool variables: `TS_TEST_GLM_CUDA`,
`TS_TEST_GLM_NATIVE_HOOKS` (`GlmNativeCudaFact.cs`), `TS_GLM_REF`, `TS_GLM_BACKEND`, `TS_GLM_MTP_TOKENS` (glm-dsa parity tests).
Generic variables the Flash path reads and that stay: `TS_PREFILL_CHUNK` (managed path), `TS_CPU_MOE_THREADS`, `TS_SPEC_DRAFT`,
`TS_SPEC`, `MAX_CONTEXT` (direct CUDA caps at 65,536 when unset), `TS_N_CPU_MOE`/`TS_CPU_MOE`, `TS_PER_SEQ_FUSED`,
`TS_BATCHED_FUSED_DECODE`, `TS_RETAINED_FUSED_CACHE_MAX`, `TS_LOAD_THREADS/CHUNK_MB/STATS` (`CudaWeightArena`), `TS_DENSE_FAST`,
`TS_MOE_Q80_LANES`, `TS_MOE_GATEUP_Q80_PAIR`, `TS_CUDA_PDL`, `TS_Q80_PAIR_SWAP`, `GGML_CUDA_ALLREDUCE`/`NCCL_P2P_DISABLE` (read and
defaulted by the native TP setup). Already removed (`TensorSharp.Runtime/RemovedCliFlags.cs`): `TS_GLM_HC_NATIVE` (510),
`TS_GLM_BATCHED_DECODE` (513), `TS_GLM_MTP` (515), `TS_GLM_NGPU` (582), `TS_GLM_FA` (652), `TS_GLM_FUSED_LID` (654),
`TS_GLM_TOPK` (656), `TS_GLM_TP_FUSED` (658), `TS_GLM_VENC_FUSED` (659). The guard
`ServerStartupWarningsTests.NoSourceFile_StillReadsARemovedEnvironmentVariable` scans `.cs/.cpp/.h/.cu/...` outside the test
project, so a retired name must leave every quoted literal (the `Distributed.cs:74-75` identity list included).

Host-side GLM code that **stays unchanged**: `ChatProtocolRegistry.cs:629-688`, `ChatTemplate.cs:1222-1365` (`RenderGlm5Next`,
reasoning effort), `OutputParser.cs:3026` (`GlmDsaOutputParser`, `promptAlwaysOpensThinking`), `ReasoningEffort.cs`,
`BpeTokenizer.cs:173-177` (glm4 pre-tokenizer). There is no GLM tool grammar.

Configuration and catalogs to re-point at S10: `config/glm-5.3-flash.json` (ggml_cuda, UD-Q2_K_XL + mmproj, pinned sha256s),
`config/regression/catalog.json:849-873, 1829-1873` (cite `GlmDsaArchitecture.cs`), TensorAgent
`ModelCatalog.Extended.cs:570-608` (`glm-5.3-flash-q2kxl`, `KvBytesPerToken` = 12 x (512 + 128) x 2: an F16 MLA row + indexer
key per attention layer; the runtime's row must not exceed it), `benchmarks/engine_comparison/benchmark_config_glm53_qwen38.json`,
`eng/validation/GlmDistributedFixture/`, `create-glm53-prefix*.py`, `validate-glm-quantized-distributed.py`,
`run-parallel-case.py`, the release tools that parse `[glm]` log lines (`native_release_evidence.py:100,108,154`,
`eng/regression/scaling_remote.py:575`).

### 2.8 Tests (`InferenceWeb.Tests`)

| Class (lines) | Covers | Lanes / gating | Fate |
|---|---|---|---|
| `Glm5NextCudaEngineTests` (488) | direct CUDA vs native ggml_cuda: layer split, slots, graphs, batched decode, rollback, sparse probe | CudaFact x7, GgmlFact(GgmlCuda), MultiCudaFact(2) | **dies**; the runtime's CUDA executor takes the frozen goldens + content independence |
| `Glm5NextSpeculativeRollbackTests` (436) | n-gram == greedy, rollback, verify rows == sequential, managed vs native SpecForward | cpu, GgmlFact(GgmlCpu), GlmNativeCudaFact | **port** (the managed-vs-native test dies) |
| `Glm5NextVerificationWidthTests` (144) | verify rows == sequential; layer split / TP x2 | GgmlTheory(GgmlCpu), GlmNativeCudaFact(2) | **port** |
| `Glm5NextSpeculationEligibilityTests` (174) | n-gram eligibility, rewind refusal (+ a glm-dsa case) | cpu, GgmlCpu | **port** (glm-dsa case stays) |
| `Glm5NextDistributedTests` (233) | native TCP stages/ranks, metadata aborts | GgmlFact(GgmlCpu) | **port** to the runtime's multi-node tests |
| `Glm5NextNativeTensorParallelTests` (119) | native TP head-group partition | GgmlFact(GgmlCpu) | **port** (rank partition of the runtime family) |
| `Glm5NextNativeSnapshotBoundaryTests` (84) | KDA capture/restore exception containment | `TS_TEST_GLM_NATIVE_HOOKS` | **dies** |
| `GlmTruncateRefusalTests` (129) | rewind refusals, both archs | GgmlFact(GgmlCpu) | split: glm-dsa stays; Flash part rewritten (the runtime rewinds by checkpoint) |
| `Glm5NextReasoningEffortTests` (58), `Glm4TokenizerParityTests` (73), `GlmDsaTinyModelTests` template/parser rows | host side | every lane | **stay** |
| `GlmDsaTinyModelTests`, `GlmDsaSpeculative(Model)Tests`, `GlmDsaNativeMtpRequestTests`, `GlmDsaParityTests`, `GlmDsaNativeBatchedDecodeLayerSplitTests`, `GlmExplicitParallelismCudaTests`, `GlmNativeMappedExpertTests`, `GlmSlotAdmissionTests`, `GlmGraphReclaimTests`, `GlmSlotRetentionTests`, `GlmNativeCudaFact` | glm-dsa / shared | various | **stay** (snapshot-boundary attributes die) |
| `CudaF32GemmPrecisionTests` (GlmEngine rows), `ExplicitModelParallelismTests`, `KvStateFingerprintNonEmptyTests`, `TensorParallelSupportGateTests`, `DistributedNativeArchitectureGateTests`, `ServingContractConformanceTests` (`LegacyBespokeFamilies`, `KnownGaps` glm5next rows), `GgmlBackendPinGateTests`, `PrefixCacheFamilyCoverageTests`, `CudaKernelAvailabilityTests`, `Qwen4ExpPrefillKernelTests`, `CudaMoeQ5_1ExpertTests` | lists / Flash rows | - | **edit** at S10/S11 |
| `GlmDsaSyntheticModelBuilder` (914) | in-process GGUF writer: `Write` (glm-dsa), `WriteGlm5NextTpFixture` (tiny, KDA head 16), `WriteGlm5NextCudaFixture` (production widths; now with `float32Matrices`) | - | **stays** (the runtime's fixtures) |
| `Glm5NextGoldens`, `Glm5NextFrozenGoldensTests` (new, S0) | frozen legacy outputs per lane | cpu, GgmlCpu, GgmlMetal | the files and their self-checks stay; the legacy self-check theories and the writer die with the legacy |

Native GLM tests: `tests/glm_file_strip_test.cpp` (stays). No native test covers the Flash graphs directly.

### 2.9 Docs and website

Rewrite at S10/S11: `docs/models/glm.md` + zh-cn (§ "GLM-5.3-Flash on --backend cpu", "Tensor parallelism", "Serving",
"Environment knobs", 704-968), `FEATURES.md`, `USAGE.md` (GLM knob table 2318-2335, TP 2083), `DEVELOPMENT.md`,
`docs/env_var_feature_matrix.md` (+ zh-cn: it lacks `TS_GLM_PLAN_SLOTS` and `TS_GLM_SLOT_HEADROOM_MB` rows today),
`docs/multi-node-inference.md` (83-121, 293-294), `docs/speculative_decoding.md` (303-309, 919),
`docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md` (332, 365, 373), `docs/PROJECT_STATUS.md`, `docs/supported_models.md`,
`docs/model_cards.md`, `docs/models/capability-reference.md`, `docs/local-regression-coverage.md` (all + zh-cn where present);
website `models-text.html` (85-114), `backends.html` (100-108), `advanced.html`, `distributed.html`, `features.html`,
`architecture-reference.html`, `models.html`, `cli.html`, `server.html` (+ `_zh-cn`), then regenerate `assets/search-index*.js`
(the doc refresh method's rules). `TENSOR_PARALLELISM_PLAN.md` is historical; `MODEL_DOWNLOADS.md` and
`structured_output_grammar.md` need no change.

## 3. Mapping onto the shared runtime

One runtime family, `Glm5NextRuntimeModel : StandardDecoderModel` under `TensorSharp.Models/Models/GlmDsa/Runtime/` (or
`Models/Glm5Next/`), declaring `RequiresGraphs` (every executor runs graphs; no per-op layers for this family),
`ServingContract.SharedRuntime(hasRoutedExperts: true)` and `IVisionCapableModel`. The closest existing families are
**Raon-1 nano** (KDA with per-channel decay, short conv, NoPE absorbed MLA, 4-stream HC without Sinkhorn, on the runtime
since its port; `RaonRuntimeModel.Graph.cs`), **DeepSeek V4.1** (Sinkhorn HC, one K=V head, indexer + top-k, sigmoid/bias
routers, clamped SwiGLU, TP and multi-node on graphs) and **Qwen4Exp / Flash Next** (QSA: pooled block selection, `TopKMask`
with block cells and a forced tail). Gap ids (G1..G12) are used by the stages.

| Feature | Runtime today (verified at 94e7ffdc) | New for GLM | Gap |
|---|---|---|---|
| KDA recurrence, per-channel g | `GraphOp.GatedDeltaNet` (code 42) takes g `[S_v, H, T, B]`; managed host loop (`TensorGraphExecutor.GatedDeltaNetHost`, `ManagedGraphExecutor` SIMD override) and the CUDA executor's `*_kda_*` scans (rows4, gdn8, per-sequence) handle it; GGML passes g to `ggml_gated_delta_net_ext` unchanged, which upstream bb877c0c supports with a vector g on CPU (`ops.cpp:11308`), CUDA (templated `KDA`, S_v 16-128), Metal (`gated_delta_net.metal` KDA branch; `supports_op` needs S_v % 32 == 0) and Vulkan (S_v in {16,32,64,128}, KDA variant). Raon emits it | family emission only (separate q/k/v, `ssm_a` factor, plain beta, low-rank output gate). **MLX declines a vector g** (`MlxGraphExecutor.cs:1190-1197`) and falls back to the host loop: an MLX KDA kernel is new | G1 |
| KDA verify (speculation) | Raon: `RecurrentSnapshots` keeps `count` states (`Ip Snapshots`), commit by copies; Qwen35: saved inputs + `DeltaNetCommit` re-step region | the CUDA executor's `TryDeltaNetCommit` sizes saved inputs for a scalar g (`CudaGraphExecutor.cs:2183`) and its WY chunked prompt path skips KDA (`:3430`); a GLM verify either keeps snapshots (64·128·128 F32 = 4 MiB a layer a row: ~1.1 GB a verifying slot at 34 layers x 8 rows) or the commit region learns a per-channel gate | G1, D3 |
| Short conv | `GraphOp.SsmConv` on every executor; conv windows in `DeviceGdnState.Conv`/`ConvHistory` | concatenate `ssm_conv1d_q/k/v` at load into one `[4, 3·inner]` F32 constant (Raon's `PrepareLoadedWeights` + `Constant` pattern), per rank under TP | G1 |
| NoPE absorbed MLA, K = V | `ValueIsKey(layer)` (DeepSeek, one K=V cache), Raon's absorbed MLA (`EmitAttentionProjections`: `attn_k_b` per head on the query, `attn_v_b` on the output; `EmitQueryKey` rescale) | family code: 512-wide K=V rows (no extra channels), scale `1/sqrt(key_length_mla)` by an `EmitQueryKey` rescale; whether a zero-dimension `RotarySpec` is legal is unknown (Raon passes a never-applied spec) | G2 |
| Pooled DSA indexer | `GraphOp.LightningIndexer`, `TopK`, `TopKMask` (cells `[ratio, pools]` = expand, extra `[ratio-1, rows]` = forced tail), `ExtraCaches`/`ExtraKeyCacheWidth`, `EmissionVariant` (dense vs selecting), `AttentionKvMax`; on every executor (managed, GGML upstream ops, MLX host/`MlxLightningIndexer`, CUDA kernels). Qwen4Exp's QSA (`Qwen4ExpRuntimeModel.Qsa.cs:421-466`) is the template: same budget formula, scoreable-only-when-complete pools, forced trailing pool, `select = top_k / ratio` | family code: indexer key = `LayerNorm(w, b)` (no RMS, no rotary); a per-cell compressor gate cached beside the key; pool key = `SumRows(key · SoftMax(gate + ape[slot]))` over the pool's members (QSA pools by mean); the extra cache `[key | gate | pooled key]` (3·128 wide) or `[key | gate]` with pooling at selection time (D5). QSA's fast paths (`QsaKeys`/`QsaAttention` fused regions, CUDA `_qsa*`, Metal `tsm_qsa_attn`) are gated on QSA's geometry and mean pooling and will not engage: GLM's selecting regime runs plain ops (masked `FlashAttnExt` with `n_kv_max`) until S6 measures a fused region | G3 |
| Sinkhorn HC | `GraphOp.HcComb/HcPre/HcPost` on every executor (managed `TensorGraphExecutor.HyperConnections.cs`; GGML `ggml_dsv4_hc_*` where `supports_op` allows, else decomposed; MLX `MlxGraphExecutor.DeepSeek.cs:116-165`; CUDA `CudaGraphExecutor.DeepSeek.cs:58-112`, fast for width 24 = hc 4); hooks `StreamWidth`, `EmitStreamInput`, `EmitBlockInput/Output`, `EmitStreamOutput`, `EmitCaptureRow`, stage carry | `DeepSeek4RuntimeModel.HcGates` (pre/post/comb, identical to GLM's `build_hc_pre`) is `private protected`: lift it into a shared helper (no copy). Head = Raon's unweighted stream mean, not V4's head mixer. No delayed gate, so no stage carry beyond the streams | G4 |
| Sigmoid MoE, bias, scale 2.5 | `ExpertRouter(GraphMoeGating.Sigmoid, "exp_probs_b.bias", WeightScale: 2.5)`, `EmitRouter`; CUDA `TryRouterExperts` serves sigmoid + bias + scale + clamp (<= 512 experts, k <= 16: 288/8 fit); CUDA `TryMoeSelect` and MLX `TryRoutedExperts` decline non-default routers (their ops run); GGML lowers ops | nothing for routed/shared experts | - |
| Clamped SwiGLU on every FFN | `ExpertSwigluLimit` / `SharedExpertSwigluLimit` (`ClampedSwiglu`), the TP gathered layout | **dense leading layers**: `EmitDenseFfn` has no clamp and its `SwigluFfn` region computes plain SwiGLU: a `DenseSwigluLimit` hook that also declines the region (or a family `EmitFeedForward` override) | G5 |
| Host experts (`--n-cpu-moe`) | `GraphOp.MoeHostExperts` activation 4 = clamped SwiGLU (S6-8 of the DeepSeek design), `ExpertPlacementPlanner`; GGML and CUDA executors host experts | activation 4 disables the accelerator hot tier (`Graph.cs:1042`): a clamped layer computes every route on the host. The legacy computes its host experts on the CPU too (its CPU lane), so parity is likely, but the tier gap is recorded (D7) | G6 |
| Vision tower | graph towers from #487: `QwenVLVisionTower` (`FromMiniMaxH3` variant), `Gemma4VisionTower`, `NetworkBuilder` (RmsNorm, LayerNorm, Rope2D, SwiGlu, GeluErf, Conv2d, SelfAttention, generic ops incl. `Clamp`); media queue `StandardDecoderModel.Media.cs`, `IVisionCapableModel`, `IMultimodalPromptExpander` | a GLM-OCR tower as a `NetworkGraph` (a `QwenVLVisionTower.FromGlmOcr` variant or its own class, D8): RMS norms, per-head q/k RMS, biased clamped SwiGLU, no position table, summed dual patch kernels, the merger (post_ln, 2x2 linear, fc, LayerNorm, GELU-erf, clamped SwiGLU). `GlmNextImageProcessor` and `GlmNextMultimodalPrompt` stay. Media rows enter before `EmitStreamInput`, so the x4 replication applies | G7 |
| n-gram speculation | `NGramSpeculator`, verify through `RecurrentSnapshots` / commit, batched verify over slots, `SpecPreferredDraftWindow` (3 for a recurrent stack); Raon `SpeculativeDecodingMatchesPlainGreedy` | none beyond G1's verify choice. NextN stays unbuilt (the legacy has none; llama.cpp neither): a later MTP port would use the runtime's draft-layer hooks (`EmitDraftInput/Head`) | G8 |
| Layer split | whole-layer stages, streams cross at `StreamWidth` (Raon declares ggml_cuda/ggml_vulkan + `KeepsBatching`) | nothing (no delayed gate, no KV sharing between layers) | - |
| Tensor parallelism | per-rank graphs (`EmitRankedStep`, `GraphOp.AllReduce`), `ShardRecurrentLayer` (Qwen35 GDN key-head blocks rank-local), DeepSeek41: HC, indexer and K=V head replicated, heads + experts split (`DeepSeek4RuntimeModel.TensorParallel.cs`, `TensorParallelKeepsOneDevicesRows`) | KDA head shards (q/k/v/conv/f/g/beta/norm slices per rank, per-channel g follows its head), MLA heads split with the latent and indexer replicated (the legacy's rule: every rank selects the same pools), experts by width, the dense/shared FFN by width; Raon has no TP (`RaonArchitecture.cs:24-26`), so this is new family code | G9 |
| Multi-node | distributed layer split (`ForwardLayerPipeline`, node payload = stream + carry), nested distributed TP for graph-only families (DeepSeek S8b-1..10), speculation refused across multi-node TP | declare what the real-weight smoke runs (D9) | G9 |
| Serving | unified step (any batch width), slots, retention, radix prefix cache (recurrent stacks class R, `TruncationKind.None`; prompt-end checkpoints when `RecurrentStatesCopy`), checkpoint files with extra caches (format 7/8) | nothing GLM-specific; the indexer's extra caches ride the slot machinery | G10 |
| Loading | the shared loader (contiguous reads, page-cache rule, `tsg_file_reads.h`), expert residency at load | the legacy's `TS_GLM_LOAD_*`/`TS_GLM_MOE_MMAP` behaviours map onto the shared loader's (S9 of DeepSeek); `glm_file_strip.h` stays for glm-dsa | G11 |
| Direct CUDA | `CudaGraphExecutor` with KDA scans, HC kernels, router experts, lightning indexer/top-k mask kernels | the engine's wins as executor kernels or fusions where S6 measures them faster: captured decode (the executor's `DecodeCapture`), KDA prep/out fusion, pooled-key/pool-score kernels, F16 prefill weight copies | G12 |

### 3.1 G1: KDA

`EmitRecurrentMixer(step, layer, normed)` (Raon's shape): `attn_q/k/v` products (or one fused `[q|k|v]` weight concatenated at
load, measured in S6), `Concat(window, transpose(qkv))`, `SsmConv` with the concatenated kernel, `Silu`, views per stream,
`L2Norm` (1e-6) on q and k; `fa = ssm_f_a·x`, `f = ssm_f_b·fa + dt`, `y = f · exp(A_log)` (`exp(A_log) = -ssm_a`, a per-head
scale broadcast over its 128 channels), `logDecay = lb · sigmoid(y)` (the managed legacy writes `sigmoid(-(f+dt)·ssm_a)`, the same
value) -> `g4 [128, H, count, 1]`; `beta = sigmoid(ssm_beta·x)`; `GatedDeltaNet [q4, k4, v4, g4, b4, s4]`; per-head `RmsNorm`
(`ssm_norm`, model eps) times `Sigmoid(ssm_g_b·ssm_g_a·x)`; `attn_output`. State: `Qwen35RuntimeModel.DeviceGdnState` (conv
window `[3, 3·inner]`, delta state `[128, 128, H]`), as Raon. Rewind: class R (no position rewind), prompt-end checkpoints.

**S2:** the rule's state plumbing (conv window, delta state, verify snapshots and their commit) is a shared runtime piece,
`StandardDecoderModel.DeltaRuleSnapshots`, lifted from Raon's RDA layers (Raon re-pointed, its digest unchanged); GLM's family
emits only its own projections, decay, beta and output gate around it. The L2 norms are `GraphOp.L2Norm` at 1e-6
(`ggml_l2_norm`'s x / max(|x|, eps), the legacy's), and the commit runs per whole-layer stage on that stage's device.

**Verify (D3).** Raon's snapshot path is the reference and needs no new op, at ~4 MiB a KDA layer a verify row. Extending the
`DeltaNetCommit` region (Qwen35's saved inputs + re-step) to a per-channel gate costs a CUDA executor change (`GatedDeltaNetInputFloats`
with `kda`, the region's ip carrying the gate width) and the GGML/managed commit lowering; it saves the snapshot memory. The
legacy's own snapshot is one copy per verify (~150 MB on the real model, restored on rejection), so the runtime's snapshot
path costs up to the window width times more device memory per speculating slot. Recommendation: snapshots first (S5), the
saved-input commit for KDA only if S7's memory gate fails.

**S5 (D3's outcome):** the snapshots fail the memory gate (a speculating slot holds 4 x (64 x 128 + 64 x 128 x 128) floats a KDA
layer at a four-row window: 548 MiB over 34 layers, against the legacy's one 146 MiB arena for every slot; at C = 4 the
speculating slots take 1.75-3.7x the legacy's, [§7.4](#74-s5-status-speculation-mac-part)), so the KDA commit is built, as a
second form of the shared `DeltaRuleSnapshots` rather than a region: a verify window keeps its rows' operands (q, k, v, the
per-channel log decay, beta: 4 x 128 + 1 values a head a row, in the state's saved-input buffer, `DeviceGdnState.GateFloatsPerRow`
sizing the gate) and its conv inputs, the recurrence runs at the window's snapshot count exactly as before (the same kernel on
every executor, its states left in the step's own memory), and the commit steps the kept rows again on the live state with the
same op at the kept count. No new op, no executor change (the CUDA executor's `DeltaNetCommit` region is not emitted), Raon's
snapshot form and digest unchanged. 39 MiB a speculating slot on the real model; the two forms answer bit for bit on every Mac
lane.

**MLX:** KDA is a new MLX lane; an MLX kernel for a vector g (the scalar `MlxNative.GatedDelta*` kernels generalized) is S4b's,
measured against the host loop it replaces. **S4b:** `MlxNative.GatedDeltaKda` ([§7.3](#73-s4b-status-the-mlx-kda-kernel)).

### 3.2 G2: NoPE MLA

`EmitAttentionProjections`: `q = attn_q_b · RMS(attn_q_a · x)` per head, absorbed through `attn_k_b` into the 512-wide latent;
the key = the value = `RMS(attn_kv_a_mqa · x)` (512 wide, `kv_a_norm`); `ValueIsKey(layer) = true` (one cache tensor, as V4.1);
the attention's scale is the model's `1/sqrt(key_length_mla)` (S2: the `AttentionScale` hook, as the legacy's `kq_scale`,
rather than an `EmitQueryKey` rescale of the queries, which would round once more);
`EmitAttentionOutput`: `attn_v_b` per head, then `attn_output`. Exactly the legacy's NoPE branches (`n_rot == 0`). The
named value `q_a` (the low-rank query row) feeds the indexer.

### 3.3 G3: the pooled indexer

Per MLA layer, as QSA ([qwen4exp-on-shared-runtime.md §2.3](qwen4exp-on-shared-runtime.md#23-qsa)) with GLM's pooling:

* **Cache.** An extra cache of the layer (`ExtraCaches(layer)` -> `ExtraCache(Width: 2·128 or 3·128, Ratio: 1)`): every step
  writes its rows' `[LayerNorm(indexer.attn_k · x) | indexer_compressor_gate · x]` (the legacy packs `[key | gate]` per cell,
  cpp:1420, 3747-3756). Slot growth, copies, checkpoints and their files move it with the rest.
* **Pools.** A pool is `kpool` consecutive cells; its key is `Σ_m key_m · softmax_m(gate_m + ape[m])` (per channel, over the
  pool's members; `ape` is `[128, 4]`, the member's slot in the pool). Option (a): computed at selection time from the cached
  `[key | gate]` rows of the visible window (one `SoftMax` over a `[4, 128, pools]` view, `Mul`, `SumRows`; cost linear in the
  window per selecting step). Option (b): QSA's form, the pooled key written into its last member's row once the pool
  completes (3·128-wide rows; decode pays nothing). D5 picks; (b) matches QSA's decode cost.
* **Scores and selection.** `iq = indexer.attn_q_b · q_a` (NoPE), `iw = indexer.proj · x / sqrt(128 · heads)`,
  `LightningIndexer(iq, pooled keys, iw, pool mask)`; a pool scores only once complete at or before the row;
  `TopK(min(pools, top_k / kpool))`; `TopKMask(mask, picks, cells: [kpool, pools], extra: the row's incomplete tail)`;
  `FlashAttnExt` over the window with that mask and `AttentionKvMax`; dense (`EmissionVariant` 'd') while every row sees at
  most `top_k + kpool - 1` cells.
* **S2 (D5 implemented):** the shared pooled selection's at-selection form (`PooledSelectionPlanFor(poolsAtSelection)`: the
  plan's members of every complete pool, an incomplete one reading row 0; `EmitPooledMemberRowsWrite`; `PooledKeysAtSelection`
  with `GraphPooledKeys.SoftmaxGated`): 2 · 128 values a cell, the legacy's KV; QSA keeps the kept form, its digest unchanged.
  `AttentionKvMax` is the budget (67 cells on the fixture) on selecting rows.
* **Determinism.** The legacy's CUDA top-k (CUB) is unordered and non-deterministic on ties; the runtime's `TopK` promises
  descending ids with ties to the lower id on every executor (DeepSeek S5-5). Real-weight comparisons across the cut follow
  the near-tie rule ([§6.1](#61-quality-per-lane-against-that-lanes-frozen-legacy)).

### 3.4 G4: Sinkhorn HC

`EmitStreamInput` = 4 copies of the embedding; `EmitBlockInput` = flat RMS norm, `hc_*_fn` product (F32), the gate affine
(`hc_*_scale` [3], `hc_*_base`), `HcComb(iters = hyper_connection.sinkhorn_iterations, eps)`, `HcPre`, then the sublayer's norm;
`EmitBlockOutput` = `HcPost`; `EmitStreamOutput`/`EmitCaptureRow` = the stream mean (Raon's). The legacy's own arithmetic on
GGML is upstream `ggml_dsv4_hc_*` after a probe, so the GGML lowering reproduces it. The helper lifted from
`DeepSeek4RuntimeModel.HcGates` serves both families (DeepSeek's digest unchanged: `RuntimeFamilyDigestTests`).

### 3.5 G5..G7

* **G5 dense clamp:** a `DenseSwigluLimit(layer)` hook beside `ExpertSwigluLimit`, emitting `ClampedSwiglu` and declining the
  `SwigluFfn` region where set (every other family's program unchanged).
* **G6 host experts:** activation 4 as DeepSeek; D7 asks whether a clamped hot tier is wanted.
* **G7 vision:** the tower program per #487's pattern; image rows through the media queue; video stays frames as images if the
  chat layer sends them (the legacy accepts images only); audio refused.

### 3.6 G9: placements

* **TP (per-rank graphs, every executor that has them):** KDA heads split across ranks where 64 / T divides (every per-head
  tensor sliced; the conv constant sliced per q/k/v block; the delta state per rank); MLA query heads split, the latent K=V
  row replicated (one KV head, as V4.1); the pooled indexer, its caches and its top-k replicated (every rank selects the same
  pools; the legacy's rule); HC mixes, router, norms, embedding replicated; routed experts by width (the runtime's expert TP;
  `TensorParallelKeepsOneDevicesRows` where a down projection's input does not split into whole quantization blocks), shared
  and dense FFNs by width; `AllReduce` before every HC crossing (the legacy reduces attention partials before the nonlinear
  HC; the runtime's block output is the reduced sum, the same order).
* **Layer split:** whole-layer stages (streams carried); the KDA state and the indexer caches stay with their layers.
* **Multi-node:** the DeepSeek S8b mechanisms (graph-only families: node stages as graphs, the node payload = streams; nested
  distributed TP via `DistributedTensorParallelGroup`); speculation across multi-node TP refused by name (the legacy refuses
  media, speculation and slots across nodes entirely).
* **Host experts:** `--n-cpu-moe`/`--cpu-moe`/auto through `ExpertPlacementPlanner`; on `--backend cuda` too (the legacy's direct
  engine refused it: a capability gained, D10).

### 3.7 G10..G12

Serving needs nothing GLM-specific (G10). Loading follows the shared loader (G11). The direct-CUDA engine is replaced by the
CUDA graph executor (G12); its kernels move only where S6 measures a fused region faster than the executor's general kernels
(the engine's 2026-09 measurements, `docs/models/glm.md` and the campaign record, say where its time went: experts 751 of 1,072 ms
of a pp512, decode GPU-bound in ~1,500 small kernels a token, CUDA-graph capture +4.7% decode). After the deletion the
`tensorsharp_glm_kernels` module and its PTX go (the kernels the executor did not take), with the committed-PTX regeneration
rule (nvcc 13.0.88, the baseline reproduced byte for byte first) - if nothing moved into another module, deleting the `.cu` and
`.ptx` needs no regeneration of other modules.

### 3.8 G13: the NextN (MTP) head

The checkpoint carries one NextN block (`glm5-next.nextn_predict_layers` = 1, `block_count` = 46: trunk blocks 0-44 and
the NextN block `blk.45`; read from unsloth/GLM-5.3-Flash-GGUF a38483c8 UD-Q3_K_XL on 2026-12-13). Block 45 holds
`nextn.eh_proj` [8192 -> 4096], `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`, an MLA attention block with its own
pooled DSA indexer and compressor (`attn_q_a/q_b/kv_a_mqa/k_b/v_b`, `indexer.*`, `indexer_compressor_*`), and the
288-expert MoE FFN with its shared expert; it has **no** `hc_*` weights (the trunk's 4 hyper-connection streams enter it as
one hidden row). `glm5-next.attention.indexer.index_share_mtp` = true: the MTP layer shares the trunk's indexer selection;
which selection, and how the 4 HC streams become the `hnorm` input, are pinned against the model's reference code before
any kernel work (Magnitude's `glm5-next` family, Apache-2.0, may be read for semantics; the GLM-5.x NextN in
`GlmDsaModel.Speculative.cs` / the native glm-dsa path is the closest in-tree precedent, MLA without HC).

On the runtime it is a draft layer like Qwen 3.6's NextN and DeepSeek V4.1's MTP: `--spec` engages it (embedded drafter) and,
since D25, is what loads it (a load whose speculation does not draft with a per-token head reads none of its tensors),
its KV and indexer state live beside the trunk's in the slot (checkpoints and rewind carry them), and the verify window
reuses S5's KDA snapshots. Synthetic fixtures gain a NextN block (the builder writes `blk.<n>.nextn.*`), with an F32 numpy
reference of one draft step as its oracle (no legacy reference exists).

**S5 (done on the Mac, [§7.4](#74-s5-status-speculation-mac-part)):** pinned against Magnitude's `glm5next` family (its
`HeadInput::Combine`, `HeadChain::Output`, `HeadHistory::Own`; transformers' `Glm5NextForConditionalGeneration`): the input is
`eh_proj · [RMS(e) · enorm ‖ RMS(h) · hnorm]` with h **the trunk's final-normed row** (`output_norm` over the 4 streams' mean,
what the trunk's head reads; the shared draft layer with `DraftChainsStream` false), one plain-residual layer (`attn_norm` /
`ffn_norm` pre-norms, residual adds) of the trunk's MLA with its **own** pooled indexer over its own rows, and the MoE; then
`shared_head_norm` into the trunk's `output.weight`, the normed row chaining the next step. `index_share_mtp` lets chained steps
after the first reuse the first's selection; the head selects on every step instead (as Magnitude does; D24). The family's part
is `Glm5NextRuntimeModel.NextN.cs` (the draft layer count, its weights, plain block hooks for it); the shared runtime honours
`ValueIsKey` and extra caches on draft layers (no other family's draft layer declares either).

## 4. Per-backend lanes

| Lane | Legacy today | Runtime target | Notes |
|---|---|---|---|
| `cpu` (managed) | managed per-op path: one sequence, n-gram, no vision, **per-cell indexer, no clamp** (a different algorithm past the sparse budget) | `ManagedGraphExecutor`: everything incl. slots, batching, vision tower, TP on the managed executor (multi-node TP's first lane) | frozen; the runtime is held to it in the dense regime, to the native lanes' algorithm past it (D1) |
| `ggml_cpu` | native executor; TP only as the explicit loopback fixture (`TS_GLM_TP_OVERSUBSCRIBE=1`) | GGML executor; the reference GGML lane on the Mac | frozen |
| `ggml_metal` | native executor (KDA, HC ops on Metal where `supports_op` allows) | GGML executor | frozen |
| `mlx` | none | new lane (D2), synthetic gates only; needs the MLX KDA kernel for speed | no legacy: held to the managed / ggml_cpu frozen values (DeepSeek S2 allowance 4's rule) |
| `ggml_cuda` | native: layer split, local TP (segmented), multi-node TP + layer split, `--n-cpu-moe`, slots, fused batched decode, vision, n-gram | GGML executor: all of it | VM freeze (S0-VM) |
| `ggml_vulkan` | native: layer split, TP (`GgmlMultiDevice`), `--n-cpu-moe`, slots | GGML executor | VM freeze; Vulkan KDA S_v 128 supported upstream |
| `cuda` (direct) | `GlmCudaEngine`: layer split, engine slots and batched decode, captured decode, vision (encoded on CPU), n-gram; **no** `--n-cpu-moe`, **no** `--tp`; the serving contract declares concurrent requests one at a time there (`KnownGaps`: ContinuousBatching@cuda) | `CudaGraphExecutor`: layer split, TP, `--n-cpu-moe`, batching (D10: capabilities gained) | VM freeze; the speed bar is this engine ([§6.2](#62-performance-same-lane-abba)) |

## 5. The legacy baseline (stage S0)

### 5.1 Synthetic fixtures and frozen goldens (Mac, done)

`InferenceWeb.Tests/Fixtures/Glm5Next/LegacyGoldens/<lane>.json`, read by `Glm5NextGoldens.cs`, checked by
`Glm5NextFrozenGoldensTests`, written by `eng/validation/freeze-glm5next-goldens.sh` (the writer and the script go with the
legacy in S11; the README beside the files is the record):

* **Fixtures**, written in process (no Python, no download; a missing fixture cannot skip):
  `GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path, 2048, indexerTopK: 64)` - the direct-CUDA campaign's fixture at
  GLM-5.3 Flash's production widths (KDA heads of 128, a 512-wide NoPE latent, a 16 x 128 pooled indexer in pools of 4, 4
  Sinkhorn streams, sigmoid MoE with bias, scale 2.5, clamp 10; layers KDA + dense FFN, MLA, KDA, MLA; hidden 256, vocabulary
  256) with top-k 64, so the selection starts past 67 cached cells; `g5n` keeps its Q8_0 matrices, `g5n-f32` the same values
  in F32 (a new `float32Matrices` option; every other caller's bytes unchanged).
* **12 cases** (6 per fixture): prompt + decode in the dense regime; a 1,100-token prompt past the sparse budget and past the
  native 1,024-row micro-batch in one call, in uneven calls (37, 300, rest) and in micro-batch-aligned calls (1,024, rest),
  each followed by 8 decode steps; 40 greedy steps; the speculative protocol by hand (snapshot, a 4-row verify with every row's
  logits, acceptance by argmax, restore + rewind + re-forward of the accepted prefix; rounds accepting 0, 1, 2, 3, 0, 1 drafts:
  5 rollbacks), then 4 decode steps. No plain rewind case: glm5next refuses truncation other than to 0 or to the head.
* **Lanes:** `cpu` (managed), `ggml_cpu`, `ggml_metal` on the M5 Pro, every `TS_GLM_*` / `MAX_CONTEXT` / `TS_PREFILL_CHUNK` /
  `TS_CPU_MOE_THREADS` unset (n_ctx 2,048, n_ubatch 1,024, 18-thread CPU pool; Metal: native HC ops, flash attention and the
  fused indexer on). Every case ran twice in the writer and again in a second process: **byte for byte on every lane**
  (12 / 12 per lane). `Glm5NextFrozenGoldensTests` (always run: fixture SHAs, output SHAs / norms, tokens implied by the logits,
  the aligned-call property; Bench: the legacy self-checks) holds the files.

Measured spreads (relative L2 of the logits, worst output):

| lane | uneven calls vs one call: Q8_0 / F32 | 1,024-row aligned calls vs one call |
|---|---|---|
| `cpu` | 0 (bit-equal) / 1.6e-7 | Q8_0 4.2e-3 (8 / 9 bit-equal); F32 1.9e-7 |
| `ggml_cpu` | 7.4e-3 / 0 (bit-equal) | bit-equal |
| `ggml_metal` | 8.8e-5 / 8.9e-5 | bit-equal |

Cross-lane (recorded, never gated): dense regime Q8_0 medians 7.9-8.7e-3; F32 `cpu`~`ggml_cpu` 4.9e-5 (worst 5.8e-5),
Metal~CPU lanes 1.3-1.6e-4 (worst 3.2e-4). Selecting regime: F32 `ggml_cpu`~`ggml_metal` medians 3.2-4.2e-4 with single outputs
to 4.5e-2 (one call) and 1.6e-1 (uneven calls) where a near-tied pool flips; **the managed lane is 0.34-0.36 (median) from both
native lanes on both fixtures** - the §2.1 defect measured: its greedy stream parts from the native lanes' at step 28 (cell 76;
the selection starts at cell 68), its `spec-rollback` stream at the first verify. The two native lanes' greedy tokens are equal
on both fixtures; the Q8_0 and F32 fixtures part at step 29.

Frozen on the A40 VM by S0-VM with the same script (two writer processes, byte-identical, and a second-process self-check
each): `ggml_cuda` and `ggml_vulkan` (12 cases; uneven-call spread Q8_0 3.8e-2 / 4.7e-4, F32 5.5e-4 / 1.5e-4; aligned calls
bit-equal) and `cuda` (the direct-CUDA engine refuses F32 experts, so the Q8_0 fixture's 6 cases only; uneven 4.0e-2, aligned
bit-equal); the fixtures README holds the cross-lane record. Not frozen: vision (no synthetic GLM-OCR mmproj
exists yet, and the legacy's managed text path drops images, so the vision goldens are S7's first step on `ggml_cpu` /
`ggml_metal`, as DeepSeek's S7 did); the fused batched decode and slots (a serving property: the runtime is gated on its own
content independence, S4); local TP and layer split (the legacy's `ggml_cpu` loopback TP needs `TS_GLM_TP_OVERSUBSCRIBE=1`,
which tests may not set; S8 compares placements on the VM); the n-gram drafter through `SpeculativeDecoder` (its stream equals
plain greedy by the legacy's own tests; the frozen script covers the verify/rollback numerics); MLX (no legacy).

### 5.2 Real weights (VM, S0-VM, measured)

Measured 2026-12-13 by the legacy (main 94e7ffdc, built Release with CUDA and Vulkan) on the campaign's VM: 4x A40 (46,068
MiB, driver 595.112.07, CUDA 13.2; GPU0-1 and GPU2-3 on separate NUMA nodes, SYS between the pairs), Xeon Gold 6342, a
200 GB memory cgroup and a **32.3-CPU quota** (`cpu.max`; `nproc` says 96), 1 TB NVMe overlay, Linux 6.8, .NET 11.0.101,
ggml bb877c0c unchanged. Weights: `unsloth/GLM-5.3-Flash-GGUF` a38483c8, **UD-Q3_K_XL** (4 shards, 147,535,922,080 bytes) and
`mmproj-F16.gguf` (the VM has F16, not the BF16 the plan named), every file checked against its LFS sha256. NVIDIA's Vulkan
ICD enumerates the four A40s, so `ggml_vulkan` was measured too. Tools: `eng/TeacherForcedNll`,
`eng/validation/tfnll-paired.py`, `glm53flash-serving-{bench,abba.sh,summary}`, `glm53flash-greedy-cases.py`,
`run-full-suite-chunked.py`; the raw record is the ignored `artifacts/glm53/s0vm-report.md` (+ `artifacts/glm53/s0vm/`).

**Placements.** `ggml_cuda --layer-split 4`, `cuda --layer-split 4` and `ggml_vulkan --layer-split 4` load at the defaults.
**`--tp 4` does not**, on ggml_cuda or ggml_vulkan, at any context (refused at 1,048,576, 20,480 and 8,192 tokens: the
loader estimates 40.1 GiB of weights a rank against 41.1 GiB usable after its 3 GiB `TS_GLM_VRAM_RESERVE_MB`; its advice is
`--n-cpu-moe 5-6`). Loaded, a rank holds ~35.4 GiB (141.7 GiB over 4) and keeps 8.0-8.7 GiB free, so the estimate is ~4.7 GiB
high. The TP baselines (**tp4-fit**) therefore run `TS_GLM_VRAM_RESERVE_MB=1024` with every routed expert in VRAM (the
segmented TP path); the `--n-cpu-moe` TP path was not measured. Every serving run sets `MAX_CONTEXT=20480`: left alone the
layer split sizes the context to fill VRAM (561,152 tokens), a sequence slot then costs 2.5 GiB on device 0 and a second one
does not fit, so prefix reuse and C = 4 stop working.

**Quality** (teacher-forced NLL, the second half of each window scored: one prompt forward of ctx/2 - 1 tokens, then decode;
corpus = main's `docs/*.md` concatenated in name order, 445,970 tokens; paired against `ggml_cuda` layer split 4):

| lane / placement | ppl 20 x 4,608 (46,080 scored) | top-1 | ppl ratio, t | argmax agree | McNemar p | mean \|dNLL\| | top-10 \|dlogprob\| | ppl 20 x 1,024 |
|---|---|---|---|---|---|---|---|---|
| `ggml_cuda` ls4 | **8.5751** | 54.79% | - | - | - | - | - | **10.4232** |
| `cuda` ls4 | **8.5874** | 54.86% | 1.0014, 1.33 | 93.1% | 0.39 | 0.127 nat | 0.230 | **10.4452** (1.0021, t 0.78) |
| `ggml_cuda` tp4-fit | **8.5889** | 54.98% | 1.0016, 1.04 | 93.3% | **0.0076** | 0.129 nat | 0.234 | not run |
| `ggml_vulkan` ls4 (10 chunks) | **9.0533** (ls4 on the same 10: 9.0197) | 53.25% | 1.0037, 1.09 | 92.0% | 0.21 | 0.144 nat | 0.248 | not run |

A repeat of the first 2 chunks in a fresh process is **bit-identical** on ggml_cuda ls4, cuda ls4 and tp4-fit. Vulkan takes 473 s
a chunk (decode slows with depth), so it has 10 chunks, not 20. Two legacy placements already part at McNemar p < 0.01 (ls4 vs
tp4-fit, tp4 the better one) and agree on 93% of argmaxes with 0.13 nat mean |dNLL| a token: §6.1's real-weight gates must
compare a runtime placement with **the same legacy placement**, never across placements.

**Greedy references** (8 fixed prompts, <= 256 tokens, think:false - served at effort low - greedy pinned on the server):
identical across every round of every placement; teacher-forced with TeacherForcedNll `--cases` (prompt rendered as the
server renders it) the argmax is the generated token at **every** position on ggml_cuda ls4, tp4-fit, cuda ls4 and vulkan ls4
(the files carry the top-10 and the top-2 margin per token for the near-tie rule). Across placements the streams part within
8-475 characters on 7 of 8 prompts. **Image answers** (`mmproj-F16`, the 4 labeled images of `eng/minimax-m3-bench-media`): 4/4
on ggml_cuda ls4, tp4-fit, cuda ls4 and vulkan ls4, 2 rounds each, same answers.

**Speed** (`glm53flash-serving-bench.py`, median over rounds of each round's median, (min-max over rounds); 3 rounds on the CUDA
lanes, 2 on Vulkan; prompts sized by the server's own count, a different body per repeat, the same in every arm; greedy;
`--no-prefix-cache` except the reuse session; the cold load after evicting the shards from the page cache, 150 -> 6 GB):

| metric | ggml_cuda ls4 | ggml_cuda tp4-fit | cuda ls4 | ggml_vulkan ls4 | ggml_vulkan tp4-fit |
|---|---|---|---|---|---|
| load cold, ready / loader (s) | 29.3 / 26.3 | 30.3 / 27.3 | 26.8 / 23.2 | 41.9 / 37.9 | 35.8 / 33.0 |
| load warm, ready / loader (s) | 27.3 / 24.5 | 12.9 / 9.9 | 8.4 / 5.0 | 30.6 / 27.2 | 19.6 / 16.6 |
| decode, short prompt (tok/s) | 33.00 (32.98-33.03) | 35.07 (34.49-35.73) | 32.90 (32.90-32.91) | 12.45 (10.88-14.02) | 15.99 (15.99-16.00) |
| TTFT, short prompt (ms) | 254 | 342 | 361 | 1,141 | 421 |
| prefill ~512 / 2K / 4K / 16K (tok/s) | 599 / 762 / 748 / 646 | 669 / 748 / 778 / 710 | 534 / 951 / 969 / 874 | 187 / 296 / 288 / 255 | 582 / 814 / 800 / 692 |
| TTFT ~16K (ms) | 25,380 | 23,098 | 18,743 | 64,314 | 23,712 |
| decode after ~512 / 4K / 16K (tok/s) | 32.9 / 29.1 / 22.2 | 34.7 / 29.5 / 22.1 | 32.3 / 30.2 / 29.8 | 13.9 / 12.5 / 4.2 | 16.7 / 14.2 / 14.5 |
| C = 4 aggregate (tok/s) | 31.9 (31.9-32.0) | 30.2 (29.0-30.5) | 28.3 (28.3-28.3) | 11.0 | 14.7 |
| n-gram prompts plain / `--spec-type ngram` (tok/s) | 33.1 / 38.8 | 36.4 / 19.9 | 32.6 / 67.5 | 7.0 / 12.9 | 16.5 / 2.5 |
| n-gram acceptance | 98.6% | 98.5% | 98.5% | 98.3% | 98.6% |
| multi-turn reuse (tokens from the cache: turn 1, turn 2) | 2,126/2,142 (TTFT 216 vs 3,016 ms), 0/2,248 | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| VRAM peak per GPU, any session (MiB of 46,068) | 39,334 / 38,997 / 38,805 / 36,693 | 42,428 / 41,919 x3 | 37,655 / 37,171 / 36,515 / **44,585** | 38,729 / 38,573 / 38,032 / 36,301 | 41,166 / 40,654 x3 |
| free after load (GiB) | 9.7 / 10.1 / 10.2 / 12.1 | 8.0 / 8.5 x3 | (9.7 GiB of F16 prefill copies) | 10.0 / 10.4 / 10.4 / 12.3 | 8.2 / 8.7 x3 |
| host RSS peak (GiB) | 2.0 | 3.4 | 2.1 | 2.0 | 2.1 |

Run-to-run spread (max - min over rounds, of the median): cuda ls4 <= 0.4% on every metric; ggml_cuda ls4 <= 0.3% on decode
and C = 4, 0.3-1.7% on prefill (512: 1.7%) - §6.2's x0.98 band holds where the spread is <= 1%; tp4-fit spreads 1-11% (decode
after 4K 10.5%, TTFT short 11.2%), so its bands sit at §6.2's x0.95 floor; Vulkan ls4 decode spreads 8-25%. n-gram output equals plain greedy on every placement and round (lossless). C = 4 brings no
aggregate gain on any placement (the legacy runs the server's PerSequence plan). The legacy's prefix reuse works on ggml_cuda
layer split only, for a reply the client sends back as received with no reasoning; a reply whose reasoning comes back inside
`<think></think>` is not reused, nor is anything on cuda, TP or Vulkan.

**Main's known full-suite failures on the VM** (`run-full-suite-chunked.py`: every `InferenceWeb.Tests` class in 28 chunks of
40 plus a remainder chunk, which ran 0 tests; ts-base = main 94e7ffdc; every failing group re-run alone in a fresh process):

* **cuda pin** (`TS_TEST_GGML_BACKEND=cuda`, 66 min): 17,011 passed, **5 failed**, 997 skipped, no chunk aborted. Reproduced
  alone (deterministic here): `HostPinLifetimeTests.AReloadedModelLocksWhatTheFirstLoadLockedAndNoMore` and
  `.AModelDisposedBesideALiveOneGivesBackOnlyItsOwnLocks` ("the prompt streamed no locked experts"),
  `Qwen35RuntimeTests.TradedOutExpertsAreLockedBeforeTheyLeaveTheTierWithoutPackedCopiesOnDirectCuda` ("no trade was made"),
  `Qwen35RuntimeTests.DirectCudaTensorParallelDecodeReplaysItsRecording(dense)` ("0 recordings, 0 replays"). **Order-dependent**
  (failed in its chunk, passes alone): `PendingDeviceCopyTests.AFailedPreloadLeavesNoUnwrittenDeviceCopy`. The GLM classes gated
  on `TS_TEST_GLM_CUDA=1` (9 classes, run apart): 28 passed, 0 failed, 11 skipped.
* **vulkan pin** (`TS_TEST_GGML_BACKEND=vulkan`, 65 min): 16,440 passed, **28 failed**, 1,277 skipped, no chunk aborted; all 28
  reproduce alone: MiniMax-H3 denoiser/LoRA/Turbo tests x18 (the product refuses ggml_vulkan: `NotSupportedException`, a test
  gate gap), **`RaonRuntimeTests` x3 on the ggml executor (relL2 NaN: `PinnedGgmlBackendMatchesTheManagedBackend`,
  `CheckpointsContinueExactly`, `ChunkedPrefillMatchesOneChunk`)**, `SharedRuntimeConformanceTests` qwen3vl (relL2 1.31e-3),
  `GptOssRuntimeTests` x2 (mxfp4 host experts 0.157, mixed q/k/v 2.8e-2), `DiffusionGemmaRuntimeTests.GgmlMatchesManaged`
  (2.6e-2), `Qwen35RuntimeTests` x3 (the two direct-CUDA ones above, and `HostExpertScaleSidecarsApplyToPrefillAndDecode`
  NVFP4 untiered 3.0e-2 > 2e-2). Raon is the runtime's KDA template family (§3): its NaN on ggml_vulkan is the first thing the
  GLM runtime family's Vulkan lane must rule out (the legacy's own Vulkan KDA, `ggml_gated_delta_net_ext`, scores normally).

Not measured: `--n-cpu-moe`/`--cpu-moe` placements (on any backend, and the TP refusal's own advice); multi-node; 32K prompts and
C = 1/2/8 (only C = 4; the 20,480-token cap keeps TP comparable); `ggml_vulkan` NLL past 10 chunks and at 1,024, and its tp4-fit
greedy cases; UD-Q4_K_XL (the 2026-09 6x A40 records stay context); the KDA verify snapshot memory (D3) on its own; the BF16
mmproj.

## 6. Gates

All logs, reports and snapshots go to the ignored `artifacts/` or `docs/validation/`; every report records ggml bb877c0c, the
device, the driver and file sha256s; a skipped or unavailable scenario is reported as **not run**. Tests never set process
environment variables; options vary through model seams.

### 6.1 Quality (per lane, against that lane's frozen legacy)

Lanes are never compared with each other, except where D1 names the reference.

* **Synthetic F32 fixture** (`g5n-f32`): runtime vs frozen legacy per output, relative L2 and largest difference over the
  largest value, bound **max(10 x the lane's legacy uneven-chunking spread, 1e-4)**: `cpu` 1e-4, `ggml_cpu` 1e-4,
  `ggml_metal` 8.9e-4 (§5.1). Where the runtime emits
  the legacy's ops in the legacy's order on `ggml_cpu`, byte equality is the goal and is reported. A bound may tighten from the
  runtime's own measured chunking spread, never widen, except by an allowance written here with its evidence (DeepSeek's S2/S3
  allowances are the precedent: an output where two frozen legacy lanes disagree past the bound is held to twice their
  distance).
* **Synthetic Q8_0 fixture** (`g5n`): median relative L2 <= max(the lane's legacy uneven-chunking spread, 1e-3) (`cpu` 1e-3,
  `ggml_cpu` 7.4e-3, `ggml_metal` 1e-3; the 1e-3 floor is D15), worst output <= 4x that;
  argmax equal where the frozen top-2 margin is above the near-tie bound; greedy tokens equal up to the first near-tie, then
  teacher-forced on the frozen tokens; the speculative script's accepted counts equal or parting at a near-tie, and runtime
  speculation == runtime plain greedy (lossless) on every lane.
* **The managed lane past the sparse budget (D1):** the legacy managed path does not pool (§2.1), so on `cpu` the `sparse`,
  `steps-*`, `spec-rollback` cases are held to the `ggml_cpu` frozen values under the F32 cross-backend rule (10 x the frozen
  `cpu`~`ggml_cpu` dense-regime spread, 5.87e-5 -> 5.87e-4, on `g5n-f32`; the Q8_0 median rule with `ggml_cpu`'s 7.8e-3 on
  `g5n`), and to the `cpu` lane only where every row is within the **managed legacy's** dense regime: its per-cell indexer
  selects past `top_k` = 64 cells (not `top_k + kpool - 1` = 67; S2 measured it: the frozen `cpu` and `ggml_cpu` lanes agree to
  3e-5 through 64 cells and part at 65, by 1.7e-2), so the `decode` cases, the first call of `steps-uneven` and the **first 17**
  greedy outputs (S0 wrote 20).
* **Allowances S2 measured** (each printed with its use by `Glm5NextRuntimeGoldensTests`; DeepSeek's S2/S3 allowances are the
  precedent):
  * **F32 flip:** an output past its bound where the frozen legacy lanes themselves disagree past it (a pool that flips between
    them: 4.5e-2 at one output of the long prompt's decode, `ggml_cpu`~`ggml_metal`) is held to twice their distance there.
  * **Q1 (Q8_0 median):** non-inferiority from the exact arithmetic on every lane: the runtime's median distance from the
    F32-product run (the runtime on the managed executor, `FloatProductsForTests`, the same tokens) within 1.2x the reference
    legacy lane's. Evidence: Q8_0 activation rounding moves the logits 5e-3..1e-2 at any 1e-7 difference upstream, so the frozen
    legacy's own implementations sit 7.9-8.7e-3 apart in the dense regime (`cpu`~`ggml_cpu`; `ggml_cpu`~`ggml_metal` 7.0-9.4e-3),
    above `ggml_cpu`'s 7.8e-3 chunking spread and far above D15's 1e-3 floor: only an op-for-op copy of a lane meets its median
    (the runtime does on `ggml_metal`, 2e-6..2e-5, and on the managed `decode` case, bit for bit). The design's median verdict is
    printed beside it.
  * **Q2 (Q8_0 spikes):** at most two outputs or a tenth past 4x, none past 0.6 (a pool or an expert that flips at a near-tie).
  * **M (MLX F32):** MLX's F32 products truncate to TF32 on M5: held to twice the widest F32 distance between the frozen native
    lanes where they select alike (1.97e-3), beside the cross-backend rule (printed). **M2:** at most two outputs or a tenth of a
    case where TF32 flips a near-tied pool or expert, none past 0.6. Evidence: with `MLX_ENABLE_TF32=0` (a diagnostic run, not a
    test setting) every MLX F32 output met the cross-backend rule at 4.4e-5..6.4e-5. S4b (D17): the router, `indexer.proj` and HC
    mixes exact on MLX leave both needed ([§7.3](#73-s4b-status-the-mlx-kda-kernel)); M and M2 stay.
* **Near-tie rule:** a parting is a near-tie when our token is in the legacy's frozen top 4 at that step and less than the lane's
  tie bound below the legacy's token: synthetic 2x the lane's chunking spread times the largest logit; real weights 0.05 nat
  until the VM's F32 reference gives a TieBound per lane. Pooled top-k flips at near-tied pool scores (0.14% apart flipped a pool
  in 2026-09) are expected and do not fail a gate by themselves; the paired NLL decides.
* **Real weights (VM):** per lane greedy continuations token-identical to legacy or parting at a near-tie; teacher-forced top-10
  |dlogprob| paired non-inferiority (fail if mean(d) - 2.33 SE > 0.10 x legacy's lane mean; McNemar p < 0.01 on argmax);
  **paired NLL over >= 20 chunks of 4,096 tokens**, |t| < 2 and |ppl ratio - 1| <= 0.3% (the legacy's own direct-CUDA vs
  ggml_cuda record at 10 x 4,096: 7.4562 vs 7.4531, +0.04%, mean dNLL +0.0004 nat, SE 0.0013); image answers equal legacy's or
  agreement >= frozen legacy - 1 point.

### 6.2 Performance (same lane, ABBA)

Interleave arms ABBA x 3 rounds on a quiet box, evict the page cache before each load arm, a different prompt body per prefill
repeat, matched decode depth. Bands from the legacy's own repeat spread on the VM: **x0.98** where its run-to-run spread is
<= 1%, else x(1 - 2 x spread), never wider than x0.95. Per lane against that lane's legacy: prefill 512/4K/16K(/32K) >= band;
decode at matched depth >= band; TTFT <= legacy x 1.02 + 5 ms; aggregate at C = 1/2/4/8 >= band (the legacy batches 2..16
rows in one fused graph on GGML); n-gram tok/s >= band and acceptance within 2 points; load <= legacy x 1.05 cold; `--tp N`
>= legacy `--tp N`; `--layer-split N` >= legacy's. **Direct CUDA: >= the legacy `cuda` lane**, which was tuned past ggml_cuda
(2026-09-30, 6x A40, UD-Q4_K_XL, layer split 6, same session: decode 31.39 vs 30.72 tok/s, pp512 478.2 vs 474.4; records, to
be re-measured by S0-VM on the campaign's box and quant).

### 6.3 Memory

Peak VRAM per GPU and host RSS at 512, 16K and 32K contexts and at C = 4: <= legacy + 5% (+ the DeepSeek S9-8 allowance of
1.5 GiB host for the runtime's fixed overhead if the same breakdown holds). KV per token <= legacy's (one K=V latent row + the
indexer rows; the TensorAgent catalog's 12 x (512 + 128) x 2 bytes). A speculating slot's KDA verify state is reported
separately (D3).

### 6.4 Full suites

Before any push: the full chunked `InferenceWeb.Tests` suites on the exact head - cpu + metal pins on the Mac, cuda + vulkan
pins on the VM - every failure checked against main's known list (S0-VM records it), classes run alone where chunk order could
hide a failure; plus the native ctest targets that remain. A targeted run is never PR validation.

## 7. Stages

"Mac" = M5 Pro 48 GB (synthetic lanes cpu / ggml_cpu / ggml_metal / MLX); "VM" = the campaign's 4x A40 (real weights; ggml_cuda,
cuda, ggml_vulkan). Estimates are agent-days including GPU runs.

| Stage | Scope | Must prove | Machine | Size | Parallel with |
|---|---|---|---|---:|---|
| **S0** Oracles | this design; synthetic goldens on the Mac lanes (done); S0-VM: real-weight baselines, the cuda/vulkan/direct-CUDA synthetic lanes, main's known failures | files byte-reproducible per lane | Mac + VM | 2 | - |
| **S1** Runtime pieces | lift `HcGates` into a shared helper; `DenseSwigluLimit`; the GLM pooling expression (D5) as ops; RotarySpec for NoPE; executor conformance for `GatedDeltaNet` with a vector g at S_v 128 on every executor (vs ggml-cpu) | every family's digest unchanged (`RuntimeFamilyDigestTests`); op conformance 1e-6 | Mac | 3 | - |
| **S2** Text family, one device (**done**, [§7.1](#71-s2-status-the-text-family-on-one-device)) | `Glm5NextRuntimeModel`: KDA, NoPE MLA K=V, pooled indexer (D5's at-selection form), Sinkhorn HC, sigmoid MoE + clamps, stream-mean head; behind a test seam (the descriptor still builds the legacy); the NextN block's tensors skipped (S5 attaches it); the KDA plumbing shared with Raon (`DeltaRuleSnapshots`) | §6.1 synthetic on cpu, ggml_cpu, ggml_metal (+ MLX as a new lane at host-loop speed), with the S2 allowances | Mac | 6 | - |
| **S3** Real-weight quality, one family (**done**, [§7.6](#76-s3--vm-parts-status-s4-s5-s7-on-the-4x-a40)) | S2 on ggml_cuda layer split (+ `--n-cpu-moe` where the quant needs it) | §6.1 real weights: greedy, top-10, paired NLL at 4,096 | VM | 3 | S4 |
| **S4** Serving (**Mac part done**, [§7.2](#72-s4-status-serving-mac-part); **VM part done**, [§7.6](#76-s3--vm-parts-status-s4-s5-s7-on-the-4x-a40)) | slots, unified step, batched decode, prefix cache (class R, prompt-end checkpoints), retention, concurrency | batched == alone (content independence), checkpoint rewind == re-prefill, multi-turn reuse >= legacy's (exact prefix), C = 4 == sequential | Mac + VM | 3 | S3 |
| **S4b** MLX KDA (**done**, [§7.3](#73-s4b-status-the-mlx-kda-kernel)) | the MLX vector-g GDN kernel | MLX synthetic gates; speed vs host loop recorded | Mac | 1 | S5, S7 |
| **S5** Speculation (**Mac part done**, [§7.4](#74-s5-status-speculation-mac-part); **VM part done**, [§7.6](#76-s3--vm-parts-status-s4-s5-s7-on-the-4x-a40)) | n-gram and the NextN (MTP) head (§3.8, D13) on the runtime family: verify with snapshots (D3; S5: the saved-input KDA commit), rollback, batched verify; the NextN block's KV/indexer state in the slot and its checkpoints | lossless on every lane (both drafters), the frozen `spec-rollback` case, the NextN step vs its F32 reference, §6.2 speed + acceptance on ggml_cuda and cuda for n-gram and NextN (NextN against plain decoding and n-gram; recorded beside Magnitude's MTP on the same GGUF) | Mac + VM | 4 | S4b, S7 |
| **S6** CUDA and performance | executor kernels/fusions where measured faster (KDA prompt path for a vector g on the CUDA executor's WY/chunked kernels; pooled-key and pool-score kernels; HC pre fusion; captured decode); ggml_cuda fused regions only where faster; Metal pooled attention if worthwhile | §6.2/6.3 on ggml_cuda, cuda, ggml_vulkan vs legacy; Metal/MLX speed recorded | VM (+ Mac) | 7 | S7 |
| **S7** Vision (**Mac part done**, [§7.5](#75-s7-status-vision-mac-part); **VM part done**, [§7.6](#76-s3--vm-parts-status-s4-s5-s7-on-the-4x-a40)) | GLM-OCR tower as a graph program; first a synthetic mmproj + `<|image|>` fixture and its legacy goldens on ggml_cpu / ggml_metal (the legacy's managed text path drops images) | tower rows vs legacy rows (cos >= 0.99999 F32; spread rule on quantized lanes), image answers, encode time <= legacy x 1.02 | Mac + VM | 3 | S4b, S5, S6 |
| **S8** Multi-GPU and host experts | TP per rank (KDA head shards, replicated indexer/HC), layer split, hybrid, multi-node layer split + TP on ggml_cuda (relayed correctness), `--n-cpu-moe` + auto, `--n-cpu-moe` on `cuda` | TP / layer split == 1 GPU within legacy's own spread; §6.2 vs legacy `--tp N` and `--layer-split N`; host-expert runs == accelerator within bound | VM | 5 | S9 |
| **S9** Loading and memory | shared loader parity (contiguous reads, page cache, mapped host experts), device-OOM avoidance at C = 4 x long prompts | load <= legacy x 1.05 cold; §6.3 | VM | 2 | S8 |
| **S10** Switch | the `glm5next` descriptor builds the runtime family (`ServingContract.SharedRuntime(true)`); conformance lists (`LegacyBespokeFamilies`, `KnownGaps`), the dedicated runtime suite, prefix-cache coverage; docs, presets, catalogs re-measured | §6 through the real surfaces (CLI, server OpenAI/Ollama, Web UI) on the VM; Mac synthetic E2E; full suites | Mac + VM | 2 | - |
| **S11** Deletion (**done**, [§7.12](#712-s11-status-the-legacy-deleted)) | Flash-only legacy (§2): managed files, native `build_g5n*`/KDA/HC/vision/TP-comm/pipeline/snapshot code and exports, `GlmCudaEngine` + kernels + PTX, Flash-only tests, retired switches -> removed registry (§9), docs rewritten | full suites on all four pins vs main's known list; a final real-weight smoke (text, image, n-gram, TP, layer split, multi-turn); glm-dsa's suites unchanged | Mac + VM | 3 | - |

Order: S0 -> S1 -> S2, then S3 (VM) and S4 in parallel, then S4b / S5 / S7 in parallel on the Mac while S6 runs on the VM, then
S8 and S9 in parallel, then S10, S11. About **42 agent-days**; the VM is the bottleneck from S3 on. Between S10 and S11 the
legacy is reachable only through the oracle test seam (no user switch).

### 7.1 S2 status: the text family on one device

Commits on `feature/glm53flash-unified` after S1's e0ff7b40 and the D5 decision (9c61cd78): the shared pooled selection's
at-selection form (9e98106d), the gated delta rule with verify snapshots as a shared piece with Raon re-pointed (02be4ff4) and
committed per whole-layer stage (cb710abb), the family (2d018a6a), its gates (27a3ee84), the prefix-cache coverage list
(3df18b36) and the legacy self-check's CPU pool pinned to the freeze's default (da30af41: an MLX host-expert model elsewhere in
the test process sets the native host-expert thread override for good, which the legacy's ggml_cpu arithmetic follows). The family lives in `TensorSharp.Models/Models/GlmDsa/Runtime/`; `GlmDsaArchitecture.CreateRuntimeModel` builds it
(tests), the internal seam `FlashDescriptorBuildsTheRuntimeFamily` makes the descriptor build it (no option reaches it; S10
deletes it). Tensor parallelism is refused (S8); the NextN block's tensors are skipped (S5).

Measured on the Mac (M5 Pro, ggml bb877c0c), worst distance (relative L2 / largest difference) from the lane's frozen legacy:

| Lane | F32 fixture (bound) | Q8_0 fixture: median, worst (design median bound; Q1 ratio) | greedy / speculative |
|---|---|---|---|
| `cpu` (dense: own lane; past 64 cells: `ggml_cpu`'s) | 3.7e-7 dense (1e-4); 4.8e-5 past (5.87e-4), plus one pool flip both native lanes show (4.5e-2) | 0 (decode, bit for bit) .. 8.0e-3, 3.2e-2 (1e-3 / 7.8e-3: FAIL on 4 of 6 cases; Q1 0.98-1.03x) | F32 40/40, rounds 0,1,2,3,0,1; Q8_0 parts at step 36, a near-tie (rank 1, 0.0105 below, bound 0.0134) |
| `ggml_cpu` | 5.9e-5 (1e-4) | 7.3e-3..2.8e-2, 9.1e-2 (7.8e-3: FAIL on 3 of 6; Q1 0.88-1.06x; Q2 2 spikes) | F32 40/40, rounds equal; Q8_0 the same near-tie at step 36 |
| `ggml_metal` | 1.2e-4 (9.2e-4) | 1.8e-6..1.8e-5, 9.3e-5 (1e-3: PASS; Q1 0.99-1.01x) | 40/40 both, rounds equal |
| `mlx` (vs `ggml_cpu`'s) | 9.9e-4 (5.87e-4: FAIL on 5 of 6 cases, 1-8 outputs each; M 1.97e-3) + two TF32 flips (2.5e-2, M2) | 7.6e-3..3.9e-2 (7.8e-3: FAIL on 5 of 6; Q1 0.01-0.15x: closer to exact than the Q8 CPU lanes) | F32 40/40, rounds equal; Q8_0 parts at step 4, a near-tie (rank 1, 0.0026 below) |

No output is bit-equal to the legacy except the managed lane's dense Q8_0 `decode` case (9/9) and the first call of
`steps-uneven`. The runtime's own chunking spread (one call against uneven / aligned calls): `cpu` 2.0e-7 F32 and 0 Q8_0;
`ggml_cpu` 1.4e-5 / 2.6e-5 F32 (the legacy 0: a prompt chunk attends its own fresh rows in F32 and the cached ones in F16), 4.1e-2 /
2.9e-2 Q8_0; `ggml_metal` 4.1e-5 / 7.7e-5; MLX 5.9e-5 / 1.9e-5 F32. Advanced decode steps answer as traced ones, bit for bit
(managed, ggml_cpu, ggml_metal; 106-108 advances across the budget). Whole-layer stages (2 and 4) on the managed executor answer as
one device, bit for bit, the speculative script included. `RuntimeFamilyDigestTests` gains `raon1nano`, `glm5next` and
`glm5next-sparse`; the nine S1 families' lines are byte for byte S1's on both pins, Raon's identical before and after the lift.

Full Mac suites at da30af41 (one `dotnet test` per pin, as main's and S1's): **cpu 0 failed**, 15,388 passed, 1,449 skipped,
16,837 total (S1's e0ff7b40: 0 / 15,332 / 1,446 / 16,778); **metal 0 failed**, 15,338 passed, 1,490 skipped, 16,828 total (S1: 0 on
its second run / 15,282 / 1,487 / 16,769). The +59 tests are S2's (the goldens, chunking, advance and stage theories, the dedicated
suite, three digest families). Two earlier full cpu runs at 3df18b36 each failed the legacy's own Bench self-check
`LegacyOnGgmlCpuReproducesItsFrozenOutputs(g5n/decode)` (5.233e-3); the cause and fix are da30af41's.

Open for later stages: `attn_k_b` / `attn_v_b` (3-D, not routed experts) load dequantized to F32, as Raon's: about 0.7 GB more
than the quantized tensors on the real model's 11 MLA layers (S9 measures; S3 must fit it), and the Q8_0 lanes' arithmetic differs
from the legacy's there (it quantized the queries for those products). Not run: CUDA, Vulkan and direct CUDA lanes (VM); real
weights (S3).

### 7.2 S4 status: serving (Mac part)

The family needed no serving code of its own: S2's emission already runs every per-sequence state (each KDA layer's delta state
and conv window, each MLA layer's K = V latent rows and the indexer's `[key | gate]` rows, the selection plan, the mask, the
`EmissionVariant` per sequence), and the shared slot machinery moves the extra caches with the slot. One shared fix: a checkpoint
file of a family whose attention layers keep K = V rows and no sliding rings (this one; DeepSeek's rings take another path) was
refused. `FlatValueCaches` read a slot's value entry of such a layer (a rank array holding no tensor, not null) as the values, so
the value list came out shorter than the key list and `KvBlockTransfer.Extract` declined; it now reads the keys for every
`ValueIsKey` layer, as its comment always said (`StandardDecoderModel.cs`; no graph changes: `RuntimeFamilyDigestTests` byte for
byte S2's on both pins). The prefix cache serves the family as a recurrent stack: class R, `TruncationKind.None`, end states copied
and donated, prompt-end checkpoints that keep the prompt's last logits, persistable checkpoint files (format 5: the indexer rows
after the KDA states).

**Mac gates** (`Glm5NextRuntimeServingTests`; the frozen goldens' `g5n` (Q8_0) and `g5n-f32` fixtures, cpu and metal pins:
managed, ggml_cpu, ggml_metal, MLX). A step's members: prompts of 300, 40, 66, 120, 20, 60, 90 and 9 tokens, then 10 batched decode
steps: selecting from the prompt, dense throughout, and crossing the 67-cell budget at the second and eighth decode steps.

| Gate | managed | ggml_cpu | ggml_metal | MLX |
|---|---|---|---|---|
| content independence: each member's 11 outputs at 8, 4, 2 a step, its companions' tokens changed (same lengths) | Q8_0 bit for bit (also over 2 stages); F32 2.9e-7 (6/88 bit-equal; bound 1e-4: its F32 expert products round by the run of rows routed to an expert, which the companions' routes set) | bit for bit, both fixtures | bit for bit, both | prompts a step each: bit for bit; prompts batched: F32 bit for bit, Q8_0 2.5e-4 (bound 3.5e-2, MLX's Q8_0 chunking spread: host-routed experts past 16 rows, DeepSeek S4's finding) |
| batched == alone (every member at 2, 4, 8 a step) | Q8_0 bit for bit at 2 and 4; at 8 two members' logits at one step 3.7e-3 / 4.0e-3 (85/88 bit-equal; the states the next steps read stay bit for bit) - bound ggml_cpu's 7.8e-3; F32 4.2e-7 (bound 1e-4) | Q8_0 bit for bit at every width; F32 2.1e-7 (78/88; bound 1e-4) | Q8_0 4.1e-4 (bound 1e-3); F32 3.5e-4 (bound 9.2e-4) | Q8_0 4.7e-4 (bound 7.8e-3); F32 9.5e-4 (allowance M 1.97e-3) plus two TF32 near-tie flips (4.6e-2, 1.2e-1; S2's M2 rule) |
| a decode row beside a 300-token prompt chunk (then both decoding) vs alone | Q8_0 bit for bit; F32 2.2e-7 | bit for bit, both | 2.3e-4 Q8_0, 2.1e-4 F32 | 1.9e-4 Q8_0, 9.4e-4 F32 |
| advanced batched decode steps (8 a step, modes changing) == traced | bit for bit (7 of 10 advanced) | bit for bit (7) | bit for bit (5) | - |
| the shared slot contract (`SlotParity`) | pass (Q8_0, F32) | pass | pass | - |
| caches grown mid-sequence (primary from 256 cells, a slot reserved for 1 token) vs presized, 31 forwards across the budget | bit for bit | bit for bit | bit for bit | bit for bit |
| checkpoints (clone, file, device copies, pooled slots) at 23 (dense), 65 (the tail crosses the budget), 300 (selecting) tokens == fresh prefill | bit for bit | bit for bit | bit for bit | bit for bit (65, 300) |
| through the engine: a prompt sent again (60, 300 tokens) resumes at its end (reused all of it) and a conversation sharing a 64-token public prefix starts from it (reused 64) | replies = the first's = a cold run's | same | same | same |
| C concurrent requests through the engine (prompts 37-700, chunks of 256 beside decode rows) == each alone | C = 4: 4/4 identical (both fixtures; also over 2 stages) | C = 2, 4, 8: 2/2, 4/4, 8/8 (F32 C = 4: 4/4) | 2/2, 4/4, 8/8 (F32 4/4) | C = 4: 4/4 |
| multi-turn reuse >= the legacy's (4 turns + an identical resend; replies 40 tokens) | plain 0, 81, 152, 223, 254 (legacy 0, 81, 152, 223, 0); reasoning dropped 0, 41, 103, 165, 227 (legacy 0 every turn) | same | same | - |

Every reused turn's reply is a cold run's of its prompt, or parts at a near-tie (ggml_cpu Q8_0: relative top-two gaps 1.8e-3..3.1e-3,
the served token second; managed Q8_0: 1.2e-3; bound 2 x 4.1e-2, the runtime's own Q8_0 chunking spread). The legacy's reuse is
measured by `TheLegacyReusesWhatItsRecordSays` on all three Mac lanes (the same numbers) and recorded for the runtime's test after
S11: the legacy keeps each conversation's exact state and nothing else (class N, no truncation for glm5next, no checkpoints), so a
plain turn (GLM-5.3 Flash's template keeps past reasoning, `clear_thinking` false) reuses the whole previous turn on both, while a
turn whose client dropped the reasoning (`<think></think>` where the reasoning was) and an identical resend reuse nothing on the
legacy and the previous prompt / the whole prompt on the runtime (its prompt-end checkpoints).

Off the measured host (CI's x64 and ARM64 runners, the VMs' GPU lanes) content independence and the checkpoints take the batched
rows' bound (at least the runtime's widest recorded chunking spread) and the concurrent streams the near-tie rule (another ISA's
kernels may round a routed product by its run's length): each test prints its bit-equal counts there. Growth and advanced steps
stay bit for bit everywhere (the same shapes on both sides).

Full Mac suites at 0686afce (one `dotnet test` per pin, as S2's): **cpu 0 failed**, 15,454 passed, 1,454 skipped, 16,908 total
(S2's da30af41: 0 / 15,388 / 1,449 / 16,837); **metal 0 failed**, 15,404 passed, 1,495 skipped, 16,899 total (S2: 0 / 15,338 /
1,490 / 16,828). The +71 tests a pin are S4's; the +5 skipped are its VM-only rows (two ggml_cuda-stage rows, three real-weight
tests), not counted as passing.

**Declared** in `Glm5NextRuntimeConformanceTests` (delegating to the serving suite on the managed backend, as DeepSeek's):
`SlotBatchesMatchEachSequenceAlone` (one device: the slot contract and content independence; two stages),
`ConcurrentRequestsAreBatched` (one device, two stages) and `CheckpointsContinueExactly` (23, 65, 300 tokens), beside S2's
`PlacementMatchesOneDevice`. Not yet: `SpeculativeDecodingMatchesPlainGreedy` (S5: declared since, [§7.4](#74-s5-status-speculation-mac-part)),
tensor parallelism and `HostExpertsMatchDeviceExperts` (S8). The descriptor is unchanged (S10).

**VM part (not run here):** `eng/validation/glm5next-serving-vm.sh --model <UD-Q3_K_XL shard 1> --layer-split 4` on the 4x A40:
(1) the serving suites on the ggml_cuda pin (synthetic; adds two ggml_cuda-stage rows, skipped on the Mac); (2)
`Glm5NextRuntimeRealWeightServingTests` in process (`TS_TEST_GLM53_GGUF`, `MAX_CONTEXT`): C = 4 (prompts of about 200, 900, 2,600
and 3,500 tokens) == each alone with partings classified by teacher forcing (near-tie <= 0.05 nat), the legacy's own arm as
context, and the conversation above on real tokens (a 2,000-token first prompt, so every later turn selects) with the runtime's
reuse per turn >= the legacy's and every reused reply a cold run's up to a near-tie; (3) the real server through
`eng/validation/Glm5NextRuntimeHost` (the descriptor seam; S10 deletes it) against the shipped host, driven by
`eng/concurrent-parity.py --n 4` and `eng/validation/multiturn-reuse.py --surface openai --think on|off` (the same nonces on both
arms), summarized per turn (reuse, waste). Not run on the Mac: any GPU lane but Metal, real weights, the CUDA/Vulkan stages.

### 7.3 S4b status: the MLX KDA kernel

Branch `wip/glm53-s4b` (from 10117c4d), commit ee03c3a3. MLX ran KDA's gated delta rule on the host (the executor declined a
vector g): at the real model's 64 heads of 128, 7-8 ms a layer a decode row (~250 ms a token over 34 layers) and 665 ms a 128-row
prompt chunk. `MlxNative.GatedDeltaKda` (`MlxNative.KdaKernels.cs`, TensorSharp-owned Metal kernels through MLX's custom-kernel
API) takes ggml's operands as they are (q unscaled, g as log decays, outputs scaled by 1/sqrt(S)) in ggml-cpu's order, exp(g) by
`metal::precise::exp`: a per-row kernel (one simdgroup a value row, the key channels in registers, T a runtime scalar) for decode
rows and, writing every row's state, for `DeltaRuleSnapshots`' verify windows; the blocked prefill layout of the scalar path with
exp(g) staged per row and channel for prompt chunks. An MLX op composition of the decode step (exp, broadcast multiply, three
batched products) measured ~3x slower a step (32 chained steps at 64 heads: 10.1-11.9 ms against 4.0-5.1 ms, uploads included)
and rounds at TF32. Raon-1 nano emits the same op but refuses MLX (its descriptor), so nothing of Raon's changes.

* **Conformance** (`GraphGlm5NextOpsConformanceTests`, 8 shapes incl. 64 heads and a 40-row chunk): largest difference over the
  largest value 1.5e-7 from the double reference and 2.1e-7 from ggml-cpu (bound 1e-6; the host loop it replaces: 3-4e-7), and
  other bits than the loop on every shape (`MlxGraphExecutor.KdaOnHostForTests`); a mutation of the decay failed all 8.
* **MLX gates** (`Glm5NextRuntimeGoldensTests`, 14/14 with M/M2): F32 worst 1.0e-3 (design 5.87e-4 met on `greedy` only, as S2),
  the two TF32 flips in `g5n-f32/spec-rollback` (2.3e-2, 2.5e-2); Q8_0 within Q1/Q2 (0.01-0.15x the legacy's distance from exact);
  greedy F32 40/40, Q8_0 parting at step 4 at a near-tie (as S2); speculative rounds 0,1,2,3,0,1 on both fixtures. MLX chunking
  spread 7.1e-5 / 2.5e-5 F32.
* **Speed** (`Glm5NextMlxSpeedTests`, 6 rounds ABBA, median (min..max), two runs): `g5n` prompt 512 tokens 62,595 (57,887..
  66,677) and 65,135 (62,863..66,623) tok/s against the loop's 3,589 and 3,751, x17.4; decode at positions 48..111 299.1
  (272.2..305.5) and 283.9 (268.4..308.3) against 183.8 and 197.7, x1.63 and x1.44; `g5n-f32` prompt x18.2 / x18.6, decode x1.46 /
  x1.41. One layer at 64 heads, a program run each (upload, op, download), median of 7 ABBA: decode row 1.6-2.1 against 6.5-8.4
  ms, a 4-row verify keeping its states 4.8-5.3 against 25.2-25.6 ms, 128 rows 7.7-9.6 against 660-665 ms, 512 rows 15.8-19.1
  against 2,645-2,653 ms.
* **D17:** the router (`ffn_gate_inp`), `indexer.proj` and the HC mixes (`hc_*_fn`) with F32 operands on MLX (the
  `ExactFloatRowProducts` hook given an MLX branch, `GraphProductPrecision.F32Operands`, the executor's three-GEMM split) leave the
  F32 fixture past 5.87e-4 at 1-8 outputs a case (worst 1.0e-3) and both TF32 flips in place, and decode on the F32 fixture ran at
  0.897 / 0.953 / 0.915 of TF32's (three ABBA runs; the Q8_0 fixture, where only the router and `indexer.proj` are F32: 0.945 /
  0.948 / 1.017). So M and M2 stay and the change is not kept (its patch and logs in `artifacts/glm53/s4b/`). Diagnostic: every
  2-D float product exact removes the flips and meets 5.87e-4 but for one output (5.98e-4), at 0.846 of decode on the F32
  fixture; what then still runs at TF32 is MLX's SDPA and the 3-D F32 products (`attn_k_b` / `attn_v_b`, the F32 expert stacks).
* `RuntimeFamilyDigestTests` (10117c4d against ee03c3a3, cpu and metal pins): 70 of 72 lines a pin byte for byte (base = S2's),
  `qwen35-dense`/`qwen35-moe` on MLX included (the scalar path, its result assembly now shared); only `glm5next` and
  `glm5next-sparse` on MLX change (the kernels replace the host loop); `raon1nano` on MLX is still the descriptor's refusal.
* Full Mac suites at ee03c3a3 (one `dotnet test` per pin): **cpu 0 failed**, 15,399 passed, 1,449 skipped, 16,848 total (S2's
  da30af41: 0 / 15,388 / 1,449 / 16,837); **metal 0 failed**, 15,349 passed, 1,490 skipped, 16,839 total (S2: 0 / 15,338 / 1,490 /
  16,828). The +11 a pin are S4b's (the two new KDA shapes across the executors' theories, the 512-row speed case, the family's
  speed bench).

Not run: Raon-1 nano on MLX (refused by its descriptor); real weights on MLX (no checkpoint fits the Mac, D2); the kernels on a
device other than the M5 Pro.

### 7.4 S5 status: speculation (Mac part)

Commits on `feature/glm53flash-unified` after b42531d5: the saved-input form of the shared `DeltaRuleSnapshots` (3e6c2983, the KDA
commit), draft layers honouring `ValueIsKey` and their extra caches in the shared runtime (83a01784), the family's NextN draft layer
and saved-input KDA verify (091320ed), the Mac gates and the NextN reference (bbc5beb9), the VM part (6353ef3d). Both drafters run
through the runtime's one implementation of each (the speculative decoder, the engine's batched verify, the shared draft layer and
its draft chains); the family adds no speculative loop of its own.

* **The NextN head** ([§3.8](#38-g13-the-nextn-mtp-head)): `Glm5NextRuntimeModel.NextN.cs` declares the block the draft layer
  (the checkpoint's first NextN block; later ones are not read) and plain block hooks for it; the shared draft layer does the rest
  (the input, the head, the chain, the catch-up, the trunk following the prompt into it, batched draft chains). Its K = V rows and
  indexer rows are the slot's: checkpoints, clones and files carry them as every layer's.
* **The KDA commit (D3):** verify windows keep their rows' operands, not a snapshot a row ([§3.1](#31-g1-kda)); the snapshot form
  stays behind a test seam (`kdaVerifySnapshotsForTests`) to hold the two to each other.
* **Fixtures:** `WriteGlm5NextCudaFixture(nextn: true)` appends the NextN block (MLA + pooled indexer + 8-expert MoE + `nextn.*`,
  no `hc_*`) to the frozen fixtures' trunk: `g5n-mtp` (Q8_0) and `g5n-mtp-f32` are other files; the frozen fixtures' bytes and
  SHA-256 are unchanged (the frozen goldens' fixture checks pass), and the trunk's outputs are bit for bit the frozen fixtures'.

**Mac gates** (`Glm5NextRuntimeSpeculationTests`, cpu and metal pins; the n-gram rows on `g5n`/`g5n-f32`, the NextN rows on
`g5n-mtp`/`g5n-mtp-f32`; prompts of 54 tokens, whose windows straddle the 67-cell budget, and 100, selecting from the prompt):

| Gate | managed | ggml_cpu | ggml_metal | MLX |
|---|---|---|---|---|
| the NextN block is a per-token draft head; the trunk's 31 greedy outputs with it loaded == without, both fixtures | bit for bit | bit for bit | bit for bit | - |
| speculative decoder, n-gram-style scripted drafts (rounds right 0, 1, 2, 3 then wrong; 37 drafted, 18 accepted, 13 verify windows, 10 rolled back a prompt), == plain greedy | 32/32 tokens, both prompts and fixtures | same | same | same |
| ... windows straddling the budget and rolled back there | from 64 (kept 1 of 4) and 65 (kept 2 of 4) | same | same | same |
| speculative decoder, the NextN head drafting every step (gate 0; 90 drafted, 0 accepted: a random head; 31 windows, every one rolled back to its anchor, at every position across the budget), == plain greedy | 32/32, both | same | same | same |
| through the engine, C = 1 and C = 4 (batched verify over 4 slots; prompts 57, 65, 90 and 30 tokens, 28 new), n-gram and NextN, == plain decoding | token for token | token for token | token for token | token for token |
| the frozen `spec-rollback` case (S2's gates, the legacy protocol: restore, rewind, re-forward) | pass (F32 3.4e-5 vs `ggml_cpu`'s; bound 5.87e-4) | pass (F32 3.4e-5; bound 1e-4) | pass (F32 7.8e-5; bound 9.2e-4) | pass (F32 median 6.3e-4, two M2 flips as S2) |
| saved-input commit == snapshots (the `spec-rollback` script, 16 outputs, rounds 0, 1, 2, 3, 0, 1) | bit for bit, both fixtures | bit for bit | bit for bit | bit for bit |
| checkpoints with the NextN layer (clone, file, device copies) continue as a fresh prefill | 23, 65: bit for bit | 65, 300: bit for bit | 65, 300: bit for bit | - |
| speculating requests through the prefix cache (a resent 60- and 300-token prompt resumes at its end; a 64-token shared prefix) | reused 60, 300, 64; replies = cold | same | same | - |
| batched NextN draft chains (`TryDraftChainBatch`) == each request alone | pass (test seam: only CUDA/Vulkan executors read draft ids on the device) | - | - | - |
| the NextN draft step (P = 40 dense, 66 crossing the budget, 103 selecting; two chained steps each) vs the float64 reference: worst relative L2 / largest difference of logits and the chained row | 3.6e-7 (bound 1e-5) | 2.7e-7 (1e-5) | 8.3e-5 (9.2e-4) | 1.6e-4 (allowance M 1.97e-3) |
| ... the draft token the reference's (6 steps; top-two margins 1.8e-2..2.2e-1 of the largest logit) | 6/6 | 6/6 | 6/6 | 6/6 |

**The NextN reference** (`eng/validation/glm5next-nextn-oracle.py`): its own GGUF reader and float64 numpy over the F32 fixture,
from the model's definition (not TensorSharp's graphs, not the legacy): the head's input, the plain-residual MLA with its own pooled
indexer (pool keys by the gated softmax with the per-slot embedding, top `top_k / kpool` pools with ties to the lower pool, the
tail), the sigmoid MoE with its clamps and shared expert, `shared_head_norm` and the trunk's head. Inputs both sides make the same
way (tokens by `Glm5NextGoldens.Tokens`, conditioning rows by the fixture builder's xorshift), the head's history caught up, two
chained steps; the fixture's SHA-256 is held. Each selecting step's top-k boundary gap is printed (5.5e-2..1.6e-1 of the largest
pool score), so the cases are not near-tied pools. The bound on the CPU lanes is F32 rounding of sums of at most 2,048 products
(1e-5, 30x the measured); elsewhere the lane's F32 bound against its frozen legacy (S2).

**D3's memory gate**, measured on the fixture (the allocations equal the closed forms: live states 141,312 B a KDA layer, verify state
37,920 B saved inputs and 549,888 B snapshots at a four-row capacity) and projected to GLM-5.3 Flash's geometry (34 KDA layers of 64
x 128, conv 4; 11 MLA layers of 512 + 2 x 128 F16 values a cell; the legacy: each slot's states and K/V, one snapshot arena of a slot's
KDA states for every slot) at C = 4 speculating slots:

| context | legacy | runtime, saved inputs | ratio | + the NextN head's rows (D25) | ratio | runtime, snapshots | ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 761 MiB | 777 MiB | 1.021 | 780 MiB | 1.025 | 2,902 MiB | 3.814 |
| 4,096 | 992 MiB | 1,008 MiB | 1.016 | 1,032 MiB | 1.040 | 3,133 MiB | 3.159 |
| 16,384 | 1,784 MiB | 1,800 MiB | 1.009 | 1,896 MiB | 1.063 | 3,925 MiB | 2.200 |
| 32,768 | 2,840 MiB | 2,856 MiB | 1.006 | 3,048 MiB | 1.073 | 4,981 MiB | 1.754 |

The saved-input form meets the gate (<= legacy + 5%) at every context; the snapshot form fails it everywhere, so it is not the
family's (D3). A speculating slot's KDA verify state: 39.3 MiB (snapshots 570.6 MiB; the legacy's arena 145.6 MiB for all slots). The
NextN head's own rows (1,536 B a token) are a cost the legacy cannot have (it has no head); with them the gate fails from about 8K
tokens on, which D25 asks about (built: a load whose speculation does not draft with the head carries none of its rows, the "saved
inputs" column; the head's column is a drafting load's price, §8 D25). The commit's compute (the kept rows' recurrence again, per KDA layer) and the verify's transient
states (the window's snapshots now in the step's compute memory, 16 MiB a KDA layer a sequence at four rows) are the VM's to measure.

`RuntimeFamilyDigestTests` (cpu and metal pins): 72 of 72 lines a pin byte for byte S4b's head (ee03c3a3) and so the base's: no
family's program changed, GLM-5.3 Flash's included (the digest runs no verify window). Raon-1 nano's suite passes on both pins.

**Declared** in `Glm5NextRuntimeConformanceTests`: `SpeculativeDecodingMatchesPlainGreedy` (the managed n-gram and NextN rows).

Full Mac suites at 6353ef3d (one unfiltered `dotnet test` per pin, as S4's): **cpu 0 failed**, 15,511 passed, 1,458 skipped, 16,969
total (24 m 37 s); **metal 0 failed**, 15,461 passed, 1,499 skipped, 16,960 total (22 m). Against the base b42531d5 (S4's 0686afce
plus S4b's 11 a pin: cpu 15,465 / 1,454 / 16,919, metal 15,415 / 1,495 / 16,910) the +50 tests a pin are S5's: +46 passed and +4
skipped, the skipped ones the VM's three real-weight speculation tests and the reference fixture's writer (run when its directory
variable is set), not counted as passing.

**Not run here:** every VM item (below); real weights (acceptance, speed, the commit's cost); the draft chains on an executor that
advertises them (CUDA, Vulkan); MLX checkpoints and resent prompts with the head (the engine's MLX rows cover speculation through the
engine); Magnitude's MTP arm (needs the user's OK to fetch and run it).

**VM part:** `eng/validation/glm5next-spec-vm.sh --model <UD-Q3_K_XL shard 1> --layer-split 4` on the 4x A40: (1) the speculation,
conformance and frozen-goldens suites on the ggml_cuda pin (synthetic, minutes); (2) `Glm5NextRuntimeRealWeightSpeculationTests` on
ggml_cuda: plain, n-gram and NextN greedy on four prompts (two quoting their input, two free), ABBA x 3 on one load: decode tok/s,
acceptance, tokens a verify step, every speculative stream plain decoding's or parting at a 0.05-nat near-tie; the engine at C = 1 and
C = 4; the legacy's plain and n-gram arms on the same prompts (§6.2: n-gram tok/s >= the band and acceptance within 2 points of the
legacy's); (3) the same on the CUDA graph executor (`TS_TEST_GLM53_SPEC_BACKEND=cuda`); (4) the real server
(`Glm5NextRuntimeHost --spec --spec-type ngram|draft-head`, the legacy's `--spec --spec-type ngram`) through
`eng/concurrent-spec-bench.py` at C = 1, 2, 4. Magnitude's MTP on the same GGUF is context from the magnitude-port A/B harness,
run only with the user's OK.

### 7.5 S7 status: vision (Mac part)

Branch `wip/glm53-s7` (from b42531d5): d7e79bac (the fixtures and the legacy's frozen image path), 192c37f3 (the tower, the
family's image path, the gates, the benches, the VM part, the stale-copy fix), beed89e4 (DEFAULT CHANGE: F16 keys and values on
ggml_metal, D28), and this section. ggml bb877c0c unchanged.

**D8: a variant of the Qwen-VL graph tower**, `QwenVLVisionTower.FromGlmOcr` (`QwenVLVisionTower.GlmOcr.cs`). GLM-OCR differs
from the Qwen-VL program at five local points, each a flag of its `EmitTower`: RMS norms without biases (`ln1`, `ln2`,
`v.post_ln`); a per-head RMS norm of q and k before the rotary; the blocks' clamped biased SwiGLU; no position rows; GLM4V's
merger (the 2 x 2 patch-merger conv as a linear over the block-ordered rows, its kernel re-laid out at load in its own format,
`mm.model.fc`, LayerNorm 1e-5, exact GELU, the clamped SwiGLU to the text width). The rest is the Qwen-VL program and machinery
as they are: the two summed patch slices, the block order, the 2-D VISION rotary (the legacy's host tables pair (i, i + d/2)
with the row's then the column's frequencies: ggml's VISION mode, the same pairs and bands), the attention and its per-backend
pieces, the encode machinery (staging, geometries, large images as several programs with GPU-lock yields, device copies dropped
beside host-expert models, warm-up), which a class of its own would have copied. With the flags off every existing program is
the one it was: the Qwen-VL, Qwen3-VL, Qwen-Image, Gemma 4 and MiniMax-H3 tower tests, the video and merger tests and the
multimodal coverage tests pass on both pins (in the full suites below: Qwen-VL 14, MiniMax-H3 11, Gemma 4 15, video 6 passed a pin,
the rest of each class other lanes' rows), and `RuntimeFamilyDigestTests` prints S4b's ee03c3a3 lines byte for byte (72 of 72 a
pin, read from the full suites' trx; the merged base's digests: S4 changed none). `NetworkBuilder` gains `Clamp` and `ClampedSwiGlu` (nothing else calls them).

**The family's image path** (`Glm5NextRuntimeModel.Multimodal.cs`): `IVisionCapableModel` + `IMultimodalPromptExpander`; the
tower on the model's allocator and executor (its rows must be the text width: an mmproj of another projector or width is refused
at load, where the legacy warned and dropped); `<|image|>` expansion is the legacy's (`GlmNextMultimodalPrompt`, now over either
tower; the graph tower's media preparation brackets the encodes); rows enter through the shared media queue over the
placeholders' embeddings before the hyper-connection fan-out, the legacy's `ggml_set_rows` override. No text-family code changed
but `Dispose`.

**Oracle (Mac, first step):** `Fixtures/Glm5Next/LegacyVisionGoldens` (README there): two GLM-OCR mmprojs (2 blocks of 256,
four 64-wide heads as the real tower's, a clamped SwiGLU the activations reach, the GLM4V merger to 256; `glmocr` BF16 as the
published file, `glmocr-f32`), S0's text weights with the image tokens in the vocabulary (`g5n-vis` Q8_0, `g5n-vis-f32`), two
images (24 and 21 rows); cases: each tower's rows, and image answers (one span; two spans past the 67-cell budget; a span in a
later call; 8 greedy steps). Frozen on `cpu` (towers), `ggml_cpu` and `ggml_metal`, byte for byte in the writer's process and in
a second one. **The legacy's managed text path drops images** (bit for bit its text-only answer: `LegacyManagedTextPathDropsImages`),
and it has no MLX lane: the runtime's managed and MLX answers are new lanes, held to the frozen `ggml_cpu` lane. Legacy spreads:
cpu~ggml_cpu summed 1-cos 4e-11 (min cos 1.0); Metal~CPU 2.84e-5 (BF16 tower) / 4.63e-5 (F32), relL2 1.5-1.8e-3 (ggml-metal's
matrix kernels round F32 operands); answers Metal~CPU medians 1.5-3.0e-4 (F32), 8.0-8.4e-3 (Q8_0).

**Gates (Mac, `Glm5NextRuntimeVisionTests`, both pins, 0 failed):**

| lane | tower rows `glmocr-f32` (min cos; summed 1-cos) | tower rows `glmocr` (summed 1-cos; rule) | answers F32: worst relL2 (bound) | answers Q8_0: medians (unit; Q1) |
|---|---|---|---|---|
| `cpu` (towers vs frozen `cpu`; answers vs `ggml_cpu`, new) | 1.000000000; 3.1e-11 | 2.9e-11; 3.55e-5 | 3.5e-5 / 3.8e-5 / 4.5e-5 (5.87e-4) | 7.3e-3 / 7.9e-3 / 7.0e-3 (7.82e-3; 0.92-1.04x) |
| `ggml_cpu` | 1.000000000; 6.8e-12 | 2.2e-11; 3.55e-5 | 3.3e-5 / 2.9e-5 / 4.5e-5 (1e-4) | 7.1e-3 / 7.5e-3 / 7.5e-3 (7.82e-3; 0.93-1.05x) |
| `ggml_metal` | 0.99999922; 1.92e-5 | 2.07e-5; 3.55e-5 | 1.8e-4 / 1.6e-4 / 8.8e-5 (9.19e-4) | 1.2e-4 / 1.4e-4 / 8.7e-5 (1e-3; 0.95-1.04x) |
| `mlx` (vs `ggml_cpu`, new) | 0.99999795; 4.86e-5 (rule 5.78e-5) | 2.80e-5; 3.55e-5 | 5.0e-4 / 5.5e-4 / 6.1e-4 (M 1.97e-3) | 8.0e-3 / 8.4e-3 / 8.1e-3 (7.82e-3: design FAIL; Q1 0.03-0.04x; one Q2 output, 3.6e-2, where the frozen lanes are 3.6e-2 apart) |

Answers in case order `image` / `two-images` / `later-call`; greedy 8/8 tokens on every lane and case. The F32 tower is held
to min cos >= 0.99999 against its own lane's legacy; the BF16 tower and MLX to the spread rule (summed 1-cos <= 1.25x the frozen
legacy lanes' widest: 3.55e-5 BF16, 5.78e-5 F32). Answers take S2's bounds and allowances from S0's spreads of the same weights.
The runtime's own rules: an image moves the prompt's logits by 0.50 (relL2) from the text-only answer; whole-layer stages (2, 4)
answer an image as one device, bit for bit; two PNGs through the model's injector (the processor's minimum-budget upscale, the
tower, the spans) answer as the same rows queued by hand, bit for bit; the engine's prefix cache reuses through an image and the
previous turn (60 of 60 tokens; the span ends at 41) and not past another image (0; class R reuses at checkpoints), every stream a
cold engine's; mismatched mmprojs refuse.

**Precision policy per backend** (`QwenVLVisionTower.GlmOcrPolicy.For`, measured against the frozen rows and the encode-time
bench; candidates in `TowerPolicyCandidates*` and `Glm5NextVisionSpeedTests`):

| backend | policy | why |
|---|---|---|
| managed | F32 weights, F32 keys and values (the legacy's arithmetic) | the managed executor's packed F32 GEMM |
| ggml_metal | F32 weights, F16 keys and values (beed89e4, D28) | BF16 weights no faster than F32; F16 keys and values 1.1-1.7x faster, 2-5% further from the legacy's rows at the production widths (twice on the small fixture: 2.1e-5 against 1.1e-5, within the rule); F32 operands *further* from the legacy (3.4e-5: its own kernels round) and 1.3-1.9x slower |
| ggml_cpu | the file's weights (BF16) | 2.0-2.6x the F32 weights' speed (937 against 2,013 ms at 1,024 patches) at the same distance from the legacy's F32 rows (2.2e-11 summed 1-cos, F32 6.8e-12; 4.2e-6 relative L2 at the production widths) |
| ggml_cpu, x64 (PR #489's CI) | F32 weights (the legacy's arithmetic) | the BF16 rows above are exact only on ARM64, where TensorSharp multiplies BF16 weights with the F32 activations unrounded (`ggml_ops_cpu_products.cpp`); ggml-cpu's own BF16 product rounds the activations to BF16. On x64 the file's weights put `glmocr/tower` at summed 1-cos 8.3e-4 (Xeon Gold 6342; 8.8e-4 on CI's EPYC 9V45) against the 6.3e-5 rule, while the legacy's own x64 rows are 9e-12 from its frozen ARM64 ones; F32 weights there: the F32 fixture's 8.8e-12 |
| MLX | F32 weights at their nearest TF32, TF32-rounded inputs (Gemma 4's) | plain F32: 4.4e-5 / 8.6e-5 summed 1-cos, past the rule; nearest TF32: 2.8e-5 / 4.9e-5, within it, same speed |
| ggml_cuda (VM) | F32 weights; products and the attention's two products exact F32 (Gemma 4's) | the legacy's ggml-cuda products are TF32; candidates `legacy` (TF32, as the legacy) and `tensor-cores` (Qwen-VL's) for the VM bench |
| direct CUDA (VM) | F32 weights on its F32 GEMM (FloatProducts), its F32 vision attention | the legacy encoded on the managed CPU path there |
| ggml_vulkan | F32 weights, the attention as products | as the legacy built it; no device here |

**Encode time** (`Glm5NextVisionSpeedTests`, M5 Pro, the published tower's geometry with synthetic BF16 values: 24 blocks of
1024, 16 heads, FFN 4096, the merger to 6144 through 6144, inferred from mmproj-BF16's 1,164,010,080 bytes; three rounds of
A B B A after a warm-up each; median (min..max); the legacy's spread = (max - min) / median):

| lane (policy) | 1,024 patches (256 rows) | 3,072 patches (768 rows) | 6,912 patches (1,728 rows) | rows vs the legacy's (summed 1-cos at 1,024) |
|---|---|---|---|---|
| `ggml_metal` legacy | 1,047.9 (1,046.1..1,055.9; 0.9%) | 1,550.9 (1,547.1..1,555.7; 0.6%) | 3,049.8 (3,048.1..3,054.2; 0.2%) | - |
| `ggml_metal` runtime (F16 K/V) | 88.1 (82.9..93.3): **x0.084** | 315.9 (314.5..322.9): **x0.204** | 972.1 (969.8..975.5): **x0.319** | 1.05e-4 (min cos 0.9999995) |
| `ggml_metal` runtime (F32 K/V) | 95.6: x0.092 | 431.9: x0.279 | 1,668.3: x0.547 | 1.00e-4 |
| `ggml_cpu` legacy | 3,132.9 (3,093.5..3,176.7; 2.7%) | 8,010.9 (7,934.1..8,220.6; 3.6%) | not run | - |
| `ggml_cpu` runtime (BF16 weights) | 936.9 (884.9..1,120.0): **x0.299** | 2,770.5 (2,716.3..2,991.9): **x0.346** | not run | 2.3e-9 (min cos 1.0) |
| `ggml_cpu` runtime (F32 weights) | 2,012.8: x0.683 | 7,241.8: x0.874 | not run | 1.9e-10 |
| `mlx` runtime, against the legacy Metal encoder | 82.4 (77.4..89.2): x0.079 | 287.0 (273.3..349.6): x0.185 | 828.3 (792.4..870.2): x0.273 | 3.3e-4 vs legacy Metal (plain F32: 4.2e-4) |

ms; every lane far inside the gate (<= legacy x 1.02; the legacy's own spread 0.2-3.6%). The legacy runs its blocks as one
graph but its merger (6,144 wide) op by op, with host loops for the GELU and the clamped SwiGLU between the products; the graph
tower is one program. The ggml_cpu lane's largest size was not run (the legacy takes about 20 s an encode there).

**A stale device copy (found here, fixed in the shared tower weights):** the legacy encoder disposes its tensors without
releasing the native device-copy cache's entries for them (it never calls `InvalidateHostBuffer`). On ggml_metal those entries
wrap the freed pages; a later tensor allocated at a freed address with the same size is bound to the stale wrap. A GLM-OCR graph
tower loaded after a legacy encoder was disposed in the same process read garbage (rows 0.62 relative L2 from the same tower
loaded first; 2.4e2 summed 1-cos from the legacy). `NetworkWeights` now drops any copy the backend keeps at a weight's address
when the weight's memory is freshly allocated or mapped (`AddFresh`; views of an existing weight excluded): every graph tower
and network is immune to stale entries left by other owners; no arithmetic changes. Regression:
`ATowerLoadedAfterTheLegacyEncoderWasFreedKeepsItsRows` (ggml_metal, a medium tower of 1024-wide blocks: the tower after a
legacy load and free equals its first load bit for bit; with `AddFresh` reverted it is 0.30 relative L2 off and fails). The legacy's own reload can drift too (6.0e-3
relative L2 at the production widths in one sequence before the fix; 0 in the medium regression test): its defect, recorded, not
fixed (D12). The bench loads the legacy once a process.

**Full Mac suites at beed89e4** (one unfiltered `dotnet test` per pin, as S4's): **cpu 0 failed**, 15,520 passed, 1,472 skipped,
16,992 total (b42531d5's expected 15,465 / 1,454 / 16,919: S4's 0686afce plus S4b's 11); **metal 0 failed**, 15,474 passed, 1,511
skipped, 16,985 total (expected 15,415 / 1,495 / 16,910). The +73 (cpu) and +75 (metal) tests are S7's, every other class's
count unchanged; the skipped ones are other pins' rows, the CUDA lanes, the opt-in encode-time benches, the freeze writer and the
real-weight tests (not counted as passing).

**VM part (not run here):** `eng/validation/glm5next-vision-vm.sh --model <UD-Q3_K_XL shard 1> --mmproj <mmproj-BF16.gguf>
[--images DIR] --layer-split 4`: (1) freeze the legacy's synthetic image path on `ggml_cuda` and `cuda`
(`eng/validation/freeze-glm5next-vision-goldens.sh ggml_cuda cuda`; bring the two files back to the branch); (2) the gates on the
cuda pin (`Glm5NextRuntimeVisionTests`, `Glm5NextVisionFrozenGoldensTests`: their `GgmlCuda` and `DirectCuda` rows); (3) encode
time on ggml_cuda (`default`, `legacy`, `tensor-cores`) and direct CUDA, synthetic and real mmproj; (4) in process on real
weights (`Glm5NextRuntimeRealWeightVisionTests`: tower rows vs the legacy encoder on ggml_cuda and its managed lane, the spread
rule; image answers teacher-forced on the legacy's, near-tie <= 0.05 nat); (5) both real servers with `--mmproj`
(`eng/validation/image-answers.py`, greedy, thinking off, `--compare`). Its policy choices for ggml_cuda and direct CUDA are
defaults to be confirmed there. The GPU lanes' answer gates read S0-VM's frozen text cases on the same lane for their bounds
(merge S0-VM's ggml_cuda / cuda goldens first; the test says so where they are missing).

**Not run:** any GPU lane but Metal (ggml_cuda, direct CUDA, ggml_vulkan); real weights (the mmproj and checkpoint are not on the
Mac); video (the legacy has none; the tower takes frame pairs as Qwen-VL's does, untested for GLM).

### 7.6 S3 + VM parts status (S4, S5, S7 on the 4x A40)

Branch `wip/glm53-s3` (from d9c151f2), run 2026-12-13/14 on the campaign's 4x A40 (S0-VM's box, driver, weights, mmproj-F16 and
corpus, §5.2). The tree under test (`/workspace/glm/ts-rt`) is the branch synced before every build, ggml bb877c0c copied unchanged;
the legacy arm is S0-VM's main 94e7ffdc build. Every GPU step ran under the box's GPU lock (the P0 agent's Vulkan suites shared
it). Raw record: the ignored `artifacts/glm53/s3vm-report.md` and `artifacts/glm53/s3vm/`. Commits: 918289ae (VM tools: the host's
`tool` surface for TeacherForcedNll, the bench's runtime arm and NextN session, `tfnll-cases-compare.py`, `tfnll-noninferiority.py`),
then the fixes below, each found by these runs.

**Bring-up.** The runtime family loads on `ggml_cuda --layer-split 4` at the defaults: layers cut [0, 13) [13, 24) [24, 35)
[35, 45) by weight, 133.3 GiB to the devices in 6.5 s (11 s warm, 28.8 s cold through the server against the legacy's 29.3 s), 913 MB
of F32 tensors (the dequantized `attn_k_b`/`attn_v_b`, D19), 33.5-35.9 GiB a GPU after load: **3.0-3.1 GiB a GPU below the legacy**
on GPUs 0-2 (peaks 36,282 / 35,865 / 35,789 / 33,847 MiB against 39,334 / 38,997 / 38,805 / 36,693 over a whole serving session).
Without `MAX_CONTEXT` it starts with an 8,192-token cache and grows on demand.

**S3: real-weight quality, ggml_cuda ls4 against the legacy's ggml_cuda ls4** (S0-VM's runs, the same corpus tokens):

| gate (§6.1) | runtime | the legacy's own second arithmetic on the lane | verdict |
|---|---|---|---|
| paired NLL, 20 x 4,608 (46,080 scored, the selecting regime) | ppl **8.5723** vs 8.5751: ratio **0.99967**, t **-0.27** (mean dNLL -0.0003, SE 0.0012) | direct CUDA ls4: 1.0014, t 1.33 | PASS (\|t\| < 2, \|ratio - 1\| <= 0.3%) |
| McNemar on argmax correctness | runtime 562 only-right vs legacy 528: p 0.32 (top-1 54.87% vs 54.79%) | - | PASS |
| top-10 \|dlogprob\| non-inferiority, noise = the legacy at `TS_GLM_UBATCH=512` (5 chunks, 11,520 positions) | runtime 0.243 vs noise 0.251 from the legacy: d -0.0084 (SE 0.012 over chunks), margin 0.025; forced token d -0.0053 | McNemar vs the noise arm p 0.42 | PASS |
| the same, noise = the legacy's direct-CUDA engine (20 chunks) | d -0.0009 (SE 0.0026), margin 0.023; forced d -0.0003 | p 0.93 | PASS |
| argmax agreement / mean \|dNLL\| / top-10 \|dlogprob\| with the legacy | 93.3% / 0.127 nat / 0.229 | direct CUDA: 93.1% / 0.127 / 0.230 | (the lane's own variation) |
| dense regime, 60 x 1,024 (30,720 scored; not a §6.1 gate) | ratio 1.0037, t 1.23 (SE 0.30%); McNemar p 0.89 | direct CUDA at 20 x 1,024: 1.0021, t 0.78 | within noise; the 0.3% band is below this run's SE |
| greedy references teacher-forced (S0-VM's 8 legacy streams, 1,237 tokens) | argmax = the legacy's token at 97.33%; partings 9 near-tie, 24 past 0.05 nat; first partings: 1 stream identical, 3 at a near-tie, **4 past 0.05 nat** (0.13, 0.17, 0.35, 1.04) | the legacy's direct-CUDA engine on the same tokens: 97.57%; 9 / 21; first partings 1 / 3 / **4** (0.11, 0.30, 0.50, 1.04) | as the legacy's own second engine; the 0.05-nat bound is below the lane's noise (D33) |

The 20 x 4,608 run took 82 s a chunk (the legacy 85 s). `bit_identical_nll` false, as between any two legacy engines.

**S4: serving (VM).** `glm53flash-serving-abba.sh`, legacy against the runtime (`Glm5NextRuntimeHost`), ABBA x 3 on ggml_cuda ls4,
`MAX_CONTEXT=20480`, greedy, a cold load per plain session (median over rounds of each round's median; spreads 0.0-1.5% unless
given):

| metric | legacy | runtime | ratio | §6.2/6.3 verdict |
|---|---|---|---|---|
| load cold, ready (s) | 29.3 | 28.8 | 0.98 | PASS (<= 1.05) |
| load warm, ready (s) | 28.8 | 13.8 | 0.48 | better |
| decode, short prompt (tok/s) | 32.99 | **33.93** | 1.028 | PASS |
| TTFT, short prompt (ms) | 250.7 | 261.3 | +10.6 ms | **FAIL by 0.6 ms** (bound 260.7) |
| prefill ~512 (tok/s) / TTFT (ms) | 599.5 / 935 | 573.8 / 984 | 0.957 / 1.052 | **FAIL** (band x0.98; TTFT bound 959) |
| prefill ~2K / 4K / 16K (tok/s) | 761.7 / 749.4 / 646.9 | **915.2 / 1,004.1 / 995.3** | 1.20 / 1.34 / 1.54 | PASS, better |
| TTFT ~16K (ms) | 25,342 | 16,494 | 0.65 | better |
| decode after ~512 / 2K / 4K / 16K (tok/s) | 32.86 / 30.44 / 29.13 / 22.24 | 33.75 / 31.44 / 30.11 / 23.52 | 1.027-1.058 | PASS |
| C = 4 aggregate / aggregate decode (tok/s) | 31.98 / 37.72 | **61.89 / 83.19** | 1.94 / 2.21 | better (the legacy serves them one at a time) |
| n-gram prompts, `--spec-type ngram` (tok/s; acceptance) | 38.85; 98.6% | **68.81; 98.6%** | 1.77 | PASS |
| VRAM peak per GPU (MiB) | 39,334 / 38,997 / 38,805 / 36,693 | 36,282 / 35,865 / 35,789 / 33,847 | -7.8% | PASS |
| host RSS peak (GiB; anonymous) | 2.0; 1.1 | 3.9; 3.0 | +1.9 GiB | **FAIL** (§6.3: legacy + 5% + 1.5 GiB = 3.6): S9 |
| multi-turn reuse, the bench's client (replies sent back with the reasoning in `<think></think>`): tokens from the cache, turns 1, 2 (TTFT ms) | 2,126 / 2,142 (216), 0 / 2,248 (3,243) | after 4f3dbbae: **2,126 / 2,142 (182), 2,215 / 2,232 (206)** | - | PASS (before the fix: 0, 0) |

Through the S4 driver (`glm5next-serving-vm.sh`, OpenAI routes): multi-turn reuse per turn equal to the legacy's with thinking on
(821, 1,104, 1,564, 1,840) and off (runtime 809, 1,064, 1,470, 1,685, legacy 788, 1,042, 1,430, 1,619: each arm's own
replies, the same waste of -1 a turn); C = 4 aggregate 42.7 against 32.1 tok/s,
3 of 4 streams identical to their lone runs (the legacy 4/4: it runs them one after another; the parting, "149" for "137", is a
batched-rows rounding, below). In process (`Glm5NextRuntimeRealWeightServingTests`): multi-turn reuse at least the legacy's on
every turn (plain: 0, 1,968, 2,124, 2,279, resend 2,373 against the legacy's 0, 1,968, 2,124, 2,279, 0; reasoning dropped: 0, 1,904,
2,045, 2,185, 2,328 against 0 every turn). The tests' near-tie assertions fail on the 0.05-nat placeholder: C = 4 against sequential,
partings of -0.056 / 0.289 / -0.142 nat (the legacy's own arm on the same requests: 1.362 / 0.338 / -0.239), and reused replies
against cold runs 0.24 / 0.37 nat - including turn 0, which reused nothing (a prompt chunked otherwise, not reuse).

**S5: speculation (VM).** In process (`Glm5NextRuntimeRealWeightSpeculationTests`, 4 prompts x 256 tokens, ABBA x 3 on one load):

| lane | plain (tok/s) | n-gram: tok/s, acceptance, tokens a verify | NextN: tok/s, acceptance, tokens a verify | the legacy (ggml_cuda) |
|---|---|---|---|---|
| ggml_cuda ls4 | 34.08 | 33.83 (x0.99), 29.7%, 1.88 | **43.96 (x1.29), 58.8%, 2.76** | plain 33.13, n-gram 29.38 (x0.89), 28.1%, 1.83 |
| CUDA graph executor ls4 | 26.58 | 27.44 (x1.03), 32.7%, 1.97 | **40.31 (x1.52), 60.6%, 2.81** | (direct engine: no NextN) |

Through the engine (ggml_cuda; prompts included): C = 1 plain 31.6, n-gram 32.4, NextN 40.6 tok/s; C = 4 plain 61.1, n-gram 45.5,
NextN 58.3 (CUDA executor: C = 1 24.8 / 26.0 / 38.3, C = 4 46.5 / 41.6 / 56.4). Real server (`concurrent-spec-bench.py`, decode tok/s
summed): legacy n-gram 29.1 / 70.5 / 148.5 at C = 1 / 2 / 4; runtime n-gram 35.7 / 87.2 / 210.3; runtime NextN 50.1 / 87.6 / 239.8.
The serving bench's free-text prompts: NextN 44.93 tok/s against plain 33.93 (x1.32), acceptance 55.6%; on the n-gram prompts NextN
62.31 (98.2%). Loading with the NextN head: 14.3 s warm (13.8 plain); its block lands on the last stage, **+4,186 MiB on GPU 3** (peak
38,033 MiB, 3.7% over the legacy's GPU 3 peak; GPUs 0-2 unchanged), so §6.3's VRAM gate holds with drafting on too.

**D26 holds:** acceptance 55.6-60.6% on real weights (near-zero would have reopened it).

Lossless: every speculative stream is plain decoding's up to a parting **on both GPU lanes** (ggml_cuda and the CUDA executor), where
the legacy's n-gram streams are plain's bit for bit on ggml_cuda (S0-VM, and this bench's free-text n-gram: 8/8 prompts, 3 rounds).
The partings sit where the verify window's rows and the decode row take different kernels (ggml-cuda picks MMVQ/MMQ, its flash
attention and its routed products by row count): n-gram 5 of 8 free-text prompts in the bench, NextN 7 of 8; teacher-forced gaps
-0.25..+0.68 nat (past 0.05 nat: 5 of 12 partings of the ggml_cuda engine arms, 1 of 6 in the CUDA executor's); on the CUDA
executor at C = 4 every stream was identical. Not a quality loss (S3's NLL), but a determinism property the legacy had: S6's.

**S7: vision (VM).** The legacy's synthetic image path frozen on `ggml_cuda` (8 cases) and `cuda` (4: the direct-CUDA engine
refuses the F32 text fixture, so the F32 tower and answers leave that lane, 4a257ac0 / bd4d9038); the runtime's synthetic gates pass
on both (16/16 rows: towers and answers, `Glm5NextRuntimeVisionTests`). **The published mmproj says `clip.projector_type = glm5v`**,
not `glm5next`: the runtime refused it at load (the legacy warned and served it); fixed in f38dec19 (both names; any other projector
still refused, D30). After the fix, through the real servers (the bench's vision session, 4 labeled images, ABBA x 2): **4/4
correct on both, the same answers** ("7319", "Red", "OCEAN", "**3**"), the same prompt lengths, image TTFT 552-869 ms against the
legacy's 2,857-3,428 (x0.18-0.26). Encode time (`Glm5NextVisionSpeedTests`, real mmproj, ABBA x 3): every policy far inside x1.02
(table in D27). Real-weight tower rows (real images, `TowerRowsMatchTheLegacyEncoderOnRealWeights`): direct CUDA against the
legacy's managed encoder min cos >= 0.9999987 (summed 1-cos 4e-7..1.5e-6) on all 4; ggml_cuda against the legacy's ggml_cuda encoder
3 of 4 within the spread rule, `count-green-squares` past it (2.4e-1 against 1.25 x 1.48e-1): **the legacy's own two encoders sit
4.9e-2..3.7e-1 apart on these images** (min cos down to 0.86), and the runtime's tower is closer to the exact rows than the legacy's
ggml_cuda encoder on every image (D27); held to the exact rows instead (25d24aab), the ggml_cuda tower passes 4/4. D27 by its
rule (within the spread rule, then fastest): ggml_cuda's default becomes the legacy's arithmetic (DEFAULT CHANGE, 7a1a8083: 1.36-1.44x the exact candidate's speed,
as far from the exact rows as the legacy's own encoder; tensor cores, faster still, fall past the rule on one image); direct CUDA
keeps exact F32. Re-measured after the change: the vision gates on the cuda pin 44 passed, 0 failed; the real-image tower rows 4/4
within the rule; the server's answers 4/4, the legacy's (image TTFT 551-837 ms). Image answers in process (teacher-forced on the
legacy's 48 tokens): the first sentence equal on all 4 images
(19-37 tokens), partings after it (0.34-1.48 nat) where the legacy runs on past its end-of-turn token.

**Synthetic GPU lanes and suites.**
* cuda pin, every `Glm5Next*` class (382 tests): 2 runtime failures, neither a defect: content independence on `g5n-f32` (upstream
  ggml-cuda runs a float expert's routed rows as one product whose kernel follows their count: 2.5e-4) and a C = 4 NextN stream
  parting at 3.1e-3 of the largest logit, past a placeholder bound; both now take the lane's batched-rows bound (1d58f854, -mtp
  lookup fixed after the full suite). The 16 vision rows needed the VM freeze (done).
* vulkan pin, `Glm5Next*`: **the runtime aborted the test host** (`GGML_ASSERT(allow_misalign || misalign_bytes == 0)` in
  `ggml_vk_gated_delta_net`): a sequence's beta rows of the synthetic fixture (2 heads: 8 bytes a row) stayed a view at an
  unaligned offset in batched steps. Fixed by copying per-sequence rows whose width is not a multiple of 256 bytes (9cdadf7a;
  GLM-5.3 Flash's own widths are, so its graphs are unchanged). After it: **377 tests, 286 passed, 0 failed** (91 skipped: other
  lanes' rows) - no NaN of the Raon kind (§5.2) on the runtime family's Vulkan lane. Real weights on ggml_vulkan: not run.
* cuda pin, every `Glm5Next*` class at the final head: **383 tests, 297 passed, 0 failed** (86 skipped).
* full cuda-pin suite (`run-full-suite-chunked.py`, ts-rt at the head before the last fixes): 17,311 passed, **10 failed**, 1,058
  skipped, no chunk aborted. Main's known 4 (HostPinLifetimeTests x2, Qwen35RuntimeTests' two direct-CUDA ones) fail as on main;
  the 6 others: `Glm5NextRuntimeSpeculationTests` x2 (the -mtp fixtures' bound lookup, a bug of 1d58f854: fixed, 8bdb6ec5),
  `SharedRuntimeDenseSwigluClampTests` x2 (S1's test, first run on CUDA: an unreached clamp vs the plain model's fused SwiGLU region
  rounds 1.55e-4 / 2.25e-5 apart at one step of five on ggml_cuda / the CUDA executor; bound measured, 25d24aab), and two that pass
  alone on this tree and on main (`GgmlZeroDeviceCopiesTests.ResidentStateCopiesValidateTheEntireBatchBeforeWriting`,
  `StageHandOffTests...(mistral3, pipelined)`: order-dependent in their chunks). The five failing chunks re-run at the final head
  (8, 10, 20, 23, 24; 3,455 tests): **only main's 4 known failures**, the two order-dependent ones passing in their chunks.
  Main's order-dependent `PendingDeviceCopyTests` did not fail this time. The full suite was not re-run end to end after the last fixes (9cdadf7a, 8bdb6ec5,
  25d24aab: one family-local emission change and test bounds); its failing chunks were.

**Test-only fixes the runs needed:** the real-weight speculation test teacher-forced while its engine's worker still released the
slots' recorded steps ("Collection was modified" on the CUDA executor: 6952d9e8) and stopped at its first parting (ac442940); the
real-weight vision test's graph tower encoded after the legacy encoder had freed its tensors and crashed its host on ggml_cuda (D32;
02751457: the runtime's towers encode first).

**What the later stages must know.**
* **S6 (CUDA performance):** (1) prefill ~512 is 4.3% slow and TTFT 5% high on ggml_cuda ls4 (2K-16K 20-54% faster): the prompt
  pipelines over the 4 stages in 256-row chunks; a probe with `TS_PIPELINED_CHUNK=512` gave 620 tok/s at ~512 (legacy 598) and
  1,173 at ~2K (default 945, legacy 760), `TS_PIPELINED_PROMPT=0` 617 / 945 - a per-backend chunk choice is D4's, measured there
  first. (2) **`--backend cuda` (the CUDA graph executor)**: 4b291631 made it run (the base L2Norm called a pow the CUDA ops lack);
  decode is 19-22% below the legacy direct engine (in process 26.6 against ~33 tok/s; a 1,024 window 24 s against 18 s); a long
  prompt's MLA attention (the 2,303-token prompt of a 4,608 window) falls to the generic attention, whose batched product has no
  device kernel for the one-KV-head broadcast (`addmmbatch` host fallback, `TensorGraphExecutor.Attention` from
  `CudaGraphExecutor.FlashAttention`): unusable past short prompts until a device path exists. (3) Speculative streams part from
  plain decoding on both GPU lanes (above); the legacy's were bit for bit on ggml_cuda: verify windows of <= 8 rows on decode-shaped
  kernels would restore it. (4) The NextN head costs +4.1 GiB on the last stage; acceptance 56-61%.
* **S8 (multi-GPU, host experts):** only layer split 4 ran; tp4 not tried (the family refuses TP until S8). The legacy tp4-fit
  baselines (§5.2) wait. Stage hand-offs go through page-locked host buffers (the A40 pairs' peer self-test fails).
* **S9 (memory/loading):** host RSS 3.9 GiB peak against the legacy's 2.0 (anonymous 3.0 against 1.1; +1 GiB at load, +1 GiB after
  C = 4); the NextN session's peak RSS 7.1 GiB is file pages during its block's load (anonymous 2.3). Cold load 28.8 s (legacy
  29.3). The F32 `attn_k_b`/`attn_v_b` fit (D19).
* **S10:** the real mmproj's projector name (fixed); the tagged-reasoning lineage fix is shared chat code (D34); the real-weight
  tests' 0.05-nat near-tie bound cannot be met by the legacy itself on this lane (D33).

**Not run:** tp4 or any TP placement (refused by the family until S8); `--n-cpu-moe`; ggml_vulkan real weights (its synthetic lane
crashed, fixed: 0 failed after it); the cuda-lane serving ABBA (the executor falls back to the host on long prompts) and the cuda lane's
NLL (2 chunks killed after 2.5 min); 32K prompts and C = 2/8 in the bench; Magnitude's MTP arm (needs the user's OK); the BF16
mmproj (the VM has F16); the vision driver's server part (`image-answers.py`; the bench's vision session covered the same images);
**the Mac cpu and metal suites at this head** (the shared 4b291631 and 4f3dbbae, the family's 9cdadf7a and D27's policy change ran on
the VM's pins only): run them before the merge.

**Mac suites at the merged head (coordinator, 2026-12-14; c754ff3d = this branch + D33-D37, M5 Pro, ggml bb877c0c unchanged):** targeted
(GLM, vision, speculation, transcript, graph-executor classes) cpu 582 passed / 0 failed / 90 skipped, metal 559 / 0 / 104; full
`InferenceWeb.Tests` cpu **15,604 passed / 0 failed** / 1,480 skipped, metal **15,558 passed / 0 failed** / 1,519 skipped. D34 and D36
hold on the Mac lanes. Raw logs: the ignored `artifacts/glm53/merge-s3/`.

### 7.7 S6 status: CUDA and performance

Branch `wip/glm53-s6` (from c754ff3d; local only), 2026-12-14. S6 began on the campaign's 4x A40 (S0-VM's box). **GPU 1 of that box
faulted at 04:25 UTC** (the S8/S9 agent's CUDA peer-copy probe; a real peer DMA between the pairs faults the device: never enable
peer access on these boxes). S6's first measured job died at load; it and everything queued behind it were discarded, and no number
from the broken window is kept. Before the coordinator's instruction arrived S6 tried `nvidia-smi -r -i 1` once ("Not Supported" in
the container; nothing changed); the coordinator's own attempt at 05:44 UTC failed too (the reset domain spans six GPUs the container
cannot see). The user shut that box down (results not yet copied to the Mac went with it, S6's cuda-pin suite on GPUs 0, 2 and 3
among them) and gave a second 4x A40, **glm-b** (49,140 MiB a GPU, ECC off; driver 595.112.07, CUDA 13.2, the same topology, cgroup
and CPU quota; the same UD-Q3_K_XL shards and mmproj, sha256-checked; ggml bb877c0c with 0 local changes; the legacy arm main
94e7ffdc built there). **Every real-weight number below is from glm-b with both arms on glm-b**: the legacy's NLL and teacher-forced
references were re-run there, never paired with an old-box number. glm-b's GPU lock was shared with two other agents (from 11:05 UTC
through `eng/gpufifo`, FIFO tickets; holds of up to an hour each), so S6 packed its jobs into few holds; every arm logs the load
average and the GPUs' other processes beside it. VM trees: `ts-s6` (512430f9: the ggml_cuda measurements), `ts-s6n` (the final head:
direct CUDA, ggml_vulkan, the TTFT re-measure and the suites), `ts-s6b` (c754ff3d, the before arm), `ts-s6x` (an experiment tree,
512430f9 plus `s6vm/s6x-patch3.py` and `s6x-patch4.py`, never committed). Raw record: the ignored `artifacts/glm53/s6vm/` (scripts)
and `artifacts/glm53/s6vm/b-results/` (glm-b's logs and results, copied back every 10 minutes).

**Commits** (local): bcb15955 (D33 as a test rule), 755c4e9c (DEFAULT CHANGE: direct CUDA's MLA selection rows on the device),
8b2405d6 (DEFAULT CHANGE: exact float rows on the CUDA lanes; the runtime held to the VM lanes' frozen legacy), e589f90d (512-row
chunks, superseded by 512430f9), dd33d49c (the latent attention's kept rows freed with the executor), e7a32029 (the serving bench's
`--concurrency` and `--prefill-sizes`), c806f975 (the direct-CUDA path census over three stages), 512430f9 (DEFAULT CHANGE: the
measured ggml_cuda chunk rule), 84abee62 (DEFAULT CHANGE: narrow strided F32 copies one thread an element), 3c37f058 (DEFAULT
CHANGE: direct CUDA's causal MLA rows on the listed kernel), 9ba96e6d (D33's cuda-lane record frozen), 751884a6 (3c37f058's grown
cell list keeps the narrower one: a crash fix), a1977259 (direct CUDA `steps-aligned` asserts Q1 again), 9883004c (DEFAULT CHANGE:
ggml_cuda stage hand-offs keep headroom), a64cf3f4 (a test's type named), 8f614ee1 (a stage's rows through the host without a managed copy
first; no measurable change on Vulkan, kept: one 50 MB copy fewer a boundary), 3f986c9f (D48: ggml_vulkan's second-arithmetic
record, test and fixture only), and the commit with this section.

**Quality (§6.1, real weights; all PASS but ggml_vulkan's greedy streams against its record, D48).**

| gate | runtime | legacy / bound | verdict |
|---|---|---|---|
| ggml_cuda ls4 paired NLL 20 x 4,608 (`s6vm/jobQ.sh`, 512430f9) | ppl 8.5798 vs 8.5751: ratio 1.00055, t 0.39 (mean dNLL 0.00055, SE 0.0014); top-1 0.5494 vs 0.5479, McNemar p 0.040 (598 positions only the runtime's argmax right, 528 only the legacy's) | \|t\| < 2, \|ratio - 1\| <= 0.3%, McNemar p >= 0.01 | PASS |
| ggml_cuda ls4 on the legacy's greedy streams (D33) | 26 hard partings of 1,237 against the second arithmetic's 21 (17 only the runtime's, 12 only the legacy's: p 0.229); first partings 4 hard (at most 4), widest 1.0392 nat (at most 1.0392) | D33 | PASS |
| direct CUDA ls4 paired NLL 20 x 4,608 (`s6vm/jobNn.sh`, 9ba96e6d) | ppl 8.6009 vs 8.5868: ratio 1.00165, t 0.97 (mean dNLL 0.0016, SE 0.0017); top-1 0.5477 vs 0.5485, McNemar p 0.33 | as above | PASS |
| direct CUDA ls4 on the legacy engine's greedy streams (D33; its record frozen here, D43) | 30 hard partings of 1,285 against the second arithmetic's 33 (p 0.744); first partings 7 hard (at most 7), widest 0.5384 nat (at most 0.8097) | D33 | PASS |
| ggml_vulkan ls4 paired NLL 5 x 4,608 (`s6vm/jobV-nll.sh`, a1977259) | ppl 8.1451 vs 8.1506: ratio 0.99934, t -0.85 (mean dNLL -0.0007, SE 0.0008); top-1 0.5393 vs 0.5401, McNemar p 0.66 | \|t\| < 2, \|ratio - 1\| <= 0.3% | PASS |
| **ggml_vulkan ls4 on the legacy's greedy streams** (D48: the legacy re-forced on S0-VM's streams on glm-b reproduces them, 1,236 of 1,236; the lane's record, 3f986c9f: the legacy ggml_cuda executor teacher-forced on them, `s6vm/jobL-vk.sh`: 1 identical, first partings 1 near-tie and 6 hard, widest 0.44783 nat; 25 hard of 1,236 positions) | 1 stream identical; first partings 2 near-tie and 5 hard (at most 6), **widest 0.5724 nat** (greedy-0 at token 81, where the record does not part; at most 0.44783); 18 hard positions against the record's 25 (11 only the runtime's, 18 only the record's: one-sided sign test p 0.93) | D33 on the lane's record | **FAIL** on the widest first parting (count and positions pass); the lane is held at S10 (D48) |
| VM-lane synthetic goldens (`Glm5NextRuntimeGoldensTests`, cuda pin, ts-s6n) | ggml_cuda 12/12, ggml_vulkan 12/12, direct CUDA 6/6; Q1 printed for ggml_cuda `spec-rollback` 1.85x and direct CUDA `sparse` 4.66x, `steps-uneven` 1.24x (D41) | §6.1 median gate, Q2 | PASS (Q1 pending D41) |

**Item 1, ggml_cuda: the serving ABBA x 3 (`s6vm/jobA.sh`, `s6vm/abba-rounds.sh`: the bench a round a hold through the box's FIFO;
C = 1, 2, 4 and 8; the runtime at 512430f9 in `ts-s6`; medians with the rounds' range).**

| metric | legacy | runtime | band / bound | verdict |
|---|---|---|---|---|
| decode, short prompt (tok/s) | 35.28 | 36.45 | >= 34.57 | PASS |
| TTFT, short prompt (ms) | 247 (241-247) | 244 (244-249) | <= 257 | PASS |
| prefill ~512 / 2K / 4K / 16K (tok/s) | 640.7 / 824.7 / 803.4 / 690.9 | 642.3 / 1,236.5 / 1,524.3 / 1,684.8 | >= x0.98 | PASS (x1.00 / 1.50 / 1.90 / 2.44) |
| **TTFT ~512 (ms)** | 880 (870-891) | **970 (957-989)** | <= 902.6 | **FAIL at 512430f9; fixed by 9883004c (below)** |
| TTFT ~2K / 4K / 16K (ms) | 2,517 / 5,140 / 23,728 | 1,707 / 2,780 / 9,777 | <= x1.02 + 5 | PASS |
| decode after ~512 / 2K / 4K / 16K (tok/s) | 35.06 / 32.40 / 30.91 / 23.34 | 36.27 / 33.63 / 32.21 / 24.84 | >= x0.98 | PASS |
| C=1 / 2 / 4 / 8 aggregate decode (tok/s) | 35.29 / 38.38 / 40.67 / 41.70 | 36.66 / 53.14 / 73.97 / 82.34 | >= x0.98 | PASS (x1.04 / 1.38 / 1.82 / 1.97) |
| n-gram prompts, spec (tok/s), acceptance | 42.01, 98.6% | 78.14, 98.6% | >= x0.98, within 2 points | PASS |
| free-text n-gram (tok/s), acceptance | 33.28, 19.2% | 36.16, 21.9% | as above | PASS |
| NextN free text / n-gram prompts (tok/s) | (no legacy NextN) | 52.50 (56.6%) / 70.99 (98.0%) | - | recorded |
| load cold, ready (s) | 28.8 | 28.3 | <= x1.05 | PASS |
| VRAM peak a GPU, plain (MiB) | 39,333 / 38,998 / 38,804 / 36,694 | 38,347 / 38,360 / 38,336 / 36,322 | <= x1.05 | PASS |
| **host RSS peak, plain / spec / reuse (GiB)** | 2.2 / 2.0 / 2.0 | **6.2** / 3.4 / 3.0 | <= x1.05 + 1.5 (§6.3) | **plain FAIL** (spec, reuse PASS) |

Greedy streams identical across rounds and n-gram lossless against plain in every round on both arms. The host RSS failure is new
since S3 (3.9 against 2.0 GiB then): the plain session now runs C = 1, 2 and 8 as well as 4, and S6 did not split where the 4 GiB
go (an open §6.3 failure, D49; direct CUDA 4.8 against 2.2 GiB, ggml_vulkan 4.0 against 2.1, in this campaign's bench).

**Item 1, TTFT ~512 on ggml_cuda: the cause and the fix (9883004c, D47).** The scheduler's step log (`TS_SCHED_STEP_LOG=1`), step
probes in the experiment tree (`s6vm/s6x-patch4.py`: each stage's graph trace, build and run; graph-cache drops with their callers)
and a variant probe (`s6vm/ttftprobe-v.sh`) over the bench's ~512 bodies (511, 511 and 515 rows) split the gap in two.

(1) **The 515-row body** (the ABBA's third ~512 sample): its prompt step took 920-966 ms against 805-811 at 511 rows (the legacy 824
and 813). Not pipelining (no prompt under 640 rows pipelines) and not its graphs (each stage's trace and build 1-3 ms): its stage
runs returned at once and the step waited in the stage hand-offs. A layer split's rows cross devices through one page-locked buffer
a link and pooled device buffers (TensorSharp's `tsg_cuda_rows_hand_off`), each sized to the hand-off that made it; the server's first
long prompt runs in 512-row chunks, so 515 rows freed and allocated them again on every link (a page-locked free waits for every
device) and every device. The variant probe on the same build: the 515-row step 953 ms under the family's rule, 808 ms with
`TS_PIPELINED_CHUNK=1024` (its first prompt's 1,024-row chunks had sized the buffers past 515 rows), 826 with pipelining off; TTFT ~512
990 / 867 / 885 ms. 9883004c gives the page-locked buffer twice the rows (and still doubles it) and the device buffers a quarter more,
in whole MiB (DEFAULT CHANGE; TensorSharp-owned native code, ggml unchanged). **Re-measured at the final head (8f614ee1, `s6vm/ttftprobe-f2.sh`: the bench's
bodies through the sweep tool, legacy / runtime / runtime / legacy, 6 samples an arm): TTFT ~512 median 891 ms (samples 955, 867,
884, 959, 859, 899) against the legacy's 882 (893, 889, 873, 901, 875, 874), bound 905 (x1.02 + 5 ms; x1.025: 904): PASS;** the
515-row body now 797 ms (646 tok/s; it had taken 906-931). The two runtime samples at 955-959 are each round's first ~512 request:
(2) below.

(2) **The first ~512 request after the short prompts** (the first sample): its slot grows from the short prompts' class
(`EnsureSlotCapacity`, whose `ForgetGraphsOfGrowing` drops the graph cache whole): **+121 ms in the scheduler's gap** before its step
(the slot's new caches and states over four devices) and **+93 ms in the step** (its graphs and first runs at the grown slot's
shapes; the trace and builds themselves **22 ms**). That is the capacity-window design (graphs independent of a slot's capacity,
decode reading the KV length on the device, fixed capacity classes), not S6's (D47): about 215 ms on the first request of a larger
class, against the legacy's fixed cache.

**Short prompts: not settled.** The serving ABBA x 3 (the gate's method) has them at 244 against the legacy's 247 ms (PASS); the
sweep tool's 16 prompts an arm, legacy / runtime / runtime / legacy at the final head, at 244 against 231 ms (bound 241: 3 ms over).
The step log puts the runtime's extra in its prompt step, +5..+30 ms outside the prompt's compute (the step's trace and lookup over
four stages and their runs), while its first decode step is 0.6 ms faster than the legacy's: the capacity-window and trace-cost work
again (D47), not changed in S6. Moved to S6b (coordinator): settle it with more interleaved samples and, if real, remove that time.

**Item 1, ggml_cuda prompts: the chunk rule (512430f9, D42).** The family's pipelined prompts on ggml_cuda (D42,
`PipelinedPromptChunkRows`, scoped to this family): none below 640 rows, 512-row chunks up to 3,072 rows, 1,024 from there. The
sweep on glm-b (`eng/validation/glm53flash-prefill-sweep.py`, `s6vm/sweep1.sh`: the bench's bodies, 3 repeats, 32 decoded tokens, the
legacy and every setting in one lock hold, `TS_PIPELINED_CHUNK` as the diagnostic variable), prefill tok/s at ~512 / 1K / 2K / 4K /
8K / 16K:

| arm | ~512 (TTFT ms) | 1K | 2K | 4K | 8K | 16K |
|---|---|---|---|---|---|---|
| legacy | 642 (878) | 808 | 826 | 805 | 750 | 687 |
| 512-row chunks (e589f90d's default: four arms, two of them unset) | 646-651 (921-952) | 906-946 | 1,213-1,269 | 1,464-1,487 | 1,527-1,580 | 1,439-1,454 |
| 768 | 650 (886) | 822 | 1,286 | 1,543 | 1,802 | 1,584 |
| 1,024 | 650 (879) | 805 | 1,224 | 1,605 | 1,834 | 1,670 |
| 384 | 638 (892) | 952 | 1,216 | 1,415 | 1,450 | 1,319 |

The second legacy arm and the not-pipelined arm ran while another agent's 300 GB download loaded the host (load 13-21; their
decode after 8K fell to 9-11 tok/s): discarded. The ~512 bodies are 511, 511 and 515 rows: in 512-row chunks the 515-row one took a
second pass through the four stages for 3 rows (TTFT 921-952 against 879-886 in one chunk in the 1,024- and 768-row arms, the legacy's 878), hence no pipelining below
1.25 chunks.

**Item 2, `--backend cuda`: the MLA attention on the device (755c4e9c, 3c37f058, 751884a6; D38).** The family asks for exact F32
attention on its MLA layers on direct CUDA. A selection's decode rows and verify windows (an explicit mask computed on the device, up
to 16 rows) run on the listed kernel the executor already had for DeepSeek V4.1 (`ts_graph_sink_attn_listed`, -inf sinks: the
legacy `GlmCudaEngine.Mla`'s `ts_dsv4_attention_f32` arithmetic, all F32, a block a head and row over the keys the row keeps); they
had gone to the generic attention (`TensorGraphExecutor.Attention`, the host `addmmbatch`). S3's host fallback itself was a
selection's prompt rows: the pooled selection's F16 mask, which the tiled path refused; it is widened on the device and added to every
head in one broadcast launch. The listed kernel does not take prompt chunks (86 against 16 ms of device time for a 2,048-row causal
chunk over 2,048 keys, 174 against 96 ms under a selection of ~2,051 of 8,192 keys, A40, nsys). `TryLatentCausalRows` (3c37f058) puts
the causal decode rows and verify windows (before a step selects) on the same kernel, each row listing the window's first cells up to
its length (kept cells and zeros, -inf sinks): every decode row in the legacy engine's arithmetic, a verify row the decode row at its
position, a row crossing into the selection on the same kernel; a recorded step reads each row's length from the decode parameters on
the device (a recorded window wider than their 8 row blocks aborts the recording and runs unrecorded). 751884a6 fixes its first form:
the kept cell list grew for a wider slot by freeing the one it replaced while a smaller slot's recorded decode step still held its
pointers (CUDA error 700 in the serving bench after the 4K and 16K prompts, every round; `GrownLatentCellsKeepTheNarrowerPairAlive`).

**Item 2, the decode gap at short context: where it was and what closed (84abee62, 3c37f058; D45).** `TeacherForcedNll` 1 x 1,024 (a
511-token prompt, 512 teacher-forced decode steps) on `--backend cuda --layer-split 4` under nsys, CUDA graphs traced by node
(`s6vm/jobP.sh`, `jobPn.sh`): a decode step took the legacy engine 36.29 ms of wall time and 27.14 ms of kernels (its steps are not
CUDA graphs: ~9 ms of gaps), the runtime at 512430f9 39.99 and 37.89 ms (replays: no gaps). By kernel the runtime's 10.8 ms more of
device time a step: `ts_copy4d_bytes` 4.11 ms (none in the legacy: the KDA layers' conv window, `DeltaRuleSnapshots`' concat of the
window [3 of 24,576 channels] with the row and its write-back, rows of 12 bytes, a 256-thread block a row: 56 us a copy, the driver's
pitched `cuMemcpy2DAsync` 18 us, `s6vm/micro/copybench.py`), the MLA attention 3.26 ms (`ts_gqa_decode_attention_partition_f16`: a block
a head over the whole window, all 64 heads reading the one latent head again) against the legacy's 0.79, RMS norms 1.62 against 0.06
(`ts_rmsnorm_f32` one block a row: 113 a step at 8.7 us and 90 at 6.2 us, single rows of the hidden and stream widths), the Q8_0
mat-vec 13.68 against 12.77 and its activation quantizer 0.93 against 0.46 (more, smaller launches than the legacy's fused ones),
cuBLAS's F32 mat-vec 1.16 against the legacy's head and block gemvs' 0.97, the routers' key select 0.87 against 0.41, small elementwise
kernels ~1 ms; its hyper-connection kernels are cheaper (1.04 against 2.51). 84abee62 copies narrow F32 rows (one group, at most 512
bytes, one side dense) one thread an element on the per-head cache kernels the committed PTX already has
(`ts_gather_circular_head_first_f32`, `ts_copy_head_first_to_cache_f32`: no `.cu` change, no PTX regeneration, a pure copy); 3c37f058
moves the causal MLA rows to the listed kernel. After both (`s6vm/jobPn.sh`): **36.61 ms of wall time and 31.91 ms of kernels a
step** (the attention 1.30 ms on `ts_graph_sink_attn_listed_f16` over the F16 cache); in process (`Glm5NextRuntimeRealWeight
SpeculationTests`, `s6vm/jobSn.sh`): **plain decode 33.94 tok/s** (rounds 33.72-33.96) from 29.55, n-gram 33.90 (31.2%), NextN 45.24
(61.3%, 2.83 tokens a verify, x1.333), **8 of 8 speculative streams identical to plain decoding**.

**Item 2, the serving gates: open failures, moved to S6b (D46; not accepted as passing; they block S10's switch on the cuda lane).**
The serving ABBA on cuda ls4 (`s6vm/jobCn.sh`, runtime at 9ba96e6d, the legacy direct-CUDA engine; rounds 1-3 in one hold; the
runtime arm crashed in every round at the 4K/16K slots' first later request (751884a6's bug), so its n-gram and later sessions are
partial, and the legacy's first plain arm failed at load on a previous holder's 28 GB process still on the GPUs; the medians below are
the legacy's 2-3 rounds and the runtime's 3 up to the crash):

| metric | legacy | runtime | ratio |
|---|---|---|---|
| decode, short prompt (tok/s) | 37.56 | 34.09 | 0.91 (FAIL) |
| decode after ~512 / 2K / 4K / 16K | 36.85 / 34.40 / 34.06 / 33.55 | 33.07 / 27.91 / 25.73 / **16.48** | 0.90 / 0.81 / 0.76 / **0.49** (FAIL) |
| prefill ~512 / 2K / 4K / 16K (tok/s) | 554.7 / 985.0 / 998.5 / 897.1 | 463.6 / 801.5 / 1,068.5 / 960.3 | 0.84 / 0.81 (FAIL) / 1.07 / 1.07 |
| TTFT short / ~512 / 2K / 4K / 16K (ms) | 343 / 979 / 2,098 / 4,125 / 18,266 | 321 / 1,174 / 2,577 / 3,934 / 17,068 | ~512 and 2K FAIL |
| C=4 aggregate decode (tok/s) | 73.91 | 67.37 | 0.91 (FAIL) |
| n-gram prompts, spec (tok/s) | 73.32 | 67.62 | 0.92 (FAIL) |
| load cold, ready (s) | 26.0 | 29.3 | 1.13 (FAIL) |

One round at the final head (8f614ee1, with 751884a6's fix; `s6vm/jobCn.sh` ROUNDS=1, `bench/cuda-ls4n2`): the runtime ran every
session without a fault and the numbers stand: decode short 34.06 against 37.56 tok/s (0.91); after ~512 / 2K / 4K / 16K 33.06 /
27.98 / 25.79 / 16.46 against 36.85 / 34.41 / 34.06 / 33.56; prefill ~512 / 2K / 4K / 16K 468.9 / 805.6 / 1,082.0 / 966.3 against
558.2 / 990.3 / 1,005.2 / 903.2; TTFT short 319 against 344 ms (PASS), ~512 1,163 against 973; C=4 aggregate decode 67.52 against
73.64; n-gram prompts plain 33.10 against 37.09, spec 67.84 against 73.42 (acceptance 98.6 against 98.5%); free-text n-gram 33.93
against 33.75 (PASS); load cold 28.8 against 26.3 s (FAIL, 1.10); host RSS plain 4.6 against 2.2 GiB, VRAM peak 48.2 against 38.2
GiB on GPUs 0-2 (D49); greedy streams identical across rounds and n-gram lossless on both arms.

Where the time goes, for S6b: at short context the remaining device time is the list above after the copies and the attention (the
one-block RMS norms 1.6 ms, the Q8_0 mat-vec's and quantizer's extra launches 1.4 ms, cuBLAS's F32 mat-vec and the key select
0.6 ms; ~3.6 ms a step against the legacy's kernels, with ~5 ms of the legacy's gaps in the runtime's favour): kernel work (fused
norms, a multi-block single-row norm, fused quantize-matvec), each a `.cu` change and a PTX refresh (nvcc 13.0.88, not on glm-b).
At depth the selection path dominates (`s6vm/jobPd.sh`: `TeacherForcedNll` 1 x 8,192, a 4,095-token prompt then
4,096 teacher-forced decode steps at 4K-8K keys, every MLA step selecting; nsys, CUDA graphs by node; final head against the legacy
engine): a step **47.11 ms of wall time and 44.22 ms of kernels against the legacy's 31.50 and 29.26**. The runtime's 15 ms more of
device time: **`ts_softmax_f32` 5.95 ms (11 a step, one an MLA layer, 541 us each) and `ts_graph_sum_rows_f32` 3.60 ms (79 a step,
46 us each), neither in the legacy**: the pooled selection rebuilt from the cached [key | gate] rows of the whole window every step
(`PooledKeysAtSelection`, `GraphPooledKeys.SoftmaxGated`: a softmax over each pool's members and the gated sums, then the indexer's
scores), where the legacy engine scores its kept pools in one fused kernel (`ts_glm_pool_scores_f32` 0.25 ms a step) and selects
them (`ts_dsv4_topk_f32` 0.27; the runtime's `ts_graph_topk_wide_f32` 0.32); its listed attention 2.47 against the legacy's 2.16 ms
(both over ~2,051 selected keys); and the short-context list above (RMS norms 1.62, the Q8_0 mat-vec +0.90 and quantizer +0.47, the
key select +0.47, cuBLAS's F32 mat-vec 1.20, elementwise ~1.3). The pooled-key work grows with the window (16K: decode 16.5 against
33.6 tok/s): S6b's first target is pooled keys kept as the cache grows (a pool's softmax-gated key written once, when its last
member is), not rebuilt each step, and the pool scoring fused. Prefill at ~512 and 2K (0.84x, 0.81x; 4K and 16K pass): not profiled in S6. The
first suspect is the direct-CUDA prompt step's size (`CudaPipelinedChunkRows`, the step the device's room fits, up to 2,048 rows),
which decides whether and how such a prompt pipelines over the four stages.

**Item 3, D33 as a test rule (bcb15955, done).** The legacy direct-CUDA engine teacher-forced on the legacy ggml_cuda greedy streams
(S3's record: 8 streams, 1 identical, first partings 3 near-tie and 4 hard, the widest 1.03919 nat; 9 near-tie and 21 hard partings of
1,237 positions) is frozen in `InferenceWeb.Tests/Fixtures/Glm5Next/LegacyRealWeights/second-arithmetic.json`
(`eng/validation/glm53flash-freeze-second-arithmetic.py`). `Glm5NextSecondArithmetic` holds the real-weight tests' first partings to
it on a lane with two legacy arithmetics: hard ones no more a stream than the record's (rounded down: 4 of 8, 2 of 4 or 5) and the
widest no wider than 1.03919 nat; 0.05 nat on a lane with one. The serving and speculation real-weight tests assert it (the
speculative arms print how many streams are identical: §6.1's lossless contract stays reported). `tfnll-cases-compare.py --second
FILE --lane LANE` adds the position-by-position part (an exact one-sided sign test, fail at p < 0.01): S3's runtime arm passes (24
against 21 hard positions, 12 only ours and 9 only theirs, p 0.33), the legacy engine itself trivially. **The cuda lane's record, frozen on glm-b (D43):** the legacy
direct-CUDA engine re-forced on its own S0-VM greedy streams there, the legacy ggml_cuda executor teacher-forced on them
(`s6vm/jobL.sh`): 1 stream identical, first partings 0 near-tie and 7 hard (the widest 0.80974 nat), 2 near-tie and 33 hard
partings of 1,285 positions; the direct-CUDA lane's real-weight streams are held to it (at most 7 hard first partings of 8, none
wider than 0.80974). The ggml_cuda lane's record re-forced on glm-b came out the same in every count and gap (the arithmetic does
not depend on the box).

**Item 4, speculation against plain decoding (D39, D40).** ggml-cuda runs an F32 weight's product of four rows or more on TF32 tiles
and one row on the F32 mat-vec, so a verify window's router, hyper-connection and indexer-weight products rounded apart from the
decode rows at their positions (a near-tied expert or pool then flips); the legacy's verify spans are single-token products. 8b2405d6
makes the family's float matrices exact row products on the CUDA lanes (`ExactFloatRowProducts`: the batch-invariant kernel on
ggml_cuda, the one-row kernels on direct CUDA, D39); on the synthetic F32 fixture the speculative script's outlier (1.27e-2 from the
frozen legacy, bound 5.53e-3) is gone. On real weights, in process (`Glm5NextRuntimeRealWeightSpeculationTests`, 4 prompts x 256
tokens, plain / n-gram / NextN ABBA x 3 on one load, `s6vm/jobS.sh`):

| lane, arm | plain tok/s | n-gram tok/s (acceptance) | NextN tok/s (acceptance, tokens a verify) | streams = plain | first partings |
|---|---|---|---|---|---|
| ggml_cuda, c754ff3d | 36.80 | 36.95 (29.7%) | 49.79 (58.5%, 2.75) | 0 of 8 | 3 past 0.05 nat |
| ggml_cuda, as built (D39) | 36.70 | 37.10 (30.9%) | 51.91 (62.5%, 2.87) | 0 of 8 | 6 near-tie, 2 hard, widest 0.55 (D33 PASS) |
| ggml_cuda, + exact F32 MLA attention <= 8 rows (experiment) | 36.70 | 36.79 (29.3%) | 49.85 (59.8%, 2.77) | 0 of 8 | 5 near-tie, 3 hard |
| ggml_cuda, + that and row-invariant decode products (experiment) | 36.72 | 36.02 (29.7%) | 46.60 (62.2%, 2.86) | 1 of 8 | 6 near-tie, 1 hard |
| direct CUDA, 512430f9 | 29.55 | 29.88 (31.4%) | 42.10 (62.0%, 2.86) | **8 of 8** | none |
| direct CUDA, final (3c37f058) | 33.94 | 33.90 (31.2%) | 45.24 (61.3%, 2.83) | **8 of 8** | none |

**Direct CUDA gives §6.1's lossless contract back** (its float rows and Q8_0/Q6_K decode rows on the one-row kernels, its verify rows
the decode rows at their positions on the listed MLA kernel). **ggml_cuda does not (D40, the coordinator's fallback):** the two exact
forms measured (the experiment tree `ts-s6x`: `s6x-patch3.py`'s `TS_S6X_ATTN_ROWS=8`, TensorSharp's native `try_exact_f32_attention`
for steps of up to 8 rows, with and without the native row-invariant decode products `TS_GGML_ROW_INVARIANT_DECODE=1`; never
committed) are not exact on real weights either (0 and 1 of 8 streams), and the closer one costs NextN 10% (46.60 against 51.91);
plain decode is unchanged in both. The remaining partings come from kernels that follow the step's row count outside the MLA
attention (ggml-cuda's quantized products' and MoE paths by rows; a request's rows reached through another split, a checkpoint's
remainder or a re-forwarded accepted prefix: on the synthetic fixture the exact attention for short steps broke three of the
runtime's own speculation-equals-plain tests, `NGramSpeculationMatchesPlainGreedy(g5n)`, `NextNSpeculationMatchesPlainGreedy(g5n-mtp)`,
`SpeculatingRequestsReuseCheckpoints(g5n-mtp)`). ggml_cuda's speculative streams are held to D33's rule (the speculation tests
assert it and print the partings); the legacy's ggml_cuda n-gram streams were plain's bit for bit (S0-VM).

**The runtime against the VM lanes' frozen legacy (8b2405d6, a1977259; new coverage).** S0-VM froze ggml_cuda, ggml_vulkan and direct
CUDA, but no test held the runtime to them (S2's `Glm5NextRuntimeGoldensTests` covered cpu, ggml_cpu, ggml_metal and MLX). Added with
the Mac lanes' rules: ggml_cuda (both fixtures) 12/12 and ggml_vulkan 12/12 pass; direct CUDA (the Q8_0 fixture: the legacy engine
refuses F32 experts) 6/6, with **three Q8_0 cases where allowance Q1 fails and is printed, not asserted, pending D41**: the runtime's
median distance from the exact arithmetic against the legacy lane's, ggml_cuda `spec-rollback` 1.54e-2 against 8.34e-3 (1.85x; its
verify rows on ggml-cuda's multi-row kernels, D40), direct CUDA `sparse` 3.69e-2 against 7.91e-3 (4.66x) and `steps-uneven`
3.73e-2 against 3.01e-2 (1.24x), all three the same without S6's changes (the CUDA executor's selection, not its attention). Direct
CUDA `steps-aligned` failed Q1 at 3.55x while its causal MLA rows ran the GQA decode kernel and holds it (0.98x) since they run the
legacy engine's arithmetic (3c37f058): a1977259 asserts it again. Every one passes the design's own median gate (§6.1: 5.08e-2 on
ggml_cuda, 6.26e-2 on direct CUDA) and Q2; at those selecting outputs the frozen legacy lanes themselves disagree by 2.8-5.5e-2
(cuda~ggml_cuda on `sparse`: 3.9e-2, 2.8e-2, 6.0e-3, 7.4e-3, 3.2e-2, 3.4e-2, 4.3e-2, 1.0e-2, 2.9e-2), and on `sparse` the legacy
engine made the exact run's selections where the runtime (on both CUDA lanes) and the legacy ggml_cuda executor did not.

**Item 5, ggml_vulkan real weights (D48).** One round of the bench's plain session (`s6vm/jobV.sh`, the runtime at a1977259, the
legacy in `ts-base`; ~512 / 2K / 8K bodies): decode short 21.75 against 13.67 tok/s, after ~512 / 2K / 8K 24.66 / 20.40 / 13.43
against 14.47 / 11.60 / 12.48; prefill ~512 / 2K / 8K 199.8 / 381.3 / 443.2 against 197.0 / 299.8 / 286.4; TTFT 2K / 8K 5,476 /
18,793 against 6,924 / 28,956 ms; C=4 aggregate decode 18.98 against 13.02; load cold 35.8 against 37.4 s; VRAM below the legacy's;
host RSS 4.0 against 2.1 GiB (D49): all PASS but **TTFT**. **TTFT on Vulkan: open (FAIL).** The round had ~512 at 2,855 against
2,763 ms (bound 2,823) and short at 1,066 against 1,105 (PASS); the TTFT cells again at the final head with the step log
(`s6vm/ttftprobe-vk2.sh`, the sweep tool, legacy / runtime / runtime / legacy, 6 samples an arm at ~512 and 16 prompts an arm short):
**~512 median 2,316 against 2,155 ms (bound 2,204), short 798 against 753 (bound 773)**, every ~512 sample 100-250 ms behind (not
only the first after the short prompts: the slot growth costs the same on Vulkan as on the legacy, a 97-151 ms gap against 139-151).
The step log puts it in the prompt step's own time: the ~512 prompt's prefill 237-245 against 253-257 tok/s (-6%) and the short
prompt step 711-729 against 677-679 ms, with pipelining off or in 1,024-row chunks the same (~512 TTFT 2,346 default, 2,334 off,
2,274 at 1,024; `s6vm/ttftprobe-vkp.sh`), and 8f614ee1's removal of the host hand-off's managed copy (50 MB a boundary at ~512 rows)
changed nothing measurable: the runtime's prompt graph on ggml-vulkan computes ~6% slower at these sizes than the legacy's native
one (larger prompts pipeline and win). Not local and cheap in S6: an open gate (D48), moved to S6b with a per-op profile of the
~512 and short prompt steps, runtime against legacy; it blocks S10's switch on the Vulkan lane until fixed. **Quality:** the paired NLL passes (ratio
0.99934, t -0.85); the greedy streams, held to D33's rule on a record measured for this lane (the coordinator's D48: the legacy ggml_cuda
executor teacher-forced on the legacy's Vulkan streams, frozen in 3f986c9f), fail it on the widest first parting: 0.5724 nat
(greedy-0, token 81) against the record's 0.44783; 5 hard first partings (at most 6) and 18 hard positions against 25 (p 0.93)
pass. For scale, the record's own hard partings reach 1.35 nat past the first ones (greedy-6, token 90); the rule compares first
partings. The lane is held at S10. **The failing parting, for S6b** (`s6vm/vkpos.py`, CPU only, on the three teacher-forced runs' top-10
log-probabilities a position): at greedy-0 token 81 the legacy Vulkan's own margin is 0.5724 nat (its token 518 at -0.515 against
382 at -1.087). The runtime turns it to -0.5957 (382 first): a margin shift of 1.168 nat, 13th largest of the 1,236 positions
(the 99th percentile is 1.155; the median 0.133), and the forced token's log-probability 0.683 nat off, **3rd of 1,236** (the
99th percentile 0.290). The legacy's ggml_cuda record at the same position keeps 518 first (margin 0.165): a shift of 0.407, 312th
of 1,236 (75th percentile), its forced token 0.156 off (52nd, 96th percentile). So the position is moderately sensitive, but the
runtime's deviation there is an outlier of its own (forced-token deviation past its 99.8th percentile, where the second arithmetic
sits at its 96th): a local arithmetic difference to find, not a near-tie. greedy-0 carries three more of the runtime's eight largest
margin shifts (tokens 137, 224, 225). S6b's start: the runtime's and the legacy Vulkan executor's per-layer outputs on greedy-0's
prefix to token 81, after its Vulkan kernel work, which re-runs these streams anyway. The synthetic Vulkan lane holds the frozen legacy 12/12
(`RuntimeOnGgmlVulkanMatchesFrozenLegacy`).

**Item 6, Magnitude's MTP: not run** (optional, last; no lock time left on glm-b).

**Suites at the final head** (full `InferenceWeb.Tests`, every failure classified against main's known list, §5.2):

* **Mac cpu and metal** (3f986c9f): cpu 15,606 passed, 0 failed, 1,490 skipped; metal 15,560 passed, 0 failed, 1,529 skipped. At
  8f614ee1 the cpu pin had one failure, main's known flake `BatchedExecutorTests.BatchExecutor_PerSeqFused_ServesConcurrent
  SequencesViaForwardNotForwardBatch` (its class alone 20/20).
* **VM cuda pin** (glm-b, 8f614ee1; chunked, in turns under an hour: chunks 0-13 then 14-27): 17,354 passed, **6 failed**, 1,060
  skipped, no chunk aborted. Known: `HostPinLifetimeTests` x2, `Qwen35RuntimeTests` DirectCuda x2. **Order-dependent, and the same on
  main:** `GgmlZeroDeviceCopiesTests.ResidentStateCopiesValidateTheEntireBatchBeforeWriting` (after the ggml tensor-parallel classes:
  passes alone at the final head; chunk 8's classes on main 94e7ffdc fail it the same way, 120 passed and 1 failed; `s6vm/jobZ.sh`).
  **Not reproduced:** `StageHandOffTests.HandingStageRowsOverOnTwoCudaGpusIsTheHostsHandOffBitForBit(mistral3, pipelined)` (logits 0
  apart by 3.47e-2 in chunk 24; the class alone 3/3 on the final head, on S6's base c754ff3d and on main, `s6vm/jobZ2.sh`;
  and chunk 24's classes in the runner's order 2/2 on the final head and 2/2 on main, `s6vm/jobZ3.sh`: one failure in
  six runs of the final head, none in eight of main's and S6's base: a flake, not on §5.2's list).
* **VM vulkan pin** (glm-b, 8f614ee1; chunks 0-13 then 14-27): 16,773 passed, **29 failed**, 1,344 skipped, no chunk aborted
  (main's §5.2 run: 16,440, 28, 1,277). 28 are §5.2's list: MiniMax-H3 x18 (`NotSupportedException` on ggml_vulkan), `RaonRuntimeTests`
  x3 (relL2 NaN), `Qwen35RuntimeTests` x3, `GptOssRuntimeTests` x2, `DiffusionGemmaRuntimeTests.GgmlMatchesManaged`,
  `SharedRuntimeConformanceTests.PinnedGgmlBackendMatchesTheManagedReference(qwen3vl)` (relL2 1.31e-3). **Not on the list:**
  `SharedRuntimeConformanceTests.RankGraphsOnGgmlVulkanMatchOneDevice(qwen3vl)` (tp2's first token 191 against plain greedy's 64,
  191 the runner-up at a relative margin of 3.79e-2: a near tie). No S6 change reaches a ggml_vulkan TP run
  (its one shared-code change, 8f614ee1, is the layer split's host hand-off; the rest is direct CUDA, ggml_cuda's native hand-off
  and the GLM family). Recorded as not on §5.2's list and not classified: its classification run is queued on glm-b (ticket 67,
  `s6vm/jobZ4.sh`: alone x3 on the final head, S6's base and main, then chunk 23's classes on main; summary
  `/workspace/glm/s6/suites-n/classify/jobZ4-summary.txt`, done-file `jobZ4.done` beside it), for the coordinator to classify. **Coordinator, 2026-12-15 (jobZ4, 00:52-00:55 UTC): not reproducible.** Alone it passed 3/3 on the final head (ts-s6n), 3/3 on S6's base (c754ff3d) and 3/3 on main (94e7ffdc); chunk 23's classes on main in the runner's order passed it too (925 passed, the one failure `PinnedGgmlBackendMatchesTheManagedReference(qwen3vl)`, on §5.2's list). One failure in S6's suite run at a near tie (relative margin 3.79e-2) that no S6 code reaches: classified as a flaky near tie, not a regression. S6b's vulkan suite at its final head (a descendant) re-runs chunk 23; a second failure there re-opens it.
* The code after 8f614ee1 (3f986c9f) is the test helper and its fixture: `Glm5NextSecondArithmeticTests` 2/2 on the Mac, and in the
  Mac suites above.

**Not run, and why.** Magnitude's MTP (optional; no lock time). The 32K prefill sweep (the coordinator's scope). ggml_vulkan: one
serving round (2K / 8K bodies instead of 4K / 16K), the TTFT cells two more. Direct CUDA: one round at the final head (the
coordinator's call; its earlier three rounds crashed on 751884a6's bug). The ggml_cuda serving ABBA ran at 512430f9: later commits
touch ggml_cuda's paths only in 9883004c's hand-off buffers (re-measured for TTFT) and 8f614ee1's host hand-off (not taken on
ggml_cuda's device hand-offs). S6's first cuda-pin suite and GPU-0 synthetic runs on the old box were lost with it (re-run on glm-b
above).

### 7.8 S8 + S9 status: multi-GPU, host experts, loading and memory

Branch `wip/glm53-s8s9` (from c754ff3d). Every 4-GPU and real-weight number is from glm-b (4x A40 49,140 MiB), both arms there:
the legacy is S0-VM's `ts-base` (main 94e7ffdc), the runtime `ts-s8` staged from a named commit; ggml bb877c0c unchanged on every
tree. From 2026-12-15 01:15 UTC glm-b's environment keeps every peer-access path off (`TENSORSHARP_TP_DISABLE_P2P=1`,
`TS_GGML_TP_AR_PROBE=0`, `NCCL_P2P_DISABLE=1`: TensorSharp's stage-link and TP probes, the ggml_cuda collective probe and NCCL's P2P
transport); tp4 numbers measured before then ran with those probes free to enable it (both arms of every A/B alike). The old box (`:22023`) is gone; nothing from it is paired with a glm-b number. Raw record: the ignored
`artifacts/glm53/s8s9-report.md`, `artifacts/glm53/s8vm/` (old box) and `artifacts/glm53/s8glmb/`.

**The old box's peer path broke a GPU (S8).** `eng/validation/cuda_peer_probe.cu` (no TensorSharp code): the driver reported peer
access on every pair (`cudaDeviceCanAccessPeer` 1, P2P attribute 1, `nvidia-smi topo -p2p` OK), a copy 0 -> 1 with peer access off
was correct (13.7 GB/s through the host), and the first copy with peer access enabled failed (`unspecified launch failure`); GPU 1
then reported "GPU requires reset" and was not recovered (the box was shut down). Peer access stays off on every box; the probe
keeps its warning and is not run again (D55).

**Tensor parallelism (S8).** Per-rank graphs (8c41e2f5): KDA heads sharded, the MLA heads split, the indexer and HC replicated, the
absorbed MLA weights made on each rank's device (1bae06ae). Synthetic, against one device: F32 within 2e-7 (managed), 6e-7..1.8e-6
(ggml_cpu loopback), 1e-5..5e-5 (Metal loopback); Q8_0 by the legacy's own placement spread on the lane (ggml_cpu loopback 3.86e-3;
ggml_cuda 7.70e-3 and ggml_vulkan 3.92e-4, glm-b: the legacy's tp 2 against its one device; its layer split 2 bit for bit on both),
else D16's Q1; a placement bit for bit with one device passes as such (D52). The D52 spike extension decided one case only:
g5n/spec-rollback at --tp 2 on the cuda pin. Real weights, `--tp 4` at defaults (the legacy loads it on these A40s without a reserve
override), both arms on glm-b:
- quality, teacher-forced NLL 20 x 4,608: legacy 8.588917, runtime 8.578640, ratio 0.998804, t -1.12, argmax agreement 0.931;
  top-10 non-inferiority against the legacy's own ls4 (noise) d -0.0022 (margin 0.0237), forced d -0.00076 (0.0129), McNemar
  552 / 582 p 0.39: **PASS** (the legacy's own tp4 and ls4 part more: McNemar p 0.0075);
- greedy cases (D33; the legacy's ls4 its second arithmetic): 1,270 positions, hard partings 20 (legacy 23), first partings 7 (7),
  widest 0.438 (0.486): **PASS**;
- speed (section 6.2, ABBA x 3, `bench/tp4`): decode 38.8 -> 57.3 tok/s, prefill 2K 793 -> 1,008, 16K 752 -> 880 tok/s, C = 4
  aggregate 32.4 -> 85.2 tok/s, n-gram prompts with speculation 20.9 -> 100.4 tok/s, cold load 28.8 / 28.8 s: **PASS** on every
  metric;
- free-text n-gram speculation parts from plain greedy on 6 of 8 prompts (the legacy on none), deterministic: held to D33 under
  D40 (its streams teacher-forced through the runtime's plain arithmetic, against the legacy's ls4 through its tp4 streams on the
  same prompts): first partings 6 (widest 0.246) against 7 (1.039), hard 6 of 1,290 against 22 of 1,270 (one-sided Fisher p
  0.9996): **PASS**.

**Host experts beside --tp (S8, 3e222315; D50).** The legacy serves `--tp N --n-cpu-moe K`; the runtime refused it. Per-rank graphs
now pause at the same MoeHostExperts seams (RankedSum: rank 0 carries the host result into the block's partial, the other ranks
zeros; native `tsg::tp_execute_plans` computes each hosted layer once). Served on ggml_cuda, ggml_vulkan, the loopback ranks and
the tensor executors; synthetic: equal to one device with the same host experts on every lane (rules printed; cuda and vulkan pins
included). A hybrid beside host experts stays refused: the legacy refuses every hybrid (D51). Real weights `--tp 4 --n-cpu-moe 4`,
teacher-forced NLL 10 x 4,608 (the legacy's own arithmetic as reference): legacy 9.048034 (2,270 s), runtime 9.065288 (684 s),
ratio 1.0019, t 0.68, argmax agreement 0.923, McNemar 316 / 321 p 0.87: **PASS** (paired); the noise arm (the legacy's
`--layer-split 4 --n-cpu-moe 4`, ppl 9.031825): top-10 d +0.0099 (margin 0.0232), forced d +0.0068 (margin 0.0133), McNemar
317 / 305 p 0.66: **PASS** on every quality gate. Speed (ABBA x 3, `bench/ggml_cuda-tp4-ncpumoe4`): decode 12.3 -> 43.7 tok/s,
prefill 2K 312 -> 766, 16K 273 -> 727 tok/s, C = 4 aggregate 10.7 -> 64.6 tok/s, cold load 28.8 / 28.4 s: **PASS**. Open: the bench
session's host RSS peak 7.2 (legacy) against 14.6 GiB (runtime), not attributed (the hosted experts' pages). `--tp 2 --n-cpu-moe 24`
is not run: about 3 hours of host expert work in one 20 x 4,608 run on glm-b's 32-core quota.

**Loading (S9).** The runtime's first `--tp 4` load faulted the whole 137 GB checkpoint into the process (peak RSS 135 GiB). Now
every rank's shards, expert stacks and whole weights come from the files through the shared loader in one call, the stacks and
row-parallel shards as file pieces (24685307, 8169a947; device copies byte for byte the host cut's: GLM tp2 78 copies, DeepSeek V4.1
tp2 84); the vocabulary head's slices are views and the embedding table is uploaded from the file (18fcf894). Cold loads (page cache
of the shards evicted and checked empty before every arm, ABBA x 3): ls4 27.8 vs 28.3 s (0.98), tp4 28.8 vs 28.8 s (1.00): **PASS**.
With `--spec` the NextN block's experts were bound at the first draft step from the mapping (3.8 GiB of model pages in the process):
they now go with the trunk's through the loader (D58, 2c3c73a3: --spec ls4 VmHWM at p512 6.16 -> 2.80 GiB; the draft layer's
embedding from stage 0, D59).

**Memory (S9).** Host RSS peak (VmHWM) at load, cold: ls4 2.60 vs 2.05 GiB, tp4 3.08 vs 2.05 GiB (after 18fcf894; before it 4.02):
both fail the plain 5% gate and pass under the S9-8 allowance (legacy + 1.5 GiB) with its breakdown: anonymous fixed overhead
(ls4 1.13 vs 0.37 GiB, tp4 1.48 vs 0.44: the .NET GC heap, native malloc, other anonymous mappings), file pages equal (0.43 vs 0.41).
The old box's 648 MiB anonymous region was the absorbed MLA weights' host F32 copies, removed by 1bae06ae. A slot reset gives the
KDA states' host pages back (3477411a; cuda pin, pagemap: 0 of 72 pages resident against 72 of 72 without it).
Serving (D49, the bench's settings: MAX_CONTEXT 20480, no prefix cache; plain-session workload, 16K, C = 4, C = 8; the fixed
build): ls4 peaks at 2.75 GiB (legacy 2.05-2.08), within the allowance; no model page resident; shmem flat at ~0.44 GiB at
C = 8 (S6's 1.12 GiB does not reproduce here). tp4 peaked at 8.62 GiB (D57). The bound is the legacy's own tp4 peak in the same probe session (3.52 GiB) x 1.05 + the
S9-8 allowance, 5.20 GiB, and the runtime's growth from load to peak is held against 1.05 x the legacy's +2.31 GiB (coordinator
12-15). The attribution (the validation host's `GLM5NEXT_HOST_ATTRIBUTION=1`: GGML host-pool blocks by caller, the composition at
the RSS peak, glibc's arenas, the GC's allocation ticks, ggml-cuda's graph table) found, in turn: token_embd gathered on rank 3
through the mapping (042aaeef: GetRowsQuant on its result's rank; the audit of GgmlBasicOps' 28 direct entries found no other;
D59: a draft layer's rows gathered on the first stage); the exact sums' step-sized pinned blocks (907a6881: bounded chunks;
RssShmem 1.07 -> 0.54 GiB); per-rank prompt masks and step rows on the GC heap and in the pool's budget (2847bc77, 48872b2c,
433819ea, 99f240eb: shared, reused and grown buffers; the GC heap 1.5-2.1 -> 0.5 GB committed, 20 -> 2.8 GB allocated a session);
and the per-rank decode graph cache (D60): every cached kind is a full-depth graph on each rank that ggml-cuda runs as one run a
segment between the exchanges, a record and a CUDA graph instance a run (80-104 rank graphs, 2,200-3,300 instances, 2.1-2.8 GiB of
malloc'd memory in use, against 32 stage graphs, 41-59 instances and 0.8 GiB at ls4). VmHWM at c8: 8.62 -> 7.41 -> 6.69 -> 5.61
-> 5.30 GiB with the cache at 8 kinds (the records of evicted graphs stayed until ggml-cuda's 10 s sweep) -> **5.04 GiB with a
freed graph's records erased (D61, ac177ecb): PASS** (plain 4.91, c4 4.93). Growth (reported, coordinator 12-15): +3.00 GiB against
the legacy's +2.31 x 1.05 = 2.43 (0.57 over), its largest share the CUDA graph instances of the 32 kept rank graphs (~1.3 GiB): the
exact sums cross the host, so each rank graph is ~90 ggml-cuda runs (composition in D57). Speed of the final code: tp4 against the
legacy decode 38.8 -> 57.8, prefill 2K 792 -> 981, 16K 741 -> 911, C = 4 32.2 -> 86.6, C = 8 32.0 -> 115.5 tok/s (`bench/tp4-d60e`;
ABBA x 3 for the bounded exact sums, `bench/tp4-d57`: 2K 785 -> 988, 16K 752 -> 891, C = 4 32.1 -> 85.7); against the pre-cap
head C = 8 114.8 -> 115.6, C = 4 85.7 -> 84.2; ls4 unchanged (decode 36.58 / 36.57, C = 4 72.6 / 72.4, C = 8 100.1 / 101.1). The
tp4 greedy cases (D33) are identical to the first run's at every step (hard partings 20 against the legacy ls4's 23, first
partings 7 against 7, widest 0.438 against 0.486).

**Suites.** Mac full suites at 18fcf894 (tests c3f15a59): cpu 15,641 passed, 1 failed, 1,504 skipped; metal 15,588 passed, 1
failed, 1,543 skipped, no chunk aborted; the one failure on both is TensorAgentMauiProjectTests' export manifest, which lacked the
loader's two new exports (fixed a1159736; its class re-run in s8-mac7). The VM cuda and vulkan full suites at the final head and
the final re-runs: see the raw record (open at this writing); VM cuda failures so far are main's known HostPinLifetimeTests x2.

**Not run:** multi-node TP and layer split (one box); `--tp 2 --n-cpu-moe 24` (time); real-weight loads of other families on glm-b
(no weights there; the loader's existing export is unchanged); direct-CUDA (`--backend cuda`) host experts (the legacy refuses them).

### 7.9 S6b status: direct CUDA, ggml_vulkan TTFT and streams, ggml_cuda short TTFT

Branch `wip/glm53-s6b` (from S6's 3f986c9f; local only), 2026-12-14/15. S6's open gates (§7.7: D46, D48, D47's short-prompt
part) moved here. Real weights on glm-b only (S6's box, driver 595.112.07, CUDA 13.2, ECC off; ggml bb877c0c with 0 local
changes, copied unchanged into the tree), both arms of every comparison there, every GPU job through the box's FIFO
(`eng/gpufifo`); the legacy arm is S6's main 94e7ffdc build (`ts-base`). Synthetic CUDA tests also on a single A40 (:22136,
its own lock). VM tree `ts-6b` (synced by content from the worktree), experiment tree `ts-6bx` (never committed). Raw record:
the ignored `artifacts/glm53/s6b/` (scripts in `vm/`, glm-b's logs in `vm-results/`).

**CUDA peer access (coordinator, 12-15).** The direct-CUDA layer split's stage links self-test each boundary's peer access at
setup (`CudaStageLink.ProbeStagePairs`: `cuCtxEnablePeerAccess` both ways, a peer copy and a kernel read across the pair, then
disabled again where the round trip fails), the pattern that left :22023's GPU 1 needing a reset. Every S6b direct-CUDA process on
glm-b before 01:00Z 12-15 went through it (their logs: "peer self-test failed" on all three boundaries): the cuda-pin test run
of turn 1 (`tests1`), the 8K depth profile (`prof`), the four runtime arms of the chunk sweep (`sweepc`), the load profile
(`loadprof`), the one-round serving bench's three runtime sessions (`bench/cuda-ls4-j3`) and the quality run's cases and NLL
(`qualc-j3`): 13 processes. The four GPUs survived (the coordinator read them healthy, P8, no errors). Since then every S6b
script exports `TENSORSHARP_TP_DISABLE_P2P=1` (the probe returns before enabling anything) and the shared `eng/env.sh` exports it
with `TS_GGML_TP_AR_PROBE=0` and `NCCL_P2P_DISABLE=1`. Whether the product's probes become opt-in is the user's decision (not
changed here).

**Item 1, direct CUDA (D46): what changed.** S6's 8K-key decode profile (TF NLL 1 x 8,192 under nsys, the last 300 steps) had the
runtime at 50.38 ms a step (47.56 of kernels) against the legacy's 31.51 (29.29). S6b's commits, each measured on the A40s:
* 8be43fdf: the pooled keys (`GraphFusion.SoftmaxGatedPoolKeys`: softmax over the 4 members, the gate, the APE, one kernel; S6
  rebuilt them per step from ops, ~13.9 ms a step at 8K keys), the KDA decay (`GraphFusion.KdaDecay`) and the L2 norms each one
  kernel, bit for bit the ops (`Glm5NextRuntimeCudaPathTests`, both fixtures, every case); the causal latent rows read no cell list
  or mask.
* 525ed9ba (D62, D63): the hyper-connection reads on the legacy engine's kernels; the latent head products from the Q8_0 blocks.
* 8ca2127d (D64): direct CUDA's pipelined prompt chunks.
* c38bea4f (D66): the listed attention's zero-mask rows.
* c7e7d577 (D65): a direct-CUDA layer split's devices give cached blocks back while idle.
* D70: the hosts' load-time JIT (cold load, below). D68 (pooled slots' states reset while idle) was tried and not adopted.

The 8K profile at b615b10e (before 8ca2127d and c38bea4f): **33.32 ms a step (31.50 of kernels) against the legacy's 31.51
(29.29)**. Per sublayer (`vm/ksub.py`, median wall a sublayer): KDA 320.6 against 310.9 us, MLA 608.2 against 546.7, MoE 247.6
against 258.9 (the shared expert on its own stream), dense FFN 281.3 against 280.8. The MLA's remaining difference: the listed
attention 231-233 against the legacy's 196 us (c38bea4f takes ~24 of it), the selection's mask and its listing (topk_mask 11.8 +
mask_cells 8.6 against the legacy's cell expansion 2.8), the pooled keys of every pool every step (8.9 us at 8K, growing with the
keys; the legacy keeps them), device copies between products (~8 us). KDA: the [q | k | v] concat's device copies (~5.4 us) and
small kernels the legacy's `ts_glm_kda_prep_f32` does in one. **nsys caveat:** `--cuda-graph-trace=node` inflates a graph launch
with its nodes (the runtime's first stage, ~600 kernels and ~100 copies, 1.1 ms a step against the legacy's 0.53 ms with ~430;
an A40 micro-benchmark launches a 712-node graph in 2.5 us untraced, `mag/micro/launch_bench.cu`), so the profile's walls favour
the legacy; the serving bench is the measure.

**Item 1: the gate, direct CUDA's serving ABBA x 3** (`vm/job5.sh`: 797e5001 with D65 and D68's first, idle-time form (dropped since; direct CUDA's states are reset on the device either way), the legacy main 94e7ffdc, cold
loads after evicting the model's pages, `eng/validation/glm53flash-serving-bench.py`; medians of the rounds' medians, the rounds'
range in brackets):

| cell | legacy | runtime | ratio | bound | verdict |
|---|---:|---:|---:|---|---|
| decode, short prompt (tok/s) | 37.58 | 37.66 | 1.002 | >= 0.98 | PASS |
| TTFT short (ms) | 344 | 308 | 0.90 | <= x1.02 + 5 | PASS |
| prefill ~512 / ~2K / ~4K / ~16K (tok/s) | 552.8 / 981.3 / 995.5 / 894.8 | 589.5 / 1,109.4 / 1,365.4 / 1,251.5 | 1.07 / 1.13 / 1.37 / 1.40 | >= 0.98 | PASS |
| TTFT ~512 / ~2K / ~4K / ~16K (ms) | 983 / 2,106 / 4,137 / 18,320 | 931 / 1,863 / 3,019 / 13,102 | 0.95 / 0.88 / 0.73 / 0.72 | <= x1.02 + 5 | PASS |
| decode after ~512 / ~2K / ~4K / ~16K (tok/s) | 36.86 / 34.42 / 34.07 / 33.58 | 36.92 / 33.95 / 33.86 / 32.91 | 1.002 / 0.986 / 0.994 / **0.98005** | >= 0.98 (the legacy's spread 0.1%) | PASS as measured; ~16K **on the band's edge, no margin** (coordinator 12-15) |
| C=4 aggregate / its decode (tok/s) | 55.72 / 73.75 | 61.16 / 74.36 | 1.10 / 1.01 | >= 0.98 | PASS |
| n-gram prompts plain / spec (tok/s), acceptance | 37.11 / 73.44, 98.5% | 37.14 / 73.54, 98.6% | 1.00 / 1.00 | >= 0.98, within 2 points | PASS |
| free-text n-gram (tok/s), acceptance | 33.73, 13.2% | 37.39, 21.1% | 1.11 | >= 0.98, within 2 points | PASS on speed; acceptance 7.9 points *higher* |
| load cold, ready (s) | 26.8 (26.3-26.8) | 28.3 (28.3-28.3) | **1.056** | <= x1.05 | **FAIL** (below) |
| load warm, ready (s) | 8.3 | 10.8 | 1.30 | (not a gate) | recorded |
| VRAM | see above | | | <= +5% a GPU | see above |
| host RSS plain (GiB) | 2.2 | 4.4 | | D49 (S8/S9's) | recorded |

Greedy streams identical across rounds, n-gram lossless against plain in every round, on both arms.

**Item 1: quality.** D33 on direct CUDA's greedy cases (8ca2127d): hard first partings 7 (at most 7), widest 0.5229 nat (at most
0.8097), hard positions 31 against the second arithmetic's 33 (p 0.702): **PASS**. Paired TF NLL 20 x 4,608 against the legacy's
direct-CUDA run: ppl 8.6015, ratio 1.0017, dnll 0.0017 +/- 0.0015 a chunk (t 1.18), argmax agreement 93.1%, McNemar p 0.29:
**PASS**. Synthetic goldens on the A40 and glm-b (cuda pin): green, D41 asserted (above).

**Item 1: VRAM (D46's 48.2 against 38.2 GiB; D65).** Two different things. (1) **Idle residency**: a layer split's devices never
gave cached blocks back (the idle trim ran on one managed device only), so each kept every prompt's activation sizes up to the
pool's budget, a quarter of the device (S6: 48.2 GiB). D65 trims each stage device in parallel when idle. The serving bench's idle
samples after each phase, the last one (multi-turn) at 8ca2127d+D65 against the legacy: 39.2 / 38.7 / 38.9 / 36.9 GiB against
38.2 / 37.6 / 37.0 / 45.4 (the trim needs a few hundred ms of idle: the sample right after the 16K phase still read 41.2 / 40.8 /
40.2 / 39.2). (2) **In-flight peaks** (coordinator: the gate's measure), both arms sampled the same way (`nvidia-smi -lms 100`
through each arm, `vm/vrampeak.py`): legacy 38.4 / 37.8 / 37.3 / 45.7 GiB, runtime 42.6 / 42.1 / 41.8 / 40.4 (the same in every
round). Per GPU index the runtime is +11-12% on GPUs 0-2 and -12% on GPU 3, but the two arms place the layers differently (the
legacy 12 / 10 / 10 / 13, the runtime by weight 13 / 11 / 11 / 10, the head on GPU 3 in both): the busiest GPU 42.6 against 45.7,
the four together 166.8 against 159.2 GiB (+4.8%). The runtime's in-flight peak is the 16K prompt's activations (the idle sample
after that phase, before any trim in S6, matched it to the MiB); not reduced in S6b. **Coordinator 12-15 (D65): where the
placements differ the gate is the busiest GPU and the total, each within the legacy's x1.05: 42.6 against 45.7, 166.8 against 159.2
(+4.8%): PASS**; per index GPUs 0-2 sit +11-12% (the 16K prompt's activations on the runtime's heavier first three stages).

**Item 1: cold load.** The runtime's warm-up (`ModelBase.WarmUpKernels`: one decode forward, a 64-token prompt and a decode) took
1.37 s against the legacy's 0.09 s; the experiment tree's JIT probe (`System.Runtime.JitInfo`, `vm/s6bx-patch-steps.py`) puts
**781 ms of it in JIT** (decode warm-up 938 ms, 643 ms JIT over 838 methods; prefill warm-up 418 ms, 138 ms over 158), the rest
first graph builds, recordings and runs; the loader itself is ~0.6 s slower cold. Measured as the coordinator asked (cold loads
interleaved in one hold, `vm/coldload.py`: ready, then the first and a second request's TTFT): the legacy 26.6 / 26.1 s (first
request 981 / 948 ms); the runtime 28.6 / 27.8 s (895 / 848 ms); the warm-up deferred to the first request 26.6 s, but that request
1,937 ms (the cost moved into it: not taken); the runtime's assemblies JIT-compiled on a background thread beside the weight load
27.6 / 27.3 s (561 / 634 ms): **taken as D70** (coordinator-approved), and checked on another family on the Mac (D70's row).
**At the final code** (11c0e422 + the device zero's first form, which direct CUDA never calls; `vm/coldload-final.sh`, the model's
pages evicted before each load, arms interleaved in one hold): the legacy ready 26.09 / 25.79 / 25.79 s (first request 928 / 912 /
909 ms, second 359 / 358 / 356); the runtime 27.58 / 27.59 / 27.56 (710 / 618 / 694, second 311 / 310 / 302); without D70
(`TS_LOAD_PREJIT=0`) 28.10 / 28.30 (880 / 854). Medians 27.58 against 25.79: **1.069x, FAIL** (bound 1.05x); without D70 1.093x.
Cause: the warm-up still takes 0.95-1.05 s after D70 against the legacy's 0.09 (graph builds, the decode recording and the prefill
graphs, which the legacy builds inside its first request instead: its first TTFT is 909-928 ms against the runtime's 618-710), and
the rest of the load is ~0.9 s slower (ready less warm-up: 26.6 against 25.7 s). Counting ready plus the first request: 28.27
against 26.70 s, 1.059x. Not moved further in S6b.

**Item 2, ggml_vulkan TTFT (D48): where it goes.** Per op (`GGML_VK_PERF_LOGGER=1`, upstream ggml-vulkan's own timings, servers of
both arms in one hold, `vm/vkprof.sh` and `vm/vkperf.py`): the runtime ran a ~512 prompt in two 256-row chunks (the runtime's
default; the family named none on Vulkan), and on ggml-vulkan each chunk's `MUL_MAT_ID` (288 experts, top 8) took about as long
as the legacy's 511-row call (iq3_xxs gate/up 10-15 ms a call at 256 rows against 11-14 ms at 511): a ~512 prompt read the
experts twice over five stage passes. Short prompts: the same ops took the same device time in both arms. The chunk sweep (one
hold, `TS_PIPELINED_CHUNK` arms, prefill tok/s at ~512 / 1K / 2K / 4K, ~512 TTFT in brackets): the legacy 255.9 (2,181 ms) / 328.3
/ 329.4 / 312.2; the runtime's 256 223.9 (2,439) / 321.6 / 386.0 / 426.6; 512 232.1 (2,435) / 359.2 / 499.8 / 587.8; 1,024 239.9
(2,295) / 340.3 / 528.2 / 678.3; 2,048 237.4 (2,302) / 347.6 / 441.5 / 669.7. D67 takes the best at each size (none below 640 rows,
512 to 1,536, 1,024 from there). Unpipelined, the ~512 prompt is still ~5% slower than the legacy's. The step probes (the
experiment tree, `vm/s6bx-patch-steps.py`: each stage's trace, build and run, and the scheduler's step log) split a ggml_vulkan
prompt step into its stages' graph builds (11-18 ms over four stages, every prompt a new graph), its stage runs (synchronous on
Vulkan: 130-230 ms each for a short prompt) and **60-88 ms a short prompt step outside them** (311-419 ms for ~512), against
ggml_cuda's ~25 ms (below): the request's slot.

**Item 2: ggml_vulkan TTFT after D67** (turn 6, legacy / runtime / runtime / legacy x 2 rounds, 32 short prompts and 3 ~512 bodies an
arm; the build still held D68, whose idle slices cost ~3 ms a request): short TTFT legacy 761.8 / 755.4 / 762.6 / 762.8 ms, the
runtime 826.8 / 836.1 / 821.2 / 824.8 (bound 782): **FAIL, +8%**; ~512 TTFT legacy 2,281 / 2,258 / 2,205 / 2,159, the runtime
2,297 / 2,329 / 2,324 / 2,334 (bound 2,281): **FAIL, +4%**. The short prompt's step pays the KDA states' reset (60-88 ms on
Vulkan, the same cause as D47's); the ~512 step is ~5% slower besides. **At b38b5ed2 with D68's device zero** (job13b, ABBA x 2,
32 short prompts an arm, three ~512 bodies a server): short TTFT the legacy 755.1 / 756.0 / 762.6 / 754.7 ms, the runtime 764.8 /
777.2 / 779.8 / 758.3 (medians 755.6 and 771.0; bound 775.7): PASS by 4.7 ms, within 10% of the bound, so **ABBA x 3** (job14, 32
short prompts an arm): the legacy 756.3 / 761.6, 755.3 / 758.3, 754.0 / 757.8, the runtime 764.6 / 759.2, 777.5 / 764.7, 764.8 /
775.6 (round medians 759.0 / 761.9, 756.8 / 771.1, 755.9 / 770.2; overall 757.05 and 764.75, 1.010x; bound 777.2): **PASS**, every
round inside it. The ~512 TTFT (job13b, a server's median of 3): the legacy 2,206 / 2,209 / 2,144 / 2,112, the runtime 2,286 /
2,279 / 2,290 / 2,274 (medians 2,175 and 2,282.5, 1.049x; bound 2,223.5); job14 (one body a server) the legacy 2,038 / 2,033 /
2,224 / 2,244 / 2,154 / 2,087, the runtime 2,263 / 2,185 / 2,313 / 2,242 / 2,238 / 2,248 (medians 2,120.5 and 2,245, 1.059x); the
server's prefill rate 239 against 255 tok/s (job13b). Its per-op profile and the time outside the stage graphs: turns 15-16 below.

**Item 3, ggml_vulkan greedy streams (D48): the token-81 parting is a routing near-tie, not an op of ours.** S6's FAIL: the widest
first parting 0.5724 nat (greedy-0, token 81) against the record's 0.44783; the runtime's forced-token deviation there 0.683 (3rd of
1,236). (a) The runtime on **ggml_cuda**, teacher-forced on the same legacy Vulkan streams (`vm/t81.sh`): at greedy-0/81 forced-token
deviation 0.228 (rank 31 of 1,236), the reference's token kept (margin 0.081 against the reference's 0.5724), as the second arithmetic
(0.156, rank 52; margin 0.165): position 81 is a near-tie every arithmetic moves toward, and only the runtime's Vulkan run crosses it.
(b) A layer-by-layer probe (`InferenceWeb.Tests/Glm5NextRuntimeRealWeightLayerProbeTests`, opt-in; `eng/validation/glm53flash-layer-probe-compare.py`):
the runtime's stream rows after each of the 45 layers at positions 70-90 of greedy-0, ggml_vulkan against ggml_cuda (both the
runtime, both four stages): after layer 10 the positions sit 0.6-3.4e-2 apart (relL2), after layer 20 1.2e-2-1.6e-1 (single-layer
jumps at other positions too, e.g. 86, whose tokens do not part); at position 81 the distance is 1.45e-2 after layer 20, then grows by
8.7e-2 in layer 21 alone (the other positions' median growth there 3.7e-4) and 5.7e-2 in layer 23, and the forced token's log-prob
differs by 0.888 (-1.198 against -0.310). Layer 21 is a KDA layer with a routed MoE: its KDA arithmetic
is continuous, so a jump at one position and one layer is the router's top-8 changing an expert at a near-tie (layer 23, MLA +
MoE: an expert or a pool). The upstream distance at 81 is the lanes' usual one, so no op of ours parts there; nothing to fix
without changing the near-tie itself. D33 is unchanged (coordinator), so **the stream gate stays FAIL on this record** until the
coordinator decides (D69); the re-run after D67 and D68 is in turn 6 (below).

**Item 3: the routers (D69, coordinator 12-15).** `Glm5NextRuntimeRealWeightLayerProbeTests` with `TS_TEST_GLM53_PROBE_ROUTERS`
taps each named layer's router logits (`blk.L.ffn_gate_inp.weight`'s product) on the same forced stream and scores them as the
model selects (sigmoid(logit) + `exp_probs_b`, top 8); row j is the forward that gives continuation token j's distribution, the
same row the layer captures come from. b38b5ed2, greedy-0, rows 78-84, runtime ggml_vulkan (A) against runtime ggml_cuda (B), the
scores ~11-12: **at layer 21, row 81 the two select the same eight experts** (8th / 9th gap A 0.0110, experts 195 / 138; B 0.0133,
93 / 138). The selections part at row 79, layer 21 (A takes 129, B 127; B's gap 0.000052, A's 0.0105), at **row 81, layer 23** (A
takes 37, B 45; A's gap 0.0332, B's 0.0015) and at row 82, layer 21 (A 100, B 55; A's gap 0.0015, B's 0.0097). The layer capture
growth (A against B, each layer's added distance against the other rows' median) agrees: row 79's largest is layer 21 (4.3e-2
against 5.6e-4), row 80's layers 20 and 19 (5.2e-2 against 2.4e-3, 2.2e-2 against 7.8e-5; their routers not tapped in that run),
row 81's layer 21 (8.6e-2, its eight experts unchanged: the row-80 departure carried into its KDA state) and layer 23 (5.7e-2, the
flipped expert), row 82's layer 22. The legacy Vulkan engine has no tap seam: not probed. **Layers 19-23, rows 79-82** (turn 14,
same build; five layers tapped): the selections part at row 79 layer 20 (A 131, B 268; gaps 0.00037 / 0.0022) and layer 21 (129 /
127), **row 80 layer 19** (A 271, B 269; B's gap 0.00098: row 80's departure in layers 19-20), row 81 layer 20 (154 / 180; B's gap
0.00019) and layer 22 (28 / 260; A's gap 0.000066), row 82 layer 21 (100 / 55). Row 81 layer 23 agreed this time (A 37 / 45, B 281
/ 45 at 8th / 9th): tapping three more layers changes ggml_cuda's graphs and so its rounding, and with gaps of 1e-4 on scores of
~11 which near-ties flip moves with it. Every parting in the window is at an 8th / 9th gap of 0.00007-0.0105.

**Item 4, ggml_cuda short-prompt TTFT (D47): settled, real, and its cause.** Interleaved (`vm/ttftc.sh`: legacy / runtime / runtime /
legacy, each a fresh server, the sweep tool's 8 short prompts x 4 passes and a ~512 body, at c38bea4f's parent): the legacy 226.2
and 226.5 ms, the runtime 245.7 and 241.8 (bound 236, x1.02 + 5 ms): **FAIL, +17 ms**, with the server's prompt time equal (156
against 154) and the scheduler's prompt step 187 against 166 ms. The step probes: each short prompt's four stage graphs build in
4-6 ms in all (a miss every prompt), stages 0-2 run asynchronously (5 ms each), the last waits for the logits; **~25.5 ms of every
prompt step went outside traces, builds and runs, at any prompt length**: a pooled slot's recurrent states reset when its request
takes it (`NewSlot` -> `ResetStatesInPlace`): on a layer split (and wherever the executor does not zero the device copies, which
the single-device ggml_cuda fast path does) each of the 34 KDA layers' states (~150 MB) is cleared on the host and uploaded whole
(`DeviceGdnState.ResetInPlace`). Direct CUDA's states live on the device only (its short TTFT is below the legacy's). D68 resets a
pooled slot's states while the engine is idle; it did not hold up (D68: a client that sends its next request as the last ends
leaves a few ms idle, the reset never finished and the idle slice delayed the next step ~3 ms), so it was not adopted. **Re-measured
with D68 in the build (turn 6, 2 rounds x 2 arms, 32 short prompts an arm): the legacy 225.7 / 229.3 / 225.6 / 226.2 ms, the
runtime 239.7 / 240.6 / 239.7 / 240.7 (bound 235.5): FAIL, +14 ms**; the final head's samples below. The fix that holds is a
device-side zero of the states' device copies on several devices (the single-device ggml_cuda path's `TSGgml_ZeroCachedCudaCopies`
refuses more than one device). **Coordinator 12-15: build it.** D68 as adopted: `TSGgml_ZeroExistingDeviceCopies` (TensorSharp's
native code, ggml unchanged) memsets each existing device copy through its own buffer (`ggml_backend_tensor_memset`; ggml-cuda and
ggml-vulkan implement it, on the copy's own device, any device count), the host values cleared beside it in parallel; direct CUDA's
states already live on the device only (`DeviceGdnState.Reset` fills them there). The final head's TTFT samples below.
**At b38b5ed2, with D68's device zero** (job13b: the same interleave, legacy / runtime / runtime / legacy x 2 rounds, 32 short
prompts an arm, one ~512 body): short TTFT the legacy 225.6 / 226.9 / 226.9 / 227.5 ms, the runtime 219.4 / 219.1 / 221.5 / 217.8
(medians 226.9 and 219.3; bound 236.4): **PASS, 0.966x**. Seen beside it, outside D47's short-prompt cell (one ~512 request an arm):
the ~512 TTFT 914 / 966 / 945 / 941 against 900 / 903 / 909 / 906 ms (medians 943 and 904.5, 1.043x), the server's prefill rate
656-659 against 639-646 tok/s; the scheduler's 511-row prompt step 838.3 against 806.2 ms (one arm each; its gap before the step
145 against 134). Turn 6 (before the device zero) had the same ~512 shape (923-942 against 905-912). **Coordinator 12-15: S6
closed this cell at 891 against 882 over 6 samples, so it is re-gated** (turn 15, below), and bisected over S6b's commits if it fails.

**Suites.** The Mac, full (`mac/suites.sh`, 11c0e422 with D68's first, rank-0-only form, which the Mac never calls: cpu and Metal
have no device zero): cpu 15,607 passed / 1 failed / 1,495 skipped: `TensorAgentMauiProjectTests.Head_RetainsModelNativeEntryPointsInRelease`,
the new native export missing from the app's retained-symbol list (`GgmlExportedSymbols.targets`; fixed in b38b5ed2, the class
re-run with `Qwen35RuntimeTests` and `BatchedExecutorTests` passed on both pins: cpu 165 / 0, metal 166 / 0); metal 15,562 / 0 /
1,534. S6's pre-existing flake (`BatchedExecutorTests...PerSeqFused...`) did not recur. glm-b, before b38b5ed2 (pinned suites in
28 chunks): cuda chunks 0-13 at c7e7d577 + the load-time JIT: 8,657 passed / 2 failed / 569 skipped, both `HostPinLifetimeTests`
("the prompt streamed no locked experts"), the same two in the same chunk as S6's own run (pre-existing); vulkan chunks 0-13 at
11c0e422 + the first device zero: 8,271 / 13 / 733, the 13 S6's own (DiffusionGemma ggml-vs-managed, two GPT-OSS Vulkan bounds, ten
MiniMax-H3 denoiser tests refusing ggml_vulkan). The four halves at b38b5ed2 below.

<!-- S6B-STATUS -->

### 7.10 S6c status: full suites, ggml_vulkan TTFT, direct-CUDA cold load, host-expert serving RSS

Branch `wip/glm53-s6c` (731f70ca, then `feature/glm53flash-unified` 888bf68d merged, which carries main 53abac17 with #488 and
#493: 14be0168; local only), 2026-12-15/16. glm-b (`:22126` at .195) was shut down during the stage; S6c's first suites there
(731f70ca, cuda chunks 0-8) were lost with it, and S6b's unanalysed results had been copied to the Mac first (the ignored
`artifacts/glm53/s6c/s6b-results/`). Every new number is from the new 4x A40 glm-c (`:22126` at .206: ECC on, 46,068 MiB a GPU,
driver 595.112.07, CUDA 13.2, ggml bb877c0c with 0 local changes in every tree; shared with three other agents through
`eng/gpufifo`, short checks through `eng/gpufifo-prio`). Peer access stays off (`TENSORSHARP_TP_DISABLE_P2P=1
TS_GGML_TP_AR_PROBE=0 NCCL_P2P_DISABLE=1` in every job). Trees, each synced by content from the worktree:
- `trees/s6c-base`: the legacy arm, main 94e7ffdc's GLM code;
- `trees/s6c`: 14be0168 (the merged head, frozen for the first suites);
- `trees/s6cf`: the final code, 8be41be8;
- `trees/s6cx`: the experiment tree (the head plus working changes, `TS_S6CX_*` switches and stderr probes; never committed as such);
- `trees/s6c-b38`, `trees/s6c-731`, `trees/s6c-m488`, `trees/s6c-m493`: the bisect's trees (b38b5ed2, 731f70ca, 731f70ca + #488,
  731f70ca + #488 + #493).

Raw record: `artifacts/glm53/s6c/` (scripts in `vm2/`; the VM's results under `/workspace/ts/s6c`, copied to `vm2-results/`; the
Mac's in `mac/`).

**Commits.**
- 14be0168: the merge (coordinator's order).
- 6543979a (D72, DEFAULT CHANGE): the eagerly loaded tensors' page-cache prefault runs beside the device setup.
- 9b04e4f0 (D71, DEFAULT CHANGE): ggml_vulkan stage rows go to the next stage through reused native host memory.
- 8be41be8 (D78): a device-zero reset gives the lazily reset KDA host pages back (a regression of S6b's D68 beside S8/S9's D54).
- 80ccbd91: `glm53flash-prefill-sweep.py --gap-ms` and each request's start-to-end time (D76's re-gate).
- 87b9061b (D79): the direct-CUDA host-expert test asserts #488's expert paths (test only).
- 4f0dd50c (D72, DEFAULT CHANGE): each device's tensor executor loads its lazily loaded kernel modules beside the weight upload.
- 0ab909be (D77): a hosted MoE layer's graph on the host places its intermediates with a graph allocator (shared native code).

**S6b's saved results, analysed** (b38b5ed2 unless named).
- *Direct-CUDA cold load* (`coldload15/16`, the experiment patch `s6bx-patch-steps.py`'s phase lines; 2 loads an arm, interleaved,
  page cache evicted):

  | arm | ready (s) | first TTFT (ms) |
  |---|---|---|
  | legacy | 26.06 / 25.83 | 980 / 949 |
  | runtime as built | 27.35 / 27.59 | 730 / 690 |
  | early prefault | 26.80 / 27.04 (1.038x) | 567 / 679 |
  | early prefault + `TS_PREFILL_WARMUP=0` | 26.59 / 26.55 (1.024x) | 738 / 739 |

  The runtime's load phases:
  - process start to the load's phases: 1.6-1.9 s;
  - mesh: 0.47 s;
  - the eagerly loaded tensors' page-cache prefault: 1.5 s (8.8 GiB, 32 streams);
  - LoadWeights' reads: 0.9 s;
  - fusions: 0.27 s;
  - **residency: 21.2-21.3 s against the legacy's 22.6 s of streaming** (the runtime is faster there);
  - warm-up: 0.9-1.0 s (the legacy's: 0.09 s).

  The early prefault runs beside the device setup (devices 0.5 -> 1.5 s, weights 2.7 -> 1.2 s), a net -0.55 s: D72.
- *ggml_vulkan ~512 prompt* (`vkperf15.txt`, upstream ggml-vulkan's `GGML_VK_PERF_LOGGER`, three prompts of 511 / 511 / 515 rows an
  arm, one server each): 6,033 against 6,244 ms of op time, +70 ms a prompt. A source comparison of the two graphs (both arms' ggml
  calls) attributes it:
  - **(i) flash attention on F32 K/V at the exact length** (k 511 / 515). The legacy reads F16 cache views padded to 256 (k 512 /
    768), which ggml-vulkan's aligned shader takes: +31 ms over three prompts. The runtime's prompt chunks attend the padded F16
    window only where a family opts in on ggml-vulkan (`PadsPromptWindowsOnVulkan`, LFM3 does); GLM did not. Tried: D73.
  - **(ii) the routed experts' weighted sum as 7 + 1 separate ADDs.** ggml-vulkan fuses that chain into MULTI_ADD when its adds are
    consecutive. The legacy gets that order from ggml_backend_sched, which runs the backend's graph_optimize for every split; the
    runtime allocates and runs its graphs itself and called the optimizer only on Metal and CUDA: 1,422 ADDs against 1,179 ADDs + 129
    MULTI_ADDs. Tried: D74 (the order) and D75 (the optimizer).
  - **(iii) attn_q_a** (q8_0 4096 -> 1536, 33 calls): 2.7x the legacy's time a call, on identical ggml calls (operands contiguous F32
    in both). Not explained from source.
  - MUL_MAT_ID (gate / up / down) and GATED_DELTA_NET: 2-5% a call, with operands identical in layout. Single runs, not interleaved.
- *ggml_vulkan's prompt step outside the stage graphs* (`stepv16`; `stepc16` is ggml_cuda for contrast): each stage boundary of a
  ~512-row prompt took **16.5-25.8 ms on ggml_vulkan, through managed arrays** (the plan's output, a clone, a fresh host tensor,
  then the next run's upload): ~60 ms a prompt. On ggml_cuda it takes 0.1 ms, a device hand-off (`TSGgml_GraphHandOff`, CUDA only).
  Graph builds: 1-15 ms a stage. A new slot: 9.8 ms. Fixed: D71.
- *Suites at b38b5ed2* (glm-b, 28 chunks, four halves): cuda 17,362 passed / 7 failed / 1,061 skipped; vulkan 16,782 / 29 / 1,345.
  New against S8/S9's main-known list: `GgmlCudaDeviceOrdinalSourceTests.ARawCudaSetDeviceTakesARuntimeOrdinal` (both pins: the
  source check S6b's D68 code tripped; fixed by 731f70ca) and `Qwen4ExpRuntimeTests.SingleSlotGdnRegionsPreserveQwen4DecodeAndContinuation`
  (cuda, chunk 21; it passed in S2's chunk 21 and failed in S6's: K3 found it order-dependent on main, below). Every other failure is main's: `HostPinLifetimeTests` x2, Qwen35 TradedOut /
  DirectCudaTensorParallel, `GgmlZeroDeviceCopiesTests` (chunk order); on vulkan DiffusionGemma, GPT-OSS x2, MiniMax-H3 x18 (the
  denoiser refuses ggml_vulkan), Qwen35 x3, Raon x3 and the qwen3vl conformance.

**Gate (a), ggml_vulkan TTFT** (layer split 4; the sweep tool's ~512 bodies and short prompts, 8 decode tokens; each arm a fresh
server; `vm2/probe.sh`).
- *Screening, V1* (14be0168 and s6cx's switches; arms in order and reversed over two rounds, 6 ~512 bodies and 16 short prompts a
  server; medians over both rounds; bounds legacy x 1.02 + 5 ms: ~512 2,285, short 795):

  | arm | ~512 TTFT (ms) | short TTFT (ms) | short start-to-end (ms) |
  |---|---:|---:|---:|
  | legacy | 2,235.3 | 774.5 | 996.3 |
  | head (host hand-off) | 2,361.5 (1.056x) | 814.2 (1.051x) | 998.9 |
  | native hand-off (D71) | **2,233.9 (0.999x)** | 819.9 (1.059x) | 1,009.9 |
  | + padded F16 windows (D73) | 2,282.6 (1.021x) | 820.5 | 1,011.4 |
  | + MULTI_ADD order (D73 + D74) | 2,239.9 (1.002x) | 821.7 | 1,009.4 |
  | + graph_optimize (D73 + D75) | 2,290.2 (1.025x) | 848.7 (1.096x) | 1,026.1 |

  The hand-off closes the ~512 cell; padding and the order add nothing on GLM, the optimizer costs (D73-D75).
- *Non-GLM check of the shared ggml_vulkan changes* (Q1: the synthetic Qwen3.5 MoE, 16 layers, 64 experts top 8, layer split 2 and
  4, `S6cVulkanSpeedProbeTests` (experiment only, not committed), two interleaved rounds): the hand-off and the expert-sum order keep
  the logits hashes of the host hand-off (stages 2 `A5CF3A3C`, 4 `42B9BBAC`); graph_optimize does not (`35381C1A`, `D711BF63`).
  Prompt step / decode, medians of two rounds: layer split 2 31.7 / 21.2 -> 20.3 / 19.9 ms and 3.79 / 2.57 -> 2.69 / 2.56 ms; layer
  split 4 38.5 / 25.5 -> 31.9 / 34.5 ms and 5.35 / 3.60 -> 3.83 / 3.44 ms (a small model: noisy). `StageHandOffTests` on the vulkan
  pin 28 passed / 2 skipped (2- and 3-device ggml_vulkan cases new: host and device hand-off logits bit for bit, qwen35, mistral3,
  gemma4, pipelined and not).
- *Short TTFT after the merge* (B3, the bisect: legacy / b38b5ed2 / 731f70ca / head, in order and reversed, 32 short prompts a
  server): the legacy 782.4 ms, b38b5ed2 785.1 (1.003x), 731f70ca 788.2 (1.007x), the head 817.7 (1.045x, bound 803.0). It came
  with the merge of main. The server's prompt time is the same (681-700 ms at 731f70ca and the head); TTFT less the server's
  prompt time 97-100 ms at b38b5ed2 / 731f70ca and 131-133 at the head (the legacy's 124-127), one decode step more; the 8-token
  decode rate the client sees rose with it (23.8-25.9 -> 28.2-28.9 tok/s). Cause: main's dbaad48c (#488, "A reply ends when its
  ending token is drawn"): the server's last chunk and `[DONE]` go out when the last token is drawn, before the step that forwards
  it, and the request is retired after that step. A client that sends its next request the moment `[DONE]` arrives starts it one
  step later: about one decode step of TTFT moves from the end of one request to the start of the next, and a request's
  start-to-end time is unchanged. **Coordinator 12-16 (D76): no scheduler change; a main-level trade, not a GLM regression; the
  short cell is re-gated with a client gap longer than a decode step (400 ms) and each request's start-to-end time.**
- *Re-gate at the final code, G1* (8be41be8 - the later commits change neither ggml_vulkan nor a layer split's prompt path; legacy /
  final / final / legacy x 2 rounds, 6 ~512 bodies and 32 short prompts a server, 400 ms between requests; bounds legacy x 1.02
  + 5 ms):

  | | ~512 TTFT (ms) | short TTFT (ms), per server | short start-to-end (ms) |
  |---|---:|---|---:|
  | legacy | 2,474.5 | 789.7 (794.0 / 785.3 / 791.9 / 789.7) | 1,018.6 |
  | final | **2,362.4 (0.955x)** | **790.0 (1.000x)** (789.7 / 779.7 / 793.4 / 795.1) | 976.0 (0.958x) |

  **PASS** on both cells (bounds 2,529 and 810.5). With a gap longer than a decode step the short-prompt TTFT is the legacy's, and a
  request's start-to-end time is shorter than the legacy's; the ~512 cell holds D71's gain (this session's legacy ~512 ran slower
  than V1's, 2,474 against 2,235 ms).

**Gate (b), direct-CUDA cold load** (`--backend cuda --layer-split 4`; `vm2/coldload.py`: the model's pages evicted before each
load, ready = the server answers `/api/tags`, then the first and a second request's TTFT, 8 tokens each; gate: ready <= the
legacy's x 1.05, the first TTFT not worse than the legacy's).
- *L1* (14be0168 and s6cx, arms interleaved x 3): the legacy 17.18 / 16.66 / 16.69 s (first TTFT 1,036 / 1,108 / 1,153 ms), the
  head 17.65 / 17.92 / 19.32 (725 / 758 / 654), the early prefault 17.16 / 17.94 / 17.41 (722 / 726 / 710), the early prefault
  without the prefill warm-up (`TS_PREFILL_WARMUP=0`) 17.17 / 17.18 / 16.68 (943 / 913 / 1,349). Medians 16.69, 17.92 (1.074x),
  17.41 (1.043x), 17.17 (1.029x). The early prefault was committed (D72); skipping the prefill warm-up was not (one first TTFT
  past every legacy one).
- *L2* (the final code 8be41be8 against the legacy, legacy / final / final / legacy x 2): the legacy 16.79 / 16.14 / 15.89 / 15.94 s
  (first TTFT 1,084 / 1,042 / 1,085 / 1,099 ms; second 378-379), the final code 17.89 / 17.38 / 17.43 / 17.62 (668 / 622 / 689 /
  580; second 315-318). Medians 16.04 and 17.53: **1.093x, FAIL** (bound 16.84), every final load slower than every legacy one; the
  legacy loaded faster in this session than in L1, the final code as fast as L1's early prefault. Load phases, final: devices
  0.6-0.8 s, weights mapped and read 1.3-1.6, resident 11.7-12.2, caches 0.1, warm-up 1.06-1.12 s (decode 0.52-0.57, the 64-token
  prefill 0.49-0.55); the legacy: model ready 13.8-14.0 s, warm-up 0.10 s. The load itself matches the legacy's; the gap is the
  warm-up (~1.0 s) and ~0.3-0.5 s of process start.
- *Where the warm-up goes* (coordinator 12-16: not skipped; made cheaper or overlapped with the upload). The experiment tree's
  stderr probes (`vm2/s6cx-warmprobe.py`: load sub-phases, each CUDA module load, each stage's first trace, build and run, the
  warm-up thread's own JIT and the process's, D70's background JIT finishing; cold loads, P1-P3):
  - the warm-up took 1.00-1.41 s in the base arms; the same warm-up run a second time takes 0.30 s (decode 33 ms, the 64-token prefill 263 ms),
    so ~0.7 s is first-time work;
  - the decode warm-up's first stage runs took 89-133 ms each against ~4 ms warm, one device after another; inside each, the
    executor's grouped MoE module (`tensorsharp_dsv4_kernels`, 28-44 ms) and its allocator's flash-prefill module (5-8 ms)
    loaded on first use;
  - lazy kernel loading is not the cost: `CUDA_MODULE_LOADING=EAGER` (a diagnostic) gave the same warm-up (1,071 against 1,107 ms);
  - the warm-up thread's own JIT is 54-125 ms in the decode warm-up (137-225 methods) and 9-13 ms in the prefill one (D70
    compiles the rest; both hosts run with `TieredCompilation.QuickJit=false`). D70's background JIT finished 13.7-15.3 s after
    its start, about when the warm-up starts; the process-wide JIT during the warm-up (68-1,218 ms) is mostly that thread's;
  - with the modules loaded on a thread a device beside the resident upload (P3, interleaved base / preload / preload / base),
    the decode warm-up took 303-333 ms against 595-640, the warm-up 809-882 against 1,177-1,186 ms, ready 16.65 / 17.15 s against
    17.15 / 17.78 (first TTFT 685-698 against 692-842 ms). Taken as D72's second part (4f0dd50c, DEFAULT CHANGE): each device's tensor
    executor loads its lazily loaded modules (`IGraphExecutor.PreloadKernels`) on a thread of its own, started before the weights
    go resident and joined after them; cuda-pin test `Glm5NextRuntimeCudaPathTests.TheLoadPreloads*`.
- *L3* (the final code with the preload, s6cg = 4f0dd50c's code, against the legacy; legacy / final / final / legacy x 2): the legacy
  ready 16.16 / 15.69 / 15.89 / 16.16 s (first TTFT 1,099 / 1,041 / 998 / 1,078 ms, second 378-381), the final code 16.63 / 16.63 /
  16.90 / 16.63 (645 / 736 / 748 / 685 ms, second 316-322); the warm-up 827-911 ms. Medians 16.02 and 16.63: **1.038x, PASS**
  (bound 16.82; one final load, 16.90, past it; every final load still slower than every legacy one), the first TTFT below the
  legacy's in every pass.

**Gate (d), host RSS at `--tp 4 --n-cpu-moe 4`** (ggml_cuda; the serving bench's plain session, MAX_CONTEXT 20480, cold load;
VmHWM read after each phase; bound the legacy's same-session peak x 1.05 + 1.5 GiB, D57's rule).
- *R1*: the legacy refused the placement on this box at its default 3 GiB reserve: "39.4 GiB per rank of weights plus 2.9 GiB of
  KV and graphs ... against 41.1 GiB usable on the smallest rank" (ECC on here: the CUDA driver reports 45,204-45,217 MiB a GPU). The runtime
  (14be0168), two sessions:

  | phase | VmHWM | VmRSS | anon | file | shmem |
  |---|---:|---:|---:|---:|---:|
  | loaded | 3.13 / 3.13 | 2.57 / 2.56 | 1.45 / 1.44 | 0.65 / 0.65 | 0.47 / 0.47 |
  | greedy | 5.75 / 5.79 | 5.75 / 5.79 | 1.91 / 1.95 | 3.36 / 3.37 | 0.47 / 0.47 |
  | prefill ~512 | 6.30 / 6.36 | 5.95 / 5.99 | 2.04 / 2.08 | 3.36 / 3.37 | 0.55 / 0.55 |
  | prefill ~2K | 7.66 / 7.72 | 6.23 / 6.27 | 2.31 / 2.36 | 3.37 / 3.37 | 0.55 / 0.55 |
  | prefill ~4K | 9.56 / 9.62 | 6.79 / 6.86 | 2.87 / 2.95 | 3.37 / 3.37 | 0.55 / 0.55 |
  | prefill ~16K | **10.14 / 10.22** | 7.17 / 7.21 | 3.25 / 3.28 | 3.37 / 3.37 | 0.56 / 0.56 |
  | C = 4, n-gram, multi-turn | 10.14 / 10.22 | 7.70-8.04 | 3.78-4.12 | 3.37 | 0.55 |

  (GiB.) The peak is transient, inside the ~4K and ~16K prompts (VmRSS after them 6.8-7.2); the hosted experts' file pages are
  3.37 GiB from the first request on.
- *R2* (one hold: the legacy with `TS_GLM_VRAM_RESERVE_MB=1024`, the runtime, the legacy again; GiB):

  | phase | legacy VmHWM / VmRSS / anon / file / shmem | runtime | legacy again |
  |---|---|---|---|
  | loaded | 4.37 / 4.12 / 0.43 / 3.33 / 0.37 | 3.08 / 2.57 / 1.45 / 0.65 / 0.47 | 4.48 / 4.12 / 0.43 / 3.33 / 0.37 |
  | prefill ~2K | 5.72 / 5.72 / 1.99 / 3.35 / 0.37 | 7.71 / 6.29 / 2.38 / 3.37 / 0.55 | 5.77 / 5.77 / 2.04 / 3.36 / 0.37 |
  | prefill ~4K | 6.04 / 6.01 / 2.29 / 3.35 / 0.37 | 9.64 / 6.91 / 2.99 / 3.37 / 0.55 | 6.10 / 6.08 / 2.35 / 3.36 / 0.37 |
  | prefill ~16K | **7.12** / 6.74 / 3.04 / 3.33 / 0.37 | **10.28** / 7.18 / 3.25 / 3.37 / 0.56 | **7.20** / 6.82 / 3.10 / 3.36 / 0.37 |
  | C = 4, n-gram, multi-turn (end) | 7.12 / 6.71 / 3.01 / 3.33 / 0.37 | 10.28 / 7.73 / 3.81 / 3.37 / 0.55 | 7.20 / 6.65 / 2.92 / 3.36 / 0.37 |

  Bound 7.20 x 1.05 + 1.5 = 9.06 GiB: the runtime **FAILS by 1.22 GiB**. The legacy maps its hosted experts' pages at load (file
  3.33 GiB), the runtime at the first request; after each phase the two are close (at ~16K VmRSS 7.18 against 6.74-6.82). The
  difference is a transient inside the long prompts: the runtime's VmHWM less its VmRSS after the phase is 1.4 GiB at ~2K, 2.7 at
  ~4K and 3.1 at ~16K, the legacy's 0.00-0.38.
- *Where the transient is* (A1: the memory probe's attribution; M1-M3: an `LD_PRELOAD` interposer for `mmap`/`munmap`/`mprotect`/
  `madvise` and then for `malloc`/`posix_memalign` and friends, with backtraces, and `/proc/PID/smaps` at the highest VmRSS; the
  probe's loaded + ~16K-prompt phases; `vm2/mmaplog2.c`, `malloclog.c`, `peaksmaps.py`):
  - at the peak sample (VmRSS 10,122 MiB: anon 6,100, file 3,452, shmem 570) the GC held 473 MiB committed (the whole ~16K
    phase allocates ~500 MiB), glibc's arenas 1,578 MiB and its mapped blocks 659, the GGML host pools 1,305 MiB resident: ~2 GiB
    of anonymous memory none of them reported;
  - smaps at the peak: one 2,752 MiB anonymous read-write mapping held 2,429 MiB, gone after the prompt; no PLT `mmap`/`munmap`
    made or removed it (glibc's own mapping of one large block);
  - its allocation: `posix_memalign` of 2,752 MiB <- `ggml_aligned_malloc` <- `ggml_backend_alloc_ctx_tensors_from_buft` <-
    `tsg::moe_ffn_host_experts` <- `tsg::host_moe_compute_segment` <- `tsg::tp_execute_plans`: once a 4,096-row prompt chunk, freed
    ~1.1 s later. Under `--tp` the hosted layer is computed once on the host (D50: `allow_device_stream = false`), through
    `moe_ffn_execute_on_cpu`, which gave every intermediate of the layer's graph a place of its own: 4,096 rows x top 8 x
    (five [2,048] products - gate, up, the two clamps, the GLU - and two [4,096] - down, weighted - plus the route sums) =
    2,752 MiB, fresh each call. The legacy computes its host experts on its CPU lane without it.
- *The fix* (0ab909be, shared native code; D77): `moe_ffn_execute_on_cpu` places the intermediates with a graph allocator of its
  own (each node over the bytes of nodes it no longer needs), freed with the call; the uploaded parameters stay pinned, the wrapped
  host buffers are not the allocator's; the old allocation stays as the fallback (Muse Spark's opt-in arena unchanged).
  `TSGgml_MoeOffloadCounters` reports the last host graph's scratch, its rows and the largest. The DeepSeek V4.1 `--tp 4` fix
  (PR #494) goes through the same tensor-parallel host seam and should drop the same transient (not measured here).
- *R3* (the runtime with the fix, s6cx = 4f0dd50c + 0ab909be's code, the same plain session; R2's legacy sessions give the bound):
  VmHWM **8.25 GiB against 9.06: PASS** (10.28 before); the transient inside the prompts (VmHWM less VmRSS after the phase) ~2K
  1.42 -> 0.45 GiB, ~4K 2.73 -> 0.84, ~16K 3.10 -> 1.04; VmRSS after the phases as before (7.20 after ~16K, 7.90 at the end).
  Tests: `Glm5NextRuntimeHostExpertTests.AHostedLayersGraphKeepsOnlyItsLiveIntermediates` (ggml_cpu pin: a 90-row hosted graph's
  scratch at most three products and one sum) fails with the old allocation on the Mac (1,383,872 B against 742,816) and passes
  with the fix (554,432 B); every family's host-expert and expert-offload tests on the cuda pin (names with HostExpert, Offload or
  CpuMoe - GLM, DeepSeek V4.1, Qwen3.5, Qwen4Exp, GPT-OSS, Gemma 4, Nemotron, Muse Spark placement, the grouped stream, the ranks
  beside host experts - and `DeepSeekRuntimeTensorParallelTests`): 238 passed / 0 failed / 40 skipped.

**KDA host pages (D78).** The merged head failed `Glm5NextRuntimeMemoryTests.AResetGivesTheKdaStatesHostPagesBackOnGgmlCuda(lazy:
True)` on the cuda pin (72 of 72 pages resident, 0 expected), and so does 731f70ca (K1): the merge of S6b's D68 (a device-zero
reset writes zeros into the states' host bytes) with S8/S9's D54 (a lazy reset gives those pages back) in the feature branch,
not main. 8be41be8 gives the pages back where the reset is lazy. Mac: Qwen35RuntimeTests, RaonRuntimeTests, Glm5NextRuntime*,
BatchedExecutorTests cpu 398 / 0 / 124, metal 394 / 0 / 122; the cuda pin at 8be41be8 (S6): the test passes.

**Suites.**
- Mac, full, at 80ccbd91 (`mac/suites.sh`): cpu 15,722 passed / 0 failed / 1,557 skipped; metal 15,670 / 0 / 1,595. At 4f0dd50c: cpu
  15,722 / 0 / 1,559, metal 15,670 / 0 / 1,597. At the final head 0ab909be: cpu
  15,723 / 0 / 1,559 (the new ggml_cpu host-scratch test among them); metal 15,669 / 1 / 1,598, the one main's known flake
  `BatchedExecutorTests.BatchExecutor_PerSeqFused_ServesConcurrentSequencesViaForwardNotForwardBatch` (S6 saw it, its class alone
  20 / 20 then). Its class alone three times on each pin: 20 / 0 every run, cpu and metal; the merged head fcf94cb5 (S6c + S10)
  hit it once on the cpu pin.
- VM cuda pin at 14be0168 (S1 + S2, 29 chunks in two turns): 17,512 passed / 8 failed / 1,098 skipped. Classified (K1: each class
  alone on the head, 731f70ca and the legacy main 94e7ffdc; chunk 8's classes in the head's order on main):
  - main's: `HostPinLifetimeTests` x2, `Qwen35RuntimeTests.DirectCudaTensorParallelDecodeReplaysItsRecording(dense)` and
    `.TradedOutExpertsAreLockedBeforeTheyLeaveTheTierWithoutPackedCopiesOnDirectCuda`;
  - order-dependent on main: `GgmlZeroDeviceCopiesTests.ResidentStateCopiesValidateTheEntireBatchBeforeWriting` and
    `GgmlCudaSharedPrefillBf16Tests.ProjectionsKeepTheirValuesWithSharedActivation(rows: 256)` (both pass alone on the head and on
    94e7ffdc, both fail on 94e7ffdc in chunk 8's order);
  - the feature branch's: the KDA host pages (D78, fixed);
  - the merge's: `Glm5NextRuntimeHostExpertTests.ClampedHostExpertsMatchTheDeviceOnCuda(g5n, 0)` (D79: #488's direct-CUDA expert
    paths; the test updated).
- VM vulkan pin at the final code 8be41be8 (S3 + S4): 16,913 passed / 29 failed / 1,395 skipped: the 28 of S6b's b38b5ed2 run less
  the device-ordinal source check (fixed), plus `ClampedHostExpertsMatchTheDeviceOnCuda` (a CUDA-executor test that runs on every
  pin; D79). No chunk aborted.
- VM cuda pin at the final code 8be41be8 (S5 + S6): chunks 0-8 4,681 passed / 2 failed / 278 skipped: `GgmlZeroDeviceCopiesTests.ResidentState...`
  (order-dependent on main, above) and `DeepSeekRuntimeDsparkTests.WholeHostLayerPromptSpansTakeTheConveyorOnGgmlCuda` ("no whole
  host layer's prompt span took the conveyor"; it passed in S1's chunk 4 at 14be0168). Classified (K2): order-dependent - the class
  alone passes on s6cf, s6c and s6cx (61 / 0 / 36 each) and the test alone 3 of 3 on s6cf; it fails only after multi-device tests
  in the same process (the native conveyor declines once ggml's device count has latched past one); main-side confirmation
  pending (the DS tp4 agent's ticket 48). Chunks 9-28: 12,830 passed / 7 failed / 822 skipped: main's `HostPinLifetimeTests` x2 and
  Qwen35 TradedOut / DirectCudaTensorParallel; `ClampedHostExpertsMatchTheDeviceOnCuda` (87b9061b); and two classified by K3 as
  order-dependent on main - `PendingDeviceCopyTests.AFailedPreloadLeavesNoUnwrittenDeviceCopy` (chunk 19) and
  `Qwen4ExpRuntimeTests.SingleSlotGdnRegionsPreserveQwen4DecodeAndContinuation` (chunk 21): each passes alone on s6cf and on main
  94e7ffdc, fails in its chunk's class order on 94e7ffdc (the same assertion), and its chunk passed in order on s6cf that run. The KDA
  pages test passes (D78). Cuda pin at 8be41be8 in all: 17,511 passed / 9 failed / 1,100 skipped, none new.
- After 8be41be8 (targeted, cuda pin): 87b9061b's class (6 / 0 / 3), 4f0dd50c's `TheLoadPreloads*` (2 / 0), 0ab909be's host-expert and
  expert-offload tests of every family (238 / 0 / 40).

<!-- S6C-STATUS -->

### 7.11 S10 status: the switch

Branch `wip/glm53-s10` (from 731f70ca; `feature/glm53flash-unified` 888bf68d, with main 53abac17, merged in at e4062046).
Commits: 99abe7c0 (**DEFAULT CHANGE**: the switch, the hold list, the oracle seam, the conformance lists, the tests), 49b43956
(`eng/validation/glm53flash-surfaces.py`, the serving fixture profile), de39bb9e (catalogs and presets), DOCS (docs, en + zh-cn),
DESIGN (this section).

**The switch (D80).** The `glm5next` descriptor builds `Glm5NextRuntimeModel` with `ServingContract.SharedRuntime(hasRoutedExperts:
true)` on every backend, MLX included; multi-node layer split and tensor parallelism stay declared on ggml_cuda. glm-dsa keeps the
legacy `GlmDsaModel` and its own contract. `glm5next` left `LegacyBespokeFamilies` and its seven `KnownGaps` rows
(`ContinuousBatching@cpu`, `@cuda`, `ExpertOffload@cuda`, `HybridParallel@cuda`, `@ggml_cuda`, `@ggml_vulkan`, `TensorParallel@cuda`);
`Glm5NextRuntimeConformanceTests` declares every mechanism (TP 2, stages 2 and 4, the hybrid, host experts, slots, concurrency,
checkpoints, speculation). Prefix cache: the holder-adapter row and the conformance script on the synthetic fixture through the
descriptor (`Glm5Next_SyntheticFixture_PassesTheConformanceScript_OnCpu`: capture, clones, donations, truncation refused, the
primary conversion, batched release, export/import).

**The hold list (`GlmDsaArchitecture.LegacyHolds`, in code; no option, switch or variable reaches it; deleted at S11,
[§7.12](#712-s11-status-the-legacy-deleted)).** A load on a held lane
builds the legacy wherever the legacy's own contract (`LegacyFlashDescriptor`, not registered) accepts its placement and expert
offload, and prints one note; what only the runtime serves there (`--tp` and `--n-cpu-moe` on `--backend cuda`, the hybrid) builds
the runtime. Held at S10:

| Lane | Open gates | Owner |
|---|---|---|
| ~~ggml_vulkan~~ | **released 2026-12-16**: the user waived the greedy-stream gate (D69: the widest first parting 0.5724 nat against the record's 0.448, router top-8 near-ties at layers 19-23, gaps down to 5e-5; NLL ratio 0.99934). Its other gates had closed: decode, prefill 2K / 8K, C = 4, load and VRAM (D48), ~512 TTFT 0.955x and short 1.000x (S6c G1) | - |
| ~~`--backend cuda` (direct CUDA)~~ | **released 2026-12-16** (coordinator): the cold-load gate closed in S6c (D72 / L3: 1.038x, 16.63 s against the legacy's 16.02 s; the first request's TTFT better), the lane's other gates closed in S6b | - |
| ~~ggml_cuda multi-node~~ | **released 2026-12-17** (S10c, DEFAULT CHANGE): the TTFT over the nodes passed after D95-D97 (D94: ~512 0.974x, short 1.020x against legacy x 1.02 + 5 ms, G1 x 2; S10b had 1.028x and 1.097x; prefill, decode, NLL, streams and TP passed in S10b) | - |

Every other lane switched: managed cpu, ggml_cpu, ggml_metal, MLX, ggml_cuda one device / layer split / tp / hybrid / host
experts, and (released 2026-12-16) `--backend cuda` and `ggml_vulkan`, and (2026-12-17) multi-node ggml_cuda, on every placement. **The hold list
is empty** since 2026-12-17 (S10c); stage S11 deletes it with the legacy. (A lane left by deleting its row here and in
`Glm5NextDescriptorSwitchTests.HeldLanes`.)

**The oracle seam (S10 to S11).** `GlmDsaArchitecture.CreateLegacyModel` loads the legacy under its own contract through
`ModelBase.CreateWithArchitectureForTests` (the next load only); the frozen goldens' self-checks and every test that measures the
legacy as its reference use it. `eng/validation/Glm5NextRuntimeHost` stays, its seam now lifting the holds (the held lanes' gates
are measured through it); S11 deletes the seam, the tool and the holds. **Deleted at S11** (2b3c8efd6: the seam, the tool,
`ModelBase.CreateWithArchitectureForTests`; 668b0a788: the holds and `LegacyFlashDescriptor`).

**Mac (M5 Pro, ggml bb877c0c unchanged).** The switch's classes (GLM, conformance lists, prefix-cache coverage, fingerprints,
digests, placement gates, usage) at 49b43956: cpu 769 passed, 0 failed, 118 skipped; metal 733 / 0 / 139. Full suites at 4197a879
(after the merge of 888bf68d; one chunked run a pin): **cpu 15,750 passed, 0 failed, 1,556 skipped; metal 15,698 passed, 0 failed,
1,594 skipped**, no chunk aborted; TensorAgent's catalog tests 220 / 0. Synthetic end to end through the shipped hosts
(`eng/validation/glm53flash-surfaces.py` on `GlmDistributedFixture serving`: the g5n geometry with image tokens and the NextN
block, the synthetic GLM-OCR mmproj; `--ignore-eos`, `--spec-pmin 0`) on `--backend cpu`, `ggml_cpu` and `ggml_metal`: the load's
line is the runtime family's on every lane, server and CLI; OpenAI (plain and streamed), Responses, Ollama (generate, chat),
Anthropic, the Web UI's `/api/chat`, an image through OpenAI and Ollama and the CLI with an image all answer; four requests at once
equal each alone (4/4); n-gram (13 of 13 drafts accepted on the quoting prompt) and NextN (forced drafting, 27-48 drafts with
rollbacks) equal plain greedy on every lane. Reuse rows are recorded, not gated (D84).
**VM (glm-c: 4x A40 46,068 MiB, ECC on, driver 595.112.07, CUDA 13.2; GLM-5.3-Flash UD-Q3_K_XL; ggml bb877c0c; the legacy is main
94e7ffdc's tree built beside the branch's).** Through the shipped server and CLI (`glm53flash-surfaces.py`, the mmproj-F16 S7
used, the labeled image `number-7319.png`): on ggml_cuda `--layer-split 4`, `--tp 4` and `--tp 4 --n-cpu-moe 4` the load's line is the
runtime family's; OpenAI (plain, streamed), Responses, Ollama (chat, generate), Anthropic, the Web UI's `/api/chat` and the CLI
answer; the image answer is 7319 through OpenAI and Ollama; multi-turn reuse (`multiturn-reuse.py`) is the whole previous turn on
every turn through OpenAI and the Web UI (0, 719 / 746, 906 / 1,110, 1,270 / 1,290), and through Ollama but its second turn, where the
legacy reuses nothing too (the client's echo); n-gram and NextN speculation run, their replies equal plain greedy on the quoting
prompt (free text parts by D40). The held lanes (ggml_vulkan and cuda `--layer-split 4`) build the legacy through the server and the
CLI, the note printed, every surface answering and the image read as 7319. NextN under `--tp 4` accepted 39-45% of its drafts against
50% / 93% under `--layer-split 4`: fixed (D85; after it 45% / 80%). Vulkan-pin switch classes: 660 passed, 2 failed, 150 skipped, both failures not the
switch's (the GLM host-expert `OnCuda` row fails in S6c's run at 731f70ca too; qwen3vl's Vulkan relL2 is main's). Cuda-pin switch classes: 698 passed, 2 failed,
132 skipped, both failing at S6c's base too (the host-expert `OnCuda` row; `AResetGivesTheKdaStatesHostPagesBackOnGgmlCuda(lazy: True)`,
fixed by S6c's D78). The serving bench through the shipped server, one round each (the legacy, then the runtime; glm-c, MAX_CONTEXT
20,480): `--layer-split 4` decode 34.18 against 32.87 tok/s, TTFT short 263 against 261 ms, prefill ~512 / 2K / 4K / 16K 591 / 1,149 / 1,441 /
1,595 against 604 / 758 / 750 / 649 tok/s (~512 0.979x in this one round; S6's ABBA x 3 642 against 641), C = 4 decode 65.8 against 37.5, n-gram
66.9 against 38.6 tok/s, NextN 56.6% / 98.0% accepted, images 4 / 4 on both (TTFT 698 against 3,040 ms), multi-turn reuse turn 3 2,302 against 0,
**host RSS peak (plain) 4.3 against 2.0 GiB: over §6.3's bound (3.6) in this run** (S9 measured 2.75 on glm-b); `--tp 4` (both arms
`TS_GLM_VRAM_RESERVE_MB=1024`, which only the legacy reads) decode 54.6 against 36.1, prefill 1.05-1.12x, C = 4 79.2 against 29.8, n-gram 86.4
against 19.7 tok/s, NextN 57.0% / 98.0%, images 4 / 4, host RSS 4.7 against 3.3 GiB (bound 4.97). NextN after D85: below. Multi-node: D81.

**S10b (2026-12-17): `--layer-split 4` host RSS and the ~512 prefill (D86-D89).** Branch `wip/glm53-s6c` from the PR head 4a7e5f92:
1fd68d36 (D87, **DEFAULT CHANGE**), 6cd03536 (D88, **DEFAULT CHANGE**), 62805186 (the merge of 55a6a950: 22fb27de, main c06d008f),
7099ebe1 (D89, **DEFAULT CHANGE**) and 032e90ad (its test's fixture), DESIGN. glm-c (4x A40, ECC on), ggml bb877c0c unchanged; the
serving bench's plain session (MAX_CONTEXT 20,480, cold load) through the shipped server unless named; GiB.
- *Reproduction and attribution (D86).* The PR head peaks at VmHWM 4.33 (S10: 4.32; 3.98 through `Glm5NextRuntimeHost`), in the C = 4
  phase, its file pages 0.45 as the legacy's: neither the early prefault (6543979a) nor the GGUF's pages, and the plain session loads no
  mmproj (`mmproj=(none)`). At the peak (smaps; the validation host's `GLM5NEXT_HOST_ATTRIBUTION=1`): anonymous 2.45 + heap 0.28,
  page-locked `/dev/zero` mappings 0.79 (three 256 MiB stage-link buffers), the GC 0.95 committed (0.47 at load), glibc's arenas 1.0 + 0.35
  mapped, the KDA states' host pages 0.46 resident (0.03 at the end); the session allocates 22 GB of managed arrays.
- *Bisect* (the same session through the validation host, one run each): 731f70ca (S9 + S6b, before main 53abac17) 4.76, 14be0168 (+ main)
  4.77, 8be41be8 (+ S6c's prefault, Vulkan hand-off, KDA pages) 4.35, the head 3.98. No merge after S9 + S6b raised it: main #488 / #493,
  S6c's prefault and kernel preload (4f0dd50c: not GGML's executor) and S10's shipped-server switch (99abe7c0) are neutral or lower. S9's
  2.75 was glm-b's; on glm-c S9 + S6b's code already peaks at 4.76 (glm-b is gone: the box and S6b's D70 JIT, 30,284 methods compiled at
  load against S9's 3,180-3,544, cannot be told apart). D70's share, measured (`TS_LOAD_PREJIT=0`): ~0.1 of anonymous memory at load,
  unchanged.
- *Fixes.* D87: the stage links' page-locked buffers kept twice the widest hand-off for good (3 x 64 MiB after the warm-up, 3 x 256 MiB after
  C = 4's 2,048-row step); now at most 64 MiB a link, a wider hand-off in slices (VmHWM 4.33 -> 3.46). D88: every admission that grew an empty
  pooled slot brought its zeroed KDA states to the host (136 MiB a slot; a call-site census of the host writes found no other writer); a
  growth now leaves the states on the device (KDA pages at the peak 471 -> 34 MiB). D89: the warm-up runs the widest one-step prompt (639
  rows), so a session's first 513-639-row prompt no longer grows the arenas inside its step.
- *Gates* (ABBA x 3: rounds L R | R L | L R, rounds 1-2 the same-session L/R/R/L; the legacy is main 94e7ffdc):

  | | legacy | runtime | bound / band | verdict |
  |---|---|---|---|---|
  | VmHWM, the PR head (J1): rounds 1, 2 (3) | 2.05, 2.05 (2.05) | 3.41, 3.89 (3.28) | 3.65 | FAIL |
  | VmHWM, D87 + D88 + D89 (J4) | 2.05, 2.05 (2.05) | 3.42, 3.19 (3.40) | 3.65 | **PASS** |
  | the bench's prefill ~512 (tok/s), the PR head (J1), a round | 603.5 / 603.1 / 601.4 | 565.3 / 584.7 / 592.3 | x0.98 | FAIL (0.937 / 0.969 / 0.985) |
  | the bench's prefill ~512, D87-D89 (J4) | 603.4 / 605.3 / 604.9 | 592.7 / 586.6 / 584.6 | x0.98 | FAIL (0.982 / 0.969 / 0.966) |
  | prefill ~512 with a 400 ms client gap (fresh servers, six bodies), the final code (P11) | 604.3 / 606.7 / 604.6 | 597.7 / 593.7 / 597.7 | x0.98 | 0.989 / 0.979 / 0.989 |
  | TTFT ~512 (ms), the same | 930 / 927 / 932 | 925 / 936 / 928 | | parity |

  J4's other cells (runtime against legacy): decode 34.13 against 32.96 tok/s, TTFT short 262 against 252 ms, prefill ~2K / 4K / 16K
  1,137.7 / 1,452.6 / 1,590.7 against 764.1 / 750.9 / 649.0, C = 4 decode 66.08 against 37.76, cold load ready 16.4 against 25.3 s. P11's
  short prompts: TTFT 245-247 against 256-258 ms, the server's prompt time 177-179 against 177-178.
- *Prefill ~512 (D89).* The bench's ~512 cell sends its prompts back to back and reads the server's prompt time. Per body (J1): the 511-token bodies 0.93-0.99x, the 515-token body 0.939 / 0.946 / 0.951 in every round: each session's first 513-639-row prompt grew every device's arenas inside its step ("a 515-row step grew the shared arenas to 258 MiB"; the warm-up's 2,048 tokens had run as 512-row chunks), fixed by D89 (no growth logged since; that body at the legacy's rate in P11). The rest (P11, P12: fresh servers, the scheduler's step log, a diagnostic build's per-stage timers, never committed): with a 400 ms client gap the runtime's TTFT at ~512 is the legacy's (925-942 against 927-932 ms) and its prompt rate 0.979-0.989x; back to back the TTFT is one decode step longer (961 against 928 ms, J4: main dbaad48c's early stream end, as S6c's D76 found for short prompts). The ~512 step is four sequential stages: stages 0-2 each spend 0.7-2.9 ms emitting, 0.6-33 ms building (7-17 typically; a gen2 collection about every stage) and 6-23 ms launching, and the next stage starts only once the previous stage's device work (~200 ms) is done, so 25-110 ms of host work a step sits between device runs (steps 846-934 ms against the legacy's 849-868; the runtime's device time is shorter). Host CPU per ~512 prompt is the legacy's rate (1.10-1.18 against 1.08-1.10 cores: one spinning thread each; 1.07-1.13 against 1.01-1.02 CPU s a prompt, following the wall time). Not the attention keys' alignment: the legacy pads its keys to 256 and the runtime's prompt chunks attend their exact rows, but padding them to 256 under a wider mask (diagnostic) measured 592.8 / 593.6 against 600.5 / 590.3 tok/s unpadded. Short prompts: the server's prompt time 177-183 ms on both. The per-step host work between stages is reported for a stage of its own (coordinator), not changed here.
- *Validation.* Mac at 7099ebe1: the touched classes cpu 1,553 / 0 / 513, metal 1,564 / 0 / 501; full suites cpu 15,760 / 0 / 1,570, metal
  15,705 / 0 / 1,610 (at 6cd03536: 15,754 / 0 / 1,562 and 15,701 / 0 / 1,601). VM: StageHandOffTests on the cuda pin 34 / 0 / 2; GLM memory,
  SharedRowCheckpoint, SlotTarget, StageHandOff 107 / 0 / 7 (cuda), 91 / 0 / 16 (vulkan); the recurrent families' classes, StageHandOffTests and the switch's classes on the cuda pin at 032e90ad 1,695 / 3 / 281: Qwen35 `DirectCudaTensorParallelDecodeReplaysItsRecording(dense)` and `TradedOutExperts...OnDirectCuda` main-known (fail alone at 4a7e5f92 too), Qwen4Exp `SingleSlotGdnRegionsPreserveQwen4DecodeAndContinuation` order-dependent (alone 3 / 3 at 032e90ad and at 4a7e5f92); the warm-up test passes and fails with `TS_PREFILL_WARMUP_LEN=2048`..

**S10b multi-node (D81, D90-D94): still held.** Branch `wip/glm53-s10`: 55f72ef6 (each node uploads its experts at load, D91),
44afeb05 (prompts pipeline over the nodes' stages, D90; hand-offs land in the stage's tensor, D92), 0db72864 (a recycled slot's
states zeroed on each node's devices, D94), a release (6dd7d509, DEFAULT CHANGE) reverted by 90092a3e when the coordinator ruled the
time to the first token a gate. Two local nodes on glm-c (4x A40, two processes of two GPUs, loopback peers, `CUDA_VISIBLE_DEVICES`
0,1 / 2,3; peer access off; the legacy is main 94e7ffdc's hosts; ggml bb877c0c). Cause of S10's prefill FAIL: `PipelinesPrompt`
refused any node count above one, so a prompt step ran whole through node 1's two stages, crossed once, then ran through node 0's,
where the legacy's native ubatch loop (1,024 rows) overlaps its chunks across the nodes; the receiving node also took 21-71 ms a
32 MB hand-off (a fresh array and a fresh tensor) against the sender's 5-8 ms write. Layer split (`--layer-split 2` a node), the
server, two ABBA rounds (`eng/validation/glm53flash-serving-bench.py`, MAX_CONTEXT 20,480), before D94's fix:

| | legacy | runtime | ratio | verdict |
|---|---|---|---:|---|
| prefill ~512 (tok/s) | 544.1 / 553.8 / 547.0 / 552.1 (median 549.6) | 533.7 / 542.9 / 539.8 / 559.2 (541.4) | 0.985x | PASS |
| prefill ~2K | 943.9 / 969.5 / 974.4 / 969.5 (969.5) | 1,145.6 / 1,123.4 / 1,134.2 / 1,149.8 (1,139.9) | 1.18x | PASS |
| decode | 32.31 / 32.24 / 28.64 (load 21.8) / 32.29 (32.27) | 33.35 / 33.38 / 33.37 / 33.32 (33.36) | 1.03x | PASS |
| TTFT ~512 (ms) | 1,024 / 1,013 / 1,025 / 1,011 (1,018.5) | 1,130 / 1,161 / 1,147 / 1,121 (1,138.5) | 1.12x | FAIL: D94 |
| ready (s) / peak RSS (GB) | 17.3-17.9 (31.5 under load) / 1.81-1.83 | 12.9-13.9 / 1.84-1.86 | | PASS |

Greedy streams: the runtime's equal its one-process `--layer-split 4` streams 8/8 in all four servers (the legacy's equal its own
8/8; runtime against legacy 1/8, the local lane's D33 PASS carries over). 5-chunk probe NLL (1,024-token prefill + 255
teacher-forced steps a chunk, 1,275 targets; `compare-distributed-quality.py` a chunk, `pairnll.py` over them): legacy 11.6335,
runtime 11.6522, ratio 1.0016, t 0.21, argmax 0.918 (S10's unpipelined runtime 0.9918). Shutdowns clean. Multi-node TP (`--tp 2` a
node, four global ranks), one ABBA round at MAX_CONTEXT 4,096 with `TS_GLM_VRAM_RESERVE_MB=1024` on every node (the legacy refuses
the load at 20,480 even with the reserve: 40.1 GiB of weights a rank plus 3.4 of KV and graphs against 41.1-43.1 usable): decode
2.04x, prefill ~512 2.04x and ~2K 2.18x the legacy's, TTFT ~512 0.50x; NLL ratio 0.986 (t -1.86); ready 1.29x and peak RSS 1.38x
the legacy's. The TTFT gate (S6c G1's protocol: legacy / runtime / runtime / legacy x 2, 6 ~512 bodies and 32 short prompts a
server, 400 ms between requests; bound legacy x 1.02 + 5 ms) with D94's fix: ~512 1,000.3 against 973.3 ms (1.028x, bound 997.8)
and short 265.6 against 242.2 ms (1.097x, bound 252.0): **FAIL**; short start-to-end 0.976x. **Verdict: held** (coordinator's rule:
TTFT is a gate); the cause measured so far is D94. Tests (kept): the managed two- and three-node pipelined prompts bit-equal to one
device chunk after chunk (DeepSeek V4.1 5 cases, GLM 3), two ggml_cuda processes (pipelined prompt, YOCO on and off; experts
resident at load; a recycled slot's states zeroed on the devices). DeepSeek V4.1 over nodes on real weights was not run (312 GB does
not fit two nodes of this box); its classes and the managed and ggml_cuda multi-node tests cover the shared changes.

**S10c (2026-12-17): a step's host work on ggml_cuda layer splits (D95-D97); the multi-node hold released.** Branch
`wip/glm53-s10` from 71418edf (S10b-rss and S10b-mn merged; its cuda-pin classes on glm-c: GLM memory, multi-node, TP, stage
hand-off, row checkpoints, slot targets 233 / 213 / 0 / 20; Qwen 3.5, DeepSeek and Raon runtimes 428 / 366 / 3 / 59: the two
direct-CUDA Qwen 3.5 failures main-known, the DSpark conveyor order-dependent through the ggml device-count latch). A probe tree
(VM only, never committed) logged each staged step's wall and thread-CPU time between marks (receive, each stage's trace, compile,
run, hand-off, free), the core and its `scaling_cur_freq`, GC, and the native split of a one-shot graph's run. Findings: (1) the
host waited for every stage's device work before it traced the next stage, inside the previous stage's graph free (D95: 30-41 ms
a stage of a short prompt, 194-208 ms of a ~512 one; wall = thread CPU, a spinning wait); (2) **the clock theory holds over
nodes**: glm-c is a container on bare metal with `intel_cpufreq` (passive) and `schedutil`, idle cores at 800 MHz of 3.5 GHz; in
one process the engine thread's core read 1.7-2.8 GHz at a step's marks, over two nodes 800 MHz at every mark of a short step
(each node's thread sleeps in a TCP read while the other node computes: the driver ~95 ms of 1 ms CPU), so a node's host work
runs at about a third of one process's speed (a one-shot stage graph's native build 0.7-1.4 against 1.9-4.9 ms, the first
stage's dispatch of 1,430-1,584 ggml nodes 8 against 13.5-14.2 ms); nothing on the box was changed and no thread spins: the
receiving node's trace and build moved before its hand-off (D96); (3) a stage's dispatch after the first blocks for its own device
work (34-110 ms: ggml-cuda's MoE products read their routing on the host mid-graph), in both engines; (4) kept rows still had
33.5 MB host arrays (D97). Commits 23bde70e (D95), 722f460c (D96), 15d06c37 (D97); the release follows in its own commit (D81,
D94). Gates on glm-c (the release candidate = these commits + the release; legacy main 94e7ffdc; fresh servers, the sweep tool,
MAX_CONTEXT 20,480, ggml bb877c0c, peer access off):

| Gate | Legacy | Runtime | Ratio | Bound | Verdict |
|---|---:|---:|---:|---|---|
| ls4 ~512 prefill back to back (tok/s, ABBA x 3) | 605.6 | 620.2 | 1.023 / 1.024 / 1.026 | >= 0.98 every round | PASS |
| ls4 ~512 TTFT back to back (ms) | 929.6 | 913.5 | 0.983 | 953.2 | PASS |
| ls4 ~512 prefill, 400 ms gap (G1, ABBA x 3) | 605.2 | 618.3 | 1.024 / 1.021 / 1.021 | >= 0.98 every round | PASS |
| ls4 ~512 TTFT, G1 (ms) | 930.0 | 896.4 | 0.964 | 953.6 | PASS |
| ls4 short TTFT, G1 (ms) | 237.2 | 236.1 | 0.996 | 246.9 | PASS |
| two nodes ~512 prefill, G1 (ABBA x 2) | 571.0 | 577.0 | 1.011 / 1.010 | >= 0.98 every round | PASS |
| two nodes ~512 TTFT, G1 (ms) | 982.4 | 957.1 | 0.974 | 1,007.1 | PASS |
| two nodes short TTFT, G1 (ms) | 245.2 | 250.2 | 1.020 (1.029 / 1.008) | 255.1 | PASS |
| two nodes ~512 / ~2K prefill, back to back (ABBA x 1, 3 bodies) | 558.1 / 968.6 | 575.9 / 1,169.6 | 1.03 / 1.21 | >= 0.98 | PASS |
| two nodes decode after ~512 (tok/s) | 32.15 | 33.77 | 1.05 | >= 0.98 | PASS |
| ls4 decode after ~512 (ABBA x 1) | 32.95 | 34.58 | 1.05 | >= 0.98 | PASS |
| tp4 ~512 prefill / decode: the runtime before S10c (71418edf) against after (ABBA x 2, 6 bodies; the legacy refuses `--tp 4` at 20,480) | 678 / 56.0 | 677 / 56.7 | 1.00 / 1.01 | not slower | PASS |
The runtime's short server prompt time stays above the legacy's (ls4 169.6 against 160.2 ms, two nodes 181.0 against 163.2) while
its time to the first token is at or within the bound: what remains is the first stage's host work at the step's start (the
worker's at the idle clock over nodes) and the stages' device work. Not done: keeping prompt stage graphs across steps (a ~512
stage's one-shot graph shares its device's compute memory; a kept prompt graph would hold its own, ~258 MiB a stage, for row counts
that rarely repeat), and a native build of the receiving node's first stage before its hand-off (TSGgml_GraphPrepare: about 2 ms of
the driver's short step at 800 MHz; prepared, not applied). Suites: Mac full chunked suites at the release head 8096f912, cpu 15,773 / 0 / 1,575 and metal 15,718 / 0 / 1,615 (TensorAgent
catalog 220 / 0); glm-c cuda pin on the release candidate: GLM, multi-node, stage, layer-split, pipelined-prompt, usage, graph-program,
digest and conformance classes 1,053 / 899 / 18 / 136, the 18 all `StageHandOffTests`' new D97 assertion reading the process-wide
executor's count (fixed in 6807e361: per run); at 6807e361 `StageHandOffTests`, the switch and the multi-node process classes 79 / 72 /
0 / 7 (pin-gated skips).


### 7.12 S11 status: the legacy deleted

Branch `wip/glm53-s11` (from the PR head 6efd127bd, every lane on the runtime, `LegacyHolds` empty). The user's rule for PR #489:
it merges only once the runtime is the default and the old implementation's code, options and switches are deleted. Commits:
2b3c8efd6 (tests, the oracle seam, tools), 505e7d988 (the direct-CUDA engine, its kernels and PTX), 668b0a788 (the managed legacy,
its descriptor, the hold list), 917298bca (the native executor's Flash code and exports), 19265b210 (the retired switches),
8acec113b (docs and website), and after the coordinator's review 1bf886af6 (the narrow-KDA refusal on ggml_metal, a test for each
new refusal, four comments that named deleted functions) and 29fbc8b27 (`CudaWeightArena`, `TS_LOAD_*`, `layer_partition.h`),
DESIGN (this section). In all (6efd127bd to 29fbc8b27): 148 files, 21,419 lines deleted and 1,612 added; outside docs 91 files,
20,904 deleted (7,871 of them the GLM PTX module) and 1,048 added; 31 files deleted. ggml is upstream bb877c0c, unchanged.

**Deleted.**

| Part | What |
|---|---|
| Managed (668b0a788) | `GlmDsaModel.Glm5Next.cs`, `.Glm5NextSpeculative.cs`, `.Vision.cs`, `.Multimodal.cs`, `.Distributed.cs`, `GlmNextVisionEncoder.cs`; the Flash branches of the shared partials (NoPE attention, KDA resets, the `IsGlm5Next` dispatch, the KDA/HC part of the fingerprint, the pooled indexer types, the vision rows, the native multi-node loaders); `IGlmExecutor`'s Flash members; `LegacyFlashDescriptor`, `LaneHold`, `LegacyHolds`, `HoldFor`, `LegacyServes`, `CreateLegacyFlash` and the flash arm of glm-dsa's contract; the bindings of the deleted exports. `IsFlashArchitecture` moved to `GlmDsaArchitecture`; `GlmNextImageProcessor` and `GlmNextMultimodalPrompt` stay (the runtime family's) |
| Native (917298bca) | `ggml_ops_glm_dsa.cpp` 7,336 -> 4,310 lines: the g5n hyper-parameters, weights and slot state, KDA, Sinkhorn HC, the pooled indexer and its top-k mask, `build_batched_g5n`, `build_g5n`, `build_g5n_rank`, `glm_tp_comm` / `init_glm_tp_comm`, the fused-TP execution, the multi-node pipeline and cross-node paths, the vision override, the KDA snapshot arena, the rank embeddings, the `decode_mul_mat*` wrappers (pass-throughs for glm-dsa); exports `TSGgml_GlmKdaStateCapture/Restore`, `QueueVisionRows`, `ClearVisionRows`, `LoadModelDistributed`, `LoadModelLayerPipeline`, `SetPipelineDriver`, `TestKdaSnapshotFault` and, in `ggml_ops_fused.cpp`, `TSGgml_GlmVisionEncoderF32` (294 lines); `ggml_ops_layer_pipeline.h`; the 8 iOS export-list entries. 28 `TSGgml_Glm*` exports -> 20 |
| Direct CUDA (505e7d988) | `TensorSharp.Backends.Cuda/Glm/` (2,237 lines), `tensorsharp_glm_kernels.cu` (688) and its own committed PTX module (7,871); the managed glue (`GlmDsaModel.Cuda.cs`, `GlmDsaCudaExecutor.cs`, the constructor's `directCuda` path). No shared PTX module changed |
| Tests (2b3c8efd6, 505e7d988, 668b0a788) | `Glm5NextCudaEngineTests`, `Glm5NextNativeSnapshotBoundaryTests` (+ its attributes), `Glm5NextVisionSpeedTests`, `Glm5NextRuntimeRealWeightVisionTests` (every check against the legacy encoder or model), `Qwen4ExpPrefillKernelTests` (two GLM-module scans), the frozen goldens' legacy self-checks and writers, the hold-list tests, the legacy arms (reuse, placement spread, n-gram, concurrent, tower-after-legacy) and the GLM engine rows of `CudaF32GemmPrecisionTests` / `CudaMoeQ5_1ExpertTests` / `CudaKernelAvailabilityTests` |
| Seam and tools (2b3c8efd6) | `CreateLegacyModel`, `FlashDescriptorBuildsTheRuntimeFamily`, `ModelBase.CreateWithArchitectureForTests` (S10 added it for the seam only); `eng/validation/Glm5NextRuntimeHost`, `freeze-glm5next-goldens.sh`, `freeze-glm5next-vision-goldens.sh`; the stage drivers' legacy steps (the legacy arm is a pre-switch tree's server, `--legacy-dll`) |
| Switches (19265b210) | `TS_GLM_PERF`, `TS_GLM_GRAPHS`, `TS_KDA_SCAN_R4`, `TS_GLM_TP_GRAPH_OPTIMIZE` -> `RemovedCliFlags.RemovedEnvironmentVariables` (D98). No other name became unread: every other `TS_GLM_*` is read by glm-dsa (Flash ignores them; the docs say so) |

**Ported to the runtime family** (the managed backend and the lane's pinned GGML backend; the fixtures' KDA heads are 16 wide, 32 in
the ggml_metal lane, D101):
`Glm5NextSpeculativeRollbackTests` (n-gram and wrong-tail drafts lossless, verify / restore / rewind, A-B-A slots),
`Glm5NextVerificationWidthTests` (every verify row equals the sequential decode at prefixes 255 / 257 and widths 2-9 and 16, the
runtime's widest window; the committed and replayed states; two ggml_cuda devices as tp 2 and as 2 stages), `Glm5NextSpeculationEligibilityTests` (the runtime's
contract: the verify persists the accepted prefix, window 3, the Unified plan), `Glm5NextDistributedTests` (two nodes over TCP refuse
different metadata before any weight loads; a malformed file releases its mapping and aborts the waiting peer),
`Glm5NextNativeTensorParallelTests` (two aligned ranks answer as one device and a reset clears every rank's states; a split that
cuts a Q8_0 block is refused) and the Flash rows of `GlmTruncateRefusalTests` (a mid-sequence rewind refused with nothing changed,
the head and zero accepted, the void form throws). The recorded legacy numbers stay as constants or rules (`LegacyTurnReuse`, the
Q8_0 placement spread, the real-weight reuse rule). New: `GlmLoadRefusalTests` (D101, D102).

**glm-dsa unchanged.** Its constructor reduces to what it was with `directCuda` false, its serving contract keeps every value (two
gap texts no longer name the deleted engine) and its KV-state fingerprint keeps the literal `|kda=-:h0d0c0|hc=0` (snapshots and
prefix-cache exports are keyed by it). Two probes, run before any edit and after: the native executor (5 fixtures with indexer-type
and Q8 variants, tp 1 and tp 2 with `TS_GLM_TP_OVERSUBSCRIBE=1`, contexts 256 and 1,024: prefill, decode, a second slot, batched
decode, rewinds, `SpecForward`, MTP catch-up and drafts, reset) 360 / 360 SHA-256s identical on ggml_cpu and ggml_metal; the managed
path, the chunked prefill, the managed path on the GGML backends and the native executor with MTP (prefill, decode, truncate,
snapshot / rewind / `SpecForward`, MTP drafts, a speculative run, the fingerprints) 288 / 288 lines identical on both pins.

**Gates** (ggml bb877c0c unchanged; the frozen goldens and every other record unchanged).

| Gate | Result |
|---|---|
| 1. Mac build | clean; no warning in any file S11 touched (the build's 66 warnings are all in untouched files) |
| 2. Mac full suites | at 8acec113b (code as at 19265b210): cpu 15,702 passed / 0 failed / 1,535 skipped, metal 15,665 / 0 / 1,567; at 29fbc8b27 (after the review's changes): **cpu 15,706 / 0 / 1,536, metal 15,681 / 0 / 1,559**; TensorAgent's catalog tests 202 / 0 at both. (S10c's 15,768 / 15,713 included the deleted legacy tests) |
| 3. VM full suites, glm-c (19265b210, a fresh tree) | **cuda pin 17,535 passed / 8 failed / 1,055 skipped** (chunks 0-8: 4,705 / 3 / 281; 9-28: 12,830 / 5 / 774), **vulkan pin 16,909 / 28 / 1,364** (0-8: 4,465 / 1 / 384; 9-28: 12,444 / 27 / 980). Vulkan: the 28 are the reference run's 28 (fcf94cb5f / m489), name for name (MiniMax-H3 x 17 refused on Vulkan, GptOss x 2, DiffusionGemma, Qwen35 x 3, Raon NaN x 3, qwen3vl relL2). cuda: 6 are the reference's (HostPinLifetime x 2, Qwen35 DirectCudaTensorParallel dense, TradedOutExperts on DirectCuda; the order-dependent GgmlZeroDeviceCopies ResidentState and the DSpark conveyor); the other two, `GgmlCudaSharedPrefillBf16Tests...(rows: 256)` and `PendingDeviceCopyTests.AFailedPreloadLeavesNoUnwrittenDeviceCopy` (D79 K3), pass alone on the head and on 6efd127bd (`trees/m6efd2`, a fresh build) and fail on 6efd127bd too when it runs the head's chunk 8 / chunk 19 class sets: order-dependent, not S11's (the deleted test classes move classes between chunks). The DSpark conveyor and `GgmlZeroDeviceCopies` also pass alone on both trees. The coordinator's 6efd127bd reference ran cuda chunks 0-8 only (4,710 / 0 / 280); chunks 9-28 and Vulkan are held to the m489 lists |
| 4. Real-weight smoke, glm-c (UD-Q3_K_XL + mmproj-F16, the shipped server and CLI through `glm53flash-surfaces.py`: OpenAI plain and streamed, Responses, Ollama generate and chat, Anthropic, the Web UI route, the image through OpenAI and Ollama, multi-turn reuse on three routes, four requests at once, n-gram and NextN sessions, the CLI with text and with the image; base = 6efd127bd built fresh) | on each placement the head equals the base on every deterministic output: every route's reply (OpenAI plain and streamed, Responses, Ollama chat and generate, Anthropic, the Web UI route, the quoting prompt), both image answers ("7319"), the reuse counts and replies of the three multi-turn routes and the short conversations, the n-gram and NextN replies (and their equality to plain greedy), the concurrency test's lone replies and the CLI's text and image runs (`smoke-compare.py`, times and ids masked): ggml_cuda `--layer-split 4` 33 / 33, `--tp 4` 33 / 33, `--tp 4 --n-cpu-moe 4` 33 / 33, `--backend cuda --layer-split 4` 33 / 33, ggml_vulkan `--layer-split 4` 33 / 33, two local nodes (GPUs 0-1 the server, 2-3 a CLI worker, loopback peers, `--layer-split 2` each; the plain session) 18 / 18. Batched rows (the burst and the four requests at once) part from their lone runs as before in each arm (1-2 of 4 identical); they are printed, not gated. After the review's changes (29fbc8b27, which touched the CUDA backend), ggml_cuda `--layer-split 4` and `--backend cuda --layer-split 4` again against the same base: 33 / 33 each. Evidence: `artifacts/glm53/s11/` (local validation evidence, not committed) |
| 5. glm-dsa | the native-executor and managed probes above (360 / 360 and 288 / 288 identical on both Mac pins); its classes in the full suites on all four pins (none failed); its opt-in native CUDA classes (`TS_TEST_GLM_CUDA=1`: batched decode on 1-3 GPUs, TP and layer-split factories, mapped experts, slot admission, the glm-dsa truncation rows) on glm-c: 102 passed at 6efd127bd and at the head, the same tests; the hooks build's `GlmGraphReclaimTests` on ggml_cpu and `glm_file_strip_test` pass |
| 6. Deleted names | a grep for the deleted types, members, exports, native functions, kernels and variables finds the removed-names registry, this document and the history sections of the docs (glm.md's "The previous engine (history)", the env-var matrix's and USAGE's removed rows, PROJECT_STATUS, speculative_decoding.md), the frozen goldens' "producer" strings and their READMEs' S11 line (D100), and one false match (`Glm5NextRuntimeHostExpertTests`) |

**Left on purpose** (D99): the DeepSeek V4 kernels of the shared `tensorsharp_dsv4_kernels` module whose last caller was the
direct-CUDA GLM engine (`Dsv4Kernels.Attention`, `Embed`, `Gemv`, `HcCollapse`, `HcGatesComb`, `HcMean`, `HcMixPartials`,
`HcPost`, `HcPreFinish`, `HcRms`, `MoeSelect`, `TopK`, the `Decodes*` probes) and their PTX; `ts_dsv4_attention_f32` (no caller at
all, its GLM mode 4 included) is dead code for a follow-up. The frozen goldens (`LegacyGoldens`, `LegacyVisionGoldens`,
`LegacyRealWeights`) keep their bytes, "producer" strings naming the deleted classes included (D100). Deleted after the
coordinator's review (D103): `CudaWeightArena` with `TS_LOAD_THREADS` / `TS_LOAD_CHUNK_MB` / `TS_LOAD_STATS`, and
`layer_partition.h` with its unit test.

## 8. Decisions

Recommendations for the coordinator (D1-D37 decided as each row says; D33-D37 from the VM runs of S3):

| # | Decision | Recommendation |
|---|---|---|
| D1 | The managed lane's reference past the sparse budget: the legacy managed path is a different algorithm there (per-cell indexer, no pooling, no compressor gate/ape, no clamp) | **Hold the runtime's `cpu` lane to the frozen `ggml_cpu` values past the budget** (the cross-backend F32 rule), to the frozen `cpu` lane within it; do not fix the legacy (it is the oracle and is deleted). S2: the managed legacy's budget is `top_k` (64 cells), not 67 (§6.1) |
| D2 | MLX as a new lane (legacy: none) | **Yes**, synthetic gates only (no real checkpoint fits a 48 GB Mac: UD-Q2_K_XL is 101 GiB), with the MLX KDA kernel (S4b) |
| D3 | KDA verify state: snapshots per verify row (Raon's, ~4 MiB a layer a row) or a per-channel-gate `DeltaNetCommit` (Qwen35's saved inputs + re-step) | **Snapshots first**; build the KDA commit only if S5's memory gate (a speculating slot <= legacy + 5% at C = 4) fails. **S5: the gate fails for snapshots (1.75-3.7x the legacy's at C = 4), so the KDA commit is built** as `DeltaRuleSnapshots`' saved-input form (§3.1, §7.4): within 0.6-2.1% of the legacy's at C = 4 from 512 to 32K tokens; Raon keeps snapshots. **Coordinator 2026-12-13: closed** (the saved-input form passes at every measured context) |
| D4 | Prompt step width (the legacy's micro-batch is `TS_GLM_UBATCH` = 1,024 on native and direct CUDA; the runtime's is 512 rows) | **Measure in S6, choose per backend** (DeepSeek D1's rule): keep the runtime's unless prefill is > 2% slower on a lane; a family hook sets it in a DEFAULT CHANGE commit S6 measured it on ggml_cuda: D42 (direct CUDA's prompt step is S6b's, D46) |
| D5 | Pooled keys: computed at selection time from `[key | gate]` rows, or kept in the pool's last row (QSA's form) | **Coordinator 2026-12-13, after S1: pool at selection time, as the legacy does** (`ggml_ops_glm_dsa.cpp` keeps 256-value `[key | gate]` rows and re-pools every pool with `sum_rows(keys x softmax(gate + ape))` when it scores). S1 measured the last-row form at 384 values a row (+16.7% KV a token on every MLA layer), which fails §6.3 (KV <= legacy) and stores the pool key at the cache type (one rounding more than the legacy's F32 pooling). The shared pooled selection keeps QSA's kept-key form for QSA and gains the selection-time form for GLM; S6 may fuse the pool-and-score step (a TensorSharp-owned kernel) where it measures faster than the graph form |
| D6 | Real-weight quant for the campaign: UD-Q4_K_XL (186.0 GiB, the 2026-09 campaign's) does not fit 4x A40 VRAM (4 x 45.0 GiB, each less the legacy's 3 GiB reserve and the CUDA context) without host experts, and the legacy direct-CUDA engine cannot host experts | **UD-Q3_K_XL (137.4 GiB) on the 4x A40 VM** so every legacy placement (ggml_cuda layer split 4, `--tp 4`, direct CUDA layer split 4) loads like for like; the 2026-09 6x A40 UD-Q4_K_XL numbers stay context, not gates. If the user wants Q4_K_XL gates, a 6x A40 box is needed (§11) |
| D7 | Host experts with the clamp have no accelerator hot tier (activation 4) | **Accept for the migration** (the legacy computes host experts on the CPU too); a clamped hot tier is a follow-up for every clamped family. **2026-12-13:** the DeepSeek V4.1 host-expert branch (`feature/dsv41-metal-host-experts`, not merged) adds the clamp to the hot tier, the Metal tier kernels and the grouped expert GEMM; S8 uses it if that branch lands first, with its own host-expert-vs-accelerator gate. **S6c 2026-12-16:** that branch reached main as #488 (e5525eb75) and this branch with the merge at 14be0168. On direct CUDA a clamped layer's host experts now take the executor's own expert paths (2826c9fe1): a decode row goes to the doorbell's grouped kernels, which read the routes outside the tier in place from their packed pinned copies (the host computes, clamped, only routes that have none); a prompt chunk goes to the staged experts. They no longer go to the generic path, where the host computed every host route. `Glm5NextRuntimeHostExpertTests`' direct-CUDA case asserts that contract (D79) |
| D8 | Vision tower: a `QwenVLVisionTower` variant (`FromGlmOcr`) or its own class | **A variant** if the GLM-OCR differences stay flags of the existing program (RMS vs LayerNorm, q/k norms, clamped biased SwiGLU, merger); else its own class on `NetworkBuilder`. The #487 author's call. **S7 outcome: a variant**, `QwenVLVisionTower.FromGlmOcr` (§7.5): the five differences stay flags of the program |
| D9 | Multi-node: the legacy declares multi-node TP and layer split on ggml_cuda | **Port onto the DeepSeek S8b mechanisms** and declare only what the relayed real-weight smoke runs (VM-to-VM TCP does not work here: two processes on one VM) |
| D10 | Capabilities the legacy lacked: `--tp` and `--n-cpu-moe` on `cuda`, concurrency on `cpu` and `cuda`, vision on `cpu`, MLX, any batch width | **Turn them on at S10**, each with its gate; a SharedRuntime contract cannot declare less. This closes the `KnownGaps` rows `glm5next: ContinuousBatching@cpu`, `ContinuousBatching@cuda`, `ExpertOffload@cuda`, `TensorParallel@cuda` and, if S8 serves the hybrid (TP stages inside a layer split, as DeepSeek V4.1), `HybridParallel@cuda/ggml_cuda/ggml_vulkan` |
| D11 | Retired switches (§9) | **All `TS_GLM_*` read only by Flash code retire through the removed-names registry; names glm-dsa still reads stay** (the native executor serves both), with the docs saying they no longer affect GLM-5.3 Flash |
| D12 | Legacy defects found in S0 (§2.1 managed indexer/clamp; §5.1 findings) | **Do not fix the legacy**; record them; the runtime is right by construction and the gates say where the legacy is not the reference |
| D13 | NextN / MTP | **In scope (user, 2026-12-13; the S0 recommendation, out of scope, is overruled)**: GLM-5.3 Flash's NextN head on the runtime's draft-layer hooks, in S5 (§3.8). No engine of the legacy builds it, so its gates are lossless speculation on every lane, the head's step against an independent F32 reference, and acceptance / speed on real weights against plain decoding and n-gram (and against Magnitude's MTP on the same GGUF, from the Magnitude comparison) |
| D14 | The glm-dsa half | **Stays bespoke** in this series; the S1 pieces (pooled indexer helper, HC helper) are written so a later glm-dsa migration reuses them |
| D15 | The Q8_0 median bound on lanes whose legacy chunking spread is tiny (`cpu` 0, `ggml_metal` 8.8e-5: Metal multiplies Q8_0 weights without quantizing the activations) | **A 1e-3 floor** (DeepSeek's managed-lane floor): below it only an implementation equal to the legacy op for op passes, which a runtime that fuses or orders differently cannot be; the F32 fixture keeps the tight bound. S2: the floor holds on `ggml_metal` but not on the CPU lanes, whose activation rounding puts two implementations ~8e-3 apart; the gate applied is allowance Q1 (§6.1); decided in D16 |
| D16 | S2's Q8_0 allowances on the CPU lanes: Q1 (the median gate as non-inferiority from the exact F32-product run, within 1.2x of the legacy's own distance from it) and Q2 (at most two outputs or a tenth of a case past 4x, none past 0.6) | **Coordinator 2026-12-13: accepted on `cpu` and `ggml_cpu`** (DeepSeek's S2 rules): the frozen legacy's own `cpu`~`ggml_cpu` dense medians (7.9e-3..8.7e-3) already exceed the 7.8e-3 spread, so only an op-for-op copy passes the design median there, and the runtime is as close to exact as the legacy (0.88-1.06x). `ggml_metal` keeps the design bound (it passes). The binding quality gate stays S3's real-weight paired NLL and top-10 |
| D17 | S2's MLX allowances M (1.97e-3 on the F32 fixture) and M2 (two TF32 flips at 2.5e-2), MLX having no legacy | **Accepted for the synthetic gates, provisionally.** With TF32 off every MLX output passes the design, so the family's arithmetic is right; the risk is TF32 in the selection-driving F32 products (router, `indexer.proj` scores, the HC mixes). **S4b measures** those products exact on MLX (the `ExactFloatRowProducts` hook): if decode is <= 2% slower, they go exact and M/M2 are dropped; otherwise M/M2 stay, recorded with the cost. **S4b outcome: M/M2 stay**, the products are not made exact: exact, they leave the F32 fixture past 5.87e-4 (1-8 outputs a case, worst 1.0e-3) and both TF32 flips in place, and cost 4.7-10.3% of decode on the F32 fixture (§7.3). **Coordinator 2026-12-13: closed, M/M2 stay** |
| D18 | D1's dense regime: the managed legacy's ends at 64 cells (`top_k`), not 67 | **Accepted** (measured): the `cpu` lane is held to its own frozen values through the greedy case's 17th output, to `ggml_cpu`'s after |
| D19 | `attn_k_b` / `attn_v_b` loaded dequantized to F32 (about 0.7 GB more on the 11 MLA layers; the Q8_0 lanes' arithmetic there differs from the legacy's) | **Accepted for S3** if the real model fits the 4x A40 layer split with it; S3's NLL is the quality check. **S9 owns the memory side**: within §6.3's weight-memory gate it stays; past it, a quantized 3-D product path (a shared-layer change, digest-gated) is built before S10 **S3 (VM, 2026-12-14): fits, holds.** On ggml_cuda layer split 4 the runtime loads 913 MB of F32 tensors and peaks 3.0-3.1 GiB a GPU below the legacy on GPUs 0-2 over a serving session (36,282 / 35,865 / 35,789 / 33,847 MiB against 39,334 / 38,997 / 38,805 / 36,693); the paired NLL passes (20 x 4,608: ratio 0.99967, t -0.27). The quantized 3-D product path is not needed for the memory gate on this box (§7.6) |
| D20 | `DeltaRuleSnapshots` lifted from Raon-1 nano into the shared runtime (shared code outside GLM) | **Confirmed**: one implementation per algorithm in the shared layer; Raon's digest identical before and after, its suite 19/19, both full Mac suites 0 failed |
| D21 | S4's bounds where a lane's batched rows are not bit for bit (§7.2): the managed executor's F32 routed products round by the run of rows routed to an expert (content independence on the F32 fixture held to 1e-4: 2.9e-7 measured); its Q8_0 batched rows at 8 a step held to ggml_cpu's chunking spread (7.8e-3: 4.0e-3 measured, logits only); MLX's Q8_0 prompts batched to its Q8_0 chunking spread (3.5e-2: 2.5e-4), its F32 batched rows to allowance M with S2's M2 flips (two near-tie flips, 4.6e-2 and 1.2e-1); off the measured host (CI, the VMs) content independence and checkpoints take the batched rows' bound and concurrent streams the near-tie rule | **Coordinator 2026-12-13: accepted** (DeepSeek S4's rules: content independence bit for bit wherever a row's products are its own, batched == alone within the lane's chunking spread). Making the managed F32 expert product row-invariant is a shared-executor change that moves every family's managed F32 digest. The MLX rows were measured on the host loop; after S4b's merge they are re-run on the kernels and must hold the same bounds |
| D22 | The `FlatValueCaches` fix (shared slot code outside GLM): a K = V family without rings could not write a checkpoint file | **Coordinator 2026-12-13: confirmed** (no graph changes; `RuntimeFamilyDigestTests` byte for byte S2's on both pins; DeepSeek, the other K = V family, writes ring files and never reached it) |
| D23 | `eng/validation/Glm5NextRuntimeHost` (the descriptor seam for the real hosts; an `InternalsVisibleTo` entry) for S3's and S4's VM runs | **Coordinator 2026-12-13: one tool, this one**: S3 has not started and uses it (deleted at S10 with the seam) |
| D24 | `index_share_mtp` (true in GLM-5.3 Flash): chained NextN steps after the first may reuse the first step's pool selection | **The head selects with its own indexer on every step** (S5, as Magnitude's family does; the flag allows it, and the target's outputs cannot change: only the drafts can). Sharing the first step's picks is a draft-speed option for S6 if the VM measures the head's indexer as a visible share of a draft step. **Coordinator 2026-12-13: accepted** |
| D25 | The NextN block loads whenever the checkpoint carries it (the Qwen 3.5/3.6 and Nemotron precedent: no load option reaches a model): about 2-3% more weight memory on the real model (one MLA + 288-expert layer of 46 blocks) and its own K = V latent and indexer rows in every slot, (512 + 256) x 2 bytes a token against the trunk's 11 x 1,536: **+9.1% KV a token**, which fails §6.3's "KV per token <= legacy's" for requests that never draft | **Coordinator 2026-12-13: load the NextN block only when the host can draft with it.** A request that never drafts must not pay (no-regression rule; §6.3 KV per token <= legacy). The hosts' speculation settings reach the model through `ModelCreateContext`; without a draft-head speculation setting the family skips the NextN tensors and allocates none of its rows (as S2-S4 do today). Built by S10 at the latest, gated by §6.3 with and without `--spec`; S9 measures both. With drafting on, the +9.1% KV and 2-3% weights are the head's price, reported beside its speed-up. **Built 2026-12-13 (06057e91 shared, fab0627b family):** the shared layer carries the operator's speculation to the loader without a new flag or variable: `SpeculationOptions.DraftsWith(DraftHeadKind)` (on, and the algorithm runs on that kind of drafter: `auto` either, `draft-head` per-token, `block` block, n-gram none), `SpeculativeCliFlags.Parse` (the variables `--spec*` / `--draft-model` stand for, without the process environment; `Apply` publishes that list), `ModelCreateContext.Speculation` (what the host resolved; not given, the `TS_SPEC_*` environment, read lazily when a family asks), `ModelBase.Create(..., speculation)`; the server resolves it once after `--spec*` and hands it to `ModelService.Speculation` (every load), the CLI hands its engine's speculation to its startup load and interactive reloads. The family's `DraftLayerCount` is 1 only when `Speculation.DraftsWith(PerToken)` (`--spec`, `--spec-type auto` or `draft-head`); otherwise no `blk.45` tensor is read and no slot holds its rows, and the model line says so. **Measured** (`TheNextNBlockLoadsOnlyToDraftWith`, managed / ggml_cpu / ggml_metal / MLX, both g5n-mtp fixtures): not drafting (none, `--no-spec`, ngram, block, `--spec-type draft-head` alone) = the trunk-only twin exactly: 193 weights, the same names and bytes (15,016,464 B Q8_0, 50,441,680 B F32), K/V 6,144 B a token (managed, F32 rows) / 3,072 B (F16 lanes) = S5's 6,144 for the S2-S4 trunk, 31 greedy outputs bit for bit; drafting: +53 weights (+34.8% / +33.1% of the 4-layer fixture), K/V 9,216 / 4,608 B a token (+1 MLA layer's rows, +50% on the fixture's 2 MLA layers), outputs still the trunk's. At GLM-5.3 Flash's geometry that is 16,896 B a token not drafting (11 x (512 + 256) x 2, the trunk's: §7.4's "runtime, saved inputs" column, 1.006-1.021 of the legacy at C = 4) and 18,432 B drafting (+9.1%, §7.4's "+ the NextN head's rows" column). The real model's weight share of the block is not measured on the Mac (S9, VM). Not changed: the legacy `GlmDsaModel` (reads `TS_SPEC` itself); other families (digests 72/72 a pin byte for byte S5's): Qwen 3.5/3.6/3.8 27B, Nemotron's in-trunk MTP could read `Speculation` the same way. Full Mac suites at fab0627b: metal 0 failed / 15,493 passed / 1,499 skipped; cpu 1 / 15,542 / 1,458 (S5 + 32 tests a pin), the failure `BatchedExecutorTests.BatchExecutor_PerSeqFused_ServesConcurrentSequencesViaForwardNotForwardBatch` (a stub model's first engine step taken alone, a scheduling-timing flake: it touches no D25 code, passed on the metal pin, alone 5/5 and in 29 earlier recorded runs) |
| D26 | The NextN head's conditioning row on a hyper-connection trunk: the 4 streams' mean before or after `output_norm`, or the streams | **After `output_norm`** (S5; Magnitude: "the target's normalized output row", `DraftChainsStream` false). A wrong choice is not visible in the lossless gates (only acceptance drops), so the VM's acceptance on real weights is its check: near-zero acceptance on UD-Q3_K_XL would reopen it. **Coordinator 2026-12-13: accepted provisionally**, the VM acceptance decides **VM (S5, 2026-12-14): confirmed.** UD-Q3_K_XL acceptance 55.6% (the server, free text), 58.8% (in process, ggml_cuda), 60.6% (CUDA executor); 2.76-2.81 tokens a verify step; decode x1.29-1.52 of plain (§7.6). Not reopened |
| D27 | S7's tower precision per backend (`GlmOcrPolicy.For`, §7.5): the legacy's arithmetic (F32 weights and keys/values) on the managed executor; F32 weights with F16 keys and values on ggml_metal (D28); the file's BF16 weights on ggml_cpu (2.0-2.6x faster at the legacy's distance); nearest-TF32 F32 weights with TF32-rounded inputs on MLX (plain F32 fails the spread rule); exact F32 on ggml_cuda and direct CUDA (defaults, unmeasured) | **Take the Mac choices**; the VM run confirms or replaces the CUDA defaults with its candidates (`legacy`, `tensor-cores`) by the same rule (within the spread rule, encode <= legacy x 1.02, then fastest), in a DEFAULT CHANGE commit. **Coordinator 2026-12-13: accepted** (the Mac choices); the CUDA defaults wait for the VM's measurement by the same rule **VM (S7, 2026-12-14): ggml_cuda changed to the legacy's arithmetic (DEFAULT CHANGE, 7a1a8083); direct CUDA confirmed.** ggml_cuda (real mmproj-F16, A40, median of 3 ABBA; the legacy encoder 2.48 / 2.74 / 3.51 s at 1,024 / 3,072 / 6,912 patches): `exact` (the S7 default: every product F32) 92 / 384 / 1,327 ms, `legacy` (ggml-cuda's own products, TF32; the attention as products) 66 / 266 / 976, `tensor-cores` 31 / 93 / 230 - all far inside x1.02. On the 4 real images against the exact rows (the legacy's managed F32 encoder; the direct-CUDA tower sits 1e-6 from them), the unit being the legacy's own ggml_cuda encoder's distance from them (summed 1-cos 4.9e-2 / 1.5e-1 / 1.3e-1 / 3.7e-1 for number / count / shapes / ocean): `exact` 1.1e-3 / 4.7e-2 / 9.8e-3 / 1.5e-1, `legacy` 5.3e-2 / 1.7e-1 / 1.5e-1 / 3.6e-1 (within 1.25x on all four), `tensor-cores` 3.5e-2 / 1.3e-1 / **2.0e-1** / 3.8e-1 (past 1.25x on `shapes-red-circle`, 1.64e-1). By the rule (within the spread rule, then fastest) `legacy` is the ggml_cuda default: 1.36-1.44x `exact`'s speed, as close to the exact rows as the legacy is; `exact` stays a candidate (the most accurate, for a later accuracy-first choice). Direct CUDA keeps exact F32 (84 ms against the legacy's managed 1,146 ms, 1e-6 from the exact rows) |
| D28 | F16 keys and values on ggml_metal (the Qwen-VL towers' choice): 1.1x / 1.4x / 1.7x the F32 keys' speed at 1,024 / 3,072 / 6,912 patches of the production widths, 2-5% further from the legacy's rows there (twice on the small fixture: summed 1-cos 2.1e-5 vs 1.1e-5, within the spread rule 3.55e-5, min cos 0.9999992), image answers within every gate (worst 1.9e-4, greedy 8/8) | **Taken** (beed89e4, DEFAULT CHANGE; the faster-kernels rule: different arithmetic, measured, fixed per architecture). Not yet seen on real weights on Metal (the mmproj is not on the Mac; GLM-OCR reads text, where attention precision would show first): the first Mac run with the real mmproj should compare `f32kv` (`Glm5NextVisionSpeedTests` with TS_TEST_GLM53_MMPROJ); revert in one line if it reads worse. **Coordinator 2026-12-13: accepted provisionally**, until the first Metal run with the real mmproj compares `f32kv` (the one-line revert stays the fallback) |
| D29 | The stale device-copy fix in the shared `NetworkWeights` (§7.5): a fresh weight drops any copy the GGML backends keep at its address | **Confirm** (no arithmetic change; every tower's tests and the family digests unchanged). The root, tensors freed without releasing their cached device copies (the legacy encoder, and any per-op code doing so), is a GGML-backend question for a later change: invalidating in `GgmlStorage`'s release would cover every owner. **Coordinator 2026-12-13: confirmed** |
| D30 | The runtime refuses an mmproj whose projector is not `glm5next` or whose rows are not the text width, where the legacy warned and then dropped the rows | **Confirm** (a wrong mmproj answers without its images on the legacy). **Coordinator 2026-12-13: confirmed** |
| D31 | Image answers on the managed lane and MLX are new lanes (the legacy's managed text path drops images; it has no MLX), held to the frozen ggml_cpu answers with S2's cross-backend bounds | **Confirm** (DeepSeek S7-4's rule). **Coordinator 2026-12-13: confirmed** |
| D32 | The legacy encoder frees its tensors without releasing their cached device copies: a later owner at a freed address reads stale pages on ggml_metal (the graph tower before the D29 fix: 0.62 relative L2; the legacy reloaded: 6.0e-3 in one sequence) | **Record, do not fix** (D12); it goes at S11, and D29 protects the graph towers meanwhile. **Coordinator 2026-12-13: recorded**; it goes with the legacy at S11 |
| D33 | The real-weight near-tie bound (§6.1: 0.05 nat "until the VM's F32 reference gives a TieBound per lane"): no F32 reference of the 320B model fits any machine here, and on ggml_cuda layer split 4 the legacy itself parts past 0.05 nat - its direct-CUDA engine on its ggml_cuda greedy streams at 4 of 8 first partings (0.11-1.04 nat), its own C = 4 against sequential at 0.34 and 1.36 nat (S3, §7.6) | **Hold real-weight streams by non-inferiority against the legacy's own second arithmetic on the lane** (the runtime's partings no more frequent and no wider than it: S3 measured 4 of 8 first partings and 24 hard of 1,237 positions against the legacy engine's 4 and 21), with the paired NLL and top-10 gates binding; keep 0.05 nat as the printed tie class. The real-weight tests still assert 0.05 nat (they fail, as the legacy would) until the coordinator decides. **Coordinator 2026-12-14: accepted, as a test rule.** On a lane where the legacy has two arithmetics (ggml_cuda and its direct-CUDA engine), real-weight greedy streams are held to the legacy's second arithmetic on the same forced tokens: first partings no more than its count and the widest no wider than its widest; hard partings (past 0.05 nat) not more frequent at p < 0.01 (paired, on the positions; S3: 24 against 21 of 1,237 passes, 4 against 4 first partings, 1.04 against 1.04 nat); the paired NLL and top-10 gates stay binding. The legacy's second-arithmetic record is frozen as a fixture and the real-weight tests assert this rule (S6), not 0.05 nat. A lane with one legacy arithmetic keeps 0.05 nat |
| D34 | The chat transcript store (shared, every shared-runtime family) did not recognize a reply sent back with its reasoning in `<think></think>` inside the content, so under the default lineage isolation the next turn reused nothing (GLM-5.3 Flash: 0 of 2,142 tokens where the legacy's one native slot reused 2,126) | **Confirm 4f3dbbae**: the tagged form matches when the tags hold the emitted reasoning (trimmed) and the rest the emitted content (exactly); measured 2,126 / 2,142 and 2,215 / 2,232 after it. 76 transcript tests pass (6 new). **Coordinator 2026-12-14: confirmed**, with the Mac cpu and metal suites at the merged head (§7.6 records them) |
| D35 | The published mmproj's projector is `glm5v` (unsloth a38483c8), not `glm5next`: D30's refusal turned the real file away | **Confirm f38dec19** (both names; any other projector or width still refused). **Coordinator 2026-12-14: confirmed** |
| D36 | Shared code changed by the VM runs: `TensorGraphExecutor.L2Norm` from overridable pieces (4b291631, bit for bit on the managed executor; the CUDA executor ran no GLM-5.3 Flash prompt without it), and narrow per-sequence rows copied in the family's emission (9cdadf7a, ggml-vulkan's alignment; the real model's widths unaffected) | **Confirm**; the Mac suites have not run them (the VM's cuda-pin suite and both pins' Glm5Next classes have). **Coordinator 2026-12-14: confirmed**, with the Mac cpu and metal suites at the merged head (§7.6 records them) |
| D37 | Test bounds the VM measured for the GPU lanes (each printed with its evidence): content independence on the F32 fixture on ggml_cuda and the engine's speculative near-tie on the GGML GPU lanes take the lane's batched-rows bound (1d58f854, 8bdb6ec5); S1's unreached-clamp check a tenth of the executor bound on the CUDA lanes (25d24aab); the GLM-OCR ggml_cuda tower held to the exact rows, not the legacy's ggml_cuda rows (25d24aab) | **Accept** (DeepSeek S4's rule: bit for bit only where a row's products are its own; ggml-cuda chooses kernels by row count). **Coordinator 2026-12-14: accepted** |
| D38 | Direct CUDA's MLA attention: the family asks for exact F32 on its MLA layers there; a selection's decode rows and verify windows on the listed F32 kernel (755c4e9c), and the causal ones too (3c37f058, 751884a6: the legacy engine's `ts_dsv4_attention_f32` arithmetic for every decode row); a selection's prompt rows the tiled half-operand path with the F16 mask widened on the device (S3's host fallback) | **Keep (DEFAULT CHANGE)**: 0 host products and fallbacks over 1-3 stages; decode 29.55 -> 33.94 tok/s in process; 8/8 speculative streams = plain; direct-CUDA NLL ratio 1.00165, D33 PASS |
| D39 | GLM-5.3 Flash's float matrices (router, hyper-connection mixes, indexer head weights) as exact row products on ggml_cuda and direct CUDA (8b2405d6, DEFAULT CHANGE) | **Keep**: no plain-decode cost (36.70 vs 36.80 tok/s), ggml_cuda NLL ratio 1.00055 (t 0.39), D33 PASS on both lanes; on direct CUDA a precondition of 8/8 |
| D40 | Exact speculation on ggml_cuda (verify rows = decode rows), coordinator 14:xx: build it if n-gram / NextN stay within §6.2's band with plain decode unchanged, else hold the streams to D33 with the numbers | **Coordinator 16:xx: fallback.** Neither exact form measured is exact on real weights: exact F32 MLA attention for steps of up to 8 rows 0/8 streams = plain (NextN 49.85 tok/s, -4%), with row-invariant decode products too 1/8 (NextN 46.60, -10%); plain decode unchanged in both. ggml_cuda's speculative streams are held to D33's rule (as built: 0/8, 6 near-tie and 2 hard first partings, widest 0.55 nat: PASS); the experiment forms are not committed. Direct CUDA is exact (8/8) |
| D41 | Allowance Q1 on the VM lanes' frozen legacy: ggml_cuda `spec-rollback` 1.85x, direct CUDA `sparse` 4.66x and `steps-uneven` 1.24x (pre-existing; the design median gate and Q2 pass; the frozen legacy lanes disagree with each other by 2.8-5.5e-2 there); direct CUDA `steps-aligned` back under Q1 (0.98x) since 3c37f058 and asserted again (a1977259) | **Coordinator 12-14: asserted at the frozen lanes' cross-lane distance** (S6b, 4c589b57): each case's runtime median relL2 from its lane's frozen legacy at most the largest median relL2 between that lane's frozen legacy and another frozen lane on the same case (from the frozen files, the managed cpu lane left out, same tokens only; each case prints its rule and pair, Q1 printed beside it): ggml_cuda `spec-rollback` 8.48e-3 (ggml_cuda~ggml_vulkan), direct CUDA `sparse` 3.14e-2 (cuda~ggml_cpu), `steps-uneven` 2.69e-2 (cuda~ggml_vulkan). Verified on glm-b (cuda pin, `Glm5NextRuntimeGoldensTests` 40 passed, 0 failed): the runtime at 8.38e-3, 6.06e-3 and 5.07e-3, all PASS (Q1 printed: FAIL 1.85x, PASS 1.02x, FAIL 1.25x) |
| D42 | ggml_cuda's pipelined prompt chunks for the family by the prompt's rows (512430f9, DEFAULT CHANGE): none below 640, 512 up to 3,072, 1,024 from there | **Keep**: the glm-b sweep (2K +47-54% in 512-row chunks; 4K / 8K / 16K +99% / +145% / +143% in 1,024-row ones, against the legacy) and the serving ABBA x 3 (prefill ~512 / 2K / 4K / 16K x1.00 / 1.50 / 1.90 / 2.44 against the legacy) |
| D43 | D33's cuda-lane record: the legacy ggml_cuda executor on the legacy direct-CUDA engine's greedy streams (glm-b): 1 identical, first partings 0 near-tie / 7 hard, widest 0.80974; 2 near-tie and 33 hard of 1,285 | **Frozen (9ba96e6d)**; the ggml_cuda record re-forced on glm-b matched the frozen one exactly |
| D44 | S6's VM part on glm-b after GPU 1 of the old box faulted (04:25) and the box was shut down: both arms of every A/B on glm-b, references re-run there | **Done**; numbers from the old box before 04:25 are not used |
| D45 | Direct CUDA's strided F32 copies of narrow rows one thread an element on existing kernels (84abee62, DEFAULT CHANGE; a pure copy): a KDA conv window's 24,576 rows of 12 bytes took 56 us a copy in `ts_copy4d_bytes` (4.1 ms of each decode step) | **Keep**: 4.1 ms a step gone; bitwise the host copy (tests) |
| D46 | Direct CUDA's open §6.2 / §6.3 failures (final head, one round: decode short 0.91x, after 2K / 4K / 16K 0.81x / 0.76x / 0.49x, prefill ~512 0.84x and 2K 0.81x, C=4 0.92x, n-gram 0.92x, load cold 1.10x; VRAM peak 48.2 against 38.2 GiB on GPUs 0-2) | **Moved to S6b (coordinator 13:5x, 18:4x)**: not accepted as passing; they block S10's switch on the cuda lane. Starting point (§7.7's depth profile): the pooled selection's softmax-gated keys rebuilt over the whole window every step (`ts_softmax_f32` 5.95 + `ts_graph_sum_rows_f32` 3.60 ms a step at 4-8K keys against the legacy's fused `ts_glm_pool_scores_f32` 0.25 ms): fuse and keep them; then the short-context kernels (~3.6 ms a step) and the VRAM peak |
| D47 | TTFT on ggml_cuda: ~512 failed at 512430f9 (970 against 880 ms, bound 903) | **Fixed (9883004c, DEFAULT CHANGE)**: the stage hand-offs' page-locked and device buffers keep headroom; final head ~512 median 891 against 882 (bound 905) over 6 samples an arm. **Open for the capacity-window work (not S6):** the first request of a larger slot class pays +121 ms (scheduler gap: the slot's growth, `ForgetGraphsOfGrowing` drops the graph cache) and +93 ms in its step (22 ms of trace and build); **short prompts not settled, to S6b (coordinator 18:4x)**: 244 against 247 ms in the ABBA x 3 but 244 against 231 in the 32-prompt probe (bound 241); settle with more interleaved samples and, if real, remove the prompt step's +5..+30 ms outside its compute |
| D48 | ggml_vulkan real weights (one round of §6.2, NLL 5 x 4,608, the greedy streams; the TTFT cells at the final head, ABBA x 2, the step log) | **FAIL, the lane held at S10 (coordinator 18:4x).** NLL PASS (0.99934, t -0.85). Greedy streams by D33's rule on this lane's own record (the legacy ggml_cuda executor on the legacy Vulkan streams, 3f986c9f: first partings 6 hard of 8, widest 0.44783; 25 hard positions): the runtime's widest first parting 0.5724 nat FAILS (count 5 of at most 6 and positions 18 against 25, p 0.93, pass). TTFT open (~512 2,316 against 2,155 ms, bound 2,204; short 798 against 753, bound 773: the prompt graph's compute ~6% slower at ~512 rows, every sample; pipelining, slot growth and the host copy ruled out): to S6b with a per-op profile of the ~512 and short prompt steps; it blocks S10's switch on the Vulkan lane. Other §6.2 cells PASS |
| D49 | §6.3 host memory: host RSS peak (`/proc/PID/status` VmHWM of the server, read by `glm53flash-serving-bench.py` after every phase, idle) in the bench's plain session, runtime against legacy: 6.2 / 2.2 GiB ggml_cuda (S3: 3.9 / 2.0 before the C = 1, 2, 8 cells), 4.6 / 2.2 direct CUDA, 4.0 / 2.1 ggml_vulkan (bound legacy x1.05 + 1.5 GiB) | **Open, not diagnosed in S6; coordinator: to S8/S9 (§6.3 owner).** Recipe: `glm53flash-serving-bench.py --tree TREE [--server-dll Glm5NextRuntimeHost.dll] --model UD-Q3_K_XL --corpus eval/corpus.txt --placement ggml_cuda-ls4 --evict --sessions plain --concurrency 1,2,4,8` (server `--backend ggml_cuda --layer-split 4 --no-prefix-cache`, MAX_CONTEXT 20480; `s6vm/jobA.sh` via `abba-rounds.sh`); its `memory_samples` give VmHWM / VmRSS / RssAnon / RssFile / RssShmem a phase. ggml_cuda r1: after load 2.96 against 1.15 GiB RSS (anon 2.06 against 0.37), then anon grows with the prompt sizes (2.12 at ~512 to 2.84 after 16K; the legacy 0.76 to 1.04) and with C (3.11 at C=4, **4.62 anon + 1.12 shmem at C=8**: the peak; the legacy 1.32 + 0.37); direct CUDA r1 peaks after 16K (anon 3.01, shmem 1.00); ggml_vulkan after the multi-turn conversations (anon 2.80). Spec and reuse sessions within the bound. Direct CUDA's VRAM peak 48.2 against 38.2 GiB on GPUs 0-2: S6b |
| D50 | `--tp` beside `--n-cpu-moe` / `--cpu-moe` (the legacy serves it through its combined scheduler; the runtime refused it at load) | **Confirm 3e222315** (S8): per-rank graphs pause at the same MoeHostExperts seams (RankedSum), each hosted layer computed once on the host from rank 0's replicated FFN input over the whole stacks, rank 0 carrying it into the block's partial and the other ranks zeros (native `tsg::tp_execute_plans`' seam; the tensor executors answer zeros off rank 0). Served on ggml_cuda, ggml_vulkan, the loopback ranks and the managed and CUDA executors; equal to one device with the same host experts on every synthetic lane. Real weights: `--tp 4 --n-cpu-moe 4` both arms (§7.8); `--tp 2 --n-cpu-moe 24` not run (~3 h of host expert work an NLL run on glm-b) |
| D51 | A hybrid (whole-layer stages of ranks) beside host experts | **Keep the refusal** (S8): the legacy refuses every hybrid at load (exit 2, "GLM runs --tp and --layer-split as separate placement modes", glm-b, with and without `--n-cpu-moe 10`); the runtime serves the plain hybrid, which the legacy does not |
| D52 | The TP / layer-split Q8_0 bound on the synthetic fixtures | **Coordinator 2026-12-14** rule (d4ea74cf, 039b05c9): the legacy's own placement-vs-one-device spread on the lane where measured (ggml_cpu loopback 3.86e-3, ggml_cuda 7.70e-3, ggml_vulkan 3.92e-4), else D16's non-inferiority (Q1, 1.2x the frozen lane's or the runtime's own one device's distance from the exact arithmetic); a placement bit for bit with one device passes as such; each case prints its rule. **Coordinator extension 2026-12-14 (spikes, c3f15a59, a6a4ee92):** only spikes past the Q2 allowance are re-examined; a spike counts for the placement unless the placed run is closer to the exact arithmetic (the managed F32-product run on the same tokens) than 1.2x one device's distance; the median gate and the 0.6 bound stay on every output; a case it decides prints "[D52 spike extension]". It decided g5n/spec-rollback at --tp 2 on the cuda pin only: four spikes, placed vs one device from the exact arithmetic 2.18e-2 / 4.92e-2, 2.68e-2 / 9.21e-2, 8.95e-3 / 3.32e-2, 7.85e-3 / 3.07e-2 (one device's verify rows the outlier, D37) |
| D53 | Per-rank graph loads on ggml_cuda / ggml_vulkan (shared code: StandardDecoderModel, ModelBase's TP sharding, the shared file loader) | **Confirm 4fc29be6, 24685307, 8169a947** (S9): every rank's shards, stacks and whole weights from the model files in one loader call; stacks and row-parallel shards as file pieces (one read of an expert serves every rank; no host copy); the loader's existing export and its callers unchanged (a call without pieces makes the same jobs); device copies byte for byte the host cut's (GLM, DeepSeek V4.1). Load numbers: §7.8 |
| D54 | The KDA states' host pages on a slot reset (3477411a) | **Confirm**: glm-b's cuda pin, pagemap (present and exclusively mapped): 0 of the KDA states' 72 host pages after a reset with it, 72 of 72 without; the next request bit for bit the first. (The first run's mincore measure counted the shared zero page a reset's upload maps when it reads the given-back pages: present, no memory of the process.) |
| D55 | Peer access on the A40 boxes | **Record** (S8): the old box's P2P path failed the first peer copy and left GPU 1 needing a reset (the driver reported every pair capable); peer access stays off on every box; `cuda_peer_probe.cu` keeps its warning and is not run again |
| D56 | Multi-node TP and layer split | **Not run** (one box) |
| D57 | Host RSS of a tp4 serving session (D49 at tp4): runtime 8.62 GiB peak against the legacy's ~2 GiB (ls4 serving 2.75, within the allowance) | **Coordinator 12-14: FAIL; the shared GGML host pool's policy stays unchanged** (the gate reads a peak); in order (a) the rank-3 reader of token_embd, (b) step-sized host buffers attributed by site and bounded in TS-owned code, (c) the GC's allocation per request. **Coordinator 12-15: the bound is the legacy's tp4 peak in the same probe session (3.52 GiB) x 1.05 + 1.5 GiB = 5.20 GiB; the growth from load to peak against 1.05 x the legacy's +2.31 GiB is reported, not a second gate. PASS: 5.04 GiB at c8** (plain 4.91, c4 4.93; MAX_CONTEXT 20480, glm-b), after (a) 042aaeef (GetRowsQuant on its result's rank; D59 the draft layer's rows), (b1) 907a6881 (the exact sums' bounded pinned chunks), (c) 2847bc77, 48872b2c, 433819ea, 99f240eb (rank copies host to host, joined logits per count, masks shared and reused, step rows in grown buffers: the GC heap 1.5-2.1 -> 0.5 GB committed), D60 6604dea7 (the rank graph cache per mesh) and D61 (the records of freed graphs). Recorded: growth +3.00 GiB against +2.43 allowed (0.57 over). At the peak (VmRSS 4,990 MiB): glibc malloc 2,555 MiB in 113 arenas (1,816 in use), of which the CUDA graph instances of the 32 kept rank graphs ~1.3 GiB (2,189 instances, ~0.6 MB each) - **the structural cause: the exact sums cross the host, so each rank graph is ~90 ggml-cuda runs, each a record and an instance** - plus 182 MiB of their node properties and ~180 MiB of ggml contexts; the GGML pools 1,277 MiB resident (caches held for reuse 292, KDA states 212, LoadTensorsFrom 210, rank-copy rows 192 + 145 held, embedded rows 64 + 48, caches 99); the GC 462 MiB; shmem 539 (legacy 0.37 GiB); file pages 464. No smaller budget (coordinator) |
| D58 | The NextN draft layer's routed experts on ggml_cuda / ggml_vulkan (shared: StandardDecoderModel.CollectDeviceExperts) | **Coordinator 12-14: approved**: collected over every MoE layer (trunk and draft) for the file upload; before, the draft layer's experts were bound at the first draft step from the mapping (GLM-5.3 Flash --spec ls4: file pages 0.43 -> 4.27 GiB, VmHWM 9.88 GiB). Cuda-pin test: the draft experts resident after load. Committed after the Mac classes (DeepSeek V4.1's and Qwen 3.8's host-expert classes included) |
| D59 | A draft layer on a later whole-layer stage (the NextN block under `--spec` with a layer split) gathered the trunk's embedding rows on its own device, which put the whole table there from the model's mapping (GLM-5.3 Flash `--layer-split 4 --spec`: token_embd, 642 MiB of model pages in the process and +754 MiB on GPU 3, from the first drafted prompt; shared: StandardDecoderModel.Draft.cs) | **Coordinator 12-15: approved**: the rows are gathered on the first stage, whose device holds the table (its file upload), and copied to the draft's stage on the host (one token's row is read on the host as before). Cuda-pin test: two stages against one device, the draft step bit for bit, no copy of the table on the draft's device |
| D60 | The ranked (tensor-parallel) decode graphs a mesh keeps for replay: GLM-5.3 Flash --tp 4 serving held 80-104 per-rank graphs (each a full-depth graph that ggml-cuda runs as one run a segment between its exchanges, a record and a CUDA graph instance a run: 2,186-3,278 instances, 2.1-2.8 GiB of malloc'd memory in use), against 32 stage graphs, 41-59 instances and 0.8 GiB at --layer-split 4 (the census, e13ffc3c) | **Coordinator 2026-12-15: approved**: the per-rank graph cache keeps `GraphCacheEntries x stages / ranks` kinds (8 at --tp 4, as many graphs as a layer split of as many devices) when TensorParallel > 1; the shared default (32) stays for one device and layer splits. Proofs: tp4 ABBA x 3 against the legacy and the pre-cap head (decode, C = 4 and C = 8 aggregate, the plain session; graphs built), the cuda-pin budget test, the tp4 D33 cases, ls4 unchanged, D57 re-measured; if C = 8 loses past §6.2's band, 12 entries; past that, a budget by segments brought back with numbers |
| D61 | ggml-cuda keeps a record and a CUDA graph instance for every run it is handed (keyed by the run's first node) until 10 s after its last use: the records of graphs the rank graph cache evicted stayed while new ones were made (with D60 alone: 3,646 records, 3,278 instances at a C = 8 wave's end beside 32 graphs alive) | **Coordinator 2026-12-15: approved** as backend integration in TS-owned code (tsg_cuda_graph_keys.cu, as tsg_cuda_disable_graphs): TSGgml_GraphFree erases the records keyed by that graph's own nodes from its rank's backend, after cudaDeviceSynchronize on that device (no launch of an instance in flight), from the free path only (between steps, at an eviction, at disposal: under the model's compute lock); static_asserts on the members read (ggml bb877c0c); the cuda-pin census test fails loudly if records outgrow live graphs or outlive the model (11 -> 47 -> 47 -> 11). Speed: see §7.8 |
| D62 | Direct CUDA's hyper-connection reads (Gates + Sinkhorn collapse + the block's RMS norm, `GraphFusion.SinkhornHcRead`) on the legacy engine's two kernels (`ts_dsv4_hc_mix_partials_f32`, `ts_dsv4_hc_pre_finish_f32`, the Q8_0 `hc_*_fn` resident blocks), another arithmetic than the ops' (synthetic g5n relL2 vs the ops 7.1e-3 decode, 3.3-3.8e-2 at selecting outputs) | **S6b: adopted** (525ed9ba, DEFAULT CHANGE): it is the legacy direct-CUDA engine's own arithmetic; direct CUDA's Q1 on `sparse` 4.66x -> 1.02x, the goldens green on the A40, D33 cases and paired NLL PASS on glm-b (§7.9) |
| D63 | Direct CUDA decode (at most 16 rows, one rank): `attn_k_b` / `attn_v_b` products from the checkpoint's Q8_0 blocks with F32 operands (`ts_graph_grouped_q8_rows*`: each block's d * q exact, one fma chain a row), not the D19 F32 copies | **S6b: adopted** (525ed9ba, DEFAULT CHANGE): 0 relL2 against the F32 copies on the decode / uneven / greedy / spec scripts, 3.6-3.7e-2 on `sparse` / `steps-aligned` (near-tied selections flip); 17-18 us a product at 8K against 52 (nsys) |
| D64 | Direct CUDA's pipelined prompts: a chunk narrower than the device room's lone step now pipelines (the solo step compared with the room's rows only), and the family's rule on direct CUDA: none below 320 rows, 256-row chunks to 1,536, 512 to 3,072, 1,024 from there | **S6b: adopted** (8ca2127d, DEFAULT CHANGE), measured: prefill ~512 / 1K / 2K / 4K / 16K 588 / 805 / 1,111 / 1,376 / 1,251 tok/s against the legacy's 557 / 691 / 991 / 1,005 / 900 (one hold); the ABBA in §7.9 |
| D65 | A direct-CUDA layer split's devices give their cached large blocks back while idle (as one device's did, issue #383's trim), each device on its own thread, down to a lone prompt step's room; and §6.3's VRAM gate where the arms place the layers differently | **S6b: adopted** (c7e7d577, DEFAULT CHANGE, shared runtime code; direct CUDA only). **Coordinator 12-15: busiest-GPU + total when placements differ**: the busiest GPU's in-flight peak within the legacy's busiest x1.05 and the total over the GPUs within the legacy's total x1.05: 42.6 against 45.7 GiB, 166.8 against 159.2 (+4.8%): **PASS**. Per index (printed beside it): 42.6 / 42.1 / 41.8 / 40.4 against 38.4 / 37.8 / 37.3 / 45.7, GPUs 0-2 +11-12% from the runtime's 16K-prompt activations on its 13 / 11 / 11 / 10 split against the legacy's 12 / 10 / 10 / 13 |
| D66 | The listed sink attention reads no mask value per key for a row whose kept mask values are all zeros (`ts_graph_mask_cells_zero` sets the count's sign bit) | **S6b: adopted** (c38bea4f): bit for bit (the new test; the synthetic goldens' outputs unchanged); 180.5 -> 156.2 us a call in the A40 micro-benchmark (2,051 of 8,192 keys) |
| D67 | ggml_vulkan's pipelined prompt chunks: as ggml_cuda's (D42), none below 640 rows, 512-row chunks to 1,536 rows, 1,024 from there (the default 256 read every expert twice a ~512 prompt) | **S6b: adopted** (DEFAULT CHANGE), measured (the sweep in §7.9); ~512 TTFT unpipelined still above the legacy's (D48 open) |
| D68 | A recycled slot's recurrent states reset by zeroing their device copies where they live (`TSGgml_ZeroExistingDeviceCopies`: ggml's own `ggml_backend_tensor_memset` on each copy's buffer, any device count; ggml-cuda and ggml-vulkan), the host values cleared beside them in parallel, instead of clearing on the host and uploading every state whole (GLM-5.3 Flash's ~150 MB of KDA states: ~25 ms of each ggml_cuda layer-split prompt step, 60-88 ms on ggml_vulkan) | **S6b: adopted** (coordinator 12-15: device-side zeroing; shared code for every hybrid recurrent model; TensorSharp's native code, ggml unchanged). b38b5ed2, DEFAULT CHANGE. Every rank's cache is visited (a layer split keeps each stage's copies in its own device's cache: the first build zeroed rank 0's only, and the two-stage case caught it on both GPU pins). Bit for bit: `Qwen35RuntimeTests.ARecycledSlotsStatesZeroedOnTheirDevicesRunAsAFreshSlot` (zeroed == the host clear and upload == a fresh slot): glm-b ggml_cuda and ggml_vulkan, one stage and two, each through the device zero; the Mac (ggml_cpu, ggml_metal: no device zero, the old path, compared all the same) one stage; its two-stage case has one device there and returns without testing, not counted. The hybrid families' Mac classes passed (cpu 1,666 / 0 failed, metal 1,659 / 0) and the full Mac suites (below). First tried as an idle-time reset (pooled slots reset a layer a slice while idle): not adopted, a client that sends its next request at once leaves the engine idle a few ms, the reset never finished and the slice cost ~3 ms a request |
| D69 | ggml_vulkan's greedy stream gate (D48): the widest first parting 0.5724 nat at greedy-0 token 81 against the record's 0.44783 | **Coordinator 12-15: FAIL stands; cause: router top-8 near-ties at layers 19-23 around positions 79-82 (smallest gap 5.2e-5), not a TS op.** The router probe (§7.9 item 3): at layer 21, row 81 both backends select the same eight (gaps 0.0110 / 0.0133); they part at row 79 layer 21 (129 / 127, gap 5.2e-5), row 81 layer 23 (37 / 45, gaps 0.0332 / 0.0015) and row 82 layer 21 (100 / 55); with layers 19-23 tapped also row 79 layer 20, row 80 layer 19 (271 / 269, gap 0.00098), row 81 layers 20 and 22 (gaps 0.00019, 0.000066); the legacy Vulkan engine has no tap seam. No rule change, no waiver; the user decides at S10. **Waived by the user 2026-12-16** ("豁免Vulkan的差异，切到新实现": waive the Vulkan difference, switch to the new runtime): the widest first parting stays 0.5724 nat against the record's 0.448, caused by router top-8 near-ties at layers 19-23 (gaps down to 5e-5), the lane's quality gate passing (NLL ratio 0.99934, D48). ggml_vulkan left the hold list (S10b, DEFAULT CHANGE); its other gates had closed: decode, prefill 2K / 8K, C = 4, load and VRAM (D48), ~512 TTFT 0.955x and short 1.000x (S6c G1) |
| D70 | Hosts compile the inference code on a background thread while the startup model's weights load (`ModelLoadJit.StartWarmup`, TensorSharp.Core / .Runtime / .Models and the backend's assembly; not on cpu / ggml_cpu; stops on a failed load or exit; `TS_LOAD_PREJIT=0` off) | **Coordinator 12-15: approved** (8ecb3be2, 11c0e422; DEFAULT CHANGE for every host's startup; one row past S6b's D62-D69, renumber if it collides). GLM-5.3 Flash direct CUDA: the warm-up spent 781 of 1,373 ms in the JIT; ready 27.3-27.6 s against 27.8-28.6 (the legacy 26.1-26.6), the first request 561-634 ms against 848-913. Qwen3.5-9B Q8_0 on the Mac (warm loads, median of 3): ggml_metal ready 1.73-1.75 s against 1.76-1.77, the first request 203 against 285 ms; ggml_cpu (its warm-up computes on every core) 12.19 against 11.69 s, so the CPU backends do not start it. A GPU backend whose load is CPU-heavy (host experts) not measured. A failed startup load (a non-GGUF file, ggml_metal) stops it and the host exits in 0.6 s (exit 2); it is a background thread, so it never holds a process open. At the final head GLM-5.3 Flash's cold load stays **FAIL at 1.069x** (§7.9) |
| D71 | ggml_vulkan's stage boundaries: a whole-layer stage's rows reached the next stage through managed arrays (the plan's output read back, a clone, a fresh host tensor, the next run's upload: 16.5-25.8 ms a boundary of a ~512-row GLM-5.3 Flash prompt, ~60 ms a prompt; ggml_cuda's device hand-off takes 0.1 ms) | **S6c: adopted** (9b04e4f0, DEFAULT CHANGE; shared code for every family's ggml_vulkan layer split): `TSGgml_GraphHandOff` serves ggml_vulkan too. ggml-vulkan copies between two devices only through the host, so the kept output is read once into native host memory reused from one hand-off to the next (kept up to 256 MiB, largest first out) and the next stage's run uploads it as its input; ggml unchanged. ~512 TTFT 2,361.5 -> 2,233.9 ms against the legacy's 2,235.3 (1.056x -> 0.999x; V1, two rounds, 6 bodies a server); short TTFT unchanged. At the final code (G1, legacy / final / final / legacy x 2): 2,362.4 against 2,474.5 ms, 0.955x, PASS. Bit for bit: `StageHandOffTests`' new 2- and 3-device ggml_vulkan cases (vulkan pin 28 passed / 2 skipped), and the synthetic Qwen3.5 MoE's logits hashes at layer split 2 and 4 (Q1) |
| D72 | Direct CUDA's cold load (§6.2 load <= legacy x 1.05 cold; S6b ended at 1.069x, D70): the eagerly loaded tensors' page-cache prefault ran after the device setup | **S6c: adopted** (6543979a, DEFAULT CHANGE; shared StandardDecoderModel, single node only): the prefault starts on a background thread before BuildMesh and is joined before LoadWeights (quietly on a failed load). S6b's experiment: devices 0.5 -> 1.5 s, weights 2.7 -> 1.2 s, ready 0.55 s sooner. glm-c: L1 1.074x -> 1.043x (medians 17.41 against 16.69 s); **L2 at the final code 1.093x, FAIL** (17.53 against 16.04: the legacy loaded faster in that session; every final load slower than every legacy one); the load phases match the legacy's, the gap is the warm-up (~1.0 s against 0.10) and ~0.3-0.5 s of process start. Skipping the prefill warm-up (`TS_PREFILL_WARMUP=0`, 1.029x in L1) not taken (coordinator 12-16): one first TTFT (1,349 ms) past every legacy one. **Second part, 4f0dd50c (DEFAULT CHANGE; shared StandardDecoderModel and the CUDA executor):** each device's tensor executor loads its lazily loaded kernel modules (the flash-prefill kernels; the grouped MoE kernels where the model has experts) on a thread of its own beside the weight upload (`IGraphExecutor.PreloadKernels`); the warm-up's first stage runs had loaded them one device after another (153-175 ms a device). Lazy kernel loading itself is not the cost (`CUDA_MODULE_LOADING=EAGER` gave the same warm-up). **L3: 1.038x, PASS** (ready 16.63 against 16.02 s; first TTFT 645-748 against 998-1,099 ms). Test `Glm5NextRuntimeCudaPathTests.TheLoadPreloads*` (cuda pin; fails with the preload off) |
| D73 | ggml_vulkan prompt windows for GLM: the padded F16 window (`PadsPromptWindowsOnVulkan`, as LFM3) so ggml-vulkan's aligned flash-attention shader takes the prompt chunks (S6b's per-op profile: +31 ms over three ~512 prompts on the exact-length F32 window) | **S6c: not adopted** (experiment switch only): V1 ~512 TTFT 2,282.6 ms against the hand-off's 2,233.9 (1.021x against 0.999x), short TTFT 820.5 against 819.9: no gain on GLM |
| D74 | The routed experts' weighted sum emitted in the order ggml-vulkan fuses into MULTI_ADD (the legacy gets it from ggml_backend_sched's graph_optimize: 1,179 ADDs + 129 MULTI_ADDs against the runtime's 1,422 ADDs) | **S6c: not adopted** (experiment switch only): bit for bit (Q1: the synthetic Qwen3.5 MoE's logits hashes unchanged at layer split 2 and 4); V1 on GLM (with D73's padding) ~512 2,239.9 ms against the hand-off's 2,233.9, short 821.7 against 819.9: no gain. The synthetic layer split 4's prompt step read 24.2 / 28.9 ms against the hand-off's 31.9 / 34.5 (one sample a round, a small model: noisy); not measured further |
| D75 | ggml-vulkan's own graph_optimize called on the runtime's ggml_vulkan graphs (the runtime allocates and runs its graphs itself and called the backend optimizer only on Metal and CUDA) | **S6c: not adopted** (experiment switch only): slower and not bit for bit. V1 (with D73's padding) ~512 2,290.2 ms (1.025x), short 848.7 (1.096x) against the hand-off's 2,233.9 / 819.9; the synthetic Qwen3.5 MoE's logits hashes change (`35381C1A` / `D711BF63` against `A5CF3A3C` / `42B9BBAC`) |
| D76 | ggml_vulkan short TTFT after the merge of main (1.045x at the merged head, B3: legacy 782.4, b38b5ed2 785.1, 731f70ca 788.2, head 817.7 ms; the server's prompt time unchanged, TTFT less it +33 ms, one decode step): main's dbaad48c (#488) ends a reply's stream when its last token is drawn, before the step that forwards it, so a request sent the moment `[DONE]` arrives starts a step later | **Coordinator 12-16: no scheduler change** (main's trade: a reply ends a step sooner, its last token no longer waits for a forward nothing reads); recorded as a main-level shift, not a GLM regression. The short cell is re-gated with a 400 ms client gap (longer than a decode step; `glm53flash-prefill-sweep.py --gap-ms`, 80ccbd91) and each request's start-to-end time reported. **G1 at the final code: short TTFT 790.0 against 789.7 ms (1.000x), start-to-end 976.0 against 1,018.6 (0.958x), ~512 TTFT 2,362.4 against 2,474.5 (0.955x): PASS** |
| D77 | §6.3 host RSS at `--tp 4 --n-cpu-moe 4` (ggml_cuda, the serving bench's plain session; S8 recorded 7.2 against 14.6 GiB on glm-b, not attributed): the runtime peaked at 10.14-10.28 GiB against the legacy's 7.12 / 7.20 (R2, the legacy with `TS_GLM_VRAM_RESERVE_MB=1024` on this ECC box; bound 9.06), transient inside the ~2K / ~4K / ~16K prompts (1.4 / 2.7 / 3.1 GiB) | **S6c: fixed** (0ab909be, coordinator 12-16; shared native code): the transient was `moe_ffn_execute_on_cpu` - the host computation of a hosted layer's prompt rows, which tensor parallelism takes for every prompt width (D50's seam, `allow_device_stream = false`) - giving every intermediate of the layer's graph a place of its own, 2,752 MiB fresh each 4,096-row call (found with an allocation interposer's backtraces and smaps at the peak; the GC, glibc's reported totals and the GGML pools did not hold it). A graph allocator of the call's own now places them: **VmHWM 8.25 GiB, PASS** (transients 0.45 / 0.84 / 1.04 GiB); the arithmetic unchanged; every family's host-expert and expert-offload tests on the cuda pin 238 / 0 / 40; the new ggml_cpu test fails with the old allocation and passes with it. The DeepSeek V4.1 `--tp 4` fix (PR #494) uses the same seam (a shared win, not measured here) |
| D78 | KDA states' host pages after a device-zero reset (S6b's D68 wrote zeros into the host bytes beside the device zero; S8/S9's D54 had given those pages back on a lazy reset): the cuda pin's `AResetGivesTheKdaStatesHostPagesBackOnGgmlCuda(lazy: True)` found 72 of 72 pages resident (0 expected), at 731f70ca as at the merged head | **S6c: fixed** (8be41be8): `RecurrentState.TryGiveBackHostBytes`; `DeviceGdnState` gives its conv window's and backing's pages back where it resets lazily (ggml_cuda on Linux), and the device-zero reset calls it before writing zeros (other states and backends unchanged). Mac classes cpu 398 / 0 / 124, metal 394 / 0 / 122; the cuda pin at 8be41be8 (S6, chunk 9): the test passes; 731f70ca fails it as the merged head did (K1), so it was the feature branch's own, not main's |
| D79 | Suite failures at the merged head (cuda pin 17,512 / 8, vulkan pin at the final code 16,913 / 29) and `Glm5NextRuntimeHostExpertTests.ClampedHostExpertsMatchTheDeviceOnCuda(g5n, 0)` ("no route ran on the host"; passes at 731f70ca) | **S6c, classified** (each class alone on the head, 731f70ca and main 94e7ffdc; chunk 8 in the head's order on main): main's HostPinLifetime x2, Qwen35 DirectCudaTensorParallel / TradedOut, and on vulkan the 28 of S6b's run; order-dependent on main `GgmlZeroDeviceCopiesTests.ResidentState...` and `GgmlCudaSharedPrefillBf16Tests...(rows: 256)` (each passes alone on both trees, fails on main in chunk 8's order); the KDA pages (D78); at the final code 8be41be8 (S5/S6) also `DeepSeekRuntimeDsparkTests.WholeHostLayerPromptSpansTakeTheConveyorOnGgmlCuda` (K2: order-dependent - passes alone 3/3 and as a class on s6cf, s6c and s6cx; fails only after multi-device tests in the same process, the native conveyor declining once ggml's device count has latched past one; main-side confirmation pending), `PendingDeviceCopyTests.AFailedPreloadLeavesNoUnwrittenDeviceCopy` and `Qwen4ExpRuntimeTests.SingleSlotGdnRegionsPreserveQwen4DecodeAndContinuation` (K3: order-dependent on main - each passes alone, fails in its chunk's class order on 94e7ffdc). None new. The host-expert test: **the merge's**, main's 2826c9fe1 (#488's branch, "DeepSeek V4.1's clamped host experts on the doorbell, staged and grouped expert paths"): direct CUDA no longer sends a clamped layer to its generic path (the host computing every host route), so the GLM test's census (host routes > 0, D7's old contract) no longer held. **Coordinator 12-16: a test-only change** (87b9061b): the census asserts #488's contract as DeepSeek V4.1's own test does (doorbell calls > 0, no generic-path call, a host-expert op), the row bounds unchanged. The cuda pin (the class alone, s6cx): 6 passed / 3 skipped; the direct-CUDA case ran 6 doorbell calls, 0 generic-path calls, 0 host routes and 3 device-staged layers, its hosted rows bit for bit the device's on all five rows, the binding clamp moving each by 7.6e-2..1.14e-1; Mac cpu 5 / 0 / 4, metal 4 / 0 / 4 **K2 main-side confirmation (glm-c, 2026-12-16, main before #494, `trees/main`):** `DeepSeekRuntimeDsparkTests.WholeHostLayerPromptSpansTakeTheConveyorOnGgmlCuda` fails on main in a mixed class run (`/workspace/ts/dsv41-tp4/suites/classes-main.log`: the DeepSeek / placement / tensor-parallel / host-expert filter, 1,501 tests, after multi-device classes) and passes alone (`conveyor-alone-main.log`, 1 / 0) and in its own class (`dspark-class-main.log`, 61 passed / 0 failed / 36 skipped): the ggml device-count latch, order-dependent on main as on the branch (local validation evidence, not committed) |
| D80 | The switch with a hold list: what a held lane builds, and the contract while lanes are held | **Built (99abe7c0, DEFAULT CHANGE)**: the descriptor declares `ServingContract.SharedRuntime(true)` (its seven `KnownGaps` rows closed) and builds the runtime family; `GlmDsaArchitecture.LegacyHolds` (code only) keeps a lane on the legacy wherever the legacy's own contract serves the load (`LegacyFlashDescriptor`, not registered), one note at load; what only the runtime serves on a held lane builds the runtime (no legacy to keep). While a lane is held the contract claims more than its held loads do (continuous batching on `cuda`: the legacy engine takes turns); the loader refuses nothing the legacy served, and S11 removes the difference. The legacy is reachable otherwise only through the oracle seam `CreateLegacyModel` (tests); `Glm5NextRuntimeHost`'s seam lifts the holds for S6c's gate runs **Coordinator 2026-12-16: `--backend cuda` released** (its cold-load gate closed, S6c D72 / L3: 1.038x); the holds left are ggml_vulkan (D69, the user's waiver) and multi-node ggml_cuda (D81). **2026-12-16: ggml_vulkan released** (the user waived D69); the hold left is multi-node ggml_cuda (D81) **2026-12-17: multi-node ggml_cuda released (S10c), the list empty. S11 deleted the hold list, `LegacyFlashDescriptor`, the oracle seam and the legacy itself (668b0a788, 2b3c8efd6; [§7.12](#712-s11-status-the-legacy-deleted)): the contract and the loads now agree on every lane.** |
| D81 | Multi-node ggml_cuda (`--tp-node-id`/`--tp-peers`) after the switch: the runtime's multi-node path was never run on GLM (D56) | **Coordinator 2026-12-16: held** (untested is not passing); S10 runs it as two local nodes on the 4x A40 (two processes of 2 GPUs, loopback peers, both arms, layer split and TP): the greedy cases, a 5-chunk paired NLL, prefill 2K and decode (one ABBA round), clean shutdown; released if it passes, held with the cause if not. **S10 run (two local nodes on glm-c, two A40s each, loopback peers; the runtime through Glm5NextRuntimeHost, the legacy main 94e7ffdc's hosts).** The runtime's nodes refused the load at first (the family's weight check asked every node for the embedding and the head: fixed, 565c6399, with a two-node test bit-equal to one device). Layer split (`--layer-split 2` a node): the runtime's greedy streams equal its own one-process `--layer-split 4` streams 8 of 8 (both rounds), as the legacy's equal its own 8 of 8, so the local lane's D33 cases (PASS, S6) carry over; the 5-chunk probe NLL (1,024-token prefill + 255 teacher-forced decode steps a chunk, 1,275 targets) legacy 11.634 against runtime 11.538, ratio 0.9918, t -1.12, argmax agreement 0.922 (non-inferior; SE 0.7%, so the 0.3% bound set for 20 x 4,608 does not discriminate here); decode 32.74 / 32.97 against 32.29 / 32.34 tok/s (PASS); **prefill ~512 513 / 501 against 557 / 560 (0.90x) and ~2K 740 / 766 against 968 / 970 tok/s (0.78x): FAIL**; shutdowns clean (every worker exited within 1 s, GPUs back to 0 MiB). TP (`--tp 2` a node, 4 global ranks): runtime decode 40.7 / 41.7, prefill ~2K 392 / 403 tok/s, 5 probe NLL chunks completed, clean shutdowns; its streams part from its one-process `--tp 4` (2 of 8 identical: another sum order); the legacy's loads were refused at the defaults on these ECC A40s (its VRAM estimate), re-run with the reserve queued (glm-c jobM5). **Verdict so far: held** (layer split: prefill over nodes 0.78-0.90x; TP: legacy arm pending). **S10b (2026-12-16): still held.** Prefill, decode, NLL, streams, shutdown and TP pass after D90-D92 (layer split prefill ~512 0.985x, ~2K 1.18x, decode 1.03x, NLL 1.0016; TP 2.0-2.2x, NLL 0.986, D93); the time to the first token fails §6.2's bound (~512 1.028x, short 1.097x with D94's fix; the coordinator ruled it a gate): a release (6dd7d509) was reverted (90092a3e). Open: D94 **S10c (2026-12-17): released (DEFAULT CHANGE).** The last open gate, the time to the first token over the nodes (D94), passed after D95-D97 (G1 x 2 on two local nodes: ~512 0.974x, short 1.020x, bound legacy x 1.02 + 5 ms; ~512 prefill 1.011x); `LegacyHolds` and `Glm5NextDescriptorSwitchTests.HeldLanes` are empty, and S11 deletes the list with the legacy. Speed at the release candidate (one ABBA round, back to back): ~512 prefill 1.03x, ~2K 1.21x, decode 1.05x the legacy's |
| D82 | TensorAgent's K/V bytes a token for GLM-5.3 Flash (12 x (512 + 128) x 2 = 15,360, an estimate) | **Corrected** to the runtime's trunk rows 11 x (512 + 256) x 2 = 16,896 (de39bb9e; the K = V latent and the pooled indexer's key and gate on the 11 MLA layers, D25; the NextN block's own rows only when drafting); the load line on glm-c to confirm |
| D83 | The VM drivers' legacy arm after the switch (the shipped server in the same tree now builds the runtime on ggml_cuda) | `glm5next-serving-vm.sh` / `glm5next-vision-vm.sh` take the legacy's server from a pre-switch build (`--legacy-dll`); the bench's arms name their trees |
| D84 | The Mac synthetic end-to-end run's reuse rows | Recorded, not gated: the seeded weights emit bytes that are not UTF-8 (U+FFFD after decoding), so a client's echo of a reply re-tokenizes differently and the next turn reuses only up to it (or nothing for a recurrent stack without a checkpoint there); real-weight reuse through the same surfaces is the gate (VM) |
| D85 | NextN under `--tp`: the draft layer restarted after the prompt (per-rank steps did not hand it their rows: DraftLayerSelfCatchUp was off under per-rank graphs, the engine prefilled plainly), so `--tp 4` accepted 39% / 40% (free text / a quoting prompt) against `--layer-split 4`'s 50% / 93% (the legacy has no Flash NextN on any lane) | **Fixed (76812d74, shared runtime code: every family with an MTP draft layer under `--tp`)**: a followed per-rank step asks the ranks for its final rows (CaptureFinal) and the draft layer takes them in a step of no rank after them (FollowDraftAfterRankedStep, a whole graph's EmitDraftFollow pairing). Test `TheNextNHeadReadsThePromptUnderTensorParallelism` (engine, managed, F32): tp 2 drafts as one device (60 drafts in 22 windows; 57 in 21 before). Mac speculation / draft / TP classes of every family: cpu 1,551 / 0 / 247, metal 1,497 / 0 / 272. Real-weight acceptance after the fix (glm-c, the shipped server, free text / the quoting prompt): `--tp 4` 45% / 80% (39% / 40% before), `--tp 4 --n-cpu-moe 4` 50% / 80% (43% / 45%), `--layer-split 4` unchanged 50% / 93%. The quoting prompt's greedy stream is the same at both placements (n-gram accepted 18 of 27 at each), so the rest of the gap is the head's under per-rank graphs: the rank-summed features' rounding at near-tied drafts, or the unchained draft steps there (`SupportsDraftChain` is off under per-rank graphs); not chased in S10 (the legacy has no NextN to hold it to) |
| D86 | §6.3 host RSS at `--layer-split 4` on ggml_cuda (S10's bench, one round: 4.3 against 2.0 GiB, bound 3.6; S9 had 2.75 on glm-b) | **S10b: reproduced, attributed, fixed (D87, D88); gate PASS.** The PR head 4.33 GiB (S10 4.32), peak in the C = 4 phase; file pages equal to the legacy's (0.45: not the prefault or the GGUF pages; no mmproj in the plain session). At the peak: page-locked stage-link buffers 0.79, the KDA states' host pages 0.46 (transient), the GC 0.95 committed, glibc's arenas 1.0 + 0.35. Bisect through the validation host: 731f70ca (S9 + S6b) 4.76, 14be0168 (+ main 53abac17) 4.77, 8be41be8 (+ S6c) 4.35, the head 3.98: no merge after S9 + S6b raised it; S9's 2.75 is glm-b's (box) or S6b's (D70's JIT; not separable now). D70 measured: ~0.1 GiB at load, unchanged. Same session L/R/R/L (ABBA x 3): the PR head 3.41 / 3.89 (3.28) against the legacy's 2.05 / 2.05: FAIL; with D87, D88 and D89's warm-up 3.42 / 3.19 (3.40): **PASS** (bound 2.05 x 1.05 + 1.5 = 3.65). Run to run the runtime's peak moves by ~0.2-0.5 GiB (which C = 4 requests share a step, what the GC holds); every fixed run peaks below the bound, the closest 0.23 under it |
| D87 | ggml_cuda stage links' page-locked buffer (`tsg_cuda_rows_hand_off`): sized to twice the widest hand-off seen, never shrunk | **S10b: adopted (1fd68d36, DEFAULT CHANGE; TensorSharp-owned native code, ggml unchanged).** At most 64 MiB a link (a 1,024-row GLM chunk still one copy); a wider hand-off crosses in slices through the buffer's two halves, each slice's copy down waiting on the source's stream for the copy up out of its half two slices before (no host wait). glm-c plain session: VmHWM 4.33 -> 3.46 GiB, `/dev/zero` at the peak 808 -> 232 MiB, shmem 0.59 flat (1.15 after C = 4 before). Test seams `TSGgml_TestStageStagingCap` / `Census`; `StageHandOffTests.HandingStageRowsInSlicesThroughABoundedStagingBufferIsTheHostsHandOffBitForBit` (a 1 KiB bound, two GPUs: bit for bit, no link past the bound); cuda pin StageHandOffTests 34 / 0 / 2. Shared: every family's ggml_cuda layer split. Direct CUDA's `CudaStageLink` sizes its buffer to the rows (no doubling) and is unchanged |
| D88 | A slot's growth through the host brought the slot's recurrent states to the host (`SyncToHost`) though a growth only copies its cache rows: each admission that grew an empty pooled slot downloaded its zeroed KDA states (136 MiB a slot, resident until the next reset) | **S10b: adopted (6cd03536, DEFAULT CHANGE; shared runtime code).** Found by a call-site census of the host writes in a diagnostic tree (never committed): `SyncToHost < EnsureSlotCapacity < EnsureSequenceSlotHere`, the only writer, 706 MiB a burst. `SyncGrowingSlotToHost`: on GGML's CUDA and Vulkan executors (device copies kept by host address) a growth brings only the cache rows down; the states stay on the device as `TryGrowSlotOnDevice` keeps them, the slot stays device-dirty; elsewhere as before. KDA pages resident at the peak 471 -> 34 MiB. Test `Glm5NextRuntimeMemoryTests.ASlotsGrowthLeavesTheKdaStatesOnTheDeviceOnGgmlCuda` (the old sync as the reference: rows bit for bit, 0 resident pages against some); cuda pin 107 / 0 / 7, vulkan pin 91 / 0 / 16; Mac recurrent families' classes cpu 1,477 / 0 / 369, metal 1,488 / 0 / 356 |
| D89 | §6.2 prefill ~512 at `--layer-split 4` (S10's one round 0.979x; S6's ABBA x 3 on glm-b 642 against 641) | **S10b: one cause fixed (7099ebe1, DEFAULT CHANGE; GLM-5.3 Flash family code); the rest reported (coordinator decides).** The bench (back to back, J4 after the fix): 0.982 / 0.969 / 0.966 (J1 before: 0.937 / 0.969 / 0.985), FAIL. Fixed: over ggml_cuda layer-split stages the warm-up runs the widest one-step prompt (639 rows, one short of `GgmlCudaPipelineFromRows`) instead of 2,048 tokens in 512-row chunks, so a session's first 513-639-row prompt no longer grows the arenas in its step (the bench's 515-token body 0.94-0.95x -> the legacy's rate; the warm-up 1,622 -> 1,024 ms, cold load sooner); test `TheWarmupLeavesTheArenasSizedForTheWidestOneStepPromptOverCudaStages` (fails with `TS_PREFILL_WARMUP_LEN=2048`). With a 400 ms client gap (fresh servers, ABBA x 3, P11): 0.989 / 0.979 / 0.989, TTFT at parity (925-936 against 927-932 ms). Remaining: back to back one decode step of TTFT (main dbaad48c, D76's trade) and 25-110 ms a step of host work between the four sequential stages (emit 0.7-2.9, build 0.6-33, launch 6-23 ms a stage; ~1 gen2 GC a stage), the next stage launched after the previous one's device work: the same host-side cost the multi-node TTFT hold shows, for a stage of its own. Host CPU per ~512 prompt at the legacy's rate (one spinning thread). Ruled out: K-length alignment (padding to 256 under a wider mask: no gain), cgroup throttling (none during J4 / P11), the stage hand-off (whole copies at ~512) **S10c: PASS** (D95-D97): the host work between the stages was the previous stage's graph free waiting for the device (D95); release candidate against the legacy, ABBA x 3: back to back 1.023 / 1.024 / 1.026, with the 400 ms gap 1.024 / 1.021 / 1.021, ~512 TTFT 0.983x and 0.964x |
| D90 | Multi-node layer split prefill: S10's runtime ~512 0.90x and ~2K 0.78x the legacy's | **Fixed (44afeb05, shared runtime code: every graph family's multi-node layer split; DeepSeek V4.1's classes and multi-node tests pass)**: `PipelinesPrompt` refused any node count above one, so a prompt step ran through one node's stages, then the next's. `RunPipelinedChunks` now runs on every node over its own stages, the first stage taking each chunk from the previous node, the last handing each on as its wavefront ends, the chunks in order. What only a node knows (executor, host experts per stage) and `TS_PIPELINED_PROMPT` / `TS_PIPELINED_CHUNK` are voted over the nodes at load; direct CUDA's nodes keep whole steps; a multi-node pipeline keeps the scheduler's lone-prompt steps. The chunks are one process's chunk after chunk (managed tests bit-equal to one device; two ggml_cuda processes bit-equal on the cuda pin). ~2K 740-766 -> 1,123-1,150 tok/s (legacy 944-974) |
| D91 | A multi-node node's routed experts were not uploaded at load (`CollectDeviceExperts` refused any distributed layer split): bound by the first step from the mapping | **Fixed (55f72ef6, shared runtime code)**: each node uploads its own layers' experts at load, each stack on its local stage's device, read from the model files. GLM-5.3 Flash over two nodes: warm-up decode 46-80 s -> 0.5-0.9 s, ready 62-112 -> 12.9-13.9 s (legacy 17.3-17.9), peak RSS 66.5 -> 1.84-1.86 GB (legacy 1.81-1.83) |
| D92 | The receiving node's hand-off: a fresh 32 MB array and a copy into a fresh tensor (GGML's host pool returns buffers past 8 MB on CUDA), 21-71 ms for a ~512-row step | **Fixed (44afeb05)**: a stream-only hand-off goes from the stage's output as it is and is received straight into the stage's tensor (`ILayerSplitGroup.Receive(Span<float>)`); a prompt's hand-offs of up to 1,024 rows land in one tensor kept on the node's first stage. Receiving node: 398-row hand-offs 26-68 -> 10-12 ms, 512-row chunks 13-50 -> 12-22 ms |
| D93 | Multi-node TP: S10's legacy arm never loaded at the defaults or with `TS_GLM_VRAM_RESERVE_MB=1024` at 20,480 (40.1 GiB of weights a rank) | **Measured at MAX_CONTEXT 4,096, both arms**: runtime 2.04-2.18x the legacy's decode and prefill, NLL ratio 0.986 (t -1.86): PASS. Ready 1.29x and peak RSS 1.38x the legacy's (within §6.3's 1.5x) |
| D94 | Multi-node TTFT (coordinator 2026-12-16: a gate, §6.2's bound legacy x 1.02 + 5 ms, S6c G1's protocol) | **Part fixed (0db72864, shared runtime code)**: a node reset a recycled slot's recurrent states on the host and rewrote every device copy for each request (`ResetStatesInPlace`'s device zero skipped distributed layer splits): SlotOpEnsure median 46.9 -> 2.3 ms (driver) and 52.4 -> 2.7 ms (worker), test `ARecycledSlotsStatesAreZeroedOnEachProcesssDevicesOnGgmlCuda`. **Still FAIL after it** (G1, 2 rounds): ~512 1,000.3 against 973.3 ms (1.028x), short 265.6 against 242.2 (1.097x). Measured cause (open): a short prompt's forward over nodes takes 196-198 ms against the legacy's 163 (one process, same build: 180.6 against 166.8; S6b: 156 against 154): each node's host-side stage work is 2-3x what one process spends (emit 1.1-5.4 against 0.4-0.7 ms a stage, build 1.1-4.5 against 0.4-0.9, the first stage's kernel launch 15-21 against 5-8 ms) while replayed decode steps take the same 30 ms; a ~512 body of a new row count also pays new graph builds (worker 38 + 18 ms, driver 21) and a slower node receive (97 against 22 ms). Not contention between the two processes: sampled a second at a time over 16 short prompts (`top -H`), each process's engine thread used 20-45% of a core and nothing spun (the same in one process); the remaining suspect, not established, is the cores' clock (each node's cores idle half of every step; the VM reports its cores at 31% of their maximum). Next: build each stage's graph while the previous stage or node computes, and keep prompt stage graphs across steps, so a node's step does less host work (the probes: `s10b/instrument*.py`, VM only) **S10c: PASS.** The rest of the cause was a step's host work: each stage's graph free waited for its device work before the next stage was traced (D95), and the receiving node traced and built its first stage after the hand-off arrived at an idle core's clock (D96; both nodes' threads at 800 MHz at every mark of a short step, `schedutil` on glm-c). Release candidate against the legacy, G1 x 2: ~512 TTFT 957.1 against 982.4 ms (0.974x, per round 0.974 / 0.977, bound 1,007.1), short 250.2 against 245.2 (1.020x, per round 1.029 / 1.008, bound 255.1); ~512 prefill 1.011 / 1.010 |
| D95 | §6.2 ~512 prefill at `--layer-split 4` (D89: back to back 0.966-0.982x) and the multi-node TTFT (D94): 25-110 ms of host work a ~512 step on the critical path, each stage launched only after the previous stage's device work | **Fixed (23bde70e, shared runtime code: every family's layer split).** A probe tree (never committed: per stage wall and thread-CPU time, the core and its clock, GC) found the wait: `TryRunStagedGraphStep` freed each stage's one-shot graph right after its run, and on ggml_cuda that free releases the graph's packed inputs' device and page-locked buffers (`cudaFree` / `cudaFreeHost`), which waits for the device, so the host spun until stage s finished before it traced stage s + 1 (30-41 ms a stage of a short prompt, 194-208 ms of a ~512-row one; wall = thread CPU). The stage graphs are freed after the step's last stage ran. Probe (one process, one arm, gap 400 ms): a short step 182 -> 169 ms, a ~512 step 872 -> 831 ms. Test `StageHandOffTests.AStagedPromptStepFreesItsStageGraphsAfterItsLastStage*` (managed, two and three ggml_cuda GPUs: the old order freed every earlier stage's graph first, the new none; bit for bit) |
| D96 | Over nodes the receiving node traced, compiled and launched its first stage after the hand-off arrived, at the idle clock of a thread that slept in the receive | **Fixed (722f460c, shared runtime code: stream-only hand-offs).** A prompt step's first stage on a node that takes the stream alone (no carry, no stage extra; `HandsStageExtra`, DeepSeek V4.1 true) takes the node's landing tensor before the hand-off, traces and builds, and receives just before its run (`RunTraced`'s `beforeRun`). Test `Glm5NextRuntimeTensorParallelTests.AReceivingNodeBuildsItsFirstStageBeforeItsHandOffArrives` (two managed nodes: built first once, none in the old order; both bit-equal to one process) |
| D97 | GGML stage outputs kept on the device still got pinned host arrays: 33.5 MB a ~512-row GLM stage, zeroed when reused (the first stage's compile 9.0 ms), 103 MB a step, about one gen2 collection a stage | **Fixed (15d06c37, GGML executor + graph IR).** `GraphStep.HandOffOutputs` marks them on the program (`GraphProgram.DeviceOutputs`, in the signature); the GGML executor compiles them without host memory and fails a run that would read one back. A ~512 step allocates 7 MB, the first stage compiles in 0.9 ms, gen2 7 -> 2 over seven steps. `StageHandOffTests`' GGML cases assert the skip beside their bit-for-bit logits |
| D98 | §9 kept `TS_GLM_TP_GRAPH_OPTIMIZE` for glm-dsa's TP | **Coordinator 2026-12-17 (A1): removed** (19265b210). Only `glm_tp_graph_optimize()` read it, and only the segmented rank-graph builder (`rg.tp_fused`) called that; `m->tp_fused` was set only under `hp.g5n && m->parallel()`, so glm-dsa's `--tp` always ran the combined scheduler (its tp 2 probe hashes are unchanged, S11). §9 was wrong for this one name; no other variable lost its last reader |
| D99 | Kernels of the shared direct-CUDA modules whose last caller was the deleted engine | **Coordinator 2026-12-17 (A2, and its 3c): Flash-specific kernels go with their module's PTX regenerated; generic ones and the shared PTX modules stay, listed.** Only `tensorsharp_glm_kernels` was Flash-specific, and it was its own module (deleted whole, no regeneration). The `Dsv4Kernels` wrappers that lost their last caller are DeepSeek V4's kernels (`Attention`, `Embed`, `Gemv`, `Hc*`, `MoeSelect`, `TopK`, the `Decodes*` probes) and stay with `tensorsharp_dsv4_kernels.ptx` unchanged. **Dead code for a follow-up:** `ts_dsv4_attention_f32` has no caller at all now, its mode 4 (GLM-5.3's pooled cells) included; removing it means regenerating the shared 54-entry module, which the clean-up of DeepSeek's dead kernels should do as a whole |
| D100 | The frozen goldens name the deleted producer (`GlmDsaModel (legacy)`, `GlmCudaEngine`, `GlmNextVisionEncoder`, `TSGgml_GlmVisionEncoderF32`) | **Coordinator 2026-12-17 (A3): records, kept byte for byte** and exempt from the deleted-names grep; each Fixtures/Glm5Next README says the producer was deleted at S11 (with the commits) and the files are frozen |
| D101 | Ported tests on the 16-wide-KDA synthetic fixtures (`WriteGlm5NextTpFixture`) and ggml_metal | ggml-metal's `GATED_DELTA_NET` takes heads of a multiple of 32 (bb877c0c, `ggml-metal-device.m`), and the runtime family aborted the process there at the first graph; the published checkpoint's KDA heads are 128 wide (`glm5-next.kda.head_dim` of UD-Q3_K_XL, read on glm-c), so real use was never affected. **Coordinator 2026-12-17: an abort is a bug.** S11: `Glm5NextRuntimeModel` refuses such a checkpoint on ggml_metal at load (`NotSupportedException`: one line, exit 2 in the hosts; `GlmLoadRefusalTests.TheRuntimeOnGgmlMetal_RefusesKdaHeadsNotAMultipleOf32`, which also loads the 32-wide variant); the fixture writer takes `kdaHeadDim` (default 16, bytes unchanged) and the ported tests write 32-wide heads in the lane that pins ggml_metal, so they run there instead of skipping (ggml_cpu, ggml_cuda and ggml_vulkan keep 16) |
| D102 | glm-dsa inputs only the Flash code had handled | **S11: refused, glm-dsa's results unchanged; coordinator 2026-12-17: accepted, each with a test** (`GlmLoadRefusalTests`). `GlmDsaModel` and the native loader refuse a `glm5next` file (one line: it runs on the shared runtime) and a glm-dsa file without RoPE dimensions (it reached the deleted NoPE branches; the fixture `WriteWithoutRope`). `GlmDsaModel` no longer implements the vision interfaces it carried for Flash: `--mmproj` with glm-dsa is ignored as for every text-only family (its "has no vision tower; ignoring mmproj" line went with them; coordinator: accepted, not restored) |
| D103 | Generic helpers that lost their last caller with the legacy | **Coordinator 2026-12-17 (3a, 3b): deleted, as legacy code under the user's rule.** `CudaWeightArena` (the direct engines' uploader; no caller in any model): the class went, its file keeps the shared weight descriptors (renamed `CudaWeightDesc.cs`), and `TS_LOAD_THREADS`, `TS_LOAD_CHUNK_MB`, `TS_LOAD_STATS`, read only by it, joined the removed-names registry (the `TS_DSV4_LOAD_*` entries that pointed at them now give the same advice; the DeepSeek eng profile and `run-parallel-case.py` stopped setting them). `layer_partition.h` (the DeepSeek / Mistral multi-node byte balancer; nothing includes it) and its unit test and CMake target |

## 9. Options and settings

No CLI flag is GLM-specific; the generic flags keep their spelling (`--backend`, `--tp`, `--layer-split`, `--tp-node-id`/`--tp-peers`,
`--n-cpu-moe`/`--cpu-moe`/`--cpu-moe-threads`, `--spec`/`--spec-type ngram`/`--spec-draft`, `--mmproj`, `--think`). Environment
variables, at S11 ("removed" = an entry in `RemovedCliFlags.RemovedEnvironmentVariables` naming the replacement, once no source
file reads the name; "stays (glm-dsa)" = still read by the native executor for glm-dsa, docs updated to say Flash ignores it):

| Variable | Action at S11 | Replacement / advice |
|---|---|---|
| `TS_GLM_PERF`, `TS_GLM_GRAPHS`, `TS_KDA_SCAN_R4` | **removed at S11** (19265b210) | direct-CUDA engine observers/selectors: the runtime's node profile; the executor picks the faster kernel per device (measured) |
| `TS_GLM_NATIVE` | stays (glm-dsa) | Flash: "GLM-5.3 Flash runs on the shared runtime on every backend" |
| `TS_GLM_UBATCH` | stays (glm-dsa); Flash ignores it | the runtime's prompt step width (D4), `TS_SCHED_*` budgets |
| `TS_GLM_THREADS` | stays (glm-dsa) | Flash: `TS_CPU_THREADS` / the ggml CPU thread setting |
| `TS_GLM_TP_SHARD`, `TS_GLM_TP_OVERSUBSCRIBE` | stays (glm-dsa TP); Flash's segmented TP and its NCCL setup are deleted | Flash: `--tp N` on the runtime |
| `TS_GLM_TP_GRAPH_OPTIMIZE` | **removed at S11** (19265b210; this row said "stays (glm-dsa TP)" until S11, D98) | only the segmented rank-graph builder read it, and only GLM-5.3 Flash enabled that builder; Flash: `--tp N` on the runtime |
| `TS_GLM_DEBUG(_LAYERS)`, `TS_GLM_TRACE`, `TS_GLM_BD_DEBUG` | stays (glm-dsa) | Flash: the runtime's node profile / `ForcedLogitProbe` |
| `TS_GLM_SLOT_HEADROOM_MB`, `TS_GLM_PLAN_SLOTS`, `TS_GLM_GRAPH_CACHE`, `TS_GLM_NODES_PER_LAYER`, `TS_GLM_VRAM_RESERVE_MB` | stays (glm-dsa) | Flash: runtime slot sizing, `GpuMemoryBudget`, graph caches |
| `TS_GLM_MOE_MMAP`, `TS_GLM_LOAD_CHUNK_MB`, `TS_GLM_LOAD_THREADS`, `TS_GLM_OP_OFFLOAD` | stays (glm-dsa) | Flash: the shared loader (`TS_LOAD_*`) and expert placement |
| `TS_TEST_GLM_NATIVE_HOOKS` | stays (glm-dsa hooks); the KDA snapshot fault hook went at S11 | - |
| `TS_TEST_FREEZE_GLM5NEXT_GOLDENS`, `TS_TEST_FREEZE_GLM5NEXT_VISION_GOLDENS`, `TS_TEST_FREEZE_GLM5NEXT_BACKENDS` (S0 / S7 writers) | died with the writers at S11 (2b3c8efd6; test-only names, no registry entry) | the frozen files are the record |

If the coordinator prefers removing every `TS_GLM_*` from Flash's reach by name (a Flash-specific refusal when set with a
`glm5next` model), that is a startup warning in the host, not a removed-name entry (the names stay valid for glm-dsa).

## 10. Tests

At S11 every row below was carried out ([§7.12](#712-s11-status-the-legacy-deleted) lists what died, what was ported and what was
re-pointed).

| Class(es) | Today | After |
|---|---|---|
| `Glm5NextFrozenGoldensTests` (S0) | files, token consistency, spreads, legacy self-checks | + `Runtime*MatchesFrozenLegacy` per lane from S2 (a `Glm5NextRuntimeGoldensTests`); the legacy self-checks and the writer go in S11 |
| `Glm5NextSpeculativeRollbackTests`, `Glm5NextVerificationWidthTests`, `Glm5NextSpeculationEligibilityTests` | legacy managed + native | **port** to the runtime family (lossless, verify rows == sequential within the executor's row invariance, refusals) |
| `Glm5NextDistributedTests`, `Glm5NextNativeTensorParallelTests` | native TCP stages / rank partition | **port** (runtime multi-node and rank partition on the synthetic fixtures) |
| `Glm5NextCudaEngineTests`, `Glm5NextNativeSnapshotBoundaryTests`, `CudaF32GemmPrecisionTests` GlmEngine rows | direct CUDA / native internals | **die**; the runtime's CUDA lane takes the frozen goldens |
| `GlmTruncateRefusalTests` | both archs | glm-dsa rows stay; Flash rows rewritten for the runtime (checkpoint rewinds) |
| `ServingContractConformanceTests`, `PrefixCacheFamilyCoverageTests`, `KvStateFingerprintNonEmptyTests`, `TensorParallelSupportGateTests`, `DistributedNativeArchitectureGateTests`, `ExplicitModelParallelismTests`, `GgmlBackendPinGateTests` | lists / Flash rows | **edit at S10/S11** |
| `Qwen4ExpPrefillKernelTests` (GlmKernels reference), `CudaKernelAvailabilityTests`, `CudaMoeQ5_1ExpertTests` | reference the GLM module | **re-point** before S11 (the KDA reference becomes the managed host loop or the executor's KDA scan) |
| host-side (`Glm5NextReasoningEffortTests`, `Glm4TokenizerParityTests`, template/parser rows) and glm-dsa classes | - | **stay unchanged** |
| `GlmDsaSyntheticModelBuilder` | fixtures | **stays** (`WriteGlm5NextCudaFixture` is the runtime's production-width fixture) |

## 11. Hardware, risks and open questions

* **Mac** (M5 Pro 48 GB): every synthetic lane; no real checkpoint fits (D2). Heavy jobs serialize through the session's Mac lock.
* **What the real-weight baselines need.** Weights only, before KV and graphs: UD-Q4_K_XL 186.0 GiB, UD-Q3_K_XL 137.4 GiB,
  UD-Q2_K_XL 101.3 GiB, + mmproj-BF16 1.1 GiB. An A40 (46,068 MiB) leaves ~41-42 GiB per device after the legacy's 3 GiB
  `TS_GLM_VRAM_RESERVE_MB` and CUDA context. Per legacy placement, UD-Q4_K_XL:
  * **ggml_cuda `--layer-split N`:** 186 / N GiB a device + KV/graphs. 6x A40 is the recorded box (`docs/models/glm.md`: a 1,034,240-token
    context fitted under `--layer-split 6` on six A40s; the quant is not stated there); 5x A40 fits by weight (37.2 GiB a device) with a small context (estimate); 4x A40 (46.5 GiB a device) needs
    `--n-cpu-moe` (~25-30 GiB of experts on the host; estimate).
  * **ggml_cuda `--tp N`:** each rank holds 1/N of the sharded weights plus every replicated tensor (HC, indexer, router, norms,
    dense layers, shared experts, embedding; the head on rank 0) and a full-length KV. From the UD-Q2_K_XL record (52.5 GiB a
    rank at `--tp 2` for 101.3 GiB: ~4 GiB replicated), UD-Q4_K_XL needs ~31 + 5-8 GiB a rank at `--tp 6` (the docs record 143,872
    tokens fitted under `--tp 6` on six A40s, quant not stated) and does not fit `--tp 4` (~47 + 5-8 GiB a rank) without `--n-cpu-moe` (which
    takes the combined-scheduler fallback, not the segmented path). Estimates; the load's own refusal message (it names the per-rank bytes) is the authority.
  * **direct CUDA (`--backend cuda`, layer split only):** every routed expert in VRAM (no `--n-cpu-moe`), + ~3 GiB of F16
    prefill weight copies: **6x A40** recorded; 5x A40 marginal (unknown); 4x A40 impossible.
  * **Host:** RAM >= the file for a warm page cache (the loaders read through it; the legacy's cold-load figures assume it), so
    **>= 200 GB for UD-Q4_K_XL** (more with host experts: the mapped experts stay resident); disk >= 200 GB for the file +
    ~140 GB if UD-Q3_K_XL is kept beside it + mmproj + two builds and logs: **~400 GB**.
  * **The campaign's box** (4x A40 46,068 MiB, 96 cores under a 32.3-CPU quota, 200 GB cgroup, 1 TB NVMe overlay, CUDA 13.2,
    driver 595; pairs SYS, no fast P2P) holds every legacy layer split at UD-Q3_K_XL (D6); **`--tp 4` loads only with
    `TS_GLM_VRAM_RESERVE_MB=1024`** (measured, §5.2: the loader's estimate is ~4.7 GiB a rank high and refuses at the defaults;
    loaded, a rank keeps 8.0-8.7 GiB free). UD-Q4_K_XL on that box runs ggml_cuda with `--n-cpu-moe` only.
* **Risks.** (1) KDA prompts: upstream ggml-cuda's chunked MMA GDN path is scalar-g only (`gated_delta_net.cu:371`), and the
  CUDA executor's WY chunked path skips KDA (`CudaGraphExecutor.cs:3430`): both the legacy ggml_cuda lane and the runtime run
  per-token KDA scans in prefill; the direct-CUDA engine has its own KDA scan kernels, so the `cuda` lane's prefill gate is S6's
  real work. (2) The pooled selection's fast paths (QSA's) will not engage; long-context decode on the selecting regime may lag
  the legacy until S6. (3) Speculation memory (D3). (4) Pooled top-k near-ties make greedy comparisons fragile across any
  arithmetic change past 2,051 cells: teacher-forced and NLL gates carry the weight. (5) Metal `supports_op` for the upstream HC
  ops at GLM's shapes was probed by the legacy at load (`hc_native`); S1 records the per-shape answer. (6) MLX F32 products
  truncate to TF32 on M5 (the MLX lane's bounds follow DeepSeek's S2 allowance 4).
* **Open questions.** Which quant does the user want the gates on (D6)? Is MLX wanted as a lane (D2)? Should the Flash half of
  the shared `TS_GLM_*` names warn when set with a `glm5next` model (§9)? Does the user want NextN later (D13)?
