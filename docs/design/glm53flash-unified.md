# GLM-5.3 Flash on the unified runtime and tensor executors

Status: **stages S0 (Mac and VM parts), S1, S2, S4 (Mac part), S4b, S5 (Mac part) and S7 (Mac part) done on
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
branches removed); line ranges are at 94e7ffdc.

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
`tsg_matmul_id_quant_strip` (exact expert strips), `tsg_dsv4_fused_backend_init` / `tsg_dsv4_fused_desc` TP matmuls,
`tsg_optimize_graph_with_alloc_dependencies`, `tsg_dsv4::warm_file_ranges`, `tsg_layer_pipeline::channel`.

Other native: the vision tower graph `ggml_ops_fused.cpp:2335-2625` (`TSGgml_GlmVisionEncoderF32`, **Flash-only**);
`glm_file_strip.h` + `tests/glm_file_strip_test.cpp` (shared); `CMakeLists.txt:351, 802, 863-864` (shared); the iOS export list
`TensorAgent/src/TensorAgent.Maui/GgmlExportedSymbols.targets:120-147` (28 `TSGgml_Glm*`; Flash-only entries go);
`tests/cuda_matmul_precision_test.cpp` `--quant-strip-glm-only` (288-expert geometry; stays, it tests the quant strip).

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
| **S11** Deletion | Flash-only legacy (§2): managed files, native `build_g5n*`/KDA/HC/vision/TP-comm/pipeline/snapshot code and exports, `GlmCudaEngine` + kernels + PTX, Flash-only tests, retired switches -> removed registry (§9), docs rewritten | full suites on all four pins vs main's known list; a final real-weight smoke (text, image, n-gram, TP, layer split, multi-turn); glm-dsa's suites unchanged | Mac + VM | 3 | - |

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

## 8. Decisions

Recommendations for the coordinator (D1-D37 decided as each row says; D33-D37 from the VM runs of S3):

| # | Decision | Recommendation |
|---|---|---|
| D1 | The managed lane's reference past the sparse budget: the legacy managed path is a different algorithm there (per-cell indexer, no pooling, no compressor gate/ape, no clamp) | **Hold the runtime's `cpu` lane to the frozen `ggml_cpu` values past the budget** (the cross-backend F32 rule), to the frozen `cpu` lane within it; do not fix the legacy (it is the oracle and is deleted). S2: the managed legacy's budget is `top_k` (64 cells), not 67 (§6.1) |
| D2 | MLX as a new lane (legacy: none) | **Yes**, synthetic gates only (no real checkpoint fits a 48 GB Mac: UD-Q2_K_XL is 101 GiB), with the MLX KDA kernel (S4b) |
| D3 | KDA verify state: snapshots per verify row (Raon's, ~4 MiB a layer a row) or a per-channel-gate `DeltaNetCommit` (Qwen35's saved inputs + re-step) | **Snapshots first**; build the KDA commit only if S5's memory gate (a speculating slot <= legacy + 5% at C = 4) fails. **S5: the gate fails for snapshots (1.75-3.7x the legacy's at C = 4), so the KDA commit is built** as `DeltaRuleSnapshots`' saved-input form (§3.1, §7.4): within 0.6-2.1% of the legacy's at C = 4 from 512 to 32K tokens; Raon keeps snapshots. **Coordinator 2026-12-13: closed** (the saved-input form passes at every measured context) |
| D4 | Prompt step width (the legacy's micro-batch is `TS_GLM_UBATCH` = 1,024 on native and direct CUDA; the runtime's is 512 rows) | **Measure in S6, choose per backend** (DeepSeek D1's rule): keep the runtime's unless prefill is > 2% slower on a lane; a family hook sets it in a DEFAULT CHANGE commit |
| D5 | Pooled keys: computed at selection time from `[key | gate]` rows, or kept in the pool's last row (QSA's form) | **Coordinator 2026-12-13, after S1: pool at selection time, as the legacy does** (`ggml_ops_glm_dsa.cpp` keeps 256-value `[key | gate]` rows and re-pools every pool with `sum_rows(keys x softmax(gate + ape))` when it scores). S1 measured the last-row form at 384 values a row (+16.7% KV a token on every MLA layer), which fails §6.3 (KV <= legacy) and stores the pool key at the cache type (one rounding more than the legacy's F32 pooling). The shared pooled selection keeps QSA's kept-key form for QSA and gains the selection-time form for GLM; S6 may fuse the pool-and-score step (a TensorSharp-owned kernel) where it measures faster than the graph form |
| D6 | Real-weight quant for the campaign: UD-Q4_K_XL (186.0 GiB, the 2026-09 campaign's) does not fit 4x A40 VRAM (4 x 45.0 GiB, each less the legacy's 3 GiB reserve and the CUDA context) without host experts, and the legacy direct-CUDA engine cannot host experts | **UD-Q3_K_XL (137.4 GiB) on the 4x A40 VM** so every legacy placement (ggml_cuda layer split 4, `--tp 4`, direct CUDA layer split 4) loads like for like; the 2026-09 6x A40 UD-Q4_K_XL numbers stay context, not gates. If the user wants Q4_K_XL gates, a 6x A40 box is needed (§11) |
| D7 | Host experts with the clamp have no accelerator hot tier (activation 4) | **Accept for the migration** (the legacy computes host experts on the CPU too); a clamped hot tier is a follow-up for every clamped family. **2026-12-13:** the DeepSeek V4.1 host-expert branch (`feature/dsv41-metal-host-experts`, not merged) adds the clamp to the hot tier, the Metal tier kernels and the grouped expert GEMM; S8 uses it if that branch lands first, with its own host-expert-vs-accelerator gate |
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
| D41 | Allowance Q1 on the VM lanes' frozen legacy: ggml_cuda `spec-rollback` 1.85x, direct CUDA `sparse` 4.66x and `steps-uneven` 1.24x (pre-existing; the design median gate and Q2 pass; the frozen legacy lanes disagree with each other by 2.8-5.5e-2 there); direct CUDA `steps-aligned` back under Q1 (0.98x) since 3c37f058 and asserted again (a1977259) | **Coordinator 12-14: asserted at the frozen lanes' cross-lane distance** (S6b, 4c589b57): each case's runtime median relL2 from its lane's frozen legacy at most the largest median relL2 between that lane's frozen legacy and another frozen lane on the same case (from the frozen files, the managed cpu lane left out, same tokens only; each case prints its rule and pair, Q1 printed beside it): ggml_cuda `spec-rollback` 8.48e-3 (ggml_cuda~ggml_vulkan), direct CUDA `sparse` 3.14e-2 (cuda~ggml_cpu), `steps-uneven` 2.69e-2 (cuda~ggml_vulkan). Verified on glm-b (cuda pin, `Glm5NextRuntimeGoldensTests` 40 passed, 0 failed): the runtime at 8.38e-3, 6.06e-3 and 5.07e-3, all PASS (Q1 printed: FAIL 1.85x, PASS 1.02x, FAIL 1.25x) |
| D62 | Direct CUDA's hyper-connection reads (Gates + Sinkhorn collapse + the block's RMS norm, `GraphFusion.SinkhornHcRead`) on the legacy engine's two kernels (`ts_dsv4_hc_mix_partials_f32`, `ts_dsv4_hc_pre_finish_f32`, the Q8_0 `hc_*_fn` resident blocks), another arithmetic than the ops' (synthetic g5n relL2 vs the ops 7.1e-3 decode, 3.3-3.8e-2 at selecting outputs) | **S6b: adopted** (525ed9ba, DEFAULT CHANGE): it is the legacy direct-CUDA engine's own arithmetic; direct CUDA's Q1 on `sparse` 4.66x -> 1.02x, the goldens green on the A40, D33 cases and paired NLL PASS on glm-b (§7.9) |
| D63 | Direct CUDA decode (at most 16 rows, one rank): `attn_k_b` / `attn_v_b` products from the checkpoint's Q8_0 blocks with F32 operands (`ts_graph_grouped_q8_rows*`: each block's d * q exact, one fma chain a row), not the D19 F32 copies | **S6b: adopted** (525ed9ba, DEFAULT CHANGE): 0 relL2 against the F32 copies on the decode / uneven / greedy / spec scripts, 3.6-3.7e-2 on `sparse` / `steps-aligned` (near-tied selections flip); 17-18 us a product at 8K against 52 (nsys) |
| D64 | Direct CUDA's pipelined prompts: a chunk narrower than the device room's lone step now pipelines (the solo step compared with the room's rows only), and the family's rule on direct CUDA: none below 320 rows, 256-row chunks to 1,536, 512 to 3,072, 1,024 from there | **S6b: adopted** (8ca2127d, DEFAULT CHANGE), measured: prefill ~512 / 1K / 2K / 4K / 16K 588 / 805 / 1,111 / 1,376 / 1,251 tok/s against the legacy's 557 / 691 / 991 / 1,005 / 900 (one hold); the ABBA in §7.9 |
| D65 | A direct-CUDA layer split's devices give their cached large blocks back while idle (as one device's did, issue #383's trim), each device on its own thread, down to a lone prompt step's room; and §6.3's VRAM gate where the arms place the layers differently | **S6b: adopted** (c7e7d577, DEFAULT CHANGE, shared runtime code; direct CUDA only). **Coordinator 12-15: busiest-GPU + total when placements differ**: the busiest GPU's in-flight peak within the legacy's busiest x1.05 and the total over the GPUs within the legacy's total x1.05: 42.6 against 45.7 GiB, 166.8 against 159.2 (+4.8%): **PASS**. Per index (printed beside it): 42.6 / 42.1 / 41.8 / 40.4 against 38.4 / 37.8 / 37.3 / 45.7, GPUs 0-2 +11-12% from the runtime's 16K-prompt activations on its 13 / 11 / 11 / 10 split against the legacy's 12 / 10 / 10 / 13 |
| D66 | The listed sink attention reads no mask value per key for a row whose kept mask values are all zeros (`ts_graph_mask_cells_zero` sets the count's sign bit) | **S6b: adopted** (c38bea4f): bit for bit (the new test; the synthetic goldens' outputs unchanged); 180.5 -> 156.2 us a call in the A40 micro-benchmark (2,051 of 8,192 keys) |
| D67 | ggml_vulkan's pipelined prompt chunks: as ggml_cuda's (D42), none below 640 rows, 512-row chunks to 1,536 rows, 1,024 from there (the default 256 read every expert twice a ~512 prompt) | **S6b: adopted** (DEFAULT CHANGE), measured (the sweep in §7.9); ~512 TTFT unpipelined still above the legacy's (D48 open) |
| D68 | A recycled slot's recurrent states reset by zeroing their device copies where they live (`TSGgml_ZeroExistingDeviceCopies`: ggml's own `ggml_backend_tensor_memset` on each copy's buffer, any device count; ggml-cuda and ggml-vulkan), the host values cleared beside them in parallel, instead of clearing on the host and uploading every state whole (GLM-5.3 Flash's ~150 MB of KDA states: ~25 ms of each ggml_cuda layer-split prompt step, 60-88 ms on ggml_vulkan) | **S6b: adopted** (coordinator 12-15: device-side zeroing; shared code for every hybrid recurrent model; TensorSharp's native code, ggml unchanged). b38b5ed2, DEFAULT CHANGE. Every rank's cache is visited (a layer split keeps each stage's copies in its own device's cache: the first build zeroed rank 0's only, and the two-stage case caught it on both GPU pins). Bit for bit: `Qwen35RuntimeTests.ARecycledSlotsStatesZeroedOnTheirDevicesRunAsAFreshSlot` (zeroed == the host clear and upload == a fresh slot): glm-b ggml_cuda and ggml_vulkan, one stage and two, each through the device zero; the Mac (ggml_cpu, ggml_metal: no device zero, the old path, compared all the same) one stage; its two-stage case has one device there and returns without testing, not counted. The hybrid families' Mac classes passed (cpu 1,666 / 0 failed, metal 1,659 / 0) and the full Mac suites (below). First tried as an idle-time reset (pooled slots reset a layer a slice while idle): not adopted, a client that sends its next request at once leaves the engine idle a few ms, the reset never finished and the slice cost ~3 ms a request |
| D69 | ggml_vulkan's greedy stream gate (D48): the widest first parting 0.5724 nat at greedy-0 token 81 against the record's 0.44783 | **Coordinator 12-15: FAIL stands; cause: router top-8 near-ties at layers 19-23 around positions 79-82 (smallest gap 5.2e-5), not a TS op.** The router probe (§7.9 item 3): at layer 21, row 81 both backends select the same eight (gaps 0.0110 / 0.0133); they part at row 79 layer 21 (129 / 127, gap 5.2e-5), row 81 layer 23 (37 / 45, gaps 0.0332 / 0.0015) and row 82 layer 21 (100 / 55); with layers 19-23 tapped also row 79 layer 20, row 80 layer 19 (271 / 269, gap 0.00098), row 81 layers 20 and 22 (gaps 0.00019, 0.000066); the legacy Vulkan engine has no tap seam. No rule change, no waiver; the user decides at S10 |
| D70 | Hosts compile the inference code on a background thread while the startup model's weights load (`ModelLoadJit.StartWarmup`, TensorSharp.Core / .Runtime / .Models and the backend's assembly; not on cpu / ggml_cpu; stops on a failed load or exit; `TS_LOAD_PREJIT=0` off) | **Coordinator 12-15: approved** (8ecb3be2, 11c0e422; DEFAULT CHANGE for every host's startup; one row past S6b's D62-D69, renumber if it collides). GLM-5.3 Flash direct CUDA: the warm-up spent 781 of 1,373 ms in the JIT; ready 27.3-27.6 s against 27.8-28.6 (the legacy 26.1-26.6), the first request 561-634 ms against 848-913. Qwen3.5-9B Q8_0 on the Mac (warm loads, median of 3): ggml_metal ready 1.73-1.75 s against 1.76-1.77, the first request 203 against 285 ms; ggml_cpu (its warm-up computes on every core) 12.19 against 11.69 s, so the CPU backends do not start it. A GPU backend whose load is CPU-heavy (host experts) not measured. A failed startup load (a non-GGUF file, ggml_metal) stops it and the host exits in 0.6 s (exit 2); it is a background thread, so it never holds a process open. At the final head GLM-5.3 Flash's cold load stays **FAIL at 1.069x** (§7.9) |

## 9. Options and settings

No CLI flag is GLM-specific; the generic flags keep their spelling (`--backend`, `--tp`, `--layer-split`, `--tp-node-id`/`--tp-peers`,
`--n-cpu-moe`/`--cpu-moe`/`--cpu-moe-threads`, `--spec`/`--spec-type ngram`/`--spec-draft`, `--mmproj`, `--think`). Environment
variables, at S11 ("removed" = an entry in `RemovedCliFlags.RemovedEnvironmentVariables` naming the replacement, once no source
file reads the name; "stays (glm-dsa)" = still read by the native executor for glm-dsa, docs updated to say Flash ignores it):

| Variable | Action at S11 | Replacement / advice |
|---|---|---|
| `TS_GLM_PERF`, `TS_GLM_GRAPHS`, `TS_KDA_SCAN_R4` | removed | direct-CUDA engine observers/selectors: the runtime's node profile; the executor picks the faster kernel per device (measured) |
| `TS_GLM_NATIVE` | stays (glm-dsa) | Flash: "GLM-5.3 Flash runs on the shared runtime on every backend" |
| `TS_GLM_UBATCH` | stays (glm-dsa); Flash ignores it | the runtime's prompt step width (D4), `TS_SCHED_*` budgets |
| `TS_GLM_THREADS` | stays (glm-dsa) | Flash: `TS_CPU_THREADS` / the ggml CPU thread setting |
| `TS_GLM_TP_SHARD`, `TS_GLM_TP_OVERSUBSCRIBE`, `TS_GLM_TP_GRAPH_OPTIMIZE` | stays (glm-dsa TP); Flash's segmented TP and its NCCL setup are deleted | Flash: `--tp N` on the runtime |
| `TS_GLM_DEBUG(_LAYERS)`, `TS_GLM_TRACE`, `TS_GLM_BD_DEBUG` | stays (glm-dsa) | Flash: the runtime's node profile / `ForcedLogitProbe` |
| `TS_GLM_SLOT_HEADROOM_MB`, `TS_GLM_PLAN_SLOTS`, `TS_GLM_GRAPH_CACHE`, `TS_GLM_NODES_PER_LAYER`, `TS_GLM_VRAM_RESERVE_MB` | stays (glm-dsa) | Flash: runtime slot sizing, `GpuMemoryBudget`, graph caches |
| `TS_GLM_MOE_MMAP`, `TS_GLM_LOAD_CHUNK_MB`, `TS_GLM_LOAD_THREADS`, `TS_GLM_OP_OFFLOAD` | stays (glm-dsa) | Flash: the shared loader (`TS_LOAD_*`) and expert placement |
| `TS_TEST_GLM_NATIVE_HOOKS` | stays (glm-dsa hooks); the KDA snapshot fault hook goes | - |
| `TS_TEST_FREEZE_GLM5NEXT_GOLDENS`, `TS_TEST_FREEZE_GLM5NEXT_BACKENDS` (new, S0 writer) | die with the writer at S11 | the frozen files are the record |

If the coordinator prefers removing every `TS_GLM_*` from Flash's reach by name (a Flash-specific refusal when set with a
`glm5next` model), that is a startup warning in the host, not a removed-name entry (the names stay valid for glm-dsa).

## 10. Tests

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
