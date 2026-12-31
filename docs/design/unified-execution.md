# Unified Execution: one contract for batching, parallelism and expert placement

**Status:** Phase 1 implemented on branch `refactor/unified-execution` (see [§9](#9-phase-1-status-and-validation)). Phases 2–4 are planned.
**Date:** 2026-11-10
**Note (2026-11-15):** the Qwen implementations this document measures the runtime against —
`Qwen35Model`, `Qwen4ExpModel` and the direct-CUDA engines `Qwen35CudaModel` / `Qwen4ExpCudaModel` — have
since been removed; the runtime is the only Qwen 3.5 / 3.8 path. Their figures below are a record.
**Note (2026-11):** Nemotron-H has moved onto the runtime too (`NemotronRuntimeModel`) and the legacy `NemotronModel` is
removed; its rows below record the state before the move ([model card](../models/nemotron.md#7-tensorsharp-implementation-the-shared-decoder-runtime)).
**Note (2026-11):** GPT-OSS has moved onto the runtime too (`GptOssRuntimeModel`) and the legacy `GptOssModel` is
removed; its rows below record the state before the move ([model card](../models/gptoss.md#7-tensorsharp-implementation-the-shared-decoder-runtime)).
**Scope:** how every model family gets continuous batching, tensor parallelism (TP), whole-layer
placement (layer split / pipeline parallelism, PP), hybrid TP×PP and MoE expert offload, on every
backend, without each family re-implementing them.

---

## 1. Problem

TensorSharp runs 18 architecture families on seven backends (`cpu`, `cuda`, `mlx`, `ggml_cpu`,
`ggml_metal`, `ggml_cuda`, `ggml_vulkan`). Five serving mechanisms should be available to all of
them:

| Mechanism | Operator surface |
|---|---|
| Continuous batching of concurrent requests | always on (`--no-continuous-batching` turns it off) |
| Tensor parallelism | `--tp N` |
| Whole-layer placement (pipeline parallelism) | `--layer-split N` |
| Hybrid TP × PP in one process | `--tp T --layer-split P` (T×P devices) |
| MoE expert offload | `--n-cpu-moe N`, `--cpu-moe` |

Today each family implements each mechanism by hand, so support is a patchwork:

* **The forward pass is written several times per family.** Mistral 3 has a single-device forward,
  a TP forward, a layer-split pipeline, a batched forward and a batched TP forward; Gemma 4,
  Qwen 3.5, GPT-OSS and Nemotron have a single-device forward, a TP forward, one or more fused
  decode graphs, a batched forward, and a TP fused decode. Every new mechanism multiplies that.
* **Mechanisms switch each other off.** `BatchedForwardAvailable => !IsTensorParallel`
  (Nemotron, GPT-OSS), `SupportsPerSequenceFusedForward => !IsTensorParallel && ...` (Qwen 3.5),
  `BatchedForwardAvailable => LayerPlacement == null` (Mistral 3). Under `--tp` or
  `--layer-split`, concurrent requests fall back to the serial per-sequence ownership swap.
* **Hybrid TP × PP is refused by construction.** `ModelBase`'s constructor and
  `ResolveTensorParallelSupport` throw *"--layer-split and --tp select different execution modes
  and cannot be combined."*
* **Expert offload is a process-wide static (`MoeCpuOffloadConfig`) that each family's FFN must
  remember to consult.** Some families do on some paths only; others warn
  (`WarnUnsupportedBackend`); native executors each re-implement placement with their own knobs
  (`TS_MUSE_SPARK_CPU_MOE`, `TS_MINIMAX_M3_CPU_MOE`, ...).
* **Nothing forces a new family to support any of this.** `HunyuanDense` (the newest dense family)
  shipped as `MultiGpu = SingleDevice`: no TP, no layer split. The descriptor's multi-GPU fields
  are optional and default to "tensor parallel", so an undeclared family silently claims TP.
* **Backends are a closed `enum` with a `switch` in `ModelBase`'s constructor**; there are about
  750 `BackendType.X` references outside tests. A backend cannot be added or removed without
  editing core code.
* **The option surface grew per family.** About 990 `TS_*`/`TENSORSHARP_*` names are read in
  managed code and 195 in native code. Many are per-family copies of one generic concept
  (micro-batch size, CPU MoE, layer split, pipelined prefill, op offload, slot headroom,
  "batched path on/off", "native path on/off").

### 1.1 Audit: support matrix before this change (text LMs)

Read from the descriptors and the `IBatchedPagedModel` getters at `bd062ece`.
"slots" = per-sequence native slots (concurrent, batched inside a native executor);
"paged" = `ForwardBatch`; "swap" = serial per-sequence KV ownership swap (not batching).

| Family | Concurrency, 1 device | Concurrency under TP / LS | `--tp` | `--layer-split` | Hybrid | Expert offload |
|---|---|---|---|---|---|---|
| Gemma 4 | paged + per-seq fused (GGML) | swap | cuda, ggml_cuda, ggml_vulkan | — | — | per-op + TP paths |
| Qwen 3.5 / 3.6 | paged + per-seq fused | swap | cuda, ggml_cuda, ggml_vulkan | — | — | partial; refused on some backends |
| Qwen 3.8 Flash Next (qwen4exp) | per-seq holders / slots | slots (LS), swap (TP) | ggml_cuda | ggml_cuda, ggml_vulkan, cuda | — | yes (own planner) |
| GPT-OSS | paged + per-seq fused (GGML) | swap | cuda, ggml_cuda, ggml_vulkan | — | — | yes |
| Nemotron-H | paged | swap | cuda, ggml_cuda, ggml_vulkan | — | — | TP-GGML path only |
| Mistral 3 | paged | paged (TP), swap (LS) | cuda, ggml_cuda, ggml_vulkan | ggml_cuda, ggml_vulkan | — | n/a (dense) |
| Hunyuan Dense | paged | n/a | — | — | — | n/a (dense) |
| Muse-Glimmer | swap | swap | ggml_cuda, ggml_vulkan (≤2) | — | — | n/a (dense) |
| Muse Spark | slots (native) | slots | ggml_cuda (native) | ggml_cuda, ggml_vulkan | — | yes (own knobs) |
| MiniMax-M3.1 | slots (native) | slots | ggml_cuda | ggml_cuda | — | yes (own knobs) |
| DeepSeek V4 | slots | slots | — | ggml_cuda, ggml_vulkan, cuda | — | yes |
| DeepSeek V4.1 | slots | slots | ggml_cuda (routed MoE, experimental) | ggml_cuda, cuda | — | yes |
| GLM-5.x / 5.3-Flash | slots (native) | slots | yes | ggml_cuda, ggml_vulkan, cuda | — | yes |

DeepSeek V4 support was removed on 2026-12-04, and DeepSeek V4.1 has since moved to the shared
runtime on every backend, with TP, layer split and hybrid placement; its native engines were
deleted in stage S11 ([deepseek-unified.md](deepseek-unified.md)).

Media families (DiffusionGemma, Qwen-Image, Wan, LTX 2.5, MiniMax-H3) do not decode
autoregressively; continuous batching of chat requests does not apply to them.

### 1.2 Root causes

1. **What a model computes and how it is executed are fused into one class.** Batching, device
   placement, collectives and expert residency are all written inside each family's forward.
2. **Capabilities are optional and scattered.** Load-time multi-GPU fields on the descriptor,
   per-step `IBatchedPagedModel` getters, a static offload config, and environment variables.
3. **Topology is two mutually exclusive integers** (`tpDegree`, `layerSplitDegree`) rather than
   one object describing which device runs which layer with which TP group.

---

## 2. Target architecture

```
                 ┌──────────────────────────────────────────────────────┐
  CLI / server → │ ParallelTopology  (stages × TP group, expert placement)│
                 └───────────────┬──────────────────────────────────────┘
                                 │ validated against
                 ┌───────────────▼──────────┐     ┌───────────────────────┐
                 │ ServingContract          │     │ IBackendProvider      │
                 │ (declared per family,    │     │ (plug-in per backend: │
                 │  enforced by tests)      │     │  devices, allocators, │
                 └───────────────┬──────────┘     │  collectives, host)   │
                                 │                └──────────┬────────────┘
                 ┌───────────────▼────────────────────────────▼───────────┐
                 │ Decoder runtime: owns the layer loop, weight placement, │
                 │ ragged batches + paged KV, TP reduce, stage transfers,  │
                 │ expert residency. Families supply a layer RECIPE.       │
                 └─────────────────────────────────────────────────────────┘
```

Four rules:

1. **One topology object.** Every multi-device decision is a `ParallelTopology`: `P` pipeline
   stages, each a TP group of `T` devices, plus an `ExpertPlacement`. `--tp` and
   `--layer-split` are its two dimensions, not alternative modes. Single-device is `1 × 1`.
2. **One mandatory contract per family.** `ModelArchitectureDescriptor.Serving` declares, for
   every mechanism, *Supported (on which backends, by which implementation)*, *Not applicable
   (why)* or *Gap (why)*. The registry refuses a descriptor that omits it; conformance tests
   prove every *Supported* claim on synthetic fixtures and keep a ratchet of *Gap* entries that
   can only shrink.
3. **Mechanisms belong to the runtime, not to families.** A family built on the shared decoder
   runtime declares `Implementation = SharedRuntime` and gets all five mechanisms on every
   backend with no family code. New families must use it (enforced, §5.3).
4. **Backends are plug-ins.** A backend is an `IBackendProvider` registered by its assembly. The
   runtime only asks providers for devices, allocators and collectives; removing a backend's
   assembly (or its native library) unplugs it and every refusal names why.

---

### 2.1 Structure

```mermaid
flowchart TB
    subgraph Hosts["Hosts"]
        CLI["TensorSharp.Cli"]
        SRV["TensorSharp.Server.Host"]
    end
    OPT["ModelParallelismOptions<br/>--tp T, --layer-split P,<br/>--tp-node-id / --tp-peers"]
    MOE["MoeCpuOffloadConfig<br/>--n-cpu-moe N / --cpu-moe"]
    CREATE["ModelBase.Create"]
    REG["ModelArchitectureRegistry"]
    DESC["ModelArchitectureDescriptor<br/>Factory + Serving (required)"]
    GATE["Gate: ResolveTensorParallelSupport<br/>RequireMechanism<br/>ValidateExpertOffloadRequest"]
    subgraph Families["Model families"]
        SHARED["Shared-runtime families<br/>Mistral3Model, HunyuanDenseModel<br/>(+ every new family)"]
        BESPOKE["Legacy bespoke families<br/>Gemma 4, Qwen 3.5, GPT-OSS, ...<br/>(closed list, gaps ratcheted)"]
    end
    subgraph Runtime["Shared decoder runtime"]
        SDM["StandardDecoderModel<br/>layer loop, KV caches, paged batch,<br/>TP / layer split / hybrid, MoE + offload"]
        MESH["DeviceMesh<br/>P stages x T ranks"]
    end
    subgraph Devices["Device groups (ITensorParallelGroup)"]
        G1["GgmlTensorParallelGroup"]
        G2["Cuda.TensorParallelGroup"]
        G3["SimulatedDeviceGroup (tests)"]
        G4["Distributed groups (multi-node)"]
    end
    ENGINE["InferenceEngine / BatchExecutor<br/>continuous batching"]
    CLI --> OPT
    SRV --> OPT
    CLI --> MOE
    SRV --> MOE
    OPT --> CREATE
    CREATE --> REG --> DESC
    CREATE --> GATE
    DESC -- "Serving contract" --> GATE
    GATE -- "accepted placement" --> DESC
    DESC -- "Factory" --> SHARED
    DESC -- "Factory" --> BESPOKE
    SHARED -- "inherits" --> SDM
    SDM --> MESH --> Devices
    ENGINE -- "IBatchedPagedModel.ForwardBatch" --> SDM
    ENGINE -- "ForwardBatch / per-sequence slots" --> BESPOKE
```

### 2.2 Interfaces

```mermaid
classDiagram
    class ModelArchitectureDescriptor {
        +string Id
        +IReadOnlyList~string~ Aliases
        +Factory
        +ServingContract Serving
        +bool SupportsDistributedLayerSplit
        +bool SupportsDistributedTensorParallel
        +Validate()
    }
    class ServingContract {
        +ServingImplementation Implementation
        +IReadOnlyList~BackendType~ Backends
        +bool Autoregressive
        +bool HasRoutedExperts
        +MechanismSupport ContinuousBatching
        +MechanismSupport TensorParallel
        +MechanismSupport LayerSplit
        +MechanismSupport HybridParallel
        +MechanismSupport ExpertOffload
        +Gaps()
        +SharedRuntime(hasRoutedExperts)$
    }
    class MechanismSupport {
        +SupportKind Kind
        +IReadOnlyList~BackendType~ Backends
        +IReadOnlyList~BackendType~ BatchedBackends
        +string GapReason
        +Precondition
        +On(backends)$
        +None(gapReason)$
        +NotApplicable(reason)$
        +ElsewhereGap(reason)
        +KeepsBatching()
        +When(precondition)
        +WithLoopback(backend, enabled)
        +IsSupportedOn(backend)
    }
    class ServingMechanism {
        <<enumeration>>
        ContinuousBatching
        TensorParallel
        LayerSplit
        HybridParallel
        ExpertOffload
    }
    class ServingImplementation {
        <<enumeration>>
        SharedRuntime
        Bespoke
        SharedDiffusionRuntime
    }
    class IBatchedPagedModel {
        <<interface>>
        +ForwardBatch(BatchedForwardContext ctx)
        +bool BatchedForwardAvailable
    }
    class ModelBase {
        <<abstract>>
        #ForwardCore(tokens)*
        #BindTensorParallelGroup(group)
        #ShardWeightsForTensorParallelism(...)
    }
    class StandardDecoderModel {
        <<abstract>>
        #InitializeDecoder(keyDim, valueDim, identity)
        #RotateQueryKey(RankScope, layer, q, k, TokenPositions)*
        #InjectPendingMedia(hidden, start)
        #ReplicatedLayerWeights(layer)
        #Linear(RankScope, input, weight)
        #HostWritten(tensor)
        +ForwardBatch(ctx)
    }
    class DeviceMesh {
        +int Stages
        +int TensorParallel
        +StageOf(layer)
        +Allocator(stage, rank)
        +Group(stage)
        +RunPerRank(stage, body)
        +AllReduce(stage, partials)
    }
    class ITensorParallelGroup {
        <<interface>>
        +int Degree
        +GetAllocator(rank)
        +RunPerRank(body)
        +AllReduce(tensors)
    }
    class SimulatedDeviceGroup
    class Mistral3Model
    class HunyuanDenseModel
    ModelArchitectureDescriptor --> ServingContract
    ServingContract --> MechanismSupport : one per ServingMechanism
    ServingContract --> ServingImplementation
    MechanismSupport ..> ServingMechanism
    ModelBase <|-- StandardDecoderModel
    IBatchedPagedModel <|.. StandardDecoderModel
    StandardDecoderModel <|-- Mistral3Model
    StandardDecoderModel <|-- HunyuanDenseModel
    StandardDecoderModel --> DeviceMesh
    DeviceMesh --> ITensorParallelGroup : full group / stage sub-groups
    ITensorParallelGroup <|.. SimulatedDeviceGroup
```

### 2.3 One layer on a tensor-parallel stage

```mermaid
sequenceDiagram
    participant RL as StandardDecoderModel.RunLayers
    participant M as DeviceMesh (stage s)
    participant R as rank r (each of T)
    participant F as family hook
    RL->>M: Replicate(hidden) on the stage's T devices
    loop each layer of stage s
        RL->>M: RunPerRank(attention branch)
        M->>R: RMSNorm(hidden[r]) with replicated norm weight
        R->>R: Linear(attn_qkv shard r) to local heads
        R->>F: RotateQueryKey(rank scope, q, k, positions)
        R->>R: cache write + attention over local KV heads
        R->>R: Linear(attn_output shard r) = partial[r]
        RL->>M: AllReduce(partial)
        RL->>M: RunPerRank(hidden[r] += partial[r])
        RL->>M: RunPerRank(FFN or MoE branch), AllReduce, residual
    end
    RL->>RL: next stage: move hidden[0] to stage s+1, replicate
```

## 3. Topology: `--tp T` x `--layer-split P`

`--tp` and `--layer-split` are the two dimensions of one topology, not alternative modes:

| Request | Devices | Shape |
|---|---|---|
| neither | 1 | single device |
| `--tp T` | T | one stage, T tensor-parallel ranks |
| `--layer-split P` | P (local) or P per node | P whole-layer stages of one device each |
| `--tp T --layer-split P` | T x P (one process) | P stages, each its own T-device TP group |
| `--layer-split P_i [--tp T_i]` per node, with `--tp-peers` | sum of P_i x T_i | node i: P_i stages of T_i devices; nodes may differ |

* **Validation** (`ModelBase.ResolveTensorParallelSupport`) reads only the family's serving
  contract: hybrid needs `HybridParallel` on the backend, a pure split `LayerSplit`, pure TP
  `TensorParallel`; a single-device backend is refused for every family alike; a mechanism's
  `Precondition` checks degree limits (Muse-Glimmer's two KV heads, DeepSeek V4.1's eight GPUs
  per process). Refusals keep the existing contract: exit code 2 and one stderr line. The
  option parser (`ModelParallelismOptions`) accepts both degrees together; across nodes an
  explicit `--layer-split` selects the node pipeline (`IsDistributedPipeline`), `--tp` then
  sizing each of the node's stages.
* **Placement** (`DeviceMesh`): device (stage s, rank r) is global device `s*T + r` of one
  group spanning all T x P devices (its allocators, its per-rank pinning, its native
  collective when there is one stage). Layer ranges come from the existing weight-byte
  balancer (`LayerSplitPlan.CreateWeighted`): embedding on stage 0, head on the last stage.
* `--n-cpu-moe` / `--cpu-moe` are validated against the contract's `ExpertOffload` before
  anything loads; a dense checkpoint, or a backend that already keeps experts in host memory,
  takes the option as a no-op with a note.

Multi-node groups (`--tp-node-id/--tp-peers`) keep their existing validation; a multi-node
whole-layer split runs the serialized stage protocol (`ModelBase.ForwardLayerPipeline`).

**Nodes of different shapes.** Every process still holds a uniform mesh (its own P x T);
heterogeneity lives between nodes. `DistributedLayerSplitGroup` takes the node's local group
(P x T devices, stage s on devices [s*T, (s+1)*T)) and each stage's capacity (the total
memory of its CUDA devices in whole GiB, `ModelBase.MeasureStageCapacity`; 0 = unknown, and
then every node weighs a stage by its device count). Its handshake checks only the mode
(`layer-split`), then sums every node's (P, T, capacity) row into place: the agreed
`LayerSplitTopology`. `LayerSplitPlan.Create` gives each node a contiguous run of layers in
proportion to its capacity (`PartitionByCapacity`: the largest bytes-to-capacity ratio is
minimized exactly, by cross-multiplication, each node owning at least its stage count), and
splits the node's run evenly over its own stages; a uniform topology gives exactly the old
plan. On the shared decoder runtime (`RunsMixedNodeShapes`) a node with T > 1 builds its
local `DeviceMesh(P, T, ..., plan)`, shards only its own layers per stage, and its share of a
forward runs through `RunLayers` on that mesh (`ForwardLayerPipeline`'s `runLocalLayers`
form); the activation crosses nodes as before. Families with their own pipelines refuse a
non-uniform shape at construction and keep the even split when only the capacities differ.

## 4. Backends: what is abstract today, and the plug-in step

**Phase 1 (this change).** Everything a mechanism needs from a backend goes through three
small seams, so the runtime and the contract never switch on a backend name:

* `ServingContract.MultiDeviceBackends` / `HostBackends` - which backends can expose several
  devices (TP, layer split, hybrid are meaningful there; elsewhere the gate refuses for every
  family alike) and which keep every weight in host memory (expert offload is trivially
  honoured there).
* The device mesh asks for allocators per device (`ModelBase.CreateLayerDeviceAllocator`, the
  full `ITensorParallelGroup` for TP/hybrid) and for collectives through `ITensorParallelGroup`;
  `SimulatedDeviceGroup` is a complete host-memory backend for that seam, which is how the
  conformance suite proves placements without GPUs.
* Backend fast paths (fused SwiGLU FFN, MLX fused add+norm and decode attention, half-operand
  GEMMs, native paged attention, ggml's stacked-expert kernel) are inside runtime primitives,
  not in family code, so adding a backend means teaching the primitives, not every family.

**What is not yet a plug-in.** `BackendType` is a closed `enum` (about 750 references outside
tests, many in per-family kernels), and `TensorSharp.Models` references every backend assembly
directly. A provider registry over that enum would only re-label it. Phase 2 makes the step real:

1. `BackendType` becomes an open, string-keyed identifier (`readonly record struct`) with the
   same well-known instances, so existing `==` comparisons keep compiling; the `switch`/`is`
   pattern sites are rewritten mechanically.
2. Each backend assembly registers an `IBackendProvider` (id, availability with a reason,
   device count, allocator per device, collective group, traits) from a module initializer;
   hosts list `--backend` choices from the registry, and an assembly or native library that is
   absent unplugs its backend with the provider's own refusal.
3. The native lowering (§6.3) moves the remaining backend-specific kernels behind the runtime,
   which is what lets families stop referencing backend assemblies at all.

## 5. The serving contract

### 5.1 Declaration

```csharp
public sealed record ServingContract
{
    public required Implementation Implementation { get; init; }   // SharedRuntime | Bespoke
    public required MechanismSupport ContinuousBatching { get; init; }
    public required MechanismSupport TensorParallel { get; init; }
    public required MechanismSupport LayerSplit { get; init; }
    public required MechanismSupport HybridParallel { get; init; }
    public required MechanismSupport ExpertOffload { get; init; }
}

MechanismSupport.On(params BackendType[] backends)   // supported where listed
MechanismSupport.NotApplicable("dense: no routed experts")
MechanismSupport.Gap("whole-layer placement is not implemented for the native executor")
```

`Implementation = SharedRuntime` derives every mechanism from the runtime (all backends that
can provide the devices) and a family may not override that downwards: a shared-runtime family
that cannot support something is a runtime bug, not a family exception. The one exception is a
mechanism a family does not run yet at all (Inkling 2's placements and expert offload, whose loop,
depth-mixed stream and own expert path have no split): it declares it `MechanismSupport.None` on
every backend, with the refusal as its reason, and the gap ratchet below lists each such gap.

The loader reads only this contract: `ResolveTensorParallelSupport` and the hosts' refusals are
driven by it, so a declared gap is also the operator-facing refusal message.

### 5.2 What "consistent across backends" means

* The same flags are accepted on every backend and mean the same thing.
* Single-device backends (`cpu`, `mlx`, `ggml_metal`, `ggml_cpu`) report `DeviceCount = 1`; a
  `--tp 2` request on them is refused by the topology planner with the same message for every
  family, not by family code.
* Every *Supported* claim is exercised by a conformance test that compares the mechanism against
  the single-device reference on a synthetic fixture.

### 5.3 Enforcement

1. **Registration:** `ModelArchitectureDescriptor.Validate()` requires `Serving`; an autoregressive
   family must not declare continuous batching `NotApplicable`.
2. **Gap ratchet:** `ServingContractConformanceTests.KnownGaps` lists today's gaps. The test fails
   when a descriptor declares a gap that is not listed (a regression or a new family taking the
   easy way out) and when a listed gap has been closed but not removed (so the list always
   matches reality).
3. **New families use the shared runtime:** any architecture id not in the legacy (bespoke) list
   must declare `Implementation = SharedRuntime`, or, for a diffusion family,
   `Implementation = SharedDiffusionRuntime` (`ServingContract.SharedDiffusionRuntime(...)`: the generic
   diffusion runtime of [diffusion-runtime.md](diffusion-runtime.md), where continuous batching does not
   apply and tensor parallelism is the runtime's per-rank emission of a shardable denoiser); the test fails
   otherwise.
4. **Proof per claim:** `SharedRuntimeConformanceTests` runs every shared-runtime family through
   prefill, decode, truncate-and-refill and reset under TP 2, layer split 2 and 4, and hybrid
   2×2 and 2×3 on simulated devices (`SimulatedDeviceGroup`), comparing logits with one device
   (layer split exact, TP within 1e-4), and serves concurrent requests through the engine in
   every placement (asserting the paged batched forward ran). `SharedRuntimeMoeConformanceTests`
   does the same for routed experts with and without host offload, through a test-only family
   that writes nothing but its rotary step. Single-device parity on the real backends
   (`ggml_cpu`, `ggml_metal`, MLX) is checked against the managed reference. A family the script
   cannot drive has a dedicated suite (`SharedRuntimeConformanceTests.DedicatedSuites`) that declares
   one test per mechanism it claims: none for a mechanism it declares as a gap everywhere, and no
   per-op comparison for a graph-only family (`GraphOnlyFamilies`).

---

## 6. The shared decoder runtime

### 6.1 What a family writes

A family describes *what* one layer computes, once:

```csharp
internal sealed class HunyuanDenseRecipe : IDecoderRecipe
{
    public DecoderGeometry Geometry { get; }            // layers, hidden, heads, kv heads, head dim
    public WeightRoleMap Roles { get; }                 // which weights are column/row/expert/replicated
    public void BuildLayer(LayerBuilder b, int layer)
    {
        b.Branch(norm: "attn_norm", body: (ctx, x) => ctx.Attention(x, layer, rope, qkNorm: AfterRope));
        b.Branch(norm: "ffn_norm",  body: (ctx, x) => ctx.SwiGluFfn(x, layer));
    }
}
```

A layer is a list of **residual branches**: `h = h + post_norm(Reduce(body(pre_norm(h))))`. The
body is ordinary code over `BranchContext` primitives and is written rank-agnostically:
`ctx.Linear` picks the local shard from the role map, `ctx.LocalHeads` is `H/T`, and the
returned tensor is a partial sum that the runtime reduces. A body that does not end in a
row-parallel projection (or an expert combine) is rejected under TP, so a recipe cannot produce
silently unreduced output.

### 6.2 What the runtime owns

| Mechanism | How the runtime provides it |
|---|---|
| Continuous batching | Every request owns a **slot**: its attention cache rows on each (layer, rank) device, in the configured KV dtype, plus its recurrent states (6.5). The bound slot is the model's active cache, so a lone request runs the single-sequence kernels; binding another request swaps references. A batched step packs every scheduled row of every slot into one activation; only attention (and a recurrent mixer) runs per sequence, on that sequence's slot. `TryExtractKVBlock`/`TryInjectKVBlock`, retention and donation to the prefix cache are implemented once. |
| Tensor parallelism | Weights are sharded by role at load (column: output rows; row: input blocks; KV-group aware; fused QKV/gate-up sharded per segment, then fused per rank). Each branch body runs once per rank (`RunPerRank`, concurrent on GGML); the runtime all-reduces the partials. |
| Layer split | The runtime assigns layers to stages, loads only owned weights on each stage's devices, allocates that layer's KV there, and copies the activation at stage boundaries. |
| Hybrid TP × PP | Stage `s` runs its layers with the TP sub-group of its devices; boundaries move the replicated activation from one sub-group to the next. A device group that can reduce part of its devices (`ISubgroupCapableGroup`: direct CUDA's `TensorParallelGroup`, `SimulatedDeviceGroup`) gives each stage a subgroup over its devices. Any other group (ggml's, whose native TP state is process-global) leaves the stage on the explicit host-staged fallback. `DeviceMesh.CollectivePath` records each stage's path, and `StageCollectives` counts its reductions, host bytes and device waits (`CollectiveCounters`). |
| MoE and expert offload | A layer with `ffn_gate_inp` + stacked `ffn_{gate,up,down}_exps` (and optionally `ffn_*_shexp`) is a routed-expert layer: softmax top-K routing (renormalized by `{arch}.expert_weights_norm`), the shared expert on the device. `--n-cpu-moe N` / `--cpu-moe` layers keep their experts in the GGUF mapping and run them on the host - ggml's CPU backend on GGML backends, the managed quantized kernels elsewhere - while router, shared expert, attention and norms stay on the device. Under TP the experts are distributed whole (expert parallelism: rank r owns a contiguous expert range and computes it for every token), so expert memory is spread without slicing weights. |

### 6.3 Performance and correctness on Metal

Phase 1 executes branch bodies with the same TensorSharp ops the families already use
(quantized matmul, fused SwiGLU FFN, fused norm+add, MLX decode attention, native paged
attention), so a migrated family's single-device path issues the same kernels as before. The
batched paged path uses the existing paged-attention kernels.

On `ggml_metal` the runtime turns off ggml's lazy-sync asynchronous compute for its per-op
paths, as Gemma 4 and DiffusionGemma already do: lazy-sync drains device work before host
reads but has no host-write barrier, and per-op paths interleave host writes (positions,
decode rotary, paged-attention results, host experts) with device kernels. Measured on an M5
Pro before this change, the per-family Mistral 3 forward was non-deterministic on
`ggml_metal` (two identical runs 6.5e-2 apart in relative L2, 8.9e-2 from the managed
reference); with lazy-sync off it is deterministic and within 9e-4, bit-identical to the old
code run with `TS_GGML_ASYNC_COMPUTE=0`.

The runtime is also the seam for **Phase 2 (native lowering)**: the same recipe is recorded into
one ggml graph per micro-batch (the way the Muse Spark and MiniMax-M3 executors already run) and
executed by a TensorSharp-owned scheduler with one ggml meta backend per stage (TP), one stage per
device range (PP) and CPU buffers for host experts. Upstream ggml is used unchanged, as AGENTS.md
requires.

### 6.4 Hybrid stacks: recurrent mixers

A layer's token mixer may be a recurrent block (linear attention, an SSM) instead of
attention. The family declares which layers (`IsRecurrentLayer`), the shape of one rank's
state (`CreateRecurrentState`, an opaque `RecurrentState`), the block itself
(`RecurrentMixer`: normalized input in, the rank's partial output out, state advanced) and how
its weights shard (`ShardRecurrentLayer`, with `ShardOutputRows` / `ShardInputColumnGroups`
for any head layout). The runtime owns where state lives: one per (layer, rank) for
the primary cache and one per (slot, layer, rank) for each request, carried with the slot's
attention rows, fresh for a new request and recycled on `OnSequenceReleased`. So TP, layer split, hybrid and batching need nothing family-specific.
A fused native block may take the raw residual and apply the input norm itself
(`RecurrentMixerTakesRawInput`).

A recurrent state summarizes every token so far, so such a stack truncates only to its length
or to zero, has no K/V snapshots, and declares itself class R to the prefix cache (no
resumable pages): a shared prefix is re-prefilled, never restored wrong.

Qwen 3.5 / 3.6 is the first user (`Qwen35RuntimeModel`): gated attention
(`GatedAttentionOutput`: `attn_q` emits `[q_h | gate_h]`), QK-norm before a partial NeoX
rotary, Gated DeltaNet as the recurrent mixer, and MoE with a sigmoid-gated shared expert.
Under TP a rank owns a contiguous block of key heads and the value heads that read them
(block-cyclic), so the recurrence is rank-local and only `ssm_out` is reduced. On the GGML
backends each rank's block is one native graph with the state on the device; elsewhere it is
a managed loop.

### 6.5 Slots: device-resident continuous batching

The first runtime kept a batched step's K/V in host F32 arrays (paged blocks) and ran attention
on the host; every bespoke family's paged path does the same. On a lone request that path is
slower than the device cache it replaced. Measured through the server on an M5 Pro (4 distinct
greedy chats, 64 tokens each; main vs slots):

| Model | Backend | Lone request, tok/s | 4 concurrent, tok/s | Identical text |
|---|---|---|---|---|
| Hy-MT2-1.8B Q4_K_M | `ggml_metal` | 14.0 → 28.1 | 29.3 → 44.4 | 4/4 |
| Ministral-3-3B Q4_K_M | `ggml_metal` | 17.4 → 27.3 | 35.2 → 45.4 | 4/4 (main 3/4) |
| Hy-MT2-1.8B Q4_K_M | `mlx` | 33.1 → 84.6 | 76.3 → 190.5 | 4/4 |
| Ministral-3-3B Q4_K_M | `mlx` | 31.3 → 62.9 | 69.8 → 132.7 | 4/4 |

Slots use the per-request holder contract the engine already batches (`BindSequenceCache`,
`TryForwardBatchedFusedDecode` / `TryForwardBatchedFusedPrefill`, retention, and
`IHolderPrefixCacheModel` donation), so the engine serves the runtime exactly as it serves the
holder families. `SlotParity` checks the contract: three requests in batched steps (prefill
chunks of different lengths, decode, a lone step on one slot in between) reproduce each request
alone in every placement, bit-identical on the managed backend and within backend rounding on
GGML and MLX. A multi-node pipeline (the serialized stage protocol) has no slots yet.

#### The unified step

A model on the runtime is served by one executor path, `ExecutionPathKind.Unified`
(`IUnifiedBatchModel`, `BatchExecutor.ExecuteStepUnified`). There is no per-sequence route, no shared
primary cache to hand from request to request, and no paged migration. Each step:

1. **Prepares slots.** Every scheduled request gets its slot (`EnsureSequenceSlot`), sized once for its
   prompt, its generation budget and a verify window. A slot adopted from the prefix cache past the
   prompt rewinds, and a reused prefix is injected, exactly as a per-request holder binds.
2. **Verifies speculating requests together.** Decode tokens of requests that speculate are drafted per
   request, each over its own drafter state: a draft layer's rows live in the slot, and a DFlash ring is
   per request. One forward then verifies every window on its own slot
   (`StandardDecoderModel.BatchedSpeculative.cs`, an `IBatchedSpeculativeTarget` over slots). A hybrid
   stack keeps each row's recurrent state, and the commit sets each slot to the state after the rows it
   kept.
3. **Runs everything else in one forward.** Prompt chunks and plain decode tokens of every other request
   go into one forward (`TryForwardUnified`). A block drafter conditions on the prompt, so its requests'
   chunks come back with their feature rows, and `SpeculativeExecution.CommitPrefill` feeds them to that
   request's drafter.

A request with pending media still runs its chunk through the model's media path on its own slot.

A slot copy (a shared-prefix checkpoint, or a clone of one) stays on the device where the executor keeps
separate device copies (`GraphCapabilities.SeparateDeviceCopies`, CUDA). There, syncing the source
read every cache back at its whole capacity: 134 ms for a 55-token checkpoint. On the CPU the host copies,
because graphs compute on the host bytes themselves.

On `ggml_metal` a state's device copy is host memory too, but not the tensor's own, and the device copies all
of a slot's caches and states in one go (`TSGgml_CopySlotTensors`). Each is read where its newest bytes are: a
device copy, or the host memory of a checkpoint no request ran on. Each is written where it will be read: into
the device copies of a request's slot, or into the host memory of a slot kept for later, and the running slot
is not brought to the host for it. Through the host, a request's clone was written twice, into the new caches
and into their device copies when the first graph bound them, and held twice while the request ran. For a
13,035-token prefix of Qwen4-35B-A3B (480 MB) on an M5 Pro that took 24 to 40 and 37 to 53 ms; the copy takes
about 9 ms.

A clone is made at its request's size (`IPrefixCacheModel.ResolveCloneReservationTokens`: the request's context
and a verify window), so its first step does not copy the rows again into a longer slot. Direct CUDA sizes slots
to the device's room instead. Where the device, or the prefix cache's budget, has no room for the whole
reservation, the clone is only as long as its rows and the first step decides.

Pooled slots keep their device copies. Their states are reset and copied in place (`ResetInPlace`,
`CopyFromInPlace`: write the host bytes, then upload them into the existing copy), so the graphs cached
over a pooled slot replay for its next request. A warmed slot waits in the pool after warm-up. On an
M5 Pro (Qwen3.6-35B-A3B UD-Q4_K_M, `ggml_metal`, 55-token prompt) these took the first request's one-row
step from 23.9 to 15.9 ms.

**Idle state gives the device back.** Where device copies are mirrors of host tensors (ggml_cuda, ggml_vulkan),
a request's slot - new, cloned or grown - first takes back what no running request uses, as much as it lacks
(`GiveBackIdleDeviceMemory`): kept graph arenas, pooled slots' copies, idle graphs, then the least recently used
conversations, whose rows go to the host within the process's memory limit or, without room there, which are
released. A lone request had taken nothing back, and beside running ones every idle slot's copies went at once. A
prompt's optional checkpoint makes its room the same way where that reaches it (`RoomForUnmanagedSlotCopy`), and is
declined otherwise: releasing conversations for it cost the next one in line its state on every turn of a full device.
The primary cache, which no request runs on, starts at a fresh slot's cells and gives its copies back after the
warm-up; the expert placement still reserves the window. A slot the device has no memory for with everything idle
given back is refused with the bytes needed and free (`PlaceRefusedCopies`; HTTP 507), or waits beside running
requests; a request that waits hands the conversation it adopted back to the prefix cache. Encoders ask through one
place for every family (`ModelMultimodalInjector.Expand`): the expansion whose encoder found no memory runs again
once `MakeRoomForMedia` gave idle state back or a running request finished, what it encoded before coming from the
media caches, or ends with the model's refusal. A tower run as a `NetworkGraph` names the weights that have no device copy
yet before it places them (`MediaRoomRequest.Places`), so that they never take a running request's last free bytes. A
prompt step with media that finds no graph memory gives idle state back as a step over slots does and, beside running
requests, its slot (`BatchExecutor.CompleteMediaWithoutMemory`).

**Decode steps without a trace.** A replayed step was still traced to find its cached graph: about 3,400
nodes and 0.28 ms per token on Qwen3.6-35B-A3B, 2% of a decode step. `TryAdvanceDecode` skips the trace
when a decode step repeats the previous one a position on. That needs the same slots (caches, states and
capacity unchanged), every sequence one row further, the same request shape and attention floor, and no
graph dropped since. The kept step's inputs are tagged by how they follow positions (`InputKind`:
positions, write rows, decode masks, the embedded rows, constants). They are rewritten in place, and a
decode mask must stay inside its window bucket (`GraphCapabilities.DecodeWindowRows`, 256 cells). Past its end every
width that a drafter's verify windows take is traced and built once more: with 64 cells on Metal, Mistral 5 lost 2% of
its drafted speed to that on an M5 Pro. A bucket is no larger than the unit of a slot's capacity, which would cut a wider
one off: ggml-metal's attention kernels change with a window's size, and the same position's logits would depend on the
size of its slot. A step with any other input (Flash Next's PLE rows), or a family whose emission has side effects,
traces as before; families opt in with `DecodeStepsAdvance`.
`AdvancedDecodeStepsMatchTracedOnes` checks that every logit equals the traced step's, across a bucket
edge, for one sequence and for two. With it, decode on the M5 Pro (`ggml_metal`, same text) is at parity:
Qwen3.6-35B-A3B 66.5/67.6/67.2 vs legacy 67.0/67.8/67.7 tok/s, and Qwen3.5-0.8B 218.3/218.1/218.5
vs 216.8/212.6/218.1.

The runtime's verify takes exactly the longest draft plus its anchor (`BatchedSpecExactWindow`): graphs
replay per width, and a padded row costs a row. When nothing is drafted, the step is one decode row. A
4-row window for such a step cost 100 ms on Qwen3.8-Flash-Next, the one-row decode 40.

Measured on an M5 Pro (`ggml_metal`, greedy, 200 tokens, legacy family vs the unified step, runs
interleaved):

| Model | Drafter | Legacy, tok/s | Unified, tok/s | Note |
|---|---|---|---|---|
| Qwen3.8-Flash-Next UD-Q2_K_XL | MTP (shared Q8_0) | 32.5, 33.3 | 34.1, 31.5, 32.0 | acceptance 76-78% vs 72-77% |
| Qwen3.8-Flash-Next UD-Q2_K_XL | DFlash2 Q4_K_M | 41.3, 39.4, 39.6 | 38.4, 40.2, 39.0 | runtime drafts 5 at gate 0 |
| Qwen3.6-35B-A3B UD-Q4_K_M | n-gram, quote-back prompt | 113.4, 128.5 | 134.5, 133.7 | same text, 99% acceptance |

A legacy run that loaded while macOS reported 11.7 GB free (0.8 GB expert tier instead of 5.1 GB) is left
out: the window budget, and with route-tail skip the greedy text too, depends on that reading.

### 6.6 Whole-forward graphs (the native lowering, first step)

Hand-fused native graphs were written per family and per mode (decode, prefill, batched, tensor
parallel, verify): 7.3k lines of the native library are such graphs, and the same blocks recur
across them (`flash_attn_ext` in 32 files, `rope_ext` in 26, `mul_mat_id` in 19). The runtime
now emits each step as ONE ggml graph instead (`StandardDecoderModel.Graph.cs` over the generic
builder `ggml_ops_graph_builder.cpp` / `GgmlGraph`): leaves are weights (bound to the cached
device copy by host pointer), state (slot caches and recurrent states, updated in place) and
per-run inputs; the runtime writes norms, projections, cache writes, per-sequence attention on
each slot, dense FFN and routed experts once for every family, and a family adds only its own
pieces (`EmitQueryKey`: rotary, QK-norm, position scale; `EmitRecurrentMixer`: Qwen 3.5's Gated
DeltaNet). Single-device GGML placements use it; other placements keep the per-op path until
their lowering lands. Measured on an M5 Pro, `ggml_metal`, 512 / 128 tokens, tok/s:

| Model | per-op runtime | graph | legacy family code |
|---|---|---|---|
| Hy-MT2-1.8B Q4_K_M | 627 / 14.7 | 4,720 / 141.6 | - |
| Ministral-3-3B Q4_K_M | 429 / 24.7 | 2,651 / 98.3 | - |
| Qwen3.5-0.8B Q8_0 | ~1,750 / 45.7 | 6,996 / 166.6 | 9,370 / 220 (`Qwen35Model` fused graphs) |

Greedy text is byte-identical to the per-op path on all three; Qwen3.5-0.8B perplexity is
50.1337 through the graph and through `Qwen35Model` alike.

**Replay.** Emission is a trace with a 128-bit signature over everything that shapes the graph
(ops, parameters, extents, bound host pointers); per-run inputs (activations, positions, masks,
KV write indices) are outside it. A decode step writes K/V by index (`set_rows`) and attends to
a window padded to 256 rows under a mask, so every token of a bucket has
the same signature. One recording trace serves a step: its signature finds the cached graph, which is
replayed, or its program is built. A cached graph lives as
long as the buffers of the states it binds: a request's window buffers growing, or a conversation's
caches given back, drop the graphs over those buffers and no others. Where a backend can move a graph
(`GraphCapabilities.RelocatesPlans`: ggml_metal, ggml_cpu) it is kept instead, and a step whose program was
built for another slot's caches takes it: the state leaves, the results aliased into them and the views of
both are pointed at the new memory (`IRelocatableGraphPlan.TryRelocate`), nodes, order and compute memory
stay, and the results are the same bits. The next turn of a conversation, in another slot or in its own
grown one, used to build every width of window its drafts reached again: two cycles in five of
Qwen4-35B-A3B's agent tasks, 3 to 4.5 ms each on an M5 Pro. Copies are emitted
only for strided inputs, and where the backend reads row-contiguous strided views (Metal, CUDA,
as the fused Qwen graphs already rely on) the Gated DeltaNet's Q/K/V feed the norms and the
recurrence directly. Qwen3.5-0.8B, `ggml_metal`, after replay: 9,076 / 196.7 tok/s against
`Qwen35Model`'s 9,450 / 220 (96% / 89%); Hy-MT2 4,755 / 168.1, Ministral 2,725 / 107.3.
Perplexity stays 50.1337.

**In-place recurrent state.** The per-token copy of each Gated DeltaNet state (18 x 1 MB on
Qwen3.5-0.8B) was the rest of the decode gap. The builder's alias primitive places an op's
result inside a persistent state buffer (falling back to the copy when the buffer is not
resident); each request's GDN state has a backing buffer [one row's outputs | state], and on
Metal a decode row's recurrence writes onto it in place, as `Qwen35Model`'s fused decode does.
Two A/B rounds, runtime vs `Qwen35Model`: decode 220.8 / 220.2 vs 220.1 / 220.1 tok/s, prefill
9,279 / 9,103 vs 9,472 / 9,521; perplexity 50.1337 both; 96-token greedy text identical.

**ggml_cuda** (RTX PRO 6000 slice, one GPU, 512 / 128, two rounds, main -> graph):

| Model | main | graph |
|---|---|---|
| Hy-MT2-1.8B Q4_K_M | 819-838 / 54.5-58.0 | 7,246-7,296 / 204-206 |
| Ministral-3-3B Q4_K_M | 466-622 / 62.3-64.0 | 4,545-4,820 / 137-138 |
| Mistral-Small-3.1-24B Q4_K_M | 290-319 / 18.8-18.9 | 1,133-1,139 / 25.2-25.3 |

Mistral-Small's greedy text is identical to main; Ministral's differs by design (the YaRN fix
above; perplexity on 1,020 tokens 47.45 -> 42.29). Hy-MT2's diverges after about 25 words:
its perplexity is 148.72 on main's CUDA path and 149.64 through the graph, against an exact
managed reference of 146.39 and 149.45 / 149.50 on ggml_metal (main / graph). Every GGML arm
sits about 2% above the exact value because ggml quantizes activations in quantized matmuls;
the graph computes on CUDA what Metal computes, and main's CUDA prefill (about 9x slower)
dequantized the weights instead, which lands 0.6% lower. Qwen 3.5 on CUDA through the graph: 0.8B 16.1-16.3k / 258 vs `Qwen35Model` 17.4-18.6k /
269-271; 9B 3.1-3.2k / 40.1 vs 3.5k / 40.6 (9B greedy text identical). Its 0.8B perplexity is
50.33 against the legacy 50.07; the exact managed reference is 50.24, every backend scatters
within about 0.3% of it (Metal 50.13, MLX 50.09-50.14), and the runtime is the closer of the two
CUDA arms, so this is rounding, not a quality loss. Qwen keeps `Qwen35Model` on one device until
CUDA prefill and the features below reach parity.

### 6.7 Speculation, draft layers and MLX

**Draft layers.** A NextN / MTP block (`blk.{NumLayers}`: `nextn.enorm` / `hnorm` / `eh_proj`, one
decoder layer, `shared_head_norm` and the trunk's head) is a draft layer of the runtime
(`StandardDecoderModel.Draft.cs`): the family declares `DraftLayerCount`, the slot carries its K/V
rows like any other layer, and the draft step is emitted with the same attention / FFN / expert
code as the trunk, as a replayable graph (or per op off the graphs). A head that resumes after a
gap (prefix reuse, plain steps) masks the cache rows below the resume point (`AttentionFloor`)
instead of keeping a second cache. A catch-up emits only the layer's K/V writes. Qwen3.8-27B
UD-IQ3_XXS, coding prompt, 9 agent turns, greedy:

| | legacy MTP (`Qwen35Model`) | runtime MTP |
|---|---|---|
| ggml_metal (M5 Pro), mean tok/s | 21.3 | 26.7 |
| accepted / drafted | 225 / 372 | 226 / 371 |
| ggml_cuda (RTX PRO 6000), mean tok/s | 28.8 | 36.3 |
| accepted / drafted | 145 / 328 | 146 / 312 |

Text equals plain greedy on both backends through the runtime; on CUDA `Qwen35Model`'s MTP output
does not (its plain text equals the runtime's). DFlash2 on the same CUDA GPU: 45.9 / 46.4 tok/s
legacy vs 45.6 / 44.8 runtime (two rounds, 9 turns each).

**Speculation off the graphs.** Where whole-forward graphs do not apply (MLX, direct CUDA, the
managed CPU) a single-device verify runs per op: `SpecForward` captures the drafter's rows
(DFlash target-layer inputs or the final-normed rows) and every row's logits, and recurrent
states that implement `BeginVerify` / `CommitVerify` keep the state before the window and after
each row (MLX: the Gated DeltaNet scan runs the window row by row and keeps each row's arrays; a
copy is a reference, MLX arrays being immutable). The draft layer has the same per-op form, its
attention floored through MLX's cached SDPA. Qwen3.8-27B on MLX, MTP: 24-31 tok/s against 19-20
plain; 160 tokens equal to plain greedy on MLX and ggml_metal with the same acceptance (111 / 132).

**MLX.** The runtime's Gated DeltaNet on MLX runs MLX's fused kernels with the state in MLX
arrays (it ran on the host: Qwen3.5-0.8B 277 / 50 tok/s); attention reads the cache through a
strided view under MLX's fused SDPA (mlx-lm's update-and-fetch), decode and prompt chunks alike;
the lazy graph is handed to the GPU every 4 layers. Real generation (9 agent turns), tok/s:
Qwen3.5-0.8B 191 vs `Qwen35Model` 175; Qwen3.8-27B 19.3-20.0 vs 20.3; Hy-MT2 140 vs main 34;
Ministral 95 vs main 29. Prompt: 0.8B 10,970 vs 11,744 at 512 tokens, 10,772 vs 12,454 at 2,048
(open). Perplexity of Qwen3.8-27B on 2 x 512 tokens: ggml_metal 24.48, runtime MLX 24.54,
`Qwen35Model` MLX 25.35.

**Media and multi-axis rotary.** Media embeddings (an image's encoder rows) are queued once for
every family (`StandardDecoderModel.Media.cs`; Mistral 3's copy is gone) and written over their
placeholder rows before the first layer. A family with a multi-axis rotary declares its sections
(`RotarySections`; Qwen-VL's interleaved M-RoPE `[11, 11, 10, 0]`): the prompt expander stages each
chunk's (T, H, W) table, the graph lowers it to `ggml_rope_multi` (`GGML_ROPE_TYPE_IMROPE`), the
per-op path rotates those rows on the host by the same rule (pair i takes H when i mod 3 = 1 and
i < 3 x sections[1], W when 2 and i < 3 x sections[2], else T), and past the table every row
rotates at KV index + a per-sequence delta that the slot and checkpoints carry (file version 2).
A synthetic 2 x 4 image span and the decode after it agree across the graph, the per-op path, the
managed reference, MLX and `Qwen35Model` (ggml_cpu and ggml_metal). Qwen 3.5 loads its Qwen-VL
tower on the runtime (`Qwen35RuntimeModel.Multimodal.cs`); a real tower is not yet validated end
to end.

**Small weights.** Graph weights of any size bind to cached device copies (norms and per-head
gate constants under 4 KB were uploaded every run, a synchronous copy each on CUDA): Qwen3.8-27B
ggml_cuda decode 33.2 ms / token against `Qwen35Model`'s 33.5 (it was 34.4); prompt 501 vs 486 ms
for 512 tokens.

**Whole-layer stages.** A local layer split runs one graph per stage on its own device (bound to
that stage's caches, states and weights); the rows pass from stage to stage through the host and
the last stage runs the head; captures come from whichever stage holds their layer, a verify's
recurrent commit runs per stage, and a draft layer sits on the last stage (placed with the last
decoder layer). Two RTX PRO 6000 (ggml_cuda), `--layer-split 2` vs one GPU, 512 / 128 tok/s:
Qwen3.5-9B 3,058 / 40.7 vs 3,235 / 41.0; Qwen3.8-27B 946 / 29.5 vs 973 / 29.6 (the per-op stages
this replaced ran Hy-MT2 at 623 / 65 against 7,246 / 205 on one GPU). Greedy text is identical to
one GPU; 27B speculation across the two stages equals plain greedy (MTP ~36 tok/s, DFlash2 ~43).

**Mixed-type in-projections.** A Gated DeltaNet whose four projections are quantized differently
(the unsloth UD mixes) is not packed on one device: the graph runs the four products, and the
per-op path runs that layer's mixer as its own graph (`RunRecurrentMixerGraph`) instead of a
requantized copy, so both paths compute the same thing.

### 6.8 Backends as executor plugins

The runtime does not run a step on a backend: it records it as a backend-neutral program
(`TensorSharp.Core/Graph`: `GraphProgram`, built by `GraphProgramBuilder`) and hands it to the
`IGraphExecutor` registered for the allocator's type. A backend assembly registers its executor from
a module initializer (`GraphExecutors.Register`); the runtime only reads `GraphCapabilities`
(strided views, in-place state aliasing, concurrency reorder, decode window bucket, tensor
parallelism, quantized KV caches, host-pointer binding, whether plans replay). The program's leaves
are weights, states and per-run inputs, each carrying its object (a `Tensor`, or an `IGraphWeight`
for quantized blocks, `IGraphExpertWeights` for stacked experts); the ops have ggml's semantics.

The shared decoder offers ragged prefill joins, batched FP32 GDN scans, and prompt greedy IDs through
executor capabilities. Indexed KV writes and dense decode attention have separate shape checks, so a
four-query-head decoder can use the former with two KV heads. An executor that implements
`IHostStateGraphExecutor` clears the device copies of a recycled slot's states where they live, those that
lie beside each other as one range, and gives the host pages under them back to the system (they read as
zero when somebody asks) instead of writing zeros into memory that no step reads: for every layer, stage
and rank of the slot. Each recurrent state enumerates its own buffers and alias keys and resets its own
metadata. The graph's ordinary operations and the state's ordinary reset supply the fallback when the
executor declines a request. A state class that enumerates nothing takes that fallback for every request,
unnoticed: its states are cleared on the host one after the other and uploaded whole.
`PooledSlotHandOverTests` therefore knows every class of
state, whether it enumerates its buffers, and the families whose slots it hands over: the next request
finds an unused slot's states in host and device memory, and its logits.

Prompt graphs can also describe causal masks by their bounds. A capable executor materializes a mask
on its compute stream only when the compiled graph reads it. For a sparse selection region with
canonical cache blocks, the GGML CUDA executor can feed the existing TopK selection directly to
attention. The family describes its selection and cache layout. The executor checks the tensor
geometry and chooses the kernel.

The GGML executor also owns admission and launch geometry for decode hyper-connection reads,
scatter preparation and shared-expert overlap. Families supply their tensor operations,
eligible weights, and where a later block can reuse a prepared read.

Native Safetensors decoders register a `SafetensorsSnapshotAdapter` alongside their serving contract.
The shared loader resolves directories, indices and shard paths, validates the load plan, and hands the
opened layout to the registered factory. The model's adapter defines the translation for its checkpoint.

* **GGML** (`GgmlGraphExecutor`): a program is one ggml graph, leaves bound to cached device copies by
  host address, replayable programs cached by signature. Behaviour is unchanged by the refactor (CUDA
  27B same-session A/B: prefill 962 vs 967 tok/s, decode 29.6 vs 29.6).
* **Tensor backends** (`TensorGraphExecutor`, Core): an interpreter that runs a program node by node
  on the backend's tensors. ggml extents and byte strides become views over the same storage, so
  cache and state writes land in the leaves' tensors; generic ops go through `Ops`; a plugin overrides
  the kernels it has (quantized products, attention, the delta rule, the causal conv, softplus,
  add+norm). A plan validates its ops once; a step kind that already ran as a recorded program
  *streams*: its nodes run as they are emitted, overlapping the device, since nothing in it can be
  rejected half way. A residual add and an RMSNorm wait for their consumer, so a norm scaled by a
  weight is one weighted norm, and with the plugin's kernel the add before it joins. Attention reads
  the mask's host values and picks the fused kernel's mode (none, causal from the last key, a floor of
  masked keys) or applies the mask as given. Layer boundaries are scheduling hints (MLX starts the GPU
  every 4 layers). Outputs may stay on the device (`IGraphTensorOutputs`), which the per-op recurrent
  mixer uses. Every copy goes through one primitive that converts element types; views are bounds
  checked, because a view past its storage would corrupt memory instead of failing.
  * `ManagedGraphExecutor` (CPU): the managed GEMMs. `MlxGraphExecutor`: MLX's quantized and direct
    F32 products, fused SDPA on the cache views (GQA native, q cast to the cache type), the gated
    delta kernels (T=1, blocked prompt, per-row snapshots), depthwise `conv1d`, `logaddexp`,
    `AddRmsNorm`, the plan on MLX's worker thread (no hop per op). `CudaGraphExecutor`: the backend's
    quantized products and the per-op path's cache kernels (head-first cache writes, GQA decode
    attention, KV expansion with half-operand prompt GEMMs; a single KV head's cache binds without its
    head extent and is viewed with it again), broadcast operands gathered (CUDA's binary kernels take
    same-shaped operands), `tensorsharp_graph_kernels.cu` (ggml-semantics gated delta rule, softplus,
    ssm_conv), and routed experts with the per-op path's MoE kernels (below).
* **Memory:** a node's tensors are released after its last reader (counted from the recorded program;
  a streamed step checks it is the template node by node). Holding a step's intermediates to its end
  overflowed the CUDA allocator's cache (driver frees synchronise) and held gigabytes on a prompt chunk:
  CUDA Hy-MT2 prefill went from -32% to -5% of the per-op path with it, MLX prefill +4%. The ops of a
  fused region that never run (its kernel computed the results, or the results did not need them) spend
  their reads when the region closes; before that, a region's inputs lived to the step's end - Qwen3.5-9B
  Q8_0 on direct CUDA held ~180 MB per Gated DeltaNet layer of a 1.8K-row prompt chunk (the packed
  in-projection's product and its blocks) and ran out of memory on a 16 GB RTX 2000 Ada; it now stays at
  12.3 GB through the chunk.
* **One executor per allocator:** an executor that binds tensors by object allocates its per-run tensors
  on its allocator's device, so the runtime keeps one per allocator (`ExecutorFor`): each stage of a
  layer split and each rank of tensor parallelism runs on its own, and a stage's states bind through the
  executor of the device they live on. A layer split on direct CUDA had faulted (illegal address) because
  the rank scope handed recurrent states built for all layers at once the current stage's allocator;
  `CudaGraphExecutor` now names an operand on another device before launching instead.
* **Qwen 3.5's recurrence** is one emission and one tensor state (`DeviceGdnState`) on every backend
  with an executor; the MLX-only recurrence is gone, and the per-op path runs the layer's mixer
  program. Under tensor parallelism the tensor backends trace each rank's heads (per-rank graphs, below).
* **Direct CUDA decode copies:** a decode row's delta rule writes [row outputs | new state] straight into the slot's
  backing (`InPlaceStateAlias`; the kernel's warps read their state rows before writing them back), and a copy of a
  view with leading unit extents keeps the view instead of copying it contiguous first - the conv window's update had
  run a pitched copy of 6144 rows of 3 floats per layer (124 us each, 32% of Qwen3.5-0.8B's decode GPU time). RTX 2000
  Ada, Qwen3.5-0.8B Q8_0: decode 109 -> 141-156 tok/s (Qwen35Model 175-178; the GPU time per token is now below its,
  the rest is launch overhead), 9B 18.8-20.1 -> 22.6-23.0 (Qwen35Model 22.6-22.7). Greedy text unchanged. A prompt
  chunk's delta rule runs four state rows a warp (`ts_graph_gated_delta_net_rows4_f32`, the same bits): 9B 1.8K
  prefill 576 -> 220 ms of GPU time (the per-op scan: 170 ms), 0.8B prefill 600 -> 436 ms.
* **Direct CUDA's row sums:** every gated delta rule of a 64- or 128-wide head (decode rows, verify windows and their
  scans, the batched verify's region, the commit's re-step) sums a value row's keys over eight lanes (`ts_graph_gdn8_*`:
  16 keys a lane and three butterfly steps a dot product, four rows a warp), the layout of 038fb303's direct engine; the
  32-lane kernels serve other widths. Each state element keeps the operations and their order; only the sums' grouping
  changed, in every kernel at once, so verify windows and commits stay the decode rows' bits.
* **Routed experts on direct CUDA:** `CudaGraphExecutor` serves `GraphFusion.RoutedExperts` (the
  renormalized routing) with the per-op path's kernels: decode and verify rows (up to 32) route and run
  their experts on the device through tables of the members' resident copies
  (`TryMoEExpertFFN{Decode,Prefill}SwiGLU`), with no host read; a prompt chunk routes on the host and runs
  each selected expert once over its rows (`TryMoEScatterAddWeightedRows`). Before it, the region's ops
  ran with `sum` on the host. The router itself (shared with Qwen35Model's per-op path) is a warp top-k now (the
  same experts and weights, listed by descending logit; the serial scan in one thread took 69 us a call over 256
  experts): Qwen35Model's direct-CUDA 35B decode 66.3 / 61.9 -> 81.1 / 74.2 tok/s, the runtime 57.0 / 55.3 -> 58.3 /
  60.6 (it is bound by launches; Qwen35Model captures CUDA graphs). Qwen3.6-35B-A3B UD-Q4_K_M, one A40: decode 18.2 -> 43.5 tok/s (short
  prompt) and 18.7 -> 36.7 (1.8K), the 1.8K prefill 24.7 -> 3.9 s; Qwen35Model's fused path is 66 / 62
  tok/s and 1.8 s. The greedy text equals the ggml_cuda runtime's.

#### Expert placement under a layer split

A layer split on discrete GPUs plans each stage against its own device (`PlanCudaStages`): the experts of a stage's
trailing layers that fit its GPU's free memory beside its share of the caches and float weights stay there, its first
layers run at the host seam. Without it every expert counted as resident: Qwen3.8-Flash-Next UD-Q2_K_XL (75 GB) over 2x
A40 asked stage 0's graph for a 21 GB compute buffer and did not load. The whole-layer balance no longer counts weights
no device holds (the 28.8 GB PLE table had been charged to the head's stage, leaving the last A40 10 of 48 layers). Now
24/24 layers, 14 of 48 layers' experts on the host (13.6 GB read from the mapping): decode 3.4 (short) / 5.0 (4K)
tok/s, 4K prefill 98.7 s, against Qwen4ExpModel's 4.9 / 7.6 and 59.8 s on the same VM (both read host experts from a
network volume).

#### Tensor parallelism as per-rank graphs

On the tensor executors (direct CUDA; the managed executor of a simulated group) `--tp T` runs each
step as T programs, one per rank on its own executor: the rank's heads, its shards of the projections
(and of every routed expert, split by width like a dense feed-forward), its caches and recurrent state.
The runtime emits the ranks block by block on one thread (`EmitRankedStep`) into their executors'
streams, so each rank's ops run as they are emitted and the devices work at once. A block's partial
(attention or mixer output, feed-forward) goes through `GraphOp.AllReduce`: each rank hands it to its
group's `IGraphCollective`, and the last rank's arrival runs the group's all-reduce in place - the block
order guarantees every rank reached it before any rank reads the total. A kind's first step records the
ranks' programs (nothing runs) so their streams release tensors by the readers. Rank 0 runs the head.
Replicated weights are resident on every rank's allocator, rank 0's included: the CUDA quantized cache
is keyed by allocator, and the model's own allocator of a GPU is another one with its own stream
(Qwen3.6-35B-A3B decode went from 19.9 to 29.9 tok/s with rank 0 on its own copies). Speculation
verifies on the ranks' graphs: each rank's recurrent states keep their verify window and the commit runs
per (stage, rank) on the rank's share of the heads (`CompileForDevice`); a NextN/MTP draft layer is not
sharded and runs whole on rank 0 (its KV cache holds every head there, none on the other ranks).

On GGML (ggml_cuda with a device collective) the same ranked emission feeds an executor that compiles
whole programs (`IRankedGraphExecutor`): each rank's program is compiled into a ggml graph on its own
device (`CompileForRank`), its `GraphOp.AllReduce` nodes are the graph's segment boundaries (the native
builder's `OP_ALLREDUCE` returns its contiguous F32 partial and records it), and the ranks' graphs run
together through the existing segmented driver (`TSGgml_GraphRunRanked` over `tsg::tp_execute_plans`):
every rank's segment is submitted, the partial is summed in place on the devices, the next segment
follows. Decode and verify partials are summed in exact F32; a prompt chunk's take the transport's own
reduction (upstream NCCL rounds wide F32 sums to BF16, as Qwen35Model's tensor-parallel graphs accept),
unless the family needs exact sums throughout (Flash Next: `ExactTensorParallelSums`). Decode kinds
replay: a later step re-traces only to bind its inputs and finds the ranks' plans by their combined
signature, and a decode step one position on from the last advances every rank's kept step in place
without a trace (`TryAdvanceRanked`; each rank owns its position input, which the advance bumps).
2x A40, ggml_cuda `--tp 2`, runtime / Qwen35Model decode short / 4K tok/s: Qwen3.5-9B Q8_0 86.1 / 84.0
vs 94.4 / 91.8, Qwen3.6-35B-A3B UD-Q4_K_M 105.6 / 100.9 vs 106.3 / 105.1; 4K prefill 1.17 vs 0.91 s
(9B) and 1.14 vs 0.96 s (35B) - both gaps open. Shards and replicated weights are preloaded on every rank's device,
one thread rank by rank (a ggml preload lands on the calling thread's active rank); routed-expert shards
are preloaded too, since each rank's graph reads its slices device-resident. The earlier alternative, the
whole step as one graph on ggml's meta device behind `TS_GRAPH_TENSOR_PARALLEL=1`, was never the default and
no longer loaded a model (2026-11-28: "sharded no weights"); it was removed with its native builder support, and the
variable is now refused with that advice.

Flash Next lowers per rank as well: the recurrent and attention heads and the experts' width split as
Qwen 3.5's, while the hyper-connection mixes, the PLE and QSA's indexer (its keys, its block selection)
run whole on every rank from replicated weights and the rank's own copy of their state (the indexer
cache, the PLE conv history), so every rank picks the same blocks. On simulated devices it matches one
device to 1e-4 dense and selecting, with BF16 weights; with Q8_0 weights the ranks' repacked
in-projections round apart from one device's by the activation quantization (8.5e-3 for Qwen 3.5's
dense fixture, 1.7e-5 in BF16).

The local group's peer-to-peer self-test now also runs a kernel that reads the other GPU's memory through
the peer mapping. On the 2x A40 VM (PXB, a virtualized PCIe switch) the driver grants peer access, the
copy-engine round trip passes, yet kernel loads read NaN every time and peer copies lost whole buffers in
about a third of runs (fresh buffers on first use) - Qwen3.5-0.8B `--tp 2` printed garbage on both the
runtime and Qwen35Model. Such a pair is demoted to host-staged transfers (as `TENSORSHARP_TP_DISABLE_P2P`
does by hand), which measured correct and no slower there (0.8B: 26-33 tok/s), and its peer access is
turned off again: the contexts are the devices' primary ones, shared with ggml's CUDA backend, whose
cross-device copies in the same process otherwise kept using the broken mapping (MuseSpark's ggml_cuda
layer split failed after a group had enabled it).

Direct CUDA, 2x A40 (PCIe), host-fenced all-reduce, nothing loads GGML: Qwen3.5-9B Q8_0 decode 30-35
tok/s short / 22 at 1.8K (Qwen35Model's TP 26.3 / 23.6; the per-op runtime path was 15.5 with a 72.8 s
long prefill), Qwen3.6-35B-A3B 19.9 / 17.8 tok/s with the short prompt's text equal to one GPU's. Both
models fit one A40, where they decode faster (46.8 and 43.5): the 2 all-reduces per layer cost more than
the halved weight reads on PCIe. A stream-ordered all-reduce (events instead of host fences) measured
slower here (28.6 vs 35.3 tok/s, ~100 us per cross-device event chain) and was not kept.

Measured on an M5 Pro (2026-11-10), MLX, `--bench-prefill 512 --bench-decode 128`, same binary with
the tensor executors on and off, interleaved:

| model | prefill tok/s (executor / per-op) | decode tok/s (executor / per-op) |
|---|---|---|
| Hy-MT2 1.8B Q4_K_M | 5,585 / 5,440 | 147.9 / 147.7 |
| Ministral 3B Q4_K_M | 3,219 / ~3,180 | 93.5 / ~94 |
| Qwen3.5-0.8B Q8_0 (runtime) | 8,942 / 10,970 (per-op MLX recurrence, before) | 189.0 / 191 |

Direct CUDA, one RTX PRO 6000, same binary, executor / per-op: Hy-MT2 prefill 5,062 / 5,312, decode
126.9 / 125.7; Ministral 3,076 / 3,264, decode 99.6 / 100.6; Qwen3.5-0.8B (runtime) 8,265 / 117,
decode 165.7 / 72.4 (the per-op path runs the recurrence on the host). The dense prompt gap (~5%) is
open.

Greedy text is identical between the two paths (Hy-MT2, Ministral, 96 tokens).

#### Fused regions, lazy copies, aliases

* **Fused regions** (`GraphFusion`, `BeginFused` / `EndFused`): a family marks ops that compute named
  results from named inputs. The ops stay the reference: an executor without a kernel for the kind runs
  them. A region may hold others (the inner ones are part of it when the outer is served) and, for a kind
  that says so, the state writes its kernel does in place. A tensor executor with a kernel for the kind defers the region's ops and
  runs its kernel; a node inside is computed only if something else reads it, and a declined kernel runs
  the ops. Qwen 3.5's recurrence has two: `DeltaNetPrep` (the gates, the causal conv over
  [window | rows], silu, the L2-normed Q and K) and `GatedRmsNorm` (the output norm times silu(z)), each
  one Metal kernel on MLX and one CUDA kernel. Results follow the kind's documented shapes; inputs go to
  the kernel in their canonical shapes (an input that arrived 4-D once read the wrong row count), and the
  MLX prep kernel reads them through their strides: a prompt chunk's row blocks of the packed input
  projection are views, and making them contiguous cost about 3 ms per 1,024 rows on Qwen3.5-0.8B.
  Every family's dense FFN is a third kind, `SwigluFfn` (unscaled quantized weights): MLX runs a prompt
  chunk's three products with F16 activations between them, as the old fused prefill FFN did (the per-op
  F32 round trips cost Qwen3.5-0.8B's prompt 9 ms per 1,024 rows); decode rows run the ops.
  A softmax-gated MoE layer's routed experts are a fourth kind, `RoutedExperts` (x, the router logits and
  the three expert stacks in; the weighted sum out). The interpreter's ops sorted the logits on the host
  through a delegate, summed the weights through MLX's CPU fallback (a second sync per layer), regrouped
  the rows for each of the three products and added the K outputs one view at a time. On MLX a decode row
  now keeps the top-K on the device when every projection has a batched kernel (IQ2_XXS). Otherwise one
  read of the logits routes it, gate and up run as one batched kernel where they can, and the down
  projections run per expert. A prompt chunk or verify window routes all rows with one read, runs each
  expert used once over its rows, and sums with one batched product. Qwen3.6-35B-A3B UD-IQ2_XXS (down
  projections IQ3_S / IQ2_S) on an M5 Pro, runtime / `Qwen35Model`: decode 35.4-36.9 / 28.7-33.2 tok/s
  (22.7 before), 55-token TTFT 339-367 / 413-452 ms, 1,825-token prompt 1.70 / 16.07 s (same text),
  perplexity 14.7301 / 14.7150.
* **A prompt's own nodes on ggml_metal:** from 17 rows on, the native builder serves `DeltaNetPrompt`, a delta-net layer's
  whole mixer from its input projections to the gated output, conv window and state written in place (sigmoid output gate
  only), and lowers `HcRead` and `HcScatter`, the hyper-connection read and write, and the dense
  products to kernels on the tensor API (`tsg_step_rows`: products of halves in tiles of 32 rows, whose one conversion the
  products of the same rows share; a Q6_K matrix, as a rule the output head, from 9 rows on, so that the rows several
  requests verify at once take it too: 16 requests' 64 rows went from 94 to 89 ms). A write whose streams only the next read takes norms them for it in the same pass, and a
  read whose mix only dense products and routed experts take leaves it as their half rows. `NgramLayer`, Qwen4's n-gram layer behind
  its two products, is one node: a gate a stream, the convolution over the sequence's rows before, the new streams and, in the same
  pass, what the next read norms of them (3 ms of a 4,096-row step on an M5 Pro, 23 as ggml's operators). The mixer is two nodes on the tensor API (`tsg_gdn_blocks`), which take the
  projections as halves and leave the gated output as the half rows its projection reads: the recurrence over blocks of 16
  rows, each block's 16 x 16 system solved and its rank-16 update of the state a product of halves, then the gated norm.
  Elsewhere it is one node that scans row by row (`tsm_gdn_prompt`). A masked flash attention over F16 caches is a node on the tensor
  API too (`tsg_metal_prompt_attn.h`), whatever the mask: 32 rows of (step row, query head) share a threadgroup and the cells that any
  of them sees. A causal mask that comes as its pattern is not read; of a `TopKMask` the node takes the operands, lists each
  threadgroup's cells from the picks, and the mask is never computed; another mask's values join the scores. Picks that come from an
  index of 128 columns a head are a node in front of it (`tsg_metal_prompt_picks.h`): the index's scores in tiles of 64 rows and 64
  blocks, and of each row the best ones from one reading of its scores, which a sample of them has cut down before; the scores are
  not kept, where ggml's take 480 MB of a 4,096-row step behind 60K cells. Without the tensor
  API, a flash attention that carries a selection's width (`FlashAttnExt` ip[1], a bound on every mask row's finite cells) becomes,
  over a window of 12K cells or more, a node that compacts the mask into cell lists and attends only those (`tsm_qsa_compact`,
  `tsm_qsa_attn`); decode and verify rows that the step's own attention does not take pass the bound to ggml
  (`ggml_flash_attn_ext_set_n_kv_max`). All of them are nodes of the graph (`owned_node`), encoded in the command buffers of
  ggml's nodes, their operands and results in the graph's memory. The region's ops are numbered but not built.
  Prompt chunks on Metal over an F16 or block-quantized cache also write K/V by index and attend its window padded to 64 rows
  (`PaddedCacheAttention`): ggml-metal's tensor-API flash attention takes F16 K/V in windows of 64 only. An
  F32 cache keeps the fresh F32 rows (exact, and no faster the other way). Flash Next UD-Q2_K_XL, 3,608-token
  prompt, M5 Pro: 7.3-7.5 s before, 5.79-5.85 s after, `Qwen4ExpModel` 5.69-5.83 s (same text as before);
  Qwen3.5-0.8B perplexity 19.8009 for both paths, Qwen3.6-35B-A3B Q4_K_M 1,825 tokens 1.03 s against
  1.05 s.
* **Rows that nothing reads:** a prompt's step that ends it computes its last layer's feed-forward, experts too, for the row the
  head reads (`PrunesLastLayerRows`), and one whose stream nothing reads leaves it out: the last mixer then only writes its cache.
  Experts on the host keep every row (a few rows run as a decode step's there, without the low-ranked routes to experts that the
  tier misses), and so does a layer whose routes are counted for a later load's tiers.
* **A few-row step's own nodes on ggml_metal:** a decode or verify step takes a few rows through many small kernels, each behind a
  barrier of its own, and on the shader cores a second row costs as much as the first. The native builder serves whole regions of such
  a step as nodes of TensorSharp's own (`TS_METAL_STEP_KERNELS` has a bit for each), whose products run on the neural accelerators of
  an M5-class GPU: a routed expert layer from its router to the weighted sum, a hyper-connection read and write, a dense Q8_0
  product (`tsg_metal_step.h`; `eng/metal-step-bench` times it without a model), and a layer's attention (`StepAttention`, `tsg_metal_step_attn.h`). Two more need no tensor API:
  a delta-net layer (`DeltaNetStep`, `tsg_metal_gdn_step.h`: a window reads the state once and saves its scan inputs, from which the
  commit moves the state past the rows kept, for all sequences at once and without a graph) and a DFlash2 drafter's convolutions and
  walk. One node serves every sequence of the step: it finds their caches and states through a table of device addresses, so several
  requests' windows are as many nodes as one's.
  `StepAttention` runs from the projections to the gated output: the norms and the rotary of Q and K, the writes into each sequence's
  F16 caches, the attention, the gate. Its tiles are 16 or 32 rows of (step row, query head) by 32 cells; a row attends the cells up to
  its own by the cells' order, so no mask is read; the exponentials follow each row's largest score so far, which spares a pass over the
  scores; and a long window goes in shares of cells that run side by side and join weighted. It takes heads of 128 or 256 columns
  and up to 16 rows of up to 64 sequences. In a layer that selects cells (`SelectedStepAttention`) the same node scores the blocks by
  the row's index queries, keeps the best of them (of equal scores the earlier block) and attends those and the cells behind them;
  `BatchedQsaKeys` keeps the index in one node. A verify of 16 requests' 4-row windows of Qwen4-35B-A3B takes 81 ms with the node
  and 89 ms with the ops, one of 16 requests' single rows 46.5 and 49.9 ms (M5 Pro). Over long windows the node is level with
  ggml-metal's flash attention: Qwen3.5-9B decodes 32.7-32.9 tok/s against 32.4-32.5 behind 1.7K tokens, and 25.7-26.7 against
  25.9-26.6 behind 34.7K. Since a row ends at its own cell, one window covers every sequence of the step and grows by 256 cells. With
  a bucket of 64 cells for each sequence, 16 requests verifying four rows left one of theirs at four steps in ten, and each such step
  was traced and built anew, about 20 ms: the steps now take 76 ms on average, 85-90 before.
  A block drafter's layers run on the same kernels over their rings (`RingStepAttention`): caches of floats, and for each row a span,
  the first cell that it sees and how many from there on, round the ring's end. `DFlashBlockWindow` fills a block's mask and its spans
  by one rule. `RingKeys` stores the keys and values that a verify step projects for the drafter, every sequence's at once. Drafting
  seven tokens for each of 16 requests takes 7.3 ms instead of 10.1, for 8 requests 4.4 instead of 5.6, for one the same 2.6.
* **Mistral 5's own nodes (`nemochonk`), on ggml_metal and ggml_cuda:** the family's operators are regions of the IR that any executor can
  run as elementary ops, and that the native builder serves as nodes of TensorSharp's own. `DeltaProduct` is a recurrent layer's mixer
  from the projections to the gated output: the convolution over the sequence's last rows, then three rank-1 updates of a 128 x 64 state a
  head and token, the state held in registers while the scan runs. It serves every sequence of a step, a window of drafted tokens keeps
  its rows instead of a state for each, and `DeltaProductCommit` moves the states past the rows kept. `WideRead` and `WideWrite` are the
  diagonal read (with its RMS norm) and write of the three residual streams, a write and the read behind it one pass. `IndexPicks`
  chooses the 2,048 cells of a sparse attention layer (`tsg_delta_product.h`, `tsg_wide_residual.h`, `tsg_metal_prompt_picks.h`).
  Routed experts without a gate matrix have kernels for few rows and for prompts on both backends (`tsg_metal_few_rows.h`,
  `tsg_metal_prompt_experts.h`, `tsg_routed_experts.h`). Layouts and masks are the ones above, so batched steps, verify windows,
  `--tp` and `--layer-split` take the same nodes. `TS_METAL_STEP_KERNELS` and `TS_CUDA_STEP_KERNELS` switch them off by part.
* **K-quant products of a few rows on ggml_metal:** ggml-metal multiplies one or two rows in F32, more of them in halves, so a verify window
  and a decode step differ in the fourth digit. `tsg_few_rows.metal` takes a row as two half rows (the rounded values, and what the
  rounding left, scaled by a power of two), which gives the F32 product to about 1e-7 in one pass over the weights for up to eight
  rows on the neural accelerators. It takes Q4_K matrices from 3 rows and Q5_K from 2, in every family whose rows are RMS-normed, because
  the halves need a bound on the rows, and routed expert stacks up to 64 rows. From 9 rows on a dense K-quant product takes its rows as
  halves, as ggml-metal's do, and up to 32 of them share a pass over the weights (`tsg_step_rows.metal`): 16 rows of a Q4_K matrix
  [3072, 9216] take 74 us where two passes at F32's precision took 100 and ggml-metal takes 142, and 32 rows 81 instead of 177 and 340 (M5
  Pro). A prompt's 512 rows and more take 21 to 33% less time than in ggml-metal's kernels.
* **Prompts with INT8 activations on ggml_metal:** a program may allow it (`GraphProgram.PromptInt8Activations`): Mistral 5's and Qwen4's
  do (`StandardDecoderModel.RoundsPromptRows`), and `--prompt-products` decides otherwise for either and for any other family. From 17 rows
  on, `tsg_int8_rows.metal` rounds the rows once, 32 inputs a scale, for every matrix that reads them, and multiplies INT8 by INT8, of which
  the neural accelerators of an M5 Pro do 32 TMAC/s against 16 in halves. A chunk of 512 rows or more first unpacks a matrix into planes, its
  codes a byte each where the accelerators want them, once for all of the chunk's products with it: a Q4_K, Q5_K or IQ4_XS product runs at
  25 to 28 TMAC/s then, at 17 to 19 from the file's blocks, against ggml-metal's 10. Q8_0 matrices, which halves serve well, gain by it
  from 4M weights on, and Q6_K stays in halves. `tsg_int8_experts.metal` does the same for expert stacks of IQ1_S to IQ3_S and Q3_K from 8 of a
  chunk's rows an expert on (12 in some of the formats, 30 in Q3_K), 128 rows to one unpacking. Qwen4's gated Q4_K and Q5_K experts would have
  to lie in memory as planes to gain, and stay in halves. The rounding moves a product by 0.2 to 1% of its size. That it does not move the
  quality of the replies was measured by the likelihood of real text behind such prompts ([Mistral 5](../models/mistral5.md#speed),
  [Qwen 4](../models/qwen4.md#speed-on-an-m5-class-mac-ggml_metal)). Decode steps and verify windows never round.
* **Dense products grouped by their rows on ggml_cuda:** ggml-cuda launches a kernel a product, and a product of one row lasts
  hardly longer than a launch. In programs that ask for it (`GraphProgram.GroupedRowProducts`) the builder joins the products
  of one or two rows that read the same rows (`tsg_grouped_products.h`), which made a decode step of Mistral 5 7 to 9% faster on an A40.
  From four rows on ggml-cuda's own kernels are faster and stay.
* **Attention without a mask, and what surrounds a wide product, on ggml_metal:** a picture or sound tower's flash attention over
  every row was more than half of an encode, because ggml-metal's tensor kernels serve a few head widths alone. `tsg_full_attn`
  takes heads of 64, 72, 80, 96 or 128 columns from 17 rows on: it rounds the keys and values to halves itself, and each simdgroup
  carries 16 rows of one head past all keys. In steps of more than 16 rows the kernels of the dense products also take in what each
  used to cost a pass over the rows: the norm in front (a layer norm or an RMS norm whose half rows the product reads), and the bias, the
  residual and the GELU behind (`tsg_rows_normed`, `TSG_ROWS_THEN` in `tsg_step_rows.metal`). An op whose result something else reads
  too is still computed for that reader. A float matrix of 64 tiles of 64 x 64 or more is multiplied where it lies, at 31 TFLOP/s
  against 24-28 on an M5 Pro. There an encode of 768 x 768 pixels by Qwen4's tower takes 104 ms instead of 284, and one of
  1024 x 1024 by Qwen3.5-9B's 216 instead of 715, by Gemma 4 E4B's 70 instead of 96 and by Muse Glimmer 1.5's 1,301 instead of
  2,017. Graphs of several ranks and diffusion graphs keep ggml-metal's attention.
* **Work nobody waits for, on ggml_metal:** the commit that moves the delta-net states past a verify's kept rows hands the host
  nothing, so it is only queued and the next graph runs behind it, ordered by an `MTLEvent` (`IGraphPlan.RunQueued`,
  `TSGgml_CommitDeltaNetWindows`). It gives way, too: a graph that neither reads nor writes what the queued commits touch, as a rule
  the next draft, goes ahead of them. The commit is encoded and held back, the draft is submitted with the reads of its results, then
  the commit, which runs while the host takes in the proposals (`StreamPlace` in `tsg_metal_stream.h`). Only the first graph after a
  commit decides, every other one submits what is held and follows it, and a host read of a state waits for the commit that writes it
  (`host_read_barrier`). Verifying eight rows for each of four requests of Qwen4-35B-A3B, a
  cycle takes 59.5 ms instead of 61.6, for one request 27.1 instead of 27.4 (M5 Pro).
* **Products of experts on GGML (Metal):** ggml-metal's matrix-matrix `mul_mat_id`, which it takes from 32 rows over
  experts of 64 columns or more, has kernels for 1, 2, 4, 5, 6, 8, 9, 10, 16 and 22 routes a row only. Its
  `supports_op` does not check, and a product of another count aborts the process when it is encoded (Inkling 2's
  synthetic top-3 did). The builder's `MulMatId` lowering (`experts_product`), which every family's expert products go
  through, runs such a product with every (route, row) a row of its own with one route: ids `[1, routes x rows]`, a
  per-route input as it lies or a shared one repeated for its routes, and the result `[ne1, routes, rows]` as it lies.
  ggml-metal tiles a product's (route, row) entries by expert whatever the routes a row, so this is bit for bit the
  routes' own products (`NetworkGraphSpeechFoundationTests.ExpertsAtAnyRouteCount*`). On an M5 Pro (Q8_0, 32 experts of
  2304 x 2304, 512 rows) 7 routes take 3.26 ms against 3.08 for 8 and 3 routes 1.83 ms against 1.89 for 4. Every other
  backend, the mat-vec path and the counts with kernels take one `ggml_mul_mat_id`.
* **INT4 weights with INT8 activations on GGML (Metal, CUDA):** a checkpoint trained with INT4 weights in groups of 256 and
  dynamic INT8 activations (Muse-Glimmer 1.5's INT4 release) reaches a GGUF as Q4_K whose 256-value blocks repeat one
  scale and one offset eight times. `GroupedInt4` recognizes such a file, and the shared decoder marks its programs
  `GraphProgram.TokenInt8Activations`: a program attribute, so any family and any executor may honour it. Where the backend has
  kernels (`GraphCapabilities.TokenInt8Products`), the builder's `MatMul` lowering emits a node of TensorSharp's own
  (`TSG_GRAPH_INT4_PRODUCT`) that reads a packed device copy of the weight (`tsg_int4_groups.h`: tiles of 32 rows, 135 bytes a
  group instead of 144, in the order the kernels read them). The copy takes the weight's place: a leaf that only such products
  read is neither bound nor uploaded. The activations take one INT8 scale for each 256 values, where the checkpoint was trained
  with one a token: the sums are per group anyway, and perplexity over 5,888 tokens is that of unrounded activations (8.758
  against 8.765; one scale a token 8.841, argmax agreement 97.7% against 93.1%). Every row count takes the route and a row's bits do not depend on the rows beside it, so a
  verify window computes what one-token steps do. A prompt's rows are multiplied in tiles whose operands both lie in the neural
  accelerators' registers (`tsg_w4a8_tiles`), eight runs of 32 inputs to one fold of their group: 27 to 29 TMAC/s on an M5 Pro, where
  tiles that read their rows from memory make 21, to the same bits. On ggml_cuda (`tsg_cuda_int4_groups.h`, sm_80 and newer) one tensor-core GEMM
  serves one token and a prompt chunk alike, over a layout of its own (134 bytes a group); the tokens' codes are a node, the
  products of one token tensor share a launch, and a gate and an up product under a SwiGLU are one node. The weight loader
  (`GgmlWeightFile.Packed`) packs each matrix on the device as its bytes arrive, so no Q4_K copy stays; a tensor-parallel
  rank's slices are uploaded as Q4_K and keep ggml-cuda's products. A matrix with one block of eight pairs, every other weight and every other
  backend keep the products they had. `TS_GROUPED_INT4=0` turns the route off.
* **Grouped-query attention on GGML (Metal):** ggml-metal's tensor-API attention gives each query head threadgroups of its own,
  32 tokens each, and its kernel for fewer than 20 queries runs one query at a time: either way a cache that 16 query heads share
  (Muse-Glimmer) is read 16 times over. The builder's `FlashAttnExt` lowering takes such an attention (128-wide heads, F16 cache,
  at least 4 tokens and 1,024 cells, no sinks, bias or softcap) as a node of TensorSharp's own (`tsg_metal_gqa_attn.h`), whose
  threadgroups hold the heads of one key/value head over 4 tokens, and which cuts the cache in shares where a verify window has
  too few queries to fill the GPU. On an M5 Pro, Muse-Glimmer 1.5 30B: a 16-row verify behind 20K tokens 97 -> 72 ms, behind 5K
  80 -> 68; Qwen3-VL 8B (4 heads a key/value head) prefills 12K tokens 3.4% faster. `TS_METAL_GQA_ATTENTION=0` turns it off.
* **A prompt step's routed experts on GGML (Metal):** ggml-metal's expert products stage both operands in threadgroup memory for
  four simdgroups that wait for one another, and reach 10-12 TFLOP/s on an M5 Pro whose matrix units give a plain product 23-25. On
  a GPU with the Metal 4 tensor API the builder takes a `MoeWeightedReduce` over at least 17 rows (the gate and up products, a
  SwiGLU, clamped SwiGLU or GeGLU, the down product, the route weights and their sum) as one node of TensorSharp's own
  (`tsg_metal_prompt_experts.h`): it sorts the (row, route) pairs by expert and computes tiles of 32 pairs by 32 columns, one
  simdgroup each. A dense Q8_0 shared expert behind a gate of its own (`SharedExpertGate`) runs in the same passes: its gate and up
  products beside the routed ones, its down product beside theirs, its rows in their sum. The tiles run in the experts' order, so that one read of an expert's weights serves all of its tiles, and while they
  wait for the memory (up to 32 pairs an expert) they read whole 128-byte lines before they decode them: the two took 5 to 14 per cent
  off an expert layer of Qwen4-35B-A3B at 33 to 2,400 rows. It reads stacks of Q8_0, Q4_0, Q4_K, Q5_K and Q6_K. Other formats, shorter steps, layers of three or seven routes
  and other devices keep the region's ops. (ggml-metal multiplies fewer than 32 rows one by one: a chat turn that adds 20 to 28
  tokens to a cached Qwen4-35B-A3B conversation has its first token after 60 ms instead of 90.) The results are as
  far from sums in F64 as ggml-metal's (0.050 to 0.058% against 0.047 to 0.053%): the arithmetic is the same, but the routes' down
  products stay halves until their weighted sum, 32 columns under a power of two of their own. Two things are better. In Q4_K,
  ggml-metal's matrix kernels divide the scale of every other group of 32 weights by 16 as a half, a subnormal that loses bits:
  Qwen4-35B-A3B's Q4_K experts come out 0.30% off (rms), here 0.02%. And rows or products past a half's range, which there become
  infinities or zeros, the node divides by a power of two. Qwen4-35B-A3B's prompts of 0.5K to 32K tokens gain 10 to 17 per cent with it, the next item
  and `HcRead`'s blocks, Gemma 4 26B-A4B's of 0.5K to 8K tokens 5 to 8 per cent (M5 Pro, [qwen4.md](../models/qwen4.md),
  [gemma4.md](../models/gemma4.md)). `eng/metal-prompt-bench` times and checks the kernels without a model.
* **Packed attention blocks in place (GGML Metal):** a prompt chunk's queries, keys, values and output gate are blocks of one
  projection's rows. ggml-metal's RMS norm, rotary, row-scatter and sigmoid kernels read rows that lie apart, so a chunk of more
  than 16 rows reads the blocks where the product wrote them (`GraphCapabilities.PromptBlocksInPlace`); the other backends copy each
  block first, which their kernels need or were measured with. The bits are the same.
* **TensorSharp's own nodes on ggml_metal** (`QuantRound`, `PoolMax1d`, the vocabulary-wide `TopK`, the INT4 products, the grouped-query attention, a prompt step's routed experts) run
  between ggml's stretches in shared command buffers (`tsg_metal_stream.h`): ggml's nodes are encoded by ggml-metal's unchanged
  op encoder on TensorSharp's command buffer, as ggml-metal's own graph compute does on its own. `TS_METAL_STREAM=0` submits
  each stretch and kernel by itself.
  Most of the nodes share one concurrent encoder (`tsg_metal_encoder.h`). A kernel is not encoded where its node is: it is recorded
  with the bytes that it reads and writes, and takes its place in the first of up to 16 open phases that nothing it needs forbids; one
  barrier stands between two phases. So kernels far apart in the graph run side by side, such as Mistral 5's routed experts and the
  mixer of their layer, and the device drains once for a phase, not once for a kernel (`TS_METAL_PHASES=0`: in the graph's order).
  Two things more belong to a step of up to 8 rows whose routed experts the kernel for few rows serves (`step_joins`: experts of one
  projection, up and down in 1 to 3 bits or MXFP4), because their products leave the device room for other kernels. ggml's nodes
  between TensorSharp's own take part, the recorder standing in for the encoder that ggml-metal's op encoder writes to (more than 64
  of them in a row keep encoders of their own). And a result's memory is kept for 96 nodes behind its last reader, or as many as
  take 4 MB together: ggml's allocator hands memory on at once, and a kernel ahead of the graph's order would wait for readers that
  have nothing to do with it but the address. A plain step of Mistral 5 Nano on an M5 Pro takes 14.3 ms with both and 14.9 without;
  with 16 rows, or in a block drafter's graph, both cost more than they save.
* **Diffusion-transformer regions on GGML (CUDA):** `AdaLnModulate`, `GatedResidual`, `TableRopeQkNorm` (the
  form that goes on through its attention), `LoraLinear` and a BF16/F16 `SwigluFfn` are served *inside* the
  graph in a program marked `WideTokenProducts`: the region becomes the DiT offload's `GGML_OP_CUSTOM` node
  (`ggml_ops_dit_offload.h`, the nodes MiniMax-H3's native DiT builds), in the graph allocator's memory, and
  `TSGgml_GraphRun` runs the graph through `tsg::dit_offload_compute` (cuDNN attention, the fused nodes, the
  cuBLAS BF16 / int8 wide products). A served modulation or residual reads its segment table on the host, refilled
  every run. Programs without the attribute and the other backends run the regions' ops (`GraphDitRegions`, the
  H3 graph's unfused sequence). Past `tsg_h3_fused_max_segments()` modulation segments no modulation or residual
  is served, and then (as the native DiT builds the block unfused) no BF16 `SwigluFfn` in that graph either. See
  [diffusion-runtime.md](diffusion-runtime.md).
* **ViT decoder regions (CUDA):** `VitAttention` (a ViT's self-attention over equal-length sequences packed along
  the rows, from the normed input: the interleaved qkv product and its bias, per sequence the gainless q/k norms,
  the table RoPE and the attention) and `ScaledResidual` (`base + (W act(x) + b) * scale`, a projection or a
  SwiGLU FFN) are MiniMax-H3-Image's VAE decoder. ggml_cuda serves them in any program as `h3_vit_decode`'s fused
  nodes: the F16 products on cuBLAS, one cuDNN attention over a row of tiles with the bias in its prep, the scaled
  residuals (these only where cuDNN takes the attention: the native decoder fuses a block whole or not at all).
  Elsewhere their ops are the decoder's unfused graph, and its native graph is sized from the program, so any
  number of tiles decodes on ggml_metal and ggml_cpu.
* **DiT attention on every GGML backend:** `DitAttention` (the unmasked attention of a packed sequence, nested in
  `TableRopeQkNorm`'s attend form and used alone by a token refiner) is *lowered*, not served: the builder
  builds MiniMax-H3's own attention nodes from the region's inputs (`ggml_h3_attention.h`'s `h3_attend`, shared
  with the native H3 graphs), so ggml-metal's tensor-API path pads the keys to 64 and chunks the queries behind one
  mask a graph shares, as the H3 graph does; elsewhere those are the region's ops. `TSGgml_GraphFusedBegin`
  returns 2 for it and `GgmlGraphExecutor.LoweredRegions` counts it apart from served regions. Inside a served
  `TableRopeQkNorm` it is part of that region (cuDNN).
* **Several sequences' regions (direct CUDA):** a batched step's per-sequence ops of one layer stay per-sequence ops
  (each sequence on its own state and caches) and form a region the CUDA executor runs in one launch, every
  sequence's values its own launch's: `DeltaNetScans` (a verify window's delta-net scans, the multi-sequence form of
  the window scan kernel), `DeltaNetPreps` (the sequences' delta-rule preps, a block a head and sequence over its
  window's rows: each writes its conv input into its conv history in one coalesced run and, where every window is in
  place with its saved-input planes (`ip[5]`), its q, k, v and gates straight into those planes, so the scans save
  nothing) and `GatedRmsNorms` (their gated norms into the rows' concatenation), `AttentionPrep` over every sequence's
  rows (the family's query/key norms and rotary, and each sequence's cache writes into its own caches at its own rows:
  three more sources a sequence), `SequenceAttentions` (the sequences' cache writes and attention ops, run at the region's end
  between `BeginTogether` and `EndTogether`: the verify windows' flash launches are held back and made in one
  multi-sequence window launch and one combine) and `RingAttentionLanes` (a batched block draft's lanes' ring
  attentions). A test pins each
  against its op-by-op form and each sequence run alone, bit for bit (`BatchedVerifyScanRegionTests`). Four
  Qwen3.8-27B NVFP4 sequences' 8-row verify windows on an RTX PRO 4500: the scans 2.99 -> 2.49 ms a step (1.10 under
  nsys with the eight-lane rule and the preps writing the planes), the attentions 1.15 -> 0.37. Below the TMA GEMM's 65 rows such a verify's NVFP4 gate|up product runs its SwiGLU in its
  epilogue (`ts_fp4_gemm_w4a4_{32,64}_swiglu`: each CTA's tile 64 gate rows and their 64 up rows, every value the plain
  product's), so the down projection quantizes ff floats a row instead of a SwiGLU quantizer reading 2 ff (0.04 ms of the
  four requests' step).
* **Weight preload:** `IGraphExecutor.Preload(weights)` makes a component's weights resident before its first
  program binds them. On GGML it is `TSGgml_GraphPreloadWeights`: MiniMax-H3's uploader (`ggml_h3_upload.h`:
  direct reads from a registered file mapping, else prefaulted parallel copies) into the device copies a weight
  leaf of the same host bytes binds. MiniMax-H3-Image's denoiser and VAE decoder call it once before their first
  program.
* **Copies run when forced:** a `Cpy` runs when an effect, an alias or a reader asks for it, as ggml
  schedules it. A streamed step used to run each copy as it was emitted, so an alias's fallback copy ran
  ahead of the alias the executor could have honoured.
* **Aliases:** `TryAlias` lets an executor place a result inside a state leaf without the fallback
  copy. MLX adopts the result's arrays for that byte range (the rest of the leaf stays as views).
* **MLX storage parts:** an MLX storage can hold its contents as consecutive arrays; a view inside one
  part reads it, anything else joins them. The delta rule's [outputs | states] result is two parts (the
  state part becomes the live state by an array swap, no copy), and a verify window's per-row states are
  one part each in ggml's newest-first order (slices, no gather).

Qwen3.8-27B UD-IQ3_XXS on MLX (M5 Pro, 2,311-token prompt, 256 tokens, greedy; runtime / `Qwen35Model`,
alternating runs): plain decode 19.8 / 19.6-20.0 tok/s, MTP 29.8 / 29.3-29.6, DFlash2 29.3-29.8 /
27.5-27.7, prompt equal; plain text identical, speculative text identical to plain, perplexity 9.8240 /
9.8244. Before these changes: plain 17.5 (the runtime requantized mixed gate/up pairs that the old model
runs split), MTP 26.8-27.6 (the alias's copy joined 25 MB a layer per verify), DFlash2 26.2-26.6.
Qwen3.5-0.8B Q8_0 on MLX, 1,024-token prompt: 12,130 / 12,290 tok/s (was 8,942 before fusion, 10,600
before `SwigluFfn` and the strided prep); decode 197 / 197.

Multi-axis rotary whose axes all hold the same position (text) runs as NeoX rotary on the device; the
host loop, which read the rows back, now serves only image tokens.

#### Weight transforms (Bonsai2 PRISM)

Bonsai2 stores its projections rotated: each rotated weight expects its input through a signed
Walsh-Hadamard transform, and the embedding's rows come out through the inverse one. The runtime registers
the transforms on the loaded weights (fused Q/K/V and gate/up keep their sources'; an in-projection that
would mix rotated and unrotated rows is not packed), and the GGML graph builder lowers a product whose
weight leaf carries one as the product of the rotated input (`weight_product` over
`tsg::bonsai_mul_mat_memo`: one rotation per input and transform, shared by Q/K/V and by gate/up). The
embedding rows are gathered through the inverse transform as before. No other executor applies them, so
the load refuses PRISM checkpoints there and under tensor parallelism. Real Ternary-Bonsai-2-27B PTQ1_0 on
ggml_metal: the same greedy text as Qwen35Model, prefill 11.5 vs 11.6 s at 3.6K tokens, decode 26.1 vs
26.2 tok/s (docs/models/bonsai2.md).

#### Routed experts in host memory

`GraphOp.MoeHostExperts` takes a layer's routed experts from host memory (`--n-cpu-moe`): the router and the
expert weights are the program's, the products are the host's. An executor with
`GraphCapabilities.HostExperts` runs it at a pause in the program; the others decline the step as before
(MLX and direct CUDA keep the per-op host experts). The GGML plugin lowers it to the native
`tsg::HostMoeSegment` the fused model graphs already use: the graph builder records the pauses and the
effects in program order (a pause's boundary tensors must precede every node that reads its result, since
`moe_out` has no producer), runs the graph with `host_moe_execute_segments`, and never binds the expert stacks
to the device. A pause whose result nothing reads (a step's last MoE layer in a prompt chunk that runs no head, or in
a piece before a row replay's start) is dropped before the graph is expanded (`drop_unread_host_moe`): ggml leaves that layer's device nodes out by
itself, but every pause had been expanded, so the host computed the layer for nothing. An
accelerator tier registered for the gate stack (`MoeHotTierRegister`) runs the routes it
holds in the next segment, as in the fused graphs. Qwen 3.5 MoE (`Qwen35RuntimeTests`): the host experts
answer as the accelerator's (BF16 within 1e-2) and keep the runtime as close to `Qwen35Model`'s offloaded
run as the accelerator's keep it to `Qwen35Model`'s (ggml_cpu, ggml_metal).

Which layers run there is the runtime's plan on one GGML device (`StandardDecoderModel.ExpertPlacement`), for
every MoE family: the explicit flags win; otherwise experts that do not fit leave whole trailing layers on the
accelerator, or every layer at a pause with its most-routed experts in a registered tier (a routing profile
from earlier loads ranks them; on unified memory, window slots fill on demand while it is collected). The
budgets (`ExpertPlacementPlanner`) are the ones measured for Flash Next.

Direct CUDA (RTX PRO 6000) is not at parity yet: Qwen3.5-0.8B Q8_0 prompt 8,800 / 15,400 tok/s, decode
209 / 272; 9B prompt 1,800 / 2,300, decode 38.4 / 38.7 (runtime / `Qwen35CudaModel`). `Qwen35CudaModel` and the Flash
Next engine `Qwen4ExpCudaModel` were removed later in 2026-11, so the runtime now serves `--backend cuda` for both families;
that removal was not re-measured on a GPU.

---

## 7. Migration plan

| Phase | Content | Families |
|---|---|---|
| 1 (this change) | Topology, backend providers, contract + enforcement, managed shared runtime, legacy option clean-up | Hunyuan Dense and Mistral 3 text tower move to the shared runtime; all other families declare their real support and gaps |
| 2 | Native lowering of recipes to one ggml graph per micro-batch; device-resident paged KV; graph reuse | perf parity gate per family before switching |
| 3 | Port per-op families: Muse-Glimmer, GPT-OSS, Nemotron-H, Gemma 4, Qwen 3.5 (recurrent state as a runtime-owned slot pool) | delete each family's `*TensorParallel*`, `*BatchedForward*`, `*PerSeqCache*` once its recipe passes parity and perf gates. **Status:** Qwen 3.5's recipe is on the runtime (6.4) and serves layer split, hybrid and host experts on cuda / mlx; one device and `--tp` stay on `Qwen35Model` until the runtime matches its fused graphs (Phase 2), so none of its files is deleted yet |
| 4 | Native executors (Muse Spark, MiniMax-M3, DeepSeek V4/V4.1, GLM, Qwen 3.8 Flash Next) share one scheduler/placement/slot core extracted from them | per-family split plans become role maps. **Status:** DeepSeek V4.1 moved to the shared runtime instead and its native engines were deleted (stage S11, [deepseek-unified.md](deepseek-unified.md)); DeepSeek V4 support was removed |

A family moves only when its recipe matches the old path's logits on fixtures and real
checkpoints and is not slower on the backends it already served; the old path is deleted in the
same change (no dual paths behind a switch).

---

## 8. Option clean-up policy

* One option per concept, shared by every family: `--tp`, `--layer-split`, `--n-cpu-moe` /
  `--cpu-moe`, `--no-continuous-batching`, `TS_SCHED_MAX_BATCHED_TOKENS`.
* Per-family copies of a generic concept are retired through the existing registry
  (`SpeculationEnvVars.RemovedNames`-style hard errors naming the replacement), never silently
  ignored.
* Switches whose only effect is to select a slower or superseded path are removed with the path.
* Observers, oracles and measurement switches listed in the 2026-09 keep list stay.

---

## 9. Phase 1 status and validation

### 9.1 What changed

| Area | Change |
|---|---|
| Contract | `ModelArchitectureDescriptor.Serving` (`ServingContract`) is required and replaces `MultiGpu`, `SupportsLayerSplit`, `LayerSplitBackends`, `SupportsNativeTensorParallel` and `MultiGpuLimitation`. Every family declares its real support; 128 gaps are recorded. |
| Gate | `ResolveTensorParallelSupport` and `ValidateExpertOffloadRequest` read only the contract. `--tp T --layer-split P` is accepted where the family supports the hybrid; an expert-offload request a family cannot honour is refused instead of warned about or silently ignored (Nemotron-H ignored it outside its GGML TP MoE). |
| Runtime | `StandardDecoderModel` (`TensorSharp.Models/SharedDecoder/`) and `DeviceMesh` (`TensorSharp.Models/Placement/`): batched paged forward, TP, local and multi-node layer split, hybrid, routed experts with host offload and expert parallelism. |
| Families | Mistral 3 and Hunyuan Dense moved onto the runtime. Deleted: `Mistral3Model.TensorParallel.cs`, `.BatchedForward.cs`, `.BatchedForwardTP.cs`, `.LayerSplit.cs`, `HunyuanDenseModel.BatchedForward.cs`. Hunyuan Dense gains TP, layer split and hybrid; Mistral 3 gains batching under layer split and hybrid. |
| Clean-up | `TS_GGML_TP_FUSED_MATMUL` (never the default, measured 2.3x slower) and its managed path are removed and registered as a hard error. The per-family batched switches had already been retired. |
| Hosts | `ModelParallelismOptions` accepts both degrees; both usage pages document hybrid placement. |
| Tests | `ServingContractConformanceTests` (contract, ratchet, closed legacy list), `SharedRuntimeConformanceTests`, `SharedRuntimeMoeConformanceTests`, `SimulatedDeviceGroup`. |

### 9.2 Validation (2026-11-10, Apple M5 Pro, ggml `cd6d2b75`)

**Test suites** (`InferenceWeb.Tests`, managed-only build against prebuilt native libraries):

| Lane | Refactor | Baseline (`bd062ece`) |
|---|---|---|
| CPU (`ggml_cpu` pinned) | 12,600 passed, 0 failed, 867 skipped | - |
| Metal (`TS_TEST_GGML_BACKEND=metal`) | 12,557 passed, 0 failed, 918 skipped | 12,512 passed, 0 failed, 918 skipped |

Skips are tests gated on CUDA, Vulkan, a second GPU or checkpoints that are not on this machine.
New suites: 31 contract/placement tests (`ServingContractConformanceTests`, `SharedRuntimeConformanceTests`),
15 MoE tests (`SharedRuntimeMoeConformanceTests`).

**Numerical parity with the old per-family code** (same synthetic fixtures and script, logits compared):
Mistral 3 bit-identical on `cpu`, `ggml_cpu` and MLX; Hunyuan Dense bit-identical on `cpu` and
`ggml_cpu`, within 2.9e-7 on MLX. On `ggml_metal` the old Mistral 3 was not reproducible run to run
(lazy-sync race, §6.3); the refactor is deterministic and bit-identical to the old code with
`TS_GGML_ASYNC_COMPUTE=0`.

**Real checkpoints** (Hy-MT2-1.8B Q4_K_M `hunyuan-dense`, Ministral-3-3B-Instruct-2512 Q4_K_M
`mistral3`): 96-token greedy generations through the CLI (scheduler, paged batched forward) are
byte-identical to the old code on `cpu`, `ggml_metal` and MLX for both models.

**Throughput** (CLI `--benchmark`, 512-token prefill, 128 decode tokens, alternating A/B processes,
medians of the steady-state runs, tok/s):

| Model | Backend | Old (async on) | Old (async off) | Refactor |
|---|---|---|---|---|
| Hy-MT2-1.8B | `ggml_metal` | 602 / 10.3 | 608 / 11.8 | 611 / 11.7 |
| Hy-MT2-1.8B | MLX | 2,877 / 17.1 | - | 2,840-3,270 / 119 |
| Ministral-3-3B | `ggml_metal` | 411 / 19.9 | 410 / 22.1 | 406 / 21.9 |
| Ministral-3-3B | MLX | 1,875 / 47.2 | - | 1,881 / 47.2 |

(prefill / decode.) No regression; Hunyuan Dense on MLX decodes about 7x faster because the runtime
gives it MLX's device-resident decode attention and fused add+norm instead of copying the KV cache
to the host every token. Disabling Metal lazy-sync did not cost these per-op paths speed.
These are single-device numbers; the per-op `ggml_metal` path remains slow for its size, which is
what Phase 2's native lowering addresses.

### 9.3 Real GPUs (2026-11-10)

2x RTX PRO 6000 Blackwell Server Edition, each exposed as one MIG 1g.24gb slice (two 24 GB
devices, no peer access), CUDA 13.2, ggml `cd6d2b75`, native library built for sm_120.

* **CUDA test lane** (`TS_TEST_GGML_BACKEND=cuda`): this branch 13,891 passed / 4 failed,
  baseline 13,845 / 1. The shared failure (`DirectCudaPrefillModelTests` gemma4moe_global) is
  pre-existing; the other three were test plumbing (a registry scan that saw another test's
  throwaway architecture, a reflection helper that did not know the runtime's cache layout),
  fixed since.
* **Real checkpoints** (Hy-MT2-1.8B, Ministral-3-3B, Mistral-Small-3.1-24B, Q4_K_M) through the
  CLI on `ggml_cuda` and `cuda`, one GPU, `--tp 2` and `--layer-split 2`: every placement loads
  and generates; one GPU and layer split produce byte-identical greedy text per backend; tensor
  parallelism diverges after about ten tokens (summation order). The baseline refuses Hunyuan
  Dense on both multi-GPU placements and Mistral 3 layer split on `cuda`.

| Model | Backend | 1 GPU | `--tp 2` | `--layer-split 2` |
|---|---|---|---|---|
| Hy-MT2-1.8B | `ggml_cuda` | 876 / 64.5 (old 529 / 58.0) | 653 / 41.1 (old: refused) | 623 / 65.2 (old: refused) |
| Hy-MT2-1.8B | `cuda` | 5,061 / 60.5 (old 4,744 / 53.1) | 1,416 / 36.1 (old: refused) | 4,572 / 61.4 (old: refused) |
| Ministral-3-3B | `ggml_cuda` | 584 / 61.1 (old 604 / 65.1) | 515 / 37.8 (old 282 / 42.2) | 592 / 64.0 (old 594 / 62.4) |
| Ministral-3-3B | `cuda` | 2,656 / 43.6 (old 2,637 / 44.5) | 1,090 / 28.2 (old 193 / 24.9) | 2,391 / 29.7 (old: refused) |
| Mistral-Small-3.1-24B | `ggml_cuda` | 275 / 18.4 (old 271 / 18.6) | 184 / 16.5 (old 122 / 17.5) | 266 / 18.7 (old: failed) |

(prefill / decode tok/s, 512 / 128 tokens, medians.) Two slices with no peer access make tensor
parallelism a capacity feature here, not a speed one.

**Nodes of different shapes (2026-11-12).** Three machines, ggml `cd6d2b75`: 2x A40 (node 0, the
driver), 1x RTX A5000 and 1x RTX 2000 Ada, Qwen3.5-9B Q8_0, peers relayed over SSH tunnels
through a workstation (so 1.2-1.5 tok/s says nothing about speed). The nodes agreed on 88 / 23 /
15 GiB per stage and planned layers [0,3) / [3,8) / [8,32). On `ggml_cuda` (node 0 `--tp 2
--layer-split 1`, and node 0 `--layer-split 2`) and `cuda` (node 0 `--tp 2 --layer-split 1`),
both 48-token greedy replies were identical to one A40's. Not run across machines: `ggml_vulkan`,
MoE checkpoints, a node with several tensor-parallel stages (covered only by the simulated
`HeterogeneousPipelineTests`), and any throughput measurement on a real network.

### 9.4 Not validated

* Hybrid placement on GPUs (it needs four devices) and anything on `ggml_vulkan`: proven only on
  simulated devices. On direct CUDA, hybrid stages reduce through device subgroups (a peer communicator over
  the stage's GPUs), and `CudaStageSubgroupTests` checks them on 2 to 4 GPUs, which have not been run yet. On
  ggml they still reduce through the host (no native sub-group collective yet).
* Tensor-parallel decode on `ggml_cuda` is 6-10% below the old Mistral 3 TP path, and Ministral
  on `cuda --layer-split 2` decodes 32% below one GPU while Hunyuan Dense does not; both are
  open.
* Direct-CUDA decode of small models is launch-bound (Qwen3.5-0.8B 172 tok/s against the hand-written
  engine's 304 on an A40, whose decode step is a captured CUDA graph). Capturing the runtime's decode
  plans needs more than the capture itself: the tensor executor reads indices on the host (`SetRows`'
  cache rows, `GetRows`, rotary positions, `MulMatId`'s selected experts), which a captured graph would
  freeze, so those ops need device-index forms first; then exact decode windows give way to padded ones
  (a replayable shape), inputs refresh into stable device buffers before each launch, and blocks
  returned during the capture stay with the plan.

### 9.5 Multi-GPU and concurrency audit (2026-11-28)

Two NVIDIA RTX PRO 4000 Blackwell (24 GB each, sm_120, PCIe, peer access granted and verified by the self-tests),
driver 595.112.07, CUDA 13.2, upstream ggml `bb877c0c` unchanged, `libGgmlOps` built for `120-real` without NCCL
(ggml's own all-reduce pipeline). Every shared-runtime text family that fits two 24 GB GPUs ran on `ggml_cuda` and on
direct `cuda`, on one GPU, `--tp 2` and `--layer-split 2`: a 64-token greedy reply from the CLI and the CLI benchmark
(512-token prompt, 128 decoded tokens, best of two runs), then concurrent requests through `TensorSharp.Server.Host`
(each prompt alone, then all at once, greedy): `eng/placement-matrix.py` and `eng/concurrent-parity.py`.

**Found and fixed.**

* **A `ggml_cuda` layer split leaked 64 MiB a GPU at every decode step.** The native graph runner asked a function-static
  cache for Inkling 2's fused-op backend on every replayable CUDA graph, before it read the experiment flag that made the
  answer matter. The cache held one wrapper for the last ggml backend asked; a layer split's stages run on their own ranks'
  backends, so every stage switch made a new wrapper (a private cuBLAS handle, its 64 MiB workspace, 128 KiB and 1 KiB
  buffers, found by tracing `cudaMalloc` under Nsight Systems) and dropped the old one. A server lost ~640 MB a GPU per
  short Qwen3.5-9B request, flat on one GPU and under `--tp 2`, and failed every request of an 8-way burst with CUDA out of
  memory once both GPUs were full. The wrapper now lives in the rank's `DeviceState`, made once and freed with the rank's
  backend, and only graphs with fused nodes (or the experiment) ask for it: every other model saves 64 MiB a device.
* **Slot admission ignored meshes.** Device memory gated new requests' slots on one ggml device only; a layer split or a
  tensor-parallel mesh (on `ggml_cuda` or direct CUDA) gave every concurrent request a slot until a GPU filled. Each
  device of a mesh is now asked for its own share of a slot (`SlotDeficit`, the shares `MeasureSlotBytes` records): a
  request whose share does not fit waits for a running one (`SequenceSlotUnavailableException`), after idle slots gave
  back the device copies it lacks, as on one device (the native sync and invalidation visit every rank's cache).
* **Direct-CUDA layer split ran Gemma 4's rotary on the host.** A graph of stage 1 read the model's rotary frequency
  factors (and its norms outside the layers) on stage 0's device; direct CUDA then took the host fallback for the
  frequency-scaled rotary. `Replicated` now reads the active stage's copy: `--backend cuda --layer-split 2` prefill
  709 -> 3777 tok/s on gemma-4-E4B (one GPU: 4845) and 430 -> 2653 on gemma-4-26B-A4B (one GPU: 2715, decode 78.9 -> 100
  against 101), the same text as one GPU.
* **Layer-split stages never primed slot copies.** `PrimeDeviceCopies` returned on a mesh of stages, so a request's clone
  of the shared prefix (Qwen3.5-9B, 3.4K tokens of tools and skills) uploaded its whole capacity (~160 MB) inside its
  first step: 48-120 ms against 26 on one GPU, and 323 ms against 56 for a 5-request burst's prompt step. Each stage (and
  each per-rank TP device) now zero-fills its own share and the host route uploads only the copied rows: 26-28 ms, and a
  4-request burst step 62 ms.

**Removed.** `TS_GRAPH_TENSOR_PARALLEL` and the whole-step tensor parallelism on ggml's meta device behind it (never the
default; on these GPUs it no longer loaded a model: "sharded no weights"), with its native builder support
(`TSGgml_GraphCreateTp`, `TSGgml_GraphLeafSplit`, the meta residents), `GraphProgram.TensorParallelRanks`, `GraphSplit`
and `GraphCapabilities.TensorParallel`; the scheduler's pipelined decode groups (`IPipelinedBatchedDecode`,
`TS_SCHED_PIPELINE_DECODE`), its mixed prompt/verify step (`IMixedStepPrefillTarget`, `TS_SCHED_MIXED_STEP`) and the
decode-lane metrics, which nothing has implemented since the direct-CUDA Qwen engines were removed. The three variables
now stop the hosts with advice (`RemovedCliFlags`). `--no-continuous-batching`, `TS_PER_SEQ_FUSED` and
`TS_BATCHED_FUSED_DECODE` were documented as covering the shared runtime; its unified step never reads them (they still
steer the per-sequence executors), and the documentation says so.

**One placement implementation for every family: the hybrid as per-rank graphs.** Tensor parallelism ran per-rank graphs
only on a mesh of one stage (`_rankGraphs` was set for `--tp T` alone); `--tp T --layer-split P` fell back to the per-op
path, whose stages reduce through `StageGroup.AllReduce`. Families that run only as graphs (Gemma 4, GPT-OSS, Nemotron-H,
Qwen4Exp) therefore declared the hybrid as a gap, and the others paid the per-op path for it. The runtime now runs every
tensor-parallel group the same way:

* `BuildMesh` enables per-rank graphs for the local hybrid as for `--tp` (`EnableRankGraphs`), with one `MeshCollective`
  a stage for the streaming executors (managed CPU, direct CUDA), each joined by that stage's ranks.
* A step over stages (`TryRunStagedGraphStep`) runs each stage as a `RankedSpan` (its layers, then the head on the last
  stage or the stream and the family's `StageCarryWidth` carry for the next): `EmitRankedStep`, `TryRunRankedGraphStep`
  and `TryRunRankedCompiledStep` take the span, trace on the stage's allocators and devices, and keep one advancing decode
  step a stage. Rank 0's stream (every rank's after the stage's last reduce) passes to the next stage through the host.
* Weights were already sharded per stage group (`ShardForMesh`); the vocabulary-split head now lands on the last stage,
  `PrepareRankGraphResidency` preloads every stage's shards, expert stacks and replicated weights onto that stage's ranks,
  and the step's leaves (`Replicated`, `RankExpertSet`, the leaf allocator check) read the active stage's copies.
* Native: `TSGgml_GraphRunRanked` takes the graphs of consecutive devices from the first graph's (a stage's devices
  inside the context), `tsg::tp_execute_plans` runs and downloads each plan on its own device, and `tp_reduce_segment`
  sums a group of devices other than the context's whole set through host staging, exactly in F32: ggml's collective
  spans every device of the context. `IRankedGraphExecutor.RunsRanks` / `RanksSumOnHost` take the group count.

No family code changed for the hybrid. Gemma 4 (its per-layer embeddings carried across stages), GPT-OSS, Nemotron-H and
Qwen4Exp now declare it on every multi-device backend, and their gaps left `ServingContractConformanceTests.KnownGaps`.
Raon gained whole-layer stages the same way Gemma 4 has them, by declaring its per-layer embeddings as the stage carry.

Coverage: `PlacementMatchesOneDevice` on simulated devices runs 2 x 2 for Mistral 3, Hunyuan Dense, Qwen3-VL (also
2 x 3), Qwen 3.5, Gemma 4 (dense and MoE with KV sharing), GPT-OSS, Nemotron-H (dense and MoE), Muse-Glimmer and the
transformed-logits hook family, and `Qwen4ExpRuntimeTests.HybridRankGraphsMatchOneDeviceOnTheManagedCpu` 2 x 2 (with and
without QSA): every row within 1e-4 relL2 of one device, every placement asserted to run per-rank graphs. Batched slots
and concurrent requests run in the 2 x 2 and 2 x 3 placements (`SlotBatchesMatchEachSequenceAlone`,
`ConcurrentRequestsAreBatchedInEveryPlacement`), and speculation over a 2 x 2 mesh matches plain greedy
(`SpeculationOnRankGraphsMatchesPlainGreedy`). **Not run on
GPUs:** the hybrid needs four devices and the validation VM has two, so the native sub-group run and the stage residency
on `ggml_cuda` / direct CUDA are unexercised on hardware. The changed native driver's whole-context path ran on the two
GPUs: Qwen3.5-9B `ggml_cuda --tp 2` decoded at 98.7 tok/s (99.8 before) with the one-GPU text, and gemma-4-E4B
`ggml_cuda --tp 2` at 110 (109).

**Measurements** (best of two runs, 512-token prompt, 128 decoded tokens; text: the 64-token greedy reply against one GPU's
on the same backend; tensor parallelism sums partials in another order, so its text may part on a near tie):

| Model | Backend | 1 GPU prefill / decode | `--tp 2` | `--layer-split 2` | Text (tp2, ls2) |
|---|---|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | ggml_cuda | 22540 / 397 | 19796 / 321 | 20927 / 311 | parts at 277, same |
| | cuda | 29241 / 417 | 18347 / 107 | 21205 / 355 | parts at 52, parts at 52 |
| Qwen3.5-9B Q8_0 | ggml_cuda | 4674 / 64.2 | 4942 / 99.8 | 4368 / 63.4 | same, same |
| | cuda | 3348 / 65.0 | 3753 / 60.8 | 3105 / 65.2 | same, same |
| Ministral-3-3B Q4_K_M | ggml_cuda | 11217 / 200 | 11934 / 241 | 9153 / 178 | parts at 15, same |
| | cuda | 6759 / 180 | 6611 / 92.7 | 6032 / 172 | parts at 151, parts at 201 |
| Mistral-Small-3.1-24B Q4_K_M | ggml_cuda | 1936 / 38.7 | 2917 / 66.8 | 1958 / 39.0 | same, same |
| | cuda | 1066 / 38.7 | 1601 / 40.9 | 1054 / 38.5 | parts at 271, same |
| Hy-MT2-1.8B Q4_K_M | ggml_cuda | 17981 / 300 | 15625 / 261 | 15334 / 249 | parts at 156, same |
| | cuda | 12259 / 178 | 9151 / 75.1 | 10657 / 161 | parts at 114, same |
| LFM3-1.7B Q4_K_M | ggml_cuda | 20648 / 358 | 17216 / 320 | 19069 / 293 | parts at 288, same |
| | cuda | 13146 / 286 | 9519 / 89.6 | 11499 / 271 | same, same |
| Qwen3-VL-8B Q4_K_M | ggml_cuda | 5264 / 99.5 | 6100 / 141 | 4695 / 102 | same, same |
| | cuda | 3011 / 95.8 | 3416 / 58.5 | 2900 / 94.0 | parts at 118, parts at 118 |
| gemma-4-E4B Q8_0 | ggml_cuda | 7669 / 94.9 | 7961 / 109 | 4874 / 95.2 | same, same |
| | cuda | 4838 / 83.8 | 4833 / 38.4 | 709 / 70.2, now 3777 / 83.1 | same, same |
| gemma-4-26B-A4B Q4_0 | ggml_cuda | 6237 / 135 | 6193 / 117 | 5786 / 136 | parts at 186, same |
| | cuda | 2707 / 101 | 1944 / 40.0 | 430 / 78.9, now 2653 / 100 | same, same |
| gpt-oss-20b MXFP4 | ggml_cuda | 10403 / 169 | 10673 / 200 | 8980 / 168 | same, same |
| | cuda | 2277 / 133 | 2781 / 59.0 | 2268 / 125 | same, same |
| Nemotron-H-8B Q8_0 | ggml_cuda | 4052 / 67.8 | 5063 / 111 | 3952 / 67.0 | parts at 143, same |
| | cuda | 2238 / 61.6 | 3278 / 56.6 | 2213 / 62.1 | same, same |
| Nemotron-3.5-Lightning-30B-A3B MXFP4 | ggml_cuda | 5526 / 151 | 6268 / 164 | 5485 / 148 | parts at 105, same |
| | cuda | 157 / 62.3 (5 layers' experts on the host) | 1813 / 31.6 | 1484 / 69.8 | parts at 145, parts at 186 |
| Muse-Glimmer-30B UD-Q4_K_XL | ggml_cuda | 1614 / 35.0 | 2300 / 55.3 | 1694 / 36.5 | same, same |
| | cuda | 862 / 34.1 | 1200 / 30.0 | 851 / 34.0 | same, same |
| Qwen3.6-35B-A3B UD-Q4_K_M | ggml_cuda | does not fit | 5332 / 114 | 4722 / 123 | (no one-GPU reference) |
| | cuda | does not fit | 4906 / 43.7 | 3872 / 151 | |

**Concurrency.** Eight different prompts at once through `TensorSharp.Server.Host` (128 tokens each, greedy, the
server's shared system prompt of ~3.6K tokens), after each prompt alone: **0 errors in all 47 runs** (before the leak fix,
`ggml_cuda --layer-split 2` failed all eight Qwen3.5-9B requests). Aggregate tok/s of the burst (in parentheses: one
request alone):

| Model | `ggml_cuda` 1 GPU | `ggml_cuda --tp 2` | `ggml_cuda --layer-split 2` | `cuda --layer-split 2` |
|---|---|---|---|---|
| Hy-MT2-1.8B | 679 (266) | 417 (208) | 659 (267) | 327 (150) |
| LFM3-1.7B | 412 (229) | 316 (200) | 337 (205) | 305 (182) |
| Ministral-3-3B | 642 (196) | 500 (208) | 660 (195) | 359 (152) |
| Qwen3-VL-8B | 220 (78.1) | 222 (106) | 213 (80.8) | 203 (80.6) |
| Nemotron-H-8B | 207 (64.3) | 250 (104) | 207 (64.5) | 160 (57.4) |
| gemma-4-E4B | 300 (87.0) | 269 (105) | 290 (85.9) | 231 (78.5) |
| gpt-oss-20b | 283 (147) | 344 (185) | 275 (148) | 167 (109) |
| Mistral-Small-3.1-24B | 214 (37.1) | 242 (62.4) | 214 (39.0) | 107 (36.5) |
| gemma-4-26B-A4B | 185 (113) | 186 (111) | 192 (111) | 132 (84.2) |
| Muse-Glimmer-30B | 162 (32.7) | 168 (52.9) | 164 (34.5) | 82.0 (32.1) |
| Nemotron-3.5-Lightning-30B-A3B | 13.5 (68.4), 244 (119) after the fix below | 310 (166) | 278 (134) | 103 (62.5) |
| Qwen3.6-35B-A3B | does not fit | 199 (109) | 233 (109) | 272 (136) |

Between 0 and 6 of the eight replies equal their lone runs in each placement, one GPU included: a batched step takes
other kernels than a lone one, so near-tie tokens part (Lightning's MoE parts on all eight in every placement); that a
placement does not lower the count against one GPU is the check. Qwen3.5-9B (256 tokens): `ggml_cuda` 226 / 250 / 190,
`cuda` 234 (one GPU) / 127 (`--tp 2`) / 233 (`--layer-split 2`).

**Prefix reuse on a full GPU.** Lightning on one 24 GB GPU (5 of its 52 layers' experts planned onto the host, the rest
resident) re-prefilled every request's whole prompt: the prefix cache charged a kept slot to the device, and fixed the
device's cap from its spare when the engine started, 43 MiB, below one 63-72 MiB checkpoint of the shared prompt. Each
request restored the checkpoint from disk and the cap evicted it at once (`[prefix-cap] DeviceKv cached=72MiB
cap=43MiB`). On `ggml_cuda` a kept slot's caches and states are host tensors whose device copies are mirrors the runtime
drops when it needs their room (a new slot's, `SlotDeficit`; a step's, `FreeGraphMemory`), so they are now charged to host
memory there (`SlotBytesAreHostMemory`). Rerun (cold prefix cache, the same burst): 16 of the 17 requests resumed the
3560-token prefix, the burst ran at 244 tok/s (13.5 before) and a lone request at 119 (68.4), with no error or
out-of-memory; Qwen3.5-9B on one GPU (225) and `--tp 2` (231) and gemma-4-E4B `--layer-split 2` (295) were unchanged.

**Open.**

* Direct-CUDA `--tp 2` decoded 1.1-4x slower than one GPU on every model (Qwen3.5-0.8B: 107 against 417 tok/s): its
  all-reduce (`CudaP2PCommunicator`) fenced on the host three times a reduce, two reduces a layer, and a tensor-parallel
  step is not recorded as a CUDA graph. Fixed in 9.6: the reduction runs ordered on the devices, decode steps advance and
  are recorded as one graph over both GPUs, and `--tp 2` decodes faster than one GPU on every model there but the 0.8B
  (395-408 against 417 tok/s).
* Direct-CUDA bursts over `--layer-split 2` reach half of `ggml_cuda`'s on Mistral-Small-3.1-24B (107 against 214 tok/s)
  and Muse-Glimmer-30B (82 against 164); Qwen3.5-9B's equals one direct-CUDA GPU's (233 against 234), and the one-GPU
  direct-CUDA bursts of the other models were not run, so whether the stages or the batched direct-CUDA step costs it is
  open.
* `ggml_cuda --tp 2` loses to one GPU on the smallest models and on gemma-4-26B-A4B decode (a few active parameters a
  token: the 2 x layers all-reduces dominate).
* A layer split adds ~0.6 ms a step (the host hand-off between stages); gemma-4-E4B `ggml_cuda --layer-split 2` prefill
  is 36 % below one GPU's.
* On direct CUDA, a layer split's text parts from one GPU's on Qwen3.5-0.8B, Qwen3-VL-8B (at the same character as
  `--tp 2`), Ministral-3-3B and Nemotron Lightning: one GPU's decode takes steps a mesh does not (recorded steps, fused
  decode kernels sized for one device), so near ties can resolve otherwise.
* Direct CUDA's host experts (Lightning on one 24 GB GPU plans 5 of its 52 layers' experts onto the host) run a `sum` on
  the element-by-element CPU fallback ("no GPU implementation for these arguments"): 157 tok/s prefill against 1484 over
  two GPUs, where every expert is resident.
* A clone of the shared-prefix checkpoint still copies through the host on one GPU and on a layer split (~75 ms for the
  3.4K-token prefix); per-rank TP clones stay on the devices.
* The hybrid's stage groups reduce through host staging on `ggml_cuda` (a sub-group collective per stage is the
  follow-up: ggml_ops keeps one communicator over every device of the process). On direct CUDA they reduce through
  `TensorParallelGroup` subgroups, each a `CudaP2PCommunicator` over its stage's GPUs with the parent's verified peer
  table. Neither has run on four GPUs.
* Raon now runs whole-layer stages (`--layer-split N`, its per-layer embeddings as the stage carry, three lines of family
  declaration; simulated devices only). Its tensor parallelism, and every placement of Inkling 2, stay gaps: their
  lowerings trace no rank's shard (`RanksLower`), and Inkling 2's loop reads one stored layer from several runs of the
  stack, which a whole-layer stage would have to hold on every stage that runs it.

### 9.6 Qwen4Exp on the shared runtime; direct-CUDA tensor parallelism (2026-11-28)

The same two-GPU VM as 9.5 (ggml `bb877c0c` unchanged, CUDA 13.2, no NCCL), and the ISTA-DASLab GSQ-RCO `Q2_0`
Qwen3.8-Flash-Next (two shards, 66.4 GB, SHA-256s as in `config/qwen3.8-flash-next-cuda.json`) with the shared MTP
head, `MAX_CONTEXT=16384`, `TS_Q4E_HC_Q8=1`, `TS_Q4E_MTP_EXPERTS=q2_0`.

**Qwen4Exp is a shared-runtime family.** It declares `ServingContract.SharedRuntime(hasRoutedExperts: true)` on every
backend but MLX (whose loader cannot hold the shipped quants: `Qwen4ExpArchitecture.MlxRefusal`), left
`ServingContractConformanceTests.LegacyBespokeFamilies`, and `Qwen4ExpRuntimeConformanceTests` proves the runtime's
mechanism tests on its synthetic checkpoint (hyper-connections, the PLE n-gram layer, QSA, Gated DeltaNet, the
shared-expert MoE): placements (TP 2, two stages, their 2 x 2 hybrid; per-rank graphs asserted), batched slots in every
placement, concurrent requests through the engine on one device and over the hybrid, host experts on one device and
over stages, checkpoints (managed and the pinned GGML backend with device copies) and speculation. It is graph-only
(`GraphOnlyFamilies`). What the deleted `Qwen4ExpModel` left behind went with it: the native `TSG_Q4E_EXPERT_REDUCE`
kernel and `try_peek_cached_device_copy` (no callers), and the references to the removed engine in native comments,
`eng/regression`, `eng/validation` and TensorAgent. `TS_Q4E_HC_Q8` and `TS_Q4E_MTP_EXPERTS` stay: they are the runtime's
own precision and VRAM choices that the presets and TensorAgent set, not switches to a superseded path (8).

**Found and fixed on the real model.**

* **MTP speculation under `--tp` crashed every drafting request** (`rmsnorm expects gamma element count to match the last
  dimension of src`, in `RunDraftLayerPerOp`). Under per-rank graphs the unsharded draft layer ran per op, and the per-op
  path has no form of this family's draft input (the hyper-connection streams it chains); on the managed backend it failed
  on a missing norm instead. The draft layer now runs as one device's graph on the last stage's rank 0 (a step of no rank:
  every head, the model's own weights and the layer's whole cache; `StepHeads` / `StepKvHeads`), on every family.
  `Qwen4ExpRuntimeTests.MtpUnderTensorParallelismMatchesPlainGreedy` (TP 2 and the 2 x 2 hybrid) covers it.
* **Direct-CUDA `--layer-split 2` refused the model** ("the model's quantized weights need 35097 MiB of device memory and
  the CUDA device has 23674 MiB free"): the fit check counted every weight against the first GPU, though the preload puts
  each on its layer's GPU. Each device is now asked for its own share (`RefuseQuantizedWeightsThatCannotFit`).

* **Loading the model for direct-CUDA `--tp 2` took 108 s** (`ggml_cuda`'s: 22 s): the weight sharding matched each of the
  74K tensor names against each of the ~74K patterns (every expert member is listed) by substring, and logged the patterns
  on one 2.3 MB line. Whole names are looked up now (`ShardWeightsForTensorParallelism`) and the line is gone.
* **Tensor-parallel decode steps never advanced** (`TryAdvanceRanked`): the check compared the step's `Slot` objects with
  the kept step's, but each step hands the primary cache in a new one, so every decode step re-traced and found its plans by
  signature, on GGML and on the tensor executors alike, and direct CUDA had no kept step to record. The check now compares
  what the plans bind (caches, states, capacity, rotary offset), as the one-device advance does.

**Qwen3.8 Flash Next end to end** (greedy; text: 96 tokens of a short prompt; bench: `--benchmark`, 512 prompt / 128 decode,
best of two runs; long: a 5,130-token document and a question, `--no-skills`; MTP: `--draft-model` with the shared head):

| Placement | Text | MTP acceptance (short / long) | Bench prefill / decode tok/s | Long: prefill s / decode tok/s | 4 requests at once |
|---|---|---|---|---|---|
| `ggml_cuda --layer-split 2` | coherent | 49 % / 72 % | 1,659-1,662 / 74.0-77.9 | 3.4 / 61.6 | 32.1 tok/s aggregate (lone 60.2): 2 of 4 re-prefilled |
| `ggml_cuda --tp 2` | coherent | 40-44 % / 50 % | 1,123 / 71.5 (1,162-1,172 / 57.6-58.9 before its steps advanced) | 18.4 / 46.8 | 24.2 aggregate (lone 46.3): 2 of 4 re-prefilled |
| `cuda --layer-split 2` | coherent | 76 % / 72 % | 1,943 / 96.2 | 15.0 / 66.0 | 135.3 aggregate (lone 82.2) |
| `cuda --tp 2` | coherent | 48 % / 72 % | 303.8-310.0 / 103.7-103.9 (232-294 / 23.1-27.6 unrecorded) | 21.8 / 59.1 | 89.0 aggregate (lone 64.0) |

Every placement answers the document question with the same sentence, and no op fell back to the CPU. No placement's
concurrent greedy replies all equal the lone ones (1 of 4 on `cuda --tp 2` and on `ggml_cuda`, 0 of 4 on `cuda
--layer-split 2`): batched rows take other kernels than one row, and the Q2_0 checkpoint's near-ties part there; the
engine's own batching tests (F32 fixtures) are exact. The `ggml_cuda` bursts re-prefilled two of the four
requests because their shared-prefix checkpoint could not be cloned: "a clone needs 206 MiB of HostKv but 0 MiB is spare"
(the model's 26.8 GB of host-only tables leave this 62 GB VM no host budget); direct CUDA resumed all four.

**Suites on the GPUs.** The Qwen4Exp and MoE-kernel tests on the default lane: 318 passed, 56 skipped; on the `cuda` lane
(`TS_TEST_GGML_BACKEND=cuda`): 309 passed, 59 skipped; the two-GPU tests (rank and stage graphs on `ggml_cuda`, the direct-CUDA
placements, the P2P all-reduce, Qwen4Exp's stages and rank graphs): 23 passed, 2 skipped. Skipped there and not counted: the Vulkan
pair and a GLM-DSA test whose model is not on the VM. The opt-in `Qwen4ExpQ2_0Int8PromptTests` precision study (hours) was
not run.

**Direct-CUDA tensor parallelism.** Every all-reduce waited for every device three times (before the reduce, after the
reduce to GPU 0, after the broadcast), so the host's op launches never overlapped the devices' work, every step's ranks were
traced again, and no decode step was recorded.

* `CudaP2PCommunicator.AllReduce` now runs ordered on the devices where every pair passed the peer self-test (a peer copy
  and a kernel reading the peer's memory): each rank's stream records that its partial is ready and waits for its peers';
  every rank sums all the partials over the peer mappings in rank order into its scratch (the same additions on every
  rank, so the ranks hold the bits the reduce-to-zero made: `CudaP2PAllReduceTests.DeviceOrderedAllReduceMatchesTheHostSynchronizedOne`
  over a 24-reduction chain with no host read between); once every rank has read the others', each copies its sum over its
  partial. The host never waits. Pairs without verified peer reads keep the host-synchronized reduce-to-zero. A scratch
  that grows is retired, not freed (a recording keeps reading the one it was recorded with).
* A ranked step that advances runs as the ranks' compiled plans in lockstep (`TensorGraphExecutor.RunRanked`: each plan
  up to its next all-reduce, every all-reduce kept live on every rank); every other step streams each rank's ops as the
  trace emits them (`TryRunRankedStreamedStep`), which lets the host trace while the devices work. Compiled plans for every
  step had made direct CUDA's prompt chunks ~5 % slower and Mistral-Small-24B's decode 5 % slower (ABBA, streamed against
  compiled: Nemotron-H-8B prefill 3,719 -> 3,532, gpt-oss-20b prefill 3,154 -> 2,982, Mistral decode 64.1 -> 61.0); the
  per-step choice kept the gains and lost the losses (streamed against per-step, decode: Qwen3.5-0.8B 108.6 -> 117.3-121.1,
  gemma-4-E4B 42.0-42.4 -> 44.3-45.3, Mistral 63.8-65.0 -> 63.8-64.1, Nemotron 73.2-73.5 -> 73.7-73.8; prefill within noise;
  the greedy text equal in every pair).
* A kept decode step is recorded once as one CUDA graph over every rank's device and replayed a position on
  (`RankedDecodeCapture`): the recording begins on rank 0's stream and every other rank's stream joins it through an event,
  so each rank's kernels and the all-reduce's event waits land in the one graph on their own devices (a probe on the VM
  first showed a capture holding work on both GPUs replays correctly). Each rank keeps its stable inputs, dynamic lengths
  and the pool blocks its kernels used (`CudaGraphCapture` tracks a context per allocator; `CudaPrefillGraphCache` takes
  joined captures, which own blocks but no graph; `CudaDecodeDynParams` activates one block per rank); each launch waits
  for what the ranks' streams queued, and each rank's stream waits for the launch. A step whose host reads a device value
  mid-step (routed experts that route on the host) is not recorded, as on one device.
  `Qwen35RuntimeTests.DirectCudaTensorParallelDecodeReplaysItsRecording` (two GPUs) checks the advances, the recordings and
  their replays against the unrecorded ranks (relL2 <= 1e-5) and one GPU.

Decode tok/s of `--tp 2`, the device-ordered all-reduce against the host-synchronized one (ABBA, best of two runs of
512/128; the greedy text equal in every pair):

| Model | Device-ordered all-reduce: decode | prefill | One GPU decode |
|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | 103 -> 104 | 18.4K -> 24.8K | 417 |
| Qwen3.5-9B Q8_0 | 56.3 -> 79.0 | 3973 -> 4394 | 65.0 |
| gemma-4-E4B Q8_0 | 37.3 -> 40.6 | 4567 -> 5773 | 83.8 |
| Nemotron-H-8B Q8_0 | 55.2 -> 70.5 | 3269 -> 3628 | 61.6 |
| gpt-oss-20b MXFP4 | 61.8 -> 66.2 | 2831 -> 3054 | 133 |
| Mistral-Small-3.1-24B Q4_K_M | 39.7 -> 64.0 | 1596 -> 1711 | 38.7 |

The advancing, recorded decode steps against the per-step build before them (D: no step advanced, E: advanced and
recorded; ABBA D1 E1 E2 D2, best of two runs of 512/128 each):

| Model | Decode D -> E | Prefill D -> E | One GPU decode |
|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | 121.1-121.8 -> 394.2-408.3 | 23.5K-25.5K -> 22.9K-27.5K | 417 |
| Qwen3.5-9B Q8_0 | 80.6-81.8 -> 110.0-110.1 | 4,260-4,471 -> 4,246-4,249 | 65.0 |
| gemma-4-E4B Q8_0 | 45.8-45.9 -> 106.2 | 5,578-5,807 -> 5,612-5,629 | 83.8 |
| Nemotron-H-8B Q8_0 | 74.0-75.5 -> 107.2-107.7 | 3,629-3,767 -> 3,575-3,594 | 61.6 |
| Mistral-Small-3.1-24B Q4_K_M | 64.3-64.9 -> 63.7-63.8 | 1,698-1,704 -> 1,703-1,706 | 38.7 |
| Qwen3.8 Flash Next Q2_0 (D: two separate runs) | 23.1-27.6 -> 103.7-103.9 | 232-294 -> 304-310 | layer split 96.2 |
| Qwen3.5-9B Q8_0 on `ggml_cuda` | 98.7-98.9 -> 103.0-103.9 | 5,164-5,175 -> 5,039-5,071 | |

The greedy text is equal in every pair. `--tp 2` now decodes faster than one GPU on every model here but the 0.8B (at 95 %
of it), and Qwen3.8 Flash Next faster than over two stages. Mistral-Small's family declares no advancing decode steps
(`DecodeStepsAdvance`), so it neither advances nor records. Prefill is 2-3 % lower with E on the 9B and Nemotron (and on
`ggml_cuda`); not investigated (the kept recordings hold their pool blocks).

**Open.**

* `ggml_cuda --tp 2` prompt chunks of a family that sums its partials exactly (Qwen3.8 Flash Next: `ExactTensorParallelSums`)
  reduce in 32,764-element pieces without NCCL (ggml's own transport carries wider sums in BF16), about 30K collectives a
  4K-row chunk: its 5,130-token prompt took 18.4 s against 3.4 s over two stages. Closed in 9.7 (an exact all-reduce over
  peer memory for the wider partials: 4.0 s).
* Direct CUDA's long prompts: 1,943 tok/s at 512 tokens but 343 over 5,130 (`--layer-split 2`; `--tp 2` 218). Not profiled
  further here.
* Families that declare no advancing decode steps (the generic decoder's: Mistral-Small, Qwen3-VL, Hunyuan dense) re-trace
  every tensor-parallel decode step and record none; turning `DecodeStepsAdvance` on for them needs their advance checks.
* A step whose host reads a device value mid-step (routed experts that route on the host, such as the BF16 experts of the
  `moe-tp` fixture) runs unrecorded, as on one device.
* The hybrid (`--tp 2 --layer-split 2`) was validated on simulated devices only; the VM has two GPUs.

### 9.7 Diffusion denoisers over two GPUs; an exact all-reduce over peer memory (2026-11-28)

The same two-GPU VM as 9.5 and 9.6 (two RTX PRO 4000 Blackwell, 24 GB each, PCIe, ggml `bb877c0c` unchanged, CUDA 13.2,
no NCCL).

**What changed.**

* `DenoiserStages` (`TensorSharp.Models/SharedDiffusion`): `--layer-split N` for every diffusion family as whole-block
  stages, contiguous block spans balanced by weight bytes, one program a stage on its device, the residual stream (or
  streams: video and audio, image and text) handed on in F32 through the host, the per-step values (time embedding,
  modulation, rotary and segment tables) inputs of every stage. GGML stages compile and run with the context's active rank;
  a tensor executor is one a device. MiniMax-H3 video and MiniMax-H3-Image on `cuda` and `ggml_cuda`, Qwen-Image 2.1 on
  `ggml_cuda`, LTX 2.5 on `cuda`.
* `DenoiserRanks` and `DitShards`: `--tp N` for the denoisers on direct CUDA as per-rank programs (Megatron: q, k, v and
  fc1 by output rows, the attention output and fc2 by input columns with quantized blocks whole, a `GraphOp.AllReduce`
  before each gated residual, a LoRA set's factors cut the same way, the tensor executors joining one collective).
  MiniMax-H3 video, MiniMax-H3-Image and LTX 2.5 (whose whole-width q/k norms take an all-reduced sum of squares, 14
  all-reduces a block). Qwen-Image 2.1's `--tp` on `ggml_cuda` is its ranked GGML programs, as before.
* Per-device native state: the cuDNN SDPA and the Q4_K/int8 GEMM states (`tsg_cuda_cudnn_sdpa.cu`,
  `tsg_cuda_q4k_gemm.cu`) were process-wide and made on the first GPU, so a stage on the second failed ("backend graph
  execution failed"); each device has its own, and the releases visit every device that made one.
* An exact F32 all-reduce of TensorSharp's own over peer memory for `ggml_cuda` without NCCL (`ggml_ops_tp_probe.cu`:
  events, a peer copy of every other rank's partial, a sum in rank order on each GPU), for partials wider than the
  32,764-float pieces the exact fallback ran one of the context's collectives each (`TS_GGML_TP_P2P_ALLREDUCE=0` turns it
  off). Narrower partials keep the context's collective: taking every partial (with peer access left on, below) cost
  Qwen3.8-27B's decode 6 % (ABBA, 512/128, best of two: 57.5-57.8 tok/s against 61.1-61.5, prefill alike) and Qwen3.8
  Flash Next's 8 % (65.7 against 71.5). The all-reduce leaves peer access off, as the peer-copy probe does.
* The tensor executors: a product whose first operand is a large host input (past 65,536 floats, kept on the host until
  read: MiniMax-H3-Image's PDD head, `[hidden, patch]` F32 every step) read its absent tensor, which the synthetic
  checkpoints' small heads never reached (the real checkpoint on `cuda` failed on its first step;
  `GraphLargeInputViewTests.AProductOfAnInputFirstOperandReadsItAtAnySize`). `GraphOp.GroupNorm` is the layer norm of each
  group's contiguous run, so MiniMax-H3-Image's VAE encoder, and with it edits, run on `cuda` (its leaves as device
  tensors; `MiniMaxH3ImageEditTests.VaeEncoderMatchesTheNumPyOracleOnTheManagedExecutor` and `...OnCuda`).

**Tests on the two GPUs.** Run with `TS_TEST_GGML_BACKEND=cuda` over every test whose name names tensor parallelism, whole-block
stages, two GPUs or MiniMax-H3-Image: 426 passed and none failed, among them the stages and the ranks against one GPU
for MiniMax-H3 video (`cuda` and `ggml_cuda`, the eight frozen cases each), MiniMax-H3-Image (`cuda`, with and without
LoRA, Q8_0 and BF16), Qwen-Image 2.1 (`ggml_cuda`) and LTX 2.5 (`cuda`, with and without the adapter). The 49 skipped
need more GPUs (3 to 10 ranks), another backend (Metal, `ggml_cpu`) or checkpoints the VM lacks, and are not counted.
After the all-reduce's last change (peer access left off), the GGML and CUDA rank-graph tests, the stages' tests and the
MiniMax-H3-Image tests (283) passed twice in a row. `SharedRuntimeConformanceTests.RankGraphsOnGgmlMatchOneDevice` (qwen3vl)
failed in one of 19 runs over this work (token 0 was 191 against 64, a 3.7 % margin; it then passed ten times alone and
three times in that run's whole set) in a process where the peer path never ran, so on the context's own collective as
before it; not explained (Open).

**Real checkpoints** (one run each, `--diffusion-seed 7`; time is the denoising loop; memory is each GPU's peak sampled every
0.5 s, the first GPU also holding the encoders and the VAE; PSNR against one GPU over the decoded frames):

| Family, backend | Workload | 1 GPU | `--layer-split 2` | `--tp 2` | PSNR: split / TP |
|---|---|---:|---:|---:|---|
| Qwen-Image 2.1, `ggml_cuda` | 1024², 40 steps | 44.6 s (1.05 s a step) | 43.3 s (1.05 s) | 34.4 s (0.79 s) | identical / 40.4 dB |
| Qwen-Image 2.1-Turbo, `ggml_cuda` | 1024², 8 steps | 10.2 s (1.07 s) | 10.0 s | 9.9 s (0.76 s) | identical / 28.2 dB |
| Qwen-Image 2.1 + Fun-Acc-4Step LoRA, `ggml_cuda` | 1024², 4 steps | 6.3 s (1.27 s) | 6.8 s | 5.2 s (0.90 s) | identical / 40.6 dB |
| MiniMax-H3-Image, `ggml_cuda` | 1024², 6 steps | 5.8 s (0.70 s) | 5.8 s (0.68 s) | refused | identical / - |
| MiniMax-H3-Image + pDMD 2-step, `ggml_cuda` | 1024², 2 steps | 3.3 s | 3.5 s | refused | identical / - |
| MiniMax-H3-Image, `cuda` | 1024², 6 steps | 28.1 s (3.50 s) | 22.4 s (3.47 s) | 13.8 s (1.92 s) | identical / 52.3 dB |
| MiniMax-H3-Image + pDMD 2-step, `cuda` | 1024², 2 steps | 9.0 s (3.66 s) | | 8.1 s (1.97 s) | - / 61.8 dB |
| MiniMax-H3-Image edit, `cuda` | one reference, 2048² sampled | 144.3 s (23.9 s) | 147.7 s (24.5 s) | 84.5 s (12.6 s) | identical / 57.9 dB |
| MiniMax-H3 video, `ggml_cuda` | 17 frames at 640x384, 20 steps | 21.9 s (1.03 s) | 22.0 s (1.01 s) | refused | identical / - |
| MiniMax-H3 video + Turbo 4-step, `ggml_cuda` | 4 steps | 6.4 s | 6.3 s | refused | identical / - |
| MiniMax-H3 video, `cuda` | 20 steps | 110.0 s (5.42 s) | 113.3 s (5.61 s) | 62.5 s (2.93 s) | identical / 42.0 dB |
| MiniMax-H3 video + Turbo 4-step, `cuda` | 4 steps | out of memory | 24.9 s (5.88 s) | 17.3 s (3.16 s) | - / 40.8 dB against the split |
| LTX 2.5 distilled, `cuda` | 17 frames at 512x320, 11 steps | 8.8-9.4 s (0.43 s) | 8.9-9.1 s (0.44 s) | 7.9-8.0 s (0.36 s) | identical / 26.9 dB |

Peak memory and the prompts are in the model pages (docs/models: qwenimage21, minimax-h3-image, minimax-h3, ltx-2.5).
The edit on `cuda` and on `ggml_cuda` turned the lanterns blue and kept the rest (42.0 dB apart; their products differ:
F32 activations on `cuda`, q8_1-guarded int8 on `ggml_cuda`).

The stages give one GPU's pixels byte for byte on every family and backend, plug-ins included. Tensor parallelism changes
the order partials are summed in, so its pictures are not one GPU's bits; the rounding compounds along the trajectory into
moved details (Qwen-Image Turbo 28.2 dB: the same room and cat; LTX 26.9 dB: the same lake and boat, the sail cut
differently), most with a distilled model's few large steps. The per-step differences are bounded on the synthetic
checkpoints by the two-GPU tests above.

**Text models with the peer all-reduce** (`ggml_cuda --tp 2`, 512/128 best of two, ABBA where two values are given):

| Qwen3.8 `ggml_cuda --tp 2` | The context's collectives | The peer path for every exact sum, peer access left on | Multi-chunk partials only, peer access left on | Multi-chunk partials only, peer access off |
|---|---:|---:|---:|---:|
| 27B decode, tok/s | 61.1-61.5 | 57.5-57.8 | 61.5, 61.5 | 61.3 |
| 27B prefill, tok/s | 1,861-1,863 | 1,835-1,891 | 1,865-1,876 | 1,872 |
| Flash Next decode, tok/s | 71.5 | 63.8-65.7 | 69.6 | 73.5 |
| Flash Next prefill, tok/s | 1,154 | 1,866-1,959 | 1,954 | 1,935 |
| Flash Next 5,130-token prompt | 18.4 s | 15.4 s | 11.1 s | 4.0 s |

Qwen3.8-27B sums only its decode partials exactly, and they fit one piece: the multi-chunk rule leaves it on the context's
collective. Qwen3.8 Flash Next sums every partial exactly (`ExactTensorParallelSums`), so its prompt chunks take the peer
path. The all-reduce first enabled peer access and left it on; the peer-copy probe hands the devices back as it found them
because enabling it changes the path the context's own collective takes (it measured 30 % of tp2 decode), so the
all-reduce now leaves it off too: its copies need no mapping and its sum reads only local memory. That costs the copies a
little (Qwen-Image 2.1 `--tp 2`: 0.79 s a step against 0.76 s). The answer to the 5,130-token prompt is the same text in
every column. With peer access left on, the context's collective had also taken the slow path for everything the
peer path left to it: the long prompt took 11.1 s, and 4.0 s with it off (3.4 s over two stages).

**Open.**

* `--tp` on `ggml_cuda` for MiniMax-H3 (video and image) and LTX 2.5 (its ranked runner takes no DiT regions), and the
  hybrid (`--tp` with `--layer-split`) for every denoiser, are refused.
* MiniMax-H3 video on direct CUDA is about five times slower than on `ggml_cuda` on one GPU (110 s against 21.9 s), so
  `--tp 2` on `cuda` (62.5 s) is still slower than one GPU on `ggml_cuda` where that fits.
* LTX 2.5's IC-LoRA adapters are gated on Hugging Face (401 here): LTX under stages and TP was checked with an adapter on
  the synthetic checkpoint only. Qwen3.8-27B (text) takes no LoRA.
* MiniMax-H3-Image on direct CUDA keeps F32 activations in every product (3.5 s a 1024² step against 0.70 s on
  `ggml_cuda`'s int8 tensor-core products): about 11 TFLOPS. A faster product there is a precision decision of its own.
* The intermittent `ggml_cuda --tp 2` failure of `SharedRuntimeConformanceTests.RankGraphsOnGgmlMatchOneDevice` (qwen3vl)
  above: one failure in 19 runs, on code this work did not change.

### 9.8 Long prompts over two GPUs: pipelined whole-layer stages (2026-11-28)

Two NVIDIA RTX 2000 Ada (16 GB each, sm_89, PCIe), driver 595.112.07, CUDA 13.2, ggml v1.1.1 (`bb877c0c`) unchanged,
no NCCL. Qwen3.5-9B Q8_0, Nemotron-H-8B-Reasoning Q4_K_M, Qwen3.8-27B UD-IQ3_XXS and Mistral-Small-3.1-24B Q4_K_M (the
last does not fit one GPU).

**Before.** The CLI benchmark (`--benchmark --bench-chunked`: the prompt through `ForwardRefill` in 2,048-token chunks,
best of two runs), prefill tok/s for a 1,024- and an 8,192-token prompt:

| Model | Backend | 1 GPU | `--layer-split 2` | `--tp 2` |
|---|---|---:|---:|---:|
| Qwen3.5-9B | `ggml_cuda` | 1,969 / 1,924 | 1,918 / 1,893 | 2,615 / 2,523 |
| | `cuda` | 1,728 / 1,834 | 1,555 / 2,794 | 2,283 / 2,258 |
| Nemotron-H-8B | `ggml_cuda` | 1,589 / 1,606 | 1,573 / 1,590 | 2,516 / 2,432 |
| | `cuda` | 971 / 1,093 | 960 / 1,698 | 1,617 / 1,780 |
| Qwen3.8-27B | `ggml_cuda` | 553 / 536 | 553 / 536 | 829 / 803 |
| | `cuda` | 407 / 478 | 405 / 664 | 654 / 731 |
| Mistral-Small-3.1-24B | `ggml_cuda` | does not fit | 721 / 706 | 1,148 / 1,080 |
| | `cuda` | does not fit | 517 / 924 | 832 / 917 |

* A `ggml_cuda` layer split was one GPU's speed at any length. Each stage's chunk is a GGML run, and a run drains every
  device before it returns (the native runner's host read barrier), so stage 1 took chunk k only once stage 0 had
  finished it, and stage 0 took chunk k + 1 only once stage 1 had finished chunk k.
* Direct CUDA's stages overlapped across the refill's chunks (a run that reads nothing back returns with its device work
  queued: the last stage's), so its 8K refill gained 1.4-1.6x; a 1K prompt is one chunk, with nothing to overlap.
* The engine's route did not overlap on either backend: the scheduler hands a lone prompt over as steps of at most
  `TS_SCHED_MAX_BATCHED_TOKENS` (4,096) rows, each one slot step through the stages in turn. A 5,131-token chat prompt
  (CLI, greedy) took 3.04 s on one GPU and 3.07 s over two `ggml_cuda` stages (Qwen3.5-9B).
* Tensor parallelism gained 1.31-1.51x on `ggml_cuda` and 1.23-1.63x on `cuda` at 8K. Its all-reduces cross PCIe at
  about 10 GB/s a rank: a microbenchmark of a 2,048-row chunk's 4,096-wide F32 partial took 3.4 ms by peer reads (direct
  CUDA's) and 3.1 ms by the copy engine. At two a layer that is, by estimate, about a quarter of Qwen3.5-9B's direct-CUDA
  chunk, of which the copy engine would save about 3 %, so it was not pursued; overlapping the all-reduces with the next
  rows' products is the remaining lever there (Open).

**What changed.**

* `StandardDecoderModel.PipelinedPrompt.cs`: a long prompt over local whole-layer stages runs as wavefronts of chunks,
  wavefront t running stage s on chunk t - s. On GGML the wavefront's plans are one `IRankedGraphExecutor.RunRanked` (every
  device's graph queued before any is waited for); on the tensor executors they run one after another, the last stage
  first, so each earlier stage runs while the later ones' work is queued. Each stage's step is the one the chunk's
  sequential step emits (its layers, caches and states; the rows it reads are the previous wavefront's output of the stage
  before it), so the result is those chunks one after another, bit for bit.
* Both routes: `ForwardRefill`, and the engine's lone prompt step (`TryForwardSlotPromptPipelined`: one request, a plain
  prompt, no rows handed in or out, no drafter features, no draft layer or DFlash ring following it), which runs its last
  row as a one-row step for the logits.
* The chunks: on `ggml_cuda` (and `ggml_vulkan`) `TS_PIPELINED_CHUNK` rows, 256 by default; a mixture of many routed experts
  on `ggml_cuda` chooses them by its step's cost, and three families have measured numbers of their own (**Mixtures: chunks
  by the step's cost** below); on direct CUDA its own lone
  prompt step (the activations the device's room holds, at most 2,048 rows) unless `TS_PIPELINED_CHUNK` is set. A step
  pipelines from two chunks on. `TS_PREFILL_CHUNK` (2,048) remains the chunk of a refill run one after another.
* A wavefront that finds no device memory: every stage's graph is allocated before any computes, so nothing of it ran. The
  chunks between the stages go through the stages they still miss and the rest of the prompt pipelines on in chunks of half the
  rows or fewer (`FinishInNarrowerChunks`); no stage runs a row twice, so recurrent states stay right. Down to 256 rows, then
  idle conversations are given up once, then the request fails as a step without memory does. Not over nodes, with experts on
  the host, or where a stage hands on values of a whole chunk (DeepSeek V4.1). The engine serves such a prompt again later from
  its start, unless the wavefronts before that one took the place of something its first rows read: recurrent states have moved
  on, and a sliding window's ring may hold the prompt's rows in the cells of the conversation's rows before it (Gemma 4's test
  model: 3.4e-2 to 9.5e-2 away, without a message). That request ends as in the next point (`MayRunRowsAgain`).
* A step that passes the stages one after another (a short prompt, a decode step, a draft window's verify) and finds no memory
  on a later stage repeats that stage alone, twice, with more given up each time. A prompt or decode step cannot go back to its
  first stage where the model keeps recurrent states: those of the stages before have moved on, and the step repeated on them
  gave other logits without a message (Qwen4's test model: up to 5.9e-2 away). So where the third try fails too, the step ends
  there: its slots are marked (`Slot.StatesAhead`), no caller repeats it (`MayRunAgain`), `DeviceMemoryExhaustedException.RowsRun`
  names their requests with -1, and the engine ends those requests with the memory's error (HTTP 507 on the server), keeps
  nothing of them for later turns, and lets the other requests go on. A tensor-parallel group's stage (`--tp` with
  `--layer-split`) ends the step at its first shortage. A model without such states repeats the step as before, and so does a
  verify of two or more rows on any model: it reads the recurrent states and writes its rows' into the window's own buffers (kept
  while a stage repeats, since the commit reads what the stages before wrote), so it runs again from its first stage and,
  refused again, is declined: its requests decode plainly.
* The steps: a model whose lone prompts pipeline asks the scheduler for steps of 8,192 tokens (`ISoloPrefillBudgetModel`,
  Muse Spark's rule: a remainder of at most 2,048 joins the step before it), since the stages fill and drain once a step.
  It keeps the scheduler's steps once a prompt was followed (the engine speculates or feeds a DFlash ring: those steps do not
  pipeline); a chosen step that does not pipeline after all (a request's LoRA, or the first followed prompt, whose
  registration comes after the step was chosen) runs in the steps it would have had.
* `TS_PIPELINED_PROMPT=0` turns the pipeline off. Not pipelined: `--tp` (alone or with `--layer-split`), a multi-node
  pipeline, host experts, a request's LoRA, media, multi-axis position tables, prompts a draft layer or DFlash ring follows
  (a speculating request's).

**Choosing the chunks.** On `ggml_cuda`, in the scheduler's 4,096-row steps, the 5,131-token prompt took (by chunk rows):

| Model | Off | 1,024 | 768 | 512 | 384 | 256 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 3.07-3.10 s | 2.25 s | 2.20 s | 1.98-1.99 s | 2.17 s | 1.86 s | 1.99 s |
| Nemotron-H-8B | 3.59 s | | | 2.26 s | | 2.11 s | |
| Qwen3.8-27B | 10.32 s | | | 6.90 s | | 6.70 s | |
| Mistral-Small-3.1-24B | 8.68 s | | | 5.25 s | | 5.13 s | |

On direct CUDA, inside its own 2,048-row steps, small chunks helped Qwen3.5-9B Q8_0 (3.30 s off, 2.61 s at 256, 2.94 s at
768, 3.31 s at 1,024) but cost the other formats more than the overlap gave (256 rows: Nemotron-H-8B 5.48 s against 5.21,
Qwen3.8-27B UD-IQ3_XXS 17.4 s against 11.5, Mistral-Small-3.1-24B Q4_K_M 14.0 s against 10.2): its products of prompt rows
cost about the same at any rows. In one 5,131-row step (the scheduler's solo step raised by `TS_SCHED_SOLO_PREFILL_CHUNK` and
`TS_SCHED_MAX_BATCHED_TOKENS`, as the chosen steps now do), 2,048-row chunks took 2.39 s, 3.61 s, 8.26 s and 7.02 s (1,024:
2.21, 3.60, 8.96 and 7.48 s), and `ggml_cuda`'s 256-row chunks 1.76 s (Qwen3.5-9B) and 6.43 s (Qwen3.8-27B).

**Mixtures: chunks by the step's cost** (`StandardDecoderModel.PipelinedChunks.cs`). A mixture's step reads every routed
expert's weights once a layer whatever its rows, so 256-row chunks lost more than the second GPU gave. Qwen4-35B-A3B (256
experts a layer, 8 a row) on two A40s, `--layer-split 2`, first token in s, means of three (2026-12-24):

| Prompt | One card | Off | 256 | 512 | 1,024 | 2,048 | The rule |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5K | 0.180 | 0.176 | 0.243 | 0.250 | 0.173 | 0.178 | 0.177 |
| 1K | 0.276 | 0.275 | 0.417 | 0.341 | 0.319 | 0.271 | 0.273 |
| 2K | 0.491 | 0.499 | 0.780 | 0.595 | 0.509 | 0.527 | 0.535 |
| 4K | 0.883 | 0.888 | 1.449 | 1.024 | 0.833 | 0.781 | 0.800 |
| 8K | 1.738 | 1.741 | 2.783 | 1.984 | 1.566 | 1.355 | 1.385 |
| 32K | 8.08 | 8.05 | 11.99 | 8.45 | 7.11 | 6.18 | 5.97 |
| 4 x 8K at once, last | 7.34 | 7.28 | 11.63 | 8.39 | 6.85 | 7.54 | 7.02 |

A wavefront at 8K took 83 / 114 / 170 / 263 ms for 256 / 512 / 1,024 / 2,048 rows: a fixed part of about 700 rows' time plus
the rows. The rule is that one number: k chunks of a prompt take k + stages - 1 wavefronts of 700 rows and a chunk's, and the k
of least time is taken, the prompt cut evenly. Over two stages that is one step up to about 1,400 rows, two chunks at 2K and 4K,
four at 8K (an 8,192-token step). A chunk has at most 2,048 rows, as many as the startup warm-up's prompt, which runs as one step
and so sizes every stage's arena for them (only a longer window grows it after that), and no more than the sliding-window rings
take, the family's steps carry at that window, and every card has room for (the bytes a row took, learned from the warm-up on).
Of several prompts in a step each with 700 rows or more is chunks of its own; shorter ones stay in the step of the last rows.
Where a card has not room for twice the rows (by the bytes a row took), prompts of more than 256 rows go pipelined even where
one step is the faster way: only wavefronts can go on narrower.
The rule holds for models with at least 16 times as many experts a layer
as a row uses, all of them on the `ggml_cuda` stages of one process. By their expert counts the shared runtime's Qwen3.5 and
3.6 mixtures, Qwen 3.8 Flash Next, Qwen3-VL's mixtures, GPT-OSS 120B and Nemotron's Bolt and Super take it too; they were not
measured.

Two other mixtures fit the same number (first token in s at 2K / 8K / 32K, 256 rows against the best column and what the rule
takes): Nemotron 3.5 Lightning (128 experts, 6 a row) 0.58 / 1.87 / 7.91 against 0.35 / 0.91 / 3.90 in 2,048-row chunks (a
fixed part of 690 rows); Gemma 4 26B-A4B (128, 8 a row), whose rings take 512 rows a step, 0.45 / 1.65 / 7.15 against 0.34 /
1.24 / 5.49 in 512-row chunks. Muse-Glimmer 1.5 30B is dense, its fixed part about 100 rows: 512-row chunks from 1,024 rows on,
2K / 8K / 32K 0.54 / 1.91 / 8.14 against 0.57 / 2.13 / 8.88 at 256, and four 8K prompts at once 3,699 tok/s of prompt against
3,047. GLM-5.3 and DeepSeek V4 keep their own rules. A wide chunk needs memory: Qwen4's 2,048 rows 538-649 MiB a card (its
one-card prompt steps of 4,096 rows take 1.1-1.2 GiB).

**After** (the defaults; the 5,131-token chat prompt through the CLI, prompt time; decode tok/s after it):

| Model | `ggml_cuda` off | pipelined | 1 GPU | `--tp 2` | `cuda` off | pipelined | 1 GPU | `--tp 2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 3.09 s | 1.76 s | 3.04-3.07 s | 2.39 s | 3.32 s | 2.39 s | 3.08 s | 2.52 s |
| Nemotron-H-8B | 3.59 s | 2.01 s | 3.54 s | 2.43 s | 5.10 s | 3.64 s | 5.01 s | 3.20 s |
| Qwen3.8-27B | 10.30 s | 6.43 s | 10.42 s | | 11.57 s | 8.19 s | | |
| Mistral-Small-3.1-24B | 8.70 s | 4.75 s | does not fit | | 10.30 s | 7.12 s | does not fit | |
| Decode, Qwen3.5-9B | 22.3 | 22.5 | 22.0 | 39.6 | 22.4 | 22.4 | 22.7 | 36.9 |

Every reply is the same text with and without the pipeline (at 512-row chunks Qwen3.8-27B's had ended "...while others are
offloaded to host memory." against "...are handled by the host.": a greedy near-tie under that chunking; the bits are those
of the same chunks one after another). Decode is unchanged. The 8K refill benchmark on `ggml_cuda`, prefill tok/s:

| Model | Off | 2,048-row chunks | 512-row chunks | `--tp 2` |
|---|---:|---:|---:|---:|
| Qwen3.5-9B | 1,884-1,892 | 2,837-2,911 | 3,348 (3,356 at 256) | 2,523 |
| Nemotron-H-8B | 1,593 | 2,449 | 2,815 | 2,432 |
| Qwen3.8-27B | 532 | 735 | 825 | 803 |
| Mistral-Small-3.1-24B | 703 | 1,084 | 1,246 | 1,080 |

On `ggml_cuda` two pipelined stages now prefill faster than `--tp 2` for each of the four in the 8K benchmark, and for
the two whose chat prompt ran under `--tp 2`; `--tp 2` keeps the faster decode (Qwen3.5-9B 39.6 tok/s against 22.5). The
pipeline gains 1.60-1.83x over the stages one after another on `ggml_cuda` and 1.39-1.45x on direct CUDA, where `--tp 2`
stays ahead for Nemotron-H-8B (3.20 s against 3.64).

**Speculation and serving.** With `--spec` (Qwen3.8-27B's MTP layer) the prompt is not pipelined, and the pipeline's switch
changes nothing: on `ggml_cuda` the same reply and prompt time with it on and off (10.37 s against 10.40 s, 23.4-23.6 tok/s
decode at 69 % acceptance), on direct CUDA the plain greedy reply at 75 % acceptance. Through `TensorSharp.Server.Host`
(Qwen3.5-9B, `ggml_cuda --layer-split 2`, `eng/concurrent-parity.py`, eight requests over the server's shared 3,454-token
prompt): no errors with the pipeline on or off; the first request, which prefills the shared prompt, reached its first
token in 2.17 s against 3.11 s; a request with the 5,132-token document after the shared prompt took 3.18-3.25 s against
4.41-4.51 s (one GPU 4.40-4.46 s). The other requests prefill about 25 tokens after the shared prompt and do not pipeline:
their burst took 5.92 s against 5.91, and, with the shared prompt's checkpoint restored from disk, 6.46-6.58 s against
6.43-6.62 s (ABAB). Equal to their lone replies: 4-6 of 8 either way (one GPU 5 of 8), as the batched steps' kernels part on
near ties.

**Tests.** `PipelinedPromptTests`: the refill and the engine's slot route against the same chunks one after another, bit
for bit through the prompt and three greedy decode steps, for mistral3 (two and three stages), qwen3vl (routed experts),
qwen35 (Gated DeltaNet), nemotron_h (Mamba), gemma4 (sliding rings, a stage carry) and lfm3 (short convolutions) on the
managed executor, the GGML families on two `ggml_cuda` GPUs, and every family on two direct-CUDA GPUs; the lone steps a
model chooses (8,192, a joined remainder, none for one chunk, none once a prompt was followed, none on one device or with the
pipeline off), and a chosen step that does not pipeline running in the steps it would have had (it fails without that
fallback). On the VM, with `TS_TEST_GGML_BACKEND=cuda`, every test whose name names the pipeline, stages, two GPUs, a layer
split or the GGML rank graphs: 131 passed, none failed; the 9 skipped need checkpoints the VM lacks (DeepSeek V4.1, GLM), three
GPUs or Vulkan, and are not counted. The local suite (managed executor) before the chosen steps: 14,005 passed, none
failed, 1,459 skipped; after them the scheduler, slot, stage, prefill and pipeline tests: 701 passed, none failed.

**Open.**

* `--tp` (alone or under `--layer-split`) is not pipelined: its prompt chunks still wait for their all-reduces, about a
  quarter of a direct-CUDA chunk by the estimate above. Overlapping a chunk's all-reduces with the next rows' products, or a
  hybrid's stages with each other, is the next step there.
* A speculating request's prompt is not pipelined (its draft layer or DFlash ring follows the prompt's rows step by step),
  so `--spec` keeps the stages one after another on a long prompt.
* On direct CUDA a product of a few hundred prompt rows costs about as much as one of 2,048 for the K-quant and IQ formats,
  which keeps its chunks at 2,048 rows and its gain below `ggml_cuda`'s (1.39-1.45x against 1.60-1.83x).
* A shared-prompt checkpoint restored from disk costs every request that reuses it about 70 ms more to its first token
  than one the server prefilled itself (Qwen3.5-9B over two `ggml_cuda` stages: 127-160 ms against 58-75 ms alone, 408-983 ms
  against about 180 ms in a burst of eight), with the pipeline on or off. Not investigated here.
