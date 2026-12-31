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
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Models.Architecture;
using TensorSharp.Models.Lora;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.MLX;

using TensorSharp.Models.Backends;

namespace TensorSharp.Models
{

    public abstract partial class ModelBase : IModelArchitecture, IAdapterAwareModel, IGgmlHostMemoryOwner
    {
        public ModelConfig Config { get; protected set; }
        public ITokenizer Tokenizer { get; protected set; }
        public IMultimodalInjector MultimodalInjector { get; }
        public IBackendExecutionPlan ExecutionPlan { get; }

        /// <summary>Every model artifact opened for this checkpoint, including GGUF sibling shards.</summary>
        public IReadOnlyList<string> ModelFilePaths => _gguf?.FilePaths ?? _externalModelFilePaths;

        private readonly IReadOnlyList<string> _externalModelFilePaths = Array.Empty<string>();

        protected readonly GgufFile _gguf;
        private readonly GgmlContext _ggmlContext;

        /// <summary>The ggml context the model runs on (null on other backends): its backend type and device indices.</summary>
        private protected GgmlContext GgmlDeviceContext => _ggmlContext;
        // False when the context belongs to a caller-supplied tensor-parallel group, which
        // outlives this model; the owner releases the context's pool when it is disposed.
        private readonly bool _ownsGgmlContext;
        protected IAllocator _allocator;

        /// <summary>The backend session this model runs on (D05): its allocator, device group and native context, shared with any
        /// other model constructed on it and retired by its last owner.</summary>
        private readonly BackendSession _backendSession;

        /// <summary>The backend session this model runs on.</summary>
        public BackendSession BackendSession => _backendSession;

        /// <summary>The session <see cref="Create(string, BackendSession, ModelPlacementOptions, string)"/> is constructing a model
        /// on (its constructor takes a reference instead of making one).</summary>
        [ThreadStatic] private static BackendSession t_creatingSession;

        /// <summary>The allocator this model's tensors are on, for the GPU memory gauges
        /// (<see cref="Telemetry.GpuMemoryTelemetry"/>), which pick their device query by its
        /// type. Null on a model built without its constructor (a test fake).</summary>
        internal IAllocator DirectAllocatorForTelemetry => _allocator;

        /// <summary>A scope in which the large blocks this thread frees on a direct-CUDA device go back to the driver, not the
        /// allocator's cache (<see cref="TensorSharp.Cuda.CudaAllocator.ReturningToDriver"/>): a disposed slot's caches and
        /// states, a drafter ring given up. Null (no scope) elsewhere.</summary>
        private protected IDisposable ReturningToDriver()
            => _allocator is TensorSharp.Cuda.CudaAllocator cuda ? cuda.ReturningToDriver() : null;
        protected readonly BackendType _backend;

        protected readonly Dictionary<string, Tensor> _weights = new();
        protected readonly Dictionary<string, QuantizedWeight> _quantWeights = new();

        // ---- Tensor Parallelism ----
        protected ITensorParallelGroup _tpGroup;

        /// <summary>
        /// Make <paramref name="group"/> the tensor-parallel group every sharding / preload
        /// helper of this class works with until the returned scope is disposed. The shared
        /// decoder runtime binds each pipeline stage's own group in turn, so hybrid
        /// TP x layer-split placement reuses the same tested sharding code per stage.
        /// </summary>
        protected IDisposable BindTensorParallelGroup(ITensorParallelGroup group)
        {
            ITensorParallelGroup previous = _tpGroup;
            _tpGroup = group;
            return new GroupBinding(this, previous);
        }

        private sealed class GroupBinding(ModelBase model, ITensorParallelGroup previous) : IDisposable
        {
            private bool _done;
            public void Dispose()
            {
                if (_done) return;
                _done = true;
                model._tpGroup = previous;
            }
        }
        /// <summary>Whole-layer transport, separate from tensor-parallel sharding.</summary>
        protected ILayerSplitGroup LayerSplitGroup { get; }
        private protected ITensorParallelGroup DistributedControlGroup => (ITensorParallelGroup)LayerSplitGroup ?? _tpGroup;
        protected int TpDegree => _tpGroup?.Degree ?? 1;
        /// <summary>False for a component model that runs on a group its parent model owns. True: the group this model was
        /// handed is given to its backend session (<see cref="Backends.BackendSession.OwnGroup"/>), which disposes it with its
        /// last owner. Read by the constructor: an override returns a constant.</summary>
        protected virtual bool OwnsTensorParallelGroup => true;
        /// <summary>True when a component model created later shards the weights on this
        /// model's group, so nothing sharded at load does not mean the other GPUs idle.</summary>
        protected virtual bool ShardsWeightsInComponents => false;
        protected bool IsTensorParallel => _tpGroup != null && _tpGroup.IsActive;

        /// <summary>Total GPUs across all nodes (for weight shard sizing).</summary>
        protected int GlobalTpDegree => _tpGroup?.GlobalDegree ?? 1;

        /// <summary>First global rank on this node (for selecting local weight shards).</summary>
        protected int TpRankOffset => _tpGroup?.GlobalRankOffset ?? 0;

        /// <summary>Number of nodes in the distributed group (1 for local-only).</summary>
        protected int TpNodeCount => _tpGroup?.NodeCount ?? 1;

        /// <summary>Per-GPU sharded quantized weights, keyed by weight name.</summary>
        protected readonly Dictionary<string, QuantizedWeight[]> _tpQuantWeights = new();

        /// <summary>Per-GPU sharded F32 weights, keyed by weight name.</summary>
        protected readonly Dictionary<string, Tensor[]> _tpWeights = new();

        /// <summary>The whole weight's output rows, keyed by the sharded weight's name, for a weight the ranks split by output rows
        /// (each rank's product is its rows of the whole product's).</summary>
        protected readonly Dictionary<string, long> _tpWholeOutputRows = new();

        /// <summary>Per-tensor weight scale of a SHARDED weight, keyed by the
        /// name the TP linears look it up by. Recorded when the shards are cut,
        /// because the shard itself may be a plain F32 <see cref="Tensor"/> with
        /// nowhere to carry it. The scalar is shard-invariant, so one value
        /// covers every rank (see the TP linears for why).</summary>
        protected readonly Dictionary<string, float> _tpWeightScales = new();

        /// <summary>
        /// Stacked-along-experts views of MoE expert weight tensors keyed by
        /// the original GGUF tensor name (e.g. <c>"blk.0.ffn_gate_exps.weight"</c>).
        /// Populated in <see cref="LoadWeights"/> for any 3D <c>_exps.</c>
        /// tensor. Used by <see cref="GgmlBasicOps.MoEFFNPrefillSwiGLU"/> to
        /// dispatch the entire MoE FFN as a few <c>ggml_mul_mat_id</c> calls
        /// per layer instead of per-active-expert. May be null/empty when the
        /// model doesn't expose stacked views (e.g. some non-mmap paths).
        /// </summary>
        protected readonly Dictionary<string, StackedExpertWeights> _stackedExpertWeights = new();

        /// <summary>
        /// Names of the per-expert split views in <see cref="_quantWeights"/> that
        /// were carved out of a 3D <c>_exps.</c> tensor and are also covered by a
        /// <see cref="_stackedExpertWeights"/> entry (same underlying bytes). A
        /// model whose CUDA path serves MoE experts exclusively through the
        /// stacked-expert device buffer can consult this set (via
        /// <see cref="ShouldPreloadCudaQuantWeightToDevice"/>) to skip giving each
        /// per-expert view its own device copy, which would otherwise duplicate
        /// every expert byte a second time in VRAM on top of the stacked copy.
        /// </summary>
        protected readonly HashSet<string> _stackedExpertMemberNames = new();

        // ---- LoRA (text adapters) ----
        // One TextLoraBinding per adapter this model was asked about: its plan (decided once,
        // so its log line prints once) and, once bound, its factor tensors (materialized once
        // per model, not per request). The dictionary is guarded by _loraGate; the tensors are
        // created, selected and released under GpuComputeLock (see IAdapterAwareModel).
        private readonly object _loraGate = new();
        private readonly Dictionary<TextLoraAdapter, TextLoraBinding> _loraBindings = new(ReferenceEqualityComparer.Instance);
        // The binding the current engine step runs with (SelectStepAdapter), or null for base.
        private TextLoraBinding? _stepLora;
        // Where each source weight fused away at load now lives (OnFusedProjectionCreated): an
        // adapter names attn_q/k/v and ffn_gate/up, the forward runs attn_qkv and ffn_gate_up.
        private readonly Dictionary<string, (string Fused, long RowOffset, long Rows)> _fusedMembers = new(StringComparer.Ordinal);
        // The forward audit (OpenLoraForwardAudit): the serial the hook stamps on every weight
        // it applies, and whether an outermost forward is being audited.
        private long _loraForwardSerial;
        private bool _loraAuditOpen;
        // The tensor-parallel degree asked for at construction, including the native TP of an
        // executor that creates no managed group.
        private readonly int _requestedTpDegree = 1;

        private bool _quantBackendReady;
        private bool _cudaQuantWeightsPrepared;
        private bool _mlxQuantWeightsPrepared;

        protected int _cacheSeqLen;
        protected int _maxContextLength;

        /// <summary>This model's placement (D04: model-instance scope, fixed at load): its degrees and the GPUs each rank and
        /// stage uses. Taken from what <see cref="Create(string, BackendType, ModelPlacementOptions, ITensorParallelGroup, string, DiffusionLoadOptions, TensorSharp.Runtime.Speculative.SpeculationOptions)"/>
        /// resolved, never read from the environment after construction.</summary>
        public ModelPlacementOptions Placement { get; }

        /// <summary>What this diffusion model was loaded with besides its weights and placement (D04: model-instance scope, fixed
        /// at load): its companions, LoRA plug-ins and request defaults, as the host resolved them
        /// (<see cref="Create(string, BackendType, ModelPlacementOptions, ITensorParallelGroup, string, DiffusionLoadOptions, TensorSharp.Runtime.Speculative.SpeculationOptions)"/>)
        /// or, for a model constructed without them, as the environment said when it was constructed. Null for a family that
        /// takes none.</summary>
        public DiffusionLoadOptions DiffusionOptions { get; protected init; }

        /// <summary>The resolved load plan this model was made under (D07), or null for a model constructed without
        /// <see cref="Create(string, BackendType, ModelPlacementOptions, ITensorParallelGroup, string, DiffusionLoadOptions, TensorSharp.Runtime.Speculative.SpeculationOptions)"/>.</summary>
        public ResolvedLoadPlan LoadPlan { get; private set; }

        /// <summary>The placement <see cref="Create(string, BackendType, ModelPlacementOptions, ITensorParallelGroup, string, DiffusionLoadOptions, TensorSharp.Runtime.Speculative.SpeculationOptions)"/>
        /// is constructing a model with (its factory's constructor takes it as its snapshot).</summary>
        [ThreadStatic] private static ModelPlacementOptions t_creatingPlacement;

        /// <summary>This model's MoE CPU-offload policy, taken from the process default when the model is constructed (D04:
        /// model-instance scope). Weight residency, expert placement and FFN dispatch read it; a later change of the default
        /// (<see cref="MoeCpuOffloadConfig"/>) applies to the next load only.</summary>
        public MoeCpuOffloadPolicy MoeOffload { get; } = MoeCpuOffloadConfig.Current;
        protected float[] _logitsBuffer;

        /// <summary>
        /// Storage dtype for the per-layer K/V cache tensors. Captured at model
        /// construction time from <see cref="KvCacheDtypeConfig.Current"/> (the user's
        /// explicit choice, or F32) so the rest of the per-model code (cache
        /// allocation, write-on-decode, attention reads, native-layer-decode bindings)
        /// can specialize without repeatedly polling the global config. The
        /// model-aligned default and the block-quantized downgrade below change this
        /// field only, never the process-wide request.
        /// </summary>
        protected KvCacheDtype _kvCacheDtype = KvCacheDtypeConfig.Current;

        /// <summary>How this model's FP4 (NVFP4 and MXFP4) products quantize their prompt rows' activations: captured at
        /// construction from <see cref="Nvfp4PromptActivationsConfig.Current"/> (<c>--nvfp4-prompt-activations</c>).</summary>
        public Nvfp4PromptActivations Nvfp4PromptActivations { get; } = Nvfp4PromptActivationsConfig.Current;

        /// <summary>Whether this family's forward on a GGML backend applies <see cref="Nvfp4PromptActivations"/> to all of
        /// its FP4 (NVFP4 and MXFP4) products: the shared decoder runtime's graphs and per-op products do, and on ggml_cuda its
        /// decode rows and verify windows take 8-bit activations whatever the option says
        /// (StandardDecoderModel.DecodeRowsTakeQ8Fp4Activations); a family with a native forward of its own keeps ggml's
        /// default activations there. Direct CUDA applies it to every family's NVFP4 products (CudaAllocator).</summary>
        protected virtual bool AppliesNvfp4PromptActivationsOnGgml => false;

        /// <summary>The GGML per-op FP4 (NVFP4 and MXFP4) products ask for 8-bit activations (<see cref="Nvfp4PromptActivations"/>,
        /// where this family applies it).</summary>
        private protected bool Q8Fp4ActivationsOnGgml
            => Nvfp4PromptActivations == Nvfp4PromptActivations.Q8 && AppliesNvfp4PromptActivationsOnGgml;

        /// <summary>A CUDA allocator this model computes on runs its NVFP4 prompt products with the model's activations.</summary>
        private protected void ApplyNvfp4PromptActivations(IAllocator allocator)
        {
            if (allocator is CudaAllocator cuda) cuda.Nvfp4PromptActivations = Nvfp4PromptActivations;
        }

        /// <summary>One line at load when <c>--nvfp4-prompt-activations q8</c> is set: where it takes effect for this model.</summary>
        private void ReportNvfp4PromptActivations(BackendType backend)
        {
            if (Nvfp4PromptActivations != Nvfp4PromptActivations.Q8) return;
            string effect = backend switch
            {
                BackendType.Cuda => "applied by the direct CUDA NVFP4 products on GPUs with FP4 tensor cores (CC 12.x); " +
                    "elsewhere they use 8-bit activations already",
                BackendType.GgmlCuda when AppliesNvfp4PromptActivationsOnGgml => "applied by ggml-cuda's NVFP4 and MXFP4 products " +
                    "on GPUs with FP4 tensor cores (CC 12.x); elsewhere they use 8-bit activations already",
                BackendType.GgmlCuda => "no effect: this family's ggml_cuda forward keeps ggml's default FP4 activations",
                _ => "no effect: this backend has no 4-bit activation route, its NVFP4 products use 8-bit activations already",
            };
            Console.WriteLine($"{Nvfp4PromptActivationsConfig.OptionName} q8: {effect}.");
        }

        /// <summary>Whether this family's prompts follow <c>--prompt-products</c> (<see cref="PromptProductsConfig"/>): the shared decoder runtime's
        /// graphs do.</summary>
        protected virtual bool AppliesPromptProducts => false;

        /// <summary>One line at load when <c>--prompt-products</c> is given: where it takes effect for this model.</summary>
        private void ReportPromptProducts(BackendType backend)
        {
            if (PromptProductsConfig.Current is not { } chosen) return;
            string effect = backend switch
            {
                BackendType.GgmlMetal when !AppliesPromptProducts => "no effect: this family's prompts do not run on the shared decoder runtime",
                BackendType.GgmlMetal when chosen == PromptProducts.Int8 => "prompts round the rows of their quantized products to 8 bits on an M5-class GPU; elsewhere they run as stored",
                BackendType.GgmlMetal => "prompts keep the rows of their quantized products in floating point",
                BackendType.GgmlCuda or BackendType.GgmlCpu => "no effect: this backend rounds the rows of quantized products to 8 bits by itself",
                _ => "no effect on this backend",
            };
            Console.WriteLine($"{PromptProductsConfig.Flag} {PromptProductsConfig.Name(chosen)}: {effect}.");
        }

        /// <summary>
        /// Pick a model-aligned default KV-cache dtype based on the dominant
        /// weight quantization tier seen in <paramref name="quantWeights"/>
        /// (<see cref="KvCacheDtypeConfig.ModelAlignedDefault"/>). Callable from
        /// inside a model constructor (after LoadWeights, before InitKVCache) so
        /// each model picks its own default without forcing the CLI front-end to
        /// inspect every GGUF file. Honors any explicit user choice (env var or
        /// <c>--kv-cache-dtype</c> flag) - we only step in when the user has left
        /// the dtype unset.
        /// </summary>
        protected void ApplyModelAlignedKvCacheDefault(IDictionary<string, QuantizedWeight> quantWeights)
        {
            RefuseUnsupportedBlockQuantizedKvCache();
            if (KvCacheDtypeConfig.IsExplicitlySet) return;

            int dominant = 0; // GGML_TYPE_F32
            if (quantWeights != null && quantWeights.Count > 0)
            {
                Dictionary<int, long> typeBytes = new Dictionary<int, long>();
                foreach (var qw in quantWeights.Values)
                {
                    if (qw == null) continue;
                    if (!typeBytes.TryGetValue(qw.GgmlType, out long bytes)) bytes = 0;
                    typeBytes[qw.GgmlType] = bytes + qw.RawBytes;
                }
                long bestBytes = 0;
                foreach (var kv in typeBytes)
                {
                    if (kv.Value > bestBytes) { bestBytes = kv.Value; dominant = kv.Key; }
                }
            }

            RaiseToModelAlignedKvCacheDefault(dominant);
        }

        /// <summary>Resolve the default before a whole-layer stage filters out
        /// other nodes' weights. Mixed-precision stages must use the same cache
        /// precision as the complete model, including a stage containing only F32.</summary>
        protected void ApplyModelAlignedKvCacheDefaultFromMetadata()
        {
            RefuseUnsupportedBlockQuantizedKvCache();
            if (KvCacheDtypeConfig.IsExplicitlySet) return;
            var typeBytes = new Dictionary<int, long>();
            foreach (var info in _gguf.Tensors.Values)
            {
                if (!IsQuantizedLinearWeight(info)) continue;
                int type = (int)info.Type;
                typeBytes.TryGetValue(type, out long bytes);
                typeBytes[type] = checked(bytes + _gguf.GetTensorByteCount(info));
            }
            int dominant = 0;
            long bestBytes = 0;
            foreach (var entry in typeBytes)
                if (entry.Value > bestBytes) { bestBytes = entry.Value; dominant = entry.Key; }
            RaiseToModelAlignedKvCacheDefault(dominant);
        }

        /// <summary>
        /// Apply <see cref="KvCacheDtypeConfig.ModelAlignedDefault"/> to THIS model only
        /// (the caller has checked that the user chose no dtype). It is raised from F32
        /// to F16 and never lowered, exactly as the old process-wide default behaved for
        /// the first model of a process, so a first load is unchanged; the difference is
        /// that the next model starts again from the user's request instead of from
        /// whatever an earlier model chose.
        /// </summary>
        private void RaiseToModelAlignedKvCacheDefault(int dominantGgmlType)
        {
            if (KvCacheDtypeConfig.ModelAlignedDefault(dominantGgmlType) == KvCacheDtype.F16
                && _kvCacheDtype == KvCacheDtype.F32)
                _kvCacheDtype = KvCacheDtype.F16;
        }

        /// <summary>
        /// Whether every path this architecture can take can READ a
        /// block-quantized (Q8_0 / Q4_0) K/V cache.
        ///
        /// A block-quantized cache is only ever readable by kernels that know the
        /// block layout. An architecture whose fused kernels decline the type AND
        /// whose managed fallback walks the cache as a flat float buffer cannot
        /// honour <c>--kv-cache-dtype q8_0</c> on any path, and must say so here:
        /// otherwise the request survives model construction and dies much later
        /// as an unhandled "Requires a Float32 tensor" deep inside the first
        /// forward pass - which, because kernel warm-up is the first forward,
        /// means the process aborts before it has generated a single token.
        /// Default true; override to false for a family that cannot.
        /// </summary>
        protected virtual bool SupportsBlockQuantizedKvCache => true;

        /// <summary>
        /// Why this model keeps an F16 cache where <paramref name="requested"/> (q8_0 or q4_0) was asked for, as the end of a
        /// sentence that starts with the model's type name, or null where it takes that type. Default: every block type is
        /// refused where <see cref="SupportsBlockQuantizedKvCache"/> is false. A family that reads one block type but not the
        /// other, or one only on some backends, answers per type.
        /// </summary>
        protected virtual string BlockQuantizedKvCacheRefusal(KvCacheDtype requested)
            => SupportsBlockQuantizedKvCache
                ? null
                : $"cannot read a {requested.ToShortString()} K/V cache on any of its attention paths";

        /// <summary>
        /// Downgrade an explicitly requested block-quantized KV cache to F16 on
        /// architectures that cannot read one (see
        /// <see cref="SupportsBlockQuantizedKvCache"/>), with a message on stderr
        /// naming the substitution. F16 is the right substitute rather than F32:
        /// it is what <see cref="KvCacheDtypeConfig.ModelAlignedDefault"/>
        /// would have chosen for any quantized model, so the operator gets the
        /// cache the model would have used anyway instead of an abort. Only this
        /// model's cache changes: the operator's request stays in
        /// <see cref="KvCacheDtypeConfig"/> for the next model, which may read it.
        /// </summary>
        private void RefuseUnsupportedBlockQuantizedKvCache()
        {
            KvCacheDtype requested = _kvCacheDtype;
            if (requested != KvCacheDtype.Q8_0 && requested != KvCacheDtype.Q4_0) return;
            if (BlockQuantizedKvCacheRefusal(requested) is not { } reason) return;

            Console.Error.WriteLine($"[kv-cache] {GetType().Name} {reason}; using f16 instead.");
            _kvCacheDtype = KvCacheDtype.F16;
        }

        /// <summary>
        /// MLX keeps the K/V cache as MLX arrays, which have no block-quantized type, and
        /// MLX has no fused attention over a quantized cache (mlx-lm's materialises the
        /// whole score matrix), so an explicit q8_0 / q4_0 request - carried over from a
        /// ggml_metal config, say - becomes f16 with a line on stderr instead of an
        /// unhandled "MLX dtype mapping does not support Q8_0" at the first cache write.
        /// The memory the request was after is mostly still there: ggml-metal holds a
        /// host tensor and a Metal mirror of the cache, MLX one device array. Like
        /// <see cref="RefuseUnsupportedBlockQuantizedKvCache"/>, this changes this
        /// model's cache only, not the operator's request.
        /// </summary>
        private void UseFloatKvCacheOnMlx()
        {
            if (_backend != BackendType.Mlx) return;
            KvCacheDtype requested = _kvCacheDtype;
            if (requested != KvCacheDtype.Q8_0 && requested != KvCacheDtype.Q4_0) return;

            Console.Error.WriteLine(
                $"[kv-cache] the MLX backend has no {requested.ToShortString()} K/V cache; using f16 "
                + "(one device copy, where ggml_metal keeps a host tensor and a Metal mirror).");
            _kvCacheDtype = KvCacheDtype.F16;
        }

        public KvCacheDtype KvCacheDtype => _kvCacheDtype;

        public int MaxContextLength => _maxContextLength;
        public int CacheSeqLen => _cacheSeqLen;

        /// <summary>Prefill-length hint (see <see cref="IModelArchitecture.PrepareForPrefill"/>).
        /// Default no-op; models with a grow-on-demand KV cache override to pre-size it.</summary>
        public virtual void PrepareForPrefill(int requiredContextTokens) { }

        /// <summary>Next-chunk hint (see <see cref="IModelArchitecture.PrepareNextPrefillChunk"/>). Default no-op.</summary>
        public virtual void PrepareNextPrefillChunk(int[] tokens, int startPos) { }

        /// <summary>
        /// Release what only makes the NEXT request faster: the host memory pool's
        /// unused blocks here, and whatever a model parks for reuse in its override.
        /// The engine calls this between steps when the host reports memory pressure,
        /// so no forward is in flight. Never touches a live cache.
        /// </summary>
        public virtual void TrimIdleMemory()
        {
            long released = _ggmlContext?.ReleasePooledMemory() ?? 0;
            if (released > 0)
                Console.WriteLine($"[memory] released {released / (1024 * 1024)} MB of pooled host buffers to the system");
        }

        // Timing
        protected long _linearTicks;
        protected long _attnTicks;
        protected long _normTicks;
        protected long _embTicks, _lmHeadTicks, _logitsCopyTicks;
        protected int _forwardCount;
        protected Stopwatch _forwardSw = new Stopwatch();

        /// <summary>
        /// Number of GPUs this model spreads its LAYERS across (1 = single GPU).
        ///
        /// This is llama.cpp's <c>--split-mode layer</c>, not tensor parallelism:
        /// each GPU owns a contiguous run of whole layers, nothing is sharded and
        /// no collective is ever issued - only the residual crosses a device
        /// boundary, and it does so through host memory. It is a CAPACITY feature
        /// (measured on 2xA100 with llama.cpp: +10% prefill, +0.5% decode when the
        /// model already fits on one GPU), so the win is running a model, context
        /// or resident-weight set that one GPU cannot hold.
        /// </summary>
        protected int LayerSplitDegree { get; }

        /// <summary>
        /// Whether this model runs a multi-node pipeline whose nodes differ (stage counts, tensor-parallel stages,
        /// capacities): its plan follows the nodes' agreed <see cref="ILayerSplitGroup.Topology"/>, each node's layers
        /// in proportion to its capacity. Other models refuse nodes of different shapes and split evenly. Read by the
        /// constructor: an override returns a constant.
        /// </summary>
        protected virtual bool RunsMixedNodeShapes => false;

        protected ModelBase(string ggufPath, BackendType backend, int tpDegree = 1,
            ITensorParallelGroup tpGroup = null, int layerSplitDegree = 1, bool openGguf = true)
            : this(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree, openGguf, null) { }

        private protected ModelBase(string ggufPath, BackendType backend, int tpDegree,
            ITensorParallelGroup tpGroup, int layerSplitDegree, bool openGguf, GgufFile mappedCheckpoint)
        {
            if (tpDegree < 1) throw new ArgumentOutOfRangeException(nameof(tpDegree));
            if (layerSplitDegree < 1) throw new ArgumentOutOfRangeException(nameof(layerSplitDegree));
            LayerSplitGroup = tpGroup as ILayerSplitGroup;
            if (LayerSplitGroup != null)
            {
                layerSplitDegree = LayerSplitGroup.LocalStages;
                // Nodes of different shapes, or tensor-parallel stages, need a model that plans and runs them
                // (the shared decoder runtime); a family with its own pipeline assumes every node is alike.
                if (!RunsMixedNodeShapes && (LayerSplitGroup.StageTensorParallel > 1 || LayerSplitGroup.Topology?.HasUniformShape == false))
                    throw new NotSupportedException(
                        $"{GetType().Name} runs a multi-node --layer-split only when every node runs the same number of " +
                        "single-GPU stages: give every node the same --layer-split and no --tp.");
            }
            if ((layerSplitDegree > 1 || LayerSplitGroup != null) &&
                (tpDegree > 1 || (tpGroup != null && LayerSplitGroup == null)))
                throw new ArgumentException("--layer-split and --tp select different execution modes and cannot be combined.");
            LayerSplitDegree = layerSplitDegree;
            _requestedTpDegree = tpDegree;
            // The model's placement snapshot (D04): what ModelBase.Create resolved (the host's flags, else the environment),
            // with the degrees this constructor was given. A model constructed directly reads the environment once, here.
            Placement = (t_creatingPlacement ?? ModelPlacementOptions.EnvironmentDevices()) with
            {
                TpDegree = tpDegree,
                LayerSplitDegree = layerSplitDegree,
            };
            _backend = backend;
            UseFloatKvCacheOnMlx();
            // The pure-C# CPU backend and the direct-CUDA backend never touch GGML: every load-time
            // dequant/row-size goes through the managed implementation (bit-exact vs native, verified).
            // On cuda it costs nothing measurable (A40, without libGgmlOps: Qwen3.5-9B Q8_0 loads in 3.60 s
            // against 3.55 s, Qwen3.6-35B-A3B 5.5 s against 6.5 s). The GGML backends keep native dequant
            // (their runtime quant ops go through GgmlBasicOps anyway). One model/backend at a time.
            NativeDequant.PreferManaged = backend is BackendType.Cpu or BackendType.Cuda;
            ExecutionPlan = new BackendExecutionPlan(backend);
            MultimodalInjector = new ModelMultimodalInjector(this);

            if (tpGroup != null && LayerSplitGroup == null)
                _tpGroup = tpGroup;

            // The backend resources come from the backend's provider as a session (D05: the model no longer builds
            // allocators, GGML contexts or device groups): a fresh one, or a reference to the session the caller created this
            // model on (a second model on the same devices), which its last owner retires.
            BackendSession session = t_creatingSession?.Retain() ?? Backends.BackendSessions.Create(new BackendSessionRequest(
                backend, tpDegree, LayerSplitDegree, _tpGroup, LayerSplitGroup, Placement, CpuRetainedBytes));
            if (session.Backend != backend)
            {
                session.Release();
                throw new ArgumentException($"A {backend} model cannot run on a {session.Backend} backend session.", nameof(backend));
            }
            TensorSharp.Runtime.StartupTimeline.Lap("backend session (device context)");
            _backendSession = session;
            // A group this model was handed (a host-built local group, a multi-node group) is retired with the session, by its
            // last owner: two models on one session each disposed it when they were, so the first one tore the communicator,
            // the rank allocators and the dispatch state down under the second. A group the provider made is already the
            // session's.
            if (tpGroup != null && OwnsTensorParallelGroup) session.OwnGroup(tpGroup);
            _allocator = session.Allocator;
            _ggmlContext = session.NativeContext as GgmlContext;
            _ownsGgmlContext = session.OwnsNativeContext;
            if (LayerSplitGroup == null) _tpGroup = session.TensorParallelGroup ?? _tpGroup;
            Console.WriteLine($"Backend: {backend}");
            if (IsGgmlBackend)
            {
                Console.WriteLine($"Native: {GgmlBasicOps.GgmlRevision()}");
                EnterLiveGgmlModels();
            }
            ApplyNvfp4PromptActivations(_allocator);
            if (backend == BackendType.Cuda && DistributedControlGroup is { } cudaGroup)
                for (int r = 1; r < cudaGroup.Degree; r++)
                    ApplyNvfp4PromptActivations(cudaGroup.GetAllocator(r));
            ReportNvfp4PromptActivations(backend);
            ReportPromptProducts(backend);

            // Tell the kernels about the whole cluster, not just this process.
            // Expert parallelism is sharded by the GLOBAL degree, so a kernel
            // that sized its expert stack from the local one declared more
            // experts than it had bytes bound for and let the router address the
            // difference. Harmless to set on a single node: it publishes the
            // local degree and offset 0, which is what the kernels assume anyway.
            if (backend is BackendType.GgmlCuda or BackendType.GgmlVulkan
                        or BackendType.GgmlCpu or BackendType.GgmlMetal)
            {
                // Published unconditionally, including the (0, 0) reset for a
                // non-TP model: the value is process-global and sticky, so a
                // plain model loaded after a tensor-parallel one would inherit
                // the old degree and take the plan-mode branch it must not.
                GgmlBasicOps.TensorParallelSetGlobalGeometry(
                    _tpGroup?.GlobalDegree ?? 0, _tpGroup?.GlobalRankOffset ?? 0);
            }

            if (openGguf)
            {
                _gguf = mappedCheckpoint ?? new GgufFile(ggufPath);
                // llama.cpp's merged projections ([attn_qkv | attn_gate], [ssm_beta | ssm_alpha], [hc_*_down | hc_*_inject])
                // load as their parts, views of the merged rows: the families read the separate tensors.
                _gguf.SplitMergedProjections();
            }
            else
                _externalModelFilePaths = Array.AsReadOnly(new[] { System.IO.Path.GetFullPath(ggufPath) });
            TensorSharp.Runtime.StartupTimeline.Lap("model file mapped");
        }

        /// <summary>
        /// Build the GGML context, spanning several GPUs when tensor parallelism
        /// is requested. Device ordinals are 0..degree-1 by default; set
        /// TENSORSHARP_TP_DEVICES (e.g. "0,2") to pick specific GPUs, which is how
        /// you avoid a display-attached or otherwise busy card.
        /// </summary>
        internal static GgmlContext CreateGgmlContext(GgmlBackendType backendType, int tpDegree,
            bool enableCollectives = true, ModelPlacementOptions placement = null)
        {
            if (tpDegree <= 1)
                return new GgmlContext(new[] { 0 }, backendType);

            int[] devices = (placement ?? ModelPlacementOptions.FromEnvironment()).DeviceIds(tpDegree, enableCollectives);
            // More devices than the process sees: refused before any device context is made (exit 2, one line). It had left
            // the load through an unhandled exception (a stack trace and abort, exit 134): DeepSeek V4.1 Flash's preset with
            // --tp 4 on one visible A40.
            RefuseDevicesPastTheVisible(enableCollectives ? "--tp" : "--layer-split", tpDegree, devices,
                GgmlBasicOps.GetGpuDeviceCount(backendType), backendType == GgmlBackendType.Vulkan ? "ggml_vulkan" : "ggml_cuda",
                backendType == GgmlBackendType.Vulkan ? "GGML_VK_VISIBLE_DEVICES" : "CUDA_VISIBLE_DEVICES",
                enableCollectives ? ModelPlacementOptions.TpDevicesVariable : ModelPlacementOptions.LayerSplitDevicesVariable);
            return new GgmlContext(devices, backendType, enableCollectives);
        }

        /// <summary>The device ordinals of <paramref name="tpDegree"/> ranks from <paramref name="variable"/> in the
        /// environment (a static entry point a host calls before any model exists); a model reads its own
        /// <see cref="Placement"/>.</summary>
        internal static int[] ParseDeviceIds(int tpDegree, string variable)
            => ModelPlacementOptions.ParseDeviceIds(tpDegree, Environment.GetEnvironmentVariable(variable), variable);

        internal static ITensorParallelGroup CreateGgmlTpGroup(GgmlContext context)
            => context.Degree > 1 ? new GgmlTensorParallelGroup(context) : null;

        internal static GgmlContext FindGgmlContext(ITensorParallelGroup group)
        {
            if (group is INestedTensorParallelGroup nested)
                group = nested.LocalGroup;
            return group switch
            {
                GgmlTensorParallelGroup tensorGroup => tensorGroup.Context,
                GgmlLayerSplitDevices layerDevices => layerDevices.Context,
                _ => null,
            };
        }

        /// <summary>
        /// Build the GGML multi-GPU group that a distributed (multi-node) run
        /// wraps. The cross-node layer needs the on-node group up front, before a
        /// model exists, so this is exposed for the CLI and the server to call.
        /// </summary>
        public static GgmlTensorParallelGroup CreateGgmlLocalTpGroup(BackendType backend, int localDegree)
        {
            GgmlBackendType ggmlType = backend switch
            {
                BackendType.GgmlCuda => GgmlBackendType.Cuda,
                BackendType.GgmlVulkan => GgmlBackendType.Vulkan,
                _ => throw new ArgumentException($"{backend} is not a multi-device GGML backend.", nameof(backend)),
            };
            return new GgmlTensorParallelGroup(CreateGgmlContext(ggmlType, Math.Max(1, localDegree)));
        }

        /// <summary>
        /// The on-node group a distributed <c>--layer-split</c> wraps, for <paramref name="backend"/>: per-rank ggml
        /// backends on ggml_cuda / ggml_vulkan, and on <c>--backend cuda</c> a group that carries only the GPU count
        /// (<see cref="DirectCudaLayerSplitDevices"/>): the direct-CUDA engine creates its own device contexts.
        /// Which architectures run distributed stages on which backend is the descriptor's decision
        /// (<see cref="ValidateDistributedLayerSplit(string, BackendType)"/>), checked before this is called.
        /// </summary>
        public static ITensorParallelGroup CreateLocalLayerSplitGroup(BackendType backend, int localDegree)
            => backend == BackendType.Cuda
                ? new DirectCudaLayerSplitDevices(Math.Max(1, localDegree))
                : CreateGgmlLocalLayerSplitGroup(backend, localDegree);

        /// <summary>
        /// The on-node group of a distributed <c>--layer-split P</c> node: single-GPU stages as
        /// <see cref="CreateLocalLayerSplitGroup"/>; with <c>--tp T</c>, a tensor-parallel group of all P x T devices,
        /// local stage s on devices [s*T, (s+1)*T), each stage reducing within its own devices.
        /// </summary>
        public static ITensorParallelGroup CreateLocalStageGroup(BackendType backend, int stages, int stageTensorParallel)
        {
            if (stageTensorParallel <= 1) return CreateLocalLayerSplitGroup(backend, stages);
            int devices = checked(Math.Max(1, stages) * stageTensorParallel);
            return backend == BackendType.Cuda ? new Cuda.TensorParallelGroup(devices) : CreateGgmlLocalTpGroup(backend, devices);
        }

        /// <summary>
        /// One local stage's capacity in a multi-node layer plan: the total memory of its devices in whole GiB (this
        /// node's smallest stage), or 0 when the backend cannot say (every node then weighs a stage by its devices).
        /// CUDA devices only: direct CUDA and ggml_cuda name their CUDA ordinal; for direct-CUDA single-GPU stages the
        /// ordinals are TENSORSHARP_LAYER_SPLIT_DEVICES's (no allocator is made just to measure).
        /// </summary>
        public static long MeasureStageCapacity(ITensorParallelGroup localGroup, BackendType backend, int stageTensorParallel)
        {
            ArgumentNullException.ThrowIfNull(localGroup);
            if (backend is not (BackendType.Cuda or BackendType.GgmlCuda)) return 0;
            int stages = localGroup.Degree / Math.Max(1, stageTensorParallel);
            long smallest = long.MaxValue;
            try
            {
                for (int s = 0; s < stages; s++)
                {
                    long bytes = 0;
                    for (int r = 0; r < stageTensorParallel; r++)
                    {
                        int device = s * stageTensorParallel + r;
                        int ordinal = localGroup is DirectCudaLayerSplitDevices
                            ? ParseDeviceIds(localGroup.Degree, "TENSORSHARP_LAYER_SPLIT_DEVICES")[device]
                            : localGroup.GetAllocator(device) switch
                        {
                            Cuda.CudaAllocator cuda => cuda.DeviceId,
                            GgmlAllocator ggml => ggml.DeviceId,
                            _ => -1,
                        };
                        if (ordinal < 0) return 0;
                        bytes = checked(bytes + Cuda.CudaDevice.GetDevice(ordinal).TotalMemoryBytes);
                    }
                    smallest = Math.Min(smallest, bytes);
                }
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                return 0;   // the device cannot be queried: weigh by device count
            }
            return smallest == long.MaxValue ? 0 : Math.Max(1, smallest >> 30);
        }

        public static GgmlLayerSplitDevices CreateGgmlLocalLayerSplitGroup(BackendType backend, int localDegree)
        {
            var type = backend switch
            {
                BackendType.GgmlCuda => GgmlBackendType.Cuda,
                BackendType.GgmlVulkan => GgmlBackendType.Vulkan,
                // ggml-cpu is one device: a node of one stage (a multi-node pipeline's numerics on any machine: the tests'
                // nodes; the hosts take the GPU backends).
                BackendType.GgmlCpu when localDegree <= 1 => GgmlBackendType.Cpu,
                BackendType.GgmlCpu => throw new NotSupportedException(
                    $"ggml_cpu is one device: a node of a multi-node --layer-split runs one stage there, not {localDegree}."),
                _ => throw new NotSupportedException($"Distributed layer splitting is unavailable on {backend}."),
            };
            return new GgmlLayerSplitDevices(CreateGgmlContext(type, localDegree, enableCollectives: false));
        }

        /// <summary>
        /// True when the model carries per-expert MoE weights. Detected from the
        /// loaded weight names so it works before any model-specific expert
        /// bookkeeping is built.
        /// </summary>
        protected bool HasMoEExpertWeights
        {
            get
            {
                if (_hasMoEExpertWeights.HasValue)
                    return _hasMoEExpertWeights.Value;
                bool found = false;
                foreach (var name in _quantWeights.Keys)
                {
                    if (name.Contains("_exps", StringComparison.Ordinal)) { found = true; break; }
                }
                if (!found)
                {
                    foreach (var name in _tpQuantWeights.Keys)
                    {
                        if (name.Contains("_exps", StringComparison.Ordinal)) { found = true; break; }
                    }
                }
                _hasMoEExpertWeights = found;
                return found;
            }
        }
        private bool? _hasMoEExpertWeights;

        protected bool IsGgmlBackend => ExecutionPlan.UsesGgmlBackend;

        protected void EnsureQuantBackendAvailable()
        {
            if (_quantBackendReady || !IsGgmlBackend)
                return;

            GgmlBackendType backendType = _backend switch
            {
                BackendType.GgmlCpu => GgmlBackendType.Cpu,
                BackendType.GgmlMetal => GgmlBackendType.Metal,
                BackendType.GgmlCuda => GgmlBackendType.Cuda,
                BackendType.GgmlVulkan => GgmlBackendType.Vulkan,
                _ => throw new InvalidOperationException($"No GGML backend is associated with {_backend}."),
            };
            GgmlBasicOps.EnsureBackendAvailable(backendType);

            _quantBackendReady = true;
        }

        /// <summary>
        /// Key prefix of this file's hyperparameters (<c>&lt;prefix&gt;.block_count</c>, ...)
        /// when it differs from <see cref="ModelConfig.Architecture"/>. Null means the two
        /// are the same, which is true of nearly every GGUF. A family served from a
        /// generically labelled file (a Mistral 3 checkpoint converted as
        /// <c>general.architecture = llama</c>) keeps its own protocol id in
        /// <see cref="ModelConfig.Architecture"/>, so chat rendering, output parsing and
        /// capability lookups still select the family, while the hyperparameters are read
        /// under the prefix the converter actually wrote.
        /// </summary>
        protected string MetadataArchitecture { get; set; }

        protected void ParseBaseConfig()
        {
            string arch = MetadataArchitecture ?? Config.Architecture;
            Config.NumLayers = (int)_gguf.GetUint32($"{arch}.block_count");
            Config.HiddenSize = (int)_gguf.GetUint32($"{arch}.embedding_length");
            Config.NumHeads = (int)_gguf.GetUint32($"{arch}.attention.head_count");
            Config.NumKVHeads = (int)_gguf.GetUint32($"{arch}.attention.head_count_kv", (uint)Config.NumHeads);
            Config.Eps = _gguf.GetFloat32($"{arch}.attention.layer_norm_rms_epsilon");
            Config.RopeBase = _gguf.GetFloat32($"{arch}.rope.freq_base");
            Config.RopeScale = _gguf.GetFloat32($"{arch}.rope.scaling.factor", 1f);
            Config.ChatTemplate = _gguf.GetString("tokenizer.chat_template");

            Config.KeyLength = (int)_gguf.GetUint32($"{arch}.attention.key_length", 0);
            Config.ValueLength = (int)_gguf.GetUint32($"{arch}.attention.value_length", 0);
            Config.IntermediateSize = (int)_gguf.GetUint32($"{arch}.feed_forward_length", 0);

            // Sampling parameters the model author shipped in the file. llama.cpp
            // layers these over its own defaults for every field the operator did
            // not pin; TensorSharp read none of them, so a GGUF that says
            // "sample me with top_k=20, top_p=0.95" was ignored.
            Config.RecommendedSampling = RecommendedSampling.FromGgufMetadata(_gguf.Metadata);
        }

        /// <summary>The operator's context length (MAX_CONTEXT, --max-context) is this model's. A decoder a family runs beside its
        /// main one (Sophon-Realtime's talker) has a window of its own, which the option does not name.</summary>
        protected virtual bool TakesConfiguredContext => true;

        protected int ResolveConfiguredContextLength(int fallback = 4096)
        {
            int? explicitOverride = TakesConfiguredContext ? ReadConfiguredContextOverride() : null;

            string architecture = MetadataArchitecture
                ?? Config?.Architecture
                ?? _gguf.GetString("general.architecture")
                ?? string.Empty;
            int modelContextLength = ResolveModelContextLength(
                architecture, _gguf.Metadata, fallback, out string modelSource);

            // Retain what the artifact declares even when the host deliberately
            // serves a smaller window. MaxContextLength is the effective runtime
            // bound; Config.DeclaredContextLength is reporting metadata and must not
            // be used for allocation or prompt budgeting.
            bool declared = modelSource != "fallback"
                && !modelSource.EndsWith(".rope.scaling.original_context_length", StringComparison.Ordinal);
            if (Config != null)
                Config.DeclaredContextLength = declared ? modelContextLength : 0;

            int resolved = explicitOverride ?? modelContextLength;

            if (explicitOverride.HasValue)
                Console.WriteLine(
                    $"Context length: using MAX_CONTEXT={resolved}; model declares "
                    + (declared ? $"{modelSource}={modelContextLength}." : "no full-context metadata."));
            else if (modelSource == "fallback")
                Console.WriteLine($"Context length: metadata missing, falling back to {resolved} tokens.");
            else if (!declared)
                Console.WriteLine($"Context length: GGUF has no full-context metadata; using RoPE baseline {modelSource}={resolved}.");
            else
                Console.WriteLine($"Context length: using GGUF metadata {modelSource}={resolved}.");

            return resolved;
        }

        /// <summary>
        /// Initial direct-CUDA KV allocation used when the GGUF advertises a much
        /// larger context and MAX_CONTEXT was not supplied. Models may raise this
        /// when their cache is compact enough that avoiding an in-request resize is
        /// a better trade than the extra resident memory.
        /// </summary>
        protected virtual int NativeCudaInitialCacheAllocationLength => 2048;

        /// <summary>
        /// Multi-token direct-CUDA startup warmup. Most architectures stay at a
        /// lightweight shape; models with persistent prefill scratch may override.
        /// TS_PREFILL_WARMUP_LEN remains the explicit operator override.
        /// </summary>
        protected virtual int NativeCudaPrefillWarmupLength => 32;

        /// <summary>
        /// Width of one ForwardRefill chunk on the GGML GPU backends, for models
        /// that size it themselves (see Qwen35Model.ResolvePrefillChunkSize).
        /// The startup prefill warmup uses it so the shared reuse-gallocr is grown
        /// to exactly the shape real requests build and no wider. 0 = the model has
        /// no opinion and the architecture default stands.
        /// </summary>
        protected virtual int GgmlPrefillChunkWarmupLength => 0;

        /// <summary>
        /// Additional input tokens a model needs beyond its target prefill rows.
        /// For example, a refill implementation may reserve one final token for
        /// the logits-producing decode pass. Applied after the startup-cost cap;
        /// an explicit TS_PREFILL_WARMUP_LEN receives no model-specific overhead.
        /// </summary>
        protected virtual int NativeCudaPrefillWarmupTokenOverhead => 0;

        /// <summary>
        /// Some direct-CUDA models cache different decode graphs on opposite
        /// sides of an attention launch crossover. Revisit the one-token shape
        /// after a long prefill warmup so startup leaves the short graph captured.
        /// </summary>
        protected virtual bool NativeCudaPrimeShortDecodeGraphAfterPrefill => false;

        protected int ResolveInitialCacheAllocationLength(int requestedContextLength, int gpuDefault = 8192)
        {
            return ResolveInitialCacheAllocationLength(
                _backend,
                requestedContextLength,
                gpuDefault,
                NativeCudaInitialCacheAllocationLength,
                KvCacheBytesPerToken);
        }

        /// <summary>
        /// Device bytes one token of KV cache costs across every attention layer
        /// (K and V together). Lets the initial allocation be capped against free
        /// VRAM instead of a fixed token count. 0 = unknown, which keeps the fixed
        /// default and today's behaviour exactly.
        /// </summary>
        protected virtual long KvCacheBytesPerToken => 0;

        /// <summary>Last reservation this model actually trimmed to, so a clamp is
        /// reported when it changes rather than once per request.</summary>
        private int _loggedReservationClamp;

        /// <summary>
        /// Cap a <see cref="PrepareForPrefill"/> reservation against the device
        /// memory that is actually free right now.
        ///
        /// The reservation is only a hint — the KV cache still grows on demand — so
        /// trimming it costs at most one later grow. Honouring it blind, on the
        /// other hand, sizes a multi-gigabyte buffer from the request's declared
        /// GENERATION budget rather than from anything the machine has:
        /// <c>BatchExecutor.BuildPrefillChunk</c> passes prompt + MaxNewTokens, so a
        /// server started with a large --max-tokens reserves the whole window on the
        /// very first request. On Metal that is fatal rather than merely slow (see
        /// <see cref="GpuMemoryBudget.AppliesToReservations"/>).
        ///
        /// Only ever trims: returns <paramref name="requiredContextTokens"/>
        /// unchanged when the backend has no queryable budget, the model reports no
        /// per-token KV cost, or the reservation already fits.
        /// </summary>
        protected int ResolvePrefillReservationLength(
            int requiredContextTokens, int currentCapacityTokens, int granularity = 256)
        {
            long bytesPerToken = KvCacheBytesPerToken;
            if (bytesPerToken <= 0 || requiredContextTokens <= currentCapacityTokens)
                return requiredContextTokens;
            if (!GpuMemoryBudget.TryGetReservationSpareBytes(_backend, out long spare))
                return requiredContextTokens;

            int fitted = ResolvePrefillReservationLength(
                spare, bytesPerToken, requiredContextTokens, currentCapacityTokens, granularity);
            if (fitted >= requiredContextTokens)
                return requiredContextTokens;

            if (_loggedReservationClamp != fitted)
            {
                _loggedReservationClamp = fitted;
                Console.WriteLine(
                    $"[KV cache] Reserving {fitted} of the {requiredContextTokens} tokens this request " +
                    $"declared: {GibiBytes((long)requiredContextTokens * bytesPerToken)} of KV does not fit " +
                    $"the {GibiBytes(spare)} the {_backend} device has spare. The cache still grows on demand.");
            }
            return fitted;
        }

        /// <summary>The arithmetic of <see cref="ResolvePrefillReservationLength(int, int, int)"/>,
        /// separated from the device query so it can be exercised directly.</summary>
        internal static int ResolvePrefillReservationLength(
            long spareBytes,
            long kvBytesPerToken,
            int requiredContextTokens,
            int currentCapacityTokens,
            int granularity = 256)
        {
            if (kvBytesPerToken <= 0 || requiredContextTokens <= currentCapacityTokens)
                return requiredContextTokens;
            // Half the spare, the same split ResolveInitialCacheAllocationLength
            // uses: the other half has to cover the prefill and decode graph
            // scratch, which is sized separately and is live at the same time.
            return GpuMemoryBudget.FitTokens(
                spareBytes / 2, kvBytesPerToken, requiredContextTokens,
                minTokens: Math.Max(currentCapacityTokens, 1), granularity: granularity);
        }

        private static string GibiBytes(long bytes) => $"{bytes / 1024.0 / 1024.0 / 1024.0:F1} GiB";

        internal static int ResolveInitialCacheAllocationLength(
            BackendType backend,
            int requestedContextLength,
            int gpuDefault = 8192,
            int nativeCudaDefault = 2048,
            long kvBytesPerToken = 0)
        {
            // GPU backends can be sensitive to allocating a multi-gigabyte KV
            // cache up-front when the model advertises a 256K+ context window. Cap the initial
            // allocation and let the cache grow on demand when actual prompts approach the
            // limit. CPU backends have no such constraint and use the full requested length.
            bool isGpuBackend =
                backend == BackendType.Cuda ||
                backend == BackendType.Mlx ||
                backend == BackendType.GgmlCuda ||
                backend == BackendType.GgmlVulkan ||
                backend == BackendType.GgmlMetal;
            bool hasValidExplicitContext = ReadConfiguredContextOverride().HasValue;

            // An explicit initial size beats both policies below. It exists for the
            // device where memory, not latency, is the limit: the phone sets MAX_CONTEXT
            // as the ceiling it can afford and this as what to commit before a request
            // says what it needs, because every cache the engine keeps (the primary,
            // each retained conversation, each parked holder) is paid at this size in
            // host memory and again in its device mirror, whether a token was ever
            // written to it or not. The cache still grows on demand and a request still
            // reserves prompt + generation budget up front (PrepareForPrefill).
            int initialOverride = Runtime.Scheduling.ExecutionOptions.FromEnvironment().KvInitialTokens;
            if (initialOverride > 0)
                return Math.Max(1, Math.Min(requestedContextLength, initialOverride));

            if (isGpuBackend && !hasValidExplicitContext)
            {
                // Direct GPU backends benefit from a smaller initial KV allocation so
                // huge advertised contexts (for example 262k) do not reserve the entire
                // GPU budget before the dynamic CPU/KV cache compressor activates.
                // The cache grows on demand for longer sessions; users with persistent
                // long contexts can override via MAX_CONTEXT to allocate the full window
                // up-front.
                int effectiveDefault = backend switch
                {
                    BackendType.Mlx => Math.Min(gpuDefault, 2048),
                    BackendType.Cuda => Math.Min(gpuDefault, Math.Max(1, nativeCudaDefault)),
                    // GgmlMetal: cap the up-front KV allocation too. On Apple
                    // Silicon the GPU working set is small (e.g. ~19 GB) and a
                    // big model (gpt-oss 20B Q8_0 ≈ 12 GB) plus a full 8192-token
                    // KV cache (≈6.4 GB) sits right at the limit. Once memory is
                    // that tight the OS continually purges wired buffers, so the
                    // residency-set keep-alive thread must constantly re-request
                    // residency for every buffer — holding the device residency
                    // lock that every per-op buffer alloc/free contends on, which
                    // collapses long-context decode to seconds/token (GPU idle).
                    // A smaller initial allocation (the cache still grows on
                    // demand) keeps headroom so residency stays cheap.
                    BackendType.GgmlMetal => Math.Min(gpuDefault, 2048),
                    _ => gpuDefault,
                };
                // Same reasoning as the GgmlMetal cap above, for the same reason —
                // it is just that on WDDM the driver pages the excess out to host
                // RAM instead of purging wired buffers. A fixed 8192 is fine on a
                // card with room and ruinous on one where the weights already fill
                // it, so cap it against what is actually free once the model is
                // resident (this runs after weight upload). The cache still grows on
                // demand, and MAX_CONTEXT still reserves the full window up front.
                if (kvBytesPerToken > 0 &&
                    GpuMemoryBudget.TryGetSpareBytes(backend, out long spare))
                {
                    // At most half the spare goes to KV: the rest has to cover the
                    // prefill and decode graph scratch, which is sized separately.
                    effectiveDefault = GpuMemoryBudget.FitTokens(
                        spare / 2, kvBytesPerToken, effectiveDefault, minTokens: 2048, granularity: 1024);
                }
                return Math.Min(requestedContextLength, effectiveDefault);
            }

            return requestedContextLength;
        }

        internal static int ResolvePrefillWarmupInputLength(
            int targetLength,
            int maxContextLength,
            int tokenOverhead,
            bool explicitLength)
        {
            int length = Math.Max(2, targetLength);
            if (maxContextLength > 0)
                length = Math.Min(length, Math.Max(2, maxContextLength / 4));

            if (!explicitLength && tokenOverhead > 0)
            {
                length += tokenOverhead;
                if (maxContextLength > 0)
                    length = Math.Min(length, maxContextLength);
            }
            return length;
        }

        internal static bool UsesLightweightPrefillWarmupByDefault(BackendType backend)
        {
            // Metal is always unified-memory on supported Apple hardware. Unlike
            // CUDA/Vulkan, several Metal model paths cannot use the persistent
            // whole-model prefill graph, so a 2048-token startup pass only creates
            // a large transient working set. On near-capacity models that can pin
            // ggml-metal's residency-set worker in requestResidency while per-op
            // buffer destruction waits on the same lock, making startup appear
            // permanently hung. A 32-token pass still compiles the multi-token
            // kernels without manufacturing long-prompt memory pressure.
            return backend == BackendType.Mlx ||
                   backend == BackendType.Cpu ||
                   backend == BackendType.GgmlMetal;
        }

        internal static int ResolvePrefillWarmupTargetLength(
            BackendType backend,
            bool integratedGpu,
            bool mostlyHostBacked,
            bool moeUnderTp,
            int nativeCudaLength,
            int? explicitLength)
        {
            if (explicitLength is >= 2)
                return explicitLength.Value;

            bool conservative = UsesLightweightPrefillWarmupByDefault(backend)
                || integratedGpu || mostlyHostBacked || moeUnderTp;
            if (conservative)
                return 32;
            return backend == BackendType.Cuda
                ? Math.Max(2, nativeCudaLength)
                : 2048;
        }

        // GgmlVulkan and GgmlMetal follow GgmlCuda here: the fused prefill/decode
        // paths mask or overwrite every cache position they read, so zero-filling
        // 100s of MB of host KV arrays on every request reset is pure waste.
        /// <summary>The most free bytes the pure-C# backend's allocator keeps for the next step (released with the model).</summary>
        internal const long CpuRetainedBytes = 2L << 30;

        protected bool ShouldZeroFillCacheTensors =>
            _backend != BackendType.GgmlCuda && _backend != BackendType.Mlx &&
            _backend != BackendType.GgmlVulkan && _backend != BackendType.GgmlMetal;

        protected void InitializeCacheTensor(Tensor tensor)
        {
            // ALLOCATION-time zero, on every backend that can do it. The fused
            // decode kernels read a flash/attention window padded past the rows any
            // token has written; a masked-off column contributes nothing only if
            // its K row is FINITE, and an Inf in never-written memory plus the
            // -inf mask is NaN - which takes the whole softmax row, then every
            // logit, then argmax, which returns token 0 forever.
            //
            // GgmlCuda used to be excluded here (via ShouldZeroFillCacheTensors)
            // and got recycled, uncleared pool blocks instead. That is the same
            // defect in ten model families at once: every KV grow past the initial
            // capacity, and every freshly-allocated per-request cache, could come
            // up non-finite. The perf argument for skipping the fill belongs to
            // ResetCacheTensor (per REQUEST, potentially multi-GB), not here -
            // this runs once per cache allocation, next to the allocation itself.
            //
            // Mlx stays excluded: its Fill goes through MlxNative.Full, whose
            // behaviour for block-quantized KV dtypes is unverified on this
            // machine, and no Mlx-specific failure of this kind has been observed.
            // A fresh anonymous mapping is zero already; filling it only page-faults every
            // page (~1 GB/s) for the same bytes.
            if (tensor != null && _backend != BackendType.Mlx && !tensor.Storage.TakeAllocationZeroGuarantee())
                Ops.Fill(tensor, 0f);
        }

        /// <param name="keepDeviceCopy">The caller's cache rows past its length are masked out of every read (the shared
        /// decoder runtime's K/V), so GgmlCuda keeps its device copy too, as GgmlVulkan and GgmlMetal always do: dropping it
        /// freed and re-allocated every cache's device memory and uploaded the host bytes again on the next step (LFM3-1.7B at
        /// 8K: 35 buffers and ~100 MB, 13 ms of the next 512-token prompt on an A40).</param>
        /// <param name="zeroFill">False where the caller zeroed the rows it wrote itself (the shared decoder runtime's
        /// caches, which keep their written rows' extent).</param>
        /// <returns>Whether the tensor's device copy stayed: what a cached graph bound to it reads is still there.</returns>
        protected bool ResetCacheTensor(Tensor tensor, bool keepDeviceCopy = false, bool zeroFill = true)
        {
            if (tensor == null)
                return true;

            if (zeroFill && ShouldZeroFillCacheTensors)
                Ops.Fill(tensor, 0f);

            // On GgmlVulkan/Metal keep the resident device copy VALID across
            // logical resets. The host copy was not touched above, so both retain
            // the previous request's bytes; _cacheSeqLen plus the attention mask
            // makes those rows semantically empty until overwritten. Besides
            // avoiding a full KV re-upload, stable Metal bindings let a warmed
            // persistent decode graph survive from startup into the first request.
            bool kept = _backend == BackendType.GgmlVulkan || _backend == BackendType.GgmlMetal
                        || (keepDeviceCopy && _backend == BackendType.GgmlCuda);
            if (!kept)
                InvalidateTensorDeviceCache(tensor);
            return kept;
        }

        // Native loaders use the same predicate as the resolver when deciding
        // whether the operator explicitly opted out of a device-safe default.
        // MAX_CONTEXT, or --max-context, which the hosts publish as MAX_CONTEXT (ContextWindowOption).
        internal static int? ReadConfiguredContextOverride() =>
            int.TryParse(Environment.GetEnvironmentVariable(ContextWindowOption.EnvironmentVariable), out int context) && context > 0
                ? context : null;

        internal static int ResolveConfiguredContextLength(
            string architecture,
            IReadOnlyDictionary<string, object> metadata,
            int fallback,
            int? explicitOverride,
            out string source)
        {
            if (explicitOverride.HasValue && explicitOverride.Value > 0)
            {
                source = "MAX_CONTEXT";
                return explicitOverride.Value;
            }

            return ResolveModelContextLength(architecture, metadata, fallback, out source);
        }

        /// <summary>
        /// Resolve the model artifact's declared context window without applying a
        /// host override. Reporting code uses this value to avoid presenting a
        /// memory-policy limit as if it were the model's own capability.
        /// </summary>
        internal static int ResolveModelContextLength(
            string architecture,
            IReadOnlyDictionary<string, object> metadata,
            int fallback,
            out string source)
        {
            foreach (string key in GetContextLengthMetadataKeys(architecture))
            {
                if (TryGetPositiveInt(metadata, key, out int contextLength))
                {
                    int verified = CorrectKnownCheckpointContextLength(architecture, metadata, contextLength);
                    source = verified == contextLength ? key : key + " (corrected for this checkpoint)";
                    return verified;
                }
            }

            source = "fallback";
            return fallback;
        }

        // Some GGUF exports carry their architecture's 1M default instead of these
        // specific NVIDIA checkpoints' published limits. Do not cap the architecture:
        // e.g. Nemotron 3.5 Lightning legitimately declares and supports 1M.
        private static int CorrectKnownCheckpointContextLength(string architecture,
            IReadOnlyDictionary<string, object> metadata, int contextLength)
        {
            if (contextLength != 1_048_576 || architecture is not ("nemotron_h" or "nemotron_h_moe") ||
                !metadata.TryGetValue("general.name", out object name) || name is not string modelName ||
                !metadata.TryGetValue("general.basename", out object basename) || basename is not string modelBaseName ||
                !TryGetPositiveInt(metadata, $"{architecture}.block_count", out int layers) ||
                !TryGetPositiveInt(metadata, $"{architecture}.embedding_length", out int embedding))
                return contextLength;

            // Specs: nvidia/Nemotron-H-{8B,47B}-Reasoning-128K config.json and
            // nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 config.json (llm_config).
            return (architecture, modelName, modelBaseName, layers, embedding) switch
            {
                ("nemotron_h", "Nemotron H 8B Reasoning 128K", "Nemotron-H", 52, 4096) => 131_072,
                ("nemotron_h", "Nemotron H 47B Reasoning 128K", "Nemotron-H", 98, 8192) => 131_072,
                ("nemotron_h_moe", "Nvidia-Nemotron-3-Nano-Omni-30B-A3B-Reasoning",
                    "Nvidia-Nemotron-3-Nano-Omni-30B-A3B-Reasoning", 52, 2688) => 262_144,
                _ => contextLength,
            };
        }

        private static IEnumerable<string> GetContextLengthMetadataKeys(string architecture)
        {
            if (!string.IsNullOrWhiteSpace(architecture))
            {
                yield return $"{architecture}.context_length";
                yield return $"{architecture}.attention.context_length";
                yield return $"{architecture}.max_position_embeddings";
                yield return $"{architecture}.max_sequence_length";
                yield return $"{architecture}.sequence_length";
                yield return $"{architecture}.seq_length";
                yield return $"{architecture}.n_ctx";
            }

            yield return "context_length";
            yield return "max_position_embeddings";
            yield return "max_sequence_length";
            yield return "sequence_length";
            yield return "seq_length";
            yield return "n_ctx";

            // The pre-scaling RoPE baseline is only a last-resort runtime fallback:
            // it must never shadow an exporter's generic full context field.
            if (!string.IsNullOrWhiteSpace(architecture))
                yield return $"{architecture}.rope.scaling.original_context_length";
        }

        private static bool TryGetPositiveInt(IReadOnlyDictionary<string, object> metadata, string key, out int value)
        {
            value = 0;
            if (metadata == null || string.IsNullOrWhiteSpace(key) || !metadata.TryGetValue(key, out var raw) || raw == null)
                return false;

            try
            {
                switch (raw)
                {
                    case int i when i > 0:
                        value = i;
                        return true;
                    case uint ui when ui > 0 && ui <= int.MaxValue:
                        value = (int)ui;
                        return true;
                    case long l when l > 0 && l <= int.MaxValue:
                        value = (int)l;
                        return true;
                    case ulong ul when ul > 0 && ul <= int.MaxValue:
                        value = (int)ul;
                        return true;
                    case int[] ia when ia.Length > 0 && ia[0] > 0:
                        value = ia[0];
                        return true;
                    case uint[] ua when ua.Length > 0 && ua[0] > 0 && ua[0] <= int.MaxValue:
                        value = (int)ua[0];
                        return true;
                    case long[] la when la.Length > 0 && la[0] > 0 && la[0] <= int.MaxValue:
                        value = (int)la[0];
                        return true;
                    case ulong[] ula when ula.Length > 0 && ula[0] > 0 && ula[0] <= int.MaxValue:
                        value = (int)ula[0];
                        return true;
                    default:
                        value = Convert.ToInt32(raw);
                        return value > 0;
                }
            }
            catch
            {
                value = 0;
                return false;
            }
        }

        /// <summary>
        /// Decide whether the tokenizer should prepend a BOS token when encoding a
        /// prompt with <c>addSpecial=true</c>.
        ///
        /// Normally this mirrors the GGUF's <c>tokenizer.ggml.add_bos_token</c> flag.
        /// However, some GGUF conversions (notably several Gemma 4 builds, e.g.
        /// gemma-4-31B IQ2_M) set <c>add_bos_token=false</c> and instead rely on the
        /// chat template's leading <c>{{ bos_token }}</c> to emit the
        /// beginning-of-sequence marker. TensorSharp always renders <c>bos_token</c> as
        /// an empty string (and its hardcoded chat renderers deliberately omit a literal
        /// BOS to avoid a double BOS when the tokenizer owns it), so for such models the
        /// rendered prompt would otherwise carry NO BOS at all. A Gemma-family model
        /// with a missing BOS degenerates into repetition / off-topic output. When the
        /// template declares a leading BOS but the tokenizer is configured not to add
        /// one, let the tokenizer own it so the prompt still begins with exactly one BOS
        /// (the empty-rendered <c>bos_token</c> guarantees we never double it).
        /// </summary>
        public static bool ResolveAddBosToken(
            bool addBosFromMetadata,
            int bosTokenId,
            string? chatTemplate,
            string? tokenizerModel = null)
        {
            if (addBosFromMetadata)
                return true;
            if (bosTokenId < 0)
                return false;
            // Gemma 4's tokenizer contract requires BOS even when older GGUF
            // conversions recorded add_bos_token=false.  This is independent
            // of whether a particular chat template mentions bos_token.
            if (string.Equals(tokenizerModel, "gemma4", StringComparison.Ordinal))
                return true;
            return !string.IsNullOrEmpty(chatTemplate)
                && chatTemplate.Contains("bos_token", StringComparison.Ordinal);
        }

        // llama.cpp's vocabulary loader treats these control-token spellings as
        // end-of-generation even when a GGUF converter only records one of them
        // in tokenizer.ggml.eos_token_id.  Qwen3.5 is a concrete example: its
        // metadata names <|im_end|>, while <|endoftext|> is also a valid EOG.
        private static readonly HashSet<string> TextualEogTokens = new(StringComparer.Ordinal)
        {
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<|return|>",
            "<|call|>",
            "<|flush|>",
            "<|calls|>",
            "<|endoftext|>",
            "</s>",
            "<|eom_id|>",
            "<EOT>",
            "_<EOT>",
            "[EOT]",
            "[EOS]",
            "<|end_of_text|>",
            "<end_of_utterance>",
            "<eos>",
            "<turn|>",
            "<|tool_response>",
            // llama.cpp treats the FIM padding/repository/separator controls as
            // EOG too. Qwen 3.5-family vocabularies carry the Qwen spellings
            // even though their GGUFs only declare <|im_end|> as eos_token_id.
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
            "<｜end▁of▁sentence｜>",
            // MiniMax-M2/M3 end of turn (llama-vocab.cpp, "minimax-m2/m3"); also their
            // tokenizer.ggml.eos_token_id, listed for parity with llama.cpp's table.
            "[e~[",
        };

        /// <summary>
        /// Augment the GGUF EOS list with llama-compatible, text-discovered EOG
        /// controls. Public for tokenizer regression tests.
        /// </summary>
        public static int[] ResolveEogTokenIds(
            IReadOnlyList<string> vocabTokens,
            int eosId,
            IEnumerable<int>? extraEosIds = null,
            int? declaredEotId = null,
            int? declaredEomId = null)
        {
            var ids = new HashSet<int>();
            if (eosId >= 0 && eosId < vocabTokens.Count)
                ids.Add(eosId);
            if (extraEosIds != null)
            {
                foreach (int id in extraEosIds)
                    if (id >= 0 && id < vocabTokens.Count)
                        ids.Add(id);
            }
            if (declaredEotId is int eotId && eotId >= 0 && eotId < vocabTokens.Count)
                ids.Add(eotId);
            // llama.cpp also folds tokenizer.ggml.eom_token_id (end of message) into the
            // EOG set. GLM-5.x declares <|observation|> there: the turn ends after a tool
            // call, and without it the model writes the tool result itself.
            if (declaredEomId is int eomId && eomId >= 0 && eomId < vocabTokens.Count)
                ids.Add(eomId);

            for (int id = 0; id < vocabTokens.Count; id++)
            {
                if (TextualEogTokens.Contains(vocabTokens[id]))
                    ids.Add(id);
            }

            // Match llama.cpp's tokenizer-specific EOG workarounds. Harmony
            // and Solar use <|end|> as a structural marker rather than a stop;
            // Gemma4/PaddleOCR similarly use </s> as ordinary vocabulary when
            // the tool-response control token is present.
            int endId = -1;
            int slashSId = -1;
            bool hasReturn = false;
            bool hasCall = false;
            bool hasFlush = false;
            bool hasToolResponse = false;
            foreach (int id in ids)
            {
                switch (vocabTokens[id])
                {
                    case "<|return|>": hasReturn = true; break;
                    case "<|call|>":
                    case "<|calls|>": hasCall = true; break;
                    case "<|flush|>": hasFlush = true; break;
                    case "<|end|>": endId = id; break;
                    case "<|tool_response>": hasToolResponse = true; break;
                    case "</s>": slashSId = id; break;
                }
            }
            if (endId >= 0 && ((hasReturn && hasCall) || (hasCall && hasFlush)))
                ids.Remove(endId);
            if (slashSId >= 0 && hasToolResponse)
                ids.Remove(slashSId);

            var result = new int[ids.Count];
            ids.CopyTo(result);
            Array.Sort(result);
            return result;
        }

        protected void ParseTokenizer()
        {
            Tokenizer = CreateTokenizerFromGguf(_gguf);
            Config.VocabSize = Tokenizer.VocabSize;
        }

        internal static bool UsesSentencePieceTokenizer(string tokenizerModel)
        {
            return string.Equals(tokenizerModel, "llama", StringComparison.Ordinal)
                || string.Equals(tokenizerModel, "t5", StringComparison.Ordinal);
        }

        /// <summary>
        /// Build the tokenizer declared by a GGUF without loading model weights.
        /// Kept internal so tokenizer-oracle tests exercise the exact production
        /// dispatch instead of duplicating the metadata branching.
        /// </summary>
        /// <summary>
        /// Build just the tokenizer described by a GGUF's metadata, without
        /// loading any weights. Useful for vocabulary-only work such as
        /// compiling a grammar's token masks.
        /// </summary>
        public static ITokenizer CreateTokenizerFromGguf(GgufFile gguf)
        {
            if (gguf == null)
                throw new ArgumentNullException(nameof(gguf));

            var vocabTokens = gguf.GetStringArray("tokenizer.ggml.tokens");

            // A GGUF with no tokenizer vocabulary is a pipeline COMPONENT — the
            // MiniMax-H3 towers ship with zero KV metadata, for example — not a chat
            // model. Loading one via --model used to die on an unhandled null
            // reference deep in EOG resolution; say what is actually wrong instead.
            if (vocabTokens == null || vocabTokens.Length == 0)
            {
                throw new InvalidOperationException(
                    "this GGUF carries no tokenizer vocabulary (tokenizer.ggml.tokens), so it cannot be " +
                    "served as a chat model. Component GGUFs — a pipeline's encoder or tower — are loaded " +
                    "by the pipeline that owns them, not via --model.");
            }

            var tokenTypes = gguf.GetInt32Array("tokenizer.ggml.token_type");
            int bosId = (int)gguf.GetUint32("tokenizer.ggml.bos_token_id");
            int eosId = (int)gguf.GetUint32("tokenizer.ggml.eos_token_id");
            bool addBosMetadata = gguf.GetBool("tokenizer.ggml.add_bos_token", false);
            bool addEos = gguf.GetBool("tokenizer.ggml.add_eos_token", false);
            string tokenizerModel = gguf.GetString("tokenizer.ggml.model", "gpt2");

            bool addBos = ResolveAddBosToken(
                addBosMetadata,
                bosId,
                gguf.GetString("tokenizer.chat_template"),
                tokenizerModel);
            // The V4.1 reference renderer emits BOS itself. Its published GGUF
            // correctly disables automatic insertion, although the inherited V4
            // Jinja template contains bos_token and triggers the generic override.
            if (gguf.GetString("general.architecture") == "deepseek41")
                addBos = false;
            // MiniMax-M3's template opens every prompt with `]~!b[]~b]system` itself. It
            // defines its own `bos_token` variable, which tripped the generic override
            // above and duplicated `]~b]` in front of every prompt; the GGUF carries no
            // add_bos_token key and llama.cpp adds none.
            if (gguf.GetString("general.architecture") == "minimax-m3")
                addBos = false;
            if (addBos && !addBosMetadata)
            {
                Console.WriteLine(
                    "  Tokenizer: add_bos_token=false but the model requires BOS; " +
                    "enabling BOS so the prompt starts with exactly one BOS.");
            }

            var extraEos = gguf.GetInt32Array("tokenizer.ggml.eos_token_ids");
            int? declaredEotId = gguf.Metadata.ContainsKey("tokenizer.ggml.eot_token_id")
                ? (int)gguf.GetUint32("tokenizer.ggml.eot_token_id")
                : null;
            int? declaredEomId = gguf.Metadata.ContainsKey("tokenizer.ggml.eom_token_id")
                ? (int)gguf.GetUint32("tokenizer.ggml.eom_token_id")
                : null;
            var eosIds = new List<int>(ResolveEogTokenIds(
                vocabTokens, eosId, extraEos, declaredEotId, declaredEomId));

            // llama.cpp folds the declared end-of-turn control into the EOG set
            // for EVERY tokenizer type (llama_vocab::impl::load inserts
            // special_eot_id into special_eog_ids). This used to run only on the
            // SentencePiece branch, so a BPE model whose turn ends on a token
            // other than tokenizer.ggml.eos_token_id never stopped: Muse-Glimmer
            // declares eos_token_id = <|end_of_text|> but ends every assistant
            // turn with <|eot|> (tokenizer.ggml.eot_token_id = 200008), so it ran
            // past its answer and re-answered until max_tokens.
            bool isSentencePiece = UsesSentencePieceTokenizer(tokenizerModel);

            if (isSentencePiece)
            {
                var scores = gguf.GetFloatArray("tokenizer.ggml.scores");
                return new SentencePieceTokenizer(vocabTokens, tokenTypes, scores,
                    bosId, eosIds.ToArray(), addBos, addEos);
            }

            var merges = gguf.GetStringArray("tokenizer.ggml.merges");
            if (merges == null)
                throw new System.IO.InvalidDataException(
                    "GGUF tokenizer metadata is incomplete: tokenizer.ggml.model=" + tokenizerModel +
                    " is a BPE vocabulary but the file carries no tokenizer.ggml.merges array. " +
                    "Re-convert the checkpoint (or, for a synthetic fixture, add an empty merges array).");
            // tokenizer.ggml.model=gemma4 is an SPM-style BPE vocabulary,
            // not a unigram SentencePiece vocabulary.  It does not need a
            // tokenizer.ggml.pre entry: the model name selects its raw
            // UTF-8/newline-only pre-tokenizer in llama.cpp.
            string preType = tokenizerModel == "gemma4"
                ? "gemma4"
                : gguf.GetString("tokenizer.ggml.pre", null);
            // The HF normalizer, recorded by the converter (MiniMax-M2/M3: NFC). llama.cpp
            // applies it before pre-tokenization.
            bool normalizeNfc = gguf.GetBool("tokenizer.ggml.normalizer.nfc", false);
            return new BpeTokenizer(vocabTokens, tokenTypes, merges,
                bosId, eosIds.ToArray(), addBos, addEos, preType, normalizeNfc);
        }

        protected virtual bool IsQuantizedLinearWeight(GgufTensorInfo info)
        {
            return ExecutionPlan.ShouldStoreWeightQuantized(info);
        }

        internal static bool ShouldStoreWeightQuantized(BackendType backend, GgufTensorInfo info)
        {
            if (info.Type == GgmlTensorType.F32)
                return false;

            if (backend == BackendType.Cuda && !CanStoreDirectCudaCompressedWeight(info.Type))
                return false;

            if (backend == BackendType.Cpu && !ManagedQuantizedOps.SupportsCpuQuantizedStorage(info.Type))
                return false;

            // NVFP4 matrices load as F16 there (LoadNvfp4AsF16), which MLX stores as it is.
            if (backend == BackendType.Mlx && !MlxQuantizedOps.SupportsQuantizedType(info.Type)
                && !(info.Type == GgmlTensorType.NVFP4 && info.Shape.Length == 2))
                return false;

            if (info.Shape.Length == 2)
                return true;

            return info.Shape.Length == 3 && info.Name.Contains("_exps.");
        }

        private static bool CanStoreDirectCudaCompressedWeight(GgmlTensorType type)
        {
            return type switch
            {
                GgmlTensorType.F16 or
                GgmlTensorType.BF16 or
                GgmlTensorType.Q4_0 or
                GgmlTensorType.Q4_1 or
                GgmlTensorType.Q5_0 or
                GgmlTensorType.Q5_1 or
                GgmlTensorType.Q8_0 or
                GgmlTensorType.Q8_1 or
                GgmlTensorType.Q2_K or
                GgmlTensorType.Q3_K or
                GgmlTensorType.Q4_K or
                GgmlTensorType.Q5_K or
                GgmlTensorType.Q6_K or
                GgmlTensorType.Q8_K or
                GgmlTensorType.IQ2_XXS or
                GgmlTensorType.IQ2_XS or
                GgmlTensorType.IQ3_XXS or
                GgmlTensorType.IQ1_S or
                GgmlTensorType.IQ4_NL or
                GgmlTensorType.IQ3_S or
                GgmlTensorType.IQ2_S or
                GgmlTensorType.IQ4_XS or
                GgmlTensorType.IQ1_M or
                GgmlTensorType.TQ1_0 or
                GgmlTensorType.TQ2_0 or
                GgmlTensorType.MXFP4 or
                GgmlTensorType.NVFP4 or
                // ISTA-DASLab's Qwen3.8 Flash Next experts (CudaQuantizedOps.SupportsQuantizedType, the MoE dp4a and grouped
                // kernels): without it --backend cuda widened the checkpoint's ~60 GB of Q2_0 to F32 at load.
                GgmlTensorType.Q2_0 => true,
                _ => false,
            };
        }

        /// <summary>
        /// Whether quantized weights for this backend can be backed directly by the GGUF file
        /// via memory mapping instead of being copied into freshly-allocated host buffers.
        ///
        /// On Apple Silicon (Metal, integrated GPU, unified memory) and on the GGML CPU backend
        /// the on-disk layout matches what the kernels consume verbatim, so we can skip the
        /// per-tensor copy and let the OS page in / out of the file as needed. This roughly
        /// halves the resident set for large quantized models (e.g. ~10 GB GGUF files no longer
        /// need a second 10 GB native heap copy).
        ///
        /// On discrete CUDA GPUs the kernels still want device-local memory, but the original
        /// host pointer is needed once at preload time so the device copy is performed via
        /// <see cref="PrepareCudaQuantizedWeightsForInference"/> from the file-backed view.
        /// </summary>
        /// <summary>
        /// Whether load-time fusion may allocate a NEW buffer when the sources it
        /// wants to join are not already adjacent in the mapping.
        ///
        /// Every quantized tensor is normally a zero-cost view into the GGUF mmap, and
        /// mapped file pages cost a Darwin process no physical footprint at all. A fused
        /// tensor that has to be COPIED is the opposite: fresh anonymous memory, charged
        /// in full against the iOS jetsam limit, duplicating bytes that are already
        /// mapped. GGUF writers emit tensors in alphabetical order within a block, so
        /// the pairs worth fusing are almost never adjacent -- attn_output sits between
        /// attn_norm and attn_q, attn_q_norm between attn_q and attn_v, ffn_norm between
        /// ffn_gate and ffn_up -- and the copy is taken nearly every time.
        ///
        /// Measured at load, all weights otherwise 100% file-backed:
        ///   Qwen3.5-9B  Q8_0    356 MB QKV + 1290 MB recurrent packs = 1.53 GiB
        ///   gemma-4-E4B Q8_0    409 MB QKV +  2339 MB gate/up        = 2.56 GiB
        ///   gpt-oss-20b Q8_0    376 MB QKV +  6768 MB expert gate/up = 6.65 GiB
        /// llama.cpp's figure for all three is zero: it never synthesizes a weight
        /// tensor the file does not already contain, issuing separate matmuls instead
        /// and recovering most of the difference at the scheduler level, where ggml's
        /// Metal backend reorders independent nodes into one concurrent encoder.
        ///
        /// So the copy is a speed-for-memory trade, and the right answer differs by
        /// platform. A desktop with tens of gigabytes should keep taking it. A phone
        /// should not: TensorAgent running Qwen3.5 9B on a 12 GB iPhone was killed by
        /// jetsam, and 1.53 GiB of this is duplicate. Every fusion site already has a
        /// separate-weights path (SeparateQkv in the fused decode kernels,
        /// SupportsSplitGateUpFfn for the FFN, the four source weights for the
        /// recurrent pack), so declining costs correctness nothing.
        ///
        /// TS_WEIGHT_FUSION_COPIES=1 forces the copies back on, =0 forces them off.
        /// </summary>
        /// <remarks>
        /// Read per call rather than cached in a static initializer. It is consulted a
        /// few dozen times per model LOAD and never during inference, so the cost is
        /// nil -- and caching it made the policy untestable in-process: a test cannot
        /// load the same model both ways when the first load freezes the answer for
        /// the life of the runner.
        /// </remarks>
        protected static bool AllowWeightFusionCopies => ResolveAllowWeightFusionCopies();

        private static bool ResolveAllowWeightFusionCopies()
        {
            string env = Environment.GetEnvironmentVariable("TS_WEIGHT_FUSION_COPIES");
            if (!string.IsNullOrWhiteSpace(env))
            {
                if (env == "0" || env.Equals("false", StringComparison.OrdinalIgnoreCase))
                    return false;
                if (env == "1" || env.Equals("true", StringComparison.OrdinalIgnoreCase))
                    return true;
            }

            // iOS/iPadOS only. Mac Catalyst and the simulator run on a desktop-sized
            // memory budget, and macOS is not jetsam-limited the way a phone is.
            return !OperatingSystem.IsIOS() || OperatingSystem.IsMacCatalyst();
        }

        protected bool CanUseFileMappedQuantizedWeights
            => _backend == BackendType.GgmlCuda
            || _backend == BackendType.GgmlVulkan
            || _backend == BackendType.Cuda
            || _backend == BackendType.Mlx
            || _backend == BackendType.GgmlMetal
            || _backend == BackendType.GgmlCpu
            // The pure-C# backend was the only one missing here, so it alone
            // copied every quantized tensor into fresh anonymous memory at load.
            // ManagedQuantizedOps reads a weight through a raw pointer and never
            // writes to it, exactly as the GgmlCpu path does, so the file-backed
            // view is safe and saves both the copy and the duplicate resident set
            // (measured on GLM-5.3-Flash UD-Q2_K_XL: ~101 GB of copying avoided).
            || _backend == BackendType.Cpu;


        protected Tensor CreateFloatTensor(float[] data, params long[] sizes)
        {
            var tensor = new Tensor(_allocator, DType.Float32, sizes);
            tensor.SetElementsAsFloat(data);
            return tensor;
        }

        protected Tensor CreateIntTensor(int[] data, params long[] sizes)
        {
            var tensor = new Tensor(_allocator, DType.Int32, sizes);
            tensor.SetElementsAsInt(data);
            return tensor;
        }

        /// <summary>
        /// Create an int tensor on a specific GPU. Use this (with the consuming
        /// tensor's allocator) for anything read by a per-rank TP kernel — e.g.
        /// RoPE position tensors — so a rank-r kernel doesn't read a GPU-0 tensor
        /// across GPUs (illegal access without peer / wrong data with peer).
        /// </summary>
        protected static Tensor CreateIntTensorOn(IAllocator allocator, int[] data, params long[] sizes)
        {
            var tensor = new Tensor(allocator, DType.Int32, sizes);
            tensor.SetElementsAsInt(data);
            return tensor;
        }

        protected float[] TensorToFloatArray(Tensor t)
        {
            if (t.IsContiguous())
                return t.GetElementsAsFloat((int)t.ElementCount());
            using var contiguous = Ops.NewContiguous(t);
            return contiguous.GetElementsAsFloat((int)contiguous.ElementCount());
        }

        /// <summary>A prompt's token embeddings are looked up on the host on a discrete GPU's GGML backend too (Metal and the CPU
        /// always do): the step's graph uploads them with its other inputs, where the device lookup was a graph of its own with
        /// a download and a wait before every prompt step. Default: on the device.</summary>
        protected virtual bool EmbedsPromptRowsOnHost => false;

        protected Tensor Embedding(int[] tokens) => EmbeddingInto(tokens, null);

        /// <summary><see cref="Embedding(int[])"/> into <paramref name="into"/> ([tokens, hidden] F32, written whole) where the
        /// rows are gathered on a GGML backend (a caller's reused buffer: returned, and the caller marks it written); else a new
        /// tensor, as without one.</summary>
        protected unsafe Tensor EmbeddingInto(int[] tokens, Tensor into)
        {
            int dim = Config.HiddenSize;
            if (into != null && (into.DimensionCount != 2 || into.ElementType != DType.Float32 || into.Sizes[0] != tokens.Length
                || into.Sizes[1] != dim || !into.IsContiguous()))
                throw new ArgumentException("The embedding's buffer must be [tokens, hidden] F32 and contiguous.", nameof(into));

            if (_quantWeights.TryGetValue("token_embd.weight", out var qw))
            {
                if (IsGgmlBackend)
                {
                    bool canUseGgmlLookup = CanUseGgmlQuantizedGetRows(qw.GgmlType);

                    // A direct host dequant is faster for single-token decode, and it is
                    // also the compatibility path for CUDA quant types whose get_rows
                    // kernel is not implemented upstream, and for a table too large to
                    // be device-resident (DevicePreloadTooLarge). Where the device reads the
                    // host's rows themselves (Metal's shared memory, the CPU), a prompt's rows
                    // too: the device lookup was a graph of its own and a wait before the
                    // step's graph (LFM3-1.7B pp128 on Metal +1.4%).
                    bool hostRows = tokens.Length == 1 || _backend is BackendType.GgmlMetal or BackendType.GgmlCpu || EmbedsPromptRowsOnHost;
                    if ((hostRows || !canUseGgmlLookup || qw.DevicePreloadTooLarge) && qw.HasHostData)
                    {
                        var result = into ?? new Tensor(_allocator, DType.Float32, tokens.Length, dim);
                        PopulateQuantizedRows(result, qw, tokens, freshResult: into == null && EmbedsPromptRowsOnHost && tokens.Length > 1
                            && _backend is BackendType.GgmlCuda or BackendType.GgmlVulkan);
                        return result;
                    }

                    if (!canUseGgmlLookup)
                        throw new InvalidOperationException($"CUDA get_rows does not support GGML tensor type {(GgmlTensorType)qw.GgmlType}, and no host copy is available for CPU fallback.");

                    var resultMulti = into ?? new Tensor(_allocator, DType.Float32, tokens.Length, dim);
                    using var idxTensor = CreateIntTensor(tokens, tokens.Length);
                    GgmlBasicOps.GetRowsQuant(resultMulti, qw.CacheKey, qw.GgmlType, qw.Ne0, qw.Ne1, qw.RawBytes, idxTensor);
                    return resultMulti;
                }

                return EmbeddingManagedQuantized(tokens, qw);
            }

            var embWeight = _weights["token_embd.weight"];

            if (embWeight.IsContiguous())
            {
                var result = new Tensor(_allocator, DType.Float32, tokens.Length, dim);
                float* embPtr = GetFloatPtrForRead(embWeight);
                float* dstPtr = GetFloatPtrForOverwrite(result);
                long rowBytes = dim * sizeof(float);
                for (int i = 0; i < tokens.Length; i++)
                    Buffer.MemoryCopy(embPtr + (long)tokens[i] * dim, dstPtr + (long)i * dim, rowBytes, rowBytes);
                return result;
            }

            using var indices = CreateIntTensor(tokens, tokens.Length);
            return Ops.IndexSelect(null, embWeight, indices);
        }

        /// <summary>
        /// Whether this family's projections reach the LoRA hook in <see cref="LinearForward"/>
        /// by weight name on a single device. False here, so every family refuses text LoRA
        /// until it opts in, together with <see cref="TextLoraWeightRefusal"/> naming exactly the
        /// weights it applies a delta to on every forward path (nemotron_h, mistral3 and
        /// hunyuan-dense do).
        /// </summary>
        protected virtual bool SupportsTextLora => false;

        /// <summary>
        /// Null when every forward path of this family runs <paramref name="weightName"/> (a
        /// weight as loaded, after fusion) through <see cref="LinearForward"/>, so a LoRA delta
        /// on it is always applied; otherwise why not. Deny-by-default: a family that opts in
        /// lists its weights, and a weight it does not list is refused.
        /// </summary>
        protected virtual string? TextLoraWeightRefusal(string weightName)
            => "is not run through the LoRA hook by this model";

        /// <summary>The model's own name for an adapter target, for a family that renames
        /// tensors at load. The default keeps the GGUF name.</summary>
        protected virtual string NormalizeTextLoraTarget(string target) => target;

        /// <summary>
        /// For <see cref="TextLoraWeightRefusal"/>: whether <paramref name="weightName"/> is
        /// <c>blk.N.&lt;projection&gt;.weight</c> of a decoder layer (<c>N</c> below
        /// <c>Config.NumLayers</c>, so never a draft or MTP block) with a projection in
        /// <paramref name="projections"/>.
        /// </summary>
        protected bool IsDecoderLayerProjection(string weightName, IReadOnlySet<string> projections)
        {
            if (!weightName.StartsWith("blk.", StringComparison.Ordinal) || !weightName.EndsWith(".weight", StringComparison.Ordinal))
                return false;
            int dot = weightName.IndexOf('.', 4);
            int projectionLength = weightName.Length - dot - 1 - ".weight".Length;
            if (dot < 0 || projectionLength <= 0
                || !int.TryParse(weightName.AsSpan(4, dot - 4), System.Globalization.NumberStyles.None,
                    System.Globalization.CultureInfo.InvariantCulture, out int layer)
                || layer >= (Config?.NumLayers ?? 0))
                return false;
            return projections.Contains(weightName.Substring(dot + 1, projectionLength));
        }

        /// <summary>Why this model cannot apply <paramref name="adapter"/> at all, or null.</summary>
        private string? TextLoraModelRefusal(TextLoraAdapter adapter)
            => DescribeTextLoraModelRefusal(Config?.Architecture ?? GetType().Name, _backend,
                multiDevice: _tpGroup != null || _requestedTpDegree > 1 || LayerSplitGroup != null || LayerSplitDegree > 1
                             || DistributedControlGroup?.NodeCount > 1,
                SupportsTextLora, adapter.Architecture, fileArchitecture: MetadataArchitecture);

        /// <summary>
        /// The model-level text-LoRA decision: refused on more than one device or node (managed
        /// or native tensor parallelism, layer split, distributed), on any backend but cpu,
        /// ggml_cpu, ggml_cuda and cuda, for a family that has not opted in, and for an adapter
        /// converted for another architecture. Null when none applies.
        /// </summary>
        /// <param name="fileArchitecture">The base GGUF's own <c>general.architecture</c> when it
        /// differs from <paramref name="arch"/> (<see cref="MetadataArchitecture"/>). An adapter
        /// with that label fits too, as in llama.cpp, which compares the adapter's label with
        /// the base file's: a Mistral 3 file labelled <c>llama</c>, served as mistral3, takes
        /// the <c>llama</c> adapter a converter writes for it. Only labels are compared, so an
        /// adapter made for another checkpoint with that label is accepted whenever its shapes
        /// match (the per-weight checks refuse only one whose shapes differ), which llama.cpp
        /// does too.</param>
        internal static string? DescribeTextLoraModelRefusal(string arch, BackendType backend, bool multiDevice,
            bool supportsFamily, string? adapterArchitecture, string? fileArchitecture = null)
        {
            if (multiDevice)
                return $"{arch} runs on more than one device or node here (--tp, --layer-split or distributed), " +
                       "where its projections are sharded or split and do not pass through the LoRA hook";
            if (backend is not (BackendType.Cpu or BackendType.GgmlCpu or BackendType.GgmlCuda or BackendType.Cuda))
                return $"text LoRA is not supported on the {backend} backend (supported: cpu, ggml_cpu, ggml_cuda, cuda)";
            if (!supportsFamily)
                return $"{arch} runs its projections in fused or native graphs that do not apply a LoRA delta " +
                       "(text LoRA is supported on nemotron_h, mistral3, hunyuan-dense, qwen3, qwen35 and qwen35moe)";
            if (adapterArchitecture != null && !SameArchitecture(adapterArchitecture, arch)
                && (fileArchitecture == null || !SameArchitecture(adapterArchitecture, fileArchitecture)))
                return $"it was converted for a '{adapterArchitecture}' model, and the loaded model is '{arch}'"
                       + (fileArchitecture != null ? $" (its GGUF is labelled '{fileArchitecture}')" : "");
            return null;

            static bool SameArchitecture(string a, string b)
                => string.Equals(a, b, StringComparison.OrdinalIgnoreCase)
                   || (ModelArchitectureRegistry.TryGet(a, out var da) && ModelArchitectureRegistry.TryGet(b, out var db)
                       && string.Equals(da.Id, db.Id, StringComparison.Ordinal));
        }

        /// <summary>
        /// Record where a fused projection's sources now live, for text LoRA: an adapter names
        /// <c>attn_q/k/v</c> or <c>ffn_gate/up</c> as the GGUF stores them, and its plan finds
        /// their rows in the fused weight. Called by <see cref="OnFusedProjectionCreated"/>.
        /// </summary>
        private void RecordFusedProjection(string fusedName, IReadOnlyList<(string Member, long Rows)> members)
        {
            // A model built without its constructor (some tests) has no table.
            if (_fusedMembers == null)
                return;
            long offset = 0;
            foreach (var (member, rows) in members)
            {
                _fusedMembers[member] = (fusedName, offset, rows);
                offset += rows;
            }
        }

        /// <summary>What a text-LoRA plan reads from this model.</summary>
        private sealed class TextLoraView(ModelBase model) : ITextLoraModelView
        {
            public bool TryGetWeightDims(string weightName, out long inDim, out long outDim)
                => model.TryGetWeightDims(weightName, out inDim, out outDim);

            public bool HasWeight(string weightName)
                => model._quantWeights.ContainsKey(weightName) || model._weights.ContainsKey(weightName);

            public bool TryGetFusedMember(string member, out string fusedName, out long rowOffset, out long rows)
            {
                if (model._fusedMembers.TryGetValue(member, out var at))
                {
                    (fusedName, rowOffset, rows) = at;
                    return true;
                }
                fusedName = null!;
                rowOffset = rows = 0;
                return false;
            }

            public string? WeightRefusal(string weightName) => model.TextLoraWeightRefusal(weightName);

            public string NormalizeTarget(string target) => model.NormalizeTextLoraTarget(target);
        }

        /// <summary>
        /// Where <paramref name="adapter"/> applies on this model (see
        /// <see cref="TextLoraBinding"/>), decided once per adapter and kept until the adapter
        /// is released. Safe from a request thread: a plan not made yet is made between engine
        /// steps, because it reads the weight tables a step may still extend.
        /// </summary>
        public TextLoraBinding PlanTextLora(TextLoraAdapter adapter)
        {
            ArgumentNullException.ThrowIfNull(adapter);
            lock (_loraGate)
            {
                if (_loraBindings.TryGetValue(adapter, out var cached))
                    return cached;
            }
            // Lock order: GpuComputeLock, then _loraGate (as under an engine step).
            GpuLockWaiters.Enter(GpuComputeLock);
            lock (GpuComputeLock)
            {
                GpuLockWaiters.Exit(GpuComputeLock);
                lock (_loraGate)
                {
                    if (_loraBindings.TryGetValue(adapter, out var existing))
                        return existing;
                    var binding = TextLoraBinding.Plan(adapter, TextLoraModelRefusal(adapter), new TextLoraView(this));
                    _loraBindings[adapter] = binding;
                    Console.WriteLine("  " + binding.DescribePlan(Config?.Architecture ?? GetType().Name));
                    return binding;
                }
            }
        }

        /// <inheritdoc/>
        public bool TryBindAdapter(IRequestAdapter adapter, out string? error)
        {
            if (adapter is not TextLoraAdapter lora)
            {
                error = $"{adapter?.Id ?? "(null)"} is not a text LoRA adapter.";
                return false;
            }
            TextLoraBinding binding = PlanTextLora(lora);
            if (!binding.IsApplicable)
            {
                error = binding.RefusalMessage;
                return false;
            }
            lock (_loraGate)
                binding.Materialize((data, rows, cols) => CreateFloatTensor(data, rows, cols));
            error = null;
            return true;
        }

        /// <inheritdoc/>
        public void SelectStepAdapter(IRequestAdapter? adapter)
        {
            if (adapter == null)
            {
                _stepLora = null;
                return;
            }
            TextLoraBinding? binding = null;
            lock (_loraGate)
            {
                if (adapter is TextLoraAdapter lora)
                    _loraBindings.TryGetValue(lora, out binding);
            }
            if (binding == null || !binding.IsMaterialized)
                throw new InvalidOperationException($"LoRA adapter {adapter.Id} is not bound to this model.");
            _stepLora = binding;
        }

        /// <inheritdoc/>
        public IRequestAdapter? StepAdapter => _stepLora?.Adapter;

        /// <inheritdoc/>
        public IReadOnlyCollection<IRequestAdapter> BoundAdapters
        {
            get
            {
                lock (_loraGate)
                    return _loraBindings.Keys.ToArray();
            }
        }

        /// <inheritdoc/>
        public void ReleaseAdapter(IRequestAdapter adapter)
        {
            if (adapter is not TextLoraAdapter lora)
                return;
            if (ReferenceEquals(_stepLora?.Adapter, lora))
                throw new InvalidOperationException($"LoRA adapter {lora.Id} is selected for the running step.");
            TextLoraBinding? binding;
            lock (_loraGate)
            {
                if (!_loraBindings.Remove(lora, out binding))
                    return;
            }
            OnStepLoraReleased(LoraKey(binding));
            binding.Dispose();
        }

        /// <summary>Release every adapter binding (model dispose).</summary>
        private void ReleaseAllAdapters()
        {
            // A model built without its constructor (some tests) has no gate and no bindings.
            if (_loraGate == null)
                return;
            _stepLora = null;
            TextLoraBinding[] bindings;
            lock (_loraGate)
            {
                bindings = _loraBindings.Values.ToArray();
                _loraBindings.Clear();
            }
            foreach (var binding in bindings)
                binding.Dispose();
        }

        /// <summary>
        /// The <c>[out, in]</c> shape of a base-model linear weight, or false (with dims 0)
        /// when the name is not present in either weight dictionary, or names a weight that is
        /// not 2-D (norms and biases load 1-D).
        /// </summary>
        private bool TryGetWeightDims(string weightName, out long inDim, out long outDim)
        {
            if (_quantWeights.TryGetValue(weightName, out var qw))
            {
                inDim = qw.Ne0;
                outDim = qw.Ne1;
                return true;
            }
            if (_weights.TryGetValue(weightName, out var w) && w.Sizes.Length == 2)
            {
                inDim = w.Sizes[1];
                outDim = w.Sizes[0];
                return true;
            }
            inDim = outDim = 0;
            return false;
        }

        /// <summary>
        /// True only while the current engine step runs with a LoRA adapter selected
        /// (<see cref="SelectStepAdapter"/>), never merely because adapters are loaded or bound.
        /// Fused fast paths that bypass <see cref="LinearForward"/> check this one predicate and
        /// fall back to the LoRA-aware path, so base requests keep every fast path.
        /// </summary>
        protected bool IsLoraActiveForStep => _stepLora != null;

        /// <summary>
        /// Start auditing one forward that runs with an adapter selected, so a path that
        /// bypassed the hook (and left some planned weight without its delta) fails the forward
        /// instead of returning partly adapted output. Returns true when this call opened the
        /// audit: false without an adapter (the whole cost for base traffic) and for a forward
        /// nested in an audited one. The caller pairs a true with
        /// <see cref="CloseLoraForwardAudit"/> in a <c>finally</c>, after
        /// <see cref="VerifyLoraForwardAudit"/> on success. <c>Forward</c> and
        /// <c>ForwardRefill</c> audit themselves; a family that applies text LoRA audits its
        /// other entry points (<c>ForwardBatch</c>) the same way.
        /// </summary>
        protected bool OpenLoraForwardAudit()
        {
            if (_stepLora == null || _loraAuditOpen)
                return false;
            _loraAuditOpen = true;
            _loraForwardSerial++;
            return true;
        }

        /// <summary>Throw <see cref="TextLoraNotAppliedException"/> when the audited forward did
        /// not apply the adapter to every planned weight (<c>output.weight</c> only when it
        /// <paramref name="producedLogits"/>).</summary>
        protected void VerifyLoraForwardAudit(bool producedLogits)
        {
            var binding = _stepLora;
            string? missed = binding?.FindUnapplied(_loraForwardSerial, producedLogits);
            if (missed != null)
                throw new TextLoraNotAppliedException(
                    $"LoRA adapter '{binding!.Adapter.Name}' was not applied to {missed} in this forward: a path that " +
                    "bypasses the LoRA hook ran. The request fails rather than return partly adapted output.");
        }

        /// <summary><see cref="VerifyLoraForwardAudit(bool)"/> for a batched forward: it produced
        /// logits when any sequence got them.</summary>
        protected void VerifyLoraForwardAudit(IReadOnlyList<float[]> logits)
        {
            bool produced = false;
            for (int i = 0; logits != null && i < logits.Count && !produced; i++)
                produced = logits[i] != null;
            VerifyLoraForwardAudit(produced);
        }

        /// <summary>End the audit <see cref="OpenLoraForwardAudit"/> opened.</summary>
        protected void CloseLoraForwardAudit() => _loraAuditOpen = false;

        /// <summary>
        /// The step's adapter's factors of <paramref name="weightName"/> (A [rank, in], B [out, rank]), stamped for the forward
        /// audit as applied, for a family whose graphs add the delta in their products (StandardDecoderModel's
        /// AppliesTextLoraInGraphs); false without a selected adapter or when it leaves the weight alone.
        /// </summary>
        private protected bool TryTakeLoraFactors(string weightName, out (Tensor A, Tensor B) factors)
        {
            factors = default;
            return _stepLora != null && _stepLora.TryApplyFactors(weightName, _loraForwardSerial, out factors);
        }

        /// <summary>
        /// Whether the step's adapter adapts <paramref name="weightName"/>, without stamping it for the audit: a graph region
        /// whose kernel reads the weight itself (and would leave the delta out) is then not opened.
        /// </summary>
        private protected bool StepLoraAdapts(string weightName)
            => _stepLora != null && _stepLora.TryGetFactors(weightName, out _);

        /// <summary>The step's adapter as a key suffix of the steps a model keeps and runs again without a trace (empty for
        /// base): a kept step binds its adapter's factors, so another adapter's steps, or base ones, never run it.</summary>
        private protected string StepLoraKey => _stepLora == null ? string.Empty : LoraKey(_stepLora);

        private static string LoraKey(TextLoraBinding binding)
            => "|lora" + binding.Serial.ToString(System.Globalization.CultureInfo.InvariantCulture);

        /// <summary>The weights the current forward's trace applied (null for base), for a step kept from it: each later run
        /// of that step without a trace stamps them for the forward audit (<see cref="RestampStepLora"/>).</summary>
        private protected int[] StepLoraStamps() => _stepLora?.StampedIn(_loraForwardSerial);

        /// <summary>Stamp the weights a kept step applies (<see cref="StepLoraStamps"/>) as applied by the current forward,
        /// which ran that step without a trace.</summary>
        private protected void RestampStepLora(int[] stamps)
        {
            if (_stepLora != null && stamps != null)
                _stepLora.Restamp(stamps, _loraForwardSerial);
        }

        /// <summary>A binding is about to be released (engine thread, between steps): drop what was kept for its steps, keyed
        /// by <paramref name="key"/> (<see cref="StepLoraKey"/>).</summary>
        private protected virtual void OnStepLoraReleased(string key)
        {
        }

        /// <summary>
        /// Add the selected adapter's <c>x @ A^T @ B^T</c> correction to <paramref name="result"/>
        /// (the base projection <c>x @ W^T</c> plus, when applicable, a sidecar scale).
        /// </summary>
        private void ApplyLoraDelta(Tensor result, Tensor input, (Tensor A, Tensor B) lora)
        {
            long seqLen = input.Sizes[0];
            int rank = (int)lora.A.Sizes[0];

            // h = x @ A^T  -> [seq, rank]
            var h = new Tensor(_allocator, DType.Float32, seqLen, rank);
            using (Tensor at = lora.A.Transpose())
                Ops.Addmm(h, 0f, h, 1f, input, at);
            // result += 1.0 * (h @ B^T)  -> [seq, out]
            using (Tensor bt = lora.B.Transpose())
                Ops.Addmm(result, 1f, result, 1f, h, bt);
            h.Dispose();
            InvalidateTensorDeviceCache(result);
        }

        /// <summary>
        /// The LoRA hook, keyed by weight name: when the step's adapter adapts
        /// <paramref name="weightName"/>, add its delta for <paramref name="input"/> to
        /// <paramref name="result"/> (the base projection, sidecar scale already applied) and
        /// stamp the weight for the forward audit. <see cref="LinearForward"/> calls it; a family
        /// with its own linear entry point (one that writes into a preallocated result) calls it
        /// the same way. One null check without a selected adapter.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        protected bool TryApplyLoraDelta(Tensor result, Tensor input, string weightName)
        {
            if (_stepLora == null || !_stepLora.TryApplyFactors(weightName, _loraForwardSerial, out var lora))
                return false;
            ApplyLoraDelta(result, input, lora);
            return true;
        }

        protected Tensor LinearForward(Tensor input, string weightName)
        {
            long t0 = Stopwatch.GetTimestamp();

            Tensor result;
            if (_quantWeights.TryGetValue(weightName, out var qw))
            {
                int seqLen = (int)input.Sizes[0];
                int outDim = (int)qw.Ne1;
                result = new Tensor(_allocator, DType.Float32, seqLen, outDim);
                if (IsGgmlBackend)
                    GgmlBasicOps.AddmmQuant(result, input, qw.CacheKey, qw.GgmlType, qw.Ne0, qw.Ne1, qw.RawBytes, Q8Fp4ActivationsOnGgml);
                else
                    AddmmQuantManaged(result, input, qw);
                // NVFP4 scale2 sidecar ("<base>.scale"): the true weight is
                // (quantized blocks) x Scale, so the projection output is scaled
                // here, once, for every consumer that runs through the generic
                // linear path (the DFlash drafter's NVFP4 weights included).
                if (qw.Scale != 1.0f)
                    Ops.Mul(result, result, qw.Scale);
            }
            else if (_weights.TryGetValue(weightName, out var w))
            {
                int outDimF32 = (int)w.Sizes[0];
                int seqLenF32 = (int)input.Sizes[0];
                result = new Tensor(_allocator, DType.Float32, seqLenF32, outDimF32);
                if (!TryGgmlF32LinearResident(result, input, w))
                {
                    using var wT = w.Transpose();
                    Ops.Addmm(result, 0, result, 1.0f, input, wT);
                }
            }
            else
            {
                return null;
            }

            // Apply the step's LoRA delta on top of the base projection (and stamp it for the
            // forward audit). The fused FFN paths skip LinearForward entirely, so they are gated
            // off while an adapter is selected (IsLoraActiveForStep: TryFusedDenseSwiGLUFFNInto,
            // TryFusedDenseFFNProject).
            TryApplyLoraDelta(result, input, weightName);

            _linearTicks += Stopwatch.GetTimestamp() - t0;
            return result;
        }

        /// <summary>
        /// GGML linear against an F32 weight, routed through the quantized entry
        /// point so the weight goes through the per-rank cacheable-buffer cache
        /// and becomes DEVICE-RESIDENT.
        ///
        /// The generic <see cref="Ops.Addmm"/> path has no weight cache: it
        /// re-binds and re-uploads the whole weight on every call. For a matmul
        /// that runs once per layer per token — an MoE router, say — that is the
        /// dominant cost of the layer, not the arithmetic. Measured on
        /// Qwen3.5-35B-A3B under --tp 2: the 40 F32 routers were 12.8 s of a
        /// 20.2 s decode, ~4 ms each to push 2 MB over PCIe for a
        /// [1,2048]x[2048,256] product.
        ///
        /// Requires a row-contiguous 2D weight, which is the GGUF layout
        /// ([outDim][inDim] row-major == ggml ne0=inDim, ne1=outDim). Returns
        /// false for anything else so the caller keeps the generic path.
        /// </summary>
        private static readonly bool GgmlF32ResidentLinearEnabled =
            !string.Equals(Environment.GetEnvironmentVariable("TS_GGML_F32_RESIDENT"), "0", StringComparison.Ordinal);

        // Once per process: the resident path failing means every F32 linear falls
        // back the same way, and this runs once per layer per token.
        private static int _f32ResidentFallbackWarned;

        private static void WarnGgmlF32ResidentFallback(Exception ex)
        {
            if (Interlocked.Exchange(ref _f32ResidentFallbackWarned, 1) != 0)
                return;
            Console.Error.WriteLine(
                $"WARNING: device-resident GGML F32 linear rejected ({ex.Message}); using the generic " +
                "Addmm path instead, which re-uploads the weight on every call and can dominate decode " +
                "time. Reported once.");
        }

        protected unsafe bool TryGgmlF32LinearResident(Tensor result, Tensor input, Tensor w)
        {
            if (!GgmlF32ResidentLinearEnabled)
                return false;
            if (!IsGgmlBackend || w == null || w.DimensionCount != 2 || !w.IsContiguous()
                || w.ElementType != DType.Float32 || input.ElementType != DType.Float32)
                return false;

            long inDim = w.Sizes[1];
            long outDim = w.Sizes[0];
            if (input.DimensionCount != 2 || input.Sizes[1] != inDim)
                return false;

            IntPtr data = (IntPtr)GetFloatPtr(w);
            if (data == IntPtr.Zero)
                return false;

            try
            {
                GgmlBasicOps.AddmmQuant(result, input, data,
                    0 /* GGML_TYPE_F32 */, inDim, outDim, inDim * outDim * sizeof(float));
                return true;
            }
            catch (NotSupportedException ex)
            {
                WarnGgmlF32ResidentFallback(ex);
                return false;
            }
            catch (ArgumentException ex)
            {
                WarnGgmlF32ResidentFallback(ex);
                return false;
            }
        }

        private unsafe Tensor EmbeddingManagedQuantized(int[] tokens, QuantizedWeight weight)
        {
            int dim = (int)weight.Ne0;
            if (_backend == BackendType.Cuda)
            {
                var resultCuda = new Tensor(_allocator, DType.Float32, tokens.Length, dim);
                using var indicesCuda = CreateIntTensor(tokens, tokens.Length);
                if (CudaQuantizedOps.TryGetRowsQuantizedToFloat32(
                    resultCuda,
                    weight.EnsureDeviceCacheKey(),
                    weight.Data,
                    weight.GgmlType,
                    weight.Ne0,
                    weight.Ne1,
                    weight.RawBytes,
                    indicesCuda))
                {
                    return resultCuda;
                }

                resultCuda.Dispose();
            }

            if (_backend == BackendType.Mlx)
            {
                var resultMlx = new Tensor(_allocator, DType.Float32, tokens.Length, dim);
                using var indicesMlx = CreateIntTensor(tokens, tokens.Length);
                if (MlxQuantizedOps.TryGetRowsQuantizedToFloat32(
                    resultMlx,
                    weight.EnsureDeviceCacheKey(),
                    weight.Data,
                    weight.GgmlType,
                    weight.Ne0,
                    weight.Ne1,
                    weight.RawBytes,
                    indicesMlx))
                {
                    return resultMlx;
                }

                resultMlx.Dispose();
            }

            if (!weight.HasHostData)
                throw new InvalidOperationException($"Quantized embedding weight type {(GgmlTensorType)weight.GgmlType} is not available on the selected device and its host copy has been released.");

            long rowBytes = NativeDequant.RowSize(weight.GgmlType, weight.Ne0);
            var result = new Tensor(_allocator, DType.Float32, tokens.Length, dim);
            float* dst = GetFloatPtrForOverwrite(result);
            byte* basePtr = (byte*)weight.Data.ToPointer();

            for (int i = 0; i < tokens.Length; i++)
            {
                byte* rowPtr = basePtr + (long)tokens[i] * rowBytes;
                NativeDequant.DequantizeToFloat32Native(
                    weight.GgmlType,
                    (IntPtr)rowPtr,
                    (IntPtr)(dst + (long)i * dim),
                    dim);
            }

            return result;
        }

        // Once per (backend, quant type): a missing device kernel for a quant type
        // affects every layer that uses that type, on every token.
        private static readonly HashSet<(BackendType, int)> _managedQuantFallbackWarned = new();

        private void WarnAddmmQuantManagedFallback(int ggmlType)
        {
            // On the pure-C# CPU backend the managed dequant IS the kernel, not a fallback.
            if (_backend == BackendType.Cpu)
                return;
            lock (_managedQuantFallbackWarned)
            {
                if (!_managedQuantFallbackWarned.Add((_backend, ggmlType)))
                    return;
            }
            Console.Error.WriteLine(
                $"WARNING: the {_backend} backend has no device kernel for quant type " +
                $"{(GgmlTensorType)ggmlType}; every projection of that type runs on the CPU " +
                "managed-dequant path instead, which is much slower. Reported once per backend and type.");
        }

        protected unsafe void AddmmQuantManaged(Tensor result, Tensor input, QuantizedWeight weight)
        {
            if (!input.IsContiguous() || !result.IsContiguous())
                throw new NotSupportedException("Managed quantized matmul requires contiguous input and output tensors.");

            int seqLen = (int)input.Sizes[0];
            int inDim = (int)weight.Ne0;
            int outDim = (int)weight.Ne1;
            if ((int)input.Sizes[1] != inDim)
                throw new ArgumentException($"Input dim {input.Sizes[1]} does not match quantized weight width {inDim}.");

            if (_backend == BackendType.Cuda &&
                CudaQuantizedOps.TryAddmmQuantizedToFloat32(
                    result,
                    input,
                    weight.EnsureDeviceCacheKey(),
                    weight.Data,
                    weight.GgmlType,
                    weight.Ne0,
                    weight.Ne1,
                    weight.RawBytes))
            {
                return;
            }

            if (_backend == BackendType.Mlx &&
                MlxQuantizedOps.TryAddmmQuantizedToFloat32(
                    result,
                    input,
                    weight.EnsureDeviceCacheKey(),
                    weight.Data,
                    weight.GgmlType,
                    weight.Ne0,
                    weight.Ne1,
                    weight.RawBytes))
            {
                return;
            }

            // GGML backends: dispatch to the device. Without this the tensor-
            // parallel path — which reaches this helper for every sharded
            // projection — would drop to the managed dequant loop below and run
            // the whole model on the CPU.
            if (IsGgmlBackend && weight.HasHostData)
            {
                // CacheKey, not Data: the GGML device cache is keyed by it, and
                // after a preload it is an opaque handle rather than the host
                // pointer. Passing Data would miss the resident copy and re-upload
                // the weight on every call.
                GgmlBasicOps.AddmmQuant(result, input, weight.CacheKey, weight.GgmlType, weight.Ne0, weight.Ne1, weight.RawBytes,
                    Q8Fp4ActivationsOnGgml);
                return;
            }

            if (!weight.HasHostData)
                throw new InvalidOperationException($"Quantized linear weight type {(GgmlTensorType)weight.GgmlType} is not available on the selected device and its host copy has been released.");

            WarnAddmmQuantManagedFallback(weight.GgmlType);

            // One managed implementation, in ManagedQuantizedOps: integer dot
            // kernels where the weight type has them, dequant-once + register-
            // blocked float dots otherwise.
            ManagedQuantizedOps.AddmmQuantizedToFloat32(
                weight.GgmlType,
                weight.Data,
                weight.Ne0,
                weight.Ne1,
                GetFloatPtr(input),
                inDim,
                seqLen,
                GetFloatPtr(result),
                outDim);
            InvalidateTensorDeviceCache(result);
        }


        protected Tensor RMSNormOp(Tensor input, string weightName) => RMSNormOp(input, weightName, Config.Eps);

        /// <summary><see cref="RMSNormOp(Tensor, string)"/> with an epsilon of its own (a norm whose epsilon is not the model's,
        /// such as Muse-Glimmer's 1e-8 post norms).</summary>
        protected Tensor RMSNormOp(Tensor input, string weightName, float eps)
        {
            long t0 = Stopwatch.GetTimestamp();
            var alpha = _weights[weightName];

            int rows = (int)input.Sizes[0];
            int dim = (int)(input.ElementCount() / rows);

            Tensor input2d = input.Sizes.Length != 2 ? input.View(rows, dim) : null;
            Tensor src = input2d ?? input;

            Tensor result = Ops.RMSNorm(null, src, alpha, null, eps);

            input2d?.Dispose();
            _normTicks += Stopwatch.GetTimestamp() - t0;
            return result;
        }

        protected Tensor FFN(Tensor input, string gateUpWeightName, string downWeightName, int seqLen)
        {
            int intermSize = Config.IntermediateSize;
            Tensor gateUp = LinearForward(input, gateUpWeightName);
            int halfDim = intermSize > 0 ? intermSize : (int)(gateUp.Sizes[1] / 2);

            Tensor gate, up;
            if (seqLen == 1)
            {
                gate = gateUp.Narrow(1, 0, halfDim);
                up = gateUp.Narrow(1, halfDim, halfDim);
            }
            else
            {
                using (var gView = gateUp.Narrow(1, 0, halfDim))
                    gate = Ops.NewContiguous(gView);
                using (var uView = gateUp.Narrow(1, halfDim, halfDim))
                    up = Ops.NewContiguous(uView);
            }
            gateUp.Dispose();

            Ops.SiLUMul(gate, gate, up);
            up.Dispose();

            Tensor down = LinearForward(gate, downWeightName);
            gate.Dispose();
            return down;
        }

        /// <summary>
        /// Dense SwiGLU FFN block (pre-norm + gate/up + SiLU·mul + down + residual add)
        /// collapsed into a single GGML graph dispatch via <c>FusedFFNSwiGLUQuant</c>:
        ///   residual += down_W^T @ ( silu(gate) * up ),  [gate|up] = gateUp_W^T @ rmsnorm(residual, normW)
        ///
        /// On the GGML CUDA backend each op keeps its tensors in host memory and
        /// uploads inputs / downloads outputs across PCIe per dispatch, so the
        /// unfused chain ping-pongs the large [tokens, 2·intermediate] activation
        /// (e.g. 114 MB for a 1024-token chunk) host↔device three times per layer.
        /// Fusing keeps that intermediate resident on the device; only the small
        /// [tokens, hidden] residual crosses the bus. This is the dominant prefill
        /// cost in the batched paths (matches the per-sequence fast path in
        /// Qwen35Model.FFNCachedFused).
        ///
        /// Returns false — leaving <paramref name="residual"/> untouched — when the
        /// backend, weight quantization, or layout does not qualify; callers must
        /// then run the unfused norm+FFN+add chain.
        /// </summary>
        protected bool TryFusedDenseSwiGLUFFNInto(
            Tensor residual, string normWeightName, string gateUpWeightName, string downWeightName)
        {
            // The fused FFN bypasses LinearForward, so it cannot apply a LoRA delta on
            // gate_up/down. Fall back to the generic (LoRA-aware) FFN path when active.
            if (IsLoraActiveForStep)
                return false;
            if (!IsGgmlBackend || residual == null || residual.DimensionCount != 2)
                return false;
            if (!_quantWeights.TryGetValue(gateUpWeightName, out var gateUpQW) || gateUpQW == null)
                return false;
            if (!_quantWeights.TryGetValue(downWeightName, out var downQW) || downQW == null)
                return false;
            if (!_weights.TryGetValue(normWeightName, out var normW) || normW == null)
                return false;
            // The fused graph multiplies by the blocks alone: a per-tensor scale (NVFP4 scale2) runs the unfused chain,
            // whose projections apply it.
            if (gateUpQW.Scale != 1.0f || downQW.Scale != 1.0f)
                return false;

            int intermSize = Config.IntermediateSize;
            int halfDim = intermSize > 0 ? intermSize : (int)(gateUpQW.Ne1 / 2);
            long hidden = residual.Sizes[1];
            if (halfDim <= 0
                || gateUpQW.Ne1 != 2L * halfDim
                || gateUpQW.Ne0 != hidden
                || downQW.Ne0 != halfDim
                || downQW.Ne1 != hidden)
                return false;

            long t0 = Stopwatch.GetTimestamp();
            GgmlBasicOps.FusedFFNSwiGLUQuant(residual, residual, normW, Config.Eps,
                gateUpQW.CacheKey, gateUpQW.GgmlType, gateUpQW.Ne0, gateUpQW.Ne1, gateUpQW.RawBytes,
                downQW.CacheKey, downQW.GgmlType, downQW.Ne0, downQW.Ne1, downQW.RawBytes,
                halfDim);
            _linearTicks += Stopwatch.GetTimestamp() - t0;
            return true;
        }

        /// <summary>
        /// Fused dense FFN <em>projection</em> (pre-norm + gate/up + activation·mul + down)
        /// in one GGML graph, returning the FFN output instead of folding it into a
        /// residual. For models that apply a post-FFN norm to the output before the
        /// residual add (Gemma 4's <c>post_ffw_norm</c>), the caller runs that norm + add
        /// on the small returned tensor while the large [tokens, 2·intermediate] gate_up
        /// intermediate stays resident on the device — the dominant batched/per-sequence prefill
        /// cost on GGML CUDA. <paramref name="actType"/>: 0 = SiLU (SwiGLU), 1 = GELU tanh
        /// (GeGLU). The fused rms_norm uses the same loaded weight as <see cref="RMSNormOp"/>,
        /// so the result is numerically identical to the unfused chain.
        ///
        /// Returns the FFN output, or null (caller must run the unfused path) when the
        /// backend, quantization, or layout does not qualify.
        /// </summary>
        protected Tensor TryFusedDenseFFNProject(
            Tensor input, string normWeightName, string gateUpWeightName, string downWeightName, int actType)
        {
            // Bypasses LinearForward like TryFusedDenseSwiGLUFFNInto, so the same LoRA gate.
            if (IsLoraActiveForStep)
                return null;
            if (!IsGgmlBackend || input == null || input.DimensionCount != 2)
                return null;
            if (!_quantWeights.TryGetValue(gateUpWeightName, out var gateUpQW) || gateUpQW == null)
                return null;
            if (!_quantWeights.TryGetValue(downWeightName, out var downQW) || downQW == null)
                return null;
            if (!_weights.TryGetValue(normWeightName, out var normW) || normW == null)
                return null;
            if (gateUpQW.Scale != 1.0f || downQW.Scale != 1.0f)
                return null;   // see TryFusedDenseSwiGLUFFNInto

            int intermSize = Config.IntermediateSize;
            int halfDim = intermSize > 0 ? intermSize : (int)(gateUpQW.Ne1 / 2);
            long hidden = input.Sizes[1];
            if (halfDim <= 0
                || gateUpQW.Ne1 != 2L * halfDim
                || gateUpQW.Ne0 != hidden
                || downQW.Ne0 != halfDim
                || downQW.Ne1 != hidden)
                return null;

            long t0 = Stopwatch.GetTimestamp();
            var output = new Tensor(_allocator, DType.Float32, input.Sizes[0], hidden);
            GgmlBasicOps.FusedFFNActProjectQuant(output, input, normW, Config.Eps,
                gateUpQW.CacheKey, gateUpQW.GgmlType, gateUpQW.Ne0, gateUpQW.Ne1, gateUpQW.RawBytes,
                downQW.CacheKey, downQW.GgmlType, downQW.Ne0, downQW.Ne1, downQW.RawBytes,
                halfDim, actType);
            _linearTicks += Stopwatch.GetTimestamp() - t0;
            return output;
        }



        /// <summary>
        /// CPU SIMD in-place RMSNorm for the single-row decode hot path. Avoids the GPU
        /// dispatch overhead of the backend's RMSNorm op for a tiny tensor (e.g. QK
        /// norm: 16x256 floats). Each "row" (head) is normalized independently using its
        /// own scale factor and the shared <paramref name="alpha"/> per-element weight.
        /// Safe only when <paramref name="data"/> and <paramref name="alpha"/> are
        /// host-accessible (CpuStorage or GGML host-mapped) which is true on Metal/CUDA
        /// for these intermediate decode tensors.
        /// </summary>
        protected unsafe void RMSNormInPlaceCpu(Tensor data, Tensor alpha, int numHeads, int headDim, float eps)
        {
            float* dataPtr = GetFloatPtr(data);
            float* alphaPtr = GetFloatPtr(alpha);
            float invHeadDim = 1.0f / headDim;
            int vLen = Vector<float>.Count;

            for (int h = 0; h < numHeads; h++)
            {
                float* row = dataPtr + (long)h * headDim;
                float ssq = VecSumSq(row, headDim);
                float invRms = 1.0f / MathF.Sqrt(ssq * invHeadDim + eps);
                var vScale = new Vector<float>(invRms);

                int i = 0;
                for (; i <= headDim - vLen; i += vLen)
                {
                    var x = LdVec(row + i);
                    var a = LdVec(alphaPtr + i);
                    StVec(row + i, x * vScale * a);
                }
                for (; i < headDim; i++)
                    row[i] = row[i] * invRms * alphaPtr[i];
            }

            InvalidateTensorDeviceCache(data);
        }

        protected Tensor ReshapeToHeads(Tensor data, int numHeads, int seqLen, int headDim)
        {
            if (seqLen == 1)
                return data.View(numHeads, 1, headDim);

            // Allocate the head-first result on DATA's GPU, not _allocator (GPU 0).
            // Under TP, `data` lives on rank r's GPU; a GPU-0 result would make the
            // reshape kernel read across GPUs (fault without peer, wrong data with).
            var result = new Tensor(data.Storage.Allocator, data.ElementType, numHeads, seqLen, headDim);
            if (CudaFusedOps.TryFlatToHeadFirst(result, data, numHeads, seqLen, headDim))
                return result;
            if (MlxFusedOps.TryFlatToHeadFirst(result, data, numHeads, seqLen, headDim))
                return result;
            result.Dispose();

            using var reshaped = data.View(seqLen, numHeads, headDim);
            using var transposed = reshaped.Transpose(0, 1);
            return Ops.NewContiguous(transposed);
        }

        protected Tensor ReshapeFromHeads(Tensor data, int numHeads, int seqLen, int headDim)
        {
            if (seqLen == 1)
                return data.View(1, numHeads * headDim);

            using var transposed = data.Transpose(0, 1);
            using var contiguous = Ops.NewContiguous(transposed);
            return contiguous.View(seqLen, numHeads * headDim);
        }



        protected static unsafe float* GetFloatPtr(Tensor t) =>
            TensorComputePrimitives.GetFloatPointer(t);

        /// <summary>Host pointer for a caller that writes every element of a tensor that owns its whole storage (a fresh
        /// input) and reads none: a device-backed storage does not read its device copy back first.</summary>
        protected static unsafe float* GetFloatPtrForOverwrite(Tensor t) =>
            TensorComputePrimitives.GetFloatPointerForOverwrite(t);

        /// <summary>Host pointer for READING a tensor (a K/V cache in host decode attention): a
        /// direct-CUDA storage is not marked for re-upload, so the next K/V append does not copy
        /// the whole cache back to the device. Never write through it.</summary>
        protected static unsafe float* GetFloatPtrForRead(Tensor t) =>
            TensorComputePrimitives.GetFloatPointerForRead(t);

        /// <summary>F16 variant of <see cref="GetFloatPtrForRead"/>.</summary>
        protected static unsafe ushort* GetHalfPtrForRead(Tensor t) =>
            TensorComputePrimitives.GetHalfPointerForRead(t);

        private static IntPtr GetStoragePtr(Tensor t) =>
            TensorComputePrimitives.GetStoragePointer(t);

        private static IntPtr GetStorageBasePtr(Tensor t) =>
            TensorComputePrimitives.GetStorageBasePointer(t);

        protected void InvalidateTensorDeviceCache(Tensor tensor)
        {
            if (!IsGgmlBackend || tensor == null)
                return;

            GgmlBasicOps.InvalidateHostBuffer(GetStoragePtr(tensor));
        }

        protected void SyncTensorHostCache(Tensor tensor)
        {
            if (!IsGgmlBackend || tensor == null)
                return;

            GgmlBasicOps.SyncHostBuffer(GetStorageBasePtr(tensor), tensor.Storage.ByteLength);
        }

        /// <summary>
        /// Copy one whole cache tensor's bytes into another of the same shape and
        /// dtype, on the host. The only whole-tensor copy that is right for every K/V
        /// dtype: a quantized storage has no legal element address but its first
        /// (<c>PtrAtElement(0)</c>), and <c>Ops.Copy</c> is an F32 path on the GGML
        /// backends. The caller synchronizes the source's device copy to the host
        /// first and invalidates the destination's device copy afterwards.
        /// </summary>
        /// <summary>
        /// Copy the first <paramref name="rows"/> positions of every head from one
        /// <c>[heads, capacity, headDim]</c> cache tensor into another whose capacity may
        /// differ. Row bytes are derived from the storage size, so this is right for
        /// block-quantized K/V as long as a row is a whole number of blocks (a 256-wide
        /// head is eight q8_0/q4_0 blocks). Rows past <paramref name="rows"/> in the
        /// destination are left as allocated (zero), which the fused kernels' padded
        /// window requires to be finite.
        /// </summary>
        protected static unsafe void CopyCacheRows(Tensor source, Tensor destination, int rows)
        {
            if (source == null || destination == null)
                throw new ArgumentNullException(source == null ? nameof(source) : nameof(destination));
            if (source.ElementType != destination.ElementType)
                throw new InvalidOperationException($"cache tensors differ in dtype: {source.ElementType} vs {destination.ElementType}");
            long heads = source.Sizes[0];
            long sourceCap = source.Sizes[1];
            long destCap = destination.Sizes[1];
            if (heads != destination.Sizes[0] || source.Sizes[2] != destination.Sizes[2])
                throw new InvalidOperationException("cache tensors differ in head count or head width");
            if (rows < 0 || rows > sourceCap || rows > destCap)
                throw new ArgumentOutOfRangeException(nameof(rows), $"{rows} rows exceed a capacity of {Math.Min(sourceCap, destCap)}");
            if (rows == 0 || heads == 0)
                return;
            if (source.Storage is TensorSharp.MLX.MlxStorage && destination.Storage is TensorSharp.MLX.MlxStorage)
            {
                // On the device: the host route below would download both caches, keep
                // those host copies alive, and re-upload the whole source on its next use.
                using Tensor from = source.Narrow(1, 0, rows);
                using Tensor to = destination.Narrow(1, 0, rows);
                Ops.Copy(to, from);
                return;
            }
            if (source.Storage is TensorSharp.Cuda.CudaStorage && destination.Storage is TensorSharp.Cuda.CudaStorage
                && source.ElementType is DType.Float16 or DType.Float32 or DType.Q8_0 or DType.Q4_0)
            {
                // On the device too (one strided byte copy): through the host mirror, a direct-CUDA checkpoint
                // downloaded both caches at their whole capacity and the copy was uploaded again at its next use. A
                // block-quantized cache's rows are whole blocks (a head's capacity times its width a multiple of 32), so
                // its heads are one pitched copy as well.
                using Tensor from = source.Narrow(1, 0, rows);
                using Tensor to = destination.Narrow(1, 0, rows);
                Ops.Copy(to, from);
                return;
            }
            long rowBytes = source.Storage.ByteLength / (heads * sourceCap);
            if (rowBytes * heads * destCap != destination.Storage.ByteLength)
                throw new InvalidOperationException("cache tensors differ in bytes per row");
            source.Storage.EnsureHostReadable();
            destination.Storage.EnsureHostReadable();
            byte* src = (byte*)source.Storage.PtrAtElementForRead(0);   // read only: the source is not re-uploaded
            byte* dst = (byte*)destination.Storage.PtrAtElement(0);
            long perHead = rows * rowBytes;
            for (long h = 0; h < heads; h++)
                HostMemory.Copy(src + h * sourceCap * rowBytes, dst + h * destCap * rowBytes, perHead);
        }

        /// <summary>
        /// Drop THIS model's device-resident weight copies while keeping the model itself
        /// usable: the GGUF mmap, the parsed weight table and the tokenizer all stay, so the
        /// next forward re-uploads from host memory instead of re-reading and re-parsing the
        /// file. The device cache is keyed by host pointer, so releasing entry-by-entry touches
        /// only this model — unlike <see cref="GgmlBasicOps.ClearHostBufferCache"/> (which
        /// <see cref="Dispose"/> calls), a process-global wipe that would also evict every
        /// OTHER live model's weights.
        ///
        /// Use this to hand VRAM back between phases of a multi-model pipeline. Disposing the
        /// model is the wrong tool there: it frees ~nothing extra on a file-backed model (the
        /// weights are mmap pages, not owned buffers) and costs a full reload next time.
        /// </summary>
        public void ReleaseGgmlDeviceResidency()
        {
            if (!IsGgmlBackend)
                return;

            OnBeforeReleaseGgmlDeviceResidency();

            foreach (Tensor t in _weights.Values)
            {
                if (t != null)
                    GgmlBasicOps.InvalidateHostBuffer(GetStoragePtr(t));
            }
            foreach (QuantizedWeight qw in _quantWeights.Values)
            {
                if (qw != null && qw.Data != IntPtr.Zero)
                    GgmlBasicOps.InvalidateHostBuffer(qw.Data);
            }
            foreach (StackedExpertWeights stacked in _stackedExpertWeights.Values)
            {
                if (stacked != null && stacked.Data != IntPtr.Zero)
                    GgmlBasicOps.InvalidateHostBuffer(stacked.Data);
            }
        }

        /// <summary>
        /// Architecture hook for releasing persistent native graphs before their
        /// weight bindings are evicted by <see cref="ReleaseGgmlDeviceResidency"/>.
        /// Implementations must preserve any device-authoritative mutable state
        /// needed to continue inference after the release.
        /// </summary>
        protected virtual void OnBeforeReleaseGgmlDeviceResidency()
        {
        }

        // ====================================================================
        // Forward / cache entry points.
        //
        // These are template methods: models implement the *Core variants; the
        // public methods add the multi-node tensor-parallel driver hook. When
        // this process is the distributed DRIVER (node 0 of a >1-node group,
        // after BeginDistributedDriver), each call first broadcasts its op +
        // tokens to the worker nodes so they run the identical forward pass in
        // lockstep (their per-layer AllReduces line up with the driver's).
        // On single-node and worker processes the hook is inert.
        // ====================================================================
        private const int TpControlForward       = 1;
        private const int TpControlForwardRefill = 2;
        private const int TpControlReset         = 3;
        private const int TpControlShutdown      = 4;
        private const int TpControlTruncate      = 5;
        /// <summary>A prompt chunk's forward (<see cref="ForwardPrompt(int[])"/>): the workers run it as one too, so a model
        /// that tells prompt rows from decode rows (<see cref="ForwardIsPrompt"/>) takes the same steps on every node.</summary>
        private const int TpControlForwardPrompt = 6;

        /// <summary>First op number a model may use for its own mirrored operations
        /// (<see cref="BroadcastModelControl"/> / <see cref="HandleModelControl"/>).</summary>
        protected const int TpControlModelFirst = 100;

        private bool _distributedDriver;

        /// <summary>True on the multi-node driver once <see cref="BeginDistributedDriver"/> has run.</summary>
        protected bool IsDistributedDriver => _distributedDriver;

        /// <summary>
        /// Tell the worker nodes to run model-specific operation <paramref name="op"/>
        /// (&gt;= <see cref="TpControlModelFirst"/>) next. A model whose public operation
        /// touches sharded state or issues a collective - a KV snapshot of sharded heads,
        /// say - broadcasts here first and then runs the same body as the workers do in
        /// <see cref="HandleModelControl"/>, so every node joins the same collectives in
        /// the same order. No-op unless this process is the distributed driver.
        /// </summary>
        protected void BroadcastModelControl(int op, int[] payload)
        {
            if (op < TpControlModelFirst)
                throw new ArgumentOutOfRangeException(nameof(op), "Model control ops start at TpControlModelFirst.");
            if (_distributedDriver)
                DistributedControlGroup.BroadcastControl(op, payload ?? Array.Empty<int>());
        }

        /// <summary>Run a model-specific operation the driver broadcast with
        /// <see cref="BroadcastModelControl"/>, on a worker node. Return false for an op
        /// this model does not know.</summary>
        protected virtual bool HandleModelControl(int op, int[] payload) => false;

        /// <summary>Stop every node after a model-specific mirrored operation failed part
        /// way: the nodes can no longer be assumed to agree.</summary>
        protected void AbortDistributedModelControl(Exception failure) => AbortDistributedExecution(failure);
        private Exception _distributedExecutionFailure;

        private void AbortDistributedExecution(Exception failure)
        {
            if (DistributedControlGroup?.NodeCount is not > 1) return;
            _distributedExecutionFailure ??= failure;
            // A failed stage/collective cannot safely resume with a later request.
            // Closing the transport also releases workers blocked on its output.
            try
            {
                if (DistributedControlGroup is IDistributedExecutionGroup distributed) distributed.Abort(failure);
                else DistributedControlGroup.Dispose();
            }
            catch { /* preserve the execution error */ }
        }

        /// <summary>True when this process is a worker node in a multi-node TP group.</summary>
        public bool IsDistributedWorker =>
            DistributedControlGroup?.NodeCount > 1 && DistributedControlGroup.GlobalRankOffset > 0;

        /// <summary>
        /// Start acting as the distributed driver. After this call every
        /// Forward/ForwardRefill/ResetKVCache broadcasts to the worker nodes.
        /// Call once, on the driver node (global rank offset 0), AFTER
        /// <see cref="WarmUpKernels"/> (warmup runs symmetrically on every node
        /// and must not broadcast).
        /// </summary>
        public void BeginDistributedDriver()
        {
            if (DistributedControlGroup?.NodeCount > 1 && DistributedControlGroup.GlobalRankOffset == 0)
                _distributedDriver = true;
        }

        /// <summary>A prompt chunk: the same forward, flagged so a model can tell a
        /// one-token prompt tail from a decode token (<see cref="ForwardIsPrompt"/>).</summary>
        public float[] ForwardPrompt(int[] tokens)
        {
            _forwardIsPrompt = true;
            try { return Forward(tokens); }
            finally { _forwardIsPrompt = false; }
        }

        private bool _forwardIsPrompt;
        protected bool ForwardIsPrompt => _forwardIsPrompt;

        /// <summary>
        /// A prompt forward that this node runs without telling the others: a model whose operation the driver already mirrored
        /// to every node (<see cref="BroadcastModelControl"/>: the slot operation a prompt forward is part of) runs its forward
        /// on each node itself. Otherwise as <see cref="ForwardPrompt(int[])"/> (a failure stops the nodes).
        /// </summary>
        protected float[] ForwardPromptOnThisNode(int[] tokens)
        {
            ThrowIfBackendFailed();
            bool outer = _forwardIsPrompt;
            _forwardIsPrompt = true;
            try { return ForwardCore(tokens); }
            catch (Exception symptom)
            {
                Exception failure = BackendHasFailed() ? BackendFailure(symptom) : symptom;
                AbortDistributedExecution(failure);
                if (!ReferenceEquals(failure, symptom)) throw failure;
                throw;
            }
            finally { _forwardIsPrompt = outer; }
        }

        /// <summary>A prompt chunk whose logits the caller will not read when <paramref name="morePromptFollows"/>
        /// (<see cref="IModelArchitecture.ForwardPrompt(int[], bool)"/>): a model that can skip them returns null.</summary>
        public float[] ForwardPrompt(int[] tokens, bool morePromptFollows) => ForwardPrompt(tokens);

        public float[] Forward(int[] tokens)
        {
            ThrowIfBackendFailed();
            if (_distributedDriver)
                DistributedControlGroup.BroadcastControl(_forwardIsPrompt ? TpControlForwardPrompt : TpControlForward, tokens);
            float[] logits;
            bool loraAudit = OpenLoraForwardAudit();
            try
            {
                logits = ForwardCore(tokens);
                if (loraAudit) VerifyLoraForwardAudit(logits != null);
            }
            catch (Exception symptom)
            {
                Exception failure = BackendHasFailed() ? BackendFailure(symptom) : symptom;
                AbortDistributedExecution(failure);
                if (!ReferenceEquals(failure, symptom)) throw failure;
                throw;
            }
            finally
            {
                if (loraAudit) CloseLoraForwardAudit();
            }
            ThrowIfBackendFailed();
            // TS_DUMP_LOGITS is not taken here: the first forward is not the prompt's last row
            // when a prompt runs as several forwards, or never runs through Forward at all
            // (batched / fused prefill). The engine's sampler and the CLI's direct prefill
            // loops take it where the first token is chosen (FirstTokenLogitsDump).
            return logits;
        }

        /// <summary>
        /// Stop as soon as the GPU backend has died, rather than at whichever op
        /// happens to fail next.
        ///
        /// A command buffer that fails on the GPU (Metal reports
        /// kIOGPUCommandBufferCallbackErrorOutOfMemory) is discovered inside
        /// ggml_backend_synchronize, which returns void: the op that drained it
        /// returns SUCCESS over undefined results, and only a LATER graph fails —
        /// so the exception used to name an innocent bystander (an embedding
        /// get_rows, typically, since that is the first op of the next forward) and
        /// every forward in between produced quietly wrong logits.
        ///
        /// Checked on the way IN as well as out. A caller that caught the first
        /// report and carried on — the prefill warm-up used to — otherwise got the
        /// bystander back on its next forward (issue #226); and a fused path that
        /// fails over to the per-op one inside a forward surfaces the per-op op's
        /// error, so any exception thrown while the backend is dead is reported as
        /// the backend failure, with that error kept as the inner exception.
        ///
        /// One P/Invoke reading one atomic per check, and only on the GGML
        /// backends — nothing measurable next to the forward itself.
        /// </summary>
        private void ThrowIfBackendFailed()
        {
            if (_distributedExecutionFailure != null)
                throw new InvalidOperationException("Distributed execution failed and cannot resume. Restart every node.", _distributedExecutionFailure);
            if (BackendHasFailed())
            {
                var failure = BackendFailure(null);
                AbortDistributedExecution(failure);
                throw failure;
            }
        }

        private bool BackendHasFailed() => TryGetBackendFailure(out _);

        /// <summary>
        /// Whether the GGML backend has latched a GPU execution failure, and what ggml
        /// said about it. Virtual so a test can stand in for a GPU that died; nothing
        /// short of a real out-of-memory command buffer latches the native flag.
        /// </summary>
        internal virtual bool TryGetBackendFailure(out string detail)
        {
            detail = null;
            if (!IsGgmlBackend || !GgmlBasicOps.HasBackendFailure())
                return false;
            detail = GgmlBasicOps.BackendFailureText();
            return true;
        }

        private InvalidOperationException BackendFailure(Exception symptom)
        {
            TryGetBackendFailure(out string detail);
            return new InvalidOperationException(
                $"The GGML {_backend} backend failed during GPU execution and cannot recover in this " +
                "process — the results of this and any preceding forward are undefined. Restart the host. " +
                (ReportsOutOfMemory(detail) ? GpuOutOfMemoryAdvice : string.Empty) +
                (string.IsNullOrWhiteSpace(detail) ? string.Empty : $"ggml reported: {detail}"),
                symptom);
        }

        // Metal fails a command buffer with kIOGPUCommandBufferCallbackErrorOutOfMemory when
        // the memory its buffers need cannot be made resident at that moment. That is a
        // property of the whole machine, not of the model file: the same model runs where
        // other processes leave it room (issue #226 ran on an identical 48 GB M5 Pro).
        internal const string GpuOutOfMemoryAdvice =
            "The GPU ran out of memory: the weights, KV cache and compute buffers could not all be " +
            "made resident. Other applications' memory counts against the same budget, so close " +
            "GPU- or memory-heavy ones, or reduce this process's share: a smaller MAX_CONTEXT or " +
            "--max-tokens, --kv-cache-dtype q8_0, or a smaller quantization. ";

        internal static bool ReportsOutOfMemory(string detail) =>
            !string.IsNullOrEmpty(detail)
            && (detail.Contains("OutOfMemory", StringComparison.OrdinalIgnoreCase)
                || detail.Contains("Insufficient Memory", StringComparison.OrdinalIgnoreCase)
                || detail.Contains("out of memory", StringComparison.OrdinalIgnoreCase));

        /// <summary>Set while WarmUpKernels drives its throwaway forwards. (Warm-up forwards are
        /// never sampled by the inference engine, so the TS_DUMP_LOGITS first-token dump cannot see
        /// them; see FirstTokenLogitsDump.)</summary>
        protected bool _inWarmup;

        public float[] ForwardRefill(int[] tokens)
        {
            ThrowIfBackendFailed();
            if (_distributedDriver) DistributedControlGroup.BroadcastControl(TpControlForwardRefill, tokens);
            float[] logits;
            bool loraAudit = OpenLoraForwardAudit();
            try
            {
                logits = ForwardRefillCore(tokens);
                if (loraAudit) VerifyLoraForwardAudit(logits != null);
            }
            catch (Exception symptom)
            {
                Exception failure = BackendHasFailed() ? BackendFailure(symptom) : symptom;
                AbortDistributedExecution(failure);
                if (!ReferenceEquals(failure, symptom)) throw failure;
                throw;
            }
            finally
            {
                if (loraAudit) CloseLoraForwardAudit();
            }
            ThrowIfBackendFailed();
            return logits;
        }

        public void ResetKVCache()
        {
            ThrowIfBackendFailed();
            if (_distributedDriver) DistributedControlGroup.BroadcastControl(TpControlReset, Array.Empty<int>());
            try { ResetKVCacheCore(); }
            catch (Exception failure) { AbortDistributedExecution(failure); throw; }
        }

        protected abstract float[] ForwardCore(int[] tokens);
        protected virtual float[] ForwardRefillCore(int[] tokens) => ForwardCore(tokens);
        protected abstract void ResetKVCacheCore();

        /// <summary>
        /// Worker-node event loop for multi-node tensor parallelism. Blocks,
        /// mirroring the driver's op stream (forward / refill / reset) so this
        /// node contributes its weight shards to every AllReduce, until the
        /// driver broadcasts shutdown (or the connection drops). Returns
        /// immediately on single-node groups.
        /// </summary>
        public void RunDistributedWorkerLoop()
        {
            if (DistributedControlGroup == null || DistributedControlGroup.NodeCount <= 1)
                return;
            if (!IsDistributedWorker)
                throw new InvalidOperationException("The distributed worker loop can only run on a worker node (global rank offset > 0).");

            Console.WriteLine(
                $"[distributed worker] ready — mirroring driver forward passes (global rank offset {DistributedControlGroup.GlobalRankOffset}).");

            try
            {
                while (true)
                {
                    var (op, payload) = DistributedControlGroup.ReceiveControl();
                    switch (op)
                    {
                        case TpControlForward:       ForwardCore(payload); break;
                        case TpControlForwardPrompt:
                            _forwardIsPrompt = true;
                            try { ForwardCore(payload); }
                            finally { _forwardIsPrompt = false; }
                            break;
                        case TpControlForwardRefill: ForwardRefillCore(payload); break;
                        case TpControlReset:         ResetKVCacheCore(); break;
                        case TpControlTruncate:      TruncateKVCacheCore(payload.Length > 0 ? payload[0] : 0); break;
                        case TpControlShutdown:
                            Console.WriteLine("[TP worker] shutdown received; exiting worker loop.");
                            return;
                        default:
                            if (op >= TpControlModelFirst && HandleModelControl(op, payload))
                                break;
                            throw new InvalidOperationException($"Unknown TP control op {op}.");
                    }
                }
            }
            catch (Exception ex)
            {
                AbortDistributedExecution(ex);
                Console.Error.WriteLine($"[TP worker] loop ended: {ex.Message}");
                // A failed worker must fail its host as well. Returning success
                // here hid native/network failures from benchmark launchers and
                // left the driver waiting for a missing collective contribution.
                throw;
            }
        }

        /// <summary>
        /// Driver-side shutdown: tell worker nodes to leave their loops. Safe to
        /// call when not the driver (no-op). Invoked from Dispose so every exit
        /// path releases the workers.
        /// </summary>
        private void SignalDistributedWorkersShutdown()
        {
            if (!_distributedDriver) return;
            try { DistributedControlGroup.BroadcastControl(TpControlShutdown, Array.Empty<int>()); }
            catch { /* workers may already be gone; ignore */ }
            _distributedDriver = false;
        }

        // Pipelined greedy decode (overridden by models that support it,
        // e.g. Qwen35Model on MLX). When SupportsPipelinedGreedy is true,
        // the inference loop can call SubmitGreedyDecodeStep to issue a
        // decode forward that returns its predicted token as a [1] int32
        // device tensor (host-readable via Tensor.GetElementsAsInt). This
        // lets the loop queue the next step before host-syncing the
        // current one — overlapping the LM-head sync wait with the next
        // forward's first kernels.
        public virtual bool SupportsPipelinedGreedy => false;
        public virtual Tensor SubmitGreedyDecodeStep(int? firstTokenForBegin)
        {
            throw new NotSupportedException(
                $"{GetType().Name} does not implement SubmitGreedyDecodeStep.");
        }
        public virtual void ResetPipelinedGreedyState() { }


        /// <summary>
        /// Reset the cumulative forward-pass timing counters used by
        /// <see cref="PrintTimingStats"/>. Useful when a benchmark driver wants
        /// to discard the cost of one or more warm-up inference passes (Metal
        /// pipeline JIT for new batch sizes, allocator pool growth, etc.) so
        /// only the timed run contributes to reported numbers.
        /// </summary>
        public void ResetForwardTiming()
        {
            _linearTicks = 0;
            _attnTicks = 0;
            _normTicks = 0;
            _embTicks = 0;
            _lmHeadTicks = 0;
            _logitsCopyTicks = 0;
            _forwardCount = 0;
            _forwardSw.Reset();
        }

        /// <summary>
        /// Whether this model supports partial KV cache truncation.
        /// Models with recurrent layers (e.g. Qwen3.5) cannot truncate because
        /// the running recurrent state cannot be rewound to an earlier position.
        /// </summary>
        public virtual bool SupportsKVCacheTruncation => true;

        /// <summary>
        /// Truncate KV cache to keep only the first <paramref name="tokenCount"/> positions.
        /// Subsequent Forward calls will append starting at this position.
        /// Subclasses MUST override to invalidate device (GPU/Metal) caches.
        /// </summary>
        public void TruncateKVCache(int tokenCount)
        {
            ThrowIfBackendFailed();
            if (_distributedDriver) DistributedControlGroup.BroadcastControl(TpControlTruncate, new[] { tokenCount });
            try { TruncateKVCacheCore(tokenCount); }
            catch (Exception failure) { AbortDistributedExecution(failure); throw; }
        }

        /// <summary>
        /// Truncate when this model can reach <paramref name="tokenCount"/>, else report
        /// false having changed nothing (see <see cref="IModelArchitecture.TryTruncateKVCache"/>
        /// for why a model that supports truncation can still refuse a particular depth).
        ///
        /// <para>The tensor-parallel broadcast happens only AFTER the local truncation
        /// succeeded: a refusal must not leave the worker nodes rewound while the driver
        /// is not.</para>
        /// </summary>
        public bool TryTruncateKVCache(int tokenCount)
        {
            ThrowIfBackendFailed();
            try
            {
                if (!TryTruncateKVCacheCore(tokenCount)) return false;
                if (_distributedDriver) DistributedControlGroup.BroadcastControl(TpControlTruncate, new[] { tokenCount });
                return true;
            }
            catch (Exception failure) { AbortDistributedExecution(failure); throw; }
        }

        /// <summary>See <see cref="IModelArchitecture.KVCacheTruncationGranularity"/>.</summary>
        public virtual int KVCacheTruncationGranularity => 1;

        /// <summary>See <see cref="IModelArchitecture.CanTruncateKVCache"/>.</summary>
        public virtual bool CanTruncateKVCache(int cachedTokenCount, int targetTokenCount)
            => targetTokenCount >= 0 && targetTokenCount <= cachedTokenCount
                && (targetTokenCount == cachedTokenCount
                    || (SupportsKVCacheTruncation
                        && targetTokenCount % Math.Max(1, KVCacheTruncationGranularity) == 0));

        protected virtual void TruncateKVCacheCore(int tokenCount)
        {
            Console.WriteLine($"[KV cache] Truncating from {_cacheSeqLen} to {tokenCount}");
            _cacheSeqLen = tokenCount;
        }

        /// <summary>Refusable counterpart of <see cref="TruncateKVCacheCore"/>. Override
        /// it INSTEAD of the void form when the depth a rewind can reach depends on where
        /// the sequence is; the default never refuses.</summary>
        protected virtual bool TryTruncateKVCacheCore(int tokenCount)
        {
            TruncateKVCacheCore(tokenCount);
            return true;
        }

        /// <summary>
        /// Process-wide GPU-compute serialisation lock. The GGML Metal backend
        /// is *not* thread-safe (concurrent <c>ggml_backend_graph_compute</c>
        /// from two threads will silently corrupt the command queue and
        /// eventually <c>ggml_abort</c> on a command-buffer status=1/2).
        /// Every callsite that drives the backend through this model must
        /// take this lock for the duration of the GPU work.
        ///
        /// Today that's two callers: the InferenceEngine's worker thread
        /// (around its per-step ForwardBatch / Forward) and
        /// ChatGenerationPipeline (around the multimodal vision/audio
        /// encoder it invokes at prompt-prep time, which runs many GGML ops
        /// of its own). Without the lock, a parallel image-bearing request
        /// arriving while the engine is mid-batch races the engine's
        /// command buffer and aborts the process.
        /// </summary>
        public object GpuComputeLock { get; } = t_sharedGpuLock ?? new object();

        /// <summary>The host's gate over the device (<see cref="TensorSharp.Runtime.Scheduling.InferenceEngine.ComputeGate"/>), for what
        /// the model runs on a thread of its own rather than in an engine step, and for what is encoded before a request's first one; null: the
        /// device is always there.</summary>
        public ComputeGate ComputeGate { get; set; }

        /// <summary>The lock a model being constructed beside another on its devices takes as its own
        /// (<see cref="ConstructOnSession"/>).</summary>
        [ThreadStatic]
        private static object t_sharedGpuLock;

        /// <summary>
        /// The lock a request's media preparation (image / audio decoding and the encoder forward)
        /// holds. <see cref="GpuComputeLock"/> by default, so encoders and engine steps never drive
        /// a shared backend at once. A model whose encoder runs on a device stream of its own,
        /// beside an engine that owns its stream (so the two cannot race one command queue),
        /// returns a separate lock: preparation then overlaps engine steps instead of stalling them.
        /// </summary>
        public virtual object MediaPreparationLock => GpuComputeLock;

        /// <summary>
        /// Release <see cref="GpuComputeLock"/>, briefly yield, then re-acquire.
        /// Designed to be called from inside a <c>lock(model.GpuComputeLock)</c>
        /// scope by long-running GPU operations (vision / audio / video
        /// encoders' per-block loops) so the engine worker's
        /// <see cref="BatchExecutor.ExecuteStep"/> can grab the lock and run
        /// one inference step in between. Without this, an encoder forward
        /// holds the lock for its full duration (100ms–several seconds)
        /// and all in-flight decode requests appear frozen.
        ///
        /// The <see cref="Monitor"/> wait queue is FIFO-ish on .NET, so a
        /// waiting engine-worker thread typically wins the re-acquisition
        /// race; the caller then blocks at <see cref="Monitor.Enter(object)"/>
        /// until the engine's step completes. Net effect: encoder layer
        /// → engine step → encoder layer → engine step → … instead of
        /// encoder-blocks-everyone.
        ///
        /// Costs the encoder some wall-clock time per yield (one engine
        /// step ≈ 50–200ms), but in exchange the engine never stalls. If
        /// the engine has no work pending, the yield is a cheap no-op
        /// (Monitor.Exit, Sleep(0), Monitor.Enter).
        /// </summary>
        public void YieldGpuComputeLock()
        {
            // Never inside an adapter step: another GPU user would see the step's adapter.
            // Engine steps do not yield (the worker holds the lock re-entrantly anyway); this
            // keeps that true for any path a step might reach.
            if (_stepLora != null)
                return;
            try { Monitor.Exit(GpuComputeLock); }
            catch (SynchronizationLockException) { return; } // not held — nothing to yield
            try
            {
                if (GpuLockYieldedForTests is { } others) others();
                else System.Threading.Thread.Sleep(0);
            }
            finally
            {
                Monitor.Enter(GpuComputeLock);
            }
            // The yield is exactly where an unload can get in. A model on its way out stops
            // its encoder here rather than letting the next block run on weights that are
            // about to be freed (see BeginRetirement).
            if (_retiring)
                throw new ModelUnloadedException();
        }

        /// <summary>Tests: runs in <see cref="YieldGpuComputeLock"/> while the lock is given away, for as long as another request's
        /// turn takes.</summary>
        internal Action GpuLockYieldedForTests { get; set; }

        /// <summary>
        /// Run host-only <paramref name="work"/> - decoding a file, resizing pictures, computing audio features - with
        /// <see cref="GpuComputeLock"/> released, when the calling thread holds it (a media preparation does), so engine
        /// steps and other preparations run meanwhile instead of waiting for work that never touches the device. The
        /// work must not touch the model, its backend or the multimodal injector's state. The lock is taken again
        /// before this returns (registered with <see cref="GpuLockWaiters"/> so the engine worker lets the thread in at
        /// its next step boundary); a model being unloaded meanwhile throws <see cref="ModelUnloadedException"/> there,
        /// as <see cref="YieldGpuComputeLock"/> does. Without the lock held (the CLI), or inside an adapter step, the
        /// work runs as it is.
        /// </summary>
        public T RunOutsideGpuComputeLock<T>(Func<T> work)
        {
            ArgumentNullException.ThrowIfNull(work);
            if (_stepLora != null || !Monitor.IsEntered(GpuComputeLock))
                return work();
            Monitor.Exit(GpuComputeLock);
            T result;
            try
            {
                result = work();
            }
            finally
            {
                GpuLockWaiters.Enter(GpuComputeLock);
                try { Monitor.Enter(GpuComputeLock); }
                finally { GpuLockWaiters.Exit(GpuComputeLock); }
            }
            if (_retiring)
                throw new ModelUnloadedException();
            return result;
        }

        // No lock object: some callers build a model without running its constructor
        // (tests use RuntimeHelpers.GetUninitializedObject), and an unload is rare enough
        // that waiting for the count to reach zero by polling costs nothing.
        private volatile bool _retiring;
        private int _activeUses;

        /// <summary>Whether this model is being unloaded (see <see cref="BeginRetirement"/>).</summary>
        public bool IsRetiring => _retiring;

        /// <summary>
        /// Mark this model as on its way out, before it is disposed.
        ///
        /// <para>
        /// The engine is not the only thing that runs this model. A request's image or
        /// audio is encoded on the request's own thread before anything is submitted to the
        /// engine, so the engine's counters read idle for the whole encode and a model
        /// switch used to dispose the model under it: the encoder's next block ran on freed
        /// weights and a freed compute buffer while the next model loaded on another thread.
        /// After this call new uses are refused and a running encoder stops at its next
        /// <see cref="YieldGpuComputeLock"/>; <see cref="WaitForUsesToDrain"/> then waits for
        /// the ones still inside.
        /// </para>
        /// </summary>
        public void BeginRetirement() => _retiring = true;

        /// <summary>
        /// Start a use of this model outside the engine (prompt media preparation). False,
        /// with nothing to undo, when the model is being unloaded.
        /// </summary>
        public bool TryEnterUse()
        {
            Interlocked.Increment(ref _activeUses);
            if (!_retiring)
                return true;
            ExitUse();
            return false;
        }

        /// <summary>End a use started by a successful <see cref="TryEnterUse"/>.</summary>
        public void ExitUse() => Interlocked.Decrement(ref _activeUses);

        /// <summary>
        /// Wait until no use started by <see cref="TryEnterUse"/> is still running. Bounded:
        /// an encoder that never yields finishes its whole encode first, and the caller
        /// disposes under <see cref="GpuComputeLock"/> anyway. True when all uses left.
        /// </summary>
        public bool WaitForUsesToDrain(TimeSpan timeout)
        {
            var waited = System.Diagnostics.Stopwatch.StartNew();
            while (Volatile.Read(ref _activeUses) > 0)
            {
                if (waited.Elapsed >= timeout)
                    return false;
                Thread.Sleep(5);
            }
            return true;
        }

        /// <summary>
        /// Whether this architecture exposes block-level snapshot / restore for use
        /// by the paged KV cache. Default: not supported. Pure-attention models
        /// opt in by overriding alongside the four members below.
        /// </summary>
        public virtual bool SupportsKVStateSnapshot => false;

        /// <summary>
        /// Whether a K/V snapshot taken by one sequence can be re-injected into another
        /// sequence's fresh cache (cross-request prefix reuse + executor ownership swap).
        /// Defaults to <see cref="SupportsKVStateSnapshot"/>; models whose snapshot
        /// restore does not faithfully reproduce a fresh prefill (e.g. sliding-window /
        /// circular caches) override this to false to force a correct re-prefill.
        /// </summary>
        public virtual bool SupportsCrossSequenceKvReuse => SupportsKVStateSnapshot;

        /// <summary>
        /// Maximum leading-prompt-token count whose K/V snapshot can be faithfully
        /// restored into another sequence. Defaults to unbounded; sliding-window models
        /// (e.g. Gemma 4) override this with their window size.
        /// </summary>
        public virtual int MaxReusablePrefixTokens => int.MaxValue;

        /// <summary>Whether a cache holding a media span can be continued past it
        /// exactly (see <see cref="IModelArchitecture.SupportsReuseAcrossMediaSpan"/>).
        /// True for absolute-position families and for M-RoPE models that store the
        /// rope delta with the cache (Qwen 3.5 / 3.6).</summary>
        public virtual bool SupportsReuseAcrossMediaSpan => true;

        /// <summary>Which rows of a prompt's media one forward must hold together (see
        /// <see cref="IModelArchitecture.MediaStepPolicy"/>). None: media rows attend causally, as text.</summary>
        public virtual MediaStepPolicy MediaStepPolicy => MediaStepPolicy.Any;

        /// <summary>See <see cref="IModelArchitecture.CanPrefillMediaAfterReusedPrefix"/>.</summary>
        public virtual bool CanPrefillMediaAfterReusedPrefix(int promptTokens) => true;

        /// <summary>
        /// Stable identifier tying snapshots to a specific (model, layer count,
        /// head counts, head dim, KV dtype) tuple. The paged cache stores blocks
        /// keyed by SHA-256 chain over this fingerprint, so changing it
        /// effectively invalidates the cache for the previous model variant.
        /// </summary>
        public virtual string KVStateFingerprint => string.Empty;

        /// <summary>
        /// Bytes occupied by a block of <paramref name="tokenCount"/> tokens worth
        /// of K/V state across all layers, or 0 when snapshotting is unsupported.
        /// </summary>
        public virtual long ComputeKVBlockByteSize(int tokenCount) => 0;

        /// <summary>
        /// Bytes of a block snapshot without its recurrent-state section (the attention
        /// K/V rows only), for the blocks that are not a restore point. Equal to
        /// <see cref="ComputeKVBlockByteSize"/> unless the family overrides it. See
        /// <see cref="IModelArchitecture.ComputeKVBlockByteSizeWithoutRecurrentState"/>.
        /// </summary>
        public virtual long ComputeKVBlockByteSizeWithoutRecurrentState(int tokenCount) => ComputeKVBlockByteSize(tokenCount);

        /// <summary>
        /// Whether this architecture must capture state at every block boundary
        /// during prefill (true for models with recurrent / SSM layers whose state
        /// is a function of all preceding tokens). See <see cref="IModelArchitecture"/>.
        /// </summary>
        public virtual bool RequiresPerBlockCapture => false;

        /// <summary>
        /// Copy bytes for token positions <c>[startToken, startToken+tokenCount)</c>
        /// into <paramref name="destination"/>. Returns false if the range is not
        /// valid or the model does not support snapshots. See <see cref="IModelArchitecture"/>.
        /// </summary>
        public virtual bool TryExtractKVBlock(int startToken, int tokenCount, Span<byte> destination) => false;

        /// <summary>
        /// Write a block of K/V bytes at token position <paramref name="destToken"/>.
        /// After a successful call the model behaves as if <paramref name="tokenCount"/>
        /// tokens had been forwarded into the cache at that position. See
        /// <see cref="IModelArchitecture"/>.
        /// </summary>
        public virtual bool TryInjectKVBlock(int destToken, int tokenCount, ReadOnlySpan<byte> source) => false;

        /// <summary>
        /// Check if this model has vision encoder weights (v.* prefix tensors).
        /// </summary>
        /// <summary>Whether this model can actually run a vision tower right now.</summary>
        public bool HasVisionEncoder()
        {
            // A tower loaded from a separate mmproj lives on the model, not in the
            // main GGUF's weight tables, so ask the model first.
            if (this is Architecture.IVisionCapableModel vision && vision.IsVisionEncoderLoaded)
                return true;

            // Families whose tower is baked into the model GGUF under "v." names.
            foreach (var name in _weights.Keys)
                if (name.StartsWith("v.")) return true;
            foreach (var name in _quantWeights.Keys)
                if (name.StartsWith("v.")) return true;
            return false;
        }

        public virtual void PrintTimingStats()
        {
            if (_forwardCount == 0) return;
            double totalMs = _forwardSw.Elapsed.TotalMilliseconds;
            double msPerTick = 1000.0 / Stopwatch.Frequency;
            double linearMs = _linearTicks * msPerTick;
            double attnMs = _attnTicks * msPerTick;
            double normMs = _normTicks * msPerTick;
            double embMs = _embTicks * msPerTick;
            double lmHeadMs = _lmHeadTicks * msPerTick;
            double logitsCopyMs = _logitsCopyTicks * msPerTick;
            double otherMs = totalMs - linearMs - attnMs - normMs;
            Console.WriteLine($"Timing ({_forwardCount} forward calls, {totalMs:F0} ms total, {totalMs / _forwardCount:F0} ms/token):");
            Console.WriteLine($"  Linear (matmul): {linearMs:F0} ms ({100 * linearMs / totalMs:F1}%)");
            Console.WriteLine($"  Attention:       {attnMs:F0} ms ({100 * attnMs / totalMs:F1}%)");
            Console.WriteLine($"  Norm:            {normMs:F0} ms ({100 * normMs / totalMs:F1}%)");
            Console.WriteLine($"  (LM head:        {lmHeadMs:F0} ms, included in Linear)");
            Console.WriteLine($"  (Embedding:      {embMs:F0} ms, in Other)");
            Console.WriteLine($"  (Logits copy:    {logitsCopyMs:F0} ms, in Other)");
            Console.WriteLine($"  Other:           {otherMs:F0} ms ({100 * otherMs / totalMs:F1}%)");
        }

        public int SampleGreedy(float[] logits) => TokenSampler.FirstLargest(logits);

        /// <summary>
        /// Sample a token using the given sampling configuration.
        /// Creates a one-shot sampler; for repeated calls in a generation loop,
        /// prefer creating a <see cref="TokenSampler"/> once and calling it directly.
        /// </summary>
        public int Sample(float[] logits, SamplingConfig config, IList<int> generatedTokenIds = null)
        {
            if (config == null || config.IsGreedy)
            {
                // The greedy shortcut skips TokenSampler, so the grammar mask has
                // to be applied here too. Structured output is very often run at
                // temperature 0, which is exactly this branch -- leaving it out
                // would make constrained decoding silently do nothing in the case
                // that needs it most.
                var g = config?.Grammar;
                if (g is { IsIdle: false })
                {
                    // The first largest is the masked draw too when the grammar keeps it (TokenSampler.Draw).
                    int pick = SampleGreedy(logits);
                    if (!float.IsNaN(logits[pick]) && g.KeepsLogit(pick, logits.Length, g.IsComplete))
                        return pick;
                    g.ApplyMask(logits, allowEos: g.IsComplete);
                }
                return SampleGreedy(logits);
            }
            var sampler = new TokenSampler(config);
            return sampler.Sample(logits, generatedTokenIds);
        }

        private List<IntPtr> _hostExpertIoBases;

        /// <summary>
        /// Serve this model's host-offloaded routed experts from the explicitly read
        /// host expert cache (ggml_ops_moe_expert_io.cpp) instead of page faults on
        /// the GGUF mapping: misses are read with parallel pread into a bounded cache
        /// of <paramref name="budgetBytes"/>. Apple only, where the file is read with
        /// F_NOCACHE so the cache is the only copy kept; elsewhere pread would double
        /// the page cache. Returns false (and changes nothing) when it does not apply.
        /// </summary>
        protected bool EnableHostExpertIo(long budgetBytes)
        {
            if (_gguf == null || budgetBytes <= 0 || !IsGgmlBackend
                || !(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS() || OperatingSystem.IsMacCatalyst()))
                return false;
            var regions = _gguf.MappedRegions();
            var bases = new List<IntPtr>(regions.Count);
            foreach (var (baseAddress, length, path) in regions)
            {
                if (!GgmlBasicOps.HostExpertIoRegister(baseAddress, length, path))
                {
                    foreach (IntPtr b in bases) GgmlBasicOps.HostExpertIoUnregister(b);
                    return false;
                }
                bases.Add(baseAddress);
            }
            _hostExpertIoBases = bases;
            GgmlBasicOps.HostExpertIoSetBudget(budgetBytes);
            return true;
        }

        /// <summary>Host expert cache budget from <c>TS_HOST_MOE_IO_CACHE_GB</c>
        /// (0 turns the cache off), or null to use the model's own estimate.</summary>
        internal static long? HostExpertIoBudgetOverride(string value)
            => double.TryParse(value, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double gb) && gb >= 0 && gb < 1e6
                ? (long)(gb * 1e9) : null;

        private IntPtr _explicitTableFile;

        /// <summary>
        /// Read the rows of a table that stays in its file (<see cref="GgmlBasicOps.HostTableRows"/>, <see cref="HostTableRead"/>)
        /// from the file instead of through page faults on its mapping: 32 readers of cold rows moved 257K a second so and 64K
        /// through the mapping (M5 Pro), and the rows last read are kept rather than the 16 KB page around each. Apple only;
        /// elsewhere the reads find the file themselves.
        /// </summary>
        protected void EnableExplicitTableReads(IntPtr table)
        {
            if (_gguf == null || table == IntPtr.Zero || !IsGgmlBackend || _explicitTableFile != IntPtr.Zero
                || !(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS() || OperatingSystem.IsMacCatalyst()))
                return;
            foreach (var (baseAddress, length, path) in _gguf.MappedRegions())
                if ((long)table >= (long)baseAddress && (long)table < (long)baseAddress + length)
                {
                    if (GgmlBasicOps.HostExpertIoRegister(baseAddress, length, path, experts: false)) _explicitTableFile = baseAddress;
                    return;
                }
        }

        private void DisableHostExpertIo()
        {
            if (_explicitTableFile != IntPtr.Zero) GgmlBasicOps.HostExpertIoUnregister(_explicitTableFile);
            _explicitTableFile = IntPtr.Zero;
            if (_hostExpertIoBases == null) return;
            foreach (IntPtr b in _hostExpertIoBases) GgmlBasicOps.HostExpertIoUnregister(b);
            _hostExpertIoBases = null;
        }

        /// <summary>Test seam: <see cref="Dispose"/> calls it right after it frees the model's dense weight tensors, while
        /// their pool blocks can already be handed out again and the model's allocator is still open.</summary>
        internal virtual void AfterDenseWeightsFreedForTests() { }

        // GGML models of this process not yet disposed, in the order they were made: the last one out may clear the
        // process-wide caches, and a cross-model release takes the others' step locks in this order.
        private static readonly List<ModelBase> s_liveGgml = new();
        private static int s_liveGgmlModels;
        private int _countedLiveGgml;
        // One cross-model release at a time (RunWhileOtherGgmlModelsAreIdle).
        private static readonly object s_crossModelRelease = new();
        // The step locks held by threads that wait for a cross-model release of their own (under s_liveGgml's lock): no step
        // runs under them meanwhile. By lock, not by model: two models can share one (ConstructOnSession).
        private static readonly HashSet<object> s_parkedStepLocks = new(ReferenceEqualityComparer.Instance);
        // Dispose has begun: the model runs no step again (its disposer may hold its step lock).
        private volatile bool _disposeBegun;
        private int _disposeState;

        /// <summary>GGML models constructed and not yet disposed in this process.</summary>
        internal static int LiveGgmlModels => Volatile.Read(ref s_liveGgmlModels);

        private void EnterLiveGgmlModels()
        {
            if (Interlocked.Exchange(ref _countedLiveGgml, 1) != 0) return;
            lock (s_liveGgml) s_liveGgml.Add(this);
            Interlocked.Increment(ref s_liveGgmlModels);
        }

        /// <summary>This model leaves the live GGML models: true when another one is still live.</summary>
        private bool LeaveLiveGgmlModels()
        {
            if (Interlocked.Exchange(ref _countedLiveGgml, 0) != 1) return LiveGgmlModels > 0;
            lock (s_liveGgml) s_liveGgml.Remove(this);
            return Interlocked.Decrement(ref s_liveGgmlModels) > 0;
        }

        /// <summary>The locks a step or a media preparation of this model holds while it drives the backend.</summary>
        private IEnumerable<object> StepLocks()
        {
            yield return GpuComputeLock;
            if (!ReferenceEquals(MediaPreparationLock, GpuComputeLock)) yield return MediaPreparationLock;
        }

        /// <summary>Test seam: called inside <see cref="RunWhileOtherGgmlModelsAreIdle"/>, while the other models' step locks
        /// are held.</summary>
        internal virtual void InsideCrossModelReleaseForTests() { }

        /// <summary>
        /// Runs <paramref name="release"/> while no other live GGML model of the process runs a step or a media preparation:
        /// it holds each one's step locks (<see cref="GpuComputeLock"/>, and <see cref="MediaPreparationLock"/> where that is
        /// another lock), taken in the order the models were made and registered with <see cref="GpuLockWaiters"/>, so an
        /// engine worker lets it in at its next step boundary. A release that frees what every model shares (the graph
        /// scratch, the graph caches kept by shape or host address) must not run under another model's step: a graph that
        /// step is computing would read freed memory. The other models' plans are bound to their own device copies, which a
        /// release leaves, and the shared caches rebuild on their next call.
        /// A model whose <see cref="Dispose"/> has begun runs no step, nor does one whose step lock is held by a thread parked
        /// here waiting for a release of its own: their locks are not waited for (the disposer, or two releases each holding
        /// their own model's lock, would otherwise wait for each other). A model that is only retiring (<see cref="IsRetiring"/>) may still be
        /// finishing a media encode under its lock, which is waited for.
        /// </summary>
        internal void RunWhileOtherGgmlModelsAreIdle(Action release) => RunWhileGgmlModelsAreIdle(this, release);

        /// <inheritdoc cref="RunWhileOtherGgmlModelsAreIdle"/>
        /// <param name="self">The model the release is made for (its locks are not taken), or null for an owner that is no
        /// model (an encoder of its own).</param>
        internal static void RunWhileGgmlModelsAreIdle(ModelBase self, Action release)
        {
            ArgumentNullException.ThrowIfNull(release);
            object[] parked;
            lock (s_liveGgml)
            {
                parked = s_liveGgml.SelectMany(m => m.StepLocks()).Where(Monitor.IsEntered).ToArray();
                s_parkedStepLocks.UnionWith(parked);
            }
            try { Monitor.Enter(s_crossModelRelease); }
            finally
            {
                lock (s_liveGgml) s_parkedStepLocks.ExceptWith(parked);
            }
            var held = new List<object>();
            try
            {
                ModelBase[] others;
                lock (s_liveGgml) others = s_liveGgml.Where(m => !ReferenceEquals(m, self)).ToArray();
                foreach (ModelBase other in others)
                    foreach (object stepLock in other.StepLocks())
                    {
                        if (Monitor.IsEntered(stepLock)) continue;   // this thread holds it already (re-entrant)
                        GpuLockWaiters.Enter(stepLock);
                        try
                        {
                            bool taken = false;
                            // Waits for the step in progress; stops waiting for a model whose dispose began meanwhile, and
                            // for a lock whose holder parked to wait for a release of its own.
                            while (!(taken = Monitor.TryEnter(stepLock, 20)) && !other._disposeBegun && !IsParked(stepLock)) { }
                            if (taken) held.Add(stepLock);
                        }
                        finally
                        {
                            GpuLockWaiters.Exit(stepLock);
                        }
                    }
                self?.InsideCrossModelReleaseForTests();
                release();
            }
            finally
            {
                for (int i = held.Count - 1; i >= 0; i--) Monitor.Exit(held[i]);
                Monitor.Exit(s_crossModelRelease);
            }
        }

        private static bool IsParked(object stepLock)
        {
            lock (s_liveGgml) return s_parkedStepLocks.Contains(stepLock);
        }

        /// <summary>
        /// The host memory this model owns, which its GGML device copies and the backend's other records are keyed inside:
        /// its GGUF mappings, its memory pool's blocks (dense weights, KV caches, states, scratch), the cache keys of its
        /// weights (an opaque key after a preload, a private copy, a requantized stack, a tensor-parallel shard), plus what a
        /// family adds (<see cref="AddOwnedHostMemory"/>). Released by <see cref="Dispose"/> while another model is live, and
        /// by <see cref="ReleaseGgmlDeviceMemory"/>.
        /// </summary>
        void IGgmlHostMemoryOwner.CollectHostMemory(List<(IntPtr Base, long Length)> ranges, List<IntPtr> keys)
        {
            GgmlOwnerRelease.AddMappings(ranges, _gguf);
            if (_ownsGgmlContext && _ggmlContext != null && _backendSession?.IsLastReference != false)
                ranges.AddRange(_ggmlContext.PoolRanges());
            foreach (Tensor t in _weights.Values)
                if (t != null) keys.Add(GetStoragePtr(t));
            foreach (QuantizedWeight qw in _quantWeights.Values)
                if (qw != null) { keys.Add(qw.Data); keys.Add(qw.CacheKey); }
            foreach (StackedExpertWeights stacked in _stackedExpertWeights.Values)
            {
                if (stacked == null) continue;
                keys.Add(stacked.Data); keys.Add(stacked.CacheKey); keys.Add(stacked.OwnedBuffer);
                // A stack in a buffer of its own (the unmapped load, a requantized copy) is freed with the model: as a range,
                // so what is kept for any of its bytes goes before it does - the page locks a host-expert stream took on it
                // among them, which would otherwise outlive its memory (Dispose while another model is live).
                if (stacked.OwnedBuffer != IntPtr.Zero && stacked.Data != IntPtr.Zero && stacked.TotalRawBytes > 0)
                    ranges.Add((stacked.Data, stacked.TotalRawBytes));
            }
            foreach (QuantizedWeight[] shards in _tpQuantWeights.Values)
                foreach (QuantizedWeight qw in shards)
                    if (qw != null) { keys.Add(qw.Data); keys.Add(qw.CacheKey); }
            foreach (Tensor[] shards in _tpWeights.Values)
                foreach (Tensor t in shards)
                    if (t != null) keys.Add(GetStoragePtr(t));
            AddOwnedHostMemory(ranges, keys);
        }

        /// <summary>A family's own host memory that its GGML device copies may be keyed by, beyond the GGUF mapping, the pool
        /// and the weight dictionaries: buffers it allocated itself (fused or requantized copies, a second GGUF file), as
        /// ranges, or as cache keys where it does not keep their lengths.</summary>
        protected virtual void AddOwnedHostMemory(List<(IntPtr Base, long Length)> ranges, List<IntPtr> keys) { }

        /// <summary>
        /// Drop this model's GGML device memory without freeing anything: the device copies of its weights, its KV caches
        /// and states (their device-resident contents are lost: call it between requests), and the shared graph caches,
        /// which rebuild on their next call. Its next step uploads its weights again. Another live model keeps its own
        /// (<see cref="GgmlBasicOps.ClearHostBufferCache"/> would free them). A pipeline hands back a finished stage's VRAM
        /// with it.
        /// </summary>
        public void ReleaseGgmlDeviceMemory()
        {
            if (!IsGgmlBackend)
                return;
            OnBeforeReleaseGgmlDeviceResidency();
            RunWhileOtherGgmlModelsAreIdle(() => GgmlOwnerRelease.Release(this));
        }

        public virtual void Dispose()
        {
            // A shared session is one reference per model. In particular, a failed construction followed by its owner's
            // cleanup, or a second Dispose, must not give another model's reference back and retire its allocator.
            if (Interlocked.Exchange(ref _disposeState, 1) != 0)
                return;

            try { DisposeModelResources(); }
            catch
            {
                // In particular, a failed device release/synchronization leaves the host weights and session alive.
                // Let the owner retry cleanup instead of permanently marking a partially retired model as disposed.
                Volatile.Write(ref _disposeState, 0);
                throw;
            }
        }

        private void DisposeModelResources()
        {
            // No step runs on a model being disposed: a cross-model release of another model does not wait for its locks
            // (RunWhileOtherGgmlModelsAreIdle), which the thread disposing it may hold.
            _disposeBegun = true;
            BeginRetirement();
            // Release any distributed worker nodes before tearing down the TP
            // group, so every driver exit path (normal or exception) lets the
            // workers leave their loops cleanly.
            SignalDistributedWorkersShutdown();
            // Cached expert copies must not outlive the mapping they were read from.
            DisableHostExpertIo();

            if (MultimodalInjector is IDisposable multimodalInjector)
                multimodalInjector.Dispose();

            // LoRA factor tensors come from this model's allocator, so they go before it does.
            ReleaseAllAdapters();

            bool othersLive = IsGgmlBackend && LeaveLiveGgmlModels();
            if (othersLive)
            {
                // Another model of this process is live (a second chat model, a drafter, an image pipeline's other
                // component): release only what this one owns. The wipe below would free that model's device copies
                // under the plans bound to them, and its device-resident state (KV caches) with them: its next step read
                // freed device memory (a SIGSEGV in TSGgml_GraphRun on ggml_cuda) or lost its context. The shared graph
                // scratch goes as with the last model (see below): the others grow it again on their next prompt.
                RunWhileOtherGgmlModelsAreIdle(() =>
                {
                    GgmlOwnerRelease.Release(this);
                    GgmlBasicOps.ReleaseReuseComputeBuffers();
                });
            }
            else if (IsGgmlBackend)
            {
                // The last GGML model of the process: everything goes, as when the process started.
                // Clear offloadable registrations FIRST so they don't outlive
                // the host pointers (which become invalid once the GgufFile
                // mmap below is disposed). ClearHostBufferCache then frees the
                // MTLBuffer wrappers; the LRU state goes with it.
                GgmlBasicOps.ClearOffloadableState();
                // The persistent per-graph compute buffer and reuse gallocr are
                // this model's graph scratch, sized to its widest prefill, and
                // neither ClearOffloadableState nor ClearHostBufferCache touches
                // them. The diffusion runtime's components release the scratch by
                // hand between stages precisely because nothing else does; a model that only ever loaded and
                // unloaded had no such call anywhere, and left them allocated.
                // On Metal each carries an
                // MTLResidencySet registered with the device: the ggml-metal
                // device singleton is a C++ static whose deleter asserts that
                // collection is empty, so a process that had ever generated on
                // Metal aborted at exit
                // (GGML_ASSERT([rsets->data count] == 0)) after unloading
                // perfectly cleanly. It is also close to a gigabyte a phone
                // does not get back when the user switches models.
                GgmlBasicOps.ReleaseReuseComputeBuffers();
                GgmlBasicOps.ClearHostBufferCache();
            }

            // After the cache is cleared: a device copy is keyed by the address and size of its host bytes alone, and a
            // weight's pool block may be handed out again as soon as it is freed (to another model in this process, for
            // one), whose bytes would then bind this weight's copy.
            foreach (var w in _weights.Values)
                w.Dispose();
            _weights.Clear();
            AfterDenseWeightsFreedForTests();

            ReleaseOwnedResidentWeights();

            foreach (var qw in _quantWeights.Values)
                qw.Dispose();
            _quantWeights.Clear();

            // Free any owned bulk buffers backing stacked-experts views (only
            // populated by the non-mmap path in LoadWeights). External-view
            // entries that point into the GgufFile mmap have OwnedBuffer == 0
            // and are released when the GgufFile itself is disposed below.
            var freedStackBuffers = new HashSet<IntPtr>();
            foreach (var stacked in _stackedExpertWeights.Values)
            {
                if (stacked.OwnedBuffer != IntPtr.Zero && freedStackBuffers.Add(stacked.OwnedBuffer))
                    QuantizedWeight.FreeBuffer(stacked.OwnedBuffer);
            }
            _stackedExpertWeights.Clear();

            DropDeferredRowShards();
            _gguf?.Dispose();

            // Dispose TP sharded weights.
            foreach (var shards in _tpQuantWeights.Values)
                foreach (var qw in shards) qw?.Dispose();
            _tpQuantWeights.Clear();

            foreach (var shards in _tpWeights.Values)
                foreach (var w in shards) w?.Dispose();
            _tpWeights.Clear();

            // Last, after every tensor of this model went back to its pool and the host buffer cache dropped the Metal
            // wrappers around those blocks: give the session back. Its last owner disposes the device group, the allocator and
            // returns the pool's blocks (see GgmlMemoryPool.Close); a session another model still runs on keeps them.
            _backendSession?.Release();
        }

        /// <summary>
        /// Retire the primary device's copies owned by this model before any weight identity, stack buffer or GGUF mapping
        /// goes away. Enumerate ownership, not successful preloads: lazy uploads, offloaded stacks and partially completed
        /// loads all use the same keys. A missing resident copy is harmless. Never clear the allocator's whole cache here:
        /// other models can share the session (CUDA arena slabs retire with their last live allocation; the allocator's
        /// final Dispose releases the arena itself).
        /// </summary>
        private void ReleaseOwnedResidentWeights()
        {
            var keys = new HashSet<IntPtr>();
            foreach (QuantizedWeight weight in _quantWeights.Values)
                if (weight != null && weight.CacheKey != IntPtr.Zero) keys.Add(weight.CacheKey);
            foreach (StackedExpertWeights stack in _stackedExpertWeights.Values)
                if (stack != null && stack.CacheKey != IntPtr.Zero) keys.Add(stack.CacheKey);
            // Tensor-parallel shards: each is resident on its own rank's device, and a replicated weight on every rank's.
            foreach (QuantizedWeight[] shards in _tpQuantWeights.Values)
                foreach (QuantizedWeight shard in shards)
                    if (shard != null && shard.CacheKey != IntPtr.Zero) keys.Add(shard.CacheKey);

            // Every device this model's weights were uploaded to, not only the primary one: a TP rank, a whole-layer stage. The
            // copies a later rank kept used to go only when the model disposed the whole device group; the session keeps that
            // group for the other models on it now, so a model that left its copies there would leak them until the last one.
            // A key a device never held is a harmless miss. Only a backend that keeps copies per allocator (direct CUDA) is
            // asked about its other devices; the others keep none there (GGML's copies go by host range, per owner).
            var devices = new List<IAllocator> { _allocator };
            if (DeviceResidency.KeepsWeightCopies(_allocator)) CollectWeightDevices(devices);
            var seen = new HashSet<IAllocator>(ReferenceEqualityComparer.Instance);
            foreach (IAllocator device in devices)
            {
                if (device == null || !seen.Add(device)) continue;
                foreach (IntPtr key in keys)
                    if (!DeviceResidency.ReleaseResidentWeight(device, key)) break;   // this device's backend keeps no copies
            }
            // Offload eligibility belongs to the model too. Remove it even if this key was never uploaded or the LRU already
            // evicted it, and before a QuantizedWeight can free (and the runtime reuse) its identity handle.
            if (_backend == BackendType.Mlx)
                foreach (IntPtr key in keys) MoeExpertOffload.UnregisterOffloadable(key);

            // MLX array releases are queued on its worker, and raw formats can borrow the host bytes without copying.
            // Complete that queue AND the stream's submitted work before freeing any of those bytes. This does not clear
            // another model's cache, and runs once at retirement rather than on the token path.
            if (_backend == BackendType.Mlx) DeviceResidency.Synchronize(_allocator);
        }

        /// <summary>
        /// The allocators this model's weights may be resident on (<see cref="ReleaseOwnedResidentWeights"/>): its primary
        /// allocator, its whole-layer stages' and its local tensor-parallel group's ranks. A family that places weights on other
        /// devices adds them. Only allocators that exist are listed: nothing is made to be asked.
        /// </summary>
        protected virtual void CollectWeightDevices(List<IAllocator> devices)
        {
            devices.Add(_allocator);
            if (_layerAllocators != null)
                foreach (IAllocator stage in _layerAllocators)
                    if (stage != null) devices.Add(stage);
            ITensorParallelGroup group = _tpGroup is INestedTensorParallelGroup nested ? nested.LocalGroup : _tpGroup;
            if (group == null || LayerSplitGroup != null) return;
            try
            {
                for (int rank = 0; rank < group.Degree; rank++) devices.Add(group.GetAllocator(rank));
            }
            catch (ObjectDisposedException)
            {
                // A failed multi-node group was disposed on the error path: its devices went with it.
            }
        }

        /// <summary>
        /// The refusal a whole-model native executor's loader returned (a null handle),
        /// after releasing what this partially constructed model already holds.
        /// </summary>
        /// <remarks>
        /// The loaders free their own half-built state; the managed side still holds the
        /// GGUF mapping and allocator the base constructor opened, and nothing else will
        /// dispose an object whose constructor threw. The native loaders record their
        /// refusal (not enough VRAM, a <c>--tp</c> layout that cannot fit, a missing
        /// shard) as the thread's last error, so the exception carries the reason itself
        /// rather than pointing at stderr, which a host that exits no longer shows.
        /// </remarks>
        /// <param name="family">Short family name for the fallback message.</param>
        /// <param name="ggufPath">The model file being loaded.</param>
        /// <param name="hintWithoutReason">Extra advice used only when the loader
        /// recorded no reason.</param>
        private protected ModelLoadRefusedException NativeLoadRefused(string family, string ggufPath,
            string hintWithoutReason = null)
        {
            string reason = GgmlBasicOps.LastNativeError(null);
            try
            {
                Dispose();
            }
            catch (Exception disposeEx)
            {
                Console.Error.WriteLine(
                    $"[{family}] releasing the refused load also failed: {disposeEx.GetType().Name}: {disposeEx.Message}");
            }

            string file = System.IO.Path.GetFileName(ggufPath);
            return string.IsNullOrWhiteSpace(reason)
                ? new ModelLoadRefusedException(
                    $"The native {family} loader declined {file}; its reason is the [{family}] line printed to stderr above." +
                    (string.IsNullOrEmpty(hintWithoutReason) ? string.Empty : " " + hintWithoutReason))
                : new ModelLoadRefusedException($"{reason.Trim()} (model: {file})");
        }

        /// <summary>
        /// Native tunables that must be set BEFORE the compute backend spins up,
        /// because they are read once when the device is probed. Called from
        /// <see cref="Create"/> with the architecture already known from the GGUF
        /// header but no backend initialised yet.
        /// </summary>
        /// <param name="draftModelPath">Optional speculative-decoding draft
        /// model (DeepSeek V4's DSpark support GGUF, Muse-Glimmer's DFlash block);
        /// ignored by architectures that have no drafter.</param>
        public static ModelBase Create(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            string draftModelPath = null, int layerSplitDegree = 1)
        {
            // The compatibility entry: the environment's placement, with a degree above one given here taking its place (a
            // degree of one cannot say "not two": a host that resolved its flags passes them as a placement instead).
            ModelPlacementOptions placement = ModelPlacementOptions.FromEnvironment();
            if (tpGroup != null || tpDegree > 1) placement = placement with { TpDegree = tpDegree };
            if (layerSplitDegree > 1) placement = placement with { LayerSplitDegree = layerSplitDegree };
            return Create(ggufPath, backend, placement, tpGroup, draftModelPath);
        }

        /// <summary>
        /// Loads a model with the placement its host resolved (D04): <paramref name="placement"/> is authoritative - its
        /// degrees and device lists are the model's snapshot (<see cref="Placement"/>) and nothing of it is read from the
        /// environment. <paramref name="tpGroup"/>, when given, is the group the placement's ranks run in (a multi-node
        /// group, or a local one the host built). <paramref name="diffusion"/> is what a diffusion family is loaded with
        /// (<see cref="DiffusionOptions"/>); null: the environment, read once by the model as it is constructed.
        /// <paramref name="speculation"/> is the operator's speculative decoding (<see cref="ModelCreateContext.Speculation"/>:
        /// a checkpoint's own drafter loads only when it drafts with it); null: the <c>TS_SPEC_*</c> environment, read when a
        /// family asks.
        /// </summary>
        public static ModelBase Create(string ggufPath, BackendType backend, ModelPlacementOptions placement, ITensorParallelGroup tpGroup = null,
            string draftModelPath = null, DiffusionLoadOptions diffusion = null,
            TensorSharp.Runtime.Speculative.SpeculationOptions speculation = null)
        {
            ArgumentNullException.ThrowIfNull(placement);
            int tpDegree = placement.TpDegree, layerSplitDegree = placement.LayerSplitDegree;
            // A process-scope native setting the placement implies, before any backend initializes (it used to be read back
            // from the environment the host had written the flags into).
            if (tpDegree > 1 && backend is BackendType.GgmlCuda)
            {
                try { GgmlBasicOps.ApplyTensorParallelProcessTunables(tpDegree); }
                catch (DllNotFoundException) { }
            }
            ModelPlacementOptions previous = t_creatingPlacement;
            t_creatingPlacement = placement;
            using IDisposable devices = LoadDevices.OpenAhead(backend, placement);
            try
            {
                return CreateCore(ggufPath, backend, tpDegree, tpGroup, draftModelPath, layerSplitDegree, diffusion, speculation);
            }
            finally
            {
                t_creatingPlacement = previous;
            }
        }

        /// <summary>
        /// Loads a model on an existing backend session (D05): the model takes a reference to <paramref name="session"/>'s
        /// allocator, device group and native context instead of making its own, so a draft model, a media companion or a second
        /// model shares one device group; the session is retired when its last model is disposed and the caller gave its own
        /// reference back. The placement defaults to the session's.
        /// </summary>
        public static ModelBase Create(string ggufPath, BackendSession session, ModelPlacementOptions placement = null, string draftModelPath = null,
            DiffusionLoadOptions diffusion = null, TensorSharp.Runtime.Speculative.SpeculationOptions speculation = null)
        {
            ArgumentNullException.ThrowIfNull(session);
            if (session.IsRetired) throw new ObjectDisposedException(nameof(BackendSession), "The backend session was retired.");
            BackendSession previous = t_creatingSession;
            t_creatingSession = session;
            try
            {
                return Create(ggufPath, session.Backend,
                    (placement ?? session.Request.Placement) with
                    {
                        TpDegree = session.Request.TpDegree,
                        LayerSplitDegree = session.Request.LayerSplitDegree,
                    },
                    session.Request.TensorParallelGroup ?? session.Request.LayerSplitGroup, draftModelPath, diffusion, speculation);
            }
            finally
            {
                t_creatingSession = previous;
            }
        }

        /// <summary><see cref="ConstructOnSession"/> as a test seam for a model class built directly (a simulated device group
        /// on the managed CPU, which the factory's placement check refuses).</summary>
        internal static T ConstructOnSessionForTests<T>(BackendSession session, Func<T> construct) where T : ModelBase
            => ConstructOnSession(session, construct);

        /// <summary>Runs <paramref name="construct"/> (a model constructor) on <paramref name="session"/>, as
        /// <see cref="Create(string, BackendSession, ModelPlacementOptions, string, DiffusionLoadOptions, TensorSharp.Runtime.Speculative.SpeculationOptions)"/> does for the
        /// factory's families: a decoder a family builds itself beside its main one (Sophon-Realtime's talker) shares the
        /// main one's allocator and devices, and, given <paramref name="gpuLock"/>, its <see cref="GpuComputeLock"/>, so the
        /// two never drive a device at once.</summary>
        internal static T ConstructOnSession<T>(BackendSession session, Func<T> construct, object gpuLock = null) where T : ModelBase
        {
            ArgumentNullException.ThrowIfNull(session);
            ArgumentNullException.ThrowIfNull(construct);
            (BackendSession previous, object previousLock) = (t_creatingSession, t_sharedGpuLock);
            (t_creatingSession, t_sharedGpuLock) = (session, gpuLock);
            try { return construct(); }
            finally { (t_creatingSession, t_sharedGpuLock) = (previous, previousLock); }
        }

        private static ModelBase CreateCore(string ggufPath, BackendType backend, int tpDegree, ITensorParallelGroup tpGroup,
            string draftModelPath, int layerSplitDegree, DiffusionLoadOptions diffusion,
            TensorSharp.Runtime.Speculative.SpeculationOptions speculation)
        {
            if (ModelArchitectureRegistry.ResolveSafetensorsSnapshot(ggufPath) is { } snapshot)
                return CreateSafetensorsSnapshot(snapshot, backend, tpDegree, tpGroup, draftModelPath, layerSplitDegree, diffusion, speculation);

            // A safetensors model file (a diffusion family's denoiser in its original tensor names, such as
            // MiniMax-H3-Image's release) has no GGUF header: the family whose detector claims it builds it from the header
            // alone. Either file is loaded under the same one decision below.
            TensorSharp.Runtime.StartupTimeline.LapStart();
            ModelArchitectureDescriptor architecture = ModelArchitectureRegistry.ResolveSafetensors(ggufPath);
            using SafetensorsFile header = architecture != null ? new SafetensorsFile(ggufPath) : null;
            using GgufFile probe = architecture == null ? new GgufFile(ggufPath) : null;
            architecture ??= ModelArchitectureRegistry.Resolve(probe.GetString("general.architecture"), probe);
            TensorSharp.Runtime.StartupTimeline.Lap("model file header read, architecture resolved");

            // One decision for the load (D07): placement and expert offload, refused here or printed and kept on the model.
            ResolvedLoadPlan plan = ResolveLoadPlan(architecture, backend, tpDegree, tpGroup, layerSplitDegree,
                probe != null ? probe.Tensors.Keys : header.Tensors.Keys);
            foreach (string note in plan.Notes) Console.WriteLine(note);
            if (plan.ExpertOffloadNote != null) Console.Error.WriteLine(plan.ExpertOffloadNote);
            // Direct executors enumerate physical shards themselves and need the
            // canonical first path just as the metadata probe does.
            var context = new ModelCreateContext(probe?.FilePaths[0] ?? ggufPath, backend, probe, plan.TpDegree, tpGroup, draftModelPath,
                plan.LayerSplitDegree) { SafetensorsProbe = header, Diffusion = diffusion, Speculation = speculation };
            architecture.ApplyNativeTunables?.Invoke(context);
            TensorSharp.Runtime.StartupTimeline.Lap("load plan");
            ModelBase model = architecture.Factory(context);
            TensorSharp.Runtime.StartupTimeline.Lap("model construction, the rest");
            model.LoadPlan = plan.Placement == LoadPlacementMode.SingleDevice ? plan : plan.WithEvidence(model.DeviceEvidence(plan));
            model.VerifyTensorParallelShardedWeights(architecture.Id);
            return model;
        }

        private static ModelBase CreateSafetensorsSnapshot(SafetensorsSnapshot snapshot, BackendType backend, int tpDegree,
            ITensorParallelGroup tpGroup, string draftModelPath, int layerSplitDegree, DiffusionLoadOptions diffusion,
            TensorSharp.Runtime.Speculative.SpeculationOptions speculation)
        {
            var adapter = snapshot.Adapter;
            var architecture = snapshot.Architecture;
            adapter.ValidateBackend?.Invoke(backend);
            GgufFile checkpoint = adapter.OpenLayout(snapshot.Directory, snapshot.Source);
            try
            {
                ResolvedLoadPlan plan = ResolveLoadPlan(architecture, backend, tpDegree, tpGroup, layerSplitDegree, checkpoint.Tensors.Keys);
                foreach (string note in plan.Notes) Console.WriteLine(note);
                if (plan.ExpertOffloadNote != null) Console.Error.WriteLine(plan.ExpertOffloadNote);
                var context = new ModelCreateContext(snapshot.Source, backend, checkpoint, plan.TpDegree, tpGroup,
                    draftModelPath, plan.LayerSplitDegree) { Diffusion = diffusion, Speculation = speculation };
                architecture.ApplyNativeTunables?.Invoke(context);
                ModelBase model = adapter.CreateModel(context, checkpoint);
                checkpoint = null; // the runtime keeps the physical tensor mappings for its lifetime
                try
                {
                    model.LoadPlan = plan.Placement == LoadPlacementMode.SingleDevice ? plan : plan.WithEvidence(model.DeviceEvidence(plan));
                    model.VerifyTensorParallelShardedWeights(architecture.Id);
                    return model;
                }
                catch { model.Dispose(); throw; }
            }
            finally { checkpoint?.Dispose(); }
        }

        /// <summary>Validate the model's physical headers without allocating a backend or materializing weights.</summary>
        public static void ValidateCheckpointFiles(string path)
        {
            if (ModelArchitectureRegistry.ResolveSafetensorsSnapshot(path) is { } snapshot)
            {
                snapshot.Adapter.ValidateFiles(snapshot.Directory, snapshot.Source);
                return;
            }
            if (ModelArchitectureRegistry.ResolveSafetensors(path) != null) return;
            using var gguf = new GgufFile(path);
            gguf.ThrowIfTruncated();
        }

        /// <summary>Read architecture metadata and reject unsupported distributed
        /// execution before callers allocate GPU ranks or connect to peer nodes.</summary>
        public static void ValidateDistributedTensorParallelism(string ggufPath, BackendType backend)
        {
            if (ModelArchitectureRegistry.ResolveSafetensorsSnapshot(ggufPath) is { } snapshot)
            {
                ValidateDistributedTensorParallelism(snapshot.Architecture, backend);
                return;
            }
            if (ModelArchitectureRegistry.ResolveSafetensors(ggufPath) is { } claimed)
            {
                ValidateDistributedTensorParallelism(claimed, backend);
                return;
            }
            using var probe = new GgufFile(ggufPath);
            var architecture = ModelArchitectureRegistry.Resolve(probe.GetString("general.architecture"), probe);
            ValidateDistributedTensorParallelism(architecture, backend);
        }

        internal static void ValidateDistributedTensorParallelism(ModelArchitectureDescriptor architecture, BackendType backend)
        {
            ArgumentNullException.ThrowIfNull(architecture);
            if (architecture.Serving.TensorParallel.Backends.Count == 0 || !architecture.SupportsDistributedTensorParallel)
                throw new NotSupportedException($"Architecture '{architecture.Id}' does not implement distributed tensor parallelism. " +
                    "Remove --tp-node-id/--tp-peers; its native or single-device executor cannot consume cross-node collectives.");
            if (backend is not (BackendType.Cuda or BackendType.GgmlCuda or BackendType.GgmlVulkan))
                throw new NotSupportedException($"Distributed tensor parallelism requires a multi-device GPU backend; {backend} cannot honor --tp-node-id/--tp-peers.");
            if (architecture.DistributedTensorParallelBackends is { } supported && !supported.Contains(backend))
                throw new NotSupportedException($"Architecture '{architecture.Id}' does not implement distributed tensor parallelism on " +
                    $"--backend {BackendOptionName(backend)}. Use one of its distributed backends: {DescribeBackendOptions(supported)}.");
        }

        /// <summary>The <c>--backend</c> spelling of <paramref name="backend"/>, which is what an
        /// operator has to type to act on a refusal (the enum name GgmlCuda is not accepted).</summary>
        private static string BackendOptionName(BackendType backend) => BackendNames.OptionName(backend);

        private static string DescribeBackendOptions(IEnumerable<BackendType> backends) => BackendNames.Describe(backends);

        /// <summary>Reject unavailable stage executors before allocating GPUs or connecting peers.</summary>
        public static void ValidateDistributedLayerSplit(string ggufPath, BackendType backend)
        {
            if (ModelArchitectureRegistry.ResolveSafetensorsSnapshot(ggufPath) is { } snapshot)
            {
                ValidateDistributedLayerSplit(snapshot.Architecture, backend);
                return;
            }
            if (ModelArchitectureRegistry.ResolveSafetensors(ggufPath) is { } claimed)
            {
                ValidateDistributedLayerSplit(claimed, backend);
                return;
            }
            using var probe = new GgufFile(ggufPath);
            ValidateDistributedLayerSplit(ModelArchitectureRegistry.Resolve(probe.GetString("general.architecture"), probe), backend);
        }

        internal static void ValidateDistributedLayerSplit(ModelArchitectureDescriptor architecture, BackendType backend)
        {
            ArgumentNullException.ThrowIfNull(architecture);
            if (!architecture.SupportsDistributedLayerSplit || !architecture.DistributedLayerSplitBackends.Contains(backend))
                throw new NotSupportedException($"Architecture '{architecture.Id}' does not implement distributed --layer-split on " +
                    $"--backend {BackendOptionName(backend)}. " +
                    (architecture.SupportsDistributedLayerSplit && architecture.DistributedLayerSplitBackends.Count > 0
                        ? $"Its distributed stage executor runs on {DescribeBackendOptions(architecture.DistributedLayerSplitBackends)}; " +
                          "select it or remove --tp-node-id/--tp-peers."
                        : "Select a supported whole-layer stage executor or remove --tp-node-id/--tp-peers."));
        }

        /// <summary>
        /// Decide whether the requested placement can be honoured for <paramref name="architecture"/>,
        /// from its <see cref="ModelArchitectureDescriptor.Serving"/> contract alone. Tensor parallelism
        /// (<c>--tp T</c>) and whole-layer placement (<c>--layer-split P</c>) are the two dimensions of one
        /// topology: either alone, or both at once (P stages of T devices) where the contract declares
        /// <see cref="ServingMechanism.HybridParallel"/>. No request falls back to a different mode or to
        /// one GPU. Validate before applying native settings or loading weights.
        /// </summary>
        /// <returns>The tensor-parallel degree to build with (1 for a pure layer split).</returns>
        internal static int ResolveTensorParallelSupport(ModelArchitectureDescriptor architecture,
            BackendType backend, int tpDegree, ref ITensorParallelGroup tpGroup, out int layerSplitDegree,
            int requestedLayerSplitDegree = 1)
        {
            ResolvedLoadPlan plan = ResolvePlacement(architecture, backend, tpDegree, tpGroup, requestedLayerSplitDegree,
                new List<string>(), new List<LoadEvidence>());
            foreach (string note in plan.Notes) Console.WriteLine(note);
            layerSplitDegree = plan.LayerSplitDegree;
            return plan.TpDegree;
        }

        /// <summary>The placement half of <see cref="ResolveLoadPlan"/>: the mode and degrees, with the notes the load prints
        /// and the evidence each check rested on. Throws the refusal the first failing check gives.</summary>
        private static ResolvedLoadPlan ResolvePlacement(ModelArchitectureDescriptor architecture,
            BackendType backend, int tpDegree, ITensorParallelGroup tpGroup, int requestedLayerSplitDegree,
            List<string> notes, List<LoadEvidence> evidence)
        {
            ArgumentNullException.ThrowIfNull(architecture);
            ResolvedLoadPlan Plan(LoadPlacementMode mode, int tp, int split) => new(architecture.Id, backend, mode, tp, split,
                ExpertOffloadDecision.Off, null, notes, evidence);

            if (tpDegree < 1) throw new ArgumentOutOfRangeException(nameof(tpDegree));
            if (requestedLayerSplitDegree < 1) throw new ArgumentOutOfRangeException(nameof(requestedLayerSplitDegree));
            if (tpGroup is ILayerSplitGroup layers)
            {
                int stageTp = layers.StageTensorParallel;
                if (tpDegree > 1 && tpDegree != stageTp)
                    throw new ArgumentException($"--tp {tpDegree} does not match the node's stages of {stageTp} GPU(s).");
                // Stages of tensor-parallel groups are the hybrid over nodes: the family's hybrid gap refuses it as it refuses the
                // single-process hybrid, whatever it declares of multi-node layer splits.
                if (stageTp > 1)
                    RequireMechanism(architecture, ServingMechanism.HybridParallel, backend, stageTp,
                        flag: $"--tp {stageTp} with a multi-node --layer-split", evidence: evidence);
                ValidateDistributedLayerSplit(architecture, backend);
                if (requestedLayerSplitDegree > 1 && requestedLayerSplitDegree != layers.LocalStages)
                    throw new ArgumentException("The layer-split degree must match the local device group.");
                notes.Add(layers.Topology is { HasUniformShape: false } || stageTp > 1
                    ? $"  Distributed layer split: {layers.NodeCount} nodes; this node runs {layers.LocalStages} stage(s) of {stageTp} GPU(s); whole-layer stage transfers."
                    : $"  Distributed layer split: {layers.NodeCount} nodes, {layers.Degree} GPUs per node, whole-layer stage transfers.");
                return Plan(LoadPlacementMode.DistributedLayerSplit, 1, layers.LocalStages);
            }
            if (tpGroup?.NodeCount > 1)
                ValidateDistributedTensorParallelism(architecture, backend);
            bool wantsTp = tpDegree > 1 || tpGroup != null;
            bool wantsLayerSplit = requestedLayerSplitDegree > 1;
            int localTp = tpGroup?.Degree ?? tpDegree;

            if (wantsTp && wantsLayerSplit)
            {
                if (tpGroup != null)
                    throw new NotSupportedException(
                        "--tp with --layer-split builds its own per-stage device groups in one process; it cannot use a supplied or distributed group.");
                RequireMechanism(architecture, ServingMechanism.HybridParallel, backend, tpDegree,
                    flag: $"--tp {tpDegree} with --layer-split {requestedLayerSplitDegree}", evidence: evidence);
                notes.Add($"  Hybrid placement: {requestedLayerSplitDegree} whole-layer stages x tensor parallel {tpDegree} " +
                    $"= {requestedLayerSplitDegree * tpDegree} GPUs; each stage reduces within its own {tpDegree} GPUs.");
                return Plan(LoadPlacementMode.Hybrid, tpDegree, requestedLayerSplitDegree);
            }
            if (wantsLayerSplit)
            {
                if (tpGroup != null)
                    throw new NotSupportedException("--layer-split requires a layer-split group; a tensor-parallel group cannot execute whole-layer stages.");
                RequireMechanism(architecture, ServingMechanism.LayerSplit, backend, requestedLayerSplitDegree,
                    flag: $"--layer-split {requestedLayerSplitDegree}", evidence: evidence);
                notes.Add(architecture.DescribeMultiGpuPlacement?.Invoke(requestedLayerSplitDegree) ??
                    $"  Layer split: {requestedLayerSplitDegree} GPUs hold contiguous runs of whole layers; no tensor-parallel collectives.");
                return Plan(LoadPlacementMode.LayerSplit, 1, requestedLayerSplitDegree);
            }
            if (!wantsTp) return Plan(LoadPlacementMode.SingleDevice, tpDegree, requestedLayerSplitDegree);
            // Preconditions see the devices THIS process drives (an executor's per-process
            // limit); the message names the degree the operator asked for.
            RequireMechanism(architecture, ServingMechanism.TensorParallel, backend, localTp,
                distributed: tpGroup != null, flag: $"--tp {tpGroup?.GlobalDegree ?? tpDegree}", evidence: evidence);
            return Plan(tpGroup?.NodeCount > 1 ? LoadPlacementMode.DistributedTensorParallel : LoadPlacementMode.TensorParallel,
                tpDegree, requestedLayerSplitDegree);
        }

        /// <summary>The operator flag that requests <paramref name="mechanism"/>, for refusals.</summary>
        private static string FlagFor(ServingMechanism mechanism) => mechanism switch
        {
            ServingMechanism.TensorParallel => "--tp",
            ServingMechanism.LayerSplit => "--layer-split",
            ServingMechanism.HybridParallel => "--tp with --layer-split",
            ServingMechanism.ExpertOffload => "--n-cpu-moe / --cpu-moe",
            _ => mechanism.ToString(),
        };

        /// <summary>
        /// Refuse <paramref name="mechanism"/> on <paramref name="backend"/> unless the architecture's
        /// serving contract declares it there, naming the family's own reason. A single-device backend
        /// is refused for every family alike (unless the family declares it as its fixture loopback).
        /// </summary>
        internal static void RequireMechanism(ModelArchitectureDescriptor architecture, ServingMechanism mechanism,
            BackendType backend, int degree, bool distributed = false, string flag = null, List<LoadEvidence> evidence = null)
        {
            MechanismSupport support = architecture.Serving[mechanism];
            flag ??= FlagFor(mechanism);
            string suffix = distributed ? " Distributed --tp-node-id/--tp-peers cannot be used with this architecture." : "";
            if (support.Kind == SupportKind.NotApplicable)
                throw new NotSupportedException($"Architecture '{architecture.Id}' does not support {flag}: {support.Reason}.{suffix}");
            if (support.Backends.Count == 0 && !support.IsLoopback(backend))
                throw new NotSupportedException($"Architecture '{architecture.Id}' cannot honour {flag}: {support.GapReason}{suffix}");
            if (!support.IsSupportedOn(backend))
            {
                if (ServingContract.IsPlacement(mechanism) && !ServingContract.MultiDeviceBackends.Contains(backend))
                    throw new NotSupportedException($"{flag} requires a multi-device GPU backend; {backend} cannot honor this request. " +
                        $"Architecture '{architecture.Id}' implements it on {DescribeBackendOptions(support.Backends)}.");
                throw new NotSupportedException($"Architecture '{architecture.Id}' does not implement {flag} on --backend " +
                    $"{BackendOptionName(backend)}. {support.GapReason} It is implemented on {DescribeBackendOptions(support.Backends)}.{suffix}");
            }
            string refusal = support.Precondition?.Invoke(degree, backend);
            if (refusal != null)
                throw new NotSupportedException(refusal);
            // What the decision rested on (D07): the contract's static declaration (or its fixture loopback, never evidence of
            // multi-device execution), kept apart from device availability (recorded once the backend made the devices) and
            // from validation (the conformance tests and the records of the combinations actually run).
            evidence?.Add(support.Backends.Contains(backend)
                ? new LoadEvidence(mechanism, backend, LoadEvidenceSource.StaticDeclaration,
                    $"declared on {support}; {degree} device(s) pass the family's checks")
                : new LoadEvidence(mechanism, backend, LoadEvidenceSource.FixtureLoopback,
                    $"fixture loopback over {degree} virtual rank(s) on one device"));
        }

        /// <summary>
        /// Refuse an expert-offload request (<c>--n-cpu-moe</c> / <c>--cpu-moe</c>) the loaded family
        /// cannot honour on <paramref name="backend"/>, instead of loading with every expert resident
        /// while the option claims otherwise. A dense family ignores the option with one notice: its
        /// checkpoints have no routed experts, so nothing is placed differently either way.
        /// </summary>
        internal static void ValidateExpertOffloadRequest(ModelArchitectureDescriptor architecture, BackendType backend,
            int tpDegree, GgufFile checkpoint = null)
        {
            (ExpertOffloadDecision _, string note) = ResolveExpertOffload(architecture, backend, tpDegree, checkpoint?.Tensors.Keys, null);
            if (note != null) Console.Error.WriteLine(note);
        }

        /// <summary>The expert-offload half of <see cref="ResolveLoadPlan"/>: off, active, or inert with the notice the load
        /// prints; throws the refusal of a request the family cannot honour.</summary>
        private static (ExpertOffloadDecision Decision, string Note) ResolveExpertOffload(ModelArchitectureDescriptor architecture,
            BackendType backend, int tpDegree, IEnumerable<string> checkpointTensors, List<LoadEvidence> evidence)
        {
            if (!MoeCpuOffloadConfig.Current.IsEnabled) return (ExpertOffloadDecision.Off, null);
            string inert = architecture.Serving.ExpertOffload.Kind == SupportKind.NotApplicable
                ? architecture.Serving.ExpertOffload.Reason
                : checkpointTensors != null && !checkpointTensors.Any(MoeCpuOffloadConfig.IsRoutedExpertWeightName)
                    ? "this checkpoint is dense (no routed-expert tensors)"
                    : ServingContract.HostBackends.Contains(backend) && !architecture.Serving.ExpertOffload.IsSupportedOn(backend)
                        ? $"--backend {BackendOptionName(backend)} already keeps every expert in host memory"
                        : null;
            if (inert != null)
                return (ExpertOffloadDecision.Inert, $"Note: {FlagFor(ServingMechanism.ExpertOffload)} has no effect on '{architecture.Id}': {inert}.");
            RequireMechanism(architecture, ServingMechanism.ExpertOffload, backend, tpDegree, evidence: evidence);
            return (ExpertOffloadDecision.Active, null);
        }

        /// <summary>
        /// The resolved load plan (D07): the one decision a load is made under - its placement mode and degrees from the
        /// architecture's serving contract, and whether expert offload is active, inert or off - with the notes the load
        /// prints and the evidence each check rested on. A combination the contract cannot honour is refused here, with the
        /// first failing check's reason, before any native setting is applied or any weight is read. GGUF and safetensors
        /// model files are planned alike.
        /// </summary>
        /// <param name="checkpointTensors">The model file's tensor names (a dense checkpoint makes an expert-offload request
        /// inert), or null where they are not known.</param>
        internal static ResolvedLoadPlan ResolveLoadPlan(ModelArchitectureDescriptor architecture, BackendType backend, int tpDegree,
            ITensorParallelGroup tpGroup, int requestedLayerSplitDegree, IEnumerable<string> checkpointTensors)
        {
            var notes = new List<string>();
            var evidence = new List<LoadEvidence>();
            ResolvedLoadPlan placement = ResolvePlacement(architecture, backend, tpDegree, tpGroup, requestedLayerSplitDegree, notes, evidence);
            (ExpertOffloadDecision offload, string note) = ResolveExpertOffload(architecture, backend, tpGroup?.Degree ?? placement.TpDegree,
                checkpointTensors, evidence);
            return placement with { ExpertOffload = offload, ExpertOffloadNote = note };
        }

        /// <summary>
        /// Backstop for the next architecture that lands without TP: tensor
        /// parallelism was requested and the group is live, yet the model sharded
        /// no weights at all, so every rank but 0 is idle. Costs one dictionary
        /// count and only ever runs on a TP load.
        /// </summary>
        private void VerifyTensorParallelShardedWeights(string arch)
        {
            if (!IsTensorParallel || ShardsWeightsInComponents)
                return;
            if (_tpQuantWeights.Count > 0 || _tpWeights.Count > 0)
                return;
            int degree = _tpGroup.Degree;
            Dispose();
            throw new NotSupportedException(
                $"Tensor parallelism requested {degree} ranks but architecture '{arch}' sharded no weights. " +
                "Refusing to run with idle GPUs; this model/backend combination cannot honor --tp.");
        }
    }
}
