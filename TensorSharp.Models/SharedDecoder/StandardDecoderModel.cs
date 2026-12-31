// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Linq;
using System.Threading;

using TensorSharp.GGML;
using TensorSharp.MLX;
using TensorSharp.Models.Placement;

namespace TensorSharp.Models
{
    /// <summary>
    /// The shared decoder runtime for pre-norm transformer decoders (attention + SwiGLU FFN
    /// per layer): it owns everything that is not the family's arithmetic, so a family built
    /// on it gets every serving mechanism with no code of its own.
    ///
    /// <list type="bullet">
    /// <item><b>Continuous batching</b>: one paged batched forward (<see cref="ForwardBatch"/>);
    /// the single-sequence forward and KV snapshots are implemented once.</item>
    /// <item><b>Tensor parallelism</b> (<c>--tp T</c>): weights sharded by role, each branch
    /// body run once per rank, the runtime reducing the row-parallel partials.</item>
    /// <item><b>Layer split</b> (<c>--layer-split P</c>, local or multi-node): whole layers per
    /// device, activations moved at stage boundaries.</item>
    /// <item><b>Hybrid</b> (<c>--tp T --layer-split P</c>): P stages, each its own T-device group.</item>
    /// </list>
    ///
    /// A family supplies its configuration, tokenizer and the few things that really differ
    /// between decoders: rotary embedding and Q/K treatment (<see cref="RotateQueryKey"/>),
    /// and optionally media injection. Everything else - including the backend fast paths the
    /// per-family forwards used (fused SwiGLU FFN, MLX fused add+norm and decode attention,
    /// half-operand attention GEMMs on direct CUDA) - lives here, so it is shared too.
    /// See docs/design/unified-execution.md.
    /// </summary>
    public abstract partial class StandardDecoderModel : ModelBase
    {
        // MLX: hand the lazy graph to the GPU every N layers (async), so it runs while later layers
        // are built. Measured on an M5 Pro (2026-11-10), real generation: Qwen3.5-0.8B 191 tok/s at
        // N=4 vs 183 (8) and 168 (16); Qwen3.8-27B IQ3_XXS 19.3-20.0 at 4 vs 18.5-19.5 at 16.
        private static readonly int MlxEvalEveryNLayers = ResolvePositiveEnv("TS_MLX_EVAL_EVERY_N_LAYERS", 4);
        private static readonly int PrefillChunkTokens = ResolvePositiveEnv("TS_PREFILL_CHUNK", 2048);

        /// <summary>Rows of a pipelined prompt's chunks over whole-layer stages (StandardDecoderModel.PipelinedPrompt.cs): a
        /// wavefront takes its longest stage's chunk, and the engine's lone prompt steps are at most 4,096 rows
        /// (TS_SCHED_MAX_BATCHED_TOKENS), so the stages fill and drain once a step. A 5,131-token prompt over two ggml_cuda
        /// stages on two RTX 2000 Ada: 1.86 s in 256-row chunks, 2.17 s in 384, 1.98 s in 512, 2.20 s in 768 and 2.25 s in
        /// 1,024 (Qwen3.5-9B Q8_0; 3.07 s one after another); 256 rows were also the fastest for Nemotron-H-8B, Qwen3.8-27B
        /// and Mistral-Small-3.1-24B.</summary>
        private static readonly int PipelinedChunkTokensDefault = ResolvePositiveEnv("TS_PIPELINED_CHUNK", 256);

        /// <summary>Tests: the rows of a long prompt's chunks, pipelined or not (<c>TS_PREFILL_CHUNK</c>, 2,048, and
        /// <c>TS_PIPELINED_CHUNK</c>, 256, otherwise), so a short prompt spans several.</summary>
        internal int? PromptChunkTokensForTests { get; set; }

        private int PromptChunkTokens => PromptChunkTokensForTests ?? PrefillChunkTokens;

        private static readonly bool PipelinedChunkChosen = !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("TS_PIPELINED_CHUNK"));

        /// <summary>The rows of the chunks a pipelined prompt of <paramref name="rows"/> rows that ends at position
        /// <paramref name="end"/> takes (all of a step's pipelined
        /// prompts together): the family's choice (<see cref="PipelinedPromptChunkRows"/>; on direct CUDA at most its lone prompt
        /// step, the rows the device's room holds), else for a mixture of many routed experts on ggml_cuda the chunks that take the
        /// least time (<see cref="ExpertPromptChunkRows"/>), else on direct CUDA its lone prompt
        /// step (the activations the device's room holds, at most 2,048 rows: its products of prompt rows cost about the same at
        /// any rows, so 256-row chunks were slower than no pipeline, Qwen3.8-27B UD-IQ3_XXS 17.4 s against 11.5 s), elsewhere
        /// <c>TS_PIPELINED_CHUNK</c> (256), which overrides them all.</summary>
        private int PipelinedChunkRows(int rows, int end = 0) => PromptChunkTokensForTests
            ?? (PipelinedChunkChosen ? PipelinedChunkTokensDefault
                : PipelinedPromptChunkRows(rows) is > 0 and int family ? (_backend == BackendType.Cuda ? Math.Min(family, CudaPipelinedChunkRows) : family)
                : ChunksByExpertCost ? ExpertPromptChunkRows(rows, end)
                : _backend == BackendType.Cuda ? CudaPipelinedChunkRows : PipelinedChunkTokensDefault);

        /// <summary>A family's rows of the chunks a pipelined prompt of <paramref name="rows"/> rows takes on its placement (0: the
        /// runtime's choice, <see cref="PipelinedChunkRows"/>), measured on the device by the family: a mixture of many routed
        /// experts reads every expert's weights once a chunk, so wider chunks can win where a dense stack's 256 do, and a short
        /// prompt pipelines only in chunks narrower than itself. <c>TS_PIPELINED_CHUNK</c> still overrides it.</summary>
        protected virtual int PipelinedPromptChunkRows(int rows) => 0;

        private readonly int _requestedTensorParallel;
        private readonly int _requestedStages;

        private DeviceMesh _mesh;
        private Tensor[][] _cacheK;   // [layer][rank]; null rows for layers another node owns
        private Tensor[][] _cacheV;
        private int _cacheCapacity;
        private bool[] _qkvFused;
        private bool[] _gateUpFused;
        private int _keyDim;
        private int _valueDim;
        private int _localHeads;
        private int _localKvHeads;
        private readonly ConcurrentDictionary<(Tensor Weight, int Device), Tensor> _replicas = new();

        /// <summary>The whole-layer stage whose device is active (<see cref="EnterStage"/>): a stage's graphs read the model's
        /// replicated weights from that device.</summary>
        private int _activeStage;

        /// <param name="tpDegree">T, the tensor-parallel degree of every stage.</param>
        /// <param name="tpGroup">A caller-supplied device group: a distributed TP group, a
        /// multi-node layer-split group, or (tests) a simulated group of T x P devices.</param>
        /// <param name="layerSplitDegree">P, the number of whole-layer stages.</param>
        protected StandardDecoderModel(string ggufPath, BackendType backend, int tpDegree, ITensorParallelGroup tpGroup,
            int layerSplitDegree)
            : this(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree, null) { }

        private protected StandardDecoderModel(string ggufPath, BackendType backend, int tpDegree, ITensorParallelGroup tpGroup,
            int layerSplitDegree, GgufFile mappedCheckpoint)
            : base(ggufPath, backend,
                BaseTensorParallel(tpDegree, tpGroup, layerSplitDegree),
                tpGroup,
                tpGroup is ILayerSplitGroup ? 1 : IsHybrid(tpDegree, tpGroup, layerSplitDegree) ? 1 : layerSplitDegree,
                openGguf: true, mappedCheckpoint: mappedCheckpoint)
        {
            _requestedStages = tpGroup is ILayerSplitGroup ? 1 : Math.Max(1, layerSplitDegree);
            _requestedTensorParallel = tpGroup is ILayerSplitGroup layers
                ? layers.StageTensorParallel
                : IsHybrid(tpDegree, tpGroup, layerSplitDegree)
                    ? tpDegree
                    : tpGroup?.Degree ?? Math.Max(1, tpDegree);
        }

        /// <summary>A node of a multi-node pipeline may run its own number of stages, each a tensor-parallel group of
        /// its own size: the plan follows the nodes' agreed topology and each node runs its layers on its local mesh.</summary>
        protected override bool RunsMixedNodeShapes => true;

        /// <summary>The runtime's graphs (GraphStep) and per-op products apply the model's NVFP4 prompt activations.</summary>
        protected override bool AppliesNvfp4PromptActivationsOnGgml => true;

        protected override bool AppliesPromptProducts => true;

        private static bool IsHybrid(int tp, ITensorParallelGroup group, int stages)
            => group is not ILayerSplitGroup && stages > 1 && (tp > 1 || group != null);

        /// <summary>What the ModelBase constructor provisions: the full device group (T x P devices)
        /// for any tensor-parallel mesh, nothing for a pure layer split (ModelBase's own
        /// whole-layer placement creates those devices).</summary>
        private static int BaseTensorParallel(int tp, ITensorParallelGroup group, int stages)
        {
            if (group is ILayerSplitGroup) return 1;
            if (IsHybrid(tp, group, stages))
            {
                if (tp < 2)
                    throw new ArgumentException("Hybrid placement needs a tensor-parallel degree of at least 2 per stage.");
                int devices = checked(tp * stages);
                if (group != null && group.Degree != devices)
                    throw new ArgumentException($"A hybrid placement of {stages} stages x tp {tp} needs a group of {devices} devices, not {group.Degree}.");
                return devices;
            }
            return tp;
        }

        // ---------------------------------------------------------------- family hooks

        /// <summary>
        /// Rotary embedding and every per-token Q/K treatment of the family, for the rank-local
        /// heads in <paramref name="rank"/>: <paramref name="q"/> is [tokens, LocalHeads*KeyDim],
        /// <paramref name="k"/> is [tokens, LocalKvHeads*KeyDim]. Either may be replaced (dispose
        /// the old one). <paramref name="positions"/> gives every token's absolute position.
        /// </summary>
        protected abstract void RotateQueryKey(RankScope rank, int layer, ref Tensor q, ref Tensor k, TokenPositions positions);

        /// <summary>The FFN pre-norm weight of <paramref name="layer"/>. Default
        /// <c>blk.N.ffn_norm.weight</c>; Qwen 3.5 calls it <c>post_attention_norm</c>.</summary>
        protected virtual string FfnNormWeight(int layer) => LayerName(layer, "ffn_norm.weight");

        /// <summary>NextN / MTP draft layers after the decoder stack (<c>blk.{NumLayers + i}</c>): one decoder
        /// layer each, run by the draft head, never by the trunk. 0 when the family has none here.</summary>
        protected virtual int DraftLayerCount => 0;

        /// <summary>A drafter on this load reads the trunk's token embedding (a draft layer without its own, or a DFlash
        /// drafter): a multi-node pipeline's last stage, where the driver drafts, then loads the embedding too. Set by a
        /// family before its weights load.</summary>
        private protected bool DrafterReadsTrunkEmbedding { get; set; }

        /// <summary>Decoder layers plus draft layers: what weights, fusion, routing and caches cover.</summary>
        private int TotalLayers => Config.NumLayers + DraftLayerCount;

        // ---------------------------------------------------------------- per-layer attention geometry

        /// <summary>
        /// The key head width of attention layer <paramref name="layer"/>: the width <see cref="InitializeDecoder"/> was given
        /// (the default), or a layer's own where a family's layers differ (Gemma 4: 256-wide sliding-window heads, 512-wide
        /// global ones). Read once, while the decoder initializes; draft layers keep the default. A family whose layers differ
        /// runs only as graphs (<see cref="RequiresGraphs"/>): the per-op layers take one width.
        /// </summary>
        protected virtual int LayerKeyDim(int layer) => _keyDim;

        /// <summary>The value head width of <paramref name="layer"/> (see <see cref="LayerKeyDim"/>).</summary>
        protected virtual int LayerValueDim(int layer) => _valueDim;

        /// <summary>The KV heads of <paramref name="layer"/> over the whole model, before any tensor-parallel split (Gemma 4's
        /// global layers keep fewer than its sliding-window ones). Default <c>Config.NumKVHeads</c>.</summary>
        protected virtual int LayerKvHeads(int layer) => Config.NumKVHeads;

        /// <summary>The attention scale of <paramref name="layer"/>: 1/sqrt(key width) (the default), or the family's (Gemma 4
        /// attends at 1, its Q/K norms carrying the factor).</summary>
        protected virtual float AttentionScale(int layer) => 1.0f / MathF.Sqrt(KeyDimOf(layer));

        /// <summary>
        /// The layer whose K/V cache <paramref name="layer"/> attends: itself (the default), or an earlier layer of the same
        /// kind it shares the cache of (Gemma 4's KV-shared tail layers, llama.cpp's <c>n_layer_kv_from_start</c>). A sharing
        /// layer projects its queries only, writes no K/V and holds no cache of its own; it attends the source's keys and values
        /// with the source's mask (the same window), so the source must be an earlier attention layer of the same geometry.
        /// Read once, while the decoder initializes.
        /// </summary>
        protected virtual int KvSourceLayer(int layer) => layer;

        /// <summary>
        /// Whether <paramref name="layer"/> has a token mixer (attention or a recurrent block) before its feed-forward. Default:
        /// every layer. Nemotron-H's FFN layers have none: such a layer keeps no cache and no state, and its block is its
        /// feed-forward alone. Read once, while the decoder initializes; draft layers have both blocks. A family whose layers
        /// lack a block runs only as graphs (<see cref="RequiresGraphs"/>).
        /// </summary>
        protected virtual bool LayerHasMixer(int layer) => true;

        /// <summary>Whether <paramref name="layer"/> has a feed-forward after its mixer. Default: every layer. Nemotron-H's
        /// Mamba-2 and attention layers have none (see <see cref="LayerHasMixer"/>).</summary>
        protected virtual bool LayerHasFeedForward(int layer) => true;

        private bool[] _hasMixer = Array.Empty<bool>();
        private bool[] _hasFfn = Array.Empty<bool>();

        /// <summary>Whether <paramref name="layer"/> has a token mixer (<see cref="LayerHasMixer"/>; draft layers do).</summary>
        private protected bool HasMixer(int layer) => (uint)layer >= (uint)_hasMixer.Length || _hasMixer[layer];

        /// <summary>Whether <paramref name="layer"/> has a feed-forward (<see cref="LayerHasFeedForward"/>; draft layers do).</summary>
        private protected bool HasFeedForward(int layer) => (uint)layer >= (uint)_hasFfn.Length || _hasFfn[layer];

        /// <summary>Whether <paramref name="layer"/>'s mixer is attention: it keeps a K/V cache (unless it shares another's).</summary>
        private protected bool IsAttentionLayer(int layer) => HasMixer(layer) && !(_recurrentLayer != null && layer < _recurrentLayer.Length && _recurrentLayer[layer]);

        /// <summary>Read the family's block layout once (<see cref="LayerHasMixer"/>, <see cref="LayerHasFeedForward"/>).</summary>
        private void BuildBlockLayout()
        {
            _hasMixer = new bool[TotalLayers];
            _hasFfn = new bool[TotalLayers];
            bool partial = false;
            for (int l = 0; l < TotalLayers; l++)
            {
                bool draft = l >= Config.NumLayers;
                _hasMixer[l] = draft || LayerHasMixer(l);
                _hasFfn[l] = draft || LayerHasFeedForward(l);
                if (!_hasMixer[l] && !_hasFfn[l])
                    throw new NotSupportedException($"{Config.Architecture} layer {l} has neither a token mixer nor a feed-forward.");
                partial |= !_hasMixer[l] || !_hasFfn[l];
            }
            if (partial && !RequiresGraphs)
                throw new NotSupportedException(
                    $"{Config.Architecture}: layers with a mixer or a feed-forward alone run only as graphs; the family must declare RequiresGraphs.");
        }

        private int[] _layerKeyDim = Array.Empty<int>();
        private int[] _layerValueDim = Array.Empty<int>();
        private int[] _layerKvHeads = Array.Empty<int>();
        private int[] _kvSource = Array.Empty<int>();
        private bool _heterogeneousAttention;

        /// <summary>The key head width of <paramref name="layer"/> (draft layers: the default).</summary>
        private protected int KeyDimOf(int layer) => (uint)layer < (uint)_layerKeyDim.Length ? _layerKeyDim[layer] : _keyDim;

        /// <summary>The value head width of <paramref name="layer"/>.</summary>
        private protected int ValueDimOf(int layer) => (uint)layer < (uint)_layerValueDim.Length ? _layerValueDim[layer] : _valueDim;

        /// <summary>The KV heads of <paramref name="layer"/> over the whole model.</summary>
        private protected int KvHeadsOf(int layer) => (uint)layer < (uint)_layerKvHeads.Length ? _layerKvHeads[layer] : Config.NumKVHeads;

        /// <summary>The KV heads of <paramref name="layer"/> one rank holds: the model's over the shard degree (all of them on
        /// one device, and on every rank where the family replicates them, <see cref="ReplicatesKvHeads"/>).</summary>
        private protected int LocalKvHeadsOf(int layer)
            => _shardDegree <= 1 || ReplicatesKvHeads ? KvHeadsOf(layer) : KvHeadsOf(layer) / _shardDegree;

        /// <summary>
        /// Whether every tensor-parallel rank keeps all of a layer's KV heads instead of its share of them (DeepSeek V4's one
        /// 512-wide K=V latent head, which no degree divides): each rank projects the keys whole from a replicated weight, writes
        /// its own copy of the cache and attends its query heads over it, so every rank's keys are the one-device keys. The
        /// tensor-parallel degree then need not divide the KV heads. Graph families (the family's projections read the key
        /// weights, which the shard specs leave whole). Default: no.
        /// </summary>
        protected virtual bool ReplicatesKvHeads => false;

        /// <summary>The layer whose cache <paramref name="layer"/> attends (<see cref="KvSourceLayer"/>).</summary>
        private protected int KvSourceOf(int layer) => (uint)layer < (uint)_kvSource.Length ? _kvSource[layer] : layer;

        /// <summary>Whether <paramref name="layer"/> attends another layer's cache and keeps none of its own.</summary>
        private protected bool SharesKv(int layer) => KvSourceOf(layer) != layer;

        /// <summary>
        /// Whether attention layer <paramref name="layer"/>'s values are its keys: one cache tensor of key width per KV head, read
        /// as the keys and as the values (DeepSeek V4's single 512-wide K=V latent head, after its rotary). A slot holds no V
        /// tensor for such a layer: nothing is allocated, copied, checkpointed or transferred for it twice, and its attention
        /// writes the keys only and reads them for the values (ggml takes the same tensor for both). The rotated keys are the
        /// values (<see cref="EmitQueryKey"/>'s ops run before the cache write), so a family whose values must not carry a
        /// rotary declares none. Read once while the decoder initializes; needs equal key and value widths, and runs only as
        /// graphs (<see cref="RequiresGraphs"/>): the per-op attention reads a V tensor. Default: no.
        /// </summary>
        protected virtual bool ValueIsKey(int layer) => false;

        private bool[] _valueIsKey = Array.Empty<bool>();

        /// <summary>Whether <paramref name="layer"/>'s values are its keys (<see cref="ValueIsKey"/>, draft layers included).</summary>
        private protected bool ValueIsKeyOf(int layer) => (uint)layer < (uint)_valueIsKey.Length && _valueIsKey[layer];

        /// <summary>Read the family's per-layer geometry and KV sources once (decoder and draft layers).</summary>
        private void BuildAttentionGeometry()
        {
            int layers = TotalLayers;
            _layerKeyDim = new int[layers];
            _layerValueDim = new int[layers];
            _layerKvHeads = new int[layers];
            _kvSource = new int[layers];
            _heterogeneousAttention = false;
            for (int l = 0; l < layers; l++)
            {
                bool draft = l >= Config.NumLayers;
                _layerKeyDim[l] = draft ? _keyDim : LayerKeyDim(l);
                _layerValueDim[l] = draft ? _valueDim : LayerValueDim(l);
                _layerKvHeads[l] = draft ? Config.NumKVHeads : LayerKvHeads(l);
                _kvSource[l] = draft ? l : KvSourceLayer(l);
                if (_layerKeyDim[l] <= 0 || _layerValueDim[l] <= 0 || _layerKvHeads[l] <= 0 || Config.NumHeads % _layerKvHeads[l] != 0)
                    throw new NotSupportedException(
                        $"{Config.Architecture} layer {l}: {Config.NumHeads} query heads over {_layerKvHeads[l]} KV heads of " +
                        $"{_layerKeyDim[l]}/{_layerValueDim[l]} is not an attention geometry the runtime runs.");
                if (_layerKeyDim[l] != _keyDim || _layerValueDim[l] != _valueDim || _layerKvHeads[l] != Config.NumKVHeads)
                    _heterogeneousAttention = true;
            }
            for (int l = 0; l < Config.NumLayers; l++)
            {
                int src = _kvSource[l];
                if (src == l) continue;
                if (src < 0 || src >= l || _kvSource[src] != src)
                    throw new NotSupportedException(
                        $"{Config.Architecture} layer {l} shares the K/V of layer {src}: a source must be an earlier layer with a cache of its own.");
                if (_layerKeyDim[src] != _layerKeyDim[l] || _layerValueDim[src] != _layerValueDim[l] || _layerKvHeads[src] != _layerKvHeads[l]
                    || SlidingWindow(src) != SlidingWindow(l))
                    throw new NotSupportedException(
                        $"{Config.Architecture} layer {l} shares the K/V of layer {src}, whose heads or window differ.");
                _heterogeneousAttention = true;
            }
            MarkKvSharers();
            // Draft layers too (GLM-5.3 Flash's NextN block attends its own K = V latent rows); no other family's draft layer
            // declares it.
            _valueIsKey = new bool[layers];
            for (int l = 0; l < layers; l++)
            {
                if (!ValueIsKey(l)) continue;
                if (_layerKeyDim[l] != _layerValueDim[l])
                    throw new NotSupportedException(
                        $"{Config.Architecture} layer {l}: values that are the keys need equal widths, not {_layerKeyDim[l]}/{_layerValueDim[l]}.");
                if (!RequiresGraphs)
                    throw new NotSupportedException(
                        $"{Config.Architecture}: layers whose values are their keys run only as graphs; the family must declare RequiresGraphs.");
                _valueIsKey[l] = true;
            }
            for (int l = 0; l < Config.NumLayers; l++)
                if ((AttentionSinksWeight(l) != null || AttentionProjectionsHaveBiases) && !RequiresGraphs)
                    throw new NotSupportedException(
                        $"{Config.Architecture}: attention sinks and biased attention projections run only as graphs; the family must declare RequiresGraphs.");
            if (_heterogeneousAttention && !RequiresGraphs)
                throw new NotSupportedException(
                    $"{Config.Architecture}: layers of different attention geometry or shared K/V caches run only as graphs; " +
                    "the family must declare RequiresGraphs.");
            for (int l = 0; l < Config.NumLayers; l++)
                if (DenseSwigluLimit(l) > 0f && !RequiresGraphs)
                    throw new NotSupportedException(
                        $"{Config.Architecture}: a clamped dense feed-forward runs only as graphs; the family must declare RequiresGraphs.");
        }

        // ---------------------------------------------------------------- extra caches

        /// <summary>A family's extra per-cell key cache for <paramref name="layer"/>: one head of this many values per
        /// cell, in the K/V cache's type (Qwen 3.8's QSA indexer keys); 0 for none. A slot keeps it after the layers'
        /// caches (entry <see cref="TotalLayers"/> + j of its K array, no V), so whatever moves a slot's rows moves it.</summary>
        protected virtual int ExtraKeyCacheWidth(int layer) => 0;

        /// <summary>
        /// One extra cache of a layer beside its K/V cache: one head of <paramref name="Width"/> values a row, in the K/V cache's
        /// type, one row per <paramref name="Ratio"/> cells of the slot (row r for the cells [r * Ratio, (r + 1) * Ratio)): 1 is a
        /// row per cell (QSA's indexer keys), a ratio above 1 a compressed cache (DeepSeek V4's CSA and HCA rows, one per block of
        /// 4 or 128 tokens, and its CSA indexer's keys), whose rows a slot holds as ceil(cells / Ratio), rounded up to a multiple of
        /// <paramref name="RowAlignment"/> (a family that reads the rows in views of such multiples: the view of a short slot is
        /// then the view of a long one, so a row's arithmetic does not depend on its slot's capacity). Rows move with the slot
        /// (growth, copies, checkpoints and their files) by their own count; nothing is written or read past a slot's length.
        /// </summary>
        protected readonly record struct ExtraCache(int Width, int Ratio = 1, int RowAlignment = 1);

        /// <summary>The extra caches of <paramref name="layer"/>, in the order a family reads them back
        /// (<see cref="ExtraCacheOf"/>): default the extra key cache (<see cref="ExtraKeyCacheWidth"/>) where it has one. Read
        /// once while the decoder initializes.</summary>
        protected virtual ExtraCache[] ExtraCaches(int layer)
            => ExtraKeyCacheWidth(layer) is > 0 and var width ? new[] { new ExtraCache(width) } : Array.Empty<ExtraCache>();

        /// <summary>Extra cache j: its layer, its index among that layer's and its geometry.</summary>
        private (int Layer, int Index, ExtraCache Spec)[] _extraCaches = Array.Empty<(int, int, ExtraCache)>();

        /// <summary>Entries of a slot's K array: the layers' caches, then the extra caches.</summary>
        private int CacheEntries => TotalLayers + _extraCaches.Length;

        /// <summary>The layer a cache entry belongs to, including the extra key caches.</summary>
        private int CacheLayer(int entry) => entry < TotalLayers ? entry : _extraCaches[entry - TotalLayers].Layer;

        /// <summary>The stage an entry of a slot's caches lives on; -1 for a layer another node of a multi-node pipeline holds
        /// (this process keeps no tensor of it, and the loops over a stage's entries skip it).</summary>
        private int CacheStage(int entry)
        {
            int layer = CacheLayer(entry);
            return layer < Config.NumLayers && !OwnsLayer(layer) ? -1 : StageOfLayer(layer);
        }

        /// <summary>The rows extra cache entry <paramref name="entry"/> holds at <paramref name="capacity"/> cells (its rows'
        /// alignment kept).</summary>
        private int ExtraCacheRows(int entry, int capacity)
        {
            int rows = ExtraCacheDataRows(entry, capacity), alignment = Math.Max(1, _extraCaches[entry - TotalLayers].Spec.RowAlignment);
            return (int)Math.Min(int.MaxValue, ((long)rows + alignment - 1) / alignment * alignment);
        }

        /// <summary>The rows of extra cache entry <paramref name="entry"/> that <paramref name="cells"/> cells (positions) reach:
        /// one per cell, or a compressed cache's blocks, the last one partial.</summary>
        private int ExtraCacheDataRows(int entry, int cells)
        {
            int ratio = Math.Max(1, _extraCaches[entry - TotalLayers].Spec.Ratio);
            return ratio == 1 ? cells : (cells + ratio - 1) / ratio;
        }

        /// <summary>Entry <paramref name="entry"/>'s cache tensor for one rank at <paramref name="capacity"/> cells (null where
        /// it has none: a recurrent layer, another node's layer, an extra cache's value side).</summary>
        /// <param name="zeroFrom">The first row the new tensor's zero fill covers: a copy writes the rows before it (a grown or
        /// copied slot's), so only the rows past them are filled (<see cref="ZeroCacheRows"/>).</param>
        private Tensor NewCacheTensor(int entry, int rank, int capacity, bool value, int zeroFrom = 0)
        {
            DType dtype = _kvCacheDtype.ToDType();
            Tensor t;
            if (entry >= TotalLayers)
            {
                var (layer, _, spec) = _extraCaches[entry - TotalLayers];
                if (value || !OwnsLayer(layer)) return null;
                t = new Tensor(_mesh.Allocator(CacheStage(entry), rank), dtype, 1, ExtraCacheRows(entry, capacity), spec.Width);
            }
            else
            {
                // A KV-shared layer attends its source's cache and keeps none (KvSourceLayer).
                if (!OwnsLayer(entry) || !IsAttentionLayer(entry) || SharesKv(entry)) return null;
                // Values that are the keys (ValueIsKey) read the K tensor: no V tensor.
                if (value && ValueIsKeyOf(entry)) return null;
                // A draft layer is not sharded: under tensor parallelism it runs whole on rank 0, with every KV head.
                bool draft = entry >= Config.NumLayers && _mesh.TensorParallel > 1;
                if (draft && rank > 0) return null;
                IAllocator alloc = _mesh.Allocator(CacheStage(entry), rank);
                int kvHeads = draft ? Config.NumKVHeads : LocalKvHeadsOf(entry);
                // A sliding-window layer's ring holds at most its cells (StandardDecoderModel.SlidingRings.cs).
                int cells = CacheCells(entry, capacity);
                t = value ? new Tensor(alloc, dtype, kvHeads, cells, ValueDimOf(entry))
                          : new Tensor(alloc, dtype, kvHeads, cells, KeyDimOf(entry));
            }
            ZeroCacheRows(t, zeroFrom);
            return t;
        }

        /// <summary>
        /// A new cache tensor's allocation-time zero (<see cref="ModelBase.InitializeCacheTensor"/>: a padded window reads cells
        /// no row has written, which must be finite), from row <paramref name="from"/> of each head on: the rows before it are
        /// the ones a copy into the tensor writes next (a grown slot's, a copied one's). Filled whole, a 47K-token slot's growth
        /// or copy zeroed gigabytes it then overwrote. Nothing where the allocation is zero already, on MLX, or where the copy
        /// writes every row. A block-quantized cache is filled whole except on direct CUDA, the one backend whose fill takes a range
        /// of its rows.
        /// </summary>
        private void ZeroCacheRows(Tensor t, int from)
        {
            if (t == null || _backend == BackendType.Mlx || t.Storage.TakeAllocationZeroGuarantee()) return;
            long heads = t.Sizes[0], cells = t.Sizes[1];
            if (from >= cells) return;
            if (from <= 0 || (_backend != BackendType.Cuda && t.ElementType is not (DType.Float32 or DType.Float16)))
            {
                Ops.Fill(t, 0f);
                CacheZeroFillBytes += t.Storage.ByteLength;
                return;
            }
            // A head's rows past `from` are contiguous: one fill each (a block-quantized row is whole blocks).
            for (long h = 0; h < heads; h++)
            {
                using Tensor head = t.Narrow(0, h, 1);
                using Tensor tail = head.Narrow(1, from, cells - from);
                Ops.Fill(tail, 0f);
            }
            CacheZeroFillBytes += t.Storage.ByteLength / cells * (cells - from);
        }

        /// <summary>A reset of one active cache tensor: zero (where the backend zeroes reset caches) the cells
        /// <see cref="_cacheTouched"/> positions reach, a ring's whole once they pass its cells. Whether its device copy
        /// stayed (<see cref="ModelBase.ResetCacheTensor"/>).</summary>
        private bool ResetCacheRows(Tensor t)
        {
            if (t == null) return true;
            long cells = t.Sizes[1];
            // A block-quantized cache fills whole (its row ranges are not a fill the backends take).
            if (!ShouldZeroFillCacheTensors || _cacheTouched >= cells || t.ElementType is not (DType.Float32 or DType.Float16))
                return ResetCacheTensor(t, keepDeviceCopy: true);
            if (_cacheTouched > 0)
                for (long h = 0; h < t.Sizes[0]; h++)
                {
                    using Tensor head = t.Narrow(0, h, 1);
                    using Tensor rows = head.Narrow(1, 0, _cacheTouched);
                    Ops.Fill(rows, 0f);
                }
            return ResetCacheTensor(t, keepDeviceCopy: true, zeroFill: false);
        }

        /// <summary>The extra key cache of <paramref name="layer"/> in <paramref name="k"/> (a slot's K array), or null.</summary>
        private protected Tensor ExtraKeyCache(Tensor[][] k, int layer, int rank = 0) => ExtraCacheOf(k, layer, 0, rank);

        /// <summary>Extra cache <paramref name="index"/> of <paramref name="layer"/> (<see cref="ExtraCaches"/>) in
        /// <paramref name="k"/> (a slot's K array): [1, rows, width] on <paramref name="rank"/>, or null.</summary>
        private protected Tensor ExtraCacheOf(Tensor[][] k, int layer, int index, int rank = 0)
        {
            int j = Array.FindIndex(_extraCaches, c => c.Layer == layer && c.Index == index);
            return j < 0 || k == null || k.Length <= TotalLayers + j ? null : k[TotalLayers + j]?[rank];
        }

        private void InitExtraCaches()
        {
            var caches = new System.Collections.Generic.List<(int, int, ExtraCache)>();
            // Draft layers too (GLM-5.3 Flash's NextN block keeps its own pooled indexer rows); no other family's draft layer
            // has one.
            for (int l = 0; l < TotalLayers; l++)
            {
                ExtraCache[] specs = ExtraCaches(l) ?? Array.Empty<ExtraCache>();
                for (int i = 0; i < specs.Length; i++)
                {
                    if (specs[i].Width <= 0 || specs[i].Ratio <= 0)
                        throw new NotSupportedException($"{Config.Architecture} layer {l}: extra cache {i} of width {specs[i].Width} and ratio {specs[i].Ratio}.");
                    caches.Add((l, i, specs[i]));
                }
            }
            _extraCaches = caches.ToArray();
        }

        /// <summary>The stage a layer runs on; draft layers run with the head, on the last stage.</summary>
        private int StageOfLayer(int layer) => layer >= Config.NumLayers ? _mesh.Stages - 1 : _mesh.StageOf(layer);

        /// <summary>
        /// Attention whose query projection also emits a per-head output gate, interleaved per
        /// head as <c>[q_h | gate_h]</c> (Qwen 3.5 / Qwen3-Next): the runtime splits it off and
        /// multiplies the attention output by <c>sigmoid(gate)</c> before the output projection.
        /// </summary>
        protected virtual bool GatedAttentionOutput => false;

        /// <summary>A graph-only family (<see cref="RequiresGraphs"/>) whose attention keys and values differ in width (Raon's
        /// absorbed MLA: 576-wide keys, 512-wide values). The per-op attention paths assume equal widths, so only a family that
        /// never runs them opts in. Default: no.</summary>
        protected virtual bool AllowsUnequalKeyValueDims => false;

        /// <summary>Called once after loading, before the projections fuse: the place to hold a stored matrix in another
        /// format, which the fused ones then have too. Default: nothing.</summary>
        protected virtual void PrepareStoredWeights() { }

        /// <summary>Called once after loading and fusing, before sharding and device residency:
        /// the place to repack or derive weights from their host copies. Default: nothing.</summary>
        protected virtual void PrepareLoadedWeights() { }

        /// <summary>Constraints beyond heads and FFN width that a tensor-parallel degree must meet
        /// (recurrent head counts, ...); each entry names what does not divide. Default: none.</summary>
        protected virtual System.Collections.Generic.IEnumerable<string> ShardingProblems(int degree)
            => Array.Empty<string>();

        /// <summary>Extra replicated weights the per-rank code reads on every rank (Q/K norms):
        /// pre-copied to each rank's device at load. Default: none.</summary>
        protected virtual System.Collections.Generic.IEnumerable<string> ReplicatedLayerWeights(int layer)
            => Array.Empty<string>();

        /// <summary>
        /// The sliding attention window of an attention layer: a query at position p attends the keys at positions
        /// (p - window, p] (llama.cpp's LLAMA_SWA_TYPE_STANDARD: a key is masked when p_query - p_key &gt;= window); 0 for
        /// full causal attention (the default). The layer keeps a ring of the window plus a prompt step's rows
        /// (StandardDecoderModel.SlidingRings.cs): linear until a slot's positions reach it, where each step reads only the cells
        /// its rows' windows reach (the graph path's cache window starts below the first row's window, or masks the band over a
        /// capacity window; the per-op path's kernels start there), then the whole ring under the mask of the positions its
        /// cells hold.
        /// </summary>
        protected virtual int SlidingWindow(int layer) => 0;

        /// <summary>
        /// The per-head attention sinks of attention layer <paramref name="layer"/> (GPT-OSS's <c>attn_sinks.weight</c>, F32
        /// [heads]): one more logit in each query's softmax that weighs no value (ggml_flash_attn_ext_add_sinks:
        /// w_k = exp(s_k) / (exp(sink_h) + sum_j exp(s_j))), or null (the default). Under tensor parallelism the sinks split by
        /// heads with the queries. Graph-only (<see cref="RequiresGraphs"/>): the per-op attention has no sinks.
        /// </summary>
        protected virtual string AttentionSinksWeight(int layer) => null;

        /// <summary>
        /// Whether every attention layer's projections carry biases (GPT-OSS): <c>attn_q</c>, <c>attn_k</c> and <c>attn_v</c>
        /// (fused at load into <c>attn_qkv.bias</c> where their weights fuse) add theirs to their products, and
        /// <c>attn_output.bias</c> joins the output projection once (after a tensor-parallel reduce). Graph-only
        /// (<see cref="RequiresGraphs"/>). Default: no.
        /// </summary>
        protected virtual bool AttentionProjectionsHaveBiases => false;

        /// <summary>
        /// The per-op counterpart of <see cref="EmitAttentionOutput"/>: what a family applies to the attention result
        /// <paramref name="attn"/> [tokens, LocalHeads * ValueDim] of <paramref name="scope"/>'s rank before the output
        /// projection, given the layer's normed input <paramref name="input"/> [tokens, hidden]. Returns the result (it may be
        /// <paramref name="attn"/> changed in place, or a new tensor, the caller then disposing <paramref name="attn"/>).
        /// Default: nothing.
        /// </summary>
        protected virtual Tensor GateAttentionOutput(RankScope scope, int layer, Tensor input, Tensor attn) => attn;

        /// <summary>A family's extra per-head weights of an attention layer whose output rows follow the query heads (a head-wise
        /// output gate's projection, one row per head): under tensor parallelism they shard by contiguous head blocks as the
        /// query does, so each rank reads its own heads' rows. Default: none.</summary>
        protected virtual System.Collections.Generic.IEnumerable<string> HeadParallelLayerWeights(int layer)
            => Array.Empty<string>();

        /// <summary>The weight of a norm the token mixer's output takes before it joins the residual stream (a "sandwich" block:
        /// LFM2/LFM3's post_attention_norm), or null (the default). Both paths apply it after a tensor-parallel reduce.</summary>
        protected virtual string MixerPostNormWeight(int layer) => null;

        /// <summary>The weight of a norm the feed-forward's output takes before it joins the residual stream (LFM2/LFM3's
        /// post_ffw_norm), or null (the default). The per-op path then runs the feed-forward without its fused residual.</summary>
        protected virtual string FfnPostNormWeight(int layer) => null;

        /// <summary>The epsilon of <paramref name="layer"/>'s post-norm at <paramref name="site"/> (<see cref="MixerPostNormWeight"/>,
        /// <see cref="FfnPostNormWeight"/>), on every path: the graph's <see cref="EmitBlockOutput"/>, the per-op layer and the
        /// tensor-parallel layer. Default the model's <c>Config.Eps</c>; Muse-Glimmer's post norms take 1e-8.</summary>
        protected virtual float PostNormEps(int layer, BlockSite site) => Config.Eps;

        /// <summary>
        /// The head's logit multiplier: every logit the head returns is multiplied by it, before <see cref="FinalLogitSoftcap"/>
        /// (Muse-Glimmer's <c>logit_scale</c>). 1 (the default), or not positive: none. The runtime applies the transform on
        /// every path that returns logits (the graph's last-row, all-row and multi-sequence heads, the tensor-parallel
        /// vocabulary-split head, the per-op head), so the logits, the log-probabilities and the sampler see it; a head that
        /// returns greedy ids (<see cref="TensorSharp.Graph.GraphCapabilities.GreedyIdOutputs"/>) and the speculators' draft
        /// heads read the raw logits, whose order the transform keeps.
        /// </summary>
        protected virtual float LogitScale => 1f;

        /// <summary>The head's tanh softcap: logits become <c>cap * tanh(logits / cap)</c>, after <see cref="LogitScale"/>
        /// (Muse-Glimmer's and Gemma 4's <c>final_logit_softcapping</c>). 0 (the default), or negative: none.</summary>
        protected virtual float FinalLogitSoftcap => 0f;

        /// <summary>The per-op counterpart of <see cref="EmitLogitTransform"/>: <see cref="LogitScale"/>, then
        /// <see cref="FinalLogitSoftcap"/>, on <paramref name="logits"/> in place (llama.cpp's and the legacy Muse-Glimmer head's
        /// order of operations: a scale, then a scale by 1/cap, tanh and a scale by cap).</summary>
        private void ApplyLogitTransform(Tensor logits)
        {
            float scale = LogitScale, cap = FinalLogitSoftcap;
            if (scale > 0f && scale != 1f)
                Ops.Mul(logits, logits, scale);
            if (cap > 0f)
            {
                Ops.Mul(logits, logits, 1f / cap);
                Ops.Tanh(logits, logits);
                Ops.Mul(logits, logits, cap);
            }
        }

        /// <summary>
        /// The per-op counterpart of <see cref="EmitStreamInput"/>: what a family applies, in place, to the embedded rows
        /// <paramref name="embedded"/> [rows, hidden] (media rows already injected) before the first layer reads them, on a path
        /// that does not run as a graph (a declined executor, a multi-node pipeline's first stage, the per-op tensor-parallel
        /// layers). Muse-Glimmer's weightless input RMSNorm; Gemma 4's sqrt(hidden) scale. Default: nothing.
        /// </summary>
        protected virtual void ApplyStreamInput(Tensor embedded) { }

        // ---------------------------------------------------------------- geometry

        protected int KeyDim => _keyDim;
        protected int ValueDim => _valueDim;

        private int _shardDegree = 1;
        private int _shardRankOffset;

        /// <summary>The degree weights are sharded by: the stage's tensor-parallel degree, or a
        /// distributed group's global degree (this process then holds ranks
        /// [<see cref="ShardRankOffset"/>, +TensorParallel) of it).</summary>
        protected int ShardDegree => _shardDegree;

        /// <summary>The global shard index of this process's first local rank.</summary>
        protected int ShardRankOffset => _shardRankOffset;

        /// <summary>The device mesh (stages x tensor-parallel ranks) this model runs on.</summary>
        internal DeviceMesh Mesh => _mesh;

        /// <summary>The K caches as [layer][rank], for tests that check placement.</summary>
        internal Tensor[][] KeyCachesForTests => _cacheK;
        internal Tensor[][] ValueCachesForTests => _cacheV;

        /// <summary>The ggml type a loaded quantized weight is held in (-1: not a quantized weight).</summary>
        internal int QuantizedWeightTypeForTests(string name) => _quantWeights.TryGetValue(name, out QuantizedWeight w) ? w.GgmlType : -1;

        /// <summary>The per-tensor output scale of a loaded quantized weight (an NVFP4 .scale sidecar; 1 without one).</summary>
        internal float QuantizedWeightScaleForTests(string name) => _quantWeights.TryGetValue(name, out QuantizedWeight w) ? w.Scale : float.NaN;

        /// <summary>The key a loaded quantized weight's device copies are found by, and its bytes (zero: not a quantized weight).</summary>
        internal (IntPtr Key, long Bytes) QuantizedWeightKeyForTests(string name)
            => _quantWeights.TryGetValue(name, out QuantizedWeight w) ? (w.CacheKey, w.RawBytes) : (IntPtr.Zero, 0);

        /// <summary>Placement summary, e.g. "2 whole-layer stages x tensor parallel 2 = 4 devices".</summary>
        public string PlacementDescription => _mesh?.Describe() ?? "not initialized";

        /// <summary>One rank of one stage, as the per-rank code sees it.</summary>
        protected sealed class RankScope
        {
            internal RankScope(int stage, int rank, int degree, IAllocator allocator, int localHeads, int localKvHeads)
            {
                Stage = stage;
                Rank = rank;
                Degree = degree;
                Allocator = allocator;
                LocalHeads = localHeads;
                LocalKvHeads = localKvHeads;
            }

            public int Stage { get; }
            public int Rank { get; }
            /// <summary>Tensor-parallel degree of the stage (1 = the whole layer on one device).</summary>
            public int Degree { get; }
            public IAllocator Allocator { get; }
            public int LocalHeads { get; }
            public int LocalKvHeads { get; }
        }

        /// <summary>Absolute positions of the tokens of one forward.</summary>
        protected readonly struct TokenPositions
        {
            private readonly int[] _explicit;

            private TokenPositions(int start, int count, int[] explicitPositions, int ropeDelta = 0, int[] table = null)
            {
                Start = start;
                Count = count;
                _explicit = explicitPositions;
                RopeDelta = ropeDelta;
                Table = table;
            }

            public static TokenPositions Contiguous(int start, int count) => new(start, count, null);
            /// <summary>Per-row rotary positions (a batched step: each sequence's KV index plus its delta).</summary>
            public static TokenPositions Explicit(int[] positions) => new(0, positions.Length, positions);

            /// <summary>The same rows rotated at KV index + <paramref name="delta"/>, or by the (T,H,W)
            /// rows of <paramref name="table"/> (multi-axis rotary).</summary>
            public TokenPositions WithRotary(int delta, int[] table) => new(Start, Count, _explicit, delta, table);

            /// <summary>KV index of the first row of a contiguous run (one sequence).</summary>
            public int Start { get; }
            public int Count { get; }
            public bool IsContiguous => _explicit == null;
            /// <summary>Rotary position minus KV index for a contiguous run (0 without a position table).</summary>
            public int RopeDelta { get; }
            /// <summary>Flat (T,H,W) rotary positions of these rows, or null (every axis at this[t]).</summary>
            public int[] Table { get; }
            /// <summary>The rotary position of a row.</summary>
            public int this[int token] => _explicit?[token] ?? Start + token + RopeDelta;

            /// <summary>Positions repeated for each of <paramref name="heads"/> heads, token-major,
            /// as Ops.RoPEEx reads them.</summary>
            public int[] PerHead(int heads)
            {
                var result = new int[Count * heads];
                for (int t = 0; t < Count; t++)
                {
                    int p = this[t];
                    for (int h = 0; h < heads; h++)
                        result[t * heads + h] = p;
                }
                return result;
            }
        }

        private static int ResolvePositiveEnv(string name, int fallback)
        {
            string raw = Environment.GetEnvironmentVariable(name);
            return !string.IsNullOrWhiteSpace(raw) && int.TryParse(raw, out int v) && v > 0 ? v : fallback;
        }

        // ---------------------------------------------------------------- initialization

        /// <summary>
        /// Build the device mesh, load, fuse, shard and place the weights and allocate the KV
        /// caches. Call once from the family constructor, after <see cref="ModelBase.Config"/>
        /// (heads, KV heads, layers) and the tokenizer are set.
        /// </summary>
        /// <param name="executionIdentity">Everything that must agree across the nodes of a
        /// multi-node layer split (hyperparameters, KV dtype); hashed by ModelBase.</param>
        protected void InitializeDecoder(int keyDim, int valueDim, string executionIdentity)
        {
            if (keyDim != valueDim && !AllowsUnequalKeyValueDims)
                throw new NotSupportedException($"{Config.Architecture}: the shared decoder runtime needs equal key/value head dims, got {keyDim}/{valueDim}.");
            _keyDim = keyDim;
            _valueDim = valueDim;
            // The runtime's per-op paths interleave host writes (positions, decode rotary and
            // norms, paged-attention results, stage transfers, host experts) with device
            // kernels. Metal's lazy-sync drains device work before host READS but has no
            // host-WRITE barrier, so a later kernel can run against a stale device copy:
            // measured on an M5 Pro, the per-family Mistral 3 forward this replaced was
            // non-deterministic on ggml_metal (two identical runs 6.5e-2 apart, 8.9e-2 from the
            // managed reference) and exact with it off (9e-4 from the reference, like
            // hunyuan-dense). Gemma 4 and DiffusionGemma make the same call for the same
            // reason. Process-wide; the next model's GgmlContext re-enables it.
            if (_backend == BackendType.GgmlMetal && GgmlBasicOps.GetAsyncCompute())
                GgmlBasicOps.SetAsyncCompute(false);
            System.Threading.Tasks.Task prefault = null, kernels = null;
            TensorSharp.Runtime.StartupTimeline.Lap("family configuration and tokenizer");
            try
            {
                BuildAttentionGeometry();
                BuildBlockLayout();
                DetectRecurrentLayers();
                bool multiDevice = _requestedStages > 1 || _requestedTensorParallel > 1 || LayerSplitGroup != null;
                // The model-aligned KV default must not depend on placement: a multi-device
                // mesh resolves it from the whole checkpoint's metadata (a stage loads only
                // its own layers), a single device from its loaded weights, as before.
                if (multiDevice)
                    ApplyModelAlignedKvCacheDefaultFromMetadata();
                var phases = System.Diagnostics.Stopwatch.StartNew();
                // The eagerly loaded tensors' page-cache warm-up runs while the devices are made (GLM-5.3 Flash UD-Q3_K_XL,
                // direct CUDA over four A40s, cold: 8.8 GiB read in 1.5 s beside a 0.5 s mesh, ready 0.55 s sooner).
                prefault = StartWeightPrefault();
                BuildMesh(executionIdentity);
                ValidateSharedKvStages();
                double meshSeconds = phases.Elapsed.TotalSeconds;
                TensorSharp.Runtime.StartupTimeline.Lap("devices");
                JoinWeightPrefault(prefault);
                prefault = null;
                TensorSharp.Runtime.StartupTimeline.Lap("weights: page-cache warm-up joined");
                LoadWeights();
                TensorSharp.Runtime.StartupTimeline.Lap("weights: tensors mapped and read");
                PrepareStoredWeights();
                FuseProjections();
                TensorSharp.Runtime.StartupTimeline.Lap("weights: projections fused");
                DetectMoeLayers();
                StartExpertPrefetch();
                TensorSharp.Runtime.StartupTimeline.Lap("weights: expert layers found, their read-ahead started");
                // Families reshape loaded weights here, while every host copy still exists:
                // residency below may release them (direct and GGML CUDA preloads).
                PrepareLoadedWeights();
                // The bytes of what was fused, here and by the family, all together; a device that takes them from the files
                // leaves them there (UploadDeviceWeights).
                if (!UploadsFusedWeightsFromTheFiles) CompleteFusionCopies();
                TensorSharp.Runtime.StartupTimeline.Lap("weights: family reshapes, fused bytes");
                if (!multiDevice)
                    ApplyModelAlignedKvCacheDefault(_quantWeights);
                if (_mesh.TensorParallel > 1)
                {
                    // Which layers' experts the host serves beside the ranks, before the sharding keeps their stacks whole.
                    PlanTensorParallelExpertPlacement();
                    ShardForMesh();
                }
                // A tensor executor's residency uploads every expert member the plan does not leave on the host.
                if (!IsGgmlBackend)
                    PlanExpertPlacement();
                double weightsSeconds = phases.Elapsed.TotalSeconds;
                TensorSharp.Runtime.StartupTimeline.Lap("weights: shards and explicit placement");
                // The devices' lazily loaded kernel modules load beside the weight upload (GLM-5.3 Flash, direct CUDA over four
                // A40s: 153-175 ms a device that the warm-up's first stage runs spent one device after another).
                kernels = StartKernelPreload();
                PrepareResidency();
                JoinKernelPreload(kernels);
                kernels = null;
                double residencySeconds = phases.Elapsed.TotalSeconds;
                TensorSharp.Runtime.StartupTimeline.Lap("weights resident (kernel modules beside)");

                int maxContext = ResolveConfiguredContextLength();
                _plannedCacheCells = InitialCacheLengthForTests.Value ?? ResolveInitialCacheAllocationLength(maxContext);
                int initial = PrimaryCacheAllocationLength(_plannedCacheCells, maxContext);
                if (initial < maxContext)
                    Console.WriteLine($"Initial {_backend} KV cache allocation: {initial} tokens (grows on demand up to {maxContext}).");
                InitCaches(initial, maxContext);
                InitRecurrentStates();
                double cachesSeconds = phases.Elapsed.TotalSeconds;
                TensorSharp.Runtime.StartupTimeline.Lap("caches and recurrent states");
                if (IsGgmlBackend)
                {
                    PlanExpertPlacement();
                    MarkWholeLayerPromptConveyor();
                    UploadDeviceWeights();
                    // With the device's weights and caches in place: the tiered layers' stacks their prompt spans stream from, where
                    // the stream fits beside what the runtime still allocates - the placement plan's reserve for the step graphs, the
                    // caches' growth and the driver (ExpertPlacementPlanner.DeviceScratchBytes, which the tiers were sized to leave).
                    if (_mesh.Stages <= 1 && _mesh.TensorParallel <= 1)
                        LockTieredStacksForPromptStreaming(Config.Architecture, Math.Min(PromptChunkTokens, MaxSequenceStepRows), ExpertsUsed,
                            TierStreamLockReserveForTests.Value ?? ExpertPlacementPlanner.DeviceScratchBytes);
                }
                RefuseHostServedExpertScales();
                double expertsSeconds = phases.Elapsed.TotalSeconds;
                TensorSharp.Runtime.StartupTimeline.Lap("expert plan and device uploads");
                StartHostWarm();
                PreReplicateNormWeights();
                // A multi-node pipeline's nodes agree whether its prompts pipeline over them (PipelinedPrompt.cs).
                AgreeOnNodePipelinedPrompts();
                Console.WriteLine($"  Placement: {_mesh.Describe()} (shared decoder runtime).");
                Console.WriteLine($"  Load phases: devices {meshSeconds:F1}s, weights mapped and read {weightsSeconds - meshSeconds:F1}s, " +
                    $"resident {residencySeconds - weightsSeconds:F1}s, caches {cachesSeconds - residencySeconds:F1}s" +
                    (expertsSeconds - cachesSeconds >= 0.05 ? $", plan and file uploads {expertsSeconds - cachesSeconds:F1}s" : "") +
                    $", the rest {phases.Elapsed.TotalSeconds - expertsSeconds:F1}s.");
                if (_mesh.Stages > 1 && _mesh.TensorParallel > 1)
                    Console.WriteLine($"  Stage collectives: {_mesh.DescribeCollectives()}.");
                TensorSharp.Runtime.StartupTimeline.Lap("the rest of the decoder's load");
            }
            catch
            {
                JoinWeightPrefault(prefault, quiet: true);
                JoinKernelPreload(kernels, quiet: true);
                StopExpertPrefetch();
                // A Bonsai2 load releases what it owns without virtual dispatch into a subclass whose constructor has
                // not finished, and each object independently: a missing native reset export must neither hide the
                // load error nor leak the transcoded weights and their registered transforms.
                if (HasBonsaiCheckpointMetadata)
                    CleanUpFailedBonsaiConstruction(ReleaseDecoderResources, () => base.Dispose());
                else
                    Dispose();
                throw;
            }
        }

        /// <summary>The tokens of the step being embedded (every sequence's rows, in row order), for a family whose
        /// layers read more than the embedding (Flash Next's per-layer n-gram rows).</summary>
        protected int[] StepTokens { get; private set; }

        /// <summary>A plain prompt's steps of one sequence overlap on the device (<see cref="IGraphExecutor.OverlapSteps"/>): each
        /// step's run returns with its work queued while the host embeds, traces and builds the next. Off by default: a family
        /// opts in once its prompt path between steps is known to read nothing back from the device unwaited (every host read,
        /// buffer release and upload waits for the queued work first).</summary>
        protected virtual bool OverlapsPromptSteps => false;

        /// <summary>Tests: prompt steps run one after another even where the family overlaps them.</summary>
        internal bool PromptOverlapDisabledForTests { get; set; }

        private bool OverlapPromptSteps => OverlapsPromptSteps && !PromptOverlapDisabledForTests;

        /// <summary>A family whose prompt steps overlap (<see cref="OverlapsPromptSteps"/>) embeds them on the host on ggml-cuda
        /// and ggml-vulkan too: the device lookup was a graph of its own whose download waited for the step before it.</summary>
        protected override bool EmbedsPromptRowsOnHost => OverlapsPromptSteps && _backend is BackendType.GgmlCuda or BackendType.GgmlVulkan;

        /// <summary>
        /// The direct-CUDA startup warmup prefills 64 tokens, past the CUDA graph executor's decode-size products (up to 32 rows:
        /// the row-invariant decode kernels of the K-quants, Q8_0, IQ4_XS and the IQ2 / IQ3 formats). The shared 32 had run
        /// those alone, so the prompt route (the F16 tensor-core GEMM over dequantized weights) was first used by the first
        /// request: Muse-Glimmer-30B UD-IQ2_XXS's first 53-token prompt step took 360.9 ms against 262.9 after a 64-token
        /// warmup, and the later prompts' 242-247 ms either way (RTX PRO 4500 Blackwell). TS_PREFILL_WARMUP_LEN still
        /// overrides it.
        /// </summary>
        protected override int NativeCudaPrefillWarmupLength => Math.Max(base.NativeCudaPrefillWarmupLength, 64);

        private Tensor EmbedStep(int[] tokens)
        {
            BeginEmbeddingStep(tokens);
            // A tensor-parallel prompt step's rows go into a step-sized buffer kept from step to step (StepRowBuffer).
            if (!_rankGraphs || !IsGgmlBackend || tokens.Length <= SmallChunkRows) return Embedding(tokens);
            Tensor into = StepRowBuffer(StepRows.Embedded, _allocator, tokens.Length, Config.HiddenSize);
            Tensor rows = EmbeddingInto(tokens, into);
            if (ReferenceEquals(rows, into)) HostWritten(rows);
            else into.Dispose();
            return rows;
        }

        private void BeginEmbeddingStep(int[] tokens)
        {
            StepTokens = tokens;
            _visionRows = null;   // the vision rows a forward opens its masks for are its own (InjectMedia)
            _injectedRows = null;
        }

        // A layer without ffn_gate_up runs ffn_gate and ffn_up as two products on every path (graph
        // SwigluSplit, per-op, tensor-parallel shards), so a mixed-quant pair stays in its own types
        // where fusing it would requantize: IQ2_XXS/IQ2_XS/IQ1_S pairs (no importance matrix), and on
        // MLX every mixed pair (a requantized side reads more bits a weight and rounds twice).
        protected override bool SupportsSplitGateUpFfn => true;
        protected override bool SplitsMixedGateUpOnMlx => true;

        private void FuseProjections()
        {
            // The fusions' bytes are read together, by several workers, once the family has reshaped its weights too, or left in
            // the files for the device's upload to read (ModelBase.BeginFusionCopies).
            BeginFusionCopies();
            try
            {
                int fusedQkv = 0;
                for (int l = 0; l < TotalLayers; l++)
                {
                    if (OwnsLayer(l) && PhysicalLayer(l) == l && FusesQkv(l) && TryFuseQkvWeights(l))
                        fusedQkv++;
                }
                if (fusedQkv > 0)
                    Console.WriteLine($"  Fused projections: {fusedQkv} QKV");
                if (AttentionProjectionsHaveBiases)
                    FuseProjectionBiases();
                FuseGateUpWeights();
            }
            catch
            {
                // The load is failing: the listed copies are not made (the model is disposed with its buffers).
                AbandonFusionCopies();
                throw;
            }

            _qkvFused = new bool[TotalLayers];
            _gateUpFused = new bool[TotalLayers];
            for (int l = 0; l < TotalLayers; l++)
            {
                _qkvFused[l] = HasWeight(LayerName(l, "attn_qkv.weight"));
                _gateUpFused[l] = HasWeight(LayerName(l, "ffn_gate_up.weight"));
            }
        }

        /// <summary>
        /// A biased family's (<see cref="AttentionProjectionsHaveBiases"/>) Q, K and V biases as one [q | k | v] bias,
        /// <c>attn_qkv.bias</c>, where their weights fused into <c>attn_qkv.weight</c>: the fused product adds it once. Every
        /// attention layer this process owns must carry its biases, refused at load rather than at the first step.
        /// </summary>
        private void FuseProjectionBiases()
        {
            for (int l = 0; l < TotalLayers; l++)
            {
                if (!OwnsLayer(l) || !IsAttentionLayer(l) || PhysicalLayer(l) != l) continue;
                string q = LayerName(l, "attn_q.bias"), k = LayerName(l, "attn_k.bias"), v = LayerName(l, "attn_v.bias");
                string output = LayerName(l, "attn_output.bias");
                if (!_weights.ContainsKey(output))
                    throw new InvalidOperationException($"{Config.Architecture} layer {l} is missing '{output}'.");
                foreach (string bias in SharesKv(l) ? new[] { q } : new[] { q, k, v })
                    if (!_weights.ContainsKey(bias))
                        throw new InvalidOperationException($"{Config.Architecture} layer {l} is missing '{bias}'.");
                if (!HasWeight(LayerName(l, "attn_qkv.weight"))) continue;
                Tensor qb = _weights[q], kb = _weights[k], vb = _weights[v];
                long qn = qb.ElementCount(), kn = kb.ElementCount(), vn = vb.ElementCount();
                string fused = LayerName(l, "attn_qkv.bias");
                var t = new Tensor(AllocatorForWeight(fused), DType.Float32, qn + kn + vn);
                using (Tensor flat = qb.View(qn)) using (Tensor to = t.Narrow(0, 0, qn)) Ops.Copy(to, flat);
                using (Tensor flat = kb.View(kn)) using (Tensor to = t.Narrow(0, qn, kn)) Ops.Copy(to, flat);
                using (Tensor flat = vb.View(vn)) using (Tensor to = t.Narrow(0, qn + kn, vn)) Ops.Copy(to, flat);
                _weights[fused] = t;
                foreach (string bias in new[] { q, k, v })
                {
                    _weights[bias].Dispose();
                    _weights.Remove(bias);
                }
            }
        }

        /// <summary>Whether <paramref name="layer"/>'s Q, K and V projections may fuse into one product at load: they read the
        /// same input. Inkling 2's full-attention layers (and every layer in a later loop pass) read three different inputs.
        /// Default: yes.</summary>
        protected virtual bool FusesQkv(int layer) => true;

        protected bool HasWeight(string name) =>
            _quantWeights.ContainsKey(name) || _weights.ContainsKey(name) ||
            _tpQuantWeights.ContainsKey(name) || _tpWeights.ContainsKey(name);

        /// <summary>Whether the model holds a weight of this name, sharded or not (tests).</summary>
        internal bool HasWeightForTests(string name) => HasWeight(name);

        protected bool OwnsLayer(int layer) => LayerPlacement == null || LayerPlacement.Owns(PlacementLayer(layer));

        // ---------------------------------------------------------------- KV caches

        /// <summary>Tests: what <see cref="ModelBase.ResolveInitialCacheAllocationLength(int, int)"/> answers for the models
        /// constructed on this flow (it reads MAX_CONTEXT from the environment, which tests do not set: an explicit window
        /// answers the whole window).</summary>
        internal static readonly System.Threading.AsyncLocal<int?> InitialCacheLengthForTests = new();

        /// <summary>
        /// The primary cache's cells at load. A unified model serves every request in a slot of its own
        /// (<see cref="EnsureSequenceSlot"/>), and the primary serves only the warm-up and the paths outside the scheduler, growing
        /// on demand (<see cref="EnsureCacheCapacity"/>). Where recorded steps bind slots (<see cref="SlotBoundPolicies"/>, the
        /// CUDA executor) and where the executor keeps device copies apart from the host tensors (<see cref="KeepsSlotMirrors"/>:
        /// ggml_cuda, ggml_vulkan) it starts at a fresh slot's size, and MAX_CONTEXT bounds the window without committing it.
        /// Allocated at an explicit 131,072-token window, Qwen3.8-27B's primary held 8.5 GB no request used (26,297 against
        /// 19,769 MiB at 32,768 tokens), and a 24 or 32 GB card then had no room for a 47K-token request's slot (CUDA error 2,
        /// HTTP 500; issue #376); on ggml_cuda the load's warm-up bound the primary whole, 2,760 MiB of a 24 GB card for Gemma 4
        /// 26B-A4B, and the third 128K-token prompt found no room for its slot. An explicit TS_KV_INITIAL_TOKENS
        /// (<paramref name="initial"/> holds it) bounds it but never makes it larger than a fresh slot: the issue #383
        /// configuration's TS_KV_INITIAL_TOKENS=8192 held an 8,192-cell primary (730 MiB of Qwen3.8-27B's F16 K/V and states)
        /// no request ran in. Elsewhere (Metal, whose caches are the host tensors, committed as they are written; the CPUs; a
        /// placement whose requests run on the primary) it takes <paramref name="initial"/>.
        /// </summary>
        private int PrimaryCacheAllocationLength(int initial, int maxContext)
        {
            if (LayerSplitGroup != null || !(SlotBoundPolicies || (KeepsSlotMirrors && !(_tpGroup?.NodeCount > 1))))
                return initial;
            return Math.Max(1, Math.Min(Math.Min(maxContext, FreshSlotTokens), initial));
        }

        /// <summary>The cells the load would have given the primary cache (<see cref="PrimaryCacheAllocationLength"/>'s first
        /// answer: an explicit window whole), which the expert placement keeps room for beside the experts
        /// (<see cref="CacheBytes"/>): a request at that window takes them in a slot of its own.</summary>
        private int _plannedCacheCells;

        /// <summary>The executor binds host tensors into device copies of their own (ggml_cuda, ggml_vulkan): what a cache holds on
        /// the device is a mirror, made when a graph first binds it.</summary>
        private bool KeepsSlotMirrors => GraphExecutor is { Capabilities: { BindsHostPointers: true, SeparateDeviceCopies: true } };

        /// <summary>The primary cache's cells, whichever cache is active (tests).</summary>
        internal int PrimaryCacheCapacityForTests => _activeKey == null ? _cacheCapacity : _primary?.Capacity ?? 0;

        private void InitCaches(int initial, int maxContext)
        {
            _maxContextLength = maxContext;
            _cacheCapacity = initial;
            InitExtraCaches();
            InitRingCaches();
            (_cacheK, _cacheV) = AllocateCaches(initial);
            _cacheSeqLen = 0;
            _cacheReached = 0;
            _cacheTouched = 0;
        }

        /// <summary>
        /// Positions [0, this) of the active cache may hold rows written since its last zero (every write past them grows the
        /// cache's reach through <see cref="EnsureCacheCapacity"/> first); a reset zeroes only those. Zeroed whole, the pure-C#
        /// backend's full-context cache (262,144 cells: DiffusionGemma's five global layers alone are gigabytes) cost every new
        /// prompt over a second. A cache whose writes were not followed (a slot the active fields never held) is
        /// <see cref="int.MaxValue"/>: all of it.
        /// </summary>
        private int _cacheTouched;

        private void EnsureCacheCapacity(int required)
        {
            if (required > _cacheTouched) _cacheTouched = required;
            if (required <= _cacheCapacity)
                return;
            if (required > _maxContextLength)
                throw new InvalidOperationException($"Requested sequence length {required} exceeds configured max context {_maxContextLength}.");
            SyncActiveToHost();
            ClearGraphCache();
            int capacity = Math.Max(_cacheCapacity, 1);
            while (capacity < required)
                capacity = Math.Min(_maxContextLength, capacity * 2);
            for (int l = 0; l < _cacheK.Length; l++)
            {
                if (_cacheK[l] == null) continue;
                for (int r = 0; r < _mesh.TensorParallel; r++)
                {
                    if (_cacheK[l][r] == null) continue;   // a rank that does not run this entry (a draft layer off rank 0)
                    _cacheK[l][r] = Grow(_cacheK[l][r], NewCacheTensor(l, r, capacity, value: false));
                    if (_cacheV[l]?[r] != null) _cacheV[l][r] = Grow(_cacheV[l][r], NewCacheTensor(l, r, capacity, value: true));
                }
            }
            _cacheCapacity = capacity;
            NoteShareCapacity(_cacheK, capacity);   // the arrays are the same objects, their tensors larger
            Console.WriteLine($"Expanded {Config.Architecture} attention cache to {capacity} tokens.");
        }

        private Tensor Grow(Tensor old, Tensor grown)
        {
            // A ring past its first lap moves whole (its cells keep their positions: both have the ring's cells).
            int rows = (int)Math.Min(_cacheSeqLen, old.Sizes[1]);
            if (rows > 0)
            {
                using Tensor src = old.Narrow(1, 0, rows);
                using Tensor dst = grown.Narrow(1, 0, rows);
                Ops.Copy(dst, src);
            }
            InvalidateTensorDeviceCache(old);
            old.Dispose();
            return grown;
        }

        private System.Collections.Generic.IEnumerable<Tensor> AllCacheTensors(Tensor[][] caches)
        {
            if (caches == null) yield break;
            foreach (Tensor[] layer in caches)
                if (layer != null)
                    foreach (Tensor t in layer)
                        if (t != null) yield return t;
        }

        public override void PrepareForPrefill(int requiredContextTokens) => EnsureCacheCapacity(requiredContextTokens);

        protected override void ResetKVCacheCore()
        {
            PrepareWrite(_cacheK, 0);   // every row is rewritten: the checkpoints over them go first
            _verifyRows = 0;   // the state is reset; nothing to settle
            DropReplaysOf(_cacheK, _recurrentPrimary);
            _draftStart = 0;
            _draftFollowed = -1;
            _ropeOffsets = [];
            _pendingPositionTable = null;
            _replaySkipped.Clear();
            _cacheSeqLen = 0;
            _cacheReached = 0;
            _statesAhead = false;
            _linearTicks = _attnTicks = _normTicks = _embTicks = _lmHeadTicks = _logitsCopyTicks = 0;
            _forwardCount = 0;
            _forwardSw.Reset();
            // Rows past the length are masked out of every read: the device copies stay (no re-upload on the next step).
            // Where the backend zeroes a reset cache, only the rows written since its last zero are (the rest still are).
            bool kept = true;
            foreach (Tensor t in AllCacheTensors(_cacheK)) kept &= ResetCacheRows(t);
            foreach (Tensor t in AllCacheTensors(_cacheV)) kept &= ResetCacheRows(t);
            _cacheTouched = 0;
            kept &= ResetStatesInPlace(_recurrentPrimary);
            // Rows past the length are dead and the states were rewritten on the host.
            _cacheDeviceDirty = false;
            // The caches and states kept their device copies, the bindings the cached graphs read: the graphs replay for the
            // next sequence, as a pooled slot's do (NewSlot); the steps kept to advance on them went above (DropReplaysOf).
            // Cleared, the CLI's every request rebuilt its prompt and first decode programs (DeepSeek V4.1 --tp 4: four rank
            // graphs, ~0.5 s of a 512-token prompt and ~150 ms each of the first three decode steps).
            if (!kept) ClearGraphCache();
        }

        /// <summary>
        /// The active cache goes back to its first <paramref name="tokenCount"/> rows. The rows past them are masked out of every
        /// read and written again before they count, so a cache stays wherever its newest bytes are, its device copies and the
        /// graphs that bind them with it; only the steps kept to advance on it go, as at its reset. It had gone to the host, every
        /// cached graph of every request been dropped, and the cache come back whole with the next step: 0.2 s of a new chat's
        /// 0.5 s first token on Gemma 4 26B-A4B (357 MB of rings, an A40), for the four tokens its prompt had in common with
        /// another chat's.
        /// </summary>
        protected override void TruncateKVCacheCore(int tokenCount)
        {
            // The checkpoints past the new length go first: the rows from it on are written again.
            PrepareWrite(_cacheK, tokenCount);
            // States that go back to their start are cleared on the host: what binds them goes, the rows come along.
            bool statesReset = _anyRecurrent && tokenCount == 0 && _cacheSeqLen != 0;
            if (statesReset)
            {
                SyncActiveToHost();
                ClearGraphCache();
            }
            else DropReplaysOf(_cacheK, _recurrentPrimary);
            if (tokenCount < _draftFollowed) _draftFollowed = -1;   // the rows the draft layer followed are rewritten
            if (_anyRecurrent && tokenCount != _cacheSeqLen)
            {
                // A family whose states keep a rewind (LayerStatesKeepTruncation: states addressed by position) keeps them.
                if (tokenCount != 0 && !StatesKeepTruncation(_cacheSeqLen, tokenCount, ActiveReached))
                    throw new NotSupportedException(
                        $"{Config.Architecture} has recurrent layers: its cache truncates only to its length or to zero, not {tokenCount}.");
                if (tokenCount == 0) ResetRecurrentPrimary();
            }
            if (tokenCount != _cacheSeqLen && !RingsKeepTruncation(ActiveReached, tokenCount))
                throw new NotSupportedException(
                    $"{Config.Architecture}: its sliding-window rings overwrote positions a {tokenCount}-token history reads (length {_cacheSeqLen}, " +
                    $"written up to {ActiveReached}).");
            if (tokenCount != _cacheSeqLen && ReplaySkipBlocks(_replaySkipped, tokenCount))
                throw new NotSupportedException(
                    $"{Config.Architecture}: a {tokenCount}-token history's window reaches positions its row replay skipped.");
            TrimReplaySkipped(_replaySkipped, tokenCount);
            _ropeOffsets = OffsetsUpTo(_ropeOffsets, tokenCount);
            NoteActiveRewind(tokenCount);
            base.TruncateKVCacheCore(tokenCount);
            if (!statesReset) return;
            foreach (Tensor t in AllCacheTensors(_cacheK)) InvalidateTensorDeviceCache(t);
            foreach (Tensor t in AllCacheTensors(_cacheV)) InvalidateTensorDeviceCache(t);
        }

        // ---- K/V snapshots: every layer's, every rank's rows, in (layer, rank) order. A plain
        // linear GQA cache (row == absolute position, no window, no recurrent state), so a
        // snapshot restores exactly what a fresh prefill writes. The fingerprint carries the
        // mesh shape: a TP=2 snapshot holds half-head rows and must never reach a TP=1 cache.

        // Ring caches (sliding-window layers past their first lap) are not position-addressed pages.
        // Extra caches (QSA's indexer keys, compressed rows) are not in the transferred pages either.
        public override bool SupportsKVStateSnapshot => LayerSplitGroup == null && _cacheK != null && !_anyRecurrent
            && !HasRingCaches && _extraCaches.Length == 0;

        public override string KVStateFingerprint =>
            $"{Config.Architecture}|decoder|L={Config.NumLayers}|H={Config.NumHeads}|KV={Config.NumKVHeads}" +
            $"|k={_keyDim}|v={_valueDim}|dtype={_kvCacheDtype.ToShortString()}|mesh={_mesh?.Stages}x{_mesh?.TensorParallel}" +
            FingerprintExtras;

        /// <summary>Family terms the cache identity also depends on (rotary layout, ...).</summary>
        protected virtual string FingerprintExtras => "";

        /// <summary>The decoder layers' caches in transfer order (draft layers' rows are not pages).</summary>
        private Tensor[] FlatCaches(Tensor[][] caches)
            => AllCacheTensors(caches?.Take(Config.NumLayers).ToArray()).ToArray();

        /// <summary>The decoder layers' value caches in transfer order, a layer whose values are its keys (<see cref="ValueIsKey"/>)
        /// giving its K tensor: the transfer moves each storage once. (A slot's entry of such a layer holds a rank array of no
        /// tensors, <see cref="AllocateCacheEntry"/>, not null: read as the values, it left the value list shorter than the key
        /// list, and a checkpoint file of a family without rings, GLM-5.3 Flash's, was refused.)</summary>
        private Tensor[] FlatValueCaches(Tensor[][] k, Tensor[][] v)
        {
            if (v == null) return Array.Empty<Tensor>();
            var layers = new Tensor[Math.Min(Config.NumLayers, v.Length)][];
            for (int l = 0; l < layers.Length; l++) layers[l] = ValueIsKeyOf(l) ? k?[l] : v[l];
            return AllCacheTensors(layers).ToArray();
        }

        public override long ComputeKVBlockByteSize(int tokenCount)
            => KvBlockTransfer.ComputeBlockByteSize(FlatCaches(_cacheK), FlatValueCaches(_cacheK, _cacheV), tokenCount);

        public override bool TryExtractKVBlock(int startToken, int tokenCount, Span<byte> destination)
        {
            if (!SupportsKVStateSnapshot) return false;
            SyncActiveToHost();
            return KvBlockTransfer.Extract(
                _allocator, FlatCaches(_cacheK), FlatValueCaches(_cacheK, _cacheV), _cacheSeqLen, startToken, tokenCount, destination);
        }

        public override bool TryInjectKVBlock(int destToken, int tokenCount, ReadOnlySpan<byte> source)
        {
            if (!SupportsKVStateSnapshot)
                return false;
            SyncActiveToHost();
            ClearGraphCache();
            _draftFollowed = -1;
            EnsureCacheCapacity(destToken + tokenCount);
            if (!KvBlockTransfer.Inject(_allocator, FlatCaches(_cacheK), FlatValueCaches(_cacheK, _cacheV), _cacheSeqLen,
                    destToken, tokenCount, source))
                return false;
            _cacheSeqLen = destToken + tokenCount;
            foreach (Tensor t in AllCacheTensors(_cacheK)) InvalidateTensorDeviceCache(t);
            foreach (Tensor t in AllCacheTensors(_cacheV)) InvalidateTensorDeviceCache(t);
            return true;
        }

        // ---------------------------------------------------------------- forward

        protected override float[] ForwardRefillCore(int[] tokens)
        {
            // A refill forwards prompt tokens: its chunks attend as prompt chunks (GraphRequest.PromptChunks).
            bool outer = _promptScope;
            _promptScope = true;
            bool call = tokens != null && BeginReplayCall(tokens.Length);
            try
            {
                // Over local whole-layer stages the chunks pipeline: each stage works on its own chunk at once.
                if (tokens is { Length: > 2 } && PipelinesPrompt(tokens.Length - 1, _cacheSeqLen + tokens.Length - 1))
                {
                    TryRunPipelinedPrompt(tokens, tokens.Length - 1);
                    return ForwardCore(new[] { tokens[^1] });
                }
                // Long prompts run in chunks so the per-layer score tensor stays bounded
                // (~heads x chunk x context). Media carry positions within one forward, so they are not chunked, and a
                // multi-node pipeline's per-op stage protocol is not chunked (its graph steps are, as one process's).
                if (tokens == null || tokens.Length <= PromptChunkTokens || HasPendingMedia || (IsMultiNodePipeline && !RunsNodeGraphs))
                {
                    long arenas = _inWarmup && ChunksTeachPromptRows ? StepArenaBytesMost() : -1;
                    float[] logits;
                    try { logits = ForwardCore(tokens); }
                    catch (InvalidOperationException ex) when (_inWarmup && ChunksByExpertCost && tokens is { Length: > 2 } && IsGraphAllocationFailure(ex))
                    {
                        // The devices have no room for the widest chunk (a model that only just fits): the warm-up leaves the stages'
                        // arenas the size of the chunks they do have room for. (Its state is thrown away, so a stage may run rows twice.)
                        LearnPromptRowBytesFromFailure(ex.Message, tokens.Length);
                        FreeGraphMemory();
                        TryRunPipelinedPrompt(tokens, tokens.Length - 1);
                        return ForwardCore(new[] { tokens[^1] });
                    }
                    if (arenas >= 0) LearnPromptRowBytes(arenas, tokens.Length);
                    return logits;
                }
                int last = tokens.Length - 1;
                // The chunks' steps overlap on the device across chunk boundaries too (InRingSteps' scopes nest in this one).
                IDisposable overlap = null;
                if (OverlapPromptSteps && !_followPlainPrompt && GraphExecutor != null && _mesh.Stages == 1 && !_rankGraphs && !IsMultiNodePipeline)
                {
                    EnsureCacheCapacity(checked(_cacheSeqLen + tokens.Length));
                    overlap = GraphExecutor.OverlapSteps();
                }
                try
                {
                    for (int pos = 0; pos < last; pos += PromptChunkTokens)
                    {
                        int len = Math.Min(PromptChunkTokens, last - pos);
                        RunSequence(tokens.AsSpan(pos, len).ToArray(), wantLogits: false);
                    }
                }
                finally
                {
                    overlap?.Dispose();
                }
                return ForwardCore(new[] { tokens[last] });
            }
            finally
            {
                _promptScope = outer;
                EndReplayCall(call);
            }
        }

        protected override float[] ForwardCore(int[] tokens)
        {
            ArgumentNullException.ThrowIfNull(tokens);
            if (tokens.Length == 0) throw new ArgumentException("A forward needs at least one token.", nameof(tokens));
            // A multi-node pipeline runs the per-op stage protocol where its stages do not run as graphs (NodePipeline).
            if (IsMultiNodePipeline && !RunsNodeGraphs)
                return RunsInPieces(tokens.Length)
                    ? InRingSteps(tokens, true, (piece, _) => ForwardDistributedPipeline(piece))
                    : ForwardDistributedPipeline(tokens);
            // A long plain forward over local whole-layer stages (a prefill the CLI or a library caller hands in one call) runs
            // as a refill does: its rows but the last pipelined over the stages, which would otherwise take its steps one stage
            // after another (DeepSeek V4.1 UD-IQ2_XXS over four ggml_cuda A40 stages: a 4,096-token prompt in 5.1 s one stage
            // after another and 3.8 s pipelined, against the legacy engine's 4.0 s).
            if (!_promptScope && tokens.Length > 2 && PipelinesPrompt(tokens.Length - 1, _cacheSeqLen + tokens.Length - 1))
                return ForwardRefillCore(tokens);
            bool call = BeginReplayCall(tokens.Length);
            try
            {
                _logitsBuffer = RunSequence(tokens, wantLogits: true);
            }
            finally
            {
                EndReplayCall(call);
            }
            _forwardCount++;
            return _logitsBuffer;
        }

        private float[] RunSequence(int[] tokens, bool wantLogits)
        {
            if (RunsInPieces(tokens.Length))
                return InRingSteps(tokens, wantLogits, RunSequence, overlapSteps: true);
            SettlePendingVerify();
            int seqLen = tokens.Length;
            int start = _cacheSeqLen;
            EnsureCacheCapacity(checked(start + seqLen));
            PrepareWrite(_cacheK, start);
            _forwardSw.Start();
            RopeOffset[] ropeOffsets = _ropeOffsets;
            Tensor hidden = null;
            try
            {
                var positions = BeginRotaryPositions(start, seqLen);
                EnterStage(0);
                long t0 = Stopwatch.GetTimestamp();
                bool media = _pendingMedia.Count > 0;
                bool prompt = ForwardIsPrompt || _promptScope;
                PackedPromptEmbedding packed = prompt && !media && positions.Table == null
                    ? PreparePackedPromptEmbedding(tokens) : null;
                // (A node of a multi-node pipeline that does not embed takes its stages' input from the previous node.)
                hidden = packed == null ? EmbedForNode(tokens) : null;
                _embTicks += Stopwatch.GetTimestamp() - t0;
                if (hidden != null) InjectMedia(hidden, start);
                // A speculating request's prompt chunk hands the draft layer, or the DFlash drafter's ring, its rows
                // (FollowPlainPrompt).
                Slot active = SnapshotActive();
                bool followed = ForwardIsPrompt && _followPlainPrompt;
                DraftFollow follow = followed ? PlanDraftFollow(active, start, positions.Table) : DraftFollow.None;
                DFlashFollowPlan dflash = followed
                    ? PlanDFlashFollow(new string[1], new[] { start }, new[] { seqLen }, new[] { _followPlainPromptEnd }) : null;
                _followPlainPrompt = false;
                float[] draftRows = follow != DraftFollow.None ? PrepareDraftFollow(active, tokens, media, hidden) : null;
                _draftCarry = active.DraftCarry;

                float[][] graphLogits = null;
                // A driven request's media prompt also returns its last final hidden row (ForwardUnifiedMediaRows).
                float[][] lastHidden = wantLogits && _promptHiddenOut != null ? new[] { _promptHiddenOut } : null;
                bool RunGraph(DFlashFollowPlan plan)
                {
                    for (int attempt = 0; ; attempt++)
                        try
                        {
                            if (_activeKey != null && ForwardAllocationFailureForTests?.Invoke(new[] { _activeKey }, new[] { seqLen }) == true)
                                throw new InvalidOperationException($"{Config.Architecture} graph step failed: graph builder: failed to allocate the graph's compute memory. (injected)");
                            return TryRunGraph(hidden, new[] { active }, new[] { 0 }, new[] { seqLen }, new[] { start },
                                wantLogits, out graphLogits, lastHidden, positions.Table, follow, draftRows, plan, prompt: prompt, packedEmbedding: packed);
                        }
                        // A request's chunk that runs here and not as a step over slots (a prompt with media): what no running
                        // request uses makes its graph's room as it does theirs (TryForwardSlotsInCalls). The failed allocation
                        // wrote no state, but for one of a hosted layer's experts, after the layers before it (RanInPart).
                        catch (InvalidOperationException ex) when (_activeKey != null && attempt < 2 && _mesh.IsSingleDevice && IsGraphAllocationFailure(ex)
                                                                   && !active.StatesAhead)
                        {
                            FreeGraphMemory(last: attempt > 0);
                        }
                }
                if (RunFollowingDFlash(ref dflash, RunGraph))
                {
                    hidden?.Dispose();
                    _cacheDeviceDirty = true;
                    _cacheSeqLen += seqLen;
                    if (follow != DraftFollow.None)
                    {
                        NoteDraftFollowed(active, start, seqLen);
                        LoadDraftFollow(active);
                    }
                    NoteDFlashFollowed(dflash, new[] { start }, new[] { seqLen });
                    return graphLogits?[0];
                }
                if (IsMultiNodePipeline)
                    throw new InvalidOperationException($"{Config.Architecture}: a node of a multi-node pipeline ran no graph step.");
                SyncActiveToHost();
                ClearGraphCache();

                hidden ??= EmbedStep(tokens);
                hidden = RunLayers(hidden, positions, batch: null);
                float[] logits = null;
                if (wantLogits)
                    logits = ProjectRows(hidden, new[] { seqLen - 1 }, wantLogits: true, lastHidden);
                hidden.Dispose();
                _cacheSeqLen += seqLen;
                return logits;
            }
            catch
            {
                hidden?.Dispose();
                _ropeOffsets = ropeOffsets;   // none of these rows ran: the next forward continues where the last one ended
                throw;
            }
            finally
            {
                EnterStage(0);
                _forwardSw.Stop();
            }
        }

        /// <summary>
        /// Tests and the eng quality probe (eng/LongContextQualityProbe): <paramref name="tokens"/> as one prompt chunk of the
        /// active sequence, its attention marked as the prompt entry points mark theirs (<see cref="GraphRequest.PromptChunks"/>,
        /// more than <see cref="SmallChunkRows"/> rows), returning every row's logits (row i's at <c>i * VocabSize</c>): the
        /// prompt path's next-token predictions, to score a text by. The chunk advances the sequence as a prompt chunk does;
        /// only the projection of every row differs from <see cref="RunSequence"/>'s graph step. One device, graphs only.
        /// </summary>
        internal float[] ForwardPromptRowsForTests(int[] tokens)
        {
            ArgumentNullException.ThrowIfNull(tokens);
            if (tokens.Length == 0) throw new ArgumentException("A forward needs at least one token.", nameof(tokens));
            if (IsMultiNodePipeline || _rankGraphs || _pendingMedia.Count > 0)
                throw new NotSupportedException("Scored prompt chunks run on one device, without media.");
            if (GraphUnsupportedReason() is { } reason)
                throw new NotSupportedException($"{Config.Architecture}: scored prompt chunks run as graphs, which this model cannot use ({reason}).");
            SettlePendingVerify();
            int rows = tokens.Length, start = _cacheSeqLen;
            EnsureCacheCapacity(checked(start + rows));
            _forwardSw.Start();
            try
            {
                TokenPositions positions = BeginRotaryPositions(start, rows);
                EnterStage(0);
                PackedPromptEmbedding packed = positions.Table == null ? PreparePackedPromptEmbedding(tokens) : null;
                var request = new GraphRequest
                {
                    PositionTable = positions.Table, AllRowLogits = true, PromptChunks = MarksPromptChunks(true, new[] { rows }),
                    PackedEmbedding = packed,
                };
                using Tensor hidden = packed == null ? EmbedStep(tokens) : null;
                GraphResult result;
                if (!TryRunGraphStep(hidden, new[] { SnapshotActive() }, new[] { 0 }, new[] { rows }, new[] { start }, request, out result))
                    throw new NotSupportedException($"{Config.Architecture}: this scored prompt chunk did not run as a graph.");
                _cacheDeviceDirty = true;
                _cacheSeqLen += rows;
                return result.Logits;
            }
            finally
            {
                EnterStage(0);
                _forwardSw.Stop();
            }
        }

        /// <summary>A multi-node layer split: the serialized stage protocol (ModelBase).</summary>
        private float[] ForwardDistributedPipeline(int[] tokens)
        {
            SettlePendingVerify();   // every node: a verify the driver did not commit keeps its whole window
            int seqLen = tokens.Length;
            int start = _cacheSeqLen;
            EnsureCacheCapacity(checked(start + seqLen));
            var positions = BeginRotaryPositions(start, seqLen);
            _forwardSw.Start();
            try
            {
                Tensor Embed()
                {
                    Tensor hidden = EmbedStep(tokens);
                    InjectMedia(hidden, start);
                    return hidden;
                }
                float[] Project(Tensor hidden) => ProjectRows(hidden, new[] { seqLen - 1 });
                // Single-device stages run layer by layer; tensor-parallel stages run on this node's mesh.
                _logitsBuffer = _mesh.TensorParallel == 1
                    ? ForwardLayerPipeline(tokens, Embed, runLayer: (hidden, layer) => LayerOnOneDevice(StreamAt(hidden, layer), layer, positions, null), Project)
                    : ForwardLayerPipeline(tokens, Embed, runLocalLayers: hidden => RunLayers(hidden, positions, batch: null), Project);
                _cacheSeqLen += seqLen;
                _forwardCount++;
                return _logitsBuffer;
            }
            finally { _forwardSw.Stop(); }
        }

        /// <summary>Run every local layer, moving the activation between stages. Where the layers start at the first one,
        /// <paramref name="hidden"/> is the embedded rows, which become the residual stream first (<see cref="ApplyStreamInput"/>).</summary>
        private Tensor RunLayers(Tensor hidden, TokenPositions positions, SlotBatch batch, Action<int, Tensor> beforeLayer = null)
        {
            if (batch != null) NoteRowsWritten(batch.Slots, batch.Starts, batch.Counts);
            else _cacheReached = Math.Max(ActiveReached, _cacheSeqLen + (int)hidden.Sizes[0]);
            int stage = 0;
            Tensor[] ranks = null;
            // A node of a multi-node pipeline runs its own layers, starting on its first local stage.
            int first = LayerPlacement?.FirstLayer ?? 0, end = LayerPlacement?.EndLayer ?? Config.NumLayers;
            if (first == 0)
                ApplyStreamInput(hidden);
            if (_mesh.TensorParallel > 1)
                ranks = Replicate(hidden, 0);
            for (int layer = first; layer < end; layer++)
            {
                int s = _mesh.StageOf(layer);
                if (s != stage)
                {
                    if (ranks != null)
                    {
                        hidden = ranks[0];
                        for (int r = 1; r < ranks.Length; r++) ranks[r].Dispose();
                    }
                    EnterStage(s);
                    hidden = MoveTo(hidden, _mesh.Allocator(s, 0));
                    stage = s;
                    if (ranks != null)
                        ranks = Replicate(hidden, s);
                }

                if (ranks == null)
                {
                    beforeLayer?.Invoke(layer, hidden);
                    hidden = LayerOnOneDevice(hidden, layer, positions, batch);
                    if (_backend == BackendType.Mlx && (layer + 1) % MlxEvalEveryNLayers == 0 && layer + 1 != Config.NumLayers)
                        MlxFusedOps.TryAsyncEvaluate(hidden);
                }
                else
                {
                    beforeLayer?.Invoke(layer, ranks[0]);   // every rank holds the whole residual stream
                    LayerAcrossRanks(ranks, layer, s, positions, batch);
                }
            }
            if (ranks != null)
            {
                hidden = ranks[0];
                for (int r = 1; r < ranks.Length; r++) ranks[r].Dispose();
            }
            // The head runs on the last stage's first device.
            int last = _mesh.Stages - 1;
            if (stage != last)
            {
                EnterStage(last);
                hidden = MoveTo(hidden, _mesh.Allocator(last, 0));
            }
            return hidden;
        }

        /// <summary>A single-device stage's input to <paramref name="layer"/>: the embedded rows become the residual stream
        /// before the first layer (<see cref="ApplyStreamInput"/>), in place.</summary>
        private Tensor StreamAt(Tensor hidden, int layer)
        {
            if (layer == 0)
                ApplyStreamInput(hidden);
            return hidden;
        }

        /// <summary>Final norm and LM head for <paramref name="rows"/> of <paramref name="hidden"/>.</summary>
        private float[] ProjectRows(Tensor hidden, int[] rows) => ProjectRows(hidden, rows, wantLogits: true, lastHidden: null);

        /// <summary>The final norm of <paramref name="rows"/> of <paramref name="hidden"/>, then the head (with
        /// <paramref name="wantLogits"/>; null without); row i's normed values go to <paramref name="lastHidden"/>[i] where it
        /// is set (a step driver's input).</summary>
        private float[] ProjectRows(Tensor hidden, int[] rows, bool wantLogits, float[][] lastHidden)
        {
            Tensor normed = RMSNormOp(hidden, "output_norm.weight");
            Tensor selected;
            if (rows.Length == hidden.Sizes[0])
            {
                selected = normed;
            }
            else if (rows.Length == 1)
            {
                using Tensor row = normed.Narrow(0, rows[0], 1);
                selected = Ops.NewContiguous(row);
                normed.Dispose();
            }
            else
            {
                int dim = Config.HiddenSize;
                float[] all = normed.GetElementsAsFloat((int)normed.ElementCount());
                normed.Dispose();
                var packed = new float[rows.Length * dim];
                for (int i = 0; i < rows.Length; i++)
                    Array.Copy(all, (long)rows[i] * dim, packed, (long)i * dim, dim);
                selected = CreateFloatTensor(packed, rows.Length, dim);
            }

            if (lastHidden != null && Array.Exists(lastHidden, h => h != null))
            {
                int dim = Config.HiddenSize;
                float[] values = selected.GetElementsAsFloat(rows.Length * dim);
                for (int i = 0; i < rows.Length; i++)
                    if (lastHidden[i] != null) Array.Copy(values, (long)i * dim, lastHidden[i], 0, dim);
            }
            if (!wantLogits)
            {
                selected.Dispose();
                return null;
            }

            long t0 = Stopwatch.GetTimestamp();
            Tensor logits = LinearForward(selected, "output.weight") ?? LinearForward(selected, "token_embd.weight");
            ApplyLogitTransform(logits);
            _lmHeadTicks += Stopwatch.GetTimestamp() - t0;
            selected.Dispose();
            long t1 = Stopwatch.GetTimestamp();
            float[] result = TensorToFloatArray(logits);
            _logitsCopyTicks += Stopwatch.GetTimestamp() - t1;
            logits.Dispose();
            return result;
        }

        // ---------------------------------------------------------------- one layer

        /// <summary>A layer whose stage is a single device: the backend fast paths apply.</summary>
        private Tensor LayerOnOneDevice(Tensor hidden, int layer, TokenPositions positions, SlotBatch batch)
        {
            string p = $"blk.{layer}.";
            // A draft layer is not sharded: under tensor parallelism it runs whole on the last stage's rank 0.
            RankScope scope = layer >= Config.NumLayers && _mesh.TensorParallel > 1
                ? new RankScope(StageOfLayer(layer), 0, 1, _mesh.Allocator(StageOfLayer(layer), 0), Config.NumHeads, Config.NumKVHeads)
                : Scope(StageOfLayer(layer), 0);

            Tensor normed = _recurrentLayer[layer] && RecurrentMixerTakesRawInput
                ? hidden.CopyRef()
                : RMSNormOp(hidden, p + "attn_norm.weight");
            Tensor attn = Mixer(scope, normed, layer, positions, batch);
            normed.Dispose();
            // A sandwich block norms the mixer's output before the residual add (the fused add + norm below then adds it).
            if (MixerPostNormWeight(layer) is { } mixPost)
            {
                Tensor post = RMSNormOp(attn, mixPost, PostNormEps(layer, BlockSite.Mixer));
                attn.Dispose();
                attn = post;
            }
            string ffnPost = FfnPostNormWeight(layer);

            // MLX: (hidden += attn; normed2 = rmsnorm(hidden)) in one dispatch.
            Tensor normed2 = null;
            string ffnNormName = FfnNormWeight(layer);
            if (_backend == BackendType.Mlx && _weights.TryGetValue(ffnNormName, out var ffnNorm))
            {
                normed2 = new Tensor(_allocator, DType.Float32, hidden.Sizes[0], hidden.Sizes[1]);
                if (!MlxFusedOps.TryAddRmsNorm(hidden, attn, ffnNorm, Config.Eps, normed2))
                {
                    normed2.Dispose();
                    normed2 = null;
                }
            }
            Tensor ffn = null;
            if (normed2 == null)
            {
                Ops.Add(hidden, hidden, attn);
                attn.Dispose();
                // GGML: norm + gate/up + SiLU*mul + down + residual in one graph; with a post-norm on the feed-forward's
                // output, the same graph without the residual (the norm and the add follow on its small result).
                if (_gateUpFused[layer] && ffnPost == null &&
                    TryFusedDenseSwiGLUFFNInto(hidden, ffnNormName, p + "ffn_gate_up.weight", p + "ffn_down.weight"))
                    return hidden;
                if (_gateUpFused[layer] && ffnPost != null && scope.Degree == 1)
                    ffn = TryFusedDenseFFNProject(hidden, ffnNormName, p + "ffn_gate_up.weight", p + "ffn_down.weight", actType: 0);
                if (ffn == null) normed2 = RMSNormOp(hidden, ffnNormName);
            }
            else
            {
                attn.Dispose();
            }

            if (ffn == null)
            {
                ffn = Ffn(scope, normed2, layer);
                normed2.Dispose();
            }
            if (ffnPost != null)
            {
                Tensor post = RMSNormOp(ffn, ffnPost, PostNormEps(layer, BlockSite.Ffn));
                ffn.Dispose();
                ffn = post;
            }
            Ops.Add(hidden, hidden, ffn);
            ffn.Dispose();
            return hidden;
        }

        /// <summary>A layer whose stage is a tensor-parallel group: each branch body runs once per
        /// rank on that rank's shards and replicated activation, and the partial outputs are
        /// summed before the residual add.</summary>
        private void LayerAcrossRanks(Tensor[] hidden, int layer, int stage, TokenPositions positions, SlotBatch batch)
        {
            string p = $"blk.{layer}.";
            int degree = _mesh.TensorParallel;
            var partial = new Tensor[degree];

            Tensor attnNorm = _weights[p + "attn_norm.weight"];
            _mesh.RunPerRank(stage, r =>
            {
                RankScope scope = Scope(stage, r);
                using Tensor normed = _recurrentLayer[layer] && RecurrentMixerTakesRawInput
                    ? hidden[r].CopyRef()
                    : Ops.RMSNorm(null, hidden[r], Replica(attnNorm, stage, r), null, Config.Eps);
                partial[r] = Mixer(scope, normed, layer, positions, batch);
            });
            _mesh.AllReduce(stage, partial);
            Tensor mixPost = MixerPostNormWeight(layer) is { } mixPostName ? _weights[mixPostName] : null;
            float mixPostEps = mixPost != null ? PostNormEps(layer, BlockSite.Mixer) : 0f;
            _mesh.RunPerRank(stage, r =>
            {
                if (mixPost != null)
                {
                    Tensor normed = Ops.RMSNorm(null, partial[r], Replica(mixPost, stage, r), null, mixPostEps);
                    partial[r].Dispose();
                    partial[r] = normed;
                }
                Ops.Add(hidden[r], hidden[r], partial[r]);
                partial[r].Dispose();
                partial[r] = null;
            });

            Tensor ffnNorm = _weights[FfnNormWeight(layer)];
            Tensor ffnPost = FfnPostNormWeight(layer) is { } ffnPostName ? _weights[ffnPostName] : null;
            float ffnPostEps = ffnPost != null ? PostNormEps(layer, BlockSite.Ffn) : 0f;
            if (_moeLayer[layer])
            {
                // Routing is identical on every rank (replicated input and router): decide it
                // once, then each rank runs its own experts.
                var normed = new Tensor[degree];
                _mesh.RunPerRank(stage, r => normed[r] = Ops.RMSNorm(null, hidden[r], Replica(ffnNorm, stage, r), null, Config.Eps));
                Routing routing = Route(Scope(stage, 0), normed[0], layer);
                _mesh.RunPerRank(stage, r =>
                {
                    partial[r] = MoeFfn(Scope(stage, r), normed[r], layer, routing);
                    normed[r].Dispose();
                });
            }
            else
            {
                _mesh.RunPerRank(stage, r =>
                {
                    RankScope scope = Scope(stage, r);
                    using Tensor normed = Ops.RMSNorm(null, hidden[r], Replica(ffnNorm, stage, r), null, Config.Eps);
                    partial[r] = Ffn(scope, normed, layer);
                });
            }
            _mesh.AllReduce(stage, partial);
            _mesh.RunPerRank(stage, r =>
            {
                if (ffnPost != null)
                {
                    Tensor normed = Ops.RMSNorm(null, partial[r], Replica(ffnPost, stage, r), null, ffnPostEps);
                    partial[r].Dispose();
                    partial[r] = normed;
                }
                Ops.Add(hidden[r], hidden[r], partial[r]);
                partial[r].Dispose();
            });
        }

        /// <summary>
        /// Rank <paramref name="rank"/> of <paramref name="stage"/>. Its allocator is that device's,
        /// not the current stage's: state built outside the stage (recurrent states made for every
        /// layer at once) must land on the device whose layers use it.
        /// </summary>
        private RankScope Scope(int stage, int rank)
            => new(stage, rank, _mesh.TensorParallel,
                _mesh.IsSingleDevice ? _allocator : _mesh.Allocator(stage, rank),
                _localHeads, _localKvHeads);

        // ---------------------------------------------------------------- branch bodies

        /// <summary>
        /// Attention branch body for one rank: Q/K/V projections, the family's rotary step, the
        /// cache write and attention over the rank's heads, and the output projection. Under
        /// tensor parallelism the result is that rank's partial sum (a row-parallel projection).
        /// </summary>
        private Tensor Attention(RankScope scope, Tensor input, int layer, TokenPositions positions, SlotBatch batch)
        {
            string p = $"blk.{layer}.";
            int heads = scope.LocalHeads, kvHeads = scope.LocalKvHeads;
            int qDim = heads * _keyDim, kDim = kvHeads * _keyDim, vDim = kvHeads * _valueDim;
            int qWidth = GatedAttentionOutput ? 2 * qDim : qDim;
            int tokens = positions.Count;
            // A floored step (a draft layer that resumed after a gap) masks its keys as a chunk does.
            bool decode = batch == null && tokens == 1 && _attentionFloor == 0;

            Tensor q, k, v;
            if (_qkvFused[layer])
            {
                Tensor qkv = Linear(scope, input, p + "attn_qkv.weight");
                if (decode && !GatedAttentionOutput)
                {
                    q = qkv.Narrow(1, 0, qWidth);
                    k = qkv.Narrow(1, qWidth, kDim);
                    v = qkv.Narrow(1, qWidth + kDim, vDim);
                }
                else
                {
                    using (Tensor view = qkv.Narrow(1, 0, qWidth)) q = Ops.NewContiguous(view);
                    using (Tensor view = qkv.Narrow(1, qWidth, kDim)) k = Ops.NewContiguous(view);
                    using (Tensor view = qkv.Narrow(1, qWidth + kDim, vDim)) v = Ops.NewContiguous(view);
                }
                qkv.Dispose();
            }
            else
            {
                q = Linear(scope, input, p + "attn_q.weight");
                k = Linear(scope, input, p + "attn_k.weight");
                v = Linear(scope, input, p + "attn_v.weight");
            }

            Tensor gate = GatedAttentionOutput ? SplitGatedQuery(ref q, tokens, heads) : null;
            RotateQueryKey(scope, layer, ref q, ref k, positions);

            long t0 = Stopwatch.GetTimestamp();
            Tensor cacheK = _cacheK[layer][scope.Rank], cacheV = _cacheV[layer][scope.Rank];
            int band = SlidingWindow(layer);
            Tensor attn = batch != null
                ? SlotAttention(scope, layer, q, k, v, batch)
                : RingWrapped(layer, positions.Start, tokens)
                    ? RingAttention(scope, cacheK, cacheV, RingOf(layer), q, k, v, positions.Start, tokens, band)
                : decode
                    ? DecodeAttention(scope, cacheK, cacheV, (int)cacheK.Sizes[1], q, k, v, positions.Start, band)
                    : AttendsWindowOnHost(cacheK, tokens)
                        ? WindowAttention(scope, cacheK, cacheV, q, k, v, positions.Start, tokens, band)
                        : PrefillAttention(scope, cacheK, cacheV, q, k, v, positions.Start, tokens, band);
            _attnTicks += Stopwatch.GetTimestamp() - t0;
            if (gate != null)
            {
                Ops.SigmoidMul(attn, attn, gate);
                gate.Dispose();
            }
            Tensor gated = GateAttentionOutput(scope, layer, input, attn);
            if (!ReferenceEquals(gated, attn))
            {
                attn.Dispose();
                attn = gated;
            }

            Tensor output = Linear(scope, attn, p + "attn_output.weight");
            attn.Dispose();
            return output;
        }

        /// <summary>Split a gated query [tokens, heads * 2 * keyDim], laid out [q_h | gate_h] per
        /// head, into the query (replacing <paramref name="q"/>) and the gate.</summary>
        private Tensor SplitGatedQuery(ref Tensor q, int tokens, int heads)
        {
            using Tensor grouped = q.View(tokens, heads, 2, _keyDim);
            using Tensor qView = grouped.Select(2, 0);
            using Tensor gateView = grouped.Select(2, 1);
            Tensor query = Ops.NewContiguous(qView);
            Tensor gate = Ops.NewContiguous(gateView);
            q.Dispose();
            q = query.View(tokens, heads * _keyDim);
            query.Dispose();
            Tensor flatGate = gate.View(tokens, heads * _keyDim);
            gate.Dispose();
            return flatGate;
        }

        /// <summary>MLX's fused SDPA over the cache rows [0, <paramref name="kvLen"/>) for the last
        /// <paramref name="rows"/> query rows (causal, within <paramref name="band"/> keys of each row when it is positive),
        /// reading the cache in place.</summary>
        private bool MlxCachedAttention(RankScope scope, Tensor result, Tensor q, Tensor cacheK, Tensor cacheV, int rows, int kvLen, float scale,
            int band = 0)
            => _backend == BackendType.Mlx && scope.Degree == 1 && _keyDim == _valueDim && q.IsContiguous()
               && MlxFusedOps.TryCachedAttention(result, q, cacheK, cacheV, scope.LocalHeads, scope.LocalKvHeads, _keyDim, rows, kvLen, scale,
                   slidingWindow: band, kvFloor: _attentionFloor);

        /// <summary>Cache rows below this are not attended by the per-op path (a draft layer that resumed
        /// after a gap); 0 for the trunk.</summary>
        private int _attentionFloor;

        /// <summary>A decode row at <paramref name="start"/> attends keys [first, start] (<paramref name="band"/>: its
        /// sliding window, 0 for none).</summary>
        private static int DecodeFirstKey(int start, int band) => band > 0 ? Math.Max(0, start + 1 - band) : 0;

        private Tensor DecodeAttention(RankScope scope, Tensor cacheK, Tensor cacheV, int capacity, Tensor q, Tensor k, Tensor v, int start,
            int band = 0)
        {
            int heads = scope.LocalHeads, kvHeads = scope.LocalKvHeads;
            float scale = 1.0f / MathF.Sqrt(_keyDim);
            CopyToCacheDecode(cacheK, k, cacheV, v, kvHeads, _keyDim, start);
            k.Dispose();
            v.Dispose();

            int first = DecodeFirstKey(start, band), keys = start + 1 - first;
            var result = new Tensor(scope.Allocator, DType.Float32, 1, heads * _valueDim);
            // MLX keeps K/V on the device and runs its fused SDPA over a strided view of the
            // cache's live rows (mlx-lm's update_and_fetch + scaled_dot_product_attention); the
            // host path would copy the whole cache back every token.
            bool done = MlxCachedAttention(scope, result, q, cacheK, cacheV, 1, start + 1, scale, band)
                || (_backend == BackendType.Mlx && scope.Degree == 1 && MlxFusedOps.TryDecodeAttention(
                    result, q, cacheK, cacheV, heads, kvHeads, _keyDim, first, keys, capacity, false, scale));
            // Direct CUDA: GQA decode attention on the device over the head-first cache in place.
            // The host path below copies the whole cache to the host every layer.
            if (!done && _backend == BackendType.Cuda)
                done = TensorSharp.Cuda.CudaFusedOps.TryGqaDecodeAttention(
                    result, q, cacheK, cacheV, heads, kvHeads, _keyDim, first, keys, (int)cacheK.Sizes[1], false, scale);
            if (!done && first > 0 && (cacheK.ElementType == DType.Float32 || cacheK.ElementType == DType.Float16) && cacheK.ElementType == cacheV.ElementType)
                done = WindowDecodeOnHost(q, cacheK, cacheV, result, heads, kvHeads, first, keys, scale);
            if (!done && first > 0)
            {
                // A block-quantized cache: its live rows widened, then the window's keys from there.
                using Tensor kF32 = ExpandKVHeadsBlockQuant(cacheK, 1, start + 1);
                using Tensor vF32 = ExpandKVHeadsBlockQuant(cacheV, 1, start + 1);
                done = WindowDecodeOnHost(q, kF32, vF32, result, heads, kvHeads, first, keys, scale);
            }
            if (!done)
                AttentionDecodePureCS(q, cacheK, cacheV, result, heads, kvHeads, _keyDim, start + 1, scale);
            q.Dispose();
            return result;
        }

        /// <summary>One decode row's attention over keys [<paramref name="first"/>, first + <paramref name="keys"/>) of a head-first
        /// F32 or F16 cache, in place on the host (the cache's base offset by the first key; rows keep the cache's stride).</summary>
        private unsafe bool WindowDecodeOnHost(Tensor q, Tensor cacheK, Tensor cacheV, Tensor result, int heads, int kvHeads, int first, int keys,
            float scale)
        {
            if (_keyDim != _valueDim || cacheK.ElementType != cacheV.ElementType) return false;
            Tensor query = q.IsContiguous() ? q : Ops.NewContiguous(q);
            try
            {
                int capacity = (int)cacheK.Sizes[1];
                long skip = (long)first * _keyDim;
                if (cacheK.ElementType == DType.Float16)
                    AttentionDecodeGroupedF16(GetFloatPtr(query), GetHalfPtrForRead(cacheK) + skip, GetHalfPtrForRead(cacheV) + skip,
                        GetFloatPtr(result), heads, kvHeads, _keyDim, capacity, keys, scale);
                else if (cacheK.ElementType == DType.Float32)
                    AttentionDecodeGrouped(GetFloatPtr(query), GetFloatPtrForRead(cacheK) + skip, GetFloatPtrForRead(cacheV) + skip,
                        GetFloatPtr(result), heads, kvHeads, _keyDim, capacity, keys, scale, Environment.ProcessorCount);
                else
                    return false;
                HostWritten(result);
                return true;
            }
            finally
            {
                if (!ReferenceEquals(query, q)) query.Dispose();
            }
        }

        /// <summary>Rows a verify window (or a draft layer's floored step) attends with in place on the host.</summary>
        private const int HostWindowAttentionRows = 16;

        /// <summary>
        /// A few rows on a backend whose decode attention runs on the host (GGML, the managed CPU): each row attends over
        /// the cache in place, as a decode row does (<see cref="WindowAttention"/>), instead of the prompt path's copy of
        /// the whole cache expanded per query head. Qwen3.8-27B's 4-row verify windows at 3.6K keys took 1.1 s that way on
        /// a 30-layer stage of a multi-node pipeline that decoded a row in 85 ms, and its draft layer copied 3.6K rows to
        /// attend to ten.
        /// </summary>
        private bool AttendsWindowOnHost(Tensor cacheK, int tokens)
            => tokens <= HostWindowAttentionRows && _backend != BackendType.Mlx && _backend != BackendType.Cuda
               && _keyDim == _valueDim && (cacheK.ElementType == DType.Float32 || cacheK.ElementType == DType.Float16);

        /// <summary>The rows' K/V into the cache, then each row's attention over keys [floor, start + row + 1) in place,
        /// by the decode kernels (the floor offsets the cache's base; rows keep the cache's stride).</summary>
        private unsafe Tensor WindowAttention(RankScope scope, Tensor cacheK, Tensor cacheV, Tensor q, Tensor k, Tensor v, int start, int tokens,
            int band = 0)
        {
            int heads = scope.LocalHeads, kvHeads = scope.LocalKvHeads;
            float scale = 1.0f / MathF.Sqrt(_keyDim);
            using (Tensor kHeads = ReshapeToHeads(k, kvHeads, tokens, _keyDim)) CopyToCache(cacheK, kHeads, start, tokens);
            using (Tensor vHeads = ReshapeToHeads(v, kvHeads, tokens, _valueDim)) CopyToCache(cacheV, vHeads, start, tokens);
            k.Dispose();
            v.Dispose();
            Tensor query = q.IsContiguous() ? q : Ops.NewContiguous(q);
            if (!ReferenceEquals(query, q)) q.Dispose();
            var result = new Tensor(scope.Allocator, DType.Float32, tokens, heads * _valueDim);
            int capacity = (int)cacheK.Sizes[1];
            long qRow = (long)heads * _keyDim, rRow = (long)heads * _valueDim;
            float* qp = GetFloatPtr(query), rp = GetFloatPtr(result);
            for (int r = 0; r < tokens; r++)
            {
                // Each row's first key: the draft floor, or where its sliding window starts.
                int floor = Math.Max(Math.Min(_attentionFloor, start), DecodeFirstKey(start + r, band));
                long skip = (long)floor * _keyDim;
                int keys = start + r + 1 - floor;
                if (cacheK.ElementType == DType.Float16)
                    AttentionDecodeGroupedF16(qp + r * qRow, GetHalfPtrForRead(cacheK) + skip, GetHalfPtrForRead(cacheV) + skip, rp + r * rRow,
                        heads, kvHeads, _keyDim, capacity, keys, scale);
                else
                    AttentionDecodeGrouped(qp + r * qRow, GetFloatPtrForRead(cacheK) + skip, GetFloatPtrForRead(cacheV) + skip, rp + r * rRow,
                        heads, kvHeads, _keyDim, capacity, keys, scale, Environment.ProcessorCount);
            }
            query.Dispose();
            return result;
        }

        private Tensor PrefillAttention(RankScope scope, Tensor cacheK, Tensor cacheV, Tensor q, Tensor k, Tensor v, int start, int tokens,
            int band = 0)
        {
            int heads = scope.LocalHeads, kvHeads = scope.LocalKvHeads;
            int total = start + tokens;
            float scale = 1.0f / MathF.Sqrt(_keyDim);

            Tensor kHeads = ReshapeToHeads(k, kvHeads, tokens, _keyDim);
            k.Dispose();
            Tensor vHeads = ReshapeToHeads(v, kvHeads, tokens, _valueDim);
            v.Dispose();
            CopyToCache(cacheK, kHeads, start, tokens);
            CopyToCache(cacheV, vHeads, start, tokens);
            kHeads.Dispose();
            vHeads.Dispose();

            // MLX: the chunk's rows are in the cache; one fused SDPA over its live rows.
            var fused = new Tensor(scope.Allocator, DType.Float32, tokens, heads * _valueDim);
            if (MlxCachedAttention(scope, fused, q, cacheK, cacheV, tokens, total, scale, band))
            {
                q.Dispose();
                return fused;
            }
            fused.Dispose();

            Tensor qHeads = ReshapeToHeads(q, heads, tokens, _keyDim);
            q.Dispose();

            int group = heads / kvHeads;
            Tensor kExpanded = ExpandKVHeads(cacheK, group, total);
            Tensor vExpanded = ExpandKVHeads(cacheV, group, total);
            using Tensor kT = kExpanded.Transpose(1, 2);
            var scores = new Tensor(scope.Allocator, DType.Float32, heads, tokens, total);
            // Half operands by name on direct CUDA: K/V come from the F16 cache, Q and P are
            // rounded as ggml's flash attention rounds them.
            HalfOperandGemm.AddmmBatch(scores, 0, scores, scale, qHeads, kT);
            qHeads.Dispose();
            kExpanded.Dispose();

            if (_attentionFloor > 0)
            {
                using Tensor below = scores.Narrow(2, 0, Math.Min(_attentionFloor, total));
                Ops.Fill(below, float.NegativeInfinity);
            }
            if (IsGgmlBackend)
            {
                GgmlBasicOps.AttentionSoftmaxWithSinks(scores, sinks: null, numHeads: heads, seqLen: tokens,
                    kvLen: total, maskStartPos: start, slidingWindow: band, scale: 1.0f);
            }
            else
            {
                Ops.AddCausalMask(scores, tokens, start, float.NegativeInfinity);
                // A sliding window closes each row's keys before (position - band, ...].
                for (int row = 0; band > 0 && row < tokens; row++)
                {
                    int closed = Math.Min(total, DecodeFirstKey(start + row, band));
                    if (closed <= 0) continue;
                    using Tensor rowScores = scores.Narrow(1, row, 1);
                    using Tensor below = rowScores.Narrow(2, 0, closed);
                    Ops.Fill(below, float.NegativeInfinity);
                }
                Ops.Softmax(scores, scores);
            }

            var attn = new Tensor(scope.Allocator, DType.Float32, heads, tokens, _valueDim);
            HalfOperandGemm.AddmmBatch(attn, 0, attn, 1.0f, scores, vExpanded);
            scores.Dispose();
            vExpanded.Dispose();
            Tensor flat = ReshapeFromHeads(attn, heads, tokens, _valueDim);
            attn.Dispose();
            return flat;
        }

        /// <summary>SwiGLU FFN branch body for one rank (fused gate|up or separate projections).</summary>
        private Tensor Ffn(RankScope scope, Tensor input, int layer)
        {
            if (_moeLayer[layer])
                return MoeFfn(scope, input, layer, routing: null);
            string p = $"blk.{layer}.";
            int tokens = (int)input.Sizes[0];
            Tensor gate, up;
            if (_gateUpFused[layer])
            {
                if (scope.Degree == 1)
                    return FFN(input, p + "ffn_gate_up.weight", p + "ffn_down.weight", tokens);
                Tensor gateUp = Linear(scope, input, p + "ffn_gate_up.weight");
                int half = (int)(gateUp.Sizes[1] / 2);
                if (tokens == 1)
                {
                    gate = gateUp.Narrow(1, 0, half);
                    up = gateUp.Narrow(1, half, half);
                }
                else
                {
                    using (Tensor view = gateUp.Narrow(1, 0, half)) gate = Ops.NewContiguous(view);
                    using (Tensor view = gateUp.Narrow(1, half, half)) up = Ops.NewContiguous(view);
                }
                gateUp.Dispose();
            }
            else
            {
                gate = Linear(scope, input, p + "ffn_gate.weight");
                up = Linear(scope, input, p + "ffn_up.weight");
            }
            Ops.SiLUMul(gate, gate, up);
            up.Dispose();
            Tensor down = Linear(scope, gate, p + "ffn_down.weight");
            gate.Dispose();
            return down;
        }

        /// <summary>A projection on <paramref name="scope"/>'s device: the whole weight on a single
        /// device (LinearForward, with LoRA and every backend fast path), the rank's shard under
        /// tensor parallelism.</summary>
        protected Tensor Linear(RankScope scope, Tensor input, string weightName)
        {
            if (scope.Degree == 1)
                return LinearForward(input, weightName)
                    ?? throw new InvalidOperationException($"{Config.Architecture}: weight '{weightName}' is missing.");

            long t0 = Stopwatch.GetTimestamp();
            int rows = (int)input.Sizes[0];
            Tensor result;
            if (_tpQuantWeights.TryGetValue(weightName, out QuantizedWeight[] quant))
            {
                QuantizedWeight shard = quant[scope.Rank];
                result = new Tensor(scope.Allocator, DType.Float32, rows, (int)shard.Ne1);
                AddmmQuantManaged(result, input, shard);
            }
            else if (_tpWeights.TryGetValue(weightName, out Tensor[] dense))
            {
                Tensor shard = dense[scope.Rank];
                using Tensor transposed = shard.Transpose();
                result = new Tensor(scope.Allocator, DType.Float32, rows, (int)shard.Sizes[0]);
                Ops.Addmm(result, 0, result, 1.0f, input, transposed);
            }
            else
            {
                throw new InvalidOperationException($"{Config.Architecture}: weight '{weightName}' has no tensor-parallel shard.");
            }
            if (_tpWeightScales.TryGetValue(weightName, out float scale) && scale != 1.0f)
                Ops.Mul(result, result, scale);
            Interlocked.Add(ref _linearTicks, Stopwatch.GetTimestamp() - t0);
            return result;
        }

        // ---------------------------------------------------------------- devices

        /// <summary>Make <paramref name="stage"/>'s first device the one the single-device helpers
        /// (Embedding, LinearForward, RMSNormOp, ...) allocate on and run on.</summary>
        /// <summary>Make <paramref name="stage"/>'s first device the active one (a family's own graphs).</summary>
        protected void EnterGraphStage(int stage) => EnterStage(stage);

        private void EnterStage(int stage)
        {
            if (_mesh == null || _mesh.IsSingleDevice) return;
            _activeStage = stage;
            _allocator = _mesh.Allocator(stage, 0);
            if (IsGgmlBackend) GgmlBasicOps.SetActiveRank(_mesh.GlobalDevice(stage, 0));
        }

        /// <summary>
        /// Mark a tensor just written through a host pointer, so no later device kernel reads a
        /// stale device copy of it. Metal's lazy-sync drains device work before host READS
        /// (GetFloatPtr, GetElementsAsFloat) but has no host-WRITE barrier. Call it right after
        /// the write, and only for tensors actually written on the host: a tensor whose newest
        /// value is still a pending device result must not be invalidated.
        /// </summary>
        protected void HostWritten(Tensor tensor)
        {
            if (IsGgmlBackend && tensor != null)
                GgmlBasicOps.InvalidateTensorHostBuffer(tensor);
        }

        /// <summary>The activation on <paramref name="target"/>; copied through host memory when it
        /// lives elsewhere (stage boundaries carry one [tokens, hidden] tensor).</summary>
        private Tensor MoveTo(Tensor tensor, IAllocator target)
        {
            if (ReferenceEquals(tensor.Storage.Allocator, target))
                return tensor;
            float[] values = TensorToFloatArray(tensor);
            var moved = new Tensor(target, DType.Float32, tensor.Sizes);
            moved.SetElementsAsFloat(values);
            HostWritten(moved);
            tensor.Dispose();
            return moved;
        }

        /// <summary>One copy of <paramref name="hidden"/> per rank of <paramref name="stage"/>;
        /// takes ownership of <paramref name="hidden"/> (it becomes rank 0's copy).</summary>
        private Tensor[] Replicate(Tensor hidden, int stage)
        {
            var copies = new Tensor[_mesh.TensorParallel];
            copies[0] = MoveTo(hidden, _mesh.Allocator(stage, 0));
            float[] values = null;
            for (int r = 1; r < copies.Length; r++)
            {
                IAllocator alloc = _mesh.Allocator(stage, r);
                copies[r] = new Tensor(alloc, DType.Float32, copies[0].Sizes);
                if (IsGgmlBackend || alloc is TensorSharp.Cpu.CpuAllocator)
                {
                    Ops.Copy(copies[r], copies[0]);
                }
                else
                {
                    values ??= TensorToFloatArray(copies[0]);
                    copies[r].SetElementsAsFloat(values);
                    HostWritten(copies[r]);
                }
            }
            return copies;
        }

        /// <summary>A replicated (unsharded) weight resident on (stage, rank)'s device, copied once.</summary>
        protected Tensor Replica(Tensor weight, int stage, int rank)
        {
            IAllocator target = _mesh.Allocator(stage, rank);
            if (ReferenceEquals(weight.Storage.Allocator, target) || IsGgmlBackend)
                return weight;
            return _replicas.GetOrAdd((weight, _mesh.GlobalDevice(stage, rank)), _ =>
            {
                var copy = new Tensor(target, weight.ElementType, weight.Sizes);
                if (target is TensorSharp.Cpu.CpuAllocator)
                    Ops.Copy(copy, weight);
                else
                    copy.SetElementsAsFloat(weight.GetElementsAsFloat((int)weight.ElementCount()));
                return copy;
            });
        }

        private void PreReplicateNormWeights()
        {
            if (_mesh.TensorParallel == 1) return;
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!OwnsLayer(l)) continue;
                int stage = _mesh.StageOf(l);
                var names = new[] { $"blk.{l}.attn_norm.weight", FfnNormWeight(l), MixerPostNormWeight(l), FfnPostNormWeight(l) }
                    .Where(name => name != null).Concat(ReplicatedLayerWeights(l));
                foreach (string name in names)
                {
                    if (!_weights.TryGetValue(name, out Tensor w)) continue;
                    for (int r = 0; r < _mesh.TensorParallel; r++)
                        Replica(w, stage, r);
                }
            }
        }

        public override void Dispose()
        {
            ReleaseDecoderResources();
            base.Dispose();
        }

        /// <summary>Release family resources held by compiled graphs while model files are still mapped.</summary>
        protected virtual void ReleaseFamilyGraphResources() { }

        /// <summary>
        /// Frees the device copies of the rank stacks (every rank's slice of a stacked expert weight under tensor parallelism)
        /// before their weights go. They are kept under the weights' cache keys, GCHandles, which the runtime hands out again to
        /// the next weights made, and the owner release (<see cref="ModelBase"/>'s, while another model is live) does not list
        /// them: a model that releases its device memory to run on keeps them, their host bytes gone once uploaded. Left
        /// behind, a later model's stacks found them as already held under their recycled keys and ran on this model's slices
        /// of other weights: SharedRuntimeConformanceTests.RankGraphsOnGgmlMatchOneDevice (qwen3vl, a second and a third TP2
        /// model made beside the first) failed about one class run in eight on a 4x A40, its third model binding 25 to 29 of
        /// its 36 rank stacks and its tokens off plain greedy's.
        /// </summary>
        private void ReleaseRankStackCopies()
        {
            if (!IsGgmlBackend || _rankStacks.Count == 0) return;
            var keys = new System.Collections.Generic.List<IntPtr>();
            foreach (RankExpertStack stack in _rankStacks.Values)
                if (stack.KeyIfMade != IntPtr.Zero) keys.Add(stack.KeyIfMade);
            if (keys.Count > 0)
                RunWhileOtherGgmlModelsAreIdle(() => GgmlBasicOps.ReleaseHostRanges(Array.Empty<(IntPtr, long)>(), keys));
        }

        private void ReleaseDecoderResources()
        {
            UnregisterDeviceRoomReclaimer();
            ReleaseStepRowBuffers();
            StopHostWarm();
            ReleaseRankStackCopies();
            foreach (RankExpertStack stack in _rankStacks.Values) stack.Dispose();
            _rankStacks.Clear();
            // A cache takes its device copy along, which on ggml_metal may first wait for queued work: not beside another model's
            // step, which submits to the same backend (ggml_ops_host_read_gate.h).
            if (_backend == BackendType.GgmlMetal) RunWhileOtherGgmlModelsAreIdle(ReleaseCachesAndStates);
            else ReleaseCachesAndStates();
            // The executors' own resources (a CUDA executor's doorbell, staging arena, page-locked ranges of the mappings and
            // its last route counts) go before the routing profile is saved and the tiers and mappings are released.
            foreach (TensorSharp.Graph.IGraphExecutor executor in _graphExecutors.Values)
                (executor as IDisposable)?.Dispose();
            _graphExecutors.Clear();
            // The routing profile is saved and the accelerator tiers freed with the graphs gone and before the stacked experts
            // are: a tier outliving its model served the next model mapped at the same addresses (and leaked its buffers).
            DetachRoutingProfile();
            ReleaseExpertTiers();
            // The host experts' packed copies once nothing reads them (the executors' tables and doorbells are gone).
            FreeHostExpertCopies();
            // The stage subgroups' events and scratch buffers once no executor or recording can reduce through them, and
            // before base.Dispose releases the device group whose contexts they live in. The device group stays the model's.
            _mesh?.Dispose();
        }

        private void ReleaseCachesAndStates()
        {
            foreach (Tensor t in AllCacheTensors(_cacheK)) t.Dispose();
            foreach (Tensor t in AllCacheTensors(_cacheV)) t.Dispose();
            _cacheK = _cacheV = null;
            _draftCarry?.Dispose();
            _draftCarry = null;
            _suppressionMask = null;
            foreach (Tensor copy in _replicas.Values) copy.Dispose();
            _replicas.Clear();
            DisposeSlots();
            ClearGraphCache();
            ReleaseDraftChainState();
            ReleaseFamilyGraphResources();
            ReleaseGraphBlockDraft();
            DisposeRecurrentStates();
            DropPendingMedia();
            _nodeRowsLanding?.Dispose();
            _nodeRowsLanding = null;
        }
    }
}
