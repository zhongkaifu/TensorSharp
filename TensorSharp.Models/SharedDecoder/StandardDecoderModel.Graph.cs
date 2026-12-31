// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

using TensorSharp.GGML;

using TensorSharp.Graph;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// Whole-forward graphs on the GGML backends. A step - one request's prefill chunk or decode
    /// token, or several requests' rows over their slots - is emitted as ONE ggml graph: every
    /// layer's norms, projections, rotary, cache writes, attention (per sequence, on its slot),
    /// recurrent mixers and FFN or experts, then the head. The family contributes only what is
    /// its own (<see cref="EmitQueryKey"/>, <see cref="EmitRecurrentMixer"/>); everything else is
    /// the runtime's, written once for every family. A step the lowering cannot express runs the
    /// per-op path, unchanged.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Test seam: false keeps every step on the per-op path.</summary>
        internal bool GraphLoweringEnabled { get; set; } = true;

        /// <summary>Steps served by a whole-forward graph (tests check the lowering ran).</summary>
        internal int GraphRuns { get; private set; }

        /// <summary>Causal mask inputs the traced steps emitted (<see cref="GraphStep.ChunkMask"/>,
        /// <see cref="GraphStep.CausalMask"/>): one a sequence and step, whatever the attention layers.</summary>
        internal long CausalMaskInputs { get; private set; }

        /// <summary>Tests: a step caches only the last causal mask of each kind it emitted, as before masks were cached per
        /// sequence (a step of several sequences then emitted every sequence's mask again in every attention layer).</summary>
        internal bool SingleMaskCacheForTests { get; set; }

        private string _graphDeclined;

        /// <summary>The family's rotary as one ggml rope over [head_dim, heads, rows]; null when
        /// the family has none the graph can express (the step then runs per op).</summary>
        protected virtual RotarySpec GraphRotary => null;

        /// <summary>The family's attention carries no positional encoding (NoPE: Nemotron-H's attention layers, GLM-5.3 Flash's
        /// MLA layers; their recurrent layers carry position), so it lowers with no <see cref="GraphRotary"/> and the default
        /// <see cref="EmitQueryKey"/> leaves Q and K as projected. This is how a family says NoPE: a <see cref="RotarySpec"/>
        /// rotates at least two dimensions (it has no zero-width form), and a family whose layers mix rotated and NoPE attention
        /// rotates in its own <see cref="EmitQueryKey"/>.</summary>
        protected virtual bool AttentionIsPositionless => false;

        /// <summary>
        /// The family's graphs add a selected text LoRA adapter's delta to every product of a weight it adapts
        /// (<see cref="GraphStep.MatMul"/>: <c>W x + BT^T (AT^T x)</c>, stamped for the forward audit), so a step with an adapter
        /// runs as graphs instead of per op. Such steps are traced every time (a kept decode step would not stamp the audit).
        /// The family lists the weights it adapts (<see cref="ModelBase.TextLoraWeightRefusal"/>): products outside
        /// <see cref="GraphStep.MatMul"/> (routed experts, row blocks) are not adapted.
        /// </summary>
        protected virtual bool AppliesTextLoraInGraphs => false;

        /// <summary>Tests: whether a selected adapter's steps run as graphs (<see cref="AppliesTextLoraInGraphs"/>).</summary>
        internal bool TextLoraRunsInGraphs => AppliesTextLoraInGraphs;

        /// <summary>The family's attention lowers to the graph: it has a graph rotary, or needs none.</summary>
        private protected bool AttentionLowers => GraphRotary != null || AttentionIsPositionless;

        /// <summary>Per-head transforms of Q [head_dim, heads, rows] and K [head_dim, kv_heads, rows]
        /// before attention: the rotary, plus whatever the family adds (QK-norm, a position-dependent
        /// query scale). The default rotates both with <see cref="GraphRotary"/>.</summary>
        protected virtual void EmitQueryKey(GraphStep step, int layer, ref int q, ref int k)
        {
            if (GraphRotary == null && AttentionIsPositionless) return;
            q = step.Rope(q, GraphRotary);
            k = step.Rope(k, GraphRotary);
        }

        /// <summary>A recurrent layer's mixer over the normed input [hidden, rows], per sequence on
        /// that sequence's state (<see cref="GraphStep.SequenceState"/>); returns [hidden, rows].</summary>
        protected virtual int EmitRecurrentMixer(GraphStep step, int layer, int normed)
            => throw new NotSupportedException($"{Config.Architecture} has no graph recurrent mixer.");

        /// <summary>Whether the family's recurrent layers lower to the graph.</summary>
        protected virtual bool RecurrentMixerLowers => false;

        /// <summary>Let ggml-metal reorder the graph for concurrency. Off by default: it widens the
        /// live set and measured slower on some families; a family opts in where it measures faster.</summary>
        protected virtual bool GraphConcurrencyReorder => false;

        /// <summary>On ggml_cuda the steps' graphs run ggml-cuda's graph optimizer hook before they are allocated
        /// (<see cref="GraphProgram.BackendFusions"/>), so its fusions get the allocation dependencies they need at every width
        /// (the routed experts' weighted sum in prompt steps). Opted in per family where measured. Default: no.</summary>
        protected virtual bool GgmlCudaBackendFusions => false;

        /// <summary>A prompt chunk's step may round the rows of its products with quantized weights to INT8 where the executor gains by it
        /// (<see cref="GraphProgram.PromptInt8Activations"/>); a step that also holds a reply's row or a short tail never does
        /// (<see cref="RoundsStep"/>). The family's default, for one whose quality was measured; <c>--prompt-products</c>
        /// (<see cref="PromptProductsConfig"/>) decides for any. Default: no.</summary>
        protected virtual bool RoundsPromptRows => false;

        private readonly PromptProducts? _promptProducts = PromptProductsConfig.Current;
        internal bool PromptRowsRound => _promptProducts is { } chosen ? chosen == PromptProducts.Int8 : RoundsPromptRows;

        /// <summary>Whether a step of <paramref name="counts"/> rows a sequence rounds them so: every sequence forwards a chunk of its prompt. (The mark is the
        /// whole step's, and a decode step or a tail of a few rows that runs alone never rounds.)</summary>
        private bool RoundsStep(GraphRequest request, int[] counts)
            => request.PromptChunks && PromptRowsRound && Array.TrueForAll(counts, static c => c > SmallChunkRows);

        /// <summary>A step's products of a few rows with several quantized matrices may run together where the executor has a kernel for it
        /// (<see cref="GraphProgram.GroupedRowProducts"/>): the same values, fewer launches. Opted in per family where the gain was measured.
        /// Default: no.</summary>
        protected virtual bool GroupsRowProducts => false;

        /// <summary>A family that emits its own routed experts and sizes them by <see cref="GraphStep.FeedForwardRows"/> lets a
        /// prompt step's last layer run them on the rows the head reads only (<see cref="PrunesLastLayerRows"/>); the runtime's
        /// own MoE sizes its routes by the step's rows, which that cut leaves it (<see cref="GraphStep.PruneToLastRows"/>).
        /// Default: no.</summary>
        protected virtual bool PrunesExpertLastLayer => false;

        /// <summary>A layer's feed-forward, or what joins it to the stream, writes a state that later steps read (Inkling 2's ends in a
        /// convolution). No step may leave it out then; in every other family a step whose stream nothing reads runs no feed-forward
        /// after its last cache (<see cref="UnreadStreamFrom"/>). Default: no.</summary>
        protected virtual bool FeedForwardWritesState => false;

        /// <summary>
        /// Whether a step's rows take the family's float weight <paramref name="weight"/> (dense F32, or a matrix stored as F16 /
        /// BF16) exactly on a GGML GPU backend: as one product a row (a batched mat-vec over F32 activations, the kernel a one-row
        /// step runs) instead of one matrix product over the rows, which ggml-cuda runs at reduced precision once a step has a
        /// few rows (an F32 weight on TF32 tiles from 4 rows on Ampere; an F16 / BF16 weight on tiles that round the activations
        /// to F16 / BF16 from 2 rows) and ggml-metal / ggml-vulkan over F16 tiles. A row's product then does not depend on how
        /// many rows share its step: a request batched with others computes what it computes alone. For a model whose outputs
        /// are step functions of these products (DeepSeek: its trained cache rounding and sparse routing move bins at 1e-3 errors;
        /// the legacy engine kept every F32 projection exact). <see cref="GraphStep.MatMul(string, int, int)"/> applies it to a
        /// float weight's product over the columns it is given; <see cref="EmitMoe"/> to an F32 routed-expert stack (each row's
        /// experts gathered and applied as mat-vecs: memory per row, so only where the stack is F32). Default: no (the faster
        /// product).
        /// </summary>
        protected virtual bool ExactFloatRowProducts(string weight) => false;

        /// <summary>A float matrix's product shape for <see cref="ExactFloatRowProducts"/>: a dense 2-D F32 weight or a 2-D F16 /
        /// BF16 one held as stored (its inputs, outputs); <paramref name="rank"/>'s shard where the ranks split it.</summary>
        private bool TryFloatMatrix(string weight, out long inputs, out long outputs, int rank = -1)
        {
            if (rank >= 0 && _tpWeights.TryGetValue(weight, out Tensor[] denseShards))
            {
                Tensor shard = denseShards[rank];
                (inputs, outputs) = shard.DimensionCount == 2 ? (shard.Sizes[1], shard.Sizes[0]) : (0, 0);
                return shard.DimensionCount == 2;
            }
            if (rank >= 0 && _tpQuantWeights.TryGetValue(weight, out QuantizedWeight[] shards))
            {
                QuantizedWeight shard = shards[rank];
                (inputs, outputs) = shard.GgmlType is 1 /* F16 */ or 30 /* BF16 */ ? (shard.Ne0, shard.Ne1) : (0, 0);
                return shard.GgmlType is 1 or 30;
            }
            if (_weights.TryGetValue(weight, out Tensor dense) && dense.DimensionCount == 2)
            {
                (inputs, outputs) = (dense.Sizes[1], dense.Sizes[0]);
                return true;
            }
            if (_quantWeights.TryGetValue(weight, out QuantizedWeight q) && q.GgmlType is 1 /* F16 */ or 30 /* BF16 */)
            {
                (inputs, outputs) = (q.Ne0, q.Ne1);
                return true;
            }
            (inputs, outputs) = (0, 0);
            return false;
        }

        /// <summary>Whether this backend runs <see cref="ExactFloatRowProducts"/> as mat-vecs: the GGML GPU backends (the
        /// managed and GGML CPU products already keep F32).</summary>
        private bool ExactFloatProductsHere => _backend is BackendType.GgmlCuda or BackendType.GgmlMetal or BackendType.GgmlVulkan
                                               || (ExactFloatProductsForTests.Value && IsGgmlBackend);

        /// <summary>Tests: a GGML CPU backend's programs take the exact float rows as a GGML GPU backend's do (their graph shapes,
        /// on ggml-cpu's loopback ranks where ggml-metal's cannot run every family's ranked nodes).</summary>
        internal static readonly System.Threading.AsyncLocal<bool> ExactFloatProductsForTests = new();

        /// <summary>
        /// Whether a step that reads only each sequence's last row (its logits or its final hidden row) runs the last layer's
        /// feed-forward on those rows alone, as llama.cpp's graphs do: the stream leaving the last layer's mixer is cut to the
        /// sequences' last rows, and the other rows' feed-forward (dead work: nothing reads it) is not computed. The rows kept
        /// take products of fewer rows (a matrix-vector kernel where the step had a matrix-matrix one), so their logits round
        /// differently from the unpruned step's: off by default, a family opts in where it measures faster and its parity
        /// holds. A step reading every row's logits or the final rows, captures past the stack, draft follows and a drafter that
        /// reads the stream leaving the stack never prune (<see cref="PrunesLastLayer"/>). Tensor-parallel ranks prune alike, except
        /// under a vocabulary-split head (<see cref="EmitRankedStep"/>).
        /// </summary>
        protected virtual bool PrunesLastLayerRows => false;

        /// <summary>
        /// Whether a prompt step that reads only each sequence's last row runs the model's KV-shared tail (the layers from
        /// <see cref="KvSharedTailStart"/> on, each attending an earlier layer's cache and writing none) on those rows alone, as
        /// llama.cpp's Gemma 4 graphs do from n_layer_kv_from_start: the stream is cut to the sequences' last rows before the
        /// tail, and the other rows' work there, which no cache and no output reads, is not done (20 of Gemma 4 E2B's 35 layers,
        /// 18 of E4B's 42). The kept rows take products of fewer rows, so their logits round apart from the unpruned step's: a
        /// family opts in where it measures faster and its parity holds. The steps <see cref="PrunesLastLayer"/> refuses, decode
        /// steps (their inputs advance in place) and multi-axis rotary steps are never pruned. Tensor-parallel ranks prune alike
        /// (<see cref="EmitRankedStep"/>): each sums its partials over the kept rows only.
        /// </summary>
        protected virtual bool PrunesKvSharedRows => false;

        /// <summary>The first layer of the model's KV-shared tail: every layer from it on shares an earlier layer's cache
        /// (<see cref="KvSourceLayer"/>) and keeps no recurrent state; -1 without one.</summary>
        private int KvSharedTailStart
        {
            get
            {
                if (_kvSharedTailStart != int.MinValue) return _kvSharedTailStart;
                int start = Config.NumLayers;
                while (start > 0 && SharesKv(start - 1) && IsAttentionLayer(start - 1)) start--;
                return _kvSharedTailStart = start < Config.NumLayers ? start : -1;
            }
        }

        private int _kvSharedTailStart = int.MinValue;

        /// <summary>A family's step state that holds a value per row of the step (Gemma 4's per-layer embeddings), cut to each
        /// sequence's last row before the step's rows are (<see cref="PrunesKvSharedRows"/>; <see cref="EmitLastRows"/> while the
        /// step still has its rows). Default: nothing.</summary>
        protected virtual void PruneStepRows(GraphStep step) { }

        /// <summary>
        /// Whether a prompt chunk on ggml-vulkan writes its K/V rows by index and attends the padded F16 cache window, as decode
        /// rows do (and every chunk does on ggml-metal and ggml-cuda, GraphCapabilities.PaddedCacheAttention), instead of F32
        /// copies of the whole cached prefix concatenated with its own rows (a cast and a concat a layer, then flash attention
        /// over F32 K/V). Off by default: a family opts in once its prompts are validated that way on ggml-vulkan.
        /// </summary>
        protected virtual bool PadsPromptWindowsOnVulkan => false;

        /// <summary>A reason the current configuration cannot run whole-forward graphs, or null.</summary>
        private string GraphUnsupportedReason()
        {
            if (!GraphLoweringEnabled) return "disabled";
            if (GraphExecutor == null) return "this backend registers no graph executor";
            if (_mesh.TensorParallel > 1 && !_rankGraphs) return "tensor-parallel placement";
            // A node of a multi-node pipeline runs its stages as graphs (NodePipeline) for a family that runs only as graphs; a
            // family with per-op layers keeps the per-op stage protocol, whose speculative verify runs per op too.
            if (LayerSplitGroup != null && !RequiresGraphs) return "multi-node pipeline";
            if (!AttentionLowers) return "the family has no graph rotary";
            if (_anyRecurrent && !RecurrentMixerLowers) return "recurrent layers without a graph mixer";
            if (StepAdapter != null && !AppliesTextLoraInGraphs) return "a request adapter is selected";
            for (int l = 0; l < Config.NumLayers; l++)
                if (_moeLayer[l] && IsExpertLayerOffloaded(l) && !GraphExecutor.Capabilities.HostExperts) return "host-offloaded experts";
            DType kv = _kvCacheDtype.ToDType();
            if (kv != DType.Float32 && kv != DType.Float16 && kv != DType.Q8_0 && kv != DType.Q4_0) return $"KV dtype {kv}";
            if (kv == DType.Q8_0 || kv == DType.Q4_0)
                for (int l = 0; l < Config.NumLayers; l++)
                    if (IsAttentionLayer(l) && !GraphExecutor.TakesKvCacheFormat(KvGgmlType(kv), KeyDimOf(l), ValueDimOf(l)))
                        return $"KV dtype {kv} on this backend's executor";
            // An executor that takes the block format in its attention kernels and row writes only (not in every view of a cache:
            // direct CUDA's q8_0) serves the families whose attention is those kernels' alone.
            if ((kv == DType.Q8_0 || kv == DType.Q4_0) && !GraphExecutor.Capabilities.QuantizedKvCache && !AttentionRoutesTakeQuantizedKv)
                return $"KV dtype {kv} with {Config.Architecture}'s attention routes on this backend's executor";
            return null;
        }

        /// <summary>Tests: why this model runs no whole-forward graphs (null where it runs them).</summary>
        internal string GraphRefusalForTests => GraphUnsupportedReason();

        /// <summary>Whether every route this family's attention takes reads and writes its K/V caches through the plain
        /// attention and row writes (no extra key caches, no selective-attention regions or masks of its own), so an executor
        /// that takes a block-quantized cache in those alone (<see cref="IGraphExecutor.TakesKvCacheFormat"/> without
        /// <see cref="GraphCapabilities.QuantizedKvCache"/>) runs the family's graphs over one. Default true, except for a family
        /// with sliding-window layers (<see cref="SlidingWindow"/>): their bands are selections read on the device
        /// (<see cref="GraphCapabilities.BandMasksOnDevice"/>, F16 only on direct CUDA), and their rings' rows wrap past the last
        /// cell, which direct CUDA's q8_0 row writes do not take (its writes of a recorded step's rows are not taken modulo the
        /// cells), so such a family keeps a block-quantized cache off that executor's graphs (its per-op path runs it).</summary>
        protected virtual bool AttentionRoutesTakeQuantizedKv => !(_anySlidingWindow ??= AnySlidingWindow());

        private bool? _anySlidingWindow;

        private bool AnySlidingWindow()
        {
            for (int l = 0; l < Config.NumLayers; l++)
                if (SlidingWindow(l) > 0) return true;
            return false;
        }

        private readonly Dictionary<string, IGraphExpertWeights> _graphExpertSets = new();

        /// <summary>Step kinds (shape, emitter) that ran as recorded programs: a streaming executor runs
        /// later steps of the kind as they are emitted.</summary>
        private readonly HashSet<string> _streamedKinds = new();

        /// <summary>The recorded program of each streamed kind: its readers per node let a stream release
        /// tensors after their last use.</summary>
        private readonly Dictionary<string, GraphProgram> _streamTemplates = new();

        /// <summary>The streamed kinds of steps that keep their recurrent states' snapshots (verify windows): only their
        /// emission reads the states' verify buffers (<see cref="ForgetProgramsKeyedOtherwise"/>).</summary>
        private readonly HashSet<string> _snapshotStreamedKinds = new();

        /// <summary>A stacked expert weight with its members (each a quantized weight with its own
        /// resident copy), for executors that run routed experts one at a time.</summary>
        private IGraphExpertWeights ExpertSet(string name, StackedExpertWeights stacked)
        {
            lock (_graphExpertSets)
            {
                if (_graphExpertSets.TryGetValue(name, out IGraphExpertWeights set)) return set;
                string baseName = name.EndsWith(".weight", StringComparison.Ordinal) ? name[..^7] : name;
                var members = new QuantizedWeight[stacked.NumExperts];
                for (int e = 0; e < members.Length; e++)
                    _quantWeights.TryGetValue($"{baseName}.{e}.weight", out members[e]);
                // An offloaded layer on a tensor executor: its stacks carry the model's expert host (host compute, tier).
                ModelExpertHost host = ExpertLayerOf(name) is int layer and >= 0 ? HostFor(layer) : null;
                return _graphExpertSets[name] = host != null
                    ? new HostedExpertSet(stacked, members, host)
                    : new GraphExpertSet(stacked, members);
            }
        }

        /// <summary>The layer of a stacked expert weight's name (blk.N.ffn_*_exps.weight), or -1.</summary>
        private static int ExpertLayerOf(string name)
        {
            if (!name.StartsWith("blk.", StringComparison.Ordinal)) return -1;
            int dot = name.IndexOf('.', 4);
            return dot > 4 && int.TryParse(name.AsSpan(4, dot - 4), out int layer) ? layer : -1;
        }

        private readonly Dictionary<(string Name, int Rank), IGraphExpertWeights> _rankExpertSets = new();

        /// <summary>Rank <paramref name="rank"/>'s slices of a stacked expert weight (each member's shard, sharded like a
        /// dense feed-forward), or null when the members were not sharded.</summary>
        private IGraphExpertWeights RankExpertSet(string name, int rank)
        {
            lock (_rankExpertSets)
            {
                if (_rankExpertSets.TryGetValue((name, rank), out IGraphExpertWeights set)) return set;
                if (_rankStacks.TryGetValue((name, _mesh.GlobalDevice(StageOfWeight(name), rank)), out RankExpertStack own))
                    return _rankExpertSets[(name, rank)] = own;
                if (!_stackedExpertWeights.TryGetValue(name, out StackedExpertWeights stacked)) return null;
                string baseName = name.EndsWith(".weight", StringComparison.Ordinal) ? name[..^7] : name;
                var members = new QuantizedWeight[stacked.NumExperts];
                for (int e = 0; e < members.Length; e++)
                {
                    if (!_tpQuantWeights.TryGetValue($"{baseName}.{e}.weight", out QuantizedWeight[] shards)) return null;
                    members[e] = shards[rank];
                }
                return _rankExpertSets[(name, rank)] = new ExpertShards(members);
            }
        }

        /// <summary>One rank's slices of a stacked expert weight: its members' shards (no stacked copy; executors that run
        /// routed experts through the members read them one at a time).</summary>
        private sealed class ExpertShards : IGraphExpertWeights
        {
            private readonly QuantizedWeight[] _members;

            public ExpertShards(QuantizedWeight[] members)
            {
                _members = members;
                foreach (QuantizedWeight m in members) Bytes += m.RawBytes;
                CacheKey = GraphIdentity.Of(this);
            }

            public int Format => _members[0].GgmlType;
            public long Ne0 => _members[0].Ne0;
            public long Ne1 => _members[0].Ne1;
            public long Ne2 => _members.Length;
            public IntPtr Data => IntPtr.Zero;
            public IntPtr CacheKey { get; }
            public long Bytes { get; }
            public IGraphWeight Expert(int index) => _members[index];
        }

        private sealed class GraphExpertSet : IGraphExpertWeights
        {
            private readonly StackedExpertWeights _w;
            private readonly QuantizedWeight[] _members;

            public GraphExpertSet(StackedExpertWeights w, QuantizedWeight[] members) { _w = w; _members = members; }

            public int Format => _w.GgmlType;
            public long Ne0 => _w.PerExpertNe0;
            public long Ne1 => _w.PerExpertNe1;
            public long Ne2 => _w.NumExperts;
            public IntPtr Data => _w.Data;
            public IntPtr CacheKey => _w.CacheKey;
            public long Bytes => _w.TotalRawBytes;

            public IGraphWeight Expert(int index) => _members[index]
                ?? throw new NotSupportedException($"expert {index} has no member weight");
        }

        private protected static int KvGgmlType(DType dt) => dt switch
        {
            DType.Float32 => GraphFormat.F32,
            DType.Float16 => GraphFormat.F16,
            DType.Q4_0 => GraphFormat.Q4_0,
            DType.Q8_0 => GraphFormat.Q8_0,
            _ => throw new ArgumentException($"Unsupported KV cache dtype: {dt}"),
        };

        // Decode graphs (every sequence one row) are replayed while their trace matches.
        private const int GraphCacheEntries = 32;   // decode + verify widths x window buckets

        /// <summary>
        /// With a block drafter attached, the graphs each whole-layer stage keeps for replay (each stage's step is a graph of its
        /// own on its own device), of which every one past <see cref="MinDrafterGraphCacheEntries"/> only while its device keeps
        /// the memory budget's headroom free (<see cref="TrimGraphCache"/>): a speculating request cycles through a verify window
        /// of every width beside the one-row step, and the drafter's programs. One budget of <see cref="GraphCacheEntries"/> for
        /// every stage had held fewer graphs than a DSpark request steps through on a four-stage split, so the least used ones -
        /// the one-row step a drafter that proposes nothing takes, the short verify windows - were evicted between uses and
        /// traced and compiled again on each device: a step that built its graph cost 30-50 ms more than one that replayed it
        /// (DeepSeek V4.1 1017 on 4 A40s, whose one-row DSpark step replayed costs what its plain decode step does).
        /// </summary>
        private const int DrafterGraphCacheEntries = 64;

        /// <summary>The graphs a stage keeps with a block drafter however short its device is.</summary>
        private const int MinDrafterGraphCacheEntries = 8;

        /// <summary>Tests: the free and total bytes the graph cache's bound reads (<see cref="GraphCacheSpareBytes"/>) in place of
        /// the stage's device's.</summary>
        internal Func<(long Free, long Total)> GraphCacheDeviceMemoryForTests { get; set; }

        /// <summary>Tests: the graphs stage <paramref name="stage"/> keeps for replay.</summary>
        internal int CachedGraphsForTests(int stage)
        {
            int count = 0;
            foreach (CachedGraph entry in _graphCache.Values)
                if (entry.Stage == stage) count++;
            return count;
        }

        /// <summary>
        /// Bound the cached graphs once one was added on <paramref name="stage"/>, the least recently run going first. Without a
        /// block drafter: <see cref="GraphCacheEntries"/> in all, as ever. With one: <see cref="DrafterGraphCacheEntries"/> of the
        /// stage's own, and past <see cref="MinDrafterGraphCacheEntries"/> only while its device has spare bytes beside the memory
        /// budget's headroom (<see cref="GpuMemoryBudget"/>): a replayable graph keeps its own compute memory on the device
        /// (<see cref="GraphPlanCensus.ComputeBytes"/>), and a device without room for a step's allocation drops every cached
        /// graph (<see cref="FreeGraphMemory"/>), so the graphs a stage keeps go first.
        /// </summary>
        private void TrimGraphCache(int stage)
        {
            if (!KeepsDrafterGraphs)
            {
                while (_graphLru.Count > GraphCacheEntries) EvictGraph(_graphLru.Last);
                return;
            }
            int count = CachedGraphsForTests(stage);
            long spare = count > MinDrafterGraphCacheEntries ? GraphCacheSpareBytes() : long.MaxValue;
            for (LinkedListNode<(ulong, ulong)> node = _graphLru.Last;
                 node != null && (count > DrafterGraphCacheEntries || (spare < 0 && count > MinDrafterGraphCacheEntries));)
            {
                LinkedListNode<(ulong, ulong)> newer = node.Previous;
                CachedGraph entry = _graphCache[node.Value];
                if (entry.Stage == stage)
                {
                    // (Without a budget it is long.MaxValue. The first graph's bytes had wrapped it round, and the 65th graph dropped 57:
                    // on an M5 Pro Qwen4-35B-A3B's agent tasks lost their plans every few seconds.)
                    if (spare != long.MaxValue) spare += entry.ComputeBytes;
                    EvictGraph(node);
                    count--;
                }
                node = newer;
            }
        }

        /// <summary>
        /// Whether the step's work is sized to its devices' room (StandardDecoderModel.Slots.cs: prompt steps to the room they
        /// have, PromptRowsWithinRoom; the prompt arena given back to decode steps short of it; a pooled slot's verify buffers
        /// released; a new slot admitted beside the narrowest prompt step): the slots are admitted by device memory and every
        /// device of the step reports its room (<see cref="StepDevicesReportRoom"/>), one device being the mesh of one. Its
        /// replayable graphs are not bounded by it: each keeps a few MB of arena (Qwen3.8 Flash Next's 20 decode, verify and draft
        /// graphs held 42 MB), and evicting them past eight whenever the device sat under a slot's room rebuilt one every step (an
        /// MTP request decoded at 17 tok/s against 87). On ggml_metal a plan keeps more, 158 MB for a window of 8 rows of
        /// Qwen4-35B-A3B; there those of ended requests are given back first when memory runs short (<see cref="DropEndedGraphs"/>).
        /// </summary>
        private bool BoundsReplayGraphsByDeviceRoom => LayerSplitGroup == null && AdmitsSlotsByDeviceMemory && StepDevicesReportRoom;

        /// <summary>Every device of a step reports its room (<see cref="DeviceReportsRoom"/>): the one device, or each (stage, rank)
        /// of the mesh. Executor properties only: no device is read.</summary>
        private bool StepDevicesReportRoom
        {
            get
            {
                for (int stage = 0; stage < _mesh.Stages; stage++)
                    for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                        if (!DeviceReportsRoom(_backend, _mesh.IsSingleDevice, stage, rank)) return false;
                return true;
            }
        }

        /// <summary>
        /// Whether device (<paramref name="stage"/>, <paramref name="rank"/>) of a step on <paramref name="backend"/> reports the
        /// room its work is sized to (<see cref="StepDeviceRoom"/>): one ggml_cuda device, where the sizing was measured, and one
        /// ggml_vulkan device, whose reading is its VRAM heap's memory budget (TSGgml_DeviceMemoryInfo, ggml_ops_vulkan_memory.cpp:
        /// other processes counted, 0.009 ms a query), and one ggml_metal device, whose room is the unified memory's
        /// (<see cref="DeviceRoomReading"/>). A mesh's devices answer here as their executors report a reading of their own
        /// (<see cref="MeshDeviceMemory"/>, each device's).
        /// </summary>
        internal static bool DeviceReportsRoom(BackendType backend, bool singleDevice, int stage, int rank)
            => singleDevice ? backend is BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.GgmlMetal
                // A mesh's devices: each ggml_cuda or ggml_vulkan rank read by its GGML rank (TSGgml_DeviceMemoryInfoOfRank, its
                // arenas by TSGgml_SharedArenaBytesOfRank: StepRoomWithArenas), each direct-CUDA device by its allocator.
                : backend is BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.Cuda;

        /// <summary>The room the step's work is sized to: the one device's (<see cref="DeviceMemoryProbe"/>), or the tightest of the
        /// mesh's devices (<see cref="MeshDeviceMemory"/>: the least free); null where a device cannot say.</summary>
        private (long Free, long Total)? StepDeviceRoom()
        {
            if (_mesh.IsSingleDevice) return DeviceRoomReading();
            (long Free, long Total)? tightest = null;
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                {
                    if (MeshDeviceMemory(stage, rank) is not { } m) return null;
                    if (tightest is not { } t || m.Free < t.Free) tightest = m;
                }
            return tightest;
        }

        /// <summary>Whether the graph cache keeps a block drafter's graphs: a drafter is attached, or on a node of a multi-node
        /// pipeline the nodes agreed on one the driver drafts with (the node's stages step through the same verify windows, and
        /// a slot's admission releases them alike).</summary>
        private bool KeepsDrafterGraphs => HasDFlash || _nodeDraftTargets != null;

        /// <summary>Tests: <see cref="KeepsDrafterGraphs"/>.</summary>
        internal bool KeepsDrafterGraphsForTests => KeepsDrafterGraphs;

        /// <summary>
        /// A request's slot finds no room: the graphs a block drafter's cache keeps past <see cref="MinDrafterGraphCacheEntries"/> a
        /// stage go (the least recently run first), their compute memory with them - the cache grows into a device's spare room,
        /// and a slot outranks the replays it buys (a second DSpark request at once on V4.1's 4 A40s had found its stage 880 MB
        /// short). Returns the graphs dropped; nothing without a drafter.
        /// </summary>
        private int ReleaseDrafterGraphs()
        {
            if (!KeepsDrafterGraphs) return 0;
            int dropped = 0;
            var counts = new Dictionary<int, int>();
            foreach (CachedGraph entry in _graphCache.Values) counts[entry.Stage] = counts.GetValueOrDefault(entry.Stage) + 1;
            for (LinkedListNode<(ulong, ulong)> node = _graphLru.Last; node != null;)
            {
                LinkedListNode<(ulong, ulong)> newer = node.Previous;
                int stage = _graphCache[node.Value].Stage;
                if (counts[stage] > MinDrafterGraphCacheEntries)
                {
                    counts[stage]--;
                    EvictGraph(node);
                    dropped++;
                }
                node = newer;
            }
            return dropped;
        }

        /// <summary>The current stage's device's free bytes past the memory budget's headroom and reservations, below zero when the
        /// device is already inside the headroom (<see cref="GpuMemoryBudget.SpareBytes"/> stops at zero, which the bound cannot
        /// tell from a device with exactly no spare room); long.MaxValue where the backend keeps no device budget
        /// (<see cref="GpuMemoryBudget.AppliesTo"/>) or the device cannot be read.</summary>
        private long GraphCacheSpareBytes()
        {
            long free, total;
            if (GraphCacheDeviceMemoryForTests is { } stand) (free, total) = stand();
            else if (!GpuMemoryBudget.AppliesTo(_backend) || !GgmlBasicOps.TryGetDeviceMemoryInfo(out free, out total) || total <= 0)
                return long.MaxValue;
            long reserved = _activeStage == 0 ? GpuMemoryBudget.ReservedBytes(_backend, GpuMemoryBudget.GgmlDevice) : 0;
            return free - GpuMemoryBudget.ResolveHeadroomBytes(total) - Math.Max(0, reserved);
        }

        private void EvictGraph(LinkedListNode<(ulong, ulong)> node)
        {
            _graphLru.Remove(node);
            _graphCache.Remove(node.Value, out CachedGraph old);
            old?.Dispose();
        }

        private readonly Dictionary<(ulong, ulong), CachedGraph> _graphCache = new();
        private readonly LinkedList<(ulong, ulong)> _graphLru = new();

        /// <summary>A compiled program kept for replay, with the buffers its results land in.</summary>
        internal sealed class CachedGraph : IDisposable
        {
            public required IGraphPlan Plan { get; init; }
            internal int WarmedVerifyWidth { get; set; }
            /// <summary>The step's results, in the order they were declared (GraphStep.Output).</summary>
            public float[][] Outputs => Plan.Outputs;
            /// <summary>The whole-layer stage whose device the graph runs on (0 on one device).</summary>
            public int Stage { get; set; }
            /// <summary>The storages of the state leaves the plan binds (<see cref="DropGraphsBinding"/>); null once they are gone and
            /// it waits to move to a step's (<see cref="TryUnbindGraph"/>).</summary>
            public Storage[] States { get; set; } = Array.Empty<Storage>();
            /// <summary>The program without its states' identities (<see cref="GraphEmitter.StructuralSignature"/>): a plan of the same
            /// structure can move to another step's states (<see cref="TakeMovedGraph"/>).</summary>
            public (ulong, ulong) Structure { get; set; }
            /// <summary>A request whose states the plan binds ended since it last ran (<see cref="NoteRequestEnded"/>).</summary>
            public bool RequestEnded { get; set; }
            /// <summary>The device bytes the graph keeps for its intermediates between runs (0 where its plan does not say, and
            /// before its first run).</summary>
            public long ComputeBytes => (Plan as IGraphPlanCensus)?.Census?.ComputeBytes ?? 0;

            /// <summary>The sliding-window masks (their nodes) the built program reads; null where its step registered none. A
            /// step that finds this graph by its signature (it keeps no program of its own; the same node numbers)
            /// asks it which of its masks are read (<see cref="GraphStep.SlidingFloorInWindow"/>).</summary>
            public HashSet<int> ReadNodes { get; init; }

            public void Dispose() => Plan.Dispose();
        }

        private sealed record PackedPromptEmbedding(byte[] Data, int Format, int Rows);

        private readonly bool _usePackedPromptEmbedding =
            Environment.GetEnvironmentVariable("TS_PACKED_PROMPT_EMBEDDING") == "1";

        /// <summary>Stage only the selected rows at their original bit width. The same device plan expands them and
        /// consumes the resulting F32 embedding, so no device-resident copy of the entire vocabulary is required.</summary>
        private unsafe PackedPromptEmbedding PreparePackedPromptEmbedding(int[] tokens)
        {
            if (!_usePackedPromptEmbedding || tokens.Length < 128 || !_mesh.IsSingleDevice || _rankGraphs || StepAdapter != null || !EmbedsOnThisNode
                || !_quantWeights.TryGetValue("token_embd.weight", out QuantizedWeight table) || !table.HasHostData
                || table.Ne0 != Config.HiddenSize || table.HasBonsaiEmbeddingInverse
                || GraphExecutor?.TakesPackedPromptEmbedding(table.GgmlType, table.Ne0) != true)
                return null;
            foreach (int token in tokens)
                if (token < 0 || token >= table.Ne1)
                    throw new ArgumentOutOfRangeException(nameof(tokens), "A token is outside the embedding table.");

            long rowBytes = NativeDequant.RowSize(table.GgmlType, table.Ne0);
            byte[] data = GC.AllocateUninitializedArray<byte>(checked((int)(rowBytes * tokens.Length)));
            fixed (byte* destination = data)
            {
                nint host = table.Data, upload = (nint)destination;
                Parallel.For(0, tokens.Length, row =>
                    Buffer.MemoryCopy((byte*)host + tokens[row] * rowBytes, (byte*)upload + row * rowBytes, rowBytes, rowBytes));
            }
            BeginEmbeddingStep(tokens);
            return new PackedPromptEmbedding(data, table.GgmlType, tokens.Length);
        }

        /// <summary>What a step receives and returns besides advancing the caches.</summary>
        private sealed record GraphRequest
        {
            /// <summary>Logits of each sequence's last row, or of every row.</summary>
            public bool LastRowLogits { get; init; } = true;
            public bool AllRowLogits { get; init; }
            /// <summary>Every row's greedy token (the largest logit, a tie to the lower id) in place of its logits: a greedy
            /// verify reads back an id a row, where it had read the whole vocabulary's logits and scanned them on the host.</summary>
            public bool GreedyIds { get; init; }
            /// <summary>With <see cref="GreedyIds"/>, tokens never picked (<see cref="TensorSharp.Graph.GraphCapabilities.GreedyIdSuppression"/>):
            /// the head adds their mask before the pick. Null for none.</summary>
            public GreedySuppression Suppression { get; init; }
            /// <summary>With <see cref="GreedyIds"/> and <see cref="LastRowLogits"/>, the sequences (indices in sequence order,
            /// ascending) whose last rows' logits are read back beside every sequence's id: a step whose other sequences draw
            /// greedily (<see cref="TryForwardUnifiedGreedyRows"/>). Null for none.</summary>
            public int[] LogitRows { get; init; }
            /// <summary>Layers whose INPUT residual [hidden, rows] is returned (a drafter's features).</summary>
            public int[] CaptureLayers { get; init; } = Array.Empty<int>();
            /// <summary>Capture only the step's last this-many rows (0: every row): a block drafter's context holds only
            /// the rows nearest the prompt's end.</summary>
            public int CaptureTail { get; init; }
            /// <summary>Return the final-normed rows [hidden, rows] (a per-token draft head's input).</summary>
            public bool CaptureFinal { get; init; }
            /// <summary>Return each sequence's last row after the final norm [hidden, sequences] (a step driver's input:
            /// speech output); with <see cref="LastRowLogits"/> false the step runs no head.</summary>
            public bool LastRowHidden { get; init; }
            /// <summary>Whether anything reads the stream that leaves the stack: the head, a draft layer, the host. A prompt's
            /// steps before its last run for the caches they write.</summary>
            public bool ReadsStream => LastRowLogits || AllRowLogits || LastRowHidden || CaptureFinal || FollowDraft != DraftFollow.None;
            /// <summary>Keep the recurrent state after every row (a verify the accept count rewinds).</summary>
            public bool RecurrentSnapshots { get; init; }
            public int InitialVerifySnapshotCapacity { get; init; }
            /// <summary>Flat (T, H, W) rotary positions of a single sequence's rows (multi-axis rotary).</summary>
            public int[] PositionTable { get; init; }
            /// <summary>The draft layer takes the step's rows as the trunk finishes them (<see cref="EmitDraftFollow"/>).</summary>
            public DraftFollow FollowDraft { get; init; }
            /// <summary>The followed rows' draft embedding [rows, hidden] when the step's input rows are not it; null reads
            /// them.</summary>
            public float[] DraftRows { get; init; }
            /// <summary>The DFlash drafter's rings take the following sequences' rows as the trunk finishes them
            /// (<see cref="EmitDFlashFollow"/>).</summary>
            public DFlashFollowPlan FollowDFlash { get; init; }
            /// <summary>The step forwards prompt tokens: each sequence whose rows number more than <see cref="SmallChunkRows"/>
            /// forwards a prompt chunk, and its attention op says so (<see cref="GraphAttentionRows.PromptChunk"/>). Set only by
            /// the prompt entry points (<see cref="PromptStep"/>), never for a verify window, a re-forward of generated rows or
            /// a draft step.</summary>
            public bool PromptChunks { get; init; }
            public bool BatchedTokenDecode { get; init; }
            public PackedPromptEmbedding PackedEmbedding { get; init; }
            /// <summary>A decode step or a verify window under the row-invariant steps (<see cref="RowInvariantSteps"/>): every
            /// sequence's rows are decode rows or drafted tokens, none a prompt's. Its program carries
            /// <see cref="GraphProgram.RowSteps"/>.</summary>
            public bool RowSteps { get; init; }
            /// <summary>A verify window of more than <see cref="SmallChunkRows"/> rows (a long copy of the context): its rows are decode
            /// rows, as a narrower window's are, not a prompt chunk's (<see cref="DecodeRowsTakeQ8Fp4Activations"/>).</summary>
            public bool WideVerify { get; init; }

            /// <summary>How the rows of a verify's windows follow one another where their proposals branch; null: each row the one before.</summary>
            public WindowTree Tree { get; init; }

            /// <summary>What the request changes in the emitted program (a streamed step's template key).</summary>
            public string Shape =>
                $"{LastRowLogits}{AllRowLogits}{CaptureFinal}{PositionTable != null}:{string.Join(".", CaptureLayers)}:{CaptureTail}"
                + (GreedyIds ? ":g" : "") + (Suppression != null ? ":s" + Suppression.Key : "")
                + (LogitRows != null ? ":l" + string.Join(".", LogitRows) : "") + (LastRowHidden ? ":h" : "")
                + (FollowDraft == DraftFollow.None ? "" : $":f{(int)FollowDraft}{(DraftRows != null ? "e" : "")}")
                + (FollowDFlash == null ? "" : $":df{FollowDFlash.Key}")
                + (PromptChunks ? ":p" : "")
                + (PackedEmbedding != null ? ":e" : "")
                + (RowSteps ? ":r" : "") + (WideVerify ? ":w" : "") + (Tree != null ? ":t" : "");

            /// <summary>This request with the DFlash rings' follow <paramref name="plan"/> (null: none).</summary>
            public GraphRequest WithDFlashFollow(DFlashFollowPlan plan) => this with { FollowDFlash = plan };
        }

        /// <summary>Whether a step of these per-sequence row <paramref name="counts"/> forwarding prompt tokens marks its
        /// attention as a prompt chunk's (<see cref="GraphRequest.PromptChunks"/>): some sequence forwards more than
        /// <see cref="SmallChunkRows"/> rows. A decode step's and a short prompt tail's programs then stay as they were (their
        /// shape, signature and advance).</summary>
        private static bool PromptStep(int[] counts) => Array.Exists(counts, c => c > SmallChunkRows);

        /// <summary>The row-invariant steps are on for this model's graphs (TS_GGML_ROW_INVARIANT_DECODE on ggml_cuda): a decode
        /// step's and a verify window's programs carry <see cref="GraphProgram.RowSteps"/>, and the GGML executor computes each of
        /// their rows as the one-row step computes it. Prompt chunks, draft steps and other networks keep ggml's kernels.</summary>
        private bool RowInvariantSteps => _backend == BackendType.GgmlCuda && GgmlBasicOps.GetRowInvariantDecode();

        /// <summary>Whether a step of these per-sequence row <paramref name="counts"/> is a decode step under the row-invariant
        /// steps: one row a sequence, or, when it forwards no prompt tokens (<paramref name="prompt"/>), up to
        /// <see cref="SmallChunkRows"/> generated rows a sequence (a re-forward). A unified step's prompt tails of more than one
        /// row and every prompt chunk keep ggml's kernels.</summary>
        private bool RowStepOf(int[] counts, bool prompt)
            => RowInvariantSteps && counts.Length > 0
               && (Array.TrueForAll(counts, static c => c == 1) || (!prompt && Array.TrueForAll(counts, static c => c >= 1 && c <= SmallChunkRows)));

        /// <summary>The program being traced is a decode step or verify window (<see cref="GraphRequest.RowSteps"/>), for
        /// <see cref="GraphStep"/>'s constructor: set by <see cref="TryRunGraphStepCore"/> around its step.</summary>
        private bool _tracingRowSteps;

        /// <summary>The program being traced is a verify window of more than <see cref="SmallChunkRows"/> rows
        /// (<see cref="GraphRequest.WideVerify"/>), set like <see cref="_tracingRowSteps"/>.</summary>
        private bool _tracingWideVerify;

        /// <summary>Tests: no step marks its attention as a prompt chunk's (the programs as they were before the mark).</summary>
        internal bool PromptChunkMarksDisabledForTests { get; set; }

        /// <summary>Tests: when set, every attention op a traced step emits adds its ip here (GraphStep.FlashAttention).</summary>
        internal List<long[]> AttentionIpForTests { get; set; }

        /// <summary>Tests: every attention a traced step emits adds the mask its rows read, before the family narrows it
        /// (<see cref="EmitAttentionMask"/>): see <see cref="AttentionMaskTrace"/>.</summary>
        internal List<AttentionMaskTrace> AttentionMasksForTests { get; set; }

        /// <summary>Tests: <see cref="GraphStep.OpenMediaRows"/>.</summary>
        internal static void OpenMediaRowsForTests(ushort[] mask, int width, int start, int count, bool[] rows, MediaAttention attention,
            bool fullAttention, Func<int, int> column)
            => GraphStep.OpenMediaRows(mask, width, start, count, rows, attention, fullAttention, column);

        /// <summary>One sequence's attention mask in <paramref name="Layer"/> (<see cref="AttentionMasksForTests"/>): rows at
        /// positions <paramref name="RowStart"/> on over <paramref name="Keys"/> key columns (column j: position
        /// <paramref name="FirstPosition"/> + j, or a ring's cell j where <paramref name="Ring"/> is not 0), and the F16 values
        /// [Keys, Rows] row by row (0: the row reads the key); null for a causal mask an executor takes as its pattern
        /// (<see cref="GraphCapabilities.StructuralCausalMasks"/>: row q reads the keys up to its own position).</summary>
        internal readonly record struct AttentionMaskTrace(int Layer, int Sequence, int FirstPosition, int Ring, int RowStart, int Rows,
            int Keys, ushort[] Values);

        /// <summary>Set while a prompt entry point that forwards through <see cref="RunSequence"/> or
        /// <see cref="SpecForward"/> runs (<see cref="ForwardRefillCore"/>, <see cref="SpecForwardPrompt"/>): its chunks are
        /// prompt tokens.</summary>
        private bool _promptScope;

        /// <summary>Whether a step of <paramref name="counts"/> rows a sequence marks its prompt chunks: it forwards prompt tokens
        /// (<paramref name="prompt"/>) and some sequence's rows are a chunk (<see cref="PromptStep"/>).</summary>
        private bool MarksPromptChunks(bool prompt, int[] counts) => prompt && !PromptChunkMarksDisabledForTests && PromptStep(counts);

        private sealed class GraphResult
        {
            public float[] Logits;
            /// <summary>Beside greedy ids in <see cref="Logits"/>, the logits [vocab, sequences] of the request's
            /// <see cref="GraphRequest.LogitRows"/>, in that order.</summary>
            public float[] RowLogits;
            public float[][] Captures;
            public float[] Final;
            /// <summary>Each sequence's last row after the final norm [hidden, sequences] (<see cref="GraphRequest.LastRowHidden"/>).</summary>
            public float[] LastHidden;
            /// <summary>A whole-layer stage that is not the last: its stream rows [width, rows] and the family's carry
            /// (<see cref="StageCarryWidth"/>) for the next stage.</summary>
            public float[] Hidden, Carry;
            /// <summary>A tensor-parallel stage that is not the last: the family's stage extra (<see cref="EmitStageExtra"/>) for the
            /// next stage, or null.</summary>
            public float[] Extra;
        }

        /// <summary>The stage extra a hybrid placement's previous stage handed on, which every rank of the current ranked span
        /// takes (<see cref="TryRunStagedGraphStep"/> sets it around the span, as <see cref="_stageReplay"/>).</summary>
        private float[] _rankedStageExtra;

        /// <summary>Rows per sequence up to which a step writes K/V by index and attends to the padded
        /// cache window (as decode does), so the graph replays; longer chunks attend to their fresh rows.</summary>
        internal const int SmallChunkRows = 16;

        /// <summary>
        /// Whether a step of <paramref name="counts"/> rows a sequence asks ggml for 8-bit activations on its FP4 (NVFP4 and
        /// MXFP4) products whatever <c>--nvfp4-prompt-activations</c> says: on ggml_cuda, a step whose every sequence has at
        /// most <see cref="SmallChunkRows"/> rows (decode rows, verify windows up to a block drafter's 16, a prompt's short last
        /// chunk), and a verify window of more (<paramref name="wideVerify"/>, <see cref="GraphRequest.WideVerify"/>).
        /// <para>
        /// ggml-cuda quantizes a product of up to 8 rows to 8 bits (its matvec, MMVQ) and, on GPUs with FP4 tensor cores, one
        /// of more rows to the weight's own FP4 format (its MMQ: NVFP4, or MXFP4 for gpt-oss's experts) unless asked otherwise.
        /// A decode or verify step crosses 8 rows when several requests run together (two DFlash2 windows of 8 make 16) or a
        /// window is wider than 7 drafts, so the same request's tokens were drawn from W4A8 logits alone and from W4A4 ones
        /// beside a neighbour, and a verify window's rows were not the decode rows of their positions: speculation was not
        /// lossless. These rows are few, so the 8-bit MMQ reads the weights as the 4-bit one does; the option keeps the prompt
        /// chunks' choice.
        /// </para>
        /// <para>
        /// The cost, gpt-oss-20b MXFP4 on an RTX PRO 4000 Blackwell (4 interleaved runs an arm): decoding 9 to 32 concurrent
        /// requests 6.5% to 12% slower (12 requests: 599 to 526 tokens/s), 1 to 8 requests and 512- or 2048-token prompts
        /// unchanged (within 1%).
        /// </para>
        /// </summary>
        internal static bool DecodeRowsTakeQ8Fp4Activations(BackendType backend, int[] counts, bool wideVerify = false)
            => backend == BackendType.GgmlCuda && counts is { Length: > 0 } && (wideVerify || Array.TrueForAll(counts, c => c <= SmallChunkRows));

        /// <summary>Drop replayable graphs: a bound cache or state was reallocated, freed, or
        /// rewritten on the host, so their device bindings may be stale.</summary>
        // ---------------------------------------------------------------- decode steps without a trace

        /// <summary>The family's decode steps depend on the rows' positions only through the step's standard inputs
        /// (positions, write rows, decode masks under one window bucket), and its emission has no side effects: a
        /// decode step may then run as the previous one advanced by a position (<see cref="TryAdvanceDecode"/>).</summary>
        protected virtual bool DecodeStepsAdvance => false;

        /// <summary>Trace every step (tests compare against it).</summary>
        internal bool DecodeAdvanceDisabled { get; set; }

        /// <summary>The widest verify window a sequence advances (and records) instead of tracing each time.</summary>
        private protected const int MaxAdvancedWindowRows = 8;

        /// <summary>The widest window that runs as its kept step moved on: <see cref="MaxAdvancedWindowRows"/> where a kept step holds
        /// a device recording of its width, every replayable one where it is its plan alone. The rows a prompt lookup proposes come
        /// in windows of up to 16, and a trace of one is some 5% of its step on a fast GPU (Qwen4-35B-A3B: 1.4 of 28.5 ms).</summary>
        private int WidestAdvancedWindow => GraphExecutor is IDecodeCaptureExecutor ? MaxAdvancedWindowRows : SmallChunkRows;

        /// <summary>What else, beyond the rows, counts and outputs, decides what a step emits: a family whose graph
        /// depends on where its sequences are (QSA selects past its budget) names it, so a streamed step never frees
        /// nodes by the last readers of a template emitted the other way.</summary>
        protected virtual string EmissionVariant(int[] counts, int[] starts) => null;

        /// <summary>Decode steps run as the previous one advanced, without a trace.</summary>
        internal int DecodeAdvances { get; private set; }

        /// <summary>Of <see cref="DecodeAdvances"/>, the verify windows (more than one row a sequence).</summary>
        internal int WindowAdvances { get; private set; }

        /// <summary>Of <see cref="DecodeAdvances"/>, the draft layer's steps.</summary>
        internal int DraftAdvances { get; private set; }

        /// <summary>Of <see cref="DecodeAdvances"/>, steps of a request adapter (each runs the kept step of its own adapter).</summary>
        internal int AdapterAdvances { get; private set; }

        /// <summary>Of <see cref="DraftAdvances"/>, steps over a block drafter's ring moved to a position behind their last one
        /// (<see cref="GraphStep.TryRebase"/>; tests check a new request's drafts reuse the kept steps).</summary>
        internal int DraftRebases { get; private set; }

        /// <summary>Tests: true for a kept step's shape fails its recording's next launch as a launch the device has no memory
        /// for does (nothing launched; the step runs as usual and its recording is not tried again).</summary>
        internal Func<string, bool> RecordedLaunchFailsForTests { get; set; }

        /// <summary>Graph steps (each sequence's rows, whether the step keeps a recurrent state per row) that fail as the allocation of
        /// their compute would: traced, their host-side inputs made, nothing run (tests). A tensor-parallel group's step asks once.</summary>
        internal Func<int[], bool, bool> GraphAllocationFailureForTests { get; set; }

        /// <summary>The last decode step, kept to run again one position on.</summary>
        private sealed class DecodeReplay
        {
            public GraphStep Step;
            public CachedGraph Graph;
            public (ulong, ulong) Signature;
            /// <summary>The signature without the state leaves' identities (GraphStep.StructuralSignature).</summary>
            public (ulong, ulong) Structure;
            public StepOutputs Outputs;
            public Slot[] Slots;
            public Tensor[][][] K, V;
            public RecurrentState[][][] Recurrent;
            public int[] Capacity, RopeDelta, Starts;
            public int Floor;
            /// <summary>Each sequence's floor where they differ (GraphStep.AttentionFloors); null: <see cref="Floor"/>.</summary>
            public int[] Floors;
            public string Shape;
            public long Epoch;
            /// <summary>The binding versions of the states the step binds when it was kept (<see cref="BindingStamp"/>).</summary>
            public long Stamp;
            /// <summary>The step recorded on the device (an executor that records decode steps; one sequence).</summary>
            public IDecodeCapture Capture;
            public Tensor[] CaptureOutputs;
            public int Advances;
            public bool CaptureFailed;
            /// <summary>A step over a block drafter's ring: the ring's <see cref="Slot.DraftRingOwners"/> when the step last ran.</summary>
            public int RingOwners;
            /// <summary>The storages the step reads and writes in place (each slot's caches and recurrent states), as kept.</summary>
            public object[] Bound;
            /// <summary>The ordered ring bindings outside the trunk slots that a DFlash follow writes.</summary>
            public DFlashFollowPlan FollowDFlash;
            /// <summary>The weights the step's adapter applied when it was traced (<see cref="ModelBase.StepLoraStamps"/>; null
            /// for base), stamped for the forward audit each time it runs again.</summary>
            public int[] LoraStamps;

            public void DisposeCapture()
            {
                if (CaptureOutputs != null) foreach (Tensor t in CaptureOutputs) t?.Dispose();
                CaptureOutputs = null;
                Capture?.Dispose();
                Capture = null;
            }
        }

        /// <summary>The two most recent slot bindings of a decode shape, newest first. Alternating requests whose
        /// slot buffers stay put can advance both plans without tracing again on each change.</summary>
        private readonly Dictionary<string, List<DecodeReplay>> _decodeReplays = new(StringComparer.Ordinal);
        internal bool SingleDecodeAffinityForTests { get; set; }
        private long _graphEpoch;   // bumped whenever cached graphs are dropped

        /// <summary>The kinds of replayable steps (what they emit, their rows and sequences) whose last trace found a kept plan.</summary>
        private readonly HashSet<(string Shape, int Rows, int Sequences)> _tracesFindPlans = new();

        /// <summary>Steps traced for their signature alone that found no plan and were traced again (tests).</summary>
        internal int SignatureTracesRepeated { get; private set; }

        private DecodeReplay FindDecodeReplay(string shape, Slot[] slots, DFlashFollowPlan followDFlash)
        {
            if (!_decodeReplays.TryGetValue(shape ?? "", out List<DecodeReplay> entries)) return null;
            foreach (DecodeReplay replay in entries)
            {
                if (replay.Slots.Length != slots.Length) continue;
                bool matches = true;
                for (int s = 0; s < slots.Length && matches; s++)
                    matches = ReferenceEquals(replay.K[s], slots[s].K) && ReferenceEquals(replay.V[s], slots[s].V)
                        && ReferenceEquals(replay.Recurrent[s], slots[s].Recurrent);
                if (matches && DFlashFollowPlan.SameBindings(replay.FollowDFlash, followDFlash)) return replay;
            }
            return null;
        }

        private DecodeReplay KeepDecodeReplay(GraphStep step, CachedGraph graph, StepOutputs outputs, Slot[] slots, int[] starts,
            int floor, string shape, DFlashFollowPlan followDFlash)
        {
            DecodeReplay previous = FindDecodeReplay(shape, slots, followDFlash);
            if (previous != null) DropDecodeReplay(previous);
            step.OwnPositions();
            int n = slots.Length;
            var r = new DecodeReplay
            {
                Step = step, Graph = graph, Signature = step.Signature, Structure = step.StructuralSignature, Outputs = outputs, Slots = (Slot[])slots.Clone(),
                K = new Tensor[n][][], V = new Tensor[n][][], Recurrent = new RecurrentState[n][][], Capacity = new int[n], RopeDelta = new int[n],
                Starts = (int[])starts.Clone(), Floor = floor, Floors = (int[])step.AttentionFloors?.Clone(), Shape = shape, Epoch = _graphEpoch,
                LoraStamps = StepLoraStamps(), FollowDFlash = followDFlash,
            };
            for (int s = 0; s < n; s++)
            {
                r.K[s] = slots[s].K;
                r.V[s] = slots[s].V;
                r.Recurrent[s] = slots[s].Recurrent;
                r.Capacity[s] = slots[s].Capacity;
                r.RopeDelta[s] = slots[s].RopeDelta;
            }
            r.Stamp = BindingStamp(r.Recurrent);
            r.Bound = BoundStorages(slots);
            if (n == 1 && slots[0].DraftRing) r.RingOwners = slots[0].DraftRingOwners;
            string key = shape ?? "";
            if (!_decodeReplays.TryGetValue(key, out List<DecodeReplay> entries))
                _decodeReplays.Add(key, entries = new List<DecodeReplay>(2));
            entries.Insert(0, r);
            if (entries.Count > (SingleDecodeAffinityForTests ? 1 : 2)) DropDecodeReplay(entries[^1]);
            return r;
        }

        /// <summary>The binding versions of every state of <paramref name="recurrent"/> (a step's slots' states, [slot][layer][rank]),
        /// summed: versions only grow, so the sum changes exactly when one of them does. A kept step whose stamp changed goes: it
        /// binds the buffers of its own slots' states, compared by reference before it advances (a freed verify buffer of the
        /// pooled slot the next request took had been written by a recorded window, CUDA error 700).</summary>
        private static long BindingStamp(RecurrentState[][][] recurrent)
        {
            long stamp = 0;
            if (recurrent == null) return stamp;
            foreach (RecurrentState[][] states in recurrent)
                if (states != null)
                    foreach (RecurrentState[] layer in states)
                        if (layer != null)
                            foreach (RecurrentState state in layer)
                                if (state != null) stamp += state.BindingVersion;
            return stamp;
        }

        private void DropDecodeReplay()
        {
            foreach (List<DecodeReplay> entries in _decodeReplays.Values)
                foreach (DecodeReplay r in entries)
                {
                    r.DisposeCapture();
                    r.Step.Dispose();
                }
            _decodeReplays.Clear();
            DisposeParkedRecordings();
        }

        /// <summary>
        /// A slot ends a request (released, retained, or the primary cache reset): the steps kept to advance on its caches and
        /// states go, so the next request on the slot traces anew. A pooled slot keeps its caches and states, which every
        /// check of an advance compares, and a window recorded for one request replayed some 3,000 positions on for the
        /// next (CUDA error 700 on an A40). Their recordings park: a later trace of the same plan replays one only at its
        /// own window (<see cref="TryRunParked"/>).
        /// </summary>
        private void DropReplaysOf(Tensor[][] k, RecurrentState[][] recurrent, bool park = true)
        {
            bool Binds(Tensor[][][] ks, RecurrentState[][][] rs)
            {
                for (int s = 0; s < ks.Length; s++)
                    if ((k != null && ReferenceEquals(ks[s], k)) || (recurrent != null && ReferenceEquals(rs[s], recurrent))) return true;
                return false;
            }
            List<DecodeReplay> drop = null;
            foreach (List<DecodeReplay> entries in _decodeReplays.Values)
                foreach (DecodeReplay r in entries)
                    if (Binds(r.K, r.Recurrent)) (drop ??= new List<DecodeReplay>()).Add(r);
            if (drop != null)
                foreach (DecodeReplay replay in drop) DropDecodeReplay(replay, park);
            foreach (int stage in new List<int>(_rankedReplays.Keys))
                if (Binds(_rankedReplays[stage].K, _rankedReplays[stage].Recurrent)) DropRankedReplay(stage);
            NoteRequestEnded(k, recurrent);
        }

        private bool _capturesDroppedReported;

        /// <summary>Every kept step's recording goes (their pools back to the allocator); the steps stay kept, and record
        /// again on later advances.</summary>
        private void DropDecodeCaptures()
        {
            if (!_capturesDroppedReported)
            {
                _capturesDroppedReported = true;
                Console.Error.WriteLine($"[{Config.Architecture}] the device could not hold another recorded step: the recordings were dropped (their steps run unrecorded until they record again).");
            }
            foreach (List<DecodeReplay> entries in _decodeReplays.Values)
                foreach (DecodeReplay r in entries)
                    if (r.Capture != null)
                    {
                        r.DisposeCapture();
                        r.Advances = 0;
                    }
            DisposeParkedRecordings();
        }

        /// <summary>A released adapter's kept steps go, recordings and all: they bind its factors.</summary>
        private protected override void OnStepLoraReleased(string key)
        {
            var shapes = new List<string>();
            foreach (string shape in _decodeReplays.Keys)
                if (shape.EndsWith(key, StringComparison.Ordinal)) shapes.Add(shape);
            foreach (string shape in shapes)
            {
                List<DecodeReplay> entries = _decodeReplays[shape];
                while (entries.Count > 0) DropDecodeReplay(entries[^1], park: false);
            }
        }

        /// <summary>Drop the kept step <paramref name="r"/>; its recording parks (<see cref="_parkedRecordings"/>) unless
        /// what it binds changed (<paramref name="park"/> false).</summary>
        private void DropDecodeReplay(DecodeReplay r, bool park = true)
        {
            string key = r.Shape ?? "";
            List<DecodeReplay> entries = _decodeReplays[key];
            entries.Remove(r);
            if (entries.Count == 0) _decodeReplays.Remove(key);
            if (park) ParkOrDisposeCapture(r);
            else DisposeRecording(r.DisposeCapture);
            r.Step.Dispose();
        }

        /// <summary>A recorded step's recording, kept after its step was dropped (its request ended, its window filled).</summary>
        private sealed class ParkedRecording
        {
            public IDecodeCapture Capture;
            public Tensor[] Outputs;
            public object[] Bound;
            public (ulong, ulong) Structure;
            public DFlashFollowPlan FollowDFlash;

            public void Dispose()
            {
                if (Outputs != null) foreach (Tensor t in Outputs) t?.Dispose();
                Outputs = null;
                Capture?.Dispose();
                Capture = null;
            }
        }

        /// <summary>
        /// Recordings of dropped steps, by their plan's signature. A plan's signature hashes every state and weight leaf by
        /// identity (GraphIdentity), so a later step that traces to the same signature runs the same kernels over the same
        /// slot's caches and states: it replays the parked recording instead of running once and recording again. A pooled
        /// slot's next request, and a window a request had filled before, then cost a trace instead of a run and a recording
        /// (the direct engines' graphs outlive their requests; recording again cost a Qwen3.8 Flash Next MTP request on an
        /// A40 about 0.1 s of 2.3: four target widths recorded at its start and again past 256 positions).
        /// </summary>
        private readonly Dictionary<(ulong, ulong), ParkedRecording> _parkedRecordings = new();
        private readonly LinkedList<(ulong, ulong)> _parkedLru = new();

        /// <summary>Parked recordings at most (each keeps the pool blocks its step used). Memory pressure drops them all: a
        /// prompt step that does not fit clears the graph cache first, and a step that cannot record clears them.</summary>
        private const int ParkedRecordingsMax = 24;

        /// <summary>Steps that took over a parked recording (tests check that a request reuses them).</summary>
        internal int RecordingsAdopted { get; private set; }

        internal int ParkedRecordingCount => _parkedRecordings.Count;

        /// <summary>Park <paramref name="r"/>'s recording (one that recorded, since the last time every graph went); dispose it
        /// otherwise. A plan owns no device memory, so the recording does not need its plan cached: the graph cache's 32 plans
        /// turned over with every new slot's, and had taken their recordings with them.</summary>
        private void ParkOrDisposeCapture(DecodeReplay r)
        {
            if (r.Capture is { Captured: true } && !r.CaptureFailed && r.Epoch == _graphEpoch)
            {
                DisposeParked(r.Signature);
                _parkedRecordings[r.Signature] = new ParkedRecording
                {
                    Capture = r.Capture, Outputs = r.CaptureOutputs, Bound = r.Bound, Structure = r.Structure,
                    FollowDFlash = r.FollowDFlash,
                };
                _parkedLru.AddFirst(r.Signature);
                r.Capture = null;
                r.CaptureOutputs = null;
                while (_parkedLru.Count > ParkedRecordingsMax) DisposeParked(_parkedLru.Last.Value);
            }
            r.DisposeCapture();
        }

        private void DisposeParked((ulong, ulong) signature)
        {
            if (!_parkedRecordings.Remove(signature, out ParkedRecording p)) return;
            _parkedLru.Remove(signature);
            DisposeRecording(p.Dispose);
        }

        /// <summary>Set while a slot's caches are replaced before its request's step (<see cref="ForgetGraphsOfGrowing"/>):
        /// the recordings that go are disposed later.</summary>
        private List<Action> _recordingDisposals;

        /// <summary>Dispose a dropped recording now, or later while a slot grows (<see cref="ForgetGraphsOfGrowing"/>).</summary>
        private void DisposeRecording(Action dispose)
        {
            if (_recordingDisposals != null) _recordingDisposals.Add(dispose);
            else dispose();
        }

        /// <summary>
        /// <see cref="ForgetGraphsOf"/> for a slot whose caches are replaced by larger ones before its request's step: the
        /// steps kept over the slot and the recordings bound to it go as there, but the recordings are disposed while the
        /// device runs the next recorded step (<see cref="IGraphExecutor.RunWhileNextRecordedStepRuns"/>; now where the
        /// executor runs none), not before the prompt that waits for the new caches. Nothing runs a dropped recording again;
        /// only its device memory comes back later. Disposing them first took 1.7-7.1 ms of a 4K prompt's first token
        /// (Qwen3.8-27B on an RTX PRO 6000 slice, whose pooled 1,024-cell slot held a request's decode and verify recordings).
        /// </summary>
        private void ForgetGraphsOfGrowing(Slot slot)
        {
            _recordingDisposals = new List<Action>();
            List<Action> due;
            try
            {
                ForgetGraphsOf(slot);
            }
            finally
            {
                due = _recordingDisposals;
                _recordingDisposals = null;
            }
            if (due.Count == 0) return;
            void DisposeDue()
            {
                foreach (Action dispose in due) dispose();
            }
            if (GraphExecutor?.RunWhileNextRecordedStepRuns(DisposeDue) != true) DisposeDue();
        }

        /// <summary>Parked recordings that bind any of <paramref name="storages"/> (<see cref="BoundStorages"/> pairs) go.</summary>
        private void DisposeParkedBinding(object[] storages)
        {
            if (_parkedRecordings.Count == 0 || storages.Length == 0) return;
            var gone = new HashSet<object>(ReferenceEqualityComparer.Instance);
            for (int i = 0; i < storages.Length; i += 2) gone.Add(storages[i]);
            List<(ulong, ulong)> drop = null;
            foreach (var (signature, p) in _parkedRecordings)
                for (int i = 0; i < p.Bound.Length; i += 2)
                    if (gone.Contains(p.Bound[i]))
                    {
                        (drop ??= new()).Add(signature);
                        break;
                    }
            if (drop != null) foreach (var signature in drop) DisposeParked(signature);
        }

        /// <summary>A followed ring is about to be freed. The replay and recording also bind it outside their trunk slots.</summary>
        private void ForgetDFlashFollowGraphsOf(Tensor[] ringK)
        {
            List<DecodeReplay> replays = null;
            foreach (List<DecodeReplay> entries in _decodeReplays.Values)
                foreach (DecodeReplay replay in entries)
                    if (replay.FollowDFlash?.BindsRing(ringK) == true) (replays ??= new()).Add(replay);
            if (replays != null)
                foreach (DecodeReplay replay in replays) DropDecodeReplay(replay, park: false);

            List<(ulong, ulong)> recordings = null;
            foreach (var (signature, recording) in _parkedRecordings)
                if (recording.FollowDFlash?.BindsRing(ringK) == true) (recordings ??= new()).Add(signature);
            if (recordings != null)
                foreach (var signature in recordings) DisposeParked(signature);
        }

        /// <summary>Whether cached plans bind their state leaves by object identity (GraphIdentity), which a freed tensor never
        /// has again; an executor that binds host addresses can see a freed buffer's address come back.</summary>
        private bool GraphsKeyedByIdentity => GraphExecutor != null && !GraphExecutor.Capabilities.BindsHostPointers;

        /// <summary>
        /// <paramref name="slot"/>'s caches and states are about to be freed (or lose their device copies): the steps kept over
        /// them, the recordings that hold them and, where a plan binds buffers, the plans over them go. Those of the
        /// conversations still running stay, whose every plan and recording a finished conversation's slot had dropped.
        /// </summary>
        private void ForgetGraphsOf(Slot slot) => ForgetGraphsOf(slot.K, slot.Recurrent, BoundStorages(new[] { slot }));

        private void ForgetGraphsOf(Tensor[][] k, RecurrentState[][] recurrent, object[] bound)
        {
            DropReplaysOf(k, recurrent, park: false);
            DisposeParkedBinding(bound);
            if (!GraphsKeyedByIdentity) DropGraphsBinding(new HashSet<object>(bound, ReferenceEqualityComparer.Instance));
            ForgetProgramsKeyedOtherwise();
        }

        /// <summary>
        /// The cached graphs that bind one of <paramref name="storages"/> go, or with none given those that bind a storage freed
        /// already. An executor that binds host addresses keeps a plan's compute memory and the device copies' buffers it was
        /// built with, so a plan over a freed cache or state is of no more use (its signature holds the freed storage's identity,
        /// <see cref="GraphProgramBuilder.Leaf"/>, which no later state has). Every plan of every request had gone instead, at
        /// each slot freed and each verify buffer moved: four Qwen4-35B-A3B agents on an M5 Pro lost them 61 times in 42 turns,
        /// and half their steps were traced and built, 3-10 ms each. Where the executor's plans move, they stay for another step's
        /// states instead (<see cref="TryUnbindGraph"/>).
        /// </summary>
        private void DropGraphsBinding(HashSet<object> storages = null)
        {
            bool Binds(CachedGraph graph)
                => graph.States != null && Array.Exists(graph.States, storages != null ? s => storages.Contains(s) : s => s.IsReleased);
            for (LinkedListNode<(ulong, ulong)> node = _graphLru.First; node != null;)
            {
                LinkedListNode<(ulong, ulong)> next = node.Next;
                if (Binds(_graphCache[node.Value]) && !TryUnbindGraph(node)) EvictGraph(node);
                node = next;
            }
            for (LinkedListNode<(ulong, ulong)> node = _rankGraphLru.First; node != null;)
            {
                LinkedListNode<(ulong, ulong)> next = node.Next;
                if (Array.Exists(_rankGraphCache[node.Value], Binds))
                {
                    _rankGraphLru.Remove(node);
                    _rankGraphCache.Remove(node.Value, out CachedGraph[] plans);
                    foreach (CachedGraph plan in plans) plan.Dispose();
                }
                node = next;
            }
        }

        /// <summary>
        /// Programs cached by something other than their leaves' identities: a family's (Qwen3.5's commit copies, keyed by one
        /// state's identity) and the streamed kinds' templates of steps that keep snapshots. A stream template is a step's
        /// structure only - when each value is read last (the executor's liveness), never what it binds - and a slot's caches
        /// grown, moved or freed change no step's structure; of a recurrent state's buffers only the verify buffers do (a
        /// verify window's in-place recurrence, Qwen3.8's PLE history), and only a step that keeps snapshots reads them. Every
        /// template had gone: a DFlash2 request's first verify window grows its slot's verify buffers, and every next request's
        /// prompt step then recorded and built before the device started on it (1.9 ms of a Qwen3.8-27B 62-token prompt's
        /// first token on an RTX PRO 6000 slice), and a 4K prompt's slot growth made both its chunks do so (3.2 and 3.5 ms).
        /// </summary>
        private void ForgetProgramsKeyedOtherwise()
        {
            OnGraphCacheCleared();
            ClearShortConvCommits();
            ClearRowMoves();
            foreach (string kind in _snapshotStreamedKinds)
            {
                _streamedKinds.Remove(kind);
                _streamTemplates.Remove(kind);
            }
            _snapshotStreamedKinds.Clear();
        }

        private void DisposeParkedRecordings()
        {
            foreach (ParkedRecording p in _parkedRecordings.Values) p.Dispose();
            _parkedRecordings.Clear();
            _parkedLru.Clear();
        }

        /// <summary>
        /// A traced decode step whose plan has a parked recording over the same slot: kept as its shape's step with that
        /// recording, and run as it (no eager run, no recording). False leaves the step to the caller, nothing run.
        /// </summary>
        private bool TryRunParked(GraphStep step, CachedGraph graph, StepOutputs outputs, Slot[] slots, int[] starts, int floor,
            string shape, DFlashFollowPlan followDFlash)
        {
            // The shape's kept step of this plan (a draft step back a position after a rejection) parks its recording first.
            DecodeReplay current = FindDecodeReplay(shape, slots, followDFlash);
            if (current != null && current.Signature == step.Signature)
                DropDecodeReplay(current);
            ParkedRecording p;
            if (_parkedRecordings.Remove(step.Signature, out p))
            {
                _parkedLru.Remove(step.Signature);
                if (!SameBound(p.Bound, slots) || !DFlashFollowPlan.SameBindings(p.FollowDFlash, followDFlash))
                {
                    p.Dispose();
                    return false;
                }
            }
            // Relocation keeps the destination trunk slot alive; a follow also writes the drafter's rings.
            else if (followDFlash != null || (p = TakeRelocated(step, slots)) == null)
                return false;
            DecodeReplay r = KeepDecodeReplay(step, graph, outputs, slots, starts, floor, shape, followDFlash);
            r.Capture = p.Capture;
            r.CaptureOutputs = p.Outputs;
            r.Advances = 1;
            RecordingsAdopted++;
            if (!TryRunRecorded(r, graph, slots, starts)) RunUnrecorded(r, graph);
            return true;
        }

        /// <summary>
        /// A parked recording of the same plan structure over another slot, moved to this step's state leaves
        /// (IDecodeCapture.TryRelocate): a request on a new slot - each one with the prefix cache keeping finished slots -
        /// had recorded every width again (~30 ms each for Qwen3.8 Flash Next on an A40), where the direct engines' graphs
        /// serve every slot. Null when none can move.
        /// </summary>
        private ParkedRecording TakeRelocated(GraphStep step, Slot[] slots)
        {
            if (slots.Length != 1) return null;
            (ulong, ulong) found = default;
            bool any = false;
            // The least recently parked first: the most recent is likelier to serve its own slot again.
            for (LinkedListNode<(ulong, ulong)> n = _parkedLru.Last; n != null; n = n.Previous)
                if (_parkedRecordings[n.Value] is { FollowDFlash: null } recording && recording.Structure == step.StructuralSignature)
                {
                    found = n.Value;
                    any = true;
                    break;
                }
            if (!any) return null;
            ParkedRecording p = _parkedRecordings[found];
            if (p.Capture.TryRelocate(step.StateLeaves, WrittenTensors(slots[0])))
            {
                _parkedRecordings.Remove(found);
                _parkedLru.Remove(found);
                RecordingsRelocated++;
                return p;
            }
            if (!p.Capture.Captured) DisposeParked(found);   // broken part way: it must never run
            return null;
        }

        /// <summary>Steps that took over a parked recording moved from another slot (tests check that a new slot reuses them).</summary>
        internal int RecordingsRelocated { get; private set; }

        /// <summary>Run a kept step's plan as usual (its recording declined or failed; nothing ran).</summary>
        private void RunUnrecorded(DecodeReplay r, CachedGraph graph)
        {
            if (graph.Plan is IGraphTensorOutputs keep) keep.KeepTensors = false;
            RunPlan(r.Step, graph);
        }

        /// <summary>Run <paramref name="step"/> as <paramref name="graph"/>'s plan. A run that fails, but for want of device memory, takes
        /// every cached plan with it: kept, they would fail each later step in turn, where those built anew are without what failed
        /// (ggml_metal leaves a kernel that the device could not make out of the graphs built after it).</summary>
        private void RunPlan(GraphStep step, CachedGraph graph)
        {
            if (GraphRunFailsForTests?.Invoke(step.Counts) != true && step.Run(graph.Plan)) return;
            var failure = new InvalidOperationException($"{Config.Architecture} graph step failed: {graph.Plan.LastError}");
            if (!IsGraphAllocationFailure(failure)) ClearGraphCache();
            throw failure;
        }

        /// <summary>Tests: whether a step with these rows of each sequence fails as its plan's run would, nothing run.</summary>
        internal Func<int[], bool> GraphRunFailsForTests { get; set; }


        /// <summary>Decode steps record on executors that can (<see cref="IDecodeCaptureExecutor"/>).</summary>
        internal bool DecodeCaptureDisabled { get; set; }

        /// <summary>Decode steps recorded on the device (tests check how often a request records).</summary>
        internal int DecodeRecordings { get; private set; }

        /// <summary>Kept decode steps that ran as their device recording's replay (tests check that recordings serve steps).</summary>
        internal int RecordedDecodeReplays { get; private set; }

        private bool _slidingWindowUnrecordedReported;

        /// <summary>Kept decode steps a recorder ran unrecorded because a sliding-window layer's floor moved inside its window.</summary>
        internal int SlidingWindowUnrecordedSteps { get; private set; }

        /// <summary>Count (and report once) a decode step that runs unrecorded because a sliding-window mask's floor moves.</summary>
        private void NoteSlidingWindowUnrecorded()
        {
            SlidingWindowUnrecordedSteps++;
            if (_slidingWindowUnrecordedReported) return;
            _slidingWindowUnrecordedReported = true;
            Console.Error.WriteLine($"[{Config.Architecture}] sliding-window layers past their window: decode steps run as their " +
                "plans instead of device recordings (a recording would replay its first window's attention floor). Output is exact; " +
                "each such step pays its launches on the host.");
        }

        /// <summary>Programs traced and compiled (a graph cache miss; tests check how often a request builds one).</summary>
        internal int GraphBuilds { get; private set; }

        /// <summary>
        /// What the runs of whole-forward steps moved and launched, summed over runs (stage B0's census: eng/lfm3/Lfm3Probe
        /// batch). Counted beside <see cref="GraphRuns"/> and <see cref="GraphBuilds"/>; nothing the runtime decides reads it.
        /// </summary>
        internal sealed class StepCensus
        {
            /// <summary>Runs of steps' plans (GraphStep.Run), a recorded replay included. Not counted here: tensor-parallel ranks
            /// run together (<see cref="RankedRuns"/>) and the side plans that copy slots and commit verify windows' states
            /// (<see cref="SideRuns"/>).</summary>
            public long Runs;
            /// <summary>Per-run input leaves (positions, write rows, masks, embedded rows, ...) and their bytes.</summary>
            public long InputLeaves, InputBytes;
            /// <summary>Results read back to the host: logits, greedy ids, hidden rows (bytes). A stage's rows handed to the next
            /// stage on the devices are not read back (<see cref="DeviceHandOffs"/>).</summary>
            public long OutputBytes;
            /// <summary>Stopwatch ticks inside the executors' runs: input uploads, the device's work and the results' download
            /// (a recorded replay's launch and wait). A streamed step's ops run while it is emitted, outside these.</summary>
            public long RunTicks;
            /// <summary>Of <see cref="Runs"/>, those whose plan reported a <see cref="GraphPlanCensus"/>, and its sums.</summary>
            public long CensusRuns, Nodes, Kernels, LeafUploads, LeafUploadBytes, LeafDownloads, LeafDownloadBytes;

            /// <summary>Runs (and tensor-parallel ranks' plans) whose executor said what they actually ran
            /// (<see cref="IGraphPathCensus"/>: the tensor executors), and its sums in <see cref="Paths"/>: products on the device
            /// and on the host with the last fallback's reason, op fallbacks, and the host experts a placement asked for, apart.
            /// A recorded replay runs what its recording ran (no host work can be recorded) and reports nothing new.</summary>
            public long PathRuns;
            public GraphPathCounts Paths;
            /// <summary>Tensor-parallel ranks' plans run together (RunRanked), and the side plans that copy a slot's states or
            /// commit a verify window's (copies only, no products). Their paths are in <see cref="Paths"/> where their
            /// executors report them (the tensor executors' ranks); GGML's are not observed.</summary>
            public long RankedRuns, SideRuns;
            /// <summary>Tensor-parallel exchanges of GGML's ranked runs (the native census's deltas around each run): the segment
            /// boundaries summed over the ranks, their bytes and wall time (ns; a host-staged one includes its wait for the ranks'
            /// segment), and of the host-staged sums (pieces each) the waits + downloads, host additions and uploads (ns).</summary>
            public long RankExchanges, RankExchangeBytes, RankExchangeNs, RankHostSums, RankHostDownNs, RankHostSumNs, RankHostUpNs;

            /// <summary>A layer split's stage boundaries crossed on the devices (the rows, and a family's carry beside them, as
            /// separate hand-offs): kept on the stage's device and copied to the next one without the host reading them,
            /// within one device, peer to peer, or staged through a reused page-locked buffer, with the bytes each path moved.
            /// No host wait: the copy is ordered on the two devices' streams.</summary>
            public long DeviceHandOffs, SameDeviceHandOffBytes, PeerHandOffBytes, StagedHandOffBytes;
            /// <summary>Boundaries crossed through the host instead: each one's rows read back (a wait for the stage's device),
            /// cloned into a managed array and written to the next device; <see cref="HostHandOffBytes"/> counts the rows once.</summary>
            public long HostHandOffs, HostHandOffBytes;
            /// <summary>A multi-node pipeline's boundaries this node crossed over the network (sent or received: the stream,
            /// the family's carry and its stage extra as one body) and their bytes.</summary>
            public long NodeHandOffs, NodeHandOffBytes;

            public StepCensus Clone() => (StepCensus)MemberwiseClone();
        }

        /// <summary>The steps' census so far (<see cref="StepCensus"/>).</summary>
        internal StepCensus Census { get; } = new();

        /// <summary>Count one run of <paramref name="plan"/> with <paramref name="inputs"/> input leaves of
        /// <paramref name="inputBytes"/> bytes that took <paramref name="ticks"/> Stopwatch ticks; <paramref name="deviceOutputs"/>
        /// the outputs it kept on the device (not read back), or null.</summary>
        private void CountRun(IGraphPlan plan, int inputs, long inputBytes, long ticks, int[] deviceOutputs = null)
        {
            StepCensus c = Census;
            c.Runs++;
            c.InputLeaves += inputs;
            c.InputBytes += inputBytes;
            c.RunTicks += ticks;
            if (plan is not IGraphTensorOutputs { KeepTensors: true }) c.OutputBytes += OutputBytes(plan, deviceOutputs);
            if (plan is IGraphPlanCensus { Census: { } p })
            {
                c.CensusRuns++;
                c.Nodes += p.Nodes;
                c.Kernels += p.Kernels;
                c.LeafUploads += p.LeafUploads;
                c.LeafUploadBytes += p.LeafUploadBytes;
                c.LeafDownloads += p.LeafDownloads;
                c.LeafDownloadBytes += p.LeafDownloadBytes;
            }
        }

        /// <summary>The bytes of <paramref name="plan"/>'s results a run reads back to the host (its output arrays), but for
        /// <paramref name="deviceOutputs"/> (kept on the device).</summary>
        private static long OutputBytes(IGraphPlan plan, int[] deviceOutputs = null)
        {
            long bytes = 0;
            if (plan.Outputs is { } outputs)
                for (int i = 0; i < outputs.Length; i++)
                    if (outputs[i] != null && (deviceOutputs == null || Array.IndexOf(deviceOutputs, i) < 0))
                        bytes += (long)outputs[i].Length * sizeof(float);
            return bytes;
        }

        /// <summary>Add what <paramref name="executor"/>'s runs ran since it was last asked (<see cref="IGraphPathCensus"/>) to the
        /// census, as <paramref name="runs"/> runs that reported their paths. Plain counters: nothing allocates.</summary>
        private void CountPaths(IGraphExecutor executor, int runs = 1)
        {
            if (executor is not IGraphPathCensus census) return;
            GraphPathCounts taken = census.TakePathCounts();
            Census.PathRuns += runs;
            Census.Paths.Add(taken);
        }

        /// <summary>
        /// Run a kept decode step as the device's recording of it: its first run records it and every later one (each
        /// advance) replays the recording with this position's inputs and each sequence's attention length and cache write
        /// row - a batched step's sequences as well, up to the recorder's <see cref="IDecodeCaptureExecutor.MaxRecordedSequences"/>
        /// (four Qwen3.8-27B conversations decoding together had run every step unrecorded, 14% slower each than the direct
        /// engine's replayed batched graphs). False runs the step as usual; a recording that fails is tried once more on the
        /// next advance, then not again.
        /// </summary>
        private bool TryRunRecorded(DecodeReplay r, CachedGraph cached, Slot[] slots, int[] starts)
        {
            // A floored step (the draft layer after a restored checkpoint) runs as usual: some decode kernels read the
            // recorded length as the count of keys past the floor.
            if (r.CaptureFailed || DecodeCaptureDisabled || r.Floor > 0 || AnyFloor(r.Floors) || GraphExecutor is not IDecodeCaptureExecutor recorder
                || slots.Length > recorder.MaxRecordedSequences
                || cached.Plan is not IGraphTensorOutputs keep || (_expertHosts != null && !GraphExecutor.Capabilities.RecordsHostExperts))
                return false;   // (a step whose host experts read the routes back mid-step cannot be recorded)
            if (r.Step.SlidingFloorInWindow)
            {
                // A recording replays its launches' scalars, and the attention kernels take the floor a mask's values give
                // them as one: past a sliding window the floor moves every step, so such a step runs as its plan does.
                NoteSlidingWindowUnrecorded();
                return false;
            }
            if (r.Capture == null) r.Advances++;
            // Too little device memory left for another recording: this step runs as usual and tries again later, and the next
            // step first gives finished conversations' retained slots back (RoomForRecordings).
            // Parked recordings give their memory back first.
            if (r.Capture == null && _parkedRecordings.Count > 0 && !recorder.HasRoomToRecord()) DisposeParkedRecordings();
            if (r.Capture == null && !recorder.HasRoomToRecord())
            {
                r.Advances = 0;
                _recordingWantsRoom = true;
                return false;
            }
            r.Capture ??= recorder.OpenDecodeCapture();
            if (r.Capture == null) { r.CaptureFailed = true; return false; }
            int n = slots.Length;
            Span<int> writeRows = stackalloc int[n], attends = stackalloc int[n];
            for (int s = 0; s < n; s++)
            {
                writeRows[s] = starts[s];
                attends[s] = starts[s] + r.Step.Counts[s];
            }
            bool bound = false;
            try
            {
                bound = r.Step.BindStable(r.Capture);
                if (!bound) { r.CaptureFailed = true; return false; }
                if (!r.Capture.Captured)
                {
                    keep.KeepTensors = true;
                    r.Capture.NoteStates(r.Step.StateLeaves);
                    // Each sequence's launches name it by its caches; the step writes every sequence's in place.
                    var sequences = new IReadOnlyList<Tensor>[n];
                    var written = new List<Tensor>();
                    for (int s = 0; s < n; s++)
                    {
                        List<Tensor> own = WrittenTensors(slots[s]);
                        sequences[s] = own;
                        written.AddRange(own);
                    }
                    r.FollowDFlash?.AddWrittenTensors(written);
                    bool recorded = r.Capture.CaptureAndLaunch(() => r.Step.Run(cached.Plan), attends, writeRows, sequences, written);
                    if (!recorded)
                    {
                        keep.KeepTensors = false;
                        r.DisposeCapture();
                        r.CaptureFailed = r.Advances > 1;
                        return false;
                    }
                    DecodeRecordings++;
                    r.CaptureOutputs = new Tensor[cached.Outputs.Length];
                    for (int o = 0; o < r.CaptureOutputs.Length; o++) r.CaptureOutputs[o] = keep.TakeOutput(o);
                    keep.KeepTensors = false;
                    // The recording run kept its results on the device, so its census run counted none: they are read back
                    // below, as a replay's are (a stage's rows for the next stage stay on the device).
                    Census.OutputBytes += OutputBytes(cached.Plan, r.Step.HandOffOutputs);
                }
                else
                {
                    long launched = System.Diagnostics.Stopwatch.GetTimestamp();
                    if (RecordedLaunchFailsForTests?.Invoke(r.Shape) == true || !r.Capture.TryLaunch(attends, writeRows))
                    {
                        // Out of device memory (a 4K request beside Qwen3.8 Flash Next's ISTA pack and MTP head on an A40): every
                        // recording gives its memory back and this step runs as usual; this one is not recorded again.
                        DropDecodeCaptures();
                        r.CaptureFailed = true;
                        return false;
                    }
                    r.Capture.MarkWritten(r.CaptureOutputs);
                    RecordedDecodeReplays++;
                    r.Step.CountRun(cached.Plan, System.Diagnostics.Stopwatch.GetTimestamp() - launched, r.Step.HandOffOutputs);
                }
                // A stage's rows (and carry) for the next stage are handed over from the recording's own outputs, on the devices:
                // the hand-off is ordered before the next replay rewrites them.
                int[] handOff = r.Step.HandOffOutputs;
                for (int o = 0; o < r.CaptureOutputs.Length; o++)
                    if (handOff == null || Array.IndexOf(handOff, o) < 0) ReadRecordedOutput(r.CaptureOutputs[o], cached.Outputs[o]);
                if (handOff != null)
                    KeepHandedRows(r.CaptureOutputs[handOff[0]].CopyRef(), HandOffAt(handOff, 1) is int c and >= 0 ? r.CaptureOutputs[c].CopyRef() : null,
                        HandOffAt(handOff, 2) is int x and >= 0 ? r.CaptureOutputs[x].CopyRef() : null, r.Step.StageExtraLayout);
                return true;
            }
            finally
            {
                if (bound) r.Step.UnbindStable();
            }
        }

        /// <summary>The storages behind <see cref="WrittenTensors"/> of every slot, in order: a kept step binds them, so one
        /// replaced inside the same arrays (a cache or state tensor swapped for another) must retrace it.</summary>
        private static object[] BoundStorages(Slot[] slots)
        {
            var bound = new List<object>();
            foreach (Slot slot in slots)
                foreach (Tensor t in WrittenTensors(slot))
                {
                    bound.Add(t.Storage);
                    bound.Add(t.StorageOffset);
                }
            return bound.ToArray();
        }

        private static bool SameBound(object[] kept, Slot[] slots)
        {
            if (kept == null) return false;
            int i = 0;
            foreach (Slot slot in slots)
                foreach (Tensor t in EnumerateWrittenTensors(slot))
                {
                    if (i + 1 >= kept.Length || !ReferenceEquals(t.Storage, kept[i]) || t.StorageOffset != (long)kept[i + 1])
                        return false;
                    i += 2;
                }
            return i == kept.Length;
        }

        /// <summary>The tensors a decode step of <paramref name="slot"/> writes in place: its K/V caches and recurrent states.</summary>
        private static List<Tensor> WrittenTensors(Slot slot) => new(EnumerateWrittenTensors(slot));

        private static IEnumerable<Tensor> EnumerateWrittenTensors(Slot slot)
        {
            foreach (Tensor[][] caches in new[] { slot.K, slot.V })
                if (caches != null)
                    foreach (Tensor[] layer in caches)
                        if (layer != null)
                            foreach (Tensor t in layer)
                                if (t != null) yield return t;
            if (slot.Recurrent != null)
                foreach (RecurrentState[] layer in slot.Recurrent)
                    if (layer != null)
                        foreach (RecurrentState state in layer)
                            if (state?.GraphTensors is { } tensors)
                                foreach (Tensor t in tensors)
                                    if (t != null) yield return t;
        }

        /// <summary>
        /// Run a decode step as the previous one advanced by a position, without tracing it: the same slots (their
        /// caches, states and capacity unchanged), every sequence one position on, the same request shape and
        /// attention floor, no graph dropped since, and every decode mask still inside its window. Its inputs are
        /// rewritten in place (positions, write rows, masks, the embedded rows); the cached graph's signature is the
        /// one the trace would compute. A trace was ~2% of a decode step (Qwen3.6-35B-A3B on an M5 Pro: 0.28 of 15 ms).
        /// </summary>
        private bool TryAdvanceDecode(Slot[] slots, int[] starts, int floor, int[] floors, string shape, Tensor[] hidden, DFlashFollowPlan followDFlash,
            out CachedGraph graph, out StepOutputs outputs)
        {
            graph = null;
            outputs = default;
            DecodeReplay r = FindDecodeReplay(shape, slots, followDFlash);
            if (r == null || r.Epoch != _graphEpoch || r.Floor != floor || !SameFloors(r.Floors, floors) || r.Shape != shape
                || r.Slots.Length != slots.Length)
                return false;
            // (A block drafter's ring holds no recurrent state.)
            bool ring = Array.TrueForAll(slots, slot => slot.DraftRing);
            if (!ring && r.Stamp != BindingStamp(r.Recurrent))
            {
                DropDecodeReplay(r, park: false);
                return false;
            }
            // Every sequence moves on by its own positions: one for decode steps, a verify window's accepted rows and one (a
            // batched verify's sequences keep different counts; held to one count, four Qwen3.8 Flash Next MTP conversations on
            // an A40 replayed their 8-row verify at 21 of 106 steps and traced the rest, 47.5 ms a step against the engine's 42).
            var deltas = new int[slots.Length];
            for (int s = 0; s < slots.Length; s++)
            {
                Slot slot = slots[s];
                deltas[s] = starts[s] - r.Starts[s];
                // What the kept graph binds: the same caches and states (a batched step may hand them in another slot
                // object), the same capacity and rotary offset.
                if ((deltas[s] < r.Step.LeastAdvance && !ring) || !ReferenceEquals(slot.K, r.K[s]) || !ReferenceEquals(slot.V, r.V[s])
                    || !ReferenceEquals(slot.Recurrent, r.Recurrent[s]) || slot.Capacity != r.Capacity[s] || slot.RopeDelta != r.RopeDelta[s])
                    return false;
            }
            if (!SameBound(r.Bound, slots))
            {
                DropDecodeReplay(r, park: false);
                return false;
            }
            // A step over the ring runs at a position behind its last one too (a new request's on the model's ring: the step,
            // its plan and its recording are the ones a trace there would make, so it moves there instead of being traced).
            bool rebase = ring && Array.Exists(deltas, d => d < 1);
            if (!_graphCache.TryGetValue(r.Signature, out CachedGraph cached) || !ReferenceEquals(cached, r.Graph)
                || !(rebase ? r.Step.TryRebase(hidden, starts) : r.Step.TryAdvance(hidden, deltas)))
            {
                DropDecodeReplay(r);
                return false;
            }
            Array.Copy(starts, r.Starts, starts.Length);
            List<DecodeReplay> entries = _decodeReplays[shape ?? ""];
            if (!ReferenceEquals(entries[0], r))
            {
                entries.Remove(r);
                entries.Insert(0, r);
            }
            _graphLru.Remove(r.Signature);
            _graphLru.AddFirst(r.Signature);
            if (ring && slots.Length == 1 && r.RingOwners != slots[0].DraftRingOwners)
            {
                // The ring changed hands since the step last ran (a new request's drafts): a recording that failed for the
                // last owner (a launch out of memory, a capture failing twice) is tried again. Kept across requests, a failed
                // drafter step had run unrecorded for the rest of the process, where each request used to trace it afresh.
                r.RingOwners = slots[0].DraftRingOwners;
                if (r.CaptureFailed)
                {
                    r.CaptureFailed = false;
                    r.Advances = 0;
                }
            }
            if (!TryRunRecorded(r, cached, slots, starts))
            {
                RunUnrecorded(r, cached);
            }
            RestampStepLora(r.LoraStamps);
            if (r.LoraStamps != null) AdapterAdvances++;
            GraphRuns++;
            GraphReplays++;
            DecodeAdvances++;
            if (r.Step.Counts.Length > 0 && r.Step.Counts[0] > 1) WindowAdvances++;
            if (shape != null && shape.StartsWith(DraftShapePrefix, StringComparison.Ordinal)) DraftAdvances++;
            if (rebase) DraftRebases++;
            foreach (Slot slot in slots) slot.DeviceDirty = true;
            graph = cached;
            outputs = r.Outputs;
            return true;
        }

        /// <summary>Whether any sequence has an attention floor (<paramref name="floors"/> null: none of its own).</summary>
        private static bool AnyFloor(int[] floors) => floors != null && Array.Exists(floors, f => f > 0);

        private static bool SameFloors(int[] a, int[] b)
            => ReferenceEquals(a, b) || (a != null && b != null && a.AsSpan().SequenceEqual(b));

        private void ClearGraphCache()
        {
            if (_graphCache.Count > 0) GraphCacheClears++;
            _graphEpoch++;
            DropDecodeReplay();
            OnGraphCacheCleared();
            ClearShortConvCommits();
            ClearRowMoves();
            foreach (CachedGraph entry in _graphCache.Values) entry.Dispose();
            _graphCache.Clear();
            _graphLru.Clear();
            ClearRankGraphCache();
            _streamedKinds.Clear();
            _streamTemplates.Clear();
            _snapshotStreamedKinds.Clear();
        }

        /// <summary>Steps that replayed a cached graph (tests check decode replays).</summary>
        internal int GraphReplays { get; private set; }

        /// <summary>Tests: the cached whole-forward graphs (one device's, and the ranks' plan sets).</summary>
        internal int CachedGraphCountForTests => _graphCache.Count + _rankGraphCache.Count;

        /// <summary>Tests: drop every cached graph, so the next steps build afresh.</summary>
        internal void ClearGraphCacheForTests() => ClearGraphCache();

        /// <summary>Times a non-empty graph cache was dropped whole (<see cref="ClearGraphCache"/>); with <see cref="GraphBuilds"/>,
        /// what <see cref="ReportRequestGraphs"/> says for a request that lost its warm graphs.</summary>
        internal int GraphCacheClears { get; private set; }

        private int _reportedGraphBuilds, _reportedGraphClears;

        /// <summary>
        /// When <paramref name="requestId"/> ends: if the graph cache was dropped whole since the last request ended, one line
        /// with the graphs built meanwhile. On a tight device the GGML executors' cache went with every slot freed for room
        /// (their plans bind host addresses, which a new allocation can reuse), and each request then rebuilt 102-143 graphs at
        /// 30-50 ms a build (V4.1 with the DSpark drafter on four A40s); quiet where the cache survives.
        /// </summary>
        private void ReportRequestGraphs(string requestId)
        {
            LogGgmlDeviceHoldings($"{requestId} ended");
            int builds = GraphBuilds - _reportedGraphBuilds, clears = GraphCacheClears - _reportedGraphClears;
            _reportedGraphBuilds = GraphBuilds;
            _reportedGraphClears = GraphCacheClears;
            if (clears > 0)
                Console.WriteLine($"  [{Config.Architecture}] {requestId}: the graph cache was dropped {clears} time(s) since the last " +
                    $"request ended; {builds} graph(s) built meanwhile.");
        }

        /// <summary>
        /// Run one step as a whole-forward graph. <paramref name="hidden"/> is the embedded rows
        /// [rows, hidden] (media already injected); sequence s owns rows [first[s], first[s] +
        /// counts[s]) and continues <paramref name="slots"/>[s] at starts[s]. Returns each
        /// sequence's last-row logits (or null with <paramref name="wantLogits"/> false); false
        /// when the step cannot be lowered (nothing was written).
        /// </summary>
        private bool _headLayoutPrepared;

        /// <summary>A step could not record for lack of device memory (<see cref="TryRunRecorded"/>).</summary>
        private bool _recordingWantsRoom;

        /// <summary>Device memory a lone CUDA step's recordings want free (with the pool's cached blocks): the executor records
        /// only above 1 GiB, and a speculating request records a step for each window and draft width.</summary>
        private const long RecordingRoomBytes = 3L << 29;

        /// <summary>
        /// After a step could not record: finished conversations' retained slots (prefix-cache payloads), the oldest first,
        /// go back until the recordings fit, as a prompt step's do (ReleaseRetainedSlotsFor), before this step traces or
        /// replays anything (releasing a slot drops the cached graphs). An unrecorded verify window of Qwen3.8-27B took 101 ms
        /// against 41 recorded on a 24 GB RTX PRO 4000, for the whole request after two 4K prompts' slots were kept.
        /// </summary>
        /// <remarks>On a device this model manages, the room is made in its fixed order (<see cref="EnsureDeviceRoom"/>) short of
        /// the parked recordings, which are what wants it: pooled slots, then finished conversations, the oldest first.</remarks>
        private void RoomForRecordings()
        {
            if (!_recordingWantsRoom) return;
            _recordingWantsRoom = false;
            if (DeviceRoomManaged)
            {
                if (_retainedSlots is { Count: > 0 } || _slotPool is { Count: > 0 })
                    EnsureDeviceRoom(RecordingRoomBytes, RunningSlots(), RoomUse.Recording, mayEvict: true, "recorded steps");
                return;
            }
            if (_allocator is TensorSharp.Cuda.CudaAllocator cuda && _retainedSlots is { Count: > 0 } && PromptFreeBytes(cuda) < RecordingRoomBytes)
                ReleaseRetainedSlotsFor(RecordingRoomBytes, cuda);
        }

        /// <summary>
        /// The untied LM head is read only by its products (never gathered by rows): the executor may keep it in a layout only
        /// they read - direct CUDA regroups a Q6_K head for its int8 tensor-core kernels (a 248,320 x 5,120 head's 8-row product
        /// 3.7 ms on the stored rows on an RTX PRO 4000). Once, on the first step (the weights are resident by then; one device).
        /// </summary>
        private void PrepareHeadLayout()
        {
            if (_headLayoutPrepared) return;
            _headLayoutPrepared = true;
            if (_mesh.IsSingleDevice && !_rankGraphs && _quantWeights.TryGetValue("output.weight", out QuantizedWeight head)
                && head != null && head.CacheKey != IntPtr.Zero)
                GraphExecutor?.KeepForProductsOnly(head.CacheKey);
        }

        private bool _drafterWeightsMarked;

        /// <summary>
        /// A block drafter's weights ("dflash.") are read only for proposals a verify checks, in the trunk's steps too: a
        /// speculating request's prompt step writes the drafter's ring (<see cref="EmitDFlashFollow"/>). The executor may then
        /// run their products as it runs a draft step's (<see cref="IGraphExecutor.MarkDrafterWeight"/>), as the inject program
        /// that wrote the ring before ran them, where the trunk's step had taken its own exact kernels for them. Once the
        /// drafter is there, on one device (where its programs run).
        /// </summary>
        private void MarkDrafterWeights()
        {
            if (_drafterWeightsMarked || !HasDFlash || !_mesh.IsSingleDevice || _rankGraphs || GraphExecutor is not { } executor) return;
            _drafterWeightsMarked = true;
            foreach (var (name, weight) in _quantWeights)
                if (name.StartsWith(DFlashConfig.WeightPrefix, StringComparison.Ordinal) && weight != null)
                    executor.MarkDrafterWeight(weight);
        }

        private bool TryRunGraph(Tensor hidden, Slot[] slots, int[] first, int[] counts, int[] starts,
            bool wantLogits, out float[][] logits, int[] positionTable = null, DraftFollow follow = DraftFollow.None,
            float[] draftRows = null, DFlashFollowPlan dflash = null, bool prompt = false)
            => TryRunGraph(hidden, slots, first, counts, starts, wantLogits, out logits, null, positionTable, follow, draftRows, dflash, prompt);

        /// <summary><see cref="TryRunGraph(Tensor, Slot[], int[], int[], int[], bool, out float[][], int[], DraftFollow, float[], DFlashFollowPlan, bool)"/>
        /// that also writes each sequence's last final-normed row into <paramref name="lastHidden"/>[s] where it is set
        /// (a step driver's input); with <paramref name="wantLogits"/> false the step runs no head. <paramref name="prompt"/>: the
        /// step forwards prompt tokens (<see cref="GraphRequest.PromptChunks"/>, <see cref="MarksPromptChunks"/>).</summary>
        private bool TryRunGraph(Tensor hidden, Slot[] slots, int[] first, int[] counts, int[] starts,
            bool wantLogits, out float[][] logits, float[][] lastHidden, int[] positionTable = null, DraftFollow follow = DraftFollow.None,
            float[] draftRows = null, DFlashFollowPlan dflash = null, bool prompt = false, bool slotOwnedLogits = false,
            PackedPromptEmbedding packedEmbedding = null)
        {
            logits = null;
            bool greedy = wantLogits && _greedyLastRows && GraphGreedyIds;
            // A greedy-rows step (TryForwardUnifiedGreedyRows): the sequences outside its greedy slots read their logits back
            // beside the ids; a step none of whose sequences takes an id runs the plain head.
            int[] logitRows = greedy ? LogitRowsOf(slots) : null;
            if (logitRows != null && logitRows.Length == slots.Length)
            {
                greedy = false;
                logitRows = null;
            }
            bool wantHidden = lastHidden != null && Array.Exists(lastHidden, h => h != null);
            var request = new GraphRequest
            {
                LastRowLogits = wantLogits, GreedyIds = greedy, Suppression = greedy ? _greedySuppressed : null, LogitRows = logitRows,
                PositionTable = positionTable, FollowDraft = follow, DraftRows = draftRows,
                FollowDFlash = dflash, LastRowHidden = wantHidden, PromptChunks = MarksPromptChunks(prompt, counts),
                RowSteps = RowStepOf(counts, prompt),
                // The slot forward also serves prompt tails, which use the same decode-shaped graph for one row.
                BatchedTokenDecode = wantLogits && follow == DraftFollow.None && dflash == null && positionTable == null
                    && counts.Length >= 2 && Array.TrueForAll(counts, static count => count == 1)
                    && Array.TrueForAll(starts, static start => start > 0),
                PackedEmbedding = packedEmbedding,
            };
            if (!TryRunGraphStep(hidden, slots, first, counts, starts, request, out GraphResult result))
                return false;
            // A multi-node pipeline's logits come back to node 0 (the driver) from the node that runs the head (NodePipeline);
            // the other nodes have none. (Greedy ids and row logits are not taken across nodes: SupportsUnifiedGreedyIds.)
            if (IsMultiNodePipeline && wantLogits)
                result.Logits = ExchangeNodeLogits(result.Logits, checked(slots.Length * Config.VocabSize));
            if (wantHidden)
            {
                int width = Config.HiddenSize;
                if (result.LastHidden == null || result.LastHidden.LongLength < (long)width * slots.Length)
                    throw new InvalidOperationException($"{Config.Architecture}: the step returned no final hidden rows.");
                for (int s = 0; s < slots.Length; s++)
                    if (lastHidden[s] != null) Array.Copy(result.LastHidden, (long)s * width, lastHidden[s], 0, width);
            }
            if (result.Logits != null && greedy)
            {
                // Each sequence's id as its F32 value (TryForwardUnifiedGreedy reads it); a sequence whose logits were read
                // back takes them instead, in its slot's row (each request's own, as below).
                logits = new float[slots.Length][];
                for (int s = 0; s < slots.Length; s++) logits[s] = new[] { result.Logits[s] };
                if (logitRows != null)
                {
                    int vocab = Config.VocabSize;
                    if (result.RowLogits == null || result.RowLogits.LongLength < (long)vocab * logitRows.Length)
                        throw new InvalidOperationException($"{Config.Architecture}: the step returned no logits beside its greedy ids.");
                    for (int i = 0; i < logitRows.Length; i++)
                    {
                        Slot slot = slots[logitRows[i]];
                        float[] row = slot.Logits is { Length: var length } kept && length == vocab ? kept : slot.Logits = new float[vocab];
                        Array.Copy(result.RowLogits, (long)i * vocab, row, 0, vocab);
                        logits[logitRows[i]] = row;
                    }
                }
            }
            else if (result.Logits != null)
            {
                int n = slots.Length, vocab = Config.VocabSize;
                logits = new float[n][];
                // Direct Forward retains its borrowed-output contract: its slot is a temporary
                // snapshot, so allocating a row there would allocate a vocabulary per token.
                // A lone request's engine step borrows too (LendsLoneLogits): the engine
                // copies its logits before a step that forwards another request.
                if (n == 1 && (!slotOwnedLogits || LendsLoneLogits))
                {
                    logits[0] = result.Logits;
                    if (slotOwnedLogits) LentLogitsForwards++;
                    return true;
                }
                // Every pending row belongs to its sequence, including a singleton. A ranked
                // step joins vocabulary shards into a model-wide buffer (_vocabLogits), and
                // compiled plans may reuse their output arrays. A mixed scheduler step runs
                // new prompts before existing decoders; returning that shared array for a
                // singleton lets another request overwrite a decoder's LastLogits before
                // it samples. Reuse each slot's row, as for a multi-sequence forward.
                for (int s = 0; s < n; s++)
                {
                    float[] row = slots[s].Logits is { Length: var length } kept && length == vocab ? kept : slots[s].Logits = new float[vocab];
                    Array.Copy(result.Logits, (long)s * vocab, row, 0, vocab);
                    logits[s] = row;
                }
            }
            return true;
        }

        /// <summary>The model's Q4_K matrices are INT4 weights in groups of 256 (<see cref="GroupedInt4"/>), so its steps carry
        /// <see cref="TensorSharp.Graph.GraphProgram.TokenInt8Activations"/>.</summary>
        internal bool GroupedInt4Weights => GroupedInt4File;

        /// <summary>Its matrices but the embedding table, whose rows the first step gathers, on an executor with kernels for them.</summary>
        private protected override bool ReadsPackedInt4(string weightName, QuantizedWeight weight)
            => weight.GgmlType == GroupedInt4.GgmlType && weightName != "token_embd.weight" && GroupedInt4Weights
                && GraphExecutor?.Capabilities.TokenInt8Products == true;

        private bool TryRunGraphStep(Tensor hidden, Slot[] slots, int[] first, int[] counts, int[] starts,
            GraphRequest request, out GraphResult result)
        {
            // Per-rank graphs: the draft layer is no rank's, so a step it follows asks the ranks for its final rows and the layer
            // takes them in a step of its own (StandardDecoderModel.Draft.cs FollowDraftAfterRankedStep).
            if (_rankGraphs && request.FollowDraft != DraftFollow.None)
            {
                int start = starts[0], rows = counts[0];   // (before the step: it may narrow its own arrays)
                if (!TryRunGraphStepCore(hidden, slots, first, counts, starts,
                        request with { FollowDraft = DraftFollow.None, DraftRows = null, CaptureFinal = true }, out result))
                    return false;
                FollowDraftAfterRankedStep(slots[0], request.DraftRows, start, rows, request.FollowDraft, result.Final);
                if (!request.CaptureFinal) result.Final = null;
                return true;
            }
            return TryRunGraphStepCore(hidden, slots, first, counts, starts, request, out result);
        }

        private bool TryRunGraphStepCore(Tensor hidden, Slot[] slots, int[] first, int[] counts, int[] starts,
            GraphRequest request, out GraphResult result)
        {
            (bool outer, bool outerWide, WindowTree outerTree) = (_tracingRowSteps, _tracingWideVerify, _windowTree);
            (_tracingRowSteps, _tracingWideVerify, _windowTree) = (request.RowSteps, request.WideVerify, request.Tree);
            try { return TryRunGraphStepTraced(hidden, slots, first, counts, starts, request, out result); }
            finally { (_tracingRowSteps, _tracingWideVerify, _windowTree) = (outer, outerWide, outerTree); }
        }

        private bool TryRunGraphStepTraced(Tensor hidden, Slot[] slots, int[] first, int[] counts, int[] starts,
            GraphRequest request, out GraphResult result)
        {
            result = null;
            PrepareHeadLayout();
            MarkDrafterWeights();
            RoomForRecordings();
            string reason = GraphUnsupportedReason();
            if (reason != null && RequiresGraphs)
                throw new NotSupportedException($"{Config.Architecture} runs only as graphs on the shared runtime, which this step cannot use ({reason}).");
            if (reason != null && _rankGraphs)
                throw new NotSupportedException(
                    $"{Config.Architecture}: tensor parallelism runs as per-rank graphs, which this step cannot use ({reason}).");
            if (reason != null)
            {
                if (_graphDeclined != reason && reason != "disabled")
                {
                    _graphDeclined = reason;
                    Console.WriteLine($"  {Config.Architecture}: per-op execution ({reason}).");
                }
                ClearGraphCache();
                return false;
            }

            int rows = request.PackedEmbedding?.Rows ?? (int)hidden.Sizes[0];
            bool replayable = request.PackedEmbedding == null;
            foreach (int c in counts) replayable &= c <= SmallChunkRows;
            // (A node of a multi-node pipeline runs its local stages so too, its boundaries crossing the network.)
            if (_mesh.Stages > 1 || IsMultiNodePipeline)
                return TryRunStagedGraphStep(hidden, slots, first, counts, starts, request, replayable, out result);
            if (_rankGraphs)
                return TryRunRankedGraphStep(hidden, null, slots, first, counts, starts, request, WholeStack, out result);
            CachedGraph graph;
            StepOutputs outputs;
            bool owned;
            // A kept step is moved on by writing its inputs anew, once its last run was read back; a prompt's few rows whose
            // results nobody reads may still be running (direct CUDA replayed them over the rows of the replay before).
            bool advances = request.PositionTable == null && (request.ReadsStream || request.CaptureLayers.Length > 0);
            long stepStart = StepPhaseLog ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            _stepTraceTicks = _stepBuildTicks = _stepRunTicks = 0;
            int movesBefore = GraphMoves;
            try
            {
                graph = RunTraced(rows, slots, first, counts, starts, replayable, request.RecurrentSnapshots, 0,
                    step => EmitStep(step, hidden, request), out outputs, out owned, shape: request.Shape,
                    advanceHidden: advances ? hidden : null, followDFlash: request.FollowDFlash,
                    batchedTokenDecode: request.BatchedTokenDecode);
            }
            catch (InvalidOperationException ex) when (request.PackedEmbedding != null && IsGraphAllocationFailure(ex))
            {
                // Expansion adds a temporary tensor to the device plan. If its compute buffer does not fit,
                // retry the same step with the ordinary F32 input. The failed allocation wrote no state.
                FreeGraphMemory();
                graph = null;
                outputs = default;
                owned = false;
            }
            if (graph == null && request.PackedEmbedding != null)
            {
                using Tensor fallback = Embedding(StepTokens);
                return TryRunGraphStep(fallback, slots, first, counts, starts, request with { PackedEmbedding = null }, out result);
            }
            if (graph == null) return false;
            if (_warmingSpeculativeVerifier)
                graph.WarmedVerifyWidth = rows;
            else if (graph.WarmedVerifyWidth > 0)
            {
                VerifyWarmupReuses++;
                Console.WriteLine($"    Speculative verifier reused warmed {graph.WarmedVerifyWidth}-row plan at token {starts[0]}");
                graph.WarmedVerifyWidth = 0;
            }
            CountDeviceRoutes(graph, outputs);
            HandOverDeviceRoutes(graph, outputs, starts, counts);
            if (_productTaps != null)
            {
                var products = new Dictionary<string, float[]>(StringComparer.Ordinal);
                foreach (var (name, at) in _productTaps) products[name] = (float[])graph.Outputs[at].Clone();
                ProductCapturesForTests = products;
            }
            // A replayed graph's buffers are rewritten by its next run (the model-owned buffer
            // contract); a one-shot graph's arrays are the caller's.
            result = new GraphResult
            {
                Logits = outputs.Logits >= 0 ? graph.Outputs[outputs.Logits] : null,
                Final = outputs.Final >= 0 ? graph.Outputs[outputs.Final] : null,
                Captures = outputs.Captures == null ? null : Array.ConvertAll(outputs.Captures, i => graph.Outputs[i]),
                LastHidden = outputs.LastHiddenAt > 0 ? graph.Outputs[outputs.LastHiddenAt - 1] : null,
                RowLogits = outputs.RowLogitsAt > 0 ? graph.Outputs[outputs.RowLogitsAt - 1] : null,
            };
            long disposeStart = StepPhaseLog ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            if (owned) graph.Dispose();
            if (StepPhaseLog)
            {
                long end = System.Diagnostics.Stopwatch.GetTimestamp();
                static double Ms(long ticks) => ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                Console.Error.WriteLine($"[graph] rows={rows} seqs={counts.Length} replayable={replayable} kept={!owned} moved={GraphMoves - movesBefore} " +
                    $"cells={string.Join('/', Array.ConvertAll(slots, s => s.Capacity))} at={string.Join('/', starts)} " +
                    $"trace={Ms(_stepTraceTicks):F1} build={Ms(_stepBuildTicks):F1} run={Ms(_stepRunTicks):F1} " +
                    $"dispose={Ms(end - disposeStart):F1} total={Ms(end - stepStart):F1} ms");
            }
            return true;
        }

        /// <summary>TS_SCHED_STEP_LOG=1 (the scheduler's step log) also prints where each graph step's time went: its trace,
        /// its build, its run and the release of a graph that is not kept; and for a pipelined prompt the sums over its
        /// wavefronts, with the stages' hand-offs.</summary>
        private static readonly bool StepPhaseLog =
            string.Equals(Environment.GetEnvironmentVariable("TS_SCHED_STEP_LOG"), "1", StringComparison.Ordinal);
        private long _stepTraceTicks, _stepBuildTicks, _stepRunTicks;

        /// <summary>
        /// A step over whole-layer stages on this process's devices: each stage's layers are one graph
        /// on its device (bound to the stage's caches, states and weights), the rows pass from stage to
        /// stage through the host, and the last stage runs the head. A capture comes from whichever
        /// stage holds its layer.
        /// </summary>
        private bool TryRunStagedGraphStep(Tensor hidden, Slot[] slots, int[] first, int[] counts, int[] starts,
            GraphRequest request, bool replayable, out GraphResult result)
        {
            result = null;
            int rows = (int)hidden.Sizes[0], stages = _mesh.Stages, hiddenSize = Config.HiddenSize;
            float[][] captures = request.CaptureLayers.Length > 0 ? new float[request.CaptureLayers.Length][] : null;
            // The step's one-shot stage graphs, freed when the step ends (see the stage's finally below).
            CachedGraph[] spent = null;
            int freedEarly = 0;
            Tensor input = hidden, carry = null, extraDevice = null;
            float[] extra = null;
            object extraLayout = null;
            // A row replay over the stages (RowReplay): the stage holding the replay layer cuts the rows, the later ones run the
            // kept rows only (a hybrid placement's stages too: each stage's ranks cut alike).
            (int[] Starts, int[] Keep)? replay = PlanStagedRowReplay(slots, counts, starts, request, CarriesMedia(rows, slots.Length) || _blockRowsStep);
            try
            {
                // A node of a multi-node pipeline that does not embed: its first stage takes the previous node's hand-off
                // (NodePipeline), and the node that does not run the head hands its last stage's output to the next node.
                Action receive = null;
                if (ReceivesNodeStage)
                {
                    EnterStage(0);
                    if (!replayable && !_rankGraphs && PrebuildsNodeStage && !ReceiveNodeStageFirstForTests)
                    {
                        // A prompt step's hand-off of the stream alone lands in a tensor known before it arrives: the first stage's
                        // one-shot graph is traced and built while the previous node computes, and the rows are received just before
                        // its run (on two nodes of two A40s the receiving node traced and built after the hand-off arrived, on the
                        // critical path; D96).
                        input = PrepareNodeStage(replay, ref rows, ref first, ref counts, ref starts);
                        Tensor landing = input;
                        int handed = rows;
                        receive = () =>
                        {
                            ReceiveNodeRows(handed, landing);
                            NodeStagesBuiltBeforeHandOffForTests++;
                        };
                    }
                    else (input, carry, extra) = ReceiveNodeStage(replay, ref rows, ref first, ref counts, ref starts);
                }
                for (int s = 0; s < stages; s++)
                {
                    EnterStage(s);
                    (int from, int to) = StageLayers(s);
                    bool sends = s == stages - 1 && SendsNodeStage, last = s == stages - 1 && !sends;
                    _stageReplay = null;
                    if (replay is { } plan && to > RowReplay.Layer)
                    {
                        bool cuts = from <= RowReplay.Layer;
                        _stageReplay = (plan.Starts, cuts ? plan.Keep : null);
                        if (!cuts && rows != System.Linq.Enumerable.Sum(plan.Keep))
                        {
                            // The rows a stage after the replay layer runs: each sequence's kept tail.
                            var keptFirst = new int[counts.Length];
                            var keptStarts = new int[counts.Length];
                            int at = 0;
                            for (int q = 0; q < counts.Length; q++)
                            {
                                keptFirst[q] = at;
                                keptStarts[q] = starts[q] + counts[q] - plan.Keep[q];
                                at += plan.Keep[q];
                            }
                            (rows, first, counts, starts) = (at, keptFirst, (int[])plan.Keep.Clone(), keptStarts);
                        }
                    }
                    else if (replay is { } before)
                        _stageReplay = (before.Starts, null);   // a stage before the replay layer runs every row: nothing there cuts
                    if (_rankGraphs)
                    {
                        // The stage's tensor-parallel group runs its layers as per-rank graphs; rank 0's stream (every rank's
                        // after the stage's last reduce) passes on, with the family's carry and stage extra.
                        GraphResult ranked;
                        _rankedStageExtra = extra;
                        try
                        {
                            TryRunRankedGraphStep(input, carry, slots, first, counts, starts, request, new RankedSpan(s, from, to, last),
                                out ranked);
                        }
                        // Every rank's graph is built before any of them runs, so nothing of this stage ran (and a first stage's
                        // step may be repeated); the stages before it did: as below, the step cannot go back to its first.
                        catch (InvalidOperationException ex) when (s > 0 && IsGraphAllocationFailure(ex))
                        {
                            if (!request.RecurrentSnapshots && MarkStatesAhead(slots)) throw StepWithoutMemory(ex, rows, null);
                            throw;
                        }
                        finally
                        {
                            _rankedStageExtra = null;
                        }
                        if (ranked.Captures != null)
                            for (int c = 0; c < ranked.Captures.Length; c++)
                                if (ranked.Captures[c] != null) captures[c] = (float[])ranked.Captures[c].Clone();
                        if (!last)
                        {
                            extra = (float[])ranked.Extra?.Clone();
                            // A row replay cut this stage's rows: the next stage takes the kept rows.
                            if (_stageReplay is { Keep: { } kept })
                            {
                                var keptFirst = new int[counts.Length];
                                var keptStarts = new int[counts.Length];
                                int at = 0;
                                for (int q = 0; q < counts.Length; q++)
                                {
                                    keptFirst[q] = at;
                                    keptStarts[q] = starts[q] + counts[q] - kept[q];
                                    at += kept[q];
                                }
                                (rows, first, counts, starts) = (at, keptFirst, (int[])kept.Clone(), keptStarts);
                            }
                            if (sends)
                            {
                                SendNodeStage(ranked.Hidden, ranked.Carry, extra, rows);
                                result = new GraphResult { Captures = captures };
                                continue;
                            }
                            if (!ReferenceEquals(input, hidden)) input.Dispose();
                            carry?.Dispose();
                            carry = null;
                            EnterStage(s + 1);
                            input = CreateFloatTensor((float[])ranked.Hidden.Clone(), rows, StreamWidth);
                            if (ranked.Carry != null) carry = CreateFloatTensor((float[])ranked.Carry.Clone(), rows, StageCarryWidth);
                            continue;
                        }
                        result = new GraphResult
                        {
                            Logits = ranked.Logits,
                            Final = ranked.Final,
                            Captures = captures,
                            LastHidden = (float[])ranked.LastHidden?.Clone(),
                        };
                        continue;
                    }
                    Tensor stageInput = input, stageCarry = carry, stageExtraDevice = extraDevice;
                    float[] stageExtra = extra;
                    object stageExtraLayout = extraLayout;
                    // Each stage keeps its decode step to advance (one replay a stage shape); an advanced step's family inputs made
                    // from the previous stage's extra values read this run's (StageExtraOfRun), or its layout on the devices.
                    StageExtraOfRun = stageExtra;
                    StageExtraLayoutOfRun = stageExtraLayout;
                    // The tensors an advanced step rebinds, in the order the emission takes them (rows, carry, extra).
                    var advancing = new List<Tensor> { stageInput };
                    if (stageCarry != null) advancing.Add(stageCarry);
                    if (stageExtraDevice != null) advancing.Add(stageExtraDevice);
                    CachedGraph graph;
                    StepOutputs outputs;
                    bool owned;
                    try
                    {
                        for (int attempt = 0; ; attempt++)
                        {
                            try
                            {
                                graph = RunTraced(rows, slots, first, counts, starts, replayable, request.RecurrentSnapshots, 0,
                                    step => EmitStep(step, stageInput, request, from, to, last, stageCarry, stageExtra, stageExtraDevice, stageExtraLayout),
                                    out StepOutputs stageOutputs, out bool stageOwned,
                                    shape: $"{request.Shape}|stage{s}" + (stageExtraDevice != null ? $"|x{stageExtraDevice.ElementCount()}" : ""),
                                    advanceHidden: request.PositionTable == null ? stageInput : null,
                                    advanceInputs: request.PositionTable == null && advancing.Count > 1 ? advancing.ToArray() : null,
                                    followDFlash: request.FollowDFlash, beforeRun: s == 0 ? receive : null);
                                outputs = stageOutputs;
                                owned = stageOwned;
                                break;
                            }
                            // Nothing of this stage ran (its graph is allocated before it computes), but the stages before it did, and
                            // their recurrent states moved on: the step tried again from its first stage, as its callers do, advanced
                            // them twice. So this stage alone runs again, with the memory a step can do without freed. (Not over nodes,
                            // nor with experts on the host, whose staging allocates in the middle of a graph.) Still short of memory,
                            // the step ends here for good where there are such states. (Not a verify that keeps its rows' states: its
                            // stages left the live ones alone, so its caller repeats or declines it.)
                            catch (InvalidOperationException ex) when (s > 0 && IsGraphAllocationFailure(ex))
                            {
                                if (attempt == 2 || IsMultiNodePipeline || AnyExpertLayerOffloaded())
                                {
                                    if (!request.RecurrentSnapshots && MarkStatesAhead(slots)) throw StepWithoutMemory(ex, rows, null);
                                    throw;
                                }
                                for (int done = 0; spent != null && done < s; done++)
                                {
                                    spent[done]?.Dispose();
                                    spent[done] = null;
                                }
                                ReleaseSettledWindowBuffers(request.RecurrentSnapshots ? slots : null);
                                FreeGraphMemory(last: attempt > 0);
                                EnterStage(s);
                            }
                        }
                    }
                    finally
                    {
                        StageExtraOfRun = null;
                        StageExtraLayoutOfRun = null;
                    }
                    if (graph == null)
                    {
                        // (A node of a multi-node pipeline cannot fall back to per-op layers: its peers wait on the protocol.)
                        if (s == 0 && !IsMultiNodePipeline) return false;
                        throw new InvalidOperationException($"{Config.Architecture}: stage {s}'s graph declined after stage 0 ran" +
                            (IsMultiNodePipeline ? " (or on a node of a multi-node pipeline)." : "."));
                    }
                    try
                    {
                        CountDeviceRoutes(graph, outputs);
                        HandOverDeviceRoutes(graph, outputs, starts, counts);
                        if (outputs.Captures != null)
                            for (int c = 0; c < outputs.Captures.Length; c++)
                                if (outputs.Captures[c] >= 0) captures[c] = (float[])graph.Outputs[outputs.Captures[c]].Clone();
                        // Tests: every stage's product taps, the step's first row of each (as a single device reads them).
                        if (CaptureLayersForTests != null)
                        {
                            var products = s == 0 || ProductCapturesForTests == null
                                ? new Dictionary<string, float[]>(StringComparer.Ordinal)
                                : new Dictionary<string, float[]>(ProductCapturesForTests, StringComparer.Ordinal);
                            if (_productTaps != null)
                                foreach (var (name, tap) in _productTaps) products[name] = (float[])graph.Outputs[tap].Clone();
                            ProductCapturesForTests = products;
                        }
                        if (!last)
                        {
                            // An extra the run kept on the device goes on beside the rows (its host array was not written).
                            bool extraKept = _handed != null && s < _handed.Length && _handed[s].Extra != null;
                            extra = outputs.ExtraAt > 0 && !extraKept ? (float[])graph.Outputs[outputs.ExtraAt - 1].Clone() : null;
                            // A row replay cut this stage's rows: the next stage takes the kept rows.
                            if (_stageReplay is { Keep: { } keep })
                            {
                                var keptFirst = new int[counts.Length];
                                var keptStarts = new int[counts.Length];
                                int at = 0;
                                for (int q = 0; q < counts.Length; q++)
                                {
                                    keptFirst[q] = at;
                                    keptStarts[q] = starts[q] + counts[q] - keep[q];
                                    at += keep[q];
                                }
                                (rows, first, counts, starts) = (at, keptFirst, (int[])keep.Clone(), keptStarts);
                            }
                            if (sends)
                            {
                                SendNodeStage(graph.Outputs[outputs.Hidden], outputs.CarryAt > 0 ? graph.Outputs[outputs.CarryAt - 1] : null,
                                    extra, rows);
                                result = new GraphResult { Captures = captures };
                                continue;
                            }
                            // The rows (and carry) the run kept on this stage's device go to the next stage's on the devices;
                            // a backend without that reads them back and they pass through managed arrays, as they always did.
                            (Tensor nextRows, Tensor nextCarry, Tensor nextExtra, object nextLayout) = HandOffStageAll(s, rows);
                            if (!ReferenceEquals(input, hidden)) input.Dispose();
                            carry?.Dispose();
                            carry = null;
                            extraDevice?.Dispose();
                            extraDevice = null;
                            extraLayout = null;
                            EnterStage(s + 1);
                            if (nextRows != null)
                            {
                                input = nextRows;
                                carry = nextCarry;
                                extraDevice = nextExtra;
                                extraLayout = nextLayout;
                                continue;
                            }
                            nextExtra?.Dispose();
                            // CreateFloatTensor copies the plan's output into the new tensor: no managed copy first (a prompt's
                            // rows are hidden x hyper-connection streams wide: 50 MB a stage boundary for GLM-5.3 Flash's ~512-row
                            // prompt on ggml_vulkan, a large-object allocation and copy each).
                            input = CreateFloatTensor(graph.Outputs[outputs.Hidden], rows, StreamWidth);
                            CountHostHandOff(input);
                            if (outputs.CarryAt > 0)
                            {
                                carry = CreateFloatTensor(graph.Outputs[outputs.CarryAt - 1], rows, StageCarryWidth);
                                CountHostHandOff(carry);
                            }
                            continue;
                        }
                        result = new GraphResult
                        {
                            Logits = outputs.Logits >= 0 ? graph.Outputs[outputs.Logits] : null,
                            Final = outputs.Final >= 0 ? graph.Outputs[outputs.Final] : null,
                            Captures = captures,
                            LastHidden = outputs.LastHiddenAt > 0 ? (float[])graph.Outputs[outputs.LastHiddenAt - 1].Clone() : null,
                        };
                    }
                    finally
                    {
                        // A one-shot stage graph is freed once the step's last stage ran, not after its own run: on ggml_cuda a
                        // graph's free releases its packed inputs' device and page-locked buffers, which waits for the device, so
                        // the host waited for each stage's device work before it traced and launched the next stage (GLM-5.3
                        // Flash --layer-split 4 on four A40s: 30-41 ms a stage of a short prompt, 194-208 ms of a ~512-row one,
                        // three times a step; D95).
                        if (owned)
                        {
                            if (FreeStageGraphsAtOnceForTests)
                            {
                                graph.Dispose();
                                if (s < stages - 1) freedEarly++;
                            }
                            else (spent ??= new CachedGraph[stages])[s] = graph;
                        }
                    }
                }
                return true;
            }
            finally
            {
                if (!ReferenceEquals(input, hidden)) input.Dispose();
                carry?.Dispose();
                extraDevice?.Dispose();
                ReleaseHandedRows();
                if (spent != null)
                    foreach (CachedGraph stageGraph in spent) stageGraph?.Dispose();
                StageGraphsFreedBeforeLastStageForTests = freedEarly;
                _stageReplay = null;
                EnterStage(0);
            }
        }

        // ---------------------------------------------------------------- stage hand-off on the devices

        /// <summary>Tests: a stage's rows pass to the next stage through the host (read back, managed arrays), as before the
        /// executors handed them over on the devices.</summary>
        internal bool StageHandOffOnHostForTests { get; set; }

        /// <summary>Tests: a staged step frees each one-shot stage graph right after the graph's own run, as before D95 (the
        /// host then waited for that stage's device work), not after the step's last stage ran.</summary>
        internal bool FreeStageGraphsAtOnceForTests { get; set; }

        /// <summary>Tests: the F32 values of compiled outputs the GGML executors of this model's devices kept no host array for
        /// (they stay on the device at every run: a stage's rows for the next stage; D97).</summary>
        internal long HostOutputFloatsSkippedForTests
        {
            get
            {
                long sum = 0;
                var seen = new HashSet<IGraphExecutor>(ReferenceEqualityComparer.Instance);
                foreach (IGraphExecutor e in _graphExecutors.Values)
                    if (e is GgmlGraphExecutor ggml && seen.Add(e)) sum += ggml.HostOutputFloatsSkipped;
                return sum;
            }
        }

        /// <summary>Tests: how many one-shot stage graphs the last staged step freed before its last stage ran.</summary>
        internal int StageGraphsFreedBeforeLastStageForTests { get; private set; }

        /// <summary>Tests: a node receives its hand-off before it traces its first stage, as before D96.</summary>
        internal bool ReceiveNodeStageFirstForTests { get; set; }

        /// <summary>Tests: the prompt steps whose first stage this node traced and built before its hand-off arrived.</summary>
        internal int NodeStagesBuiltBeforeHandOffForTests { get; private set; }

        /// <summary>The rows (and the family's carry) each stage's last run kept on its device for the next stage, by stage
        /// (<see cref="GraphStep.HandOffOutputs"/>): taken by whoever hands them over (<see cref="HandOffStageAll"/>).</summary>
        private (Tensor Rows, Tensor Carry, Tensor Extra, object Layout)[] _handed;

        /// <summary>Hand-off output <paramref name="at"/> of <paramref name="handOff"/> ([rows, carry, family extra], -1 or past
        /// the end: none).</summary>
        private static int HandOffAt(int[] handOff, int at) => handOff != null && at < handOff.Length ? handOff[at] : -1;

        /// <summary>The outputs <paramref name="handOff"/> keeps on the device (its entries that name one).</summary>
        private static int[] KeptOutputs(int[] handOff) => handOff == null ? null : Array.FindAll(handOff, o => o >= 0);

        /// <summary>Whether stage <paramref name="stage"/>'s rows go to the next local stage on the devices: the stage's executor
        /// hands rows to that stage's device (<see cref="IGraphStageHandoff"/>: direct CUDA's, and the managed executor's
        /// between simulated host devices). A tensor-parallel stage's ranks keep handing their rows over through the host, and
        /// a node's last stage hands them to the network.</summary>
        private bool HandsOffOnDevice(int stage)
            => !StageHandOffOnHostForTests && !_rankGraphs && _mesh != null && stage + 1 < _mesh.Stages
               && ExecutorFor(_mesh.Allocator(stage, 0)) is IGraphStageHandoff executor && executor.HandsOffTo(_mesh.Allocator(stage + 1, 0));

        /// <summary>Keep the rows (and carry) the active stage's run left on its device for the next stage (the caller's
        /// references), in place of any it kept before and nobody took.</summary>
        private void KeepHandedRows(Tensor rows, Tensor carry, Tensor extra = null, object layout = null)
        {
            _handed ??= new (Tensor, Tensor, Tensor, object)[Math.Max(1, _mesh?.Stages ?? 1)];
            int stage = _activeStage;
            _handed[stage].Rows?.Dispose();
            _handed[stage].Carry?.Dispose();
            _handed[stage].Extra?.Dispose();
            _handed[stage] = (rows, carry, extra, layout);
        }

        /// <summary>Release rows kept for a hand-off nobody took (a step that failed half way).</summary>
        private void ReleaseHandedRows()
        {
            if (_handed == null) return;
            for (int s = 0; s < _handed.Length; s++)
            {
                _handed[s].Rows?.Dispose();
                _handed[s].Carry?.Dispose();
                _handed[s].Extra?.Dispose();
                _handed[s] = default;
            }
        }

        /// <summary>
        /// Stage <paramref name="stage"/>'s kept rows [<paramref name="rows"/>, <see cref="StreamWidth"/>] and carry on the next
        /// stage's device (the caller owns them), copied there without the host reading them, with the family's stage extra
        /// kept beside the rows (<see cref="StageExtraOnDevice"/>) and the layout object its emitting step gave it; default
        /// where the stage's run kept none (its rows were read back: the caller passes them through the host).
        /// </summary>
        private (Tensor Rows, Tensor Carry, Tensor Extra, object Layout) HandOffStageAll(int stage, int rows)
        {
            if (_handed == null || stage >= _handed.Length || _handed[stage].Rows == null) return default;
            (Tensor kept, Tensor keptCarry, Tensor keptExtra, object layout) = _handed[stage];
            _handed[stage] = default;
            Tensor moved = null, movedCarry = null, movedExtra = null;
            try
            {
                moved = HandOffRows(stage, kept, rows, StreamWidth);
                if (keptCarry != null) movedCarry = HandOffRows(stage, keptCarry, rows, StageCarryWidth);
                if (keptExtra != null) movedExtra = HandOffRows(stage, keptExtra, 1, checked((int)keptExtra.ElementCount()));
                return (moved, movedCarry, movedExtra, layout);
            }
            catch
            {
                moved?.Dispose();
                movedCarry?.Dispose();
                throw;
            }
            finally
            {
                kept.Dispose();
                keptCarry?.Dispose();
                keptExtra?.Dispose();
            }
        }

        /// <summary>One kept tensor of stage <paramref name="stage"/> on the next stage's device as [rows, width], counted by
        /// the path it took. A hand-off the executor declines after all (a recording in progress on either device) reads the
        /// rows back and writes them there, as a host hand-off.</summary>
        private Tensor HandOffRows(int stage, Tensor kept, int rows, int width)
        {
            IAllocator target = _mesh.Allocator(stage + 1, 0);
            long bytes = (long)rows * width * sizeof(float);
            if (kept.ElementCount() != (long)rows * width)
                throw new InvalidOperationException($"{Config.Architecture}: stage {stage} kept {kept.ElementCount()} values for {rows} x {width}.");
            Tensor moved = ((IGraphStageHandoff)ExecutorFor(_mesh.Allocator(stage, 0))).HandOff(kept, target, out GraphHandOffPath path);
            if (moved == null)
            {
                moved = new Tensor(target, DType.Float32, rows, width);
                moved.SetElementsAsFloat(kept.GetElementsAsFloat(checked((int)kept.ElementCount())));
                HostWritten(moved);
                Census.HostHandOffs++;
                Census.HostHandOffBytes += bytes;
                return moved;
            }
            Census.DeviceHandOffs++;
            switch (path)
            {
                case GraphHandOffPath.Peer: Census.PeerHandOffBytes += bytes; break;
                case GraphHandOffPath.HostStaged: Census.StagedHandOffBytes += bytes; break;
                default: Census.SameDeviceHandOffBytes += bytes; break;
            }
            if (moved.DimensionCount == 2 && moved.Sizes[0] == rows && moved.Sizes[1] == width) return moved;
            Tensor shaped = moved.View(rows, width);
            moved.Dispose();
            return shaped;
        }

        /// <summary>Count a stage boundary crossed through the host: <paramref name="moved"/> was read back and written up.</summary>
        private void CountHostHandOff(Tensor moved)
        {
            Census.HostHandOffs++;
            Census.HostHandOffBytes += moved.ElementCount() * sizeof(float);
        }

        /// <summary>Floats per row a family carries from one whole-layer stage to the next beside the stream (0: none): what
        /// the stream input made that later layers read (Gemma 4's per-layer embeddings).</summary>
        protected virtual int StageCarryWidth => 0;

        /// <summary>The stage's carry [<see cref="StageCarryWidth"/>, rows] for the next stage (a stage that is not the last).</summary>
        protected virtual int EmitStageCarry(GraphStep step) => throw new NotSupportedException($"{Config.Architecture} carries nothing across stages.");

        /// <summary>A later stage's carry [<see cref="StageCarryWidth"/>, rows], before its layers.</summary>
        protected virtual void TakeStageCarry(GraphStep step, int carry) { }

        /// <summary>
        /// A family's values for the next stage beside the stream and the carry, of any size (F32 [<paramref name="floats"/>]): what
        /// a stage's layers made that a later stage's layers read and that is not a value a row (DeepSeek V4.1: the compressed rows
        /// its KV sources wrote this step, which a later stage keeps a copy of). -1: none (the default). The next stage's family
        /// receives them on the host (<see cref="TakeStageExtra"/>) before its layers.
        /// </summary>
        protected virtual int EmitStageExtra(GraphStep step, out long floats)
        {
            floats = 0;
            return -1;
        }

        /// <summary>Whether <see cref="EmitStageExtra"/> may emit values (a family that overrides it says so): a node then receives
        /// the previous node's hand-off before it traces its first stage, whose trace reads them.</summary>
        protected virtual bool HandsStageExtra => false;

        /// <summary>The previous stage's <see cref="EmitStageExtra"/> values for the step of the stage starting at layer
        /// <paramref name="from"/>. Default: none expected. A decode step run again a position on (an advance) traces nothing:
        /// the family's inputs made from these values read the new ones from <see cref="StageExtraOfRun"/> in their refills.</summary>
        protected virtual void TakeStageExtra(GraphStep step, int from, float[] values) { }

        /// <summary>Whether the family's stage extra goes to the next stage on the devices where the executors hand rows over
        /// there (beside the rows: <see cref="TakeStageExtraOnDevice"/>; the host never reads it). The family then describes its
        /// extra by a layout object it sets on the emitting step (<see cref="GraphStep.StageExtraLayout"/>).</summary>
        protected virtual bool StageExtraOnDevice => false;

        /// <summary>The previous stage's extra on this stage's device (<paramref name="extra"/>, an input node of
        /// <paramref name="floats"/> values), laid out as <paramref name="layout"/> (the emitting step's
        /// <see cref="GraphStep.StageExtraLayout"/>).</summary>
        protected virtual void TakeStageExtraOnDevice(GraphStep step, int from, int extra, long floats, object layout)
            => throw new NotSupportedException($"{Config.Architecture} takes no stage extra on the device.");

        /// <summary>The layout of the stage extra the stage being run receives on the device (traced or advanced), or null: what
        /// an advanced step's refills check against the layout they were traced with.</summary>
        protected object StageExtraLayoutOfRun { get; private set; }

        /// <summary>The previous stage's <see cref="EmitStageExtra"/> values for the stage step being run (traced or advanced), or
        /// null: what an advanced step's refills of <see cref="TakeStageExtra"/>'s inputs read.</summary>
        protected float[] StageExtraOfRun { get; private set; }

        /// <summary>The decoder layers of pipeline stage <paramref name="stage"/>: [from, to).</summary>
        private (int From, int To) StageLayers(int stage)
        {
            int from = -1, to = -1;
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!OwnsLayer(l) || _mesh.StageOf(l) != stage) continue;   // (a multi-node pipeline's other nodes' layers)
                if (from < 0) from = l;
                else if (to != l) throw new InvalidOperationException($"{Config.Architecture}: stage {stage}'s layers are not contiguous.");
                to = l + 1;
            }
            return from < 0 ? (0, 0) : (from, to);
        }

        /// <summary>
        /// Trace <paramref name="emit"/> once and run it: a replayable step runs the cached graph of the trace's
        /// signature, if there is one (only this step's inputs are the trace's then); otherwise the trace's program is
        /// built (and cached when replayable).
        /// Returns the graph whose outputs hold the results (the caller disposes it when
        /// <paramref name="owned"/>), or null when the lowering met a case it does not express
        /// (nothing was run).
        /// </summary>
        /// <param name="advanceHidden">The step's embedded rows, when a decode step may run as the previous one
        /// advanced (<see cref="TryAdvanceDecode"/>) instead of being traced.</param>
        /// <param name="attentionFloors">Each sequence's attention floor in place of <paramref name="attentionFloor"/>
        /// (GraphStep.AttentionFloors), or null.</param>
        private protected CachedGraph RunTraced(int rows, Slot[] slots, int[] first, int[] counts, int[] starts, bool replayable,
            bool snapshots, int attentionFloor, Func<GraphStep, StepOutputs> emit, out StepOutputs outputs, out bool owned,
            bool deviceOutputs = false, string shape = null, Tensor advanceHidden = null, Tensor[] advanceInputs = null,
            int[] attentionFloors = null, DFlashFollowPlan followDFlash = null, bool batchedTokenDecode = false, Action beforeRun = null)
        {
            // The rows from each start on are written: the checkpoints sharing them past it go first (StandardDecoderModel.RowShares.cs).
            PrepareWrites(slots, starts);
            // A drafter's steps (IGraphExecutor.Drafting): its proposals are verified, so its products may take kernels whose
            // last bits vary (the direct engines ran their drafters' Q4_K products on the int8 tensor cores).
            bool drafting = shape != null && shape.StartsWith(DraftShapePrefix, StringComparison.Ordinal), ran = true;
            try
            {
                using (GraphExecutor.EnterRun(new GraphRunContext(Drafting: drafting, StepSequences: counts.Length) { BatchedTokenDecode = batchedTokenDecode }))
                    return RunTracedAs(rows, slots, first, counts, starts, replayable, snapshots, attentionFloor, emit, out outputs, out owned,
                        deviceOutputs, shape, advanceHidden, advanceInputs, attentionFloors, followDFlash, beforeRun);
            }
            catch (Exception ex)
            {
                ran = RanInPart(ex, slots, keepsStates: snapshots || drafting);
                throw;
            }
            finally
            {
                if (ran && !drafting) NoteRowsWritten(slots, starts, counts);   // (a draft layer's rows lie in linear caches of its own)
            }
        }

        /// <param name="beforeRun">Called once before anything of the step runs (after its trace and build where those come
        /// first): what makes the step's inputs' values (a node's hand-off received into its first stage's input).</param>
        private CachedGraph RunTracedAs(int rows, Slot[] slots, int[] first, int[] counts, int[] starts, bool replayable,
            bool snapshots, int attentionFloor, Func<GraphStep, StepOutputs> emit, out StepOutputs outputs, out bool owned,
            bool deviceOutputs, string shape, Tensor advanceHidden, Tensor[] advanceInputs, int[] attentionFloors, DFlashFollowPlan followDFlash,
            Action beforeRun = null)
        {
            void Ready()
            {
                Action ready = beforeRun;
                beforeRun = null;
                ready?.Invoke();
            }
            GraphStep step = null;
            CachedGraph graph = null;
            owned = false;
            outputs = default;
            // A decode step, or a verify window (its recurrent snapshots indexed by row, not by position), runs as the kept step of
            // its width advanced to its positions; each width keeps its own.
            Tensor[] advancing = advanceInputs ?? (advanceHidden != null ? new[] { advanceHidden } : null);
            // An adapter's step advances too where the graphs apply it (its kept step binds the adapter's factors, keyed by it).
            bool advance = replayable && advancing != null && !deviceOutputs && DecodeStepsAdvance
                && !DecodeAdvanceDisabled && (StepAdapter == null || AppliesTextLoraInGraphs) && GraphExecutor.Capabilities.Replays
                && counts.Length > 0 && counts[0] >= 1
                && counts[0] <= WidestAdvancedWindow && Array.TrueForAll(counts, c => c == counts[0]) && (counts[0] > 1 || !snapshots)
                // (Not the forward that carries media rows: a kept step's masks and stream input are another forward's.)
                && !CarriesMedia(rows, slots.Length);
            string replayShape = advance && (counts[0] > 1 || snapshots) ? $"{shape}|w{counts[0]}|{(snapshots ? "s" : "")}" : shape;
            if (StepAdapter != null) replayShape += StepLoraKey;
            if (advance)
            {
                Ready();
                if (TryAdvanceDecode(slots, starts, attentionFloor, attentionFloors, replayShape, advancing, followDFlash, out graph, out outputs))
                    return graph;
            }
            try
            {
                // On an executor whose plans do not replay, a step of a kind that already ran as a recorded program
                // streams (its ops run as they are emitted, overlapping the device): it cannot be rejected half way through.
                replayable &= GraphExecutor.Capabilities.Replays;
                string kind = null;
                if (GraphExecutor is IStreamingGraphExecutor streaming)
                {
                    // Everything that changes what the step emits: a stream frees each node after the template's
                    // last reader, so a step that emits differently (other outputs, another stage) must not share it.
                    string floored = attentionFloors == null ? $"{attentionFloor > 0}" : string.Concat(Array.ConvertAll(attentionFloors, f => f > 0 ? '1' : '0'));
                    kind = $"{rows}|{slots.Length}|{snapshots}|{floored}|{emit.Method.MetadataToken}|{string.Join(",", counts)}|{shape}|{EmissionVariant(counts, starts)}" +
                        RingWrapVariant(counts, starts) + RowReplayVariant(slots, counts, starts) + (FloatProductsForTests ? "|f32" : "") +
                        // The forward that carries media rows emits them apart (its stream input, its masks' open cells).
                        (CarriesMedia(rows, slots.Length) ? "|media" : "");
                    // A decode step that could advance runs as the recorded program instead, so it is kept for the next
                    // step to advance (a streamed step keeps nothing: decode would re-emit every node of every step).
                    if (_streamedKinds.Contains(kind) && !advance)
                    {
                        IGraphStream stream = streaming.OpenStream(_streamTemplates.GetValueOrDefault(kind));
                        if (deviceOutputs && stream is IGraphTensorOutputs keepStream) keepStream.KeepTensors = true;
                        graph = new CachedGraph { Plan = stream };
                        owned = true;
                        step = new GraphStep(this, rows, slots, first, counts, starts, false, snapshots, record: false)
                            { AttentionFloor = attentionFloor, AttentionFloors = attentionFloors, Sink = stream };
                        StepOutputs emitted = default;
                        GraphStep streamed = step;
                        Ready();
                        bool ok = stream.Execute(() =>
                        {
                            emitted = emit(streamed);
                            return streamed.Run(stream);
                        });
                        outputs = emitted;
                        if (!ok)
                            throw new InvalidOperationException($"{Config.Architecture} graph step failed: {stream.LastError}");
                        GraphRuns++;
                        foreach (Slot slot in slots) slot.DeviceDirty = true;
                        return graph;
                    }
                }
                // One trace serves both: its signature finds a kept plan, and its program is built where none is kept. While the
                // steps of its kind find their plans, one is traced for its signature alone (keeping the nodes is a quarter of a
                // trace), and once more with them where it finds none.
                bool timed = StepPhaseLog || _inWarmup;
                long traceStart = timed ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                (string, int, int) traced = (shape, rows, slots.Length);
                for (bool record = !replayable || !_tracesFindPlans.Contains(traced); ; record = true)
                {
                    step = new GraphStep(this, rows, slots, first, counts, starts, replayable, snapshots, record)
                        { AttentionFloor = attentionFloor, AttentionFloors = attentionFloors };
                    outputs = emit(step);
                    if (!replayable) break;
                    if (_graphCache.TryGetValue(step.Signature, out graph))
                    {
                        _graphLru.Remove(step.Signature);
                        _graphLru.AddFirst(step.Signature);
                        graph.RequestEnded = false;
                        GraphReplays++;
                    }
                    else graph = TakeMovedGraph(step);
                    if (graph != null)
                    {
                        _tracesFindPlans.Add(traced);
                        step.AdoptReads(graph);
                        if (StepPhaseLog) _stepTraceTicks += System.Diagnostics.Stopwatch.GetTimestamp() - traceStart;
                        break;
                    }
                    _tracesFindPlans.Remove(traced);
                    if (record) break;
                    step.Dispose();
                    step = null;
                    SignatureTracesRepeated++;
                }
                if (graph == null)
                {
                    long buildStart = timed ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                    graph = step.Build(replayable, reorder: replayable && GraphConcurrencyReorder);
                    if (timed)
                    {
                        long built = System.Diagnostics.Stopwatch.GetTimestamp();
                        _stepTraceTicks += buildStart - traceStart;
                        _stepBuildTicks += built - buildStart;
                        // The warm-up's steps, in the start-up timeline: what their first trace, build and run cost.
                        if (_inWarmup)
                        {
                            TensorSharp.Runtime.StartupTimeline.Add("warm-up graph steps: traced", traceStart + (built - buildStart));
                            TensorSharp.Runtime.StartupTimeline.Add("warm-up graph steps: built", buildStart);
                        }
                    }
                    GraphBuilds++;
                    if (replayable)
                    {
                        var key = step.Signature;
                        graph.Stage = _activeStage;
                        graph.Structure = step.StructuralSignature;
                        _graphCache[key] = graph;
                        _graphLru.AddFirst(key);
                        TrimGraphCache(_activeStage);
                    }
                    else
                    {
                        owned = true;
                    }
                }

                Ready();
                if (GraphAllocationFailureForTests?.Invoke(counts, snapshots) == true)
                    throw new InvalidOperationException($"{Config.Architecture} graph step failed: graph builder: failed to allocate the graph's compute memory. (injected)");
                // A decode step whose plan an earlier request recorded over this slot replays that recording.
                if (advance && !owned && step.Advanceable && (_parkedRecordings.Count > 0 || _decodeReplays.ContainsKey(replayShape ?? ""))
                    && TryRunParked(step, graph, outputs, slots, starts, attentionFloor, replayShape, followDFlash))
                {
                    step = null;   // the kept step owns it now
                    GraphRuns++;
                    foreach (Slot slot in slots) slot.DeviceDirty = true;
                    return graph;
                }

                if (graph.Plan is IGraphTensorOutputs keep) keep.KeepTensors = deviceOutputs;
                // A decode step that will advance records on its first run: running it unrecorded first cost every width a
                // request starts and every 256 positions one more step (~1.5% of a Qwen3.8 Flash Next MTP reply on an A40).
                if (advance && !owned && step.Advanceable && kind == null && GraphExecutor is IDecodeCaptureExecutor)
                {
                    DecodeReplay kept = KeepDecodeReplay(step, graph, outputs, slots, starts, attentionFloor, replayShape, followDFlash);
                    step = null;   // the kept step owns it now
                    if (!TryRunRecorded(kept, graph, slots, starts)) RunUnrecorded(kept, graph);
                    GraphRuns++;
                    foreach (Slot slot in slots) slot.DeviceDirty = true;
                    return graph;
                }
                long runStart = StepPhaseLog || _inWarmup ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                RunPlan(step, graph);
                if (StepPhaseLog) _stepRunTicks += System.Diagnostics.Stopwatch.GetTimestamp() - runStart;
                if (_inWarmup) TensorSharp.Runtime.StartupTimeline.Add("warm-up graph steps: run", runStart);
                GraphRuns++;
                if (kind != null && _streamedKinds.Add(kind))
                {
                    _streamTemplates[kind] = step.Program;
                    if (snapshots) _snapshotStreamedKinds.Add(kind);
                }
                foreach (Slot slot in slots) slot.DeviceDirty = true;
                if (advance && !owned && step.Advanceable)
                {
                    KeepDecodeReplay(step, graph, outputs, slots, starts, attentionFloor, replayShape, followDFlash);
                    step = null;   // the replay owns it now
                }
                return graph;
            }
            catch (InvalidOperationException rejected) when (step != null && step.Rejected)
            {
                // The lowering met a case it does not express; nothing was built or run.
                if (owned) graph?.Dispose();
                owned = false;
                ClearGraphCache();
                // A family the per-op layers do not implement has nothing to fall back to.
                if (RequiresGraphs)
                    throw new NotSupportedException($"{Config.Architecture} runs only as graphs, and this step's graph was rejected: {rejected.Message}", rejected);
                return null;
            }
            catch
            {
                if (owned) graph?.Dispose();
                throw;
            }
            finally
            {
                step?.Dispose();
            }
        }

        /// <summary>
        /// One layer's recurrent mixer as its own graph, for the per-op path where the family's
        /// lowering is the implementation for these weights: <paramref name="raw"/> is the layer input
        /// [rows, hidden] (its norm runs in the graph), <paramref name="state"/> the sequence's state,
        /// host-current before and after (the per-op path's invariant). Returns [rows, hidden].
        /// </summary>
        protected Tensor RunRecurrentMixerGraph(RankScope scope, Tensor raw, int layer, RecurrentState state)
        {
            int rows = (int)raw.Sizes[0], hiddenSize = Config.HiddenSize;
            var slot = new Slot { Recurrent = new RecurrentState[TotalLayers][] };
            slot.Recurrent[layer] = new[] { state };
            CachedGraph graph = RunTraced(rows, new[] { slot }, new[] { 0 }, new[] { rows }, new[] { 0 },
                replayable: rows <= SmallChunkRows, snapshots: false, attentionFloor: 0,
                step =>
                {
                    int x = step.RmsNorm(step.Input(raw, hiddenSize, rows), LayerName(layer, "attn_norm.weight"));
                    return new StepOutputs { Logits = -1, Final = step.Output(EmitRecurrentMixer(step, layer, x), (long)hiddenSize * rows) };
                },
                out StepOutputs outputs, out bool owned, deviceOutputs: true);
            if (graph == null)
                throw new NotSupportedException($"{Config.Architecture}: layer {layer}'s recurrent mixer cannot run as a graph.");
            try
            {
                // A tensor executor hands the result over on the device (no host copy, no wait).
                if (graph.Plan is IGraphTensorOutputs device && device.KeepTensors)
                {
                    using Tensor y = device.TakeOutput(outputs.Final);
                    return y.View(rows, hiddenSize);
                }
                foreach (Tensor t in state.HostTensors) SyncStateTensor(t);
                var result = new Tensor(scope.Allocator, DType.Float32, rows, hiddenSize);
                result.SetElementsAsFloat(graph.Outputs[outputs.Final]);
                HostWritten(result);
                return result;
            }
            finally
            {
                if (owned) graph.Dispose();
            }
        }

        internal struct StepOutputs
        {
            public int Logits, Final, Hidden;
            public int DraftChainToken;
            /// <summary>The output of the sequences' last final-normed rows, plus one (0: none), so every construction that
            /// does not set it means none.</summary>
            public int LastHiddenAt;
            /// <summary>The stage's carry for the next stage (<see cref="StageCarryWidth"/>), plus one (0: none).</summary>
            public int CarryAt;
            /// <summary>The family's values for the next stage beside the carry (<see cref="EmitStageExtra"/>), plus one (0: none).</summary>
            public int ExtraAt;
            /// <summary>The logits of the request's <see cref="GraphRequest.LogitRows"/> beside the greedy ids, plus one (0: none).</summary>
            public int RowLogitsAt;
            public int[] RankLogits;   // each rank's slice of the vocabulary (a vocabulary-split head), in rank order
            public int[] Captures;   // -1: the captured layer is another stage's
            public (int Output, int Layer)[] Routes;   // resident MoE layers' top-K ids while device routes are recorded
            public (int Layer, int Ids, int Scores)[] RouteOutputs;   // tests: DeviceRoutesForTests's outputs
            public int[] Draft;   // a block draft's results: its ids' outputs, then its confidences' (see EmitDFlashBlock)
            public int[] Lattice; // or its candidates, their own scores and what each scores after those before it (EmitDFlashLattice)
            public int[] Trace;   // tests: a block's head logits, then each slot's candidates and scores (DFlashTraceForTests)
        }

        /// <summary>Trace one step: every layer, then what the request asks for.</summary>
        private StepOutputs EmitStep(GraphStep step, Tensor hidden, GraphRequest request)
            => EmitStep(step, hidden, request, 0, Config.NumLayers, head: true);

        /// <summary>Tests (with <see cref="CaptureLayersForTests"/> set): the first row of every weight product the step's
        /// emission names (<see cref="GraphStep.MatMul"/>; the first product of each weight), read back after a single-device
        /// run into <see cref="ProductCapturesForTests"/>. Not inside a fused region, whose ops' results are not read.</summary>
        private Dictionary<string, int> _productTaps;

        /// <summary>The last step's product taps, by weight name (see <see cref="_productTaps"/>): a single device's, or every
        /// whole-layer stage's of a layer split.</summary>
        internal Dictionary<string, float[]> ProductCapturesForTests { get; private set; }

        /// <summary>Tests: a loaded F32 weight's values, read back (null where the model holds no F32 weight of that name).</summary>
        internal float[] WeightValuesForTests(string name)
            => _weights.TryGetValue(name, out Tensor t) && t.ElementType == DType.Float32 ? t.GetElementsAsFloat(checked((int)t.ElementCount())) : null;

        /// <summary>Tests: the names <see cref="_productTaps"/> takes, by prefix (null: every one; empty: none). A tap reads an
        /// intermediate, so it keeps a backend from fusing that node with the next: tapping a part of a step narrows down
        /// which fusion parts a row.</summary>
        internal string[] ProductTapPrefixesForTests { get; set; }

        private void TapProductForTests(GraphStep step, string weight, int y)
        {
            if (_productTaps == null) return;
            long outDim = _quantWeights.TryGetValue(weight, out QuantizedWeight q) ? q.Ne1 : _weights.TryGetValue(weight, out Tensor t) ? t.Sizes[0] : 0;
            TapNodeForTests(step, weight, y, outDim);
        }

        /// <summary>Tests: the first <paramref name="rowFloats"/> values (the step's first row) of <paramref name="node"/> under
        /// <paramref name="name"/> in <see cref="ProductCapturesForTests"/> (the first tap of a name; not in a fused region).</summary>
        private void TapNodeForTests(GraphStep step, string name, int node, long rowFloats)
        {
            if (_productTaps == null || step.InFusedRegion || rowFloats <= 0 || _productTaps.ContainsKey(name)) return;
            if (ProductTapPrefixesForTests is { } prefixes && !Array.Exists(prefixes, f => name.StartsWith(f, StringComparison.Ordinal))) return;
            _productTaps[name] = step.Output(step.Cont(step.View2(node, rowFloats, 1, rowFloats * sizeof(float), 0)), rowFloats);
        }

        /// <summary>The L2 norm a row of a product's F32 operand may have on an executor that reads it as F16
        /// (<see cref="GraphCapabilities.HalfOperandProducts"/>): within it no value passes 4096 and no 32-value block sums past
        /// sqrt(32) x 4096 = 23170 (what a q8_1 quantization of the rows holds in F16), both well inside F16's 65504.</summary>
        internal const float HalfSafeRowNorm = 4096f;

        /// <summary>
        /// Rows <paramref name="x"/> [width, rows...] that are not normalized (a residual stream, a sum of streams, a gated MLP's
        /// intermediate), for a product that reads them: on an executor whose products of several rows may take F32 operands
        /// in F16 (<see cref="GraphCapabilities.HalfOperandProducts"/>: ggml-vulkan, where a value past 65504 is infinite), a
        /// step of more than <paramref name="columns"/> = 1 rows gets each row divided by its scale s = max(1, |row| /
        /// <see cref="HalfSafeRowNorm"/>) [1, rows...], by which the caller multiplies the product's row: the same values in
        /// exact arithmetic, and the same bits for every row within the norm (s is exactly 1 there: x / 1 and y * 1 are x and y),
        /// which real checkpoints' rows are (their largest product inputs on ggml-vulkan: 100 at most, VMFIX-F). Elsewhere, and on a
        /// one-row step, <paramref name="x"/> itself and -1.
        /// </summary>
        private protected (int Rows, int Scale) HalfSafeRows(GraphStep step, int x, int columns = -1)
        {
            if ((columns < 0 ? step.Rows : columns) <= 1 || GraphExecutor?.Capabilities.HalfOperandProducts != true) return (x, -1);
            const float inverseSquare = 1f / (HalfSafeRowNorm * HalfSafeRowNorm);
            int normOver = step.Op(GraphOp.Sqrt, step.Op(GraphOp.Scale, stackalloc[] { step.Op(GraphOp.SumRows, step.Op(GraphOp.Sqr, x)) },
                default, stackalloc[] { inverseSquare }));
            int scale = step.Op(GraphOp.Clamp, stackalloc[] { normOver }, default, stackalloc[] { 1f, float.PositiveInfinity });
            return (step.Op(GraphOp.Div, x, scale), scale);
        }

        /// <summary><paramref name="weight"/> · <paramref name="x"/> over <paramref name="columns"/> rows (-1: the step's) that are
        /// not normalized, safe from F16 operands (<see cref="HalfSafeRows"/>). The product's sidecar scale and LoRA delta are linear
        /// in the rows, so the row's scale multiplies them back with it; a float weight whose columns take their own matrix-vector
        /// products (<see cref="ExactFloatRowProducts"/>) reads its F32 rows as they are.</summary>
        private protected int UnnormalizedRowsProduct(GraphStep step, string weight, int x, int columns = -1)
        {
            if (columns < 0) columns = step.Rows;
            if (!GuardsUnnormalizedRows(step, weight, columns)) return step.MatMul(weight, x, columns);
            (int rows, int scale) = HalfSafeRows(step, x, columns);
            int y = step.MatMul(weight, rows, columns);
            return scale < 0 ? y : step.Op(GraphOp.Mul, y, scale);
        }

        /// <summary>Whether <paramref name="step"/>'s product of <paramref name="weight"/> over rows that are not normalized takes
        /// them through <see cref="HalfSafeRows"/> (<see cref="UnnormalizedRowsProduct"/>): a step of several rows on an executor
        /// whose products of several rows may read F32 operands as F16, unless the weight's columns take their own matrix-vector
        /// products.</summary>
        private protected bool GuardsUnnormalizedRows(GraphStep step, string weight, int columns = -1)
            => (columns < 0 ? step.Rows : columns) > 1 && GraphExecutor?.Capabilities.HalfOperandProducts == true
                && !(ExactFloatProductsHere && ExactFloatRowProducts(weight) && TryFloatMatrix(weight, out _, out _, step.Rank));

        /// <summary>Whether a SwiGLU under <paramref name="limit"/> (<see cref="ClampedSwiglu"/>; 0: none) can pass F16's 65504:
        /// silu(min(g, L)) * clamp(u, -L, L) stays within L^2, so a clamp below 255 bounds it.</summary>
        private protected static bool SwigluMayPassHalf(float limit) => !(limit > 0f && (double)limit * limit < 65504.0);

        /// <summary>The routed experts' <paramref name="stack"/> (a down projection) over activations <paramref name="act"/>
        /// [ff, K, rows] that are not normalized (a gated MLP's intermediate), by <paramref name="ids"/>: [n, K, rows], and in
        /// <paramref name="scale"/> each (route, row)'s scale [1, K, rows] to multiply the route's output by (with its routing
        /// weight), or -1 where the activations are read as they are (<see cref="HalfSafeRows"/>).</summary>
        private protected int UnnormalizedExpertsProduct(GraphStep step, string stack, int act, int ids, out int scale)
        {
            (int rows, scale) = HalfSafeRows(step, act);
            return step.Op(GraphOp.MulMatId, step.Experts(stack), rows, ids);
        }

        /// <summary>Trace layers [<paramref name="from"/>, <paramref name="to"/>) (one pipeline stage), then
        /// the head when <paramref name="head"/>, else the stage's output rows for the next stage.</summary>
        private StepOutputs EmitStep(GraphStep step, Tensor hidden, GraphRequest request, int from, int to, bool head, Tensor carry = null,
            float[] extra = null, Tensor extraDevice = null, object extraLayout = null)
        {
            _productTaps = CaptureLayersForTests != null ? new Dictionary<string, int>(StringComparer.Ordinal) : null;
            step.PromptChunks = request.PromptChunks;
            if (RoundsStep(request, step.Counts)) step.MarkPromptInt8Activations();
            step.InitialVerifySnapshotCapacity = request.InitialVerifySnapshotCapacity;
            int n = step.Sequences, rows = step.Rows, hiddenSize = Config.HiddenSize, width = StreamWidth;
            var outputs = new StepOutputs { Logits = -1, Final = -1, Hidden = -1 };
            // The first stage widens the embedded rows into the residual stream; later stages receive it.
            int embedded = -1;
            if (from == 0)
            {
                if (request.PackedEmbedding is { } packed)
                {
                    int input = step.InputQuantizedRows(packed.Data, packed.Format, hiddenSize, rows);
                    var indices = new int[rows];
                    for (int i = 0; i < rows; i++) indices[i] = i;
                    embedded = step.Op(GraphOp.GetRows, input, step.ConstantInputI32(indices, rows));
                }
                else
                    embedded = step.HiddenInput(hidden, hiddenSize, rows);
            }
            int h = from == 0 ? EmitStreamInput(step, embedded) : step.HiddenInput(hidden, width, rows);
            // A later stage takes what the family carries beside the stream (Gemma 4's per-layer embeddings).
            if (from > 0 && StageCarryWidth > 0)
                TakeStageCarry(step, step.HiddenInput(carry ?? throw new InvalidOperationException($"{Config.Architecture}: stage from layer {from} has no carry."),
                    StageCarryWidth, rows));
            if (from > 0 && extra != null) TakeStageExtra(step, from, extra);
            else if (from > 0 && extraDevice != null)
            {
                long floats = extraDevice.ElementCount();
                TakeStageExtraOnDevice(step, from, step.HiddenInput(extraDevice, floats, 1), floats, extraLayout);
            }
            var positions = new int[rows];
            void FillPositions()
            {
                for (int s = 0; s < n; s++)
                    for (int i = 0; i < step.Counts[s]; i++) positions[step.First[s] + i] = step.Starts[s] + step.RowDepth(s, i) + step.Slots[s].RopeDelta;
            }
            FillPositions();
            step.SetPositions(positions);
            // (The next window's proposals branch elsewhere.)
            if (step.Branches) step.RefillOnAdvance(step.Positions, () => { FillPositions(); return true; });
            if (request.PositionTable != null)
            {
                if (n != 1) throw new InvalidOperationException("A rotary position table drives one sequence's rows.");
                step.SetPositionTable(AxisMajorPositions(request.PositionTable, rows));
            }

            // The DFlash rings' follow taps the drafter's target layers' rows and writes the rings once it has them all.
            DFlashFollowPlan dflash = request.FollowDFlash;
            int[] targets = null, taps = null;
            // Under a whole-layer split the head's stage taps the drafter's rows (its targets are there: a family-block drafter's
            // placement checks it); the stages before it hand the rows on.
            if (dflash != null && !head && _mesh.Stages > 1) dflash = null;
            if (dflash != null)
            {
                if (to != Config.NumLayers || !head || Array.Exists(DFlashSettings.TargetLayerIds, t => t < from))
                    throw new InvalidOperationException("The drafter's rings follow a step over the whole stack (or the head's stage holding its targets).");
                targets = DFlashSettings.TargetLayerIds;
                taps = new int[targets.Length];
                Array.Fill(taps, -1);
            }
            RowPruning pruning = PlanRowPruning(step, request, from, to, head);
            // A family's row replay cuts the step's rows inside its replay layer (RowReplay); not with a cut planned already.
            if (!pruning.LastRowsOnly) PlanRowReplay(step, request, from, to, head);
            // One device: no partials to sum, and the step itself is the rank that taps and captures.
            EmitBlocks(new ReadOnlySpan<GraphStep>(in step), new Span<int>(ref h), request, new BlockWalk
            {
                From = from, To = to, Pruning = pruning, TapsForTests = _productTaps != null,
                DFlash = dflash, DFlashTargets = targets, DFlashTaps = taps,
            }, ref outputs);
            outputs.Routes = step.Routes;
            outputs.RouteOutputs = step.RouteOutputs;
            if (!head)
            {
                // (A row replay may have cut the step's rows inside the stage: the next stage takes the kept rows.)
                outputs.Hidden = step.Output(h, (long)width * step.Rows);
                if (StageCarryWidth > 0) outputs.CarryAt = step.Output(EmitStageCarry(step), (long)StageCarryWidth * step.Rows) + 1;
                int extraNode = EmitStageExtra(step, out long extraFloats);
                if (extraNode >= 0) outputs.ExtraAt = step.Output(extraNode, extraFloats) + 1;
                // The next local stage reads them on its device: they stay on this one's (a run reads them back otherwise).
                if (HandsOffOnDevice(_activeStage))
                    step.HandOffOutputs = StageExtraOnDevice && outputs.ExtraAt > 0 ? new[] { outputs.Hidden, outputs.CarryAt - 1, outputs.ExtraAt - 1 }
                        : outputs.CarryAt > 0 ? new[] { outputs.Hidden, outputs.CarryAt - 1 } : new[] { outputs.Hidden };
                return outputs;
            }
            // A target past the stack taps the stream leaving it.
            if (TapDFlashFollow(step, h, Config.NumLayers, targets, taps))
                EmitDFlashFollow(step, taps, dflash);
            EmitHead(step, h, request, ref outputs, embedded, lastRowsOnly: pruning.LastRowsOnly);
            return outputs;
        }

        /// <summary>
        /// Which rows a step's layers run (<see cref="PlanRowPruning"/>): every row (the default), the KV-shared tail over each
        /// sequence's last row (<see cref="PrunesKvSharedRows"/>, from <see cref="KvSharedTailStart"/> on), the last layer's
        /// feed-forward over those rows (<see cref="PrunesLastLayerRows"/>), or none of the work past the last cache a step
        /// writes, where nothing reads its stream (<see cref="StreamUnread"/>: the walk ends before layer <see cref="End"/>, and
        /// the layer before it runs no feed-forward, whose output only the stream takes; <see cref="UnreadStreamFrom"/>). It is one
        /// decision a step: every rank of a tensor-parallel step applies it alike, so the ranks' partials, and the collectives
        /// that sum them, keep one shape.
        /// </summary>
        private readonly record struct RowPruning(bool KvSharedTail, bool LastFeedForward, bool StreamUnread = false, int End = 0)
        {
            /// <summary>The stream leaving the stack holds each sequence's last row only, in sequence order (the head's
            /// lastRowsOnly).</summary>
            public bool LastRowsOnly => KvSharedTail || LastFeedForward;
        }

        /// <summary>The rows this step's layers run (<see cref="RowPruning"/>): the KV-shared tail over each sequence's last row
        /// where <see cref="PrunesKvSharedTail"/> allows it, else the last layer's feed-forward where
        /// <see cref="PrunesLastLayer"/> does and the head reads that cut (<paramref name="headReadsCutStream"/>: false for a
        /// head that picks the sequences' last rows from the step's rows itself); only a step that runs the head prunes so, and
        /// one whose stream nothing reads runs none of that work (<see cref="UnreadStreamFrom"/>). Counts the steps each prunes
        /// (tests).</summary>
        private RowPruning PlanRowPruning(GraphStep step, GraphRequest request, int from, int to, bool head, bool headReadsCutStream = true)
        {
            if (head && UnreadStreamFrom(request, from, to) is int unread and >= 0)
            {
                UnreadStreamSteps++;
                return new RowPruning(false, false, StreamUnread: true, End: unread);
            }
            bool tail = head && PrunesKvSharedTail(step, request, from, to);
            bool feedForward = !tail && head && headReadsCutStream && PrunesLastLayer(step, request, from, to);
            if (feedForward) LastLayerPrunedSteps++;
            if (tail) KvSharedTailPrunedSteps++;
            return new RowPruning(tail, feedForward);
        }

        /// <summary>
        /// One walk over decoder layers [<see cref="From"/>, <see cref="To"/>) (<see cref="EmitBlocks"/>), as a step's placement
        /// and its pruning policy lay it out. The placement is the step's ranks: each traces its own shard of every weight
        /// (<see cref="GraphStep.Rank"/>), each block's partial is summed over them before it joins the stream where
        /// <see cref="SumsPartials"/> (tensor parallelism), and the first rank exports what the stack returns from inside it (the
        /// captures, the DFlash rings' taps). The pruning policy (<see cref="Pruning"/>) is the step's, applied to every rank.
        /// </summary>
        private readonly struct BlockWalk
        {
            public int From { get; init; }
            public int To { get; init; }

            /// <summary>Each block's partial (the mixer's, the feed-forward's) is a rank's share: an all-reduce sums it over the
            /// ranks before the block's output joins the rank's copy of the stream.</summary>
            public bool SumsPartials { get; init; }

            public RowPruning Pruning { get; init; }

            /// <summary>Tests: tap each block's input, partial and stream (<see cref="TapNodeForTests"/>; one device).</summary>
            public bool TapsForTests { get; init; }

            /// <summary>The DFlash rings' follow (one device over the whole stack): the plan, the drafter's target layers and
            /// the rows tapped so far (-1: not yet), which the walk fills in.</summary>
            public DFlashFollowPlan DFlash { get; init; }
            public int[] DFlashTargets { get; init; }
            public int[] DFlashTaps { get; init; }
        }

        /// <summary>
        /// The decoder blocks of a step in their execution order, over every rank of the step (<paramref name="steps"/>, one for a
        /// single device or a stage; <paramref name="h"/> is each rank's copy of the stream, updated in place). Each layer: the
        /// KV-shared tail's cut where it starts (<see cref="RowPruning.KvSharedTail"/>), the captures and the DFlash rings' taps of
        /// the stream entering it, the family's prologue, then the mixer and the feed-forward blocks, each as its input
        /// (<see cref="EmitBlockInput"/>), the family's attention, recurrent mixer or feed-forward, the sum of the ranks' partials
        /// (<see cref="BlockWalk.SumsPartials"/>) and its output into the stream (<see cref="EmitBlockOutput"/>); the last layer's
        /// feed-forward over the head's rows when pruned (<see cref="RowPruning.LastFeedForward"/>); and a boundary. The ranks'
        /// nodes are emitted block by block, so every rank's all-reduce follows every rank's partial (a streamed step's ranks
        /// run their ops as they are emitted).
        /// </summary>
        private void EmitBlocks(scoped ReadOnlySpan<GraphStep> steps, scoped Span<int> h, GraphRequest request, in BlockWalk walk,
            ref StepOutputs outputs)
        {
            GraphStep lead = steps[0];
            int ranks = steps.Length, hiddenSize = Config.HiddenSize, width = StreamWidth;
            int tail = walk.Pruning.KvSharedTail ? KvSharedTailStart : -1;
            bool unread = walk.Pruning.StreamUnread;
            int end = unread ? walk.Pruning.End : walk.To;
            bool taps = walk.TapsForTests;
            bool mixerInputCaptures = DFlashSettings is { MixerInputTaps: true };
            if (request.CaptureLayers.Length > 0)
            {
                outputs.Captures = new int[request.CaptureLayers.Length];
                Array.Fill(outputs.Captures, -1);
            }
            Span<int> block = stackalloc int[ranks], context = stackalloc int[ranks];
            for (int layer = walk.From; layer < end; layer++)
            {
                if (layer == tail)
                    for (int r = 0; r < ranks; r++)
                    {
                        PruneStepRows(steps[r]);
                        h[r] = EmitLastRows(steps[r], h[r], width);
                        steps[r].PruneToLastRows();
                    }
                // The captures and the DFlash rings' taps of the stream entering the layer: before its prologue, or after it where
                // the family's drafter reads the prologue's result (CapturesFollowLayerPrologue); a drafter that taps the mixer's
                // normed input (DFlashSettings.MixerInputTaps) takes them there instead.
                bool afterPrologue = CapturesFollowLayerPrologue && !mixerInputCaptures;
                if (!afterPrologue && !mixerInputCaptures) EmitBlockCaptures(lead, h[0], layer, request, walk, ref outputs);
                // A prologue whose value the ranks hold in shares (EmitLayerProloguePartial): every share, then every sum.
                for (int r = 0; r < ranks; r++) block[r] = walk.SumsPartials ? EmitLayerProloguePartial(steps[r], layer, h[r]) : -1;
                if (block[0] >= 0)
                {
                    for (int r = 0; r < ranks; r++)
                    {
                        if (block[r] < 0) throw new InvalidOperationException($"{Config.Architecture} layer {layer}: rank {r} has no share of the prologue's sum.");
                        block[r] = steps[r].Op(GraphOp.AllReduce, block[r]);
                    }
                    for (int r = 0; r < ranks; r++) h[r] = EmitLayerPrologue(steps[r], layer, h[r], block[r]);
                }
                else
                    for (int r = 0; r < ranks; r++) h[r] = EmitLayerPrologue(steps[r], layer, h[r]);
                if (afterPrologue) EmitBlockCaptures(lead, h[0], layer, request, walk, ref outputs);
                if (_hasMixer[layer])
                {
                    bool gatheredAttention = walk.SumsPartials && GathersAttentionOutput(layer);
                    for (int r = 0; r < ranks; r++)
                    {
                        int normed = EmitBlockInput(steps[r], layer, h[r], BlockSite.Mixer, out context[r]);
                        if (r == 0 && mixerInputCaptures)
                            EmitBlockCaptures(lead, normed, layer, request, walk, ref outputs, mixerInput: true);
                        if (taps) TapNodeForTests(steps[r], $"L{layer}.mixer.in", normed, hiddenSize);
                        bool pruned = steps[r].RowsPruned;
                        steps[r].DefersOutputProjection = gatheredAttention;
                        block[r] = _recurrentLayer[layer] ? EmitRecurrentMixer(steps[r], layer, normed) : EmitAttention(steps[r], layer, normed);
                        steps[r].DefersOutputProjection = false;
                        // A row replay cut the step inside the mixer (ReplayCut): the stream follows.
                        if (!pruned && steps[r].RowsPruned) h[r] = steps[r].KeptRowsOf(h[r], width);
                        if (taps) TapNodeForTests(steps[r], $"L{layer}.mixer.out", block[r], hiddenSize);
                    }
                    // The gathered layout: the ranks' shares of what the output projection reads, summed, then each rank's
                    // rows of the projection (the sum below gathers them).
                    long rowShares = 0;   // the block's partial is each rank's rows of the hidden size (a gather)
                    if (gatheredAttention)
                    {
                        string projection = AttentionOutputWeight(layer);
                        int degree = lead.Degree;   // every rank's over the nodes of a multi-node group
                        long share = ShardInputWidth(projection, 0) / degree;
                        for (int r = 0; r < ranks; r++) block[r] = ExchangeShares(steps[r], block[r], share, 1, degree);
                        rowShares = Config.HiddenSize / degree;
                        for (int r = 0; r < ranks; r++)   // the rank's rows
                            block[r] = steps[r].MatMul(projection, UnlayShares(steps[r], block[r], share, 1, degree));
                    }
                    if (walk.SumsPartials)
                        for (int r = 0; r < ranks; r++)
                            block[r] = rowShares > 0 ? ExchangeShares(steps[r], block[r], rowShares, 1, lead.Degree) : steps[r].Op(GraphOp.AllReduce, block[r]);
                    for (int r = 0; r < ranks; r++)
                    {
                        if (rowShares > 0) block[r] = UnlayShares(steps[r], block[r], rowShares, 1, lead.Degree);
                        h[r] = EmitBlockOutput(steps[r], layer, h[r], BlockSite.Mixer, context[r], block[r]);
                        if (taps) TapNodeForTests(steps[r], $"L{layer}.stream.mixer", h[r], width);
                    }
                }
                // The last layer's feed-forward over the rows the head reads only (PrunesLastLayerRows). The runtime's own experts
                // take the step's rows, so there the step itself is cut.
                if (walk.Pruning.LastFeedForward && layer == Config.NumLayers - 1)
                    for (int r = 0; r < ranks; r++)
                    {
                        h[r] = EmitLastRows(steps[r], h[r], width);
                        if (_moeLayer[layer] && !PrunesExpertLastLayer) steps[r].PruneToLastRows();
                        else steps[r].FeedForwardRows = steps[r].Sequences;
                    }
                if (_hasFfn[layer] && !(unread && layer == end - 1 && !FeedForwardWritesState))
                {
                    // The gathered expert layout (GathersExperts): every rank's activation shares, their sum over the ranks, then
                    // every rank's output rows (the block's sum below gathers them), each phase emitted for every rank before the
                    // next reads a sum.
                    bool gathered = walk.SumsPartials && GathersExperts(layer);
                    Span<GatheredMoe> moe = gathered ? new GatheredMoe[ranks] : default;
                    for (int r = 0; r < ranks; r++)
                    {
                        int ffnIn = EmitBlockInput(steps[r], layer, h[r], BlockSite.Ffn, out context[r]);
                        if (taps) TapNodeForTests(steps[r], $"L{layer}.ffn.in", ffnIn, hiddenSize);
                        if (gathered) moe[r] = EmitGatheredMoeShares(steps[r], layer, ffnIn);
                        else block[r] = EmitFeedForward(steps[r], layer, ffnIn, context[r]);
                        if (taps && !gathered) TapNodeForTests(steps[r], $"L{layer}.ffn.out", block[r], hiddenSize);
                    }
                    if (gathered)
                    {
                        int[] summed = new int[ranks];
                        for (int r = 0; r < ranks; r++) summed[r] = ExchangeMoeActivations(steps[r], layer, moe[r]);
                        for (int r = 0; r < ranks; r++)   // the rank's rows
                            block[r] = EmitGatheredMoeRows(steps[r], layer, moe[r] with { Activations = UnlayMoeActivations(steps[r], layer, moe[r], summed[r]) });
                    }
                    if (walk.SumsPartials)
                        for (int r = 0; r < ranks; r++)
                            block[r] = gathered ? ExchangeShares(steps[r], block[r], Config.HiddenSize / lead.Degree, 1, lead.Degree)
                                : steps[r].Op(GraphOp.AllReduce, block[r]);
                    for (int r = 0; r < ranks; r++)
                    {
                        if (gathered) block[r] = UnlayShares(steps[r], block[r], Config.HiddenSize / lead.Degree, 1, lead.Degree);
                        h[r] = EmitBlockOutput(steps[r], layer, h[r], BlockSite.Ffn, context[r], block[r]);
                        if (taps) TapNodeForTests(steps[r], $"L{layer}.stream.ffn", h[r], width);
                    }
                }
                for (int r = 0; r < ranks; r++) steps[r].Boundary(h[r]);
            }
        }

        private void EmitBlockCaptures(GraphStep step, int source, int layer, GraphRequest request, in BlockWalk walk,
            ref StepOutputs outputs, bool mixerInput = false)
        {
            for (int c = 0; c < request.CaptureLayers.Length; c++)
                if (request.CaptureLayers[c] == layer)
                    outputs.Captures[c] = EmitCaptureOutput(step, source, request, layer, mixerInput);
            if (TapDFlashFollow(step, source, layer, walk.DFlashTargets, walk.DFlashTaps, mixerInput))
                EmitDFlashFollow(step, walk.DFlashTaps, walk.DFlash);
        }

        /// <summary>Whether this step runs the KV-shared tail on each sequence's last row only (<see cref="PrunesKvSharedRows"/>):
        /// the family opts in, the model has the tail and the step holds all of it, it is a prompt step with more rows than
        /// sequences on the plain positions, and the head reads nothing but those rows (as <see cref="PrunesLastLayer"/>, and no
        /// capture inside the tail).</summary>
        private bool PrunesKvSharedTail(GraphStep step, GraphRequest request, int from, int to)
        {
            int tail = PrunesKvSharedRows && !KvSharedTailPruningDisabledForTests ? KvSharedTailStart : -1;
            return tail >= 0 && from <= tail && to == Config.NumLayers && step.Rows > step.Sequences && !step.IsDecode
                && step.PositionTable < 0 && request.PositionTable == null && !step.BlockRows
                && (request.LastRowLogits || request.LastRowHidden) && !request.AllRowLogits && !request.CaptureFinal
                && request.FollowDraft == DraftFollow.None && request.FollowDFlash == null
                && !Array.Exists(request.CaptureLayers, c => c >= tail);
        }

        /// <summary>
        /// The layer from which on a step over layers [<paramref name="from"/>, <paramref name="to"/>) that ends in the head runs
        /// for nothing, as nothing reads its stream; -1 where something does. A step that asks for no logits and no hidden rows
        /// (a prompt's 512-row ring steps and scheduler chunks before its last) runs for the caches it writes, and what writes none
        /// it leaves out whole: the KV-shared tail (<see cref="PrunesKvSharedRows"/>) and the last feed-forward, as llama.cpp's
        /// graphs run them over zero output rows. Gemma 4 E4B's 18-layer tail and its head had run over the last row of every
        /// 512-row step, and the 262,144 logits were read back and dropped: 7 of a step's 68 ms at 10K context on an A40. The last
        /// mixer is then left with the rows it writes to its cache, as an executor drops what nothing reads: routed experts, whose
        /// routes enter a ggml graph as an effect (<see cref="PlaceRoutesBeforeExperts"/>), had kept Qwen4-35B-A3B's last sparse
        /// attention and router in every 4,096-row step: 15 of its 1,150 ms on an M5 Pro at a prompt's start, 50 behind 60K tokens.
        /// <para>Exact: the caches a step writes do not depend on it. Not with a draft layer's follow (it reads the stream), with a
        /// drafter's targets or a capture past that point, or under the tests' taps.</para>
        /// </summary>
        private int UnreadStreamFrom(GraphRequest request, int from, int to)
        {
            if (request.ReadsStream || to != Config.NumLayers || to <= from || _productTaps != null || UnreadStreamPruningDisabledForTests)
                return -1;
            int tail = PrunesKvSharedRows ? KvSharedTailStart : -1, unread = tail > from ? tail : to;
            if (unread == to && (FeedForwardWritesState || CountsRoutes(to - 1))) return -1;
            if (request.FollowDFlash != null && Array.Exists(DFlashSettings.TargetLayerIds, t => t >= unread)) return -1;
            return Array.Exists(request.CaptureLayers, c => c >= unread) ? -1 : unread;
        }

        /// <summary>Tests: a step whose stream nothing reads emits every layer all the same.</summary>
        internal bool UnreadStreamPruningDisabledForTests { get; set; }

        /// <summary>Steps traced without the work past the last cache they write, as nothing read their stream (tests).</summary>
        internal int UnreadStreamSteps { get; private set; }

        /// <summary>Tests: every step runs the KV-shared tail over every row (<see cref="PrunesKvSharedRows"/> off).</summary>
        internal bool KvSharedTailPruningDisabledForTests { get; set; }

        /// <summary>Steps traced with their KV-shared tail over the sequences' last rows only (tests).</summary>
        internal int KvSharedTailPrunedSteps { get; private set; }

        /// <summary>Whether this step runs its last layer's feed-forward on each sequence's last row only
        /// (<see cref="PrunesLastLayerRows"/>): the family opts in, the step holds the last layer and more rows than sequences, and
        /// nothing reads another row of the stream that leaves it: not the head, a draft layer, a capture or a drafter's targets past
        /// the stack. The runtime's own experts take the step's rows, which only a prompt step's can be cut to
        /// (<see cref="GraphStep.PruneToLastRows"/>); a host's keep every row, since a few rows run as a decode step's there, which
        /// leaves out their low-ranked routes to experts the tier misses (<see cref="RouteTailSkip"/>).</summary>
        private bool PrunesLastLayer(GraphStep step, GraphRequest request, int from, int to)
        {
            int last = Config.NumLayers - 1;
            return PrunesLastLayerRows && !LastLayerPruningDisabledForTests && from <= last && to == Config.NumLayers && step.Rows > step.Sequences
                && (!_moeLayer[last] || PrunesExpertLastLayer
                    || !step.IsDecode && !step.BlockRows && !IsExpertLayerOffloaded(last) && !CountsRoutes(last))
                && (request.LastRowLogits || request.LastRowHidden) && !request.AllRowLogits && !request.CaptureFinal
                && request.FollowDraft == DraftFollow.None
                && !(request.FollowDFlash != null && Array.Exists(DFlashSettings.TargetLayerIds, t => t >= Config.NumLayers))
                && !Array.Exists(request.CaptureLayers, c => c >= Config.NumLayers);
        }

        /// <summary>Whether <paramref name="layer"/>'s routes are counted for a later load's tiers, which takes those of every row
        /// (<see cref="RecordRoutingForALaterTier"/>).</summary>
        private bool CountsRoutes(int layer) => _recordingDeviceRoutes && _moeLayer[layer];

        /// <summary>Tests: every step runs its last layer over every row (<see cref="PrunesLastLayerRows"/> off).</summary>
        internal bool LastLayerPruningDisabledForTests { get; set; }

        /// <summary>Steps traced with their last layer's feed-forward over the sequences' last rows only (tests).</summary>
        internal int LastLayerPrunedSteps { get; private set; }

        /// <summary>Each sequence's last row of the stream <paramref name="x"/> [<paramref name="width"/>, rows], in sequence
        /// order: [width, sequences].</summary>
        private protected static int EmitLastRows(GraphStep step, int x, int width)
        {
            int n = step.Sequences, rows = step.Rows;
            if (n == 1) return step.View2(x, width, 1, width * 4L, (rows - 1) * (long)width * 4);
            var last = new int[n];
            for (int s = 0; s < n; s++) last[s] = step.First[s] + step.Counts[s] - 1;
            return step.Op(GraphOp.GetRows, x, step.ConstantInputI32(last, n));
        }

        /// <summary>Tap the stream <paramref name="h"/> entering <paramref name="layer"/> (the stack's end at NumLayers) for
        /// the DFlash rings' follow where the drafter reads it; true when this tap completes the drafter's rows.</summary>
        private bool TapDFlashFollow(GraphStep step, int h, int layer, int[] targets, int[] taps, bool mixerInput = false)
        {
            if (taps == null) return false;
            bool tapped = false;
            int row = -1;
            for (int t = 0; t < targets.Length; t++)
            {
                if (taps[t] >= 0 || (layer < Config.NumLayers ? targets[t] != layer : targets[t] < Config.NumLayers)) continue;
                if (row < 0) row = mixerInput ? h : EmitCaptureRow(step, h, layer);
                taps[t] = row;
                tapped = true;
            }
            return tapped && Array.TrueForAll(taps, x => x >= 0);
        }

        /// <summary>Tests: the routes a step's MoE layers recorded (<see cref="EmitDeviceRoutes"/>) go to
        /// <see cref="DeviceRoutesForTests"/>, copied before the graph's outputs are written again.</summary>
        private void HandOverDeviceRoutes(CachedGraph graph, in StepOutputs outputs, int[] starts, int[] counts)
        {
            if (outputs.RouteOutputs == null || DeviceRoutesForTests is not { } sink) return;
            foreach ((int layer, int ids, int scores) in outputs.RouteOutputs)
                sink(new DeviceRoutes(layer, Array.ConvertAll(graph.Outputs[ids], v => (int)v), (float[])graph.Outputs[scores].Clone(),
                    (int[])starts.Clone(), (int[])counts.Clone()));
        }

        /// <summary>A profiling load's resident MoE layers: their recorded top-K ids go to the routing counters.</summary>
        private void CountDeviceRoutes(CachedGraph graph, in StepOutputs outputs)
        {
            if (outputs.Routes == null) return;
            foreach ((int output, int layer) in outputs.Routes)
                if (TryGetLayerExperts(layer, out var gate, out _, out _))
                    GgmlBasicOps.MoeRoutingCount(gate.Data, _numExperts, Array.ConvertAll(graph.Outputs[output], v => (int)v));
        }

        /// <summary>The head over the stream <paramref name="h"/> leaving the last layer: the captures past it, the final
        /// rows and the logits the request asks for. <paramref name="lastRowsOnly"/>: <paramref name="h"/> holds each sequence's
        /// last row only, in sequence order (<see cref="PrunesLastLayer"/>).</summary>
        private void EmitHead(GraphStep step, int h, GraphRequest request, ref StepOutputs outputs, int embedded = -1, bool lastRowsOnly = false)
        {
            int n = step.Sequences, rows = step.Rows, hiddenSize = Config.HiddenSize, width = StreamWidth;
            for (int c = 0; c < request.CaptureLayers.Length; c++)
                if (request.CaptureLayers[c] >= Config.NumLayers)
                    outputs.Captures[c] = EmitCaptureOutput(step, h, request, request.CaptureLayers[c]);
            int final = -1;
            if (request.FollowDraft != DraftFollow.None)
            {
                // The draft layer reads the rows the speculator's features are: the stream, or the final-normed rows.
                if (!DraftChainsStream) final = EmitStreamOutput(step, h);
                EmitDraftFollow(step, DraftChainsStream ? h : final, embedded, request);
            }
            if (!request.LastRowLogits && !request.AllRowLogits && !request.CaptureFinal && !request.LastRowHidden) return;

            if (final < 0) final = EmitStreamOutput(step, h);
            if (request.CaptureFinal)
                outputs.Final = DraftChainsStream ? step.Output(h, (long)width * rows) : step.Output(final, (long)hiddenSize * rows);
            string headName = _quantWeights.ContainsKey("output.weight") || _weights.ContainsKey("output.weight")
                ? "output.weight" : "token_embd.weight";
            if (request.AllRowLogits)
            {
                int logits = EmitLogits(step, step.MatMul(headName, final, rows), rows);
                outputs.Logits = request.GreedyIds
                    ? step.Output(step.Op(GraphOp.Cont, GreedyHead(step, logits, request)), rows)
                    : step.Output(EmitLogitTransform(step, logits), (long)Config.VocabSize * rows);
            }
            else if (request.LastRowLogits || request.LastRowHidden)
            {
                int selected;
                if (lastRowsOnly || (n == 1 && rows == 1)) selected = final;
                else if (n == 1) selected = step.View2(final, hiddenSize, 1, hiddenSize * 4L, (rows - 1) * hiddenSize * 4L);
                else
                {
                    var last = new int[n];
                    for (int s = 0; s < n; s++) last[s] = step.First[s] + step.Counts[s] - 1;
                    selected = step.Op(GraphOp.GetRows, final, step.ConstantInputI32(last, n));
                }
                if (request.LastRowHidden)
                    outputs.LastHiddenAt = 1 + step.Output(n == 1 && rows > 1 && !lastRowsOnly ? step.Op(GraphOp.Cont, selected) : selected,
                        (long)hiddenSize * n);
                // A step that wants only the rows (every sequence's next slot is made from its hidden row) runs no head.
                if (!request.LastRowLogits) return;
                int logits = EmitLogits(step, step.MatMul(headName, selected, n), n);
                if (!request.GreedyIds)
                {
                    outputs.Logits = step.Output(EmitLogitTransform(step, logits), (long)Config.VocabSize * n);
                    return;
                }
                outputs.Logits = step.Output(step.Op(GraphOp.Cont, GreedyHead(step, logits, request)), n);
                if (request.LogitRows is { } kept) outputs.RowLogitsAt = 1 + EmitRowLogits(step, logits, kept);
            }
        }

        /// <summary>Beside a greedy head over <paramref name="logits"/> [vocab, sequences], the logits of the sequences
        /// <paramref name="rows"/> as a logits head returns them (<see cref="EmitLogitTransform"/> of the same product), gathered
        /// on the device: a step whose other sequences draw greedily reads back these rows only. The rows go into the plan's
        /// signature, as they are a constant input that a recorded step replays as it was recorded.</summary>
        private int EmitRowLogits(GraphStep step, int logits, int[] rows)
        {
            step.Mix(rows.Length);
            foreach (int row in rows) step.Mix(row);
            int kept = step.Op(GraphOp.GetRows, logits, step.ConstantInputI32((int[])rows.Clone(), rows.Length));
            return step.Output(EmitLogitTransform(step, kept), (long)Config.VocabSize * rows.Length);
        }

        /// <summary>What a family applies to the head's logits [vocab, rows] before they are read or sampled: a final logit
        /// softcap (Inkling 2: 30 tanh(logits / 30)); <paramref name="rows"/> is the logits' columns. Default: nothing.</summary>
        protected virtual int EmitLogits(GraphStep step, int logits, int rows) => logits;

        /// <summary>The head's logit transform over <paramref name="logits"/> (<see cref="LogitScale"/>, then
        /// <see cref="FinalLogitSoftcap"/>): a scale, then a scale by 1/cap, tanh and a scale by cap, the nodes llama.cpp's graphs
        /// and the legacy Muse-Glimmer head emit. No nodes for a family without one. A greedy head (<see cref="GreedyHead"/>)
        /// takes the raw logits: the transform keeps their order.</summary>
        private protected int EmitLogitTransform(GraphStep step, int logits)
        {
            float scale = LogitScale, cap = FinalLogitSoftcap;
            if (scale > 0f && scale != 1f)
                logits = step.Op(GraphOp.Scale, stackalloc[] { logits }, default, stackalloc[] { scale });
            if (cap > 0f)
            {
                logits = step.Op(GraphOp.Scale, stackalloc[] { logits }, default, stackalloc[] { 1f / cap });
                logits = step.Op(GraphOp.Scale, stackalloc[] { step.Op(GraphOp.Tanh, logits) }, default, stackalloc[] { cap });
            }
            return logits;
        }

        /// <summary>A greedy head over <paramref name="logits"/> [vocab, rows] (<see cref="GraphCapabilities.GreedyIdOutputs"/>):
        /// TopK with Ip { 1, 1 }, over the request's suppression mask where it has one. The mask is a constant input, which a
        /// recorded step replays as it was recorded, so the plan's signature names it: a parked recording of one mask never
        /// serves a step of another.</summary>
        private int GreedyHead(GraphStep step, int logits, GraphRequest request)
        {
            if (request.Suppression is not { } suppression)
            {
                if (request.LogitRows == null && TryEmitUnmaskedGreedyHead(step, logits, out int screened))
                    return screened;
                return step.Op(GraphOp.TopK, stackalloc[] { logits }, stackalloc long[] { 1, 1 });
            }
            step.Mix(unchecked((long)suppression.Digest));
            return step.Op(GraphOp.TopK, stackalloc[] { logits, step.ConstantInputF32(suppression.Mask, Config.VocabSize) }, stackalloc long[] { 1, 1 });
        }

        protected virtual bool TryEmitUnmaskedGreedyHead(GraphStep step, int logits, out int ids)
        {
            ids = -1;
            return false;
        }

        /// <summary>What one per-rank step traces on a stage's tensor-parallel group: decoder layers [<see cref="From"/>,
        /// <see cref="To"/>) of <see cref="Stage"/>, then the head when <see cref="Head"/> (the last stage), else the stream
        /// (and the family's carry, <see cref="StageCarryWidth"/>) for the next stage. Tensor parallelism alone is stage 0's
        /// whole stack (<see cref="WholeStack"/>); a hybrid placement runs one span per whole-layer stage
        /// (<see cref="TryRunStagedGraphStep"/>).</summary>
        private readonly record struct RankedSpan(int Stage, int From, int To, bool Head);

        private RankedSpan WholeStack => new(0, 0, Config.NumLayers, true);

        /// <summary>
        /// One span of a step over a stage's tensor-parallel group, as each rank's program (see <see cref="TryRunRankedGraphStep"/>):
        /// a block's partial joins the rank's copy of the residual stream once <see cref="GraphOp.AllReduce"/> summed it, and the
        /// last stage's rank 0 runs the head. The ranks' nodes are emitted block by block, so every rank's reduce follows every
        /// rank's partial. A later stage starts from the stream (and carry) the previous stage handed over; a stage that is not
        /// the last hands its own on from rank 0, whose copy every rank shares after the last reduce. The last stage's ranks
        /// prune the rows the head does not read as one device does (<see cref="PlanRowPruning"/>), all of them alike.
        /// </summary>
        private StepOutputs EmitRankedStep(GraphStep[] steps, Tensor[] hidden, Tensor[] carry, GraphRequest request, RankedSpan span)
        {
            GraphStep lead = steps[0];
            int n = lead.Sequences, rows = lead.Rows, hiddenSize = Config.HiddenSize, width = StreamWidth, ranks = steps.Length;
            var outputs = new StepOutputs { Logits = -1, Final = -1, Hidden = -1 };
            var positions = new int[rows];
            for (int s = 0; s < n; s++)
                for (int i = 0; i < lead.Counts[s]; i++) positions[lead.First[s] + i] = lead.Starts[s] + i + lead.Slots[s].RopeDelta;
            var h = new int[ranks];
            for (int r = 0; r < ranks; r++)
            {
                steps[r].PromptChunks = request.PromptChunks;
                if (RoundsStep(request, steps[r].Counts)) steps[r].MarkPromptInt8Activations();
                steps[r].SetPositions(r == 0 ? positions : (int[])positions.Clone());   // each rank's own: an advance bumps it
                if (request.PositionTable != null)
                {
                    if (n != 1) throw new InvalidOperationException("A rotary position table drives one sequence's rows.");
                    steps[r].SetPositionTable(AxisMajorPositions(request.PositionTable, rows));
                }
                // The first stage widens the embedded rows into the residual stream; later stages receive it, and what the
                // family carries beside it (Gemma 4's per-layer embeddings).
                h[r] = span.From == 0
                    ? EmitStreamInput(steps[r], steps[r].HiddenInput(hidden[r], hiddenSize, rows))
                    : steps[r].HiddenInput(hidden[r], width, rows);
                if (span.From > 0 && StageCarryWidth > 0)
                    TakeStageCarry(steps[r], steps[r].HiddenInput(carry?[r] ?? throw new InvalidOperationException(
                        $"{Config.Architecture}: stage from layer {span.From} has no carry."), StageCarryWidth, rows));
                // What the previous stage handed on beside the stream (DeepSeek V4.1's KV-source rows): every rank keeps its
                // copy of the caches they go to.
                if (span.From > 0 && _rankedStageExtra != null) TakeStageExtra(steps[r], span.From, _rankedStageExtra);
            }
            // The ranks prune the rows the head does not read as one device does: one decision from rank 0's step, which every
            // rank applies, so their partials and the all-reduces that sum them keep one shape. The vocabulary-split head picks
            // each sequence's last row from the step's rows (EmitVocabSplitHead): the KV-shared tail's cut prunes the step's rows
            // with the stream (GraphStep.PruneToLastRows), the last layer's cut does for the runtime's own experts and does not
            // for a dense feed-forward, so that head runs the last layer's feed-forward over every row.
            bool vocabHead = _vocabHeadRows != null && request.LastRowLogits && !request.AllRowLogits;
            RowPruning pruning = PlanRowPruning(lead, request, span.From, span.To, span.Head, headReadsCutStream: !vocabHead);
            // A family's row replay (RowReplay) cuts every rank's rows alike inside its replay layer, as one device's: the same
            // plan on each rank (a whole-layer stage's from the staged runner, _stageReplay).
            if (!pruning.LastRowsOnly)
                for (int r = 0; r < ranks; r++) PlanRowReplay(steps[r], request, span.From, span.To, span.Head);
            // Every block's partial is summed over the stage's ranks; rank 0 captures.
            EmitBlocks(steps, h, request, new BlockWalk { From = span.From, To = span.To, SumsPartials = true, Pruning = pruning }, ref outputs);
            if (!span.Head)
            {
                // (A row replay may have cut the rows inside the span: the next stage takes the kept rows.)
                outputs.Hidden = lead.Output(h[0], (long)width * lead.Rows);
                if (StageCarryWidth > 0) outputs.CarryAt = lead.Output(EmitStageCarry(lead), (long)StageCarryWidth * lead.Rows) + 1;
                int extraNode = EmitStageExtra(lead, out long extraFloats);
                if (extraNode >= 0) outputs.ExtraAt = lead.Output(extraNode, extraFloats) + 1;
                return outputs;
            }
            if (vocabHead)
                EmitVocabSplitHead(steps, h, request, ref outputs);
            else
                EmitHead(lead, h[0], request, ref outputs, lastRowsOnly: pruning.LastRowsOnly);
            return outputs;
        }

        /// <summary><see cref="EmitHead"/> over the ranks: each rank normalizes its copy of the stream and scores its
        /// slice of the vocabulary for the sequences' last rows (<see cref="ShardHeadByVocab"/>).</summary>
        private void EmitVocabSplitHead(GraphStep[] steps, int[] h, GraphRequest request, ref StepOutputs outputs)
        {
            GraphStep lead = steps[0];
            int n = lead.Sequences, rows = lead.Rows, hiddenSize = Config.HiddenSize, width = StreamWidth;
            for (int c = 0; c < request.CaptureLayers.Length; c++)
                if (request.CaptureLayers[c] >= Config.NumLayers)
                    outputs.Captures[c] = EmitCaptureOutput(lead, h[0], request, request.CaptureLayers[c]);
            var last = new int[n];
            for (int s = 0; s < n; s++) last[s] = lead.First[s] + lead.Counts[s] - 1;
            outputs.RankLogits = new int[steps.Length];
            for (int r = 0; r < steps.Length; r++)
            {
                GraphStep step = steps[r];
                int final = EmitStreamOutput(step, h[r]);
                if (r == 0 && request.CaptureFinal)
                    outputs.Final = DraftChainsStream ? step.Output(h[0], (long)width * rows) : step.Output(final, (long)hiddenSize * rows);
                int selected = n == 1 && rows == 1 ? final
                    : n == 1 ? step.View2(final, hiddenSize, 1, hiddenSize * 4L, (rows - 1) * hiddenSize * 4L)
                    : step.Op(GraphOp.GetRows, final, step.ConstantInputI32((int[])last.Clone(), n));
                if (r == 0 && request.LastRowHidden)
                    outputs.LastHiddenAt = 1 + step.Output(n == 1 && rows > 1 ? step.Op(GraphOp.Cont, selected) : selected, (long)hiddenSize * n);
                // Over the n selected rows (not the step's rows: an exact float row product reshapes its input by them).
                outputs.RankLogits[r] = step.Output(EmitLogitTransform(step, step.MatMul(VocabHeadName, selected, n)), (long)_vocabHeadRows[r] * n);
            }
        }

        /// <summary>The ranks' vocabulary slices joined into [vocab, n] logits (a buffer of the model's, as a plan's
        /// outputs are: the caller copies what it keeps).</summary>
        private float[] JoinVocabSlices(int[] rankLogits, int n, Func<int, int, float[]> output)
        {
            int vocab = Config.VocabSize;
            long size = (long)vocab * n;
            // One buffer a sequence count up to JoinedLogitCounts, as a plan keeps its outputs (the counts a serving session's
            // batches move between; at most 36 vocabularies): one buffer resized whenever a step's count changed put n
            // vocabularies on the large-object heap at every such step. Wider steps share one buffer, as before.
            int key = n <= JoinedLogitCounts ? n : 0;
            if (!_vocabLogits.TryGetValue(key, out float[] joined) || joined.LongLength != size) _vocabLogits[key] = joined = new float[size];
            int offset = 0;
            for (int r = 0; r < rankLogits.Length; r++)
            {
                float[] part = output(r, rankLogits[r]);
                int rows = _vocabHeadRows[r];
                for (int s = 0; s < n; s++) Array.Copy(part, (long)s * rows, joined, (long)s * vocab + offset, rows);
                offset += rows;
            }
            return joined;
        }

        private readonly Dictionary<int, float[]> _vocabLogits = new();
        private const int JoinedLogitCounts = 8;

        /// <summary>A per-rank step's results from its ranks' outputs (<paramref name="output"/>: rank, output index): rank 0's
        /// but the vocabulary slices, which every rank scores.</summary>
        private GraphResult RankedResult(StepOutputs outputs, int sequences, Func<int, int, float[]> output) => new GraphResult
        {
            Logits = outputs.Logits >= 0 ? output(0, outputs.Logits)
                : outputs.RankLogits != null ? JoinVocabSlices(outputs.RankLogits, sequences, output) : null,
            Final = outputs.Final >= 0 ? output(0, outputs.Final) : null,
            Captures = outputs.Captures == null ? null : Array.ConvertAll(outputs.Captures, i => i >= 0 ? output(0, i) : null),
            LastHidden = outputs.LastHiddenAt > 0 ? output(0, outputs.LastHiddenAt - 1) : null,
            Hidden = outputs.Hidden >= 0 ? output(0, outputs.Hidden) : null,
            Carry = outputs.CarryAt > 0 ? output(0, outputs.CarryAt - 1) : null,
            Extra = outputs.ExtraAt > 0 ? output(0, outputs.ExtraAt - 1) : null,
        };

        /// <summary>The replay shape of a span: a whole-layer stage's steps are kinds of their own.</summary>
        private string RankedShape(GraphRequest request, RankedSpan span)
            => _mesh.Stages > 1 ? $"{request.Shape}|stage{span.Stage}" : request.Shape;

        /// <summary>How a stage's ranks compile and run their plans of a step: a compiling executor's (GGML: one executor
        /// compiles for every rank's device and runs the plans together) or the tensor executors' (direct CUDA, and the managed
        /// executor of a simulated group: each rank's own executor compiles its plan, and the plans run in lockstep from one
        /// all-reduce to the next, <see cref="TensorGraphExecutor.RunRanked"/>; or, a step that does not advance, each rank's
        /// stream runs its ops as the ranks' trace emits them, <see cref="TryRunRankedStreamedStep"/>).</summary>
        internal sealed class RankRunner
        {
            private readonly IRankedGraphExecutor _compiled;
            private readonly IGraphExecutor[] _ranks;
            private readonly IAllocator[] _allocators;
            private readonly int _firstDevice;
            private readonly StandardDecoderModel _model;

            public RankRunner(StandardDecoderModel model, int stage)
            {
                _model = model;
                int ranks = model._mesh.TensorParallel;
                _firstDevice = model._mesh.GlobalDevice(stage, 0);
                _ranks = new IGraphExecutor[ranks];
                _allocators = new IAllocator[ranks];
                for (int r = 0; r < ranks; r++) _ranks[r] = model.ExecutorFor(_allocators[r] = model._mesh.Allocator(stage, r));
                _compiled = _ranks[0] as IRankedGraphExecutor;
                if (_compiled == null && !Array.TrueForAll(_ranks, x => x is TensorGraphExecutor))
                    throw new NotSupportedException($"{_ranks[0]?.GetType().Name ?? "no executor"} runs no per-rank graphs");
            }

            public GraphCapabilities Capabilities => _ranks[0].Capabilities;

            /// <summary>One executor compiles every rank's plan (GGML), where each tensor executor runs its own rank.</summary>
            public bool Compiles => _compiled != null;

            /// <summary>Rank <paramref name="rank"/>'s streaming executor (the tensor executors).</summary>
            public IStreamingGraphExecutor Stream(int rank) => (IStreamingGraphExecutor)_ranks[rank];
            public IGraphPlan Compile(GraphProgram program, int rank)
                => _compiled != null ? _compiled.CompileForRank(program, _firstDevice + rank) : _ranks[rank].Compile(program);

            /// <summary>The ranks' plans run together, counted in the census as ranked runs, with what each rank's executor ran
            /// where it says (the tensor executors; GGML's compiled runs are not observed).</summary>
            public bool Run(IGraphPlan[] plans, GraphRunInputs[] inputs, bool exactSums, out string error)
            {
                long[] before = _compiled != null && _model.IsGgmlBackend ? GgmlBasicOps.TensorParallelExchangeCensus() : null;
                // (A node of multi-node tensor parallelism: each partial, summed over this node's ranks, is summed over the nodes.)
                bool ran = _compiled != null ? _compiled.RunRanked(plans, inputs, exactSums, _model.CrossNodeReducer, out error)
                    : TensorGraphExecutor.RunRanked(plans, inputs, out error);
                _model.Census.RankedRuns += plans.Length;
                if (before != null && GgmlBasicOps.TensorParallelExchangeCensus() is { } after)
                {
                    StepCensus c = _model.Census;
                    c.RankExchanges += after[0] - before[0];
                    c.RankExchangeBytes += after[1] - before[1];
                    c.RankExchangeNs += after[2] - before[2];
                    c.RankHostSums += after[3] - before[3];
                    c.RankHostDownNs += after[4] - before[4];
                    c.RankHostSumNs += after[5] - before[5];
                    c.RankHostUpNs += after[6] - before[6];
                }
                if (_compiled == null)
                    foreach (IGraphExecutor rank in _ranks) _model.CountPaths(rank);
                return ran;
            }

            /// <summary>Every rank's executor can record a decode step (the tensor executors of direct CUDA).</summary>
            private IDecodeCaptureExecutor[] Recorders()
            {
                if (_compiled != null || _ranks.Length < 2) return null;
                var recorders = new IDecodeCaptureExecutor[_ranks.Length];
                for (int r = 0; r < _ranks.Length; r++)
                    if ((recorders[r] = _ranks[r] as IDecodeCaptureExecutor) == null) return null;
                return recorders;
            }

            /// <summary>A recording of a kept decode step over every rank, launched as one (null where the ranks cannot).</summary>
            public IRankedDecodeCapture OpenRecording() => Recorders() is { } recorders ? recorders[0].OpenRankedDecodeCapture(recorders) : null;

            /// <summary>Whether the ranks record decode steps at all, and how many sequences one recording may batch.</summary>
            public int MaxRecordedSequences
            {
                get
                {
                    if (Recorders() is not { } recorders) return 0;
                    int most = int.MaxValue;
                    foreach (IDecodeCaptureExecutor x in recorders) most = Math.Min(most, x.MaxRecordedSequences);
                    return most;
                }
            }

            /// <summary>Every rank's device keeps room for another recording.</summary>
            public bool HasRoomToRecord() => Recorders() is { } recorders && Array.TrueForAll(recorders, x => x.HasRoomToRecord());

            /// <summary>Rank <paramref name="rank"/>'s allocator (which of a slot's tensors are that rank's).</summary>
            public IAllocator Allocator(int rank) => _allocators[rank];
        }

        /// <summary>The runner of each whole-layer stage's ranks (<see cref="RankRunner"/>), made on first use.</summary>
        private readonly Dictionary<int, RankRunner> _rankRunners = new();

        /// <summary>
        /// A span of a step over a stage's tensor-parallel group as per-rank graphs (<see cref="_rankGraphs"/>): every rank's
        /// program is traced block by block across the ranks. On GGML the ranks' plans are compiled and run together, pausing at
        /// each <see cref="GraphOp.AllReduce"/> while the stage's devices sum the partial; decode kinds replay (a later step
        /// re-traces only to find the plans by the ranks' signatures) and a decode step one position on advances the stage's
        /// kept step without a trace (<see cref="TryRunRankedCompiledStep"/>). The tensor executors take that path for a step
        /// that advances, and stream every other step: each rank's ops run as the trace emits them, so the host traces while the
        /// devices work (a compiled step traces first and runs after: direct CUDA's prompt chunks ran 5 % slower, and decode
        /// steps of a family whose steps do not advance, Mistral-Small-24B's, 5 % slower).
        /// </summary>
        private bool TryRunRankedGraphStep(Tensor hidden, Tensor carry, Slot[] slots, int[] first, int[] counts, int[] starts,
            GraphRequest request, RankedSpan span, out GraphResult result)
        {
            if (!_rankRunners.TryGetValue(span.Stage, out RankRunner runner))
                _rankRunners[span.Stage] = runner = new RankRunner(this, span.Stage);
            if (GraphAllocationFailureForTests?.Invoke(counts, request.RecurrentSnapshots) == true)
                throw new InvalidOperationException($"{Config.Architecture} graph step failed: graph builder: failed to allocate the graph's compute memory. (injected)");
            bool ran = true;
            try
            {
                if (runner.Compiles || CompiledRankedStepsForTests || RankedStepAdvances(runner, counts, request))
                    return TryRunRankedCompiledStep(runner, hidden, carry, slots, first, counts, starts, request, span, out result);
                return TryRunRankedStreamedStep(runner, hidden, carry, slots, first, counts, starts, request, span, out result);
            }
            catch (Exception ex)
            {
                ran = RanInPart(ex, slots, keepsStates: request.RecurrentSnapshots);
                throw;
            }
            finally
            {
                if (ran) NoteRowsWritten(slots, starts, counts);
            }
        }

        /// <summary>Tests: the tensor executors run every ranked step as compiled plans in lockstep (the managed executor's
        /// plans do not replay, so its steps would all stream).</summary>
        internal bool CompiledRankedStepsForTests { get; set; }

        /// <summary>Whether a ranked step may run as its kept step advanced one position (TryAdvanceDecode's rule): a decode
        /// step of a family whose decode steps advance, on an executor whose plans replay.</summary>
        private bool RankedStepAdvances(RankRunner runner, int[] counts, GraphRequest request)
            => runner.Capabilities.Replays && DecodeStepsAdvance && !DecodeAdvanceDisabled && StepAdapter == null
               && request.PositionTable == null && !request.RecurrentSnapshots && counts.Length > 0 && Array.TrueForAll(counts, c => c == 1);

        /// <summary>Each kind's programs of the ranks (recorded once, before the kind's first step streams), whose readers
        /// let each rank's stream free its tensors.</summary>
        private readonly Dictionary<string, GraphProgram[]> _rankTemplates = new();

        /// <summary>
        /// A span of a step over a stage's tensor-parallel group on the tensor executors' streams: every rank's program is
        /// traced on one thread, block by block across the ranks, into its executor's stream, so the ops run as they are
        /// emitted and the devices work at once; a block's all-reduce runs when the last rank hands its partial in. A kind that
        /// has not run records the ranks' programs first (nothing runs), for the streams to free tensors by.
        /// </summary>
        private bool TryRunRankedStreamedStep(RankRunner runner, Tensor hidden, Tensor carry, Slot[] slots, int[] first, int[] counts,
            int[] starts, GraphRequest request, RankedSpan span, out GraphResult result)
        {
            result = null;
            int ranks = _mesh.TensorParallel, rows = (int)hidden.Sizes[0];
            string kind = $"{span}|{rows}|{slots.Length}|{request.RecurrentSnapshots}|{string.Join(",", counts)}|{request.Shape}|" +
                          $"{request.LastRowLogits}|{request.AllRowLogits}|{request.CaptureFinal}|{string.Join(",", request.CaptureLayers)}|" +
                          $"{request.PositionTable != null}|{EmissionVariant(counts, starts)}" + RingWrapVariant(counts, starts) +
                          RowReplayVariant(slots, counts, starts) + (CarriesMedia(rows, slots.Length) ? "|media" : "") +
                          // What else the steps' row pruning reads (PlanRowPruning): a kind's template frees what its steps emit.
                          $"|{request.LastRowHidden}|{KvSharedTailPruningDisabledForTests}|{LastLayerPruningDisabledForTests}";
            Tensor[] inputs = RankInputs(hidden, span.Stage), carries = carry == null ? null : RankInputs(carry, span.Stage);
            var steps = new GraphStep[ranks];
            var streams = new IGraphStream[ranks];
            var masks = new RankedStepMasks(_stepMasks);
            try
            {
                GraphProgram[] templates = null;
                if (_rankedStageExtra != null || !_rankTemplates.TryGetValue(kind, out templates))
                {
                    var recorded = new GraphStep[ranks];
                    try
                    {
                        for (int r = 0; r < ranks; r++)
                            recorded[r] = new GraphStep(this, rows, slots, first, counts, starts, false, request.RecurrentSnapshots, record: true) { Rank = r };
                        EmitRankedStep(recorded, inputs, carries, request, span);
                        templates = Array.ConvertAll(recorded, step => step.Record());
                    }
                    finally
                    {
                        foreach (GraphStep step in recorded) step?.Dispose();
                    }
                    // A stage extra shapes what the ranks emit by its contents (DeepSeek V4.1's mirrored rows by source and
                    // sequence), which the kind does not name: such a step's templates are its own.
                    if (_rankedStageExtra == null) _rankTemplates[kind] = templates;
                }
                for (int r = 0; r < ranks; r++)
                {
                    streams[r] = runner.Stream(r).OpenStream(templates[r]);
                    steps[r] = new GraphStep(this, rows, slots, first, counts, starts, false, request.RecurrentSnapshots, record: false)
                        { Rank = r, Sink = streams[r] };
                }
                ShareChunkMasks(steps, masks);
                StepOutputs outputs = default;
                bool ok = streams[0].Execute(() =>
                {
                    outputs = EmitRankedStep(steps, inputs, carries, request, span);
                    bool all = true;
                    for (int r = 0; r < ranks; r++) all &= steps[r].Run(streams[r]);
                    return all;
                });
                if (!ok)
                {
                    string error = Array.Find(streams, st => st.LastError != null)?.LastError;
                    throw new InvalidOperationException($"{Config.Architecture} tensor-parallel graph step failed: {error}");
                }
                GraphRuns++;
                foreach (Slot slot in slots) slot.DeviceDirty = true;
                result = RankedResult(outputs, slots.Length, (r, o) => ((IGraphPlan)streams[r]).Outputs[o]);
                return true;
            }
            finally
            {
                foreach (GraphStep step in steps) step?.Dispose();
                foreach (IGraphStream stream in streams) stream?.Dispose();
                masks.Release();
                DisposeRankInputs(inputs, hidden);
                DisposeRankInputs(carries, carry);
            }
        }

        /// <summary>Whether every tensor-parallel partial must be summed exactly in F32, prompt chunks' too (a fast transport may
        /// carry wide sums in BF16). Default: decode and verify steps only.</summary>
        protected virtual bool ExactTensorParallelSums => false;

        /// <summary>Allow block-scaled FP4 activation kernels in wide single-token decode batches.</summary>
        protected virtual bool UseNativeFp4BatchedDecode => false;

        /// <summary>
        /// The ranked decode kinds a mesh keeps for replay: <see cref="GraphCacheEntries"/> a whole-layer stage, divided by the
        /// tensor-parallel ranks (D60, coordinator 2026-12-15), so a tensor-parallel mesh keeps as many graphs as a layer split of
        /// as many devices. Every cached kind is a full-depth graph on each rank, run as one ggml-cuda run a segment between its
        /// exchanges, and ggml-cuda keeps a record and a CUDA graph instance for every run: GLM-5.3 Flash --tp 4 serving on
        /// glm-b held 80-104 rank graphs (~0.5 GiB of contexts), 2,200-3,300 CUDA graph instances and 2.1-2.8 GiB of malloc'd
        /// memory in use, against 32 stage graphs, 41-59 instances and 0.8 GiB at --layer-split 4. One device and layer splits
        /// keep <see cref="GraphCacheEntries"/> a stage.
        /// </summary>
        private int RankGraphCacheEntries => RankGraphCacheEntriesForTests
            ?? (_mesh.TensorParallel > 1 ? Math.Max(1, GraphCacheEntries * _mesh.Stages / _mesh.TensorParallel) : GraphCacheEntries * _mesh.Stages);

        /// <summary>Tests: another budget for <see cref="RankGraphCacheEntries"/> (null: the mesh's).</summary>
        internal int? RankGraphCacheEntriesForTests { get; set; }

        /// <summary>Tests: the mesh's budget and the ranked kinds kept now.</summary>
        internal int RankGraphCacheBudgetForTests => RankGraphCacheEntries;
        internal int RankGraphCacheCountForTests => _rankGraphCache.Count;

        /// <summary>Compiled per-rank plans by the ranks' combined signature (decode kinds replay), most recent first.</summary>
        private readonly Dictionary<(ulong, ulong), CachedGraph[]> _rankGraphCache = new();
        private readonly LinkedList<(ulong, ulong)> _rankGraphLru = new();

        /// <summary>A stage's last per-rank decode step, kept to run again one position on (<see cref="DecodeReplay"/>'s ranked form).</summary>
        private sealed class RankedReplay
        {
            public GraphStep[] Steps;
            public CachedGraph[] Plans;
            public (ulong, ulong) Signature;
            public StepOutputs Outputs;
            public Slot[] Slots;
            public Tensor[][][] K, V;
            public RecurrentState[][][] Recurrent;
            public int[] Capacity, RopeDelta, Starts;
            public string Shape;
            public long Epoch;
            public long Stamp;

            /// <summary>The step recorded over every rank (direct CUDA), its kept outputs a rank, and how its recording went
            /// (<see cref="TryRunRankedRecorded"/>).</summary>
            public IRankedDecodeCapture Capture;
            public Tensor[][] CaptureOutputs;
            public bool CaptureFailed;
            public int Advances;

            public void DisposeCapture()
            {
                if (CaptureOutputs != null)
                    foreach (Tensor[] rank in CaptureOutputs)
                        if (rank != null) foreach (Tensor t in rank) t?.Dispose();
                CaptureOutputs = null;
                Capture?.Dispose();
                Capture = null;
            }
        }

        /// <summary>The kept per-rank decode step of each whole-layer stage (one without stages: stage 0's).</summary>
        private readonly Dictionary<int, RankedReplay> _rankedReplays = new();

        private void KeepRankedReplay(int stage, GraphStep[] steps, CachedGraph[] plans, StepOutputs outputs, Slot[] slots, int[] starts, string shape)
        {
            DropRankedReplay(stage);
            foreach (GraphStep step in steps) step.OwnPositions();   // each rank's step moves its own positions on
            int n = slots.Length;
            var r = new RankedReplay
            {
                Steps = (GraphStep[])steps.Clone(), Plans = plans, Signature = RankedSignature(steps), Outputs = outputs,
                Slots = (Slot[])slots.Clone(), K = new Tensor[n][][], V = new Tensor[n][][], Recurrent = new RecurrentState[n][][], Capacity = new int[n],
                RopeDelta = new int[n], Starts = (int[])starts.Clone(), Shape = shape, Epoch = _graphEpoch,
            };
            for (int s = 0; s < n; s++)
            {
                r.K[s] = slots[s].K;
                r.V[s] = slots[s].V;
                r.Recurrent[s] = slots[s].Recurrent;
                r.Capacity[s] = slots[s].Capacity;
                r.RopeDelta[s] = slots[s].RopeDelta;
            }
            r.Stamp = BindingStamp(r.Recurrent);
            _rankedReplays[stage] = r;
        }

        private void DropRankedReplay(int stage)
        {
            if (!_rankedReplays.Remove(stage, out RankedReplay replay)) return;
            replay.DisposeCapture();
            foreach (GraphStep step in replay.Steps) step?.Dispose();
        }

        private void DropRankedReplays()
        {
            foreach (int stage in new List<int>(_rankedReplays.Keys)) DropRankedReplay(stage);
        }

        /// <summary>The stage's kept per-rank decode step advanced one position with <paramref name="inputs"/> as each rank's
        /// rows (and the stage's carry): the same slots (caches, states, capacity), every sequence one position on, the same
        /// shape, no graph dropped since, and every rank's masks still inside their window (the ranks' steps agree on that, so
        /// all advance or none).</summary>
        private bool TryAdvanceRanked(int stage, Slot[] slots, int[] starts, string shape, Tensor[][] inputs, out CachedGraph[] plans,
            out StepOutputs outputs)
        {
            plans = null;
            outputs = default;
            if (!_rankedReplays.TryGetValue(stage, out RankedReplay r)) return RefuseAdvance("no kept step");
            if (r.Epoch != _graphEpoch || r.Shape != shape || r.Slots.Length != slots.Length)
                return RefuseAdvance(r.Epoch != _graphEpoch ? "graphs were dropped" : r.Shape != shape ? "another shape" : "other sequences");
            if (r.Stamp != BindingStamp(r.Recurrent)) return RefuseAdvance("a recurrent state was rebound");
            // What the kept plans bind: the same caches and states (each step may hand them in another slot object, as the
            // primary cache's is made a step), the same capacity and rotary offset, every sequence one position on. A check of
            // the slot objects themselves had refused every direct-CUDA tensor-parallel decode step: each one re-traced.
            for (int s = 0; s < slots.Length; s++)
            {
                Slot slot = slots[s];
                if (!ReferenceEquals(slot.K, r.K[s]) || !ReferenceEquals(slot.V, r.V[s]) || !ReferenceEquals(slot.Recurrent, r.Recurrent[s])
                    || slot.Capacity != r.Capacity[s] || slot.RopeDelta != r.RopeDelta[s] || starts[s] != r.Starts[s] + 1)
                    return RefuseAdvance(starts[s] != r.Starts[s] + 1 ? $"start {starts[s]} after {r.Starts[s]}" : "other caches or states");
            }
            Array.Copy(slots, r.Slots, slots.Length);
            if (!_rankGraphCache.TryGetValue(r.Signature, out CachedGraph[] cached) || !ReferenceEquals(cached, r.Plans)
                || !r.Steps[0].TryAdvance(inputs[0]))
            {
                RefuseAdvance(cached == null ? "its plans left the cache" : !ReferenceEquals(cached, r.Plans) ? "other plans under its signature"
                    : "its inputs cannot move on");
                DropRankedReplay(stage);
                return false;
            }
            for (int rank = 1; rank < r.Steps.Length; rank++)
                if (!r.Steps[rank].TryAdvance(inputs[rank]))
                    throw new InvalidOperationException($"{Config.Architecture}: tensor-parallel rank {rank} could not advance where rank 0 did.");
            Array.Copy(starts, r.Starts, starts.Length);
            _rankGraphLru.Remove(r.Signature);
            _rankGraphLru.AddFirst(r.Signature);
            plans = cached;
            outputs = r.Outputs;
            return true;
        }

        /// <summary>
        /// Run a stage's kept tensor-parallel decode step, advanced one position, as one recording over every rank's device
        /// (<see cref="IRankedDecodeCapture"/>, direct CUDA): its first advance records it and every later one replays it with
        /// this position's inputs, lengths and write rows. Unrecorded, the host launched every rank's kernels in turn each token
        /// (Qwen3.8 Flash Next under --tp 2: 27.6 tok/s, against 96.2 over two recorded whole-layer stages). False runs the
        /// ranks' plans as usual; a recording that fails is tried once more on the next advance, then not again.
        /// </summary>
        private bool TryRunRankedRecorded(RankRunner runner, int stage, CachedGraph[] plans, Slot[] slots, int[] starts)
        {
            RankedReplay r = _rankedReplays[stage];
            GraphStep[] steps = r.Steps;
            if (r.CaptureFailed || DecodeCaptureDisabled || slots.Length > runner.MaxRecordedSequences
                || (_expertHosts != null && !runner.Capabilities.RecordsHostExperts))
                return Skip(r.CaptureFailed ? "its recording failed" : DecodeCaptureDisabled ? "recording is off"
                    : slots.Length > runner.MaxRecordedSequences ? $"{slots.Length} sequences, the ranks record {runner.MaxRecordedSequences}"
                    : "host experts read their routes mid-step");
            var keeps = new IGraphTensorOutputs[plans.Length];
            for (int k = 0; k < plans.Length; k++)
                if ((keeps[k] = plans[k].Plan as IGraphTensorOutputs) == null) return Skip($"rank {k}'s plan keeps no outputs");
            foreach (GraphStep step in steps)
                if (step.AttentionFloor > 0 || AnyFloor(step.AttentionFloors)) return Skip("an attention floor");
            if (Array.Exists(steps, step => step.SlidingFloorInWindow))
            {
                NoteSlidingWindowUnrecorded();
                return Skip("a sliding window's floor moves");
            }
            if (r.Capture == null)
            {
                r.Advances++;
                if (!runner.HasRoomToRecord())
                {
                    r.Advances = 0;
                    return Skip("no room on a rank's device");
                }
                r.Capture = runner.OpenRecording();
                if (r.Capture == null)
                {
                    r.CaptureFailed = true;
                    return Skip("the ranks' executors cannot record together");
                }
            }
            int n = slots.Length, ranks = steps.Length;
            Span<int> writeRows = stackalloc int[n], attends = stackalloc int[n];
            for (int s = 0; s < n; s++)
            {
                writeRows[s] = starts[s];
                attends[s] = starts[s] + steps[0].Counts[s];
            }
            int bound = 0;
            try
            {
                for (; bound < ranks; bound++)
                    if (!steps[bound].BindStable(r.Capture.Rank(bound)))
                    {
                        r.DisposeCapture();
                        r.CaptureFailed = true;
                        return Skip($"rank {bound}'s inputs cannot be rebound");
                    }
                if (!r.Capture.Captured)
                {
                    // Each rank names its sequences by its own caches and states, and writes those in place.
                    var sequences = new IReadOnlyList<IReadOnlyList<Tensor>>[ranks];
                    var written = new IReadOnlyList<Tensor>[ranks];
                    for (int k = 0; k < ranks; k++)
                    {
                        IAllocator alloc = runner.Allocator(k);
                        var own = new IReadOnlyList<Tensor>[n];
                        var all = new List<Tensor>();
                        for (int s = 0; s < n; s++)
                        {
                            List<Tensor> mine = WrittenTensors(slots[s]).FindAll(t => ReferenceEquals(t.Storage.Allocator, alloc));
                            own[s] = mine;
                            all.AddRange(mine);
                        }
                        sequences[k] = own;
                        written[k] = all;
                    }
                    foreach (IGraphTensorOutputs keep in keeps) keep.KeepTensors = true;
                    IGraphPlan[] ranPlans = Array.ConvertAll(plans, p => p.Plan);
                    GraphRunInputs[] inputs = Array.ConvertAll(steps, step => step.RunInputs());
                    bool recorded = r.Capture.CaptureAndLaunch(() => runner.Run(ranPlans, inputs, true, out _), attends, writeRows,
                        sequences, written);
                    if (!recorded)
                    {
                        foreach (IGraphTensorOutputs keep in keeps) keep.KeepTensors = false;
                        string why = r.Capture.Refusal ?? "the recording failed";
                        r.DisposeCapture();
                        r.CaptureFailed = r.Advances > 1;
                        return Skip(why);
                    }
                    DecodeRecordings++;
                    r.CaptureOutputs = new Tensor[ranks][];
                    for (int k = 0; k < ranks; k++)
                    {
                        r.CaptureOutputs[k] = new Tensor[plans[k].Outputs.Length];
                        for (int o = 0; o < r.CaptureOutputs[k].Length; o++) r.CaptureOutputs[k][o] = keeps[k].TakeOutput(o);
                        keeps[k].KeepTensors = false;
                    }
                }
                else
                {
                    if (!r.Capture.TryLaunch(attends, writeRows))
                    {
                        // Out of device memory: this step runs as usual and the stage's recording is not made again.
                        r.DisposeCapture();
                        r.CaptureFailed = true;
                        return Skip("a replay found no device memory");
                    }
                    for (int k = 0; k < ranks; k++) r.Capture.Rank(k).MarkWritten(r.CaptureOutputs[k]);
                    RecordedDecodeReplays++;
                }
                for (int k = 0; k < ranks; k++)
                    for (int o = 0; o < r.CaptureOutputs[k].Length; o++)
                        ReadRecordedOutput(r.CaptureOutputs[k][o], plans[k].Outputs[o]);
                return true;
            }
            finally
            {
                for (int k = 0; k < bound; k++) steps[k].UnbindStable();
            }
        }

        /// <summary>Why the last ranked decode step did not advance its stage's kept step (tests report it), or null.</summary>
        internal string RankedAdvanceRefused { get; private set; }

        private bool RefuseAdvance(string reason)
        {
            RankedAdvanceRefused = reason;
            return false;
        }

        /// <summary>Why the last kept ranked decode step ran unrecorded (tests report it), or null.</summary>
        internal string RankedRecordingSkipped { get; private set; }

        private bool Skip(string reason)
        {
            RankedRecordingSkipped = reason;
            return false;
        }

        /// <summary>A recorded step's kept output <paramref name="t"/> read into the plan's output array.</summary>
        private static void ReadRecordedOutput(Tensor t, float[] into)
        {
            if (t.ElementType == DType.Int32)
            {
                int count = (int)Math.Min(into.LongLength, t.ElementCount());
                int[] ints = t.GetElementsAsInt(count);
                for (int i = 0; i < count; i++) into[i] = ints[i];
            }
            else if (t.ElementCount() == into.LongLength) t.CopyToArray(into);
            else Array.Copy(t.GetElementsAsFloat((int)Math.Min(into.LongLength, t.ElementCount())), into, (int)Math.Min(into.LongLength, t.ElementCount()));
        }

        private void ClearRankGraphCache()
        {
            DropRankedReplays();
            foreach (CachedGraph[] plans in _rankGraphCache.Values)
                foreach (CachedGraph plan in plans) plan.Dispose();
            _rankGraphCache.Clear();
            _rankGraphLru.Clear();
        }

        private static (ulong, ulong) RankedSignature(GraphStep[] steps)
        {
            ulong a = 0xcbf29ce484222325UL, b = (ulong)steps.Length;
            foreach (GraphStep step in steps)
            {
                (ulong x, ulong y) = step.Signature;
                a = (a ^ x) * 0x100000001b3UL;
                b = (b ^ y) * 0x9e3779b97f4a7c15UL + 1;
            }
            return (a, b);
        }

        private bool TryRunRankedCompiledStep(RankRunner runner, Tensor hidden, Tensor carry, Slot[] slots, int[] first,
            int[] counts, int[] starts, GraphRequest request, RankedSpan span, out GraphResult result)
        {
            result = null;
            int ranks = _mesh.TensorParallel, rows = (int)hidden.Sizes[0];
            string shape = RankedShape(request, span);
            bool replayable = runner.Capabilities.Replays;
            foreach (int c in counts) replayable &= c <= SmallChunkRows;
            // A decode step one position on from the last runs as it advanced, without a trace (TryAdvanceDecode's rule).
            bool advance = replayable && DecodeStepsAdvance && !DecodeAdvanceDisabled && StepAdapter == null && request.PositionTable == null
                && !request.RecurrentSnapshots && Array.TrueForAll(counts, c => c == 1) && !CarriesMedia(rows, slots.Length);
            if (!advance && Array.TrueForAll(counts, c => c == 1))
                RefuseAdvance(!replayable ? "the plans do not replay" : !DecodeStepsAdvance ? "the family's steps do not advance"
                    : request.PositionTable != null ? "a position table" : request.RecurrentSnapshots ? "recurrent snapshots" : "advancing is off");
            Tensor[] inputs = RankInputs(hidden, span.Stage), carries = carry == null ? null : RankInputs(carry, span.Stage);
            var steps = new GraphStep[ranks];
            var masks = new RankedStepMasks(_stepMasks);
            CachedGraph[] plans = null;
            bool owned = false, replayed = false;
            StepOutputs outputs = default;
            try
            {
                // Each rank advances its step's inputs in emission order: the stream rows, then the carry.
                var advanced = new Tensor[ranks][];
                for (int r = 0; r < ranks; r++) advanced[r] = carries == null ? new[] { inputs[r] } : new[] { inputs[r], carries[r] };
                if (advance && TryAdvanceRanked(span.Stage, slots, starts, shape, advanced, out plans, out outputs))
                {
                    Array.Copy(_rankedReplays[span.Stage].Steps, steps, ranks);
                    replayed = true;
                    DecodeAdvances++;
                    GraphReplays++;
                }
                else if (replayable && _rankGraphCache.Count > 0)
                {
                    for (int r = 0; r < ranks; r++)
                        steps[r] = new GraphStep(this, rows, slots, first, counts, starts, replayable, request.RecurrentSnapshots, record: false) { Rank = r };
                    ShareChunkMasks(steps, masks);
                    outputs = EmitRankedStep(steps, inputs, carries, request, span);
                    var key = RankedSignature(steps);
                    if (_rankGraphCache.TryGetValue(key, out plans))
                    {
                        _rankGraphLru.Remove(key);
                        _rankGraphLru.AddFirst(key);
                        for (int r = 0; r < ranks; r++) steps[r].AdoptReads(plans[r]);
                        GraphReplays++;
                    }
                    else
                    {
                        foreach (GraphStep step in steps) step.Dispose();
                        Array.Clear(steps);
                    }
                }
                if (plans == null)
                {
                    for (int r = 0; r < ranks; r++)
                        steps[r] = new GraphStep(this, rows, slots, first, counts, starts, replayable, request.RecurrentSnapshots, record: true) { Rank = r };
                    ShareChunkMasks(steps, masks);
                    outputs = EmitRankedStep(steps, inputs, carries, request, span);
                    plans = new CachedGraph[ranks];
                    try
                    {
                        for (int r = 0; r < ranks; r++)
                            plans[r] = steps[r].BuildForRank(runner, r, replayable);
                    }
                    catch
                    {
                        foreach (CachedGraph plan in plans) plan?.Dispose();
                        throw;
                    }
                    if (replayable)
                    {
                        var key = RankedSignature(steps);
                        _rankGraphCache[key] = plans;
                        _rankGraphLru.AddFirst(key);
                        while (_rankGraphLru.Count > RankGraphCacheEntries)
                        {
                            var evict = _rankGraphLru.Last.Value;
                            _rankGraphLru.RemoveLast();
                            if (_rankGraphCache.Remove(evict, out CachedGraph[] old))
                                foreach (CachedGraph plan in old) plan.Dispose();
                        }
                    }
                    else
                    {
                        owned = true;
                    }
                }
                // Decode and verify partials are summed exactly; a prompt chunk's take the fast transport (as Qwen35Model's
                // tensor-parallel graphs do), unless the family needs exact sums throughout.
                bool exact = ExactTensorParallelSums || replayable;
                string error = null;
                if (!(replayed && TryRunRankedRecorded(runner, span.Stage, plans, slots, starts))
                    && !runner.Run(Array.ConvertAll(plans, p => p.Plan), Array.ConvertAll(steps, step => step.RunInputs()), exact, out error))
                {
                    if (replayed) DropRankedReplay(span.Stage);
                    throw new InvalidOperationException($"{Config.Architecture} tensor-parallel graph step failed: {error}");
                }
                GraphRuns++;
                foreach (Slot slot in slots) slot.DeviceDirty = true;
                if (replayed)
                {
                    Array.Clear(steps);   // the replay owns them
                }
                else if (advance && !owned && Array.TrueForAll(steps, step => step.Advanceable))
                {
                    KeepRankedReplay(span.Stage, steps, plans, outputs, slots, starts, shape);
                    Array.Clear(steps);
                }
                else if (advance)
                {
                    RefuseAdvance(owned ? "its plans are not kept" : "a rank's step has an input that cannot move on");
                }
                // A one-shot plan is disposed below: its outputs are the caller's arrays, which disposal does not free.
                CachedGraph[] ran = plans;
                result = RankedResult(outputs, slots.Length, (r, o) => ran[r].Outputs[o]);
                return true;
            }
            finally
            {
                if (!replayed)
                    foreach (GraphStep step in steps) step?.Dispose();
                if (owned)
                    foreach (CachedGraph plan in plans) plan?.Dispose();
                masks.Release();   // (a step that keeps its plans, a replayable one, made no shared mask)
                DisposeRankInputs(inputs, hidden);
                DisposeRankInputs(carries, carry);
            }
        }

        /// <summary>The ranks of one ranked step make each prompt chunk's masks once, in reused buffers (<see cref="RankedStepMasks"/>):
        /// each rank's step had filled its own copy of the same values into a new array at every prompt step (GLM-5.3 Flash
        /// --tp 4 serving on glm-b: 16.6 GB of F16 masks a session on the large-object heap, up to 128 MiB each, the GC heap
        /// committed to 2 GB against 0.4 at --layer-split 4, whose 256-row chunks' masks are at most 8 MiB).</summary>
        private static void ShareChunkMasks(GraphStep[] steps, RankedStepMasks masks)
        {
            foreach (GraphStep step in steps)
                if (step != null) step.SharedChunkMasks = masks;
        }

        /// <summary>What a step-sized row buffer holds (<see cref="StepRowBuffer"/>).</summary>
        private enum StepRows { Embedded, RankCopy }

        /// <summary>The step-sized row buffers by (purpose, allocator, width): each as long as the widest step it served.</summary>
        private readonly Dictionary<(StepRows, IAllocator, long), Tensor> _stepRowBuffers = new();

        /// <summary>
        /// A step-sized host tensor of a tensor-parallel prompt step (the embedded rows, a rank's copy of them): the first
        /// <paramref name="rows"/> rows of a buffer kept by (purpose, allocator, width) and grown to the widest step it served,
        /// handed out as a view (the caller disposes its view, the buffer stays). Allocated and freed at every step, each had
        /// stayed in the GGML host pool's byte budget once freed (GLM-5.3 Flash --tp 4 on glm-b: 64 MiB a copy at the
        /// scheduler's 4,096-row steps; the pool's blocks held for reuse 1.2-1.4 GiB resident in a serving session), and buffers
        /// kept by exact shape were evicted as often by the varied rows of mixed steps (0.75 GiB held). The caller writes the
        /// view's rows and marks them (<see cref="HostWritten"/>).
        /// </summary>
        private Tensor StepRowBuffer(StepRows purpose, IAllocator allocator, long rows, long width)
        {
            var key = (purpose, allocator, width);
            if (!_stepRowBuffers.TryGetValue(key, out Tensor buffer) || buffer.Sizes[0] < rows)
            {
                buffer?.Dispose();   // (a view a caller still holds keeps its storage until it is disposed)
                _stepRowBuffers[key] = buffer = new Tensor(allocator, DType.Float32, rows, width);
            }
            return buffer.Narrow(0, 0, rows);
        }

        /// <summary>Gives the step-sized row buffers back (<see cref="StepRowBuffer"/>).</summary>
        private void ReleaseStepRowBuffers()
        {
            foreach (Tensor buffer in _stepRowBuffers.Values) buffer.Dispose();
            _stepRowBuffers.Clear();
        }

        /// <summary>Tests: the step-sized row buffers kept, and the mask buffers held free between steps.</summary>
        internal int StepRowBuffersForTests => _stepRowBuffers.Count;
        internal int StepMaskBuffersHeldForTests => _stepMasks.HeldForTests;


        /// <summary>The reused mask buffers of tensor-parallel prompt steps (<see cref="StepMaskBuffers"/>).</summary>
        private readonly StepMaskBuffers _stepMasks = new();

        /// <summary>
        /// Host buffers for the large masks of tensor-parallel prompt steps, reused from step to step: pinned arrays (the pinned
        /// object heap: no copy, no compaction), each rented by a step at least as long as its mask and given back when the step
        /// has run. The buffers held free stay within <see cref="HeldBytes"/> or the two largest, so their memory is that of a
        /// step's masks, not of every step's.
        /// </summary>
        internal sealed class StepMaskBuffers
        {
            private const long HeldBytes = 256L << 20;
            private readonly List<ushort[]> _free = new();

            public ushort[] Rent(long values)
            {
                int best = -1;
                for (int i = 0; i < _free.Count; i++)
                    if (_free[i].LongLength >= values && (best < 0 || _free[i].LongLength < _free[best].LongLength)) best = i;
                if (best < 0) return GC.AllocateUninitializedArray<ushort>(checked((int)values), pinned: true);
                ushort[] buffer = _free[best];
                _free.RemoveAt(best);
                return buffer;
            }

            public void Return(ushort[] buffer)
            {
                _free.Add(buffer);
                _free.Sort((a, b) => b.LongLength.CompareTo(a.LongLength));
                long held = 0;
                for (int i = 0; i < _free.Count; i++)
                {
                    held += _free[i].LongLength * sizeof(ushort);
                    if (i >= 2 && held > HeldBytes)
                    {
                        _free.RemoveRange(i, _free.Count - i);
                        break;
                    }
                }
            }

            /// <summary>Tests: the buffers held free.</summary>
            internal int HeldForTests => _free.Count;
        }

        /// <summary>One ranked step's shared prompt-chunk masks: the causal masks by (window, start, count, sequence) and the
        /// pooled selections' visibility by (sequence, ratio, keys, start, count), each filled once by the first rank that asks,
        /// in a buffer rented from the model's <see cref="StepMaskBuffers"/> and given back when the step has run
        /// (<see cref="Release"/>).</summary>
        internal sealed class RankedStepMasks
        {
            private readonly StepMaskBuffers _buffers;
            private readonly Dictionary<(int Window, int Start, int Count, int Sequence), ushort[]> _causal = new();
            private readonly Dictionary<(int Sequence, int Ratio, int Keys, int Start, int Count), ushort[]> _visible = new();
            private readonly List<ushort[]> _rented = new();

            public RankedStepMasks(StepMaskBuffers buffers) => _buffers = buffers;

            public bool TryGetCausal((int, int, int, int) key, out ushort[] mask) => _causal.TryGetValue(key, out mask);

            public ushort[] RentCausal((int, int, int, int) key, long values) => _causal[key] = Rent(values);

            /// <summary>A pooled selection's visibility [pools, count]; <paramref name="filled"/>: another rank filled it.</summary>
            public ushort[] Visible((int, int, int, int, int) key, long values, out bool filled)
            {
                filled = _visible.TryGetValue(key, out ushort[] mask);
                return filled ? mask : _visible[key] = Rent(values);
            }

            private ushort[] Rent(long values)
            {
                ushort[] buffer = _buffers.Rent(values);
                _rented.Add(buffer);
                return buffer;
            }

            /// <summary>The step has run: its buffers go back for the next.</summary>
            public void Release()
            {
                foreach (ushort[] buffer in _rented) _buffers.Return(buffer);
                _rented.Clear();
                _causal.Clear();
                _visible.Clear();
            }
        }

        /// <summary>The step's rows on every rank's allocator of <paramref name="stage"/>. Rank 0 copies them too unless they are
        /// its allocator's: another allocator of the same GPU (the model's) works on another stream, which the rank's kernels do
        /// not wait for.</summary>
        private unsafe Tensor[] RankInputs(Tensor hidden, int stage)
        {
            var inputs = new Tensor[_mesh.TensorParallel];
            float[] values = null;
            for (int r = 0; r < inputs.Length; r++)
            {
                IAllocator alloc = _mesh.Allocator(stage, r);
                if (ReferenceEquals(hidden.Storage.Allocator, alloc))
                {
                    inputs[r] = hidden;
                    continue;
                }
                inputs[r] = hidden.DimensionCount == 2 && hidden.Sizes[0] > SmallChunkRows
                    ? StepRowBuffer(StepRows.RankCopy, alloc, hidden.Sizes[0], hidden.Sizes[1])
                    : new Tensor(alloc, DType.Float32, hidden.Sizes);
                if (hidden.ElementType == DType.Float32 && hidden.IsContiguous())
                {
                    // Host to host: through a managed array, every tensor-parallel prompt step put its rows x hidden floats on
                    // the large-object heap (2 MiB a 128-row step of a 4,096-wide model), garbage only a full collection frees.
                    long bytes = hidden.ElementCount() * sizeof(float);
                    // (A step row buffer's view: its rows are written whole, the buffer's other rows are not this step's.)
                    float* into = inputs[r].ElementCount() == inputs[r].Storage.ElementCount
                        ? GetFloatPtrForOverwrite(inputs[r]) : (float*)TensorComputePrimitives.GetStoragePointer(inputs[r]);
                    Buffer.MemoryCopy(GetFloatPtrForRead(hidden), into, bytes, bytes);
                }
                else
                {
                    values ??= TensorToFloatArray(hidden);
                    inputs[r].SetElementsAsFloat(values);
                }
                HostWritten(inputs[r]);
            }
            return inputs;
        }

        private static void DisposeRankInputs(Tensor[] inputs, Tensor source)
        {
            if (inputs == null) return;
            foreach (Tensor input in inputs)
                if (!ReferenceEquals(input, source)) input?.Dispose();
        }


        // ---------------------------------------------------------------- the residual stream

        /// <summary>Where a block reads the residual stream.</summary>
        protected enum BlockSite { Mixer, Ffn }

        /// <summary>A family whose blocks the per-op path does not implement (hyper-connections): a step that
        /// cannot run as a graph fails instead of falling back.</summary>
        protected virtual bool RequiresGraphs => false;

        /// <summary>What a layer adds to the residual stream before its blocks (Flash Next's PLE); default none.</summary>
        protected virtual int EmitLayerPrologue(GraphStep step, int layer, int stream) => stream;

        /// <summary>
        /// On a tensor-parallel rank's step: the rank's share of a value the layer's prologue sums over the ranks (DeepSeek V4.1's
        /// Engram rows, each rank gathering the table rows it holds and zeros for the others), or -1 for none (the default). The
        /// runtime sums every rank's share (<see cref="GraphOp.AllReduce"/>, the ranks' shares emitted before any sum, as a block's
        /// partials) and hands the sum to <see cref="EmitLayerPrologue(GraphStep, int, int, int)"/>; every rank returns one or none.
        /// </summary>
        protected virtual int EmitLayerProloguePartial(GraphStep step, int layer, int stream) => -1;

        /// <summary>The layer's prologue given the ranks' summed shares <paramref name="summed"/> of
        /// <see cref="EmitLayerProloguePartial"/>. Default: <see cref="EmitLayerPrologue(GraphStep, int, int)"/>.</summary>
        protected virtual int EmitLayerPrologue(GraphStep step, int layer, int stream, int summed) => EmitLayerPrologue(step, layer, stream);

        /// <summary>The width of the residual stream between layers and stages (several streams of the
        /// hidden size where a family keeps hyper-connections).</summary>
        protected virtual int StreamWidth => Config.HiddenSize;

        /// <summary>The residual stream entering the stack from the embedded rows [hidden, rows] (media rows already injected).
        /// A family that changes it declares the per-op twin too (<see cref="ApplyStreamInput"/>).</summary>
        protected virtual int EmitStreamInput(GraphStep step, int embedded) => embedded;

        /// <summary>A block's input [hidden, rows] from the stream; <paramref name="context"/> carries what the
        /// family's <see cref="EmitBlockOutput"/> needs (-1: nothing). Default: the pre-norm.</summary>
        protected virtual int EmitBlockInput(GraphStep step, int layer, int stream, BlockSite site, out int context)
        {
            context = -1;
            return step.RmsNorm(stream, site == BlockSite.Mixer ? LayerName(layer, "attn_norm.weight") : FfnNormWeight(layer));
        }

        /// <summary>The stream after a block's output [hidden, rows] joins it. Default: the residual add, after the block's
        /// post-norm where the family has one (<see cref="MixerPostNormWeight"/>, <see cref="FfnPostNormWeight"/>, at
        /// <see cref="PostNormEps"/>). The normed
        /// output is the add's first operand: ggml-metal fuses RMS_NORM + MUL + ADD only when each fused node's first source is
        /// the previous node (llama.cpp's LFM3 graph swapped its adds for that, e574a17b0).</summary>
        protected virtual int EmitBlockOutput(GraphStep step, int layer, int stream, BlockSite site, int context, int output)
        {
            string post = site == BlockSite.Mixer ? MixerPostNormWeight(layer) : FfnPostNormWeight(layer);
            return post == null ? step.Op(GraphOp.Add, stream, output)
                : step.Op(GraphOp.Add, step.RmsNorm(output, step.Weight(post), PostNormEps(layer, site)), stream);
        }

        /// <summary>The head's input [hidden, rows] from the stream. Default: the output norm.</summary>
        protected virtual int EmitStreamOutput(GraphStep step, int stream) => step.RmsNorm(stream, "output_norm.weight");

        /// <summary>A DFlash drafter's tapped row [hidden, rows] of the stream entering a layer. Default: the stream.</summary>
        protected virtual int EmitCaptureRow(GraphStep step, int stream) => stream;

        /// <summary>A block drafter's captured row [hidden, rows] at <paramref name="layer"/>: the stream entering it, or
        /// leaving the last layer where <paramref name="layer"/> is Config.NumLayers. Default: <see cref="EmitCaptureRow(GraphStep, int)"/>.</summary>
        protected virtual int EmitCaptureRow(GraphStep step, int stream, int layer) => EmitCaptureRow(step, stream);

        /// <summary>A captured layer input as an output: every row's, or the step's last
        /// <see cref="GraphRequest.CaptureTail"/> rows' (copied out, so the rest is freed with the step).</summary>
        private int EmitCaptureOutput(GraphStep step, int stream, GraphRequest request, int layer, bool mixerInput = false)
        {
            int rows = step.Rows, hiddenSize = Config.HiddenSize;
            int x = mixerInput ? stream : EmitCaptureRow(step, stream, layer);
            int tail = request.CaptureTail > 0 && request.CaptureTail < rows ? request.CaptureTail : rows;
            if (tail < rows)
                x = step.Cont(step.View2(x, hiddenSize, tail, hiddenSize * 4L, (rows - tail) * (long)hiddenSize * 4));
            return step.Output(x, (long)hiddenSize * tail);
        }

        private readonly Dictionary<(int Layer, string Suffix), string> _layerNames = new();

        /// <summary><c>blk.{physical layer}.{suffix}</c>, built once (traces run every token).</summary>
        protected string LayerName(int layer, string suffix)
        {
            if (!_layerNames.TryGetValue((layer, suffix), out string name))
                _layerNames[(layer, suffix)] = name = $"blk.{PhysicalLayer(layer)}.{suffix}";
            return name;
        }

        /// <summary>The checkpoint layer whose weights <paramref name="layer"/> of the stack reads. A looped family (Inkling 2
        /// Mini) runs some stored layers more than once: each run is a layer of the stack, with its own KV cache and state, and
        /// reads the stored layer's weights. Default: the layer itself.</summary>
        protected virtual int PhysicalLayer(int layer) => layer;

        // ---------------------------------------------------------------- branches

        /// <summary>What a family adds where an attention layer reads its input <paramref name="x"/> [hidden, rows], before
        /// the attention (Qwen 3.8 writes its QSA indexer keys); default nothing.</summary>
        protected virtual void EmitAttentionInput(GraphStep step, int layer, int x) { }

        /// <summary>The graph type of the K/V caches (and extra key caches).</summary>
        private protected int KvCacheGraphType => KvGgmlType(_kvCacheDtype.ToDType());

        /// <summary>The mask sequence <paramref name="s"/> attends under in <paramref name="layer"/>: <paramref name="mask"/>
        /// ([<paramref name="keys"/>, its rows], F16, causal) unless the family narrows it (Qwen 3.8's QSA selection).</summary>
        protected virtual int EmitAttentionMask(GraphStep step, int layer, int x, int s, int mask, int keys) => mask;

        /// <summary>True where <see cref="EmitAttentionCore"/> attends the decode rows' cache windows with a kernel of the
        /// family's own that reads a strided window (not the backend's flash attention): the windows are then views, never
        /// the contiguous copies ggml-cuda's flash attention needs of a strict sub-range (a KvWindow gqa of -1).</summary>
        protected virtual bool AttendsStridedWindows => false;

        /// <summary>Which positions an attention's keys hold, for a family whose scores depend on the query-key distance:
        /// key j holds position <see cref="FirstPosition"/> + j where <see cref="Ring"/> is 0; otherwise the keys are a ring's
        /// cells, cell c holding the latest position p &lt;= <see cref="RowStart"/> + <see cref="Rows"/> - 1 with p mod Ring = c
        /// (cells the mask closes hold nothing the rows see). The rows are positions RowStart .. RowStart + Rows - 1.</summary>
        protected readonly record struct AttentionKeys(int FirstPosition, int Ring, int RowStart, int Rows);

        /// <summary>One sequence's attention, where a family computes it itself instead of the backend's flash attention: its
        /// rows' queries <paramref name="q"/> [d, rows, heads], the keys <paramref name="k"/> [d, keys, kvHeads] and values
        /// <paramref name="v"/> [dv, keys, kvHeads] the runtime would attend (a cache window, or cached and fresh rows), the
        /// mask <paramref name="mask"/> [keys, rows] (F16, after <see cref="EmitAttentionMask(GraphStep, int, int, int, int, int)"/>)
        /// and the keys' positions <paramref name="layout"/>; returns [dv, heads, rows], or -1 for the flash attention
        /// (default). Inkling 2 adds a per-head relative-position bias and a per-query sink to the scores, in F32: ggml's flash
        /// attention takes an F16 mask only, and has no kernel for a mask per head.</summary>
        protected virtual int EmitAttentionCore(GraphStep step, int layer, int x, int s, int q, int k, int v, int mask, int keys,
            in AttentionKeys layout, float scale) => -1;

        /// <summary>A family that projects and prepares its own attention operands from the layer's input <paramref name="x"/>
        /// returns true with q [d, heads, rows], k [d, kvHeads, rows] and v [dv, kvHeads, rows] (Inkling 2: separate Q, K and
        /// V inputs, short convolutions on K and V, clipped rows, normed values); <see cref="EmitQueryKey"/> still runs on them.
        /// Default: the runtime's projections.</summary>
        protected virtual bool EmitAttentionProjections(GraphStep step, int layer, int x, out int q, out int k, out int v)
        {
            q = k = v = -1;
            return false;
        }

        /// <summary>A bound on the cells any row of sequence <paramref name="s"/> attends in <paramref name="layer"/> under
        /// its mask (a selection's width), so the backend may attend only those; 0 for none.</summary>
        protected virtual int AttentionKvMax(GraphStep step, int layer, int s) => 0;

        /// <summary>One sequence's attention operands over its cache window: its rows' queries [d, heads, rows] (rotated, before
        /// the permute the attention takes), the K and V caches [d, capacity, kvHeads], the rows the step wrote them at (I64
        /// [rows]: their KV indices), the window's keys, the local heads and KV heads, the head width and the scale.</summary>
        protected readonly record struct WindowAttentionOperands(int Queries, int KCache, int VCache, int Rows, int Window, int Heads, int KvHeads,
            int HeadDim, float Scale);

        /// <summary>Open a fused region around sequence <paramref name="s"/>'s mask and attention over its cache window in
        /// <paramref name="layer"/>: <see cref="EmitAttentionMask"/>'s ops and the attention follow, and the attention's
        /// result closes it. A family whose mask an executor may run with the attention as its own kernels opens one (Qwen
        /// 3.8's QSA selection), what the region reads from outside it emitted before it opens; default none.</summary>
        protected virtual bool BeginWindowAttention(GraphStep step, int layer, int x, int s, in WindowAttentionOperands attention) => false;

        /// <summary>Whether the family opens regions of its own over a window's attention (<see cref="BeginWindowAttention"/>): its
        /// sequences' attentions then stay out of a region of several sequences' (GraphFusion.SequenceAttentions).</summary>
        protected virtual bool WindowAttentionHasRegion => false;

        /// <summary>Whether every sequence in the layer uses plain dense attention: the backend's flash attention over its cache
        /// window under its mask, which a region of several sequences' (GraphFusion.BatchedDenseDecodeAttention) runs without
        /// asking <see cref="EmitAttentionCore"/>. A family with an attention core or window regions of its own declares here
        /// when the plain path applies.</summary>
        protected virtual bool HasPlainDenseDecodeAttention(GraphStep step, int layer) => !WindowAttentionHasRegion;

        /// <summary>Tests: several sequences' verify windows run as their ops one sequence at a time, not as one region
        /// (<see cref="GraphFusion.SequenceAttentions"/>).</summary>
        internal bool SequenceAttentionRegionsDisabledForTests { get; set; }

        /// <summary>Tests: a decode step of several sequences writes and attends each sequence's cache with ops of its own, not in
        /// the regions of all of them (<see cref="GraphFusion.BatchedDecodeKvStores"/>, <see cref="GraphFusion.BatchedDenseDecodeAttention"/>).</summary>
        internal bool BatchedDecodeAttentionDisabledForTests { get; set; }

        /// <summary>Tests: a prompt chunk's attention copies its packed projection's blocks where it would read them in place
        /// (<see cref="GraphCapabilities.PromptBlocksInPlace"/>).</summary>
        internal bool PromptBlockCopiesForTests { get; set; }

        /// <summary>The attention layers traced so far whose prompt chunk copied none of its projection's blocks (tests check it).</summary>
        internal long PromptLayersInPlaceForTests { get; private set; }

        /// <summary>A one-sequence step's attention prep operands in a layer: its rows' q [d, heads, rows] and k [d, kvHeads, rows]
        /// as projected (views of the products, before the copies and <see cref="EmitQueryKey"/>'s ops), v [dv, kvHeads, rows], the
        /// K and V caches [d, capacity, kvHeads], the rows the step writes them at (I64 [rows]: their KV indices), the local heads
        /// and KV heads, and the key and value head widths.</summary>
        protected readonly record struct AttentionPrepOperands(int Queries, int Keys, int Values, int KCache, int VCache, int Rows, int Heads,
            int KvHeads, int HeadDim, int ValueDim)
        {
            /// <summary>Several sequences' rows (a batched verify's windows, as many rows each): the second sequence's K cache, V
            /// cache and write rows on, three a sequence (the first sequence's are <see cref="KCache"/>, <see cref="VCache"/> and
            /// <see cref="Rows"/>); null for one sequence.</summary>
            public int[] Further { get; init; }
        }

        /// <summary>Whether a one-sequence step whose rows are written into the caches by index takes <paramref name="layer"/>'s
        /// query/key prep and cache writes as a region (<see cref="BeginAttentionPrep"/>); default none.</summary>
        protected virtual bool TakesAttentionPrep(GraphStep step, int layer) => false;

        /// <summary>Open a fused region over <paramref name="layer"/>'s query/key prep (the copies of q, k and v and
        /// <see cref="EmitQueryKey"/>'s ops) and its K/V cache writes, which the rotated queries close: a family whose prep an
        /// executor may run as one kernel opens one where <see cref="TakesAttentionPrep"/> said so.</summary>
        protected virtual void BeginAttentionPrep(GraphStep step, int layer, in AttentionPrepOperands prep)
            => throw new NotSupportedException($"{Config.Architecture} takes no attention prep region.");

        /// <summary>The norms and the rotary of a layer's queries and keys, by their weights' names.</summary>
        protected readonly record struct StepAttentionPrep(string QueryNorm, string KeyNorm, RotarySpec Rotary);

        /// <summary>What <see cref="EmitQueryKey"/> emits for <paramref name="layer"/>, where that is the RMS norm of each head and the
        /// rotary at the step's positions and nothing else: an executor may then run the layer's whole attention in a step of few rows
        /// as one operation (<see cref="GraphFusion.StepAttention"/>). Default: null, the region is not opened.</summary>
        protected virtual StepAttentionPrep? StepAttentionPrepOf(int layer) => null;

        /// <summary>Tests: a step's attention runs as its ops, not as a <see cref="GraphFusion.StepAttention"/> region.</summary>
        internal bool StepAttentionRegionDisabledForTests { get; set; }

        /// <summary>The cells past which no row attends densely, where a family selects the cells that later rows see: a
        /// <see cref="GraphFusion.StepAttention"/> region need not span more of a longer cache.</summary>
        protected virtual int DenseDecodeCells => int.MaxValue;

        /// <summary>How a layer's rows select the cells they see (<see cref="GraphFusion.SelectedStepAttention"/>): every row's index queries
        /// as projected [i, queries, rows], the weight of their norm, each sequence's index, the cells of a block and the blocks a row keeps.</summary>
        protected readonly record struct StepAttentionSelection(int Queries, string QueryNorm, int[] Index, int Block, int Kept);

        /// <summary>The selection of <paramref name="layer"/>'s rows in a step some of whose rows do not see all their cells
        /// (<see cref="HasPlainDenseDecodeAttention"/>), whose attention becomes one region with it; null where the region cannot make it,
        /// and then nothing is emitted. The ops that <see cref="EmitAttentionMask"/> emits for the layer afterwards select for every sequence
        /// of the step alike, wherever its rows stand: they are the region's.</summary>
        protected virtual StepAttentionSelection? BeginStepSelection(GraphStep step, int layer, int x) => null;

        /// <summary>Whether the attention of a step with so many rows of each sequence may be one operation, as far as its shape says.</summary>
        private protected bool MayTakeStepAttention(int[] counts)
        {
            int most = GraphExecutor?.Capabilities.StepAttentionRows ?? 0;
            // (Its rows see every cell up to their own, which rows that branch do not.)
            return most > 0 && !StepAttentionRegionDisabledForTests && _windowTree == null && counts.Length <= 64
                && Array.TrueForAll(counts, count => count <= most);
        }

        /// <summary>Opens a <see cref="GraphFusion.StepAttention"/> region over the rest of <paramref name="layer"/>'s attention where the
        /// executor may take it: few text rows of each sequence, written by index and attending their sequence's cells up to their own, or those
        /// of them that a selection keeps (<see cref="GraphFusion.SelectedStepAttention"/>).
        /// Its projections' blocks are the arguments. <paramref name="window"/>: the cells that its rows can see, which its ops' masks cover too.
        /// The operation ends at each row's own cell whatever the window, so that is all the cells there are, and one graph of a width serves a
        /// request wherever it stands. (In windows of 256 cells two fifths of the plans that Qwen4-35B-A3B's agent tasks built on an M5 Pro were
        /// those of another window; with a window of its own for each sequence, sixteen verifying four rows were traced anew at every other step.)
        /// </summary>
        private bool BeginStepAttention(GraphStep step, int layer, int x, int q, int k, int v, int gate, int d, int dv, int heads, int kvHeads, int kvType, out int window)
        {
            window = 0;
            if (!MayTakeStepAttention(step.Counts) || step.Degree != 1 || step.PositionTable >= 0 || step.OpensFullAttentionCells
                || kvType != GraphFormat.F16 || d != dv || ValueIsKeyOf(layer) || SlidingWindow(layer) > 0 || _kvSharers[layer] || AttentionSinksWeight(layer) != null
                || AnyExpertLayerOffloaded() || !GraphExecutor.TakesStepAttention(d, heads, kvHeads))
                return false;
            if (StepAttentionPrepOf(layer) is not { Rotary: { NeoX: true, ExtFactor: 0f, FreqFactorsWeight: null } rope } prep) return false;
            int n = step.Sequences;
            int cells = 0;
            for (int s = 0; s < n; s++)
            {
                if (step.FloorOf(s) > 0 || RingWrapped(layer, step.Starts[s], step.Counts[s])) return false;
                cells = Math.Max(cells, CacheCells(layer, step.Slots[s].Capacity));
            }
            bool dense = HasPlainDenseDecodeAttention(step, layer);
            StepAttentionSelection? selection = dense ? null : BeginStepSelection(step, layer, x);
            if (!dense && selection is null) return false;
            window = dense ? Math.Min(cells, DenseDecodeCells) : cells;
            var inputs = new List<int>(9 + 4 * n) { q, k, v, step.Weight(prep.QueryNorm), step.Weight(prep.KeyNorm), step.Positions };
            if (gate >= 0) inputs.Add(gate);
            if (selection is { } chosen)
            {
                inputs.Add(chosen.Queries);
                inputs.Add(step.Weight(chosen.QueryNorm));
            }
            for (int s = 0; s < n; s++)
            {
                Slot slot = step.Slots[s];
                int capacity = CacheCells(layer, slot.Capacity);
                inputs.Add(step.State(slot.K[layer][step.RankIndex], kvType, d, capacity, kvHeads));
                inputs.Add(step.State(slot.V[layer][step.RankIndex], kvType, dv, capacity, kvHeads));
                inputs.Add(step.WriteRows(step.Starts[s], step.Counts[s], s));
                if (selection is { } own) inputs.Add(own.Index[s]);
            }
            ReadOnlySpan<long> ip = selection is { } kept
                ? stackalloc long[] { gate >= 0 ? 1 : 0, rope.Dims, window, kept.Block, kept.Kept, n }
                : stackalloc long[] { gate >= 0 ? 1 : 0, rope.Dims, window, n };
            step.BeginFused(dense ? GraphFusion.StepAttention : GraphFusion.SelectedStepAttention, CollectionsMarshal.AsSpan(inputs), ip,
                stackalloc[] { Config.Eps, rope.FreqBase, rope.FreqScale, rope.AttnFactor, AttentionScale(layer) });
            return true;
        }

        /// <summary>The query heads <paramref name="step"/> traces: one rank's share on a rank's step, every head on a step of no
        /// rank (one device, a whole-layer stage, or the unsharded draft layer under tensor parallelism).</summary>
        private protected int StepHeads(GraphStep step) => step.Rank < 0 ? Config.NumHeads : _localHeads;

        /// <summary>The KV heads of <paramref name="layer"/> <paramref name="step"/> attends (see <see cref="StepHeads"/>).</summary>
        private int StepKvHeads(GraphStep step, int layer) => step.Rank < 0 ? KvHeadsOf(layer) : LocalKvHeadsOf(layer);

        private int EmitAttention(GraphStep step, int layer, int x)
        {
            EmitAttentionInput(step, layer, x);
            // A row replay's layer: its attention input ran over every row, the rest of the step runs over the kept rows.
            x = ReplayCut(step, layer, x);
            int heads = StepHeads(step), kvHeads = StepKvHeads(step, layer), d = KeyDimOf(layer), dv = ValueDimOf(layer), rows = step.Rows;
            const long f = sizeof(float);
            long qDim = (long)heads * d, kDim = (long)kvHeads * d, vDim = (long)kvHeads * dv;
            long qWidth = GatedAttentionOutput ? 2 * qDim : qDim;
            long qStride = GatedAttentionOutput ? 2L * d : d;
            // A KV-shared layer (KvSourceLayer) projects its queries only and attends its source's operands of this step.
            if (SharesKv(layer)) return EmitSharedKvAttention(step, layer, x);

            int q, k, v, gate = -1;
            bool own = EmitAttentionProjections(step, layer, x, out q, out k, out v);
            if (own)
            {
                // The family's own q [d, heads, rows], k [d, kvHeads, rows] and v [dv, kvHeads, rows], prepared.
            }
            else if (_qkvFused[layer])
            {
                int qkv = step.MatMul(LayerName(layer, "attn_qkv.weight"), x);
                // A biased projection (AttentionProjectionsHaveBiases): the fused [q | k | v] bias, a rank's own blocks under
                // per-rank graphs (FuseProjectionBiases, ShardProjectionBiases).
                if (AttentionProjectionsHaveBiases) qkv = step.Op(GraphOp.Add, qkv, step.Weight(LayerName(layer, "attn_qkv.bias")));
                long width = qWidth + kDim + vDim;
                q = step.View3(qkv, d, heads, rows, qStride * f, width * f, 0);
                if (GatedAttentionOutput) gate = step.View3(qkv, d, heads, rows, qStride * f, width * f, d * f);
                k = step.View3(qkv, d, kvHeads, rows, d * f, width * f, qWidth * f);
                v = step.View3(qkv, dv, kvHeads, rows, dv * f, width * f, (qWidth + kDim) * f);
            }
            else
            {
                int qa = BiasedProjection(step, layer, "attn_q", x);
                q = step.View3(qa, d, heads, rows, qStride * f, qWidth * f, 0);
                if (GatedAttentionOutput) gate = step.View3(qa, d, heads, rows, qStride * f, qWidth * f, d * f);
                k = step.Reshape(BiasedProjection(step, layer, "attn_k", x), d, kvHeads, rows);
                v = step.Reshape(BiasedProjection(step, layer, "attn_v", x), dv, kvHeads, rows);
            }
            int kvType = KvGgmlType(_kvCacheDtype.ToDType());
            // Values that are the keys (ValueIsKey): the rotated keys are written once and read for both.
            bool valueIsKey = ValueIsKeyOf(layer);
            IGraphExecutor executor = GraphExecutor;
            GraphCapabilities caps = executor.Capabilities;
            int wholeWindow = 0;
            bool whole = !own && BeginStepAttention(step, layer, x, q, k, v, gate, d, dv, heads, kvHeads, kvType, out wholeWindow);
            // Decode rows and short chunks (a verify window) are written by index.
            bool Indexed(int count) => count <= SmallChunkRows || caps.IndexedCacheWrites
                || ((caps.PaddedCacheAttention || (PadsPromptWindowsOnVulkan && _backend == BackendType.GgmlVulkan)) && kvType != GraphFormat.F32);
            // One sequence's rows written by index: a family may take their query/key prep and cache writes as one region, which
            // the rotated queries close once the rows are written (the caches' leaves and the write rows exist before it opens).
            // (A sliding-window ring past its first lap writes its rows at their cells, which the prep region does not take.)
            // A prompt chunk of an executor that has no kernel for the region, and whose ops read the packed product's blocks where
            // they lie, takes the ops alone: the region's begin with copies of q, k and v.
            bool inPlaceBlocks = caps.PromptBlocksInPlace && rows > SmallChunkRows && !PromptBlockCopiesForTests;
            if (inPlaceBlocks) PromptLayersInPlaceForTests++;
            bool prep = step.Sequences == 1 && !inPlaceBlocks && Indexed(step.Counts[0]) && !RingWrapped(layer, step.Starts[0], step.Counts[0])
                && TakesAttentionPrep(step, layer);
            if (prep)
            {
                Slot only = step.Slots[0];
                int cells = CacheCells(layer, only.Capacity);
                int prepK = step.State(only.K[layer][step.RankIndex], kvType, d, cells, kvHeads);
                BeginAttentionPrep(step, layer, new AttentionPrepOperands(q, k, v,
                    prepK,
                    valueIsKey ? prepK : step.State(only.V[layer][step.RankIndex], kvType, dv, cells, kvHeads),
                    step.WriteRows(step.Starts[0], step.Counts[0], 0), heads, kvHeads, d, dv));
            }
            // Several sequences' verify windows written by index (a batched verify, as many rows each, none past a ring's first lap
            // or a prompt chunk): every sequence's prep and cache writes one region, the writes first, each sequence's into its own
            // caches at its own rows (the region's results the rotated queries of every row). Only for an executor that runs that
            // region as one kernel (GraphCapabilities.SequencePrepRegions): elsewhere its ops would replace the step's own (its
            // queries' and keys' contiguous copies, the writes before the rotations), so a sequence's rows in a batched step would
            // no longer be the bits of the same rows in the step's other layouts (BatchedJoinBitwiseTests, ggml-cuda).
            bool preps = !prep && step.Sequences > 1 && caps.SequencePrepRegions && !LegacyBatchedJoinForTests && !WindowAttentionHasRegion
                && !SequenceAttentionRegionsDisabledForTests && TakesAttentionPrep(step, layer);
            for (int s = 0; preps && s < step.Sequences; s++)
                preps = Indexed(step.Counts[s]) && step.Counts[s] == step.Counts[0] && !RingWrapped(layer, step.Starts[s], step.Counts[s])
                    && !(step.PromptChunks && step.Counts[s] > SmallChunkRows);
            int[] prepRows = null;
            if (preps)
            {
                prepRows = new int[step.Sequences];
                var further = new List<int>(3 * (step.Sequences - 1));
                int firstK = -1, firstV = -1;
                for (int s = 0; s < step.Sequences; s++)
                {
                    Slot slot = step.Slots[s];
                    int cells = CacheCells(layer, slot.Capacity);
                    int ck = step.State(slot.K[layer][step.RankIndex], kvType, d, cells, kvHeads);
                    int cv = valueIsKey ? ck : step.State(slot.V[layer][step.RankIndex], kvType, dv, cells, kvHeads);
                    prepRows[s] = step.WriteRows(step.Starts[s], step.Counts[s], s);
                    if (s == 0) (firstK, firstV) = (ck, cv);
                    else further.AddRange(new[] { ck, cv, prepRows[s] });
                }
                BeginAttentionPrep(step, layer, new AttentionPrepOperands(q, k, v, firstK, firstV, prepRows[0], heads, kvHeads, d, dv)
                    { Further = further.ToArray() });
            }
            // Where the executor's ops read a packed product's row blocks where they lie (GraphCapabilities.PackedProductBlocks),
            // a fused QKV product's queries and keys go to the family's prep as its views (the norms and rotary write fresh
            // rows) and one sequence's values to the cache writes (set_rows reads any strides): no copies of every prompt
            // chunk's q, k and v. Elsewhere, and for what the prep leaves a view, contiguous copies.
            bool blocks = GraphExecutor.Capabilities.PackedProductBlocks && !prep && !preps;
            // A prompt chunk's fresh rows as their permuted views (GraphCapabilities.FreshRowViews): written by index, attended
            // where they lie.
            bool freshViews = caps.FreshRowViews;
            if (!blocks)
            {
                q = step.Cont(q);
                k = step.Cont(k);
            }
            if (!valueIsKey && (!blocks || step.Sequences > 1 || !(Indexed(step.Counts[0]) || freshViews))) v = step.Cont(v);
            EmitQueryKey(step, layer, ref q, ref k);
            q = step.Cont(q);
            k = step.Cont(k);
            if (valueIsKey) v = k;
            if (preps)
            {
                // Every sequence's rows into its caches, then the rotated queries close the region.
                for (int s = 0; s < step.Sequences; s++)
                {
                    Slot slot = step.Slots[s];
                    int count = step.Counts[s], cells = CacheCells(layer, slot.Capacity);
                    long firstRow = step.First[s];
                    int ks = step.View3(k, d, kvHeads, count, d * f, d * kvHeads * f, firstRow * d * kvHeads * f);
                    int vs = step.View3(v, dv, kvHeads, count, dv * f, dv * kvHeads * f, firstRow * dv * kvHeads * f);
                    int kFresh = count == 1 ? step.Reshape(ks, d, 1, kvHeads) : step.Permute(ks, 0, 2, 1, 3);
                    int vFresh = count == 1 ? step.Reshape(vs, dv, 1, kvHeads) : step.Permute(vs, 0, 2, 1, 3);
                    int ck = step.State(slot.K[layer][step.RankIndex], kvType, d, cells, kvHeads);
                    step.Effect(step.Op(GraphOp.SetRows, ck, kFresh, prepRows[s]));
                    if (!valueIsKey)
                        step.Effect(step.Op(GraphOp.SetRows, step.State(slot.V[layer][step.RankIndex], kvType, dv, cells, kvHeads), vFresh, prepRows[s]));
                }
                step.EndFused(stackalloc[] { q });
            }

            float scale = AttentionScale(layer);
            // Per-head attention sinks (AttentionSinksWeight): one more logit in every query's softmax, the attention's fifth operand.
            int sinks = Sinks(step, layer);
            long kRow = RowBytes(kvType, d), vRow = RowBytes(kvType, dv);
            // A source of KV-shared layers keeps each sequence's attention operands for them (KvSourceLayer).
            bool keepForSharers = _kvSharers[layer];
            int n = step.Sequences;
            int band = SlidingWindow(layer);
            int attn = -1;
            // Several sequences' outputs, joined after the loop (JoinSequenceRows).
            var parts = n > 1 && !LegacyBatchedJoinForTests ? new List<int>(n) : null;
            // Both regions use one indexable row per slot. Prep regions already wrote these rows, and wrapped
            // rings have their own write indices. KV stores are independent of the layer's attention algorithm.
            // (Sliding windows, rings past their first lap and caches other layers attend: where the executor takes them too.)
            bool anyWindow = caps.BatchedDecodeSlidingWindows;
            bool oneRowPerSlot = step.IsDecode && n > 1 && rows == n && step.Degree == 1 && !step.RecurrentSnapshots
                && step.PositionTable < 0 && Indexed(1) && !prep && !preps && (!keepForSharers || anyWindow) && !valueIsKey;
            oneRowPerSlot &= !BatchedDecodeAttentionDisabledForTests;
            bool batchStores = oneRowPerSlot && executor.TakesBatchedDecodeKvStores(n, d, dv, kvHeads, kvType);
            bool batchDense = oneRowPerSlot && parts != null && (band == 0 || anyWindow) && sinks < 0
                && executor.TakesBatchedDenseDecodeAttention(n, d, dv, heads, kvHeads, kvType) && HasPlainDenseDecodeAttention(step, layer);
            if ((batchDense || batchStores) && AnyExpertLayerOffloaded())
                batchDense = batchStores = false;
            for (int s = 0; (batchDense || batchStores) && s < n; s++)
            {
                if (step.Counts[s] != 1 || step.First[s] != s || (RingWrapped(layer, step.Starts[s], 1) && !anyWindow))
                    batchDense = batchStores = false;
                if (batchStores)
                {
                    Slot slot = step.Slots[s];
                    for (int other = 0; batchStores && other < s; other++)
                        batchStores = !ReferenceEquals(slot.K[layer][step.RankIndex].Storage, step.Slots[other].K[layer][step.RankIndex].Storage)
                            && !ReferenceEquals(slot.V[layer][step.RankIndex].Storage, step.Slots[other].V[layer][step.RankIndex].Storage);
                }
            }
            var denseWindows = batchDense ? new int[1 + 3 * n] : null;
            if (batchDense) denseWindows[0] = q;
            if (batchStores)
            {
                var stores = new int[2 + 3 * n];
                stores[0] = k;
                stores[1] = v;
                for (int s = 0; s < n; s++)
                {
                    Slot slot = step.Slots[s];
                    int cells = CacheCells(layer, slot.Capacity);
                    stores[2 + 3 * s] = step.State(slot.K[layer][step.RankIndex], kvType, d, cells, kvHeads);
                    stores[3 + 3 * s] = step.State(slot.V[layer][step.RankIndex], kvType, dv, cells, kvHeads);
                    stores[4 + 3 * s] = step.RingWriteRows(step.Starts[s], 1, s, RingWrapped(layer, step.Starts[s], 1) ? RingOf(layer) : 0);
                }
                step.BeginFused(GraphFusion.BatchedDecodeKvStores, stores);
                int lastStore = -1;
                for (int s = 0; s < n; s++)
                {
                    int ks = step.View3(k, d, 1, kvHeads, d * f, d * f, (long)s * d * kvHeads * f);
                    int vs = step.View3(v, dv, 1, kvHeads, dv * f, dv * f, (long)s * dv * kvHeads * f);
                    int row = stores[4 + 3 * s];
                    step.Effect(step.Op(GraphOp.SetRows, stores[2 + 3 * s], ks, row));
                    lastStore = step.Op(GraphOp.SetRows, stores[3 + 3 * s], vs, row);
                    if (s + 1 < n) step.Effect(lastStore);
                }
                step.EndFused(stackalloc[] { lastStore });
                step.Effect(lastStore);
            }
            // Several sequences' verify windows (each written by index into its own caches, none a prompt chunk or past a ring's
            // first lap): one region an executor may run at its end, launching every sequence's attention together
            // (GraphFusion.SequenceAttentions); a family's own window regions keep theirs.
            // (Not with sinks: the region's kernels attend without them.)
            bool together = parts != null && !batchDense && !prep && !WindowAttentionHasRegion && !SequenceAttentionRegionsDisabledForTests && sinks < 0;
            for (int s = 0; together && s < n; s++)
                together = Indexed(step.Counts[s]) && !RingWrapped(layer, step.Starts[s], step.Counts[s])
                    && !(step.PromptChunks && step.Counts[s] > SmallChunkRows);
            if (together) step.BeginFused(GraphFusion.SequenceAttentions, preps ? stackalloc[] { q } : stackalloc[] { q, k, v });
            for (int s = 0; s < n; s++)
            {
                int count = step.Counts[s], start = step.Starts[s];
                Slot slot = step.Slots[s];
                long firstRow = step.First[s];
                // This sequence's rows are a prompt chunk (a mixed step marks only its prompt sequences' attention).
                bool promptChunk = step.PromptChunks && count > SmallChunkRows;
                int qs = n == 1 ? q : step.View3(q, d, heads, count, d * f, d * heads * f, firstRow * d * heads * f);
                // The multi-sequence prep already stored these rows. Its only graph result is q.
                int ks = preps ? -1 : n == 1 ? k : step.View3(k, d, kvHeads, count, d * f, d * kvHeads * f, firstRow * d * kvHeads * f);
                int vs = preps ? -1 : n == 1 ? v : step.View3(v, dv, kvHeads, count, dv * f, dv * kvHeads * f, firstRow * dv * kvHeads * f);
                // Under a prep region the queries are read past its end only (its result): their view follows it.
                int qPerm = prep ? -1 : step.Permute(qs, 0, 2, 1, 3);
                // [d, heads, count] -> [d, count, heads]; one row is the same bytes either way. Rows written by index are read
                // from the permuted view (set_rows reads rows at any strides: no copy of every prompt chunk's K and V, 22 of a
                // LFM3 prompt step's 471 Metal dispatches); a chunk that attends its own rows takes them contiguous.
                // A chunk that attends its own rows reads them from the views too where the executor takes them so
                // (FreshRowViews; not past a ring's first lap, whose runs address the rows' contiguous copies).
                bool wrapped = RingWrapped(layer, start, count);
                bool indexedRows = Indexed(count) || (freshViews && !wrapped);
                int kFresh = -1, vFresh = -1;
                if (!preps)
                {
                    kFresh = count == 1 ? step.Reshape(ks, d, 1, kvHeads) : indexedRows ? step.Permute(ks, 0, 2, 1, 3) : step.Cont(step.Permute(ks, 0, 2, 1, 3));
                    vFresh = valueIsKey ? kFresh
                        : count == 1 ? step.Reshape(vs, dv, 1, kvHeads) : indexedRows ? step.Permute(vs, 0, 2, 1, 3) : step.Cont(step.Permute(vs, 0, 2, 1, 3));
                }

                // The layer's cells: a sliding-window layer's ring (StandardDecoderModel.SlidingRings.cs) holds at most its own.
                int cap = CacheCells(layer, slot.Capacity);
                int ring = RingOf(layer);
                int ck = step.State(slot.K[layer][step.RankIndex], kvType, d, cap, kvHeads);
                int cv = valueIsKey ? ck : step.State(slot.V[layer][step.RankIndex], kvType, dv, cap, kvHeads);

                int fa;
                if (Indexed(count) && wrapped)
                {
                    // Rows reaching a ring past its first lap: written at their cells, and attending the whole ring under the mask
                    // of the positions its cells hold (one graph for every position on: decode steps advance in place).
                    int rowsAt = step.RingWriteRows(start, count, s, ring);
                    if (!batchStores)
                    {
                        step.Effect(step.Op(GraphOp.SetRows, ck, kFresh, rowsAt));
                        if (!valueIsKey) step.Effect(step.Op(GraphOp.SetRows, cv, vFresh, rowsAt));
                    }
                    int gqa = AttendsStridedWindows ? -1 : heads / kvHeads;
                    int kWin = step.EmitKvWindow(ck, d, cap, kvHeads, 0, ring, kvType, queryRows: count, gqaRatio: gqa);
                    int vWin = valueIsKey ? kWin : step.EmitKvWindow(cv, dv, cap, kvHeads, 0, ring, kvType, queryRows: count, gqaRatio: gqa);
                    int mask = step.RingBandMask(ring, start, count, s, band);
                    if (keepForSharers) step.KeepSharedKv(layer, s, new SharedKvOperands(kWin, vWin, mask, ring, new AttentionKeys(-1, ring, start, count),
                        DeviceBand(step, band, d, kvType)));
                    step.TraceAttentionMask(layer, s, mask, ring, new AttentionKeys(-1, ring, start, count));
                    int m = EmitAttentionMask(step, layer, x, s, mask, ring);
                    if (batchDense)
                    {
                        (denseWindows[1 + 3 * s], denseWindows[2 + 3 * s], denseWindows[3 + 3 * s]) = (kWin, vWin, m);
                        continue;
                    }
                    fa = EmitAttentionCore(step, layer, x, s, qPerm, kWin, vWin, m, ring, new AttentionKeys(-1, ring, start, count), scale);
                    if (fa < 0)
                        fa = step.FlashAttention(qPerm, kWin, vWin, m, scale,
                            AttentionKvMax(step, layer, s), promptChunk, DeviceBand(step, band, d, kvType), sinks);
                }
                else if (wrapped)
                {
                    // A prompt chunk over a ring past its first lap: its rows go to their cells (at most two runs), and it attends
                    // the cached rows its first row's window reaches (at most two runs, in position order) and its own. The ring's
                    // W - 1 + rows cells keep the two sets apart (MaxSequenceStepRows).
                    (int c1, int n1, int c2, int n2) = RingRuns(ring, start, start + count);
                    WriteRun(kFresh, ck, d, kRow, c1, 0, n1);
                    if (!valueIsKey) WriteRun(vFresh, cv, dv, vRow, c1, 0, n1);
                    if (n2 > 0)
                    {
                        WriteRun(kFresh, ck, d, kRow, c2, n1, n2);
                        if (!valueIsKey) WriteRun(vFresh, cv, dv, vRow, c2, n1, n2);
                    }
                    int first = Math.Max(0, start - band + 1);
                    (int p1, int m1, int p2, int m2) = RingRuns(ring, first, start);
                    int kAttn = kFresh, vAttn = vFresh;
                    if (m1 > 0)
                    {
                        kAttn = step.Op(GraphOp.Concat, [ReadRuns(ck, d, kRow, p1, m1, p2, m2), kFresh], [1]);
                        vAttn = valueIsKey ? kAttn : step.Op(GraphOp.Concat, [ReadRuns(cv, dv, vRow, p1, m1, p2, m2), vFresh], [1]);
                    }
                    int mask = step.BandCausalMask(first, start, count, s, band);
                    if (keepForSharers) step.KeepSharedKv(layer, s, new SharedKvOperands(kAttn, vAttn, mask, start + count - first,
                        new AttentionKeys(first, 0, start, count), 0));
                    step.TraceAttentionMask(layer, s, mask, start + count - first, new AttentionKeys(first, 0, start, count));
                    int m = EmitAttentionMask(step, layer, x, s, mask, start + count - first);
                    fa = EmitAttentionCore(step, layer, x, s, qPerm, kAttn, vAttn, m, start + count - first, new AttentionKeys(first, 0, start, count), scale);
                    if (fa < 0) fa = step.FlashAttention(qPerm, kAttn, vAttn, m, scale, promptChunk: promptChunk, sinks: sinks);

                    void WriteRun(int fresh, int cache, int width, long rowBytes, int cell, int from, int n)
                        => step.Effect(step.Op(GraphOp.Cpy,
                            step.View3(fresh, width, n, kvHeads, width * f, width * f * count, from * width * f),
                            step.View3(cache, width, n, kvHeads, rowBytes, rowBytes * cap, cell * rowBytes)));

                    int ReadRuns(int cache, int width, long rowBytes, int cell, int n, int cell2, int n2)
                    {
                        int run = Read(cell, n);
                        return n2 > 0 ? step.Op(GraphOp.Concat, stackalloc[] { run, Read(cell2, n2) }, stackalloc long[] { 1 }) : run;

                        int Read(int at, int rows)
                        {
                            int view = step.View3(cache, width, rows, kvHeads, rowBytes, rowBytes * cap, at * rowBytes);
                            return kvType != GraphFormat.F32 ? step.Op(GraphOp.Cast, stackalloc[] { view }, stackalloc long[] { GraphFormat.F32 }) : view;
                        }
                    }
                }
                else if (Indexed(count))
                {
                    // Decode and short chunks (a verify window): rows are written by index and
                    // attention reads the padded cache window under a causal mask, so every row is
                    // computed as a decode row is and a window bucket replays the same graph.
                    // (Several sequences' prep region wrote every sequence's rows.)
                    int rowsAt = preps ? prepRows[s] : step.WriteRows(start, count, s);
                    if (!preps && !batchStores)
                    {
                        step.Effect(step.Op(GraphOp.SetRows, ck, kFresh, rowsAt));
                        if (!valueIsKey) step.Effect(step.Op(GraphOp.SetRows, cv, vFresh, rowsAt));
                    }
                    if (prep)
                    {
                        step.EndFused(stackalloc[] { q });
                        qPerm = step.Permute(qs, 0, 2, 1, 3);
                    }
                    int stepRows = WindowStep(count);
                    bool capacity = CapacityWindow(step, d, dv, kvType);
                    int window = whole ? Math.Min(cap, wholeWindow) : WindowEnd(start + count, cap, stepRows, capacity);
                    // A sliding-window layer reads only the cells its rows attend: from the bucket below the first row's
                    // window (so the graph is the same for a bucket's positions, as the window's end is) to the window's end.
                    // A capacity window keeps the slot's whole extent (one graph at every position) and masks the band.
                    int first = band > 0 && !capacity ? SlidingWindowFirstCell(start, band, stepRows) : 0;
                    if (band > 0 && !capacity) step.LimitAdvance(start, first + stepRows + band - 1, s);
                    int keys = window - first;
                    int gqa = AttendsStridedWindows ? -1 : heads / kvHeads;
                    int kWin = step.EmitKvWindow(ck, d, cap, kvHeads, first, keys, kvType, queryRows: count, gqaRatio: gqa);
                    int vWin = valueIsKey ? kWin : step.EmitKvWindow(cv, dv, cap, kvHeads, first, keys, kvType, queryRows: count, gqaRatio: gqa);
                    bool region = !batchDense
                        && BeginWindowAttention(step, layer, x, s, new WindowAttentionOperands(qs, ck, cv, rowsAt, window, heads, kvHeads, d, scale));
                    int mask = band > 0 ? step.BandMask(keys, first, start, count, s, band) : step.ChunkMask(window, start, count, s);
                    AttentionRowViews rowViews = RowViewsOf(count, capacity, stepRows, band);
                    if (keepForSharers) step.KeepSharedKv(layer, s, new SharedKvOperands(kWin, vWin, mask, keys, new AttentionKeys(first, 0, start, count),
                        capacity ? DeviceBand(step, band, d, kvType) : 0, rowViews));
                    step.TraceAttentionMask(layer, s, mask, keys, new AttentionKeys(first, 0, start, count));
                    int m = EmitAttentionMask(step, layer, x, s, mask, keys);
                    if (batchDense)
                    {
                        denseWindows[1 + 3 * s] = kWin;
                        denseWindows[2 + 3 * s] = vWin;
                        denseWindows[3 + 3 * s] = m;
                        continue;
                    }
                    fa = EmitAttentionCore(step, layer, x, s, qPerm, kWin, vWin, m, keys, new AttentionKeys(first, 0, start, count), scale);
                    if (fa < 0)
                        fa = step.FlashAttention(qPerm, kWin, vWin, m, scale,
                            AttentionKvMax(step, layer, s), promptChunk, capacity ? DeviceBand(step, band, d, kvType) : 0, sinks,
                            rowViews: rowViews);
                    if (region) step.EndFused(stackalloc[] { fa });
                }
                else
                {
                    // A prompt chunk is written at its offset and attends to the cached prefix and
                    // its own fresh rows (F32), as the fused prefill graphs do.
                    if (freshViews)
                    {
                        // From the permuted views, by index (set_rows converts a row at a time).
                        int rowsAt = step.WriteRows(start, count, s);
                        step.Effect(step.Op(GraphOp.SetRows, ck, kFresh, rowsAt));
                        if (!valueIsKey) step.Effect(step.Op(GraphOp.SetRows, cv, vFresh, rowsAt));
                    }
                    else
                    {
                        step.Effect(step.Op(GraphOp.Cpy, kFresh, step.View3(ck, d, count, kvHeads, kRow, kRow * cap, start * kRow)));
                        if (!valueIsKey) step.Effect(step.Op(GraphOp.Cpy, vFresh, step.View3(cv, dv, count, kvHeads, vRow, vRow * cap, start * vRow)));
                    }
                    int kAttn = kFresh, vAttn = vFresh;
                    // A sliding-window layer's chunk attends the cached rows its first row's window reaches, not the whole prefix.
                    int first = band > 0 ? Math.Max(0, start - band + 1) : 0;
                    if (start > first)
                    {
                        int kPrev = step.View3(ck, d, start - first, kvHeads, kRow, kRow * cap, first * kRow);
                        if (kvType != GraphFormat.F32) kPrev = step.Op(GraphOp.Cast, [kPrev], [GraphFormat.F32]);
                        kAttn = step.Op(GraphOp.Concat, [kPrev, kFresh], [1]);
                        if (valueIsKey) vAttn = kAttn;
                        else
                        {
                            int vPrev = step.View3(cv, dv, start - first, kvHeads, vRow, vRow * cap, first * vRow);
                            if (kvType != GraphFormat.F32) vPrev = step.Op(GraphOp.Cast, [vPrev], [GraphFormat.F32]);
                            vAttn = step.Op(GraphOp.Concat, [vPrev, vFresh], [1]);
                        }
                    }
                    int mask = band > 0 ? step.BandCausalMask(first, start, count, s, band) : step.CausalMask(start, count, s);
                    if (keepForSharers) step.KeepSharedKv(layer, s, new SharedKvOperands(kAttn, vAttn, mask, start + count - first,
                        new AttentionKeys(first, 0, start, count), 0));
                    step.TraceAttentionMask(layer, s, mask, start + count - first, new AttentionKeys(first, 0, start, count));
                    int m = EmitAttentionMask(step, layer, x, s, mask, start + count - first);
                    fa = EmitAttentionCore(step, layer, x, s, qPerm, kAttn, vAttn, m, start + count - first, new AttentionKeys(first, 0, start, count), scale);
                    if (fa < 0) fa = step.FlashAttention(qPerm, kAttn, vAttn, m, scale, promptChunk: promptChunk, sinks: sinks);
                }
                int part = step.Reshape(fa, heads * dv, count);
                if (parts != null) parts.Add(part);
                else attn = attn < 0 ? part : step.Op(GraphOp.Concat, [attn, part], [1]);
            }
            if (batchDense) attn = EmitBatchedDecodeAttention(step, denseWindows, d, dv, heads, scale);
            else
            {
                if (together) step.EndFused(parts.ToArray());
                if (parts != null) attn = JoinSequenceRows(step, parts);
            }

            if (gate >= 0)
            {
                // One region a backend may run as one kernel reading the gate where the projection put it.
                step.BeginFused(GraphFusion.SigmoidGate, stackalloc[] { attn, gate });
                int g = inPlaceBlocks
                    ? step.Reshape(step.Op(GraphOp.Sigmoid, gate), (int)qDim, rows)
                    : step.Op(GraphOp.Sigmoid, step.Reshape(step.Cont(gate), (int)qDim, rows));
                attn = step.Op(GraphOp.Mul, attn, g);
                step.EndFused(stackalloc[] { attn });
            }
            if (whole) step.EndFused(stackalloc[] { attn });
            attn = EmitAttentionOutput(step, layer, x, attn);
            // The gathered layout (GathersAttentionOutput): the block's walk projects the ranks' gathered rows itself.
            return step.DefersOutputProjection ? attn : AttentionOutputProjection(step, layer, attn);
        }

        /// <summary>Every sequence's one query row over its own cache window (<see cref="GraphFusion.BatchedDenseDecodeAttention"/>):
        /// <paramref name="operands"/> are the queries [d, heads, sequences], then each sequence's K and V windows and its mask.
        /// Returns [heads * dv, sequences].</summary>
        private int EmitBatchedDecodeAttention(GraphStep step, int[] operands, int d, int dv, int heads, float scale)
        {
            const long f = sizeof(float);
            int n = step.Sequences;
            step.BeginFused(GraphFusion.BatchedDenseDecodeAttention, operands, default, stackalloc[] { scale });
            var parts = new List<int>(n);
            for (int s = 0; s < n; s++)
            {
                int qs = step.View3(operands[0], d, 1, heads, d * f, d * f, (long)s * heads * d * f);
                int fa = step.FlashAttention(qs, operands[1 + 3 * s], operands[2 + 3 * s], operands[3 + 3 * s], scale);
                parts.Add(step.Reshape(fa, heads * dv, 1));
            }
            int attn = JoinSequenceRows(step, parts);
            step.EndFused(stackalloc[] { attn });
            return attn;
        }

        /// <summary>The per-head attention sinks' leaf of <paramref name="layer"/> (<see cref="AttentionSinksWeight"/>; a rank's own
        /// heads under per-rank graphs), or -1.</summary>
        private int Sinks(GraphStep step, int layer)
            => AttentionSinksWeight(layer) is { } name ? step.Weight(name) : -1;

        /// <summary><paramref name="projection"/>.weight · x plus its bias where the family's projections have them
        /// (<see cref="AttentionProjectionsHaveBiases"/>).</summary>
        private int BiasedProjection(GraphStep step, int layer, string projection, int x)
        {
            int y = step.MatMul(LayerName(layer, projection + ".weight"), x);
            return AttentionProjectionsHaveBiases ? step.Op(GraphOp.Add, y, step.Weight(LayerName(layer, projection + ".bias"))) : y;
        }

        /// <summary>The attention's output projection, plus its bias (<see cref="AttentionProjectionsHaveBiases"/>) once: on global
        /// rank 0 of per-rank graphs (a multi-node group's first node's), whose partials the all-reduce sums.</summary>
        private int AttentionOutputProjection(GraphStep step, int layer, int attn)
        {
            int y = step.MatMul(AttentionOutputWeight(layer), attn);
            return AttentionProjectionsHaveBiases && step.ShardRank == 0
                ? step.Op(GraphOp.Add, y, step.Weight(LayerName(layer, "attn_output.bias")))
                : y;
        }

        /// <summary>The operands a KV-shared layer's source attended for one sequence of a step: its keys and values (a cache window,
        /// or cached and fresh rows), the mask before the family's narrowing, the keys' count and positions, and the band the
        /// executor read on the device (0: none).</summary>
        protected readonly record struct SharedKvOperands(int K, int V, int Mask, int Keys, AttentionKeys Layout, int DeviceBand,
            AttentionRowViews RowViews = default);

        /// <summary>Per layer: whether a later layer shares its cache (its operands are kept for the step's sharers).</summary>
        private bool[] _kvSharers = Array.Empty<bool>();

        /// <summary>A KV-shared layer attends its source's operands of the same step, so whole-layer stages keep the two together,
        /// on this node's devices and across the nodes of a pipeline (another node's stage holds neither operand). Checked
        /// before any weight is loaded; the planners already keep both on one stage (LayerCutAllowed), so this guards a plan
        /// made elsewhere.</summary>
        private void ValidateSharedKvStages()
        {
            LayerSplitPlan plan = LayerPlacement;
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!SharesKv(l)) continue;
                int source = KvSourceOf(l);
                bool here = plan == null || plan.Owns(l), sourceHere = plan == null || plan.Owns(source);
                if (here != sourceHere)
                    throw new NotSupportedException($"{Config.Architecture}: layer {l} shares layer {source}'s K/V, but the pipeline " +
                        $"puts them on different nodes (this node owns layers [{plan.FirstLayer}, {plan.EndLayer})); every KV-shared " +
                        "layer must stay on its source's node and stage.");
                // Both on another node: that node checks them. (The mesh's stage of a layer is only defined for this node's.)
                if (!here || _mesh.Stages <= 1) continue;
                if (_mesh.StageOf(l) != _mesh.StageOf(source))
                    throw new NotSupportedException($"{Config.Architecture}: layer {l} shares layer {source}'s K/V, which another " +
                        $"whole-layer stage holds ({_mesh.Stages} stages); use fewer stages so that every KV-shared layer stays with its source.");
            }
        }

        private void MarkKvSharers()
        {
            _kvSharers = new bool[TotalLayers];
            for (int l = 0; l < Config.NumLayers; l++)
                if (SharesKv(l)) _kvSharers[KvSourceOf(l)] = true;
        }

        /// <summary>
        /// A KV-shared layer's attention (<see cref="KvSourceLayer"/>): its own queries (the family's projections with no keys,
        /// or <c>attn_q</c>), the family's query treatment (<see cref="EmitQueryKey"/> with no keys), then, a sequence at a time,
        /// the source layer's keys, values and mask of this step (written and attended by the source earlier in the step) under
        /// this layer's scale. Nothing is written.
        /// </summary>
        private int EmitSharedKvAttention(GraphStep step, int layer, int x)
        {
            int src = KvSourceOf(layer);
            int heads = StepHeads(step), d = KeyDimOf(layer), dv = ValueDimOf(layer), rows = step.Rows;
            const long f = sizeof(float);
            if (GatedAttentionOutput)
                throw new NotSupportedException($"{Config.Architecture}: a KV-shared layer with a gated attention output is not supported.");
            int q;
            if (!EmitAttentionProjections(step, layer, x, out q, out int k, out int v))
            {
                q = step.View3(BiasedProjection(step, layer, "attn_q", x), d, heads, rows, d * f, heads * d * f, 0);
                k = v = -1;
            }
            if (k >= 0 || v >= 0)
                throw new InvalidOperationException($"{Config.Architecture} layer {layer} shares layer {src}'s K/V and must project no keys or values.");
            q = step.Cont(q);
            EmitQueryKey(step, layer, ref q, ref k);
            q = step.Cont(q);
            float scale = AttentionScale(layer);
            int sinks = Sinks(step, layer);
            int n = step.Sequences, attn = -1;
            var parts = n > 1 && !LegacyBatchedJoinForTests ? new List<int>(n) : null;
            // Several sequences' decode rows over their sources' windows in one region, as in EmitAttention.
            bool batch = !BatchedDecodeAttentionDisabledForTests && parts != null && sinks < 0 && step.IsDecode && rows == n
                && step.Degree == 1 && !step.RecurrentSnapshots
                && step.PositionTable < 0 && !step.RowsPruned && GraphExecutor.Capabilities.BatchedDecodeSlidingWindows
                && GraphExecutor.TakesBatchedDenseDecodeAttention(n, d, dv, heads, StepKvHeads(step, src), KvCacheGraphType)
                && HasPlainDenseDecodeAttention(step, layer) && !AnyExpertLayerOffloaded();
            for (int s = 0; batch && s < n; s++) batch = step.Counts[s] == 1 && step.First[s] == s && step.SharedKv(src, s) is { DeviceBand: 0 };
            var operands = batch ? new int[1 + 3 * n] : null;
            if (batch) operands[0] = q;
            for (int s = 0; s < n; s++)
            {
                int count = step.Counts[s];
                long firstRow = step.First[s];
                bool promptChunk = step.PromptChunks && count > SmallChunkRows;
                SharedKvOperands kv = step.SharedKv(src, s)
                    ?? throw new InvalidOperationException($"{Config.Architecture} layer {layer}: its source layer {src} kept no operands for sequence {s}.");
                int qs = n == 1 ? q : step.View3(q, d, heads, count, d * f, d * heads * f, firstRow * d * heads * f);
                int qPerm = step.Permute(qs, 0, 2, 1, 3);
                // A pruned step's row (PrunesKvSharedRows) reads the last row of the mask its source made for every row.
                int sourceMask = step.RowsPruned ? step.LastMaskRow(kv.Mask, kv.Keys, step.UnprunedCounts[s], s) : kv.Mask;
                if (!step.RowsPruned) step.TraceAttentionMask(layer, s, sourceMask, kv.Keys, kv.Layout);
                int m = EmitAttentionMask(step, layer, x, s, sourceMask, kv.Keys);
                if (batch)
                {
                    (operands[1 + 3 * s], operands[2 + 3 * s], operands[3 + 3 * s]) = (kv.K, kv.V, m);
                    continue;
                }
                int fa = EmitAttentionCore(step, layer, x, s, qPerm, kv.K, kv.V, m, kv.Keys, kv.Layout, scale);
                if (fa < 0)
                    fa = step.FlashAttention(qPerm, kv.K, kv.V, m, scale, AttentionKvMax(step, layer, s), promptChunk, kv.DeviceBand, sinks,
                        rowViews: kv.RowViews);
                int part = step.Reshape(fa, heads * dv, count);
                if (parts != null) parts.Add(part);
                else attn = attn < 0 ? part : step.Op(GraphOp.Concat, [attn, part], [1]);
            }
            if (batch) attn = EmitBatchedDecodeAttention(step, operands, d, dv, heads, scale);
            else if (parts != null) attn = JoinSequenceRows(step, parts);
            attn = EmitAttentionOutput(step, layer, x, attn);
            // The gathered layout (GathersAttentionOutput): the block's walk projects the ranks' gathered rows itself.
            return step.DefersOutputProjection ? attn : AttentionOutputProjection(step, layer, attn);
        }

        /// <summary>
        /// A drafter's queries over a trunk layer's cache as it stands (gemma4-assistant's layers attend the trunk's donor
        /// caches and keep no rows of their own): <paramref name="q"/> [d, <paramref name="heads"/>, rows] of sequence
        /// <paramref name="s"/>, whose rows are positions <paramref name="cacheLayer"/>'s cache already holds (row i is
        /// position start + i; nothing is written), attend the keys their decode rows would: the layer's band, ring and
        /// window cells and its mask, at <paramref name="scale"/>. Returns [heads * dv, rows].
        /// </summary>
        private protected int EmitCacheReadAttention(GraphStep step, int cacheLayer, int q, int heads, float scale, int s = 0)
        {
            int kvHeads = StepKvHeads(step, cacheLayer), d = KeyDimOf(cacheLayer), dv = ValueDimOf(cacheLayer);
            if (heads % kvHeads != 0)
                throw new InvalidOperationException($"{Config.Architecture}: {heads} query heads do not group onto layer {cacheLayer}'s {kvHeads} KV heads.");
            int count = step.Counts[s], start = step.Starts[s];
            Slot slot = step.Slots[s];
            int kvType = KvGgmlType(_kvCacheDtype.ToDType());
            int cap = CacheCells(cacheLayer, slot.Capacity), ring = RingOf(cacheLayer), band = SlidingWindow(cacheLayer);
            int ck = step.State(slot.K[cacheLayer][step.RankIndex], kvType, d, cap, kvHeads);
            int cv = ValueIsKeyOf(cacheLayer) ? ck : step.State(slot.V[cacheLayer][step.RankIndex], kvType, dv, cap, kvHeads);
            int qPerm = step.Permute(step.Cont(q), 0, 2, 1, 3);
            int gqa = AttendsStridedWindows ? -1 : heads / kvHeads;
            int fa;
            if (RingWrapped(cacheLayer, start, count))
            {
                int kWin = step.EmitKvWindow(ck, d, cap, kvHeads, 0, ring, kvType, queryRows: count, gqaRatio: gqa);
                int vWin = step.EmitKvWindow(cv, dv, cap, kvHeads, 0, ring, kvType, queryRows: count, gqaRatio: gqa);
                int mask = step.RingBandMask(ring, start, count, s, band);
                fa = step.FlashAttention(qPerm, kWin, vWin, mask, scale, AttentionKvMax(step, cacheLayer, s), false, DeviceBand(step, band, d, kvType));
            }
            else
            {
                int stepRows = WindowStep(count);
                bool capacity = CapacityWindow(step, d, dv, kvType);
                int window = WindowEnd(start + count, cap, stepRows, capacity);
                int first = band > 0 && !capacity ? SlidingWindowFirstCell(start, band, stepRows) : 0;
                if (band > 0 && !capacity) step.LimitAdvance(start, first + stepRows + band - 1, s);
                int keys = window - first;
                int kWin = step.EmitKvWindow(ck, d, cap, kvHeads, first, keys, kvType, queryRows: count, gqaRatio: gqa);
                int vWin = step.EmitKvWindow(cv, dv, cap, kvHeads, first, keys, kvType, queryRows: count, gqaRatio: gqa);
                int mask = band > 0 ? step.BandMask(keys, first, start, count, s, band) : step.ChunkMask(window, start, count, s);
                fa = step.FlashAttention(qPerm, kWin, vWin, mask, scale, AttentionKvMax(step, cacheLayer, s), false,
                    capacity ? DeviceBand(step, band, d, kvType) : 0, rowViews: RowViewsOf(count, capacity, stepRows, band));
            }
            return step.Reshape(fa, (long)heads * dv, count);
        }

        /// <summary>What a family applies to the attention result [heads * dv, rows] (the rank's heads) before the output
        /// projection, given the layer's input <paramref name="x"/> [hidden, rows]: LFM2/LFM3's head-wise sigmoid gate
        /// (a separate projection to one logit per head). Default: nothing. The per-op path's counterpart is
        /// <see cref="GateAttentionOutput"/>; a per-head weight it reads shards by heads under tensor parallelism
        /// (<see cref="HeadParallelLayerWeights"/>).</summary>
        protected virtual int EmitAttentionOutput(GraphStep step, int layer, int x, int attn) => attn;

        /// <summary>The weight of <paramref name="layer"/>'s attention output projection, which takes what
        /// <see cref="EmitAttentionOutput"/> returns: <c>attn_output.weight</c> (the default), or the family's (DeepSeek V4's
        /// <c>attn_output_b</c>, after its grouped low-rank <c>attn_output_a</c> in <see cref="EmitAttentionOutput"/>). Graph
        /// paths only: the per-op layers read <c>attn_output.weight</c>.</summary>
        protected virtual string AttentionOutputWeight(int layer) => LayerName(layer, "attn_output.weight");

        /// <summary>The band a sliding-window attention over a ring or a capacity window passes its executor, where that executor
        /// reads band masks on the device (<see cref="GraphCapabilities.BandMasksOnDevice"/>) and attends this cache that way
        /// (decode rows and verify windows, <see cref="MaxAdvancedWindowRows"/> rows a sequence at most); 0 otherwise (the
        /// mask is classified from its host values, and a recorded step then cannot replay the band's moving floor).</summary>
        private int DeviceBand(GraphStep step, int band, int headDim, int kvType)
            => band > 0 && GraphExecutor.Capabilities.BandMasksOnDevice && Array.TrueForAll(step.Counts, c => c <= MaxAdvancedWindowRows)
               // (Not a step whose vision rows open cells of the band's masks, or whose rows branch: a band alone does not say them.)
               && step.VisionRows == null && !step.Branches && GraphExecutor.AttendsCapacityWindows(headDim, kvType) ? band : 0;

        /// <summary>The first cache cell a sliding-window layer's rows continuing at <paramref name="start"/> read: the bucket of
        /// <paramref name="stepRows"/> cells below the first row's window (positions (start - window, start]), so every position
        /// of a bucket reads the same cells (a decode step advances through them) and a window moves a bucket at a time.</summary>
        private static int SlidingWindowFirstCell(int start, int window, int stepRows)
            => start <= window ? 0 : (start - window) / stepRows * stepRows;

        /// <summary>How the one-row steps of a row-invariant window (<see cref="GraphRequest.RowSteps"/>) of <paramref name="count"/>
        /// rows a sequence over a bucket window read their keys (<see cref="AttentionRowViews"/>): every <paramref name="stepRows"/>
        /// cells, from <see cref="SlidingWindowFirstCell"/> for a sliding window of <paramref name="band"/> cells. A one-row
        /// step's window ends at its own bucket and a sliding window's starts below its own band, so a window's row below its
        /// last row's bucket, or past its first row's band bucket, reads fewer cells alone, and ggml-cuda's attention splits its
        /// keys by the cells it reads (A40 and RTX 4090, ggml v1.3.0: GgmlCudaRowInvariantOpsTests). None for a capacity
        /// window (every step reads the slot's whole extent), a single row, or a step that is not a row-invariant one.</summary>
        private AttentionRowViews RowViewsOf(int count, bool capacity, int stepRows, int band)
            => _tracingRowSteps && count > 1 && !capacity && stepRows > 0 ? new AttentionRowViews(stepRows, Math.Max(band, 0)) : default;

        /// <summary>A layer's feed-forward over its block input <paramref name="x"/> [hidden, rows]: the routed experts on a MoE
        /// layer, the SwiGLU FFN elsewhere. A family with its own expert recipe (Inkling 2's sigmoid routing and SITU) emits it
        /// here.</summary>
        protected virtual int EmitFeedForward(GraphStep step, int layer, int x)
            => _moeLayer[layer] ? EmitMoe(step, layer, x) : EmitDenseFfn(step, layer, x);

        /// <summary><see cref="EmitFeedForward(GraphStep, int, int)"/> given what the family's <see cref="EmitBlockInput"/> put in
        /// <paramref name="context"/> for this block (-1: nothing): Gemma 4's MoE layers route from the raw residual beside the
        /// dense branch's normed input. Its result is the block's partial the runtime reduces under tensor parallelism (several
        /// partials concatenated along ne0 reduce as one), which <see cref="EmitBlockOutput"/> takes. Default: the overload
        /// without the context.</summary>
        protected virtual int EmitFeedForward(GraphStep step, int layer, int x, int context) => EmitFeedForward(step, layer, x);

        private int EmitDenseFfn(GraphStep step, int layer, int x)
        {
            bool fused = _gateUpFused[layer];
            string gate = LayerName(layer, fused ? "ffn_gate_up.weight" : "ffn_gate.weight"), up = LayerName(layer, "ffn_up.weight");
            string down = LayerName(layer, "ffn_down.weight");
            float limit = DenseSwigluLimit(layer);
            // Quantized weights without per-tensor scales form a region a backend may run as one feed-forward. Not while the
            // step's text LoRA adapter adapts one of them: the region's kernel reads the weights itself and would leave out the
            // delta GraphStep.MatMul adds, so the products run as their ops. Not with a clamp either: the region's kernels
            // compute a plain SwiGLU.
            // The down projection's input, a SwiGLU of two products, is not normalized: where products of several rows read F16
            // operands it takes it through HalfSafeRows (UnnormalizedRowsProduct), as ops (no executor serves that region there).
            bool guarded = SwigluMayPassHalf(limit) && GuardsUnnormalizedRows(step, down);
            bool region = !guarded && limit <= 0f && UnscaledQuantized(gate) && UnscaledQuantized(down) && (fused || UnscaledQuantized(up))
                && !(AppliesTextLoraInGraphs && (StepLoraAdapts(gate) || StepLoraAdapts(down) || (!fused && StepLoraAdapts(up))));
            if (region)
            {
                if (fused) step.BeginFused(GraphFusion.SwigluFfn, stackalloc[] { x, step.Weight(gate), step.Weight(down) });
                else step.BeginFused(GraphFusion.SwigluFfn, stackalloc[] { x, step.Weight(gate), step.Weight(up), step.Weight(down) }, stackalloc long[] { 1 });
            }
            int act;
            if (limit > 0f && fused)
            {
                // [gate | up] rows of one product (a rank's [gate_r | up_r] under tensor parallelism): the halves clamped apart.
                int gu = step.MatMul(gate, x);
                long half = FusedGateUpRows(gate, step.Rank) / 2, rows = step.Rows;
                const long f = sizeof(float);
                act = ClampedSwiglu(step, step.Cont(step.View2(gu, half, rows, 2 * half * f, 0)),
                    step.Cont(step.View2(gu, half, rows, 2 * half * f, half * f)), limit);
            }
            else if (limit > 0f)
                act = ClampedSwiglu(step, step.MatMul(gate, x), step.MatMul(up, x), limit);
            else
                act = fused
                    ? step.Op(GraphOp.Swiglu, step.MatMul(gate, x))
                    : step.Op(GraphOp.SwigluSplit, step.MatMul(gate, x), step.MatMul(up, x));
            int y = guarded ? UnnormalizedRowsProduct(step, down, act) : step.MatMul(down, act);
            if (region) step.EndFused(stackalloc[] { y });
            return y;
        }

        /// <summary>The output rows of a fused <c>ffn_gate_up</c> weight [gate | up] as <paramref name="rank"/>'s step reads it
        /// (its shard under tensor parallelism, -1 the whole weight).</summary>
        private long FusedGateUpRows(string name, int rank)
        {
            if (rank >= 0 && _tpQuantWeights.TryGetValue(name, out QuantizedWeight[] shards)) return shards[rank].Ne1;
            if (rank >= 0 && _tpWeights.TryGetValue(name, out Tensor[] tensors)) return tensors[rank].Sizes[0];
            if (_quantWeights.TryGetValue(name, out QuantizedWeight q)) return q.Ne1;
            if (_weights.TryGetValue(name, out Tensor t)) return t.Sizes[0];
            throw new NotSupportedException($"{Config.Architecture}: {name} is missing.");
        }

        private bool UnscaledQuantized(string name) => _quantWeights.TryGetValue(name, out QuantizedWeight q) && q.Scale == 1.0f;

        /// <summary>Tests: a shared expert runs in place, not as a concurrent region.</summary>
        internal bool ConcurrentRegionsDisabledForTests { get; set; }

        /// <summary>Tests: a host-served layer's selection runs as its ops, not as a <see cref="GraphFusion.MoeSelect"/> region.</summary>
        internal bool MoeSelectRegionDisabledForTests { get; set; }

        /// <summary>Tests: the routing weights are not expanded ahead of the experts on the GGML backends (no routing fusion order).</summary>
        internal bool RoutingFusionOrderDisabledForTests { get; set; }

        /// <summary>Tests: one MoE layer's routes as a step's graph picked them on its device: each row's K expert ids and the
        /// scores the router ranked the experts by ([experts, rows]), the rows in the step's order (sequence s's
        /// <paramref name="Counts"/>[s] rows at positions <paramref name="Starts"/>[s] on).</summary>
        internal readonly record struct DeviceRoutes(int Layer, int[] Ids, float[] Scores, int[] Starts, int[] Counts);

        /// <summary>
        /// Tests: set, the MoE layers of a family that emits its MoE from plain graph ops (Inkling 2) make their routes and
        /// scores outputs of the step's graph (another graph than an unset model's), handed over after each step of the
        /// single-device and staged paths. <see cref="EmitMoe"/>'s routed-experts region may run as one kernel that keeps its
        /// routes on the device, so it records none. Null: nothing is emitted for them.
        /// </summary>
        internal Action<DeviceRoutes> DeviceRoutesForTests { get; set; }

        /// <summary>
        /// Tests: set, a family that emits its MoE from plain graph ops (Inkling 2) routes each row to the K experts this
        /// gives for (layer, the request whose slot the row's sequence is in, or null for the primary cache's, the row's
        /// position), a per-run graph input in place of its router's top-K; the weights still come from the router's
        /// probabilities of those experts. Batched and lone runs of the same requests then take the same routes, which ties
        /// between near-equal scores no longer split. Null: the top-K.
        /// </summary>
        internal Func<int, string, int, int[]> ForcedRoutesForTests { get; set; }

        /// <summary>The routes <see cref="ForcedRoutesForTests"/> gives this step's rows, I32 [K, rows]; -1 when it is unset.</summary>
        protected int EmitForcedRoutes(GraphStep step, int layer, int k, int experts)
        {
            if (ForcedRoutesForTests is not { } routes) return -1;
            var ids = new int[k * step.Rows];
            for (int s = 0; s < step.Sequences; s++)
                for (int i = 0; i < step.Counts[s]; i++)
                {
                    int position = step.Starts[s] + i;
                    string request = RequestOfSlot(step.Slots[s]);
                    int[] r = routes(layer, request, position);
                    if (r == null || r.Length != k || Array.Exists(r, e => e < 0 || e >= experts))
                        throw new InvalidOperationException(
                            $"{Config.Architecture}: the forced routes of layer {layer}, request {request ?? "(primary)"}, position {position} are not {k} of {experts} experts.");
                    r.CopyTo(ids, (step.First[s] + i) * k);
                }
            return step.InputI32(ids, k, step.Rows);
        }

        /// <summary>The request whose slot <paramref name="slot"/> is (its caches), or null for the primary cache's.</summary>
        private string RequestOfSlot(Slot slot)
        {
            if (_slots != null)
                foreach (KeyValuePair<string, Slot> e in _slots)
                    if (ReferenceEquals(e.Value.K, slot.K)) return e.Key;
            return _activeKey != null && ReferenceEquals(slot.K, _cacheK) ? _activeKey : null;
        }

        /// <summary>For <see cref="DeviceRoutesForTests"/>: layer <paramref name="layer"/>'s routes <paramref name="selected"/>
        /// (I32 [K, rows]) and the scores they were picked by (<paramref name="scores"/> [experts, rows]) as outputs. The ids
        /// leave as F32 values gathered from 0 .. experts - 1, which every executor reads back alike (an I32 output reads back
        /// as its values too: the GGML executor converts it after the download). Nothing when the seam is unset.</summary>
        protected void EmitDeviceRoutes(GraphStep step, int layer, int selected, int scores, int k, int experts)
        {
            if (DeviceRoutesForTests == null) return;
            int rows = step.Rows;
            var iota = new float[(long)experts * rows];
            for (int i = 0; i < iota.Length; i++) iota[i] = i % experts;
            int table = step.ConstantInputF32(iota, 1, experts, rows);
            int ids = step.Output(step.Op(GraphOp.Cont, step.Op(GraphOp.GetRows, table, selected)), (long)k * rows);
            step.RecordRouteOutputs(layer, ids, step.Output(step.Op(GraphOp.Cont, scores), (long)experts * rows));
        }

        /// <summary>Whether this model is covered by the legacy shared expert overlap switch.</summary>
        protected virtual bool LegacySharedExpertDecodeOverlapEligible => false;

        /// <summary>
        /// How a routed-expert layer routes (<see cref="EmitRouter"/>): the gating of its logits, a selection bias (an F32 weight
        /// [E] added to the scores to rank them, not to the weights), routes given per token instead of the top K
        /// (<see cref="EmitGivenRoutes"/>: a hash-routed layer), and a multiplier of the picked weights after any renormalization.
        /// The default is softmax, the top K, the weights as they are (renormalized by <see cref="NormalizeExpertWeights"/>).
        /// </summary>
        protected readonly record struct ExpertRouter(GraphMoeGating Gating = GraphMoeGating.Softmax, string SelectionBias = null,
            bool GivenRoutes = false, float WeightScale = 1f)
        {
            /// <summary>Whether this is the default router (softmax, the top K, no bias, no scale).</summary>
            public bool IsDefault => Gating == GraphMoeGating.Softmax && SelectionBias == null && !GivenRoutes && WeightScale == 1f;
        }

        /// <summary>The router of MoE layer <paramref name="layer"/> (<see cref="ExpertRouter"/>); default softmax.</summary>
        protected virtual ExpertRouter MoeRouter(int layer) => SoftmaxRouter;

        /// <summary>The default router (softmax, the top K). Built through the primary constructor: a struct's <c>default</c> or
        /// <c>new()</c> is all zeros, a weight scale of 0.</summary>
        protected static readonly ExpertRouter SoftmaxRouter = new(GraphMoeGating.Softmax);

        /// <summary>The routes of a layer whose router gives them (<see cref="ExpertRouter.GivenRoutes"/>: DeepSeek V4's hash-routed
        /// layers pick by token id): I32 [K, rows] of the step's rows.</summary>
        protected virtual int EmitGivenRoutes(GraphStep step, int layer)
            => throw new NotSupportedException($"{Config.Architecture} layer {layer} gives its routes but emits none.");

        /// <summary>The SwiGLU clamp of MoE layer <paramref name="layer"/>'s routed experts: <c>gate = min(gate, limit)</c>,
        /// <c>up = clamp(up, -limit, limit)</c> before <c>silu(gate) * up</c> (DeepSeek V4's <c>swiglu_clamp_exp</c>); 0 (the
        /// default) for none.</summary>
        protected virtual float ExpertSwigluLimit(int layer) => 0f;

        /// <summary>The same clamp for the layer's shared expert (<c>swiglu_clamp_shexp</c>); 0 (the default) for none.</summary>
        protected virtual float SharedExpertSwigluLimit(int layer) => 0f;

        /// <summary>The same clamp for a dense (non-routed) layer's feed-forward (GLM-5.3 Flash clamps every FFN, its leading dense
        /// layers included); 0 (the default) for none. A clamped layer's FFN runs as its ops (Clamp, SwigluSplit), never as a
        /// <see cref="GraphFusion.SwigluFfn"/> region, whose kernels compute a plain SwiGLU; graph paths only (a family that
        /// declares one must declare <see cref="RequiresGraphs"/>).</summary>
        protected virtual float DenseSwigluLimit(int layer) => 0f;

        /// <summary>silu(gate) * up, after the clamp of <paramref name="limit"/> when it is positive (llama.cpp's
        /// <c>swiglu_clamped</c>).</summary>
        protected static int ClampedSwiglu(GraphStep step, int gate, int up, float limit)
        {
            if (limit > 0f)
            {
                up = step.Op(GraphOp.Clamp, stackalloc[] { up }, default, stackalloc[] { -limit, limit });
                gate = step.Op(GraphOp.Clamp, stackalloc[] { gate }, default, stackalloc[] { float.NegativeInfinity, limit });
            }
            return step.Op(GraphOp.SwigluSplit, gate, up);
        }

        /// <summary>
        /// The routes and weights of MoE layer <paramref name="layer"/> from its router logits <paramref name="logits"/> [E, rows]
        /// (<paramref name="x"/> the layer's input [hidden, rows]): the ids [K, rows] (I32) and the weights [1, K, rows]. The
        /// default emits <paramref name="router"/>'s chain: the scores (softmax, sigmoid or sqrt(softplus) of the logits), the top K
        /// of the scores plus the selection bias (or the given routes), the picked scores as the weights, renormalized over the K
        /// (<see cref="NormalizeExpertWeights"/>, the sum floored at 6.1035e-5) and scaled. A family whose routing needs more (an
        /// image row's own bias) emits its own; the result is what the experts read.
        /// </summary>
        protected virtual void EmitRouter(GraphStep step, int layer, int x, int logits, in ExpertRouter router, out int selected, out int weights)
        {
            int rows = step.Rows, k = ExpertsUsedOf(layer);
            int probs = router.Gating switch
            {
                GraphMoeGating.Softmax => step.Op(GraphOp.SoftMaxExt, logits),
                GraphMoeGating.Sigmoid => step.Op(GraphOp.Sigmoid, logits),
                GraphMoeGating.SqrtSoftplus => step.Op(GraphOp.Sqrt, step.Op(GraphOp.Softplus, logits)),
                _ => throw new NotSupportedException($"{Config.Architecture}: MoE gating {router.Gating}."),
            };                                                                                              // [E, rows]
            if (router.GivenRoutes)
                selected = EmitGivenRoutes(step, layer);
            else
            {
                int ranked = router.SelectionBias != null ? step.Op(GraphOp.Add, probs, EmitSelectionBias(step, layer, router)) : probs;
                selected = step.Op(GraphOp.TopK, stackalloc[] { ranked }, stackalloc long[] { k });     // [K, rows]
            }
            // A drafter stage's one expert a row keeps its weight (the legacy DSpark's rule).
            weights = EmitRouteWeights(step, probs, selected, ExpertCountOf(layer), k,
                NormalizeExpertWeights && (k > 1 || layer < Config.NumLayers), router.WeightScale);
        }

        /// <summary>
        /// The weights [1, K, rows] of the routes <paramref name="selected"/> [K, rows]: their scores in <paramref name="probs"/>
        /// [E, rows], over their sum (at least 2^-14) when <paramref name="normalize"/>, times <paramref name="scale"/>. This is
        /// llama.cpp's build_moe_ffn chain node for node, with its closing scale: with the scores and the top K in front of it
        /// ggml-metal and ggml-cuda run it as one kernel (topk_moe), where <see cref="PlaceRoutesBeforeExperts"/> keeps it whole.
        /// Neither the clamp nor a scale of 1 changes a value of a softmax router (K of its weights sum far above the clamp); the
        /// scale also keeps the chain's last node the one a host-expert pause pins.
        /// </summary>
        private protected static int EmitRouteWeights(GraphStep step, int probs, int selected, int experts, int k, bool normalize, float scale)
        {
            int rows = step.Rows;
            int weights = step.Op(GraphOp.GetRows, step.Reshape(probs, 1, experts, rows), selected);        // [1, K, rows]
            if (normalize)
            {
                int picked = step.Reshape(weights, k, rows);
                int sum = step.Op(GraphOp.Clamp, stackalloc[] { step.Op(GraphOp.SumRows, picked) }, default,
                    stackalloc[] { 6.103515625e-5f, float.PositiveInfinity });                              // [1, rows]
                return step.Op(GraphOp.Scale, stackalloc[] { step.Reshape(step.Op(GraphOp.Div, picked, sum), 1, k, rows) }, default,
                    stackalloc[] { scale });
            }
            return scale != 1f ? step.Op(GraphOp.Scale, stackalloc[] { weights }, default, stackalloc[] { scale }) : weights;
        }

        /// <summary>The routes <paramref name="selected"/> [K, rows] as one row of ids [K rows], to gather from a per-expert table.
        /// The top-K is a view of its sort: several rows are copied out of it first, one row (a decode token) is contiguous.</summary>
        private protected static int FlatRoutes(GraphStep step, int selected, int k)
            => step.Reshape(step.Rows == 1 ? selected : step.Op(GraphOp.Cont, selected), (long)k * step.Rows);

        /// <summary>
        /// On the GGML backends, the routing chain that ends in <paramref name="weights"/> enters the ggml graph here, before the
        /// experts that read its routes: a graph expanded from its outputs places the experts' products between the top-K and the
        /// weights' gather (it visits a product before the weights that scale it), which breaks the chain ggml-metal and ggml-cuda
        /// fuse into one routing kernel (softmax or sigmoid, bias, top-K, gather, normalize, scale: ggml's topk_moe). llama.cpp's
        /// build_moe_ffn expands its weights the same way. Effects reach the graph in program order; the node is read anyway.
        /// </summary>
        private protected void PlaceRoutesBeforeExperts(GraphStep step, int weights)
        {
            if (IsGgmlBackend && !RoutingFusionOrderDisabledForTests) step.Effect(weights);
        }

        /// <summary>
        /// The routed experts' outputs <paramref name="down"/> [width, K, rows] summed by their weights [1, K, rows] (each output by
        /// its outer scale <paramref name="scales"/> [1, K, rows] first, where the layer has them; -1: none), in the routes' order:
        /// [width, rows]. One region an executor may run as one kernel (<see cref="GraphFusion.MoeWeightedReduce"/>,
        /// <paramref name="fusedProjection"/> its parameter); on ggml_cuda and ggml_metal the nodes enter the graph in the order
        /// ggml fuses (the product, the routes' views, the additions: ggml-cuda's moe_weighted_reduction).
        /// </summary>
        private protected int EmitExpertSum(GraphStep step, int down, int weights, int scales, long width, int k, int fusedProjection = 0)
        {
            int rows = step.Rows;
            step.BeginFused(GraphFusion.MoeWeightedReduce, scales >= 0
                ? stackalloc[] { down, weights, scales } : stackalloc[] { down, weights },
                fusedProjection != 0 ? stackalloc long[] { fusedProjection } : default);
            if (scales >= 0) down = step.Op(GraphOp.Mul, down, scales);
            down = step.Op(GraphOp.Mul, down, weights);
            long rowBytes = width * 4L;
            // Expand the views before the adds so ggml can fuse the weighted expert sum.
            // CUDA can also fuse the add chain when the weighted reduction doesn't match.
            bool orderReduction = (_backend is BackendType.GgmlCuda or BackendType.GgmlMetal) && k is >= 2 and <= 8;
            Span<int> slices = k <= 8 ? stackalloc int[k] : new int[k];
            for (int j = 0; j < k; j++)
            {
                slices[j] = step.View2(down, width, rows, rowBytes * k, j * rowBytes);
                if (orderReduction) step.Effect(slices[j]);
            }
            int output = slices[0];
            for (int j = 1; j < k; j++)
                output = step.Op(GraphOp.Add, output, slices[j]);
            if (orderReduction) step.Effect(output);
            // One route's output is a view of the product, several routes' sum a tensor of its own.
            if (k == 1) output = step.Cont(output);
            step.EndFused(stackalloc[] { output });
            return output;
        }

        /// <summary>
        /// The selection bias MoE layer <paramref name="layer"/> ranks its scores with (<see cref="ExpertRouter.SelectionBias"/>):
        /// what <see cref="EmitRouter"/> adds to the scores and the routing regions' extra input. Default: the weight [E]. A family
        /// whose rows rank with different biases returns one per row, [E, rows] (DeepSeek V4.1's image rows, which rank with the
        /// vision checkpoint's <c>exp_probs_b_vl</c>); called once for the region and once for the router, it emits the bias once.
        /// </summary>
        protected virtual int EmitSelectionBias(GraphStep step, int layer, in ExpertRouter router) => step.Weight(router.SelectionBias);

        /// <summary>The routing regions' parameters past (K, renormalize) and their extra inputs for a non-default router
        /// (<see cref="GraphMoeRoutingParams"/>); empty for the default one, whose regions are unchanged.</summary>
        private (long[] Ip, float[] Fp) RoutingRegionParams(in ExpertRouter router, float limit, int k)
        {
            long renormalize = NormalizeExpertWeights ? 1 : 0;
            if (router.IsDefault && limit <= 0f) return (new long[] { k, renormalize }, Array.Empty<float>());
            return (new long[] { k, renormalize, (long)router.Gating, router.SelectionBias != null ? 1 : 0, router.GivenRoutes ? 1 : 0 },
                new[] { router.WeightScale, limit });
        }

        private int EmitMoe(GraphStep step, int layer, int x)
        {
            string p = LayerName(layer, "");
            int rows = step.Rows, hidden = Config.HiddenSize, k = ExpertsUsedOf(layer);
            ExpertRouter router = MoeRouter(layer);
            float limit = ExpertSwigluLimit(layer);
            // The shared expert reads only x and is read only at the end: a region an executor may run beside the router and
            // the routed experts (the Qwen3.8 engines' forked shared-expert stream), emitted first so it can start first.
            int shared = -1;
            bool cudaOverlap = false;
            if (HasWeight(p + "ffn_gate_shexp.weight") && (step.ShardRank <= 0 || !SharedExpertOnOneRank(layer)))
            {
                string gateWeight = p + "ffn_gate_shexp.weight", upWeight = p + "ffn_up_shexp.weight", downWeight = p + "ffn_down_shexp.weight";
                float sharedLimit = SharedExpertSwigluLimit(layer);
                bool beside = !ConcurrentRegionsDisabledForTests;
                // The CUDA fork runs the shared expert's own kernels: a plain SwiGLU only.
                cudaOverlap = beside && sharedLimit <= 0f && step.IsDecode && !step.RecurrentSnapshots && rows == step.Sequences
                    && Mesh.IsSingleDevice && step.Rank < 0 && LayerPlacement == null
                    && StepAdapter == null && ProductTapPrefixesForTests == null
                    && TryGetUnscaledQuantizedWeight(gateWeight, out var gateMatrix) && gateMatrix.Ne0 == hidden
                    && GraphExecutor.TakesSharedExpertDecodeOverlap(rows, hidden, gateMatrix.Ne1,
                        LegacySharedExpertDecodeOverlapEligible, gateMatrix.GgmlType)
                    && TryGetUnscaledQuantizedWeight(upWeight, out var upMatrix) && upMatrix.Ne0 == hidden
                    && upMatrix.Ne1 == gateMatrix.Ne1 && upMatrix.GgmlType == gateMatrix.GgmlType
                    && TryGetUnscaledQuantizedWeight(downWeight, out var downMatrix) && downMatrix.Ne0 == gateMatrix.Ne1
                    && downMatrix.Ne1 == hidden && downMatrix.GgmlType == gateMatrix.GgmlType
                    && !AnyExpertLayerOffloaded();
                if (cudaOverlap)
                    step.BeginFused(GraphFusion.SharedExpertFork, stackalloc[] { x, step.Weight(gateWeight), step.Weight(upWeight), step.Weight(downWeight) });
                else if (beside)
                    step.BeginFused(GraphFusion.ConcurrentBranch, stackalloc[] { x });
                int sa = ClampedSwiglu(step, step.MatMul(gateWeight, x), step.MatMul(upWeight, x), sharedLimit);
                shared = SwigluMayPassHalf(sharedLimit) ? UnnormalizedRowsProduct(step, downWeight, sa) : step.MatMul(downWeight, sa);
                if (beside) step.EndFused(stackalloc[] { shared });
                // An effect expands the fork before the routed work in the GGML graph's device submission order.
                if (cudaOverlap) step.Effect(shared);
            }
            int logits = step.MatMul(p + "ffn_gate_inp.weight", x);                                    // [E, rows]
            // NVFP4 experts' outer scales (ScaleRoutedExperts) are graph ops the region's own kernels would skip.
            bool scaled = HasRoutedExpertScales(layer);
            bool hosted = IsExpertLayerOffloaded(layer) && GraphExecutor.Capabilities.HostExperts;
            (long[] regionIp, float[] regionFp) = RoutingRegionParams(router, limit, k);
            // The regions read the routes' extra inputs after their own (GraphMoeRoutingParams).
            int bias = router.SelectionBias != null ? EmitSelectionBias(step, layer, router) : -1;
            // Experts on the device: routing and experts are one region an executor may run with its own MoE kernels
            // (MLX keeps the top-K on the device instead of reading the logits back every layer).
            // The down projection's input, a SwiGLU of two expert products, is not normalized: where products of several rows read
            // F16 operands each route's row enters it through HalfSafeRows (UnnormalizedExpertsProduct), as ops.
            bool guardedDown = !hosted && SwigluMayPassHalf(limit) && step.Rows > 1 && GraphExecutor.Capabilities.HalfOperandProducts
                && !ExactFloatExperts(step, p);
            // A profiling load reads the routes back, which a region served as one kernel does not give.
            bool recorded = !hosted && _recordingDeviceRoutes && GraphExecutor.Capabilities.HostExperts && !_rankGraphs;
            bool region = !hosted && !scaled && !guardedDown && !recorded;
            if (region)
            {
                var inputs = new List<int>(7)
                {
                    x, logits, step.Experts(p + "ffn_gate_exps.weight"), step.Experts(p + "ffn_up_exps.weight"),
                    step.Experts(p + "ffn_down_exps.weight"),
                };
                if (bias >= 0) inputs.Add(bias);
                step.BeginFused(GraphFusion.RoutedExperts, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(inputs), regionIp, regionFp);
            }
            // A host-served layer's selection is one region an executor may run as one kernel (its routes then stay on the
            // device as they do in a routed-experts region).
            bool selectRegion = !region && !MoeSelectRegionDisabledForTests;
            if (selectRegion)
            {
                if (bias >= 0) step.BeginFused(GraphFusion.MoeSelect, stackalloc[] { logits, bias }, regionIp, regionFp.Length > 0 ? regionFp[..1] : regionFp);
                else step.BeginFused(GraphFusion.MoeSelect, stackalloc[] { logits }, regionIp, regionFp.Length > 0 ? regionFp[..1] : regionFp);
            }
            EmitRouter(step, layer, x, logits, router, out int selected, out int weights);
            if (selectRegion) step.EndFused(stackalloc[] { selected, weights });
            PlaceRoutesBeforeExperts(step, weights);

            int output;
            if (hosted)
            {
                if (scaled && !IsGgmlBackend) throw new NotSupportedException(HostServedExpertScalesRefusal(layer));
                // The experts stay in host memory: the program pauses for them (and a registered accelerator tier
                // runs the routes it holds).
                int gateStack = step.Experts(p + "ffn_gate_exps.weight"), upStack = step.Experts(p + "ffn_up_exps.weight"),
                    downStack = step.Experts(p + "ffn_down_exps.weight");
                // The next offloaded layer's router and gate stack: the seam may read that layer's predicted misses
                // into its tier while the accelerator works (Strata's read-ahead; the GGML plugin decides).
                int next = layer + 1;
                Span<int> operands = stackalloc[] { x, selected, weights, gateStack, upStack, downStack, 0, 0, 0, 0, 0 };
                int count = 6, scaleMask = 0;
                if (scaled)
                {
                    string[] scaleNames = { p + "ffn_gate_exps.scale", p + "ffn_up_exps.scale", p + "ffn_down_exps.scale" };
                    for (int projection = 0; projection < scaleNames.Length; projection++)
                    {
                        string name = scaleNames[projection];
                        bool hasScale = IsRoutedExpertScaleVector(name);
                        operands[count++] = hasScale ? step.Weight(name) : gateStack;
                        if (hasScale) scaleMask |= 1 << projection;
                    }
                }
                if (next < Config.NumLayers && _moeLayer[next] && IsExpertLayerOffloaded(next) && OwnsLayer(next)
                    && StageOfLayer(next) == StageOfLayer(layer))
                {
                    operands[count++] = step.Weight(LayerName(next, "ffn_gate_inp.weight"));
                    operands[count++] = step.Experts(LayerName(next, "ffn_gate_exps.weight"));
                }
                // A clamped SwiGLU (DeepSeek V4.1) is the op's activation 4 at fp[1] = the limit (the native seam refuses it
                // with outer scales).
                long activation = limit > 0f ? 4 : 0;
                long ranked = HostExpertsOnRank(step);
                ReadOnlySpan<long> ip = ranked != 0 ? stackalloc long[] { layer, activation, 0, 0, 0, scaleMask, ranked }
                    : scaleMask != 0 ? stackalloc long[] { layer, activation, 0, 0, 0, scaleMask }
                    : activation != 0 ? stackalloc long[] { layer, activation } : stackalloc long[] { layer };
                ReadOnlySpan<float> fp = limit > 0f ? stackalloc float[] { 0f, limit } : default;
                output = step.Op(GraphOp.MoeHostExperts, operands[..count], ip, fp);
            }
            else
            {
                // A profiling load counts a resident layer's routes too (host seams count the offloaded ones): the ids are
                // read back after the run (an output costs ggml-metal its softmax / top-k fusion, on this load only).
                if (recorded)
                    step.RecordRoutes(step.Output(step.Op(GraphOp.Cont, selected), (long)k * rows), layer);   // the top-K is a view of the sort
                int down, scales = -1;
                bool exact = ExactFloatExperts(step, p);
                if (exact)
                    down = EmitExactFloatExperts(step, p, x, selected, limit, k);
                else
                {
                    int input = step.Reshape(x, hidden, 1, rows);
                    int gate = step.Op(GraphOp.MulMatId, step.Experts(p + "ffn_gate_exps.weight"), input, selected);
                    if (scaled) gate = ScaleRoutedExperts(step, gate, p + "ffn_gate_exps.scale", selected, k, rows, logits);
                    int up = step.Op(GraphOp.MulMatId, step.Experts(p + "ffn_up_exps.weight"), input, selected);
                    if (scaled) up = ScaleRoutedExperts(step, up, p + "ffn_up_exps.scale", selected, k, rows, logits);
                    int act = ClampedSwiglu(step, gate, up, limit);                                              // [ff, K, rows]
                    if (guardedDown)
                    {
                        down = UnnormalizedExpertsProduct(step, p + "ffn_down_exps.weight", act, selected, out int scale); // [hidden, K, rows]
                        if (scale >= 0) weights = step.Op(GraphOp.Mul, weights, scale);                              // [1, K, rows]
                    }
                    else
                        down = step.Op(GraphOp.MulMatId, step.Experts(p + "ffn_down_exps.weight"), act, selected);   // [hidden, K, rows]
                    scales = scaled ? GetRoutedExpertScales(step, p + "ffn_down_exps.scale", selected, k, rows, logits) : -1;
                }
                // A resident CUDA executor can fuse an MMVQ expert projection with the ordered sum
                // for token decode or a verification window. It checks the weights and kernel width.
                int fusedProjection = step.IsVerification && rows > 1 ? 2
                    : step.IsDecode && !step.RecurrentSnapshots && rows == step.Sequences && rows is >= 1 and <= 2 ? 1 : 0;
                if (fusedProjection != 0 && (_backend != BackendType.GgmlCuda || hidden != 2048 || k != 8 || scaled || exact || limit > 0f
                    || !Mesh.IsSingleDevice || step.Rank >= 0 || LayerSplitGroup != null || LayerPlacement != null
                    || AnyExpertLayerOffloaded()))
                    fusedProjection = 0;
                output = EmitExpertSum(step, down, weights, scales, hidden, k, fusedProjection);
                if (region) step.EndFused(stackalloc[] { output });
            }

            if (shared >= 0)
            {
                if (cudaOverlap)
                {
                    step.BeginFused(GraphFusion.SharedExpertJoin, stackalloc[] { shared, output, x });
                    shared = step.View2(shared, hidden, rows, hidden * sizeof(float), 0);
                    step.EndFused(stackalloc[] { shared });
                }
                if (_weights.ContainsKey(p + "ffn_gate_inp_shexp.weight"))
                {
                    // One region a backend may run as one kernel (the direct engines' shared_gate): four launches a layer
                    // otherwise (the gate's product, its sigmoid, the scale and the add).
                    int w = step.WeightAs(p + "ffn_gate_inp_shexp.weight", hidden, 1);
                    bool exactCudaGate = cudaOverlap && rows == 1 && _backend == BackendType.GgmlCuda
                        && this is Qwen4ExpRuntimeModel && Config.NumLayers == 40 && layer < Config.NumLayers;
                    step.BeginFused(GraphFusion.SharedExpertGate, stackalloc[] { output, shared, x, w },
                        exactCudaGate ? stackalloc long[] { 1 } : default);
                    int g = step.Op(GraphOp.MulMat, w, x);   // [1, rows]
                    shared = step.Op(GraphOp.Mul, shared, step.Op(GraphOp.Sigmoid, g));
                    output = step.Op(GraphOp.Add, output, shared);
                    step.EndFused(stackalloc[] { output });
                }
                else
                    output = step.Op(GraphOp.Add, output, shared);
            }
            return output;
        }

        /// <summary>Whether this step's routed experts of the layer with prefix <paramref name="p"/> take exact F32 products
        /// (<see cref="ExactFloatRowProducts"/> on an F32 stack, one device's step; a single row too: ggml-cuda runs an F32
        /// MUL_MAT_ID of one row on its TF32 MMA tiles as well).</summary>
        private bool ExactFloatExperts(GraphStep step, string p)
            => ExactFloatProductsHere
               && _stackedExpertWeights.TryGetValue(p + "ffn_gate_exps.weight", out StackedExpertWeights w) && w.GgmlType == 0 /* F32 */
               && ExactFloatRowProducts(p + "ffn_gate_exps.weight")
               && (step.Rank < 0 || _mesh.TensorParallel == 1 || RankExpertSet(p + "ffn_gate_exps.weight", step.Rank) is RankExpertStack);

        /// <summary>
        /// The routed experts of an F32 stack with every product exact (<see cref="ExactFloatRowProducts"/>): each row's K
        /// experts' matrices gathered ([in, out, K, rows]) and applied as one batched mat-vec a projection, where the expert
        /// product (ggml-cuda's MUL_MAT_ID over TF32 MMA tiles, Metal's and Vulkan's over F16 tiles) rounds its operands. The
        /// gathered matrices cost rows x K x in x out floats: an F32 stack is a test fixture's (real checkpoints quantize their
        /// experts). [hidden, K, rows], before the route weights.
        /// </summary>
        private int EmitExactFloatExperts(GraphStep step, string p, int x, int selected, float limit, int k)
            => EmitExactFloatExpertDown(step, p, EmitExactFloatExpertActivations(step, p, x, selected, limit, k), selected, k);

        /// <summary>The gate and up halves of <see cref="EmitExactFloatExperts"/>: each row's <paramref name="k"/> experts' (clamped)
        /// SwiGLU [ff, K, rows] (a tensor-parallel rank's: its width share).</summary>
        private int EmitExactFloatExpertActivations(GraphStep step, string p, int x, int selected, float limit, int k)
        {
            int rows = step.Rows;
            long hidden = Config.HiddenSize;
            // Each row's input once per expert: [hidden, 1, K, rows].
            int one = step.Reshape(step.Cont(x), hidden, 1, 1, rows), input = one;
            for (int j = 1; j < k; j++) input = step.Op(GraphOp.Concat, new[] { input, one }, new long[] { 2 });
            long ff = ExactExpertShape(step, p + "ffn_gate_exps.weight").Ne1;
            int gate = step.Reshape(step.Op(GraphOp.MulMat, GatheredExpertMatrices(step, p + "ffn_gate_exps.weight", selected, k), input), ff, k, rows);
            int up = step.Reshape(step.Op(GraphOp.MulMat, GatheredExpertMatrices(step, p + "ffn_up_exps.weight", selected, k), input), ff, k, rows);
            return step.Reshape(step.Cont(ClampedSwiglu(step, gate, up, limit)), ff, k, rows);
        }

        /// <summary>The down half of <see cref="EmitExactFloatExperts"/> over the activations <paramref name="act"/> [ff, K, rows]:
        /// [out, K, rows] (the hidden size; a rank's share of it in the gathered layout, its partial over its width otherwise).</summary>
        private int EmitExactFloatExpertDown(GraphStep step, string p, int act, int selected, int k)
        {
            int rows = step.Rows;
            var (ne0, ne1, _) = ExactExpertShape(step, p + "ffn_down_exps.weight");
            int input = step.Reshape(step.Cont(act), ne0, 1, k, rows);
            return step.Reshape(step.Op(GraphOp.MulMat, GatheredExpertMatrices(step, p + "ffn_down_exps.weight", selected, k), input), ne1, k, rows);
        }

        /// <summary>A stacked expert weight's per-expert shape [ne0, ne1] and count: a tensor-parallel rank's slices of every expert
        /// ([ne0, ne1 / T] gate and up; [ne0 / T, ne1] down, or [ne0, ne1 / T] in the gathered layout).</summary>
        private (long Ne0, long Ne1, long Experts) ExactExpertShape(GraphStep step, string name)
        {
            if (step.Rank >= 0 && _mesh.TensorParallel > 1 && RankExpertSet(name, step.Rank) is RankExpertStack own)
                return (own.Ne0, own.Ne1, own.Ne2);
            StackedExpertWeights w = _stackedExpertWeights[name];
            return (w.PerExpertNe0, w.PerExpertNe1, w.NumExperts);
        }

        /// <summary>Each row's <paramref name="k"/> experts' matrices of <paramref name="name"/> gathered: [ne0, ne1, K, rows].</summary>
        private int GatheredExpertMatrices(GraphStep step, string name, int selected, int k)
        {
            int rows = step.Rows;
            int ids = FlatRoutes(step, selected, k);                                                       // I32 [K rows]
            var (ne0, ne1, experts) = ExactExpertShape(step, name);
            int table = step.Reshape(step.Experts(name), ne0 * ne1, experts);
            return step.Reshape(step.Op(GraphOp.GetRows, table, ids), ne0, ne1, k, rows);
        }

        private bool TryGetUnscaledQuantizedWeight(string name, out QuantizedWeight weight)
            => _quantWeights.TryGetValue(name, out weight) && weight.Scale == 1.0f;

        /// <summary>Whether a MoE layer's routed experts carry per-expert outer scales: NVFP4 sidecar vectors of one value an
        /// expert beside the gate, up or down stack (<see cref="ScaleRoutedExperts"/>).</summary>
        private protected bool HasRoutedExpertScales(int layer)
        {
            string p = LayerName(layer, "");
            return IsRoutedExpertScaleVector(p + "ffn_gate_exps.scale") || IsRoutedExpertScaleVector(p + "ffn_up_exps.scale")
                || IsRoutedExpertScaleVector(p + "ffn_down_exps.scale");
        }

        private bool IsRoutedExpertScaleVector(string name)
            => _numExperts > 0 && _weights.TryGetValue(name, out Tensor vector) && vector.ElementCount() == _numExperts;

        /// <summary>
        /// An expert product [n, K, rows] times each selected expert's outer scale, where the stack carries one. NVFP4 experts
        /// (llama.cpp's conversion of a ModelOpt checkpoint) keep ModelOpt's weight_scale_2 as a per-expert F32 vector beside
        /// the stack ("&lt;stack&gt;.scale", [E]), applied to the gate's and the up's products before the GLU and to the down's
        /// before the routing weight, as llama.cpp's build_moe_ffn does. On the GGML backends the scales take that function's
        /// form, the [1, E] vector repeated over the rows and gathered by the ids the product read: ggml-cuda runs it inside
        /// the product's kernel, and with the gate's and the up's inside its fused gate/up/GLU kernel.
        /// </summary>
        private int ScaleRoutedExperts(GraphStep step, int product, string name, int selected, int k, int rows, int logits)
        {
            int scales = GetRoutedExpertScales(step, name, selected, k, rows, logits);
            return scales >= 0 ? step.Op(GraphOp.Mul, product, scales) : product;
        }

        private int GetRoutedExpertScales(GraphStep step, string name, int selected, int k, int rows, int logits)
        {
            if (!IsRoutedExpertScaleVector(name)) return -1;
            if (IsGgmlBackend)
            {
                int table = step.Op(GraphOp.Repeat, step.Reshape(step.Weight(name), 1, _numExperts, 1),
                    step.Reshape(logits, 1, _numExperts, rows));                                                 // [1, E, rows]
                return step.Op(GraphOp.GetRows, table, selected);                                              // [1, K, rows]
            }
            int ids = FlatRoutes(step, selected, k);
            return step.Reshape(step.Op(GraphOp.GetRows, step.Reshape(step.Weight(name), 1, _numExperts), ids), 1, k, rows);
        }

        /// <summary>Why a layer whose experts carry outer scales cannot run at a host seam (<see cref="RefuseHostServedExpertScales"/>).</summary>
        private string HostServedExpertScalesRefusal(int layer)
            => $"{Config.Architecture}: layer {layer} uses per-expert NVFP4 scales. " +
               "Use a GGML backend for host-served layers with these scales (--n-cpu-moe, --cpu-moe, or expert tiering).";

        /// <summary>Whether this family's MoE layers are the shared emission's (<see cref="EmitMoe"/>), whose per-expert
        /// <c>.scale</c> vectors are NVFP4 outer scales. A family with its own expert recipe (<see cref="EmitFeedForward(GraphStep, int, int)"/>
        /// overridden: Gemma 4's down scale, Nemotron's and Inkling 2's NVFP4 scales, GPT-OSS, Raon) applies its own and says
        /// false.</summary>
        protected virtual bool SharedMoeEmission => true;

        /// <summary>A load whose plan puts an NVFP4-scaled expert layer on the host is refused before its first step, not at it.</summary>
        private protected void RefuseHostServedExpertScales()
        {
            if (IsGgmlBackend || !SharedMoeEmission || !_anyMoe || GraphExecutor?.Capabilities.HostExperts != true) return;
            for (int l = 0; l < Config.NumLayers; l++)
                if (_moeLayer[l] && OwnsLayer(l) && IsExpertLayerOffloaded(l) && HasRoutedExpertScales(l))
                    throw new NotSupportedException(HostServedExpertScalesRefusal(l));
        }

        // ---------------------------------------------------------------- the step

        /// <summary>Cells the attention window of <paramref name="rows"/> rows of a sequence grows by, the executor's
        /// (<see cref="GraphCapabilities.DecodeWindowRows"/>; <see cref="GraphCapabilities.ChunkWindowRows"/> for more rows than a kept
        /// step has) or the family's: a kept step moves on within one bucket, so every step width is traced and built again at a
        /// bucket's end. An attention the executor runs as one node of its own (<see cref="IGraphExecutor.TakesStepAttention"/>) is
        /// planned for the whole cache: neither this nor TS_DECODE_WINDOW_ROWS applies to it.</summary>
        private int WindowStep(int rows)
        {
            if (DecodeWindowRowsForTests > 0) return DecodeWindowRowsForTests;
            if (DecodeWindowRowsOverride > 0) return DecodeWindowRowsOverride;
            if (GraphExecutor?.Capabilities is not { } caps) return DecodeWindowRows(256);
            return DecodeWindowRows(rows > SmallChunkRows && caps.ChunkWindowRows > 0 ? caps.ChunkWindowRows : caps.DecodeWindowRows);
        }

        /// <summary>Tests: a bucket small enough that a short run crosses its end; 0 = the executor's.</summary>
        internal int DecodeWindowRowsForTests { get; set; }

        /// <summary>The bucket a decode row's or verify window's attention window is padded to, given the executor's
        /// (<paramref name="executorRows"/>): a family whose attention finds its keys from the positions may take wider
        /// buckets, so its kept steps are traced again less often. Default: the executor's.</summary>
        protected virtual int DecodeWindowRows(int executorRows) => executorRows;

        /// <summary>TS_DECODE_WINDOW_ROWS: the bucket for every model (experiments).</summary>
        private static readonly int DecodeWindowRowsOverride = int.TryParse(Environment.GetEnvironmentVariable("TS_DECODE_WINDOW_ROWS"), out int rows) && rows > 0
            ? rows : 0;

        /// <summary>
        /// Whether a decode row's or verify window's padded attention window is its slot's whole capacity: where the executor's
        /// kernels compute from the written length what the bucket window around it computes
        /// (<see cref="IGraphExecutor.AttendsCapacityWindows"/>), so the step's graph is the same at every position of the slot and
        /// one recorded step of a width replays at all of them. Bucket windows had made a new graph - a trace, a compile and a
        /// recording, 25-100 ms - every <see cref="WindowStep"/> positions and for every verify width (and a batched step
        /// whenever any of its sequences crossed one). Only the steps that are kept and recorded (every sequence the same rows, up
        /// to <see cref="MaxAdvancedWindowRows"/>, no more sequences than the recorder batches): the others run as they are
        /// traced, and a capacity's mask is filled, widened and classified on the host at every run of them.
        /// </summary>
        private bool CapacityWindow(GraphStep step, int keyDim, int valueDim, int kvType)
        {
            int[] counts = step.Counts;
            if (counts[0] > MaxAdvancedWindowRows || !Array.TrueForAll(counts, c => c == counts[0]) || keyDim != valueDim
                || CapacityWindowsDisabledForTests || GraphExecutor?.AttendsCapacityWindows(keyDim, kvType) != true)
                return false;
            return step.Sequences == 1 || (GraphExecutor is IDecodeCaptureExecutor recorder && step.Sequences <= recorder.MaxRecordedSequences);
        }

        /// <summary>The cells of the window that rows written by index attend, those up to cell <paramref name="end"/> of a cache of
        /// <paramref name="cells"/>: the whole cache (<see cref="CapacityWindow"/>), or whole buckets of <paramref name="bucket"/>.</summary>
        private static int WindowEnd(int end, int cells, int bucket, bool capacity)
            => capacity ? cells : Math.Min(cells, (end + bucket - 1) / bucket * bucket);

        /// <summary>Tests: short chunks attend the bucket window around their length, as before capacity windows.</summary>
        internal bool CapacityWindowsDisabledForTests { get; set; }

        /// <summary>
        /// Tests and the F32 reference tool (eng/validation/MuseGlimmerF32Reference): the model's step programs keep their
        /// block-format products' activations in F32 (<see cref="GraphProgram.FloatProducts"/>). On the managed backend each such
        /// product then multiplies the weight's exactly dequantized values by F32 rows, the arithmetic of a per-op path that
        /// dequantized its weights at load, instead of the managed kernels' integer dot over quantized activations. Set it before
        /// the model's first step: a step's program is built with the flag it has then.
        /// </summary>
        internal bool FloatProductsForTests { get; set; }

        private readonly Dictionary<IAllocator, IGraphExecutor> _graphExecutors = new(ReferenceEqualityComparer.Instance);

        /// <summary>The backend's graph executor plugin for the current stage's allocator, or null. An executor that binds
        /// leaves by object (direct CUDA) allocates its per-run tensors on its allocator's device, so each stage of a
        /// layer split runs on its own (one for stage 0's GPU read stage 1's tensors from the wrong device); GGML's
        /// executor is one per backend and switches ranks itself, so every stage gets the same one.</summary>
        protected IGraphExecutor GraphExecutor => ExecutorFor(_allocator);

        /// <summary>The executor of <paramref name="allocator"/>'s device: what a stage's state binds its device copies
        /// through (a layer split's states live on their stage's device whichever stage is current).</summary>
        protected IGraphExecutor ExecutorFor(IAllocator allocator)
        {
            if (allocator == null) return null;
            if (!_graphExecutors.TryGetValue(allocator, out IGraphExecutor executor))
                _graphExecutors[allocator] = executor = GraphExecutors.For(allocator);
            return executor;
        }

        /// <summary>
        /// Each device's tensor executor loads the kernel modules its first steps would load (<see cref="IGraphExecutor.PreloadKernels"/>)
        /// on a thread of its own, started before the weights go resident and joined after them (<see cref="JoinKernelPreload"/>).
        /// One node's devices only; not GGML's executor (one for every rank, nothing of its own loaded lazily). Null where there is
        /// nothing to start.
        /// </summary>
        private System.Threading.Tasks.Task StartKernelPreload()
        {
            if (IsGgmlBackend || _mesh == null || LayerSplitGroup != null || _tpGroup?.NodeCount > 1)
                return null;
            var executors = new List<IGraphExecutor>();
            for (int s = 0; s < _mesh.Stages; s++)
                for (int r = 0; r < _mesh.TensorParallel; r++)
                    if (ExecutorFor(_mesh.Allocator(s, r)) is { } executor && !executors.Contains(executor))
                        executors.Add(executor);
            if (executors.Count == 0)
                return null;
            bool experts = _anyMoe;
            var loads = new System.Threading.Tasks.Task[executors.Count];
            for (int i = 0; i < executors.Count; i++)
            {
                IGraphExecutor executor = executors[i];
                loads[i] = System.Threading.Tasks.Task.Factory.StartNew(() => executor.PreloadKernels(experts), System.Threading.CancellationToken.None,
                    System.Threading.Tasks.TaskCreationOptions.LongRunning, System.Threading.Tasks.TaskScheduler.Default);
            }
            return System.Threading.Tasks.Task.WhenAll(loads);
        }

        /// <summary>Each stage's first device's executor (tests).</summary>
        internal IGraphExecutor[] StageExecutorsForTests()
        {
            var executors = new IGraphExecutor[_mesh?.Stages ?? 1];
            for (int s = 0; s < executors.Length; s++) executors[s] = _mesh == null ? GraphExecutor : ExecutorFor(_mesh.Allocator(s, 0));
            return executors;
        }

        /// <summary>Wait for <see cref="StartKernelPreload"/>'s loads: a failure is the load's, unless <paramref name="quiet"/> (the
        /// load already failed and is unwinding).</summary>
        private static void JoinKernelPreload(System.Threading.Tasks.Task kernels, bool quiet = false) => JoinWeightPrefault(kernels, quiet);

        /// <summary>Bytes of one row of <paramref name="ne0"/> elements of a ggml type.</summary>
        private protected static long RowBytes(int type, long ne0) => type switch
        {
            GraphFormat.F32 => ne0 * 4,
            GraphFormat.F16 => ne0 * 2,
            GraphFormat.Q8_0 => ne0 / 32 * 34,
            GraphFormat.Q4_0 => ne0 / 32 * 18,
            _ => throw new ArgumentException($"no row size for ggml type {type}"),
        };

        /// <summary>
        /// One step's graph as a trace: branch code emits nodes here (no native calls), the trace
        /// carries a signature over everything that shapes the graph - ops, parameters, extents and
        /// the bound host pointers - and is built natively only when no cached graph has that
        /// signature. Per-run inputs (activations, positions, masks, write indices) are not part
        /// of the signature; their values ride the run. The family-neutral emission (ops, views,
        /// regions, plain inputs, runs) is the shared <see cref="GraphEmitter"/>'s; a step adds the
        /// model's weights, slots, caches, positions and masks, and advancing a decode step.
        /// </summary>
        protected sealed partial class GraphStep : GraphEmitter
        {
            private readonly StandardDecoderModel _m;
            private readonly Dictionary<string, int> _weights = new(StringComparer.Ordinal);
            private readonly Dictionary<Tensor, int> _states = new(ReferenceEqualityComparer.Instance);
            // Causal masks by what fills them: every attention layer reads its sequence's. A step of several sequences had kept
            // one mask, which each sequence's evicted, so every layer emitted every sequence's again (a 2048-row chunk's 67M
            // values at 32K keys built 16 times in a step that carried other requests' decode rows).
            private readonly Dictionary<(int Start, int Count, int Floor), int> _causalMasks = new();
            private readonly Dictionary<(int Window, int Start, int Count, int Sequence), int> _chunkMasks = new();
            // A chunk's write rows by (start, count): a step writes every sequence's chunk by index on executors that take
            // indexed cache writes at any width, and start * 64 + count had named (0, 2048) and (31, 64) alike.
            private readonly Dictionary<(int Start, int Count, int Sequence, int Ring), int> _writeIndex = new();

            private readonly bool _record;

            internal GraphStep(StandardDecoderModel model, int rows, Slot[] slots, int[] first, int[] counts, int[] starts,
                bool decode, bool snapshots, bool record)
                : base(record, model.FloatProductsForTests)
            {
                // An explicit precision choice applies to every step, and to both FP4 types (NVFP4 and MXFP4: ggml runs
                // both W4A4 on Blackwell); without one, decode-size steps take 8-bit activations on both
                // (DecodeRowsTakeQ8Fp4Activations) and prompt chunks ggml's W4A4 where the device supports it. A family's
                // native FP4 batched decode (UseNativeFp4BatchedDecode: one token per lane, no verification states) keeps
                // the block-scaled FP4 activations it opted into.
                bool nativeFp4Batch = model.UseNativeFp4BatchedDecode && !model._rankGraphs && model._mesh.Stages == 1 &&
                    decode && !snapshots && rows == counts.Length && rows is >= 9 and <= 16;
                if (model.Q8Fp4ActivationsOnGgml || (!nativeFp4Batch && model.AppliesNvfp4PromptActivationsOnGgml &&
                    DecodeRowsTakeQ8Fp4Activations(model._backend, counts, model._tracingWideVerify)))
                {
                    MarkQ8Nvfp4Activations();
                    MarkQ8Mxfp4Activations();
                }
                // A family's opt-in to ggml-cuda's fusions' allocation dependencies (GgmlCudaBackendFusions).
                if (model._backend == BackendType.GgmlCuda && model.GgmlCudaBackendFusions) MarkBackendFusions();
                // A decode step or verify window under the row-invariant steps (GraphRequest.RowSteps).
                if (model._tracingRowSteps) MarkRowSteps();
                // INT4 weights quantized in groups of 256 take the INT8 activations they were trained with. A drafter's steps
                // too: Muse-Glimmer 1.5's was trained with 16-bit activations, and drafts as well with 8 (accepted drafts of
                // six 384-token replies on ggml_metal: 1,559 against 1,536), 20.4 ms a block instead of 28.4 (M5 Pro).
                if (model.GroupedInt4Weights) MarkTokenInt8Activations();
                if (model.GroupsRowProducts) MarkGroupedRowProducts();
                RecurrentSnapshots = snapshots;
                _m = model;
                _record = record;
                Rows = rows;
                Slots = slots;
                First = first;
                Counts = counts;
                Starts = starts;
                IsDecode = decode;
                VisionRows = model.VisionRowsOfStep(rows, slots.Length);
                InjectedRows = model.InjectedRowsOfStep(rows, slots.Length);
                CarriesMedia = VisionRows != null || InjectedRows != null;
                BlockRows = model._blockRowsStep;
                Branches = model._windowTree != null;
            }

            /// <summary>Each sequence's rows attend each other in both directions, on every layer (DiffusionGemma's canvas:
            /// <see cref="RunBlockRows"/>), and a sliding-window layer's rows all read the window of the sequence's first row.</summary>
            internal bool BlockRows { get; }

            /// <summary>The step's rows whose masks <see cref="MediaRowAttention"/> opens (vision rows, or every media row), one
            /// sequence's, or null (also once the rows are pruned, <see cref="PruneToLastRows"/>).</summary>
            internal bool[] VisionRows { get; private set; }

            /// <summary>The step is the forward that carries media rows (<see cref="VisionRows"/> or <see cref="InjectedRows"/>
            /// when it was made): what it emits follows them, so it is never run again at other positions
            /// (<see cref="Advanceable"/>).</summary>
            internal bool CarriesMedia { get; }

            /// <summary>The step's media rows for the family's stream input (StreamInputReadsMediaRows), one sequence's, or
            /// null.</summary>
            internal bool[] InjectedRows { get; private set; }

            /// <summary>Open, in a mask of sequence <paramref name="sequence"/>'s rows [<paramref name="width"/>, count], the cells
            /// the step's media rows read past the causal pattern (<see cref="VisionRows"/>, <see cref="MediaAttention"/>), or a
            /// block step's (<see cref="BlockRows"/>); <paramref name="column"/> maps a key position to its column (-1: not in
            /// the mask).</summary>
            /// <param name="fullAttention">The mask is a full-attention layer's; else a sliding-window layer's, whose band is
            /// already in it.</param>
            private void OpenMediaCells(ushort[] mask, int width, int start, int count, int sequence, Func<int, int> column, bool fullAttention)
            {
                if (BlockRows)
                {
                    // Every row of the sequence reads every other (any sequence of the step: each has its own mask).
                    for (int k = 0; k < count; k++)
                    {
                        int c = column(start + k);
                        if (c < 0 || c >= width) continue;
                        for (int q = 0; q < count; q++) mask[q * width + c] = 0;
                    }
                    return;
                }
                if (VisionRows == null || sequence > 0) return;
                OpenMediaRows(mask, width, start, count, VisionRows, _m.MediaAttentionInEffect, fullAttention, column);
            }

            /// <summary>
            /// Open, in a mask [<paramref name="width"/>, <paramref name="count"/>] of rows at positions <paramref name="start"/> on
            /// that already holds its layer's causal pattern (a sliding-window layer's with its band), the cells
            /// <paramref name="attention"/> adds for the marked rows <paramref name="rows"/>.
            /// <see cref="MediaAttention.SlidingLayers"/>: on a sliding layer, for each block (a run of consecutive marked rows),
            /// the later rows of the query's block: AND(sliding_window, OR(causal, blockwise)) leaves the keys before the query
            /// to the band, and a later key is inside every window. <see cref="MediaAttention.EveryLayerJointly"/>: every marked
            /// row for every marked row, on both layer kinds.
            /// </summary>
            internal static void OpenMediaRows(ushort[] mask, int width, int start, int count, bool[] rows,
                MediaAttention attention, bool fullAttention, Func<int, int> column)
            {
                if (attention == MediaAttention.EveryLayerJointly)
                {
                    for (int k = 0; k < count; k++)
                    {
                        if (!rows[k]) continue;
                        int c = column(start + k);
                        if (c < 0 || c >= width) continue;
                        for (int q = 0; q < count; q++)
                            if (rows[q]) mask[q * width + c] = 0;
                    }
                    return;
                }
                if (attention != MediaAttention.SlidingLayers || fullAttention) return;
                for (int from = 0; from < count; from++)
                {
                    if (!rows[from]) continue;
                    int to = from + 1;
                    while (to < count && rows[to]) to++;
                    // The block's rows [from, to): each later key's column, for the rows before it.
                    for (int k = from + 1; k < to; k++)
                    {
                        int c = column(start + k);
                        if (c < 0 || c >= width) continue;
                        for (int q = from; q < k; q++) mask[q * width + c] = 0;
                    }
                    from = to;
                }
            }

            /// <summary>Whether a full-attention layer's mask of this step opens cells past the causal pattern (block rows, or
            /// media rows that read each other on every layer): such a mask has host values, never an executor's causal pattern.</summary>
            internal bool OpensFullAttentionCells => BlockRows || (VisionRows != null && _m.MediaAttentionInEffect == MediaAttention.EveryLayerJointly);

            /// <summary>Tests: the mask sequence <paramref name="sequence"/> reads in <paramref name="layer"/>
            /// (<see cref="AttentionMasksForTests"/>).</summary>
            internal void TraceAttentionMask(int layer, int sequence, int mask, int keys, AttentionKeys layout)
            {
                if (_m.AttentionMasksForTests is not { } traces) return;
                ushort[] values = _maskValues != null && _maskValues.TryGetValue(mask, out ushort[] kept) ? kept : null;
                traces.Add(new AttentionMaskTrace(layer, sequence, layout.FirstPosition, layout.Ring, layout.RowStart, layout.Rows, keys, values));
            }

            internal Slot[] Slots { get; }

            private Dictionary<(int Layer, int Sequence), SharedKvOperands> _sharedKv;

            /// <summary>Keep what <paramref name="layer"/> attended for sequence <paramref name="sequence"/>, for the layers that
            /// share its cache (<see cref="KvSourceLayer"/>).</summary>
            internal void KeepSharedKv(int layer, int sequence, SharedKvOperands operands)
                => (_sharedKv ??= new())[(layer, sequence)] = operands;

            /// <summary>What <paramref name="layer"/> attended for sequence <paramref name="sequence"/> in this step, or null.</summary>
            internal SharedKvOperands? SharedKv(int layer, int sequence)
                => _sharedKv != null && _sharedKv.TryGetValue((layer, sequence), out SharedKvOperands kv) ? kv : null;

            /// <summary>The tensor-parallel rank whose shard this step traces (its weights' shards, caches, states and
            /// device), or -1: the model's own weights (one device or a stage).</summary>
            internal int Rank { get; init; } = -1;

            /// <summary>The rank's index into per-rank arrays (0 without a rank).</summary>
            internal int RankIndex => Rank < 0 ? 0 : Rank;

            /// <summary>A prompt chunk's masks shared by the ranks of one ranked step, in reused buffers
            /// (<see cref="RankedStepMasks"/>): every rank's mask has the same values and a chunk's never change (never replayed,
            /// advanced or recorded). Null: the step makes its own.</summary>
            internal RankedStepMasks SharedChunkMasks { get; set; }

            /// <summary>The attention returns what its output projection reads (the rank's share, before the projection): the
            /// block's walk gathers the shares over the ranks and projects the rank's output rows (the gathered layout).</summary>
            internal bool DefersOutputProjection { get; set; }

            /// <summary>Ranks the step's heads and widths are split over (1 without a rank): the stage's tensor-parallel degree, or
            /// a multi-node group's global degree (this process holding ranks [<see cref="ShardRank"/> - Rank, + its local ranks)).</summary>
            public int Degree => Rank < 0 ? 1 : _m._shardDegree;

            /// <summary>The step's rank among every rank its weights are sharded over (its local rank plus a multi-node group's
            /// offset of this process's first rank); 0 without a rank.</summary>
            public int ShardRank => Rank < 0 ? 0 : _m._shardRankOffset + Rank;

            public int Rows { get; private set; }
            public int Sequences => Slots.Length;
            public int[] First { get; private set; }
            public int[] Counts { get; private set; }
            public int[] Starts { get; private set; }

            /// <summary>Whether the layers traced from here on run each sequence's last row only (<see cref="PruneToLastRows"/>).</summary>
            internal bool RowsPruned { get; private set; }

            /// <summary>Each sequence's rows before <see cref="PruneToLastRows"/> (the rows of the masks and operands kept from the
            /// layers before it); the step's <see cref="Counts"/> until then.</summary>
            internal int[] UnprunedCounts { get; private set; }

            /// <summary>
            /// From here on the step traces each sequence's last row only (<see cref="PrunesKvSharedRows"/>): one row a sequence,
            /// at its last position. The stream must be cut to those rows first (<see cref="EmitLastRows"/>), and a layer that reads
            /// a mask or operands kept from before takes their last rows (<see cref="LastMaskRow"/>). Prompt steps only: a decode
            /// step's inputs advance in place.
            /// </summary>
            internal void PruneToLastRows() => PruneToTailRows(null);

            /// <summary>
            /// From here on the step traces each sequence's last <paramref name="keep"/>[s] rows (null: one row a sequence), at
            /// their positions: <see cref="PruneToLastRows"/>, and a row replay's cut (<see cref="RowReplay"/>). Values made
            /// before over every row are cut to the kept rows with <see cref="KeptRowsOf"/>. Prompt steps only: a decode step's
            /// inputs advance in place.
            /// </summary>
            internal void PruneToTailRows(int[] keep)
            {
                if (RowsPruned) throw new InvalidOperationException("The step's rows are pruned already.");
                if (IsDecode) throw new InvalidOperationException("A decode step's rows advance in place and are not pruned.");
                int n = Sequences, total = 0;
                var first = new int[n];
                var counts = new int[n];
                var starts = new int[n];
                for (int s = 0; s < n; s++)
                {
                    int k = keep == null ? 1 : keep[s];
                    if (k < 1 || k > Counts[s])
                        throw new ArgumentOutOfRangeException(nameof(keep), $"sequence {s} keeps {k} of its {Counts[s]} rows");
                    first[s] = total;
                    counts[s] = k;
                    starts[s] = Starts[s] + Counts[s] - k;
                    total += k;
                }
                var positions = new int[total];
                for (int s = 0; s < n; s++)
                    for (int i = 0; i < counts[s]; i++) positions[first[s] + i] = PositionValues[First[s] + Counts[s] - counts[s] + i];
                UnprunedCounts = Counts;
                UnprunedFirst = First;
                UnprunedRows = Rows;
                Rows = total;
                First = first;
                Counts = counts;
                Starts = starts;
                VisionRows = null;
                InjectedRows = null;
                SetPositions(positions);
                RowsPruned = true;
            }

            /// <summary>Each sequence's first row before <see cref="PruneToTailRows"/>; null until then.</summary>
            internal int[] UnprunedFirst { get; private set; }

            /// <summary>The step's rows before <see cref="PruneToTailRows"/> (its <see cref="Rows"/> until then).</summary>
            internal int UnprunedRows { get; private set; }

            /// <summary>
            /// <paramref name="x"/> [<paramref name="width"/>, rows as before <see cref="PruneToTailRows"/>] cut to the rows the step
            /// keeps (each sequence's last ones, in sequence order): a view for one sequence, a gather for several.
            /// </summary>
            internal int KeptRowsOf(int x, long width)
            {
                if (!RowsPruned) throw new InvalidOperationException("The step's rows are not pruned.");
                const long f = sizeof(float);
                if (Sequences == 1)
                    return View2(x, width, Counts[0], width * f, (long)(UnprunedFirst[0] + UnprunedCounts[0] - Counts[0]) * width * f);
                var rows = new int[Rows];
                for (int s = 0; s < Sequences; s++)
                    for (int i = 0; i < Counts[s]; i++) rows[First[s] + i] = UnprunedFirst[s] + UnprunedCounts[s] - Counts[s] + i;
                return Op(GraphOp.GetRows, x, ConstantInputI32(rows, Rows));
            }

            /// <summary>
            /// A row replay over this step (<see cref="RowReplay"/>): per sequence the first position of its call the replay
            /// layers compute (-1: every position); null when no sequence of the step replays.
            /// </summary>
            internal int[] ReplayStarts { get; set; }

            /// <summary>The rows each sequence keeps from the replay layer on (see <see cref="ReplayStarts"/>).</summary>
            internal int[] ReplayKeep { get; set; }

            /// <summary>The first position sequence <paramref name="sequence"/>'s replay layers compute in this step's call, or -1.</summary>
            internal int ReplayStartOf(int sequence) => ReplayStarts == null ? -1 : ReplayStarts[sequence];

            /// <summary>Structural causal masks (no host values) of this step and their geometry, for <see cref="LastMaskRow"/>.</summary>
            private Dictionary<int, (int Window, int Start, int Count, int Sequence)> _structuralMasks;

            /// <summary>The host values of this step's mask inputs, for <see cref="LastMaskRow"/>.</summary>
            private Dictionary<int, ushort[]> _maskValues;

            /// <summary>The last-row masks <see cref="LastMaskRow"/> made, by the mask they were cut from.</summary>
            private Dictionary<int, int> _lastRowMasks;

            private int KeepMaskValues(int node, ushort[] values)
            {
                (_maskValues ??= new())[node] = values;
                return node;
            }

            /// <summary>
            /// The last query row [<paramref name="keys"/>, 1] of <paramref name="mask"/> ([keys, <paramref name="count"/>] F16, a mask
            /// of sequence <paramref name="sequence"/> made before <see cref="PruneToLastRows"/>), as an input of its own: the mask's
            /// last row of values (every cell a media or block row opened in it included), or for a structural causal mask (no host
            /// values) its last row's own mask. Not a view: the tensor executors hold F16 masks as F32, which a view's F16 offsets
            /// would not address.
            /// </summary>
            internal int LastMaskRow(int mask, int keys, int count, int sequence)
            {
                if (mask < 0 || count <= 1) return mask;
                if (_lastRowMasks != null && _lastRowMasks.TryGetValue(mask, out int made)) return made;
                if (_structuralMasks != null && _structuralMasks.TryGetValue(mask, out var m))
                    made = ChunkMask(m.Window, m.Start + m.Count - 1, 1, m.Sequence);
                else if (_maskValues != null && _maskValues.TryGetValue(mask, out ushort[] values) && values.LongLength >= (long)keys * count)
                {
                    var row = new ushort[keys];
                    Array.Copy(values, (long)(count - 1) * keys, row, 0, keys);
                    made = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { keys, 1 }, IntPtr.Zero, 0);
                    AddInput(made, Pin(row), row.LongLength * sizeof(ushort));
                }
                else
                    throw new InvalidOperationException($"No values of the {keys} x {count} mask {mask} to take its last row from.");
                (_lastRowMasks ??= new())[mask] = made;
                return made;
            }

            /// <summary>A kept decode step gets its own positions (the caller's array is the step's it ran for; stages
            /// share it), which <see cref="TryAdvance"/> moves on.</summary>
            internal void OwnPositions() => Starts = (int[])Starts.Clone();
            /// <summary>Every sequence forwards a short chunk (the graph may be replayed).</summary>
            public bool IsDecode { get; }
            /// <summary>The step forwards prompt tokens (<see cref="GraphRequest.PromptChunks"/>): a sequence's attention over more
            /// than <see cref="SmallChunkRows"/> rows is marked as its prompt chunk's. Draft steps never set it.</summary>
            internal bool PromptChunks { get; set; }
            /// <summary>Keep the recurrent state after every row (a verify window).</summary>
            public bool RecurrentSnapshots { get; }
            /// <summary>Advisory initial allocation for the snapshot buffers. The step still executes its own row counts.</summary>
            internal int InitialVerifySnapshotCapacity { get; set; }
            /// <summary>A verify window, excluding short prompt chunks that also save recurrent states.</summary>
            public bool IsVerification => RecurrentSnapshots && !_m._promptScope;
            /// <summary>Cache rows below this are masked out (a draft layer that resumed after a gap).</summary>
            public int AttentionFloor { get; init; }
            /// <summary>Each sequence's floor in place of <see cref="AttentionFloor"/> (a batched draft step's lanes, whose
            /// layers resumed at different rows); null: <see cref="AttentionFloor"/> for every sequence.</summary>
            public int[] AttentionFloors { get; init; }
            /// <summary>The attention floor of sequence <paramref name="sequence"/> (-1: <see cref="AttentionFloor"/>).</summary>
            public int FloorOf(int sequence)
                => AttentionFloors != null && (uint)sequence < (uint)AttentionFloors.Length ? AttentionFloors[sequence] : AttentionFloor;
            /// <summary>Token positions [rows] (I32).</summary>
            public int Positions { get; private set; } = -1;
            /// <summary>The positions' values (row order).</summary>
            public int[] PositionValues { get; private set; }
            internal bool Rejected { get; private set; }

            /// <summary>The state leaves the step binds, in the order its plan binds them (<see cref="GraphEmitter.StructuralSignature"/>
            /// leaves their identities out).</summary>
            internal IReadOnlyList<Tensor> StateLeaves => _stateOrder;
            private readonly List<Tensor> _stateOrder = new();

            // ---- tracing

            /// <summary>The model's executor, read where a leaf's binding depends on it (a layer split's stage sets it).</summary>
            protected override IGraphExecutor Executor => _m.GraphExecutor;

            private new int Leaf(GraphLeafRole role, int type, ReadOnlySpan<long> ne, IntPtr data, long bytes, object handle = null)
                => _b.Leaf(role, type, ne, data, bytes, handle);

            /// <summary>Output <paramref name="output"/> holds layer <paramref name="layer"/>'s top-K expert ids (I32).</summary>
            internal void RecordRoutes(int output, int layer) => (_routes ??= new()).Add((output, layer));

            private List<(int Output, int Layer)> _routes;

            /// <summary>The route outputs this emission recorded (null: none).</summary>
            internal (int Output, int Layer)[] Routes => _routes?.ToArray();

            /// <summary>Tests: outputs <paramref name="ids"/> and <paramref name="scores"/> hold layer <paramref name="layer"/>'s
            /// routes and router scores (<see cref="EmitDeviceRoutes"/>).</summary>
            internal void RecordRouteOutputs(int layer, int ids, int scores) => (_routeOutputs ??= new()).Add((layer, ids, scores));

            private List<(int Layer, int Ids, int Scores)> _routeOutputs;

            /// <summary>The outputs <see cref="RecordRouteOutputs"/> recorded (null: none).</summary>
            internal (int Layer, int Ids, int Scores)[] RouteOutputs => _routeOutputs?.ToArray();

            // ---- leaves

            /// <summary>A model weight by name: quantized (its device-cache key) or F32.</summary>
            public int Weight(string name)
            {
                if (_weights.TryGetValue(name, out int node)) return node;
                if (Rank >= 0 && _m._tpQuantWeights.TryGetValue(name, out QuantizedWeight[] shards))
                {
                    QuantizedWeight shard = shards[Rank];
                    long[] ne = { shard.Ne0, shard.Ne1 };
                    node = Leaf(GraphLeafRole.Weight, shard.GgmlType, ne, shard.CacheKey != IntPtr.Zero ? shard.CacheKey : shard.Data,
                        shard.RawBytes, shard);
                }
                else if (Rank >= 0 && _m._tpWeights.TryGetValue(name, out Tensor[] tensors))
                {
                    node = TensorLeaf(GraphLeafRole.Weight, tensors[Rank], GraphFormat.F32, Extents(tensors[Rank]));
                }
                else if (_m._quantWeights.TryGetValue(name, out QuantizedWeight q))
                {
                    IntPtr key = q.CacheKey != IntPtr.Zero ? q.CacheKey : q.Data;
                    long[] ne = { q.Ne0, q.Ne1 };
                    node = Leaf(GraphLeafRole.Weight, q.GgmlType, ne, key, q.RawBytes, q);
                }
                else if (_m._weights.TryGetValue(name, out Tensor t))
                {
                    long[] ne = Extents(t);
                    node = TensorLeaf(GraphLeafRole.Weight, Replicated(t), GraphFormat.F32, ne);
                }
                else
                {
                    throw Reject($"weight '{name}' is missing");
                }
                _weights[name] = node;
                return node;
            }

            /// <summary>An F32 weight viewed with the given extents (a vector as a [n, 1] matrix).</summary>
            public int WeightAs(string name, params long[] ne)
            {
                if (!_m._weights.TryGetValue(name, out Tensor t)) throw Reject($"weight '{name}' is missing");
                return TensorLeaf(GraphLeafRole.Weight, Replicated(t), GraphFormat.F32, ne);
            }

            /// <summary>Stacked experts [ne0, ne1, experts] of a routed-expert layer.</summary>
            public int Experts(string name)
            {
                if (_weights.TryGetValue(name, out int node)) return node;
                // A host-served layer's stacks are whole on the host under tensor parallelism too (one seam computes them,
                // RankedHostExperts).
                if (Rank >= 0 && _m._mesh.TensorParallel > 1 && !_m.HostServedLayerWeight(name))
                {
                    IGraphExpertWeights shard = _m.RankExpertSet(name, Rank) ?? throw Reject($"experts '{name}' have no shards for rank {Rank}");
                    // ggml-cpu's ranks (loopback) read the slices' host bytes in place; a device's ranks their preloaded copy by key.
                    IntPtr bound = _m._backend == BackendType.GgmlCpu ? shard.Data : shard.CacheKey;
                    node = Leaf(GraphLeafRole.Weight, shard.Format, stackalloc long[] { shard.Ne0, shard.Ne1, shard.Ne2 }, bound,
                        shard.Bytes, shard);
                    _weights[name] = node;
                    return node;
                }
                if (!_m._stackedExpertWeights.TryGetValue(name, out StackedExpertWeights w)) throw Reject($"experts '{name}' are not stacked");
                long[] ne = { w.PerExpertNe0, w.PerExpertNe1, w.NumExperts };
                // GGML binds the live host bytes; object-bound tensor executors identify the resident stack even after
                // its source mapping has been released and the address reused by another model.
                IntPtr key = _m.GraphsKeyedByIdentity ? w.CacheKey : w.Data;
                node = Leaf(GraphLeafRole.Weight, w.GgmlType, ne, key, w.TotalRawBytes, _m.ExpertSet(name, w));
                _weights[name] = node;
                return node;
            }

            /// <summary>An F32 tensor the family prepared (device constants, norms) as a read-only leaf.</summary>
            public override int TensorWeight(Tensor t, params long[] ne)
            {
                // An executor that binds tensors by object reads them on the rank's device; GGML binds host bytes and keeps
                // each rank's device copy itself, so any rank may read any tensor.
                if (Rank >= 0 && !_m.IsGgmlBackend && !ReferenceEquals(t.Storage.Allocator, _m._mesh.Allocator(_m._activeStage, Rank)))
                    throw new InvalidOperationException($"A leaf of tensor-parallel rank {Rank} lives on another allocator: pass the rank's " +
                        "own tensor, or Replicated() for one every rank reads.");
                return TensorLeaf(GraphLeafRole.Weight, t, GraphFormat.F32, ne.Length == 0 ? Extents(t) : ne);
            }

            /// <summary><paramref name="t"/> as the step's rank reads it: a copy on the rank's allocator (made once) for a tensor
            /// every rank reads whole. Rank 0 too: the model's own allocator of that GPU is another one, with its own stream,
            /// which the rank's kernels and its group's all-reduce do not order against (Qwen3.6-35B-A3B --tp 2 on direct
            /// CUDA: decode 19.9 -> 29.9 tok/s with rank 0 on its own copies). A whole-layer stage reads its own device's copy of
            /// a weight another stage holds (the model's rotary frequency factors, its norms outside the layers): read across
            /// devices, direct CUDA ran Gemma 4's frequency-scaled rotary on the host, and a 512-token prompt over two stages took
            /// 722 against 106 ms on one GPU.</summary>
            public Tensor Replicated(Tensor t)
                => Rank >= 0 || _m._mesh.Stages > 1 ? _m.Replica(t, _m._activeStage, RankIndex) : t;

            /// <summary>Read-write state the graph updates in place (a slot's cache or recurrent state).</summary>
            public int State(Tensor t, int type, params long[] ne) => BindState(GraphLeafRole.State, t, type, ne);

            /// <summary>Scratch state that this program writes before any consumer reads it.</summary>
            internal int OverwrittenState(Tensor t, int type, params long[] ne)
                => BindState(GraphLeafRole.OverwrittenState, t, type, ne);

            private int BindState(GraphLeafRole role, Tensor t, int type, ReadOnlySpan<long> ne)
            {
                if (_states.TryGetValue(t, out int node)) return node;
                // A stage's graph runs on its own device: another stage's state would bind a stale copy on this one.
                if (_m._mesh is { Stages: > 1 } mesh)
                    for (int s = 0; s < mesh.Stages; s++)
                        if (s != _m._activeStage && ReferenceEquals(t.Allocator, mesh.Allocator(s, RankIndex)))
                            throw new InvalidOperationException($"{_m.Config.Architecture}: stage {_m._activeStage}'s graph binds a state of stage {s} " +
                                "(a layer reads another stage's cache): it would read a stale copy on this device.");
                node = TensorLeaf(role, t, type, ne);
                _states[t] = node;
                _stateOrder.Add(t);
                return node;
            }

            /// <summary>Sequence s's recurrent state of (layer, this rank); null where this process holds none of the layer's (a
            /// multi-node pipeline's other node's layer).</summary>
            internal RecurrentState SequenceState(int s, int layer) => Slots[s].Recurrent?[layer]?[RankIndex];

            private new int TensorLeaf(GraphLeafRole role, Tensor t, int type, ReadOnlySpan<long> ne)
                => Leaf(role, type, ne, LeafIdentity(t), t.Storage.ByteLength, t);

            // ---- per-run inputs

            /// <summary>The step's embedded (or a stage's incoming) rows: the one tensor input an advanced step swaps.</summary>
            internal int HiddenInput(Tensor t, long cols, long rows)
            {
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F32, stackalloc long[] { cols, rows }, IntPtr.Zero, 0);
                IntPtr data = _m.GraphExecutor.Capabilities.BindsHostPointers ? TensorComputePrimitives.GetStoragePointer(t) : IntPtr.Zero;
                AddInput(node, data, cols * rows * sizeof(float), t, InputKind.Hidden);
                return node;
            }

            /// <summary>I32 values that stay what they are while the rows' positions move (the rows each sequence's
            /// logits come from).</summary>
            internal int ConstantInputI32(int[] values, long count) => InputI32(values, count, InputKind.Constant);

            private int InputI32(int[] values, long count, InputKind kind)
            {
                int node = Leaf(GraphLeafRole.Input, GraphFormat.I32, stackalloc long[] { count }, IntPtr.Zero, 0);
                AddInput(node, Pin(values), count * sizeof(int), kind: kind, values: values);
                return node;
            }

            /// <summary>F32 values that stay what they are while the rows' positions move.</summary>
            internal int ConstantInputF32(float[] values, params long[] ne) => InputF32(values, InputKind.Constant, ne);

            /// <summary>Use a packed lookup wherever the step's plan uses an executor that can expand it on the device.</summary>
            internal bool CanUseDeviceByteLookup => _m.GraphExecutor.Capabilities.DeviceByteLookup
                && (!_m.IsGgmlBackend || (_m.Mesh.IsSingleDevice && !_m.RankGraphs
                    && _m.LayerSplitGroup == null && !_m.AnyExpertLayerOffloaded()));

            internal bool CanUseDeviceIq4NlLookup => _m.GraphExecutor.Capabilities.DeviceIq4NlLookup
                && _m.Mesh.IsSingleDevice && !_m.RankGraphs && _m.LayerSplitGroup == null;

            /// <summary>Bind one packed byte buffer and expand it through a fixed table on the graph's executor.</summary>
            internal int InputByteLookup(int[] packed, float[] table, long width, long rows, out int input)
            {
                input = InputI32(packed, packed.LongLength);
                return this.EmitByteLookup(input, ConstantInputF32(table, 256), width, rows);
            }

            private int InputF32(float[] values, InputKind kind, long[] ne)
            {
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F32, ne, IntPtr.Zero, 0);
                AddInput(node, Pin(values), (long)values.Length * sizeof(float), kind: kind, values: values);
                return node;
            }

            internal void SetPositions(int[] positions)
            {
                PositionValues = positions;
                Positions = InputI32(positions, positions.Length, InputKind.Positions);
            }

            /// <summary>Axis-major [4 * rows] rotary positions (ggml_rope_multi); rotary ops then take them.</summary>
            internal void SetPositionTable(int[] axisMajor)
            {
                PositionTable = InputI32(axisMajor, axisMajor.Length);
                PositionTableValues = axisMajor;
            }

            /// <summary>The host values of <see cref="PositionTable"/> (axis-major T, H, W, extra), or null.</summary>
            internal int[] PositionTableValues { get; private set; }

            /// <summary>The rotary position (T, H, W) of row <paramref name="i"/> of sequence <paramref name="s"/>: the
            /// position table's where one drives the step, else its KV index plus the slot's rotary delta on every axis.</summary>
            internal (int T, int H, int W) RowPosition(int s, int i)
            {
                if (PositionTableValues is { } table)
                {
                    int rows = table.Length / 4, r = First[s] + i;
                    return (table[r], table[rows + r], table[2 * rows + r]);
                }
                int p = Starts[s] + RowDepth(s, i) + Slots[s].RopeDelta;
                return (p, p, p);
            }

            /// <summary>Multi-axis rotary over x [d, heads, n] at the axis-major <paramref name="table"/> (I32 [4 n]) rather
            /// than the step's (keys pooled at their blocks' first cells, some inside media).</summary>
            internal int RopeMultiAt(int x, RotarySpec spec, int table)
            {
                int[] sections = _m.RotarySections ?? throw new NotSupportedException($"{_m.Config.Architecture} has no multi-axis rotary.");
                return RopeMultiOp(x, spec, table, sections);
            }

            /// <summary>ggml's interleaved M-RoPE over the family's sections at a position table (the schema's typed emitter, the
            /// slots it always wrote).</summary>
            private int RopeMultiOp(int x, RotarySpec spec, int table, int[] sections)
                => this.EmitRopeMulti(x, table, spec.Dims, 40 /* GGML_ROPE_TYPE_IMROPE */, spec.OriginalContext,
                    sections[0], sections[1], sections[2], spec.FreqBase, spec.FreqScale, spec.ExtFactor, spec.AttnFactor,
                    spec.BetaFast, spec.BetaSlow, section3: sections.Length > 3 ? sections[3] : 0);

            /// <summary>Multi-axis rotary positions [4 * rows] (I32), or -1.</summary>
            public int PositionTable { get; private set; } = -1;

            /// <summary>Rows [n, 1] (I64) a scattered write goes to (they do not follow the rows' positions).</summary>
            internal int InputRows(int[] rows)
            {
                var values = new long[rows.Length];
                for (int i = 0; i < rows.Length; i++) values[i] = rows[i];
                int node = Leaf(GraphLeafRole.Input, GraphFormat.I64, stackalloc long[] { rows.Length, 1 }, IntPtr.Zero, 0);
                AddInput(node, Pin(values), values.LongLength * sizeof(long), values: values);
                return node;
            }

            /// <summary>The rows [count, 1] (I64) sequence <paramref name="sequence"/>'s short chunk is written at: start ..
            /// start + count - 1 (one input a sequence: an advance moves each sequence's on by its own rows).</summary>
            internal int WriteRows(int start, int count, int sequence) => RingWriteRows(start, count, sequence, 0);

            /// <summary>The cells [count, 1] (I64) sequence <paramref name="sequence"/>'s rows are written at in a ring of
            /// <paramref name="ring"/> cells (0: a linear cache, cell = position): (start + i) mod ring. An advance moves them
            /// round the ring.</summary>
            internal int RingWriteRows(int start, int count, int sequence, int ring)
            {
                if (_writeIndex.TryGetValue((start, count, sequence, ring), out int node)) return node;
                node = Leaf(GraphLeafRole.Input, GraphFormat.I64, stackalloc long[] { count, 1 }, IntPtr.Zero, 0);
                var rows = new long[count];
                for (int i = 0; i < count; i++) rows[i] = ring > 0 ? (start + i) % ring : start + i;
                AddInput(node, Pin(rows), count * sizeof(long), kind: InputKind.WriteRows, values: rows, sequence: sequence, ring: ring);
                _writeIndex[(start, count, sequence, ring)] = node;
                return node;
            }

            internal bool UsesStructuralCausalMask(int count)
                => count > SmallChunkRows && _m.GraphExecutor?.Capabilities.StructuralCausalMasks == true && !OpensFullAttentionCells;

            /// <summary>An F16 causal mask [window, count] of sequence <paramref name="sequence"/>: row q sees cache rows 0 ..
            /// start + q. A prompt chunk's (more rows than a verify window: never replayed, advanced or recorded) goes to an
            /// executor that takes <see cref="GraphCapabilities.StructuralCausalMasks"/> as its pattern, no host values: their
            /// fill, widening and scan had cost about 2 ns a value at every step (137M values for a 2048-row chunk at 67K keys)
            /// for a kernel that reads only the pattern. Decode rows and verify windows keep their values, which an advance
            /// opens a column on.</summary>
            internal int ChunkMask(int window, int start, int count, int sequence)
            {
                if (Branches) return TreeMask(window, 0, start, count, sequence, 0, 0);
                var key = (window, start, count, sequence);
                if (_chunkMasks.TryGetValue(key, out int cached)) return cached;
                var pattern = new CausalMaskInput(window, start, count, FloorOf(sequence));
                if (UsesStructuralCausalMask(count))
                {
                    int structural = InputF16(pattern);
                    (_structuralMasks ??= new())[structural] = (window, start, count, sequence);
                    return CacheMask(_chunkMasks, key, structural);
                }
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { window, count }, IntPtr.Zero, 0);
                bool shared = SharedChunkMasks != null && count > SmallChunkRows;
                if (!shared || !SharedChunkMasks.TryGetCausal(key, out ushort[] mask))
                {
                    // (A shared mask's buffer is the ranked step's, reused across steps, and may be longer than the mask.)
                    mask = shared ? SharedChunkMasks.RentCausal(key, pattern.Values)
                        : GC.AllocateUninitializedArray<ushort>(checked((int)pattern.Values));   // the fill writes every cell
                    pattern.FillF16(mask);
                    OpenMediaCells(mask, window, start, count, sequence, p => p, fullAttention: true);
                }
                AddInput(node, Pin(mask), pattern.Values * sizeof(ushort), kind: InputKind.DecodeMask, values: mask,
                    window: window, start: start, count: count, sequence: sequence);
                return CacheMask(_chunkMasks, key, KeepMaskValues(node, mask));
            }

            /// <summary>Sliding-window masks of this step by (window, offset, start, count, sequence, band): every layer of one
            /// window reads the same input.</summary>
            private Dictionary<(int Window, int Offset, int Start, int Count, int Sequence, int Band), int> _bandMasks;

            /// <summary>
            /// A sliding-window F16 mask [<paramref name="window"/>, count] of sequence <paramref name="sequence"/> over cache rows
            /// [<paramref name="offset"/>, offset + window): row q (position start + q) sees the keys at positions
            /// (start + q - <paramref name="band"/>, start + q] (llama.cpp's LLAMA_SWA_TYPE_STANDARD: a key is masked when
            /// p_query - p_key &gt;= band) and none before the sequence's attention floor. An advance closes the cells the band leaves
            /// as it opens the new ones (<see cref="TryAdvance(Tensor[], int[])"/>).
            /// </summary>
            internal int BandMask(int window, int offset, int start, int count, int sequence, int band)
            {
                if (band <= 0) throw new ArgumentOutOfRangeException(nameof(band), band, "a sliding window needs a positive width");
                if (Branches) return TreeMask(window, offset, start, count, sequence, band, 0);
                var key = (window, offset, start, count, sequence, band);
                if (_bandMasks != null && _bandMasks.TryGetValue(key, out int cached)) return cached;
                var mask = GC.AllocateUninitializedArray<ushort>(checked(window * count));   // the fill writes every cell
                FillBandRows(mask, window, offset, start, count, FloorOf(sequence), band, BlockRows);
                OpenMediaCells(mask, window, start, count, sequence, p => p - offset, fullAttention: false);
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { window, count }, IntPtr.Zero, 0);
                AddInput(node, Pin(mask), mask.LongLength * sizeof(ushort), kind: InputKind.DecodeMask, values: mask,
                    window: window, start: start, count: count, sequence: sequence, offset: offset, band: band);
                (_bandMasks ??= new())[key] = node;
                return KeepMaskValues(node, mask);
            }

            /// <summary>A sliding-window F16 mask [start + count - offset, count] for a prompt chunk of sequence
            /// <paramref name="sequence"/> attending to cache rows from <paramref name="offset"/> on (see <see cref="BandMask"/>);
            /// its values do not follow an advance (a chunk runs once).</summary>
            internal int BandCausalMask(int offset, int start, int count, int sequence, int band)
            {
                if (band <= 0) throw new ArgumentOutOfRangeException(nameof(band), band, "a sliding window needs a positive width");
                int kv = start + count - offset;
                if (Branches) return TreeMask(kv, offset, start, count, sequence, band, 0);
                var key = (kv, offset, start, count, sequence, -band);   // negative band: a chunk's mask, not a decode mask
                if (_bandMasks != null && _bandMasks.TryGetValue(key, out int cached)) return cached;
                var mask = GC.AllocateUninitializedArray<ushort>(checked(kv * count));
                FillBandRows(mask, kv, offset, start, count, FloorOf(sequence), band, BlockRows);
                OpenMediaCells(mask, kv, start, count, sequence, p => p - offset, fullAttention: false);
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { kv, count }, IntPtr.Zero, 0);
                AddInput(node, Pin(mask), mask.LongLength * sizeof(ushort));
                (_bandMasks ??= new())[key] = node;
                return KeepMaskValues(node, mask);
            }

            /// <summary>Ring band masks of this step by (ring, start, count, sequence, band): every ring layer of one geometry reads
            /// the same input.</summary>
            private Dictionary<(int Ring, int Start, int Count, int Sequence, int Band), int> _ringMasks;

            /// <summary>
            /// A sliding-window F16 mask [<paramref name="ring"/>, count] of sequence <paramref name="sequence"/> over a ring's
            /// cells, position p in cell p mod ring: row q (position start + q) sees the cells of positions
            /// (start + q - <paramref name="band"/>, start + q] (none before the sequence's attention floor). The ring holds
            /// those positions (ring &gt;= band - 1 + count), so the open cells are one run round the ring. An advance moves it
            /// (<see cref="TryAdvance(Tensor[], int[])"/>); a ring never runs out of cells.
            /// </summary>
            internal int RingBandMask(int ring, int start, int count, int sequence, int band)
            {
                if (band <= 0 || ring < band - 1 + count)
                    throw new ArgumentOutOfRangeException(nameof(ring), ring, $"a ring of {ring} cells does not hold a {band}-key window and {count} rows");
                if (Branches) return TreeMask(ring, 0, start, count, sequence, band, ring);
                var key = (ring, start, count, sequence, band);
                if (_ringMasks != null && _ringMasks.TryGetValue(key, out int cached)) return cached;
                var mask = GC.AllocateUninitializedArray<ushort>(checked(ring * count));   // the fill writes every cell
                FillRingBandRows(mask, ring, start, count, FloorOf(sequence), band, BlockRows);
                OpenMediaCells(mask, ring, start, count, sequence, p => p % ring, fullAttention: false);
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { ring, count }, IntPtr.Zero, 0);
                AddInput(node, Pin(mask), mask.LongLength * sizeof(ushort), kind: InputKind.DecodeMask, values: mask,
                    window: ring, start: start, count: count, sequence: sequence, band: band, ring: ring);
                (_ringMasks ??= new())[key] = node;
                return KeepMaskValues(node, mask);
            }

            /// <summary>A ring band mask (<see cref="RingBandMask"/>): each row zero over the cells of its window's positions,
            /// -inf elsewhere.</summary>
            /// <param name="block">Every row reads the window of the first row (<see cref="BlockRows"/>).</param>
            private static void FillRingBandRows(ushort[] mask, int ring, int start, int count, int attentionFloor, int band, bool block = false)
            {
                const ushort negInf = 0xFC00;
                mask.AsSpan(0, ring * count).Fill(negInf);
                for (int q = 0; q < count; q++)
                {
                    Span<ushort> row = mask.AsSpan(q * ring, ring);
                    int p = start + q, lo = Math.Max(attentionFloor, (block ? start : p) - band + 1);
                    if (lo > p) continue;
                    int cell = lo % ring, n = p - lo + 1;
                    int first = Math.Min(n, ring - cell);
                    row.Slice(cell, first).Clear();
                    if (n > first) row[..(n - first)].Clear();
                }
            }

            /// <summary>Whether a sliding-window mask of this step closes cells inside its window: rows that attend from past the
            /// window's first cell, whose lower bound a recorded step would replay stale (<see cref="BandMask"/>). The floors
            /// rise by one a row, so the step's last row decides: a verify window recorded below the band whose last rows
            /// cross it would otherwise replay their floor as the first row's.</summary>
            /// <remarks>Only a mask the built program reads counts: the runtime registers its band mask for every sliding layer
            /// before the family's <see cref="EmitAttentionCore"/>, and a family that attends under masks of its own (DeepSeek
            /// V4.1's, which follow the positions as refilled inputs) leaves it unread; its stale floor then reaches no kernel.
            /// Before the program is built every mask counts.</remarks>
            internal bool SlidingFloorInWindow
            {
                get
                {
                    if (DeviceBandMasks) return false;   // the executor reads the bands where they are, at every run
                    for (int i = 0; i < _inputMeta.Count; i++)
                    {
                        InputMeta m = _inputMeta[i];
                        if (m.Kind == InputKind.DecodeMask && m.Band > 0 && m.Start + m.Count - m.Band > m.Offset && ProgramReads(_inputs[i]))
                            return true;
                    }
                    return false;
                }
            }

            /// <summary>Whether the built program reads node <paramref name="node"/> (an op's or a region's operand, or what an
            /// effect, output or alias names): this step's own program, or the program of the graph its trace found by
            /// its signature (<see cref="AdoptReads"/>); true while neither is known.</summary>
            private bool ProgramReads(int node) => (_adoptedReads ?? BuiltReads()) is not { } read || read.Contains(node);

            /// <summary>The nodes this step's own program reads, or null before it is built.</summary>
            private HashSet<int> BuiltReads()
            {
                GraphProgram program = Program;
                if (program == null) return null;
                if (!ReferenceEquals(_readNodesOf, program))
                {
                    var read = new HashSet<int>();
                    foreach (GraphNode e in program.Entries)
                    {
                        if (e.Srcs != null) read.UnionWith(e.Srcs);
                        if (e.Kind is not (GraphNodeKind.Leaf or GraphNodeKind.Op)) read.Add(e.Node);
                    }
                    _readNodes = read;
                    _readNodesOf = program;
                }
                return _readNodes;
            }

            /// <summary>The sliding-window masks this step's program reads, which a graph built from it keeps
            /// (<see cref="CachedGraph.ReadNodes"/>); null where the step registered none.</summary>
            private HashSet<int> BandMaskReads()
            {
                HashSet<int> read = null;
                for (int i = 0; i < _inputMeta.Count; i++)
                    if (_inputMeta[i].Kind == InputKind.DecodeMask && _inputMeta[i].Band > 0)
                    {
                        read ??= new HashSet<int>();
                        if (ProgramReads(_inputs[i])) read.Add(_inputs[i]);
                    }
                return read;
            }

            /// <summary>A trace that found <paramref name="graph"/> by its signature takes the masks its program read
            /// (the same node numbers: the signature covers every node and operand), and keeps no program of its own.</summary>
            internal void AdoptReads(CachedGraph graph)
            {
                _adoptedReads = graph?.ReadNodes;
                _b.DropEntries();
            }

            private GraphProgram _readNodesOf;
            private HashSet<int> _readNodes, _adoptedReads;

            /// <summary>A causal F16 mask [start + count, count] for a chunk of sequence <paramref name="sequence"/> (-1: any)
            /// continuing at <paramref name="start"/>.</summary>
            public int CausalMask(int start, int count, int sequence = -1)
            {
                if (Branches) return TreeMask(start + count, 0, start, count, Math.Max(sequence, 0), 0, 0);
                int floor = FloorOf(sequence);
                var key = (start, count, floor);
                if (_causalMasks.TryGetValue(key, out int cached)) return cached;
                int kv = start + count;
                long values = (long)kv * count;
                // A ranked prompt step's ranks share the mask, in a buffer rented from the model (RankedStepMasks): the same
                // pattern as ChunkMask's of a window of kv keys.
                bool shared = SharedChunkMasks != null && count > SmallChunkRows;
                var sharedKey = (kv, start, count, sequence);
                if (!shared || !SharedChunkMasks.TryGetCausal(sharedKey, out ushort[] mask))
                {
                    mask = shared ? SharedChunkMasks.RentCausal(sharedKey, values) : GC.AllocateUninitializedArray<ushort>(checked(kv * count));
                    new CausalMaskInput(kv, start, count, floor).FillF16(mask);
                    OpenMediaCells(mask, kv, start, count, sequence < 0 ? 0 : sequence, p => p, fullAttention: true);
                }
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { kv, count }, IntPtr.Zero, 0);
                AddInput(node, Pin(mask), values * sizeof(ushort));
                return CacheMask(_causalMasks, key, KeepMaskValues(node, mask));
            }

            /// <summary>Keep a new mask input for every later reader of its key (with
            /// <see cref="SingleMaskCacheForTests"/>, only until the next mask of its kind).</summary>
            private int CacheMask<TKey>(Dictionary<TKey, int> masks, TKey key, int node)
            {
                if (_m.SingleMaskCacheForTests) masks.Clear();
                masks[key] = node;
                _m.CausalMaskInputs++;
                return node;
            }

            /// <summary>A causal mask (<see cref="CausalMaskInput"/>'s values) for rows continuing at <paramref name="from"/>, moved on to
            /// <paramref name="to"/>: the cells each row opens since cleared, the rest as they are (the same values a fill at
            /// <paramref name="to"/> writes). A decode window as wide as its slot had been filled whole at every step.</summary>
            private static void OpenCausalRows(ushort[] mask, int width, int from, int to, int count, int attentionFloor)
            {
                int floor = Math.Min(attentionFloor, width);
                for (int q = 0; q < count; q++)
                {
                    int lo = Math.Max(floor, Math.Min(width, from + q + 1)), hi = Math.Min(width, to + q + 1);
                    if (hi > lo) mask.AsSpan(q * width + lo, hi - lo).Clear();
                }
            }

            /// <summary>The open cells [Lo, Hi) of row q of a sliding-window mask over cache rows [offset, offset + width), for rows
            /// continuing at <paramref name="start"/>: positions (start + q - band, start + q], none before the attention floor.</summary>
            private static (int Lo, int Hi) BandRow(int width, int offset, int start, int q, int attentionFloor, int band, bool block = false)
            {
                int p = start + q;
                int lo = Math.Clamp(Math.Max(attentionFloor, (block ? start : p) - band + 1) - offset, 0, width);
                int hi = Math.Clamp(p + 1 - offset, 0, width);
                return (lo, Math.Max(lo, hi));
            }

            /// <summary>A sliding-window mask (<see cref="BandMask"/>): each row zero over its open cells, -inf elsewhere.</summary>
            private static void FillBandRows(ushort[] mask, int width, int offset, int start, int count, int attentionFloor, int band, bool block = false)
            {
                const ushort negInf = 0xFC00;
                // Large masks row-parallel, as CausalMaskInput's fill (a chunk of linear sliding-window caches attends its whole length).
                if ((long)width * count >= 1 << 20) System.Threading.Tasks.Parallel.For(0, count, Row);
                else for (int q = 0; q < count; q++) Row(q);

                void Row(int q)
                {
                    Span<ushort> row = mask.AsSpan(q * width, width);
                    (int lo, int hi) = BandRow(width, offset, start, q, attentionFloor, band, block);
                    row[..lo].Fill(negInf);
                    row[lo..hi].Clear();
                    row[hi..].Fill(negInf);
                }
            }

            /// <summary>A sliding-window mask moved from rows at <paramref name="from"/> to rows at <paramref name="to"/>: per row the
            /// cells the band left closed and the cells it reached opened (the same values a fill at <paramref name="to"/> writes).</summary>
            private static void MoveBandRows(ushort[] mask, int width, int offset, int from, int to, int count, int attentionFloor, int band)
            {
                const ushort negInf = 0xFC00;
                for (int q = 0; q < count; q++)
                {
                    Span<ushort> row = mask.AsSpan(q * width, width);
                    (int oldLo, int oldHi) = BandRow(width, offset, from, q, attentionFloor, band);
                    (int lo, int hi) = BandRow(width, offset, to, q, attentionFloor, band);
                    if (lo >= oldHi || hi <= oldLo)
                    {
                        row[oldLo..oldHi].Fill(negInf);
                        row[lo..hi].Clear();
                        continue;
                    }
                    if (lo > oldLo) row[oldLo..lo].Fill(negInf);
                    if (hi > oldHi) row[oldHi..hi].Clear();
                }
            }

            private void AddInput(int node, IntPtr data, long bytes, object handle = null, InputKind kind = InputKind.Opaque,
                Array values = null, int window = 0, int start = 0, int count = 0, int sequence = -1, int offset = 0, int band = 0, int ring = 0)
            {
                AppendInput(node, data, bytes, handle);
                _inputMeta.Add(new InputMeta(kind, values, window, start, count, Sequence: sequence, Offset: offset, Band: band, Ring: ring));
            }

            /// <summary>The emitter's plain inputs (<see cref="GraphEmitter.InputF32"/>, <see cref="GraphEmitter.InputI32"/>,
            /// ...) are opaque to an advance: the family rewrites them or the step is not advanced.</summary>
            protected override void RecordInput(int node, IntPtr data, long bytes, object handle, Array values)
                => AddInput(node, data, bytes, handle, InputKind.Opaque, values);

            // ---- advancing a decode step

            /// <summary>How an input follows the rows' positions.</summary>
            private enum InputKind : byte { Opaque, Hidden, Positions, WriteRows, DecodeMask, Constant, Refill }

            /// <summary>A decode mask's <see cref="Window"/> cells cover cache rows [<see cref="Offset"/>, Offset + Window); a
            /// sliding-window mask has its <see cref="Band"/> (0: causal). A mask or write rows over a sliding-window ring of
            /// <see cref="Ring"/> cells (0: a linear cache) follow positions round it.</summary>
            private readonly record struct InputMeta(InputKind Kind, Array Values, int Window, int Start, int Count,
                Func<bool> Refill = null, int Sequence = -1, int Offset = 0, int Band = 0, int Ring = 0);

            /// <summary>An input the family rewrites when the step runs again one position on: <paramref name="refill"/>
            /// runs after the positions moved (through <see cref="RewriteInput"/>, or into the input's own array) and
            /// returns false where the step would emit another graph there, which refuses the advance.</summary>
            internal void RefillOnAdvance(int node, Func<bool> refill)
            {
                int i = _inputs.LastIndexOf(node);
                if (i < 0) throw new InvalidOperationException($"node {node} is not an input of this step.");
                _inputMeta[i] = _inputMeta[i] with { Kind = InputKind.Refill, Refill = refill };
            }

            /// <summary>Overwrite an I32 or I64 input's values in place (its bound array).</summary>
            internal void RewriteInput(int node, ReadOnlySpan<int> values)
            {
                int i = _inputs.LastIndexOf(node);
                switch (i < 0 ? null : _inputMeta[i].Values)
                {
                    case int[] ints when ints.Length >= values.Length: values.CopyTo(ints); break;
                    case long[] longs when longs.Length >= values.Length:
                        for (int k = 0; k < values.Length; k++) longs[k] = values[k];
                        break;
                    default: throw new InvalidOperationException($"node {node} is not an I32/I64 input of this step that holds {values.Length} values.");
                }
            }

            /// <summary>The next run takes <paramref name="node"/>'s values from <paramref name="read"/>, which may still be reading them
            /// (<see cref="TensorSharp.GGML.HostTableRead"/>, a GGML plan of one device: <see cref="TakesLateInputs"/>).</summary>
            internal void BindLate(int node, TensorSharp.GGML.HostTableRead read) => _inputHandles[_inputs.LastIndexOf(node)] = read;

            /// <summary>An F32 input [width, rows] with no host array: this run takes its values from <paramref name="read"/>, which may
            /// still be reading them (a step that runs once: <see cref="TakesLateInputs"/>).</summary>
            internal int InputLate(TensorSharp.GGML.HostTableRead read, long width, int rows)
            {
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F32, stackalloc long[] { width, rows }, IntPtr.Zero, 0);
                RecordInput(node, IntPtr.Zero, width * rows * sizeof(float), read, null);
                return node;
            }

            /// <summary>Whether this step's plan takes inputs that are still being read when it starts (<see cref="BindLate"/>).</summary>
            internal bool TakesLateInputs => Rank < 0 && _m.IsGgmlBackend;

            private readonly List<InputMeta> _inputMeta = new();

            /// <summary>Every input follows positions in a known way, so the step can be run again one position on.</summary>
            internal bool Advanceable => !CarriesMedia && !_inputMeta.Exists(m => m.Kind == InputKind.Opaque);

            /// <summary>The executor fuses regions at any row count (<see cref="GraphCapabilities.RegionsAtAnyWidth"/>): a family
            /// marks its prompt-width regions for decode rows too.</summary>
            internal bool RegionsAtAnyWidth => _m.GraphExecutor?.Capabilities.RegionsAtAnyWidth == true;

            private List<(int Start, int Max, int Sequence)> _advanceLimits;

            /// <summary>The graph a trace builds for sequence <paramref name="sequence"/> continuing at <paramref name="start"/>
            /// stays the same only up to <paramref name="maxStart"/> (a family whose graph changes past a position: QSA attends
            /// densely only within its budget); an advance past it is refused.</summary>
            internal void LimitAdvance(int start, int maxStart, int sequence) => (_advanceLimits ??= new()).Add((start, maxStart, sequence));

            /// <summary>The fewest positions an advance moves a sequence on: one, or none for a step that writes no rows - the tokens
            /// of one draft of an assistant that reads the trunk's cache alone (Gemma 4's) all stand at the trunk's length, and each
            /// but the first had been traced, a tenth of its time.</summary>
            internal int LeastAdvance => _inputMeta.Exists(m => m.Kind == InputKind.WriteRows) ? 1 : 0;

            /// <summary>Rewrite this step's inputs for every row one position on, with <paramref name="hidden"/> as its
            /// rows (its row inputs in order; one tensor binds them all): positions and write rows plus one, decode masks
            /// one column wider (each must stay inside its window and every limit honored: false, nothing changed, when
            /// one would not).</summary>
            internal bool TryAdvance(Tensor[] hidden, int delta = 1)
            {
                var deltas = new int[Starts.Length];
                Array.Fill(deltas, delta);
                return TryAdvance(hidden, deltas);
            }

            /// <summary><see cref="TryAdvance(Tensor[], int)"/> with each sequence moving on by its own
            /// <paramref name="deltas"/>[s] (a batched verify's sequences keep different rows): each sequence's rows' positions,
            /// write rows, masks and limits by its own; an input no one sequence owns refuses deltas that differ.</summary>
            internal bool TryAdvance(Tensor[] hidden, int[] deltas)
            {
                int hiddenAt = 0;
                if (deltas.Length != Starts.Length || deltas.Length == 0) return false;
                bool uniform = true;
                foreach (int d in deltas)
                {
                    if (d < LeastAdvance) return false;
                    uniform &= d == deltas[0];
                }
                // A sequence's input moves by its delta; one no sequence owns, by the deltas' common value (-1: they differ).
                int Delta(int sequence) => sequence >= 0 && sequence < deltas.Length ? deltas[sequence] : uniform ? deltas[0] : -1;
                foreach (InputMeta m in _inputMeta)
                {
                    if (m.Kind is InputKind.DecodeMask or InputKind.WriteRows && Delta(m.Sequence) < 0) return false;
                    if (m.Kind == InputKind.DecodeMask && m.Ring == 0 && m.Start + m.Count + Delta(m.Sequence) > m.Offset + m.Window) return false;
                    if (m.Kind == InputKind.Positions && !uniform && m.Values.Length != Rows) return false;
                }
                if (_advanceLimits != null)
                {
                    foreach ((int start, int max, int sequence) in _advanceLimits)
                        if (Delta(sequence) < 0 || start + Delta(sequence) > max) return false;
                    for (int i = 0; i < _advanceLimits.Count; i++)
                        _advanceLimits[i] = _advanceLimits[i] with { Start = _advanceLimits[i].Start + Delta(_advanceLimits[i].Sequence) };
                }
                for (int i = 0; i < _inputMeta.Count; i++)
                {
                    InputMeta m = _inputMeta[i];
                    switch (m.Kind)
                    {
                        case InputKind.Hidden:
                        {
                            Tensor rows = hidden[Math.Min(hiddenAt++, hidden.Length - 1)];
                            _inputData[i] = _m.GraphExecutor.Capabilities.BindsHostPointers ? TensorComputePrimitives.GetStoragePointer(rows) : IntPtr.Zero;
                            _inputHandles[i] = rows;
                            break;
                        }
                        case InputKind.Positions:
                        {
                            Span<int> positions = ((int[])m.Values).AsSpan();
                            if (uniform)
                            {
                                foreach (ref int p in positions) p += deltas[0];
                                break;
                            }
                            // Every row's position, in sequence order: each sequence's rows by its own delta.
                            for (int s = 0; s < deltas.Length; s++)
                                foreach (ref int p in positions.Slice(First[s], Counts[s])) p += deltas[s];
                            break;
                        }
                        case InputKind.WriteRows:
                        {
                            int d = Delta(m.Sequence);
                            if (m.Ring > 0)
                                foreach (ref long r in ((long[])m.Values).AsSpan()) r = (r + d) % m.Ring;
                            else
                                foreach (ref long r in ((long[])m.Values).AsSpan()) r += d;
                            break;
                        }
                        case InputKind.DecodeMask:
                        {
                            int d = Delta(m.Sequence);
                            if (m.Ring > 0)
                                FillRingBandRows((ushort[])m.Values, m.Ring, m.Start + d, m.Count, FloorOf(m.Sequence), m.Band);
                            else if (m.Band > 0)
                                MoveBandRows((ushort[])m.Values, m.Window, m.Offset, m.Start, m.Start + d, m.Count, FloorOf(m.Sequence), m.Band);
                            else
                                OpenCausalRows((ushort[])m.Values, m.Window, m.Start, m.Start + d, m.Count, FloorOf(m.Sequence));
                            _inputMeta[i] = m with { Start = m.Start + d };
                            break;
                        }
                    }
                }
                for (int s = 0; s < Starts.Length; s++) Starts[s] += deltas[s];
                foreach (InputMeta m in _inputMeta)
                    if (m.Kind == InputKind.Refill && !m.Refill()) return false;
                return true;
            }

            /// <summary>
            /// <see cref="TryAdvance(Tensor[], int[])"/> for a step of one sequence moved to <paramref name="starts"/>[0] wherever
            /// that is, behind its last position too: the positions and write rows by the difference, every refill run, the rows
            /// rebound. Only a step whose inputs follow from its position alone takes it (a block drafter's ring steps): one with
            /// a decode mask (opened in place, never closed), an opaque input or an advance limit refuses before anything changes
            /// (false); a refill that refuses returns false too, and the caller drops the step.
            /// </summary>
            internal bool TryRebase(Tensor[] hidden, int[] starts)
            {
                if (starts.Length != 1 || Starts.Length != 1 || _advanceLimits != null
                    || _inputMeta.Exists(m => m.Kind is InputKind.DecodeMask or InputKind.Opaque))
                    return false;
                int delta = starts[0] - Starts[0], hiddenAt = 0;
                for (int i = 0; i < _inputMeta.Count; i++)
                {
                    InputMeta m = _inputMeta[i];
                    switch (m.Kind)
                    {
                        case InputKind.Hidden:
                        {
                            Tensor rows = hidden[Math.Min(hiddenAt++, hidden.Length - 1)];
                            _inputData[i] = _m.GraphExecutor.Capabilities.BindsHostPointers ? TensorComputePrimitives.GetStoragePointer(rows) : IntPtr.Zero;
                            _inputHandles[i] = rows;
                            break;
                        }
                        case InputKind.Positions:
                            foreach (ref int p in ((int[])m.Values).AsSpan()) p += delta;
                            break;
                        case InputKind.WriteRows:
                            foreach (ref long r in ((long[])m.Values).AsSpan()) r += delta;
                            break;
                    }
                }
                Starts[0] = starts[0];
                foreach (InputMeta m in _inputMeta)
                    if (m.Kind == InputKind.Refill && !m.Refill()) return false;
                return true;
            }

            // ---- composites

            /// <summary>The rows the current layer's feed-forward input has: the step's, or its sequences' last rows once the last
            /// layer is pruned (<see cref="PrunesLastLayerRows"/>).</summary>
            public int FeedForwardRows
            {
                get => _feedForwardRows > 0 ? _feedForwardRows : Rows;
                internal set => _feedForwardRows = value;
            }

            private int _feedForwardRows;

            /// <summary>rms_norm(x) * weight, at the model's epsilon.</summary>
            public int RmsNorm(int x, string weight) => RmsNorm(x, Weight(weight), _m.Config.Eps);

            /// <summary>weight · x, with a quantized weight's per-tensor scale applied.</summary>
            public int MatMul(string weight, int x) => MatMul(weight, x, Rows);

            /// <summary>weight · x over <paramref name="columns"/> columns of x (the step's rows, or fewer: the head's selected rows,
            /// a family's blocks), with a quantized weight's per-tensor scale applied.</summary>
            public int MatMul(string weight, int x, int columns)
            {
                int y;
                // A rank's rows of a weight the ranks split by output rows say the whole product's rows (MulMat's RowShareOf), so
                // an executor whose product path depends on the output width takes the whole product's for them.
                long whole = Rank >= 0 && _m._tpWholeOutputRows.TryGetValue(weight, out long wholeRows) ? wholeRows : 0;
                ReadOnlySpan<long> share = whole > 0 ? stackalloc long[] { 0, 0, 0, whole } : default;
                // A family's float weight its rows take exactly (ExactFloatRowProducts): on a GGML GPU backend each column as its
                // own product (one batched mat-vec over F32 activations), where a product of several columns would run at reduced
                // precision (ggml-cuda's TF32 / BF16 / F16 tiles, ggml-metal's and ggml-vulkan's matrix kernels over F16 tiles).
                // ggml_cuda and direct CUDA run every column count through TensorSharp's batch-invariant kernel (one column too: a
                // decode row reduces as it does beside other rows), reading each weight once a tile of columns
                // (GraphProductPrecision.ExactRows). A tensor-parallel rank on ggml_cuda takes the same kernel on the whole weight or
                // its shard of output rows (each row reduces over the whole input, as one device's row does), so its products are
                // one device's.
                if ((_m._backend == BackendType.GgmlCuda || (_m._backend == BackendType.Cuda && Rank < 0)) && _m.ExactFloatRowProducts(weight)
                    && _m.TryFloatMatrix(weight, out _, out _, Rank))
                    y = Op(GraphOp.MulMat, stackalloc[] { Weight(weight), x }, stackalloc long[] { GraphProductPrecision.ExactRows, 0, 0, whole });
                // Direct CUDA: the family's Q8_0 and Q6_K matrices too, whose decode rows (up to 16) then take the one-row q8_1
                // kernels (each row the one-row call's, the legacy engine's own); a prompt's rows keep the usual product.
                else if (Rank < 0 && _m._backend == BackendType.Cuda && _m.ExactFloatRowProducts(weight)
                    && _m._quantWeights.TryGetValue(weight, out QuantizedWeight q80) && q80.GgmlType is GraphFormat.Q8_0 or 14)
                    y = Op(GraphOp.MulMat, stackalloc[] { Weight(weight), x }, stackalloc long[] { GraphProductPrecision.ExactRows });
                // The other GGML GPU backends: each column its own mat-vec; a tensor-parallel rank too, on the whole weight or its
                // shard (the rank's rows of the output, or its columns of the input): every rank's products in one device's precision.
                else if (columns > 1 && _m.ExactFloatProductsHere && _m.ExactFloatRowProducts(weight)
                    && _m.TryFloatMatrix(weight, out long inputs, out long outputs, Rank))
                    y = Reshape(Op(GraphOp.MulMat, stackalloc[] { Weight(weight), Reshape(Cont(x), inputs, 1, columns) }, share), outputs, columns);
                else
                    y = Op(GraphOp.MulMat, stackalloc[] { Weight(weight), x }, share);
                // A per-tensor sidecar scale (NVFP4's scale2); a rank's shard takes the one recorded when it was sharded (a
                // column-parallel shard is a view without its own), as the per-op tensor-parallel linears do.
                float scale = Rank >= 0 && _m._tpQuantWeights.ContainsKey(weight)
                    ? _m._tpWeightScales.GetValueOrDefault(weight, 1.0f)
                    : _m._quantWeights.TryGetValue(weight, out QuantizedWeight q) ? q.Scale : 1.0f;
                if (scale != 1.0f)
                    y = Op(GraphOp.Scale, stackalloc[] { y }, default, stackalloc[] { scale });
                // The step's text LoRA adapter: y + B (A x), with A [rank, in] and B [out, rank] read as stored.
                if (_m.AppliesTextLoraInGraphs && _m.StepAdapter != null && _m.TryTakeLoraFactors(weight, out (Tensor A, Tensor B) lora))
                    y = Op(GraphOp.Add, y, Op(GraphOp.MulMat, TensorWeight(lora.B), Op(GraphOp.MulMat, TensorWeight(lora.A), x)));
                _m.TapProductForTests(this, weight, y);
                return y;
            }

            /// <summary>weight[firstRow .. firstRow + rows) · x: a row block of a (packed) weight as its
            /// own product, so the result is contiguous. <paramref name="alone"/>: no other block of the weight is read with
            /// these rows (a draft head scoring part of the vocabulary), so an executor may compute the block alone instead
            /// of the whole product its blocks share.</summary>
            public int MatMulRows(string weight, long firstRow, long rows, int x, bool alone = false)
            {
                int w = Weight(weight);
                long ne0, rowBytes;
                float scale = 1.0f;
                QuantizedWeight q = Rank >= 0 && _m._tpQuantWeights.TryGetValue(weight, out QuantizedWeight[] shards) ? shards[Rank]
                    : _m._quantWeights.GetValueOrDefault(weight);
                if (q != null)
                {
                    ne0 = q.Ne0;
                    rowBytes = q.RawBytes / q.Ne1;
                    // A rank's shard takes the scale recorded when it was sharded (see MatMul).
                    scale = Rank >= 0 && _m._tpQuantWeights.ContainsKey(weight) ? _m._tpWeightScales.GetValueOrDefault(weight, 1.0f) : q.Scale;
                }
                else
                {
                    Tensor t = Rank >= 0 && _m._tpWeights.TryGetValue(weight, out Tensor[] tensors) ? tensors[Rank] : _m._weights[weight];
                    ne0 = t.Sizes[t.DimensionCount - 1];
                    rowBytes = ne0 * sizeof(float);
                }
                int block = Op(GraphOp.View, stackalloc[] { w }, stackalloc long[] { 2, ne0, rows, 1, 1, rowBytes, 0, 0, firstRow * rowBytes });
                int y = alone ? Op(GraphOp.MulMat, stackalloc[] { block, x }, stackalloc long[] { 0, 1 }) : Op(GraphOp.MulMat, block, x);
                if (scale != 1.0f)
                    y = Op(GraphOp.Scale, stackalloc[] { y }, default, stackalloc[] { scale });
                return y;
            }

            /// <summary>Rotary over x [d, heads, n] at <paramref name="positions"/> (I32 [n]) rather than the step's rows'
            /// positions (keys pooled at their blocks' first cells).</summary>
            internal int RopeAt(int x, RotarySpec spec, int positions)
                => this.EmitRopeExt(x, positions, spec.Dims, spec.NeoX ? 2 : 0, spec.OriginalContext,
                    spec.FreqBase, spec.FreqScale, spec.ExtFactor, spec.AttnFactor, spec.BetaFast, spec.BetaSlow,
                    freqFactors: spec.FreqFactorsWeight != null ? Weight(spec.FreqFactorsWeight) : -1);

            /// <summary>Positions [count] of sequence <paramref name="s"/>'s rows (a view of the step's).</summary>
            internal int SequencePositions(int s)
                => Sequences == 1 ? Positions
                    : Op(GraphOp.View, stackalloc[] { Positions }, stackalloc long[] { 1, Counts[s], 1, 1, 1, Counts[s] * 4L, 0, 0, First[s] * 4L });

            /// <summary>Rotary at the step's positions; with a position table the family's multi-axis
            /// rotary (ggml's interleaved M-RoPE over its sections), which equals the scalar one for text.</summary>
            public int Rope(int x, RotarySpec spec)
            {
                if (spec.FreqFactorsWeight != null)
                {
                    // ggml_rope_ext's frequency factors as its third operand (Gemma 4's proportional global RoPE).
                    if (PositionTable >= 0 && _m.RotarySections != null)
                        throw Reject("multi-axis rotary with frequency factors");
                    return RopeAt(x, spec, Positions);
                }
                if (PositionTable >= 0 && _m.RotarySections is { } sections)
                    return RopeMultiOp(x, spec, PositionTable, sections);
                return RopeAt(x, spec, Positions);
            }

            /// <summary>Every attention op a traced step emits adds its ip to <see cref="AttentionIpForTests"/> when set
            /// (<see cref="GraphEmitter.FlashAttention"/>; the decoder marks prompt chunks under <see cref="PromptChunks"/>); one
            /// with a device band marks the step's <see cref="DeviceBandMasks"/>.</summary>
            protected override void ObserveAttention(ReadOnlySpan<long> ip, int band)
            {
                if (band > 0) DeviceBandMasks = true;
                _m.AttentionIpForTests?.Add(ip.ToArray());
            }

            /// <summary>The step's sliding-window attentions read their masks on the device (their band passed to the executor,
            /// <see cref="GraphCapabilities.BandMasksOnDevice"/>): a recording replays each position's band.</summary>
            internal bool DeviceBandMasks { get; private set; }

            private InvalidOperationException Reject(string why)
            {
                Rejected = true;
                return new InvalidOperationException(why);
            }

            // ---- native

            /// <summary>Build the trace as a native graph (node handles equal trace indices).</summary>
            /// <summary>Compile the recorded program with the backend's executor plugin.</summary>
            /// <summary>The recorded program, not compiled (a stream's template).</summary>
            internal GraphProgram Record()
            {
                if (!_record) throw new InvalidOperationException("a hash-only trace records no program");
                return Program = _b.ToProgram(false, false);
            }

            internal CachedGraph Build(bool replayable, bool reorder)
            {
                if (!_record) throw new InvalidOperationException("a hash-only trace cannot be built");
                GraphProgram program = _b.ToProgram(replayable, reorder);
                Program = program;
                return new CachedGraph { Plan = _m.GraphExecutor.Compile(program), ReadNodes = BandMaskReads(), States = StateStorages() };
            }

            /// <summary>Compile this rank's recorded program for rank <paramref name="rank"/> of its stage (<see cref="RankRunner"/>).</summary>
            internal CachedGraph BuildForRank(RankRunner runner, int rank, bool replayable)
            {
                if (!_record) throw new InvalidOperationException("a hash-only trace cannot be built");
                GraphProgram program = _b.ToProgram(replayable, false);
                Program = program;
                return new CachedGraph { Plan = runner.Compile(program, rank), ReadNodes = BandMaskReads(), States = StateStorages() };
            }

            /// <summary>The storages of the states the step binds, in its leaves' order.</summary>
            internal Storage[] StateStorages() => _stateOrder.ConvertAll(t => t.Storage).ToArray();

            /// <summary>Run <paramref name="plan"/> on this step's inputs, counted in the <see cref="StepCensus"/>.</summary>
            /// <remarks>A stage's step that hands its rows to the next stage on the devices (<see cref="HandOffOutputs"/>) keeps
            /// them there: the run reads only its other outputs back, and the kept rows go to the model's hand-off for the stage
            /// (<see cref="KeepHandedRows"/>). What the run ran is counted in the census (paths too, where the executor says).</remarks>
            public override bool Run(IGraphPlan plan)
            {
                long started = System.Diagnostics.Stopwatch.GetTimestamp();
                IGraphStageOutputs device = HandOffOutputs != null && plan is IGraphStageOutputs keep
                    && (plan is not IGraphTensorOutputs tensors || !tensors.KeepTensors) ? keep : null;
                bool ran;
                if (device == null) ran = base.Run(plan);
                else
                {
                    device.DeviceOutputs = KeptOutputs(HandOffOutputs);
                    try { ran = base.Run(plan); }
                    finally { device.DeviceOutputs = null; }
                    if (ran)
                        _m.KeepHandedRows(device.TakeOutput(HandOffOutputs[0]), HandOffAt(HandOffOutputs, 1) is int c and >= 0 ? device.TakeOutput(c) : null,
                            HandOffAt(HandOffOutputs, 2) is int x and >= 0 ? device.TakeOutput(x) : null, StageExtraLayout);
                }
                CountRun(plan, System.Diagnostics.Stopwatch.GetTimestamp() - started, device != null ? HandOffOutputs : null);
                _m.CountPaths(Rank >= 0 ? _m.ExecutorFor(_m._mesh.Allocator(_m._activeStage, Rank)) : _m.GraphExecutor);
                return ran;
            }

            /// <summary>Count a run of <paramref name="plan"/> with this step's inputs (<see cref="StepCensus"/>);
            /// <paramref name="deviceOutputs"/> the outputs it kept on the device.</summary>
            internal void CountRun(IGraphPlan plan, long ticks, int[] deviceOutputs = null)
            {
                long bytes = 0;
                foreach (long b in _inputBytes) bytes += b;
                _m.CountRun(plan, _inputs.Count, bytes, ticks, deviceOutputs);
            }

            /// <summary>A whole-layer stage's outputs that go to the next stage on the devices (<see cref="IGraphStageHandoff"/>):
            /// its rows, then the family's carry where it has one; null where the step hands nothing over that way (the last
            /// stage, a backend whose rows pass through the host). Set by the emission (<see cref="EmitStep(GraphStep, Tensor,
            /// GraphRequest, int, int, bool, Tensor)"/>).</summary>
            internal int[] HandOffOutputs
            {
                get => _handOffOutputs;
                set
                {
                    _handOffOutputs = value;
                    // Kept on the device at every run (GraphStep.Run): the program says so, and an executor keeps no host memory
                    // for them (a ~512-row GLM-5.3 Flash stage's streams are a 33.5 MB array a stage a step otherwise; D97).
                    if (value != null) _b.MarkDeviceOutputs(KeptOutputs(value));
                }
            }

            private int[] _handOffOutputs;

            /// <summary>The family's description of this step's stage extra (<see cref="StageExtraOnDevice"/>), handed on with it.</summary>
            internal object StageExtraLayout { get; set; }

            private object[] _unstable;

            /// <summary>Bind every input to its <see cref="IDecodeCapture.Stable"/> tensor, uploaded with this step's
            /// values (the embedded rows copied on the device): a recorded step reads its inputs there. False when an
            /// input is not one a recording can rebind (it then runs as usual).</summary>
            internal bool BindStable(IDecodeCapture capture)
            {
                if (_unstable != null) throw new InvalidOperationException("inputs already bound to a recording");
                var saved = _inputHandles.ToArray();
                for (int i = 0; i < _inputMeta.Count; i++)
                {
                    InputMeta m = _inputMeta[i];
                    switch (m.Kind)
                    {
                        case InputKind.Hidden when _inputHandles[i] is Tensor hidden:
                        {
                            Tensor stable = capture.Stable(i, DType.Float32, hidden.Sizes.ToArray());
                            Ops.Copy(stable, hidden);
                            _inputHandles[i] = stable;
                            break;
                        }
                        case InputKind.Positions or InputKind.Constant or InputKind.Refill when m.Values is int[] ints:
                        {
                            Tensor stable = capture.Stable(i, DType.Int32, new long[] { ints.Length }, m.Kind == InputKind.Refill);
                            stable.SetElementsAsInt(ints);
                            _inputHandles[i] = new StableInput(stable) { Varies = m.Kind == InputKind.Refill };
                            break;
                        }
                        case InputKind.WriteRows or InputKind.Refill when m.Values is long[] longs:
                        {
                            Tensor stable = capture.Stable(i, DType.Int32, new long[] { longs.Length }, m.Kind == InputKind.Refill);
                            var ints = new int[longs.Length];
                            for (int j = 0; j < ints.Length; j++) ints[j] = checked((int)longs[j]);
                            stable.SetElementsAsInt(ints);
                            _inputHandles[i] = new StableInput(stable) { Varies = m.Kind == InputKind.Refill };
                            break;
                        }
                        case InputKind.Constant or InputKind.Refill when m.Values is float[] values:
                        {
                            Tensor stable = capture.Stable(i, DType.Float32, new long[] { values.Length }, m.Kind == InputKind.Refill);
                            stable.SetElementsAsFloat(values);
                            _inputHandles[i] = new StableInput(stable) { Varies = m.Kind == InputKind.Refill };
                            break;
                        }
                        case InputKind.DecodeMask when m.Values is ushort[] half:
                        {
                            Tensor stable = capture.Stable(i, DType.Float32, new long[] { half.Length });
                            BindDecodeMask(i, m, half, stable);
                            _inputHandles[i] = new StableInput(stable);
                            break;
                        }
                        case InputKind.Refill when m.Values is ushort[] half:
                        {
                            Tensor stable = capture.Stable(i, DType.Float32, new long[] { half.Length }, true);
                            var floats = new float[half.Length];
                            for (int j = 0; j < floats.Length; j++) floats[j] = (float)BitConverter.UInt16BitsToHalf(half[j]);
                            stable.SetElementsAsFloat(floats);
                            _inputHandles[i] = new StableInput(stable) { Varies = true };
                            break;
                        }
                        default:
                            for (int j = 0; j < saved.Length; j++) _inputHandles[j] = saved[j];
                            return false;
                    }
                }
                _unstable = saved;
                return true;
            }

            /// <summary>The stable tensor each decode mask input was last bound to, and the rows' start its values hold.</summary>
            private Dictionary<int, (Tensor Stable, int Start)> _maskBindings;

            private readonly Dictionary<int, float[]> _zeroRuns = new();

            /// <summary>
            /// A decode mask's values as F32 in its recording's stable tensor: whole when the tensor is new to this step, then only
            /// the cells its rows opened since its last binding (the tensor's host copy holds the rest: nothing writes it on the
            /// device), patched on both copies where the storage can (<see cref="Storage.PatchElementsAsFloat"/>), so the launch
            /// uploads only them. A window as wide as its slot had been converted whole at every step: a 4-row window of a
            /// 16K-cell slot 64K values, where a decode step opens one cell a row.
            /// </summary>
            private void BindDecodeMask(int input, in InputMeta m, ushort[] half, Tensor stable)
            {
                // A sliding-window mask also closes cells as it moves: it is converted whole.
                if (m.Band == 0 && _maskBindings != null && _maskBindings.TryGetValue(input, out var bound) && ReferenceEquals(bound.Stable, stable)
                    && bound.Start <= m.Start)
                {
                    int floor = Math.Min(FloorOf(m.Sequence), m.Window);
                    for (int q = 0; q < m.Count; q++)
                    {
                        int lo = Math.Max(floor, Math.Min(m.Window, bound.Start + q + 1)), hi = Math.Min(m.Window, m.Start + q + 1);
                        if (hi <= lo) continue;
                        if (!_zeroRuns.TryGetValue(hi - lo, out float[] zeros)) _zeroRuns[hi - lo] = zeros = new float[hi - lo];
                        stable.Storage.PatchElementsAsFloat(stable.StorageOffset + (long)q * m.Window + lo, zeros);
                    }
                }
                else
                {
                    var floats = new float[half.Length];
                    for (int j = 0; j < floats.Length; j++) floats[j] = (float)BitConverter.UInt16BitsToHalf(half[j]);
                    stable.SetElementsAsFloat(floats);
                }
                (_maskBindings ??= new())[input] = (stable, m.Start);
            }

            /// <summary>Restore the inputs <see cref="BindStable"/> rebound.</summary>
            internal void UnbindStable()
            {
                if (_unstable == null) return;
                for (int j = 0; j < _unstable.Length; j++) _inputHandles[j] = _unstable[j];
                _unstable = null;
            }
        }
    }
}
