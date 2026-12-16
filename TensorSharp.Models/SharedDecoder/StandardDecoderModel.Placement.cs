// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;

using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models.Placement;

namespace TensorSharp.Models
{
    /// <summary>
    /// Device placement for the shared decoder runtime: which device each layer and weight
    /// lives on, how tensor-parallel weights are sharded per stage, and where quantized
    /// weights are made resident. Nothing here is family specific.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        private void BuildMesh(string executionIdentity)
        {
            // A multi-node pipeline's nodes agree on a family-block drafter's targets before the plan (NodePipeline).
            AgreeOnDrafterTargets();
            BuildMeshForPlacement(executionIdentity);
            DrafterTargetsAgreed();
        }

        private void BuildMeshForPlacement(string executionIdentity)
        {
            int stages = _requestedStages, tp = _requestedTensorParallel;
            // A node of multi-node tensor parallelism with one local rank: the per-rank graphs shard by local ranks (a mesh of one
            // rank runs unsharded), so a family that runs only as graphs would hold every weight whole on every node.
            if (tp == 1 && stages == 1 && LayerSplitGroup == null && _tpGroup is { NodeCount: > 1 } && RequiresGraphs)
                throw new NotSupportedException($"{Config.Architecture}: multi-node tensor parallelism runs at least 2 ranks a node on " +
                    "the shared runtime (this node has one). Give every node --tp 2 or more, or use a multi-node --layer-split.");
            // A distributed TP group shards by its GLOBAL degree; a stage group (local or a pipeline node's) by its own.
            bool distributedTp = tp > 1 && stages == 1 && LayerSplitGroup == null;
            int shardDegree = tp == 1 ? 1 : distributedTp ? GlobalTpDegree : tp;
            _shardDegree = shardDegree;
            _shardRankOffset = distributedTp ? TpRankOffset : 0;
            ValidateShardable(shardDegree);
            _localHeads = Config.NumHeads / shardDegree;
            _localKvHeads = ReplicatesKvHeads ? Config.NumKVHeads : Config.NumKVHeads / shardDegree;

            if (LayerSplitGroup != null && tp > 1)
            {
                // A pipeline node whose stages are tensor-parallel groups: the node's own layers (the agreed plan) over
                // its P local stages of T devices, each stage reducing within its devices.
                ConfigureLayerPlacement(executionIdentity + "|" + _kvCacheDtype, balanceWeightBytes: true);
                ITensorParallelGroup local = ((INestedTensorParallelGroup)LayerSplitGroup).LocalGroup;
                _mesh = new DeviceMesh(LayerSplitDegree, tp, d => local.GetAllocator(d), local, LayerPlacement);
                if (IsGgmlBackend)
                    GgmlBasicOps.TensorParallelSetGlobalGeometry(tp, 0);
                // A family that runs only as graphs runs each stage's layers as per-rank graphs, as a local hybrid's (the node's
                // stages hand the stream on over the network, NodePipeline); a family with per-op layers keeps the per-op
                // stage protocol and its per-op tensor parallelism (GraphUnsupportedReason).
                if (RequiresGraphs) EnableRankGraphs(tp);
            }
            else if (LayerSplitGroup != null || (stages > 1 && tp == 1))
            {
                // ModelBase's whole-layer placement: local devices, or this node's share of a
                // multi-node pipeline (whose nodes must agree on everything in the identity).
                ConfigureLayerPlacement(executionIdentity + "|" + _kvCacheDtype, balanceWeightBytes: true);
                _mesh = new DeviceMesh(LayerSplitDegree, 1, LayerDeviceAllocator, null, LayerPlacement);
            }
            else if (stages > 1)
            {
                if (_tpGroup == null || _tpGroup.Degree != stages * tp)
                    throw new InvalidOperationException($"Hybrid placement needs {stages * tp} devices.");
                _mesh = new DeviceMesh(stages, tp, d => _tpGroup.GetAllocator(d), _tpGroup, WeightedPlan(stages));
                // ModelBase published the whole group (T x P) as the native kernels' global TP
                // geometry; every collective here spans one stage's T devices.
                if (IsGgmlBackend)
                    GgmlBasicOps.TensorParallelSetGlobalGeometry(tp, 0);
                EnableRankGraphs(tp);
            }
            else if (tp > 1)
            {
                if (_tpGroup == null || _tpGroup.Degree != tp)
                    throw new InvalidOperationException($"Tensor parallelism needs a group of {tp} devices.");
                // The nodes of multi-node tensor parallelism agree on the model and its execution settings before any weight is
                // loaded: a node that differs would take other steps and leave its peers in a collective.
                if (distributedTp && _tpGroup is INestedTensorParallelGroup nested && _tpGroup.NodeCount > 1
                    && !NodesAgree(nested, _tpGroup.NodeCount, $"{executionIdentity}|{_kvCacheDtype}|tp{tp}x{_tpGroup.NodeCount}"))
                    throw new InvalidOperationException($"{Config.Architecture}: the tensor-parallel nodes have different model metadata or execution settings.");
                _mesh = new DeviceMesh(1, tp, d => _tpGroup.GetAllocator(d), _tpGroup, null);
                EnableRankGraphs(tp);
            }
            else
            {
                _mesh = new DeviceMesh(1, 1, _ => _allocator, null, null);
            }
        }

        /// <summary>
        /// Per-rank graphs for a local mesh of <paramref name="tp"/> ranks a stage (<see cref="_rankGraphs"/>): one stage's
        /// group (tensor parallelism), or every stage's of a hybrid placement. GGML's executor runs the stage's plans together,
        /// pausing at every all-reduce (IRankedGraphExecutor); the tensor executors run each rank's own plan in lockstep, the
        /// stage's last rank to reach an all-reduce summing every partial (a collective a stage, TensorGraphExecutor.RunRanked).
        /// </summary>
        private void EnableRankGraphs(int tp)
        {
            _rankGraphs = RankGraphsServe(tp);
            // A family that runs only as graphs on a distributed group whose ranks this executor cannot run as per-rank graphs
            // (the GGML executor's cross-node reduction is not connected yet): refused at load, not at its first step.
            if (!_rankGraphs && RequiresGraphs && _tpGroup?.NodeCount > 1 && LayerSplitGroup == null)
                throw new NotSupportedException($"{Config.Architecture}: multi-node tensor parallelism runs as per-rank graphs, which this " +
                    "node cannot run (" + (MoeOffload.IsEnabled ? "host-offloaded experts"
                        : ExecutorFor(_mesh.Allocator(0, 0)) is TensorSharp.Models.Graph.ManagedGraphExecutor ? "the family's ranks do not lower"
                        : $"{ExecutorFor(_mesh.Allocator(0, 0))?.GetType().Name ?? "this backend"} reduces no ranks across nodes yet") +
                    "). Use a multi-node --layer-split.");
            if (!_rankGraphs) return;
            IGraphExecutor lead = ExecutorFor(_mesh.Allocator(0, 0));
            _rankSumsCrossHost = lead is IRankedGraphExecutor ranked && ranked.RanksSumOnHost(tp, _mesh.Stages);
            if (lead is TensorGraphExecutor)
                for (int s = 0; s < _mesh.Stages; s++)
                {
                    var collective = new MeshCollective(_mesh, s);
                    for (int r = 0; r < tp; r++)
                        ((TensorGraphExecutor)ExecutorFor(_mesh.Allocator(s, r))).JoinCollective(collective, r);
                }
            Console.WriteLine(_mesh.Stages == 1
                ? $"  Tensor parallelism: each of {tp} devices runs its shard of every step as a graph, in lockstep."
                : $"  Hybrid parallelism: each of {_mesh.Stages} whole-layer stages runs its layers as per-rank graphs over its {tp} devices " +
                  $"({string.Join(", ", Enumerable.Range(0, _mesh.Stages).Select(s => $"stage {s}: {Enumerable.Range(0, Config.NumLayers).Count(l => PipelineStageOf(l) == s)} layers"))}).");
        }

        /// <summary>
        /// Tensor parallelism as each rank's own program (every executor that lowers the shared decoder: GGML's, direct CUDA's
        /// and the managed executor of a simulated group, all as compiled plans that replay and advance a decode step): every
        /// rank traces its shard of the step for its device, the ranks' nodes interleaved block by block, and the ranks' plans
        /// run together from one all-reduce to the next (TryRunRankedGraphStep, RankRunner); each block's partial is summed by
        /// <see cref="GraphOp.AllReduce"/> before it joins the rank's copy of the residual stream. A hybrid placement runs each
        /// whole-layer stage so over its own group, the stream passing from stage to stage (TryRunStagedGraphStep). Routed
        /// experts are sharded like the dense feed-forwards (each expert's width), not spread whole over the ranks as the
        /// per-op path does, so such a model runs only as these graphs.
        /// </summary>
        private bool _rankGraphs;

        /// <summary>Whether this model's tensor-parallel steps run as per-rank graphs (see <see cref="_rankGraphs"/>).</summary>
        protected bool RankGraphs => _rankGraphs;

        /// <summary>Tests: whether the placement's steps run as per-rank graphs (tensor parallelism, or every stage of a hybrid).</summary>
        internal bool RunsRankGraphs => _rankGraphs;

        /// <summary>Per-rank graphs whose all-reduces go through host memory (<see cref="IRankedGraphExecutor.RanksSumOnHost"/>):
        /// every step pays a host round trip a reduction, two a layer.</summary>
        private bool _rankSumsCrossHost;

        /// <summary>Whether this placement's per-rank sums cross the host (see <see cref="_rankSumsCrossHost"/>).</summary>
        internal bool RankSumsCrossHost => _rankSumsCrossHost;

        /// <summary>Whether the family's lowering traces one rank's shard (its local heads, sharded weights and per-rank
        /// state); default: families without recurrent layers, whose blocks the runtime emits.</summary>
        protected virtual bool RanksLower => !_anyRecurrent;

        /// <summary>Whether the mesh's steps run as per-rank graphs: the family lowers a rank's shard, no layer's experts run on
        /// the host, and the executor runs ranks of <paramref name="tp"/> devices over the mesh's stages. The group is this
        /// process's own devices, or this node's ranks of a distributed group (<see cref="DistributedRanksServe"/>).</summary>
        private bool RankGraphsServe(int tp)
            => GraphLoweringEnabled && AttentionLowers && RanksLower && (!MoeOffload.IsEnabled || RankedHostExpertsServe)
               && StepAdapter == null
               && (OwnsTheMeshRanks
                   ? ExecutorFor(_mesh.Allocator(0, 0)) switch
                   {
                       TensorGraphExecutor => true,
                       IRankedGraphExecutor ranked => ranked.RunsRanks(tp, _mesh.Stages) || LoopbackRanksServe(ranked, tp),
                       _ => false,
                   }
                   : DistributedRanksServe());

        /// <summary>
        /// Whether per-rank graphs serve host-offloaded experts (<c>--n-cpu-moe</c> / <c>--cpu-moe</c> beside <c>--tp</c>): each
        /// rank's graph pauses at the same seams (<see cref="GraphOp.MoeHostExperts"/> marked as a summed partial), the routed
        /// experts of a hosted layer are computed once on the host from the replicated FFN input over the whole stacks (not
        /// sharded), rank 0 carrying them into the block's sum and every other rank zeros; the shared expert and everything else
        /// split as without host experts. GGML's ranked runner on one node (tsg::tp_execute_plans' host seam: ggml_cuda's and
        /// ggml_vulkan's devices and the loopback ranks) and the tensor executors' lockstep ranks (the managed executor, the CUDA
        /// executor). Not across nodes, and not where a family's step adapter or a hybrid's stages run them (the stage threads
        /// run a stage's seams). Only where the runtime emits the feed-forwards (<see cref="RuntimeEmitsFeedForward"/>): a family
        /// with its own (Gemma 4, GPT-OSS, Nemotron-H, Inkling 2, Raon) emits its seams unmarked, which a ranked run refuses, so
        /// it keeps the placement it had beside host experts.
        /// </summary>
        private bool RankedHostExpertsServe
            => LayerSplitGroup == null && _mesh.Stages == 1 && !(_tpGroup?.NodeCount > 1) && RuntimeEmitsFeedForward()
               && ExecutorFor(_mesh.Allocator(0, 0)) is TensorGraphExecutor
                   or GgmlGraphExecutor { Backend: GgmlBackendType.Cuda or GgmlBackendType.Vulkan or GgmlBackendType.Cpu or GgmlBackendType.Metal };

        /// <summary>Whether <paramref name="name"/> is a routed-expert stack of a layer whose experts the host serves: named by
        /// <c>--n-cpu-moe</c> / <c>--cpu-moe</c>, or planned (<see cref="PlanTensorParallelExpertPlacement"/>).</summary>
        private bool HostServedLayerWeight(string name)
            => (MoeOffload.IsEnabled || _expertOnHost != null) && LayerSplitPlan.TryGetLayer(name, out int layer) && layer < Config.NumLayers
               && IsExpertLayerOffloaded(layer);

        /// <summary>Whether the mesh's ranks are this process's whole group: a local group's (its global degree is the mesh's,
        /// from offset 0), or a pipeline node's local devices (each stage's ranks reducing within the node).</summary>
        private bool OwnsTheMeshRanks => LayerSplitGroup != null
            ? _mesh.DeviceCount == LayerSplitGroup.Degree
            : GlobalTpDegree == _mesh.DeviceCount && TpRankOffset == 0;

        /// <summary>
        /// A distributed tensor-parallel group's ranks on this node (multi-node TP, D12): the weights shard by the group's global
        /// degree from this node's offset (<see cref="GraphStep.ShardRank"/>), and each all-reduce sums the node's ranks and then
        /// the nodes (<see cref="INestedTensorParallelGroup"/>: the local sum, the nodes' sums over the network in node order,
        /// every rank given the total). On the managed executor the stage's collective is the group's own all-reduce
        /// (<see cref="MeshCollective"/>); GGML's ranked runs sum the node's ranks on its devices (or through the host) and hand
        /// each boundary's partial to the group's cross-node sum (<see cref="CrossNodeReducer"/>, IRankedGraphExecutor's reducer
        /// overload). One stage only. (Direct CUDA's executor would take the managed path's collective; its distributed groups
        /// keep the per-op path until a CUDA box validates them.)
        /// </summary>
        private bool DistributedRanksServe()
            => _mesh.Stages == 1 && LayerSplitGroup == null && _tpGroup is INestedTensorParallelGroup && _tpGroup.NodeCount > 1
               && _tpGroup.Degree == _mesh.DeviceCount && ExecutorFor(_mesh.Allocator(0, 0)) switch
               {
                   TensorSharp.Models.Graph.ManagedGraphExecutor => true,
                   IRankedGraphExecutor { RunsRanksAcrossNodes: true } ranked
                       => ranked.RunsRanks(_mesh.TensorParallel, 1) || LoopbackRanksServe(ranked, _mesh.TensorParallel),
                   _ => false,
               };

        /// <summary>A node of multi-node tensor parallelism on a compiling executor (GGML): the group's sum over the nodes, which
        /// each ranked run hands every boundary's partial once this node's ranks are summed; null elsewhere.</summary>
        private Action<float[], int> CrossNodeReducer
            => _rankGraphs && LayerSplitGroup == null && _tpGroup is INestedTensorParallelGroup nested && _tpGroup.NodeCount > 1
                ? nested.CrossNodeAllReduce : null;

        /// <summary>Loopback ranks (<see cref="GgmlContext.CreateLoopback"/>: ranks on ggml-cpu's or ggml-metal's one device, a
        /// group only tests and tools build): one stage's per-rank graphs as on a multi-device backend, every sum through host
        /// memory, for their numerics. The ring geometry stays the one device's (a speed choice; the comparisons need the same
        /// steps).</summary>
        private bool LoopbackRanksServe(IRankedGraphExecutor ranked, int tp)
            => _mesh.Stages == 1 && ranked is GgmlGraphExecutor ggml && FindGgmlContext(_tpGroup) is { IsLoopback: true }
               && ggml.RunsLoopbackRanks(tp);

        /// <summary>A stage group's sum for per-rank graphs: the last rank's partial runs the group's all-reduce.</summary>
        private sealed class MeshCollective : IGraphCollective
        {
            private readonly DeviceMesh _mesh;
            private readonly int _stage;
            private readonly Tensor[] _parts;
            private int _arrived;

            public MeshCollective(DeviceMesh mesh, int stage)
            {
                _mesh = mesh;
                _stage = stage;
                _parts = new Tensor[mesh.TensorParallel];
            }

            public int Degree => _parts.Length;

            public void Contribute(int rank, Tensor partial)
            {
                if (_parts[rank] != null)
                {
                    partial.Dispose();
                    throw new InvalidOperationException($"Tensor-parallel rank {rank} reduced twice before every rank reduced once.");
                }
                _parts[rank] = partial;
                if (++_arrived < _parts.Length) return;
                try
                {
                    _mesh.AllReduce(_stage, _parts);
                }
                finally
                {
                    for (int r = 0; r < _parts.Length; r++)
                    {
                        _parts[r].Dispose();
                        _parts[r] = null;
                    }
                    _arrived = 0;
                }
            }
        }

        private void ValidateShardable(int degree)
        {
            if (degree <= 1) return;
            var problems = new List<string>();
            if (Config.NumHeads % degree != 0) problems.Add($"{Config.NumHeads} attention heads");
            // A family that keeps every KV head on every rank (ReplicatesKvHeads) splits none of them.
            if (!ReplicatesKvHeads)
            {
                if (Config.NumKVHeads % degree != 0) problems.Add($"{Config.NumKVHeads} KV heads");
                // Layers of their own KV head count (Gemma 4's global layers) split them too.
                foreach (int kv in _layerKvHeads.Distinct())
                    if (kv != Config.NumKVHeads && kv % degree != 0) problems.Add($"{kv} KV heads of some layers");
            }
            if (Config.IntermediateSize > 0 && Config.IntermediateSize % degree != 0) problems.Add($"FFN width {Config.IntermediateSize}");
            problems.AddRange(ShardingProblems(degree));
            if (problems.Count > 0)
                throw new NotSupportedException(
                    $"{Config.Architecture} cannot be split over {degree} tensor-parallel devices: {string.Join(", ", problems)} " +
                    $"must each divide by {degree}. Choose a --tp that divides them, or use --layer-split instead.");
        }

        /// <summary>Whole-layer stages balanced by resident weight bytes (ModelBase's balance: a host-only weight weighs nothing -
        /// counted as the head's, the 1017's 126 GB host-gathered Engram table left the last of two stages 6.7 GB a GPU and the
        /// first 72 GB).</summary>
        private LayerSplitPlan WeightedPlan(int stages)
        {
            (long[] bytes, long embedding, long head) = WholeLayerBalance();
            return LayerSplitPlan.CreateWeighted(bytes, stages, 0, 1, embedding, head, false, StageCutAllowed);
        }

        /// <summary>Every device of the mesh holds weight copies (its ranks' shards and replicas, its stages' layers), whichever
        /// group or stage list its allocators came from.</summary>
        protected override void CollectWeightDevices(List<IAllocator> devices)
        {
            base.CollectWeightDevices(devices);
            if (_mesh == null) return;
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                    devices.Add(_mesh.Allocator(stage, rank));
        }

        /// <summary>A KV-shared layer attends its source's operands of the same step: no stage starts between them. A drafter
        /// named for this load runs on the head's stage and reads its features there: no stage starts after its first target
        /// layer (the balance counts the drafter's bytes on that stage, which had pushed a target off it).</summary>
        protected override bool LayerCutAllowed(int layer)
        {
            if (_pendingDraftFirstLayer >= 0 && layer > _pendingDraftFirstLayer) return false;
            for (int l = layer; l < Config.NumLayers; l++)
                if (SharesKv(l) && KvSourceOf(l) < layer) return false;
            return true;
        }

        // ---------------------------------------------------------------- weight ownership

        /// <summary>The layer whose placement a layer follows: a draft layer after the stack sits with
        /// the last decoder layer (its node, its stage).</summary>
        private int PlacementLayer(int layer) => layer >= Config.NumLayers ? Config.NumLayers - 1 : layer;

        private bool IsWholeLayerSplit => _mesh != null && _mesh.TensorParallel == 1 && LayerPlacement != null;

        private bool IsHeadWeight(string name) =>
            name.StartsWith("output", StringComparison.Ordinal) ||
            (name == "token_embd.weight" && LayerPlacement != null && !LayerPlacement.IsFirst) ||
            // A family-block drafter's heads (its programs run on the head's stage).
            (_drafterWeightsWithHead && name.StartsWith(DFlashConfig.WeightPrefix, StringComparison.Ordinal));

        /// <summary>A multi-node pipeline loads only this node's layers (plus the embedding on
        /// the first stage and the head on the last).</summary>
        protected override bool ShouldLoadWeight(GgufTensorInfo info)
        {
            if (LayerPlacement == null) return true;
            if (LayerSplitPlan.TryGetLayer(info.Name, out int layer)) return LayerPlacement.Owns(PlacementLayer(layer));
            if (info.Name == "token_embd.weight")
                return LayerPlacement.IsFirst || (LayerPlacement.IsLast && (!_gguf.Tensors.ContainsKey("output.weight") || DrafterReadsTrunkEmbedding));
            if (info.Name.StartsWith("output", StringComparison.Ordinal)) return LayerPlacement.IsLast;
            // A global weight only some layers read: the nodes that hold one of them load it (DeepSeek V4.1's 126 GB Engram table
            // was copied into the memory of every node, the ones whose layers never read it too).
            if (GlobalWeightReaders(info.Name) is { } readers) return Array.Exists(readers, l => LayerPlacement.Owns(PlacementLayer(l)));
            return true;
        }

        /// <summary>The layers that read a weight outside every layer's block (<paramref name="name"/> without a layer prefix), or
        /// null: every node of a multi-node pipeline loads it. Default: null.</summary>
        protected virtual int[] GlobalWeightReaders(string name) => null;

        protected override int PreloadRankForWeight(string name)
        {
            if (!IsWholeLayerSplit) return 0;
            if (LayerSplitPlan.TryGetLayer(name, out int layer)) return LayerPlacement.LocalRank(PlacementLayer(layer));
            return IsHeadWeight(name) ? LayerSplitDegree - 1 : 0;
        }

        protected override IAllocator AllocatorForWeight(string name)
        {
            if (_mesh == null || _mesh.IsSingleDevice) return base.AllocatorForWeight(name);
            if (IsWholeLayerSplit)
            {
                if (LayerSplitPlan.TryGetLayer(name, out int owned)) return LayerAllocator(PlacementLayer(owned));
                return LayerAllocator(IsHeadWeight(name) ? LayerPlacement.EndLayer - 1 : LayerPlacement.FirstLayer);
            }
            return _mesh.Allocator(StageOfWeight(name), 0);
        }

        protected override bool ShouldRetainCudaHostQuantWeight(string name)
            => (IsWholeLayerSplit && !LayerSplitPlan.TryGetLayer(name, out _)) || base.ShouldRetainCudaHostQuantWeight(name);

        /// <summary>The stage holding <paramref name="name"/> on a local mesh.</summary>
        private int StageOfWeight(string name)
        {
            if (LayerSplitPlan.TryGetLayer(name, out int layer))
                return layer < Config.NumLayers ? _mesh.StageOf(layer) : _mesh.Stages - 1;
            return name.StartsWith("output", StringComparison.Ordinal)
                || (_drafterWeightsWithHead && name.StartsWith(DFlashConfig.WeightPrefix, StringComparison.Ordinal)) ? _mesh.Stages - 1 : 0;
        }

        // ---------------------------------------------------------------- sharding

        /// <summary>The weight layout this load sharded under (D06), or null without tensor parallelism.</summary>
        public WeightShardPlan WeightShardPlan { get; private set; }

        /// <summary>
        /// Shard every layer's projections for its stage's tensor-parallel group (D06): the stage's layout is first stated as
        /// <see cref="WeightShardSpec"/>s (<see cref="DescribeStageWeights"/>: column-parallel Q/K/V and gate/up, segment-aware
        /// when fused, row-parallel attention output and down, routed and shared experts, the vectors that follow a
        /// column-parallel output), then applied by the existing (tested) sharding helpers bound to that group in turn.
        /// </summary>
        private void ShardForMesh()
        {
            // Which MoE layers' experts take the gathered layout (StandardDecoderModel.GatheredExperts.cs), before the specs.
            PlanGatheredExperts();
            _rankStacksDeferred = RankStacksPreload;
            var plan = new WeightShardPlan();
            for (int stage = 0; stage < _mesh.Stages; stage++)
            {
                using IDisposable bound = BindTensorParallelGroup(_mesh.Group(stage));
                List<WeightShardSpec> specs = DescribeStageWeights(stage);
                ApplyShardSpecs(specs, stage);
                foreach (WeightShardSpec spec in specs) plan.Add(spec);
                if (stage == _mesh.Stages - 1) ShardHeadByVocab();
            }
            WeightShardPlan = plan;
        }

        /// <summary>Where a weight ended up after sharding, for the descriptor tests: per rank, whole, or not loaded.</summary>
        internal (bool Sharded, bool Whole) WeightResidencyForTests(string name)
            => (_tpWeights.ContainsKey(name) || _tpQuantWeights.ContainsKey(name), _weights.ContainsKey(name) || _quantWeights.ContainsKey(name));

        /// <summary>The tensor-parallel layout of the layers <paramref name="stage"/> owns, in the order it is applied.</summary>
        internal List<WeightShardSpec> DescribeStageWeights(int stage)
        {
            var specs = new List<WeightShardSpec>();
            void Matrix(string name, WeightRole role, int layer, WeightShardAxis axis, bool pattern = false)
                => specs.Add(new WeightShardSpec(name, role, layer, axis, WeightStorage.Matrix, IsPattern: pattern));
            void Vector(string name, WeightRole role, int layer, params int[] segments)
                => specs.Add(new WeightShardSpec(name, role, layer, WeightShardAxis.OutputRows, WeightStorage.Vector, segments));
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!OwnsLayer(l) || _mesh.StageOf(l) != stage) continue;
                string p = $"blk.{l}.";
                int qRows = Config.NumHeads * KeyDimOf(l) * (GatedAttentionOutput ? 2 : 1);
                int kRows = KvHeadsOf(l) * KeyDimOf(l), vRows = KvHeadsOf(l) * ValueDimOf(l);
                if (!HasMixer(l)) { }   // a feed-forward layer (LayerHasMixer)
                else if (_recurrentLayer[l])
                    specs.Add(new WeightShardSpec(p + "*", WeightRole.RecurrentMixer, l, WeightShardAxis.FamilyDefined, WeightStorage.FamilyOwned));
                else if (_qkvFused[l])
                {
                    specs.Add(new WeightShardSpec(p + "attn_qkv.weight", WeightRole.AttentionQkv, l, WeightShardAxis.OutputRows,
                        WeightStorage.Matrix, new[] { qRows, kRows, vRows }));
                    // The fused [q | k | v] bias (FuseProjectionBiases): each rank's blocks of the three, as its product's rows.
                    if (AttentionProjectionsHaveBiases) Vector(p + "attn_qkv.bias", WeightRole.AttentionQkv, l, qRows, kRows, vRows);
                }
                else if (SharesKv(l))
                {
                    Matrix(p + "attn_q.weight", WeightRole.AttentionQuery, l, WeightShardAxis.OutputRows);   // a KV-shared layer projects its queries only
                    if (AttentionProjectionsHaveBiases) Vector(p + "attn_q.bias", WeightRole.AttentionQuery, l, qRows);
                }
                else
                {
                    Matrix(p + "attn_q.weight", WeightRole.AttentionQuery, l, WeightShardAxis.OutputRows);
                    Matrix(p + "attn_k.weight", WeightRole.AttentionKey, l, WeightShardAxis.OutputRows);
                    Matrix(p + "attn_v.weight", WeightRole.AttentionValue, l, WeightShardAxis.OutputRows);
                    if (AttentionProjectionsHaveBiases)
                    {
                        Vector(p + "attn_q.bias", WeightRole.AttentionQuery, l, qRows);
                        Vector(p + "attn_k.bias", WeightRole.AttentionKey, l, kRows);
                        Vector(p + "attn_v.bias", WeightRole.AttentionValue, l, vRows);
                    }
                }
                if (IsAttentionLayer(l))
                {
                    foreach (string perHead in HeadParallelLayerWeights(l))   // per-head rows, in the query's head blocks
                        Matrix(perHead, WeightRole.AttentionPerHead, l, WeightShardAxis.OutputRows, pattern: true);
                    // Per-head attention sinks: a rank's own heads, as its queries.
                    if (AttentionSinksWeight(l) is { } sinks) Vector(sinks, WeightRole.AttentionSinks, l, Config.NumHeads);
                    // The output projection the family names (DeepSeek's attn_output_b after its grouped low-rank part), row
                    // parallel over what the rank's heads made.
                    Matrix(AttentionOutputWeight(l), WeightRole.AttentionOutput, l,
                        GathersAttentionOutput(l) ? WeightShardAxis.OutputRows : WeightShardAxis.InputColumns);
                }
                if (!HasFeedForward(l)) continue;   // a mixer layer (LayerHasFeedForward)
                if (_gateUpFused[l])
                    specs.Add(new WeightShardSpec(p + "ffn_gate_up.weight", WeightRole.FeedForwardGateUp, l, WeightShardAxis.OutputRows,
                        WeightStorage.Matrix, Halves: true));
                else
                {
                    Matrix(p + "ffn_gate.weight", WeightRole.FeedForwardGate, l, WeightShardAxis.OutputRows);
                    Matrix(p + "ffn_up.weight", WeightRole.FeedForwardUp, l, WeightShardAxis.OutputRows);
                }
                Matrix(p + "ffn_down.weight", WeightRole.FeedForwardDown, l, WeightShardAxis.InputColumns);
                if (!(_rankGraphs && _moeLayer[l])) continue;
                // A host-served layer's routed experts stay whole (one host seam computes them, RankedHostExpertsServe); its
                // shared expert splits as a resident layer's.
                bool hostServed = IsExpertLayerOffloaded(l);
                // Each routed expert and the shared expert split by their width, like a dense feed-forward: every rank runs
                // every selected expert's slice. GGML's mul_mat_id reads one stacked tensor, so there each rank gets its own
                // stack; other executors take the members one at a time. A fused [gate | up] stack (Gemma 4's
                // ffn_gate_up_exps) splits each half by the ranks, so a rank's slice of an expert is [gate_r | up_r].
                bool fusedExperts = _stackedExpertWeights.ContainsKey(p + "ffn_gate_up_exps.weight");
                // The gathered layout (GathersExperts): the down projections by their output rows, not their input columns.
                WeightShardAxis downAxis = GathersExperts(l) ? WeightShardAxis.OutputRows : WeightShardAxis.InputColumns;
                void Stack(string name, WeightRole role, WeightShardAxis axis, bool halves = false)
                    => specs.Add(new WeightShardSpec(name, role, l, axis, WeightStorage.ExpertStack, Halves: halves));
                void Members(string prefix, WeightRole role, WeightShardAxis axis, bool halves = false)
                {
                    // The members by name: the prefix would take the per-expert scales (ffn_up_exps.scale), read whole.
                    foreach (string member in _stackedExpertMemberNames.Where(n => n.StartsWith(prefix, StringComparison.Ordinal)))
                        specs.Add(new WeightShardSpec(member, role, l, axis, WeightStorage.ExpertMember, Halves: halves));
                }
                if (hostServed) { }
                else if (IsGgmlBackend)
                {
                    if (fusedExperts)
                        Stack(p + "ffn_gate_up_exps.weight", WeightRole.ExpertGateUp, WeightShardAxis.OutputRows, halves: true);
                    else
                    {
                        // Experts without a gate (Nemotron-H's ReLU^2 experts) split their up stack alone.
                        if (_stackedExpertWeights.ContainsKey(p + "ffn_gate_exps.weight"))
                            Stack(p + "ffn_gate_exps.weight", WeightRole.ExpertGate, WeightShardAxis.OutputRows);
                        Stack(p + "ffn_up_exps.weight", WeightRole.ExpertUp, WeightShardAxis.OutputRows);
                    }
                    Stack(p + "ffn_down_exps.weight", WeightRole.ExpertDown, downAxis);
                }
                else if (fusedExperts)
                {
                    Members(p + "ffn_gate_up_exps.", WeightRole.ExpertGateUp, WeightShardAxis.OutputRows, halves: true);
                    Members(p + "ffn_down_exps.", WeightRole.ExpertDown, WeightShardAxis.InputColumns);
                }
                else
                {
                    // Gate and up members in the order the loader recorded them (one pass over both prefixes).
                    foreach (string member in _stackedExpertMemberNames.Where(n => n.StartsWith(p + "ffn_gate_exps.", StringComparison.Ordinal)
                        || n.StartsWith(p + "ffn_up_exps.", StringComparison.Ordinal)))
                        specs.Add(new WeightShardSpec(member, member.StartsWith(p + "ffn_gate_exps.", StringComparison.Ordinal)
                            ? WeightRole.ExpertGate : WeightRole.ExpertUp, l, WeightShardAxis.OutputRows, WeightStorage.ExpertMember));
                    Members(p + "ffn_down_exps.", WeightRole.ExpertDown, downAxis);
                }
                Matrix(p + "ffn_gate_shexp.weight", WeightRole.SharedExpertGate, l, WeightShardAxis.OutputRows);
                Matrix(p + "ffn_up_shexp.weight", WeightRole.SharedExpertUp, l, WeightShardAxis.OutputRows);
                Matrix(p + "ffn_down_shexp.weight", WeightRole.SharedExpertDown, l, downAxis);
                // Per-expert biases of the gate and up rows (GPT-OSS's ffn_{gate,up}_exps.bias, [E, ff]): each rank's slice of
                // every expert's width, as its stacks'. The down bias stays whole: a family adds it on rank 0 only.
                if (hostServed) continue;
                specs.Add(new WeightShardSpec(p + "ffn_gate_exps.bias", WeightRole.ExpertBias, l, WeightShardAxis.OutputRows, WeightStorage.ExpertBias));
                specs.Add(new WeightShardSpec(p + "ffn_up_exps.bias", WeightRole.ExpertBias, l, WeightShardAxis.OutputRows, WeightStorage.ExpertBias));
            }
            specs.AddRange(FamilyShardSpecs(stage));
            return specs;
        }

        /// <summary>The family's own weights <paramref name="stage"/>'s ranks split (beyond the layers' projections and experts the
        /// runtime names): DeepSeek V4.1's device-gathered Engram tables by rows. Default: none.</summary>
        protected virtual IEnumerable<WeightShardSpec> FamilyShardSpecs(int stage) => Array.Empty<WeightShardSpec>();

        /// <summary>
        /// Shards <paramref name="specs"/> with the helper each storage and axis takes: the vectors, fused projections, expert
        /// stacks and family-owned layouts as they come, the plain column- and row-parallel matrices together at the end.
        /// </summary>
        private void ApplyShardSpecs(IReadOnlyList<WeightShardSpec> specs, int stage)
        {
            var columns = new List<string>();
            var rows = new List<string>();
            foreach (WeightShardSpec spec in specs)
            {
                switch (spec.Storage)
                {
                    case WeightStorage.FamilyOwned:
                        ShardRecurrentLayer(spec.Layer);
                        break;
                    case WeightStorage.Vector:
                        ShardVectorSegments(spec.Name, spec.Segments.ToArray());
                        break;
                    case WeightStorage.ExpertStack:
                        ShardStackedExperts(spec.Name, columns: spec.Axis == WeightShardAxis.OutputRows, stage, halves: spec.Halves);
                        break;
                    case WeightStorage.ExpertBias:
                        ShardExpertBiasColumns(spec.Name);
                        break;
                    case WeightStorage.Matrix or WeightStorage.ExpertMember when spec.Segments != null:
                        ShardConcatenatedColumnParallel(spec.Name, spec.Segments.ToArray());
                        break;
                    case WeightStorage.Matrix or WeightStorage.ExpertMember when spec.Halves:
                        ShardFusedGateUpColumnParallel(spec.Name);
                        break;
                    case WeightStorage.Matrix or WeightStorage.ExpertMember:
                        (spec.Axis == WeightShardAxis.OutputRows ? columns : rows).Add(spec.Name);
                        break;
                }
            }
            ShardWeightsForTensorParallelism(columns, rows);
        }

        /// <summary>
        /// A one-dimensional F32 weight whose values follow a column-parallel projection's output rows (a bias, the per-head
        /// attention sinks), the concatenation of <paramref name="segments"/>: rank r keeps its slice of each segment, in order,
        /// on its own device (no-op where the weight is absent or the group is not tensor-parallel).
        /// </summary>
        private void ShardVectorSegments(string name, params int[] segments)
        {
            if (!IsTensorParallel || !_weights.TryGetValue(name, out Tensor w)) return;
            int ranks = TpDegree, degree = GlobalTpDegree, offset = TpRankOffset;
            long total = 0;
            foreach (int segment in segments)
            {
                if (segment % degree != 0)
                    throw new NotSupportedException($"{Config.Architecture}: '{name}' ({segment} values) does not split over {degree} ranks.");
                total += segment;
            }
            if (w.ElementCount() != total)
                throw new InvalidOperationException($"{Config.Architecture}: '{name}' holds {w.ElementCount()} values, {total} expected.");
            float[] all = w.GetElementsAsFloat((int)total);
            var shards = new Tensor[ranks];
            for (int r = 0; r < ranks; r++)
            {
                var part = new float[total / degree];
                int at = 0, written = 0;
                foreach (int segment in segments)
                {
                    int width = segment / degree;
                    Array.Copy(all, at + (offset + r) * width, part, written, width);
                    written += width;
                    at += segment;
                }
                shards[r] = new Tensor(_tpGroup.GetAllocator(r), DType.Float32, part.Length);
                shards[r].SetElementsAsFloat(part);
                HostWritten(shards[r]);
            }
            _tpWeights[name] = shards;
            _weights.Remove(name);
            w.Dispose();
        }

        /// <summary>Per-expert F32 biases [E, ff] (ggml [ff, E]) of a column-parallel expert stack: rank r keeps columns
        /// [r ff / T, (r + 1) ff / T) of every expert's row, as its slice of the stack's output rows (no-op where absent).</summary>
        private void ShardExpertBiasColumns(string name)
        {
            if (!IsTensorParallel || !_weights.TryGetValue(name, out Tensor w) || w.DimensionCount != 2) return;
            int ranks = TpDegree, degree = GlobalTpDegree, offset = TpRankOffset;
            int experts = (int)w.Sizes[0], width = (int)w.Sizes[1];
            if (width % degree != 0)
                throw new NotSupportedException($"{Config.Architecture}: '{name}' ({width} values an expert) does not split over {degree} ranks.");
            float[] all = w.GetElementsAsFloat(experts * width);
            int slice = width / degree;
            var shards = new Tensor[ranks];
            for (int r = 0; r < ranks; r++)
            {
                var part = new float[experts * slice];
                for (int e = 0; e < experts; e++)
                    Array.Copy(all, e * width + (offset + r) * slice, part, e * slice, slice);
                shards[r] = new Tensor(_tpGroup.GetAllocator(r), DType.Float32, experts, slice);
                shards[r].SetElementsAsFloat(part);
                HostWritten(shards[r]);
            }
            _tpWeights[name] = shards;
            _weights.Remove(name);
            w.Dispose();
        }

        /// <summary>The per-rank vocabulary slices of the LM head on per-rank graphs (each rank's rows, in rank order).</summary>
        private const string VocabHeadName = "output.weight@vocab";

        /// <summary>The head rows each rank holds under <see cref="VocabHeadName"/>, or null: rank 0 runs the whole head.</summary>
        private int[] _vocabHeadRows;

        /// <summary>Each rank scores its slice of the vocabulary (tests).</summary>
        internal bool HeadSplitByVocabulary => _vocabHeadRows != null;

        /// <summary>
        /// Per-rank graphs: each rank keeps a contiguous slice of the untied head's vocabulary rows, so every rank scores
        /// its share of the vocabulary at once and the host joins the slices. Rank 0 ran the whole head: on Qwen3.5-9B
        /// `--tp 2` that was ~1.9 ms of a ~11 ms decode step (2x A40), the main gap to Qwen35Model, which split it the
        /// same way. The whole head stays for the draft heads, the all-row logits of verify steps and the per-op path (on
        /// the host until one of them runs, <see cref="PrepareRankGraphResidency"/>); a tied head (the embedding) is not
        /// split.
        /// </summary>
        private unsafe void ShardHeadByVocab()
        {
            const string head = "output.weight";
            int ranks = _mesh.TensorParallel;
            if (!_rankGraphs || ranks < 2) return;
            long vocabRows;
            if (_quantWeights.TryGetValue(head, out QuantizedWeight q)) vocabRows = q.Ne1;
            else if (_weights.TryGetValue(head, out Tensor w)) vocabRows = w.Sizes[0];
            else return;
            if (vocabRows != Config.VocabSize || vocabRows < ranks) return;
            var counts = new int[ranks];
            for (int r = 0; r < ranks; r++) counts[r] = (int)(vocabRows / ranks + (r < vocabRows % ranks ? 1 : 0));
            if (q != null)
            {
                long rowBytes = NativeDequant.RowSize(q.GgmlType, q.Ne0);
                var shards = new QuantizedWeight[ranks];
                long first = 0;
                for (int r = 0; r < ranks; r++)
                {
                    long bytes = counts[r] * rowBytes;
                    IntPtr data = QuantizedWeight.AllocateBuffer(bytes);
                    Buffer.MemoryCopy((byte*)q.Data + first * rowBytes, (byte*)data, bytes, bytes);
                    shards[r] = new QuantizedWeight(data, bytes, q.GgmlType, q.Ne0, counts[r]) { Scale = q.Scale };
                    first += counts[r];
                }
                _tpQuantWeights[VocabHeadName] = shards;
            }
            else
            {
                Tensor full = _weights[head];
                long cols = full.Sizes[1];
                var shards = new Tensor[ranks];
                long first = 0;
                for (int r = 0; r < ranks; r++)
                {
                    shards[r] = new Tensor(_tpGroup.GetAllocator(r), DType.Float32, counts[r], cols);
                    Buffer.MemoryCopy(GetFloatPtr(full) + first * cols, GetFloatPtr(shards[r]), counts[r] * cols * 4L, counts[r] * cols * 4L);
                    first += counts[r];
                }
                _tpWeights[VocabHeadName] = shards;
            }
            _vocabHeadRows = counts;
            _tpWholeOutputRows[VocabHeadName] = vocabRows;
            Console.WriteLine($"  {Config.Architecture}: the LM head is split by vocabulary over {ranks} ranks ({string.Join(" + ", counts)} rows).");
        }

        /// <summary>Each rank's slice of a stacked expert weight, as its own contiguous stack (GGML per-rank graphs).</summary>
        private readonly Dictionary<(string Name, int Rank), RankExpertStack> _rankStacks = new();

        /// <summary>Whether the per-rank graphs' residency uploads the ranks' expert stacks to their devices and releases their host
        /// bytes (<see cref="PrepareRankGraphResidency"/>): ggml_cuda's and ggml_vulkan's ranks, ggml-metal's loopback ranks.
        /// ggml-cpu's loopback ranks read the stacks' host bytes in place.</summary>
        private bool RankStacksPreload => _backend is BackendType.GgmlCuda or BackendType.GgmlVulkan
            || (_backend == BackendType.GgmlMetal && FindGgmlContext(_tpGroup) is { IsLoopback: true });

        /// <summary>
        /// Whether this load's rank expert stacks are cut when the residency uploads them, one stack at a time (each built in host
        /// memory, uploaded to its rank's device and released before the next is built), instead of every rank's stacks of every
        /// layer at once while the weights are sharded: those were the whole routed experts in anonymous host memory before the
        /// first upload (GLM-5.3 Flash UD-Q3_K_XL at --tp 4: 125 GiB, where the legacy's --tp 4 peaks at 3.4 GiB of RSS).
        /// The device-fit refusal still counts every stack before any upload. Set by <see cref="ShardForMesh"/>.
        /// </summary>
        private bool _rankStacksDeferred;

        /// <summary>Tests: the most rank expert stacks that held host bytes at once while a deferred stack was built (1: built,
        /// uploaded and released one at a time; 0: none was deferred).</summary>
        internal int RankStacksHeldForTests { get; private set; }

        /// <summary>
        /// Cut <paramref name="name"/>'s stacked experts [ne0, ne1, E] into one stack per rank of
        /// <paramref name="stage"/>: each expert's output rows [r·ne1/T, (r+1)·ne1/T) (<paramref name="columns"/>, gate and
        /// up), or each row's input blocks [r·ne0/T, ...) (down, split on quantization-block boundaries).
        /// </summary>
        /// <param name="halves">A fused [gate | up] stack: each expert's two halves split apart, rank r's slice its gate rows
        /// then its up rows (output rows [r·h/T, (r+1)·h/T) of each half of h rows).</param>
        private unsafe void ShardStackedExperts(string name, bool columns, int stage, bool halves = false)
        {
            if (!_stackedExpertWeights.TryGetValue(name, out StackedExpertWeights w))
                throw new NotSupportedException($"{Config.Architecture}: per-rank graphs on GGML need '{name}' as one stacked tensor.");
            // A multi-node group shards by its global degree: this process keeps its local ranks' slices, from its offset on.
            int ranks = _mesh.TensorParallel, degree = _shardDegree, offset = _shardRankOffset, experts = w.NumExperts;
            long ne0 = w.PerExpertNe0, ne1 = w.PerExpertNe1;
            long rowBytes = NativeDequant.RowSize(w.GgmlType, ne0), perExpert = rowBytes * ne1;
            var type = (GgmlTensorType)w.GgmlType;
            long blockSize = GgufFile.GetBlockSize(type), typeSize = GgufFile.GetTypeSize(type);
            if (columns ? ne1 % (halves ? 2 * degree : degree) != 0 : (ne0 / blockSize) % degree != 0)
                throw new NotSupportedException($"{Config.Architecture}: '{name}' ({ne0} x {ne1}) does not split over {degree} ranks.");
            long shardNe0 = columns ? ne0 : ne0 / degree, shardNe1 = columns ? ne1 / degree : ne1;
            long shardRowBytes = columns ? rowBytes : (ne0 / blockSize / degree) * typeSize;
            long shardBytes = checked(shardRowBytes * shardNe1 * experts);
            IntPtr source = w.Data;
            int format = w.GgmlType;
            for (int r = 0; r < ranks; r++)
            {
                int rank = offset + r;
                // The rank's slice of every expert, contiguous: built now, or when the residency uploads it (_rankStacksDeferred).
                QuantizedWeight Build()
                {
                    IntPtr buffer = QuantizedWeight.AllocateBuffer(shardBytes);
                    byte* src = (byte*)source, dst = (byte*)buffer;
                    System.Threading.Tasks.Parallel.For(0, experts, e =>
                    {
                        byte* from = src + e * perExpert;
                        byte* to = dst + e * shardRowBytes * shardNe1;
                        if (columns && halves)
                        {
                            long half = ne1 / 2, slice = shardNe1 / 2;
                            Buffer.MemoryCopy(from + rank * slice * rowBytes, to, slice * rowBytes, slice * rowBytes);
                            Buffer.MemoryCopy(from + (half + rank * slice) * rowBytes, to + slice * rowBytes, slice * rowBytes, slice * rowBytes);
                        }
                        else if (columns)
                            Buffer.MemoryCopy(from + rank * shardNe1 * rowBytes, to, shardRowBytes * shardNe1, shardRowBytes * shardNe1);
                        else
                            for (long j = 0; j < ne1; j++)
                                Buffer.MemoryCopy(from + j * rowBytes + rank * shardRowBytes, to + j * shardRowBytes, shardRowBytes, shardRowBytes);
                    });
                    return new QuantizedWeight(buffer, shardBytes, format, shardNe0, shardNe1 * experts);
                }
                _rankStacks[(name, _mesh.GlobalDevice(stage, r))] = _rankStacksDeferred
                    ? new RankExpertStack(Build, shardBytes, shardNe0, shardNe1, experts)
                    : new RankExpertStack(Build(), shardNe0, shardNe1, experts);
            }
        }

        /// <summary>One rank's stacked expert slices [ne0, ne1, E] (contiguous), read whole by mul_mat_id: built at once, or
        /// deferred (a builder and the stack's bytes) until <see cref="Materialize"/> (the residency's upload, or a first read).</summary>
        private sealed class RankExpertStack : IGraphExpertWeights
        {
            private Func<QuantizedWeight> _build;
            private readonly long _bytes;
            private QuantizedWeight _stack;
            private IntPtr _cacheKey;

            public RankExpertStack(QuantizedWeight stack, long ne0, long ne1, int experts)
                : this(ne0, ne1, experts)
            {
                _stack = stack;
                _bytes = stack.RawBytes;
                _cacheKey = stack.EnsureDeviceCacheKey();
            }

            public RankExpertStack(Func<QuantizedWeight> build, long bytes, long ne0, long ne1, int experts)
                : this(ne0, ne1, experts)
            {
                _build = build;
                _bytes = bytes;
            }

            private RankExpertStack(long ne0, long ne1, int experts)
            {
                Ne0 = ne0;
                Ne1 = ne1;
                Ne2 = experts;
            }

            /// <summary>Not built yet (its host bytes are made when it is uploaded or first read).</summary>
            public bool Pending => _stack == null;

            /// <summary>Build a deferred stack's host bytes (no-op once built).</summary>
            public void Materialize()
            {
                if (_stack != null) return;
                _stack = _build();
                _build = null;
                _cacheKey = _stack.EnsureDeviceCacheKey();
            }

            /// <summary>The stack's weight (built on first use); null once disposed before it was ever built.</summary>
            public QuantizedWeight Stack
            {
                get
                {
                    Materialize();
                    return _stack;
                }
            }

            /// <summary>Releases the stack's memory; a deferred stack never built holds none.</summary>
            public void Dispose()
            {
                _build = null;
                _stack?.Dispose();
            }

            public int Format => Stack.GgmlType;
            public long Ne0 { get; }
            public long Ne1 { get; }
            public long Ne2 { get; }
            public IntPtr Data => Stack.Data;
            public IntPtr CacheKey
            {
                get
                {
                    Materialize();
                    return _cacheKey;
                }
            }

            public long Bytes => _bytes;
            public IGraphWeight Expert(int index)
                => throw new NotSupportedException("a rank's stacked expert slices are read whole (mul_mat_id)");
        }

        // ---------------------------------------------------------------- residency

        private void PrepareResidency()
        {
            // Direct CUDA's stage boundaries: each pair's peer self-test now, before any work, every stage device idle (a link that
            // probed at its first hand-off toggled peer access under the first stage's work in flight; CudaStageLink).
            if (_backend == BackendType.Cuda && _mesh.Stages > 1 && !_rankGraphs)
            {
                var stageDevices = new IAllocator[_mesh.Stages];
                for (int s = 0; s < stageDevices.Length; s++) stageDevices[s] = _mesh.Allocator(s, 0);
                CudaGraphExecutor.ProbeStageLinks(stageDevices);
            }
            if (_mesh.TensorParallel == 1)
            {
                // One device, or whole layers: the single-device preload places each weight on
                // its layer's device (PreloadRankForWeight / AllocatorForWeight).
                PrepareCudaQuantizedWeightsForInference();
                return;
            }
            if (_rankGraphs)
                PrepareRankGraphResidency();
            else if (_mesh.Stages == 1 && LayerSplitGroup == null)
                PrepareCudaQuantizedWeightsForInferenceTP();
            else
                PrepareHybridResidency();
        }

        /// <summary>
        /// Hybrid placement: every stage's shards onto that stage's ranks (concurrently, each
        /// worker pinned to its device), and every unsharded weight onto the first device of the
        /// stage that reads it. Host copies are kept: a hybrid run is new, and keeping them lets
        /// any op that misses the device cache still read the weight.
        /// </summary>
        private void PrepareHybridResidency()
        {
            bool ggml = _backend is BackendType.GgmlCuda or BackendType.GgmlVulkan;
            if (!ggml && _backend != BackendType.Cuda)
                return; // host-memory devices (simulated meshes): nothing to upload
            if (ggml) EnsureQuantBackendAvailable();

            long[] bytes = new long[_mesh.DeviceCount];
            for (int stage = 0; stage < _mesh.Stages; stage++)
            {
                int s = stage;
                var shards = _tpQuantWeights.Where(kv => StageOfWeight(kv.Key) == s).ToArray();
                _mesh.RunPerRank(s, r =>
                {
                    foreach (var kv in shards)
                    {
                        QuantizedWeight shard = kv.Value[r];
                        if (!shard.HasHostData || !ShouldPreloadCudaQuantWeightToDevice(kv.Key)) continue;
                        if (Preload(shard, _mesh.Allocator(s, r), ggml))
                            bytes[_mesh.GlobalDevice(s, r)] += shard.RawBytes;
                    }
                });
            }
            foreach (var kv in _quantWeights)
            {
                QuantizedWeight weight = kv.Value;
                if (!weight.HasHostData || !ShouldPreloadCudaQuantWeightToDevice(kv.Key)) continue;
                if (ggml && kv.Key == "token_embd.weight" && !CanUseGgmlQuantizedGetRows(weight.GgmlType) &&
                    (_quantWeights.ContainsKey("output.weight") || _weights.ContainsKey("output.weight")))
                    continue; // a host row gather serves the embedding
                int device = _mesh.GlobalDevice(StageOfWeight(kv.Key), 0);
                if (ggml) GgmlBasicOps.SetActiveRank(device);
                if (Preload(weight, _mesh.Allocator(StageOfWeight(kv.Key), 0), ggml))
                    bytes[device] += weight.RawBytes;
            }
            if (ggml) GgmlBasicOps.SetActiveRank(0);
            for (int d = 0; d < bytes.Length; d++)
                Console.WriteLine($"  Hybrid device {d} (stage {d / _mesh.TensorParallel}, rank {d % _mesh.TensorParallel}): " +
                    $"{bytes[d] / 1024 / 1024} MB of quantized weights resident.");
        }

        /// <summary>
        /// Per-rank graphs: each shard onto its rank's device, and every replicated weight onto every rank of the stage that
        /// reads it (each rank's executor finds a weight under its own device); the head stays on the last stage's rank 0,
        /// which runs it. Host copies of the replicated weights are kept (the per-op embedding and sampling read them); the
        /// shards' are released.
        /// </summary>
        /// <remarks>
        /// Where every rank holds its vocabulary slice of the head (<see cref="ShardHeadByVocab"/>), the whole head is not
        /// preloaded: the slices score every step's last rows. Its other readers (the all-row logits of a speculative
        /// verify step, a draft model's head, the per-op path) bind it on rank 0 from the kept host copy when they first
        /// run, so they pay its device copy only when they are used. A draft layer in the model reads it every draft step,
        /// so with one the whole head stays resident.
        /// </remarks>
        private void PrepareRankGraphResidency()
        {
            // ggml-metal's loopback ranks (one device's backend instances) make their copies as a multi-device backend's ranks
            // do: their graphs read the rank stacks by device-cache key, which only a preload registers. ggml-cpu's read the
            // host bytes in place (GraphStep.Experts).
            bool ggml = RankStacksPreload;
            if (_backend != BackendType.Cuda && !ggml) return;   // host-memory devices (simulated groups): nothing to upload
            if (ggml) EnsureQuantBackendAvailable();
            if (ggml && _backend != BackendType.GgmlMetal) RefuseRankGraphWeightsThatCannotFit();
            int ranks = _mesh.TensorParallel, devices = _mesh.DeviceCount;
            long[] bytes = new long[devices];
            var resident = new HashSet<QuantizedWeight>[devices];
            for (int d = 0; d < devices; d++) resident[d] = new HashSet<QuantizedWeight>(ReferenceEqualityComparer.Instance);
            void PreloadShards(int stage, int r)
            {
                int device = _mesh.GlobalDevice(stage, r);
                foreach (var kv in _tpQuantWeights)
                {
                    QuantizedWeight shard = kv.Value[r];
                    if (StageOfWeight(kv.Key) != stage || !shard.HasHostData || !ShouldPreloadCudaQuantWeightToDevice(kv.Key)) continue;
                    if (Preload(shard, _mesh.Allocator(stage, r), ggml))
                    {
                        bytes[device] += shard.RawBytes;
                        resident[device].Add(shard);
                    }
                }
            }
            for (int stage = 0; stage < _mesh.Stages; stage++)
            {
                int s = stage;
                // A ggml preload lands on the calling thread's active rank: one thread, device by device.
                if (ggml)
                    for (int r = 0; r < ranks; r++)
                    {
                        int device = _mesh.GlobalDevice(s, r);
                        GgmlBasicOps.SetActiveRank(device);
                        PreloadShards(s, r);
                        // The rank's expert stacks (each its own copy, read whole by its graph's mul_mat_id), one at a time: a deferred
                        // stack's host bytes are built here, uploaded and released before the next is built.
                        foreach (var ((_, holder), stack) in _rankStacks)
                        {
                            if (holder != device) continue;
                            bool built = stack.Pending;
                            stack.Materialize();
                            if (built) RankStacksHeldForTests = Math.Max(RankStacksHeldForTests, 1 + _rankStacks.Values.Count(x => !x.Pending && x != stack && x.Stack.HasHostData));
                            if (stack.Stack.HasHostData && Preload(stack.Stack, null, ggml: true))
                            {
                                bytes[device] += stack.Bytes;
                                stack.Stack.ReleaseHostData();
                            }
                        }
                    }
                else
                    _mesh.RunPerRank(s, r => PreloadShards(s, r));
            }
            bool wholeHeadOnHost = WholeHeadStaysOnHost;
            foreach (var kv in _quantWeights)
            {
                QuantizedWeight weight = kv.Value;
                if (!weight.HasHostData || !ShouldPreloadCudaQuantWeightToDevice(kv.Key) || kv.Key == "token_embd.weight") continue;
                if (wholeHeadOnHost && kv.Key == "output.weight") continue;
                int stage = StageOfWeight(kv.Key), holders = IsHeadWeight(kv.Key) ? 1 : ranks;
                // A whole weight only one rank reads (RankReadingWeight) goes to that rank's device alone.
                int reader = RankReadingWeight(kv.Key);
                for (int r = 0; r < holders; r++)
                {
                    if (reader != -1 && r != reader) continue;
                    int device = _mesh.GlobalDevice(stage, r);
                    if (ggml) GgmlBasicOps.SetActiveRank(device);
                    if (Preload(weight, _mesh.Allocator(stage, r), ggml)) bytes[device] += weight.RawBytes;
                }
            }
            if (ggml) GgmlBasicOps.SetActiveRank(0);
            // Only a shard its rank holds gives up its host copy (another is read from the host).
            foreach (var kv in _tpQuantWeights)
                for (int r = 0; r < kv.Value.Length; r++)
                    if (resident[_mesh.GlobalDevice(StageOfWeight(kv.Key), r)].Contains(kv.Value[r]) && !ShouldRetainCudaHostQuantWeight(kv.Key))
                        kv.Value[r].ReleaseHostData();
            for (int d = 0; d < bytes.Length; d++)
                Console.WriteLine(_mesh.Stages == 1
                    ? $"  Rank {d}: {bytes[d] / 1024 / 1024} MB of quantized weights resident."
                    : $"  Device {d} (stage {d / ranks}, rank {d % ranks}): {bytes[d] / 1024 / 1024} MB of quantized weights resident.");
        }

        /// <summary>
        /// Refuse per-rank graphs, before any weight is uploaded, whose weights cannot fit a device's free memory: each device of
        /// the mesh is asked for what <see cref="PrepareRankGraphResidency"/> would put on it (its rank's shards and expert stacks,
        /// and every whole weight its stage's ranks read). DeepSeek V4.1 1017 as --layer-split 2 --tp 2 on four 45 GB A40s had
        /// aborted the process with a CUDA out-of-memory part way through the preload. Only the weights are counted (the caches
        /// and the graphs' compute memory come later), so a placement that could fit is never refused here.
        /// </summary>
        /// <summary>Tests: each mesh device's (free, total) memory in this flow, in place of the device's answer.</summary>
        internal static readonly System.Threading.AsyncLocal<Func<int, (long Free, long Total)>> DeviceMemoryForTests = new();

        /// <summary>Tests: what <see cref="RefuseRankGraphWeightsThatCannotFit"/> counted on each mesh device (null before it ran).</summary>
        internal long[] RankGraphWeightNeedForTests { get; private set; }

        private void RefuseRankGraphWeightsThatCannotFit()
        {
            int ranks = _mesh.TensorParallel, devices = _mesh.DeviceCount;
            var need = new long[devices];
            foreach (var kv in _tpQuantWeights)
            {
                if (!ShouldPreloadCudaQuantWeightToDevice(kv.Key)) continue;
                int stage = StageOfWeight(kv.Key);
                for (int r = 0; r < kv.Value.Length && r < ranks; r++)
                    if (kv.Value[r].HasHostData) need[_mesh.GlobalDevice(stage, r)] += kv.Value[r].RawBytes;
            }
            foreach (var ((_, holder), stack) in _rankStacks)
                if (holder >= 0 && holder < devices && (stack.Pending || stack.Stack.HasHostData)) need[holder] += stack.Bytes;
            bool wholeHeadOnHost = WholeHeadStaysOnHost;
            foreach (var kv in _quantWeights)
            {
                if (!kv.Value.HasHostData || !ShouldPreloadCudaQuantWeightToDevice(kv.Key) || kv.Key == "token_embd.weight") continue;
                if (wholeHeadOnHost && kv.Key == "output.weight") continue;
                int stage = StageOfWeight(kv.Key), holders = IsHeadWeight(kv.Key) ? 1 : ranks, reader = RankReadingWeight(kv.Key);
                for (int r = 0; r < holders; r++)
                    if (reader == -1 || r == reader) need[_mesh.GlobalDevice(stage, r)] += kv.Value.RawBytes;
            }
            var shortfalls = new List<string>();
            var report = new List<string>();
            for (int d = 0; d < devices; d++)
            {
                long free, total;
                if (DeviceMemoryForTests.Value is { } given) (free, total) = given(d);
                else
                {
                    GgmlBasicOps.SetActiveRank(d);
                    if (!GgmlBasicOps.TryGetDeviceMemoryInfo(out free, out total)) continue;
                }
                if (total <= 0) continue;   // unknown: the upload decides
                string where = _mesh.Stages == 1 ? $"device {d}" : $"device {d} (stage {d / ranks}, rank {d % ranks})";
                report.Add($"{where} {need[d] >> 20} of {free >> 20} MiB free");
                if (need[d] > free) shortfalls.Add($"{where} needs {need[d] >> 20} MiB and has {free >> 20} MiB free of {total >> 20} MiB");
            }
            GgmlBasicOps.SetActiveRank(0);
            RankGraphWeightNeedForTests = need;
            Console.WriteLine($"  Per-rank graph weights: {string.Join("; ", report)}.");
            if (shortfalls.Count == 0) return;
            string placement = _mesh.Stages > 1 ? $"--layer-split {_mesh.Stages} --tp {ranks}" : $"--tp {ranks}";
            throw new ModelLoadRefusedException(
                $"{Config.Architecture} as {placement} does not fit: its quantized weights alone exceed a device's free memory " +
                $"({string.Join("; ", shortfalls)}). Use more devices, another placement, --n-cpu-moe to keep experts in host memory, " +
                "or a smaller quantization.");
        }

        /// <summary>The one tensor-parallel rank of a stage that reads the whole (unsharded) weight <paramref name="name"/> (this
        /// process's local rank; outside [0, ranks): another node's rank, so none here), or -1 where every rank does (the default):
        /// per-rank graphs make it resident on that rank's device only (DeepSeek's grouped output projection: each rank reads its
        /// own heads' groups, kept as one weight a group).</summary>
        protected virtual int RankReadingWeight(string name) => -1;

        /// <summary>Per-rank graphs leave the whole untied head on the host (see <see cref="PrepareRankGraphResidency"/>).</summary>
        internal bool WholeHeadStaysOnHost => _rankGraphs && _vocabHeadRows != null && DraftLayerCount <= 0;

        private static bool Preload(QuantizedWeight weight, IAllocator allocator, bool ggml)
        {
            IntPtr key = weight.EnsureDeviceCacheKey();
            if (ggml)
            {
                if (GgmlBasicOps.PreloadQuantizedWeight(key, weight.Data, weight.GgmlType, weight.Ne0, weight.Ne1, weight.RawBytes))
                    return true;
                weight.MarkDevicePreloadTooLarge();
                return false;
            }
            if (allocator is not CudaAllocator cuda || !CudaQuantizedOps.SupportsQuantizedType(weight.GgmlType))
                return false;
            CudaQuantizedOps.PreloadQuantizedWeight(cuda, key, weight.Data, weight.GgmlType, weight.Ne0, weight.Ne1, weight.RawBytes);
            return true;
        }
    }
}
