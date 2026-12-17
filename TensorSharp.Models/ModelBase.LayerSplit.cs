using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models;

public abstract partial class ModelBase
{
    protected LayerSplitPlan LayerPlacement { get; private set; }
    private IAllocator[] _layerAllocators;

    /// <summary>Initialize a family-independent dense layer pipeline after reading Config.</summary>
    /// <summary>What a tensor weighs in the whole-layer balance: the bytes its device holds (<paramref name="residentBytes"/>
    /// by default). A weight no device holds (Flash Next's 28.8 GB PLE table, read from the mapping) weighs nothing - counted
    /// as the head's, it left the last of two A40s 10 of 48 layers.</summary>
    protected virtual long LayerBalanceBytes(string tensorName, long residentBytes) => residentBytes;

    /// <summary>The whole-layer balance's weights: each layer's tensors, the embedding and the head (with the embedding when no
    /// separate output weight exists, and <paramref name="lastStageExtra"/>), each tensor at what <paramref name="weigh"/> says
    /// of its resident bytes (quantized bytes, or F32 elements x 4).</summary>
    internal static (long[] Layers, long Embedding, long Head) LayerBalanceTable(GgufFile gguf, int numLayers,
        Func<GgufTensorInfo, bool> quantized, Func<string, long, long> weigh, long lastStageExtra)
    {
        var bytes = new long[numLayers];
        long embedding = 0, head = 0;
        foreach (var info in gguf.Tensors.Values)
        {
            long resident = weigh(info.Name, quantized(info) ? gguf.GetTensorByteCount(info) : checked(info.NumElements * 4));
            if (resident <= 0) continue;
            if (LayerSplitPlan.TryGetLayer(info.Name, out int layer) && layer < bytes.Length)
                bytes[layer] = checked(bytes[layer] + resident);
            else if (info.Name == "token_embd.weight") embedding = checked(embedding + resident);
            else head = checked(head + resident);
        }
        if (!gguf.Tensors.ContainsKey("output.weight")) head = checked(head + embedding);
        head = checked(head + lastStageExtra);
        return (bytes, embedding, head);
    }

    /// <summary>A stage's layers as "[first, end)" per local stage of <paramref name="plan"/> (tests, reports).</summary>
    internal static string DescribeStages(LayerSplitPlan plan)
    {
        var parts = new List<string>();
        int start = plan.FirstLayer;
        for (int layer = plan.FirstLayer; layer < plan.EndLayer; layer++)
            if (layer + 1 == plan.EndLayer || plan.LocalRank(layer + 1) != plan.LocalRank(layer))
            {
                parts.Add($"[{start}, {layer + 1})");
                start = layer + 1;
            }
        return string.Join(" ", parts);
    }

    /// <summary>One line with the balanced stages and their weights; where a family weighed a tensor below its resident bytes
    /// (<see cref="LayerBalanceBytes"/>), also the stages the resident bytes would have given.</summary>
    private void ReportLayerBalance(long[] bytes, long embedding, long head, bool driverLast)
    {
        static string Gib(long b) => (b / (double)(1L << 30)).ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
        var weights = new long[LayerSplitDegree];
        for (int layer = 0; layer < bytes.Length; layer++) weights[LayerPlacement.LocalRank(layer)] += bytes[layer];
        weights[0] += embedding;
        weights[^1] += head;
        string line = $"  Layer split by weight: {DescribeStages(LayerPlacement)} ({string.Join(", ", weights.Select(Gib))} GiB weighed)";
        var (whole, wholeEmbedding, wholeHead) = LayerBalanceTable(_gguf, Config.NumLayers, IsQuantizedLinearWeight,
            (name, resident) => LayerBalanceBytes(name, resident) <= 0 ? 0 : resident, LastStageExtraBalanceBytes);
        if (!whole.AsSpan().SequenceEqual(bytes) || wholeHead != head)
        {
            LayerSplitPlan resident = LayerSplitPlan.CreateWeighted(whole, LayerSplitDegree, 0, 1, wholeEmbedding, wholeHead, driverLast, StageCutAllowed);
            line += $"; weighed at their resident bytes: {DescribeStages(resident)}";
        }
        Console.WriteLine(line + ".");
    }

    /// <summary>Bytes the last stage holds beside its layers and the head when the whole-layer balance is planned (a drafter
    /// named for this load, attached after the plan on the head's stage: the 1017's 7.6 GB DSpark drafter left the last of
    /// four A40s no memory for its programs).</summary>
    protected virtual long LastStageExtraBalanceBytes => 0;

    /// <summary>Tests: where else a whole-layer stage may not start in this flow (false: no cut there), so a test can place a
    /// cut the planner's balance would not reach (inside a span a later stage reads).</summary>
    internal static readonly System.Threading.AsyncLocal<Func<int, bool>> StageCutsForTests = new();

    /// <summary>The cut rule every planner keeps: the model's (<see cref="LayerCutAllowed"/>) and a test's.</summary>
    protected bool StageCutAllowed(int layer) => LayerCutAllowed(layer) && (StageCutsForTests.Value?.Invoke(layer) ?? true);

    /// <summary>Whether a whole-layer stage may start at <paramref name="layer"/> (default: any): a model whose layers read
    /// another's state within a step keeps them together.</summary>
    protected virtual bool LayerCutAllowed(int layer) => true;

    /// <summary>The weights every whole-layer planner balances - the layer split's and the hybrid's (stages of tensor-parallel
    /// ranks) alike: <see cref="LayerBalanceTable"/> over this checkpoint, each tensor at what <see cref="LayerBalanceBytes"/>
    /// says (a weight no device holds weighs nothing), the last stage's extra with the head.</summary>
    protected (long[] Layers, long Embedding, long Head) WholeLayerBalance()
        => LayerBalanceTable(_gguf, Config.NumLayers, IsQuantizedLinearWeight, LayerBalanceBytes, LastStageExtraBalanceBytes);

    protected void ConfigureLayerPlacement(string executionIdentity, bool balanceWeightBytes = false)
    {
        if (LayerSplitGroup == null && LayerSplitDegree <= 1) return;
        int node = LayerSplitGroup?.NodeId ?? 0, nodes = LayerSplitGroup?.NodeCount ?? 1;
        bool driverLast = nodes > 1 && LayerSplitPlan.DriverRunsLastStageFromEnvironment();
        // Nodes of different shapes or capacities split by capacity, for a model that runs them.
        LayerSplitTopology topology = RunsMixedNodeShapes ? LayerSplitGroup?.Topology : null;
        long[] bytes = null;
        long embedding = 0, head = 0;
        if (balanceWeightBytes) (bytes, embedding, head) = WholeLayerBalance();
        // Every planner keeps the model's cut rule (LayerCutAllowed) on every boundary, between nodes as between a node's
        // stages: the topology planner and the even split used to drop it, so a node boundary could separate a KV-shared layer
        // from the layer whose K/V it reads.
        try
        {
            if (topology != null)
                LayerPlacement = LayerSplitPlan.Create(Config.NumLayers, bytes, topology, node, embedding, head, driverLast, StageCutAllowed);
            else if (balanceWeightBytes)
                LayerPlacement = LayerSplitPlan.CreateWeighted(bytes, LayerSplitDegree, node, nodes, embedding, head, driverLast, StageCutAllowed);
            else LayerPlacement = LayerSplitPlan.CreateEven(Config.NumLayers, LayerSplitDegree, node, nodes, driverLast, StageCutAllowed);
        }
        catch (ArgumentException e) when (e.ParamName == null)
        {
            // No legal split: refused before any device memory is spent, naming the layers that must stay together.
            throw new ModelLoadRefusedException($"{Config.Architecture}: the layer split cannot be placed. {e.Message}");
        }
        if (balanceWeightBytes && topology == null && LayerSplitGroup == null)
            ReportLayerBalance(bytes, embedding, head, driverLast);
        if (topology is { IsUniform: false })
            Console.WriteLine($"  Layer plan over nodes of different shapes: this node (pipeline position {LayerPlacement.StageIndex}) " +
                $"owns layers [{LayerPlacement.FirstLayer}, {LayerPlacement.EndLayer}) of {Config.NumLayers}.");
        // Local stage s starts at device s*T of the node's group (T = 1 for single-device stages).
        int stageDevices = LayerSplitGroup?.StageTensorParallel ?? 1;
        if (LayerSplitGroup == null && _backend == BackendType.Cuda) RefuseLayerSplitPastTheCudaDevices();
        _layerAllocators = new IAllocator[LayerSplitDegree];
        for (int rank = 0; rank < _layerAllocators.Length; rank++)
        {
            _layerAllocators[rank] = LayerSplitGroup?.GetAllocator(rank * stageDevices) ?? CreateLayerDeviceAllocator(rank);
            ApplyNvfp4PromptActivations(_layerAllocators[rank]);
        }

        if (LayerSplitGroup != null)
        {
            if (LayerSplitGroup is not INestedTensorParallelGroup nested)
                throw new NotSupportedException("Layer split requires startup configuration agreement.");
            // Metadata and execution policy must agree before loading weights or entering a pipeline.
            // Deployment tooling also verifies checkpoint hashes outside timed inference.
            if (!NodesAgree(nested, LayerSplitGroup.NodeCount, $"{executionIdentity}|{balanceWeightBytes}|{driverLast}"))
                throw new InvalidOperationException("Layer-split nodes have different model metadata or execution settings.");
        }
    }

    /// <summary>
    /// Whether every node of a multi-node group runs this checkpoint with the same <paramref name="executionIdentity"/> (the
    /// model's metadata, context, tensors and the caller's execution settings), voted before any weight is loaded: a node that
    /// differs would take other steps and leave its peers waiting in a collective. Each bit of the identity's digest is summed
    /// over the nodes (exact F32 integers).
    /// </summary>
    /// <param name="withModel">Whether the model's metadata and tensors take part (at load); a later vote on state alone
    /// (<paramref name="executionIdentity"/>) leaves them out.</param>
    protected bool NodesAgree(INestedTensorParallelGroup nested, int nodeCount, string executionIdentity, bool withModel = true)
    {
        var identity = new StringBuilder(executionIdentity);
        if (withModel)
        {
            identity.Append('|').Append(Config.NumLayers).Append('|').Append(Config.HiddenSize)
                .Append('|').Append(Config.VocabSize).Append('|').Append(ResolveConfiguredContextLength());
            foreach (var entry in _gguf.Tensors.OrderBy(entry => entry.Key, StringComparer.Ordinal))
                identity.Append('|').Append(entry.Key).Append(':').Append(entry.Value.Type)
                    .Append(':').Append(string.Join(',', entry.Value.Shape));
        }
        byte[] digest = SHA256.HashData(Encoding.UTF8.GetBytes(identity.ToString()));
        var votes = new float[digest.Length * 8];
        for (int bit = 0; bit < votes.Length; bit++) votes[bit] = (digest[bit / 8] >> (bit % 8)) & 1;
        nested.CrossNodeAllReduce(votes, votes.Length);
        for (int bit = 0; bit < votes.Length; bit++)
            if (votes[bit] != (((digest[bit / 8] >> (bit % 8)) & 1) * nodeCount))
                return false;
        return true;
    }

    /// <summary>
    /// A direct-CUDA split over more devices than the process sees is refused before anything is uploaded: device n's
    /// context failed inside the load (an unhandled "invalid device ordinal" that aborted the CLI) where the direct engine
    /// had refused the load.
    /// </summary>
    private void RefuseLayerSplitPastTheCudaDevices()
        => RefuseDevicesPastTheVisible("--layer-split", LayerSplitDegree, Placement.DeviceIds(LayerSplitDegree, collectives: false),
            TensorSharp.Cuda.CudaDevice.GetDeviceCount(), "CUDA", "CUDA_VISIBLE_DEVICES", ModelPlacementOptions.LayerSplitDevicesVariable);

    /// <summary>
    /// A placement (<paramref name="flag"/> <paramref name="degree"/>) whose device ordinals (<paramref name="devices"/>: 0..n-1,
    /// or the list <paramref name="listVariable"/> names) reach past the <paramref name="visible"/> devices the process sees is
    /// refused before any device context is made: one line, exit 2. Every multi-device placement asks this alike (the GGML
    /// tensor-parallel and whole-layer contexts, the direct-CUDA tensor-parallel group and layer split); the GGML ones and the
    /// direct-CUDA group had thrown unhandled exceptions (exit 134 after a stack trace).
    /// </summary>
    internal static void RefuseDevicesPastTheVisible(string flag, int degree, int[] devices, int visible, string backend,
        string visibleVariable, string listVariable)
    {
        int needed = devices.Length == 0 ? 0 : devices.Max() + 1;
        if (needed <= visible) return;
        throw new ModelLoadRefusedException(
            $"{flag} {degree} needs {needed} {backend} devices; this process sees {visible} ({visibleVariable} and {listVariable} choose them).");
    }

    /// <summary>The allocator for local device <paramref name="rank"/> of a whole-layer split, from the model's backend session
    /// (D05: its provider makes it, and the session owns and retires what it made): the GGML context's rank, a direct-CUDA
    /// device (TENSORSHARP_LAYER_SPLIT_DEVICES picks which, from this model's placement), or, on the managed cpu backend, a
    /// separate host "device" (functional placement for tests; never a performance mode).</summary>
    private IAllocator CreateLayerDeviceAllocator(int rank)
        => _backendSession.StageAllocator(new Backends.StageAllocatorRequest(rank, LayerSplitDegree, Placement));

    /// <summary>The device ordinal each local whole-layer stage runs on (direct CUDA, GGML; -1 for a host "device"); empty
    /// without a split (a test seam: a stage placed on the wrong card gives the right outputs).</summary>
    internal int[] LayerDeviceIdsForTests() => _layerAllocators == null ? Array.Empty<int>()
        : Array.ConvertAll(_layerAllocators, allocator => allocator switch
        {
            TensorSharp.Cuda.CudaAllocator cuda => cuda.DeviceId,
            GgmlAllocator ggml => ggml.DeviceId,
            _ => -1,
        });

    /// <summary>The allocator of local layer-split device <paramref name="rank"/> (rank 0 when unsplit).</summary>
    protected IAllocator LayerDeviceAllocator(int rank) => _layerAllocators == null ? _allocator : _layerAllocators[rank];

    /// <summary>
    /// The local devices of <c>--layer-split N</c> for a family that places its own blocks (a diffusion denoiser's whole-block
    /// stages, <see cref="SharedDiffusion.DenoiserStages"/>) and has no decoder layer plan: one allocator a stage, the same
    /// devices <see cref="ConfigureLayerPlacement"/> gives a decoder (the GGML context's ranks, the direct-CUDA devices
    /// TENSORSHARP_LAYER_SPLIT_DEVICES names), made by the backend session's provider and retired with the session (the
    /// family never disposes them). Null without a split. A multi-node pipeline is refused: its stage protocol carries a
    /// decoder's activations.
    /// </summary>
    protected IReadOnlyList<IAllocator> StageDeviceAllocators()
    {
        if (LayerSplitDegree <= 1 && LayerSplitGroup == null) return null;
        if (LayerSplitGroup != null)
            throw new NotSupportedException($"{GetType().Name} splits its blocks over this process's devices only, not over nodes.");
        if (_layerAllocators == null)
        {
            if (_backend == BackendType.Cuda) RefuseLayerSplitPastTheCudaDevices();
            var allocators = new IAllocator[LayerSplitDegree];
            for (int rank = 0; rank < allocators.Length; rank++) allocators[rank] = CreateLayerDeviceAllocator(rank);
            _layerAllocators = allocators;
        }
        return _layerAllocators;
    }

    protected IAllocator LayerAllocator(int layer) => LayerPlacement == null
        ? _allocator : _layerAllocators[LayerPlacement.LocalRank(layer)];

    protected void SelectLayerDevice(int rank)
    {
        if (_layerAllocators == null) return;
        _allocator = _layerAllocators[rank];
        if (IsGgmlBackend) GgmlBasicOps.SetActiveRank(rank * (LayerSplitGroup?.StageTensorParallel ?? 1));
    }

    /// <summary>Only the first stage embeds; each stage executes its own whole layers;
    /// the last stage projects. Its logits stay local when node zero runs the last
    /// stage (the default order) and are returned to node zero otherwise. Persistent layer state
    /// remains with its owner. Families with extra cross-layer state use the same
    /// ILayerSplitGroup transport with their complete boundary-state representation.</summary>
    protected float[] ForwardLayerPipeline(int[] tokens, Func<Tensor> embed,
        Func<Tensor, int, Tensor> runLayer, Func<Tensor, float[]> project, int outputFloats = 0)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        return ForwardLayerPipeline(tokens, embed, (Func<Tensor, Tensor>)(hidden => RunOwnedLayers(hidden, tokens.Length, runLayer)), project,
            outputFloats);
    }

    /// <summary>
    /// The stage protocol with this node's layers run by <paramref name="runLocalLayers"/>: it receives the activation
    /// on local stage 0's device (taking ownership) and returns it after layer <see cref="LayerSplitPlan.EndLayer"/> - 1,
    /// where <paramref name="project"/> reads it when this node runs the last stage. For a model whose local stages are
    /// not single devices (tensor-parallel stages), which the per-layer form cannot express. The last stage's
    /// <paramref name="project"/> returns <paramref name="outputFloats"/> floats (0: one row of logits; a verify window's
    /// rows of logits are several).
    /// </summary>
    protected float[] ForwardLayerPipeline(int[] tokens, Func<Tensor> embed,
        Func<Tensor, Tensor> runLocalLayers, Func<Tensor, float[]> project, int outputFloats = 0)
    {
        if (outputFloats <= 0) outputFloats = Config.VocabSize;
        if (LayerPlacement == null) throw new InvalidOperationException("Layer placement has not been configured.");
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Length == 0) throw new ArgumentException("A forward requires at least one token.", nameof(tokens));
        int elements = checked(tokens.Length * Config.HiddenSize);
        Tensor hidden = null;
        SelectLayerDevice(0);
        try
        {
            if (LayerPlacement.IsFirst)
                hidden = embed();
            else
            {
                var input = new float[elements];
                LayerSplitGroup.Receive(input, elements, LayerPlacement.PreviousNode);
                hidden = new Tensor(_allocator, DType.Float32, tokens.Length, Config.HiddenSize);
                hidden.SetElementsAsFloat(input);
            }
            Tensor received = hidden;
            hidden = null;
            hidden = runLocalLayers(received);
            if (LayerPlacement.IsLast)
            {
                float[] result = project(hidden);
                if (result.Length != outputFloats)
                    throw new InvalidOperationException("The output stage returned an unexpected vocabulary size.");
                if (LayerPlacement.NodeId != 0) LayerSplitGroup.Send(result, result.Length, 0);
                return result;
            }

            var outgoing = TensorToFloatArray(hidden);
            if (outgoing.Length != elements) throw new InvalidOperationException("Invalid layer-stage activation shape.");
            LayerSplitGroup.Send(outgoing, elements, LayerPlacement.NextNode);
            if (LayerPlacement.NodeId != 0) return Array.Empty<float>();
            var logits = new float[outputFloats];
            LayerSplitGroup.Receive(logits, logits.Length, LayerPlacement.NodeOfStage(LayerPlacement.NodeCount - 1));
            return logits;
        }
        catch (Exception failure)
        {
            // A failed stage cannot participate in the next request: downstream
            // peers may already be waiting for this activation or its logits.
            // Close only the network: local pools still own the model's weights
            // and caches, whose cleanup must precede local-group disposal.
            try
            {
                if (LayerSplitGroup is IDistributedExecutionGroup distributed) distributed.Abort(failure);
                else LayerSplitGroup?.Dispose();
            }
            catch { /* preserve the stage error */ }
            throw;
        }
        finally
        {
            hidden?.Dispose();
            SelectLayerDevice(0);
        }
    }

    /// <summary>This node's layers one at a time, the activation moved through host memory to each local device in
    /// turn (single-device stages). Takes ownership of <paramref name="hidden"/>.</summary>
    private Tensor RunOwnedLayers(Tensor hidden, int rows, Func<Tensor, int, Tensor> runLayer)
    {
        try
        {
            int previousRank = 0;
            for (int layer = LayerPlacement.FirstLayer; layer < LayerPlacement.EndLayer; layer++)
            {
                int rank = LayerPlacement.LocalRank(layer);
                if (rank != previousRank)
                {
                    var values = TensorToFloatArray(hidden);
                    hidden.Dispose();
                    hidden = null;
                    SelectLayerDevice(rank);
                    hidden = new Tensor(_allocator, DType.Float32, rows, Config.HiddenSize);
                    hidden.SetElementsAsFloat(values);
                    previousRank = rank;
                }
                hidden = runLayer(hidden, layer);
            }
            return hidden;
        }
        catch
        {
            hidden?.Dispose();
            throw;
        }
    }
}
