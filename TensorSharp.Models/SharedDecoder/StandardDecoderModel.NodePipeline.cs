// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Models
{
    /// <summary>
    /// A multi-node layer split as whole-forward graphs (docs/design/deepseek-unified.md §3.12, D12). Every node runs the same
    /// forward calls (the driver broadcasts each one, ModelBase), so every node takes the same steps through the same code as
    /// one process does: the same prompt chunks, row replay calls and step shapes. A node runs the graphs of its own local stages
    /// (<see cref="TryRunStagedGraphStep"/>); what crosses a node boundary is what crosses a local stage boundary:
    /// <list type="bullet">
    /// <item>the residual stream [rows, <see cref="StreamWidth"/>] (a hyper-connection family's whole stream);</item>
    /// <item>the family's stage carry [rows, <see cref="StageCarryWidth"/>];</item>
    /// <item>the family's stage extra (<see cref="EmitStageExtra"/>, any size).</item>
    /// </list>
    /// The rows are those the step runs past its last layer on the sending node: a row replay cut on an earlier node is
    /// already in them. The node that runs the last stage returns the logits; node 0 receives them when another node runs
    /// it. Only the first stage's node embeds (the others hold no embedding).
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>The hand-off header's words: rows, stream width, carry width, extra floats (-1: none).</summary>
        private const int NodeStageHeaderWords = 4;

        /// <summary>Tests: this node's share of a multi-node pipeline (null without a layer plan).</summary>
        internal LayerSplitPlan LayerPlanForTests => LayerPlacement;

        /// <summary>Whether this load is a node of a multi-node pipeline that runs its stages as graphs.</summary>
        private bool RunsNodeGraphs => IsMultiNodePipeline && GraphUnsupportedReason() == null;

        /// <summary>Whether this node's first local stage takes its input from the previous node (it does not embed).</summary>
        private bool ReceivesNodeStage => IsMultiNodePipeline && LayerPlacement is { IsFirst: false };

        /// <summary>Whether this node's last local stage hands its output to the next node (it does not run the head).</summary>
        private bool SendsNodeStage => IsMultiNodePipeline && LayerPlacement is { IsLast: false };

        /// <summary>
        /// The pipeline position of <paramref name="layer"/> relative to this node's local stages, for a family that compares
        /// stages (V4.1's stage carry and KV-source mirrors): the layer's local stage where this node owns it, -1 for a layer of an
        /// earlier node and <see cref="Placement.DeviceMesh.Stages"/> for a layer of a later one. Ordered like the pipeline, so
        /// "an earlier stage", "the same stage" and "a later stage" read alike on one node and over several. 0 without a mesh.
        /// </summary>
        protected int PipelineStageOf(int layer)
        {
            if (_mesh == null) return 0;
            if (LayerPlacement is { } plan && !plan.Owns(PlacementLayer(layer)))
                return layer < plan.FirstLayer ? -1 : _mesh.Stages;
            return _mesh.StageOf(layer);
        }

        /// <summary>Whether the decoder layers are split into whole-layer stages anywhere in the pipeline (several local stages,
        /// or a node of a multi-node pipeline): a family's state that crosses stage boundaries applies.</summary>
        protected bool SplitsWholeLayers => _mesh is { Stages: > 1 } || IsMultiNodePipeline;

        /// <summary>A family-block drafter's target layers (clamped to the stack's end) as the nodes of a multi-node pipeline
        /// agreed them before the plan (<see cref="AgreeOnDrafterTargets"/>), whichever node was given the drafter; null without.</summary>
        private int[] _nodeDraftTargets;

        /// <summary>
        /// A multi-node pipeline with a drafter drafts on the head's node, and every node plans what the drafter changes alike:
        /// its bytes on the head's stage (any drafter: a node that weighed them alone split the layers otherwise), and for a
        /// family-block drafter (DSpark), which must find every target layer on the head's node, no stage after its first target
        /// and the row replay its targets allow. What any node was given (the driver's <c>--draft-model</c>) is voted to every
        /// node before the layer plan.
        /// </summary>
        private void AgreeOnDrafterTargets()
        {
            if (!IsMultiNodePipeline || LayerSplitGroup is not INestedTensorParallelGroup nested) return;
            // [target votes (the stack's layers and its end) | each node's drafter bytes in MiB at its id]: the drafter's bytes
            // weigh on the head's stage in every node's plan, or the nodes would split the layers differently.
            int nodes = LayerSplitGroup.NodeCount, votesAt = Config.NumLayers + 1;
            var votes = new float[votesAt + nodes];
            if (_pendingDraftTargets != null)
                foreach (int target in _pendingDraftTargets) votes[Math.Clamp(target, 0, Config.NumLayers)] = 1;
            votes[votesAt + LayerSplitGroup.NodeId] = (float)((_pendingDraftBytes + (1L << 20) - 1) >> 20);
            nested.CrossNodeAllReduce(votes, votes.Length);
            float mib = 0;
            for (int n = 0; n < nodes; n++) mib = Math.Max(mib, votes[votesAt + n]);
            if (mib > 0)
            {
                _pendingDraftBytes = (long)mib << 20;
                // A drafter embeds its tokens with the trunk's table (DFlashEmbedding): the head's node loads it too.
                DrafterReadsTrunkEmbedding = true;
            }
            var targets = new System.Collections.Generic.List<int>();
            for (int l = 0; l < votesAt; l++)
                if (votes[l] > 0) targets.Add(l);
            if (targets.Count == 0) return;
            _nodeDraftTargets = targets.ToArray();
            if (_pendingDraftFirstLayer < 0) _pendingDraftFirstLayer = Math.Min(targets[0], Config.NumLayers - 1);
        }

        /// <summary>After the plan: a node that does not draft learns the drafter's targets (<see cref="DrafterReadsOnAnotherNode"/>).</summary>
        private void DrafterTargetsAgreed()
        {
            if (_nodeDraftTargets != null && IsMultiNodePipeline && !DraftsOnThisNode)
                DrafterReadsOnAnotherNode((int[])_nodeDraftTargets.Clone());
        }

        /// <summary>
        /// A node of a multi-node pipeline that does not draft: the drafter the driver attaches reads <paramref name="targets"/>.
        /// A family whose own choices follow the drafter (V4.1's row replay: off when a target is at or before its replay layer)
        /// makes them here as the driver makes them when it attaches, so every node takes the same steps. Default: nothing.
        /// </summary>
        private protected virtual void DrafterReadsOnAnotherNode(int[] targets) { }

        /// <summary>Whether this node embeds the forward's rows (one process, or the node that runs the first stage).</summary>
        private bool EmbedsOnThisNode => !ReceivesNodeStage || !RunsNodeGraphs;

        /// <summary>[insert position, rows, vision (1) or not (0)]: a media span the driver queued, on every node
        /// (<see cref="MirrorNodeMedia"/>).</summary>
        private const int NodeControlMedia = TpControlModelFirst + 50;

        /// <summary>
        /// The driver's media span on every node of a multi-node pipeline as graphs: each node's forward then carries the same
        /// media rows (its prompt chunks, its masks (<see cref="MediaRowAttention"/>), its row replay calls and the family's
        /// per-row choices: V4.1's visual router bias and Engram mask read the rows' places), and the node that embeds gets the
        /// rows themselves (after the control, on the same connection). Nothing on one process or a worker.
        /// </summary>
        private void MirrorNodeMedia(Tensor embeddings, int insertPosition, bool vision)
        {
            if (!IsDistributedDriver || !IsMultiNodePipeline || !RunsNodeGraphs) return;
            int rows = (int)embeddings.Sizes[0];
            BroadcastModelControl(NodeControlMedia, new[] { insertPosition, rows, vision ? 1 : 0 });
            int first = LayerPlacement.NodeOfStage(0);
            if (first != LayerPlacement.NodeId)
            {
                float[] values = embeddings.GetElementsAsFloat(checked(rows * Config.HiddenSize));
                LayerSplitGroup.Send(values, values.Length, first);
            }
        }

        /// <summary>A worker's side of <see cref="MirrorNodeMedia"/>: the span's rows where this node embeds, else its place,
        /// length and kind alone (a [rows, 1] stand-in the forward drops).</summary>
        private void TakeNodeMedia(int insertPosition, int rows, bool vision)
        {
            if (insertPosition < 0 || rows < 1) throw new InvalidOperationException($"A media span of {rows} rows at {insertPosition}.");
            Tensor media;
            if (LayerPlacement.IsFirst)
            {
                var values = new float[checked(rows * Config.HiddenSize)];
                LayerSplitGroup.Receive(values, values.Length, 0);
                media = new Tensor(_allocator, DType.Float32, rows, Config.HiddenSize);
                media.SetElementsAsFloat(values);
                HostWritten(media);
            }
            else media = new Tensor(_allocator, DType.Float32, rows, 1);
            _pendingMedia.Add((media, insertPosition, vision));
        }

        /// <summary>A step's input rows on a node that does not embed: a placeholder of <paramref name="tokens"/>' rows, which
        /// none of its stages reads (its first stage takes the previous node's stream, <see cref="ReceiveNodeStage"/>), with the
        /// step's tokens recorded as <see cref="EmbedStep"/> records them (a family's per-token state reads them).</summary>
        private Tensor EmbedForNode(int[] tokens)
        {
            if (EmbedsOnThisNode) return EmbedStep(tokens);
            StepTokens = tokens;
            _visionRows = null;
            _injectedRows = null;
            return new Tensor(_allocator, DType.Float32, tokens.Length, 1);
        }

        /// <summary>
        /// The previous node's hand-off for this node's first local stage: the stream and the family's carry as tensors on that
        /// stage's device, and its stage extra. A row replay whose layer an earlier node holds cut the rows there: the step's
        /// rows, first rows, counts and starts become the kept ones (as a local stage after the replay layer takes them).
        /// </summary>
        private (Tensor Input, Tensor Carry, float[] Extra) ReceiveNodeStage((int[] Starts, int[] Keep)? replay, ref int rows,
            ref int[] first, ref int[] counts, ref int[] starts)
        {
            CutNodeRows(replay, ref rows, ref first, ref counts, ref starts);
            return ReceiveNodeRows(rows);
        }

        /// <summary>Whether a hand-off to this node is the stream alone (no family carry, no stage extra): its first stage's input
        /// can be made, and its graph traced and built, before the hand-off arrives (<see cref="PrepareNodeStage"/>).</summary>
        private bool PrebuildsNodeStage => StageCarryWidth == 0 && !HandsStageExtra;

        /// <summary>
        /// The tensor the previous node's stream hand-off of this step will land in (<see cref="ReceiveNodeRows(int, Tensor)"/>),
        /// before it arrives, on the active stage's device; the step's rows cut as <see cref="ReceiveNodeStage"/> cuts them.
        /// </summary>
        private Tensor PrepareNodeStage((int[] Starts, int[] Keep)? replay, ref int rows, ref int[] first, ref int[] counts, ref int[] starts)
        {
            CutNodeRows(replay, ref rows, ref first, ref counts, ref starts);
            return NodeRowsLanding(rows, StreamWidth) ?? new Tensor(_allocator, DType.Float32, rows, StreamWidth);
        }

        /// <summary>A row replay whose layer an earlier node holds cut the rows there: the step's rows, first rows, counts and
        /// starts become the kept ones.</summary>
        private void CutNodeRows((int[] Starts, int[] Keep)? replay, ref int rows, ref int[] first, ref int[] counts, ref int[] starts)
        {
            if (replay is { } plan && RowReplay.Active && LayerPlacement.FirstLayer > RowReplay.Layer)
            {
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

        /// <summary>
        /// The previous node's hand-off of <paramref name="rows"/> rows (a step's, or a pipelined prompt's chunk's: as the
        /// sender's last stage handed them on): the stream and the family's carry as tensors on the active stage's device, and
        /// its stage extra. The stream alone (no carry, no extra: GLM-5.3 Flash's hyper-connection streams) is received straight
        /// into its tensor's host memory where the tensor has one (GGML's, the managed backend's): through a fresh array, then a
        /// copy into the tensor, a ~512-row prompt's 32 MB stream took 21-71 ms on the receiving node, on the critical path of
        /// every hand-off (GLM-5.3 Flash over two nodes of two A40s; the sender's write 5-8 ms; S10b).
        /// </summary>
        /// <param name="into">The stream's tensor, made before the hand-off arrived (<see cref="PrepareNodeStage"/>; the caller's), or
        /// null: one is made here. A hand-off into it must be the stream alone.</param>
        private (Tensor Input, Tensor Carry, float[] Extra) ReceiveNodeRows(int rows, Tensor into = null)
        {
            var header = new float[NodeStageHeaderWords];
            int source = LayerPlacement.PreviousNode;
            LayerSplitGroup.Receive(header, header.Length, source);
            int sentRows = BitConverter.SingleToInt32Bits(header[0]), width = BitConverter.SingleToInt32Bits(header[1]);
            int carryWidth = BitConverter.SingleToInt32Bits(header[2]), extraFloats = BitConverter.SingleToInt32Bits(header[3]);
            if (sentRows != rows || width != StreamWidth || carryWidth != StageCarryWidth || extraFloats < -1)
                throw new InvalidOperationException($"{Config.Architecture}: node {LayerPlacement.NodeId} expected {rows} rows of " +
                    $"{StreamWidth} (carry {StageCarryWidth}) from node {source}, which sent {sentRows} of {width} (carry {carryWidth}, " +
                    $"extra {extraFloats}).");
            long streamFloats = (long)rows * width, carryFloats = (long)rows * carryWidth;
            long total = checked(streamFloats + carryFloats + Math.Max(0, extraFloats));
            if (into != null && total != streamFloats)
                throw new InvalidOperationException($"{Config.Architecture}: node {LayerPlacement.NodeId} traced its first stage for the stream alone, " +
                    $"and node {source} sent a carry of {carryWidth} or an extra of {extraFloats} beside it.");
            Tensor input = null, carry = null;
            try
            {
                input = into ?? (total == streamFloats ? NodeRowsLanding(rows, width) : null);
                input ??= new Tensor(_allocator, DType.Float32, rows, width);
                float[] extra = null;
                if (total == streamFloats && total > 0 && HostAddressable(input))
                {
                    input.Storage.EnsureHostReadable();
                    unsafe
                    {
                        LayerSplitGroup.Receive(new Span<float>((float*)TensorComputePrimitives.GetStoragePointer(input), checked((int)total)),
                            source);
                    }
                }
                else
                {
                    var body = new float[checked((int)total)];
                    if (total > 0) LayerSplitGroup.Receive(body, body.Length, source);
                    CopyIntoTensor(input, body, 0, streamFloats);
                    if (carryWidth > 0)
                    {
                        carry = new Tensor(_allocator, DType.Float32, rows, carryWidth);
                        CopyIntoTensor(carry, body, streamFloats, carryFloats);
                        HostWritten(carry);
                    }
                    if (extraFloats >= 0) extra = body.AsSpan((int)(streamFloats + carryFloats), extraFloats).ToArray();
                }
                HostWritten(input);
                Census.NodeHandOffs++;
                Census.NodeHandOffBytes += total * sizeof(float);
                return (input, carry, extra);
            }
            catch
            {
                if (into == null) input?.Dispose();
                carry?.Dispose();
                throw;
            }
        }

        /// <summary>A prompt's stream hand-offs of up to this many rows land in <see cref="_nodeRowsLanding"/> (a 1,024-row
        /// pipelined chunk of GLM-5.3 Flash's four 4,096-wide streams is 64 MB); longer ones, and a step's few rows, in a tensor
        /// of their own.</summary>
        private const int NodeRowsLandingRows = 1024;

        /// <summary>
        /// The tensor a prompt's stream hand-offs land in, on this node's first local stage, kept across them (each hand-off a
        /// view of its first rows): GGML's host pool hands buffers past 8 MB back to the system on CUDA, so a ~512-row hand-off's
        /// 32 MB tensor of its own was a fresh mapping every time, each of its pages faulted in by the receive (on glm-c a 32 MB
        /// loopback receive took 22-24 ms into fresh pages against 9-11 into warm ones). Its rows are read by the stage's run
        /// before the next hand-off lands (each run uploads its inputs; a wavefront's runs end before the next is built).
        /// </summary>
        private Tensor _nodeRowsLanding;

        /// <summary>[<paramref name="rows"/>, <paramref name="width"/>] of <see cref="_nodeRowsLanding"/> (made on the active
        /// stage's device the first time), or null where a hand-off takes a tensor of its own.</summary>
        private Tensor NodeRowsLanding(int rows, int width)
        {
            if (rows <= SmallChunkRows || rows > NodeRowsLandingRows || _nodeRowsLandingRefused) return null;
            if (_nodeRowsLanding is not { } landing || !ReferenceEquals(landing.Allocator, _allocator) || landing.Sizes[1] != width)
            {
                _nodeRowsLanding?.Dispose();
                _nodeRowsLanding = null;
                landing = new Tensor(_allocator, DType.Float32, NodeRowsLandingRows, width);
                if (!HostAddressable(landing))
                {
                    // (A device's own memory, which the transport cannot write: every hand-off takes a tensor of its own.)
                    landing.Dispose();
                    _nodeRowsLandingRefused = true;
                    return null;
                }
                _nodeRowsLanding = landing;
            }
            return landing.Narrow(0, 0, rows);
        }

        private bool _nodeRowsLandingRefused;

        /// <summary>Whether <paramref name="tensor"/>'s storage is host memory the transport may write (GGML's tensors are
        /// host buffers the devices mirror; the managed backend's are host arrays).</summary>
        private static bool HostAddressable(Tensor tensor)
            => tensor.Storage is TensorSharp.GGML.GgmlStorage or TensorSharp.Cpu.CpuStorage;

        /// <summary>Values [<paramref name="offset"/>, +<paramref name="count"/>) of <paramref name="source"/> into
        /// <paramref name="tensor"/> (whatever its storage).</summary>
        private static unsafe void CopyIntoTensor(Tensor tensor, float[] source, long offset, long count)
        {
            if (count <= 0) return;
            fixed (float* values = &source[offset])
                tensor.Storage.CopyToStorage(tensor.StorageOffset, (IntPtr)values, count * sizeof(float));
        }

        /// <summary>This node's last local stage's output to the next node: <paramref name="rows"/> rows of the stream, the
        /// family's carry (null without one) and its stage extra (null: none), as one header and one body.</summary>
        private void SendNodeStage(float[] hidden, float[] carry, float[] extra, int rows)
        {
            long streamFloats = (long)rows * StreamWidth, carryFloats = StageCarryWidth > 0 ? (long)rows * StageCarryWidth : 0;
            if (hidden == null || hidden.LongLength < streamFloats)
                throw new InvalidOperationException($"{Config.Architecture}: the stage's stream holds {hidden?.LongLength ?? 0} values for {rows} x {StreamWidth}.");
            if (carryFloats > 0 && (carry == null || carry.LongLength < carryFloats))
                throw new InvalidOperationException($"{Config.Architecture}: the stage's carry holds {carry?.LongLength ?? 0} values for {rows} x {StageCarryWidth}.");
            int extraFloats = extra?.Length ?? -1;
            var header = new float[NodeStageHeaderWords]
            {
                BitConverter.Int32BitsToSingle(rows), BitConverter.Int32BitsToSingle(StreamWidth),
                BitConverter.Int32BitsToSingle(StageCarryWidth), BitConverter.Int32BitsToSingle(extraFloats),
            };
            int next = LayerPlacement.NextNode;
            long total = checked(streamFloats + carryFloats + Math.Max(0, extraFloats));
            // The stream alone goes from the stage's output as it is; otherwise one body of the three, as the receiver takes it.
            float[] body = hidden;
            if (total != streamFloats)
            {
                body = new float[checked((int)total)];
                Array.Copy(hidden, 0, body, 0, streamFloats);
                if (carryFloats > 0) Array.Copy(carry, 0, body, streamFloats, carryFloats);
                if (extraFloats > 0) Array.Copy(extra, 0, body, streamFloats + carryFloats, extraFloats);
            }
            LayerSplitGroup.Send(header, header.Length, next);
            if (total > 0) LayerSplitGroup.Send(body, checked((int)total), next);
            Census.NodeHandOffs++;
            Census.NodeHandOffBytes += total * sizeof(float);
        }

        /// <summary>
        /// A step's logits on node 0 (the driver, which samples): the node that runs the last stage sends its
        /// <paramref name="floats"/> logits there when it is another node; every other node returns null.
        /// </summary>
        private float[] ExchangeNodeLogits(float[] logits, int floats)
        {
            if (!IsMultiNodePipeline) return logits;
            LayerSplitPlan plan = LayerPlacement;
            int last = plan.NodeOfStage(plan.NodeCount - 1);
            if (last == 0) return plan.NodeId == 0 ? logits : null;
            if (plan.NodeId == last)
            {
                if (logits == null || logits.Length < floats)
                    throw new InvalidOperationException($"{Config.Architecture}: the last stage made {logits?.Length ?? 0} logits, not {floats}.");
                LayerSplitGroup.Send(logits, floats, 0);
                return null;
            }
            if (plan.NodeId != 0) return null;
            var received = new float[floats];
            LayerSplitGroup.Receive(received, floats, last);
            return received;
        }
    }
}
