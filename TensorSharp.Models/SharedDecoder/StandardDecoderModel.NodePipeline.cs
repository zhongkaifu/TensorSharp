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

        /// <summary>Whether this node embeds the forward's rows (one process, or the node that runs the first stage).</summary>
        private bool EmbedsOnThisNode => !ReceivesNodeStage || !RunsNodeGraphs;

        /// <summary>[insert position, rows]: a media span the driver queued, on every node (<see cref="MirrorNodeMedia"/>).</summary>
        private const int NodeControlMedia = TpControlModelFirst + 50;

        /// <summary>
        /// The driver's media span on every node of a multi-node pipeline as graphs: each node's forward then carries the same
        /// media rows (its prompt chunks, its row replay calls and the family's per-row choices: V4.1's visual router bias and
        /// Engram mask read the rows' places), and the node that embeds gets the rows themselves (after the control, on the same
        /// connection). Nothing on one process or a worker.
        /// </summary>
        private void MirrorNodeMedia(Tensor embeddings, int insertPosition)
        {
            if (!IsDistributedDriver || !IsMultiNodePipeline || !RunsNodeGraphs) return;
            int rows = (int)embeddings.Sizes[0];
            BroadcastModelControl(NodeControlMedia, new[] { insertPosition, rows });
            int first = LayerPlacement.NodeOfStage(0);
            if (first != LayerPlacement.NodeId)
            {
                float[] values = embeddings.GetElementsAsFloat(checked(rows * Config.HiddenSize));
                LayerSplitGroup.Send(values, values.Length, first);
            }
        }

        /// <summary>A worker's side of <see cref="MirrorNodeMedia"/>: the span's rows where this node embeds, else its place and
        /// length alone (a [rows, 1] stand-in the forward drops).</summary>
        private void TakeNodeMedia(int insertPosition, int rows)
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
            _pendingMedia.Add((media, insertPosition));
        }

        /// <summary>A step's input rows on a node that does not embed: a placeholder of <paramref name="tokens"/>' rows, which
        /// none of its stages reads (its first stage takes the previous node's stream, <see cref="ReceiveNodeStage"/>), with the
        /// step's tokens recorded as <see cref="EmbedStep"/> records them (a family's per-token state reads them).</summary>
        private Tensor EmbedForNode(int[] tokens)
        {
            if (EmbedsOnThisNode) return EmbedStep(tokens);
            StepTokens = tokens;
            _mediaRows = null;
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
            var body = new float[checked((int)total)];
            if (total > 0) LayerSplitGroup.Receive(body, body.Length, source);
            Tensor input = null, carry = null;
            try
            {
                input = CreateFloatTensor(body.AsSpan(0, (int)streamFloats).ToArray(), rows, width);
                HostWritten(input);
                if (carryWidth > 0)
                {
                    carry = CreateFloatTensor(body.AsSpan((int)streamFloats, (int)carryFloats).ToArray(), rows, carryWidth);
                    HostWritten(carry);
                }
                float[] extra = extraFloats < 0 ? null : body.AsSpan((int)(streamFloats + carryFloats), extraFloats).ToArray();
                Census.NodeHandOffs++;
                Census.NodeHandOffBytes += total * sizeof(float);
                return (input, carry, extra);
            }
            catch
            {
                input?.Dispose();
                carry?.Dispose();
                throw;
            }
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
            var body = new float[checked((int)total)];
            Array.Copy(hidden, 0, body, 0, streamFloats);
            if (carryFloats > 0) Array.Copy(carry, 0, body, streamFloats, carryFloats);
            if (extraFloats > 0) Array.Copy(extra, 0, body, streamFloats + carryFloats, extraFloats);
            LayerSplitGroup.Send(header, header.Length, next);
            if (total > 0) LayerSplitGroup.Send(body, body.Length, next);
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
