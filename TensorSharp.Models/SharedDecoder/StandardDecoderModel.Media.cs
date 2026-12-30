// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models
{
    /// <summary>
    /// Media embeddings (an image's encoder rows), once for every family: the multimodal injector
    /// queues each span's rows at its offset in the next forward, and the forward copies them over the
    /// placeholder tokens' embeddings before the first layer.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        private readonly List<(Tensor Rows, int Offset, bool Vision)> _pendingMedia = new();

        /// <summary>Queue <paramref name="embeddings"/> [rows, hidden] for the next forward, written at
        /// its row <paramref name="insertPosition"/>; the forward takes ownership. A family with a media
        /// tower exposes this as its <c>IVisionCapableModel.SetVisionEmbeddings</c>.</summary>
        /// <param name="vision">The rows are an image's or a video frame's soft tokens: a block of the family's masks
        /// (<see cref="MediaAttention.SlidingLayers"/>). False for rows that are no block (Gemma 4's audio soft tokens).</param>
        protected void QueueMedia(Tensor embeddings, int insertPosition, bool vision = true)
        {
            ArgumentNullException.ThrowIfNull(embeddings);
            RefuseMediaOffFirstStage();
            if (embeddings.DimensionCount != 2 || embeddings.Sizes[1] != Config.HiddenSize)
                throw new ArgumentException(
                    $"{Config.Architecture}: media embeddings are [{string.Join(", ", embeddings.Sizes.ToArray())}], the decoder takes rows of {Config.HiddenSize}.",
                    nameof(embeddings));
            if (insertPosition < 0) throw new ArgumentOutOfRangeException(nameof(insertPosition));
            // A node of a multi-node pipeline as graphs: every node takes the span's place, length and kind (each node's steps,
            // prompt chunks, masks and row replay calls follow the forward's media), and the node that embeds takes its rows
            // (NodePipeline).
            MirrorNodeMedia(embeddings, insertPosition, vision);
            _pendingMedia.Add((embeddings, insertPosition, vision));
        }

        /// <summary><see cref="QueueMedia"/> for tests of the runtime's own media handling (families expose it through their
        /// multimodal interfaces).</summary>
        internal void QueueMediaForTests(Tensor embeddings, int insertPosition, bool vision = true)
            => QueueMedia(embeddings, insertPosition, vision);

        /// <summary>True while media embeddings wait for the forward that holds their rows (prompts are
        /// then not chunked, so the offsets stay the injector's).</summary>
        protected bool HasPendingMedia => _pendingMedia.Count > 0;

        /// <summary>Media rows are embedded where this node embeds tokens. A multi-node pipeline whose
        /// first stage is another node (node 0 runs the last stage by default) refuses them rather than
        /// dropping them.</summary>
        private void RefuseMediaOffFirstStage()
        {
            if (LayerSplitGroup?.NodeCount > 1 && LayerPlacement != null && !LayerPlacement.IsFirst && !RunsNodeGraphs)
                throw new NotSupportedException(
                    "Multi-node layer split runs node 0 as the last stage, so it cannot inject media embeddings. " +
                    $"Set {LayerSplitPlan.DriverStageVariable}=first on every node to serve images.");
        }

        /// <summary>A forward takes the queued media rows; its first row is KV index <paramref name="absoluteStart"/>. A
        /// family that keeps data beside the rows for later layers (Qwen3-VL's DeepStack taps) anchors it here, once: a
        /// forward split into pieces injects each piece's rows, the first piece starting at the forward's first row.
        /// Default: nothing.</summary>
        protected virtual void OnMediaInjected(int absoluteStart) { }

        /// <summary>How a forward's media rows attend, past the causal pattern every row attends under. A block is one run of
        /// consecutive vision rows of the forward (<see cref="QueueMedia"/>): an image's or a video frame's soft tokens between
        /// its begin and end markers (transformers' <c>get_block_sequence_ids_for_mask</c>). Rows of a later forward attend
        /// causally under every policy.</summary>
        protected internal enum MediaAttention
        {
            /// <summary>As text: causal on every layer (transformers' Gemma 4 with <c>use_bidirectional_attention = null</c>:
            /// E2B and E4B).</summary>
            Causal,

            /// <summary>On the sliding-window layers a vision row also reads the later rows of its own block; the window still
            /// bounds the keys before it, the full-attention layers stay causal, and rows that are not vision rows (text, audio
            /// soft tokens) are causal (transformers' <c>create_masks_for_vision_model</c> for
            /// <c>use_bidirectional_attention = "vision"</c>: sliding layers AND(sliding_window, OR(causal, blockwise)), full
            /// layers causal; llama.cpp's LLAMA_NON_CAUSAL_TYPE_SWA_ONLY; vLLM's gemma4_mm).</summary>
            SlidingLayers,

            /// <summary>Every media row of a step (images, frames and audio alike) reads every other one, on every layer and
            /// whatever a sliding layer's window: no reference's mask (the blocks are not apart, the full-attention layers
            /// are open). Which rows share a step is fixed by the prompt: a forward that carries media is cut on a grid of
            /// <see cref="MediaJointRows"/> rows over absolute positions (<see cref="InRingSteps"/>), and the scheduler ends
            /// no prefill step between the media rows of one window of it (<see cref="MediaStepPolicy"/>), so the rows that
            /// read one another are the same for a lone request and for one prefilled beside others.</summary>
            EveryLayerJointly,
        }

        /// <summary>How the media rows of a forward attend (<see cref="MediaAttention"/>); a block is read within the forward
        /// that carries it (a prompt with pending media is not chunked, and a forward the rings take in steps keeps a block in
        /// one step, <see cref="InRingSteps"/>), and earlier forwards' media rows are reached causally only. Default: causal,
        /// as text.</summary>
        protected virtual MediaAttention MediaRowAttention => MediaAttention.Causal;

        /// <summary>The checkpoint's <see cref="MediaRowAttention"/> (tests).</summary>
        internal MediaAttention MediaRowAttentionForTests => MediaRowAttention;

        /// <summary>Tests: the policy the forwards run under instead of the checkpoint's own (the masks of a policy on a
        /// fixture whose checkpoint does not select it); null: the checkpoint's.</summary>
        internal MediaAttention? MediaRowAttentionOverrideForTests { get; set; }

        /// <summary>The policy in effect.</summary>
        private MediaAttention MediaAttentionInEffect => MediaRowAttentionOverrideForTests ?? MediaRowAttention;

        /// <summary>
        /// The rows of a window of the grid <see cref="MediaAttention.EveryLayerJointly"/> reads media rows within: the rows
        /// a ring step carries (<see cref="RingStepRowsInUse"/>), which is where a lone prompt's forward was always cut when
        /// it started at position 0 on rings. On the grid the cut no longer moves with where a forward starts (a prefix
        /// reused from the cache, a step the scheduler ended earlier beside other requests), and a context its rings hold
        /// whole is cut the same way. Before the rings are planned, the rows they are planned with by default.
        /// </summary>
        internal int MediaJointRows => RingStepRowsInUse > 0 ? RingStepRowsInUse : RingStepRows;

        /// <summary>
        /// What the masks ask of everything that cuts a prompt into forwards (<see cref="IModelArchitecture.MediaStepPolicy"/>):
        /// nothing where media rows are causal; a block's span in one forward under <see cref="MediaAttention.SlidingLayers"/>
        /// (a forward that ended inside an image would leave its first rows computed without its last, and the K/V rows
        /// stay); the media rows of one grid window in one forward under <see cref="MediaAttention.EveryLayerJointly"/>.
        /// The planner knows a span's positions, not its kind, so under the first an audio clip's span is kept whole too
        /// (its rows are causal: harmless).
        /// </summary>
        public override MediaStepPolicy MediaStepPolicy => MediaAttentionInEffect switch
        {
            MediaAttention.SlidingLayers => MediaStepPolicy.WholeSpans,
            MediaAttention.EveryLayerJointly => MediaStepPolicy.JointWindows(MediaJointRows),
            _ => MediaStepPolicy.Any,
        };

        /// <summary>The grid a forward that carries the queued media is cut on (<see cref="MediaJointRows"/>), or 0: no
        /// media queued, or masks that do not read media rows jointly.</summary>
        private int PendingMediaGrid
            => _pendingMedia.Count > 0 && MediaAttentionInEffect == MediaAttention.EveryLayerJointly ? MediaJointRows : 0;

        /// <summary>Whether a forward of <paramref name="rows"/> rows from the cache's end runs as pieces
        /// (<see cref="InRingSteps"/>): more rows than a ring step carries, or queued media rows across a line of their
        /// grid.</summary>
        private bool RunsInPieces(int rows)
        {
            if (rows > _maxSequenceStepRows) return true;
            int grid = PendingMediaGrid;
            return grid > 0 && _cacheSeqLen % grid + rows > grid;
        }

        /// <summary>The rows of the forward being run whose masks <see cref="MediaRowAttention"/> opens (set when its media are
        /// injected, cleared when the next forward embeds): row i of the forward is a vision row, or, under
        /// <see cref="MediaAttention.EveryLayerJointly"/>, any media row; null without any, and under
        /// <see cref="MediaAttention.Causal"/>.</summary>
        private bool[] _visionRows;

        /// <summary>
        /// Whether the family's stream input (<see cref="EmitStreamInput"/>) tells a forward's media rows from its token rows,
        /// through <see cref="GraphStep.InjectedRows"/>, whatever their attention: Inkling 2 norms its token embeddings and
        /// takes an image's rows as the tower made them. Default: no.
        /// </summary>
        protected virtual bool StreamInputReadsMediaRows => false;

        /// <summary>The media rows of the forward being run (vision and audio alike), for
        /// <see cref="StreamInputReadsMediaRows"/> (set and cleared as <see cref="_visionRows"/>), or null.</summary>
        private bool[] _injectedRows;

        /// <summary>The media rows of a step of <paramref name="rows"/> rows of <paramref name="sequences"/> sequences for its
        /// stream input (<see cref="StreamInputReadsMediaRows"/>), or null.</summary>
        private bool[] InjectedRowsOfStep(int rows, int sequences)
            => _injectedRows != null && sequences == 1 && _injectedRows.Length == rows ? _injectedRows : null;

        /// <summary>The vision rows a step of <paramref name="rows"/> rows of <paramref name="sequences"/> sequences opens its masks
        /// for (<see cref="MediaRowAttention"/>), or null.</summary>
        private bool[] VisionRowsOfStep(int rows, int sequences)
            => _visionRows != null && sequences == 1 && _visionRows.Length == rows ? _visionRows : null;

        /// <summary>Whether a step of <paramref name="rows"/> rows of <paramref name="sequences"/> sequences is the forward that
        /// carries the queued media rows: its masks or its stream input follow them, row by row, so it is traced for itself,
        /// neither run as a kept decode step moved on to its positions nor kept for a later step to move
        /// (<see cref="GraphStep.CarriesMedia"/>).</summary>
        private bool CarriesMedia(int rows, int sequences)
            => VisionRowsOfStep(rows, sequences) != null || InjectedRowsOfStep(rows, sequences) != null;

        private unsafe void InjectMedia(Tensor hidden, int absoluteStart)
        {
            if (_pendingMedia.Count == 0) return;
            OnMediaInjected(absoluteStart);
            int dim = Config.HiddenSize, rows = (int)hidden.Sizes[0];
            MediaAttention attention = MediaAttentionInEffect;
            if (attention != MediaAttention.Causal || StreamInputReadsMediaRows)
            {
                bool[] mediaRows = StreamInputReadsMediaRows ? new bool[rows] : null, visionRows = null;
                foreach (var (media, offset, vision) in _pendingMedia)
                {
                    bool opens = attention == MediaAttention.EveryLayerJointly || (vision && attention == MediaAttention.SlidingLayers);
                    if (opens) visionRows ??= new bool[rows];
                    for (int i = 0; i < media.Sizes[0] && offset + i < rows; i++)
                    {
                        if (mediaRows != null) mediaRows[offset + i] = true;
                        if (opens) visionRows[offset + i] = true;
                    }
                }
                _visionRows = visionRows;
                _injectedRows = mediaRows;
            }
            // A node that does not embed holds no rows of the forward (its stages take the previous node's stream): only the
            // media rows' places count there.
            if (!EmbedsOnThisNode)
            {
                DropPendingMedia();
                return;
            }
            float* destination = GetFloatPtr(hidden);
            try
            {
                foreach (var (media, offset, _) in _pendingMedia)
                {
                    int count = (int)media.Sizes[0];
                    if (offset + count > rows)
                        throw new InvalidOperationException(
                            $"{Config.Architecture}: {count} media rows at offset {offset} overrun a {rows}-row forward (absolute position {absoluteStart}).");
                    long bytes = (long)count * dim * sizeof(float);
                    Buffer.MemoryCopy(GetFloatPtr(media), destination + (long)offset * dim, bytes, bytes);
                }
            }
            finally
            {
                DropPendingMedia();
            }
            HostWritten(hidden);
        }

        private void DropPendingMedia()
        {
            foreach (var (media, _, _) in _pendingMedia) media.Dispose();
            _pendingMedia.Clear();
        }

        // ================================================================ in a step over several requests' slots

        /// <summary>
        /// Whether prompts with media run in the step's one forward with the other requests' rows (<see cref="TryTakeMediaRows"/>), each request's media
        /// written over its own rows, instead of one forward after another: a media row is then a row like any other, at the position its place in the
        /// prompt gives it (what a table or a mask says of a forward's rows, it says of one sequence's). A spoken turn is two prompts with the same clip,
        /// the question whether the user has finished and the reply's beginning: 53 and 63 rows of Sophon-Realtime v2 took a Mac 330 ms one after the
        /// other. Opted in per family. Default: no.
        /// </summary>
        protected virtual bool MediaRowsShareSteps => false;

        /// <summary>The media rows of the step being run, by request, each run of them at the position of its first.</summary>
        private Dictionary<string, List<(Tensor Rows, int Position)>> _stepMedia;

        /// <summary>Prompt chunks whose media rows entered a step over slots (tests).</summary>
        internal int MediaChunksInSlotSteps { get; private set; }

        public bool TryTakeMediaRows(string requestId, int start)
        {
            if (!MediaRowsShareSteps || MediaAttentionInEffect != MediaAttention.Causal || StreamInputReadsMediaRows || _pendingPositionTable != null
                || !_mesh.IsSingleDevice || _rankGraphs || IsMultiNodePipeline || !SupportsPerSequenceFusedForward) return false;
            if (_pendingMedia.Count == 0) return true;   // (its media lie in other chunks)
            _stepMedia ??= new Dictionary<string, List<(Tensor, int)>>(StringComparer.Ordinal);
            if (!_stepMedia.TryGetValue(requestId, out var rows)) _stepMedia[requestId] = rows = new List<(Tensor, int)>();
            foreach (var (media, offset, _) in _pendingMedia) rows.Add((media, checked(start + offset)));
            _pendingMedia.Clear();
            MediaChunksInSlotSteps++;
            return true;
        }

        public void DropMediaRows()
        {
            if (_stepMedia == null) return;
            foreach (var rows in _stepMedia.Values)
                foreach (var (media, _) in rows) media.Dispose();
            _stepMedia.Clear();
        }

        /// <summary>Whether the step's rows [<paramref name="starts"/>[s], + <paramref name="counts"/>[s]) of some request hold media.</summary>
        private bool StepHoldsMedia(IReadOnlyList<string> requestIds, int[] starts, int[] counts)
        {
            if (_stepMedia is not { Count: > 0 }) return false;
            for (int s = 0; s < requestIds.Count; s++)
                if (_stepMedia.TryGetValue(requestIds[s], out var rows))
                    foreach (var (media, position) in rows)
                        if (position < starts[s] + counts[s] && position + media.Sizes[0] > starts[s]) return true;
            return false;
        }

        /// <summary>Writes the step's media over the embeddings of the tokens they stand for: request s's rows are those from
        /// <paramref name="first"/>[s] on. A step may run in pieces, and again (<see cref="TryForwardSlots"/>): the media stay until it is over.</summary>
        private unsafe void InjectStepMedia(Tensor embedded, IReadOnlyList<string> requestIds, int[] first, int[] starts, int[] counts)
        {
            if (!StepHoldsMedia(requestIds, starts, counts)) return;
            int dim = Config.HiddenSize;
            float* destination = GetFloatPtr(embedded);
            for (int s = 0; s < requestIds.Count; s++)
            {
                if (!_stepMedia.TryGetValue(requestIds[s], out var rows)) continue;
                foreach (var (media, position) in rows)
                {
                    int from = Math.Max(position, starts[s]), to = Math.Min(position + (int)media.Sizes[0], starts[s] + counts[s]);
                    if (from >= to) continue;
                    long bytes = (long)(to - from) * dim * sizeof(float);
                    Buffer.MemoryCopy(GetFloatPtr(media) + (long)(from - position) * dim, destination + (long)(first[s] + from - starts[s]) * dim, bytes, bytes);
                }
            }
            HostWritten(embedded);
        }
    }
}
