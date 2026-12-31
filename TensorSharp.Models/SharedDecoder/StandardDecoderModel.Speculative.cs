// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;

using TensorSharp.Graph;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// Speculative decoding for every family on the runtime, once. The trunk side is a step
    /// graph over the request's slot that returns every row's logits and the hidden rows a
    /// drafter reads (the residuals entering DFlash's target layers, or the final-normed rows);
    /// a verify window of a hybrid stack keeps its recurrent state before and after each row, so
    /// the accept count selects the accepted prefix's state with no second forward and attention
    /// needs only a position rewind. Drafting is <see cref="ModelBase"/>'s generic DFlash /
    /// DFlash2 / DSpine drafter; a family adds nothing but its recurrent snapshot commit.
    /// </summary>
    public abstract partial class StandardDecoderModel : ISpeculativeModel
    {
        private int _verifyRows;   // a verify whose recurrent state awaits its accept count

        /// <summary>A family's cached graphs that bind the slots' buffers (dropped with the step graphs).</summary>
        protected virtual void OnGraphCacheCleared() { }

        /// <summary>A verify (or a prompt chunk through SpecForward) left the active request's recurrent state
        /// awaiting an accept count: settle it as fully accepted before anything else uses that state.</summary>
        private void SettlePendingVerify()
        {
            if (_verifyRows <= 1) return;
            int rows = _verifyRows;
            _verifyRows = 0;
            CommitRecurrentPrefix(rows, rows);
        }

        /// <summary>Set the active request's recurrent states to those after <paramref name="kept"/>
        /// rows of the last <paramref name="rows"/>-row verify (0: before it). Hybrid stacks only. The
        /// per-op path's states keep their own window (<see cref="RecurrentState.BeginVerify"/>); a
        /// family whose graphs keep it in device buffers overrides this.</summary>
        protected virtual void CommitRecurrentPrefix(int kept, int rows)
        {
            // The runtime's own short-conv states keep a graph verify window in device buffers: their copy programs first.
            CommitShortConvWindows(kept, rows);
            foreach (RecurrentState state in ActiveRecurrentStates())
                state.CommitVerify(kept);
        }

        protected System.Collections.Generic.IEnumerable<RecurrentState> ActiveRecurrentStates()
        {
            if (_recurrentPrimary == null) yield break;
            foreach (RecurrentState[] layer in _recurrentPrimary)
                if (layer != null)
                    foreach (RecurrentState state in layer)
                        if (state != null) yield return state;
        }

        /// <summary>The active request's recurrent state of (layer, rank 0).</summary>
        protected RecurrentState ActiveRecurrentState(int layer) => _recurrentPrimary?[layer]?[0];

        /// <summary>Tensor-parallel rank <paramref name="rank"/>'s state of <paramref name="layer"/> (null past the layer's ranks).</summary>
        protected RecurrentState ActiveRecurrentState(int layer, int rank)
            => _recurrentPrimary?[layer] is { } ranks && rank < ranks.Length ? ranks[rank] : null;

        /// <summary>Compile <paramref name="program"/> for device (<paramref name="stage"/>, <paramref name="rank"/>): its own
        /// executor, or a compiling executor's plan for that device. On one device or a whole-layer split, the current
        /// stage's executor (the caller entered the stage).</summary>
        protected IGraphPlan CompileForDevice(GraphProgram program, int stage, int rank)
        {
            if (_mesh.TensorParallel == 1) return GraphExecutor.Compile(program);
            IGraphExecutor executor = ExecutorFor(_mesh.Allocator(stage, rank));
            return executor is IRankedGraphExecutor ranked
                ? ranked.CompileForRank(program, _mesh.GlobalDevice(stage, rank))
                : executor.Compile(program);
        }

        /// <summary>
        /// A family moved buffers a cached graph binds: the plans over the freed ones go where a plan binds buffers
        /// (<see cref="DropGraphsBinding"/>), and the steps that bind what did not move keep theirs (a Qwen3.8 Flash Next request's
        /// first verify window grew 35 layers' verify buffers, and each had dropped every plan and recording of every slot). Steps
        /// kept to advance see the move through the binding versions of their states (RecurrentState.NoteBindingsChanged).
        /// </summary>
        protected void NoteGraphBindingsChanged()
        {
            if (!GraphsKeyedByIdentity) DropGraphsBinding();
            ForgetProgramsKeyedOtherwise();
        }

        /// <summary>Attach a DFlash / DFlash2 / DSpine drafter after the trunk loaded.</summary>
        protected void AttachDraftModel(string draftModelPath)
        {
            if (string.IsNullOrEmpty(draftModelPath)) return;
            if (!DraftsOnThisNode) return;   // a multi-node pipeline drafts on the driver (the last stage)
            if (SpeculationRefusal is { } reason)
            {
                Console.WriteLine($"  Draft model '{System.IO.Path.GetFileName(draftModelPath)}' not attached: {reason}.");
                return;
            }
            LoadDFlashDraftWeights(draftModelPath);
        }

        // ---------------------------------------------------------------- the trunk

        /// <summary>What a family cannot speculate with yet (null: nothing).</summary>
        protected virtual string FamilySpeculationRefusal => null;

        /// <summary>Speculation verifies on whole-forward graphs, or off them (MLX, direct CUDA, the
        /// managed CPU) on one device whose recurrent states keep a verify window.</summary>
        public string SpeculationRefusal
        {
            get
            {
                if (FamilySpeculationRefusal is { } family) return family;
                // A multi-node pipeline as graphs verifies as graphs on every node (SpecForwardOnGraphNodes), the drafter on the
                // driver, which runs the last stage. A trunk draft layer's follow of the plain prompt is the driver's alone.
                if (IsMultiNodePipeline && RunsNodeGraphs)
                {
                    if (LayerPlacement is not { DriverRunsLastStage: true })
                        return $"speculative decoding across nodes drafts on the driver, which must run the last stage " +
                            $"({LayerSplitPlan.DriverStageVariable}=last, the default)";
                    if (HasDraftLayer && !HasDFlash)
                        return "a draft layer's follow of the plain prompt is not mirrored across the nodes of a multi-node pipeline";
                    return null;
                }
                // Multi-node tensor parallelism as per-rank graphs: the verify (and the drafter's follows on the driver's ranks,
                // which change what its steps run) is not mirrored to the other nodes' ranks.
                if (SlotApiAcrossNodes)
                    return "speculative decoding across the nodes of multi-node tensor parallelism is not mirrored to the other nodes' ranks " +
                        "(a multi-node layer split speculates, the drafter on the driver)";
                // The draft layer is not sharded, and per-rank graphs do not trace it.
                // Per-rank graphs verify (each rank's recurrent states keep their window and commit on their device);
                // the draft layer is not sharded, so a family loads none under tensor parallelism.
                if (GraphUnsupportedReason() is not { } reason) return null;
                if (IsMultiNodePipeline) return DistributedSpeculationRefusal(reason);
                if (!_mesh.IsSingleDevice || LayerSplitGroup != null)
                    return $"speculative decoding off whole-forward graphs ({reason}) runs on one device";
                foreach (RecurrentState state in ActiveRecurrentStates())
                    if (!state.SupportsVerify)
                        return $"speculative decoding off whole-forward graphs ({reason}) needs recurrent states that keep a verify window";
                return null;
            }
        }

        public bool SpeculationProfitable => SpeculationRefusal == null;

        /// <summary>A family-block drafter (DSpark) drafts for greedy requests on a timing-free schedule: on the GPU lanes the
        /// verify rows round apart from the decode rows, so the text follows which steps verify, and the cost governor's
        /// wall-clock verdicts made the legacy DSpark's sends of one prompt emit different texts (stage S0); ungoverned, the
        /// schedule follows the request alone.</summary>
        public bool SpecGreedyScheduleIsTimingFree => HasFamilyDrafter;

        public int SpecFeatureSize => HasBlockFeatures ? BlockFeatureSize : DraftFeatureWidth;

        public int SpecPrefillChunkSize => HasDFlash ? DFlashPrefillChunkSize : FamilyDrafter?.PrefillChunkCap ?? 0;

        /// <summary>The bound slot is the active cache, so a verify runs on whichever request is bound.</summary>
        public bool SpecTrunkFollowsBoundCache => true;

        /// <summary>A verify writes every row's K/V and keeps every row's recurrent state.</summary>
        public bool SpecVerifyPersistsAcceptedKv => true;

        public void SpecEnsureCapacity(int requiredSeqLen) => EnsureCacheCapacity(requiredSeqLen);

        /// <summary>
        /// Draft window for a hybrid stack, where a verify carries per-row recurrent states. With a
        /// block drafter: 5 on ggml_metal, where an 8-row verify costs about one row and the 0.35
        /// gate tuned on sparse-MoE trunks cost speed (M5 Pro, Qwen3.8-27B UD-IQ3_XXS + DFlash2,
        /// 1,224 greedy tokens: 5 / no gate 28.9 tok/s, 7 / 0 28.5, 7 / 0.35 24.8, 3 / 0.35 26.1,
        /// plain 20.5); 7 on ggml_cuda, the most rows its matvec kernel serves (RTX Spark N1X,
        /// coding workload: 7 beat 5 and 3 on every turn); the speculator's default (8) on direct CUDA, as the direct
        /// engine drafted (Qwen3.8-27B + DFlash2 on an RTX PRO 4000, 256 greedy tokens: 92.8 / 86.3 tok/s short / after a
        /// 4K prompt, against 77.4 / 79.5 at 3; four Web UI conversations at once 28.3 tok/s each, the engine 27.9); 3
        /// elsewhere and for other drafters. Attention-only stacks take the speculator's own default.
        /// </summary>
        public virtual int SpecPreferredDraftWindow => !_anyRecurrent ? 0
            : !HasBlockFeatures ? 3
            : _backend == BackendType.GgmlCuda ? 7
            : _backend == BackendType.GgmlMetal ? 5
            : _backend == BackendType.Cuda ? 0 : 3;

        /// <summary>
        /// Weight-free n-gram drafts on a dense hybrid stack on ggml_metal whose matmul weights are mostly
        /// IQ4_XS: Metal serves IQ4_XS with independent matvecs through eight verify rows, so a twelve-token
        /// draft makes the thirteen-row GEMM pay. Elsewhere the speculator's default.
        /// </summary>
        public int SpecPreferredNGramDraftWindow
        {
            get
            {
                if (_backend != BackendType.GgmlMetal || _anyMoe || !_mesh.IsSingleDevice || !_anyRecurrent) return 0;
                long iq4 = 0, total = 0;
                foreach (var (name, q) in _quantWeights)
                {
                    if (q.Ne1 <= 1 || !(name.StartsWith("blk.", StringComparison.Ordinal) || name == "output.weight")) continue;
                    total += q.RawBytes;
                    if (q.GgmlType == (int)GgmlTensorType.IQ4_XS) iq4 += q.RawBytes;
                }
                return iq4 > 0 && iq4 >= total - iq4 ? 12 : 0;
            }
        }

        /// <summary>No confidence gate for a block drafter on a hybrid stack on ggml_metal (see
        /// <see cref="SpecPreferredDraftWindow"/>).</summary>
        public virtual float SpecPreferredBlockGate => _anyRecurrent && HasDFlash && _backend == BackendType.GgmlMetal ? 0f : float.NaN;

        /// <summary>The per-token draft head's confidence gate; NaN keeps the speculator's default.</summary>
        public virtual float SpecPreferredDraftGate => float.NaN;

        /// <summary>A prompt chunk through <see cref="SpecForward"/> (a speculating request's prefill,
        /// <see cref="TensorSharp.Runtime.Speculative.SpeculativeExecution.PrefillStep"/>): its attention is marked as a prompt
        /// chunk's, as a plain request's prefill of the same chunk is.</summary>
        public void SpecForwardPrompt(int[] tokens, float[] hAllOut, float[] logitsOut)
        {
            bool outer = _promptScope;
            _promptScope = true;
            try { SpecForward(tokens, hAllOut, logitsOut, allLogitsRows: false); }
            finally { _promptScope = outer; }
        }

        public void SpecForward(int[] tokens, float[] hAllOut, float[] logitsOut, bool allLogitsRows)
        {
            ArgumentNullException.ThrowIfNull(tokens);
            // A forward that is not a verify is a call a family's row replay measures from, as a plain forward is (a speculating
            // request's prompt chunk replays as the legacy's speculative forward of it did); a verify is never cut.
            bool call = !allLogitsRows && BeginReplayCall(tokens.Length);
            try
            {
                SpecForwardCall(tokens, hAllOut, logitsOut, allLogitsRows);
            }
            finally
            {
                EndReplayCall(call);
            }
        }

        private void SpecForwardCall(int[] tokens, float[] hAllOut, float[] logitsOut, bool allLogitsRows)
        {
            if (RunsInPieces(tokens.Length))
            {
                SpecForwardInRingSteps(tokens, hAllOut, logitsOut, allLogitsRows);
                return;
            }
            if (IsMultiNodePipeline)
            {
                if (RunsNodeGraphs) SpecForwardOnGraphNodes(tokens, hAllOut, logitsOut, allLogitsRows);
                else SpecForwardDistributed(tokens, hAllOut, logitsOut, allLogitsRows);
                return;
            }
            SettlePendingVerify();
            int rows = tokens.Length, start = _cacheSeqLen, hiddenSize = Config.HiddenSize;
            EnsureCacheCapacity(checked(start + rows));
            PrepareWrite(_cacheK, start);
            bool dflash = HasBlockFeatures;
            // A buffer smaller than every row's DFlash features takes the last row's: the step returns only that row.
            bool lastFeatureRow = dflash && hAllOut != null && hAllOut.LongLength < (long)rows * BlockFeatureSize;
            TokenPositions positions = BeginRotaryPositions(start, rows);
            bool media = _pendingMedia.Count > 0;
            string graphUnsupported = GraphUnsupportedReason();
            bool prompt = MarksPromptChunks(_promptScope && !allLogitsRows, new[] { rows });
            PackedPromptEmbedding packed = graphUnsupported == null && prompt && !media && positions.Table == null
                ? PreparePackedPromptEmbedding(tokens) : null;
            var request = new GraphRequest
            {
                PositionTable = positions.Table,
                AllRowLogits = allLogitsRows,
                LastRowLogits = !allLogitsRows,
                CaptureLayers = dflash && hAllOut != null ? BlockFeatureLayers : Array.Empty<int>(),
                CaptureTail = lastFeatureRow ? 1 : 0,
                CaptureFinal = !dflash && hAllOut != null,
                RecurrentSnapshots = VerifyKeepsStateWindows && rows > 1 && rows <= SmallChunkRows,
                PromptChunks = prompt,
                RowSteps = RowStepOf(new[] { rows }, prompt: _promptScope && !allLogitsRows),
                PackedEmbedding = packed,
            };
            if (graphUnsupported != null)
            {
                if (SpeculationRefusal is { } refusal) throw new NotSupportedException(refusal);
                SpecForwardPerOp(tokens, hAllOut, logitsOut, allLogitsRows, request, positions);
                return;
            }
            Tensor hidden = packed == null ? EmbedStep(tokens) : null;
            if (hidden != null) InjectMedia(hidden, start);
            // A forward that is not a verify hands the draft layer its rows (DraftSelfCatchUp) when it continues the ones the
            // layer followed (the step that captures the carry after a followed prompt), or from position 0 when the caller
            // takes only the last row's features (a prompt chunk through a context that leaves the catch-up to the trunk:
            // a caller taking every row catches the layer up itself).
            Slot active = SnapshotActive();
            DraftFollow follow = !allLogitsRows && !dflash && hAllOut != null ? PlanDraftFollow(active, start, positions.Table) : DraftFollow.None;
            if (follow == DraftFollow.FromStart && hAllOut.LongLength >= (long)rows * DraftFeatureWidth) follow = DraftFollow.None;
            if (follow != DraftFollow.None)
            {
                request = request with { FollowDraft = follow, DraftRows = PrepareDraftFollow(active, tokens, media, hidden) };
                _draftCarry = active.DraftCarry;
            }
            // A DFlash drafter's ring takes the rows of a forward whose caller reads only the last row's features (a prompt
            // through a context the trunk keeps in step, PrefillStep): rows a caller takes every feature row of, it commits.
            DFlashFollowPlan ringFollow = !allLogitsRows && lastFeatureRow && rows > 1
                ? PlanDFlashFollow(new string[1], new[] { start }, new[] { rows }, new[] { start + rows }) : null;
            GraphResult result = null;
            _forwardSw.Start();
            try
            {
                if (!RunFollowingDFlash(ref ringFollow, plan => TryRunGraphStep(hidden, new[] { active }, new[] { 0 }, new[] { rows }, new[] { start },
                        plan == null ? request : request.WithDFlashFollow(plan), out result)))
                    throw new NotSupportedException(SpeculationRefusal ?? $"{Config.Architecture}: this verify cannot run as a graph.");
                if (follow != DraftFollow.None)
                {
                    NoteDraftFollowed(active, start, rows);
                    LoadDraftFollow(active);
                }
                NoteDFlashFollowed(ringFollow, new[] { start }, new[] { rows });
            }
            finally
            {
                hidden?.Dispose();
                _forwardSw.Stop();
            }
            _cacheDeviceDirty = true;
            _cacheSeqLen += rows;
            _verifyRows = request.RecurrentSnapshots ? rows : 0;

            int vocab = Config.VocabSize;
            long logitFloats = allLogitsRows ? (long)rows * vocab : vocab;
            Array.Copy(result.Logits, 0, logitsOut, 0, Math.Min(logitFloats, logitsOut.LongLength));
            WriteSpecFeatures(hAllOut, rows, result.Captures, result.Final);
        }

        /// <summary>A forward of more rows than the sliding-window rings hold beside their window (a prompt through a speculating
        /// context), in steps of at most <see cref="MaxSequenceStepRows"/> rows, a block of vision rows the masks open whole in
        /// one of them (<see cref="InRingSteps"/>): every row's logits land at its row (allLogitsRows), else the last step's.
        /// Drafter features of such a forward are refused (no step captures them all).</summary>
        private void SpecForwardInRingSteps(int[] tokens, float[] hAllOut, float[] logitsOut, bool allLogitsRows)
        {
            if (hAllOut != null)
                throw new NotSupportedException(tokens.Length > _maxSequenceStepRows
                    ? $"{Config.Architecture}: drafter features of a {tokens.Length}-row forward, which its " +
                      $"sliding-window ring caches take in steps of {_maxSequenceStepRows} rows."
                    : $"{Config.Architecture}: drafter features of a {tokens.Length}-row forward whose media rows lie across a " +
                      $"line of their {MediaJointRows}-row grid, which takes it in steps.");
            int vocab = Config.VocabSize, step = _maxSequenceStepRows, grid = PendingMediaGrid, origin = _cacheSeqLen;
            var media = _pendingMedia.ToArray();
            _pendingMedia.Clear();
            bool[] blocks = MediaAttentionInEffect == MediaAttention.SlidingLayers ? VisionRowsOf(media, tokens.Length) : null;
            try
            {
                for (int at = 0, n; at < tokens.Length; at += n)
                {
                    n = PieceRows(blocks, at, Math.Min(step, tokens.Length - at));
                    RefuseSplitBlock(blocks, at, n, step);
                    if (grid > 0) n = Math.Min(n, grid - (origin + at) % grid);
                    foreach (var (rows, offset, vision) in media)
                    {
                        int from = Math.Max(offset, at), to = Math.Min(offset + (int)rows.Sizes[0], at + n);
                        if (from < to) _pendingMedia.Add((rows.Narrow(0, from - offset, to - from), from - at, vision));
                    }
                    bool last = at + n == tokens.Length;
                    var piece = new float[(allLogitsRows ? n : 1) * (long)vocab];
                    SpecForward(tokens.AsSpan(at, n).ToArray(), null, piece, allLogitsRows);
                    if (allLogitsRows)
                        Array.Copy(piece, 0, logitsOut, (long)at * vocab, Math.Max(0, Math.Min(piece.LongLength, logitsOut.LongLength - (long)at * vocab)));
                    else if (last)
                        Array.Copy(piece, 0, logitsOut, 0, Math.Min(piece.LongLength, logitsOut.LongLength));
                }
            }
            finally
            {
                foreach (var (rows, _, _) in media) rows.Dispose();
            }
        }

        /// <summary>The verify off the graphs: the per-op layers with the drafter's rows captured, every
        /// row's logits when asked, and the recurrent states keeping the window.</summary>
        private void SpecForwardPerOp(int[] tokens, float[] hAllOut, float[] logitsOut, bool allLogitsRows, GraphRequest request,
            TokenPositions positions)
        {
            int rows = tokens.Length, start = _cacheSeqLen, hiddenSize = Config.HiddenSize;
            int[] captureLayers = request.CaptureLayers;
            var captures = captureLayers.Length > 0 ? new float[captureLayers.Length][] : null;
            float[] final = null;
            if (request.RecurrentSnapshots)
                foreach (RecurrentState state in ActiveRecurrentStates()) state.BeginVerify();
            _forwardSw.Start();
            try
            {
                EnterStage(0);
                Tensor hidden = EmbedStep(tokens);
                InjectMedia(hidden, start);
                hidden = RunLayers(hidden, positions, batch: null, (layer, input) =>
                {
                    for (int c = 0; c < captureLayers.Length; c++)
                        if (captureLayers[c] == layer) captures[c] = input.GetElementsAsFloat(rows * hiddenSize);
                });
                for (int c = 0; c < captureLayers.Length; c++)
                    if (captureLayers[c] >= Config.NumLayers) captures[c] = hidden.GetElementsAsFloat(rows * hiddenSize);
                if (request.CaptureFinal)
                {
                    using Tensor normed = RMSNormOp(hidden, "output_norm.weight");
                    final = normed.GetElementsAsFloat(rows * hiddenSize);
                }
                var which = new int[allLogitsRows ? rows : 1];
                for (int i = 0; i < which.Length; i++) which[i] = allLogitsRows ? i : rows - 1;
                float[] logits = ProjectRows(hidden, which);
                hidden.Dispose();
                Array.Copy(logits, 0, logitsOut, 0, Math.Min(logits.LongLength, logitsOut.LongLength));
            }
            catch
            {
                if (request.RecurrentSnapshots)
                    foreach (RecurrentState state in ActiveRecurrentStates()) state.CommitVerify(0);
                throw;
            }
            finally
            {
                EnterStage(0);
                _forwardSw.Stop();
            }
            _cacheSeqLen += rows;
            _verifyRows = request.RecurrentSnapshots ? rows : 0;
            WriteSpecFeatures(hAllOut, rows, captures, final);
        }

        /// <summary>The drafter's rows: DFlash's target-layer residuals row-major [rows][layers][hidden],
        /// or the final-normed rows; a buffer too small for every row takes the last.</summary>
        private void WriteSpecFeatures(float[] hAllOut, int rows, float[][] captures, float[] final)
        {
            if (hAllOut == null || hAllOut.LongLength == 0) return;
            int hiddenSize = Config.HiddenSize;
            if (HasBlockFeatures)
            {
                int feat = BlockFeatureSize;
                bool all = hAllOut.LongLength >= (long)rows * feat;
                if (!all && hAllOut.LongLength < feat)
                    throw new ArgumentException($"DFlash hidden capture buffer holds {hAllOut.LongLength} floats; one feature row needs {feat}.", nameof(hAllOut));
                for (int c = 0; c < captures.Length; c++)
                {
                    float[] layer = captures[c];
                    if (all)
                        for (int r = 0; r < rows; r++)
                            Array.Copy(layer, (long)r * hiddenSize, hAllOut, (long)r * feat + (long)c * hiddenSize, hiddenSize);
                    else   // the last row of the rows captured (every row, or only the last: GraphRequest.CaptureTail)
                        Array.Copy(layer, layer.LongLength - hiddenSize, hAllOut, (long)c * hiddenSize, hiddenSize);
                }
            }
            else
            {
                int width = DraftFeatureWidth;
                long floats = Math.Min(hAllOut.LongLength, (long)rows * width);
                if (floats >= (long)rows * width)
                    Array.Copy(final, 0, hAllOut, 0, floats);
                else
                    Array.Copy(final, (long)(rows - 1) * width, hAllOut, 0, width);
            }
        }

        /// <summary>The verify keeps its own snapshots; nothing to take before it.</summary>
        public void SpecSnapshotRecurrentState() { }

        public void SpecOnVerifyAccepted(int acceptedRows, int verifyRows)
        {
            if (_verifyRows <= 1) return;
            int rows = _verifyRows;
            int kept = acceptedRows + 1;
            if (kept < 1 || kept > rows)
                throw new InvalidOperationException($"Accepted {acceptedRows} rows of a {rows}-row verify.");
            _verifyRows = 0;
            MirrorVerifyCommit(kept);
            CommitRecurrentPrefix(kept, rows);
        }

        /// <summary>Back to the state before the last verify (the graphs' live state still is; the per-op path's states
        /// restore the one they kept).</summary>
        public void SpecRestoreRecurrentState()
        {
            if (_verifyRows > 1)
            {
                int rows = _verifyRows;
                _verifyRows = 0;
                MirrorVerifyCommit(0);
                CommitRecurrentPrefix(0, rows);
                return;
            }
            if (VerifyKeepsStateWindows)
                throw new InvalidOperationException($"{Config.Architecture}: the verify was already committed; its pre-window state is gone.");
        }

        /// <summary>Attention rows past <paramref name="length"/> are dead (overwritten by the next writes).</summary>
        public void SpecRewindCache(int length)
        {
            if (length < 0 || length > _cacheSeqLen)
                throw new ArgumentOutOfRangeException(nameof(length), $"rewind to {length} of {_cacheSeqLen}");
            MirrorRewind(length);
            NoteActiveRewind(length);
            _cacheSeqLen = length;
            if (length < _draftFollowed) _draftFollowed = -1;
        }

        /// <summary>With a drafter attached, also warm each verify width (and its commit), so the first
        /// request does not compile the kernels and build the graphs a verify of each width needs.</summary>
        /// <remarks>Where the device turns out not to run a kernel of the executor's (<see cref="IGraphExecutor.KernelsLeftOut"/>), the
        /// step that asked for it fails: the warm-up starts again, on graphs without it, so that neither the load nor a request ends by it.</remarks>
        public override void WarmUpKernels() => WithoutCountingRoutes(() =>
        {
            int LeftOut() => GraphExecutor?.KernelsLeftOut ?? 0;
            for (int before = LeftOut(); ; before = LeftOut())
            {
                try { WarmUpSteps(); }
                catch (InvalidOperationException ex) when ((LeftOut() & ~before) != 0 && DistributedControlGroup?.NodeCount is not > 1)
                {
                    Console.Error.WriteLine($"[{Config.Architecture}] {ex.Message}: the warm-up starts again without that kernel.");
                }
                if ((LeftOut() & ~before) == 0) return;
                ResetKVCache();
            }
        });

        private void WarmUpSteps()
        {
            base.WarmUpKernels();
            using (TensorSharp.Runtime.StartupTimeline.Begin("verify widths"))
                WarmVerifyWidths();
            using (TensorSharp.Runtime.StartupTimeline.Begin("drafter follow products"))
                WarmDFlashFollowProducts();
            GiveBackPrimaryDeviceCopies();
            using (TensorSharp.Runtime.StartupTimeline.Begin("pooled slots"))
                WarmPooledSlot();
            using (TensorSharp.Runtime.StartupTimeline.Begin("speculation costs"))
                PrepareSpeculation(SpeculationOptions.FromEnvironment());
            using (TensorSharp.Runtime.StartupTimeline.Begin("configured verifier profile"))
                WarmConfiguredSpeculativeVerifier();
            WarmTokenRows();
        }

        /// <summary>
        /// The products a speculating request's prompt step runs to write its block drafter's ring (<see cref="EmitDFlashFollow"/>:
        /// each draft layer's K and V projections over the chunk's kept rows, the encoder's over blocks of them), so the kernels
        /// they take are loaded before a request's first token waits for them (<see cref="IGraphExecutor.WarmProducts"/>): the
        /// first Qwen3.8-27B DFlash2 prompt step of four conversations at once ran 162-163 ms where it runs 110-112 warm (an RTX
        /// PRO 6000 slice), its Q6_K V projections' first GEMM waiting 45 + 21 ms to launch. Every row count up to 64 and a
        /// ladder above it, each weight shape once (0.18-0.19 s at load there): a sweep of every count from 1 to 2,081 loaded
        /// kernels at 1, 33 and 65 rows only, and took 2.7 s.
        /// </summary>
        private void WarmDFlashFollowProducts() => WarmDFlashFollowProductsCounted();

        /// <summary><see cref="WarmDFlashFollowProducts"/>; the weight shapes whose products the executor ran (tests).</summary>
        internal int WarmDFlashFollowProductsCounted()
        {
            if (!HasDFlash || !DFlashSelfCatchUp || GraphUnsupportedReason() != null || GraphExecutor is not { } executor
                || _dflashLayerNames == null)
                return 0;
            MarkDrafterWeights();
            // A chunk keeps up to a ring's rows (and the zero row before them); the encoder joins them a block at a time.
            int kept = Math.Max(1, DFlashRingRows) + 1;
            var started = System.Diagnostics.Stopwatch.StartNew();
            var shapes = new System.Collections.Generic.HashSet<(int Format, long Ne0, long Ne1)>();
            int warmed = 0;
            void Warm(string name, int widest)
            {
                // (A family-block drafter's key is its value: no V projection.)
                if (name != null && _quantWeights.TryGetValue(name, out QuantizedWeight weight) && weight != null
                    && shapes.Add((weight.GgmlType, weight.Ne0, weight.Ne1)) && executor.WarmProducts(weight, FollowWarmRows(widest)))
                    warmed++;
            }
            Warm(DFlashConfig.WeightPrefix + "fc.weight", Math.Min(kept, DFlashFollowBlockRows));
            foreach (string[] names in _dflashLayerNames)
            {
                Warm(names[DfAttnK], kept);
                Warm(names[DfAttnV], kept);
            }
            if (warmed > 0)
                Console.WriteLine($"    Drafter follow warmup ({warmed} weight shapes, 1-{kept} rows): {started.Elapsed.TotalMilliseconds:F1} ms");
            return warmed;
        }

        /// <summary>Row counts <see cref="WarmDFlashFollowProducts"/> runs a product at, up to <paramref name="widest"/>: every count
        /// to 64, then a ladder of about four a doubling, and the widest.</summary>
        internal static int[] FollowWarmRows(int widest)
        {
            var rows = new System.Collections.Generic.List<int>();
            for (int r = 1; r <= Math.Min(64, widest); r++) rows.Add(r);
            for (int octave = 64; octave < widest; octave *= 2)
                for (int quarter = 1; quarter <= 4; quarter++)
                {
                    int r = octave + octave * quarter / 4;
                    if (r < widest) rows.Add(r);
                }
            if (widest > 64) rows.Add(widest);
            return rows.ToArray();
        }

        /// <summary>The windows that a lone request's verify can take (<see cref="SelectBatchedVerifyWindow"/>), widest last, where they
        /// come in classes; null where every row count is a window.</summary>
        private int[] VerifyWindowClasses()
        {
            int widest = BatchedSpecWindow(1);
            int[] windows = Enumerable.Range(2, Math.Max(0, widest - 1)).Select(rows => SelectBatchedVerifyWindow(rows, widest, [0])).Distinct().Order().ToArray();
            return windows.Length < widest - 1 ? windows : null;
        }

        /// <summary>
        /// The verify windows that <see cref="WarmVerifyWidths"/> runs, widest last: every class where they come in classes, else each
        /// count to the drafter's preferred window and its anchor. A cost table picks the widest class too, and on ggml_cuda its first
        /// use loads kernels of its own: Mistral 5's first 16-row verify took 124 ms on an A40, where the later ones take 23.
        /// </summary>
        internal int[] VerifyWarmRows() => VerifyWindowClasses()
            ?? Enumerable.Range(2, Math.Min(SmallChunkRows, Math.Max(2, Math.Max(SpecPreferredDraftWindow, 1) + 1)) - 1).ToArray();

        private void WarmVerifyWidths()
        {
            if (GraphUnsupportedReason() != null || SpeculationRefusal != null) return;
            // (A drafter of its own file asks for speculation by being there; a head within the model's file does not.)
            if (!HasDFlash && !(HasDraftLayer && VerifyWindowClasses() != null && SpeculationOptions.FromEnvironment() is { Enabled: true, ExplicitlyDisabled: false })) return;
            int[] widths = VerifyWarmRows();
            int widest = widths[^1];
            int safeToken = Config.VocabSize > 1 ? 1 : 0;
            var started = System.Diagnostics.Stopwatch.StartNew();
            var logits = new float[(long)widest * Config.VocabSize];
            var features = new float[(long)widest * SpecFeatureSize];
            int warmed = 0;
            foreach (int rows in widths)
            {
                ResetKVCache();
                try
                {
                    SpecForward(new[] { safeToken }, null, logits, allLogitsRows: false);
                    var window = new int[rows];
                    Array.Fill(window, safeToken);
                    SpecForward(window, features, logits, allLogitsRows: true);
                    SpecOnVerifyAccepted(rows - 2, rows);
                }
                // As the pooled slot's step (WarmPooledSlot): a convenience lost, not a failed load. (A verify keeps what it needs to take
                // rows back, a hybrid's states of every row included, beside the caches of a device that the placement left nearly full.)
                catch (InvalidOperationException ex) when ((ex is DeviceMemoryExhaustedException || IsGraphAllocationFailure(ex)) && !TryGetBackendFailure(out _))
                {
                    Console.Error.WriteLine($"[{Config.Architecture}] WARNING: the warm-up's verify of {rows} rows found no device memory ({ex.Message}); the "
                        + "load goes on without it. The device is nearly full: keep more experts on the host (--n-cpu-moe), lower MAX_CONTEXT, or run "
                        + "without speculation (--no-spec).");
                    break;
                }
                warmed++;
            }
            ResetKVCache();
            if (warmed > 0)
                Console.WriteLine($"    Verify warmup ({string.Join(", ", widths.Take(warmed))} rows): {started.Elapsed.TotalMilliseconds:F1} ms");
        }

        /// <summary>
        /// One decode row on a request slot that then waits in the pool: the first request takes it, so neither the
        /// slot's allocation nor the graph of its first decode window lands on that request's first token (Qwen3.6
        /// 35B-A3B on an M5 Pro: 3 ms to allocate the slot, 7 ms to build the one-row graph of a 55-token prompt's
        /// last token). Where prompts are checkpointed, a second slot waits too, its buffers bound on the device, for
        /// the first request's prompt-tail checkpoint to be copied into there. Last, after every warm-up that resets
        /// the cache (a reset clears the graph cache).
        /// </summary>
        /// <summary>The warm-up's decode step found no device memory and the load went on (tests and diagnostics).</summary>
        internal bool WarmUpDecodeFoundNoRoom { get; private set; }

        private void WarmPooledSlot()
        {
            if (!SupportsUnifiedBatching || GraphUnsupportedReason() != null || _mesh.Stages > 1
                || _holderPoolMax <= 0)
                return;
            string[] keys = SupportsPrefixCheckpoints ? new[] { "\u0001warm-slot", "\u0001warm-checkpoint" } : new[] { "\u0001warm-slot" };
            int safeToken = Config.VocabSize > 1 ? 1 : 0;
            var logits = new float[1][];
            try
            {
                foreach (string key in keys)
                {
                    // A device with no room for the second slot (EnsureDeviceRoomForSlot) keeps the first warm: refused
                    // here, the exception ended the load. On a device this model manages (NewSlotWithRoom) the first one
                    // is refused like a lone request where it does not fit beside the headroom and a prompt step: the
                    // warm-up then keeps none, and the requests are refused (or run) by their own slots' room.
                    int refusals = SlotRefusals;
                    try { EnsureSequenceSlot(key, FreshSlotTokens); }
                    catch (SequenceSlotUnavailableException) { break; }
                    catch (InvalidOperationException) when (SlotRefusals > refusals)
                    {
                        Console.Error.WriteLine($"[{Config.Architecture}] the device has no room for the warm-up's pooled slot beside "
                            + "its headroom and a prompt step: none is kept, and the first request allocates its own slot.");
                        break;
                    }
                    // Its one decode row finding no graph memory is the same convenience lost, not a failed load: the device
                    // was left nearly full by the placement (an explicit --n-cpu-moe that keeps too many experts, or free memory
                    // a Windows driver reports for this process alone). Thrown here, it ended the server's start with an
                    // unhandled exception (Qwen4-35B-A3B at MAX_CONTEXT=262144 with --n-cpu-moe 11 on a 24 GB A5000, 27 MB
                    // free: "graph builder: failed to allocate the graph's compute memory", exit code 134). A dead backend
                    // still ends the load (issue #226).
                    try { TryForwardUnified(new[] { key }, new[] { new[] { safeToken } }, new[] { 0 }, logits); }
                    catch (InvalidOperationException ex) when ((ex is DeviceMemoryExhaustedException || IsGraphAllocationFailure(ex))
                                                               && !TryGetBackendFailure(out _))
                    {
                        Console.Error.WriteLine($"[{Config.Architecture}] WARNING: the warm-up's one-row decode step found no device "
                            + $"memory ({ex.Message}); the warm-up stops there and the load goes on. The device is "
                            + "nearly full: prompts run in narrower steps, and a request that still finds no room fails with this "
                            + "error. Keep more experts on the host (--n-cpu-moe), lower MAX_CONTEXT, or free device memory.");
                        WarmUpDecodeFoundNoRoom = true;
                        break;
                    }
                }
            }
            finally
            {
                foreach (string key in keys) OnSequenceReleased(key);
            }
        }

        // ---------------------------------------------------------------- the draft head

        public DraftHeadKind DraftHeadKind => HasDFlash || FamilyDrafter != null ? DraftHeadKind.Block
            : HasDraftLayer || FamilyTokenDrafter != null ? DraftHeadKind.PerToken : DraftHeadKind.None;

        public int DraftBlockSize => HasDFlash ? DFlashSettings.MaxDraftTokens : FamilyDrafter?.DraftTokens ?? 0;

        public bool DraftBlockIsCausal => HasDFlash && DFlashSettings.CausalBlock;

        /// <summary>
        /// A DFlash drafter drafts the rows its step verifies, its block sized to the window (Magnitude's
        /// DraftDefinition::block_rows), causal or not. Drafting the trained block whatever the window ran Qwen3.5-4B's drafter
        /// (block 16, a bidirectional last layer) over 16 rows for at most 7 proposals: twice the rows, and a width past the
        /// 8 rows whose steps advance as kept recordings (MaxAdvancedWindowRows), so every draft was traced again. A
        /// family-block drafter (DFlashConfig.FamilyBlocks: DeepSeek V4.1's DSpark, whose stages are the target family's own
        /// layers) keeps its whole block unless it is causal: its acceptance over a narrower block is unmeasured.
        /// </summary>
        public bool DraftBlockFitsWindow => HasDFlash
            && (DFlashSettings.CausalBlock || (!DFlashSettings.FamilyBlocks && !DFlashWholeBlockForTests));

        /// <summary>Tests: a DFlash drafter whose block attends both ways drafts its whole trained block, as before
        /// <see cref="DraftBlockFitsWindow"/>.</summary>
        internal bool DFlashWholeBlockForTests { get; set; }

        public int DraftContextRows => HasDFlash && DFlashRingRows > 0 ? DFlashRingRows : int.MaxValue;

        public int DraftBlock(int lastToken, float[] hPrev, int position, int[] draftOut, float[] confOut)
            => FamilyDrafter is { } family ? family.DraftBlock(lastToken, hPrev, position, draftOut, confOut)
                : DFlashPropose(lastToken, hPrev, position, draftOut, confOut);

        /// <summary>
        /// Whether the drafter hands over what its pass knows of a block (<see cref="DraftLattice"/>), from which the runtime grows
        /// proposals that branch: DFlash2's selector where the block runs as the runtime's graph program. A Markov head computes
        /// each row's scores after the one token its chain chose, and the fused drafters return their chain alone.
        /// </summary>
        private bool DraftsLattices
            => HasDFlash && FamilyDrafter == null && DFlashSettings is { HasSelector: true, MarkovRank: 0 } && GraphBlockDraftRefusal() == null;

        public DraftLattice DraftBlockLattice(int lastToken, float[] hPrev, int position, int width)
        {
            if (!DraftsLattices) return null;
            DraftLattice lattice = DFlashProposeLattice(lastToken, hPrev, position, width);
            return lattice != null && LatticeForTests != null ? LatticeForTests(lastToken, position, lattice.Positions) : lattice;
        }

        /// <summary>Tests: what a drafter of random weights is taken to have found after an anchor (its token, its position) for so many positions: some
        /// of it true.</summary>
        internal Func<int, int, int, DraftLattice> LatticeForTests { get; set; }

        public void DraftCatchUp(int[] tokens, float[] hRows, int startPos)
        {
            if (FamilyDrafter is { } family)
            {
                family.CatchUp(tokens, hRows, startPos);
                return;
            }
            if (HasDFlash)
            {
                DFlashCommit(tokens, hRows, startPos);
                return;
            }
            // A family token drafter keeps no rows: the trunk's caches are its context.
            if (FamilyTokenDrafter != null) return;
            if (!HasDraftLayer) throw new InvalidOperationException($"{Config.Architecture} has no draft head.");
            DraftLayerCatchUp(tokens, hRows, startPos);
        }

        /// <summary>
        /// The carry the trunk's own plain steps left with the drafter when they followed a prompt (<see cref="DraftSelfCatchUp"/>):
        /// the DFlash ring's feature row of the prompt's last position (written by the follow, <see cref="EmitDFlashFollow"/>),
        /// or the draft layer's carry (the trunk's last followed row, <see cref="EmitDraftFollow"/>), read back from the device.
        /// The prompt's steps stay exactly the plain ones (no features returned, no other kernels), and the first decode step
        /// drafts from the carry instead of running plainly to capture it.
        /// </summary>
        public bool TryTakeHeldCarry(int position, float[] carry)
        {
            if (carry == null || position <= 0) return false;
            // The ring holds the carry row itself (a batched verify wrote its kept rows, StandardDecoderModel.VerifyFollow.cs):
            // the draft injects none, and the host copy is not read (nothing takes it).
            if (HasDFlash && DFlashRingHoldsCarry(position))
            {
                RingHeldCarries++;
                return true;
            }
            Tensor held;
            int width;
            if (HasDFlash)
            {
                held = DFlashHeldCarry(position);
                width = DFlashSettings.FeatureSize;
            }
            else
            {
                held = DraftLayerSelfCatchUp && _draftFollowed == position && position > _draftStart ? _draftCarry : null;
                width = DraftFeatureWidth;
            }
            if (held == null || carry.Length < width) return false;
            // The graph wrote the carry on the device: bring the host copy up to it (a GGML device copy, an executor that
            // binds host pointers; a device-resident storage reads its device copy).
            SyncTensorHostCache(held);
            SyncStateTensor(held);
            Array.Copy(held.GetElementsAsFloat(width), carry, width);
            HeldCarriesTaken++;
            return true;
        }

        /// <summary>Carries <see cref="TryTakeHeldCarry"/> handed over (tests check the first draft took one).</summary>
        internal int HeldCarriesTaken { get; private set; }

        /// <summary>Drafts whose carry row <see cref="TryTakeHeldCarry"/> found in the ring (a batched verify wrote it).</summary>
        internal int RingHeldCarries { get; private set; }
    }
}
