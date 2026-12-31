// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// Speculation inside the unified step (<see cref="IBatchedSpeculativeTarget"/>): every speculating request drafts
    /// over its own drafter state (its slot's draft-layer rows, its own DFlash ring), and one forward verifies every
    /// request's window on its own slot, each row's logits and drafter features coming back. A hybrid stack keeps the
    /// recurrent state after each row of a window, and the commit sets each slot's state to the one after the rows it
    /// kept, as a lone request's verify does.
    /// </summary>
    public abstract partial class StandardDecoderModel : IBatchedSpeculativeTarget
    {
        /// <summary>Batched verifies served (tests check the step used them).</summary>
        internal int BatchedSpecVerifySteps { get; private set; }

        /// <summary>The widest window a verify takes per sequence: the rows a step writes by index and replays
        /// (<see cref="SmallChunkRows"/>), which the executor narrows to the drafter's block; on a stack whose rows
        /// read their own experts, the sequences' share of <see cref="ExpertVerifyRowBudget"/>, subject to the model's
        /// per-sequence bounds. Below two rows each (0) the sequences decode plainly together.</summary>
        public int BatchedSpecWindow(int sequences)
        {
            if (sequences < 1 || !SupportsUnifiedBatching || SpeculationRefusal != null || GraphUnsupportedReason() != null)
                return 0;
            int withRoom = VerifyRowsWithRoom(sequences) / sequences;
            int perSequence = SmallChunkRows;
            if (sequences > 1 && RowsReadTheirOwnExperts)
            {
                int budgetShare = ExpertVerifyRowsOverride > 0
                    ? ExpertVerifyRowsOverride / sequences
                    : Math.Max(ExpertVerifyRowBudget / sequences, ExpertVerifyMinimumSequenceRows);
                perSequence = Math.Min(budgetShare, ExpertVerifySequenceRowsOverride > 0 ? ExpertVerifySequenceRowsOverride : ExpertVerifySequenceRows);
            }
            // (A wider window than a verify takes would be declined once it was drafted, and its step decode plainly.)
            perSequence = Math.Min(Math.Min(perSequence, SmallChunkRows), withRoom);
            return perSequence < 2 ? 0 : perSequence;
        }

        /// <summary>The rows of the widest window a copy of the context is verified in.</summary>
        internal const int CopyWindowRows = 64;

        /// <summary>Tests: a copy's window is no wider than a drafter's.</summary>
        internal bool WideCopiesDisabledForTests { get; set; }

        /// <summary>
        /// A lone sequence's copies are verified up to <see cref="CopyWindowRows"/> rows at a time, where a wide window is nothing
        /// but more rows: on one device, whose executor computes so many as a decode step's
        /// (<see cref="TensorSharp.Graph.GraphCapabilities.VerifyWindowRows"/>), on a stack that takes back the rows it did not keep by
        /// its length alone (a recurrence would need its state after every row), and not under the row-invariant steps, which compute
        /// each row on its own.
        /// </summary>
        public int BatchedCopyWindow(int sequences)
        {
            int window = BatchedSpecWindow(sequences);
            if (window != SmallChunkRows || sequences != 1 || !TakesWideCopies) return window;
            // (A ring keeps the window's rows before a step beside the step's own: MaxSequenceStepRows.)
            int rows = Math.Min(Math.Min(CopyWindowRows, GraphExecutor?.Capabilities.VerifyWindowRows ?? 0), Math.Min(VerifyRowsWithRoom(1), MaxSequenceStepRows));
            return Math.Max(window, rows - rows % IBatchedSpeculativeTarget.CopyWindowStep);
        }

        private bool TakesWideCopies => !WideCopiesDisabledForTests && _mesh.IsSingleDevice && !IsMultiNodePipeline && !_anyRecurrent && !RowInvariantSteps;

        /// <summary>The rows, every sequence's together, that verifies keep to while a request of <see cref="_verifyRoomRequests"/>
        /// runs: half of those a verify last found no device memory for.</summary>
        private int _verifyRowsWithRoom;
        private List<string> _verifyRoomRequests;

        /// <summary>Verifies without room in a row, and the requests that still have to leave before as many sequences together try
        /// a whole window again: those of the refused verify, twice as many after the next refusal, and so on. A verify that finds
        /// nothing costs its requests half a second (its buffers and a gigabyte of compute, twice, and the step graphs it
        /// drops), and on a full card every eight new requests met it again.</summary>
        private int _verifyRefusals, _verifyRefusedSequences, _verifyRoomWait;

        private int VerifyRowsWithRoom(int sequences)
        {
            if (_verifyRoomRequests == null) return int.MaxValue;
            if (_verifyRoomRequests.Exists(id => _slots?.ContainsKey(id) == true)) return _verifyRowsWithRoom;
            if (_verifyRoomWait > 0) return sequences < _verifyRoomRequests.Count ? int.MaxValue : _verifyRowsWithRoom;
            _verifyRoomRequests = null;
            return int.MaxValue;
        }

        /// <summary>
        /// A verify of <paramref name="window"/> rows a request found no device memory, nor did it once idle state was given back:
        /// its requests decode plainly, and verifies keep to half its rows until those requests have ended. On a hybrid stack each
        /// row of a window takes a whole recurrent state twice, in the step's compute and in the buffers its commit reads
        /// (Qwen4-35B-A3B: 60 MiB each; eight requests' 3-row windows 1.4 GB and 1.9 GB). Those buffers go too: kept, they left the
        /// plain step that follows no room for its compute, and every request it carried failed, wave after wave (96 chats, eight
        /// at a time on a 24 GB card: none answered).
        /// </summary>
        private void NoteVerifyWithoutRoom(IReadOnlyList<string> requestIds, int window)
        {
            _verifyRowsWithRoom = Math.Min(VerifyRowsWithRoom(requestIds.Count), requestIds.Count * window / 2);
            _verifyRoomRequests = [.. requestIds];
            _verifyRefusedSequences = requestIds.Count;
            _verifyRoomWait = requestIds.Count << Math.Min(_verifyRefusals++, 5);
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[{Config.Architecture}] no device memory for a verify of {requestIds.Count} x {window} rows: its requests decode plainly, and until they have ended verifies keep to {_verifyRowsWithRoom} rows in all."));
            ReleaseSettledWindowBuffers();
        }

        /// <summary>Gives back the verify buffers of the running requests, none of which awaits its commit (a plain step or a declined
        /// verify calls this; a commit reads them): a request's next verify allocates its own again. Not those of
        /// <paramref name="verifying"/>, the slots of a verify that runs again from a later stage: the stages before it wrote their
        /// rows' states there already, for its commit. The bytes freed.</summary>
        private long ReleaseSettledWindowBuffers(Slot[] verifying = null)
        {
            if (_verifyRows > 1) return 0;   // the bound request's window is pending, and its slot object does not say so
            long freed = 0;
            foreach (Slot slot in RunningSlots())
                if (slot.VerifyRows <= 1 && !Holds(verifying, slot)) freed += ReleaseWindowBuffers(slot);
            return freed;
        }

        /// <summary>The verify buffers the running requests hold (tests).</summary>
        internal long RunningWindowBufferBytesForTests => RunningSlots().Sum(slot => slot.Recurrent == null ? 0
            : slot.Recurrent.Where(layer => layer != null).SelectMany(layer => layer).Sum(state => state?.SpecBufferBytes ?? 0));

        /// <summary>
        /// Rows a batched verify of several sequences keeps to where each row reads its own experts
        /// (<see cref="RowsReadTheirOwnExperts"/>), the sequences splitting them into their windows: a verify there costs
        /// nearly in proportion to its rows (Qwen3.8 Flash Next on an RTX 5090: 4 / 8 / 12 rows in 9.5 / 14.5 / 24.4 ms, each
        /// draft kept at about 0.62), so three sequences' 4-row windows decoded 211 tok/s in all against 296 for four
        /// sequences' plain steps. Two sequences verify 4 rows each, three or four 2, more decode plainly together (the
        /// direct engine's budget). Given every sequence its whole window, four Qwen3.8 Flash Next MTP conversations on an
        /// A40 decoded 23.6 tok/s each against the engine's 37.0.
        /// </summary>
        protected virtual int ExpertVerifyRowBudget => 8;

        /// <summary>The minimum window per sequence under the model's default expert verify budget.</summary>
        protected virtual int ExpertVerifyMinimumSequenceRows => 0;

        /// <summary>The most rows of <see cref="ExpertVerifyRowBudget"/> one sequence of several takes.</summary>
        protected virtual int ExpertVerifySequenceRows => int.MaxValue;

        /// <summary>TS_SPEC_EXPERT_VERIFY_ROWS: the budget for every model (experiments).</summary>
        private static readonly int ExpertVerifyRowsOverride = int.TryParse(Environment.GetEnvironmentVariable("TS_SPEC_EXPERT_VERIFY_ROWS"), out int rows) && rows > 0
            ? rows : 0;

        /// <summary>TS_SPEC_EXPERT_VERIFY_SEQ_ROWS: the most rows a sequence of several takes, for every model (experiments).</summary>
        private static readonly int ExpertVerifySequenceRowsOverride = int.TryParse(Environment.GetEnvironmentVariable("TS_SPEC_EXPERT_VERIFY_SEQ_ROWS"), out int seqRows) && seqRows > 0
            ? seqRows : 0;

        /// <summary>Routed experts at least 16 times those a row takes (Qwen3.8 Flash Next: 512 and 10): the widest window's
        /// rows read mostly different experts, where a small pool (8 and 2) is read whole by a few rows.</summary>
        private bool RowsReadTheirOwnExperts => _anyMoe && _numExperts >= 16 * _expertsUsed;

        /// <summary>Verify graphs can replay at the actual window width.</summary>
        public bool BatchedSpecExactWindow => true;

        public virtual int BatchedSpecSuffixDraftTokens => 0;

        public virtual bool BatchedSpecSuffixDraftsSampled => false;

        /// <summary>
        /// The verify window for <paramref name="requiredRows"/> rows (the anchor and the widest sequence's drafts), within
        /// <paramref name="reservedRows"/>: where <see cref="VerifyRowClasses"/>, the next power of two (2, 4, 8, 16: Magnitude's
        /// verify row classes), the rows past the drafts taking a block drafter's next proposals (BatchExecutor's lookahead);
        /// else exactly the rows.
        /// </summary>
        public virtual int SelectBatchedVerifyWindow(int requiredRows, int reservedRows, ReadOnlySpan<int> positions)
            => VerifyRowClasses && requiredRows > 1
                ? Math.Max(requiredRows, Math.Min(reservedRows, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)requiredRows)))
                : requiredRows;

        /// <summary>
        /// Whether verify windows take power-of-two row classes (<see cref="SelectBatchedVerifyWindow"/>). Each width a verify
        /// takes is its own graph, traced, allocated and recorded again at every 256-key bucket of the KV window, after any slot
        /// growth and on every graph-cache drop, and on ggml_cuda its first run is unrecorded (the recording comes on the second):
        /// Qwen3.5-4B's DFlash drafter, its windows gated anywhere from 2 to 8 rows, built 14 graphs over an 80-token reply on an
        /// A40, most of its verify widths' steps running cold. Three classes (2, 4, 8 rows) take the 7 widths' place, the padded
        /// rows verifying lookahead proposals. On ggml_cuda, where it was measured; the other executors keep exact windows.
        /// </summary>
        protected virtual bool VerifyRowClasses => _backend == BackendType.GgmlCuda;

        /// <summary>A block drafter's first proposal is verified when its gate kept none (IBatchedSpeculativeTarget
        /// .BatchedSpecVerifiesSunkProposal) where windows take row classes: on an A40 a Qwen3.5-4B step drafted (5.2 ms) and
        /// gated to nothing then verified its anchor alone (7.4 ms) for one token, 35% of a forced-drafting reply's steps, where
        /// the two-row window costs 8.0 ms.</summary>
        public bool BatchedSpecVerifiesSunkProposal => VerifyRowClasses;

        public virtual bool BatchedSpecCostGovernor => false;

        public virtual int CanonicalGreedyPrefillChunk => 0;

        public int FusedCacheSeqLen(string requestId)
        {
            if (string.IsNullOrEmpty(requestId)) return -1;
            if (string.Equals(_activeKey, requestId, StringComparison.Ordinal)) return _cacheSeqLen;
            return _slots != null && _slots.TryGetValue(requestId, out Slot slot) && slot.K != null ? slot.Length : -1;
        }

        /// <summary>Rows past the committed ones up to the context limit: a verify grows the slot when it needs to.</summary>
        public int FusedCacheFreeRows(string requestId)
        {
            int length = FusedCacheSeqLen(requestId);
            return length < 0 ? 0 : Math.Max(0, _maxContextLength - length);
        }

        public IDisposable BeginBatchedSpeculation() => new BatchedSpeculationScope(this);

        /// <summary>One batched step. Where the drafter's programs run over several rings, the commits' catch-ups wait on their
        /// rings until the step ends and are written then in one program (ModelBase.DFlash.Lanes.cs).</summary>
        private sealed class BatchedSpeculationScope : IDisposable
        {
            private StandardDecoderModel _model;
            private readonly bool _defers;

            public BatchedSpeculationScope(StandardDecoderModel model)
            {
                _model = model;
                _defers = model.HasDFlash && model.BatchedBlockDraftRefusal() == null;
                if (_defers) model.BeginDFlashInjectDeferral();
            }

            public void Dispose()
            {
                StandardDecoderModel model = _model;
                if (model == null) return;
                _model = null;
                try
                {
                    if (_defers) model.EndDFlashInjectDeferral();
                }
                finally
                {
                    model.RestorePrimaryCache();
                }
            }
        }

        /// <summary>The request's drafter state: its slot is bound (a draft layer's rows live there) and its DFlash
        /// ring selected.</summary>
        public void BindDraftState(string requestId)
        {
            FamilyDrafter?.Bind(requestId);
            BindDFlashRing(requestId);
            if (requestId != null && _slots != null && _slots.ContainsKey(requestId))
                BindSequenceCache(requestId);
        }

        public void ReleaseDraftState(string requestId)
        {
            FamilyDrafter?.Release(requestId);
            ReleaseDFlashRing(requestId);
            if (requestId != null) _followPromptRequests?.Remove(requestId);
        }

        /// <summary>The request's DFlash ring keeps its sequence's context (ModelBase.KeepDFlashRing). The draft layer's rows
        /// live in the request's slot, which the prefix cache keeps or the release disposes.</summary>
        public int KeepDraftState(string requestId)
        {
            if (requestId != null) _followPromptRequests?.Remove(requestId);
            return KeepDFlashRing(requestId);
        }

        public bool ContinueDraftState(string requestId, string keptRequestId, int tokens)
            => ContinueDFlashRing(requestId, keptRequestId, tokens);

        public bool SupportsBatchedSpecLogits => true;

        public bool TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, int[] drawn, float[] features)
        {
            // Each row's greedy token, taken on the device (an id a row read back).
            return TryVerifySlots(requestIds, positions, window, tokens, null, features, out _, drawn);
        }

        public bool TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, float[] logits, float[] features)
            => TryVerifySlots(requestIds, positions, window, tokens, logits, features, out _);

        /// <summary>The rows stay in the verify graph's output, which the graph's next run rewrites (the model-owned buffer
        /// contract): the caller draws from them before anything runs the graph again.</summary>
        public bool TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, float[] features, ref float[] scratch, long scratchLength, out float[] logits)
            => TryVerifySlots(requestIds, positions, window, tokens, null, features, out logits);

        /// <summary>
        /// <see cref="TryVerifySlotsOnce"/>, retried once after the cached graphs and kept arenas are freed when the
        /// verify's graph finds no device memory for its compute buffer (nothing ran), and declined (false) when it still
        /// finds none: the step then decodes its sequences plainly. Failed, it failed every request it carried (four
        /// Qwen3.8-27B DFlash2 streams on a 24 GB GPU, where Qwen35Model serves them).
        /// </summary>
        private protected bool TryVerifySlots(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens,
            float[] logitsOut, float[] featuresOut, out float[] held, int[] idsOut = null, int capacity = 0)
        {
            // Over the nodes of a multi-node pipeline: every node verifies the windows on its slots (SlotOpVerify), the driver's
            // last stage returning the rows' logits and its drafter's features.
            float[] rows = null;
            bool ran = MirrorSlotOp(SlotOpVerify, w => WriteSlotVerify(w, requestIds, positions, window, tokens), false,
                () => TryVerifySlotsHere(requestIds, positions, window, tokens, logitsOut, featuresOut, out rows, idsOut, capacity));
            held = rows;
            return ran;
        }

        private bool TryVerifySlotsHere(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens,
            float[] logitsOut, float[] featuresOut, out float[] held, int[] idsOut = null, int capacity = 0)
        {
            try
            {
                if (!TryVerifySlotsOnce(requestIds, positions, window, tokens, logitsOut, featuresOut, out held, idsOut, capacity)) return false;
                if (_verifyRoomRequests == null && requestIds.Count >= _verifyRefusedSequences) _verifyRefusals = 0;
                ReplenishSpareSlot();
                return true;
            }
            // (Not on nodes: one node's retry would run steps its peers do not.)
            catch (Exception ex) when ((ex is VerifySnapshotReservationException
                || (ex is InvalidOperationException && MayRunAgain(ex, requestIds))) && !SlotApiAcrossNodes)
            {
                FreeGraphMemory();
                // The failed plan ran no rows. Release the advisory buffers before retrying the same width.
                int retryCapacity = 0;
                if (capacity > window && _slots.TryGetValue(requestIds[0], out Slot slot) && slot.VerifyRows == 0)
                {
                    ReleaseWindowBuffers(slot);
                    retryCapacity = window;
                }
                try { return TryVerifySlotsOnce(requestIds, positions, window, tokens, logitsOut, featuresOut, out held, idsOut, retryCapacity); }
                catch (InvalidOperationException again) when (MayRunAgain(again, requestIds))
                {
                    NoteVerifyWithoutRoom(requestIds, window);
                    held = null;
                    return false;
                }
            }
        }

        private protected sealed class VerifySnapshotReservationException(OutOfMemoryException inner)
            : Exception("Could not reserve initial verify snapshot buffers.", inner);

        /// <summary>Verifies that fail as a graph's compute allocation would, before running (tests).</summary>
        internal int InjectedVerifyAllocationFailures { get; set; }

        /// <summary>One forward of every sequence's window on its own slot: all rows' logits (or with
        /// <paramref name="idsOut"/> each row's greedy token), the drafter's feature rows, and on a hybrid stack the recurrent
        /// state after each row (settled by the commit). Without <paramref name="logitsOut"/> or <paramref name="idsOut"/>,
        /// <paramref name="held"/> is the graph's own output array, rows first.</summary>
        private bool TryVerifySlotsOnce(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens,
            float[] logitsOut, float[] featuresOut, out float[] held, int[] idsOut, int capacity)
        {
            held = null;
            int n = requestIds.Count;
            if (n == 0 || window < 1 || window > (n == 1 && TakesWideCopies ? Math.Min(CopyWindowRows, MaxSequenceStepRows) : SmallChunkRows)
                || tokens.Length < n * window || positions.Length != n
                || _slots == null || HasPendingMedia || _pendingPositionTable != null || GraphUnsupportedReason() != null)
                return false;
            RestorePrimaryCache();
            var slots = new Slot[n];
            var first = new int[n];
            var counts = new int[n];
            for (int s = 0; s < n; s++)
            {
                if (!_slots.TryGetValue(requestIds[s], out slots[s]) || slots[s].K == null
                    || slots[s].Length != positions[s] || slots[s].VerifyRows != 0)
                    return false;
                for (int o = 0; o < s; o++)
                    if (ReferenceEquals(slots[o], slots[s])) return false;
                first[s] = s * window;
                counts[s] = window;
            }
            for (int s = 0; s < n; s++)
            {
                int required = checked(positions[s] + window);
                EnsureSlotCapacity(slots[s], required, wanted: WantedCells(requestIds[s], required));
            }
            if (InjectedVerifyAllocationFailures > 0)
            {
                InjectedVerifyAllocationFailures--;
                throw new InvalidOperationException($"{Config.Architecture} graph step failed: graph builder: failed to allocate the graph's compute memory. (injected)");
            }

            bool dflash = HasDFlash;
            int rows = n * window;
            var flat = new int[rows];
            Array.Copy(tokens, flat, rows);
            // A verify that keeps the rings in step itself (the caller takes no features): its windows' rows go into the
            // rings in its own program, else its features come back to the model for the commit (StandardDecoderModel.VerifyFollow.cs).
            _keptVerify = null;
            bool keepsRings = HasDFlash && featuresOut == null && BatchedSpecVerifyKeepsDrafter;
            DFlashFollowPlan ringFollow = keepsRings ? PlanDFlashVerifyFollow(requestIds, window) : null;
            float[] keptFeatures = keepsRings ? KeptVerifyFeatures(rows) : null;
            // A lone request's one-row step that captures its carry (no drafts yet) hands the draft layer its row when the
            // layer followed the rows before it (its prompt).
            DraftFollow follow = n == 1 && window == 1 && !dflash && featuresOut != null ? PlanDraftFollow(slots[0], positions[0], null) : DraftFollow.None;
            if (follow == DraftFollow.FromStart) follow = DraftFollow.None;
            var request = new GraphRequest
            {
                LastRowLogits = false,
                AllRowLogits = true,
                GreedyIds = idsOut != null && GraphGreedyIds,
                CaptureLayers = HasBlockFeatures && (featuresOut != null || keptFeatures != null) ? BlockFeatureLayers : Array.Empty<int>(),
                CaptureFinal = !HasBlockFeatures && featuresOut != null,
                RecurrentSnapshots = VerifyKeepsStateWindows && window > 1,
                InitialVerifySnapshotCapacity = capacity,
                RowSteps = RowInvariantSteps,
                WideVerify = window > SmallChunkRows,
                Tree = _verifyParents != null ? new WindowTree(window, _verifyParents) : null,
                FollowDraft = follow,
                DraftRows = follow != DraftFollow.None ? PrepareDraftFollow(slots[0], flat, media: false) : null,
            };
            // The follow's program returns no features (the rings take them); where it does not run, the step captures them.
            GraphRequest following = ringFollow == null ? null : request with { CaptureLayers = Array.Empty<int>() };
            // (A node of a multi-node pipeline that does not embed takes its stages' input from the previous node.)
            Tensor hidden = EmbedForNode(flat);
            GraphResult result = null;
            _forwardSw.Start();
            try
            {
                if (!RunFollowingDFlash(ref ringFollow, plan => TryRunGraphStep(hidden, slots, first, counts, (int[])positions.Clone(),
                        plan == null ? request : following.WithDFlashFollow(plan), out result)))
                    return false;
            }
            finally
            {
                hidden.Dispose();
                _forwardSw.Stop();
            }
            if (keepsRings)
            {
                _keptVerify = new KeptVerify { Requests = new List<string>(requestIds).ToArray(), Positions = (int[])positions.Clone(), Window = window, Followed = ringFollow != null };
                if (ringFollow == null)
                {
                    WriteSpecFeatures(keptFeatures, rows, result.Captures, result.Final);
                    _keptVerify.Features = keptFeatures;
                }
            }
            for (int s = 0; s < n; s++)
            {
                slots[s].Length = positions[s] + window;
                slots[s].VerifyRows = request.RecurrentSnapshots ? window : 0;
            }
            if (follow != DraftFollow.None) NoteDraftFollowed(slots[0], positions[0], window);
            if (idsOut != null)
            {
                int vocab = Config.VocabSize;
                bool ids = result.Logits.LongLength == rows;   // a path that returns logits (a tensor-parallel head) is scanned here
                for (int row = 0; row < rows; row++)
                {
                    if (ids) { idsOut[row] = (int)result.Logits[row]; continue; }   // the ids as F32 values (exact below 2^24)
                    idsOut[row] = TokenSampler.FirstLargest(new ReadOnlySpan<float>(result.Logits, row * vocab, vocab));
                }
            }
            else if (logitsOut != null)
                Array.Copy(result.Logits, 0, logitsOut, 0, Math.Min((long)rows * Config.VocabSize, logitsOut.LongLength));
            else
                held = result.Logits;
            WriteSpecFeatures(featuresOut, rows, result.Captures, result.Final);
            BatchedSpecVerifySteps++;
            return true;
        }

        /// <summary>A unified step whose prompt chunks feed a prompt-conditioned drafter: each sequence's last-row
        /// logits and, for each sequence that asked (<paramref name="features"/>[s] not null), its rows' drafter
        /// features, row-major [rows][feature width].</summary>
        private bool TryRunCapturingGraph(Tensor hidden, Slot[] slots, int[] first, int[] counts, int[] starts,
            float[][] outLogits, float[][] features, PackedPromptEmbedding packed = null)
        {
            // (A worker node captures the driver's layers alike, StepFeatureLayers: every node then plans the same rows.)
            bool dflash = StepBlockFeatures;
            int feat0 = StepFeatureSize;
            int[] taps = CaptureLayersForTests;
            // One sequence: the graph returns only the rows its drafter needs (features[0] holds that many).
            int tail = taps == null && slots.Length == 1 && dflash && features?[0] != null ? (int)Math.Min(counts[0], features[0].LongLength / feat0) : 0;
            var request = new GraphRequest
            {
                LastRowLogits = true,
                CaptureLayers = taps ?? (dflash ? StepFeatureLayers : Array.Empty<int>()),
                CaptureFinal = taps == null && !dflash,
                CaptureTail = tail,
                // A unified step: prompt chunks and decode tokens, as the plain unified step marks them.
                PromptChunks = MarksPromptChunks(true, counts),
                RowSteps = RowStepOf(counts, prompt: true),
                PackedEmbedding = packed,
            };
            if (!TryRunGraphStep(hidden, slots, first, counts, (int[])starts.Clone(), request, out GraphResult result))
                return false;
            if (_mirroredFeatureLayers != null) return true;   // a worker node: the logits and features are the driver's
            int n = slots.Length, vocab = Config.VocabSize, hiddenSize = Config.HiddenSize, feat = SpecFeatureSize;
            if (taps != null) LayerCapturesForTests = result.Captures;
            for (int s = 0; s < n; s++)
            {
                // Capturing forwards use persistent request slots too. A singleton must
                // not lend another request the graph's joined-vocabulary output buffer,
                // except in a lone request's engine step (LendsLoneLogits).
                if (n == 1 && LendsLoneLogits)
                {
                    outLogits[0] = result.Logits;
                    LentLogitsForwards++;
                }
                else
                {
                    float[] logits = slots[s].Logits is { Length: var length } kept && length == vocab
                        ? kept : slots[s].Logits = new float[vocab];
                    Array.Copy(result.Logits, (long)s * vocab, logits, 0, vocab);
                    outLogits[s] = logits;
                }
                if (taps != null || features == null) continue;
                float[] rows = features[s];
                if (rows == null) continue;
                // The sequence's last `wanted` rows (the rows the drafter's context needs).
                int wanted = (int)Math.Min(counts[s], rows.LongLength / feat);
                if (wanted < 1)
                    throw new ArgumentException($"A prompt chunk's features need at least {feat} floats.", nameof(features));
                for (int r = 0; r < wanted; r++)
                {
                    long row = tail > 0 ? r : first[s] + counts[s] - wanted + r;
                    if (dflash)
                        for (int c = 0; c < result.Captures.Length; c++)
                            Array.Copy(result.Captures[c], row * hiddenSize, rows, (long)r * feat + (long)c * hiddenSize, hiddenSize);
                    else
                        Array.Copy(result.Final, row * feat, rows, (long)r * feat, feat);
                }
            }
            return true;
        }

        /// <summary>Tests: every unified slot step also returns these layers' rows (<see cref="LayerCapturesForTests"/>: one
        /// [rows, hidden] capture a layer, the rows in the step's order), to find the layer where a sequence's row first
        /// parts from the same row in another step.</summary>
        internal int[] CaptureLayersForTests { get; set; }

        /// <summary>The last unified slot step's captures of <see cref="CaptureLayersForTests"/>.</summary>
        internal float[][] LayerCapturesForTests { get; private set; }

        /// <summary>Each sequence keeps <c>kept[i]</c> rows of its window: its slot's length, and on a hybrid stack the
        /// recurrent state after those rows.</summary>
        public void CommitBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int[] kept)
            => MirrorSlotOp(SlotOpCommitVerify, w =>
            {
                w.Int(requestIds.Count);
                for (int i = 0; i < requestIds.Count; i++) w.Int(positions[i]).Int(kept[i]).Str(requestIds[i]);
            }, false, () => { CommitBatchedSpecVerifyHere(requestIds, positions, kept); return true; });

        private void CommitBatchedSpecVerifyHere(IReadOnlyList<string> requestIds, int[] positions, int[] kept)
        {
            RestorePrimaryCache();
            try
            {
                var slots = new Slot[requestIds.Count];
                for (int i = 0; i < slots.Length; i++)
                {
                    if (!_slots.TryGetValue(requestIds[i], out Slot slot))
                        throw new InvalidOperationException($"{requestIds[i]} has no slot to commit.");
                    int rows = slot.VerifyRows;
                    if (kept[i] < 1 || (rows > 0 && kept[i] > rows) || slot.Length < positions[i] + kept[i])
                        throw new ArgumentOutOfRangeException(nameof(kept), $"{requestIds[i]} kept {kept[i]} rows of its window.");
                    slots[i] = slot;
                }
                // The rings first: their kept rows (the verify wrote them, or the features it returned are written now).
                CommitKeptVerify(requestIds, positions, kept);
                bool committed = TryCommitRecurrentBatch(slots, kept, _keptPaths);
                for (int i = 0; i < slots.Length; i++)
                {
                    Slot slot = slots[i];
                    slot.Length = positions[i] + kept[i];
                    int rows = slot.VerifyRows;
                    if (rows <= 1) continue;
                    slot.VerifyRows = 0;
                    if (committed)
                    {
                        slot.DeviceDirty = true;
                        continue;
                    }
                    BindSequenceCache(requestIds[i]);   // the commit sets the active request's states
                    if (_keptPaths?[i] is { } path) CommitRecurrentPath(kept[i], rows, path);
                    else CommitRecurrentPrefix(kept[i], rows);
                }
            }
            finally
            {
                RestorePrimaryCache();
            }
        }

        /// <summary>Settle the pending recurrent states in one executor call where the model can describe them as a batch.
        /// <paramref name="paths"/>: the rows that windows which branched keep behind their first one (null, or null for a slot: the next
        /// ones). A decline leaves every slot's recurrent state for the usual per-slot commit.</summary>
        private protected virtual bool TryCommitRecurrentBatch(ReadOnlySpan<Slot> slots, ReadOnlySpan<int> kept, int[][] paths) => false;
    }
}
