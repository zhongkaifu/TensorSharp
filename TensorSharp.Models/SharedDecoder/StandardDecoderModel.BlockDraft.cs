// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

using TensorSharp.Graph;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// The DFlash / DFlash2 block drafter as graph programs, once for every family and backend on the runtime. The passes
    /// are ModelBase.DFlash.cs's (its header documents them); this file lowers PASS A+B and PASS C to two programs:
    ///
    ///   inject  feature rows -> fc -> enc.output_norm -> per draft layer K = rope(headnorm(attn_k g)) at the target
    ///           positions and V = attn_v g, written into the bound request's ring (graph state) at position % ringRows.
    ///   block   [anchor, MASK x (b-1)] (the target's embedding) through the draft layers. Each layer writes the block's
    ///           own K/V into the ring at (p + i) % ringRows, then attends the WHOLE ring under an additive mask made from
    ///           positions alone: query p + s sees a slot holding position q in the ring's valid run with q &lt; p and
    ///           (p + s) - q &lt; sliding_window, and every slot of the block (non-causal inside it). The block's slots are
    ///           future positions: ringRows &gt;= sliding_window + block, so none of them holds a key any query of this
    ///           block may see, and the injects of the positions they stand for overwrite them before they are context
    ///           (the fused GGML graph's df_ring_block does the same). DFlash2's grouped dynamic convolution wraps both
    ///           sublayers. The head is the target's LM head without its logit transform: plain DFlash takes each row's
    ///           top-1 of its softmax; DFlash2's selector (whose unary term does take the transform) walks its lattice on
    ///           the device.
    ///
    /// The per-op drafter read the scores back in every layer to fill its window mask and scanned the vocabulary's logits
    /// on the host; here only the b - 1 drafted ids (as F32 values) and their confidences come back. Both programs run
    /// through <see cref="RunTraced"/> as the MTP draft layer's steps do: replayed by signature, and on a family whose
    /// decode steps advance, run as the kept step moved on to the new positions (positions advance, the ring rows, mask
    /// and anchor are refilled, the embedded rows rebound), which a backend that records decode steps records.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>The runtime's steps capture a target past the stack in their head (EmitHead), its follows tap the stream
        /// leaving it, and its distributed verify gathers it from the last stage.</summary>
        private protected override bool DFlashTapsStackOutput => true;

        /// <summary>Test seam: true keeps the drafter on its fused or per-op path.</summary>
        internal bool GraphBlockDraftDisabledForTests { get; set; }

        /// <summary>Tests: the graph programs draft where the fused GGML drafter would be kept for speed (ggml_metal's
        /// DFlash2 selector tail).</summary>
        internal bool GraphBlockDraftOnMetalForTests { get; set; }

        /// <summary>Tests: DFlash2's convolutions are emitted as their ops alone, not as a region an executor may serve with
        /// its kernel (<see cref="GraphFusion.DFlashConv"/>).</summary>
        internal bool DFlashConvRegionsDisabledForTests { get; set; }

        /// <summary>Blocks and ring injects the graph programs served (tests check the lowering ran).</summary>
        internal int GraphBlockDrafts { get; private set; }

        internal int GraphDFlashInjects { get; private set; }

        /// <summary>Blocks whose program returned the selector's lattice, one a request (<see cref="EmitDFlashLattice"/>).</summary>
        internal int DraftLattices { get; private set; }

        /// <summary>Why the graph drafter stopped (an executor refused or failed one of its programs), or null.</summary>
        internal string GraphBlockDraftDeclineReason { get; private set; }

        private const string DFlashInjectShape = DraftShapePrefix + "dflash-inject";
        private const string DFlashBlockShape = DraftShapePrefix + "dflash-block";
        private const string DFlashLatticeShape = ":lattice";   // (a block's program that returns its selector's lattice)

        /// <summary>Each ring's tensors as a slot (its K/V per layer): the steps bind it as their sequence's caches, which is
        /// what keeps a request's kept step from advancing over another request's ring.</summary>
        private Dictionary<Tensor[], Slot> _dflashRingSlots;

        private RotarySpec _dflashRotary;

        /// <summary>The anchor of the block being drafted (the selector's first predecessor), read when a kept step advances.</summary>
        private int _graphDraftAnchor;

        /// <summary>The token ids 0 .. vocab - 1 as F32 values [vocab, 1]: a drafted id is gathered from here by its I32
        /// index, an F32 row gather every executor has (the managed CPU copy refuses an I32 to F32 cast).</summary>
        private Tensor _dflashTokenIds;

        /// <summary>
        /// Why the drafter does not run as graph programs here, or null. Whole graphs on one device (not per-rank graphs,
        /// not a multi-node pipeline), and a DFlash, DFlash2 or DSpark drafter (DSpine has its own graphs). A DSpark Markov
        /// head chains its rows on the device (<see cref="EmitDFlashMarkov"/>), attention sinks are the attention op's fifth
        /// operand, and a block-causal drafter's mask closes the block's later slots (<see cref="DFlashBlockWindow"/>).
        /// </summary>
        private string GraphBlockDraftRefusal()
        {
            if (GraphBlockDraftDisabledForTests) return "disabled for tests";
            if (GraphBlockDraftDeclineReason != null) return GraphBlockDraftDeclineReason;
            DFlashConfig cfg = DFlashSettings;
            if (cfg == null || _dflashRingK == null || _dflashLayerNames == null) return "no drafter";
            if (GraphUnsupportedReason() is { } reason) return reason;
            // A family-block drafter runs on the head stage's first device of a whole-layer split or of per-rank graphs as well
            // (its rings and weights live there; the verify steps' lead rank writes its taps).
            // (On a multi-node pipeline as graphs it runs on the head's node: the driver.)
            if ((IsMultiNodePipeline && !(cfg.FamilyBlocks && RunsNodeGraphs))
                || (!_mesh.IsSingleDevice && !(cfg.FamilyBlocks && (_mesh.TensorParallel == 1 || _rankGraphs))))
                return "the drafter runs as graphs on one device";
            if (cfg.IsDSpine) return "a DSpine drafter";
            if (DFlashRingRows < cfg.SlidingWindow + cfg.BlockSize) return "a ring narrower than the window and a block";
            if (DFlashDraftVocabSubsetRequested) return "a draft vocabulary subset (fused graph only)";
            // ggml_metal's fused drafter runs DFlash2's head, top-k and selector walk on TensorSharp's own Metal kernels after
            // its graph (tsm::df_tail_run): 12.3 ms a block of Qwen3.8-27B UD-IQ3_XXS's drafter on an M5 Pro against 15.5 ms
            // for these programs, whose selector walk is ~70 dependent kernels. It keeps that path until the walk is a region
            // the GGML builder serves with those kernels. Several requests' blocks keep it too (StandardDecoderModel.BlockDraftLanes.cs):
            // the program over four requests' blocks took 48.0 ms a step against 42.6 for four fused drafts, and over two 23.1
            // against 21.3 (the drafter's products are compute-bound on the M5 Pro past 8 rows, as the trunk's verify is).
            // That drafter takes block-quantized matrices only. Muse-Glimmer 1.5's keeps its convolution projections and selector
            // tables in BF16, for which only the per-op path was left: 46-48 ms a block.
            if (_backend == BackendType.GgmlMetal && cfg.HasSelector && !cfg.CausalBlock && !GraphBlockDraftOnMetalForTests && HasFusedDFlash)
                return "ggml_metal's fused selector tail";
            return null;
        }

        /// <summary>A program of the drafter failed or was refused: the drafter keeps its other path from here on.</summary>
        private void DeclineGraphBlockDraft(Exception e)
        {
            GraphBlockDraftDeclineReason = e.Message;
            Console.Error.WriteLine($"[dflash] the drafter's graph programs failed on {_backend} ({e.Message}); " +
                "it drafts on its fused or per-op path from here on.");
        }

        /// <summary>The model's graph drafter state goes with its other decoder resources.</summary>
        private void ReleaseGraphBlockDraft()
        {
            // A backend that keeps device copies by host address must not serve this table's to a later tensor there.
            InvalidateTensorDeviceCache(_dflashTokenIds);
            _dflashTokenIds?.Dispose();
            _dflashTokenIds = null;
            ReleaseDraftPartTokens();
            _dflashRingSlots = null;
            DisposeFamilyDrafter();
        }

        /// <summary>The F32 ids <paramref name="indices"/> (I32 [n], contiguous) stand for: [1, n].</summary>
        private int EmitDFlashTokenIds(GraphStep step, int indices, int part = -1)
        {
            if (part >= 0)
            {
                (Tensor ids, int[] rows) = DraftPartTokens(part);
                return step.Op(GraphOp.GetRows, step.TensorWeight(ids, 1, rows.Length), indices);
            }
            int vocab = Config.VocabSize;
            if (_dflashTokenIds == null)
            {
                var ids = new float[vocab];
                for (int i = 0; i < vocab; i++) ids[i] = i;
                _dflashTokenIds = CreateFloatTensor(ids, vocab, 1);
            }
            return step.Op(GraphOp.GetRows, step.TensorWeight(_dflashTokenIds, 1, vocab), indices);
        }

        private Slot DFlashRingSlot() => DFlashRingSlotOf(_dflashRingK, _dflashRingV);

        /// <summary>The slot of the ring whose layers are <paramref name="ringK"/> and <paramref name="ringV"/>.</summary>
        private Slot DFlashRingSlotOf(Tensor[] ringK, Tensor[] ringV)
        {
            _dflashRingSlots ??= new Dictionary<Tensor[], Slot>(ReferenceEqualityComparer.Instance);
            if (_dflashRingSlots.TryGetValue(ringK, out Slot slot)) return slot;
            var k = new Tensor[ringK.Length][];
            var v = new Tensor[ringV.Length][];
            for (int l = 0; l < k.Length; l++)
            {
                k[l] = new[] { ringK[l] };
                v[l] = new[] { ringV[l] };
            }
            slot = new Slot { K = k, V = v, Capacity = DFlashRingRows, DraftRing = true };
            _dflashRingSlots[ringK] = slot;
            return slot;
        }

        private protected override void OnDFlashRingOwnerChanged(Tensor[] ringK)
        {
            if (_dflashRingSlots != null && _dflashRingSlots.TryGetValue(ringK, out Slot slot)) slot.DraftRingOwners++;
        }

        /// <summary>A pooled ring given back (ModelBase.ReleaseIdleDFlashRings): the steps, recordings and graphs over it go,
        /// as a disposed slot's do.</summary>
        private protected override void OnDFlashRingDisposing(Tensor[] ringK)
        {
            ClearRowMoves();
            if (_dflashRingSlots == null || !_dflashRingSlots.Remove(ringK, out Slot slot)) return;
            ForgetDFlashFollowGraphsOf(ringK);
            ForgetGraphsOf(slot);
        }

        /// <summary>The drafter's rotary: NeoX over the whole head at its own base (llama.cpp maps LLM_ARCH_DFLASH to
        /// LLAMA_ROPE_TYPE_NEOX), YaRN-scaled where its file says so (the Nemotron-3.5 DFlash module), the per-op
        /// <c>DFlashRoPE</c>'s parameters.</summary>
        private RotarySpec DFlashRotary => _dflashRotary ??= DFlashSettings is { HasYarn: true } c
            ? new RotarySpec(c.HeadDim, neoX: true, c.RopeBase, c.RopeFreqScale, c.RopeOriginalContext, c.YarnExtFactor, c.YarnAttnFactor,
                c.YarnBetaFast, c.YarnBetaSlow)
            : new RotarySpec(DFlashSettings.HeadDim, neoX: true, DFlashSettings.RopeBase);

        // ---------------------------------------------------------------- PASS A + B: the ring inject

        private protected override unsafe bool TryGraphDFlashInject(float[] hRows, int rowOffset, int n, int startPos)
        {
            if (n <= 0 || GraphBlockDraftRefusal() != null) return false;
            DFlashConfig cfg = DFlashSettings;
            int feat = cfg.FeatureSize;
            long need = (long)(rowOffset + n) * feat;
            if (hRows == null || hRows.LongLength < need)
                throw new ArgumentException($"DFlash encoder needs {need} feature floats but got {hRows?.LongLength ?? 0}.", nameof(hRows));

            // The ring keeps the last ringRows positions: older rows would be overwritten in place.
            int keep = Math.Min(n, DFlashRingRows), skip = n - keep, first = startPos + skip;
            // The rows go straight into the step's input tensor, as DFlashEncode copies them: a 1024-row prompt chunk of
            // Muse-Glimmer's 33280-float feature rows is 130 MB, so no intermediate array. They fill the whole fresh tensor, so
            // its checkout reads nothing back: a read-write checkout of a fresh CUDA tensor had copied its device bytes to the
            // host after the stream drained, every verify step's catch-up (800 KB of Qwen3.8-27B's 8 rows behind the commit).
            long offset = (long)(rowOffset + skip) * feat, bytes = (long)keep * feat * sizeof(float);
            var features = new Tensor(_allocator, DType.Float32, keep, feat);
            fixed (float* src = &hRows[offset])
                Buffer.MemoryCopy(src, GetFloatPtrForOverwrite(features), bytes, bytes);
            InvalidateTensorDeviceCache(features);
            CachedGraph graph = null;
            bool owned = false;
            int stage = DraftProgramStage;
            if (stage >= 0) EnterStage(stage);
            try
            {
                graph = RunTraced(keep, new[] { DFlashRingSlot() }, new[] { 0 }, new[] { keep }, new[] { first },
                    replayable: keep <= SmallChunkRows, snapshots: false, attentionFloor: 0,
                    step => EmitDFlashInject(step, features, keep), out _, out owned,
                    shape: DFlashInjectShape, advanceInputs: new[] { features });
            }
            catch (InvalidOperationException e) when (_backend == BackendType.GgmlCuda && IsGraphAllocationFailure(e))
            {
                DeclineDraftingAfterGraphAllocation(e.Message);
                return true;
            }
            catch (Exception e) when (e is NotSupportedException or InvalidOperationException)
            {
                DeclineGraphBlockDraft(e);
                return false;
            }
            finally
            {
                if (owned) graph?.Dispose();
                features.Dispose();
                if (stage >= 0) EnterStage(0);
            }
            if (graph == null) return false;   // a trace the lowering does not express: nothing ran
            // See DFlashInjectKv: the frontier is an assignment, and the device copy of the ring is ahead of the host's.
            NoteDFlashRingWrite(first, keep);
            _dflashRingHostStale = true;
            GraphDFlashInjects++;
            return true;
        }

        /// <summary>g = rmsnorm(fc · feat, enc.output_norm); per draft layer the ring's K (head-normed, rotated at the target
        /// positions) and V rows. Writes only (effects): the program has no outputs.</summary>
        private StepOutputs EmitDFlashInject(GraphStep step, Tensor features, int n)
        {
            DFlashConfig cfg = DFlashSettings;
            string prefix = DFlashConfig.WeightPrefix;
            int hd = cfg.HeadDim, kvHeads = cfg.NumKVHeads;
            var positions = new int[n];
            for (int i = 0; i < n; i++) positions[i] = step.Starts[0] + i;
            step.SetPositions(positions);
            int ringRows = DFlashRingRowsInput(step, n);
            int x = step.HiddenInput(features, cfg.FeatureSize, n);
            int g = step.RmsNorm(DFlashFeatureProduct(step, x, step.Rows), step.Weight(prefix + "enc.output_norm.weight"), cfg.Eps);
            for (int il = 0; il < cfg.NumLayers; il++)
            {
                (int k, int v) = EmitDFlashContextKv(step, il, g, n, -1);
                EmitDFlashRingWrite(step, il, k, v, n, ringRows, out _, out _);
            }
            return new StepOutputs { Logits = -1, Final = -1, Hidden = -1 };
        }

        /// <summary>The ring rows of sequence <paramref name="sequence"/>'s positions from its start plus
        /// <paramref name="offset"/>, (start + offset + i) % ringRows (I64 [n, 1]), refilled when the step advances.</summary>
        private int DFlashRingRowsInput(GraphStep step, int n, int sequence = 0, int offset = 0)
        {
            int ringRows = DFlashRingRows;
            var rows = new int[n];
            void Fill()
            {
                for (int i = 0; i < n; i++) rows[i] = (step.Starts[sequence] + offset + i) % ringRows;
            }
            Fill();
            int node = step.InputRows(rows);
            step.RefillOnAdvance(node, () =>
            {
                Fill();
                step.RewriteInput(node, rows);
                return true;
            });
            return node;
        }

        /// <summary>weight · x as heads [head_dim, heads, rows], each RMS-normed with <paramref name="norm"/> (the drafter's
        /// epsilon) and rotated at the step's positions, or at <paramref name="positions"/> (I32 [rows]) when given.</summary>
        private int EmitDFlashHeads(GraphStep step, string weight, string bias, int x, int heads, int rows, string norm, int positions = -1)
            => TurnDFlashHeads(step, DFlashHeads(step, weight, bias, x, heads, rows), norm, positions);

        /// <summary>weight · x as heads [head_dim, heads, rows].</summary>
        private int DFlashHeads(GraphStep step, string weight, string bias, int x, int heads, int rows)
            => step.Reshape(DFlashProjection(step, weight, bias, x), DFlashSettings.HeadDim, heads, rows);

        /// <summary>The heads <paramref name="y"/>, each RMS-normed with <paramref name="norm"/> and rotated at the step's positions, or at
        /// <paramref name="positions"/> (I32 [rows]) when given.</summary>
        private int TurnDFlashHeads(GraphStep step, int y, string norm, int positions = -1)
        {
            int normed = step.RmsNorm(y, step.Weight(norm), DFlashSettings.Eps);
            return positions >= 0 ? step.RopeAt(normed, DFlashRotary, positions) : step.Rope(normed, DFlashRotary);
        }

        /// <summary>A drafter projection, plus its bias where the file has one (the gpt-oss-20b DFlash drafter's).</summary>
        private static int DFlashProjection(GraphStep step, string weight, string bias, int x)
        {
            int y = step.MatMul(weight, x);
            return bias == null ? y : step.Op(GraphOp.Add, y, step.Weight(bias));
        }

        /// <summary>K and V [head_dim, kv_heads, n] into draft layer <paramref name="layer"/>'s ring at the rows
        /// <paramref name="ringRows"/>; returns the written rings (reading them orders the read after the write). The bound
        /// ring, or <paramref name="ringKTensor"/> / <paramref name="ringVTensor"/> (another request's). With
        /// <paramref name="effect"/> false the caller takes the V ring's write as an effect.</summary>
        private void EmitDFlashRingWrite(GraphStep step, int layer, int k, int v, int n, int ringRows, out int ringK, out int ringV,
            Tensor ringKTensor = null, Tensor ringVTensor = null, bool effect = true)
        {
            DFlashConfig cfg = DFlashSettings;
            int hd = cfg.HeadDim, kvHeads = cfg.NumKVHeads, rows = DFlashRingRows;
            int ck = step.State(ringKTensor ?? _dflashRingK[layer], DFlashRingFormat, hd, rows, kvHeads);
            // [head_dim, kv_heads, n] -> [head_dim, n, kv_heads], the ring's layout; one row is the same bytes either way.
            int kRows = n == 1 ? step.Reshape(k, hd, 1, kvHeads) : step.Cont(step.Permute(k, 0, 2, 1, 3));
            ringK = step.Op(GraphOp.SetRows, ck, kRows, ringRows);
            step.Effect(ringK);
            // A key that is its own value (v < 0: a family-block drafter's K=V head) leaves the V ring alone.
            ringV = -1;
            if (v < 0) return;
            int cv = step.State(ringVTensor ?? _dflashRingV[layer], DFlashRingFormat, hd, rows, kvHeads);
            int vRows = n == 1 ? step.Reshape(v, hd, 1, kvHeads) : step.Cont(step.Permute(v, 0, 2, 1, 3));
            ringV = step.Op(GraphOp.SetRows, cv, vRows, ringRows);
            if (effect) step.Effect(ringV);
        }

        // ---------------------------------------------------------------- the trunk's own steps keep the ring

        /// <summary>Tests: the prompt reaches the ring through the speculative context (its feature rows to the host and back
        /// through the inject program), as it does wherever the graph drafter is refused.</summary>
        internal bool DFlashSelfCatchUpDisabledForTests { get; set; }

        /// <summary>Sequences' prompt chunks whose rows a trunk step wrote into their rings (tests check the follow ran).</summary>
        internal int GraphDFlashFollows { get; private set; }

        /// <summary>
        /// The trunk's own steps write the drafter's ring (<see cref="DraftSelfCatchUp"/>): a speculating request's prompt,
        /// read on the plain path, takes the drafter's target layers inside the trunk's graph and writes their K/V rows into
        /// the request's ring there (<see cref="EmitDFlashFollow"/>), as the direct engine's forward did. Through the
        /// speculative context instead, the prompt's step returned five layers' rows to the host (25,600 floats a row of
        /// Qwen3.8-27B's DFlash2), the executor shifted them a row, and the inject program copied and uploaded them again
        /// (a 4K prompt's first token 2.06 s against 1.07 s without the drafter on an RTX PRO 4000). Where the drafter keeps
        /// its fused or per-op path (<see cref="GraphBlockDraftRefusal"/>), the prompt still goes through the context.
        /// </summary>
        private bool DFlashSelfCatchUp => HasDFlash && !DFlashSelfCatchUpDisabledForTests && GraphBlockDraftRefusal() == null;

        /// <summary>Which sequences of a trunk step write their rows into a ring, and which rows.</summary>
        private protected sealed class DFlashFollowPlan
        {
            /// <summary>Whose ring each sequence's rows go to (null: the bound ring).</summary>
            public required string[] Requests { get; init; }
            /// <summary>Each sequence's last rows the ring takes (0: the sequence does not follow).</summary>
            public required int[] Keep { get; init; }
            /// <summary>The sequence's ring also takes a zero row for the position before its rows (see
            /// <see cref="PlanDFlashFollow"/>).</summary>
            public required bool[] ZeroBefore { get; init; }
            /// <summary>Each following sequence's ring, per draft layer.</summary>
            public required Tensor[][] RingK { get; init; }
            public required Tensor[][] RingV { get; init; }
            /// <summary>Each following sequence's ring's carry: its last row's feature row is written there, so the first
            /// draft after the prompt has its carry without the step returning features (<see cref="TryTakeHeldCarry"/>).</summary>
            public required Tensor[] Carry { get; init; }
            /// <summary>A batched verify's windows (StandardDecoderModel.VerifyFollow.cs): every row of each following
            /// sequence's window goes into its ring at its position, the rows' inputs refilled as the step advances.</summary>
            public bool Windows { get; init; }

            /// <summary>Each lane still writes to the same rings and carry. The layers' arrays belong to their ring for its lifetime.</summary>
            public static bool SameBindings(DFlashFollowPlan a, DFlashFollowPlan b)
            {
                if (ReferenceEquals(a, b)) return true;
                if (a == null || b == null || a.RingK.Length != b.RingK.Length) return false;
                for (int s = 0; s < a.RingK.Length; s++)
                    if (!ReferenceEquals(a.RingK[s], b.RingK[s]) || !ReferenceEquals(a.RingV[s], b.RingV[s])
                        || !ReferenceEquals(a.Carry[s], b.Carry[s])) return false;
                return true;
            }

            public bool BindsRing(Tensor[] ringK) => Array.Exists(RingK, k => ReferenceEquals(k, ringK));

            /// <summary>The CUDA recording keeps these targets live and marks them device-written after every launch.</summary>
            public void AddWrittenTensors(List<Tensor> written)
            {
                for (int s = 0; s < RingK.Length; s++)
                {
                    if (RingK[s] == null) continue;
                    written.AddRange(RingK[s]);
                    written.AddRange(RingV[s]);
                    if (Carry[s] != null) written.Add(Carry[s]);
                }
            }

            /// <summary>What the plan changes in the emitted program.</summary>
            public string Key
            {
                get
                {
                    var key = new System.Text.StringBuilder(Windows ? "w" : "");
                    for (int s = 0; s < Keep.Length; s++) key.Append(s > 0 ? "." : "").Append(Keep[s]).Append(ZeroBefore[s] ? "z" : "");
                    return key.ToString();
                }
            }
        }

        /// <summary>A sequence that does not follow (<see cref="PlanDFlashFollow"/>'s prompt ends).</summary>
        private const int DFlashNoFollow = int.MinValue;

        /// <summary>Rows of the drafter's encoder product per block: the tapped layers' rows are joined a block at a time, so
        /// the joined rows (a feature row is five hidden rows) never hold a whole prompt chunk.</summary>
        private const int DFlashFollowBlockRows = 256;

        /// <summary>
        /// Which sequences of a step over rows starts[s] .. + counts[s] write them into a ring: those whose prompt end
        /// (<paramref name="promptEnds"/>[s]; -1 unknown) is not <see cref="DFlashNoFollow"/>, each the rows its ring holds
        /// when the prompt ends (the chunk's last ring-length rows, none older than the prompt's last ring-length
        /// positions: a 16K prompt's earlier chunks would be overwritten). Null when none does.
        ///
        /// A ring row is its own position's features, so a chunk needs nothing of the rows before it, with one exception: the
        /// last row a turn forwarded is the first row of the next turn's prompt to have none (its features were the carry
        /// the next draft would have injected). A chunk starting right past that one-row hole writes a zero row there, as
        /// the speculative context's catch-up did (its carry is zeros when a request arms after a reused prefix), so the
        /// ring keeps the turn before as context instead of restarting at the hole.
        /// <para>A sequence marked in <paramref name="aside"/> does not speculate (<see cref="FollowUnspeculatedPrompt"/>): it
        /// takes a ring only where no running request loses its own.</para>
        /// </summary>
        private DFlashFollowPlan PlanDFlashFollow(string[] requests, int[] starts, int[] counts, int[] promptEnds, bool[] aside = null)
        {
            if (!DFlashSelfCatchUp) return null;
            int n = counts.Length, ringRows = DFlashRingRows;
            var keep = new int[n];
            var zero = new bool[n];
            var ringK = new Tensor[n][];
            var ringV = new Tensor[n][];
            var carry = new Tensor[n];
            bool any = false;
            for (int s = 0; s < n; s++)
            {
                if (promptEnds[s] == DFlashNoFollow || counts[s] <= 0) continue;
                int end = starts[s] + counts[s], first = Math.Max(starts[s], end - ringRows);
                if (promptEnds[s] > 0) first = Math.Max(first, promptEnds[s] - ringRows);
                if (first >= end) continue;
                (Tensor[] k, Tensor[] v, int filled, Tensor ringCarry) = DFlashRingOf(requests[s], mayTake: aside == null || !aside[s]);
                // Two sequences on one ring (more speculating requests than rings): the later one's prompt is not kept.
                bool shared = false;
                for (int o = 0; o < s; o++) shared |= ReferenceEquals(ringK[o], k);
                if (k == null || shared) continue;
                keep[s] = end - first;
                zero[s] = first == starts[s] && first > 0 && filled == first - 1;
                ringK[s] = k;
                ringV[s] = v;
                carry[s] = ringCarry;
                any = true;
            }
            return any ? new DFlashFollowPlan { Requests = requests, Keep = keep, ZeroBefore = zero, RingK = ringK, RingV = ringV, Carry = carry } : null;
        }

        /// <summary>A step with <paramref name="plan"/> ran: each following sequence's ring holds its kept rows.</summary>
        private void NoteDFlashFollowed(DFlashFollowPlan plan, int[] starts, int[] counts)
        {
            if (plan == null) return;
            for (int s = 0; s < plan.Keep.Length; s++)
            {
                if (plan.Keep[s] <= 0) continue;
                int zero = plan.ZeroBefore[s] ? 1 : 0;
                NoteDFlashRingWriteOf(plan.Requests[s], starts[s] + counts[s] - plan.Keep[s] - zero, plan.Keep[s] + zero,
                    carried: plan.Carry[s] != null);
                GraphDFlashFollows++;
            }
        }

        /// <summary>
        /// Run a trunk step with <paramref name="plan"/> (<paramref name="run"/> returns false when the step does not lower:
        /// nothing ran). When the ring's writes are what the lowering or the executor refused, the drafter keeps its other
        /// path from here on (the prompt then goes through the context) and the step runs without them. Returns whether the
        /// step ran; <paramref name="plan"/> is null after when the ring did not take its rows.
        /// </summary>
        private bool RunFollowingDFlash(ref DFlashFollowPlan plan, Func<DFlashFollowPlan, bool> run)
        {
            // (A node of a multi-node pipeline runs one step: its peers took part in the first; a decline stops the group.)
            if (plan == null || IsMultiNodePipeline) return run(plan);
            try
            {
                if (run(plan)) return true;
            }
            catch (NotSupportedException e)
            {
                // An executor refuses an op when it compiles the step, before anything runs.
                plan = null;
                DeclineGraphBlockDraft(e);
                return run(null);
            }
            plan = null;
            if (!run(null)) return false;
            DeclineGraphBlockDraft(new NotSupportedException("the trunk's step does not lower with the drafter's ring writes"));
            return true;
        }

        /// <summary>
        /// The drafter's ring over a step's rows as the trunk finishes them: per following sequence, its kept rows'
        /// target-layer rows (<paramref name="taps"/>, [hidden, rows] each, in the drafter's feature order) joined into
        /// feature rows a block at a time, g = rmsnorm(fc · feat, enc.output_norm), and per draft layer the K (head-normed,
        /// rotated at the rows' positions) and V rows written into the sequence's ring at position % ringRows: PASS A+B of
        /// the inject program over the same rows, which the speculative context fed it from the host. A ring row is its own
        /// position's features, so the step needs nothing from the steps before it.
        /// </summary>
        private void EmitDFlashFollow(GraphStep step, int[] taps, DFlashFollowPlan plan)
        {
            // Register rings also used only by a trunk graph so their disposal invalidates its bindings.
            for (int s = 0; s < plan.RingK.Length; s++)
                if (plan.RingK[s] != null) DFlashRingSlotOf(plan.RingK[s], plan.RingV[s]);
            if (plan.Windows)
            {
                EmitDFlashVerifyFollow(step, taps, plan);
                return;
            }
            DFlashConfig cfg = DFlashSettings;
            string prefix = DFlashConfig.WeightPrefix;
            int hidden = Config.HiddenSize, hd = cfg.HeadDim, kvHeads = cfg.NumKVHeads, ringRows = DFlashRingRows;
            const long f = sizeof(float);
            for (int s = 0; s < step.Sequences; s++)
            {
                int keep = plan.Keep[s];
                if (keep <= 0) continue;
                // A row replay cut the step before the drafter's target layers (RowReplay): the ring takes the kept rows, the
                // positions the replay skipped stay unwritten (no draft's window reaches them: the replay keeps more than it).
                bool cut = keep > step.Counts[s];
                keep = Math.Min(keep, step.Counts[s]);
                int count = step.Counts[s], firstRow = step.First[s] + count - keep, firstPos = step.Starts[s] + count - keep;
                int g = -1, lastBlock = -1, lastRows = 0;
                for (int b0 = 0; b0 < keep; b0 += DFlashFollowBlockRows)
                {
                    int nb = Math.Min(DFlashFollowBlockRows, keep - b0);
                    int x = -1;
                    foreach (int tap in taps)
                    {
                        int rows = step.View2(tap, hidden, nb, hidden * f, (long)(firstRow + b0) * hidden * f);
                        x = x < 0 ? rows : step.Op(GraphOp.Concat, [x, rows], [0]);
                    }
                    int part = DFlashFeatureProduct(step, x, nb);   // (its columns: a family's exact float rows take them)
                    g = g < 0 ? part : step.Op(GraphOp.Concat, [g, part], [1]);
                    (lastBlock, lastRows) = (x, nb);
                }
                if (plan.Carry[s] != null)
                {
                    // The chunk's last feature row into the ring's carry, the first draft's: read from the rows the encoder
                    // joined (a one-tap drafter's are the tap's own rows); the step returns no features.
                    int feat = cfg.FeatureSize;
                    int last = taps.Length == 1
                        ? step.View2(taps[0], hidden, 1, hidden * f, (long)(firstRow + keep - 1) * hidden * f)
                        : step.View2(lastBlock, feat, 1, feat * f, (long)(lastRows - 1) * feat * f);
                    step.Effect(step.Op(GraphOp.Cpy, last, step.State(plan.Carry[s], GraphFormat.F32, feat, 1)));
                }
                g = step.RmsNorm(g, step.Weight(prefix + "enc.output_norm.weight"), cfg.Eps);
                int written = keep;
                if (plan.ZeroBefore[s] && !cut)
                {
                    // The encoder's row of zero features is zeros, and so are its K and V.
                    g = step.Op(GraphOp.Concat, stackalloc[] { step.ConstantInputF32(new float[cfg.HiddenSize], cfg.HiddenSize, 1), g },
                        [1]);
                    firstPos--;
                    written++;
                }
                // The rows' positions and ring rows are the step's own (opaque inputs: a followed step is never kept to advance).
                var positions = new int[written];
                var slots = new int[written];
                for (int i = 0; i < written; i++)
                {
                    positions[i] = firstPos + i;
                    slots[i] = (firstPos + i) % ringRows;
                }
                int positionsNode = step.InputI32(positions, written);
                int slotsNode = step.InputRows(slots);
                for (int il = 0; il < cfg.NumLayers; il++)
                {
                    (int k, int v) = EmitDFlashContextKv(step, il, g, written, positionsNode);
                    EmitDFlashRingWrite(step, il, k, v, written, slotsNode, out _, out _, plan.RingK[s][il], plan.RingV[s][il]);
                }
            }
        }

        // ---------------------------------------------------------------- PASS C: the block

        private protected override int TryGraphDFlashDraftBlock(int anchorToken, int position, int b, int[] draftOut, float[] confOut)
            => RunDFlashBlock(anchorToken, position, b, draftOut, confOut, asLattice: false, out _);

        private protected override DraftLattice TryGraphDFlashLattice(int anchorToken, int position, int b)
            => DraftsLattices && RunDFlashBlock(anchorToken, position, b, null, null, asLattice: true, out DraftLattice lattice) > 0 ? lattice : null;

        /// <summary>One block of the bound request: its chain into <paramref name="draftOut"/> and <paramref name="confOut"/>, or with
        /// <paramref name="asLattice"/> its <paramref name="lattice"/>. The number of positions drafted; 0 where the request stopped
        /// drafting, -1 where the program does not run here.</summary>
        private int RunDFlashBlock(int anchorToken, int position, int b, int[] draftOut, float[] confOut, bool asLattice, out DraftLattice lattice)
        {
            lattice = null;
            if (b < 2 || GraphBlockDraftRefusal() != null) return -1;
            DFlashConfig cfg = DFlashSettings;
            // The block's drafts: rows 1 .. b - 1, or every row for a Markov head that samples from the anchor.
            int gamma = cfg.DraftsFromAnchorRow ? b : b - 1;
            var ids = new int[b];
            ids[0] = anchorToken;
            for (int i = 1; i < b; i++) ids[i] = cfg.MaskTokenId;
            // llama.cpp's dflash graph feeds build_inp_embd straight in: no trunk embedding scale (DFlashEmbedding).
            Tensor embedded = DFlashEmbedding(ids);
            _graphDraftAnchor = anchorToken;
            int part = BoundDraftPart();
            CachedGraph graph = null;
            bool owned = false;
            int stage = DraftProgramStage;
            if (stage >= 0) EnterStage(stage);
            try
            {
                graph = RunTraced(b, new[] { DFlashRingSlot() }, new[] { 0 }, new[] { b }, new[] { position },
                    replayable: b <= SmallChunkRows, snapshots: false, attentionFloor: 0,
                    step => cfg.FamilyBlocks ? EmitFamilyDraftBlock(step, embedded, b) : EmitDFlashBlock(step, embedded, b, part, asLattice), out StepOutputs outputs, out owned,
                    shape: DFlashBlockShape + (asLattice ? DFlashLatticeShape : "") + DraftPartShape(part), advanceInputs: new[] { embedded });
                if (graph == null) return -1;   // a trace the lowering does not express: nothing ran
                if (asLattice) lattice = ReadDFlashLattice(graph, outputs.Lattice, gamma, lanes: 1, lane: 0);
                // The ids' outputs, then the confidences', each half gamma values in block order.
                int half = asLattice ? 0 : outputs.Draft.Length / 2, at = 0;
                for (int o = 0; o < half; o++)
                {
                    float[] idValues = graph.Outputs[outputs.Draft[o]], confValues = graph.Outputs[outputs.Draft[half + o]];
                    for (int i = 0; i < idValues.Length && at < gamma; i++, at++)
                    {
                        draftOut[at] = (int)idValues[i];
                        if (confOut != null && at < confOut.Length) confOut[at] = confValues[i];
                    }
                }
                if (outputs.Trace != null) LastDFlashTraceForTests = ReadDFlashTrace(graph, outputs.Trace, gamma, DraftPartRows(part));
            }
            catch (InvalidOperationException e) when (_backend == BackendType.GgmlCuda && IsGraphAllocationFailure(e))
            {
                // Temporary compute pressure belongs to this request. Later prompts can still use graph following.
                DeclineDraftingAfterGraphAllocation(e.Message);
                return 0;
            }
            catch (Exception e) when (e is NotSupportedException or InvalidOperationException)
            {
                DeclineGraphBlockDraft(e);
                return -1;
            }
            finally
            {
                if (owned) graph?.Dispose();
                embedded.Dispose();
                if (stage >= 0) EnterStage(0);
            }
            // The block's K/V rows went into the ring's future slots on the device.
            _dflashRingHostStale = true;
            GraphBlockDrafts++;
            if (asLattice) DraftLattices++;
            if (part >= 0) DraftPartBlocks++;
            return gamma;
        }

        /// <summary>Lane <paramref name="lane"/>'s lattice of a block program's <paramref name="outputs"/>
        /// (<see cref="EmitDFlashLattice"/>), whose rows are position-major over <paramref name="lanes"/> blocks.</summary>
        private DraftLattice ReadDFlashLattice(CachedGraph graph, int[] outputs, int gamma, int lanes, int lane)
        {
            int k = DFlashSettings.SelectorTopK;
            float[] ids = graph.Outputs[outputs[0]], own = graph.Outputs[outputs[1]], anchored = graph.Outputs[outputs[2]];
            float[] after = gamma > 1 ? graph.Outputs[outputs[3]] : null;
            var candidates = new int[gamma * k];
            var unary = new float[gamma * k];
            var transitions = after == null ? null : new float[(gamma - 1) * k * k];
            for (int e = 0; e < gamma; e++)
            {
                int row = e * lanes + lane;
                for (int c = 0; c < k; c++) candidates[e * k + c] = (int)ids[row * k + c];
                own.AsSpan(row * k, k).CopyTo(unary.AsSpan(e * k));
                if (e > 0) after.AsSpan((row - lanes) * k * k, k * k).CopyTo(transitions.AsSpan((e - 1) * k * k));
            }
            return new DraftLattice(gamma, k, candidates, unary, anchored.AsSpan(lane * k, k).ToArray(), transitions);
        }

        /// <summary>Tests: a lone block's trace outputs (<see cref="StepOutputs.Trace"/>) as each slot's logits, candidates and
        /// scores.</summary>
        private DFlashSlotTrace[] ReadDFlashTrace(CachedGraph graph, int[] trace, int gamma, int vocab)
        {
            float[] logits = graph.Outputs[trace[0]];
            var slots = new DFlashSlotTrace[gamma];
            // A Markov head's trace holds each draft's column after the head's logits: a slot's logits are its column.
            bool markov = DFlashSettings.MarkovRank > 0 && trace.Length == 1 + gamma;
            for (int e = 0; e < gamma; e++)
            {
                slots[e] = new DFlashSlotTrace { Logits = markov ? (float[])graph.Outputs[trace[1 + e]].Clone() : logits.AsSpan(e * vocab, vocab).ToArray() };
                if (markov) continue;
                if (trace.Length > 1 + 2 * e + 1)
                {
                    slots[e].Candidates = Array.ConvertAll(graph.Outputs[trace[1 + 2 * e]], v => (int)v);
                    slots[e].Scores = (float[])graph.Outputs[trace[2 + 2 * e]].Clone();
                }
            }
            return slots;
        }

        /// <summary>
        /// The block's program: the draft layers over [anchor, MASK x (b-1)] at positions p .. p + b - 1, then the head over
        /// rows 1 .. b - 1 (every row for a Markov head that samples from the anchor). Its outputs
        /// (<see cref="StepOutputs.Draft"/>) are the drafted ids as F32 values, then their confidences, in block order. The head
        /// scores part <paramref name="part"/> of the vocabulary (-1: all of it; StandardDecoderModel.DraftVocabulary.cs). With
        /// <paramref name="asLattice"/> a selector's outputs are its lattice (<see cref="StepOutputs.Lattice"/>) instead of a walk
        /// through it.
        /// </summary>
        private StepOutputs EmitDFlashBlock(GraphStep step, Tensor embedded, int b, int part = -1, bool asLattice = false)
        {
            DFlashConfig cfg = DFlashSettings;
            int hidden = cfg.HiddenSize, hd = cfg.HeadDim, heads = cfg.NumHeads, kvHeads = cfg.NumKVHeads, gamma = b - 1;
            var positions = new int[b];
            for (int i = 0; i < b; i++) positions[i] = step.Starts[0] + i;
            step.SetPositions(positions);
            int ringRows = DFlashRingRowsInput(step, b);
            // The ring's slots the block attends (DFlashRingAttentionSlots): a kept step advances only while its block stays inside them.
            int slots = DFlashRingAttentionSlots(step.Starts[0], b);
            if (slots < DFlashRingRows) step.LimitAdvance(step.Starts[0], slots - b, 0);
            int[] masks = DFlashBlockMaskInputs(step, b, slots: slots);
            int[] spans = slots == DFlashRingRows ? DFlashRingSpanInputs(step, b, _ => DFlashRingHeld()) : null;
            // The convolution's taps reach back up to taps - 1 rows; the rows before the block are zeros.
            int zeros = cfg.HasConv && cfg.ConvKernelSize > 1
                ? step.ConstantInputF32(new float[(long)hidden * (cfg.ConvKernelSize - 1)], hidden, cfg.ConvKernelSize - 1) : -1;
            float scale = 1f / MathF.Sqrt(hd);

            // The rows come from DFlashEmbedding, which already applied the target's weighted entry norm where the drafter embeds
            // with the target's table (DFlashEntryNormWeight): a second RMSNorm here applied the weights twice.
            int x = step.HiddenInput(embedded, hidden, b);
            for (int il = 0; il < cfg.NumLayers; il++)
            {
                string[] names = _dflashLayerNames[il];
                int h = step.RmsNorm(x, step.Weight(names[DfAttnNorm]), cfg.Eps);
                // DFlash2: one projection of the sublayer's input gives both its input filter and its output filter.
                int attnTaps = -1;
                if (cfg.HasConv)
                {
                    attnTaps = step.MatMul(names[DfAttnConvProj], h);
                    h = EmitDFlashConv(step, h, attnTaps, names[DfAttnConvBase], side: 0, b, zeros);
                }
                (int q, int k, int v) = EmitDFlashBlockHeads(step, il, h, b, spans, [ringRows], _ => (_dflashRingK, _dflashRingV));
                EmitDFlashRingWrite(step, il, k, v, b, ringRows, out int ringK, out int ringV);
                if (slots < DFlashRingRows)
                {
                    long rowBytes = hd * (long)DFlashRingType.Size();
                    ringK = step.View3(ringK, hd, slots, kvHeads, rowBytes, rowBytes * DFlashRingRows, 0);
                    ringV = step.View3(ringV, hd, slots, kvHeads, rowBytes, rowBytes * DFlashRingRows, 0);
                }
                // Attention sinks (the DSpark module's): one logit per head in each query's softmax, the op's fifth operand.
                int sinks = cfg.HasAttentionSinks ? step.Weight(names[DfAttnSinks]) : -1;
                int fa = step.FlashAttention(step.Permute(q, 0, 2, 1, 3), ringK, ringV, masks[il], scale, sinks: sinks);
                fa = step.Reshape(fa, (long)heads * hd, b);
                if (spans != null) step.EndFused(stackalloc[] { fa });
                int attn = DFlashProjection(step, names[DfAttnOutput], names[DfAttnOutputBias], fa);
                if (cfg.HasConv) attn = EmitDFlashConv(step, attn, attnTaps, names[DfAttnConvBase], side: 1, b, zeros);
                x = step.Op(GraphOp.Add, attn, x);

                int f = step.RmsNorm(x, step.Weight(names[DfFfnNorm]), cfg.Eps);
                int ffnTaps = -1;
                if (cfg.HasConv)
                {
                    ffnTaps = step.MatMul(names[DfFfnConvProj], f);
                    f = EmitDFlashConv(step, f, ffnTaps, names[DfFfnConvBase], side: 0, b, zeros);
                }
                // The drafter ships gate and up apart (the trunk's gate/up fusion covers blk.N. names only).
                f = UnnormalizedRowsProduct(step, names[DfFfnDown], step.Op(GraphOp.SwigluSplit, step.MatMul(names[DfFfnGate], f), step.MatMul(names[DfFfnUp], f)));
                if (cfg.HasConv) f = EmitDFlashConv(step, f, ffnTaps, names[DfFfnConvBase], side: 1, b, zeros);
                x = step.Op(GraphOp.Add, f, x);
            }
            int cur = step.RmsNorm(x, step.Weight(DFlashConfig.WeightPrefix + "output_norm.weight"), cfg.Eps);
            var trace = DFlashTraceForTests ? new List<int>() : null;
            if (cfg.MarkovRank > 0)
            {
                // DSpark: every draft row's logits take the Markov bias chained from the one before.
                int first = cfg.DraftsFromAnchorRow ? 0 : 1, drafts = b - first;
                int markovRows = first == 0 ? cur : step.View2(cur, hidden, drafts, hidden * 4L, hidden * 4L);
                return new StepOutputs { Logits = -1, Final = -1, Hidden = -1, Draft = EmitDFlashMarkov(step, markovRows, drafts, trace), Trace = trace?.ToArray() };
            }
            // Row 0 is the anchor's own prediction, which neither head reads.
            int rows = step.View2(cur, hidden, gamma, hidden * 4L, hidden * 4L);
            if (asLattice)
                return new StepOutputs { Logits = -1, Final = -1, Hidden = -1, Lattice = EmitDFlashLattice(step, rows, gamma, 1, EmitDFlashAnchor(step), part) };
            int[] draft = cfg.HasSelector ? EmitDFlashSelector(step, rows, gamma, trace: trace, part: part)
                : EmitDFlashTop1(step, rows, gamma, trace, part);
            return new StepOutputs { Logits = -1, Final = -1, Hidden = -1, Draft = draft, Trace = trace?.ToArray() };
        }

        /// <summary>The additive mask [ringRows, b] (F16) of sequence <paramref name="sequence"/>'s block attending its ring,
        /// which holds the positions <paramref name="held"/> returns (the bound ring's when null), refilled when the step
        /// advances: over <paramref name="window"/> positions with the block <paramref name="causal"/> or not (the drafter's
        /// when null, every layer's alike).</summary>
        private int DFlashBlockMaskInput(GraphStep step, int b, int sequence = 0, Func<(int From, int End)> held = null, int? window = null,
            bool? causal = null, int slots = 0)
        {
            held ??= DFlashRingHeld;
            DFlashBlockWindow seen = DFlashSeen(window ?? DFlashSettings.SlidingWindow, causal ?? DFlashSettings.CausalBlock);
            if (slots <= 0) slots = DFlashRingRows;
            var mask = new ushort[(long)slots * b];
            seen.FillMask(mask, held(), step.Starts[sequence], b, slots);
            int node = step.InputF16(mask, slots, b);
            step.RefillOnAdvance(node, () =>
            {
                seen.FillMask(mask, held(), step.Starts[sequence], b, slots);
                return true;
            });
            return node;
        }

        /// <summary>What a layer's block sees of its ring, over <paramref name="window"/> positions and <paramref name="causal"/> or not.</summary>
        private DFlashBlockWindow DFlashSeen(int window, bool causal) => new(DFlashRingRows, window, DFlashSettings.WindowBeforeAnchor, causal);

        /// <summary>
        /// The ring slots a block at <paramref name="p"/> attends: until the ring wraps, every position the ring holds and the
        /// block's own rows sit in its first p + b slots, so the attention reads them, rounded up to whole
        /// <see cref="DFlashRingWindowStep"/>s (the slots past them are closed in the mask anyway); once it wraps, the whole ring.
        /// ggml-cuda converts an F32 K/V to F16 whole at every flash attention and attends every row it is given: Qwen3.5-4B's
        /// drafter spent 2.2 ms of a 4.8 ms block (A40) on its 8224-row ring's conversion and attention at a 3K-token context.
        /// The step's graph then changes once a window step (its kept step advances no further, LimitAdvance). On ggml_cuda,
        /// where it was measured (tests window the other ggml backends through DFlashRingWindowStepForTests); the direct CUDA
        /// executor's ring kernel takes only a whole, contiguous ring.
        /// </summary>
        private int DFlashRingAttentionSlots(int p, int b)
        {
            int ringRows = DFlashRingRows;
            long end = (long)p + b;
            if ((_backend != BackendType.GgmlCuda && DFlashRingWindowStepForTests <= 0) || end > ringRows) return ringRows;
            return (int)Math.Min(ringRows, (end + DFlashRingWindowStep - 1) / DFlashRingWindowStep * DFlashRingWindowStep);
        }

        /// <summary>The granule of <see cref="DFlashRingAttentionSlots"/>: a draft's graph is traced again once this many positions.</summary>
        private int DFlashRingWindowStep => DFlashRingWindowStepForTests > 0 ? DFlashRingWindowStepForTests : 1024;

        /// <summary>Tests: a finer granule, so a small ring's windows change within a test's positions (on every backend).</summary>
        internal int DFlashRingWindowStepForTests { get; set; }

        /// <summary>Each draft layer's mask (<see cref="DFlashBlockMaskInput"/>): one per distinct window and block causality, in
        /// layer order, so a drafter whose layers all attend alike has the one mask it always had and Qwen3.5-4B's (causal
        /// sliding layers 0-4, a bidirectional global layer 5) has two.</summary>
        private int[] DFlashBlockMaskInputs(GraphStep step, int b, int sequence = 0, Func<(int From, int End)> held = null, int slots = 0)
            => ByDFlashLayerKind((window, causal) => DFlashBlockMaskInput(step, b, sequence, held, window, causal, slots));

        /// <summary>What <paramref name="make"/> makes for every draft layer, once for each distinct window and block causality, in
        /// layer order.</summary>
        private int[] ByDFlashLayerKind(Func<int, bool, int> make)
        {
            DFlashConfig cfg = DFlashSettings;
            var byLayer = new int[cfg.NumLayers];
            var made = new Dictionary<(int Window, bool Causal), int>();
            for (int il = 0; il < cfg.NumLayers; il++)
            {
                var kind = (cfg.LayerWindow(il), cfg.IsCausalLayer(il));
                if (!made.TryGetValue(kind, out int node)) made[kind] = node = make(kind.Item1, kind.Item2);
                byLayer[il] = node;
            }
            return byLayer;
        }

        // ---------------------------------------------------------------- the block's attention as one operation

        /// <summary>Tests: a block's attention over its rings and the writes into them run as their ops, not as
        /// <see cref="GraphFusion.RingStepAttention"/> and <see cref="GraphFusion.RingKeys"/> regions.</summary>
        internal bool DFlashRingRegionsDisabledForTests { get; set; }

        /// <summary>Whether the executor may take <paramref name="rows"/> rows a request of a draft layer's attention, or of its keys and
        /// values, as one operation (<see cref="GraphCapabilities.StepAttentionRows"/>).</summary>
        private bool TakesDFlashRingRegions(GraphStep step, int rows)
            => rows <= GraphExecutor.Capabilities.StepAttentionRows && !DFlashRingRegionsDisabledForTests && step.Degree == 1 && step.Sequences <= 64
                && DFlashRingRegionsFit;

        /// <summary>Whether the drafter's attention is one of those that <see cref="GraphFusion.RingStepAttention"/> and
        /// <see cref="GraphFusion.RingKeys"/> describe.</summary>
        private bool DFlashRingRegionsFit => DFlashSettings is { FamilyBlocks: false, IsDSpine: false, HasAttentionSinks: false }
            && DFlashRotary is { NeoX: true, ExtFactor: 0f, FreqFactorsWeight: null };

        /// <summary>Halves where the executor runs those regions over this drafter's heads: its kernels go over halves, as over an
        /// attention's caches.</summary>
        private protected override DType ChooseDFlashRingType()
            => _backend == BackendType.GgmlMetal && GraphExecutor is { } executor && DFlashRingRegionsFit
                && executor.TakesStepAttention(DFlashSettings.HeadDim, DFlashSettings.NumHeads, DFlashSettings.NumKVHeads) ? DType.Float16 : DType.Float32;

        private int DFlashRingFormat => DFlashRingType == DType.Float16 ? GraphFormat.F16 : GraphFormat.F32;

        /// <summary>What every row of the step's blocks sees of its request's ring (<see cref="DFlashBlockWindow.TryFillSpans"/>, I32
        /// [2 * rows]), one input for each kind of layer, in layer order, refilled when the step advances. Null where the executor has no
        /// operation for the block's attention, or a row sees no such run of cells.</summary>
        private int[] DFlashRingSpanInputs(GraphStep step, int b, Func<int, (int From, int End)> held)
        {
            if (!TakesDFlashRingRegions(step, b)) return null;
            int n = step.Sequences;
            bool runs = true;
            int[] byLayer = ByDFlashLayerKind((window, causal) =>
            {
                DFlashBlockWindow seen = DFlashSeen(window, causal);
                var spans = new int[2 * n * b];
                bool Fill()
                {
                    for (int j = 0; j < n; j++)
                        if (!seen.TryFillSpans(spans.AsSpan(2 * j * b, 2 * b), held(j), step.Starts[j], b)) return false;
                    return true;
                }
                runs &= Fill();
                int node = step.InputI32(spans, spans.Length);
                step.RefillOnAdvance(node, Fill);
                return node;
            });
            return runs ? byLayer : null;
        }

        /// <summary>A block layer's queries [head_dim, heads, rows] and keys, normed and rotated, and its values [head_dim, kv_heads, rows],
        /// from the sublayer's input <paramref name="h"/>. With <paramref name="spans"/> (<see cref="DFlashRingSpanInputs"/>) they, the
        /// writes into the rings and the attention are a <see cref="GraphFusion.RingStepAttention"/> region, which the caller closes with
        /// the attention's rows.</summary>
        private (int Q, int K, int V) EmitDFlashBlockHeads(GraphStep step, int layer, int h, int rows, int[] spans, ReadOnlySpan<int> ringRows,
            Func<int, (Tensor[] K, Tensor[] V)> rings)
        {
            DFlashConfig cfg = DFlashSettings;
            string[] names = _dflashLayerNames[layer];
            int hd = cfg.HeadDim, heads = cfg.NumHeads, kvHeads = cfg.NumKVHeads;
            if (spans == null)
                return (EmitDFlashHeads(step, names[DfAttnQ], names[DfAttnQBias], h, heads, rows, names[DfAttnQNorm]),
                    EmitDFlashHeads(step, names[DfAttnK], names[DfAttnKBias], h, kvHeads, rows, names[DfAttnKNorm]),
                    DFlashHeads(step, names[DfAttnV], names[DfAttnVBias], h, kvHeads, rows));
            int q = DFlashHeads(step, names[DfAttnQ], names[DfAttnQBias], h, heads, rows), k = DFlashHeads(step, names[DfAttnK], names[DfAttnKBias], h, kvHeads, rows);
            int v = DFlashHeads(step, names[DfAttnV], names[DfAttnVBias], h, kvHeads, rows);
            var inputs = new List<int>(7 + 3 * ringRows.Length) { q, k, v, step.Weight(names[DfAttnQNorm]), step.Weight(names[DfAttnKNorm]), step.Positions, spans[layer] };
            for (int j = 0; j < ringRows.Length; j++) AddDFlashRing(step, inputs, layer, rings(j), ringRows[j]);
            RotarySpec rope = DFlashRotary;
            step.BeginFused(GraphFusion.RingStepAttention, CollectionsMarshal.AsSpan(inputs), stackalloc long[] { rope.Dims, ringRows.Length },
                stackalloc[] { cfg.Eps, rope.FreqBase, rope.FreqScale, rope.AttnFactor, 1f / MathF.Sqrt(hd) });
            return (TurnDFlashHeads(step, q, names[DfAttnQNorm]), TurnDFlashHeads(step, k, names[DfAttnKNorm]), v);
        }

        /// <summary>Draft layer <paramref name="layer"/>'s K and V of the encoded rows <paramref name="g"/> [hidden, rows], those of
        /// <paramref name="counts"/> rows a request one after another at <paramref name="positions"/> (I32 [rows]), into each request's
        /// rings at the cells <paramref name="ringRows"/> (-1: that request's are not written): a <see cref="GraphFusion.RingKeys"/> region
        /// where the executor may run it as one operation.</summary>
        private void EmitDFlashContextWrites(GraphStep step, int layer, int g, int positions, int[] counts, int[] ringRows, Func<int, (Tensor[] K, Tensor[] V)> rings)
        {
            DFlashConfig cfg = DFlashSettings;
            int hd = cfg.HeadDim, kvHeads = cfg.NumKVHeads, n = counts.Length, rows = 0, most = 0;
            foreach (int count in counts) (rows, most) = (rows + count, Math.Max(most, count));
            bool whole = TakesDFlashRingRegions(step, most) && Array.TrueForAll(ringRows, node => node >= 0);
            int k, v;
            if (whole)
            {
                string[] names = _dflashLayerNames[layer];
                k = DFlashHeads(step, names[DfAttnK], names[DfAttnKBias], g, kvHeads, rows);
                v = DFlashHeads(step, names[DfAttnV], names[DfAttnVBias], g, kvHeads, rows);
                var inputs = new List<int>(4 + 3 * n) { k, v, step.Weight(names[DfAttnKNorm]), positions };
                for (int s = 0; s < n; s++) AddDFlashRing(step, inputs, layer, rings(s), ringRows[s]);
                RotarySpec rope = DFlashRotary;
                step.BeginFused(GraphFusion.RingKeys, CollectionsMarshal.AsSpan(inputs), stackalloc long[] { rope.Dims, n },
                    stackalloc[] { cfg.Eps, rope.FreqBase, rope.FreqScale, rope.AttnFactor });
                k = TurnDFlashHeads(step, k, names[DfAttnKNorm], positions);
            }
            else (k, v) = EmitDFlashContextKv(step, layer, g, rows, positions);
            const long f = sizeof(float);
            long kRow = (long)hd * kvHeads * f;
            int last = -1;
            for (int s = 0, first = 0; s < n; first += counts[s], s++)
            {
                if (ringRows[s] < 0) continue;
                (Tensor[] ringK, Tensor[] ringV) = rings(s);
                EmitDFlashRingWrite(step, layer, step.View3(k, hd, kvHeads, counts[s], hd * f, kRow, first * kRow),
                    v < 0 ? -1 : step.View3(v, hd, kvHeads, counts[s], hd * f, kRow, first * kRow), counts[s], ringRows[s], out _, out last,
                    ringK[layer], ringV[layer], effect: !whole || s + 1 < n);
            }
            if (!whole) return;
            step.EndFused(stackalloc[] { last });
            step.Effect(last);
        }

        /// <summary>A request's rings of draft layer <paramref name="layer"/> and the cells of its rows, as a region's inputs.</summary>
        private void AddDFlashRing(GraphStep step, List<int> inputs, int layer, (Tensor[] K, Tensor[] V) ring, int ringRows)
        {
            DFlashConfig cfg = DFlashSettings;
            inputs.Add(step.State(ring.K[layer], DFlashRingFormat, cfg.HeadDim, DFlashRingRows, cfg.NumKVHeads));
            inputs.Add(step.State(ring.V[layer], DFlashRingFormat, cfg.HeadDim, DFlashRingRows, cfg.NumKVHeads));
            inputs.Add(ringRows);
        }

        /// <summary>
        /// DFlash2's grouped dynamic convolution on [hidden, b] rows <paramref name="x"/>: tap t of channel c at block row r
        /// is (base[side][t][c] + taps[r][side][t][c / group]) times x[r - t][c], nothing for r &lt; t (the filter never reaches
        /// across the block). <paramref name="taps"/> is the conv projection [2 * taps * groups, b] of the sublayer's input;
        /// side 0 filters the input, side 1 the sublayer's output. Each tap is the product of the shifted rows with the
        /// per-channel base and with the per-group delta (each broadcast), the shift a concatenation behind zeros. The ops are
        /// a region (<see cref="GraphFusion.DFlashConv"/>): an executor with its kernel computes them in one dispatch, with
        /// their roundings (about ten small kernels a convolution, twenty convolutions a Qwen3.8-27B DFlash2 block).
        /// <para>With <paramref name="lanes"/> blocks (several requests' blocks, one after another: [hidden, lanes * b]) each is
        /// convolved on its own, the taps never reaching from one into the next: the same ops over a lane dimension (4-D views,
        /// so the count of kernels does not grow with the lanes), and the region names the block's rows.</para>
        /// </summary>
        private int EmitDFlashConv(GraphStep step, int x, int taps, string baseName, int side, int b, int zeros, int lanes = 1)
        {
            DFlashConfig cfg = DFlashSettings;
            int hidden = cfg.HiddenSize, width = cfg.ConvKernelSize, group = cfg.ConvGroupSize, groups = cfg.ConvNumGroups;
            long stride = cfg.ConvProjOutSize, half = (long)width * groups;
            const long f = sizeof(float);
            int baseKernel = step.Weight(baseName);   // [hidden, taps, 2]
            bool region = !DFlashConvRegionsDisabledForTests;
            if (region && lanes == 1)
                step.BeginFused(GraphFusion.DFlashConv, stackalloc[] { x, taps, baseKernel }, stackalloc long[] { width, group, groups, side, stride });
            else if (region)
                step.BeginFused(GraphFusion.DFlashConv, stackalloc[] { x, taps, baseKernel }, stackalloc long[] { width, group, groups, side, stride, b });
            int result = -1;
            for (int t = 0; t < width && t < b; t++)
            {
                int n = b - t;
                long channelsAt = ((long)side * width + t) * hidden * f;
                int term;
                if (lanes == 1)
                {
                    int shifted = step.View3(x, group, groups, n, group * f, hidden * f, 0);                              // x rows 0 .. n
                    int channels = step.View3(baseKernel, group, groups, 1, group * f, hidden * f, channelsAt);
                    int delta = step.Cont(step.View3(taps, 1, groups, n, f, stride * f, (t * stride + side * half + (long)t * groups) * f));
                    term = step.Op(GraphOp.Add, step.Op(GraphOp.Mul, shifted, channels), step.Op(GraphOp.Mul, shifted, delta));
                    term = step.Reshape(term, hidden, n);                                                               // rows t .. b
                    if (t > 0)
                        term = step.Op(GraphOp.Concat, [step.View2(zeros, hidden, t, hidden * f, 0), term], [1]);
                }
                else
                {
                    // Each lane's rows 0 .. n, and the deltas of its rows t .. b.
                    int shifted = step.View4(x, group, groups, n, lanes, group * f, hidden * f, b * hidden * f, 0);
                    int channels = step.View3(baseKernel, group, groups, 1, group * f, hidden * f, channelsAt);
                    int delta = step.Cont(step.View4(taps, 1, groups, n, lanes, f, stride * f, b * stride * f,
                        (t * stride + side * half + (long)t * groups) * f));
                    term = step.Op(GraphOp.Add, step.Op(GraphOp.Mul, shifted, channels), step.Op(GraphOp.Mul, shifted, delta));
                    term = step.Reshape(term, hidden, n, lanes);                                                        // each lane's rows t .. b
                    if (t > 0)
                        term = step.Op(GraphOp.Concat, stackalloc[] { step.View3(zeros, hidden, t, lanes, hidden * f, t * hidden * f, 0), term },
                            [1]);
                }
                result = result < 0 ? term : step.Op(GraphOp.Add, result, term);
            }
            if (lanes > 1) result = step.Reshape(result, hidden, (long)lanes * b);
            if (region) step.EndFused(stackalloc[] { result });
            return result;
        }

        /// <summary>The target head's raw logits of <paramref name="n"/> rows <paramref name="rows"/>: [vocab, n], the first
        /// Config.VocabSize rows of a head padded past the vocabulary (Inkling 2's 201024 rows over 200058 tokens) made contiguous,
        /// so no padding row is ever a candidate; a head of the vocabulary's rows is the product alone (the program as it was).
        /// <paramref name="columns"/> &gt;= 0 names the product's columns (MatMul's third operand). Over a part of the vocabulary
        /// (<paramref name="part"/> &gt;= 0) the scores are its tokens' alone: [the part's rows, n].</summary>
        private int EmitDFlashHeadLogits(GraphStep step, int rows, int n, int columns, int part = -1)
        {
            if (part >= 0) return EmitDraftPartLogits(step, rows, part);
            int logits = columns >= 0 ? step.MatMul(DFlashTargetOutputWeightName, rows, columns) : step.MatMul(DFlashTargetOutputWeightName, rows);
            long padded = DFlashTargetHeadRows();
            return padded > Config.VocabSize ? step.Cont(step.View2(logits, Config.VocabSize, n, padded * sizeof(float), 0)) : logits;
        }

        /// <summary>Plain DFlash: each row's top-1 of the target head's softmax and its probability (the head's raw logits:
        /// no logit scale, no softcap). Outputs: the ids as F32 [gamma], the confidences [gamma].</summary>
        private int[] EmitDFlashTop1(GraphStep step, int rows, int gamma, List<int> trace = null, int part = -1)
        {
            int vocab = DraftPartRows(part);
            int logits = EmitDFlashHeadLogits(step, rows, gamma, -1, part);
            trace?.Add(step.Output(logits, (long)vocab * gamma));
            int probs = step.Op(GraphOp.SoftMaxExt, stackalloc[] { logits }, default, stackalloc[] { 1f, 0f });
            int best = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, stackalloc[] { probs }, stackalloc long[] { 1 }));        // I32 [1, gamma]
            int conf = step.Op(GraphOp.GetRows, step.Reshape(probs, 1, vocab, gamma), best);                                // [1, 1, gamma]
            int ids = EmitDFlashTokenIds(step, step.Reshape(best, gamma), part);
            return new[] { step.Output(ids, gamma), step.Output(conf, gamma) };
        }

        /// <summary>
        /// DSpark's Markov head on the device (llama.cpp's build_dspark_markov_head, greedy): the target head's raw logits of
        /// the draft rows, and for draft e the column col_e = logits_e + w2 · w1[prev_e] (+ w2's bias), prev_0 the anchor and
        /// prev_e the id draft e - 1 chose (its top-1, gathered by index on the device). Outputs: each draft's id (F32 [1]) in
        /// order, then each draft's confidence (the softmax of its column at the choice, as the per-op head's).
        /// </summary>
        private int[] EmitDFlashMarkov(GraphStep step, int rows, int drafts, List<int> trace = null, int confidenceRows = -1)
        {
            int vocab = Config.VocabSize;
            string prefix = DFlashConfig.WeightPrefix;
            const long f = sizeof(float);
            int logits = EmitDFlashHeadLogits(step, rows, drafts, drafts);                                                 // [vocab, drafts]
            trace?.Add(step.Output(logits, (long)vocab * drafts));
            var anchor = new[] { _graphDraftAnchor };
            int prev = step.InputI32(anchor, 1);
            step.RefillOnAdvance(prev, () =>
            {
                anchor[0] = _graphDraftAnchor;
                return true;
            });
            int w2Bias = _weights.ContainsKey(prefix + "markov_w2.bias") ? step.Weight(prefix + "markov_w2.bias") : -1;
            var outputs = new int[2 * drafts];
            for (int e = 0; e < drafts; e++)
            {
                int embedded = EmitDFlashCodebookRows(step, prefix + "markov_w1.weight", prev);                            // [rank, 1]
                int bias = step.MatMul(prefix + "markov_w2.weight", embedded, 1);                                         // [vocab, 1]
                if (w2Bias >= 0) bias = step.Op(GraphOp.Add, bias, w2Bias);
                int col = step.Op(GraphOp.Add, step.View2(logits, vocab, 1, vocab * f, e * vocab * f), bias);
                trace?.Add(step.Output(col, vocab));   // tests: each draft's column, the Markov bias added
                int best = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, [col], [1]));       // I32 [1, 1]
                outputs[e] = step.Output(EmitDFlashTokenIds(step, step.Reshape(best, 1)), 1);
                if (confidenceRows >= 0)
                {
                    // The confidence projection (a family-block drafter's head) over the row and the predecessor's embedding.
                    long hidden = Config.HiddenSize;
                    int row = step.Cont(step.View2(confidenceRows, hidden, 1, hidden * f, e * hidden * f));
                    outputs[drafts + e] = step.Output(EmitDFlashConfidence(step, row, embedded), 1);
                }
                else
                {
                    int probs = step.Op(GraphOp.SoftMaxExt, stackalloc[] { col }, default, stackalloc[] { 1f, 0f });
                    outputs[drafts + e] = step.Output(step.Op(GraphOp.GetRows, step.Reshape(probs, 1, vocab), best), 1);
                }
                prev = step.Reshape(best, 1);
            }
            return outputs;
        }

        /// <summary>
        /// DFlash2's candidate selector on the device: each row's top selector_top_k candidates of the target head, their
        /// logits through the target's logit transform (scale, then softcap: monotonic, so it leaves the candidates as they
        /// are and is applied to k values instead of the vocabulary), and the greedy walk through the lattice
        ///     score[e][c] = unary[e][c] + &lt;A[pred_e] * (P h_e), B[cand[e][c]]&gt;
        /// with pred_0 the anchor and pred_e the candidate position e - 1 chose, picked by its index on the device. Outputs:
        /// each position's id (F32 [1]) in order, then each position's confidence (the softmax of its scores at the choice).
        /// <para>Several requests' blocks (<paramref name="lanes"/> &gt; 1) walk their lattices together: <paramref name="rows"/>
        /// are position-major (row e * lanes + j is lane j's position e), so each step's rows of every lane are one block, the
        /// anchors are <paramref name="anchors"/> (I32 [lanes]), the products and gathers run over the lane dimension, and
        /// each output holds the lanes' values in order (F32 [lanes]).</para>
        /// </summary>
        private int[] EmitDFlashSelector(GraphStep step, int rows, int gamma, int lanes = 1, int anchors = -1, List<int> trace = null,
            int part = -1)
        {
            DFlashConfig cfg = DFlashSettings;
            int k = cfg.SelectorTopK, rank = cfg.SelectorRank;
            string prefix = DFlashConfig.WeightPrefix;
            const long f = sizeof(float);
            if (lanes > 1) return EmitDFlashSelectorLanes(step, rows, gamma, lanes, anchors, part);
            (int unary, int candIds, int projected, int successors, int predecessors) = EmitDFlashSelectorRows(step, rows, gamma, gamma > 1, part, trace);
            int pred = EmitDFlashCodebookRows(step, prefix + "selector_predecessor.weight", anchors >= 0 ? anchors : EmitDFlashAnchor(step));   // [rank, 1]

            var outputs = new int[2 * gamma];
            int chosen = -1;
            // The walk is one region (tests that trace it read its scores).
            if (trace == null)
                step.BeginFused(GraphFusion.DFlashSelectorWalk, stackalloc[] { unary, candIds, successors, gamma > 1 ? predecessors : successors, projected, pred },
                    stackalloc long[] { k, rank, gamma, 1 });
            for (int e = 0; e < gamma; e++)
            {
                if (e > 0)
                    pred = step.Op(GraphOp.GetRows, step.View2(predecessors, rank, k, rank * f, (long)(e - 1) * k * rank * f), chosen);
                int m = step.Op(GraphOp.Mul, pred, step.View2(projected, rank, 1, rank * f, (long)e * rank * f));
                int transition = step.Op(GraphOp.MulMat, step.View2(successors, rank, k, rank * f, (long)e * k * rank * f), m);   // [k, 1]
                int score = step.Op(GraphOp.Add, step.View2(unary, k, 1, k * f, (long)e * k * f), transition);
                chosen = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, [score], [1]));          // I32 [1, 1]
                int probs = step.Op(GraphOp.SoftMaxExt, stackalloc[] { score }, default, stackalloc[] { 1f, 0f });
                outputs[e] = step.Op(GraphOp.GetRows, step.View2(candIds, 1, k, f, (long)e * k * f), chosen);
                outputs[gamma + e] = step.Op(GraphOp.GetRows, step.Reshape(probs, 1, k), chosen);
                if (trace != null)
                {
                    trace.Add(step.Output(step.Cont(step.View2(candIds, 1, k, f, (long)e * k * f)), k));
                    trace.Add(step.Output(score, k));
                }
            }
            if (trace == null) step.EndFused(outputs);
            for (int i = 0; i < outputs.Length; i++) outputs[i] = step.Output(outputs[i], 1);
            return outputs;
        }

        /// <summary>
        /// What the selector's scores are made of, for <paramref name="n"/> rows of the head: each row's candidates' own scores
        /// (<c>Unary</c> [k, n]) and ids (<c>Ids</c>, F32 [1, k * n]), the row projected (<c>Projected</c> [rank, n]) and its
        /// candidates' rows of the two tables, as successors and, where <paramref name="predecessors"/> asks for them, as predecessors
        /// ([rank, k * n] each).
        /// </summary>
        private (int Unary, int Ids, int Projected, int Successors, int Predecessors) EmitDFlashSelectorRows(GraphStep step, int rows, int n,
            bool predecessors, int part, List<int> trace = null)
        {
            DFlashConfig cfg = DFlashSettings;
            int vocab = DraftPartRows(part), k = cfg.SelectorTopK;
            string prefix = DFlashConfig.WeightPrefix;
            int logits = EmitDFlashHeadLogits(step, rows, n, -1, part);                                                    // [vocab, n]
            trace?.Add(step.Output(logits, (long)vocab * n));
            int cand = EmitDFlashSelectorCandidates(step, logits, vocab, n, k);                                             // I32 [k, n]
            int unary = EmitDFlashUnaryTransform(step,
                step.Reshape(step.Op(GraphOp.GetRows, step.Reshape(logits, 1, vocab, n), cand), k, n));
            int flat = step.Reshape(cand, (long)k * n);
            int ids = EmitDFlashTokenIds(step, flat, part);
            flat = EmitDraftPartTokenRows(step, flat, (long)k * n, part);
            int projected = step.MatMul(prefix + "selector_hidden.weight", rows);
            int successors = EmitDFlashCodebookRows(step, prefix + "selector_successor.weight", flat);
            return (unary, ids, projected, successors, predecessors ? EmitDFlashCodebookRows(step, prefix + "selector_predecessor.weight", flat) : -1);
        }

        /// <summary>The lone block's anchor (I32 [1]), the selector's first predecessor, read again when the kept step advances.</summary>
        private int EmitDFlashAnchor(GraphStep step)
        {
            var anchor = new[] { _graphDraftAnchor };
            int node = step.InputI32(anchor, 1);
            step.RefillOnAdvance(node, () =>
            {
                anchor[0] = _graphDraftAnchor;
                return true;
            });
            return node;
        }

        /// <summary>
        /// The lattice the selector walks (<see cref="EmitDFlashSelector"/>) itself, for proposals that branch: which candidate comes
        /// after which is then the runtime's to choose, by what its proposals were accepted at (<see cref="DraftTree"/>). Rows and
        /// anchors as the walk's. Outputs (<see cref="StepOutputs.Lattice"/>): every row's candidates, F32 ids [k, n], and their own
        /// scores [k, n]; what position 0's score after each lane's anchor, [k, lanes]; and what the later positions' score after each
        /// candidate of the position before, [k (candidate), k (the one before), n - lanes].
        /// </summary>
        private int[] EmitDFlashLattice(GraphStep step, int rows, int gamma, int lanes, int anchors, int part)
        {
            DFlashConfig cfg = DFlashSettings;
            int k = cfg.SelectorTopK, rank = cfg.SelectorRank, n = gamma * lanes, later = n - lanes;
            const long f = sizeof(float);
            (int unary, int ids, int projected, int successors, int predecessors) = EmitDFlashSelectorRows(step, rows, n, later > 0, part);
            int after = EmitDFlashCodebookRows(step, DFlashConfig.WeightPrefix + "selector_predecessor.weight", anchors);                    // [rank, lanes]
            int first = Transitions(step.Reshape(after, rank, 1, lanes), 1, lanes, from: 0);
            int[] outputs = new int[later > 0 ? 4 : 3];
            outputs[0] = step.Output(ids, (long)k * n);
            outputs[1] = step.Output(unary, (long)k * n);
            outputs[2] = step.Output(first, (long)k * lanes);
            if (later > 0)
                outputs[3] = step.Output(Transitions(step.View3(predecessors, rank, k, later, rank * f, k * rank * f, 0), k, later, from: lanes), (long)k * k * later);
            return outputs;

            // <A[before] * (P h), B[candidate]> for rows [from, from + count), each after its `before` predecessors.
            int Transitions(int before, int each, int count, int from)
            {
                int m = step.Op(GraphOp.Mul, before, step.View3(projected, rank, 1, count, rank * f, rank * f, from * rank * f));              // [rank, each, count]
                return step.Op(GraphOp.MulMat, step.View3(successors, rank, k, count, rank * f, k * rank * f, (long)from * k * rank * f), m);   // [k, each, count]
            }
        }

        /// <summary>The selector's unary scores through the target's logit transform (scale, then softcap), where it has one.</summary>
        private int EmitDFlashUnaryTransform(GraphStep step, int unary)
        {
            DFlashConfig cfg = DFlashSettings;
            if (!cfg.HasUnaryLogitTransform) return unary;
            unary = step.Op(GraphOp.Scale, stackalloc[] { unary }, default, stackalloc[] { cfg.LogitScale });
            if (cfg.FinalLogitSoftcap > 0f)
            {
                unary = step.Op(GraphOp.Scale, stackalloc[] { unary }, default, stackalloc[] { 1f / cfg.FinalLogitSoftcap });
                unary = step.Op(GraphOp.Scale, stackalloc[] { step.Op(GraphOp.Tanh, unary) }, default, stackalloc[] { cfg.FinalLogitSoftcap });
            }
            return unary;
        }

        private readonly bool _cudaDFlashSelectorTop16 = Environment.GetEnvironmentVariable("TS_GGML_CUDA_DFLASH_SELECTOR_TOP16") == "1";

        private int EmitDFlashSelectorCandidates(GraphStep step, int logits, int vocab, int rows, int k)
        {
            bool fused = _cudaDFlashSelectorTop16 && _backend == BackendType.GgmlCuda &&
                vocab == 248320 && rows is >= 1 and <= 8 && k == 16;
            if (fused) step.BeginFused(GraphFusion.DFlashSelectorTop16, stackalloc[] { logits });
            int candidates = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, stackalloc[] { logits }, stackalloc long[] { k }));
            if (fused) step.EndFused(stackalloc[] { candidates });
            return candidates;
        }

        /// <summary>
        /// <see cref="EmitDFlashSelector"/>'s walk for several requests' blocks at once: the lattice of every lane's position e
        /// is one contiguous block of the position-major rows, its predecessor rows gathered by each lane's choice at e - 1
        /// (a gather over the lane dimension), its transitions one product a lane (a batched product), its choice each lane's
        /// first-max candidate. The same ops a lane as the walk of one block, with the lanes as a dimension.
        /// </summary>
        private int[] EmitDFlashSelectorLanes(GraphStep step, int rows, int gamma, int lanes, int anchors, int part = -1)
        {
            DFlashConfig cfg = DFlashSettings;
            int k = cfg.SelectorTopK, rank = cfg.SelectorRank;
            string prefix = DFlashConfig.WeightPrefix;
            const long f = sizeof(float);
            (int unary, int candIds, int projected, int successors, int predecessors) = EmitDFlashSelectorRows(step, rows, gamma * lanes, gamma > 1, part);
            int pred = step.Reshape(EmitDFlashCodebookRows(step, prefix + "selector_predecessor.weight", anchors), rank, 1, lanes);

            long block = (long)lanes * k;   // a position's candidates, every lane's
            var outputs = new int[2 * gamma];
            int chosen = -1;
            step.BeginFused(GraphFusion.DFlashSelectorWalk, stackalloc[] { unary, candIds, successors, gamma > 1 ? predecessors : successors, projected, pred },
                stackalloc long[] { k, rank, gamma, lanes });
            for (int e = 0; e < gamma; e++)
            {
                if (e > 0)
                    pred = step.Op(GraphOp.GetRows,
                        step.View3(predecessors, rank, k, lanes, rank * f, k * rank * f, (e - 1) * block * rank * f), chosen); // [rank, 1, lanes]
                int m = step.Op(GraphOp.Mul, pred, step.View3(projected, rank, 1, lanes, rank * f, rank * f, (long)e * lanes * rank * f));
                int transition = step.Op(GraphOp.MulMat,
                    step.View3(successors, rank, k, lanes, rank * f, k * rank * f, e * block * rank * f), m);              // [k, 1, lanes]
                int score = step.Reshape(step.Op(GraphOp.Add, step.View3(unary, k, 1, lanes, k * f, k * f, e * block * f), transition), k, lanes);
                chosen = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, [score], [1]));          // I32 [1, lanes]
                int probs = step.Op(GraphOp.SoftMaxExt, stackalloc[] { score }, default, stackalloc[] { 1f, 0f });
                outputs[e] = step.Op(GraphOp.GetRows, step.View3(candIds, 1, k, lanes, f, k * f, e * block * f), chosen);
                outputs[gamma + e] = step.Op(GraphOp.GetRows, step.Reshape(probs, 1, k, lanes), chosen);
            }
            step.EndFused(outputs);
            for (int i = 0; i < outputs.Length; i++) outputs[i] = step.Output(outputs[i], lanes);
            return outputs;
        }

        /// <summary>The drafter's <c>fc</c> over the target's taps <paramref name="x"/> [feature, <paramref name="columns"/>]: its residual
        /// stream (a hyper-connection family's streams' mean), which is not normalized (<see cref="UnnormalizedRowsProduct"/>), unless
        /// the drafter taps the mixers' normed inputs (<see cref="DFlashConfig.MixerInputTaps"/>).</summary>
        private int DFlashFeatureProduct(GraphStep step, int x, int columns)
            => DFlashSettings is { MixerInputTaps: true } ? step.MatMul(DFlashConfig.WeightPrefix + "fc.weight", x, columns)
                : UnnormalizedRowsProduct(step, DFlashConfig.WeightPrefix + "fc.weight", x, columns: columns);

        /// <summary>Rows <paramref name="ids"/> of a [vocab, rank] selector codebook as [rank, ids], with a quantized table's
        /// per-tensor scale (as the per-op gather applies it).</summary>
        private int EmitDFlashCodebookRows(GraphStep step, string name, int ids)
        {
            int rows = step.Op(GraphOp.GetRows, step.Weight(name), ids);
            return _quantWeights.TryGetValue(name, out QuantizedWeight q) && q.Scale != 1f
                ? step.Op(GraphOp.Scale, stackalloc[] { rows }, default, stackalloc[] { q.Scale })
                : rows;
        }
    }
}
