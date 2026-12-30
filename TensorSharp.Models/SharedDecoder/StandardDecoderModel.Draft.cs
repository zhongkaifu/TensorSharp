// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.GGML;

using TensorSharp.Graph;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// The NextN / MTP draft head, once for every family on the runtime: a decoder layer after the
    /// stack (<c>blk.{NumLayers}</c>) that reads the next token's embedding and the trunk's final-normed
    /// hidden row, each RMS-normed (<c>nextn.enorm</c>, <c>nextn.hnorm</c>), concatenated and projected
    /// (<c>nextn.eh_proj</c>), runs the layer's attention (its own K/V rows in the request's slot) and
    /// FFN or experts through the same graph code as the trunk, and ends in <c>nextn.shared_head_norm</c>
    /// and its own head or the trunk's. The normed row it returns chains the next draft step.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>The draft layer reads (and chains) the trunk's whole residual stream, not its final-normed row
        /// (hyper-connections: the head's mixer is the draft head's own).</summary>
        protected virtual bool DraftChainsStream => false;

        /// <summary>Floats per row of the draft head's input: the stream's width or the hidden size.</summary>
        protected int DraftFeatureWidth => DraftChainsStream ? StreamWidth : Config.HiddenSize;

        /// <summary>Token ids [0, n) the draft head scores: its proposals only (the verify scores the whole vocabulary,
        /// so the answers are the same; a token past them is never drafted).</summary>
        protected virtual int DraftVocabulary => Config.VocabSize;

        /// <summary>Tests score another draft vocabulary than the family's (<see cref="DraftVocabulary"/>).</summary>
        internal int? DraftVocabularyForTests { get; set; }

        private int ScoredDraftVocabulary => Math.Min(DraftVocabularyForTests ?? DraftVocabulary, Config.VocabSize);

        /// <summary>
        /// Whether a load reads the NextN / MTP block its checkpoint carries, as its draft layer (docs/design/glm53flash-unified.md
        /// D25): when the speculation its host handed over (<paramref name="speculation"/>, the server's and the CLI's
        /// <c>--spec</c>) drafts with a per-token head. A run that never drafts with the block then neither uploads its weights nor
        /// keeps its rows in every request's slot, on any backend. It had been read whatever the run asked for, and since the load
        /// uploads every routed expert of a discrete device at once, the block's experts took device memory under <c>--no-spec</c>
        /// too: 780 MiB of Nemotron 3.5 Lightning 30B-A3B MXFP4 on a 24 GB card, which then held 7 requests at a time in place of 16
        /// (488 -> 437 tok/s), and 528 MiB of Qwen4 35B-A3B IQ4_XS.
        /// <para>A caller that gave no speculation (a library, a probe, a host that switches it on a loaded model) may ask for drafts
        /// later, and the nodes of a multi-node group (<paramref name="group"/>) place their layers alike whichever of them was given
        /// the flags: both read the block as before. A head named as a file of its own (<c>--draft-model</c>) is not asked here.</para>
        /// </summary>
        private protected static bool LoadsOwnDraftBlock(SpeculationOptions speculation, ITensorParallelGroup group)
            => speculation == null || group is { NodeCount: > 1 } || speculation.DraftsWith(DraftHeadKind.PerToken);

        /// <summary>A draft head's file that was named beside a checkpoint whose own block drafts: said, not passed over.</summary>
        private protected void SayDraftFileIsNotRead(string draftModelPath)
            => Console.Error.WriteLine($"[{Config.Architecture}] --draft-model '{System.IO.Path.GetFileName(draftModelPath)}' is not read: this checkpoint has its own NextN block, which drafts.");

        /// <summary>The model line's word on a NextN block the load left in the file (<see cref="LoadsOwnDraftBlock"/>).</summary>
        private protected const string DraftBlockLeftNote = "NextN block not loaded (no speculation drafts with it; --spec loads it)";

        /// <summary>The draft layer's weights that must be present (suffixes of blk.{NumLayers}).</summary>
        protected virtual string[] DraftLayerWeights => new[] { "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "attn_norm.weight", "attn_output.weight" };

        /// <summary>The first draft layer's weights are all present (the family loaded them).</summary>
        protected bool HasDraftLayer
        {
            get
            {
                if (DraftLayerCount <= 0) return false;
                int n = Config.NumLayers;
                foreach (string suffix in DraftLayerWeights)
                    if (!HasWeight(LayerName(n, suffix))) return false;
                return _cacheK != null && _cacheK.Length > n && _cacheK[n] != null;
            }
        }

        /// <summary>Run the draft layer over <paramref name="tokens"/> paired with the trunk rows
        /// <paramref name="hRows"/> at <paramref name="startPos"/>; with <paramref name="logitsOut"/> it
        /// returns the last row's logits and its normed hidden row (the next step's input).</summary>
        /// <summary>The replay shapes of the draft layer's steps start with this.</summary>
        private const string DraftShapePrefix = "draft-";

        private enum DraftLayerRun { Declined, Completed, Resident, NoRoom }

        /// <summary>Tests: a draft-layer step fails as its graph's compute allocation would (nothing ran) when this answers true.</summary>
        internal Func<bool> DraftAllocationFailureForTests { get; set; }

        /// <summary>Draft-layer steps given up for device memory (<see cref="RunDraftLayerWithRoom"/>; tests).</summary>
        internal int DraftStepsLostToMemory { get; private set; }

        /// <summary>
        /// <see cref="RunDraftLayer"/> where its graph finds no device memory for its compute (nothing ran): the cached graphs
        /// and kept arenas are freed and it runs once more; still short, the step is given up (<see cref="DraftLayerRun.NoRoom"/>)
        /// and the layer restarts past its rows, as after a gap (its later steps attend only to rows written after them). A draft
        /// is only a guess the trunk verifies, so the request goes on with fewer drafts. It had failed: Qwen3.8 Flash Next's MTP
        /// head on an A40 found 103 MB free beside four requests, and its chain's exception failed the request with HTTP 500.
        /// </summary>
        private DraftLayerRun RunDraftLayerWithRoom(int[] tokens, float[] hRows, int startPos, float[] logitsOut, float[] hOut,
            float[] topOut = null, bool writeChain = false, string chainEmbedding = null)
        {
            try { return RunDraftLayer(tokens, hRows, startPos, logitsOut, hOut, topOut, writeChain, chainEmbedding); }
            catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex) && !SlotApiAcrossNodes)
            {
                FreeGraphMemory();
                try { return RunDraftLayer(tokens, hRows, startPos, logitsOut, hOut, topOut, writeChain, chainEmbedding); }
                catch (InvalidOperationException again) when (IsGraphAllocationFailure(again))
                {
                    DraftStepsLostToMemory++;
                    _draftStart = Math.Max(_draftStart, checked(startPos + tokens.Length));
                    _draftFollowed = -1;
                    return DraftLayerRun.NoRoom;
                }
            }
        }

        private DraftLayerRun RunDraftLayer(int[] tokens, float[] hRows, int startPos, float[] logitsOut, float[] hOut, float[] topOut = null,
            bool writeChain = false, string chainEmbedding = null)
        {
            int rows = tokens.Length, hiddenSize = DraftFeatureWidth;
            if (chainEmbedding == null && (hRows == null || hRows.LongLength < (long)rows * hiddenSize))
                throw new ArgumentException($"{rows} draft rows need {(long)rows * hiddenSize} hidden floats.", nameof(hRows));
            SettlePendingVerify();
            EnsureCacheCapacity(checked(startPos + rows));
            // The layer's rows from here on are the speculator's now, and the carry is not its last row.
            _draftFollowed = -1;
            // Under per-rank graphs the draft layer (unsharded, on the last stage's rank 0) runs as that device's graph, a step of
            // no rank (GraphStep.Rank -1: every head, the model's own weights and the layer's whole cache). It ran per op, which
            // a family whose draft input the per-op path cannot form (Qwen3.8 Flash Next's hyper-connection streams) failed.
            if (GraphUnsupportedReason() != null)
            {
                if (writeChain) return DraftLayerRun.Declined;
                RunDraftLayerPerOp(tokens, hRows, startPos, logitsOut, hOut);
                return DraftLayerRun.Completed;
            }
            EnterStage(StageOfLayer(Config.NumLayers));
            Tensor embedded = null, hidden = null;
            Slot active = SnapshotActive();
            bool top = topOut != null, wantLogits = logitsOut != null || top;
            CachedGraph graph = null;
            bool owned = false;
            StepOutputs outputs = default;
            try
            {
                if (chainEmbedding == null)
                {
                    embedded = DraftEmbedding(tokens);
                    hidden = CreateFloatTensor(hRows.AsSpan(0, rows * hiddenSize).ToArray(), rows, hiddenSize);
                }
                _forwardSw.Start();
                // A draft step runs as the kept one of its width advanced to its position (and replays its recording),
                // as decode steps and verify windows do: its rows are the token embeddings and the trunk's rows.
                string shape = writeChain ? chainEmbedding == null ? "top-chain-start" : "top-chain-next"
                    : top ? "top" : wantLogits ? "logits" : "rows";
                if (DraftAllocationFailureForTests?.Invoke() == true)
                    throw new InvalidOperationException($"{Config.Architecture} graph step failed: graph builder: failed to allocate the graph's compute memory. (injected)");
                graph = RunTraced(rows, new[] { active }, new[] { 0 }, new[] { rows }, new[] { startPos },
                    replayable: rows <= SmallChunkRows, snapshots: false, attentionFloor: active.DraftStart,
                    step => EmitDraftLayer(step, embedded, hidden, wantLogits, top, writeChain, chainEmbedding), out outputs, out owned,
                    shape: DraftShapePrefix + shape,
                    advanceInputs: chainEmbedding == null ? new[] { embedded, hidden } : Array.Empty<Tensor>());
                if (graph == null)
                {
                    if (writeChain) return DraftLayerRun.Declined;
                    throw new NotSupportedException(SpeculationRefusal ?? $"{Config.Architecture}: the draft layer cannot run as a graph.");
                }
                _cacheDeviceDirty = true;
                if (chainEmbedding != null) DeviceDraftChainSteps++;
                if (top)
                {
                    Array.Copy(graph.Outputs[outputs.Logits], topOut, DraftTopK);
                    Array.Copy(graph.Outputs[outputs.Hidden], 0, topOut, DraftTopK, DraftTopK);
                }
                else if (wantLogits)
                {
                    int scored = Math.Min(logitsOut.Length, ScoredDraftVocabulary);
                    Array.Copy(graph.Outputs[outputs.Logits], logitsOut, scored);
                    if (scored < logitsOut.Length) Array.Fill(logitsOut, float.NegativeInfinity, scored, logitsOut.Length - scored);
                }
                if (writeChain && graph.Plan.IsLeafResident(outputs.Final) && graph.Plan.IsLeafResident(outputs.DraftChainToken))
                    return DraftLayerRun.Resident;
                if (!writeChain && wantLogits && hOut != null)
                    Array.Copy(graph.Outputs[outputs.Final], hOut, Math.Min(hOut.Length, hiddenSize));
                return DraftLayerRun.Completed;
            }
            finally
            {
                if (owned) graph?.Dispose();
                embedded?.Dispose();
                hidden?.Dispose();
                EnterStage(0);
                _forwardSw.Stop();
            }
        }

        /// <summary>The draft layer off the graphs (MLX, direct CUDA, the managed CPU): the same block
        /// through the per-op layer, its attention floored at the rows it replayed.</summary>
        private void RunDraftLayerPerOp(int[] tokens, float[] hRows, int startPos, float[] logitsOut, float[] hOut)
        {
            PrepareWrite(_cacheK, startPos);
            int rows = tokens.Length, hiddenSize = Config.HiddenSize, n = Config.NumLayers;
            _forwardSw.Start();
            Tensor x = null;
            try
            {
                EnterStage(_mesh.Stages - 1);
                using (Tensor embedded = DraftEmbedding(tokens))
                using (Tensor e = RMSNormOp(embedded, LayerName(n, "nextn.enorm.weight")))
                using (Tensor trunk = CreateFloatTensor(hRows.AsSpan(0, rows * hiddenSize).ToArray(), rows, hiddenSize))
                using (Tensor h = RMSNormOp(trunk, LayerName(n, "nextn.hnorm.weight")))
                using (Tensor joined = Ops.Concat(null, 1, e, h))
                    x = LinearForward(joined, LayerName(n, "nextn.eh_proj.weight"));
                _attentionFloor = _draftStart;
                try
                {
                    x = LayerOnOneDevice(x, n, TokenPositions.Contiguous(startPos, rows).WithRotary(_ropeDelta, null), batch: null);
                }
                finally
                {
                    _attentionFloor = 0;
                }
                if (logitsOut == null) return;
                string headNorm = HasWeight(LayerName(n, "nextn.shared_head_norm.weight"))
                    ? LayerName(n, "nextn.shared_head_norm.weight") : "output_norm.weight";
                using Tensor lastView = x.Narrow(0, rows - 1, 1);
                using Tensor last = Ops.NewContiguous(lastView);
                using Tensor normed = RMSNormOp(last, headNorm);
                if (hOut != null) Array.Copy(normed.GetElementsAsFloat(hiddenSize), hOut, Math.Min(hOut.Length, hiddenSize));
                string head = HasWeight(LayerName(n, "nextn.shared_head_head.weight")) ? LayerName(n, "nextn.shared_head_head.weight")
                    : HasWeight("output.weight") ? "output.weight" : "token_embd.weight";
                using Tensor logits = LinearForward(normed, head);
                Array.Copy(logits.GetElementsAsFloat(Config.VocabSize), logitsOut, Math.Min(logitsOut.Length, Config.VocabSize));
            }
            finally
            {
                x?.Dispose();
                EnterStage(0);
                _forwardSw.Stop();
            }
        }

        /// <summary>Trace the draft layer: projected input, one decoder layer (the family's block hooks), its head
        /// (last row). The chained row is the head's normed row, or the stream (<see cref="DraftChainsStream"/>).</summary>
        private StepOutputs EmitDraftLayer(GraphStep step, Tensor embedded, Tensor hidden, bool wantLogits, bool top = false,
            bool writeChain = false, string chainEmbedding = null)
        {
            int rows = step.Rows, hiddenSize = Config.HiddenSize, n = Config.NumLayers, width = DraftFeatureWidth;
            var outputs = new StepOutputs { Logits = -1, Final = -1, Hidden = -1 };
            var positions = new int[rows];
            for (int i = 0; i < rows; i++) positions[i] = step.Starts[0] + i + step.Slots[0].RopeDelta;
            step.SetPositions(positions);
            int e = chainEmbedding != null
                ? step.Op(GraphOp.GetRows, step.Weight(chainEmbedding), DraftChainTokenRow(step,
                    step.State(_draftChainToken, GraphFormat.I32, DraftChainTokenSlots)))
                : step.HiddenInput(embedded, hiddenSize, rows);
            int h = chainEmbedding != null ? step.State(_draftChainResidual, GraphFormat.F32, width, 1) : step.HiddenInput(hidden, width, rows);
            int x = EmitDraftInput(step, n, e, h);
            int normed = EmitBlockInput(step, n, x, BlockSite.Mixer, out int mixContext);
            x = EmitBlockOutput(step, n, x, BlockSite.Mixer, mixContext, EmitAttention(step, n, normed));
            // A catch-up only needs the layer's K/V rows (written as effects): the graph holds what
            // feeds an output or an effect, so its attention output and FFN are never computed.
            if (!wantLogits) return outputs;
            int ffnIn = EmitBlockInput(step, n, x, BlockSite.Ffn, out int ffnContext);
            x = EmitBlockOutput(step, n, x, BlockSite.Ffn, ffnContext, EmitFeedForward(step, n, ffnIn, ffnContext));
            int streamWidth = DraftChainsStream ? StreamWidth : hiddenSize;
            int last = rows == 1 ? x : EmitLastRows(step, x, streamWidth);
            int head = EmitDraftHead(step, n, last, 1);
            string headWeight = DraftHeadWeight;
            int residual = DraftChainsStream ? last : head;
            if (writeChain)
            {
                int carry = step.OverwrittenState(_draftChainResidual, GraphFormat.F32, width, 1);
                step.Effect(step.Op(GraphOp.Cpy, residual, carry));
                outputs.Final = carry;
            }
            else outputs.Final = step.Output(residual, width);
            int vocab = ScoredDraftVocabulary;
            int logits = vocab < Config.VocabSize ? step.MatMulRows(headWeight, 0, vocab, head, alone: true) : step.MatMul(headWeight, head);
            if (!top)
            {
                outputs.Logits = step.Output(logits, vocab);
                return outputs;
            }
            // A chain step's ten largest logits, as ids (a tie to the lower id) and values: what its confidence is made of.
            int ids = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, stackalloc[] { logits }, stackalloc long[] { DraftTopK }));
            if (writeChain)
            {
                int token = step.State(_draftChainToken, GraphFormat.I32, DraftChainTokenSlots);
                step.Effect(step.Op(GraphOp.Cpy, DraftChainTokenRow(step, ids), DraftChainTokenRow(step, token)));
                outputs.DraftChainToken = token;
            }
            outputs.Logits = step.Output(ids, DraftTopK);
            outputs.Hidden = step.Output(step.Op(GraphOp.GetRows, step.Reshape(logits, 1, vocab), ids), DraftTopK);
            return outputs;
        }

        /// <summary>The largest logits a draft chain's step reads back (the speculator's confidence is a softmax over ten).</summary>
        private const int DraftTopK = 10;

        /// <summary>The draft layer's input: the next tokens' embedding and the trunk's rows, each RMS-normed
        /// (<c>nextn.enorm</c>, <c>nextn.hnorm</c>), concatenated and projected (<c>nextn.eh_proj</c>).</summary>
        protected virtual int EmitDraftInput(GraphStep step, int layer, int embedded, int hidden)
        {
            int e = step.RmsNorm(embedded, LayerName(layer, "nextn.enorm.weight"));
            int h = step.RmsNorm(hidden, LayerName(layer, "nextn.hnorm.weight"));
            return step.MatMul(LayerName(layer, "nextn.eh_proj.weight"), step.Op(GraphOp.Concat, stackalloc[] { e, h }, stackalloc long[] { 0 }));
        }

        /// <summary>The draft head's normed rows [hidden, <paramref name="rows"/>] from the layer's last row of each sequence
        /// (<paramref name="last"/>: those rows, one a sequence).</summary>
        protected virtual int EmitDraftHead(GraphStep step, int layer, int last, int rows)
        {
            string headNorm = HasWeight(LayerName(layer, "nextn.shared_head_norm.weight"))
                ? LayerName(layer, "nextn.shared_head_norm.weight") : "output_norm.weight";
            return step.RmsNorm(last, headNorm);
        }

        /// <summary>The draft layer ships its own token embedding (<see cref="DraftEmbedding"/> reads it).</summary>
        private bool DraftOwnEmbedding
            => _quantWeights.TryGetValue(LayerName(Config.NumLayers, "nextn.embed_tokens.weight"), out QuantizedWeight q) && q.HasHostData;

        /// <summary>The draft layer's own token embedding when it ships one, else the trunk's.</summary>
        private Tensor DraftEmbedding(int[] tokens)
        {
            string own = LayerName(Config.NumLayers, "nextn.embed_tokens.weight");
            if (_quantWeights.TryGetValue(own, out QuantizedWeight q) && q.HasHostData)
            {
                var result = new Tensor(_allocator, DType.Float32, tokens.Length, Config.HiddenSize);
                PopulateQuantizedRows(result, q, tokens);
                return result;
            }
            return TrunkEmbeddingOnItsStage(tokens);
        }

        /// <summary>
        /// The trunk's token embedding for a draft layer on another whole-layer stage: gathered on the first stage, whose device
        /// holds the table (its file upload), and the rows handed to the draft's stage. Gathered on the draft's own device, the
        /// whole table went there from the model's mapping (GLM-5.3 Flash --layer-split 4 --spec: token_embd, 642 MiB of model
        /// pages in the process and as much of the last device's memory, from the first drafted prompt). The rows are the same.
        /// </summary>
        private unsafe Tensor TrunkEmbeddingOnItsStage(int[] tokens)
        {
            int stage = _activeStage;
            // (One token's row is read on the host wherever the step runs.)
            if (!IsGgmlBackend || _mesh == null || _mesh.IsSingleDevice || stage == 0 || tokens.Length == 1) return Embedding(tokens);
            IAllocator draftAllocator = _allocator;
            Tensor rows;
            EnterStage(0);
            try
            {
                rows = Embedding(tokens);
            }
            finally
            {
                EnterStage(stage);
                _allocator = draftAllocator;
            }
            if (ReferenceEquals(rows.Storage.Allocator, draftAllocator)) return rows;
            using (rows)
            {
                var moved = new Tensor(draftAllocator, DType.Float32, rows.Sizes);
                long bytes = rows.ElementCount() * sizeof(float);
                Buffer.MemoryCopy(GetFloatPtrForRead(rows), GetFloatPtrForOverwrite(moved), bytes, bytes);
                HostWritten(moved);
                return moved;
            }
        }

        // ---- IDraftHead: the per-token head (DFlash blocks are in Speculative.cs)

        public void DraftStep(int token, float[] hPrev, int pos, float[] logitsOut, float[] hOut)
        {
            if (HasDFlash) throw new NotSupportedException("A DFlash drafter proposes whole blocks; use DraftBlock.");
            if (FamilyTokenDrafter is { } family)
            {
                SettlePendingVerify();
                _forwardSw.Start();
                try { family.Step(token, hPrev, logitsOut, hOut); }
                finally { _forwardSw.Stop(); }
                return;
            }
            if (!HasDraftLayer) throw new InvalidOperationException($"{Config.Architecture} has no NextN/MTP draft layer.");
            if (RunDraftLayerWithRoom(new[] { token }, hPrev, pos, logitsOut, hOut) == DraftLayerRun.NoRoom)
                throw new TensorSharp.Runtime.Speculative.DraftHeadUnavailableException($"{Config.Architecture}: no device memory for the draft layer's step.");
        }

        /// <summary>
        /// The draft window in one call (<see cref="IDraftHead.DraftChain"/>) on executors that return integer outputs: each
        /// step reads back its ten largest logits as ids and values (80 bytes) where a step had read back the scored
        /// vocabulary's logits (593 KB of Qwen3.8's) for the speculator to scan on the host; the confidence is then the
        /// speculator's own (<see cref="TensorSharp.Runtime.Speculative.DraftHeadSpeculator.TopConfidence"/> over the same
        /// ten values), and the chain stops after the first step below <paramref name="stopBelow"/> as the per-step loop did.
        /// </summary>
        public bool SupportsDraftChain => HasDraftLayer && !HasDFlash && !_rankGraphs && GraphUnsupportedReason() == null
            && (GraphExecutor?.Capabilities.DeviceDraftTopK == true || DraftChainForTests);

        /// <summary>Tests run draft chains on the managed CPU, whose executor reads a top-k's ids back as their values but does
        /// not advertise device draft top-k (its top-k scans each row on the host).</summary>
        internal bool DraftChainForTests { get; set; }

        protected virtual bool DeviceDraftChainEnabled => false;

        private Tensor _draftChainToken, _draftChainResidual;
        private int DraftChainTokenSlots => (int)_draftChainToken.Sizes[0];

        internal int DeviceDraftChainSteps { get; private set; }

        private static int DraftChainTokenRow(GraphStep step, int source) => step.View2(source, 1, 1, sizeof(int), 0);

        private string DeviceDraftChainEmbedding(int startPos, int rows, int maxTokens)
        {
            if (!DeviceDraftChainEnabled || !_mesh.IsSingleDevice || LayerSplitGroup != null || LayerPlacement != null || StepAdapter != null
                || maxTokens < 2 || rows < 1 || (long)startPos + rows + maxTokens - 1 > _cacheCapacity
                || AnyExpertLayerOffloaded()) return null;

            string name = DraftOwnEmbedding ? LayerName(Config.NumLayers, "nextn.embed_tokens.weight") : "token_embd.weight";
            if (!_quantWeights.TryGetValue(name, out QuantizedWeight weight) || !weight.HasHostData || weight.DevicePreloadTooLarge
                || weight.HasBonsaiEmbeddingInverse || weight.Ne0 != Config.HiddenSize || weight.Ne1 < ScoredDraftVocabulary)
                return null;

            int stateBytes = GraphExecutor.DraftChainStateMinimumBytes(weight.GgmlType, weight.Ne0);
            if (stateBytes == 0) return null;

            _draftChainResidual ??= new Tensor(_allocator, DType.Float32, DraftFeatureWidth);
            _draftChainToken ??= new Tensor(_allocator, DType.Int32, (stateBytes + sizeof(int) - 1) / sizeof(int));
            return name;
        }

        private float[] ReadDeviceDraftChainResidual()
        {
            SyncStateTensor(_draftChainResidual);
            return _draftChainResidual.GetElementsAsFloat(DraftFeatureWidth);
        }

        private void ReleaseDraftChainState()
        {
            foreach (Tensor state in new[] { _draftChainResidual, _draftChainToken })
            {
                if (state == null) continue;
                InvalidateTensorDeviceCache(state);
                state.Dispose();
            }
            _draftChainResidual = _draftChainToken = null;
        }

        public int DraftChain(int[] tokens, float[] hRows, int startPos, int maxTokens, int[] draftOut, float[] probOut, float stopBelow = 0f)
        {
            if (!SupportsDraftChain) throw new InvalidOperationException($"{Config.Architecture} cannot run a draft chain.");
            int width = DraftFeatureWidth, steps = 0, pos = startPos;
            var top = new float[2 * DraftTopK];
            float[] hIn = hRows, hOut = null;
            int[] stepTokens = tokens, nextToken = null;
            string chainEmbedding = DeviceDraftChainEmbedding(startPos, tokens.Length, maxTokens);
            bool readChain = false;
            while (steps < maxTokens)
            {
                if (chainEmbedding == null) hOut ??= new float[width];
                DraftLayerRun run = RunDraftLayerWithRoom(stepTokens, hIn, pos, null, hOut, top, writeChain: chainEmbedding != null,
                    chainEmbedding: readChain ? chainEmbedding : null);
                if (run == DraftLayerRun.NoRoom) break;   // the drafts so far stand; the step verifies those
                if (chainEmbedding != null && run != DraftLayerRun.Resident)
                {
                    // A rejected graph performed no writes. A completed graph backed by host state has already saved its row.
                    if (run == DraftLayerRun.Declined)
                    {
                        if (readChain) hIn = ReadDeviceDraftChainResidual();
                        hOut = new float[width];
                        if (RunDraftLayerWithRoom(stepTokens, hIn, pos, null, hOut, top) == DraftLayerRun.NoRoom) break;
                    }
                    else hOut = ReadDeviceDraftChainResidual();
                    chainEmbedding = null;
                }
                int id = (int)top[0];
                float prob = TensorSharp.Runtime.Speculative.DraftHeadSpeculator.TopConfidence(top.AsSpan(DraftTopK, DraftTopK));
                draftOut[steps] = id;
                probOut[steps] = prob;
                steps++;
                if (prob < stopBelow) break;
                pos += stepTokens.Length;
                stepTokens = nextToken ??= new int[1];
                stepTokens[0] = id;
                readChain = run == DraftLayerRun.Resident;
                float[] next = ReferenceEquals(hIn, hRows) ? null : hIn;
                hIn = hOut;
                hOut = next;
            }
            return steps;
        }

        // ---- several requests' chains in one pass (IBatchedSpeculativeTarget.TryDraftChainBatch)

        /// <summary>The replay shape of a batched chain's steps: one kept step a width, as a single chain keeps its own.</summary>
        private const string DraftLanesShape = DraftShapePrefix + "lanes";

        /// <summary>Batched draft chains served (tests check the step used them).</summary>
        internal int BatchedDraftChains { get; private set; }

        /// <summary>Tests draft every request on its own, as the scheduler did before batched chains.</summary>
        internal bool BatchedDraftChainDisabledForTests { get; set; }

        /// <summary>Each lane's last real row in the batched chain step being run; a kept step refills its row selector from it.</summary>
        private int[] _draftLaneLast;

        /// <summary>
        /// The draft chains of several requests run as one draft-layer forward a step over their slots, every lane's ten
        /// largest logits read back once a step. Drafted one request at a time, four Qwen3.8 Flash Next MTP conversations on an
        /// A40 (2-row verify windows, one draft each) spent 6.3 ms of a 43.4 ms step in four draft runs and their readbacks,
        /// against ~4.5 ms in the direct engine. Wherever one request's chain runs (<see cref="SupportsDraftChain"/>).
        /// </summary>
        public bool SupportsBatchedDraftChain => SupportsDraftChain && !BatchedDraftChainDisabledForTests;

        /// <summary>A request joins a batched chain with its own slot (its draft layer's rows live there).</summary>
        public bool CanBatchDraftChain(string requestId)
        {
            if (!SupportsBatchedDraftChain || string.IsNullOrEmpty(requestId)) return false;
            if (string.Equals(_activeKey, requestId, StringComparison.Ordinal)) return _cacheK != null;
            return _slots != null && _slots.TryGetValue(requestId, out Slot slot) && slot.K != null;
        }

        /// <summary>
        /// <see cref="DraftChain"/> for several requests in one pass (<see cref="IBatchedSpeculativeTarget.TryDraftChainBatch"/>):
        /// the first step runs every lane's folded rows and anchor, each lane padded to the widest (so the lanes keep one row
        /// count and the step replays, and records, as the previous one advanced); later steps one row of each lane still
        /// drafting. A lane's results are its single chain's: its rows attend only its own slot above its own floor (its
        /// layer restarted after a gap: a reused prefix, a prompt run beside others' or plain steps, which in concurrent
        /// serving is most lanes), its head reads its last real row, and the rows padding writes past its anchor are written
        /// again (by its chain, or the next fold over the verified rows) before any row reads them. A step with a floored lane
        /// runs unrecorded, as a single floored chain's steps do. Declines (false) unless every lane has its own slot,
        /// settled, and room for the padded rows, and when a step finds no device memory for its compute buffer.
        /// </summary>
        public bool TryDraftChainBatch(IReadOnlyList<string> requestIds, int[][] tokens, float[][] hRows, int[] starts, int[] maxTokens,
            float[] stopBelow, int[][] draftOut, float[][] probOut, int[] stepsOut)
        {
            int lanes = requestIds.Count, width = DraftFeatureWidth, widest = 0;
            if (lanes < 1 || !SupportsBatchedDraftChain || _slots == null) return false;
            for (int s = 0; s < lanes; s++)
            {
                int rows = tokens[s].Length;
                if (rows < 1 || hRows[s] == null || hRows[s].LongLength < (long)rows * width)
                    throw new ArgumentException($"Lane {s}: {rows} draft rows need {(long)rows * width} hidden floats.", nameof(hRows));
                if (maxTokens[s] < 1 || draftOut[s].Length < maxTokens[s] || probOut[s].Length < maxTokens[s])
                    throw new ArgumentException($"Lane {s} cannot draft {maxTokens[s]} tokens into its outputs.", nameof(maxTokens));
                widest = Math.Max(widest, rows);
            }
            RestorePrimaryCache();
            var slots = new Slot[lanes];
            var reach = new int[lanes];
            for (int s = 0; s < lanes; s++)
            {
                if (!_slots.TryGetValue(requestIds[s], out slots[s]) || slots[s].K == null || slots[s].VerifyRows != 0)
                    return false;
                for (int o = 0; o < s; o++)
                    if (ReferenceEquals(slots[o], slots[s])) return false;
                // The padded first step's rows, and the chain's: its anchor (the lane's last row), then a row a draft.
                long end = (long)starts[s] + Math.Max(widest, tokens[s].Length - 1 + maxTokens[s]);
                if (end > _maxContextLength) return false;
                reach[s] = (int)end;
            }
            for (int s = 0; s < lanes; s++)
            {
                EnsureSlotCapacity(slots[s], reach[s], wanted: WantedCells(requestIds[s], reach[s]));
                slots[s].DraftFollowed = -1;   // the layer's rows from here on are the speculator's, as a single chain's
            }

            int[] floors = Array.Exists(slots, slot => slot.DraftStart > 0) ? Array.ConvertAll(slots, slot => slot.DraftStart) : null;
            Array.Clear(stepsOut, 0, lanes);
            var running = new List<int>(lanes);
            for (int s = 0; s < lanes; s++) running.Add(s);
            var position = (int[])starts.Clone();
            var chainToken = new int[lanes];
            var chainRow = new float[lanes][];
            bool first = true;
            while (running.Count > 0)
            {
                int m = running.Count, count = first ? widest : 1;
                var flatTokens = new int[m * count];
                var flatRows = new float[(long)m * count * width];
                var laneSlots = new Slot[m];
                var laneFirst = new int[m];
                var laneCounts = new int[m];
                var laneStarts = new int[m];
                var laneLast = new int[m];
                int[] laneFloors = floors == null ? null : new int[m];
                for (int j = 0; j < m; j++)
                {
                    int s = running[j], real = first ? tokens[s].Length : 1, at = j * count;
                    laneSlots[j] = slots[s];
                    laneFirst[j] = at;
                    laneCounts[j] = count;
                    laneStarts[j] = position[s];
                    laneLast[j] = at + real - 1;
                    if (laneFloors != null) laneFloors[j] = floors[s];
                    if (first)
                    {
                        Array.Copy(tokens[s], 0, flatTokens, at, real);
                        Array.Copy(hRows[s], 0, flatRows, (long)at * width, (long)real * width);
                    }
                    else
                    {
                        flatTokens[at] = chainToken[s];
                        Array.Copy(chainRow[s], 0, flatRows, (long)at * width, width);
                    }
                    for (int r = real; r < count; r++)
                    {
                        flatTokens[at + r] = flatTokens[at + real - 1];
                        Array.Copy(flatRows, (long)(at + real - 1) * width, flatRows, (long)(at + r) * width, width);
                    }
                }
                if (laneFloors != null && Array.TrueForAll(laneFloors, f => f == 0)) laneFloors = null;
                float[] ids, top, final;
                try
                {
                    if (!RunDraftLanes(flatTokens, flatRows, laneSlots, laneFirst, laneCounts, laneStarts, laneLast, laneFloors,
                            out ids, out top, out final))
                    {
                        if (first) return false;   // nothing ran
                        break;                     // the lanes keep the steps they drafted
                    }
                }
                catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex))
                {
                    // The lanes' rows want more compute memory than one lane's: each drafts on its own instead, from the
                    // stash its speculator still holds (what this pass wrote is past each lane's anchor or its own fold).
                    FreeGraphMemory();
                    return false;
                }
                var next = new List<int>(m);
                for (int j = 0; j < m; j++)
                {
                    int s = running[j], k = stepsOut[s];
                    float prob = TensorSharp.Runtime.Speculative.DraftHeadSpeculator.TopConfidence(top.AsSpan(j * DraftTopK, DraftTopK));
                    draftOut[s][k] = (int)ids[j * DraftTopK];
                    probOut[s][k] = prob;
                    stepsOut[s] = ++k;
                    if (prob < stopBelow[s] || k >= maxTokens[s]) continue;
                    chainToken[s] = draftOut[s][k - 1];
                    chainRow[s] ??= new float[width];
                    Array.Copy(final, (long)j * width, chainRow[s], 0, width);
                    position[s] += first ? tokens[s].Length : 1;
                    next.Add(s);
                }
                running = next;
                first = false;
            }
            BatchedDraftChains++;
            return true;
        }

        /// <summary>One draft-layer forward over <paramref name="slots"/> (lane j's rows from <paramref name="first"/>[j], attending
        /// its slot from <paramref name="floors"/>[j]; null: none floored): each lane's ten largest logits as ids and values from
        /// its row <paramref name="last"/>[j], and the row it chains. False when the lowering met a case it does not express
        /// (nothing ran).</summary>
        private bool RunDraftLanes(int[] tokens, float[] rows, Slot[] slots, int[] first, int[] counts, int[] starts, int[] last,
            int[] floors, out float[] ids, out float[] top, out float[] chained)
        {
            ids = top = chained = null;
            int lanes = slots.Length, n = tokens.Length, width = DraftFeatureWidth;
            CachedGraph graph = null;
            bool owned = false;
            Tensor embedded = null, hidden = null;
            _forwardSw.Start();
            try
            {
                EnterStage(StageOfLayer(Config.NumLayers));
                embedded = DraftEmbedding(tokens);
                hidden = CreateFloatTensor(rows, n, width);
                _draftLaneLast = last;
                graph = RunTraced(n, slots, first, counts, starts, replayable: counts[0] <= SmallChunkRows, snapshots: false, attentionFloor: 0,
                    step => EmitDraftLanes(step, embedded, hidden), out StepOutputs outputs, out owned,
                    shape: DraftLanesShape, advanceInputs: new[] { embedded, hidden }, attentionFloors: floors);
                if (graph == null) return false;
                ids = graph.Outputs[outputs.Logits][..(lanes * DraftTopK)];
                top = graph.Outputs[outputs.Hidden][..(lanes * DraftTopK)];
                chained = graph.Outputs[outputs.Final][..(lanes * width)];
                return true;
            }
            finally
            {
                if (owned) graph?.Dispose();
                embedded?.Dispose();
                hidden?.Dispose();
                EnterStage(0);
                _forwardSw.Stop();
            }
        }

        /// <summary>Trace a batched chain step: the draft layer over every lane's rows (each lane's attention on its own slot),
        /// then the head over each lane's last real row (<see cref="_draftLaneLast"/>), its ten largest logits as ids and
        /// values, and the row it chains (as <see cref="EmitDraftLayer"/> traces one lane's top step).</summary>
        private StepOutputs EmitDraftLanes(GraphStep step, Tensor embedded, Tensor hidden)
        {
            int rows = step.Rows, lanes = step.Sequences, hiddenSize = Config.HiddenSize, n = Config.NumLayers, width = DraftFeatureWidth;
            var outputs = new StepOutputs { Logits = -1, Final = -1, Hidden = -1 };
            var positions = new int[rows];
            for (int s = 0; s < lanes; s++)
                for (int i = 0; i < step.Counts[s]; i++) positions[step.First[s] + i] = step.Starts[s] + i + step.Slots[s].RopeDelta;
            step.SetPositions(positions);
            int x = EmitDraftInput(step, n, step.HiddenInput(embedded, hiddenSize, rows), step.HiddenInput(hidden, width, rows));
            int normed = EmitBlockInput(step, n, x, BlockSite.Mixer, out int mixContext);
            x = EmitBlockOutput(step, n, x, BlockSite.Mixer, mixContext, EmitAttention(step, n, normed));
            int ffnIn = EmitBlockInput(step, n, x, BlockSite.Ffn, out int ffnContext);
            x = EmitBlockOutput(step, n, x, BlockSite.Ffn, ffnContext, EmitFeedForward(step, n, ffnIn, ffnContext));
            // Each lane's last real row (a lane padded to the step's width has rows past it); a step run again as the kept one
            // advanced takes this run's rows.
            var selected = (int[])_draftLaneLast.Clone();
            int at = step.InputI32(selected, lanes);
            step.RefillOnAdvance(at, () =>
            {
                Array.Copy(_draftLaneLast, selected, lanes);
                return true;
            });
            int last = step.Op(GraphOp.GetRows, x, at);
            int head = EmitDraftHead(step, n, last, lanes);
            outputs.Final = step.Output(DraftChainsStream ? last : head, (long)width * lanes);
            int vocab = ScoredDraftVocabulary;
            string headWeight = DraftHeadWeight;
            int logits = vocab < Config.VocabSize ? step.MatMulRows(headWeight, 0, vocab, head, alone: true) : step.MatMul(headWeight, head);
            // Each lane's ten largest logits, as ids (a tie to the lower id) [10, lanes] and values.
            int ids = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, stackalloc[] { logits }, stackalloc long[] { DraftTopK }));
            outputs.Logits = step.Output(ids, (long)DraftTopK * lanes);
            outputs.Hidden = step.Output(step.Op(GraphOp.GetRows, step.Reshape(logits, 1, vocab, lanes), ids), (long)DraftTopK * lanes);
            return outputs;
        }

        /// <summary>The draft head's own output weight, else the trunk's head (tied to the embedding without one).</summary>
        private string DraftHeadWeight => HasWeight(LayerName(Config.NumLayers, "nextn.shared_head_head.weight"))
            ? LayerName(Config.NumLayers, "nextn.shared_head_head.weight") : HasWeight("output.weight") ? "output.weight" : "token_embd.weight";

        /// <summary>A draft step folds into the catch-up over the accepted rows (one graph).</summary>
        public bool SupportsFusedCatchUpStep => HasDraftLayer && !HasDFlash;

        public void DraftCatchUpAndStep(int[] tokens, float[] hRows, int startPos, float[] logitsOut, float[] hOut)
        {
            if (!SupportsFusedCatchUpStep) throw new InvalidOperationException($"{Config.Architecture} has no NextN/MTP draft layer to fold.");
            if (RunDraftLayerWithRoom(tokens, hRows, startPos, logitsOut, hOut) == DraftLayerRun.NoRoom)
                throw new TensorSharp.Runtime.Speculative.DraftHeadUnavailableException($"{Config.Architecture}: no device memory for the draft layer's step.");
        }

        /// <summary>After plain steps (no trunk rows to replay) the draft layer resumes on a fresh suffix.</summary>
        public bool DraftHeadResumesAfterGap => (HasDraftLayer && !HasDFlash) || FamilyTokenDrafter != null;

        // ---- the draft layer following the trunk's own forwards

        /// <summary>
        /// The trunk's own steps hand the draft layer their rows (<see cref="EmitDraftFollow"/>): a speculating request's
        /// prompt, read on the plain path, and the step that captures the carry after it leave the layer's K/V for every
        /// row, so the drafts read the prompt. Before, the layer restarted after the prompt and the first window drafted
        /// with no context at all (the direct engines' MTP block followed the forward on its device the same way). Graphs on
        /// this process: a whole graph takes the layer along in its own program (<see cref="EmitDraftFollow"/>); a per-rank
        /// (tensor-parallel) step, none of whose ranks the draft layer belongs to, hands it the step's final rows once the
        /// ranks ran (<see cref="FollowDraftAfterRankedStep"/>). A multi-node step leaves the gap restart.
        /// </summary>
        private bool DraftLayerSelfCatchUp => HasDraftLayer && !HasDFlash && !IsMultiNodePipeline && GraphUnsupportedReason() == null;

        /// <summary>The trunk keeps its drafter in step with the rows it forwards: the MTP draft layer
        /// (<see cref="DraftLayerSelfCatchUp"/>) or a DFlash drafter's ring (<see cref="DFlashSelfCatchUp"/>).</summary>
        public bool DraftSelfCatchUp => DraftLayerSelfCatchUp || DFlashSelfCatchUp;

        /// <summary>The drafts condition on the prompt's rows (<see cref="DraftSelfCatchUp"/> brings them).</summary>
        public bool DraftHeadConditionsOnPrompt => DraftSelfCatchUp;

        public void FollowPlainPrompt(string requestId) => FollowPlainPrompt(requestId, -1);

        /// <summary>The prompt's end lets a DFlash ring take only the rows it holds when the prompt ends.</summary>
        public void FollowPlainPrompt(string requestId, int promptEnd)
        {
            _promptsFollowed = true;
            if (requestId == null)
            {
                _followPlainPrompt = true;
                _followPlainPromptEnd = promptEnd;
            }
            else (_followPromptRequests ??= new Dictionary<string, (int, bool)>(StringComparer.Ordinal))[requestId] = (promptEnd, false);
        }

        /// <summary>
        /// A prompt chunk of a request that does not speculate: where the trunk's steps write a DFlash ring
        /// (<see cref="DFlashSelfCatchUp"/>), the chunk's rows the ring holds at the prompt's end go into the request's ring,
        /// one no running request holds (a request that speculates keeps its own), so a later turn that reuses this prompt's
        /// cache continues on its context (ModelBase.ContinueDFlashRing). The ring takes a prompt's last ring-length rows
        /// whatever the prompt's length: the encoder and the draft layers' K/V projections over them, beside the trunk's
        /// forward. The MTP draft layer, whose context is every row of the prompt in the request's own slot, is not
        /// fed so (a layer of the trunk's over the whole prompt).
        /// </summary>
        public void FollowUnspeculatedPrompt(string requestId, int promptEnd)
        {
            if (requestId == null || !DFlashSelfCatchUp) return;
            _followPromptRequests ??= new Dictionary<string, (int, bool)>(StringComparer.Ordinal);
            // A request registered to speculate for this chunk keeps that registration.
            if (_followPromptRequests.TryGetValue(requestId, out var registered) && !registered.Aside) return;
            _followPromptRequests[requestId] = (promptEnd, true);
            _promptsFollowed = true;
        }

        /// <summary>A prompt was followed since load (the engine speculates, or feeds a DFlash ring): lone prompts keep the
        /// scheduler's steps, which a followed prompt's do not pipeline (StandardDecoderModel.PipelinedSoloStep).</summary>
        private bool _promptsFollowed;

        /// <summary>Each request's registered prompt end (<see cref="FollowPlainPrompt(string, int)"/>; -1 unknown), the
        /// registrations taken, or <see cref="DFlashNoFollow"/> for a request that registered none; null when none did.
        /// <paramref name="aside"/> marks the requests that registered without speculating
        /// (<see cref="FollowUnspeculatedPrompt"/>), null when none did.</summary>
        private int[] TakeFollowedPrompts(IReadOnlyList<string> requestIds, out bool[] aside)
        {
            aside = null;
            if (_followPromptRequests == null || _followPromptRequests.Count == 0) return null;
            int[] ends = null;
            for (int s = 0; s < requestIds.Count; s++)
            {
                if (!_followPromptRequests.Remove(requestIds[s], out var registered)) continue;
                if (ends == null)
                {
                    ends = new int[requestIds.Count];
                    Array.Fill(ends, DFlashNoFollow);
                }
                ends[s] = registered.End;
                if (registered.Aside) (aside ??= new bool[requestIds.Count])[s] = true;
            }
            return ends;
        }

        /// <summary>Put back registrations <see cref="TakeFollowedPrompts"/> took for a step that did not run.</summary>
        private void RestoreFollowedPrompts(IReadOnlyList<string> requestIds, int[] promptEnds, bool[] aside)
        {
            if (promptEnds == null) return;
            for (int s = 0; s < requestIds.Count; s++)
            {
                if (promptEnds[s] == DFlashNoFollow) continue;
                if (aside != null && aside[s]) FollowUnspeculatedPrompt(requestIds[s], promptEnds[s]);
                else FollowPlainPrompt(requestIds[s], promptEnds[s]);
            }
        }

        /// <summary>How a step of the active cache takes the draft layer along (<see cref="EmitDraftFollow"/>).</summary>
        private enum DraftFollow { None, FromStart, FromCarry }

        private bool _followPlainPrompt;   // the primary cache's next plain prompt chunk is a speculating request's
        private int _followPlainPromptEnd = -1;   // that prompt's end (-1: unknown)
        // Per-request slots whose next prompt chunk is followed: its prompt's end, and whether the request does not speculate.
        private Dictionary<string, (int End, bool Aside)> _followPromptRequests;
        private int _draftFollowed = -1;   // the active cache's Slot.DraftFollowed
        private Tensor _draftCarry;        // the active cache's Slot.DraftCarry

        /// <summary>
        /// Whether a step of the active cache over rows from <paramref name="start"/> can hand the draft layer its rows:
        /// from position 0 (zeros before the first row), or right behind the rows it handed it last, nothing rewound
        /// below them since (the carry then holds the row before <paramref name="start"/>). A position table (multi-axis
        /// rotary) is not the layer's positions.
        /// </summary>
        private DraftFollow PlanDraftFollow(Slot slot, int start, int[] positionTable)
        {
            if (positionTable != null || !DraftLayerSelfCatchUp) return DraftFollow.None;
            if (start == 0) return DraftFollow.FromStart;
            return slot.DraftFollowed == start && start > slot.DraftStart && slot.DraftCarry != null ? DraftFollow.FromCarry : DraftFollow.None;
        }

        /// <summary>Whether the draft layer reads the rows that media put over the tokens they stand for, as the trunk does (an MTP
        /// head trained on the merged embeddings), rather than the embedding of those tokens. For a layer that shares the
        /// trunk's embedding.</summary>
        protected virtual bool DraftReadsMediaRows => false;

        /// <summary>The carry a followed step writes (allocated on the draft layer's stage), and the followed rows' draft
        /// embedding when the step's input rows are not it (media rows of a layer that does not read them, the layer's own
        /// embedding, a later stage's step): null reads the step's input rows.</summary>
        /// <param name="embeddedRows">The step's embedded rows, its media rows in them (null: none here).</param>
        private float[] PrepareDraftFollow(Slot slot, int[] tokens, bool media, Tensor embeddedRows = null)
        {
            if (slot.DraftCarry == null)
            {
                EnterStage(StageOfLayer(Config.NumLayers));
                try { slot.DraftCarry = new Tensor(_allocator, DType.Float32, DraftFeatureWidth); }
                finally { EnterStage(0); }
            }
            // (A per-rank step's draft layer runs after the ranks, on the rows' draft embedding: FollowDraftAfterRankedStep.)
            bool readsMedia = media && embeddedRows != null && DraftReadsMediaRows && !DraftOwnEmbedding;
            if (_mesh.Stages == 1 && (!media || readsMedia) && !DraftOwnEmbedding && !_rankGraphs) return null;
            if (readsMedia) return embeddedRows.GetElementsAsFloat(tokens.Length * Config.HiddenSize);
            using Tensor embedded = DraftEmbedding(tokens);
            return embedded.GetElementsAsFloat(tokens.Length * Config.HiddenSize);
        }

        /// <summary>A followed step of <paramref name="rows"/> from <paramref name="start"/> ran on <paramref name="slot"/>.</summary>
        private static void NoteDraftFollowed(Slot slot, int start, int rows)
        {
            if (start == 0) slot.DraftStart = 0;
            slot.DraftFollowed = checked(start + rows);
        }

        /// <summary>The active cache's follow fields from its snapshot (a step of the active cache ran on it).</summary>
        private void LoadDraftFollow(Slot snapshot)
        {
            _draftCarry = snapshot.DraftCarry;
            _draftFollowed = snapshot.DraftFollowed;
            _draftStart = snapshot.DraftStart;
        }

        /// <summary>
        /// The draft layer over a step's rows as the trunk finishes them (one sequence): row p joins token p's embedding
        /// with the trunk's feature row p - 1 (the slot's carry for the step's first row, zeros at position 0), as the
        /// speculator's catch-up pairs them, and writes the layer's K/V (its attention output and FFN feed nothing, so
        /// the graph drops them). The step's last feature row becomes the carry.
        /// </summary>
        private void EmitDraftFollow(GraphStep step, int features, int embedded, GraphRequest request)
        {
            if (step.Sequences != 1) throw new InvalidOperationException("The draft layer follows one sequence's rows.");
            int n = Config.NumLayers, rows = step.Rows, width = DraftFeatureWidth;
            const long f = sizeof(float);
            int e = request.DraftRows != null ? step.InputF32(request.DraftRows, Config.HiddenSize, rows)
                : embedded >= 0 ? embedded : throw new InvalidOperationException("A followed step needs its rows' draft embedding.");
            int carry = step.State(step.Slots[0].DraftCarry, GraphFormat.F32, width, 1);
            int before = request.FollowDraft == DraftFollow.FromStart ? step.ConstantInputF32(new float[width], width, 1) : carry;
            // [the row before | the step's rows]: the first rows feed the layer, the last is the next carry (read from the
            // joined rows, so it is written after the join read the old carry).
            int joined = step.Op(GraphOp.Concat, stackalloc[] { before, features }, stackalloc long[] { 1 });
            int previous = step.View2(joined, width, rows, width * f, 0);
            step.Effect(step.Op(GraphOp.Cpy, step.View2(joined, width, 1, width * f, rows * width * f), carry));
            int x = EmitDraftInput(step, n, e, previous);
            EmitAttention(step, n, EmitBlockInput(step, n, x, BlockSite.Mixer, out _));
        }

        /// <summary>
        /// A followed step of per-rank graphs (<see cref="DraftLayerSelfCatchUp"/>): the draft layer, which no rank holds a share of
        /// (it runs as a step of no rank, as its drafts do), takes the step's rows once the ranks ran, as a whole graph's
        /// <see cref="EmitDraftFollow"/> takes them in its program: row p joins token p's draft embedding
        /// (<paramref name="embeddedRows"/>, <see cref="PrepareDraftFollow"/>) with the trunk's feature row p - 1 of
        /// <paramref name="final"/> (the slot's carry for the first row, zeros at position 0), the layer writes its K/V (its
        /// output feeds nothing), and the last feature row becomes the carry.
        /// </summary>
        private void FollowDraftAfterRankedStep(Slot slot, float[] embeddedRows, int start, int rows, DraftFollow follow, float[] final)
        {
            int width = DraftFeatureWidth, hiddenSize = Config.HiddenSize;
            if (embeddedRows == null || embeddedRows.LongLength < (long)rows * hiddenSize || final == null || final.LongLength < (long)rows * width)
                throw new InvalidOperationException($"{Config.Architecture}: a followed per-rank step returned no rows for the draft layer.");
            var features = new float[(long)rows * width];
            if (follow == DraftFollow.FromCarry)
                Array.Copy(slot.DraftCarry.GetElementsAsFloat(width), features, width);
            Array.Copy(final, 0, features, width, (long)(rows - 1) * width);
            EnterStage(StageOfLayer(Config.NumLayers));
            Tensor embedded = null, hidden = null;
            CachedGraph graph = null;
            bool owned = false;
            _forwardSw.Start();
            try
            {
                embedded = CreateFloatTensor(embeddedRows.AsSpan(0, rows * hiddenSize).ToArray(), rows, hiddenSize);
                hidden = CreateFloatTensor(features, rows, width);
                graph = RunTraced(rows, new[] { slot }, new[] { 0 }, new[] { rows }, new[] { start },
                    replayable: rows <= SmallChunkRows, snapshots: false, attentionFloor: follow == DraftFollow.FromStart ? 0 : slot.DraftStart,
                    step => EmitDraftLayer(step, embedded, hidden, wantLogits: false), out _, out owned,
                    shape: DraftShapePrefix + "rows", advanceInputs: new[] { embedded, hidden });
                if (graph == null)
                    throw new NotSupportedException(SpeculationRefusal ?? $"{Config.Architecture}: the draft layer cannot run as a graph.");
                _cacheDeviceDirty = true;
                slot.DraftCarry.SetElementsAsFloat(final.AsSpan((rows - 1) * width, width).ToArray());
            }
            finally
            {
                if (owned) graph?.Dispose();
                embedded?.Dispose();
                hidden?.Dispose();
                EnterStage(0);
                _forwardSw.Stop();
            }
        }

        private void DraftLayerCatchUp(int[] tokens, float[] hRows, int startPos)
        {
            if (hRows == null)
            {
                // Rows the trunk's own forwards handed the layer as they ran (a followed prompt, the step that captured
                // the carry after it) are no gap: it holds them already.
                int end = checked(startPos + tokens.Length);
                if (_draftFollowed == end && _draftStart <= startPos) return;
                // Warmup, prefix reuse and plain steps carry no features: the draft layer ignores the
                // rows before this point (the trunk keeps its full context).
                _draftStart = end;
                _draftFollowed = -1;
                return;
            }
            RunDraftLayerWithRoom(tokens, hRows, startPos, null, null);   // no room: the layer restarts past these rows
        }
    }
}
