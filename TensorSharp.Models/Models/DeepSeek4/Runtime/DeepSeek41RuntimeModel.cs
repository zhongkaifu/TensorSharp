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
using System.Threading;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4.1 (GGUF <c>deepseek41</c>, the Flash and Flash-1017 checkpoints) on the shared decoder runtime
    /// (docs/design/deepseek-unified.md, stage S3): V4's family (<see cref="DeepSeek4RuntimeModel"/>) with V4.1's differences.
    /// <list type="bullet">
    /// <item><b>Delayed hyper-connection gates</b>: every block derives its gates from the streams entering it but collapses them
    /// with the previous block's pre gate (layer 0's attention block: the streams' mean); the head collapses with the last
    /// feed-forward block's (no <c>output_hc_*</c> mixer).</item>
    /// <item><b>Attention</b> (DeepSeek41RuntimeModel.Attention.cs): no per-head query norm; the raw keys, the compressed rows and
    /// the indexer's queries and keys take the checkpoint's trained cache rounding (<see cref="GraphOp.QuantRound"/>: FP8 raw
    /// rows, MXFP4 indexer rows, NVFP4 compressed rows); compressors of ratio 1 (each row) and 2 (a softmax over each pair),
    /// owned by the KV-source layers and read by every later layer of the same ratio; the lightning indexer's selection made
    /// by the index-source layers and reused by the layers after them; the candidate filter (block maxima, the best
    /// <c>candidate_top_k</c> blocks) masking the later index layers' keys.</item>
    /// <item><b>Engram</b> (DeepSeek41RuntimeModel.Engram.cs): on the layers the GGUF names, n-gram hashes of the sequence's
    /// compressed token ids (its history is sequence state) select table rows, gathered on the device where the table fits and
    /// on the host otherwise, gated into every stream before the block.</item>
    /// <item><b>YOCO bounded replay</b> as the runtime's row replay (<see cref="StandardDecoderModel.RowReplay"/>): from the first
    /// ratio-1 layer on, a prompt call computes its last <c>TS_DSV41_YOCO_KEEP</c> (default 140) positions only.</item>
    /// </list>
    /// Until the switch (stage S10) the descriptor builds the legacy model; tests build this one through
    /// <see cref="DeepSeek41Architecture.CreateRuntimeModel"/>.
    /// </summary>
    internal sealed partial class DeepSeek41RuntimeModel : DeepSeek4RuntimeModel
    {
        private protected override string Family => "DeepSeek V4.1 (shared decoder runtime)";

        /// <summary>Per layer, the layer whose compressed and indexer caches it reads (-1: a raw layer).</summary>
        private readonly int[] _kvSource;

        /// <summary>Per layer, the layer whose sparse selection it reads (-1: a raw layer).</summary>
        private readonly int[] _indexSource;

        private readonly int _candidateSource, _candidateTopK, _candidateBlock;

        /// <summary>The Engram layout and hashing (layers, buckets, token map); also the source of the cache-sharing topology.</summary>
        private readonly Dsv41EngramData _engram;

        /// <summary>Per layer, its index into <see cref="Dsv41EngramData.Layers"/> (-1: no Engram).</summary>
        private readonly int[] _engramOf;

        /// <summary>The Engram tables are gathered on the host (they do not fit the device; the runtime then never binds them).</summary>
        private readonly bool _engramOnHost;

        /// <summary>The YOCO bounded replay (the runtime's row replay): the first replay layer and the positions a call keeps (off
        /// once a DSpark drafter reads a layer at or before the replay layer).</summary>
        private RowReplayPolicy _replay;

        /// <summary>TS_DSV41_YOCO_KEEP was given (a layout that cannot run it is then refused, not turned off).</summary>
        private bool _replayExplicit;

        /// <summary>Tests: the YOCO keep in place of <c>TS_DSV41_YOCO_KEEP</c> (0: exact prefill). Read at construction.</summary>
        internal static readonly AsyncLocal<int?> YocoKeepForTests = new();

        /// <summary>Tests: the Engram tables gathered on the host (true) or on the device (false) whatever their size.</summary>
        internal static readonly AsyncLocal<bool?> EngramOnHostForTests = new();

        /// <summary>YOCO's default keep (DeepInfer's 140, the legacy's): at least the window + 8.</summary>
        internal const int DefaultYocoKeep = 140;

        internal DeepSeek41RuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, string draftModelPath = null)
            : base(ggufPath, backend, "deepseek41", tpDegree, tpGroup, layerSplitDegree)
        {
            int layers = Config.NumLayers;
            Refuse(Enumerable.Range(0, layers).FirstOrDefault(l => _ratios[l] is not (0 or 1 or 2), -1) is var bad and >= 0
                    ? $"compress ratio {_ratios[bad]} on layer {bad} (V4.1 has 0, 1 and 2)"
                : _ratios.Take(layers).Any(r => r != 0) && (_indexerHeads <= 0 || _indexerDim < _ropeDims || _indexerTopK <= 0)
                    ? $"a lightning indexer of {_indexerHeads} heads of {_indexerDim} and top-k {_indexerTopK}"
                : null);

            // The Engram layout and the cache-sharing topology (which layers own compressors and indexers) as the legacy reads it.
            try
            {
                _engram = Dsv41EngramData.Load(_gguf);
            }
            catch (Exception e) when (e is System.IO.InvalidDataException or InvalidOperationException or NotSupportedException)
            {
                Refuse(e.Message);
            }
            _kvSource = new int[layers];
            _indexSource = new int[layers];
            int kv = -1, index = -1;
            for (int l = 0; l < layers; l++)
            {
                if (Array.IndexOf(_engram.KvSourceLayerIds, l) >= 0) kv = l;
                if (Array.IndexOf(_engram.IndexSourceLayerIds, l) >= 0) index = l;
                int ratio = _ratios[l];
                if (ratio != 0 && (kv < 0 || index < 0 || _ratios[kv] != ratio || _ratios[index] != ratio))
                    Refuse($"layer {l} (ratio {ratio}) has no KV and index source of its ratio before it (sources {string.Join(",", _engram.KvSourceLayerIds)}; " +
                        $"indexers {string.Join(",", _engram.IndexSourceLayerIds)})");
                _kvSource[l] = ratio != 0 ? kv : -1;
                _indexSource[l] = ratio != 0 ? index : -1;
            }
            _candidateSource = _engram.CandidateSourceLayerId;
            _candidateTopK = (int)_engram.CandidateTopkBlocks;
            _candidateBlock = (int)_engram.CandidateBlockSize;
            if (_candidateSource >= 0)
                foreach (int id in _engram.IndexSourceLayerIds)
                    if (id > _candidateSource && _ratios[id] != _ratios[_candidateSource])
                        Refuse("candidate pruning across differing compression ratios");
            _selectingRatios = _engram.IndexSourceLayerIds.Where(ix => ix < layers && _ratios[ix] != 0).Select(ix => _ratios[ix]).Distinct().OrderBy(r => r).ToArray();
            _engramOf = Enumerable.Repeat(-1, layers).ToArray();
            for (int e = 0; e < _engram.Layers.Length; e++) _engramOf[_engram.Layers[e].Id] = e;

            // A multi-node group's ranks share the tables by its global degree.
            _engramOnHost = DecideEngramPlacement(backend, Math.Max(tpDegree, tpGroup?.GlobalDegree ?? 1), layerSplitDegree);
            _replay = ParseReplay();

            int[] r = _ratios.Take(layers).ToArray();
            Console.WriteLine($"Model: {Config.Architecture} ({Family}), Layers={layers} ({r.Count(x => x == 0)} raw, {r.Count(x => x == 2)} ratio 2, " +
                $"{r.Count(x => x == 1)} ratio 1), Hidden={Config.HiddenSize}, Heads={Config.NumHeads} of {_headDim} (one K=V head), q rank {_qLora}, " +
                $"output {_oGroups} groups of rank {_oLora}, Vocab={Config.VocabSize}");
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  Hyper-connections: {_hc} streams (delayed gates), Sinkhorn {_sinkhornIters}; window {_window}; KV sources " +
                $"{string.Join(",", _engram.KvSourceLayerIds)}, indexers {string.Join(",", _engram.IndexSourceLayerIds)} ({_indexerHeads} heads of " +
                $"{_indexerDim}, top-k {_indexerTopK}); candidate filter {(_candidateSource < 0 ? "none" : $"layer {_candidateSource}, {_candidateTopK} blocks of {_candidateBlock}")}; " +
                $"Engram layers {string.Join(",", _engram.Layers.Select(l => l.Id))} ({_engram.MaxNgramSize}-grams, {_engram.HashColumns} columns of " +
                $"{_engram.HeadDim}; tables on the {(_engramOnHost ? "host" : "device")})"));

            // A drafter named for this load attaches after the placement, on the head's stage: the plan reserves it there.
            PlanPendingDraftModel(draftModelPath);
            InitializeDecoder(_headDim, _headDim, DecoderFingerprint());
            AttachDraftModel(draftModelPath);
            ClearPendingDraftModel();
        }

        private protected override string DecoderFingerprint() => base.DecoderFingerprint() + string.Create(CultureInfo.InvariantCulture,
            $"|kv={string.Join(",", _kvSource)}|ix={string.Join(",", _indexSource)}|cand={_candidateSource}:{_candidateTopK}:{_candidateBlock}" +
            $"|engram={string.Join(",", _engram.Layers.Select(l => l.Id))}|replay={_replay.Layer}:{_replay.Keep}");

        protected override string FingerprintExtras => base.FingerprintExtras + $"|replay={_replay.Layer}:{_replay.Keep}";

        protected override RowReplayPolicy RowReplay => _replay;

        /// <summary>Tests: whether YOCO runs (on by default; off where a drafter reads a layer at or before the replay layer).</summary>
        internal bool RowReplayActiveForTests => _replay.Active;

        private protected override bool HasHeadMixer => false;

        // ---------------------------------------------------------------- DSpark

        private protected override bool DrafterTargetsLayerInputs => true;

        private protected override bool ExactF32Attention => true;

        /// <summary>V4.1's drafters read the attention inputs after Engram (the legacy's ds_feats after build_engram).</summary>
        protected override bool CapturesFollowLayerPrologue => true;

        /// <summary>The drafter's head: the last stage's streams collapsed by its last feed-forward block's delayed gate.</summary>
        protected override int EmitFamilyDraftHeadInput(GraphStep step, int stream)
        {
            int gate = DelayedGate(step);
            if (gate < 0) throw new InvalidOperationException($"{Family}: the drafter's head has no gate from its last block.");
            return HcPre(step, step.Reshape(step.Cont(stream), Config.HiddenSize, _hc, step.Rows), gate);
        }

        /// <summary>
        /// The legacy's rule (dsv41_yoco.h): a drafter reads its target layers' rows for every position it keeps, so a target at
        /// or before the replay layer (which would see the whole call while the replayed ones see its tail) turns YOCO off,
        /// with a note under the default and a refusal when TS_DSV41_YOCO_KEEP was given. Targets after it keep YOCO: the replay
        /// keeps at least the window + 8 positions of a call, more than the drafter's window reads.
        /// </summary>
        private protected override void AttachFamilyBlockDrafter(GgufFile draft)
        {
            base.AttachFamilyBlockDrafter(draft);
            ApplyDrafterReplayRule(DFlashSettings.TargetLayerIds);
        }

        /// <summary>A node of a multi-node pipeline that does not draft takes the rule as the driver does (every node the same
        /// steps).</summary>
        private protected override void DrafterReadsOnAnotherNode(int[] targets) => ApplyDrafterReplayRule(targets);

        private void ApplyDrafterReplayRule(int[] targets)
        {
            if (!_replay.Active) return;
            int at = Array.FindIndex(targets, t => t <= _replay.Layer);
            if (at < 0) return;
            int early = targets[at];
            string reason = $"the DSpark drafter reads layer {early}, not after the replay layer {_replay.Layer}";
            if (_replayExplicit) Refuse($"TS_DSV41_YOCO_KEEP={_replay.Keep} cannot run with this drafter: {reason}; set it to 0 or unset it");
            Console.WriteLine($"  YOCO bounded replay: off with this drafter ({reason}); every layer runs over every position");
            _replay = default;   // (at load: no step has run yet)
        }

        /// <summary>Every float projection exact on the GGML GPU backends, as the legacy kept every F32 MUL_MAT and MUL_MAT_ID
        /// (precise_matmul: "TF32 truncation can move cache quantization and sparse routing across bin boundaries"): the
        /// hyper-connection mixes and the router (F32 on the released checkpoints), the 1017's BF16 compressors and indexer
        /// projections (on ggml-cuda a BF16 product of 2 or more rows rounds its activations to BF16 on tiles, one row keeps
        /// them F32: a request batched with others answered otherwise than alone, S4's real-weight concurrency partings), and
        /// on an F32 checkpoint every projection, the head and the routed experts too. Quantized weights keep their kernels
        /// (Q8_1 activations either way), as the legacy's did.</summary>
        protected override bool ExactFloatRowProducts(string weight) => true;

        // ---------------------------------------------------------------- YOCO

        /// <summary>
        /// YOCO bounded replay (the legacy's dsv41_yoco.h rules): on by default with keep 140; <c>TS_DSV41_YOCO_KEEP=0</c> runs
        /// every layer over every position; any other value must be at least the window + 8. The replay layer is the first
        /// ratio-1 layer, which must own its compressed cache; no later layer may own one, every Engram layer must come before
        /// it and the candidate source not before it (a DSpark drafter's targets after it: stage S6). A layout that cannot run it
        /// falls back to exact prefill with a note under the default and is refused when a value was given.
        /// </summary>
        private RowReplayPolicy ParseReplay()
        {
            int minimum = _window + 8;
            string text = YocoKeepForTests.Value is int forced ? forced.ToString(CultureInfo.InvariantCulture)
                : Environment.GetEnvironmentVariable("TS_DSV41_YOCO_KEEP");
            bool explicitValue = text != null;
            _replayExplicit = explicitValue;
            int keep = Math.Max(DefaultYocoKeep, minimum);
            if (explicitValue && (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out keep) || keep < 0
                || keep > (1 << 30) || (keep > 0 && keep < minimum)))
                Refuse($"TS_DSV41_YOCO_KEEP must be 0 (off) or a token count of at least {minimum} (sliding window + 8); unset uses {DefaultYocoKeep}");
            if (keep == 0)
            {
                Console.WriteLine("  YOCO bounded replay: off (TS_DSV41_YOCO_KEEP=0); every layer runs over every position");
                return default;
            }
            int first = Array.FindIndex(_ratios, 0, Config.NumLayers, r => r == 1);
            string reason =
                first < 0 ? "it has no ratio-1 layer"
                : _kvSource[first] != first ? "its first ratio-1 layer does not own its compressed cache"
                : Enumerable.Range(first + 1, Config.NumLayers - first - 1).FirstOrDefault(l => _ratios[l] != 0 && _kvSource[l] != first, -1) is var owner and >= 0
                    ? $"layer {owner} owns a compressed cache after layer {first}"
                : _engram.Layers.FirstOrDefault(l => l.Id >= first) is { } late ? $"Engram layer {late.Id} is not before layer {first}"
                : _candidateSource >= 0 && _candidateSource < first ? $"its indexer candidate source (layer {_candidateSource}) is before layer {first}"
                : null;
            if (reason != null)
            {
                if (explicitValue) Refuse($"TS_DSV41_YOCO_KEEP={keep} cannot run on this checkpoint: {reason}; set it to 0 or unset it");
                Console.WriteLine($"  YOCO bounded replay: off for this checkpoint ({reason}); every layer runs over every position");
                return default;
            }
            Console.WriteLine($"  YOCO bounded replay{(explicitValue ? "" : " (default)")}: layers {first}..{Config.NumLayers - 1} prefill only the last " +
                $"{keep} positions of a call, their sliding window cut to that replay (approximate; TS_DSV41_YOCO_KEEP=0 runs every layer " +
                "over every position)");
            return new RowReplayPolicy(first, keep);
        }

        // ---------------------------------------------------------------- weights

        /// <summary>The visual router biases (<c>exp_probs_b_vl</c>, llama.cpp's layout for its mmproj) are not product weights: they
        /// are read once (<see cref="ReadTextGgufVisualBiases"/>) and paired with the text biases when a vision companion loads.</summary>
        protected override bool ShouldLoadWeight(GgufTensorInfo info)
            => !info.Name.EndsWith(".exp_probs_b_vl.bias", StringComparison.Ordinal) && base.ShouldLoadWeight(info);

        /// <summary>F32 where V4's are, and the Engram gate's elementwise weights (<c>engram_q</c>/<c>_k</c>/<c>_gate</c>): they
        /// scale the normed streams. The Engram tables stay quantized (rows are gathered by id).</summary>
        protected override bool IsQuantizedLinearWeight(GgufTensorInfo info)
        {
            string n = info.Name;
            if (n.EndsWith(".engram_q.weight", StringComparison.Ordinal) || n.EndsWith(".engram_k.weight", StringComparison.Ordinal)
                || n.EndsWith(".engram_gate.weight", StringComparison.Ordinal))
                return false;
            return base.IsQuantizedLinearWeight(info);
        }

        protected override void PrepareLoadedWeights()
        {
            base.PrepareLoadedWeights();
            PrepareEngramWeights();
            ReadTextGgufVisualBiases();
        }

        // ---------------------------------------------------------------- delayed hyper-connection gates

        /// <summary>V4.1's values of one step beside V4's (<see cref="DeepSeek4RuntimeModel.StepFrame"/>): the delayed gate, the
        /// selections and candidate masks, the KV-source writes and what the stage carry and extra brought.</summary>
        private sealed class V41Frame : StepFrame
        {
            /// <summary>The delayed gate [hc, rows]: the last block's pre gate, which the next block collapses its streams with
            /// (-1 before the first block: the streams' mean); and the last block's context.</summary>
            public int DelayedGate = -1, LastContext = -1;

            /// <summary>The selections by (index source, sequence) and candidate masks by sequence.</summary>
            public readonly Dictionary<(int Layer, int Sequence), int> Selections = new();
            public readonly Dictionary<int, int> Candidates = new();

            /// <summary>The selections' picks [top-k, count] (I32) by (index source, sequence).</summary>
            public readonly Dictionary<(int Layer, int Sequence), int> Picks = new();

            /// <summary>The candidate source's pooled block scores [blocks, count] by sequence, for the later stages of a layer split
            /// whose index layers it masks (handed on with the stage extra, DeepSeek41RuntimeModel.Stages.cs).</summary>
            public readonly Dictionary<int, (int Pooled, int Blocks)> Pooled = new();

            /// <summary>The KV-source writes: the source, the sequence, its cache rows (at the step's current positions: an
            /// advanced step asks again), and the rows' compressed keys [head, n] and indexer keys [indexer dim, n].</summary>
            public readonly List<(int Source, int Sequence, int[] Rows, Func<int[]> RowsNow, int Compressed, int Indexer)> Writes = new();

            /// <summary>What the step's stage received through the host (the stage extra) or on its device (the extra's input node
            /// and layout); the carry's index part; and the last layer it emitted.</summary>
            public float[] ReceivedRows;
            public (int Node, List<ExtraGroup> Layout)? ReceivedDevice;
            public int CarriedQueries = -1, CarriedWeights = -1, LastLayer = -1;
        }

        private protected override StepFrame NewFrame() => new V41Frame();

        private V41Frame Frame(GraphStep step) => (V41Frame)FrameOf(step);

        private int DelayedGate(GraphStep step) => Frame(step).DelayedGate;

        /// <summary>The block's gates from the streams entering it; its collapse with the previous block's pre gate (the first
        /// block: the streams' mean); its own pre gate the next block's.</summary>
        protected override int EmitBlockInput(GraphStep step, int layer, int stream, BlockSite site, out int context)
        {
            V41Frame frame = Frame(step);
            int previous = frame.DelayedGate;
            // The first block of the stack, or of the DSpark drafter's stages (their program starts with the streams' mean too).
            if (previous < 0 && (site != BlockSite.Mixer || (layer != 0 && layer != Config.NumLayers)))
                throw new InvalidOperationException($"{Family} layer {layer}: no delayed gate from the block before it.");
            int pre = HcGates(step, layer, stream, site, out context);
            int rows = step.Rows;
            int weights = previous >= 0 ? previous : MeanGate(step, rows);
            int collapsed = HcPre(step, step.Reshape(step.Cont(stream), Config.HiddenSize, _hc, rows), weights);   // [n, rows]
            frame.DelayedGate = pre;
            frame.LastContext = context;
            return step.RmsNorm(collapsed, LayerName(layer, $"{(site == BlockSite.Mixer ? "attn" : "ffn")}_norm.weight"));
        }

        /// <summary>The streams' mean as a collapse's weights [hc, rows] (1 / hc each).</summary>
        private int MeanGate(GraphStep step, int rows)
        {
            var w = new float[(long)_hc * rows];
            Array.Fill(w, 1f / _hc);
            return step.ConstantInputF32(w, _hc, rows);
        }

        /// <summary>The head: the streams collapsed by the last feed-forward block's pre gate, then the output norm.</summary>
        protected override int EmitStreamOutput(GraphStep step, int stream)
        {
            int gate = DelayedGate(step);
            if (gate < 0) throw new InvalidOperationException($"{Family}: the head has no gate from the last block.");
            int collapsed = HcPre(step, step.Reshape(step.Cont(stream), Config.HiddenSize, _hc, step.Rows), gate);
            return step.RmsNorm(collapsed, "output_norm.weight");
        }

        /// <summary>The replay cut (inside the replay layer's attention block): the delayed gate and the block's post gate and
        /// stream mix keep the replayed rows (the stream is cut by the runtime).</summary>
        protected override void CutReplayRows(GraphStep step)
        {
            V41Frame frame = Frame(step);
            if (frame.DelayedGate >= 0) frame.DelayedGate = step.KeptRowsOf(frame.DelayedGate, _hc);
            if (frame.LastContext >= 0 && frame.HcContexts.TryGetValue(frame.LastContext, out var gates))
            {
                int post = step.KeptRowsOf(step.Cont(gates.Post), _hc);
                int comb = step.Reshape(step.KeptRowsOf(step.Reshape(step.Cont(gates.Comb), (long)_hc * _hc, step.UnprunedRows), (long)_hc * _hc),
                    _hc, _hc, step.Rows);
                frame.HcContexts[frame.LastContext] = (post, comb);
            }
            OnReplayCut(step);
        }
    }
}
