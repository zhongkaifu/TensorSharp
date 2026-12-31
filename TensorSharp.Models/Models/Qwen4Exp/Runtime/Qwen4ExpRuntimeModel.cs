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
using System.Threading.Tasks;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// Qwen3.8-Flash-Next (<c>qwen4exp</c>) on the shared decoder runtime: Qwen 3.5's Gated DeltaNet and gated
    /// attention (<see cref="Qwen35RuntimeModel"/>) under hyper-connections, with a PLE layer and the MoE's
    /// shared expert behind a scalar sigmoid gate.
    /// <list type="bullet">
    /// <item><b>Hyper-connections:</b> the residual stream is <c>hc</c> copies of the hidden row. A block reads
    /// it through a grouped RMS norm (one gamma per stream element), a low-rank gate
    /// <c>sigmoid(W_up · silu(W_down · xn / hc))</c> and the mean over the streams of <c>xn * gate</c>, and writes
    /// back <c>stream_c += out * 2 * sigmoid(W_inject · xn / hc)_c</c>. The final mixer is the output norm.</item>
    /// <item><b>Gated DeltaNet:</b> the mixer reads the hyper-connection mixer's row (no input norm) and gates
    /// its output with <c>sigmoid(z)</c>.</item>
    /// <item><b>PLE</b> (the layers in <c>ple.layers</c>): rows of an n-gram hash table are gathered on the host per
    /// token, projected to a key [hc·n] and a value [n]; per stream <c>s = key_c · query_c / sqrt(n)</c> (both grouped-
    /// normed, the query from the stream), <c>gated_c = value * sigmoid(sign(s) sqrt(max(|s|, 1e-6)))</c>, and
    /// <c>stream += gated + silu(conv(norm(gated)))</c> with a causal depthwise conv dilated by the n-gram size. The
    /// n-gram history and the conv history are the sequence's state.</item>
    /// <item><b>QSA</b> layers keep every cell's indexer key and attend the cells of their top blocks past
    /// <c>top_k / ratio * ratio + ratio - 1</c> cached tokens, densely within (Qwen4ExpRuntimeModel.Qsa.cs).</item>
    /// </list>
    /// Speculation (the MTP head, DFlash / DFlash2 drafters), expert offload and tiers are the shared runtime's, on
    /// whichever backend's executor runs the graphs.
    /// </summary>
    public sealed partial class Qwen4ExpRuntimeModel : Qwen35RuntimeModel, IBatchedSpeculativeTarget
    {
        private const string PleTable = "per_layer_token_embd.weight";
        private const float PleScoreFloor = 1e-6f;
        private static readonly bool UseCudaNvfp4Decode =
            Environment.GetEnvironmentVariable("TS_Q4E_CUDA_NVFP4_DECODE") == "1";
        private static readonly bool UseCudaBatchedPleConv =
            Environment.GetEnvironmentVariable("TS_Q4E_CUDA_BATCHED_PLE_CONV") == "1";
        private static readonly bool UseCudaPleRefill =
            Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PLE_REFILL") == "1";
        private static readonly bool UseCudaPleUva =
            Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PLE_UVA") == "1";
        private static readonly bool UseCudaPleUvaPrefill =
            Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PLE_UVA_PREFILL") == "1";
        private static readonly bool UsePackedPlePrefill =
            Environment.GetEnvironmentVariable("TS_PACKED_BYTE_LOOKUP_PREFILL") == "1";
        private static readonly bool CoalescePlePrefill =
            Environment.GetEnvironmentVariable("TS_Q4E_PLE_COALESCE_PREFILL") == "1";
        private static readonly bool UsePackedGgufPle =
            Environment.GetEnvironmentVariable("TS_Q4E_PACKED_GGUF_PLE") == "1";
        // On by default (TS_Q4E_CUDA_PACKED_HC_DECODE=0 turns it off): read per model, as the packing happens at its load.
        private readonly bool _useCudaPackedHcDecode = Qwen4ExpCudaDecodeOptions.IsOn(Qwen4ExpCudaDecodeOptions.PackedHcDecode);
        private readonly bool _cudaThinQ6HcUp = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_THIN_Q6_HC_UP") == "1";
        private readonly bool _cudaThinQ6HcUpBatched = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_THIN_Q6_HC_UP_BATCHED") == "1";
        private readonly bool _cudaDecodeScatterNorm = Environment.GetEnvironmentVariable("TS_GGML_CUDA_HC_DECODE_SCATTER_NORM") == "1";
        private readonly bool _useCudaPackedHcVerify =
            Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PACKED_HC_VERIFY") == "1";
        private readonly bool _useCudaPackedHcSoloVerify =
            Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PACKED_HC_SOLO_VERIFY") == "1";

        /// <summary>Qwen 3.5's text LoRA is not validated through the hyper-connection, PLE and QSA layers: refused.</summary>
        protected override bool SupportsTextLora => false;

        /// <summary>Give CUDA's fused expert reduction the allocation dependencies of its inputs.</summary>
        protected override bool GgmlCudaBackendFusions => true;

        /// <summary>The dense matrices (Q8_0 in the published files). The routed experts stay in halves: they would not gain.</summary>
        protected override bool RoundsPromptRows => true;

        /// <summary>The step that ends a prompt runs its last layer's experts, their hyper-connections and the final mixer on the
        /// rows the head reads only. (A dense last layer's cut would leave the step its rows, which the hyper-connections go by.)</summary>
        protected override bool PrunesLastLayerRows => HasRoutedExperts(Config.NumLayers - 1);

        protected override bool UseNativeFp4BatchedDecode =>
            UseCudaNvfp4Decode && _backend == BackendType.GgmlCuda && _huggingFacePleTable != null;

        protected override bool LegacySharedExpertDecodeOverlapEligible => _huggingFacePleTable != null;

        private PleSpec _ple;
        private readonly Qwen4HuggingFacePleTable _huggingFacePleTable;
        private readonly Dictionary<int, Tensor> _pleTaps = new();
        private readonly Dictionary<int, float[]> _pleTapRows = new();   // read at load, before residency (PrepareLoadedWeights)

        public Qwen4ExpRuntimeModel(string ggufPath, BackendType backend, string draftModelPath = null, int layerSplitDegree = 1,
            int tpDegree = 1, ITensorParallelGroup tpGroup = null, SpeculationOptions speculation = null)
            : this(ggufPath, backend, draftModelPath, layerSplitDegree, tpDegree, tpGroup, null, speculation) { }

        internal Qwen4ExpRuntimeModel(string modelPath, BackendType backend, string draftModelPath, int layerSplitDegree,
            int tpDegree, ITensorParallelGroup tpGroup, GgufFile mappedCheckpoint, SpeculationOptions speculation = null)
            : base(modelPath, backend, tpDegree, tpGroup, layerSplitDegree, draftModelPath, mappedCheckpoint, speculation)
        {
            if (_gguf.Metadata.ContainsKey(Qwen4HuggingFaceCheckpoint.PleScaleKey))
                _huggingFacePleTable = new Qwen4HuggingFacePleTable(_gguf);
            PleSpec ple = Ple;
            if (ple.Hc < 2)
            {
                Dispose();
                throw new NotSupportedException($"{Config.Architecture}: {ple.Hc} hyper-connection streams; the runtime's qwen4exp needs 2 or more.");
            }
            if (GraphExecutor == null)
            {
                Dispose();
                throw new NotSupportedException($"{Config.Architecture}: backend {backend} registers no graph executor; qwen4exp runs only as graphs.");
            }
            for (int l = 0; l < Config.NumLayers; l++)
                if (ple.IsPle[l] && !IsRecurrentLayer(l))
                {
                    Dispose();
                    throw new NotSupportedException($"{Config.Architecture}: PLE on attention layer {l} (the runtime keeps PLE state with a recurrent layer's).");
                }
            if (ple.Layers > 0 && _huggingFacePleTable == null && !_quantWeights.ContainsKey(PleTable) && !_weights.ContainsKey(PleTable))
            {
                Dispose();
                throw new NotSupportedException($"{Config.Architecture}: PLE layers without {PleTable}.");
            }
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  Hyper-connections: {ple.Hc} streams, low rank {ple.HcLowRank}; PLE layers: {ple.Layers} " +
                $"(n-gram {ple.Ngram}, {ple.Heads} heads of {ple.HeadDim}, conv {ple.ConvKernel}); QSA dense up to {ple.QsaBudget} tokens, sparse past it."));
            // The table (~29 GB on Flash Next) is read a few scattered rows a token from the mapping: a fault should
            // read the row's page, not a read-ahead cluster around it (Qwen4ExpModel.PreparePleTableAccess).
            if (_quantWeights.TryGetValue(PleTable, out QuantizedWeight table) && table.IsFileBacked)
            {
                if (table.AdviseRandomAccess())
                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"  PLE n-gram table: {table.RawBytes / 1e9:F1} GB read on demand from the GGUF mapping (random-access advice)."));
                EnableExplicitTableReads(table.Data);
            }

            // Register the opt-in table while loading the checkpoint so the first decode batch
            // never has to wait for the entire mapping to be pinned.
            if (UseCudaPleUva && OperatingSystem.IsLinux() && _backend == BackendType.GgmlCuda && Mesh.IsSingleDevice
                && _huggingFacePleTable != null && !AnyExpertLayerOffloaded()
                && ple is { Hidden: 2048, HeadDim: 128, Heads: 16 })
            {
                _pleUva = _huggingFacePleTable.TryCreateUva(_gguf, out string reason);
                Console.WriteLine(_pleUva == null
                    ? $"  Qwen4 CUDA PLE UVA unavailable: {reason}. Using host lookup."
                    : "  Qwen4 CUDA PLE UVA: read-only table mapped for batched decode.");
            }
        }

        // ---------------------------------------------------------------- configuration

        /// <summary>The family's constants, read from the GGUF on first use: the base constructor already calls
        /// the hooks below (states, stream width) before this class's fields are set.</summary>
        private PleSpec Ple => _ple ??= new PleSpec(_gguf, Config);

        private sealed class PleSpec
        {
            public readonly int Hc, HcLowRank, Hidden;
            public readonly bool[] IsPle;
            public readonly int Layers, Ngram, HeadsPerNgram, Heads, HeadDim, ConvKernel, Eos;
            public readonly ulong[] Multipliers, Offsets, VocabSizes;
            public readonly int[] CompressRatios;
            public readonly long QsaBudget;

            public PleSpec(GgufFile gguf, ModelConfig config)
            {
                string a = gguf.GetString("general.architecture") ?? "qwen4exp";
                Hidden = config.HiddenSize;
                Hc = (int)gguf.GetUint32($"{a}.hyper_connection.count", 1);
                HcLowRank = (int)gguf.GetUint32($"{a}.hyper_connection.low_rank", 0);
                int layers = config.NumLayers;
                IsPle = new bool[layers];
                if (gguf.GetInt32Array($"{a}.ple.layers") is { Length: > 0 } pleLayers)
                {
                    foreach (int l in pleLayers)
                    {
                        if (l < 0 || l >= layers) throw new NotSupportedException($"{a}.ple.layers names layer {l}, outside 0..{layers - 1}.");
                        IsPle[l] = true;
                        Layers++;
                    }
                    Ngram = (int)gguf.GetUint32($"{a}.ple.ngram_size");
                    HeadsPerNgram = (int)gguf.GetUint32($"{a}.ple.heads_per_ngram");
                    ConvKernel = (int)gguf.GetUint32($"{a}.ple.conv_kernel");
                    Eos = (int)gguf.GetUint32($"{a}.ple.eos_token_id");
                    HeadDim = (int)gguf.GetUint32($"{a}.embedding_length_per_layer_input");
                    Heads = (Ngram - 1) * HeadsPerNgram;
                    Multipliers = gguf.GetUint64Array($"{a}.ple.layer_multipliers");
                    Offsets = gguf.GetUint64Array($"{a}.ple.head_offsets");
                    VocabSizes = gguf.GetUint64Array($"{a}.ple.head_vocab_sizes");
                    if (Ngram < 2 || Heads * HeadDim != Hidden || ConvKernel < 1
                        || Multipliers == null || Multipliers.Length < Ngram || Offsets == null || Offsets.Length < Heads
                        || VocabSizes == null || VocabSizes.Length < Heads)
                        throw new NotSupportedException($"{a}: inconsistent PLE metadata (n-gram {Ngram}, {Heads} heads of {HeadDim} for hidden {Hidden}).");
                }
                CompressRatios = new int[layers];
                if (gguf.GetInt32Array($"{a}.attention.compress_ratios") is { } ratios)
                    for (int l = 0; l < layers && l < ratios.Length; l++) CompressRatios[l] = ratios[l];
                // indexer.top_k counts cells: a QSA layer attends the top top_k / ratio complete blocks of ratio cells
                // and the incomplete tail (llama.cpp src/models/qwen4exp.cpp: n_sel = ratio * (top_k / ratio) + ratio - 1),
                // so it attends everything, densely, up to that many cells (Flash Next: 2,051).
                long topK = gguf.GetUint32($"{a}.attention.indexer.top_k", 0);
                QsaBudget = long.MaxValue;
                for (int l = 0; l < layers; l++)
                    if (CompressRatios[l] > 0) QsaBudget = Math.Min(QsaBudget, topK / CompressRatios[l] * CompressRatios[l] + CompressRatios[l] - 1);
            }

            /// <summary>Rows of the PLE layers' conv history: (kernel - 1) taps, each n-gram positions apart.</summary>
            public int ConvHistory => (ConvKernel - 1) * Ngram;

            public long StreamFloats => (long)Hc * Hidden;
        }

        // ---------------------------------------------------------------- family hooks

        protected override bool MixerSigmoidGate => true;

        protected override bool RequiresGraphs => true;

        /// <summary>The PLE layer's conv taps load as F32 too, and its norms are coefficient vectors (see the base's rule).</summary>
        protected override bool IsQuantizedLinearWeight(GgufTensorInfo info)
            => !info.Name.EndsWith(".ple_conv1d.weight", StringComparison.Ordinal) && base.IsQuantizedLinearWeight(info);

        protected override bool IsCoefficientVector(string name)
            => base.IsCoefficientVector(name) || name.EndsWith(".ple_norm_key.weight", StringComparison.Ordinal)
               || name.EndsWith(".ple_norm_query.weight", StringComparison.Ordinal) || name.EndsWith(".ple_norm_conv.weight", StringComparison.Ordinal);

        protected override int StreamWidth => checked((int)Ple.StreamFloats);

        /// <summary>Each rank traces its shard: the recurrent and attention heads and the experts' width split as Qwen 3.5's,
        /// while the hyper-connection mixes, the PLE and QSA's indexer (its keys, its block selection) run whole on every
        /// rank from replicated weights and the rank's own copy of their state, so every rank selects the same blocks.</summary>
        protected override bool RanksLower => true;

        /// <summary>Hyper-connections carry four streams through every partial: sums stay exact in F32 (Qwen4ExpModel's
        /// tensor-parallel plans set allreduce_f32 for the same reason).</summary>
        protected override bool ExactTensorParallelSums => true;

        // ---------------------------------------------------------------- the MTP head

        /// <summary>The shared-target MTP head (<c>--draft-model mtp-*.gguf</c>): one NextN block after the trunk.</summary>
        protected override GgufFile OpenSeparateDraftHead(string draftModelPath)
        {
            if (string.IsNullOrWhiteSpace(draftModelPath) || Qwen4ExpFormat.IsDFlashDraftFile(draftModelPath)) return null;
            var file = new GgufFile(draftModelPath);
            try
            {
                if (file.IsSplit) throw new NotSupportedException("The shared qwen4exp MTP head must be a single GGUF file.");
                file.SplitMergedProjections();
                int layer = Qwen4ExpFormat.ValidateMtpHead(_gguf, file);
                if (layer != Config.NumLayers)
                    throw new InvalidOperationException($"qwen4exp MTP block {layer} does not follow the {Config.NumLayers}-layer trunk.");
                return file;
            }
            catch
            {
                file.Dispose();
                throw;
            }
        }

        /// <summary>The head reads the trunk's whole stream and chains its own (Qwen4ExpModel's NextN block).</summary>
        protected override bool DraftChainsStream => true;

        /// <summary>Each verify row routes its own ten experts, so a draft the MTP head is unsure of costs more than it
        /// saves (Qwen4ExpModel's gate). UD-Q2_K_XL on the 48 GB M5 Pro, 200 greedy tokens: at 0.5 five runs gave 29.8 and
        /// 33.9-34.1 tok/s; at the per-token default 0.15 four gave 33.7-34.0 twice and 19.6-20.1 twice.</summary>
        public override float SpecPreferredDraftGate => 0.5f;

        /// <summary>Qwen4-35B's causal DFlash2 uses the measured four-proposal window. Flash Next retains six:
        /// each verify row routes its own experts, and rows past QSA's dense budget also run the indexer.</summary>
        public override int SpecPreferredDraftWindow
        {
            get
            {
                if (!HasDFlash) return 3;
                int preferredWindow = DFlashSettings.MixerInputTaps ? 4 : 6;
                return Math.Clamp(DFlashSettings.MaxDraftTokens, 1, preferredWindow);
            }
        }

        private readonly string _reserveVerifyWindow = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_RESERVE_VERIFY_WINDOW");
        private readonly string _useVerifyWindowTiers = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_VERIFY_WINDOW_TIERS");
        private readonly bool _replayVerifyPrefix = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_REPLAY_VERIFY_PREFIX") == "1";
        private readonly bool _suffixDraft = Environment.GetEnvironmentVariable("TS_Q4E_DFLASH_SUFFIX_DRAFT") == "1";
        private readonly bool _canonicalGreedy = Environment.GetEnvironmentVariable("TS_QWEN4_CUDA_GREEDY_PARITY") == "1";
        internal int? InitialVerifySnapshotCapacityForTests { get; set; }
        internal bool MtpVerifySnapshotReservationForTests { get; set; }
        internal bool? ReplayVerifyPrefixForTests { get; set; }
        internal int? CanonicalGreedyPrefillChunkForTests { get; set; }

        public override int CanonicalGreedyPrefillChunk => CanonicalGreedyPrefillChunkForTests
            ?? (_canonicalGreedy && _backend == BackendType.GgmlCuda && Mesh.IsSingleDevice && LayerSplitGroup == null
                && Config.HiddenSize == 2048 && Config.NumLayers == 40 ? 1024 : 0);

        protected override bool SavesVerifyInputsForReplay => _backend == BackendType.GgmlCuda && Mesh.IsSingleDevice
            && (ReplayVerifyPrefixForTests ?? _replayVerifyPrefix);

        private bool SingleDeviceCausalDFlash => Mesh.IsSingleDevice && HasDFlash
            && DFlashSettings is { CausalBlock: true, MixerInputTaps: true };

        private protected override int MaxPooledDFlashRings => SingleDeviceCausalDFlash
            ? Math.Max(base.MaxPooledDFlashRings, PrivateHolderCount - 1)
            : base.MaxPooledDFlashRings;

        private bool CudaCausalDFlashVerify => _backend == BackendType.GgmlCuda && SingleDeviceCausalDFlash;

        public override int BatchedSpecSuffixDraftTokens => _suffixDraft
            && (_backend is BackendType.GgmlCuda or BackendType.GgmlMetal) && SingleDeviceCausalDFlash ? 8 : 0;

        internal static bool UsesLongVerifyPlans(int sequences, int position, long qsaBudget)
            => sequences == 1 && position >= 65536 && position >= qsaBudget;

        bool IBatchedSpeculativeTarget.TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, int[] drawn, float[] features, int reservedRows)
            => TryVerifySlots(requestIds, positions, window, tokens, null, features, out _, drawn,
                ResolveMtpVerifySnapshotCapacity(requestIds.Count, window, reservedRows));

        bool IBatchedSpeculativeTarget.TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, float[] features, ref float[] scratch, long scratchLength, out float[] logits, int reservedRows)
            => TryVerifySlots(requestIds, positions, window, tokens, null, features, out logits,
                capacity: ResolveMtpVerifySnapshotCapacity(requestIds.Count, window, reservedRows));

        private int ResolveMtpVerifySnapshotCapacity(int sequences, int window, int reservedRows)
        {
            if (_backend != BackendType.GgmlCuda || !Mesh.IsSingleDevice || sequences != 1 || window <= 1 || reservedRows < window)
                return 0;
            if (!MtpVerifySnapshotReservationForTests && (_reserveVerifyWindow == "0" || HasDFlash
                || Config.HiddenSize != 2048 || Config.NumLayers != 40 || !HasDraftLayer))
                return 0;
            // Keep the replayable widths on one allocation. Wider windows can still grow their buffers when used.
            return Math.Min(reservedRows, MaxAdvancedWindowRows);
        }

        protected override int ResolveInitialVerifySnapshotCapacity(int sequences, int position)
        {
            if (_backend != BackendType.GgmlCuda || !Mesh.IsSingleDevice) return 0;
            if (InitialVerifySnapshotCapacityForTests is int capacity) return capacity;
            return CudaCausalDFlashVerify && (_reserveVerifyWindow == "1"
                || (_reserveVerifyWindow == null && UsesLongVerifyPlans(sequences, position, Ple.QsaBudget)))
                ? Math.Max(4, SpecPreferredDraftWindow + 1) : 0;
        }

        internal (int Capacity, Tensor Verify, Tensor ConvHistory, Tensor PleHistory)[] VerifySnapshotBuffersForTests()
            => ActiveRecurrentStates().OfType<DeviceGdnState>()
                .Select(state => (state.SnapshotCapacity, state.Verify, state.ConvHistory, (state as PleGdnState)?.PleConvHistory))
                .ToArray();

        internal long VerifyStateBytesForTests()
            => ActiveRecurrentStates().OfType<DeviceGdnState>().Sum(state => state.SpecBufferBytes);

        public override float SpecPreferredBlockGate
        {
            get
            {
                if (!HasDFlash) return float.NaN;
                return DFlashSettings.MixerInputTaps ? 0.35f : 0.5f;
            }
        }

        private protected override bool AllowsCausalDFlash2(GgufFile draft)
            => CausalDFlash2CompanionOffset(Config.HiddenSize, Config.NumLayers, draft) >= 0;

        /// <summary>Magnitude's export of the companion numbers its taps by the layer whose output they read (its qwen4exp
        /// family's layer_entry: id L is the stream entering L + 1), one less than the llama.cpp numbering the drafter runs
        /// with: its ids move up one.</summary>
        private protected override int[] DFlashTapLayers(GgufFile draft, int[] ids)
            => CausalDFlash2CompanionOffset(Config.HiddenSize, Config.NumLayers, draft) == 1 ? TapsLeavingLayers(ids) : ids;

        /// <summary>
        /// Which numbering of Qwen4-35B-A3B's causal DFlash2 companion <paramref name="draft"/> is, on a target of
        /// <paramref name="hidden"/> x <paramref name="layers"/>: 0 for llama.cpp's exports, whose taps [20, 24, 28, 32, 36] name the
        /// layers that they enter: those that say what of a layer they read (dflash.target_feature_tap = attn_input: incoai's drafter,
        /// trained on from RadixArk's with long contexts), and the first that TensorSharp admitted (foobarbif's of RadixArk's, whose
        /// header does not say, Qwen/Qwen4-35B-A3B its recorded base model); 1 for magnitudedev's export of RadixArk's (its norms
        /// bit-equal, its projections within Q8_0 of the other's) whose [19, 23, 27, 31, 35] Magnitude reads as the streams leaving
        /// those layers; -1 for any other drafter. Reads the header without throwing: a mistyped key is FromGguf's to refuse.
        /// </summary>
        internal static int CausalDFlash2CompanionOffset(int hidden, int layers, GgufFile draft)
        {
            if (hidden != 2048 || layers != 40) return -1;
            uint Count(string key) => draft.Metadata.TryGetValue(key, out object v) && v is uint u ? u : 0;
            if (Count("dflash.conv_kernel_size") != 2 || Count("dflash.conv_group_size") != 16
                || Count("dflash.selector_rank") != 256 || Count("dflash.selector_top_k") != 16)
                return -1;
            int[] targets = draft.Metadata.TryGetValue("dflash.target_layers", out object t) && t is int[] or uint[] ? draft.GetInt32Array("dflash.target_layers") : null;
            if (targets == null) return -1;
            bool says = draft.Metadata.TryGetValue("dflash.target_feature_tap", out object tap);
            if (targets.AsSpan().SequenceEqual(stackalloc int[] { 20, 24, 28, 32, 36 }))
                return says ? tap as string == DFlashConfig.MixerInputTap ? 0 : -1
                    : draft.Metadata.TryGetValue("general.base_model.0.repo_url", out object repo) && repo as string == "https://huggingface.co/Qwen/Qwen4-35B-A3B" ? 0 : -1;
            return !says && targets.AsSpan().SequenceEqual(stackalloc int[] { 19, 23, 27, 31, 35 }) ? 1 : -1;
        }

        private protected override bool UsesExternalBlockDrafterOnly(string draftModelPath)
        {
            string path = DFlashDraftFiles.Resolve(draftModelPath);
            if (path == null) return false;
            using var draft = DFlashDraftFiles.Open(path);
            return DFlashConfig.DeclaresEveryLayerCausal(draft) && AllowsCausalDFlash2(draft);
        }

        /// <summary>A verify's rows, every sequence's together. Narrow where a verify costs nearly in proportion to them, as with
        /// experts read from host memory: a pair gets three rows each, and larger batches get an anchor and one proposal per
        /// sequence. Where the whole step runs on the device's kernels for few rows, which leave the windows' states to the commit
        /// (ggml_metal on an M5), 64 rows cost three times what 4 do, and the measured costs choose within them: four agents at
        /// once on an M5 Pro, whose replies repeat much of their files, took 9.8 s a task against 11.0 with 6 rows; 2 to 16 chats
        /// decoded as fast with either. (Older Apple GPUs run the delta-net kernels and not those of the experts.)</summary>
        protected override int ExpertVerifyRowBudget
            => VerifyRowBudget(CommitsWindowsDirectly, ServesExpertsFromHost, GraphExecutor.Capabilities.StepExpertRows);

        internal static int VerifyRowBudget(bool commitsWindowsDirectly, bool servesExpertsFromHost, int stepExpertRows)
            => commitsWindowsDirectly && !servesExpertsFromHost && stepExpertRows > 0 ? 64 : 6;

        protected override int ExpertVerifyMinimumSequenceRows => 2;

        public override int SelectBatchedVerifyWindow(int requiredRows, int reservedRows, ReadOnlySpan<int> positions)
        {
            if (!CudaCausalDFlashVerify || positions.Length != 1 || _useVerifyWindowTiers == "0")
                return requiredRows;
            // Long-context CUDA DFlash2 can amortize the cold builds of widths 2 and 4 over the width 3 and 5 plans.
            if (requiredRows is 2 or 4
                && (_useVerifyWindowTiers == "1" ? positions[0] >= Ple.QsaBudget
                    : UsesLongVerifyPlans(positions.Length, positions[0], Ple.QsaBudget)))
                return Math.Min(reservedRows, requiredRows + 1);
            return Math.Max(requiredRows, Math.Min(reservedRows, VerifyWindowClass(requiredRows)));
        }

        /// <summary>
        /// The verify windows of a lone request with DFlash2 on ggml_cuda: 2, 3, 5, 8 and 16 rows. Every width is a graph of
        /// its own, built on its first step in a 256-key bucket of the cache and recorded on its second
        /// (StandardDecoderModel.VerifyRowClasses, the power-of-two classes of the other families). Windows sized from the
        /// request's own acceptance took ten widths, and those steps cost 14% of the verify time of prose, code, Chinese and
        /// copying on an A40 (4.1 of 28.6 s over 1,853 steps). Below 5 rows a row more is 8 to 12% of a step there and most
        /// blocks end, so these steps are finer than powers of two.
        /// </summary>
        internal static int VerifyWindowClass(int rows)
            => rows <= 3 ? rows : rows <= 5 ? 5 : rows <= 8 ? 8 : Math.Max(rows, 16);

        public override bool BatchedSpecCostGovernor => HasDFlash && DFlashSettings.MixerInputTaps
            && _backend is BackendType.GgmlCuda or BackendType.GgmlMetal;

        protected override string[] DraftLayerWeights =>
            new[] { "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "attn_output.weight", "nextn.hc_head_norm.weight" };

        /// <summary>Each stream sees [rms(embedding) * enorm, grouped rms(stream) * hnorm] through eh_proj (a single
        /// norm over the whole stream, or one projection of all streams, is a different trained model).</summary>
        /// <summary>The draft head scores the Qwen2 base vocabulary (ids below the first token of the Qwen3.5/3.8
        /// tokenizer's extensions): the later multilingual additions and the special tokens are almost never the next
        /// token (0.2% of mixed English/Chinese text, 0.01% of Chinese), and the head over all 248,320 rows was 270 us
        /// of each draft step on an RTX 5090 (the default of the removed direct engine).</summary>
        protected override int DraftVocabulary => Math.Min(Config.VocabSize, 151643);

        protected override int EmitDraftInput(GraphStep step, int layer, int embedded, int hidden)
        {
            PleSpec p = Ple;
            int rows = step.Rows, hc = p.Hc;
            long n = p.Hidden;
            int e = step.RmsNorm(embedded, LayerName(layer, "nextn.enorm.weight"));
            int h = GroupedNorm(step, hidden, rows, LayerName(layer, "nextn.hnorm.weight"));
            int joined = step.Op(GraphOp.Concat, stackalloc[] { Streams(step, step.Reshape(e, n, 1, rows), hc), step.Reshape(h, n, hc, rows) },
                stackalloc long[] { 0 });                                                                   // [2n, hc, rows]
            int x = step.MatMul(LayerName(layer, "nextn.eh_proj.weight"), step.Reshape(joined, 2 * n, (long)hc * rows));
            return step.Reshape(x, p.StreamFloats, rows);
        }

        /// <summary>The head's mixer on each sequence's last row (nextn.hc_head_*), then the trunk's output.weight.</summary>
        protected override int EmitDraftHead(GraphStep step, int layer, int last, int rows)
            => HcMix(step, last, rows, LayerName(layer, "nextn.hc_head_norm.weight"), LayerName(layer, "nextn.hc_head_down.weight"),
                LayerName(layer, "nextn.hc_head_up.weight"), null, out _);

        // ---------------------------------------------------------------- verify windows

        protected override bool UsesResidentStateCommit => true;

        protected override void CommitHostVerifyState(RecurrentState state, int kept)
        {
            if (state is PleGdnState ple) ple.CommitVerify(kept);
        }

        protected override void AddResidentCommitExtras(List<ResidentF32StateCopy> copies, DeviceGdnState state, int kept)
        {
            if (state is not PleGdnState { PleConvHistory: { } source } ple || Ple.ConvHistory == 0) return;
            long rowBytes = (long)Ple.StreamFloats * sizeof(float);
            copies.Add(new(source, ple.PleConv, kept * rowBytes, 0, rowBytes, Ple.ConvHistory, rowBytes, rowBytes));
        }

        /// <summary>The PLE conv window after the kept rows, from the verify's conv history.</summary>
        protected override void EmitCommitExtras(GraphProgramBuilder g, int layer, DeviceGdnState state, int kept, int rows)
        {
            if (state is not PleGdnState ple || ple.PleConvHistory == null) return;
            const long f = sizeof(float);
            PleSpec p = Ple;
            long width = p.StreamFloats;
            int history = p.ConvHistory;
            int all = GraphLeaf(g, ple.PleConvHistory, width, history + ple.SnapshotCapacity);
            int window = g.Op(GraphOp.View, stackalloc[] { all }, stackalloc long[] { 2, width, history, 1, 1, width * f, 0, 0, kept * width * f });
            g.Effect(g.Op(GraphOp.Cpy, window, GraphLeaf(g, ple.PleConv, width, history)));
        }

        protected override DeviceGdnState CreateDeviceGdnState(RankScope scope, int layer, int convRows, int channels, int vHeads, int dv, int dk)
        {
            if (!Ple.IsPle[layer])
                return base.CreateDeviceGdnState(scope, layer, convRows, channels, vHeads, dv, dk);

            var executor = ExecutorFor(scope.Allocator);
            return new PleGdnState(scope.Allocator, executor, HostPointer, convRows, channels, vHeads, dv, dk, Ple,
                WindowStateRows(executor), SavesVerifyInputsForReplay);
        }

        /// <summary>The embedding's hc copies, stream c at elements [c·n, (c+1)·n) of a row.</summary>
        protected override int EmitStreamInput(GraphStep step, int embedded)
        {
            int stream = embedded;
            for (int c = 1; c < Ple.Hc; c++)
                stream = step.Op(GraphOp.Concat, [stream, embedded], [0]);
            return stream;
        }

        protected override int EmitBlockInput(GraphStep step, int layer, int stream, BlockSite site, out int context)
        {
            string part = site == BlockSite.Mixer ? "attn" : "ffn";
            string norm = LayerName(layer, $"hc_{part}_norm.weight"), down = LayerName(layer, $"hc_{part}_down.weight"),
                up = LayerName(layer, $"hc_{part}_up.weight"), inject = LayerName(layer, $"hc_{part}_inject.weight");
            string packed = _useCudaPackedHcDecode || _useCudaPackedHcVerify ? LayerName(layer, $"hc_{part}_down_inject.weight") : null;
            if (packed != null && !_quantWeights.ContainsKey(packed)) packed = null;
            // Backends can serve the whole hyper-connection read where the weights carry no per-tensor scale (ggml_metal a decode
            // row's too: GgmlMetalStepKernels).
            bool region = packed == null && (step.Rows > 1 || step.RegionsAtAnyWidth || _backend == BackendType.GgmlMetal)
                && Unscaled(down) && Unscaled(up) && Unscaled(inject);
            if (region)
            {
                bool decodeRows = GraphExecutor?.TakesDecodeHyperConnectionRead(step.Rows, Ple.Hidden, Ple.Hc, Ple.HcLowRank) == true
                    && CanUseHcDecodeRegion(step);
                step.BeginFused(GraphFusion.HcRead, stackalloc[] { stream, step.Weight(norm), step.Weight(down), step.Weight(inject), step.Weight(up) },
                    stackalloc long[] { Ple.Hidden, Ple.Hc, Ple.HcLowRank, decodeRows ? 1 : 0 }, stackalloc[] { Config.Eps });
            }
            int mixed = HcMix(step, stream, step.Rows, norm, down, up, inject, out context, packed);
            if (region) step.EndFused(stackalloc[] { mixed, context });
            return mixed;
        }

        private bool Unscaled(string weight) => !_quantWeights.TryGetValue(weight, out QuantizedWeight q) || q.Scale == 1.0f;

        private bool CanUseHcDecodeRegion(GraphStep step)
            => step.IsDecode && !step.RecurrentSnapshots && step.Rows == step.Sequences && step.Degree == 1
                && !AnyExpertLayerOffloaded();

        private bool UnscaledBf16(string weight)
            => _quantWeights.TryGetValue(weight, out QuantizedWeight q) && q.Scale == 1.0f && q.GgmlType == GraphFormat.BF16;

        private string HcNextRead(int layer, BlockSite site)
        {
            bool sameLayer = site == BlockSite.Mixer;
            int nextLayer = sameLayer ? layer : layer + 1;
            if (nextLayer >= Config.NumLayers || !OwnsLayer(nextLayer) || (!sameLayer && Ple.IsPle[nextLayer])) return null;
            return LayerName(nextLayer, sameLayer ? "hc_ffn_" : "hc_attn_");
        }

        private bool CanPrepareHcScatterNorm(GraphStep step)
            => step.IsDecode
                ? _cudaDecodeScatterNorm && _backend == BackendType.GgmlCuda && step.Rows == 1 && CanUseHcDecodeRegion(step)
                    && Mesh.IsSingleDevice && LayerSplitGroup == null && LayerPlacement == null
                    && Ple.Hidden == 2048 && Ple.Hc == 4 && StepAdapter == null && ProductTapPrefixesForTests == null
                : !step.RecurrentSnapshots && step.Degree == 1 && Mesh.IsSingleDevice
                    && GraphExecutor?.TakesPrefillHyperConnectionNorm(step.Rows, Ple.Hidden, Ple.Hc) == true;

        /// <summary>stream_c += output * 2 * sigmoid(inject_c / hc).</summary>
        protected override int EmitBlockOutput(GraphStep step, int layer, int stream, BlockSite site, int context, int output)
        {
            PleSpec p = Ple;
            int rows = step.Rows, hc = p.Hc;
            int block = step.Cont(output);
            // A prompt chunk's scatter is one region a backend may run as one pass (GraphFusion.HcScatter); the GGML backends
            // take decode rows as one node too (HcRegionsAtAnyWidth).
            bool region = rows > 1 || HcRegionsAtAnyWidth(step);
            if (region)
            {
                bool prepareNorm = CanPrepareHcScatterNorm(step);
                bool decode = !prepareNorm && CanUseHcDecodeRegion(step)
                    && GraphExecutor?.TakesDecodeHyperConnectionScatter(step.Rows, p.Hidden, hc) == true;
                string next = prepareNorm || decode ? HcNextRead(layer, site) : null;
                if (next != null && prepareNorm)
                    step.BeginFused(GraphFusion.HcScatter, stackalloc[] { stream, block, context, step.Weight(next + "norm.weight") },
                        stackalloc long[] { p.Hidden, hc }, stackalloc[] { Config.Eps });
                else if (next != null && UnscaledBf16(next + "down.weight") && UnscaledBf16(next + "up.weight")
                    && UnscaledBf16(next + "inject.weight"))
                    step.BeginFused(GraphFusion.HcScatter, stackalloc[] { stream, block, context, step.Weight(next + "norm.weight"),
                        step.Weight(next + "inject.weight") }, stackalloc long[] { p.Hidden, hc }, stackalloc[] { Config.Eps });
                else
                    step.BeginFused(GraphFusion.HcScatter, stackalloc[] { stream, block, context }, stackalloc long[] { p.Hidden, hc });
            }
            int w = step.Op(GraphOp.Scale, stackalloc[] { step.Op(GraphOp.Sigmoid, step.Op(GraphOp.Scale, stackalloc[] { context }, default, stackalloc[] { 1f / hc })) },
                default, stackalloc[] { 2f });
            int scaled = Outer(step, block, p.Hidden, step.Reshape(w, 1, hc, rows), hc, rows);
            int result = step.Op(GraphOp.Add, stream, step.Reshape(scaled, p.StreamFloats, rows));
            if (region) step.EndFused(stackalloc[] { result });
            return result;
        }

        /// <summary>The final mixer is the output norm (qwen4exp has no output_norm).</summary>
        protected override int EmitStreamOutput(GraphStep step, int stream)
            => HcMix(step, stream, step.Rows, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", null, out _);

        /// <summary>The PLE table's rows are gathered on the host; the accelerator never binds it.</summary>
        protected override bool IsHostOnlyWeight(string name) => name == PleTable;

        protected override bool ShouldLoadWeight(GgufTensorInfo info)
            => !info.Name.StartsWith(Qwen4HuggingFaceCheckpoint.PleShardPrefix, StringComparison.Ordinal) && base.ShouldLoadWeight(info);

        /// <summary>DFlash2's encoder was trained on each tapped residual averaged over the hc streams
        /// (Qwen4ExpModel.DFlash.cs).</summary>
        protected override int EmitCaptureRow(GraphStep step, int stream)
        {
            PleSpec p = Ple;
            int rows = step.Rows;
            long n = p.Hidden, width = p.StreamFloats;
            const long f = sizeof(float);
            int sum = step.View2(stream, n, rows, width * f, 0);
            for (int c = 1; c < p.Hc; c++)
                sum = step.Op(GraphOp.Add, sum, step.View2(stream, n, rows, width * f, c * n * f));
            return step.Op(GraphOp.Scale, stackalloc[] { sum }, default, stackalloc[] { 1f / p.Hc });
        }

        protected override int EmitLayerPrologue(GraphStep step, int layer, int stream)
        {
            PleSpec p = Ple;
            return p.IsPle[layer] ? EmitPle(step, layer, stream) : stream;
        }

        // ---------------------------------------------------------------- hyper-connections

        /// <summary>The grouped norm, low-rank gate and stream mean: [n, rows], with the inject [hc, rows] when
        /// <paramref name="inject"/> is named.</summary>
        private int HcMix(GraphStep step, int stream, int rows, string norm, string down, string up, string inject,
            out int injected, string packedDownInject = null)
        {
            PleSpec p = Ple;
            int hc = p.Hc;
            long n = p.Hidden, width = p.StreamFloats;
            int xn = GroupedNorm(step, stream, rows, norm);
            // The adjacent Q8_0 rows share one activation quantization when a single product serves both outputs.
            bool packedDecode = _useCudaPackedHcDecode && step.IsDecode && !step.RecurrentSnapshots && rows == 1;
            bool packedVerify = step.IsVerification && (
                _useCudaPackedHcVerify && step.Sequences == 2 && rows is >= 4 and <= 8
                || _useCudaPackedHcSoloVerify && CudaCausalDFlashVerify && step.Sequences == 1 && rows is >= 2 and <= 5);
            int projection = packedDownInject != null && (packedDecode || packedVerify) ? step.MatMul(packedDownInject, xn) : -1;
            int rank = p.HcLowRank;
            long projectionStride = (rank + hc) * sizeof(float);
            int downProduct;
            if (projection >= 0)
                downProduct = step.View2(projection, rank, rows, projectionStride, 0);
            else if (packedDownInject != null)
                downProduct = step.MatMulRows(packedDownInject, 0, rank, xn);
            else
                downProduct = step.MatMul(down, xn);
            int lo = step.Op(GraphOp.Silu, step.Op(GraphOp.Scale, stackalloc[] { downProduct }, default, stackalloc[] { 1f / hc }));
            bool thinQ6 = (rows == 1 ? _cudaThinQ6HcUp : (rows is 2 or 4) && _cudaThinQ6HcUpBatched)
                && _backend == BackendType.GgmlCuda && CanUseHcDecodeRegion(step)
                && Mesh.IsSingleDevice && LayerSplitGroup == null && LayerPlacement == null && BonsaiHadamard == null
                && StepAdapter == null && ProductTapPrefixesForTests == null && Unscaled(up);
            if (thinQ6) step.BeginFused(GraphFusion.HcThinQ6Up, stackalloc[] { lo, step.Weight(up) });
            int gates = step.MatMul(up, lo);
            if (thinQ6) step.EndFused(stackalloc[] { gates });
            // A prompt chunk's block read mixes in one region a backend may run as one kernel (GraphFusion.HcMix), where the
            // whole read (GraphFusion.HcRead) does not; ip[2] = 1 is the output mixer's. On the GGML backends every width's
            // mix is one ggml_dsv4_hc_pre_gated node then (HcRegionsAtAnyWidth).
            bool region = (rows > 1 && inject != null) || HcRegionsAtAnyWidth(step);
            if (region) step.BeginFused(GraphFusion.HcMix, stackalloc[] { xn, gates }, stackalloc long[] { n, hc, inject == null ? 1 : 0 });
            int gated = step.Op(GraphOp.Mul, xn, step.Op(GraphOp.Sigmoid, gates));
            const long f = sizeof(float);
            int mixed = step.View2(gated, n, rows, width * f, 0);
            for (int c = 1; c < hc; c++)
                mixed = step.Op(GraphOp.Add, mixed, step.View2(gated, n, rows, width * f, c * n * f));
            mixed = step.Op(GraphOp.Scale, stackalloc[] { mixed }, default, stackalloc[] { 1f / hc });
            if (region) step.EndFused(stackalloc[] { mixed });
            // The first consumers scale contiguous rows in both views, and CUDA's fused scatter reads the row stride.
            if (packedDownInject != null)
                injected = projection >= 0 ? step.View2(projection, hc, rows, projectionStride, rank * f)
                    : step.MatMulRows(packedDownInject, rank, hc, xn);
            else
                injected = inject != null ? step.MatMul(inject, xn) : -1;
            return mixed;
        }

        /// <summary>RMS norm of each stream of x [hc·n, rows], times the [hc·n] gammas of <paramref name="weight"/>. On the GGML
        /// backends the gammas multiply the [n, hc, rows] norm as [n, hc] (llama.cpp's grouped norm), so a backend that fuses
        /// a norm with its multiply runs one kernel (ggml-metal's NORM_MUL; a reshape between them kept them two, 160 kernels
        /// a decode step).</summary>
        private int GroupedNorm(GraphStep step, int x, int rows, string weight)
        {
            PleSpec p = Ple;
            bool prepared = CanPrepareHcScatterNorm(step);
            if (prepared)
                step.BeginFused(GraphFusion.HcNorm, stackalloc[] { x, step.Weight(weight) },
                    stackalloc long[] { p.Hidden, p.Hc }, stackalloc[] { Config.Eps });
            int perStream = step.Op(GraphOp.RmsNorm, stackalloc[] { step.Reshape(step.Cont(x), p.Hidden, p.Hc, rows) }, default, stackalloc[] { Config.Eps });
            // The gammas as a leaf of that shape: a reshape node between the norm and its multiply kept ggml-cuda from fusing them.
            int normed = IsGgmlBackend
                ? step.Reshape(step.Op(GraphOp.Mul, perStream, step.WeightAs(weight, p.Hidden, p.Hc)), p.StreamFloats, rows)
                : step.Op(GraphOp.Mul, step.Reshape(perStream, p.StreamFloats, rows), step.Weight(weight));
            if (prepared) step.EndFused(stackalloc[] { normed });
            return normed;
        }

        /// <summary>The hyper-connection mix and scatter open their regions at every width: on the GGML backends, whose
        /// graph builder lowers an unserved region to upstream ggml's ggml_dsv4_hc_pre_gated / ggml_dsv4_hc_post nodes
        /// (a decode step's 82 mixes and scatters were ~600 sigmoid, multiply, add and scale kernels on Metal), and on
        /// executors that fuse regions at any width.</summary>
        private bool HcRegionsAtAnyWidth(GraphStep step) => step.RegionsAtAnyWidth || IsGgmlBackend;

        /// <summary>x [n, rows] times each row's [hc] weights: [n, hc, rows], each element the one product x[m] * w[c]. As a
        /// one-term product (a [1, n, rows] by [1, hc, rows] mul_mat) instead of hc copies of x and a multiply: ggml-metal
        /// runs it as one kernel (Qwen4ExpModel's scatter).</summary>
        private static int Outer(GraphStep step, int x, long n, int weights, int hc, int rows)
            => step.Op(GraphOp.MulMat, step.Reshape(x, 1, n, rows), step.Reshape(weights, 1, hc, rows));

        /// <summary>x [n, 1, rows] as [n, hc, rows] (hc copies along the stream axis).</summary>
        private static int Streams(GraphStep step, int x, int hc)
        {
            int all = x;
            for (int c = 1; c < hc; c++)
                all = step.Op(GraphOp.Concat, [all, x], [1]);
            return all;
        }

        // ---------------------------------------------------------------- PLE

        private GgmlPleUvaTable _pleUva;

        private int EmitPleEmbedding(GraphStep step, int layer)
        {
            bool batchedDecode = step.IsDecode && step.Rows == step.Sequences && step.Rows is >= 2 and <= 16;
            bool batchedPrefill = UseCudaPleUvaPrefill && !step.IsDecode && step.Sequences > 1
                && step.Rows is >= 2 and <= 1024 && _pleHint == null;
            if (_pleUva != null && step.Degree == 1 && !step.RecurrentSnapshots && _plePrefetch == null
                && (batchedDecode || batchedPrefill))
            {
                var ids = new int[step.Rows * Ple.Heads];
                void Refill()
                {
                    HashPleRows(step, layer, ids);
                    _huggingFacePleTable.ValidateIds(ids);
                }
                Refill();
                int input = step.InputI32(ids, ids.Length);
                step.RefillOnAdvance(input, () => { Refill(); return true; });
                step.BeginFused(GraphFusion.PleUvaLookup, stackalloc[] { input }, stackalloc[] { _pleUva.Id });
                // The registered table supplies this result on CUDA. The native builder rejects an unserved region.
                int result = step.Op(GraphOp.Cast, stackalloc[] { input }, stackalloc long[] { GraphFormat.F32 });
                step.EndFused(stackalloc[] { result });
                return result;
            }

            bool usePacked = PackedPlePrefillForTests ?? (UsePackedPlePrefill && step.Rows >= 32 && step.CanUseDeviceByteLookup);
            if (usePacked && !step.IsDecode && !step.RecurrentSnapshots && step.Rows > 1
                && _huggingFacePleTable is { SupportsPackedRows: true } hostTable)
            {
                int[] packed = GatherPleRows(step, layer, PleRowFormat.Fp8).Fp8Words;
                int decoded = step.InputByteLookup(packed, hostTable.Fp8Lookup, Ple.Hidden, step.Rows, out int input);
                step.RefillOnAdvance(input, () =>
                {
                    int[] now = GatherPleRows(step, layer, PleRowFormat.Fp8).Fp8Words;
                    if (!ReferenceEquals(now, packed)) Array.Copy(now, packed, packed.Length);
                    return true;
                });
                return decoded;
            }

            const int iq4Nl = (int)GgmlTensorType.IQ4_NL;
            if (UsePackedGgufPle && !step.IsDecode && !step.RecurrentSnapshots && step.Rows >= 32
                && step.CanUseDeviceIq4NlLookup && _huggingFacePleTable == null && Ple.Hidden % 256 == 0 && Ple.HeadDim % 32 == 0
                && _quantWeights.TryGetValue(PleTable, out QuantizedWeight table)
                && table.GgmlType == iq4Nl && table.Ne0 == Ple.HeadDim)
            {
                byte[] packed = GatherPleRows(step, layer, PleRowFormat.Iq4Nl).Iq4NlBytes;
                int input = step.InputQuantizedRows(packed, iq4Nl, Ple.Hidden, step.Rows);
                int[] indices = new int[step.Rows];
                for (int i = 0; i < indices.Length; i++) indices[i] = i;
                step.RefillOnAdvance(input, () =>
                {
                    byte[] now = GatherPleRows(step, layer, PleRowFormat.Iq4Nl).Iq4NlBytes;
                    if (!ReferenceEquals(now, packed)) Array.Copy(now, packed, packed.Length);
                    return true;
                });
                return step.Op(GraphOp.GetRows, input, step.ConstantInputI32(indices, indices.Length));
            }

            bool prompt = !step.IsDecode && !step.RecurrentSnapshots;
            if (ReadsPleRowsBehindTheStep(step) && !(prompt && PleExplicitReadDisabled))
            {
                if (prompt) return step.InputLate(BeginPromptPleRows(step, layer), Ple.Hidden, step.Rows);
                int rows = step.InputLate(BeginPleRows(step, layer), Ple.Hidden, step.Rows);
                step.RefillOnAdvance(rows, () =>
                {
                    step.BindLate(rows, BeginPleRows(step, layer));
                    return true;
                });
                return rows;
            }
            float[] gathered = GatherPleRows(step, layer).Floats;
            int embedded = step.InputF32(gathered, Ple.Hidden, step.Rows);
            bool refillInPlace = UseCudaPleRefill && _backend == BackendType.GgmlCuda && _huggingFacePleTable != null && step.IsDecode;
            step.RefillOnAdvance(embedded, () =>
            {
                float[] now = GatherPleRows(step, layer, destination: refillInPlace ? gathered : null).Floats;
                if (!ReferenceEquals(now, gathered)) Array.Copy(now, gathered, gathered.Length);
                return true;
            });
            return embedded;
        }

        /// <summary>ggml_metal runs what is ahead of the n-gram layer while a step's rows are read.</summary>
        private bool ReadsPleRowsBehindTheStep(GraphStep step)
            => _backend == BackendType.GgmlMetal && step.TakesLateInputs && _quantWeights.ContainsKey(PleTable) && !PleRowsFirstForTests;

        private int EmitPle(GraphStep step, int layer, int stream)
        {
            PleSpec p = Ple;
            int rows = step.Rows, hc = p.Hc;
            long n = p.Hidden, width = p.StreamFloats;
            const long f = sizeof(float);

            // The layers before this one go in the graph before anything that reads the rows. A ggml graph is put together from
            // its results, depth first: without this the rows' key product came first and the whole step waited for the rows.
            if (ReadsPleRowsBehindTheStep(step)) step.Effect(stream);
            int embedded = EmitPleEmbedding(step, layer);
            int key = step.MatMul(LayerName(layer, "ple_key.weight"), embedded), value = step.MatMul(LayerName(layer, "ple_value.weight"), embedded);   // [width, rows], [n, rows]
            int taps = step.TensorWeight(step.Replicated(PleTaps(layer)), width, p.ConvKernel);
            int history = p.ConvHistory;
            // What is behind the products, of a prompt's rows on ggml_metal: one region (some twenty kernels over all the streams).
            int[] region = null;
            if (_backend == BackendType.GgmlMetal && !step.RecurrentSnapshots && rows > SmallChunkRows && history > 0 && step.Degree == 1)
            {
                region = [stream, key, value, step.Weight(LayerName(layer, "ple_norm_key.weight")), step.Weight(LayerName(layer, "ple_norm_query.weight")),
                    step.Weight(LayerName(layer, "ple_norm_conv.weight")), taps, .. new int[step.Sequences]];
                var ip = new long[4 + step.Sequences];
                (ip[0], ip[1], ip[2], ip[3]) = (n, hc, p.ConvKernel, p.Ngram);
                for (int s = 0; s < step.Sequences; s++)
                    (region[7 + s], ip[4 + s]) = (step.State(((PleGdnState)step.SequenceState(s, layer)).PleConv, GraphFormat.F32, width, history), step.Counts[s]);
                step.BeginFused(GraphFusion.NgramLayer, region, ip, stackalloc[] { Config.Eps, PleScoreFloor });
            }
            key = GroupedNorm(step, key, rows, LayerName(layer, "ple_norm_key.weight"));
            int query = GroupedNorm(step, stream, rows, LayerName(layer, "ple_norm_query.weight"));
            // s = key_c · query_c / sqrt(n) per stream; gate = sigmoid(sign(s) sqrt(max(|s|, floor))).
            int dot = step.Op(GraphOp.SumRows, step.Reshape(step.Op(GraphOp.Mul, key, query), n, hc, rows));   // [1, hc, rows]
            int score = step.Op(GraphOp.Scale, stackalloc[] { dot }, default, stackalloc[] { 1f / MathF.Sqrt(n) });
            int magnitude = step.Op(GraphOp.Sqrt, step.Op(GraphOp.Sqr, score));
            int root = step.Op(GraphOp.Sqrt, stackalloc[] { step.Op(GraphOp.Clamp, stackalloc[] { magnitude }, default, stackalloc[] { PleScoreFloor, float.MaxValue }) });
            int sign = step.Op(GraphOp.Div, score, step.Op(GraphOp.Clamp, stackalloc[] { magnitude }, default, stackalloc[] { float.Epsilon * 1e8f, float.MaxValue }));
            int gate = step.Op(GraphOp.Sigmoid, step.Op(GraphOp.Mul, sign, root));                     // [1, hc, rows]
            int gated = step.Reshape(Outer(step, value, n, gate, hc, rows), width, rows);

            // The causal depthwise conv over [history | rows], taps n-gram positions apart, then silu.
            int normed = GroupedNorm(step, gated, rows, LayerName(layer, "ple_norm_conv.weight"));
            bool batched = UseCudaBatchedPleConv && _backend == BackendType.GgmlCuda && step.Degree == 1 && step.IsDecode
                && !step.RecurrentSnapshots && !AnyExpertLayerOffloaded() && history > 0 && rows == step.Sequences && rows is >= 2 and <= 16;
            for (int s = 0; batched && s < step.Sequences; s++) batched = step.Counts[s] == 1 && step.First[s] == s;
            int[] batchedInputs = null;
            if (batched)
            {
                batchedInputs = new int[4 + rows];
                batchedInputs[0] = normed;
                batchedInputs[1] = gated;
                batchedInputs[2] = stream;
                batchedInputs[3] = taps;
                for (int s = 0; s < rows; s++)
                    batchedInputs[s + 4] = step.State(((PleGdnState)step.SequenceState(s, layer)).PleConv, GraphFormat.F32, width, history);
                step.BeginFused(GraphFusion.BatchedPleConv, batchedInputs, stackalloc long[] { p.Ngram });
            }
            int[] convParts = TakesPrefillRowJoin(step) ? new int[step.Sequences] : null;
            int conv = -1;
            for (int s = 0; s < step.Sequences; s++)
            {
                int count = step.Counts[s];
                var state = (PleGdnState)step.SequenceState(s, layer);
                int rowsOf = step.Sequences == 1 ? normed : step.View2(normed, width, count, width * f, step.First[s] * width * f);
                int padded = rowsOf, past = 0;
                if (history > 0)
                {
                    past = batched ? batchedInputs[s + 4] : region != null ? region[7 + s] : step.State(state.PleConv, GraphFormat.F32, width, history);
                    padded = step.Op(GraphOp.Concat, [past, rowsOf], [1]);   // [width, history + count]
                }
                int sum = -1;
                for (int k = 0; k < p.ConvKernel; k++)
                {
                    long back = (long)(p.ConvKernel - 1 - k) * p.Ngram;
                    int shifted = step.View2(padded, width, count, width * f, (history - back) * width * f);
                    int term = step.Op(GraphOp.Mul, shifted, step.View2(taps, width, 1, width * f, k * width * f));
                    sum = sum < 0 ? term : step.Op(GraphOp.Add, sum, term);
                }
                int part = step.Op(GraphOp.Silu, sum);
                // A verify window leaves the live history alone: the commit sets it from the window's conv history.
                bool keep = step.RecurrentSnapshots && count > 1;
                if (history > 0 && !keep)
                    step.Effect(step.Op(GraphOp.Cpy, step.View2(padded, width, history, width * f, (long)count * width * f), past));
                else if (history > 0)
                {
                    EnsureVerifyBuffers(state, count, step, s);
                    int all = step.State(state.PleConvHistory, GraphFormat.F32, width, history + state.SnapshotCapacity);
                    step.Effect(step.Op(GraphOp.Cpy, padded, step.View2(all, width, history + count, width * f, 0)));
                }
                if (convParts != null) convParts[s] = part;
                else conv = conv < 0 ? part : step.Op(GraphOp.Concat, [conv, part], [1]);
            }
            if (convParts != null) conv = JoinSequenceRows(step, convParts);
            int result = step.Op(GraphOp.Add, stream, step.Op(GraphOp.Add, gated, conv));
            if (batched || region != null) step.EndFused(stackalloc[] { result });
            return result;
        }

        /// <summary>ple_conv1d [kernel, hc·n] (one weight per channel and tap) as tap rows on the device.</summary>
        private Tensor PleTaps(int layer)
        {
            if (_pleTaps.TryGetValue(layer, out Tensor taps)) return taps;
            float[] rowsByTap = _pleTapRows.Remove(layer, out float[] read) ? read : ReadPleTapRows(layer);
            taps = CreateFloatTensor(rowsByTap, Ple.ConvKernel, Ple.StreamFloats);
            _pleTaps[layer] = taps;
            return taps;
        }

        /// <summary>Every owned PLE layer's tap rows, read while the conv weights' host copies exist: residency may
        /// release them (ggml_cuda with host-served experts did, and the first graph read a null pointer).</summary>
        protected override void PrepareLoadedWeights()
        {
            ReadHyperConnectionsAsQ8_0();
            RequantizeDraftExperts();
            base.PrepareLoadedWeights();
            if ((_useCudaPackedHcDecode || _useCudaPackedHcVerify) && _backend == BackendType.GgmlCuda && Mesh.IsSingleDevice)
                PackCudaHyperConnectionInputs();
            PrepareCudaQ6GreedyScreen();
            PleSpec p = Ple;
            for (int l = 0; l < Config.NumLayers; l++)
            {
                string name = LayerName(l, "ple_conv1d.weight");
                if (p.IsPle[l] && (_weights.ContainsKey(name) || _quantWeights.ContainsKey(name)))
                    _pleTapRows[l] = ReadPleTapRows(l);
            }
        }

        private const string Q6GreedyScreenWeight = "output_q6_greedy_screen.weight";
        private bool _q6GreedyScreenPrepared;

        private void PrepareCudaQ6GreedyScreen()
        {
            if (Environment.GetEnvironmentVariable("TS_GGML_CUDA_Q6_GREEDY_SCREEN") != "1"
                || _backend != BackendType.GgmlCuda || !Mesh.IsSingleDevice || LayerSplitGroup != null
                || LayerPlacement != null || AnyExpertLayerOffloaded() || BonsaiHadamard != null
                || !_quantWeights.TryGetValue("output.weight", out var output) || !output.HasHostData
                || output.GgmlType != (int)GgmlTensorType.Q6_K || output.Ne0 != 2048 || output.Ne1 != 248320
                || output.Scale != 1f || _quantWeights.ContainsKey(Q6GreedyScreenWeight))
                return;

            long bytes = GgmlBasicOps.Q6GreedyScreenBytes();
            if (bytes == 0) return;
            IntPtr packed = IntPtr.Zero;
            try
            {
                packed = QuantizedWeight.AllocateBuffer(bytes);
                if (packed == IntPtr.Zero || !GgmlBasicOps.PackQ6GreedyScreen(output.Data, output.RawBytes, packed, bytes))
                    return;
                _quantWeights.Add(Q6GreedyScreenWeight, new QuantizedWeight(packed, bytes, (int)GgmlTensorType.I8, bytes, 1));
                packed = IntPtr.Zero;
                _q6GreedyScreenPrepared = true;
            }
            catch (OutOfMemoryException)
            {
                // The optional plane can be omitted while the original output weight remains usable.
            }
            finally
            {
                if (packed != IntPtr.Zero) QuantizedWeight.FreeBuffer(packed);
            }
        }

        protected override bool TryEmitUnmaskedGreedyHead(GraphStep step, int logits, out int ids)
        {
            ids = -1;
            if (!_q6GreedyScreenPrepared || !step.IsDecode || step.RecurrentSnapshots || step.Rows != 1
                || step.Sequences != 1 || step.Rank >= 0 || StepAdapter != null || ProductTapPrefixesForTests != null
                || _quantWeights[Q6GreedyScreenWeight].DevicePreloadTooLarge)
                return false;
            step.BeginFused(GraphFusion.Q6ScreenedGreedy, stackalloc[] { logits, step.Weight(Q6GreedyScreenWeight) });
            ids = step.Op(GraphOp.TopK, stackalloc[] { logits }, stackalloc long[] { 1, 1 });
            step.EndFused(stackalloc[] { ids });
            return true;
        }

        /// <summary>Hyper-connection down/inject pairs <see cref="PackCudaHyperConnectionInputs"/> bound as one (0: none packed).</summary>
        internal int PackedHyperConnectionPairsForTests { get; private set; }

        private void PackCudaHyperConnectionInputs()
        {
            PleSpec p = Ple;
            int packedCount = 0;
            string[] parts = ["attn", "ffn"];
            for (int layer = 0; layer < Config.NumLayers; layer++)
            foreach (string part in parts)
            {
                string prefix = LayerName(layer, $"hc_{part}_");
                string down = prefix + "down.weight", inject = prefix + "inject.weight";
                if (!_quantWeights.TryGetValue(down, out var downWeight) || !_quantWeights.TryGetValue(inject, out var injectWeight)
                    || downWeight.GgmlType != GraphFormat.Q8_0 || downWeight.Ne0 != p.StreamFloats || downWeight.Ne1 != p.HcLowRank
                    || injectWeight.Ne1 != p.Hc || downWeight.Scale != 1.0f || injectWeight.Scale != 1.0f
                    || !QuantizedWeight.TryCreateConcatenatedView(out var packed, downWeight, injectWeight))
                    continue;
                _quantWeights.Add(prefix + "down_inject.weight", packed);
                _quantWeights.Remove(down);
                _quantWeights.Remove(inject);
                downWeight.Dispose();
                injectWeight.Dispose();
                packedCount++;
            }
            PackedHyperConnectionPairsForTests = packedCount;
            if (packedCount > 0)
                Console.WriteLine($"  Qwen4 CUDA packed hyper-connections: {packedCount} adjacent Q8_0 down/inject pairs.");
        }

        /// <summary>A hyper-connection mixer's down or up matrix (a layer's attn / ffn mixers, the output's, the MTP head's).</summary>
        internal static bool IsHyperConnectionMatrix(string name)
            => name.Contains("hc_", StringComparison.Ordinal)
               && (name.EndsWith("_down.weight", StringComparison.Ordinal) || name.EndsWith("_up.weight", StringComparison.Ordinal));

        /// <summary>
        /// TS_Q4E_HC_Q8=1 (Strata's default read, STRATA_HC_Q8): the BF16 down and up matrices of the hyper-connection
        /// mixers, which every token reads whole (1.26 GB on Flash Next), become Q8_0 copies made once at load (0.67 GB),
        /// whatever the backend. It changes the arithmetic (Strata: mean KL 0.0007 against the BF16 read), so it is
        /// opt-in; files that store these matrices as Q8_0 already (Unsloth's UD packs) are unchanged.
        /// </summary>
        private unsafe void ReadHyperConnectionsAsQ8_0()
        {
            if (!Qwen4ExpFormat.HcQ8) return;
            var names = new List<string>();
            foreach (var (name, w) in _quantWeights)
                if (IsHyperConnectionMatrix(name) && w.GgmlType == WeightRequant.GgmlTypeBf16 && w.HasHostData && w.Ne0 % 32 == 0)
                    names.Add(name);
            if (names.Count == 0) return;
            var copies = new QuantizedWeight[names.Count];
            System.Threading.Tasks.Parallel.For(0, names.Count, i =>
            {
                QuantizedWeight w = _quantWeights[names[i]];
                long bytes = WeightRequant.Q8_0Bytes(w.Ne1, w.Ne0);
                IntPtr dst = QuantizedWeight.AllocateBuffer(bytes);
                WeightRequant.Bf16ToQ8_0((ushort*)w.Data, (byte*)dst, w.Ne1, w.Ne0);
                copies[i] = new QuantizedWeight(dst, bytes, WeightRequant.GgmlTypeQ8_0, w.Ne0, w.Ne1);
            });
            long before = 0, after = 0;
            for (int i = 0; i < names.Count; i++)
            {
                QuantizedWeight w = _quantWeights[names[i]];
                before += w.RawBytes;
                after += copies[i].RawBytes;
                _quantWeights[names[i]] = copies[i];
                w.Dispose();
            }
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  Hyper-connection matrices read as Q8_0 (TS_Q4E_HC_Q8=1): {names.Count} BF16 matrices, {before / 1e9:F2} -> {after / 1e9:F2} GB a token."));
        }

        /// <summary>
        /// TS_Q4E_MTP_EXPERTS (the CUDA preset's q2_0, Strata's read): the MTP draft layer's 512 routed experts in another
        /// ggml type, requantized once at load through ggml's own quantizer (the shared Q8_0 head's 2,550 MiB of experts
        /// as 675 MiB of Q2_0, which a draft step reads a tenth as much of, and which the trunk's expert tiers keep). Drafts
        /// only: the verify decides every token.
        /// </summary>
        /// <summary>Tests load the draft layer's experts in another type than TS_Q4E_MTP_EXPERTS names (this flow only).</summary>
        internal static readonly System.Threading.AsyncLocal<int?> DraftExpertTypeForTests = new();

        /// <summary>The ggml type the draft layer's routed experts are held in (-1: no draft layer).</summary>
        internal int DraftExpertType
            => _stackedExpertWeights != null && _stackedExpertWeights.TryGetValue(LayerName(Config.NumLayers, "ffn_gate_exps.weight"), out var s) ? s.GgmlType : -1;

        private unsafe void RequantizeDraftExperts()
        {
            int type = DraftExpertTypeForTests.Value ?? WeightRequant.MtpExpertType();
            if (type < 0 || DraftLayerCount == 0 || _stackedExpertWeights == null) return;
            var watch = System.Diagnostics.Stopwatch.StartNew();
            long before = 0, after = 0;
            foreach (string part in new[] { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" })
            {
                string name = LayerName(Config.NumLayers, part + ".weight");
                if (!_stackedExpertWeights.TryGetValue(name, out StackedExpertWeights stack) || stack.GgmlType == type || stack.Data == IntPtr.Zero)
                    continue;
                long rows = stack.PerExpertNe1 * stack.NumExperts, srcRow = stack.TotalRawBytes / rows;
                IntPtr src = stack.Data;
                IntPtr aligned = WeightRequant.Requantize(
                    (r0, n, buffer) => Buffer.MemoryCopy((void*)(src + (nint)(r0 * srcRow)), (void*)buffer, n * srcRow, n * srcRow),
                    stack.GgmlType, stack.PerExpertNe0, rows, type, out long bytes);
                if (aligned == IntPtr.Zero)
                {
                    Console.WriteLine($"  {name}: ggml cannot quantize to {(GgmlTensorType)type} here; kept as stored.");
                    continue;
                }
                // The model frees owned stacks as host buffers.
                IntPtr owned = QuantizedWeight.AllocateBuffer(bytes);
                Buffer.MemoryCopy((void*)aligned, (void*)owned, bytes, bytes);
                System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aligned);
                var requantized = new StackedExpertWeights(owned, type, stack.PerExpertNe0, stack.PerExpertNe1, stack.NumExperts, bytes,
                    isExternalView: false, ownerToken: null, ownedBuffer: owned);
                string baseName = name[..^".weight".Length];
                long perExpert = bytes / stack.NumExperts;
                for (int e = 0; e < stack.NumExperts; e++)
                {
                    string expert = $"{baseName}.{e}.weight";
                    if (_quantWeights.Remove(expert, out QuantizedWeight old)) old.Dispose();
                    _quantWeights[expert] = QuantizedWeight.CreateExternalView(owned + (nint)(e * perExpert), perExpert, type,
                        stack.PerExpertNe0, stack.PerExpertNe1, requantized);
                }
                _stackedExpertWeights[name] = requantized;
                if (stack.OwnedBuffer != IntPtr.Zero) QuantizedWeight.FreeBuffer(stack.OwnedBuffer);
                before += stack.TotalRawBytes;
                after += bytes;
            }
            if (after > 0)
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  MTP experts as {(GgmlTensorType)type}: {before / 1048576.0:F0} -> {after / 1048576.0:F0} MiB in {watch.Elapsed.TotalSeconds:F1} s (TS_Q4E_MTP_EXPERTS)."));
        }

        private float[] ReadPleTapRows(int layer)
        {
            PleSpec p = Ple;
            string name = LayerName(layer, "ple_conv1d.weight");
            long width = p.StreamFloats;
            int kernel = p.ConvKernel;
            var raw = new float[width * kernel];
            if (_weights.TryGetValue(name, out Tensor w))
                Array.Copy(w.GetElementsAsFloat((int)w.ElementCount()), raw, raw.Length);
            else if (_quantWeights.TryGetValue(name, out QuantizedWeight q) && q.Data != IntPtr.Zero)
                NativeDequant.DequantizeToFloat32(q.GgmlType, q.Data, raw, 0, raw.Length);
            else
                throw new NotSupportedException($"{Config.Architecture}: {name} is missing or has no host copy.");
            var rowsByTap = new float[raw.Length];
            for (long c = 0; c < width; c++)
                for (int k = 0; k < kernel; k++)
                    rowsByTap[k * width + c] = raw[c * kernel + k];
            return rowsByTap;
        }

        /// <summary>This step's PLE rows, [rows, n]: each sequence's n-gram hashes over its history and its rows (the
        /// history then advances), gathered from the host table.</summary>
        private const int PleExplicitReadMinRows = 1024;
        private byte[] _plePackedRows, _plePrefetchPackedRows;

        /// <summary>A prompt chunk's rows gathered while the chunk before it computed (<see cref="PrepareNextPrefillChunk"/>):
        /// the hashes it was gathered for and the rows, read on a worker.</summary>
        private sealed record PlePrefetch(int Start, int[] Ids, Task<PleRows> Rows);
        private enum PleRowFormat { Float, Fp8, Iq4Nl }

        private readonly record struct PleRows(float[] Floats = null, int[] Fp8Words = null, byte[] Iq4NlBytes = null)
        {
            public PleRowFormat Format => Fp8Words != null ? PleRowFormat.Fp8
                : Iq4NlBytes != null ? PleRowFormat.Iq4Nl : PleRowFormat.Float;
        }

        private (int[] Tokens, int Start)? _pleHint;
        private (int[] Ids, PleRows Rows)? _pleLast;
        private PlePrefetch _plePrefetch;

        /// <summary>Prompt chunks that took the rows gathered while the chunk before them computed.</summary>
        internal long PlePrefetchHitsForTests { get; private set; }

        /// <summary>Test seam: gather every chunk's rows in place.</summary>
        internal bool PlePrefetchDisabled { get; set; }

        /// <summary>Test seam: run either input representation on small CPU prompt steps.</summary>
        internal bool? PackedPlePrefillForTests { get; set; }

        internal bool? CoalescePlePrefillForTests { get; set; }
        private long _coalescedPleReads, _coalescedPleRowsSaved;
        internal long CoalescedPleReadsForTests => Interlocked.Read(ref _coalescedPleReads);
        internal long CoalescedPleRowsSavedForTests => Interlocked.Read(ref _coalescedPleRowsSaved);

        /// <summary>Test seam: fault a prompt's rows through the mapping instead of reading them explicitly.</summary>
        internal bool PleExplicitReadDisabled { get; set; }

        /// <summary>Test seam: read every step's rows before the step starts.</summary>
        internal bool PleRowsFirstForTests { get; set; }

        /// <summary>The scheduler names the next chunk of a prompt (its tokens from <paramref name="startPos"/>): when the
        /// chunk being gathered ends there, its PLE rows are read on a worker while this one computes (a 4096-token
        /// chunk's 65K table rows took 0.26 s of an M5 Pro's prompt step, beside 3.9 s of compute).</summary>
        public override void PrepareNextPrefillChunk(int[] tokens, int startPos)
        {
            if (PlePrefetchDisabled || tokens == null || tokens.Length < 2
                || (_huggingFacePleTable == null && !_quantWeights.ContainsKey(PleTable))) return;
            _pleHint = ((int[])tokens.Clone(), startPos);
        }

        /// <summary>The table's rows of a prompt's step stay in their file, and its graph starts without them.</summary>
        public override bool TakesPromptHeads => _backend == BackendType.GgmlMetal && _quantWeights.ContainsKey(PleTable) && GgmlMetalStepKernels.Available
            && !PlePrefetchDisabled && !PleRowsFirstForTests;

        /// <summary>
        /// The rows of a prompt's first step can be read only once the prompt is known, and without them the device computes no more
        /// than the first layer: an M5 Pro waited 88 ms for those of 2,500 tokens of new text and 176 ms for 4,096. An eighth of a
        /// step, a round of some 200 ms, runs ahead while the others' rows are read. Every round streams each expert's weights, 50 ms
        /// there: a first step with fewer new tokens than half of one stays whole, since its rows take no longer, and tokens that would
        /// have a round of their own at the prompt's end go first instead.
        /// </summary>
        public override int PromptHeadTokens(IReadOnlyList<int> prompt, int start, int first, int step)
        {
            int head = Math.Clamp(first / 8 / 32 * 32, step / 16, step / 8), last = first < step ? 0 : (prompt.Count - start) % step;
            if (first < step / 2 || head <= SmallChunkRows || NewTextTokens(prompt, start, first) < step / 2) return 0;
            return last > head && last <= 3 * head ? last : head;
        }

        /// <summary>About how many of <paramref name="count"/> tokens of <paramref name="prompt"/> from <paramref name="start"/> need rows
        /// that no recent text left in memory, by a sample of 64.</summary>
        private int NewTextTokens(IReadOnlyList<int> prompt, int start, int count)
        {
            PleSpec p = Ple;
            int samples = Math.Min(64, count);
            var text = new int[p.Ngram];
            var rows = new int[p.Ngram * p.Heads];
            var ids = new int[samples * p.Heads];
            for (int i = 0; i < samples; i++)
            {
                int at = start + (int)((long)i * count / samples);
                for (int k = 0, place = at - text.Length + 1; k < text.Length; k++, place++) text[k] = place < 0 ? p.Eos : prompt[place];
                PleGdnState.Hash(p, [], text, 0, text.Length, rows);
                rows.AsSpan(rows.Length - p.Heads).CopyTo(ids.AsSpan(i * p.Heads));
            }
            QuantizedWeight table = _quantWeights[PleTable];
            int kept = TensorSharp.GGML.HostTableRead.RowsInMemory(table.Data, NativeDequant.RowSize(table.GgmlType, table.Ne0), ids);
            return (int)((long)(ids.Length - kept) * count / ids.Length);
        }

        /// <summary>The rows read explicitly into a packed buffer (row i at i * row bytes); 0 to read the mapping.</summary>
        private static unsafe long ReadPleRowsPacked(QuantizedWeight table, int[] ids, long rowBytes, ref byte[] buffer)
        {
            long need = ids.Length * rowBytes;
            if (need > int.MaxValue) return 0;
            if (buffer == null || buffer.Length < need)
                buffer = GC.AllocateUninitializedArray<byte>((int)need, pinned: true);
            var packed = (IntPtr)System.Runtime.CompilerServices.Unsafe.AsPointer(ref buffer[0]);
            return GgmlBasicOps.HostReadRows(table.Data, rowBytes, ids, packed) ? (long)packed : 0;
        }

        private void HashPleRows(GraphStep step, int layer, int[] ids)
        {
            int[] tokens = StepTokens;
            if (tokens == null || tokens.Length != step.Rows)
                throw new InvalidOperationException($"{Config.Architecture}: the PLE layer needs the step's {step.Rows} tokens.");
            for (int s = 0; s < step.Sequences; s++)
            {
                var state = (PleGdnState)step.SequenceState(s, layer);
                state.HashRows(tokens, step.First[s], step.Counts[s], step.Starts[s], ids);
            }
            // The rows' rotary positions, for the QSA layers after this one (a block's pooled key turns at its first cell's).
            for (int s = 0; s < step.Sequences; s++)
            {
                int seq = s;
                ((PleGdnState)step.SequenceState(s, layer)).RecordPositions(step.Starts[s], step.Counts[s], i => step.RowPosition(seq, i));
            }
        }

        /// <summary>The last decode or verify step's rows, read while its graph is made and runs.</summary>
        private TensorSharp.GGML.HostTableRead _pleRead;

        /// <summary>
        /// Starts reading a decode or verify step's rows: its graph starts without them and takes them where it first needs them. A
        /// verify window of 8 tokens reads 128 rows from pages scattered over 11.5 GB; for text that is new, half of them are not in
        /// the page cache, and the device waited 1.0 ms (the median on an M5 Pro) for a step of 24, or 3 ms for the windows of four
        /// requests, where the step read them first.
        /// </summary>
        private TensorSharp.GGML.HostTableRead BeginPleRows(GraphStep step, int layer)
        {
            var ids = new int[(long)step.Rows * Ple.Heads];
            HashPleRows(step, layer, ids);
            _pleRead?.Dispose();
            _pleRead = null;
            _plePromptRead?.Dispose();   // up to 34 MB of rows, taken by a step that ended
            _plePromptRead = null;
            return _pleRead = ReadPleTable(ids);
        }

        private TensorSharp.GGML.HostTableRead ReadPleTable(int[] ids, TensorSharp.GGML.HostTableRead after = null)
        {
            QuantizedWeight table = _quantWeights[PleTable];
            return new TensorSharp.GGML.HostTableRead(table.Data, NativeDequant.RowSize(table.GgmlType, table.Ne0), table.GgmlType,
                (int)Ple.HeadDim, ids, after);
        }

        /// <summary>The rows of the last prompt step, and those of the chunk hinted to come after it, read behind them.</summary>
        private TensorSharp.GGML.HostTableRead _plePromptRead;
        private (int Start, int[] Ids, TensorSharp.GGML.HostTableRead Read)? _plePromptAhead;

        /// <summary>
        /// Starts reading a prompt step's rows, which its graph takes where it first needs them, and then those of the hinted next
        /// chunk (<see cref="PrepareNextPrefillChunk"/>), which that chunk's step takes. New text finds few of its rows in memory:
        /// the device had waited 7 ms for those of 66 tokens and 30-50 for those of 390 (M5 Pro).
        /// </summary>
        private TensorSharp.GGML.HostTableRead BeginPromptPleRows(GraphStep step, int layer)
        {
            var ids = new int[(long)step.Rows * Ple.Heads];
            HashPleRows(step, layer, ids);
            TensorSharp.GGML.HostTableRead read = null;
            if (_plePromptAhead is { } ahead)
            {
                _plePromptAhead = null;
                // The hinted chunk or its start (the scheduler may hold a prompt's last token back), on the same history.
                if (step.Sequences == 1 && step.Starts[0] == ahead.Start && ids.Length <= ahead.Ids.Length
                    && ids.AsSpan().SequenceEqual(ahead.Ids.AsSpan(0, ids.Length)))
                {
                    read = ahead.Read;
                    PlePrefetchHitsForTests++;
                }
                else ahead.Read.Dispose();
            }
            read ??= ReadPleTable(ids);
            _plePromptRead?.Dispose();
            _plePromptRead = read;
            if (step.Sequences == 1 && _pleHint is { } hint && hint.Start == step.Starts[0] + step.Counts[0])
            {
                _pleHint = null;
                var next = new int[(long)hint.Tokens.Length * Ple.Heads];
                ((PleGdnState)step.SequenceState(0, layer)).PeekRows(hint.Tokens, hint.Start, next);
                _plePromptAhead = (hint.Start, next, ReadPleTable(next, after: read));
            }
            return read;
        }

        private PleRows GatherPleRows(GraphStep step, int layer, PleRowFormat format = PleRowFormat.Float, float[] destination = null)
        {
            PleSpec p = Ple;
            var ids = new int[(long)step.Rows * p.Heads];
            HashPleRows(step, layer, ids);
            // A step of several ranks is emitted once a rank, and again where it finds no plan (its signature, then its recording).
            if (_pleLast is { } last && last.Rows.Format == format && last.Ids.AsSpan().SequenceEqual(ids)) return last.Rows;
            PleRows embedded = TakePrefetchedPleRows(step, ids, format)
                ?? ReadPleInput(ids, format, ref _plePackedRows, !step.IsDecode && !step.RecurrentSnapshots && step.Rows > step.Sequences, destination);
            _pleLast = (ids, embedded);
            if (step.Sequences == 1 && _pleHint is { } hint && hint.Start == step.Starts[0] + step.Counts[0])
            {
                // The history now ends with this chunk: hash the next one as it will be, and read its rows meanwhile.
                _pleHint = null;
                var next = new int[(long)hint.Tokens.Length * p.Heads];
                ((PleGdnState)step.SequenceState(0, layer)).PeekRows(hint.Tokens, hint.Start, next);
                _plePrefetch?.Rows.Wait();
                _plePrefetch = new PlePrefetch(hint.Start, next, Task.Run(() => ReadPleInput(next, format, ref _plePrefetchPackedRows, prefill: true)));
            }
            return embedded;
        }

        /// <summary>The prefetched rows when this step is the hinted chunk or its start (the scheduler may hold a
        /// prompt's last token back), on the same history; null otherwise (a stale prefetch is dropped).</summary>
        private PleRows? TakePrefetchedPleRows(GraphStep step, int[] ids, PleRowFormat format)
        {
            PlePrefetch prefetch = _plePrefetch;
            if (prefetch == null) return null;
            _plePrefetch = null;
            PleRows rows = prefetch.Rows.Result;
            if (rows.Format != format || step.Sequences != 1 || step.Starts[0] != prefetch.Start || ids.Length > prefetch.Ids.Length
                || !ids.AsSpan().SequenceEqual(prefetch.Ids.AsSpan(0, ids.Length)))
                return null;
            PlePrefetchHitsForTests++;
            if (ids.Length == prefetch.Ids.Length) return rows;
            int n = checked(step.Rows * Ple.Hidden);
            return format switch
            {
                PleRowFormat.Fp8 => new PleRows(Fp8Words: rows.Fp8Words.AsSpan(0, n / sizeof(int)).ToArray()),
                PleRowFormat.Iq4Nl => new PleRows(Iq4NlBytes: rows.Iq4NlBytes.AsSpan(0, rows.Iq4NlBytes.Length / prefetch.Ids.Length * ids.Length).ToArray()),
                _ => new PleRows(rows.Floats.AsSpan(0, n).ToArray()),
            };
        }

        private PleRows ReadPleInput(int[] ids, PleRowFormat format, ref byte[] packedBuffer, bool prefill, float[] destination = null)
        {
            var plan = prefill && (CoalescePlePrefillForTests ?? CoalescePlePrefill) ? PleRowPlan.TryCreate(ids) : null;
            int[] readIds = plan?.UniqueIds ?? ids;
            if (plan != null)
            {
                Interlocked.Increment(ref _coalescedPleReads);
                Interlocked.Add(ref _coalescedPleRowsSaved, ids.Length - readIds.Length);
            }
            if (format == PleRowFormat.Fp8)
            {
                int[] words = _huggingFacePleTable.ReadPackedRows(readIds, ids.Length);
                plan?.Expand(words, Ple.HeadDim / sizeof(int));
                return new PleRows(Fp8Words: words);
            }
            if (format == PleRowFormat.Iq4Nl)
            {
                QuantizedWeight table = _quantWeights[PleTable];
                int rowBytes = checked((int)NativeDequant.RowSize(table.GgmlType, table.Ne0));
                byte[] bytes = ReadPackedGgufPleRows(table, readIds, rowBytes, ids.Length);
                plan?.Expand(bytes, rowBytes);
                return new PleRows(Iq4NlBytes: bytes);
            }
            float[] rows = _huggingFacePleTable != null
                ? _huggingFacePleTable.ReadRows(readIds, destination, ids.Length)
                : ReadPleRows(readIds, ref packedBuffer, ids.Length);
            plan?.Expand(rows, Ple.HeadDim);
            return new PleRows(rows);
        }

        private unsafe byte[] ReadPackedGgufPleRows(QuantizedWeight table, int[] ids, int rowBytes, int outputRows)
        {
            byte[] result = GC.AllocateUninitializedArray<byte>(checked(outputRows * rowBytes));
            fixed (byte* destination = result)
            {
                if (table.IsFileBacked && outputRows >= PleExplicitReadMinRows && !PleExplicitReadDisabled
                    && GgmlBasicOps.HostReadRows(table.Data, rowBytes, ids, (IntPtr)destination))
                    return result;

                nint dst = (nint)destination;
                void Row(int i)
                {
                    byte* source = (byte*)table.Data + (long)ids[i] * rowBytes;
                    Buffer.MemoryCopy(source, (byte*)dst + (long)i * rowBytes, rowBytes, rowBytes);
                }

                if (table.IsFileBacked && ids.Length > 1)
                    Parallel.For(0, ids.Length, Row);
                else
                    for (int i = 0; i < ids.Length; i++) Row(i);
            }
            return result;
        }

        /// <summary>The table rows of <paramref name="ids"/>, dequantized, [ids, head dim].</summary>
        private unsafe float[] ReadPleRows(int[] ids, ref byte[] packedBuffer, int outputRows)
        {
            PleSpec p = Ple;
            var embedded = new float[(long)outputRows * p.HeadDim];
            if (_quantWeights.TryGetValue(PleTable, out QuantizedWeight table))
            {
                int type = table.GgmlType, dim = p.HeadDim;
                long rowBytes = NativeDequant.RowSize(type, table.Ne0);
                // A row the page cache lacks is a read from disk: a prompt's rows are read explicitly and packed (one
                // pread each on the native I/O team; as faults a 4096-token chunk's 65K rows took 1.1-3.1 s on an M5
                // Pro), and the rows are dequantized concurrently, so a decode's 16 faults overlap (Qwen4ExpModel.Ple).
                long packed = table.IsFileBacked && outputRows >= PleExplicitReadMinRows && !PleExplicitReadDisabled
                    ? ReadPleRowsPacked(table, ids, rowBytes, ref packedBuffer) : 0;
                long source = packed != 0 ? packed : (long)table.Data;
                fixed (float* dst = embedded)
                {
                    long dstA = (long)dst;
                    void Row(int i) => NativeDequant.DequantizeToFloat32Native(type, (IntPtr)(source + (packed != 0 ? i : ids[i]) * rowBytes),
                        (IntPtr)(dstA + (long)i * dim * sizeof(float)), dim);
                    if (ids.Length > 1 && (table.IsFileBacked || ids.Length >= 16 * p.Heads))
                        Parallel.For(0, ids.Length, Row);
                    else
                        for (int i = 0; i < ids.Length; i++) Row(i);
                }
            }
            else
            {
                Tensor dense = _weights[PleTable];
                for (long i = 0; i < ids.Length; i++)
                {
                    using Tensor row = dense.Narrow(0, ids[i], 1);
                    Array.Copy(row.GetElementsAsFloat(p.HeadDim), 0, embedded, i * p.HeadDim, p.HeadDim);
                }
            }
            return embedded;
        }

        /// <summary>A PLE layer's sequence state: the recurrence's, the PLE conv history [history, hc·n] and the
        /// n-gram history (the last n-1 tokens and the position after them, as floats in a tensor so copies,
        /// snapshots and prefix checkpoints carry it; a host mirror serves the hashing).</summary>
        private sealed class PleGdnState : DeviceGdnState
        {
            /// <summary>The per-op verify window restores the recurrence only, not the PLE conv and n-gram histories.</summary>
            protected internal override bool SupportsVerify => false;

            private readonly PleSpec _p;
            private readonly Tensor[] _graphTensors;
            private readonly int[] _tokens, _undoTokens;
            private int _count, _next;
            private bool _stale;
            // The history before the last hashed step: a step's emission may run more than once (a retry, or a ranked step's
            // signature pass and its recording), and each must hash with the history as of its start.
            private int _undoCount, _undoNext, _lastStart = -1;
            // The rotary position (T, H, W) of the last PositionRing cells, by cell modulo the ring: QSA rotates a block's
            // pooled key at its first cell's position, which an earlier step may have written (media cells and the text
            // after them do not sit at their cell index). Entry: [cell, t, h, w], cell -1 where none.
            internal const int PositionRing = 64;
            private readonly int[] _ring = new int[4 * PositionRing];

            public PleGdnState(IAllocator allocator, IGraphExecutor executor, Func<Tensor, IntPtr> hostPointer,
                int convRows, int channels, int vHeads, int dv, int dk, PleSpec p, int backingRows, bool replaysVerifyPrefix)
                : base(allocator, executor, hostPointer, convRows, channels, vHeads, dv, dk, backingRows, replaysVerifyPrefix)
            {
                _p = p;
                _tokens = new int[p.Ngram - 1];
                _undoTokens = new int[p.Ngram - 1];
                PleConv = new Tensor(allocator, DType.Float32, Math.Max(1, p.ConvHistory), p.StreamFloats);
                PleTokens = new Tensor(allocator, DType.Float32, 2 + p.Ngram - 1 + 4 * PositionRing);
                if (base.GraphTensors is { } graph) _graphTensors = [.. graph, PleConv];
                ResetPle();
            }

            public Tensor PleConv { get; }
            public Tensor PleTokens { get; }
            /// <summary>A verify window's [history | rows] conv input (the commit's source), with room for the
            /// verify capacity.</summary>
            public Tensor PleConvHistory { get; private set; }
            private int[] _verifyTokens = Array.Empty<int>();

            /// <summary>The PLE history stays with the conv history it is sized beside (<paramref name="keepInPlaceBuffers"/>).</summary>
            protected internal override void ReleaseSpecBuffers(bool keepInPlaceBuffers)
            {
                base.ReleaseSpecBuffers(keepInPlaceBuffers);
                if (keepInPlaceBuffers) return;
                Free(PleConvHistory);
                PleConvHistory = null;
            }

            protected internal override long SpecBufferBytes => base.SpecBufferBytes + (PleConvHistory?.Storage.ByteLength ?? 0);

            internal override bool EnsureSpecBuffers(int rows, int initialCapacity)
            {
                bool grown = base.EnsureSpecBuffers(rows, initialCapacity);
                if (!grown && PleConvHistory != null) return false;
                Free(PleConvHistory);
                PleConvHistory = new Tensor(PleConv.Allocator, DType.Float32, Math.Max(1, _p.ConvHistory) + SnapshotCapacity, _p.StreamFloats);
                if (!grown) NoteBindingsChanged();   // a kept step that binds the history advances no more
                return true;
            }

            /// <summary>A verify kept <paramref name="kept"/> rows: the n-gram history as of the window's start, advanced
            /// by those rows (0: the history before the window).</summary>
            public new void CommitVerify(int kept)
            {
                ReadTokens();
                int start = _lastStart;
                _count = _undoCount;
                _next = _undoNext;
                Array.Copy(_undoTokens, _tokens, _tokens.Length);
                if (kept > 0) Advance(_verifyTokens, 0, Math.Min(kept, _verifyTokens.Length), start);
                _lastStart = -1;
                WriteTokens();
            }

            public override void Reset()
            {
                base.Reset();
                ResetPle();
            }

            /// <summary>The token history is host-only (graphs never bind it), so rewriting it drops nothing.</summary>
            public override bool ResetInPlace()
            {
                if (!_host)
                {
                    Reset();
                    return true;
                }
                if (!base.ResetInPlace()) return false;
                ClearInPlace(PleConv);
                ResetTokenHistory();
                return true;
            }

            private void ResetPle()
            {
                if (PleConv == null) return;   // the base constructor resets before this one ran
                Clear(PleConv);
                ResetTokenHistory();
            }

            protected internal override int CachedResetTargetCount => _host ? base.CachedResetTargetCount + 1 : 0;

            protected internal override (Tensor Tensor, bool ClearHost) CachedResetTarget(int index)
                => index == base.CachedResetTargetCount ? (PleConv, true) : base.CachedResetTarget(index);

            protected internal override void ResetHostMetadata() => ResetTokenHistory();

            private void ResetTokenHistory()
            {
                _count = _next = 0;
                ClearRing();
                _stale = false;
                _lastStart = -1;
                WriteTokens();
            }

            protected internal override IEnumerable<Tensor> HostTensors => Concat(base.HostTensors);

            protected internal override IEnumerable<Tensor> CheckpointTensors => Concat(base.CheckpointTensors);

            private IEnumerable<Tensor> Concat(IEnumerable<Tensor> first)
            {
                foreach (Tensor t in first) yield return t;
                yield return PleConv;
                yield return PleTokens;
            }

            protected internal override unsafe void CopyFrom(RecurrentState source)
            {
                base.CopyFrom(source);
                var other = (PleGdnState)source;
                foreach (var (from, to) in new[] { (other.PleConv, PleConv), (other.PleTokens, PleTokens) })
                {
                    if (!_host)
                    {
                        Ops.Copy(to, from);
                        continue;
                    }
                    long bytes = to.ElementCount() * sizeof(float);
                    Buffer.MemoryCopy((void*)_hostPointer(from), (void*)_hostPointer(to), bytes, bytes);
                    Invalidate(to);
                }
                _stale = true;
                _lastStart = -1;
            }

            protected internal override bool CopyFromInPlace(RecurrentState source)
            {
                if (!_host)
                {
                    CopyFrom(source);
                    return true;
                }
                if (!base.CopyFromInPlace(source)) return false;
                var other = (PleGdnState)source;
                CopyInPlace(other.PleConv, PleConv);
                CopyInPlace(other.PleTokens, PleTokens);
                _stale = true;
                _lastStart = -1;
                return true;
            }

            protected internal override Tensor[] GraphTensors => _graphTensors;

            /// <summary>The token history lives on the host only.</summary>
            protected internal override unsafe void AfterDeviceCopy(RecurrentState source)
            {
                base.AfterDeviceCopy(source);
                var other = (PleGdnState)source;
                long bytes = PleTokens.ElementCount() * sizeof(float);
                Buffer.MemoryCopy((void*)_hostPointer(other.PleTokens), (void*)_hostPointer(PleTokens), bytes, bytes);
                Invalidate(PleTokens);
                _stale = true;
                _lastStart = -1;
            }

            protected internal override void OnHostWritten()
            {
                base.OnHostWritten();
                if (_host) Invalidate(PleConv);
                _stale = true;
                _lastStart = -1;
            }

            /// <summary>Hash rows [first, first + count) of <paramref name="tokens"/> (positions from
            /// <paramref name="start"/>) into <paramref name="ids"/> (heads fastest), then advance the history:
            /// Qwen4ExpModel.ComputePleRows's rule, with this sequence's history.</summary>
            /// <remarks>Rows hashed at <paramref name="start"/> again, however many: the ones before never ran (a step traced twice, or
            /// one whose graph found no device memory and which runs again narrower), so they follow the history from before them.
            /// Asked for the same count as well, a verify declined for lack of memory left its window's tokens in the history, and the
            /// plain step in its place hashed its row, and part of the next one, as if nothing came before.</remarks>
            public void HashRows(int[] tokens, int first, int count, int start, int[] ids)
            {
                ReadTokens();
                if (start == _lastStart)
                {
                    _count = _undoCount;
                    _next = _undoNext;
                    Array.Copy(_undoTokens, _tokens, _tokens.Length);
                }
                else
                {
                    _undoCount = _count;
                    _undoNext = _next;
                    Array.Copy(_tokens, _undoTokens, _tokens.Length);
                }
                _lastStart = start;
                Hash(_p, History(start), tokens, first, count, ids);
                _verifyTokens = tokens.AsSpan(first, count).ToArray();
                Advance(tokens, first, count, start);
                WriteTokens();
            }

            /// <summary>The last tokens before <paramref name="start"/>, none where the sequence was not there.</summary>
            private int[] History(int start) => _next == start ? _tokens[.._count] : [];

            /// <summary>The ids rows [first, first + count) hash to behind <paramref name="before"/>, the text's last tokens.</summary>
            public static void Hash(PleSpec p, int[] before, int[] tokens, int first, int count, int[] ids)
            {
                int ngram = p.Ngram, eos = p.Eos;
                List<int> hist = [.. Enumerable.Repeat(eos, Math.Max(0, ngram - 1 - before.Length)), .. before];
                var ctx = new long[ngram];
                for (int i = 0; i < count; i++)
                {
                    ctx[0] = tokens[first + i];
                    bool cut = false;
                    for (int s = 1; s < ngram; s++)
                    {
                        long tok;
                        if (cut)
                        {
                            tok = eos;
                        }
                        else if (i - s >= 0)
                        {
                            tok = tokens[first + i - s];
                        }
                        else
                        {
                            int back = s - i, idx = hist.Count - back;
                            tok = back > 0 && idx >= 0 && idx < hist.Count ? hist[idx] : eos;
                        }
                        ctx[s] = tok;
                        if (tok == eos) cut = true;
                    }
                    for (int g = 2; g <= ngram; g++)
                    {
                        ulong mixed = (ulong)ctx[0] * p.Multipliers[0];
                        for (int j = 1; j < g; j++) mixed ^= (ulong)ctx[j] * p.Multipliers[j];
                        int baseHead = (g - 2) * p.HeadsPerNgram;
                        for (int hh = 0; hh < p.HeadsPerNgram; hh++)
                        {
                            int h = baseHead + hh;
                            ids[(long)(first + i) * p.Heads + h] = (int)(mixed % p.VocabSizes[h] + p.Offsets[h]);
                        }
                    }
                }
            }

            private void ClearRing()
            {
                Array.Clear(_ring);   // (the last request's positions too, though no cell finds them behind a -1)
                for (int i = 0; i < PositionRing; i++) _ring[4 * i] = -1;
            }

            /// <summary>Record the rotary positions of cells [start, start + count) (the last PositionRing of them).</summary>
            public void RecordPositions(int start, int count, Func<int, (int T, int H, int W)> position)
            {
                ReadTokens();
                for (int i = Math.Max(0, count - PositionRing); i < count; i++)
                {
                    int cell = start + i, e = 4 * (cell % PositionRing);
                    (int t, int h, int w) = position(i);
                    _ring[e] = cell; _ring[e + 1] = t; _ring[e + 2] = h; _ring[e + 3] = w;
                }
                WriteTokens();
            }

            /// <summary>The rotary position an earlier step recorded for <paramref name="cell"/>, if it is still in the ring.</summary>
            public bool TryPositionOf(int cell, out (int T, int H, int W) position)
            {
                ReadTokens();
                int e = 4 * (cell % PositionRing);
                position = (_ring[e + 1], _ring[e + 2], _ring[e + 3]);
                return _ring[e] == cell;
            }

            /// <summary>The ids of <paramref name="tokens"/> at <paramref name="start"/> after the history as it is now (a
            /// prompt chunk that will follow; nothing advances).</summary>
            public void PeekRows(int[] tokens, int start, int[] ids)
            {
                ReadTokens();
                Hash(_p, History(start), tokens, 0, tokens.Length, ids);
            }

            /// <summary>The last n-1 tokens after rows [first, first + count) at <paramref name="start"/> (after the
            /// history's when the rows continue it).</summary>
            private void Advance(int[] tokens, int first, int count, int start)
            {
                var all = new List<int>(_p.Ngram - 1 + count);
                if (_next == start) for (int i = 0; i < _count; i++) all.Add(_tokens[i]);
                for (int i = 0; i < count; i++) all.Add(tokens[first + i]);
                _count = Math.Min(_p.Ngram - 1, all.Count);
                for (int i = 0; i < _count; i++) _tokens[i] = all[all.Count - _count + i];
                _next = start + count;
            }

            private unsafe void WriteTokens()
            {
                int count = (int)PleTokens.ElementCount(), ring = 2 + _p.Ngram - 1;
                if (_host)
                {
                    // Host memory that no graph binds: written past the work the device still has queued (the last window's commit),
                    // which every step would wait for otherwise, and with no device copy to drop.
                    var values = new Span<float>((void*)TensorComputePrimitives.GetStoragePointer(PleTokens), count);
                    values[..ring].Clear();
                    Write(values);
                    return;
                }
                var v = new float[count];
                Write(v);
                PleTokens.SetElementsAsFloat(v);

                void Write(Span<float> to)
                {
                    to[0] = _count;
                    to[1] = _next;
                    for (int i = 0; i < _count; i++) to[2 + i] = _tokens[i];
                    for (int i = 0; i < _ring.Length; i++) to[ring + i] = _ring[i];
                }
            }

            private void ReadTokens()
            {
                if (!_stale) return;
                float[] v = PleTokens.GetElementsAsFloat((int)PleTokens.ElementCount());
                _count = (int)v[0];
                _next = (int)v[1];
                for (int i = 0; i < _count; i++) _tokens[i] = (int)v[2 + i];
                int ring = 2 + _p.Ngram - 1;
                for (int i = 0; i < _ring.Length; i++) _ring[i] = (int)v[ring + i];
                _stale = false;
            }

            public override void Dispose()
            {
                base.Dispose();
                Free(PleConv);
                Free(PleTokens);
                Free(PleConvHistory);
            }
        }

        protected override void ReleaseFamilyGraphResources()
        {
            _pleUva?.Dispose();
            _pleUva = null;
            base.ReleaseFamilyGraphResources();
        }

        public override void Dispose()
        {
            // A prefetch and a step's read take rows of the mapped table: they end before the mapping goes.
            try { _plePrefetch?.Rows.Wait(); } catch (AggregateException) { }
            _plePrefetch = null;
            _pleRead?.Dispose();
            _pleRead = null;
            _plePromptAhead?.Read.Dispose();
            _plePromptAhead = null;
            _plePromptRead?.Dispose();
            _plePromptRead = null;
            foreach (Tensor t in _pleTaps.Values) t.Dispose();
            _pleTaps.Clear();
            base.Dispose();
        }
    }
}
