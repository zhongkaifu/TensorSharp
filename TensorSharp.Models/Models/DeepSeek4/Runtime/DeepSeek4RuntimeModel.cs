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
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4 (GGUF <c>deepseek4</c>) on the shared decoder runtime (docs/design/deepseek-unified.md, stage S2): the text
    /// decoder of <see cref="DeepSeek4Model"/>'s engines as graph programs every executor plugin runs.
    /// <list type="bullet">
    /// <item><b>Hyper-connections</b> (<c>hc</c> streams of the hidden row): a block reads
    /// <c>mixes = hc_fn · rms(streams)</c>, its pre gate <c>sigmoid(mixes[0..hc) s0 + b) + eps</c>, its post gate
    /// <c>2 sigmoid(mixes[hc..2hc) s1 + b)</c> and the Sinkhorn-normalized stream mix (<c>ggml_dsv4_hc_comb</c>), collapses the
    /// streams by the pre gate (<c>ggml_dsv4_hc_pre</c>) and RMS-norms the row; its output joins the streams as
    /// <c>out · post + comb · streams</c> (<c>ggml_dsv4_hc_post</c>). The head mixes the streams with <c>output_hc_*</c>.</item>
    /// <item><b>Attention</b> (DeepSeek4RuntimeModel.Attention.cs): a low-rank query (<c>attn_q_a</c>, its norm, <c>attn_q_b</c>)
    /// with a weightless per-head RMS norm, one 512-wide K=V head (<c>attn_kv</c>, its norm), a NORM rotary on the last
    /// <c>rope.dimension_count</c> dims (raw layers at <c>rope.freq_base</c>; compressed layers at
    /// <c>compress_rope_freq_base</c> with YaRN), the sinks, the inverse rotary on the output and a grouped low-rank output
    /// (<c>attn_output_a</c> by group, <c>attn_output_b</c>). Every layer attends its raw window (<c>sliding_window</c>
    /// tokens); a CSA layer (compress ratio 4) also its indexer's top-k compressed rows, an HCA layer (ratio 128) every one.</item>
    /// <item><b>MoE</b>: sqrt(softplus) gating in F32, the top K by score plus <c>exp_probs_b</c> (hash-routed layers by
    /// <c>ffn_gate_tid2eid[token]</c>), weights the picked scores renormalized and scaled by <c>expert_weights_scale</c>,
    /// SwiGLU clamped at <c>swiglu_clamp_exp</c> / <c>swiglu_clamp_shexp</c>, plus the shared expert.</item>
    /// </list>
    /// Until the switch (stage S10) the descriptor builds the legacy model; tests build this one through
    /// <see cref="DeepSeek4Architecture.CreateRuntimeModel"/>.
    /// </summary>
    internal partial class DeepSeek4RuntimeModel : StandardDecoderModel
    {
        /// <summary>The family's name in messages.</summary>
        private protected virtual string Family => "DeepSeek V4 (shared decoder runtime)";

        private protected readonly int _hc;
        private protected readonly int _sinkhornIters;
        private protected readonly float _hcEps;
        private protected readonly int _headDim;
        private protected readonly int _ropeDims;
        private protected readonly int _qLora;
        private protected readonly int _oLora;
        private protected readonly int _oGroups;
        private protected readonly int _window;
        private protected readonly int[] _ratios;
        private protected readonly int _hashLayers;
        private protected readonly float[] _clampExp;

        /// <summary>Test seam: every layer's routed-expert SwiGLU clamp in place of the file's <c>swiglu_clamp_exp</c> (the
        /// synthetic fixtures' 10 never binds), for the models this flow loads; null keeps the file's.</summary>
        internal static readonly System.Threading.AsyncLocal<float?> RoutedExpertClampForTests = new();
        private protected readonly float[] _clampShared;
        private protected readonly float _expertWeightsScale;
        private protected readonly int _indexerHeads;
        private protected readonly int _indexerDim;
        private protected readonly int _indexerTopK;
        private protected readonly RotarySpec _ropeRaw;
        private protected readonly RotarySpec _ropeCompressed;

        /// <summary>Hash-routed layers' expert table [vocab, K] (<c>ffn_gate_tid2eid</c>), read at load: a row's experts by its
        /// token id.</summary>
        private readonly Dictionary<int, int[]> _tokenExperts = new();

        /// <summary>The hyper-connection scales (<c>hc_*_scale</c>, three each) on the host: they are ops' scalars.</summary>
        private protected readonly Dictionary<string, float[]> _hcScales = new();
        // A block's pre and post gate scales a column ([hc] of scale[0], [hc] of scale[1]), made once.
        private readonly Dictionary<string, float[]> _hcGateScales = new();

        internal DeepSeek4RuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, string draftModelPath = null)
            : this(ggufPath, backend, "deepseek4", tpDegree, tpGroup, layerSplitDegree)
        {
            int layers = Config.NumLayers;
            Refuse(Enumerable.Range(0, layers).FirstOrDefault(l => _ratios[l] is not (0 or CsaRatio or HcaRatio), -1) is var bad and >= 0
                    ? $"compress ratio {_ratios[bad]} on layer {bad} (V4 has 0, {CsaRatio} and {HcaRatio})"
                : _ratios.Take(layers).Contains(CsaRatio) && (_indexerHeads <= 0 || _indexerDim < _ropeDims || _indexerTopK <= 0)
                    ? $"a lightning indexer of {_indexerHeads} heads of {_indexerDim} and top-k {_indexerTopK}"
                : null);
            int csa = _ratios.Take(layers).Count(r => r == CsaRatio), hca = _ratios.Take(layers).Count(r => r == HcaRatio);
            Console.WriteLine($"Model: {Config.Architecture} ({Family}), Layers={layers} ({csa} CSA, {hca} HCA, {layers - csa - hca} raw), " +
                $"Hidden={Config.HiddenSize}, Heads={Config.NumHeads} of {_headDim} (one K=V head), q rank {_qLora}, output " +
                $"{_oGroups} groups of rank {_oLora}, Vocab={Config.VocabSize}");
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  Hyper-connections: {_hc} streams, Sinkhorn {_sinkhornIters}, eps {_hcEps}; window {_window}; indexer " +
                $"{_indexerHeads} heads of {_indexerDim}, top-k {_indexerTopK}; rotary {_ropeDims} dims (raw base {Config.RopeBase}, " +
                $"compressed base {_compressBase}{(_yarnFactor > 0 ? $", YaRN x{_yarnFactor}" : "")}); hash-routed layers {_hashLayers}"));

            // A drafter named for this load attaches after the placement, on the head's stage: the plan reserves it there.
            PlanPendingDraftModel(draftModelPath);
            InitializeDecoder(_headDim, _headDim, DecoderFingerprint());
            AttachDraftModel(draftModelPath);
            ClearPendingDraftModel();
        }

        /// <summary>
        /// What V4 and V4.1 read alike: the architecture, the hyper-connections, the one K=V head, the low-rank query and
        /// grouped output, the window, the compress ratios, the indexer, the MoE's clamps and scale, the raw and compressed
        /// rotary sets, the KV dtype rule and the tokenizer. The derived constructor checks its own ratios and topology, then
        /// calls <see cref="StandardDecoderModel.InitializeDecoder"/>.
        /// </summary>
        private protected DeepSeek4RuntimeModel(string ggufPath, BackendType backend, string architecture, int tpDegree,
            ITensorParallelGroup tpGroup, int layerSplitDegree)
            : base(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree)
        {
            string arch = _gguf.GetString("general.architecture") ?? architecture;
            if (arch != architecture)
            {
                Dispose();
                throw new NotSupportedException($"{Family} serves {architecture} checkpoints, not '{arch}'.");
            }
            Config = new ModelConfig { Architecture = arch };
            ParseBaseConfig();
            string a = arch + ".";
            int layers = Config.NumLayers;
            _hc = (int)_gguf.GetUint32(a + "hyper_connection.count", 4);
            _sinkhornIters = (int)_gguf.GetUint32(a + "hyper_connection.sinkhorn_iterations", 20);
            _hcEps = _gguf.GetFloat32(a + "hyper_connection.epsilon", 1e-6f);
            _headDim = (int)_gguf.GetUint32(a + "attention.key_length");
            _ropeDims = (int)_gguf.GetUint32(a + "rope.dimension_count");
            _qLora = (int)_gguf.GetUint32(a + "attention.q_lora_rank");
            _oLora = (int)_gguf.GetUint32(a + "attention.output_lora_rank");
            _oGroups = (int)_gguf.GetUint32(a + "attention.output_group_count");
            _window = (int)_gguf.GetUint32(a + "attention.sliding_window");
            _ratios = _gguf.GetInt32Array(a + "attention.compress_ratios") ?? Array.Empty<int>();
            _hashLayers = (int)_gguf.GetUint32(a + "hash_layer_count", 0);
            _clampExp = _gguf.GetFloatArray(a + "swiglu_clamp_exp") ?? Array.Empty<float>();
            _clampShared = _gguf.GetFloatArray(a + "swiglu_clamp_shexp") ?? _clampExp;
            if (RoutedExpertClampForTests.Value is float clamp) _clampExp = new[] { clamp };
            _expertWeightsScale = _gguf.GetFloat32(a + "expert_weights_scale", 1f);
            _indexerHeads = (int)_gguf.GetUint32(a + "attention.indexer.head_count", 0);
            _indexerDim = (int)_gguf.GetUint32(a + "attention.indexer.key_length", 0);
            _indexerTopK = (int)_gguf.GetUint32(a + "attention.indexer.top_k", 0);
            int valueDim = Config.ValueLength > 0 ? Config.ValueLength : _headDim;
            Refuse(
                _hc < 2 ? $"{_hc} hyper-connection streams (the runtime family needs 2 or more)"
                : _headDim <= 0 || valueDim != _headDim ? $"key width {_headDim} and value width {valueDim} (one K=V head)"
                : Config.NumKVHeads != 1 ? $"{Config.NumKVHeads} KV heads (one shared K=V head)"
                : _ropeDims <= 0 || _ropeDims > _headDim || (_ropeDims & 1) != 0 ? $"rotary over {_ropeDims} of {_headDim} dims"
                : _oGroups <= 0 || Config.NumHeads % _oGroups != 0 ? $"{Config.NumHeads} heads in {_oGroups} output groups"
                : _window <= 0 ? "no sliding window"
                : _ratios.Length < layers ? $"{_ratios.Length} compress ratios for {layers} layers"
                : null);

            // NORM (GPT-J pair) rotary of the last rope.dimension_count dims; the compressed layers' set carries YaRN, its
            // magnitude cancelled (dsv4_rope_attn_factor: attn_factor 1 / (1 + 0.1 ln(1 / freq_scale)), which rope_yarn
            // multiplies back).
            _ropeRaw = new RotarySpec(_ropeDims, neoX: false, Config.RopeBase);
            _yarnFactor = _gguf.GetFloat32(a + "rope.scaling.factor", 0f);
            _compressBase = _gguf.GetFloat32(a + "attention.compress_rope_freq_base", 10000f);
            if (_yarnFactor > 0f)
            {
                float freqScale = 1f / _yarnFactor;
                _ropeCompressed = new RotarySpec(_ropeDims, neoX: false, _compressBase, freqScale,
                    (int)_gguf.GetUint32(a + "rope.scaling.original_context_length", 0), extFactor: 1f,
                    attnFactor: 1f / (1f + 0.1f * MathF.Log(1f / freqScale)),
                    betaFast: _gguf.GetFloat32(a + "rope.scaling.yarn_beta_fast", 32f), betaSlow: _gguf.GetFloat32(a + "rope.scaling.yarn_beta_slow", 1f));
            }
            else
                _ropeCompressed = new RotarySpec(_ropeDims, neoX: false, _compressBase);

            // The KV caches are F16 on every executor, as the legacy engines' (design D7): q8_0 / q4_0 are refused with their
            // wording, an F32 request gets F16 with a notice.
            bool v41 = arch == "deepseek41";
            string legacyFamily = v41 ? "DeepSeek V4.1" : "DeepSeek V4";
            if (_kvCacheDtype.IsBlockQuantized())
            {
                Dispose();
                throw new NotSupportedException(DeepSeek4Architecture.BlockQuantizedKvCacheError(legacyFamily, _kvCacheDtype, v41));
            }
            if (_kvCacheDtype == KvCacheDtype.F32)
            {
                if (KvCacheDtypeConfig.IsExplicitlySet) Console.WriteLine(DeepSeek4Architecture.DescribeF32KvCacheRequest(legacyFamily));
                _kvCacheDtype = KvCacheDtype.F16;
            }

            ParseTokenizer();
        }

        private protected readonly float _yarnFactor;
        private protected readonly float _compressBase;

        /// <summary>Refuse the checkpoint (the model disposed) when <paramref name="problem"/> names a reason.</summary>
        private protected void Refuse(string problem)
        {
            if (problem == null) return;
            Dispose();
            throw new NotSupportedException($"{Family}: {problem}.");
        }

        /// <summary>The terms the decoder's identity (its graph caches, KV state) depends on.</summary>
        private protected virtual string DecoderFingerprint() => string.Create(CultureInfo.InvariantCulture,
            $"{Config.Architecture}|{Config.NumHeads}|{_headDim}|{_ropeDims}|{Config.Eps:R}|{Config.RopeBase:R}|{_compressBase:R}|{_yarnFactor:R}|" +
            $"{_hc}|{_sinkhornIters}|{_hcEps:R}|{_qLora}|{_oGroups}|{_oLora}|{_window}|{string.Join(",", _ratios.Take(Config.NumLayers))}|" +
            $"{_indexerHeads}|{_indexerDim}|{_indexerTopK}|{_hashLayers}|{_expertWeightsScale:R}");

        private const int CsaRatio = 4;
        private const int HcaRatio = 128;

        // ---------------------------------------------------------------- the runtime's hooks

        /// <summary>No per-op path: hyper-connections, the compressors and the K=V head run as graphs only.</summary>
        protected override bool RequiresGraphs => true;

        /// <summary>The raw layers' rotary (the graph's default; every layer's attention rotates in <see cref="EmitQueryKey"/>).</summary>
        protected override RotarySpec GraphRotary => _ropeRaw;

        protected override int StreamWidth => _hc * Config.HiddenSize;

        protected override int SlidingWindow(int layer) => _window;

        protected override bool ValueIsKey(int layer) => true;

        protected override string AttentionSinksWeight(int layer) => LayerName(layer, "attn_sinks.weight");

        protected override bool FusesQkv(int layer) => false;

        protected override string AttentionOutputWeight(int layer) => LayerName(layer, "attn_output_b.weight");

        protected override void RotateQueryKey(RankScope rank, int layer, ref Tensor q, ref Tensor k, TokenPositions positions)
            => throw new NotSupportedException($"{Family} runs whole-forward graphs only.");

        protected override string FingerprintExtras
            => $"|{Config.Architecture}|hc={_hc}|window={_window}|ratios={string.Join(",", _ratios.Take(Config.NumLayers))}";

        /// <summary>The hash layers' token table is read at load into <see cref="_tokenExperts"/> (I32, not a weight).</summary>
        protected override bool ShouldLoadWeight(GgufTensorInfo info)
            => !info.Name.EndsWith(".ffn_gate_tid2eid.weight", StringComparison.Ordinal) && base.ShouldLoadWeight(info);

        /// <summary>V4's float projections (the hyper-connection mixes and the router, F32) exact on ggml_cuda: there a product of
        /// 1-3 rows runs as F32 mat-vecs and one of 4 or more on TF32 tiles, so a request's arithmetic followed the number of
        /// requests sharing its step (the synthetic V4 batched 4 or 8 a step moved 2e-2 from the request alone, 2 a step none),
        /// and V4's outputs are step functions of these products (cache rounding, the indexer's and the router's top-k). Metal
        /// and Vulkan keep the products the legacy ran (V4's legacy kept F32 projections exact only for V4.1, so its frozen
        /// Metal outputs are those of the matrix kernels; whether to make them exact there too is a gate decision). V4.1 takes
        /// every float projection exact on every GGML GPU backend (<see cref="DeepSeek41RuntimeModel"/>).</summary>
        protected override bool ExactFloatRowProducts(string weight) => _backend == BackendType.GgmlCuda;

        /// <summary>
        /// F32 where the arithmetic is F32 (the legacy engines'): the hyper-connection mixers, the router, the compressors'
        /// position embeddings, every vector. The grouped output LoRA (<c>attn_output_a</c>, stored [group, rank, groups]) keeps
        /// its blocks as one matrix of rank x groups rows (split per group at load); F32 routed experts (the F32 fixture) are
        /// held as a stack all the same, so every executor's routed-expert product reads them.
        /// </summary>
        protected override bool IsQuantizedLinearWeight(GgufTensorInfo info)
        {
            string n = info.Name;
            if (n.EndsWith("_fn.weight", StringComparison.Ordinal) || n.EndsWith("ffn_gate_inp.weight", StringComparison.Ordinal)
                || n.EndsWith("_ape.weight", StringComparison.Ordinal) || info.Shape.Length < 2)
                return false;
            if (n.EndsWith("attn_output_a.weight", StringComparison.Ordinal) && info.Shape.Length == 3)
                return base.IsQuantizedLinearWeight(new GgufTensorInfo
                {
                    Name = n, Type = info.Type, Offset = info.Offset, Shape = new[] { info.Shape[0], info.Shape[1] * info.Shape[2] },
                });
            if (info.Type == GgmlTensorType.F32 && info.Shape.Length == 3 && n.Contains("_exps.", StringComparison.Ordinal))
                return true;
            return base.IsQuantizedLinearWeight(info);
        }

        protected override void PrepareLoadedWeights()
        {
            base.PrepareLoadedWeights();
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!OwnsLayer(l)) continue;
                SplitGroupedOutput(l);
                foreach (string part in new[] { "attn", "ffn" })
                {
                    string name = LayerName(l, $"hc_{part}_scale.weight");
                    _hcScales[name] = HostFloats(name, 3);
                }
                if (l < _hashLayers) _tokenExperts[l] = ReadTokenExperts(l);
            }
            if (HasHeadMixer) _headScale = HostFloats("output_hc_scale.weight", 1);
        }

        /// <summary>V4 mixes the streams for the head with its own gate (<c>output_hc_*</c>); V4.1 has none.</summary>
        private protected virtual bool HasHeadMixer => true;

        private float[] _headScale;

        private protected float[] HostFloats(string name, int atLeast)
        {
            if (!_weights.TryGetValue(name, out Tensor t))
                throw new NotSupportedException($"{Family}: {name} is missing.");
            float[] v = t.GetElementsAsFloat(checked((int)t.ElementCount()));
            if (v.Length < atLeast) throw new NotSupportedException($"{Family}: {name} holds {v.Length} values, not {atLeast}.");
            return v;
        }

        /// <summary>The group's rows of the grouped output LoRA as a weight of their own (<c>attn_output_a.{g}.weight</c>,
        /// [group dim, rank]): a quantized matrix's row blocks as views of its bytes, an F32 one's as copies.</summary>
        private static string GroupWeight(string name, int g) => name[..^".weight".Length] + $".{g}.weight";

        private void SplitGroupedOutput(int layer)
        {
            string name = LayerName(layer, "attn_output_a.weight");
            int groupDim = Config.NumHeads / _oGroups * _headDim;
            // ggml_cuda and direct CUDA, one device a stage: a quantized LoRA stays one weight (preloaded whole) for its one
            // batched product (EmitAttentionOutput); tensor-parallel ranks and the other backends take the groups as weights of
            // their own.
            if (_backend is BackendType.GgmlCuda or BackendType.Cuda && Mesh.TensorParallel <= 1 && _quantWeights.TryGetValue(name, out QuantizedWeight whole))
            {
                // The loader keeps a 3-D tensor's second extent only ([group dim, rank]) over all its bytes: as one matrix it is
                // [group dim, rank x groups] (the preload sizes the device tensor from these extents).
                long wholeRows = whole.RawBytes / NativeDequant.RowSize(whole.GgmlType, whole.Ne0);
                if (whole.Ne0 != groupDim || wholeRows != (long)_oLora * _oGroups)
                    throw new NotSupportedException($"{Family}: {name} is [{whole.Ne0}, {wholeRows} rows], not [{groupDim}, {_oLora} x {_oGroups}].");
                _quantWeights[name] = QuantizedWeight.CreateExternalView(whole.Data, whole.RawBytes, whole.GgmlType, whole.Ne0, wholeRows, whole);
                _groupedOutputOwners.Add(whole);
                _groupedOutputWhole.Add(layer);
                return;
            }
            if (_quantWeights.Remove(name, out QuantizedWeight q))
            {
                long rows = q.RawBytes / NativeDequant.RowSize(q.GgmlType, q.Ne0);
                if (q.Ne0 != groupDim || rows != (long)_oLora * _oGroups)
                    throw new NotSupportedException($"{Family}: {name} is [{q.Ne0}, {rows} rows], not [{groupDim}, {_oLora} x {_oGroups}].");
                long rowBytes = NativeDequant.RowSize(q.GgmlType, q.Ne0);
                for (int g = 0; g < _oGroups; g++)
                    _quantWeights[GroupWeight(name, g)] = QuantizedWeight.CreateExternalView(q.Data + (nint)(g * _oLora * rowBytes),
                        _oLora * rowBytes, q.GgmlType, q.Ne0, _oLora, q);
                _groupedOutputOwners.Add(q);
                return;
            }
            if (_weights.Remove(name, out Tensor t))
            {
                if (t.ElementCount() != (long)groupDim * _oLora * _oGroups)
                    throw new NotSupportedException($"{Family}: {name} holds {t.ElementCount()} values, not {groupDim} x {_oLora} x {_oGroups}.");
                float[] all = t.GetElementsAsFloat(checked((int)t.ElementCount()));
                for (int g = 0; g < _oGroups; g++)
                {
                    var part = new float[groupDim * _oLora];
                    Array.Copy(all, (long)g * part.Length, part, 0, part.Length);
                    _weights[GroupWeight(name, g)] = CreateFloatTensor(part, _oLora, groupDim);
                }
                t.Dispose();
                return;
            }
            throw new NotSupportedException($"{Family}: {name} is missing.");
        }

        private readonly List<QuantizedWeight> _groupedOutputOwners = new();

        /// <summary>The layers whose quantized grouped output LoRA stays one weight ([group dim, rank x groups]) for its one
        /// batched product (ggml_cuda and direct CUDA, no tensor parallelism).</summary>
        private readonly HashSet<int> _groupedOutputWhole = new();

        /// <summary>The hash layer's [vocab, K] expert ids (<c>ffn_gate_tid2eid</c>, I32).</summary>
        private unsafe int[] ReadTokenExperts(int layer)
        {
            string name = LayerName(layer, "ffn_gate_tid2eid.weight");
            if (!_gguf.Tensors.TryGetValue(name, out GgufTensorInfo info))
                throw new NotSupportedException($"{Family}: hash-routed layer {layer} has no {name}.");
            int k = ExpertsUsed;
            if (info.Type != GgmlTensorType.I32 || info.Shape.Length != 2 || (int)info.Shape[0] != k)
                throw new NotSupportedException($"{Family}: {name} is not I32 [{k}, vocab].");
            var ids = new int[checked((int)info.NumElements)];
            fixed (int* p = ids) _gguf.ReadTensorDataToNative(info, (IntPtr)p, ids.LongLength * sizeof(int));
            int experts = ExpertCount;
            if (Array.Exists(ids, e => e < 0 || e >= experts))
                throw new NotSupportedException($"{Family}: {name} names an expert outside 0..{experts - 1}.");
            return ids;
        }

        public override void Dispose()
        {
            base.Dispose();
            foreach (QuantizedWeight q in _groupedOutputOwners) q.Dispose();
            _groupedOutputOwners.Clear();
            _groupedOutputWhole.Clear();
        }

        // ---------------------------------------------------------------- hyper-connections

        /// <summary>The embedding's hc copies, stream c at elements [c·n, (c+1)·n) of a row.</summary>
        protected override int EmitStreamInput(GraphStep step, int embedded)
        {
            int stream = embedded;
            for (int c = 1; c < _hc; c++)
                stream = step.Op(GraphOp.Concat, stackalloc[] { stream, embedded }, stackalloc long[] { 0 });
            return stream;
        }

        /// <summary>The post gates and stream mix a block's input made, for its output (the context the runtime passes back).</summary>
        private protected readonly Dictionary<(GraphStep Step, int Context), (int Post, int Comb)> _hcContexts = new();
        private GraphStep _hcContextStep;

        protected override int EmitBlockInput(GraphStep step, int layer, int stream, BlockSite site, out int context)
        {
            int pre = HcGates(step, layer, stream, site, out context);
            int collapsed = HcPre(step, step.Reshape(step.Cont(stream), Config.HiddenSize, _hc, step.Rows), pre);   // [n, rows]
            return step.RmsNorm(collapsed, LayerName(layer, $"{(site == BlockSite.Mixer ? "attn" : "ffn")}_norm.weight"));
        }

        /// <summary>
        /// A block's gates from the streams entering it: returns its pre gate [hc, rows] (sigmoid(mixes[0..hc) s0 + b) + eps)
        /// and keeps its post gate and Sinkhorn stream mix for <see cref="EmitBlockOutput"/> under <paramref name="context"/>.
        /// </summary>
        private protected int HcGates(GraphStep step, int layer, int stream, BlockSite site, out int context)
        {
            string part = site == BlockSite.Mixer ? "attn" : "ffn";
            int rows = step.Rows, hc = _hc;
            int mixes = HcMixes(step, stream, LayerName(layer, $"hc_{part}_fn.weight"));                   // [(2 + hc) hc, rows]
            string scaleName = LayerName(layer, $"hc_{part}_scale.weight");
            int baseW = step.Weight(LayerName(layer, $"hc_{part}_base.weight"));
            const long f = sizeof(float);
            long width = (2 + hc) * hc;
            // The pre and post gates' logits (mixes [0, hc) and [hc, 2 hc)) together: each column times its gate's scale (the
            // same product as scaling each gate alone), its base added, one sigmoid; then pre = sigmoid + eps, post = 2 sigmoid.
            if (!_hcGateScales.TryGetValue(scaleName, out float[] gateScales))
            {
                float[] scale = _hcScales[scaleName];
                gateScales = new float[2 * hc];
                for (int i = 0; i < hc; i++) { gateScales[i] = scale[0]; gateScales[hc + i] = scale[1]; }
                _hcGateScales[scaleName] = gateScales;
            }
            int gates = step.Op(GraphOp.Mul, step.View2(mixes, 2 * hc, rows, width * f, 0), step.ConstantInputF32(gateScales, 2 * hc, 1));
            gates = step.Op(GraphOp.Sigmoid, step.Op(GraphOp.Add, gates, step.View2(baseW, 2 * hc, 1, 2 * hc * f, 0)));   // [2 hc, rows]
            int pre = step.Op(GraphOp.ScaleBias, stackalloc[] { step.View2(gates, hc, rows, 2 * hc * f, 0) }, default, stackalloc[] { 1f, _hcEps });
            int post = step.Op(GraphOp.Scale, stackalloc[] { step.View2(gates, hc, rows, 2 * hc * f, hc * f) }, default, stackalloc[] { 2f });
            int comb = HcComb(step, mixes, step.Weight(LayerName(layer, $"hc_{part}_scale.weight")), baseW);   // [hc, hc, rows]
            if (!ReferenceEquals(_hcContextStep, step))
            {
                _hcContextStep = step;
                _hcContexts.Clear();
            }
            context = comb;
            _hcContexts[(step, comb)] = (post, comb);
            return pre;
        }

        /// <summary>out · post + comb · streams.</summary>
        protected override int EmitBlockOutput(GraphStep step, int layer, int stream, BlockSite site, int context, int output)
        {
            if (!_hcContexts.TryGetValue((step, context), out var gates))
                throw new InvalidOperationException($"{Family} layer {layer}: no hyper-connection gates for the block's output.");
            int rows = step.Rows;
            long n = Config.HiddenSize;
            int mixed = HcPost(step, step.Cont(output), step.Reshape(step.Cont(stream), n, _hc, rows), gates.Post, gates.Comb);
            return step.Reshape(mixed, _hc * n, rows);
        }

        /// <summary>The head's mixer: pre = sigmoid(output_hc_fn · rms(streams) · s + b) + eps, the streams collapsed by it, then
        /// the output norm.</summary>
        protected override int EmitStreamOutput(GraphStep step, int stream)
            => step.RmsNorm(HeadCollapse(step, stream, "output_hc_fn.weight", "output_hc_base.weight", _headScale), "output_norm.weight");

        /// <summary><paramref name="fn"/> · rms(streams) (a weightless RMS norm over the whole [hc·n] row).</summary>
        private protected int HcMixes(GraphStep step, int stream, string fn)
        {
            int flat = step.Op(GraphOp.RmsNorm, stackalloc[] { step.Cont(stream) }, default, stackalloc[] { Config.Eps });
            return step.MatMul(fn, flat);
        }

        // ---------------------------------------------------------------- MoE

        protected override ExpertRouter MoeRouter(int layer)
            => new(GraphMoeGating.SqrtSoftplus, layer < _hashLayers ? null : LayerName(layer, "exp_probs_b.bias"),
                GivenRoutes: layer < _hashLayers, WeightScale: _expertWeightsScale is 0f ? 1f : _expertWeightsScale);

        /// <summary>ggml_cuda: ggml-cuda's fusions (its top-k MoE kernel, the GLU products, the experts' weighted sum) get the
        /// allocation dependencies they need in prompt steps too.</summary>
        protected override bool GgmlCudaBackendFusions => _backend == BackendType.GgmlCuda;

        /// <summary>ggml_cuda and direct CUDA: a pipelined prompt's chunks of 512 rows (a prompt step's most; the runtime's default
        /// is 256 on GGML, the 2,048-row prompt step on direct CUDA). A chunk's routed-expert products spread its rows over 384
        /// experts, top 6: at 256 rows a 4K V4.1 prompt ran 2,117 MMQ products (the legacy's 512-row ubatches 1,108) for 0.8 s more
        /// of them on its two busy stages (nsys, four A40s). On direct CUDA a chunk wider than the rings' 512-row step turned the
        /// pipeline off (the stages ran one after another: 472 tok/s on a 4K prompt over four A40s); in 512-row chunks 810, in
        /// 256-row chunks 704 (ForwardRefill, YOCO off).</summary>
        protected override int PipelinedPromptChunkRows => _backend is BackendType.GgmlCuda or BackendType.Cuda ? 512 : 0;

        /// <summary>
        /// On ggml_cuda the route weights' chain goes into the graph before the experts that read the routes: ggml builds a graph
        /// from its outputs depth-first, and the experts' products reach the routes first (softplus, sqrt, bias, argsort, view,
        /// the experts...), so ggml-cuda's top-k MoE fusion, which matches llama.cpp's order (softplus, sqrt, reshape, bias,
        /// argsort, view, get_rows, the normalization, the scale), never saw its chain. Not for a step whose rows rank with
        /// their own biases ([E, rows]: V4.1's image rows): the fused kernel reads one bias a expert.
        /// </summary>
        protected override void EmitRouter(GraphStep step, int layer, int x, int logits, in ExpertRouter router, out int selected, out int weights)
        {
            base.EmitRouter(step, layer, x, logits, router, out selected, out weights);
            if (_backend == BackendType.GgmlCuda && !router.GivenRoutes && !IsExpertLayerOffloaded(layer)
                && !(step.InjectedRows is { } rows && Array.IndexOf(rows, true) >= 0))
                step.Effect(weights);
        }

        protected override float ExpertSwigluLimit(int layer) => ClampOf(_clampExp, layer);

        protected override float SharedExpertSwigluLimit(int layer) => ClampOf(_clampShared, layer);

        /// <summary>A hash-routed layer's routes: each row's experts by its token id (<c>ffn_gate_tid2eid</c>).</summary>
        protected override int EmitGivenRoutes(GraphStep step, int layer)
        {
            int[] table = _tokenExperts[layer];
            int k = ExpertsUsed, vocab = table.Length / k, rows = step.Rows;
            // An advanced decode step routes its new tokens (StepTokens is the step being run's).
            return Follow(step, () =>
            {
                int[] tokens = StepTokens;
                if (tokens == null || tokens.Length != rows)
                    throw new NotSupportedException($"{Family} layer {layer} routes by token id and needs the step's {rows} tokens.");
                var ids = new int[(long)k * rows];
                for (int r = 0; r < rows; r++)
                {
                    int t = tokens[r];
                    if ((uint)t >= (uint)vocab)
                        throw new InvalidOperationException($"{Family} layer {layer}: token {t} is outside the hash table's {vocab} rows.");
                    Array.Copy(table, (long)t * k, ids, (long)r * k, k);
                }
                return ids;
            }, k, rows);
        }
    }
}
