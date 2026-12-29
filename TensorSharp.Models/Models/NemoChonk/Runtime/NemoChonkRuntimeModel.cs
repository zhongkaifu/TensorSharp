// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// Mistral 5 (<c>nemochonk</c>; the published model: NemoChonk Nano 95B-A7B) on the shared decoder runtime.
    /// <list type="bullet">
    /// <item><b>Residual</b>: three streams of the hidden size (<c>hyper_connection.count</c>), each starting as the embedding. A block reads a
    /// weighted sum of them, RMS-normed (<c>hc_*_read</c>), and adds its output to each at a weight of its own after scaling the stream
    /// (<c>hc_*_write</c>, the diagonal <c>hc_*_mix</c>). The head reads them through <c>hc_head_read</c> and <c>output_norm</c>.</item>
    /// <item><b>Mixers</b>: gated delta products (<see cref="StandardDecoderModel.DeltaProductStates"/>), and on the layers whose
    /// <c>head_count_kv</c> is 1 multi-query attention without positions, which past <c>attention.indexer.top_k</c> cells attends the cells
    /// that its lightning indexer scores highest.</item>
    /// <item><b>Feed-forwards</b>: <c>relu(16 tanh(up / 16))^2</c> without a gate: dense on the outer layers, none on some layers, and routed
    /// experts elsewhere, which work in a narrower latent space beside a shared expert. The router and the experts read the streams as they
    /// were before the layer's mixer (<c>hc_moe_read</c>, <c>ffn_pre_exp_norm</c>), so a layer's routes are known before its mixer runs.</item>
    /// <item><b>MTP head</b>: block <c>blk.{layers}</c>, in the checkpoint or as a GGUF of its own (<c>--draft-model</c>), drafts as the
    /// runtime's draft layer; DFlash drafters attach through the runtime.</item>
    /// <item><b>Images</b>: the Pixtral tower of the model's mmproj (<c>--mmproj</c>).</item>
    /// </list>
    /// </summary>
    internal sealed partial class NemoChonkRuntimeModel : StandardDecoderModel
    {
        private const string Family = "Mistral 5 (nemochonk)";

        private NemoChonkSpec _spec;
        private readonly DeltaProductStates _deltaProduct;
        private readonly int _draftLayers;
        private GgufFile _separateDraftHead;
        private bool _loadingDraftHead;

        /// <summary>The read, write and mix weights of every wide-residual site, by the site's prefix (<c>blk.3.hc_attn</c>).</summary>
        private readonly Dictionary<string, ResidualSite> _sites = new(StringComparer.Ordinal);

        /// <summary>A wide-residual site's weights, one a stream: what a block reads the stream at, writes its output at and scales it by.</summary>
        private sealed record ResidualSite(float[] Read, float[] Write, float[] Mix);

        /// <param name="draftModelPath">The MTP head as a GGUF of its own, or a DFlash drafter.</param>
        /// <param name="speculation">The speculation the host handed to the load (null: none given): whether the checkpoint's own MTP block
        /// loads (<see cref="StandardDecoderModel.LoadsOwnDraftBlock"/>).</param>
        public NemoChonkRuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, string draftModelPath = null, SpeculationOptions speculation = null)
            : base(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree)
        {
            try
            {
                Config = new ModelConfig { Architecture = NemoChonkArchitecture.Id };
                ParseBaseConfig();
                NemoChonkSpec p = Spec;
                Config.NumLayers = p.Layers;
                Config.NumKVHeads = 1;
                Config.IntermediateSize = Math.Max(p.DenseWidth.Max(), p.ExpertWidth.Max());

                // The MTP block drafts on one device, on the last of this process's whole-layer stages, or on rank 0 of a tensor-parallel group.
                bool drafts = tpGroup == null || tpGroup is ILayerSplitGroup || tpGroup.NodeCount == 1;
                bool wanted = drafts && LoadsOwnDraftBlock(speculation, tpGroup);
                bool dflash = !string.IsNullOrWhiteSpace(draftModelPath) && SpeculativeDraftHeadLoader.IsDFlashDrafter(draftModelPath);
                if (wanted && p.NextN > 0 && !dflash)
                {
                    _draftLayers = 1;
                    if (!string.IsNullOrWhiteSpace(draftModelPath)) SayDraftFileIsNotRead(draftModelPath);
                }
                else if (drafts && p.NextN == 0 && !dflash && !string.IsNullOrWhiteSpace(draftModelPath) && OpenMtpHead(draftModelPath) is { } head)
                {
                    _draftLayers = 1;
                    _separateDraftHead = head;
                    _loadingDraftHead = true;
                    try { LoadAdditionalWeights(head); }
                    finally { _loadingDraftHead = false; }
                }
                DrafterReadsTrunkEmbedding = _draftLayers > 0 || !string.IsNullOrWhiteSpace(draftModelPath);
                ParseTokenizer();

                int attention = p.Attention.Take(p.Layers).Count(a => a);
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"Model: {Family}, Layers={p.Layers} ({p.Layers - attention} delta product, {attention} attention), Hidden={p.Hidden} x {p.Streams} streams, " +
                    $"Heads={Config.NumHeads} x {Config.KeyLength} on one KV head, indexer {p.IndexerHeads}x{p.IndexerDim} top-{p.IndexerTopK}, " +
                    $"delta product {p.Product.Heads} heads {p.Product.KeyDim}x{p.Product.ValueDim} ({p.Product.Updates} updates a token, conv {p.Product.ConvKernel}), " +
                    $"experts in {p.Latent}, Vocab={Config.VocabSize}") +
                    (_separateDraftHead != null ? $"; MTP head {Path.GetFileName(draftModelPath)}"
                        : _draftLayers > 0 ? $"; MTP block {p.Layers} (draft layer)"
                        : p.NextN > 0 ? "; " + DraftBlockLeftNote : ""));

                _deltaProduct = new DeltaProductStates(this, p.Product);
                if (dflash) _pendingDraftBytes = ExpertPlacementPlanner.PendingDFlashDraftBytes(draftModelPath);   // (it attaches after the experts are placed)
                InitializeDecoder(Config.KeyLength, Config.ValueLength, string.Create(CultureInfo.InvariantCulture,
                    $"{NemoChonkArchitecture.Id}|{p.Layers}|{p.Hidden}|{p.Streams}|{Config.NumHeads}|{Config.KeyLength}|{p.Latent}|{p.IndexerHeads}|{p.IndexerDim}|" +
                    $"{p.IndexerTopK}|{p.IndexerNormEps:R}|{Config.Eps:R}|{p.Product}|{p.ExpertScale:R}|{p.BiasOnLogits}|{p.LayerKinds}"));
                ValidateWeights();
                if (dflash) AttachDraftModel(draftModelPath);
                _pendingDraftBytes = 0;
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        // ---------------------------------------------------------------- configuration

        /// <summary>The family's constants, read from the GGUF on first use (the base constructor may call hooks first).</summary>
        private NemoChonkSpec Spec => _spec ??= new NemoChonkSpec(_gguf);

        private sealed class NemoChonkSpec
        {
            /// <summary>Trunk layers, and the MTP blocks the file has after them.</summary>
            public readonly int Layers, NextN;
            public readonly int Hidden, Streams, Latent, IndexerHeads, IndexerDim, IndexerTopK;
            public readonly float IndexerNormEps, ExpertScale;
            /// <summary>The router's bias joins the logits before the top-k rather than their sigmoids (<c>router_bias_space</c>).</summary>
            public readonly bool BiasOnLogits;
            public readonly DeltaProductStates.Geometry Product;
            /// <summary>Per block: attention rather than a delta product, and the widths of its dense feed-forward and its experts (0: none).</summary>
            public readonly bool[] Attention;
            public readonly int[] DenseWidth, ExpertWidth;

            public NemoChonkSpec(GgufFile gguf)
            {
                const string a = NemoChonkArchitecture.Id + ".";
                int blocks = (int)gguf.GetUint32(a + "block_count");
                NextN = (int)gguf.GetUint32(a + "nextn_predict_layers", 0);
                Layers = blocks - NextN;
                Hidden = (int)gguf.GetUint32(a + "embedding_length");
                Streams = (int)gguf.GetUint32(a + "hyper_connection.count");
                Latent = (int)gguf.GetUint32(a + "moe_latent_size");
                IndexerHeads = (int)gguf.GetUint32(a + "attention.indexer.head_count");
                IndexerDim = (int)gguf.GetUint32(a + "attention.indexer.key_length");
                IndexerTopK = (int)gguf.GetUint32(a + "attention.indexer.top_k");
                IndexerNormEps = gguf.GetFloat32(a + "attention.layer_norm_epsilon", 1e-6f);
                ExpertScale = gguf.GetFloat32(a + "expert_weights_scale", 1f);
                string space = gguf.GetString(a + "router_bias_space") ?? "score";
                BiasOnLogits = space == "logit";
                uint gating = gguf.GetUint32(a + "expert_gating_func", 2), sharedExperts = gguf.GetUint32(a + "expert_shared_count", 1);
                int heads = (int)gguf.GetUint32(a + "attention.head_count"), key = (int)gguf.GetUint32(a + "attention.key_length"),
                    value = (int)gguf.GetUint32(a + "attention.value_length");

                int productHeads = (int)gguf.GetUint32(a + "ssm.group_count"), inner = (int)gguf.GetUint32(a + "ssm.inner_size"),
                    state = (int)gguf.GetUint32(a + "ssm.state_size"), rank = (int)gguf.GetUint32(a + "ssm.time_step_rank"),
                    conv = (int)gguf.GetUint32(a + "ssm.conv_kernel");
                // The file does not name the number of updates a token: the beta projection has a row a head and update.
                int updates = 0;
                foreach (GgufTensorInfo info in gguf.Tensors.Values)
                    if (info.Name.EndsWith(".ssm_beta.weight", StringComparison.Ordinal) && info.Shape.Length == 2 && productHeads > 0)
                    {
                        updates = (int)((long)info.Shape[1] / productHeads);
                        break;
                    }

                uint[] kv = PerBlock(gguf, a + "attention.head_count_kv", blocks), dense = PerBlock(gguf, a + "feed_forward_length", blocks),
                    experts = PerBlock(gguf, a + "expert_feed_forward_length", blocks);
                Attention = Array.ConvertAll(kv, n => n > 0);
                DenseWidth = Array.ConvertAll(dense, n => (int)n);
                ExpertWidth = Array.ConvertAll(experts, n => (int)n);
                bool products = Array.IndexOf(Attention, false) >= 0;
                if (products)
                    Product = new DeltaProductStates.Geometry(productHeads, state, productHeads > 0 ? inner / productHeads : 0, updates, conv,
                        gguf.GetFloat32(a + "ssm.decay_min", 0f), gguf.GetFloat32(a + "attention.layer_norm_rms_epsilon"));

                string problem =
                    Layers <= 0 || Hidden <= 0 || heads <= 0 || NextN > 1 ? $"{Layers} layers and {NextN} MTP blocks, hidden {Hidden}, {heads} heads"
                    : Streams < 1 ? $"{Streams} residual streams"
                    : key <= 0 || key != value ? $"attention heads of {key} (keys) and {value} (values)"
                    : Array.Exists(kv, n => n > 1) ? "attention with more than one KV head"
                    : IndexerHeads <= 0 || IndexerDim <= 0 || IndexerTopK <= 0 ? $"an indexer of {IndexerHeads} heads of {IndexerDim}, top-k {IndexerTopK}"
                    : products && (productHeads <= 0 || rank != productHeads || conv < 2 || updates <= 0 || inner % productHeads != 0
                        || Product.ValueDim > state || state <= 0)
                        ? $"a delta product of {productHeads} heads (rank {rank}), state {state}, inner size {inner}, {updates} updates, conv {conv}"
                    : Array.Exists(ExpertWidth, n => n > 0) && (Latent <= 0 || sharedExperts != 1) ? $"experts in {Latent} dimensions beside {sharedExperts} shared"
                    : gating != 2 ? $"expert gating {gating} (its routers are sigmoids, 2)"
                    : space is not ("score" or "logit") ? $"router_bias_space '{space}'"
                    : NextN > 0 && (!Attention[Layers] || ExpertWidth[Layers] <= 0) ? "an MTP block without attention or experts"
                    : null;
                if (problem != null) throw new NotSupportedException($"{Family}: this checkpoint has {problem}, which is not supported.");
            }

            private static uint[] PerBlock(GgufFile gguf, string key, int blocks)
            {
                uint[] values = gguf.GetUint32Array(key);
                if (values == null)
                {
                    values = new uint[Math.Max(blocks, 0)];
                    Array.Fill(values, gguf.GetUint32(key, 0));
                }
                return values.Length >= blocks ? values
                    : throw new NotSupportedException($"{Family}: {key} has {values.Length} entries for {blocks} blocks.");
            }

            /// <summary>One letter a trunk layer: its mixer (a: attention, p: delta product), upper case where experts follow, and '-' after it
            /// where nothing does.</summary>
            public string LayerKinds => string.Concat(Enumerable.Range(0, Layers).Select(l =>
            {
                char mixer = Attention[l] ? 'a' : 'p';
                return ExpertWidth[l] > 0 ? char.ToUpperInvariant(mixer).ToString() : DenseWidth[l] > 0 ? mixer.ToString() : mixer + "-";
            }));
        }

        // ---------------------------------------------------------------- the runtime's declarations

        protected override bool RequiresGraphs => true;
        protected override bool RecurrentMixerLowers => true;
        protected override bool AttentionIsPositionless => true;
        protected override bool DecodeStepsAdvance => true;
        protected override int StreamWidth => checked(Spec.Streams * Spec.Hidden);
        protected override int DraftLayerCount => _draftLayers;
        protected override bool IsRecurrentLayer(int layer) => layer < Spec.Layers && !Spec.Attention[layer];
        protected override bool LayerHasFeedForward(int layer) => layer >= Spec.Layers || Spec.DenseWidth[layer] > 0 || Spec.ExpertWidth[layer] > 0;
        protected override bool FusesQkv(int layer) => false;
        protected override string FingerprintExtras => $"|{NemoChonkArchitecture.Id}|{Spec.LayerKinds}" + (_draftLayers > 0 ? "|mtp" : "");

        /// <summary>The indexer reads its cache's rows by index: a block-quantized K/V cache is refused.</summary>
        protected override bool SupportsBlockQuantizedKvCache => false;

        /// <summary>The per-op path is not implemented: the family runs whole-forward graphs only.</summary>
        protected override void RotateQueryKey(RankScope rank, int layer, ref Tensor q, ref Tensor k, TokenPositions positions)
            => throw new NotSupportedException($"{Family} runs whole-forward graphs only.");

        protected override RecurrentState CreateRecurrentState(RankScope scope, int layer)
            => _deltaProduct.CreateState(scope.Allocator, ExecutorFor(scope.Allocator), HostPointer);

        private static unsafe IntPtr HostPointer(Tensor tensor) => (IntPtr)GetFloatPtr(tensor);

        /// <summary>ggml-cuda's fusions follow from a step's own nodes, not from where the allocator placed them (as GLM-5.3 Flash's).</summary>
        protected override bool GgmlCudaBackendFusions => _backend == BackendType.GgmlCuda;

        /// <summary>The CUDA lanes take the float matrices (the router, the indexer's head weights) as exact row products: a verify window's rows
        /// then route and select as the decode rows at their positions do.</summary>
        protected override bool ExactFloatRowProducts(string weight) => _backend is BackendType.GgmlCuda or BackendType.Cuda;

        protected override bool RoundsPromptRows => !PromptRoundingDisabledForTests;

        /// <summary>A recurrent layer takes six products of its row, an attention layer five, and a mixture layer's router and the experts' input two of
        /// another: on ggml_cuda a node each.</summary>
        protected override bool GroupsRowProducts => true;

        /// <summary>Tests: prompts run every product as it is stored.</summary>
        internal bool PromptRoundingDisabledForTests { get; set; }

        // ---------------------------------------------------------------- weights

        /// <summary>The trunk's layers, and the MTP block where the run drafts with it: the file's own, or a separate head's (of which only the
        /// block loads: its embedding and output matrices repeat the trunk's).</summary>
        protected override bool ShouldLoadWeight(GgufTensorInfo info)
        {
            bool inLayer = LayerSplitPlan.TryGetLayer(info.Name, out int layer);
            if (_loadingDraftHead) return inLayer && layer == Spec.Layers && base.ShouldLoadWeight(info);
            return !(inLayer && layer >= Spec.Layers + _draftLayers) && base.ShouldLoadWeight(info);
        }

        /// <summary>The delta product's convolution kernel is read as F32 whatever a converter stored it as; F32 expert stacks (test fixtures) are
        /// held as stacks all the same.</summary>
        protected override bool IsQuantizedLinearWeight(GgufTensorInfo info)
            => !info.Name.EndsWith(".ssm_conv1d.weight", StringComparison.Ordinal)
               && (info.Type == GgmlTensorType.F32 && info.Shape.Length == 3 && info.Name.Contains("_exps.", StringComparison.Ordinal)
                   || base.IsQuantizedLinearWeight(info));

        internal override string DraftFileNeeds => $"the model's MTP block (blk.{Spec.Layers}.nextn.*) or a DFlash2 drafter trained for it";

        /// <summary>The GGUF of a separate MTP head for this model, or null where the file holds none.</summary>
        private GgufFile OpenMtpHead(string path)
        {
            var head = new GgufFile(path);
            const string a = NemoChonkArchitecture.Id + ".";
            string problem = null;
            if (!head.Tensors.ContainsKey($"blk.{Spec.Layers}.nextn.eh_proj.weight"))
            {
                head.Dispose();
                return null;
            }
            if (head.GetString("general.architecture") != NemoChonkArchitecture.Id) problem = $"it is a {head.GetString("general.architecture")} head";
            else if (head.GetUint32(a + "embedding_length") != Spec.Hidden)
                problem = $"its hidden size is {head.GetUint32(a + "embedding_length")}, not {Spec.Hidden}";
            else if (head.GetUint32(a + "nextn_predict_layers", 0) != 1) problem = "it declares no single MTP block (nextn_predict_layers 1)";
            if (problem == null) return head;
            head.Dispose();
            throw new InvalidDataException($"{Path.GetFileName(path)} is no MTP head for this model: {problem}.");
        }

        protected override void PrepareLoadedWeights()
        {
            base.PrepareLoadedWeights();
            for (int l = 0; l < Spec.Layers; l++)
            {
                if (!OwnsLayer(l)) continue;
                LoadSite(LayerName(l, "hc_attn"), writes: true);
                if (LayerHasFeedForward(l)) LoadSite(LayerName(l, "hc_ffn"), writes: true);
                if (Spec.ExpertWidth[l] > 0) LoadSite(LayerName(l, "hc_moe"), writes: false);
            }
            LoadSite("hc_head", writes: false);
        }

        private void LoadSite(string site, bool writes)
        {
            int n = Spec.Streams;
            float[] mix = null;
            if (writes)
            {
                float[] matrix = HostFloats(site + "_mix.weight", n * n);
                mix = new float[n];
                for (int row = 0; row < n; row++)
                    for (int column = 0; column < n; column++)
                        if (row == column) mix[row] = matrix[row * n + column];
                        else if (matrix[row * n + column] != 0f)
                            throw new NotSupportedException($"{Family}: {site}_mix.weight mixes the streams; only a diagonal one is supported.");
            }
            _sites[site] = new ResidualSite(HostFloats(site + "_read.weight", n), writes ? HostFloats(site + "_write.weight", n) : null, mix);
        }

        private float[] HostFloats(string name, int count)
        {
            if (!_weights.TryGetValue(name, out Tensor t)) throw new InvalidDataException($"{Family}: '{name}' is missing or not a float tensor.");
            if (t.ElementCount() != count) throw new InvalidDataException($"{Family}: '{name}' has {t.ElementCount()} values, not {count}.");
            return t.GetElementsAsFloat(count);
        }

        private void ValidateWeights()
        {
            NemoChonkSpec p = Spec;
            var names = new List<string> { "token_embd.weight", "output_norm.weight", "output.weight" };
            for (int l = 0; l < p.Layers + _draftLayers; l++)
            {
                if (!OwnsLayer(l)) continue;
                void Need(params string[] suffixes) => names.AddRange(suffixes.Select(s => LayerName(l, s)));
                Need("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight");
                if (IsRecurrentLayer(l))
                    Need("attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight");
                else
                    Need("indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.proj.weight", "indexer.k_norm.weight", "indexer.k_norm.bias",
                        "indexer.q_norm.weight", "indexer.q_norm.bias");
                bool draft = l >= p.Layers;
                if (draft) Need("nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight");
                if (LayerHasFeedForward(l)) Need("ffn_norm.weight");
                if (draft || p.ExpertWidth[l] > 0)
                {
                    Need("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_routed_norm.weight",
                        "ffn_up_shexp.weight", "ffn_down_shexp.weight");
                    if (!draft) Need("ffn_pre_exp_norm.weight");
                    foreach (string stack in new[] { "ffn_up_exps.weight", "ffn_down_exps.weight" })
                        if (!_stackedExpertWeights.ContainsKey(LayerName(l, stack)))
                            throw new InvalidDataException($"{Family}: '{LayerName(l, stack)}' is missing.");
                }
                else if (p.DenseWidth[l] > 0) Need("ffn_up.weight", "ffn_down.weight");
            }
            foreach (string name in names)
                if (!HasWeight(name) && LoadsHere(name)) throw new InvalidDataException($"{Family}: '{name}' is missing.");
        }

        /// <summary>Whether this process loads <paramref name="name"/> (a node of a multi-node layer split loads only its own stages).</summary>
        private bool LoadsHere(string name) => !_gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || ShouldLoadWeight(info);

        public override void Dispose()
        {
            DisposeVision();
            _deltaProduct?.Clear();
            base.Dispose();
            _separateDraftHead?.Dispose();
            _separateDraftHead = null;
        }
    }
}
