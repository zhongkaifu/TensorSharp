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
using TensorSharp.Graph;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// GLM-5.3 Flash (GGUF <c>glm5next</c> / <c>glm5-next</c>) on the shared decoder runtime (docs/design/glm53flash-unified.md,
    /// stage S2): the text trunk of the deleted legacy engine (the native executor's GLM-5.3 Flash graph, the oracle its frozen
    /// goldens keep) as graph programs every executor plugin runs: on one device, as whole-layer stages, or as tensor-parallel
    /// ranks (stage S8, Glm5NextRuntimeModel.TensorParallel.cs).
    /// <list type="bullet">
    /// <item><b>Sinkhorn hyper-connections</b> (<see cref="StandardDecoderModel.SinkhornHyperConnections"/>, <c>hc</c> streams):
    /// every block reads its gates from the streams entering it, collapses them by its pre gate and writes back through its post
    /// gate and Sinkhorn stream mix; the embedding is replicated into every stream, the head reads the streams' unweighted
    /// mean.</item>
    /// <item><b>KDA</b> on the layers whose <c>attention.head_count_kv</c> is 0 (Glm5NextRuntimeModel.Graph.cs): separate q, k, v
    /// projections through one short causal conv and a SiLU, L2-normed q and k, the per-channel decay
    /// <c>g = lb · sigmoid(exp(A_log) · (f_b · f_a · x + dt))</c>, beta = sigmoid(<c>ssm_beta</c> · x), the gated delta rule
    /// (<see cref="StandardDecoderModel.DeltaRuleSnapshots"/>), a per-head RMS norm times the sigmoid of a low-rank gate.</item>
    /// <item><b>NoPE MLA</b> on the others: absorbed, one 512-wide latent row per cell is the key and the value (K = V), scale
    /// <c>1/sqrt(key_length_mla)</c>; and the <b>pooled DSA indexer</b>: <c>[LayerNorm(indexer.attn_k · x) | compressor gate · x]</c>
    /// cached per cell, pools of <c>kpool</c> cells keyed at selection time by a softmax over their members' gates plus a per-slot
    /// position embedding (decision D5, the shared pooled selection's at-selection form), the top <c>top_k / kpool</c> pools and
    /// the row's own incomplete pool attended once a row sees more than <c>top_k + kpool - 1</c> cells.</item>
    /// <item><b>MoE</b>: sigmoid routing with a selection bias, the picked weights renormalized and scaled, a shared expert,
    /// leading dense layers; every SwiGLU (routed, shared and dense) clamped.</item>
    /// </list>
    /// The checkpoint's NextN (MTP) block (<c>blk.{trunk layers}</c>, <c>nextn_predict_layers</c>) is the runtime's draft layer
    /// (stage S5, design §3.8, Glm5NextRuntimeModel.NextN.cs): the shared NextN head (StandardDecoderModel.Draft.cs) drafts with
    /// it, one plain-residual MLA + pooled-DSA + MoE layer whose K = V rows and indexer rows live in the request's slot. It loads
    /// only when the operator's speculation drafts with a per-token head (decision D25); otherwise the model is the trunk alone.
    /// The <c>glm5next</c> descriptor (<see cref="GlmDsaArchitecture.FlashDescriptor"/>) builds this family.
    /// </summary>
    internal sealed partial class Glm5NextRuntimeModel : StandardDecoderModel
    {
        /// <summary>The family id chat protocols and capability checks see (the GGUF's own prefix reads the metadata).</summary>
        internal const string FamilyId = "glm5next";

        private const string Family = "GLM-5.3 Flash (shared decoder runtime)";

        private Glm5NextSpec _spec;
        private readonly SinkhornHyperConnections _hc;
        private readonly DeltaRuleSnapshots _deltaRule;

        /// <summary>Per KDA layer, its three short-conv kernels as one [3 · inner channels, kernel] F32 constant (q | k | v, the
        /// legacy's concatenation), made at load on the layer's stage.</summary>
        private readonly Dictionary<int, Tensor> _convKernels = new();

        /// <summary>Under tensor parallelism, per KDA layer and local rank, the rank's q, k and v channel blocks of the constant
        /// (Glm5NextRuntimeModel.TensorParallel.cs), on the rank's device; <see cref="_convKernels"/> stays empty.</summary>
        private readonly Dictionary<int, Tensor[]> _convKernelRanks = new();

        /// <summary>Tests: KDA verify windows keep a snapshot of the state after every row (Raon's form) instead of their rows'
        /// saved inputs (the family's, D3), to hold the two forms to each other.</summary>
        private readonly bool _kdaVerifySnapshots;

        /// <summary>Tests: the routed experts' SwiGLU clamp of the models constructed on this flow (null: the checkpoint's), so a
        /// host-expert check runs with a clamp the synthetic fixture's activations reach.</summary>
        internal static readonly System.Threading.AsyncLocal<float?> RoutedExpertClampForTests = new();

        private readonly float? _routedClampForTests = RoutedExpertClampForTests.Value;

        /// <summary>Tests: whether the KDA states give their host pages back on a reset (null: they do, Qwen35RuntimeModel.DeviceGdnState's
        /// lazyHostReset), to hold the two to each other.</summary>
        internal static readonly System.Threading.AsyncLocal<bool?> LazyHostResetForTests = new();

        private readonly bool _lazyHostReset = LazyHostResetForTests.Value ?? true;

        /// <summary>Tests: the active request's KDA states' host tensors (each state's conv window and backing).</summary>
        internal IEnumerable<Tensor> KdaStateHostTensorsForTests
        {
            get
            {
                foreach (RecurrentState state in ActiveRecurrentStates())
                    if (state is Qwen35RuntimeModel.DeviceGdnState gdn)
                    {
                        yield return gdn.Conv;
                        yield return gdn.Backing;
                    }
            }
        }

        /// <param name="speculation">The operator's speculative decoding (the host's <c>--spec</c>, <c>--spec-type</c>; the
        /// loader's <c>ModelCreateContext.Speculation</c>): the checkpoint's NextN block loads, as the draft layer, only when it
        /// drafts with a per-token head (<see cref="SpeculationOptions.DraftsWith"/>; decision D25). Null: as
        /// <see cref="SpeculationOptions.Disabled"/>, the trunk alone.</param>
        internal Glm5NextRuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, SpeculationOptions speculation = null, bool kdaVerifySnapshotsForTests = false)
            : base(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree)
        {
            // First: DraftLayerCount reads it, and through it the weights, caches and geometry below.
            _draftsWithNextN = (speculation ?? SpeculationOptions.Disabled).DraftsWith(DraftHeadKind.PerToken);
            _kdaVerifySnapshots = kdaVerifySnapshotsForTests;
            string fileArch = _gguf.GetString("general.architecture") ?? FamilyId;
            if (!GlmDsaArchitecture.IsFlashArchitecture(fileArch))
            {
                Dispose();
                throw new NotSupportedException($"{Family} serves glm5next checkpoints, not '{fileArch}'.");
            }
            MetadataArchitecture = fileArch;
            Config = new ModelConfig { Architecture = FamilyId };
            ParseBaseConfig();

            Glm5NextSpec p;
            try
            {
                p = Spec;
            }
            catch (NotSupportedException)
            {
                Dispose();
                throw;
            }
            // ggml-metal's GATED_DELTA_NET takes heads of a multiple of 32 (ggml bb877c0c, ggml-metal-device.m) and aborts the process on
            // others at the first graph: refuse such a checkpoint at load instead (the published model's KDA heads are 128 wide).
            if (backend == BackendType.GgmlMetal && p.IsKda.Any(k => k) && p.KdaDim % 32 != 0)
            {
                Dispose();
                throw new NotSupportedException(
                    $"{Family}: its KDA heads are {p.KdaDim.ToString(CultureInfo.InvariantCulture)} wide, and ggml-metal's gated " +
                    "delta-net takes heads of a multiple of 32. Use --backend cpu or ggml_cpu for this checkpoint.");
            }
            Config.NumLayers = p.Layers;
            Config.NumHeads = p.Heads;
            Config.NumKVHeads = 1;
            Config.KeyLength = p.KvLora;
            Config.ValueLength = p.KvLora;
            _hc = new SinkhornHyperConnections(this, p.Hc, p.Sinkhorn, p.HcEps);
            _deltaRule = new DeltaRuleSnapshots(this);
            ParseTokenizer();

            int kda = p.IsKda.Count(k => k);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"Model: {fileArch} ({Family}), Layers={p.Layers} ({kda} KDA, {p.Layers - kda} NoPE MLA + pooled DSA), Hidden={p.Hidden}, " +
                $"Heads={p.Heads} (KDA {p.Heads}x{p.KdaDim}, conv {p.ConvKernel}; MLA latent {p.KvLora}, q rank {p.QLora}, scale " +
                $"1/sqrt({p.KeyMla})), indexer {p.IndexerHeads}x{p.IndexerDim} top-k {p.IndexerTopK} in pools of {p.Kpool}, hc={p.Hc} " +
                $"(Sinkhorn {p.Sinkhorn}), Vocab={Config.VocabSize}{NextNLoadNote(p)}"));

            InitializeDecoder(p.KvLora, p.KvLora, string.Create(CultureInfo.InvariantCulture,
                $"{FamilyId}|{p.Layers}|{p.Hidden}|{p.Heads}|{p.KdaDim}|{p.ConvKernel}|{p.KvLora}|{p.QLora}|{p.KeyMla}|{p.ValueMla}|" +
                $"{p.IndexerHeads}|{p.IndexerDim}|{p.IndexerTopK}|{p.Kpool}|{p.Hc}|{p.Sinkhorn}|{p.HcEps:R}|{p.GateLowerBound:R}|" +
                $"{p.IndexerNormEps:R}|{Config.Eps:R}|{p.ExpertWeightsScale:R}|{string.Join(",", p.ClampExp)}|{string.Join(",", p.ClampShared)}|" +
                $"{LayerBits(p.IsKda)}"));
            try
            {
                // The family's layers lower only as graphs: tensor parallelism is per-rank graphs or nothing (a load that cannot
                // run them is refused here, not at its first request's per-op layer).
                if (Mesh.TensorParallel > 1 && !RankGraphs)
                    throw new NotSupportedException($"{Family} runs tensor parallelism as per-rank graphs, which this placement cannot run" +
                        (MoeOffload.IsEnabled
                            ? $": routed experts on the host (--n-cpu-moe / --cpu-moe) beside the ranks run on one node's GGML ranks " +
                              $"(ggml_cuda, ggml_vulkan, the loopback ranks) or the tensor executors, without whole-layer stages " +
                              $"({Mesh.Describe()} on {backend}). Use --tp N alone with them, or --layer-split N with --n-cpu-moe."
                            : $" on {backend}. Use --layer-split N."));
                MakeAbsorbedOnDevices();
                ValidateWeights();
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        // ---------------------------------------------------------------- configuration

        /// <summary>The family's constants, read from the GGUF on first use (the base constructor may call hooks first).</summary>
        private Glm5NextSpec Spec => _spec ??= new Glm5NextSpec(_gguf, MetadataArchitecture ?? _gguf.GetString("general.architecture") ?? FamilyId);

        private sealed class Glm5NextSpec
        {
            public readonly int Layers, NextN, Hidden, Heads, KdaDim, ConvKernel, KvLora, QLora, KeyMla, ValueMla;
            public readonly int IndexerHeads, IndexerDim, IndexerTopK, Kpool, Hc, Sinkhorn;
            public readonly float HcEps, GateLowerBound, IndexerNormEps, ExpertWeightsScale;
            public readonly float[] ClampExp, ClampShared;
            public readonly bool[] IsKda;

            public Glm5NextSpec(GgufFile gguf, string arch)
            {
                string a = arch + ".";
                int blocks = (int)gguf.GetUint32(a + "block_count");
                NextN = (int)gguf.GetUint32(a + "nextn_predict_layers", 0);
                Layers = blocks - NextN;
                Hidden = (int)gguf.GetUint32(a + "embedding_length");
                Heads = (int)gguf.GetUint32(a + "attention.head_count");
                KdaDim = (int)gguf.GetUint32(a + "kda.head_dim");
                ConvKernel = (int)gguf.GetUint32(a + "ssm.conv_kernel");
                GateLowerBound = gguf.GetFloat32(a + "kda.gate_lower_bound", -5f);
                KvLora = (int)gguf.GetUint32(a + "attention.kv_lora_rank");
                QLora = (int)gguf.GetUint32(a + "attention.q_lora_rank");
                KeyMla = (int)gguf.GetUint32(a + "attention.key_length_mla");
                ValueMla = (int)gguf.GetUint32(a + "attention.value_length_mla");
                int rope = (int)gguf.GetUint32(a + "rope.dimension_count", 0);
                IndexerHeads = (int)gguf.GetUint32(a + "attention.indexer.head_count");
                IndexerDim = (int)gguf.GetUint32(a + "attention.indexer.key_length");
                IndexerTopK = (int)gguf.GetUint32(a + "attention.indexer.top_k");
                Kpool = (int)gguf.GetUint32(a + "attention.indexer.kpool");
                IndexerNormEps = gguf.GetFloat32(a + "attention.layer_norm_epsilon", 1e-6f);
                Hc = (int)gguf.GetUint32(a + "hyper_connection.count");
                Sinkhorn = (int)gguf.GetUint32(a + "hyper_connection.sinkhorn_iterations", 20);
                HcEps = gguf.GetFloat32(a + "hyper_connection.epsilon", 1e-6f);
                ExpertWeightsScale = gguf.GetFloat32(a + "expert_weights_scale", 1f);
                ClampExp = gguf.GetFloatArray(a + "swiglu_clamp_exp") ?? Array.Empty<float>();
                ClampShared = gguf.GetFloatArray(a + "swiglu_clamp_shexp") ?? ClampExp;
                uint gating = gguf.GetUint32(a + "expert_gating_func", 2);

                uint[] kvHeads = gguf.GetUint32Array(a + "attention.head_count_kv");
                if (kvHeads == null || kvHeads.Length < Layers)
                    throw new NotSupportedException($"{arch}: the per-layer attention.head_count_kv array (0 on KDA layers) is required.");
                IsKda = new bool[Layers];
                for (int l = 0; l < Layers; l++)
                {
                    IsKda[l] = kvHeads[l] == 0;
                    if (!IsKda[l] && kvHeads[l] != 1)
                        throw new NotSupportedException($"{arch}: MLA layer {l} declares {kvHeads[l]} KV heads (absorbed MLA has one).");
                }
                string problem =
                    Layers <= 0 || Hidden <= 0 || Heads <= 0 ? $"{Layers} trunk layers, hidden {Hidden}, {Heads} heads"
                    : KdaDim <= 0 || ConvKernel < 2 ? $"KDA heads of {KdaDim}, conv kernel {ConvKernel}"
                    : rope != 0 ? $"rotary over {rope} dims (GLM-5.3 Flash's MLA is NoPE)"
                    : KvLora <= 0 || QLora <= 0 || KeyMla <= 0 || ValueMla <= 0 ? $"MLA latent {KvLora}, q rank {QLora}, key {KeyMla}, value {ValueMla}"
                    : IndexerHeads <= 0 || IndexerDim <= 0 || Kpool < 2 || IndexerTopK < Kpool || IndexerTopK % Kpool != 0
                        ? $"an indexer of {IndexerHeads} heads of {IndexerDim}, top-k {IndexerTopK}, pools of {Kpool}"
                    : Hc < 2 ? $"{Hc} hyper-connection streams"
                    : !(GateLowerBound < 0) ? $"a KDA gate lower bound of {GateLowerBound}"
                    : gating != 2 ? $"expert gating {gating} (GLM-5.3 Flash routes by sigmoid, 2)"
                    : null;
                if (problem != null) throw new NotSupportedException($"{Family}: {problem}.");
            }

            public long StreamFloats => (long)Hc * Hidden;
            public int KdaInner => Heads * KdaDim;
            public int KdaChannels => 3 * KdaInner;

            /// <summary>Cells a row attends densely: a row that sees more selects (the legacy's n_select).</summary>
            public int Budget => IndexerTopK + Kpool - 1;

            /// <summary>The SwiGLU clamp of layer <paramref name="layer"/> from a per-layer array: its own value where it is
            /// positive, else the array's first (the legacy executor clamps every feed-forward with the first value of
            /// <c>swiglu_clamp_exp</c>).</summary>
            public static float ClampOf(float[] values, int layer)
                => values.Length == 0 ? 0f : layer < values.Length && values[layer] > 0f ? values[layer] : values[0];
        }

        private static string LayerBits(bool[] kda)
        {
            var c = new char[kda.Length];
            for (int i = 0; i < kda.Length; i++) c[i] = kda[i] ? 'k' : 'm';
            return new string(c);
        }

        // ---------------------------------------------------------------- runtime hooks

        protected override bool RequiresGraphs => true;
        protected override bool RecurrentMixerLowers => true;
        protected override bool AttentionIsPositionless => true;
        protected override bool DecodeStepsAdvance => true;
        protected override int StreamWidth => checked((int)Spec.StreamFloats);
        protected override bool IsRecurrentLayer(int layer) => layer < Spec.Layers && Spec.IsKda[layer];
        protected override bool FusesQkv(int layer) => false;
        protected override bool ValueIsKey(int layer) => !IsRecurrentLayer(layer);
        protected override string FingerprintExtras => $"|{FamilyId}|{LayerBits(Spec.IsKda)}" + (DraftLayerCount > 0 ? "|nextn1" : "");

        /// <summary>The NoPE MLA's scale: 1/sqrt(<c>key_length_mla</c>), the width of the unabsorbed query, over the 512-wide
        /// absorbed product (the legacy's kq_scale).</summary>
        protected override float AttentionScale(int layer) => 1f / MathF.Sqrt(Spec.KeyMla);

        /// <summary>The pooled indexer reads its cache through gathers and its mask rows by index: a block-quantized K/V cache is
        /// refused (the legacy keeps F16 rows and reads no KV_CACHE_DTYPE).</summary>
        protected override bool SupportsBlockQuantizedKvCache => false;

        /// <summary>The per-op path is not implemented: the family runs whole-forward graphs only.</summary>
        protected override void RotateQueryKey(RankScope rank, int layer, ref Tensor q, ref Tensor k, TokenPositions positions)
            => throw new NotSupportedException($"{Family} runs whole-forward graphs only.");

        /// <summary>
        /// The trunk's layers and the first NextN (MTP) block, <c>blk.{trunk layers}</c> (blk.45 in the published files:
        /// <c>nextn.eh_proj</c>, <c>nextn.enorm</c>, <c>nextn.hnorm</c>, <c>nextn.shared_head_norm</c>, an MLA block with its own
        /// pooled indexer and the MoE), the draft layer (<see cref="DraftLayerCount"/>); later NextN blocks are not read.
        /// </summary>
        protected override bool ShouldLoadWeight(GgufTensorInfo info)
            => !(LayerSplitPlan.TryGetLayer(info.Name, out int layer) && layer >= Spec.Layers + DraftLayerCount)
               // The absorbed MLA weights on the GGML backends are made on their devices from the file's rows (Glm5NextRuntimeModel.Absorbed.cs).
               && !(AbsorbedOnDevice && IsAbsorbedName(info.Name))
               && base.ShouldLoadWeight(info);

        /// <summary>
        /// A KDA layer's state: its conv window and delta state, and for a verify window the KDA commit's buffers (decision D3):
        /// the window's rows' operands (q, k, v, the per-channel log decay and beta: 4 x 128 + 1 values a head a row) and conv
        /// inputs, from which the commit steps the kept rows again on the live state (<see cref="StandardDecoderModel.DeltaRuleSnapshots"/>'
        /// saved form). A snapshot of the state after every row (Raon's form, 128 x 128 + 128 values a head a row) held 4 MiB a
        /// layer a verify row on the real model: about 0.55 GB a speculating slot at a four-row window, where the legacy keeps
        /// one 0.15 GB copy for every slot.
        /// </summary>
        protected override RecurrentState CreateRecurrentState(RankScope scope, int layer)
        {
            Glm5NextSpec p = Spec;
            // A rank's heads (all of them on one device): its share of the channels and of the delta state.
            int heads = scope.LocalHeads, inner = heads * p.KdaDim;
            return new Qwen35RuntimeModel.DeviceGdnState(scope.Allocator, ExecutorFor(scope.Allocator), HostPointer,
                p.ConvKernel - 1, 3 * inner, heads, p.KdaDim, p.KdaDim,
                replaysVerifyPrefix: !_kdaVerifySnapshots, gateFloatsPerRow: inner, lazyHostReset: _lazyHostReset);
        }

        private static unsafe IntPtr HostPointer(Tensor tensor) => (IntPtr)GetFloatPtr(tensor);

        // ---------------------------------------------------------------- MoE

        /// <summary>Sigmoid scores, the top K of the scores plus <c>exp_probs_b</c>, the picked scores renormalized and scaled by
        /// <c>expert_weights_scale</c> (the legacy's build_moe).</summary>
        protected override ExpertRouter MoeRouter(int layer)
            => new(GraphMoeGating.Sigmoid, LayerName(layer, "exp_probs_b.bias"), WeightScale: Spec.ExpertWeightsScale is 0f ? 1f : Spec.ExpertWeightsScale);

        /// <summary>ggml_cuda: ggml-cuda's fusions (its top-k MoE kernel over the sigmoid router, the experts' weighted sum, the GLU
        /// products) get the allocation dependencies they need (<see cref="GraphProgram.BackendFusions"/>), so whether a step fuses
        /// them follows from its own nodes, not from where the allocator placed the rest of its graph: ggml-cuda declines such a
        /// fusion when an output landed on one of its inputs (ggml_cuda_check_fusion_memory_ranges), and the fused kernel rounds
        /// apart from the separate ops. Since ggml 1.3 that parted the two KDA commit forms in their first verify window (their
        /// graphs differ only by the saved-input copies, which move the allocator's placements).</summary>
        protected override bool GgmlCudaBackendFusions => _backend == BackendType.GgmlCuda;

        protected override float ExpertSwigluLimit(int layer) => _routedClampForTests ?? Glm5NextSpec.ClampOf(Spec.ClampExp, layer);

        protected override float SharedExpertSwigluLimit(int layer) => Glm5NextSpec.ClampOf(Spec.ClampShared, layer);

        /// <summary>The leading dense layers' feed-forwards are clamped too (the legacy's swiglu clamps every FFN).</summary>
        protected override float DenseSwigluLimit(int layer) => Glm5NextSpec.ClampOf(Spec.ClampExp, layer);

        /// <summary>
        /// The CUDA lanes take the family's float matrices (the router, the hyper-connection mixes, the indexer's head weights, the
        /// F32 fixture's projections) as exact row products: each row reduced in one order whatever rows share its step
        /// (TensorSharp's batch-invariant kernel on ggml_cuda; the one-row kernels on direct CUDA, its Q8_0 and Q6_K decode rows
        /// too), where ggml-cuda runs an F32 weight's product of four rows or more on TF32 tiles: a verify window's rows then rounded
        /// apart from the decode rows at their positions (a TF32 router flips a near-tied expert), the legacy's own verify rows
        /// being its single-token products. The F32 fixture's speculative script on ggml_cuda: one output 1.27e-2 from the frozen
        /// legacy before, every output within the lane's rule after (S6, design §7.7).
        /// </summary>
        protected override bool ExactFloatRowProducts(string weight) => _backend is BackendType.GgmlCuda or BackendType.Cuda;

        /// <summary>
        /// ggml_cuda: a pipelined prompt's chunks by its rows (the runtime's default is 256 on GGML): none below
        /// <see cref="GgmlCudaPipelineFromRows"/> (the prompt runs as one step through the stages), 512 rows up to
        /// <see cref="GgmlCudaWideChunkFromRows"/>, 1,024 from there. Each chunk reads every routed expert (288 a layer, top 8) once:
        /// wider chunks read them less often, narrower ones keep the four stages busy on a shorter prompt, and a chunk of a few
        /// rows past the last full one costs a pass through the stages for them. Four A40s at --layer-split 4 (glm-b, UD-Q3_K_XL,
        /// prefill tok/s of the bench's bodies, the legacy's 642 / 808 / 826 / 805 / 750 / 687 at ~512 / 1K / 2K / 4K / 8K / 16K):
        /// 512-row chunks 646-651 / 906-946 / 1,213-1,269 / 1,464-1,487 / 1,527-1,580 / 1,439-1,454; 1,024-row chunks 650 / 805 /
        /// 1,224 / 1,605 / 1,834 / 1,670; 768: 650 / 822 / 1,286 / 1,543 / 1,802 / 1,584; 384: 638 / 952 / 1,216 / 1,415 / 1,450 /
        /// 1,319. A 515-row body in 512-row chunks took a second pass for 3 rows: ~512 TTFT 921-951 ms against 879-892 unpipelined
        /// (the legacy 878). Direct CUDA and ggml_vulkan: their own measured rules below. Elsewhere: the runtime's choice.
        /// </summary>
        protected override int PipelinedPromptChunkRows(int rows) => _backend switch
        {
            BackendType.GgmlCuda => rows < GgmlCudaPipelineFromRows ? GgmlCudaPipelineFromRows : rows < GgmlCudaWideChunkFromRows ? 512 : 1024,
            BackendType.Cuda => rows < CudaPipelineFromRows ? CudaPipelineFromRows : rows < CudaMidChunkFromRows ? 256
                : rows < CudaWideChunkFromRows ? 512 : 1024,
            BackendType.GgmlVulkan => rows < VulkanPipelineFromRows ? VulkanPipelineFromRows : rows < VulkanWideChunkFromRows ? 512 : 1024,
            _ => 0,
        };

        // ggml_vulkan (S6b, decision D67): the runtime's default, 256-row chunks, read every routed expert once a chunk, and on
        // ggml-vulkan a 256-row MUL_MAT_ID took about as long as a 511-row one (GGML_VK_PERF_LOGGER, design §7.9). glm-b, UD-Q3_K_XL,
        // --layer-split 4, prefill tok/s of the bench's bodies at ~512 / 1K / 2K / 4K (TS_PIPELINED_CHUNK arms, one lock hold, ~512
        // TTFT in brackets): the legacy 255.9 (2,181 ms) / 328.3 / 329.4 / 312.2; 256-row chunks 223.9 (2,439) / 321.6 / 386.0 /
        // 426.6; 512 232.1 (2,435) / 359.2 / 499.8 / 587.8; 1,024 239.9 (2,295) / 340.3 / 528.2 / 678.3; 2,048 237.4 (2,302) /
        // 347.6 / 441.5 / 669.7.

        /// <summary>
        /// ggml_cuda over pipelined whole-layer stages: the startup warm-up runs the widest prompt that still runs as one step, one
        /// row short of <see cref="GgmlCudaPipelineFromRows"/>. Its default 2,048 tokens pipeline in 512-row chunks
        /// (<see cref="PipelinedPromptChunkRows"/>), which sized the shared compute arenas for 512 rows, so the first prompt of
        /// 513-639 rows, one step through the stages, grew them on every device inside its step (GLM-5.3 Flash UD-Q3_K_XL over
        /// four A40s: "a 515-row step grew the shared arenas to 258 MiB"; the serving bench's 515-token body, each session's first
        /// such step, at 0.94-0.95x the legacy's prompt rate in every round of an ABBA x 3, where its 511-token bodies were at
        /// 0.93-0.99x, and a later 515-row step at the legacy's). The one-step warm-up covers every narrower step and every
        /// pipelined chunk. Host-served experts keep their short warm-up.
        /// </summary>
        protected override int GgmlPrefillChunkWarmupLength
        {
            get
            {
                int width = base.GgmlPrefillChunkWarmupLength;
                if (width >= 2 || _backend != BackendType.GgmlCuda) return width;
                const int widestStep = GgmlCudaPipelineFromRows - 1;
                return PromptPipelines(2048) && !PromptPipelines(widestStep) ? widestStep : width;
            }
        }

        /// <summary>ggml_vulkan: the fewest pipelined prompt rows that pipeline (in 512-row chunks): 1.25 chunks.</summary>
        internal const int VulkanPipelineFromRows = 640;

        /// <summary>ggml_vulkan: the pipelined prompt rows from which the chunks are 1,024 rows (between the measured 1K and 2K).</summary>
        internal const int VulkanWideChunkFromRows = 1536;

        /// <summary>ggml_cuda: the fewest pipelined prompt rows that pipeline (in 512-row chunks): 1.25 chunks.</summary>
        internal const int GgmlCudaPipelineFromRows = 640;

        /// <summary>ggml_cuda: the pipelined prompt rows from which the chunks are 1,024 rows (between the measured 2K and 4K).</summary>
        internal const int GgmlCudaWideChunkFromRows = 3072;

        // Direct CUDA (S6b, decision D64): the pipelined prompt's chunks by its rows, where the runtime's own choice (the step the
        // device's room fits, up to 2,048 rows) ran a prompt of up to 2,048 rows as one step through the four stages. glm-b,
        // UD-Q3_K_XL, --layer-split 4, prefill tok/s of the bench's bodies at ~512 / 1K / 2K / 4K / 16K (TS_PIPELINED_CHUNK arms,
        // one lock hold): the legacy engine 557 / 691 / 991 / 1,005 / 900; the room's step 468 / 693 / 797 / 1,105 / 1,049;
        // 256-row chunks 588 / 805 / 986 / 1,088 / 993; 512 518 / 800 / 1,111 / 1,311 / 1,213; 1,024 495 / 689 / 1,066 / 1,376 / 1,251.

        /// <summary>Direct CUDA: the fewest pipelined prompt rows that pipeline (in 256-row chunks): 1.25 chunks.</summary>
        internal const int CudaPipelineFromRows = 320;

        /// <summary>Direct CUDA: the pipelined prompt rows from which the chunks are 512 rows (between the measured 1K and 2K).</summary>
        internal const int CudaMidChunkFromRows = 1536;

        /// <summary>Direct CUDA: the pipelined prompt rows from which the chunks are 1,024 rows (between the measured 2K and 4K).</summary>
        internal const int CudaWideChunkFromRows = 3072;

        // ---------------------------------------------------------------- weights

        /// <summary>F32 routed experts (the F32 synthetic fixture) are held as a stack all the same, so every executor's
        /// routed-expert product reads them (as DeepSeek's).</summary>
        protected override bool IsQuantizedLinearWeight(GgufTensorInfo info)
            => info.Type == GgmlTensorType.F32 && info.Shape.Length == 3 && info.Name.Contains("_exps.", StringComparison.Ordinal)
               || base.IsQuantizedLinearWeight(info);

        /// <summary>The hyper-connection sites' scales on the host, and each KDA layer's conv kernels as one constant (under
        /// tensor parallelism each rank's slices of it and of the MLA layers' absorbed per-head weights instead).</summary>
        protected override void PrepareLoadedWeights()
        {
            base.PrepareLoadedWeights();
            Glm5NextSpec p = Spec;
            bool ranks = Mesh.TensorParallel > 1;
            if (AbsorbedOnDevice) PlanAbsorbedOnDevices();
            for (int l = 0; l < p.Layers; l++)
            {
                if (!OwnsLayer(l)) continue;
                foreach (string part in new[] { "attn", "ffn" })
                {
                    string name = LayerName(l, $"hc_{part}_scale.weight");
                    _hc.SetScales(name, HostFloats(name, 3));
                }
                if (!p.IsKda[l])
                {
                    if (ranks && !AbsorbedOnDevice) SliceRankConstants(l, null);
                    continue;
                }
                int inner = p.KdaInner, kernel = p.ConvKernel;
                var values = new float[(long)3 * inner * kernel];
                int at = 0;
                foreach (string part in new[] { "q", "k", "v" })
                {
                    float[] taps = HostFloats(LayerName(l, $"ssm_conv1d_{part}.weight"), inner * kernel);
                    if (taps.Length != inner * kernel)
                        throw new NotSupportedException($"{Family}: layer {l}'s ssm_conv1d_{part} holds {taps.Length} values, not {inner} x {kernel}.");
                    Array.Copy(taps, 0, values, at, taps.Length);
                    at += taps.Length;
                }
                if (ranks)
                {
                    SliceRankConstants(l, values);
                    continue;
                }
                var t = new Tensor(Mesh.Allocator(Mesh.StageOf(l), 0), DType.Float32, 3L * inner, kernel);
                t.SetElementsAsFloat(values);
                HostWritten(t);
                _convKernels[l] = t;
            }
            KeepLatentHeadBlocks();
        }

        /// <summary>The suffix of the latent head products' Q8_0 copies (<see cref="KeepLatentHeadBlocks"/>).</summary>
        internal const string LatentHeadBlocks = ".q8_0";

        /// <summary>
        /// Direct CUDA: each MLA layer's <c>attn_k_b</c> and <c>attn_v_b</c> (Q8_0 in the published checkpoints, [in, out, heads]) kept
        /// beside their F32 tensors (decision D19, the dequantized blocks) as the checkpoint's own blocks, a 2-D weight [in, out ·
        /// heads] (mapped from the file where it can be, so no host copy): decode-size steps take the head products from them as one
        /// grouped product with F32 operands (<see cref="LatentHeadProduct"/>), 8.9 MB a product read where the F32 tensor's
        /// batched mat-vec read 33.5 MB. Elsewhere, and for another type, nothing.
        /// </summary>
        private void KeepLatentHeadBlocks()
        {
            if (_backend != BackendType.Cuda || Mesh.TensorParallel > 1) return;
            Glm5NextSpec p = Spec;
            for (int l = 0; l < p.Layers + DraftLayerCount; l++)
            {
                if (!OwnsLayer(l) || IsRecurrentLayer(l)) continue;
                foreach (string w in new[] { "attn_k_b.weight", "attn_v_b.weight" })
                {
                    string name = LayerName(l, w);
                    if (!_gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.Type != GgmlTensorType.Q8_0 || info.Shape.Length != 3
                        || (long)info.Shape[0] % 128 != 0)
                        continue;
                    long ne0 = (long)info.Shape[0], ne1 = (long)info.Shape[1] * (long)info.Shape[2];
                    long bytes = _gguf.GetTensorByteCount(info);
                    QuantizedWeight q;
                    if (_gguf.TryGetTensorDataPointer(info, out IntPtr mapped))
                        q = QuantizedWeight.CreateExternalView(mapped, bytes, (int)info.Type, ne0, ne1, _gguf);
                    else
                    {
                        IntPtr ptr = QuantizedWeight.AllocateBuffer(bytes);
                        _gguf.ReadTensorDataToNative(info, ptr, bytes);
                        q = new QuantizedWeight(ptr, bytes, (int)info.Type, ne0, ne1);
                    }
                    _quantWeights[name + LatentHeadBlocks] = q;
                }
            }
        }

        private float[] HostFloats(string name, int atLeast)
        {
            if (!_weights.TryGetValue(name, out Tensor t))
                throw new NotSupportedException($"{Family}: {name} is missing (or not a float tensor).");
            float[] v = t.GetElementsAsFloat(checked((int)t.ElementCount()));
            if (v.Length < atLeast) throw new NotSupportedException($"{Family}: {name} holds {v.Length} values, not {atLeast}.");
            return v;
        }

        private void ValidateWeights()
        {
            Glm5NextSpec p = Spec;
            var names = new List<string> { "token_embd.weight", "output_norm.weight" };
            if (DraftLayerCount > 0)
                foreach (string s in NextNWeights) names.Add(LayerName(p.Layers, s));
            for (int l = 0; l < p.Layers; l++)
            {
                if (!OwnsLayer(l)) continue;
                foreach (string s in new[] { "attn_norm.weight", "ffn_norm.weight", "hc_attn_fn.weight", "hc_attn_base.weight",
                             "hc_ffn_fn.weight", "hc_ffn_base.weight", "attn_output.weight" })
                    names.Add(LayerName(l, s));
                string[] block = p.IsKda[l]
                    ? new[] { "attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_f_a.weight", "ssm_f_b.weight", "ssm_dt.bias", "ssm_a",
                        "ssm_beta.weight", "ssm_g_a.weight", "ssm_g_b.weight", "ssm_norm.weight" }
                    : new[] { "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight",
                        "attn_k_b.weight", "attn_v_b.weight", "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.k_norm.weight",
                        "indexer.k_norm.bias", "indexer.proj.weight", "indexer_compressor_gate.weight", "indexer_compressor_ape.weight" };
                foreach (string s in block) names.Add(LayerName(l, s));
                if (p.IsKda[l] && !_convKernels.ContainsKey(l) && !_convKernelRanks.ContainsKey(l))
                    throw new InvalidOperationException($"{Family}: KDA layer {l} has no conv kernels.");
            }
            foreach (string name in names)
                if (!HasWeight(name) && !HasAbsorbed(name) && LoadsHere(name)) throw new InvalidOperationException($"{Family} is missing '{name}'.");
        }

        /// <summary>Whether this process loads <paramref name="name"/>: a node of a multi-node layer split loads only its own layers,
        /// the embedding on the first stage and the head on the last (StandardDecoderModel.ShouldLoadWeight).</summary>
        private bool LoadsHere(string name) => !_gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || ShouldLoadWeight(info);

        public override void Dispose()
        {
            DisposeVision();
            DisposeAbsorbed();
            foreach (Tensor t in _convKernels.Values) t.Dispose();
            _convKernels.Clear();
            foreach (Tensor[] parts in _convKernelRanks.Values)
                foreach (Tensor t in parts) t?.Dispose();
            _convKernelRanks.Clear();
            _deltaRule?.Clear();
            base.Dispose();
        }
    }
}
