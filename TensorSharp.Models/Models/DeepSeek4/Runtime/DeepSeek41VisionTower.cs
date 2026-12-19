// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;

using TensorSharp.Graph;
using TensorSharp.MLX;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4.1's vision tower as graph programs on the executor of the model's allocator (<see cref="NetworkGraph"/>;
    /// docs/design/deepseek-unified.md G11, stage S7): normalized BF16 patches in (<see cref="DeepSeek41ImageProcessor"/>), the
    /// image's span out: START, each merged row of aligned features followed by NEWLINE, END, rows of the text model's width.
    /// The network is the official one (vision.py, as the legacy native encoder TensorSharp.GGML.Native/ggml_ops_deepseek41_vision.cpp
    /// computed it):
    /// <list type="number">
    /// <item>the patch linear over each flattened (3, p, p) patch, with its bias;</item>
    /// <item>blocks: RMS norm (eps 1e-6) times <c>norm1</c>; the fused <c>wqkv</c> product with its bias; a 2-D rotary on q and
    /// k from host tables (each head's halves rotated as pairs (i, i + d/2); the first quarter of the frequencies by the patch
    /// row, the second by its column); attention of every patch over every patch in F32 (scores, softmax, values: the official
    /// math attention, not flash); <c>wo</c> with its bias; the residual; RMS norm times <c>norm2</c>; a SwiGLU MLP (<c>w1</c>
    /// = [gate; up], <c>w2</c>); the residual;</item>
    /// <item>the final RMS norm; each ratio x ratio block of patches gathered channel-major (F.unfold's order: channel, dy, dx;
    /// patches past the grid are zero rows), the aligner <c>w1</c>, exact GELU, <c>w2</c>.</item>
    /// </list>
    /// A BF16 checkpoint (the patch weight BF16) rounds every activation to BF16 where the official model does (after each
    /// product and its bias, each norm, the rotary, the attention, the SiLU and its product, each residual, the GELU); an F32
    /// one computes in F32 throughout.
    /// <para>Both companion formats load: TensorSharp's <c>deepseek41_vision</c> (eng/dsv41-prepare-vision.py: the official
    /// names, BF16 or F32 as stored, the visual router biases <c>layers.N.ffn.gate.bias_vl</c> and the parent tokenizer's
    /// fingerprint) and llama.cpp's mmproj (<c>clip</c>, projector <c>deepseek41v</c>: the matrices loaded as BF16, the
    /// checkpoint's own type, whatever width the file stores, so they compute with BF16 activations; no router biases, which a
    /// llama.cpp text GGUF carries as <c>blk.N.exp_probs_b_vl.bias</c>). Calls are serialized per instance.</para>
    /// </summary>
    public sealed class DeepSeek41VisionTower : IDisposable
    {
        /// <summary>The query rows of one attention piece hold at most this many score bytes (GGML and the tensor executors
        /// materialize the scores: a 1,024-token image has ~9,200 patches, 5.4 GB of scores over 16 heads at once, which the
        /// legacy encoder allocated whole and ran out of on a layer-split A40). 1 GiB: the 1017's largest server image (8,733
        /// patches) encodes at 0.99x the legacy's time on ggml_cuda (256 MiB: 1.19x, 512 MiB: 1.10x; the exact F32 products
        /// pay per piece) and 1.03x on ggml_metal (256 MiB: 1.18x).</summary>
        private const long AttentionScoreBudget = 1L << 30;

        private const float NormEps = 1e-6f;
        private const int MaxCachedGeometries = 4;

        private readonly object _sync = new();
        private readonly Dictionary<long, Geometry> _geometries = new();
        private readonly LinkedList<long> _geometryOrder = new();
        private readonly float[][] _routerBias;
        private readonly bool _packsRotaryViews;
        private readonly DeviceReservation _reservation;
        private bool _weightsUploaded, _disposed;

        /// <summary>Load the tower of the companion at <paramref name="path"/> onto <paramref name="allocator"/> (the text model's;
        /// <paramref name="backend"/> decides the weights' formats). <paramref name="executor"/> replaces the allocator's executor
        /// (tests).</summary>
        public DeepSeek41VisionTower(string path, IAllocator allocator, BackendType backend, IGraphExecutor executor = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(path);
            ArgumentNullException.ThrowIfNull(allocator);
            using var gguf = new GgufFile(path);
            try
            {
                string architecture = gguf.GetString("general.architecture") ?? "";
                if (architecture == "clip") ReadClipMetadata(gguf);
                else if (architecture == "deepseek41_vision") ReadCompanionMetadata(gguf);
                else throw Refuse($"'{Path.GetFileName(path)}' is a '{architecture}' GGUF, not a deepseek41_vision companion or a deepseek41v mmproj");
                Validate();
                Start = Vector(gguf, IsMmproj ? "v.token_embd.img_start" : "image_start", TextDim);
                End = Vector(gguf, IsMmproj ? "v.token_embd.img_end" : "image_end", TextDim);
                Newline = Vector(gguf, IsMmproj ? "v.image_newline" : "image_newline", TextDim);
                if (!IsMmproj)
                {
                    _routerBias = new float[TextLayers][];
                    for (int l = 0; l < TextLayers; l++)
                    {
                        _routerBias[l] = Vector(gguf, $"layers.{l}.ffn.gate.bias_vl", -1);
                        if (l == 0) Experts = _routerBias[0].Length;
                        if (Experts < 1 || Experts > 4096 || _routerBias[l].Length != Experts)
                            throw Refuse("its router biases have inconsistent dimensions");
                    }
                }
                Weights = new NetworkWeights(allocator, backend);
                if (IsMmproj) LoadClipWeights(gguf);
                else LoadCompanionWeights(gguf);
                Bf16Activations = Weights.Get(PatchWeight).SourceFormat == GraphFormat.BF16;
                Graph = new NetworkGraph(Weights, executor, "deepseek41 vision tower") { MaxCachedPlans = 4 };
                // The products keep their activations in F32 where an executor's product kernels would round them (direct
                // CUDA's int8 / F16 activation lanes): BF16 weights times BF16-rounded rows are exact in F32. The managed
                // executor's float products and MLX's keep their own.
                Graph.FloatProducts = Graph.Executor is not (ManagedGraphExecutor or MlxGraphExecutor);
                // GGML's kernels read a strided half-head view where it lies; the tensor executors' do not.
                _packsRotaryViews = Graph.Executor is TensorGraphExecutor;
                ReservedComputeBytes = ComputeBytes(MaxPatches);
                _reservation = ReserveDevice(allocator, backend, Weights.QuantizedBytes + Weights.DenseBytes + ReservedComputeBytes);
            }
            catch
            {
                _reservation?.Dispose();
                Graph?.Dispose();
                Weights?.Dispose();
                throw;
            }
        }

        // ================================================================ metadata

        public int Layers { get; private set; }
        public int Dim { get; private set; }
        public int Heads { get; private set; }
        public int HeadDim => Dim / Heads;
        public int Intermediate { get; private set; }
        public int PatchSize { get; private set; }
        public int DownsampleRatio { get; private set; }
        public int MaxImageTokens { get; private set; }
        public int MinPixels { get; private set; }
        public int MaxWidthHeightRatio { get; private set; }
        public float RopeTheta { get; private set; }

        /// <summary>The text model's width (the span rows' width).</summary>
        public int TextDim { get; private set; }

        /// <summary>The companion's text layer count (TensorSharp's format; 0 for an mmproj).</summary>
        public int TextLayers { get; private set; }

        /// <summary>The routed experts the companion's router biases cover (TensorSharp's format; 0 for an mmproj).</summary>
        public int Experts { get; private set; }

        /// <summary>The checkpoint's image token (129264 for the released V4.1).</summary>
        public int ImageTokenId { get; private set; }

        /// <summary>The parent tokenizer's fingerprint (TensorSharp's format; 0 for an mmproj, which carries none).</summary>
        public ulong TokenizerHash { get; private set; }

        /// <summary>llama.cpp's mmproj (projector deepseek41v): the router biases are the text GGUF's; general.basename /
        /// general.version pair it with its checkpoint.</summary>
        public bool IsMmproj { get; private set; }

        /// <summary>An mmproj's general.basename / general.version (empty when the file does not say).</summary>
        public string SourceBasename { get; private set; } = "";

        public string SourceVersion { get; private set; } = "";

        /// <summary>Every activation is rounded to BF16 as the official model computes (the patch weight is BF16).</summary>
        public bool Bf16Activations { get; }

        /// <summary>The span's delimiter rows (text width).</summary>
        public float[] Start { get; }
        public float[] End { get; }
        public float[] Newline { get; }

        public NetworkWeights Weights { get; }

        public NetworkGraph Graph { get; }

        /// <summary>The image processing this tower expects (patch size, merge ratio, pixel floor, token budget, aspect limit).</summary>
        public DeepSeek41ImageProcessor CreateImageProcessor()
            => new(PatchSize, DownsampleRatio, MinPixels, MaxImageTokens, MaxWidthHeightRatio);

        /// <summary>Text layer <paramref name="layer"/>'s visual router bias from TensorSharp's companion (null for an mmproj).</summary>
        public float[] RouterBias(int layer) => _routerBias == null ? null : (float[])_routerBias[layer].Clone();

        /// <summary>The last encode's wall time (ms).</summary>
        public double LastEncodeMs { get; private set; }

        private static NotSupportedException Refuse(string why) => new($"DeepSeek V4.1 vision: {why}");

        private static uint U32(GgufFile gguf, string key)
        {
            if (!gguf.Metadata.ContainsKey(key)) throw Refuse($"the companion lacks metadata {key}");
            return gguf.GetUint32(key);
        }

        private void ReadCompanionMetadata(GgufFile gguf)
        {
            const string v = "deepseek41.vision.";
            Layers = (int)U32(gguf, v + "num_hidden_layers");
            Dim = (int)U32(gguf, v + "hidden_size");
            Heads = (int)U32(gguf, v + "num_attention_heads");
            Intermediate = (int)U32(gguf, v + "intermediate_size");
            PatchSize = (int)U32(gguf, v + "patch_size");
            DownsampleRatio = (int)U32(gguf, v + "downsample_ratio");
            MaxImageTokens = (int)U32(gguf, v + "max_image_tokens");
            MinPixels = (int)U32(gguf, v + "min_pixels");
            MaxWidthHeightRatio = (int)U32(gguf, v + "max_wh_ratio");
            if (!gguf.Metadata.ContainsKey(v + "rope_theta")) throw Refuse($"the companion lacks metadata {v}rope_theta");
            RopeTheta = gguf.GetFloat32(v + "rope_theta");
            TextDim = (int)U32(gguf, "deepseek41.hidden_size");
            TextLayers = (int)U32(gguf, "deepseek41.num_hidden_layers");
            ImageTokenId = (int)U32(gguf, "deepseek41.image_token_id");
            if (!gguf.Metadata.TryGetValue("deepseek41.tokenizer_hash", out object hash) || hash is not ulong fingerprint)
                throw Refuse("the companion lacks its parent tokenizer fingerprint (deepseek41.tokenizer_hash)");
            TokenizerHash = fingerprint;
            if (TextLayers < 1 || TextLayers > 128) throw Refuse($"a companion for {TextLayers} text layers");
        }

        /// <summary>llama.cpp's mmproj records neither the vision RoPE theta, the 1,024-token budget nor the (absent) aspect limit:
        /// its converter asserts the config values and clip.cpp fixes them, as here; the image token is the checkpoint config's.</summary>
        private void ReadClipMetadata(GgufFile gguf)
        {
            IsMmproj = true;
            if (gguf.GetString("clip.projector_type") != "deepseek41v")
                throw Refuse($"a clip companion must be a deepseek41v projector, not '{gguf.GetString("clip.projector_type")}'");
            if (!gguf.GetBool("clip.has_vision_encoder") || !gguf.GetBool("clip.use_silu"))
                throw Refuse("a deepseek41v companion needs its SwiGLU vision encoder");
            Layers = (int)U32(gguf, "clip.vision.block_count");
            Dim = (int)U32(gguf, "clip.vision.embedding_length");
            Heads = (int)U32(gguf, "clip.vision.attention.head_count");
            Intermediate = (int)U32(gguf, "clip.vision.feed_forward_length");
            PatchSize = (int)U32(gguf, "clip.vision.patch_size");
            DownsampleRatio = (int)U32(gguf, "clip.vision.projector.scale_factor");
            MinPixels = (int)U32(gguf, "clip.vision.image_min_pixels");
            TextDim = (int)U32(gguf, "clip.vision.projection_dim");
            MaxImageTokens = 1024;
            MaxWidthHeightRatio = 0;
            RopeTheta = 10000f;
            ImageTokenId = 129264;
            if (gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon") != 1e-6f)
                throw Refuse("a deepseek41v companion must use RMS norm epsilon 1e-6");
            foreach (string key in new[] { "clip.vision.image_mean", "clip.vision.image_std" })
                if (gguf.GetFloatArray(key) is not { Length: 3 } values || values[0] != 0.5f || values[1] != 0.5f || values[2] != 0.5f)
                    throw Refuse($"a deepseek41v companion must normalize pixels with 0.5: {key}");
            SourceBasename = gguf.GetString("general.basename") ?? "";
            SourceVersion = gguf.GetString("general.version") ?? "";
        }

        private void Validate()
        {
            if (Layers <= 0 || Layers > 128 || Dim <= 0 || Dim > 8192 || Heads <= 0 || Dim % Heads != 0 || HeadDim % 4 != 0
                || Intermediate <= 0 || Intermediate > 65536 || PatchSize <= 0 || PatchSize > 64 || DownsampleRatio <= 0 || DownsampleRatio > 8
                || MaxImageTokens < 4 || MaxImageTokens > 8192 || !(RopeTheta > 0) || !float.IsFinite(RopeTheta) || TextDim <= 0 || TextDim > 65536
                || MinPixels <= 0 || MaxWidthHeightRatio < 0)
                throw Refuse($"invalid companion geometry ({Layers} layers of {Dim}, {Heads} heads, MLP {Intermediate}, patch {PatchSize}, " +
                    $"ratio {DownsampleRatio}, {MaxImageTokens} tokens, rows of {TextDim})");
        }

        private static float[] Vector(GgufFile gguf, string name, int length)
        {
            if (!gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.Shape.Length < 1 || info.NumElements != (long)info.Shape[0])
                throw Refuse($"missing vector {name}");
            float[] values = Floats(gguf, info);
            if (length >= 0 && values.Length != length) throw Refuse($"{name} has {values.Length} values, the text model's rows {length}");
            foreach (float v in values)
                if (!float.IsFinite(v)) throw Refuse($"nonfinite vector {name}");
            return values;
        }

        /// <summary>A tensor's values as F32, BF16 and F16 widened exactly (subnormals kept: a vectorized dequantizer may flush
        /// them, and a flushed subnormal weight moved one BF16 rounding of the 1017 tower's ninth block on Metal).</summary>
        private static float[] Floats(GgufFile gguf, GgufTensorInfo info)
        {
            var values = new float[info.NumElements];
            switch (info.Type)
            {
                case GgmlTensorType.F32:
                    gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
                    break;
                case GgmlTensorType.BF16:
                {
                    byte[] raw = gguf.ReadTensorData(info);
                    for (long i = 0; i < values.LongLength; i++)
                        values[i] = BitConverter.UInt32BitsToSingle((uint)(raw[2 * i] | raw[2 * i + 1] << 8) << 16);
                    break;
                }
                case GgmlTensorType.F16:
                {
                    byte[] raw = gguf.ReadTensorData(info);
                    for (long i = 0; i < values.LongLength; i++)
                        values[i] = (float)BitConverter.UInt16BitsToHalf((ushort)(raw[2 * i] | raw[2 * i + 1] << 8));
                    break;
                }
                default:
                    NativeDequant.DequantizeToFloat32((int)info.Type, gguf.ReadTensorData(info), 0, values, 0, values.LongLength);
                    break;
            }
            return values;
        }

        // ================================================================ weights (by their official names)

        private const string PatchWeight = "vision.patch_embed.proj.weight";

        /// <summary>TensorSharp's companion: every <c>vision.*</c> / <c>aligner.*</c> tensor as stored (BF16 or F32); vectors
        /// as F32.</summary>
        private void LoadCompanionWeights(GgufFile gguf)
        {
            foreach (var (name, input, output) in Matrices())
            {
                if (!gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.NumElements != (long)input * output
                    || (long)info.Shape[0] != input)
                    throw Refuse($"missing or misshapen tensor {name} (expected [{input}, {output}])");
                if (info.Type is not (GgmlTensorType.BF16 or GgmlTensorType.F32)) throw Refuse($"vision matrix must be BF16 or F32: {name}");
                AddMatrix(name, Floats(gguf, info), input, output, info.Type == GgmlTensorType.BF16);
            }
            foreach (var (name, length) in Vectors())
            {
                if (!gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.Type is not (GgmlTensorType.BF16 or GgmlTensorType.F32))
                    throw Refuse($"missing tensor {name} (BF16 or F32)");
                Weights.AddF32(name, Vector(gguf, name, length), length);
            }
        }

        /// <summary>llama.cpp's mmproj: the clip names mapped onto the official ones, the fused SwiGLU w1 = [gate; up], the patch
        /// convolution [p, p, 3, dim] as the [3 p p, dim] linear (the same values in the same order). Matrices as BF16, vectors as
        /// F32; every tensor of the file must be consumed (an unknown one is a format this tower would compute without).</summary>
        private void LoadClipWeights(GgufFile gguf)
        {
            var used = new HashSet<string>(StringComparer.Ordinal);
            float[] Read(string name, long elements)
            {
                if (!gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.NumElements != elements)
                    throw Refuse($"missing or misshapen tensor {name}");
                if (info.Type is not (GgmlTensorType.F16 or GgmlTensorType.BF16 or GgmlTensorType.F32))
                    throw Refuse($"deepseek41v tensor must be F16, BF16 or F32: {name}");
                used.Add(name);
                return Floats(gguf, info);
            }
            int p = PatchSize;
            AddMatrix(PatchWeight, Read("v.patch_embd.weight", 3L * p * p * Dim), 3 * p * p, Dim, bf16: true);
            for (int l = 0; l < Layers; l++)
            {
                string from = $"v.blk.{l}.", to = $"vision.blocks.{l}.";
                AddMatrix(to + "attn.wqkv.weight", Read(from + "attn_qkv.weight", 3L * Dim * Dim), Dim, 3 * Dim, bf16: true);
                AddMatrix(to + "attn.wo.weight", Read(from + "attn_out.weight", (long)Dim * Dim), Dim, Dim, bf16: true);
                float[] gate = Read(from + "ffn_gate.weight", (long)Dim * Intermediate), up = Read(from + "ffn_up.weight", (long)Dim * Intermediate);
                var w1 = new float[gate.LongLength + up.LongLength];
                gate.CopyTo(w1, 0);
                up.CopyTo(w1, gate.LongLength);
                AddMatrix(to + "mlp.w1.weight", w1, Dim, 2 * Intermediate, bf16: true);
                AddMatrix(to + "mlp.w2.weight", Read(from + "ffn_down.weight", (long)Intermediate * Dim), Intermediate, Dim, bf16: true);
            }
            int merged = Dim * DownsampleRatio * DownsampleRatio;
            AddMatrix("aligner.w1.weight", Read("mm.1.weight", (long)merged * TextDim), merged, TextDim, bf16: true);
            AddMatrix("aligner.w2.weight", Read("mm.2.weight", (long)TextDim * TextDim), TextDim, TextDim, bf16: true);
            var clip = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["vision.patch_embed.proj.bias"] = "v.patch_embd.bias",
                ["vision.norm.weight"] = "v.post_ln.weight",
                ["aligner.w1.bias"] = "mm.1.bias",
                ["aligner.w2.bias"] = "mm.2.bias",
            };
            for (int l = 0; l < Layers; l++)
            {
                string from = $"v.blk.{l}.", to = $"vision.blocks.{l}.";
                clip[to + "norm1.weight"] = from + "ln1.weight";
                clip[to + "norm2.weight"] = from + "ln2.weight";
                clip[to + "attn.wqkv.bias"] = from + "attn_qkv.bias";
                clip[to + "attn.wo.bias"] = from + "attn_out.bias";
            }
            foreach (var (name, length) in Vectors())
                Weights.AddF32(name, Read(clip[name], length), length);
            used.UnionWith(new[] { "v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline" });
            foreach (string name in gguf.Tensors.Keys)
                if (!used.Contains(name)) throw Refuse($"unexpected tensor in deepseek41v companion: {name}");
        }

        /// <summary>The products: (official name, input width, output rows).</summary>
        private IEnumerable<(string Name, int Input, int Output)> Matrices()
        {
            yield return (PatchWeight, 3 * PatchSize * PatchSize, Dim);
            for (int l = 0; l < Layers; l++)
            {
                string p = $"vision.blocks.{l}.";
                yield return (p + "attn.wqkv.weight", Dim, 3 * Dim);
                yield return (p + "attn.wo.weight", Dim, Dim);
                yield return (p + "mlp.w1.weight", Dim, 2 * Intermediate);
                yield return (p + "mlp.w2.weight", Intermediate, Dim);
            }
            yield return ("aligner.w1.weight", Dim * DownsampleRatio * DownsampleRatio, TextDim);
            yield return ("aligner.w2.weight", TextDim, TextDim);
        }

        /// <summary>The vectors: (official name, length).</summary>
        private IEnumerable<(string Name, int Length)> Vectors()
        {
            yield return ("vision.patch_embed.proj.bias", Dim);
            for (int l = 0; l < Layers; l++)
            {
                string p = $"vision.blocks.{l}.";
                yield return (p + "norm1.weight", Dim);
                yield return (p + "norm2.weight", Dim);
                yield return (p + "attn.wqkv.bias", 3 * Dim);
                yield return (p + "attn.wo.bias", Dim);
            }
            yield return ("vision.norm.weight", Dim);
            yield return ("aligner.w1.bias", TextDim);
            yield return ("aligner.w2.bias", TextDim);
        }

        /// <summary>A product weight [input, output]: BF16 blocks (values rounded to nearest BF16, as ggml's fp32_to_bf16; an F16
        /// or BF16 source is BF16-representable but for F16 subnormals) or F32.</summary>
        private void AddMatrix(string name, float[] values, int input, int output, bool bf16)
        {
            if (!bf16)
            {
                Weights.AddF32(name, values, input, output);
                return;
            }
            var raw = new byte[values.LongLength * 2];
            for (long i = 0; i < values.LongLength; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits(values[i]);
                ushort half = (bits & 0x7fffffffu) > 0x7f800000u
                    ? (ushort)((bits >> 16) | 64)
                    : (ushort)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                raw[2 * i] = (byte)half;
                raw[2 * i + 1] = (byte)(half >> 8);
            }
            Weights.AddRaw(name, GraphFormat.BF16, raw, input, output);
        }

        // ================================================================ encoding

        /// <summary>The span rows an image of <paramref name="patchRows"/> x <paramref name="patchColumns"/> patches takes:
        /// START, each merged row and its NEWLINE, END.</summary>
        public int SpanRows(int patchRows, int patchColumns)
        {
            long rows = (patchRows + DownsampleRatio - 1) / DownsampleRatio, columns = (patchColumns + DownsampleRatio - 1) / DownsampleRatio;
            return checked((int)(rows * (columns + 1) + 2));
        }

        /// <summary>
        /// The span of an image's patches [<paramref name="patchRows"/> * <paramref name="patchColumns"/>, 3, p, p] (normalized and
        /// BF16-rounded: <see cref="DeepSeek41ImageProcessor"/>), [span rows * <see cref="TextDim"/>] host values: START, the
        /// aligned features of each merged row and NEWLINE, END.
        /// </summary>
        public float[] EncodeSpan(float[] patches, int patchRows, int patchColumns)
        {
            ArgumentNullException.ThrowIfNull(patches);
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (patchRows <= 0 || patchColumns <= 0 || patchRows > 65536 || patchColumns > 65536)
                throw new ArgumentOutOfRangeException(nameof(patchRows), $"a {patchRows} x {patchColumns} patch grid");
            int span = SpanRows(patchRows, patchColumns);
            if (span > MaxImageTokens) throw new ArgumentException($"a {patchRows} x {patchColumns} patch grid takes {span} rows, past the companion's {MaxImageTokens}");
            int patchValues = 3 * PatchSize * PatchSize, n = patchRows * patchColumns;
            if (patches.LongLength != (long)n * patchValues)
                throw new ArgumentException($"{patches.Length} patch values for a {patchRows} x {patchColumns} grid of {patchValues}");
            long started = Stopwatch.GetTimestamp();
            Geometry geo = GeometryOf(patchRows, patchColumns);
            float[] aligned;
            lock (_sync)
            {
                aligned = (float[])Graph.Run(b => b.Output(EmitTower(b, b.Input(patches, patchValues, n), geo)))[0].Clone();
            }
            if (_reservation != null && !_weightsUploaded)
            {
                // The weights are on the device now, and the device's readings count them.
                _weightsUploaded = true;
                _reservation.Bytes = ReservedComputeBytes;
            }
            foreach (float v in aligned)
                if (!float.IsFinite(v)) throw new InvalidOperationException("DeepSeek V4.1 vision produced nonfinite embeddings");
            var output = new float[(long)span * TextDim];
            int row = 0;
            void Copy(float[] source, long from, int rows)
            {
                Array.Copy(source, from, output, (long)row * TextDim, (long)rows * TextDim);
                row += rows;
            }
            Copy(Start, 0, 1);
            for (int y = 0; y < geo.MergedRows; y++)
            {
                Copy(aligned, (long)y * geo.MergedColumns * TextDim, geo.MergedColumns);
                Copy(Newline, 0, 1);
            }
            Copy(End, 0, 1);
            LastEncodeMs = (Stopwatch.GetTimestamp() - started) * 1000.0 / Stopwatch.Frequency;
            return output;
        }

        // ================================================================ geometry

        /// <summary>Host tables of one patch grid: the rotary's cos / sin [d/2, 1, n] per patch, and the merge's gather of each
        /// merged block's patches (channel-major after the permute), a patch past the grid reading the zero row n.</summary>
        internal sealed class Geometry
        {
            public int Rows, Columns, Patches, MergedRows, MergedColumns;
            public float[] Cos, Sin;
            public int[] Gather;
        }

        internal Geometry GeometryOf(int rows, int columns)
        {
            long key = ((long)rows << 32) | (uint)columns;
            lock (_geometries)
            {
                if (_geometries.TryGetValue(key, out Geometry cached))
                {
                    _geometryOrder.Remove(key);
                    _geometryOrder.AddFirst(key);
                    return cached;
                }
            }
            Geometry g = MakeGeometry(rows, columns);
            lock (_geometries)
            {
                if (_geometries.TryAdd(key, g))
                {
                    _geometryOrder.AddFirst(key);
                    while (_geometryOrder.Count > MaxCachedGeometries)
                    {
                        _geometries.Remove(_geometryOrder.Last.Value);
                        _geometryOrder.RemoveLast();
                    }
                }
                return _geometries[key];
            }
        }

        /// <summary>The legacy encoder's tables bit for bit: the inverse frequency 1 / theta^(2 (i mod d/4) / (d/2)) in F32
        /// (rounded before the position multiplies it), the angle row * f for the first d/4 entries and column * f for the rest,
        /// cosine and sine from one platform sincosf (the legacy's compiled loop).</summary>
        private Geometry MakeGeometry(int rows, int columns)
        {
            int n = rows * columns, half = HeadDim / 2, ratio = DownsampleRatio;
            var cos = new float[(long)n * half];
            var sin = new float[cos.LongLength];
            var inverse = new float[half];
            for (int i = 0; i < half; i++)
            {
                float exponent = (float)(2 * (i % (half / 2))) / half;
                inverse[i] = 1.0f / MathF.Pow(RopeTheta, exponent);
            }
            for (int y = 0; y < rows; y++)
                for (int x = 0; x < columns; x++)
                    for (int i = 0; i < half; i++)
                    {
                        float angle = (i < half / 2 ? y : x) * inverse[i];
                        long at = (long)(y * columns + x) * half + i;
                        // One sincosf, as the legacy's compiled loop calls (clang pairs its cos and sin of one angle; on macOS
                        // __sincosf_stret parts from cosf/sinf in ~1% of entries, which moved the 1017's rows from block 9 on).
                        (sin[at], cos[at]) = MathF.SinCos(angle);
                    }
            int mh = (rows + ratio - 1) / ratio, mw = (columns + ratio - 1) / ratio;
            var gather = new int[(long)mh * mw * ratio * ratio];
            for (int by = 0; by < mh; by++)
                for (int bx = 0; bx < mw; bx++)
                    for (int dy = 0; dy < ratio; dy++)
                        for (int dx = 0; dx < ratio; dx++)
                        {
                            int y = by * ratio + dy, x = bx * ratio + dx;
                            gather[((by * mw + bx) * ratio + dy) * ratio + dx] = y < rows && x < columns ? y * columns + x : n;
                        }
            return new Geometry { Rows = rows, Columns = columns, Patches = n, MergedRows = mh, MergedColumns = mw, Cos = cos, Sin = sin, Gather = gather };
        }

        // ================================================================ the network

        private NetValue Round(NetworkBuilder b, NetValue x) => Bf16Activations ? b.RoundBf16(x) : x;

        /// <summary>The legacy encoder's precision requests on GGML: every product accumulates in F32 (but a BF16 weight's on
        /// ggml_cuda, whose cuBLAS BF16 product returns F32 already), and the F32 x F32 products (attention, an F32 tower's
        /// weights) keep F32 operands: ggml-metal's F32 matrix kernels (not its tensor-API ones), and on ggml_cuda, which refuses
        /// the request itself on Ampere and newer, TensorSharp's exact F32 product (the graph builder's lowering of the request
        /// there; the legacy's precise_matmul). ggml-vulkan refuses the operand request too and has no such product: the legacy
        /// encoder cannot run there at all, the runtime asks it for the F32 accumulation only.</summary>
        private (int Acc, int Src) Precision(bool bf16Weight)
        {
            if (Weights.Backend is not (BackendType.GgmlCpu or BackendType.GgmlMetal or BackendType.GgmlCuda or BackendType.GgmlVulkan)) return (0, 0);
            bool cuda = Weights.Backend == BackendType.GgmlCuda;
            bool operands = Weights.Backend is BackendType.GgmlCpu or BackendType.GgmlMetal or BackendType.GgmlCuda;
            if (bf16Weight) return (cuda ? 0 : NetworkBuilder.PrecisionF32Value, 0);
            return (NetworkBuilder.PrecisionF32Value, operands ? NetworkBuilder.PrecisionF32Value : 0);
        }

        /// <summary>prefix.weight · x (+ its bias) with the tower's precision requests. Rows that are not normalized
        /// (<paramref name="unnormalized"/>: the SwiGLU into mlp.w2) enter through <see cref="NetworkBuilder.HalfSafeRows"/> where
        /// products of several rows read F16 operands, the product's row times their scale.</summary>
        private NetValue Linear(NetworkBuilder b, NetValue x, string prefix, bool bias, bool unnormalized = false)
        {
            NetValue w = b.Weight(prefix + ".weight");
            var (acc, src) = Precision(Weights.Get(prefix + ".weight").SourceFormat == GraphFormat.BF16);
            NetValue scale = default;
            if (unnormalized) (x, scale) = b.HalfSafeRows(x);
            NetValue y = b.MatMul(w, x, acc, src);
            if (scale.Valid) y = b.Mul(y, scale);
            if (bias) y = b.Add(y, b.Vector(prefix + ".bias", w.Ne1));
            return Round(b, y);
        }

        private NetValue Norm(NetworkBuilder b, NetValue x, string weight) => Round(b, b.RmsNorm(x, NormEps, b.Vector(weight, Dim)));

        /// <summary>The activations [<see cref="Dim"/>, patches] after the patch linear and the first <paramref name="layers"/>
        /// blocks (before the final norm), host values: probes compare them with the legacy encoder's traces.</summary>
        internal float[] BlocksForTests(float[] patches, int patchRows, int patchColumns, int layers)
        {
            Geometry geo = GeometryOf(patchRows, patchColumns);
            int values = 3 * PatchSize * PatchSize;
            lock (_sync)
                return (float[])Graph.Run(b => b.Output(EmitTower(b, b.Input(patches, values, geo.Patches), geo, layers)))[0].Clone();
        }

        /// <summary>The whole tower over [3 p p, patches] patches: [<see cref="TextDim"/>, merged rows * merged columns]; with
        /// <paramref name="blocksOnly"/> &gt;= 0 the activations after that many blocks instead.</summary>
        internal NetValue EmitTower(NetworkBuilder b, NetValue patches, Geometry geo, int blocksOnly = -1)
        {
            int n = geo.Patches, d = HeadDim, half = d / 2, ratio = DownsampleRatio;
            NetValue cos = b.Input(geo.Cos, half, 1, n), sin = b.Input(geo.Sin, half, 1, n);
            NetValue x = Linear(b, Round(b, patches), "vision.patch_embed.proj", bias: true);
            float scale = 1f / MathF.Sqrt(d);
            for (int l = 0; l < (blocksOnly >= 0 ? blocksOnly : Layers); l++)
            {
                string p = $"vision.blocks.{l}";
                NetValue residual = x;
                NetValue qkv = Linear(b, Norm(b, x, p + ".norm1.weight"), p + ".attn.wqkv", bias: true);   // [3 dim, n]
                NetValue q = Rotate(b, qkv, 0, n, cos, sin), k = Rotate(b, qkv, 1, n, cos, sin);
                NetValue v = b.View(qkv, new long[] { d, Heads, n }, new long[] { d * 4L, 3L * Dim * 4 }, 2L * Dim * 4);
                NetValue attended = Round(b, Attend(b, q, k, v, n, scale));
                x = Round(b, b.Add(residual, Linear(b, attended, p + ".attn.wo", bias: true)));
                residual = x;
                NetValue upGate = Linear(b, Norm(b, x, p + ".norm2.weight"), p + ".mlp.w1", bias: false);       // [2 ff, n]
                NetValue gate = b.Cont(b.View(upGate, new long[] { Intermediate, n }, new long[] { 2L * Intermediate * 4 }, 0));
                NetValue up = b.View(upGate, new long[] { Intermediate, n }, new long[] { 2L * Intermediate * 4 }, (long)Intermediate * 4);
                if (_packsRotaryViews) up = b.Cont(up);
                NetValue hidden = Round(b, b.Mul(Round(b, b.Silu(gate)), up));
                x = Round(b, b.Add(residual, Linear(b, hidden, p + ".mlp.w2", bias: false, unnormalized: true)));
            }
            if (blocksOnly >= 0) return x;
            x = Norm(b, x, "vision.norm.weight");
            // F.unfold's order: each merged column channel-major (channel, dy, dx); a patch past the grid is a zero row after
            // the final norm, not an extra patch through the blocks.
            int merged = geo.MergedRows * geo.MergedColumns;
            x = b.GetRows(b.Concat(x, b.Zeros(Dim, 1), 1), b.InputI32(geo.Gather));                       // [dim, r² merged]
            x = b.Reshape(b.Cont(b.Permute(b.Reshape(x, Dim, ratio * ratio, merged), 1, 0, 2, 3)), (long)Dim * ratio * ratio, merged);
            x = Linear(b, x, "aligner.w1", bias: true);
            x = Round(b, b.GeluErf(x));
            return Linear(b, x, "aligner.w2", bias: true);
        }

        /// <summary>The 2-D rotary over part <paramref name="index"/> (q 0, k 1) of the qkv rows [3 dim, n], [d, heads, n] out:
        /// each head's halves (i, i + d/2) turned by the patch's angles, (a cos - b sin, b cos + a sin), as the legacy encoder's
        /// ops (strided views of the qkv rows where the executor reads them).</summary>
        private NetValue Rotate(NetworkBuilder b, NetValue qkv, int index, int n, NetValue cos, NetValue sin)
        {
            int half = HeadDim / 2;
            long rowBytes = 3L * Dim * 4, offset = (long)index * Dim * 4;
            NetValue first = b.View(qkv, new[] { (long)half, Heads, n }, new[] { (long)HeadDim * 4, rowBytes }, offset);
            NetValue second = b.View(qkv, new[] { (long)half, Heads, n }, new[] { (long)HeadDim * 4, rowBytes }, offset + half * 4L);
            if (_packsRotaryViews)
            {
                first = b.Cont(first);
                second = b.Cont(second);
            }
            NetValue a = b.Sub(b.Mul(first, cos), b.Mul(second, sin));
            NetValue c = b.Add(b.Mul(second, cos), b.Mul(first, sin));
            return Round(b, b.Concat(a, c, 0));
        }

        /// <summary>Every patch over every patch, as products in F32 (the official math attention): [d * heads, n], in pieces of
        /// query rows where the scores of all rows at once would pass <see cref="AttentionScoreBudget"/>.</summary>
        private NetValue Attend(NetworkBuilder b, NetValue q, NetValue k, NetValue v, int n, float scale)
        {
            int chunk = QueryChunk(n);
            var (acc, src) = Precision(bf16Weight: false);
            NetValue Piece(NetValue rows) => SplitsProbabilities
                ? AttendSplit(b, rows, k, v, scale)
                : b.AttentionByProducts(rows, k, v, scale, default, acc, src);
            if (chunk >= n) return Piece(q);
            var pieces = new List<NetValue>();
            for (int at = 0; at < n; at += chunk)
                pieces.Add(Piece(b.Slice(q, 2, at, Math.Min(chunk, n - at))));
            while (pieces.Count > 1)
            {
                var next = new List<NetValue>((pieces.Count + 1) / 2);
                for (int i = 0; i < pieces.Count; i += 2)
                    next.Add(i + 1 < pieces.Count ? b.Concat(pieces[i], pieces[i + 1], 1) : pieces[i]);
                pieces = next;
            }
            return pieces[0];
        }

        /// <summary>
        /// Whether the attention's probabilities enter the values' product as two parts (<see cref="AttendSplit"/>): a BF16 tower
        /// on an executor whose F32 products round their operands (MLX on M5 truncates them to TF32; ggml-vulkan's matrix
        /// kernels take them at F16), where the legacy encoder multiplied in F32. Its other products need nothing: a BF16
        /// tower's weights and activations (q, k, v included) are BF16 values, which those formats hold exactly where they are
        /// in range. ggml_cuda multiplies in F32 itself (<see cref="Precision"/>). Settable (probes measure both).
        /// </summary>
        public bool SplitsProbabilities
        {
            get => _splitsProbabilities ?? (Bf16Activations && (Graph.Executor is MlxGraphExecutor || Weights.Backend == BackendType.GgmlVulkan));
            set => _splitsProbabilities = value;
        }

        private bool? _splitsProbabilities;

        /// <summary>
        /// Attention as products where F32 products take TF32 operands: the scores of BF16 q and k (exact in TF32), softmax in F32,
        /// then the values times the probabilities split as P = hi + lo (hi = P rounded to BF16, lo = P - hi; both products
        /// exact but for lo's own TF32 rounding, about 2^-18 of P): an F32-accurate result where one product of P would lose
        /// 2^-11 of it (enough to move the attention's BF16 rounding).
        /// </summary>
        private NetValue AttendSplit(NetworkBuilder b, NetValue q, NetValue k, NetValue v, float scale)
        {
            long d = q.Ne0, heads = q.Ne1, rows = q.Ne2, keys = k.Ne2;
            NetValue qp = b.Cont(b.Permute(q, 0, 2, 1, 3));                                      // [d, rows, heads]
            NetValue kp = b.Cont(b.Permute(k, 0, 2, 1, 3));                                      // [d, keys, heads]
            NetValue scores = b.MatMul(kp, qp);                                                   // [keys, rows, heads]
            NetValue p = b.Op(GraphOp.SoftMaxExt, new[] { scores }, new[] { keys, rows, heads }, default, new[] { scale, 0f });
            NetValue hi = b.RoundBf16(p), lo = b.Sub(p, hi);
            NetValue vt = b.Cont(b.Permute(v, 1, 2, 0, 3));                                      // [keys, d, heads]
            NetValue o = b.Add(b.MatMul(vt, hi), b.MatMul(vt, lo));                                // [d, rows, heads]
            return b.Reshape(b.Cont(b.Permute(o, 0, 2, 1, 3)), d * heads, rows);
        }

        /// <summary>The score bytes one attention piece may hold (default 1 GiB; probes vary it).</summary>
        public long AttentionScoreBudgetBytes { get; set; } = AttentionScoreBudget;

        private int QueryChunk(int n)
        {
            long perRow = (long)Heads * n * sizeof(float);
            long rows = AttentionScoreBudgetBytes / perRow / 64 * 64;
            return rows >= n ? n : (int)Math.Max(64, rows);
        }

        // ================================================================ device memory

        /// <summary>The patches of the largest image the token budget allows (each merged token a ratio² block).</summary>
        private long MaxPatches => (long)MaxImageTokens * DownsampleRatio * DownsampleRatio;

        /// <summary>The device memory the compute of the largest image takes beyond the weights.</summary>
        internal long ReservedComputeBytes { get; }

        /// <summary>Per patch row, the widest activations a block keeps live (the MLP's [2 ff] rows and the residual stream's
        /// copies) times what the executor keeps, plus one attention piece's scores.</summary>
        internal long ComputeBytes(long patches)
        {
            long perRow = (2L * Intermediate + 4L * Dim) * sizeof(float);
            return patches * perRow * 3 + 2 * AttentionScoreBudget;
        }

        private DeviceReservation ReserveDevice(IAllocator allocator, BackendType backend, long bytes)
        {
            DeviceReservation reservation = backend switch
            {
                BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.GgmlMetal
                    => GpuMemoryBudget.Reserve(backend, GpuMemoryBudget.GgmlDevice, "deepseek41 vision tower", bytes),
                BackendType.Cuda when allocator is TensorSharp.Cuda.CudaAllocator cuda => GpuMemoryBudget.Reserve(backend, cuda.DeviceId,
                    "deepseek41 vision tower", bytes),
                _ => null,
            };
            if (reservation != null)
                Console.WriteLine($"deepseek41 vision tower: {bytes / 1048576.0:F0} MiB reserved on {backend} device {reservation.Device} " +
                    $"({(Weights.QuantizedBytes + Weights.DenseBytes) / 1048576.0:F0} MiB of weights until the first image, " +
                    $"{ReservedComputeBytes / 1048576.0:F0} MiB for a {MaxImageTokens}-token image's compute)");
            return reservation;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _reservation?.Dispose();
            Graph?.Dispose();
            Weights?.Dispose();
            lock (_geometries)
            {
                _geometries.Clear();
                _geometryOrder.Clear();
            }
        }
    }
}
