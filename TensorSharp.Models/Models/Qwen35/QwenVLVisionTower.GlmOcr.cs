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
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// GLM-5.3 Flash's vision tower (mmproj projector type <c>glm5v</c>, as published, or <c>glm5next</c>): the GLM-OCR ViT and the GLM4V merger, llama.cpp's
    /// <c>clip_graph_glm5next</c> / <c>clip_graph_glm4v</c>, as the Qwen-VL program with its differences as flags
    /// (docs/design/glm53flash-unified.md D8):
    /// <list type="bullet">
    /// <item>RMS norms without biases where Qwen-VL has LayerNorms (<c>ln1</c>, <c>ln2</c>, <c>v.post_ln</c>);</item>
    /// <item>a per-head RMS norm of q and k (<c>attn_q_norm</c> / <c>attn_k_norm</c>, one [head] weight shared by every head)
    /// before the 2-D rotary;</item>
    /// <item>the blocks' FFN a clamped SwiGLU with biases (<c>ffn_gate</c>, <c>ffn_up</c>, <c>ffn_down</c>; gate &lt;= L, up in
    /// [-L, L], L = <c>clip.vision.swiglu_limit</c>);</item>
    /// <item>no learned position grid;</item>
    /// <item>the merger: the 2 x 2 patch-merger conv (<c>mm.patch_merger</c>) as a linear over the block-ordered groups (its
    /// kernel re-laid out at load), <c>mm.model.fc</c> (no bias), LayerNorm (<c>mm.post_norm</c>, eps 1e-5), exact GELU, and a
    /// clamped SwiGLU (<c>mm.gate</c> / <c>mm.up</c> / <c>mm.down</c>, no biases) to rows of the text model's width.</item>
    /// </list>
    /// The patch embedding (two summed conv slices), the block order, the 2-D rotary, the attention and the encode machinery are
    /// the Qwen-VL tower's. The legacy encoder (deleted at stage S11) is the oracle: stage S7's frozen rows.
    /// </summary>
    public sealed partial class QwenVLVisionTower
    {
        /// <summary>The mmproj projector type of GLM-5.3 Flash's tower (the synthetic fixtures' and the legacy encoder's name).</summary>
        public const string GlmOcrProjector = "glm5next";

        /// <summary>The projector type the published mmproj files carry (unsloth/GLM-5.3-Flash-GGUF a38483c8: mmproj-F16 and
        /// mmproj-BF16 say <c>glm5v</c>); the same tower.</summary>
        public const string GlmOcrPublishedProjector = "glm5v";

        /// <summary>Whether <paramref name="projector"/> names GLM-5.3 Flash's tower.</summary>
        public static bool IsGlmOcrProjector(string projector) => projector is GlmOcrProjector or GlmOcrPublishedProjector;

        private const string MergerKernel = "mm.patch_merger.weight";
        private const string MergerLinear = "mm.patch_merger.linear";
        private const string MergerBias = "mm.patch_merger.bias";

        /// <summary>The merger's LayerNorm epsilon (fixed in GLM4V's merger, not stored).</summary>
        private const float GlmOcrMergerNormEps = 1e-5f;

        private readonly bool _glmOcr;
        private readonly GlmOcrPolicy _glmOcrPolicy;

        /// <summary>Whether this is GLM-5.3 Flash's GLM-OCR tower (<see cref="FromGlmOcr(string, IAllocator, BackendType)"/>).</summary>
        public bool IsGlmOcr => _glmOcr;

        /// <summary>The SwiGLU clamp of the GLM-OCR tower's blocks and merger (0: none; other towers 0).</summary>
        public float SwigluLimit { get; private set; }

        /// <summary>Load GLM-5.3 Flash's vision tower from its mmproj (<c>clip.projector_type</c> <c>glm5v</c> or <c>glm5next</c>) onto
        /// <paramref name="allocator"/> (<paramref name="backend"/> decides the weights' formats and the products' precision).</summary>
        public static QwenVLVisionTower FromGlmOcr(string mmProjPath, IAllocator allocator, BackendType backend)
            => FromGlmOcr(mmProjPath, allocator, backend, executor: null, policy: null);

        /// <summary><see cref="FromGlmOcr(string, IAllocator, BackendType)"/> on <paramref name="executor"/> (null: the allocator's)
        /// with <paramref name="policy"/>'s precision (null: <see cref="GlmOcrPolicy.For"/> the backend), for the tests and the
        /// encode-time benches that measure the candidates.</summary>
        internal static QwenVLVisionTower FromGlmOcr(string mmProjPath, IAllocator allocator, BackendType backend, IGraphExecutor executor,
            GlmOcrPolicy policy)
            => new(OpenMmproj(mmProjPath), ownsFile: true, miniMaxH3: false, glmOcr: policy ?? GlmOcrPolicy.For(backend), allocator, backend,
                mergerGeluErf: true, blockGeluErf: false, qwenImage21Companion: false, executor);

        /// <summary>The policy the tower runs with (tests print it).</summary>
        internal GlmOcrPolicy Policy => _glmOcrPolicy;

        /// <summary>
        /// The GLM-OCR tower's precision per backend: how its weights are held and how its products and attention run. The
        /// legacy encoder held every weight as F32 (it dequantized the BF16 mmproj at load) and ran its blocks as one ggml graph
        /// (F32 flash attention on CPU and Metal; on CUDA and Vulkan the attention as F32-accumulated products around the softmax)
        /// and its merger op by op; on direct CUDA it encoded on the managed CPU path. Each default is chosen by measurement
        /// against that oracle (docs/design/glm53flash-unified.md section 7.4).
        /// </summary>
        internal sealed record GlmOcrPolicy
        {
            /// <summary>F16 / BF16 product weights held as F32 (<see cref="NetworkWeights.FloatProductsAsF32"/>).</summary>
            public bool F32Weights { get; init; } = true;

            /// <summary>BF16 product weights held as F16 (<see cref="NetworkWeights.BFloat16ProductsAsF16"/>).</summary>
            public bool BFloat16AsF16 { get; init; }

            /// <summary>Keys and values rounded to F16 before GGML's flash attention (<see cref="NetworkGraph.AttentionHalfKv"/>).</summary>
            public bool HalfKv { get; init; }

            /// <summary>The attention as products around a softmax (<see cref="NetworkGraph.AttentionByProducts"/>).</summary>
            public bool AttentionByProducts { get; init; }

            /// <summary><see cref="NetworkGraph.AttentionProductOperands"/>.</summary>
            public long AttentionProductOperands { get; init; }

            /// <summary><see cref="NetworkGraph.AttentionPrecision"/>.</summary>
            public long AttentionPrecision { get; init; } = GraphAttentionPrecision.F32Accumulation;

            /// <summary>The products' accumulation and operand precision requests (0: the backend's default).</summary>
            public int ProductAccumulation { get; init; }

            /// <summary><see cref="ProductAccumulation"/>'s operand half.</summary>
            public int ProductOperands { get; init; }

            /// <summary>The patch product's operand precision (0: the products' requests).</summary>
            public int PatchOperands { get; init; }

            /// <summary><see cref="NetworkGraph.FloatProducts"/> and <see cref="NetworkGraph.WideTokenProducts"/> (direct CUDA's
            /// F32 GEMM over float weights).</summary>
            public bool FloatProducts { get; init; }

            /// <summary>Product weights at their nearest TF32 values and their inputs rounded so (MLX on M5, whose F32 products
            /// truncate their operands to TF32).</summary>
            public bool NearestTf32 { get; init; }

            /// <summary>
            /// The default per backend:
            /// <list type="bullet">
            /// <item>managed CPU, ggml_vulkan: F32 weights and F32 keys and values, the legacy's arithmetic (ggml_vulkan with the
            /// attention as products, as the legacy built it there);</item>
            /// <item>ggml_metal: F32 weights (the file's BF16 measured no faster) and F16 keys and values in the flash attention (the
            /// Qwen-VL towers' choice there): 1.1x / 1.4x / 1.7x the F32 keys' speed at 1,024 / 3,072 / 6,912 patches of the
            /// production widths (M5 Pro), 2-5% further from the legacy's rows there (summed 1 - cos 1.05e-4 against 1.00e-4 at
            /// 1,024 patches), within every gate on the frozen synthetic cases (docs/design/glm53flash-unified.md D25);</item>
            /// <item>ggml_cpu on ARM64: the file's weights (BF16 for the published mmproj): 2.0-2.8x the F32 weights' speed at the
            /// production widths and the same distance from the legacy's F32 rows (summed 1 - cos 2e-11 over the synthetic tower's
            /// rows; F32: 7e-12). TensorSharp multiplies BF16 weights there itself, with the F32 activations unrounded
            /// (<see cref="GgmlCpuBFloat16ProductsKeepF32Activations"/>);</item>
            /// <item>ggml_cpu elsewhere (x64): F32 weights, the legacy's arithmetic. ggml-cpu's BF16 product rounds the activations
            /// to BF16: the file's weights put the synthetic tower's rows at summed 1 - cos 8.3e-4 from the legacy's (Xeon Gold 6342,
            /// and 8.8e-4 on CI's EPYC 9V45), against 5e-5 between the frozen lanes, while the legacy's own x64 rows are 9e-12 from
            /// its ARM64 ones;</item>
            /// <item>ggml_cuda: F32 weights, the products and the attention's two products exact in F32 (TensorSharp's exact F32
            /// product; ggml-cuda multiplies F32 weights at TF32, where the legacy's arithmetic sat);</item>
            /// <item>direct CUDA: F32 weights on its F32 GEMM and its F32 vision attention (the legacy encoded on the managed CPU
            /// path, in F32);</item>
            /// <item>MLX (no legacy): F32 weights at their nearest TF32 values with TF32-rounded inputs.</item>
            /// </list>
            /// </summary>
            /// <summary>Whether ggml_cpu's BF16 weight products read the F32 activations unrounded: on ARM64, where TensorSharp takes
            /// them over (ggml_ops_cpu_products.cpp, under the same ARM64 guard). ggml-cpu's own BF16 product, everywhere else,
            /// rounds the activations to BF16.</summary>
            internal static bool GgmlCpuBFloat16ProductsKeepF32Activations => RuntimeInformation.ProcessArchitecture == System.Runtime.InteropServices.Architecture.Arm64;

            public static GlmOcrPolicy For(BackendType backend) => backend switch
            {
                // The legacy's arithmetic (ggml-cuda's own products, TF32 on Ampere; the attention as products): D27, measured on
                // the A40 against the exact F32 candidate, 1.36-1.44x its speed and as close to the exact rows as the legacy's own
                // ggml_cuda encoder on real images (inside the spread rule; tensor cores were past it on one image).
                BackendType.GgmlCuda => new GlmOcrPolicy { AttentionByProducts = true },
                BackendType.Cuda => new GlmOcrPolicy
                {
                    FloatProducts = true,
                    AttentionPrecision = GraphAttentionPrecision.ExactF32,
                },
                BackendType.GgmlVulkan => new GlmOcrPolicy { AttentionByProducts = true },
                BackendType.GgmlCpu => new GlmOcrPolicy { F32Weights = !GgmlCpuBFloat16ProductsKeepF32Activations },
                BackendType.GgmlMetal => new GlmOcrPolicy { HalfKv = true },
                BackendType.Mlx => new GlmOcrPolicy { NearestTf32 = true },
                _ => new GlmOcrPolicy(),
            };

            public override string ToString()
                => $"weights {(F32Weights ? "F32" : BFloat16AsF16 ? "file (BF16 as F16)" : "file")}" +
                   $"{(NearestTf32 ? " at nearest TF32, TF32-rounded inputs" : "")}, " +
                   $"attention {(AttentionByProducts ? "by products" : "fused")}{(HalfKv ? " with F16 K/V" : "")}" +
                   $"{(AttentionPrecision == GraphAttentionPrecision.ExactF32 ? " exact F32" : "")}" +
                   $"{(AttentionProductOperands != 0 ? $" (operands {AttentionProductOperands})" : "")}, " +
                   $"products {(ProductOperands == 0 && !FloatProducts ? "the backend's" : FloatProducts ? "F32 GEMM" : $"acc {ProductAccumulation} / operands {ProductOperands}")}" +
                   $"{(PatchOperands != 0 ? $", patch operands {PatchOperands}" : "")}";
        }

        // ================================================================ loading

        private void ReadGlmOcrHyperparameters(GgufFile gguf)
        {
            string projector = gguf.GetString("clip.projector_type") ?? "";
            if (!IsGlmOcrProjector(projector))
                throw new NotSupportedException($"GLM-OCR vision: the mmproj's projector is '{projector}', not '{GlmOcrPublishedProjector}' or '{GlmOcrProjector}' " +
                    "(GLM-5.3 Flash's mmproj-*.gguf)");
            PatchSize = (int)gguf.GetUint32("clip.vision.patch_size", 14);
            EmbeddingLength = (int)gguf.GetUint32("clip.vision.embedding_length", 1024);
            FeedForwardLength = (int)gguf.GetUint32("clip.vision.feed_forward_length", 4096);
            HeadCount = (int)gguf.GetUint32("clip.vision.attention.head_count", 16);
            BlockCount = (int)gguf.GetUint32("clip.vision.block_count", 24);
            NormEps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
            ProjectionDim = (int)gguf.GetUint32("clip.vision.projection_dim", 4096);
            SpatialMergeSize = (int)gguf.GetUint32("clip.vision.spatial_merge_size", 2);
            RopeTheta = gguf.GetFloat32("clip.vision.rope.freq_base", 10000f);
            SwigluLimit = gguf.GetFloat32("clip.vision.swiglu_limit", 10f);
            int imageSize = (int)gguf.GetUint32("clip.vision.image_size", 448);
            GridPerSide = PatchSize > 0 ? Math.Max(1, imageSize / PatchSize) : 0;
            if (PatchSize < 1 || EmbeddingLength < 1 || HeadCount < 1 || EmbeddingLength % HeadCount != 0 || BlockCount < 1
                || ProjectionDim < 1 || SpatialMergeSize < 1 || !float.IsFinite(SwigluLimit))
                throw new NotSupportedException($"GLM-OCR vision: patch {PatchSize}, width {EmbeddingLength}, {HeadCount} heads, " +
                    $"{BlockCount} blocks, projection {ProjectionDim}, merge {SpatialMergeSize}, SwiGLU limit {SwigluLimit}");
            if (HeadDim % 4 != 0)
                throw new NotSupportedException($"GLM-OCR vision: a {HeadDim}-wide head (the 2-D rotary turns quarters of each head)");
        }

        /// <summary>The weights' formats under the GLM-OCR policy (set before loading).</summary>
        private void ApplyGlmOcrWeightPolicy(BackendType backend)
        {
            GlmOcrPolicy p = _glmOcrPolicy;
            Weights.FloatProductsAsF32 = p.F32Weights;
            Weights.BFloat16ProductsAsF16 = !p.F32Weights && p.BFloat16AsF16;
            Weights.FloatProductWidthMultiple = 32;
            if (p.NearestTf32 && backend == BackendType.Mlx && MlxTruncatesF32Products())
                Weights.RoundToNearestTf32 = IsGlmOcrProductWeight;
        }

        /// <summary>Whether MLX's F32 products truncate their operands to TF32 here (M5); false where MLX cannot be asked (no
        /// native MLX: a tower built for MLX on a managed executor, in tests).</summary>
        private static bool MlxTruncatesF32Products()
        {
            try { return TensorSharp.MLX.MlxQuantizedOps.F32GemmRoundsOperands; }
            catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or TypeInitializationException) { return false; }
        }

        /// <summary>The weights the GLM-OCR program multiplies (its 2-D product weights and the patch kernels).</summary>
        private static bool IsGlmOcrProductWeight(string name)
            => name.EndsWith(".weight", StringComparison.Ordinal) && !name.Contains("norm", StringComparison.Ordinal)
               && !name.Contains(".ln", StringComparison.Ordinal) && name != "v.post_ln.weight"
               || name == MergerLinear || name == StillKernel || name == PairKernel;

        /// <summary>The graph's attention and the products' precision requests under the GLM-OCR policy.</summary>
        private void ApplyGlmOcrGraphPolicy(BackendType backend, ref int productAccumulation, ref int productOperands, ref int patchOperands)
        {
            GlmOcrPolicy p = _glmOcrPolicy;
            Graph.AttentionHalfKv = p.HalfKv;
            Graph.AttentionByProducts = p.AttentionByProducts;
            Graph.AttentionProductOperands = p.AttentionProductOperands;
            Graph.AttentionPrecision = p.AttentionPrecision;
            productAccumulation = p.ProductAccumulation;
            productOperands = p.ProductOperands;
            patchOperands = p.PatchOperands;
            if (p.NearestTf32 && backend == BackendType.Mlx && MlxTruncatesF32Products())
                productOperands = (int)GraphProductPrecision.NearestTf32Operands;
            if (p.FloatProducts)
            {
                Graph.FloatProducts = true;
                Graph.WideTokenProducts = true;
            }
        }

        /// <summary>The tower's tensors (v.*, mm.*), with the merger's 2 x 2 conv kernel as a linear over the block-ordered groups
        /// (<see cref="AddGlmOcrMergerLinear"/>) instead of the kernel.</summary>
        private void LoadGlmOcrWeights(GgufFile gguf)
        {
            Weights.LoadGguf(gguf, n => (n.StartsWith("v.", StringComparison.Ordinal) || n.StartsWith("mm.", StringComparison.Ordinal))
                && n != MergerKernel);
            AddGlmOcrMergerLinear(gguf);
        }

        /// <summary>
        /// The patch merger's conv kernel (ggml extents [merge, merge, width, out], torch [out, width, ky, kx]) as a linear weight
        /// over a merged row [patch 0 | patch 1 | patch 2 | patch 3] (the 2 x 2 block's patches in (ky, kx) row-major order, each
        /// patch's channels contiguous): W2[o][(ky merge + kx) width + c] = W[o][c merge^2 + ky merge + kx], the legacy's layout.
        /// The values keep their format (a permutation): F16 / BF16 as such, anything else F32.
        /// </summary>
        private void AddGlmOcrMergerLinear(GgufFile gguf)
        {
            if (!gguf.Tensors.TryGetValue(MergerKernel, out GgufTensorInfo info))
                throw new NotSupportedException($"GLM-OCR vision: the mmproj lacks '{MergerKernel}'");
            int merge = SpatialMergeSize, cells = merge * merge, width = EmbeddingLength;
            long inDim = (long)cells * width;
            if (info.Shape.Length != 4 || (int)info.Shape[0] != merge || (int)info.Shape[1] != merge || (int)info.Shape[2] != width)
                throw new NotSupportedException($"GLM-OCR vision: {MergerKernel} is [{string.Join(", ", info.Shape)}], not a [{merge}, {merge}, {width}, out] conv kernel");
            long outDim = (long)info.Shape[3];
            if (info.Type is GgmlTensorType.F16 or GgmlTensorType.BF16)
            {
                byte[] raw = gguf.ReadTensorData(info);
                ReadOnlySpan<ushort> src = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(raw.AsSpan());
                var dst = new ushort[outDim * inDim];
                for (long o = 0; o < outDim; o++)
                {
                    long row = o * inDim;
                    for (int c = 0; c < width; c++)
                        for (int p = 0; p < cells; p++)
                            dst[row + (long)p * width + c] = src[checked((int)(row + (long)c * cells + p))];
                }
                Weights.AddRaw(MergerLinear, (int)info.Type, System.Runtime.InteropServices.MemoryMarshal.AsBytes(dst.AsSpan()), inDim, outDim);
                return;
            }
            var values = new float[info.NumElements];
            if (info.Type == GgmlTensorType.F32) gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
            else NativeDequant.DequantizeToFloat32((int)info.Type, gguf.ReadTensorData(info), 0, values, 0, values.LongLength);
            var linear = new float[values.LongLength];
            for (long o = 0; o < outDim; o++)
            {
                long row = o * inDim;
                for (int c = 0; c < width; c++)
                    for (int p = 0; p < cells; p++)
                        linear[row + (long)p * width + c] = values[row + (long)c * cells + p];
            }
            Weights.AddF32(MergerLinear, linear, inDim, outDim);
        }

        private int[] ValidateGlmOcrWeights(out bool patchBias)
        {
            Require(PatchKernel, -1);
            foreach (string n in new[] { "v.post_ln.weight", MergerLinear, "mm.model.fc.weight", "mm.post_norm.weight", "mm.post_norm.bias",
                         "mm.gate.weight", "mm.up.weight", "mm.down.weight" })
                Require(n, -1);
            string[] block = { "ln1.weight", "attn_qkv.weight", "attn_qkv.bias", "attn_q_norm.weight", "attn_k_norm.weight", "attn_out.weight",
                "attn_out.bias", "ln2.weight", "ffn_gate.weight", "ffn_gate.bias", "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias" };
            for (int l = 0; l < BlockCount; l++)
            {
                foreach (string n in block) Require($"v.blk.{l}.{n}", l);
                foreach (string n in new[] { "attn_q_norm.weight", "attn_k_norm.weight" })
                    if (Weights.Get($"v.blk.{l}.{n}").Elements != HeadDim)
                        throw new NotSupportedException($"GLM-OCR vision: block {l}'s {n} has {Weights.Get($"v.blk.{l}.{n}").Elements} values, not the head's {HeadDim}");
                if (Weights.Get($"v.blk.{l}.ffn_gate.weight").Rows != FeedForwardLength || Weights.Get($"v.blk.{l}.ffn_down.weight").RowWidth != FeedForwardLength)
                    throw new NotSupportedException($"GLM-OCR vision: block {l}'s FFN is not {FeedForwardLength} wide");
            }
            long patchValues = 3L * PatchSize * PatchSize;
            if (Weights.Get(PatchKernel).Elements != patchValues * EmbeddingLength)
                throw new NotSupportedException($"GLM-OCR vision: {PatchKernel} has {Weights.Get(PatchKernel).Elements} values, not {patchValues} x {EmbeddingLength}");
            if (Weights.Contains(PatchKernel1) && Weights.Get(PatchKernel1).Elements != patchValues * EmbeddingLength)
                throw new NotSupportedException($"GLM-OCR vision: {PatchKernel1} does not match {PatchKernel}");
            long merged = Weights.Get(MergerLinear).Rows;
            if (Weights.Get("mm.model.fc.weight").RowWidth != merged || Weights.Get("mm.model.fc.weight").Rows != ProjectionDim)
                throw new NotSupportedException($"GLM-OCR vision: mm.model.fc is [{Weights.Get("mm.model.fc.weight").RowWidth}, " +
                    $"{Weights.Get("mm.model.fc.weight").Rows}], not [{merged}, {ProjectionDim}]");
            if (Weights.Get("mm.down.weight").Rows != ProjectionDim)
                throw new NotSupportedException($"GLM-OCR vision: mm.down has {Weights.Get("mm.down.weight").Rows} rows, projection_dim is {ProjectionDim}");
            if (Weights.Contains(MergerBias) && Weights.Get(MergerBias).Elements != merged)
                throw new NotSupportedException($"GLM-OCR vision: {MergerBias} does not match {MergerLinear}");
            patchBias = Weights.Contains(PatchBias);
            TemporalPatchSize = Weights.Contains(PatchKernel1) ? 2 : 1;
            return Array.Empty<int>();

            void Require(string name, int layer)
            {
                if (!Weights.Contains(name))
                    throw new NotSupportedException(layer < 0
                        ? $"GLM-OCR vision: the mmproj lacks '{name}'"
                        : $"GLM-OCR vision: block {layer} lacks '{name}'");
            }
        }

        // ================================================================ the network

        /// <summary>A GLM-OCR block's FFN: the biased gate and up products, the clamped SwiGLU, the biased down product.</summary>
        private NetValue GlmOcrFeedForward(NetworkBuilder b, NetValue h, string p)
        {
            NetValue gate = Linear(b, h, p + "ffn_gate.weight", p + "ffn_gate.bias");
            NetValue up = Linear(b, h, p + "ffn_up.weight", p + "ffn_up.bias");
            return Linear(b, b.ClampedSwiGlu(gate, up, SwigluLimit), p + "ffn_down.weight", p + "ffn_down.bias");
        }

        /// <summary>GLM4V's merger over merged rows [4c, tokens]: the patch merger (biased where the mmproj has its bias), fc,
        /// LayerNorm, exact GELU, then the clamped SwiGLU projection to [ProjectionDim, tokens].</summary>
        private NetValue GlmOcrMerger(NetworkBuilder b, NetValue merged)
        {
            NetValue x = Linear(b, merged, MergerLinear, Weights.Contains(MergerBias) ? MergerBias : null);
            x = Linear(b, x, "mm.model.fc.weight", null);
            x = b.GeluErf(b.LayerNorm(x, "mm.post_norm.weight", "mm.post_norm.bias", GlmOcrMergerNormEps));
            NetValue gate = Linear(b, x, "mm.gate.weight", null);
            NetValue up = Linear(b, x, "mm.up.weight", null);
            return Linear(b, b.ClampedSwiGlu(gate, up, SwigluLimit), "mm.down.weight", null);
        }
    }
}
