// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.MLX;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Gemma 4's vision tower (Gemma 4 chat, DiffusionGemma, EmbeddingGemma 2) as one graph program on the unified runtime's
    /// executors: GGML (cpu, metal, cuda, vulkan), MLX, direct CUDA and the managed CPU executor.
    /// <list type="bullet">
    /// <item><c>gemma4v</c> (SigLIP blocks): the patch product, the learned x / y position rows, then each block's RMSNorm, clamped
    /// q / k / v products (the QAT activation clamps), per-head RMSNorm of q and k (weighted) and v (unweighted), the 2-D rotary
    /// (NeoX over each half of a head: the first half by the patch's column, the second by its row, base 100), attention at scale
    /// one, the clamped output product, the post-attention norm and residual, the gated tanh-GELU MLP with its post norm and
    /// residual, and an optional per-channel output scale; then the n x n average pool, times sqrt(width), the optional
    /// standardization, an unweighted RMSNorm and the projection.</item>
    /// <item><c>gemma4uv</c> (the unified embedder, Gemma 4 12B): the n-times larger patch, LayerNorm, the biased patch product,
    /// LayerNorm, the position rows, LayerNorm, an unweighted RMSNorm and the projection.</item>
    /// </list>
    /// The patches run in pooling-group order (each n x n group's patches consecutive, the remainder after them), so the pool is a
    /// sum of strided row views; attention does not depend on the order, and the rotary and position rows follow each patch.
    /// </summary>
    public sealed partial class Gemma4VisionTower : IDisposable
    {
        private const string PatchRows = "v.patch_rows";
        private const string PositionRows = "v.position_rows";
        private const float UnifiedLayerNormEps = 1e-5f;
        private static readonly string[] ClampedLinears = { "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down" };

        private readonly object _sync = new();
        private readonly bool _recenterPixels;
        private readonly bool _precise;
        private readonly Dictionary<string, (float InMin, float InMax, float OutMin, float OutMax)> _clamps = new();
        private readonly int _productAccumulation, _productOperands;
        private int _maxPosition;
        private bool _hasStandardization;
        private readonly bool[] _outScale;
        private float[] _patchStaging;
        private ModelBase _hostModel;
        private bool _disposed;

        /// <param name="projectorPath">An mmproj GGUF, or a Hugging Face <c>.safetensors</c> shard holding a
        /// <c>model.encoder.vision_tower.*</c> tower (the published DiffusionGemma GGUFs carry none).</param>
        public Gemma4VisionTower(string projectorPath, IAllocator allocator)
            : this(projectorPath, allocator, inputPixelsInZeroToOneRange: false) { }

        /// <param name="inputPixelsInZeroToOneRange">For the SigLIP tower, recenter raw [0, 1] pixels to [-1, 1] in the patch rows
        /// (callers that pass SigLIP-normalized pixels leave it off). The unified tower takes raw pixels.</param>
        public Gemma4VisionTower(string projectorPath, IAllocator allocator, bool inputPixelsInZeroToOneRange)
            : this(projectorPath, allocator, inputPixelsInZeroToOneRange, requireValidatedFloat32Precision: false) { }

        /// <param name="requireValidatedFloat32Precision">Every product and the attention in F32, operands included, on every
        /// backend: the arithmetic EmbeddingGemma 2's raw-row oracle bounds (its embeddings are compared row for row with an
        /// independent F32 reference). Off: each backend's usual arithmetic, as the chat models run.</param>
        public Gemma4VisionTower(string projectorPath, IAllocator allocator, bool inputPixelsInZeroToOneRange,
            bool requireValidatedFloat32Precision)
            : this(projectorPath, allocator, inputPixelsInZeroToOneRange, requireValidatedFloat32Precision, executor: null) { }

        internal Gemma4VisionTower(string projectorPath, IAllocator allocator, bool inputPixelsInZeroToOneRange,
            bool requireValidatedFloat32Precision, IGraphExecutor executor)
        {
            ArgumentException.ThrowIfNullOrEmpty(projectorPath);
            ArgumentNullException.ThrowIfNull(allocator);
            _recenterPixels = inputPixelsInZeroToOneRange;
            _precise = requireValidatedFloat32Precision;
            BackendType backend = BackendOf(allocator);
            IGraphExecutor runs = executor ?? GraphExecutors.For(allocator);
            try
            {
                // F32 weights, as the per-op tower held them on every backend (it dequantized Q8_0 / BF16 at load): kept as Q8_0, the
                // managed executor's products rounded the activations to 8 bits (3e-3 relative L2 a projection from the independent
                // reference on Gemma 4 E4B's Q8_0 projector, 2.3e-2 at the output). The precise tower on MLX keeps its blocks: MLX's
                // quantized product multiplies F32 activations, and its F32-operand route (a zero group more a row, MLX's F32 SIMD
                // kernel) beat the dense F32 weights' three-GEMM route, 208 against 232 ms an EmbeddingGemma 2 encode (M5 Pro), at
                // a quarter of the bytes.
                Weights = new NetworkWeights(allocator, backend) { ProductsAsF32 = !(requireValidatedFloat32Precision && backend == BackendType.Mlx) };
                // MLX on M5 truncates F32 products' operands to TF32 (every product biased toward zero): the chat tower holds its
                // product weights at their nearest TF32 values and asks its inputs rounded so (NearestTf32Operands), which took
                // the 26B tower from 3.1e-3 to 1.9e-3 relative L2 and E4B's Q8_0 one from 1.7e-3 to 1.0e-3 in the same time
                // (the per-op tower: 2.2e-3 and 1.8e-3).
                if (backend == BackendType.Mlx && !requireValidatedFloat32Precision && TensorSharp.MLX.MlxQuantizedOps.F32GemmRoundsOperands)
                {
                    Weights.RoundToNearestTf32 = IsProductWeight;
                    _productOperands = (int)GraphProductPrecision.NearestTf32Operands;
                }
                if (IsSafetensorsProjector(projectorPath)) LoadSafetensors(projectorPath);
                else LoadGguf(projectorPath);
                _outScale = new bool[BlockCount];
                for (int i = 0; i < BlockCount; i++) _outScale[i] = Weights.Contains($"v.blk.{i}.out_scale.weight");

                Graph = new NetworkGraph(Weights, executor, "gemma4 vision tower")
                {
                    RowNormRegions = true,
                    // The managed executor's products over all patches at once (its packed GEMM): 2.2 s against 3.0 s a
                    // 2,304-patch Gemma 4 E4B encode on an M5 Pro.
                    WideTokenProducts = runs is ManagedGraphExecutor,
                };
                Graph.MaxCachedPlans = Graph.Executor is TensorGraphExecutor ? 2 : 0;
                // Each backend's attention and products, measured against the independent references (a 768 x 768 receipt,
                // 2,304 patches): at least the per-op tower's accuracy, in less time.
                if (_precise)
                {
                    // EmbeddingGemma 2: F32 operands in every product (ggml_cuda: TensorSharp's exact F32 product; ggml-metal: its
                    // F32 matrix kernels; MLX: its F32 SIMD kernels) and an attention all in F32 (direct CUDA: its F32 vision
                    // kernel; MLX: heads padded to an F32 SIMD width), F32 keys and values.
                    _productAccumulation = NetworkBuilder.PrecisionF32Value;
                    _productOperands = NetworkBuilder.PrecisionF32Value;
                    Graph.AttentionPrecision = GraphAttentionPrecision.ExactF32;
                    Graph.AttentionHalfKv = false;
                    switch (backend)
                    {
                        case BackendType.GgmlCuda:
                            // The attention as two exact F32 products around the softmax: 103 ms at 4.6e-6 relative L2 on an A40,
                            // where TensorSharp's F32 attention took 114 and the per-op tower's precise stack 109 at 2.5e-4.
                            Graph.AttentionByProducts = true;
                            Graph.AttentionProductOperands = GraphProductPrecision.F32Operands;
                            break;
                        case BackendType.GgmlVulkan:
                            Graph.AttentionByProducts = true;
                            break;
                    }
                }
                else
                {
                    switch (backend)
                    {
                        case BackendType.GgmlMetal:
                            // F16 keys and values in the flash attention, as the per-op tower's Metal block ran them.
                            Graph.AttentionHalfKv = true;
                            break;
                        case BackendType.GgmlVulkan:
                            Graph.AttentionByProducts = true;
                            Graph.AttentionHalfKv = false;
                            break;
                        case BackendType.GgmlCuda:
                            // ggml-cuda's flash attention rounds the queries and the probabilities to F16 (and its only kernel
                            // for 72-wide heads accumulates in F16): 2.8e-3 relative L2 on Gemma 4 E4B and 9.2e-3 on the 26B
                            // tower, where the per-op tower read 7.4e-4 and 1.9e-3. TensorSharp's tensor-core vision attention
                            // read 2.3e-3 on DiffusionGemma's tower (the per-op one: 1.7e-3), and ggml-cuda multiplies F32 weights
                            // at TF32. The attention as two exact F32 products around the softmax and the projections' products
                            // in F32 (TensorSharp's exact F32 product): 3.1e-6 in 119 ms on E4B (the per-op tower: 209 ms) and
                            // 6.7e-6 in 271 ms on the 26B tower (547), A40.
                            Graph.AttentionHalfKv = false;
                            Graph.AttentionByProducts = true;
                            Graph.AttentionProductOperands = GraphProductPrecision.F32Operands;
                            _productAccumulation = NetworkBuilder.PrecisionF32Value;
                            _productOperands = NetworkBuilder.PrecisionF32Value;
                            break;
                        case BackendType.Cuda:
                            // Direct CUDA's F32 vision attention kernel: its generic attention materialized every head's scores.
                            Graph.AttentionHalfKv = false;
                            Graph.AttentionPrecision = GraphAttentionPrecision.ExactF32;
                            break;
                        default:
                            Graph.AttentionHalfKv = false;
                            break;
                    }
                }
            }
            catch
            {
                Graph?.Dispose();
                Weights?.Dispose();
                throw;
            }
            Console.WriteLine($"Gemma 4 vision tower ({ProjectorType}): {_clamps.Count} clamped linears, width {HiddenSize}, ff {IntermediateSize}, {HeadCount} heads, " +
                $"{BlockCount} blocks, patch {PatchSize}, pool {NMerge}, projection {ProjectionDim}{(_precise ? ", F32 precision" : "")}, " +
                $"on {Graph.Executor.GetType().Name}");
        }

        /// <summary>The tower's weights.</summary>
        public NetworkWeights Weights { get; }

        /// <summary>The graph runner.</summary>
        public NetworkGraph Graph { get; }

        public int HiddenSize { get; private set; }
        public int IntermediateSize { get; private set; }
        public int HeadCount { get; private set; }
        public int HeadDim => HiddenSize / HeadCount;
        public int BlockCount { get; private set; }
        public float Eps { get; private set; }
        public int ProjectionDim { get; private set; }
        public int PatchSize { get; private set; }

        /// <summary>The pooling factor (<c>projector_scale_factor</c>): an n x n group of patches makes one soft token.</summary>
        public int NMerge { get; private set; }

        public float RopeTheta { get; private set; } = 100f;

        /// <summary><c>gemma4v</c> (SigLIP blocks) or <c>gemma4uv</c> (the unified embedder).</summary>
        public string ProjectorType { get; private set; } = "gemma4v";

        /// <summary>The unified embedder (<c>gemma4uv</c>): one n-times larger patch a soft token, no blocks.</summary>
        public bool IsUnified => ProjectorType == "gemma4uv";

        /// <summary>The image statistics the projector names (<c>clip.vision.image_mean</c> / <c>image_std</c>).</summary>
        public float[] ImageMean { get; private set; } = Array.Empty<float>();

        public float[] ImageStd { get; private set; } = Array.Empty<float>();

        /// <summary>The last encode's wall time (probes, tests).</summary>
        internal double LastEncodeMs { get; private set; }

        /// <summary>A model whose GPU lock the tower yields while it encodes (between the programs of a split image).</summary>
        public void SetHostModel(ModelBase model) => _hostModel = model;

        /// <summary>Patches of work per program when the host model's GPU lock can be yielded between programs: a larger image
        /// runs as up to <see cref="MaxParts"/> programs over consecutive block ranges. 0 never splits.</summary>
        public int YieldPatches { get; set; } = 16384;

        /// <summary>Most programs a split image runs as.</summary>
        public const int MaxParts = 4;

        /// <summary>Tests: called between the programs of a split image in place of the host model's yield.</summary>
        internal Action YieldForTests { get; set; }

        internal int LastParts { get; private set; }

        // ================================================================ encode

        /// <summary>
        /// Encode an image: channel-first [3, <paramref name="height"/>, <paramref name="width"/>] pixels (the unified tower's
        /// sides multiples of patch * pool, the SigLIP tower's of the patch) into [soft tokens, ProjectionDim] rows in raster order,
        /// on the tower's allocator (the caller owns them).
        /// </summary>
        public Tensor Encode(float[] pixelValues, int width, int height)
        {
            ArgumentNullException.ThrowIfNull(pixelValues);
            ObjectDisposedException.ThrowIf(_disposed, this);
            int unit = IsUnified ? PatchSize * NMerge : PatchSize;
            if (width <= 0 || height <= 0 || width % unit != 0 || height % unit != 0)
                throw new ArgumentException($"Gemma 4 vision: the image sides must be positive multiples of {unit} ({width} x {height}).");
            if (pixelValues.LongLength != 3L * width * height)
                throw new ArgumentException("Gemma 4 vision: the pixels must be 3 * width * height channel-first values.");
            int gw = width / unit, gh = height / unit;
            if (!IsUnified && (gw < NMerge || gh < NMerge))
                throw new ArgumentException($"Gemma 4 vision: an image of {gw} x {gh} patches makes no {NMerge} x {NMerge} soft token.");
            if (gw > _maxPosition || gh > _maxPosition)
                throw new ArgumentException($"Gemma 4 vision: {gw} x {gh} patches exceed the {_maxPosition} learned positions an axis.");

            long start = Stopwatch.GetTimestamp();
            Layout layout = IsUnified ? Layout.Raster(gw, gh) : Layout.Groups(gw, gh, NMerge);
            int n = layout.Patches, values = 3 * unit * unit;
            Action betweenParts = YieldForTests ?? (_hostModel != null ? _hostModel.YieldGpuComputeLock : null);
            int parts = IsUnified ? 1 : PartsFor(n, betweenParts != null);
            Tensor rows;
            lock (_sync)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                float[] patches = Patchify(pixelValues, width, height, unit, layout);
                if (parts == 1)
                {
                    Tensor[] run = Graph.RunToTensors(b => b.Output(IsUnified
                        ? EmitUnified(b, b.Input(patches, values, n), layout)
                        : EmitHead(b, EmitBlocks(b, EmitStem(b, b.Input(patches, values, n), layout), layout, 0, BlockCount), layout)));
                    rows = run[0];
                }
                else
                {
                    float[] x = null;
                    rows = null;
                    for (int part = 0; part < parts; part++)
                    {
                        int first = part * BlockCount / parts, last = (part + 1) * BlockCount / parts;
                        if (part > 0)
                        {
                            // Out of the tower's lock while yielding: the request that takes the GPU lock may encode an image of its
                            // own here. Only the first part reads the shared staging rows.
                            Monitor.Exit(_sync);
                            try { betweenParts(); }
                            finally { Monitor.Enter(_sync); }
                            ObjectDisposedException.ThrowIf(_disposed, this);
                        }
                        float[] input = x;
                        if (last == BlockCount)
                        {
                            rows = Graph.RunToTensors(b => b.Output(EmitHead(b,
                                EmitBlocks(b, b.Input(input, HiddenSize, n), layout, first, last), layout)))[0];
                        }
                        else
                        {
                            float[][] run = Graph.Run(b => b.Output(EmitBlocks(b,
                                part == 0 ? EmitStem(b, b.Input(patches, values, n), layout) : b.Input(input, HiddenSize, n),
                                layout, first, last)));
                            x = (float[])run[0].Clone();
                        }
                    }
                }
            }
            betweenParts?.Invoke();
            LastParts = parts;
            LastEncodeMs = (Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency;
            Console.WriteLine($"  Vision encode: {LastEncodeMs:F0} ms ({parts} program{(parts == 1 ? "" : "s")} on " +
                $"{Graph.Executor.GetType().Name}), {gw}x{gh} patches -> {layout.Tokens} tokens");
            try
            {
                return rows.View(layout.Tokens, ProjectionDim);
            }
            finally
            {
                rows.Dispose();
            }
        }

        /// <summary>Programs an image of <paramref name="patches"/> patches runs as (<see cref="YieldPatches"/>).</summary>
        internal int PartsFor(int patches, bool canYield)
            => !canYield || YieldPatches <= 0 || patches <= YieldPatches
                ? 1
                : Math.Min(Math.Min(MaxParts, BlockCount), (patches + YieldPatches - 1) / YieldPatches);

        /// <summary>The patches' im2col rows ([c][ky][kx] each, the patch kernels' order) in <paramref name="layout"/>'s order,
        /// recentered to [-1, 1] where the caller passes [0, 1] pixels to the SigLIP tower.</summary>
        private unsafe float[] Patchify(float[] pixels, int width, int height, int unit, Layout layout)
        {
            int values = 3 * unit * unit, n = layout.Patches;
            int total = checked(n * values);
            if (_patchStaging == null || _patchStaging.Length != total)
                _patchStaging = GC.AllocateUninitializedArray<float>(total, pinned: true);
            float[] rows = _patchStaging;
            int gw = layout.GridW;
            bool recenter = _recenterPixels && !IsUnified;
            int[] order = layout.Order;
            fixed (float* src = pixels, dst = rows)
            {
                nint s = (nint)src, d = (nint)dst;
                System.Threading.Tasks.Parallel.For(0, n, r =>
                {
                    int patch = order[r], py = patch / gw, px = patch % gw;
                    float* row = (float*)d + (long)r * values;
                    for (int c = 0; c < 3; c++)
                    {
                        long plane = (long)c * height * width;
                        for (int ky = 0; ky < unit; ky++)
                        {
                            float* from = (float*)s + plane + (long)(py * unit + ky) * width + px * unit;
                            float* to = row + ((long)c * unit + ky) * unit;
                            if (recenter)
                                for (int kx = 0; kx < unit; kx++) to[kx] = 2f * from[kx] - 1f;
                            else
                                Buffer.MemoryCopy(from, to, unit * sizeof(float), unit * sizeof(float));
                        }
                    }
                });
            }
            return rows;
        }

        // ================================================================ the program

        /// <summary>The patch product and the position rows: [HiddenSize, patches].</summary>
        private NetValue EmitStem(NetworkBuilder b, NetValue patches, Layout layout)
        {
            NetValue x = Product(b, PatchRows, patches);
            NetValue table = b.Weight(PositionRows);
            x = b.Add(x, b.GetRows(table, b.InputI32(layout.Columns)));
            return b.Add(x, b.GetRows(table, b.InputI32(Offset(layout.Rows, _maxPosition))));
        }

        /// <summary>Blocks [<paramref name="first"/>, <paramref name="last"/>) over [HiddenSize, patches].</summary>
        private NetValue EmitBlocks(NetworkBuilder b, NetValue x, Layout layout, int first, int last)
        {
            int n = layout.Patches, d = HeadDim, heads = HeadCount;
            // [d, heads, n]: NeoX over the first half of each head by the patch's column and over the second by its row, pairs
            // (j, j + d / 4) in each half. The loader swapped the middle two quarters of every q and k head (their weight rows and
            // norm weights, RotaryChannelOrder; the scores are the same in any channel order both share), which makes those pairs
            // (i, i + d / 2) with the column's angles on the first quarter and the row's on the second: ggml's VISION 2-D rotary,
            // one op. Two rotaries over the halves and a concat, as llama.cpp's clip builds it, cost 7 to 10 ms more of a 2,304-patch
            // encode on MLX (M5 Pro).
            NetValue positions = b.PositionTable2D(layout.Columns, layout.Rows);
            NetValue Rotate(NetValue t) => b.Rope2D(t, positions, RopeTheta);
            for (int i = first; i < last; i++)
            {
                string p = $"v.blk.{i}";
                NetValue h = b.RmsNorm(x, $"{p}.ln1.weight", Eps);
                // One input clamp for products that share their input and bounds (q, k and v; gate and up): the projectors carry
                // the same input range for each.
                var clampedInputs = new Dictionary<(int, float, float), NetValue>();
                NetValue q = ClampedLinear(b, h, p, "attn_q", clampedInputs);
                NetValue k = ClampedLinear(b, h, p, "attn_k", clampedInputs);
                NetValue v = ClampedLinear(b, h, p, "attn_v", clampedInputs);
                q = b.Reshape(b.RmsNorm(b.Reshape(q, d, (long)heads * n), Eps, b.Vector($"{p}.attn_q_norm.weight", d)), d, heads, n);
                k = b.Reshape(b.RmsNorm(b.Reshape(k, d, (long)heads * n), Eps, b.Vector($"{p}.attn_k_norm.weight", d)), d, heads, n);
                v = b.Reshape(b.RmsNorm(b.Reshape(v, d, (long)heads * n), Eps), d, heads, n);
                NetValue attended = b.Attention(Rotate(q), Rotate(k), v, 1f);
                NetValue o = ClampedLinear(b, attended, p, "attn_out");
                x = b.Add(b.RmsNorm(o, $"{p}.attn_post_norm.weight", Eps), x);
                NetValue h2 = b.RmsNorm(x, $"{p}.ln2.weight", Eps);
                NetValue gate = ClampedLinear(b, h2, p, "ffn_gate", clampedInputs);
                NetValue up = ClampedLinear(b, h2, p, "ffn_up", clampedInputs);
                NetValue down = ClampedLinear(b, b.Mul(b.Gelu(gate, exact: true), up), p, "ffn_down", unnormalized: true);
                x = b.Add(x, b.RmsNorm(down, $"{p}.ffn_post_norm.weight", Eps));
                if (_outScale[i]) x = b.Mul(x, b.Vector($"{p}.out_scale.weight", HiddenSize));
            }
            return x;
        }

        /// <summary>The n x n average pool over the groups (their rows consecutive), times sqrt(width), the standardization, the
        /// unweighted RMSNorm and the projection: [ProjectionDim, tokens].</summary>
        private NetValue EmitHead(NetworkBuilder b, NetValue x, Layout layout)
        {
            int unit = NMerge * NMerge, tokens = layout.Tokens;
            long stride = (long)HiddenSize * 4;
            NetValue pooled = default;
            for (int j = 0; j < unit; j++)
            {
                NetValue part = b.View(x, new long[] { HiddenSize, tokens }, new long[] { stride * unit }, j * stride);
                pooled = j == 0 ? b.Cont(part) : b.Add(pooled, part);
            }
            pooled = b.Scale(pooled, MathF.Sqrt(HiddenSize) / unit);
            if (_hasStandardization)
                pooled = b.Mul(b.Sub(pooled, b.Vector("v.std_bias", HiddenSize)), b.Vector("v.std_scale", HiddenSize));
            return Product(b, "mm.input_projection.weight", b.RmsNorm(pooled, Eps));
        }

        /// <summary>The unified embedder over [3 P P, patches] (P = patch * pool): [ProjectionDim, patches].</summary>
        private NetValue EmitUnified(NetworkBuilder b, NetValue patches, Layout layout)
        {
            NetValue x = b.LayerNorm(patches, UnifiedLayerNormEps, b.Vector("v.patch_norm.1.weight", patches.Ne0),
                b.Vector("v.patch_norm.1.bias", patches.Ne0));
            x = b.Add(Product(b, PatchRows, x), b.Vector("v.patch_embd.bias", HiddenSize));
            x = b.LayerNorm(x, UnifiedLayerNormEps, b.Vector("v.patch_norm.2.weight", HiddenSize), b.Vector("v.patch_norm.2.bias", HiddenSize));
            NetValue table = b.Weight(PositionRows);
            x = b.Add(x, b.GetRows(table, b.InputI32(layout.Columns)));
            x = b.Add(x, b.GetRows(table, b.InputI32(Offset(layout.Rows, _maxPosition))));
            x = b.LayerNorm(x, UnifiedLayerNormEps, b.Vector("v.patch_norm.3.weight", HiddenSize), b.Vector("v.patch_norm.3.bias", HiddenSize));
            return Product(b, "mm.input_projection.weight", b.RmsNorm(x, Eps));
        }

        /// <summary>A block linear with its activation clamps (the QAT range scalars), where the projector carries them.</summary>
        /// <summary>The block's <paramref name="linear"/> with its QAT clamps where the projector carries them. Rows that are not
        /// normalized (<paramref name="unnormalized"/>: the GeGLU into ffn_down) and no input clamp within F16's range enter the
        /// product through <see cref="NetworkBuilder.HalfSafeRows"/> where products of several rows read F16 operands.</summary>
        private NetValue ClampedLinear(NetworkBuilder b, NetValue x, string block, string linear,
            Dictionary<(int, float, float), NetValue> clampedInputs = null, bool unnormalized = false)
        {
            string key = $"{block}.{linear}";
            bool clamped = _clamps.TryGetValue(key, out var c);
            if (clamped)
            {
                if (clampedInputs == null) x = Clamp(b, x, c.InMin, c.InMax);
                else
                {
                    var input = (x.Id, c.InMin, c.InMax);
                    if (!clampedInputs.TryGetValue(input, out NetValue shared)) clampedInputs[input] = shared = Clamp(b, x, c.InMin, c.InMax);
                    x = shared;
                }
            }
            NetValue scale = default;
            if (unnormalized && !(clamped && Math.Max(Math.Abs(c.InMin), Math.Abs(c.InMax)) < 65504f)) (x, scale) = b.HalfSafeRows(x);
            NetValue y = Product(b, key + ".weight", x);
            if (scale.Valid) y = b.Mul(y, scale);
            return clamped ? Clamp(b, y, c.OutMin, c.OutMax) : y;
        }

        private static NetValue Clamp(NetworkBuilder b, NetValue x, float min, float max)
        {
            if (min <= -3e38f && max >= 3e38f) return x;
            return b.Op(GraphOp.Clamp, new[] { x }, x.Ne, fp: stackalloc[] { min, max });
        }

        /// <summary>The weights the program multiplies (its projections, the patch kernel and the projector), not the norms,
        /// scales or position tables it adds or multiplies elementwise.</summary>
        private static bool IsProductWeight(string name)
            => name == PatchRows || name == "mm.input_projection.weight"
               || (name.StartsWith("v.blk.", StringComparison.Ordinal) && (name.EndsWith(".attn_q.weight", StringComparison.Ordinal)
                   || name.EndsWith(".attn_k.weight", StringComparison.Ordinal) || name.EndsWith(".attn_v.weight", StringComparison.Ordinal)
                   || name.EndsWith(".attn_out.weight", StringComparison.Ordinal) || name.EndsWith(".ffn_gate.weight", StringComparison.Ordinal)
                   || name.EndsWith(".ffn_up.weight", StringComparison.Ordinal) || name.EndsWith(".ffn_down.weight", StringComparison.Ordinal)));

        /// <summary>weight · x with the tower's precision requests.</summary>
        private NetValue Product(NetworkBuilder b, string weight, NetValue x)
        {
            NetValue w = b.Weight(weight);
            NetValue y = _productAccumulation == 0 && _productOperands == 0
                ? b.MatMul(w, x)
                : b.MatMul(w, x, _productAccumulation, _productOperands);
            return b.Scale(y, b.WeightScale(weight));
        }

        private static int[] Offset(int[] values, int offset)
        {
            var r = new int[values.Length];
            for (int i = 0; i < r.Length; i++) r[i] = values[i] + offset;
            return r;
        }

        /// <summary>The order the patches run in and their grid coordinates.</summary>
        private sealed class Layout
        {
            public int GridW, GridH, Patches, Tokens;

            /// <summary>Row r runs patch Order[r] (raster index).</summary>
            public int[] Order;

            /// <summary>Row r's column and row in the patch grid.</summary>
            public int[] Columns, Rows;

            public static Layout Raster(int gw, int gh)
            {
                var order = new int[gw * gh];
                for (int i = 0; i < order.Length; i++) order[i] = i;
                return Make(gw, gh, order, order.Length);
            }

            /// <summary>Each full n x n group's patches consecutive (row-major within the group, groups in raster order), then the
            /// patches past the last full group of a row or column, which the blocks see and the pool drops.</summary>
            public static Layout Groups(int gw, int gh, int n)
            {
                int tx = gw / n, ty = gh / n;
                var order = new List<int>(gw * gh);
                var seen = new bool[gw * gh];
                for (int gy = 0; gy < ty; gy++)
                    for (int gx = 0; gx < tx; gx++)
                        for (int ky = 0; ky < n; ky++)
                            for (int kx = 0; kx < n; kx++)
                            {
                                int patch = (gy * n + ky) * gw + gx * n + kx;
                                order.Add(patch);
                                seen[patch] = true;
                            }
                for (int patch = 0; patch < seen.Length; patch++)
                    if (!seen[patch]) order.Add(patch);
                return Make(gw, gh, order.ToArray(), tx * ty);
            }

            private static Layout Make(int gw, int gh, int[] order, int tokens)
            {
                var columns = new int[order.Length];
                var rows = new int[order.Length];
                for (int r = 0; r < order.Length; r++)
                {
                    columns[r] = order[r] % gw;
                    rows[r] = order[r] / gw;
                }
                return new Layout { GridW = gw, GridH = gh, Patches = order.Length, Tokens = tokens, Order = order, Columns = columns, Rows = rows };
            }
        }

        // ================================================================ lifetime

        internal static BackendType BackendOf(IAllocator allocator) => allocator switch
        {
            GgmlAllocator g => g.Context.BackendType switch
            {
                GgmlBackendType.Metal => BackendType.GgmlMetal,
                GgmlBackendType.Cuda => BackendType.GgmlCuda,
                GgmlBackendType.Vulkan => BackendType.GgmlVulkan,
                _ => BackendType.GgmlCpu,
            },
            MlxAllocator => BackendType.Mlx,
            CudaAllocator => BackendType.Cuda,
            _ => BackendType.Cpu,
        };

        public void Dispose()
        {
            lock (_sync)
            {
                if (_disposed) return;
                _disposed = true;
                _patchStaging = null;
            }
            Graph?.Dispose();
            Weights?.Dispose();
        }
    }
}
