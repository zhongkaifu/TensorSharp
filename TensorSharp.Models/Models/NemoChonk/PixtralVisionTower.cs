// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

using TensorSharp.Graph;
using TensorSharp.MLX;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// The Pixtral vision tower (mmproj projector type <c>pixtral</c>) as Mistral 5 ships it, as graph programs on the executor of the model's
    /// allocator (GGML metal/cuda/cpu/vulkan, the managed CPU, MLX, direct CUDA; <see cref="NetworkGraph"/>). The network is llama.cpp's
    /// <c>tools/mtmd/models/pixtral.cpp</c>:
    /// <list type="number">
    /// <item>the P x P x 3 patches (host im2col) times <c>v.patch_embd.weight</c>, then the RMS norm <c>v.pre_ln</c>. There is no table of
    /// positions;</item>
    /// <item>pre-norm blocks: RMS norm; q, k and v without biases; a 2-D rotary on q and k, the first half of each head turned by the patch's
    /// row and the second by its column, with the frequencies of a rotary over the whole head dealt out to the two in turn
    /// (<see cref="Rotate"/>); attention of every patch over every patch; the output product; residual; RMS norm, a SiLU-gated FFN,
    /// residual. No norm follows the last block;</item>
    /// <item>the RMS norm <c>mm.input_norm</c>; the patches of each 2 x 2 block as one row (torch's unfold: a channel's four values together)
    /// times <c>mm.patch_merger</c>; and <c>mm.1</c>, the tanh GELU, <c>mm.2</c> into the text model's width;</item>
    /// <item>the row <c>v.token_embd.img_break</c> after each row of merged tokens but the last (<see cref="Rows"/>).</item>
    /// </list>
    /// The patches run in block order, a block's four consecutive, and the merger's matrix is re-laid to read them so
    /// (<see cref="AddMerger"/>): the merge is a reshape. Attention does not depend on the order, and the rotary's positions follow the patches.
    /// A large image runs as several programs over consecutive blocks when the caller can yield between them (<see cref="YieldPatches"/>).
    /// Calls are serialized per instance.
    /// </summary>
    public sealed class PixtralVisionTower : IDisposable
    {
        /// <summary>The mmproj's projector type.</summary>
        internal const string Projector = "pixtral";

        private const string PatchKernel = "v.patch_embd.weight", BreakRow = "v.token_embd.img_break";
        private const string MergerKernel = "mm.patch_merger.weight", Merger = "mm.patch_merger.linear";

        /// <summary>
        /// The scale of rows that no norm bounds, a feed-forward's gated ones, where a product may read them as F16 (<see cref="Policy.HalfRows"/>).
        /// Mistral 5's last block makes them as large as 5.7e4 on ordinary pictures, and its weights allow 3.3e5 (the largest
        /// |silu(gate h) * up h| over the rows h that an RMS norm can make): past 65,504 an F16 is infinite. A power of two rounds nothing.
        /// </summary>
        private const float UnnormedScale = 1f / 64;

        /// <summary>Bytes an executor whose attention holds every score at once may hold for one piece of query rows.</summary>
        private const long AttentionScoreBudget = 256L << 20;

        private readonly object _sync = new();
        private readonly GgufFile _file;
        private readonly bool _materializesAttention, _packsViews;
        private readonly float[] _breakRow;
        private ModelBase _hostModel;
        private int _preparations;
        private bool _disposed;

        /// <summary>
        /// The tower's claim on its device where the caches are sized from the device's free memory (<see cref="GpuMemoryBudget.Reserve"/>):
        /// its weights until the first image has placed them, and the compute of the largest image (<see cref="ComputeBytes"/>).
        /// </summary>
        private readonly DeviceReservation _reservation;
        private readonly long _reservedCompute;
        private bool _weightsPlaced;

        /// <summary>How the weights are held and the products and the attention run on a backend.</summary>
        internal sealed record Policy
        {
            /// <summary><see cref="NetworkWeights.FloatProductsAsF32"/>.</summary>
            public bool F32Weights { get; init; }

            /// <summary><see cref="NetworkWeights.BFloat16ProductsAsF16"/>.</summary>
            public bool BFloat16AsF16 { get; init; }

            /// <summary><see cref="NetworkWeights.MapFileBlocks"/>: the product weights are the file's mapped pages (3.4 GB of them), which the
            /// system may take back while no image needs them, for a text model that reads its experts from the storage. For the backends that
            /// multiply in host memory: the others upload the weights, from buffers that several workers fill.</summary>
            public bool MapFile { get; init; }

            /// <summary><see cref="NetworkGraph.AttentionHalfKv"/>.</summary>
            public bool HalfKv { get; init; }

            /// <summary><see cref="NetworkGraph.AttentionByProducts"/>.</summary>
            public bool AttentionByProducts { get; init; }

            /// <summary><see cref="NetworkGraph.AttentionPrecision"/>.</summary>
            public long AttentionPrecision { get; init; } = GraphAttentionPrecision.F32Accumulation;

            /// <summary>The products' accumulation and operand precisions (0: the backend's own).</summary>
            public int Accumulation { get; init; }

            public int Operands { get; init; }

            /// <summary>The products may read their rows as F16 (<see cref="UnnormedScale"/>).</summary>
            public bool HalfRows { get; init; }

            /// <summary>The products' rows, and the weights that are F32, at their nearest TF32 values where the GEMM would cut them off to
            /// TF32 (MLX on M5; the other weights' formats are inside TF32), and in F32 whatever the weight's format (an F16 weight's product
            /// otherwise takes them as F16: <see cref="GraphProductPrecision.NearestTf32Operands"/>).</summary>
            public bool NearestTf32 { get; init; }

            /// <summary><see cref="NetworkGraph.FloatProducts"/> and <see cref="NetworkGraph.WideTokenProducts"/>.</summary>
            public bool FloatProducts { get; init; }

            public bool WideProducts { get; init; }

            public static Policy For(BackendType backend) => backend switch
            {
                BackendType.GgmlMetal => new Policy { MapFile = true, HalfKv = true, HalfRows = true },
                BackendType.GgmlCuda => new Policy
                {
                    BFloat16AsF16 = true,
                    Accumulation = NetworkBuilder.PrecisionF32Value,
                    Operands = NetworkBuilder.PrecisionF16Value,
                    HalfRows = true,
                    AttentionPrecision = GraphAttentionPrecision.TensorCores,
                },
                BackendType.GgmlVulkan => new Policy { F32Weights = true, AttentionByProducts = true },
                // (On ARM64 TensorSharp multiplies BF16 weights with F32 rows; ggml-cpu rounds the rows of an F16 weight to F16, and elsewhere those
                // of a BF16 weight to BF16.)
                BackendType.GgmlCpu when RuntimeInformation.ProcessArchitecture == System.Runtime.InteropServices.Architecture.Arm64
                    => new Policy { MapFile = true, HalfRows = true },
                BackendType.GgmlCpu => new Policy { F32Weights = true },
                BackendType.Cuda => new Policy { FloatProducts = true, WideProducts = true, AttentionPrecision = GraphAttentionPrecision.TensorCores },
                BackendType.Mlx => new Policy { MapFile = true, NearestTf32 = true, Operands = (int)GraphProductPrecision.NearestTf32Operands },
                _ => new Policy { F32Weights = true, WideProducts = true },
            };
        }

        /// <summary>Load the tower of the mmproj at <paramref name="mmprojPath"/> onto <paramref name="allocator"/> (the model's;
        /// <paramref name="backend"/> is its backend).</summary>
        public PixtralVisionTower(string mmprojPath, IAllocator allocator, BackendType backend)
            : this(mmprojPath, allocator, backend, executor: null, policy: null) { }

        /// <summary>The programs run on <paramref name="executor"/> (null: the allocator's) as <paramref name="policy"/> says (null: the
        /// backend's).</summary>
        internal PixtralVisionTower(string mmprojPath, IAllocator allocator, BackendType backend, IGraphExecutor executor, Policy policy)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmprojPath);
            ArgumentNullException.ThrowIfNull(allocator);
            policy ??= Policy.For(backend);
            Precision = policy;
            try
            {
                GgufFile gguf = _file = new GgufFile(mmprojPath);
                ReadHyperparameters(gguf);
                Weights = new NetworkWeights(allocator, backend)
                {
                    FloatProductsAsF32 = policy.F32Weights,
                    BFloat16ProductsAsF16 = policy.BFloat16AsF16,
                    MapFileBlocks = policy.MapFile,
                };
                if (policy.NearestTf32 && MlxQuantizedOps.F32GemmRoundsOperands) Weights.RoundToNearestTf32 = IsProductWeight;
                Weights.LoadGguf(gguf, name => (name.StartsWith("v.", StringComparison.Ordinal) && name != BreakRow)
                    || name is "mm.input_norm.weight" or "mm.1.weight" or "mm.1.bias" or "mm.2.weight" or "mm.2.bias");
                AddMerger(gguf);
                _breakRow = ReadValues(gguf, BreakRow, ProjectionDim);
                ValidateWeights();
                Graph = new NetworkGraph(Weights, executor, "pixtral vision tower")
                {
                    AttentionHalfKv = policy.HalfKv,
                    AttentionByProducts = policy.AttentionByProducts,
                    AttentionPrecision = policy.AttentionPrecision,
                    FloatProducts = policy.FloatProducts,
                    WideTokenProducts = policy.WideProducts,
                };
                // A cached GGML program keeps its compute memory, hundreds of megabytes for a large image, and compiling one is cheap.
                Graph.MaxCachedPlans = Graph.Executor is TensorGraphExecutor ? 2 : 0;
                _packsViews = Graph.Executor is TensorGraphExecutor;
                _materializesAttention = policy.AttentionByProducts || (Graph.Executor is TensorGraphExecutor
                    && Graph.Executor is not (MlxGraphExecutor or ManagedGraphExecutor)
                    && !(Graph.Executor is TensorSharp.Cuda.CudaGraphExecutor && TensorSharp.Cuda.CudaFusedOps.HasVisionAttention(allocator, HeadDim)));
                _reservedCompute = ComputeBytes((long)ImageProcessor.MaxTokens * MergeSize * MergeSize);
                _reservation = Reserve(allocator, backend, Weights.BoundBytes + _reservedCompute);
            }
            catch
            {
                Graph?.Dispose();
                Weights?.Dispose();
                _file?.Dispose();
                throw;
            }
            // (The mapping lives as long as the weights that are views of it.)
            if (!policy.MapFile) _file.Dispose();
            Console.WriteLine($"Pixtral vision tower: patch {PatchSize}, merge {MergeSize}, width {Width}, ff {FeedForwardWidth}, {Heads} heads, {Blocks} blocks, " +
                $"projection {ProjectionDim}, images up to {ImageProcessor.LongestEdge} pixels a side ({ImageProcessor.MaxTokens} tokens), " +
                $"on {Graph.Executor.GetType().Name}");
        }

        public NetworkWeights Weights { get; }

        public NetworkGraph Graph { get; }

        internal Policy Precision { get; }

        /// <summary>The preprocessing of the tower's images.</summary>
        public PixtralImageProcessor ImageProcessor { get; private set; }

        public int PatchSize { get; private set; }

        public int MergeSize { get; private set; }

        /// <summary>The tower's width (<c>clip.vision.embedding_length</c>).</summary>
        public int Width { get; private set; }

        public int FeedForwardWidth { get; private set; }

        public int Heads { get; private set; }

        public int HeadDim => Width / Heads;

        public int Blocks { get; private set; }

        public float NormEps { get; private set; }

        public float RopeBase { get; private set; }

        /// <summary>The width of the rows (<c>clip.vision.projection_dim</c>): the text model's embedding width.</summary>
        public int ProjectionDim { get; private set; }

        /// <summary>
        /// Patches of work per program when the caller can yield between programs: a larger image runs as ceil(patches / this) programs over
        /// consecutive blocks, at most <see cref="MaxParts"/>, so that other requests step between them. 0 never splits.
        /// </summary>
        public int YieldPatches { get; set; } = 1024;

        public const int MaxParts = 6;

        /// <summary>Query rows per attention piece; 0: whole, or as many as <see cref="AttentionScoreBudget"/> has room for (tests set it).</summary>
        internal int AttentionChunkRows { get; set; }

        internal double LastEncodeMs { get; private set; }

        internal int LastParts { get; private set; }

        // ---------------------------------------------------------------- loading

        private void ReadHyperparameters(GgufFile gguf)
        {
            string projector = gguf.GetString("clip.vision.projector_type") ?? gguf.GetString("clip.projector_type");
            if (projector != Projector)
                throw new NotSupportedException($"the mmproj's vision projector is '{projector ?? "(none)"}', not '{Projector}'");
            PatchSize = (int)gguf.GetUint32("clip.vision.patch_size");
            MergeSize = (int)gguf.GetUint32("clip.vision.spatial_merge_size", 1);
            Width = (int)gguf.GetUint32("clip.vision.embedding_length");
            FeedForwardWidth = (int)gguf.GetUint32("clip.vision.feed_forward_length");
            Heads = (int)gguf.GetUint32("clip.vision.attention.head_count");
            Blocks = (int)gguf.GetUint32("clip.vision.block_count");
            ProjectionDim = (int)gguf.GetUint32("clip.vision.projection_dim");
            NormEps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
            RopeBase = gguf.GetFloat32("clip.rope.freq_base", 10000f);
            int longestEdge = (int)gguf.GetUint32("clip.vision.preproc_image_size", 0);
            if (PatchSize < 1 || MergeSize < 1 || Width < 1 || FeedForwardWidth < 1 || Heads < 1 || Blocks < 1 || ProjectionDim < 1
                || Width % Heads != 0 || HeadDim % 4 != 0)
                throw new NotSupportedException($"pixtral vision: patch {PatchSize}, merge {MergeSize}, width {Width}, ff {FeedForwardWidth}, {Heads} heads, " +
                    $"{Blocks} blocks, projection {ProjectionDim}");
            string resize = gguf.GetString("clip.vision.image_resize_algo");
            if (longestEdge < 1 || resize != "bicubic_opencv" || !gguf.GetBool("clip.use_silu", false) || !gguf.Tensors.ContainsKey(MergerKernel))
                throw new NotSupportedException("pixtral vision: this mmproj is not Mistral 5's (images resized by bicubic_opencv to preproc_image_size, " +
                    $"a SiLU FFN, a patch merger): preproc_image_size {longestEdge}, image_resize_algo '{resize ?? "(none)"}'");
            ImageProcessor = new PixtralImageProcessor(PatchSize, MergeSize, longestEdge, gguf.GetFloatArray("clip.vision.image_mean"),
                gguf.GetFloatArray("clip.vision.image_std"));
        }

        /// <summary>Whether a product reads the weight, by its name in the set (the norms' multiply value by value).</summary>
        private static bool IsProductWeight(string name)
            => name is PatchKernel or Merger or "mm.1.weight" or "mm.2.weight" || name.Contains(".attn_") || name.Contains(".ffn_");

        private static float[] ReadValues(GgufFile gguf, string name, long count)
        {
            if (!gguf.Tensors.TryGetValue(name, out GgufTensorInfo info) || info.NumElements != count)
                throw new NotSupportedException($"pixtral vision: the mmproj has no '{name}' of {count} values");
            var values = new float[count];
            if (info.Type == GgmlTensorType.F32) gguf.ReadTensorDataToFloat32(info, values, count);
            else NativeDequant.DequantizeToFloat32((int)info.Type, gguf.ReadTensorData(info), 0, values, 0, count);
            return values;
        }

        /// <summary>
        /// The patch merger's matrix over a block's patches one after the other, [patch (0,0) | patch (0,1) | ..], from the file's, which reads
        /// a channel's values of all patches together (torch's unfold: value c * merge^2 + ky * merge + kx).
        /// </summary>
        private void AddMerger(GgufFile gguf)
        {
            int cells = MergeSize * MergeSize, wide = checked(cells * Width);
            float[] stored = ReadValues(gguf, MergerKernel, (long)wide * Width);
            var laid = new float[stored.LongLength];
            System.Threading.Tasks.Parallel.For(0, Width, o =>
            {
                ReadOnlySpan<float> from = stored.AsSpan(o * wide, wide);
                Span<float> to = laid.AsSpan(o * wide, wide);
                for (int c = 0; c < Width; c++)
                    for (int p = 0; p < cells; p++)
                        to[p * Width + c] = from[c * cells + p];
            });
            Weights.AddF32(Merger, laid, wide, Width);
        }

        private void ValidateWeights()
        {
            Require(PatchKernel, 3L * PatchSize * PatchSize * Width);
            Require("v.pre_ln.weight", Width);
            Require("mm.input_norm.weight", Width);
            Require("mm.1.weight", (long)Width * ProjectionDim);
            Require("mm.2.weight", (long)ProjectionDim * ProjectionDim);
            for (int l = 0; l < Blocks; l++)
            {
                string p = $"v.blk.{l}.";
                Require(p + "ln1.weight", Width);
                Require(p + "ln2.weight", Width);
                foreach (string n in new[] { "attn_q", "attn_k", "attn_v", "attn_out" }) Require($"{p}{n}.weight", (long)Width * Width);
                foreach (string n in new[] { "ffn_gate", "ffn_up", "ffn_down" }) Require($"{p}{n}.weight", (long)Width * FeedForwardWidth);
            }

            void Require(string name, long elements)
            {
                if (!Weights.TryGet(name, out NetworkWeight w)) throw new NotSupportedException($"pixtral vision: the mmproj has no '{name}'");
                if (w.Elements != elements) throw new NotSupportedException($"pixtral vision: '{name}' is [{string.Join(", ", w.Ne)}], not {elements} values");
            }
        }

        // ---------------------------------------------------------------- the text model beside the tower

        /// <summary>The text model whose images the tower encodes: one that serves routed experts from the host has the tower drop its device
        /// copies after a request's images, as its experts are paged through the memory they would hold.</summary>
        public void SetHostModel(ModelBase model) => _hostModel = model;

        /// <summary>Tests: stands in for the text model's <see cref="ModelBase.ServesExpertsFromHost"/>.</summary>
        internal bool? ServesExpertsFromHostForTests { get; set; }

        private bool DropsIdleCopies => ServesExpertsFromHostForTests ?? _hostModel?.ServesExpertsFromHost ?? false;

        /// <summary>A request's images are about to be encoded; <see cref="EndMediaPreparation"/> ends it. Requests interleave where an encode
        /// yields the GPU lock: the last to end drops the copies.</summary>
        internal void BeginMediaPreparation() => Interlocked.Increment(ref _preparations);

        internal void EndMediaPreparation()
        {
            if (Interlocked.Decrement(ref _preparations) == 0 && DropsIdleCopies) ReleaseDeviceCopies();
        }

        /// <summary>Drops the copies of the weights that the backend keeps on its device (the GGML backends bind them by their host address)
        /// and the compiled programs' memory; the next image places them again. Returns the number of weights released.</summary>
        internal int ReleaseDeviceCopies()
        {
            lock (_sync)
            {
                if (_disposed) return 0;
                Graph.ClearCache();
                int released = Weights.ReleaseHostBoundCopies();
                if (released > 0 && _weightsPlaced)
                {
                    _weightsPlaced = false;
                    if (_reservation != null) _reservation.Bytes = Weights.BoundBytes + _reservedCompute;
                }
                return released;
            }
        }

        /// <summary>Encode a small blank image, so that the first request does not wait for the weights' upload and the kernels. The processor's
        /// backends have neither, and copies that would be dropped again are not made.</summary>
        public void WarmUp()
        {
            if (DropsIdleCopies || Weights.Backend is BackendType.Cpu or BackendType.GgmlCpu) return;
            int side = Math.Min(4 * ImageProcessor.Unit, ImageProcessor.TargetSize(ImageProcessor.LongestEdge, ImageProcessor.LongestEdge).Width);
            Encode(new float[3 * side * side], side, side).Dispose();
        }

        // ---------------------------------------------------------------- encoding

        /// <summary>The rows an image of <paramref name="width"/> x <paramref name="height"/> resized pixels takes: its merged tokens, and a
        /// break after each row of them but the last.</summary>
        public int Rows(int width, int height)
        {
            int unit = PatchSize * MergeSize, across = width / unit, down = height / unit;
            return across * down + down - 1;
        }

        /// <summary>
        /// Encode channel-first [3, <paramref name="height"/>, <paramref name="width"/>] normalized pixels, sides multiples of patch * merge
        /// (<see cref="ImageProcessor"/>), into [<see cref="Rows"/>, <see cref="ProjectionDim"/>] rows on the tower's allocator, the caller's:
        /// the merged tokens in raster order with the break rows among them. <paramref name="betweenParts"/> runs between the programs of a
        /// large image (a caller holding its model's GPU lock yields it there).
        /// </summary>
        public Tensor Encode(float[] pixels, int width, int height, Action betweenParts = null)
        {
            ArgumentNullException.ThrowIfNull(pixels);
            ObjectDisposedException.ThrowIf(_disposed, this);
            int unit = PatchSize * MergeSize;
            if (width < 1 || height < 1 || width % unit != 0 || height % unit != 0 || pixels.LongLength != 3L * width * height)
                throw new ArgumentException($"pixtral vision: {pixels.LongLength} values for 3 x {width} x {height} pixels, sides multiples of {unit}");
            long start = Stopwatch.GetTimestamp();
            int across = width / PatchSize, n = across * (height / PatchSize), values = 3 * PatchSize * PatchSize;
            int[] order = BlockOrder(across, height / PatchSize, MergeSize);
            float[] patches = MuseGlimmerVisionGrid.Patchify(pixels, width, height, PatchSize, order);
            var (row, column) = (new int[n], new int[n]);
            for (int i = 0; i < n; i++) (row[i], column[i]) = Math.DivRem(order[i], across);
            int parts = PartsFor(n, betweenParts != null);
            var result = new Tensor(Weights.Allocator, DType.Float32, Rows(width, height), ProjectionDim);
            try
            {
                lock (_sync)
                {
                    float[] x = patches;
                    for (int part = 0; part < parts; part++)
                    {
                        int first = part * Blocks / parts, last = (part + 1) * Blocks / parts;
                        if (part > 0)
                        {
                            x = SplitEncode.Pause(_sync, betweenParts, Graph, x);
                            ObjectDisposedException.ThrowIf(_disposed, this);
                        }
                        float[] input = x;
                        x = Graph.Run(b =>
                        {
                            NetValue h = first == 0 ? EmitStem(b, b.Input(input, values, n)) : b.Input(input, Width, n);
                            h = EmitBlocks(b, h, row, column, first, last);
                            b.Output(last == Blocks ? EmitProjector(b, h) : h);
                        })[0];
                    }
                    SetRows(result, x, width / unit, height / unit);
                    if (!_weightsPlaced)
                    {
                        // The device's own readings count the weights from here on.
                        _weightsPlaced = true;
                        if (_reservation != null) _reservation.Bytes = _reservedCompute;
                    }
                }
            }
            catch
            {
                result.Dispose();
                throw;
            }
            LastParts = parts;
            LastEncodeMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            Console.WriteLine($"  Vision encode: {LastEncodeMs:F0} ms ({parts} program{(parts == 1 ? "" : "s")} on {Graph.Executor.GetType().Name}), " +
                $"{width}x{height} pixels, {n} patches -> {result.Sizes[0]} rows");
            return result;
        }

        /// <summary>The merged tokens' rows with the break rows among them.</summary>
        private void SetRows(Tensor result, float[] tokens, int across, int down)
        {
            int d = ProjectionDim, line = (across + 1) * d;
            var rows = new float[(long)result.Sizes[0] * d];
            for (int y = 0; y < down; y++)
            {
                tokens.AsSpan(y * across * d, across * d).CopyTo(rows.AsSpan(y * line));
                if (y + 1 < down) _breakRow.CopyTo(rows.AsSpan(y * line + across * d));
            }
            result.SetElementsAsFloat(rows);
        }

        /// <summary>Raster indices of the patches of a grid, block by block (blocks and a block's patches row by row).</summary>
        internal static int[] BlockOrder(int across, int down, int merge)
        {
            var order = new int[across * down];
            int i = 0;
            for (int y = 0; y < down; y += merge)
                for (int x = 0; x < across; x += merge)
                    for (int ky = 0; ky < merge; ky++)
                        for (int kx = 0; kx < merge; kx++)
                            order[i++] = (y + ky) * across + x + kx;
            return order;
        }

        /// <summary>Programs an image of <paramref name="patches"/> patches runs as (<see cref="YieldPatches"/>).</summary>
        internal int PartsFor(int patches, bool canYield)
            => !canYield || YieldPatches <= 0 || patches <= YieldPatches ? 1
                : Math.Min(Math.Min(MaxParts, Blocks), (patches + YieldPatches - 1) / YieldPatches);

        // ---------------------------------------------------------------- the network

        private NetValue EmitStem(NetworkBuilder b, NetValue patches)
            => b.RmsNorm(Product(b, b.Weight(PatchKernel, patches.Ne0, Width), patches), "v.pre_ln.weight", NormEps);

        /// <summary>Blocks [<paramref name="first"/>, <paramref name="last"/>) over [width, patches].</summary>
        private NetValue EmitBlocks(NetworkBuilder b, NetValue x, int[] row, int[] column, int first, int last)
        {
            long n = x.Ne1;
            NetValue rows = b.InputI32(row), columns = b.InputI32(column);
            for (int l = first; l < last; l++)
            {
                string p = $"v.blk.{l}.";
                NetValue h = b.RmsNorm(x, p + "ln1.weight", NormEps);
                NetValue q = Rotate(b, b.Reshape(Linear(b, h, p + "attn_q"), HeadDim, Heads, n), rows, columns);
                NetValue k = Rotate(b, b.Reshape(Linear(b, h, p + "attn_k"), HeadDim, Heads, n), rows, columns);
                NetValue v = b.Reshape(Linear(b, h, p + "attn_v"), HeadDim, Heads, n);
                x = b.Add(x, Linear(b, Attend(b, q, k, v), p + "attn_out"));
                h = b.RmsNorm(x, p + "ln2.weight", NormEps);
                x = b.Add(x, FeedForward(b, h, p));
            }
            return x;
        }

        /// <summary>down (silu(gate h) * up h).</summary>
        private NetValue FeedForward(NetworkBuilder b, NetValue h, string p)
            => Linear(b, b.SwiGlu(Linear(b, h, p + "ffn_gate"), Linear(b, h, p + "ffn_up")), p + "ffn_down", unnormed: true);

        /// <summary>mm.input_norm, the merge, and the two-layer projection: [<see cref="ProjectionDim"/>, tokens].</summary>
        private NetValue EmitProjector(NetworkBuilder b, NetValue x)
        {
            int cells = MergeSize * MergeSize;
            x = b.RmsNorm(x, "mm.input_norm.weight", NormEps);
            x = Product(b, b.Weight(Merger), b.Reshape(x, (long)Width * cells, x.Ne1 / cells));
            x = b.Gelu(Linear(b, x, "mm.1"));
            return Linear(b, x, "mm.2");
        }

        /// <summary>The weight <paramref name="name"/> times <paramref name="x"/>, plus its bias where the mmproj has one. Rows that are
        /// <paramref name="unnormed"/> go into a product that may read F16 scaled: by <see cref="UnnormedScale"/>, or each by its own
        /// (<see cref="NetworkBuilder.HalfSafeRows"/>) on an executor whose products sum in F16 too.</summary>
        private NetValue Linear(NetworkBuilder b, NetValue x, string name, bool unnormed = false)
        {
            NetValue scales = default;
            float scale = unnormed && Precision.HalfRows ? UnnormedScale : 1f;
            if (scale != 1f) x = b.Scale(x, scale);
            else if (unnormed) (x, scales) = b.HalfSafeRows(x);
            NetValue y = b.Scale(Product(b, b.Weight(name + ".weight"), x), b.WeightScale(name + ".weight") / scale);
            if (scales.Valid) y = b.Mul(y, scales);
            return Weights.Contains(name + ".bias") ? b.Add(y, b.Vector(name + ".bias", y.Ne0)) : y;
        }

        private NetValue Product(NetworkBuilder b, NetValue weight, NetValue x) => b.MatMul(weight, x, Precision.Accumulation, Precision.Operands);

        /// <summary>
        /// The 2-D rotary over heads [d, heads, n] (llama.cpp's build_rope_2d with interleaved frequencies). A 1-D rotary over the head turns
        /// its d / 2 pairs at frequencies base^(-2i / d); here the first half of the head takes the even ones at the patch's row, the second the
        /// odd ones at its column. Either is ggml's rotary of adjacent pairs over d / 2 values, the second at 1 / base^(2 / d) of the scale.
        /// </summary>
        private NetValue Rotate(NetworkBuilder b, NetValue x, NetValue rows, NetValue columns)
        {
            long half = HeadDim / 2;
            var ne = new[] { half, x.Ne1, x.Ne2 };
            var nb = new[] { x.Ne0 * sizeof(float), x.Ne0 * x.Ne1 * sizeof(float) };
            NetValue Turn(long offset, NetValue positions, float scale)
            {
                NetValue part = b.View(x, ne, nb, offset * sizeof(float));
                // (The tensor executors' rotary reads packed rows; ggml's a view where it lies.)
                return b.Op(GraphOp.RopeExt, new[] { _packsViews ? b.Cont(part) : part, positions }, ne, new long[] { half, 0, 0 },
                    new[] { RopeBase, scale, 0f, 1f, 32f, 1f });
            }
            return b.Concat(Turn(0, rows, 1f), Turn(half, columns, MathF.Pow(RopeBase, -2f / HeadDim)), 0);
        }

        /// <summary>Attention of every row over every row, in pieces of query rows where the executor holds the scores: [width, n].</summary>
        private NetValue Attend(NetworkBuilder b, NetValue q, NetValue k, NetValue v)
        {
            float scale = 1f / MathF.Sqrt(HeadDim);
            int n = (int)q.Ne2, chunk = QueryChunk(n);
            if (chunk >= n) return b.Attention(q, k, v, scale);
            var pieces = new List<NetValue>();
            for (int at = 0; at < n; at += chunk)
                pieces.Add(b.Attention(b.Slice(q, 2, at, Math.Min(chunk, n - at)), k, v, scale));
            while (pieces.Count > 1)
            {
                // (Joined in pairs: a value is copied log2 of the pieces' count times.)
                var joined = new List<NetValue>((pieces.Count + 1) / 2);
                for (int i = 0; i < pieces.Count; i += 2) joined.Add(i + 1 < pieces.Count ? b.Concat(pieces[i], pieces[i + 1], 1) : pieces[i]);
                pieces = joined;
            }
            return pieces[0];
        }

        private int QueryChunk(int n)
        {
            if (AttentionChunkRows > 0) return AttentionChunkRows;
            if (!_materializesAttention) return n;
            long rows = AttentionScoreBudget / ((long)Heads * n * sizeof(float)) / 64 * 64;
            return (int)Math.Clamp(rows, Math.Min(64, n), n);
        }

        // ---------------------------------------------------------------- device memory

        /// <summary>The bytes the tower claims on its device now (0: none).</summary>
        internal long ReservedBytes => _disposed ? 0 : _reservation?.Bytes ?? 0;

        /// <summary>The device memory an image of <paramref name="patches"/> patches takes beside the weights.</summary>
        internal long ComputeBytes(long patches)
        {
            long perPatch = (3L * FeedForwardWidth + 2L * Width) * sizeof(float);
            return patches * perPatch * 5 / 4 + (_materializesAttention ? AttentionScoreBudget : 0);
        }

        private static DeviceReservation Reserve(IAllocator allocator, BackendType backend, long bytes) => backend switch
        {
            BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.GgmlMetal
                => GpuMemoryBudget.Reserve(backend, GpuMemoryBudget.GgmlDevice, "pixtral vision tower", bytes),
            BackendType.Cuda when allocator is TensorSharp.Cuda.CudaAllocator cuda => GpuMemoryBudget.Reserve(backend, cuda.DeviceId, "pixtral vision tower", bytes),
            _ => null,
        };

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _reservation?.Dispose();
            lock (_sync)
            {
                Graph?.Dispose();
                Weights?.Dispose();
                _file.Dispose();
            }
        }
    }
}
