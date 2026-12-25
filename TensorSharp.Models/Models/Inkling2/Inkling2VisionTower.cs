// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;

using TensorSharp.Graph;
using TensorSharp.MLX;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// The Inkling 2 vision tower (mmproj projector type <c>inkling2v</c>) as graph programs on the executor of the model's
    /// allocator (<see cref="NetworkGraph"/>): preprocessed pixels in (<see cref="Inkling2ImageProcessor"/>), one row of the
    /// language model's embedding width per merged 2 x 2 patch block out. The network is llama.cpp's
    /// <c>tools/mtmd/models/inkling2v.cpp</c> over the checkpoint's <c>model.visual</c> (converted by llama.cpp's
    /// <c>conversion/inkling2.py</c>):
    /// <list type="number">
    /// <item>patchify: the 20 x 20 x 3 patches (host im2col, raster order) times <c>v.patch_embd.weight</c> (no bias), plus the
    /// learned 32 x 32 position grid bilinearly resampled to the image's patch grid (half-pixel centres, edges clamped: ggml's
    /// <c>GGML_SCALE_MODE_BILINEAR</c>, as PyTorch's <c>align_corners=False</c>); then a CLS row,
    /// <c>v.class_embd + v.class_position_embd</c>, in front of the patches and <c>v.pre_ln</c> over all of them;</item>
    /// <item>23 pre-LN layers over every row: LayerNorm (with bias), biased q/k/v, a 2-D NORM rotary of base 10000 (the first
    /// half of each head turned by the 1-indexed column, the second by the row, adjacent pairs in each half; the CLS row at
    /// position 0), attention over all rows, the biased output product times the layer scale <c>ls1</c>, residual; LayerNorm,
    /// an erf-GELU MLP times <c>ls2</c>, residual. No post-norm;</item>
    /// <item>the CLS row dropped, each 2 x 2 block's four patches concatenated patch-outer (out[s * width + c], s = dy * 2 +
    /// dx: llama.cpp's <c>build_patch_merge_permute</c>), then the adapter mm.1, erf-GELU, mm.2 (biases when the mmproj has
    /// them; the published one has none).</item>
    /// </list>
    /// A large image runs as several programs over consecutive layer ranges when the caller can yield between them
    /// (<see cref="YieldPatches"/>). Calls are serialized per instance.
    /// </summary>
    public sealed class Inkling2VisionTower : IDisposable
    {
        private const string PatchKernel = "v.patch_embd.weight";
        private const string PositionTable = "v.position_embd.weight";
        private const string ClassEmbedding = "v.class_embd";
        private const string ClassPosition = "v.class_position_embd.weight";

        /// <summary>Bytes the executors whose attention holds every score at once (the managed CPU, direct CUDA) may hold for one
        /// piece of query rows' scores.</summary>
        private const long AttentionScoreBudget = 256L << 20;

        /// <summary>Most geometries whose host tables are kept (a video's frames share one).</summary>
        private const int MaxCachedGeometries = 4;

        private readonly bool _materializesAttention;
        private readonly bool _packsRotaryViews;
        private readonly bool _metal;
        private readonly float[] _positionTable;
        private readonly Dictionary<long, Geometry> _geometries = new();
        private readonly LinkedList<long> _geometryOrder = new();
        private readonly object _sync = new();
        private readonly DeviceReservation _reservation;
        private bool _weightsUploaded;
        private bool _disposed;
        private float[] _imageMean, _imageStd;

        /// <summary>Load the vision tower of the mmproj at <paramref name="mmprojPath"/> onto <paramref name="allocator"/> (the
        /// model's; <paramref name="backend"/> is its backend, which decides the weights' formats).</summary>
        public Inkling2VisionTower(string mmprojPath, IAllocator allocator, BackendType backend)
            : this(OpenGguf(mmprojPath), allocator, backend, ownsFile: true)
        {
        }

        /// <summary>Load the vision tower of an opened mmproj (the caller keeps <paramref name="mmproj"/>).</summary>
        public Inkling2VisionTower(GgufFile mmproj, IAllocator allocator, BackendType backend)
            : this(mmproj, allocator, backend, ownsFile: false)
        {
        }

        /// <summary>As the public constructor, the programs run on <paramref name="executor"/> in place of the one registered
        /// for the allocator (a test's reference executor).</summary>
        internal Inkling2VisionTower(GgufFile mmproj, IAllocator allocator, BackendType backend, IGraphExecutor executor)
            : this(mmproj, allocator, backend, ownsFile: false, executor)
        {
        }

        private Inkling2VisionTower(GgufFile gguf, IAllocator allocator, BackendType backend, bool ownsFile, IGraphExecutor executor = null)
        {
            ArgumentNullException.ThrowIfNull(gguf);
            ArgumentNullException.ThrowIfNull(allocator);
            try
            {
                ReadHyperparameters(gguf);
                _positionTable = ReadPositionTable(gguf);
                Weights = new NetworkWeights(allocator, backend);
                Weights.LoadGguf(gguf, n => (n.StartsWith("v.", StringComparison.Ordinal) && n != PositionTable)
                    || n.StartsWith("mm.1.", StringComparison.Ordinal) || n.StartsWith("mm.2.", StringComparison.Ordinal));
                ValidateWeights();
                // As the Muse-Glimmer tower: the products keep their activations in F32 on direct CUDA (its int8 and F16
                // activation lanes drift from the F32 rows), the managed executor keeps its integer dot, and MLX keeps its own
                // products as before; GGML does not read the flag.
                Graph = new NetworkGraph(Weights, executor, "inkling2v vision tower") { MaxCachedPlans = MaxParts };
                Graph.FloatProducts = Graph.Executor is not (ManagedGraphExecutor or MlxGraphExecutor);
                _materializesAttention = Graph.Executor is TensorGraphExecutor && Graph.Executor is not MlxGraphExecutor;
                _metal = backend == BackendType.GgmlMetal;
                ReservedComputeBytes = ComputeBytes((long)MaxTokens * MergeSize * MergeSize + 1);
                _reservation = ReserveDevice(allocator, backend, Weights.QuantizedBytes + Weights.DenseBytes + ReservedComputeBytes);
                // GGML's rotary kernels read a strided half-head view where it lies; the tensor executors' do not.
                _packsRotaryViews = Graph.Executor is TensorGraphExecutor;
            }
            catch
            {
                _reservation?.Dispose();
                Graph?.Dispose();
                Weights?.Dispose();
                throw;
            }
            finally
            {
                if (ownsFile) gguf.Dispose();
            }
            ImageProcessor = new Inkling2ImageProcessor(PatchSize, MergeSize, MaxTokens, _imageMean, _imageStd);
        }

        private static GgufFile OpenGguf(string path)
        {
            ArgumentException.ThrowIfNullOrEmpty(path);
            return new GgufFile(path);
        }

        /// <summary>The tower's weights (v.* without the position grid, and the adapter mm.1-2).</summary>
        public NetworkWeights Weights { get; }

        /// <summary>The graph runner.</summary>
        public NetworkGraph Graph { get; }

        /// <summary>The preprocessing: the padding to whole merged blocks and the normalization.</summary>
        public Inkling2ImageProcessor ImageProcessor { get; }

        /// <summary>Tower width (<c>clip.vision.embedding_length</c>).</summary>
        public int EmbeddingLength { get; private set; }

        public int BlockCount { get; private set; }
        public int HeadCount { get; private set; }
        public int HeadDim { get; private set; }
        public int FeedForwardLength { get; private set; }
        public int PatchSize { get; private set; }
        public int MergeSize { get; private set; }

        /// <summary>LayerNorm epsilon (<c>clip.vision.attention.layer_norm_epsilon</c>).</summary>
        public float NormEps { get; private set; }

        /// <summary>The 2-D rotary's base: llama.cpp hardcodes 10000 for this projector (its converter refuses any other).</summary>
        public float RopeTheta { get; private set; }

        /// <summary>Width of the rows (<c>clip.vision.projection_dim</c>): the language model's embedding width.</summary>
        public int ProjectionDim { get; private set; }

        /// <summary>The position grid's side, sqrt(position rows): 32.</summary>
        public int GridSide { get; private set; }

        /// <summary>Most merged tokens an image takes (mtmd's set_limit_image_tokens(1, 4096)); a larger image is scaled down.</summary>
        public const int MaxTokens = 4096;

        /// <summary>
        /// Query rows per attention piece on the executors whose attention holds every score at once (the managed CPU and
        /// direct CUDA): 0 sizes the pieces to keep each piece's scores under 256 MiB; a positive value forces that size
        /// (tests). GGML (flash attention) and MLX (fused attention) run one piece.
        /// </summary>
        public int AttentionChunkRows { get; set; }

        /// <summary>
        /// Patches of work per program when the caller can yield between programs (an <c>Encode</c> callback: the model's
        /// GPU-lock yield): a larger image runs the tower as ceil(patches / this) programs over consecutive layer ranges (at
        /// most <see cref="MaxParts"/>), the activations passing between them in F32. 0 never splits; without a callback an
        /// image is one program. Default 2048: a 760 x 440 frame (836 patches) and a 1280 x 720 image (2304 patches, two
        /// programs) stay short.
        /// </summary>
        public int YieldPatches { get; set; } = 2048;

        /// <summary>Most programs a split image runs as (<see cref="YieldPatches"/>).</summary>
        public const int MaxParts = 5;

        /// <summary>The last encode's wall time and its programs (for the probes).</summary>
        internal double LastEncodeMs { get; private set; }

        internal int LastParts { get; private set; }

        // ================================================================ loading

        private void ReadHyperparameters(GgufFile gguf)
        {
            string projector = gguf.GetString("clip.vision.projector_type") ?? gguf.GetString("clip.projector_type");
            if (!string.Equals(projector, "inkling2v", StringComparison.Ordinal))
                throw new NotSupportedException($"inkling2v vision: the mmproj's vision projector is '{projector ?? "(none)"}', not 'inkling2v'");
            PatchSize = (int)gguf.GetUint32("clip.vision.patch_size", 20);
            MergeSize = (int)gguf.GetUint32("clip.vision.spatial_merge_size", 2);
            EmbeddingLength = (int)gguf.GetUint32("clip.vision.embedding_length", 1024);
            FeedForwardLength = (int)gguf.GetUint32("clip.vision.feed_forward_length", 4096);
            HeadCount = (int)gguf.GetUint32("clip.vision.attention.head_count", 16);
            BlockCount = (int)gguf.GetUint32("clip.vision.block_count", 23);
            NormEps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
            ProjectionDim = (int)gguf.GetUint32("clip.vision.projection_dim", 2304);
            RopeTheta = gguf.GetFloat32("clip.vision.rope.freq_base", 10000f);
            if (PatchSize < 1 || MergeSize != 2 || EmbeddingLength < 1 || HeadCount < 1 || EmbeddingLength % HeadCount != 0
                || BlockCount < 1 || ProjectionDim < 1)
                throw new NotSupportedException($"inkling2v vision: patch {PatchSize}, merge {MergeSize}, width {EmbeddingLength}, " +
                    $"{HeadCount} heads, {BlockCount} layers, projection {ProjectionDim} (this port runs merge 2, as llama.cpp)");
            HeadDim = EmbeddingLength / HeadCount;
            if (HeadDim % 4 != 0)
                throw new NotSupportedException($"inkling2v vision: a {HeadDim}-wide head (the 2-D rotary turns each half in pairs)");
            _imageMean = gguf.GetFloatArray("clip.vision.image_mean");
            _imageStd = gguf.GetFloatArray("clip.vision.image_std");
        }

        private float[] ReadPositionTable(GgufFile gguf)
        {
            if (!gguf.Tensors.TryGetValue(PositionTable, out GgufTensorInfo info) || info.Shape.Length != 2 || (int)info.Shape[0] != EmbeddingLength)
                throw new NotSupportedException($"inkling2v vision: the mmproj has no [{EmbeddingLength}, side * side] '{PositionTable}'");
            long rows = (long)info.Shape[1];
            GridSide = (int)Math.Round(Math.Sqrt(rows));
            if ((long)GridSide * GridSide != rows)
                throw new NotSupportedException($"inkling2v vision: {PositionTable} has {rows} rows, which is not a square grid");
            var values = new float[info.NumElements];
            if (info.Type == GgmlTensorType.F32)
                gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
            else
                NativeDequant.DequantizeToFloat32((int)info.Type, gguf.ReadTensorData(info), 0, values, 0, values.LongLength);
            return values;
        }

        private void ValidateWeights()
        {
            foreach (string n in new[] { PatchKernel, ClassEmbedding, ClassPosition, "v.pre_ln.weight", "v.pre_ln.bias", "mm.1.weight", "mm.2.weight" })
                Require(n, -1);
            string[] block = { "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias", "ls1.weight", "ls2.weight", "attn_q.weight", "attn_q.bias",
                "attn_k.weight", "attn_k.bias", "attn_v.weight", "attn_v.bias", "attn_out.weight", "attn_out.bias", "ffn_up.weight", "ffn_up.bias",
                "ffn_down.weight", "ffn_down.bias" };
            for (int l = 0; l < BlockCount; l++)
                foreach (string n in block) Require($"v.blk.{l}.{n}", l);
            long patchValues = 3L * PatchSize * PatchSize;
            if (Weights.Get(PatchKernel).Elements != patchValues * EmbeddingLength)
                throw new NotSupportedException($"inkling2v vision: {PatchKernel} has {Weights.Get(PatchKernel).Elements} values, not {patchValues} x {EmbeddingLength}");
            if (Weights.Get("mm.1.weight").Elements != (long)EmbeddingLength * MergeSize * MergeSize * Weights.Get("mm.1.weight").Rows)
                throw new NotSupportedException($"inkling2v vision: mm.1 does not take the {MergeSize} x {MergeSize} merged rows of {EmbeddingLength}");
            if (Weights.Get("mm.2.weight").Rows != ProjectionDim)
                throw new NotSupportedException($"inkling2v vision: mm.2 has {Weights.Get("mm.2.weight").Rows} rows, projection_dim is {ProjectionDim}");

            void Require(string name, int layer)
            {
                if (!Weights.Contains(name))
                    throw new NotSupportedException(layer < 0
                        ? $"inkling2v vision: the mmproj lacks '{name}'"
                        : $"inkling2v vision: layer {layer} lacks '{name}'");
            }
        }

        // ================================================================ encoding

        /// <summary>
        /// Encode channel-first [3, <paramref name="height"/>, <paramref name="width"/>] normalized pixels (sides multiples of
        /// patch * merge: <see cref="Inkling2ImageProcessor"/>) into [tokens, <see cref="ProjectionDim"/>] F32 rows in raster
        /// order over the merged blocks, on the tower's allocator (the caller owns them). <paramref name="betweenParts"/> runs
        /// where the tower can pause between pieces of the work (a caller holding its model's GPU lock yields it there).
        /// </summary>
        public Tensor Encode(float[] pixels, int width, int height, Action betweenParts = null)
        {
            float[] rows = EncodeToHost(pixels, width, height, out int tokens, betweenParts);
            var result = new Tensor(Weights.Allocator, DType.Float32, tokens, ProjectionDim);
            result.SetElementsAsFloat(rows);
            return result;
        }

        /// <summary>As <see cref="Encode"/>, the rows as host values [tokens * <see cref="ProjectionDim"/>].</summary>
        internal float[] EncodeToHost(float[] pixels, int width, int height, out int tokens, Action betweenParts = null)
        {
            ArgumentNullException.ThrowIfNull(pixels);
            ObjectDisposedException.ThrowIf(_disposed, this);
            int unit = PatchSize * MergeSize;
            if (width <= 0 || height <= 0 || width % unit != 0 || height % unit != 0)
                throw new ArgumentException($"inkling2v vision expects a {unit}-aligned image, got {width}x{height}.");
            if (pixels.LongLength < 3L * width * height)
                throw new ArgumentException($"pixels holds {pixels.Length} floats, expected {3L * width * height} for [3, {height}, {width}].");

            long start = Stopwatch.GetTimestamp();
            int gw = width / PatchSize, gh = height / PatchSize;
            Geometry geo = GeometryOf(gw, gh);
            int n = geo.Patches;
            int values = 3 * PatchSize * PatchSize;
            float[] patches = MuseGlimmerVisionGrid.Patchify(pixels, width, height, PatchSize, geo.Raster);
            int parts = PartsFor(n, betweenParts != null);
            float[] rows;
            lock (_sync)
            {
                if (parts == 1)
                {
                    rows = Graph.Run(b => b.Output(EmitTower(b, b.Input(patches, values, n), geo, 0, BlockCount, stem: true, head: true)))[0];
                }
                else
                {
                    float[] x = null;
                    for (int part = 0; part < parts; part++)
                    {
                        int first = part * BlockCount / parts, last = (part + 1) * BlockCount / parts;
                        if (part > 0)
                        {
                            x = SplitEncode.Pause(_sync, betweenParts, Graph, x);
                            ObjectDisposedException.ThrowIf(_disposed, this);
                        }
                        float[] input = x;
                        x = Graph.Run(b => b.Output(part == 0
                            ? EmitTower(b, b.Input(patches, values, n), geo, first, last, stem: true, head: false)
                            : EmitTower(b, b.Input(input, EmbeddingLength, n + 1), geo, first, last, stem: false, head: last == BlockCount)))[0];
                    }
                    rows = x;
                }
                rows = (float[])rows.Clone();
            }
            tokens = geo.Tokens;
            if (_reservation != null && !_weightsUploaded)
            {
                // The weights are on the device now, and the device's readings count them.
                _weightsUploaded = true;
                _reservation.Bytes = ReservedComputeBytes;
            }
            LastParts = parts;
            LastEncodeMs = (Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency;
            Console.WriteLine($"  Vision encode: {LastEncodeMs:F0} ms total ({parts} program{(parts == 1 ? "" : "s")} on {Graph.Executor.GetType().Name}), " +
                $"{width}x{height} -> {gw}x{gh} patches ({n}) -> {tokens} tokens");
            return rows;
        }

        /// <summary>Programs an image of <paramref name="patches"/> patches runs as (<see cref="YieldPatches"/>).</summary>
        internal int PartsFor(int patches, bool canYield)
            => !canYield || YieldPatches <= 0 || patches <= YieldPatches
                ? 1
                : Math.Min(Math.Min(MaxParts, BlockCount), (patches + YieldPatches - 1) / YieldPatches);

        // ================================================================ geometry

        /// <summary>Everything that depends only on the patch grid, host-side: the rotary positions (the CLS row first), the
        /// resampled position rows, and the gather of the patch rows (after the CLS row) into 2 x 2 blocks.</summary>
        internal sealed class Geometry
        {
            public int GridW, GridH, Patches, Tokens;

            /// <summary>The raster patch order 0 .. Patches - 1 (the patch rows' order).</summary>
            public int[] Raster;

            /// <summary>1-indexed column and row of each row, the CLS row first at 0 (the rotary's positions).</summary>
            public int[] Columns, Rows;

            /// <summary>For each merged block in raster order, its four patches' rows (CLS at row 0, so patch p is row p + 1):
            /// (2X, 2Y), (2X + 1, 2Y), (2X, 2Y + 1), (2X + 1, 2Y + 1).</summary>
            public int[] MergeGather;

            /// <summary>[Patches * EmbeddingLength] position rows in raster order.</summary>
            public float[] PositionRows;
        }

        internal Geometry GeometryOf(int gw, int gh)
        {
            long key = ((long)gh << 32) | (uint)gw;
            lock (_geometries)
            {
                if (_geometries.TryGetValue(key, out Geometry cached))
                {
                    _geometryOrder.Remove(key);
                    _geometryOrder.AddFirst(key);
                    return cached;
                }
            }
            Geometry g = MakeGeometry(gw, gh);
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

        private Geometry MakeGeometry(int gw, int gh)
        {
            if (gw % MergeSize != 0 || gh % MergeSize != 0)
                throw new ArgumentException($"a {gw}x{gh} patch grid does not split into {MergeSize}x{MergeSize} blocks");
            int n = gw * gh;
            var raster = new int[n];
            var columns = new int[n + 1];
            var rows = new int[n + 1];
            for (int i = 0; i < n; i++)
            {
                raster[i] = i;
                columns[i + 1] = i % gw + 1;   // the CLS row stays at 0; the patches are 1-indexed (llama.cpp's set_input)
                rows[i + 1] = i / gw + 1;
            }
            int bw = gw / MergeSize, bh = gh / MergeSize;
            var gather = new int[n];
            int at = 0;
            for (int by = 0; by < bh; by++)
                for (int bx = 0; bx < bw; bx++)
                    for (int dy = 0; dy < MergeSize; dy++)
                        for (int dx = 0; dx < MergeSize; dx++)
                            gather[at++] = 1 + (by * MergeSize + dy) * gw + bx * MergeSize + dx;
            return new Geometry
            {
                GridW = gw,
                GridH = gh,
                Patches = n,
                Tokens = n / (MergeSize * MergeSize),
                Raster = raster,
                Columns = columns,
                Rows = rows,
                MergeGather = gather,
                PositionRows = ResamplePositionTable(_positionTable, GridSide, EmbeddingLength, gw, gh),
            };
        }

        /// <summary>
        /// The learned [side * side, width] position table (row py * side + px) bilinearly resampled to a
        /// <paramref name="gridW"/> x <paramref name="gridH"/> patch grid, [gridW * gridH, width] in raster order: ggml's
        /// <c>GGML_SCALE_MODE_BILINEAR</c> without flags (llama.cpp's <c>resize_position_embeddings</c>), source coordinate
        /// (i + 0.5) * side / grid - 0.5, the two neighbours clamped to the table, the weight clamped to [0, 1]. The table
        /// itself on a side x side grid.
        /// </summary>
        internal static float[] ResamplePositionTable(float[] table, int side, int width, int gridW, int gridH)
        {
            var result = new float[(long)gridW * gridH * width];
            if (gridW == side && gridH == side)
            {
                Array.Copy(table, result, result.LongLength);
                return result;
            }
            float sfx = (float)gridW / side, sfy = (float)gridH / side;
            for (int y = 0; y < gridH; y++)
            {
                float sy = (y + 0.5f) / sfy - 0.5f;
                int y0 = (int)MathF.Floor(sy), y1 = y0 + 1;
                y0 = Math.Clamp(y0, 0, side - 1);
                y1 = Math.Clamp(y1, 0, side - 1);
                float dy = Math.Clamp(sy - y0, 0f, 1f);
                for (int x = 0; x < gridW; x++)
                {
                    float sx = (x + 0.5f) / sfx - 0.5f;
                    int x0 = (int)MathF.Floor(sx), x1 = x0 + 1;
                    x0 = Math.Clamp(x0, 0, side - 1);
                    x1 = Math.Clamp(x1, 0, side - 1);
                    float dx = Math.Clamp(sx - x0, 0f, 1f);
                    float wa = (1 - dx) * (1 - dy), wb = dx * (1 - dy), wc = (1 - dx) * dy, wd = dx * dy;
                    long a = ((long)y0 * side + x0) * width, b = ((long)y0 * side + x1) * width;
                    long c = ((long)y1 * side + x0) * width, d = ((long)y1 * side + x1) * width;
                    long dst = ((long)y * gridW + x) * width;
                    for (int e = 0; e < width; e++)
                        result[dst + e] = table[a + e] * wa + table[b + e] * wb + table[c + e] * wc + table[d + e] * wd;
                }
            }
            return result;
        }

        // ================================================================ the network

        /// <summary>Layers [<paramref name="firstLayer"/>, <paramref name="lastLayer"/>) over [width, patches + 1] activations
        /// (the CLS row first): from the patch rows [3 * patch * patch, patches] when <paramref name="stem"/> (the patch product,
        /// the position rows, the CLS row and pre_ln first), with the merge and the adapter after them when
        /// <paramref name="head"/> ([<see cref="ProjectionDim"/>, tokens]).</summary>
        internal NetValue EmitTower(NetworkBuilder b, NetValue input, Geometry geo, int firstLayer, int lastLayer, bool stem, bool head)
        {
            int c = EmbeddingLength, n = geo.Patches, rowsAll = n + 1;
            float eps = NormEps;
            NetValue x = input;
            if (stem)
            {
                x = b.MatMul(b.Weight(PatchKernel, 3L * PatchSize * PatchSize, c), input);
                x = b.Add(x, b.Input(geo.PositionRows, c, n));
                NetValue cls = b.Reshape(b.Add(b.Vector(ClassEmbedding, c), b.Vector(ClassPosition, c)), c, 1);
                x = b.Concat(cls, x, 1);
                x = b.LayerNorm(x, "v.pre_ln.weight", "v.pre_ln.bias", eps);
            }
            NetValue columns = default, rows = default;
            for (int l = firstLayer; l < lastLayer; l++)
            {
                string p = $"v.blk.{l}.";
                NetValue h = b.LayerNorm(x, p + "ln1.weight", p + "ln1.bias", eps);
                NetValue q = b.Reshape(b.Linear(h, p + "attn_q.weight", p + "attn_q.bias"), HeadDim, HeadCount, rowsAll);
                NetValue k = b.Reshape(b.Linear(h, p + "attn_k.weight", p + "attn_k.bias"), HeadDim, HeadCount, rowsAll);
                NetValue v = b.Reshape(b.Linear(h, p + "attn_v.weight", p + "attn_v.bias"), HeadDim, HeadCount, rowsAll);
                if (!columns.Valid)
                {
                    columns = b.InputI32(geo.Columns);
                    rows = b.InputI32(geo.Rows);
                }
                q = Rotate(b, q, columns, rows);
                k = Rotate(b, k, columns, rows);
                NetValue attended = Attend(b, q, k, v, rowsAll);
                NetValue o = b.Linear(attended, p + "attn_out.weight", p + "attn_out.bias");
                x = b.Add(x, b.Mul(o, b.Vector(p + "ls1.weight", c)));
                h = b.LayerNorm(x, p + "ln2.weight", p + "ln2.bias", eps);
                NetValue f = b.GeluMlp(h, p + "ffn_up.weight", p + "ffn_up.bias", p + "ffn_down.weight", p + "ffn_down.bias");
                x = b.Add(x, b.Mul(f, b.Vector(p + "ls2.weight", c)));
            }
            if (!head) return x;
            // The CLS row out and each 2 x 2 block's four patch rows side by side in one gather: [c, 4 * tokens] read as
            // [4c, tokens] is patch-outer, out[s * c + ch].
            int group = MergeSize * MergeSize;
            NetValue merged = b.Reshape(b.GetRows(x, b.InputI32(geo.MergeGather)), (long)c * group, geo.Tokens);
            // The gathered rows are the residual stream (the tower has no post-norm): b.UnnormalizedLinear.
            NetValue a = b.GeluErf(b.UnnormalizedLinear(merged, "mm.1.weight", Weights.Contains("mm.1.bias") ? "mm.1.bias" : null));
            return b.Linear(a, "mm.2.weight", Weights.Contains("mm.2.bias") ? "mm.2.bias" : null);
        }

        /// <summary>
        /// The 2-D rotary over <paramref name="x"/> [d, heads, n] (llama.cpp's build_rope_2d without interleave_freq): ggml NORM
        /// (adjacent pairs) over d / 2 dims, the first half of each head at <paramref name="columns"/>, the second at
        /// <paramref name="rows"/>, both halves with the frequencies of a d / 2-dim rotary; each half a strided view of the
        /// heads, the two concatenated (as <see cref="MuseGlimmerVisionTower"/>).
        /// </summary>
        private NetValue Rotate(NetworkBuilder b, NetValue x, NetValue columns, NetValue rows)
        {
            int half = HeadDim / 2;
            long d = x.Ne0, heads = x.Ne1, n = x.Ne2;
            NetValue first = b.View(x, new[] { (long)half, heads, n }, new[] { d * 4, d * heads * 4 }, 0);
            NetValue second = b.View(x, new[] { (long)half, heads, n }, new[] { d * 4, d * heads * 4 }, half * 4L);
            if (_packsRotaryViews)
            {
                first = b.Cont(first);
                second = b.Cont(second);
            }
            return b.Concat(RopeNorm(b, first, columns, half), RopeNorm(b, second, rows, half), 0);
        }

        /// <summary>GraphOp.RopeExt in ggml's NORM mode (adjacent pairs) over the <paramref name="dims"/> values of each head of
        /// <paramref name="x"/> at <paramref name="positions"/>.</summary>
        private NetValue RopeNorm(NetworkBuilder b, NetValue x, NetValue positions, int dims)
            => b.Op(GraphOp.RopeExt, new[] { x, positions }, new[] { x.Ne0, x.Ne1, x.Ne2 }, new long[] { dims, 0, 0 },
                new[] { RopeTheta, 1f, 0f, 1f, 32f, 1f });

        /// <summary>Attention of all <paramref name="length"/> rows over themselves: [d * heads, length], in query pieces on the
        /// executors that hold every score at once.</summary>
        private NetValue Attend(NetworkBuilder b, NetValue q, NetValue k, NetValue v, int length)
        {
            float scale = 1f / MathF.Sqrt(HeadDim);
            int chunk = QueryChunk(length);
            if (chunk >= length) return b.Attention(q, k, v, scale);
            var pieces = new List<NetValue>();
            for (int at = 0; at < length; at += chunk)
                pieces.Add(b.Attention(b.Slice(q, 2, at, Math.Min(chunk, length - at)), k, v, scale));
            while (pieces.Count > 1)
            {
                var next = new List<NetValue>((pieces.Count + 1) / 2);
                for (int i = 0; i < pieces.Count; i += 2)
                    next.Add(i + 1 < pieces.Count ? b.Concat(pieces[i], pieces[i + 1], 1) : pieces[i]);
                pieces = next;
            }
            return pieces[0];
        }

        /// <summary>The device memory the compute of the largest image takes beyond the weights (an image of
        /// <see cref="MaxTokens"/> merged tokens), which <see cref="_reservation"/> keeps claimed.</summary>
        internal long ReservedComputeBytes { get; }

        /// <summary>The bytes the tower claims on its device now (0 where it claims none).</summary>
        internal long ReservedBytes => _disposed ? 0 : _reservation?.Bytes ?? 0;

        /// <summary>The device memory an image of <paramref name="rows"/> rows takes to encode beyond the weights, with the
        /// Muse-Glimmer tower's factors (the same layer shapes: per row, a layer's activations at their widest times what the
        /// executor keeps live, and the score budget of one piece where the attention holds its scores).</summary>
        internal long ComputeBytes(long rows)
        {
            long perRow = ((long)FeedForwardLength + EmbeddingLength) * sizeof(float);
            if (_materializesAttention) return rows * perRow * 11 / 2 + AttentionScoreBudget;
            return _metal ? rows * perRow * 7 / 4 : rows * perRow * 5 / 2;
        }

        private DeviceReservation ReserveDevice(IAllocator allocator, BackendType backend, long bytes)
        {
            DeviceReservation reservation = backend switch
            {
                BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.GgmlMetal
                    => GpuMemoryBudget.Reserve(backend, GpuMemoryBudget.GgmlDevice, "inkling2v vision tower", bytes),
                BackendType.Cuda when allocator is TensorSharp.Cuda.CudaAllocator cuda => GpuMemoryBudget.Reserve(backend, cuda.DeviceId,
                    "inkling2v vision tower", bytes),
                _ => null,
            };
            if (reservation != null)
                Console.WriteLine($"inkling2v vision tower: {bytes / 1048576.0:F0} MiB reserved on {backend} device {reservation.Device} " +
                    $"({(Weights.QuantizedBytes + Weights.DenseBytes) / 1048576.0:F0} MiB of weights until the first image, " +
                    $"{ReservedComputeBytes / 1048576.0:F0} MiB for a {MaxTokens}-token image's compute)");
            return reservation;
        }

        private int QueryChunk(int n)
        {
            if (AttentionChunkRows > 0) return AttentionChunkRows;
            if (!_materializesAttention) return n;
            long perRow = (long)HeadCount * n * sizeof(float);
            long rows = AttentionScoreBudget / perRow / 64 * 64;
            return rows >= n ? n : (int)Math.Max(64, rows);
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
