// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using TensorSharp.Models.Lfm3;
using TensorSharp.Models.Whisper;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// Sophon-Realtime's ear: the Qwen3-ASR audio encoder and the SwiGLU projector that turn 16 kHz speech into input rows of
    /// the thinker, one row per 160 ms (each takes the place of one <c>&lt;|audio|&gt;</c>), as network programs on the
    /// executor of the model's allocator. The model hears the sound itself; nothing is transcribed.
    /// <list type="bullet">
    /// <item>Front end (<see cref="Features"/>): the clip zero-padded to whole rows of 2560 samples, Whisper's log-mel (128
    /// Slaney bins, 400-point frames every 10 ms, centred, floored 8 decades under the clip's peak).</item>
    /// <item>Encoder over windows of 100 frames (1 s), each convolved by itself: three Conv2d(k3, s2, p1) + exact GELU over
    /// (time, mel) to 13 columns of 480 x 16, projected to 896 (channel-major) plus a sinusoidal table; the columns a
    /// partly filled last window really covers go on; 18 pre-norm layers (LayerNorm, biased projections, exact GELU MLP)
    /// whose attention sees only its own block of 104 columns (8 s); LayerNorm.</item>
    /// <item>Projector: two columns a row (zero-padded to an even count) -> RMSNorm -> Linear 4096 -> a * silu(b) ->
    /// RMSNorm -> Linear to the thinker's width.</item>
    /// </list>
    /// A clip past 30 s is encoded in pieces of 3000 frames whose rows follow each other. Encodes are serialized (one graph,
    /// its programs cached by the clip's length); the caller holds the model's GPU lock, and may yield it between pieces.
    /// </summary>
    public sealed class SophonEar : IDisposable
    {
        public const int SampleRate = 16000;

        /// <summary>Samples of a row (160 ms).</summary>
        public const int SamplesPerRow = 2560;

        /// <summary>Frames of an encoder window (1 s): <c>n_window * 2</c>.</summary>
        public const int WindowFrames = 100;

        /// <summary>Columns a full window leaves after the three stride-2 convs.</summary>
        public const int WindowColumns = 13;

        /// <summary>Frames of one piece of a long clip.</summary>
        public const int PieceFrames = 3000;

        private const int MelBins = 128, Hop = 160, MinSamples = 320, Stack = 2;
        private const float LayerNormEps = 1e-5f, RmsNormEps = 1e-6f;

        private static readonly WhisperFeatures s_features = new(SlaneyFilters(), MelBins, Lfm3AudioPreprocessor.FftSize, Hop);

        private readonly NetworkWeights _weights;
        private readonly NetworkGraph _graph;
        private readonly object _sync = new();
        private readonly float[] _positions;
        private readonly int _blockColumns;
        private readonly int _accumulation, _operands;
        private bool _disposed;

        private SophonEar(NetworkWeights weights, BackendType backend, IGraphExecutor executor, int width, int layers, int heads, int outputWidth, int blockWindows)
        {
            _weights = weights;
            Width = width;
            LayerCount = layers;
            Heads = heads;
            OutputWidth = outputWidth;
            _blockColumns = WindowColumns * blockWindows;
            _positions = Sinusoids(WindowColumns, width);
            // A conversation asks about the same clip several times while it grows, a row (160 ms) at a time.
            _graph = new NetworkGraph(weights, executor, "sophon ear") { MaxCachedPlans = 12 };
            // Each backend's precision (WeightPrecision has the weights'), as the vision towers have it. Relative L2 of the rows of
            // six clips (1 to 31 s) from the published encoder's in F32, and the median encode of the first (2 s), on an A40,
            // against the backend's own products and attention over the file's BF16:
            //  - ggml_cuda: F16 operands accumulated in F32 and TensorSharp's tensor-core attention, 0.7-1.7e-3 in 6.5 ms
            //    (4.2-13.7e-3 in 7.1).
            //  - direct CUDA: its tensor-core attention, 0.6-1.4e-3 in 10.3 ms (up to 6.1e-3 in 10.8); F32 weights gave 2e-6 in 11.9.
            //  - ggml_vulkan: the attention as F32 products around the softmax, 0.7-1.0e-3 in 14.4 ms (4.0-6.5e-3 in 15.6).
            switch (backend)
            {
                case BackendType.GgmlCuda:
                    _accumulation = NetworkBuilder.PrecisionF32Value;
                    _operands = NetworkBuilder.PrecisionF16Value;
                    _graph.AttentionPrecision = GraphAttentionPrecision.TensorCores;
                    _graph.AttentionHalfKv = false;
                    break;
                case BackendType.Cuda:
                    _graph.AttentionPrecision = GraphAttentionPrecision.TensorCores;
                    break;
                case BackendType.GgmlVulkan:
                    _graph.AttentionByProducts = true;
                    _graph.AttentionHalfKv = false;
                    break;
                case BackendType.GgmlCpu:
                    _graph.AttentionHalfKv = false;
                    break;
            }
        }

        /// <summary>How the BF16 file's product weights are held: as they are on ggml_metal and the managed CPU executor (0.6-1.2e-3 and
        /// 3e-6 from the encoder in F32, on an M5 Pro); F16 on the CUDA backends and on MLX, whose BF16 products round the
        /// activations to BF16 (MLX 1.4-4.2e-3 in 20 ms where BF16 gave 3.2-5.1e-3 in 25); F32 on ggml-vulkan and on ggml-cpu,
        /// whose x64 kernels round them too (on ARM64 2e-6 in 99 ms, 3-7e-4 in 90 as BF16).</summary>
        private static void WeightPrecision(NetworkWeights weights, BackendType backend)
        {
            weights.BFloat16ProductsAsF16 = backend is BackendType.GgmlCuda or BackendType.Cuda or BackendType.Mlx;
            weights.FloatProductsAsF32 = backend is BackendType.GgmlCpu or BackendType.GgmlVulkan;
        }

        public int Width { get; }

        public int LayerCount { get; }

        public int Heads { get; }

        /// <summary>The thinker's hidden size.</summary>
        public int OutputWidth { get; }

        public NetworkGraph Graph => _graph;

        public NetworkWeights Weights => _weights;

        // ================================================================ loading

        /// <summary>Whether <paramref name="file"/> holds this ear's tensors.</summary>
        public static bool IsIn(GgufFile file)
        {
            ArgumentNullException.ThrowIfNull(file);
            return file.Tensors.ContainsKey("audio_tower.conv2d1.weight") && file.Tensors.ContainsKey("multi_modal_projector.linear_2.weight");
        }

        /// <summary>The ear of <paramref name="file"/> (<c>audio_tower.*</c> and <c>multi_modal_projector.*</c>), its programs on
        /// <paramref name="allocator"/>'s executor (or <paramref name="executor"/>, a reference one in a test).</summary>
        internal static SophonEar Load(GgufFile file, IAllocator allocator, BackendType backend, IGraphExecutor executor = null)
        {
            ArgumentNullException.ThrowIfNull(file);
            ArgumentNullException.ThrowIfNull(allocator);
            var weights = new NetworkWeights(allocator, backend);
            WeightPrecision(weights, backend);
            try
            {
                weights.LoadGguf(file, n => n.StartsWith("audio_tower.", StringComparison.Ordinal) || n.StartsWith("multi_modal_projector.", StringComparison.Ordinal));
                int layers = 0;
                while (weights.Contains($"audio_tower.layers.{layers}.fc1.weight")) layers++;
                NetworkWeight project = weights.Get("audio_tower.conv_out.weight"), conv = weights.Get("audio_tower.conv2d1.weight");
                int width = checked((int)project.Rows), channels = (int)conv.Ne[3];
                if (layers == 0 || conv.Ne[0] != 3 || conv.Ne[1] != 3 || conv.Ne[2] != 1 || project.RowWidth != channels * (MelBins / 8))
                    throw new System.IO.InvalidDataException(
                        $"Sophon-Realtime's ear: {layers} layers, a first conv [{string.Join(", ", conv.Ne)}] and a projection of {project.RowWidth} features");
                // The config's head count (14 of 64) and attention block (n_window_infer 800 frames: 8 windows); neither is in
                // the tensors, and every published checkpoint has these.
                int heads = (int)file.GetUint32("sophon.ear.attention.head_count", (uint)(width / 64));
                int block = (int)file.GetUint32("sophon.ear.block_windows", 8);
                if (width % heads != 0 || block < 1)
                    throw new System.IO.InvalidDataException($"Sophon-Realtime's ear: {heads} heads of {width}, blocks of {block} windows");
                NetworkWeight output = weights.Get("multi_modal_projector.linear_2.weight");
                if (weights.Get("multi_modal_projector.ln_pre.weight").Elements != (long)width * Stack)
                    throw new System.IO.InvalidDataException("Sophon-Realtime's ear: the projector does not stack two encoder columns");
                return new SophonEar(weights, backend, executor, width, layers, heads, checked((int)output.Rows), block);
            }
            catch
            {
                weights.Dispose();
                throw;
            }
        }

        // ================================================================ features

        /// <summary>Rows (<c>&lt;|audio|&gt;</c> tokens) a clip of <paramref name="samples"/> takes.</summary>
        public static int RowsOf(int samples)
        {
            int rows = 0;
            for (int left = PaddedSamples(samples) / Hop; left > 0; left -= PieceFrames)
                rows += RowsOfFrames(Math.Min(left, PieceFrames));
            return rows;
        }

        internal static int PaddedSamples(int samples)
            => checked((Math.Max(samples, MinSamples) + SamplesPerRow - 1) / SamplesPerRow * SamplesPerRow);

        /// <summary>Encoder columns of <paramref name="frames"/> valid frames.</summary>
        internal static int ColumnsOf(int frames)
        {
            int rest = frames % WindowFrames;
            for (int i = 0; i < 3 && rest > 0; i++) rest = (rest - 1) / 2 + 1;
            return frames / WindowFrames * WindowColumns + rest;
        }

        private static int RowsOfFrames(int frames) => (ColumnsOf(frames) + Stack - 1) / Stack;

        /// <summary>The clip's log-mel features [128 mels][frames], mel-major (zero-padded to whole rows first).</summary>
        public static float[] Features(ReadOnlySpan<float> samples, out int frames)
        {
            var padded = new float[PaddedSamples(samples.Length)];
            samples.CopyTo(padded);
            return s_features.Compute(padded, out frames);
        }

        private static float[] SlaneyFilters()
        {
            int bins = Lfm3AudioPreprocessor.FftSize / 2 + 1;
            var filters = new float[MelBins * bins];
            for (int m = 0; m < MelBins; m++)
                for (int k = 0; k < bins; k++)
                    filters[m * bins + k] = Lfm3AudioPreprocessor.FilterWeight(m, k);
            return filters;
        }

        /// <summary>The encoder's position table [columns][width]: sines then cosines over geometric periods up to 10000.</summary>
        private static float[] Sinusoids(int columns, int width)
        {
            int half = width / 2;
            double step = Math.Log(10000) / (half - 1);
            var table = new float[columns * width];
            for (int t = 0; t < columns; t++)
            {
                for (int i = 0; i < half; i++)
                {
                    double angle = t * Math.Exp(-step * i);
                    table[t * width + i] = (float)Math.Sin(angle);
                    table[t * width + half + i] = (float)Math.Cos(angle);
                }
            }
            return table;
        }

        // ================================================================ encoding

        /// <summary>The thinker's rows of a 16 kHz mono clip, [<see cref="RowsOf"/>][<see cref="OutputWidth"/>].
        /// <paramref name="betweenPieces"/> runs between the 30 s pieces of a long clip (the model's GPU-lock yield).</summary>
        public float[] Encode(ReadOnlySpan<float> samples, Action betweenPieces = null)
        {
            float[] features = Features(samples, out int frames);
            return EncodeFeatures(features, frames, betweenPieces);
        }

        /// <summary>The rows of a clip's features (<see cref="Features"/>).</summary>
        public float[] EncodeFeatures(float[] features, int frames, Action betweenPieces = null)
        {
            ArgumentNullException.ThrowIfNull(features);
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (frames < 1 || features.LongLength != (long)frames * MelBins)
                throw new ArgumentException($"{features.LongLength} feature values for {frames} frames of {MelBins} mels");
            int total = 0;
            for (int first = 0; first < frames; first += PieceFrames)
                total += RowsOfFrames(Math.Min(PieceFrames, frames - first));
            var rows = new float[(long)total * OutputWidth];
            long at = 0;
            for (int first = 0; first < frames; first += PieceFrames)
            {
                if (first > 0) betweenPieces?.Invoke();
                int count = Math.Min(PieceFrames, frames - first);
                float[] windows = Windows(features, frames, first, count, out int windowCount);
                int columns = ColumnsOf(count);
                lock (_sync)
                {
                    // The program's next run, another clip's, rewrites its output.
                    float[] piece = _graph.Run(b => b.Output(Emit(b, windows, windowCount, columns)))[0];
                    Array.Copy(piece, 0, rows, at, piece.LongLength);
                    at += piece.LongLength;
                }
            }
            return rows;
        }

        /// <summary>Encode a second of silence, so that the first thing a user says does not wait for the weights' upload and the
        /// backend's kernels. Nothing on the CPU backends, which have neither.</summary>
        internal void WarmUp()
        {
            if (_weights.Backend is not (BackendType.Cpu or BackendType.GgmlCpu)) Encode(new float[SampleRate]);
        }

        /// <summary>A tensor [rows, <see cref="OutputWidth"/>] of <paramref name="rows"/> on the ear's allocator.</summary>
        internal Tensor ToTensor(float[] rows)
        {
            var t = new Tensor(_weights.Allocator, DType.Float32, rows.LongLength / OutputWidth, OutputWidth);
            t.SetElementsAsFloat(rows);
            return t;
        }

        /// <summary>Frames [<paramref name="first"/>, + <paramref name="count"/>) cut into windows, [windows][128 mels][100 frames],
        /// zeros past the piece's end.</summary>
        private static float[] Windows(float[] features, int frames, int first, int count, out int windows)
        {
            windows = (count + WindowFrames - 1) / WindowFrames;
            var cut = new float[(long)windows * MelBins * WindowFrames];
            for (int w = 0; w < windows; w++)
            {
                int start = first + w * WindowFrames, length = Math.Min(WindowFrames, first + count - start);
                for (int m = 0; m < MelBins; m++)
                    Array.Copy(features, (long)m * frames + start, cut, ((long)w * MelBins + m) * WindowFrames, length);
            }
            return cut;
        }

        /// <summary>A linear layer at the backend's precision.</summary>
        private NetValue Linear(NetworkBuilder b, NetValue x, string weight, string bias = null)
        {
            if (_operands == 0) return b.Linear(x, weight, bias);
            NetValue w = b.Weight(weight), y = b.Scale(b.MatMul(w, x, _accumulation, _operands), b.WeightScale(weight));
            return bias == null ? y : b.Add(y, b.Vector(bias, w.Ne1));
        }

        private NetValue Emit(NetworkBuilder b, float[] windows, int windowCount, int columns)
        {
            const string tower = "audio_tower.";
            NetValue x = b.Input(windows, 1, WindowFrames, MelBins, windowCount);           // [1, time, mel, windows]
            for (int c = 1; c <= 3; c++)
                x = b.GeluErf(b.Conv2d(x, $"{tower}conv2d{c}.weight", $"{tower}conv2d{c}.bias", 2, 2, 1, 1));
            // Features channel-major (c * 16 + mel), as the encoder's flatten of (channel, mel).
            long flat = x.Ne0 * x.Ne2;
            x = Linear(b, b.Reshape(b.Permute(x, 1, 2, 0, 3), flat, WindowColumns * (long)windowCount), tower + "conv_out.weight");
            x = b.Add(b.Reshape(x, Width, WindowColumns, windowCount), b.Input(_positions, Width, WindowColumns));
            // Only the last window can be partly filled, so the columns that count come first.
            x = b.Rows(b.Reshape(x, Width, WindowColumns * (long)windowCount), 0, columns);
            int headDim = Width / Heads;
            float scale = 1f / MathF.Sqrt(headDim);
            for (int l = 0; l < LayerCount; l++)
            {
                string p = $"{tower}layers.{l}.";
                NetValue h = b.LayerNorm(x, p + "self_attn_layer_norm.weight", p + "self_attn_layer_norm.bias", LayerNormEps);
                NetValue q = b.Reshape(Linear(b, h, p + "self_attn.q_proj.weight", p + "self_attn.q_proj.bias"), headDim, Heads, columns);
                NetValue k = b.Reshape(Linear(b, h, p + "self_attn.k_proj.weight", p + "self_attn.k_proj.bias"), headDim, Heads, columns);
                NetValue v = b.Reshape(Linear(b, h, p + "self_attn.v_proj.weight", p + "self_attn.v_proj.bias"), headDim, Heads, columns);
                NetValue attended = default;
                for (int first = 0; first < columns; first += _blockColumns)
                {
                    int count = Math.Min(_blockColumns, columns - first);
                    NetValue block = b.Attention(b.Slice(q, 2, first, count), b.Slice(k, 2, first, count), b.Slice(v, 2, first, count), scale);
                    attended = attended.Valid ? b.Concat(attended, block, 1) : block;
                }
                x = b.Add(x, Linear(b, attended, p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias"));
                h = b.LayerNorm(x, p + "final_layer_norm.weight", p + "final_layer_norm.bias", LayerNormEps);
                x = b.Add(x, Linear(b, b.GeluErf(Linear(b, h, p + "fc1.weight", p + "fc1.bias")), p + "fc2.weight", p + "fc2.bias"));
            }
            x = b.LayerNorm(x, tower + "ln_post.weight", tower + "ln_post.bias", LayerNormEps);

            const string projector = "multi_modal_projector.";
            if (columns % Stack != 0) x = b.Concat(x, b.Zeros(Width, 1), 1);
            x = b.RmsNorm(b.Reshape(x, Width * Stack, (columns + Stack - 1) / Stack), projector + "ln_pre.weight", RmsNormEps);
            x = Linear(b, x, projector + "linear_1.weight");
            long half = x.Ne0 / 2;
            x = b.Mul(b.Columns(x, 0, half), b.Silu(b.Columns(x, half, half)));
            return Linear(b, b.RmsNorm(x, projector + "ln_mid.weight", RmsNormEps), projector + "linear_2.weight");
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _graph.Dispose();
            _weights.Dispose();
        }
    }
}
