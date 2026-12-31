// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;

using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// The decoder of Sophon-Realtime's speech codec (Qwen3-TTS-Tokenizer-12Hz): frames of 16 codes, 80 ms each, to 24 kHz PCM.
    /// A call's frames run as one graph program on the weights' executor:
    /// <list type="number">
    /// <item>The residual quantizer: the first code's entry and the sum of the other 15 (gathered on the host), each through its
    /// own projection; a causal conv to 1024 channels.</item>
    /// <item>8 pre-norm transformer layers of width 512 (NeoX rotary, a window of 72 frames, layer scales, SwiGLU).</item>
    /// <item>Two upsamplings by 2, each a transposed conv and a ConvNeXt block (12.5 to 50 Hz).</item>
    /// <item>The waveform decoder: four blocks of SnakeBeta, a transposed conv (x 8, 5, 4, 3) and three dilated residual units
    /// while the channels halve from 1536 to 96, then one channel.</item>
    /// </list>
    /// <para>
    /// Everything is causal, so a stream (<see cref="Rent"/>) carries the tail of every convolution's input and of every attention
    /// layer's keys and values, and frames decoded as they are made give the samples of decoding the whole reply at once. The
    /// project's own server decodes windows of 25 frames of context again for every chunk; this decodes each frame once.
    /// </para>
    /// <para>
    /// Maps are rows of channels throughout ([C, T]): a convolution is a gather of its taps and one product with the kernel laid
    /// out as a matrix, a transposed one a product whose row holds the samples it makes, which every executor runs with its
    /// fastest kernels.
    /// </para>
    /// </summary>
    internal sealed class SophonCodecDecoder : IDisposable
    {
        public const int SampleRate = 24000;

        /// <summary>Samples of a frame (80 ms).</summary>
        public const int SamplesPerFrame = 1920;

        /// <summary>Codes of a frame.</summary>
        public const int Codebooks = 16;

        /// <summary>Entries of a codebook.</summary>
        public const int CodebookSize = 2048;

        private const string Prefix = "decoder.";

        // The published config's values that no tensor states.
        internal const int HeadDim = 64, Window = 72;
        internal const float RmsNormEps = 1e-5f, LayerNormEps = 1e-6f, RopeTheta = 10000f;
        internal static readonly int[] Dilations = { 1, 3, 9 };

        private readonly float[] _entries;
        private readonly Stack<SophonCodecStream> _idle = new();
        private readonly IGraphExecutor _executor;
        private bool _disposed;

        private SophonCodecDecoder(NetworkWeights weights, IGraphExecutor executor, float[] entries, int entryWidth, int layers, int heads,
            int upsamplings, int[] rates)
        {
            Weights = weights;
            _executor = executor;
            _entries = entries;
            EntryWidth = entryWidth;
            Layers = layers;
            Heads = heads;
            Upsamplings = upsamplings;
            Rates = rates;
        }

        internal NetworkWeights Weights { get; }

        internal int EntryWidth { get; }

        internal int Layers { get; }

        internal int Heads { get; }

        internal int Upsamplings { get; }

        /// <summary>The waveform blocks' upsampling factors.</summary>
        internal int[] Rates { get; }

        // ================================================================ loading

        /// <summary>The decoder of <paramref name="file"/> (<see cref="SophonCompanion.OpenCodec"/>), its programs on
        /// <paramref name="allocator"/>'s executor (or <paramref name="executor"/>, a reference one in a test).</summary>
        /// <param name="asF16">Hold the kernels and matrices as F16.</param>
        internal static SophonCodecDecoder Load(GgufFile file, IAllocator allocator, BackendType backend, bool asF16, IGraphExecutor executor = null)
        {
            ArgumentNullException.ThrowIfNull(file);
            ArgumentNullException.ThrowIfNull(allocator);
            var weights = new NetworkWeights(allocator, backend);
            try
            {
                return new Loader(file, weights, asF16).Load(executor);
            }
            catch
            {
                weights.Dispose();
                throw;
            }
        }

        /// <summary>A conv's kernel [K, Cin, Cout] as rows of its taps, [K * Cin, Cout], a tap's channels together.</summary>
        internal static float[] KernelAsMatrix(float[] kernel, long[] ne)
        {
            long taps = ne[0], cin = ne[1], cout = ne[2];
            if (taps == 1) return kernel;
            var laid = new float[kernel.LongLength];
            Parallel.For(0L, cout, o =>
            {
                for (long i = 0; i < cin; i++)
                    for (long k = 0; k < taps; k++)
                        laid[(o * taps + k) * cin + i] = kernel[(o * cin + i) * taps + k];
            });
            return laid;
        }

        private sealed class Loader
        {
            private readonly GgufFile _file;
            private readonly NetworkWeights _weights;
            private readonly bool _asF16;

            public Loader(GgufFile file, NetworkWeights weights, bool asF16)
            {
                _file = file;
                _weights = weights;
                _asF16 = asF16;
            }

            public SophonCodecDecoder Load(IGraphExecutor executor)
            {
                float[] entries = Entries(out int entryWidth);
                Conv("pre_conv.conv");
                int layers = 0;
                Linear("pre_transformer.input_proj", true);
                for (; Has($"pre_transformer.layers.{layers}.self_attn.q_proj.weight"); layers++)
                {
                    string p = $"pre_transformer.layers.{layers}.";
                    Vector(p + "input_layernorm.weight");
                    Vector(p + "post_attention_layernorm.weight");
                    Vector(p + "self_attn_layer_scale.scale");
                    Vector(p + "mlp_layer_scale.scale");
                    foreach (string m in new[] { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" })
                        Linear(p + m, false);
                }
                Vector("pre_transformer.norm.weight");
                Linear("pre_transformer.output_proj", true);

                int upsamplings = 0, samples = 1;
                for (; Has($"upsample.{upsamplings}.0.conv.weight"); upsamplings++)
                {
                    string p = $"upsample.{upsamplings}.";
                    int kernel = TransposedConv(p + "0.conv", overlaps: false);
                    samples *= kernel;
                    Depthwise(p + "1.dwconv.conv");
                    Vector(p + "1.norm.weight");
                    Vector(p + "1.norm.bias");
                    Linear(p + "1.pwconv1", true);
                    Linear(p + "1.pwconv2", true);
                    Vector(p + "1.gamma");
                }

                Conv("decoder.0.conv");
                var rates = new List<int>();
                for (; Has($"decoder.{rates.Count + 1}.block.1.conv.weight");)
                {
                    string p = $"decoder.{rates.Count + 1}.block.";
                    Snake(p + "0");
                    int rate = TransposedConv(p + "1.conv", overlaps: true);
                    for (int u = 0; u < Dilations.Length; u++)
                    {
                        string unit = $"{p}{u + 2}.";
                        Snake(unit + "act1");
                        Conv(unit + "conv1.conv");
                        Snake(unit + "act2");
                        Conv(unit + "conv2.conv");
                    }
                    rates.Add(rate);
                    samples *= rate;
                }
                Snake($"decoder.{rates.Count + 1}");
                Conv($"decoder.{rates.Count + 2}.conv");
                int heads = layers == 0 ? 0 : checked((int)(_weights.Get(Prefix + "pre_transformer.layers.0.self_attn.q_proj.weight").Rows / HeadDim));
                if (layers == 0 || heads == 0 || samples != SamplesPerFrame)
                    throw new InvalidDataException($"Sophon-Realtime's codec: {layers} layers of {heads} heads, {samples} samples a frame (expected {SamplesPerFrame})");
                return new SophonCodecDecoder(_weights, executor, entries, entryWidth, layers, heads, upsamplings, rates.ToArray());
            }

            private bool Has(string name) => _file.Tensors.ContainsKey(Prefix + name);

            /// <summary>Tensor <paramref name="name"/>'s values, and its extents innermost first.</summary>
            private float[] Read(string name, out long[] ne) => SophonCompanion.ReadValues(_file, Prefix + name, out ne);

            /// <summary>The codebooks' entries, [16][2048][width]: a cluster's sum over its usage.</summary>
            private float[] Entries(out int width)
            {
                float[] entries = null;
                int entryWidth = 0;
                for (int c = 0; c < Codebooks; c++)
                {
                    string p = c == 0 ? "quantizer.rvq_first.vq.layers.0._codebook." : $"quantizer.rvq_rest.vq.layers.{c - 1}._codebook.";
                    float[] sums = Read(p + "embedding_sum", out long[] ne), usage = Read(p + "cluster_usage", out _);
                    if (entries == null)
                    {
                        entryWidth = checked((int)ne[0]);
                        entries = new float[Codebooks * CodebookSize * entryWidth];
                    }
                    if (ne[0] != entryWidth || ne[1] != CodebookSize || usage.Length != CodebookSize)
                        throw new InvalidDataException($"Sophon-Realtime's codec: codebook {c} holds {ne[1]} entries of {ne[0]}");
                    for (int e = 0; e < CodebookSize; e++)
                    {
                        float by = Math.Max(usage[e], 1e-5f);
                        for (int i = 0; i < entryWidth; i++) entries[(c * CodebookSize + e) * entryWidth + i] = sums[e * entryWidth + i] / by;
                    }
                }
                // Both projections of a frame's two sums as one matrix over the pair.
                float[] first = Read("quantizer.rvq_first.output_proj.weight", out long[] ne1), rest = Read("quantizer.rvq_rest.output_proj.weight", out long[] ne2);
                if (ne1[0] != 1 || ne1[1] != entryWidth || !ne1.AsSpan().SequenceEqual(ne2)) throw new InvalidDataException("Sophon-Realtime's codec: the quantizer's projections");
                long rows = ne1[2];
                var pair = new float[2 * entryWidth * rows];
                for (long r = 0; r < rows; r++)
                {
                    Array.Copy(first, r * entryWidth, pair, 2 * r * entryWidth, entryWidth);
                    Array.Copy(rest, r * entryWidth, pair, (2 * r + 1) * entryWidth, entryWidth);
                }
                Matrix("quantizer.output_proj.weight", pair, 2 * entryWidth, rows);
                width = entryWidth;
                return entries;
            }

            private void Vector(string name) => _weights.AddF32(Prefix + name, Read(name, out _));

            private void Linear(string name, bool bias)
            {
                float[] w = Read(name + ".weight", out long[] ne);
                Matrix(name + ".weight", w, ne[0], ne[1]);
                if (bias) Vector(name + ".bias");
            }

            /// <summary>exp(alpha) and 1 / (exp(beta) + 1e-9), as <see cref="GraphOp.Snake"/> takes them.</summary>
            private void Snake(string name)
            {
                float[] alpha = Read(name + ".alpha", out _), beta = Read(name + ".beta", out _);
                _weights.AddF32(Prefix + name + ".alpha", Array.ConvertAll(alpha, v => (float)Math.Exp(v)));
                _weights.AddF32(Prefix + name + ".beta", Array.ConvertAll(beta, v => (float)(1 / (Math.Exp(v) + 1e-9))));
            }

            private void Conv(string name)
            {
                float[] w = Read(name + ".weight", out long[] ne);
                Matrix(name + ".weight", KernelAsMatrix(w, ne), ne[0] * ne[1], ne[2]);
                Vector(name + ".bias");
            }

            private void Depthwise(string name)
            {
                float[] w = Read(name + ".weight", out long[] ne);
                if (ne[1] != 1) throw new InvalidDataException($"Sophon-Realtime's codec: '{name}' is not depthwise");
                _weights.AddF32(Prefix + name + ".weight", w, ne[0], ne[2]);
                Vector(name + ".bias");
            }

            /// <summary>
            /// A transposed conv's kernel [K, Cout, Cin] as a matrix whose row (j * Cout + c) makes output sample j, channel c of
            /// an input sample's <c>stride</c> outputs: from that input sample, and (<paramref name="overlaps"/>: K = 2 strides,
            /// right-trimmed) from the one before it. Returns the stride.
            /// </summary>
            private int TransposedConv(string name, bool overlaps)
            {
                float[] w = Read(name + ".weight", out long[] ne);
                long taps = ne[0], cout = ne[1], cin = ne[2], stride = overlaps ? taps / 2 : taps, sides = overlaps ? 2 : 1;
                if (taps != stride * sides) throw new InvalidDataException($"Sophon-Realtime's codec: '{name}' has {taps} taps");
                var laid = new float[w.LongLength];
                Parallel.For(0L, stride, j =>
                {
                    for (long c = 0; c < cout; c++)
                        for (long side = 0; side < sides; side++)
                            for (long i = 0; i < cin; i++)
                                laid[((j * cout + c) * sides + side) * cin + i] = w[(i * cout + c) * taps + j + side * stride];
                });
                Matrix(name + ".weight", laid, sides * cin, stride * cout);
                Vector(name + ".bias");
                return checked((int)stride);
            }

            private void Matrix(string name, float[] values, long width, long rows)
            {
                if (_asF16 && width % 32 == 0)
                {
                    var half = new System.Half[values.LongLength];
                    System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(values, half);
                    _weights.AddRaw(Prefix + name, (int)GgmlTensorType.F16, System.Runtime.InteropServices.MemoryMarshal.AsBytes(half.AsSpan()), width, rows);
                    return;
                }
                _weights.AddF32(Prefix + name, values, width, rows);
            }
        }

        // ================================================================ streams

        /// <summary>A stream at its cold start: a new one, or one a finished reply returned (with its compiled programs).</summary>
        public SophonCodecStream Rent()
        {
            lock (_idle)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_idle.TryPop(out SophonCodecStream idle)) return idle;
            }
            return new SophonCodecStream(this, _executor);
        }

        /// <summary>Take <paramref name="stream"/> back when its reply has been spoken or dropped.</summary>
        public void Return(SophonCodecStream stream)
        {
            if (stream == null) return;
            stream.Reset();
            lock (_idle)
            {
                if (!_disposed && _idle.Count < MaxIdleStreams)
                {
                    _idle.Push(stream);
                    return;
                }
            }
            stream.Dispose();
        }

        private const int MaxIdleStreams = 2;

        /// <summary>A frame's quantizer input: the first code's entry, then the sum of the others'. A code outside its codebook
        /// (an end token) reads as no entry.</summary>
        internal void Quantized(ReadOnlySpan<int> frame, Span<float> pair)
        {
            pair.Clear();
            for (int c = 0; c < Codebooks; c++)
            {
                int code = frame[c];
                if ((uint)code >= CodebookSize) continue;
                ReadOnlySpan<float> entry = _entries.AsSpan((c * CodebookSize + code) * EntryWidth, EntryWidth);
                Span<float> into = pair.Slice(c == 0 ? 0 : EntryWidth, EntryWidth);
                System.Numerics.Tensors.TensorPrimitives.Add(into, entry, into);
            }
        }

        public void Dispose()
        {
            lock (_idle)
            {
                if (_disposed) return;
                _disposed = true;
                while (_idle.TryPop(out SophonCodecStream idle)) idle.Dispose();
            }
            Weights.Dispose();
        }
    }

    /// <summary>One reply's codec state: <see cref="Decode"/> takes its frames in order and appends their samples.</summary>
    internal sealed class SophonCodecStream : IDisposable
    {
        private const string Prefix = "decoder.";

        private readonly SophonCodecDecoder _c;
        private readonly NetworkGraph _graph;
        private readonly Dictionary<string, Tensor> _states = new(StringComparer.Ordinal);
        private readonly Dictionary<(int Taps, int Dilation, long Rows), int[]> _taps = new();
        private bool _cold = true, _disposed;

        internal SophonCodecStream(SophonCodecDecoder decoder, IGraphExecutor executor)
        {
            _c = decoder;
            _graph = new NetworkGraph(decoder.Weights, executor, "sophon codec")
            {
                AttentionHalfKv = false,
                AttentionByProducts = true,
            };
        }

        /// <summary>Frames decoded since the stream's start.</summary>
        public int Frames { get; private set; }

        public NetworkGraph Graph => _graph;

        /// <summary>Decode whole frames of <paramref name="codes"/> (16 a frame) and append their samples to
        /// <paramref name="output"/>.</summary>
        public void Decode(ReadOnlySpan<int> codes, List<float> output)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ArgumentNullException.ThrowIfNull(output);
            int frames = codes.Length / SophonCodecDecoder.Codebooks, pair = 2 * _c.EntryWidth;
            if (frames == 0 || codes.Length % SophonCodecDecoder.Codebooks != 0) throw new ArgumentException($"whole frames of {SophonCodecDecoder.Codebooks} codes", nameof(codes));
            var quantized = new float[(long)frames * pair];
            for (int f = 0; f < frames; f++)
                _c.Quantized(codes.Slice(f * SophonCodecDecoder.Codebooks, SophonCodecDecoder.Codebooks), quantized.AsSpan(f * pair, pair));
            bool cold = _cold;
            int start = Frames;
            float[] wave = _graph.Run(b => b.Output(Emit(b, quantized, frames, cold, start)))[0];
            _cold = false;
            Frames += frames;
            int at = output.Count;
            System.Runtime.InteropServices.CollectionsMarshal.SetCount(output, at + wave.Length);
            System.Numerics.Tensors.TensorPrimitives.Clamp(wave, -1f, 1f, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(output)[at..]);
        }

        /// <summary>Back to the cold start.</summary>
        public void Reset()
        {
            _cold = true;
            Frames = 0;
        }

        // ================================================================ the program

        /// <summary>Rows [<paramref name="ne"/>] a stage keeps for the stream's next call; zeros at its start.</summary>
        private NetValue Kept(NetworkBuilder b, string name, bool cold, params long[] ne)
        {
            if (cold) return b.Zeros(ne);
            return b.State(StateOf(name, ne));
        }

        private void Keep(NetworkBuilder b, string name, NetValue rows)
            => b.Write(rows, b.State(StateOf(name, rows.Ne2 > 1 ? new[] { rows.Ne0, rows.Ne1, rows.Ne2 } : new[] { rows.Ne0, rows.Ne1 })));

        private Tensor StateOf(string name, long[] ne)
        {
            if (_states.TryGetValue(name, out Tensor t)) return t;
            var sizes = new long[ne.Length];
            for (int i = 0; i < ne.Length; i++) sizes[i] = ne[ne.Length - 1 - i];
            t = new Tensor(_c.Weights.Allocator, DType.Float32, sizes);
            t.SetElementsAsFloat(new float[t.ElementCount()]);
            _states[name] = t;
            return t;
        }

        /// <summary>The row indices of a dilated kernel's taps over <paramref name="rows"/> outputs, oldest tap first.</summary>
        private int[] Taps(int taps, int dilation, long rows)
        {
            if (_taps.TryGetValue((taps, dilation, rows), out int[] ids)) return ids;
            ids = new int[taps * rows];
            for (int t = 0; t < rows; t++)
                for (int k = 0; k < taps; k++) ids[t * taps + k] = t + k * dilation;
            return _taps[(taps, dilation, rows)] = ids;
        }

        private static NetValue Biased(NetworkBuilder b, NetValue x, string name) => b.Linear(x, Prefix + name + ".weight", Prefix + name + ".bias");

        /// <summary>A causal conv of rows of channels: each output's taps gathered into one row, times the kernel.</summary>
        private NetValue Conv(NetworkBuilder b, NetValue x, string name, int dilation, bool cold)
        {
            long channels = x.Ne0, rows = x.Ne1;
            int taps = checked((int)(_c.Weights.Get(Prefix + name + ".weight").RowWidth / channels));
            if (taps == 1) return Biased(b, x, name);
            long context = (long)(taps - 1) * dilation;
            NetValue window = b.Concat(Kept(b, name, cold, channels, context), x, 1);
            Keep(b, name, b.Tail(window, 1, context));
            NetValue gathered = b.GetRows(window, b.InputI32(Taps(taps, dilation, rows)));
            return Biased(b, b.Reshape(gathered, taps * channels, rows), name);
        }

        /// <summary>A transposed conv: each input row (beside the one before it) makes its <paramref name="stride"/> outputs.</summary>
        private NetValue TransposedConv(NetworkBuilder b, NetValue x, string name, int stride, bool overlaps, bool cold)
        {
            long channels = x.Ne0, rows = x.Ne1;
            if (overlaps)
            {
                NetValue before = Kept(b, name, cold, channels, 1);
                if (rows > 1) before = b.Concat(before, b.Rows(x, 0, rows - 1), 1);
                NetValue pair = b.Concat(x, before, 0);
                // The last input row, taken from the pair that read the state: GGML orders a graph by what each write needs, so a
                // write that did not need the read could run before it.
                Keep(b, name, b.Columns(b.Tail(pair, 1, 1), 0, channels));
                x = pair;
            }
            NetValue y = b.Linear(x, Prefix + name + ".weight");
            long made = y.Ne0 / stride;
            return b.Add(b.Reshape(y, made, rows * stride), b.Vector(Prefix + name + ".bias", made));
        }

        private static NetValue Snake(NetworkBuilder b, NetValue x, string name)
            => b.Snake(x, b.Vector(Prefix + name + ".alpha", x.Ne0), b.Vector(Prefix + name + ".beta", x.Ne0));

        private NetValue Emit(NetworkBuilder b, float[] quantized, int frames, bool cold, int start)
        {
            NetValue x = b.Input(quantized, 2L * _c.EntryWidth, frames);
            x = Conv(b, b.Linear(x, Prefix + "quantizer.output_proj.weight"), "pre_conv.conv", 1, cold);
            x = Transformer(b, x, frames, cold, start);
            for (int u = 0; u < _c.Upsamplings; u++) x = Upsample(b, x, $"upsample.{u}.", cold);
            x = Conv(b, x, "decoder.0.conv", 1, cold);
            for (int r = 0; r < _c.Rates.Length; r++)
            {
                string p = $"decoder.{r + 1}.block.";
                x = TransposedConv(b, Snake(b, x, p + "0"), p + "1.conv", _c.Rates[r], overlaps: true, cold);
                for (int u = 0; u < SophonCodecDecoder.Dilations.Length; u++)
                {
                    string unit = $"{p}{u + 2}.";
                    NetValue h = Conv(b, Snake(b, x, unit + "act1"), unit + "conv1.conv", SophonCodecDecoder.Dilations[u], cold);
                    x = b.Add(x, Conv(b, Snake(b, h, unit + "act2"), unit + "conv2.conv", 1, cold));
                }
            }
            x = Snake(b, x, $"decoder.{_c.Rates.Length + 1}");
            return Conv(b, x, $"decoder.{_c.Rates.Length + 2}.conv", 1, cold);
        }

        private NetValue Transformer(NetworkBuilder b, NetValue x, int frames, bool cold, int start)
        {
            const int HeadDim = SophonCodecDecoder.HeadDim, Before = SophonCodecDecoder.Window - 1;
            const float Eps = SophonCodecDecoder.RmsNormEps;
            x = Biased(b, x, "pre_transformer.input_proj");
            NetValue positions = b.Positions(start, frames);
            // Keys: the window's frames before this call (negative positions are a cold stream's empty slots), then this call's.
            NetValue mask = b.Mask(NetworkMasks.SlidingWindow(frames, Before + frames, SophonCodecDecoder.Window, start, start - Before), Before + frames, frames);
            for (int l = 0; l < _c.Layers; l++)
            {
                string layer = $"pre_transformer.layers.{l}.", p = Prefix + layer;
                NetValue attention = b.SelfAttention(b.RmsNorm(x, p + "input_layernorm.weight", Eps), _c.Heads, _c.Heads, HeadDim,
                    p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
                    null, null, 0f, v => b.RopeNeox(v, positions, HeadDim, SophonCodecDecoder.RopeTheta), 1f / MathF.Sqrt(HeadDim), mask,
                    Kept(b, layer + "keys", cold, HeadDim, _c.Heads, Before), Kept(b, layer + "values", cold, HeadDim, _c.Heads, Before),
                    out NetValue keys, out NetValue values);
                Keep(b, layer + "keys", b.Tail(keys, 2, Before));
                Keep(b, layer + "values", b.Tail(values, 2, Before));
                x = b.Add(x, b.Mul(attention, b.Vector(p + "self_attn_layer_scale.scale", x.Ne0)));
                NetValue ffn = b.FeedForward(b.RmsNorm(x, p + "post_attention_layernorm.weight", Eps), p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight");
                x = b.Add(x, b.Mul(ffn, b.Vector(p + "mlp_layer_scale.scale", x.Ne0)));
            }
            return Biased(b, b.RmsNorm(x, Prefix + "pre_transformer.norm.weight", Eps), "pre_transformer.output_proj");
        }

        /// <summary>A transposed conv by its own stride, then a ConvNeXt block: a causal depthwise conv, a LayerNorm, a GELU MLP
        /// and a learned scale on the residual.</summary>
        private NetValue Upsample(NetworkBuilder b, NetValue x, string p, bool cold)
        {
            NetworkWeight kernel = _c.Weights.Get(Prefix + p + "0.conv.weight");
            x = TransposedConv(b, x, p + "0.conv", checked((int)(kernel.Rows / x.Ne0)), overlaps: false, cold);
            string depthwise = p + "1.dwconv.conv";
            NetValue taps = b.Weight(Prefix + depthwise + ".weight");
            long context = taps.Ne0 - 1;
            NetValue h = b.CausalConv1d(x, taps, Kept(b, depthwise, cold, context, x.Ne0), out NetValue window);
            Keep(b, depthwise, b.ConvTail(window, context));
            h = b.Add(h, b.Vector(Prefix + depthwise + ".bias", x.Ne0));
            h = b.LayerNorm(h, Prefix + p + "1.norm.weight", Prefix + p + "1.norm.bias", SophonCodecDecoder.LayerNormEps);
            h = Biased(b, b.GeluErf(Biased(b, h, p + "1.pwconv1")), p + "1.pwconv2");
            return b.Add(x, b.Mul(h, b.Vector(Prefix + p + "1.gamma", x.Ne0)));
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            IGraphExecutor executor = _graph.Executor;
            _graph.Dispose();
            foreach (Tensor t in _states.Values) DeviceResidency.ReleaseTensor(t, executor);
            _states.Clear();
        }
    }
}
