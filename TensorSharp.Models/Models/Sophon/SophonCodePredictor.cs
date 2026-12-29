// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Runtime.InteropServices;

using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using TensorSharp.Models.Lfm3;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// The talker's code predictor: from a frame's hidden row and first code, its other 15 codes one after another (a
    /// five-layer Qwen3 decoder of width 1024 whose context is this one frame: 17 positions), for every reply that takes a
    /// frame now.
    /// <para>
    /// A frame is one graph program: the 15 steps unrolled, each step's keys and values joined to those before it, and each
    /// code picked on the device - the 50 best logits plus the caller's Gumbel noise times the reply's temperature, whose
    /// largest is a draw from their distribution at that temperature (without noise, the best) - so its embedding feeds the next
    /// step with no trip to the host. The replies of a batch are rows side by side, kept apart by the attention mask.
    /// </para>
    /// </summary>
    internal sealed class SophonCodePredictor : IDisposable
    {
        /// <summary>Codes it makes a frame.</summary>
        public const int Steps = SophonCodecDecoder.Codebooks - 1;

        /// <summary>Candidates a code is drawn from.</summary>
        public const int Candidates = 50;

        /// <summary>Noise values a reply's frame takes.</summary>
        public const int NoisePerFrame = Steps * Candidates;

        private const int CodebookSize = SophonCodecDecoder.CodebookSize, HeadDim = 128;
        private const float Eps = 1e-6f, RopeTheta = 1e6f;
        private const string Prefix = "talker.code_predictor.", FirstCodes = "token_embd.weight", Identity = "identity";

        private readonly NetworkWeights _weights;
        private readonly NetworkGraph _graph;
        private readonly Lfm3SpeechHostRows[] _codeRows;
        private readonly int _layers, _heads, _kvHeads;
        private bool _disposed;

        private SophonCodePredictor(NetworkWeights weights, IGraphExecutor executor, Lfm3SpeechHostRows[] codeRows, int hiddenSize, int layers, int heads, int kvHeads)
        {
            _weights = weights;
            _codeRows = codeRows;
            HiddenSize = hiddenSize;
            _layers = layers;
            _heads = heads;
            _kvHeads = kvHeads;
            // The project's note on this network: rounding differences compound over a frame's codes into audible damage. Its
            // attention is 1 row over at most 17 keys, in F32 products.
            _graph = new NetworkGraph(weights, executor, "sophon code predictor")
            {
                AttentionHalfKv = false,
                AttentionByProducts = true,
                // One a batch size (SophonSpeaker rounds them up to powers of two).
                MaxCachedPlans = 6,
            };
        }

        /// <summary>The talker's hidden size: the width of its input rows.</summary>
        public int HiddenSize { get; }

        public NetworkGraph Graph => _graph;

        public NetworkWeights Weights => _weights;

        // ================================================================ loading

        /// <summary>The predictor in <paramref name="file"/> (<see cref="SophonCompanion.OpenTalker"/>) on
        /// <paramref name="allocator"/>'s executor (or <paramref name="executor"/>, a reference one in a test).</summary>
        /// <param name="asQ8">Hold the layers' and heads' matrices as Q8_0 (else as F16, which keeps every bit of the file's BF16 above 6e-5).</param>
        internal static SophonCodePredictor Load(GgufFile file, IAllocator allocator, BackendType backend, bool asQ8, IGraphExecutor executor = null)
        {
            ArgumentNullException.ThrowIfNull(file);
            ArgumentNullException.ThrowIfNull(allocator);
            var weights = new NetworkWeights(allocator, backend);
            var rows = new Lfm3SpeechHostRows[Steps + 1];
            try
            {
                foreach (GgufTensorInfo info in file.Tensors.Values)
                {
                    bool embedding = info.Name == FirstCodes || info.Name.StartsWith(Prefix + "model.codec_embedding.", StringComparison.Ordinal);
                    if (!embedding && !info.Name.StartsWith(Prefix, StringComparison.Ordinal)) continue;
                    // The last code's embedding only enters the talker's next input, which the host adds up.
                    if (info.Name == Prefix + $"model.codec_embedding.{Steps - 1}.weight") continue;
                    if (info.Shape.Length < 2)
                    {
                        weights.LoadTensor(file, info.Name);
                        continue;
                    }
                    AddMatrix(weights, file, info, asQ8 && !embedding);
                }
                var identity = new float[CodebookSize];
                for (int i = 0; i < identity.Length; i++) identity[i] = i;
                weights.AddF32(Identity, identity, 1, CodebookSize);
                rows[0] = Lfm3SpeechHostRows.Load(file, FirstCodes);
                for (int i = 0; i < Steps; i++) rows[i + 1] = Lfm3SpeechHostRows.Load(file, Prefix + $"model.codec_embedding.{i}.weight");

                int layers = 0;
                while (weights.Contains(Layer(layers) + "mlp.gate_proj.weight")) layers++;
                NetworkWeight project = weights.Get(Prefix + "small_to_mtp_projection.weight"), q = weights.Get(Layer(0) + "self_attn.q_proj.weight"),
                    k = weights.Get(Layer(0) + "self_attn.k_proj.weight"), head = weights.Get(Prefix + $"lm_head.{Steps - 1}.weight");
                if (layers == 0 || head.Rows != CodebookSize || head.RowWidth != project.Rows || rows[0].RowWidth != project.RowWidth || q.Rows % HeadDim != 0)
                    throw new InvalidDataException($"Sophon-Realtime's code predictor: {layers} layers, a projection {project.RowWidth} -> {project.Rows}, heads of {head.Rows} codes");
                return new SophonCodePredictor(weights, executor, rows, checked((int)project.RowWidth), layers, (int)(q.Rows / HeadDim), (int)(k.Rows / HeadDim));
            }
            catch
            {
                foreach (Lfm3SpeechHostRows r in rows) r?.Dispose();
                weights.Dispose();
                throw;
            }
        }

        private static unsafe void AddMatrix(NetworkWeights weights, GgufFile file, GgufTensorInfo info, bool asQ8)
        {
            long width = checked((long)info.Shape[0]), rows = info.NumElements / width;
            if (asQ8 && info.Type == GgmlTensorType.BF16 && width % 32 == 0)
            {
                byte[] stored = file.ReadTensorData(info), blocks = new byte[WeightRequant.Q8_0Bytes(rows, width)];
                fixed (byte* from = stored, to = blocks) WeightRequant.Bf16ToQ8_0((ushort*)from, to, rows, width);
                weights.AddRaw(info.Name, (int)GgmlTensorType.Q8_0, blocks, width, rows);
                return;
            }
            float[] values = SophonCompanion.ReadValues(file, info.Name, out _);
            var half = new System.Half[values.LongLength];
            System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(values, half);
            weights.AddRaw(info.Name, (int)GgmlTensorType.F16, MemoryMarshal.AsBytes(half.AsSpan()), width, rows);
        }

        private static string Layer(int layer) => $"{Prefix}model.layers.{layer}.";

        // ================================================================ the talker's input

        /// <summary>Add a frame's code embeddings to <paramref name="row"/> (the talker's next input row). A code outside its
        /// codebook adds nothing.</summary>
        public void AddFrame(ReadOnlySpan<int> frame, Span<float> row)
        {
            for (int c = 0; c < frame.Length; c++)
                if ((uint)frame[c] < CodebookSize) _codeRows[c].AddTo(frame[c], row);
        }

        /// <summary>Add the talker's own embedding of <paramref name="id"/> (a code, or one of its control ids).</summary>
        public void AddFirst(int id, Span<float> row) => _codeRows[0].AddTo(id, row);

        // ================================================================ a frame

        /// <summary>
        /// The other 15 codes of <paramref name="replies"/> frames. <paramref name="hidden"/> [replies][<see cref="HiddenSize"/>]
        /// the talker's hidden rows, <paramref name="first"/> their first codes, <paramref name="noise"/>
        /// [15][replies][<see cref="Candidates"/>] standard Gumbel values times the reply's temperature (null: the best code
        /// each time). Writes [replies][15] to <paramref name="codes"/>. <paramref name="logits"/> (tests, a comparison with
        /// another implementation) receives each step's, [15][replies][2048].
        /// </summary>
        public void Predict(float[] hidden, int[] first, int replies, float[] noise, Span<int> codes, float[][] logits = null)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (replies < 1 || hidden.Length != replies * HiddenSize || first.Length != replies || codes.Length < replies * Steps
                || (noise != null && noise.Length != replies * NoisePerFrame))
                throw new ArgumentException($"{hidden.Length} hidden values and {first.Length} codes for {replies} replies");
            float[][] outputs = _graph.Run(b => Emit(b, hidden, first, replies, noise, logits != null));
            float[] picked = outputs[^1];
            for (int s = 0; logits != null && s < Steps; s++) logits[s] = (float[])outputs[s].Clone();
            for (int s = 0; s < Steps; s++)
                for (int r = 0; r < replies; r++) codes[r * Steps + s] = (int)picked[s * replies + r];
        }

        private void Emit(NetworkBuilder b, float[] hidden, int[] first, int replies, float[] noise, bool withLogits)
        {
            var keys = new NetValue[_layers];
            var values = new NetValue[_layers];
            NetValue x = b.Concat(b.Input(hidden, HiddenSize, replies), b.GetRows(b.Weight(FirstCodes), b.InputI32(first)), 1);
            NetValue all = default;
            NetValue noises = noise == null ? default : b.Input(noise, Candidates, replies, Steps);
            for (int s = 0; s < Steps; s++)
            {
                x = b.Linear(x, Prefix + "small_to_mtp_projection.weight", Prefix + "small_to_mtp_projection.bias");
                NetValue h = Decoder(b, x, s, replies, keys, values);
                NetValue logits = b.Linear(b.RmsNorm(h, Prefix + "model.norm.weight", Eps), Prefix + $"lm_head.{s}.weight");   // [2048, replies]

                if (withLogits) b.Output(logits);
                // The candidates' ids in descending order of their logits, and which of them it is.
                NetValue ids = Largest(b, logits, noise != null ? Candidates : 1), rank = default;
                if (noise != null)
                {
                    NetValue best = b.Reshape(b.GetRows(b.Reshape(logits, 1, CodebookSize, replies), ids), Candidates, replies);
                    rank = Largest(b, b.Add(best, b.Reshape(b.Slice(noises, 2, s, 1), Candidates, replies)), 1);
                }
                NetValue code = Picked(b, b.Weight(Identity), ids, rank, replies);
                all = all.Valid ? b.Concat(all, code, 1) : code;
                if (s + 1 < Steps) x = Picked(b, b.Weight(Prefix + $"model.codec_embedding.{s}.weight"), ids, rank, replies);
            }
            b.Output(b.Reshape(all, (long)replies * Steps));
        }

        /// <summary>The columns of each row's <paramref name="count"/> largest values, descending (I32 [count, rows]).</summary>
        private static NetValue Largest(NetworkBuilder b, NetValue x, int count)
            => b.Op(GraphOp.TopK, stackalloc[] { x }, stackalloc long[] { count, x.Ne1 }, stackalloc long[] { count }, format: GraphFormat.I32);

        /// <summary>Each reply's row of <paramref name="table"/> for its code: the candidate <paramref name="rank"/> names (none:
        /// the only one), [width, replies]. The candidates' rows are gathered first, so the choice needs no gather of integers,
        /// which not every executor has.</summary>
        private static NetValue Picked(NetworkBuilder b, NetValue table, NetValue ids, NetValue rank, int replies)
        {
            NetValue rows = b.GetRows(table, b.Reshape(ids, ids.Elements));
            return rank.Valid ? b.Reshape(b.GetRows(b.Reshape(rows, table.Ne0, ids.Ne0, replies), rank), table.Ne0, replies) : rows;
        }

        /// <summary>The decoder over this step's rows (the first step has two a reply: the hidden row, then the first code);
        /// returns each reply's last row.</summary>
        private NetValue Decoder(NetworkBuilder b, NetValue x, int step, int replies, NetValue[] keys, NetValue[] values)
        {
            int rows = checked((int)x.Ne1), before = step == 0 ? 0 : (step + 1) * replies, total = before + rows;
            var at = new int[rows];
            for (int r = 0; r < rows; r++) at[r] = (before + r) / replies;
            NetValue positions = b.InputI32(at);
            // A row sees its own reply's positions up to its own.
            NetValue mask = replies == 1 && rows == 1 ? default
                : b.Mask(NetworkMasks.Build(rows, total, (q, k) => q % replies == k % replies && k <= q, before, 0), total, rows);
            for (int l = 0; l < _layers; l++)
            {
                string p = Layer(l);
                NetValue attended = b.SelfAttention(b.RmsNorm(x, p + "input_layernorm.weight", Eps), _heads, _kvHeads, HeadDim,
                    p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
                    p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight", Eps, v => b.RopeNeox(v, positions, HeadDim, RopeTheta),
                    1f / MathF.Sqrt(HeadDim), mask, keys[l], values[l], out keys[l], out values[l]);
                x = b.Add(x, attended);
                if (l == _layers - 1 && rows > replies) x = b.Rows(x, rows - replies, replies);
                x = b.Add(x, b.FeedForward(b.RmsNorm(x, p + "post_attention_layernorm.weight", Eps), p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight"));
            }
            return x;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _graph.Dispose();
            _weights.Dispose();
            foreach (Lfm3SpeechHostRows r in _codeRows) r.Dispose();
        }
    }
}
