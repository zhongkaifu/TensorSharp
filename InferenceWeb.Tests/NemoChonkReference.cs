// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// An independent Mistral 5 (<c>nemochonk</c>) forward in double precision over an F32/F16 GGUF, written from llama.cpp's graph
/// (src/models/nemochonk.cpp) and Mistral's own model code, and nothing of TensorSharp's but the GGUF file reader. The delta product is
/// written as its Householder updates on a [value, key] state a head, not as the rows of a gated delta rule the engines compute it by.
/// <para>
/// One sequence, a token at a time; the state it carries is every attention layer's keys, values and indexer keys, and every delta product
/// layer's last conv inputs and state. <see cref="Step"/> also returns the row the output matrix reads, the MTP block's hidden input.
/// </para>
/// </summary>
internal sealed class NemoChonkReference
{
    private readonly Dictionary<string, (double[] Data, int[] Dims)> _w = new();
    public readonly int Layers, NextN, Hidden, Streams, Heads, HeadDim, IndexerHeads, IndexerDim, TopK, ProductHeads, KeyDim, ValueDim, Updates,
        Taps, Latent, Experts, ExpertsUsed;
    public int Vocab { get; }
    private readonly double _rmsEps, _normEps, _expertScale, _decayMin;
    private readonly bool _biasOnLogits;
    private readonly bool[] _attention;
    private readonly int[] _dense, _expertFf;

    /// <summary>What one layer carries between tokens.</summary>
    private sealed class LayerState
    {
        public readonly List<double[]> Keys = new(), Values = new(), IndexerKeys = new();
        /// <summary>The last taps - 1 conv inputs, oldest first.</summary>
        public List<double[]> Conv = new();
        /// <summary>[head][value, key].</summary>
        public double[][,] Product;

        /// <summary>A copy that steps on by itself (the rows themselves are written once).</summary>
        public LayerState Clone()
        {
            var copy = new LayerState { Conv = new List<double[]>(Conv), Product = Product?.Select(h => (double[,])h.Clone()).ToArray() };
            copy.Keys.AddRange(Keys);
            copy.Values.AddRange(Values);
            copy.IndexerKeys.AddRange(IndexerKeys);
            return copy;
        }
    }

    /// <summary>One sequence's memory.</summary>
    public sealed class State
    {
        internal readonly Dictionary<int, object> Layers = new();
        public int Position;

        public State Clone()
        {
            var copy = new State { Position = Position };
            foreach ((int layer, object state) in Layers) copy.Layers[layer] = ((LayerState)state).Clone();
            return copy;
        }
    }

    private NemoChonkReference(GgufFile file)
    {
        const string a = "nemochonk.";
        NextN = (int)file.GetUint32(a + "nextn_predict_layers", 0);
        int blocks = (int)file.GetUint32(a + "block_count");
        Layers = blocks - NextN;
        Hidden = (int)file.GetUint32(a + "embedding_length");
        Streams = (int)file.GetUint32(a + "hyper_connection.count");
        Heads = (int)file.GetUint32(a + "attention.head_count");
        HeadDim = (int)file.GetUint32(a + "attention.key_length");
        IndexerHeads = (int)file.GetUint32(a + "attention.indexer.head_count");
        IndexerDim = (int)file.GetUint32(a + "attention.indexer.key_length");
        TopK = (int)file.GetUint32(a + "attention.indexer.top_k");
        ProductHeads = (int)file.GetUint32(a + "ssm.group_count");
        KeyDim = (int)file.GetUint32(a + "ssm.state_size");
        ValueDim = (int)file.GetUint32(a + "ssm.inner_size") / ProductHeads;
        Taps = (int)file.GetUint32(a + "ssm.conv_kernel");
        Latent = (int)file.GetUint32(a + "moe_latent_size");
        Experts = (int)file.GetUint32(a + "expert_count");
        ExpertsUsed = (int)file.GetUint32(a + "expert_used_count");
        _rmsEps = file.GetFloat32(a + "attention.layer_norm_rms_epsilon");
        _normEps = file.GetFloat32(a + "attention.layer_norm_epsilon");
        _expertScale = file.GetFloat32(a + "expert_weights_scale");
        _decayMin = file.GetFloat32(a + "ssm.decay_min", 0f);
        _biasOnLogits = file.GetString(a + "router_bias_space") == "logit";
        _attention = Array.ConvertAll(file.GetInt32Array(a + "attention.head_count_kv"), n => n > 0);
        _dense = file.GetInt32Array(a + "feed_forward_length");
        _expertFf = file.GetInt32Array(a + "expert_feed_forward_length");
        AddTensors(file);
        Vocab = _w["output.weight"].Dims[1];
        foreach (string name in _w.Keys)
            if (name.EndsWith(".ssm_beta.weight", StringComparison.Ordinal)) Updates = _w[name].Dims[1] / ProductHeads;
    }

    private void AddTensors(GgufFile file)
    {
        foreach (GgufTensorInfo info in file.Tensors.Values)
        {
            byte[] raw = file.ReadTensorData(info);
            double[] data = info.Type switch
            {
                GgmlTensorType.F32 => Floats(raw),
                GgmlTensorType.F16 => Halves(raw),
                _ => Dequantized(info, raw),
            };
            _w[info.Name] = (data, Array.ConvertAll(info.Shape, d => (int)d));
        }

        static double[] Dequantized(GgufTensorInfo info, byte[] raw)
        {
            var values = new float[info.Shape.Aggregate(1L, (n, d) => n * (long)d)];
            TensorSharp.Models.NativeDequant.DequantizeToFloat32((int)info.Type, raw, 0, values, 0, values.Length);
            return Array.ConvertAll(values, v => (double)v);
        }

        static double[] Floats(byte[] raw)
        {
            var values = new double[raw.Length / 4];
            for (int i = 0; i < values.Length; i++) values[i] = BitConverter.ToSingle(raw, 4 * i);
            return values;
        }

        static double[] Halves(byte[] raw)
        {
            var values = new double[raw.Length / 2];
            for (int i = 0; i < values.Length; i++) values[i] = (double)BitConverter.ToHalf(raw, 2 * i);
            return values;
        }
    }

    /// <summary>The model of <paramref name="path"/>, with the MTP block of <paramref name="headPath"/> where the head is a file of its own.</summary>
    public static NemoChonkReference Load(string path, string headPath = null)
    {
        using var file = new GgufFile(path);
        var reference = new NemoChonkReference(file);
        if (headPath != null)
        {
            using var head = new GgufFile(headPath);
            reference.AddTensors(head);
        }
        return reference;
    }

    // ---------------------------------------------------------------- arithmetic

    private double[] V(string name) => _w[name].Data;

    /// <summary>The matrix [n, m] (ne0 first) times x: m values. <paramref name="slice"/>: the matrix of a stack [n, m, slices].</summary>
    private double[] Mul(string name, double[] x, int slice = 0)
    {
        (double[] w, int[] dims) = _w[name];
        int n = dims[0], m = dims.Length > 1 ? dims[1] : 1;
        if (x.Length != n) throw new InvalidOperationException($"{name}: {x.Length} values for {n} columns.");
        long at = (long)slice * n * m;
        var y = new double[m];
        for (int r = 0; r < m; r++)
        {
            double sum = 0;
            for (int c = 0; c < n; c++) sum += w[at + (long)r * n + c] * x[c];
            y[r] = sum;
        }
        return y;
    }

    private double[] RmsNorm(double[] x, double[] gain)
    {
        double mean = 0;
        foreach (double v in x) mean += v * v;
        double scale = 1 / Math.Sqrt(mean / x.Length + _rmsEps);
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = x[i] * scale * gain[i];
        return y;
    }

    private double[] LayerNorm(double[] x, double[] gain, double[] bias)
    {
        double mean = x.Average(), variance = 0;
        foreach (double v in x) variance += (v - mean) * (v - mean);
        double scale = 1 / Math.Sqrt(variance / x.Length + _normEps);
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = (x[i] - mean) * scale * gain[i] + bias[i];
        return y;
    }

    private static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));
    private static double Softplus(double x) => Math.Log(1 + Math.Exp(x));
    private static double Silu(double x) => x * Sigmoid(x);

    /// <summary>relu(16 tanh(x / 16))^2.</summary>
    private double Activation(double x)
    {
        LargestActivationInput = Math.Max(LargestActivationInput, x);
        double bounded = Math.Max(16 * Math.Tanh(x / 16), 0);
        return bounded * bounded;
    }

    /// <summary>The largest value that a feed-forward's activation has taken: from about 8 on its bound of 16 is felt (8 becomes 7.4).</summary>
    public double LargestActivationInput { get; private set; }

    /// <summary>The k largest values' indices, largest first, the lowest index first among equals.</summary>
    private static int[] Top(double[] values, int k)
        => Enumerable.Range(0, values.Length).OrderByDescending(i => values[i]).ThenBy(i => i).Take(k).ToArray();

    // ---------------------------------------------------------------- decisions with room to spare

    /// <summary>How near the closest of the choices made since this was last set came to another one: for a routing, the distance between the last
    /// score taken and the first one left; for the indexer's cells the same as a part of the row's largest score. Another arithmetic (a GPU's
    /// rounding) may turn a choice that is nearer than its own error, and the outputs then differ by whole experts or cells.</summary>
    public double Margin { get; set; } = double.PositiveInfinity;

    private void NoteMargin(double[] scores, int k, double scale, double[] slack = null)
    {
        int[] order = Top(scores, k + 1);
        if (order.Length <= k) return;
        double last = scores[order[k - 1]], next = scores[order[k]], margin = last - next;
        // Cells that no head reads score exactly 0, wherever that is so by some distance: the lowest index is taken.
        if (last == 0 && next == 0 && slack != null)
            margin = Enumerable.Range(0, scores.Length).Where(c => scores[c] == 0).Min(c => slack[c]);
        Margin = Math.Min(Margin, margin / scale);
    }

    /// <summary><paramref name="count"/> tokens, from a fixed series, over which every choice of the model (experts, and cells once a window is longer than the
    /// indexer's top k) has at least <paramref name="margin"/> (see <see cref="Margin"/>), so that a backend's forward can be held to this one
    /// whatever its rounding.</summary>
    public int[] DecisiveTokens(int count, double margin = 0.01, int first = 3, int limit = int.MaxValue, int seed = 7)
    {
        int vocab = Math.Min(Vocab, limit);
        var tokens = new int[count];
        var state = new State();
        int candidate = first + seed % (vocab - first);
        for (int i = 0; i < count; i++)
        {
            for (int attempt = 0; ; attempt++)
            {
                if (attempt == vocab - first)
                    throw new InvalidOperationException($"no token keeps every choice {margin} apart at position {i}");
                candidate = first + (candidate - first + 7) % (vocab - first);
                State next = state.Clone();
                Margin = double.PositiveInfinity;
                Step(next, candidate);
                if (Margin < margin) continue;
                state = next;
                break;
            }
            tokens[i] = candidate;
        }
        return tokens;
    }

    // ---------------------------------------------------------------- the blocks

    private double[] FeedForward(string up, string down, double[] x) => Mul(down, Array.ConvertAll(Mul(up, x), Activation));

    /// <summary>One routing: the layer and position, the experts taken, and every expert's selection score.</summary>
    public readonly record struct Routing(int Layer, int Position, int[] Selected, double[] Scores);

    /// <summary>The routings of the steps run since it was set, where it is not null.</summary>
    public List<Routing> RoutingLog { get; set; }

    /// <summary>The experts a routing takes in place of its own top k, by (layer, position); null: its own.</summary>
    public Func<int, int, int[]> RouteOverride { get; set; }

    /// <summary>The routed experts over <paramref name="routed"/> plus the shared one over <paramref name="x"/>.</summary>
    private double[] MixtureOfExperts(int layer, int position, double[] x, double[] routed)
    {
        string p = $"blk.{layer}.";
        double[] logits = Mul(p + "ffn_gate_inp.weight", routed), bias = V(p + "exp_probs_b.bias");
        double[] probabilities = Array.ConvertAll(logits, Sigmoid);
        var selection = new double[logits.Length];
        for (int e = 0; e < selection.Length; e++) selection[e] = (_biasOnLogits ? logits[e] : probabilities[e]) + bias[e];
        int[] selected = RouteOverride?.Invoke(layer, position) ?? Top(selection, ExpertsUsed);
        RoutingLog?.Add(new Routing(layer, position, selected, selection));
        NoteMargin(selection, ExpertsUsed, 1);
        double sum = Math.Max(selected.Sum(e => probabilities[e]), 6.103515625e-5);
        double[] latent = Mul(p + "ffn_latent_down.weight", routed);
        var mixed = new double[Latent];
        foreach (int e in selected)
        {
            double[] y = Mul(p + "ffn_down_exps.weight", Array.ConvertAll(Mul(p + "ffn_up_exps.weight", latent, e), Activation), e);
            double weight = probabilities[e] / sum * _expertScale;
            for (int i = 0; i < Latent; i++) mixed[i] += weight * y[i];
        }
        double[] result = Mul(p + "ffn_latent_up.weight", RmsNorm(mixed, V(p + "ffn_routed_norm.weight")));
        double[] shared = FeedForward(p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight", x);
        for (int i = 0; i < result.Length; i++) result[i] += shared[i];
        return result;
    }

    /// <summary>Position-free attention of <see cref="Heads"/> queries over one key/value head, over every cell or the indexer's best.</summary>
    private double[] Attention(string p, double[] x, LayerState state)
    {
        state.Keys.Add(Mul(p + "attn_k.weight", x));
        state.Values.Add(Mul(p + "attn_v.weight", x));
        state.IndexerKeys.Add(LayerNorm(Mul(p + "indexer.attn_k.weight", x), V(p + "indexer.k_norm.weight"), V(p + "indexer.k_norm.bias")));
        int cells = state.Keys.Count;
        int[] attended = Enumerable.Range(0, cells).ToArray();
        if (cells > TopK)
        {
            double[] query = Mul(p + "indexer.attn_q_b.weight", LayerNorm(x, V(p + "indexer.q_norm.weight"), V(p + "indexer.q_norm.bias")));
            double[] weights = Mul(p + "indexer.proj.weight", x);
            double[] score = new double[cells], slack = new double[cells];
            for (int c = 0; c < cells; c++)
            {
                slack[c] = double.PositiveInfinity;
                for (int h = 0; h < IndexerHeads; h++)
                {
                    double dot = 0, weight = weights[h] / Math.Sqrt((double)IndexerDim * IndexerHeads);
                    for (int i = 0; i < IndexerDim; i++) dot += query[h * IndexerDim + i] * state.IndexerKeys[c][i];
                    score[c] += weight * Math.Max(dot, 0);
                    slack[c] = Math.Min(slack[c], Math.Abs(weight * dot));
                }
            }
            attended = Top(score, TopK);
            NoteMargin(score, TopK, Math.Max(score.Max(Math.Abs), 1e-30), slack);
        }
        double[] q = Mul(p + "attn_q.weight", x);
        var context = new double[Heads * HeadDim];
        for (int h = 0; h < Heads; h++)
        {
            double[] logits = Array.ConvertAll(attended, c =>
            {
                double dot = 0;
                for (int i = 0; i < HeadDim; i++) dot += q[h * HeadDim + i] * state.Keys[c][i];
                return dot / Math.Sqrt(HeadDim);
            });
            double max = logits.Max(), total = logits.Sum(l => Math.Exp(l - max));
            for (int c = 0; c < attended.Length; c++)
            {
                double weight = Math.Exp(logits[c] - max) / total;
                for (int i = 0; i < HeadDim; i++) context[h * HeadDim + i] += weight * state.Values[attended[c]][i];
            }
        }
        return Mul(p + "attn_output.weight", context);
    }

    /// <summary>The gated delta product: per head, the state decays once, takes <see cref="Updates"/> Householder updates toward
    /// their values along unit keys, and is read along the unit query.</summary>
    private double[] DeltaProduct(string p, double[] x, LayerState state)
    {
        double[] input = Mul(p + "attn_q.weight", x).Concat(Mul(p + "attn_k.weight", x)).Concat(Mul(p + "attn_v.weight", x)).ToArray();
        while (state.Conv.Count < Taps - 1) state.Conv.Insert(0, new double[input.Length]);
        var window = new List<double[]>(state.Conv) { input };
        double[] kernel = V(p + "ssm_conv1d.weight");
        var mixed = new double[input.Length];
        for (int c = 0; c < mixed.Length; c++)
        {
            double sum = 0;
            for (int t = 0; t < Taps; t++) sum += kernel[c * Taps + t] * window[t][c];
            mixed[c] = Silu(sum);
        }
        state.Conv = window.Skip(1).ToList();
        state.Product ??= Enumerable.Range(0, ProductHeads).Select(_ => new double[ValueDim, KeyDim]).ToArray();

        double[] Unit(int at)
        {
            double sum = 0;
            for (int i = 0; i < KeyDim; i++) sum += mixed[at + i] * mixed[at + i];
            double scale = 1 / Math.Sqrt(sum + 1e-6);
            return mixed.Skip(at).Take(KeyDim).Select(v => v * scale).ToArray();
        }

        double[] alpha = Mul(p + "ssm_alpha.weight", x), beta = Mul(p + "ssm_beta.weight", x), dt = V(p + "ssm_dt.bias"), a = V(p + "ssm_a.weight");
        double[] gate = Mul(p + "attn_gate.weight", x), gain = V(p + "ssm_norm.weight");
        var output = new double[ProductHeads * ValueDim];
        for (int h = 0; h < ProductHeads; h++)
        {
            double[,] s = state.Product[h];
            double log = Softplus(alpha[h] + dt[h]) * a[h];
            if (_decayMin < 0) log = Math.Clamp(log, _decayMin, 0);
            double decay = Math.Exp(log);
            for (int v = 0; v < ValueDim; v++)
                for (int k = 0; k < KeyDim; k++) s[v, k] *= decay;
            for (int u = 0; u < Updates; u++)
            {
                double[] key = Unit(ProductHeads * KeyDim * (1 + u) + h * KeyDim);
                int values = ProductHeads * KeyDim * (1 + Updates) + u * ProductHeads * ValueDim + h * ValueDim;
                double b = Sigmoid(beta[u * ProductHeads + h]);
                for (int v = 0; v < ValueDim; v++)
                {
                    double read = 0;
                    for (int k = 0; k < KeyDim; k++) read += s[v, k] * key[k];
                    double delta = b * (mixed[values + v] - read);
                    for (int k = 0; k < KeyDim; k++) s[v, k] += delta * key[k];
                }
            }
            double[] query = Unit(h * KeyDim);
            double square = 0;
            for (int v = 0; v < ValueDim; v++)
            {
                double read = 0;
                for (int k = 0; k < KeyDim; k++) read += s[v, k] * query[k];
                double value = read / Math.Sqrt(KeyDim) * Silu(gate[h * ValueDim + v]);
                output[h * ValueDim + v] = value;
                square += value * value;
            }
            double norm = 1 / Math.Sqrt(square / ValueDim + _rmsEps);
            for (int v = 0; v < ValueDim; v++) output[h * ValueDim + v] *= norm * gain[h * ValueDim + v];
        }
        return Mul(p + "attn_output.weight", output);
    }

    // ---------------------------------------------------------------- the model

    private LayerState StateOf(State state, int layer)
    {
        if (!state.Layers.TryGetValue(layer, out object s)) state.Layers[layer] = s = new LayerState();
        return (LayerState)s;
    }

    private double[] Embedding(int token) => V("token_embd.weight").Skip(token * Hidden).Take(Hidden).ToArray();

    /// <summary>The normed row that each layer's mixer took in the last <see cref="Step"/>, and last the row of the output matrix: what a DFlash
    /// drafter's taps read.</summary>
    public double[][] Readouts { get; private set; }

    /// <summary>The trunk over one more token: its logits and the normed row they are read from.</summary>
    public (double[] Logits, double[] Hidden) Step(State state, int token) => StepRow(state, Embedding(token));

    /// <summary><see cref="Step"/> over an input row of its own (an image's).</summary>
    public (double[] Logits, double[] Hidden) StepRow(State state, double[] row)
    {
        double[][] streams = Enumerable.Range(0, Streams).Select(_ => (double[])row.Clone()).ToArray();
        double[] Read(string weights, string norm)
        {
            double[] w = V(weights);
            var sum = new double[Hidden];
            for (int c = 0; c < Streams; c++)
                for (int i = 0; i < Hidden; i++) sum[i] += w[c] * streams[c][i];
            return RmsNorm(sum, V(norm));
        }
        void Write(string site, double[] update)
        {
            double[] mix = V(site + "_mix.weight"), write = V(site + "_write.weight");
            for (int c = 0; c < Streams; c++)
                for (int i = 0; i < Hidden; i++) streams[c][i] = mix[c * Streams + c] * streams[c][i] + write[c] * update[i];
        }
        Readouts = new double[Layers + 1][];
        for (int l = 0; l < Layers; l++)
        {
            string p = $"blk.{l}.";
            double[] x = Readouts[l] = Read(p + "hc_attn_read.weight", p + "attn_norm.weight");
            double[] routed = _expertFf[l] > 0 ? Read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") : null;
            LayerState s = StateOf(state, l);
            Write(p + "hc_attn", _attention[l] ? Attention(p, x, s) : DeltaProduct(p, x, s));
            if (_dense[l] == 0 && _expertFf[l] == 0) continue;
            x = Read(p + "hc_ffn_read.weight", p + "ffn_norm.weight");
            Write(p + "hc_ffn", routed != null ? MixtureOfExperts(l, state.Position, x, routed) : FeedForward(p + "ffn_up.weight", p + "ffn_down.weight", x));
        }
        double[] hidden = Readouts[Layers] = Read("hc_head_read.weight", "output_norm.weight");
        state.Position++;
        return (Mul("output.weight", hidden), hidden);
    }

    /// <summary>The logits after every token of <paramref name="tokens"/>.</summary>
    public double[][] Logits(IEnumerable<int> tokens)
    {
        var state = new State();
        return tokens.Select(t => Step(state, t).Logits).ToArray();
    }

    /// <summary>The MTP block over one more position: the token that follows it and the hidden row before (the trunk's, or the block's own of
    /// the draft step before). Its state is one more layer's in <paramref name="state"/>.</summary>
    public (double[] Logits, double[] Hidden) DraftStep(State state, int token, double[] hidden) => DraftStepRow(state, Embedding(token), hidden);

    /// <summary><see cref="DraftStep"/> over an input row of its own (an image's).</summary>
    public (double[] Logits, double[] Hidden) DraftStepRow(State state, double[] row, double[] hidden)
    {
        string p = $"blk.{Layers}.";
        double[] input = RmsNorm(row, V(p + "nextn.enorm.weight")).Concat(RmsNorm(hidden, V(p + "nextn.hnorm.weight"))).ToArray();
        double[] x = Mul(p + "nextn.eh_proj.weight", input);
        double[] attention = Attention(p, RmsNorm(x, V(p + "attn_norm.weight")), StateOf(state, Layers));
        double[] residual = x.Zip(attention, (u, v) => u + v).ToArray();
        double[] normed = RmsNorm(residual, V(p + "ffn_norm.weight"));
        double[] routed = _w.ContainsKey(p + "ffn_pre_exp_norm.weight") ? RmsNorm(x, V(p + "ffn_pre_exp_norm.weight")) : normed;
        double[] moe = MixtureOfExperts(Layers, StateOf(state, Layers).Keys.Count - 1, normed, routed);
        double[] output = RmsNorm(residual.Zip(moe, (u, v) => u + v).ToArray(), V(p + "nextn.shared_head_norm.weight"));
        return (Mul("output.weight", output), output);
    }
}
