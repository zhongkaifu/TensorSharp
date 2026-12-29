// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// Dense Qwen3 against its definition in double precision, under each position scaling a file may name: none, linear, and YaRN
/// as Hugging Face computes it (<c>_compute_yarn_parameters</c>), which Qwen3 names for contexts beyond the 32,768 positions it
/// was trained on.
/// </summary>
public sealed class Qwen3RotaryTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-qwen3-rotary-" + Guid.NewGuid().ToString("N"));
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public Qwen3RotaryTests(Xunit.Abstractions.ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
    }

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private const int Width = 64, Prompt = 37, Decoded = 6, Trained = 2048;
    private const double Base = 10000;

    /// <summary>The scalings: a name, the file's type, factor and attention factor.</summary>
    private static readonly Dictionary<string, (string Type, float Factor, float Attention)> Scalings = new()
    {
        ["as trained"] = (null, 0, 0), ["linear"] = ("linear", 4, 0), ["untyped"] = (null, 4, 0), ["none"] = ("none", 4, 0),
        ["yarn"] = ("yarn", 4, 0), ["yarn with a magnitude"] = ("yarn", 2, 0.9f),
    };

    public static TheoryData<string> Names() => new(Scalings.Keys.ToArray());

    private DenseDecoderSyntheticModelBuilder Fixture(string scaling, Dictionary<string, float[]> weights = null, int trained = Trained) => new()
    {
        Architecture = "qwen3", PreTokenizer = "qwen2", IncludeMistralControlTokens = false, IncludeQkNorms = true, RopeBase = (float)Base, KeyLength = Width,
        RopeScalingType = Scalings[scaling].Type, RopeScalingFactor = Scalings[scaling].Factor, YarnAttentionFactor = Scalings[scaling].Attention,
        RopeOriginalContext = trained,
        Transform = (name, values) =>
        {
            if (weights != null) weights[name] = values;
            return null;
        },
    };

    private static int[] Tokens() => Enumerable.Range(0, Prompt + Decoded).Select(i => 40 + (i * 11) % 150).ToArray();

    [Theory]
    [MemberData(nameof(Names))]
    public void TheManagedCpuFollowsTheDefinition(string scaling) => Compare(BackendType.Cpu, scaling, 1e-4);

    [Theory]
    [MemberData(nameof(Names))]
    public void ThePinnedGgmlBackendFollowsTheDefinition(string scaling)
        => Compare(TestGates.PinnedGgmlBackend, scaling, TestGates.PinnedGgmlBackend == BackendType.GgmlCpu ? 1e-4 : 2.5e-3);

    [MlxTheory]
    [MemberData(nameof(Names))]
    public void MlxFollowsTheDefinition(string scaling) => Compare(BackendType.Mlx, scaling, 5e-3);

    [CudaTheory]
    [MemberData(nameof(Names))]
    public void DirectCudaFollowsTheDefinition(string scaling) => Compare(BackendType.Cuda, scaling, 5e-3);

    private void Compare(BackendType backend, string scaling, double tolerance)
    {
        var weights = new Dictionary<string, float[]>();
        string path = Fixture(scaling, weights).Write(Path.Combine(_dir, "m.gguf"));
        int[] tokens = Tokens();
        double[][] expected = Reference(weights, tokens, scaling), unscaled = Reference(weights, tokens, scaling == "as trained" ? "linear" : "as trained");
        using var model = new Qwen3Model(path, backend);
        double worst = 0;
        void Row(float[] logits, int at) => worst = Math.Max(worst, Error(expected[at], logits));
        Row(model.ForwardRefill(tokens[..Prompt]), Prompt - 1);
        for (int i = Prompt; i < tokens.Length; i++) Row(model.Forward(new[] { tokens[i] }), i);
        double other = Error(expected[^1], unscaled[^1].Select(v => (float)v).ToArray());
        _output.WriteLine($"{backend}, {scaling}: relL2 {worst:E2} of the definition; with{(scaling == "as trained" ? "" : "out")} the scaling it would be {other:E2}");
        Assert.True(worst <= tolerance, $"{backend}, {scaling}: relL2 {worst:E2} from the definition");
        if (scaling != "none") Assert.True(other > 20 * tolerance, $"{scaling}: the script does not tell the scaling from none ({other:E2})");
    }

    /// <summary>A scaling the runtime has no kernel for is refused, not read as a linear one.</summary>
    [Fact]
    public void AnotherScalingIsRefused()
    {
        string path = new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3", PreTokenizer = "qwen2", IncludeMistralControlTokens = false, IncludeQkNorms = true, RopeScalingType = "longrope", RopeScalingFactor = 4,
        }.Write(Path.Combine(_dir, "long.gguf"));
        Assert.Contains("'longrope'", Assert.Throws<NotSupportedException>(() => new Qwen3Model(path, BackendType.Cpu)).Message);
    }

    /// <summary>Keys rotated another way are another cache's; a file without YaRN keeps the identity its saved prefixes have.</summary>
    [Fact]
    public void TheCachesIdentityNamesTheRotary()
    {
        string Identity(string scaling, int trained = Trained)
        {
            using var model = new Qwen3Model(Fixture(scaling, trained: trained).Write(Path.Combine(_dir, "i.gguf")), BackendType.Cpu);
            return model.KVStateFingerprint;
        }
        foreach (string scaling in new[] { "as trained", "none", "untyped", "linear" })
            Assert.EndsWith($"|qwen3|rope={Width}", Identity(scaling), StringComparison.Ordinal);
        Assert.EndsWith($"|qwen3|rope={Width}|yarn{Trained}|32|1|1", Identity("yarn"), StringComparison.Ordinal);
        string[] others = { Identity("yarn"), Identity("yarn", 4096), Identity("yarn with a magnitude") };
        Assert.Equal(others.Length, others.Distinct().Count());
    }

    private static double Error(double[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            num += (actual[i] - expected[i]) * (actual[i] - expected[i]);
            den += expected[i] * expected[i];
        }
        return Math.Sqrt(num / den);
    }

    // ---------------------------------------------------------------- the definition

    /// <summary>Each pair's frequency and the rotary's magnitude.</summary>
    private static (double[] Frequencies, double Magnitude) Rotary(string scaling)
    {
        (string type, float factor, float attention) = Scalings[scaling];
        double[] trained = Enumerable.Range(0, Width / 2).Select(i => Math.Pow(Base, -2.0 * i / Width)).ToArray();
        if (factor == 0 || type == "none") return (trained, 1);
        if (type != "yarn") return (trained.Select(f => f / factor).ToArray(), 1);
        double Dimension(double rotations) => Width * Math.Log(Trained / (rotations * 2 * Math.PI)) / (2 * Math.Log(Base));
        double low = Math.Max(Math.Floor(Dimension(32)), 0), high = Math.Min(Math.Ceiling(Dimension(1)), Width - 1);
        Assert.InRange(high - low, 3, Width / 2 - 4);   // (frequencies of all three kinds: kept, mixed and divided)
        double[] frequencies = trained.Select((f, i) =>
        {
            double kept = 1 - Math.Clamp((i - low) / (high - low), 0, 1);
            return f / factor * (1 - kept) + f * kept;
        }).ToArray();
        return (frequencies, attention > 0 ? attention : 1 + 0.1 * Math.Log(factor));
    }

    /// <summary>Every position's logits: RMSNorm, attention over normalized and then rotated queries and keys, SwiGLU.</summary>
    private static double[][] Reference(Dictionary<string, float[]> weights, int[] tokens, string scaling)
    {
        const int Hidden = DenseDecoderSyntheticModelBuilder.Hidden, Heads = DenseDecoderSyntheticModelBuilder.NumHeads, KvHeads = DenseDecoderSyntheticModelBuilder.NumKvHeads;
        (double[] frequencies, double magnitude) = Rotary(scaling);
        double[] Times(string name, double[] x)
        {
            float[] w = weights[name];
            var y = new double[w.Length / x.Length];
            for (int i = 0; i < y.Length; i++)
                for (int j = 0; j < x.Length; j++) y[i] += w[i * x.Length + j] * x[j];
            return y;
        }
        double[] Norm(string name, double[] x)
        {
            float[] w = weights[name];
            var y = new double[x.Length];
            for (int at = 0; at < x.Length; at += w.Length)
            {
                double mean = 0;
                for (int i = 0; i < w.Length; i++) mean += x[at + i] * x[at + i] / w.Length;
                for (int i = 0; i < w.Length; i++) y[at + i] = x[at + i] / Math.Sqrt(mean + 1e-5) * w[i];
            }
            return y;
        }
        double[] Rotated(double[] x, int position)
        {
            var y = new double[x.Length];
            for (int at = 0; at < x.Length; at += Width)
                for (int i = 0; i < Width / 2; i++)
                {
                    double cos = magnitude * Math.Cos(position * frequencies[i]), sin = magnitude * Math.Sin(position * frequencies[i]);
                    y[at + i] = x[at + i] * cos - x[at + i + Width / 2] * sin;
                    y[at + i + Width / 2] = x[at + i + Width / 2] * cos + x[at + i] * sin;
                }
            return y;
        }

        double[][] rows = tokens.Select(t => Enumerable.Range(0, Hidden).Select(i => (double)weights["token_embd.weight"][t * Hidden + i]).ToArray()).ToArray();
        for (int l = 0; l < DenseDecoderSyntheticModelBuilder.NumBlocks; l++)
        {
            string p = $"blk.{l}.";
            double[][] normed = rows.Select(r => Norm(p + "attn_norm.weight", r)).ToArray();
            double[][] q = normed.Select((r, t) => Rotated(Norm(p + "attn_q_norm.weight", Times(p + "attn_q.weight", r)), t)).ToArray();
            double[][] k = normed.Select((r, t) => Rotated(Norm(p + "attn_k_norm.weight", Times(p + "attn_k.weight", r)), t)).ToArray();
            double[][] v = normed.Select(r => Times(p + "attn_v.weight", r)).ToArray();
            for (int t = 0; t < rows.Length; t++)
            {
                var read = new double[Heads * Width];
                for (int h = 0; h < Heads; h++)
                {
                    int kv = h * KvHeads / Heads * Width;
                    var scores = new double[t + 1];
                    for (int s = 0; s <= t; s++)
                        for (int i = 0; i < Width; i++) scores[s] += q[t][h * Width + i] * k[s][kv + i] / Math.Sqrt(Width);
                    double most = scores.Max(), all = scores.Sum(s => Math.Exp(s - most));
                    for (int s = 0; s <= t; s++)
                        for (int i = 0; i < Width; i++) read[h * Width + i] += Math.Exp(scores[s] - most) / all * v[s][kv + i];
                }
                double[] attended = Times(p + "attn_output.weight", read);
                for (int i = 0; i < Hidden; i++) rows[t][i] += attended[i];
                double[] x = Norm(p + "ffn_norm.weight", rows[t]), gate = Times(p + "ffn_gate.weight", x), up = Times(p + "ffn_up.weight", x);
                double[] fed = Times(p + "ffn_down.weight", gate.Select((g, i) => g / (1 + Math.Exp(-g)) * up[i]).ToArray());
                for (int i = 0; i < Hidden; i++) rows[t][i] += fed[i];
            }
        }
        return rows.Select(r => Times("output.weight", Norm("output_norm.weight", r))).ToArray();
    }
}
