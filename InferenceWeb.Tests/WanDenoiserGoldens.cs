// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TensorSharp.Runtime;
using Frozen = InferenceWeb.Tests.MiniMaxH3ImageGoldens.Frozen;

namespace InferenceWeb.Tests;

/// <summary>
/// The retired Wan DiT's steps, frozen before it was deleted: WanDiT.Predict (the native whole graph TSGgml_WanDitForward) on
/// the GGML backends and WanDirectDiT.Predict on the direct cpu and cuda backends, over synthetic DiT checkpoints
/// (<see cref="Fixture"/>), one file per lane (backend, runtime identifier and device: Fixtures/Wan/LegacyGoldens/*.json) in
/// <see cref="MiniMaxH3ImageGoldens"/>' format. The cases cover the three input widths (Wan 2.1 / A14B T2V's 16 channels, A14B
/// I2V's 36, TI2V-5B's 48), the matrix formats the published checkpoints use (F32, F16, Q8_0, Q4_K, with F16 or F32 vectors),
/// a uniform timestep and TI2V's two-segment modulation (the first latent frame's tokens at t = 0), and the zero-padded
/// 512-row text the cross-attention reads.
/// </summary>
internal static class WanDenoiserGoldens
{
    internal const string ResourcePrefix = "InferenceWeb.Tests.Fixtures.Wan.LegacyGoldens.";

    /// <summary>A synthetic DiT: its input and output latent channels, its matrices' format and its vectors' (biases, norms,
    /// modulation).</summary>
    internal sealed record Fixture(string Name, int InChannels, int OutChannels, SyntheticGguf.GgmlType Matrices,
        SyntheticGguf.GgmlType Vectors)
    {
        internal const int Dim = 256, Ff = 512, Layers = 2, TextDim = 4096, FreqDim = 256, TextRows = 512;

        /// <summary>The GGUF the case runs on, written deterministically from the tensors' names. <paramref name="adjust"/>
        /// (tests) changes a generated tensor's values before it is written: (name, values) to the values written.</summary>
        internal void Write(string path, Func<string, float[], float[]> adjust = null)
        {
            var tensors = new List<SyntheticGguf.Tensor>();
            void Matrix(string name, int ne0, int ne1, float scale)
            {
                tensors.Add(Matrices is SyntheticGguf.GgmlType.Q4_K
                    ? SyntheticGguf.Blocks(name, Matrices, scale, ne0, ne1)
                    : With(SyntheticGguf.Gen(name, scale, ne0, ne1), Matrices));
            }
            void Vector(string name, float center, float scale, params int[] dims) =>
                tensors.Add(With(SyntheticGguf.GenAround(name, center, scale, dims), Vectors));
            // The patch embedding is a 5-D conv kernel [kw, kh, kd, ic, oc]; the published GGUFs keep it F16 or F32.
            tensors.Add(With(SyntheticGguf.Gen("patch_embedding.weight", .08f, 2, 2, 1, InChannels, Dim),
                Matrices == SyntheticGguf.GgmlType.F32 ? SyntheticGguf.GgmlType.F32 : SyntheticGguf.GgmlType.F16));
            Vector("patch_embedding.bias", 0f, .02f, Dim);
            Matrix("text_embedding.0.weight", TextDim, Dim, .02f);
            Vector("text_embedding.0.bias", 0f, .02f, Dim);
            Matrix("text_embedding.2.weight", Dim, Dim, .06f);
            Vector("text_embedding.2.bias", 0f, .02f, Dim);
            Matrix("time_embedding.0.weight", FreqDim, Dim, .06f);
            Vector("time_embedding.0.bias", 0f, .02f, Dim);
            Matrix("time_embedding.2.weight", Dim, Dim, .06f);
            Vector("time_embedding.2.bias", 0f, .02f, Dim);
            Matrix("time_projection.1.weight", Dim, 6 * Dim, .06f);
            Vector("time_projection.1.bias", 0f, .02f, 6 * Dim);
            Matrix("head.head.weight", Dim, OutChannels * 4, .06f);
            Vector("head.head.bias", 0f, .02f, OutChannels * 4);
            Vector("head.modulation", 0f, .1f, Dim, 2, 1);
            for (int l = 0; l < Layers; l++)
            {
                string p = $"blocks.{l}.";
                Vector(p + "modulation", 0f, .1f, Dim, 6, 1);
                foreach (string attn in new[] { "self_attn", "cross_attn" })
                {
                    foreach (string m in new[] { "q", "k", "v", "o" })
                    {
                        Matrix($"{p}{attn}.{m}.weight", Dim, Dim, .06f);
                        Vector($"{p}{attn}.{m}.bias", 0f, .02f, Dim);
                    }
                    Vector($"{p}{attn}.norm_q.weight", 1f, .1f, Dim);
                    Vector($"{p}{attn}.norm_k.weight", 1f, .1f, Dim);
                }
                Vector(p + "norm3.weight", 1f, .1f, Dim);
                Vector(p + "norm3.bias", 0f, .02f, Dim);
                Matrix(p + "ffn.0.weight", Dim, Ff, .06f);
                Vector(p + "ffn.0.bias", 0f, .02f, Ff);
                Matrix(p + "ffn.2.weight", Ff, Dim, .04f);
                Vector(p + "ffn.2.bias", 0f, .02f, Dim);
            }
            if (adjust != null)
                foreach (SyntheticGguf.Tensor t in tensors)
                    if (t.Data != null) t.Data = adjust(t.Name, t.Data);
            SyntheticGguf.Write(path, new List<SyntheticGguf.Kv> { new SyntheticGguf.Str { Key = "general.architecture", V = "wan" } }, tensors);
        }

        private static SyntheticGguf.Tensor With(SyntheticGguf.Tensor t, SyntheticGguf.GgmlType type)
        {
            t.Type = type;
            return t;
        }
    }

    internal static readonly Fixture[] Fixtures =
    {
        new("t2v-f32", 16, 16, SyntheticGguf.GgmlType.F32, SyntheticGguf.GgmlType.F32),
        new("t2v-f16", 16, 16, SyntheticGguf.GgmlType.F16, SyntheticGguf.GgmlType.F32),
        new("ti2v-q8_0", 48, 48, SyntheticGguf.GgmlType.Q8_0, SyntheticGguf.GgmlType.F16),
        new("i2v-q4_k", 36, 16, SyntheticGguf.GgmlType.Q4_K, SyntheticGguf.GgmlType.F32),
    };

    /// <summary>One frozen step: a fixture, its latent grid (frames, rows, columns of latent cells), its timestep, and the first
    /// tokens' own timestep (TI2V image-to-video: the conditioning frame's tokens at <see cref="Timestep0"/>), none when
    /// <see cref="Seq0"/> is 0.</summary>
    internal sealed record StepCase(string Name, string FixtureName, float Timestep, int Seq0 = 0, float Timestep0 = 0f)
    {
        internal const int LatentFrames = 2, LatentHeight = 8, LatentWidth = 8, TextTokens = 23;
        internal const int HLen = LatentHeight / 2, WLen = LatentWidth / 2, Seq = LatentFrames * HLen * WLen;

        internal Fixture Fixture => Fixtures.Single(f => f.Name == FixtureName);
        internal int InTok => Fixture.InChannels * 4;
        internal int OutTok => Fixture.OutChannels * 4;

        /// <summary>The patchified latent tokens [InTok, Seq].</summary>
        internal float[] Tokens => Wave((long)InTok * Seq, .173f, Timestep * .001f, MathF.Sin);

        /// <summary>The UMT5 conditioning [4096, 512]: <see cref="TextTokens"/> rows, the rest zero (Wan pads with zeros).</summary>
        internal float[] Context
        {
            get
            {
                var c = new float[(long)Fixture.TextDim * Fixture.TextRows];
                float[] rows = Wave((long)Fixture.TextDim * TextTokens, .0717f, 1f, MathF.Cos);
                Array.Copy(rows, c, rows.Length);
                return c;
            }
        }

        private static float[] Wave(long count, float step, float phase, Func<float, float> f)
        {
            var v = new float[count];
            for (long i = 0; i < count; i++) v[i] = f(i * step + phase) * .8f;
            return v;
        }
    }

    internal static readonly StepCase[] Cases =
    {
        new("t2v-f32-t937", "t2v-f32", 937f),
        new("t2v-f16-t500", "t2v-f16", 500f),
        new("ti2v-q8_0-t999", "ti2v-q8_0", 999f),
        new("ti2v-q8_0-seq0-t625", "ti2v-q8_0", 625f, Seq0: StepCase.HLen * StepCase.WLen, Timestep0: 0f),
        new("i2v-q4_k-t875", "i2v-q4_k", 875f),
    };

    // ---------------------------------------------------------------- lanes

    /// <summary>The lane a backend runs on here (<see cref="MiniMaxH3VideoGoldens.LaneKey"/>).</summary>
    internal static string LaneKey(BackendType backend) => MiniMaxH3VideoGoldens.LaneKey(backend);

    // ---------------------------------------------------------------- the store

    /// <summary>A frozen case on one lane: the fixture it ran on, its velocity, and whether the runtime gave its bytes there.</summary>
    internal sealed record Case(string Lane, string FixtureSha256, bool RuntimeBitExact, Frozen Velocity);

    private static readonly Lazy<Dictionary<string, Dictionary<string, Case>>> s_lanes = new(Load);

    private static Dictionary<string, Dictionary<string, Case>> Load()
    {
        var lanes = new Dictionary<string, Dictionary<string, Case>>(StringComparer.Ordinal);
        var asm = typeof(WanDenoiserGoldens).Assembly;
        foreach (string name in asm.GetManifestResourceNames().Where(n => n.StartsWith(ResourcePrefix, StringComparison.Ordinal)))
        {
            using Stream s = asm.GetManifestResourceStream(name)!;
            using JsonDocument doc = JsonDocument.Parse(s);
            string lane = doc.RootElement.GetProperty("lane").GetString();
            var cases = new Dictionary<string, Case>(StringComparer.Ordinal);
            foreach (JsonProperty c in doc.RootElement.GetProperty("cases").EnumerateObject())
                cases[c.Name] = new Case(lane, c.Value.GetProperty("fixtureSha256").GetString(),
                    c.Value.GetProperty("runtimeBitExact").GetBoolean(), Frozen.FromJson(c.Value.GetProperty("velocity")));
            lanes[lane] = cases;
        }
        return lanes;
    }

    internal static IReadOnlyCollection<string> Lanes => s_lanes.Value.Keys;

    /// <summary>Every lane's frozen <paramref name="caseName"/> made from the fixture bytes <paramref name="fixtureSha256"/>.</summary>
    internal static IEnumerable<Case> Everywhere(string caseName, string fixtureSha256) =>
        s_lanes.Value.OrderBy(kv => kv.Key, StringComparer.Ordinal)
            .Select(kv => kv.Value.TryGetValue(caseName, out Case c) && c.FixtureSha256 == fixtureSha256 ? c : null)
            .Where(c => c != null);

    /// <summary>The largest sampled difference of <paramref name="got"/> from <paramref name="frozen"/>, over its largest value.</summary>
    internal static double SampledRelative(Frozen frozen, float[] got) => MiniMaxH3VideoGoldens.SampledRelative(frozen, got);

    /// <summary>A lane's file of frozen cases.</summary>
    internal static string ToJson(string lane, string implementation, IReadOnlyDictionary<string, Case> cases)
    {
        var root = new System.Text.Json.Nodes.JsonObject { ["lane"] = lane, ["implementation"] = implementation };
        var all = new System.Text.Json.Nodes.JsonObject();
        foreach (var (name, c) in cases)
            all[name] = new System.Text.Json.Nodes.JsonObject
            {
                ["fixtureSha256"] = c.FixtureSha256,
                ["runtimeBitExact"] = c.RuntimeBitExact,
                ["velocity"] = c.Velocity.ToJson(),
            };
        root["cases"] = all;
        return root.ToJsonString(new JsonSerializerOptions { WriteIndented = true });
    }
}
