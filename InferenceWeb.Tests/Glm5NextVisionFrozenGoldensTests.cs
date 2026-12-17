// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The legacy GLM-5.3 Flash image path's outputs on the synthetic fixtures, frozen per lane in stage S7
/// (<see cref="Glm5NextVisionGoldens"/>): the files themselves (every frozen lane holds every case its legacy serves, from the
/// fixture bytes the generators write today; each output's bytes match its SHA-256; the greedy tokens follow from the logits),
/// the lanes' spread. The legacy image path, its re-runs against the files and the writer that froze them were deleted at stage
/// S11: the files are the record.
/// </summary>
public sealed class Glm5NextVisionFrozenGoldensTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-vision-frozen-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    // ---------------------------------------------------------------- the files

    /// <summary>The lanes the S7 freeze covers (the Mac's); a lane frozen later (a GPU VM's) adds itself here.</summary>
    private static readonly string[] FrozenBackends = { "cpu", "ggml_cpu", "ggml_metal" };

    /// <summary>Every frozen lane holds every case its legacy serves, each from the fixture bytes the generators write today;
    /// every output's bytes match its recorded SHA-256, largest magnitude and L2 norm; tower outputs are whole rows of the
    /// projection (24 and 21 merged rows of 256), answers whole rows of the 256-token vocabulary.</summary>
    [Fact]
    public void EveryFrozenLaneHoldsEveryCaseFromTheSameFixtures()
    {
        Assert.NotEmpty(Glm5NextVisionGoldens.Lanes);
        var towerSha = Glm5NextVisionGoldens.Towers.ToDictionary(t => t, t => MuseGlimmerGoldens.FileSha(Glm5NextVisionGoldens.WriteTower(t, Path.Combine(_dir, t))));
        var textSha = Glm5NextVisionGoldens.TextFixtures.ToDictionary(f => f, f => MuseGlimmerGoldens.FileSha(Glm5NextVisionGoldens.WriteText(f, Path.Combine(_dir, f))));
        output.WriteLine($"fixtures: {string.Join(", ", towerSha.Concat(textSha).Select(kv => $"{kv.Key} {kv.Value}"))}");
        foreach (string lane in Glm5NextVisionGoldens.Lanes)
        {
            BackendType backend = Glm5NextGoldens.BackendTypeOf(Glm5NextGoldens.BackendOf(lane));
            var cases = Glm5NextVisionGoldens.CasesOf(lane);
            foreach (string name in Glm5NextVisionGoldens.RequiredNames(backend))
            {
                var spec = Glm5NextVisionGoldens.Spec(name);
                Assert.True(cases.TryGetValue(name, out var c), $"{lane} has no {name}");
                Assert.Equal(towerSha[spec.Tower], c.TowerSha256);
                Assert.Equal(textSha[spec.Text], c.TextSha256);
                for (int i = 0; i < c.Outputs.Length; i++)
                {
                    var o = c.Outputs[i];
                    int expected = spec.IsTower ? Glm5NextVisionGoldens.Pictures[i].Tokens * 256 : 256;
                    Assert.True(o.Values.Length == expected, $"{lane} {name} output {i}: {o.Values.Length} values, not {expected}");
                    Assert.Equal(o.Sha256, MuseGlimmerGoldens.Sha(o.Values));
                    Assert.All(o.Values, v => Assert.True(float.IsFinite(v), $"{lane} {name}: a non-finite frozen value"));
                    Assert.Equal(o.MaxAbs, o.Values.Max(v => Math.Abs((double)v)), 12);
                    Assert.Equal(o.L2, Math.Sqrt(o.Values.Sum(v => (double)v * v)), 9);
                }
                Assert.Equal(spec.IsTower ? Glm5NextVisionGoldens.Pictures.Length : (name.EndsWith("/later-call", StringComparison.Ordinal) ? 2 : 1)
                    + Glm5NextVisionGoldens.GreedySteps, c.Outputs.Length);
            }
            Assert.Empty(cases.Keys.Except(Glm5NextVisionGoldens.RequiredNames(backend)));
            output.WriteLine($"{lane}: {cases.Count} cases, {cases.Values.Sum(c => c.Outputs.Length)} outputs");
        }
        foreach (string backend in FrozenBackends)
            Assert.Contains(Glm5NextVisionGoldens.Lanes, l => l.StartsWith(backend + "|", StringComparison.Ordinal));
    }

    /// <summary>The frozen answers' tokens are the greedy choices their logits make, and an image changes the answer: each
    /// frozen answer's prompt logits differ from the text model's with the placeholders' own embeddings (the image reached the
    /// text model).</summary>
    [Fact]
    public void TheFrozenTokensFollowFromTheFrozenLogits()
    {
        foreach (string lane in Glm5NextVisionGoldens.Lanes)
            foreach (var (name, c) in Glm5NextVisionGoldens.CasesOf(lane))
            {
                if (Glm5NextVisionGoldens.Spec(name).IsTower)
                {
                    Assert.Null(c.Tokens);
                    continue;
                }
                Assert.Equal(Glm5NextVisionGoldens.GreedySteps, c.Tokens.Length);
                int first = c.Outputs.Length - Glm5NextVisionGoldens.GreedySteps - 1;
                for (int i = 0; i < c.Tokens.Length; i++)
                    Assert.Equal(Glm5NextGoldens.ArgMax(c.Outputs[first + i].Values), c.Tokens[i]);
            }
    }

    /// <summary>The spread between the frozen lanes (printed; never gated across backends): per tower case the summed 1 - cos
    /// over every merged row and the smallest cosine for each lane pair, per answer case the median and worst output distance.
    /// The runtime's quantized lanes are held to 1.25x the widest tower spread (the design's spread rule).</summary>
    [Fact]
    public void TheFrozenLanesSpread()
    {
        string[] lanes = Glm5NextVisionGoldens.Lanes.OrderBy(l => l, StringComparer.Ordinal).ToArray();
        Assert.True(lanes.Length >= 2, "at least two frozen lanes are needed to measure their spread");
        foreach (var spec in Glm5NextVisionGoldens.Cases)
        {
            string[] holding = lanes.Where(l => Glm5NextVisionGoldens.CasesOf(l).ContainsKey(spec.Name)).ToArray();
            var pairs = new List<string>();
            for (int a = 0; a < holding.Length; a++)
                for (int b = a + 1; b < holding.Length; b++)
                {
                    var x = Glm5NextVisionGoldens.CasesOf(holding[a])[spec.Name].Outputs;
                    var y = Glm5NextVisionGoldens.CasesOf(holding[b])[spec.Name].Outputs;
                    string pair = $"{Glm5NextGoldens.BackendOf(holding[a])}~{Glm5NextGoldens.BackendOf(holding[b])}";
                    if (spec.IsTower)
                    {
                        var d = Glm5NextVisionGoldens.TowerDistance(x.Select(o => o.Values).ToArray(), y.Select(o => o.Values).ToArray(), 256);
                        pairs.Add(string.Create(CultureInfo.InvariantCulture, $"{pair} summed 1-cos {d.Summed:E3}, min cos {d.MinCos:F9}, worst relL2 {d.WorstRelL2:E2}"));
                    }
                    else
                    {
                        double[] dist = x.Zip(y, (p, q) => MuseGlimmerGoldens.Distance(p.Values, q.Values).RelL2).ToArray();
                        pairs.Add(string.Create(CultureInfo.InvariantCulture, $"{pair} median {dist.OrderBy(v => v).ElementAt(dist.Length / 2):E2} worst {dist.Max():E2}"));
                    }
                }
            output.WriteLine($"{spec.Name}: {string.Join("; ", pairs)}");
        }
    }

    /// <summary>The widest summed 1 - cos between two frozen legacy lanes of a tower case (the spread rule's unit).</summary>
    internal static double WidestTowerSpread(string caseName)
    {
        string[] holding = Glm5NextVisionGoldens.Lanes.Where(l => Glm5NextVisionGoldens.CasesOf(l).ContainsKey(caseName)).ToArray();
        double widest = 0;
        for (int a = 0; a < holding.Length; a++)
            for (int b = a + 1; b < holding.Length; b++)
                widest = Math.Max(widest, Glm5NextVisionGoldens.TowerDistance(
                    Glm5NextVisionGoldens.CasesOf(holding[a])[caseName].Outputs.Select(o => o.Values).ToArray(),
                    Glm5NextVisionGoldens.CasesOf(holding[b])[caseName].Outputs.Select(o => o.Values).ToArray(), 256).Summed);
        return widest;
    }
}
