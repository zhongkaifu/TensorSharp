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
using TensorSharp;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The legacy DeepSeek V4 / V4.1 models' outputs on the synthetic fixtures, frozen per lane in stage S0 of the unified-runtime
/// migration (<see cref="DeepSeekGoldens"/>, docs/design/deepseek-unified.md section 5) before the legacy models were deleted
/// (stage S11). The runtime family is held to these files (<see cref="DeepSeek41RuntimeGoldensTests"/>); this class holds the files
/// themselves: every frozen lane holds every case from the fixtures the generators write today, and the lanes' own spreads (the
/// bounds the runtime's gates derive from). Nothing here skips for a missing file: the fixtures are written in process.
/// </summary>
public sealed class DeepSeekFrozenGoldensTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>
    /// On a device whose lane was never frozen, the bound on every output's relative L2 distance (and largest difference over the
    /// largest frozen value) from the same backend's lane on another device. Provisional: legacy's own chunking spread on the
    /// Q8_0 fixtures is 2.2-2.7e-2 on ggml_cpu (<see cref="TheChunkingAndYocoSpreadsOfEachLane"/>); it is replaced by the measured
    /// cross-device spread once a backend is frozen on two devices (<see cref="TheFrozenLanesSpread"/> checks same-backend pairs).
    /// </summary>
    internal const double CrossDeviceBound = 3e-2;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv4-frozen-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static DeepSeekGoldens.CaseSpec Spec(string name) => DeepSeekGoldens.Cases.Single(c => c.Name == name);

    // ---------------------------------------------------------------- the files

    /// <summary>The lanes the freeze covers: the Mac's, then the A40 VM's (2026-12-03).</summary>
    private static readonly string[] FrozenBackends = { "cpu", "ggml_cpu", "ggml_metal", "ggml_cuda", "ggml_vulkan", "cuda" };

    /// <summary>Every frozen lane holds every case its backend serves (and on GGML every V4.1 case again under YOCO's default),
    /// each from the fixture and drafter bytes the generators write today; the Mac lanes are all there.</summary>
    [Fact]
    public void EveryFrozenLaneHoldsEveryCaseFromTheSameFixtures()
    {
        Assert.NotEmpty(DeepSeekGoldens.Lanes);
        Directory.CreateDirectory(_dir);
        var shas = DeepSeekGoldens.Fixtures.ToDictionary(f => f, f => MuseGlimmerGoldens.FileSha(DeepSeekGoldens.WriteFixture(f, Path.Combine(_dir, f))));
        var drafterShas = DeepSeekGoldens.DrafterLayouts.ToDictionary(d => d,
            d => MuseGlimmerGoldens.FileSha(DeepSeekGoldens.WriteDrafter(Path.Combine(_dir, "drafter-" + d), d)));
        output.WriteLine($"fixtures: {string.Join(", ", shas.Select(kv => $"{kv.Key} {kv.Value}"))}; drafters " +
            string.Join(", ", drafterShas.Select(kv => $"{kv.Key} {kv.Value}")));
        foreach (string lane in DeepSeekGoldens.Lanes)
        {
            BackendType backend = DeepSeekGoldens.BackendTypeOf(DeepSeekGoldens.BackendOf(lane));
            var cases = DeepSeekGoldens.CasesOf(lane);
            foreach (string name in DeepSeekGoldens.RequiredNames(backend))
            {
                var spec = Spec(name.Split('@')[0]);
                Assert.True(cases.TryGetValue(name, out var c), $"{lane} has no {name}");
                Assert.Equal(shas[spec.Fixture], c.FixtureSha256);
                Assert.Equal(spec.Drafter ? drafterShas[spec.DrafterLayout] : null, c.DrafterSha256);
                Assert.Equal(DeepSeekGoldens.CaseKvDtype.ToString(), c.KvDtype);
                Assert.All(c.Outputs, o => Assert.Equal(256, o.Values.Length));
            }
            output.WriteLine($"{lane}: {cases.Count} cases, {cases.Values.Sum(c => c.Outputs.Length)} outputs");
        }
        foreach (string backend in FrozenBackends)
            Assert.Contains(DeepSeekGoldens.Lanes, l => l.StartsWith(backend + "|", StringComparison.Ordinal));
    }

    /// <summary>The spread between frozen lanes, printed per case (worst pairwise distance per backend pair, the largest logit,
    /// the outputs whose argmax every lane shares). Lanes of different backends are not held to each other (each backend rounds
    /// its own way; the record is in docs/design/deepseek-unified.md section 6.1); two lanes of one backend on different devices
    /// must agree within half of <see cref="CrossDeviceBound"/>, the bound an unfrozen device of that backend is held to.</summary>
    [Fact]
    public void TheFrozenLanesSpread()
    {
        string[] lanes = DeepSeekGoldens.Lanes.OrderBy(l => l, StringComparer.Ordinal).ToArray();
        Assert.True(lanes.Length >= 2, "at least two frozen lanes are needed to measure their spread");
        double worstSameBackend = 0;
        foreach (var spec in DeepSeekGoldens.Cases)
        {
            string[] holding = lanes.Where(l => DeepSeekGoldens.CasesOf(l).ContainsKey(spec.Name)).ToArray();
            if (holding.Length < 2)
            {
                output.WriteLine($"{spec.Name}: frozen on {holding.Length} lane only");
                continue;
            }
            int outputs = DeepSeekGoldens.CasesOf(holding[0])[spec.Name].Outputs.Length, sameArgmax = 0;
            var pairs = new List<string>();
            for (int a = 0; a < holding.Length; a++)
                for (int b = a + 1; b < holding.Length; b++)
                {
                    var (l2, max) = Worst(DeepSeekGoldens.CasesOf(holding[a])[spec.Name].Outputs, DeepSeekGoldens.CasesOf(holding[b])[spec.Name].Outputs);
                    var median = Median(DeepSeekGoldens.CasesOf(holding[a])[spec.Name].Outputs, DeepSeekGoldens.CasesOf(holding[b])[spec.Name].Outputs);
                    pairs.Add($"{DeepSeekGoldens.BackendOf(holding[a])}~{DeepSeekGoldens.BackendOf(holding[b])} median {median:E2} worst {Math.Max(l2, max):E2}");
                    if (DeepSeekGoldens.BackendOf(holding[a]) == DeepSeekGoldens.BackendOf(holding[b]))
                        worstSameBackend = Math.Max(worstSameBackend, Math.Max(l2, max));
                }
            for (int o = 0; o < outputs; o++)
                if (holding.Select(l => DeepSeekGoldens.ArgMax(DeepSeekGoldens.CasesOf(l)[spec.Name].Outputs[o].Values)).Distinct().Count() == 1)
                    sameArgmax++;
            double maxAbs = DeepSeekGoldens.CasesOf(holding[0])[spec.Name].Outputs.Max(x => x.MaxAbs);
            output.WriteLine($"{spec.Name}: {outputs} outputs, largest |logit| {maxAbs:F3}, argmax shared {sameArgmax}/{outputs}; {string.Join("; ", pairs)}");
        }
        output.WriteLine($"lanes: {string.Join("; ", lanes)}; worst same-backend distance {worstSameBackend:E3} (bound {CrossDeviceBound:E1})");
        Assert.True(worstSameBackend <= CrossDeviceBound / 2,
            $"two devices of one backend are {worstSameBackend:E3} apart, too close to the bound {CrossDeviceBound:E1} an unfrozen device is held to");
    }

    private static double Median(MuseGlimmerGoldens.Frozen[] want, MuseGlimmerGoldens.Frozen[] got)
    {
        var d = want.Zip(got, (a, b) => MuseGlimmerGoldens.Distance(a.Values, b.Values).RelL2).OrderBy(x => x).ToArray();
        return d[d.Length / 2];
    }

    /// <summary>
    /// The legacy's own chunking and YOCO spreads per lane, from the frozen files (no model runs): the long prompt in one call
    /// against the same tokens in uneven calls and in micro-batch-aligned calls (the prompt's last logits and the decode steps
    /// after it), and V4.1's default YOCO against exact. Later stages' bounds derive from these. The legacy promised aligned calls
    /// equal one call bit for bit on ggml_cpu, which its ggml_cpu lanes still show (checked).
    /// </summary>
    [Fact]
    public void TheChunkingAndYocoSpreadsOfEachLane()
    {
        foreach (string lane in DeepSeekGoldens.Lanes.OrderBy(l => l, StringComparer.Ordinal))
        {
            var cases = DeepSeekGoldens.CasesOf(lane);
            foreach (string fixture in DeepSeekGoldens.Fixtures)
            {
                foreach (string suffix in new[] { "", DeepSeekGoldens.YocoSuffix })
                {
                    if (!cases.TryGetValue($"{fixture}/sparse{suffix}", out var whole)) continue;
                    foreach (string variant in new[] { "steps-uneven", "steps-aligned" })
                    {
                        if (!cases.TryGetValue($"{fixture}/{variant}{suffix}", out var split)) continue;
                        // The cut calls' own outputs come first; align on the prompt's last call and the decode steps.
                        int skip = split.Outputs.Length - whole.Outputs.Length;
                        var (l2, max) = Worst(whole.Outputs, split.Outputs.Skip(skip).ToArray());
                        int bitEqual = whole.Outputs.Zip(split.Outputs.Skip(skip), (a, b) => a.Sha256 == b.Sha256 ? 1 : 0).Sum();
                        output.WriteLine($"{lane} {fixture}{suffix}: one call vs {variant}: worst relL2 {l2:E3}, largest difference {max:E3}, " +
                            $"{bitEqual}/{whole.Outputs.Length} outputs bit-equal");
                        if (variant == "steps-aligned" && DeepSeekGoldens.BackendOf(lane) == "ggml_cpu")
                            Assert.True(bitEqual == whole.Outputs.Length,
                                $"{lane} {fixture}{suffix}: micro-batch-aligned calls left different logits than one call");
                    }
                }
                foreach (var spec in DeepSeekGoldens.Cases.Where(c => c.Fixture == fixture))
                    if (cases.TryGetValue(spec.Name, out var exact) && cases.TryGetValue(spec.Name + DeepSeekGoldens.YocoSuffix, out var yoco))
                    {
                        var (l2, max) = Worst(exact.Outputs, yoco.Outputs);
                        output.WriteLine($"{lane} {spec.Name}: YOCO default vs exact: worst relL2 {l2:E3}, largest difference {max:E3}");
                    }
            }
        }
    }

    private static (double RelL2, double RelMax) Worst(MuseGlimmerGoldens.Frozen[] want, MuseGlimmerGoldens.Frozen[] got)
    {
        Assert.Equal(want.Length, got.Length);
        double l2 = 0, max = 0;
        for (int i = 0; i < want.Length; i++)
        {
            var (a, b) = MuseGlimmerGoldens.Distance(want[i].Values, got[i].Values);
            l2 = Math.Max(l2, a);
            max = Math.Max(max, b);
        }
        return (l2, max);
    }
}
