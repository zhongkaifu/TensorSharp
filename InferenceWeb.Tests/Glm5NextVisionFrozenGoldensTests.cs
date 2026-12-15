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
/// the lanes' spread, and while the legacy exists its re-run against them (Bench) and its managed text path's dropped images.
/// </summary>
public sealed class Glm5NextVisionFrozenGoldensTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-vision-frozen-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    // ---------------------------------------------------------------- the legacy model (deleted with it)

    /// <summary>Runs one case on the legacy model (the class the <c>glm5next</c> descriptor builds today, its tower the
    /// managed <see cref="GlmNextVisionEncoder"/> it loads) and returns the fixtures' SHA-256s and the result.</summary>
    internal static (string TowerSha, string TextSha, Glm5NextVisionGoldens.Result Result) RunLegacy(
        Glm5NextVisionGoldens.CaseSpec spec, BackendType backend, string dir, int[] forced = null)
    {
        string tower = Glm5NextVisionGoldens.WriteTower(spec.Tower, dir);
        string text = Glm5NextVisionGoldens.WriteText(spec.Text, dir);
        // The native executor's ggml_cpu arithmetic follows its CPU pool's size, which a host-expert model elsewhere in the
        // process can leave overridden (Glm5NextFrozenGoldensTests.RunLegacy): back to the default before the load.
        if (backend != BackendType.Cpu)
        {
            try { TensorSharp.GGML.GgmlBasicOps.SetHostMoeThreads(0); }
            catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException) { }
        }
        using ModelBase model = GlmDsaArchitecture.CreateLegacyModel(text, backend);
        var legacy = Assert.IsType<GlmDsaModel>(model);
        ((IVisionCapableModel)model).LoadVisionEncoder(tower);
        Assert.NotNull(legacy.VisionEncoder);
        var arm = new Glm5NextVisionGoldens.Arm(model, legacy.VisionEncoder.Encode);
        return (MuseGlimmerGoldens.FileSha(tower), MuseGlimmerGoldens.FileSha(text), spec.Script(arm, forced));
    }

    private void Verify(BackendType backend, string caseName)
    {
        var spec = Glm5NextVisionGoldens.Spec(caseName);
        string lane = Glm5NextGoldens.LaneKey(backend);
        Glm5NextVisionGoldens.Case frozen = Glm5NextVisionGoldens.Find(caseName, lane);
        Assert.True(frozen != null, $"no frozen legacy {caseName} for {lane}");
        var (towerSha, textSha, result) = RunLegacy(spec, backend, _dir);
        Assert.Equal(frozen.TowerSha256, towerSha);
        Assert.Equal(frozen.TextSha256, textSha);
        Assert.Equal(frozen.Outputs.Length, result.Outputs.Count);
        bool bytes = frozen.Lane == lane;
        for (int i = 0; i < result.Outputs.Count; i++)
        {
            var (l2, max) = MuseGlimmerGoldens.Distance(frozen.Outputs[i].Values, result.Outputs[i]);
            if (bytes)
                Assert.True(frozen.Outputs[i].Sha256 == MuseGlimmerGoldens.Sha(result.Outputs[i]),
                    $"{caseName} output {i}: not the bytes frozen on {lane} (relL2 {l2:E3})");
            else
                Assert.True(l2 <= Glm5NextFrozenGoldensTests.CrossDeviceBound && max <= Glm5NextFrozenGoldensTests.CrossDeviceBound,
                    $"{caseName} output {i}: relL2 {l2:E3} from the outputs frozen on {frozen.Lane}");
        }
        if (frozen.Tokens != null) Assert.Equal(frozen.Tokens, result.Tokens);
        output.WriteLine($"{caseName} on {lane}: {result.Outputs.Count} outputs {(bytes ? "byte for byte the frozen ones" : $"within {Glm5NextFrozenGoldensTests.CrossDeviceBound:E1} of {frozen.Lane}'s")}");
    }

    public static TheoryData<string> CasesOn(string backendName)
    {
        BackendType backend = Glm5NextGoldens.BackendTypeOf(backendName);
        var data = new TheoryData<string>();
        foreach (string name in Glm5NextVisionGoldens.RequiredNames(backend)) data.Add(name);
        return data;
    }

    /// <summary>The legacy encoder's managed path (<c>--backend cpu</c>) reproduces its frozen tower rows byte for byte (Bench,
    /// as S0's self-checks: run by eng/validation/freeze-glm5next-vision-goldens.sh). Goes with the legacy.</summary>
    [Trait("Category", "Bench")]
    [Theory]
    [MemberData(nameof(CasesOn), "cpu")]
    public void LegacyOnTheManagedBackendReproducesItsFrozenVisionOutputs(string caseName) => Verify(BackendType.Cpu, caseName);

    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(CasesOn), "ggml_cpu")]
    public void LegacyOnGgmlCpuReproducesItsFrozenVisionOutputs(string caseName) => Verify(BackendType.GgmlCpu, caseName);

    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(CasesOn), "ggml_metal")]
    public void LegacyOnGgmlMetalReproducesItsFrozenVisionOutputs(string caseName) => Verify(BackendType.GgmlMetal, caseName);

    /// <summary>
    /// The legacy's managed text path (<c>--backend cpu</c>) drops image rows: it prints "glm5next vision requires the native
    /// executor" and answers the placeholders' own embeddings, bit for bit what it answers with no image queued. So the legacy
    /// has no image answers on that lane, and the runtime's managed answers are held to the frozen ggml_cpu lane (a new lane).
    /// Goes with the legacy.
    /// </summary>
    [Fact]
    public void LegacyManagedTextPathDropsImages()
    {
        var spec = Glm5NextVisionGoldens.Spec("g5n-vis-f32/image");
        var (_, _, withImage) = RunLegacy(spec, BackendType.Cpu, _dir);
        using ModelBase model = GlmDsaArchitecture.CreateLegacyModel(Glm5NextVisionGoldens.WriteText(spec.Text, _dir), BackendType.Cpu);
        Assert.IsType<GlmDsaModel>(model);
        var plain = spec.Script(new Glm5NextVisionGoldens.Arm(model, null, QueueImages: false), withImage.Tokens);
        Assert.Equal(withImage.Outputs.Count, plain.Outputs.Count);
        for (int i = 0; i < plain.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(plain.Outputs[i]) == MuseGlimmerGoldens.Sha(withImage.Outputs[i]),
                $"output {i}: the managed legacy's answer with an image differs from its answer without one");
        output.WriteLine($"the legacy's managed text path answered {plain.Outputs.Count} outputs with the image dropped (bit for bit its text-only answers)");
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

/// <summary>
/// Writes <see cref="Glm5NextVisionGoldens"/>' files: every case on the legacy model on each lane this process can run
/// (TS_TEST_FREEZE_GLM5NEXT_BACKENDS, a comma list, else the managed backend and the pinned GGML backend), twice each (the two
/// runs must agree byte for byte), merged into the lane's file in the directory TS_TEST_FREEZE_GLM5NEXT_VISION_GOLDENS names
/// (Fixtures/Glm5Next/LegacyVisionGoldens). The legacy's defaults are frozen: the writer refuses to run with any TS_GLM_*
/// variable or MAX_CONTEXT set. Driven by eng/validation/freeze-glm5next-vision-goldens.sh; goes with the legacy code.
/// </summary>
[Trait("Category", "Bench")]
public sealed class Glm5NextVisionGoldenWriterTests(ITestOutputHelper output)
{
    private const string OutEnv = "TS_TEST_FREEZE_GLM5NEXT_VISION_GOLDENS";

    [Glm5NextFreezeFact(OutEnv)]
    public void FreezeTheLegacyVisionOutputs()
    {
        var set = Environment.GetEnvironmentVariables().Keys.Cast<string>()
            .Where(k => k.StartsWith("TS_GLM_", StringComparison.Ordinal) || k is "MAX_CONTEXT" or "TS_PREFILL_CHUNK" or "TS_CPU_MOE_THREADS")
            .ToArray();
        Assert.True(set.Length == 0, $"the freeze records the legacy's defaults; unset {string.Join(", ", set)}");
        string outDir = Environment.GetEnvironmentVariable(OutEnv);
        string scratch = Path.Combine(Path.GetTempPath(), "ts-glm5next-vision-freeze-" + Guid.NewGuid().ToString("N"));
        try
        {
            string list = Environment.GetEnvironmentVariable("TS_TEST_FREEZE_GLM5NEXT_BACKENDS");
            IEnumerable<BackendType> backends = string.IsNullOrWhiteSpace(list)
                ? new[] { BackendType.Cpu, TestGates.PinnedGgmlBackend }
                : list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(Glm5NextGoldens.BackendTypeOf);
            foreach (BackendType backend in backends)
            {
                string lane = Glm5NextGoldens.LaneKey(backend);
                string path = Path.Combine(outDir, MuseGlimmerGoldens.FileName(lane));
                JsonObject cases = File.Exists(path)
                    ? (JsonObject)JsonNode.Parse(File.ReadAllText(path))!["cases"]!.DeepClone()
                    : new JsonObject();
                int written = 0;
                foreach (var spec in Glm5NextVisionGoldens.Cases.Where(c => c.LegacyRunsOn(backend)))
                {
                    var watch = System.Diagnostics.Stopwatch.StartNew();
                    var (towerSha, textSha, first) = Glm5NextVisionFrozenGoldensTests.RunLegacy(spec, backend, scratch);
                    var (_, _, second) = Glm5NextVisionFrozenGoldensTests.RunLegacy(spec, backend, scratch);
                    Assert.Equal(first.Outputs.Count, second.Outputs.Count);
                    for (int i = 0; i < first.Outputs.Count; i++)
                        Assert.True(MuseGlimmerGoldens.Sha(first.Outputs[i]) == MuseGlimmerGoldens.Sha(second.Outputs[i]),
                            $"{lane} {spec.Name} output {i}: two legacy runs differ (relL2 {MuseGlimmerGoldens.Distance(first.Outputs[i], second.Outputs[i]).RelL2:E3}), so the lane cannot be frozen byte for byte");
                    Assert.Equal(first.Tokens, second.Tokens);
                    cases[spec.Name] = Glm5NextVisionGoldens.CaseJson(towerSha, textSha, first);
                    written++;
                    output.WriteLine($"{lane} {spec.Name}: {first.Outputs.Count} outputs, repeatable, {watch.Elapsed.TotalSeconds:F1} s for both runs" +
                        (first.Tokens == null ? "" : $"; tokens {string.Join(",", first.Tokens)}"));
                }
                if (written == 0) continue;
                var sorted = new JsonObject();
                foreach (var (key, value) in cases.OrderBy(kv => kv.Key, StringComparer.Ordinal).ToList())
                    sorted[key] = value!.DeepClone();
                var file = new JsonObject
                {
                    ["lane"] = lane,
                    ["about"] = "The legacy GLM-5.3-Flash (glm5next) model's image path on the synthetic fixtures, frozen on this lane in stage S7 " +
                        "of the unified-runtime migration (InferenceWeb.Tests/Glm5NextVisionGoldens.cs reads them; docs/design/glm53flash-unified.md).",
                    ["producer"] = "GlmDsaModel + GlmNextVisionEncoder (legacy): " + (backend == BackendType.Cpu
                        ? "the encoder's managed per-block path (the managed text path drops images: no answers on this lane)"
                        : "the encoder's one-graph blocks (TSGgml_GlmVisionEncoderF32) and op-by-op merger, rows queued into the native executor"),
                    ["provenance"] = Environment.GetEnvironmentVariable("TS_TEST_FREEZE_PROVENANCE") ?? "",
                    ["frozenUtc"] = DateTime.UtcNow.ToString("O"),
                    ["cases"] = sorted,
                };
                File.WriteAllText(path, file.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
                output.WriteLine($"wrote {written} cases into {path}");
            }
        }
        finally
        {
            try { Directory.Delete(scratch, recursive: true); } catch (IOException) { }
        }
    }
}
