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
using System.Text.Json.Nodes;
using TensorSharp;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The legacy DeepSeek V4 / V4.1 models' outputs on the synthetic fixtures, frozen per lane in stage S0 of the unified-runtime
/// migration (<see cref="DeepSeekGoldens"/>, docs/design/deepseek-unified.md section 5). Until the deletion stage this holds the
/// legacy oracle still (byte for byte on the lane that froze it; within <see cref="CrossDeviceBound"/> of the same backend's
/// lane on another device; a backend never frozen fails), so no stage can move it under the runtime family; from the runtime
/// stages on, the runtime family is held to the same files. Nothing here skips for a missing file: the fixtures are written in
/// process and every lane the freeze covers must hold every case.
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

    // ---------------------------------------------------------------- the legacy model

    /// <summary>True when this process runs V4.1's GGML executor exact (<c>TS_DSV41_YOCO_KEEP=0</c>), false when as served by
    /// default (unset). Any other value is not a frozen variant.</summary>
    internal static bool ExactV41FromEnvironment()
    {
        string keep = Environment.GetEnvironmentVariable("TS_DSV41_YOCO_KEEP");
        Assert.True(keep is null or "0",
            $"TS_DSV41_YOCO_KEEP={keep}: the frozen V4.1 variants are exact (0) and the default (unset); unset it or set it to 0");
        return keep == "0";
    }

    /// <summary>The frozen name a case runs under in this process on <paramref name="backend"/>.</summary>
    internal static string VariantName(DeepSeekGoldens.CaseSpec spec, BackendType backend)
        => DeepSeekGoldens.HasYoco(backend) && spec.HasYocoVariant && !ExactV41FromEnvironment()
            ? spec.Name + DeepSeekGoldens.YocoSuffix
            : spec.Name;

    /// <summary>Runs one case on the legacy model (the class the architecture descriptor builds) and returns its fixture's and
    /// drafter's SHA-256 and its result.</summary>
    internal static (string FixtureSha, string DrafterSha, DeepSeekGoldens.Result Result) RunLegacy(
        DeepSeekGoldens.CaseSpec spec, BackendType backend, string dir)
    {
        var (sha, drafterSha, result, _) = RunLegacyCase(spec, backend, dir);
        return (sha, drafterSha, result);
    }

    /// <summary><see cref="RunLegacy"/> with the SHA-256 of the case's vision companion (null without one).</summary>
    internal static (string FixtureSha, string DrafterSha, DeepSeekGoldens.Result Result, string CompanionSha) RunLegacyCase(
        DeepSeekGoldens.CaseSpec spec, BackendType backend, string dir)
    {
        Directory.CreateDirectory(dir);
        string path = DeepSeekGoldens.WriteFixture(spec.Fixture, dir);
        string drafter = spec.Drafter ? DeepSeekGoldens.WriteDrafter(Path.Combine(dir, spec.DrafterLayout), spec.DrafterLayout) : null;
        string companion = spec.Companion is { } kind ? DeepSeekGoldens.WriteCompanion(kind, dir) : null;
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        // The legacy V4 drafter runs on ggml_cpu through its test seam (the shipped model drafts V4 on ggml_cuda only).
        DeepSeek4Model.V4DsparkOnGgmlCpuForTests.Value = drafter != null && !DeepSeekGoldens.IsV41(spec.Fixture);
        using ModelBase model = DeepSeekGoldens.IsV41(spec.Fixture)
            ? new DeepSeek41Model(path, backend, draftModelPath: drafter)
            : new DeepSeek4Model(path, backend, draftModelPath: drafter);
        Assert.Equal(DeepSeekGoldens.Architecture(spec.Fixture), model.Config.Architecture);
        using LegacyVision vision = companion != null ? LegacyVision.Attach((DeepSeek41Model)model, companion, backend) : null;
        return (MuseGlimmerGoldens.FileSha(path), drafter == null ? null : MuseGlimmerGoldens.FileSha(drafter), spec.Script(model),
            companion == null ? null : MuseGlimmerGoldens.FileSha(companion));
    }

    private void Verify(BackendType backend, DeepSeekGoldens.CaseSpec spec)
    {
        Assert.True(spec.RunsOn(backend), $"{spec.Name} does not run on {backend}");
        string lane = DeepSeekGoldens.LaneKey(backend);
        string name = VariantName(spec, backend);
        var (sha, drafterSha, result, companionSha) = RunLegacyCase(spec, backend, _dir);
        DeepSeekGoldens.Case frozen = DeepSeekGoldens.Find(name, lane);
        bool bytes = frozen != null && frozen.Lane == lane;
        output.WriteLine(DeepSeekGoldens.Check(frozen, name, sha, drafterSha, result, bytes, CrossDeviceBound, companionSha));
    }

    public static TheoryData<string> CasesOn(string backendName)
    {
        BackendType backend = DeepSeekGoldens.BackendTypeOf(backendName);
        var data = new TheoryData<string>();
        foreach (var c in DeepSeekGoldens.Cases.Where(c => c.RunsOn(backend))) data.Add(c.Name);
        return data;
    }

    public static TheoryData<string> V4CasesOnMetal()
    {
        var data = new TheoryData<string>();
        foreach (var c in DeepSeekGoldens.Cases.Where(c => !DeepSeekGoldens.IsV41(c.Fixture) && c.RunsOn(BackendType.GgmlMetal))) data.Add(c.Name);
        return data;
    }

    public static TheoryData<string> V41CasesOnMetal()
    {
        var data = new TheoryData<string>();
        foreach (var c in DeepSeekGoldens.Cases.Where(c => DeepSeekGoldens.IsV41(c.Fixture) && c.RunsOn(BackendType.GgmlMetal))) data.Add(c.Name);
        return data;
    }

    private static DeepSeekGoldens.CaseSpec Spec(string name) => DeepSeekGoldens.Cases.Single(c => c.Name == name);

    [Theory]
    [MemberData(nameof(CasesOn), "cpu")]
    public void LegacyOnTheManagedBackendReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.Cpu, Spec(caseName));

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(CasesOn), "ggml_cpu")]
    public void LegacyOnGgmlCpuReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.GgmlCpu, Spec(caseName));

    /// <summary>Legacy DeepSeek on ggml_metal keeps its managed side on a ggml_cpu context (the native engine opens Metal itself),
    /// so it runs in a process pinned to ggml_cpu, not to ggml_metal, and only on a Mac: a Bench test. V4.1 also needs
    /// <c>TS_DSV41_ALLOW_NON_CUDA_GPU=1</c>, which tests may not set. The freeze writer ran every case there twice in one process;
    /// this is the second process.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(V4CasesOnMetal))]
    public void LegacyV4OnGgmlMetalReproducesItsFrozenOutputs(string caseName)
    {
        Assert.True(OperatingSystem.IsMacOS(), "the ggml_metal lane runs on a Mac");
        Verify(BackendType.GgmlMetal, Spec(caseName));
    }

    /// <summary>See <see cref="LegacyV4OnGgmlMetalReproducesItsFrozenOutputs"/>; run with <c>TS_DSV41_ALLOW_NON_CUDA_GPU=1</c>.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(V41CasesOnMetal))]
    public void LegacyV41OnGgmlMetalReproducesItsFrozenOutputs(string caseName)
    {
        Assert.True(OperatingSystem.IsMacOS(), "the ggml_metal lane runs on a Mac");
        Assert.True(Environment.GetEnvironmentVariable("TS_DSV41_ALLOW_NON_CUDA_GPU") == "1",
            "legacy DeepSeek V4.1 refuses ggml_metal unless TS_DSV41_ALLOW_NON_CUDA_GPU=1; run this Bench test with it");
        Verify(BackendType.GgmlMetal, Spec(caseName));
    }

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
    /// after it), and V4.1's default YOCO against exact. Later stages' bounds derive from these. Legacy promises aligned calls
    /// equal one call bit for bit on ggml_cpu (<see cref="Dsv41PrefillSplitTests"/>), which is checked.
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

/// <summary>Skips unless <paramref name="envVar"/> names an existing directory: the freeze writer runs only when asked.</summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class DeepSeekFreezeFactAttribute : FactAttribute
{
    public DeepSeekFreezeFactAttribute(string envVar)
    {
        string dir = Environment.GetEnvironmentVariable(envVar);
        Skip = string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir)
            ? $"A freeze writer: runs only when {envVar} names the directory to write into."
            : null;
    }
}

/// <summary>
/// Writes <see cref="DeepSeekGoldens"/>' files: every case on the legacy model on each lane this process can run (the managed
/// backend and the pinned GGML backend), twice each (the two runs must agree byte for byte), merged into the lane's file in the
/// directory TS_TEST_FREEZE_DEEPSEEK_GOLDENS names (Fixtures/DeepSeek/LegacyGoldens). On GGML lanes V4.1 cases are written under
/// the variant the environment selects (<see cref="DeepSeekFrozenGoldensTests.ExactV41FromEnvironment"/>), so a lane is frozen
/// by two runs: <c>TS_DSV41_YOCO_KEEP=0</c> and unset. ggml_metal needs <c>TS_DSV41_ALLOW_NON_CUDA_GPU=1</c> for V4.1.
/// TS_TEST_FREEZE_PROVENANCE, when set, is recorded as the build the outputs came from. Goes with the legacy code.
/// </summary>
[Trait("Category", "Bench")]
public sealed class DeepSeekGoldenWriterTests(ITestOutputHelper output)
{
    private const string OutEnv = "TS_TEST_FREEZE_DEEPSEEK_GOLDENS";

    [DeepSeekFreezeFact(OutEnv)]
    public void FreezeTheLegacyOutputs()
    {
        string outDir = Environment.GetEnvironmentVariable(OutEnv);
        string scratch = Path.Combine(Path.GetTempPath(), "ts-dsv4-freeze-" + Guid.NewGuid().ToString("N"));
        bool exactV41 = DeepSeekFrozenGoldensTests.ExactV41FromEnvironment();
        bool metalV41 = Environment.GetEnvironmentVariable("TS_DSV41_ALLOW_NON_CUDA_GPU") == "1";
        try
        {
            foreach (BackendType backend in WriterBackends())
            {
                string lane = DeepSeekGoldens.LaneKey(backend);
                string path = Path.Combine(outDir, MuseGlimmerGoldens.FileName(lane));
                JsonObject cases = File.Exists(path)
                    ? (JsonObject)JsonNode.Parse(File.ReadAllText(path))!["cases"]!.DeepClone()
                    : new JsonObject();
                int written = 0;
                foreach (var spec in DeepSeekGoldens.Cases.Where(c => c.RunsOn(backend) && Selected(c.Name)))
                {
                    // The managed and direct-CUDA lanes have no YOCO: frozen by the exact run only; V4.1 on Metal needs the switch.
                    if (!DeepSeekGoldens.HasYoco(backend) && !exactV41) continue;
                    if (backend == BackendType.GgmlMetal && DeepSeekGoldens.IsV41(spec.Fixture) && !metalV41) continue;
                    // DSpark turns YOCO off where its drafter reads layers at or before the replay layer: one variant, from the
                    // exact run (V4.1's deepseek41-dspark fixture); a drafter reading only later layers keeps it (the dflash one).
                    if (spec.Drafter && !exactV41 && !spec.HasYocoVariant) continue;
                    if (Environment.GetEnvironmentVariable("TS_TEST_FREEZE_DEEPSEEK_CASES") is { Length: > 0 } only
                        && Array.IndexOf(only.Split(','), spec.Name) < 0)
                        continue;
                    string name = DeepSeekFrozenGoldensTests.VariantName(spec, backend);
                    var watch = System.Diagnostics.Stopwatch.StartNew();
                    var (sha, drafterSha, first, companionSha) = DeepSeekFrozenGoldensTests.RunLegacyCase(spec, backend, scratch);
                    var (again, againDrafter, second, againCompanion) = DeepSeekFrozenGoldensTests.RunLegacyCase(spec, backend, scratch);
                    Assert.Equal(sha, again);
                    Assert.Equal(drafterSha, againDrafter);
                    Assert.Equal(companionSha, againCompanion);
                    Assert.Equal(first.Outputs.Count, second.Outputs.Count);
                    for (int i = 0; i < first.Outputs.Count; i++)
                        Assert.True(MuseGlimmerGoldens.Sha(first.Outputs[i]) == MuseGlimmerGoldens.Sha(second.Outputs[i]),
                            $"{lane} {name} output {i}: two legacy runs differ, so the lane cannot be frozen byte for byte");
                    Assert.Equal(first.Tokens, second.Tokens);
                    cases[name] = DeepSeekGoldens.CaseJson(sha, drafterSha, first, companionSha);
                    written++;
                    output.WriteLine($"{lane} {name}: {first.Outputs.Count} outputs, repeatable, {watch.Elapsed.TotalSeconds:F1} s for both runs" +
                        (first.Tokens == null ? "" : $"; tokens {string.Join(",", first.Tokens)}"));
                }
                if (written == 0) continue;
                var file = new JsonObject
                {
                    ["lane"] = lane,
                    ["about"] = "The legacy DeepSeek V4 / V4.1 models' outputs on the synthetic fixtures, frozen on this lane in stage S0 of " +
                        "the unified-runtime migration (InferenceWeb.Tests/DeepSeekGoldens.cs reads them; docs/design/deepseek-unified.md).",
                    ["producer"] = "DeepSeek4Model / DeepSeek41Model (legacy)",
                    ["provenance"] = Environment.GetEnvironmentVariable("TS_TEST_FREEZE_PROVENANCE") ?? "",
                    ["frozenUtc"] = DateTime.UtcNow.ToString("O"),
                    ["cases"] = SortedCases(cases),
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

    /// <summary>Whether case <paramref name="name"/> is written: TS_TEST_FREEZE_DEEPSEEK_CASES (a comma list of name prefixes,
    /// e.g. <c>v41v/</c> for stage S7's vision cases) limits the freeze to those cases, merged into the lanes' files beside the
    /// cases already frozen there; unset writes every case.</summary>
    private static bool Selected(string name)
    {
        string list = Environment.GetEnvironmentVariable("TS_TEST_FREEZE_DEEPSEEK_CASES");
        return string.IsNullOrWhiteSpace(list)
            || list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Any(p => name.StartsWith(p, StringComparison.Ordinal));
    }

    /// <summary>The lanes to write: TS_TEST_FREEZE_DEEPSEEK_BACKENDS (a comma list of backend names), else the managed backend
    /// and the pinned GGML backend. Legacy DeepSeek on ggml_metal keeps its managed side on a ggml_cpu context, so its lane is
    /// written from a process pinned to ggml_cpu.</summary>
    private static IEnumerable<BackendType> WriterBackends()
    {
        string list = Environment.GetEnvironmentVariable("TS_TEST_FREEZE_DEEPSEEK_BACKENDS");
        return string.IsNullOrWhiteSpace(list)
            ? new[] { BackendType.Cpu, TestGates.PinnedGgmlBackend }
            : list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(DeepSeekGoldens.BackendTypeOf);
    }

    private static JsonObject SortedCases(JsonObject cases)
    {
        var sorted = new JsonObject();
        foreach (var (key, value) in cases.OrderBy(kv => kv.Key, StringComparer.Ordinal).ToList())
            sorted[key] = value!.DeepClone();
        return sorted;
    }
}
