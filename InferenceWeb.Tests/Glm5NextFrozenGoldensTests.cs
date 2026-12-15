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
/// The legacy GLM-5.3-Flash model's outputs on the synthetic fixtures, frozen per lane in stage S0 of the unified-runtime
/// migration (<see cref="Glm5NextGoldens"/>, docs/design/glm53flash-unified.md section 5). The runtime family is held to these
/// files once the legacy is deleted; this class holds the files themselves (every frozen lane holds every case from the fixture
/// bytes the generator writes today, each output's bytes match its recorded SHA-256, the tokens follow from the outputs) and,
/// while the legacy exists, re-runs it against them. Nothing here skips for a missing file: the fixtures are written in process.
/// </summary>
public sealed class Glm5NextFrozenGoldensTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>
    /// On a device whose lane was never frozen, the bound on every output's relative L2 distance (and largest difference over the
    /// largest frozen value) from the same backend's lane on another device. Provisional, as DeepSeek's: the order of the
    /// legacy's own Q8_0 chunking spread (<see cref="TheChunkingSpreadsOfEachLane"/>).
    /// </summary>
    internal const double CrossDeviceBound = 3e-2;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-frozen-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static Glm5NextGoldens.CaseSpec Spec(string name) => Glm5NextGoldens.Cases.Single(c => c.Name == name);

    // ---------------------------------------------------------------- the legacy model (deleted with it)

    /// <summary>Runs one case on the legacy model (the class the <c>glm5next</c> descriptor builds today) and returns its
    /// fixture's SHA-256 and its result.</summary>
    internal static (string FixtureSha, Glm5NextGoldens.Result Result) RunLegacy(Glm5NextGoldens.CaseSpec spec, BackendType backend, string dir)
    {
        string path = Glm5NextGoldens.WriteFixture(spec.Fixture, dir);
        // The native executor sizes its CPU worker pool at load from the process-wide host-expert thread override (when set),
        // and its ggml_cpu arithmetic follows the pool's size: the frozen outputs are the default's (no override: every core).
        // A model in this process that runs host experts on MLX or CUDA sets that override for good
        // (MoeCpuOffloadConfig.SizeTeamForDoorbell, 15 threads of 18 here), and a self-check loaded after it left the frozen
        // Q8_0 bytes (g5n/decode 5.2e-3, the same with TS_CPU_MOE_THREADS=15 alone). Back to the default before the load: a later
        // host-expert model sets its team again when it builds its expert host.
        if (backend != BackendType.Cpu)
        {
            try { TensorSharp.GGML.GgmlBasicOps.SetHostMoeThreads(0); }
            catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException) { }
        }
        using ModelBase model = GlmDsaArchitecture.CreateLegacyModel(path, backend);
        Assert.IsType<GlmDsaModel>(model);
        Assert.Equal("glm5next", model.Config.Architecture);
        return (MuseGlimmerGoldens.FileSha(path), spec.Script(model));
    }

    private void Verify(BackendType backend, Glm5NextGoldens.CaseSpec spec)
    {
        string lane = Glm5NextGoldens.LaneKey(backend);
        var (sha, result) = RunLegacy(spec, backend, _dir);
        Glm5NextGoldens.Case frozen = Glm5NextGoldens.Find(spec.Name, lane);
        bool bytes = frozen != null && frozen.Lane == lane;
        output.WriteLine(Glm5NextGoldens.Check(frozen, spec.Name, sha, result, bytes, CrossDeviceBound));
    }

    public static TheoryData<string> CasesOn(string backendName)
    {
        BackendType backend = Glm5NextGoldens.BackendTypeOf(backendName);
        var data = new TheoryData<string>();
        foreach (var c in Glm5NextGoldens.Cases.Where(c => c.RunsOn(backend))) data.Add(c.Name);
        return data;
    }

    /// <summary>The managed per-op legacy (<c>--backend cpu</c>) reproduces its frozen outputs byte for byte (a second process
    /// after the writer's). A Bench test, run by eng/validation/freeze-glm5next-goldens.sh and on demand: on a host whose lane
    /// was never frozen (CI's linux-x64) it would hold another device's lane to <see cref="CrossDeviceBound"/>, and a sparse
    /// selection that flips on another CPU's rounding moves an output past it - a spread nobody has measured. Goes with the
    /// legacy.</summary>
    [Trait("Category", "Bench")]
    [Theory]
    [MemberData(nameof(CasesOn), "cpu")]
    public void LegacyOnTheManagedBackendReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.Cpu, Spec(caseName));

    /// <summary>The native executor on ggml_cpu (Bench, as the managed one). Goes with the legacy.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(CasesOn), "ggml_cpu")]
    public void LegacyOnGgmlCpuReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.GgmlCpu, Spec(caseName));

    /// <summary>The native executor on ggml_metal (the lane that pins Metal; Bench, as the managed one). Goes with the
    /// legacy.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(CasesOn), "ggml_metal")]
    public void LegacyOnGgmlMetalReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.GgmlMetal, Spec(caseName));

    /// <summary>The native executor on ggml_cuda (the lane that pins CUDA; Bench, as the managed one). Frozen on the A40 VM
    /// (S0-VM). Goes with the legacy.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(CasesOn), "ggml_cuda")]
    public void LegacyOnGgmlCudaReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.GgmlCuda, Spec(caseName));

    /// <summary>The native executor on ggml_vulkan (the lane that pins Vulkan; Bench, as the managed one). Frozen on the A40 VM
    /// (S0-VM). Goes with the legacy.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(CasesOn), "ggml_vulkan")]
    public void LegacyOnGgmlVulkanReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.GgmlVulkan, Spec(caseName));

    /// <summary>The direct-CUDA engine (<c>GlmCudaEngine</c>, <c>--backend cuda</c>; Bench, as the managed one). Frozen on the
    /// A40 VM (S0-VM). Goes with the legacy.</summary>
    [Trait("Category", "Bench")]
    [CudaTheory]
    [MemberData(nameof(CasesOn), "cuda")]
    public void LegacyOnDirectCudaReproducesItsFrozenOutputs(string caseName) => Verify(BackendType.Cuda, Spec(caseName));

    // ---------------------------------------------------------------- the files

    /// <summary>The lanes the S0 freeze covers: the Mac's, then the A40 VM's (S0-VM, 2026-12-13).</summary>
    private static readonly string[] FrozenBackends = { "cpu", "ggml_cpu", "ggml_metal", "ggml_cuda", "ggml_vulkan", "cuda" };

    /// <summary>Every frozen lane holds every case its backend serves, each from the fixture bytes the generator writes today,
    /// with the legacy's cache rows of that backend; every output is whole rows of the 256-token vocabulary, its bytes match its
    /// recorded SHA-256, largest magnitude and L2 norm; the Mac lanes are all there.</summary>
    [Fact]
    public void EveryFrozenLaneHoldsEveryCaseFromTheSameFixtures()
    {
        Assert.NotEmpty(Glm5NextGoldens.Lanes);
        var shas = Glm5NextGoldens.Fixtures.ToDictionary(f => f, f => MuseGlimmerGoldens.FileSha(Glm5NextGoldens.WriteFixture(f, Path.Combine(_dir, f))));
        output.WriteLine($"fixtures: {string.Join(", ", shas.Select(kv => $"{kv.Key} {kv.Value}"))}");
        foreach (string lane in Glm5NextGoldens.Lanes)
        {
            BackendType backend = Glm5NextGoldens.BackendTypeOf(Glm5NextGoldens.BackendOf(lane));
            var cases = Glm5NextGoldens.CasesOf(lane);
            foreach (string name in Glm5NextGoldens.RequiredNames(backend))
            {
                var spec = Spec(name);
                Assert.True(cases.TryGetValue(name, out var c), $"{lane} has no {name}");
                Assert.Equal(shas[spec.Fixture], c.FixtureSha256);
                Assert.Equal(Glm5NextGoldens.CacheRows(backend), c.CacheRows);
                foreach (var o in c.Outputs)
                {
                    Assert.True(o.Values.Length > 0 && o.Values.Length % 256 == 0, $"{lane} {name}: an output of {o.Values.Length} values");
                    Assert.Equal(o.Sha256, MuseGlimmerGoldens.Sha(o.Values));
                    Assert.All(o.Values, v => Assert.True(float.IsFinite(v), $"{lane} {name}: a non-finite frozen logit"));
                    Assert.Equal(o.MaxAbs, o.Values.Max(v => Math.Abs((double)v)), 12);
                    Assert.Equal(o.L2, Math.Sqrt(o.Values.Sum(v => (double)v * v)), 9);
                }
            }
            Assert.Empty(cases.Keys.Except(Glm5NextGoldens.RequiredNames(backend)));
            output.WriteLine($"{lane}: {cases.Count} cases, {cases.Values.Sum(c => c.Outputs.Length)} outputs");
        }
        foreach (string backend in FrozenBackends)
            Assert.Contains(Glm5NextGoldens.Lanes, l => l.StartsWith(backend + "|", StringComparison.Ordinal));
    }

    /// <summary>The frozen tokens follow from the frozen logits: a greedy case's tokens are the argmax of the output before
    /// each, and the speculative case's record (anchor, drafts, accepted count per round, then the plain steps) is what its
    /// verify rows' argmax accept, with an output per round (the verify window) plus one per partial rejection (the accepted
    /// prefix forwarded again).</summary>
    [Fact]
    public void TheFrozenTokensFollowFromTheFrozenLogits()
    {
        const int vocab = 256;
        foreach (string lane in Glm5NextGoldens.Lanes)
            foreach (var (name, c) in Glm5NextGoldens.CasesOf(lane))
            {
                if (name.EndsWith("/greedy", StringComparison.Ordinal))
                {
                    Assert.Equal(Glm5NextGoldens.GreedySteps, c.Tokens.Length);
                    Assert.Equal(Glm5NextGoldens.GreedySteps + 1, c.Outputs.Length);
                    for (int i = 0; i < c.Tokens.Length; i++)
                        Assert.Equal(Glm5NextGoldens.ArgMax(c.Outputs[i].Values), c.Tokens[i]);
                }
                else if (name.EndsWith("/spec-rollback", StringComparison.Ordinal))
                {
                    int window = Glm5NextGoldens.SpecDrafts + 1, at = 0, o = 0;
                    float[] last = c.Outputs[o++].Values;
                    int rejections = 0;
                    for (int round = 0; round < Glm5NextGoldens.SpecRounds; round++)
                    {
                        int[] w = c.Tokens[at..(at + window)];
                        int accepted = c.Tokens[at + window];
                        at += window + 1;
                        Assert.Equal(Glm5NextGoldens.ArgMax(last), w[0]);
                        float[] verify = c.Outputs[o++].Values;
                        Assert.Equal(window * vocab, verify.Length);
                        int a = 0;
                        while (a < Glm5NextGoldens.SpecDrafts && Glm5NextGoldens.ArgMax(verify, a * vocab, vocab) == w[a + 1]) a++;
                        Assert.Equal(a, accepted);
                        if (accepted == Glm5NextGoldens.SpecDrafts)
                        {
                            last = verify[(Glm5NextGoldens.SpecDrafts * vocab)..];
                            continue;
                        }
                        rejections++;
                        last = c.Outputs[o++].Values;
                    }
                    for (int i = 0; i < 4; i++)
                    {
                        Assert.Equal(Glm5NextGoldens.ArgMax(last), c.Tokens[at++]);
                        last = c.Outputs[o++].Values;
                    }
                    Assert.Equal(c.Tokens.Length, at);
                    Assert.Equal(c.Outputs.Length, o);
                    Assert.True(rejections > 0, $"{lane} {name}: no round was partially rejected, so the rollback never ran");
                    output.WriteLine($"{lane} {name}: accepted {string.Join(",", Enumerable.Range(0, Glm5NextGoldens.SpecRounds).Select(r => c.Tokens[r * (window + 1) + window]))}, {rejections} rollbacks");
                }
                else
                {
                    Assert.Null(c.Tokens);
                }
            }
    }

    /// <summary>The spread between frozen lanes, printed per case (worst and median pairwise distance per backend pair, the
    /// outputs whose argmax every lane shares), the dense and the selecting regime apart. Lanes of different backends are not held
    /// to each other; two lanes of one backend on different devices must agree within half of <see cref="CrossDeviceBound"/>.</summary>
    [Fact]
    public void TheFrozenLanesSpread()
    {
        string[] lanes = Glm5NextGoldens.Lanes.OrderBy(l => l, StringComparer.Ordinal).ToArray();
        Assert.True(lanes.Length >= 2, "at least two frozen lanes are needed to measure their spread");
        double worstSameBackend = 0;
        foreach (var spec in Glm5NextGoldens.Cases)
        {
            string[] holding = lanes.Where(l => Glm5NextGoldens.CasesOf(l).ContainsKey(spec.Name)).ToArray();
            if (holding.Length < 2) continue;
            int outputs = Glm5NextGoldens.CasesOf(holding[0])[spec.Name].Outputs.Length, sameArgmax = 0;
            var pairs = new List<string>();
            for (int a = 0; a < holding.Length; a++)
                for (int b = a + 1; b < holding.Length; b++)
                {
                    var x = Glm5NextGoldens.CasesOf(holding[a])[spec.Name].Outputs;
                    var y = Glm5NextGoldens.CasesOf(holding[b])[spec.Name].Outputs;
                    if (x.Length != y.Length)
                    {
                        pairs.Add($"{Glm5NextGoldens.BackendOf(holding[a])}~{Glm5NextGoldens.BackendOf(holding[b])} parted ({x.Length} vs {y.Length} outputs)");
                        continue;
                    }
                    var distances = x.Zip(y, (p, q) => MuseGlimmerGoldens.Distance(p.Values, q.Values)).Select(d => Math.Max(d.RelL2, d.RelMax)).ToArray();
                    pairs.Add($"{Glm5NextGoldens.BackendOf(holding[a])}~{Glm5NextGoldens.BackendOf(holding[b])} median {Median(distances):E2} worst {distances.Max():E2}");
                    if (Glm5NextGoldens.BackendOf(holding[a]) == Glm5NextGoldens.BackendOf(holding[b]))
                        worstSameBackend = Math.Max(worstSameBackend, distances.Max());
                }
            for (int o = 0; o < outputs; o++)
                if (holding.All(l => Glm5NextGoldens.CasesOf(l)[spec.Name].Outputs.Length == outputs)
                    && holding.Select(l => Glm5NextGoldens.ArgMax(Glm5NextGoldens.CasesOf(l)[spec.Name].Outputs[o].Values)).Distinct().Count() == 1)
                    sameArgmax++;
            double maxAbs = Glm5NextGoldens.CasesOf(holding[0])[spec.Name].Outputs.Max(x => x.MaxAbs);
            output.WriteLine($"{spec.Name}: {outputs} outputs, largest |logit| {maxAbs:F3}, argmax shared {sameArgmax}/{outputs}; {string.Join("; ", pairs)}");
        }
        output.WriteLine($"lanes: {string.Join("; ", lanes)}; worst same-backend distance {worstSameBackend:E3} (bound {CrossDeviceBound:E1})");
        Assert.True(worstSameBackend <= CrossDeviceBound / 2,
            $"two devices of one backend are {worstSameBackend:E3} apart, too close to the bound {CrossDeviceBound:E1} an unfrozen device is held to");
    }

    /// <summary>Each lane's chunking spread (the long prompt in one call against uneven and micro-batch-aligned calls; the
    /// outputs aligned on the prompt's last call and the decode steps): the noise floor later stages' bounds derive from. The
    /// lanes whose aligned calls the freeze measured bit-equal (<see cref="AlignedBitEqualBackends"/>) must stay so.</summary>
    [Fact]
    public void TheChunkingSpreadsOfEachLane()
    {
        foreach (string lane in Glm5NextGoldens.Lanes.OrderBy(l => l, StringComparer.Ordinal))
        {
            var cases = Glm5NextGoldens.CasesOf(lane);
            foreach (string fixture in Glm5NextGoldens.Fixtures)
            {
                if (!cases.TryGetValue($"{fixture}/sparse", out var whole)) continue;
                foreach (string variant in new[] { "steps-uneven", "steps-aligned" })
                {
                    if (!cases.TryGetValue($"{fixture}/{variant}", out var split)) continue;
                    int skip = split.Outputs.Length - whole.Outputs.Length;
                    var pairs = whole.Outputs.Zip(split.Outputs.Skip(skip), (a, b) => MuseGlimmerGoldens.Distance(a.Values, b.Values)).ToArray();
                    int bitEqual = whole.Outputs.Zip(split.Outputs.Skip(skip), (a, b) => a.Sha256 == b.Sha256 ? 1 : 0).Sum();
                    output.WriteLine($"{lane} {fixture}: one call vs {variant}: worst relL2 {pairs.Max(p => p.RelL2):E3}, largest difference " +
                        $"{pairs.Max(p => p.RelMax):E3}, {bitEqual}/{whole.Outputs.Length} outputs bit-equal");
                    if (variant == "steps-aligned" && AlignedBitEqualBackends.Contains(Glm5NextGoldens.BackendOf(lane)))
                        Assert.True(bitEqual == whole.Outputs.Length,
                            $"{lane} {fixture}: micro-batch-aligned calls left different logits than one call");
                }
            }
        }
    }

    /// <summary>The backends whose legacy left micro-batch-aligned calls (1,024 rows, the native micro-batch) bit for bit one
    /// call's at the freeze, on every fixture they serve (2026-12-13: M5 Pro; A40 for ggml_cuda, ggml_vulkan and the
    /// direct-CUDA engine, which serves the Q8_0 fixture only). The managed path did not (the Q8_0 fixture's prompt call moved
    /// by 4.2e-3; its uneven calls were bit-equal instead).</summary>
    internal static readonly string[] AlignedBitEqualBackends = { "ggml_cpu", "ggml_metal", "ggml_cuda", "ggml_vulkan", "cuda" };

    private static double Median(double[] values)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        return sorted.Length == 0 ? 0 : sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
    }
}

/// <summary>Skips unless <paramref name="envVar"/> names an existing directory: the freeze writer runs only when asked.</summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class Glm5NextFreezeFactAttribute : FactAttribute
{
    public Glm5NextFreezeFactAttribute(string envVar)
    {
        string dir = Environment.GetEnvironmentVariable(envVar);
        Skip = string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir)
            ? $"A freeze writer: runs only when {envVar} names the directory to write into."
            : null;
    }
}

/// <summary>
/// Writes <see cref="Glm5NextGoldens"/>' files: every case on the legacy model on each lane this process can run
/// (TS_TEST_FREEZE_GLM5NEXT_BACKENDS, a comma list, else the managed backend and the pinned GGML backend), twice each (the two
/// runs must agree byte for byte), merged into the lane's file in the directory TS_TEST_FREEZE_GLM5NEXT_GOLDENS names
/// (Fixtures/Glm5Next/LegacyGoldens). The legacy's defaults are frozen: the writer refuses to run with any TS_GLM_* variable or
/// MAX_CONTEXT set. TS_TEST_FREEZE_PROVENANCE, when set, is recorded as the build the outputs came from. Driven by
/// eng/validation/freeze-glm5next-goldens.sh; goes with the legacy code.
/// </summary>
[Trait("Category", "Bench")]
public sealed class Glm5NextGoldenWriterTests(ITestOutputHelper output)
{
    private const string OutEnv = "TS_TEST_FREEZE_GLM5NEXT_GOLDENS";

    [Glm5NextFreezeFact(OutEnv)]
    public void FreezeTheLegacyOutputs()
    {
        var set = Environment.GetEnvironmentVariables().Keys.Cast<string>()
            .Where(k => k.StartsWith("TS_GLM_", StringComparison.Ordinal) || k is "MAX_CONTEXT" or "TS_PREFILL_CHUNK" or "TS_CPU_MOE_THREADS")
            .ToArray();
        Assert.True(set.Length == 0, $"the freeze records the legacy's defaults; unset {string.Join(", ", set)}");
        string outDir = Environment.GetEnvironmentVariable(OutEnv);
        string scratch = Path.Combine(Path.GetTempPath(), "ts-glm5next-freeze-" + Guid.NewGuid().ToString("N"));
        try
        {
            foreach (BackendType backend in WriterBackends())
            {
                string lane = Glm5NextGoldens.LaneKey(backend);
                string path = Path.Combine(outDir, MuseGlimmerGoldens.FileName(lane));
                JsonObject cases = File.Exists(path)
                    ? (JsonObject)JsonNode.Parse(File.ReadAllText(path))!["cases"]!.DeepClone()
                    : new JsonObject();
                int written = 0;
                foreach (var spec in Glm5NextGoldens.Cases.Where(c => c.RunsOn(backend)))
                {
                    var watch = System.Diagnostics.Stopwatch.StartNew();
                    var (sha, first) = Glm5NextFrozenGoldensTests.RunLegacy(spec, backend, scratch);
                    var (again, second) = Glm5NextFrozenGoldensTests.RunLegacy(spec, backend, scratch);
                    Assert.Equal(sha, again);
                    Assert.Equal(first.Outputs.Count, second.Outputs.Count);
                    for (int i = 0; i < first.Outputs.Count; i++)
                        Assert.True(MuseGlimmerGoldens.Sha(first.Outputs[i]) == MuseGlimmerGoldens.Sha(second.Outputs[i]),
                            $"{lane} {spec.Name} output {i}: two legacy runs differ (relL2 {MuseGlimmerGoldens.Distance(first.Outputs[i], second.Outputs[i]).RelL2:E3}), so the lane cannot be frozen byte for byte");
                    Assert.Equal(first.Tokens, second.Tokens);
                    cases[spec.Name] = Glm5NextGoldens.CaseJson(sha, Glm5NextGoldens.CacheRows(backend), first);
                    written++;
                    output.WriteLine($"{lane} {spec.Name}: {first.Outputs.Count} outputs, repeatable, {watch.Elapsed.TotalSeconds:F1} s for both runs" +
                        (first.Tokens == null ? "" : $"; tokens {string.Join(",", first.Tokens)}"));
                }
                if (written == 0) continue;
                var file = new JsonObject
                {
                    ["lane"] = lane,
                    ["about"] = "The legacy GLM-5.3-Flash (glm5next) model's outputs on the synthetic fixtures, frozen on this lane in stage S0 of " +
                        "the unified-runtime migration (InferenceWeb.Tests/Glm5NextGoldens.cs reads them; docs/design/glm53flash-unified.md).",
                    ["producer"] = "GlmDsaModel (legacy): " + backend switch
                    {
                        BackendType.Cpu => "the managed per-op path",
                        BackendType.Cuda => "the direct-CUDA engine GlmCudaEngine",
                        _ => "the native executor ggml_ops_glm_dsa.cpp",
                    },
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

    private static IEnumerable<BackendType> WriterBackends()
    {
        string list = Environment.GetEnvironmentVariable("TS_TEST_FREEZE_GLM5NEXT_BACKENDS");
        return string.IsNullOrWhiteSpace(list)
            ? new[] { BackendType.Cpu, TestGates.PinnedGgmlBackend }
            : list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(Glm5NextGoldens.BackendTypeOf);
    }

    private static JsonObject SortedCases(JsonObject cases)
    {
        var sorted = new JsonObject();
        foreach (var (key, value) in cases.OrderBy(kv => kv.Key, StringComparer.Ordinal).ToList())
            sorted[key] = value!.DeepClone();
        return sorted;
    }
}
