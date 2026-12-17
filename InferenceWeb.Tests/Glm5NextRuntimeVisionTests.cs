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
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's image path on the shared runtime (docs/design/glm53flash-unified.md stage S7): the GLM-OCR tower as a graph
/// program (<see cref="QwenVLVisionTower.FromGlmOcr(string, IAllocator, BackendType)"/>) and its rows through the runtime family's
/// media queue (<see cref="Glm5NextRuntimeModel"/>), held to the legacy's frozen outputs (<see cref="Glm5NextVisionGoldens"/>):
/// <list type="bullet">
/// <item><b>Tower rows</b>, per merged row: on the F32 tower, every row's cosine with the lane's frozen legacy row at least
/// 0.99999 (cpu, ggml_cpu, ggml_metal); on the BF16 tower and on MLX (a new lane, held to the frozen ggml_cpu lane) the spread
/// rule: the summed 1 - cos over every row within 1.25x the widest such sum between two frozen legacy lanes (DeepSeek S7-6's
/// rule).</item>
/// <item><b>Image answers</b> (the prompt's logits and 8 decode steps, teacher-forced on the reference's tokens), the S2 text
/// gates over the image tokens: the F32 fixture within the lane's bound (ggml_cpu 1e-4, ggml_metal 10x its chunking spread; the
/// managed lane and MLX, whose legacy has no answers, held to ggml_cpu's under the cross-backend rule, MLX with allowance M/M2),
/// an output past it allowed where the frozen legacy lanes themselves disagree past it (to twice their distance); the Q8_0
/// fixture with S2's median rule and allowances Q1 (non-inferiority from the exact F32-product run, the same tokens and image)
/// and Q2; our greedy choices equal the reference's to the first near-tie. The vision text fixtures are S0's weights with image
/// tokens in the vocabulary, so S0's measured spreads of <c>g5n</c> / <c>g5n-f32</c> apply.</item>
/// <item>The runtime's own rules: the injector's path (a PNG through the processor, the tower, the span) is the tower's rows
/// queued by hand, bit for bit; whole-layer stages answer an image as one device; the engine's prefix cache reuses past an image
/// and not past another one; mismatched mmprojs refuse.</item>
/// </list>
/// </summary>
public sealed class Glm5NextRuntimeVisionTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>The tower's precision policy candidates by name: the shipped default for the backend and its variants.</summary>
    internal static QwenVLVisionTower.GlmOcrPolicy PolicyOf(string name, BackendType backend)
    {
        var d = QwenVLVisionTower.GlmOcrPolicy.For(backend);
        return name switch
        {
            "default" => d,
            "halfkv" => d with { HalfKv = true },
            "f32kv" => d with { HalfKv = false },
            "file" => d with { F32Weights = false },
            "f32" => d with { F32Weights = true },
            "file-halfkv" => d with { F32Weights = false, HalfKv = true },
            "f32-operands" => d with { ProductAccumulation = NetworkBuilder.PrecisionF32Value, ProductOperands = NetworkBuilder.PrecisionF32Value },
            // ggml_cuda: the legacy's arithmetic (ggml's own F32 products, the attention as F32-accumulated products); the shipped
            // default there since D27.
            "legacy" => new QwenVLVisionTower.GlmOcrPolicy { AttentionByProducts = true },
            // ggml_cuda: every product and the attention's two products exact F32 (Gemma 4's; the default until D27).
            "exact" => new QwenVLVisionTower.GlmOcrPolicy
            {
                AttentionByProducts = true, AttentionProductOperands = GraphProductPrecision.F32Operands,
                ProductAccumulation = NetworkBuilder.PrecisionF32Value, ProductOperands = NetworkBuilder.PrecisionF32Value,
            },
            // ggml_cuda: the Qwen-VL towers' (F16 operands, F32 sums; TensorSharp's tensor-core attention; BF16 as F16).
            "tensor-cores" => new QwenVLVisionTower.GlmOcrPolicy
            {
                F32Weights = false, BFloat16AsF16 = true, AttentionPrecision = GraphAttentionPrecision.TensorCores,
                ProductAccumulation = NetworkBuilder.PrecisionF32Value, ProductOperands = NetworkBuilder.PrecisionF16Value,
            },
            // MLX: F32 weights as they are (no nearest-TF32 rounding).
            "plain" => d with { NearestTf32 = false },
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "an unknown policy candidate"),
        };
    }

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-vision-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The F32 tower's per-row cosine floor against its own lane's legacy (design section 7 S7).</summary>
    internal const double F32RowCosine = 0.99999;

    /// <summary>The spread rule's multiple of the frozen legacy lanes' widest summed 1 - cos (DeepSeek S7-6).</summary>
    internal const double SpreadMultiple = 1.25;

    /// <summary>Runs a case on the runtime family over its fixtures (the tower loaded by the family, <paramref name="policy"/>'s
    /// precision where given).</summary>
    internal static (string TowerSha, string TextSha, Glm5NextVisionGoldens.Result Result) RunRuntime(Glm5NextVisionGoldens.CaseSpec spec,
        BackendType backend, string dir, int[] forced = null, QwenVLVisionTower.GlmOcrPolicy policy = null,
        Action<Glm5NextRuntimeModel> prepare = null, int layerSplit = 1)
    {
        string tower = Glm5NextVisionGoldens.WriteTower(spec.Tower, dir);
        string text = Glm5NextVisionGoldens.WriteText(spec.Text, dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));
        using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(text, backend, layerSplitDegree: layerSplit);
        var family = Assert.IsType<Glm5NextRuntimeModel>(model);
        family.LoadGlmOcrTower(tower, policy);
        Assert.True(family.VisionEncoder.IsGlmOcr);
        prepare?.Invoke(family);
        var result = spec.Script(new Glm5NextVisionGoldens.Arm(model, family.VisionEncoder.Encode), forced);
        if (!spec.IsTower) Assert.True(family.GraphRuns > 0, "the runtime family ran no graph");
        return (MuseGlimmerGoldens.FileSha(tower), MuseGlimmerGoldens.FileSha(text), result);
    }

    private static string NativeLane => Glm5NextGoldens.LaneKey(BackendType.GgmlCpu);

    /// <summary>The frozen case a lane is held to: its own legacy's where the legacy serves the case on that backend (which
    /// must then be frozen: the Mac lanes here, the GPU lanes by the VM's freeze), else the frozen ggml_cpu lane's (the lanes
    /// the legacy never had: managed answers and MLX).</summary>
    private static Glm5NextVisionGoldens.Case ReferenceOf(BackendType backend, string caseName, out bool own)
    {
        own = backend != BackendType.Mlx && Glm5NextVisionGoldens.Spec(caseName).LegacyRunsOn(backend);
        string lane = own ? Glm5NextGoldens.LaneKey(backend) : NativeLane;
        Glm5NextVisionGoldens.Case c = Glm5NextVisionGoldens.Find(caseName, lane);
        Assert.True(c != null, $"no frozen legacy {caseName} for {lane} (a GPU lane is frozen by eng/validation/freeze-glm5next-vision-goldens.sh on the VM)");
        return c;
    }

    /// <summary>S0's frozen text case of the same weights on <paramref name="lane"/>'s backend (its spreads are the answers'
    /// units).</summary>
    private static string S0Lane(string s0Fixture, string lane)
    {
        Glm5NextGoldens.Case c = Glm5NextGoldens.Find($"{s0Fixture}/sparse", lane);
        Assert.True(c != null, $"no frozen S0 text case {s0Fixture}/sparse for {lane} (S0-VM's freeze adds the GPU lanes)");
        return c.Lane;
    }

    public static TheoryData<string> TowerCases()
    {
        var data = new TheoryData<string>();
        foreach (var c in Glm5NextVisionGoldens.Cases.Where(c => c.IsTower)) data.Add(c.Name);
        return data;
    }

    public static TheoryData<string> AnswerCases()
    {
        var data = new TheoryData<string>();
        foreach (var c in Glm5NextVisionGoldens.Cases.Where(c => !c.IsTower)) data.Add(c.Name);
        return data;
    }

    // ---------------------------------------------------------------- tower rows

    internal static void VerifyTower(ITestOutputHelper output, BackendType backend, string caseName, string dir,
        QwenVLVisionTower.GlmOcrPolicy policy = null)
    {
        var spec = Glm5NextVisionGoldens.Spec(caseName);
        Glm5NextVisionGoldens.Case reference = ReferenceOf(backend, caseName, out bool own);
        var (towerSha, textSha, result) = RunRuntime(spec, backend, dir, policy: policy);
        Assert.Equal(reference.TowerSha256, towerSha);
        Assert.Equal(reference.TextSha256, textSha);
        Assert.Equal(reference.Outputs.Length, result.Outputs.Count);
        foreach (float[] image in result.Outputs)
            Assert.All(image, v => Assert.True(float.IsFinite(v), $"{caseName}: a non-finite tower value"));
        var d = Glm5NextVisionGoldens.TowerDistance(reference.Outputs.Select(o => o.Values).ToArray(), result.Outputs, 256);
        int rows = reference.Outputs.Sum(o => o.Values.Length / 256);
        int bitEqualRows = 0;
        for (int i = 0; i < reference.Outputs.Length; i++)
            for (int r = 0; r < reference.Outputs[i].Values.Length / 256; r++)
                if (reference.Outputs[i].Values.AsSpan(r * 256, 256).SequenceEqual(result.Outputs[i].AsSpan(r * 256, 256))) bitEqualRows++;
        double widest = Glm5NextVisionFrozenGoldensTests.WidestTowerSpread(caseName);
        bool cosRule = !spec.Tower.EndsWith("glmocr", StringComparison.Ordinal) && own;
        string lane = Glm5NextGoldens.LaneKey(backend);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{caseName} on {lane} vs {Glm5NextGoldens.BackendOf(reference.Lane)}{(own ? "" : " (a new lane)")}: {rows} rows, {bitEqualRows} bit-equal; " +
            $"min cos {d.MinCos:F9}, summed 1-cos {d.Summed:E3}, worst image relL2 {d.WorstRelL2:E3}; the frozen legacy lanes' widest summed 1-cos " +
            $"{widest:E3} (spread rule {SpreadMultiple}x: {SpreadMultiple * widest:E3}){(policy != null ? $"; policy {policy}" : "")}"));
        if (cosRule)
            Assert.True(d.MinCos >= F32RowCosine, $"{caseName} on {lane}: a row's cosine {d.MinCos:F9} with the legacy's, below {F32RowCosine}");
        else
            Assert.True(d.Summed <= SpreadMultiple * widest,
                $"{caseName} on {lane}: summed 1-cos {d.Summed:E3} from the legacy's rows, above {SpreadMultiple}x the frozen lanes' widest {widest:E3}");
    }

    [Theory]
    [MemberData(nameof(TowerCases))]
    public void TowerOnTheManagedBackendMatchesFrozenLegacy(string caseName) => VerifyTower(output, BackendType.Cpu, caseName, _dir);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(TowerCases))]
    public void TowerOnGgmlCpuMatchesFrozenLegacy(string caseName) => VerifyTower(output, BackendType.GgmlCpu, caseName, _dir);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(TowerCases))]
    public void TowerOnGgmlMetalMatchesFrozenLegacy(string caseName) => VerifyTower(output, BackendType.GgmlMetal, caseName, _dir);

    /// <summary>MLX is a new lane (the legacy refused it): held to the frozen ggml_cpu rows by the spread rule.</summary>
    [MlxTheory]
    [MemberData(nameof(TowerCases))]
    public void TowerOnMlxMatchesFrozenLegacyWithinTheSpreadRule(string caseName) => VerifyTower(output, BackendType.Mlx, caseName, _dir);

    /// <summary>ggml_cuda (the VM, after its legacy freeze).</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(TowerCases))]
    public void TowerOnGgmlCudaMatchesFrozenLegacy(string caseName) => VerifyTower(output, BackendType.GgmlCuda, caseName, _dir);

    /// <summary>Direct CUDA (the VM, after its legacy freeze: the legacy encoded on the managed CPU path there).</summary>
    [CudaTheory]
    [MemberData(nameof(TowerCases))]
    public void TowerOnDirectCudaMatchesFrozenLegacy(string caseName) => VerifyTower(output, BackendType.Cuda, caseName, _dir);

    /// <summary>
    /// The tower's precision candidates (<see cref="PolicyOf"/>) against the frozen legacy rows, printed
    /// with the gate's verdict and never asserted (Bench): the accuracy half of choosing a backend's policy (the encode-time half
    /// was an ABBA against the legacy encoder, deleted with it at stage S11).
    /// </summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("f32")]
    public void TowerPolicyCandidatesOnGgmlCpu(string policy) => ReportCandidate(BackendType.GgmlCpu, policy);

    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("f32kv")]
    [InlineData("file-halfkv")]
    [InlineData("f32-operands")]
    public void TowerPolicyCandidatesOnGgmlMetal(string policy) => ReportCandidate(BackendType.GgmlMetal, policy);

    [Trait("Category", "Bench")]
    [MlxTheory]
    [InlineData("plain")]
    [InlineData("file")]
    public void TowerPolicyCandidatesOnMlx(string policy) => ReportCandidate(BackendType.Mlx, policy);

    /// <summary>The image answers with a candidate policy's tower (printed with the gates' verdicts, never asserted).</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("f32kv")]
    public void AnswerPolicyCandidatesOnGgmlMetal(string policy)
    {
        foreach (string caseName in Glm5NextVisionGoldens.Cases.Where(c => !c.IsTower).Select(c => c.Name))
        {
            try { VerifyAnswers(output, BackendType.GgmlMetal, caseName, _dir, PolicyOf(policy, BackendType.GgmlMetal)); }
            catch (Exception e) when (e is Xunit.Sdk.XunitException) { output.WriteLine($"  -> the gate would FAIL: {e.Message.Split('\n')[0]}"); }
        }
    }

    private void ReportCandidate(BackendType backend, string policy)
    {
        foreach (string caseName in Glm5NextVisionGoldens.Cases.Where(c => c.IsTower).Select(c => c.Name))
        {
            try { VerifyTower(output, backend, caseName, _dir, PolicyOf(policy, backend)); }
            catch (Exception e) when (e is Xunit.Sdk.XunitException) { output.WriteLine($"  -> the gate would FAIL: {e.Message.Split('\n')[0]}"); }
        }
    }

    // ---------------------------------------------------------------- image answers

    private readonly record struct Bound(double Value, string Rule);

    internal static void VerifyAnswers(ITestOutputHelper output, BackendType backend, string caseName, string dir,
        QwenVLVisionTower.GlmOcrPolicy policy = null)
    {
        var spec = Glm5NextVisionGoldens.Spec(caseName);
        bool f32 = spec.Text.EndsWith("-f32", StringComparison.Ordinal);
        string s0 = f32 ? "g5n-f32" : "g5n";
        Glm5NextVisionGoldens.Case reference = ReferenceOf(backend, caseName, out bool own);
        var (towerSha, textSha, result) = RunRuntime(spec, backend, dir, reference.Tokens, policy);
        Assert.Equal(reference.TowerSha256, towerSha);
        Assert.Equal(reference.TextSha256, textSha);
        int n = result.Outputs.Count;
        Assert.Equal(reference.Outputs.Length, n);
        string lane = Glm5NextGoldens.LaneKey(backend);
        string s0Lane = own ? lane : NativeLane;

        // The bound per output (S2's, from S0's spreads of the same weights).
        Bound bound;
        if (f32)
        {
            double cross = 10 * Glm5NextRuntimeGoldensTests.LegacyDenseCrossSpread(s0);
            bound = backend switch
            {
                BackendType.Mlx => new Bound(Math.Max(cross, Glm5NextRuntimeGoldensTests.MlxF32Bound()), "max(10x cpu~ggml_cpu dense, allowance M)"),
                _ when !own => new Bound(cross, "10x cpu~ggml_cpu dense"),
                _ => new Bound(Math.Max(10 * Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(S0Lane(s0, s0Lane), s0), 1e-4),
                    "max(10x lane spread, 1e-4)"),
            };
        }
        else
        {
            double spread = Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(S0Lane(s0, s0Lane), s0);
            bound = new Bound(own ? Math.Max(spread, 1e-3) : spread, own ? "max(lane spread, 1e-3)" : "ggml_cpu's median rule");
        }

        var distances = new (double L2, double Max)[n];
        int bitEqual = 0;
        for (int i = 0; i < n; i++)
        {
            Assert.All(result.Outputs[i], v => Assert.True(float.IsFinite(v), $"{caseName} output {i}: a non-finite logit"));
            distances[i] = MuseGlimmerGoldens.Distance(reference.Outputs[i].Values, result.Outputs[i]);
            if (reference.Outputs[i].Sha256 == MuseGlimmerGoldens.Sha(result.Outputs[i])) bitEqual++;
        }
        // Where the frozen legacy lanes (ggml_cpu, ggml_metal) disagree on an output: the flip allowance's measure.
        var sensitivity = new double[n];
        int first = n - Glm5NextVisionGoldens.GreedySteps - 1;
        string[] holding = Glm5NextVisionGoldens.Lanes.Where(l => Glm5NextVisionGoldens.CasesOf(l).ContainsKey(caseName)).ToArray();
        for (int a = 0; a < holding.Length; a++)
            for (int b = a + 1; b < holding.Length; b++)
            {
                var x = Glm5NextVisionGoldens.CasesOf(holding[a])[caseName];
                var y = Glm5NextVisionGoldens.CasesOf(holding[b])[caseName];
                for (int i = 0; i < n; i++)
                {
                    int fed = Math.Max(0, i - first);   // tokens fed before output i
                    if (!x.Tokens.AsSpan(0, fed).SequenceEqual(y.Tokens.AsSpan(0, fed))) break;
                    var (l2, max) = MuseGlimmerGoldens.Distance(x.Outputs[i].Values, y.Outputs[i].Values);
                    sensitivity[i] = Math.Max(sensitivity[i], Math.Max(l2, max));
                }
            }
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{caseName} on {lane} vs {Glm5NextGoldens.BackendOf(reference.Lane)}{(own ? "" : " (a new lane)")} ({bound.Rule} {bound.Value:E2}): {n} outputs, " +
            $"{bitEqual} bit-equal; per output relL2 {string.Join(" ", distances.Select(d => d.L2.ToString("E1", CultureInfo.InvariantCulture)))}; " +
            $"the frozen legacy lanes' disagreement {string.Join(" ", sensitivity.Select(d => d.ToString("E1", CultureInfo.InvariantCulture)))}"));

        double[] units = Enumerable.Repeat(bound.Value, n).ToArray();
        if (f32)
        {
            int tf32Flips = 0, maxTf32Flips = backend == BackendType.Mlx ? Math.Max(2, (int)Math.Ceiling(0.1 * n)) : 0;
            for (int i = 0; i < n; i++)
            {
                double d = Math.Max(distances[i].L2, distances[i].Max);
                if (d <= bound.Value) continue;
                bool legacyFlip = sensitivity[i] > bound.Value && d <= 2 * sensitivity[i];
                bool tf32Flip = !legacyFlip && tf32Flips < maxTf32Flips && d <= 0.6;
                if (tf32Flip) tf32Flips++;
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  output {i}: {d:E3} above {bound.Value:E2}; the frozen legacy lanes disagree there by {sensitivity[i]:E3} -> " +
                    $"{(legacyFlip ? "allowed (within twice their disagreement)" : tf32Flip ? "allowed (M2: a TF32 flip on MLX)" : "FAIL")}"));
                Assert.True(legacyFlip || tf32Flip, $"{caseName} output {i} on {lane}: {d:E3} above the bound {bound.Value:E2}");
            }
        }
        else
        {
            // Allowance Q1: the median against the reference within the design's unit, or non-inferior from the exact
            // arithmetic (the runtime on the managed executor with F32 products: FloatProductsForTests; its tower in F32), the same
            // tokens and image.
            var exact = RunRuntime(spec, BackendType.Cpu, dir, reference.Tokens, prepare: m => m.FloatProductsForTests = true).Result;
            double median = distances.Select(d => d.L2).OrderBy(v => v).ElementAt(n / 2);
            double legacyExact = Enumerable.Range(0, n).Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], reference.Outputs[i].Values).RelL2).OrderBy(v => v).ElementAt(n / 2);
            double runtimeExact = Enumerable.Range(0, n).Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], result.Outputs[i]).RelL2).OrderBy(v => v).ElementAt(n / 2);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  median relL2 {median:E3} (design unit {bound.Value:E2}: {(median <= bound.Value ? "PASS" : "FAIL")}); from the exact arithmetic: legacy " +
                $"{legacyExact:E3}, runtime {runtimeExact:E3} ({runtimeExact / Math.Max(legacyExact, 1e-30):F2}x; Q1 holds to {Glm5NextRuntimeGoldensTests.Q8NonInferiority}x)"));
            Assert.True(median <= bound.Value || runtimeExact <= Glm5NextRuntimeGoldensTests.Q8NonInferiority * legacyExact,
                $"{caseName} on {lane}: median {median:E3} above {bound.Value:E2} and {runtimeExact:E3} from the exact arithmetic (the legacy {legacyExact:E3})");
            double unit = Math.Max(bound.Value, legacyExact);
            for (int i = 0; i < n; i++) units[i] = unit;
            var spikes = Enumerable.Range(0, n).Where(i => distances[i].L2 > 4 * unit).ToArray();
            int allowed = Math.Max(2, (int)Math.Ceiling(0.1 * n));
            foreach (int i in spikes)
                output.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  output {i}: relL2 {distances[i].L2:E3} above 4 x {unit:E2} (legacy lanes {sensitivity[i]:E3})"));
            Assert.True(spikes.Length <= allowed, $"{caseName} on {lane}: {spikes.Length} outputs above 4x their unit (Q2: at most {allowed})");
            Assert.True(distances.All(d => d.L2 <= 0.6), $"{caseName} on {lane}: an output {distances.Max(d => d.L2):E3} from the frozen one");
            for (int i = 0; i < n; i++)
            {
                if (spikes.Contains(i)) continue;
                float[] want = reference.Outputs[i].Values;
                double tie = 2 * unit * reference.Outputs.Max(o => o.MaxAbs);
                (int top, float margin) = Glm5NextRuntimeGoldensTests.TopMargin(want);
                if (margin > tie)
                    Assert.True(Glm5NextGoldens.ArgMax(result.Outputs[i]) == top,
                        $"{caseName} output {i} on {lane}: argmax {Glm5NextGoldens.ArgMax(result.Outputs[i])}, frozen {top} (margin {margin:F4} above the near-tie bound {tie:F4})");
            }
        }

        // Our greedy choices against the reference's tokens, to the first near-tie.
        for (int s = 0; s < Glm5NextVisionGoldens.GreedySteps; s++)
        {
            int i = first + s, ours = Glm5NextGoldens.ArgMax(result.Outputs[i]), want = reference.Tokens[s];
            if (ours == want) continue;
            float[] at = reference.Outputs[i].Values;
            double tie = 2 * units[i] * reference.Outputs.Max(o => o.MaxAbs);
            int rank = at.Count(v => v > at[ours]);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  greedy parts at step {s}: {ours} for the frozen {want} (rank {rank}, {at[want] - at[ours]:F5} below it; tie bound {tie:F5})"));
            Assert.True(rank < 4 && at[want] - at[ours] < tie, $"{caseName} on {lane}: greedy parts at step {s}, not at a near-tie");
            return;
        }
        output.WriteLine($"  greedy: {Glm5NextVisionGoldens.GreedySteps}/{Glm5NextVisionGoldens.GreedySteps} tokens equal");
    }

    /// <summary>A new lane for images (the legacy's managed text path drops them): held to the frozen ggml_cpu answers.</summary>
    [Theory]
    [MemberData(nameof(AnswerCases))]
    public void AnswersOnTheManagedBackendMatchFrozenLegacy(string caseName) => VerifyAnswers(output, BackendType.Cpu, caseName, _dir);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(AnswerCases))]
    public void AnswersOnGgmlCpuMatchFrozenLegacy(string caseName) => VerifyAnswers(output, BackendType.GgmlCpu, caseName, _dir);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(AnswerCases))]
    public void AnswersOnGgmlMetalMatchFrozenLegacy(string caseName) => VerifyAnswers(output, BackendType.GgmlMetal, caseName, _dir);

    /// <summary>MLX, a new lane: held to the frozen ggml_cpu answers.</summary>
    [MlxTheory]
    [MemberData(nameof(AnswerCases))]
    public void AnswersOnMlxMatchFrozenLegacy(string caseName) => VerifyAnswers(output, BackendType.Mlx, caseName, _dir);

    /// <summary>ggml_cuda (the VM, after its legacy freeze).</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(AnswerCases))]
    public void AnswersOnGgmlCudaMatchFrozenLegacy(string caseName) => VerifyAnswers(output, BackendType.GgmlCuda, caseName, _dir);

    /// <summary>Direct CUDA (the VM, after its legacy freeze).</summary>
    [CudaTheory]
    [MemberData(nameof(AnswerCases))]
    public void AnswersOnDirectCudaMatchFrozenLegacy(string caseName) => VerifyAnswers(output, BackendType.Cuda, caseName, _dir);

    // ---------------------------------------------------------------- the runtime's own rules

    /// <summary>An image reaches the text model: the answer with the image's rows differs from the answer the same tokens get
    /// with the placeholders' own embeddings (nothing queued).</summary>
    [Fact]
    public void AnImageChangesTheAnswer()
    {
        var spec = Glm5NextVisionGoldens.Spec("g5n-vis-f32/image");
        var with = RunRuntime(spec, BackendType.Cpu, _dir).Result;
        string text = Glm5NextVisionGoldens.WriteText(spec.Text, _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(text, BackendType.Cpu);
        var without = spec.Script(new Glm5NextVisionGoldens.Arm(model, null, QueueImages: false), with.Tokens);
        double d = MuseGlimmerGoldens.Distance(without.Outputs[0], with.Outputs[0]).RelL2;
        output.WriteLine($"the image moves the prompt's logits by {d:E3} (relL2 from the text-only answer)");
        Assert.True(d > 1e-2, $"the image moved the answer by only {d:E3}");
    }

    /// <summary>Whole-layer stages answer an image as one device, bit for bit (managed): the media rows enter on the first
    /// stage, the streams cross the boundaries.</summary>
    [Theory]
    [InlineData("g5n-vis-f32/two-images", 2)]
    [InlineData("g5n-vis/later-call", 4)]
    public void StagesAnswerAnImageAsOneDevice(string caseName, int stages)
    {
        var spec = Glm5NextVisionGoldens.Spec(caseName);
        var one = RunRuntime(spec, BackendType.Cpu, _dir).Result;
        var staged = RunRuntime(spec, BackendType.Cpu, _dir, one.Tokens, layerSplit: stages).Result;
        for (int i = 0; i < one.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(staged.Outputs[i]),
                $"{caseName} on {stages} stages, output {i}: {MuseGlimmerGoldens.Distance(one.Outputs[i], staged.Outputs[i]).RelL2:E3} from one device");
        output.WriteLine($"{caseName}: {stages} stages, {one.Outputs.Count} outputs bit-equal to one device");
    }

    private string Png(string name, int width, int height, int seed)
    {
        Directory.CreateDirectory(_dir);
        var rgb = new byte[width * height * 3];
        new Random(seed).NextBytes(rgb);
        string path = Path.Combine(_dir, name);
        using var image = new ImageMagick.MagickImage(rgb, new ImageMagick.PixelReadSettings((uint)width, (uint)height, ImageMagick.StorageType.Char, "RGB"));
        image.Write(path, ImageMagick.MagickFormat.Png);
        return path;
    }

    /// <summary>
    /// Through the model's multimodal injector: a prompt with two <c>&lt;|image|&gt;</c> placeholders expands into two spans of
    /// the images' merged rows (GLM-5.3 Flash's processor: the minimum budget upscales a small image), whose rows the injector
    /// queues; the forward answers as the same images processed, encoded by the tower and queued by hand, bit for bit.
    /// </summary>
    [Fact]
    public void ImagesExpandThroughTheInjectorAsTheTowersRows()
    {
        string a = Png("a.png", 120, 80, 3), b = Png("b.png", 60, 90, 4);
        var spec = Glm5NextVisionGoldens.Spec("g5n-vis-f32/image");
        string tower = Glm5NextVisionGoldens.WriteTower(spec.Tower, _dir), text = Glm5NextVisionGoldens.WriteText(spec.Text, _dir);
        int[] words = Glm5NextVisionGoldens.TextTokens(30, 0x77u);
        List<int> Tokens() => words[..10].Append(Glm5NextVisionGoldens.ImageToken).Concat(words[10..20]).Append(Glm5NextVisionGoldens.ImageToken)
            .Concat(words[20..]).ToList();
        List<float[]> Run(bool injector)
        {
            using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
            using var m = Assert.IsType<Glm5NextRuntimeModel>(GlmDsaArchitecture.CreateRuntimeModel(text, BackendType.Cpu));
            m.LoadVisionEncoder(tower);
            int[] expanded;
            if (injector)
            {
                var history = new List<ChatMessage> { new() { Role = "user", Content = "Compare.", ImagePaths = new() { a, b } } };
                expanded = m.MultimodalInjector.ProcessPromptTokens(history, Tokens(), "img").ToArray();
                var spans = m.MultimodalInjector.GetPreparedMediaSpans("img");
                Assert.Equal(2, spans.Count);
                output.WriteLine($"spans [{spans[0].Start}, {spans[0].End}) and [{spans[1].Start}, {spans[1].End}) in {expanded.Length} tokens");
                Assert.True(m.MultimodalInjector.QueuePromptEmbeddings(0, "img"), "the injector queued no rows");
            }
            else
            {
                var processor = new GlmNextImageProcessor(m.VisionEncoder.PatchSize, m.VisionEncoder.SpatialMergeSize);
                var rows = new List<Tensor>();
                foreach (string f in new[] { a, b })
                {
                    var (pixels, h, w) = processor.ProcessImage(f);
                    rows.Add(m.VisionEncoder.Encode(pixels, h, w));
                }
                int n0 = (int)rows[0].Sizes[0], n1 = (int)rows[1].Sizes[0];
                expanded = words[..10].Concat(Enumerable.Repeat(Glm5NextVisionGoldens.ImageToken, n0)).Concat(words[10..20])
                    .Concat(Enumerable.Repeat(Glm5NextVisionGoldens.ImageToken, n1)).Concat(words[20..]).ToArray();
                m.SetVisionEmbeddings(rows[0], 10);
                m.SetVisionEmbeddings(rows[1], 10 + n0 + 10);
            }
            m.ResetKVCache();
            var outputs = new List<float[]> { (float[])m.Forward(expanded).Clone() };
            if (injector) m.MultimodalInjector.ClearPreparedPromptState("img");
            foreach (int t in Glm5NextVisionGoldens.TextTokens(3, 0x99u)) outputs.Add((float[])m.Forward(new[] { t }).Clone());
            return outputs;
        }
        var byInjector = Run(injector: true);
        var byHand = Run(injector: false);
        for (int i = 0; i < byHand.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(byHand[i]) == MuseGlimmerGoldens.Sha(byInjector[i]),
                $"output {i}: the injector's images answer {MuseGlimmerGoldens.Distance(byHand[i], byInjector[i]).RelL2:E3} from the tower's rows queued by hand");
        output.WriteLine($"two images through the injector: {byHand.Count} outputs bit-equal to the tower's rows queued by hand");
    }

    /// <summary>
    /// The engine with the prefix cache: turn 2, a follow-up about turn 1's image, reuses the cache through the image and the
    /// whole previous turn and generates as a cold engine; a conversation with another image in the same place reuses at most
    /// the text before the span and generates as a cold engine (managed backend).
    /// </summary>
    [Fact]
    public async System.Threading.Tasks.Task TheEngineReusesPastTheImageAndNotPastAnotherOne()
    {
        string imageA = Png("ea.png", 84, 56, 31), imageB = Png("eb.png", 84, 56, 32);
        var spec = Glm5NextVisionGoldens.Spec("g5n-vis-f32/image");
        string tower = Glm5NextVisionGoldens.WriteTower(spec.Tower, _dir), text = Glm5NextVisionGoldens.WriteText(spec.Text, _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using var model = Assert.IsType<Glm5NextRuntimeModel>(GlmDsaArchitecture.CreateRuntimeModel(text, BackendType.Cpu));
        model.LoadVisionEncoder(tower);
        int[] words = Glm5NextVisionGoldens.TextTokens(80, 0x4242u);
        List<int> Turn1() => words[..20].Append(Glm5NextVisionGoldens.BeginOfImage).Append(Glm5NextVisionGoldens.ImageToken)
            .Append(Glm5NextVisionGoldens.EndOfImage).Concat(words[20..30]).ToList();
        List<ChatMessage> History(string picture) => new() { new() { Role = "user", Content = "Describe.", ImagePaths = new() { picture } } };
        var config = new TensorSharp.Runtime.Scheduling.SchedulerConfig
        {
            MaxNumBatchedTokens = 4096, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 1024, SoloPrefillChunkSize = 1024,
            NumBlocks = 64, BlockSize = 256, EnablePrefixCaching = true, DecodeQuantumTokens = 256,
        };
        async System.Threading.Tasks.Task<(int Reused, List<int> Output, int Start, int End, int Prompt)> Generate(
            TensorSharp.Runtime.Scheduling.InferenceEngine engine, List<int> tokens, List<ChatMessage> history, string id)
        {
            List<int> expanded;
            IReadOnlyList<TensorSharp.Runtime.Scheduling.PromptMediaSpan> spans;
            lock (model.GpuComputeLock)
            {
                expanded = model.MultimodalInjector.ProcessPromptTokens(history, new List<int>(tokens), id);
                spans = model.MultimodalInjector.GetPreparedMediaSpans(id);
            }
            try
            {
                var seq = new TensorSharp.Runtime.Scheduling.SequenceState(id, new List<int>(expanded), 8, 256, SamplingConfig.Greedy,
                    mediaSpans: spans, cacheScope: "glm5next-vision");
                var handle = engine.SubmitRequest(seq);
                var produced = new List<int>();
                await foreach (int t in handle.Tokens.ReadAllAsync()) produced.Add(t);
                var completion = await handle.Completion;
                var span = Assert.Single(spans);
                return (completion.PrefixCacheReusedTokens, produced, span.Start, span.End, expanded.Count);
            }
            finally
            {
                model.MultimodalInjector.ClearPreparedPromptState(id);
            }
        }
        List<int> Turn2(List<int> reply) => Turn1().Concat(reply).Concat(words[30..50]).ToList();
        (int Reused, List<int> Output, int Start, int End, int Prompt) a1, a2, b1;
        using (var engine = new TensorSharp.Runtime.Scheduling.InferenceEngine(model, config, Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance))
        {
            a1 = await Generate(engine, Turn1(), History(imageA), "a1");
            a2 = await Generate(engine, Turn2(a1.Output), History(imageA), "a2");
            b1 = await Generate(engine, Turn1(), History(imageB), "b1");
        }
        List<int> coldA2, coldB1;
        using (var engine = new TensorSharp.Runtime.Scheduling.InferenceEngine(model, config, Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance))
            coldA2 = (await Generate(engine, Turn2(a1.Output), History(imageA), "cold-a2")).Output;
        using (var engine = new TensorSharp.Runtime.Scheduling.InferenceEngine(model, config, Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance))
            coldB1 = (await Generate(engine, Turn1(), History(imageB), "cold-b1")).Output;
        output.WriteLine($"image span [{a1.Start}, {a1.End}); turn 1: {a1.Prompt} prompt + {a1.Output.Count} generated; turn 2 reused {a2.Reused}; " +
            $"another image reused {b1.Reused}");
        output.WriteLine($"  A2 {string.Join(",", a2.Output)} | cold {string.Join(",", coldA2)}");
        output.WriteLine($"  B1 {string.Join(",", b1.Output)} | cold {string.Join(",", coldB1)}");
        Assert.True(a2.Reused >= a1.End, $"the follow-up reused {a2.Reused} tokens, stopping before the image ends at {a1.End}");
        Assert.True(b1.Reused <= a1.Start, $"another image reused {b1.Reused} tokens, past its span's start {a1.Start}");
        Assert.Equal(coldA2, a2.Output);
        Assert.Equal(coldB1, b1.Output);
    }

    /// <summary>
    /// A tower loaded on ggml_metal after the legacy encoder was loaded and disposed gives the rows the same tower gave before
    /// (bit for bit). The legacy encoder leaves its native device-copy cache entries behind (its tensors freed without their
    /// wrapped buffers released); bound by address and size alone, a later weight allocated at a freed address read the freed
    /// pages (the tower's rows 0.6 relative L2 off at the production widths, before NetworkWeights dropped stale copies at load).
    /// Tensors of a few MB (the medium tower here: blocks of 1024) are page-aligned and wrapped, as the real tower's are. The
    /// legacy's own drift on reload is printed (its defect; it is not fixed, D12).
    /// </summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void ATowerLoadedAfterTheLegacyEncoderWasFreedKeepsItsRows()
    {
        string path = QwenVLSyntheticMmprojBuilder.WriteGlmOcr(Path.Combine(_dir, "medium.gguf"), new QwenVLSyntheticMmprojBuilder.GlmOcrSpec
        {
            Hidden = 1024, Heads = 16, Intermediate = 4096, Blocks = 2, ProjectionDim = 1024, MergerIntermediate = 1024, GateUpStd = 1f,
        });
        var allocator = new TensorSharp.GGML.GgmlAllocator(new TensorSharp.GGML.GgmlContext([0], TensorSharp.GGML.GgmlBackendType.Metal), 0);
        float[] pixels = Glm5NextVisionGoldens.Wide.Pixels();
        int h = Glm5NextVisionGoldens.Wide.Height, w = Glm5NextVisionGoldens.Wide.Width;
        float[] Tower()
        {
            using var tower = QwenVLVisionTower.FromGlmOcr(path, allocator, BackendType.GgmlMetal);
            using Tensor rows = tower.Encode(pixels, h, w);
            return rows.GetElementsAsFloat(checked((int)rows.ElementCount()));
        }
        float[] Legacy()
        {
            using var legacy = new GlmNextVisionEncoder(path, allocator);
            using Tensor rows = legacy.Encode(pixels, h, w);
            return rows.GetElementsAsFloat(checked((int)rows.ElementCount()));
        }
        float[] t0 = Tower(), l1 = Legacy(), t1 = Tower(), l2 = Legacy(), t2 = Tower();
        var first = Glm5NextVisionGoldens.TowerDistance(new[] { l1 }, new[] { t0 }, 1024);
        var legacyAgain = Glm5NextVisionGoldens.TowerDistance(new[] { l1 }, new[] { l2 }, 1024);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"tower vs the legacy's first load: summed 1-cos {first.Summed:E3}, relL2 {first.WorstRelL2:E3}; the legacy reloaded vs its first load: " +
            $"summed 1-cos {legacyAgain.Summed:E3}, relL2 {legacyAgain.WorstRelL2:E3}; the tower after each legacy load: relL2 " +
            $"{MuseGlimmerGoldens.Distance(t0, t1).RelL2:E3}, {MuseGlimmerGoldens.Distance(t0, t2).RelL2:E3} from its first load"));
        Assert.True(MuseGlimmerGoldens.Sha(t0) == MuseGlimmerGoldens.Sha(t1) && MuseGlimmerGoldens.Sha(t0) == MuseGlimmerGoldens.Sha(t2),
            "a tower loaded after the legacy encoder was freed gave other rows than its first load");
        Assert.True(first.MinCos >= F32RowCosine, $"the tower's rows are {first.MinCos:F9} (cosine) from the legacy's first load");
    }

    /// <summary>An mmproj that is not GLM-5.3 Flash's (another projector type, or rows of another width) is refused at load,
    /// naming the mismatch; the model keeps no tower.</summary>
    [Fact]
    public void MismatchedMmprojsAreRefused()
    {
        string text = Glm5NextVisionGoldens.WriteText("g5n-vis-f32", _dir);
        string qwen = QwenVLSyntheticMmprojBuilder.Write(Path.Combine(_dir, "qwen.gguf"));
        string narrow = QwenVLSyntheticMmprojBuilder.WriteGlmOcr(Path.Combine(_dir, "narrow.gguf"),
            new QwenVLSyntheticMmprojBuilder.GlmOcrSpec { ProjectionDim = 128 });
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using var m = Assert.IsType<Glm5NextRuntimeModel>(GlmDsaArchitecture.CreateRuntimeModel(text, BackendType.Cpu));
        var e1 = Assert.Throws<NotSupportedException>(() => m.LoadVisionEncoder(qwen));
        Assert.Contains("qwen3vl_merger", e1.Message);
        var e2 = Assert.Throws<NotSupportedException>(() => m.LoadVisionEncoder(narrow));
        Assert.Contains("rows of 128", e2.Message);
        Assert.False(((TensorSharp.Models.Architecture.IVisionCapableModel)m).IsVisionEncoderLoaded);
        output.WriteLine($"refused: {e1.Message} | {e2.Message}");
    }

    /// <summary>
    /// The weights each backend's tower multiplies (its default policy, built on the managed executor so that no device is
    /// needed): F32 copies of the BF16 matrices (the legacy held every weight F32), but on ggml_cpu on ARM64 the file's BF16 (as
    /// fast again at the same distance: TensorSharp's BF16 products there keep the activations F32; ggml-cpu's own, on x64,
    /// rounds them to BF16, so x64 takes F32 too); the merger's conv kernel as the re-laid-out linear in either format; on MLX
    /// the F32 values at their nearest TF32 where its F32 products truncate.
    /// </summary>
    [Theory]
    [InlineData(BackendType.Cpu, GraphFormat.F32)]
    [InlineData(BackendType.GgmlCpu, GraphFormat.BF16)]
    [InlineData(BackendType.GgmlMetal, GraphFormat.F32)]
    [InlineData(BackendType.GgmlCuda, GraphFormat.F32)]
    [InlineData(BackendType.GgmlVulkan, GraphFormat.F32)]
    [InlineData(BackendType.Cuda, GraphFormat.F32)]
    [InlineData(BackendType.Mlx, GraphFormat.F32)]
    public void ProductWeightsTakeEachBackendsFormat(BackendType backend, int format)
    {
        string path = Glm5NextVisionGoldens.WriteTower("glmocr", _dir);
        var allocator = new CpuAllocator(BlasEnum.DotNet);
        using var tower = QwenVLVisionTower.FromGlmOcr(path, allocator, backend, new ManagedGraphExecutor(allocator), policy: null);
        Assert.Equal(QwenVLVisionTower.GlmOcrPolicy.For(backend), tower.Policy);
        if (backend == BackendType.GgmlCpu && !QwenVLVisionTower.GlmOcrPolicy.GgmlCpuBFloat16ProductsKeepF32Activations)
            format = GraphFormat.F32;
        foreach (string name in new[] { "v.blk.0.attn_qkv.weight", "v.blk.1.ffn_down.weight", "mm.patch_merger.linear", "mm.gate.weight" })
        {
            NetworkWeight w = tower.Weights.Get(name);
            Assert.Equal(format, w.Format);
            Assert.Equal(format == GraphFormat.F32, w.Quantized == null);
        }
        Assert.Equal(4 * 256, tower.Weights.Get("mm.patch_merger.linear").RowWidth);
        output.WriteLine($"{backend}: {tower.Policy}");
    }

    /// <summary>The merger's conv kernel re-laid out as the linear over block-ordered rows: W2[o][p w + c] = W[o][c 4 + p]
    /// (the legacy's layout), the BF16 values kept (a permutation) where the backend keeps the file's format.</summary>
    [Fact]
    public void TheMergerKernelIsReadAsALinearOverTheBlockOrderedRows()
    {
        string path = Glm5NextVisionGoldens.WriteTower("glmocr-f32", _dir);
        var allocator = new CpuAllocator(BlasEnum.DotNet);
        using var tower = QwenVLVisionTower.FromGlmOcr(path, allocator, BackendType.Cpu, new ManagedGraphExecutor(allocator), policy: null);
        using var gguf = new GgufFile(path);
        GgufTensorInfo info = gguf.Tensors["mm.patch_merger.weight"];
        var kernel = new float[info.NumElements];
        gguf.ReadTensorDataToFloat32(info, kernel, kernel.LongLength);
        float[] linear = tower.Weights.ReadF32("mm.patch_merger.linear");
        int width = 256, outs = (int)info.Shape[3];
        for (int o = 0; o < outs; o += 37)
            for (int c = 0; c < width; c += 13)
                for (int p = 0; p < 4; p++)
                    Assert.Equal(kernel[(long)o * 4 * width + c * 4 + p], linear[(long)o * 4 * width + p * width + c]);
    }
}
