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
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash on the shared decoder runtime (<see cref="Glm5NextRuntimeModel"/>, stage S2 of docs/design/glm53flash-unified.md)
/// held to the legacy model's outputs frozen per Mac lane in stage S0 (<see cref="Glm5NextGoldens"/>) with the section 6.1 gates:
/// <list type="bullet">
/// <item><b>F32 fixture</b> (<c>g5n-f32</c>): every output within max(10 x the lane's legacy uneven-chunking spread, 1e-4) in
/// relative L2 and in largest difference over the largest frozen value (cpu 1e-4, ggml_cpu 1e-4, ggml_metal 8.9e-4); an output
/// where two frozen legacy lanes themselves disagree past its bound (a pool or an expert that flips at a near-tie) is held to
/// twice their distance there (DeepSeek's S2/S3 allowance; each use printed).</item>
/// <item><b>Q8_0 fixture</b> (<c>g5n</c>): the median output's relative L2 within max(the lane's legacy uneven-chunking spread,
/// 1e-3) (D15's floor: cpu 1e-3, ggml_cpu 7.4e-3, ggml_metal 1e-3), every output within 4x that, the argmax equal wherever the
/// frozen top-2 margin is above the near-tie bound (2 x the bound x the largest frozen logit).</item>
/// <item><b>The managed lane past the sparse budget</b> (D1): the legacy's managed path does not pool, so on <c>cpu</c> the
/// outputs of calls that select (a row sees more than top_k + kpool - 1 = 67 cells) are held to the frozen <c>ggml_cpu</c>
/// lane under the cross-backend rule (F32: 10 x the frozen cpu~ggml_cpu dense-regime spread; Q8_0: ggml_cpu's median rule),
/// and to the frozen <c>cpu</c> lane where every row is within the budget.</item>
/// <item><b>MLX</b> (a new lane, no legacy): held to the frozen <c>ggml_cpu</c> lane under the same cross-backend rule, its F32
/// outputs with allowance M (its products truncate to TF32 on M5: twice the widest F32 distance between the frozen native
/// lanes where they select alike) and M2 (at most two outputs or a tenth of a case where TF32 flips a near-tied pool or
/// expert, none past 0.6).</item>
/// <item><b>Q8_0 allowances</b> (Q1: the median gate as non-inferiority from the exact F32-product arithmetic, within 1.2x the
/// reference legacy lane's, on every lane; Q2: at most two outputs or a tenth past 4x, none past 0.6), with their evidence in
/// the design's section 6.1; the design's own median verdict is printed beside them. Three VM-lane cases take decision D41's
/// rule instead of Q1 (<see cref="CrossLaneD41"/>: the frozen lanes' cross-lane distance on the case).</item>
/// <item><b>Greedy and speculative scripts</b> are teacher-forced on the reference lane's tokens (so every output compares
/// however our own choice parts); our greedy choices and accepted counts must equal the frozen ones up to the first near-tie.</item>
/// </list>
/// The runtime's own chunking spread is printed; a decode step that advances the previous graph answers as one traced again.
/// </summary>
public sealed class Glm5NextRuntimeGoldensTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-runtime-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static Glm5NextGoldens.CaseSpec Spec(string name) => Glm5NextGoldens.Cases.Single(c => c.Name == name);

    /// <summary>The K/V cache rows each lane runs with: the legacy's own on its lanes (F32 on the managed one, F16 in the native
    /// executor), F16 on MLX (as the ggml_cpu lane it is held to).</summary>
    internal static KvCacheDtype CacheDtype(BackendType backend) => backend == BackendType.Cpu ? KvCacheDtype.F32 : KvCacheDtype.F16;

    /// <summary>Runs <paramref name="script"/> on the runtime family over <paramref name="fixture"/>'s checkpoint.</summary>
    internal static (string FixtureSha, Glm5NextGoldens.Result Result) RunRuntime(string fixture, BackendType backend, string dir,
        Func<ModelBase, Glm5NextGoldens.Result> script, Action<StandardDecoderModel> prepare = null, Action<StandardDecoderModel> inspect = null,
        int layerSplit = 1)
    {
        string path = Glm5NextGoldens.WriteFixture(fixture, dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(CacheDtype(backend));
        using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, backend, layerSplitDegree: layerSplit);
        var family = Assert.IsType<Glm5NextRuntimeModel>(model);
        Assert.Equal("glm5next", model.Config.Architecture);
        prepare?.Invoke(family);
        Glm5NextGoldens.Result result = script(model);
        Assert.True(family.GraphRuns > 0, "the runtime family ran no graph");
        inspect?.Invoke(family);
        return (MuseGlimmerGoldens.FileSha(path), result);
    }

    // ---------------------------------------------------------------- teacher-forced scripts

    /// <summary>The greedy case's prompt, then the reference's tokens one at a time.</summary>
    internal static Glm5NextGoldens.Result TeacherForcedGreedy(ModelBase model, int[] tokens)
    {
        int[] t = Glm5NextGoldens.Tokens(48, 0x1B873593u);
        model.ResetKVCache();
        var outputs = new List<float[]> { (float[])model.Forward(t).Clone() };
        foreach (int token in tokens) outputs.Add((float[])model.Forward(new[] { token }).Clone());
        return new Glm5NextGoldens.Result(outputs, tokens);
    }

    /// <summary>The speculative case's protocol (<see cref="Glm5NextGoldens.SpecRollbackScript"/>) on the reference's record:
    /// each round verifies the reference's window and keeps the reference's accepted count (restore, rewind and the accepted
    /// prefix again on a partial rejection), then the reference's plain steps. The outputs are the reference's in count and
    /// order; the tokens returned are the record.</summary>
    internal static Glm5NextGoldens.Result TeacherForcedSpec(ModelBase model, int[] record)
    {
        var target = Assert.IsAssignableFrom<ISpeculativeTarget>(model);
        int vocab = model.Config.VocabSize, window = Glm5NextGoldens.SpecDrafts + 1, at = 0;
        model.ResetKVCache();
        var outputs = new List<float[]> { (float[])model.Forward(Glm5NextGoldens.Tokens(Glm5NextGoldens.SpecPrompt, 0x68E31DA4u)).Clone() };
        for (int round = 0; round < Glm5NextGoldens.SpecRounds; round++)
        {
            int[] w = record[at..(at + window)];
            int accepted = record[at + window];
            at += window + 1;
            int position = target.CacheSeqLen;
            target.SpecEnsureCapacity(position + window);
            target.SpecSnapshotRecurrentState();
            var verify = new float[window * vocab];
            target.SpecForward(w, null, verify, allLogitsRows: true);
            outputs.Add(verify);
            if (accepted == Glm5NextGoldens.SpecDrafts) continue;
            target.SpecRestoreRecurrentState();
            target.SpecRewindCache(position);
            Assert.Equal(position, target.CacheSeqLen);
            var last = new float[vocab];
            target.SpecForward(w[..(accepted + 1)], null, last, allLogitsRows: false);
            outputs.Add(last);
        }
        while (at < record.Length) outputs.Add((float[])model.Forward(new[] { record[at++] }).Clone());
        return new Glm5NextGoldens.Result(outputs, record);
    }

    // ---------------------------------------------------------------- the gates

    /// <summary>
    /// The index of a case's first output whose call has a row past the managed legacy's dense regime (int.MaxValue for none).
    /// The legacy's managed path runs glm-dsa's per-cell indexer (design §2.1), dense while a row sees at most top_k = 64 cells,
    /// where the native executor and the runtime pool and stay dense to top_k + kpool - 1 = 67: the frozen cpu and ggml_cpu
    /// lanes agree to 3e-5 (F32) through the greedy case's 17th output (64 cells) and part from its 18th (65 cells, 1.7e-2).
    /// So the managed lane is held to its own frozen values on the 37-token first call of steps-uneven, the decode case (56
    /// cells) and the greedy case's first 17 outputs (a 48-token prompt, then up to 64 cells), and to ggml_cpu's after.
    /// </summary>
    internal static int FirstOutputPastManagedBudget(string caseName) => caseName.Split('/')[1] switch
    {
        "decode" => int.MaxValue,
        "steps-uneven" => 1,
        "greedy" => Glm5NextGoldens.IndexerTopK - 48 + 1,
        _ => 0,
    };

    internal static string NativeLane => Glm5NextGoldens.LaneKey(BackendType.GgmlCpu);

    /// <summary>The worst of relative L2 and largest difference between the frozen prompt in one call and in uneven calls (the
    /// prompt's last call and the decode steps).</summary>
    internal static double LegacyChunkingSpread(string lane, string fixture)
    {
        Glm5NextGoldens.Case whole = Glm5NextGoldens.Find($"{fixture}/sparse", lane), split = Glm5NextGoldens.Find($"{fixture}/steps-uneven", lane);
        Assert.True(whole != null && split != null, $"{fixture}: no frozen chunking cases on {lane}");
        int skip = split.Outputs.Length - whole.Outputs.Length;
        double worst = 0;
        for (int i = 0; i < whole.Outputs.Length; i++)
        {
            var (l2, max) = MuseGlimmerGoldens.Distance(whole.Outputs[i].Values, split.Outputs[skip + i].Values);
            worst = Math.Max(worst, Math.Max(l2, max));
        }
        return worst;
    }

    /// <summary>The frozen cpu~ggml_cpu distance in the dense regime (every dense output of every case of
    /// <paramref name="fixture"/>, the worst of relative L2 and largest difference): the cross-backend rule's unit.</summary>
    internal static double LegacyDenseCrossSpread(string fixture)
    {
        double worst = 0;
        string cpu = Glm5NextGoldens.LaneKey(BackendType.Cpu);
        foreach (var spec in Glm5NextGoldens.Cases.Where(c => c.Fixture == fixture))
        {
            Glm5NextGoldens.Case a = Glm5NextGoldens.Find(spec.Name, cpu), b = Glm5NextGoldens.Find(spec.Name, NativeLane);
            if (a == null || b == null) continue;
            int dense = Math.Min(FirstOutputPastManagedBudget(spec.Name), Math.Min(a.Outputs.Length, b.Outputs.Length));
            for (int i = 0; i < dense; i++)
            {
                var (l2, max) = MuseGlimmerGoldens.Distance(a.Outputs[i].Values, b.Outputs[i].Values);
                worst = Math.Max(worst, Math.Max(l2, max));
            }
        }
        Assert.True(worst > 0, $"{fixture}: no dense output where the frozen cpu and ggml_cpu lanes compare");
        return worst;
    }

    /// <summary>Allowance M: twice the widest distance (the worse of relative L2 and largest difference) between the frozen
    /// ggml_cpu and ggml_metal lanes over every output of the F32 cases where they select alike (their distance below 1e-2: a
    /// pool that flips between them moves an output 4.6e-2 and more, F32 arithmetic 1e-4).</summary>
    internal static double MlxF32Bound()
    {
        string metal = Glm5NextGoldens.Lanes.FirstOrDefault(l => Glm5NextGoldens.BackendOf(l) == "ggml_metal");
        Assert.True(metal != null, "no frozen ggml_metal lane");
        double worst = 0;
        foreach (var spec in Glm5NextGoldens.Cases.Where(c => c.Fixture.EndsWith("-f32", StringComparison.Ordinal)))
        {
            Glm5NextGoldens.Case a = Glm5NextGoldens.Find(spec.Name, NativeLane), b = Glm5NextGoldens.Find(spec.Name, metal);
            if (a == null || b == null || a.Outputs.Length != b.Outputs.Length) continue;
            for (int i = 0; i < a.Outputs.Length; i++)
            {
                if (a.Tokens != null && !TokensAgreeBefore(spec.Name, a.Tokens, b.Tokens, i)) break;
                var (l2, max) = MuseGlimmerGoldens.Distance(a.Outputs[i].Values, b.Outputs[i].Values);
                double d = Math.Max(l2, max);
                if (d < 1e-2) worst = Math.Max(worst, d);
            }
        }
        return 2 * worst;
    }

    /// <summary>Per output, the widest distance between two frozen legacy lanes that compute the same algorithm there (the
    /// native ones everywhere; the managed one too where the output is dense), counted only while the two lanes read the same
    /// tokens before it.</summary>
    internal static double[] LegacySensitivity(string caseName, int outputs)
    {
        var result = new double[outputs];
        int selecting = FirstOutputPastManagedBudget(caseName);
        var lanes = Glm5NextGoldens.Lanes.Select(l => (Lane: l, Case: Glm5NextGoldens.CasesOf(l).TryGetValue(caseName, out var c) ? c : null))
            .Where(x => x.Case != null && x.Case.Outputs.Length == outputs).ToArray();
        for (int a = 0; a < lanes.Length; a++)
            for (int b = a + 1; b < lanes.Length; b++)
            {
                bool managed = Glm5NextGoldens.BackendOf(lanes[a].Lane) == "cpu" || Glm5NextGoldens.BackendOf(lanes[b].Lane) == "cpu";
                Glm5NextGoldens.Case x = lanes[a].Case, y = lanes[b].Case;
                for (int i = 0; i < outputs; i++)
                {
                    if (managed && i >= selecting) break;
                    if (x.Tokens != null && (y.Tokens == null || !TokensAgreeBefore(caseName, x.Tokens, y.Tokens, i))) break;
                    var (l2, max) = MuseGlimmerGoldens.Distance(x.Outputs[i].Values, y.Outputs[i].Values);
                    result[i] = Math.Max(result[i], Math.Max(l2, max));
                }
            }
        return result;
    }

    /// <summary>Whether two token records agree on what was read before output <paramref name="output"/> (greedy: the tokens
    /// before it; the speculative record: compared whole, its outputs follow its rounds).</summary>
    private static bool TokensAgreeBefore(string caseName, int[] a, int[] b, int output)
        => caseName.EndsWith("/greedy", StringComparison.Ordinal)
            ? a.AsSpan(0, Math.Min(output, a.Length)).SequenceEqual(b.AsSpan(0, Math.Min(output, b.Length)))
            : a.AsSpan().SequenceEqual(b);

    /// <summary>The Q8_0 median gate (allowance Q1): the runtime's median distance from the exact (F32-product) arithmetic within
    /// this multiple of the reference legacy lane's (DeepSeek's S2 rule and multiple).</summary>
    internal const double Q8NonInferiority = 1.2;

    /// <summary>
    /// VM-lane Q8_0 cases held by decision D41 (coordinator 12-14: asserted at the frozen lanes' cross-lane distance) instead of
    /// allowance Q1 (printed for them): the runtime's median distance from its lane's frozen legacy within the largest median
    /// distance between that lane's frozen legacy and another lane's on the same case (<see cref="CrossLaneMedian"/>), as the
    /// spread rule holds a lane to what the legacy's own arithmetic varies by. On these cases the legacy lanes themselves part at
    /// selecting-regime outputs (near-tied pools and experts; 2.8-5.5e-2 at single outputs, S6): ggml_cuda's speculative script
    /// (its verify rows on ggml-cuda's multi-row kernels, the legacy's on its single-token ones) and direct CUDA's long prompts
    /// (the selection the legacy engine made like the exact run, the runtime like the GGML lanes). S6 had them 1.24-4.66x the
    /// legacy lane's distance from the exact arithmetic; the design's own median gate (§6.1) and Q2 still bind. ggml_vulkan's
    /// speculative script joined them with ggml 1.3, whose ggml-vulkan gives a verify window's quantized products q8_1
    /// activations (MMVQ, the integer dot product its shaders are now built with) and a decode step's one row F32 ones, as
    /// ggml-cuda's kernels part them (the frozen Vulkan legacy, built without integer dot, ran one kind): on the A40 the runtime
    /// sat 4.4x the legacy lane's distance from the exact arithmetic (3.2e-3 against 7.2e-4), its median 2.9e-3 from the frozen
    /// Vulkan lane against the frozen lanes' 8.4e-3 there (RTX PRO 4000 Blackwell: 3.1e-3 from exact, 3.4e-3 from frozen).
    /// For these cases the unit (the design median gate's, Q2's, the near-ties') is at least the lane's batched-rows bound
    /// (<see cref="Glm5NextRuntimeServingTests.BatchedBound"/>: a verify row is a row of a several-row step).
    /// </summary>
    internal static readonly HashSet<(BackendType Backend, string Case)> CrossLaneD41 = new()
    {
        (BackendType.GgmlCuda, "g5n/spec-rollback"), (BackendType.GgmlVulkan, "g5n/spec-rollback"),
        (BackendType.Cuda, "g5n/sparse"), (BackendType.Cuda, "g5n/steps-uneven"),
    };

    /// <summary>
    /// D41's bound for <paramref name="caseName"/> on <paramref name="lane"/>: over every other frozen lane that serves the case
    /// whole (the managed cpu lane left out: past the budget it is another algorithm, D1) and read the same tokens (a greedy
    /// record before each output, a speculative record whole), the median over the case's outputs of the relative L2 distance
    /// between the two lanes' frozen outputs; the largest of them, and the lane it was measured against. NaN where no lane pairs.
    /// </summary>
    internal static (double Bound, string Against) CrossLaneMedian(string caseName, string lane)
    {
        Glm5NextGoldens.Case own = Glm5NextGoldens.Find(caseName, lane);
        double bound = double.NaN;
        string against = null;
        if (own == null) return (bound, against);
        foreach (string other in Glm5NextGoldens.Lanes)
        {
            if (other == lane || Glm5NextGoldens.BackendOf(other) == "cpu") continue;
            if (!Glm5NextGoldens.CasesOf(other).TryGetValue(caseName, out Glm5NextGoldens.Case y) || y.Outputs.Length != own.Outputs.Length) continue;
            bool sameTokens = own.Tokens == null || (y.Tokens != null && Enumerable.Range(0, own.Outputs.Length).All(i => TokensAgreeBefore(caseName, own.Tokens, y.Tokens, i)));
            if (!sameTokens) continue;
            double median = Median(Enumerable.Range(0, own.Outputs.Length).Select(i => MuseGlimmerGoldens.Distance(own.Outputs[i].Values, y.Outputs[i].Values).RelL2));
            if (double.IsNaN(bound) || median > bound) (bound, against) = (median, Glm5NextGoldens.BackendOf(other));
        }
        return (bound, against);
    }

    private static double Median(IEnumerable<double> values)
    {
        double[] sorted = values.OrderBy(v => v).ToArray();
        return sorted.Length == 0 ? 0 : sorted[sorted.Length / 2];
    }

    internal static (int Top, float Margin) TopMargin(float[] row, int offset = 0, int count = -1)
    {
        if (count < 0) count = row.Length - offset;
        int top = Glm5NextGoldens.ArgMax(row, offset, count);
        float second = float.NegativeInfinity;
        for (int i = 0; i < count; i++)
            if (i != top && row[offset + i] > second) second = row[offset + i];
        return (top, row[offset + top] - second);
    }

    /// <summary>What one output is held to: the frozen case and the bound (F32: per output; Q8_0: the median's unit).</summary>
    private readonly record struct Reference(Glm5NextGoldens.Case Case, double Bound, string Rule);

    /// <summary>The section 6.1 gates of <paramref name="caseName"/> on <paramref name="backend"/> (see the class summary).</summary>
    internal static void VerifyCase(ITestOutputHelper output, BackendType backend, string caseName,
        Func<string, Func<ModelBase, Glm5NextGoldens.Result>, (string FixtureSha, Glm5NextGoldens.Result Result)> run,
        Func<string, Func<ModelBase, Glm5NextGoldens.Result>, (string FixtureSha, Glm5NextGoldens.Result Result)> runExact)
    {
        Glm5NextGoldens.CaseSpec spec = Spec(caseName);
        string fixture = spec.Fixture;
        bool f32 = fixture.EndsWith("-f32", StringComparison.Ordinal);
        bool greedy = caseName.EndsWith("/greedy", StringComparison.Ordinal), speculative = caseName.EndsWith("/spec-rollback", StringComparison.Ordinal);
        Glm5NextGoldens.Case native = Glm5NextGoldens.Find(caseName, NativeLane);
        Assert.True(native != null, $"no frozen legacy {caseName} on {NativeLane}");
        Glm5NextGoldens.Case own = backend == BackendType.Mlx ? null : Glm5NextGoldens.Find(caseName, Glm5NextGoldens.LaneKey(backend));
        Assert.True(backend == BackendType.Mlx || own != null, $"no frozen legacy {caseName} on {Glm5NextGoldens.LaneKey(backend)}");
        int selecting = FirstOutputPastManagedBudget(caseName);
        // The lane whose algorithm each output is held to: the managed lane past the budget and MLX hold to ggml_cpu (D1, D2).
        bool crossPastBudget = backend is BackendType.Cpu or BackendType.Mlx;
        Glm5NextGoldens.Case forcing = crossPastBudget && selecting < native.Outputs.Length ? native : own ?? native;

        double ownSpread = own == null ? double.NaN : LegacyChunkingSpread(own.Lane, fixture);
        double crossUnit = f32 ? 10 * LegacyDenseCrossSpread(fixture) : LegacyChunkingSpread(native.Lane, fixture);
        // MLX's F32 products run at TF32 on M5, truncating their operands (allowance M, DeepSeek's S2 allowance 4, design §11
        // risk 6): its F32 outputs are held to twice the widest F32 distance between the two frozen native lanes at outputs where
        // they select alike, beside the cross-backend rule (the design's verdict printed).
        double mlxF32 = backend == BackendType.Mlx && f32 ? MlxF32Bound() : 0;
        Reference RefOf(int i)
        {
            if (backend == BackendType.Mlx && f32)
                return new Reference(native, Math.Max(crossUnit, mlxF32), "max(10x cpu~ggml_cpu dense, allowance M)");
            if (backend == BackendType.Mlx || (backend == BackendType.Cpu && i >= selecting))
                return new Reference(native, crossUnit, f32 ? "10x cpu~ggml_cpu dense" : "ggml_cpu's median rule");
            return new Reference(own, f32 ? Math.Max(10 * ownSpread, 1e-4) : Math.Max(ownSpread, 1e-3), f32 ? "max(10x lane spread, 1e-4)" : "max(lane spread, 1e-3)");
        }
        if (backend == BackendType.Cpu && greedy && own != null)
            Assert.True(own.Tokens.AsSpan(0, selecting).SequenceEqual(native.Tokens.AsSpan(0, selecting)),
                "the frozen cpu and ggml_cpu greedy tokens part inside the dense regime: the teacher-forced cpu outputs there would read other tokens");

        Func<ModelBase, Glm5NextGoldens.Result> script = greedy ? m => TeacherForcedGreedy(m, forcing.Tokens)
            : speculative ? m => TeacherForcedSpec(m, forcing.Tokens) : spec.Script;
        var (sha, result) = run(fixture, script);
        Assert.True(native.FixtureSha256 == sha, $"{caseName}: the fixture is not the one the legacy outputs were frozen from");
        Assert.Equal(forcing.Outputs.Length, result.Outputs.Count);

        int n = result.Outputs.Count;
        var refs = Enumerable.Range(0, n).Select(RefOf).ToArray();
        var distances = new (double L2, double Max)[n];
        int bitEqual = 0;
        for (int i = 0; i < n; i++)
        {
            Assert.All(result.Outputs[i], v => Assert.True(float.IsFinite(v), $"{caseName} output {i}: a non-finite logit"));
            distances[i] = MuseGlimmerGoldens.Distance(refs[i].Case.Outputs[i].Values, result.Outputs[i]);
            if (refs[i].Case.Outputs[i].Sha256 == MuseGlimmerGoldens.Sha(result.Outputs[i])) bitEqual++;
        }
        double[] sensitivity = LegacySensitivity(caseName, n);
        string lane = Glm5NextGoldens.LaneKey(backend);
        string groups = string.Join("; ", refs.Select((r, i) => (r, i)).GroupBy(x => x.r.Case.Lane + "|" + x.r.Bound).Select(g =>
        {
            var idx = g.Select(x => x.i).ToArray();
            var l2s = idx.Select(i => distances[i].L2).OrderBy(x => x).ToArray();
            return string.Create(CultureInfo.InvariantCulture,
                $"{idx.Length} outputs vs {Glm5NextGoldens.BackendOf(g.First().r.Case.Lane)} ({g.First().r.Rule} {g.First().r.Bound:E2}): median relL2 " +
                $"{l2s[l2s.Length / 2]:E3}, worst relL2 {l2s[^1]:E3}, worst largest-difference {idx.Max(i => distances[i].Max):E3}");
        }));
        string perOutput = string.Join(" ", distances.Select(d => d.L2.ToString("E1", CultureInfo.InvariantCulture)));
        output.WriteLine($"{caseName} on {lane}: {n} outputs, {bitEqual} bit-equal; {groups}; per output relL2 {perOutput}");

        if (f32)
        {
            var over = Enumerable.Range(0, n).Where(i => Math.Max(distances[i].L2, distances[i].Max) > refs[i].Bound).ToArray();
            // Allowance M2 (MLX): a pool or an expert at a near-tie that TF32's truncation flips (at most two outputs or a
            // tenth of a case, none past 0.6; with MLX_ENABLE_TF32=0 every MLX output met the cross-backend rule, design §6.1).
            // ggml_vulkan since ggml 1.3 the same through its cooperative-matrix kernels (F16 arithmetic) on a several-row step's
            // F32 products, a decode row's on F32 mat-vec: on the A40 g5n-f32/spec-rollback's outputs 10 and 11 at 1.3e-2 and
            // 2.5e-2, every other at most 1e-4; with GGML_VK_DISABLE_COOPMAT=1 or GGML_VK_DISABLE_F16=1 every output within
            // the bound; the frozen ggml_cuda lane parts from the frozen Vulkan one there at outputs 8 and 9 (4.7e-2, 9.4e-2).
            int tf32Flips = 0, maxTf32Flips = backend is BackendType.Mlx or BackendType.GgmlVulkan ? Math.Max(2, (int)Math.Ceiling(0.1 * n)) : 0;
            foreach (int i in over)
            {
                double d = Math.Max(distances[i].L2, distances[i].Max);
                bool legacyFlip = sensitivity[i] > refs[i].Bound && d <= 2 * sensitivity[i];
                bool tf32Flip = !legacyFlip && tf32Flips < maxTf32Flips && d <= 0.6;
                if (tf32Flip) tf32Flips++;
                string verdict = legacyFlip ? "allowed (within twice the legacy lanes' disagreement)"
                    : tf32Flip ? $"allowed (M2: a {(backend == BackendType.Mlx ? "TF32 flip on MLX" : "cooperative-matrix flip on ggml_vulkan")})" : "FAIL";
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  output {i}: {d:E3} above the bound {refs[i].Bound:E2}; the frozen legacy lanes disagree there by {sensitivity[i]:E3} -> {verdict}"));
                Assert.True(legacyFlip || tf32Flip,
                    $"{caseName} output {i} on {lane}: relL2 {distances[i].L2:E3}, largest difference {distances[i].Max:E3}, above the bound " +
                    $"{refs[i].Bound:E2}; the frozen legacy lanes' own disagreement there is {sensitivity[i]:E3}");
            }
            if (backend == BackendType.Mlx)
            {
                int pastCross = Enumerable.Range(0, n).Count(i => Math.Max(distances[i].L2, distances[i].Max) > crossUnit);
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  MLX: the cross-backend rule's {crossUnit:E2} (design verdict {(pastCross == 0 ? "PASS" : $"FAIL at {pastCross} output(s)")}); allowance M {mlxF32:E2}"));
            }
            output.WriteLine($"  F32 gate: {(over.Length == 0 ? "PASS" : $"PASS with the allowance at {over.Length} output(s)")}");
        }
        else
        {
            // The exact arithmetic of the quantized model: the runtime on the managed executor with its weights' dequantized values
            // times F32 rows (FloatProductsForTests), the same tokens; each lane's non-inferiority gate below measures from it.
            Glm5NextGoldens.Result exact = runExact(fixture, m => { ((StandardDecoderModel)m).FloatProductsForTests = true; return script(m); }).Result;
            var units = new double[n];
            foreach (var g in refs.Select((r, i) => (r, i)).GroupBy(x => x.r.Case.Lane + "|" + x.r.Bound))
            {
                int[] idx = g.Select(x => x.i).ToArray();
                double unit = g.First().r.Bound;
                double median = Median(idx.Select(i => distances[i].L2));
                string design = median <= unit ? "PASS" : "FAIL";
                string against = Glm5NextGoldens.BackendOf(g.First().r.Case.Lane);
                // Allowance Q1 (the evidence in the design's section 6.1): on the Q8_0 fixture an activation rounding that flips
                // at any 1e-7 difference upstream moves the logits by 5e-3..1e-2, so two implementations that are not op for op
                // the same sit about 8e-3 apart (the frozen cpu~ggml_cpu dense medians 7.9-8.7e-3, ggml_cpu~ggml_metal 7.0-9.4e-3,
                // both above ggml_cpu's own 7.8e-3 chunking spread, ggml_metal's and cpu's ~0-1e-4), and a pool or an expert at a
                // near-tie flips at several outputs of a case (2.9-5.5e-2 between the frozen native lanes). The median gate is
                // then non-inferiority: the runtime's median distance from the exact arithmetic within 1.2x the reference legacy
                // lane's (DeepSeek's S2 rule for its managed lane, on every lane here); the design's median gate is printed.
                double legacyExact = Median(idx.Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], refs[i].Case.Outputs[i].Values).RelL2));
                double runtimeExact = Median(idx.Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], result.Outputs[i]).RelL2));
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  vs {against}: median relL2 {median:E3}, design bound {unit:E2}: design median gate {design}; from the exact (F32-product) " +
                    $"arithmetic: legacy median relL2 {legacyExact:E3}, runtime {runtimeExact:E3} ({runtimeExact / legacyExact:F2}x; held to {Q8NonInferiority}x)"));
                if (CrossLaneD41.Contains((backend, caseName)))
                {
                    (double cross, string pair) = CrossLaneMedian(caseName, g.First().r.Case.Lane);
                    double designUnit = Math.Max(unit, Glm5NextRuntimeServingTests.BatchedBound(fixture, backend));
                    output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"  D41 (the frozen lanes' cross-lane distance): median relL2 {median:E3} from the frozen {against}, held to the frozen " +
                        $"{against}~{pair ?? "none"} median relL2 {cross:E3}: {(median <= cross ? "PASS" : "FAIL")}; Q1 {(runtimeExact <= Q8NonInferiority * legacyExact ? "PASS" : "FAIL")} " +
                        $"(printed); the design median gate (unit {designUnit:E2}) {(median <= designUnit ? "PASS" : "FAIL")}"));
                    Assert.True(!double.IsNaN(cross), $"{caseName} on {lane}: no other frozen lane serves the case with the same tokens (D41's bound)");
                    Assert.True(median <= cross, $"{caseName} vs {against} on {lane}: median relL2 {median:E3} above the frozen lanes' cross-lane distance {cross:E3} ({against}~{pair}, D41)");
                    Assert.True(median <= designUnit, $"{caseName} vs {against} on {lane}: median relL2 {median:E3} above the design bound {designUnit:E2}");
                    unit = designUnit;   // the unit of Q2 and of the near-ties below as well
                }
                else
                    Assert.True(runtimeExact <= Q8NonInferiority * legacyExact,
                        $"{caseName} vs {against} on {lane}: {runtimeExact:E3} from the exact arithmetic, the legacy {legacyExact:E3} (above {Q8NonInferiority}x)");
                unit = Math.Max(unit, legacyExact);
                foreach (int i in idx) units[i] = unit;
            }
            // Every output within 4x its unit, but where a pool or an expert flips at a near-tie inside the network (allowance Q2,
            // DeepSeek's S2 rule): at most two outputs or a tenth of them past it, none past 0.6.
            var spikes = Enumerable.Range(0, n).Where(i => distances[i].L2 > 4 * units[i]).ToArray();
            int allowedSpikes = Math.Max(2, (int)Math.Ceiling(0.1 * n));
            // A spike where the frozen output is the one that left the model's exact arithmetic (its lane's rounding took the other
            // side of a near tie in a pool or an expert) is the reference's flip, not the runtime's, and does not count: the
            // runtime's output within 4x its unit of the exact one, the frozen output past it, and another frozen legacy lane's
            // output within 4x the unit of the runtime's (the legacy took the runtime's side there itself, so a runtime that
            // computes something else, exact arithmetic included, still counts). A lane frozen on one device and run on another
            // meets them: on ggml_vulkan the frozen A40 outputs 5, 6 and 8 of the long prompt sit 3.8e-2 to 4.1e-2 from the exact
            // arithmetic, where the RTX PRO 4000 Blackwell's runtime, the frozen ggml_metal lane and the exact arithmetic agree
            // within 1e-3.
            var fromExact = Enumerable.Range(0, n).Select(i => (Runtime: MuseGlimmerGoldens.Distance(exact.Outputs[i], result.Outputs[i]).RelL2,
                Frozen: MuseGlimmerGoldens.Distance(exact.Outputs[i], refs[i].Case.Outputs[i].Values).RelL2)).ToArray();
            var frozenLanes = Glm5NextGoldens.Lanes.Select(l => Glm5NextGoldens.CasesOf(l).TryGetValue(caseName, out var c) ? c : null)
                .Where(c => c != null && c.Outputs.Length == n).ToArray();
            bool LegacySides(int i) => frozenLanes.Any(c => c.Lane != refs[i].Case.Lane && (c.Tokens == null || refs[i].Case.Tokens == null
                    || TokensAgreeBefore(caseName, c.Tokens, refs[i].Case.Tokens, i))
                && MuseGlimmerGoldens.Distance(c.Outputs[i].Values, result.Outputs[i]).RelL2 <= 4 * units[i]);
            bool FrozenFlip(int i) => fromExact[i].Runtime <= 4 * units[i] && fromExact[i].Frozen > 4 * units[i] && LegacySides(i);
            foreach (int i in spikes)
            {
                string verdict = FrozenFlip(i) ? " -> the frozen output's flip, not counted" : "";
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  output {i}: relL2 {distances[i].L2:E3} above 4 x {units[i]:E2} (the frozen legacy lanes disagree there by {sensitivity[i]:E3}; from the exact arithmetic: runtime {fromExact[i].Runtime:E3}, frozen {fromExact[i].Frozen:E3}{verdict})"));
            }
            int counted = spikes.Count(i => !FrozenFlip(i));
            Assert.True(counted <= allowedSpikes,
                $"{caseName} on {lane}: {counted} outputs above 4x their unit (at most {allowedSpikes}; {spikes.Length - counted} more are the frozen outputs' own flips)");
            Assert.True(distances.All(d => d.L2 <= 0.6), $"{caseName} on {lane}: an output {distances.Max(d => d.L2):E3} from the frozen one");
            // The argmax wherever the frozen top-2 margin is above the near-tie bound (and the output is no allowed spike).
            int checkedRows = 0, nearTies = 0;
            for (int i = 0; i < n; i++)
            {
                if (spikes.Contains(i)) continue;
                float[] want = refs[i].Case.Outputs[i].Values;
                double tie = 2 * units[i] * refs[i].Case.Outputs.Max(o => o.MaxAbs);
                for (int row = 0; row < want.Length / 256; row++)
                {
                    (int top, float margin) = TopMargin(want, row * 256, 256);
                    if (margin <= tie) { nearTies++; continue; }
                    checkedRows++;
                    Assert.True(Glm5NextGoldens.ArgMax(result.Outputs[i], row * 256, 256) == top,
                        $"{caseName} output {i} row {row} on {lane}: argmax {Glm5NextGoldens.ArgMax(result.Outputs[i], row * 256, 256)}, frozen {top} (margin {margin:F4} above the near-tie bound {tie:F4})");
                }
            }
            for (int i = 0; i < n; i++) refs[i] = refs[i] with { Bound = units[i] };
            output.WriteLine($"  Q8_0 gate: PASS with allowances Q1/Q2 ({spikes.Length} spike(s) of at most {allowedSpikes}; argmax checked on {checkedRows} rows, {nearTies} near-ties)");
        }

        // Our own choices against the reference's, to the first near-tie.
        if (greedy) CheckGreedyChoices(output, caseName, lane, refs, result, f32);
        if (speculative) CheckSpeculativeChoices(output, caseName, lane, refs, result);
    }

    /// <summary>Our greedy choice at each step (the argmax of our output, the reference's tokens before it) equals the reference's
    /// token, or parts at a near-tie: our token in the reference's top 4 there and less than the tie bound below it.</summary>
    private static void CheckGreedyChoices(ITestOutputHelper output, string caseName, string lane, Reference[] refs, Glm5NextGoldens.Result result, bool f32)
    {
        int[] want = result.Tokens;
        for (int i = 0; i < want.Length; i++)
        {
            int ours = Glm5NextGoldens.ArgMax(result.Outputs[i]);
            if (ours == want[i]) continue;
            float[] at = refs[i].Case.Outputs[i].Values;
            double tie = 2 * refs[i].Bound * refs[i].Case.Outputs.Max(o => o.MaxAbs);
            int rank = at.Count(v => v > at[ours]);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  greedy parts at step {i}: {ours} for the frozen {want[i]} (rank {rank}, {at[want[i]] - at[ours]:F5} below it; tie bound {tie:F5})"));
            Assert.True(rank < 4 && at[want[i]] - at[ours] < tie,
                $"{caseName} on {lane}: greedy parts at step {i} ({ours} for the frozen {want[i]}, rank {rank}, {at[want[i]] - at[ours]:F5} below it), not a near-tie (bound {tie:F5})");
            return;
        }
        output.WriteLine($"  greedy: {want.Length}/{want.Length} tokens equal");
    }

    /// <summary>Our accepted count per round (the drafts our verify rows' argmax confirm) equals the reference's, or parts at a
    /// near-tie of the reference's verify row.</summary>
    private static void CheckSpeculativeChoices(ITestOutputHelper output, string caseName, string lane, Reference[] refs, Glm5NextGoldens.Result result)
    {
        int window = Glm5NextGoldens.SpecDrafts + 1, at = 0, o = 1;
        var counts = new List<string>();
        for (int round = 0; round < Glm5NextGoldens.SpecRounds; round++)
        {
            int[] w = result.Tokens[at..(at + window)];
            int accepted = result.Tokens[at + window];
            at += window + 1;
            float[] ours = result.Outputs[o], frozen = refs[o].Case.Outputs[o].Values;
            double tie = 2 * refs[o].Bound * refs[o].Case.Outputs.Max(x => x.MaxAbs);
            int a = 0;
            while (a < Glm5NextGoldens.SpecDrafts && Glm5NextGoldens.ArgMax(ours, a * 256, 256) == w[a + 1]) a++;
            counts.Add(a == accepted ? $"{a}" : $"{a} (frozen {accepted})");
            if (a != accepted)
            {
                int row = Math.Min(a, accepted);
                (int top, float margin) = TopMargin(frozen, row * 256, 256);
                Assert.True(margin < tie, $"{caseName} on {lane}: round {round} accepts {a}, the frozen {accepted}, at a verify row whose frozen margin {margin:F5} is above the tie bound {tie:F5}");
            }
            o += accepted == Glm5NextGoldens.SpecDrafts ? 1 : 2;
        }
        output.WriteLine($"  speculative: accepted per round {string.Join(", ", counts)}");
    }

    private void Verify(BackendType backend, string caseName)
        => VerifyCase(output, backend, caseName, (fixture, script) => RunRuntime(fixture, backend, _dir, script),
            (fixture, script) => RunRuntime(fixture, BackendType.Cpu, _dir, script));

    public static TheoryData<string> AllCases()
    {
        var data = new TheoryData<string>();
        foreach (var c in Glm5NextGoldens.Cases) data.Add(c.Name);
        return data;
    }

    // ---------------------------------------------------------------- the lanes

    [Theory]
    [MemberData(nameof(AllCases))]
    public void RuntimeOnTheManagedBackendMatchesFrozenLegacy(string caseName) => Verify(BackendType.Cpu, caseName);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(AllCases))]
    public void RuntimeOnGgmlCpuMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlCpu, caseName);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(AllCases))]
    public void RuntimeOnGgmlMetalMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlMetal, caseName);

    /// <summary>MLX is a new lane (the legacy refused it): held to the frozen ggml_cpu lane under the cross-backend rule.</summary>
    [MlxTheory]
    [MemberData(nameof(AllCases))]
    public void RuntimeOnMlxMatchesFrozenLegacyWithinTheCrossBackendRule(string caseName) => Verify(BackendType.Mlx, caseName);

    /// <summary>The cases a lane's legacy served (S0-VM froze the VM lanes: the direct-CUDA engine took the Q8_0 fixture only).</summary>
    public static TheoryData<string> CasesOn(BackendType backend)
    {
        var data = new TheoryData<string>();
        foreach (var c in Glm5NextGoldens.Cases.Where(c => c.RunsOn(backend))) data.Add(c.Name);
        return data;
    }

    // The VM lanes S0-VM froze, each held to its own legacy as the Mac lanes are (the same rules and allowances): ggml_cuda and
    // ggml_vulkan through the GGML executor, direct CUDA through the CUDA graph executor (the legacy's direct-CUDA engine on the Q8_0
    // fixture: its MLA rows on the engine's own F32 attention arithmetic, CudaGraphExecutor.TryLatentAttention).

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(CasesOn), BackendType.GgmlCuda)]
    public void RuntimeOnGgmlCudaMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlCuda, caseName);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(CasesOn), BackendType.GgmlVulkan)]
    public void RuntimeOnGgmlVulkanMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlVulkan, caseName);

    [CudaTheory]
    [MemberData(nameof(CasesOn), BackendType.Cuda)]
    public void RuntimeOnDirectCudaMatchesFrozenLegacy(string caseName) => Verify(BackendType.Cuda, caseName);

    // ---------------------------------------------------------------- the runtime's own spreads and steps

    [Theory]
    [InlineData("g5n-f32")]
    [InlineData("g5n")]
    public void RuntimeChunkingSpreadOnTheManagedBackend(string fixture) => ReportChunkingSpread(BackendType.Cpu, fixture);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n-f32")]
    [InlineData("g5n")]
    public void RuntimeChunkingSpreadOnGgmlCpu(string fixture) => ReportChunkingSpread(BackendType.GgmlCpu, fixture);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("g5n-f32")]
    [InlineData("g5n")]
    public void RuntimeChunkingSpreadOnGgmlMetal(string fixture) => ReportChunkingSpread(BackendType.GgmlMetal, fixture);

    [MlxTheory]
    [InlineData("g5n-f32")]
    [InlineData("g5n")]
    public void RuntimeChunkingSpreadOnMlx(string fixture) => ReportChunkingSpread(BackendType.Mlx, fixture);

    /// <summary>The runtime's own chunking spread (the long prompt in one call against uneven and aligned calls), printed beside
    /// the legacy's (the gates may tighten from it).</summary>
    private void ReportChunkingSpread(BackendType backend, string fixture)
    {
        var whole = RunRuntime(fixture, backend, _dir, Spec($"{fixture}/sparse").Script).Result;
        foreach (string variant in new[] { "steps-uneven", "steps-aligned" })
        {
            var split = RunRuntime(fixture, backend, _dir, Spec($"{fixture}/{variant}").Script).Result;
            int skip = split.Outputs.Count - whole.Outputs.Count;
            double l2 = 0, max = 0;
            int bitEqual = 0;
            for (int i = 0; i < whole.Outputs.Count; i++)
            {
                var (a, b) = MuseGlimmerGoldens.Distance(whole.Outputs[i], split.Outputs[skip + i]);
                l2 = Math.Max(l2, a);
                max = Math.Max(max, b);
                if (MuseGlimmerGoldens.Sha(whole.Outputs[i]) == MuseGlimmerGoldens.Sha(split.Outputs[skip + i])) bitEqual++;
            }
            string lane = Glm5NextGoldens.LaneKey(backend);
            double legacy = backend == BackendType.Mlx ? double.NaN : LegacyChunkingSpread(lane, fixture);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"runtime chunking spread {fixture} {variant} vs one call on {lane}: worst relL2 {l2:E3}, largest difference {max:E3}, " +
                $"{bitEqual}/{whole.Outputs.Count} bit-equal; legacy's uneven {legacy:E3}"));
        }
    }

    /// <summary>
    /// Whole-layer stages (--layer-split) on the managed executor answer as one device, bit for bit: the hyper-connection streams
    /// cross the stage boundaries (StreamWidth), each KDA layer's state, conv window and kernels and each MLA layer's K=V rows
    /// and indexer rows stay on their layer's stage. Two stages (the planner's cut) and four (every layer on its own: a KDA
    /// layer, an MLA layer selecting past the budget, ...), through the dense case, the long prompt past the budget and the
    /// speculative rollback script.
    /// </summary>
    [Theory]
    [InlineData("g5n-f32/decode", 2)]
    [InlineData("g5n-f32/sparse", 2)]
    [InlineData("g5n/sparse", 4)]
    [InlineData("g5n/steps-uneven", 4)]
    [InlineData("g5n/spec-rollback", 2)]
    [InlineData("g5n-f32/spec-rollback", 4)]
    public void StagesMatchOneDeviceOnTheManagedBackend(string caseName, int stages)
    {
        var spec = Spec(caseName);
        var one = RunRuntime(spec.Fixture, BackendType.Cpu, _dir, spec.Script).Result;
        string layout = "";
        var staged = RunRuntime(spec.Fixture, BackendType.Cpu, _dir, spec.Script, layerSplit: stages,
            inspect: m => layout = string.Join(",", Enumerable.Range(0, m.Config.NumLayers).Select(l => m.Mesh.StageOf(l)))).Result;
        Assert.Equal(stages, layout.Split(',').Distinct().Count());
        Assert.Equal(one.Outputs.Count, staged.Outputs.Count);
        for (int i = 0; i < one.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(staged.Outputs[i]),
                $"{caseName} on {stages} stages ({layout}) output {i}: {MuseGlimmerGoldens.Distance(one.Outputs[i], staged.Outputs[i]).RelL2:E3} from one device");
        if (one.Tokens != null) Assert.Equal(one.Tokens, staged.Tokens);
        output.WriteLine($"{caseName}: {stages} stages (layer stages {layout}), {one.Outputs.Count} outputs bit-equal to one device");
    }

    /// <summary>A decode step that runs as the previous one advanced (the selection plan and the pool members refilled one
    /// position on) answers as the step traced again, bit for bit, through the dense budget into the selecting regime.</summary>
    [Theory]
    [InlineData("g5n-f32")]
    [InlineData("g5n")]
    public void AdvancedDecodeStepsMatchTracedOnesOnTheManagedBackend(string fixture) => CompareAdvanced(BackendType.Cpu, fixture);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n")]
    public void AdvancedDecodeStepsMatchTracedOnesOnGgmlCpu(string fixture) => CompareAdvanced(BackendType.GgmlCpu, fixture);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("g5n")]
    public void AdvancedDecodeStepsMatchTracedOnesOnGgmlMetal(string fixture) => CompareAdvanced(BackendType.GgmlMetal, fixture);

    private void CompareAdvanced(BackendType backend, string fixture)
    {
        static Glm5NextGoldens.Result Script(ModelBase model)
        {
            int[] t = Glm5NextGoldens.Tokens(150, 0x27D4EB2Fu);
            model.ResetKVCache();
            var outputs = new List<float[]> { (float[])model.Forward(t[..40]).Clone() };
            for (int p = 40; p < t.Length; p++) outputs.Add((float[])model.Forward(new[] { t[p] }).Clone());
            return new Glm5NextGoldens.Result(outputs);
        }
        int advanced = 0;
        var traced = RunRuntime(fixture, backend, _dir, Script, prepare: m => m.DecodeAdvanceDisabled = true).Result;
        var fast = RunRuntime(fixture, backend, _dir, Script, inspect: m => advanced = m.DecodeAdvances).Result;
        Assert.True(advanced > 0, $"{backend}: no decode step advanced");
        for (int i = 0; i < traced.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(traced.Outputs[i]) == MuseGlimmerGoldens.Sha(fast.Outputs[i]),
                $"{backend} {fixture} output {i} (position {39 + i}): an advanced step answers {MuseGlimmerGoldens.Distance(traced.Outputs[i], fast.Outputs[i]).RelL2:E3} from the traced one");
        output.WriteLine($"{backend} {fixture}: {traced.Outputs.Count} outputs bit-equal with {advanced} decode steps advanced (positions 40..149, the budget at 67)");
    }
}
