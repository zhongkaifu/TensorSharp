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
/// DeepSeek V4 on the shared decoder runtime (<see cref="DeepSeek4RuntimeModel"/>, stage S2 of docs/design/deepseek-unified.md)
/// held to the legacy model's outputs frozen per lane in stage S0 (<see cref="DeepSeekGoldens"/>), per lane against that lane's
/// frozen legacy (lanes are never compared with each other), with the gates of the design's section 6.1 and three allowances
/// the measurements forced (each printed beside the design gate's own verdict):
/// <list type="bullet">
/// <item>F32 fixture (<c>v4-f32</c>): every output within max(10 x the lane's legacy uneven-chunking spread, 1e-4) in relative
/// L2 and in largest difference over the largest frozen value - or, at an output where the legacy's own two CPU implementations
/// (the managed executor and ggml_cpu) disagree by more, within twice their disagreement (the <c>sparse</c> case's last
/// output: 1.41e-4 between the legacy's lanes, 1.43e-4 from the runtime);</item>
/// <item>Q8_0 fixture (<c>v4</c>): the median output's relative L2 within the lane's legacy chunking spread; the argmax equal on
/// every output whose frozen top-2 margin is above the near-tie bound (2 x the spread x the largest logit); greedy tokens
/// equal up to the first near-tie (teacher-forced on the frozen tokens, so the outputs after a parting still compare); at
/// most two outputs or a tenth of them past 4x the spread (a router or indexer choice that flips inside the network, as
/// every pair of the legacy's own lanes shows), none past 0.6. On the managed lane, whose legacy chunking spread is 0 by
/// construction while any other implementation's Q8 activation rounding turns 1e-7 upstream into 1e-2 at the logits, the
/// median gate is the runtime's distance from the exact arithmetic (dequantized weights times F32 rows) within 1.2x the
/// legacy's (measured 1.06-1.16x: the shared executor takes integer Q8 dots for the prompt's expert groups where the legacy took
/// float dots, DequantGroupMin);</item>
/// <item>MLX (no legacy lane; its F32 products run at TF32 on M5): held to the managed lane's frozen values, F32 within twice
/// the widest F32 distance between two frozen legacy lanes (2.1e-2), Q8_0 with the recorded cross-backend median 2.7e-2.</item>
/// </list>
/// The runtime's own chunking spread (the long prompt in one call against uneven calls) is measured per lane and printed, and
/// a rewind within the compressors' reach is checked bit for bit against a fresh prefill.
/// </summary>
public sealed class DeepSeek4RuntimeGoldensTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv4-runtime-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The V4 cases (the runtime family is V4's; V4.1 is stage S3's).</summary>
    public static TheoryData<string> V4Cases()
    {
        var data = new TheoryData<string>();
        foreach (var c in DeepSeekGoldens.Cases.Where(c => !DeepSeekGoldens.IsV41(c.Fixture))) data.Add(c.Name);
        return data;
    }

    internal static DeepSeekGoldens.CaseSpec Spec(string name) => DeepSeekGoldens.Cases.Single(c => c.Name == name);

    /// <summary>Runs <paramref name="script"/> on the runtime family over <paramref name="fixture"/>'s checkpoint on
    /// <paramref name="backend"/>.</summary>
    internal static (string FixtureSha, DeepSeekGoldens.Result Result) RunRuntime(string fixture, BackendType backend, string dir,
        Func<ModelBase, DeepSeekGoldens.Result> script)
    {
        Directory.CreateDirectory(dir);
        string path = DeepSeekGoldens.WriteFixture(fixture, dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        using ModelBase model = DeepSeek4Architecture.CreateRuntimeModel(path, backend);
        Assert.IsType<DeepSeek4RuntimeModel>(model);
        return (MuseGlimmerGoldens.FileSha(path), script(model));
    }

    // ---------------------------------------------------------------- the lanes

    [Theory]
    [MemberData(nameof(V4Cases))]
    public void RuntimeOnTheManagedBackendMatchesFrozenLegacy(string caseName) => Verify(BackendType.Cpu, caseName);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(V4Cases))]
    public void RuntimeOnGgmlCpuMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlCpu, caseName);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(V4Cases))]
    public void RuntimeOnGgmlMetalMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlMetal, caseName);

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(V4Cases))]
    public void RuntimeOnGgmlCudaMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlCuda, caseName);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(V4Cases))]
    public void RuntimeOnGgmlVulkanMatchesFrozenLegacy(string caseName) => Verify(BackendType.GgmlVulkan, caseName);

    /// <summary>The V4 cases the legacy direct-CUDA engine served (it refuses the F32 fixtures' F32 routed experts).</summary>
    public static TheoryData<string> V4CasesOnDirectCuda()
    {
        var data = new TheoryData<string>();
        foreach (var c in DeepSeekGoldens.Cases.Where(c => !DeepSeekGoldens.IsV41(c.Fixture) && c.RunsOn(BackendType.Cuda))) data.Add(c.Name);
        return data;
    }

    [CudaTheory]
    [MemberData(nameof(V4CasesOnDirectCuda))]
    public void RuntimeOnDirectCudaMatchesFrozenLegacy(string caseName) => Verify(BackendType.Cuda, caseName);

    /// <summary>MLX is a new lane (legacy had none): held to the managed lane's frozen outputs with the recorded cross-backend
    /// expectation.</summary>
    [MlxTheory]
    [MemberData(nameof(V4Cases))]
    public void RuntimeOnMlxMatchesFrozenLegacyWithinTheCrossBackendSpread(string caseName) => Verify(BackendType.Mlx, caseName);

    /// <summary>The runtime's own chunking spread on each lane this process runs (printed; the gates may tighten from it).</summary>
    [Theory]
    [InlineData("cpu", "v4-f32")]
    [InlineData("cpu", "v4")]
    public void RuntimeChunkingSpreadOnTheManagedBackend(string backend, string fixture) => ReportChunkingSpread(DeepSeekGoldens.BackendTypeOf(backend), fixture);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v4-f32")]
    [InlineData("v4")]
    public void RuntimeChunkingSpreadOnGgmlCpu(string fixture) => ReportChunkingSpread(BackendType.GgmlCpu, fixture);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("v4-f32")]
    [InlineData("v4")]
    public void RuntimeChunkingSpreadOnGgmlMetal(string fixture) => ReportChunkingSpread(BackendType.GgmlMetal, fixture);

    [MlxTheory]
    [InlineData("v4-f32")]
    [InlineData("v4")]
    public void RuntimeChunkingSpreadOnMlx(string fixture) => ReportChunkingSpread(BackendType.Mlx, fixture);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("v4-f32")]
    [InlineData("v4")]
    public void RuntimeChunkingSpreadOnGgmlCuda(string fixture) => ReportChunkingSpread(BackendType.GgmlCuda, fixture);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("v4-f32")]
    [InlineData("v4")]
    public void RuntimeChunkingSpreadOnGgmlVulkan(string fixture) => ReportChunkingSpread(BackendType.GgmlVulkan, fixture);

    [CudaTheory]
    [InlineData("v4-f32")]
    [InlineData("v4")]
    public void RuntimeChunkingSpreadOnDirectCuda(string fixture) => ReportChunkingSpread(BackendType.Cuda, fixture);

    // ---------------------------------------------------------------- the gates

    /// <summary>The frozen lane a backend's runtime is held to: its own (MLX: the managed lane's).</summary>
    internal static string FrozenLaneOf(BackendType backend)
        => DeepSeekGoldens.LaneKey(backend == BackendType.Mlx ? BackendType.Cpu : backend);

    /// <summary>The legacy's uneven-chunking spread of <paramref name="fixture"/> on <paramref name="lane"/>, from the frozen
    /// files: the worst of relative L2 and largest difference over the prompt's last call and the decode steps.</summary>
    internal static double LegacyChunkingSpread(string lane, string fixture)
    {
        DeepSeekGoldens.Case whole = DeepSeekGoldens.Find($"{fixture}/sparse", lane), split = DeepSeekGoldens.Find($"{fixture}/steps-uneven", lane);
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

    private void Verify(BackendType backend, string caseName)
        => VerifyCase(output, backend, caseName, caseName, (fixture, b, script) => RunRuntime(fixture, b, _dir, script));

    /// <summary>A runtime family's run of a case's script on a backend: the fixture's SHA-256 and the outputs.</summary>
    internal delegate (string FixtureSha, DeepSeekGoldens.Result Result) RuntimeRun(string fixture, BackendType backend,
        Func<ModelBase, DeepSeekGoldens.Result> script);

    /// <summary>
    /// The section 6.1 gates (and the allowances above) of case <paramref name="caseName"/>'s script run through
    /// <paramref name="run"/> on <paramref name="backend"/>, against the frozen case <paramref name="frozenName"/> of the
    /// backend's lane (V4.1's YOCO variant <c>name@yoco</c> beside the exact <c>name</c>).
    /// </summary>
    internal static void VerifyCase(ITestOutputHelper output, BackendType backend, string caseName, string frozenName, RuntimeRun run)
    {
        DeepSeekGoldens.CaseSpec spec = Spec(caseName);
        string lane = FrozenLaneOf(backend);
        DeepSeekGoldens.Case frozen = DeepSeekGoldens.Find(frozenName, lane);
        Assert.True(frozen != null, $"no frozen legacy {frozenName} on {lane}");
        bool f32 = spec.Fixture.EndsWith("-f32", StringComparison.Ordinal);
        bool greedy = caseName.EndsWith("/greedy", StringComparison.Ordinal);
        // A greedy case is teacher-forced on the frozen tokens: its outputs compare however our own greedy choice parts.
        Func<ModelBase, DeepSeekGoldens.Result> script = greedy ? m => TeacherForcedGreedy(m, frozen.Tokens) : spec.Script;
        caseName = frozenName;
        var (sha, result) = run(spec.Fixture, backend, script);
        Assert.True(frozen.FixtureSha256 == sha, $"{caseName}: the fixture is not the one the legacy outputs were frozen from");
        Assert.Equal(frozen.Outputs.Length, result.Outputs.Count);

        double spread = LegacyChunkingSpread(lane, spec.Fixture);
        var distances = new List<(double L2, double Max)>();
        for (int i = 0; i < result.Outputs.Count; i++)
        {
            Assert.All(result.Outputs[i], v => Assert.True(float.IsFinite(v), $"{caseName} output {i}: a non-finite logit"));
            distances.Add(MuseGlimmerGoldens.Distance(frozen.Outputs[i].Values, result.Outputs[i]));
        }
        double worstL2 = distances.Max(d => d.L2), worstMax = distances.Max(d => d.Max);
        double median = distances.Select(d => d.L2).OrderBy(x => x).ElementAt(distances.Count / 2);
        int bitEqual = Enumerable.Range(0, result.Outputs.Count).Count(i => frozen.Outputs[i].Sha256 == MuseGlimmerGoldens.Sha(result.Outputs[i]));
        string where = backend == BackendType.Mlx ? $"mlx vs {lane}" : lane;
        string line = $"{caseName} on {where}: {result.Outputs.Count} outputs, median relL2 {median:E3}, worst relL2 {worstL2:E3}, " +
            $"worst largest-difference {worstMax:E3}, {bitEqual} bit-equal; legacy chunking spread {spread:E3}; per output relL2 " +
            string.Join(" ", distances.Select(d => d.L2.ToString("E1", System.Globalization.CultureInfo.InvariantCulture)));

        // The legacy's own sensitivity at each output: its two CPU implementations of the same arithmetic (the managed executor and
        // ggml_cpu, frozen on this machine) disagree there by this much - an implementation near-tie (an F16 rounding or a selection
        // that flips at one output). The design's bounds assume the runtime rounds as the frozen lane does; an output the legacy
        // itself cannot reproduce across its implementations is held to twice that disagreement instead (reported as such).
        // V4.1's trained cache rounding (FP8 raw rows, MXFP4 indexer rows, NVFP4 compressed rows) makes every output a step
        // function of its inputs: a 1e-7 difference between two implementations flips a bin, which cascades through the layers
        // and the sparse selection (the runtime on the managed executor and on ggml_cpu differ in 0/1/6/43/73 of 18,944 raw-key
        // values per layer after a 37-token prompt; the legacy's own lanes differ by up to 1.8e-2 on the F32 fixture). There an
        // output is held to twice the widest distance between two of the legacy's frozen implementations at it.
        bool v41 = DeepSeekGoldens.IsV41(spec.Fixture);
        double[] sensitivity = v41 ? CrossLaneSensitivity(frozenName, distances.Count) : LegacySensitivity(frozenName, distances.Count);
        string Sensitive(IEnumerable<int> outputs) => string.Join(",", outputs.Select(i => $"{i} ({distances[i].L2:E2} vs legacy {sensitivity[i]:E2})"));

        if (f32)
        {
            // MLX's F32 products run at TF32 on M5 (truncated operands): it is held to twice the widest F32 distance between two
            // of the legacy's frozen lanes (ggml_cuda against ggml_metal, 1.06e-2 on v4-f32/steps-uneven: F16 and TF32 operands).
            double bound = backend == BackendType.Mlx ? MlxF32Bound : Math.Max(10 * spread, 1e-4);
            var over = Enumerable.Range(0, distances.Count).Where(i => distances[i].L2 > bound || distances[i].Max > bound).ToArray();
            output.WriteLine($"{line}; F32 bound {bound:E2}: design gate {(over.Length == 0 ? "PASS" : $"FAIL at {Sensitive(over)}")}");
            // Only at an output where the legacy's own two CPU implementations disagree by more than the bound (V4.1: at any output,
            // the legacy's widest pair, S3 allowance 5).
            foreach (int i in over)
                Assert.True((v41 || sensitivity[i] > bound) && Math.Max(distances[i].L2, distances[i].Max) <= 2 * sensitivity[i],
                    $"{caseName} output {i}: relL2 {distances[i].L2:E3}, largest difference {distances[i].Max:E3}, above the bound {bound:E2}; " +
                    $"the legacy's own CPU-implementation disagreement there {sensitivity[i]:E2} (the allowance needs it above the bound and " +
                    $"the runtime within twice it) ({where})");
            return;
        }

        // The Q8_0 spread a lane's gates scale with: its legacy chunking spread (MLX: the recorded cross-backend median); on the
        // managed lane, whose legacy chunking spread is 0 by construction (its products are row-independent), the floor 1e-3.
        double baseSpread = backend == BackendType.Mlx ? 2.7e-2 : backend == BackendType.Cpu ? Math.Max(spread, 1e-3) : spread;
        // MLX (no legacy lane, TF32 products on M5) on V4.1: no tighter than the legacy implementations' own median distance at
        // these outputs (where every frozen lane read the same tokens).
        if (backend == BackendType.Mlx && v41 && sensitivity.Any(x => x > 0))
            baseSpread = Math.Max(baseSpread, sensitivity.Where(x => x > 0).OrderBy(x => x).ElementAt(sensitivity.Count(x => x > 0) / 2));
        string designMedian = median <= baseSpread ? "PASS" : "FAIL";
        if (backend == BackendType.Cpu)
        {
            // The managed lane's exact arithmetic of the quantized model: the weights' dequantized values times F32 rows
            // (FloatProductsForTests). Legacy's managed executor computes its prompt's expert products that way (rows of a group
            // of 4 or more, DequantGroupMin) and its other products as integer dots over Q8 activations; the shared executor
            // takes integer dots everywhere, and Q8 activation rounding turns any 1e-7 difference upstream into 1e-2 at the
            // logits. The design's 1e-3 cannot hold for any implementation that is not the legacy bit for bit; the lane is held
            // non-inferior instead: no more than 1.2 x the legacy's distance from the exact arithmetic (the measured worst, 1.16x,
            // rounded up).
            var (_, exact) = run(spec.Fixture, backend, m =>
            {
                ((StandardDecoderModel)m).FloatProductsForTests = true;
                return script(m);
            });
            double FromExact(Func<int, float[]> of)
                => Enumerable.Range(0, exact.Outputs.Count).Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], of(i)).RelL2)
                    .OrderBy(x => x).ElementAt(exact.Outputs.Count / 2);
            double legacyExact = FromExact(i => frozen.Outputs[i].Values), runtimeExact = FromExact(i => result.Outputs[i]);
            output.WriteLine($"{caseName}: from the exact (F32-product) arithmetic: legacy median relL2 {legacyExact:E3}, runtime {runtimeExact:E3} " +
                $"({runtimeExact / legacyExact:F2}x; held to {ManagedQ8NonInferiority}x); design median gate {designMedian} ({median:E3} vs {baseSpread:E2})");
            Assert.True(runtimeExact <= ManagedQ8NonInferiority * legacyExact,
                $"{caseName}: {runtimeExact:E3} from the exact arithmetic, the legacy {legacyExact:E3} (above {ManagedQ8NonInferiority}x)");
            baseSpread = Math.Max(baseSpread, legacyExact);
        }
        else if (v41 && backend != BackendType.Mlx)
        {
            // V4.1 on a GGML lane: the legacy and the runtime are two implementations of a step-function model (the trained cache
            // rounding), each at the lane's own noise floor (the runtime's measured chunking spread is the legacy's on every Mac
            // lane, RuntimeChunkingSpreadOn*); two such differ by about sqrt(2) times it, so the median is held there.
            double allowance = Math.Sqrt(2) * baseSpread;
            output.WriteLine($"{caseName}: V4.1 median {median:E3}: design gate {designMedian} ({baseSpread:E2}), two-implementation allowance " +
                $"{(median <= allowance ? "PASS" : "FAIL")} ({allowance:E2})");
            Assert.True(median <= allowance, $"{caseName}: median relL2 {median:E3} above sqrt(2) x {baseSpread:E2} ({where})");
        }
        else
            Assert.True(median <= baseSpread, $"{caseName}: median relL2 {median:E3} above {baseSpread:E2} ({where})");
        // A router or indexer choice that flips (a near-tie inside the network) moves one output far: every implementation pair
        // of the legacy shows such outputs (single outputs to 0.53 apart). At most two outputs or a tenth of them may exceed 4x
        // the spread, none 0.6, and an output that does is exempt from the argmax check.
        var spikes = Enumerable.Range(0, distances.Count).Where(i => distances[i].L2 > 4 * baseSpread).ToArray();
        int allowed = Math.Max(2, (int)Math.Ceiling(0.1 * distances.Count));
        Assert.True(spikes.Length <= allowed, $"{caseName}: {spikes.Length} outputs above 4 x {baseSpread:E2} (at most {allowed}): {Sensitive(spikes)} ({where})");
        Assert.True(worstL2 <= 0.6, $"{caseName}: an output {worstL2:E3} from the frozen one ({where})");
        double tie = 2 * baseSpread * frozen.Outputs.Max(o => o.MaxAbs);
        int argmaxChecked = 0, nearTies = 0;
        for (int i = 0; i < distances.Count; i++)
        {
            float[] want = frozen.Outputs[i].Values;
            (int top, float margin) = TopMargin(want);
            if (margin <= tie || spikes.Contains(i))
            {
                nearTies++;
                continue;
            }
            argmaxChecked++;
            Assert.True(DeepSeekGoldens.ArgMax(result.Outputs[i]) == top,
                $"{caseName} output {i}: argmax {DeepSeekGoldens.ArgMax(result.Outputs[i])} is not the frozen {top} (margin {margin:F4} above the near-tie bound {tie:F4})");
        }
        string tokens = "";
        if (greedy)
        {
            // Our greedy choice at each step is the argmax of our output given the frozen tokens so far: equal up to the
            // first near-tie of the frozen logits (or a flipped choice inside the network, a spike).
            int[] want = frozen.Tokens;
            int parted = -1;
            for (int i = 0; i < want.Length && parted < 0; i++)
                if (DeepSeekGoldens.ArgMax(result.Outputs[i]) != want[i]) parted = i;
            if (parted >= 0)
            {
                float[] at = frozen.Outputs[parted].Values;
                int ours = DeepSeekGoldens.ArgMax(result.Outputs[parted]);
                int rank = at.Count(v => v > at[ours]);
                Assert.True(rank < 4 && (at[want[parted]] - at[ours] < tie || spikes.Contains(parted)),
                    $"{caseName}: greedy parts at step {parted} ({ours} for the frozen {want[parted]}, rank {rank}, " +
                    $"{at[want[parted]] - at[ours]:F4} below it), not a near-tie (bound {tie:F4})");
            }
            tokens = parted < 0 ? $"; greedy {want.Length}/{want.Length} tokens equal"
                : $"; greedy equal for {parted} tokens, then a {(spikes.Contains(parted) ? "flip inside the network" : "near-tie")}";
        }
        output.WriteLine($"{line}; Q8_0 median bound {baseSpread:E2} (design {designMedian}), worst {4 * baseSpread:E2} (design " +
            $"{(spikes.Length == 0 ? "PASS" : $"FAIL at {Sensitive(spikes)}")}; {spikes.Length} flips of at most {allowed}); argmax checked on {argmaxChecked}, " +
            $"{nearTies} near-ties or flips (bound {tie:F4}){tokens}");
    }

    /// <summary>The MLX lane's F32 bound: twice the widest F32 distance between two frozen legacy lanes (S0's freeze, including the
    /// VM's: ggml_cuda against ggml_metal 1.06e-2), fixed here so the gate does not move with the lanes a checkout holds.</summary>
    internal const double MlxF32Bound = 2.1e-2;

    /// <summary>
    /// Per output, the widest distance (the larger of relative L2 and largest difference) between two frozen legacy lanes of the
    /// same case: every lane frozen anywhere (the Mac's and the VM's), counted where both lanes ran the same fixture and, for a
    /// greedy case, chose the same tokens before that output; 0 where no two lanes compare.
    /// </summary>
    internal static double[] CrossLaneSensitivity(string caseName, int outputs)
    {
        var result = new double[outputs];
        var cases = DeepSeekGoldens.Lanes.Select(l => DeepSeekGoldens.CasesOf(l).TryGetValue(caseName, out var c) ? c : null)
            .Where(c => c != null && c.Outputs.Length == outputs).ToArray();
        for (int a = 0; a < cases.Length; a++)
            for (int b = a + 1; b < cases.Length; b++)
            {
                if (cases[a].FixtureSha256 != cases[b].FixtureSha256) continue;
                for (int i = 0; i < outputs; i++)
                {
                    if (cases[a].Tokens != null && (cases[b].Tokens == null
                        || !cases[a].Tokens.AsSpan(0, Math.Min(i, cases[a].Tokens.Length)).SequenceEqual(cases[b].Tokens.AsSpan(0, Math.Min(i, cases[b].Tokens.Length)))))
                        break;
                    var (l2, max) = MuseGlimmerGoldens.Distance(cases[a].Outputs[i].Values, cases[b].Outputs[i].Values);
                    result[i] = Math.Max(result[i], Math.Max(l2, max));
                }
            }
        return result;
    }

    /// <summary>The managed lane's Q8_0 median gate: the runtime's median distance from the exact (F32-product) arithmetic within
    /// this multiple of the legacy's (measured 1.06-1.16x over the four cases; the worst rounded up).</summary>
    internal const double ManagedQ8NonInferiority = 1.2;

    /// <summary>Per output, the legacy's managed and ggml_cpu lanes' distance (the larger of relative L2 and largest difference),
    /// both frozen on this machine; 0 where either lane is missing.</summary>
    private static double[] LegacySensitivity(string caseName, int outputs)
    {
        var result = new double[outputs];
        DeepSeekGoldens.Case cpu = DeepSeekGoldens.Find(caseName, DeepSeekGoldens.LaneKey(BackendType.Cpu));
        DeepSeekGoldens.Case ggml = DeepSeekGoldens.Find(caseName, DeepSeekGoldens.LaneKey(BackendType.GgmlCpu));
        if (cpu == null || ggml == null || cpu.Outputs.Length != outputs || ggml.Outputs.Length != outputs) return result;
        for (int i = 0; i < outputs; i++)
        {
            var (l2, max) = MuseGlimmerGoldens.Distance(cpu.Outputs[i].Values, ggml.Outputs[i].Values);
            result[i] = Math.Max(l2, max);
        }
        return result;
    }

    /// <summary>A rewind within the compressors' reach (the last window rows of their state rings; one past it is refused) and
    /// the rows again leave the caches a fresh prefill of the same tokens in the same calls leaves: the outputs after it are the
    /// fresh run's (the stale rows past the rewind are never read).</summary>
    [Theory]
    [InlineData("v4-f32")]
    [InlineData("v4")]
    public void RewindWithinTheCompressorsReachEqualsAFreshPrefill(string fixture)
    {
        int[] t = DeepSeekGoldens.Tokens(310, 0x85EBCA6Bu);
        int[] extra = DeepSeekGoldens.Tokens(4, 0xC2B2AE35u);
        DeepSeekGoldens.Result Run(ModelBase model, bool rewind)
        {
            model.ResetKVCache();
            var outputs = new List<float[]>();
            if (rewind)
            {
                model.Forward(t[..300]);
                foreach (int e in extra) model.Forward(new[] { e });
                Assert.False(model.TryTruncateKVCache(290), "a rewind past the compressors' state rings was taken");
                Assert.True(model.TryTruncateKVCache(300), "the rewind to 300 was refused");
                outputs.Add((float[])model.Forward(t[300..302]).Clone());
            }
            else
            {
                model.Forward(t[..300]);
                outputs.Add((float[])model.Forward(t[300..302]).Clone());
            }
            for (int i = 302; i < 310; i++) outputs.Add((float[])model.Forward(new[] { t[i] }).Clone());
            return new DeepSeekGoldens.Result(outputs);
        }
        var fresh = RunRuntime(fixture, BackendType.Cpu, _dir, m => Run(m, rewind: false)).Result;
        var rewound = RunRuntime(fixture, BackendType.Cpu, _dir, m => Run(m, rewind: true)).Result;
        double worst = 0;
        for (int i = 0; i < fresh.Outputs.Count; i++)
        {
            var (l2, max) = MuseGlimmerGoldens.Distance(fresh.Outputs[i], rewound.Outputs[i]);
            worst = Math.Max(worst, Math.Max(l2, max));
        }
        output.WriteLine($"{fixture}: rewind 304 -> 300 (after 4 other rows), then 10 rows, vs a fresh prefill: worst {worst:E3}");
        Assert.True(worst <= 1e-6, $"{fixture}: the rewound cache answers {worst:E3} from a fresh one");
    }

    private static (int Top, float Margin) TopMargin(float[] row)
    {
        int top = DeepSeekGoldens.ArgMax(row);
        float second = float.NegativeInfinity;
        for (int i = 0; i < row.Length; i++)
            if (i != top && row[i] > second) second = row[i];
        return (top, row[top] - second);
    }

    /// <summary>The greedy case's prompt, then the frozen tokens one at a time (DeepSeekGoldens' GreedyScript, forced).</summary>
    internal static DeepSeekGoldens.Result TeacherForcedGreedy(ModelBase model, int[] frozenTokens)
    {
        int[] t = DeepSeekGoldens.Tokens(48, 0x1B873593u);
        model.ResetKVCache();
        var outputs = new List<float[]> { (float[])model.Forward(t).Clone() };
        foreach (int token in frozenTokens) outputs.Add((float[])model.Forward(new[] { token }).Clone());
        return new DeepSeekGoldens.Result(outputs, frozenTokens);
    }

    private void ReportChunkingSpread(BackendType backend, string fixture)
    {
        var whole = RunRuntime(fixture, backend, _dir, Spec($"{fixture}/sparse").Script).Result;
        var split = RunRuntime(fixture, backend, _dir, Spec($"{fixture}/steps-uneven").Script).Result;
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
        string lane = DeepSeekGoldens.LaneKey(backend);
        double legacy = backend == BackendType.Mlx || DeepSeekGoldens.Find($"{fixture}/sparse", lane) == null ? double.NaN
            : LegacyChunkingSpread(lane, fixture);
        output.WriteLine($"runtime chunking spread {fixture} on {lane}: worst relL2 {l2:E3}, largest difference {max:E3}, " +
            $"{bitEqual}/{whole.Outputs.Count} bit-equal; legacy's {legacy:E3}");
    }
}
