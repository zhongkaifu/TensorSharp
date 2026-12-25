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
using TensorSharp.Cpu;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// DeepSeek V4.1's vision on the shared runtime (<see cref="DeepSeek41VisionTower"/>, <see cref="DeepSeek41RuntimeModel"/>'s
/// image input; stage S7 of docs/design/deepseek-unified.md) held to the legacy's outputs frozen per lane (<see cref="DeepSeekGoldens"/>'
/// <c>v41v/*</c> cases on the 129,280-id V4.1 fixture with the <see cref="Dsv41VisionFixture"/> towers), each lane against its
/// own frozen legacy:
/// <list type="bullet">
/// <item><b>tower rows</b> (<c>tower-*</c>, every image's span rows): the F32 tower every row's cosine at least 0.99999; the
/// BF16 towers (their activations rounded to BF16: a step function of their inputs) the summed 1 - cosine over the rows at most
/// 1.25 x the widest the legacy's own frozen lanes give between them;</item>
/// <item><b>image answers</b> (<c>image*</c>, the text logits after image spans): the design's Q8_0 rules (section 6.1, with the
/// S2/S3 allowances of <see cref="DeepSeek4RuntimeGoldensTests.VerifyCase"/>) at the lane's V4.1 chunking spread; the greedy case
/// teacher-forced on the frozen tokens.</item>
/// </list>
/// The legacy's vision ran on its GGML lanes only (its managed and direct-CUDA executors could not load a companion), so the
/// runtime's managed, MLX and direct-CUDA lanes are new: held to the legacy ggml_cpu lane's frozen exact cases within the
/// recorded cross-backend spread (S2 allowance 4's rule). So is ggml_metal's with TensorSharp's own kernels, which round a prompt's
/// products another way than ggml-metal's (<see cref="MetalStepKernelTests"/> holds them to the exact ones); the lane was frozen with
/// ggml-metal's and is held to it with those.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class DeepSeek41VisionRuntimeTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv41-vision-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The summed 1 - cosine of a BF16 tower's rows: no more than this multiple of the legacy lanes' own widest.</summary>
    internal const double Bf16TowerAllowance = 1.25;

    /// <summary>An F32 tower's rows: every row's cosine with the frozen one at least this.</summary>
    internal const double F32TowerCosine = 0.99999;

    /// <summary>The recorded cross-backend Q8_0 median (design section 5.1), the new lanes' median bound.</summary>
    internal const double CrossBackendMedian = 2.7e-2;

    /// <summary>The lanes where the legacy encoder never ran (managed, MLX, direct CUDA; ggml_vulkan, which refuses its F32
    /// operand requests): held to the legacy ggml_cpu lane.</summary>
    private static bool IsNewLane(BackendType backend) => backend is BackendType.Cpu or BackendType.Mlx or BackendType.Cuda or BackendType.GgmlVulkan;

    /// <summary>The frozen lane a backend is held to: its own; the new lanes ggml_cpu's.</summary>
    private static string LaneOf(BackendType backend) => DeepSeekGoldens.LaneKey(IsNewLane(backend) ? BackendType.GgmlCpu : backend);

    private static TheoryData<string, bool> CasesOn(BackendType backend)
    {
        var data = new TheoryData<string, bool>();
        string lane = LaneOf(backend);
        foreach (var c in DeepSeekGoldens.Cases.Where(c => c.Companion != null))
        {
            if (DeepSeekGoldens.Find(c.Name, lane) != null) data.Add(c.Name, false);
            if (!IsNewLane(backend) && DeepSeekGoldens.Find(c.Name + DeepSeekGoldens.YocoSuffix, lane) != null) data.Add(c.Name, true);
        }
        return data;
    }

    public static TheoryData<string, bool> CpuCases() => CasesOn(BackendType.Cpu);
    public static TheoryData<string, bool> GgmlCpuCases() => CasesOn(BackendType.GgmlCpu);
    public static TheoryData<string, bool> GgmlMetalCases() => CasesOn(BackendType.GgmlMetal);
    public static TheoryData<string, bool> MlxCases() => CasesOn(BackendType.Mlx);
    public static TheoryData<string, bool> GgmlCudaCases() => CasesOn(BackendType.GgmlCuda);
    public static TheoryData<string, bool> GgmlVulkanCases() => CasesOn(BackendType.GgmlVulkan);
    public static TheoryData<string, bool> CudaCases() => CasesOn(BackendType.Cuda);

    /// <summary>The runtime model of the vision fixture with <paramref name="kind"/>'s companion loaded, its vision registered for
    /// the cases' scripts; YOCO at the legacy's default or off.</summary>
    internal static (string FixtureSha, string CompanionSha, DeepSeekGoldens.Result Result) RunRuntime(BackendType backend, string dir,
        Dsv41VisionFixture.Kind kind, Func<ModelBase, DeepSeekGoldens.Result> script, bool yoco, Action<DeepSeek41RuntimeModel> inspect = null,
        int layerSplit = 1)
    {
        Directory.CreateDirectory(dir);
        string path = DeepSeekGoldens.WriteFixture("v41v", dir);
        string companion = DeepSeekGoldens.WriteCompanion(kind, dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = yoco ? null : 0;
        try
        {
            using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: layerSplit);
            if (layerSplit > 1) Assert.Equal(layerSplit, ((StandardDecoderModel)model).Mesh.Stages);
            var family = Assert.IsType<DeepSeek41RuntimeModel>(model);
            family.LoadVisionEncoder(companion);
            Register(family);
            var result = script(model);
            inspect?.Invoke(family);
            return (MuseGlimmerGoldens.FileSha(path), MuseGlimmerGoldens.FileSha(companion), result);
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
        }
    }

    private static readonly CpuAllocator HostAllocator = new(BlasEnum.DotNet);

    /// <summary>The runtime family's vision for the cases' scripts: its tower over the patches, the media queue.</summary>
    internal static void Register(DeepSeek41RuntimeModel family)
        => DeepSeekGoldens.RegisterVision(family, new DeepSeekGoldens.VisionAccess(
            family.EncodePatches,
            (values, rows, offset) =>
            {
                var tensor = new Tensor(HostAllocator, DType.Float32, rows, family.Config.HiddenSize);
                tensor.SetElementsAsFloat(values);
                family.SetVisionEmbeddings(tensor, offset);
            }));

    // ---------------------------------------------------------------- the lanes

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(GgmlCpuCases))]
    public void RuntimeOnGgmlCpuMatchesFrozenLegacy(string caseName, bool yoco) => Verify(BackendType.GgmlCpu, caseName, yoco);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(GgmlMetalCases))]
    public void RuntimeOnGgmlMetalMatchesFrozenLegacy(string caseName, bool yoco)
    {
        using (new MetalStepParts(0)) Verify(BackendType.GgmlMetal, caseName, yoco);
        Verify(BackendType.GgmlMetal, caseName, yoco, otherKernels: true);
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(GgmlCudaCases))]
    public void RuntimeOnGgmlCudaMatchesFrozenLegacy(string caseName, bool yoco) => Verify(BackendType.GgmlCuda, caseName, yoco);

    /// <summary>A new lane (the legacy encoder refuses ggml_vulkan: D13): held to the legacy ggml_cpu lane.</summary>
    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(GgmlVulkanCases))]
    public void RuntimeOnGgmlVulkanMatchesFrozenLegacyGgmlCpu(string caseName, bool yoco) => Verify(BackendType.GgmlVulkan, caseName, yoco);

    /// <summary>A new lane (the legacy's managed executor had no vision): held to the legacy ggml_cpu lane.</summary>
    [Theory]
    [MemberData(nameof(CpuCases))]
    public void RuntimeOnTheManagedBackendMatchesFrozenLegacyGgmlCpu(string caseName, bool yoco) => Verify(BackendType.Cpu, caseName, yoco);

    /// <summary>A new lane: held to the legacy ggml_cpu lane.</summary>
    [MlxTheory]
    [MemberData(nameof(MlxCases))]
    public void RuntimeOnMlxMatchesFrozenLegacyGgmlCpu(string caseName, bool yoco) => Verify(BackendType.Mlx, caseName, yoco);

    /// <summary>A new lane (the legacy's direct-CUDA engine had no vision): held to the legacy ggml_cpu lane.</summary>
    [CudaTheory]
    [MemberData(nameof(CudaCases))]
    public void RuntimeOnDirectCudaMatchesFrozenLegacyGgmlCpu(string caseName, bool yoco) => Verify(BackendType.Cuda, caseName, yoco);

    // ---------------------------------------------------------------- the gates

    /// <param name="otherKernels">The backend runs its products on other kernels than the frozen lane did.</param>
    private void Verify(BackendType backend, string caseName, bool yoco, bool otherKernels = false)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeekGoldens.Cases.Single(c => c.Name == caseName);
        string frozenName = yoco ? caseName + DeepSeekGoldens.YocoSuffix : caseName;
        string lane = LaneOf(backend);
        DeepSeekGoldens.Case frozen = DeepSeekGoldens.Find(frozenName, lane);
        Assert.True(frozen != null, $"no frozen legacy {frozenName} on {lane}");
        bool greedy = caseName.EndsWith("-greedy", StringComparison.Ordinal);
        Func<ModelBase, DeepSeekGoldens.Result> script = greedy ? m => TeacherForcedImageGreedy(m, frozen.Tokens) : spec.Script;
        var (sha, companionSha, result) = RunRuntime(backend, _dir, spec.Companion.Value, script, yoco);
        Assert.True(frozen.FixtureSha256 == sha, $"{frozenName}: the fixture is not the one the legacy outputs were frozen from");
        Assert.True(frozen.CompanionSha256 == companionSha, $"{frozenName}: the companion is not the one the legacy outputs were frozen with");
        Assert.Equal(frozen.Outputs.Length, result.Outputs.Count);
        string where = IsNewLane(backend) ? $"{DeepSeekGoldens.BackendOf(DeepSeekGoldens.LaneKey(backend))} vs {lane}" : lane;
        if (caseName.Contains("/tower-", StringComparison.Ordinal)) VerifyTower(frozenName, frozen, result, spec.Companion.Value, where);
        else VerifyAnswers(backend, frozenName, frozen, result, greedy, otherKernels ? where + ", TensorSharp's kernels" : where, otherKernels);
    }

    /// <summary>Tower rows: an F32 tower to float rounding (cosine), a BF16 one within 1.25 x the legacy lanes' own summed 1 - cosine.</summary>
    private void VerifyTower(string name, DeepSeekGoldens.Case frozen, DeepSeekGoldens.Result result, Dsv41VisionFixture.Kind kind, string where)
    {
        var cos = Enumerable.Range(0, result.Outputs.Count).Select(i => Cosine(frozen.Outputs[i].Values, result.Outputs[i])).ToArray();
        double summed = cos.Sum(c => 1 - c), worst = cos.Min();
        int bitEqual = Enumerable.Range(0, result.Outputs.Count).Count(i => frozen.Outputs[i].Sha256 == MuseGlimmerGoldens.Sha(result.Outputs[i]));
        double worstL2 = Enumerable.Range(0, result.Outputs.Count).Max(i => MuseGlimmerGoldens.Distance(frozen.Outputs[i].Values, result.Outputs[i]).RelL2);
        string apart = string.Join(",", Enumerable.Range(0, result.Outputs.Count).Where(i => frozen.Outputs[i].Sha256 != MuseGlimmerGoldens.Sha(result.Outputs[i])));
        string line = $"{name} on {where}: {result.Outputs.Count} rows, {bitEqual} bit-equal (rows apart: {(apart.Length == 0 ? "none" : apart)}), " +
            $"worst cosine {worst:F8}, summed 1 - cosine {summed:E3}, worst relL2 {worstL2:E3}";
        if (kind == Dsv41VisionFixture.Kind.CompanionF32)
        {
            output.WriteLine($"{line}; F32 gate: every cosine >= {F32TowerCosine}");
            Assert.True(worst >= F32TowerCosine, $"{name}: a row's cosine {worst:F8} below {F32TowerCosine} ({where})");
            return;
        }
        double legacy = LegacyCrossLaneSummed(name, result.Outputs.Count, out string pair);
        output.WriteLine($"{line}; legacy lanes' widest summed 1 - cosine {legacy:E3} ({pair}); BF16 gate {Bf16TowerAllowance} x that");
        Assert.True(legacy > 0, $"{name}: no two frozen legacy lanes to measure the BF16 tower's own spread");
        Assert.True(summed <= Bf16TowerAllowance * legacy, $"{name}: summed 1 - cosine {summed:E3} above {Bf16TowerAllowance} x the legacy lanes' {legacy:E3} ({where})");
    }

    /// <summary>The widest summed 1 - cosine over the rows between two frozen legacy lanes of the case (null pair: none).</summary>
    internal static double LegacyCrossLaneSummed(string name, int rows, out string pair)
    {
        var cases = DeepSeekGoldens.Lanes.Select(l => (Lane: l, Case: DeepSeekGoldens.CasesOf(l).TryGetValue(name, out var c) ? c : null))
            .Where(x => x.Case != null && x.Case.Outputs.Length == rows).ToArray();
        double widest = 0;
        pair = "none";
        for (int a = 0; a < cases.Length; a++)
            for (int b = a + 1; b < cases.Length; b++)
            {
                double s = Enumerable.Range(0, rows).Sum(i => 1 - Cosine(cases[a].Case.Outputs[i].Values, cases[b].Case.Outputs[i].Values));
                if (s > widest)
                {
                    widest = s;
                    pair = $"{DeepSeekGoldens.BackendOf(cases[a].Lane)}~{DeepSeekGoldens.BackendOf(cases[b].Lane)}";
                }
            }
        return widest;
    }

    internal static double Cosine(float[] a, float[] b)
    {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            ab += (double)a[i] * b[i];
            aa += (double)a[i] * a[i];
            bb += (double)b[i] * b[i];
        }
        return aa == 0 && bb == 0 ? 1 : ab / Math.Sqrt(aa * bb);
    }

    /// <summary>Image answers: the Q8_0 gates of design section 6.1 at the lane's V4.1 chunking spread (the text fixture's: the
    /// vision fixture is it with the released vocabulary), with the S2/S3 allowances (router flips; per output twice the legacy
    /// lanes' widest distance); the new lanes at the recorded cross-backend median.
    /// <para>A new lane on a host whose ggml_cpu lane was never frozen (the CPU jobs' runners) is held to another backend's lane
    /// from another host: the median measured between backends on one host does not cover the second step, so it takes the
    /// provisional cross-device bound as well (<see cref="DeepSeekFrozenGoldensTests.CrossDeviceBound"/>; docs/design/
    /// deepseek-unified.md section 8: "CI compares linux-x64 against the arm64 frozen lanes within the provisional bound"). The
    /// managed lane on the x64 job (AVX2) gives a median of 2.9e-2 on <c>v41v/image</c> and <c>image-companion</c> (the M5
    /// Pro's managed lane 2.1e-2), 0 of 9 outputs bit-equal on either, while its towers pass their own gates.</para></summary>
    private void VerifyAnswers(BackendType backend, string name, DeepSeekGoldens.Case frozen, DeepSeekGoldens.Result result, bool greedy, string where, bool otherKernels)
    {
        string lane = LaneOf(backend);
        double spread = DeepSeek4RuntimeGoldensTests.LegacyChunkingSpread(lane, "v41");
        var distances = Enumerable.Range(0, result.Outputs.Count).Select(i =>
        {
            Assert.All(result.Outputs[i], v => Assert.True(float.IsFinite(v), $"{name} output {i}: a non-finite logit"));
            return MuseGlimmerGoldens.Distance(frozen.Outputs[i].Values, result.Outputs[i]);
        }).ToList();
        double median = distances.Select(d => d.RelL2).OrderBy(x => x).ElementAt(distances.Count / 2), worstL2 = distances.Max(d => d.RelL2);
        int bitEqual = Enumerable.Range(0, result.Outputs.Count).Count(i => frozen.Outputs[i].Sha256 == MuseGlimmerGoldens.Sha(result.Outputs[i]));
        double[] sensitivity = DeepSeek4RuntimeGoldensTests.CrossLaneSensitivity(name, distances.Count);
        double baseSpread = otherKernels ? CrossBackendMedian
            : !IsNewLane(backend) ? spread
            : DeepSeekGoldens.FrozenOnThisHost(BackendType.GgmlCpu) ? CrossBackendMedian
            : Math.Max(CrossBackendMedian, DeepSeekFrozenGoldensTests.CrossDeviceBound);
        string designMedian = median <= baseSpread ? "PASS" : "FAIL";
        string line = $"{name} on {where}: {result.Outputs.Count} outputs, median relL2 {median:E3}, worst relL2 {worstL2:E3}, {bitEqual} bit-equal; " +
            $"V4.1 chunking spread {spread:E3}; per output relL2 {string.Join(" ", distances.Select(d => d.RelL2.ToString("E1", System.Globalization.CultureInfo.InvariantCulture)))}";
        Assert.True(median <= baseSpread, $"{line}: median above {baseSpread:E2}");
        var spikes = Enumerable.Range(0, distances.Count).Where(i => distances[i].RelL2 > 4 * baseSpread).ToArray();
        int allowed = Math.Max(2, (int)Math.Ceiling(0.1 * distances.Count));
        // S3 allowance 5: an output within twice the legacy lanes' own widest distance there is excused (a flip the legacy's
        // implementations make between themselves too).
        var excused = spikes.Where(i => Math.Max(distances[i].RelL2, distances[i].RelMax) <= 2 * sensitivity[i]).ToArray();
        Assert.True(spikes.Length - excused.Length <= allowed,
            $"{line}: {spikes.Length - excused.Length} outputs above 4 x {baseSpread:E2} past twice the legacy lanes' distance there (at most {allowed}; " +
            $"{string.Join(",", spikes.Select(i => $"{i} {distances[i].RelL2:E2} vs legacy lanes {sensitivity[i]:E2}"))})");
        Assert.True(worstL2 <= 0.6, $"{line}: an output {worstL2:E3} from the frozen one");
        double tie = 2 * baseSpread * frozen.Outputs.Max(o => o.MaxAbs);
        int checkedArgmax = 0, nearTies = 0;
        for (int i = 0; i < distances.Count; i++)
        {
            (int top, float margin) = DeepSeek4RuntimeGoldensTests.TopMargin(frozen.Outputs[i].Values);
            if (margin <= tie || spikes.Contains(i))
            {
                nearTies++;
                continue;
            }
            checkedArgmax++;
            Assert.True(DeepSeekGoldens.ArgMax(result.Outputs[i]) == top,
                $"{name} output {i}: argmax {DeepSeekGoldens.ArgMax(result.Outputs[i])} is not the frozen {top} (margin {margin:F4} above {tie:F4}) ({where})");
        }
        string tokens = "";
        if (greedy)
        {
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
                    $"{name}: greedy parts at step {parted} ({ours} for the frozen {want[parted]}, rank {rank}), not a near-tie (bound {tie:F4}) ({where})");
            }
            tokens = parted < 0 ? $"; greedy {want.Length}/{want.Length} tokens equal" : $"; greedy equal for {parted} tokens, then a near-tie";
        }
        output.WriteLine($"{line}; median bound {baseSpread:E2} (design {designMedian}), {spikes.Length} spikes ({excused.Length} within allowance 5; " +
            $"design {(spikes.Length <= allowed ? "PASS" : "FAIL")}, at most {allowed}; " +
            $"{(spikes.Length == 0 ? "none" : string.Join(",", spikes.Select(i => $"{i} vs legacy lanes {sensitivity[i]:E2}")))}), argmax checked on " +
            $"{checkedArgmax}, {nearTies} near-ties{tokens}");
    }

    /// <summary>Image cases over a layer split (the real-weight run's placement): 2 and 5 stages answer as one device bit for
    /// bit on the managed backend, the image rows' router biases and Engram masks on every stage (YOCO at its default).</summary>
    [Theory]
    [InlineData("v41v/image", 2)]
    [InlineData("v41v/image-calls", 5)]
    [InlineData("v41v/image-rewind", 2)]
    public void ImageCasesOnStagesMatchOneDevice(string caseName, int stages)
    {
        var spec = DeepSeekGoldens.Cases.Single(c => c.Name == caseName);
        var one = RunRuntime(BackendType.Cpu, _dir, spec.Companion.Value, spec.Script, yoco: true).Result;
        var staged = RunRuntime(BackendType.Cpu, _dir, spec.Companion.Value, spec.Script, yoco: true, layerSplit: stages).Result;
        for (int i = 0; i < one.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(staged.Outputs[i]),
                $"{caseName} on {stages} stages output {i}: {MuseGlimmerGoldens.Distance(one.Outputs[i], staged.Outputs[i]).RelL2:E3} from one device");
        output.WriteLine($"{caseName}@yoco: {stages} stages, {one.Outputs.Count} outputs bit-equal to one device");
    }

    // ---------------------------------------------------------------- the runtime's own rules

    /// <summary>The managed backend's logits of a script on the vision fixture (mmproj tower), YOCO at its default or off.</summary>
    private List<float[]> RunScript(Func<DeepSeek41RuntimeModel, List<float[]>> script, bool yoco = false, BackendType backend = BackendType.Cpu,
        Action<DeepSeek41RuntimeModel> inspect = null)
        => RunRuntime(backend, _dir, Dsv41VisionFixture.Kind.Mmproj, m => new DeepSeekGoldens.Result(script((DeepSeek41RuntimeModel)m)), yoco, inspect)
            .Result.Outputs;

    private static float[] Span(DeepSeek41RuntimeModel m, int image)
    {
        var (rows, columns, seed) = Dsv41VisionFixture.Images[image];
        return m.EncodePatches(Dsv41VisionFixture.Patches(rows, columns, seed), rows, columns);
    }

    private static void Queue(DeepSeek41RuntimeModel m, float[] span, int offset, int first = 0, int count = -1)
    {
        int width = m.Config.HiddenSize, rows = span.Length / width;
        if (count < 0) count = rows - first;
        var tensor = new Tensor(HostAllocator, DType.Float32, count, width);
        tensor.SetElementsAsFloat(span[(first * width)..((first + count) * width)]);
        m.SetVisionEmbeddings(tensor, offset);
    }

    /// <summary>[text, a span of <paramref name="spanRows"/> image tokens, text].</summary>
    private static int[] Prompt(int before, int spanRows, int after, uint seed)
    {
        int[] t = DeepSeekGoldens.Tokens(before + after, seed);
        return t[..before].Concat(Enumerable.Repeat(Dsv41PrefillSplitFixture.ImageToken, spanRows)).Concat(t[before..]).ToArray();
    }

    private static double Worst(IReadOnlyList<float[]> a, IReadOnlyList<float[]> b)
    {
        Assert.Equal(a.Count, b.Count);
        double worst = 0;
        for (int i = 0; i < a.Count; i++)
        {
            var (l2, max) = MuseGlimmerGoldens.Distance(a[i], b[i]);
            worst = Math.Max(worst, Math.Max(l2, max));
        }
        return worst;
    }

    /// <summary>
    /// YOCO replays nothing in a forward call that carries image rows (the legacy's rule for a visual call): a 700-token call with
    /// a span in its middle, past the ring's step so it runs in several steps (one before the span, cut otherwise), answers as
    /// with YOCO off bit for bit; the text-only call before it is cut.
    /// </summary>
    [Fact]
    public void YocoReplaysNothingInACallThatCarriesImageRows()
    {
        List<float[]> Script(DeepSeek41RuntimeModel m)
        {
            float[] span = Span(m, 0);
            int rows = span.Length / m.Config.HiddenSize;
            m.ResetKVCache();
            var outputs = new List<float[]> { (float[])m.Forward(DeepSeekGoldens.Tokens(300, 0x1234567u)).Clone() };
            Queue(m, span, 600);
            outputs.Add((float[])m.Forward(Prompt(600, rows, 100, 0x7654321u)).Clone());
            foreach (int t in DeepSeekGoldens.Tokens(4, 0x1111u)) outputs.Add((float[])m.Forward(new[] { t }).Clone());
            return outputs;
        }
        int cuts = 0, step = 0;
        var exact = RunScript(Script, yoco: false);
        var yoco = RunScript(Script, yoco: true, inspect: m => { cuts = m.ReplayCutSteps; step = m.MaxSequenceStepRows; });
        double image = Worst(exact.Skip(1).ToList(), yoco.Skip(1).ToList()), text = Worst(exact.Take(1).ToList(), yoco.Take(1).ToList());
        output.WriteLine($"steps of at most {step} rows; YOCO cut {cuts} steps; text call vs exact {text:E3}; the image call and decode after it vs exact {image:E3}");
        Assert.True(step < 700 + 17, $"the image call ran in one step of {step} rows: the test needs several");
        Assert.True(cuts > 0, "YOCO cut nothing in the text-only call");
        Assert.True(text > 0, "the text-only call's YOCO left it exact");
        // The image call starts after a YOCO-cut call: its window reads the replay layers' rows of that call's kept tail only
        // (its last 140 >= the 128-row window), so everything after it is the same as without YOCO.
        Assert.True(image == 0, $"the call carrying an image was cut by YOCO ({image:E3} from exact)");
    }

    /// <summary>Rewinds around an image span: past the span (into the text after it), into the span (its tail rows queued again)
    /// and before it (the whole span again), each followed by the same rows, answer as a fresh prefill of the same calls, bit
    /// for bit on the managed backend (the Engram history and the compressors' states by position).</summary>
    [Theory]
    [InlineData(70)]   // into the text after the span (30 + 17 = 47)
    [InlineData(40)]   // into the span
    [InlineData(30)]   // its start
    public void RewindsAroundAnImageSpanEqualAFreshPrefill(int target)
    {
        List<float[]> Script(DeepSeek41RuntimeModel m, bool rewind)
        {
            float[] span = Span(m, 0);
            int rows = span.Length / m.Config.HiddenSize;
            int[] prompt = Prompt(30, rows, 60, 0x3141592u);
            int[] decode = DeepSeekGoldens.Tokens(6, 0x2718281u);
            m.ResetKVCache();
            if (rewind)
            {
                Queue(m, span, 30);
                m.Forward(prompt);
                for (int i = 0; i < 3; i++) m.Forward(new[] { decode[i] });
                Assert.True(m.TryTruncateKVCache(target), $"the rewind to {target} was refused");
            }
            else if (target > 0)
            {
                // The fresh run: the prefix up to the target in one call, its image rows queued.
                int tail = Math.Max(0, Math.Min(rows, target - 30));
                if (tail > 0) Queue(m, span, 30, 0, tail);
                m.Forward(prompt[..target]);
            }
            // Then the rest of the prompt (the span's remaining rows queued where they fall) and the decode steps.
            int first = Math.Max(0, target - 30);
            if (first < rows) Queue(m, span, Math.Max(0, 30 - target), first);
            var outputs = new List<float[]> { (float[])m.Forward(prompt[target..]).Clone() };
            for (int i = 3; i < 6; i++) outputs.Add((float[])m.Forward(new[] { decode[i] }).Clone());
            return outputs;
        }
        var fresh = RunScript(m => Script(m, rewind: false));
        var rewound = RunScript(m => Script(m, rewind: true));
        double worst = Worst(fresh, rewound);
        output.WriteLine($"rewind to {target} (span [30, 47)) and the rows again vs a fresh prefill of the same calls: worst {worst:E3}");
        Assert.True(worst == 0, $"the rewound cache answers {worst:E3} from a fresh one");
    }

    /// <summary>
    /// A follow-up turn: turn 1 (text, an image span, text) prefilled, its reply decoded, then the follow-up prompt; against a cold
    /// prefill of the whole second turn with the same image rows queued: within the text-only control (the same calls with text
    /// in the span's place), which measures what the steps' own arithmetic differs by with no image involved (measured on the
    /// managed backend: 0 with the image, 7.0e-3 for the control).
    /// </summary>
    [Fact]
    public void AFollowUpPastTheImageAnswersAsAColdPrefill()
    {
        (double Image, double Control) Measure(bool image)
        {
            List<float[]> Script(DeepSeek41RuntimeModel m, bool cold)
            {
                float[] span = Span(m, 1);
                int rows = span.Length / m.Config.HiddenSize;
                int[] turn1 = Prompt(40, rows, 20, 0x5555u);
                if (!image) turn1 = turn1.Select((t, i) => t == Dsv41PrefillSplitFixture.ImageToken ? i % 256 : t).ToArray();
                int[] reply = DeepSeekGoldens.Tokens(8, 0x6666u), followUp = DeepSeekGoldens.Tokens(24, 0x7777u);
                int[] turn2 = turn1.Concat(reply).Concat(followUp).ToArray();
                m.ResetKVCache();
                var outputs = new List<float[]>();
                if (cold)
                {
                    if (image) Queue(m, span, 40);
                    outputs.Add((float[])m.Forward(turn2).Clone());
                }
                else
                {
                    if (image) Queue(m, span, 40);
                    m.Forward(turn1);
                    foreach (int t in reply) m.Forward(new[] { t });
                    outputs.Add((float[])m.Forward(followUp).Clone());
                }
                foreach (int t in DeepSeekGoldens.Tokens(4, 0x8888u)) outputs.Add((float[])m.Forward(new[] { t }).Clone());
                return outputs;
            }
            return (Worst(RunScript(m => Script(m, cold: true)), RunScript(m => Script(m, cold: false))), 0);
        }
        double withImage = Measure(image: true).Image, control = Measure(image: false).Image;
        output.WriteLine($"follow-up past an image vs a cold prefill: worst {withImage:E3}; the text-only control {control:E3}");
        Assert.True(withImage <= Math.Max(4 * control, 1e-5), $"reuse past the image differs by {withImage:E3}, the text control by {control:E3}");
    }

    /// <summary>The image rows rank experts with the visual bias and take no Engram: with the visual bias replaced by the text
    /// one, the answer after an image moves; a text-only prompt is the same either way.</summary>
    [Fact]
    public void ImageRowsRouteWithTheVisualBias()
    {
        List<float[]> Script(DeepSeek41RuntimeModel m, bool textBiasOnly)
        {
            if (textBiasOnly)
                for (int l = 0; l < m.Config.NumLayers; l++)
                {
                    string pair = $"blk.{l}.exp_probs_b_text_vision.bias";
                    Tensor t = m.WeightForTests(pair);
                    float[] v = t.GetElementsAsFloat(2 * Dsv41PrefillSplitFixture.Experts);
                    Array.Copy(v, 0, v, Dsv41PrefillSplitFixture.Experts, Dsv41PrefillSplitFixture.Experts);
                    t.SetElementsAsFloat(v);
                }
            float[] span = Span(m, 0);
            int rows = span.Length / m.Config.HiddenSize;
            m.ResetKVCache();
            Queue(m, span, 12);
            var outputs = new List<float[]> { (float[])m.Forward(Prompt(12, rows, 12, 0x9999u)).Clone() };
            m.ResetKVCache();
            outputs.Add((float[])m.Forward(DeepSeekGoldens.Tokens(40, 0xAAAAu)).Clone());
            return outputs;
        }
        var visual = RunScript(m => Script(m, false));
        var text = RunScript(m => Script(m, true));
        double image = Worst(visual.Take(1).ToList(), text.Take(1).ToList()), plain = Worst(visual.Skip(1).ToList(), text.Skip(1).ToList());
        output.WriteLine($"the visual bias replaced by the text one: after an image {image:E3}, a text-only prompt {plain:E3}");
        Assert.True(image > 1e-3, "the visual router bias did not reach the image rows");
        Assert.True(plain == 0, "the visual router bias reached text rows");
    }

    /// <summary>Companions that do not fit the text model are refused before anything is attached.</summary>
    [Fact]
    public void MismatchedCompanionsAreRefused()
    {
        Directory.CreateDirectory(_dir);
        string text = DeepSeekGoldens.WriteFixture("v41v", _dir);
        string plain = DeepSeekGoldens.WriteFixture("v41", Path.Combine(_dir, "plain"));
        string mmproj = DeepSeekGoldens.WriteCompanion(Dsv41VisionFixture.Kind.Mmproj, _dir);
        string companion = DeepSeekGoldens.WriteCompanion(Dsv41VisionFixture.Kind.CompanionBf16, _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        // The 256-id text fixture has no image placeholder (and no exp_probs_b_vl).
        using (var m = Assert.IsType<DeepSeek41RuntimeModel>(DeepSeek41Architecture.CreateRuntimeModel(plain, BackendType.Cpu)))
        {
            var e = Assert.Throws<NotSupportedException>(() => m.LoadVisionEncoder(mmproj));
            output.WriteLine($"an mmproj on a text model without the image token: {e.Message}");
            Assert.Contains("image token", e.Message);
            e = Assert.Throws<NotSupportedException>(() => m.LoadVisionEncoder(companion));
            output.WriteLine($"a companion on another tokenizer: {e.Message}");
            Assert.False(m.IsVisionEncoderLoaded);
        }
        // A companion is not a text model, and a text model is not a companion.
        using (var m = Assert.IsType<DeepSeek41RuntimeModel>(DeepSeek41Architecture.CreateRuntimeModel(text, BackendType.Cpu)))
        {
            var e = Assert.Throws<NotSupportedException>(() => m.LoadVisionEncoder(text));
            output.WriteLine($"the text GGUF as a companion: {e.Message}");
            Assert.Throws<InvalidOperationException>(() => m.SetVisionEmbeddings(new Tensor(HostAllocator, DType.Float32, 3, m.Config.HiddenSize), 0));
            Assert.False(m.IsVisionEncoderLoaded);
            m.LoadVisionEncoder(mmproj);
            Assert.True(m.IsVisionEncoderLoaded);
            Assert.Equal(Dsv41PrefillSplitFixture.ImageToken, m.ImageTokenId);
        }
    }

    /// <summary>
    /// Video frames are timestamped images (chat level): through the model's multimodal injector, a prompt with two frame
    /// placeholders (a video message's frames) expands into two spans of the frames' own sizes, whose rows the injector queues;
    /// the forward answers as the same rows encoded from the frames' patches and queued by hand, bit for bit (the managed
    /// backend), so the injector's path (the processor, the tower, the span assembly, the media cache) is the tower's.
    /// </summary>
    [Fact]
    public void VideoFramesExpandThroughTheInjectorAsImageSpans()
    {
        Directory.CreateDirectory(_dir);
        string Frame(string name, int width, int height, int seed)
        {
            var rgb = new byte[width * height * 3];
            var rng = new Random(seed);
            rng.NextBytes(rgb);
            string path = Path.Combine(_dir, name);
            using var image = new ImageMagick.MagickImage(rgb, new ImageMagick.PixelReadSettings((uint)width, (uint)height, ImageMagick.StorageType.Char, "RGB"));
            image.Write(path, ImageMagick.MagickFormat.Png);
            return path;
        }
        string f0 = Frame("frame0.png", 24, 16, 5), f1 = Frame("frame1.png", 20, 28, 6);
        int ImageToken = Dsv41PrefillSplitFixture.ImageToken;
        List<float[]> Script(DeepSeek41RuntimeModel m, bool injector)
        {
            int[] text = DeepSeekGoldens.Tokens(30, 0xBEEFu);
            var tokens = new List<int>(text[..10]) { ImageToken };
            tokens.AddRange(text[10..20]);
            tokens.Add(ImageToken);
            tokens.AddRange(text[20..]);
            m.ResetKVCache();
            int[] expanded;
            if (injector)
            {
                var history = new List<ChatMessage> { new() { Role = "user", Content = "Frames at 0s and 1s.", IsVideo = true, ImagePaths = new() { f0, f1 } } };
                lock (m.GpuComputeLock)
                {
                    expanded = m.MultimodalInjector.ProcessPromptTokens(history, tokens, "video").ToArray();
                    var spans = m.MultimodalInjector.GetPreparedMediaSpans("video");
                    Assert.Equal(2, spans.Count);
                    output.WriteLine($"spans [{spans[0].Start}, {spans[0].End}) and [{spans[1].Start}, {spans[1].End}) in {expanded.Length} tokens");
                    Assert.True(m.MultimodalInjector.QueuePromptEmbeddings(0, "video"), "the injector queued no rows");
                }
            }
            else
            {
                var processor = m.VisionTower.CreateImageProcessor();
                var rows = new List<float[]>();
                foreach (string f in new[] { f0, f1 })
                {
                    var (patches, grid) = processor.ProcessImage(f);
                    rows.Add(m.EncodePatches(patches, grid.PatchRows, grid.PatchColumns));
                }
                int width = m.Config.HiddenSize, n0 = rows[0].Length / width, n1 = rows[1].Length / width;
                expanded = text[..10].Concat(Enumerable.Repeat(ImageToken, n0)).Concat(text[10..20]).Concat(Enumerable.Repeat(ImageToken, n1))
                    .Concat(text[20..]).ToArray();
                Queue(m, rows[0], 10);
                Queue(m, rows[1], 10 + n0 + 10);
            }
            var outputs = new List<float[]> { (float[])m.ForwardRefill(expanded).Clone() };
            if (injector) m.MultimodalInjector.ClearPreparedPromptState("video");
            foreach (int t in DeepSeekGoldens.Tokens(3, 0xCAFEu)) outputs.Add((float[])m.Forward(new[] { t }).Clone());
            return outputs;
        }
        var byInjector = RunScript(m => Script(m, injector: true));
        var byHand = RunScript(m => Script(m, injector: false));
        double worst = Worst(byInjector, byHand);
        output.WriteLine($"two video frames through the injector vs encoded and queued by hand: worst {worst:E3}");
        Assert.True(worst == 0, $"the injector's frames answer {worst:E3} from the tower's");
    }

    /// <summary>
    /// The engine with the prefix cache (the radix keys hold an image's content at its span): turn 2, a follow-up about turn 1's
    /// image, reuses the KV through the image and the whole previous turn, and generates as a cold engine; a conversation with
    /// another image in the same place reuses at most the text before the span and generates as a cold engine (managed backend:
    /// a prompt's rows round as a whole prompt's, so the streams are equal token for token).
    /// </summary>
    [Fact]
    public async System.Threading.Tasks.Task TheEngineReusesPastTheImageAndNotPastAnotherOne()
    {
        Directory.CreateDirectory(_dir);
        string Picture(string name, int seed)
        {
            var rgb = new byte[24 * 20 * 3];
            new Random(seed).NextBytes(rgb);
            string path = Path.Combine(_dir, name);
            using var image = new ImageMagick.MagickImage(rgb, new ImageMagick.PixelReadSettings(24, 20, ImageMagick.StorageType.Char, "RGB"));
            image.Write(path, ImageMagick.MagickFormat.Png);
            return path;
        }
        string imageA = Picture("a.png", 31), imageB = Picture("b.png", 32);
        string path = DeepSeekGoldens.WriteFixture("v41v", _dir), mmproj = DeepSeekGoldens.WriteCompanion(Dsv41VisionFixture.Kind.Mmproj, _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = 0;
        try
        {
            using var model = Assert.IsType<DeepSeek41RuntimeModel>(DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu));
            model.LoadVisionEncoder(mmproj);
            int image = Dsv41PrefillSplitFixture.ImageToken;
            int[] text = DeepSeekGoldens.Tokens(80, 0x4242u);
            List<int> Turn1() => text[..40].Append(image).Concat(text[40..60]).ToList();
            List<ChatMessage> History(string picture) => new() { new() { Role = "user", Content = "Describe.", ImagePaths = new() { picture } } };
            var config = new TensorSharp.Runtime.Scheduling.SchedulerConfig
            {
                MaxNumBatchedTokens = 4096, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 1024, SoloPrefillChunkSize = 1024,
                NumBlocks = 64, BlockSize = 256, EnablePrefixCaching = true, DecodeQuantumTokens = 256,
            };
            async System.Threading.Tasks.Task<(int Reused, List<int> Output, int Start, int End, int Prompt)> Generate(TensorSharp.Runtime.Scheduling.InferenceEngine engine,
                List<int> tokens, List<ChatMessage> history, string id)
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
                        mediaSpans: spans, cacheScope: "dsv41-vision");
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
            List<int> Turn2(List<int> reply) => Turn1().Concat(reply).Concat(text[60..80]).ToList();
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
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
        }
    }

    /// <summary>V4.1 has no audio tower whatever is loaded: audio is refused with the legacy's words.</summary>
    [Fact]
    public void AudioIsRefusedWithTheLegacyWords()
        => Assert.Equal(TensorSharp.Models.Architecture.AudioInputSupport.DeepSeek41Message,
            TensorSharp.Models.Architecture.AudioInputSupport.UnsupportedReasonFor("deepseek41", audioEncoderLoaded: false));

    /// <summary>The image-greedy case teacher-forced on the frozen tokens: the image prompt, then each frozen token.</summary>
    internal static DeepSeekGoldens.Result TeacherForcedImageGreedy(ModelBase model, int[] frozenTokens)
        => DeepSeekGoldens.ImageGreedyTeacherForced(model, frozenTokens);
}
