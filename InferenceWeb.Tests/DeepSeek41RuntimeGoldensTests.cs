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
/// DeepSeek V4.1 on the shared decoder runtime (<see cref="DeepSeek41RuntimeModel"/>, stage S3 of docs/design/deepseek-unified.md)
/// held to the legacy model's outputs frozen per lane in stage S0 (<see cref="DeepSeekGoldens"/>), each lane against its own frozen
/// legacy with the gates and allowances of <see cref="DeepSeek4RuntimeGoldensTests"/> (design section 6.1). YOCO bounded replay is
/// compared like with like: the runtime with YOCO off (the model seam's keep 0) against the legacy's exact cases, and with the
/// legacy's default (keep 140) against its <c>@yoco</c> cases (GGML lanes; the legacy's managed executor and direct CUDA engine
/// have no YOCO). The runtime's own chunking spread is printed; a rewind within the compressors' reach equals a fresh prefill; a
/// rewind into positions YOCO skipped is refused; the host-gathered Engram rows equal the device-gathered ones bit for bit.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class DeepSeek41RuntimeGoldensTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv41-runtime-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The V4.1 cases a backend's frozen lane holds (DSpark's are stage S6's): the exact ones, and on a GGML lane
    /// their YOCO variants.</summary>
    private static TheoryData<string, bool> CasesOn(BackendType backend)
    {
        var data = new TheoryData<string, bool>();
        string lane = DeepSeek4RuntimeGoldensTests.FrozenLaneOf(backend);
        // The vision cases (a companion) are DeepSeek41VisionRuntimeTests'.
        foreach (var c in DeepSeekGoldens.Cases.Where(c => DeepSeekGoldens.IsV41(c.Fixture) && !c.Drafter && c.Companion == null))
        {
            if (DeepSeekGoldens.Find(c.Name, lane) != null) data.Add(c.Name, false);
            if (backend != BackendType.Mlx && DeepSeekGoldens.Find(c.Name + DeepSeekGoldens.YocoSuffix, lane) != null) data.Add(c.Name, true);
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

    /// <summary>Runs <paramref name="script"/> on the runtime family over <paramref name="fixture"/>'s checkpoint, YOCO at the
    /// legacy's default (<paramref name="yoco"/>) or off; the Engram tables where the family places them unless
    /// <paramref name="engramOnHost"/> says.</summary>
    internal static (string FixtureSha, DeepSeekGoldens.Result Result) RunRuntime(string fixture, BackendType backend, string dir,
        Func<ModelBase, DeepSeekGoldens.Result> script, bool yoco, bool? engramOnHost = null, Action<DeepSeek41RuntimeModel> inspect = null,
        int layerSplit = 1, Action<DeepSeek41RuntimeModel> prepare = null)
    {
        Directory.CreateDirectory(dir);
        string path = DeepSeekGoldens.WriteFixture(fixture, dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = yoco ? null : 0;
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = engramOnHost;
        try
        {
            using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: layerSplit);
            if (layerSplit > 1) Assert.Equal(layerSplit, ((StandardDecoderModel)model).Mesh.Stages);
            var family = Assert.IsType<DeepSeek41RuntimeModel>(model);
            prepare?.Invoke(family);
            var result = script(model);
            inspect?.Invoke(family);
            return (MuseGlimmerGoldens.FileSha(path), result);
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null;
        }
    }

    private void Verify(BackendType backend, string caseName, bool yoco, bool otherKernels = false)
        => DeepSeek4RuntimeGoldensTests.VerifyCase(output, backend, caseName, yoco ? caseName + DeepSeekGoldens.YocoSuffix : caseName,
            (fixture, b, script) => RunRuntime(fixture, b, _dir, script, yoco), otherKernels: otherKernels);

    // ---------------------------------------------------------------- the lanes

    [Theory]
    [MemberData(nameof(CpuCases))]
    public void RuntimeOnTheManagedBackendMatchesFrozenLegacy(string caseName, bool yoco) => Verify(BackendType.Cpu, caseName, yoco);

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

    /// <summary>TensorSharp's kernels on ggml_metal round a prompt's products another way than ggml-metal's, and the caches' trained rounding
    /// makes a step function of every value, so one prompt says little: over many, their logits are no farther from the exact arithmetic
    /// (dequantized weights times F32 rows) than ggml-metal's. (An M5 Pro over 200 prompts: 0.95 times as far, one standard error 1.04x.)</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TensorSharpsMetalKernelsAreAsExactAsGgmls()
    {
        const int Prompts = 60;
        float[][] Logits(BackendType backend, bool exact)
        {
            var rows = new List<float[]>();
            RunRuntime("v41", backend, _dir, model =>
            {
                ((StandardDecoderModel)model).FloatProductsForTests = exact;
                for (int p = 0; p < Prompts; p++)
                {
                    model.ResetKVCache();
                    rows.Add((float[])model.Forward(DeepSeekGoldens.Tokens(24 + 7 * p, (uint)(100 + p))).Clone());
                }
                return new DeepSeekGoldens.Result(rows);
            }, yoco: false);
            return rows.ToArray();
        }

        float[][] exact = Logits(BackendType.Cpu, exact: true), ggml, ours;
        using (new MetalStepParts(0)) ggml = Logits(BackendType.GgmlMetal, exact: false);
        ours = Logits(BackendType.GgmlMetal, exact: false);
        double Off(float[][] rows) => Math.Exp(rows.Select((row, p) => Math.Log(MuseGlimmerGoldens.Distance(exact[p], row).RelL2)).Average());
        double off = Off(ours), ggmls = Off(ggml);
        output.WriteLine($"{Prompts} prompts, geometric mean relL2 from the exact arithmetic: TensorSharp's kernels {off:E3}, ggml-metal's {ggmls:E3} ({off / ggmls:F2}x)");
        Assert.True(off < 1.3 * ggmls, $"{off:E3} from the exact arithmetic, ggml-metal's kernels {ggmls:E3}");
    }

    /// <summary>MLX is a new lane (legacy had none): held to the managed lane's frozen outputs with the recorded cross-backend
    /// expectation (exact cases only: the managed lane has no YOCO).</summary>
    [MlxTheory]
    [MemberData(nameof(MlxCases))]
    public void RuntimeOnMlxMatchesFrozenLegacyWithinTheCrossBackendSpread(string caseName, bool yoco) => Verify(BackendType.Mlx, caseName, yoco);

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(GgmlCudaCases))]
    public void RuntimeOnGgmlCudaMatchesFrozenLegacy(string caseName, bool yoco) => Verify(BackendType.GgmlCuda, caseName, yoco);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(GgmlVulkanCases))]
    public void RuntimeOnGgmlVulkanMatchesFrozenLegacy(string caseName, bool yoco) => Verify(BackendType.GgmlVulkan, caseName, yoco);

    /// <summary>The direct CUDA lane (the CUDA graph executor here; the legacy's Dsv4CudaEngine there): Q8_0 cases, no YOCO.</summary>
    [CudaTheory]
    [MemberData(nameof(CudaCases))]
    public void RuntimeOnCudaMatchesFrozenLegacy(string caseName, bool yoco) => Verify(BackendType.Cuda, caseName, yoco);

    // ---------------------------------------------------------------- the runtime's own spreads

    /// <summary>The runtime's own chunking spread (the long prompt in one call against uneven and aligned calls), exact and
    /// under YOCO, on each lane (printed; the gates may tighten from it).</summary>
    [Theory]
    [InlineData("v41-f32")]
    [InlineData("v41")]
    public void RuntimeChunkingSpreadOnTheManagedBackend(string fixture) => ReportChunkingSpread(BackendType.Cpu, fixture);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v41-f32")]
    [InlineData("v41")]
    public void RuntimeChunkingSpreadOnGgmlCpu(string fixture) => ReportChunkingSpread(BackendType.GgmlCpu, fixture);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("v41-f32")]
    [InlineData("v41")]
    public void RuntimeChunkingSpreadOnGgmlMetal(string fixture) => ReportChunkingSpread(BackendType.GgmlMetal, fixture);

    [MlxTheory]
    [InlineData("v41-f32")]
    [InlineData("v41")]
    public void RuntimeChunkingSpreadOnMlx(string fixture) => ReportChunkingSpread(BackendType.Mlx, fixture);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("v41-f32")]
    [InlineData("v41")]
    public void RuntimeChunkingSpreadOnGgmlCuda(string fixture) => ReportChunkingSpread(BackendType.GgmlCuda, fixture);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("v41-f32")]
    [InlineData("v41")]
    public void RuntimeChunkingSpreadOnGgmlVulkan(string fixture) => ReportChunkingSpread(BackendType.GgmlVulkan, fixture);

    [CudaTheory]
    [InlineData("v41")]
    public void RuntimeChunkingSpreadOnCuda(string fixture) => ReportChunkingSpread(BackendType.Cuda, fixture);

    private void ReportChunkingSpread(BackendType backend, string fixture)
    {
        foreach (bool yoco in new[] { false, true })
        {
            var whole = RunRuntime(fixture, backend, _dir, DeepSeek4RuntimeGoldensTests.Spec($"{fixture}/sparse").Script, yoco).Result;
            foreach (string variant in new[] { "steps-uneven", "steps-aligned" })
            {
                var split = RunRuntime(fixture, backend, _dir, DeepSeek4RuntimeGoldensTests.Spec($"{fixture}/{variant}").Script, yoco).Result;
                int skipOutputs = split.Outputs.Count - whole.Outputs.Count;
                double l2 = 0, max = 0;
                int bitEqual = 0;
                for (int i = 0; i < whole.Outputs.Count; i++)
                {
                    var (a, b) = MuseGlimmerGoldens.Distance(whole.Outputs[i], split.Outputs[skipOutputs + i]);
                    l2 = Math.Max(l2, a);
                    max = Math.Max(max, b);
                    if (MuseGlimmerGoldens.Sha(whole.Outputs[i]) == MuseGlimmerGoldens.Sha(split.Outputs[skipOutputs + i])) bitEqual++;
                }
                string lane = DeepSeekGoldens.LaneKey(backend);
                double legacy = backend == BackendType.Mlx || yoco ? double.NaN : DeepSeek4RuntimeGoldensTests.LegacyChunkingSpread(lane, fixture);
                output.WriteLine($"runtime chunking spread {fixture} {variant} vs sparse on {lane}{(yoco ? " (YOCO default)" : " (exact)")}: " +
                    $"worst relL2 {l2:E3}, largest difference {max:E3}, {bitEqual}/{whole.Outputs.Count} bit-equal; legacy's uneven {legacy:E3}");
            }
        }
    }

    // ---------------------------------------------------------------- layer split

    /// <summary>
    /// Whole-layer stages (--layer-split) on the managed CPU answer as one device, bit for bit: the delayed gates and a
    /// boundary-crossing index group's queries ride the stage carry, the KV sources' new rows reach the later stages' mirrors of
    /// their caches, the candidate source's pooled block scores reach the later stages' index layers, and a YOCO replay cuts
    /// the rows inside the replay layer's stage and the later stages run the kept rows. Five stages put every layer on its own
    /// (each boundary crossed; the sparse case's candidate filter masks index layers on later stages); two let the planner
    /// choose (layers 0-1 | 2-4: the ratio-2 group's selection and its source's rows cross, the long prompt selects).
    /// </summary>
    [Theory]
    [InlineData("v41-f32/sparse", 2, false)]
    [InlineData("v41/sparse", 2, true)]
    [InlineData("v41-f32/sparse", 5, false)]
    [InlineData("v41/sparse", 5, false)]
    [InlineData("v41/sparse", 5, true)]
    [InlineData("v41/steps-uneven", 2, true)]
    [InlineData("v41-f32/decode", 5, false)]
    [InlineData("v41/decode", 5, true)]
    [InlineData("v41/rewind", 5, true)]
    [InlineData("v41/greedy", 5, true)]
    public void StagesMatchOneDeviceOnTheManagedBackend(string caseName, int stages, bool yoco)
    {
        var spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        var one = RunRuntime(spec.Fixture, BackendType.Cpu, _dir, spec.Script, yoco).Result;
        string layout = "";
        var staged = RunRuntime(spec.Fixture, BackendType.Cpu, _dir, spec.Script, yoco, layerSplit: stages,
            inspect: m => layout = string.Join(",", Enumerable.Range(0, m.Config.NumLayers).Select(l => m.Mesh.StageOf(l)))).Result;
        output.WriteLine($"stage of each layer: {layout}");
        for (int i = 0; i < one.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(staged.Outputs[i]),
                $"{caseName} on {stages} stages (YOCO {yoco}) output {i}: {MuseGlimmerGoldens.Distance(one.Outputs[i], staged.Outputs[i]).RelL2:E3} from one device");
        output.WriteLine($"{caseName}{(yoco ? "@yoco" : "")}: {stages} stages, {one.Outputs.Count} outputs bit-equal to one device");
    }

    /// <summary>A long decode: a 200-token prompt, then 600 one-token steps (the KV sources' compressors write a row every step or
    /// two, and the steps cross compressed-row buckets that trace them again).</summary>
    private static DeepSeekGoldens.Result LongDecode(ModelBase model)
    {
        int[] t = DeepSeekGoldens.Tokens(200 + 600, 0x68E31DA4u);
        model.ResetKVCache();
        var outputs = new List<float[]> { (float[])model.Forward(t[..200]).Clone() };
        for (int p = 200; p < t.Length; p++) outputs.Add((float[])model.Forward(new[] { t[p] }).Clone());
        return new DeepSeekGoldens.Result(outputs);
    }

    private void AssertSameOutputs(DeepSeekGoldens.Result want, DeepSeekGoldens.Result got, string label)
    {
        int first = -1;
        for (int i = 0; i < want.Outputs.Count && first < 0; i++)
            if (MuseGlimmerGoldens.Sha(want.Outputs[i]) != MuseGlimmerGoldens.Sha(got.Outputs[i])) first = i;
        Assert.True(first < 0, $"{label}: output {first} (decode step {first - 1}) differs by " +
            $"{(first < 0 ? 0 : MuseGlimmerGoldens.Distance(want.Outputs[first], got.Outputs[first]).RelL2):E3}; the last by " +
            $"{MuseGlimmerGoldens.Distance(want.Outputs[^1], got.Outputs[^1]).RelL2:E3}");
    }

    /// <summary>
    /// A long decode over whole-layer stages answers as one device, bit for bit, on the managed CPU, its stage boundaries crossed
    /// on the (simulated) devices: every decode step's new compressed rows and indexer keys of a KV source reach the later
    /// stages' mirrors of its caches at their rows, step after step, advanced and traced again across the buckets.
    /// </summary>
    [Theory]
    [InlineData(2)]
    [InlineData(5)]
    public void ALongDecodeOverStagesMatchesOneDeviceOnTheManagedBackend(int stages)
    {
        var one = RunRuntime("v41", BackendType.Cpu, _dir, LongDecode, yoco: false).Result;
        string census = "";
        DeepSeekGoldens.Result staged;
        DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = true;
        try
        {
            staged = RunRuntime("v41", BackendType.Cpu, _dir, LongDecode, yoco: false, layerSplit: stages,
                inspect: m => census = $"device hand-offs {m.Census.DeviceHandOffs}, host {m.Census.HostHandOffs}, advances {m.DecodeAdvances}").Result;
        }
        finally { DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = null; }
        AssertSameOutputs(one, staged, $"{stages} stages against one device");
        output.WriteLine($"{stages} stages: {one.Outputs.Count} outputs bit-equal to one device ({census})");
    }

    /// <summary>
    /// A KV source's rows passed on through a middle stage (the seven-layer span fixture over four stages: the ratio-1 source,
    /// layer 2, shares its stage with the ratio-2 layer 1 and is read on the two stages after it): over a long decode the writer's
    /// stage is traced again at its ratio-2 buckets while the middle stage (ratio 1 only) advances, and the last stage's mirror
    /// rows must follow the run, not the writer's earlier trace. Bit-equal to one device on the managed CPU, the stage extra on
    /// its (simulated) devices (V4.1 1017 over four ggml_cuda stages drifted from decode step ~256 on: KV source 20's rows).
    /// </summary>
    [Fact]
    public void KvSourceRowsPassedOnThroughAMiddleStageFollowTheRunOnTheManagedBackend()
    {
        var one = RunRuntime("v41-span", BackendType.Cpu, _dir, LongDecode, yoco: false).Result;
        string layout = "", census = "";
        DeepSeekGoldens.Result staged;
        DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = true;
        // Stages 0 | 1-2 | 3-4 | 5-6: the only cuts this flow allows.
        ModelBase.StageCutsForTests.Value = l => l is 1 or 3 or 5;
        try
        {
            staged = RunRuntime("v41-span", BackendType.Cpu, _dir, LongDecode, yoco: false, layerSplit: 4, inspect: m =>
            {
                layout = string.Join(",", Enumerable.Range(0, m.Config.NumLayers).Select(l => m.Mesh.StageOf(l)));
                census = $"device hand-offs {m.Census.DeviceHandOffs}, host {m.Census.HostHandOffs}, advances {m.DecodeAdvances}";
            }).Result;
        }
        finally
        {
            DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = null;
            ModelBase.StageCutsForTests.Value = null;
        }
        output.WriteLine($"stage of each layer: {layout}; {census}");
        // The shape the check needs: the source (layer 2) on the stage of a ratio-2 layer (1), its readers 3..6 on two later stages.
        var stageOf = layout.Split(',').Select(int.Parse).ToArray();
        Assert.True(stageOf[1] == stageOf[2] && stageOf[3] > stageOf[2] && stageOf[6] > stageOf[3],
            $"the planner's split ({layout}) does not pass layer 2's rows through a middle stage");
        AssertSameOutputs(one, staged, "4 stages (layer 2's rows passed on) against one device");
        output.WriteLine($"4 stages: {one.Outputs.Count} outputs bit-equal to one device");
    }

    /// <summary>
    /// The span fixture's pass-on over four ggml_cuda stages: the stage extra handed on the devices (forced on here) is the host's
    /// hand-off, bit for bit, over the long decode.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 4)]
    [InlineData(4)]
    public void KvSourceRowsPassedOnThroughAMiddleStageFollowTheRunOnGgmlCuda(int stages)
    {
        Assert.Equal(4, stages);
        ModelBase.StageCutsForTests.Value = l => l is 1 or 3 or 5;
        string census = "", layout = "";
        long deviceHandOffs = 0, advances = 0;
        try
        {
            var host = RunRuntime("v41-span", BackendType.GgmlCuda, _dir, LongDecode, yoco: false, layerSplit: 4,
                prepare: m => m.StageHandOffOnHostForTests = true).Result;
            DeepSeekGoldens.Result device;
            DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = true;
            try
            {
                device = RunRuntime("v41-span", BackendType.GgmlCuda, _dir, LongDecode, yoco: false, layerSplit: 4, inspect: m =>
                {
                    layout = string.Join(",", Enumerable.Range(0, m.Config.NumLayers).Select(l => m.Mesh.StageOf(l)));
                    deviceHandOffs = m.Census.DeviceHandOffs;
                    advances = m.DecodeAdvances;
                    census = $"device hand-offs {m.Census.DeviceHandOffs}, host {m.Census.HostHandOffs}, advances {m.DecodeAdvances}";
                }).Result;
            }
            finally { DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = null; }
            output.WriteLine($"stage of each layer: {layout}; {census}");
            // The shape and the path the check needs: layer 2's rows passed through stage 2 on the devices, decode steps advanced.
            Assert.Equal("0,1,1,2,2,3,3", layout);
            Assert.True(deviceHandOffs > 0 && advances > 0, $"the device run handed nothing on its devices or advanced no step ({census})");
            AssertSameOutputs(host, device, "4 ggml_cuda stages, the extra on the devices against through the host");
            output.WriteLine($"4 ggml_cuda stages: {host.Outputs.Count} outputs bit-equal");
        }
        finally { ModelBase.StageCutsForTests.Value = null; }
    }

    /// <summary>
    /// The span fixture's pass-on over four direct-CUDA stages (a GPU each): the stage extra handed on the devices (forced on
    /// here; CudaStageLink's copies, ordered on the devices' streams) is the host's hand-off, bit for bit, over the long decode.
    /// V4.1 1017 over four A40s on direct CUDA had drifted as on ggml_cuda with the extra on the devices (paired NLL x1.124).
    /// </summary>
    [MultiCudaTheory(4)]
    [InlineData(4)]
    public void KvSourceRowsPassedOnThroughAMiddleStageFollowTheRunOnDirectCuda(int stages)
    {
        Assert.Equal(4, stages);
        ModelBase.StageCutsForTests.Value = l => l is 1 or 3 or 5;
        string census = "";
        try
        {
            var host = RunRuntime("v41-span", BackendType.Cuda, _dir, LongDecode, yoco: false, layerSplit: 4,
                prepare: m => m.StageHandOffOnHostForTests = true).Result;
            DeepSeekGoldens.Result device;
            DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = true;
            try
            {
                device = RunRuntime("v41-span", BackendType.Cuda, _dir, LongDecode, yoco: false, layerSplit: 4,
                    inspect: m => census = $"device hand-offs {m.Census.DeviceHandOffs}, host {m.Census.HostHandOffs}, advances {m.DecodeAdvances}").Result;
            }
            finally { DeepSeek41RuntimeModel.StageExtraOnDeviceForTests.Value = null; }
            AssertSameOutputs(host, device, "4 direct-CUDA stages, the extra on the devices against through the host");
            output.WriteLine($"4 direct-CUDA stages: {host.Outputs.Count} outputs bit-equal ({census})");
        }
        finally { ModelBase.StageCutsForTests.Value = null; }
    }

    // ---------------------------------------------------------------- rewinds, YOCO, Engram placement

    /// <summary>A rewind within the compressors' reach (ratio-2 pairs, the Engram history) and the rows again leave the caches a
    /// fresh prefill of the same tokens in the same calls leaves, bit for bit (exact prefill).</summary>
    [Theory]
    [InlineData("v41-f32")]
    [InlineData("v41")]
    public void RewindWithinTheCompressorsReachEqualsAFreshPrefill(string fixture)
    {
        int[] t = DeepSeekGoldens.Tokens(310, 0x85EBCA6Bu);
        int[] extra = DeepSeekGoldens.Tokens(4, 0xC2B2AE35u);
        DeepSeekGoldens.Result Run(ModelBase model, bool rewind)
        {
            model.ResetKVCache();
            var outputs = new List<float[]>();
            model.Forward(t[..300]);
            if (rewind)
            {
                foreach (int e in extra) model.Forward(new[] { e });
                Assert.True(model.TryTruncateKVCache(300), "the rewind to 300 was refused");
            }
            outputs.Add((float[])model.Forward(t[300..302]).Clone());
            for (int i = 302; i < 310; i++) outputs.Add((float[])model.Forward(new[] { t[i] }).Clone());
            return new DeepSeekGoldens.Result(outputs);
        }
        var fresh = RunRuntime(fixture, BackendType.Cpu, _dir, m => Run(m, rewind: false), yoco: false).Result;
        var rewound = RunRuntime(fixture, BackendType.Cpu, _dir, m => Run(m, rewind: true), yoco: false).Result;
        double worst = Enumerable.Range(0, fresh.Outputs.Count).Max(i =>
        {
            var (l2, max) = MuseGlimmerGoldens.Distance(fresh.Outputs[i], rewound.Outputs[i]);
            return Math.Max(l2, max);
        });
        output.WriteLine($"{fixture}: rewind 304 -> 300, then 10 rows, vs a fresh prefill: worst {worst:E3}");
        Assert.True(worst == 0, $"{fixture}: the rewound cache answers {worst:E3} from a fresh one");
    }

    /// <summary>YOCO cuts the long prompt's steps from the replay layer on (the runtime's row replay ran), and a rewind whose
    /// next window reaches positions the replay layers skipped is refused (the caller prefills again), one within the kept tail
    /// is taken.</summary>
    [Fact]
    public void YocoCutsTheReplayLayersAndRefusesARewindIntoSkippedPositions()
    {
        int[] t = DeepSeekGoldens.Tokens(600, 0x2545F491u);
        int cuts = 0;
        RunRuntime("v41", BackendType.Cpu, _dir, model =>
        {
            model.ResetKVCache();
            model.Forward(t);                                   // replay start 460: positions [0, 460) skipped by layers 3..4
            Assert.False(model.TryTruncateKVCache(500), "a rewind whose window (372, 500) reaches the skipped positions was taken");
            Assert.True(model.TryTruncateKVCache(590), "a rewind within the replayed tail was refused");
            model.Forward(t[590..600]);
            return new DeepSeekGoldens.Result(new List<float[]>());
        }, yoco: true, inspect: m => cuts = m.ReplayCutSteps);
        output.WriteLine($"replay cuts: {cuts} steps");
        Assert.True(cuts > 0, "the 600-token prompt's steps were never cut");
    }

    /// <summary>The Engram rows gathered on the host (the placement of a table that does not fit the device) are the ones the
    /// graph gathers from the quantized table: the outputs are equal bit for bit.</summary>
    [Fact]
    public void HostGatheredEngramRowsEqualTheDeviceGatheredOnesOnTheManagedBackend() => CompareEngramPlacements(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCpu)]
    public void HostGatheredEngramRowsEqualTheDeviceGatheredOnesOnGgmlCpu() => CompareEngramPlacements(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void HostGatheredEngramRowsEqualTheDeviceGatheredOnesOnGgmlMetal() => CompareEngramPlacements(BackendType.GgmlMetal);

    /// <summary>On ggml_cuda to F32 rounding on the F32 fixture: ggml-cuda fuses ops by their order within each stretch between
    /// TensorSharp's own nodes (the V4.1 attention among them), and the host-gathered graph's order differs where the gather
    /// was. With GGML_CUDA_DISABLE_FUSION=1 the two placements answer bit for bit (VM1, 2026-12-03); with fusion the F32 fixture's
    /// prompt logits differ by 1.4e-7 (its decode steps not at all), which the Q8 fixture's activation rounding amplifies to
    /// 6e-3. A wrong row would move the F32 outputs by 1e-2.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void HostGatheredEngramRowsEqualTheDeviceGatheredOnesOnGgmlCuda() => CompareEngramPlacements(BackendType.GgmlCuda, "v41-f32/decode", 1e-6);

    private void CompareEngramPlacements(BackendType backend, string caseName = "v41/decode", double bound = 0)
    {
        var spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        var device = RunRuntime(spec.Fixture, backend, _dir, spec.Script, yoco: false, engramOnHost: false).Result;
        var host = RunRuntime(spec.Fixture, backend, _dir, spec.Script, yoco: false, engramOnHost: true).Result;
        for (int i = 0; i < device.Outputs.Count; i++)
        {
            double apart = MuseGlimmerGoldens.Distance(device.Outputs[i], host.Outputs[i]).RelL2;
            Assert.True(bound > 0 ? apart <= bound : MuseGlimmerGoldens.Sha(device.Outputs[i]) == MuseGlimmerGoldens.Sha(host.Outputs[i]),
                $"{backend} {caseName} output {i}: host-gathered Engram rows answer {apart:E3} apart" + (bound > 0 ? $" (bound {bound:E1})" : ""));
        }
        output.WriteLine($"{backend} {caseName}: {device.Outputs.Count} outputs " + (bound > 0 ? $"within {bound:E1}" : "bit-equal") +
            " with the Engram rows gathered on the host and on the device");
    }
}
