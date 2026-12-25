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
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A layer split's stage boundary on the devices (StandardDecoderModel.HandOffStageAll: a stage's rows, and Gemma 4's per-layer
/// carry beside them, kept on the stage's device and copied to the next stage's, IGraphStageHandoff) against the same
/// placement passing them through the host as before: the same logits bit for bit, for a prompt one chunk after another and
/// pipelined, the slot route, and decode steps after them (recorded and replayed on direct CUDA). The census says which path
/// each boundary took.
/// </summary>
public sealed class StageHandOffTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-stage-handoff-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;
    private readonly KvCacheDtype _restoreDtype = KvCacheDtypeConfig.Current;
    private readonly bool _restoreExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public StageHandOffTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
    }

    public void Dispose()
    {
        CudaStageLink.StagedForTests = false;
        KvCacheDtypeConfig.RestoreForTests(_restoreDtype, _restoreExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    private string Fixture(string family) => family switch
    {
        "mistral3" => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 6 }.Write(Path.Combine(_dir, "mistral3.gguf")),
        "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "qwen35.gguf")),
        "gemma4" => new Gemma4DenseSyntheticModelBuilder().Write(Path.Combine(_dir, "gemma4.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    private static ModelBase Open(string family, string path, BackendType backend, int stages) => family switch
    {
        "mistral3" => new Mistral3Model(path, backend, 1, null, stages),
        "qwen35" => new Qwen35RuntimeModel(path, backend, 1, null, stages),
        "gemma4" => new Gemma4RuntimeModel(path, backend, 1, null, stages),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    public static TheoryData<string, int, bool> CpuCases => new()
    {
        { "mistral3", 2, false }, { "mistral3", 2, true }, { "mistral3", 3, false }, { "mistral3", 3, true },
        { "qwen35", 2, false }, { "qwen35", 2, true }, { "gemma4", 2, false }, { "gemma4", 2, true },
    };

    /// <summary>On the CPU over simulated host devices (the managed executor hands rows between host memories with one copy):
    /// each boundary on the devices, bit for bit the host's.</summary>
    [Theory]
    [MemberData(nameof(CpuCases))]
    public void HandingStageRowsOverOnTheDevicesIsTheHostsHandOffBitForBit(string family, int stages, bool pipelined)
        => Compare(family, stages, pipelined, BackendType.Cpu);

    public static TheoryData<string, bool> CudaCases => new()
    {
        { "mistral3", false }, { "mistral3", true }, { "qwen35", false }, { "qwen35", true }, { "gemma4", false }, { "gemma4", true },
    };

    /// <summary>On two direct-CUDA GPUs: the rows go peer to peer where the pair passes the peer self-test, else through the
    /// link's page-locked buffer, ordered on the devices; the decode steps after the prompt record and replay per stage.</summary>
    [MultiCudaTheory(2)]
    [MemberData(nameof(CudaCases))]
    public void HandingStageRowsOverOnTwoCudaGpusIsTheHostsHandOffBitForBit(string family, bool pipelined)
        => Compare(family, 2, pipelined, BackendType.Cuda);

    /// <summary>On two GPUs through ggml_cuda: each stage's kept rows go to the next stage's device as a copy ordered on the two
    /// devices' streams (TSGgml_GraphHandOff), which the next graph copies into its input; a stage that hands the host nothing
    /// else returns with its work queued.</summary>
    /// <remarks>
    /// Every pair goes through the page-locked buffer (ggml_cuda's links never enable peer access); decode steps replay their
    /// captured graphs natively (no recordings).</remarks>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [MemberData(nameof(CudaCases))]
    public void HandingStageRowsOverOnTwoGgmlCudaGpusIsTheHostsHandOffBitForBit(string family, bool pipelined)
        => Compare(family, 2, pipelined, BackendType.GgmlCuda);

    /// <summary>The same over three ggml_cuda stages (two boundaries; Gemma 4's carry crossing both).</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 3)]
    [MemberData(nameof(CudaCases))]
    public void HandingStageRowsOverOnThreeGgmlCudaGpusIsTheHostsHandOffBitForBit(string family, bool pipelined)
        => Compare(family, 3, pipelined, BackendType.GgmlCuda);

    /// <summary>ggml_cuda's links keep a bounded page-locked buffer: a hand-off wider than it crosses in slices through the
    /// buffer's two halves, ordered on the devices' streams. Here the bound is 1 KiB, so a prompt step's rows (mistral3's 16-row
    /// steps are 4 KiB) cross in slices and its decode rows (256 B) whole: bit for bit the host's hand-off, and no link holds more
    /// than the bound (at the default 64 MiB, GLM-5.3 Flash's links held 3 x 256 MiB after a 2,048-row step).</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [MemberData(nameof(CudaCases))]
    public void HandingStageRowsInSlicesThroughABoundedStagingBufferIsTheHostsHandOffBitForBit(string family, bool pipelined)
    {
        const long bound = 1024;
        long before = GgmlBasicOps.StageStagingCapForTests(bound);
        Assert.True(before > 0, "no ggml_cuda stage links in this build");
        try
        {
            long slicedBefore = GgmlBasicOps.StageStagingCensusForTests()!.Value.Sliced;
            Compare(family, 2, pipelined, BackendType.GgmlCuda);
            var census = GgmlBasicOps.StageStagingCensusForTests()!.Value;
            _output.WriteLine($"staging: {census.Held} B held, at most {census.Most} B a link, {census.Sliced - slicedBefore} hand-offs in slices");
            Assert.True(census.Most <= bound, $"a link holds {census.Most} B of page-locked memory against the {bound} B bound");
            Assert.True(census.Sliced > slicedBefore, "no hand-off crossed in slices");
        }
        finally
        {
            GgmlBasicOps.StageStagingCapForTests(0);
        }
    }

    /// <summary>On two and three ggml_vulkan GPUs: each stage's kept rows are read once into reused native host memory
    /// (TSGgml_GraphHandOff) that the next stage's graph uploads as its input, not through managed arrays.</summary>
    [GgmlTheory(BackendType.GgmlVulkan, Devices = 2)]
    [MemberData(nameof(CudaCases))]
    public void HandingStageRowsOverOnTwoGgmlVulkanGpusIsTheHostsHandOffBitForBit(string family, bool pipelined)
        => Compare(family, 2, pipelined, BackendType.GgmlVulkan);

    [GgmlTheory(BackendType.GgmlVulkan, Devices = 3)]
    [MemberData(nameof(CudaCases))]
    public void HandingStageRowsOverOnThreeGgmlVulkanGpusIsTheHostsHandOffBitForBit(string family, bool pipelined)
        => Compare(family, 3, pipelined, BackendType.GgmlVulkan);

    /// <summary>The same through the page-locked buffer on a pair that copies peer to peer (forced; elsewhere it is the path).</summary>
    [MultiCudaTheory(2)]
    [InlineData("mistral3", true)]
    [InlineData("gemma4", false)]
    public void HandingStageRowsThroughTheStagingBufferIsTheHostsHandOffBitForBit(string family, bool pipelined)
    {
        CudaStageLink.StagedForTests = true;
        Compare(family, 2, pipelined, BackendType.Cuda, staged: true);
    }

    public static TheoryData<string, int> FreeCases => new() { { "mistral3", 3 }, { "qwen35", 2 }, { "gemma4", 2 } };

    /// <summary>A staged prompt step frees its one-shot stage graphs once its last stage ran, not each right after its own run
    /// (on ggml_cuda a graph's free waits for the device, so the host waited for each stage's device work before it traced the
    /// next stage; D95): none freed before the last stage where the old order freed every earlier stage's, and the prompt's and
    /// the decode steps' logits the same bit for bit.</summary>
    [Theory]
    [MemberData(nameof(FreeCases))]
    public void AStagedPromptStepFreesItsStageGraphsAfterItsLastStageBitForBit(string family, int stages)
        => CompareFrees(family, stages, BackendType.Cpu);

    /// <summary>The same on two ggml_cuda GPUs, where a stage that keeps its rows on its device returns with its work queued.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [MemberData(nameof(FreeCases))]
    public void AStagedPromptStepFreesItsStageGraphsAfterItsLastStageOnTwoGgmlCudaGpusBitForBit(string family, int stages)
        => CompareFrees(family, Math.Min(stages, 2), BackendType.GgmlCuda);

    /// <summary>The same over three ggml_cuda stages.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 3)]
    [MemberData(nameof(FreeCases))]
    public void AStagedPromptStepFreesItsStageGraphsAfterItsLastStageOnThreeGgmlCudaGpusBitForBit(string family, int stages)
    {
        _ = stages;
        CompareFrees(family, 3, BackendType.GgmlCuda);
    }

    private void CompareFrees(string family, int stages, BackendType backend)
    {
        string path = Fixture(family);
        var rng = new Random(37);
        int[] prompt = Enumerable.Range(0, 40).Select(_ => rng.Next(10, 250)).ToArray();
        (List<float[]> atOnce, int freedAtOnce) = RunWholePrompt(family, path, stages, prompt, backend, freeAtOnce: true);
        (List<float[]> atEnd, int freedAtEnd) = RunWholePrompt(family, path, stages, prompt, backend, freeAtOnce: false);
        Assert.Equal(stages - 1, freedAtOnce);
        Assert.Equal(0, freedAtEnd);
        Assert.Equal(atOnce.Count, atEnd.Count);
        for (int i = 0; i < atOnce.Count; i++)
            Assert.True(atOnce[i].AsSpan().SequenceEqual(atEnd[i]), $"{family} over {stages} stages on {backend}: logits {i} differ (max |d| " +
                $"{atOnce[i].Zip(atEnd[i], (a, b) => Math.Abs(a - b)).Max():E2})");
        _output.WriteLine($"{family} over {stages} stages on {backend}: {atOnce.Count} logit rows bit for bit; stage graphs freed before the " +
            $"last stage: {freedAtOnce} (at once) -> {freedAtEnd}");
    }

    /// <summary>A request's 40-token prompt as one staged step (no pipelining), then four greedy decode steps: their logits, and
    /// how many one-shot stage graphs the prompt step freed before its last stage ran.</summary>
    private static (List<float[]> Logits, int FreedEarly) RunWholePrompt(string family, string path, int stages, int[] prompt,
        BackendType backend, bool freeAtOnce)
    {
        using ModelBase model = Open(family, path, backend, stages);
        var sdm = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        Assert.Equal(stages, sdm.Mesh.Stages);
        sdm.FreeStageGraphsAtOnceForTests = freeAtOnce;
        sdm.PromptChunkTokensForTests = 64;
        sdm.PipelinedPromptDisabledForTests = true;
        string[] ids = { "r" };
        sdm.EnsureSequenceSlot("r", 128);
        var logits = new float[1][];
        Assert.True(sdm.TryForwardUnified(ids, new[] { prompt }, new[] { 0 }, logits));
        int freed = sdm.StageGraphsFreedBeforeLastStageForTests;
        var rows = new List<float[]> { (float[])logits[0].Clone() };
        for (int i = 0; i < 4; i++)
        {
            float[] row = rows[^1];
            int next = Array.IndexOf(row, row.Max());
            Assert.True(sdm.TryForwardUnified(ids, new[] { new[] { next } }, new[] { prompt.Length + i }, logits));
            rows.Add((float[])logits[0].Clone());
        }
        return (rows, freed);
    }

    private void Compare(string family, int stages, bool pipelined, BackendType backend, bool staged = false)
    {
        string path = Fixture(family);
        var rng = new Random(31);
        int[] prompt = Enumerable.Range(0, 70).Select(_ => rng.Next(10, 250)).ToArray();
        int probesAtHandOff = CudaStageLink.ProbesAtHandOff;
        Run host = RunSlot(family, path, stages, prompt, pipelined, backend, onHost: true);
        Run device = RunSlot(family, path, stages, prompt, pipelined, backend, onHost: false);
        // Direct CUDA's boundaries took their peer self-test at the mesh's setup, every device idle: none at a first hand-off,
        // where it toggled peer access under the first stage's work in flight (a process's first such run had parted by 1.06).
        if (backend == BackendType.Cuda) Assert.Equal(probesAtHandOff, CudaStageLink.ProbesAtHandOff);
        Assert.Equal(host.Logits.Count, device.Logits.Count);
        for (int i = 0; i < host.Logits.Count; i++)
            Assert.True(host.Logits[i].AsSpan().SequenceEqual(device.Logits[i]),
                $"{family} over {stages} stages on {backend}: logits {i} differ (max |d| " +
                $"{host.Logits[i].Zip(device.Logits[i], (a, b) => Math.Abs(a - b)).Max():E2})");

        StandardDecoderModel.StepCensus h = host.Census, d = device.Census;
        // Every boundary of the host run went through managed arrays, every one of the device run stayed on the devices: the
        // rows, and with a carry (Gemma 4) the carry beside them.
        Assert.Equal(0, h.DeviceHandOffs);
        Assert.True(h.HostHandOffs > 0, "the host run crossed no boundary");
        Assert.Equal(0, d.HostHandOffs);
        Assert.Equal(h.HostHandOffs, d.DeviceHandOffs);
        Assert.Equal(h.HostHandOffBytes, d.SameDeviceHandOffBytes + d.PeerHandOffBytes + d.StagedHandOffBytes);
        // The rows handed over on the devices are not read back.
        Assert.True(d.OutputBytes < h.OutputBytes, $"device run read back {d.OutputBytes} bytes, host run {h.OutputBytes}");
        if (backend == BackendType.Cpu)
            Assert.Equal(h.HostHandOffBytes, d.SameDeviceHandOffBytes);
        else
        {
            // On one GPU that GGML_CUDA_DEVICES splits into the stages' devices every boundary stays within that GPU, a device
            // copy; ggml-cuda deals its devices out over the GPUs in turn, so on two or more no neighbouring stages share one.
            bool oneGpu = backend == BackendType.GgmlCuda && TestGates.CudaDeviceCount == 1;
            Assert.Equal(oneGpu ? h.HostHandOffBytes : 0, d.SameDeviceHandOffBytes);
            if (staged || backend == BackendType.GgmlVulkan) Assert.Equal(h.HostHandOffBytes, d.StagedHandOffBytes);
            // Decode steps record per stage and replay as they did: the replays' rows went over on the devices too (the
            // mistral3 fixture's 16-value heads take no recorded attention, so its steps run as their plans). (ggml_cuda's
            // decode steps replay their captured graphs natively: no recordings.)
            Assert.Equal(host.RecordedReplays, device.RecordedReplays);
            if (family != "mistral3" && backend == BackendType.Cuda) Assert.True(device.RecordedReplays > 0, "no stage's decode step replayed a recording");
        }
        // Nothing ran on the host that the placement did not ask for.
        Assert.False(d.Paths.AnyFallback, d.Paths.LastFallback);
        // On GGML the rows a stage keeps on its device have no host array (D97); through the host every stage's rows have one.
        if (backend is BackendType.GgmlCuda or BackendType.GgmlVulkan)
        {
            Assert.Equal(0, host.SkippedOutputFloats);
            Assert.True(device.SkippedOutputFloats > 0, "every stage's kept rows still had a host array");
        }
        _output.WriteLine($"{family} over {stages} stages on {backend}{(pipelined ? " (pipelined prompt)" : "")}: {host.Logits.Count} logit rows " +
            $"bit for bit; host {h.HostHandOffs} boundaries {h.HostHandOffBytes} B; device {d.DeviceHandOffs} (same {d.SameDeviceHandOffBytes} B, " +
            $"peer {d.PeerHandOffBytes} B, staged {d.StagedHandOffBytes} B); output reads {h.OutputBytes} -> {d.OutputBytes} B; " +
            $"recorded replays {device.RecordedReplays}; kept rows without a host array {host.SkippedOutputFloats} -> {device.SkippedOutputFloats} floats");
    }

    private sealed record Run(List<float[]> Logits, StandardDecoderModel.StepCensus Census, int RecordedReplays, long SkippedOutputFloats);

    /// <summary>A request's slot: its prompt as one step (pipelined over the stages) or as 16-row steps and its last row,
    /// then six greedy decode steps.</summary>
    private static Run RunSlot(string family, string path, int stages, int[] prompt, bool pipelined, BackendType backend, bool onHost)
    {
        using ModelBase model = Open(family, path, backend, stages);
        var sdm = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        Assert.Equal(stages, sdm.Mesh.Stages);
        sdm.StageHandOffOnHostForTests = onHost;
        // (GGML's executor is the process's: its count runs on over every model and test before this one.)
        long skippedBefore = sdm.HostOutputFloatsSkippedForTests;
        sdm.PromptChunkTokensForTests = 16;
        sdm.PipelinedPromptForTests = pipelined && backend == BackendType.Cpu;
        sdm.PipelinedPromptDisabledForTests = !pipelined;
        const string id = "r";
        string[] ids = { id };
        sdm.EnsureSequenceSlot(id, 128);
        var logits = new float[1][];
        if (pipelined)
        {
            Assert.True(sdm.TryForwardUnified(ids, new[] { prompt }, new[] { 0 }, logits));
            Assert.Equal(1, sdm.PipelinedSlotPrompts);
        }
        else
        {
            int last = prompt.Length - 1;
            for (int from = 0; from < last; from += 16)
                Assert.True(sdm.TryForwardUnified(ids, new[] { prompt[from..Math.Min(last, from + 16)] }, new[] { from }, logits));
            Assert.True(sdm.TryForwardUnified(ids, new[] { new[] { prompt[last] } }, new[] { last }, logits));
        }
        var rows = new List<float[]> { (float[])logits[0].Clone() };
        for (int i = 0; i < 6; i++)
        {
            float[] row = rows[^1];
            int next = Array.IndexOf(row, row.Max());
            Assert.True(sdm.TryForwardUnified(ids, new[] { new[] { next } }, new[] { prompt.Length + i }, logits));
            rows.Add((float[])logits[0].Clone());
        }
        return new Run(rows, sdm.Census.Clone(), sdm.RecordedDecodeReplays, sdm.HostOutputFloatsSkippedForTests - skippedBefore);
    }
}
