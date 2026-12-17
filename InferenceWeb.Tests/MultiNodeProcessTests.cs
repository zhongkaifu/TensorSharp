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
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Multi-node placements with every node in its own process over 127.0.0.1 (<see cref="MultiNodeHarness"/>: the driver, node 0,
/// in the test process; the other nodes <c>dotnet InferenceWeb.Tests.dll multinode-worker</c>), as nodes run: each its own native
/// state, the stage hand-offs and the control ops over TCP. On ggml-cpu (the GGML executor's graphs and its native state, which two
/// nodes cannot share in one process) and on the managed backend, the driver answers as one device of the same backend bit for
/// bit (DeepSeek V4.1's synthetic fixture).
/// </summary>
[Collection(DeepSeekRuntimeTensorParallelTests.Serial)]
public sealed class MultiNodeProcessTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-mn-proc-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private DeepSeekGoldens.Result OneDevice(DeepSeekGoldens.CaseSpec spec, MultiNodeHarness.Spec nodes, int[] forced)
    {
        using IDisposable flow = MultiNodeHarness.Settings(nodes);
        try
        {
            using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(nodes.Model, nodes.Backend);
            return forced != null ? DeepSeek4RuntimeGoldensTests.TeacherForcedGreedy(model, forced) : spec.Script(model);
        }
        finally { Reset(); }
    }

    private static void Reset()
    {
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null;
        StandardDecoderModel.ExactFloatProductsForTests.Value = false;
    }

    private void Compare(string caseName, MultiNodeHarness.Spec nodes)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        DeepSeekGoldens.Result one = OneDevice(spec, nodes, null);
        int[] forced = caseName.EndsWith("/greedy", StringComparison.Ordinal) ? one.Tokens : null;
        DeepSeekGoldens.Result placed;
        string log;
        try
        {
            placed = MultiNodeHarness.RunWithWorkerProcesses(nodes, _dir,
                driver => forced != null ? DeepSeek4RuntimeGoldensTests.TeacherForcedGreedy(driver, forced) : spec.Script(driver), out log);
        }
        finally { Reset(); }
        output.WriteLine(log);
        string label = $"{caseName}{(nodes.Yoco ? "@yoco" : "")} on {nodes.Backend}, {nodes.Mode} over {nodes.Peers.Length} processes " +
            $"(stages [{string.Join(",", nodes.Stages)}] x tp [{string.Join(",", nodes.Tp)}])";
        Assert.Equal(one.Outputs.Count, placed.Outputs.Count);
        for (int i = 0; i < one.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(placed.Outputs[i]),
                $"{label} output {i}: relL2 {MuseGlimmerGoldens.Distance(one.Outputs[i], placed.Outputs[i]).RelL2:E3} from one device");
        output.WriteLine($"{label}: {one.Outputs.Count} outputs bit-equal to one device");
    }

    private MultiNodeHarness.Spec LayerSplit(string caseName, BackendType backend, bool yoco, int nodes = 2)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        Directory.CreateDirectory(_dir);
        string path = DeepSeekGoldens.WriteFixture(spec.Fixture, _dir);
        var ones = new int[nodes];
        Array.Fill(ones, 1);
        return new MultiNodeHarness.Spec(path, backend, "ls", ones, (int[])ones.Clone(), MultiNodeHarness.LoopbackPeers(nodes),
            DeepSeekGoldens.CaseKvDtype, yoco);
    }

    // ---------------------------------------------------------------- ggml_cuda processes (S10b)

    /// <summary>
    /// A prompt over two ggml_cuda processes of one stage each pipelines over the nodes (S10b, D90: each process its own
    /// wavefronts, a 16-row chunk crossing to the next process as it leaves the first's stage; before, the prompt ran whole
    /// through one process and then the other) and answers as one device taking the same chunks one after another, bit for
    /// bit: the refill route (a prompt in one Forward call), then three greedy steps; with YOCO the node holding the replay
    /// layer cuts each chunk's rows.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public void APipelinedPromptOverProcessesIsOneDeviceChunkAfterChunkOnGgmlCuda(bool yoco)
    {
        int chunk = MultiNodeGraphPipelineTests.PipelinedChunk;
        MultiNodeHarness.Spec nodes = LayerSplit("v41/decode", BackendType.GgmlCuda, yoco) with { PromptChunk = chunk };
        int[] prompt = DeepSeekGoldens.Tokens(100, 0x7F4A7C15u);
        List<float[]> one;
        using (MultiNodeHarness.Settings(nodes))
        {
            try
            {
                using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(nodes.Model, nodes.Backend);
                ((StandardDecoderModel)model).PromptChunkTokensForTests = chunk;
                one = MultiNodeGraphPipelineTests.PipelinedPromptScript(model, prompt, slots: false, whole: false);
            }
            finally { Reset(); }
        }
        int wavefronts = -1;
        List<float[]> placed;
        string log;
        try
        {
            placed = MultiNodeHarness.RunWithWorkerProcesses(nodes, _dir, driver =>
            {
                List<float[]> rows = MultiNodeGraphPipelineTests.PipelinedPromptScript(driver, prompt, slots: false, whole: true);
                wavefronts = ((StandardDecoderModel)driver).PipelinedWavefronts;
                return rows;
            }, out log);
        }
        finally { Reset(); }
        output.WriteLine(log);
        // The driver's one stage runs a wavefront a chunk.
        Assert.Equal((prompt.Length - 1 + chunk - 1) / chunk, wavefronts);
        Assert.Equal(one.Count, placed.Count);
        for (int i = 0; i < one.Count; i++)
            Assert.True(one[i].AsSpan().SequenceEqual(placed[i]),
                $"v41{(yoco ? "@yoco" : "")} on ggml_cuda: logits {i} differ (max |d| {one[i].Zip(placed[i], (a, b) => Math.Abs(a - b)).Max():E2})");
        output.WriteLine($"v41{(yoco ? "@yoco" : "")} on ggml_cuda over 2 processes: a {prompt.Length}-token prompt in {wavefronts} wavefronts, " +
            $"{one.Count} logit rows bit-equal to one device's chunks one after another");
    }

    /// <summary>
    /// Each ggml_cuda process of a multi-node layer split uploads the routed experts of its own layers at load, read from the
    /// model files (S10b, D91): before any step every MoE layer the driver owns holds its stacks on the device, and it holds
    /// none of the other node's layers. Before, a node's experts were bound by the first step that read them, copied out of
    /// the mapping (GLM-5.3 Flash over two nodes of two A40s: 46-80 s of the warm-up's first step, 65 GB of mapped pages
    /// resident for the process's life).
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void EachProcessUploadsItsOwnLayersExpertsAtLoadOnGgmlCuda()
    {
        MultiNodeHarness.Spec nodes = LayerSplit("v41/decode", BackendType.GgmlCuda, yoco: false);
        int owned = 0, resident = 0, foreign = 0;
        string log;
        try
        {
            MultiNodeHarness.RunWithWorkerProcesses(nodes, _dir, driver =>
            {
                var family = (StandardDecoderModel)driver;
                LayerSplitPlan plan = family.LayerPlanForTests;
                for (int layer = 0; layer < driver.Config.NumLayers; layer++)
                {
                    (IntPtr Data, long Bytes)[] stacks = family.LayerExpertStacksForTests(layer);
                    if (!plan.Owns(layer))
                    {
                        if (stacks.Length > 0) foreign++;
                        continue;
                    }
                    if (stacks.Length == 0) continue;   // a dense layer
                    owned++;
                    if (stacks.All(s => GgmlBasicOps.HasResidentDeviceCopy(s.Data, s.Bytes))) resident++;
                }
                return 0;
            }, out log);
        }
        finally { Reset(); }
        output.WriteLine(log);
        output.WriteLine($"driver node: {owned} MoE layers of its own, {resident} with their experts resident at load; {foreign} of the other node's loaded");
        Assert.True(owned > 0, "the driver owns no MoE layer: the check would not show anything");
        Assert.Equal(owned, resident);
        Assert.Equal(0, foreign);
    }

    /// <summary>
    /// A request on a recycled slot over two ggml_cuda processes (GLM-5.3 Flash's runtime family, one stage a process) has its
    /// KDA states zeroed on each process's devices, as one process's layer split does (S10b, D94), and answers as the request
    /// on the fresh slot before it, bit for bit. Before, a node cleared its states on the host and rewrote every device copy for
    /// each new request: GLM-5.3 Flash over two nodes of two A40s, 24-60 ms of every request's slot on each node.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void ARecycledSlotsStatesAreZeroedOnEachProcesssDevicesOnGgmlCuda()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        var nodes = new MultiNodeHarness.Spec(path, BackendType.GgmlCuda, "ls", new[] { 1, 1 }, new[] { 1, 1 },
            MultiNodeHarness.LoopbackPeers(2), Glm5NextRuntimeGoldensTests.CacheDtype(BackendType.GgmlCuda), Yoco: false, Glm: true);
        int[] prompt = Enumerable.Range(0, 20).Select(i => 40 + i % 7).ToArray();
        int zeroed = -1, pooled = -1;
        List<float[]> first, second;
        string log;
        try
        {
            (first, second) = MultiNodeHarness.RunWithWorkerProcesses(nodes, _dir, driver =>
            {
                var family = (StandardDecoderModel)driver;
                var unified = (IUnifiedBatchModel)driver;
                List<float[]> Request(string id)
                {
                    unified.EnsureSequenceSlot(id, 64);
                    var logits = new float[1][];
                    Assert.True(unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, logits));
                    var trace = new List<float[]> { (float[])logits[0].Clone() };
                    int length = prompt.Length;
                    for (int t = 0; t < 4; t++)
                    {
                        int next = Array.IndexOf(logits[0], logits[0].Max());
                        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { new[] { next } }, new[] { length++ }, logits));
                        trace.Add((float[])logits[0].Clone());
                    }
                    family.OnSequenceReleased(id);
                    return trace;
                }
                List<float[]> a = Request("a");
                pooled = family.SlotPoolForTests.Pooled;
                List<float[]> b = Request("b");
                zeroed = family.DeviceStateZeroResets;
                return (a, b);
            }, out log);
        }
        finally { Reset(); }
        output.WriteLine(log);
        output.WriteLine($"g5n on ggml_cuda over 2 processes: {pooled} slot(s) pooled after the first request, {zeroed} reset(s) zeroed on the driver's devices");
        Assert.Equal(1, pooled);
        Assert.True(zeroed >= 1, "the recycled slot's states were not zeroed on the driver process's devices");
        Assert.Equal(first.Count, second.Count);
        for (int i = 0; i < first.Count; i++)
            Assert.True(first[i].AsSpan().SequenceEqual(second[i]), $"row {i} of the request on the recycled slot differs from the first request's");
    }

    /// <summary>A multi-node layer split of single-stage nodes, each node its own process, on ggml-cpu: the GGML executor's stage
    /// graphs with the stream, carry and stage extra crossing the processes.</summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v41-f32/decode", false)]
    [InlineData("v41/decode", false)]
    [InlineData("v41/greedy", false)]
    [InlineData("v41/decode", true)]
    public void LayerSplitProcessesMatchOneDeviceOnGgmlCpu(string caseName, bool yoco)
        => Compare(caseName, LayerSplit(caseName, BackendType.GgmlCpu, yoco));

    /// <summary>
    /// Multi-node tensor parallelism on the GGML executor (two processes of two ggml-cpu loopback ranks each, four global ranks
    /// over a 4-group fixture): every boundary's partial, summed over the node's ranks, goes through the cross-node sum
    /// (TSGgml_GraphRunRankedDistributed); DeepSeek's gathered layout makes every exchange one value and zeros, so the nodes
    /// answer as four loopback ranks in one process bit for bit.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false)]
    [InlineData(true)]
    public void TensorParallelProcessesMatchLoopbackRanksOnGgmlCpu(bool yoco)
    {
        const string caseName = "v41/decode";
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        Directory.CreateDirectory(_dir);
        string path = Dsv41PrefillSplitFixture.Write(_dir, DeepSeekGoldens.V41OutputGain, quantized: true, outputGroups: 4);
        var nodes = new MultiNodeHarness.Spec(path, BackendType.GgmlCpu, "tp", new[] { 1, 1 }, new[] { 2, 2 },
            MultiNodeHarness.LoopbackPeers(2), DeepSeekGoldens.CaseKvDtype, Yoco: yoco);
        DeepSeekGoldens.Result local;
        using (MultiNodeHarness.Settings(nodes))
        {
            try
            {
                using var group = new TensorSharp.GGML.GgmlTensorParallelGroup(
                    TensorSharp.GGML.GgmlContext.CreateLoopback(TensorSharp.GGML.GgmlBackendType.Cpu, 4));
                using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.GgmlCpu, 4, group);
                Assert.True(((StandardDecoderModel)model).RunsRankGraphs, "the loopback ranks do not run per-rank graphs");
                local = spec.Script(model);
            }
            finally { Reset(); }
        }
        DeepSeekGoldens.Result placed;
        string log;
        try
        {
            placed = MultiNodeHarness.RunWithWorkerProcesses(nodes, _dir, driver =>
            {
                Assert.True(((StandardDecoderModel)driver).RunsRankGraphs, "the driver's ranks do not run per-rank graphs");
                return spec.Script(driver);
            }, out log);
        }
        finally { Reset(); }
        output.WriteLine(log);
        Assert.Equal(local.Outputs.Count, placed.Outputs.Count);
        for (int i = 0; i < local.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(local.Outputs[i]) == MuseGlimmerGoldens.Sha(placed.Outputs[i]),
                $"{caseName}{(yoco ? "@yoco" : "")} output {i}: relL2 {MuseGlimmerGoldens.Distance(local.Outputs[i], placed.Outputs[i]).RelL2:E3} from 4 loopback ranks");
        output.WriteLine($"{caseName}{(yoco ? "@yoco" : "")} on ggml_cpu, 2 processes x 2 loopback ranks: {local.Outputs.Count} outputs bit-equal to 4 loopback ranks in one process");
    }

    /// <summary>
    /// Serving over two ggml-cpu processes (the engine on the driver, the slot API mirrored to the worker process): three
    /// conversations at once, then their follow-up turns from the prefix cache, token for token one device's engine, with the
    /// same reuse.
    /// </summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void ServingOverProcessesMatchesOneDeviceOnGgmlCpu()
    {
        MultiNodeHarness.Spec nodes = LayerSplit("v41/decode", BackendType.GgmlCpu, yoco: false);
        MultiNodeGraphPipelineTests.Served one, placed;
        using (MultiNodeHarness.Settings(nodes))
        {
            try
            {
                using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(nodes.Model, nodes.Backend);
                one = MultiNodeGraphPipelineTests.ServeConversations(model);
            }
            finally { Reset(); }
        }
        string log;
        try { placed = MultiNodeHarness.RunWithWorkerProcesses(nodes, _dir, MultiNodeGraphPipelineTests.ServeConversations, out log); }
        finally { Reset(); }
        output.WriteLine(log);
        MultiNodeGraphPipelineTests.AssertSameService(output, "v41 serving over 2 ggml-cpu processes", one, placed, reuses: true);
    }

    /// <summary>The worker processes of the factories below (a driver's dispose ends them; a failed run kills them).</summary>
    private readonly List<System.Diagnostics.Process> _workers = new();
    private readonly System.Text.StringBuilder _workerLog = new();

    /// <summary>
    /// DSpark over two ggml-cpu processes (the drafter on the driver, which runs the last stage): the CLI's speculative greedy
    /// (the block drafter) and the served batched verify (alone and three requests at once) equal plain greedy, by ggml-cpu's
    /// V4.1 near-tie allowance as on one process (DeepSeekRuntimeDsparkTests.LosslessTie).
    /// </summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public async Task DsparkOverProcessesIsPlainGreedyOnGgmlCpu()
    {
        const string fixture = "v41-dflash";
        Directory.CreateDirectory(_dir);
        string path = DeepSeekGoldens.WriteFixture(fixture, Path.Combine(_dir, fixture));
        string draft = DeepSeekGoldens.WriteDrafter(Path.Combine(_dir, DeepSeekGoldens.DflashDrafter), DeepSeekGoldens.DflashDrafter);
        var nodes = new MultiNodeHarness.Spec(path, BackendType.GgmlCpu, "ls", new[] { 1, 1 }, new[] { 1, 1 }, MultiNodeHarness.LoopbackPeers(2),
            DeepSeekGoldens.CaseKvDtype, Yoco: false, Draft: draft);
        ModelBase Start() => MultiNodeHarness.StartProcessNodes(nodes with { Peers = MultiNodeHarness.LoopbackPeers(2) }, _dir, _workers, _workerLog);
        const double tie = 5e-2;
        string label = $"{fixture}+{DeepSeekGoldens.DflashDrafter} over 2 ggml-cpu processes";
        try
        {
            using (MultiNodeHarness.Settings(nodes))
            {
                SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(Start, label, maxNew: 24, tieTolerance: tie,
                    reference: () => DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.GgmlCpu),
                    prompt: MultiNodeGraphPipelineTests.DsparkPrompts[0]);
                MultiNodeHarness.EndWorkerProcesses(_workers);
                var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
                {
                    Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.Block, MaxDraftTokens = 3, MinDraftProb = 0,
                };
                await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(Start, options, label, prompts: MultiNodeGraphPipelineTests.DsparkPrompts,
                    nearTie: tie);
                MultiNodeHarness.EndWorkerProcesses(_workers);
            }
        }
        catch
        {
            lock (_workerLog) output.WriteLine(_workerLog.ToString());
            throw;
        }
        finally
        {
            Reset();
            MultiNodeHarness.KillWorkerProcesses(_workers);
        }
        output.WriteLine($"{label}: speculative greedy (the CLI's and the served batched verify) equals plain greedy");
    }

    /// <summary>The same on the managed backend, each node its own process.</summary>
    [Theory]
    [InlineData("v41/decode", true)]
    [InlineData("v41/greedy", false)]
    public void LayerSplitProcessesMatchOneDeviceOnTheManagedBackend(string caseName, bool yoco)
        => Compare(caseName, LayerSplit(caseName, BackendType.Cpu, yoco));
}
