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
using System.Net;
using System.Net.Sockets;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Distributed;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Multi-node placements as whole-forward graphs on the unified runtime (docs/design/deepseek-unified.md §3.12, D12) on the
/// managed backend: each node a model of its own over a TCP loopback group, every node in this process on its own task (as
/// LayerSplitPipelineTests runs the per-op protocol), each node's devices simulated. The driver (node 0) answers as one device
/// bit for bit:
/// <list type="bullet">
/// <item>the multi-node layer split (<see cref="DistributedLayerSplitGroup"/>, StandardDecoderModel.NodePipeline.cs): the nodes
/// hand each other the residual stream, the family's stage carry and its stage extra (DeepSeek V4.1: the hyper-connection
/// stream, delayed gates and crossing index groups' queries in the carry, KV-source rows for the later stages' mirrors in the
/// extra; YOCO cut on the node that holds the replay layer);</item>
/// <item>multi-node tensor parallelism (<see cref="DistributedTensorParallelGroup"/>): each node's ranks run their shards of the
/// global degree as per-rank graphs, each all-reduce summed over the node's ranks and then over the nodes. DeepSeek's gathered
/// layout makes every exchange one value and zeros, so the hierarchical sum is exact.</item>
/// </list>
/// </summary>
public sealed class MultiNodeGraphPipelineTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-mn-graph-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static readonly TimeSpan LoadDeadline = TimeSpan.FromSeconds(120), RunDeadline = TimeSpan.FromSeconds(600);

    /// <summary>The case's fixture with <paramref name="groups"/> output groups (4 global ranks need a group a head).</summary>
    private string Fixture(DeepSeekGoldens.CaseSpec spec, int groups)
    {
        Directory.CreateDirectory(_dir);
        if (groups == 2) return DeepSeekGoldens.WriteFixture(spec.Fixture, _dir);
        return Dsv41PrefillSplitFixture.Write(_dir, DeepSeekGoldens.V41OutputGain, quantized: !spec.Fixture.EndsWith("-f32", StringComparison.Ordinal),
            outputGroups: groups);
    }

    /// <summary>The flow's settings every node and the reference take: the case's KV dtype, YOCO and the Engram placement.</summary>
    private static IDisposable Settings(bool yoco, bool? engramOnHost)
    {
        IDisposable flow = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = yoco ? null : 0;
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = engramOnHost;
        return flow;
    }

    /// <summary>One device's run of <paramref name="caseName"/> (the managed backend); with <paramref name="ranks"/> &gt; 1, that
    /// many tensor-parallel ranks in this one process (simulated devices).</summary>
    private DeepSeekGoldens.Result OneDevice(string caseName, bool yoco, int[] forced, int groups = 2, int ranks = 1)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        string path = Fixture(spec, groups);
        using var _ = Settings(yoco, null);
        try
        {
            using ModelBase model = ranks > 1
                ? DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu, ranks, new SimulatedDeviceGroup(ranks))
                : DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu);
            if (ranks > 1) Assert.True(((StandardDecoderModel)model).RunsRankGraphs, "the local ranks do not run per-rank graphs");
            return forced != null ? DeepSeek4RuntimeGoldensTests.TeacherForcedGreedy(model, forced) : spec.Script(model);
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null;
        }
    }

    /// <summary>
    /// <paramref name="caseName"/>'s script on the driver of <paramref name="nodes"/> nodes in this process, node n's model made
    /// by <paramref name="create"/> over the group <paramref name="group"/> makes for it (n, the nodes' endpoints).
    /// </summary>
    private DeepSeekGoldens.Result RunNodes(string caseName, int nodes, Func<int, IPEndPoint[], ITensorParallelGroup> group,
        Func<string, ITensorParallelGroup, ModelBase> create, bool yoco, int[] forced, int groups = 2, bool? engramOnHost = null,
        Action<StandardDecoderModel[]> inspect = null)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        return RunNodes(Fixture(spec, groups), nodes, group, create, () => Settings(yoco, engramOnHost),
            driver => forced != null ? DeepSeek4RuntimeGoldensTests.TeacherForcedGreedy(driver, forced) : spec.Script(driver), inspect);
    }

    /// <summary>
    /// <paramref name="script"/> on the driver of <paramref name="nodes"/> nodes in this process, each a model of the checkpoint at
    /// <paramref name="path"/> made by <paramref name="create"/> over the group <paramref name="group"/> makes for it (n, the
    /// nodes' endpoints), every node's flow under <paramref name="settings"/>.
    /// </summary>
    internal T RunNodes<T>(string path, int nodes, Func<int, IPEndPoint[], ITensorParallelGroup> group,
        Func<string, ITensorParallelGroup, ModelBase> create, Func<IDisposable> settings, Func<ModelBase, T> script,
        Action<StandardDecoderModel[]> inspect = null)
    {
        IPEndPoint[] endpoints = Endpoints(nodes);
        ModelBase[] models = Task.WhenAll(Enumerable.Range(0, nodes).Select(node => Task.Run(() =>
        {
            ITensorParallelGroup g = group(node, endpoints);
            try
            {
                using var flow = settings();
                return create(path, g);
            }
            catch { g.Dispose(); throw; }
        }))).WaitAsync(LoadDeadline).GetAwaiter().GetResult();
        Task[] workers = Array.Empty<Task>();
        try
        {
            foreach (var m in models)
            {
                var family = (StandardDecoderModel)m;
                output.WriteLine(family.LayerPlanForTests is { } plan
                    ? $"node layers [{plan.FirstLayer}, {plan.EndLayer}) over {family.Mesh.Stages} stage(s) of {family.Mesh.TensorParallel}; " +
                      $"graphs: {family.GraphRefusalForTests ?? "yes"}"
                    : $"node of {family.Mesh.TensorParallel} rank(s), rank graphs {family.RunsRankGraphs}; graphs: {family.GraphRefusalForTests ?? "yes"}");
                Assert.Null(family.GraphRefusalForTests);
            }
            workers = models.Skip(1).Select(m => Task.Run(() =>
            {
                using var flow = settings();
                m.RunDistributedWorkerLoop();
            })).ToArray();
            ModelBase driver = models[0];
            driver.BeginDistributedDriver();
            T result = Task.Run(() =>
            {
                using var flow = settings();
                return script(driver);
            }).WaitAsync(RunDeadline).GetAwaiter().GetResult();
            inspect?.Invoke(models.Cast<StandardDecoderModel>().ToArray());
            foreach (var m in models) Assert.True(((StandardDecoderModel)m).Census.Runs > 0, "a node ran no graph");
            return result;
        }
        finally
        {
            // The driver's dispose releases the workers (the shutdown control), then they end their loops.
            models[0].Dispose();
            try { Task.WhenAll(workers).Wait(TimeSpan.FromSeconds(30)); } catch (AggregateException) { }
            foreach (var m in models.Skip(1)) m.Dispose();
        }
    }

    /// <summary>A multi-node layer split: one node per entry of <paramref name="shapes"/> ("stages x tp" each, e.g. "2x1,1x1";
    /// node 0, the driver, runs the last stage).</summary>
    private DeepSeekGoldens.Result LayerSplitNodes(string caseName, string shapes, bool yoco, int[] forced, Action<StandardDecoderModel[]> inspect = null)
    {
        int[][] nodeShapes = shapes.Split(',').Select(s => s.Split('x').Select(int.Parse).ToArray()).ToArray();
        return RunNodes(caseName, nodeShapes.Length,
            (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(nodeShapes[node][0] * nodeShapes[node][1]), node,
                endpoints, nodeShapes[node][1], 0),
            (path, group) => DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu, 1, group), yoco, forced, inspect: inspect);
    }

    /// <summary>Multi-node tensor parallelism: <paramref name="nodes"/> nodes of <paramref name="ranks"/> ranks each.</summary>
    private DeepSeekGoldens.Result TensorParallelNodes(string caseName, int nodes, int ranks, bool yoco, int[] forced, int groups,
        bool? engramOnHost = null, Action<StandardDecoderModel[]> inspect = null)
        => RunNodes(caseName, nodes, (node, endpoints) => new DistributedTensorParallelGroup(new SimulatedDeviceGroup(ranks), node, endpoints),
            (path, group) => DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu, ranks, group), yoco, forced, groups, engramOnHost, inspect);

    private void AssertBitEqual(string label, DeepSeekGoldens.Result one, DeepSeekGoldens.Result nodes, string reference = "one device")
    {
        Assert.Equal(one.Outputs.Count, nodes.Outputs.Count);
        for (int i = 0; i < one.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(nodes.Outputs[i]),
                $"{label} output {i}: relL2 {MuseGlimmerGoldens.Distance(one.Outputs[i], nodes.Outputs[i]).RelL2:E3} from {reference}");
        output.WriteLine($"{label}: {one.Outputs.Count} outputs bit-equal to {reference}");
    }

    // ---------------------------------------------------------------- the multi-node layer split

    /// <summary>
    /// Two to four nodes of single-device and two-stage nodes answer as one device bit for bit: the stream, the carry (delayed
    /// gate, crossing index group's queries) and the stage extra (KV-source rows for the mirrors) cross the nodes as they cross
    /// local stages; with YOCO, the node holding the replay layer cuts the rows and the later nodes run the kept rows.
    /// </summary>
    [Theory]
    [InlineData("v41-f32/decode", "1x1,1x1", false)]
    [InlineData("v41/decode", "1x1,1x1", false)]
    [InlineData("v41/decode", "2x1,1x1", false)]
    [InlineData("v41/decode", "1x1,1x1,1x1", false)]
    [InlineData("v41/decode", "1x1,1x1,1x1,1x1", true)]
    [InlineData("v41/decode", "2x1,2x1", true)]
    [InlineData("v41/greedy", "1x1,1x1", false)]
    [InlineData("v41/sparse", "1x1,1x1", false)]
    [InlineData("v41/sparse", "1x1,1x1", true)]
    [InlineData("v41/steps-uneven", "1x1,1x1", true)]
    // The hybrid: every node's stages are tensor-parallel groups running per-rank graphs.
    [InlineData("v41-f32/decode", "1x2,1x2", false)]
    [InlineData("v41/decode", "2x2,1x2", false)]
    [InlineData("v41/greedy", "1x2,1x2", false)]
    [InlineData("v41/sparse", "1x2,1x2", true)]
    public void LayerSplitNodesMatchOneDeviceOnTheManagedBackend(string caseName, string shapes, bool yoco)
    {
        bool hybrid = shapes.Split(',').Any(s => s.EndsWith("x2", StringComparison.Ordinal));
        DeepSeekGoldens.Result one = OneDevice(caseName, yoco, null);
        int[] forced = caseName.EndsWith("/greedy", StringComparison.Ordinal) ? one.Tokens : null;
        long handOffs = 0;
        int cuts = 0;
        DeepSeekGoldens.Result nodes = LayerSplitNodes(caseName, shapes, yoco, forced, models =>
        {
            handOffs = models.Sum(m => m.Census.NodeHandOffs);
            cuts = models.Sum(m => m.ReplayCutSteps);
            if (hybrid) Assert.All(models, m => Assert.True(m.RunsRankGraphs, "a hybrid node's stages do not run per-rank graphs"));
        });
        Assert.True(handOffs > 0, "no stage crossed a node");
        if (yoco) Assert.True(cuts > 0, "no node cut a step's rows (YOCO)");
        AssertBitEqual($"{caseName}{(yoco ? "@yoco" : "")} nodes {shapes} (node hand-offs {handOffs}, replay cuts {cuts})", one, nodes);
    }

    /// <summary>
    /// The candidate filter's mask across a node boundary: five single-layer nodes put the candidate source (layer 3) and its reader
    /// (layer 4) on different nodes, and the long prompt passes the fixture's candidate threshold (520 compressed rows). The mask
    /// rides the stage extra across the node boundary as across one process's stages (4b910c61, "the candidate filter crosses
    /// stages"); bit-equal to one device.
    /// </summary>
    [Fact]
    public void TheCandidateMaskCrossesNodes()
    {
        const string caseName = "v41/sparse";
        DeepSeekGoldens.Result one = OneDevice(caseName, false, null);
        DeepSeekGoldens.Result nodes = LayerSplitNodes(caseName, "1x1,1x1,1x1,1x1,1x1", false, null);
        AssertBitEqual($"{caseName} over five single-layer nodes", one, nodes);
    }

    // ---------------------------------------------------------------- pipelined prompts over the nodes

    /// <summary>The chunk rows of the pipelined-prompt checks (every node's and the reference's).</summary>
    internal const int PipelinedChunk = 16;

    /// <summary>
    /// A prompt and three greedy steps after it (each step's input the last logits' argmax). <paramref name="whole"/>: the prompt
    /// in one call, which a node of a multi-node pipeline pipelines over every node's stages; else one device's reference, the
    /// same chunks one call after another. Through the slot API (<paramref name="slots"/>: the engine's lone prompt step,
    /// mirrored to every node; the reference's chunks are steps of their own, its last row one more) or through Forward (the
    /// driver's prompt, which every node runs as a refill; the reference's is a refill, chunk after chunk in one call).
    /// </summary>
    internal static List<float[]> PipelinedPromptScript(ModelBase model, int[] prompt, bool slots, bool whole)
    {
        static int ArgMax(float[] row) => Array.IndexOf(row, row.Max());
        var rows = new List<float[]>();
        if (!slots)
        {
            model.ResetKVCache();
            rows.Add((float[])(whole ? model.Forward(prompt) : model.ForwardRefill(prompt)).Clone());
            for (int i = 0; i < 3; i++) rows.Add((float[])model.Forward(new[] { ArgMax(rows[^1]) }).Clone());
            return rows;
        }
        var sdm = (StandardDecoderModel)model;
        string[] ids = { "r" };
        sdm.EnsureSequenceSlot("r", prompt.Length + 8);
        var logits = new float[1][];
        int last = prompt.Length - 1;
        if (whole) Assert.True(sdm.TryForwardUnified(ids, new[] { prompt }, new[] { 0 }, logits));
        else
        {
            for (int from = 0; from < last; from += PipelinedChunk)
                Assert.True(sdm.TryForwardUnified(ids, new[] { prompt[from..Math.Min(last, from + PipelinedChunk)] }, new[] { from }, logits));
            Assert.True(sdm.TryForwardUnified(ids, new[] { new[] { prompt[last] } }, new[] { last }, logits));
        }
        rows.Add((float[])logits[0].Clone());
        for (int i = 0; i < 3; i++)
        {
            Assert.True(sdm.TryForwardUnified(ids, new[] { new[] { ArgMax(rows[^1]) } }, new[] { prompt.Length + i }, logits));
            rows.Add((float[])logits[0].Clone());
        }
        return rows;
    }

    /// <summary>
    /// <see cref="PipelinedPromptScript"/> over a multi-node layer split of <paramref name="shapes"/> ("stages x 1" a node, node 0
    /// the driver), every node pipelining the prompt over the nodes' stages in <see cref="PipelinedChunk"/>-row chunks, held bit
    /// for bit to one device's chunks one after another (<paramref name="one"/>); each node ran its own wavefronts (the chunks
    /// and its stages less one) and the chunks crossed the nodes.
    /// </summary>
    internal void AssertPipelinedPromptOverNodes(string label, string path, string shapes, Func<string, ModelBase> one,
        Func<string, ITensorParallelGroup, ModelBase> create, Func<IDisposable> settings, int[] prompt, bool slots)
    {
        List<float[]> reference;
        using (settings())
        using (ModelBase model = one(path))
        {
            ((StandardDecoderModel)model).PromptChunkTokensForTests = PipelinedChunk;
            reference = PipelinedPromptScript(model, prompt, slots, whole: false);
            Assert.Equal(0, ((StandardDecoderModel)model).PipelinedWavefronts);
        }
        int[][] nodeShapes = shapes.Split(',').Select(s => s.Split('x').Select(int.Parse).ToArray()).ToArray();
        int chunks = (prompt.Length - 1 + PipelinedChunk - 1) / PipelinedChunk;
        long handOffs = 0;
        List<float[]> nodes = RunNodes(path, nodeShapes.Length,
            (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(nodeShapes[node][0]), node, endpoints, 1, 0),
            (p, group) =>
            {
                ModelBase model = create(p, group);
                var family = (StandardDecoderModel)model;
                family.PromptChunkTokensForTests = PipelinedChunk;
                family.PipelinedPromptForTests = true;
                return model;
            },
            settings, driver => PipelinedPromptScript(driver, prompt, slots, whole: true),
            models =>
            {
                handOffs = models.Sum(m => m.Census.NodeHandOffs);
                foreach (StandardDecoderModel m in models)
                    Assert.Equal(chunks + m.Mesh.Stages - 1, m.PipelinedWavefronts);
            });
        Assert.True(handOffs > 0, "no stage crossed a node");
        Assert.Equal(reference.Count, nodes.Count);
        for (int i = 0; i < reference.Count; i++)
            Assert.True(reference[i].AsSpan().SequenceEqual(nodes[i]),
                $"{label}: logits {i} differ (max |d| {reference[i].Zip(nodes[i], (a, b) => Math.Abs(a - b)).Max():E2})");
        output.WriteLine($"{label}: a {prompt.Length}-token prompt pipelined over nodes {shapes} in {chunks} chunks ({handOffs} node " +
            $"hand-offs), {reference.Count} logit rows bit-equal to one device's chunks one after another");
    }

    /// <summary>
    /// DeepSeek V4.1 over two and three nodes of one and two stages: its stage carry (the hyper-connection stream, delayed gates,
    /// crossing index groups' queries) and stage extra (KV-source rows) cross the nodes chunk by chunk, and with YOCO the node
    /// holding the replay layer cuts each chunk's rows (one refill call: the reference's chunks share its replay call).
    /// </summary>
    [Theory]
    [InlineData("1x1,1x1", false, false)]
    [InlineData("1x1,1x1", false, true)]
    [InlineData("2x1,1x1", true, false)]
    [InlineData("1x1,2x1,1x1", true, false)]
    [InlineData("2x1,2x1", false, true)]
    public void APipelinedPromptOverNodesIsOneDeviceChunkAfterChunk(string shapes, bool yoco, bool slots)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec("v41/decode");
        string path = Fixture(spec, 2);
        AssertPipelinedPromptOverNodes($"v41{(yoco ? "@yoco" : "")} {(slots ? "slot" : "forward")} route", path, shapes,
            p => DeepSeek41Architecture.CreateRuntimeModel(p, BackendType.Cpu),
            (p, group) => DeepSeek41Architecture.CreateRuntimeModel(p, BackendType.Cpu, 1, group),
            () => new FlowReset(Settings(yoco, null)), DeepSeekGoldens.Tokens(100, 0x7F4A7C15u), slots);
    }

    /// <summary>The flow settings of <see cref="Settings"/>, reset with them (the reference's scope ends before the nodes').</summary>
    private sealed class FlowReset(IDisposable flow) : IDisposable
    {
        public void Dispose()
        {
            flow.Dispose();
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null;
        }
    }

    /// <summary>
    /// One vision request over a multi-node layer split: the driver (the last stage) encodes and queues the image span; every node
    /// takes its place and length (its prompt chunks, the image rows' visual router bias and Engram mask on its layers), the node
    /// that embeds takes its rows; every node loads the companion's router biases for its own layers. Bit-equal to one device.
    /// </summary>
    [Theory]
    [InlineData("v41v/image", "1x1,1x1")]
    [InlineData("v41v/image-calls", "1x1,2x1")]
    public void AVisionRequestOverNodesMatchesOneDevice(string caseName, string shapes)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeekGoldens.Cases.Single(c => c.Name == caseName);
        DeepSeekGoldens.Result one = DeepSeek41VisionRuntimeTests.RunRuntime(BackendType.Cpu, _dir, spec.Companion.Value, spec.Script, yoco: true).Result;
        string path = DeepSeekGoldens.WriteFixture("v41v", _dir);
        string companion = DeepSeekGoldens.WriteCompanion(spec.Companion.Value, _dir);
        int[][] nodeShapes = shapes.Split(',').Select(t => t.Split('x').Select(int.Parse).ToArray()).ToArray();
        DeepSeekGoldens.Result nodes = RunNodes(path, nodeShapes.Length,
            (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(nodeShapes[node][0] * nodeShapes[node][1]), node,
                endpoints, nodeShapes[node][1], 0),
            (p, group) =>
            {
                var model = (DeepSeek41RuntimeModel)DeepSeek41Architecture.CreateRuntimeModel(p, BackendType.Cpu, 1, group);
                try { model.LoadVisionEncoder(companion); }
                catch { model.Dispose(); throw; }
                return model;
            },
            () => Settings(true, null),
            driver =>
            {
                DeepSeek41VisionRuntimeTests.Register((DeepSeek41RuntimeModel)driver);
                return spec.Script(driver);
            },
            models => Assert.True(models.Sum(m => m.Census.NodeHandOffs) > 0, "no stage crossed a node"));
        AssertBitEqual($"{caseName}@yoco nodes {shapes}", one, nodes);
    }

    // ---------------------------------------------------------------- multi-node tensor parallelism

    /// <summary>
    /// Two nodes of two ranks (four global ranks over a 4-group fixture: each rank one head and its output group) answer as four
    /// ranks in one process and as one device, bit for bit: every rank's shard is its global rank's, every exchange (the gathered
    /// layout's shares and rows, the Engram rows) is one value and zeros, summed over the node's ranks and then the nodes. (One
    /// device held on x86 once S8's RowShareOf and CpuSgemm edge-tile fixes made a rank's narrower products the whole's bits:
    /// before them linux-x64 parted by 3.8e-4 relL2 here.)
    /// </summary>
    [Theory]
    [InlineData("v41-f32/decode", false)]
    [InlineData("v41/decode", false)]
    [InlineData("v41/greedy", false)]
    [InlineData("v41/sparse", true)]
    public void TensorParallelNodesMatchOneDeviceOnTheManagedBackend(string caseName, bool yoco)
    {
        DeepSeekGoldens.Result local = OneDevice(caseName, yoco, null, groups: 4, ranks: 4);
        int[] forced = caseName.EndsWith("/greedy", StringComparison.Ordinal) ? local.Tokens : null;
        DeepSeekGoldens.Result nodes = TensorParallelNodes(caseName, 2, 2, yoco, forced, groups: 4, inspect: models =>
        {
            foreach (var m in models) Assert.True(m.RunsRankGraphs, "a node's ranks do not run per-rank graphs");
        });
        AssertBitEqual($"{caseName}{(yoco ? "@yoco" : "")} 2 nodes x tp 2 vs 4 ranks in one process", local, nodes, "4 local ranks");
        AssertBitEqual($"{caseName}{(yoco ? "@yoco" : "")} 2 nodes x tp 2", OneDevice(caseName, yoco, forced, groups: 4), nodes);
    }

    /// <summary>Engram under multi-node tensor parallelism: the device-gathered table is split by rows over the four global ranks
    /// (each node holds its two ranks' shares, never the whole table) and answers as the host-gathered rows and as four ranks in
    /// one process, bit for bit.</summary>
    [Fact]
    public void EngramRowSharesSpanTheNodes()
    {
        const string caseName = "v41/decode";
        string table = Dsv41EngramData.TableName(1);
        var residency = new List<(bool Sharded, bool Whole)>();
        DeepSeekGoldens.Result shared = TensorParallelNodes(caseName, 2, 2, false, null, groups: 4, engramOnHost: false,
            inspect: models => residency.AddRange(models.Select(m => m.WeightResidencyForTests(table))));
        Assert.All(residency, r => Assert.True(r.Sharded && !r.Whole, $"a node holds the Engram table as {r}, not in row shares"));
        DeepSeekGoldens.Result host = TensorParallelNodes(caseName, 2, 2, false, null, groups: 4, engramOnHost: true);
        AssertBitEqual($"{caseName} 2 nodes x tp 2, Engram row shares vs host rows", host, shared);
        AssertBitEqual($"{caseName} 2 nodes x tp 2 (Engram row shares) vs 4 ranks in one process",
            OneDevice(caseName, false, null, groups: 4, ranks: 4), shared, "4 local ranks");
    }

    // ---------------------------------------------------------------- serving over the nodes

    /// <summary>What a serving script observed: each request's tokens and the prompt tokens its prefix cache reused.</summary>
    internal sealed record Served(List<int[]> Streams, List<int> Reused, long MultiSequenceSteps);

    /// <summary>
    /// The engine on the driver: three conversations at once (prompt chunks beside decode rows in batched steps over their
    /// slots), then each conversation's follow-up turn at once (its history from the prefix cache: the slots the first turns
    /// left, retained under the conversation's scope).
    /// </summary>
    internal static Served ServeConversations(ModelBase model)
    {
        var cfg = new TensorSharp.Runtime.Scheduling.SchedulerConfig
        {
            MaxNumBatchedTokens = 512, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 128, NumBlocks = 512, BlockSize = 16,
            EnablePrefixCaching = true, DecodeQuantumTokens = 2, StopRepetition = false,
        };
        const int conversations = 3, maxNew = 12;
        int[][] prompts = Enumerable.Range(0, conversations).Select(c => DeepSeekGoldens.Tokens(new[] { 300, 90, 170 }[c], 0x51ED270Bu + (uint)c * 131u)
            .Select(t => t is 1 ? 7 : t).ToArray()).ToArray();
        var streams = new List<int[]>();
        var reused = new List<int>();
        // What the prefix cache keeps must not depend on what else the machine runs (its host memory deficit evicts).
        model.HostMemorySpareForTests = () => null;
        using (var engine = new TensorSharp.Runtime.Scheduling.InferenceEngine(model, cfg, Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance))
        {
            for (int turn = 0; turn < 2; turn++)
            {
                var gate = new TensorSharp.Runtime.Scheduling.ComputeGate();
                gate.Close();
                engine.ComputeGate = gate;
                var requests = prompts.Select((p, c) => new TensorSharp.Runtime.Scheduling.SequenceState($"c{c}t{turn}", p, maxNew, cfg.BlockSize,
                    TensorSharp.Runtime.SamplingConfig.Greedy, cacheScope: $"conversation{c}")).ToArray();
                var handles = requests.Select(r => engine.SubmitRequest(r)).ToArray();
                gate.Open();
                var done = Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(RunDeadline).GetAwaiter().GetResult();
                engine.WhenStepSettledAsync().WaitAsync(RunDeadline).GetAwaiter().GetResult();
                for (int c = 0; c < conversations; c++)
                {
                    int[] reply = requests[c].OutputTokens.ToArray();
                    streams.Add(reply);
                    reused.Add(done[c].PrefixCacheReusedTokens);
                    // The next turn: the history, the reply and a new user message.
                    prompts[c] = prompts[c].Concat(reply.Where(t => t != 1)).Concat(DeepSeekGoldens.Tokens(20, 0x2F1E3D5Cu + (uint)(turn * 7 + c))
                        .Select(t => t is 1 ? 7 : t)).ToArray();
                }
            }
        }
        return new Served(streams, reused, ((StandardDecoderModel)model).MultiSequenceForwardCount);
    }

    internal static void AssertSameService(ITestOutputHelper output, string label, Served one, Served nodes, bool reuses)
    {
        output.WriteLine($"{label}: one device reused [{string.Join(", ", one.Reused)}], {one.MultiSequenceSteps} batched steps; nodes reused " +
            $"[{string.Join(", ", nodes.Reused)}], {nodes.MultiSequenceSteps} batched steps");
        Assert.True(nodes.MultiSequenceSteps > 0, $"{label}: the driver never ran a batched step over several slots");
        // (Under YOCO a follow-up turn reuses nothing, on one device too: the rows the replay skipped block the rewind.)
        if (reuses) Assert.True(nodes.Reused.Skip(3).All(r => r > 0), $"{label}: a follow-up turn reused nothing");
        Assert.Equal(one.Reused, nodes.Reused);
        for (int i = 0; i < one.Streams.Count; i++)
            Assert.True(one.Streams[i].SequenceEqual(nodes.Streams[i]),
                $"{label} request {i}: [{string.Join(",", nodes.Streams[i])}] over the nodes, [{string.Join(",", one.Streams[i])}] on one device");
        output.WriteLine($"{label}: {one.Streams.Count} streams identical to one device's");
    }

    /// <summary>
    /// Serving over the nodes (the engine on the driver, the slot API mirrored to the workers: slots, batched steps, releases,
    /// the prefix cache's retentions and adoptions): concurrent requests and follow-up turns that reuse their conversations
    /// answer as one device's engine, token for token, with the same reuse. A multi-node layer split (exact prefill, and YOCO
    /// at its default) and multi-node tensor parallelism.
    /// </summary>
    [Theory]
    [InlineData("ls", false)]
    [InlineData("ls", true)]
    [InlineData("tp", false)]
    public void ServingOverNodesMatchesOneDevice(string mode, bool yoco)
    {
        int groups = mode == "tp" ? 4 : 2;
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec("v41/decode");
        string path = Fixture(spec, groups);
        Served one;
        using (Settings(yoco, null))
        {
            try
            {
                using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu);
                one = ServeConversations(model);
            }
            finally { DeepSeek41RuntimeModel.YocoKeepForTests.Value = null; }
        }
        Served nodes = mode == "tp"
            ? RunNodes(path, 2, (node, endpoints) => new DistributedTensorParallelGroup(new SimulatedDeviceGroup(2), node, endpoints),
                (p, group) => DeepSeek41Architecture.CreateRuntimeModel(p, BackendType.Cpu, 2, group), () => Settings(yoco, null), model =>
                {
                    // Speculation across multi-node tensor parallelism is refused by name (its verify is not mirrored).
                    Assert.Contains("multi-node tensor parallelism", ((StandardDecoderModel)model).SpeculationRefusal);
                    return ServeConversations(model);
                })
            : RunNodes(path, 2, (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0),
                (p, group) => DeepSeek41Architecture.CreateRuntimeModel(p, BackendType.Cpu, 1, group), () => Settings(yoco, null), ServeConversations);
        AssertSameService(output, $"v41 serving over 2 nodes ({mode}{(yoco ? ", YOCO" : "")})", one, nodes, reuses: !yoco);
    }

    // ---------------------------------------------------------------- DSpark on the head's node

    /// <summary>
    /// Nodes of a multi-node layer split in this process, whose driver (node 0, the last stage) is returned with the drafter
    /// <paramref name="draft"/> attached (the other nodes are given none: the drafter's targets reach them before the plan);
    /// the workers run their loops until the driver is disposed (its shutdown control), then end.
    /// </summary>
    private readonly List<Task> _workerLoops = new();

    private ModelBase StartDsparkNodes(string path, string draft, bool yoco, List<ModelBase> workers, int ranks = 1)
    {
        IPEndPoint[] endpoints = Endpoints(2);
        ModelBase[] models = Task.WhenAll(Enumerable.Range(0, 2).Select(node => Task.Run(() =>
        {
            // (ranks > 1: each node's stage a tensor-parallel group, the multi-node hybrid.)
            var group = new DistributedLayerSplitGroup(new SimulatedDeviceGroup(ranks), node, endpoints, ranks, 0);
            try
            {
                using var flow = Settings(yoco, null);
                return DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu, 1, group, 1, draftModelPath: node == 0 ? draft : null);
            }
            catch { group.Dispose(); throw; }
        }))).WaitAsync(LoadDeadline).GetAwaiter().GetResult();
        foreach (var m in models)
        {
            var family = (StandardDecoderModel)m;
            output.WriteLine($"node layers [{family.LayerPlanForTests.FirstLayer}, {family.LayerPlanForTests.EndLayer}); graphs: {family.GraphRefusalForTests ?? "yes"}");
        }
        // Every node keeps the drafter's graph cache (S6-13: a stage's graphs of every verify width), the workers too.
        Assert.All(models, m => Assert.True(((StandardDecoderModel)m).KeepsDrafterGraphsForTests, "a node keeps no drafter graphs"));
        workers.AddRange(models.Skip(1));
        foreach (ModelBase worker in models.Skip(1))
            _workerLoops.Add(Task.Run(() =>
            {
                using var flow = Settings(yoco, null);
                worker.RunDistributedWorkerLoop();
            }));
        models[0].BeginDistributedDriver();
        Assert.True(((TensorSharp.Runtime.Speculative.ISpeculativeModel)models[0]).HasDraftHead, "the drafter did not attach on the driver");
        return models[0];
    }

    /// <summary>
    /// DSpark over a multi-node layer split (two nodes, the drafter on the driver, which runs the last stage and holds every
    /// target layer): each verify window and each speculating prompt runs as graphs on both nodes (mirrored), the drafter's
    /// features and ring follow on the driver, the commit and rewind mirrored; greedy speculation is plain greedy on one device
    /// (the block drafter, and the trunk's scripted drafts), by the managed lane's near-tie allowance as on one device.
    /// </summary>
    [Theory]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafter, false, 1)]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafter, true, 1)]
    [InlineData("v41", DeepSeekGoldens.V41Drafter, false, 1)]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafter, false, 2)]
    public void DsparkOnTheHeadNodeIsPlainGreedy(string fixture, string layout, bool yoco, int ranks)
    {
        string label = $"{fixture}+{layout} {(yoco ? "yoco" : "exact")} 2 nodes x {ranks} rank(s)";
        string dir = Path.Combine(_dir, "dspark");
        Directory.CreateDirectory(dir);
        string path = DeepSeekGoldens.WriteFixture(fixture, Path.Combine(dir, fixture));
        string draft = DeepSeekGoldens.WriteDrafter(Path.Combine(dir, layout), layout);
        ModelBase Reference()
        {
            using var flow = Settings(yoco, null);
            try { return DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu); }
            finally { DeepSeek41RuntimeModel.YocoKeepForTests.Value = null; }
        }
        var workers = new List<ModelBase>();
        try
        {
            using (Settings(yoco, null))
            {
                int[] prompt = DeepSeekGoldens.Tokens(22, 0x1000u + 7919u);
                SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(() => StartDsparkNodes(path, draft, yoco, workers, ranks), label,
                    maxNew: 24, tieTolerance: 0.1, reference: Reference, prompt: prompt);
                SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => StartDsparkNodes(path, draft, yoco, workers, ranks), label + " scripted",
                    maxNew: 24, tieTolerance: 0.1, reference: Reference);
            }
            output.WriteLine($"{label}: speculative greedy over the nodes equals plain greedy on one device (block drafter and scripted drafts)");
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            try { Task.WhenAll(_workerLoops).Wait(TimeSpan.FromSeconds(30)); } catch (AggregateException) { }
            foreach (ModelBase worker in workers) worker.Dispose();
        }
    }

    /// <summary>Three prompts of the DSpark engine checks (DeepSeekRuntimeDsparkTests).</summary>
    internal static readonly int[][] DsparkPrompts = new uint[] { 1, 2, 5 }
        .Select(seed => DeepSeekGoldens.Tokens(20 + (int)seed % 9, 0x1000u + seed * 7919u)).ToArray();

    /// <summary>
    /// DSpark served over a multi-node layer split (the engine on the driver, the drafter there): the prompt steps capture the
    /// drafter's features on the driver while the workers capture alike (the same rows planned), each batched verify runs on
    /// every node's slots and its commit with it (SlotOpVerify, SlotOpCommitVerify); speculative greedy, alone and three
    /// requests at once, is the nodes' plain greedy, by the managed lane's near-tie allowance as on one device.
    /// </summary>
    [Theory]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafter, false, 1)]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafter, true, 1)]
    [InlineData("v41", DeepSeekGoldens.V41Drafter, false, 1)]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafter, false, 2)]
    public async Task DsparkServedOverNodesIsPlainGreedy(string fixture, string layout, bool yoco, int ranks)
    {
        string label = $"{fixture}+{layout} {(yoco ? "yoco" : "exact")} served over 2 nodes x {ranks} rank(s)";
        string dir = Path.Combine(_dir, "dspark");
        Directory.CreateDirectory(dir);
        string path = DeepSeekGoldens.WriteFixture(fixture, Path.Combine(dir, fixture));
        string draft = DeepSeekGoldens.WriteDrafter(Path.Combine(dir, layout), layout);
        var workers = new List<ModelBase>();
        try
        {
            using (Settings(yoco, null))
            {
                var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
                {
                    Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.Block, MaxDraftTokens = 3, MinDraftProb = 0,
                };
                await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() => StartDsparkNodes(path, draft, yoco, workers, ranks), options,
                    label, prompts: DsparkPrompts, nearTie: 0.1);
            }
            output.WriteLine($"{label}: served speculative greedy over the nodes equals their plain greedy (alone and three at once)");
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            try { Task.WhenAll(_workerLoops).Wait(TimeSpan.FromSeconds(30)); } catch (AggregateException) { }
            foreach (ModelBase worker in workers) worker.Dispose();
        }
    }

    // ---------------------------------------------------------------- a non-DeepSeek family: gpt-oss

    private string GptOssFixture(string name, GptOssSyntheticModelBuilder builder = null)
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name + ".gguf");
        return File.Exists(path) ? path : builder != null ? builder.Write(path) : GptOssLegacySynthetic.Get(name).Write(path);
    }

    private static IDisposable GptOssSettings() => KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);

    private static void AssertBitEqual(ITestOutputHelper output, string label, List<float[]> one, List<float[]> placed)
    {
        Assert.Equal(one.Count, placed.Count);
        for (int i = 0; i < one.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(one[i]) == MuseGlimmerGoldens.Sha(placed[i]),
                $"{label} row {i}: relL2 {MuseGlimmerGoldens.Distance(one[i], placed[i]).RelL2:E3}");
        output.WriteLine($"{label}: {one.Count} rows bit-equal");
    }

    /// <summary>
    /// gpt-oss (a family that runs only as graphs: sinks, biases, a sliding window) through the same multi-node paths: a layer
    /// split of two single-device nodes answers as one device bit for bit, and a hybrid of two nodes whose stage is a tensor-parallel
    /// pair answers as the local hybrid (two stages of two ranks, the same sums) bit for bit.
    /// </summary>
    [Fact]
    public void GptOssLayerSplitAndHybridNodesMatchTheirLocalPlacements()
    {
        GptOssLegacySynthetic.Case longCase = GptOssLegacySynthetic.Get("long"), tpCase = GptOssLegacySynthetic.Get("tp");
        string longPath = GptOssFixture("long"), tpPath = GptOssFixture("tp");
        List<float[]> one;
        using (GptOssSettings())
        using (var model = new GptOssRuntimeModel(longPath, BackendType.Cpu))
            one = GptOssRuntimeTests.Script(model, longCase);
        List<float[]> nodes = RunNodes(longPath, 2,
            (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0),
            (path, group) => new GptOssRuntimeModel(path, BackendType.Cpu, 1, group), GptOssSettings,
            driver => GptOssRuntimeTests.Script(driver, longCase), models => Assert.True(models.Sum(m => m.Census.NodeHandOffs) > 0));
        AssertBitEqual(output, "gpt-oss long: 2 nodes vs one device", one, nodes);

        List<float[]> local;
        using (GptOssSettings())
        using (var model = new GptOssRuntimeModel(tpPath, BackendType.Cpu, 2, new SimulatedDeviceGroup(4), 2))
            local = GptOssRuntimeTests.Script(model, tpCase);
        List<float[]> hybrid = RunNodes(tpPath, 2,
            (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(2), node, endpoints, 2, 0),
            (path, group) => new GptOssRuntimeModel(path, BackendType.Cpu, 1, group), GptOssSettings,
            driver => GptOssRuntimeTests.Script(driver, tpCase), models => Assert.All(models, m => Assert.True(m.RunsRankGraphs)));
        AssertBitEqual(output, "gpt-oss tp: 2 nodes x (1 stage x tp 2) vs the local hybrid (2 stages x tp 2)", local, hybrid);
    }

    /// <summary>gpt-oss under multi-node tensor parallelism (two nodes of two ranks over a 4-KV-head fixture): answers as one device
    /// within the family's bound for a reordered sum (its default layout's partials sum over the node's ranks, then the nodes).</summary>
    [Fact]
    public void GptOssTensorParallelNodesMatchOneDevice()
    {
        GptOssLegacySynthetic.Case c = GptOssLegacySynthetic.Get("tp");
        string path = GptOssFixture("tp4kv", new GptOssSyntheticModelBuilder { SinkCenter = 2f, SinkSpread = 1f, ExpertFf = 512, KvHeads = 4 });
        List<float[]> one;
        using (GptOssSettings())
        using (var model = new GptOssRuntimeModel(path, BackendType.Cpu))
            one = GptOssRuntimeTests.Script(model, c);
        List<float[]> nodes = RunNodes(path, 2,
            (node, endpoints) => new DistributedTensorParallelGroup(new SimulatedDeviceGroup(2), node, endpoints),
            (p, group) => new GptOssRuntimeModel(p, BackendType.Cpu, 2, group), GptOssSettings,
            driver => GptOssRuntimeTests.Script(driver, c), models => Assert.All(models, m => Assert.True(m.RunsRankGraphs)));
        Assert.Equal(one.Count, nodes.Count);
        for (int i = 0; i < one.Count; i++)
        {
            double rel = MuseGlimmerGoldens.Distance(one[i], nodes[i]).RelL2;
            output.WriteLine($"gpt-oss tp4kv: 2 nodes x tp 2 row {i}: relL2 {rel:E3}");
            Assert.True(rel <= 0.025, $"gpt-oss 2 nodes x tp 2 row {i}: relL2 {rel:E3} from one device");
        }
    }

    // ---------------------------------------------------------------- Qwen3.8 Flash Next (qwen4exp)

    private static readonly int[] Q4ePrompt = Enumerable.Range(0, 66).Select(i => 3 + (i * 37) % 240).ToArray();

    /// <summary>A refill of the prompt in two calls, then four decode tokens: each forward's logits (the model is the caller's).</summary>
    private static float[][] Q4eRows(ModelBase model)
    {
        model.ResetKVCache();
        var rows = new List<float[]>();
        model.ForwardRefill(Q4ePrompt[..33]);
        rows.Add((float[])model.Forward(Q4ePrompt[33..]).Clone());
        foreach (int token in new[] { 41, 9, 130, 77 }) rows.Add((float[])model.Forward(new[] { token }).Clone());
        return rows.ToArray();
    }

    /// <summary>
    /// Qwen3.8 Flash Next (a graph-only family whose multi-node pipeline ran its per-op layers before): two single-stage nodes run
    /// their stages as graphs, the hyper-connection streams, the PLE layer's and the QSA layers' state crossing as on one
    /// process's two stages, bit for bit.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Qwen4ExpNodesMatchItsLocalStages(bool qsa)
    {
        Directory.CreateDirectory(_dir);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-{qsa}.gguf"), indexerTopK: 64, qsa: qsa);
        float[][] local;
        using (var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu, layerSplitDegree: 2))
            local = Q4eRows(model);
        float[][] nodes = RunNodes(path, 2, (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0),
            (p, group) => new Qwen4ExpRuntimeModel(p, BackendType.Cpu, tpGroup: group), () => null, Q4eRows,
            models => Assert.True(models.Sum(m => m.Census.NodeHandOffs) > 0, "no stage crossed a node"));
        AssertBitEqual(output, $"qwen4exp qsa={qsa}: 2 nodes vs 2 local stages", local.ToList(), nodes.ToList());
    }

    /// <summary>The V4.1 descriptor declares the multi-node layer split (and its hybrid) and multi-node tensor parallelism on
    /// ggml_cuda, the backend the real-weight smoke ran, and no other.</summary>
    [Fact]
    public void TheRuntimeDescriptorDeclaresMultiNodeOnGgmlCuda()
    {
        var runtime = DeepSeek41Architecture.Descriptor;
        runtime.Validate();
        Assert.True(runtime.SupportsDistributedLayerSplit);
        Assert.Equal(new[] { BackendType.GgmlCuda }, runtime.DistributedLayerSplitBackends);
        Assert.True(runtime.SupportsDistributedTensorParallel);
        Assert.Equal(new[] { BackendType.GgmlCuda }, runtime.DistributedTensorParallelBackends);
        ModelBase.ValidateDistributedLayerSplit(runtime, BackendType.GgmlCuda);
        ModelBase.ValidateDistributedTensorParallelism(runtime, BackendType.GgmlCuda);
        Assert.Throws<NotSupportedException>(() => ModelBase.ValidateDistributedLayerSplit(runtime, BackendType.Cuda));
        Assert.Throws<NotSupportedException>(() => ModelBase.ValidateDistributedTensorParallelism(runtime, BackendType.Cuda));
    }

    private static IPEndPoint[] Endpoints(int count)
    {
        var listeners = Enumerable.Range(0, count).Select(_ => new TcpListener(IPAddress.Loopback, 0)).ToArray();
        try
        {
            foreach (var listener in listeners) listener.Start();
            return listeners.Select(listener => (IPEndPoint)listener.LocalEndpoint).ToArray();
        }
        finally { foreach (var listener in listeners) listener.Stop(); }
    }
}
