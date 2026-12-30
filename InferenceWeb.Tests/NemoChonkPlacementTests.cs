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
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Distributed;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// <see cref="NemoChonkRuntimeModel"/> (Mistral 5) over several devices: tensor-parallel ranks, whole-layer stages and their hybrid give the logits of
/// <see cref="NemoChonkReference"/>, a prompt's and decode steps', and greedy speculation, whose verify windows save every rank's states and commit
/// the accepted rows, gives plain greedy decoding's tokens. Simulated devices on the managed backend, loopback ranks on ggml-cpu's and
/// ggml-metal's one device, two GPUs on the others.
/// </summary>
public sealed class NemoChonkPlacementTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "ts-nemochonk-placement-" + Guid.NewGuid().ToString("N"))).FullName;

    /// <summary>The loopback group the test's models share.</summary>
    private ITensorParallelGroup _group;

    public void Dispose()
    {
        (_group as IDisposable)?.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private NemoChonkRuntimeModel Place(string path, BackendType backend, int tp, int stages, string head = null)
    {
        ITensorParallelGroup group = tp == 1 ? null : backend switch
        {
            BackendType.Cpu => new SimulatedDeviceGroup(tp * stages),
            BackendType.GgmlCpu or BackendType.GgmlMetal => _group ??= new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(
                backend == BackendType.GgmlMetal ? GgmlBackendType.Metal : GgmlBackendType.Cpu, tp)),
            BackendType.Cuda => new TensorSharp.Cuda.TensorParallelGroup(tp * stages),   // its contexts go with the model
            _ => null,   // the model takes the backend's devices
        };
        var model = new NemoChonkRuntimeModel(path, backend, tp, group, stages, head);
        Assert.Equal((tp, stages), (model.Mesh.TensorParallel, model.Mesh.Stages));
        Assert.Equal(tp > 1, model.RunsRankGraphs);
        return model;
    }

    // ---------------------------------------------------------------- the placements

    /// <summary>Tensor-parallel ranks, whole-layer stages and stages of ranks, over simulated devices.</summary>
    [Theory]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    [InlineData(1, 4)]
    [InlineData(2, 2)]
    public void PlacementMatchesTheReferenceForward(int tp, int stages) => Check(BackendType.Cpu, tp, stages);

    [GgmlFact(BackendType.GgmlCpu)]
    public void LoopbackRanksMatchTheReferenceForwardOnGgmlCpu() => Check(BackendType.GgmlCpu, 2, 1);

    [GgmlFact(BackendType.GgmlMetal)]
    public void LoopbackRanksMatchTheReferenceForwardOnGgmlMetal() => Check(BackendType.GgmlMetal, 2, 1);

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    public void PlacementMatchesTheReferenceForwardOnGgmlCuda(int tp, int stages) => Check(BackendType.GgmlCuda, tp, stages);

    [GgmlTheory(BackendType.GgmlVulkan, Devices = 2)]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    public void PlacementMatchesTheReferenceForwardOnGgmlVulkan(int tp, int stages) => Check(BackendType.GgmlVulkan, tp, stages);

    [MultiCudaTheory(2)]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    public void PlacementMatchesTheReferenceForwardOnDirectCuda(int tp, int stages) => Check(BackendType.Cuda, tp, stages);

    private static double Tolerance(BackendType backend) => backend is BackendType.Cpu or BackendType.GgmlCpu ? 1e-4 : 3e-2;

    /// <summary>GPU kernels round a verify window's rows apart from a lone row's: the streams may part where the top two logits are this close.</summary>
    private static double Tie(BackendType backend) => backend is BackendType.Cpu or BackendType.GgmlCpu or BackendType.GgmlMetal ? 0 : 2e-2;

    /// <summary>The model whose plain greedy tokens speculation must give: one device where the ranks' and the stages' logits are its to seven digits, the
    /// placement itself on a GPU, whose rounding (another split of a product, half precision in places) these random checkpoints make a thousandfold of.</summary>
    private Func<ModelBase> Plain(string path, BackendType backend, int tp, int stages, string head = null)
        => backend is BackendType.Cpu or BackendType.GgmlCpu ? () => Place(path, backend, 1, 1, head) : () => Place(path, backend, tp, stages, head);

    private void Check(BackendType backend, int tp, int stages)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        MatchesTheReference(backend, tp, stages);
        string path = new NemoChonkSyntheticModelBuilder { Vocab = 128, EveryPick = backend == BackendType.GgmlVulkan }.Write(Path.Combine(_dir, "script.gguf"));
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => Place(path, backend, tp, stages), $"nemochonk {backend} tp {tp} x {stages} stages",
            tieTolerance: Tie(backend), reference: Plain(path, backend, tp, stages));
    }

    /// <summary>A prompt past the indexer's top-k, then decode steps, over tokens that leave no choice of experts or cells to the backend's rounding.</summary>
    private void MatchesTheReference(BackendType backend, int tp, int stages, Action<NemoChonkRuntimeModel> inspect = null)
    {
        const int prompt = 17, decode = 8;
        var builder = new NemoChonkSyntheticModelBuilder();
        string path = builder.Write(Path.Combine(_dir, "reference.gguf"));
        var reference = NemoChonkReference.Load(path);
        int[] tokens = reference.DecisiveTokens(prompt + decode);
        double[][] expected = reference.Logits(tokens);
        using NemoChonkRuntimeModel model = Place(path, backend, tp, stages);
        var off = new List<double> { RelL2(model.ForwardRefill(tokens[..prompt]), expected[prompt - 1]) };
        for (int t = prompt; t < tokens.Length; t++) off.Add(RelL2(model.Forward(new[] { tokens[t] }), expected[t]));
        Assert.True(model.GraphRuns > 0, "no graph ran");
        output.WriteLine($"{backend} tp {tp} x {stages} stages: relL2 per row {string.Join(" ", off.Select(v => v.ToString("E1")))}");
        Assert.True(off.Max() <= Tolerance(backend), $"relL2 {off.Max():E2} > {Tolerance(backend):E1}");
        inspect?.Invoke(model);
        if (tp > 1) RankCopiesAreEqual(model);
    }

    /// <summary>The keys, the values and the indexer's keys are on every rank, bit for bit the same.</summary>
    private static void RankCopiesAreEqual(StandardDecoderModel model)
    {
        int compared = 0;
        foreach (Tensor[] ranks in model.KeyCachesForTests.Concat(model.ValueCachesForTests))
        {
            if (ranks == null || ranks.Length < 2 || ranks[0] == null) continue;
            byte[] first = Bytes(ranks[0]);
            for (int r = 1; r < ranks.Length; r++) Assert.True(first.AsSpan().SequenceEqual(Bytes(ranks[r])), $"rank {r}'s copy of a cache differs from rank 0's");
            compared++;
        }
        Assert.True(compared > 0, "no cache to compare");
    }

    private static byte[] Bytes(Tensor t)
    {
        var bytes = new byte[t.Storage.ByteLength];
        GCHandle pin = GCHandle.Alloc(bytes, GCHandleType.Pinned);
        try { t.Storage.CopyFromStorage(pin.AddrOfPinnedObject(), 0, bytes.Length); }
        finally { pin.Free(); }
        return bytes;
    }

    private static double RelL2(float[] actual, double[] expected)
        => Math.Sqrt(expected.Select((e, i) => (actual[i] - e) * (actual[i] - e)).Sum() / expected.Sum(e => e * e));

    // ---------------------------------------------------------------- several nodes

    /// <summary>Two nodes of a stage each give, bit for bit, one process's two stages: the residual streams cross the nodes as they cross local stages.</summary>
    [Fact]
    public void TwoNodesOfAStageMatchLocalStages()
    {
        (string path, int[] tokens) = NodesFixture();
        float[][] local;
        using (IDisposable _ = NodesCache())
        using (NemoChonkRuntimeModel model = Place(path, BackendType.Cpu, 1, 2)) local = Rows(model, tokens);
        using var harness = new MultiNodeGraphPipelineTests(output);
        float[][] nodes = harness.RunNodes(path, 2, (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0),
            (p, group) => new NemoChonkRuntimeModel(p, BackendType.Cpu, 1, group), NodesCache, driver => Rows(driver, tokens),
            models => Assert.True(models.Sum(m => m.Census.NodeHandOffs) > 0, "no stage crossed a node"));
        for (int i = 0; i < local.Length; i++) Assert.Equal(local[i], nodes[i]);
    }

    /// <summary>Two nodes of two ranks each: the ranks' sums cross the nodes, and the logits stay the reference's.</summary>
    [Fact]
    public void TwoNodesOfTwoRanksMatchTheReferenceForward()
    {
        (string path, int[] tokens) = NodesFixture();
        double[][] expected = NemoChonkReference.Load(path).Logits(tokens);
        using var harness = new MultiNodeGraphPipelineTests(output);
        float[][] nodes = harness.RunNodes(path, 2, (node, endpoints) => new DistributedTensorParallelGroup(new SimulatedDeviceGroup(2), node, endpoints),
            (p, group) => new NemoChonkRuntimeModel(p, BackendType.Cpu, 2, group), NodesCache, driver => Rows(driver, tokens),
            models => Assert.All(models, m => Assert.True(m.RunsRankGraphs)));
        double[] off = nodes.Select((row, i) => RelL2(row, expected[NodesPrompt - 1 + i])).ToArray();
        output.WriteLine($"2 nodes x tp 2: relL2 per row {string.Join(" ", off.Select(v => v.ToString("E1")))}");
        Assert.True(off.Max() <= 1e-4, $"relL2 {off.Max():E2}");
    }

    private const int NodesPrompt = 17;

    private static IDisposable NodesCache() => KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);

    /// <summary>A checkpoint whose delta products and attention four ranks can share, and tokens that decide its picks.</summary>
    private (string Path, int[] Tokens) NodesFixture()
    {
        string path = new NemoChonkSyntheticModelBuilder { ProductHeads = 4 }.Write(Path.Combine(_dir, "nodes.gguf"));
        return (path, NemoChonkReference.Load(path).DecisiveTokens(NodesPrompt + 4));
    }

    /// <summary>The logits after the prompt and after each decode step.</summary>
    private static float[][] Rows(ModelBase model, int[] tokens)
    {
        model.ResetKVCache();
        var rows = new List<float[]> { (float[])model.ForwardRefill(tokens[..NodesPrompt]).Clone() };
        foreach (int token in tokens[NodesPrompt..]) rows.Add((float[])model.Forward(new[] { token }).Clone());
        return rows.ToArray();
    }

    /// <summary>Several nodes are declared on the backend whose multi-node runs are checked, and on no other.</summary>
    [Fact]
    public void SeveralNodesAreDeclaredOnGgmlCuda()
    {
        var family = NemoChonkArchitecture.Descriptor;
        family.Validate();
        Assert.True(family.SupportsDistributedTensorParallel);
        Assert.True(family.SupportsDistributedLayerSplit);
        Assert.Equal(new[] { BackendType.GgmlCuda }, family.DistributedTensorParallelBackends);
        Assert.Equal(new[] { BackendType.GgmlCuda }, family.DistributedLayerSplitBackends);
    }

    // ---------------------------------------------------------------- the MTP block, host experts, the weights

    /// <summary>The MTP block runs whole beside the ranks and the stages, from the checkpoint and from a file of its own.</summary>
    [Theory]
    [InlineData(2, 1, false)]
    [InlineData(2, 1, true)]
    [InlineData(1, 2, true)]
    public void TheMtpBlockDrafts(int tp, int stages, bool ownFile) => MtpDrafts(BackendType.Cpu, tp, stages, ownFile);

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    public void TheMtpBlockDraftsOnGgmlCuda(int tp, int stages) => MtpDrafts(BackendType.GgmlCuda, tp, stages, ownFile: true);

    [GgmlTheory(BackendType.GgmlVulkan, Devices = 2)]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    public void TheMtpBlockDraftsOnGgmlVulkan(int tp, int stages) => MtpDrafts(BackendType.GgmlVulkan, tp, stages, ownFile: true);

    private void MtpDrafts(BackendType backend, int tp, int stages, bool ownFile)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        var builder = new NemoChonkSyntheticModelBuilder { Vocab = 128, Mtp = !ownFile, EveryPick = backend == BackendType.GgmlVulkan };
        string path = builder.Write(Path.Combine(_dir, "trunk.gguf")), head = ownFile ? builder.WriteHead(Path.Combine(_dir, "mtp.gguf")) : null;
        SpeculativeRuntimeChecks.AssertDraftHeadMatchesPlainGreedy(() => Place(path, backend, tp, stages, head), $"nemochonk mtp {backend} tp {tp} x {stages} stages",
            tieTolerance: Tie(backend), reference: Plain(path, backend, tp, stages, head));
    }

    /// <summary>The MTP head's experts stay on the device whatever the plan leaves of the trunk's, so it counts them with the other weights: on the one
    /// device, the last stage's or the first rank's. (Left out, the published head's 1.7 GB went to the trunk's experts a second time.)</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData(1, 1)]
    [InlineData(1, 2)]
    [InlineData(2, 1)]
    public void ThePlanCountsTheExpertsOfTheMtpHead(int tp, int stages)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = new NemoChonkSyntheticModelBuilder().Write(Path.Combine(_dir, "trunk.gguf"));
        // Two heads that differ in the format of their experts only, so that the plans differ by those bytes and nothing else.
        (long Experts, long Planned) With(SyntheticGguf.GgmlType format)
        {
            string head = new NemoChonkSyntheticModelBuilder { ExpertType = format }.WriteHead(Path.Combine(_dir, $"mtp-{format}.gguf"));
            using var file = new GgufFile(head);
            using NemoChonkRuntimeModel model = Place(path, BackendType.GgmlCuda, tp, stages, head);
            return (file.Tensors.Values.Where(t => t.Name.Contains("_exps.", StringComparison.Ordinal)).Sum(t => file.GetTensorByteCount(t)),
                model.PlannedOtherBytesForTests[stages - 1]);
        }
        (long large, long planned) = With(SyntheticGguf.GgmlType.Q8_0);
        (long small, long plannedSmall) = With(SyntheticGguf.GgmlType.Q4_0);
        output.WriteLine($"tp {tp} x {stages} stages: experts of {large} and {small} bytes, planned {planned} and {plannedSmall}");
        Assert.True(large > small);
        Assert.Equal(large - small, planned - plannedSmall);
    }

    /// <summary>Routed experts in host memory beside the ranks: the host computes them once, and the first rank carries them into the ranks' sum.</summary>
    [Fact]
    public void HostExpertsServeTheRanks() => HostExperts(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCpu)]
    public void HostExpertsServeLoopbackRanksOnGgmlCpu() => HostExperts(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void HostExpertsServeLoopbackRanksOnGgmlMetal() => HostExperts(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void HostExpertsServeTheRanksOnGgmlCuda() => HostExperts(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan, Devices = 2)]
    public void HostExpertsServeTheRanksOnGgmlVulkan() => HostExperts(BackendType.GgmlVulkan);

    private void HostExperts(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using IDisposable hosted = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        long before = backend == BackendType.Cpu ? 0 : GgmlBasicOps.MoeOffloadCounters()[7];
        MatchesTheReference(backend, 2, 1, model =>
        {
            Assert.True(Enumerable.Range(0, model.Config.NumLayers).Any(model.IsExpertLayerOffloadedForTests), "no layer's experts on the host");
            long computed = backend == BackendType.Cpu ? model.Census.Paths.HostExpertOps : GgmlBasicOps.MoeOffloadCounters()[7] - before;
            Assert.True(computed > 0, "the host computed no route");
        });
    }

    /// <summary>Stages of ranks have no place for one host computing every rank's experts: the load says so, not the first step.</summary>
    [Fact]
    public void HostExpertsBesideStagesOfRanksAreRefused()
    {
        using IDisposable hosted = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        string path = new NemoChonkSyntheticModelBuilder().Write(Path.Combine(_dir, "hybrid.gguf"));
        using var group = new SimulatedDeviceGroup(4);
        var refusal = Assert.Throws<NotSupportedException>(() => new NemoChonkRuntimeModel(path, BackendType.Cpu, 2, group, 2));
        Assert.Contains("--n-cpu-moe", refusal.Message);
    }

    /// <summary>Which weights a rank has its share of, and which it has whole.</summary>
    [Fact]
    public void EachRankHoldsItsHeadsAndTheReplicatedWeightsWhole()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = new NemoChonkSyntheticModelBuilder().Write(Path.Combine(_dir, "weights.gguf"));   // layer 0: delta product, dense; 2: attention, experts
        using var group = new SimulatedDeviceGroup(2);
        using var model = new NemoChonkRuntimeModel(path, BackendType.Cpu, 2, group);
        foreach (string split in new[]
        {
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_gate.weight", "blk.0.attn_output.weight", "blk.0.ssm_alpha.weight",
            "blk.0.ssm_beta.weight", "blk.0.ssm_conv1d.weight", "blk.0.ssm_dt.bias", "blk.0.ssm_a.weight", "blk.0.ssm_norm.weight", "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight", "blk.2.attn_q.weight", "blk.2.attn_output.weight", "blk.2.ffn_up_shexp.weight", "blk.2.ffn_down_shexp.weight",
        })
        {
            Assert.True(model.WeightResidencyForTests(split) is (true, false), $"{split} is not split over the ranks");
            // A direct-CUDA rank cannot read another device's memory: every shard is its own rank's.
            for (int r = 0; r < 2; r++) Assert.Same(group.GetAllocator(r), model.DenseRankShardForTests(split, r).Allocator);
        }
        foreach (string whole in new[]
        {
            "blk.0.attn_norm.weight", "blk.2.attn_k.weight", "blk.2.attn_v.weight", "blk.2.indexer.attn_k.weight", "blk.2.indexer.attn_q_b.weight",
            "blk.2.indexer.proj.weight", "blk.2.ffn_gate_inp.weight", "blk.2.ffn_latent_down.weight", "blk.2.ffn_latent_up.weight", "blk.2.ffn_routed_norm.weight",
        })
            Assert.True(model.WeightResidencyForTests(whole) is (false, true), $"{whole} is not whole on every rank");
    }

    /// <summary>K-quant blocks hold 256 columns: where a rank's share of a delta product's outputs is less, its share of the output projection is
    /// encoded again.</summary>
    [Fact]
    public void SharesOfAQuantizedOutputProjectionNeedNoWholeBlocks()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = new NemoChonkSyntheticModelBuilder
        {
            Hidden = 256, Heads = 8, HeadDim = 64, IndexerTopK = 64, ProductHeads = 4, DenseFf = 512, Latent = 256, ExpertFf = 512,
            WeightType = SyntheticGguf.GgmlType.Q4_K, ExpertType = SyntheticGguf.GgmlType.Q8_0,
        }.Write(Path.Combine(_dir, "blocks.gguf"));
        int[] prompt = NemoChonkReference.Load(path).DecisiveTokens(9);
        double[] one;
        using (NemoChonkRuntimeModel model = Place(path, BackendType.Cpu, 1, 1)) one = Array.ConvertAll(model.ForwardRefill(prompt), v => (double)v);
        using NemoChonkRuntimeModel ranks = Place(path, BackendType.Cpu, 2, 1);
        double off = RelL2(ranks.ForwardRefill(prompt), one);
        output.WriteLine($"relL2 {off:E1} from one device");
        Assert.True(off <= 5e-2, $"relL2 {off:E2} from one device");
    }

    [Fact]
    public void ADegreeThatDoesNotDivideTheHeadsIsRefused()
    {
        string path = new NemoChonkSyntheticModelBuilder().Write(Path.Combine(_dir, "refused.gguf"));
        var refusal = Assert.Throws<NotSupportedException>(() => new NemoChonkRuntimeModel(path, BackendType.Cpu, 4, new SimulatedDeviceGroup(4)));
        Assert.Contains("2 delta-product heads", refusal.Message);
    }
}
