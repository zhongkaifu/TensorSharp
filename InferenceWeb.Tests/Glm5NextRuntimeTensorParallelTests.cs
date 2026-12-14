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
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash on the runtime under tensor parallelism and whole-layer stages (stage S8 of docs/design/glm53flash-unified.md,
/// G9): per-rank graphs over simulated device groups on the managed backend (each rank its own allocator; the all-reduces sum
/// the ranks' shares), loopback ranks on ggml_cpu and ggml_metal, the devices of ggml_cuda, held to the one-device runtime on
/// the frozen synthetic fixtures. The KDA and MLA heads split by contiguous blocks (a rank's q, k, v, decay, beta and output
/// gate rows, its conv channels and delta state; its query heads and their absorbed weights), the experts and the dense and
/// shared feed-forwards by width; the hyper-connection mixes, the K = V latent row, the pooled indexer and the router are whole
/// on every rank, so every rank selects the same pools and writes the same caches.
/// <para>A rank's partial products are summed in another order than one device's (each block's output is the sum of the ranks'
/// head or width shares), so the ranks are held to one device by the rules for a reordered sum: the F32 fixture within the
/// lane's F32 bound (max(10 x the lane's legacy uneven-chunking spread, 1e-4), the section 6.1 F32 rule, a chunked prompt being
/// the legacy's own reordered sums), an output where the reordering flips a near-tied pool or expert within twice the frozen
/// legacy lanes' distance there; the Q8_0 fixture's median within the lane's Q8_0 rule and its spikes within allowance Q2; the
/// greedy case teacher-forced on one device's tokens, its own choices equal up to the first near-tie.</para>
/// </summary>
[Collection(Glm5NextRuntimeTensorParallelTests.Serial)]
public sealed class Glm5NextRuntimeTensorParallelTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>Alone: GGML loopback ranks change the process's native tensor-parallel state (its rank backends and count).</summary>
    public const string Serial = "GLM-5.3 Flash runtime tensor parallelism (GGML loopback ranks)";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-tp-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static Glm5NextGoldens.CaseSpec Spec(string name) => Glm5NextGoldens.Cases.Single(c => c.Name == name);

    /// <summary>Runs <paramref name="caseName"/>'s script on the runtime family over <paramref name="tp"/> ranks a stage and
    /// <paramref name="stages"/> whole-layer stages (1 and 1: one device); a greedy or speculative case teacher-forced on
    /// <paramref name="forced"/> where given.</summary>
    private Glm5NextGoldens.Result Run(string caseName, BackendType backend, int tp, int stages = 1, int[] forced = null,
        Action<StandardDecoderModel> inspect = null)
    {
        Glm5NextGoldens.CaseSpec spec = Spec(caseName);
        string path = Glm5NextGoldens.WriteFixture(spec.Fixture, _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));
        // Simulated devices on the managed backend; loopback ranks on ggml-metal / ggml-cpu's one device (the runtime's opt-in);
        // on a GGML GPU backend the model makes the group of its devices.
        var simulated = tp * stages > 1 && backend == BackendType.Cpu ? new SimulatedDeviceGroup(tp * stages) : null;
        using var loopback = tp > 1 && stages == 1 && backend is BackendType.GgmlMetal or BackendType.GgmlCpu
            ? new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(backend == BackendType.GgmlMetal ? GgmlBackendType.Metal : GgmlBackendType.Cpu, tp))
            : null;
        ITensorParallelGroup group = tp > 1 ? (ITensorParallelGroup)simulated ?? loopback : null;
        using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, backend, tp, group, stages);
        var family = Assert.IsType<Glm5NextRuntimeModel>(model);
        Assert.Equal(tp, family.Mesh.TensorParallel);
        Assert.Equal(stages, family.Mesh.Stages);
        if (tp > 1) Assert.True(family.RunsRankGraphs, $"{caseName}: tp {tp} x stages {stages} does not run per-rank graphs");
        Glm5NextGoldens.Result result = forced == null ? spec.Script(model)
            : caseName.EndsWith("/greedy", StringComparison.Ordinal) ? Glm5NextRuntimeGoldensTests.TeacherForcedGreedy(model, forced)
            : Glm5NextRuntimeGoldensTests.TeacherForcedSpec(model, forced);
        Assert.True(family.GraphRuns > 0, "the runtime family ran no graph");
        inspect?.Invoke(family);
        if (tp > 1)
        {
            if (simulated != null && stages == 1) Assert.True(simulated.AllReduceCount > 0, $"{caseName}: the ranks never reduced");
            AssertRankCopiesEqual(caseName, family);
        }
        return result;
    }

    /// <summary>Every rank's copy of the replicated caches (the K = V latent rows, the indexer's [key | gate] rows) is the same
    /// bit for bit: the ranks wrote the same rows and selected the same pools.</summary>
    private static void AssertRankCopiesEqual(string caseName, StandardDecoderModel model)
    {
        Tensor[][] caches = model.KeyCachesForTests;
        int compared = 0;
        for (int entry = 0; entry < caches.Length; entry++)
        {
            Tensor[] ranks = caches[entry];
            if (ranks == null || ranks.Length < 2 || ranks[0] == null) continue;
            byte[] first = Bytes(ranks[0]);
            for (int r = 1; r < ranks.Length; r++)
                Assert.True(first.AsSpan().SequenceEqual(Bytes(ranks[r])), $"{caseName}: rank {r}'s copy of cache entry {entry} differs from rank 0's");
            compared++;
        }
        Assert.True(compared > 0, $"{caseName}: no replicated cache to compare");
    }

    private static byte[] Bytes(Tensor t)
    {
        var bytes = new byte[t.Storage.ByteLength];
        var pin = System.Runtime.InteropServices.GCHandle.Alloc(bytes, System.Runtime.InteropServices.GCHandleType.Pinned);
        try { t.Storage.CopyFromStorage(pin.AddrOfPinnedObject(), 0, bytes.Length); }
        finally { pin.Free(); }
        return bytes;
    }

    /// <summary>One device's run, then the placed run (a greedy or speculative case teacher-forced on one device's record),
    /// held by the class's rules; returns the distances.</summary>
    private double[] Compare(string label, string caseName, BackendType backend, Func<int[], Glm5NextGoldens.Result> placed)
    {
        Glm5NextGoldens.CaseSpec spec = Spec(caseName);
        Glm5NextGoldens.Result one = Run(caseName, backend, 1);
        bool forced = caseName.EndsWith("/greedy", StringComparison.Ordinal) || caseName.EndsWith("/spec-rollback", StringComparison.Ordinal);
        Glm5NextGoldens.Result result = placed(forced ? one.Tokens : null);
        Assert.Equal(one.Outputs.Count, result.Outputs.Count);
        var distances = new double[one.Outputs.Count];
        var maxima = new double[one.Outputs.Count];
        int bitEqual = 0;
        for (int i = 0; i < one.Outputs.Count; i++)
        {
            (distances[i], maxima[i]) = MuseGlimmerGoldens.Distance(one.Outputs[i], result.Outputs[i]);
            if (MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(result.Outputs[i])) bitEqual++;
        }
        double[] sorted = distances.OrderBy(d => d).ToArray();
        double median = sorted[sorted.Length / 2], worst = sorted[^1];
        bool f32 = spec.Fixture == "g5n-f32";
        string lane = Glm5NextGoldens.LaneKey(backend);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{label} on {lane}: {distances.Length} outputs, {bitEqual} bit-equal to one device, median relL2 {median:E2}, worst {worst:E2} " +
            $"(largest difference {maxima.Max():E2}) [{string.Join(" ", distances.Select(d => d.ToString("E1", CultureInfo.InvariantCulture)))}]"));
        if (f32)
        {
            double bound = F32Bound(lane, spec.Fixture);
            double[] flips = Glm5NextRuntimeGoldensTests.LegacySensitivity(caseName, distances.Length);
            for (int i = 0; i < distances.Length; i++)
            {
                double allowed = Math.Max(bound, 2 * flips[i]);
                Assert.True(distances[i] <= allowed && maxima[i] <= allowed,
                    $"{label} output {i}: relL2 {distances[i]:E3}, largest difference {maxima[i]:E3} from one device (bound {bound:E2}; the frozen " +
                    $"legacy lanes' own distance there {flips[i]:E2})");
                if (distances[i] > bound) output.WriteLine($"{label} output {i}: {distances[i]:E2} past {bound:E2}, within twice the frozen lanes' distance there ({flips[i]:E2}: a near-tied flip)");
            }
        }
        else
        {
            double bound = Q8Bound(lane, spec.Fixture);
            int[] spikes = Enumerable.Range(0, distances.Length).Where(i => distances[i] > 4 * bound).ToArray();
            Assert.True(median <= bound, $"{label}: median relL2 {median:E3} from one device (bound {bound:E2})");
            Assert.True(spikes.Length <= Math.Max(2, distances.Length / 10) && worst <= 0.6,
                $"{label}: {spikes.Length} outputs past 4 x {bound:E2}, worst {worst:E3} (allowance Q2: max(2, 10%), none past 0.6)");
        }
        if (one.Tokens != null && caseName.EndsWith("/greedy", StringComparison.Ordinal))
        {
            double tie = 2 * (f32 ? F32Bound(lane, spec.Fixture) : Q8Bound(lane, spec.Fixture)) * one.Outputs.Max(o => o.Max(Math.Abs));
            for (int i = 0; i < one.Tokens.Length; i++)
            {
                int ours = Glm5NextGoldens.ArgMax(result.Outputs[i]);
                if (ours == one.Tokens[i]) continue;
                float[] at = one.Outputs[i];
                int rank = at.Count(v => v > at[ours]);
                output.WriteLine($"{label}: greedy equal for {i} tokens, then {ours} for {one.Tokens[i]} (rank {rank}, {at[one.Tokens[i]] - at[ours]:F4} below; near-tie bound {tie:F4})");
                Assert.True(rank < 4 && at[one.Tokens[i]] - at[ours] < tie, $"{label}: greedy parts at step {i}, not at a near-tie");
                break;
            }
        }
        return distances;
    }

    /// <summary>The section 6.1 F32 bound of a lane: max(10 x its legacy uneven-chunking spread, 1e-4).</summary>
    private static double F32Bound(string lane, string fixture)
        => Math.Max(10 * Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(lane, fixture), 1e-4);

    /// <summary>
    /// The Q8_0 median bound of a reordered sum on a lane: max(its legacy uneven-chunking spread, the frozen legacy's own two
    /// implementations' dense-regime distance on the Q8_0 fixture). A Q8_0 lane quantizes the activations a product reads, so a
    /// last-bit difference upstream (a rank's partial summed in another order) moves the logits by the quantization step: the
    /// runtime's ranks sit 2e-7 from one device on the F32 fixture and 3.1e-3..4.8e-3 on the Q8_0 one on the managed backend
    /// (M5 Pro), as the frozen legacy's managed and ggml_cpu lanes sit 7.9e-3..8.7e-3 apart in the dense regime (S2's allowance
    /// Q1 evidence). The section 6.1 floor of 1e-3 holds only an op-for-op copy of one device's arithmetic.
    /// </summary>
    private static double Q8Bound(string lane, string fixture)
        => Math.Max(Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(lane, fixture), Glm5NextRuntimeGoldensTests.LegacyDenseCrossSpread(fixture));

    // ---------------------------------------------------------------- tensor parallelism == one device

    /// <summary>--tp 2 on the managed backend answers as one device within the rules for a reordered sum (the class summary),
    /// through the dense case, the long prompt past the selection's budget in one call and in uneven calls, greedy decoding and
    /// the speculative rollback script (the KDA commit on every rank's states).</summary>
    [Theory]
    [InlineData("g5n-f32/decode")]
    [InlineData("g5n-f32/sparse")]
    [InlineData("g5n-f32/steps-uneven")]
    [InlineData("g5n-f32/greedy")]
    [InlineData("g5n-f32/spec-rollback")]
    [InlineData("g5n/decode")]
    [InlineData("g5n/sparse")]
    [InlineData("g5n/greedy")]
    [InlineData("g5n/spec-rollback")]
    public void RanksMatchOneDeviceOnTheManagedBackend(string caseName)
        => Compare($"{caseName} tp 2", caseName, BackendType.Cpu, forced => Run(caseName, BackendType.Cpu, 2, forced: forced));

    /// <summary>The hybrid (2 whole-layer stages of 2 ranks) on the managed backend, by the same rules.</summary>
    [Theory]
    [InlineData("g5n-f32/sparse")]
    [InlineData("g5n/spec-rollback")]
    public void HybridMatchesOneDeviceOnTheManagedBackend(string caseName)
        => Compare($"{caseName} 2 stages x tp 2", caseName, BackendType.Cpu, forced => Run(caseName, BackendType.Cpu, 2, stages: 2, forced: forced));

    /// <summary>Loopback ranks on ggml-cpu's one device (every sum through host memory) answer as one device by the rules.</summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n-f32/decode")]
    [InlineData("g5n-f32/sparse")]
    [InlineData("g5n/sparse")]
    [InlineData("g5n/greedy")]
    [InlineData("g5n/spec-rollback")]
    public void RanksMatchOneDeviceOnGgmlCpuLoopbackRanks(string caseName)
        => Compare($"{caseName} tp 2", caseName, BackendType.GgmlCpu, forced => Run(caseName, BackendType.GgmlCpu, 2, forced: forced));

    /// <summary>Loopback ranks on ggml-metal's one device answer as one device by the rules.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("g5n-f32/sparse")]
    [InlineData("g5n/sparse")]
    [InlineData("g5n/spec-rollback")]
    public void RanksMatchOneDeviceOnGgmlMetalLoopbackRanks(string caseName)
        => Compare($"{caseName} tp 2", caseName, BackendType.GgmlMetal, forced => Run(caseName, BackendType.GgmlMetal, 2, forced: forced));

    /// <summary>The ranks' expert stacks are cut when they are uploaded, one at a time (each built, uploaded to its rank's device
    /// and released before the next is built), not every layer's at once while the weights are sharded (GLM-5.3 Flash UD-Q3_K_XL
    /// at --tp 4: the whole routed experts, 125 GiB, in host memory before the first upload); the outputs are those of a
    /// load that built them all first.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void RankExpertStacksAreBuiltOneAtATimeOnGgmlMetalLoopbackRanks() => RankExpertStacksOneAtATime(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void RankExpertStacksAreBuiltOneAtATimeOnGgmlCuda() => RankExpertStacksOneAtATime(BackendType.GgmlCuda);

    private void RankExpertStacksOneAtATime(BackendType backend)
    {
        int held = -1;
        var placed = Run("g5n/decode", backend, 2, inspect: m => held = m.RankStacksHeldForTests);
        Assert.Equal(1, held);
        output.WriteLine($"{backend}: at most {held} rank expert stack held host bytes while the residency built them; {placed.Outputs.Count} outputs");
    }

    /// <summary>--tp 2 and --layer-split 2 over ggml_cuda's devices answer as one device by the rules.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("g5n-f32/sparse", 2, 1)]
    [InlineData("g5n/sparse", 2, 1)]
    [InlineData("g5n/greedy", 2, 1)]
    [InlineData("g5n/spec-rollback", 2, 1)]
    [InlineData("g5n-f32/sparse", 1, 2)]
    [InlineData("g5n/spec-rollback", 1, 2)]
    public void PlacementsMatchOneDeviceOnGgmlCuda(string caseName, int tp, int stages)
        => Compare($"{caseName} tp {tp} x {stages} stages", caseName, BackendType.GgmlCuda,
            forced => Run(caseName, BackendType.GgmlCuda, tp, stages, forced: forced));

    /// <summary>The hybrid over four ggml_cuda devices (2 whole-layer stages of 2 ranks) answers as one device by the rules.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 4)]
    [InlineData("g5n/sparse")]
    public void HybridMatchesOneDeviceOnGgmlCuda(string caseName)
        => Compare($"{caseName} 2 stages x tp 2", caseName, BackendType.GgmlCuda, forced => Run(caseName, BackendType.GgmlCuda, 2, stages: 2, forced: forced));

    /// <summary>The legacy's own placement spread on ggml_cuda's devices (Bench; run on the VM to record it, goes with the legacy):
    /// its native executor at --tp 2 and --layer-split 2 against itself on one device, by the same measures.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("g5n-f32/sparse", 2, 1)]
    [InlineData("g5n-f32/decode", 2, 1)]
    [InlineData("g5n/sparse", 2, 1)]
    [InlineData("g5n/greedy", 2, 1)]
    [InlineData("g5n/spec-rollback", 2, 1)]
    [InlineData("g5n-f32/sparse", 1, 2)]
    [InlineData("g5n/sparse", 1, 2)]
    [InlineData("g5n/spec-rollback", 1, 2)]
    public void LegacyPlacementSpreadOnGgmlCuda(string caseName, int tp, int stages)
    {
        Glm5NextGoldens.CaseSpec spec = Spec(caseName);
        Glm5NextGoldens.Result Legacy(int t, int s)
        {
            string path = Glm5NextGoldens.WriteFixture(spec.Fixture, _dir);
            using ModelBase model = ModelBase.Create(path, BackendType.GgmlCuda, tpDegree: t, layerSplitDegree: s);
            Assert.IsType<GlmDsaModel>(model);
            return spec.Script(model);
        }
        Glm5NextGoldens.Result one = Legacy(1, 1), placed = Legacy(tp, stages);
        int count = Math.Min(one.Outputs.Count, placed.Outputs.Count);
        var d = Enumerable.Range(0, count).Select(i => MuseGlimmerGoldens.Distance(one.Outputs[i], placed.Outputs[i])).ToArray();
        int bitEqual = Enumerable.Range(0, count).Count(i => MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(placed.Outputs[i]));
        double[] sorted = d.Select(x => x.RelL2).OrderBy(x => x).ToArray();
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"legacy {caseName} tp {tp} x {stages} stages vs one device (ggml_cuda): {count} outputs ({one.Outputs.Count} / {placed.Outputs.Count}), " +
            $"{bitEqual} bit-equal, median relL2 {sorted[sorted.Length / 2]:E2}, worst {sorted[^1]:E2}, largest difference {d.Max(x => x.RelMax):E2}; " +
            $"tokens {(one.Tokens == null ? "-" : one.Tokens.SequenceEqual(placed.Tokens) ? "equal" : "differ")} " +
            $"[{string.Join(" ", d.Select(x => x.RelL2.ToString("E1", CultureInfo.InvariantCulture)))}]"));
    }

    /// <summary>The weights each rank holds: its heads' rows of every per-head KDA weight and constant and of the MLA query and
    /// absorbed weights, its input columns of both output projections; the indexer, the hyper-connection mixes, the low-rank
    /// projections and the router whole.</summary>
    [Fact]
    public void EachRankHoldsItsHeadsAndTheReplicatedWeightsWhole()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        var group = new SimulatedDeviceGroup(2);
        using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 2, group);
        var family = Assert.IsType<Glm5NextRuntimeModel>(model);
        Assert.True(family.RunsRankGraphs);
        foreach (string sharded in new[]
        {
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.ssm_f_b.weight", "blk.0.ssm_beta.weight",
            "blk.0.ssm_g_b.weight", "blk.0.ssm_dt.bias", "blk.0.ssm_a", "blk.0.attn_output.weight",
            "blk.1.attn_q_b.weight", "blk.1.attn_k_b.weight", "blk.1.attn_v_b.weight", "blk.1.attn_output.weight",
        })
            Assert.True(family.WeightResidencyForTests(sharded) is (true, false), $"{sharded} is not split over the ranks");
        foreach (string whole in new[]
        {
            "blk.0.ssm_f_a.weight", "blk.0.ssm_g_a.weight", "blk.0.ssm_norm.weight", "blk.0.hc_attn_fn.weight",
            "blk.1.attn_q_a.weight", "blk.1.attn_kv_a_mqa.weight", "blk.1.indexer.attn_q_b.weight", "blk.1.indexer.attn_k.weight",
            "blk.1.indexer.proj.weight", "blk.1.indexer_compressor_gate.weight", "blk.1.indexer_compressor_ape.weight",
            "blk.1.ffn_gate_inp.weight",
        })
            Assert.True(family.WeightResidencyForTests(whole) is (false, true), $"{whole} is not whole on every rank");
    }

    /// <summary>Tensor parallelism beside host experts is refused at load, naming the alternatives (the family lowers only as
    /// graphs, and per-rank graphs do not serve host-offloaded experts; the legacy ran them through its combined scheduler).</summary>
    [Fact]
    public void RanksBesideHostExpertsAreRefusedAtLoad()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using IDisposable hosted = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        var ex = Assert.Throws<NotSupportedException>(() =>
        {
            using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 2, new SimulatedDeviceGroup(2));
        });
        Assert.Contains("--n-cpu-moe", ex.Message);
        output.WriteLine(ex.Message);
    }

    /// <summary>A degree that does not divide the heads is refused at load, naming them.</summary>
    [Fact]
    public void ADegreeThatDoesNotDivideTheHeadsIsRefused()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        var ex = Assert.Throws<NotSupportedException>(() =>
        {
            using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 4, new SimulatedDeviceGroup(4));
        });
        Assert.Contains("attention heads", ex.Message);
        output.WriteLine(ex.Message);
    }
}
