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
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// DeepSeek V4.1 on the runtime under tensor parallelism (stage S8 of docs/design/deepseek-unified.md, G12): per-rank graphs
/// over simulated device groups on the managed backend (each rank its own allocator; the all-reduces sum the ranks' shares),
/// held to the one-device runtime on the synthetic fixtures. The query heads and the grouped output projection's groups split;
/// the attention output and the routed and shared experts take the gathered layout (each rank's rows of their products over
/// gathered inputs: no product split along its reduction); the hyper-connections, the K=V head, the compressors, the indexer
/// (and the candidate filter and Engram) run whole on every rank. So on the managed backend the ranks answer as one device
/// bit for bit (--tp 2 and 4, the hybrid, YOCO on the ranks), and every rank's copy of the caches is the same.
/// <para>On ggml_cuda a product's kernel may follow the rows it computes (a shard has fewer output rows): there the rules for a
/// reordered sum hold the ranks (F32 1.8e-2, the widest F32 distance between two of the legacy's own
/// implementations, S3 allowance 5; Q8_0 the 3e-2 median and at most max(2, 10%) flips, none past 0.6; a greedy case
/// teacher-forced on the one device's tokens, its own choices equal up to the first near-tie (rank under 4, within 2 x 3e-2 x
/// the largest logit) or flip), and the bit-equal outputs are reported.</para>
/// </summary>
[Collection(DeepSeekRuntimeTensorParallelTests.Serial)]
public sealed class DeepSeekRuntimeTensorParallelTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>Alone: GGML loopback ranks change the process's native tensor-parallel state (its rank backends and count).</summary>
    public const string Serial = "DeepSeek runtime tensor parallelism (GGML loopback ranks)";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv4-tp-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The fixture of <paramref name="fixture"/> with <paramref name="groups"/> output groups (the frozen fixtures have
    /// 2: 4 ranks need a group a head).</summary>
    private string WriteFixture(string fixture, int groups)
    {
        if (groups == 2) return DeepSeekGoldens.WriteFixture(fixture, _dir);
        bool quantized = !fixture.EndsWith("-f32", StringComparison.Ordinal);
        return Dsv41PrefillSplitFixture.Write(_dir, DeepSeekGoldens.V41OutputGain, quantized, outputGroups: groups,
            geometry: fixture.StartsWith("v41-hybspan", StringComparison.Ordinal) ? Dsv41PrefillSplitFixture.Geometry.HybridSpan : null);
    }

    /// <summary>Runs <paramref name="caseName"/>'s script on the runtime family over <paramref name="tp"/> simulated ranks a stage
    /// and <paramref name="stages"/> whole-layer stages (1 and 1: one device).</summary>
    private DeepSeekGoldens.Result Run(string caseName, BackendType backend, int tp, int stages = 1, bool yoco = false, int groups = 2,
        Action<StandardDecoderModel> inspect = null, bool? engramOnHost = null, int[] forced = null, int cut = 0, string fixture = null)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        Directory.CreateDirectory(_dir);
        string path = WriteFixture(fixture ?? spec.Fixture, groups);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        Assert.True(DeepSeekGoldens.IsV41(spec.Fixture), $"{caseName}: V4.1 cases only (V4 left the project)");
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = yoco ? null : 0;
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = engramOnHost;
        ModelBase.StageCutsForTests.Value = cut > 0 ? layer => layer == cut : null;
        try
        {
            // Simulated devices on the managed backend; loopback ranks on ggml-metal / ggml-cpu's one device (the runtime's
            // opt-in); on a GGML GPU backend the session makes the group of its devices.
            var group = tp * stages > 1 && backend == BackendType.Cpu ? new SimulatedDeviceGroup(tp * stages) : null;
            using var loopback = tp > 1 && stages == 1 && backend is BackendType.GgmlMetal or BackendType.GgmlCpu
                ? new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(backend == BackendType.GgmlMetal ? GgmlBackendType.Metal : GgmlBackendType.Cpu, tp))
                : null;
            ITensorParallelGroup tpGroup = tp > 1 ? (ITensorParallelGroup)group ?? loopback : null;
            using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(path, backend, tp, tpGroup, stages);
            var family = (StandardDecoderModel)model;
            Assert.Equal(tp, family.Mesh.TensorParallel);
            Assert.Equal(stages, family.Mesh.Stages);
            if (cut > 0) Assert.True(family.Mesh.StageOf(cut - 1) == 0 && family.Mesh.StageOf(cut) == 1, $"{caseName}: the stages do not start at layer {cut}");
            if (tp > 1) Assert.True(family.RunsRankGraphs, $"{caseName}: tp {tp} x stages {stages} does not run per-rank graphs");
            DeepSeekGoldens.Result result = forced != null ? DeepSeek4RuntimeGoldensTests.TeacherForcedGreedy(model, forced) : spec.Script(model);
            inspect?.Invoke(family);
            if (tp > 1 && (group != null || loopback != null))
            {
                // (A hybrid's stages reduce over subgroups of the group, which count their own.)
                if (group != null && stages == 1) Assert.True(group.AllReduceCount > 0, $"{caseName}: the ranks never reduced");
                AssertRankCopiesEqual(caseName, family);
            }
            return result;
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null;
            ModelBase.StageCutsForTests.Value = null;
        }
    }

    /// <summary>Every rank's copy of the replicated caches (the raw rings, the compressed and indexer caches) is the same bit for
    /// bit: the ranks selected the same rows.</summary>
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

    /// <summary>The F32 fixtures: one device to the F32 rounding of the reordered sums (V4.1's cache rounding amplifies it).
    /// Q8_0: the median within 3e-2, at most max(2, 10%) flip spikes, none past 0.6; greedy tokens equal.</summary>
    private void AssertWithinTheRules(string label, DeepSeekGoldens.Result one, DeepSeekGoldens.Result placed, bool f32)
    {
        Assert.Equal(one.Outputs.Count, placed.Outputs.Count);
        var distances = new double[one.Outputs.Count];
        int bitEqual = 0;
        for (int i = 0; i < one.Outputs.Count; i++)
        {
            distances[i] = MuseGlimmerGoldens.Distance(one.Outputs[i], placed.Outputs[i]).RelL2;
            if (MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(placed.Outputs[i])) bitEqual++;
        }
        double[] sorted = distances.OrderBy(d => d).ToArray();
        double median = sorted[sorted.Length / 2], worst = sorted[^1];
        output.WriteLine($"{label}: {distances.Length} outputs, {bitEqual} bit-equal to one device, median relL2 {median:E2}, worst {worst:E2} " +
            $"[{string.Join(" ", distances.Select(d => d.ToString("E1")))}]");
        if (f32)
        {
            Assert.True(worst <= F32Bound, $"{label}: worst relL2 {worst:E3} from one device (F32 bound {F32Bound:E1})");
        }
        else
        {
            int[] spikes = Enumerable.Range(0, distances.Length).Where(i => distances[i] > Q8Bound).ToArray();
            Assert.True(median <= Q8Bound, $"{label}: median relL2 {median:E3} from one device (bound {Q8Bound:E1})");
            Assert.True(spikes.Length <= Math.Max(2, distances.Length / 10) && worst <= 0.6,
                $"{label}: {spikes.Length} outputs past {Q8Bound:E1}, worst {worst:E3} (allowance: max(2, 10%) flips, none past 0.6)");
        }
        if (one.Tokens == null) return;
        // The placed run is teacher-forced on the one device's tokens: its own choice at each step equal up to the first
        // near-tie of the one device's logits.
        double tie = 2 * Q8Bound * one.Outputs.Max(o => o.Max(Math.Abs));
        for (int i = 0; i < one.Tokens.Length; i++)
        {
            int ours = DeepSeekGoldens.ArgMax(placed.Outputs[i]);
            if (ours == one.Tokens[i]) continue;
            float[] at = one.Outputs[i];
            int rank = at.Count(v => v > at[ours]);
            bool flip = !f32 && distances[i] > Q8Bound;   // a router or indexer pick flipped inside the network (a spike, counted above)
            output.WriteLine($"{label}: greedy equal for {i} tokens, then {ours} for {one.Tokens[i]} (rank {rank}, {at[one.Tokens[i]] - at[ours]:F4} " +
                $"below; near-tie bound {tie:F4}{(flip ? $"; a flip inside the network, relL2 {distances[i]:E2}" : "")})");
            Assert.True(flip || (rank < 4 && at[one.Tokens[i]] - at[ours] < tie), $"{label}: greedy parts at step {i}, not at a near-tie or a flip");
            return;
        }
        output.WriteLine($"{label}: greedy {one.Tokens.Length}/{one.Tokens.Length} tokens equal");
    }

    private const double F32Bound = 1.8e-2, Q8Bound = 3e-2;

    /// <summary>One device's run, then the placed run (a greedy case teacher-forced on the one device's tokens), judged by the
    /// class's rules.</summary>
    private void Compare(string label, string caseName, Func<int[], DeepSeekGoldens.Result> one, Func<int[], DeepSeekGoldens.Result> placed,
        bool bitForBit = false)
    {
        var reference = one(null);
        var result = placed(caseName.EndsWith("/greedy", StringComparison.Ordinal) ? reference.Tokens : null);
        if (bitForBit)
        {
            Assert.Equal(reference.Outputs.Count, result.Outputs.Count);
            for (int i = 0; i < reference.Outputs.Count; i++)
                Assert.True(MuseGlimmerGoldens.Sha(reference.Outputs[i]) == MuseGlimmerGoldens.Sha(result.Outputs[i]),
                    $"{label} output {i}: {MuseGlimmerGoldens.Distance(reference.Outputs[i], result.Outputs[i]).RelL2:E3} from one device");
            output.WriteLine($"{label}: {reference.Outputs.Count} outputs bit-equal to one device");
            return;
        }
        AssertWithinTheRules(label, reference, result, caseName.Contains("-f32"));
    }

    // ---------------------------------------------------------------- tensor parallelism == one device

    /// <summary>--tp 2 and --tp 4 on the managed backend answer as one device within the rules for a reordered sum (the class
    /// summary). Four ranks need a group a head: the 4-group fixture (each rank one head and its group).</summary>
    [Theory]
    [InlineData("v41-f32/decode", 2, 2)]
    [InlineData("v41/decode", 2, 2)]
    [InlineData("v41/sparse", 2, 2)]
    [InlineData("v41/greedy", 2, 2)]
    [InlineData("v41-f32/sparse", 4, 4)]
    [InlineData("v41/decode", 4, 4)]
    public void RanksMatchOneDeviceOnTheManagedBackend(string caseName, int tp, int groups)
    {
        Compare($"{caseName} tp {tp} (groups {groups})", caseName, f => Run(caseName, BackendType.Cpu, 1, groups: groups, forced: f),
            f => Run(caseName, BackendType.Cpu, tp, groups: groups, forced: f), bitForBit: true);
    }

    /// <summary>The ranks answer as one device with x86's narrow dot threshold (64: a rank's 64 rows of a 256-row product would
    /// take the dot path where one device's whole product takes the packed tile): each rank's product says the whole product's
    /// rows (GraphOp.MulMat's RowShareOf) and takes its path. On an ARM64 host the threshold is 7, so the case above passes there
    /// without the share; linux-x64 runs it at 64.</summary>
    [Theory]
    [InlineData("v41-f32/sparse", 4, 4)]
    [InlineData("v41-f32/decode", 2, 2)]
    public void RanksMatchOneDeviceWithX86sNarrowProducts(string caseName, int tp, int groups)
    {
        using var x86 = CpuSgemmRowShareTests.X86NarrowDot();
        Compare($"{caseName} tp {tp} (groups {groups}) at x86's narrow dot threshold", caseName,
            f => Run(caseName, BackendType.Cpu, 1, groups: groups, forced: f),
            f => Run(caseName, BackendType.Cpu, tp, groups: groups, forced: f), bitForBit: true);
    }

    /// <summary>YOCO (V4.1's row replay) runs on the ranks as on one device: every rank cuts its rows at the replay layer alike
    /// (the long prompt's steps are cut, as one device's).</summary>
    [Theory]
    [InlineData("v41-f32/sparse")]
    [InlineData("v41/sparse")]
    [InlineData("v41/steps-uneven")]
    public void RanksRunTheRowReplayAsOneDevice(string caseName)
    {
        int cutsOne = 0, cutsRanks = 0;
        Compare($"{caseName}@yoco tp 2", caseName, f => Run(caseName, BackendType.Cpu, 1, yoco: true, inspect: m => cutsOne = m.ReplayCutSteps, forced: f),
            f => Run(caseName, BackendType.Cpu, 2, yoco: true, inspect: m => cutsRanks = m.ReplayCutSteps, forced: f), bitForBit: true);
        output.WriteLine($"replay cuts: one device {cutsOne}, ranks {cutsRanks} (each rank's step counts)");
        Assert.True(cutsOne > 0 && cutsRanks >= cutsOne, $"{caseName}: the ranks cut {cutsRanks} steps, one device {cutsOne}");
    }

    /// <summary>The hybrid (--tp 2 --layer-split 2) on four simulated devices: each whole-layer stage runs its layers as per-rank
    /// graphs over its pair; V4.1's stage carry (delayed gates, a crossing index group's queries) and stage extra (the KV sources'
    /// rows for the later stage's mirrors) pass from stage to stage, and YOCO cuts inside the replay layer's stage.</summary>
    [Theory]
    [InlineData("v41-f32/decode", false)]
    [InlineData("v41/sparse", false)]
    [InlineData("v41/sparse", true)]
    public void HybridMatchesOneDeviceOnTheManagedBackend(string caseName, bool yoco)
    {
        Compare($"{caseName}{(yoco ? "@yoco" : "")} tp 2 x stages 2", caseName, f => Run(caseName, BackendType.Cpu, 1, yoco: yoco, forced: f),
            f => Run(caseName, BackendType.Cpu, 2, stages: 2, yoco: yoco, forced: f), bitForBit: true);
    }

    /// <summary>A whole-layer stage cut inside every span a later stage reads, as the 1017's --layer-split 2 --tp 2 cut at layer
    /// 22 (inside YOCO's replay of layers 20..39, KV-source group 20, index group 20's readers 20..23 and layer 20's candidate
    /// mask read by indexers 24..36), which sampled other tokens than --tp 4. On the hybspan fixture (the 1017's last group in
    /// miniature: KV source 3 read by 3..6, index source 3 by 3..4, the candidate mask of 3 by indexers 5 and 6, YOCO replaying
    /// 3..6) the cut at layer 4 falls inside all of them; on the plain fixture the cuts at 2 (KV group 1, index group 1) and 4
    /// (KV group 3, the replay, the mask). The hybrid (tp 2) and the layer split alone (tp 1), each against one device bit for
    /// bit (StageCutsForTests places the cut).</summary>
    [Theory]
    [InlineData("v41-f32/decode", 2, true, 4, true)]
    [InlineData("v41-f32/decode", 1, true, 4, true)]
    [InlineData("v41-f32/decode", 2, false, 4, true)]
    [InlineData("v41/decode", 2, true, 4, true)]
    [InlineData("v41/greedy", 2, true, 4, true)]
    [InlineData("v41-f32/decode", 2, true, 5, true)]
    [InlineData("v41-f32/decode", 2, true, 4, false)]
    [InlineData("v41-f32/decode", 1, true, 4, false)]
    [InlineData("v41-f32/decode", 2, true, 2, false)]
    [InlineData("v41/decode", 2, true, 4, false)]
    public void ACutInsideTheSpansALaterStageReadsMatchesOneDevice(string caseName, int tp, bool yoco, int cut, bool span)
    {
        string fixture = span ? DeepSeek4RuntimeGoldensTests.Spec(caseName).Fixture.Replace("v41", "v41-hybspan") : null;
        Compare($"{caseName}{(span ? " (hybspan)" : "")}{(yoco ? "@yoco" : "")} tp {tp} x stages 2 cut at {cut}", caseName,
            f => Run(caseName, BackendType.Cpu, 1, yoco: yoco, forced: f, fixture: fixture),
            f => Run(caseName, BackendType.Cpu, tp, stages: 2, yoco: yoco, forced: f, cut: cut, fixture: fixture), bitForBit: true);
    }

    /// <summary>
    /// Engram under tensor parallelism (design D6): a device-gathered table split by rows over the ranks, each rank gathering
    /// the rows it holds and zeros for the others, the shares summed, answers as the host-gathered rows every rank reads whole,
    /// bit for bit (one value and zeros sum exactly); the table is held in shares, never whole on a rank.
    /// </summary>
    [Theory]
    [InlineData("v41/decode", 2)]
    [InlineData("v41-f32/sparse", 2)]
    [InlineData("v41/decode", 4)]
    public void EngramRowSharesAnswerAsTheWholeTable(string caseName, int tp)
    {
        int groups = tp == 4 ? 4 : 2;
        string table = Dsv41EngramData.TableName(1);
        (bool Sharded, bool Whole) residency = default;
        var shared = Run(caseName, BackendType.Cpu, tp, groups: groups, engramOnHost: false, inspect: m => residency = m.WeightResidencyForTests(table));
        Assert.True(residency.Sharded && !residency.Whole, $"{caseName} tp {tp}: the Engram table is not held in row shares ({residency})");
        var host = Run(caseName, BackendType.Cpu, tp, groups: groups, engramOnHost: true);
        for (int i = 0; i < host.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(host.Outputs[i]) == MuseGlimmerGoldens.Sha(shared.Outputs[i]),
                $"{caseName} tp {tp} output {i}: the row-shared table answers {MuseGlimmerGoldens.Distance(host.Outputs[i], shared.Outputs[i]).RelL2:E3} from the whole one");
        output.WriteLine($"{caseName} tp {tp}: {host.Outputs.Count} outputs bit-equal with the Engram table in row shares and gathered whole on the host");
    }

    // ---------------------------------------------------------------- DSpark beside the ranks

    /// <summary>
    /// The V4.1 DSpark drafter beside --tp 2 on the managed backend: the drafter runs as one device's programs on the first
    /// rank (its rings and weights whole there; the verify steps' lead rank writes its taps), and speculative greedy is plain
    /// greedy: the block drafter's stream and the trunk's scripted verify and rewind (as DeepSeekRuntimeDsparkTests holds on
    /// one device, by the managed lane's near-tie allowance), and the ranks still answer as one device.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DsparkBesideTheRanksIsPlainGreedyOnTheManagedBackend(bool yoco)
    {
        const string fixture = "v41-dflash", layout = DeepSeekGoldens.DflashDrafter;
        string label = $"{fixture}+{layout} {(yoco ? "yoco" : "exact")} tp 2";
        StandardDecoderModel Make(string drafter, int tp)
        {
            string dir = Path.Combine(_dir, "dspark");
            Directory.CreateDirectory(dir);
            string path = DeepSeekGoldens.WriteFixture(fixture, Path.Combine(dir, fixture));
            string draft = drafter == null ? null : DeepSeekGoldens.WriteDrafter(Path.Combine(dir, drafter), drafter);
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = yoco ? null : 0;
            try
            {
                var model = (StandardDecoderModel)DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu, tp,
                    tp > 1 ? new SimulatedDeviceGroup(tp) : null, 1, draftModelPath: draft);
                if (tp > 1) Assert.True(model.RunsRankGraphs, $"{label}: the ranks do not run per-rank graphs");
                if (draft != null) Assert.True(((ISpeculativeModel)model).HasDraftHead, $"{label}: the drafter did not attach");
                return model;
            }
            finally
            {
                DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            }
        }
        int[] prompt = DeepSeekGoldens.Tokens(22, 0x1000u + 7919u);
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(() => Make(layout, 2), label, maxNew: 24, tieTolerance: 0.1,
            reference: () => Make(null, 1), prompt: prompt);
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => Make(layout, 2), label + " scripted", maxNew: 24, tieTolerance: 0.1,
            reference: () => Make(null, 1));
        output.WriteLine($"{label}: speculative greedy on the ranks equals plain greedy on one device (block drafter and scripted drafts)");
    }

    // ---------------------------------------------------------------- GGML loopback ranks (the Mac's one device)

    /// <summary>--tp 2 / 4 as per-rank graphs over ggml-cpu's loopback ranks (GgmlContext.CreateLoopback: each rank a backend
    /// instance on the one device, every sum through host memory) against one device of the same backend, by the class's rules:
    /// the GGML graph builder's shapes and the ranked runs' segments and sums on the Mac, before a GPU box runs them.
    /// <paramref name="exactRows"/>: the programs take a GGML GPU backend's exact float rows (their reshapes by the columns:
    /// the vocabulary-split head once reshaped its last rows by the step's rows, ggml_reshape_3d's assert on ggml_cuda).
    /// ggml-metal's loopback ranks cannot run V4.1's ranked graphs: its QuantRound and PoolMax1d nodes run in a ranked graph on
    /// ggml_cuda only.</summary>
    // (ggml-cpu's loopback ranks share the machine's cores: a long prompt or four ranks took 10 minutes on a busy Mac; the
    // managed ranks cover those cases bit for bit.)
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v41-f32/decode", 2, 2, true)]
    [InlineData("v41/decode", 2, 2, true)]
    [InlineData("v41/greedy", 2, 2, false)]
    public void RanksMatchOneDeviceOnGgmlCpuLoopbackRanks(string caseName, int tp, int groups, bool exactRows)
    {
        StandardDecoderModel.ExactFloatProductsForTests.Value = exactRows;
        try
        {
            Compare($"{caseName} tp {tp} (groups {groups}){(exactRows ? " exact rows" : "")} on ggml_cpu loopback ranks", caseName,
                f => Run(caseName, BackendType.GgmlCpu, 1, groups: groups, forced: f),
                f => Run(caseName, BackendType.GgmlCpu, tp, groups: groups, forced: f));
        }
        finally { StandardDecoderModel.ExactFloatProductsForTests.Value = false; }
    }

    // ---------------------------------------------------------------- ggml_cuda (the VM's 4 GPUs)

    /// <summary>--tp 2 / 4 on ggml_cuda's per-rank graphs (the ranks' plans run together, the partials summed on the devices or
    /// through host staging) against one GPU, by the same rules.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, "v41-f32/decode", 2, 2)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, "v41/sparse", 2, 2)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, "v41/greedy", 2, 2)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41/decode", 4, 4)]
    public void RanksMatchOneDeviceOnGgmlCuda(string caseName, int tp, int groups)
        => Compare($"{caseName} tp {tp} (groups {groups}) on ggml_cuda", caseName, f => Run(caseName, BackendType.GgmlCuda, 1, groups: groups, forced: f),
            f => Run(caseName, BackendType.GgmlCuda, tp, groups: groups, forced: f));

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("v41/sparse")]
    [InlineData("v41/steps-uneven")]
    public void RanksRunTheRowReplayAsOneDeviceOnGgmlCuda(string caseName)
        => Compare($"{caseName}@yoco tp 2 on ggml_cuda", caseName, f => Run(caseName, BackendType.GgmlCuda, 1, yoco: true, forced: f),
            f => Run(caseName, BackendType.GgmlCuda, 2, yoco: true, forced: f));

    [GgmlTheory(BackendType.GgmlCuda, Devices = 4)]
    [InlineData("v41/sparse", true)]
    public void HybridMatchesOneDeviceOnGgmlCuda(string caseName, bool yoco)
        => Compare($"{caseName}{(yoco ? "@yoco" : "")} tp 2 x stages 2 on ggml_cuda", caseName, f => Run(caseName, BackendType.GgmlCuda, 1, yoco: yoco, forced: f),
            f => Run(caseName, BackendType.GgmlCuda, 2, stages: 2, yoco: yoco, forced: f));

    /// <summary>
    /// A family other than GLM-5.3 Flash: the file-loader residency's rank expert stacks assembled from pieces of the model file
    /// (the gathered layout's output rows of every expert) are byte for byte the copies the host-cut path writes, every rank's,
    /// and the load answers the same, bit for bit.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void RankWeightsFromFilePiecesAreTheHostCutBytesOnGgmlCuda()
    {
        Dictionary<(string Name, int Device), string> pieced = null, hostCut = null;
        int stacks = 0;
        var fromPieces = Run("v41/sparse", BackendType.GgmlCuda, 2, inspect: m =>
        {
            pieced = RankWeightCopies.Hashes(m);
            stacks = m.RankStacksFromFilePiecesForTests;
        });
        StandardDecoderModel.FilePiecesForTests.Value = false;
        DeepSeekGoldens.Result fromHost;
        try
        {
            fromHost = Run("v41/sparse", BackendType.GgmlCuda, 2, inspect: m => hostCut = RankWeightCopies.Hashes(m));
        }
        finally
        {
            StandardDecoderModel.FilePiecesForTests.Value = null;
        }
        Assert.True(stacks > 0, "no stacked expert weight came from file pieces");
        RankWeightCopies.AssertEqual(hostCut, pieced, output, "DeepSeek V4.1 tp 2 on ggml_cuda: file pieces against the host cut");
        Assert.Equal(fromHost.Outputs.Count, fromPieces.Outputs.Count);
        for (int i = 0; i < fromHost.Outputs.Count; i++)
            Assert.True(fromHost.Outputs[i].AsSpan().SequenceEqual(fromPieces.Outputs[i]), $"output {i} differs");
        output.WriteLine($"{stacks} stacked expert weights from file pieces; {fromPieces.Outputs.Count} outputs bit for bit");
    }

    /// <summary>Per-rank graphs whose weights cannot fit a device are refused at load, before any weight is uploaded, naming the
    /// placement and the short device (the 1017 as --layer-split 2 --tp 2 had aborted part way through its preload); with room
    /// on every device the same load is not refused. The devices' memory comes from the seam.</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void RankGraphWeightsThatCannotFitAreRefusedAtLoad()
    {
        string path = WriteFixture("v41", 2);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        const long GiB = 1L << 30;
        try
        {
            StandardDecoderModel.DeviceMemoryForTests.Value = d => d == 1 ? (64L << 10, 48 * GiB) : (40 * GiB, 48 * GiB);
            var refused = Assert.Throws<ModelLoadRefusedException>(() => DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.GgmlCuda, 2, null, 1).Dispose());
            output.WriteLine(refused.Message);
            Assert.Contains("--tp 2 does not fit", refused.Message);
            Assert.Contains("device 1 needs", refused.Message);
            Assert.DoesNotContain("device 0 needs", refused.Message);

            StandardDecoderModel.DeviceMemoryForTests.Value = _ => (40 * GiB, 48 * GiB);
            using ModelBase model = DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.GgmlCuda, 2, null, 1);
            Assert.Equal(2, ((StandardDecoderModel)model).Mesh.TensorParallel);
        }
        finally { StandardDecoderModel.DeviceMemoryForTests.Value = null; }
    }

    // ---------------------------------------------------------------- tensor parallelism beside host experts

    /// <summary>
    /// --tp 2 with V4.1's routed experts at host seams (--cpu-moe; --n-cpu-moe 2) answers as one device with the same host
    /// experts, by the rules above: each hosted layer's experts run once on the host over the whole stacks from the replicated FFN
    /// input, rank 0 carrying them into the block's sum and the other rank zeros (feature/glm53flash-unified 3e222315, shared
    /// with GLM-5.3 Flash). The shared expert runs whole on rank 0 too (StandardDecoderModel.SharedExpertOnOneRank: V4.1 keeps one
    /// device's rows, and the 1214 GSQ-RCO files hold ffn_down_shexp in 9 blocks of 256 columns, which two ranks cannot split and
    /// the load refused); the other rank's partial is then the seam's zeros alone, a leaf the reduction gives a node. Before it the ranks could not serve host
    /// experts at all: V4.1 runs only as graphs, and per-rank graphs refused them ("runs only as graphs on the shared runtime,
    /// which this step cannot use (tensor-parallel placement)").
    /// </summary>
    [Theory]
    [InlineData("v41/decode", 0)]
    [InlineData("v41-f32/decode", 2)]
    [InlineData("v41/greedy", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnTheManagedBackend(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.Cpu, caseName, layers);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v41/decode", 0)]
    [InlineData("v41-f32/decode", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnGgmlCpuLoopbackRanks(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.GgmlCpu, caseName, layers);

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("v41/decode", 0)]
    [InlineData("v41-f32/decode", 2)]
    [InlineData("v41/greedy", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnGgmlCuda(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.GgmlCuda, caseName, layers);

    private void RanksBesideHostExperts(BackendType backend, string caseName, int layers)
    {
        using IDisposable hosted = layers == 0 ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : MoeCpuOffloadConfig.LayersForCurrentFlowInTests(layers);
        int offloaded = 0, wholeShared = 0;
        long hostRoutes = 0;
        Compare($"{caseName} tp 2 beside host experts ({(layers == 0 ? "--cpu-moe" : $"--n-cpu-moe {layers}")}) on {backend}", caseName,
            f => Run(caseName, backend, 1, forced: f),
            f => Run(caseName, backend, 2, forced: f, inspect: m =>
            {
                offloaded = Enumerable.Range(0, m.Config.NumLayers).Count(m.IsExpertLayerOffloadedForTests);
                hostRoutes = HostRoutes(m, backend);
                wholeShared = m.SharedExpertsOnOneRankForTests;
            }));
        Assert.True(offloaded > 0, $"{caseName} on {backend}: no layer's experts on the host beside the ranks");
        Assert.Equal(offloaded, wholeShared);
        Assert.True(hostRoutes > 0, $"{caseName} on {backend}: no route ran on the host beside the ranks");
        output.WriteLine($"{caseName} on {backend}: {offloaded} hosted layer(s), {hostRoutes} host-expert ops / routes beside the ranks");
    }

    /// <summary>The routes the host computed: the managed executor's host-expert ops, else the native seams' routing counters of
    /// the hosted layers.</summary>
    private static long HostRoutes(StandardDecoderModel m, BackendType backend)
        => backend == BackendType.Cpu ? m.Census.Paths.HostExpertOps
            : Enumerable.Range(0, m.Config.NumLayers).Where(m.IsExpertLayerOffloadedForTests)
                .Sum(l => m.RoutingCountsForTests(l)?.Sum(r => (long)r) ?? 0);

    /// <summary>
    /// --tp on devices that cannot hold every routed expert plans host experts by itself, as one device does: the user's DeepSeek
    /// V4.1 Flash 1214 UD-Q2_K_XL preset (178 GiB of routed experts) at --tp 4 on four 46 GB A40s was refused at load (every
    /// expert stayed on the devices: "does not fit"). Here each device reports one byte less free memory than the ranks' weights
    /// take with every expert resident: the plan keeps the first layers' experts on the host (explicit flags still win), the load
    /// is not refused, its devices hold less than they have free, and the ranks answer as one device with every expert resident,
    /// by the rules above.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("v41/decode")]
    [InlineData("v41/greedy")]
    public void RanksPlanHostExpertsWhereTheDevicesCannotHoldThemOnGgmlCuda(string caseName)
    {
        const long GiB = 1L << 30;
        long[] need = null, placedNeed = null;
        bool[] planned = null;
        long hostRoutes = 0;
        try
        {
            StandardDecoderModel.DeviceMemoryForTests.Value = _ => (40 * GiB, 48 * GiB);
            Run(caseName, BackendType.GgmlCuda, 2, inspect: m =>
            {
                Assert.Null(m.ExpertOnHostForTests);   // room for every expert: nothing planned
                need = m.RankGraphWeightNeedForTests;
            });
            Assert.True(need is { Length: 2 } && need.All(b => b > 0), $"{caseName}: the ranks' weights were not counted");
            StandardDecoderModel.DeviceMemoryForTests.Value = d => (need[d] - 1, GiB);
            Compare($"{caseName} tp 2 planned beside host experts (devices {string.Join(", ", need.Select(b => $"{(b - 1) >> 10} KiB"))} free) on ggml_cuda", caseName,
                f => Run(caseName, BackendType.GgmlCuda, 1, forced: f),
                f => Run(caseName, BackendType.GgmlCuda, 2, forced: f, inspect: m =>
                {
                    planned = m.ExpertOnHostForTests;
                    placedNeed = m.RankGraphWeightNeedForTests;
                    hostRoutes = HostRoutes(m, BackendType.GgmlCuda);
                }));
        }
        finally { StandardDecoderModel.DeviceMemoryForTests.Value = null; }
        Assert.True(planned != null && planned.Any(x => x), $"{caseName}: no layer's experts planned on the host");
        for (int d = 0; d < need.Length; d++)
            Assert.True(placedNeed[d] < need[d], $"{caseName}: device {d} holds {placedNeed[d]} bytes of weights, {need[d] - 1} free");
        Assert.True(hostRoutes > 0, $"{caseName}: no route ran on the host beside the ranks");
        output.WriteLine($"{caseName}: {planned.Count(x => x)} of {planned.Length} layers planned on the host, the devices' weights " +
            $"{string.Join(", ", placedNeed)} of {string.Join(", ", need)} bytes, {hostRoutes} host routes");
    }

    /// <summary>Explicit --n-cpu-moe wins over the tensor-parallel plan: with the devices as short as above, the flag's layers
    /// (and no others) keep their experts on the host, as on one device.</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void ExplicitHostExpertsWinOverTheTensorParallelPlanOnGgmlCuda()
    {
        const long GiB = 1L << 30;
        long[] need = null;
        try
        {
            StandardDecoderModel.DeviceMemoryForTests.Value = _ => (40 * GiB, 48 * GiB);
            Run("v41/decode", BackendType.GgmlCuda, 2, inspect: m => need = m.RankGraphWeightNeedForTests);
            using IDisposable hosted = MoeCpuOffloadConfig.LayersForCurrentFlowInTests(1);
            StandardDecoderModel.DeviceMemoryForTests.Value = d => (need[d] - 1, GiB);
            Run("v41/decode", BackendType.GgmlCuda, 2, inspect: m =>
            {
                Assert.Null(m.ExpertOnHostForTests);
                Assert.True(m.IsExpertLayerOffloadedForTests(0));
                Assert.All(Enumerable.Range(1, m.Config.NumLayers - 1), l => Assert.False(m.IsExpertLayerOffloadedForTests(l)));
            });
        }
        finally { StandardDecoderModel.DeviceMemoryForTests.Value = null; }
    }

    /// <summary>The cut inside the spans a later stage reads (<see cref="ACutInsideTheSpansALaterStageReadsMatchesOneDevice"/>)
    /// on ggml_cuda: the hybrid over four GPUs and the layer split alone over two, against one GPU by the rules above.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41/decode", 2, true)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, "v41/decode", 1, true)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41/greedy", 2, true)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41-f32/decode", 2, true)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41/decode", 2, false)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, "v41/decode", 1, false)]
    public void ACutInsideTheSpansALaterStageReadsMatchesOneDeviceOnGgmlCuda(string caseName, int tp, bool span)
    {
        string fixture = span ? DeepSeek4RuntimeGoldensTests.Spec(caseName).Fixture.Replace("v41", "v41-hybspan") : null;
        Compare($"{caseName}{(span ? " (hybspan)" : "")}@yoco tp {tp} x stages 2 cut at 4 on ggml_cuda", caseName,
            f => Run(caseName, BackendType.GgmlCuda, 1, yoco: true, forced: f, fixture: fixture),
            f => Run(caseName, BackendType.GgmlCuda, tp, stages: 2, yoco: true, forced: f, cut: 4, fixture: fixture));
    }

    /// <summary>A placement's request after a KV reset (the CLI's and the benchmark's path: on ggml_cuda the reset keeps the
    /// cached graphs where the device copies stay) answers bit for bit as its first request did.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41/decode", 2, 2, 4)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41/decode", 2, 2, 0)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, "v41/decode", 1, 2, 4)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 4, "v41/decode", 4, 1, 0)]
    public void ARequestAfterAResetAnswersAsTheFirstOnGgmlCuda(string caseName, int tp, int stages, int cut)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        string fixture = cut > 0 ? spec.Fixture.Replace("v41", "v41-hybspan") : null;
        DeepSeekGoldens.Result again = null;
        // Four ranks need a whole output group each (the frozen fixtures have two).
        DeepSeekGoldens.Result first = Run(caseName, BackendType.GgmlCuda, tp, stages, yoco: true, groups: Math.Max(2, tp), cut: cut,
            fixture: fixture, inspect: m => again = spec.Script(m));
        Assert.Equal(first.Outputs.Count, again.Outputs.Count);
        for (int i = 0; i < first.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(first.Outputs[i]) == MuseGlimmerGoldens.Sha(again.Outputs[i]),
                $"{caseName} tp {tp} x stages {stages} (cut {cut}): output {i} after the reset differs from the first request's " +
                $"(relL2 {MuseGlimmerGoldens.Distance(first.Outputs[i], again.Outputs[i]).RelL2:E2})");
    }

    /// <summary>The registry's V4.1 descriptor builds the runtime family with the shared runtime's contract: the placements the
    /// runtime serves (--tp, the layer split, the hybrid, expert offload beside them) reach it through the real CLI and server.
    /// The hybrid passed the real-weight gate (1017, paired teacher-forced NLL over 20 chunks against the runtime's
    /// --layer-split 4: ratio 1.00037, t 0.27, top-1 agreement 0.9625 where --tp 4's is 0.9627).</summary>
    [Fact]
    public void TheDescriptorCarriesTheRuntimesContract()
    {
        Assert.True(TensorSharp.Models.Architecture.ModelArchitectureRegistry.TryGet("deepseek41", out var runtime));
        Assert.Same(DeepSeek41Architecture.Descriptor, runtime);
        runtime.Validate();
        Assert.Equal(TensorSharp.Models.Architecture.ServingImplementation.SharedRuntime, runtime.Serving.Implementation);
        foreach (BackendType b in new[] { BackendType.GgmlCuda, BackendType.Cuda, BackendType.GgmlVulkan })
        {
            Assert.True(runtime.Serving.TensorParallel.IsSupportedOn(b), $"{runtime.Id}: --tp on {b}");
            Assert.True(runtime.Serving.LayerSplit.IsSupportedOn(b), $"{runtime.Id}: --layer-split on {b}");
            Assert.True(runtime.Serving.HybridParallel.IsSupportedOn(b), $"{runtime.Id}: the hybrid on {b}");
        }
        Assert.Equal(LoadPlacementMode.Hybrid, ModelBase.ResolveLoadPlan(runtime, BackendType.GgmlCuda, 2, null, 2, null).Placement);
        Assert.Equal(LoadPlacementMode.LayerSplit, ModelBase.ResolveLoadPlan(runtime, BackendType.GgmlCuda, 1, null, 4, null).Placement);
        Assert.Equal(LoadPlacementMode.TensorParallel, ModelBase.ResolveLoadPlan(runtime, BackendType.GgmlCuda, 4, null, 1, null).Placement);
    }

    /// <summary>A node of a multi-node layer split whose stages are tensor-parallel groups is the hybrid over nodes: the load
    /// planner checks the family's hybrid support before its multi-node layer-split declaration, so a family with a hybrid gap
    /// refuses it for that reason (ace-step, which declares neither).</summary>
    [Fact]
    public void ANodeOfTensorParallelStagesMeetsTheHybridGapFirst()
    {
        Assert.True(TensorSharp.Models.Architecture.ModelArchitectureRegistry.TryGet(TensorSharp.Models.AceStep.AceStepModel.ArchitectureId, out var family));
        Assert.False(family.Serving.HybridParallel.IsSupportedOn(BackendType.GgmlCuda));
        using var node = new StagesOfTwoGpus();
        var refused = Assert.ThrowsAny<NotSupportedException>(() => ModelBase.ResolveLoadPlan(family, BackendType.GgmlCuda, 2, node, 1, null));
        output.WriteLine(refused.Message);
        Assert.Contains(family.Serving.HybridParallel.GapReason, refused.Message);
    }

    /// <summary>One node of a multi-node layer split whose stages are two-GPU tensor-parallel groups; never connects.</summary>
    private sealed class StagesOfTwoGpus : ILayerSplitGroup
    {
        private readonly SimulatedDeviceGroup _devices = new(2);
        public int NodeId => 0;
        public int StageTensorParallel => 2;
        public LayerSplitTopology Topology => new(new[] { 1, 1 }, new[] { 2, 2 }, new[] { 1L, 1L });
        public int Degree => _devices.Degree;
        public bool IsActive => false;
        public int GlobalDegree => 4;
        public int GlobalRankOffset => 0;
        public int NodeCount => 2;
        public IAllocator GetAllocator(int rank) => _devices.GetAllocator(rank);
        public void AllReduce(Tensor[] tensors) => throw new NotSupportedException();
        public void Synchronize() { }
        public void Barrier() { }
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();
        public void Send(float[] buffer, int count, int destination) => throw new NotSupportedException();
        public void Receive(float[] buffer, int count, int source) => throw new NotSupportedException();
        public void Dispose() => _devices.Dispose();
    }

    /// <summary>A degree that does not divide the output groups is refused with the reason, not run.</summary>
    [Fact]
    public void ADegreeThatSplitsAnOutputGroupIsRefused()
    {
        var e = Assert.ThrowsAny<NotSupportedException>(() => Run("v41/decode", BackendType.Cpu, 4));
        output.WriteLine(e.Message);
        Assert.Contains("output groups", e.Message);
    }
}

[CollectionDefinition(DeepSeekRuntimeTensorParallelTests.Serial, DisableParallelization = true)]
public sealed class DeepSeekRuntimeTensorParallelSerialCollection { }
