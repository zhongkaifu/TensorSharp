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
using TensorSharp.Distributed;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Microsoft.Extensions.Logging.Abstractions;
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
        Action<StandardDecoderModel> inspect = null, Action<StandardDecoderModel> prepare = null)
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
        prepare?.Invoke(family);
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
    private double[] Compare(string label, string caseName, BackendType backend, Func<int[], Glm5NextGoldens.Result> placed,
        bool oneDeviceIsTheReference = false)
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
            double bound = Q8MedianGate(label, caseName, lane, one, result, median, forced, oneDeviceIsTheReference);
            int[] spikes = Enumerable.Range(0, distances.Length).Where(i => distances[i] > 4 * bound).ToArray();
            int allowance = Math.Max(2, distances.Length / 10);
            if (spikes.Length > allowance)
            {
                // A spike is an output where the placed run and one device part; it counts against the placement only where the
                // placed run is the farther from the exact arithmetic (the managed runtime with F32 products on the same tokens),
                // past D16's 1.2x: on ggml_cuda one device's own rows part from the exact ones at a speculative case's verify rows
                // (D37), and the placed run sits closer to them there.
                Glm5NextGoldens.Result exact = Run(caseName, BackendType.Cpu, 1, forced: forced ? one.Tokens : null,
                    prepare: m => m.FloatProductsForTests = true);
                var placementSpikes = new List<int>();
                foreach (int i in spikes)
                {
                    double placedExact = MuseGlimmerGoldens.Distance(exact.Outputs[i], result.Outputs[i]).RelL2;
                    double oneExact = MuseGlimmerGoldens.Distance(exact.Outputs[i], one.Outputs[i]).RelL2;
                    // Counts for the placement unless the placed run is closer to the exact arithmetic than 1.2x one device's
                    // distance (D52, coordinator extension 2026-12-14).
                    bool placements = placedExact >= Glm5NextRuntimeGoldensTests.Q8NonInferiority * oneExact;
                    if (placements) placementSpikes.Add(i);
                    output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"{label} spike output {i}: {distances[i]:E2} from one device; from the exact arithmetic: placed {placedExact:E2}, " +
                        $"one device {oneExact:E2} ({(placements ? "the placement's" : "one device's")})"));
                }
                output.WriteLine($"{label}: spike rule: D16 per output ({spikes.Length} outputs past 4 x {bound:E2}, {placementSpikes.Count} the placement's)");
                if (placementSpikes.Count <= allowance)
                    output.WriteLine($"[D52 spike extension] {label} on {lane}: passes the spike allowance only by the extension " +
                        $"({spikes.Length} spikes, {placementSpikes.Count} the placement's, allowance {allowance})");
                spikes = placementSpikes.ToArray();
            }
            Assert.True(spikes.Length <= allowance && worst <= 0.6,
                $"{label}: {spikes.Length} outputs past 4 x {bound:E2} the placement's, worst {worst:E3} (allowance Q2: max(2, 10%), none past 0.6)");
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

    /// <summary>
    /// The legacy's own placement spread on the Q8_0 fixture, per lane: the median relL2 of its native executor at --tp 2 and at
    /// --layer-split 2 against itself on one device, over the cases <see cref="LegacyPlacementSpreadOnGgmlCuda"/> measures (the
    /// widest case median); a lane absent here has no measured legacy placement (the managed legacy has no tensor parallelism).
    /// </summary>
    private static readonly Dictionary<string, double> LegacyQ8PlacementSpread = new()
    {
        // LegacyPlacementSpreadOnGgmlCpuLoopback (M5 Pro, TS_GLM_TP_OVERSUBSCRIBE=1, 2026-12-14): --tp 2 against one device on
        // g5n/decode and g5n/sparse bit for bit, g5n/spec-rollback median 3.86e-3 (worst 5.72e-3); g5n-f32/sparse 1.5e-6.
        ["ggml_cpu"] = 3.86e-3,
        // LegacyPlacementSpreadOnGgmlCuda (glm-b, 2 x A40, 2026-12-14): --tp 2 against one device on g5n/sparse 7.70e-3, g5n/greedy
        // 7.01e-3, g5n/spec-rollback 6.17e-3 (none bit-equal); --layer-split 2 on g5n/spec-rollback bit for bit; F32 1.0e-4.
        ["ggml_cuda"] = 7.70e-3,
        // LegacyPlacementSpreadOnGgmlVulkan (glm-b, 2 x A40, 2026-12-14): --tp 2 against one device on g5n/sparse 3.92e-4, g5n/decode
        // 1.91e-4, g5n/greedy 1.56e-4, g5n/spec-rollback 1.51e-4 (none bit-equal); --layer-split 2 bit for bit; F32 1.1e-4.
        ["ggml_vulkan"] = 3.92e-4,
    };

    /// <summary>
    /// The Q8_0 median gate of a placement against one device (the design's rule: the placement equals one device within the
    /// legacy's own placement spread on the lane). Where the legacy's own spread on the lane is recorded
    /// (<see cref="LegacyQ8PlacementSpread"/>), the median is held to it; elsewhere, and where it is narrower than the
    /// runtime's, to D16's non-inferiority form (allowance Q1): the placement's median distance from the exact arithmetic (the
    /// runtime on the managed executor with F32 products, the same tokens) within 1.2x the frozen legacy lane's on the same tokens,
    /// or, where the placed run follows the runtime's own tokens and they part from the frozen ones, within 1.2x the runtime's
    /// own one-device distance (which the frozen-goldens gate holds to 1.2x the legacy's). Prints the rule it used; returns the
    /// unit the spike allowance multiplies.
    /// </summary>
    private double Q8MedianGate(string label, string caseName, string lane, Glm5NextGoldens.Result one, Glm5NextGoldens.Result placed,
        double median, bool forced, bool oneDeviceIsTheReference)
    {
        bool recorded = LegacyQ8PlacementSpread.TryGetValue(Glm5NextGoldens.BackendOf(lane), out double legacy);
        if (median == 0)
        {
            // Bit for bit with one device: the placement adds nothing (one device's own distance is the frozen goldens' gate).
            output.WriteLine($"{label}: Q8_0 rule: bit for bit with one device: median 0 PASS");
            return recorded ? legacy : 1e-3;
        }
        if (recorded && median <= legacy)
        {
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{label}: Q8_0 rule: the legacy's own placement spread on the lane, {legacy:E2}: median {median:E3} PASS"));
            return legacy;
        }
        Glm5NextGoldens.Result exact = Run(caseName, BackendType.Cpu, 1, forced: forced ? one.Tokens : null,
            prepare: m => m.FloatProductsForTests = true);
        Glm5NextGoldens.Case frozen = Glm5NextGoldens.Find(caseName, lane);
        // Host experts beside the ranks: the one device runs the same host experts (their activations rounded to the experts'
        // 8 bits on the host, where ggml-metal's device products keep F32 rows), so it is the reference, not the frozen lane.
        bool sameTokens = !oneDeviceIsTheReference && frozen != null && frozen.Outputs.Length == one.Outputs.Count
            && (one.Tokens == null || (frozen.Tokens != null && frozen.Tokens.AsSpan().SequenceEqual(one.Tokens)));
        static double Median(IEnumerable<double> v) { double[] a = v.OrderBy(x => x).ToArray(); return a[a.Length / 2]; }
        int n = one.Outputs.Count;
        double placedExact = Median(Enumerable.Range(0, n).Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], placed.Outputs[i]).RelL2));
        double referenceExact = sameTokens
            ? Median(Enumerable.Range(0, n).Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], frozen.Outputs[i].Values).RelL2))
            : Median(Enumerable.Range(0, n).Select(i => MuseGlimmerGoldens.Distance(exact.Outputs[i], one.Outputs[i]).RelL2));
        string reference = sameTokens ? "the frozen legacy lane's"
            : oneDeviceIsTheReference ? "the runtime's own one device's beside the same host experts"
            : "the runtime's own one device's (its tokens part from the frozen lane's)";
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{label}: Q8_0 rule: D16 non-inferiority (Q1){(LegacyQ8PlacementSpread.TryGetValue(Glm5NextGoldens.BackendOf(lane), out double l2) ? $" (the legacy's own spread {l2:E2} is narrower)" : " (no legacy placement spread recorded on the lane)")}: " +
            $"median {median:E3} from one device; from the exact arithmetic: placed {placedExact:E3}, {reference} {referenceExact:E3} " +
            $"({placedExact / referenceExact:F2}x; held to {Glm5NextRuntimeGoldensTests.Q8NonInferiority}x)"));
        Assert.True(placedExact <= Glm5NextRuntimeGoldensTests.Q8NonInferiority * referenceExact,
            $"{label}: {placedExact:E3} from the exact arithmetic, {reference} {referenceExact:E3} (above {Glm5NextRuntimeGoldensTests.Q8NonInferiority}x)");
        return Math.Max(median, referenceExact);
    }

    /// <summary>The section 6.1 F32 bound of a lane: max(10 x its legacy uneven-chunking spread, 1e-4).</summary>
    private static double F32Bound(string lane, string fixture)
        => Math.Max(10 * Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(lane, fixture), 1e-4);

    /// <summary>The greedy check's near-tie unit on the Q8_0 fixture: the lane's legacy chunking spread (section 6.1).</summary>
    private static double Q8Bound(string lane, string fixture)
        => Math.Max(Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(lane, fixture), 1e-3);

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

    /// <summary>
    /// The NextN draft layer reads a speculating request's prompt under per-rank graphs as it does on one device (stage S10): the
    /// engine prefills a request whose drafter the trunk keeps in step (DraftSelfCatchUp) on the plain path and lets the trunk's
    /// steps hand the draft layer their rows. A per-rank step did not (the draft layer belongs to no rank), so under tensor
    /// parallelism the layer restarted after the prompt and its first windows drafted with no context: on the real model --tp 4
    /// accepted 40% of its drafts on a prompt that quotes its input, against 93% under --layer-split 4 (glm-c, the shipped server).
    /// Through the engine on the managed backend (F32 fixture, the head drafting whatever its confidence), tp 2 drafts as one device:
    /// the same stream, as many drafts in as many windows, as many kept (before the fix: 57 drafts in 21 windows against 60 in 22).
    /// </summary>
    [Fact]
    public async System.Threading.Tasks.Task TheNextNHeadReadsThePromptUnderTensorParallelism()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextRuntimeSpeculationTests.WriteFixture("g5n-mtp-f32", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        // A prompt that repeats a phrase past the selection's budget: the head that read it predicts its continuation.
        int[] prompt = Enumerable.Range(0, 96).Select(i => 40 + (i % 8) * 3).Select(t => t == 'Z' ? t + 1 : t).ToArray();
        var runs = new List<(bool Follows, long Drafted, long Accepted, long Verify, List<int> Tokens)>();
        foreach (int tp in new[] { 1, 2 })
        {
            using var model = (Glm5NextRuntimeModel)(tp == 1
                ? GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, speculation: Glm5NextRuntimeSpeculationTests.Drafting)
                : GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 2, new SimulatedDeviceGroup(2), 1, Glm5NextRuntimeSpeculationTests.Drafting));
            Assert.Equal(tp > 1, model.RunsRankGraphs);
            var cfg = new SchedulerConfig
            {
                BlockSize = 16, NumBlocks = 512, MaxNumRunningSequences = 1, MaxNumBatchedTokens = 512, SoloPrefillChunkSize = 512,
                EnablePrefixCaching = false, StopRepetition = false,
                Speculation = new SpeculationOptions
                {
                    Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0, GovernorDisabledForTests = true,
                },
            };
            using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
            var request = new SequenceState($"tp{tp}", prompt.ToList(), 24, 16, SamplingConfig.Greedy);
            await engine.SubmitRequest(request).Completion.WaitAsync(TimeSpan.FromMinutes(5));
            await engine.WhenStepSettledAsync();
            runs.Add((model.DraftHeadConditionsOnPrompt, request.SpecStats?.TokensDrafted ?? 0, request.SpecStats?.TokensAccepted ?? 0,
                request.SpecStats?.VerifySteps ?? 0, request.OutputTokens.ToList()));
            output.WriteLine($"tp {tp}: the draft layer follows the prompt {runs[^1].Follows}; drafted {runs[^1].Drafted}, accepted {runs[^1].Accepted}, " +
                $"verify steps {runs[^1].Verify}; tokens {string.Join(",", runs[^1].Tokens)}");
        }
        Assert.Equal(runs[0].Tokens, runs[1].Tokens);
        // The seeded head's drafts are rarely kept, but how many it drafts and in how many windows follows from what it read.
        Assert.True(runs[0].Drafted > 0 && runs[0].Verify > 0, "one device drafted nothing: the check would not show a difference");
        Assert.True(runs[1].Follows, "tp 2: the draft layer does not follow the prompt (it restarts after it)");
        Assert.Equal((runs[0].Drafted, runs[0].Accepted, runs[0].Verify), (runs[1].Drafted, runs[1].Accepted, runs[1].Verify));
    }

    /// <summary>
    /// Multi-node placements of the runtime family (D81: held on the legacy until S10c released them), two nodes in this process on the
    /// managed backend (MultiNodeGraphPipelineTests.RunNodes: TCP between the nodes, the driver's script, the worker's loop): a
    /// layer split of one stage a node answers as one device, bit for bit. Before S10's fix a node loaded only its own weights (the
    /// embedding on the first stage, the head on the last) but the family's weight check asked for both on every node. (Multi-node
    /// tensor parallelism takes at least two ranks a node on the shared runtime, four global ranks: the synthetic fixtures' two KDA
    /// heads do not split four ways; the VM runs it on the real model.)
    /// </summary>
    [Theory]
    [InlineData("g5n/sparse", "ls")]
    [InlineData("g5n-f32/decode", "ls")]
    public void TwoNodesMatchOneProcessOnTheManagedBackend(string caseName, string mode)
    {
        Glm5NextGoldens.CaseSpec spec = Spec(caseName);
        string path = Glm5NextGoldens.WriteFixture(spec.Fixture, _dir);
        IDisposable Settings() => KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(BackendType.Cpu));
        Glm5NextGoldens.Result local;
        using (Settings())
        using (ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu))
            local = spec.Script(model);
        using var harness = new MultiNodeGraphPipelineTests(output);
        Glm5NextGoldens.Result nodes = harness.RunNodes(path, 2,
            (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0),
            (p, group) => GlmDsaArchitecture.CreateRuntimeModel(p, BackendType.Cpu, 1, group),
            Settings, driver => spec.Script(driver));
        Assert.Equal(local.Outputs.Count, nodes.Outputs.Count);
        for (int i = 0; i < local.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(local.Outputs[i]) == MuseGlimmerGoldens.Sha(nodes.Outputs[i]),
                $"{caseName} two nodes ({mode}) output {i}: relL2 {MuseGlimmerGoldens.Distance(local.Outputs[i], nodes.Outputs[i]).RelL2:E3} from one process");
        output.WriteLine($"{caseName} two nodes ({mode}): {local.Outputs.Count} outputs bit-equal to one process");
    }

    /// <summary>
    /// A prompt step over two nodes of one stage each (the managed backend): the node that receives the hyper-connection streams
    /// traces and builds its first stage's graph before the hand-off arrives and receives it just before the run (S10c, D96;
    /// before, it traced and built after the hand-off arrived, on the step's critical path), and the outputs are bit for bit
    /// those of receiving first (the order before) and of one process.
    /// </summary>
    [Theory]
    [InlineData("g5n-f32/decode")]
    [InlineData("g5n/sparse")]
    public void AReceivingNodeBuildsItsFirstStageBeforeItsHandOffArrives(string caseName)
    {
        Glm5NextGoldens.CaseSpec spec = Spec(caseName);
        string path = Glm5NextGoldens.WriteFixture(spec.Fixture, _dir);
        IDisposable Settings() => KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(BackendType.Cpu));
        Glm5NextGoldens.Result local;
        using (Settings())
        using (ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu))
            local = spec.Script(model);
        foreach (bool receiveFirst in new[] { false, true })
        {
            int built = -1;
            using var harness = new MultiNodeGraphPipelineTests(output);
            Glm5NextGoldens.Result nodes = harness.RunNodes(path, 2,
                (node, endpoints) => new DistributedLayerSplitGroup(new SimulatedDeviceGroup(1), node, endpoints, 1, 0),
                (p, group) =>
                {
                    ModelBase m = GlmDsaArchitecture.CreateRuntimeModel(p, BackendType.Cpu, 1, group);
                    ((StandardDecoderModel)m).ReceiveNodeStageFirstForTests = receiveFirst;
                    return m;
                },
                Settings, driver => spec.Script(driver), models => built = models.Sum(m => m.NodeStagesBuiltBeforeHandOffForTests));
            string label = $"{caseName} two nodes, {(receiveFirst ? "received first" : "built first")}";
            if (receiveFirst) Assert.Equal(0, built);
            else Assert.True(built > 0, $"{label}: no prompt step's first stage on the receiving node was built before its hand-off");
            Assert.Equal(local.Outputs.Count, nodes.Outputs.Count);
            for (int i = 0; i < local.Outputs.Count; i++)
                Assert.True(MuseGlimmerGoldens.Sha(local.Outputs[i]) == MuseGlimmerGoldens.Sha(nodes.Outputs[i]),
                    $"{label} output {i}: relL2 {MuseGlimmerGoldens.Distance(local.Outputs[i], nodes.Outputs[i]).RelL2:E3} from one process");
            output.WriteLine($"{label}: {built} first stage(s) built before the hand-off; {local.Outputs.Count} outputs bit-equal to one process");
        }
    }

    /// <summary>
    /// A long prompt over the nodes of a multi-node layer split pipelines over every node's stages (S10b, D90: each node's own
    /// wavefronts, a chunk crossing to the next node as it leaves the node's last stage; before, the prompt ran through the nodes
    /// one after another, the other nodes idle) and answers as one device taking the same chunks one after another, bit for bit:
    /// the hyper-connection streams cross the nodes chunk by chunk, through the slot API (the engine's lone prompt step) and
    /// through Forward (a refill on every node).
    /// </summary>
    [Theory]
    [InlineData("g5n", "1x1,1x1", true)]
    [InlineData("g5n", "2x1,2x1", false)]
    [InlineData("g5n-f32", "1x1,2x1", true)]
    public void APipelinedPromptOverNodesIsOneDeviceChunkAfterChunk(string fixture, string shapes, bool slots)
    {
        string path = Glm5NextGoldens.WriteFixture(fixture, _dir);
        IDisposable Settings() => KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(BackendType.Cpu));
        using var harness = new MultiNodeGraphPipelineTests(output);
        harness.AssertPipelinedPromptOverNodes($"{fixture} {(slots ? "slot" : "forward")} route", path, shapes,
            p => GlmDsaArchitecture.CreateRuntimeModel(p, BackendType.Cpu),
            (p, group) => GlmDsaArchitecture.CreateRuntimeModel(p, BackendType.Cpu, 1, group),
            Settings, Glm5NextGoldens.Tokens(100, 0x7F4A7C15u), slots);
    }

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

    /// <summary>The ranks' expert stacks are cut when they are uploaded, a stacked weight at a time (every rank's slices of it
    /// built, uploaded to the ranks' devices and released before the next but one is built), not every layer's at once while the
    /// weights are sharded (GLM-5.3 Flash UD-Q3_K_XL at --tp 4: the whole routed experts, 125 GiB, in host memory before the
    /// first upload).</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void RankExpertStacksAreBuiltOneAtATimeOnGgmlMetalLoopbackRanks() => RankExpertStacksOneAtATime(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void RankExpertStacksAreBuiltOneAtATimeOnGgmlCuda() => RankExpertStacksOneAtATime(BackendType.GgmlCuda);

    private void RankExpertStacksOneAtATime(BackendType backend)
    {
        int held = -1;
        // ggml_cuda's file-loader residency cuts the stacks on the host only where it does not assemble them from file pieces.
        if (backend == BackendType.GgmlCuda) StandardDecoderModel.FilePiecesForTests.Value = false;
        try
        {
            var placed = Run("g5n/decode", backend, 2, inspect: m => held = m.RankStacksHeldForTests);
            // One group a stacked weight (every rank's slices of it); ggml_cuda's file-loader residency reads the next while one uploads.
            Assert.True(held is >= 1 and <= 2, $"{backend}: {held} stacked weights' rank slices held host bytes at once");
            output.WriteLine($"{backend}: at most {held} rank expert stack held host bytes while the residency built them; {placed.Outputs.Count} outputs");
        }
        finally
        {
            StandardDecoderModel.FilePiecesForTests.Value = null;
        }
    }

    /// <summary>
    /// The file-loader residency (ggml_cuda, ggml_vulkan) assembles the ranks' expert stacks (each rank's output rows of every
    /// expert, and its input columns of every row) and the row-parallel shards on their devices straight from pieces of the
    /// model file, no host copy of them made: every device copy is byte for byte the one the host-cut path writes, and the load
    /// answers the same, bit for bit.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void RankWeightsFromFilePiecesAreTheHostCutBytesOnGgmlCuda() => RankWeightsFromFilePieces(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan, Devices = 2)]
    public void RankWeightsFromFilePiecesAreTheHostCutBytesOnGgmlVulkan() => RankWeightsFromFilePieces(BackendType.GgmlVulkan);

    private void RankWeightsFromFilePieces(BackendType backend)
    {
        Dictionary<(string Name, int Device), string> pieced = null, hostCut = null;
        int stacks = 0, rows = 0, held = -1;
        var fromPieces = Run("g5n/decode", backend, 2, prepare: m =>
        {
            pieced = RankWeightCopies.Hashes(m);
            stacks = m.RankStacksFromFilePiecesForTests;
            rows = m.RowShardsFromFilePiecesForTests;
            held = m.RankStacksHeldForTests;
        });
        StandardDecoderModel.FilePiecesForTests.Value = false;
        Glm5NextGoldens.Result fromHost;
        try
        {
            fromHost = Run("g5n/decode", backend, 2, prepare: m => hostCut = RankWeightCopies.Hashes(m));
        }
        finally
        {
            StandardDecoderModel.FilePiecesForTests.Value = null;
        }
        Assert.True(stacks > 0 && rows > 0, $"{backend}: {stacks} stacked expert weights and {rows} row-parallel weights from file pieces");
        Assert.Equal(0, held);
        RankWeightCopies.AssertEqual(hostCut, pieced, output, $"{backend}: file pieces against the host cut");
        Assert.Equal(fromHost.Outputs.Count, fromPieces.Outputs.Count);
        for (int i = 0; i < fromHost.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(fromHost.Outputs[i]) == MuseGlimmerGoldens.Sha(fromPieces.Outputs[i]), $"{backend}: output {i} differs");
        output.WriteLine($"{backend}: {stacks} stacked expert weights and {rows} row-parallel weights from file pieces; {fromPieces.Outputs.Count} outputs bit for bit");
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
    public void LegacyPlacementSpreadOnGgmlCuda(string caseName, int tp, int stages) => LegacyPlacementSpread(BackendType.GgmlCuda, caseName, tp, stages);

    /// <summary>The legacy's placement spread on ggml_vulkan's devices (Bench; the lane's entry of
    /// <see cref="LegacyQ8PlacementSpread"/>).</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlVulkan, Devices = 2)]
    [InlineData("g5n/decode", 2, 1)]
    [InlineData("g5n/sparse", 2, 1)]
    [InlineData("g5n/greedy", 2, 1)]
    [InlineData("g5n/spec-rollback", 2, 1)]
    [InlineData("g5n-f32/sparse", 2, 1)]
    [InlineData("g5n/spec-rollback", 1, 2)]
    public void LegacyPlacementSpreadOnGgmlVulkan(string caseName, int tp, int stages) => LegacyPlacementSpread(BackendType.GgmlVulkan, caseName, tp, stages);

    /// <summary>The legacy's loopback tensor parallelism on ggml_cpu against itself on one device (Bench): its native executor
    /// takes ranks on one CPU device only with TS_GLM_TP_OVERSUBSCRIBE=1 in the process environment, which the operator sets for
    /// this run (a test never does); without it the legacy refuses and the case says so.</summary>
    [Trait("Category", "Bench")]
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n/decode", 2, 1)]
    [InlineData("g5n/sparse", 2, 1)]
    [InlineData("g5n/spec-rollback", 2, 1)]
    [InlineData("g5n-f32/sparse", 2, 1)]
    public void LegacyPlacementSpreadOnGgmlCpuLoopback(string caseName, int tp, int stages)
    {
        if (Environment.GetEnvironmentVariable("TS_GLM_TP_OVERSUBSCRIBE") != "1")
        {
            output.WriteLine($"{caseName}: not run (the legacy runs ggml_cpu loopback ranks only with TS_GLM_TP_OVERSUBSCRIBE=1 in the process environment)");
            return;
        }
        LegacyPlacementSpread(BackendType.GgmlCpu, caseName, tp, stages);
    }

    private void LegacyPlacementSpread(BackendType backend, string caseName, int tp, int stages)
    {
        Glm5NextGoldens.CaseSpec spec = Spec(caseName);
        Glm5NextGoldens.Result Legacy(int t, int s)
        {
            string path = Glm5NextGoldens.WriteFixture(spec.Fixture, _dir);
            using ModelBase model = GlmDsaArchitecture.CreateLegacyModel(path, backend, tpDegree: t, layerSplitDegree: s);
            Assert.IsType<GlmDsaModel>(model);
            return spec.Script(model);
        }
        Glm5NextGoldens.Result one = Legacy(1, 1), placed = Legacy(tp, stages);
        int count = Math.Min(one.Outputs.Count, placed.Outputs.Count);
        var d = Enumerable.Range(0, count).Select(i => MuseGlimmerGoldens.Distance(one.Outputs[i], placed.Outputs[i])).ToArray();
        int bitEqual = Enumerable.Range(0, count).Count(i => MuseGlimmerGoldens.Sha(one.Outputs[i]) == MuseGlimmerGoldens.Sha(placed.Outputs[i]));
        double[] sorted = d.Select(x => x.RelL2).OrderBy(x => x).ToArray();
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"legacy {caseName} tp {tp} x {stages} stages vs one device ({backend}): {count} outputs ({one.Outputs.Count} / {placed.Outputs.Count}), " +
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

    // ---------------------------------------------------------------- tensor parallelism beside host experts

    /// <summary>
    /// --tp 2 with the routed experts on the host (--cpu-moe; --n-cpu-moe 2: the fixture's dense layer 0 and MoE layer 1) answers
    /// as one device with the same host experts, by the rules for a reordered sum: each hosted layer's experts run once, on the
    /// host, over the whole stacks from the replicated FFN input, rank 0 carrying them into the block's sum and the other ranks
    /// zeros (the legacy ran --tp beside --n-cpu-moe through its combined scheduler); the shared expert and the rest split as
    /// without host experts.
    /// </summary>
    [Theory]
    [InlineData("g5n/sparse", 0)]
    [InlineData("g5n-f32/decode", 0)]
    [InlineData("g5n/spec-rollback", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnTheManagedBackend(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.Cpu, caseName, layers);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n/sparse", 0)]
    [InlineData("g5n-f32/decode", 0)]
    [InlineData("g5n/spec-rollback", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnGgmlCpuLoopbackRanks(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.GgmlCpu, caseName, layers);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("g5n/sparse", 0)]
    [InlineData("g5n/spec-rollback", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnGgmlMetalLoopbackRanks(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.GgmlMetal, caseName, layers);

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("g5n/sparse", 0)]
    [InlineData("g5n-f32/decode", 0)]
    [InlineData("g5n/spec-rollback", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnGgmlCuda(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.GgmlCuda, caseName, layers);

    [GgmlTheory(BackendType.GgmlVulkan, Devices = 2)]
    [InlineData("g5n/sparse", 0)]
    [InlineData("g5n/spec-rollback", 2)]
    public void RanksBesideHostExpertsMatchOneDeviceOnGgmlVulkan(string caseName, int layers)
        => RanksBesideHostExperts(BackendType.GgmlVulkan, caseName, layers);

    private void RanksBesideHostExperts(BackendType backend, string caseName, int layers)
    {
        using IDisposable hosted = layers == 0 ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : MoeCpuOffloadConfig.LayersForCurrentFlowInTests(layers);
        long hostRoutes = 0;
        Compare($"{caseName} tp 2 beside host experts ({(layers == 0 ? "--cpu-moe" : $"--n-cpu-moe {layers}")})", caseName, backend,
            forced => Run(caseName, backend, 2, forced: forced, inspect: m =>
            {
                int offloaded = Enumerable.Range(0, m.Config.NumLayers).Count(m.IsExpertLayerOffloadedForTests);
                Assert.True(offloaded > 0, $"{caseName}: no layer's experts on the host");
                hostRoutes = backend is BackendType.Cpu ? m.Census.Paths.HostExpertOps
                    : Enumerable.Range(1, m.Config.NumLayers - 1).Where(m.IsExpertLayerOffloadedForTests)
                        .Sum(l => m.RoutingCountsForTests(l)?.Sum(r => (long)r) ?? 0);
            }), oneDeviceIsTheReference: true);
        Assert.True(hostRoutes > 0, $"{caseName} on {backend}: no route ran on the host beside the ranks");
        output.WriteLine($"{caseName} on {backend}: {hostRoutes} host-expert ops / routes beside the ranks");
    }

    /// <summary>A placement whose ranks cannot run host experts (whole-layer stages of ranks: a hybrid's stage threads run a
    /// stage's seams) is refused at load, naming the alternatives. The legacy refuses every hybrid at load (its contract's
    /// HybridParallel gap, "GLM runs --tp and --layer-split as separate placement modes"; glm-b 2026-12-14, with and without
    /// --n-cpu-moe 10), so no placement it served is refused here.</summary>
    [Fact]
    public void AHybridBesideHostExpertsIsRefusedAtLoad()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using IDisposable hosted = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        var ex = Assert.Throws<NotSupportedException>(() =>
        {
            using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 2, new SimulatedDeviceGroup(4), 2);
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
