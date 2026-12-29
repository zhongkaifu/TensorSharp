// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System.Diagnostics;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

// The load-time measurement of what a speculative step costs (StandardDecoderModel.SpecCosts.cs), on fixture models:
// it times the trunk's windows, its plain step and its drafter, keeps the table on disk for the next load, and leaves
// no trace in what a request then computes.
public sealed class SpeculationCostCalibrationTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-spec-costs-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>A draft pass is priced at the passes requests run, not at the one that builds its graph or the one that records it
    /// (the times of Qwen4's DFlash2 on an A40), nor at one a collection stopped; one that never settles, at its quickest.</summary>
    [Fact]
    public void ADraftPassIsPricedAtItsSettledRuns()
    {
        int runs = 0;
        long Price(params double[] ms)
        {
            runs = 0;
            return StandardDecoderModel.SettledDraftMicros(() => (long)Math.Round(ms[runs++] * Stopwatch.Frequency / 1000));
        }
        Assert.InRange(Price(41, 7.8, 2.6, 2.62), 2599, 2601);
        Assert.Equal(4, runs);
        // Two slow runs that agree are not two settled ones.
        Assert.InRange(Price(7.8, 7.8, 2.6, 2.62), 2599, 2601);
        Assert.InRange(Price(41, 7.8, 58.4, 2.62, 2.6), 2599, 2601);
        Assert.Equal(5, runs);
        Assert.InRange(Price(9, 8, 7, 6, 5, 4), 3999, 4001);
        Assert.Equal(6, runs);
        Assert.Equal(0, Price(41, 0));   // a pass that does not run has no price
    }

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void CalibrationTimesTheTrunksWindowsAndItsDrafter_AndARequestAnswersAsWithoutIt_OnCpu(bool blockDraft, bool pools)
        => CalibratesAndLeavesNoTrace(BackendType.GgmlCpu, blockDraft, pools);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void CalibrationTimesTheTrunksWindowsAndItsDrafter_AndARequestAnswersAsWithoutIt_OnMetal(bool blockDraft, bool pools)
        => CalibratesAndLeavesNoTrace(BackendType.GgmlMetal, blockDraft, pools);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public void CalibrationTimesTheTrunksWindowsAndItsDrafter_AndARequestAnswersAsWithoutIt_OnCuda(bool blockDraft)
        => CalibratesAndLeavesNoTrace(BackendType.GgmlCuda, blockDraft);

    /// <summary>
    /// The engine under the measured-cost policy (the trunk has a cost table, the governor is on): what one request and
    /// several decode with their drafts, windows and prompt-lookup chains sized from the table is what they decode
    /// plainly, token for token on the CPU. With a table whose rows are nearly free (the widest windows, every lookup
    /// chain taken) and with one whose rows are dear (narrow windows, exploration rows, parked drafters); for one
    /// request and for three and six at once, whose steps are priced from the table's steps of several sequences.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false, 100, 3)]
    [InlineData(true, 100, 3)]
    [InlineData(false, 6_000, 3)]
    [InlineData(true, 6_000, 3)]
    [InlineData(false, 100, 6)]
    [InlineData(true, 100, 6)]
    [InlineData(false, 6_000, 6)]
    [InlineData(true, 6_000, 6)]
    public Task EngineUnderTheMeasuredPolicyDecodesAsPlain_OnCpu(bool blockDraft, int rowMicros, int requests)
        => PolicyDecodesAsPlain(BackendType.GgmlCpu, blockDraft, rowMicros, nearTie: 0, requests);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false, 100, 3)]
    [InlineData(true, 100, 3)]
    [InlineData(true, 6_000, 3)]
    [InlineData(false, 100, 6)]
    [InlineData(true, 100, 6)]
    public Task EngineUnderTheMeasuredPolicyDecodesAsPlain_OnMetal(bool blockDraft, int rowMicros, int requests)
        => PolicyDecodesAsPlain(BackendType.GgmlMetal, blockDraft, rowMicros, nearTie: 5e-2, requests);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false, 100, 3)]
    [InlineData(true, 100, 3)]
    [InlineData(true, 6_000, 3)]
    [InlineData(false, 100, 6)]
    [InlineData(true, 100, 6)]
    public Task EngineUnderTheMeasuredPolicyDecodesAsPlain_OnCuda(bool blockDraft, int rowMicros, int requests)
        => PolicyDecodesAsPlain(BackendType.GgmlCuda, blockDraft, rowMicros, nearTie: 5e-2, requests);

    private async Task PolicyDecodesAsPlain(BackendType backend, bool blockDraft, int rowMicros, double nearTie, int requests)
    {
        using var scope = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), indexerTopK: 8);
        string draft = blockDraft
            ? Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true)
            : Qwen4ExpSyntheticModelBuilder.WriteMtp(Path.Combine(_dir, "mtp.gguf"), indexerTopK: 8);
        // A one-row step of 10 ms and rowMicros more a row; a draft pass of half a millisecond (a token, for the chain).
        var table = new SpeculationCostTable { Identity = "test", DraftsPerToken = !blockDraft, PlainMicros = 10_000 };
        for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++)
            table.StepMicros[rows] = 10_000 + (long)rowMicros * (rows - 1);
        table.DraftMicros[1] = 500;
        // Steps of two and of four sequences, as a calibration measures them: half a millisecond a sequence on the
        // one-row step, and rowMicros for each further row of each sequence.
        foreach (int sequences in new[] { 2, 4 })
        {
            var batch = new SpeculationCostTable.Batch(sequences) { PlainMicros = 10_000 + 300 * sequences };
            for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++)
                batch.StepMicros[rows] = 10_000 + 500 * sequences + (long)rowMicros * sequences * (rows - 1);
            table.Batches.Add(batch);
        }
        var windows = new List<int>();
        var served = new List<SequenceState>();
        ModelBase Create() => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: draft) { SpecCostTableForTests = table };
        // Prompts that repeat themselves: prompt lookup has continuations to propose from the first step.
        int[][] prompts = new[]
        {
            Enumerable.Range(0, 48).Select(i => 9 + i % 12).ToArray(),
            Enumerable.Range(0, 40).Select(i => 31 + i % 8).ToArray(),
            Enumerable.Range(0, 36).Select(i => 50 + i % 9).ToArray(),
            Enumerable.Range(0, 44).Select(i => 17 + i % 11).ToArray(),
            Enumerable.Range(0, 42).Select(i => 70 + i % 7).ToArray(),
            Enumerable.Range(0, 38).Select(i => 24 + i % 10).ToArray(),
        }.Take(requests).ToArray();
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(Create, new SpeculationOptions { Enabled = true },
            $"measured policy, {(blockDraft ? "block" : "chain")} drafter, {rowMicros} us a row, {requests} requests, {backend}", maxNew: 40,
            prompts: prompts, nearTie: nearTie, governed: true, verifyObserver: record => windows.Add(record.Window), served: served);
        // Every request's windows were sized from the table (not by the speculator's own window and gate).
        Assert.NotEmpty(windows);
        Assert.NotEmpty(served);
        Assert.All(served, seq => Assert.True(seq.SpecStats?.SizedFromCostTable == true, $"{seq.RequestId} was not sized from the cost table"));
    }

    /// <param name="pools">Whether the host keeps ended requests' slots for the next ones. One that does not (TensorAgent, on a Mac short of
    /// memory) gets a table as well, and keeps nothing of the timing: no slot, no ring of the drafter's but the first request's, and no plan
    /// over them with the memory it computes in.</param>
    private void CalibratesAndLeavesNoTrace(BackendType backend, bool blockDraft, bool pools = true)
    {
        using var scope = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), indexerTopK: 8);
        string draft = blockDraft
            ? Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true)
            : Qwen4ExpSyntheticModelBuilder.WriteMtp(Path.Combine(_dir, "mtp.gguf"), indexerTopK: 8);
        const int promptSize = 24, reserve = 1024;
        int[] prompt = Enumerable.Range(9, promptSize).ToArray();
        var options = new SpeculationOptions { Enabled = true };
        string costs = Path.Combine(_dir, "costs");

        (int[] Output, SpeculationCostTable? Table, bool Measured) Run(bool calibrate)
        {
            using var model = new Qwen4ExpRuntimeModel(target, backend, draftModelPath: draft);
            if (!pools) model.HolderPoolMaxForTests = 0;
            var verifier = (IBatchedSpeculativeTarget)model;
            bool measured = calibrate && model.LoadOrCalibrateSpeculationCosts(options, costs);
            if (measured)
            {
                Assert.Equal(pools, model.SlotPoolForTests.Pooled > 0);
                Assert.Equal(pools && blockDraft, model.DFlashRingCountForTests > 1);
                Assert.Equal(0, pools ? 0 : model.EndedGraphCountForTests);
                Assert.True(pools ? model.CachedGraphCountForTests > 10 : model.CachedGraphCountForTests <= (blockDraft ? 5 : 0),
                    $"{model.CachedGraphCountForTests} plans kept");
            }
            if (calibrate)
            {
                Assert.NotNull(model.SpecCostTable);
                Assert.Null(model.SlotLengthForTests("\u0001spec-costs"));
                // The slots the steps of several sequences were timed on are released with the first.
                for (int other = 1; other < 16; other++)
                    Assert.Null(model.SlotLengthForTests($"\u0001spec-costs-{other}"));
            }
            else
                Assert.Null(model.SpecCostTable);

            string[] ids = ["real"];
            Assert.Equal(0, model.EnsureSequenceSlot(ids[0], reserve));
            Assert.True(model.TryForwardUnified(ids, [prompt], [0], new float[1][]));
            int[] position = [promptSize];
            var output = new List<int>();
            using (verifier.BeginBatchedSpeculation())
            {
                verifier.BindDraftState(ids[0]);
                for (int width = 5; width >= 2; width--)
                {
                    int[] tokens = Enumerable.Range(41 + width, width).ToArray();
                    int[] drawn = new int[width];
                    float[]? features = blockDraft ? null : new float[width * model.SpecFeatureSize];
                    Assert.True(verifier.TryBatchedSpecVerify(ids, position, width, tokens, drawn, features!));
                    verifier.CommitBatchedSpecVerify(ids, position, [1]);
                    output.AddRange(drawn);
                    position[0]++;
                }
            }
            // The windows the trunk runs for the rows a calibration asks for (its row classes where it has them).
            if (calibrate)
                foreach (int rows in new[] { 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 })
                    Assert.True(model.SpecCostTable!.StepMicros[verifier.SelectBatchedVerifyWindow(rows, 16, [promptSize])] > 0,
                        $"the window of {rows} rows was timed");
            if (measured && backend == BackendType.GgmlCuda && OperatingSystem.IsLinux())
            {
                // The next requests' slots, past those the timing left in the pool, are made in the host blocks it gave back.
                // Nothing wrote those, so their caches come up without a fill (a few may get a block of something else).
                const int later = 10;
                int made = later - model.SlotPoolForTests.Pooled;
                Assert.True(made >= 4, $"{made} new slots");
                long filled = model.CacheZeroFillBytes, cacheBytes = 0;
                for (int i = 0; i < later; i++)
                {
                    Assert.Equal(0, model.EnsureSequenceSlot($"later-{i}", 200));
                    cacheBytes = model.CacheBytesPerCellForTests * model.SlotCapacityForTests($"later-{i}")!.Value;
                }
                filled = model.CacheZeroFillBytes - filled;
                Assert.True(filled < made * cacheBytes / 2, $"{filled} bytes filled for {made} new slots of {cacheBytes} bytes");
                for (int i = 0; i < later; i++) model.OnSequenceReleased($"later-{i}");
            }
            return (output.ToArray(), model.SpecCostTable, measured);
        }

        var without = Run(calibrate: false);
        var first = Run(calibrate: true);
        var second = Run(calibrate: true);

        // The first load measured and wrote the table; the second read the same numbers and measured nothing.
        Assert.True(first.Measured);
        Assert.False(second.Measured);
        SpeculationCostTable table = first.Table!;
        Assert.Equal(table.StepMicros, second.Table!.StepMicros);
        Assert.Equal(table.DraftMicros, second.Table.DraftMicros);
        Assert.Equal(table.PlainMicros, second.Table.PlainMicros);
        // Steps of several sequences were timed too (two and four at least; up to what the scheduler runs at once): their
        // plain step, and their verify at one row a sequence and wider. The second load read the same numbers.
        Assert.True(table.Batches.Count >= 2 && table.Batches[0].Sequences == 2 && table.Batches[1].Sequences == 4,
            $"steps of several sequences: {table.Describe()}");
        Assert.Equal(table.Batches.Count, second.Table.Batches.Count);
        for (int b = 0; b < table.Batches.Count; b++)
        {
            SpeculationCostTable.Batch batch = table.Batches[b];
            Assert.True(batch.PlainMicros > 0 && batch.StepMicros[1] > 0 && batch.StepMicros[2] > 0, $"{batch.Sequences} sequences: {table.Describe()}");
            Assert.True(table.StepTicks(batch.Sequences, 3) > 0 && !double.IsInfinity(table.StepTicks(batch.Sequences, 3)));
            Assert.Equal(batch.StepMicros, second.Table.Batches[b].StepMicros);
            Assert.Equal(batch.DraftMicros, second.Table.Batches[b].DraftMicros);
            Assert.Equal(batch.PlainMicros, second.Table.Batches[b].PlainMicros);
        }
        Assert.Single(Directory.GetFiles(costs, "*.json"));
        Assert.Contains(SpeculationCostTable.BuildId, table.Identity);
        // (The native library too: its kernels may be other ones beside the same assemblies.)
        Assert.NotEqual("", TensorSharp.GGML.GgmlBasicOps.NativeLibraryId);
        Assert.EndsWith("+" + TensorSharp.GGML.GgmlBasicOps.NativeLibraryId, table.Identity);
        // (The processor, where a host's name was: another container on the same kind of machine finds the table.)
        Assert.StartsWith(StandardDecoderModel.SpecCostProcessor(), table.Identity.Split('|')[5]);

        // Every window the trunk takes on this executor is timed, the plain step too, and the drafter's passes.
        Assert.True(table.PlainMicros > 0);
        Assert.True(table.StepMicros[1] > 0 && table.StepMicros[16] > 0);
        for (int rows = 1; rows <= 16; rows++)
            Assert.True(table.StepTicks(rows) > 0 && !double.IsInfinity(table.StepTicks(rows)), $"a {rows}-row verify has a cost");
        Assert.Equal(!blockDraft, table.DraftsPerToken);
        Assert.Contains(table.DraftMicros, micros => micros > 0);

        // A request after a calibration, and after a table read, computes what it does without either.
        Assert.Equal(without.Output, first.Output);
        Assert.Equal(without.Output, second.Output);
    }
}
