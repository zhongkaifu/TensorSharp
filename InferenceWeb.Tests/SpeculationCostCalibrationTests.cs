// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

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

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false)]
    [InlineData(true)]
    public void CalibrationTimesTheTrunksWindowsAndItsDrafter_AndARequestAnswersAsWithoutIt_OnCpu(bool blockDraft)
        => CalibratesAndLeavesNoTrace(BackendType.GgmlCpu, blockDraft);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    [InlineData(true)]
    public void CalibrationTimesTheTrunksWindowsAndItsDrafter_AndARequestAnswersAsWithoutIt_OnMetal(bool blockDraft)
        => CalibratesAndLeavesNoTrace(BackendType.GgmlMetal, blockDraft);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public void CalibrationTimesTheTrunksWindowsAndItsDrafter_AndARequestAnswersAsWithoutIt_OnCuda(bool blockDraft)
        => CalibratesAndLeavesNoTrace(BackendType.GgmlCuda, blockDraft);

    /// <summary>
    /// The engine under the measured-cost policy (the trunk has a cost table, the governor is on): what one request and
    /// several decode with their drafts, windows and prompt-lookup chains sized from the table is what they decode
    /// plainly, token for token on the CPU. With a table whose rows are nearly free (the widest windows, every lookup
    /// chain taken) and with one whose rows are dear (narrow windows, exploration rows, parked drafters).
    /// </summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false, 100)]
    [InlineData(true, 100)]
    [InlineData(false, 6_000)]
    [InlineData(true, 6_000)]
    public Task EngineUnderTheMeasuredPolicyDecodesAsPlain_OnCpu(bool blockDraft, int rowMicros)
        => PolicyDecodesAsPlain(BackendType.GgmlCpu, blockDraft, rowMicros, nearTie: 0);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false, 100)]
    [InlineData(true, 100)]
    [InlineData(true, 6_000)]
    public Task EngineUnderTheMeasuredPolicyDecodesAsPlain_OnMetal(bool blockDraft, int rowMicros)
        => PolicyDecodesAsPlain(BackendType.GgmlMetal, blockDraft, rowMicros, nearTie: 5e-2);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false, 100)]
    [InlineData(true, 100)]
    [InlineData(true, 6_000)]
    public Task EngineUnderTheMeasuredPolicyDecodesAsPlain_OnCuda(bool blockDraft, int rowMicros)
        => PolicyDecodesAsPlain(BackendType.GgmlCuda, blockDraft, rowMicros, nearTie: 5e-2);

    private async Task PolicyDecodesAsPlain(BackendType backend, bool blockDraft, int rowMicros, double nearTie)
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
        var windows = new List<int>();
        var served = new List<SequenceState>();
        ModelBase Create() => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: draft) { SpecCostTableForTests = table };
        // Prompts that repeat themselves: prompt lookup has continuations to propose from the first step.
        int[][] prompts =
        [
            Enumerable.Range(0, 48).Select(i => 9 + i % 12).ToArray(),
            Enumerable.Range(0, 40).Select(i => 31 + i % 8).ToArray(),
            Enumerable.Range(0, 36).Select(i => 50 + i % 9).ToArray(),
        ];
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(Create, new SpeculationOptions { Enabled = true },
            $"measured policy, {(blockDraft ? "block" : "chain")} drafter, {rowMicros} us a row, {backend}", maxNew: 40, prompts: prompts,
            nearTie: nearTie, governed: true, verifyObserver: record => windows.Add(record.Window), served: served);
        // Every request's windows were sized from the table (not by the speculator's own window and gate).
        Assert.NotEmpty(windows);
        Assert.NotEmpty(served);
        Assert.All(served, seq => Assert.True(seq.SpecStats?.SizedFromCostTable == true, $"{seq.RequestId} was not sized from the cost table"));
    }

    private void CalibratesAndLeavesNoTrace(BackendType backend, bool blockDraft)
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
            var verifier = (IBatchedSpeculativeTarget)model;
            bool measured = calibrate && model.LoadOrCalibrateSpeculationCosts(options, costs);
            if (calibrate)
            {
                Assert.NotNull(model.SpecCostTable);
                Assert.Null(model.SlotLengthForTests("\u0001spec-costs"));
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
        Assert.Single(Directory.GetFiles(costs, "*.json"));
        Assert.Contains(SpeculationCostTable.BuildId, table.Identity);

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
