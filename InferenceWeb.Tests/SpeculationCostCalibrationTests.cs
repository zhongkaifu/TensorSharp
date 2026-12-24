// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using TensorSharp;
using TensorSharp.Models;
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
