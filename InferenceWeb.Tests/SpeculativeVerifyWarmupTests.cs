// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

public sealed class SpeculativeVerifyWarmupTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-verify-warmup-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Theory]
    [InlineData("", false)]
    [InlineData("0", false)]
    [InlineData("10:10", false)]
    [InlineData("10:20:30", false)]
    [InlineData("4119:4327", true)]
    public void ProfileRequiresPromptAndTotalReservation(string profile, bool valid)
    {
        Assert.Equal(valid, StandardDecoderModel.TryParseVerifyWarmupProfile(profile, out int prompt, out int reserve));
        if (!valid) return;
        Assert.Equal(4119, prompt);
        Assert.Equal(4327, reserve);
    }

    /// <summary>Qwen4 takes exact windows, on ggml_cuda too (but for its causal DFlash2 drafter's). NemoChonkDFlashTests has the classes.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void ALoadRunsTheWindowsOfItsRequests_OnCpu() => WarmsQwen4Windows(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlCuda)]
    public void ALoadRunsTheWindowsOfItsRequests_OnCuda() => WarmsQwen4Windows(BackendType.GgmlCuda);

    private void WarmsQwen4Windows(BackendType backend)
    {
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), indexerTopK: 8);
        string draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true);
        AssertWarmsTheWindows(() => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: draft), classes: false);
    }

    /// <summary>A load runs every window that a lone request's verify can take where they come in classes, else the counts to the drafter's
    /// preferred window; and the first request then decodes as without the warm-up.</summary>
    internal static void AssertWarmsTheWindows(Func<StandardDecoderModel> open, bool classes)
    {
        using var scope = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        float[] First(bool warm)
        {
            using StandardDecoderModel model = open();
            var verifier = (IBatchedSpeculativeTarget)model;
            int widest = verifier.BatchedSpecWindow(1);
            int[] windows = Enumerable.Range(2, widest - 1).Select(rows => verifier.SelectBatchedVerifyWindow(rows, widest, [0])).Distinct().Order().ToArray();
            Assert.Equal(classes, windows.Length < widest - 1);
            Assert.Equal(classes ? windows : Enumerable.Range(2, model.VerifyWarmRows().Length), model.VerifyWarmRows());
            if (warm) model.WarmUpKernels();
            Assert.Equal(0, model.EnsureSequenceSlot("real", 64));
            var logits = new float[1][];
            Assert.True(model.TryForwardUnified(["real"], [Enumerable.Range(9, 24).ToArray()], [0], logits));
            return logits[0];
        }
        Assert.Equal(First(warm: false), First(warm: true));
    }

    /// <summary>A warm-up verify that finds no device memory costs the load its warm-up, not the load: it ended with the exception. A hybrid's verify keeps the
    /// states of every row of its window, so the wider ones are the first that do not fit beside a model that fills the device.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void AVerifyWithoutMemoryLeavesTheLoadGoingOn()
    {
        using var scope = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), indexerTopK: 8);
        string draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true);
        float[] First(int widest, out string said)
        {
            using var model = new Qwen4ExpRuntimeModel(target, BackendType.GgmlCpu, draftModelPath: draft);
            Assert.True(model.VerifyWarmRows().Length > 2);
            int refused = 0;
            model.GraphAllocationFailureForTests = (rows, snapshots) => snapshots && rows[0] > widest && ++refused > 0;
            TextWriter error = Console.Error;
            var written = new StringWriter();
            Console.SetError(written);
            try { model.WarmUpKernels(); }
            finally { Console.SetError(error); }
            Assert.Equal(widest < int.MaxValue, refused > 0);
            model.GraphAllocationFailureForTests = null;
            said = written.ToString();
            Assert.Equal(0, model.EnsureSequenceSlot("real", 64));
            var logits = new float[1][];
            Assert.True(model.TryForwardUnified(["real"], [Enumerable.Range(9, 24).ToArray()], [0], logits));
            return logits[0];
        }
        float[] expected = First(int.MaxValue, out string quiet);
        Assert.DoesNotContain("verify of", quiet);
        Assert.Equal(expected, First(2, out string warned));
        Assert.Contains("verify of 3 rows found no device memory", warned);
    }

    /// <summary>The warmed plans serve the first request whatever a request before it verified on buffers of its own, allocated then
    /// or (<paramref name="regrow"/>) made anew for a wider window: only the plans over the freed ones go.</summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false, false, false)]
    [InlineData(false, true, false)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(false, false, true)]
    [InlineData(true, false, true)]
    public void AnotherRequestsVerifyBuffersLeaveTheWarmedPlans(bool blockDraft, bool deviceGreedyIds, bool regrow)
    {
        using var scope = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), indexerTopK: 8);
        string draft = blockDraft
            ? Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true)
            : Qwen4ExpSyntheticModelBuilder.WriteMtp(Path.Combine(_dir, "mtp.gguf"), indexerTopK: 8);
        const int promptSize = 24, reserve = 1024, proposals = 4;
        int[] prompt = Enumerable.Range(9, promptSize).ToArray();

        (int[] Output, int Reuses, int Follows) Run(bool warm)
        {
            using var model = new Qwen4ExpRuntimeModel(target, BackendType.GgmlCpu, draftModelPath: draft)
            {
                GreedyIdHeadsForTests = deviceGreedyIds,
            };
            var verifier = (IBatchedSpeculativeTarget)model;
            Assert.Equal(blockDraft ? DraftHeadKind.Block : DraftHeadKind.PerToken, model.DraftHeadKind);
            if (blockDraft) Assert.True(verifier.BatchedSpecVerifyKeepsDrafter);
            // Keep a distinct holder for an intervening short request, such as an HTTP readiness probe.
            string[] shortIds = ["short"];
            Assert.Equal(0, model.EnsureSequenceSlot(shortIds[0], 64));
            if (warm)
                Assert.Equal(proposals, model.WarmPooledSpeculativeVerifier(promptSize, reserve, proposals, !blockDraft));
            Assert.True(model.TryForwardUnified(shortIds, [[31, 29, 13]], [0], new float[1][]));
            using (verifier.BeginBatchedSpeculation())
            {
                verifier.BindDraftState(shortIds[0]);
                VerifyShortWindow(3, 2);
                if (regrow) VerifyShortWindow(4, proposals + 1);
            }
            verifier.ReleaseDraftState(shortIds[0]);
            model.OnSequenceReleased(shortIds[0]);
            Assert.Equal(0, model.VerifyWarmupReuses);

            void VerifyShortWindow(int start, int width)
            {
                int[] tokens = Enumerable.Range(51, width).ToArray();
                float[]? features = blockDraft ? null : new float[width * model.SpecFeatureSize];
                Assert.True(verifier.TryBatchedSpecVerify(shortIds, [start], width, tokens, new int[width], features!));
                verifier.CommitBatchedSpecVerify(shortIds, [start], [1]);
            }

            string[] ids = ["real"];
            Assert.Equal(0, model.EnsureSequenceSlot(ids[0], reserve));
            Assert.True(model.TryForwardUnified(ids, [prompt], [0], new float[1][]));
            int[] position = [promptSize];
            var output = new List<int>();
            using (verifier.BeginBatchedSpeculation())
            {
                verifier.BindDraftState(ids[0]);
                for (int width = proposals + 1; width >= 2; width--)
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
            int follows = model.VerifyFollows;
            if (blockDraft) follows -= (warm ? proposals : 0) + (regrow ? 2 : 1);
            return (output.ToArray(), model.VerifyWarmupReuses, follows);
        }

        var baseline = Run(warm: false);
        var warmed = Run(warm: true);
        Assert.Equal(baseline.Output, warmed.Output);
        Assert.Equal(blockDraft ? proposals : 0, warmed.Follows);
        Assert.Equal(proposals, warmed.Reuses);
    }
}
