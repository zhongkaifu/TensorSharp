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
