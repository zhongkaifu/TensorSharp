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

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void PooledWarmWidthsReplayWithoutLeakingTheDummySequence(bool blockDraft, bool deviceGreedyIds)
    {
        using var scope = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), indexerTopK: 8);
        string draft = blockDraft
            ? Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true)
            : Qwen4ExpSyntheticModelBuilder.WriteMtp(Path.Combine(_dir, "mtp.gguf"), indexerTopK: 8);
        const int promptSize = 24, reserve = 256, proposals = 4;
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
            if (warm)
                Assert.Equal(proposals, model.WarmPooledSpeculativeVerifier(promptSize, reserve, proposals, !blockDraft));
            Assert.Equal(0, model.VerifyWarmupReuses);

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
            if (warm && blockDraft) follows -= proposals;
            return (output.ToArray(), model.VerifyWarmupReuses, follows);
        }

        var baseline = Run(warm: false);
        var warmed = Run(warm: true);
        Assert.Equal(baseline.Output, warmed.Output);
        Assert.Equal(blockDraft ? proposals : 0, warmed.Follows);
        Assert.Equal(proposals, warmed.Reuses);
    }
}
