// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The cost governor judges a lone request's steps on the unified runtime's batched path, as it judges the solo
// DecodeStep: a step serving one sequence is that sequence's solo step. Ungoverned, it drafted every step whatever the
// drafts cost (Muse-Glimmer-30B's DFlash on an M5 Pro, the runtime's unified step: an essay at 20.9 tok/s against 21.9 plain,
// where the legacy model's governed solo step parked). On a scripted clock; no test here measures real time.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public partial class SpeculativeExecutionTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MultiRequestBatch_UsesOneSamplingDrawForItsAnchor(bool decline)
    {
        const int prompt = 6;
        var model = new FakeBatchedSpeculativeModel
        {
            ResumesAfterGap = true, SupportsBatchedSpecLogits = true, DeclineSampledVerify = decline,
        };
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead };
        var pool = new BlockPool(32, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options, StopRepetition = false }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var settings = new SamplingConfig { Seed = 19, Temperature = 1, TopP = 1, TopK = 0, RepetitionPenalty = 1 };
        SequenceState Active(string id, SamplingConfig config)
        {
            var seq = new SequenceState(id, Enumerable.Range(1, prompt).ToList(), 32, BlockSize, config);
            foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
            seq.AdvanceComputedTokens(prompt);
            seq.Status = SequenceStatus.Running;
            seq.LastLogits = new float[VocabSize];
            model.Start(id, prompt);
            return seq;
        }
        var sampled = Active("sampled", settings);
        var other = Active("greedy", SamplingConfig.Greedy);
        var control = Active("control", settings);
        int first = control.GetOrCreateSampler().Sample(control.LastLogits, control.OutputTokens);
        control.AppendOutputToken(first);
        int second = control.GetOrCreateSampler().Sample(control.LastLogits, control.OutputTokens);
        var work = new List<ScheduledSequenceWork> { new(sampled, 1, false, false), new(other, 1, false, false) };
        var results = new List<SequenceStepResult>();
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        Assert.Equal(!decline, (bool)step.Invoke(executor, new object[] { work, results })!);
        if (!decline)
        {
            Assert.Equal(first, Assert.Single(sampled.OutputTokens));
            Assert.Equal(second, sampled.PendingDeviceToken);
            return;
        }
        Assert.Empty(results);
        Assert.Equal(first, sampled.PendingDeviceToken);
        var ordinaryDraw = typeof(BatchExecutor).GetMethod("TakePendingOrSample", BindingFlags.Static | BindingFlags.NonPublic)!;
        Assert.Equal(first, (int)ordinaryDraw.Invoke(null, new object[] { sampled })!);
        sampled.AppendOutputToken(first);
        Assert.Equal(second, sampled.GetOrCreateSampler().Sample(sampled.LastLogits, sampled.OutputTokens));
    }

    [Theory]
    [InlineData(2, true)]
    [InlineData(2, false)]
    [InlineData(3, true)]
    [InlineData(3, false)]
    public void MultiRequestBatch_ParksLosingDraftsWithoutChangingEitherStream(int width, bool losing)
    {
        const int prompt = 6, steps = 100;
        const long verify = 100_000;
        var clock = new SimulatedClock();
        var model = new FakeBatchedSpeculativeModel
        {
            BatchedSpecCostGovernor = true, ResumesAfterGap = true, Clock = clock, VerifyCost = verify,
            DraftCost = losing ? verify : verify / 100,
        };
        if (losing)
            for (int p = prompt; p < prompt + steps * 5 + 8; p++) model.DraftWrongPositions.Add(p);
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 4, MaxDraftTokensExplicit = true,
            MinDraftProb = 0f,
        };
        var pool = new BlockPool(width * 80, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options, StopRepetition = false }, pool);
        var executor = new BatchExecutor(model, pool, scheduler) { Timestamp = clock.Read };
        var work = new List<ScheduledSequenceWork>();
        for (int lane = 0; lane < width; lane++)
        {
            string id = $"lane-{lane}";
            var seq = new SequenceState(id, Enumerable.Range(1, prompt).ToList(), steps * 6, BlockSize, SamplingConfig.Greedy);
            foreach (var block in pool.AllocateNew(80)!) seq.BlockTable.AppendBlock(block);
            seq.AdvanceComputedTokens(prompt);
            seq.Status = SequenceStatus.Running;
            seq.PendingDeviceToken = model.ExpectedNext(prompt - 1);
            seq.PendingDevicePosition = prompt;
            model.Start(id, prompt);
            work.Add(new ScheduledSequenceWork(seq, 1, false, false));
        }
        int draftingSteps = 0;
        executor.SpecVerifyObserverForTests = record =>
        {
            Assert.Equal(width, record.Ids.Length);
            if (record.Window > 1) draftingSteps++;
        };
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        for (int i = 0; i < steps; i++)
        {
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results })!);
            Assert.Equal(width, results.Count);
            Assert.All(results, result => Assert.Null(result.Error));
        }

        foreach (var item in work)
        {
            SequenceState seq = item.Sequence;
            for (int t = 0; t < seq.OutputTokens.Count; t++)
                Assert.Equal(model.ExpectedNext(prompt - 1 + t), seq.OutputTokens[t]);
            Assert.Equal(seq.NumComputedTokens, model.Length(seq.RequestId));
        }
        Assert.Empty(model.ProtocolViolations);
        Assert.True(losing ? draftingSteps < steps / 4 : draftingSteps > steps * 3 / 4, $"drafted on {draftingSteps} steps");
    }

    /// <summary>
    /// One request on the batched step: a drafter whose drafts cost four verifies and are always rejected is parked by the
    /// governor (its parked steps decode on the plain step: this head picks up after a gap), and one whose drafts are
    /// cheap and kept is never parked. Either way the stream is the trunk's own.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SoloBatchedStep_TheGovernorParksALosingDrafterAndKeepsAWinningOne(bool losing)
    {
        const long verify = 100_000, commit = 1_000;
        const int steps = 120, prompt = 6;
        var clock = new SimulatedClock();
        var model = new FakeBatchedSpeculativeModel
        {
            ResumesAfterGap = true, Clock = clock, VerifyCost = verify, CommitCost = commit,
            DraftCost = losing ? verify : verify / 100,
        };
        if (losing)
            for (int p = 0; p < prompt + steps * 5 + 8; p++) model.DraftWrongPositions.Add(p);
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 4, MaxDraftTokensExplicit = true,
            MinDraftProb = 0f,
        };
        var pool = new BlockPool(256, BlockSize, BlockSize * 4);
        // The fake's stream repeats every 64 tokens: no repetition stop.
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options, StopRepetition = false }, pool);
        var executor = new BatchExecutor(model, pool, scheduler) { Timestamp = clock.Read };
        var seq = new SequenceState("solo", Enumerable.Range(1, prompt).ToList(), steps * 6, BlockSize, SamplingConfig.Greedy);
        foreach (var block in pool.AllocateNew(200)!) seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(prompt);
        seq.Status = SequenceStatus.Running;
        seq.PendingDeviceToken = model.ExpectedNext(prompt - 1);
        seq.PendingDevicePosition = prompt;
        model.Start("solo", prompt);
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;

        var draftedAt = new List<bool>();
        for (int i = 0; i < steps; i++)
        {
            int before = model.DraftStepCalls;
            var results = new List<SequenceStepResult>();
            if (!(bool)step.Invoke(executor, new object[] { new List<ScheduledSequenceWork> { new(seq, 1, false, false) }, results })!)
            {
                // Parked, and this head picks up after a gap: the step is declined with nothing consumed and the request
                // decodes on the plain step, as the unified forward runs it.
                Assert.Empty(results);
                clock.Advance(verify);
                int at = seq.NumComputedTokens;
                seq.AppendOutputToken(seq.PendingDeviceToken ?? model.ExpectedNext(at - 1));
                seq.AdvanceComputedTokens(1);
                seq.PendingDeviceToken = model.ExpectedNext(at);
                seq.PendingDevicePosition = at + 1;
                model.Start("solo", at + 1);
                executor.NoteParkedPlainSteps(new List<SequenceStepResult>
                    { new() { Sequence = seq, TokensForwarded = 1, IsPrefill = false, ForwardElapsedTicks = verify } });
                draftedAt.Add(false);
                continue;
            }
            Assert.All(results, r => Assert.Null(r.Error));
            draftedAt.Add(model.DraftStepCalls > before);
        }

        // The trunk's stream whatever the drafter did.
        for (int t = 0; t < seq.OutputTokens.Count; t++)
            Assert.Equal(model.ExpectedNext(prompt - 1 + t), seq.OutputTokens[t]);
        Assert.Empty(model.ProtocolViolations);
        SpeculationStats stats = seq.SpecStats;
        int draftedSteps = draftedAt.Count(d => d);
        if (losing)
        {
            Assert.True(stats.GovernorLosses > 0, "the governor never judged the losing drafter");
            Assert.True(stats.ParkedSteps > steps / 2, $"parked {stats.ParkedSteps} of {steps} steps");
            Assert.True(draftedSteps < steps / 4, $"the losing drafter ran on {draftedSteps} of {steps} steps");
            // A parked step decoded one token (on the plain step), as a step that verified its anchor alone does.
            Assert.Equal(steps, seq.OutputTokens.Count);
        }
        else
        {
            Assert.Equal(0L, stats.ParkedSteps);
            Assert.True(stats.GovernorWins > 0, "the governor never judged the winning drafter");
            Assert.True(stats.TokensAccepted > steps * 3, $"accepted {stats.TokensAccepted} drafts over {steps} steps");
        }
    }
}
