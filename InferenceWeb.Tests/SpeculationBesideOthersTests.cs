// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Requests that speculate beside others that do not (a request whose slots a driver picks: what writes down the words of somebody who speaks).
// The others' rows take the plain decode step. Where no one has a proposal to verify, the anchors of the speculating requests go with them, in
// one forward: a call's reply, whose voice needs a token every 80 ms, otherwise waited for two.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public partial class SpeculativeExecutionTests
{
    /// <summary>The fake served on the unified path: it notes whose rows every forward computed, and whether it verified them.</summary>
    private sealed class UnifiedSpeculativeModel : FakeBatchedSpeculativeModel, IUnifiedBatchModel, IBatchedSpeculativeTarget
    {
        public List<(bool Verify, string Who, int Window)> Forwards { get; } = new();
        private readonly HashSet<string> _slots = new(StringComparer.Ordinal);

        public bool SupportsUnifiedBatching => true;
        public bool SupportsUnifiedRowIO => true;
        public int EnsureSequenceSlot(string requestId, int reserveTokens)
        {
            if (_slots.Add(requestId)) Start(requestId, 0);
            return Length(requestId);
        }
        public bool HasSequenceState(string requestId) => _slots.Contains(requestId);
        public bool TryRewindSequenceState(string requestId, int tokens) => false;
        public void ReleaseSequenceState(string requestId) => _slots.Remove(requestId);
        public float[] ForwardUnifiedMedia(string requestId, int[] tokens, int start) => throw new NotSupportedException();

        public bool TryForwardUnified(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, float[][] lastRowLogits,
            float[][] features = null)
        {
            lock (Forwards) Forwards.Add((false, string.Join(" ", requestIds.Order()), 1));
            for (int s = 0; s < requestIds.Count; s++)
            {
                Start(requestIds[s], starts[s] + tokens[s].Length);
                lastRowLogits[s] = new float[VocabSize];
                lastRowLogits[s][ExpectedNext(Length(requestIds[s]) - 1)] = 10;
                if (features != null && features[s] != null) Array.Fill(features[s], Length(requestIds[s]));
            }
            return true;
        }

        public bool TryForwardUnifiedRows(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts,
            float[][] inputRows, bool[] wantLogits, float[][] lastRowLogits, float[][] lastHidden)
            => TryForwardUnified(requestIds, tokens, starts, lastRowLogits);

        bool IBatchedSpeculativeTarget.TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, int[] drawn, float[] features, int reservedRows)
        {
            lock (Forwards) Forwards.Add((true, string.Join(" ", requestIds.Order()), window));
            return TryBatchedSpecVerify(requestIds, positions, window, tokens, drawn, features);
        }
    }

    private sealed class TakesWhatIsDrawn : ISequenceStepDriver
    {
        public bool NextNeedsLogits => true;
        public bool NextNeedsHidden => false;
        public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken) => DriverSlot.Text(drawToken());
        public void Dispose() { }
    }

    /// <summary>A speculating reply of 24 tokens beside a driven one of 12, and maybe beside a chat that speculates as well: the forwards of the steps
    /// that all of them decode in, and the reply.</summary>
    private static async Task<(List<(bool Verify, string Who, int Window)[]> Together, int[] Reply, UnifiedSpeculativeModel Model)> BesideADrivenRequest(
        string speculator, bool urgent, bool repeats, bool governed = false, int replies = 24, int drives = 12, int waitedForAfter = int.MaxValue, bool chats = false)
    {
        var model = new UnifiedSpeculativeModel { ResumesAfterGap = true, ExactVerifyWindow = governed, BatchedSpecCostGovernor = governed };
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = speculator, MaxDraftTokens = 4, MaxDraftTokensExplicit = true, MinDraftProb = 0f, GovernorDisabledForTests = !governed,
        };
        var gate = new ComputeGate();
        gate.Close();
        var config = new SchedulerConfig
        {
            MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 64, BlockSize = BlockSize,
            EnablePrefixCaching = false, StopRepetition = false, Speculation = options,
        };
        using var engine = new InferenceEngine(model, config, NullLogger.Instance) { ComputeGate = gate };
        // Where each step that all decode in begins, among the forwards.
        var marks = new List<(int From, bool All)>();
        engine.ScheduledForTests = output =>
        {
            lock (model.Forwards) marks.Add((model.Forwards.Count, output.ScheduledWork.Count == (chats ? 3 : 2) && output.ScheduledWork.All(work => !work.IsPrefill)));
        };
        // (The model's tokens come again after 64 of them: a prompt that holds as many has every next one in it.)
        List<int> prompt = repeats ? Enumerable.Range(0, 80).Select(at => at == 0 ? 1 : model.ExpectedNext(at - 1)).ToList() : Enumerable.Range(1, 6).ToList();
        // (Or somebody waits for the reply from so many windows with proposals on.)
        bool WaitsNow() { lock (model.Forwards) return model.Forwards.Count(forward => forward is { Verify: true, Window: > 1 }) >= waitedForAfter; }
        var reply = new SequenceState("reply", prompt, replies, BlockSize, SamplingConfig.Greedy) { UrgentTokens = urgent ? 99 : 0, IsWaitedFor = WaitsNow };
        var driven = new SequenceState("driven", prompt, drives, BlockSize, SamplingConfig.Greedy) { StepDriver = new TakesWhatIsDrawn() };
        InferenceRequestHandle one = engine.SubmitRequest(reply), other = engine.SubmitRequest(driven);
        InferenceRequestHandle chat = chats ? engine.SubmitRequest(new SequenceState("chat", prompt, replies, BlockSize, SamplingConfig.Greedy)) : one;
        gate.Open();
        InferenceCompletion[] ended = await Task.WhenAll(one.Completion, other.Completion, chat.Completion).WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Null(reply.Error ?? driven.Error);
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Equal((replies, drives, replies), (ended[0].OutputTokenCount, ended[1].OutputTokenCount, ended[2].OutputTokenCount));
        Assert.Empty(model.ProtocolViolations);
        int[] tokens = reply.OutputTokens.ToArray();
        Assert.Equal(Enumerable.Range(0, replies).Select(t => model.ExpectedNext(prompt.Count - 1 + t)), tokens);
        Assert.Equal(Enumerable.Range(0, drives).Select(t => model.ExpectedNext(prompt.Count - 1 + t)), driven.OutputTokens);
        var together = new List<(bool, string, int)[]>();
        for (int i = 0; i < marks.Count; i++)
            if (marks[i].All)
                together.Add(model.Forwards.Skip(marks[i].From).Take((i + 1 < marks.Count ? marks[i + 1].From : model.Forwards.Count) - marks[i].From).ToArray());
        return (together, tokens, model);
    }

    /// <summary>A lookup that finds nothing, or that looks for nothing, for somebody waits for the words: one forward a step.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WhereNoOneHasAProposal_AStepIsOneForward(bool urgent)
    {
        var (together, _, model) = await BesideADrivenRequest(SpeculatorRegistry.NGram, urgent, repeats: false);
        Assert.InRange(together.Count, 10, 12);
        Assert.All(together, step => Assert.Equal((false, "driven reply", 1), Assert.Single(step)));
        // Alone, it takes its own steps again, and its drafter picks up where it is.
        Assert.Contains(model.Forwards, forward => forward is { Verify: true, Who: "reply" });
    }

    /// <summary>A learned drafter goes on from the trunk's rows, and may keep rows of its own for every token: it sees them all, also of words that
    /// somebody waits for and nobody drafts for.</summary>
    [Fact]
    public async Task ALearnedDrafterSeesEveryToken()
    {
        var (together, _, _) = await BesideADrivenRequest(SpeculatorRegistry.DraftHead, urgent: true, repeats: false);
        Assert.InRange(together.Count, 10, 12);
        Assert.All(together, step =>
        {
            Assert.Contains(step, forward => forward is { Verify: true, Who: "reply" });
            Assert.Contains(step, forward => forward is { Verify: false, Who: "driven" });
        });
    }

    /// <summary>A governor that has timed the verified windows (eight, behind one that may be cold) holds plain steps against them (three, behind one):
    /// it gets them beside others too, each timed by itself. It took none of the shared ones, and then nothing was drafted for as long as the others were
    /// there. Where somebody waits for the words by then (<paramref name="waitedFor"/>), it goes on waiting itself: also the one of a spoken reply and a
    /// chat that are verified together (<paramref name="chats"/>).</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task AGovernorGetsTheStepsItWaitsFor(bool waitedFor, bool chats)
    {
        var (together, _, _) = await BesideADrivenRequest(SpeculatorRegistry.NGram, urgent: false, repeats: true, governed: true, replies: 120, drives: 30,
            waitedForAfter: waitedFor ? 9 : int.MaxValue, chats: chats);
        string verified = chats ? "chat reply" : "reply", everyone = chats ? "chat driven reply" : "driven reply";
        string Kind((bool Verify, string Who, int Window)[] step) => step switch
        {
            [(false, var who, 1)] when who == everyone => "shared",
            _ when step.Any(forward => forward is { Verify: true, Window: > 1 } && forward.Who == verified) => "window",
            _ when step.Any(forward => forward is { Verify: true, Window: 1 } && forward.Who == verified) => "apart",
            _ => "other",
        };
        string[] kinds = together.Select(Kind).ToArray();
        Assert.All(kinds[..9], kind => Assert.Equal("window", kind));
        if (waitedFor)
        {
            Assert.DoesNotContain("apart", kinds);
            Assert.All(kinds[9..15], kind => Assert.Equal("shared", kind));
            return;
        }
        // (What it then finds is the clock's: more windows, or a rest from them, which is shared steps again.)
        Assert.All(kinds[9..13], kind => Assert.Equal("apart", kind));
        Assert.DoesNotContain("apart", kinds[13..]);
    }

    /// <summary>What a lookup finds, and what a learned drafter proposes, is verified as ever: in a forward of its own.</summary>
    [Theory]
    [InlineData(SpeculatorRegistry.NGram, true)]
    [InlineData(SpeculatorRegistry.DraftHead, false)]
    public async Task AProposalIsVerifiedBesideTheOthers(string speculator, bool repeats)
    {
        var (together, _, _) = await BesideADrivenRequest(speculator, urgent: false, repeats);
        Assert.Contains(together, step => step.Any(forward => forward is { Verify: true, Who: "reply", Window: > 1 })
            && step.Any(forward => forward is { Verify: false, Who: "driven" }));
    }
}
