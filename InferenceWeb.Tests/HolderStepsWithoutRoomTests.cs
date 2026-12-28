// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Models outside the unified contract that give each concurrent request a cache of its own on the device (GLM-5.2, Muse Spark and
// MiniMax-M3.1 on their native executors). Where prompts and answers take turns, a step often carries one request alone while others
// run, and such a step had been taken for that of a request that is alone: it ran on the model's primary cache. On a fake of that
// family, through the scheduler and the engine.
using InferenceWeb.Tests.PrefixCache.Fakes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

public sealed class HolderStepsWithoutRoomTests
{
    private const int Reply = 120;
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(20);

    /// <summary>
    /// The device has slots for two requests, and a third comes. It waits for one of them to end, whether its prompt has a step of
    /// its own or goes beside their tokens, and all three are answered as on a device with room. In a step of its own it was
    /// to run on the primary cache, which had no slot either: that failed the step, and the request with it.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ARequestWithoutASlotWaitsForOne(bool turns)
    {
        async Task<(int[][] Streams, int[] Preemptions, int Refusals)> Three(int slots)
        {
            using var model = new OracleModel(OracleFakes.N().Traits with { NativeSlotLimit = slots, PrimaryGivesItsSlot = true });
            using var engine = new InferenceEngine(model, Configuration(turns), NullLogger.Instance);
            SequenceState[] requests = Requests(3);
            int[][] streams = await Staggered(engine, model, requests);
            return (streams, requests.Select(request => request.PreemptionCount).ToArray(), model.SlotRefusals);
        }

        var roomy = await Three(slots: 5);
        Assert.Equal(0, roomy.Refusals);
        Assert.Equal(new[] { 0, 0, 0 }, roomy.Preemptions);
        var narrow = await Three(slots: 2);
        Assert.True(narrow.Refusals > 0, "there was a slot for each");
        Assert.Equal(new[] { 0, 0 }, narrow.Preemptions[..2]);
        Assert.InRange(narrow.Preemptions[2], 1, 2);
        Assert.Equal(roomy.Streams, narrow.Streams);
    }

    /// <summary>
    /// With speculative decoding every prompt is read once, however many requests run. A step of one request alone speculated on the
    /// primary cache, for which the request there was put out of the model: it read its whole context again at its next step, and put
    /// the other one out.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task SpeculatingRequestsKeepTheirStateBesideEachOther(bool turns)
    {
        async Task<(int[][] Streams, int Read)> Together(SequenceState[] requests)
        {
            using var model = new SpeculatingHolders(OracleFakes.N().Traits with { NativeSlotLimit = 5, PrimaryGivesItsSlot = true });
            using var engine = new InferenceEngine(model,
                Configuration(turns, new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.NGram }), NullLogger.Instance);
            int[][] streams = await Staggered(engine, model, requests);
            Assert.True(model.Verified > 0, "nothing was speculated");
            return (streams, model.ReadByVerify + model.ForwardLengths.Where(tokens => tokens > 1).Sum());
        }

        SequenceState[] both = Requests(2);
        var together = await Together(both);
        Assert.Equal(both.Sum(request => request.PromptTokens.Count), together.Read);
        for (int i = 0; i < both.Length; i++)
            Assert.Equal((await Together([Requests(2)[i]])).Streams[0], together.Streams[i]);
    }

    /// <summary>A verify runs on whatever cache is bound, and leaves it with the rows it was given.</summary>
    private sealed class SpeculatingHolders(OracleTraits traits) : OracleModel(traits), ISpeculativeTarget
    {
        /// <summary>Steps of the speculative path, and the prompt tokens it read.</summary>
        internal int Verified { get; private set; }
        internal int ReadByVerify { get; private set; }

        public int CacheSeqLen => ActiveLength;
        public bool SpecTrunkFollowsBoundCache => true;
        public bool SpecVerifyPersistsAcceptedKv => true;

        public void SpecForward(int[] tokens, float[]? hAllOut, float[] logitsOut, bool allLogitsRows)
        {
            Verified++;
            if (!allLogitsRows && tokens.Length > 1) ReadByVerify += tokens.Length;
            for (int i = 0; i < tokens.Length; i++)
            {
                float[] logits = Forward([tokens[i]]);
                if (allLogitsRows) logits.CopyTo(logitsOut, i * logits.Length);
                else if (i == tokens.Length - 1) logits.CopyTo(logitsOut, 0);
            }
        }

        public void SpecEnsureCapacity(int requiredSeqLen) { }
        public void SpecSnapshotRecurrentState() { }
        public void SpecRestoreRecurrentState() { }
        public void SpecRewindCache(int length) => RewindActive(length);
    }

    /// <param name="turns">No chunk size is chosen: prompts of more than a few tokens and replies take turns.</param>
    private static SchedulerConfig Configuration(bool turns, SpeculationOptions? speculation = null)
        => turns
            ? new()
            {
                BlockSize = 8, NumBlocks = 1024, MaxNumBatchedTokens = 512, SoloPrefillChunkSize = 512, MaxNumRunningSequences = 8,
                EnablePrefixCaching = false, StopRepetition = false, Speculation = speculation ?? SpeculationOptions.Disabled,
            }
            : new()
            {
                BlockSize = 8, NumBlocks = 1024, MaxNumBatchedTokens = 512, MaxPrefillChunkSize = 512, MaxNumRunningSequences = 8,
                EnablePrefixCaching = false, StopRepetition = false, Speculation = speculation ?? SpeculationOptions.Disabled,
            };

    private static SequenceState[] Requests(int count) => Enumerable.Range(0, count).Select(i =>
    {
        SamplingConfig untilTheLimit = SamplingConfig.Greedy;
        untilTheLimit.IgnoreEos = true;
        return new SequenceState("r" + i, Enumerable.Range(0, 300 + 10 * i).Select(t => 1 + 17 * i + t % 60).ToList(), Reply, 8, untilTheLimit);
    }).ToArray();

    /// <summary>The replies to <paramref name="requests"/>, each of which arrives once the one before it has two tokens.</summary>
    private static async Task<int[][]> Staggered(InferenceEngine engine, OracleModel model, SequenceState[] requests)
    {
        var handles = requests.Select(_ => new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously)).ToArray();
        int arrived = 1;
        model.BeforeForward = () =>
        {
            // (Steps take a while: no reply has ended before the next request's prompt has its turn.)
            if (requests[0].OutputTokens.Count > 0) Thread.Sleep(1);
            if (arrived == requests.Length || requests[arrived - 1].OutputTokens.Count < 2) return;
            handles[arrived].SetResult(engine.SubmitRequest(requests[arrived]));
            arrived++;
        };
        handles[0].SetResult(engine.SubmitRequest(requests[0]));
        return await Task.WhenAll(handles.Select(async handle =>
        {
            var tokens = new List<int>();
            InferenceRequestHandle request = await handle.Task;
            await foreach (int token in request.Tokens.ReadAllAsync()) tokens.Add(token);
            await request.Completion;
            Assert.Equal(Reply, tokens.Count);
            return tokens.ToArray();
        })).WaitAsync(Limit);
    }
}
