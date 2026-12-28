// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Steps none of whose forwards finds device memory. A step runs its requests in several forwards (a prompt's rows apart from the
// decode tokens, for one), and a forward without memory leaves its requests waiting for the others to progress. Where the others
// find none either, the same step came again for ever: no reply went on, no request ended, and the worker spun. On a model without a
// device whose forwards say that no request ran a row, through the scheduler and the engine.
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

public sealed class StepsWithoutProgressTests
{
    private const int Reply = 12, ForEver = int.MaxValue;
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(20);

    /// <summary>What runs when the memory ends.</summary>
    public enum Running
    {
        /// <summary>Two replies and the prompt that arrives beside them: a forward for the prompt, one for the replies.</summary>
        RepliesAndAPrompt,
        /// <summary>Two replies and two such prompts.</summary>
        RepliesAndPrompts,
        /// <summary>Three prompts, each in a forward of its own.</summary>
        PromptsApart,
        /// <summary>Three prompts in one forward.</summary>
        Prompts,
        /// <summary>Three replies in one forward.</summary>
        Replies,
    }

    /// <summary>Each of them, in steps that carry prompts and replies together (a chunk size was chosen), and where the two take turns.</summary>
    public static TheoryData<Running, bool> Everything
    {
        get
        {
            var all = new TheoryData<Running, bool>();
            foreach (Running running in Enum.GetValues<Running>())
                foreach (bool turns in new[] { false, true }) all.Add(running, turns);
            return all;
        }
    }

    /// <summary>No forward finds memory again, whatever it carries. Every request ends with the typed error - what a client that has
    /// text already gets at the end of its stream, and the others as their answer - within as many steps as it takes to pause and
    /// refuse them one by one (twice as many where the replies and the prompts must have had their turn before one is paused), no slot
    /// stays behind, and the next request is served.</summary>
    [Theory]
    [MemberData(nameof(Everything))]
    public async Task RequestsThatNeverFindRoomAreRefusedOneByOne(Running running, bool turns)
    {
        Served roomy = await Serve(running, refusals: 0, turns), served = await Serve(running, ForEver, turns);

        int requests = served.Streams.Length;
        Assert.All(served.Errors, error => Assert.IsType<DeviceMemoryExhaustedException>(error));
        Assert.All(served.Streams.Zip(roomy.Streams), s => Assert.Equal(s.Second.Take(s.First.Length), s.First));
        Assert.Equal(running is Running.RepliesAndAPrompt or Running.RepliesAndPrompts ? 2 : running == Running.Replies ? 3 : 0,
            served.Streams.Count(stream => stream.Length > 0));
        Assert.InRange(served.StepsWithoutRoom, requests, requests * (requests + 1) / (turns ? 1 : 2));
        Assert.Equal(roomy.Next, served.Next);
    }

    /// <summary>Memory comes back after some forwards without: every request finishes, with the reply it gives where there always was
    /// memory, no token lost or streamed twice.</summary>
    [Theory]
    [InlineData(Running.RepliesAndAPrompt, 1)]   // the prompt's forward only: the replies go on beside it
    [InlineData(Running.RepliesAndAPrompt, 2)]   // the whole step
    [InlineData(Running.RepliesAndAPrompt, 3)]   // and the replies' next one
    [InlineData(Running.RepliesAndPrompts, 2)]
    [InlineData(Running.RepliesAndPrompts, 4)]
    [InlineData(Running.PromptsApart, 3)]
    [InlineData(Running.PromptsApart, 5)]
    [InlineData(Running.Prompts, 1)]
    [InlineData(Running.Replies, 2)]
    public async Task EveryRequestFinishesOnceThereIsRoomAgain(Running running, int refusals)
    {
        foreach (bool turns in new[] { false, true })
        {
            Served roomy = await Serve(running, refusals: 0, turns), served = await Serve(running, refusals, turns);

            Assert.All(served.Errors, Assert.Null);
            Assert.Equal(refusals, served.Refused);
            Assert.All(roomy.Streams, stream => Assert.Equal(Reply, stream.Length));
            Assert.Equal(roomy.Streams, served.Streams);
            Assert.Equal(roomy.Next, served.Next);
        }
    }

    /// <summary>
    /// Where prompts and replies take turns a step carries one kind alone, and that it found no memory says nothing of the other. A prompt
    /// whose step finds none beside a reply keeps its slot and the rows it has computed: the reply has its turn, goes on to its
    /// end, and the prompt goes on from there. It had given its slot back at once, and all of its rows were computed again.
    /// </summary>
    [Fact]
    public async Task APromptWithoutRoomKeepsItsRowsWhileAReplyGoesOn()
    {
        async Task<(int[][] Streams, int[] Preemptions, int Refused)> Together(bool narrow)
        {
            var model = new UnifiedOnlyOracle { ContextLength = 8192 };
            using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default, turns: true), NullLogger.Instance);
            SamplingConfig untilTheLimit = SamplingConfig.Greedy;
            untilTheLimit.IgnoreEos = true;
            var reply = new SequenceState("reply", Enumerable.Range(1, 20).ToList(), 200, 8, untilTheLimit);
            SequenceState prompt = Request("prompt", 3000, seed: 40);
            var late = new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously);
            int refused = 0;
            model.BeforeForward = ids =>
            {
                if (reply.OutputTokens.Count == 3 && !late.Task.IsCompleted) late.SetResult(engine.SubmitRequest(prompt));
                // (A step of the reply takes a while: it has not ended before the prompt's turn comes again.)
                if (ids.Contains("reply")) Thread.Sleep(1);
                else if (narrow && prompt.NumComputedTokens > 0 && !reply.Status.IsFinished() && ++refused > 0) throw NoRoom();
            };
            Task<(int[] Tokens, Exception? Error)> replied = Read(engine.SubmitRequest(reply)), prompted = Read(await late.Task.WaitAsync(Limit));
            (int[] Tokens, Exception? Error)[] both = await Task.WhenAll(replied, prompted).WaitAsync(Limit);
            Assert.All(both, one => Assert.Null(one.Error));
            return (both.Select(one => one.Tokens).ToArray(), [reply.PreemptionCount, prompt.PreemptionCount], refused);
        }

        var roomy = await Together(narrow: false);
        var narrow = await Together(narrow: true);
        Assert.Equal(new[] { 200, Reply }, roomy.Streams.Select(stream => stream.Length));
        Assert.True(narrow.Refused > 0, "the prompt always found room");
        Assert.Equal(new[] { 0, 0 }, narrow.Preemptions);
        Assert.Equal(roomy.Streams, narrow.Streams);
    }

    /// <summary>The other way round: a reply waits for room to grow, alone in its steps, beside a prompt that has memory. The prompt has its
    /// turns, and the reply grows once that request has ended. After two such steps the prompt, the younger, had given its slot
    /// back for the reply.</summary>
    [Fact]
    public async Task AReplyThatWaitsToGrowLeavesAPromptItsTurns()
    {
        var model = new UnifiedOnlyOracle { ContextLength = 8192 };
        model.RunningGrowthWaits = id => id == "reply" && model.LiveSlots.Count > 1;
        using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default with { KvGenerationReserveMax = 1 }, turns: true, step: 64),
            NullLogger.Instance);
        // The reply's slot is full after eight tokens; the prompt takes 79 steps, and the reply has one at least after each.
        SequenceState reply = Request("reply", 2_040, seed: 1, openEnded: true), prompt = Request("prompt", 5_000, seed: 40);
        var late = new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously);
        model.BeforeForward = _ =>
        {
            if (reply.OutputTokens.Count == 2 && !late.Task.IsCompleted) late.SetResult(engine.SubmitRequest(prompt));
        };
        Task<(int[] Tokens, Exception? Error)> replied = Read(engine.SubmitRequest(reply)), prompted = Read(await late.Task.WaitAsync(Limit));
        (int[] Tokens, Exception? Error)[] both = await Task.WhenAll(replied, prompted).WaitAsync(Limit);

        Assert.All(both, one => Assert.Equal((Reply, null), (one.Tokens.Length, one.Error)));
        Assert.True(model.RunningWaits > 2, $"the reply waited {model.RunningWaits} times to grow");
        Assert.Equal(new[] { 0, 0 }, new[] { reply.PreemptionCount, prompt.PreemptionCount });
    }

    /// <summary>What a request gives back while a reply waits to grow is the reply's: a request that had come later was admitted into that room,
    /// and the reply waited for its end too, and for the next one's.</summary>
    /// <param name="continues">The later request is a conversation's next turn: it holds room from its admission, which is planned before the
    /// reply's slot grows.</param>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AReplyThatWaitsToGrowHasFreedRoomBeforeALaterRequest(bool continues)
    {
        // Each slot takes 2,048 tokens of the device's 4,096. The reply's is full after eight tokens, and twice the size has room only alone.
        var model = new UnifiedOnlyOracle { ContextLength = 8192, DeviceRoomTokens = 4_096 };
        using var engine = new InferenceEngine(model,
            Configuration(ExecutionOptions.Default with { KvGenerationReserveMax = 1 }, prefixCache: continues, turns: true), NullLogger.Instance);
        SequenceState turn = Request("turn", 40, seed: 3, scope: "conversation");
        if (continues) Assert.Null((await Read(engine.SubmitRequest(turn)).WaitAsync(Limit)).Error);
        await engine.WhenStepSettledAsync().WaitAsync(Limit);
        SequenceState reply = Request("reply", 2_040, seed: 1, openEnded: true, scope: "reply");
        var late = new SequenceState("late", turn.PromptTokens.Concat(turn.OutputTokens).Concat(Enumerable.Range(0, 300).Select(i => 60 + i % 70)).ToList(),
            Reply, 8, reply.SamplingConfig, cacheScope: "conversation");
        var other = new SequenceState("other", Enumerable.Range(0, 300).Select(i => 20 + i % 60).ToList(), 60, 8, reply.SamplingConfig, cacheScope: "other");
        var submitted = new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously);
        bool? replied = null;
        model.BeforeForward = ids =>
        {
            if (reply.OutputTokens.Count == 2 && !submitted.Task.IsCompleted) submitted.SetResult(engine.SubmitRequest(late));
            if (ids.Contains("late")) replied ??= reply.Status.IsFinished();
            // (The other's reply takes a while: it has not ended before the first one needs room.)
            if (other.OutputTokens.Count > 0 && ids.Contains("other")) Thread.Sleep(1);
        };
        Task<(int[] Tokens, Exception? Error)> first = Read(engine.SubmitRequest(reply)), second = Read(engine.SubmitRequest(other));
        (int[] Tokens, Exception? Error)[] all = await Task.WhenAll(first, second, Read(await submitted.Task.WaitAsync(Limit))).WaitAsync(Limit);

        Assert.All(all, one => Assert.Null(one.Error));
        Assert.Equal(new[] { Reply, 60, Reply }, all.Select(one => one.Tokens.Length));
        Assert.True(engine.ExecutorForTests.SlotGrowthWaitsForTests > 0, "the reply never waited to grow");
        Assert.True(replied, "the later request took the room the reply waited for");
        Assert.Equal(new[] { 0, 0 }, new[] { reply.PreemptionCount, other.PreemptionCount });
        Assert.Equal(continues, late.PrefixCacheReusedTokens >= 40);
    }

    /// <summary>
    /// A waiting request may hold a slot: the state its prompt continues became its own when it was to be admitted, and the step then
    /// had no tokens left for a whole chunk of it, where a model reads prompts in chunks, or groups of media rows, that are not cut. What
    /// waits never ends. A reply that finds no room to grow has that slot's too, and the conversation in it is kept for the waiting
    /// request: the reply had waited for it for ever, and every later request with it.
    /// </summary>
    [Fact]
    public async Task AWaitingRequestKeepsNoSlotThatAReplyNeeds()
    {
        var model = new UnifiedOnlyOracle { ContextLength = 8192 };
        using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default with { KvGenerationReserveMax = 1 }, prefixCache: true),
            NullLogger.Instance);
        engine.SchedulerForTests.SetCanonicalPrefillChunk(32);
        SequenceState turn = Request("turn", 40, seed: 3, scope: "conversation");
        Assert.Null((await Read(engine.SubmitRequest(turn)).WaitAsync(Limit)).Error);
        await engine.WhenStepSettledAsync().WaitAsync(Limit);
        // The reply's slot is full after eight tokens. Until then every step carries its token and 32 of the other's 800: of a step's 64
        // tokens 31 are left, too few for a chunk of the conversation's next turn.
        SequenceState reply = Request("reply", 2_040, seed: 1, openEnded: true, scope: "reply"), other = Request("other", 800, seed: 20, scope: "other");
        var next = new SequenceState("next", turn.PromptTokens.Concat(turn.OutputTokens).Concat(Enumerable.Range(0, 2_000).Select(i => 60 + i % 70)).ToList(),
            Reply, 8, reply.SamplingConfig, cacheScope: "conversation");
        TaskCompletionSource<InferenceRequestHandle> second = new(TaskCreationOptions.RunContinuationsAsynchronously),
            third = new(TaskCreationOptions.RunContinuationsAsynchronously);
        bool heldASlot = false;
        bool? grew = null;
        int stoodAt = int.MaxValue;
        model.RunningGrowthWaits = id =>
        {
            if (id != "reply" || model.LiveSlots.Count == 1) return false;
            stoodAt = reply.NumComputedTokens;
            return true;
        };
        model.BeforeForward = ids =>
        {
            if (reply.OutputTokens.Count == 2 && !second.Task.IsCompleted) second.SetResult(engine.SubmitRequest(other));
            if (other.NumComputedTokens > 0 && !third.Task.IsCompleted) third.SetResult(engine.SubmitRequest(next));
            heldASlot |= next.Status == SequenceStatus.Waiting && model.HasSequenceState("next");
            if (ids.Contains("next")) grew ??= reply.NumComputedTokens > stoodAt;
        };
        Task<(int[] Tokens, Exception? Error)> first = Read(engine.SubmitRequest(reply));
        (int[] Tokens, Exception? Error)[] all = await Task.WhenAll(first, Read(await second.Task.WaitAsync(Limit)), Read(await third.Task.WaitAsync(Limit)))
            .WaitAsync(Limit);

        Assert.All(all, one => Assert.Equal((Reply, null), (one.Tokens.Length, one.Error)));
        Assert.True(heldASlot, "the waiting request never held a slot");
        Assert.True(model.RunningWaits > 0, "the reply never waited to grow");
        Assert.True(grew, "the next turn ran before the reply had its room");
        Assert.Equal(new[] { 0, 0, 0 }, new[] { reply, other, next }.Select(request => request.PreemptionCount));
        Assert.True(next.PrefixCacheReusedTokens >= 40, $"the next turn continued {next.PrefixCacheReusedTokens} tokens of its conversation");
        await engine.WhenStepSettledAsync().WaitAsync(Limit);
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>
    /// The same where it is a prompt whose rows find no memory beside a reply. The waiting request does not take its slot again before
    /// that prompt has been read. It had it at the next step, ahead of the prompt: that stood still until the reply ended, and at
    /// every step until then a cached state was taken over and handed back.
    /// </summary>
    [Fact]
    public async Task AWaitingRequestKeepsNoSlotThatAPromptNeeds()
    {
        const int Long = 400;
        var model = new UnifiedOnlyOracle { ContextLength = 8192 };
        using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default, prefixCache: true), NullLogger.Instance);
        engine.SchedulerForTests.SetCanonicalPrefillChunk(32);
        SequenceState turn = Request("turn", 40, seed: 3, scope: "conversation");
        Assert.Null((await Read(engine.SubmitRequest(turn)).WaitAsync(Limit)).Error);
        await engine.WhenStepSettledAsync().WaitAsync(Limit);
        // Every step carries the reply's token and 32 of the prompt's 800, and has 31 left: too few for a chunk of the conversation's next turn.
        var reply = new SequenceState("reply", Enumerable.Range(0, 20).Select(i => 1 + i).ToList(), Long, 8, turn.SamplingConfig, cacheScope: "reply");
        SequenceState prompt = Request("prompt", 800, seed: 20, scope: "prompt");
        var next = new SequenceState("next", turn.PromptTokens.Concat(turn.OutputTokens).Concat(Enumerable.Range(0, 2_000).Select(i => 60 + i % 70)).ToList(),
            Reply, 8, turn.SamplingConfig, cacheScope: "conversation");
        TaskCompletionSource<InferenceRequestHandle> second = new(TaskCreationOptions.RunContinuationsAsynchronously),
            third = new(TaskCreationOptions.RunContinuationsAsynchronously);
        int refused = 0, writtenWhenRead = 0;
        model.BeforeForward = ids =>
        {
            if (reply.OutputTokens.Count == 2 && !second.Task.IsCompleted) second.SetResult(engine.SubmitRequest(prompt));
            if (prompt.NumComputedTokens > 0 && !third.Task.IsCompleted) third.SetResult(engine.SubmitRequest(next));
            if (writtenWhenRead == 0 && prompt.OutputTokens.Count > 0) writtenWhenRead = reply.OutputTokens.Count;
            if (!ids.Contains("prompt") || next.Status != SequenceStatus.Waiting || !model.HasSequenceState("next")) return;
            refused++;
            throw NoRoom();
        };
        Task<(int[] Tokens, Exception? Error)> first = Read(engine.SubmitRequest(reply));
        (int[] Tokens, Exception? Error)[] all = await Task.WhenAll(first, Read(await second.Task.WaitAsync(Limit)), Read(await third.Task.WaitAsync(Limit)))
            .WaitAsync(Limit);

        Assert.Equal(new[] { Long, Reply, Reply }, all.Select(one => one.Tokens.Length));
        Assert.All(all, one => Assert.Null(one.Error));
        // The state was taken over once in vain, and once to go on from.
        Assert.Equal((1, 2), (refused, model.Materializations));
        // 25 chunks, one of them asked for twice.
        Assert.InRange(writtenWhenRead, 20, 40);
        Assert.Equal(new[] { 0, 0, 0 }, new[] { reply, prompt, next }.Select(request => request.PreemptionCount));
        Assert.True(next.PrefixCacheReusedTokens >= 40, $"the next turn continued {next.PrefixCacheReusedTokens} tokens of its conversation");
        await engine.WhenStepSettledAsync().WaitAsync(Limit);
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>A reply waits for room to grow its slot, beside a request whose own forward finds none: neither ran, and each waited for
    /// the other. The other gives its slot back, the reply goes on to its end, and the other is refused when it is alone. A spoken reply
    /// (a driver chooses its slots) waits to grow like any other, but never for a forward's memory: a forward that carries one ends it,
    /// so where nothing ran there always is a request that can be computed again.</summary>
    [Theory]
    [InlineData(false, false, 0)]   // beside a prompt
    [InlineData(false, false, 3)]   // beside another reply
    [InlineData(false, true, 3)]    // beside a spoken reply
    [InlineData(true, false, 0)]    // a spoken reply that waits, beside the same three
    [InlineData(true, false, 3)]
    [InlineData(true, true, 3)]
    public async Task AReplyThatWaitsToGrowGoesOnBesideARequestWithoutRoom(bool spoken, bool otherSpoken, int otherTokens)
    {
        var model = new UnifiedOnlyOracle { RowIO = spoken || otherSpoken };
        model.RunningGrowthWaits = id => id == "reply" && model.LiveSlots.Count > 1;
        using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default with { KvGenerationReserveMax = 1 }), NullLogger.Instance);
        // Its slot grows with the reply, 2,048 tokens at a time: after eight it is full.
        SequenceState reply = Request("reply", 2_040, seed: 1, openEnded: true, spoken: spoken), other = Request("other", 14, seed: 40, spoken: otherSpoken);
        var late = new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously);
        model.BeforeForward = ids =>
        {
            if (ids.Contains("other") && !ids.Contains("reply") && other.OutputTokens.Count >= otherTokens) throw NoRoom();
            if (reply.OutputTokens.Count == 2 && !late.Task.IsCompleted) late.SetResult(engine.SubmitRequest(other));
        };

        Task<(int[] Tokens, Exception? Error)> replied = Read(engine.SubmitRequest(reply));
        Task<(int[] Tokens, Exception? Error)> refused = Read(await late.Task.WaitAsync(Limit));

        (int[] tokens, Exception? error) = await replied.WaitAsync(Limit);
        Assert.Null(error);
        Assert.Equal(Reply, tokens.Length);
        Assert.True(model.RunningWaits > 0, "the reply never waited to grow");
        (tokens, error) = await refused.WaitAsync(Limit);
        Assert.IsType<DeviceMemoryExhaustedException>(error);
        Assert.InRange(tokens.Length, otherTokens, otherTokens == 0 ? 0 : Reply - 1);
        await engine.WhenStepSettledAsync().WaitAsync(Limit);   // (the error reaches the client before the step gives its slot back)
        Assert.Empty(model.LiveSlots);
    }

    /// <summary>What a running reply has no more of.</summary>
    public enum ShortOf
    {
        /// <summary>Room to grow its slot on the device, which the other one holds.</summary>
        Room,
        /// <summary>Blocks of the K/V pool.</summary>
        Blocks,
    }

    /// <summary>Two replies and neither can go on: each needs what the other holds. The younger gives its room back and is computed again
    /// from its tokens - but not a spoken one, whose slots a driver chose: computed again it went on from other rows than it had said, and
    /// no one was told. Beside a spoken reply the other one gives its room back, whichever is older; of two spoken ones the younger ends
    /// with an error, and the older goes on. One that waits to grow and one that waits for blocks waited for each other for ever.</summary>
    [Theory]
    [InlineData(false, ShortOf.Room, true, ShortOf.Room)]
    [InlineData(true, ShortOf.Room, true, ShortOf.Room)]
    [InlineData(false, ShortOf.Blocks, true, ShortOf.Blocks)]
    [InlineData(true, ShortOf.Blocks, true, ShortOf.Blocks)]
    [InlineData(false, ShortOf.Room, false, ShortOf.Blocks)]
    [InlineData(false, ShortOf.Room, true, ShortOf.Blocks)]
    [InlineData(true, ShortOf.Room, true, ShortOf.Blocks)]
    [InlineData(false, ShortOf.Blocks, true, ShortOf.Room)]
    [InlineData(true, ShortOf.Blocks, true, ShortOf.Room)]
    public async Task ASpokenReplyIsNotComputedAgainForAnothersRoom(bool olderSpoken, ShortOf olderNeeds, bool youngerSpoken, ShortOf youngerNeeds)
    {
        async Task<((int[] Tokens, Exception? Error)[] Replies, int[] Preemptions)> Together(bool narrow)
        {
            var model = new UnifiedOnlyOracle { RowIO = true };
            if (narrow) model.RunningGrowthWaits = _ => model.LiveSlots.Count > 1;
            // (A slot of 2,048 tokens is full after eight tokens of its reply, and three blocks of the shorter one are.)
            int blocks = 1024;
            if (narrow && (olderNeeds == ShortOf.Blocks || youngerNeeds == ShortOf.Blocks))
                model.ContextLength = 8 * (blocks = olderNeeds == youngerNeeds ? 3 + 3 : 257 + 3);   // (the engine's pool holds a context)
            using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default with { KvGenerationReserveMax = 1 }, blocks: blocks),
                NullLogger.Instance);
            SequenceState Reply(string id, ShortOf needs, int seed, bool spoken)
                => needs == ShortOf.Room ? Request(id, 2_040, seed, openEnded: true, spoken: spoken) : Request(id, 16, seed, spoken: spoken);
            SequenceState[] requests = [Reply("older", olderNeeds, 1, olderSpoken), Reply("younger", youngerNeeds, 40, youngerSpoken)];
            var handles = new Task<InferenceRequestHandle>[2];
            var gate = new ComputeGate();
            gate.Close();
            engine.ComputeGate = gate;
            var late = new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously);
            int first = olderNeeds == ShortOf.Room ? 0 : 1;
            for (int i = 0; i < 2; i++)
                handles[i] = i == first || olderNeeds == youngerNeeds ? Task.FromResult(engine.SubmitRequest(requests[i])) : late.Task;
            model.BeforeForward = _ =>   // the shorter one comes once the other replies: they need more at the same time
            {
                if (olderNeeds != youngerNeeds && requests[first].OutputTokens.Count == 2 && !late.Task.IsCompleted)
                    late.SetResult(engine.SubmitRequest(requests[1 - first]));
            };
            gate.Open();
            var replies = await Task.WhenAll(handles.Select(async handle => await Read(await handle.WaitAsync(Limit)))).WaitAsync(Limit);
            await engine.WhenStepSettledAsync().WaitAsync(Limit);
            Assert.Empty(model.LiveSlots);
            return (replies, requests.Select(r => r.PreemptionCount).ToArray());
        }

        var roomy = await Together(narrow: false);
        Assert.Equal(new[] { 0, 0 }, roomy.Preemptions);
        Assert.All(roomy.Replies, reply => Assert.Equal((Reply, null), (reply.Tokens.Length, reply.Error)));
        var narrow = await Together(narrow: true);
        Assert.Null(narrow.Replies[0].Error);
        Assert.Equal(roomy.Replies[0].Tokens, narrow.Replies[0].Tokens);
        if (olderSpoken && youngerSpoken)
        {
            Assert.Equal(new[] { 0, 0 }, narrow.Preemptions);
            Assert.IsAssignableFrom<InvalidOperationException>(narrow.Replies[1].Error);
            Assert.InRange(narrow.Replies[1].Tokens.Length, 1, Reply - 1);
            Assert.Equal(roomy.Replies[1].Tokens.Take(narrow.Replies[1].Tokens.Length), narrow.Replies[1].Tokens);
            return;
        }
        Assert.Null(narrow.Replies[1].Error);
        Assert.Equal(roomy.Replies[1].Tokens, narrow.Replies[1].Tokens);
        Assert.Equal(youngerSpoken ? new[] { 1, 0 } : new[] { 0, 1 }, narrow.Preemptions);
    }

    /// <summary>A driver that takes the token the sampler draws, every slot.</summary>
    private sealed class DrawnSlots : ISequenceStepDriver
    {
        public bool NextNeedsLogits => true;
        public bool NextNeedsHidden => false;
        public DriverSlot Next(float[]? logits, float[]? hidden, Func<int> drawToken) => DriverSlot.Text(drawToken());
        public void Dispose() { }
    }

    /// <summary>The next turn of a conversation gives its slot back before it ran anything: the state it continues goes back to the prefix
    /// cache, and the turn continues it once it is admitted again.</summary>
    [Theory]
    [InlineData(true)]    // beside a reply, the turn's rows in a forward of their own
    [InlineData(false)]   // beside another turn, both in one forward
    public async Task ATurnThatGivesItsSlotBackKeepsItsConversation(bool besideAReply)
    {
        async Task<(int[] Stream, int Reused, int Preemptions)> SecondTurn(int refusals)
        {
            var model = new UnifiedOnlyOracle();
            var gate = new ComputeGate();
            using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default, prefixCache: true), NullLogger.Instance) { ComputeGate = gate };
            SequenceState beside = Request("beside", 40, seed: 31, scope: "other"), first = Request("first", 40, seed: 3, scope: "conversation");
            if (!besideAReply) await Read(engine.SubmitRequest(beside)).WaitAsync(Limit);
            Assert.Null((await Read(engine.SubmitRequest(first)).WaitAsync(Limit)).Error);
            await engine.WhenStepSettledAsync().WaitAsync(Limit);

            var second = new SequenceState("second", first.PromptTokens.Concat(first.OutputTokens).Concat([7, 8, 9]).ToList(), Reply, 8, first.SamplingConfig,
                cacheScope: "conversation");
            int refused = 0;
            var submitted = new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously);
            model.BeforeForward = ids =>
            {
                if (besideAReply && beside.OutputTokens.Count == 3 && !submitted.Task.IsCompleted) submitted.SetResult(engine.SubmitRequest(second));
                if ((ids.Contains("second") || refused > 0) && refused < refusals && ++refused > 0) throw NoRoom();
            };
            gate.Close();
            Task other = Read(engine.SubmitRequest(besideAReply ? beside : new SequenceState("other",
                beside.PromptTokens.Concat(beside.OutputTokens).Concat([4, 5]).ToList(), Reply, 8, beside.SamplingConfig, cacheScope: "other")));
            if (!besideAReply) submitted.SetResult(engine.SubmitRequest(second));
            gate.Open();
            (int[] stream, Exception? error) = await Read(await submitted.Task.WaitAsync(Limit)).WaitAsync(Limit);
            await other.WaitAsync(Limit);
            Assert.Null(error);
            Assert.Equal(refusals, refused);
            return (stream, second.PrefixCacheReusedTokens, second.PreemptionCount);
        }

        (int[] expected, int reused, int preemptions) = await SecondTurn(refusals: 0);
        Assert.True(reused >= 40 && preemptions == 0, $"{reused} tokens reused, {preemptions} preemptions");
        (int[] stream, int reusedAgain, preemptions) = await SecondTurn(refusals: besideAReply ? 2 : 1);
        Assert.Equal((expected.Length, reused, 1), (stream.Length, reusedAgain, preemptions));
        Assert.Equal(expected, stream);
    }

    /// <summary>The same where it is a reply's slot that has to grow. The turn is the youngest and its own steps find no memory, so it gives
    /// its room to the reply: the state it continues goes back to the prefix cache first. It went with the slot, and the turn computed its whole
    /// conversation again.</summary>
    [Fact]
    public async Task ATurnWhoseRoomAReplyTakesKeepsItsConversation()
    {
        async Task<(int[][] Streams, int Reused, int Preemptions, int ForGrowth)> Together(bool narrow)
        {
            var model = new UnifiedOnlyOracle { ContextLength = 8192 };
            using var engine = new InferenceEngine(model,
                Configuration(ExecutionOptions.Default with { KvGenerationReserveMax = 1 }, prefixCache: true, turns: true), NullLogger.Instance);
            SequenceState first = Request("first", 40, seed: 3, scope: "conversation");
            Assert.Null((await Read(engine.SubmitRequest(first)).WaitAsync(Limit)).Error);
            await engine.WhenStepSettledAsync().WaitAsync(Limit);

            // The reply's slot is full after eight tokens. The turn has more to read than goes beside a reply: its steps are its own.
            SequenceState reply = Request("reply", 2_040, seed: 1, openEnded: true, scope: "other");
            var second = new SequenceState("second", first.PromptTokens.Concat(first.OutputTokens).Concat(Enumerable.Range(0, 300).Select(i => 60 + i % 70)).ToList(),
                Reply, 8, first.SamplingConfig, cacheScope: "conversation");
            if (narrow) model.RunningGrowthWaits = id => id == "reply" && model.LiveSlots.Count > 1;
            var late = new TaskCompletionSource<InferenceRequestHandle>(TaskCreationOptions.RunContinuationsAsynchronously);
            model.BeforeForward = ids =>
            {
                // (With this step the slot is full. The turn's own then finds no memory, and the reply's next one no room.)
                if (reply.OutputTokens.Count == 8 && !late.Task.IsCompleted) late.SetResult(engine.SubmitRequest(second));
                if (ids.Contains("reply")) Thread.Sleep(1);
                else if (narrow && ids.Contains("second") && second.PreemptionCount == 0) throw NoRoom();
            };
            Task<(int[] Tokens, Exception? Error)> replied = Read(engine.SubmitRequest(reply)), answered = Read(await late.Task.WaitAsync(Limit));
            (int[] Tokens, Exception? Error)[] both = await Task.WhenAll(replied, answered).WaitAsync(Limit);
            Assert.All(both, one => Assert.Equal((Reply, null), (one.Tokens.Length, one.Error)));
            return (both.Select(one => one.Tokens).ToArray(), second.PrefixCacheReusedTokens, second.PreemptionCount,
                engine.ExecutorForTests.SlotGrowthPreemptionsForTests);
        }

        var roomy = await Together(narrow: false);
        var narrow = await Together(narrow: true);
        Assert.Equal((0, 0), (roomy.Preemptions, roomy.ForGrowth));
        Assert.Equal((1, 1), (narrow.Preemptions, narrow.ForGrowth));
        Assert.True(roomy.Reused >= 40, $"{roomy.Reused} tokens reused");
        Assert.Equal(roomy.Reused, narrow.Reused);
        Assert.Equal(roomy.Streams, narrow.Streams);
    }

    /// <summary>A step that ended without memory between two layers of one of its requests (-1 rows ran: its recurrent state is ahead of
    /// its rows). That request ends with the error, the conversation's state it had taken over is neither run on nor kept (the turn
    /// asked again finds an earlier one at most), and the others of the step go on to the reply they give with memory.</summary>
    [Theory]
    [InlineData(true)]    // both in the step's one forward
    [InlineData(false)]   // the turn alone in the engine
    public async Task ARequestWhoseStateIsAheadOfItsRowsEndsAndIsNotKept(bool besideAReply)
    {
        async Task<(int[] Beside, Exception? Error, int Took, int[] Retry, int TookAgain)> Turns(bool shortage)
        {
            var model = new UnifiedOnlyOracle();
            var gate = new ComputeGate();
            using var engine = new InferenceEngine(model, Configuration(ExecutionOptions.Default, prefixCache: true), NullLogger.Instance) { ComputeGate = gate };
            SequenceState first = Request("first", 40, seed: 3, scope: "conversation");
            Assert.Null((await Read(engine.SubmitRequest(first)).WaitAsync(Limit)).Error);
            await engine.WhenStepSettledAsync().WaitAsync(Limit);
            SequenceState Turn(string id) => new(id, first.PromptTokens.Concat(first.OutputTokens).Concat([7, 8, 9]).ToList(), Reply, 8, first.SamplingConfig,
                cacheScope: "conversation");
            bool ended = false;
            model.BeforeForward = ids =>
            {
                if (!shortage || ended || !ids.Contains("second") || (besideAReply && !ids.Contains("beside"))) return;
                ended = true;
                throw new DeviceMemoryExhaustedException("no device memory for a later stage (fixture)",
                    new InvalidOperationException("failed to allocate the graph's compute memory (fixture)"), new Dictionary<string, int> { ["second"] = -1 },
                    600L << 20, 100L << 20);
            };
            gate.Close();   // admitted at one step
            Task<(int[] Tokens, Exception? Error)> beside = besideAReply ? Read(engine.SubmitRequest(Request("beside", 9, seed: 31, scope: "other")))
                : Task.FromResult<(int[], Exception?)>(([], null));
            SequenceState turn = Turn("second");
            Task<(int[] Tokens, Exception? Error)> second = Read(engine.SubmitRequest(turn));
            gate.Open();
            (int[] others, Exception? failed) = await beside.WaitAsync(Limit);
            Assert.Null(failed);
            (int[] stream, Exception? error) = await second.WaitAsync(Limit);
            Assert.Equal(shortage, ended);
            Assert.Equal(shortage ? 0 : Reply, stream.Length);
            await engine.WhenStepSettledAsync().WaitAsync(Limit);
            Assert.Empty(model.LiveSlots);
            SequenceState again = Turn("again");
            (int[] retry, failed) = await Read(engine.SubmitRequest(again)).WaitAsync(Limit);
            Assert.Null(failed);
            return (others, error, turn.PrefixCacheReusedTokens, retry, again.PrefixCacheReusedTokens);
        }

        var roomy = await Turns(shortage: false);
        var narrow = await Turns(shortage: true);
        Assert.Null(roomy.Error);
        Assert.IsType<DeviceMemoryExhaustedException>(narrow.Error);
        Assert.Equal(roomy.Beside, narrow.Beside);
        Assert.Equal(roomy.Retry, narrow.Retry);
        Assert.Equal(roomy.Took, narrow.Took);
        Assert.True(roomy.Took > 40 && roomy.TookAgain >= roomy.Took, $"with memory {roomy.Took} tokens taken over, then {roomy.TookAgain}");
        Assert.True(narrow.TookAgain < narrow.Took, $"the turn asked again took over {narrow.TookAgain} tokens, of the state that was given up at {narrow.Took}");
    }

    private sealed record Served(int[][] Streams, Exception?[] Errors, int Refused, long StepsWithoutRoom, int[] Next);

    /// <summary>The requests of <paramref name="running"/> on a device whose memory ends for the next <paramref name="refusals"/> forwards:
    /// from the arrival of the last ones on, or once all reply. Then one more request, with memory.</summary>
    private static async Task<Served> Serve(Running running, int refusals, bool turns)
    {
        (int early, int late) = running switch
        {
            Running.RepliesAndAPrompt => (2, 1),
            Running.RepliesAndPrompts => (2, 2),
            _ => (3, 0),
        };
        int streamed = running is Running.PromptsApart or Running.Prompts ? 0 : 3;
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model,
            Configuration(ExecutionOptions.Default with { UnifiedPromptsApart = running == Running.PromptsApart }, turns: turns), NullLogger.Instance);
        SequenceState[] requests = Enumerable.Range(0, early + late).Select(i => Request("r" + i, 9 + 2 * i, seed: 1 + 17 * i)).ToArray();
        var arrived = new TaskCompletionSource<InferenceRequestHandle[]>(TaskCreationOptions.RunContinuationsAsynchronously);
        int refused = 0;
        long firstStep = -1;
        bool Full(IReadOnlyList<string> ids)
        {
            if (!arrived.Task.IsCompleted)
            {
                if (requests.Take(early).Any(r => r.OutputTokens.Count < streamed)) return false;
                arrived.SetResult(requests.Skip(early).Select(r => engine.SubmitRequest(r)).ToArray());
            }
            return firstStep >= 0 || late == 0 || ids.Any(id => requests.Skip(early).Any(r => r.RequestId == id));
        }
        model.BeforeForward = ids =>
        {
            if (!Full(ids) || refused >= refusals) return;
            if (firstStep < 0) firstStep = engine.TotalStepsRun;
            refused++;
            throw NoRoom();
        };

        var gate = new ComputeGate();
        gate.Close();   // the first ones are admitted at one step
        engine.ComputeGate = gate;
        List<InferenceRequestHandle> handles = requests.Take(early).Select(r => engine.SubmitRequest(r)).ToList();
        gate.Open();
        handles.AddRange(await arrived.Task.WaitAsync(Limit));
        (int[] Tokens, Exception? Error)[] replies = await Task.WhenAll(handles.Select(Read)).WaitAsync(Limit);
        await engine.WhenStepSettledAsync().WaitAsync(Limit);
        long steps = firstStep < 0 ? 0 : engine.TotalStepsRun - firstStep;
        Assert.Empty(model.LiveSlots);

        model.BeforeForward = null;
        (int[] next, Exception? error) = await Read(engine.SubmitRequest(Request("next", 20, seed: 90))).WaitAsync(Limit);
        Assert.Null(error);
        Assert.Equal(Reply, next.Length);
        return new Served(replies.Select(r => r.Tokens).ToArray(), replies.Select(r => r.Error).ToArray(), refused, steps, next);
    }

    /// <param name="turns">No chunk size is chosen: prompts and replies take turns, prompts in steps of <paramref name="step"/> tokens.</param>
    private static SchedulerConfig Configuration(ExecutionOptions options, bool prefixCache = false, int blocks = 1024, bool turns = false, int step = 512)
        => turns
            ? new()
            {
                BlockSize = 8, NumBlocks = blocks, MaxNumBatchedTokens = step, SoloPrefillChunkSize = step, MaxNumRunningSequences = 8,
                EnablePrefixCaching = prefixCache, StopRepetition = false, ExecutionOptions = options,
            }
            : new()
            {
                BlockSize = 8, NumBlocks = blocks, MaxNumBatchedTokens = 64, MaxNumRunningSequences = 8, MaxPrefillChunkSize = 16,
                EnablePrefixCaching = prefixCache, StopRepetition = false, ExecutionOptions = options,
            };

    private static SequenceState Request(string id, int tokens, int seed, bool openEnded = false, string? scope = null, bool spoken = false)
    {
        SamplingConfig untilTheLimit = SamplingConfig.Greedy;
        untilTheLimit.IgnoreEos = true;
        return new SequenceState(id, Enumerable.Range(0, tokens).Select(i => seed + i % 60).ToList(), Reply, 8, untilTheLimit, cacheScope: scope)
        {
            OpenEndedGeneration = openEnded,
            StepDriver = spoken ? new DrawnSlots() : null,
        };
    }

    private static DeviceMemoryExhaustedException NoRoom() => new("no device memory for the step (fixture)",
        new InvalidOperationException("failed to allocate the graph's compute memory (fixture)"), new Dictionary<string, int>(), 600L << 20, 100L << 20);

    /// <summary>The tokens a client is streamed, and the error its stream ends with.</summary>
    private static async Task<(int[] Tokens, Exception? Error)> Read(InferenceRequestHandle handle)
    {
        var tokens = new List<int>();
        try
        {
            await foreach (int token in handle.Tokens.ReadAllAsync()) tokens.Add(token);
            await handle.Completion;
            return (tokens.ToArray(), null);
        }
        catch (Exception ex)
        {
            return (tokens.ToArray(), ex);
        }
    }

    /// <summary>A reply may end on a token that was drawn a step before and needs no row of its own (a speculating request's). It does not wait
    /// for anything: a step of such a one and of one that waits to grow had passed for one in which nothing ran, and after two of them the
    /// youngest gives its slot back.</summary>
    [Fact]
    public void AReplyThatEndsWithoutARowDoesNotWait()
    {
        var pool = new BlockPool(4, 8, 0);
        SequenceState Replying(string id)
        {
            SequenceState reply = Request(id, 4, seed: 1);
            foreach (KvBlock block in pool.AllocateNew(1)!) reply.BlockTable.AppendBlock(block);
            reply.AdvanceComputedTokens(4);
            reply.AppendOutputToken(5);
            return reply;
        }
        var ends = new SequenceStepResult { Sequence = Replying("ends"), SampledToken = 7 };
        SequenceStepResult waits = SequenceStepResult.NoOp(Replying("waits"));

        Assert.False(BatchExecutor.NothingRan([ends, waits]));
        Assert.True(BatchExecutor.NothingRan([waits]));
        Assert.True(BatchExecutor.AnAnswerLacksRoom([ends, waits]));
        Assert.False(BatchExecutor.AnAnswerLacksRoom([ends]));
        Assert.False(BatchExecutor.AnAnswerLacksRoom([SequenceStepResult.NoOp(Request("prompt", 4, seed: 1))]));
    }
}
