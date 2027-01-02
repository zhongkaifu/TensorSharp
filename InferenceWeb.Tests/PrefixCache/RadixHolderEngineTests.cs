using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using InferenceWeb.Tests.PrefixCache.Fakes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit;

namespace InferenceWeb.Tests.PrefixCache;

public partial class RadixHolderEngineTests
{
    private static SchedulerConfig Configuration(bool enabled = true, int numBlocks = 256, int batchedTokens = 64) => new()
    {
        BlockSize = 8, NumBlocks = numBlocks, MaxNumBatchedTokens = batchedTokens,
        MaxPrefillChunkSize = 16, SoloPrefillChunkSize = 64,
        EnablePrefixCaching = enabled, StopRepetition = false,
    };

    private static List<int> Tokens(int count, int start = 1) => Enumerable.Range(start, count).ToList();

    /// <summary>A prompt whose first tokens are those of all others of its kind, and the rest its own.</summary>
    private static List<int> Instructions(int common, int own) => Enumerable.Range(0, common).Select(i => 1 + i % 90).Concat(Tokens(40, own)).ToList();

    private static SequenceState Request(string id, List<int> tokens, string? scope = "conversation",
        int shared = 0, IReadOnlyList<int>? breaks = null) => new(id, tokens, 3, 8, SamplingConfig.Greedy,
            cacheScope: scope, sharedPrefixTokens: shared, cacheBreakpoints: breaks);

    // A completion is signalled before its step's post-step bookkeeping (keeping the finished state) is done on the
    // engine thread; these tests read the model and the tree right after, so they wait for that step to settle.
    private static async Task<InferenceCompletion> Run(InferenceEngine engine, SequenceState sequence)
    {
        InferenceCompletion completion = await engine.SubmitRequest(sequence).Completion.WaitAsync(TimeSpan.FromSeconds(10));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(10));
        return completion;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task FinishedHolder_ReusesExactState_WithSequentialRequestIdReuse(bool recurrent)
    {
        var model = recurrent ? OracleFakes.R(8) : OracleFakes.S(8);
        using var engine = new InferenceEngine(model, Configuration());
        Assert.True(engine.PrefixCacheActive);
        var first = Request("repeat", Tokens(32));
        await Run(engine, first);
        var prompt = first.PromptTokens.Concat(first.OutputTokens)
            .Take(first.NumComputedTokens).Concat(new[] { 101, 102, 103 }).ToList();
        var second = Request("repeat", prompt);
        var completion = await Run(engine, second);
        Assert.Equal(first.NumComputedTokens, completion.PrefixCacheReusedTokens);

        using var cold = new InferenceEngine(recurrent ? OracleFakes.R(8) : OracleFakes.S(8), Configuration(false));
        var baseline = Request("cold", prompt);
        await Run(cold, baseline);
        Assert.Equal(baseline.OutputTokens, second.OutputTokens);
        Assert.All(model.RetainedPayloadKeys, key => Assert.StartsWith("pc:", key));
    }

    /// <summary>
    /// The scheduler takes the prompt with the least left to compute first, and what the prefix cache holds of a waiting prompt is
    /// not left: a conversation's next turn of 65 tokens, 3 of them new, goes before a 40-token prompt that arrived earlier and
    /// shares nothing. The estimate the order reads is what admission then reuses, and making it changes nothing.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WaitingPrompts_AreTakenByWhatTheCacheLeavesToCompute(bool recurrent)
    {
        var model = recurrent ? OracleFakes.R(8) : OracleFakes.S(8);
        var gate = new ComputeGate();
        using var engine = new InferenceEngine(model, Configuration()) { ComputeGate = gate };
        var first = Request("first", Tokens(60));
        await Run(engine, first);
        var turn = first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens).Concat(new[] { 101, 102, 103 }).ToList();

        gate.Close();
        int before = model.ForwardLengths.Count;
        var other = Request("other", Tokens(40, 200), scope: "another");
        var next = Request("next", turn);
        InferenceRequestHandle[] handles = { engine.SubmitRequest(other), engine.SubmitRequest(next) };
        Assert.Equal(first.NumComputedTokens, engine.RadixCache!.EstimateReusablePrefix(next, primaryAvailable: true));
        Assert.Equal(first.NumComputedTokens, engine.RadixCache!.EstimateReusablePrefix(next, primaryAvailable: true));
        Assert.Equal(0, engine.RadixCache!.EstimateReusablePrefix(other, primaryAvailable: true));
        gate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));

        Assert.Equal(3, model.ForwardLengths[before]);
        Assert.Equal(first.NumComputedTokens, next.PrefixCacheReusedTokens);
        Assert.True(next.FirstScheduledAt <= other.FirstScheduledAt);
    }

    /// <summary>
    /// A model that keeps a finished conversation only in the cache it computes in: whatever runs next takes that state's place. The
    /// conversation's next turn, 30 new tokens, goes before a prompt of 20 that shares nothing and came earlier. That one went
    /// first for its ten tokens less, and the turn computed the whole conversation again. (Beside a running request the state is
    /// gone already: they go by what is left again.)
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TheLiveConversationsNextTurn_GoesBeforeAShorterPrompt(bool besideAnother)
    {
        OracleModel Model() => new(new OracleTraits
        {
            Name = "primary", Class = FamilyClass.S, EndState = EndStateSupport.None,
            Pages = PageSupport.None, Truncation = TruncationKind.Any, PrimaryResident = true,
        }, 8);
        using var engine = new InferenceEngine(Model(), Configuration());
        var first = Request("first", Text(1, 160));
        await Run(engine, first);
        List<int> turn = first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens).Concat(Text(2, 30)).ToList();
        var order = new List<string>();
        engine.ScheduledForTests = output =>
        {
            lock (order)
                foreach (ScheduledSequenceWork work in output.ScheduledWork)
                    if (!order.Contains(work.Sequence.RequestId)) order.Add(work.Sequence.RequestId);
        };
        var gate = engine.ComputeGate = new ComputeGate();
        gate.Close();
        var requests = new List<SequenceState> { Request("shorter", Text(3, 20), "another"), Request("next", turn) };
        if (besideAnother) requests.Insert(0, Request("running", Text(4, 5), "running"));
        List<InferenceRequestHandle> handles = requests.Take(besideAnother ? 1 : 0).Select(request => engine.SubmitRequest(request)).ToList();
        if (besideAnother)
        {
            gate.Open();
            Assert.True(await handles[0].Tokens.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10)));
            gate.Close();
        }
        handles.AddRange(requests.Skip(handles.Count).Select(request => engine.SubmitRequest(request)));
        gate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));

        if (!besideAnother)
        {
            lock (order) Assert.Equal(new[] { "next", "shorter" }, order);
            Assert.Equal(first.NumComputedTokens, requests[^1].PrefixCacheReusedTokens);
        }
        foreach (SequenceState request in requests)
        {
            using var cold = new InferenceEngine(Model(), Configuration(false));
            var alone = Request("cold", request.PromptTokens.ToList());
            await Run(cold, alone);
            Assert.Equal(alone.OutputTokens, request.OutputTokens);
        }
    }

    /// <summary>
    /// A conversation's next turn, alone when it came: 20 tokens to compute of 620. Its answer began when an even share of the steps would
    /// have begun it, too, so beside a long prompt that arrives later it has half of each prompt step's time. Its share had
    /// counted the whole conversation: for as long as that lasted it passed for an answer that had begun early, with a twentieth.
    /// </summary>
    [Fact]
    public async Task AnAnswerBehindACachedConversation_HasItsWholeTurn()
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), new SchedulerConfig
        {
            BlockSize = 8, NumBlocks = 8192, SoloPrefillChunkSize = 4096, StopRepetition = false,
        });
        var first = Request("first", Text(1, 600));
        await Run(engine, first);

        ContinuousBatchScheduler scheduler = await OracleFakes.TakeScheduler(engine);
        var turn = new SequenceState("turn", first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens).Concat(Text(2, 20)).ToList(),
            4096, 8, SamplingConfig.Greedy, cacheScope: "conversation");
        scheduler.Submit(turn);
        Assert.Equal(new[] { ("turn", 20) }, Step(20));
        Assert.Equal(first.NumComputedTokens, turn.PrefixCacheReusedTokens);
        scheduler.Submit(new SequenceState("long", Text(3, 12_000), 4, 8, SamplingConfig.Greedy, cacheScope: "long"));
        Assert.Equal(new[] { ("turn", 1) }, Step(20));   // (a twentieth of its own prompt's step is owed to it)
        Assert.Equal("long", Assert.Single(Step(350)).Id);
        int answers = 0;
        for (; Step(20) is [("turn", 1)]; answers++) Assert.True(answers < 100, "the prompt gets no turn");
        Assert.Equal(9, answers);   // (175 ms, 20 each)

        (string Id, int Tokens)[] Step(double milliseconds)
        {
            SchedulerOutput output = scheduler.Schedule();
            foreach (ScheduledSequenceWork work in output.ScheduledWork)
            {
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
                if (work.Sequence.NumComputedTokens >= work.Sequence.NumTotalTokens) work.Sequence.AppendOutputToken(1);
            }
            scheduler.NoteStepTime(output, milliseconds);
            return output.ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens)).ToArray();
        }
    }

    [Fact]
    public async Task PublicCheckpoint_IsClonedAcrossScopes_AndSurvivesEngineRestart()
    {
        var store = new MemoryCheckpointStore();
        using (var engine = new InferenceEngine(OracleFakes.R(8), Configuration()))
        {
            engine.PrefixCheckpointStore = store;
            await Run(engine, Request("seed", Tokens(32), "a", shared: 16));
            var prompt = Tokens(16).Concat(Tokens(16, 81)).ToList();
            var second = Request("other", prompt, "b", shared: 16);
            Assert.Equal(16, (await Run(engine, second)).PrefixCacheReusedTokens);
        }
        Assert.NotNull(store.Bytes);
        using var restarted = new InferenceEngine(OracleFakes.R(8), Configuration());
        restarted.PrefixCheckpointStore = store;
        var after = Request("restart", Tokens(16).Concat(Tokens(16, 61)).ToList(), "c", shared: 16);
        Assert.Equal(16, (await Run(restarted, after)).PrefixCacheReusedTokens);
    }

    /// <summary>
    /// A public checkpoint's file is written once no request runs, so neither the prompt it was taken in nor the requests
    /// beside it wait for its serialization; the idle engine then writes it unasked.
    /// </summary>
    [Fact]
    public async Task PublicCheckpointFiles_AreWrittenOnceNoRequestRuns()
    {
        var store = new MultipleCheckpointStore();
        var model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Configuration()) { ComputeGate = new ComputeGate() };
        engine.PrefixCheckpointStore = store;
        int steps = 0, exportedBeside = 0;
        engine.ScheduledForTests = _ => { steps++; exportedBeside += model.Exports; };

        engine.ComputeGate!.Close();
        InferenceRequestHandle[] handles = Enumerable.Range(0, 3)
            .Select(i => engine.SubmitRequest(Request($"r{i}", Tokens(40, 10 * i + 1), $"s{i}", shared: 16))).ToArray();
        engine.ComputeGate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.True(steps > 3, $"{steps} steps");
        Assert.Equal(0, exportedBeside);

        var waited = System.Diagnostics.Stopwatch.StartNew();
        while (store.Count < 3 && waited.Elapsed < TimeSpan.FromSeconds(10)) await Task.Delay(5);
        Assert.Equal(3, store.Count);
        Assert.Equal(3, model.Exports);
    }

    /// <summary>A checkpoint the prefix cache evicts before an idle engine came to it gets no file, unless another request started
    /// from it: of seven prefixes that arrive together the four newest are kept, and written; where the first request's prefix is
    /// also the second's, that one's file is written before it goes.</summary>
    [Theory]
    [InlineData(false, 4)]
    [InlineData(true, 5)]
    public async Task PublicCheckpointFiles_AreNotWrittenForEvictedCheckpointsNobodyReused(bool reused, int files)
    {
        var store = new MultipleCheckpointStore();
        var model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Configuration()) { ComputeGate = new ComputeGate() };
        engine.PrefixCheckpointStore = store;
        engine.ComputeGate!.Close();
        List<int> first = Tokens(40, 1), sharing = Tokens(16, 1).Concat(Tokens(24, 201)).ToList();
        var requests = new List<SequenceState> { Request("r0", first, "s0", shared: 16) };
        if (reused) requests.Add(Request("r0b", sharing, "s0b", shared: 16));
        // (Longer than the first two, so taken after them.)
        requests.AddRange(Enumerable.Range(1, 6).Select(i => Request($"r{i}", Tokens(41, 10 * i + 1), $"s{i}", shared: 16)));
        InferenceRequestHandle[] handles = requests.Select(request => engine.SubmitRequest(request)).ToArray();
        engine.ComputeGate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        engine.FlushPrefixCheckpointSaves();
        if (reused) Assert.Equal(16, requests[1].PrefixCacheReusedTokens);
        Assert.Equal(files, store.Count);
        Assert.Equal(files, model.Exports);
    }

    /// <summary>What a live conversation begins with is read when it begins, and another begins with other words: it has no file, and
    /// the files of chats do not go for it.</summary>
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 0)]
    public async Task PublicCheckpointFiles_AreNotWrittenForLiveConversations(bool live, int files)
    {
        var store = new MultipleCheckpointStore();
        var model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Configuration());
        engine.PrefixCheckpointStore = store;
        var first = new SequenceState("r0", Tokens(40, 1), 1, 8, SamplingConfig.Greedy, sharedPrefixTokens: 16, cacheScope: "s0") { IsLive = live };
        await Run(engine, first);
        engine.FlushPrefixCheckpointSaves();
        Assert.Equal(files, store.Count);
        // The next one starts from it in memory all the same.
        SequenceState next = Request("r1", Tokens(16, 1).Concat(Tokens(24, 201)).ToList(), "s1", shared: 16);
        await Run(engine, next);
        Assert.Equal(16, next.PrefixCacheReusedTokens);
    }

    /// <summary>What a host prepares for the live conversations to come has a file, whose length only that request knows: after a restart one that parts
    /// from it a little further on starts from it, with explicit breakpoints or without. A client's own breakpoints find no file.</summary>
    [Theory]
    [InlineData(true, true, true)]
    [InlineData(true, false, true)]
    [InlineData(false, true, false)]
    public async Task WhatLiveConversationsBeginWith_IsSavedWhereItIsPrepared(bool live, bool breakpoints, bool restored)
    {
        const int Common = 320, Shared = 340;
        SequenceState Read(string id, int time, int saved = 0, bool isLive = true, bool named = true) => new(id, Instructions(Common, time), 1, 8, SamplingConfig.Greedy,
            cacheBreakpoints: !named ? null : saved > 0 ? [saved, Shared] : [Shared], sharedPrefixTokens: Shared, cacheScope: "s" + id) { IsLive = isLive, SavedPrefixTokens = saved };
        var store = new MultipleCheckpointStore();
        using (var engine = new InferenceEngine(OracleFakes.R(8), Configuration()) { PrefixCheckpointStore = store })
        {
            await Run(engine, Read("r0", 101));
            engine.FlushPrefixCheckpointSaves();
            Assert.Equal(0, store.Count);
            Assert.Equal(1, store.Asked);
            await Run(engine, Read("r1", 151, saved: Common));
            engine.FlushPrefixCheckpointSaves();
            Assert.Equal(Common, Assert.Single(store.SavedLengths));
        }
        using (var engine = new InferenceEngine(OracleFakes.R(8), Configuration()) { PrefixCheckpointStore = store })
        {
            SequenceState next = Read("r2", 201, isLive: live, named: breakpoints);
            await Run(engine, next);
            Assert.Equal(restored ? Common : 0, next.PrefixCacheReusedTokens);
            engine.FlushPrefixCheckpointSaves();
            // (A chat's has its own.)
            Assert.Equal(live ? [Common] : [Common, Shared], store.SavedLengths);
        }
    }

    /// <summary>A host prepares several things that live conversations begin with on a machine that is short of memory: each goes for the next, and has its file
    /// by then, whether the writing had begun (<paramref name="begun"/>) or not: the engine writes while no request runs, piece by piece, or all at once where the
    /// machine has no memory for a copy (<paramref name="atOnce"/>). The conversations start from them.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public async Task WhatLiveConversationsBeginWith_IsSavedBeforeItGoesForMemory(bool begun, bool atOnce)
    {
        const int Common = 320, Shared = 340, Kinds = 3;
        SequenceState Read(string id, int kind, int time, int saved = 0) => new(id, Tokens(1, 95 + kind).Concat(Instructions(Common, time).Skip(1)).ToList(), 1, 8,
            SamplingConfig.Greedy, cacheBreakpoints: saved > 0 ? [saved, Shared] : [Shared], sharedPrefixTokens: Shared, cacheScope: "s" + id) { IsLive = true, SavedPrefixTokens = saved };
        var store = new MultipleCheckpointStore();
        var model = OracleFakes.R(8);
        var gate = new ComputeGate();
        using var engine = new InferenceEngine(model, Configuration()) { PrefixCheckpointStore = store, ComputeGate = gate };
        engine.ExecutorForTests.RadixCache!.SavesInBackground = !atOnce;
        model.HostMemoryDeficitBytes = long.MaxValue / 4;
        SequenceState[] prepared = Enumerable.Range(0, Kinds).Select(kind => Read("prepared" + kind, kind, 101, saved: Common)).ToArray();
        if (begun)
        {
            // The machine is short of memory from when a state is being written: the next request finds it so, and the state goes half written.
            using var writing = new SemaphoreSlim(0);
            bool writes = false;
            model.WritingBegins = () => { writes = true; writing.Release(); };
            model.BeforeDeficitQuery = () => { model.HostMemoryDeficitBytes = writes ? long.MaxValue / 4 : 0; writes = false; };
            for (int kind = 0; kind < Kinds; kind++)
            {
                await engine.SubmitRequest(prepared[kind]).Completion.WaitAsync(TimeSpan.FromSeconds(10));
                Assert.True(await writing.WaitAsync(TimeSpan.FromSeconds(10)));
                Assert.Equal(kind, model.Exports);
            }
            model.WritingBegins = null;
            model.QueryHostMemoryDeficitBytes();
        }
        else
        {
            gate.Close();
            InferenceRequestHandle[] handles = prepared.Select(request => engine.SubmitRequest(request)).ToArray();
            gate.Open();
            foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        }
        engine.FlushPrefixCheckpointSaves();
        Assert.Equal(Enumerable.Repeat(Common, Kinds), store.SavedLengths);
        for (int kind = 0; kind < Kinds; kind++)
        {
            SequenceState call = Read("call" + kind, kind, 201);
            await Run(engine, call);
            Assert.Equal(Common, call.PrefixCacheReusedTokens);
        }
    }

    /// <summary>A conversation that began before the host had prepared any left a state in memory: preparing them writes its file, once. A state that goes
    /// further, for that conversation knew nothing of the place, is not enough: up to there it is read again.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WhatLiveConversationsBeginWith_IsSavedThoughItWasReadBefore(bool further)
    {
        const int Common = 320, Shared = 340;
        SequenceState Read(string id, int time, int saved = 0) => new(id, Instructions(Common, time), 1, 8, SamplingConfig.Greedy,
            cacheBreakpoints: further && saved == 0 ? [Shared] : [Common, Shared], sharedPrefixTokens: Shared, cacheScope: "s" + id) { IsLive = true, SavedPrefixTokens = saved };
        var store = new MultipleCheckpointStore();
        using var engine = new InferenceEngine(OracleFakes.R(8), Configuration()) { PrefixCheckpointStore = store };
        await Run(engine, Read("r0", 101));
        engine.FlushPrefixCheckpointSaves();
        Assert.Equal(0, store.Count);
        foreach (string id in new[] { "r1", "r2" })
        {
            SequenceState prepared = Read(id, further ? 101 : id == "r1" ? 151 : 201, saved: Common);
            await Run(engine, prepared);
            Assert.Equal(!further ? Common : id == "r1" ? 0 : Shared, prepared.PrefixCacheReusedTokens);
            engine.FlushPrefixCheckpointSaves();
            Assert.Equal(Common, Assert.Single(store.SavedLengths));
        }
    }

    /// <summary>A model that has to release payloads itself hears which checkpoints other requests started from have no file yet
    /// (<see cref="IPrefixPayloadSink.AwaitsFile"/>): that one while requests run, until its file is written; one that no other
    /// request started from, never.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ACheckpointWithoutItsFile_IsNamedToTheModelWhileRequestsRun(bool reused)
    {
        var store = new MultipleCheckpointStore();
        var model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Configuration()) { ComputeGate = new ComputeGate() };
        engine.PrefixCheckpointStore = store;
        int WithoutFile() => model.RetainedPayloadKeys.Count(key => model.Sink!.AwaitsFile(key));
        int most = 0;
        engine.ScheduledForTests = _ => most = Math.Max(most, WithoutFile());
        engine.ComputeGate!.Close();
        List<int> second = Tokens(16, reused ? 1 : 61).Concat(Tokens(24, 201)).ToList();
        InferenceRequestHandle[] handles = new[] { Request("r0", Tokens(40, 1), "s0", shared: 16), Request("r1", second, "s1", shared: 16) }
            .Select(request => engine.SubmitRequest(request)).ToArray();
        engine.ComputeGate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(reused ? 1 : 0, most);
        engine.FlushPrefixCheckpointSaves();
        Assert.Equal(reused ? 1 : 2, store.Count);
        Assert.Equal(0, WithoutFile());
    }

    [Fact]
    public void PublicCheckpointBoundaries_AreImmutableHintsWithinThePublicPrefix()
    {
        var hints = new List<int> { 19, -1, 0, 19, 70, 11 };
        var sequence = new SequenceState("hints", Tokens(61), 3, 8, SamplingConfig.Greedy,
            sharedPrefixTokens: 37, publicCheckpointBoundaries: hints);
        hints.Clear();
        Assert.Equal(new[] { 11, 19, 37 }, sequence.PublicCheckpointBoundaries);
        Assert.Equal(37, sequence.SharedPrefixTokens);
    }

    /// <summary>What a public prefix has in common with an earlier one of another conversation
    /// (<see cref="SequenceState.RelatedPrefixTokens"/>): the request that says so leaves a checkpoint there, which later
    /// conversations of the kind start from, those that arrive with it too, answering as without it. Only the whole prefixes
    /// get files.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RelatedPrefix_ServesTheNextConversationsOfItsKind_AndGetsNoFile(bool together)
    {
        const int common = 24, shared = 40;
        var store = new MultipleCheckpointStore();
        var model = OracleFakes.R(8);
        var gate = new ComputeGate();
        using var engine = new InferenceEngine(model, Configuration()) { PrefixCheckpointStore = store, ComputeGate = gate };
        SequenceState Ask(int kind, int related) => new("related-" + kind,
            Tokens(common).Concat(Tokens(shared - common, 30 + 40 * kind)).Concat(Tokens(9, 50 + 40 * kind)).ToList(), 3, 8, SamplingConfig.Greedy,
            cacheScope: "conversation-" + kind, sharedPrefixTokens: shared, relatedPrefixTokens: related);

        SequenceState first = Ask(1, 0), second = Ask(2, common), third = Ask(3, common);
        Assert.Equal(new[] { common, shared }, second.PublicCheckpointBoundaries);
        Assert.Equal((0, common), (first.RelatedPrefixTokens, second.RelatedPrefixTokens));
        Assert.Equal(0, (await Run(engine, first)).PrefixCacheReusedTokens);
        if (together) gate.Close();
        var handles = new List<InferenceRequestHandle> { engine.SubmitRequest(second) };
        if (!together) await handles[0].Completion.WaitAsync(TimeSpan.FromSeconds(10));
        handles.Add(engine.SubmitRequest(third));
        if (together) gate.Open();
        InferenceCompletion[] completions = await Task.WhenAll(handles.Select(handle => handle.Completion)).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(new[] { 0, common }, completions.Select(completion => completion.PrefixCacheReusedTokens));
        Assert.Contains(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens == common);
        engine.FlushPrefixCheckpointSaves();
        Assert.DoesNotContain(common, store.SavedLengths);
        Assert.DoesNotContain(common, store.OpenedLengths);
        Assert.Contains(shared, store.SavedLengths);

        using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
        foreach (SequenceState warm in new[] { second, third })
        {
            var reference = Request("cold-" + warm.RequestId, warm.PromptTokens);
            await Run(cold, reference);
            Assert.Equal(reference.OutputTokens, warm.OutputTokens);
        }
    }

    [Fact]
    public async Task ParentAndChildren_ReuseExactAncestorThenFullBranches_WithinTwoPublicSlots()
    {
        const string setting = "TS_PREFIX_CHECKPOINTS_MAX";
        string? previous = Environment.GetEnvironmentVariable(setting);
        Environment.SetEnvironmentVariable(setting, "2");
        try
        {
            const int ancestor = 19, parentPublic = 47, childPublic = 43;
            var parentPrompt = Tokens(61);
            var childPrefix = Tokens(ancestor).Concat(Tokens(childPublic - ancestor, 81)).ToList();
            var prompts = new[] { childPrefix.Concat(Tokens(18, 121)).ToList(), childPrefix.Concat(Tokens(19, 151)).ToList() };
            var gate = new ComputeGate();
            var model = new CountingRecurrentOracle();
            using var engine = new InferenceEngine(model, Configuration()) { ComputeGate = gate };
            var parent = new SequenceState("parent", parentPrompt, 3, 8, SamplingConfig.Greedy,
                cacheScope: "root", sharedPrefixTokens: parentPublic, publicCheckpointBoundaries: new[] { ancestor });
            await Run(engine, parent);
            Assert.Contains(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens == ancestor);

            gate.Close();
            int before = model.ForwardedTokens;
            var children = prompts.Select((prompt, index) => new SequenceState("child-" + index, prompt, 3, 8,
                SamplingConfig.Greedy, cacheScope: "child-scope-" + index, sharedPrefixTokens: childPublic,
                publicCheckpointBoundaries: new[] { ancestor })).ToArray();
            var handles = children.Select(child => engine.SubmitRequest(child)).ToArray();
            gate.Open();
            var completions = await Task.WhenAll(handles.Select(handle => handle.Completion)).WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(ancestor, completions[0].PrefixCacheReusedTokens);
            Assert.Equal(childPublic, completions[1].PrefixCacheReusedTokens);
            int forwarded = model.ForwardedTokens - before;

            var coldModel = new CountingRecurrentOracle();
            using var cold = new InferenceEngine(coldModel, Configuration(false));
            foreach (var child in children)
            {
                var reference = Request("cold-" + child.RequestId, child.PromptTokens);
                await Run(cold, reference);
                Assert.Equal(reference.OutputTokens, child.OutputTokens);
            }
            Assert.Equal(ancestor + childPublic, coldModel.ForwardedTokens - forwarded);
            // Three public states cannot fit. Once both branches are available,
            // the shorter ancestor is evicted instead of either warm endpoint.
            Assert.DoesNotContain(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens == ancestor);
            var warmParent = Request("warm-parent", parentPrompt, "new-root", shared: parentPublic);
            Assert.Equal(parentPublic, (await Run(engine, warmParent)).PrefixCacheReusedTokens);
            Assert.Equal(parent.OutputTokens, warmParent.OutputTokens);
            var warmChild = Request("warm-child", prompts[0], "new-child", shared: childPublic);
            Assert.Equal(childPublic, (await Run(engine, warmChild)).PrefixCacheReusedTokens);
            Assert.Equal(children[0].OutputTokens, warmChild.OutputTokens);
        }
        finally { Environment.SetEnvironmentVariable(setting, previous); }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AncestorCheckpoint_RespectsExplicitProducerPolicy(bool marked)
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
        var parent = new SequenceState("parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
            cacheScope: "root", sharedPrefixTokens: 47, publicCheckpointBoundaries: new[] { 19 },
            cacheBreakpoints: marked ? new[] { 19 } : Array.Empty<int>());
        await Run(engine, parent);
        var child = new SequenceState("child", Tokens(19).Concat(Tokens(42, 81)).ToList(), 3, 8,
            SamplingConfig.Greedy, cacheScope: "child", sharedPrefixTokens: 43,
            publicCheckpointBoundaries: new[] { 19 });
        Assert.Equal(marked ? 19 : 0, (await Run(engine, child)).PrefixCacheReusedTokens);
        using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
        var reference = Request("reference", child.PromptTokens);
        await Run(cold, reference);
        Assert.Equal(reference.OutputTokens, child.OutputTokens);
    }

    [Fact]
    public async Task AncestorCheckpoint_IsRestoredForADifferentFullPrefixAfterRestart()
    {
        var store = new MultipleCheckpointStore();
        using (var seed = new InferenceEngine(OracleFakes.R(8), Configuration()))
        {
            seed.PrefixCheckpointStore = store;
            await Run(seed, new SequenceState("parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
                sharedPrefixTokens: 47, publicCheckpointBoundaries: new[] { 19 }));
        }
        Assert.Equal(new[] { 19, 47 }, store.SavedLengths.Order());
        using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
        engine.PrefixCheckpointStore = store;
        var child = new SequenceState("child", Tokens(19).Concat(Tokens(42, 81)).ToList(), 3, 8,
            SamplingConfig.Greedy, cacheScope: "child", sharedPrefixTokens: 43,
            publicCheckpointBoundaries: new[] { 19 });
        Assert.Equal(19, (await Run(engine, child)).PrefixCacheReusedTokens);
        Assert.Equal(new[] { 43, 19 }, store.OpenedLengths.TakeLast(2));
        using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
        var reference = Request("reference", child.PromptTokens);
        await Run(cold, reference);
        Assert.Equal(reference.OutputTokens, child.OutputTokens);
    }

    [Fact]
    public async Task ResidentFullCheckpoint_PreventsImportingAnEvictedShorterAncestor_AfterEarlierDiskMiss()
    {
        const string setting = "TS_PREFIX_CHECKPOINTS_MAX";
        string? previous = Environment.GetEnvironmentVariable(setting);
        Environment.SetEnvironmentVariable(setting, "2");
        try
        {
            var store = new MultipleCheckpointStore();
            using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
            engine.PrefixCheckpointStore = store;
            await Run(engine, new SequenceState("parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
                cacheScope: "parent", sharedPrefixTokens: 47, publicCheckpointBoundaries: new[] { 19 }));
            await Run(engine, new SequenceState("child", Tokens(19).Concat(Tokens(42, 81)).ToList(), 3, 8,
                SamplingConfig.Greedy, cacheScope: "child", sharedPrefixTokens: 43,
                publicCheckpointBoundaries: new[] { 19 }));
            int opens = store.OpenedLengths.Count;
            var next = new SequenceState("next-parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
                cacheScope: "next-parent", sharedPrefixTokens: 47, publicCheckpointBoundaries: new[] { 19 });
            Assert.Equal(47, (await Run(engine, next)).PrefixCacheReusedTokens);
            Assert.Equal(opens, store.OpenedLengths.Count);
        }
        finally { Environment.SetEnvironmentVariable(setting, previous); }
    }

    [Fact]
    public async Task SavedAncestor_ClearsEarlierDiskMiss_AndRestoresForAThirdBranchWithinTwoPublicSlots()
    {
        const string setting = "TS_PREFIX_CHECKPOINTS_MAX";
        string? previous = Environment.GetEnvironmentVariable(setting);
        Environment.SetEnvironmentVariable(setting, "2");
        try
        {
            var store = new MultipleCheckpointStore();
            var model = OracleFakes.R(8);
            using var engine = new InferenceEngine(model, Configuration());
            engine.PrefixCheckpointStore = store;
            await Run(engine, new SequenceState("parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
                cacheScope: "parent", sharedPrefixTokens: 47, publicCheckpointBoundaries: new[] { 19 }));
            Assert.Contains(19, store.OpenedLengths); // Missed before the parent captured it.
            await Run(engine, new SequenceState("child", Tokens(19).Concat(Tokens(42, 81)).ToList(), 3, 8,
                SamplingConfig.Greedy, cacheScope: "child", sharedPrefixTokens: 43,
                publicCheckpointBoundaries: new[] { 19 }));
            Assert.DoesNotContain(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens == 19);
            int previousAncestorOpens = store.OpenedLengths.Count(length => length == 19);
            var third = new SequenceState("third-role", Tokens(19).Concat(Tokens(42, 141)).ToList(), 3, 8,
                SamplingConfig.Greedy, cacheScope: "third-role", sharedPrefixTokens: 41,
                publicCheckpointBoundaries: new[] { 19 });
            Assert.Equal(19, (await Run(engine, third)).PrefixCacheReusedTokens);
            Assert.Equal(previousAncestorOpens + 1, store.OpenedLengths.Count(length => length == 19));
            // The ancestor has now served two branches: it stays, and a branch nobody came back to went for the third's state.
            Assert.Contains(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens == 19);
            Assert.Contains(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens == 41);
            Assert.InRange(model.RetainedPayloadKeys.Count(key => model.MeasureEndState(key).Tokens is 19 or 41 or 43 or 47), 1, 2);
            using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
            var reference = Request("reference", third.PromptTokens);
            await Run(cold, reference);
            Assert.Equal(reference.OutputTokens, third.OutputTokens);
        }
        finally { Environment.SetEnvironmentVariable(setting, previous); }
    }

    [Fact]
    public async Task LegacyFullCheckpoint_DoesNotInventAnEarlierRecurrentState()
    {
        var store = new MultipleCheckpointStore();
        using (var legacy = new InferenceEngine(OracleFakes.R(8), Configuration()))
        {
            legacy.PrefixCheckpointStore = store;
            await Run(legacy, Request("legacy-parent", Tokens(61), "root", shared: 47));
        }
        Assert.Equal(new[] { 47 }, store.SavedLengths);
        using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
        engine.PrefixCheckpointStore = store;
        var parent = new SequenceState("parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
            cacheScope: "root", sharedPrefixTokens: 47, publicCheckpointBoundaries: new[] { 19 });
        Assert.Equal(47, (await Run(engine, parent)).PrefixCacheReusedTokens);
        var prompt = Tokens(19).Concat(Tokens(42, 81)).ToList();
        var child = new SequenceState("child", prompt, 3, 8, SamplingConfig.Greedy,
            cacheScope: "child", sharedPrefixTokens: 43, publicCheckpointBoundaries: new[] { 19 });
        Assert.Equal(0, (await Run(engine, child)).PrefixCacheReusedTokens);
        var warm = Request("warm-child", prompt, "new-child", shared: 43);
        Assert.Equal(43, (await Run(engine, warm)).PrefixCacheReusedTokens);
        using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
        var reference = Request("reference", prompt);
        await Run(cold, reference);
        Assert.Equal(reference.OutputTokens, child.OutputTokens);
        Assert.Equal(reference.OutputTokens, warm.OutputTokens);
    }

    [Fact]
    public void PendingAncestorCheckpoint_CanServeADifferentFullPublicPrefix()
    {
        using var model = OracleFakes.R(8);
        var (_, cache) = PendingCheckpointScheduler(model);
        var parent = new SequenceState("parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
            sharedPrefixTokens: 47, publicCheckpointBoundaries: new[] { 19 });
        parent.Status = SequenceStatus.Running;
        var child = new SequenceState("child", Tokens(19).Concat(Tokens(42, 81)).ToList(), 3, 8,
            SamplingConfig.Greedy, sharedPrefixTokens: 43, publicCheckpointBoundaries: new[] { 19 });
        Assert.True(cache!.CanSharePendingPublicCheckpoint(child, parent));
        Assert.False(cache.CanSharePendingPublicCheckpoint(child, parent, reusableLength: 19));
        var noReuse = new SequenceState("disabled", child.PromptTokens, 3, 8, SamplingConfig.Greedy,
            sharedPrefixTokens: 43, publicCheckpointBoundaries: new[] { 19 }, cacheBreakpoints: Array.Empty<int>());
        Assert.False(cache.CanSharePendingPublicCheckpoint(noReuse, parent));
        parent.Status = SequenceStatus.FinishedAborted;
        Assert.False(cache.CanSharePendingPublicCheckpoint(child, parent));
    }

    /// <summary>Requests that one caller starts from the same place (<see cref="SequenceState.KeptPrefixTokens"/>): the first computes the way
    /// there, the others wait for its state instead of computing it as well. Another conversation's does not. Where the state would spare them less
    /// than its caller finds worth a step (<see cref="SequenceState.LeastKeptTokens"/>), none is made and nobody waits.</summary>
    [Fact]
    public async Task ARequestWaitsForTheStateItsSiblingKeepsForIt()
    {
        SequenceState Starting(string name, int seed, string scope, int kept = 41, int least = 0)
            => new(name, Tokens(41).Concat(Tokens(20, seed)).ToList(), 3, 8, SamplingConfig.Greedy, cacheScope: scope, sharedPrefixTokens: 19,
                cacheBreakpoints: new[] { 19, 41 }) { KeptPrefixTokens = kept, LeastKeptTokens = least };
        using (var model = OracleFakes.R(8))
        {
            var (_, cache) = PendingCheckpointScheduler(model);
            SequenceState first = Starting("first", 81, "a");
            first.Status = SequenceStatus.Running;
            Assert.True(cache!.CanSharePendingPublicCheckpoint(Starting("second", 82, "a"), first));
            Assert.False(cache.CanSharePendingPublicCheckpoint(Starting("second", 82, "a"), first, reusableLength: 41));
            // (The public prefix serves everyone.)
            Assert.False(cache.CanSharePendingPublicCheckpoint(Starting("other", 82, "b"), first, reusableLength: 19));
            SequenceState unkept = Starting("unkept", 81, "a", kept: 0);
            unkept.Status = SequenceStatus.Running;
            Assert.False(cache.CanSharePendingPublicCheckpoint(Starting("second", 82, "a"), unkept, reusableLength: 19));
            foreach ((int least, bool waits) in new[] { (41, true), (42, false) })
            {
                SequenceState producer = Starting("worth " + least, 81, "a", least: least);
                producer.Status = SequenceStatus.Running;
                Assert.Equal(waits, cache.CanSharePendingPublicCheckpoint(Starting("second", 82, "a"), producer, reusableLength: 19));
            }
        }
        foreach ((int least, int first) in new[] { (41, 41), (42, 61) })
        {
            using var model = OracleFakes.R(8);
            var (scheduler, _) = PendingCheckpointScheduler(model);
            // (The public prefix's state is not asked for here.)
            scheduler.Submit(new SequenceState("splits", Tokens(61), 3, 8, SamplingConfig.Greedy, cacheScope: "a", cacheBreakpoints: new[] { 41 })
                { KeptPrefixTokens = 41, LeastKeptTokens = least });
            Assert.Equal(first, Assert.Single(scheduler.Schedule().ScheduledWork).NumScheduledTokens);
        }
        using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
        SequenceState reply = Starting("reply", 83, "a"), question = Starting("question", 84, "a");
        InferenceRequestHandle one = engine.SubmitRequest(reply), other = engine.SubmitRequest(question);
        await Task.WhenAll(one.Completion, other.Completion);
        Assert.Equal((0, 41), (reply.PrefixCacheReusedTokens, question.PrefixCacheReusedTokens));
        // The state stays for the next one.
        SequenceState next = Starting("next", 85, "a");
        Assert.Equal(41, (await Run(engine, next)).PrefixCacheReusedTokens);
        using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
        foreach (SequenceState made in new[] { reply, question, next })
        {
            var reference = Request("reference-" + made.RequestId, made.PromptTokens.ToList());
            await Run(cold, reference);
            Assert.Equal(reference.OutputTokens, made.OutputTokens);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DisabledPublicCheckpoints_DoNotSplitPrefill_ButPreservePrivateBreakpoints(bool privateBreakpoint)
    {
        const string publicSetting = "TS_PREFIX_CHECKPOINTS_MAX", retainedSetting = "TS_RETAINED_FUSED_CACHE_MAX";
        string? previousPublic = Environment.GetEnvironmentVariable(publicSetting);
        string? previousRetained = Environment.GetEnvironmentVariable(retainedSetting);
        Environment.SetEnvironmentVariable(publicSetting, "0");
        Environment.SetEnvironmentVariable(retainedSetting, null);
        try
        {
            using var model = OracleFakes.R(8);
            var (scheduler, cache) = PendingCheckpointScheduler(model);
            Assert.True(cache!.CheckpointsSupported);
            Assert.False(cache.PublicCheckpointsSupported);
            var sequence = new SequenceState("parent", Tokens(61), 3, 8, SamplingConfig.Greedy,
                sharedPrefixTokens: 37, publicCheckpointBoundaries: new[] { 11 },
                cacheBreakpoints: privateBreakpoint ? new[] { 53 } : null);
            scheduler.Submit(sequence);
            Assert.Equal(privateBreakpoint ? 53 : 61, Assert.Single(scheduler.Schedule().ScheduledWork).NumScheduledTokens);
        }
        finally
        {
            Environment.SetEnvironmentVariable(publicSetting, previousPublic);
            Environment.SetEnvironmentVariable(retainedSetting, previousRetained);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ConcurrentSiblings_ComputeTheirPublicPrefixOnce_AndMatchColdOutputs(bool warm)
    {
        const int shared = 37; // Deliberately neither a page nor a prefill boundary.
        var prefix = Tokens(shared);
        var prompts = new[] { prefix.Concat(Tokens(24, 81)).ToList(), prefix.Concat(Tokens(25, 111)).ToList() };
        var cached = await RunConcurrentSiblings(prompts, shared, enabled: true, warm: warm);
        var cold = await RunConcurrentSiblings(prompts, shared, enabled: false);

        Assert.Equal(warm ? shared : 0, cached.Completions[0].PrefixCacheReusedTokens);
        Assert.Equal(shared, cached.Completions[1].PrefixCacheReusedTokens);
        Assert.All(cold.Completions, completion => Assert.Equal(0, completion.PrefixCacheReusedTokens));
        for (int i = 0; i < prompts.Length; i++)
            Assert.Equal(cold.Requests[i].OutputTokens, cached.Requests[i].OutputTokens);
        Assert.Equal((warm ? 2 : 1) * shared, cold.ForwardedTokens - cached.ForwardedTokens);
    }

    [Fact]
    public async Task RefusedPublicCapture_ReleasesTheSiblingToPrefillCorrectly()
    {
        const int shared = 37;
        var prompts = new[] { Tokens(shared).Concat(Tokens(24, 81)).ToList(), Tokens(shared).Concat(Tokens(25, 111)).ToList() };
        var refused = await RunConcurrentSiblings(prompts, shared, enabled: true, failCapture: true);
        var cold = await RunConcurrentSiblings(prompts, shared, enabled: false);
        Assert.All(refused.Completions, completion => Assert.Equal(0, completion.PrefixCacheReusedTokens));
        Assert.Equal(cold.ForwardedTokens, refused.ForwardedTokens);
        for (int i = 0; i < prompts.Length; i++)
            Assert.Equal(cold.Requests[i].OutputTokens, refused.Requests[i].OutputTokens);
    }

    [Fact]
    public async Task PublicPrefixSiblings_WithCapacityForOnlyOnePrompt_CompleteCorrectly()
    {
        const int shared = 37;
        var prompts = new[] { Tokens(shared).Concat(Tokens(24, 81)).ToList(), Tokens(shared).Concat(Tokens(25, 111)).ToList() };
        // Seventy-two token slots fit either request, but not both prompts. The
        // sibling must not hold resources that prevent its producer finishing.
        var pressured = await RunConcurrentSiblings(prompts, shared, enabled: true, numBlocks: 9);
        var cold = await RunConcurrentSiblings(prompts, shared, enabled: false, numBlocks: 9);
        Assert.Equal(0, pressured.Completions[0].PrefixCacheReusedTokens);
        Assert.Equal(shared, pressured.Completions[1].PrefixCacheReusedTokens);
        Assert.Equal(shared, cold.ForwardedTokens - pressured.ForwardedTokens);
        for (int i = 0; i < prompts.Length; i++)
            Assert.Equal(cold.Requests[i].OutputTokens, pressured.Requests[i].OutputTokens);
    }

    [Fact]
    public void DeferredSibling_DoesNotBlockAnUnrelatedWaitingRequest()
    {
        using var model = OracleFakes.R(8);
        // (A step with room for both prompts: one that finishes a prompt takes no part of another it cannot finish.)
        var (scheduler, _) = PendingCheckpointScheduler(model, batchedTokens: 128);
        var first = Request("producer", Tokens(61), "a", shared: 37);
        var sibling = Request("sibling", Tokens(37).Concat(Tokens(24, 81)).ToList(), "b", shared: 37);
        var unrelated = Request("unrelated", Tokens(48, 101), "c", shared: 37);
        scheduler.Submit(first);
        scheduler.Submit(sibling);
        scheduler.Submit(unrelated);

        SchedulerOutput step = scheduler.Schedule();
        // (The shorter prompt goes first.)
        Assert.Equal(new[] { "unrelated", "producer" }, step.ScheduledWork.Select(work => work.Sequence.RequestId));
        Assert.Equal(SequenceStatus.Waiting, sibling.Status);
        Assert.Equal(1, scheduler.WaitingCount);
    }

    /// <summary>What the first prompt leaves of a step goes to the next one, but a sibling that waits for the prefix the first one
    /// computes takes nothing, in the step that ends that prefix either.</summary>
    [Fact]
    public void DeferredSibling_LeavesTheWholeStepToItsProducer()
    {
        using var model = OracleFakes.R(8);
        var (scheduler, _) = PendingCheckpointScheduler(model);
        var producer = Request("producer", Tokens(160).Concat(Tokens(24, 81)).ToList(), "a", shared: 160);
        var sibling = Request("sibling", Tokens(160).Concat(Tokens(24, 111)).ToList(), "b", shared: 160);
        scheduler.Submit(producer);
        scheduler.Submit(sibling);
        foreach (int tokens in new[] { 64, 64, 32 })
        {
            ScheduledSequenceWork work = Assert.Single(scheduler.Schedule().ScheduledWork);
            Assert.Same(producer, work.Sequence);
            Assert.Equal(tokens, work.NumScheduledTokens);
            producer.AdvanceComputedTokens(work.NumScheduledTokens);
        }
        Assert.Equal(SequenceStatus.Waiting, sibling.Status);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FinishedProducer_DoesNotKeepItsSiblingWaiting(bool error)
    {
        using var model = OracleFakes.R(8);
        var (scheduler, _) = PendingCheckpointScheduler(model, batchedTokens: 128);
        var first = Request("producer", Tokens(61), "a", shared: 37);
        var sibling = Request("sibling", Tokens(37).Concat(Tokens(24, 81)).ToList(), "b", shared: 37);
        scheduler.Submit(first);
        scheduler.Submit(sibling);
        Assert.Single(scheduler.Schedule().ScheduledWork);
        Assert.Equal(SequenceStatus.Waiting, sibling.Status);
        if (error) scheduler.NotifyError(first, new InvalidOperationException("producer failed"));
        else Assert.True(scheduler.Abort(first.RequestId));

        Assert.Same(sibling, Assert.Single(scheduler.Schedule().ScheduledWork).Sequence);
        Assert.Equal(0, sibling.PrefixCacheReusedTokens);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void MissingEligiblePublicCheckpoint_DoesNotDeferSiblings(bool enabled, bool explicitNone)
    {
        using var model = OracleFakes.R(8);
        // (A step with room for both prompts: one that finishes the first takes no part of a second it cannot finish.)
        var (scheduler, _) = PendingCheckpointScheduler(model, enabled, batchedTokens: 128);
        var first = Request("producer", Tokens(61), "a", shared: explicitNone ? 37 : 0,
            breaks: explicitNone ? Array.Empty<int>() : null);
        var sibling = Request("sibling", Tokens(61), "b", shared: 37);
        scheduler.Submit(first);
        scheduler.Submit(sibling);
        Assert.Equal(2, scheduler.Schedule().ScheduledWork.Count);
        Assert.Equal(0, scheduler.WaitingCount);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PendingPublicCheckpoint_RequiresExactMediaIdentityAndAnEligibleConsumer(bool sameMedia)
    {
        using var model = new CountingRecurrentOracle();
        var (_, cache) = PendingCheckpointScheduler(model);
        string image = new string('0', 63) + "1";
        string differentImageWithSameAbbreviatedKey = "1" + new string('0', 62) + "1";
        var producer = new SequenceState("producer", Tokens(61), 3, 8, SamplingConfig.Greedy,
            mediaSpans: new[] { new PromptMediaSpan(8, 12, image) }, sharedPrefixTokens: 37);
        producer.Status = SequenceStatus.Running;
        var consumer = new SequenceState("consumer", Tokens(61), 3, 8, SamplingConfig.Greedy,
            mediaSpans: new[] { new PromptMediaSpan(8, 12, sameMedia ? image : differentImageWithSameAbbreviatedKey) },
            sharedPrefixTokens: 37);
        Assert.Equal(sameMedia, cache!.CanSharePendingPublicCheckpoint(consumer, producer));

        var disabled = Request("disabled", Tokens(61), "b", shared: 37, breaks: Array.Empty<int>());
        Assert.False(cache.CanSharePendingPublicCheckpoint(disabled, producer));
        var pool = new BlockPool(8, 8, 64);
        foreach (var block in pool.AllocateNew(5)!) producer.BlockTable.AppendBlock(block);
        producer.AdvanceComputedTokens(37);
        Assert.False(cache.CanSharePendingPublicCheckpoint(consumer, producer));
    }

    private static (ContinuousBatchScheduler Scheduler, PrefixCacheCoordinator? Cache) PendingCheckpointScheduler(
        OracleModel model, bool enabled = true, int batchedTokens = 64, SchedulerConfig? configuration = null)
    {
        SchedulerConfig cfg = configuration ?? Configuration(enabled, batchedTokens: batchedTokens);
        var pool = new BlockPool(cfg.NumBlocks, cfg.BlockSize, 64);
        var scheduler = new ContinuousBatchScheduler(cfg, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        executor.InitializeRadixCache(cfg);
        if (executor.PrefixCheckpointsSupported) scheduler.EnablePrefixCheckpoints();
        return (scheduler, executor.RadixCache);
    }

    private sealed record ConcurrentResult(SequenceState[] Requests, InferenceCompletion[] Completions, int ForwardedTokens);

    private static async Task<ConcurrentResult> RunConcurrentSiblings(List<int>[] prompts, int shared,
        bool enabled, bool warm = false, bool failCapture = false, int numBlocks = 256)
    {
        var gate = new ComputeGate();
        var model = new CountingRecurrentOracle();
        using var engine = new InferenceEngine(model, Configuration(enabled, numBlocks)) { ComputeGate = gate };
        if (warm)
            await Run(engine, new SequenceState("warmup", prompts[0].Take(shared).ToList(), 1, 8,
                SamplingConfig.Greedy, sharedPrefixTokens: shared));
        gate.Close();
        if (failCapture) model.FailNext("capture");
        int before = model.ForwardedTokens;
        var requests = prompts.Select((prompt, index) => Request("sibling-" + index, prompt,
            "separate-scope-" + index, shared: shared)).ToArray();
        var handles = requests.Select(request => engine.SubmitRequest(request)).ToArray();
        gate.Open();
        var completions = await Task.WhenAll(handles.Select(handle => handle.Completion)).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.All(completions, completion => Assert.Equal(SequenceStatus.FinishedLengthCapped, completion.Status));
        return new ConcurrentResult(requests, completions, model.ForwardedTokens - before);
    }

    private sealed class CountingRecurrentOracle() : OracleModel(new OracleTraits
    {
        Name = "counted-recurrent", Class = FamilyClass.R, EndState = EndStateSupport.CopyAndDonate,
        CanCaptureCopy = true, AdoptPrimaryOnDisplacement = true, Truncation = TruncationKind.None,
        DeviceDirtyOnForward = true,
    }, 8), IModelArchitecture
    {
        private int _forwardedTokens;
        internal int ForwardedTokens => Volatile.Read(ref _forwardedTokens);
        float[] IModelArchitecture.Forward(int[] tokens)
        {
            float[] logits = base.Forward(tokens);
            Interlocked.Add(ref _forwardedTokens, tokens.Length);
            return logits;
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(13)]
    public async Task WholeSystemPromptWarmup_IsPublicAcrossNewSessions_AndPersists(int prefixLength)
    {
        var store = new MemoryCheckpointStore();
        using (var engine = new InferenceEngine(OracleFakes.R(8), Configuration()))
        {
            engine.PrefixCheckpointStore = store;
            var warmup = new SequenceState("startup-warmup", Tokens(prefixLength), 1, 8,
                SamplingConfig.Greedy, sharedPrefixTokens: prefixLength);
            Assert.Equal(prefixLength, warmup.SharedPrefixTokens);
            await Run(engine, warmup);

            foreach (string scope in new[] { "first-session", "new-session" })
            {
                var prompt = Tokens(prefixLength).Concat(new[] { 81, 82, 83 }).ToList();
                var request = Request(scope, prompt, scope, shared: prefixLength);
                Assert.Equal(prefixLength, (await Run(engine, request)).PrefixCacheReusedTokens);

                using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
                var reference = Request("cold", prompt);
                await Run(cold, reference);
                Assert.Equal(reference.OutputTokens, request.OutputTokens);
            }
        }
        Assert.NotNull(store.Bytes);
        using var restarted = new InferenceEngine(OracleFakes.R(8), Configuration());
        restarted.PrefixCheckpointStore = store;
        var afterRestart = Request("restarted-session", Tokens(prefixLength).Concat(new[] { 91, 92 }).ToList(),
            "restarted-session", shared: prefixLength);
        Assert.Equal(prefixLength, (await Run(restarted, afterRestart)).PrefixCacheReusedTokens);
    }

    /// <summary>Qwen 3.5's prefix-cache shape (exact-length holders, persistable) with its
    /// real media rule: a reused prefix may continue across an image span
    /// (Qwen35Model's <c>ReuseAcrossMediaSpan</c>).</summary>
    private static OracleModel MediaRecurrent() => new(new OracleTraits
    {
        Name = "R-media", Class = FamilyClass.R, EndState = EndStateSupport.CopyAndDonate,
        CanCaptureCopy = true, AdoptPrimaryOnDisplacement = true, Persistable = true,
        DeviceDirtyOnForward = true, Truncation = TruncationKind.None, Pages = PageSupport.None,
        ReuseAcrossMediaSpan = true,
    }, 8);

    private static SequenceState ImageTurn(string id, List<int> prompt, IReadOnlyList<PromptMediaSpan> spans,
        int shared, string scope) => new(id, prompt, 3, 8, SamplingConfig.Greedy,
            mediaSpans: spans, cacheScope: scope, sharedPrefixTokens: shared);

    private static List<int> Continue(SequenceState previous, params int[] tail) =>
        previous.PromptTokens.Concat(previous.OutputTokens).Take(previous.NumComputedTokens).Concat(tail).ToList();

    // Live, on Qwen3.8 27B: the warm-up published the 7,219-token shared prompt, and an
    // image chat right after it logged "reuse=0", because the attachment's name was in a
    // tool declaration inside that prefix. With the prefix identical, an image placed after
    // it is the ordinary case: the chat reuses the warm-up's checkpoint, a text follow-up
    // its own turn through the image, and a later turn that attaches another file the turn
    // before it -- each with the output a cold engine computes.
    [Fact]
    public async Task ImageChat_ReusesTheWarmupPrefix_AndEachFollowUpReusesThePreviousTurn()
    {
        const int shared = 16;
        List<int> system = Tokens(shared);
        var store = new MultipleCheckpointStore();
        using var engine = new InferenceEngine(MediaRecurrent(), Configuration());
        engine.PrefixCheckpointStore = store;
        await Run(engine, new SequenceState("warmup", system.Concat(new[] { 201, 202 }).ToList(), 1, 8,
            SamplingConfig.Greedy, cacheScope: "warmup", sharedPrefixTokens: shared));
        engine.FlushPrefixCheckpointSaves();
        Assert.Contains(shared, store.SavedLengths);

        var cat = new PromptMediaSpan(shared + 3, shared + 11, new string('a', 64));
        List<int> imagePrompt = system.Concat(new[] { 203, 204, 205 })
            .Concat(Enumerable.Repeat(240, 8)).Concat(new[] { 206, 207 }).ToList();
        var image = ImageTurn("image", imagePrompt, new[] { cat }, shared, "chat");
        Assert.Equal(shared, (await Run(engine, image)).PrefixCacheReusedTokens);

        var text = ImageTurn("text", Continue(image, 208, 209), new[] { cat }, shared, "chat");
        int textReuse = (await Run(engine, text)).PrefixCacheReusedTokens;
        Assert.True(textReuse >= cat.End, $"the follow-up reused {textReuse}, not past the image ({cat.End})");
        Assert.Equal(image.NumComputedTokens, textReuse);

        List<int> laterPrompt = Continue(text, 210);
        var dog = new PromptMediaSpan(laterPrompt.Count, laterPrompt.Count + 8, new string('b', 64));
        laterPrompt.AddRange(Enumerable.Repeat(241, 8));
        laterPrompt.Add(211);
        var later = ImageTurn("later", laterPrompt, new[] { cat, dog }, shared, "chat");
        Assert.True((await Run(engine, later)).PrefixCacheReusedTokens >= text.NumComputedTokens);
        // The media prefix is never what a store holds: only the text-only shared prefix was saved.
        engine.FlushPrefixCheckpointSaves();
        Assert.All(store.SavedLengths, length => Assert.True(length <= cat.Start));

        using var cold = new InferenceEngine(MediaRecurrent(), Configuration(false));
        foreach (SequenceState warm in new[] { image, text, later })
        {
            var reference = new SequenceState("cold-" + warm.RequestId, warm.PromptTokens.ToList(), 3, 8,
                SamplingConfig.Greedy, mediaSpans: warm.MediaSpans);
            await Run(cold, reference);
            Assert.Equal(reference.OutputTokens, warm.OutputTokens);
        }
    }

    // An image as the first message after a restart (or after the resident checkpoint was
    // evicted) restores the shared prefix from disk like a text chat: the store key is the
    // prefix's text tokens, and the image comes after them. Refusing every media request
    // here meant such a chat prefilled the whole shared prompt again.
    [Fact]
    public async Task ImageChatAfterRestart_RestoresTheSharedPrefixFromDisk()
    {
        const int shared = 16;
        List<int> system = Tokens(shared);
        var store = new MultipleCheckpointStore();
        using (var engine = new InferenceEngine(MediaRecurrent(), Configuration()))
        {
            engine.PrefixCheckpointStore = store;
            await Run(engine, new SequenceState("warmup", system.Concat(new[] { 201 }).ToList(), 1, 8,
                SamplingConfig.Greedy, cacheScope: "warmup", sharedPrefixTokens: shared));
        }

        using var restarted = new InferenceEngine(MediaRecurrent(), Configuration());
        restarted.PrefixCheckpointStore = store;
        var span = new PromptMediaSpan(shared + 2, shared + 10, new string('c', 64));
        List<int> prompt = system.Concat(new[] { 212, 213 }).Concat(Enumerable.Repeat(242, 8)).Concat(new[] { 214 }).ToList();
        var request = ImageTurn("after-restart", prompt, new[] { span }, shared, "fresh");
        Assert.Equal(shared, (await Run(restarted, request)).PrefixCacheReusedTokens);
        Assert.Contains(shared, store.OpenedLengths);
    }

    // With no warm-up -- the first message after a launch whose warm-up was skipped, or a
    // host that never warms -- the image chat itself is the first request to compute the
    // shared prefix. That prefix holds no media, so it is saved like a text chat's; a
    // boundary a span starts before is not. This used to refuse every request with any
    // media, so the next launch prefilled the whole shared prompt again.
    [Theory]
    [InlineData(19, 8, new[] { 16 })]   // the image is in the user turn, behind the shared prompt
    [InlineData(12, 3, new[] { 8 })]    // a span inside the shared prefix: only the ancestor before it
    public async Task ImageChatWithoutAWarmup_SavesTheSharedPrefixBeforeItsImage(int spanStart, int spanLength, int[] saved)
    {
        const int shared = 16;
        var store = new MultipleCheckpointStore();
        using var engine = new InferenceEngine(MediaRecurrent(), Configuration());
        engine.PrefixCheckpointStore = store;
        var span = new PromptMediaSpan(spanStart, spanStart + spanLength, new string('e', 64));
        List<int> prompt = Tokens(spanStart).Concat(Enumerable.Repeat(243, spanLength))
            .Concat(new[] { 215, 216, 217, 218 }).ToList();
        var request = new SequenceState("first", prompt, 3, 8, SamplingConfig.Greedy,
            mediaSpans: new[] { span }, cacheScope: "chat", sharedPrefixTokens: shared,
            publicCheckpointBoundaries: new[] { 8 });

        Assert.Equal(0, (await Run(engine, request)).PrefixCacheReusedTokens);
        engine.FlushPrefixCheckpointSaves();
        foreach (int length in saved)
            Assert.Contains(length, store.SavedLengths);
        Assert.All(store.SavedLengths, length => Assert.True(length < span.Start,
            $"saved a {length}-token prefix at or past the image at {span.Start}"));

        // What was saved is the text prefix the store is keyed by: a text chat after a
        // restart restores it.
        using var restarted = new InferenceEngine(MediaRecurrent(), Configuration());
        restarted.PrefixCheckpointStore = store;
        int longest = saved.Max();
        var text = new SequenceState("text", prompt.Take(longest).Concat(new[] { 219, 220 }).ToList(), 3, 8,
            SamplingConfig.Greedy, cacheScope: "other", sharedPrefixTokens: longest);
        Assert.Equal(longest, (await Run(restarted, text)).PrefixCacheReusedTokens);
    }

    // The gate is per boundary: a checkpoint is looked up only when every media span of the
    // request starts at or after it, because the store key says nothing of an image's pixels.
    [Theory]
    [InlineData(-1, new[] { 16, 8 })]   // no media
    [InlineData(16, new[] { 16, 8 })]   // the span starts exactly at the shared boundary
    [InlineData(12, new[] { 8 })]       // a span inside the shared prefix: only the ancestor
    [InlineData(4, new int[0])]         // a span before every boundary: nothing
    public void CheckpointRestore_IsGatedPerBoundaryByTheFirstMediaSpan(int spanStart, int[] opened)
    {
        using var model = MediaRecurrent();
        var (_, cache) = PendingCheckpointScheduler(model);
        var store = new MultipleCheckpointStore();
        cache!.CheckpointStore = store;
        PromptMediaSpan[]? spans = spanStart < 0
            ? null
            : new[] { new PromptMediaSpan(spanStart, spanStart + 8, new string('d', 64)) };
        var sequence = new SequenceState("gate", Tokens(40), 3, 8, SamplingConfig.Greedy,
            mediaSpans: spans, cacheScope: "gate", sharedPrefixTokens: 16,
            publicCheckpointBoundaries: new[] { 8 });

        Assert.Equal(0, cache.ComputeReusablePrefix(sequence));
        Assert.Equal(opened, store.OpenedLengths);
    }

    [Fact]
    public void DeclineReason_NamesAPromptThatLeftItsOwnSharedPrefix_AndTheRealClamp()
    {
        // Every cached prefix ends inside this prompt's shared prefix: its shared part drifted.
        var drifted = new MatchPlan { Structural = 5_300 };
        Assert.Equal("the prompt leaves every cached prefix at token 5300, inside its 7219-token shared prefix",
            PrefixCacheCoordinator.DescribeDecline(drifted, publicBoundary: 7_219, rewindCapTokens: 16));

        // Gemma 4's rewind past the cap is said as that, and never blamed on a media span --
        // not even one that cut ANOTHER source: each source is described by its own clamps.
        var rewound = new MatchPlan
        {
            Structural = 7_400,
            TruncationDecline = SourceDecline.Clamped,
            TruncationClamps = ClampReasons.RewindCap,
            EndStateDecline = SourceDecline.Clamped,
            EndStateClamps = ClampReasons.Media,
            Clamps = ClampReasons.RewindCap | ClampReasons.Media,
        };
        string reason = PrefixCacheCoordinator.DescribeDecline(rewound, publicBoundary: 7_219, rewindCapTokens: 16)!;
        Assert.Equal("rewinding the cached conversation is cut short by the 16-token rewind cap", reason);
        Assert.DoesNotContain("media", reason, StringComparison.Ordinal);

        var media = new MatchPlan
        {
            Structural = 7_400,
            EndStateDecline = SourceDecline.Clamped,
            EndStateClamps = ClampReasons.Media,
            Clamps = ClampReasons.Media,
        };
        Assert.Equal("the retained state is cut short by a media span",
            PrefixCacheCoordinator.DescribeDecline(media, publicBoundary: 7_219, rewindCapTokens: 16));

        // Every flag has words; only a cut no flag records is "a clamp".
        foreach (ClampReasons flag in Enum.GetValues<ClampReasons>().Where(flag => flag != ClampReasons.None))
            Assert.NotEqual("a clamp", PrefixCacheCoordinator.ClampWords(flag, rewindCapTokens: 16));
        Assert.Equal("the media reuse threshold and the minimum clone length",
            PrefixCacheCoordinator.ClampWords(ClampReasons.MmThreshold | ClampReasons.CloneCost, rewindCapTokens: 16));
        Assert.Equal("a clamp", PrefixCacheCoordinator.ClampWords(ClampReasons.None, rewindCapTokens: 16));

        // Nothing matched at all, or a longer source simply won: nothing to say.
        Assert.Null(PrefixCacheCoordinator.DescribeDecline(new MatchPlan(), publicBoundary: 7_219, rewindCapTokens: 16));
    }

    [Fact]
    public async Task ExplicitNone_DoesNotReadOrPublishPayloads()
    {
        var model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Configuration());
        var first = Request("first", Tokens(32), breaks: Array.Empty<int>());
        await Run(engine, first);
        Assert.Empty(model.RetainedPayloadKeys);
        var second = Request("second", Tokens(32), breaks: Array.Empty<int>());
        Assert.Equal(0, (await Run(engine, second)).PrefixCacheReusedTokens);
    }

    [Fact]
    public async Task CheckpointCapture_ThatFreesRoomBelowItsOwnNode_StillPublishes()
    {
        // A capture that fails for room frees the oldest scoped payload and retries. When that payload lies
        // below the checkpoint's freshly split node, the eviction cascaded through the payload-less node and
        // returned it to the pool, and Publish threw "End states attach to non-root nodes" (Qwen3.8 Flash
        // Next's first CLI turn on ggml_cuda failed this way).
        var model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Configuration());
        // The CLI's load-time warm of its system prefix: the checkpoint at the shared boundary finds no room
        // (nothing to free yet), so only the finished request's state is kept, one edge below that boundary.
        model.FailNext("capture");
        var warmDone = await Run(engine, Request("warm", Tokens(16), "warm", shared: 16));
        // Another conversation displaces the primary, which converts it into a scoped holder: an eviction
        // candidate (the primary itself never is).
        await Run(engine, Request("other", Tokens(8, 200), "elsewhere"));
        Assert.Contains(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens > 16);

        // Turn 1 shares the boundary, not the warm's tail. Its capture at 16 fails once, frees the warm's
        // holder below the boundary node, and must still publish there.
        model.FailNext("capture");
        var turn = Request("turn", Tokens(16).Concat(Tokens(16, 81)).ToList(), "conversation", shared: 16);
        var completion = await Run(engine, turn);
        Assert.Equal(warmDone.Status, completion.Status);
        Assert.Equal(warmDone.OutputTokenCount, completion.OutputTokenCount);
        Assert.Contains(model.RetainedPayloadKeys, key => model.MeasureEndState(key).Tokens == 16);
    }

    [Fact]
    public async Task OtherScope_CannotUsePrivateEndState()
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
        var first = Request("first", Tokens(32), "a");
        await Run(engine, first);
        var next = first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens)
            .Concat(new[] { 91, 92 }).ToList();
        Assert.Equal(0, (await Run(engine, Request("other", next, "b"))).PrefixCacheReusedTokens);
    }

    /// <summary>A conversation that is over for good leaves no state behind, at once or with the last of its requests; what it shares
    /// with others and what others left stays.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnEndedConversation_GivesItsStatesUp(bool whileItRuns)
    {
        var gate = new ComputeGate();
        using var model = new PausingOracle(gate);
        using var engine = new InferenceEngine(model, Configuration()) { ComputeGate = gate };
        PrefixTree tree = engine.RadixCache!.Tree;
        int[] Private() => tree.PayloadKeys.Select(key => tree.TryGetNodeByKey(key, out RadixNode node) ? node.ScopeIx : 0).Where(scope => scope != 0)
            .Order().ToArray();
        async Task<InferenceCompletion> Serve(SequenceState request)
        {
            Task<InferenceCompletion> running = engine.SubmitRequest(request).Completion;
            while (!running.IsCompleted)
            {
                gate.Open();
                await Task.Delay(1);
            }
            await engine.WhenStepSettledAsync();
            return await running;
        }
        List<int> Next(SequenceState turn) => turn.PromptTokens.Concat(turn.OutputTokens).Take(turn.NumComputedTokens).Concat(new[] { 91, 92 }).ToList();

        SequenceState ended = Request("ended", Tokens(32), "a", shared: 16), other = Request("other", Tokens(16).Concat(Tokens(16, 60)).ToList(), "b", shared: 16);
        await Serve(ended);
        int[] its = Private();
        await Serve(other);
        Assert.NotEmpty(its);
        int[] others = Private().Except(its).ToArray();
        Assert.Single(others);
        Task<InferenceCompletion>? last = null;
        if (whileItRuns)
        {
            // Stands still after the prompt; its state is taken with it.
            int calls = model.ForwardCalls;
            gate.Open();
            last = engine.SubmitRequest(Request("last", Next(ended), "a", shared: 16)).Completion;
            Assert.True(SpinWait.SpinUntil(() => model.ForwardCalls > calls && engine.StepsHeldByGate > 0, TimeSpan.FromSeconds(5)));
        }
        engine.EndConversation("a");
        engine.EndConversation("nobody's");
        if (last != null)
        {
            while (!last.IsCompleted)
            {
                gate.Open();
                await Task.Delay(1);
            }
            Assert.True((await last).PrefixCacheReusedTokens > 16);
        }
        gate.Open();
        await engine.WhenStepSettledAsync();
        Assert.Equal(others, Private().Distinct());
        Assert.Equal(2, tree.Scopes.LiveCount);   // the public one and the other conversation's

        SequenceState again = Request("again", Next(ended), "a", shared: 16);
        Assert.Equal(16, (await Serve(again)).PrefixCacheReusedTokens);
        Assert.Equal(other.NumComputedTokens, (await Serve(Request("other-2", Next(other), "b", shared: 16))).PrefixCacheReusedTokens);
        // Taken up again, it is a conversation like any other.
        Assert.Equal(again.NumComputedTokens, (await Serve(Request("again-2", Next(again), "a", shared: 16))).PrefixCacheReusedTokens);
    }

    [Fact]
    public async Task PrimaryOnlyFamily_ContinuesItsRadixPrefix()
    {
        var traits = new OracleTraits
        {
            Name = "primary", Class = FamilyClass.S, EndState = EndStateSupport.None,
            Pages = PageSupport.None, Truncation = TruncationKind.Any, PrimaryResident = true,
        };
        using var engine = new InferenceEngine(new OracleModel(traits, 8), Configuration());
        var first = Request("first", Tokens(32));
        await Run(engine, first);
        var prompt = first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens)
            .Concat(new[] { 71, 72 }).ToList();
        var second = Request("second", prompt);
        Assert.Equal(first.NumComputedTokens, (await Run(engine, second)).PrefixCacheReusedTokens);
        using var baseline = new InferenceEngine(new OracleModel(traits, 8), Configuration(false));
        var cold = Request("cold", prompt);
        await Run(baseline, cold);
        Assert.Equal(cold.OutputTokens, second.OutputTokens);
    }

    [Fact]
    public async Task Shutdown_ReleasesAllTreeOwnedPayloads()
    {
        var model = OracleFakes.R(8);
        var engine = new InferenceEngine(model, Configuration());
        await Run(engine, Request("seed", Tokens(32), shared: 16));
        engine.Dispose();
        Assert.Empty(model.RetainedPayloadKeys);
    }

    [Fact]
    public async Task CacheOverrides_DisableOwnedPayloadCopies()
    {
        const string privateSetting = "TS_RETAINED_FUSED_CACHE_MAX", publicSetting = "TS_PREFIX_CHECKPOINTS_MAX";
        string? previousPrivate = Environment.GetEnvironmentVariable(privateSetting);
        string? previousPublic = Environment.GetEnvironmentVariable(publicSetting);
        try
        {
            Environment.SetEnvironmentVariable(privateSetting, "0");
            Environment.SetEnvironmentVariable(publicSetting, "0");
            var model = OracleFakes.R(8);
            using var engine = new InferenceEngine(model, Configuration());
            await Run(engine, Request("seed", Tokens(32), shared: 16));
            var other = Request("other", Tokens(32), "different", shared: 16);
            Assert.Equal(0, (await Run(engine, other)).PrefixCacheReusedTokens);
            Assert.Empty(model.RetainedPayloadKeys);
        }
        finally
        {
            Environment.SetEnvironmentVariable(privateSetting, previousPrivate);
            Environment.SetEnvironmentVariable(publicSetting, previousPublic);
        }
    }

    [Fact]
    public async Task MemoryPressure_EvictsOldConversation_AndRecomputesCorrectly()
    {
        var model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Configuration());
        var first = Request("first", Tokens(32), "a");
        await Run(engine, first);
        await Run(engine, Request("latest", Tokens(32, 61), "b"));
        engine.TrimIdleMemory();
        var prompt = first.PromptTokens.Concat(first.OutputTokens).Take(first.NumComputedTokens)
            .Concat(new[] { 101, 102 }).ToList();
        var after = Request("after-trim", prompt, "a");
        Assert.Equal(0, (await Run(engine, after)).PrefixCacheReusedTokens);
        using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
        var reference = Request("reference", prompt);
        await Run(cold, reference);
        Assert.Equal(reference.OutputTokens, after.OutputTokens);
    }

    [Fact]
    public void PublicCheckpoint_CannotRemainAboveHardResourceCap()
    {
        using var model = OracleFakes.R(8);
        model.SpareBytes = 1; // The recurrent state alone needs 1,024 bytes.
        var pool = new BlockPool(32, 8, 64);
        var scheduler = new ContinuousBatchScheduler(Configuration(), pool);
        var cache = new PrefixCacheCoordinator(model, pool, scheduler,
            model.GetPrefixCacheCapabilities(), NullLogger.Instance);
        var sequence = Request("prefix", Tokens(16), shared: 16);
        foreach (var block in pool.AllocateNew(2)!) sequence.BlockTable.AppendBlock(block);
        model.Forward(sequence.PromptTokens.ToArray());
        sequence.SetComputedTokensForPrefixAdoption(16);
        cache.CaptureCheckpoint(sequence);
        Assert.Empty(model.RetainedPayloadKeys);
        Assert.Equal(0, cache.Tree.PublicEndStateCount);
        Assert.True(cache.Tree.Cached.StateSnapshot <= cache.Tree.EffectiveCap(ResourceClass.StateSnapshot));
        cache.Reset();
        pool.Free(sequence.BlockTable.Clear());
    }

    [Fact]
    public void CompletedColdConversations_DoNotAccumulateScopeMetadata()
    {
        using var model = OracleFakes.R(8);
        var pool = new BlockPool(32, 8, 64);
        var scheduler = new ContinuousBatchScheduler(Configuration(), pool);
        var cache = new PrefixCacheCoordinator(model, pool, scheduler,
            model.GetPrefixCacheCapabilities(), NullLogger.Instance);
        for (int i = 0; i < 500; i++)
        {
            var request = Request($"request-{i}", Tokens(16), $"conversation-{i}", breaks: Array.Empty<int>());
            cache.EnsureRequest(request);
            cache.ReleaseRequest(request);
        }
        Assert.Equal(0, cache.RequestCount);
        Assert.Equal(1, cache.Tree.Scopes.LiveCount); // Only the public scope remains.
        Assert.Equal(2, cache.Tree.Scopes.Capacity); // The same private slot was reused.
        cache.Reset();
    }

    [Theory]
    [InlineData("TS_SCHED_DISABLE_BATCHED", "1")]
    [InlineData("TS_PER_SEQ_FUSED", "0")]
    public async Task DisablingHolderExecutionRoute_RecomputesWithoutAdoptingUnreadableHolders(string name, string value)
    {
        string? previous = Environment.GetEnvironmentVariable(name);
        try
        {
            Environment.SetEnvironmentVariable(name, value);
            using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
            var first = Request("first", Tokens(32));
            await Run(engine, first);
            var prompt = Tokens(32).Concat(new[] { 81, 82 }).ToList();
            var after = Request("after", prompt);
            await Run(engine, after);
            using var cold = new InferenceEngine(OracleFakes.R(8), Configuration(false));
            var reference = Request("reference", prompt);
            await Run(cold, reference);
            Assert.Equal(reference.OutputTokens, after.OutputTokens);
        }
        finally { Environment.SetEnvironmentVariable(name, previous); }
    }

    [Fact]
    public async Task ShutdownWithActiveHolders_ReleasesRequestsAndCompletesConsumers()
    {
        var gate = new ComputeGate();
        gate.Close();
        var model = new PausingOracle(gate);
        var engine = new InferenceEngine(model, Configuration()) { ComputeGate = gate };
        var first = engine.SubmitRequest(new SequenceState("a", Tokens(32), 100, 8,
            SamplingConfig.Greedy, cacheScope: "a"));
        var second = engine.SubmitRequest(new SequenceState("b", Tokens(32, 61), 100, 8,
            SamplingConfig.Greedy, cacheScope: "b"));
        gate.Open();
        try
        {
            Assert.True(SpinWait.SpinUntil(() => model.ForwardCalls >= 2 && engine.StepsHeldByGate > 0,
                TimeSpan.FromSeconds(5)), "Both requests should pause with live per-request holders.");
            Assert.True(model.PrivateHolderCount > 0);
        }
        finally { engine.Dispose(); }
        Assert.Equal(0, model.PrivateHolderCount);
        Assert.Empty(model.RetainedPayloadKeys);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => first.Completion);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => second.Completion);
    }

    private sealed class PausingOracle(ComputeGate gate) : OracleModel(new OracleTraits
    {
        Name = "paused", Class = FamilyClass.R, EndState = EndStateSupport.CopyAndDonate,
        CanCaptureCopy = true, AdoptPrimaryOnDisplacement = true, Truncation = TruncationKind.None,
    }, 8), IModelArchitecture
    {
        private int _forwardCalls;
        internal int ForwardCalls => Volatile.Read(ref _forwardCalls);
        float[] IModelArchitecture.Forward(int[] tokens)
        {
            var logits = base.Forward(tokens);
            Interlocked.Increment(ref _forwardCalls);
            gate.Close();
            return logits;
        }
    }

    /// <summary>What a live conversation goes on from is not the end of a reply that its user cut short: where a state cannot be cut to what they heard,
    /// none is kept, which would push out the one that the next reply starts from. A chat goes on from all that was written.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AReplyThatIsCutShortLeavesAStateOnlyToAChat(bool isLive)
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Configuration());
        int kept = 0;
        for (int i = 0; i < 12; i++)
        {
            using var stop = new CancellationTokenSource();
            var reply = new SequenceState("reply " + i, Tokens(40, 1 + 10 * i), 1000, 8, SamplingConfig.Greedy, cacheScope: "conversation " + i) { IsLive = isLive };
            InferenceRequestHandle handle = engine.SubmitRequest(reply, stop.Token);
            await handle.Tokens.ReadAsync();
            stop.Cancel();
            Assert.Equal(SequenceStatus.FinishedAborted, (await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10))).Status);
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(10));
            SequenceState next = Request("next " + i, reply.PromptTokens.Concat(reply.OutputTokens).Concat(Tokens(4, 200)).ToList(), "conversation " + i);
            kept += (await Run(engine, next)).PrefixCacheReusedTokens > reply.PromptTokens.Count ? 1 : 0;
        }
        if (isLive) Assert.Equal(0, kept);
        else Assert.InRange(kept, 1, 12);
    }

    [Fact]
    public async Task AbortingNonBatchedModel_ReleasesRadixRequestMetadata()
    {
        var inner = new OracleModel(new OracleTraits
        {
            Name = "non-batched", Class = FamilyClass.S, Truncation = TruncationKind.Any,
            EndState = EndStateSupport.None, Pages = PageSupport.None,
        }, 8);
        using var model = new NonBatchedOracle(inner);
        using var engine = new InferenceEngine(model, Configuration());
        model.AfterForward = () => engine.Abort("cancelled");
        var request = new SequenceState("cancelled", Tokens(32), 100, 8,
            SamplingConfig.Greedy, cacheScope: "scope");
        var completion = await Run(engine, request);
        Assert.Equal(SequenceStatus.FinishedAborted, completion.Status);
        Assert.Equal(0, Assert.IsType<PrefixCacheCoordinator>(inner.Sink).RequestCount);
    }

    private sealed class NonBatchedOracle(OracleModel inner) : IModelArchitecture, IPrefixCacheModel
    {
        internal Action? AfterForward;
        public ModelConfig Config => inner.Config;
        public ITokenizer Tokenizer => inner.Tokenizer;
        public IMultimodalInjector MultimodalInjector => inner.MultimodalInjector;
        public IBackendExecutionPlan ExecutionPlan => inner.ExecutionPlan;
        public bool SupportsKVCacheTruncation => true;
        public float[] Forward(int[] tokens)
        {
            float[] logits = inner.Forward(tokens);
            Action? callback = AfterForward;
            AfterForward = null;
            callback?.Invoke();
            return logits;
        }
        public void ResetKVCache() => inner.ResetKVCache();
        public void TruncateKVCache(int tokenCount) => inner.TruncateKVCache(tokenCount);
        public void Dispose() => inner.Dispose();
        public PrefixCacheCapabilities GetPrefixCacheCapabilities() => inner.GetPrefixCacheCapabilities();
        public void AttachPrefixCache(IPrefixPayloadSink sink) => inner.AttachPrefixCache(sink);
        public bool TryCaptureCopy(string id, string key, out PayloadFootprint footprint) => inner.TryCaptureCopy(id, key, out footprint);
        public bool TryCaptureDonate(string id, string key, int length, out PayloadFootprint footprint) => inner.TryCaptureDonate(id, key, length, out footprint);
        public bool TryConvertPrimary(string key, int length, out PayloadFootprint footprint) => inner.TryConvertPrimary(key, length, out footprint);
        public bool TryMaterialize(in MaterializeRequest request) => inner.TryMaterialize(request);
        public bool TryReturnDonation(string id, string key) => inner.TryReturnDonation(id, key);
        public bool CanMaterialize(string key, int count, int target) => inner.CanMaterialize(key, count, target);
        public void ReleasePayloads(ReadOnlySpan<string> keys, ReleaseReason reason) => inner.ReleasePayloads(keys, reason);
        public PayloadFootprint MeasureEndState(string key) => inner.MeasureEndState(key);
        public ResourceVector EstimateCloneBytes(string key, int count) => inner.EstimateCloneBytes(key, count);
        public bool TryCopyPagedToHolder(ReadOnlySpan<int> ids, int tokens, string id) => inner.TryCopyPagedToHolder(ids, tokens, id);
        public bool TryExport(string key, Stream stream) => inner.TryExport(key, stream);
        public bool TryImport(string key, int tokens, Stream stream, out PayloadFootprint footprint) => inner.TryImport(key, tokens, stream, out footprint);
        public bool TryBeginImport(int tokens, out object? ticket) => inner.TryBeginImport(tokens, out ticket);
        public bool RunImportRead(object ticket, Stream stream) => inner.RunImportRead(ticket, stream);
        public bool TryCommitImport(object ticket, string key, out PayloadFootprint footprint) => inner.TryCommitImport(ticket, key, out footprint);
        public void AbortImport(object ticket) => inner.AbortImport(ticket);
        public long QuerySpareBytes(ResourceClass cls) => inner.QuerySpareBytes(cls);
    }

    private sealed class MemoryCheckpointStore : IPrefixCheckpointStore
    {
        internal byte[]? Bytes;
        private int[]? _tokens;
        public bool TryOpen(string modelFingerprint, ReadOnlySpan<int> prefixTokens, out Stream payload)
        {
            if (Bytes is not null && prefixTokens.SequenceEqual(_tokens))
            {
                payload = new MemoryStream(Bytes, writable: false);
                return true;
            }
            payload = null!;
            return false;
        }
        public bool Save(string modelFingerprint, ReadOnlySpan<int> prefixTokens, Action<Stream> writePayload)
        {
            using var stream = new MemoryStream();
            writePayload(stream);
            _tokens = prefixTokens.ToArray();
            Bytes = stream.ToArray();
            return true;
        }
    }

    private sealed class MultipleCheckpointStore : IPrefixCheckpointStore
    {
        private readonly Dictionary<string, byte[]> _payloads = new();
        internal int Count { get { lock (_payloads) return _payloads.Count; } }
        internal readonly List<int> SavedLengths = new();
        internal readonly List<int> OpenedLengths = new();
        /// <summary>How often the longest saved prefix was asked for.</summary>
        internal int Asked;
        public bool TryOpen(string modelFingerprint, ReadOnlySpan<int> prefixTokens, out Stream payload)
        {
            OpenedLengths.Add(prefixTokens.Length);
            if (_payloads.TryGetValue(modelFingerprint + ":" + string.Join(',', prefixTokens.ToArray()), out byte[]? bytes))
            {
                payload = new MemoryStream(bytes, writable: false);
                return true;
            }
            payload = null!;
            return false;
        }
        public bool Save(string modelFingerprint, ReadOnlySpan<int> prefixTokens, Action<Stream> writePayload)
        {
            using var stream = new MemoryStream();
            writePayload(stream);
            lock (_payloads) _payloads[modelFingerprint + ":" + string.Join(',', prefixTokens.ToArray())] = stream.ToArray();
            SavedLengths.Add(prefixTokens.Length);
            return true;
        }
        public int LongestPrefix(string modelFingerprint, ReadOnlySpan<int> tokens)
        {
            Asked++;
            string prompt = modelFingerprint + ":" + string.Join(',', tokens.ToArray()) + ",";
            lock (_payloads)
                return _payloads.Keys.Where(saved => prompt.StartsWith(saved + ",", StringComparison.Ordinal)).Select(saved => saved.Split(':')[^1].Split(',').Length).DefaultIfEmpty().Max();
        }
    }
}
