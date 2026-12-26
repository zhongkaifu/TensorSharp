using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using InferenceWeb.Tests.PrefixCache.Fakes;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using Xunit;

namespace InferenceWeb.Tests.PrefixCache;

/// <summary>Requests that arrive together with the start of their public prefixes in common, such as one set of tools ahead of
/// different system texts: one of them computes it, with the whole step, and the others start from its checkpoint.</summary>
public partial class RadixHolderEngineTests
{
    private const int InCommon = 320, PublicPrefix = 400;

    private static SchedulerConfig Wide(bool enabled = true, int solo = 1024) => new()
    {
        BlockSize = 8, NumBlocks = 4096, MaxNumRunningSequences = 16, MaxNumBatchedTokens = 1024,
        MaxPrefillChunkSize = 64, SoloPrefillChunkSize = solo, EnablePrefixCaching = enabled, StopRepetition = false,
    };

    private static List<int> Text(int seed, int count)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => random.Next(1, 250)).ToList();
    }

    /// <summary>A conversation whose public prefix leaves the others' after <paramref name="common"/> tokens, and 17 tokens after it.</summary>
    private static SequenceState Conversation(int kind, int common = InCommon, int shared = PublicPrefix, int related = 0,
        IReadOnlyList<int>? breaks = null, string? id = null)
    {
        List<int> own = Text(100 + kind, shared + 17 - common);
        own[0] = 1 + kind;   // they part exactly here
        return new SequenceState(id ?? "kind-" + kind, Text(1, common).Concat(own).ToList(), 3, 8, SamplingConfig.Greedy,
            cacheScope: "conversation-" + kind, sharedPrefixTokens: shared, cacheBreakpoints: breaks, relatedPrefixTokens: related);
    }

    /// <summary>The first of the kind did not know of the others. It stops where they part, wherever they say so themselves, after
    /// a step that a share of the budget (256 tokens) would have cut.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(InCommon)]
    public void TheFirstRequest_ComputesWhatTheOthersShareWithIt_WithTheWholeStep(int related)
    {
        using var model = OracleFakes.R(8);
        var (scheduler, _) = PendingCheckpointScheduler(model, configuration: Wide());
        SequenceState[] requests = Enumerable.Range(0, 4).Select(kind => Conversation(kind, related: kind == 0 ? 0 : related)).ToArray();
        Assert.Equal(new[] { PublicPrefix }, requests[0].PublicCheckpointBoundaries);
        foreach (SequenceState request in requests) scheduler.Submit(request);

        ScheduledSequenceWork work = Assert.Single(scheduler.Schedule().ScheduledWork);
        Assert.Equal((requests[0], InCommon), (work.Sequence, work.NumScheduledTokens));
        Assert.Equal(new[] { InCommon, PublicPrefix }, requests[0].PublicCheckpointBoundaries);
        Assert.Equal((true, false), (requests[0].IsRelatedPrefix(InCommon), requests[0].IsRelatedPrefix(PublicPrefix)));
        Assert.Equal(3, scheduler.WaitingCount);

        // Where no checkpoint came of it (no executor took one here) the second computes them for the rest, and so on: one
        // after another they have their first tokens sooner than all of them side by side.
        requests[0].AdvanceComputedTokens(InCommon);
        SchedulerOutput next = scheduler.Schedule();
        Assert.Equal(new[] { (requests[0], PublicPrefix - InCommon), (requests[1], InCommon) },
            next.ScheduledWork.Select(item => (item.Sequence, item.NumScheduledTokens)));
    }

    /// <summary>A prefix that they have in common whole, longer than a step: read in whole steps, however many wait for it.</summary>
    [Fact]
    public void OnePublicPrefix_IsReadInWholeSteps()
    {
        using var model = OracleFakes.R(8);
        var (scheduler, _) = PendingCheckpointScheduler(model, configuration: Wide());
        List<int> system = Text(1, 1500);
        SequenceState[] requests = Enumerable.Range(0, 12).Select(i =>
            Request("chat-" + i, system.Concat(Text(300 + i, 20)).ToList(), "chat-" + i, shared: system.Count)).ToArray();
        foreach (SequenceState request in requests) scheduler.Submit(request);
        foreach (int tokens in new[] { 1024, 1500 - 1024 })
        {
            ScheduledSequenceWork work = Assert.Single(scheduler.Schedule().ScheduledWork);
            Assert.Equal((requests[0], tokens), (work.Sequence, work.NumScheduledTokens));
            requests[0].AdvanceComputedTokens(tokens);
        }
        Assert.Equal(new[] { 1500 }, requests[0].PublicCheckpointBoundaries);
    }

    /// <summary>What two have in common counts from 256 tokens on, in steps of 32, unless it is all of the second's public prefix;
    /// neither a request with a cache policy of its own nor one ahead of it is made to take part.</summary>
    [Theory]
    [InlineData(255, PublicPrefix, null, null, 0)]
    [InlineData(287, PublicPrefix, null, null, 256)]
    [InlineData(300, 300, null, null, 300)]
    [InlineData(200, 200, null, null, 0)]
    [InlineData(InCommon, PublicPrefix, "first", null, 0)]
    [InlineData(InCommon, PublicPrefix, null, "second", 0)]
    public void WhatTwoRequestsHaveInCommon_IsWorthACheckpointFrom256TokensOn(int common, int shared, string? policyOf, string? unread, int boundary)
    {
        using var model = OracleFakes.R(8);
        var (scheduler, _) = PendingCheckpointScheduler(model, configuration: Wide());
        SequenceState first = Conversation(0, common, breaks: policyOf == null ? null : new[] { PublicPrefix });
        SequenceState second = Conversation(1, common, shared, breaks: unread == null ? null : Array.Empty<int>());
        scheduler.Submit(first);
        scheduler.Submit(second);
        List<ScheduledSequenceWork> works = scheduler.Schedule().ScheduledWork;
        Assert.Equal(boundary == 0 ? 2 : 1, works.Count);
        Assert.Equal(boundary == 0 ? PublicPrefix : boundary, works[0].NumScheduledTokens);
        Assert.Equal(boundary == 0 ? new[] { PublicPrefix } : new[] { boundary, PublicPrefix }, first.PublicCheckpointBoundaries);
        Assert.Equal(boundary != 0 && boundary != shared, first.IsRelatedPrefix(boundary));
    }

    /// <summary>One that arrives while the first is still short of where they part waits for it there; later it computes its own.</summary>
    [Theory]
    [InlineData(64, true)]
    [InlineData(InCommon + 8, false)]
    public void ALaterRequest_WaitsForARunningPromptShortOfWhereTheyPart(int computed, bool waits)
    {
        using var model = OracleFakes.R(8);
        var (scheduler, _) = PendingCheckpointScheduler(model, configuration: Wide(solo: computed));
        SequenceState first = Conversation(0), second = Conversation(1);
        scheduler.Submit(first);
        Assert.Equal(computed, Assert.Single(scheduler.Schedule().ScheduledWork).NumScheduledTokens);
        first.AdvanceComputedTokens(computed);
        scheduler.Submit(second);
        List<ScheduledSequenceWork> works = scheduler.Schedule().ScheduledWork;
        Assert.Equal(waits ? new[] { first } : new[] { first, second }, works.Select(work => work.Sequence));
        Assert.Equal((waits ? InCommon : PublicPrefix) - computed, works[0].NumScheduledTokens);
    }

    /// <summary>Submits them together and returns what the first step computes, once they are all answered.</summary>
    private static async Task<List<ScheduledSequenceWork>> FirstStep(InferenceEngine engine, params SequenceState[] requests)
    {
        List<ScheduledSequenceWork>? first = null;
        engine.ScheduledForTests = output => first ??= output.ScheduledWork.ToList();
        engine.ComputeGate = new ComputeGate();
        engine.ComputeGate.Close();
        InferenceRequestHandle[] handles = requests.Select(request => engine.SubmitRequest(request)).ToArray();
        engine.ComputeGate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        return first!;
    }

    /// <summary>What the cache holds of it does not count towards the 256 tokens, and nobody waits for a request that starts behind
    /// where it could start itself.</summary>
    [Theory]
    [InlineData(200, false, 2)]
    [InlineData(300, false, 1)]
    [InlineData(300, true, 2)]
    public async Task WhatIsCached_IsNotWaitedFor(int further, bool ofTheSecondAlone, int atOnce)
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Wide());
        await Run(engine, ofTheSecondAlone
            ? Request("earlier", Text(1, PublicPrefix).Concat(Text(5, 17)).ToList(), "conversation-1", breaks: new[] { PublicPrefix })
            : Conversation(5, PublicPrefix));
        int common = PublicPrefix + further;
        SequenceState first = Conversation(0, common, common + 80), second = Conversation(1, common, common + 80);
        Assert.Equal(atOnce, (await FirstStep(engine, first, second)).Count);
        Assert.Equal(ofTheSecondAlone ? 0 : PublicPrefix, first.PrefixCacheReusedTokens);
        Assert.Equal(atOnce == 2 ? PublicPrefix : common - common % SequenceState.RelatedPrefixStep, second.PrefixCacheReusedTokens);
    }

    /// <summary>One that was to wait, and whose prefix came from a file meanwhile, takes a share of the step like the ones behind it.</summary>
    [Fact]
    public async Task AWaiterServedAfterAll_TakesOneShareOfTheStep()
    {
        var store = new MultipleCheckpointStore();
        using (var engine = new InferenceEngine(OracleFakes.R(8), Wide()) { PrefixCheckpointStore = store })
        {
            await Run(engine, Conversation(0, PublicPrefix));
            engine.FlushPrefixCheckpointSaves();
        }
        using var restarted = new InferenceEngine(OracleFakes.R(8), Wide()) { PrefixCheckpointStore = store };
        List<ScheduledSequenceWork> works = await FirstStep(restarted, Conversation(1, PublicPrefix),
            Request("long", Text(1, PublicPrefix).Concat(Text(7, 2000)).ToList(), "long", shared: PublicPrefix), Request("other", Text(8, 2000), "other"));
        Assert.Equal(new[] { "kind-1", "long", "other" }, works.Select(work => work.Sequence.RequestId));
        Assert.Equal(17, works[0].NumScheduledTokens);
        Assert.All(works.Skip(1), work => Assert.InRange(work.NumScheduledTokens, 480, 520));
    }

    /// <summary>Four at once compute what they have in common once and answer as each does alone; four more of the kind find it in
    /// the cache and wait for nobody.</summary>
    [Fact]
    public async Task RequestsAtOnce_ComputeWhatTheyShareOnce_AndAnswerAsAlone()
    {
        var gate = new ComputeGate();
        var model = new CountingRecurrentOracle();
        var firsts = new List<int>();
        using var engine = new InferenceEngine(model, Wide()) { ComputeGate = gate };
        engine.ScheduledForTests = output => { lock (firsts) firsts.Add(output.ScheduledWork.Count); };
        var asked = new List<SequenceState>();
        foreach (int group in new[] { 0, 4 })
        {
            lock (firsts) firsts.Clear();
            gate.Close();
            SequenceState[] requests = Enumerable.Range(group, 4).Select(kind => Conversation(kind)).ToArray();
            asked.AddRange(requests);
            InferenceRequestHandle[] handles = requests.Select(request => engine.SubmitRequest(request)).ToArray();
            gate.Open();
            InferenceCompletion[] completions = await Task.WhenAll(handles.Select(handle => handle.Completion)).WaitAsync(TimeSpan.FromSeconds(10));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(new[] { group == 0 ? 0 : InCommon, InCommon, InCommon, InCommon }, completions.Select(completion => completion.PrefixCacheReusedTokens));
        }

        var coldModel = new CountingRecurrentOracle();
        using var cold = new InferenceEngine(coldModel, Wide(false));
        foreach (SequenceState warm in asked)
        {
            SequenceState reference = Request("cold-" + warm.RequestId, warm.PromptTokens);
            await Run(cold, reference);
            Assert.Equal(reference.OutputTokens, warm.OutputTokens);
        }
        Assert.Equal(7 * InCommon, coldModel.ForwardedTokens - model.ForwardedTokens);
    }

    /// <summary>The checkpoint that only these requests know of gets no file. One that is the whole public prefix of a request does,
    /// though another request computed it, and serves that conversation after a restart.</summary>
    [Theory]
    [InlineData(PublicPrefix)]
    [InlineData(InCommon)]
    public async Task ALearnedCheckpoint_GetsAFileWhereItIsAWholePublicPrefix(int shared)
    {
        var store = new MultipleCheckpointStore();
        var gate = new ComputeGate();
        SequenceState second = Conversation(1, shared: shared);
        using (var engine = new InferenceEngine(OracleFakes.R(8), Wide()) { PrefixCheckpointStore = store, ComputeGate = gate })
        {
            gate.Close();
            InferenceRequestHandle[] handles = new[] { Conversation(0), second }.Select(request => engine.SubmitRequest(request)).ToArray();
            gate.Open();
            foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(InCommon, second.PrefixCacheReusedTokens);
            engine.FlushPrefixCheckpointSaves();
        }
        bool whole = shared == InCommon;
        Assert.Contains(PublicPrefix, store.SavedLengths);
        Assert.Equal(whole, store.SavedLengths.Contains(InCommon));
        Assert.Equal(whole, store.OpenedLengths.Contains(InCommon));

        // The first conversation's prefix comes from its file after a restart, past what the others were to wait for: they do not.
        using var restarted = new InferenceEngine(OracleFakes.R(8), Wide()) { PrefixCheckpointStore = store, ComputeGate = gate };
        int atFirst = 0;
        restarted.ScheduledForTests = output => { if (atFirst == 0) atFirst = output.ScheduledWork.Count; };
        gate.Close();
        SequenceState[] again = { Conversation(0, id: "again-0"), Conversation(1, shared: shared, id: "again-1"), Conversation(2, id: "again-2") };
        InferenceRequestHandle[] next = again.Select(request => restarted.SubmitRequest(request)).ToArray();
        gate.Open();
        foreach (InferenceRequestHandle handle in next) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(PublicPrefix, again[0].PrefixCacheReusedTokens);
        Assert.Equal(whole ? InCommon : PublicPrefix, again[1].PrefixCacheReusedTokens);
        Assert.Equal(3, atFirst);
        Assert.Equal(second.OutputTokens, again[1].OutputTokens);
    }
}
