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

    private static SchedulerConfig Wide(bool enabled = true, int solo = 1024, int step = 1024) => new()
    {
        BlockSize = 8, NumBlocks = 4096, MaxNumRunningSequences = 16, MaxNumBatchedTokens = step,
        MaxPrefillChunkSize = 64, SoloPrefillChunkSize = solo, EnablePrefixCaching = enabled, StopRepetition = false,
    };

    private static List<int> Text(int seed, int count)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => random.Next(1, 250)).ToList();
    }

    /// <summary>A conversation whose public prefix leaves the others' after <paramref name="common"/> tokens, and
    /// <paramref name="after"/> tokens after it.</summary>
    private static SequenceState Conversation(int kind, int common = InCommon, int shared = PublicPrefix, int related = 0,
        IReadOnlyList<int>? breaks = null, string? id = null, int after = 17)
    {
        List<int> own = Text(100 + kind, shared + after - common);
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
        // (As long as the first: a shorter one would go before it.)
        SequenceState second = Conversation(1, common, shared, breaks: unread == null ? null : Array.Empty<int>(), after: PublicPrefix + 17 - shared);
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

    /// <summary>A running prompt that others wait for goes where the first of them would, by what is left of that one and by its
    /// priority.</summary>
    [Theory]
    [InlineData(0, 900)]
    [InlineData(1, 100)]
    public void APromptOthersWaitFor_GoesInTheirPlace(int priority, int other)
    {
        using var model = OracleFakes.R(8);
        var (scheduler, _) = PendingCheckpointScheduler(model, configuration: Wide(solo: 256, step: 256));
        SequenceState first = Conversation(0, after: 1000), waiter = Conversation(1);
        waiter.Priority = priority;
        scheduler.Submit(first);
        Assert.Equal(256, Assert.Single(scheduler.Schedule().ScheduledWork).NumScheduledTokens);
        first.AdvanceComputedTokens(256);
        scheduler.Submit(Request("other", Text(9, other), "other"));
        scheduler.Submit(waiter);
        ScheduledSequenceWork work = Assert.Single(scheduler.Schedule().ScheduledWork);
        Assert.Equal((first, InCommon - 256), (work.Sequence, work.NumScheduledTokens));
    }

    /// <summary>One whose cached prefix the model has no room to clone waits until a request ends, and those behind it with it:
    /// computing that prefix again beside the others would take more room yet.</summary>
    [Fact]
    public async Task APrefixThereIsNoRoomToClone_IsWaitedFor()
    {
        OracleModel model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Wide());
        engine.StepTimeForTests = _ => 1;   // (by the clock rows may seem to be all that costs, and the step of the two would end with the first)
        await Run(engine, Conversation(5, PublicPrefix));
        model.FailNext("clone");
        var steps = new List<string[]>();
        engine.ScheduledForTests = output => { lock (steps) steps.Add(output.ScheduledWork.Select(work => work.Sequence.RequestId).ToArray()); };
        var gate = engine.ComputeGate = new ComputeGate();
        gate.Close();
        SequenceState waiter = Conversation(1, PublicPrefix);
        InferenceRequestHandle[] handles = new[] { Request("answer", Text(9, 5), "answer"), waiter, Request("behind", Text(8, 300), "behind") }
            .Select(request => engine.SubmitRequest(request)).ToArray();
        gate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        lock (steps)
        {
            int alone = steps.TakeWhile(step => step.SequenceEqual(new[] { "answer" })).Count();
            Assert.InRange(alone, 2, steps.Count - 1);
            Assert.DoesNotContain(steps.Skip(alone), step => step.Contains("answer"));
            Assert.Equal(new[] { waiter.RequestId, "behind" }, steps[alone]);
        }
        Assert.Equal(PublicPrefix, waiter.PrefixCacheReusedTokens);
    }

    /// <summary>The one there was no room to clone a prefix for is tried again when a request has ended, once, and before those that came
    /// after it, however little they have to compute. Where there is still no room for it none of them runs: they took the room
    /// it waited for, each time one ended. Once it is aborted they run, though nobody has ended.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task APrefixThatHadNoRoom_IsTriedBeforeWhatCameLater(bool aborted)
    {
        OracleModel model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            BlockSize = 8, NumBlocks = 8192, SoloPrefillChunkSize = 4096, EnablePrefixCaching = true, StopRepetition = false,
        });
        await Run(engine, Conversation(5, PublicPrefix));
        ContinuousBatchScheduler scheduler = await OracleFakes.TakeScheduler(engine);
        SequenceState[] running = Enumerable.Range(0, 4).Select(i => Request("answer-" + i, Text(9 + i, 40), "answer-" + i)).ToArray();
        foreach (SequenceState answer in running) scheduler.Submit(answer);
        while (running.Any(answer => answer.OutputTokens.Count == 0)) Step();

        SequenceState waiter = Conversation(1, PublicPrefix, after: 2000);
        scheduler.Submit(waiter);
        for (int later = 0; later < 30; later++)
        {
            // (Alone at first: nothing is known of the room then, and the shorter ones would go before it.)
            if (later >= 10) scheduler.Submit(Request("later-" + later, Text(40 + later, 20), "later-" + later));
            if (later is 10 or 20) Assert.True(scheduler.Abort(running[later / 10].RequestId));
            if (later % 10 == 0) model.FailNext("clone");
            Assert.DoesNotContain(Step(), work => work.IsPrefill);   // (ten steps: the prompts have their turn among them)
        }
        Assert.True(scheduler.Abort((aborted ? waiter : running[3]).RequestId));
        List<ScheduledSequenceWork> next = Step();
        for (int steps = 0; !next.Exists(work => work.IsPrefill); steps++, next = Step()) Assert.True(steps < 10, "no step computes a prompt");
        Assert.Equal(aborted ? "later-10" : waiter.RequestId, next.First(work => work.IsPrefill).Sequence.RequestId);
        Assert.Equal(aborted ? 0 : PublicPrefix, waiter.PrefixCacheReusedTokens);

        List<ScheduledSequenceWork> Step()
        {
            SchedulerOutput step = scheduler.Schedule();
            Assert.NotEmpty(step.ScheduledWork);
            foreach (ScheduledSequenceWork work in step.ScheduledWork)
            {
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
                if (work.Sequence.NumComputedTokens >= work.Sequence.PrefillTarget) work.Sequence.AppendOutputToken(1);
            }
            scheduler.NoteStepTime(step, 20);
            return step.ScheduledWork;
        }
    }

    /// <summary>
    /// The prompt that goes first, for the little that is left of it behind its cached prefix, finds no room for a clone of that. The
    /// step is the next prompt's: a whole one while no answer runs (an empty one would fail the request that runs), and no longer
    /// than it would have been where the answers wait for it, whether it was to end with the first one or not. The steps after that
    /// carry nothing for the one that waits for room.
    /// </summary>
    [Theory]
    [InlineData(false, 17, 38, 0)]
    [InlineData(true, 300, 4, 0)]       // (the step was to end with it)
    [InlineData(true, 300, 38, 300)]    // (a step more costs too much for that)
    [InlineData(true, 900, 38, 900)]
    [InlineData(true, 2000, 38, 0)]
    public async Task AStepWhoseFirstPromptFindsNoRoom_IsTheNextOnes(bool answering, int afterThePrefix, double fixedPart, int less)
    {
        OracleModel model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            BlockSize = 8, NumBlocks = 8192, SoloPrefillChunkSize = 4096, EnablePrefixCaching = true, StopRepetition = false,
        });
        engine.StepTimeForTests = step => StepTime(step, fixedPart);
        await Run(engine, Conversation(5, PublicPrefix));
        ContinuousBatchScheduler scheduler = await OracleFakes.TakeScheduler(engine);
        SequenceState running = Request("answer", Text(9, 40), "answer"), waiter = Conversation(1, PublicPrefix, after: afterThePrefix);
        if (answering)
        {
            scheduler.Submit(running);
            Step();
        }
        scheduler.Submit(Request("long", Text(8, 60_000), "long"));
        // The first ones find out what a step costs.
        int whole = PromptStep();
        for (int steps = 0, last = 0; answering && whole != last; steps++)
        {
            Assert.True(steps < 14, "the steps keep changing");
            (last, whole) = (whole, PromptStep());
        }
        Assert.Equal(answering ? 1024 : 4096, whole);
        model.FailNext("clone");
        scheduler.Submit(waiter);
        Assert.Equal(whole - less, PromptStep());
        Assert.Equal(whole, PromptStep());
        Assert.Equal((1, 0), (scheduler.WaitingCount, waiter.PrefixCacheReusedTokens));

        // The next step that computes a prompt: the long one's tokens, and nothing else beside them.
        int PromptStep()
        {
            for (int steps = 0; steps < 100; steps++)
            {
                List<ScheduledSequenceWork> works = Step();
                if (!works.Exists(work => work.IsPrefill)) continue;
                ScheduledSequenceWork work = Assert.Single(works);
                Assert.Equal("long", work.Sequence.RequestId);
                return work.NumScheduledTokens;
            }
            throw new Xunit.Sdk.XunitException("no step computes a prompt");
        }

        List<ScheduledSequenceWork> Step()
        {
            SchedulerOutput step = scheduler.Schedule();
            Assert.NotEmpty(step.ScheduledWork);
            foreach (ScheduledSequenceWork work in step.ScheduledWork)
            {
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
                if (work.Sequence.NumComputedTokens >= work.Sequence.PrefillTarget) work.Sequence.AppendOutputToken(1);
            }
            scheduler.NoteStepTime(step, StepTime(step, fixedPart));
            return step.ScheduledWork;
        }
    }

    /// <summary>38 ms and 0.305 a row for a step of prompts, 20 for one of answers.</summary>
    private static double StepTime(SchedulerOutput step) => StepTime(step, fixedPart: 38);

    private static double StepTime(SchedulerOutput step, double fixedPart)
        => step.ScheduledWork.Where(work => work.IsPrefill).Sum(work => work.NumScheduledTokens) is > 0 and int rows ? fixedPart + 0.305 * rows : 20;

    /// <summary>A prompt that the cache holds whole has its first token before the step, so none ends early for it: another one's 1,000
    /// rows (305 ms) stay beside it.</summary>
    [Fact]
    public async Task APromptTheCacheHoldsWhole_EndsNoStepEarly()
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), new SchedulerConfig
        {
            BlockSize = 8, NumBlocks = 8192, SoloPrefillChunkSize = 4096, EnablePrefixCaching = true, StopRepetition = false,
        });
        engine.StepTimeForTests = StepTime;
        await Run(engine, Conversation(5, PublicPrefix));
        await Run(engine, Request("sized", Text(8, 3000), "sized"));
        ContinuousBatchScheduler scheduler = await OracleFakes.TakeScheduler(engine);
        SequenceState again = Conversation(5, PublicPrefix, id: "again"), other = Request("other", Text(9, 1000), "other");
        scheduler.Submit(again);
        scheduler.Submit(other);
        Assert.Equal(new[] { (again, 1), (other, 1000) }, scheduler.Schedule().ScheduledWork.Select(work => (work.Sequence, work.NumScheduledTokens)));
    }

    /// <summary>A model that computes its prompts in canonical chunks gets whole ones. The tokens a step deals to a prompt count on the
    /// cached prefix; where the request then gets none of it (the clone fails), the chunk is a whole one all the same. Measured
    /// against the few it was dealt, it was never admitted, and nor was anything after it.</summary>
    [Fact]
    public async Task ACanonicalChunk_IsWhole_WhereTheCachedPrefixIsRefused()
    {
        OracleModel model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            BlockSize = 8, NumBlocks = 8192, SoloPrefillChunkSize = 4096, EnablePrefixCaching = true, StopRepetition = false,
        });
        await Run(engine, Conversation(5, PublicPrefix));
        ContinuousBatchScheduler scheduler = await OracleFakes.TakeScheduler(engine);
        scheduler.SetCanonicalPrefillChunk(256);
        model.FailNext("clone");
        SequenceState waiter = Conversation(1, PublicPrefix, after: 100);
        scheduler.Submit(waiter);
        scheduler.Submit(Request("other", Text(8, 600), "other"));
        Assert.Equal(new[] { ("kind-1", 256), ("other", 256) },
            scheduler.Schedule().ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens)));
        Assert.Equal(0, waiter.PrefixCacheReusedTokens);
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

    /// <summary>What is being read ahead of a conversation's next request is not read by that as well: it waits for the state, for which the other goes
    /// on with its priority. If nothing has been read yet it goes first itself, and leaves the state for what was to be read ahead.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task WhatIsReadAheadOfARequest_IsReadOnce(bool begun)
    {
        const int before = 1200, asked = 30;
        List<int> conversation = Text(1, before), prompt = conversation.Concat(Text(700, asked)).ToList();
        var ahead = new SequenceState("ahead", conversation.Append(5).ToList(), 1, 8, SamplingConfig.Greedy, cacheScope: "talk", sharedPrefixTokens: PublicPrefix,
            cacheBreakpoints: new[] { PublicPrefix, before }) { KeptPrefixTokens = before, LeastKeptTokens = 1, Priority = 1 };
        var reply = new SequenceState("reply", prompt, 3, 8, SamplingConfig.Greedy, cacheScope: "talk", sharedPrefixTokens: PublicPrefix)
            { KeptPrefixTokens = before, Priority = 2 };
        OracleModel model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Wide(step: 256));
        var steps = new List<string>();
        InferenceRequestHandle? answer = null;
        engine.ScheduledForTests = output =>
        {
            steps.Add(string.Join("+", output.ScheduledWork.Select(work => work.Sequence.RequestId)));
            if (begun && steps.Count == 2) answer = engine.SubmitRequest(reply);
        };
        engine.ComputeGate = new ComputeGate();
        engine.ComputeGate.Close();
        InferenceRequestHandle reading = engine.SubmitRequest(ahead);
        if (!begun) answer = engine.SubmitRequest(reply);
        engine.ComputeGate.Open();
        await reading.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        await answer!.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(begun ? (0, before) : (before, 0), (ahead.PrefixCacheReusedTokens, reply.PrefixCacheReusedTokens));
        Assert.Equal(before + asked, model.ForwardLengths.Where(length => length > 1).Sum());
        Assert.Equal(await Alone(prompt), reply.OutputTokens);
    }

    /// <summary>What the cache holds of it does not count towards the 256 tokens, and nobody waits for a request that starts behind
    /// where it could start itself.</summary>
    [Theory]
    [InlineData(200, false, 2)]
    [InlineData(300, false, 1)]
    [InlineData(300, true, 2)]
    public async Task WhatIsCached_IsNotWaitedFor(int further, bool ofTheSecondAlone, int atOnce)
    {
        // (Steps with room for both prompts whole.)
        using var engine = new InferenceEngine(OracleFakes.R(8), Wide(step: 2048));
        await Run(engine, ofTheSecondAlone
            ? Request("earlier", Text(1, PublicPrefix).Concat(Text(5, 17)).ToList(), "conversation-1", breaks: new[] { PublicPrefix })
            : Conversation(5, PublicPrefix));
        int common = PublicPrefix + further;
        // (Where the second alone starts from the cache it is the longer one, or it would go first, and the first wait for it.)
        SequenceState first = Conversation(0, common, common + 80), second = Conversation(1, common, common + 80, after: ofTheSecondAlone ? 517 : 17);
        Assert.Equal(atOnce, (await FirstStep(engine, first, second)).Count);
        Assert.Equal(ofTheSecondAlone ? 0 : PublicPrefix, first.PrefixCacheReusedTokens);
        Assert.Equal(atOnce == 2 ? PublicPrefix : common - common % SequenceState.RelatedPrefixStep, second.PrefixCacheReusedTokens);
    }

    /// <summary>A prompt whose prefix comes from a file ends in the first step, alone: the others have the rest of that step's tokens
    /// in the next one, beside its answer. One that was to wait for the prefix starts from it, too.</summary>
    [Fact]
    public async Task APrefixFromAFile_EndsItsPromptAtOnce()
    {
        var store = new MultipleCheckpointStore();
        using (var engine = new InferenceEngine(OracleFakes.R(8), Wide()) { PrefixCheckpointStore = store })
        {
            await Run(engine, Conversation(0, PublicPrefix));
            engine.FlushPrefixCheckpointSaves();
        }
        using var restarted = new InferenceEngine(OracleFakes.R(8), Wide()) { PrefixCheckpointStore = store };
        var steps = new List<(string, int)[]>();
        restarted.ScheduledForTests = output =>
        {
            lock (steps) steps.Add(output.ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens)).ToArray());
        };
        var gate = restarted.ComputeGate = new ComputeGate();
        gate.Close();
        SequenceState waiter = Request("long", Text(1, PublicPrefix).Concat(Text(7, 2000)).ToList(), "long", shared: PublicPrefix);
        InferenceRequestHandle[] handles = new[] { Conversation(1, PublicPrefix), waiter, Request("other", Text(8, 2000), "other") }
            .Select(request => restarted.SubmitRequest(request)).ToArray();
        gate.Open();
        foreach (InferenceRequestHandle handle in handles) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        lock (steps)
        {
            Assert.Equal(new[] { ("kind-1", 17) }, steps[0]);
            Assert.Equal(new[] { ("kind-1", 1), ("other", 1024 - 17) }, steps[1]);
        }
        Assert.Equal(PublicPrefix, waiter.PrefixCacheReusedTokens);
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
        SequenceState second = Conversation(1, shared: shared, after: PublicPrefix + 17 - shared);   // as long as the first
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

        // The conversations' prefixes come from their files after a restart, past what the next one was to wait for: it waits no
        // longer than for the step that finds out.
        using var restarted = new InferenceEngine(OracleFakes.R(8), Wide()) { PrefixCheckpointStore = store, ComputeGate = gate };
        var atOnce = new List<int>();
        restarted.ScheduledForTests = output => { lock (atOnce) atOnce.Add(output.ScheduledWork.Count); };
        gate.Close();
        SequenceState[] again =
        {
            Conversation(0, id: "again-0"), Conversation(1, shared: shared, id: "again-1", after: PublicPrefix + 17 - shared), Conversation(2, id: "again-2"),
        };
        InferenceRequestHandle[] next = again.Select(request => restarted.SubmitRequest(request)).ToArray();
        gate.Open();
        foreach (InferenceRequestHandle handle in next) await handle.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(PublicPrefix, again[0].PrefixCacheReusedTokens);
        Assert.Equal(whole ? InCommon : PublicPrefix, again[1].PrefixCacheReusedTokens);
        lock (atOnce) Assert.Equal(new[] { 1, 2, 3 }, atOnce.Take(3));
        Assert.Equal(second.OutputTokens, again[1].OutputTokens);
    }
}
