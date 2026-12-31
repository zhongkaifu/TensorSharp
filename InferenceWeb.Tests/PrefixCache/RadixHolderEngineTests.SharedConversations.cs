using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using InferenceWeb.Tests.PrefixCache.Fakes;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit;

namespace InferenceWeb.Tests.PrefixCache;

/// <summary>Conversations that share their states (<see cref="IsolationMode.Shared"/>): a document one of them has read is not computed
/// again when another asks about it.</summary>
public partial class RadixHolderEngineTests
{
    private const int DocumentTokens = 2600;

    // The last multiple of 32 in the document: where the next question about it starts.
    private const int BehindTheDocument = 2592;

    private static SchedulerConfig Sharing(IsolationMode mode = IsolationMode.Shared, int? kept = null, int running = 16, int solo = 1024, int step = 1024) => new()
    {
        BlockSize = 8, NumBlocks = 8192, MaxNumRunningSequences = running, MaxNumBatchedTokens = step,
        MaxPrefillChunkSize = 64, SoloPrefillChunkSize = solo, EnablePrefixCaching = true, StopRepetition = false,
        ExecutionOptions = new ExecutionOptions { PrefixCacheIsolation = mode, RetainedFusedCacheBudget = kept },
    };

    /// <summary>A conversation that asks <paramref name="question"/> tokens about a document, and says so (<paramref name="hint"/>) or
    /// does not.</summary>
    private static SequenceState About(int who, int question = 9, int? hint = null, int document = 1, IReadOnlyList<int>? breaks = null,
        IReadOnlyList<PromptMediaSpan>? media = null, string? scope = null, int tokens = DocumentTokens) =>
        new($"about-{who}", Text(document, tokens).Append(1 + who).Concat(Text(500 + who, question - 1)).ToList(), 3, 8, SamplingConfig.Greedy,
            cacheScope: scope ?? "conversation-" + who, cacheBreakpoints: breaks, mediaSpans: media) { QuestionTokens = hint };

    private static async Task<List<int>> Alone(IReadOnlyList<int> prompt)
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Wide(false));
        SequenceState alone = Request("alone", prompt.ToList());
        await Run(engine, alone);
        return alone.OutputTokens;
    }

    /// <summary>The first who asks leaves a state behind the document, where its question begins or, where nobody told, 256 tokens before
    /// the prompt's end; everyone after it starts there. The question itself may be longer than that: then the second leaves the state
    /// where its prompt parts from the first one's. A conversation that keeps to itself finds nothing.</summary>
    [Theory]
    [InlineData(9, 9, BehindTheDocument, BehindTheDocument)]
    [InlineData(300, 300, BehindTheDocument, BehindTheDocument)]
    [InlineData(9, null, 2336, 2336)]
    [InlineData(300, null, 0, BehindTheDocument)]
    [InlineData(9, 0, 0, BehindTheDocument)]      // (the prompt does not end with a question, as far as the caller knows)
    public async Task ADocumentAnotherConversationRead_IsNotComputedAgain(int question, int? hint, int second, int third)
    {
        foreach (IsolationMode mode in new[] { IsolationMode.Shared, IsolationMode.Lineage })
        {
            using var engine = new InferenceEngine(OracleFakes.R(8), Sharing(mode));
            var reused = new List<int>();
            for (int who = 0; who < 3; who++)
            {
                SequenceState request = About(who, question, hint);
                reused.Add((await Run(engine, request)).PrefixCacheReusedTokens);
                Assert.Equal(await Alone(request.PromptTokens), request.OutputTokens);
            }
            Assert.Equal(mode == IsolationMode.Shared ? new[] { 0, second, third } : new[] { 0, 0, 0 }, reused);
        }
    }

    /// <summary>The state behind a document takes a step of its own, once: the later ones have nothing left to keep there. Nor does one
    /// come of a short text, nor where the cache keeps no more than what one conversation leaves (a phone), nor of a request with a cache
    /// policy of its own, nor where nobody else may read it.</summary>
    [Theory]
    [InlineData(DocumentTokens, IsolationMode.Shared, null, false, new[] { 1024, 1024, 544, 17 })]
    [InlineData(2050, IsolationMode.Shared, null, false, new[] { 1024, 1024, 11 })]
    [InlineData(DocumentTokens, IsolationMode.Shared, 3, false, new[] { 1024, 1024, 561 })]
    [InlineData(DocumentTokens, IsolationMode.Shared, 4, false, new[] { 1024, 1024, 544, 17 })]
    [InlineData(DocumentTokens, IsolationMode.Shared, null, true, new[] { 1024, 1024, 561 })]
    [InlineData(DocumentTokens, IsolationMode.Lineage, null, false, new[] { 1024, 1024, 561 })]
    public async Task TheStateBehindADocument_TakesOneStep(int document, IsolationMode mode, int? kept, bool policy, int[] steps)
    {
        OracleModel model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Sharing(mode, kept));
        await Run(engine, About(0, hint: 9, tokens: document, breaks: policy ? Array.Empty<int>() : null));
        Assert.Equal(steps, model.ForwardLengths.TakeWhile(length => length > 1));
        if (steps.Length < 4) return;
        model.ForwardLengths.Clear();
        await Run(engine, About(1, question: 30, hint: 30, tokens: document));
        Assert.Equal(new[] { DocumentTokens + 30 - BehindTheDocument }, model.ForwardLengths.TakeWhile(length => length > 1));
    }

    /// <summary>A request with a cache policy of its own reads none of the others' states and leaves none: those of LoRA adapters are
    /// such.</summary>
    [Fact]
    public async Task ARequestWithItsOwnCachePolicy_NeitherReadsNorLeavesAnything()
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing());
        await Run(engine, About(0, hint: 9, breaks: Array.Empty<int>()));
        Assert.Equal(0, (await Run(engine, About(1, hint: 9))).PrefixCacheReusedTokens);
        Assert.Equal(0, (await Run(engine, About(2, hint: 9, breaks: Array.Empty<int>()))).PrefixCacheReusedTokens);
        Assert.Equal(BehindTheDocument, (await Run(engine, About(3, hint: 9))).PrefixCacheReusedTokens);
    }

    /// <summary>One with cache breakpoints leaves states there and nowhere else, which the others read like any, and it reads theirs as far
    /// as its last one.</summary>
    [Fact]
    public async Task ARequestWithCacheBreakpoints_ReadsUpToThemAndLeavesItsStatesThere()
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing());
        await Run(engine, About(0, hint: 9, breaks: new[] { 500 }));
        Assert.Equal(500, (await Run(engine, About(1, hint: 9))).PrefixCacheReusedTokens);
        Assert.Equal(500, (await Run(engine, About(2, hint: 9, breaks: new[] { 500 }))).PrefixCacheReusedTokens);
        Assert.Equal(BehindTheDocument, (await Run(engine, About(3, hint: 9, breaks: new[] { 500, DocumentTokens }))).PrefixCacheReusedTokens);
        Assert.Equal(DocumentTokens, (await Run(engine, About(4, hint: 9))).PrefixCacheReusedTokens);
    }

    /// <summary>A model that keeps neither states nor pages (DeepSeek V4.1 with its drafter) has its live cache alone. That goes on for the
    /// conversation it belongs to where others wait, too, whether conversations share or not: one scope for all of them had made each
    /// waiting request a reason not to take it.</summary>
    [Theory]
    [InlineData(IsolationMode.Lineage)]
    [InlineData(IsolationMode.Shared)]
    public async Task ALiveCache_GoesOnWhileOtherConversationsWait(IsolationMode mode)
    {
        using OracleModel model = Family("NLive");
        using var engine = new InferenceEngine(model, Sharing(mode));
        SequenceState first = About(0);
        await Run(engine, first);
        List<int> next = first.PromptTokens.Concat(first.OutputTokens).Concat(Text(900, 20)).ToList();
        var second = new SequenceState("second", next, 3, 8, SamplingConfig.Greedy, cacheScope: first.CacheScope);
        await FirstStep(engine, second, About(1, document: 2), About(2, document: 3));
        Assert.InRange(second.PrefixCacheReusedTokens, first.PromptTokens.Count, next.Count);
        Assert.Equal(await Alone(next), second.OutputTokens);
    }

    /// <summary>Several who ask about one document at once: the first computes it and the others wait for that, whether it was going to
    /// leave a state there or not.</summary>
    [Theory]
    [InlineData(9)]
    [InlineData(null)]
    public async Task QuestionsAtOnceAboutOneDocument_ComputeItOnce(int? hint)
    {
        var model = new CountingRecurrentOracle();
        using var engine = new InferenceEngine(model, Sharing());
        SequenceState[] requests = Enumerable.Range(0, 5).Select(who => About(who, 9 + who, hint is null ? null : 9 + who)).ToArray();
        List<ScheduledSequenceWork> first = await FirstStep(engine, requests);
        Assert.Equal((requests[0], 1024), (Assert.Single(first).Sequence, first[0].NumScheduledTokens));
        Assert.Equal(new[] { 0, BehindTheDocument, BehindTheDocument, BehindTheDocument, BehindTheDocument }, requests.Select(r => r.PrefixCacheReusedTokens));
        var one = new CountingRecurrentOracle();
        using (var engineOfOne = new InferenceEngine(one, Sharing())) await Run(engineOfOne, About(0, 9, 9));
        int reply = one.ForwardedTokens - DocumentTokens - 9;
        Assert.Equal(requests.Sum(r => r.PromptTokens.Count) - 4 * BehindTheDocument + 5 * reply, model.ForwardedTokens);
        foreach (SequenceState request in requests) Assert.Equal(await Alone(request.PromptTokens), request.OutputTokens);
    }

    /// <summary>Two of one conversation (an agent that sent two of its kind off at one point) wait for each other in every mode. Those of
    /// different ones do where they share, and are computed side by side where they do not.</summary>
    [Theory]
    [InlineData(IsolationMode.Lineage, true, 1)]
    [InlineData(IsolationMode.Lineage, false, 2)]
    [InlineData(IsolationMode.Shared, true, 1)]
    [InlineData(IsolationMode.Shared, false, 1)]
    public async Task TwoAtOnce_WaitForWhatTheyMayRead(IsolationMode mode, bool oneConversation, int first)
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing(mode, solo: 4096, step: 8192));   // (room for both in a step)
        SequenceState a = About(0, scope: oneConversation ? "agent" : null), b = About(1, 11, scope: oneConversation ? "agent" : null);
        Assert.Equal(first, (await FirstStep(engine, a, b)).Count);
        Assert.Equal((0, first == 1 ? BehindTheDocument : 0), (a.PrefixCacheReusedTokens, b.PrefixCacheReusedTokens));
        Assert.Equal(await Alone(b.PromptTokens), b.OutputTokens);
    }

    /// <summary>A conversation whose last message is edited leaves what it computed before at one place each time. The second version
    /// computes the text before it once more and leaves a state there, for the third.</summary>
    [Fact]
    public async Task AnEditedMessage_StartsWhereTheLastEditDid()
    {
        OracleModel model = OracleFakes.R(8);
        using var engine = new InferenceEngine(model, Sharing(IsolationMode.Lineage));
        var reused = new List<int>();
        for (int version = 0; version < 4; version++)
        {
            SequenceState request = About(version, 40, scope: "chat", tokens: 1500);
            reused.Add((await Run(engine, request)).PrefixCacheReusedTokens);
            Assert.Equal(await Alone(request.PromptTokens), request.OutputTokens);
        }
        Assert.Equal(new[] { 0, 0, 1472, 1472 }, reused);
    }

    /// <summary>The state behind the document stays while its conversation goes on for many turns with room for four states in all, and
    /// after more conversations than that have asked one question each.</summary>
    [Fact]
    public async Task TheStateBehindADocument_StaysAsLongAsItIsRead()
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing(kept: 4));
        List<int> talk = About(0).PromptTokens.ToList();
        for (int turn = 0; turn < 8; turn++)
        {
            var next = new SequenceState("talk-" + turn, talk.ToList(), 3, 8, SamplingConfig.Greedy, cacheScope: "talk") { QuestionTokens = turn == 0 ? 9 : 0 };
            Assert.Equal(turn > 0, (await Run(engine, next)).PrefixCacheReusedTokens > DocumentTokens);
            talk = talk.Concat(next.OutputTokens).Concat(Text(900 + turn, 30)).ToList();
        }
        for (int who = 1; who < 12; who++)
            Assert.Equal((who, BehindTheDocument), (who, (await Run(engine, About(who, hint: 9))).PrefixCacheReusedTokens));
    }

    /// <summary>A document finds room where as many conversations as the cache keeps states for were served just before, and takes none of
    /// theirs: the question after the first starts behind it, and the conversations go on as they do where nobody read a document. The
    /// state is made for prompts nobody has sent yet, so it went before every one that a conversation goes on from, and each question
    /// computed the document again (Mistral 5 on an A40, after 16 short chats at once: 1.8 s instead of 0.2 s at 7.4K tokens, 20 s at 65K).</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(8)]
    [InlineData(4)]
    public async Task ADocument_FindsRoomBesideTheConversationsServedBefore(int? kept)
    {
        const int asked = 2;
        int conversations = kept ?? 16;
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing(kept: kept));
        SequenceState Talk(int i) => Request("else-" + i, Text(100 + i, 60), "else-" + i);
        SequenceState[] talks = [.. Enumerable.Range(0, conversations).Select(Talk)];
        foreach (SequenceState talk in talks) await Run(engine, talk);
        for (int who = 0; who < asked; who++)
            Assert.Equal((who, who == 0 ? 0 : BehindTheDocument), (who, (await Run(engine, About(who, hint: 9))).PrefixCacheReusedTokens));
        // (The two who asked are conversations, too: they take the places of the two served longest ago.)
        for (int i = conversations - 1; i >= asked; i--)
        {
            var next = new SequenceState("next-" + i, [.. talks[i].PromptTokens, .. talks[i].OutputTokens, .. Text(300 + i, 20)], 3, 8, SamplingConfig.Greedy,
                cacheScope: talks[i].CacheScope);
            Assert.InRange((await Run(engine, next)).PrefixCacheReusedTokens, talks[i].PromptTokens.Count, next.PromptTokens.Count);
        }
    }

    /// <summary>A machine a little short of memory keeps the document people ask about, with what the last conversations go on from. One
    /// that is far short keeps neither.</summary>
    [Theory]
    [InlineData(1L << 20, BehindTheDocument)]
    [InlineData(long.MaxValue / 4, 0)]
    public async Task ShortOfMemory_TheDocumentStaysWhileTheMachineCanStandIt(long deficit, int reused)
    {
        OracleModel model = OracleFakes.R(8);
        (model.HostMemoryDeficitBytes, model.ToleratedDeficitBytes) = (deficit, 1 << 20);
        using var engine = new InferenceEngine(model, Sharing());
        await Run(engine, About(0, hint: 9));
        SequenceState second = About(1, hint: 9), third = About(2, hint: 9);
        Assert.Equal(reused, (await Run(engine, second)).PrefixCacheReusedTokens);
        // (Something else in between, twice: the document's conversations are not among the last two any more.)
        await Run(engine, Request("else-1", Text(7, 60), "else-1"));
        await Run(engine, Request("else-2", Text(8, 60), "else-2"));
        Assert.Equal(reused, (await Run(engine, third)).PrefixCacheReusedTokens);
        Assert.Equal(await Alone(third.PromptTokens), third.OutputTokens);
    }

    /// <summary>The requests of a live conversation go on from several lines, all of them as soon as its user has spoken. A machine short of memory
    /// keeps them all, where of other conversations it keeps the last.</summary>
    [Theory]
    [InlineData(false, 1 << 20, 1)]
    [InlineData(true, 1 << 20, 3)]
    [InlineData(true, 0, 3)]
    public async Task ShortOfMemory_ALiveConversationGoesOnFromEachOfItsLines(bool live, long tolerated, int kept)
    {
        var model = new OracleModel(OracleFakes.R().Traits with { LiveStates = 3 }, 8) { HostMemoryDeficitBytes = long.MaxValue / 4, ToleratedDeficitBytes = tolerated };
        using var engine = new InferenceEngine(model, Sharing(IsolationMode.Lineage));
        SequenceState Line(string id, List<int> prompt, string? scope) => new(id, prompt, 3, 8, SamplingConfig.Greedy, cacheScope: scope) { IsLive = live };
        var lines = new List<SequenceState>();
        for (int i = 0; i < 3; i++)
        {
            lines.Add(Line("first-" + i, Text(i, 60), "line-" + i));
            await Run(engine, lines[i]);
        }
        int wentOn = 0;
        foreach (SequenceState line in lines.AsEnumerable().Reverse())
        {
            SequenceState next = Line("next-" + line.RequestId, [.. line.PromptTokens, .. line.OutputTokens, .. Text(50, 20)], line.CacheScope);
            if ((await Run(engine, next)).PrefixCacheReusedTokens >= 60) wentOn++;
        }
        Assert.Equal(kept, wentOn);
    }

    /// <summary>A user who speaks into a reply has heard a part of it. The next request goes on from what the reply went on from, which the count of a chat's
    /// states leaves alone as well as the reply's end.</summary>
    [Theory]
    [InlineData(1, 1200)]
    [InlineData(0, 400)]
    public async Task AReplyThatTheUserSpokeInto_LeavesTheStateBeforeIt(int live, int reused)
    {
        using var engine = new InferenceEngine(new OracleModel(OracleFakes.R().Traits with { LiveStates = live }, 8), Sharing(IsolationMode.Lineage, kept: 1));
        List<int> said = Text(1, 1200), question = Text(2, 30);
        SequenceState Turn(string id, List<int> prompt, int kept, int answer = 8) =>
            new(id, prompt, answer, 8, SamplingConfig.Greedy, cacheScope: "talk", sharedPrefixTokens: 400, cacheBreakpoints: new[] { 400, kept })
            { IsLive = true, KeptPrefixTokens = kept, LeastKeptTokens = 1 };
        await Run(engine, Turn("reads-ahead", [.. said, 5], 1200, answer: 1));
        SequenceState reply = Turn("reply", [.. said, .. question], 1200);
        Assert.Equal(1200, (await Run(engine, reply)).PrefixCacheReusedTokens);
        // (Another chat takes the place of the reply in the model's own cache, which no count touches.)
        await Run(engine, Request("else", Text(7, 60), "else"));
        Assert.Equal(live == 1 ? 2 : 1, engine.RadixCache!.Tree.ScopedEndStateCount);
        List<int> heard = [.. reply.PromptTokens, .. reply.OutputTokens.Take(3)];
        SequenceState next = Turn("next", [.. heard, .. Text(3, 40)], heard.Count);
        Assert.Equal(reused, (await Run(engine, next)).PrefixCacheReusedTokens);
        // And the one after it goes on from that.
        List<int> goesOn = [.. next.PromptTokens, .. next.OutputTokens];
        Assert.InRange((await Run(engine, Turn("after", [.. goesOn, .. Text(4, 40)], goesOn.Count))).PrefixCacheReusedTokens, heard.Count, goesOn.Count);
    }

    /// <summary>A picture in the text belongs to it: the same one serves, another in its place does not, and a state is not kept inside
    /// one. A family that starts nowhere past a picture shares the text before it.</summary>
    [Theory]
    [InlineData(true, BehindTheDocument)]
    [InlineData(false, 100)]
    public async Task APictureInTheText_IsPartOfWhatIsShared(bool pastPictures, int again)
    {
        static PromptMediaSpan[] Picture(char id, int start = 100, int end = 140) => new[] { new PromptMediaSpan(start, end, new string(id, 64)) };
        using var engine = new InferenceEngine(new OracleModel(OracleFakes.R().Traits with { ReuseAcrossMediaSpan = pastPictures }, 8), Sharing());
        await Run(engine, About(0, hint: 9, media: Picture('1')));
        Assert.Equal(again, (await Run(engine, About(1, hint: 9, media: Picture('1')))).PrefixCacheReusedTokens);
        Assert.InRange((await Run(engine, About(2, hint: 9, media: Picture('2')))).PrefixCacheReusedTokens, 0, 100);
        PrefixCacheCoordinator cache = engine.RadixCache!;
        Assert.Equal(pastPictures ? BehindTheDocument : 0, cache.QuestionCheckpointBoundary(About(3, hint: 9, document: 2, media: Picture('3'))));
        Assert.Equal(0, cache.QuestionCheckpointBoundary(About(4, hint: 9, document: 2, media: Picture('4', 2580, 2598))));
    }

    /// <summary>A state behind the document is kept where the one at the prompt's end cannot be taken back there: a recurrence's never, a
    /// sliding window's as far as its ring has rows to spare.</summary>
    [Theory]
    [InlineData("P", 9, 0)]
    [InlineData("S", 9, BehindTheDocument)]
    [InlineData("R", 9, BehindTheDocument)]
    [InlineData("Ring", 9, 0)]
    [InlineData("Ring", 90, BehindTheDocument)]
    public void TheStateBehindADocument_IsKeptWhereTheLastOneCannotGoBack(string family, int question, int boundary)
    {
        using OracleModel model = family == "Ring"
            ? new OracleModel(OracleFakes.S().Traits with { Truncation = TruncationKind.WithinRingSlack, TruncationParameter = 64 }, 8) : Family(family);
        using var engine = new InferenceEngine(model, Sharing());
        Assert.Equal(boundary, engine.RadixCache!.QuestionCheckpointBoundary(About(0, question, question)));
    }

    /// <summary>The last tokens of a text may be others with another question behind them: the state is kept before them.</summary>
    [Theory]
    [InlineData(BehindTheDocument + 3, BehindTheDocument - 32)]
    [InlineData(BehindTheDocument + 4, BehindTheDocument)]
    public void TheStateBehindADocument_LeavesOutWhatMayJoinTheQuestion(int document, int boundary)
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing());
        Assert.Equal(boundary, engine.RadixCache!.QuestionCheckpointBoundary(About(0, hint: 9, tokens: document)));
    }

    /// <summary>The model is told which states are for others, so that they outlast their conversation's own: also where one finds room
    /// only after an older conversation's went.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TheModelIsTold_WhichStatesAreForOthers(bool secondAttempt)
    {
        var model = new ToldOracle();
        using var engine = new InferenceEngine(model, Sharing());
        await Run(engine, Request("else", Text(7, 60), "else"));
        model.ForOthers.Clear();
        if (secondAttempt) model.FailNext("capture");
        await Run(engine, About(0, hint: 9));
        Assert.Equal(secondAttempt ? new[] { true, true, false } : new[] { true, false }, model.ForOthers);
        Assert.Equal(BehindTheDocument, (await Run(engine, About(1, hint: 9))).PrefixCacheReusedTokens);
    }

    private sealed class ToldOracle() : OracleModel(OracleFakes.R().Traits, 8), IPrefixCacheModel
    {
        public List<bool> ForOthers { get; } = new();

        bool IPrefixCacheModel.TryCaptureCheckpoint(string requestId, string payloadKey, bool mayShareRows, out PayloadFootprint footprint, bool servesOthers)
        {
            ForOthers.Add(servesOthers);
            return TryCaptureCopy(requestId, payloadKey, out footprint);
        }
    }

    /// <summary>A lookup forgets the state the one before it wanted: a request that waited while the same prompt was answered starts from
    /// that one's end and has nothing left to keep on the way.</summary>
    [Fact]
    public async Task ALaterLookup_ForgetsWhereTheEarlierOneKeptAState()
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing());
        await Run(engine, About(0, question: 300));
        SequenceState waiting = About(1, question: 300);
        PrefixCacheCoordinator cache = engine.RadixCache!;
        cache.EnsureRequest(waiting);
        cache.ComputeReusablePrefix(waiting);
        Assert.Equal(BehindTheDocument, waiting.BranchBoundary);
        await Run(engine, About(1, question: 300));
        Assert.InRange(cache.ComputeReusablePrefix(waiting), waiting.PromptTokens.Count - 1, waiting.PromptTokens.Count);
        Assert.Equal(0, waiting.BranchBoundary);
    }

    /// <summary>A branch of an agent waits for what the first one keeps of its public prefix as far as its own goes (it may read no more
    /// of it), and where conversations share for all they have in common.</summary>
    [Theory]
    [InlineData(IsolationMode.Lineage, 320)]
    [InlineData(IsolationMode.Shared, 896)]
    public void AShorterPublicPrefix_LimitsWhatIsAwaited(IsolationMode mode, int awaited)
    {
        using var engine = new InferenceEngine(OracleFakes.R(8), Sharing(mode));
        SequenceState first = Request("first", Text(1, 1500), "agent", shared: 1000);
        SequenceState second = Request("second", Text(1, 900).Append(first.PromptTokens[900] + 1).Concat(Text(2, 300)).ToList(), "agent", shared: 320);
        PrefixCacheCoordinator cache = engine.RadixCache!;
        cache.EnsureRequest(first);
        cache.EnsureRequest(second);
        Assert.Equal(awaited, cache.PendingSharedPrefix(second, first, _ => 0, _ => 0));
    }

    /// <summary>Pages lie on one path for everyone: a conversation that reads further in a text starts from the first one's and adds its
    /// own, and the third finds all of them. On a path of its own the second one's had the beginning missing.</summary>
    [Theory]
    [InlineData("P2", 1296, BehindTheDocument - 16)]
    [InlineData("S2", 1272, BehindTheDocument - 16)]
    [InlineData("R2", 1024, 2048)]
    public async Task PagesOfATextThatGrows_LieOnOnePath(string family, int second, int third)
    {
        using OracleModel model = Family(family);
        using var engine = new InferenceEngine(model, Sharing());
        await Run(engine, About(0, tokens: 1300));
        foreach (var (who, least, most) in new[] { (1, second, 1300), (2, third, DocumentTokens) })
        {
            SequenceState request = About(who);
            Assert.InRange((await Run(engine, request)).PrefixCacheReusedTokens, least, most);
            Assert.Equal(await Alone(request.PromptTokens), request.OutputTokens);
        }
    }

    /// <summary>Every family shares what it has: states, pages, or both. (A recurrence's pages serve from where a step ended.) One whose
    /// states cannot be copied shares nothing.</summary>
    [Theory]
    [InlineData("P", BehindTheDocument - 16)]
    [InlineData("P2", BehindTheDocument - 16)]
    [InlineData("S", BehindTheDocument)]
    [InlineData("S2", BehindTheDocument - 16)]
    [InlineData("R", BehindTheDocument)]
    [InlineData("R2", 2048)]
    [InlineData("R3", 0)]
    [InlineData("N", 0)]
    public async Task EveryFamilyThatCan_StartsBehindTheDocument(string family, int least)
    {
        foreach (IsolationMode mode in new[] { IsolationMode.Shared, IsolationMode.Lineage })
        {
            using OracleModel model = Family(family);
            using var engine = new InferenceEngine(model, Sharing(mode));
            var reused = new List<int>();
            for (int who = 0; who < 3; who++)
            {
                SequenceState request = About(who, hint: 9);
                reused.Add((await Run(engine, request)).PrefixCacheReusedTokens);
                Assert.Equal(await Alone(request.PromptTokens), request.OutputTokens);
            }
            bool shares = mode == IsolationMode.Shared && least > 0;
            Assert.True(reused[0] == 0 && reused.Skip(1).All(tokens => shares ? tokens >= least && tokens <= DocumentTokens : tokens == 0),
                $"{family} {mode}: {string.Join(" ", reused)}");
        }
    }

    private static OracleModel Family(string name) => name switch
    {
        "P" => OracleFakes.P(8), "P2" => OracleFakes.P2(8), "S" => OracleFakes.S(8), "S2" => OracleFakes.S2(8), "R" => OracleFakes.R(8),
        "R2" => OracleFakes.R2(8), "R3" => OracleFakes.R3(8), "NLive" => OracleFakes.NLive(8),
        "N" => new OracleModel(OracleFakes.N().Traits with { NativeSlotLimit = 12 }, 8),
        _ => throw new ArgumentException(name),
    };

    /// <summary>Random conversations about a few texts, one after another and at once, that go on, start again, edit their last message or
    /// send it again, on a machine short of memory now and then: each answers as it does alone, whatever it starts from. New ones find
    /// something of the others' where they share (and the family's states can be copied, or it has pages), and nothing past the public
    /// prefix where they do not.</summary>
    [Theory]
    [InlineData("P")]
    [InlineData("P2")]
    [InlineData("S")]
    [InlineData("S2")]
    [InlineData("R")]
    [InlineData("R2")]
    [InlineData("R3")]
    [InlineData("N")]
    [InlineData("NLive")]
    public async Task RandomConversationsThatShare_AnswerAsAlone(string family)
    {
        const int PublicTokens = 24, Seeds = 3, Rounds = 14;
        var answers = new Dictionary<string, List<int>>();
        foreach (IsolationMode mode in new[] { IsolationMode.Shared, IsolationMode.Lineage })
        {
            int found = 0;
            for (int seed = 0; seed < Seeds; seed++)
            {
                var random = new Random(seed);
                List<int> system = Text(77, PublicTokens), book = Text(1, 2400);
                List<int>[] texts = { book, book.Take(900).Concat(Text(2, 300)).ToList(), Text(3, 330), Text(4, 40) };
                using OracleModel model = Family(family);
                using var engine = new InferenceEngine(model, Sharing(mode, random.Next(3) switch { 0 => 4, 1 => 1, _ => null }, running: 4));
                var talks = new List<(string Scope, List<int> Prompt, List<int> Reply)>();
                for (int round = 0; round < Rounds; round++)
                {
                    (model.HostMemoryDeficitBytes, model.ToleratedDeficitBytes) = (random.Next(6) switch { 0 => 1 << 20, 1 => long.MaxValue / 4, _ => 0 }, 1 << 20);
                    var requests = new List<(SequenceState Request, bool New)>();
                    for (int i = random.Next(1, 5); i > 0; i--)
                    {
                        string id = $"{seed}-{round}-{i}";
                        List<int> own = Text(1000 * seed + 10 * round + i, random.Next(2, 60));
                        int what = talks.Count == 0 ? 0 : random.Next(10);
                        (string scope, List<int> prompt, _) = what == 0 ? default : talks[random.Next(talks.Count)];
                        bool fresh = what < 4;
                        if (fresh) (scope, prompt) = ("talk-" + id, system.Concat(texts[random.Next(texts.Length)]).Concat(own).ToList());
                        else if (what < 8) prompt = prompt.Concat(talks.Last(talk => talk.Scope == scope).Reply).Concat(own).ToList();
                        else if (what < 9) prompt = prompt.Take(prompt.Count - random.Next(1, 20)).Concat(own).ToList();
                        if (prompt.Count > 3500 || requests.Exists(r => r.Request.CacheScope == scope)) continue;
                        requests.Add((new SequenceState(id, prompt, random.Next(1, 9), 8, SamplingConfig.Greedy, cacheScope: scope, sharedPrefixTokens: PublicTokens,
                            cacheBreakpoints: random.Next(12) == 0 ? Array.Empty<int>() : null)
                        {
                            QuestionTokens = random.Next(3) switch { 0 => null, 1 => own.Count, _ => 0 },
                        }, fresh));
                    }
                    await FirstStep(engine, requests.Select(r => r.Request).ToArray());
                    await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(10));
                    foreach ((SequenceState request, bool fresh) in requests)
                    {
                        string key = string.Join(",", request.PromptTokens);
                        if (!answers.TryGetValue(key, out List<int>? alone) || alone.Count < request.OutputTokens.Count)
                            answers[key] = alone = await AnswerOf(request.PromptTokens);
                        Assert.True(alone.Take(request.OutputTokens.Count).SequenceEqual(request.OutputTokens),
                            $"{family} {mode} {request.RequestId}: started at {request.PrefixCacheReusedTokens} of {request.PromptTokens.Count}");
                        if (fresh && request.PrefixCacheReusedTokens > PublicTokens) found++;
                        talks.RemoveAll(talk => talk.Scope == request.CacheScope);
                        talks.Add((request.CacheScope!, request.PromptTokens.ToList(), request.OutputTokens.ToList()));
                    }
                }
            }
            if (mode == IsolationMode.Lineage) Assert.Equal(0, found);
            else if (family is not ("N" or "NLive" or "R3")) Assert.True(found > 0, $"{family}: no conversation found another's");
        }

        static async Task<List<int>> AnswerOf(IReadOnlyList<int> prompt)
        {
            using var engine = new InferenceEngine(OracleFakes.R(8), Wide(false));
            var alone = new SequenceState("alone", prompt.ToList(), 8, 8, SamplingConfig.Greedy);
            await Run(engine, alone);
            return alone.OutputTokens;
        }
    }
}
