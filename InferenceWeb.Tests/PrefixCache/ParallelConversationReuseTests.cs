// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using InferenceWeb.Tests.PrefixCache.Fakes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Cli;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests.PrefixCache;

[CollectionDefinition("Retained end-state budget environment", DisableParallelization = true)]
public sealed class RetainedEndStateBudgetEnvironmentCollection { }

/// <summary>
/// Every conversation a server runs in parallel keeps its own state for its next turn. The count of
/// retained conversation states was a fixed 4 (<c>TS_RETAINED_FUSED_CACHE_MAX</c>), so with eight
/// parallel conversations the fifth to finish evicted the first's: in every family that continues from a
/// retained state (GptOss, Gemma 4, Qwen 3.5/3.6/3.8, DeepSeek V4.1, GLM) the four oldest conversations
/// reused nothing on every later turn, 0 of 62 and 0 of 84 tokens against 52 and 74 for the other four.
/// The count now follows the scheduler's concurrency. Each family's oracle is given the memory for every
/// conversation, so only a count could limit reuse here, and every answer is compared with a cold run, so
/// a reuse that is not exact fails as well.
/// </summary>
[Collection("Retained end-state budget environment")]
public sealed class ParallelConversationReuseTests : IDisposable
{
    private const int Turns = 3, MaxNew = 12;
    private const string BudgetVariable = "TS_RETAINED_FUSED_CACHE_MAX";
    private readonly string? _restoreBudget = Environment.GetEnvironmentVariable(BudgetVariable);

    // What these tests pin is the budget when nothing sets it.
    public ParallelConversationReuseTests() => Environment.SetEnvironmentVariable(BudgetVariable, null);

    public void Dispose() => Environment.SetEnvironmentVariable(BudgetVariable, _restoreBudget);

    public static IEnumerable<object[]> Families() => AllFamilies.Select(f => new object[] { f.Name });

    // The DESIGN table, and Nemotron-H on its batched route.
    private static readonly (string Name, Func<OracleModel> Create)[] AllFamilies =
        OracleFakes.All.Append(("R3", () => OracleFakes.R3())).ToArray();

    [Theory]
    [MemberData(nameof(Families))]
    public async Task EightParallelConversations_EachReuseAsMuchAsTwoDo_AndAnswerLikeAColdRun(string family)
    {
        int[][] two = await RunAsync(family, 2);
        int[][] eight = await RunAsync(family, 8);
        for (int turn = 1; turn < Turns; turn++)
        {
            // One conversation may reuse more than the others: the one whose state the primary cache still holds goes first (it
            // has the least left to compute) and continues it to its exact end, where a family of pages reuses whole pages.
            int each = two[turn].Min();
            Assert.True(each > 0, $"{family}: two parallel conversations reused {string.Join("/", two[turn])} tokens on turn {turn}");
            for (int i = 0; i < eight[turn].Length; i++)
                Assert.True(eight[turn][i] >= each,
                    $"{family} turn {turn}: conversation {i} of 8 reused {eight[turn][i]} tokens, each of 2 reused {each}");
        }
    }

    /// <summary>
    /// The conversation whose state the live cache still holds goes first, beside another one, and continues that cache. Where the
    /// two take turns in it (S2 and R2, without a sequence state of their own), it comes back from its blocks at the position it
    /// left; it had kept its claim to a live cache that was gone by then, went back to position 0 and answered wrongly from its
    /// second token on.
    /// </summary>
    [Theory]
    [MemberData(nameof(Families))]
    public async Task AConversationThatContinuesTheLiveCache_BesideAnother_AnswersLikeAColdRun(string family)
    {
        int[][] reused = await RunAsync(family, 2, lastToRunFirst: true);
        for (int turn = 1; turn < Turns; turn++)
            Assert.All(reused[turn], tokens => Assert.True(tokens > 0, $"{family} turn {turn}: reused {string.Join("/", reused[turn])} tokens"));
    }

    /// <summary>
    /// On a Mac a retained conversation's memory is the machine's own (one memory for the GPU and
    /// everything else), and a spare figure measured after a payload was allocated never falls below what
    /// is cached, so nothing evicted: a Qwen3.8-27B MLX server kept sixteen conversations sized for the
    /// whole context, passed 34 GB on a 48 GB Mac and ran 3x slower in swap. The model reports how far the
    /// machine is short (<see cref="IPrefixCacheModel.QueryHostMemoryDeficitBytes"/>) and the prefix cache
    /// evicts that much before admitting a request and after keeping one. The retained states go; a public
    /// prefix may stay, and so does the live primary cache of a family that keeps one resident (it is
    /// allocated either way: evicting it frees nothing), and every answer is still the cold run's.
    /// </summary>
    [Theory]
    [MemberData(nameof(Families))]
    public async Task UnderAMemoryDeficit_TheRetainedConversationsAreEvicted_AndAnswerLikeAColdRun(string family)
    {
        const int conversations = 4;
        var plentyBytes = new long[Turns];
        var shortBytes = new long[Turns];
        int[][] plenty = await RunAsync(family, conversations, afterTurn: (engine, turn) => plentyBytes[turn] = CachedBytes(engine));
        int[][] shortOfMemory = await RunAsync(family, conversations,
            (model, turn) => model.HostMemoryDeficitBytes = turn > 0 ? long.MaxValue / 4 : 0,
            (engine, turn) => shortBytes[turn] = CachedBytes(engine));
        // What a family cannot give back stays (pages in the pool's own blocks, which P2 reuses through; the slot
        // N keeps), and a page family's host slabs go at the next admission; nothing is ever kept or reused more.
        for (int turn = 1; turn < Turns; turn++)
        {
            Assert.True(shortOfMemory[turn].Sum() <= plenty[turn].Sum(),
                $"{family} turn {turn}: reused more short of memory ([{string.Join(", ", shortOfMemory[turn])}]) than with it ([{string.Join(", ", plenty[turn])}])");
            Assert.True(shortBytes[turn] <= plentyBytes[turn],
                $"{family} turn {turn}: cached {shortBytes[turn]} bytes short of memory, {plentyBytes[turn]} with it");
        }
    }

    /// <summary>
    /// What a deficit must not take: the conversation that runs next. An agent on a Mac short of memory (Qwen4-35B-A3B
    /// on a 48 GB M5 Pro, the machine under its reserve all the time) lost each round's state as soon as the round kept
    /// it, so every round reused only the shared system prompt and prefilled the whole conversation again, into memory
    /// of the same size. The most recently used conversation's newest state stays, as at critical pressure: a lone
    /// conversation reuses as much short of memory as with it, and answers like a cold run.
    /// </summary>
    [Theory]
    [MemberData(nameof(Families))]
    public async Task UnderAMemoryDeficit_TheLiveConversationKeepsItsLastTurn(string family)
    {
        int[][] plenty = await RunAsync(family, 1);
        int[][] shortOfMemory = await RunAsync(family, 1, (model, _) => model.HostMemoryDeficitBytes = long.MaxValue / 4);
        for (int turn = 1; turn < Turns; turn++)
        {
            Assert.True(plenty[turn][0] > 0, $"{family} turn {turn}: with memory the conversation reused nothing");
            Assert.True(shortOfMemory[turn][0] == plenty[turn][0],
                $"{family} turn {turn}: reused {shortOfMemory[turn][0]} tokens short of memory, {plenty[turn][0]} with it");
        }
    }

    /// <summary>The case the deficit is for: Qwen 3.5 holders (R). With memory the server keeps every conversation
    /// it is not running; short of it, the finished conversations are given back as they are kept, and what a turn
    /// captured on the way (a prompt-tail checkpoint, which does not pass the trim) goes at the next admission.</summary>
    [Fact]
    public async Task UnderAMemoryDeficit_Qwen35HoldersAreGivenBack()
    {
        const int conversations = 4;
        var plentyBytes = new long[Turns];
        var shortBytes = new long[Turns];
        int[][] plenty = await RunAsync("R", conversations, afterTurn: (engine, turn) => plentyBytes[turn] = CachedBytes(engine));
        int[][] shortOfMemory = await RunAsync("R", conversations,
            (model, turn) => model.HostMemoryDeficitBytes = turn > 0 ? long.MaxValue / 4 : 0,
            (engine, turn) => shortBytes[turn] = CachedBytes(engine));
        for (int turn = 1; turn < Turns; turn++)
        {
            Assert.True(plentyBytes[turn] > 0 && plenty[turn].All(r => r > 0), $"turn {turn}: with memory the conversations were not kept");
            Assert.True(shortBytes[turn] < plentyBytes[turn] / 2,
                $"turn {turn}: {shortBytes[turn]} bytes kept short of memory, {plentyBytes[turn]} with it");
            Assert.True(shortOfMemory[turn].Sum() < plenty[turn].Sum(),
                $"turn {turn}: reused [{string.Join(", ", shortOfMemory[turn])}] short of memory, [{string.Join(", ", plenty[turn])}] with it");
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task IdleScratchReclaimUsesMeasuredDeficitBeforeEvictingHolders(bool enoughScratch)
    {
        const long shortBy = long.MaxValue / 4;
        OracleModel? oracle = null;
        int[][] reuse = await RunAsync("R", 2, (model, turn) =>
        {
            oracle = model;
            if (turn == 0)
            {
                model.ReclaimableIdleScratchBytes = enoughScratch ? shortBy : shortBy / 2;
                return;
            }

            if (turn == 1)
            {
                Assert.Equal(0, model.IdleScratchReclaimAttempts);
                model.HostMemoryDeficitBytes = shortBy;
            }
        });

        Assert.True(oracle!.IdleScratchReclaimAttempts > 0);
        if (enoughScratch)
            Assert.All(reuse[1], tokens => Assert.True(tokens > 0));
        else
            // Still short after the scratch: the other conversation's state goes, and the most recently used one's
            // stays (PrefixTree.MostRecentScopeNewestLeaf), so exactly one conversation continues from its last turn.
            Assert.Equal(1, reuse[1].Count(tokens => tokens > 0));
    }

    /// <summary>
    /// Conversations that take turns, on a machine a little short of memory: the oldest state is the one whose turn comes next.
    /// Four agents at once with Qwen4-35B-A3B on a 48 GB Mac were 4-480 MiB short, and 8 of their 32 later turns had lost what
    /// they continue from and prefilled the conversation again, into memory of the same size. While the shortage is one the
    /// machine can stand (<see cref="IPrefixCacheModel.ToleratedMemoryDeficitBytes"/>), conversations served side by side reuse
    /// as much as with memory.
    /// </summary>
    [Theory]
    [MemberData(nameof(Families))]
    public async Task UnderADeficitTheMachineCanStand_ConversationsSideBySide_KeepTheirTurns(string family)
    {
        const int conversations = 4;
        int[][] plenty = await RunAsync(family, conversations);
        int[][] shortOfMemory = await RunAsync(family, conversations, (model, _) =>
        {
            model.HostMemoryDeficitBytes = 1 << 20;
            model.ToleratedDeficitBytes = 1 << 20;
        });
        for (int turn = 1; turn < Turns; turn++)
            Assert.True(plenty[turn].SequenceEqual(shortOfMemory[turn]),
                $"{family} turn {turn}: reused [{string.Join(", ", shortOfMemory[turn])}] short of memory, [{string.Join(", ", plenty[turn])}] with it");
    }

    /// <summary>What is evicted to admit a request is never what that request continues from, though it is the oldest: two
    /// conversations take turns, and the machine is short of memory when the first one's next turn arrives.</summary>
    [Theory]
    [MemberData(nameof(Families))]
    public async Task WhatARequestContinuesFrom_IsNotEvictedToAdmitIt(string family)
    {
        int[] plenty = await RunInTurnAsync(family, [0, 1, 0]);
        int[] shortOfMemory = await RunInTurnAsync(family, [0, 1, 0],
            beforeRequest: (model, request) => model.HostMemoryDeficitBytes = request == 2 ? long.MaxValue / 4 : 0,
            scheduled: model => model.HostMemoryDeficitBytes = 0);
        Assert.True(plenty[2] > 0, $"{family}: with memory the conversation reused nothing");
        Assert.True(plenty[2] == shortOfMemory[2], $"{family}: reused {shortOfMemory[2]} tokens short of memory, {plenty[2]} with it");
    }

    /// <summary>A new chat does not take a conversation's place: it starts from the system prompt that every conversation shares,
    /// which stays in any case, and the one served last goes on after it as if there had been memory for both.</summary>
    [Theory]
    [MemberData(nameof(Families))]
    public async Task ANewChatFromTheSharedPrompt_ShortOfMemory_LeavesTheLastConversationItsState(string family)
    {
        int[] order = [0, 1, 0];
        int[] plenty = await RunInTurnAsync(family, order, sharedPrefixTokens: SystemPromptTokens);
        int[] shortOfMemory = await RunInTurnAsync(family, order,
            beforeRequest: (model, request) => model.HostMemoryDeficitBytes = request == 1 ? long.MaxValue / 4 : 0,
            scheduled: model => model.HostMemoryDeficitBytes = 0, sharedPrefixTokens: SystemPromptTokens);
        Assert.True(plenty[2] > plenty[1], $"{family}: with memory the conversation reused {plenty[2]} tokens, the new chat {plenty[1]}");
        Assert.True(plenty[1..].SequenceEqual(shortOfMemory[1..]),
            $"{family}: reused {string.Join(" and ", shortOfMemory[1..])} tokens short of memory, {string.Join(" and ", plenty[1..])} with it");
    }

    /// <summary>Conversations served one after the other are not all about to go on: short of memory, the last one keeps its
    /// state and the one before it (an agent waits for its sub-agent's turns), and the older ones go.</summary>
    [Fact]
    public async Task UnderADeficitTheMachineCanStand_OfConversationsOneAfterAnother_TheLastTwoStay()
    {
        int[] order = [0, 1, 2, 3, 3, 2];
        int[] plenty = await RunInTurnAsync("R", order);
        void ShortOfMemory(OracleModel model, int _) => (model.HostMemoryDeficitBytes, model.ToleratedDeficitBytes) = (1 << 20, 1 << 20);
        int[] lastTwo = await RunInTurnAsync("R", order, ShortOfMemory);
        int[] older = await RunInTurnAsync("R", [0, 1, 2, 3, 1], ShortOfMemory);
        Assert.Equal(plenty[4..], lastTwo[4..]);
        Assert.True(older[4] < plenty[4], $"the third last conversation still reused {older[4]} tokens");
    }

    /// <summary>What was kept over a shortage of memory for turns expected within moments goes once none came, but for the most
    /// recently used conversation's.</summary>
    [Fact]
    public async Task WhatIsHeldOverAShortageOfMemory_IsGivenBack_WhenNoTurnComes()
    {
        const int conversations = 4;
        long held = 0, left = 0;
        await RunAsync("R", conversations, (model, _) =>
        {
            model.HostMemoryDeficitBytes = 1 << 20;
            model.ToleratedDeficitBytes = 1 << 20;
        }, (engine, turn) =>
        {
            if (turn != Turns - 1) return;
            PrefixCacheCoordinator cache = engine.RadixCache!;
            Assert.True(cache.HoldsOverShortage);
            held = CachedBytes(engine);
            cache.ReleaseHeldOverShortage();
            left = CachedBytes(engine);
            Assert.False(cache.HoldsOverShortage);
        });
        Assert.InRange(left, 1, held / 2);
    }

    /// <summary>What is held over a shortage of memory is given back while the engine idles, and that this fails costs no request: the
    /// turns after it are answered. The engine's thread had ended with it, and with the thread every later request.</summary>
    [Fact]
    public async Task AFailureToGiveBackWhatIsHeld_LeavesTheEngineServing()
    {
        OracleModel? served = null;
        bool failed = false;
        await RunAsync("R", 4, (model, _) =>
        {
            served = model;
            model.HostMemoryDeficitBytes = 1 << 20;
            model.ToleratedDeficitBytes = 1 << 20;
        }, (engine, turn) =>
        {
            PrefixCacheCoordinator cache = engine.RadixCache!;
            cache.LiveConversationMs = 500;   // (from the end of the next turn on)
            if (turn != Turns - 2) return;
            Assert.True(cache.HoldsOverShortage);
            using var asked = new ManualResetEventSlim();
            served!.BeforeDeficitQuery = () =>
            {
                served.BeforeDeficitQuery = null;
                failed = true;
                asked.Set();
                throw new InvalidOperationException("the machine's memory cannot be read (fixture)");
            };
            Assert.True(asked.Wait(TimeSpan.FromSeconds(20)), "nothing was given back while the engine idled");
        });
        Assert.True(failed);
    }

    private static long CachedBytes(InferenceEngine engine)
    {
        ResourceVector c = engine.RadixCache!.Tree.Cached;
        return c.HostKv + c.StateSnapshot + c.DeviceKv + c.NativeSlot;
    }

    [Fact]
    public void TheBudget_FollowsTheConcurrency_UnlessSetExplicitly()
    {
        Assert.Null(ExecutionOptions.FromEnvironment().RetainedFusedCacheBudget);
        Assert.Equal(16, ExecutionOptions.FromEnvironment().RetainedFusedCacheBudgetFor(16));
        Assert.Equal(ExecutionOptions.MinDefaultRetainedFusedCacheBudget, ExecutionOptions.FromEnvironment().RetainedFusedCacheBudgetFor(1));

        // TensorAgent pins 1 on the phone, and 0 turns retention off: an explicit value is used as given.
        foreach (int pinned in new[] { 0, 1, 64 })
        {
            Environment.SetEnvironmentVariable(BudgetVariable, pinned.ToString());
            Assert.Equal(pinned, ExecutionOptions.FromEnvironment().RetainedFusedCacheBudgetFor(16));
            Assert.Contains($"{BudgetVariable}={pinned}", ExecutionOptions.FromEnvironment().DescribeOverrides(), StringComparison.Ordinal);
        }
        Environment.SetEnvironmentVariable(BudgetVariable, "lots");
        Assert.Equal(16, ExecutionOptions.FromEnvironment().RetainedFusedCacheBudgetFor(16));
    }

    /// <summary>Runs <paramref name="conversations"/> conversations in parallel for <see cref="Turns"/> turns,
    /// each turn admitted in one step, and returns what every turn of every conversation reused. With
    /// <paramref name="lastToRunFirst"/> each turn submits them in the reverse order of the turn before.</summary>
    private static async Task<int[][]> RunAsync(string family, int conversations, Action<OracleModel, int>? beforeTurn = null,
        Action<InferenceEngine, int>? afterTurn = null, bool lastToRunFirst = false)
    {
        using var model = Create(family, conversations);
        var config = new SchedulerConfig
        {
            BlockSize = 16, NumBlocks = 1024, MaxNumRunningSequences = conversations, MaxNumBatchedTokens = 512,
            SoloPrefillChunkSize = 512, EnablePrefixCaching = true,
            StopRepetition = false,
        };
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        var prompts = Enumerable.Range(0, conversations).Select(FirstPrompt).ToArray();
        var reused = new int[Turns][];
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        for (int turn = 0; turn < Turns; turn++)
        {
            beforeTurn?.Invoke(model, turn);
            var requests = prompts.Select((p, i) => new SequenceState($"c{i}t{turn}", p.ToList(), MaxNew, 16,
                SamplingConfig.Greedy, cacheScope: $"conversation{i}")).ToArray();
            var gate = new ComputeGate();
            gate.Close();
            engine.ComputeGate = gate;
            var handles = new InferenceRequestHandle[conversations];
            for (int i = 0; i < conversations; i++)
            {
                int next = lastToRunFirst && turn % 2 == 1 ? conversations - 1 - i : i;
                handles[next] = engine.SubmitRequest(requests[next]);
            }
            gate.Open();
            InferenceCompletion[] done = await Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(timeout.Token);
            reused[turn] = done.Select(d => d.PrefixCacheReusedTokens).ToArray();
            // The last request's state is kept (and a deficit relieved) after its completion is signalled.
            await engine.WhenStepSettledAsync().WaitAsync(timeout.Token);
            afterTurn?.Invoke(engine, turn);
            for (int i = 0; i < conversations; i++)
            {
                Assert.Equal(Cold(family, prompts[i], timeout.Token), requests[i].OutputTokens);
                prompts[i] = prompts[i].Concat(requests[i].OutputTokens).Concat(NextUser(i, turn)).ToList();
            }
        }
        return reused;
    }

    /// <summary>Runs one request after another: request i is the next turn of conversation <paramref name="order"/>[i]. Returns what
    /// each reused; each answers like a cold run.</summary>
    private static async Task<int[]> RunInTurnAsync(string family, int[] order, Action<OracleModel, int>? beforeRequest = null,
        Action<OracleModel>? scheduled = null, int sharedPrefixTokens = 0)
    {
        int conversations = order.Max() + 1;
        using var model = Create(family, conversations);
        var config = new SchedulerConfig
        {
            BlockSize = 16, NumBlocks = 1024, MaxNumRunningSequences = conversations, MaxNumBatchedTokens = 512,
            SoloPrefillChunkSize = 512, EnablePrefixCaching = true, StopRepetition = false,
        };
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        if (scheduled != null) engine.ScheduledForTests = _ => scheduled(model);
        var prompts = Enumerable.Range(0, conversations).Select(FirstPrompt).ToArray();
        var turns = new int[conversations];
        var reused = new int[order.Length];
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        for (int i = 0; i < order.Length; i++)
        {
            int c = order[i];
            beforeRequest?.Invoke(model, i);
            var request = new SequenceState($"c{c}t{turns[c]}", prompts[c].ToList(), MaxNew, 16, SamplingConfig.Greedy,
                cacheScope: $"conversation{c}", sharedPrefixTokens: sharedPrefixTokens);
            InferenceCompletion done = await engine.SubmitRequest(request).Completion.WaitAsync(timeout.Token);
            reused[i] = done.PrefixCacheReusedTokens;
            await engine.WhenStepSettledAsync().WaitAsync(timeout.Token);
            Assert.Equal(Cold(family, prompts[c], timeout.Token), request.OutputTokens);
            prompts[c] = prompts[c].Concat(request.OutputTokens).Concat(NextUser(c, turns[c]++)).ToList();
        }
        return reused;
    }

    private static OracleModel Create(string family, int conversations)
    {
        OracleModel model = AllFamilies.Single(f => f.Name == family).Create();
        if (model.Traits.NativeSlotLimit == 0) return model;
        // Slots for every conversation, running and retained, and the primary.
        var traits = model.Traits with { NativeSlotLimit = 2 * conversations + 1 };
        model.Dispose();
        return new OracleModel(traits);
    }

    /// <summary>The answer a fresh model with no cache gives for <paramref name="prompt"/>.</summary>
    private static List<int> Cold(string family, List<int> prompt, CancellationToken token)
    {
        using var model = AllFamilies.Single(f => f.Name == family).Create();
        var config = new SchedulerConfig { BlockSize = 16, NumBlocks = 64, MaxNumRunningSequences = 1, StopRepetition = false };
        using var session = new CliInferenceSession(model, config, NullLogger.Instance);
        return session.Generate(prompt, MaxNew, SamplingConfig.Greedy, cancellationToken: token,
            enablePrefixCache: false).Tokens;
    }

    private const int SystemPromptTokens = 20;

    // A shared system prompt, then a user message of its own.
    private static List<int> FirstPrompt(int conversation)
        => Enumerable.Range(10, SystemPromptTokens).Concat(Enumerable.Range(0, 20).Select(k => 40 + (conversation * 13 + k * 7) % 190)).ToList();

    private static IEnumerable<int> NextUser(int conversation, int turn)
        => Enumerable.Range(0, 10).Select(k => 40 + (conversation * 17 + turn * 5 + k * 3) % 190);
}
