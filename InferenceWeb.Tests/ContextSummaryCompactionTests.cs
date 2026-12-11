// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Collections.Concurrent;

namespace InferenceWeb.Tests;

/// <summary>
/// Codex-style context compaction by summary (ChatGenerationPipeline.ContextSummary.cs): what is summarised,
/// what stays verbatim, what the summary request looks like, and that a stateless client's next request of
/// the same conversation finds the same summary instead of writing another.
/// </summary>
public sealed class ContextSummaryCompactionTests
{
    private const int ContextLimit = 8_192;
    private const int PromptLimit = 6_144;

    private static int Cost(List<ChatMessage> messages) => messages.Sum(message =>
        (message.Content?.Length ?? 0) + 12
        + (message.ToolCalls?.Sum(call => call.ToString().Length) ?? 0));

    private sealed class FakeWriter
    {
        public readonly ConcurrentQueue<(List<ChatMessage> Messages, List<ToolFunction>? Tools, bool Thinking, int MaxTokens)> Calls = new();
        public Func<List<ChatMessage>, string> Reply { get; set; } = messages => $"SUMMARY_{messages.Count}";

        public Task<string> WriteAsync(List<ChatMessage> messages, List<ToolFunction>? tools, bool thinking,
            int maxTokens, CancellationToken cancellationToken)
        {
            Calls.Enqueue((messages, tools, thinking, maxTokens));
            return Task.FromResult(Reply(messages));
        }
    }

    private static List<ChatMessage> Conversation(int turns, int answerChars = 400)
    {
        var history = new List<ChatMessage>
        {
            new() { Role = "system", Content = "SYSTEM_POLICY_SENTINEL keep the policy." },
        };
        for (int turn = 0; turn < turns; turn++)
        {
            history.Add(new ChatMessage { Role = "user", Content = $"OLD_REQUEST_{turn:D3}" });
            history.Add(new ChatMessage { Role = "assistant", Content = $"OLD_ANSWER_{turn:D3}_" + new string('a', answerChars) });
        }
        return history;
    }

    private static Task<ChatGenerationPipeline.ContextSummaryOutcome> Summarize(
        List<ChatMessage> history, ContextSummaryCache cache, FakeWriter writer,
        int contextLimit = ContextLimit, int promptLimit = PromptLimit, List<ToolFunction>? tools = null) =>
        ChatGenerationPipeline.SummarizeHistoryForContextAsync(
            history, Cost(history), contextLimit, promptLimit, Cost, Cost, tools,
            enableThinking: false, reasonsRegardless: false, cache, writer.WriteAsync, CancellationToken.None);

    [Fact]
    public async Task APromptThatFits_IsLeftAlone()
    {
        var history = Conversation(turns: 3);
        history.Add(new ChatMessage { Role = "user", Content = "LATEST" });
        var writer = new FakeWriter();

        var outcome = await Summarize(history, new ContextSummaryCache(), writer);

        Assert.Null(outcome.History);
        Assert.Empty(writer.Calls);
    }

    [Fact]
    public async Task AnOverflowingConversation_IsSummarisedNotDropped()
    {
        var history = Conversation(turns: 14);
        history.Add(new ChatMessage { Role = "user", Content = "LATEST_TASK_SENTINEL" });
        var writer = new FakeWriter { Reply = _ => "HANDOFF_SUMMARY_SENTINEL" };
        var tools = new List<ToolFunction> { new() { Name = "shell", Description = "run" } };

        var outcome = await Summarize(history, new ContextSummaryCache(), writer, tools: tools);

        Assert.NotNull(outcome.History);
        List<ChatMessage> compacted = outcome.History!;
        Assert.True(Cost(compacted) <= PromptLimit, $"compacted to {Cost(compacted)} > {PromptLimit}");
        // Codex leaves headroom: the next turns do not compact again at once.
        Assert.True(Cost(compacted) <= PromptLimit * ChatGenerationPipeline.SummaryTargetFraction
            + ChatGenerationPipeline.SummaryTokenBudget(ContextLimit), $"compacted to {Cost(compacted)}");
        Assert.Equal("system", compacted[0].Role);
        Assert.Contains("SYSTEM_POLICY_SENTINEL", compacted[0].Content);

        ContextSummaryMessage summary = Assert.Single(compacted.OfType<ContextSummaryMessage>());
        Assert.Equal("user", summary.Role);
        Assert.StartsWith(ContextCompactionText.SummaryPrefix + "\nHANDOFF_SUMMARY_SENTINEL", summary.Content);
        Assert.Equal("LATEST_TASK_SENTINEL", compacted[^1].Content);
        // The oldest answers live only in the summary now; the newest kept ones are verbatim.
        Assert.DoesNotContain(compacted, m => m.Content!.StartsWith("OLD_ANSWER_000", StringComparison.Ordinal));
        Assert.Contains(compacted, m => m.Content!.StartsWith("OLD_ANSWER_013", StringComparison.Ordinal));
        // Codex keeps the user's own earlier words verbatim inside the budget.
        Assert.Contains("OLD_REQUEST_000", summary.Content);

        // One request, written the way Codex writes it: the conversation up to the boundary, with
        // its tools (here: so the prefill reuses the cached prefix), then the prompt as the last user turn.
        var call = Assert.Single(writer.Calls);
        Assert.Same(tools, call.Tools);
        Assert.Same(history[0], call.Messages[0]);
        Assert.Equal("user", call.Messages[^1].Role);
        Assert.EndsWith(ContextCompactionText.CompactionPrompt, call.Messages[^1].Content);
        Assert.Contains(call.Messages, m => m.Content!.StartsWith("OLD_ANSWER_000", StringComparison.Ordinal));
    }

    [Fact]
    public async Task TheNextRequestOfTheConversation_ReusesTheSummaryAndRendersTheSamePrefix()
    {
        var cache = new ContextSummaryCache();
        var writer = new FakeWriter();
        var history = Conversation(turns: 14);
        history.Add(new ChatMessage { Role = "user", Content = "TASK_1" });
        var first = await Summarize(history, cache, writer);

        // A stateless client sends the whole original history again, plus the reply and a new request.
        var next = new List<ChatMessage>(history.Select(Clone))
        {
            new() { Role = "assistant", Content = "ANSWER_1 " + new string('b', 300) },
            new() { Role = "user", Content = "TASK_2" },
        };
        var second = await Summarize(next, cache, writer);

        Assert.Single(writer.Calls);
        Assert.False(second.Written);
        Assert.Equal(first.Boundary, second.Boundary);
        for (int i = 0; i < first.History!.Count - 1; i++)
        {
            Assert.Equal(first.History[i].Role, second.History![i].Role);
            Assert.Equal(first.History[i].Content, second.History[i].Content);
        }
    }

    [Fact]
    public async Task ALaterOverflow_SummarisesTheEarlierSummaryWithWhatFollowed()
    {
        var cache = new ContextSummaryCache();
        var writer = new FakeWriter();
        int written = 0;
        writer.Reply = _ => $"SUMMARY_GENERATION_{++written}";
        var history = Conversation(turns: 14);
        history.Add(new ChatMessage { Role = "user", Content = "TASK_A" });
        await Summarize(history, cache, writer);

        // The conversation goes on, one request per turn, reusing the summary until it overflows again.
        ChatGenerationPipeline.ContextSummaryOutcome outcome = default;
        int turnsUntilRewrite = 0;
        for (int turn = 0; turn < 30 && writer.Calls.Count < 2; turn++)
        {
            history.Add(new ChatMessage { Role = "assistant", Content = $"LATER_ANSWER_{turn}_" + new string('c', 400) });
            history.Add(new ChatMessage { Role = "user", Content = $"LATER_REQUEST_{turn}" });
            outcome = await Summarize(history, cache, writer);
            Assert.NotNull(outcome.History);
            Assert.True(Cost(outcome.History!) <= PromptLimit);
            turnsUntilRewrite++;
        }

        Assert.Equal(2, writer.Calls.Count);
        // Headroom: several turns passed on the first summary before a second was needed.
        Assert.True(turnsUntilRewrite >= 3, $"rewrote after {turnsUntilRewrite} turns");
        var second = writer.Calls.ToArray()[1];
        ContextSummaryMessage carried = Assert.Single(second.Messages.OfType<ContextSummaryMessage>());
        Assert.Contains("SUMMARY_GENERATION_1", carried.Content);
        Assert.Contains("SUMMARY_GENERATION_2", Assert.Single(outcome.History!.OfType<ContextSummaryMessage>()).Content);
        Assert.DoesNotContain("SUMMARY_GENERATION_1", Assert.Single(outcome.History!.OfType<ContextSummaryMessage>()).Content);
        Assert.True(Cost(outcome.History!) <= PromptLimit);
    }

    [Fact]
    public async Task ALongToolLoop_KeepsTheRequestAndTheNewestRound_AndSummarisesOlderRounds()
    {
        var history = new List<ChatMessage>
        {
            new() { Role = "system", Content = "SYSTEM" },
            new() { Role = "user", Content = "BUILD_THE_REPORT_TASK" },
        };
        for (int round = 0; round < 12; round++)
        {
            history.Add(new ChatMessage
            {
                Role = "assistant",
                Content = $"ROUND_{round:D2}",
                ToolCalls = new List<ToolCall> { new() { Name = "shell", Arguments = new() { ["command"] = $"step {round}" } } },
            });
            history.Add(new ChatMessage { Role = "tool", Content = $"RESULT_{round:D2}_" + new string('r', 500) });
        }
        var writer = new FakeWriter();

        var outcome = await Summarize(history, new ContextSummaryCache(), writer);

        List<ChatMessage> compacted = outcome.History!;
        Assert.True(Cost(compacted) <= PromptLimit);
        // system, summary, acknowledgement (the request is a user turn), the request, then rounds.
        Assert.Equal("system", compacted[0].Role);
        Assert.IsType<ContextSummaryMessage>(compacted[1]);
        Assert.IsType<ContextSummaryAcknowledgement>(compacted[2]);
        Assert.Equal("assistant", compacted[2].Role);
        Assert.Equal("BUILD_THE_REPORT_TASK", compacted[3].Content);
        Assert.Equal("assistant", compacted[4].Role);
        Assert.Equal("ROUND_11", compacted[^2].Content);
        Assert.StartsWith("RESULT_11_", compacted[^1].Content, StringComparison.Ordinal);
        Assert.DoesNotContain(compacted, m => m.Content == "ROUND_00");
        // The request's newest round ended in a tool result: the summary request ends with the prompt.
        Assert.Equal(ContextCompactionText.CompactionPrompt, Assert.Single(writer.Calls).Messages[^1].Content);
    }

    [Theory]
    [InlineData(40, true)]      // a short policy: the drop step keeps the summary, so it is written
    [InlineData(7_000, false)]  // a policy of most of the window: it would be removed again, so it is not
    public async Task ASummaryTheDropStepWouldRemove_IsNotWritten(int policyChars, bool written)
    {
        var history = Conversation(turns: 14);
        history[0] = new ChatMessage { Role = "system", Content = "POLICY " + new string('p', policyChars) };
        history.Add(new ChatMessage { Role = "user", Content = "LATEST" });
        var writer = new FakeWriter();
        const int requested = 2_048;
        int promptLimit = ContextLimit - ChatGenerationPipeline.HistoryCompactionReserve(requested, ContextLimit);

        var outcome = await ChatGenerationPipeline.SummarizeHistoryForContextAsync(
            history, Cost(history), ContextLimit, promptLimit, Cost, Cost, null,
            enableThinking: false, reasonsRegardless: false, new ContextSummaryCache(), writer.WriteAsync, CancellationToken.None,
            candidate => ChatGenerationPipeline.DropCompactionKeepsSummary(candidate, ContextLimit, requested, Cost));

        Assert.Equal(written, outcome.History != null);
        Assert.Equal(written ? 1 : 0, writer.Calls.Count);
    }

    [Theory]
    [InlineData(40, 4 * PromptLimit / 8)]   // Codex's budget when the instructions leave room for it
    [InlineData(4_000, 2 * (PromptLimit - 4_000 - 7 - 12 - 12 - 819))]   // half the room they leave
    [InlineData(6_000, 0)]                  // none when they leave none
    public void RetainedWords_GetHalfTheRoomTheInstructionsLeave(int policyChars, int expected)
    {
        var history = Conversation(turns: 2);
        history[0] = new ChatMessage { Role = "system", Content = "POLICY " + new string('p', policyChars) };
        history.Add(new ChatMessage { Role = "user", Content = "LATEST" });
        var layout = ChatGenerationPipeline.AnalyzeForSummary(history)!;

        int retained = ChatGenerationPipeline.RetainedCharsFor(history, layout, PromptLimit,
            ChatGenerationPipeline.SummaryTokenBudget(ContextLimit), Cost);

        Assert.Equal(expected, retained);
    }

    [Fact]
    public async Task AnotherConversationWithOtherInstructions_DoesNotReuseTheSummary()
    {
        var cache = new ContextSummaryCache();
        var writer = new FakeWriter { Reply = _ => "ALICE_SUMMARY" };
        var alice = Conversation(turns: 14);
        alice[0] = new ChatMessage { Role = "system", Content = "The user is Alice, account 123." };
        alice.Add(new ChatMessage { Role = "user", Content = "LATEST" });
        await Summarize(alice, cache, writer);

        var bob = Conversation(turns: 14);
        bob[0] = new ChatMessage { Role = "system", Content = "The user is Bob." };
        bob.Add(new ChatMessage { Role = "user", Content = "LATEST" });
        writer.Reply = _ => "BOB_SUMMARY";
        var outcome = await Summarize(bob, cache, writer);

        Assert.Equal(2, writer.Calls.Count);
        Assert.DoesNotContain(outcome.History!, m => m.Content!.Contains("ALICE_SUMMARY", StringComparison.Ordinal));
        Assert.Contains(outcome.History!, m => m.Content!.Contains("BOB_SUMMARY", StringComparison.Ordinal));
    }

    [Fact]
    public async Task AWaiterWhoseWriterWasCancelled_WritesTheSummaryItself()
    {
        var cache = new ContextSummaryCache();
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var first = new CancellationTokenSource();
        Task<string> leaving = cache.GetOrWriteAsync("k", async () =>
        {
            started.SetResult();
            await Task.Delay(Timeout.Infinite, first.Token);
            return "never";
        }, first.Token);
        await started.Task;
        int ownWrites = 0;
        Task<string> staying = cache.GetOrWriteAsync("k", () =>
        {
            ownWrites++;
            return Task.FromResult("SECOND");
        }, CancellationToken.None);

        first.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => leaving);
        Assert.Equal("SECOND", await staying);
        Assert.Equal(1, ownWrites);
    }

    [Fact]
    public async Task AWaiterThatLeaves_DoesNotCancelTheWriteItWaitedOn()
    {
        var cache = new ContextSummaryCache();
        var release = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        Task<string> writing = cache.GetOrWriteAsync("k", () => release.Task, CancellationToken.None);
        using var waiter = new CancellationTokenSource();
        Task<string> leaving = cache.GetOrWriteAsync("k", () => Task.FromResult("unused"), waiter.Token);

        waiter.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => leaving);
        release.SetResult("WRITTEN");

        Assert.Equal("WRITTEN", await writing);
        Assert.True(cache.TryGetCompleted("k", out string kept));
        Assert.Equal("WRITTEN", kept);
    }

    [Fact]
    public async Task AWindowWithNoRoomToFold_FailsInsteadOfSpinning()
    {
        // A small window and a family that reasons first: a carried summary near its whole budget leaves
        // the transcript no room. The fold must give up (the caller then drops, with a warning) rather
        // than shorten one message forever.
        const int window = 2_048;
        var history = Conversation(turns: 30, answerChars: 2_000);
        history.Add(new ChatMessage { Role = "user", Content = "LATEST" });
        var writer = new FakeWriter { Reply = _ => new string('s', 1_300) };
        int promptLimit = window - ChatGenerationPipeline.HistoryCompactionReserve(256, window);

        Task<ChatGenerationPipeline.ContextSummaryOutcome> run = Task.Run(() =>
            ChatGenerationPipeline.SummarizeHistoryForContextAsync(
                history, Cost(history), window, promptLimit, Cost, Cost, null,
                enableThinking: false, reasonsRegardless: true, new ContextSummaryCache(), writer.WriteAsync,
                CancellationToken.None));

        Task finished = await Task.WhenAny(run, Task.Delay(TimeSpan.FromSeconds(30)));
        Assert.Same(run, finished);
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => run);
        Assert.Contains("no room to fold", error.Message);
    }

    [Fact]
    public void ApplySummary_AlternatesRoles()
    {
        var history = new List<ChatMessage>
        {
            new() { Role = "system", Content = "S" },
            new() { Role = "user", Content = "U1" },
            new() { Role = "assistant", Content = "A1" },
            new() { Role = "user", Content = "U2" },
            new() { Role = "assistant", Content = "A2", ToolCalls = new List<ToolCall> { new() { Name = "t" } } },
            new() { Role = "tool", Content = "R2" },
            new() { Role = "assistant", Content = "A3", ToolCalls = new List<ToolCall> { new() { Name = "t" } } },
            new() { Role = "tool", Content = "R3" },
        };
        var layout = ChatGenerationPipeline.AnalyzeForSummary(history)!;
        Assert.Equal(new[] { 2, 3, 4, 6 }, layout.Boundaries);
        Assert.Equal(6, layout.ProtectedStart);

        // A cut at a user turn: summary, acknowledgement, then that turn.
        var atUser = ChatGenerationPipeline.ApplySummary(history, layout, 3, "X", 1000).History;
        Assert.Equal(new[] { "system", "user", "assistant", "user", "assistant", "tool", "assistant", "tool" },
            atUser.Select(m => m.Role));
        // A cut inside a turn: that turn's request is shown again before its kept rounds.
        var inTurn = ChatGenerationPipeline.ApplySummary(history, layout, 6, "X", 1000);
        Assert.Equal(new[] { "system", "user", "assistant", "user", "assistant", "tool" },
            inTurn.History.Select(m => m.Role));
        Assert.Equal("U2", inTurn.History[3].Content);
        Assert.Equal(4, inTurn.TailOffset);
        // U1 is retained verbatim inside the summary; U2 (re-shown) is not repeated there.
        Assert.Contains("<user_message>\nU1\n</user_message>", inTurn.History[1].Content);
        Assert.DoesNotContain("U2", inTurn.History[1].Content);
        // A cut at an assistant turn with no request before it: no acknowledgement.
        var noUser = new List<ChatMessage>
        {
            new() { Role = "system", Content = "S" },
            new() { Role = "assistant", Content = "A0" },
            new() { Role = "assistant", Content = "A1" },
            new() { Role = "tool", Content = "R1" },
        };
        var noUserLayout = ChatGenerationPipeline.AnalyzeForSummary(noUser)!;
        var applied = ChatGenerationPipeline.ApplySummary(noUser, noUserLayout, 2, "X", 1000).History;
        Assert.Equal(new[] { "system", "user", "assistant", "tool" }, applied.Select(m => m.Role));
    }

    [Fact]
    public async Task ConcurrentRequests_WriteOneSummary()
    {
        var cache = new ContextSummaryCache();
        var release = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        int calls = 0;
        Task<string> Write(List<ChatMessage> m, List<ToolFunction>? t, bool th, int max, CancellationToken ct)
        {
            Interlocked.Increment(ref calls);
            return release.Task;
        }
        var history = Conversation(turns: 14);
        history.Add(new ChatMessage { Role = "user", Content = "TASK" });
        Task<ChatGenerationPipeline.ContextSummaryOutcome> Run() => ChatGenerationPipeline.SummarizeHistoryForContextAsync(
            history, Cost(history), ContextLimit, PromptLimit, Cost, Cost, null, false, false, cache, Write, CancellationToken.None);

        var first = Run();
        var second = Run();
        release.SetResult("ONE_SUMMARY");
        var outcomes = await Task.WhenAll(first, second);

        Assert.Equal(1, calls);
        Assert.All(outcomes, o => Assert.Contains("ONE_SUMMARY", o.History!.OfType<ContextSummaryMessage>().Single().Content));
    }

    [Fact]
    public async Task AFailedSummary_IsForgotten_SoTheNextRequestTriesAgain()
    {
        var cache = new ContextSummaryCache();
        var history = Conversation(turns: 14);
        history.Add(new ChatMessage { Role = "user", Content = "TASK" });
        var failing = new FakeWriter { Reply = _ => throw new InvalidOperationException("engine went away") };
        await Assert.ThrowsAsync<InvalidOperationException>(() => Summarize(history, cache, failing));
        Assert.Equal(0, cache.Count);

        var writer = new FakeWriter();
        var outcome = await Summarize(history, cache, writer);
        Assert.NotNull(outcome.History);
        Assert.Single(writer.Calls);
    }

    [Fact]
    public async Task ARequestTooLongForTheWindow_IsSummarisedFromATranscript_ChunkByChunk()
    {
        // A history whose summary request alone exceeds the window (a client's first request with a
        // long history): the transcript is folded chunk by chunk, each carrying the summary so far.
        var history = Conversation(turns: 40, answerChars: 2_000);
        history.Add(new ChatMessage { Role = "user", Content = "TASK" });
        var writer = new FakeWriter();
        int folds = 0;
        writer.Reply = messages => $"FOLD_{++folds}";

        var outcome = await Summarize(history, new ContextSummaryCache(), writer);

        var calls = writer.Calls.ToArray();
        Assert.True(calls.Length >= 2, $"{calls.Length} folds");
        Assert.All(calls, call =>
        {
            ChatMessage only = Assert.Single(call.Messages);
            Assert.Contains("<transcript>", only.Content);
            Assert.EndsWith(ContextCompactionText.CompactionPrompt, only.Content);
            Assert.Null(call.Tools);
            Assert.True(Cost(call.Messages) <= ContextLimit, $"fold of {Cost(call.Messages)}");
        });
        Assert.Contains("<summary>\nFOLD_1\n</summary>", calls[1].Messages[0].Content);
        Assert.Contains($"FOLD_{calls.Length}", outcome.History!.OfType<ContextSummaryMessage>().Single().Content);
    }

    [Fact]
    public async Task MediaInTheCoveredPart_IsSummarisedFromATranscriptWithNotes()
    {
        var history = Conversation(turns: 14);
        history[1].ImagePaths = new List<string> { "/tmp/photo.png" };
        history.Add(new ChatMessage { Role = "user", Content = "TASK" });
        var writer = new FakeWriter();

        await Summarize(history, new ContextSummaryCache(), writer);

        Assert.All(writer.Calls, call => Assert.Contains("<transcript>", Assert.Single(call.Messages).Content));
        Assert.Contains(writer.Calls, call => call.Messages[0].Content!.Contains("[1 image(s) attached]"));
    }

    [Fact]
    public async Task AModelThatWritesNothing_FailsTheSummary()
    {
        var history = Conversation(turns: 14);
        history.Add(new ChatMessage { Role = "user", Content = "TASK" });
        var writer = new FakeWriter { Reply = _ => "   " };

        await Assert.ThrowsAsync<InvalidOperationException>(() => Summarize(history, new ContextSummaryCache(), writer));
    }

    [Fact]
    public void PrefixKeys_NameEqualPrefixesEqually_AndForgiveEchoWhitespace()
    {
        var a = Conversation(turns: 3);
        var b = a.Select(Clone).ToList();
        b[2].Content = b[2].Content!.Replace("\n", "\r\n") + "  \n";
        b[5].Content = "CHANGED";

        string[] ka = ContextHistoryKeys.PrefixKeys(a, 1);
        string[] kb = ContextHistoryKeys.PrefixKeys(b, 1);

        Assert.Equal(a.Count, ka.Length);
        Assert.Equal(ka[1..5], kb[1..5]);
        Assert.NotEqual(ka[5], kb[5]);
        Assert.NotEqual(ka[6], kb[6]);
    }

    [Fact]
    public void TruncateMiddle_KeepsHeadAndTail_WithCodexMarker()
    {
        string text = "HEAD" + new string('x', 1_000) + "TAIL";
        string cut = ContextCompactionText.TruncateMiddle(text, 100);
        Assert.StartsWith("HEAD", cut, StringComparison.Ordinal);
        Assert.EndsWith("TAIL", cut, StringComparison.Ordinal);
        Assert.Contains("…908 chars truncated…", cut);
        Assert.Equal("short", ContextCompactionText.TruncateMiddle("short", 100));
    }

    [Theory]
    [InlineData(null, null, ContextCompactionMode.Summarize)]
    [InlineData("drop", null, ContextCompactionMode.Drop)]
    [InlineData(null, "DROP", ContextCompactionMode.Drop)]
    [InlineData("summarize", "drop", ContextCompactionMode.Summarize)]
    public void Options_FlagWinsOverVariable(string? flag, string? env, ContextCompactionMode expected) =>
        Assert.Equal(expected, ContextCompactionOptions.Resolve(flag, env).Mode);

    [Theory]
    [InlineData("truncate", null, ContextCompactionOptions.Flag)]
    [InlineData(null, "off", ContextCompactionOptions.EnvVar)]
    public void Options_RefuseUnknownValues(string? flag, string? env, string named)
    {
        var error = Assert.Throws<ArgumentException>(() => ContextCompactionOptions.Resolve(flag, env));
        Assert.Contains(named, error.Message);
    }

    [Fact]
    public void Cache_EvictsTheLeastRecentlyUsedFinishedSummary()
    {
        var cache = new ContextSummaryCache(capacity: 2);
        cache.GetOrWriteAsync("a", () => Task.FromResult("A")).GetAwaiter().GetResult();
        cache.GetOrWriteAsync("b", () => Task.FromResult("B")).GetAwaiter().GetResult();
        Assert.True(cache.TryGetCompleted("a", out _));
        cache.GetOrWriteAsync("c", () => Task.FromResult("C")).GetAwaiter().GetResult();

        Assert.True(cache.TryGetCompleted("a", out _));
        Assert.False(cache.TryGetCompleted("b", out _));
        Assert.True(cache.TryGetCompleted("c", out _));
    }

    private static ChatMessage Clone(ChatMessage m) => new()
    {
        Role = m.Role,
        Content = m.Content,
        ToolCalls = m.ToolCalls,
        ToolCallId = m.ToolCallId,
    };
}
