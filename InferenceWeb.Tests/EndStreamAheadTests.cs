// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A plain decode token is streamed when the unified step draws it, before the step forwards it, and one that ends its request
// ends the request's reply then (InferenceEngine.StreamAhead, InferenceRequestHandle.StreamCompletion): the client gets every
// token and the end of the reply a step sooner, and the forward still runs, so the state the request leaves holds every token
// (a later turn adopts it); Completion still comes when the engine has finished with the request.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

public sealed class EndStreamAheadTests : IDisposable
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(60);
    private readonly string _dir = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "ts-end-ahead-" + Guid.NewGuid().ToString("N"));

    public EndStreamAheadTests() => System.IO.Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { System.IO.Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    private static SchedulerConfig Configuration(bool prefixCache) => new()
    {
        BlockSize = 8, NumBlocks = 256, MaxNumBatchedTokens = 64, MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 16, SoloPrefillChunkSize = 64, EnablePrefixCaching = prefixCache, StopRepetition = false,
    };

    private static SequenceState Request(string id, int prompt, int maxNew)
        => new(id, Enumerable.Range(1, prompt).ToList(), maxNew, 8, SamplingConfig.Greedy, cacheScope: "conversation");

    /// <summary>When the step that forwards a request's last token begins its forward, the request's reply has already
    /// ended (StreamCompletion) with every token streamed, and the handle is not yet finished;
    /// the forward still runs, and Completion follows it: the state then holds every token, the scheduler has let the
    /// request go, and the handle is finished once, with the reply's own result and the stream a request without the early
    /// end gives.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheLastTokensForwardRunsAfterTheReplyEnded(bool prefixCache)
    {
        const int prompt = 24, maxNew = 8;
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache));
        SequenceState seq = Request("x", prompt, maxNew);
        InferenceRequestHandle? handle = null;
        engine.SubmissionPublishedForTests = h => Volatile.Write(ref handle, h);
        bool? replyEndedBeforeLastForward = null, finishedBeforeLastForward = null;
        int streamedBeforeLastForward = -1;
        model.BeforeForward = ids =>
        {
            // The forward of the last token: every output token committed.
            if (ids.Contains("x") && seq.OutputTokens.Count == maxNew && replyEndedBeforeLastForward == null)
            {
                InferenceRequestHandle h = Volatile.Read(ref handle)!;
                replyEndedBeforeLastForward = h.StreamCompletion.IsCompleted;
                finishedBeforeLastForward = h.Completion.IsCompleted;
                streamedBeforeLastForward = h.PublishedTokens;
            }
        };
        InferenceRequestHandle submitted = engine.SubmitRequest(seq);
        engine.SubmissionPublishedForTests = null;
        InferenceCompletion reply = await submitted.StreamCompletion.WaitAsync(Timeout);
        InferenceCompletion completion = await submitted.Completion.WaitAsync(Timeout);

        Assert.True(replyEndedBeforeLastForward, "the reply ended only after the last token's forward");
        Assert.False(finishedBeforeLastForward, "the handle was finished before the engine had finished with the request");
        Assert.Equal(maxNew, streamedBeforeLastForward);
        Assert.Equal(maxNew, submitted.PublishedTokens);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, reply.Status);
        Assert.Equal("max_tokens", reply.FinishReason);
        Assert.Equal(maxNew, reply.OutputTokenCount);
        Assert.Equal(reply.Status, completion.Status);
        Assert.Equal(reply.FinishReason, completion.FinishReason);
        Assert.Equal(reply.OutputTokenCount, completion.OutputTokenCount);
        Assert.Equal(1, submitted.TerminalCalls);
        // Completion still means the engine is done: the forward ran (the state holds the prompt and every output token)
        // and the scheduler let the request go.
        Assert.Equal(prompt + maxNew, seq.NumComputedTokens);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, seq.Status);
        Assert.Equal(0, engine.RunningCount);

        // The same request without the early end streams the same tokens.
        var reference = new UnifiedOnlyOracle();
        using var plainEngine = new InferenceEngine(reference, Configuration(prefixCache));
        var tokens = new List<int>();
        await foreach (int t in submitted.Tokens.ReadAllAsync()) tokens.Add(t);
        Assert.Equal(await Stream(plainEngine, Request("x", prompt, maxNew), endAhead: false), tokens);
    }

    /// <summary>When a step begins the forward of a token, the token is streamed, once, and the stream is the one of an engine that streams
    /// each with its step's results.</summary>
    [Fact]
    public async Task EveryTokenIsStreamedBeforeItsForward()
    {
        const int prompt = 24, maxNew = 8;
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        SequenceState seq = Request("x", prompt, maxNew);
        InferenceRequestHandle? handle = null;
        engine.SubmissionPublishedForTests = h => Volatile.Write(ref handle, h);
        var streamed = new List<(int Drawn, int Streamed)>();
        model.BeforeForward = ids =>
        {
            if (seq.OutputTokens.Count > 0) streamed.Add((seq.OutputTokens.Count, Volatile.Read(ref handle)!.PublishedTokens));
        };
        InferenceRequestHandle submitted = engine.SubmitRequest(seq);
        await submitted.Completion.WaitAsync(Timeout);
        Assert.Equal(Enumerable.Range(1, maxNew).Select(n => (n, n)), streamed);
        var tokens = new List<int>();
        await foreach (int t in submitted.Tokens.ReadAllAsync()) tokens.Add(t);
        using var plainEngine = new InferenceEngine(new UnifiedOnlyOracle(), Configuration(prefixCache: false));
        Assert.Equal(await Stream(plainEngine, Request("x", prompt, maxNew), endAhead: false), tokens);
    }

    /// <summary>The token that spent the reasoning's budget for good (three transitions to the answer that the model ignored) says so as soon as it
    /// is streamed: whoever reads it ends the reply there, not a token later.</summary>
    [Fact]
    public async Task TheTokenThatSpentTheReasoningsBudgetSaysSoWhenItIsStreamed()
    {
        const int maxNew = 12, spent = 2 + 2 * MessageThinkingTokenBudget.MaxTransitions;
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        SamplingConfig config = SamplingConfig.Greedy;
        config.MessageThinkingBudget = new MessageThinkingTokenBudget(2, model.Tokenizer, "muse-glimmer", "<|start|>assistant to=self<|message|>", new[] { 5, 6 });
        var seq = new SequenceState("x", Enumerable.Range(1, 24).ToList(), maxNew, 8, config);
        var streamed = new List<(int Drawn, bool Spent)>();
        model.BeforeForward = _ =>
        {
            int drawn = seq.OutputTokens.Count;
            if (drawn > 0) streamed.Add((drawn, seq.MessageThinkingBudgetExhaustedAt(drawn)));
        };
        await engine.SubmitRequest(seq).Completion.WaitAsync(Timeout);
        Assert.Equal(new[] { 5, 6, 5, 6, 5, 6 }, seq.OutputTokens.Skip(2).Take(6));
        Assert.Equal(Enumerable.Range(1, maxNew).Select(n => (n, n >= spent)), streamed);
    }

    /// <summary>Requests of one ID, one after another, each submitted once the previous one's Completion arrived (the reply
    /// ended a step before it), and requests that end on their first token: every reply ends, the ID serves again, and each
    /// stream is the one a fresh engine gives.</summary>
    [Fact]
    public async Task OneIdServesRequestAfterRequestWithTheRepliesEndingAhead()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        var reference = new UnifiedOnlyOracle();
        using var plainEngine = new InferenceEngine(reference, Configuration(prefixCache: false));
        for (int round = 0; round < 20; round++)
        {
            int maxNew = 1 + round % 4;
            InferenceRequestHandle first = engine.SubmitRequest(Request("x", 20 + round, maxNew));
            InferenceCompletion reply = await first.StreamCompletion.WaitAsync(Timeout);
            InferenceCompletion completion = await first.Completion.WaitAsync(Timeout);
            InferenceRequestHandle again = engine.SubmitRequest(Request("x", 30 + round, 5));
            var tokens = new List<int>();
            await foreach (int t in again.Tokens.ReadAllAsync()) tokens.Add(t);
            await again.Completion.WaitAsync(Timeout);
            Assert.Equal(maxNew, reply.OutputTokenCount);
            Assert.Equal(maxNew, completion.OutputTokenCount);
            Assert.Equal(1, first.TerminalCalls);
            Assert.Equal(1, again.TerminalCalls);
            Assert.Equal(await Stream(plainEngine, Request("y" + round, 30 + round, 5), endAhead: false), tokens);
        }
        await engine.WhenStepSettledAsync().WaitAsync(Timeout);
        Assert.Empty(model.LiveSlots);
        Assert.Equal(0, engine.RunningCount);
        Assert.Equal(0, engine.WaitingCount);
    }

    /// <summary>The ending token's forward finds no device memory: the reply has ended, and the token is forwarded at a
    /// later step, as any decode row that found no memory is, before the request finishes. The streams are those of a run
    /// without the shortage, and each request's state holds every token.</summary>
    [Fact]
    public async Task AnEndingTokenWhoseForwardFindsNoMemoryRunsItAtALaterStep()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string target = Qwen4ExpSyntheticModelBuilder.Write(System.IO.Path.Combine(_dir, "q4e.gguf"), indexerTopK: 64, qsa: true);
        int[][] prompts =
        {
            Enumerable.Range(0, 24).Select(i => 40 + i % 6).ToArray(),
            Enumerable.Range(0, 19).Select(i => 50 + (i * 5) % 9).ToArray(),
        };
        const int maxNew = 6;
        async Task<(int[][] Streams, int[] Computed, int Injected, bool EndedFirst)> Serve(bool fail)
        {
            using var model = new Qwen4ExpRuntimeModel(target, BackendType.Cpu);
            var seqs = prompts.Select((p, i) => new SequenceState($"req{i}", p, maxNew, 16, SamplingConfig.Greedy)).ToArray();
            int injected = 0;
            bool endedFirst = true;
            var published = new System.Collections.Concurrent.ConcurrentDictionary<string, InferenceRequestHandle>();
            // The first four forwards that carry request 1's ending token fail, whole and in pieces; its reply has ended by then.
            if (fail)
                model.ForwardAllocationFailureForTests = (ids, counts) =>
                {
                    int at = Array.IndexOf(ids.ToArray(), "req1");
                    if (at < 0 || counts[at] != 1 || seqs[1].OutputTokens.Count != maxNew || injected >= 4) return false;
                    InferenceRequestHandle h = published["req1"];
                    endedFirst &= h.StreamCompletion.IsCompleted && !h.Completion.IsCompleted;
                    injected++;
                    return true;
                };
            var cfg = new SchedulerConfig
            {
                MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 64, BlockSize = 16,
                EnablePrefixCaching = false, StopRepetition = false,
            };
            using var engine = new InferenceEngine(model, cfg, Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance);
            engine.SubmissionPublishedForTests = h => published[h.RequestId] = h;
            // Both requests are admitted at one step, so they end at one step and request 0's rows run beside request 1's failed
            // ending forward (the step is deferred, not failed). Submitted one after another, request 0 could take a step alone
            // first, finish a step ahead, and leave request 1's ending forward alone in a step of every running request, which fails.
            var gate = new ComputeGate();
            gate.Close();
            engine.ComputeGate = gate;
            var handles = seqs.Select(s => engine.SubmitRequest(s)).ToList();
            gate.Open();
            int[][] streams = await Task.WhenAll(handles.Select(async h =>
            {
                var tokens = new List<int>();
                await foreach (int t in h.Tokens.ReadAllAsync()) tokens.Add(t);
                await h.Completion;
                return tokens.ToArray();
            })).WaitAsync(TimeSpan.FromMinutes(3));
            await engine.WhenStepSettledAsync().WaitAsync(Timeout);
            Assert.Equal(0, engine.RunningCount);
            return (streams, seqs.Select(s => s.NumComputedTokens).ToArray(), injected, endedFirst);
        }
        var plain = await Serve(fail: false);
        var short1 = await Serve(fail: true);
        Assert.True(short1.Injected > 0, "no ending forward was failed");
        Assert.True(short1.EndedFirst, "a failed ending forward found the reply still open, or the request already finished");
        for (int r = 0; r < prompts.Length; r++)
        {
            Assert.Equal(maxNew, plain.Streams[r].Length);
            Assert.Equal(plain.Streams[r], short1.Streams[r]);
            Assert.Equal(prompts[r].Length + maxNew, plain.Computed[r]);
        }
        for (int r = 0; r < prompts.Length; r++)
            Assert.Equal(prompts[r].Length + maxNew, short1.Computed[r]);
    }

    private static async Task<List<int>> Stream(InferenceEngine engine, SequenceState seq, bool endAhead)
    {
        engine.StreamAheadForTests = endAhead;
        InferenceRequestHandle handle = engine.SubmitRequest(seq);
        var tokens = new List<int>();
        await foreach (int t in handle.Tokens.ReadAllAsync()) tokens.Add(t);
        await handle.Completion.WaitAsync(Timeout);
        return tokens;
    }
}
