// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Concurrent;
using TensorSharp;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

/// <summary>
/// Requests being prepared for submission (<see cref="InferenceEngine.BeginPreparation"/>): an engine with nothing running holds
/// the step that would start the requests already submitted until those being prepared were submitted, so requests sent
/// together prefill in one step; a preparation that ends without a submission lets the step go at once, a lone request
/// never waits, and running requests are never held.
/// </summary>
public sealed class EnginePreparationTests
{
    private static readonly TimeSpan Long = TimeSpan.FromSeconds(30);

    [Fact]
    public async Task ARequestStillBeingPreparedPrefillsInTheFirstStepBesideTheOneSubmittedBeforeIt()
    {
        using var model = new SlotModel();
        using var engine = new InferenceEngine(model, Config()) { PreparationWait = Long };
        var steps = new ConcurrentQueue<string>();
        engine.ScheduledForTests = output => steps.Enqueue(Describe(output));

        IDisposable preparing = engine.BeginPreparation();
        var first = engine.SubmitRequest(Sequence("a"));
        // The engine would have started the first prompt by now: it holds it for the request being prepared.
        await Task.Delay(200);
        Assert.Empty(steps);
        var second = engine.SubmitRequest(Sequence("b"));
        preparing.Dispose();

        await Task.WhenAll(first.Completion, second.Completion).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.True(steps.TryPeek(out string firstStep));
        Assert.Equal("a:P b:P", firstStep);
        Assert.Equal(1, engine.StepsHeldForPreparation);
    }

    [Fact]
    public async Task APreparationEndedWithoutASubmissionReleasesTheHeldStepAtOnce()
    {
        using var model = new SlotModel();
        using var engine = new InferenceEngine(model, Config()) { PreparationWait = Long };
        IDisposable preparing = engine.BeginPreparation();
        var request = engine.SubmitRequest(Sequence("a"));
        await Task.Delay(100);
        Assert.False(request.Completion.IsCompleted);
        var released = System.Diagnostics.Stopwatch.StartNew();
        preparing.Dispose();
        preparing.Dispose();   // a second end changes nothing
        await request.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.True(released.Elapsed < TimeSpan.FromSeconds(10));
        Assert.Equal(1, engine.StepsHeldForPreparation);
    }

    [Fact]
    public async Task ALoneRequestIsNeverHeld()
    {
        using var model = new SlotModel();
        using var engine = new InferenceEngine(model, Config()) { PreparationWait = Long };
        IDisposable preparing = engine.BeginPreparation();
        preparing.Dispose();   // its own preparation ends when it is submitted
        var completion = await engine.SubmitRequest(Sequence("a")).Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(4, completion.OutputTokenCount);
        Assert.Equal(0, engine.StepsHeldForPreparation);
    }

    [Fact]
    public async Task RunningRequestsAreNotHeldForOneBeingPrepared()
    {
        // Each forward takes 20 ms, so the request is still running when the other's preparation begins.
        using var model = new SlotModel { ForwardDelay = TimeSpan.FromMilliseconds(20) };
        using var engine = new InferenceEngine(model, Config()) { PreparationWait = Long };
        var running = engine.SubmitRequest(Sequence("a", output: 16));
        // Running: its first token streamed.
        Assert.True(await running.Tokens.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10)));
        using IDisposable preparing = engine.BeginPreparation();
        var completion = await running.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(16, completion.OutputTokenCount);
        Assert.Equal(0, engine.StepsHeldForPreparation);
    }

    /// <summary>Somebody speaks with the model while it works for others: no step begins between the moment their words are taken up and the request
    /// that carries them, which is part of the very next one.</summary>
    [Fact]
    public async Task ALiveRequestBeingPreparedIsPartOfTheNextStepThatBegins()
    {
        using var model = new SlotModel { ForwardDelay = TimeSpan.FromMilliseconds(5) };
        using var engine = new InferenceEngine(model, Config()) { LivePreparationWait = Long };
        var steps = new ConcurrentQueue<string>();
        engine.ScheduledForTests = output => steps.Enqueue(Describe(output));
        var running = engine.SubmitRequest(Sequence("a", output: 200));
        Assert.True(await running.Tokens.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10)));

        IDisposable preparing = engine.BeginPreparation(isLive: true);
        await Task.Delay(100);   // (a step was on its way)
        int before = steps.Count;
        await Task.Delay(150);
        Assert.Equal(before, steps.Count);
        var voice = engine.SubmitRequest(Sequence("voice", output: 1));
        preparing.Dispose();
        await voice.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Contains("voice:P", steps.ElementAt(before));
        Assert.Equal(200, (await running.Completion.WaitAsync(TimeSpan.FromSeconds(10))).OutputTokenCount);
    }

    /// <summary>One that takes long, or that nobody ends, holds the others up once and for a moment.</summary>
    [Fact]
    public async Task ALivePreparationThatTakesLongHoldsTheOthersUpOnce()
    {
        using var model = new SlotModel { ForwardDelay = TimeSpan.FromMilliseconds(1) };
        using var engine = new InferenceEngine(model, Config()) { LivePreparationWait = TimeSpan.FromMilliseconds(60) };
        using IDisposable never = engine.BeginPreparation(isLive: true);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        // (Forty steps that each waited as long would take 2.4 s.)
        Assert.Equal(40, (await engine.SubmitRequest(Sequence("a", output: 40)).Completion.WaitAsync(TimeSpan.FromSeconds(10))).OutputTokenCount);
        Assert.InRange(clock.ElapsedMilliseconds, 50, 1_800);
    }

    /// <summary>The voice of an answer learns with its end that it may say the last words. Where its listener has nothing left to hear, it has the device
    /// before anybody else goes on; else nobody waits.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheLastWordsOfAnAnswerAreSpokenBeforeOthersGoOn(bool runsShort)
    {
        using var model = new SlotModel { ForwardDelay = TimeSpan.FromMilliseconds(2) };
        using var engine = new InferenceEngine(model, Config()) { LastWordsWait = Long };
        int steps = 0, before = 0;
        engine.ScheduledForTests = _ => Interlocked.Increment(ref steps);
        var running = engine.SubmitRequest(Sequence("a", output: 200));
        Assert.True(await running.Tokens.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10)));
        var voice = engine.SubmitRequest(new SequenceState("voice", Enumerable.Repeat(1, 8).ToList(), 4, 8, SamplingConfig.Greedy)
        {
            Priority = 1,
            IsWaitedFor = () => runsShort,
        });
        await voice.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        var clock = System.Diagnostics.Stopwatch.StartNew();
        if (runsShort)
        {
            // (Its last step may still be ending.)
            await Task.Delay(50);
            before = Volatile.Read(ref steps);
            await Task.Delay(100);
            Assert.Equal(before, Volatile.Read(ref steps));
            object device = ((IModelArchitecture)model).GpuComputeLock;
            GpuLockWaiters.EnterInTurn(device);
            Assert.Equal(before, Volatile.Read(ref steps));
            runsShort = false;
            Monitor.Exit(device);
        }
        Assert.Equal(200, (await running.Completion.WaitAsync(TimeSpan.FromSeconds(10))).OutputTokenCount);
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(10));
    }

    [Fact]
    public async Task AnIdleEngineRunsTheModelsIdleSlicesUntilItHasNoMore()
    {
        using var model = new UnifiedSlotModel { IdleSlices = 3 };
        using var engine = new InferenceEngine(model, Config());
        // Idle from the start: the slices run until the model says it is done, and not again until the engine idles again.
        var waited = System.Diagnostics.Stopwatch.StartNew();
        while (model.IdleCalls < 4 && waited.Elapsed < TimeSpan.FromSeconds(10)) await Task.Delay(5);
        Assert.Equal(4, model.IdleCalls);
        var completion = await engine.SubmitRequest(Sequence("a")).Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(4, completion.OutputTokenCount);
        Assert.True(model.UnifiedForwards > 0, "the request did not run on the unified path");
        waited.Restart();
        while (model.IdleCalls < 5 && waited.Elapsed < TimeSpan.FromSeconds(10)) await Task.Delay(5);
        Assert.Equal(5, model.IdleCalls);
    }

    /// <summary>What a step leaves queued for the device (a commit held back for the next step's draft) has run when the loop parks
    /// at a closed gate, and when it has nothing left to run.</summary>
    [Fact]
    public async Task NothingStaysQueuedWhereNoStepFollows()
    {
        using var model = new UnifiedSlotModel { ForwardDelay = TimeSpan.FromMilliseconds(5) };
        var gate = new ComputeGate();
        using var engine = new InferenceEngine(model, Config()) { ComputeGate = gate };
        var request = engine.SubmitRequest(Sequence("a", output: 64));
        Assert.True(await request.Tokens.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10)));
        gate.Close();
        await Until(() => engine.StepsHeldByGate > 0);
        Assert.False(model.Queued, "a step's work was still queued when the loop had parked");
        int steps = model.UnifiedForwards;
        await Task.Delay(50);
        Assert.Equal(steps, model.UnifiedForwards);
        gate.Open();
        Assert.Equal(64, (await request.Completion.WaitAsync(TimeSpan.FromSeconds(10))).OutputTokenCount);
        await Until(() => !model.Queued);

        static async Task Until(Func<bool> done)
        {
            var waited = System.Diagnostics.Stopwatch.StartNew();
            while (!done()) { Assert.True(waited.Elapsed < TimeSpan.FromSeconds(10)); await Task.Delay(5); }
        }
    }

    /// <summary>What an engine does between requests can fail: the device ends the work a step had left queued with an error, or an idle
    /// slice throws. The log says so, and the next request is served. The exception had ended the worker thread, and the process
    /// with it.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task WhatFailsBetweenRequestsEndsNothing(bool queued)
    {
        using var model = new UnifiedSlotModel { IdleSlices = 1 };
        var log = new ErrorLog();
        using var engine = new InferenceEngine(model, Config(), log);
        await Until(() => model.IdleCalls > model.IdleSlices);   // (the engine waits for its first request)
        (queued ? ref model.QueuedWorkFails : ref model.IdleSliceFails) = true;
        for (int request = 1; request <= 2; request++)
        {
            Assert.Equal(4, (await engine.SubmitRequest(Sequence("r" + request)).Completion.WaitAsync(TimeSpan.FromSeconds(10))).OutputTokenCount);
            await Until(() => log.Errors.Count >= request);
        }
        Assert.Equal(2, log.Errors.Count);
        Assert.All(log.Errors, error => Assert.IsType<InvalidOperationException>(error));

        static async Task Until(Func<bool> done)
        {
            var waited = System.Diagnostics.Stopwatch.StartNew();
            while (!done()) { Assert.True(waited.Elapsed < TimeSpan.FromSeconds(10)); await Task.Delay(5); }
        }
    }

    private sealed class ErrorLog : Microsoft.Extensions.Logging.ILogger
    {
        public ConcurrentQueue<Exception> Errors { get; } = new();
        public IDisposable BeginScope<TState>(TState state) => null;
        public bool IsEnabled(Microsoft.Extensions.Logging.LogLevel level) => true;
        public void Log<TState>(Microsoft.Extensions.Logging.LogLevel level, Microsoft.Extensions.Logging.EventId id, TState state, Exception exception,
            Func<TState, Exception, string> formatter)
        {
            if (level == Microsoft.Extensions.Logging.LogLevel.Error) Errors.Enqueue(exception);
        }
    }

    /// <summary>What a step of prompts left queued has run before the answers that waited for it go on, though none of it was read:
    /// their own time begins then. No other step is waited for.</summary>
    [Fact]
    public async Task AStepThatAnswersWaitForHasRunWhenTheyGoOn()
    {
        const int prompt = 20_000;
        using var model = new UnifiedSlotModel { ForwardDelay = TimeSpan.FromMilliseconds(1), MaxContextLength = 1 << 16 };
        using var engine = new InferenceEngine(model, new SchedulerConfig { NumBlocks = 8192, BlockSize = 8, EnablePrefixCaching = false, StopRepetition = false });
        var answer = engine.SubmitRequest(Sequence("answer", output: 400));
        Assert.True(await answer.Tokens.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10)));
        var late = engine.SubmitRequest(Sequence("late", prompt, output: 1));
        await Task.WhenAll(answer.Completion, late.Completion).WaitAsync(TimeSpan.FromSeconds(30));

        var forwards = model.Forwards.ToArray();
        int computed = 0, waitedFor = 0;
        for (int i = 0; i + 1 < forwards.Length; i++)
        {
            bool alone = forwards[i].Who == "late";
            if (alone) computed += forwards[i].Rows;
            else if (forwards[i].Who.Contains("late")) computed += forwards[i].Rows - 1;
            bool waited = alone && computed < prompt;   // (the answers' next token waits for one that ends a prompt anyway)
            if (waited) waitedFor++;
            Assert.True(forwards[i + 1].Queued != waited, $"forward {i} ({forwards[i].Who}, {forwards[i].Rows} rows; {computed} of the prompt)");
        }
        Assert.True(waitedFor >= 3, $"{waitedFor} steps of the prompt alone");
    }

    /// <summary>A long prompt's steps return with their work queued, one behind the other: whoever spoke meanwhile waited for all of it. In a live
    /// conversation each has run before the next is begun.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task InAConversationNoMoreThanOneStepWaitsForTheDevice(bool conversation)
    {
        using var model = new UnifiedSlotModel { ForwardDelay = TimeSpan.FromMilliseconds(1), MaxContextLength = 1 << 16 };
        using var engine = new InferenceEngine(model, new SchedulerConfig { NumBlocks = 8192, BlockSize = 8, EnablePrefixCaching = false, StopRepetition = false })
            { IsInConversation = conversation };
        await engine.SubmitRequest(Sequence("long", 20_000, output: 1)).Completion.WaitAsync(TimeSpan.FromSeconds(30));
        var forwards = model.Forwards.Where(forward => forward.Rows > 1).Skip(1).ToArray();
        Assert.True(forwards.Length >= 3, $"{forwards.Length} steps after the first");
        Assert.All(forwards, forward => Assert.Equal(!conversation, forward.Queued));
    }

    /// <summary>The model says how many prompt rows a step of several requests may carry, for each step anew (what a GPU has free
    /// changes).</summary>
    [Fact]
    public async Task AStepOfSeveralRequestsCarriesWhatTheModelTakesThen()
    {
        const int before = 16;
        // On a busy machine the answer had run its 16 steps before the late request came, so it goes on once both are there. And
        // what its own prompt cost a row sizes the late one's first step: of 8 tokens a few slow milliseconds were a lot.
        using var both = new ManualResetEventSlim();
        UnifiedSlotModel model = null;
        model = new UnifiedSlotModel
        {
            ForwardDelay = TimeSpan.FromMilliseconds(1), MaxContextLength = 1 << 16, PromptRows = () => model.Forwards.Count < before ? 1024 : 512,
            Forwarding = () => { if (!model.Forwards.IsEmpty) both.Wait(TimeSpan.FromSeconds(10)); },
        };
        using var _ = model;
        using var engine = new InferenceEngine(model, new SchedulerConfig { NumBlocks = 8192, BlockSize = 8, EnablePrefixCaching = false, StopRepetition = false });
        var answer = engine.SubmitRequest(Sequence("answer", 800, output: 400));
        Assert.True(await answer.Tokens.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10)));
        var late = engine.SubmitRequest(Sequence("late", 16_000, output: 1));
        both.Set();
        await Task.WhenAll(answer.Completion, late.Completion).WaitAsync(TimeSpan.FromSeconds(30));

        var alone = model.Forwards.Select((forward, i) => (forward.Who, forward.Rows, Most: i < before ? 1024 : 512))
            .Where(forward => forward.Who == "late").ToArray();
        Assert.Equal(new[] { 1024, 512 }, alone.Select(forward => forward.Most).Distinct());
        Assert.All(alone.SkipLast(1), forward => Assert.Equal(forward.Most, forward.Rows));
    }

    private static string Describe(SchedulerOutput output)
        => string.Join(" ", output.ScheduledWork.Select(work => work.Sequence.RequestId + (work.IsPrefill ? ":P" : ":D")));

    private static SchedulerConfig Config() => new()
    {
        MaxNumBatchedTokens = 64,
        MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 16,
        NumBlocks = 64,
        BlockSize = 8,
        EnablePrefixCaching = false,
        DecodeQuantumTokens = 1,
        StopRepetition = false,
    };

    private static SequenceState Sequence(string id, int prompt = 8, int output = 4)
        => new(id, Enumerable.Repeat(1, prompt).ToList(), output, 8, SamplingConfig.Greedy);

    /// <summary>A model whose requests run on per-request slots, one forward each (no device, no graphs).</summary>
    private sealed class SlotModel : IModelArchitecture, IBatchedPagedModel
    {
        private readonly HashSet<string> _slots = new(StringComparer.Ordinal);
        public ModelConfig Config { get; } = new() { Architecture = "qwen35", VocabSize = 16 };
        public ITokenizer Tokenizer { get; } = new StubTokenizer();
        public IMultimodalInjector MultimodalInjector => null;
        public IBackendExecutionPlan ExecutionPlan => null;
        public bool SupportsKVCacheTruncation => false;
        public bool SupportsKVStateSnapshot => false;
        public bool SupportsCrossSequenceKvReuse => false;
        public int MaxContextLength => 256;
        public bool BatchedForwardAvailable => false;
        public bool SupportsPerSequenceFusedForward => true;
        public bool CanBatchDecode(string requestId, int position) => false;
        public TimeSpan ForwardDelay { get; init; }
        public float[] Forward(int[] tokens)
        {
            if (ForwardDelay > TimeSpan.Zero) Thread.Sleep(ForwardDelay);
            var logits = new float[16];
            logits[7] = 100;
            return logits;
        }
        public IReadOnlyList<float[]> ForwardBatch(BatchedForwardContext context)
            => throw new InvalidOperationException("The slots have no batched graph.");
        public bool BindSequenceCache(string id) => _slots.Add(id);
        public void AdoptPrimaryCacheToFused(string id) => BindSequenceCache(id);
        public bool HasFusedSequenceCache(string id) => _slots.Contains(id);
        public void OnSequenceReleased(string id) => _slots.Remove(id);
        public void RestorePrimaryCache() { }
        public void ResetKVCache() { }
        public void TruncateKVCache(int count) { }
        public void Dispose() { }
    }

    /// <summary>A model served on the unified path (every request on its own slot, one forward a step), with idle work of
    /// <see cref="IdleSlices"/> slices. It implements only the unified contract (no legacy batched-paged holders).</summary>
    private sealed class UnifiedSlotModel : IModelArchitecture, IUnifiedBatchModel
    {
        private readonly Dictionary<string, int> _lengths = new(StringComparer.Ordinal);
        public int IdleSlices { get; init; }
        public int IdleCalls;
        public int UnifiedForwards;
        public TimeSpan ForwardDelay { get; init; }
        /// <summary>The last step's work waits for a next one.</summary>
        public volatile bool Queued;
        /// <summary>The device ends that work with an error; an idle slice throws.</summary>
        public bool QueuedWorkFails, IdleSliceFails;
        public Func<int> PromptRows { get; init; } = () => int.MaxValue;
        public int SharedPromptStepRows => PromptRows();
        /// <summary>Called as a forward begins, before it is counted.</summary>
        public Action Forwarding { get; init; }
        /// <summary>Whose rows each forward computed, how many, and whether the work of the one before was still queued.</summary>
        public ConcurrentQueue<(string Who, int Rows, bool Queued)> Forwards { get; } = new();
        public ModelConfig Config { get; } = new() { Architecture = "qwen35", VocabSize = 16 };
        public ITokenizer Tokenizer { get; } = new StubTokenizer();
        public IMultimodalInjector MultimodalInjector => null;
        public IBackendExecutionPlan ExecutionPlan => null;
        public bool SupportsKVCacheTruncation => false;
        public bool SupportsKVStateSnapshot => false;
        public bool SupportsCrossSequenceKvReuse => false;
        public int MaxContextLength { get; init; } = 256;
        public bool SupportsUnifiedBatching => true;
        public float[] Forward(int[] tokens) => Logits();
        public bool HasSequenceState(string id) => _lengths.ContainsKey(id);
        public bool TryRewindSequenceState(string id, int tokens) => false;
        public void ReleaseSequenceState(string id) => _lengths.Remove(id);
        public void ResetKVCache() { }
        public void TruncateKVCache(int count) { }
        public void Dispose() { }

        public int EnsureSequenceSlot(string requestId, int reserveTokens)
        {
            _lengths.TryAdd(requestId, 0);
            return _lengths[requestId];
        }

        public bool TryForwardUnified(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, float[][] lastRowLogits,
            float[][] features = null)
        {
            Forwarding?.Invoke();
            Forwards.Enqueue((string.Join(" ", requestIds), tokens.Sum(row => row.Length), Queued));
            for (int s = 0; s < requestIds.Count; s++)
            {
                _lengths[requestIds[s]] = starts[s] + tokens[s].Length;
                lastRowLogits[s] = Logits();
            }
            if (ForwardDelay > TimeSpan.Zero) Thread.Sleep(ForwardDelay);
            UnifiedForwards++;
            Queued = true;
            return true;
        }

        public void FinishQueuedWork()
        {
            Assert.True(Monitor.IsEntered(((IModelArchitecture)this).GpuComputeLock));
            bool failed = Queued && QueuedWorkFails;
            Queued = false;
            if (failed) throw new InvalidOperationException("a command buffer left queued failed (fixture)");
        }

        public float[] ForwardUnifiedMedia(string requestId, int[] tokens, int start) => Logits();

        public bool RunIdleSlice()
            => IdleSliceFails ? throw new InvalidOperationException("no memory for a spare slot (fixture)") : ++IdleCalls <= IdleSlices;

        private static float[] Logits()
        {
            var logits = new float[16];
            logits[7] = 100;
            return logits;
        }
    }

    private sealed class StubTokenizer : ITokenizer
    {
        public string[] Vocab { get; } = Enumerable.Range(0, 16).Select(i => i.ToString()).ToArray();
        public int BosTokenId => -1;
        public int[] EosTokenIds => [];
        public int VocabSize => Vocab.Length;
        public List<int> Encode(string text, bool addSpecial = true) => [];
        public string Decode(List<int> ids) => string.Join(",", ids);
        public void AppendTokenBytes(int id, List<byte> buffer) => buffer.AddRange(System.Text.Encoding.UTF8.GetBytes(id.ToString()));
        public bool IsEos(int id) => false;
        public int LookupToken(string text) => -1;
    }
}
