// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A submission is an instance (its InferenceRequestHandle), not a request ID: publication, admission, cancellation and
// finalization act on that instance. A request cancelled before or while it is submitted runs nothing and leaves nothing
// behind; a late cancellation of a finished request does not reach a later request that reused its ID; and every handle
// gets exactly one terminal result. Each race is made deterministic with the engine's and the model's hooks.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

public sealed class EngineSubmissionLifecycleTests
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(30);

    private static SchedulerConfig Configuration(bool prefixCache = true) => new()
    {
        BlockSize = 8, NumBlocks = 256, MaxNumBatchedTokens = 64, MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 16, SoloPrefillChunkSize = 64, EnablePrefixCaching = prefixCache, StopRepetition = false,
    };

    private static List<int> Tokens(int count, int start = 1) => Enumerable.Range(start, count).ToList();

    private static SequenceState Request(string id, int prompt = 24, int maxNew = 8)
        => new(id, Tokens(prompt), maxNew, 8, SamplingConfig.Greedy, cacheScope: "conversation");

    [Fact]
    public async Task APreCancelledRequestRunsNothingAndCompletesAbortedOnce()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration());
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();

        var handle = engine.SubmitRequest(Request("x"), cancelled.Token);

        await AssertAbortedWithoutTrace(engine, model, handle);
        await AssertTheIdServesAgain(engine, "x");
    }

    [Fact]
    public async Task ACancellationBetweenPublicationAndQueueingRunsNothing()
    {
        // The token is cancelled once the handle is published and before its submission is queued: the cancellation
        // callback, registered after the submission, queues the abort behind it, and the worker refuses the cancelled
        // submission at admission.
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration());
        using var cancellation = new CancellationTokenSource();
        engine.SubmissionPublishedForTests = _ => cancellation.Cancel();

        var handle = engine.SubmitRequest(Request("x"), cancellation.Token);
        engine.SubmissionPublishedForTests = null;

        await AssertAbortedWithoutTrace(engine, model, handle);
        await AssertTheIdServesAgain(engine, "x");
    }

    [Fact]
    public async Task AnAbortThatOvertakesItsSubmissionRunsNothing()
    {
        // Abort(requestId) from another thread finds the published handle and queues its abort before the submission
        // command: the worker finishes the handle, then drops the submission that follows.
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration());
        engine.SubmissionPublishedForTests = published => engine.Abort(published.RequestId);

        var handle = engine.SubmitRequest(Request("x"));
        engine.SubmissionPublishedForTests = null;

        await AssertAbortedWithoutTrace(engine, model, handle);
        await AssertTheIdServesAgain(engine, "x");
    }

    [Fact]
    public async Task ACancellationBeforeAdmissionRunsNothing()
    {
        // Submitted and cancelled while the worker cannot apply commands (this thread holds the GPU compute lock): the
        // submission reaches the worker already cancelled.
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration());
        using var cancellation = new CancellationTokenSource();
        object gpuLock = ((IModelArchitecture)model).GpuComputeLock;

        InferenceRequestHandle handle;
        Monitor.Enter(gpuLock);
        try
        {
            handle = engine.SubmitRequest(Request("x"), cancellation.Token);
            cancellation.Cancel();
        }
        finally
        {
            Monitor.Exit(gpuLock);
        }

        await AssertAbortedWithoutTrace(engine, model, handle);
        await AssertTheIdServesAgain(engine, "x");
    }

    [Fact]
    public async Task ALateCancellationDoesNotReachALaterRequestWithTheSameId()
    {
        // The first request's token is cancelled during its last forward (the one that forwards its only token, after the
        // prompt), so its abort is queued while it is live. It finishes in that step; while the engine releases its state,
        // a second request is submitted under the same ID. The queued abort then names a finished handle: it must leave
        // the second request alone.
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        using var firstCancellation = new CancellationTokenSource();
        var released = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var firstSubmitted = new ManualResetEventSlim(false);
        using var resubmitted = new ManualResetEventSlim(false);
        int cancelArmed = 0, releaseArmed = 0;
        SequenceState firstSequence = Request("x", maxNew: 1);
        model.BeforeForward = ids =>
        {
            if (ids.Contains("x") && firstSequence.NumComputedTokens >= firstSequence.PromptTokens.Count
                && Interlocked.Exchange(ref cancelArmed, 1) == 0)
            {
                // SubmitRequest has returned, so the token's callback is the handle's registration.
                Assert.True(firstSubmitted.Wait(Timeout), "the first submission never returned");
                firstCancellation.Cancel();
            }
        };
        model.AfterRelease = id =>
        {
            if (id == "x" && Volatile.Read(ref cancelArmed) == 1 && Interlocked.Exchange(ref releaseArmed, 1) == 0)
            {
                released.TrySetResult();
                Assert.True(resubmitted.Wait(Timeout), "the second request was never submitted");
            }
        };

        var first = engine.SubmitRequest(firstSequence, firstCancellation.Token);
        firstSubmitted.Set();
        await released.Task.WaitAsync(Timeout);
        InferenceCompletion firstCompletion = await first.Completion.WaitAsync(Timeout);
        var second = engine.SubmitRequest(Request("x", maxNew: 4));
        resubmitted.Set();

        InferenceCompletion secondCompletion = await second.Completion.WaitAsync(Timeout);
        await engine.WhenStepSettledAsync().WaitAsync(Timeout);

        Assert.Equal(1, Volatile.Read(ref cancelArmed));
        Assert.True(firstCancellation.IsCancellationRequested);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, firstCompletion.Status);
        Assert.Equal(1, firstCompletion.OutputTokenCount);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, secondCompletion.Status);
        Assert.Equal(4, secondCompletion.OutputTokenCount);
        Assert.Equal(4, await CountTokens(second));
        Assert.Equal(1, first.TerminalCalls);
        Assert.Equal(1, second.TerminalCalls);
        // The first handle kept its own result.
        Assert.Same(firstCompletion, await first.Completion);
        Assert.Empty(model.LiveSlots);
        Assert.Equal(0, engine.RunningCount);
        Assert.Equal(0, engine.WaitingCount);
    }

    [Fact]
    public async Task AnAbortOfAFinishedHandleIsANoOp()
    {
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        var first = engine.SubmitRequest(Request("x", maxNew: 2));
        InferenceCompletion firstCompletion = await first.Completion.WaitAsync(Timeout);
        var second = engine.SubmitRequest(Request("x", maxNew: 4));
        // The old handle names a finished submission: aborting it neither changes its result nor reaches the new one.
        engine.Abort(first);
        InferenceCompletion secondCompletion = await second.Completion.WaitAsync(Timeout);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, firstCompletion.Status);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, secondCompletion.Status);
        Assert.Equal(4, secondCompletion.OutputTokenCount);
        Assert.Equal(1, first.TerminalCalls);
        Assert.Equal(1, second.TerminalCalls);
    }

    [Fact]
    public async Task CancellationsRacingSubmissionsFinishEveryHandleOnceAndLeaveNothing()
    {
        // Not ordered: a cancellation lands anywhere from before the submission to after the request finished. Whatever
        // the interleaving, every handle ends exactly once and the engine is left empty.
        var model = new UnifiedOnlyOracle();
        using var engine = new InferenceEngine(model, Configuration(prefixCache: false));
        int totalBlocks = engine.PoolStats.totalBlocks;
        var handles = new List<InferenceRequestHandle>();
        for (int i = 0; i < 200; i++)
        {
            using var cancellation = new CancellationTokenSource();
            using var start = new Barrier(2);
            var canceller = Task.Run(() =>
            {
                start.SignalAndWait();
                for (int spin = 0; spin < i % 7 * 50; spin++) Thread.SpinWait(10);
                cancellation.Cancel();
            });
            start.SignalAndWait();
            var handle = engine.SubmitRequest(Request("r" + (i % 3), maxNew: 3), cancellation.Token);
            handles.Add(handle);
            await canceller.WaitAsync(Timeout);
            InferenceCompletion completion = await handle.Completion.WaitAsync(Timeout);
            Assert.True(completion.Status is SequenceStatus.FinishedAborted or SequenceStatus.FinishedLengthCapped,
                $"request {i} ended {completion.Status}");
        }
        await engine.WhenStepSettledAsync().WaitAsync(Timeout);
        Assert.All(handles, handle => Assert.Equal(1, handle.TerminalCalls));
        Assert.Empty(model.LiveSlots);
        Assert.Equal(0, engine.RunningCount);
        Assert.Equal(0, engine.WaitingCount);
        Assert.Equal(totalBlocks, engine.PoolStats.freeBlocks);
    }

    /// <summary>The handle completed aborted, once, with no tokens; the model forwarded nothing and holds no state, and the
    /// scheduler, the block pool and the prefix cache hold nothing for the request.</summary>
    private static async Task AssertAbortedWithoutTrace(InferenceEngine engine, UnifiedOnlyOracle model, InferenceRequestHandle handle)
    {
        InferenceCompletion completion = await handle.Completion.WaitAsync(Timeout);
        // Every command queued so far (the submission, any abort) has been applied.
        await engine.WhenStepSettledAsync().WaitAsync(Timeout);
        Assert.Equal(SequenceStatus.FinishedAborted, completion.Status);
        Assert.Equal("aborted", completion.FinishReason);
        Assert.Equal(0, completion.OutputTokenCount);
        Assert.Equal(0, await CountTokens(handle));
        Assert.Equal(1, handle.TerminalCalls);
        Assert.Equal(SequenceStatus.FinishedAborted, handle.Sequence.Status);
        Assert.Equal(0, model.UnifiedForwards);
        Assert.Empty(model.LiveSlots);
        Assert.Empty(model.Released);
        Assert.Equal(0, engine.RunningCount);
        Assert.Equal(0, engine.WaitingCount);
        Assert.Equal(0, engine.TotalStepsRun);
        Assert.Equal(engine.PoolStats.totalBlocks, engine.PoolStats.freeBlocks);
        if (engine.RadixCache is { } cache)
            Assert.Equal(0, cache.RequestCount);
    }

    private static async Task AssertTheIdServesAgain(InferenceEngine engine, string id)
    {
        var again = engine.SubmitRequest(Request(id, maxNew: 4));
        InferenceCompletion completion = await again.Completion.WaitAsync(Timeout);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, completion.Status);
        Assert.Equal(4, await CountTokens(again));
        Assert.Equal(1, again.TerminalCalls);
    }

    private static async Task<int> CountTokens(InferenceRequestHandle handle)
    {
        using var timeout = new CancellationTokenSource(Timeout);
        int count = 0;
        await foreach (int _ in handle.Tokens.ReadAllAsync(timeout.Token))
            count++;
        return count;
    }
}
