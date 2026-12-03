// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A thread waiting for a model's GPU compute lock (a request preparing its media, registered with GpuLockWaiters) gets it
// between two engine steps. The engine worker holds the lock for a whole step, so it yields to such a waiter before it
// takes the lock, never inside it: a yield with the lock held only spends its budget while the waiter stays shut out. The
// order is shown with events and lock probes, not with timings.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

public sealed class EngineGpuLockFairnessTests
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(30);

    // A budget no test reaches: a worker that yielded with the lock held would wait it out and fail the test's timeout.
    private static readonly TimeSpan EndlessYield = TimeSpan.FromMinutes(10);

    private static SchedulerConfig Configuration() => new()
    {
        BlockSize = 8, NumBlocks = 64, MaxNumBatchedTokens = 64, MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 16, SoloPrefillChunkSize = 64, EnablePrefixCaching = false, StopRepetition = false,
    };

    private static SequenceState Request(string id, int maxNew)
        => new(id, Enumerable.Range(1, 8).ToList(), maxNew, 8, SamplingConfig.Greedy);

    [Fact]
    public async Task TheWorkerYieldsToAWaiterWithoutHoldingTheLock()
    {
        var model = new SteppingModel();
        object gpuLock = model.GpuComputeLock;
        using var engine = new InferenceEngine(model, Configuration());
        engine.ExecutorForTests.MaxYieldToPreparation = EndlessYield;
        using var inThirdForward = new ManualResetEventSlim(false);
        using var leaveThirdForward = new ManualResetEventSlim(false);
        model.BeforeForward = forward =>
        {
            if (forward == 3)
            {
                inThirdForward.Set();
                Assert.True(leaveThirdForward.Wait(Timeout), "the third forward was never released");
            }
        };

        var request = engine.SubmitRequest(Request("decoding", maxNew: 32));
        Assert.True(inThirdForward.Wait(Timeout), "the request never reached its third forward");
        // Registered while the worker is inside a step: it may only get the lock after that step.
        GpuLockWaiters.Enter(gpuLock);
        bool registered = true;
        try
        {
            Assert.False(Monitor.TryEnter(gpuLock), "the worker does not hold the lock inside its forward");
            leaveThirdForward.Set();
            // The worker finishes the step and holds back for the waiter. It does that with the lock released: the lock is
            // free to take, without waiting, and no fourth forward has started.
            Assert.True(SpinWait.SpinUntil(() => GpuLockWaiters.YieldingCount(gpuLock) == 1, Timeout),
                "the worker never yielded to the registered waiter");
            Assert.True(Monitor.TryEnter(gpuLock), "the worker yields while it holds the GPU lock");
            try
            {
                GpuLockWaiters.Exit(gpuLock);
                registered = false;
                Assert.Equal(3, model.Forwards);
            }
            finally
            {
                Monitor.Exit(gpuLock);
            }
        }
        finally
        {
            if (registered) GpuLockWaiters.Exit(gpuLock);
            leaveThirdForward.Set();
        }

        InferenceCompletion completion = await request.Completion.WaitAsync(Timeout);
        Assert.Equal(32, completion.OutputTokenCount);
        // No forward ever started while a waiter was registered.
        Assert.All(model.WaitersAtForward, waiters => Assert.Equal(0, waiters));
    }

    [Fact]
    public async Task AWaiterTakesTheLockBeforeTheWorkersNextForward()
    {
        // The public path: a request thread takes the lock with EnterBetweenSteps while the engine decodes.
        var model = new SteppingModel();
        object gpuLock = model.GpuComputeLock;
        using var engine = new InferenceEngine(model, Configuration());
        engine.ExecutorForTests.MaxYieldToPreparation = EndlessYield;
        using var inThirdForward = new ManualResetEventSlim(false);
        using var leaveThirdForward = new ManualResetEventSlim(false);
        var events = new ConcurrentQueue<string>();
        model.BeforeForward = forward =>
        {
            events.Enqueue("forward " + forward);
            if (forward == 3)
            {
                inThirdForward.Set();
                Assert.True(leaveThirdForward.Wait(Timeout), "the third forward was never released");
            }
        };

        var request = engine.SubmitRequest(Request("decoding", maxNew: 32));
        Assert.True(inThirdForward.Wait(Timeout), "the request never reached its third forward");
        var waiter = Task.Run(() =>
        {
            GpuLockWaiters.EnterBetweenSteps(gpuLock);
            try { events.Enqueue("waiter"); }
            finally { Monitor.Exit(gpuLock); }
        });
        try
        {
            Assert.True(SpinWait.SpinUntil(() => GpuLockWaiters.Count(gpuLock) == 1, Timeout), "the waiter never registered");
        }
        finally
        {
            leaveThirdForward.Set();
        }
        Assert.True(await Task.WhenAny(waiter, Task.Delay(Timeout)) == waiter, "the waiter never got the lock");
        await waiter;

        InferenceCompletion completion = await request.Completion.WaitAsync(Timeout);
        Assert.Equal(32, completion.OutputTokenCount);
        string[] order = events.ToArray();
        int waiterAt = Array.IndexOf(order, "waiter");
        Assert.Equal(new[] { "forward 1", "forward 2", "forward 3", "waiter", "forward 4" }, order.Take(waiterAt + 2));
        Assert.All(model.WaitersAtForward, waiters => Assert.Equal(0, waiters));
    }

    [Fact]
    public void AnIdleEngineYieldsToAWaiterBetweenItsIdleSlices()
    {
        var model = new SteppingModel { MoreIdleWork = true };
        object gpuLock = model.GpuComputeLock;
        using var engine = new InferenceEngine(model, Configuration());
        engine.ExecutorForTests.MaxYieldToPreparation = EndlessYield;
        try
        {
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref model.IdleSlices) > 3, Timeout), "the engine ran no idle work");
            GpuLockWaiters.Enter(gpuLock);
            bool registered = true;
            try
            {
                Assert.True(SpinWait.SpinUntil(() => GpuLockWaiters.YieldingCount(gpuLock) == 1, Timeout),
                    "the idle loop never yielded to the registered waiter");
                Assert.True(Monitor.TryEnter(gpuLock), "the idle loop yields while it holds the GPU lock");
                int slices;
                try
                {
                    slices = Volatile.Read(ref model.IdleSlices);
                    GpuLockWaiters.Exit(gpuLock);
                    registered = false;
                    Assert.Equal(slices, Volatile.Read(ref model.IdleSlices));
                }
                finally
                {
                    Monitor.Exit(gpuLock);
                }
                // The idle work goes on once the waiter is done.
                Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref model.IdleSlices) > slices, Timeout),
                    "the idle work did not resume");
            }
            finally
            {
                if (registered) GpuLockWaiters.Exit(gpuLock);
            }
        }
        finally
        {
            model.MoreIdleWork = false;
        }
    }

    [Fact]
    public async Task ExecuteStepWithoutTheLockStillYieldsToAWaiter()
    {
        // A caller that drives the executor itself (no engine, no outer lock) gets the same fairness from ExecuteStep.
        var model = new SteppingModel();
        object gpuLock = model.GpuComputeLock;
        var configuration = Configuration();
        var pool = new BlockPool(configuration.NumBlocks, configuration.BlockSize, 0);
        var scheduler = new ContinuousBatchScheduler(configuration, pool, NullLogger.Instance);
        var executor = new BatchExecutor(model, pool, scheduler, NullLogger.Instance) { MaxYieldToPreparation = EndlessYield };
        scheduler.Submit(Request("direct", maxNew: 4));
        SchedulerOutput output = scheduler.Schedule();

        GpuLockWaiters.Enter(gpuLock);
        bool registered = true;
        Task<List<SequenceStepResult>> step;
        try
        {
            step = Task.Run(() => executor.ExecuteStep(output));
            Assert.True(SpinWait.SpinUntil(() => GpuLockWaiters.YieldingCount(gpuLock) == 1, Timeout),
                "ExecuteStep did not yield to the registered waiter");
            Assert.True(Monitor.TryEnter(gpuLock), "ExecuteStep yields while it holds the GPU lock");
            try
            {
                GpuLockWaiters.Exit(gpuLock);
                registered = false;
                Assert.Equal(0, model.Forwards);
            }
            finally
            {
                Monitor.Exit(gpuLock);
            }
        }
        finally
        {
            if (registered) GpuLockWaiters.Exit(gpuLock);
        }
        List<SequenceStepResult> results = await step.WaitAsync(Timeout);
        Assert.All(results, result => Assert.Null(result.Error));
        Assert.True(model.Forwards > 0, "the step forwarded nothing");
    }

    [Fact]
    public async Task AYieldFromTheThreadHoldingTheLockReturnsAtOnce()
    {
        // ExecuteStep inside the engine's step (the lock held re-entrantly): a waiter cannot take the lock, so the yield
        // must not wait for one.
        object gpuLock = new();
        GpuLockWaiters.Enter(gpuLock);
        try
        {
            var held = Task.Run(() =>
            {
                lock (gpuLock)
                {
                    GpuLockWaiters.YieldToWaiters(gpuLock, EndlessYield);
                    return GpuLockWaiters.YieldingCount(gpuLock);
                }
            });
            Assert.Equal(0, await held.WaitAsync(Timeout));
        }
        finally
        {
            GpuLockWaiters.Exit(gpuLock);
        }
    }

    /// <summary>A unified-only model: every request on its own slot, one forward a step, logits that always pick token 7,
    /// and idle work while <see cref="MoreIdleWork"/> is set. Hooks see each forward before it runs.</summary>
    private sealed class SteppingModel : IModelArchitecture, IUnifiedBatchModel
    {
        private readonly Dictionary<string, int> _lengths = new(StringComparer.Ordinal);
        private int _forwards;
        public int IdleSlices;
        public volatile bool MoreIdleWork;
        public Action<int>? BeforeForward;
        public ConcurrentQueue<int> WaitersAtForward { get; } = new();
        public int Forwards => Volatile.Read(ref _forwards);
        public object GpuComputeLock => this;
        public ModelConfig Config { get; } = new() { Architecture = "stepping", VocabSize = 16 };
        public ITokenizer Tokenizer { get; } = new StubTokenizer();
        public IMultimodalInjector MultimodalInjector => null!;
        public IBackendExecutionPlan ExecutionPlan => null!;
        public bool SupportsKVCacheTruncation => false;
        public bool SupportsKVStateSnapshot => false;
        public bool SupportsCrossSequenceKvReuse => false;
        public int MaxContextLength => 256;
        public bool SupportsUnifiedBatching => true;
        public float[] Forward(int[] tokens) => throw new NotSupportedException("A unified-only model has no primary cache.");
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
            float[][]? features = null)
        {
            int forward = Interlocked.Increment(ref _forwards);
            WaitersAtForward.Enqueue(GpuLockWaiters.Count(GpuComputeLock));
            BeforeForward?.Invoke(forward);
            for (int s = 0; s < requestIds.Count; s++)
            {
                _lengths[requestIds[s]] = starts[s] + tokens[s].Length;
                lastRowLogits[s] = Logits();
            }
            return true;
        }

        public float[] ForwardUnifiedMedia(string requestId, int[] tokens, int start)
            => throw new NotSupportedException("No media.");

        public bool RunIdleSlice()
        {
            Interlocked.Increment(ref IdleSlices);
            if (MoreIdleWork) Thread.Yield();
            return MoreIdleWork;
        }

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
