// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// Client-facing handle to an in-flight request. Streams sampled tokens
    /// through <see cref="Tokens"/> and exposes finalization metadata via
    /// <see cref="Completion"/>.
    ///
    /// Producers (the engine worker thread) publish via the internal
    /// PublishToken / CompleteFinished / CompleteWithError methods. Consumers
    /// read via the standard async channel pattern.
    ///
    /// <para>
    /// The handle is the identity of one submission. A request ID can be submitted again once
    /// its earlier submission has finished, so the engine admits, cancels and finishes a
    /// handle rather than whatever currently carries its ID: a cancellation that arrives late
    /// from a finished submission then cannot reach the one that reused the ID, and a handle
    /// receives exactly one terminal result.
    /// </para>
    /// </summary>
    public sealed class InferenceRequestHandle
    {
        private readonly Channel<int> _tokens = Channel.CreateUnbounded<int>(
            new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        private readonly TaskCompletionSource<InferenceCompletion> _completionTcs =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly TaskCompletionSource<InferenceCompletion> _streamTcs =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly CancellationToken _cancellation;
        // Orders the cancellation registration against the terminal result: the engine registers
        // after publishing the handle, and the worker may finish the handle before that returns.
        private readonly object _terminalGate = new();
        private CancellationTokenRegistration _ctReg;
        private bool _terminal;
        private int _terminalCalls;
        private int _publishedTokens;
        private long _prefillElapsedTicks;
        private long _decodeElapsedTicks;
        // When the engine streamed the first and the latest token (engine thread only).
        private DateTime? _firstTokenStreamedAt;
        private DateTime? _lastTokenStreamedAt;

        public string RequestId => Sequence.RequestId;
        public SequenceState Sequence { get; }
        public ChannelReader<int> Tokens => _tokens.Reader;
        public Task<InferenceCompletion> Completion => _completionTcs.Task;

        /// <summary>
        /// The request's reply has ended: every token is in <see cref="Tokens"/> (which is complete) and the result is
        /// final. Never later than <see cref="Completion"/>, and with its values; earlier where the engine ends a request's
        /// stream when it draws the token that ends it, a step before the step that forwards that token
        /// (InferenceEngine.EndStreamAhead), whose forward the request's retained state still needs. A consumer that only
        /// delivers the reply can finish here; <see cref="Completion"/> is when the engine has finished with the request
        /// (its state released or retained, its ID free to submit again, its forward times all counted).
        /// </summary>
        public Task<InferenceCompletion> StreamCompletion => _streamTcs.Task;
        public DateTime SubmittedAt => Sequence.SubmittedAt;

        internal InferenceRequestHandle(SequenceState seq, CancellationToken ct = default)
        {
            Sequence = seq;
            _cancellation = ct;
        }

        /// <summary>Whether the token the request was submitted with has been cancelled. The
        /// engine worker reads it at admission, so a submission cancelled while its command was
        /// queued is never scheduled.</summary>
        internal bool CancellationRequested => _cancellation.IsCancellationRequested;

        /// <summary>Set by the engine worker once the scheduler holds this submission's sequence;
        /// an abort before that has no scheduler or model state to release. Engine thread only.</summary>
        internal bool Admitted { get; set; }

        /// <summary>How many times the engine finished this handle (tests): every finished
        /// handle is finished exactly once, so anything but 1 is a lifecycle bug.</summary>
        internal int TerminalCalls => Volatile.Read(ref _terminalCalls);

        /// <summary>Tokens the engine has streamed to <see cref="Tokens"/> (tests).</summary>
        internal int PublishedTokens => Volatile.Read(ref _publishedTokens);

        /// <summary>
        /// Abort this submission when its token is cancelled. Called by the engine after the
        /// handle is published and its submission queued, so the abort is queued behind the
        /// submission and names this handle, not the request ID. A token cancelled before this
        /// runs invokes the callback here, synchronously; the worker then sees the cancellation
        /// at admission. A handle that finished in the meantime drops the registration at once.
        /// </summary>
        internal void RegisterCancellation(InferenceEngine engine)
        {
            if (!_cancellation.CanBeCanceled)
                return;
            CancellationTokenRegistration registration = _cancellation.Register(() => engine.Abort(this));
            lock (_terminalGate)
            {
                if (!_terminal)
                {
                    _ctReg = registration;
                    return;
                }
            }
            registration.Dispose();
        }

        /// <summary>Claims the terminal result: true for the first call only. Drops the cancellation
        /// registration outside the gate, because disposing it waits for a callback in progress.</summary>
        private bool BeginTerminal()
        {
            Interlocked.Increment(ref _terminalCalls);
            CancellationTokenRegistration registration;
            lock (_terminalGate)
            {
                if (_terminal)
                    return false;
                _terminal = true;
                registration = _ctReg;
                _ctReg = default;
            }
            registration.Dispose();
            return true;
        }

        internal void PublishToken(int tokenId)
        {
            DateTime now = DateTime.UtcNow;
            _firstTokenStreamedAt ??= now;
            _lastTokenStreamedAt = now;
            // Channel is unbounded; should never fail in practice.
            _tokens.Writer.TryWrite(tokenId);
            Interlocked.Increment(ref _publishedTokens);
        }

        // Only the engine worker writes these counters. Count each executor step
        // once, even when a speculative verification emits several tokens or EOS
        // ends a request without publishing any text.
        internal void RecordForwardTime(SequenceStepResult result)
        {
            if (result.IsPrefill)
                _prefillElapsedTicks += result.ForwardElapsedTicks;
            else
                _decodeElapsedTicks += result.ForwardElapsedTicks;
        }

        /// <summary>The reply has ended with <paramref name="status"/> and <paramref name="reason"/>, the ones the step that
        /// forwards its ending token will finish the request with (InferenceEngine.EndStreamAhead): <see cref="Tokens"/> is
        /// completed and <see cref="StreamCompletion"/> set now; <see cref="Completion"/> follows once the engine has finished
        /// with the request. Engine thread.</summary>
        internal void EndStream(SequenceStatus status, string? reason)
        {
            if (_streamTcs.Task.IsCompleted)
                return;
            _tokens.Writer.TryComplete();
            _streamTcs.TrySetResult(Build(status, reason));
        }

        internal void CompleteFinished()
        {
            if (!BeginTerminal())
                return;
            _tokens.Writer.TryComplete();
            InferenceCompletion completion = Build(Sequence.Status, Sequence.FinishReason);
            _streamTcs.TrySetResult(completion);
            _completionTcs.TrySetResult(completion);
        }

        internal void CompleteWithError(Exception ex)
        {
            if (!BeginTerminal())
                return;
            _tokens.Writer.TryComplete(ex);
            // A reply that had ended (EndStream) keeps its result: the step that failed after it was the forward only the
            // retained state needed.
            _streamTcs.TrySetException(ex);
            _completionTcs.TrySetException(ex);
            // A consumer reads one of the two (a reply's reader StreamCompletion, the engine's users Completion): the
            // other's failure is not left unobserved.
            Observe(_streamTcs.Task);
            Observe(_completionTcs.Task);
        }

        private static void Observe(Task task)
            => task.ContinueWith(static t => _ = t.Exception, CancellationToken.None,
                TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);

        internal void CompleteAborted()
        {
            if (!BeginTerminal())
                return;
            _tokens.Writer.TryComplete();
            InferenceCompletion completion = Build(SequenceStatus.FinishedAborted, "aborted");
            _streamTcs.TrySetResult(completion);
            _completionTcs.TrySetResult(completion);
        }

        private InferenceCompletion Build(SequenceStatus status, string? reason) => new()
        {
            Status = status,
            FinishReason = reason,
            OutputTokenCount = Sequence.OutputTokens.Count,
            PromptTokenCount = Sequence.PromptTokens.Count,
            PrefixCacheReusedTokens = Sequence.PrefixCacheReusedTokens,
            FirstTokenAt = Sequence.FirstTokenAt,
            SubmittedAt = Sequence.SubmittedAt,
            FinishedAt = DateTime.UtcNow,
            FirstTokenStreamedAt = _firstTokenStreamedAt,
            LastTokenStreamedAt = _lastTokenStreamedAt,
            PrefillElapsedTicks = _prefillElapsedTicks + Sequence.ReplayPrefillElapsedTicks,
            DecodeElapsedTicks = _decodeElapsedTicks + Sequence.ReplayDecodeElapsedTicks,
        };
    }

    public sealed class InferenceCompletion
    {
        public SequenceStatus Status { get; init; }
        public string? FinishReason { get; init; }
        public int PromptTokenCount { get; init; }
        public int OutputTokenCount { get; init; }
        public int PrefixCacheReusedTokens { get; init; }
        public DateTime? FirstTokenAt { get; init; }
        public DateTime SubmittedAt { get; init; }

        /// <summary>UTC time the engine worker finished (or aborted) the request: the end
        /// of decode. The request thread drains the token channel later, at whatever pace
        /// its client reads, so time measured from there includes a slow client. Null on a
        /// completion built outside the engine.</summary>
        public DateTime? FinishedAt { get; init; }

        /// <summary>UTC time the engine streamed the request's first token to <see cref="InferenceRequestHandle.Tokens"/>;
        /// null when it streamed none (an end of sequence first, or a completion built outside the engine).</summary>
        public DateTime? FirstTokenStreamedAt { get; init; }

        /// <summary>UTC time the engine streamed the request's last token. With <see cref="FirstTokenStreamedAt"/> it is the
        /// request's decode window as the engine served it (what llama.cpp's and Magnitude's servers report as
        /// <c>predicted_ms</c>: from the first output token to the last).</summary>
        public DateTime? LastTokenStreamedAt { get; init; }

        /// <summary>Prompt forward time in <see cref="System.Diagnostics.Stopwatch"/>
        /// ticks, including prompt replay after a cache restoration shortfall.
        /// Excludes prompt rendering, media encoding, scheduler waiting and
        /// cache bookkeeping. Shared batched forwards are divided equally among
        /// their sequences; these are compute durations, not request latency.</summary>
        public long PrefillElapsedTicks { get; init; }

        /// <summary>Decode forward time in <see cref="System.Diagnostics.Stopwatch"/>
        /// ticks, including speculative drafting/verification/replay and replay
        /// of generated tokens after a cache restoration shortfall. Each
        /// step is counted once regardless of how many tokens it emits. Shared
        /// batched forwards are divided equally among their sequences.</summary>
        public long DecodeElapsedTicks { get; init; }
    }
}
