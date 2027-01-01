// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Logging;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// Top-level inference engine that ties together the paged KV pool, the
    /// continuous-batching scheduler, and the batch executor. Owns a single
    /// dedicated worker thread that runs the step loop; clients enqueue
    /// requests via <see cref="SubmitRequest"/> and consume per-token output
    /// via the returned <see cref="InferenceRequestHandle"/>.
    ///
    /// The engine is the single coordination point for everything that needs
    /// the model's KV state, and request lifecycle is per-request rather than
    /// per-session.
    /// </summary>
    public sealed class InferenceEngine : IDisposable
    {
        private readonly IModelArchitecture _model;
        private readonly ILogger _logger;
        private readonly bool _stopRepetition;
        // One emitted token's bytes for ReasoningLoopDetector (engine thread only).
        private readonly List<byte> _loopBytes = new();
        private readonly int _nativeSlotContextLimit;
        // The model's context window (MAX_CONTEXT), or 0 when it advertises none. A request
        // must leave its prompt one token of room and stops generating where it ends.
        private readonly int _contextLimit;
        private readonly BlockPool _pool;
        private readonly ContinuousBatchScheduler _scheduler;
        private readonly BatchExecutor _executor;

        private readonly ConcurrentDictionary<string, InferenceRequestHandle> _handles = new();
        // SubmitRequest is callable from multiple client threads. Serialize the
        // short admission critical section so an in-flight RequestId is reserved
        // before another submit can construct/queue a replacement handle.
        private readonly object _submissionGate = new();
        private readonly Channel<EngineCommand> _commands = Channel.CreateUnbounded<EngineCommand>(
            new UnboundedChannelOptions { SingleReader = true, SingleWriter = false });
        private readonly Thread _worker;
        private readonly CancellationTokenSource _shutdownCts = new();
        private long _totalCompleted;
        private long _totalSubmitted;
        private long _totalStepsRun;
        private long _totalForwardTicks;
        private bool _disposed;

        // Tags of the per-step histograms, built once so recording a step allocates nothing.
        // The step kind says whether a step's duration is a prompt chunk, a batched decode, or
        // both; the values are TensorSharp's own (TelemetryAttributes.StepKind).
        private const string StepKindPrefill = "prefill";
        private const string StepKindDecode = "decode";
        private const string StepKindMixed = "mixed";
        private static readonly KeyValuePair<string, object?> s_prefillStepTag = new(Telemetry.TelemetryAttributes.StepKind, StepKindPrefill);
        private static readonly KeyValuePair<string, object?> s_decodeStepTag = new(Telemetry.TelemetryAttributes.StepKind, StepKindDecode);
        private static readonly KeyValuePair<string, object?> s_mixedStepTag = new(Telemetry.TelemetryAttributes.StepKind, StepKindMixed);
        private readonly KeyValuePair<string, object?> _architectureTag;

        // TENSORSHARP_OTEL_TRACE_STEPS: the step span, its link cap, and the one attribute only
        // it carries (a count, so it stays off the metrics).
        private const string StepSpanName = "inference.step";
        private const int MaxStepSpanLinks = 32;
        private const string ScheduledTokensAttribute = "tensorsharp.engine.scheduled_tokens";

        /// <summary>Whether the radix prefix cache serves this loaded model (prefix
        /// caching is on and the model implements the prefix-cache contract).</summary>
        public bool PrefixCacheActive => _executor.RadixPrefixCacheEnabled;

        public InferenceEngine(IModelArchitecture model, SchedulerConfig cfg, ILogger? logger = null)
        {
            _model = model ?? throw new ArgumentNullException(nameof(model));
            ArgumentNullException.ThrowIfNull(cfg);
            // TS_DUMP_LOGITS: an earlier run's vector must not survive a run that never samples.
            FirstTokenLogitsDump.ClearStaleOutputs();
            if (cfg.BlockSize <= 0) cfg = cfg.WithBlockSize(PreferredBlockSize(model));
            _logger = logger ?? NullLogger.Instance;
            _stopRepetition = cfg.StopRepetition;   // cfg is null-checked above
            _nativeSlotContextLimit = UsesNativeSequenceSlots(model) ? Math.Max(0, model.MaxContextLength) : 0;
            _contextLimit = Math.Max(0, model.MaxContextLength);
            // The same name the engine gauges use (TensorSharpMetrics.RegisterEngine).
            string? architecture = model.Config?.Architecture;
            _architectureTag = new(Telemetry.TelemetryAttributes.ModelArchitecture,
                string.IsNullOrEmpty(architecture) ? "unknown" : architecture);

            long blockBytes = ComputeBlockByteSize(model, cfg.BlockSize);
            int numBlocks = ResolveEffectiveNumBlocks(model, cfg, _logger);
            _pool = new BlockPool(numBlocks, cfg.BlockSize, blockBytes);
            _scheduler = new ContinuousBatchScheduler(cfg, _pool, logger,
                supportsCrossSequenceKvReuse: model.SupportsCrossSequenceKvReuse,
                requiresPerBlockCapture: model.RequiresPerBlockCapture)
            {
                TelemetryArchitecture = string.IsNullOrEmpty(architecture) ? "unknown" : architecture,
            };
            // Media rows that read rows after them bound where a prompt may be cut (IModelArchitecture.MediaStepPolicy); read
            // at every plan, as the model declares it then.
            _scheduler.SetMediaStepPolicy(() => model.MediaStepPolicy);
            if (model.MediaStepPolicy is { CutsAnywhere: false } mediaSteps)
                _logger.LogInformation(
                    "Prompts with media: no prefill step ends inside a group of media rows this model reads together " +
                    "({Policy}); a step that reaches such a group takes it whole, past the prefill chunk beside decode steps, " +
                    "so a request answers the same alone and beside others",
                    mediaSteps);
            if (model is IUnifiedBatchModel rounds)
            {
                _scheduler.SetSequenceRoundRows(() => rounds.SequenceRoundRows);
                _scheduler.SetSharedPromptStepRows(() => rounds.SharedPromptStepRows);
            }
            _scheduler.SetStepsAreShared(() => ExecutionPlanner.PlanAdmission(ExecutionCapabilities.ForAdmission(model), ExecutionOptions).Route
                == AdmissionRoute.Slots);
            int canonicalPrefill = (model as IBatchedSpeculativeTarget)?.CanonicalGreedyPrefillChunk ?? 0;
            int alonePrefill = (model as IUnifiedBatchModel)?.PromptStepsAloneChunk ?? 0;
            if (canonicalPrefill > 0)
            {
                _scheduler.SetCanonicalPrefillChunk(canonicalPrefill);
                _logger.LogInformation("Canonical prefill uses isolated chunks of up to {Tokens} tokens beside one-row greedy verification", _scheduler.CanonicalPrefillChunk);
            }
            else if (alonePrefill > 0)
            {
                // The model computes every prompt alone (IUnifiedBatchModel.PromptStepsAloneChunk): the same chunks for a lone
                // request and for one among others; the executor forwards each prompt chunk in a step of its own.
                _scheduler.SetCanonicalPrefillChunk(alonePrefill);
                _logger.LogInformation("Prompts run alone in chunks of up to {Tokens} tokens (row-invariant steps)", _scheduler.CanonicalPrefillChunk);
            }
            else
                AttachSoloPrefillPolicy(model, cfg, _scheduler, _logger);
            _executor = new BatchExecutor(model, _pool, _scheduler, logger);
            // A verify window ends where the sequence's blocks do: the scheduler takes its blocks ahead of time where some are free.
            _scheduler.SetVerifyRowsPolicy(_executor.VerifyRowsOf);
            if (cfg.ExecutionOptions is { } explicitOptions)
                _executor.OptionsSource = ExecutionOptionsSource.Fixed(explicitOptions);
            _executor.InitializeRadixCache(cfg);
            // A prompt a step finished before the step's verify windows ran streams its first token then.
            _executor.PromptFinished = seq =>
            {
                if (HandleOf(seq) is { } handle)
                    PublishEarlyFirstToken(seq, handle);
            };
            // A plain decode token is streamed, and one that ends its request ends its stream, before the step forwards it.
            _executor.DecodeTokenDrawn = StreamAhead;
            // So admission can say WHY a turn reused nothing.
            _scheduler.AttachReuseDiagnostics(() => _executor.LastFusedContinuationDeclineReason);
            // Shared-prefix checkpoints: end a prefill chunk exactly where the chat
            // layer says the shared prompt ends, so the executor can copy the model's
            // state there and start every later new chat from that copy.
            if (_executor.PrefixCheckpointsSupported)
            {
                _scheduler.EnablePrefixCheckpoints();
                if (model is ISoloPrefillBudgetModel { CheckpointGapTokens: > 0 } gapModel)
                {
                    _scheduler.SetCheckpointGapTokens(gapModel.CheckpointGapTokens);
                    _logger.LogInformation(
                        "Shared-prefix checkpoint boundaries at most {Tokens} tokens past a reused prefix do not end a " +
                        "prefill step (the model's forward pass costs more than those tokens save a later request)",
                        gapModel.CheckpointGapTokens);
                }
            }

            // One-time capability report: which execution paths are statically
            // available for this model+backend under the current configuration,
            // and why the unavailable ones are unavailable. Per-step routing
            // (selected path, fallback chain, rejection reasons) is logged by
            // BatchExecutor whenever the plan changes.
            _logger.LogInformation(
                "InferenceEngine[{Arch}] execution capability report:\n{Report}",
                model.Config?.Architecture ?? "model",
                ExecutionPlanner.BuildCapabilityReport(
                    ExecutionCapabilities.FromModel(model),
                    _executor.StepOptions,
                    cfg));

            _worker = new Thread(WorkerLoop)
            {
                IsBackground = true,
                Name = $"TensorSharp.InferenceEngine[{model.Config?.Architecture ?? "model"}]",
            };
            _worker.Start();
            // The engine gauges (running, waiting, steps, KV blocks) read the counters above at
            // collection time; registering costs nothing when telemetry is off.
            Telemetry.TensorSharpMetrics.RegisterEngine(this, model.Config?.Architecture);
        }

        public IModelArchitecture Model => _model;

        /// <summary>The execution options of the engine's current step (D04: one snapshot a step).</summary>
        public ExecutionOptions ExecutionOptions => _executor.StepOptions;

        /// <summary>The version of <see cref="ExecutionOptions"/>: it changes at the step boundary where new options took
        /// effect.</summary>
        public long ExecutionOptionsVersion => _executor.OptionsSource.Version;

        /// <summary>Replaces the engine's execution options from its next step boundary on (the step running now keeps the
        /// snapshot it began with), and stops following the environment's TS_* overrides.</summary>
        public void UpdateExecutionOptions(ExecutionOptions options) => _executor.OptionsSource.Update(options);
        public BlockPoolStats PoolStats => _pool.GetStats();

        /// <summary>The model's slot and graph counters, when it keeps sequence slots of its own
        /// (read by <see cref="Telemetry.TensorSharpMetrics"/>).</summary>
        internal Telemetry.IServingTelemetrySource? ServingTelemetrySource => _model as Telemetry.IServingTelemetrySource;
        /// <summary>The block pool itself, for tests that inspect its slabs.</summary>
        internal BlockPool Pool => _pool;
        /// <summary>The radix prefix cache, or null when it does not serve this model.</summary>
        internal PrefixCache.PrefixCacheCoordinator? RadixCache => _executor.RadixCache;

        /// <summary>Tests: the executor's batched verifies (<see cref="BatchExecutor.SpecVerifyObserverForTests"/>).</summary>
        internal Action<BatchedVerifyRecord>? SpecVerifyObserverForTests
        {
            get => _executor.SpecVerifyObserverForTests;
            set => _executor.SpecVerifyObserverForTests = value;
        }
        public long TotalCompleted => Interlocked.Read(ref _totalCompleted);
        public long TotalSubmitted => Interlocked.Read(ref _totalSubmitted);
        public long TotalStepsRun => Interlocked.Read(ref _totalStepsRun);
        public TimeSpan TotalForwardTime => TimeSpan.FromMilliseconds(
            (double)Interlocked.Read(ref _totalForwardTicks) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
        public int RunningCount => _scheduler.RunningCount;
        public int WaitingCount => _scheduler.WaitingCount;

        /// <summary>
        /// Whether the step loop may run right now, or null for "always".
        ///
        /// <para>
        /// Consulted on the worker thread between two steps. A closed gate parks the loop
        /// there, once what the last step left queued for the GPU has run
        /// (<see cref="IUnifiedBatchModel.FinishQueuedWork"/>): no command buffer is in flight,
        /// nothing is scheduled, nothing is submitted to the GPU, and the sequences keep
        /// their place and their cache until it opens. It exists for iOS, where an app
        /// that is not frontmost may not submit GPU work and ggml-metal treats a refused
        /// command buffer as terminal — but nothing here knows that; a host that never
        /// closes it pays one volatile read per step. See <see cref="ComputeGate"/>.
        /// </para>
        /// <para>
        /// The engine cannot enforce this by being pulled less: tokens go out through an
        /// unbounded channel and the loop runs whether or not anyone reads them, which is
        /// what makes a reader that walks away harmless — and is also exactly why a
        /// reader that merely stops reading cannot stop the GPU.
        /// </para>
        /// </summary>
        public ComputeGate? ComputeGate
        {
            get => Volatile.Read(ref _computeGate);
            set => Volatile.Write(ref _computeGate, value);
        }

        private ComputeGate? _computeGate;
        private long _stepsHeldByGate;

        /// <summary>
        /// Where shared-prefix checkpoints outlive the process, or null for nowhere;
        /// forwarded to the executor, which reads it on its own thread. See
        /// <see cref="IPrefixCheckpointStore"/>.
        /// </summary>
        public IPrefixCheckpointStore? PrefixCheckpointStore
        {
            get => _executor.PrefixCheckpointStore;
            set => _executor.PrefixCheckpointStore = value;
        }

        /// <summary>Write the checkpoints <see cref="PrefixCheckpointStore"/> does not hold yet, and wait for the
        /// writes: they otherwise run while no request does (<see cref="RunIdleWork"/>), on hosts with memory to
        /// spare in the background.</summary>
        public void FlushPrefixCheckpointSaves()
        {
            lock (_model.GpuComputeLock)
                _executor.RadixCache?.FlushPendingSaves();
        }

        /// <summary>
        /// How many times the step loop was actually held by a closed
        /// <see cref="ComputeGate"/>. Zero on any host that never closes it; a check
        /// reads it to prove the loop parked rather than merely that the gate closed.
        /// </summary>
        public long StepsHeldByGate => Interlocked.Read(ref _stepsHeldByGate);

        /// <summary>Each step's schedule, on the engine's thread before the step runs (tests).</summary>
        internal Action<SchedulerOutput>? ScheduledForTests { get; set; }

        /// <summary>Tests: what a step is said to have taken, in milliseconds, in place of its measured time: the scheduler sizes and
        /// ends its steps by it.</summary>
        internal Func<SchedulerOutput, double>? StepTimeForTests { get; set; }

        /// <summary>The engine's step executor (tests).</summary>
        internal BatchExecutor ExecutorForTests => _executor;

        /// <summary>Tests: the engine's scheduler (its step plan's seams).</summary>
        internal ContinuousBatchScheduler SchedulerForTests => _scheduler;

        // Requests being prepared for submission (BeginPreparation), and the signal each one's end raises.
        private int _preparing;
        private readonly ManualResetEventSlim _preparationEnded = new(false);

        /// <summary>The longest an idle engine holds its first step for requests still being prepared
        /// (<see cref="BeginPreparation"/>).</summary>
        internal static readonly TimeSpan DefaultPreparationWait = TimeSpan.FromMilliseconds(20);

        /// <summary><see cref="DefaultPreparationWait"/>, settable for tests.</summary>
        internal TimeSpan PreparationWait { get; set; } = DefaultPreparationWait;

        /// <summary>Steps an idle engine held for requests still being prepared (tests).</summary>
        internal long StepsHeldForPreparation => Interlocked.Read(ref _stepsHeldForPreparation);
        private long _stepsHeldForPreparation;

        /// <summary>
        /// A request is being prepared for this engine (its prompt rendered and tokenized): dispose the result once it was
        /// submitted (<see cref="SubmitRequest"/>) or abandoned. While any request is, an engine with nothing running holds
        /// the step that would start the requests already submitted until those being prepared were submitted too (at most
        /// <see cref="PreparationWait"/>), so requests that arrive together prefill in one step. Started at the first
        /// submission, four Qwen3.8-27B conversations sent together (all submitted within 0.4 ms) prefilled in two steps, the
        /// first taking one, two or three of them, and the others' first tokens waited for that step whole: up to 0.21 s, where
        /// one step of all four gives every one of them its first token by 0.16 s (an RTX PRO 6000 slice). A lone request ends
        /// its own preparation when it is submitted, so it never waits.
        /// </summary>
        /// <param name="isLive">Somebody speaks with the model and hears the answer: no step begins before the request is submitted, whatever else runs
        /// (at most <see cref="LivePreparationWait"/>). It needs the device itself, to hear what was said, and a step that began meanwhile would
        /// hold it up twice: before that, and again before its own first one.</param>
        public IDisposable BeginPreparation(bool isLive = false)
        {
            var scope = new PreparationScope(this, isLive);
            if (isLive)
                lock (_livePreparations) _livePreparations.Add(scope);
            Interlocked.Increment(ref _preparing);
            return scope;
        }

        private sealed class PreparationScope(InferenceEngine engine, bool isLive) : IDisposable
        {
            private int _ended;

            /// <summary>For how long steps have waited for it (the engine's thread).</summary>
            public TimeSpan Held { get; set; }

            public void Dispose()
            {
                if (Interlocked.Exchange(ref _ended, 1) != 0) return;
                if (isLive)
                    lock (engine._livePreparations) engine._livePreparations.Remove(this);
                Interlocked.Decrement(ref engine._preparing);
                engine._preparationEnded.Set();
            }
        }

        private readonly List<PreparationScope> _livePreparations = new();

        /// <summary>The longest that steps wait for one request of a live conversation (<see cref="BeginPreparation"/>).</summary>
        internal static readonly TimeSpan DefaultLivePreparationWait = TimeSpan.FromMilliseconds(250);

        /// <summary><see cref="DefaultLivePreparationWait"/>, settable for tests.</summary>
        internal TimeSpan LivePreparationWait { get; set; } = DefaultLivePreparationWait;

        /// <summary>Wait until the live requests being prepared (<see cref="BeginPreparation"/>) are submitted, and take the commands that did it, so
        /// the next step is theirs.</summary>
        private void AwaitLivePreparations()
        {
            bool waited = false;
            while (!_shutdownCts.IsCancellationRequested)
            {
                _preparationEnded.Reset();
                PreparationScope[] pending;
                lock (_livePreparations) pending = _livePreparations.FindAll(scope => scope.Held < LivePreparationWait).ToArray();
                if (pending.Length == 0) break;
                waited = true;
                long started = System.Diagnostics.Stopwatch.GetTimestamp();
                _preparationEnded.Wait(LivePreparationWait - pending.Min(scope => scope.Held));
                TimeSpan held = System.Diagnostics.Stopwatch.GetElapsedTime(started);
                foreach (PreparationScope scope in pending) scope.Held += held;
            }
            if (waited) DrainCommands();
        }

        /// <summary>The voice of an answer that has just ended (<see cref="SequenceState.IsWaitedFor"/>).</summary>
        private Func<bool>? _lastWords;

        /// <summary>The longest that a step waits for the voice of an answer that has ended.</summary>
        internal TimeSpan LastWordsWait { get; set; } = TimeSpan.FromMilliseconds(20);

        /// <summary>An answer has ended whose voice has next to nothing left to say. It learns only now that it may say the last words, or gets more to say
        /// from its writer, and the next step may be a long one of somebody else's: that one waits until the voice asks for the device, or until
        /// something is submitted.</summary>
        private void AwaitLastWords()
        {
            if (Interlocked.Exchange(ref _lastWords, null) is not { } isWaitedFor) return;
            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            while (isWaitedFor() && !_commands.Reader.TryPeek(out _) && GpuLockWaiters.Count(_model.GpuComputeLock) == 0
                && System.Diagnostics.Stopwatch.GetElapsedTime(started) < LastWordsWait)
                Thread.Sleep(1);
            DrainCommands();
        }

        /// <summary>Whether somebody is in a live conversation with the model: no prompt's step then holds the engine for longer than about a quarter
        /// of a second (<see cref="ContinuousBatchScheduler.KeepsStepsShort"/>).</summary>
        public bool IsInConversation
        {
            get => Volatile.Read(ref _inConversation);
            set => Volatile.Write(ref _inConversation, value);
        }

        private bool _inConversation;

        /// <summary>
        /// With nothing running, wait (at most <see cref="PreparationWait"/>) until no request is being prepared, then take the
        /// commands their submissions queued, so the next step admits them with the requests already waiting. Running requests
        /// are never held: requests arriving beside them join at the next step boundary.
        /// </summary>
        private void AwaitPreparedSubmissions()
        {
            if (Volatile.Read(ref _preparing) <= 0 || _scheduler.RunningCount > 0 || PreparationWait <= TimeSpan.Zero) return;
            Interlocked.Increment(ref _stepsHeldForPreparation);
            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            while (Volatile.Read(ref _preparing) > 0 && !_shutdownCts.IsCancellationRequested)
            {
                _preparationEnded.Reset();
                if (Volatile.Read(ref _preparing) <= 0) break;
                TimeSpan left = PreparationWait - System.Diagnostics.Stopwatch.GetElapsedTime(started);
                if (left <= TimeSpan.Zero) break;
                _preparationEnded.Wait(left);
            }
            DrainCommands();
        }

        /// <summary>Apply every queued command, under one hold of the GPU compute lock: commands release model state
        /// (an abort) and must not run beside a media encoder. One hold rather than one per command, so a burst of
        /// commands does not re-take the lock again and again past a thread waiting for it.</summary>
        private void DrainCommands()
        {
            if (!_commands.Reader.TryPeek(out _))
                return;
            lock (_model.GpuComputeLock)
            {
                while (_commands.Reader.TryRead(out var cmd))
                    ApplyCommand(cmd);
            }
        }

        /// <summary>
        /// Before the worker takes the GPU compute lock for a step (or an idle slice): while another thread is registered as
        /// waiting for it (<see cref="GpuLockWaiters"/>: a request preparing its media), let that thread take it first, for
        /// at most the executor's <see cref="BatchExecutor.MaxYieldToPreparation"/>. It must happen here, with the lock not
        /// held: the step holds the lock from admission to the state it commits, and the executor's own yield inside it
        /// (taken re-entrantly) could only spin out the whole budget while the waiter stayed shut out.
        /// </summary>
        private void YieldToGpuLockWaiters()
            => GpuLockWaiters.YieldToWaiters(_model.GpuComputeLock, _executor.MaxYieldToPreparation);

        /// <summary>Idle slices the model ran (tests).</summary>
        internal long IdleSlicesRun => Interlocked.Read(ref _idleSlicesRun);
        private long _idleSlicesRun;

        /// <summary>
        /// Nothing to run: the model's idle work (<see cref="IUnifiedBatchModel.RunIdleSlice"/>), then the files of the prefix
        /// checkpoints taken since (<see cref="PrefixCache.PrefixCacheCoordinator.SaveNextPiece"/>), a slice at a time while no
        /// command has arrived, so a request that arrives meanwhile waits for one slice at most. Not while the host has closed
        /// the compute gate.
        /// </summary>
        private void RunIdleWork()
        {
            var unified = _model as IUnifiedBatchModel;
            if (unified is { SupportsUnifiedBatching: false }) unified = null;
            while (!_shutdownCts.IsCancellationRequested && !_commands.Reader.TryPeek(out _)
                   && Volatile.Read(ref _computeGate) is not { IsOpen: false })
            {
                bool more;
                // Idle work may run the model's steps: logits a lone step lent a request become its own first.
                _executor.ReclaimLentLogits();
                // Slice after slice re-takes the lock: a request preparing its media goes first.
                YieldToGpuLockWaiters();
                try
                {
                    lock (_model.GpuComputeLock)
                        more = unified?.RunIdleSlice() == true || _executor.RadixCache?.SaveNextPiece() == true;
                }
                catch (Exception ex)
                {
                    // No request waits for it, and one that needs the device meets the failure itself, as its own error. Thrown on, it
                    // ended the worker thread, and the process with it.
                    _logger.LogError(ex, "The work done between requests failed; it goes on after the next one.");
                    return;
                }
                Interlocked.Increment(ref _idleSlicesRun);
                if (!more) return;
            }
        }

        private void ReleaseHeldOverShortage(PrefixCache.PrefixCacheCoordinator cache)
        {
            try
            {
                lock (_model.GpuComputeLock)
                    cache.ReleaseHeldOverShortage();
            }
            catch (Exception ex)
            {
                // (As in RunIdleWork: no request waits for it.)
                _logger.LogError(ex, "What the prefix cache held over a shortage of memory could not be released while nothing ran.");
            }
        }

        /// <summary>No step follows soon, so nothing goes ahead of what the last one left queued for the device, and a host
        /// that takes the GPU away (<see cref="ComputeGate"/>) must not find it still to be submitted.</summary>
        private void FinishQueuedWork()
        {
            if (_model is not IUnifiedBatchModel unified) return;
            try
            {
                lock (_model.GpuComputeLock)
                    unified.FinishQueuedWork();
            }
            catch (Exception ex)
            {
                // (As in RunIdleWork: every reply is out, and the next request that uses the device is told.)
                _logger.LogError(ex, "The device did not finish what the last step had left queued for it.");
            }
        }

        /// <summary>Submit a sequence for inference. Returns immediately with a
        /// handle whose <see cref="InferenceRequestHandle.Tokens"/> channel
        /// streams sampled tokens.</summary>
        public InferenceRequestHandle SubmitRequest(SequenceState seq, CancellationToken ct = default)
        {
            if (seq == null) throw new ArgumentNullException(nameof(seq));
            // A request whose slots a driver chooses (speech output) runs only on the unified runtime's row I/O.
            if (seq.StepDriver != null && _model is not IUnifiedBatchModel { SupportsUnifiedBatching: true, SupportsUnifiedRowIO: true })
                throw new NotSupportedException(
                    $"{_model.Config?.Architecture ?? "The model"}: this request's output (speech) needs decode steps whose input is an " +
                    "embedding row and whose output is the final hidden row, which only the unified runtime's slot steps provide; " +
                    "this load does not run them (a multi-node pipeline, or a model off the shared runtime).");
            if (_model is IReplyTokenPolicy policy && policy.SuppressedReplyTokens(seq.StepDriver != null) is { Count: > 0 } suppressed)
                seq.SuppressedTokens = seq.SuppressedTokens is { Count: > 0 } own ? own.Union(suppressed).ToArray() : suppressed;
            lock (_submissionGate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_handles.ContainsKey(seq.RequestId))
                {
                    throw new InvalidOperationException(
                        $"Sequence {seq.RequestId} is already submitted.");
                }

                var handle = new InferenceRequestHandle(seq, ct);
                if (ct.IsCancellationRequested)
                {
                    // Cancelled before it was submitted: it is never published or queued, so no step
                    // forwards it and nothing (a slot, pages, prefix-cache bookkeeping) is created
                    // for it. Registering the token first used to queue its abort ahead of its
                    // submission; the worker found nothing to abort, then scheduled the request.
                    seq.Status = SequenceStatus.FinishedAborted;
                    seq.FinishReason = "aborted";
                    Interlocked.Increment(ref _totalSubmitted);
                    handle.CompleteAborted();
                    return handle;
                }

                if (!_handles.TryAdd(seq.RequestId, handle))
                {
                    // All submitters take _submissionGate, so this is defensive
                    // against a future registry writer outside this method.
                    var ex = new InvalidOperationException(
                        $"Sequence {seq.RequestId} is already submitted.");
                    handle.CompleteWithError(ex);
                    throw ex;
                }

                SubmissionPublishedForTests?.Invoke(handle);
                if (!_commands.Writer.TryWrite(new EngineCommand
                    {
                        Kind = EngineCommandKind.Submit,
                        Handle = handle,
                    }))
                {
                    TryRetire(handle);
                    var ex = new ObjectDisposedException(nameof(InferenceEngine));
                    handle.CompleteWithError(ex);
                    throw ex;
                }

                Interlocked.Increment(ref _totalSubmitted);
                // Only now, behind the queued submission: a cancellation from here on aborts this
                // handle. One that happened since the check above runs the callback right here;
                // the worker also sees it at admission and never schedules the request.
                handle.RegisterCancellation(this);
                return handle;
            }
        }

        /// <summary>Tests: runs inside <see cref="SubmitRequest"/> once the handle is published and
        /// before its submission is queued, so a test can cancel or abort it at exactly that point.</summary>
        internal Action<InferenceRequestHandle>? SubmissionPublishedForTests { get; set; }

        /// <summary>Cancel the request that currently carries <paramref name="requestId"/>, if any.
        /// Idempotent. The submission is resolved now, so a request submitted later under the same
        /// ID is not affected.</summary>
        public void Abort(string requestId)
        {
            if (requestId != null && _handles.TryGetValue(requestId, out var handle))
                Abort(handle);
        }

        /// <summary>Cancel the submission <paramref name="handle"/> stands for. Idempotent, and a
        /// no-op once that submission has finished, even if another request now carries its ID.</summary>
        public void Abort(InferenceRequestHandle handle)
        {
            ArgumentNullException.ThrowIfNull(handle);
            if (handle.Completion.IsCompleted)
                return;
            _commands.Writer.TryWrite(new EngineCommand
            {
                Kind = EngineCommandKind.Abort,
                Handle = handle,
            });
        }

        /// <summary>Whether <paramref name="handle"/> is the submission the engine currently serves
        /// under its request ID: not finished, and not replaced by a later submission of that ID.</summary>
        private bool IsLive(InferenceRequestHandle handle)
            => _handles.TryGetValue(handle.RequestId, out var current) && ReferenceEquals(current, handle);

        /// <summary>The live handle of a sequence the scheduler runs, or null. The handle must be the
        /// one that submitted this very sequence, so state that outlived its request is never
        /// attributed to a later submission of the same ID.</summary>
        private InferenceRequestHandle? HandleOf(SequenceState seq)
            => _handles.TryGetValue(seq.RequestId, out var handle) && ReferenceEquals(handle.Sequence, seq) ? handle : null;

        /// <summary>Removes <paramref name="handle"/> from the registry; true when this call removed it,
        /// which makes the caller the one to give it its terminal result. Removed before it is
        /// completed, so a caller that resubmits the ID when the completion arrives never finds the
        /// finished submission still registered.</summary>
        private bool TryRetire([NotNullWhen(true)] InferenceRequestHandle? handle)
        {
            if (handle == null || !_handles.TryRemove(new KeyValuePair<string, InferenceRequestHandle>(handle.RequestId, handle))) return false;
            if (handle.Sequence.IsWaitedFor is { } isWaitedFor) Volatile.Write(ref _lastWords, isWaitedFor);
            return true;
        }

        /// <summary>Ends a published submission the scheduler never received: nothing ran or was
        /// reserved for it, so there is no state to release.</summary>
        private void AbortUnadmitted(InferenceRequestHandle handle)
        {
            handle.Sequence.Status = SequenceStatus.FinishedAborted;
            handle.Sequence.FinishReason = "aborted";
            if (TryRetire(handle))
                handle.CompleteAborted();
        }

        /// <summary>
        /// Release memory that only serves the next request's speed (retained
        /// conversation holders beyond the newest, parked per-request holders, pooled
        /// host buffers). Queued like an abort and applied on the engine thread between
        /// steps, because those buffers belong to the model and a forward may be reading
        /// them right now. Safe to call at any time; a no-op after disposal.
        /// </summary>
        public void TrimIdleMemory()
        {
            _commands.Writer.TryWrite(new EngineCommand { Kind = EngineCommandKind.Trim });
        }

        /// <summary>
        /// The conversation of <paramref name="cacheScope"/> (<see cref="SequenceState.CacheScope"/>) is over for good: the states
        /// kept for its next turn are released, with the last of its requests where some still run. Queued like a trim and applied
        /// on the engine thread between steps. Safe to call at any time; a no-op after disposal.
        /// </summary>
        public void EndConversation(string cacheScope)
        {
            ArgumentException.ThrowIfNullOrEmpty(cacheScope);
            _commands.Writer.TryWrite(new EngineCommand { Kind = EngineCommandKind.EndConversation, Scope = cacheScope });
        }

        /// <summary>
        /// Switch the speculation policy for every step from now on - what a settings
        /// switch does while a model is loaded, instead of waiting for the next load.
        /// Queued like a trim and applied on the engine thread between steps; the
        /// executor drops its armed contexts and re-arms under the new policy on the
        /// next turn. Safe to call at any time; a no-op after disposal.
        /// </summary>
        public void UpdateSpeculation(SpeculationOptions options)
        {
            _commands.Writer.TryWrite(new EngineCommand
            {
                Kind = EngineCommandKind.Speculation,
                Speculation = options ?? SpeculationOptions.Disabled,
            });
        }

        /// <summary>
        /// Release the model's copy of every retired request adapter (see
        /// <see cref="IRequestAdapter.IsRetired"/>) that no request in flight still runs with;
        /// the rest go as their last request finishes. Queued like a trim and applied on the
        /// engine thread between steps, because a step may be reading the adapter's factors
        /// right now. Safe to call at any time. Returns false once the engine has shut down,
        /// when nothing it ran is left to finish.
        /// </summary>
        public bool ReleaseRetiredAdapters()
            => _commands.Writer.TryWrite(new EngineCommand { Kind = EngineCommandKind.ReleaseAdapters });

        /// <summary>
        /// Completes once the engine thread has finished the step it is in, including that step's
        /// post-step bookkeeping. A request's completion is signalled while its step is still
        /// finishing: the state it leaves for the next turn is kept (and a memory deficit relieved)
        /// right after, on the engine thread. A request submitted next is queued behind that
        /// bookkeeping, so serving never sees the gap, but a caller that reads the prefix cache or
        /// the model from another thread does. Queued like a trim; completes at once after shutdown.
        /// </summary>
        internal Task WhenStepSettledAsync()
        {
            var settled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            if (!_commands.Writer.TryWrite(new EngineCommand { Kind = EngineCommandKind.Barrier, Settled = settled }))
                settled.TrySetResult();
            return settled.Task;
        }

        /// <summary>How many submitted, unfinished requests run with an adapter that
        /// <paramref name="match"/> accepts. Safe from any thread.</summary>
        public int CountInFlightRequests(Func<IRequestAdapter, bool> match)
        {
            ArgumentNullException.ThrowIfNull(match);
            int count = 0;
            foreach (var entry in _handles)
            {
                if (entry.Value.Sequence.Adapter is { } adapter && match(adapter))
                    count++;
            }
            return count;
        }

        public void Dispose()
        {
            lock (_submissionGate)
            {
                if (_disposed) return;
                _disposed = true;
                _shutdownCts.Cancel();
                _preparationEnded.Set();
                _commands.Writer.TryComplete();
            }
            // Wait for the worker to actually leave its step. The caller is about to
            // free the model's buffers and, on a recovery, the GPU backend itself; a
            // worker still inside a graph compute when that happens is a use-after-free
            // in a kernel, not an error. A step is bounded (one decode, or one prefill
            // chunk), so this returns; the cap only stops a wedged native call from
            // holding a shutdown forever. A worker parked on the compute gate leaves at
            // once, because the gate wait uses the shutdown token.
            if (_worker.IsAlive && Thread.CurrentThread != _worker)
            {
                bool left;
                try { left = _worker.Join(TimeSpan.FromSeconds(60)); } catch { left = true; }
                if (!left)
                    _logger.LogWarning("InferenceEngine worker did not leave its step within 60s of shutdown; releasing anyway");
            }
            // Only now: a step that was running when Dispose began has counted itself in
            // TotalStepsRun and TotalForwardTime (and the step histograms), and unregistering
            // folds those totals into the retired ones, so the step counters match the histograms.
            // Before the resources below are freed, so a metrics collection never reads them.
            Telemetry.TensorSharpMetrics.UnregisterEngine(this);
            // Nobody is going to finish these now. A consumer awaiting one of them --
            // another conversation's turn, on a phone -- would otherwise wait forever.
            var abandoned = new ObjectDisposedException(nameof(InferenceEngine),
                "The inference engine was shut down while this request was in flight.");
            foreach (var entry in _handles)
            {
                if (_handles.TryRemove(entry.Key, out var handle))
                    handle.CompleteWithError(abandoned);
            }
            // A barrier queued behind the last step has nothing left to wait for.
            while (_commands.Reader.TryRead(out var pending))
                pending.Settled?.TrySetResult();
            if (!_worker.IsAlive)
            {
                lock (_model.GpuComputeLock)
                {
                    foreach (var sequence in _scheduler.GetInFlightSequencesSnapshot())
                    {
                        _scheduler.Abort(sequence.RequestId);
                        NotifyReleasedSequence(_model as IBatchedPagedModel, sequence.RequestId,
                            seen: null, retainFusedCache: false);
                    }
                    _executor.Reset();
                    _executor.RadixCache?.Detach();
                }
            }
        }

        private void WorkerLoop()
        {
            // Thread.Start flowed the ExecutionContext of whichever request lazily built the
            // engine, and the engine serves every request, so nothing it traces should inherit
            // that request's span. (UnsafeStart would also drop the inherited logging scope and
            // change what the engine's log lines print.)
            System.Diagnostics.Activity.Current = null;
            Telemetry.TelemetryContext.Clear();
            var sw = new System.Diagnostics.Stopwatch();
            while (!_shutdownCts.IsCancellationRequested)
            {
                // Drain queued commands (non-blocking).
                DrainCommands();

                // A retired adapter's factors go once its last request has left (finished,
                // failed or aborted); base-only traffic never sets the flag.
                if (_adapterSweepPending)
                {
                    lock (_model.GpuComputeLock)
                        SweepRetiredAdapters();
                }

                // If there's nothing in flight, block on command channel.
                if (_scheduler.RunningCount == 0 && _scheduler.WaitingCount == 0)
                {
                    if (!_commands.Reader.TryPeek(out _)) FinishQueuedWork();
                    RunIdleWork();
                    try
                    {
                        // Wait for at least one command to arrive.
                        Task<bool> command = _commands.Reader.WaitToReadAsync(_shutdownCts.Token).AsTask();
                        // What the prefix cache holds over a shortage of memory for turns expected within moments goes when none came.
                        if (_executor.RadixCache is { HoldsOverShortage: true } cache
                            && Task.WaitAny([command], cache.LiveConversationMs) < 0
                            && Volatile.Read(ref _computeGate) is not { IsOpen: false })
                            ReleaseHeldOverShortage(cache);
                        if (!command.GetAwaiter().GetResult())
                            break;
                    }
                    catch (OperationCanceledException) { break; }
                    continue;
                }

                // Not while the host says the GPU is not ours. Between steps, and behind
                // what the last one left queued, so no command buffer is in flight when
                // the loop parks; and BEFORE Schedule,
                // so nothing is admitted or preempted on the strength of a step that is
                // not about to run. Commands that queue while the loop is held (an Abort,
                // a Submit) are drained at the top of the next pass, before the step they
                // would have changed.
                if (Volatile.Read(ref _computeGate) is ComputeGate gate && !gate.IsOpen)
                {
                    FinishQueuedWork();
                    Interlocked.Increment(ref _stepsHeldByGate);
                    try { gate.Wait(_shutdownCts.Token); }
                    catch (OperationCanceledException) { break; }
                    continue;
                }

                AwaitPreparedSubmissions();
                AwaitLastWords();
                AwaitLivePreparations();

                // A thread waiting for the GPU lock (media preparation) takes it now, between
                // steps, before this step's admission and forward: the step below holds the lock
                // throughout, so nobody gets in until it ends. (A thread that works in rounds
                // beside this one, a speech decoder's, gets one round in and then waits for the step.)
                GpuLockWaiters.StepDue(_model.GpuComputeLock);
                YieldToGpuLockWaiters();

                // Admission materializes model payloads, and completion captures them.
                // They share the same compute gate as forwarding and media encoders.
                lock (_model.GpuComputeLock)
                {
                    GpuLockWaiters.StepBegun(_model.GpuComputeLock);

                    // Run one scheduler step.
                    sw.Restart();
                    SchedulerOutput? output = null;
                    List<SequenceStepResult> results;
                    try
                    {
                        // The step boundary: the execution options this step's admission, plan, executor and prefix cache
                        // read (one version for the whole step; an UpdateExecutionOptions takes effect here).
                        _executor.BeginStep();
                        _scheduler.KeepsStepsShort = IsInConversation;
                        output = _scheduler.Schedule();
                        ScheduledForTests?.Invoke(output);
                    }
                    catch (Exception ex)
                    {
                        FailStepSequences(ex, output, "scheduler");
                        continue;
                    }

                    // A request that resolved an adapter before it was unloaded binds it
                    // again for its own steps; sweep it once that request is done.
                    if (output.Adapter is { IsRetired: true })
                        _adapterSweepPending = true;

                    if (output.IsEmpty)
                    {
                        // A preemption may have happened while trying to make room.
                        // Release its model-owned state even though no forward pass
                        // was produced this iteration.
                        NotifyReleasedSequences(output);

                        // A non-empty running set cannot become schedulable without
                        // completing a step or freeing blocks. If Schedule returned
                        // no work, neither can happen: continuing would busy-spin the
                        // worker forever with an open client stream and an idle GPU.
                        // Schedule may need more than one pass to preempt enough
                        // small victims for a large allocation. A preemption is
                        // real progress even if this pass produced no forward work.
                        if (_scheduler.RunningCount > 0
                            && output.PreemptedRequestIds.Count == 0)
                            FailStalledSequences();
                        continue;
                    }

                    PublishResumedFirstTokens(output);
                    try
                    {
                        results = _executor.ExecuteStep(output);
                        if (_scheduler.StepIsWaitedFor) (_model as IUnifiedBatchModel)?.FinishQueuedWork();
                        GpuLockWaiters.StepEnded(_model.GpuComputeLock);
                    }
                    catch (Exception ex)
                    {
                        FailStepSequences(ex, output, "executor");
                        continue;
                    }

                    long stepTicks = sw.ElapsedTicks;
                    Interlocked.Increment(ref _totalStepsRun);
                    Interlocked.Add(ref _totalForwardTicks, stepTicks);
                    _scheduler.NoteStepTime(output, StepTimeForTests?.Invoke(output) ?? stepTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency, BatchExecutor.NothingRan(results),
                        BatchExecutor.AnAnswerLacksRoom(results));
                    RecordStepMetrics(output, stepTicks);
                    RecordInterTokenLatency(results, output);

                    // Post-step: emit tokens, detect stop conditions, finish sequences.
                    ApplyResults(results, output);
                    if (results.Exists(result => result.IsNoOp || result.SlotUnavailable))
                        _scheduler.TakeBackWhatWaitersHold(output, _executor.HandBackAdoptedState,
                            results.Find(result => result.IsNoOp && !result.SlotUnavailable)?.Sequence);

                    // Notify the model about sequences whose per-request state can
                    // now be reclaimed (finished, preempted, errored). Hybrid
                    // models (Nemotron-H, Qwen 3.5) allocate Mamba2 / GatedDeltaNet
                    // recurrent-state slots keyed by RequestId; without this
                    // notification the slot pool grows unbounded and slot indices
                    // get reused incorrectly across abandoned sequences.
                    NotifyReleasedSequences(output);

                    // The optional step span is built here, from the step's measured times
                    // and after its tokens went out, so the step itself pays nothing for it.
                    // A listener check first: TraceSteps may read the environment.
                    if (Telemetry.TensorSharpTelemetry.Inference.HasListeners() && Telemetry.TensorSharpTelemetry.TraceSteps)
                        TraceStep(output, stepTicks, sw.ElapsedTicks);

                    // The step observer (device-memory snapshots) still runs under the GPU lock,
                    // which a snapshot needs, but after the step's tokens went out, so it never
                    // delays one. A null check unless an observer is registered.
                    Telemetry.TensorSharpMetrics.OnEngineStep();
                }
            }
        }

        /// <summary>Step duration (scheduling plus execution, the time <see cref="TotalForwardTime"/>
        /// sums) and batch size of a step that ran. Engine thread, once per step; with no meter
        /// listener attached it is two flag reads.</summary>
        private void RecordStepMetrics(SchedulerOutput output, long stepTicks)
        {
            var duration = Telemetry.TensorSharpMetrics.EngineStepDuration;
            var batchSize = Telemetry.TensorSharpMetrics.EngineBatchSize;
            var prefillTokens = Telemetry.TensorSharpMetrics.StepPrefillTokens;
            if (!duration.Enabled && !batchSize.Enabled && !prefillTokens.Enabled)
                return;
            var work = output.ScheduledWork;
            var kind = StepKindTag(work);
            duration.Record((double)stepTicks / System.Diagnostics.Stopwatch.Frequency, _architectureTag, kind);
            batchSize.Record(work.Count, _architectureTag, kind);

            int prompt = 0;
            for (int i = 0; i < work.Count; i++)
                if (work[i].IsPrefill)
                    prompt += work[i].NumScheduledTokens;
            if (prompt > 0 && prefillTokens.Enabled)
                prefillTokens.Record(prompt, _architectureTag, kind);
        }

        /// <summary>The time since each sequence's previous output token, once per token this step
        /// emitted for it (a speculative step's tokens share the step), by the kind of step that
        /// emitted it: a decoding sequence's gap in a <c>mixed</c> step is what other requests'
        /// prompts cost it. Engine thread.</summary>
        private void RecordInterTokenLatency(List<SequenceStepResult> results, SchedulerOutput output)
        {
            var histogram = Telemetry.TensorSharpMetrics.InterTokenLatency;
            if (!histogram.Enabled)
                return;
            var kind = StepKindTag(output.ScheduledWork);
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            for (int i = 0; i < results.Count; i++)
            {
                var r = results[i];
                if (r.SampledToken < 0 || r.Error != null || r.SlotUnavailable)
                    continue;
                var seq = r.Sequence;
                int tokens = 1 + (r.ExtraTokens?.Count ?? 0);
                if (seq.LastTokenTimestamp > 0)
                {
                    double each = (double)(now - seq.LastTokenTimestamp) / System.Diagnostics.Stopwatch.Frequency / tokens;
                    for (int t = 0; t < tokens; t++)
                        histogram.Record(each, _architectureTag, kind);
                }
                seq.LastTokenTimestamp = now;
            }
        }

        /// <summary>Whether a step forwarded prompt chunks, decode tokens, or both.</summary>
        private static KeyValuePair<string, object?> StepKindTag(List<ScheduledSequenceWork> work)
        {
            bool prefill = false, decode = false;
            for (int i = 0; i < work.Count; i++)
            {
                if (work[i].IsPrefill) prefill = true;
                else decode = true;
            }
            return prefill ? (decode ? s_mixedStepTag : s_prefillStepTag) : s_decodeStepTag;
        }

        /// <summary>
        /// One <c>inference.step</c> span for a step that ran (TENSORSHARP_OTEL_TRACE_STEPS). A
        /// batched step belongs to every request in it and a span has one parent, so the span is
        /// a root in a trace of its own, linked to the request spans of the sequences it ran. It
        /// is built after the fact: <paramref name="sinceStartTicks"/> is the step stopwatch now,
        /// <paramref name="stepTicks"/> where the step itself ended.
        /// </summary>
        private void TraceStep(SchedulerOutput output, long stepTicks, long sinceStartTicks)
        {
            try
            {
                var work = output.ScheduledWork;
                List<System.Diagnostics.ActivityLink>? links = null;
                for (int i = 0; i < work.Count && (links == null || links.Count < MaxStepSpanLinks); i++)
                {
                    var context = work[i].Sequence.TelemetryContext;
                    if (context == default)
                        continue;
                    links ??= new List<System.Diagnostics.ActivityLink>(Math.Min(work.Count, MaxStepSpanLinks));
                    links.Add(new System.Diagnostics.ActivityLink(context));
                }

                DateTimeOffset start = DateTimeOffset.UtcNow - StopwatchTicksToTimeSpan(sinceStartTicks);
                // parentContext default with Activity.Current null (WorkerLoop cleared it): a root.
                var activity = Telemetry.TensorSharpTelemetry.Inference.StartActivity(
                    StepSpanName, System.Diagnostics.ActivityKind.Internal, parentContext: default,
                    links: links, startTime: start);
                if (activity == null)
                    return;
                if (activity.IsAllDataRequested)
                {
                    activity.SetTag(Telemetry.TelemetryAttributes.ModelArchitecture, _architectureTag.Value);
                    activity.SetTag(Telemetry.TelemetryAttributes.BatchSize, work.Count);
                    activity.SetTag(Telemetry.TelemetryAttributes.StepKind, StepKindTag(work).Value);
                    activity.SetTag(ScheduledTokensAttribute, output.TotalScheduledTokens);
                }
                activity.SetEndTime((start + StopwatchTicksToTimeSpan(stepTicks)).UtcDateTime);
                activity.Stop();
            }
            catch (Exception ex)
            {
                // Profiling output must never fail the step loop that serves every request.
                _logger.LogDebug(ex, "Recording the engine step span failed");
            }
        }

        private static TimeSpan StopwatchTicksToTimeSpan(long ticks)
            => TimeSpan.FromTicks((long)(ticks * ((double)TimeSpan.TicksPerSecond / System.Diagnostics.Stopwatch.Frequency)));

        private void NotifyReleasedSequences(SchedulerOutput output)
        {
            var batched = _model as Runtime.Scheduling.IBatchedPagedModel;
            var seen = new HashSet<string>(StringComparer.Ordinal);
            if (output.FinishedRequestIds != null)
            {
                foreach (var id in output.FinishedRequestIds)
                    NotifyReleasedSequence(batched, id, seen);
            }
            if (output.PreemptedRequestIds != null)
            {
                foreach (var id in output.PreemptedRequestIds)
                    NotifyReleasedSequence(batched, id, seen);
            }
        }

        /// <summary>Fail running requests after the scheduler reports no work.
        /// This is an invariant guard for an exhausted fixed-size KV pool: it
        /// converts an otherwise permanent empty-plan spin into a clear error and
        /// releases the blocks so waiting requests can continue.</summary>
        private void FailStalledSequences()
        {
            var stalled = _scheduler.GetRunningSequencesSnapshot();
            if (stalled.Count == 0) return;
            // Several stall only where none can be preempted for the others (SequenceState.ReplyCannotBeRecomputed): the youngest
            // ends, and the others go on with its blocks.
            stalled.Sort((a, b) => ContinuousBatchScheduler.VictimRank(b).CompareTo(ContinuousBatchScheduler.VictimRank(a)));
            stalled.RemoveRange(1, stalled.Count - 1);

            var ex = new InvalidOperationException(
                "KV cache capacity exceeded: no running sequence can make progress " +
                "within the configured KV block pool. Shorten the prompt or generated " +
                "output, or enlarge the pool with TS_SCHED_NUM_BLOCKS.");

            _logger.LogError(
                "Scheduler stalled: failing {Count} running request(s) because the KV " +
                "pool is exhausted ({Free}/{Total} blocks free).",
                stalled.Count, _pool.NumFreeBlocks, _pool.NumBlocks);

            var released = new HashSet<string>(StringComparer.Ordinal);
            foreach (var seq in stalled)
            {
                if (seq == null) continue;

                try
                {
                    if (_scheduler.NotifyError(seq, ex))
                        released.Add(seq.RequestId);
                }
                catch (Exception cleanupEx)
                {
                    _logger.LogError(
                        cleanupEx,
                        "Failed to release scheduler state for stalled sequence {EngineRequestId}",
                        seq.RequestId);
                    released.Add(seq.RequestId);
                }

                var handle = HandleOf(seq);
                if (TryRetire(handle))
                {
                    RecordSpeculationOutcome(seq);
                    handle.CompleteWithError(ex);
                    Interlocked.Increment(ref _totalCompleted);
                }
            }

            NotifyReleasedSequences(released);
        }

        private void FailStepSequences(Exception ex, SchedulerOutput? output, string phase)
        {
            var affected = GetAffectedSequences(output);
            if (affected.Count == 0)
            {
                _logger.LogError(ex, "Engine {Phase} step failed with no affected requests", phase);
                if (output != null)
                    NotifyReleasedSequences(output);
                return;
            }

            _logger.LogError(
                ex,
                "Engine {Phase} step failed; failing {Count} affected request(s)",
                phase,
                affected.Count);

            var released = new HashSet<string>(StringComparer.Ordinal);
            if (output?.PreemptedRequestIds != null)
            {
                foreach (var id in output.PreemptedRequestIds)
                {
                    if (!string.IsNullOrEmpty(id))
                        released.Add(id);
                }
            }

            foreach (var seq in affected)
            {
                if (seq == null) continue;

                try
                {
                    if (_scheduler.NotifyError(seq, ex, output))
                        released.Add(seq.RequestId);
                }
                catch (Exception cleanupEx)
                {
                    _logger.LogError(
                        cleanupEx,
                        "Failed to release scheduler state for errored sequence {EngineRequestId}",
                        seq.RequestId);
                    released.Add(seq.RequestId);
                }

                var handle = HandleOf(seq);
                if (TryRetire(handle))
                {
                    handle.CompleteWithError(ex);
                    Interlocked.Increment(ref _totalCompleted);
                    released.Add(seq.RequestId);
                }
            }

            if (output?.FinishedRequestIds != null)
            {
                foreach (var id in output.FinishedRequestIds)
                {
                    if (!string.IsNullOrEmpty(id))
                        released.Add(id);
                }
            }

            NotifyReleasedSequences(released);
        }

        private List<SequenceState> GetAffectedSequences(SchedulerOutput? output)
        {
            var affected = new List<SequenceState>();
            var seen = new HashSet<string>(StringComparer.Ordinal);

            if (output?.ScheduledWork != null)
            {
                foreach (var work in output.ScheduledWork)
                {
                    var seq = work?.Sequence;
                    if (seq == null) continue;
                    if (seen.Add(seq.RequestId))
                        affected.Add(seq);
                }
            }

            if (affected.Count > 0)
                return affected;

            return _scheduler.GetInFlightSequencesSnapshot();
        }

        private void NotifyReleasedSequences(IEnumerable<string> requestIds)
        {
            var batched = _model as Runtime.Scheduling.IBatchedPagedModel;
            var seen = new HashSet<string>(StringComparer.Ordinal);
            foreach (var id in requestIds)
                NotifyReleasedSequence(batched, id, seen);
        }

        private void NotifyReleasedSequence(
            Runtime.Scheduling.IBatchedPagedModel? batched,
            string requestId,
            HashSet<string>? seen,
            bool retainFusedCache = true)
        {
            if (string.IsNullOrEmpty(requestId)) return;
            if (seen != null && !seen.Add(requestId)) return;

            try
            {
                if (retainFusedCache)
                {
                    // Give the executor first refusal: a fused sequence that finished
                    // cleanly has its complete per-request state holder RETAINED
                    // (re-keyed out of the active set) for cross-request prefix reuse,
                    // so the model release below no-ops instead of disposing it.
                    _executor.TryRetainReleasedFusedCache(requestId);
                }
                else
                {
                    // Aborted requests are never retention candidates, but they may
                    // already have executor tracking (or a retained-holder rewind that
                    // was planned while waiting for suffix capacity). Clear both before
                    // the model frees the holder.
                    _executor.DiscardReleasedFusedCacheBookkeeping(requestId);
                }
            }
            catch (Exception ex)
            {
                _logger.LogWarning(
                    ex,
                    retainFusedCache
                        ? "Fused-cache retention failed for sequence {EngineRequestId}"
                        : "Fused-cache bookkeeping cleanup failed for sequence {EngineRequestId}",
                    requestId);
            }

            try
            {
                ReleaseModelState(batched, requestId);
                _executor.RadixCache?.Drain();
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Model release hook failed for sequence {EngineRequestId}", requestId);
            }
        }

        /// <summary>Frees the model's state of <paramref name="requestId"/>: through the unified contract's state store when the
        /// model has one (D01: a model that implements only that contract is released without the legacy hook), else the legacy
        /// batched model's release hook (<see cref="IBatchedPagedModel.OnSequenceReleased"/>).</summary>
        private void ReleaseModelState(IBatchedPagedModel? batched, string requestId)
        {
            if (_model is ISequenceStateStore store) store.ReleaseSequenceState(requestId);
            else batched?.OnSequenceReleased(requestId);
        }

        private void ApplyCommand(EngineCommand cmd)
        {
            switch (cmd.Kind)
            {
                case EngineCommandKind.Submit:
                {
                    var submitted = cmd.Handle;
                    // An abort that overtook this command (or a shutdown) already finished the handle.
                    if (!IsLive(submitted))
                        break;
                    // Cancelled while its submission was queued: it ends here, before the scheduler
                    // holds it, so no step forwards it and nothing is reserved for it.
                    if (submitted.CancellationRequested)
                    {
                        AbortUnadmitted(submitted);
                        break;
                    }
                    var cmdSequence = submitted.Sequence;
                    try
                    {
                        // Every model: the prompt must leave room for one generated token.
                        // The pool check in Submit below cannot catch this - the pool is
                        // sized for the whole context or more - so a 6k-token prompt under
                        // MAX_CONTEXT=4096 used to be admitted and fail inside the model's
                        // prefill ("Requested sequence length ... exceeds configured max
                        // context"), after spending a forward on it.
                        int promptTokens = cmdSequence.PromptTokens.Count;
                        if (_contextLimit > 0 && promptTokens >= _contextLimit)
                            throw RefuseForContext(cmdSequence,
                                new ContextLengthExceededException(promptTokens, _contextLimit));
                        // A larger metadata pool accounts for independent native
                        // slots; it must not enlarge any individual slot's context.
                        // A request without an output limit is bounded by the slot, not refused by it.
                        if (_nativeSlotContextLimit > 0) cmdSequence.ClampOpenEndedGeneration(_nativeSlotContextLimit);
                        long requested = (long)promptTokens + cmdSequence.MaxNewTokens;
                        if (_nativeSlotContextLimit > 0 && requested > _nativeSlotContextLimit)
                            throw RefuseForContext(cmdSequence, new ContextLengthExceededException(
                                promptTokens, _nativeSlotContextLimit,
                                $"The request requires {requested} tokens, but each native sequence slot " +
                                $"has a context limit of {_nativeSlotContextLimit}. Shorten the prompt or output allowance."));
                        _scheduler.Submit(cmdSequence);
                        submitted.Admitted = true;
                    }
                    catch (Exception ex)
                    {
                        if (TryRetire(submitted))
                            submitted.CompleteWithError(ex);
                    }
                    break;
                }

                case EngineCommandKind.Trim:
                    try
                    {
                        _logger.LogInformation("Idle memory trimmed on the host's request: {Summary}",
                            _executor.TrimIdleMemory());
                    }
                    catch (Exception ex)
                    {
                        _logger.LogWarning(ex, "Trimming idle memory failed");
                    }
                    break;

                case EngineCommandKind.ReleaseAdapters:
                    SweepRetiredAdapters();
                    break;

                case EngineCommandKind.EndConversation:
                    _executor.RadixCache?.EndConversation(cmd.Scope!);
                    break;

                case EngineCommandKind.Barrier:
                    cmd.Settled?.TrySetResult();
                    break;

                case EngineCommandKind.Speculation:
                    _executor.SetSpeculation(cmd.Speculation);
                    _logger.LogInformation(
                        "Speculation policy updated on the host's request: enabled={Enabled} algorithm={Algorithm} maxDraft={MaxDraft}",
                        cmd.Speculation.Enabled, cmd.Speculation.SpeculatorName, cmd.Speculation.MaxDraftTokens);
                    break;

                case EngineCommandKind.Abort:
                {
                    var aborted = cmd.Handle;
                    // A late abort (the cancellation of a request that finished meanwhile) touches
                    // nothing: not the scheduler, the model or a later submission of the same ID.
                    if (!IsLive(aborted))
                        break;
                    // Overtook its own submission: the scheduler and the model hold nothing for it.
                    if (!aborted.Admitted)
                    {
                        AbortUnadmitted(aborted);
                        break;
                    }
                    _scheduler.Abort(aborted.RequestId);
                    // Every radix family owns request keys, including primary-only
                    // models which have no IBatchedPagedModel release hook.
                    NotifyReleasedSequence(
                        _model as IBatchedPagedModel,
                        aborted.RequestId,
                        seen: null,
                        retainFusedCache: true);
                    if (TryRetire(aborted))
                    {
                        // Aborted requests (stop button, client disconnect,
                        // stop-sequence hit in the adapter) never reach the
                        // ApplyResults finish paths, so surface speculative
                        // stats here too.
                        RecordSpeculationOutcome(aborted.Sequence);
                        aborted.CompleteAborted();
                    }
                    break;
                }
            }
        }

        /// <summary>Mark a sequence refused at submission (nothing was scheduled for it) and
        /// return the error for the submit path to deliver to its handle.</summary>
        private static ContextLengthExceededException RefuseForContext(
            SequenceState seq, ContextLengthExceededException error)
        {
            seq.Status = SequenceStatus.FinishedError;
            seq.FinishReason = "error";
            seq.Error = error;
            return error;
        }

        // Set when an adapter was retired (ReleaseRetiredAdapters) or a retired one ran a
        // step, and cleared once no retired adapter is still bound. Engine thread only.
        private bool _adapterSweepPending;

        /// <summary>Release the model's state for every retired adapter that no request in
        /// flight runs with. Engine thread, under the GPU compute lock, between steps.</summary>
        private void SweepRetiredAdapters()
        {
            _adapterSweepPending = false;
            if (_model is not IAdapterAwareModel aware)
                return;
            foreach (var adapter in aware.BoundAdapters)
            {
                if (!adapter.IsRetired)
                    continue;
                if (_scheduler.ReferencesAdapter(adapter) || HandlesReference(adapter))
                {
                    _adapterSweepPending = true;
                    continue;
                }
                try
                {
                    aware.ReleaseAdapter(adapter);
                    _logger.LogInformation("Released LoRA adapter {Adapter}: unloaded, and no request runs with it.", adapter.Id);
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Releasing LoRA adapter {Adapter} failed", adapter.Id);
                }
            }
        }

        // Submissions still queued as commands are in _handles before the scheduler sees them.
        private bool HandlesReference(IRequestAdapter adapter)
        {
            foreach (var entry in _handles)
            {
                if (ReferenceEquals(entry.Value.Sequence.Adapter, adapter))
                    return true;
            }
            return false;
        }

        private void ApplyResults(List<SequenceStepResult> results, SchedulerOutput output)
        {
            for (int i = 0; i < results.Count; i++)
            {
                var r = results[i];
                var seq = r.Sequence;
                var handle = HandleOf(seq);
                handle?.RecordForwardTime(r);

                if (r.SlotUnavailable)
                {
                    _scheduler.DeferForSequenceSlot(seq, output, _model.MaxContextLength);
                    continue;
                }

                if (r.Error != null)
                {
                    RecordSpeculationOutcome(seq);
                    _scheduler.NotifyError(seq, r.Error, output);
                    if (TryRetire(handle))
                        handle.CompleteWithError(r.Error);
                    Interlocked.Increment(ref _totalCompleted);
                    continue;
                }

                // The request's step driver ended it before its next slot (nothing was forwarded for it).
                if (r.DriverStopReason != null)
                {
                    _scheduler.NotifyStop(seq, SequenceStatus.FinishedStopped, r.DriverStopReason, output);
                    if (TryRetire(handle))
                        handle.CompleteFinished();
                    Interlocked.Increment(ref _totalCompleted);
                    continue;
                }

                if (r.SampledToken < 0 && r.IsPrefill && handle != null)
                    PublishEarlyFirstToken(seq, handle);

                if (r.SampledToken >= 0)
                {
                    // A speculative step emits the sampled token plus the
                    // accepted draft tokens (ExtraTokens); each gets the same
                    // per-token EOS / length checks the one-token path applied.
                    var extraTokens = r.ExtraTokens ?? Array.Empty<int>();
                    int extraCount = extraTokens.Count;
                    int totalNew = 1 + extraCount;
                    // Tokens already in OutputTokens before this step's batch;
                    // OutputTokens may not be consulted directly mid-loop
                    // because the executor appended the whole batch up front.
                    int baseCount = seq.OutputTokens.Count - totalNew;

                    // A stop the sampler turned into a reasoning close (TokenSampler.CloseInsteadOfStop).
                    var stepSampler = seq.GetOrCreateSampler();
                    if (stepSampler.StopsClosedInThinking > seq.LoggedStopClosures)
                    {
                        seq.LoggedStopClosures = stepSampler.StopsClosedInThinking;
                        seq.Reasoning?.NoteCloseRequested(Telemetry.TelemetryAttributes.ReasoningClosedByStop);
                        _logger.LogWarning(
                            "Request {EngineRequestId} drew a stop token inside its reasoning after {Emitted} tokens; " +
                            "closing the reasoning so the model answers",
                            seq.RequestId, baseCount);
                    }

                    // Only reasoning is fed to the templated-loop detector: the channel's state after
                    // this step's tokens (a channel that closed or opened inside one step is rare,
                    // and the detector only ever asks to close an open one).
                    var reasoningLoops = _stopRepetition && (seq.SamplingConfig?.StopRepetition ?? true)
                        && _model.Tokenizer != null ? seq.ReasoningLoops : null;
                    if (reasoningLoops != null && !stepSampler.InOpenReasoning(seq.OutputTokens))
                    {
                        reasoningLoops.Reset();
                        reasoningLoops = null;
                    }

                    // The time this step committed its tokens, for where the reasoning starts and closes.
                    var reasoning = seq.Reasoning;
                    DateTime committedAt = reasoning != null ? DateTime.UtcNow : default;

                    bool finished = false;
                    for (int t = 0; t < totalNew && !finished; t++)
                    {
                        int token = t == 0 ? r.SampledToken : extraTokens[t - 1];
                        int emittedCount = baseCount + t + 1;

                        // Stop on EOS. Do NOT publish the EOS token to the
                        // consumer channel: its textual form is a special
                        // marker (e.g. <|im_end|>) that would
                        // otherwise be decoded by AppendTokenBytes and leak
                        // into the streamed assistant output.
                        // An ignore_eos request (fixed-length benchmarks) forwards it like
                        // any token and runs on to its limit; its consumer counts it and
                        // leaves its text out (ChatGenerationPipeline).
                        if (BatchExecutor.EndsSequence(_model.Tokenizer, seq, token))
                        {
                            TruncateUnpublishedTail(seq, emittedCount);
                            RecordSpeculationOutcome(seq);
                            _scheduler.NotifyStop(seq, SequenceStatus.FinishedStopped, "eos", output);
                            if (TryRetire(handle))
                                handle.CompleteFinished();
                            Interlocked.Increment(ref _totalCompleted);
                            finished = true;
                            break;
                        }

                        // Every token the reply keeps (a stop is not one) goes past the reasoning tracker (a stream that
                        // ended ahead took it there: StreamAhead).
                        if (!seq.StreamEndedAhead)
                            reasoning?.Observe(seq.OutputTokens, emittedCount - 1, token, committedAt, stepSampler);

                        if (t == 0 && baseCount == 0 && seq.EarlyFirstTokenPublished)
                        {
                            // Streamed when the prompt finished (PublishEarlyFirstToken);
                            // every draw of the first token returns that same token.
                            if (token != seq.EarlyFirstToken)
                                throw new InvalidOperationException(
                                    $"Request {seq.RequestId} emitted first token {token} after streaming {seq.EarlyFirstToken}.");
                        }
                        else if (emittedCount > seq.TokensStreamedAhead)   // (else streamed when it was drawn: StreamAhead)
                            handle?.PublishToken(token);

                        // Stop on max-new-tokens, or where the context window ends. Every
                        // path forwards a decode token in the step that samples it, so the
                        // token after this one would be written at position prompt+emitted:
                        // past the window once that reaches it, which the model refuses
                        // ("Requested sequence length N+1 exceeds configured max context N")
                        // and which used to fail the request mid-reply. Reported as the
                        // length cap it is, the same "max_tokens" a host clamping the reply
                        // to the room its prompt leaves (ClampGenerationReserve) would see.
                        bool contextFull = _contextLimit > 0
                            && (long)seq.PromptTokens.Count + emittedCount >= _contextLimit;
                        if (emittedCount >= seq.MaxNewTokens || contextFull)
                        {
                            if (emittedCount < seq.MaxNewTokens)
                                _logger.LogInformation(
                                    "Request {EngineRequestId} reached the model's {Context}-token context window after " +
                                    "{Emitted} of {Requested} requested tokens; finishing it as a length stop",
                                    seq.RequestId, _contextLimit, emittedCount, seq.MaxNewTokens);
                            TruncateUnpublishedTail(seq, emittedCount);
                            RecordSpeculationOutcome(seq);
                            _scheduler.NotifyStop(seq, SequenceStatus.FinishedLengthCapped, "max_tokens", output);
                            if (TryRetire(handle))
                                handle.CompleteFinished();
                            Interlocked.Increment(ref _totalCompleted);
                            finished = true;
                            break;
                        }

                        // Stop a generation that has locked into a loop. It would
                        // otherwise run to max-new-tokens -- hundreds of thousands
                        // of tokens on a phone whose reply limit the user raised --
                        // streaming the same phrase until somebody presses Stop.
                        // Reported as its own reason so the layers above can say
                        // what happened rather than "the answer was cut off".
                        // A driven request's output holds a placeholder for every embedding row (a speech frame), which
                        // repeats by design: its driver ends it.
                        if (_stopRepetition
                            && (seq.SamplingConfig?.StopRepetition ?? true) && seq.StepDriver == null
                            && RepetitionGuard.IsLooping(seq.OutputTokens, emittedCount, out int period, out int repeats))
                        {
                            // V4.1's trained reasoning close can recover a looping
                            // thought and leave room for the answer. The next normal
                            // sample/forward commits it, respecting cancellation,
                            // EOS, the original length cap and delayed grammars.
                            // Never discard an already-forwarded speculative tail.
                            if (emittedCount == seq.OutputTokens.Count &&
                                seq.GetOrCreateSampler().TryRequestThinkingClosure(seq.OutputTokens))
                            {
                                reasoning?.NoteCloseRequested(Telemetry.TelemetryAttributes.ReasoningClosedByRepetition);
                                _logger.LogWarning(
                                    "Request {EngineRequestId} closing looping reasoning after {Emitted} tokens (period {Period})",
                                    seq.RequestId, emittedCount, period);
                                continue;
                            }
                            TruncateUnpublishedTail(seq, emittedCount);
                            RecordSpeculationOutcome(seq);
                            _logger.LogWarning(
                                "Request {EngineRequestId} stopped after {Emitted} tokens: {What} (period {Period})",
                                seq.RequestId, emittedCount,
                                // Quotes the repeated output, decoded: content, kept out of exported logs.
                                LogContent.Of(RepetitionGuard.Describe(seq.OutputTokens, emittedCount, period, repeats,
                                    ids => _model.Tokenizer?.Decode(ids))),
                                period);
                            _scheduler.NotifyStop(seq, SequenceStatus.FinishedStopped, RepetitionGuard.FinishReason, output);
                            if (TryRetire(handle))
                                handle.CompleteFinished();
                            Interlocked.Increment(ref _totalCompleted);
                            finished = true;
                            break;
                        }

                        // Reasoning that settled into a templated loop (a line repeated with a
                        // number or a word changed: ReasoningLoopDetector) is closed so the model
                        // answers. Never a stop. Asked at the newest token only, as above.
                        if (reasoningLoops is { } loops)
                        {
                            _loopBytes.Clear();
                            _model.Tokenizer!.AppendTokenBytes(token, _loopBytes);
                            loops.Observe(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_loopBytes));
                            if (loops.Looping && emittedCount == seq.OutputTokens.Count)
                            {
                                if (stepSampler.TryRequestThinkingClosure(seq.OutputTokens))
                                {
                                    reasoning?.NoteCloseRequested(Telemetry.TelemetryAttributes.ReasoningClosedByLoop);
                                    _logger.LogWarning(
                                        "Request {EngineRequestId} closing reasoning that repeated a templated line {Lines} times " +
                                        "after {Emitted} tokens: {Line}",
                                        seq.RequestId, loops.RunLines, emittedCount,
                                        // The repeated line, decoded: content, kept out of exported logs.
                                        LogContent.Of(loops.LastLine ?? string.Empty));
                                }
                                loops.Reset();
                            }
                        }
                    }
                }
            }
        }

        /// <summary>
        /// A decode token, drawn by a step that has yet to forward it, is streamed now instead of after that
        /// forward, which takes as long as the step before it: every token reaches the client a step sooner, as the first
        /// does (<see cref="PublishEarlyFirstToken"/>). Between that one and the second lay two steps: 0.12 s of a 27B model
        /// on a Mac, where the first clause of a spoken reply is seven tokens. One that ends its request (an end of sequence,
        /// which is not streamed, the last its budget allows, or the context window's last) ends the request's reply too:
        /// <see cref="InferenceRequestHandle.StreamCompletion"/> is set (Qwen3.5-4B on an A40, 8K prompt, max_tokens 8: 8
        /// decode steps for 7 tokens, the last token waiting ~9 ms for the 8th). The forward still runs: a later turn adopts
        /// the state it leaves (a slot taken over, a prompt end kept), which one token short it would not (54d5c9a5,
        /// reverted). The step's results then count the token, make every other check of it and finish the request as before
        /// (<see cref="InferenceRequestHandle.Completion"/>, the handle retired), so the engine's users that wait for
        /// Completion see what they always saw. The stop and length checks are ApplyResults' own for that token, in its order.
        /// <paramref name="emitted"/>: how many tokens the reply has with this one. The one a verify begins with is not among
        /// <see cref="SequenceState.OutputTokens"/> yet: where something reads it there (the end of a reply, a budget of its
        /// reasoning) it is streamed with the step's results.
        /// </summary>
        private void StreamAhead(SequenceState seq, int token, int emitted)
        {
            if (!StreamAheadForTests || seq.StreamEndedAhead || seq.StepDriver != null || HandleOf(seq) is not { } handle)
                return;
            bool committed = emitted <= seq.OutputTokens.Count;
            if (!committed && seq.SamplingConfig?.MessageThinkingBudget != null)
                return;
            if (BatchExecutor.EndsSequence(_model.Tokenizer, seq, token))
            {
                if (!committed) return;
                seq.StreamEndedAhead = true;
                handle.EndStream(SequenceStatus.FinishedStopped, "eos");
                return;
            }
            // Streamed when the prompt finished (PublishEarlyFirstToken): ApplyResults checks it is the same token.
            bool streamed = emitted == 1 && seq.EarlyFirstTokenPublished;
            if (streamed && token != seq.EarlyFirstToken)
                return;
            // Or for a verify that then declined.
            streamed |= emitted <= seq.TokensStreamedAhead;
            bool isLast = emitted >= seq.MaxNewTokens || (_contextLimit > 0 && (long)seq.PromptTokens.Count + emitted >= _contextLimit);
            if (isLast && !committed)
                return;
            if (isLast)
                seq.Reasoning?.Observe(seq.OutputTokens, emitted - 1, token, DateTime.UtcNow, seq.GetOrCreateSampler());
            // Whoever reads the token asks at once whether it spent the reasoning's budget (SequenceState.MessageThinkingBudgetExhaustedAt).
            if (seq.SamplingConfig?.MessageThinkingBudget != null)
                seq.GetOrCreateSampler().InOpenReasoning(seq.OutputTokens);
            if (!streamed)
                handle.PublishToken(token);
            seq.TokensStreamedAhead = emitted;
            if (!isLast)
                return;
            seq.StreamEndedAhead = true;
            handle.EndStream(SequenceStatus.FinishedLengthCapped, "max_tokens");
        }

        /// <summary>Tests: false streams every token after the first, and every request's end, with the results of the step that
        /// forwards it, as before <see cref="StreamAhead"/>, to compare the two.</summary>
        internal bool StreamAheadForTests { get; set; } = true;

        /// <summary>Stream a request's first token the moment its prompt is prefilled. The
        /// step that forwards it -- with speculation a whole draft and verify, ~15 ms on a 27B
        /// target -- used to run before the token was published, so every request's time to
        /// first token included one extra step. EOS is not streamed; the forwarding step
        /// still applies every stop and length check to the token.</summary>
        private void PublishEarlyFirstToken(SequenceState seq, InferenceRequestHandle handle)
        {
            if (seq.MaxNewTokens < 1 || !BatchExecutor.TryDrawEarlyFirstToken(seq, out int token))
                return;
            if (_model.Tokenizer != null && _model.Tokenizer.IsEos(token))
                return;
            handle.PublishToken(token);
            seq.EarlyFirstTokenPublished = true;
        }

        /// <summary>A request resumed at its prompt's end from a checkpoint that kept the prompt's
        /// last logits (<see cref="SequenceState.ResumedAtPromptEnd"/>) has no prompt step after
        /// which <see cref="PublishEarlyFirstToken"/> would stream its first token: it is drawn from
        /// those logits and streamed now, before the step that forwards it, as for a prefilled prompt.
        /// A draw that fails is left to that step, which draws again and fails only that request.</summary>
        private void PublishResumedFirstTokens(SchedulerOutput output)
        {
            foreach (var work in output.ScheduledWork)
            {
                var seq = work.Sequence;
                if (work.IsPrefill || seq.EarlyFirstToken >= 0 || !seq.ResumedAtPromptEnd
                    || HandleOf(seq) is not { } handle)
                    continue;
                try
                {
                    PublishEarlyFirstToken(seq, handle);
                }
                catch (Exception ex)
                {
                    _logger.LogDebug(ex, "Drawing the first token of {EngineRequestId} from its checkpoint's logits failed; its step draws it.",
                        seq.RequestId);
                }
            }
        }

        /// <summary>Drop speculatively accepted tokens past a mid-batch stop
        /// point so the sequence's recorded output matches what was streamed.</summary>
        private static void TruncateUnpublishedTail(SequenceState seq, int keepCount)
        {
            if (seq.OutputTokens.Count > keepCount)
                seq.OutputTokens.RemoveRange(keepCount, seq.OutputTokens.Count - keepCount);
            // The speculative step advanced NumComputedTokens over the whole
            // forwarded batch; the tokens just dropped are no longer part of the
            // sequence, so bring the committed-token count back in line or the
            // scheduler's prefix-cache block registration will hash positions
            // past the end of the (now shorter) token list and throw.
            seq.TrimComputedToTotalTokens();
        }

        /// <summary>Log cumulative NextN/MTP speculative-decoding counters when
        /// a request that ran speculatively finishes: the phases' totals and, per
        /// verify step, what drafting, the verify forward, the commit and the
        /// drafter's catch-up each took (<see cref="SpeculationStats"/> says what
        /// each phase holds), and which drafter it was. The same counters go on
        /// the request's <c>inference.speculation</c> span, which is current while
        /// the line is written so the line is in the request's trace. A request
        /// that decoded at least two tokens without speculating while speculation
        /// was on gets a declined span instead, with why
        /// (<see cref="SequenceState.SpeculationDeclined"/>). Both are counted in
        /// <c>tensorsharp.speculative.requests</c>.</summary>
        private void RecordSpeculationOutcome(SequenceState seq)
        {
            var st = seq.SpecStats;
            if (st == null || (st.VerifySteps + st.PlainSteps) == 0)
            {
                RecordSpeculationDeclined(seq);
                return;
            }
            Telemetry.SpeculationTelemetry.CountRequest(_architectureTag.Value as string ?? "unknown", st.Speculator, declined: null);
            System.Diagnostics.Activity? span = null;
            try
            {
                span = Telemetry.SpeculationTelemetry.Start(seq.TelemetryContext, seq.FirstTokenAt, st);
            }
            catch (Exception ex)
            {
                // Telemetry must never fail the request it describes.
                _logger.LogDebug(ex, "Starting the speculation span of {EngineRequestId} failed.", seq.RequestId);
            }
            using (span)
            {
                _logger.LogInformation(
                    "Speculative decoding stats for {EngineRequestId}: drafted={Drafted} accepted={Accepted} acceptance={Acceptance:P0} verifySteps={VerifySteps} plainSteps={PlainSteps} rollbacks={Rollbacks} | phaseMs draft={DraftMs:F0} verify={VerifyMs:F0} commit={CommitMs:F0} snapshot={SnapshotMs:F0} rollback={RollbackMs:F0} catchUp={CatchUpMs:F0} plain={PlainMs:F0} | perVerifyMs draft={DraftPerVerify:F1} verify={VerifyPerVerify:F1} commit={CommitPerVerify:F1} catchUp={CatchUpPerVerify:F1} | governor plain={GovPlain:F1}ms/tok spec={GovSpec:F1}ms/tok wins={GovWins} losses={GovLosses} parked={GovParked} | speculator name={Speculator} window={DraftWindow} sizing={Sizing} lookupSteps={LookupSteps} lookupAccepted={LookupAccepted} treeSteps={TreeSteps}",
                    seq.RequestId, st.TokensDrafted, st.TokensAccepted, st.AcceptanceRate,
                    st.VerifySteps, st.PlainSteps, st.RollbackSteps,
                    st.DraftMs, st.VerifyMs, st.CommitMs, st.SnapshotMs, st.RollbackMs, st.CatchUpMs, st.PlainMs,
                    st.PerVerifyStep(st.DraftMs), st.PerVerifyStep(st.VerifyMs), st.PerVerifyStep(st.CommitMs),
                    st.PerVerifyStep(st.CatchUpMs),
                    st.PlainMsPerToken, st.SpecMsPerToken, st.GovernorWins, st.GovernorLosses, st.GovernorParkedSteps,
                    st.Speculator ?? "unknown", st.DraftWindow, st.SizedFromCostTable ? "cost-table" : "window-gate",
                    st.LookupSteps, st.LookupAccepted, st.TreeSteps);
            }
        }

        /// <summary>The declined half of <see cref="RecordSpeculationOutcome"/>: nothing unless
        /// speculation is on and the request decoded two tokens or more, the least a draft can
        /// pay off on (one that finished on its first token had nothing to speculate).</summary>
        private void RecordSpeculationDeclined(SequenceState seq)
        {
            if (!_executor.Speculation.Enabled || seq.OutputTokens.Count < 2)
                return;
            string reason = seq.SpeculationDeclined ?? SpeculationDeclineReason.Unknown;
            Telemetry.SpeculationTelemetry.CountRequest(_architectureTag.Value as string ?? "unknown", speculator: null, reason);
            try
            {
                using var span = Telemetry.SpeculationTelemetry.StartDeclined(seq.TelemetryContext, seq.FirstTokenAt, reason);
                _logger.LogDebug("Speculative decoding declined for {EngineRequestId}: {SpeculationDeclined}",
                    seq.RequestId, reason);
            }
            catch (Exception ex)
            {
                // Telemetry must never fail the request it describes.
                _logger.LogDebug(ex, "Recording the declined speculation of {EngineRequestId} failed.", seq.RequestId);
            }
        }

        internal static long ComputeBlockByteSize(IModelArchitecture model, int blockSize)
        {
            if (!model.SupportsKVStateSnapshot) return 0;
            long size = model.ComputeKVBlockByteSize(blockSize);
            return Math.Max(size, 0);
        }

        /// <summary>Resolve the physical block-table capacity. By default it is
        /// large enough for one full model context, or one context per allowed
        /// native V4.1 sequence slot. Only metadata is allocated up front and the
        /// comparatively large snapshot slabs remain lazy. An
        /// explicit TS_SCHED_NUM_BLOCKS value is a hard operator limit.</summary>
        private static int ResolveEffectiveNumBlocks(
            IModelArchitecture model,
            SchedulerConfig cfg,
            ILogger logger)
        {
            int numBlocks = cfg.NumBlocks;
            string? rawOverride = Environment.GetEnvironmentVariable("TS_SCHED_NUM_BLOCKS");
            bool explicitOverride = int.TryParse(rawOverride, out int overrideBlocks)
                && overrideBlocks > 0;
            if (explicitOverride || cfg.BlockSize <= 0)
                return numBlocks;

            int contextLength = model.MaxContextLength;
            if (contextLength <= 0)
                return numBlocks;

            // A model with native sequence slots (V4.1, the direct-CUDA Qwen 3.8
            // Flash Next engine) stores complete per-request state in them. Its
            // zero-byte block pool only tracks scheduling reservations; limiting
            // that pool to one aggregate context needlessly evicts healthy slots
            // and recomputes their prompts. Size metadata for all admitted slots.
            // Other models retain their existing shared-pool semantics.
            int contexts = UsesNativeSequenceSlots(model) ? Math.Max(1, cfg.MaxNumRunningSequences) : 1;
            long neededLong = ((long)contextLength + cfg.BlockSize - 1) / cfg.BlockSize * contexts;
            if (neededLong > int.MaxValue)
                throw new InvalidOperationException(
                    $"Model context {contextLength} across {contexts} sequence context(s) requires too many KV blocks " +
                    $"at block size {cfg.BlockSize}.");

            int neededBlocks = (int)neededLong;
            if (neededBlocks > numBlocks)
            {
                logger?.LogInformation(
                    "Sizing KV block pool to model context: {ContextTokens} tokens x {SequenceContexts} context(s) -> " +
                    "{Blocks} blocks of {BlockSize} (configured default was {ConfiguredBlocks}). " +
                    "Set TS_SCHED_NUM_BLOCKS to impose an explicit hard limit.",
                    contextLength, contexts, neededBlocks, cfg.BlockSize, numBlocks);
                numBlocks = neededBlocks;
            }

            return numBlocks;
        }

        /// <summary>Let a model with its own lone-prompt steps (<see cref="ISoloPrefillBudgetModel"/>)
        /// size them, unless the configuration chose <see cref="SchedulerConfig.SoloPrefillChunkSize"/>.
        /// Returns the policy attached, or null.</summary>
        internal static ISoloPrefillBudgetModel? AttachSoloPrefillPolicy(object model, SchedulerConfig cfg,
            ContinuousBatchScheduler scheduler, ILogger logger)
        {
            if (model is not ISoloPrefillBudgetModel solo)
                return null;
            if (cfg.SoloPrefillChunkSizeChosen)
            {
                logger.LogInformation(
                    "Lone prompts prefill in the configured steps of up to {Tokens} tokens (TS_SCHED_SOLO_PREFILL_CHUNK, " +
                    "bounded by TS_SCHED_MAX_BATCHED_TOKENS); the model's own lone-prompt steps are not used",
                    Math.Min(cfg.SoloPrefillChunkSize, cfg.MaxNumBatchedTokens));
                return null;
            }
            int own = Math.Min(cfg.SoloPrefillChunkSize, cfg.MaxNumBatchedTokens);
            solo.UseSchedulerSoloStep(own);
            int step = solo.PreferredSoloPrefillTokens(0, int.MaxValue / 2);
            if (step <= 0 && solo.TakesPromptHeads)
            {
                scheduler.SetSoloPrefillPolicy(solo);
                logger.LogInformation(
                    "Lone prompts prefill in the scheduler's steps of up to {Tokens} tokens, a long one's first tokens ahead of them " +
                    "while the model reads its table for the others; TS_SCHED_SOLO_PREFILL_CHUNK sets steps without that part " +
                    "(bounded by TS_SCHED_MAX_BATCHED_TOKENS)", own);
                return solo;
            }
            if (step <= 0)
            {
                logger.LogInformation(
                    "The model has no lone-prompt step of its own here (its prefill does not pipeline across devices); " +
                    "lone prompts prefill in the scheduler's steps of up to {Tokens} tokens", own);
                return null;
            }
            scheduler.SetSoloPrefillPolicy(solo);
            logger.LogInformation(
                "Lone prompts prefill in steps of up to about {Tokens} tokens chosen by the model (it pipelines each " +
                "step across its devices); TS_SCHED_SOLO_PREFILL_CHUNK sets the scheduler's own step instead " +
                "(bounded by TS_SCHED_MAX_BATCHED_TOKENS)", step);
            return solo;
        }

        /// <summary>
        /// The pool block size when the configuration leaves it to the model. A family whose only
        /// cross-request reuse is its pages (no per-conversation end state: Hunyuan Dense, Mistral 3,
        /// Nemotron-H, Muse-Glimmer) reuses whole blocks only, so at 256 tokens every turn recomputed its
        /// last partial block and a turn shorter than one reused nothing: eight parallel Hunyuan
        /// conversations reused 0 tokens on their second turn, and at 16 all but the last partial block,
        /// in 26% less time. A family with end states keeps each conversation's exact state, and its pool
        /// only accounts for reservations.
        /// </summary>
        internal static int PreferredBlockSize(IModelArchitecture model)
            => model is PrefixCache.IPrefixCacheModel cache
               && cache.GetPrefixCacheCapabilities() is { EndState: PrefixCache.EndStateSupport.None } caps
               && caps.Pages != PrefixCache.PageSupport.None
                ? SchedulerConfig.PageFamilyBlockSize
                : SchedulerConfig.DefaultBlockSize;

        /// <summary>Whether the model keeps each sequence's whole state in a native slot, so the block pool only tracks
        /// reservations: its state store says so (<see cref="ISequenceStateStore.StateStorage"/> is
        /// <see cref="SequenceStateStorage.NativeSlots"/>), or a legacy per-sequence model declares it
        /// (<see cref="IBatchedPagedModel.UsesNativeSequenceSlots"/>: DeepSeek V4.1). The contract decides, not the
        /// architecture's name.</summary>
        internal static bool UsesNativeSequenceSlots(IModelArchitecture model)
            => !model.SupportsKVStateSnapshot
                && (model is ISequenceStateStore { StateStorage: SequenceStateStorage.NativeSlots }
                    || model is IBatchedPagedModel { SupportsPerSequenceFusedForward: true, UsesNativeSequenceSlots: true });

        private struct EngineCommand
        {
            public EngineCommandKind Kind;
            // Submit and Abort: the submission they act on (its request ID may be reused later).
            public InferenceRequestHandle Handle;
            public SpeculationOptions Speculation;
            public TaskCompletionSource? Settled;
            public string? Scope;
        }

        private enum EngineCommandKind
        {
            Submit,
            Abort,
            Trim,
            Speculation,
            ReleaseAdapters,
            EndConversation,
            Barrier,
        }
    }
}
