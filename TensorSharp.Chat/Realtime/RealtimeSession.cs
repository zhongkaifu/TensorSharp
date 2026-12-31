// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Models.Audio;

namespace TensorSharp.Server.Realtime
{
    /// <summary>
    /// A live conversation with the loaded model: the user's microphone comes in as it is recorded, and the replies go out as
    /// they are made, both at once. The session finds where the user's turns begin and end, starts the replies (ahead of time,
    /// in a pause that may turn out not to be the end), stops one that the user talks over and keeps what they heard of it, and
    /// takes up again one that they only hummed along to. The rules are those of Sophon-Realtime's own server; with a model that
    /// cannot judge a turn, silence ends it.
    /// <para>
    /// Everything happens in one place, one thing after the other: a client's requests and the model's results alike are put in
    /// one queue that a single task works off, so no state needs a lock. What the client is told comes out of <see cref="Events"/>
    /// in order. Clips are files in a directory of the session's own, readable by this user only and deleted with it.
    /// </para>
    /// </summary>
    internal sealed partial class RealtimeSession : IAsyncDisposable
    {
        private const int Rate = SpeechDetector.SampleRate;
        private const string DirectoryPrefix = "tensorsharp-realtime-";

        private readonly IRealtimeModel _model;
        private readonly ILogger _logger;
        private readonly TimeProvider _time;
        private readonly string _directory = NewDirectory();
        private readonly Channel<Action> _work = Channel.CreateUnbounded<Action>(new UnboundedChannelOptions { SingleReader = true });
        private readonly Channel<RealtimeEvent> _events = Channel.CreateUnbounded<RealtimeEvent>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        private readonly HashSet<Task> _running = new();
        private readonly CancellationTokenSource _ending = new();
        private readonly Task _loop;
        private RealtimeSessionOptions _options;
        private int _clips;

        /// <param name="model">Disposed with the session.</param>
        public RealtimeSession(IRealtimeModel model, RealtimeSessionOptions options, ILogger logger, TimeProvider? time = null)
        {
            _model = model ?? throw new ArgumentNullException(nameof(model));
            _options = options ?? throw new ArgumentNullException(nameof(options));
            _logger = logger ?? throw new ArgumentNullException(nameof(logger));
            _time = time ?? TimeProvider.System;
            _toModel = new StreamingResampler(options.InputEncoding.SampleRate(), Rate);
            SetClock(options.UserTime);
            if (options.TurnDetection is { } detection) _detector.Threshold = detection.Threshold;
            Emit(new RealtimeSessionChanged(true, Id, options));
            _loop = Task.Run(RunAsync);
            Post(() => ReadSoon(BeforeOptions));
        }

        public string Id { get; } = NewId("sess");

        /// <summary>What the client is told, in order; completed when the session ends (it is disposed, or its model is gone).</summary>
        public ChannelReader<RealtimeEvent> Events => _events.Reader;

        /// <summary>Change the options. What <paramref name="change"/> makes of them holds from the next reply on; it may refuse with
        /// a <see cref="RealtimeRequestException"/>.</summary>
        public void Update(Func<RealtimeSessionOptions, RealtimeSessionOptions> change, string? eventId = null) => Request(eventId, () =>
        {
            RealtimeSessionOptions before = _options, after = change(before);
            DropDraft();
            if (after.InputEncoding != before.InputEncoding) NewStream(keep: true);
            _options = after;
            if (after.UserTime != before.UserTime) SetClock(after.UserTime);
            if (after.InputEncoding != before.InputEncoding) NewStream(keep: false);
            if (after.TurnDetection is { } detection) _detector.Threshold = detection.Threshold;
            else EndListening();
            Emit(new RealtimeSessionChanged(false, Id, after));
            if (before.TurnDetection == null)
            {
                // What the client has not committed is listened to as well.
                _framed = 0;
                Listen();
            }
            GoNext();
            ReadSoon(AfterOptions);
        });

        /// <summary>The user's audio, in the session's input encoding.</summary>
        public void AppendAudio(byte[] audio, string? eventId = null) => Request(eventId, () => Hear(audio));

        /// <summary>The audio so far is a turn of the user's. No reply starts (<see cref="CreateResponse"/> asks for it).</summary>
        public void CommitAudio(string? eventId = null) => Request(eventId, Commit);

        /// <summary>Forget the audio that is not committed.</summary>
        public void ClearAudio(string? eventId = null) => Request(eventId, Clear);

        /// <summary>Put an item into the conversation: after <paramref name="previousItemId"/>, at its start ("root") or at its end
        /// (null).</summary>
        public void CreateItem(RealtimeItem item, string? previousItemId = null, string? eventId = null)
            => Request(eventId, () => Insert(item, previousItemId));

        public void DeleteItem(string itemId, string? eventId = null) => Request(eventId, () => Delete(itemId));

        public void RetrieveItem(string itemId, string? eventId = null) => Request(eventId, () => Retrieve(itemId));

        /// <summary>The user heard only so much of a spoken reply: what the session itself reckons is replaced.</summary>
        public void TruncateItem(string itemId, int audioEndMs, string? eventId = null) => Request(eventId, () => Truncate(itemId, audioEndMs));

        public void CreateResponse(RealtimeResponseOptions? options, string? eventId = null) => Request(eventId, () => Create(options ?? new(), eventId));

        /// <summary>Stop a response: the conversation's where <paramref name="responseId"/> is null.</summary>
        public void CancelResponse(string? responseId = null, string? eventId = null) => Request(eventId, () => Cancel(responseId));

        /// <summary>Tell the client, in its turn, that a request of theirs cannot be done.</summary>
        public void Refuse(RealtimeRequestException reason, string? eventId = null) => Request(eventId, () => throw reason);

        /// <summary>Completes once every request made so far has been done. Who takes them from far away makes no more before: else
        /// they would pile up here.</summary>
        public Task CaughtUpAsync()
        {
            var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            if (!_work.Writer.TryWrite(done.SetResult)) done.SetResult();
            return done.Task;
        }

        /// <summary>End the session soon: what it has told until then can still be read from <see cref="Events"/>.</summary>
        public void Leave() => _work.Writer.TryWrite(End);

        public async ValueTask DisposeAsync()
        {
            Leave();
            _work.Writer.TryComplete();
            await _loop.ConfigureAwait(false);
            await _model.DisposeAsync().ConfigureAwait(false);
            _ending.Dispose();
        }

        private void Request(string? eventId, Action action) => _work.Writer.TryWrite(() =>
        {
            if (_ending.IsCancellationRequested) return;
            try
            {
                action();
            }
            catch (RealtimeRequestException ex)
            {
                Emit(new RealtimeError(false, ex.Code, ex.Param, ex.Message, eventId));
            }
        });

        /// <summary>Do <paramref name="action"/> in turn (a result that came in on another thread).</summary>
        private void Post(Action action) => _work.Writer.TryWrite(() =>
        {
            if (!_ending.IsCancellationRequested) action();
        });

        private async Task RunAsync()
        {
            try
            {
                await foreach (Action action in _work.Reader.ReadAllAsync().ConfigureAwait(false))
                {
                    try
                    {
                        action();
                    }
                    catch (RealtimeRequestException ex)
                    {
                        // A request that had to wait, and cannot be done any more.
                        Emit(new RealtimeError(false, ex.Code, ex.Param, ex.Message, null));
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "realtime session {SessionId}: a step failed", Id);
                        Emit(new RealtimeError(true, "internal_error", null, "The server failed to handle an event of this session.", null));
                    }
                }
            }
            finally
            {
                _ending.Cancel();
                _events.Writer.TryComplete();
                try { await Task.WhenAll(_running.ToArray()).ConfigureAwait(false); } catch { /* each reported its own */ }
                try { Directory.Delete(_directory, recursive: true); }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    _logger.LogWarning("realtime session {SessionId}: its clips could not be deleted: {Error}", Id, ex.Message);
                }
            }
        }

        private static string NewDirectory()
        {
            string directory = Directory.CreateTempSubdirectory(DirectoryPrefix).FullName;
            WorkspaceOwner.Stamp(directory);
            return directory;
        }

        /// <summary>
        /// Deletes the clips of sessions that did not come to their end: their host was killed, or its user quit it in the middle of a call. What somebody said
        /// must not stay on the disk for that. For the start of a host; others may be running beside it.
        /// </summary>
        public static void SweepOrphans(ILogger logger)
        {
            try
            {
                foreach (string directory in Directory.EnumerateDirectories(Path.GetTempPath(), DirectoryPrefix + "*"))
                {
                    // (One without an owner is about to get it, or belongs to an older version, which may be running.)
                    if (WorkspaceOwner.IsHeldByALiveProcess(directory)
                        || !WorkspaceOwner.IsStamped(directory) && Directory.GetLastWriteTimeUtc(directory) > DateTime.UtcNow.AddDays(-1)) continue;
                    try { Directory.Delete(directory, recursive: true); }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                        logger.LogDebug("The clips of an earlier conversation ({Directory}) could not be deleted: {Error}", directory, ex.Message);
                    }
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                logger.LogWarning("The clips of earlier conversations could not be looked for: {Error}", ex.Message);
            }
        }

        /// <summary>The session is over: everything stops, and nothing more is told.</summary>
        private void End()
        {
            _ending.Cancel();
            _events.Writer.TryComplete();
            _work.Writer.TryComplete();
        }

        /// <summary>Run <paramref name="work"/> beside the queue; it posts what comes of it.</summary>
        private void Start(Func<Task> work)
        {
            _running.RemoveWhere(task => task.IsCompleted);
            _running.Add(Task.Run(work));
        }

        private void Emit(RealtimeEvent told) => _events.Writer.TryWrite(told);

        /// <summary>The model went away under the session: it cannot go on.</summary>
        private void ModelGone(Exception why)
        {
            Emit(new RealtimeError(true, "model_unloaded", null, why.Message, null));
            End();
        }

        private static string NewId(string kind) => $"{kind}_{Guid.NewGuid():N}";

        /// <summary>A point in the session: in the user's audio, and on the clock.</summary>
        private readonly record struct Moment(long Samples, long Timestamp);

        private Moment Now => new(_bufferStart + _framed, _time.GetTimestamp());

        /// <summary>Seconds since <paramref name="then"/>, by the user's audio or the clock, whichever says more: audio may come
        /// faster than it was recorded, and may stop while no one speaks.</summary>
        private double Since(Moment then)
            => Math.Max((_bufferStart + _framed - then.Samples) / (double)Rate, _time.GetElapsedTime(then.Timestamp).TotalSeconds);

        private static long Milliseconds(long samples) => samples * 1000 / Rate;

        private static int Samples(double seconds) => (int)Math.Round(seconds * Rate);
    }
}
