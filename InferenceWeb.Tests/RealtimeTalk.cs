// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using TensorSharp;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Media;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Realtime;

namespace InferenceWeb.Tests;

/// <summary>A clock that goes on when the test says so, and what waits for a time with it.</summary>
internal sealed class ManualTime : TimeProvider
{
    private readonly List<Timer> _timers = new();
    private long _now = TimeSpan.TicksPerHour;

    public override long TimestampFrequency => TimeSpan.TicksPerSecond;

    public override long GetTimestamp() => Interlocked.Read(ref _now);

    public void Advance(double seconds)
    {
        long now = Interlocked.Add(ref _now, (long)Math.Round(seconds * TimeSpan.TicksPerSecond));
        Timer[] due;
        lock (_timers)
        {
            due = _timers.Where(timer => timer.Due <= now).ToArray();
            _timers.RemoveAll(timer => timer.Due <= now);
        }
        foreach (Timer timer in due) timer.Fire();
    }

    /// <summary>One that goes off once, as those of <see cref="Task.Delay(TimeSpan, TimeProvider, CancellationToken)"/> do.</summary>
    public override ITimer CreateTimer(TimerCallback callback, object state, TimeSpan dueTime, TimeSpan period)
    {
        var timer = new Timer(this, () => callback(state));
        timer.Change(dueTime, period);
        return timer;
    }

    private sealed class Timer(ManualTime time, Action fire) : ITimer
    {
        public long Due { get; private set; }

        public void Fire() => fire();

        public bool Change(TimeSpan dueTime, TimeSpan period)
        {
            lock (time._timers)
            {
                time._timers.Remove(this);
                if (dueTime < TimeSpan.Zero) return true;
                Due = time.GetTimestamp() + dueTime.Ticks;
                time._timers.Add(this);
                return true;
            }
        }

        public void Dispose()
        {
            lock (time._timers) time._timers.Remove(this);
        }

        public ValueTask DisposeAsync()
        {
            Dispose();
            return ValueTask.CompletedTask;
        }
    }
}

/// <summary>A model to talk to whose every answer the test gives, when it wants to.</summary>
internal sealed class ScriptedRealtimeModel : IRealtimeModel
{
    public const int Rate = 24000;

    private readonly Channel<Reply> _replies = Channel.CreateUnbounded<Reply>();
    private readonly Channel<Question> _questions = Channel.CreateUnbounded<Question>();
    private readonly Channel<Clip> _clips = Channel.CreateUnbounded<Clip>();
    private readonly Channel<string[]> _ahead = Channel.CreateUnbounded<string[]>();

    /// <summary>Questions at 0.2, 0.4 and 0.8 s of silence, and the end of the turn at 1.2 s.</summary>
    public static readonly SpokenTurnPolicy Judge = new()
    {
        Checks = new SpokenTurnCheck[] { new(0.2, 0.9f), new(0.4, 0.6f), new(0.8, 0.3f) },
        LongestSilenceSeconds = 1.2,
        Backchannel = 0.5f,
        HistoryTurns = 3,
        HistorySpeechSeconds = 60,
    };

    public string Name => "scripted";

    public IReadOnlyList<string> Voices { get; init; } = new[] { "one", "two" };

    public int SpeechRate => Rate;

    public int Window { get; init; }

    public SpokenTurnPolicy TurnPolicy { get; init; }

    public bool Transcribes { get; init; } = true;

    public bool Sees { get; init; }

    public bool HearsItsReplies { get; init; }

    public string InterruptedReplyMark => " [cut]";

    public bool Disposed { get; private set; }

    public string LanguageOf(string text)
        => string.IsNullOrWhiteSpace(text) ? null : text.Any(c => c is >= '一' and <= '鿿') ? "zh" : text.Any(char.IsAsciiLetter) ? "en" : null;

    /// <summary>The next reply the session asks for.</summary>
    public Task<Reply> NextReply() => Next(_replies.Reader, "the session asked for no reply");

    /// <summary>The next question about the user's turn.</summary>
    public Task<Question> NextQuestion() => Next(_questions.Reader, "the session asked nothing about the turn");

    /// <summary>The next clip to write down.</summary>
    public Task<Clip> NextClip() => Next(_clips.Reader, "the session had nothing to write down");

    /// <summary>The next question about the language the user speaks, where the model wants to know it (<see cref="WantsLanguage"/>).</summary>
    public Task<LanguageQuestion> NextLanguageQuestion() => Next(_languages.Reader, "the session did not ask for the user's language");

    public bool WantsLanguage { get; set; }

    public bool AskedForLanguage => _languages.Reader.TryPeek(out _);

    private readonly Channel<LanguageQuestion> _languages = Channel.CreateUnbounded<LanguageQuestion>();

    /// <summary>How much of the user's turn a question about its language is about, and in which conversation.</summary>
    internal sealed record LanguageQuestion(double Seconds, string Clip, RealtimeReplyRequest Conversation)
    {
        public TaskCompletionSource<string> Told { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    private RealtimeReplyRequest _before;

    public bool NeedsLanguageAfter(RealtimeReplyRequest conversation)
    {
        _before = conversation;
        return WantsLanguage;
    }

    public Task<string> LanguageOfTurnAsync(string clip, CancellationToken cancellationToken)
    {
        var question = new LanguageQuestion(Seconds(clip), clip, _before);
        _languages.Writer.TryWrite(question);
        return question.Told.Task.WaitAsync(cancellationToken);
    }

    /// <summary>The next conversation to read ahead, a line a message as <see cref="Reply.Heard"/> has them.</summary>
    public Task<string[]> NextReadAhead() => Next(_ahead.Reader, "the session had nothing read ahead");

    public bool AskedToReadAhead => _ahead.Reader.TryPeek(out _);

    /// <summary>Whether the session asked for something that no test has taken yet.</summary>
    public bool AskedForReply => _replies.Reader.TryPeek(out _);

    public bool AskedAboutTurn => _questions.Reader.TryPeek(out _);

    public bool AskedToWriteDown => _clips.Reader.TryPeek(out _);

    private static async Task<T> Next<T>(ChannelReader<T> from, string missing)
    {
        using var patience = new CancellationTokenSource(RealtimeTalk.Patience);
        try
        {
            return await from.ReadAsync(patience.Token);
        }
        catch (OperationCanceledException)
        {
            throw new TimeoutException(missing);
        }
    }

    public bool ReadsAhead { get; init; }

    public bool FailsToReadAhead { get; set; }

    /// <summary>Reading ahead takes until then (null: no time).</summary>
    public TaskCompletionSource HasRead { get; init; }

    public Task ReadAheadAsync(RealtimeReplyRequest conversation, CancellationToken cancellationToken)
    {
        _ahead.Writer.TryWrite(conversation.History.Select(Reply.Describe).ToArray());
        return FailsToReadAhead ? Task.FromException(new InvalidOperationException("no memory")) : HasRead?.Task.WaitAsync(cancellationToken) ?? Task.CompletedTask;
    }

    public async Task<SpokenTurnState> JudgeTurnAsync(string clip, string language, string lastReply, RealtimeReplyRequest within, CancellationToken cancellationToken)
    {
        var question = new Question(Seconds(clip), language, lastReply, within, cancellationToken);
        _questions.Writer.TryWrite(question);
        return await question.Answered.Task.WaitAsync(cancellationToken);
    }

    public async IAsyncEnumerable<ChatStreamUpdate> ReplyAsync(RealtimeReplyRequest request, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var reply = new Reply(request, cancellationToken);
        _replies.Writer.TryWrite(reply);
        await foreach (ChatStreamUpdate update in reply.Updates.Reader.ReadAllAsync(cancellationToken)) yield return update;
    }

    public async IAsyncEnumerable<string> TranscribeAsync(string clip, RealtimeTranscription options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var asked = new Clip(clip, Seconds(clip), options);
        _clips.Writer.TryWrite(asked);
        await foreach (string piece in asked.Pieces.Reader.ReadAllAsync(cancellationToken)) yield return piece;
    }

    /// <summary>What was asked to be written down along with the user, and not looked at by the test yet.</summary>
    public ConcurrentQueue<Words> WrittenAlong { get; } = new();

    public bool WritesAlong { get; init; }

    public ISpokenWords WriteAlong(string clip, ISpokenWords earlier, RealtimeTranscription options, string likely, bool ends)
    {
        earlier?.Stop();
        var words = new Words(clip, Seconds(clip), options.Language, likely, (Words)earlier, ends);
        WrittenAlong.Enqueue(words);
        return words;
    }

    /// <summary>The next of them, which there is already.</summary>
    public Words NextWords() => WrittenAlong.TryDequeue(out Words words) ? words : throw new InvalidOperationException("the session had nothing written down");

    /// <summary>A clip that is written down along with the user, and what it goes on from: the test says when that is done, and what it came to.</summary>
    internal sealed record Words(string Path, double Seconds, string Language, string Likely, Words Earlier, bool Ends) : ISpokenWords
    {
        private readonly TaskCompletionSource _written = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public bool IsStopped => _written.Task.IsCanceled;

        public bool IsWhole => Earlier is not { Certain.Length: > 0 };

        private string _text = "";

        public string Certain { get; private set; } = "";

        public double Share => Certain.Length == 0 ? 0 : Certain.Length / (double)Math.Max(Certain.Length, _text.Length);

        public async IAsyncEnumerable<string> ReadAsync([EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await _written.Task.WaitAsync(cancellationToken);
            yield return _text;
        }

        public void Write(string certain, string text = null)
        {
            (Certain, _text) = (certain, text ?? certain);
            _written.SetResult();
        }

        /// <summary>It has come to that so far.</summary>
        public void Begin(string certain) => Certain = certain;

        public void Stop() => _written.TrySetCanceled();
    }

    /// <summary>The clips nothing more is wanted of.</summary>
    public ConcurrentQueue<string> Forgotten { get; } = new();

    public void Forget(string clip) => Forgotten.Enqueue(clip);

    public ValueTask DisposeAsync()
    {
        Disposed = true;
        return ValueTask.CompletedTask;
    }

    /// <summary>How long a 16-bit mono WAV file of the session's is.</summary>
    private static double Seconds(string clip)
    {
        byte[] file = File.ReadAllBytes(clip);
        return (file.Length - 44) / 2.0 / BitConverter.ToInt32(file, 24);
    }

    /// <summary>A question about the user's turn: how much of their speech it is about, and what it says.</summary>
    internal sealed record Question(double Seconds, string Language, string LastReply, RealtimeReplyRequest Within, CancellationToken Stop)
    {
        public TaskCompletionSource<SpokenTurnState> Answered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public void Answer(float finished, float backchannel = 0)
            => Answered.SetResult(new SpokenTurnState(finished, Math.Max(0, 1 - finished - backchannel), backchannel, 0));
    }

    /// <summary>A clip to write down.</summary>
    internal sealed record Clip(string Path, double Seconds, RealtimeTranscription Options)
    {
        public Channel<string> Pieces { get; } = Channel.CreateUnbounded<string>();

        public void Say(params string[] pieces)
        {
            foreach (string piece in pieces) Pieces.Writer.TryWrite(piece);
            Pieces.Writer.TryComplete();
        }
    }

    /// <summary>A reply the session asked for; the test says it.</summary>
    internal sealed class Reply
    {
        public Reply(RealtimeReplyRequest request, CancellationToken stop)
        {
            Request = request;
            Stop = stop;
            Heard = request.History.Select(Describe).ToArray();
        }

        public RealtimeReplyRequest Request { get; }

        public CancellationToken Stop { get; }

        public Channel<ChatStreamUpdate> Updates { get; } = Channel.CreateUnbounded<ChatStreamUpdate>();

        /// <summary>The conversation it was given, a line a message: "user [64x48] <1.4s>", "assistant: text", "assistant: calls f({...})".</summary>
        public string[] Heard { get; }

        public Reply Say(string text) => Add(ChatStreamUpdate.Text(text));

        public Reply Speak(double seconds, float level = 0.3f) => Add(ChatStreamUpdate.AudioChunk(RealtimeTalk.Tone(seconds, Rate, level), Rate));

        public Reply Call(string name, Dictionary<string, object> arguments = null)
            => Add(ChatStreamUpdate.Parsed("", "", new[] { new ToolCall { Name = name, Arguments = arguments ?? new() } }));

        public void End(string reason = "eos", int prompt = 100, int reused = 40, int tokens = 7, int frames = 0)
        {
            Add(new ChatStreamUpdate("", true, prompt, tokens, reused, 0, 0, 0, reason)
            {
                SpeechFrames = frames == 0 ? null : Enumerable.Repeat(new[] { 1 }, frames).ToArray(),
            });
            Updates.Writer.TryComplete();
        }

        public void Break(Exception error) => Updates.Writer.TryComplete(error);

        /// <summary>The session has taken its end: what could stop it is gone.</summary>
        public async Task Taken()
        {
            for (int i = 0; i < 6000; i++)
            {
                try { _ = Stop.WaitHandle; }
                catch (ObjectDisposedException) { return; }
                await Task.Delay(10);
            }
            throw new TimeoutException("the session did not take the reply's end");
        }

        private Reply Add(ChatStreamUpdate update)
        {
            Updates.Writer.TryWrite(update);
            return this;
        }

        internal static string Describe(ChatMessage message)
        {
            string text = message.Role;
            foreach (string picture in message.ImagePaths ?? new())
            {
                (int width, int height) = MediaCodecs.Image.ReadDimensions(File.ReadAllBytes(picture));
                text += $" [{width}x{height}]";
            }
            foreach (string clip in message.AudioPaths ?? new()) text += FormattableString.Invariant($" <{Seconds(clip):F1}s>");
            if (!string.IsNullOrEmpty(message.Content)) text += ": " + message.Content;
            foreach (ToolCall call in message.ToolCalls ?? new())
                text += $" calls {call.Name}({string.Join(", ", call.Arguments.Select(a => $"{a.Key}={a.Value}"))})";
            return text;
        }
    }
}

/// <summary>
/// A live conversation in a test: the test is the user, the client and (<see cref="ScriptedRealtimeModel"/>) the model, and the
/// clock goes on only as the user's audio does. What the client is told is kept in <see cref="Told"/>.
/// </summary>
internal sealed class RealtimeTalk : IAsyncDisposable
{
    /// <summary>How long a test waits for what must come.</summary>
    public static readonly TimeSpan Patience = TimeSpan.FromSeconds(60);

    private readonly Notes _notes = new();
    private int _taken, _fences;

    public RealtimeTalk(RealtimeSessionOptions options = null, ScriptedRealtimeModel model = null)
    {
        Model = model ?? new ScriptedRealtimeModel();
        Options = options ?? new RealtimeSessionOptions();
        Session = new RealtimeSession(Model, Options, _notes, Time);
    }

    public ManualTime Time { get; } = new();

    public ScriptedRealtimeModel Model { get; }

    public RealtimeSessionOptions Options { get; }

    public RealtimeSession Session { get; }

    /// <summary>Everything the client has been told, in order.</summary>
    public List<RealtimeEvent> Told { get; } = new();

    public ValueTask DisposeAsync() => Session.DisposeAsync();

    /// <summary>The user speaks into the microphone, whose audio comes as it is recorded.</summary>
    public Task Speak(double seconds) => Stream(seconds, 0.3f);

    /// <summary>The user is silent; the microphone is on.</summary>
    public Task Pause(double seconds) => Stream(seconds, 0);

    private async Task Stream(double seconds, float level)
    {
        const double piece = 0.02;
        for (int i = (int)Math.Round(seconds / piece); i > 0; i--)
        {
            Time.Advance(piece);
            Session.AppendAudio(Encoded(piece, level));
            await Settle();
        }
    }

    /// <summary>Time passes with the microphone off.</summary>
    public void Wait(double seconds) => Time.Advance(seconds);

    /// <summary>The next conversation that is read ahead because the client has told something, and then nothing more for a while.</summary>
    public async Task<string[]> ReadAhead()
    {
        await Settle();
        Wait(0.5);
        return await Model.NextReadAhead();
    }

    /// <summary>Audio in the session's input encoding.</summary>
    public byte[] Encoded(double seconds, float level)
        => RealtimeAudio.Encode(Options.InputEncoding, Tone(seconds, Options.InputEncoding.SampleRate(), level));

    public static float[] Tone(double seconds, int rate, float level)
    {
        var samples = new float[(int)Math.Round(seconds * rate)];
        for (int i = 0; i < samples.Length; i++) samples[i] = level * MathF.Sin(2 * MathF.PI * 200 * i / rate);
        return samples;
    }

    /// <summary>A picture's file.</summary>
    public static byte[] Picture(int width, int height) => MediaCodecs.Image.EncodePng(new byte[width * height * 3], width, height, 3);

    /// <summary>Every request made of the session so far has been worked off, and what it told is in <see cref="Told"/>.</summary>
    public async Task Settle()
    {
        string mark = $"fence-{++_fences}";
        Session.Refuse(new RealtimeRequestException("fence", mark, ""));
        while (!(await Read() is RealtimeError { Code: "fence" } fence && fence.Param == mark)) { }
    }

    /// <summary>The model's answer has reached the session, which has logged <paramref name="words"/> of it: what it logged.</summary>
    public async Task<string> Noted(string words)
    {
        using var patience = new CancellationTokenSource(Patience);
        string line = await _notes.Until(words, patience.Token);
        await Settle();
        return line;
    }

    /// <summary>Everything that the session has logged so far.</summary>
    public IReadOnlyCollection<string> Log => _notes.All;

    /// <summary>The next event of a kind after the last that was waited for: one that was told, or is told soon.</summary>
    public async Task<T> Next<T>(Func<T, bool> wanted = null) where T : RealtimeEvent
    {
        while (true)
        {
            for (; _taken < Told.Count; _taken++)
            {
                if (Told[_taken] is not T found || wanted != null && !wanted(found)) continue;
                _taken++;
                return found;
            }
            await Read();
        }
    }

    /// <summary>The session's end: nothing more is told.</summary>
    public async Task Ended()
    {
        using var patience = new CancellationTokenSource(Patience);
        while (await Session.Events.WaitToReadAsync(patience.Token))
            while (Session.Events.TryRead(out RealtimeEvent told))
                Told.Add(told);
    }

    /// <summary>The kinds of what was told, "SpeechStarted" for a <see cref="RealtimeSpeechStarted"/>; more of the same kind in a row
    /// count once.</summary>
    public string[] Kinds(int from = 0)
    {
        var kinds = new List<string>();
        foreach (RealtimeEvent told in Told.Skip(from))
        {
            string kind = told.GetType().Name["Realtime".Length..];
            if (kinds.Count == 0 || kinds[^1] != kind || kind is "ItemAdded" or "ItemDone") kinds.Add(kind);
        }
        return kinds.ToArray();
    }

    /// <summary>A whole turn of the user's, and the answer to it told to its end.</summary>
    public async Task<RealtimeResponse> Exchange(string answer, double speech = 1.0, double pause = 0.7, double spoken = 0)
    {
        await Speak(speech);
        await Pause(pause);
        ScriptedRealtimeModel.Reply reply = await Model.NextReply();
        reply.Say(answer);
        if (spoken > 0) reply.Speak(spoken);
        reply.End();
        return (await Next<RealtimeResponseDone>()).Response;
    }

    private async Task<RealtimeEvent> Read()
    {
        using var patience = new CancellationTokenSource(Patience);
        try
        {
            RealtimeEvent told = await Session.Events.ReadAsync(patience.Token);
            if (told is not RealtimeError { Code: "fence" }) Told.Add(told);
            return told;
        }
        catch (OperationCanceledException)
        {
            throw new TimeoutException("the session told nothing more after: " + string.Join(", ", Kinds()));
        }
    }

    private sealed class Notes : ILogger
    {
        private readonly Channel<string> _lines = Channel.CreateUnbounded<string>();

        public ConcurrentQueue<string> All { get; } = new();

        public IDisposable BeginScope<TState>(TState state) where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception exception, Func<TState, Exception, string> formatter)
        {
            All.Enqueue(formatter(state, exception));
            _lines.Writer.TryWrite(formatter(state, exception));
        }

        public async Task<string> Until(string words, CancellationToken cancellationToken)
        {
            while (true)
                if (await _lines.Reader.ReadAsync(cancellationToken) is var line && line.Contains(words, StringComparison.Ordinal)) return line;
        }
    }
}
