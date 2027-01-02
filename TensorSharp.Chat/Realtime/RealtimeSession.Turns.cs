// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models.Audio;

namespace TensorSharp.Server.Realtime
{
    /// <summary>The user's side of a live conversation: their audio, and where their turns begin and end.</summary>
    internal sealed partial class RealtimeSession
    {
        /// <summary>A reply is begun this long into a pause, though the turn may not be over: it is told, or dropped, when that is
        /// known.</summary>
        private const double DraftAfter = 0.1;

        /// <summary>... once the user has spoken this long.</summary>
        private const double DraftSpeech = 0.3;

        /// <summary>Which language the user speaks is asked once there is this much speech in their turn, while they go on: their reply has one
        /// thing less to wait for.</summary>
        internal const double LanguageSpeech = 1.2;

        /// <summary>While the user speaks, what they have said is written down after so many seconds of it, and then again after every so many more: less often where that
        /// takes longer than two thirds of them.</summary>
        internal const double WritesFirst = 1.0, WritesEvery = 0.6;

        /// <summary>The user goes on this soon after their turn seemed over: it was not, and the reply to its first part is void.</summary>
        private const double MergeWithin = 2.0;

        /// <summary>Who has heard this much of that reply by then speaks to it; before, they only paused.</summary>
        private const double Noticed = 0.5;

        /// <summary>A hum over a reply counts as one up to this much speech, this soon after it cut the reply (later still where only
        /// silence ended the turn).</summary>
        private const double AsideSpeech = 1.5, AsideWithin = 4.0;

        /// <summary>A client tells a session its options as soon as it has begun, and the items of an earlier conversation after them: that is read ahead once it
        /// has told nothing more for so long.</summary>
        internal static readonly TimeSpan BeforeOptions = TimeSpan.FromSeconds(0.5), AfterOptions = TimeSpan.FromSeconds(0.1);

        /// <summary>What the user said is written down once the reply is this many seconds of speech ahead of its listener. A machine that speaks little faster than they
        /// listen cannot do both: the voice would stand still within a word.</summary>
        internal const double WellAhead = 1.0;

        /// <summary>... The little that is left of what was written down while they spoke, and a turn of no more seconds than that, with less.</summary>
        internal const double LittleAhead = 0.4, LittleToWrite = 4.0;

        /// <summary>The voice may never get that far ahead where the device is slow: so long after its first sound a client that lacks words gets them all the same, and after half
        /// of that the little more is enough for all of the turn. Nor is anything waited for once the voice has stood still for a while: the model thinks, or works. Where no words are
        /// written while the user speaks, the client has none yet, and waits half as long.</summary>
        internal static readonly TimeSpan WritesWithin = TimeSpan.FromSeconds(5), StandsStill = TimeSpan.FromSeconds(0.5);
        private TimeSpan Within => _model.WritesAlong ? WritesWithin : WritesWithin / 2;

        /// <summary>From the user's first sound to the moment it is known for speech, with the audio on its way to them.</summary>
        private const double Reaction = 0.25;

        /// <summary>The audio before the speech that belongs to a turn: OpenAI's default, and what the turn question was tuned with.</summary>
        private const double DefaultPrefix = 0.3, JudgedPrefix = 0.5;

        /// <summary>How much speech it takes to be known for it; the shortest turn a client may commit, and the longest there is.</summary>
        private const double FirstSound = 0.1, ShortestTurn = 0.1, LongestTurn = 600;

        /// <summary>What takes the voice out of the microphone's sound, in the browser or the device, has to learn the room first: half a second into a
        /// conversation's first words it lets the voice through for a moment, as loud as the user (Apple's does, beside a MacBook's loudspeaker), and the
        /// reply broke itself off. Until the voice has been heard for so long, a sound that begins while it plays, or so soon after it, is the user's only
        /// once it has lasted longer than such a moment, the short pauses in it (<see cref="SpeechDetector.Gap"/>) not counted. (Of 214 recorded questions 194 had as much speech
        /// with no longer pause in it, after 0.9 s for most; only 86 had even 0.6 s without any.)</summary>
        internal const double EchoLearnt = 2.0, EchoSound = 0.8, EchoGap = 0.1;
        private const double EchoDelay = 0.25;

        /// <summary>Audio this far ahead of the clock is not being recorded as it comes. What the network held back may come at once,
        /// up to so much.</summary>
        private const double Ahead = 0.5, HeldBack = 5;

        /// <summary>How much of what is ahead is forgotten in a second: a client that sent a lot at once (what it recorded while it
        /// connected) and keeps to the clock since then is a live one again.</summary>
        private const double Forgiven = 0.25;

        private readonly SpeechDetector _detector = new();

        // The user's audio that is in no turn yet, or in the open one, and how much of it the detector has heard.
        private readonly List<float> _buffer = new();
        private StreamingResampler _toModel;
        private long _bufferStart;
        private int _framed;

        // The voice in this conversation: how much of it has been sent, in seconds, and the clock when all of that will have been played.
        private double _voice;
        private long _voiceUntil;

        // How far the audio is ahead of the clock.
        private double _ahead;
        private long _heardAt;

        private Turn _turn;
        private Cut _cut;

        // Where in the audio the last turn seemed to end, and its Turn.Mistaken.
        private (long At, double Mistaken) _end;

        // The conversation that the model was last asked to read ahead, and what stops it; and what puts off the next time (null: nothing is to be read).
        private string _read;
        private CancellationTokenSource _reading, _soon;
        private readonly List<(Entry Question, RealtimeTranscription Options)> _toTranscribe = new();

        /// <summary>The user's words in a turn.</summary>
        private sealed class Transcript
        {
            /// <summary>What was written down last, and the clip of that, where nothing else needs it.</summary>
            public ISpokenWords Last;

            public string Part;

            public bool IsWriting;

            /// <summary>How much of the turn that is, and how much more of it there is to be before it is done again (in seconds).</summary>
            public int Until;

            public double WritesAfter = WritesFirst;

            /// <summary>The turn is over, and it has been written down to its end, or was to be and failed.</summary>
            public bool Ends, HasFailed;

            /// <summary>What the client was told of them, and that this was all.</summary>
            public string Told = "";

            public bool IsTold;
        }

        /// <summary>What the user is saying.</summary>
        private sealed class Turn
        {
            public Transcript Transcript { get; } = new();

            public string ItemId { get; } = NewId("item");

            /// <summary>The reply to what turned out to be this turn's first part, and that part.</summary>
            public Response Merges { get; set; }

            public float[] Before { get; set; }

            /// <summary>The longest pause in it that was taken for its end, in seconds.</summary>
            public double Mistaken { get; set; }

            /// <summary>A reply begun in the present pause.</summary>
            public Response Draft { get; set; }

            /// <summary>The language it began in (null: nothing told it), or null: that has not been asked.</summary>
            public Task<string> Language { get; set; }

            /// <summary>The question with the model about the present pause, and the next to ask.</summary>
            public CancellationTokenSource Asking { get; set; }

            public int NextCheck { get; set; }

            /// <summary>The model's last answer about it, where that counts for the rest of the pause, and how much silence there must be before it
            /// is asked again: the device has the reply to make.</summary>
            public float? Answer { get; set; }

            public double AskAfter { get; set; }

            /// <summary>The likeliest the turn has been finished, and how likely a mere hum it was last.</summary>
            public float Finished { get; set; }

            public float Backchannel { get; set; }

            /// <summary>The model takes it for finished: it is over after so much silence, unless the user goes on.</summary>
            public double? OverAfter { get; set; }

            /// <summary>The clock when the present pause began.</summary>
            public long SilentSince { get; set; }

            /// <summary>The samples from before the user began to speak.</summary>
            public int LeadIn { get; init; }

            /// <summary>What the user's clock showed then (<see cref="Entry.Time"/>).</summary>
            public DateTimeOffset? Time { get; init; }
        }

        /// <summary>A reply that the user's speech cut short, and the words of it they had heard.</summary>
        private sealed record Cut(Response Reply, string Said, Moment At);

        /// <summary>The user's audio comes as it is recorded, not faster (a file).</summary>
        private bool Live => _ahead <= Ahead;

        private void Hear(byte[] audio)
        {
            float[] samples = _toModel.Add(RealtimeAudio.Decode(_options.InputEncoding, audio));
            // What the detector has heard goes with its turn; the rest waits for the client, or for the model's answer about a turn.
            if (_buffer.Count - (_options.TurnDetection == null ? 0 : _framed) + samples.Length > Samples(LongestTurn))
                throw new RealtimeRequestException("input_audio_buffer_full", "audio",
                    $"{LongestTurn / 60:0} minutes of audio wait in the input audio buffer, the most there may be: commit it, clear it or send the next more slowly.");
            long now = _time.GetTimestamp();
            if (_heardAt != 0)
            {
                double passed = _time.GetElapsedTime(_heardAt, now).TotalSeconds;
                _ahead = Math.Max(-HeldBack, _ahead - passed);
                _ahead -= Math.Clamp(_ahead, 0, passed * Forgiven);
            }
            _heardAt = now;
            _ahead += samples.Length / (double)Rate;
            _buffer.AddRange(samples);
            Listen();
        }

        /// <summary>Put the audio that has come through the detector, frame by frame.</summary>
        private void Listen()
        {
            while (_options.TurnDetection is { } detection && _buffer.Count - _framed >= SpeechDetector.FrameSamples)
            {
                // Audio that is ahead of the clock waits for the model's answer, as a live pause would have.
                if (_turn?.Asking != null && !Live) return;
                if (_detector is { InTurn: false, SpeechSeconds: 0 }) (_detector.Beginning, _detector.Gap) = MayHearItself ? (EchoSound, EchoGap) : (FirstSound, 0);
                SpeechFrame frame = _detector.Next(Buffered(_framed, SpeechDetector.FrameSamples));
                _framed += SpeechDetector.FrameSamples;
                switch (frame)
                {
                    case SpeechFrame.Quiet:
                        int kept = Prefix(detection) + Samples(Late);
                        if (_framed > kept + Rate) DropAudio(_framed - kept);
                        break;
                    case SpeechFrame.Began:
                        DropAudio(Math.Max(0, _framed - Prefix(detection) - Samples(Late)));
                        _turn = new Turn { LeadIn = Math.Max(0, _framed - Samples(_detector.SoundSeconds)), Time = UsersTime };
                        Emit(new RealtimeSpeechStarted(Milliseconds(_bufferStart), _turn.ItemId));
                        if (detection.Interrupts) Interrupt(_turn);
                        // (What they did not hear of the last reply has left it.)
                        ReadAhead();
                        break;
                    case SpeechFrame.Resumed:
                        StopAsking(_turn);
                        DropDraft();
                        _turn.NextCheck = 0;
                        _turn.Answer = null;
                        _turn.AskAfter = 0;
                        _turn.OverAfter = null;
                        break;
                    case SpeechFrame.Silence:
                        Pause(_turn, detection);
                        break;
                }
                if (frame is SpeechFrame.Speech or SpeechFrame.Resumed && _turn is { Language: null } && _detector.SpeechSeconds >= LanguageSpeech) AskLanguage(_turn);
                if (frame is SpeechFrame.Speech or SpeechFrame.Resumed && _turn != null) WriteAlong(_turn);
                if (_turn != null && _framed > Samples(LongestTurn)) EndTurn();
            }
        }

        /// <summary>How much later than others the sound that begins now is known for speech (<see cref="EchoSound"/>).</summary>
        private double Late => Math.Max(0, _detector.SoundSeconds - FirstSound);

        /// <summary>How much of the voice the user has not heard yet, in seconds (less than none: since when they have heard it all).</summary>
        private double VoiceLeft => _time.GetElapsedTime(_time.GetTimestamp(), _voiceUntil).TotalSeconds;

        private double VoiceHeard => _voice - Math.Max(0, VoiceLeft);

        /// <summary>A sound that begins now may be the voice's own (<see cref="EchoLearnt"/>).</summary>
        private bool MayHearItself => _voice > 0 && Live && VoiceLeft > -EchoDelay && VoiceHeard < EchoLearnt;

        /// <summary>The client has more of the voice to play.</summary>
        private void Plays(double seconds)
        {
            _voiceUntil = Math.Max(_voiceUntil, _time.GetTimestamp()) + (long)(seconds * _time.TimestampFrequency);
            _voice += seconds;
        }

        /// <summary>The client plays no more of what it has of it.</summary>
        private void VoiceEnds()
        {
            _voice = VoiceHeard;
            _voiceUntil = 0;
        }

        private int Prefix(RealtimeTurnDetection detection) => Samples(PrefixOf(detection, Judges(detection)).TotalSeconds + FirstSound);

        /// <summary>How much audio from before the speech a turn has.</summary>
        /// <param name="judged">The model says when it is over.</param>
        internal static TimeSpan PrefixOf(RealtimeTurnDetection detection, bool judged)
            => detection.Prefix ?? TimeSpan.FromSeconds(judged ? JudgedPrefix : DefaultPrefix);

        private bool Judges(RealtimeTurnDetection detection) => detection.AsksModel && _model.TurnPolicy != null;

        private Span<float> Buffered(int from, int count) => CollectionsMarshal.AsSpan(_buffer).Slice(from, count);

        private void DropAudio(int samples)
        {
            _buffer.RemoveRange(0, samples);
            _bufferStart += samples;
            _framed = Math.Max(0, _framed - samples);
        }

        /// <summary>The user speaks while a reply is given, or soon after: it stops, and what they did not hear of it was never said.</summary>
        private void Interrupt(Turn turn)
        {
            // (Of the replies before the last, too, only what was heard was said.)
            VoiceEnds();
            double behind = Reaction + Late;
            foreach (Response earlier in _playing.ToArray())
                if (earlier != _reply && earlier.Whole && earlier.HeardSeconds(_time, behind) is var part && part < earlier.SoundSeconds - 0.3)
                    CutShort(earlier, part);
            _playing.Clear();
            if (_reply is not { } reply) return;
            double heard = reply.HeardSeconds(_time, behind);
            // Nothing of it has reached the user: they are still in the turn it answers.
            bool unheard = Live && reply.Speaks && heard <= 0 && (!reply.Over || reply.SpeechSeconds > 0);
            bool cut = true;
            // A reply they heard to its end has answered them: what they say now is a new turn.
            bool answered = reply.Speaks && reply.Over && reply.Whole && heard >= reply.SoundSeconds;
            if (!reply.Over) Close(reply, RealtimeResponseStatus.Cancelled, heard, userSpoke: true);
            else if (reply.Speaks && reply.Whole && heard < reply.SoundSeconds - 0.3) CutShort(reply, heard);
            else cut = false;
            if (cut && _logger.IsEnabled(LogLevel.Debug))
                _logger.LogDebug("realtime {SessionId}: the user spoke {Heard:F1}s into {Seconds:F1}s of a reply", Id, heard, reply.SpeechSeconds);
            if (reply.CalledFunction || answered) return;
            // Nobody hums along to what they do not hear: of this reply, or of the one it goes on from.
            if (cut && (!unheard || !string.IsNullOrEmpty(reply.Prefix))) _cut = new Cut(reply, reply.Said, Now);
            if (reply.Question == null || reply.Heard == null || !unheard && Since(reply.AcceptedAt) - Late >= MergeWithin) return;
            turn.Merges = reply;
            turn.Before = reply.Heard;
            turn.Language = reply.Question.Language;
            turn.Mistaken = heard < Noticed ? Math.Max(_end.Mistaken, (_bufferStart + _framed - _end.At) / (double)Rate - _detector.SoundSeconds) : _end.Mistaken;
            SetAside(reply, true);
        }

        /// <summary>Ask which language the user speaks, if a reply needs to know.</summary>
        private void AskLanguage(Turn turn)
        {
            if (_options.TranscribesOnly || _options.TurnDetection is not { Responds: true }) return;
            if (!_model.NeedsLanguageAfter(RequestFor(s_plain, _entries.Where(entry => !entry.Hidden))))
            {
                turn.Language = s_noLanguage;
                return;
            }
            string clip = WriteClip(TurnSamples(turn), Rate);
            turn.Language = _model.LanguageOfTurnAsync(clip, _ending.Token);
            Start(async () =>
            {
                try
                {
                    await turn.Language.ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is not ModelUnloadedException)
                {
                    // (The reply asks again.)
                    if (!_ending.IsCancellationRequested) _logger.LogDebug(ex, "realtime {SessionId}: the user's language could not be found out", Id);
                }
                finally
                {
                    _model.Forget(clip);
                    DeleteClip(clip);
                }
            });
        }

        private static readonly Task<string> s_noLanguage = Task.FromResult<string>(null);

        /// <summary>Read the conversation ahead once the client has told nothing more for so long.</summary>
        private void ReadSoon(TimeSpan after)
        {
            if (!_model.ReadsAhead) return;
            _soon?.Cancel();
            var soon = CancellationTokenSource.CreateLinkedTokenSource(_ending.Token);
            _soon = soon;
            Task passed = Task.Delay(after, _time, soon.Token);
            Start(async () =>
            {
                await passed.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
                Post(() =>
                {
                    if (_soon == soon)
                    {
                        _soon = null;
                        ReadAhead();
                    }
                    soon.Dispose();
                });
            });
        }

        /// <summary>Have the model read the conversation as far as it has come while nobody waits for it: the next turn follows it.</summary>
        private void ReadAhead()
        {
            if (!_model.ReadsAhead || _active != null || _waiting.Count > 0 || _turn?.Draft != null || _options.TranscribesOnly) return;
            ForgetOldTurns(null);
            RealtimeReplyRequest conversation = RequestFor(s_plain, _entries.Where(entry => !entry.Hidden));
            string now = string.Join('\n', conversation.History.Select(message => $"{message.Role} {message.AudioPaths?[0]} {string.Join(' ', message.ImagePaths ?? new())} {message.Content}")
                .Append(conversation.Language)
                .Concat(conversation.Tools?.Select(tool => $"{JsonSerializer.Serialize(tool)} {tool.ParametersSchemaJson}") ?? Array.Empty<string>()));
            if (now == _read) return;
            _read = now;
            _reading?.Cancel();
            var reading = CancellationTokenSource.CreateLinkedTokenSource(_ending.Token);
            _reading = reading;
            CancellationToken stop = reading.Token;
            Start(async () =>
            {
                Exception failure = null;
                try
                {
                    await _model.ReadAheadAsync(conversation, stop).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    failure = ex;
                }
                Post(() =>
                {
                    if (failure != null && !stop.IsCancellationRequested)
                    {
                        // The next reply reads it then, or says what is wrong.
                        _read = null;
                        _logger.LogDebug(failure, "realtime {SessionId}: the conversation could not be read ahead", Id);
                    }
                    if (_reading == reading) _reading = null;
                    reading.Dispose();
                });
            });
        }

        /// <summary>A reply and the turn it answers leave the conversation the model sees, or come back to it.</summary>
        private static void SetAside(Response reply, bool aside)
        {
            if (reply.Question != null) reply.Question.Hidden = aside;
            if (reply.Message != null) reply.Message.Hidden = aside;
        }

        /// <summary>One more frame of silence within the turn: begin the reply, ask the model, or take the turn as over.</summary>
        private void Pause(Turn turn, RealtimeTurnDetection detection)
        {
            double silence = _detector.SilenceSeconds;
            if (silence <= 1.5 * SpeechDetector.FrameSamples / Rate) turn.SilentSince = _time.GetTimestamp();
            if (turn.Draft == null && detection.Responds && !_options.TranscribesOnly && _active == null && _waiting.TrueForAll(next => next.IsPlain)
                && silence >= DraftAfter && _detector.SpeechSeconds >= DraftSpeech)
            {
                turn.Draft = Begin(new Waiting(s_plain, Said(turn, out float[] heard), heard), held: true);
                if (Judges(detection) && _model.TurnPolicy.AsksWithReply && turn.Asking == null && turn.NextCheck == 0 && !MayBeAside)
                {
                    // With the reply, and about the same clip.
                    turn.NextCheck = 1;
                    Ask(turn, float.PositiveInfinity, turn.Draft.Question.Clip, isOwn: false, turn.Draft.Request);
                }
            }
            if (!Judges(detection))
            {
                if (silence >= detection.Silence.TotalSeconds) EndTurn();
                return;
            }
            SpokenTurnPolicy policy = _model.TurnPolicy;
            int last = policy.Checks.Count - 1;
            if (silence >= turn.OverAfter)
            {
                EndTurn();
                return;
            }
            if (turn.OverAfter == null && turn.Answer >= policy.EnoughAfter(silence))
            {
                TakeForFinished(turn);
                if (_turn == null) return;
            }
            if (turn.Asking == null && turn.OverAfter == null && last >= 0 && silence >= turn.AskAfter)
            {
                // Past the last of the model's own questions, for a client that waits longer: once a second.
                SpokenTurnCheck check = policy.Checks[Math.Min(turn.NextCheck, last)];
                if (silence >= check.SilenceSeconds + Math.Max(0, turn.NextCheck - last)) Ask(turn, check.Finished, silence);
            }
            if (silence < (detection.LongestSilence?.TotalSeconds ?? policy.LongestSilenceSeconds)) return;
            if (IsAside(turn, turn.Finished, AsideWithin + policy.LongestSilenceSeconds)) GoOn(turn);
            else EndTurn();
        }

        /// <summary>Ask the model whether the user has finished; it is so if that is at least <paramref name="enough"/> likely.</summary>
        private void Ask(Turn turn, float enough, double silence)
        {
            IReadOnlyList<SpokenTurnCheck> checks = _model.TurnPolicy.Checks;
            RealtimeReplyRequest within = _model.TurnPolicy.AsksWithReply && !MayBeAside ? turn.Draft?.Request : null;
            // (The answer to one question within a conversation counts for every check there is until it comes.)
            do turn.NextCheck++;
            while (within != null && turn.NextCheck < checks.Count && checks[turn.NextCheck].SilenceSeconds <= silence);
            Ask(turn, enough, WriteClip(TurnSamples(turn), Rate), isOwn: true, within);
        }

        private void Ask(Turn turn, float enough, string clip, bool isOwn, RealtimeReplyRequest within)
        {
            var asking = CancellationTokenSource.CreateLinkedTokenSource(_ending.Token);
            turn.Asking = asking;
            CancellationToken stop = asking.Token;
            string said = Said().FirstOrDefault(), language = NamedLanguage ?? LikelyLanguage;
            double askedAt = _detector.SilenceSeconds;
            Start(async () =>
            {
                SpokenTurnState? answer = null;
                Exception error = null;
                try
                {
                    answer = await _model.JudgeTurnAsync(clip, language, said, within, stop).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    error = ex;
                }
                if (isOwn) DeleteClip(clip);
                Post(() =>
                {
                    bool current = turn.Asking == asking;
                    if (current) turn.Asking = null;
                    asking.Dispose();
                    if (current && within != null)
                    {
                        // Its questions take a third of the device's time at most.
                        turn.AskAfter = _detector.SilenceSeconds + 2 * (_detector.SilenceSeconds - askedAt);
                        turn.Answer = answer?.Finished;
                        enough = _model.TurnPolicy.EnoughAfter(_detector.SilenceSeconds);
                    }
                    if (error is ModelUnloadedException) ModelGone(error);
                    else if (current) Judge(turn, answer, enough, error);
                });
            });
        }

        /// <summary>The user has gone on, or their turn is over: the answer does not matter any more.</summary>
        private static void StopAsking(Turn turn)
        {
            turn.Asking?.Cancel();
            turn.Asking = null;
        }

        private void Judge(Turn turn, SpokenTurnState? answer, float enough, Exception error)
        {
            if (answer is { } state)
            {
                turn.Finished = Math.Max(turn.Finished, state.Finished);
                turn.Backchannel = state.Backchannel;
                if (_logger.IsEnabled(LogLevel.Debug))
                    _logger.LogDebug("realtime {SessionId}: {Silence:F2}s into a pause the turn is finished with P={Finished:F2} (enough: {Enough:F2}), a hum with P={Backchannel:F2}",
                        Id, _detector.SilenceSeconds, state.Finished, enough, state.Backchannel);
                if (IsAside(turn, state.Finished, AsideWithin)) GoOn(turn);
                else if (state.Finished >= enough) TakeForFinished(turn);
            }
            else
            {
                // The silence decides without it.
                _logger.LogWarning("realtime {SessionId}: the model could not be asked about the user's turn: {Error}", Id, error?.Message);
            }
            Listen();
        }

        /// <summary>The model takes the user's turn for finished: it is over, a long one a little later.</summary>
        private void TakeForFinished(Turn turn)
        {
            double spoken = SecondsOf(turn) - turn.LeadIn / (double)Rate - _detector.SilenceSeconds;
            if (_model.TurnPolicy.LeastSilence?.Invoke(spoken, turn.Mistaken) is double least && least > _detector.SilenceSeconds) turn.OverAfter = least;
            else EndTurn();
        }

        /// <summary>The user only hummed along to a reply, which stopped for it.</summary>
        private bool IsAside(Turn turn, float finished, double within)
            => Hums(within) && turn.Backchannel >= _model.TurnPolicy.Backchannel && turn.Backchannel > finished;

        /// <summary>What the user says cut a reply a moment ago and is as short as a hum.</summary>
        private bool Hums(double within) => _cut is { } cut && Since(cut.At) < within && _detector.SpeechSeconds < AsideSpeech && UserHasTheFloor;

        /// <summary>It may turn out to be one: that is asked in the longer question.</summary>
        private bool MayBeAside => Hums(AsideWithin + _model.TurnPolicy.LongestSilenceSeconds);

        private double SecondsOf(Turn turn) => ((turn.Before?.Length ?? 0) + _framed) / (double)Rate;

        /// <summary>What the turn sounds like so far, with what was said before it where it goes on from there.</summary>
        private float[] TurnSamples(Turn turn)
        {
            ReadOnlySpan<float> now = Buffered(0, _framed);
            if (turn.Before == null) return now.ToArray();
            var all = new float[turn.Before.Length + now.Length];
            turn.Before.CopyTo(all, 0);
            now.CopyTo(all.AsSpan(turn.Before.Length));
            return all;
        }

        private Entry Said(Turn turn) => Said(turn, out _);

        /// <summary>The turn so far as an entry that is not in the conversation yet.</summary>
        private Entry Said(Turn turn, out float[] samples)
        {
            samples = TurnSamples(turn);
            string clip = WriteClip(samples, Rate);
            return new Entry
            {
                Item = new RealtimeItem { Id = turn.ItemId, Role = "user", Content = new[] { new RealtimeContent(RealtimeContentKind.InputAudio) } },
                Clip = clip,
                Sound = turn.Before == null ? clip : WriteClip(Buffered(0, _framed), Rate),
                Seconds = samples.Length / (double)Rate,
                Language = turn.Language,
                Transcript = turn.Transcript,
                Time = turn.Time,
            };
        }

        /// <summary>The user has finished: their turn joins the conversation, and is answered.</summary>
        private void EndTurn()
        {
            Turn turn = _turn;
            Response draft = turn.Draft;
            turn.Draft = null;
            float[] heard = draft?.Heard;
            Entry question = draft?.Question ?? Said(turn, out heard);
            double silence = _detector.SilenceSeconds;
            _cut = null;
            CloseTurn(turn, question);
            if (_options.TurnDetection is { Responds: true } && !_options.TranscribesOnly)
            {
                if (_logger.IsEnabled(LogLevel.Debug))
                    _logger.LogDebug("realtime {SessionId}: a turn of {Seconds:F1}s ended after {Silence:F2}s of silence{Draft}",
                        Id, question.Seconds, silence, draft != null ? ", its reply begun" : "");
                // Its answer is one to everything before it, a function's result included.
                _waiting.RemoveAll(next => next.IsPlain);
                if (draft != null && _active == null && _waiting.Count == 0)
                {
                    Release(draft, turn.SilentSince);
                }
                else
                {
                    if (draft != null) Drop(draft);
                    _waiting.Add(new Waiting(s_plain, question, heard) { SilentSince = turn.SilentSince });
                }
            }
            else if (draft != null)
            {
                Drop(draft);
            }
            GoNext();
        }

        /// <summary>The user only hummed: the reply they hummed along to goes on where it stopped.</summary>
        private void GoOn(Turn turn)
        {
            Cut cut = _cut;
            _cut = null;
            DropDraft();
            if (turn.Merges != null) SetAside(turn.Merges, false);
            Entry hum = Said(turn);
            hum.Hidden = true;
            CloseTurn(turn, hum);
            // Its words are in the reply that goes on from them, once that has any of its own.
            Entry from = cut.Reply.Message ?? cut.Reply.GoesOnFrom;
            if (from != null) from.Hidden = true;
            if (_logger.IsEnabled(LogLevel.Debug)) _logger.LogDebug("realtime {SessionId}: the user only hummed, and the reply goes on", Id);
            _waiting.Insert(0, new Waiting(cut.Reply.Asked) { Said = string.IsNullOrWhiteSpace(cut.Said) ? null : cut.Said, GoesOnFrom = from, SilentSince = turn.SilentSince });
            GoNext();
        }

        /// <summary>What waited for the user to finish.</summary>
        private void GoNext()
        {
            BeginNext();
            // The reply goes first: it is what the user waits for.
            if (_active == null) TranscribeWaiting();
        }

        private void CloseTurn(Turn turn, Entry question)
        {
            StopAsking(turn);
            _end = (_bufferStart + _framed - Samples(_detector.SilenceSeconds), turn.Mistaken);
            Emit(new RealtimeSpeechStopped(Milliseconds(_bufferStart + _framed), turn.ItemId));
            _turn = null;
            _detector.EndTurn();
            DropAudio(_framed);
            Join(question);
        }

        /// <summary>What the user said joins the conversation.</summary>
        private void Join(Entry question)
        {
            string previous = _entries.LastOrDefault()?.Item.Id;
            Emit(new RealtimeAudioCommitted(previous, question.Item.Id));
            _entries.Add(question);
            Emit(new RealtimeItemAdded(previous, question.Item));
            Emit(new RealtimeItemDone(previous, question.Item));
            if (_options.Transcription is { } options) _toTranscribe.Add((question, options));
            else Unwanted(question.Transcript);
        }

        private void Commit()
        {
            Turn turn = _turn;
            // Quiet audio is not kept where the session listens for speech.
            if (turn != null || _options.TurnDetection == null)
            {
                NewStream(keep: true);
                _framed = _buffer.Count;
            }
            else
            {
                _framed = 0;
            }
            if (_framed < Samples(ShortestTurn))
                throw new RealtimeRequestException("input_audio_buffer_commit_empty", null,
                    $"Error committing input audio buffer: buffer too small. Expected at least 100ms of audio, but buffer only has {Milliseconds(_framed)}ms of audio.");
            DropDraft();
            Entry question = Said(turn ?? new Turn { Time = UsersTime });
            if (turn != null)
            {
                CloseTurn(turn, question);
            }
            else
            {
                DropAudio(_framed);
                Join(question);
            }
            GoNext();
        }

        private void Clear()
        {
            DropDraft();
            EndListening();
            NewStream(keep: false);
            DropAudio(_buffer.Count);
            _framed = 0;
            Emit(new RealtimeAudioCleared());
            GoNext();
        }

        /// <summary>No turn is open any more, and what it was to replace stands.</summary>
        private void EndListening()
        {
            _detector.EndTurn();
            if (_turn == null) return;
            StopAsking(_turn);
            Unwanted(_turn.Transcript);
            if (_turn.Merges is { } reply) SetAside(reply, false);
            _turn = null;
        }

        /// <summary>The next of the user's audio does not go on from the last, whose very end is taken or not.</summary>
        private void NewStream(bool keep)
        {
            if (keep) _buffer.AddRange(_toModel.Add(default, last: true));
            _toModel = new StreamingResampler(_options.InputEncoding.SampleRate(), Rate);
        }

        /// <summary>The turn is not over after all, or the conversation is another now: the reply begun in its pause was for nothing.</summary>
        private void DropDraft()
        {
            if (_turn?.Draft is not { } draft) return;
            _turn.Draft = null;
            draft.Unwanted = true;
            Drop(draft);
            if (draft.Stop == null) Discard(draft.Question);
        }

        /// <summary>What an entry that never joined the conversation leaves behind.</summary>
        private void Discard(Entry question)
        {
            _model.Forget(question.Clip);
            DeleteClip(question.Clip);
            DeleteClip(question.Sound);
        }

        private static void Drop(Response draft)
        {
            draft.Over = true;
            draft.Stop?.Cancel();
        }

        // ---- the user's words, where the client wants them

        /// <summary>Write down what the user has said so far, while they go on and nobody waits for the model: the client shows it as they speak.</summary>
        private void WriteAlong(Turn turn)
        {
            if (!_model.WritesAlong || _options.Transcription is not { } options || !Live || _active != null || _waiting.Count > 0 || _reading != null) return;
            Transcript said = turn.Transcript;
            if (said.IsWriting || _framed - Math.Max(said.Until, turn.LeadIn) < Samples(said.WritesAfter)) return;
            said.Until = _framed;
            WriteOn(turn.ItemId, said, WriteClip(Buffered(0, _framed), Rate), options);
        }

        /// <summary>Have more of a turn written down, from the words on that are certain.</summary>
        private void WriteOn(string item, Transcript said, string clip, RealtimeTranscription options)
        {
            long began = _time.GetTimestamp();
            bool ends = said.Ends;
            ISpokenWords words = _model.WriteAlong(clip, said.Last, options, LikelyLanguage, ends);
            ForgetPart(said);
            said.Last = words;
            (said.IsWriting, said.HasFailed) = (true, false);
            if (!ends) said.Part = clip;
            Start(async () =>
            {
                bool failed = false;
                try
                {
                    var text = new StringBuilder();
                    await foreach (string piece in words.ReadAsync(_ending.Token).ConfigureAwait(false))
                    {
                        string all = text.Append(piece).ToString();
                        if (ends) Post(() => Tell(item, said, all));
                    }
                }
                catch (Exception)
                {
                    // (It was stopped; or what goes wrong is told when all of them are written down.)
                    failed = true;
                }
                Post(() =>
                {
                    if (said.Last != words) return;
                    double took = _time.GetElapsedTime(began).TotalSeconds;
                    (said.IsWriting, said.HasFailed) = (false, failed);
                    said.WritesAfter = Math.Max(WritesEvery, 1.5 * took);
                    if (!ends) Tell(item, said, words.Certain);
                    if (_logger.IsEnabled(LogLevel.Debug))
                        _logger.LogDebug("realtime {SessionId}: what the user says was written down {Until} within {Took:F2}s, {Told} letters of it are told", Id,
                            ends ? "to its end" : FormattableString.Invariant($"until {said.Until / (double)Rate:F1}s"), took, said.Told.Length);
                });
            });
        }

        /// <summary>The client is told no more of a turn's words.</summary>
        private void Unwanted(Transcript said)
        {
            if (said == null) return;
            said.IsTold = true;
            ForgetPart(said);
        }

        private void ForgetPart(Transcript said)
        {
            if (said?.Part is not { } part) return;
            said.Part = null;
            said.Last.Stop();
            _model.Forget(part);
            DeleteClip(part);
        }

        /// <summary>Tell more of the user's words, where they go on from those the client has. (What those should have been it is told in the end.)</summary>
        private void Tell(string item, Transcript said, string words)
        {
            if (said.IsTold || words.Length <= said.Told.Length || !words.StartsWith(said.Told, StringComparison.Ordinal)) return;
            Emit(new RealtimeTranscriptDelta(item, words[said.Told.Length..]));
            said.Told = words;
        }

        /// <summary>Write down what was said, where a reply's voice can do without the device for so many seconds: what is left of words that were written down as they were
        /// spoken, and then, where it has nothing else to do at the same time, all of them anew. (The model makes more of a whole sentence than of its
        /// beginning: <see cref="SpokenWords.Sure"/>.)</summary>
        /// <param name="enough">With so many seconds all of them are.</param>
        /// <param name="isLate">What the client lacks is not waited for any longer.</param>
        private void TranscribeWaiting(double ahead = double.PositiveInfinity, double enough = WellAhead, bool isLate = false)
        {
            _toTranscribe.RemoveAll(next =>
            {
                (Entry question, RealtimeTranscription options) = next;
                Transcript said = question.Transcript;
                if (!said.Ends && (ahead >= LittleAhead || isLate) && _model.WritesAlong && question.Seconds - (said.Last?.Share ?? 0) * said.Until / Rate <= LittleToWrite)
                {
                    said.Ends = true;
                    WriteOn(question.Item.Id, said, question.Sound, options);
                }
                // (Once the client has the rest of them, or that is on its way, better ones can wait.)
                bool canWait = said is { Ends: true, HasFailed: false };
                if (ahead < enough && said is not { Ends: true, Last.IsWhole: true } && (canWait || !isLate)) return false;
                if (ahead < double.PositiveInfinity && said is { Ends: true, IsWriting: true, Last.IsWhole: false }) return false;
                ForgetPart(said);
                Transcribe(question, options);
                return true;
            });
        }

        /// <summary>... beside a reply that is being spoken.</summary>
        private void TranscribeBeside(Response reply)
            => TranscribeWaiting(_time.GetElapsedTime(_time.GetTimestamp(), reply.PlayedAt).TotalSeconds,
                _time.GetElapsedTime(reply.FirstAudioAt.Value) < Within / 2 ? WellAhead : LittleAhead);

        /// <summary>... once its voice stands still; and what the client lacks of them at the latest after a while (<see cref="Within"/>). Better ones can wait: the voice would break
        /// off for them.</summary>
        private void TranscribeWithin(Response reply)
        {
            long now = _time.GetTimestamp(), last = reply.FirstAudioAt.Value + Ticks(Within), silent = reply.PlayedAt + Ticks(StandsStill);
            if (now >= silent) TranscribeWaiting();
            else if (now >= last) TranscribeWaiting(0, isLate: true);
            if (_toTranscribe.Count == 0) return;
            long next = _toTranscribe.TrueForAll(waiting => waiting.Question.Transcript is { Ends: true, HasFailed: false }) ? silent : Math.Min(last, silent);
            Task passed = Task.Delay(_time.GetElapsedTime(now, next), _time, _ending.Token);
            Start(async () =>
            {
                await passed.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
                Post(() =>
                {
                    if (!reply.Over && _toTranscribe.Count > 0) TranscribeWithin(reply);
                });
            });
        }

        private long Ticks(TimeSpan time) => (long)(time.TotalSeconds * _time.TimestampFrequency);

        private void Transcribe(Entry question, RealtimeTranscription options)
        {
            string id = question.Item.Id, clip = question.Sound;
            Transcript said = question.Transcript;
            Start(async () =>
            {
                try
                {
                    var text = new StringBuilder();
                    await foreach (string piece in _model.TranscribeAsync(clip, options, _ending.Token).ConfigureAwait(false))
                    {
                        string words = text.Append(piece).ToString();
                        Post(() => Tell(id, said, words));
                    }
                    Post(() =>
                    {
                        string all = text.ToString().Trim();
                        said.IsTold = true;
                        question.Item = question.Item with { Content = new[] { new RealtimeContent(RealtimeContentKind.InputAudio) { Text = all } } };
                        Emit(new RealtimeTranscriptDone(id, all, question.Seconds));
                    });
                }
                catch (Exception ex)
                {
                    Post(() =>
                    {
                        said.IsTold = true;
                        if (ex is ModelUnloadedException) ModelGone(ex);
                        else Emit(new RealtimeTranscriptFailed(id, ex is NotSupportedException ? "transcription_not_supported" : "transcription_failed", ex.Message));
                    });
                }
            });
        }
    }
}
