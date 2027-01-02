// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics.Tensors;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Channels;

using TensorSharp.Models.Audio;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// Sophon-Realtime's voice: speaks texts while they are written, all of them together. A thread of its own works in rounds; a
    /// round takes one frame (80 ms) further every reply that has text for it, each network once for all of them:
    /// <list type="number">
    /// <item>the talker (<see cref="SophonTalkerModel"/>), a slot a reply, reads the last frame's codes and the next text token;</item>
    /// <item>the frame's first code is drawn from its logits, and the predictor (<see cref="SophonCodePredictor"/>) makes the
    /// other 15;</item>
    /// <item>the reply's codec stream (<see cref="SophonCodecStream"/>) makes the samples.</item>
    /// </list>
    /// <para>
    /// A round holds the thinker's GPU lock and takes turns with the engine's steps (<see cref="GpuLockWaiters.EnterInTurn"/>), so
    /// the text goes on while it is spoken. A reply that has spoken all the text it has waits for more: what it says does not
    /// depend on when the text came. The replies beside it change its values only by what a backend's products round
    /// differently in a larger batch (the managed CPU's do not).
    /// </para>
    /// <para>
    /// What fails for one reply ends that one: a network that fails for a round's replies together runs for each alone. A reply
    /// whose context the device has no room for beside the others' waits for one of theirs.
    /// </para>
    /// </summary>
    internal sealed class SophonSpeaker : IDisposable
    {
        /// <summary>Replies a round takes further, at most.</summary>
        private const int MostInRound = 16;

        /// <summary>Tokens a reply has in hand when it starts (the project's headroom).</summary>
        private const int Headroom = 3;

        /// <summary>A segment ends by itself this many frames a token (and some) after its start, at the latest.</summary>
        private const int FramesPerToken = 6, SpareFrames = 40;

        /// <summary>A segment that has read its text and is silent for this long is over. Now and then the talker does not find
        /// the end and goes on in silence, for 16 s in one of 72 replies of the project's own server; the longest pause between
        /// words in 26 minutes of speech was 1.4 s.</summary>
        internal const double LongestPauseSeconds = 2;

        /// <summary>What is not louder than this (of 1) is silence, and what is louder than that is voice, not breath or hum.</summary>
        private const float Silence = 3e-3f, Voice = 0.1f;

        /// <summary>Text rows made ahead of the one a reply needs (one program makes eight).</summary>
        private const int RowsAhead = 8;

        /// <summary>K/V rows a segment starts with; a longer one grows.</summary>
        private const int SlotRows = 256;

        /// <summary>Frames a codec call takes once a reply's speech is this far ahead of its playback: four cost less than two
        /// calls of one, and nobody waits for them.</summary>
        private const int CodecGroup = 4;

        private const double CodecSlackSeconds = 0.6;

        /// <summary>With less than this left to hear, a reply's speech is urgent: a pause in the text's steps, a longer one among them, would be
        /// heard.</summary>
        private const double UrgentSeconds = 1;

        /// <summary>With less than this left to hear, a reply goes on for longer than its share of the device, though not for more than
        /// <see cref="MostSteps"/> of the engine's steps: the next one may be a prompt's, which takes up to a quarter of a second where somebody
        /// speaks with the model. A reply that has just begun has a frame or two, and paused for 0.1 to 0.2 s after its first words on a device
        /// that speaks twice as fast as it is heard.</summary>
        private const double LeastLeadSeconds = 0.4;
        private const int MostSteps = 3;

        /// <summary>A reply whose text comes more slowly than it is said is drawn out (<see cref="DrawOut"/>), in more places of a frame the less its listener has
        /// left to hear: a frame takes a token, and on an M5 Pro the two take 88 to 105 ms for 80 ms of speech. There would be a gap after each frame from the
        /// second second on, and after a token that comes late: some of the written ones are not said.</summary>
        internal static int DrawnOutIn(double lead, bool hasSpoken) => lead >= 0.25 ? 0 : lead >= 0.12 ? 1 : lead >= 0.05 || !hasSpoken ? 2 : 3;

        /// <summary>A reply that waits for room looks again this often although no other reply has given any back: the
        /// conversations' text takes and gives memory of the same device.</summary>
        private static readonly TimeSpan s_roomRetry = TimeSpan.FromMilliseconds(250);

        private const int Codebooks = SophonCodecDecoder.Codebooks;

        private readonly SophonTalkerModel _talker;
        private readonly SophonTextRows _text;
        private readonly SophonCodePredictor _predictor;
        private readonly SophonCodecDecoder _codec;
        private readonly ITokenizer _tokenizer;
        private readonly object _gpuLock;
        private readonly Func<ComputeGate> _computeGate;
        private readonly SophonSegments _segmentLengths;
        private readonly object _gate = new();
        private readonly List<Reply> _replies = new();
        private readonly CancellationTokenSource _stop = new();
        private Thread _worker;
        private bool _changed, _disposed;
        private long _segments;

        // The worker's own: the talker's contexts that replies hold, how many they have given back, and what has been said once.
        private int _contexts;
        private long _givenBack;
        private bool _toldOfRoom, _toldOfFailure, _toldOfLanguage;

        // What the engine's last two steps took that the worker saw.
        private TimeSpan _step, _stepBefore;

        /// <param name="gpuLock">The thinker's (<see cref="ModelBase.GpuComputeLock"/>), which the talker shares.</param>
        /// <param name="computeGate">The host's gate over the device, asked before every round (null: none).</param>
        /// <param name="segments">How long the talker's segments get (null: the 4B's).</param>
        internal SophonSpeaker(SophonTalkerModel talker, SophonTextRows text, SophonCodePredictor predictor, SophonCodecDecoder codec,
            ITokenizer tokenizer, object gpuLock, Func<ComputeGate> computeGate = null, SophonSegments segments = null)
        {
            _segmentLengths = segments;
            _talker = talker;
            _text = text;
            _predictor = predictor;
            _codec = codec;
            _tokenizer = tokenizer;
            _gpuLock = gpuLock;
            _computeGate = computeGate;
        }

        /// <summary>The width of a voice's vector.</summary>
        internal int VoiceWidth => _talker.Config.HiddenSize;

        /// <summary>How one text is spoken.</summary>
        internal sealed class Style
        {
            /// <summary>The voice's speaker vector for a language.</summary>
            public Func<string, float[]> Voice { get; init; }

            /// <summary>The language asked for, or null (the text's).</summary>
            public string Language { get; init; }

            /// <summary>The conversation's so far, or null: a number that is all of a reply is said in it, and a few words that do not tell.</summary>
            public string LikelyLanguage { get; init; }

            public float Temperature { get; init; } = SophonCodes.DefaultTemperature;

            public int Seed { get; init; }

            public double? MaxLeadSeconds { get; init; }

            public int MaxFrames { get; init; } = int.MaxValue;
        }

        /// <summary>Rounds run, and the frames they made (tests, a benchmark).</summary>
        internal long Rounds { get; private set; }

        internal long FramesMade { get; private set; }

        /// <summary>Times a reply found no room for its context beside the others' (tests).</summary>
        internal long RoomRefusals { get; private set; }

        internal SophonTalkerModel Talker => _talker;

        /// <summary>Start speaking a text.</summary>
        internal ISpokenText Speak(Style style)
        {
            var reply = new Reply(this, style);
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                _replies.Add(reply);
                if (_worker == null)
                {
                    _worker = new Thread(Run) { IsBackground = true, Name = "sophon speaker" };
                    _worker.UnsafeStart();
                }
            }
            return reply;
        }

        // ================================================================ a reply

        private enum Edit { Append, Retract, EndPassage, Hold, Complete }

        private sealed class Reply : ISpokenText
        {
            private readonly SophonSpeaker _speaker;
            private readonly Channel<float[]> _audio = Channel.CreateUnbounded<float[]>(new UnboundedChannelOptions { SingleWriter = true });

            // Under the speaker's gate.
            private List<(Edit Kind, string Text)> _edits = new();
            private readonly List<int[]> _frames = new();
            private bool _stopped, _isWaiting = true;

            // The worker's own.
            public readonly Style Style;
            public readonly SophonSpeechText Text;
            public readonly TokenSampler Sampler;
            public readonly Random Noise;
            public readonly List<float[]> Rows = new();
            public readonly List<int> First = new();
            public readonly int[] Codes = new int[Codebooks];
            public readonly List<int> Undecoded = new();
            public readonly List<float> Pcm = new();
            public readonly float[] Hidden;
            public string Slot;
            public float[] Logits;
            public int Frame, FramesInAll;
            public SophonCodecStream Codec;
            public Exception Error;
            public bool Cancelled, Done;

            /// <summary>When the device had no room for the reply's context, and what the others had given back by then.</summary>
            public long RefusedAt, RefusedAfter;
            public Pause Pause;
            private List<(Edit Kind, string Text)> _taken = new();
            private long _samples;
            private double _heardUntil;

            /// <summary>Its text comes more slowly than it is said.</summary>
            public bool IsBehind { get; private set; }

            /// <summary>A step of the engine takes so many seconds, and a frame of the voice behind it.</summary>
            private double _step, _frame;

            /// <summary>When the step is over that is to bring more of the text, and when it was last looked at what the voice waits for.</summary>
            private double _textAt, _lookedAt;

            /// <summary>The writer holds back what comes next.</summary>
            private bool _textWaits;

            /// <summary>The engine's next step is likely to take <paramref name="step"/>, and a frame behind it <paramref name="frame"/>.</summary>
            public void TakesTurns(TimeSpan step, TimeSpan frame)
            {
                IsBehind = FallsBehind(step, frame);
                (_step, _frame) = (step.TotalSeconds, frame.TotalSeconds);
                _textAt = Now + _step;
            }

            /// <summary>So many seconds from now it has to be asked again what the voice waits for, should no text come. Null: not for that.</summary>
            public double? LooksAgainIn
            {
                get
                {
                    if (Done || Cancelled || Slot == null || CanGoOn) return null;
                    double next = _heardUntil - LastWordsSeconds;
                    if (IsBehind && (next <= _lookedAt || _textAt < next)) next = _textAt;
                    return next > _lookedAt ? Math.Max(0, next - Now) : null;
                }
            }

            public Reply(SophonSpeaker speaker, Style style)
            {
                _speaker = speaker;
                Style = style;
                Text = new SophonSpeechText(t => speaker._tokenizer.Encode(t, addSpecial: false), speaker._tokenizer.Decode, speaker._segmentLengths, SophonCodes.LanguageCode(style.Language ?? style.LikelyLanguage));
                Sampler = new TokenSampler(SophonCodes.Sampling(style.Temperature, style.Seed));
                Noise = new Random(style.Seed);
                Hidden = new float[speaker._talker.Config.HiddenSize];
            }

            public int SampleRate => SophonCodecDecoder.SampleRate;

            public ChannelReader<float[]> Audio => _audio.Reader;

            public IReadOnlyList<int[]> Frames { get { lock (_speaker._gate) return _frames.ToArray(); } }

            public void Append(string text)
            {
                if (!string.IsNullOrEmpty(text)) Write(Edit.Append, text);
            }

            public void Retract(string text)
            {
                if (!string.IsNullOrEmpty(text)) Write(Edit.Retract, text);
            }

            public void EndPassage() => Write(Edit.EndPassage, null);

            public void Hold() => Write(Edit.Hold, null);

            public void Complete() => Write(Edit.Complete, null);

            public bool IsWaiting { get { lock (_speaker._gate) return _isWaiting || _stopped; } }

            private void Write(Edit kind, string text)
            {
                lock (_speaker._gate)
                {
                    if (_stopped) return;
                    _edits.Add((kind, text));
                    _isWaiting = false;
                    _speaker.Wake();
                }
            }

            public void Dispose()
            {
                lock (_speaker._gate)
                {
                    if (_stopped) return;
                    _stopped = true;
                    _speaker.Wake();
                }
            }

            /// <summary>Take what the writer wrote (under the gate); <see cref="ReadEdits"/> works through it outside.</summary>
            public void TakeEdits()
            {
                Cancelled |= _stopped;
                if (_edits.Count > 0) (_edits, _taken) = (_taken, _edits);
            }

            /// <summary>The reply ends with <paramref name="error"/> once the next round has given back what it holds.</summary>
            public void Fail(Exception error)
            {
                Error ??= error;
                Cancelled = true;
            }

            /// <summary>The segment is spoken, its context given back: on to the next one.</summary>
            public void NextSegment()
            {
                Frame = 0;
                Rows.Clear();
                First.Clear();
                Pause = default;
                Text.NextSegment();
            }

            public void ReadEdits()
            {
                if (_taken.Count > 0 || Now >= _textAt) _textAt = Now + _step;
                foreach ((Edit kind, string text) in _taken)
                {
                    _textWaits = kind == Edit.Hold;
                    switch (kind)
                    {
                        case Edit.Hold: break;
                        case Edit.Append: Text.Append(text); break;
                        case Edit.Retract: Text.Retract(text); break;
                        case Edit.EndPassage: Text.EndPassage(); break;
                        default: Text.Complete(); break;
                    }
                }
                _taken.Clear();
                Text.EndsSoonFrom = IsBehind && InHand < CodecSlackSeconds ? Frame + 1 : int.MaxValue;
                Text.Update();
                _lookedAt = Now;
                if (HasSpoken && Slot != null && !CanGoOn && WaitsFor(IsBehind, _textWaits, _heardUntil - _lookedAt, _textAt + _frame - _lookedAt) is { } what)
                    Text.EndBeforeWait(what, Frame);
                bool waits = !CanGoOn;
                lock (_speaker._gate) _isWaiting = waits && _edits.Count == 0;
            }

            /// <summary>
            /// The text for the next frame is here: its token, and the one after it or the segment's end, which says whether the
            /// frame may be the last. (A frame made without knowing would depend on how fast the text comes.)
            /// </summary>
            public bool CanGoOn => AtEnd || Text.SegmentEnded || Text.Tokens.Count >= (Slot == null ? Headroom : Frame + 2);

            /// <summary>Nothing is left to say, or the reply has the frames it may have.</summary>
            public bool AtEnd => Slot == null && Text.SegmentEnded && Text.Tokens.Count == 0 || FramesInAll >= Style.MaxFrames;

            /// <summary>How much of the speech somebody who hears it as it comes has still to hear.</summary>
            public double Lead => Math.Max(0, _heardUntil - Now);

            /// <summary>... with that of the frames whose text is here.</summary>
            private double InHand => Lead + Math.Max(0, Text.Tokens.Count - Frame - 2) * (SophonCodecDecoder.SamplesPerFrame / (double)SophonCodecDecoder.SampleRate);

            private static double Now => Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

            public bool HasSpoken => _samples > 0;

            /// <summary>The frame whose codes are in <see cref="Codes"/> is made.</summary>
            public void Record()
            {
                Frame++;
                FramesInAll++;
                Undecoded.AddRange(Codes);
                lock (_speaker._gate) _frames.Add((int[])Codes.Clone());
            }

            /// <summary>Hand the round's samples to the listener.</summary>
            public void Deliver()
            {
                if (Pcm.Count > 0)
                {
                    if (_samples == 0) FadeIn(CollectionsMarshal.AsSpan(Pcm));
                    if (IsBehind && !Text.SegmentEnded) DrawOut(Pcm, DrawnOutIn(Lead, HasSpoken));
                    _samples += Pcm.Count;
                    _heardUntil = Math.Max(_heardUntil, Now) + Pcm.Count / (double)SophonCodecDecoder.SampleRate;
                    _audio.Writer.TryWrite(Pcm.ToArray());
                    Pcm.Clear();
                }
                if (Done) End();
            }

            public void End()
            {
                Done = true;
                lock (_speaker._gate) _stopped = true;
                _audio.Writer.TryComplete(Error);
            }
        }

        /// <summary>Speech begins out of silence. The codec's first samples do not always, which would be heard as a click: over the first 20 ms they
        /// come up from it, as in the project's engine.</summary>
        internal static void FadeIn(Span<float> samples)
        {
            const int Fade = SophonCodecDecoder.SampleRate / 50;
            for (int i = 0; i < Math.Min(Fade, samples.Length); i++) samples[i] *= 0.5f - 0.5f * MathF.Cos(MathF.PI * (i + 0.5f) / Fade);
        }

        /// <summary>Make speech last longer without a change of its pitch, by up to an eighth for each of the <paramref name="places"/> in a frame: some periods of the
        /// voice, or a little of the silence, come twice there. A part of a frame without such a place (a hiss, the beginning of a word) stays as it is. The samples at
        /// its ends do, too.</summary>
        internal static void DrawOut(List<float> pcm, int places = 1)
        {
            const int Shortest = SophonCodecDecoder.SampleRate / 200, Longest = SophonCodecDecoder.SampleRate / 80, Step = SophonCodecDecoder.SampleRate / 250;
            const float Alike = 0.9f, Quiet = Silence * Silence;
            int part = SophonCodecDecoder.SamplesPerFrame / Math.Max(1, places);
            for (int end = places > 0 ? pcm.Count : 0; end > 0; end -= part)
            {
                int start = Math.Max(0, end - part), at = -1, period = 0;
                ReadOnlySpan<float> frame = CollectionsMarshal.AsSpan(pcm)[start..end];
                float best = Alike;
                for (int length = Longest; length >= Shortest && best < 1; length -= 2)
                    for (int from = 0; from + 2 * length <= frame.Length && best < 1; from += Step)
                    {
                        ReadOnlySpan<float> one = frame.Slice(from, length), next = frame.Slice(from + length, length);
                        float ones = TensorPrimitives.Dot(one, one), nexts = TensorPrimitives.Dot(next, next);
                        float alike = Math.Max(ones, nexts) < Quiet * length ? 1 : TensorPrimitives.Dot(one, next) / MathF.Sqrt(ones * nexts);
                        if (alike > best) (best, at, period) = (alike, start + from, length);
                    }
                if (at < 0) continue;
                // From the end of the first period the speech goes back to its beginning, while the second one fades out.
                var again = new float[period];
                for (int i = 0; i < period; i++)
                {
                    float fade = 0.5f - 0.5f * MathF.Cos(MathF.PI * (i + 0.5f) / period);
                    again[i] = (1 - fade) * pcm[at + period + i] + fade * pcm[at + i];
                }
                pcm.InsertRange(at + period, again);
            }
        }

        /// <summary>The silence that a segment's speech has come to.</summary>
        internal struct Pause
        {
            private int _samples, _voiced;

            /// <summary>It is no pause between words any more: the speech is over.</summary>
            public bool IsEnd { get; private set; }

            /// <summary>Go through the samples from <paramref name="start"/> on, a frame at a time. The frames after the one that shows
            /// the end are taken away: how many were made at once does not matter.</summary>
            /// <param name="tokens">The tokens of the segment's text, or null where the talker has not read them all. The words of a
            /// token take three frames or more: with fewer frames of voice than tokens, words are still to come.</param>
            public void Follow(List<float> pcm, int start, int? tokens)
            {
                for (int at = start; at < pcm.Count && !IsEnd; at += SophonCodecDecoder.SamplesPerFrame)
                {
                    int length = Math.Min(SophonCodecDecoder.SamplesPerFrame, pcm.Count - at);
                    Span<float> frame = CollectionsMarshal.AsSpan(pcm).Slice(at, length);
                    int last = frame.LastIndexOfAnyExceptInRange(-Silence, Silence);
                    _samples = last < 0 ? _samples + length : length - 1 - last;
                    if (frame.ContainsAnyExceptInRange(-Voice, Voice)) _voiced++;
                    IsEnd = _voiced >= tokens && _samples > LongestPauseSeconds * SophonCodecDecoder.SampleRate;
                    if (IsEnd) pcm.RemoveRange(at + length, pcm.Count - at - length);
                }
            }
        }

        /// <summary>Say a word to nobody, so that the first listener does not wait for the networks' programs. Without room for it
        /// beside a reply that is being spoken it is not needed: that one has them. The caller holds the GPU lock.</summary>
        internal void WarmUp(Func<string, float[]> voice)
        {
            var reply = new Reply(this, new Style { Voice = voice, Language = "zh", Temperature = SophonCodes.DefaultTemperature });
            reply.Append("你好。");
            reply.Complete();
            reply.TakeEdits();
            reply.ReadEdits();
            var round = new List<Reply> { reply };
            try
            {
                // (No memory comes back while the lock is held here: it is not tried again.)
                while (!reply.Done && reply.RefusedAt == 0) Round(round);
            }
            finally { Release(reply); }
            if (reply.Error != null) ExceptionDispatchInfo.Throw(reply.Error);
        }

        /// <summary>The worker has something new to look at. The caller holds the gate.</summary>
        private void Wake()
        {
            _changed = true;
            Monitor.PulseAll(_gate);
        }

        // ================================================================ the worker

        private void Run()
        {
            var active = new List<Reply>();
            while (true)
            {
                lock (_gate)
                {
                    _changed = false;
                    if (_disposed) return;
                    active.Clear();
                    active.AddRange(_replies);
                }
                ReadEdits(active);

                bool engineSteps = GpuLockWaiters.IsStepping(_gpuLock, s_engineAtWork);
                List<Reply> round = Choose(active, engineSteps, out bool held);
                if (round.Count == 0)
                {
                    int wait = held ? HeldMs : Timeout.Infinite;
                    foreach (Reply r in active)
                        if (r.LooksAgainIn is double seconds && (int)Math.Ceiling(seconds * 1000) is var ms && (wait == Timeout.Infinite || ms < wait)) wait = ms;
                    lock (_gate)
                        if (!_changed && !_disposed) Monitor.Wait(_gate, wait);
                    continue;
                }
                try { _computeGate?.Invoke()?.Wait(_stop.Token); }
                catch (OperationCanceledException) { return; }

                GpuLockWaiters.EnterInTurn(_gpuLock);
                try
                {
                    if (_disposed) return;
                    Turn(round, engineSteps ? GpuLockWaiters.LastStep(_gpuLock) : TimeSpan.Zero);
                }
                catch (Exception e)
                {
                    // Not one reply's work (that is caught where it is done): all that were in the round end, and the thread goes on.
                    foreach (Reply r in round) End(r, e);
                }
                finally { Monitor.Exit(_gpuLock); }
                foreach (Reply r in round) r.Deliver();
                lock (_gate) _replies.RemoveAll(r => r.Done);
            }
        }

        /// <summary>What was written for <paramref name="replies"/> meanwhile.</summary>
        private void ReadEdits(List<Reply> replies)
        {
            lock (_gate)
                foreach (Reply r in replies) r.TakeEdits();
            foreach (Reply r in replies)
            {
                try { r.ReadEdits(); }
                catch (Exception e) { r.Fail(e); }
            }
        }

        /// <summary>One round, and more for the replies whose speech is urgent, for as long as the engine's last step took: one frame beside each
        /// step of a large model would not keep up with the listener. One whose listener the next step would keep waiting has yet more, if need be with
        /// what is written meanwhile: once the text has ended, the next step may be somebody else's, and a long one. The caller holds the GPU
        /// lock.</summary>
        private void Turn(List<Reply> replies, TimeSpan longest)
        {
            long began = Stopwatch.GetTimestamp();
            List<Reply> round = replies;
            if (longest != _step) (_stepBefore, _step) = (_step, longest);
            for (TimeSpan before = TimeSpan.Zero; ;)
            {
                Round(round);
                TimeSpan now = Stopwatch.GetElapsedTime(began);
                foreach (Reply r in round) r.TakesTurns(NextStep(_stepBefore, _step), now - before);
                double lead = LeadWorthATurn(2 * now - before, longest);
                if (lead == 0) return;
                before = now;
                foreach (Reply r in round) r.Deliver();
                ReadEdits(round);
                round = replies.FindAll(r => !r.Done && r.CanGoOn && !WaitsForRoom(r) && r.Lead < lead);
                if (round.Count == 0) return;
            }
        }

        /// <summary>A turn that one more round ends at <paramref name="end"/> goes on for the replies with less than this left to hear, beside an
        /// engine whose last step took <paramref name="step"/>.</summary>
        internal static double LeadWorthATurn(TimeSpan end, TimeSpan step) => end <= step ? UrgentSeconds : end <= MostSteps * step ? LeastLeadSeconds : 0;

        /// <summary>What the engine's next step is likely to take after two of these: the less of them. One that took long, as somebody else's prompt does, is no sign that the next
        /// one will, and a voice that keeps up is not to end its words early for it. (Zero: it was at rest.)</summary>
        internal static TimeSpan NextStep(TimeSpan before, TimeSpan last) => before > TimeSpan.Zero && before < last ? before : last;

        /// <summary>With less than this left to hear, a voice that waits for what is not text, or for a number, says its words to their end.</summary>
        private const double LastWordsSeconds = 0.15;

        /// <summary>What a voice waits for that it says its words to their end before (<see cref="SophonSpeechText.EndBeforeWait"/>), or null. Beside a large model that is a number,
        /// whose words are known some steps later, and whatever its writer waits for; and any word, where that can no longer come in time. Between two words a wait is heard as a
        /// pause, within one as a break.</summary>
        /// <param name="lead">So many seconds are left to hear.</param>
        /// <param name="next">So many it takes until there can be more: what is left of the step that writes it, and its frame.</param>
        internal static SophonSpeechText.Wait? WaitsFor(bool isBehind, bool writerWaits, double lead, double next)
            => isBehind && writerWaits ? SophonSpeechText.Wait.ForWriter
            : isBehind && lead < next ? SophonSpeechText.Wait.ForWords
            : lead >= LastWordsSeconds ? null
            : isBehind ? SophonSpeechText.Wait.ForNumber : SophonSpeechText.Wait.ForAside;

        /// <summary>A reply whose text is being written gets a frame after each step of the engine: whether the two take longer than the frame is heard.</summary>
        internal static bool FallsBehind(TimeSpan step, TimeSpan frame)
            => step > TimeSpan.Zero && (step + frame).TotalSeconds > SophonCodecDecoder.SamplesPerFrame / (double)SophonCodecDecoder.SampleRate;

        /// <summary>How long replies held back for the engine wait before they look again.</summary>
        private const int HeldMs = 20;

        /// <summary>The engine is at work while less than this passes between its steps.</summary>
        private static readonly TimeSpan s_engineAtWork = TimeSpan.FromMilliseconds(100);

        /// <summary>The replies of the next round: those with something to do, the ones whose playback is closest behind first. One
        /// far enough ahead of its playback waits while the engine steps, and one without room for its context until there may be
        /// some.</summary>
        private List<Reply> Choose(List<Reply> active, bool engineSteps, out bool held)
        {
            var round = new List<(Reply Reply, double Lead)>();
            held = false;
            foreach (Reply r in active)
            {
                if (r.Done || !(r.Cancelled || r.CanGoOn)) continue;
                double lead = r.Cancelled ? double.NegativeInfinity : r.Lead;
                if (engineSteps && lead > r.Style.MaxLeadSeconds || !r.Cancelled && WaitsForRoom(r))
                {
                    held = true;
                    continue;
                }
                round.Add((r, lead));
            }
            return round.OrderBy(r => r.Lead).Take(MostInRound).Select(r => r.Reply).ToList();
        }

        private bool WaitsForRoom(Reply r) => r.Slot == null && r.RefusedAt != 0 && r.RefusedAfter == _givenBack
            && Stopwatch.GetElapsedTime(r.RefusedAt) < s_roomRetry;

        /// <summary>One frame of each of <paramref name="round"/>. The caller holds the GPU lock.</summary>
        private void Round(List<Reply> round)
        {
            Rounds++;
            foreach (Reply r in round)
                if (r.Cancelled || r.AtEnd) End(r);
            Together(round, MakeTextRows);
            Together(round.FindAll(r => r.Slot != null), Step);
            // Where there is room for one more, a reply that goes on with its next segment comes before one that has not begun.
            foreach (Reply r in round.FindAll(r => r.Slot == null && !r.Done).OrderByDescending(r => r.HasSpoken)) Alone(r, Open);

            var framed = new List<Reply>();
            foreach (Reply r in round.FindAll(r => r.Logits != null))
            {
                Alone(r, one =>
                {
                    if (FirstCode(one)) framed.Add(one);
                });
            }
            Together(framed, Predict);
            foreach (Reply r in framed) Alone(r, Finish);
        }

        /// <summary>A frame's codes are drawn: its samples.</summary>
        private void Finish(Reply r)
        {
            r.Record();
            FramesMade++;
            Decode(r, all: !r.HasSpoken || !r.CanGoOn || r.AtEnd || r.Lead < CodecSlackSeconds);
        }

        /// <summary>Do a reply's own work. Where it fails, that reply ends, and no other.</summary>
        private void Alone(Reply r, Action<Reply> work)
        {
            if (r.Done) return;
            try { work(r); }
            catch (Exception e) { End(r, e); }
        }

        /// <summary>Run a network for <paramref name="replies"/> at once, or, where that fails, for each by itself: only those that
        /// cannot go on alone end. (The memory a step of several takes may be there for one, or one of them alone may lack it.)</summary>
        private void Together(List<Reply> replies, Action<List<Reply>> network)
        {
            List<Reply> going = replies.FindAll(r => !r.Done);
            if (going.Count > 1)
            {
                try
                {
                    network(going);
                    return;
                }
                catch (Exception e)
                {
                    if (!_toldOfFailure)
                        Console.Error.WriteLine($"Sophon-Realtime: speech for {going.Count} replies at once failed, each goes on by itself: {e.Message}");
                    _toldOfFailure = true;
                }
            }
            foreach (Reply r in going) Alone(r, one => network(new List<Reply> { one }));
        }

        /// <summary>The reply is over, with <paramref name="error"/> or as it should: what it holds of the device goes back.</summary>
        private void End(Reply r, Exception error = null)
        {
            if (r.Done) return;
            if (error != null) r.Fail(error);
            r.Done = true;
            r.Logits = null;
            try { Release(r); }
            catch (Exception e) { Console.Error.WriteLine($"Sophon-Realtime: a reply's state was not freed: {e.Message}"); }
        }

        /// <summary>Draw the first code of a reply's next frame; false where the segment is over instead.</summary>
        private bool FirstCode(Reply r)
        {
            float[] logits = r.Logits;
            r.Logits = null;
            int end = Math.Min(SophonTalkerModel.MaxFrames, FramesPerToken * Math.Max(1, r.Text.Tokens.Count) + SpareFrames);
            SophonCodes.Allow(logits, r.Frame, mayEnd: r.Text.SegmentEnded && r.Frame >= r.Text.Tokens.Count - 1);
            int code = r.Text.SegmentEnded && r.Frame > end || r.Pause.IsEnd ? SophonCodes.Eos : r.Sampler.Sample(logits, r.First);
            if (code != SophonCodes.Eos)
            {
                r.First.Add(code);
                r.Codes[0] = code;
                return true;
            }
            CloseContext(r);
            Decode(r, all: true);
            r.NextSegment();
            if (r.AtEnd) End(r);
            return false;
        }

        /// <summary>The rows of the tokens the replies read next, and of the few after them that are here.</summary>
        private void MakeTextRows(List<Reply> replies)
        {
            var wanted = new List<int>();
            foreach (Reply r in replies)
                if (r.Rows.Count <= r.Frame)
                    for (int i = r.Rows.Count; i < Math.Min(r.Text.Tokens.Count, r.Frame + RowsAhead); i++) wanted.Add(r.Text.Tokens[i]);
            if (wanted.Count == 0) return;
            float[][] made = _text.Rows(wanted);
            int next = 0;
            foreach (Reply r in replies)
                if (r.Rows.Count <= r.Frame)
                    for (int i = r.Rows.Count, end = Math.Min(r.Text.Tokens.Count, r.Frame + RowsAhead); i < end; i++) r.Rows.Add(made[next++]);
        }

        /// <summary>The talker over each reply's last frame and next text token. A step that fails may have run some replies' rows:
        /// they have their logits, and are left out when the others' run again.</summary>
        private void Step(List<Reply> replies)
        {
            replies = replies.FindAll(r => r.Logits == null);
            if (replies.Count == 0) return;
            int count = replies.Count;
            var ids = new string[count];
            var tokens = new int[count][];
            var starts = new int[count];
            var rows = new float[count][];
            var wanted = new bool[count];
            var logits = new float[count][];
            var hidden = new float[count][];
            for (int i = 0; i < count; i++)
            {
                Reply r = replies[i];
                float[] text = r.Frame < r.Text.Tokens.Count ? r.Rows[r.Frame]
                    : _text.Rows(new[] { r.Frame == r.Text.Tokens.Count ? SophonCodes.TextEos : SophonCodes.TextPad })[0];
                rows[i] = (float[])text.Clone();
                _predictor.AddFrame(r.Codes, rows[i]);
                ids[i] = r.Slot;
                tokens[i] = new[] { 0 };
                starts[i] = SophonCodes.PromptRows + r.Frame - 1;
                wanted[i] = true;
                hidden[i] = r.Hidden;
            }
            bool all = false;
            try
            {
                all = _talker.TryForwardUnifiedRows(ids, tokens, starts, rows, wanted, logits, hidden);
                if (!all) throw new InvalidOperationException("Sophon-Realtime's talker declined a step.");
            }
            finally
            {
                for (int i = 0; i < count; i++)
                    if (all || logits[i] != null && _talker.CanBatchDecode(ids[i], starts[i] + 1)) replies[i].Logits = (float[])logits[i].Clone();
            }
        }

        /// <summary>A new context of the talker for a segment: its prompt. Where the device has no room for one more beside the other
        /// replies', the reply waits (<see cref="WaitsForRoom"/>).</summary>
        private void Open(Reply r)
        {
            float[] prompt = Prompt(r.Rows[0], r.Style.Voice, LanguageOf(r));
            r.Slot = $"speech-{++_segments}";
            _contexts++;
            try
            {
                _talker.EnsureSequenceSlot(r.Slot, SlotRows);
                r.Logits = (float[])_talker.Prefill(r.Slot, prompt, r.Hidden).Clone();
            }
            catch (Exception e) when (_contexts > 1 && (e is SequenceSlotUnavailableException || DeviceMemoryFailure.Is(e)))
            {
                CloseContext(r, refused: true);
                (r.RefusedAt, r.RefusedAfter) = (Stopwatch.GetTimestamp(), _givenBack);
                RoomRefusals++;
                if (!_toldOfRoom)
                    Console.Error.WriteLine($"Sophon-Realtime: no device memory for one more spoken reply beside {_contexts}; it waits until one of them ends ({e.Message})");
                _toldOfRoom = true;
            }
        }

        /// <summary>The talker forgets a reply's segment. The next reply without room looks again then, unless the segment never had
        /// any (<paramref name="refused"/>).</summary>
        private void CloseContext(Reply r, bool refused = false)
        {
            if (r.Slot == null) return;
            string slot = r.Slot;
            r.Slot = null;
            _contexts--;
            if (!refused) _givenBack++;
            _talker.OnSequenceReleased(slot);
        }

        /// <summary>A text with fewer characters may not tell its language.</summary>
        private const int FewCharacters = 16;

        /// <summary>The language a segment is spoken in that goes on with <paramref name="text"/>, or begins with it: the one asked for where the text's script suits it, else the
        /// text's. A few words may not tell: 東京都内 is Chinese as well, and NBA的 has one word of each. There it is the one asked for, or the conversation's, where they have
        /// characters of it.</summary>
        internal static string LanguageOf(string text, string asked, string likely)
        {
            string language = SophonCodes.LanguageCode(asked), probable = language ?? SophonCodes.LanguageCode(likely);
            if (text.Length < FewCharacters && Lfm3.Lfm3SpeechPrompt.LanguageOfText(string.Concat(text.Where(c => c >= '\u2e80'))) is { } script
                && (script == probable || script == "zh" && probable == "ja")) return probable;
            return Lfm3.Lfm3SpeechPrompt.SpeechLanguageOf(text, language) ?? (text.Any(char.IsLetter) ? "en" : probable ?? "zh");
        }

        /// <summary>... with English for one the talker has not.</summary>
        private string LanguageOf(Reply r)
        {
            string language = LanguageOf(r.Text.Before + _tokenizer.Decode(r.Text.Tokens.Take(Headroom).ToList()), r.Style.Language, r.Style.LikelyLanguage);
            if (SophonCodes.Languages.ContainsKey(language)) return language;
            if (!_toldOfLanguage)
                Console.Error.WriteLine($"Sophon-Realtime speaks {string.Join(", ", SophonCodes.Languages.Keys)}: a reply in another language ('{language}') is read as English");
            _toldOfLanguage = true;
            return "en";
        }

        /// <summary>
        /// A segment's prompt: <c>&lt;|im_start|&gt;assistant\n</c> in text rows; then text pads (the last one the text's start)
        /// over the control ids, the language and the voice; then the first text token over the codes' start.
        /// </summary>
        internal float[] Prompt(float[] firstToken, Func<string, float[]> voice, string language)
        {
            int width = _talker.Config.HiddenSize;
            var prompt = new float[SophonCodes.PromptRows * width];
            float[][] role = _text.Rows(SophonCodes.Role.ToArray()), controls = _text.Rows(new[] { SophonCodes.TextPad, SophonCodes.TextBos });
            int at = 0;
            foreach (float[] row in role) row.CopyTo(prompt, width * at++);
            foreach (int code in new[] { SophonCodes.Think, SophonCodes.ThinkBos, SophonCodes.Languages[language], SophonCodes.ThinkEos, -1, SophonCodes.Pad, SophonCodes.Bos })
            {
                Span<float> row = prompt.AsSpan(width * at++, width);
                (code == SophonCodes.Bos ? firstToken : controls[code == SophonCodes.Pad ? 1 : 0]).CopyTo(row);
                if (code >= 0) _predictor.AddFirst(code, row);
                else System.Numerics.Tensors.TensorPrimitives.Add(row, voice(language), row);
            }
            return prompt;
        }

        /// <summary>The other codes of the replies' frames.</summary>
        private void Predict(List<Reply> replies)
        {
            const int Steps = SophonCodePredictor.Steps, Candidates = SophonCodePredictor.Candidates;
            int width = _predictor.HiddenSize, size = 1;
            // Few sizes, so that a reply that ends or joins finds its program compiled; the rows past the replies repeat the first.
            while (size < replies.Count) size *= 2;
            var hidden = new float[size * width];
            var first = new int[size];
            float[] noise = replies.Exists(r => r.Style.Temperature > 0) ? new float[size * SophonCodePredictor.NoisePerFrame] : null;
            for (int i = 0; i < size; i++)
            {
                Reply r = replies[i < replies.Count ? i : 0];
                r.Hidden.CopyTo(hidden, i * width);
                first[i] = r.Codes[0];
                if (i >= replies.Count || !(r.Style.Temperature > 0)) continue;
                for (int s = 0; s < Steps; s++)
                    for (int c = 0; c < Candidates; c++)
                        noise[(s * size + i) * Candidates + c] = r.Style.Temperature * Gumbel(r.Noise);
            }
            var codes = new int[size * Steps];
            _predictor.Predict(hidden, first, size, noise, codes);
            for (int i = 0; i < replies.Count; i++) Array.Copy(codes, i * Steps, replies[i].Codes, 1, Steps);
        }

        /// <summary>A standard Gumbel value: the largest of logits plus such noise is a draw from their softmax.</summary>
        private static float Gumbel(Random random)
        {
            double u = random.NextDouble();
            return (float)-Math.Log(-Math.Log(u > 0 ? u : double.Epsilon));
        }

        /// <summary>The samples of the frames waiting: whole groups of them, or <paramref name="all"/>.</summary>
        private void Decode(Reply r, bool all)
        {
            if (r.Pause.IsEnd) r.Undecoded.Clear();
            int before = r.Pcm.Count;
            Span<int> waiting = CollectionsMarshal.AsSpan(r.Undecoded);
            int done = 0;
            while (true)
            {
                int frames = (waiting.Length - done) / Codebooks, take = frames >= CodecGroup ? CodecGroup : all && frames > 0 ? 1 : 0;
                if (take == 0) break;
                r.Codec ??= _codec.Rent();
                r.Codec.Decode(waiting.Slice(done, take * Codebooks), r.Pcm);
                done += take * Codebooks;
            }
            r.Undecoded.RemoveRange(0, done);
            r.Pause.Follow(r.Pcm, before, r.Text.SegmentEnded && r.Frame >= r.Text.Tokens.Count ? r.Text.Tokens.Count : null);
        }

        /// <summary>Give back what a reply holds of the device.</summary>
        private void Release(Reply r)
        {
            SophonCodecStream codec = r.Codec;
            r.Codec = null;
            // (One that failed may have left its stream in the middle of a frame.)
            if (r.Error != null) codec?.Dispose();
            else _codec.Return(codec);
            CloseContext(r);
        }

        /// <summary>Stop every reply and free the networks. The caller holds the GPU lock, or nothing runs.</summary>
        public void Dispose()
        {
            List<Reply> left;
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                left = new List<Reply>(_replies);
                _replies.Clear();
                Wake();
            }
            _stop.Cancel();
            foreach (Reply r in left)
            {
                r.Codec?.Dispose();
                r.Fail(new ModelUnloadedException());
                r.End();
            }
            _codec.Dispose();
            _predictor.Dispose();
            _text.Dispose();
            _talker.Dispose();
        }
    }
}
