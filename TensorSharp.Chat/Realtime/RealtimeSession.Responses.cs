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
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime.Logging;
using TensorSharp.Server.ProtocolAdapters;

namespace TensorSharp.Server.Realtime
{
    /// <summary>The model's side of a live conversation: its responses, told as they are made.</summary>
    internal sealed partial class RealtimeSession
    {
        /// <summary>The most responses outside the conversation that are made at a time, and the most that wait for their turn in it.</summary>
        private const int MostBeside = 4, MostWaiting = 16;

        private static readonly RealtimeResponseOptions s_plain = new();

        // Functions get their arguments as the model wrote them, not escaped for HTML.
        private static readonly JsonSerializerOptions s_arguments = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

        private readonly List<Waiting> _waiting = new();
        private readonly List<Response> _beside = new();

        // The conversation's response that is being given, and its last one, given or not: the user may still be hearing it.
        private Response _active, _reply;

        // The conversation's replies whose speech the client may still be playing, one after the other.
        private readonly List<Response> _playing = new();

        /// <summary>A response to make once the conversation's present one is over and the user has finished speaking.</summary>
        /// <param name="Question">The turn of the user's that it answers by itself, or null.</param>
        /// <param name="Heard">... as it sounds.</param>
        private sealed record Waiting(RealtimeResponseOptions Asked, Entry Question = null, float[] Heard = null)
        {
            /// <summary>The words it goes on from, or null, and the message that has them.</summary>
            public string Said { get; init; }

            public Entry GoesOnFrom { get; init; }

            /// <summary>The clock when the user fell silent before it, or 0.</summary>
            public long SilentSince { get; init; }

            /// <summary>The event of the client's that asked for it, or null.</summary>
            public string EventId { get; init; }

            /// <summary>It asks for no more than an answer: that to the user's next turn is one.</summary>
            public bool IsPlain => Said == null && Asked == s_plain;
        }

        /// <summary>One response: what was asked, and what has come of it.</summary>
        private sealed class Response
        {
            public string Id { get; } = NewId("resp");

            public RealtimeResponseOptions Asked { get; init; }

            public bool Speaks { get; init; }

            public string Voice { get; init; }

            public RealtimeAudioEncoding Encoding { get; init; }

            public int? MaxOutputTokens { get; init; }

            /// <summary>What the model was asked for.</summary>
            public RealtimeReplyRequest Request { get; init; }

            /// <summary>The turn of the user's that it answers by itself, or null.</summary>
            public Entry Question { get; set; }

            /// <summary>... as it sounds, as long as the user may still turn out not to have finished; else null.</summary>
            public float[] Heard { get; set; }

            /// <summary>The words it goes on from, which the user has heard; "" for none.</summary>
            public string Prefix { get; set; } = "";

            /// <summary>The message that has those words. The model does not see it: this response's own has them too, once there is one.</summary>
            public Entry GoesOnFrom { get; init; }

            /// <summary>The last entry of the conversation it was given, or null.</summary>
            public Entry After { get; init; }

            /// <summary>It was begun in a pause that need not be the end of the turn: what comes of it is kept until that is known.</summary>
            public bool Held { get; set; }

            public List<ChatStreamUpdate> Kept { get; } = new();

            /// <summary>Tells the model that it is given.</summary>
            public TaskCompletionSource Released { get; init; }

            /// <summary>What stops it; null once nothing more comes.</summary>
            public CancellationTokenSource Stop { get; set; }

            /// <summary>What went wrong while it was held.</summary>
            public Exception Broken { get; set; }

            /// <summary>It was never told, and never will be: its clips go when it has stopped.</summary>
            public bool Unwanted { get; set; }

            /// <summary>The client has been told its end, ...</summary>
            public bool Over { get; set; }

            /// <summary>... and the model made it to there.</summary>
            public bool Whole { get; set; }

            /// <summary>Its items, in the order they were begun.</summary>
            public List<Entry> Items { get; } = new();

            /// <summary>The one message among them, or null.</summary>
            public Entry Message { get; set; }

            public int MessageIndex => Items.IndexOf(Message);

            /// <summary>The message's text as the client was told it, and the white space after it, which waits for more words.</summary>
            public StringBuilder Text { get; } = new();

            public string Blank { get; set; } = "";

            public bool CalledFunction { get; set; }

            public LeadingSilence Lead { get; init; }

            public StreamingResampler ToWire { get; init; }

            /// <summary>The speech so far (nothing any more once it is over: it is a file).</summary>
            public List<float> Speech { get; } = new();

            public double SpeechSeconds { get; set; }

            /// <summary>Where the last sound in it ends. Who has heard that has heard all of it: only silence follows.</summary>
            public double SoundSeconds { get; set; }

            /// <summary>The clock when the client began to play the speech: when it got the first of it, or had played what it got
            /// before. Null: there is none.</summary>
            public long? FirstAudioAt { get; set; }

            /// <summary>The clock when the client has played all the speech it has. What comes later than that is heard later, too.</summary>
            public long PlayedAt { get; set; }

            /// <summary>So often the client had played all it had in the middle of a word, for so many seconds in all, and at the longest.</summary>
            public int Breaks { get; set; }

            public double BreakSeconds { get; set; }

            public double LongestBreak { get; set; }

            /// <summary>How much of the speech the client says was heard, or null.</summary>
            public double? HeardUpTo { get; set; }

            public Moment AcceptedAt { get; set; }

            /// <summary>The clock when the user fell silent before it, or 0.</summary>
            public long SilentSince { get; set; }

            /// <summary>The words of it that the user has heard, those it went on from first.</summary>
            public string Said { get; set; } = "";

            /// <summary>About how much of the speech the user has heard, who hears it as it comes and is heard <paramref name="behind"/>
            /// seconds later.</summary>
            public double HeardSeconds(TimeProvider time, double behind)
                => HeardUpTo ?? (FirstAudioAt == null ? 0 : Math.Clamp(SpeechSeconds - Math.Max(0, time.GetElapsedTime(time.GetTimestamp(), PlayedAt).TotalSeconds + behind), 0, SpeechSeconds));
        }

        private void Create(RealtimeResponseOptions asked, string eventId)
        {
            if (_options.TranscribesOnly) throw new RealtimeRequestException("invalid_value", null, "This session writes down what the user says: it gives no responses.");
            foreach (RealtimeItem item in asked.Input ?? Array.Empty<RealtimeItem>())
                if (item.Kind == RealtimeItemKind.Reference) Find(item.Id, "reference");
            if (!asked.InConversation)
            {
                if (_beside.Count >= MostBeside)
                    throw new RealtimeRequestException("too_many_responses", null, $"{MostBeside} responses outside the conversation are being made, the most there can be.");
                Begin(new Waiting(asked), held: false);
                return;
            }
            if (_active is { CalledFunction: false })
                throw new RealtimeRequestException("conversation_already_has_active_response", null,
                    $"Conversation already has an active response in progress: {_active.Id}. Wait until the response is finished before creating a new one.");
            if (asked.Input == null && string.IsNullOrWhiteSpace(asked.Instructions ?? _options.Instructions) && _entries.TrueForAll(entry => entry.Hidden))
                throw new RealtimeRequestException("invalid_value", null, "The conversation is empty and there are no instructions: there is nothing to respond to.");
            DropDraft();
            var next = new Waiting(asked) { EventId = eventId };
            // One answer is one to everything before it, however many functions' results ask for it.
            if (!next.IsPlain || _waiting is not [.., { IsPlain: true }])
            {
                if (_waiting.Count >= MostWaiting)
                    throw new RealtimeRequestException("too_many_responses", null, $"{MostWaiting} responses wait for their turn in the conversation, the most there can be.");
                _waiting.Add(next);
            }
            BeginNext();
        }

        private void Cancel(string responseId)
        {
            Response reply = responseId == null || responseId == _active?.Id ? _active : _beside.Find(other => other.Id == responseId);
            if (reply == null) throw new RealtimeRequestException("response_cancel_not_active", null, "Cancellation failed: no active response found.");
            DropDraft();
            if (reply == _active) VoiceEnds();
            Close(reply, RealtimeResponseStatus.Cancelled, heard: reply.HeardSeconds(_time, 0));
        }

        /// <summary>The user is speaking, and their turn will be answered by itself.</summary>
        private bool UserHasTheFloor => _turn != null && _options.TurnDetection is { Responds: true } && !_options.TranscribesOnly;

        /// <summary>Make the next response that waits, unless something is in its way. One that cannot be made any more (the client has
        /// deleted an item it names) is not.</summary>
        private void BeginNext()
        {
            while (_active == null && _waiting.Count > 0 && !UserHasTheFloor)
            {
                Waiting next = _waiting[0];
                _waiting.RemoveAt(0);
                try
                {
                    Begin(next, held: false);
                }
                catch (RealtimeRequestException ex)
                {
                    // (What was heard before it could not go on was said.)
                    if (next.GoesOnFrom != null) next.GoesOnFrom.Hidden = false;
                    Emit(new RealtimeError(false, ex.Code, ex.Param, ex.Message, next.EventId));
                }
            }
        }

        /// <summary>Have the model make a response.</summary>
        /// <param name="held">The client is not told of it yet; its question is not in the conversation.</param>
        private Response Begin(Waiting next, bool held)
        {
            RealtimeResponseOptions asked = next.Asked;
            Entry question = next.Question;
            RealtimeAudioEncoding encoding = asked.OutputEncoding ?? _options.OutputEncoding;
            if (asked.InConversation && asked.Input == null) ForgetOldTurns(question);
            // An item the client names is given, whether the model would see it by itself or not.
            IEnumerable<Entry> seen = _entries.Where(entry => !entry.Hidden), answered = asked.Input != null ? asked.Input.Select(Given) : held ? seen.Append(question) : seen;
            var released = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            RealtimeReplyRequest request = RequestFor(asked, answered) with { Said = next.Said, Released = released.Task };
            bool speaks = request.Speaks;
            var reply = new Response
            {
                Asked = asked,
                Speaks = speaks,
                Voice = speaks ? request.Voice ?? _model.Voices.FirstOrDefault() : null,
                Encoding = encoding,
                MaxOutputTokens = request.MaxTokens,
                Request = request,
                Question = question,
                Heard = next.Heard,
                Prefix = next.Said ?? "",
                Said = next.Said ?? "",
                GoesOnFrom = next.GoesOnFrom,
                After = held ? question : _entries.LastOrDefault(),
                Held = held,
                Released = released,
                Stop = CancellationTokenSource.CreateLinkedTokenSource(_ending.Token),
                Lead = speaks ? new LeadingSilence(_model.SpeechRate) : null,
                ToWire = speaks ? new StreamingResampler(_model.SpeechRate, encoding.SampleRate()) : null,
                SilentSince = next.SilentSince,
            };
            if (!held) Announce(reply);
            CancellationToken stop = reply.Stop.Token;
            Start(async () =>
            {
                Exception error = null;
                try
                {
                    await foreach (ChatStreamUpdate update in _model.ReplyAsync(request, stop).ConfigureAwait(false))
                        Post(() =>
                        {
                            if (reply.Held) reply.Kept.Add(update);
                            else Take(reply, update);
                        });
                }
                catch (Exception ex)
                {
                    error = ex;
                }
                Post(() => Made(reply, error));
            });
            return reply;
        }

        /// <summary>What the model is asked for: a reply to a conversation.</summary>
        private RealtimeReplyRequest RequestFor(RealtimeResponseOptions asked, IEnumerable<Entry> conversation)
        {
            RealtimeSessionOptions session = _options;
            IReadOnlyList<ToolFunction> tools = asked.Tools ?? session.Tools;
            string choice = asked.ToolChoice ?? session.ToolChoice;
            Entry turn = conversation.LastOrDefault(entry => entry.Item.Role == "user");
            return new RealtimeReplyRequest
            {
                History = Conversation(conversation, asked.Instructions ?? session.Instructions),
                ReasoningInstructions = session.ReasoningInstructions,
                LastReply = asked.Input == null ? SpokenLanguage.Telling(Said()) : null,
                TurnSeconds = turn?.Seconds ?? 0,
                TurnLanguage = turn?.Language,
                Speaks = asked.Speaks ?? session.Speaks,
                Voice = asked.Voice ?? session.Voice,
                Language = NamedLanguage,
                FollowsUser = session.FollowsUser,
                LikelyLanguage = LikelyLanguage,
                Tools = choice == "none" || tools.Count == 0 ? null : tools.ToList(),
                ToolChoice = choice,
                CallsInParallel = session.CallsInParallel,
                MaxTokens = asked.MaxOutputTokens ?? session.MaxOutputTokens,
                Sampling = session.Sampling,
                SpeechTemperature = session.SpeechTemperature,
                SpeechSeed = session.SpeechSeed,
            };
        }

        private void Announce(Response reply)
        {
            reply.Released.TrySetResult();
            if (reply.Asked.InConversation)
            {
                if (_reply != null) _reply.Heard = null;
                _active = _reply = reply;
                reply.AcceptedAt = Now;
            }
            else
            {
                _beside.Add(reply);
            }
            Emit(new RealtimeResponseCreated(Told(reply, RealtimeResponseStatus.InProgress)));
        }

        /// <summary>The pause was the end of the turn: what was made of its reply is told, and the rest as it comes.</summary>
        private void Release(Response draft, long silentSince)
        {
            draft.Held = false;
            draft.SilentSince = silentSince;
            Announce(draft);
            foreach (ChatStreamUpdate update in draft.Kept) Take(draft, update);
            draft.Kept.Clear();
            if (draft.Stop == null && !draft.Over) Fail(draft, draft.Broken);
        }

        /// <summary>Nothing more comes of a response.</summary>
        private void Made(Response reply, Exception error)
        {
            reply.Stop.Dispose();
            reply.Stop = null;
            if (reply.Unwanted) Discard(reply.Question);
            if (error is ModelUnloadedException) ModelGone(error);
            else if (reply.Held) reply.Broken = error;
            else if (!reply.Over) Fail(reply, error);
        }

        private void Fail(Response reply, Exception error)
        {
            _logger.LogWarning(error, "realtime {SessionId}: response {ResponseId} failed", Id, reply.Id);
            Close(reply, RealtimeResponseStatus.Failed, heard: reply.HeardSeconds(_time, 0), error: error switch
            {
                null => "The model's reply ended without its end.",
                ArgumentException or NotSupportedException or InvalidOperationException => error.Message,
                _ => "The server failed to make this response.",
            });
        }

        private void Take(Response reply, ChatStreamUpdate update)
        {
            if (reply.Over) return;
            if (!string.IsNullOrEmpty(update.Piece)) Say(reply, update.Piece);
            if (update.Audio is { Length: > 0 }) Speak(reply, update.Audio);
            if (update.ParsedToolCalls != null)
                foreach (ToolCall call in update.ParsedToolCalls) Call(reply, call);
            if (!update.Done) return;
            if (reply.Message != null) reply.Message.Record = update.SpokenTurn;
            int frames = update.SpeechFrames?.Count ?? 0;
            Close(reply, FinishReasonMapper.IsTruncated(update.FinishReason) ? RealtimeResponseStatus.Incomplete : RealtimeResponseStatus.Completed,
                heard: reply.HeardUpTo, usage: new RealtimeUsage(update.PromptTokens, update.KvCacheReusedTokens,
                    // A reply spoken in the model's own tokens has its frames among them.
                    update.SpokenTurn != null ? Math.Max(0, update.EvalTokens - frames) : update.EvalTokens, frames));
        }

        /// <summary>More of the reply's words.</summary>
        private void Say(Response reply, string piece)
        {
            string text = reply.Blank + piece, words = text.TrimEnd();
            reply.Blank = text[words.Length..];
            if (words.Length == 0) return;
            if (reply.Text.Length == 0)
            {
                string first = words.TrimStart();
                // A reply that goes on from words keeps the space after them.
                if (first.Length < words.Length && reply.Prefix.Length > 0 && !char.IsWhiteSpace(reply.Prefix[^1])) reply.Prefix += ' ';
                words = first;
            }
            OpenMessage(reply);
            reply.Text.Append(words);
            Emit(new RealtimeTextDelta(reply.Id, reply.MessageIndex, reply.Message.Item.Id, reply.Speaks, words));
        }

        /// <summary>More of the reply's speech.</summary>
        private void Speak(Response reply, float[] samples)
        {
            samples = reply.Lead.Cut(samples);
            if (samples.Length == 0) return;
            OpenMessage(reply);
            int last = samples.AsSpan().LastIndexOfAnyExceptInRange(-LeadingSilence.Audible, LeadingSilence.Audible);
            if (last >= 0) reply.SoundSeconds = (reply.Speech.Count + last + 1) / (double)_model.SpeechRate;
            if (reply.FirstAudioAt != null) NoteBreak(reply, samples);
            reply.Speech.AddRange(samples);
            reply.SpeechSeconds = reply.Speech.Count / (double)_model.SpeechRate;
            if (reply.FirstAudioAt == null) FirstSpoken(reply);
            double seconds = samples.Length / (double)_model.SpeechRate;
            reply.PlayedAt = Math.Max(reply.PlayedAt, _time.GetTimestamp()) + (long)(seconds * _time.TimestampFrequency);
            Plays(seconds);
            Send(reply, reply.ToWire.Add(samples));
            if (_toTranscribe.Count > 0) TranscribeBeside(reply);
        }

        /// <summary>A shorter break is hardly heard: the client has a little more in hand than it is known here.</summary>
        private const double LeastBreak = 0.05;

        /// <summary>A voice that is so loud (of 1) within so many seconds on both sides of a break had it within a word. Else it is a pause: between two words, or where the voice had
        /// said all there was.</summary>
        private const float Loud = 0.02f;
        private const double Beside = 0.04;

        /// <summary>More of a reply's speech is here: in time, or the client had nothing to play meanwhile.</summary>
        private void NoteBreak(Response reply, ReadOnlySpan<float> samples)
        {
            double late = _time.GetElapsedTime(reply.PlayedAt).TotalSeconds;
            int beside = (int)(Beside * _model.SpeechRate);
            if (late < LeastBreak || !IsLoud(CollectionsMarshal.AsSpan(reply.Speech)[^Math.Min(beside, reply.Speech.Count)..]) || !IsLoud(samples[..Math.Min(beside, samples.Length)])) return;
            reply.Breaks++;
            reply.BreakSeconds += late;
            reply.LongestBreak = Math.Max(reply.LongestBreak, late);
            if (_logger.IsEnabled(LogLevel.Debug))
                _logger.LogDebug("realtime {SessionId}: the voice broke off for {Seconds:F2}s, {At:F1}s into the reply", Id, late, reply.SpeechSeconds);
        }

        private static bool IsLoud(ReadOnlySpan<float> samples) => samples.IndexOfAnyExceptInRange(-Loud, Loud) >= 0;

        private void FirstSpoken(Response reply)
        {
            reply.FirstAudioAt = _time.GetTimestamp();
            if (reply.Asked.InConversation)
            {
                // It is played once those before it have been.
                _playing.RemoveAll(earlier => earlier.PlayedAt <= reply.FirstAudioAt);
                if (_playing.Count > 0) reply.FirstAudioAt = _playing[^1].PlayedAt;
                _playing.Add(reply);
            }
            reply.PlayedAt = reply.FirstAudioAt.Value;
            if (reply.SilentSince != 0 && _logger.IsEnabled(LogLevel.Information))
                _logger.LogInformation("realtime {SessionId}: the reply is heard {Milliseconds:F0} ms after the user fell silent", Id,
                    _time.GetElapsedTime(reply.SilentSince).TotalMilliseconds);
            if (_toTranscribe.Count > 0) TranscribeWithin(reply);
        }

        private void Send(Response reply, float[] samples)
        {
            if (samples.Length > 0)
                Emit(new RealtimeAudioDelta(reply.Id, reply.MessageIndex, reply.Message.Item.Id, RealtimeAudio.Encode(reply.Encoding, samples)));
        }

        private void OpenMessage(Response reply)
        {
            if (reply.Message != null) return;
            reply.Message = Open(reply, new RealtimeItem { Id = NewId("item"), Role = "assistant", Status = RealtimeItemStatus.InProgress });
            Emit(new RealtimePartAdded(reply.Id, reply.MessageIndex, reply.Message.Item.Id, reply.Speaks));
        }

        /// <summary>The response has another item, which joins the conversation where the response is part of it.</summary>
        private Entry Open(Response reply, RealtimeItem item)
        {
            var entry = new Entry { Item = item, By = reply };
            if (reply.Asked.InConversation) _entries.Insert(PlaceOf(reply), entry);
            reply.Items.Add(entry);
            Emit(new RealtimeOutputItemAdded(reply.Id, reply.Items.Count - 1, item));
            if (reply.Asked.InConversation) Emit(new RealtimeItemAdded(Before(entry), item));
            return entry;
        }

        /// <summary>Where the next item of a response goes: after what it answers, its other items and what they brought. The user may
        /// have said more since then, which it does not answer.</summary>
        private int PlaceOf(Response reply)
        {
            int last = reply.After == null ? -1 : _entries.IndexOf(reply.After);
            if (last < 0 && reply.After != null && reply.Items.Count == 0) return _entries.Count;     // the client has deleted that
            for (int i = last + 1; i < _entries.Count; i++)
                if (_entries[i].By == reply || _entries[i].Item is { Kind: RealtimeItemKind.FunctionCallOutput } output && reply.Items.Exists(item => item.Item.CallId == output.CallId))
                    last = i;
            return last + 1;
        }

        private void Finish(Response reply, Entry entry, RealtimeItem item)
        {
            entry.Item = item;
            Emit(new RealtimeOutputItemDone(reply.Id, reply.Items.IndexOf(entry), item));
            if (reply.Asked.InConversation) Emit(new RealtimeItemDone(Before(entry), item));
        }

        /// <summary>The model calls a function: the client is told at once, though the words before the call may still be spoken.</summary>
        private void Call(Response reply, ToolCall call)
        {
            if (call.ParseError != null)
            {
                _logger.LogWarning("realtime {SessionId}: {Error}", Id, LogContent.Of(call.ParseError));
                return;
            }
            reply.CalledFunction = true;
            Entry entry = Open(reply, new RealtimeItem
            {
                Id = NewId("item"), Kind = RealtimeItemKind.FunctionCall, Status = RealtimeItemStatus.InProgress, CallId = NewId("call"), Name = call.Name, Arguments = "",
            });
            RealtimeItem whole = entry.Item with { Status = RealtimeItemStatus.Completed, Arguments = JsonSerializer.Serialize(call.Arguments ?? new(), s_arguments) };
            Emit(new RealtimeArguments(reply.Id, reply.Items.Count - 1, whole));
            Finish(reply, entry, whole);
            // (Whoever does it may want the user's own words.)
            TranscribeWaiting();
        }

        /// <summary>A response is over, by itself or not.</summary>
        /// <param name="heard">Set where the user did not hear it to its end: how many seconds of its speech they did.</param>
        private void Close(Response reply, RealtimeResponseStatus status, double? heard = null, bool userSpoke = false, string error = null, RealtimeUsage usage = null)
        {
            reply.Over = true;
            reply.Whole = status is RealtimeResponseStatus.Completed or RealtimeResponseStatus.Incomplete;
            reply.Stop?.Cancel();
            bool conversation = reply.Asked.InConversation;
            if (conversation) _active = null;
            else _beside.Remove(reply);
            if (reply.Message is { } message)
            {
                string text = reply.Text.ToString();
                if (reply.Speaks)
                {
                    if (reply.Whole) Send(reply, reply.ToWire.Add(default, last: true));
                    Emit(new RealtimeAudioDone(reply.Id, reply.MessageIndex, message.Item.Id));
                }
                Emit(new RealtimeTextDone(reply.Id, reply.MessageIndex, message.Item.Id, reply.Speaks, text));
                Emit(new RealtimePartDone(reply.Id, reply.MessageIndex, message.Item.Id, reply.Speaks, text));
                Finish(reply, message, message.Item with
                {
                    Status = status == RealtimeResponseStatus.Completed ? RealtimeItemStatus.Completed : RealtimeItemStatus.Incomplete,
                    Content = new[] { new RealtimeContent(reply.Speaks ? RealtimeContentKind.OutputAudio : RealtimeContentKind.OutputText) { Text = text } },
                });
                reply.Said = message.Text = reply.Prefix + text;
            }
            else if (reply.GoesOnFrom != null)
            {
                // It had no words of its own to go on with: the message that has those before it stays what was said.
                reply.GoesOnFrom.Hidden = false;
            }
            if (reply.LongestBreak >= 2 * LeastBreak)
                _logger.LogWarning("realtime {SessionId}: the voice broke off within a word {Times} times in {Speech:F1}s, for {Seconds:F2}s in all and {Longest:F2}s at the longest: "
                    + "the device did not write the reply and speak it in time", Id, reply.Breaks, reply.SpeechSeconds, reply.BreakSeconds, reply.LongestBreak);
            Emit(new RealtimeResponseDone(Told(reply, status) with { UserSpoke = userSpoke, Error = error, Usage = usage }));
            if (reply.Speech.Count > 0)
            {
                reply.Message.Sound = WriteClip(CollectionsMarshal.AsSpan(reply.Speech), _model.SpeechRate);
                if (reply.Whole && reply.SpeechSeconds > 0.1 && HearsAgain(reply)) reply.Message.Clip = reply.Message.Sound;
                reply.Speech.Clear();
                reply.Speech.TrimExcess();
            }
            if (!conversation) return;
            if (usage != null && reply.Asked.Input == null) _tokens = usage.InputTokens + usage.OutputTextTokens + usage.OutputAudioTokens;
            if (heard is double seconds && !(reply.Whole && seconds >= reply.SoundSeconds)) CutShort(reply, seconds);
            _spokenLanguage = _model.LanguageOf(reply.Text.ToString()) ?? _spokenLanguage;
            TranscribeWaiting();
            BeginNext();
            // (What the user cut, changes some more: that is read afterwards. What a function returns comes at once.)
            if (!userSpoke && !reply.CalledFunction) ReadAhead();
        }

        private RealtimeResponse Told(Response reply, RealtimeResponseStatus status) => new()
        {
            Id = reply.Id,
            ConversationId = reply.Asked.InConversation ? _conversationId : null,
            Status = status,
            Output = reply.Items.Select(entry => entry.Item).ToArray(),
            Speaks = reply.Speaks,
            Voice = reply.Voice,
            OutputEncoding = reply.Encoding,
            MaxOutputTokens = reply.MaxOutputTokens,
            Metadata = reply.Asked.Metadata,
        };
    }
}
