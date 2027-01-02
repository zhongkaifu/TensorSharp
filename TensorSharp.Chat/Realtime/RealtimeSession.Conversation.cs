// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Lfm3;
using TensorSharp.Models.Media;

namespace TensorSharp.Server.Realtime
{
    /// <summary>The conversation: its items as the client sees them, and what the model is given for each.</summary>
    internal sealed partial class RealtimeSession
    {
        // Every item the client was told of, those the model does not see included.
        private readonly List<Entry> _entries = new();
        private readonly string _conversationId = NewId("conv");

        /// <summary>A conversation that has taken this much of the model's window loses its older half. The rest is for the turns and
        /// replies to come: once the window were full, every prompt would be another one, read from its beginning.</summary>
        private const double MostOfWindow = 0.6;

        /// <summary>Of the pictures that are shown one after another without a word, this many are part of the turn after them. Each before those
        /// counts as a turn: a client that shows one every second would else fill the model's window.</summary>
        private const int PicturesOfTurn = 4;

        // The language of what the model said last.
        private string _spokenLanguage;

        // The tokens the conversation had when the model last told, its reply included; 0 since turns left its view.
        private int _tokens;

        /// <summary>An item of the conversation.</summary>
        private sealed class Entry
        {
            public RealtimeItem Item;

            /// <summary>The model does not see it: a reply that was void, a hum, a part of a turn that it heard whole, an old turn.</summary>
            public bool Hidden;

            /// <summary>A message's words as the model reads them.</summary>
            public string Text;

            /// <summary>A message's sound as the model hears it (a file), or null: it reads the words.</summary>
            public string Clip;

            /// <summary>The item's own sound (a file).</summary>
            public string Sound;

            /// <summary>How long the user speaks in it, and the language it began in, where that was asked (<see cref="Turn.Language"/>).</summary>
            public double Seconds;

            public Task<string> Language;

            /// <summary>Their words, where the client wants them.</summary>
            public Transcript Transcript;

            /// <summary>What the user's clock showed as they began to say it, or null (<see cref="RealtimeSessionOptions.UserTime"/>).</summary>
            public DateTimeOffset? Time;

            /// <summary>The pictures a message shows (files), or null.</summary>
            public List<string> Pictures;

            /// <summary>The response it came from, or null.</summary>
            public Response By;

            /// <summary>A reply the model spoke in its own tokens, which a later prompt carries as they are.</summary>
            public SpokenTurnRecord Record;
        }

        private Entry Find(string itemId, string to)
            => _entries.Find(entry => entry.Item.Id == itemId) ?? throw new RealtimeRequestException($"item_{to}_invalid_item_id",
                to == "create" ? "previous_item_id" : "item_id", $"The conversation has no item with the id '{itemId}'.");

        private string Before(Entry entry)
        {
            int at = _entries.IndexOf(entry);
            return at > 0 ? _entries[at - 1].Item.Id : null;
        }

        private void Insert(RealtimeItem item, string previousItemId)
        {
            if (item.Id != null && _entries.Exists(other => other.Item.Id == item.Id))
                throw new RealtimeRequestException("item_create_invalid_item_id", "item.id", $"The conversation already has an item with the id '{item.Id}'.");
            if (item.Kind == RealtimeItemKind.FunctionCallOutput
                && !_entries.Exists(other => other.Item.Kind == RealtimeItemKind.FunctionCall && other.Item.CallId == item.CallId))
                throw new RealtimeRequestException("invalid_tool_call_id", "item.call_id", $"The conversation has no function call with the id '{item.CallId}'.");
            int at = previousItemId switch
            {
                null => _entries.Count,
                "root" => 0,
                _ => 1 + _entries.IndexOf(Find(previousItemId, "create")),
            };
            Entry entry = Given(item);
            DropDraft();
            _entries.Insert(at, entry);
            Emit(new RealtimeItemAdded(Before(entry), entry.Item));
            Emit(new RealtimeItemDone(Before(entry), entry.Item));
            // A picture takes the model a second or two to read: what the user says about it comes after that.
            if (entry.Pictures != null) ReadAhead();
            else if (_soon != null) ReadSoon(AfterOptions);
        }

        /// <summary>A client's item as an entry (one of the conversation's, where it only names one).</summary>
        private Entry Given(RealtimeItem item)
        {
            if (item.Kind == RealtimeItemKind.Reference) return Find(item.Id, "reference");
            var entry = new Entry { Text = string.Join('\n', item.Content.Where(part => part.Text != null && part.Audio == null).Select(part => part.Text)) };
            float[] heard = item.Content.Where(part => part.Audio != null).SelectMany(part =>
            {
                float[] samples = RealtimeAudio.Decode(_options.InputEncoding, part.Audio);
                return new StreamingResampler(_options.InputEncoding.SampleRate(), Rate).Add(samples, last: true);
            }).ToArray();
            if (heard.Length > Samples(LongestTurn))
                throw new RealtimeRequestException("invalid_value", "item.content", $"A message has at most {LongestTurn / 60:0} minutes of audio.");
            if (heard.Length > 0)
            {
                entry.Clip = entry.Sound = WriteClip(heard, Rate);
                entry.Seconds = heard.Length / (double)Rate;
            }
            foreach (RealtimeContent part in item.Content.Where(part => part.Image != null)) (entry.Pictures ??= new()).Add(WritePicture(part.Image));
            if (item.Role == "user") entry.Time = UsersTime;
            entry.Item = item with { Id = item.Id ?? NewId("item"), Content = item.Content.Select(part => part with { Audio = null, Image = null }).ToArray() };
            return entry;
        }

        private void Delete(string itemId)
        {
            Entry entry = Find(itemId, "delete");
            if (_active != null && _active.Items.Contains(entry))
                throw new RealtimeRequestException("item_delete_invalid_item_id", "item_id", $"The item '{itemId}' is being made: cancel its response first.");
            DropDraft();
            _entries.Remove(entry);
            // Nothing goes on from what is not there any more.
            if (_reply != null && _reply.Question == entry) _reply.Question = null;
            if (_reply?.Message == entry) _reply = null;
            if (_cut?.Reply.Message == entry) _cut = null;
            if (_turn?.Merges is { } merges && (merges.Question == null || merges.Question == entry)) _turn.Merges = null;
            if (_turn is { Merges: null }) _turn.Before = null;
            Emit(new RealtimeItemDeleted(itemId));
        }

        private void Retrieve(string itemId)
        {
            Entry entry = Find(itemId, "retrieve");
            RealtimeItem item = entry.Item;
            string sound = entry.Sound;
            double? heard = entry.By?.HeardUpTo;
            RealtimeAudioEncoding encoding = entry.By?.Encoding ?? _options.InputEncoding;
            List<string> pictures = entry.Pictures;
            Emit(new RealtimeItemRetrieved(() => WithSound(WithPictures(item, pictures), sound, heard, encoding)));
        }

        private static RealtimeItem WithPictures(RealtimeItem item, List<string> pictures)
        {
            if (pictures == null) return item;
            int next = 0;
            try
            {
                return item with { Content = item.Content.Select(part => part.Kind == RealtimeContentKind.InputImage ? part with { Image = File.ReadAllBytes(pictures[next++]) } : part).ToArray() };
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return item; }
        }

        /// <summary>An item with its sound, the first <paramref name="heard"/> seconds of it where that is known. Without, once the
        /// session is over: its clips are gone.</summary>
        private static RealtimeItem WithSound(RealtimeItem item, string sound, double? heard, RealtimeAudioEncoding encoding)
        {
            if (sound == null) return item;
            float[] samples;
            int rate;
            try { samples = ReadClip(sound, out rate); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return item; }
            if (heard is double seconds) samples = samples[..Math.Min(samples.Length, (int)(seconds * rate))];
            byte[] audio = RealtimeAudio.Encode(encoding, new StreamingResampler(rate, encoding.SampleRate()).Add(samples, last: true));
            bool given = false;
            return item with
            {
                Content = item.Content.Select(part =>
                {
                    if (given || part.Kind is not (RealtimeContentKind.InputAudio or RealtimeContentKind.OutputAudio)) return part;
                    given = true;
                    return part with { Audio = audio };
                }).ToArray(),
            };
        }

        private void Truncate(string itemId, int audioEndMs)
        {
            Entry entry = Find(itemId, "truncate");
            if (entry.By is not { Speaks: true } reply || reply.Message != entry)
                throw new RealtimeRequestException("item_truncate_invalid_item_id", "item_id", "Only a spoken message of the assistant's can be truncated.");
            double seconds = audioEndMs / 1000.0;
            if (audioEndMs < 0 || seconds > reply.SpeechSeconds + 0.001)
                throw new RealtimeRequestException("invalid_value", "audio_end_ms",
                    $"The item has {reply.SpeechSeconds * 1000:0}ms of audio: it cannot be truncated at {audioEndMs}ms.");
            DropDraft();
            reply.HeardUpTo = seconds;
            if (reply.Over && !(reply.Whole && seconds >= reply.SoundSeconds - 0.05))
            {
                CutShort(reply, seconds);
                if (_cut?.Reply == reply) _cut = _cut with { Said = reply.Said };
                // (What is being read since they began to speak has more of it, or less.)
                ReadAhead();
            }
            Emit(new RealtimeItemTruncated(itemId, audioEndMs));
        }

        /// <summary>The user did not hear a reply to its end: it said what they heard of it, after <paramref name="heard"/> seconds
        /// of its speech (or what the client says they were).</summary>
        private void CutShort(Response reply, double heard)
        {
            if (reply.Message is not { } message) return;
            heard = reply.HeardUpTo ?? heard;
            string text = reply.Text.ToString(), part = reply.Speaks ? HeardPart(text, heard, reply.SoundSeconds, reply.Whole) : text;
            reply.Said = reply.Prefix + part;
            message.Text = string.IsNullOrWhiteSpace(reply.Said) ? "" : reply.Said + _model.InterruptedReplyMark;
            message.Record = null;
            message.Clip = null;
            message.Item = message.Item with { Content = new[] { message.Item.Content[0] with { Text = part } } };
            // The reply was whole, and enough of it was heard to hear it again.
            if (reply.Whole && heard > 0.5 && message.Sound != null && HearsAgain(reply))
            {
                float[] samples = ReadClip(message.Sound, out int rate);
                message.Clip = WriteClip(samples.AsSpan(0, Math.Min(samples.Length, (int)(heard * rate))), rate);
            }
            // The client stops playing it.
            _playing.Remove(reply);
        }

        /// <summary>The words of the assistant's that the user has heard, the newest first.</summary>
        private IEnumerable<string> Said()
        {
            for (int i = _entries.Count - 1; i >= 0; i--)
                if (!_entries[i].Hidden && _entries[i].Item is { Kind: RealtimeItemKind.Message, Role: "assistant" }
                    && (_entries[i].By?.Said ?? _entries[i].Text) is { Length: > 0 } words) yield return words;
        }

        /// <summary>The model hears a whole reply again in later turns. One that went on after a cut is in two parts: it reads it.</summary>
        private bool HearsAgain(Response reply) => _model.HearsItsReplies && reply.Prefix.Length == 0;

        /// <summary>About the part of <paramref name="text"/> that the first <paramref name="heard"/> seconds of its speech say.
        /// <paramref name="made"/> seconds of that are there, all of it where it is <paramref name="whole"/>.</summary>
        internal static string HeardPart(string text, double heard, double made, bool whole)
        {
            if (whole && heard >= made) return text;
            // Speech that is still being made is behind its text, which tells about how long all of it will be.
            double expected = text.Sum(SecondsToSay), left = heard / (whole ? made : Math.Max(made, expected)) * expected;
            int end = 0;
            while (end < text.Length && (left -= SecondsToSay(text[end])) >= 0) end++;
            // Not within a word, nor with the space before the next: the model writes that itself where it goes on from here.
            if (end < text.Length && char.IsAsciiLetterOrDigit(text[end]))
                while (end > 0 && char.IsAsciiLetterOrDigit(text[end - 1])) end--;
            return text[..end].TrimEnd();
        }

        // Fitted to 860 s of Sophon-Realtime's Chinese and English speech, whose length it tells within 10%.
        private static double SecondsToSay(char c) => c is ',' or '.' or '!' or '?' or ';' or ':' or '，' or '。' or '！' or '？' or '；' or '：' or '…' ? 0.38
            : c >= '⺀' ? 0.19 : 0.06;

        /// <summary>What the user's clock showed, and when that was.</summary>
        private (DateTimeOffset Shown, long At)? _clock;

        private void SetClock(DateTimeOffset? shown) => _clock = shown is { } time ? (time, _time.GetTimestamp()) : null;

        private DateTimeOffset? UsersTime => _clock is { } clock ? clock.Shown + _time.GetElapsedTime(clock.At) : null;

        /// <summary>The time as it stands beside what the user says, or null: it has hardly changed since the model was told last. It has no words, which would be
        /// in a language.</summary>
        private static string TimeNote(DateTimeOffset time, DateTimeOffset told)
            => (time - told).Duration() < TimeSpan.FromMinutes(1) ? null : time.ToString(time.Date == told.Date ? "(HH:mm)" : "(yyyy-MM-dd HH:mm)", CultureInfo.InvariantCulture);

        /// <summary>The conversation as the model is given it.</summary>
        private List<ChatMessage> Conversation(IEnumerable<Entry> entries, string instructions)
        {
            var messages = new List<ChatMessage>();
            DateTimeOffset? told = _clock?.Shown;
            if (!string.IsNullOrWhiteSpace(instructions)) messages.Add(new ChatMessage { Role = "system", Content = instructions });
            Entry[] seen = entries.Where(entry => entry.Item.Status != RealtimeItemStatus.InProgress).ToArray();
            for (int i = 0; i < seen.Length; i++)
            {
                Entry entry = seen[i];
                RealtimeItem item = entry.Item;
                if (item.Kind == RealtimeItemKind.FunctionCall)
                {
                    if (messages.LastOrDefault() is not { Role: "assistant" } caller)
                        messages.Add(caller = new ChatMessage { Role = "assistant", Content = "" });
                    (caller.ToolCalls ??= new List<ToolCall>()).Add(new ToolCall
                    {
                        Id = item.CallId, Name = item.Name, Index = caller.ToolCalls.Count, Arguments = ArgumentsOf(item.Arguments),
                    });
                    continue;
                }
                if (item.Kind == RealtimeItemKind.FunctionCallOutput)
                {
                    messages.Add(new ChatMessage { Role = "tool", ToolCallId = item.CallId, Content = item.Output });
                    continue;
                }
                // What a reply said before it called a function is read with the call.
                bool calls = item.Role == "assistant" && i + 1 < seen.Length && seen[i + 1].Item.Kind == RealtimeItemKind.FunctionCall;
                string clip = calls ? null : entry.Clip;
                if (item.Role == "assistant" && clip == null && string.IsNullOrWhiteSpace(entry.Text)) continue;
                var message = new ChatMessage { Role = item.Role, Content = item.Role == "assistant" && clip != null ? "" : entry.Text ?? "" };
                if (entry.Time is { } time && told is { } last && (clip != null || message.Content.Length > 0) && TimeNote(time, last) is { } note)
                {
                    message.Content = message.Content.Length == 0 ? note : message.Content + "\n" + note;
                    told = time;
                }
                if (clip != null) message.AudioPaths = new List<string> { clip };
                if (entry.Pictures != null) message.ImagePaths = new List<string>(entry.Pictures);
                if (!calls) entry.Record?.ApplyTo(message);
                if (item.Role != "user" || !JoinShown(messages, message)) messages.Add(message);
            }
            return messages;
        }

        /// <summary>A picture that the user shows without a word belongs to what the user says next: when that is what <paramref name="messages"/> ends
        /// with, <paramref name="next"/> takes its place, with the picture.</summary>
        internal static bool JoinShown(List<ChatMessage> messages, ChatMessage next)
        {
            if (messages is not [.., { Role: "user", ImagePaths: { Count: > 0 } shown, AudioPaths: not { Count: > 0 } } last] || !string.IsNullOrWhiteSpace(last.Content)) return false;
            next.ImagePaths = shown.Concat(next.ImagePaths ?? Enumerable.Empty<string>()).ToList();
            messages[^1] = next;
            return true;
        }

        /// <summary>A function call's arguments as its item carries them.</summary>
        private static Dictionary<string, object> ArgumentsOf(string json)
            => string.IsNullOrWhiteSpace(json) ? new() : JsonSerializer.Deserialize<Dictionary<string, object>>(json);

        /// <summary>A longer conversation than the model was tuned with, or than fits its window, loses its oldest turns from the
        /// model's view: several at a time, so that most prompts still begin as the one before them did.</summary>
        /// <param name="question">The turn that is to be answered, which does not count.</param>
        private void ForgetOldTurns(Entry question)
        {
            if (!_options.ForgetsOldTurns) return;
            List<(int First, double Seconds)> turns = TurnsBut(question);
            int forgotten = 0;
            if (_model.TurnPolicy is { } policy)
            {
                double seconds = turns.Sum(turn => turn.Seconds);
                bool TooLong(int count, double share)
                    => policy.HistoryTurns > 0 && count > share * policy.HistoryTurns || policy.HistorySpeechSeconds > 0 && seconds > share * policy.HistorySpeechSeconds;
                if (TooLong(turns.Count, 1))
                    while (forgotten < turns.Count - 1 && TooLong(turns.Count - forgotten, 0.75)) seconds -= turns[forgotten++].Seconds;
            }
            if (_tokens > MostOfWindow * _model.Window && _model.Window > 0) forgotten = Math.Max(forgotten, turns.Count / 2);
            if (forgotten == 0) return;
            _tokens = 0;
            foreach (Entry entry in _entries.Take(turns[forgotten].First))
                if (entry.Item.Role != "system") entry.Hidden = true;
        }

        /// <summary>The user's turns in the model's view but <paramref name="question"/>: where each begins, which is with the pictures shown without
        /// a word before it (<see cref="JoinShown"/>), and how long the user speaks in it.</summary>
        private List<(int First, double Seconds)> TurnsBut(Entry question)
        {
            var turns = new List<(int First, double Seconds)>();
            var shown = new Queue<int>();
            for (int i = 0; i < _entries.Count; i++)
            {
                Entry entry = _entries[i];
                if (entry.Hidden || entry == question) continue;
                bool said = entry.Item.Role == "user";
                if (said && entry.Pictures != null && entry.Clip == null && string.IsNullOrWhiteSpace(entry.Text))
                {
                    shown.Enqueue(i);
                    if (shown.Count > PicturesOfTurn) turns.Add((shown.Dequeue(), 0));
                    continue;
                }
                // (Pictures that were answered as they are were a turn.)
                if (said || shown.Count > 0) turns.Add((shown.TryPeek(out int first) ? first : i, entry.Seconds));
                shown.Clear();
            }
            return turns;
        }

        /// <summary>The language the client named for the conversation, or null.</summary>
        private string NamedLanguage => _options.Language ?? _options.Transcription?.Language;

        /// <summary>The language the conversation seems to be in, or null: what the user types tells it, and what the model says to
        /// what it hears.</summary>
        private string LikelyLanguage => _model.LanguageOf(_entries.FindLast(entry => !entry.Hidden && entry.Item.Role == "user")?.Text)
            ?? _spokenLanguage ?? _model.LanguageOf(_options.Instructions);

        private string WriteClip(ReadOnlySpan<float> samples, int rate)
        {
            string path = Path.Combine(_directory, $"{++_clips}.wav");
            File.WriteAllBytes(path, Lfm3SpeechAudio.Wav(samples.ToArray(), rate));
            return path;
        }

        /// <summary>A picture the model can read: with one that it cannot, every later reply would fail.</summary>
        private string WritePicture(byte[] picture)
        {
            const int smallest = 32;
            if (!_model.Sees) throw new RealtimeRequestException("invalid_value", "item.content", $"{_model.Name} does not see: it takes speech and text, no pictures.");
            int width, height;
            try { MediaCodecs.Image.DecodeRgba(picture, out width, out height); }
            catch (Exception ex) when (ex is not OutOfMemoryException) { throw new RealtimeRequestException("invalid_value", "item.content", $"The picture cannot be read: {ex.Message}"); }
            if (width < smallest || height < smallest)
                throw new RealtimeRequestException("invalid_value", "item.content", $"The picture has {width} x {height} pixels; it needs at least {smallest} on each side.");
            string path = Path.Combine(_directory, $"{++_clips}.img");
            File.WriteAllBytes(path, picture);
            return path;
        }

        /// <summary>What <see cref="WriteClip"/> wrote. The session may end meanwhile, and delete it.</summary>
        private static float[] ReadClip(string path, out int rate)
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            byte[] file = new byte[stream.Length];
            stream.ReadExactly(file);
            rate = BitConverter.ToInt32(file, 24);
            return RealtimeAudio.Decode(RealtimeAudioEncoding.Pcm16, file.AsSpan(44));
        }

        private static void DeleteClip(string path)
        {
            try { if (path != null) File.Delete(path); }
            catch (IOException) { /* it goes with the directory */ }
        }
    }
}
