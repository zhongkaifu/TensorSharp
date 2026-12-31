// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Server
{
    internal sealed partial class ChatGenerationPipeline
    {
        /// <summary>
        /// What to say beside the newest turn of a conversation under the model's own prompt (<see cref="SpokenSystemPrompt"/>) for which nobody
        /// named a language: that the user has changed theirs with it (<see cref="ISpeechOutputModel.LanguageChangeNote"/>), for a small model may
        /// go on in the language of the conversation whatever it hears. Null where they have not, or nothing tells it for certain. What is typed
        /// needs none, and may hold words of other languages. It never fails: a reply does without it.
        /// </summary>
        /// <param name="lastReply">What the model said last (<see cref="SpokenLanguage.Telling"/>), or null: the conversation has its words.</param>
        /// <param name="lastNote">The words of the newest earlier turn that has such a note at its end, or null. The note goes on saying what it says:
        /// after a reply that tells nothing ("Paris.") the last one that does may be older, and who comes back to its language needs a note too.</param>
        /// <param name="languageOf">The language that is spoken in a clip (<see cref="LanguageOfSpeechAsync"/>).</param>
        internal static async Task<string?> LanguageNoteAsync(List<ChatMessage> history, string? lastReply, string? lastNote, ISpeechOutputModel speaker,
            Func<string, CancellationToken, Task<string?>> languageOf, ILogger logger, CancellationToken cancellationToken)
        {
            if (NoteForTurn(history, lastReply, lastNote, speaker) is not { } noteFor) return null;
            string? language;
            try
            {
                language = await languageOf(history.FindLast(message => message?.Role == "user")!.AudioPaths[^1], cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                // (A model that is gone, or a user who wants no reply any more, ends the reply itself.)
                if (!cancellationToken.IsCancellationRequested)
                    logger.LogWarning(ex, "speech.language could not be found out: the reply may go on in the one of the conversation");
                return null;
            }
            if (language == null || noteFor(language) is not { } note) return null;
            logger.LogDebug("speech.language the user has changed to {Language}", language);
            return note;
        }

        /// <summary>What to say beside the newest turn if it is in a language (null: nothing, the model goes on in it), or null: nothing whatever it is in
        /// (<see cref="LanguageNoteAsync"/>, with the same parameters).</summary>
        internal static Func<string, string?>? NoteForTurn(List<ChatMessage> history, string? lastReply, string? lastNote, ISpeechOutputModel speaker)
        {
            ChatMessage? instructions = history.Find(message => message?.Role == "system");
            // A model that follows its user by itself is not asked what it hears.
            if (!NotesLanguage(speaker, instructed: instructions != null)) return null;
            int asked = history.FindLastIndex(message => message?.Role == "user");
            if (asked < 0 || history[asked].AudioPaths is not { Count: > 0 } || SpokenLanguage.Of(history[asked].Content) != null) return null;
            lastReply ??= SpokenLanguage.Telling(history.Take(asked).Reverse().Where(message => message?.Role == "assistant").Select(message => message.Content));
            // Before the first reply it is the instructions' language that the model would go on in.
            if (string.IsNullOrWhiteSpace(lastReply)) lastReply = instructions?.Content;
            if (string.IsNullOrWhiteSpace(lastReply) && lastNote == null) return null;
            string? goesOnIn = SpokenLanguage.Of(lastReply);
            return language => speaker.LanguageChangeNote(language, instructed: instructions != null) is not { Length: > 0 } note
                || language == goesOnIn && lastNote?.EndsWith(note, StringComparison.Ordinal) != false ? null : note;
        }

        /// <summary>The model is told in which language to go on (<see cref="ISpeechOutputModel.LanguageChangeNote"/>).</summary>
        internal static bool NotesLanguage(ISpeechOutputModel? speaker, bool instructed)
            => speaker != null && new[] { "en", "zh" }.Any(language => !string.IsNullOrEmpty(speaker.LanguageChangeNote(language, instructed)));

        /// <summary>
        /// A conversation as it goes to a model made for spoken ones: under the model's own prompt where it has none
        /// (<see cref="SpokenSystemPrompt"/>), and, if nobody named a language, told where the user has changed theirs
        /// (<see cref="WithEarlierLanguageNotes"/>). Whether they have with its newest turn takes the model to find out:
        /// <see cref="WithLanguageNoteAsync"/>. The caller's list and messages are not changed.
        /// </summary>
        internal static List<ChatMessage> AsSpokenConversation(List<ChatMessage> history, ISpeechOutputModel? speaker, string? language)
            => SpokenSystemPrompt(history, speaker, language) is not { Length: > 0 } ? history
                : WithSpokenSystemPrompt(string.IsNullOrWhiteSpace(language) ? WithEarlierLanguageNotes(history, speaker!) : history, speaker, language);

        /// <summary>That conversation, to which a host may have added since, with a note beside its newest turn if the user has changed their
        /// language with it (<see cref="LanguageNoteAsync"/>).</summary>
        /// <param name="sent">It as the client sent it: a library's passages in the newest turn are not the user's words, nor is the note one to
        /// search a library for.</param>
        internal static async Task<List<ChatMessage>> WithLanguageNoteAsync(List<ChatMessage> history, List<ChatMessage> sent, ISpeechOutputModel? speaker,
            string? language, Func<string, CancellationToken, Task<string?>> languageOf, ILogger logger, CancellationToken cancellationToken)
            => string.IsNullOrWhiteSpace(language) && SpokenSystemPrompt(sent, speaker, language) is { Length: > 0 }
                && await LanguageNoteAsync(sent, null, null, speaker!, languageOf, logger, cancellationToken).ConfigureAwait(false) is { } note
                ? WithNote(history, history.FindLastIndex(message => message?.Role == "user"), note) : history;

        /// <summary>
        /// The conversation with that note beside each earlier spoken turn too from which on the replies are in another language. A client
        /// sends its conversation without the notes, and the model falls back into the language it began in.
        /// </summary>
        internal static List<ChatMessage> WithEarlierLanguageNotes(List<ChatMessage> history, ISpeechOutputModel speaker)
        {
            string? before = null;
            int turn = -1, newest = history.FindLastIndex(message => message?.Role == "user");
            for (int i = 0; i < newest; i++)
            {
                if (history[i]?.Role == "user") turn = i;
                if (history[i]?.Role != "assistant" || SpokenLanguage.Of(history[i].Content) is not { } language) continue;
                if (before != null && language != before && turn >= 0 && history[turn].AudioPaths is { Count: > 0 }
                    && SpokenLanguage.Of(history[turn].Content) == null && speaker.LanguageChangeNote(language) is { Length: > 0 } note)
                    history = WithNote(history, turn, note);
                before = language;
            }
            return history;
        }

        /// <summary>The conversation with a note at the end of a turn. The caller's list and message are not changed.</summary>
        internal static List<ChatMessage> WithNote(List<ChatMessage> history, int turn, string note)
        {
            ChatMessage noted = history[turn].WithRole(history[turn].Role);
            noted.Content = string.IsNullOrWhiteSpace(noted.Content) ? note : noted.Content + (noted.Content.EndsWith('\n') ? "" : "\n") + note;
            return new List<ChatMessage>(history) { [turn] = noted };
        }

        /// <summary>
        /// A reply that begins its conclusion in its own language, where its model has begun it with the words of its prompt
        /// (<see cref="SpokenThoughtPolicy.Concludes"/>). What may become those words waits for what follows; nothing else does.
        /// </summary>
        /// <param name="said">What the reply has said before.</param>
        /// <param name="languageOf">The language (a code) that a text shows it is in, or null.</param>
        /// <param name="likelyLanguage">Finds out the one of a reply that shows none.</param>
        internal static async IAsyncEnumerable<ChatStreamUpdate> ConcludedInItsLanguageAsync(IAsyncEnumerable<ChatStreamUpdate> reply, SpokenThoughtPolicy? policy,
            string? said, Func<string, string?> languageOf, Func<CancellationToken, Task<string?>> likelyLanguage, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            string waiting = "";
            StringBuilder all = new(said), words = new();
            void Give(int characters, string? instead = null)
            {
                string given = instead ?? waiting[..characters];
                all.Append(given);
                words.Append(given);
                waiting = waiting[characters..];
            }
            await foreach (ChatStreamUpdate update in reply.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                bool isText = update is { Done: false, ToolProgressPhase: null } && update.ParsedToolCalls is not { Count: > 0 };
                if (policy?.Concludes is not { Length: > 0 } concludes || !isText && waiting.Length == 0)
                {
                    yield return update;
                    continue;
                }
                if (isText) waiting += update.Piece;
                while (waiting.Length > 0)
                {
                    (int begins, int length) = FindConclusion(waiting, all.Length > 0 ? all[^1] : ' ', concludes);
                    Give(begins);
                    if (waiting.Length == 0) break;
                    string? language = languageOf(all.ToString()) ?? (length > 0 ? await likelyLanguage(cancellationToken).ConfigureAwait(false) ?? "en" : null);
                    string? own = language == null ? "" : policy.ConcludesIn(language);
                    if (own == null) Give(length > 0 ? length : waiting.Length);
                    else if (length == 0) break;
                    // (Chinese and Japanese have no space after them.)
                    else Give(own[0] is >= '\u3040' and <= '\u9FFF' ? waiting.Length - waiting.AsSpan(length).TrimStart().Length : length, char.IsLower(waiting[0]) ? char.ToLowerInvariant(own[0]) + own[1..] : own);
                }
                if (!isText) Give(waiting.Length);
                if (words.Length > 0) yield return isText ? update with { Piece = words.ToString() } : ChatStreamUpdate.Text(words.ToString());
                words.Clear();
                if (!isText) yield return update;
            }
        }

        /// <summary>Where a text first has the words that begin a conclusion, and how long they are there; 0: they may become those once more of it comes. The end of
        /// the text where it has nothing of them.</summary>
        private static (int Begins, int Length) FindConclusion(string text, char before, string concludes)
        {
            for (int at = 0; at < text.Length; at++)
            {
                if (char.IsAsciiLetterOrDigit(at > 0 ? text[at - 1] : before)) continue;
                string rest = text[at..];
                if (concludes.StartsWith(rest, StringComparison.OrdinalIgnoreCase)) return (at, 0);
                if (!rest.StartsWith(concludes, StringComparison.OrdinalIgnoreCase)) continue;
                string after = rest[concludes.Length..];
                if (string.IsNullOrWhiteSpace(after)) return (at, 0);
                // ("So the answer isn't" begins none. Chinese has nothing between that and the answer.)
                if (!char.IsAsciiLetter(concludes[^1]) || !char.IsAsciiLetterOrDigit(after[0]) && after[0] is not ('\'' or '’')) return (at, concludes.Length);
            }
            return (text.Length, 0);
        }

        /// <summary>Where a text first says that it gives the answer (<see cref="SpokenThoughtPolicy.Answers"/>), or may once more of it comes (not certain). The end of
        /// the text where it does not.</summary>
        internal static (int Begins, bool IsCertain) FindAnswer(string text, IReadOnlyList<string> answers)
        {
            (int begins, bool isCertain) = (text.Length, false);
            foreach (string words in answers)
            {
                (int at, int length) = FindConclusion(text, ' ', words);
                if (at < begins) (begins, isCertain) = (at, length > 0);
            }
            return (begins, isCertain);
        }

        /// <summary>Test seam: answers in place of <see cref="LanguageOfSpeechAsync"/>.</summary>
        internal Func<string, CancellationToken, Task<string?>>? LanguageOfSpeechOverride { get; init; }

        /// <summary>
        /// The language (a code) that is spoken in a clip, or null: nothing tells it for certain. A model that can writes down how the clip begins; any
        /// other begins to answer it, were it all of a conversation under the model's own prompt, which tells less: "How much is 327 times 48?" is
        /// answered by a number. A request of its own on the engine (<see cref="SpokenLanguageDriver"/>), batched with every other one.
        /// </summary>
        internal async Task<string?> LanguageOfSpeechAsync(string clipPath, CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrEmpty(clipPath);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            List<ChatMessage> asked = model is ISpeechTranscribingModel { WritesDownSpeech: true } writer ? ToWriteDown(writer, clipPath, language: null)
                : WithSpokenSystemPrompt(new List<ChatMessage> { Spoken("", clipPath) }, model as ISpeechOutputModel, language: null);
            using var driver = new SpokenLanguageDriver(model.Tokenizer);
            await AskAboutSpeechAsync(model, EngineOf(model), "language", new[] { (asked, (ISequenceStepDriver)driver) }, SpokenLanguageDriver.MostTokens,
                cancellationToken).ConfigureAwait(false);
            return driver.Language;
        }
    }
}
