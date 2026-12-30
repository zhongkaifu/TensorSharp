// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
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
            // A model that follows its user by itself is not asked what it hears.
            if (string.IsNullOrEmpty(speaker.LanguageChangeNote("en")) && string.IsNullOrEmpty(speaker.LanguageChangeNote("zh"))) return null;
            int asked = history.FindLastIndex(message => message?.Role == "user");
            if (asked < 0 || history[asked].AudioPaths is not { Count: > 0 } clips || SpokenLanguage.Of(history[asked].Content) != null) return null;
            lastReply ??= SpokenLanguage.Telling(history.Take(asked).Reverse().Where(message => message?.Role == "assistant").Select(message => message.Content));
            if (string.IsNullOrWhiteSpace(lastReply) && lastNote == null) return null;
            string? language;
            try
            {
                language = await languageOf(clips[^1], cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                // (A model that is gone, or a user who wants no reply any more, ends the reply itself.)
                if (!cancellationToken.IsCancellationRequested)
                    logger.LogWarning(ex, "speech.language could not be found out: the reply may go on in the one of the conversation");
                return null;
            }
            if (language == null || speaker.LanguageChangeNote(language) is not { Length: > 0 } note) return null;
            if (language == SpokenLanguage.Of(lastReply) && lastNote?.EndsWith(note, StringComparison.Ordinal) != false) return null;
            logger.LogDebug("speech.language the user has changed to {Language}", language);
            return note;
        }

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

        /// <summary>Test seam: answers in place of <see cref="LanguageOfSpeechAsync"/>.</summary>
        internal Func<string, CancellationToken, Task<string?>>? LanguageOfSpeechOverride { get; init; }

        /// <summary>
        /// The language (a code) that is spoken in a clip, or null: nothing tells it for certain. The loaded model would answer the clip in it, were it
        /// all of a conversation under the model's own prompt: a request of its own on the engine (<see cref="SpokenLanguageDriver"/>), batched
        /// with every other one.
        /// </summary>
        internal async Task<string?> LanguageOfSpeechAsync(string clipPath, CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrEmpty(clipPath);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            List<ChatMessage> asked = WithSpokenSystemPrompt(new List<ChatMessage> { Spoken("", clipPath) }, model as ISpeechOutputModel, language: null);
            using var driver = new SpokenLanguageDriver(model.Tokenizer);
            await AskAboutSpeechAsync(model, EngineOf(model), "language", new[] { (asked, (ISequenceStepDriver)driver) }, SpokenLanguageDriver.MostTokens,
                cancellationToken).ConfigureAwait(false);
            return driver.Language;
        }
    }
}
