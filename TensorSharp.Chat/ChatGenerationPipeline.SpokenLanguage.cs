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
        /// A conversation under the model's own prompt (<see cref="SpokenSystemPrompt"/>) for which nobody named a language, with a note beside
        /// its newest turn that the user has changed theirs (<see cref="ISpeechOutputModel.LanguageChangeNote"/>): a small model may go on in
        /// the language of the conversation whatever it hears. Null where they have not, or nothing tells it for certain. What is typed needs
        /// none, and may hold words of other languages.
        /// </summary>
        /// <param name="lastReply">What the model said last, or null: the conversation has its words.</param>
        /// <param name="languageOf">The language that is spoken in a clip (<see cref="LanguageOfSpeechAsync"/>).</param>
        internal static async Task<List<ChatMessage>?> WithLanguageNoteAsync(List<ChatMessage> history, string? lastReply, ISpeechOutputModel speaker,
            Func<string, CancellationToken, Task<string?>> languageOf, ILogger logger, CancellationToken cancellationToken)
        {
            int asked = history.FindLastIndex(message => message?.Role == "user");
            if (asked < 0 || history[asked].AudioPaths is not { Count: > 0 } clips || SpokenLanguage.Of(history[asked].Content) != null) return null;
            lastReply ??= history.Take(asked).LastOrDefault(message => message?.Role == "assistant" && !string.IsNullOrWhiteSpace(message.Content))?.Content;
            if (string.IsNullOrWhiteSpace(lastReply)) return null;
            string? language;
            try
            {
                language = await languageOf(clips[^1], cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not (OperationCanceledException or ModelUnloadedException))
            {
                logger.LogWarning(ex, "speech.language could not be found out: the reply may go on in the one of the conversation");
                return null;
            }
            if (language == null || language == SpokenLanguage.Of(lastReply) || speaker.LanguageChangeNote(language) is not { Length: > 0 } note) return null;
            logger.LogDebug("speech.language the user has changed to {Language}", language);
            ChatMessage noted = history[asked].WithRole(history[asked].Role);
            noted.Content = string.IsNullOrWhiteSpace(noted.Content) ? note : noted.Content + "\n" + note;
            return new List<ChatMessage>(history) { [asked] = noted };
        }

        /// <summary>Test seam: answers in place of <see cref="LanguageOfSpeechAsync"/>.</summary>
        internal Func<string, CancellationToken, Task<string?>>? LanguageOfSpeechOverride { get; init; }

        /// <summary>
        /// The language (a code) that is spoken in a clip, or null: nothing tells it for certain. The loaded model would answer the clip in it, were it
        /// all of a conversation under the model's own prompt: a request of its own on the engine (<see cref="SpokenLanguageDriver"/>), batched
        /// with every other one, which leaves nothing in the prefix cache.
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
