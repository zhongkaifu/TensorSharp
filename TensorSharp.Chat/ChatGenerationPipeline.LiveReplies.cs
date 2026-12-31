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
using TensorSharp.Runtime.Grammar;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Realtime;

namespace TensorSharp.Server
{
    internal sealed partial class ChatGenerationPipeline
    {
        /// <summary>
        /// A reply in a live conversation (<see cref="RealtimeSession"/>): its text with the client's functions told apart
        /// from it, and its speech where it is spoken. The model speaks it itself where it can (<see cref="SpeechReplyPath.Direct"/>);
        /// a reply that may call functions, one that goes on from words it has said, and one in a language that the model's own
        /// speech does not speak are text that is spoken as it is written.
        /// </summary>
        internal IAsyncEnumerable<ChatStreamUpdate> LiveReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens,
            SamplingConfig sampling, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(request);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            bool calls = request.Tools is { Count: > 0 };
            SpokenThoughtPolicy policy = (model as ISpokenThoughtModel)?.SpokenThought, thought = calls ? null : policy;
            if (calls) sampling = WithToolChoice(policy != null ? request.Sampling ?? SamplingConfig.Greedy : sampling, model, request);
            IAsyncEnumerable<ChatStreamUpdate> Text(ReplySpeaker decoder, CancellationToken ct)
            {
                IAsyncEnumerable<ChatStreamUpdate> reply = ChatStreamWithMetricsAsync(session, request.History, maxTokens, ct, sampling, request.Tools,
                    enableThinking: false, new ChatTurnContext { ReplyPrefix = request.Said, IsLive = true });
                string architecture = model.Config.Architecture;
                return calls || OutputParserFactory.IsAlwaysRequired(architecture, model.Config.ChatTemplate, sampling)
                    ? TellCallsApartAsync(reply, architecture, request.Tools, ct, decoder == null ? null : decoder.Pause,
                        decoder == null || policy?.CallNotice == null ? null
                            : stop => CallNoticeAsync(request, policy.CallNotice, LanguageOfSpeechOverride ?? LanguageOfSpeechAsync, _logger, stop)) : reply;
            }
            if (!request.Speaks)
                return thought == null ? Text(null, cancellationToken) : ThoughtThroughReplyStreamAsync(session, request, maxTokens, model, thought, cancellationToken);

            if (model is not ISpeechOutputModel { HasSpeechOutput: true } speaker)
                throw new NotSupportedException((model as ISpeechOutputModel)?.SpeechOutputUnavailableReason
                    ?? $"The loaded model ({model.Config.Architecture}) has no speech output.");
            var speech = new SpeechReplyOptions
            {
                Voice = request.Voice, Language = request.Language, Seed = request.SpeechSeed, Temperature = request.SpeechTemperature,
            };
            if (thought != null) return ThoughtfulReplyStreamAsync(session, request, maxTokens, model, thought, speaker, speech, cancellationToken);
            IAsyncEnumerable<ChatStreamUpdate> Spoken(string language, CancellationToken ct) => SpokenTextReplyAsync(Text, speaker, speech,
                // A speech decoder reads the language from the words, which know it better than a guess.
                speaker.SpeechReplyPathFor(language) == SpeechReplyPath.Streamed ? request.Language : language,
                ReplySpeaker.DefaultMaxLeadSeconds, onSpeech: null, ct);
            string likely = request.Language ?? request.LikelyLanguage;
            if (calls || !string.IsNullOrEmpty(request.Said) || speaker.SpeechReplyPathFor(likely) != SpeechReplyPath.Direct)
                return Spoken(likely, cancellationToken);
            IAsyncEnumerable<ChatStreamUpdate> own = ChatStreamWithMetricsAsync(session, request.History, maxTokens, cancellationToken, sampling, null,
                enableThinking: false, new ChatTurnContext { Speech = speech, IsLive = true });
            return request.Language != null ? own : InSpokenLanguageAsync(own, speaker, Spoken, _logger, cancellationToken);
        }

        /// <summary>
        /// A reply that the model speaks itself, unless it turns out to be in a language that its own speech does not speak (it
        /// answers in the language it hears, which nothing else tells): its first words come before their speech, and if they
        /// are in such a language the reply is made anew by <paramref name="another"/>, before any of it was given.
        /// </summary>
        internal static async IAsyncEnumerable<ChatStreamUpdate> InSpokenLanguageAsync(IAsyncEnumerable<ChatStreamUpdate> own, ISpeechOutputModel speaker,
            Func<string, CancellationToken, IAsyncEnumerable<ChatStreamUpdate>> another, ILogger logger, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var words = new StringBuilder();
            var held = new List<ChatStreamUpdate>();
            string language = null;
            using (var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken))
            {
                await foreach (ChatStreamUpdate update in own.WithCancellation(stop.Token).ConfigureAwait(false))
                {
                    if (held != null)
                    {
                        words.Append(update.Piece);
                        if (update.Audio == null && !update.Done)
                        {
                            held.Add(update);
                            continue;
                        }
                        string written = speaker.SpeechLanguageOf(words.ToString(), null);
                        if (speaker.SpeechReplyPathFor(written) != SpeechReplyPath.Direct)
                        {
                            language = written;
                            stop.Cancel();
                            break;
                        }
                        foreach (ChatStreamUpdate first in held) yield return first;
                        held = null;
                    }
                    yield return update;
                }
            }
            if (language == null) yield break;
            logger.LogInformation(LogEventIds.ChatStarted, "speech.reply is in {Language}, which the model's own speech does not speak: it is spoken from its text", language);
            await foreach (ChatStreamUpdate update in another(language, cancellationToken).ConfigureAwait(false)) yield return update;
        }

        /// <summary>A text reply with its function calls (<see cref="ChatStreamUpdate.ParsedToolCalls"/>) and its reasoning told apart
        /// from its words, each call as soon as it is whole.</summary>
        /// <param name="pause">Has what speaks the reply say its words to their end: called when a call begins, for writing that takes a while.</param>
        /// <param name="notice">What is said before a call where the model says nothing, or null.</param>
        internal static async IAsyncEnumerable<ChatStreamUpdate> TellCallsApartAsync(IAsyncEnumerable<ChatStreamUpdate> reply, string architecture,
            List<ToolFunction> tools, [EnumeratorCancellation] CancellationToken cancellationToken, Action pause = null, Func<CancellationToken, Task<string>> notice = null)
        {
            IOutputParser parser = OutputParserFactory.Create(architecture);
            parser.Init(false, tools);
            parser.StreamWithoutHolding();
            bool saysSomething = false, calls = false;
            string recent = "";
            await foreach (ChatStreamUpdate update in reply.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                if (update.RawGenerationSuffix != null && !update.Done) parser.SetGenerationPromptSuffix(update.RawGenerationSuffix);
                if (!update.Done && string.IsNullOrEmpty(update.Piece)) continue;
                ParsedOutput parsed = update.Done ? FinishReasonMapper.EndReply(parser, update.FinishReason) : parser.Add(update.Piece, false);
                if (!string.IsNullOrEmpty(parsed.Content) || !string.IsNullOrEmpty(parsed.Thinking) || parsed.ToolCalls is { Count: > 0 })
                    yield return ChatStreamUpdate.Parsed(parsed.Content, parsed.Thinking, parsed.ToolCalls);
                saysSomething |= !string.IsNullOrWhiteSpace(parsed.Content);
                if (!calls && !update.Done) recent = recent[Math.Max(0, recent.Length - QwenXmlToolGrammar.CallOpen.Length)..] + update.Piece;
                if (!calls && recent.Contains(QwenXmlToolGrammar.CallOpen, StringComparison.Ordinal))
                {
                    calls = true;
                    if (!saysSomething && notice != null && await notice(cancellationToken).ConfigureAwait(false) is { Length: > 0 } words)
                        yield return ChatStreamUpdate.Parsed(words, null, null);
                    pause?.Invoke();
                }
                if (update.Done) yield return update;
            }
        }

        /// <summary>What a reply says before its first function call (<see cref="SpokenThoughtPolicy.CallNotice"/>), in the language the user has just
        /// spoken, or null: it goes on from a function's result, and they have heard it.</summary>
        /// <param name="languageOf">The language that is spoken in a clip (<see cref="LanguageOfSpeechAsync"/>).</param>
        internal static async Task<string> CallNoticeAsync(RealtimeReplyRequest request, Func<string, string> notice,
            Func<string, CancellationToken, Task<string>> languageOf, ILogger logger, CancellationToken cancellationToken)
        {
            if (!string.IsNullOrEmpty(request.Said) || request.History is not [.., { Role: "user" } asked]) return null;
            string language = request.Language ?? SpokenLanguage.Of(asked.Content);
            if (language == null && asked.AudioPaths is [.., string clip])
                try
                {
                    language = await languageOf(clip, cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
                {
                    logger.LogWarning(ex, "speech.language could not be found out: a function is called without a word");
                    return null;
                }
            return notice(language ?? request.LikelyLanguage ?? "en");
        }

        /// <summary>What is said in a clip of speech, as the loaded model writes it down.</summary>
        /// <param name="language">The language it is in (a code), or null: the model finds out.</param>
        internal async IAsyncEnumerable<string> WriteDownSpeechAsync(string clipPath, string language, int maxTokens,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrEmpty(clipPath);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            List<ChatMessage> asked = ToWriteDown(WriterOf(model), clipPath, language);
            using var session = new ChatSession();
            await foreach (ChatStreamUpdate update in ChatStreamWithMetricsAsync(session, asked, maxTokens, cancellationToken, SamplingConfig.Greedy).ConfigureAwait(false))
                if (!string.IsNullOrEmpty(update.Piece)) yield return update.Piece;
        }

        /// <summary>
        /// What is said in a clip of speech whose language is not known, as the loaded model writes it down: it is asked without a
        /// language and at the same time for each of those it may take for another's (<see cref="ISpeechTranscribingModel.LanguagesToName"/>).
        /// Of all that it wrote to its end the likeliest comes first, and nothing is in it twice.
        /// </summary>
        /// <param name="margin">Words that are this much less likely than others are written to their end too, for a caller that
        /// knows more than the clip tells.</param>
        internal async Task<IReadOnlyList<SpeechWriting>> HearSpeechAsync(string clipPath, double margin, int maxTokens, CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrEmpty(clipPath);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            ISpeechTranscribingModel writer = WriterOf(model);
            var contest = new SpeechWritingDriver.Contest(margin);
            var writings = new List<(List<ChatMessage> Prompt, ISequenceStepDriver Driver)>();
            foreach (string language in writer.LanguagesToName.Prepend(null))
                writings.Add((ToWriteDown(writer, clipPath, language), new SpeechWritingDriver(contest, model.Tokenizer.IsEos)));
            await AskAboutSpeechAsync(model, EngineOf(model), "heard", writings, maxTokens, cancellationToken).ConfigureAwait(false);

            List<SpeechWritingDriver> drivers = writings.ConvertAll(writing => (SpeechWritingDriver)writing.Driver);
            if (drivers.Exists(driver => driver.IsWhole)) drivers.RemoveAll(driver => !driver.IsWhole);
            return drivers.Select(driver => new SpeechWriting(model.Tokenizer.Decode(driver.Tokens).Trim(), driver.LogLikelihood))
                .OrderByDescending(writing => writing.LogLikelihood).DistinctBy(writing => writing.Words).ToList();
        }

        private static ISpeechTranscribingModel WriterOf(ModelBase model) => model is ISpeechTranscribingModel { WritesDownSpeech: true } writer ? writer
            : throw new NotSupportedException($"The loaded model ({model.Config.Architecture}) does not write down what it hears.");

        /// <summary>The conversation in which a model writes down a clip (null <paramref name="language"/>: whichever it is in).</summary>
        private static List<ChatMessage> ToWriteDown(ISpeechTranscribingModel writer, string clipPath, string language)
        {
            (string system, string text) = writer.TranscriptionPrompt(language);
            var asked = new List<ChatMessage>();
            if (!string.IsNullOrEmpty(system)) asked.Add(new ChatMessage { Role = "system", Content = system });
            asked.Add(Spoken(text, clipPath));
            return asked;
        }

        /// <summary>Hold a reply that must call a function (any, or the one the client names) to that, where the model's calls have a
        /// grammar.</summary>
        private static SamplingConfig WithToolChoice(SamplingConfig sampling, ModelBase model, RealtimeReplyRequest request)
        {
            const string named = "function:";
            SamplingConfig held = (sampling ?? SamplingConfig.Default).Clone();
            held.ParallelToolCalls = request.CallsInParallel;
            string choice = request.ToolChoice, name = choice != null && choice.StartsWith(named, StringComparison.Ordinal) ? choice[named.Length..] : null;
            if ((choice == "required" || name != null) && QwenXmlToolGrammar.AppliesTo(model.Config.Architecture, model.Config.ChatTemplate))
                held.Grammar = QwenXmlToolGrammar.Compile(request.Tools, name == null ? QwenXmlToolChoice.Required : QwenXmlToolChoice.Named, name, request.CallsInParallel)
                    .NewConstraint(model.Tokenizer, thinking: false);
            return held;
        }
    }
}
