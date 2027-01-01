// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Spoken replies whose text is generated as an ordinary text reply and spoken while it is written; the text is the speech's
// transcript, as an interleaved reply's is. Two cases: a language the model's own speech modes do not speak (LFM3-Omni's
// interleaved and audio modes speak English only; its TTS prompt speaks 18 languages), each sentence spoken by the TTS prompt
// as soon as it is complete, on the engine beside the text that is still being generated; and a model with a speech decoder
// beside it that reads the text as it comes (Sophon-Realtime's talker).

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Lora;

namespace TensorSharp.Server
{
    internal sealed partial class ChatGenerationPipeline
    {
        /// <summary>
        /// A conversation's spoken reply (<c>/api/chat</c> with <c>speech</c>, chat completions and Responses asking for
        /// audio). Its language is the request's, else the one the user's last message is written in
        /// (<see cref="ISpeechOutputModel.SpeechLanguageOf"/>); where the model speaks that language in the reply itself
        /// (<see cref="SpeechReplyPath.Direct"/>) it is one driven request (text slots and speech frames), else the reply is
        /// generated as text and spoken from it, sentence by sentence by the TTS prompt
        /// (<see cref="SpeechReplyPath.Synthesized"/>) or as it comes by a speech decoder (<see cref="SpeechReplyPath.Streamed"/>).
        /// </summary>
        internal IAsyncEnumerable<ChatStreamUpdate> SpokenReplyStreamAsync(ChatSession session, List<ChatMessage> history, int maxTokens,
            CancellationToken cancellationToken, SamplingConfig samplingConfig, bool enableThinking, SpeechReplyOptions speech,
            TextLoraAdapter lora)
        {
            ArgumentNullException.ThrowIfNull(speech);
            var speaker = _lifecycle.Model as ISpeechOutputModel;
            if (SpokenReplyRoute(speaker, speech, history, out string language) != SpeechReplyPath.Direct)
                return SpokenTextReplyAsync(ct => SpokenConversationReplyAsync(session, history, maxTokens, samplingConfig, enableThinking, speaker, speech, lora, ct),
                    speaker, speech, language, maxLeadSeconds: null, cancellationToken);
            return ChatStreamWithMetricsAsync(session, history, maxTokens, cancellationToken, samplingConfig, null, enableThinking,
                new ChatTurnContext { Speech = speech, Adapter = lora });
        }

        /// <summary>How a conversation's spoken reply is made, and in which language (null: the model's default): a model
        /// without speech output (refused later, as before), TTS (<see cref="SpeechReplyOptions.Synthesis"/>) and text replies
        /// speak directly.</summary>
        internal static SpeechReplyPath SpokenReplyRoute(ISpeechOutputModel speaker, SpeechReplyOptions speech,
            IReadOnlyList<ChatMessage> history, out string language)
        {
            language = null;
            if (speaker is not { HasSpeechOutput: true } || speech.Synthesis || speech.Mode == SpeechReplyMode.Text)
                return SpeechReplyPath.Direct;
            language = SpokenReplyLanguage(speaker, speech, history);
            return speaker.SpeechReplyPathFor(language);
        }

        /// <summary>The language a spoken reply speaks: the request's, else what the latest user message with text is written
        /// in (null: the model's default).</summary>
        internal static string SpokenReplyLanguage(ISpeechOutputModel speaker, SpeechReplyOptions speech, IReadOnlyList<ChatMessage> history)
        {
            if (!string.IsNullOrWhiteSpace(speech.Language)) return speech.Language.Trim();
            return speaker.SpeechLanguageOf(LastUserText(history), null);
        }

        /// <summary>The text of the latest user message that has any (a spoken question carries none), or null.</summary>
        internal static string LastUserText(IReadOnlyList<ChatMessage> history)
        {
            if (history == null) return null;
            for (int i = history.Count - 1; i >= 0; i--)
                if (history[i]?.Role == "user" && !string.IsNullOrWhiteSpace(history[i].Content))
                    return history[i].Content;
            return null;
        }

        /// <summary>The system prompt of a model made for spoken conversations (<see cref="ISpeechOutputModel.SpokenReplySystemPrompt"/>)
        /// for a conversation that has none of its own, or null. <paramref name="language"/> is the one named for the conversation, or
        /// null: what its last message is written in would change the prompt, and the model would read all of it anew.</summary>
        internal static string? SpokenSystemPrompt(List<ChatMessage> history, ISpeechOutputModel? speaker, string? language)
            => history == null || history.Exists(m => m?.Role is "system" or "developer") ? null : speaker?.SpokenReplySystemPrompt(language);

        /// <summary>The one of a live conversation, whose replies may be thought about while they are spoken.</summary>
        internal static string? LiveSystemPrompt(ISpeechOutputModel? speaker, string? language)
            => (speaker as ISpokenThoughtModel)?.SpokenThought?.SystemPrompt ?? speaker?.SpokenReplySystemPrompt(language);

        /// <summary>The conversation with that prompt, where there is one. The caller's list is not changed.</summary>
        internal static List<ChatMessage> WithSpokenSystemPrompt(List<ChatMessage> history, ISpeechOutputModel? speaker, string? language)
            => SpokenSystemPrompt(history, speaker, language) is { Length: > 0 } prompt ? WithSystemPrompt(history, prompt) : history;

        /// <summary>A conversation that has none, with a system prompt. The caller's list is not changed.</summary>
        internal static List<ChatMessage> WithSystemPrompt(List<ChatMessage> history, string prompt)
            => [new() { Role = "system", Content = prompt }, .. history];

        /// <summary>The text of a spoken reply (<see cref="AsSpokenConversation"/>).</summary>
        private async IAsyncEnumerable<ChatStreamUpdate> SpokenConversationReplyAsync(ChatSession session, List<ChatMessage> history, int maxTokens,
            SamplingConfig samplingConfig, bool enableThinking, ISpeechOutputModel speaker, SpeechReplyOptions speech, TextLoraAdapter lora,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            history = await WithLanguageNoteAsync(AsSpokenConversation(history, speaker, speech.Language), history, speaker, speech.Language,
                LanguageOfSpeechOverride ?? LanguageOfSpeechAsync, _logger, cancellationToken).ConfigureAwait(false);
            await foreach (ChatStreamUpdate update in ChatStreamWithMetricsAsync(session, history, maxTokens, cancellationToken, samplingConfig, null,
                enableThinking, new ChatTurnContext { Adapter = lora }).ConfigureAwait(false))
                yield return update;
        }

        /// <summary>A text reply, spoken as it is written (<see cref="ReplySpeaker.For"/>).</summary>
        private IAsyncEnumerable<ChatStreamUpdate> SpokenTextReplyAsync(Func<CancellationToken, IAsyncEnumerable<ChatStreamUpdate>> textReply,
            ISpeechOutputModel speaker, SpeechReplyOptions speech, string language, double? maxLeadSeconds, CancellationToken cancellationToken)
            => SpokenTextReplyAsync((_, ct) => textReply(ct), speaker, speech, language, maxLeadSeconds, isLive: false, onSpeech: null, cancellationToken);

        /// <param name="textReply">The text, by a writer that may look at what speaks it.</param>
        /// <param name="isLive">It is a live conversation's.</param>
        /// <param name="onSpeech">Told of each piece of the speech, as it is passed on.</param>
        private async IAsyncEnumerable<ChatStreamUpdate> SpokenTextReplyAsync(Func<ReplySpeaker, CancellationToken, IAsyncEnumerable<ChatStreamUpdate>> textReply,
            ISpeechOutputModel speaker, SpeechReplyOptions speech, string language, double? maxLeadSeconds, bool isLive, Action<ChatStreamUpdate> onSpeech,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            ReplySpeaker NewSpeaker(CancellationToken ct)
            {
                ReplySpeaker voice = null;
                return voice = ReplySpeaker.For(speaker, speech, language,
                    isLive ? (text, options, stop) => SpeechSynthesisStreamAsync(text, options, () => voice.RunsShort, stop) : SpeechSynthesisStreamAsync, ct, maxLeadSeconds);
            }

            // What a driven reply would refuse, refused before anything is generated (the protocols answer it with a 400).
            if (speech.Voice != null && !speaker.IsSpeechVoice(speech.Voice))
                throw new ArgumentException($"voice '{speech.Voice}' is not one of this model's voices ({string.Join(", ", speaker.SpeechVoices)}; " +
                    "case does not matter).");
            if (speech.Temperature is float t && (!(t >= 0f) || float.IsInfinity(t)))
                throw new ArgumentOutOfRangeException(nameof(speech), $"speech temperature {t}: it is 0 (argmax) or more.");
            var clock = Stopwatch.StartNew();
            var stats = new SynthesizedReplyStats();
            await foreach (ChatStreamUpdate update in SpeakTextReplyAsync(textReply, NewSpeaker, stats, onSpeech, cancellationToken).ConfigureAwait(false))
            {
                if (update.Done)
                {
                    _logger.LogInformation(LogEventIds.ChatCompleted,
                        "speech.reply from its text language={Language} pieces={Pieces} frames={Frames} audioSeconds={Seconds:F2} " +
                        "firstAudioMs={FirstAudioMs:F0} totalMs={TotalMs:F0} finish={Finish}",
                        language, stats.Pieces, stats.Frames.Count, stats.Samples / (double)Math.Max(1, stats.SampleRate),
                        stats.FirstAudioMs, clock.Elapsed.TotalMilliseconds, update.FinishReason);
                }
                yield return update;
            }
        }

        /// <summary>What a synthesized spoken reply spoke (filled as it runs).</summary>
        internal sealed class SynthesizedReplyStats
        {
            public int Pieces;
            public long Samples;
            public int SampleRate;
            public double FirstAudioMs = -1;
            public readonly List<int[]> Frames = new();
        }

        /// <summary>
        /// A text reply spoken as it is generated: <paramref name="textReply"/>'s updates pass through as they come; its text
        /// goes to the speaker <paramref name="newSpeaker"/> makes, whose audio updates are passed through between the text ones.
        /// The words before a function call are spoken at once, whatever comes after it.
        /// The terminal update is the text reply's, with the speech's frames (every piece's, in order) and sample rate and
        /// the whole request's time; it carries no <see cref="ChatStreamUpdate.SpokenTurn"/>: the reply is a text turn, which a
        /// later request renders (and reuses) as its text. An error of either side ends the stream with it (the text's
        /// first); a consumer that stops reading stops both.
        /// </summary>
        internal static IAsyncEnumerable<ChatStreamUpdate> SpeakTextReplyAsync(
            Func<CancellationToken, IAsyncEnumerable<ChatStreamUpdate>> textReply,
            Func<CancellationToken, ReplySpeaker> newSpeaker, SynthesizedReplyStats stats, CancellationToken cancellationToken)
            => SpeakTextReplyAsync((_, ct) => textReply(ct), newSpeaker, stats, onSpeech: null, cancellationToken);

        /// <param name="textReply">The text, by a writer that may look at what speaks it: when it is asked for its next update, that has been
        /// given the one before.</param>
        /// <param name="onSpeech">Told of each piece of the speech, as it is passed on.</param>
        internal static async IAsyncEnumerable<ChatStreamUpdate> SpeakTextReplyAsync(
            Func<ReplySpeaker, CancellationToken, IAsyncEnumerable<ChatStreamUpdate>> textReply,
            Func<CancellationToken, ReplySpeaker> newSpeaker, SynthesizedReplyStats stats, Action<ChatStreamUpdate> onSpeech,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            stats ??= new SynthesizedReplyStats();
            var clock = Stopwatch.StartNew();
            using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            CancellationToken token = linked.Token;
            var output = Channel.CreateUnbounded<ChatStreamUpdate>(new UnboundedChannelOptions { SingleReader = true });
            using ReplySpeaker speaker = newSpeaker(token);
            ChatStreamUpdate terminal = default;
            bool sawTerminal = false;

            Task text = Task.Run(async () =>
            {
                await foreach (ChatStreamUpdate update in textReply(speaker, token).WithCancellation(token).ConfigureAwait(false))
                {
                    if (update.Done)
                    {
                        terminal = update;
                        sawTerminal = true;
                        continue;
                    }
                    output.Writer.TryWrite(update);
                    speaker.Say(update.Piece);
                    if (update.ParsedToolCalls is { Count: > 0 }) speaker.Pause();
                }
                speaker.Complete();
            }, CancellationToken.None);

            Task speech = Task.Run(async () =>
            {
                await foreach (ChatStreamUpdate update in speaker.Audio.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
                {
                    output.Writer.TryWrite(update);
                    onSpeech?.Invoke(update);
                }
                await speaker.Completion.ConfigureAwait(false);
            }, CancellationToken.None);

            // Either side's failure stops the other; the stream ends when both have.
            _ = text.ContinueWith(t => { if (t.IsFaulted || t.IsCanceled) linked.Cancel(); }, TaskScheduler.Default);
            _ = speech.ContinueWith(t => { if (t.IsFaulted || t.IsCanceled) linked.Cancel(); }, TaskScheduler.Default);
            _ = Task.WhenAll(text, speech).ContinueWith(_ => output.Writer.TryComplete(), TaskScheduler.Default);

            bool finished = false;
            try
            {
                await foreach (ChatStreamUpdate update in output.Reader.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
                    yield return update;
                finished = true;
            }
            finally
            {
                if (!finished)
                {
                    // The consumer stopped reading: stop both requests and let them unwind.
                    linked.Cancel();
                    try { await Task.WhenAll(text, speech).ConfigureAwait(false); } catch { /* the consumer is gone */ }
                }
            }

            // The error that stopped the reply: the speech's when it failed by itself (the text was then cancelled for it),
            // else the text's (a refusal, a cancellation), else the speech's cancellation.
            if (speech.IsFaulted && speech.Exception?.InnerException is not OperationCanceledException)
                await speech.ConfigureAwait(false);
            await text.ConfigureAwait(false);
            await speech.ConfigureAwait(false);
            if (!sawTerminal)
                throw new InvalidOperationException("the text reply ended without its terminal update");
            stats.Pieces = speaker.Pieces;
            stats.Samples = speaker.Samples;
            stats.SampleRate = speaker.SampleRate;
            stats.FirstAudioMs = speaker.FirstAudioMs;
            stats.Frames.AddRange(speaker.Frames);
            yield return terminal with
            {
                TotalNs = (long)(clock.Elapsed.TotalSeconds * 1_000_000_000L),
                SpeechFrames = stats.Frames,
                AudioSampleRate = stats.SampleRate,
                SpokenTurn = null,
            };
        }
    }
}
