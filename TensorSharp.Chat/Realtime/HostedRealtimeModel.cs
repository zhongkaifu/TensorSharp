// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime.Logging;
using TensorSharp.Server.Hosting;

namespace TensorSharp.Server.Realtime
{
    /// <summary>The loaded model in one live conversation: a session of its own on the host's engine, whose requests are batched with
    /// every other one's.</summary>
    internal sealed class HostedRealtimeModel : IRealtimeModel
    {
        /// <summary>How much likelier (the natural logarithm) words in the language the user is known to speak count: about three times
        /// as likely, for a user seldom changes it. More would hide it when they do.</summary>
        private const double KnownLanguage = 1;

        private readonly ModelService _service;
        private readonly ServerHostingOptions _hosting;
        private readonly ILogger _logger;
        private readonly ModelBase _model;
        private readonly ISpeechOutputModel? _speaker;
        private readonly ISpeechOutputModel? _converser;   // it too where it cannot speak here: its prompts are for what it hears as well
        private readonly ISpokenTurnModel? _judge;
        private readonly ISpeechTranscribingModel? _writer;
        private readonly ChatSession _session = new();
        private readonly CancellationTokenSource _ending = new();

        // What was said in the user's clips, the language the model was told it is in (null: none), and what stops it writing.
        private readonly Dictionary<string, (string? Language, Task<string> Words, CancellationTokenSource Stop)> _said = new();

        // What stands beside the clips with which the user changed their language: it stays there, or the model would fall back into the one before.
        private readonly ConcurrentDictionary<string, string> _changes = new();

        public HostedRealtimeModel(ModelService service, ServerHostingOptions hosting, ILogger logger)
        {
            _service = service ?? throw new ArgumentNullException(nameof(service));
            _hosting = hosting ?? throw new ArgumentNullException(nameof(hosting));
            _logger = logger ?? throw new ArgumentNullException(nameof(logger));
            _model = service.Model ?? throw new InvalidOperationException("No model is loaded.");
            _converser = service.SpeechOutputModel;
            _speaker = service.HasSpeechOutput ? _converser : null;
            _judge = service.SpokenTurnModel;
            _writer = _model is ISpeechTranscribingModel { WritesDownSpeech: true } writer ? writer : null;
        }

        public string Name => _service.LoadedModelName;

        public IReadOnlyList<string> Voices => _speaker?.SpeechVoices ?? Array.Empty<string>();

        public int SpeechRate => _speaker?.SpeechSampleRate ?? 24000;

        public int Window => _service.ConversationTokens;

        public SpokenTurnPolicy? TurnPolicy => _judge?.SpokenTurnPolicy;

        public bool Transcribes => _writer != null;

        public bool Sees => _model.HasVisionEncoder();

        public bool HearsItsReplies => _judge?.HearsItsOwnReplies ?? false;

        public string InterruptedReplyMark => _judge?.InterruptedReplyMark ?? "…";

        /// <summary>The language the letters tell; Latin ones are taken for English.</summary>
        public string? LanguageOf(string? text)
            => string.IsNullOrWhiteSpace(text) ? null : _converser?.SpeechLanguageOf(text, null) ?? (text.Any(char.IsLetter) ? "en" : null);

        public Task<SpokenTurnState> JudgeTurnAsync(string clip, string? language, string? lastReply, RealtimeReplyRequest? within, CancellationToken cancellationToken)
        {
            RequireModel();
            return within != null ? _service.JudgeSpokenTurnAsync(_session, WithSpokenPrompt(within), clip, cancellationToken)
                : _service.JudgeSpokenTurnAsync(clip, language, lastReply, cancellationToken);
        }

        public bool ReadsAhead => (_model as ISpokenThoughtModel)?.SpokenThought != null;

        public Task ReadAheadAsync(RealtimeReplyRequest conversation, CancellationToken cancellationToken)
        {
            RequireModel();
            return _service.ReadAheadAsync(_session, conversation with { History = WithSpokenPrompt(conversation) }, cancellationToken);
        }

        public IAsyncEnumerable<ChatStreamUpdate> ReplyAsync(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            RequireModel();
            if (_writer is { LanguagesAnsweredFromWords.Count: > 0 }) return ReplyInItsLanguageAsync(request, cancellationToken);
            // A reply that goes on from its own words goes on in their language.
            bool mayChange = request.Language == null && ChatGenerationPipeline.SpokenSystemPrompt(request.History, _converser, language: null) is { Length: > 0 };
            if (mayChange && !_changes.IsEmpty) request = request with { History = request.History.ConvertAll(WithItsNote) };
            return mayChange && string.IsNullOrEmpty(request.Said) ? ReplyUnlessChangedAsync(request, stop => NotedAsync(request, stop), cancellationToken)
                : Reply(request, cancellationToken);
        }

        /// <summary>The words of a turn that was given a note, that with them, or null.</summary>
        private string? NoteOf(ChatMessage message)
            => message is { Role: "user", AudioPaths: [.., string clip] } && _changes.TryGetValue(clip, out string? words) ? words : null;

        private ChatMessage WithItsNote(ChatMessage message)
        {
            if (NoteOf(message) is not { } words) return message;
            ChatMessage noted = message.WithRole(message.Role);
            noted.Content = words;
            return noted;
        }

        private IAsyncEnumerable<ChatStreamUpdate> Reply(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            request = request with { History = WithSpokenPrompt(request) };
            return _service.LiveReplyStreamAsync(_session, request, _hosting.ResolveMaxTokens(request.MaxTokens),
                request.Sampling ?? _hosting.SamplingDefaultsFor(_model).Values.Clone(), cancellationToken);
        }

        /// <summary>The request with a note that the user has changed language, or null: they have not.</summary>
        private async Task<RealtimeReplyRequest?> NotedAsync(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            int turn = request.History.FindLastIndex(message => message.Role == "user");
            string? lastNote = request.History.Take(turn).Select(NoteOf).LastOrDefault(words => words != null);
            if (await ChatGenerationPipeline.LanguageNoteAsync(request.History, request.LastReply, lastNote, _converser!, _service.LanguageOfSpeechAsync, _logger,
                cancellationToken).ConfigureAwait(false) is not { } note) return null;
            List<ChatMessage> noted = ChatGenerationPipeline.WithNote(request.History, turn, note);
            _changes[noted[turn].AudioPaths[^1]] = noted[turn].Content;
            return request with { History = noted };
        }

        /// <summary>
        /// The reply to a request that may turn out to be another one once the user's turn has been looked into. It is begun at once, for that
        /// takes about as long as a reply takes to its first sound, and begun again if so, before any of it was given.
        /// </summary>
        /// <param name="change">Finds out the other request, or null: it is this one.</param>
        private async IAsyncEnumerable<ChatStreamUpdate> ReplyUnlessChangedAsync(RealtimeReplyRequest request,
            Func<CancellationToken, Task<RealtimeReplyRequest?>> change, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            RealtimeReplyRequest? changed = null;
            try
            {
                Task<RealtimeReplyRequest?> changing = change(stop.Token);
                bool given = false;
                await foreach (ChatStreamUpdate update in Reply(request, stop.Token).ConfigureAwait(false))
                {
                    // It goes on being written and spoken while its first words wait here.
                    if (!given && (changed = await changing.WaitAsync(cancellationToken).ConfigureAwait(false)) != null)
                    {
                        stop.Cancel();
                        break;
                    }
                    given = true;
                    yield return update;
                }
            }
            finally
            {
                stop.Cancel();
            }
            if (changed == null) yield break;
            await foreach (ChatStreamUpdate update in Reply(changed, cancellationToken).ConfigureAwait(false)) yield return update;
        }

        /// <summary>
        /// The reply of a model that answers some languages from their words rather than by ear: it is given what was said in those
        /// as it wrote it down. Which language the user has just spoken nothing tells before that; meanwhile the reply by ear is
        /// begun, and given if the language was one for it.
        /// </summary>
        private async IAsyncEnumerable<ChatStreamUpdate> ReplyInItsLanguageAsync(RealtimeReplyRequest request, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var history = new List<ChatMessage>(request.History);
            int asked = history.FindLastIndex(IsSpoken);
            for (int i = 0; i < asked; i++)
                if (IsSpoken(history[i]) && await ReadAsync(history[i], request).WaitAsync(cancellationToken).ConfigureAwait(false) is { } read) history[i] = read;
            request = request with { History = history };
            async Task<RealtimeReplyRequest?> ReadRequestAsync()
                => await ReadAsync(history[asked], request).ConfigureAwait(false) is { } words
                    ? request with { History = new List<ChatMessage>(history) { [asked] = words }, LikelyLanguage = LanguageOf(words.Content) } : null;
            IAsyncEnumerable<ChatStreamUpdate> reply = asked < 0 ? Reply(request, cancellationToken)
                : request.Language == null && !IsAnsweredFromWords(request.LikelyLanguage) ? ReplyUnlessChangedAsync(request, _ => ReadRequestAsync(), cancellationToken)
                : Reply(await ReadRequestAsync().WaitAsync(cancellationToken).ConfigureAwait(false) ?? request, cancellationToken);
            await foreach (ChatStreamUpdate update in reply.ConfigureAwait(false)) yield return update;
        }

        private static bool IsSpoken(ChatMessage message) => message.Role == "user" && message.AudioPaths is { Count: 1 };

        private bool IsAnsweredFromWords(string? language)
            => language != null && _writer!.LanguagesAnsweredFromWords.Contains(language.Split('-', '_')[0], StringComparer.OrdinalIgnoreCase);

        /// <summary>A message the user spoke, with what they said in words where the model is to read it, or null: it is to hear it.</summary>
        private async Task<ChatMessage?> ReadAsync(ChatMessage message, RealtimeReplyRequest request)
        {
            if (request.Language != null && !IsAnsweredFromWords(request.Language)) return null;
            string words;
            try
            {
                words = await WordsIn(message.AudioPaths[0], request.Language, request.LikelyLanguage).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not ModelUnloadedException)
            {
                if (IsWanted(message.AudioPaths[0])) _logger.LogWarning(ex, "realtime: what the user said could not be written down: the model hears it");
                return null;
            }
            if (words.Length == 0 || request.Language == null && !IsAnsweredFromWords(LanguageOf(words))) return null;
            _logger.LogDebug("realtime: the model reads what the user said: {Words}", LogContent.Of(words));
            ChatMessage read = message.WithRole(message.Role);
            read.AudioPaths = null;
            read.Content = string.IsNullOrEmpty(message.Content) ? words : message.Content + "\n" + words;
            return read;
        }

        /// <summary>What is said in a clip. It is written down once, whatever becomes of the reply it is wanted for, so that every
        /// later prompt has it the same.</summary>
        /// <param name="language">The language it is in, or null: the model finds out.</param>
        /// <param name="likely">The language the user is known to speak, or null.</param>
        private Task<string> WordsIn(string clip, string? language, string? likely)
        {
            lock (_said)
            {
                if (_said.TryGetValue(clip, out var known) && !known.Words.IsFaulted && !known.Words.IsCanceled) return known.Words;
                var stop = CancellationTokenSource.CreateLinkedTokenSource(_ending.Token);
                CancellationToken stopped = stop.Token;
                Task<string> words = Task.Run(async () =>
                {
                    if (language == null && _writer!.LanguagesToName.Count > 0) return await HearAsync(clip, likely, stopped).ConfigureAwait(false);
                    var text = new StringBuilder();
                    await foreach (string piece in WriteDown(clip, language, stopped).ConfigureAwait(false)) text.Append(piece);
                    return text.ToString().Trim();
                });
                _said[clip] = (language, words, stop);
                return words;
            }
        }

        /// <summary>Someone may still read what was said in the clip.</summary>
        private bool IsWanted(string clip)
        {
            lock (_said) return !_ending.IsCancellationRequested && _said.ContainsKey(clip);
        }

        public void Forget(string clip)
        {
            CancellationTokenSource? stop;
            lock (_said) stop = _said.Remove(clip, out var said) ? said.Stop : null;
            stop?.Cancel();
            _changes.TryRemove(clip, out _);
        }

        /// <summary>What is said in a clip whose language nothing tells for certain: the likeliest of all that the model makes of it.</summary>
        private async Task<string> HearAsync(string clip, string? likely, CancellationToken cancellationToken)
        {
            IReadOnlyList<SpeechWriting> heard = await _service.HearSpeechAsync(clip, KnownLanguage, MostTokens(clip), cancellationToken).ConfigureAwait(false);
            if (_logger.IsEnabled(LogLevel.Debug))
                _logger.LogDebug("realtime: the user may have said {Words}",
                    LogContent.Of(string.Join(" | ", heard.Select(words => $"{words.Words} ({words.LogLikelihood:F2})"))));
            return heard.MaxBy(words => words.LogLikelihood + (likely != null && SameLanguage(LanguageOf(words.Words), likely) ? KnownLanguage : 0)).Words;
        }

        private static bool SameLanguage(string? one, string another)
            => one != null && string.Equals(one.Split('-', '_')[0], another.Split('-', '_')[0], StringComparison.OrdinalIgnoreCase);

        /// <summary>No one speaks more than some tokens a second.</summary>
        private int MostTokens(string clip) => _hosting.ResolveMaxTokens(64 + (int)(16 * new FileInfo(clip).Length / (2.0 * SpeechDetector.SampleRate)));

        private IAsyncEnumerable<string> WriteDown(string clip, string? language, CancellationToken cancellationToken)
            => _service.WriteDownSpeechAsync(clip, language, MostTokens(clip), cancellationToken);

        public async IAsyncEnumerable<string> TranscribeAsync(string clip, RealtimeTranscription options, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            RequireModel();
            if (_writer == null) throw new NotSupportedException($"{Name} does not write down what it hears.");
            Task<string>? known;
            lock (_said) known = _said.TryGetValue(clip, out var said) && (options.Language == null || options.Language == said.Language) ? said.Words : null;
            if (known == null && options.Language == null && _writer.LanguagesToName.Count > 0) known = WordsIn(clip, null, null);
            if (known != null && await Settled(known.WaitAsync(cancellationToken)).ConfigureAwait(false) is { } words)
            {
                if (words.Length > 0) yield return words;
                yield break;
            }
            cancellationToken.ThrowIfCancellationRequested();
            await foreach (string piece in WriteDown(clip, options.Language, cancellationToken).ConfigureAwait(false)) yield return piece;

            static async Task<string?> Settled(Task<string> words)
            {
                try { return await words.ConfigureAwait(false); }
                catch (Exception) { return null; }
            }
        }

        public ValueTask DisposeAsync()
        {
            _ending.Cancel();
            _service.EndConversation(_session);
            return ValueTask.CompletedTask;
        }

        /// <summary>The conversation goes on with the model it began with, or not at all.</summary>
        private void RequireModel()
        {
            if (!ReferenceEquals(_service.Model, _model)) throw new ModelUnloadedException();
        }

        /// <summary>The conversation with the prompt the model speaks with: the client's, else the model's own, and how to use the
        /// client's functions.</summary>
        private List<ChatMessage> WithSpokenPrompt(RealtimeReplyRequest request)
        {
            if (_converser == null) return request.History;
            // Not the language the conversation seems to be in: the user may change it, and with another prompt the model would
            // have to read the whole conversation anew.
            string? language = request.Language;
            List<ChatMessage> history = ChatGenerationPipeline.WithSpokenSystemPrompt(request.History, _converser, language);
            if (request.Tools is not { Count: > 0 } || _converser!.SpokenReplyToolsPrompt(language) is not { Length: > 0 } functions) return history;
            var result = new List<ChatMessage>(history);
            int system = result.FindIndex(message => message.Role is "system" or "developer");
            if (system < 0)
            {
                result.Insert(0, new ChatMessage { Role = "system", Content = functions });
                return result;
            }
            ChatMessage with = result[system].WithRole(result[system].Role);
            with.Content = string.IsNullOrEmpty(with.Content) ? functions : with.Content + "\n\n" + functions;
            result[system] = with;
            return result;
        }
    }
}
