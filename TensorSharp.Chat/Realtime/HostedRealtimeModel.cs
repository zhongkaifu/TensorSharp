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
        private readonly IDisposable _conversation;

        // What was said in the user's clips.
        private readonly Dictionary<string, Writing> _said = new();

        // What stands beside the clips with which the user changed their language: it stays there, or the model would fall back into the one before.
        private readonly ConcurrentDictionary<string, string> _changes = new();

        // The languages of the user's clips, as far as anyone wanted to know them, and what stops the question.
        private readonly Dictionary<string, (Task<string?> Told, CancellationTokenSource Stop)> _languages = new();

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
            _conversation = service.BeginConversation();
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
            return within != null ? _service.JudgeSpokenTurnAsync(_session, WithSpokenPrompt(Noted(AsRead(within))), clip, cancellationToken)
                : _service.JudgeSpokenTurnAsync(clip, language, lastReply, cancellationToken);
        }

        public bool ReadsAhead => (_model as ISpokenThoughtModel)?.SpokenThought != null;

        public Task ReadAheadAsync(RealtimeReplyRequest conversation, CancellationToken cancellationToken) => ReadAheadAsync(conversation, null, cancellationToken);

        /// <param name="another">Another client's conversation, or null: both begin alike, and what they have in common is kept for the others that do.</param>
        internal Task ReadAheadAsync(RealtimeReplyRequest conversation, RealtimeReplyRequest? another, CancellationToken cancellationToken)
        {
            RequireModel();
            return _service.ReadAheadAsync(_session, AsPrompt(Noted(AsRead(conversation))), cancellationToken, another == null ? null : AsPrompt(AsRead(another)));
        }

        public IAsyncEnumerable<ChatStreamUpdate> ReplyAsync(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            RequireModel();
            request = AsRead(request);
            if (_writer is { LanguagesAnsweredFromWords.Count: > 0 }) return ReplyInItsLanguageAsync(request, cancellationToken);
            request = Noted(request with { LanguageOf = LanguageIn });
            // A reply that goes on from its own words goes on in their language.
            return MayChange(request) && string.IsNullOrEmpty(request.Said) ? ReplyInTheirLanguageAsync(request, cancellationToken) : Reply(request, cancellationToken);
        }

        /// <summary>The language the user has just spoken in decides that of the reply.</summary>
        private bool MayChange(RealtimeReplyRequest request) => request.Language == null
            && (request.FollowsUser || ChatGenerationPipeline.SpokenSystemPrompt(request.History, _converser, language: null) is { Length: > 0 });

        public bool NeedsLanguageAfter(RealtimeReplyRequest conversation)
        {
            conversation = InstructionsFirst(conversation);
            return _writer is not { LanguagesAnsweredFromWords.Count: > 0 } && MayChange(conversation)
                && ChatGenerationPipeline.NotesLanguage(_converser, instructed: conversation.History.Exists(Instructs));
        }

        public Task<string?> LanguageOfTurnAsync(string clip, CancellationToken cancellationToken) => _service.LanguageOfSpeechAsync(clip, cancellationToken);

        /// <summary>The language (a code) that is spoken in a clip, or null: nothing tells it. It is asked once, whoever wants it first: for the note beside the
        /// turn, and for what a reply says before the model has said anything. That one may do without it before the other does: the question ends with the
        /// clip.</summary>
        private Task<string?> LanguageIn(string clip, CancellationToken cancellationToken)
        {
            lock (_languages)
            {
                if (!_languages.TryGetValue(clip, out var asked) || asked.Told.IsFaulted || asked.Told.IsCanceled)
                {
                    var stop = CancellationTokenSource.CreateLinkedTokenSource(_ending.Token);
                    _languages[clip] = asked = (Task.Run(() => _service.LanguageOfSpeechAsync(clip, stop.Token), stop.Token), stop);
                }
                return asked.Told.WaitAsync(cancellationToken);
            }
        }

        /// <summary>
        /// The language of the turn that a request answers. How it began has been told while the user went on (<see cref="RealtimeReplyRequest.TurnLanguage"/>):
        /// if the model goes on in that anyway, nothing else is asked. If it does not, the whole turn has to tell: of 91 English turns the first 1.2 s of
        /// one were written down in Chinese, none as a whole.
        /// </summary>
        private async Task<string?> LanguageOfTurn(Task<string?>? begun, Func<string, string?> noteFor, string clip, CancellationToken cancellationToken)
        {
            string? first = null;
            if (begun != null)
            {
                await ((Task)begun.WaitAsync(cancellationToken)).ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
                if (begun.IsCompletedSuccessfully && (first = begun.Result) != null && noteFor(first) == null) return first;
            }
            return await LanguageIn(clip, cancellationToken).ConfigureAwait(false) ?? first;
        }

        /// <summary>The words of a turn that was given a note, that with them, or null.</summary>
        private string? NoteOf(ChatMessage message)
            => message is { Role: "user", AudioPaths: [.., string clip] } && _changes.TryGetValue(clip, out string? words) ? words : null;

        /// <summary>The conversation with the notes that stand beside its turns, for whatever goes on from it: a prompt without them parts from the
        /// replies' at the first one, and all that follows it would be read once more.</summary>
        private RealtimeReplyRequest Noted(RealtimeReplyRequest conversation)
            => _changes.IsEmpty || !MayChange(conversation) ? conversation : conversation with { History = conversation.History.ConvertAll(WithItsNote) };

        private ChatMessage WithItsNote(ChatMessage message)
        {
            if (NoteOf(message) is not { } words) return message;
            ChatMessage noted = message.WithRole(message.Role);
            noted.Content = words;
            return noted;
        }

        private IAsyncEnumerable<ChatStreamUpdate> Reply(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            return _service.LiveReplyStreamAsync(_session, AsPrompt(request), _hosting.ResolveMaxTokens(request.MaxTokens),
                request.Sampling ?? _hosting.SamplingDefaultsFor(_model).Values.Clone(), cancellationToken);
        }

        private static bool Instructs(ChatMessage message) => message.Role is "system" or "developer";

        /// <summary>The conversation as the model reads it: its instructions first, and its own replies as it wrote them (<see cref="SpokenThoughtPolicy.Remembered"/>).</summary>
        private RealtimeReplyRequest AsRead(RealtimeReplyRequest request)
            => InstructionsFirst((_model as ISpokenThoughtModel)?.SpokenThought?.Remembered is { } remembered ? request with { History = Remembered(request.History, remembered) } : request);

        internal static List<ChatMessage> Remembered(List<ChatMessage> history, Func<string, string> remembered) => history.ConvertAll(message =>
        {
            if (message.Role != "assistant" || message.Content is not { Length: > 0 } said || remembered(said) is var kept && kept == said) return message;
            ChatMessage read = message.WithRole(message.Role);
            read.Content = kept;
            return read;
        });

        /// <summary>The conversation with all that the client tells the model itself at its beginning (<see cref="RealtimeReplyRequest.Added"/>): that is where chat
        /// templates have it. Those of Qwen refuse a system message between two turns, and what it says is lost.</summary>
        private static RealtimeReplyRequest InstructionsFirst(RealtimeReplyRequest request)
        {
            ChatMessage[] later = request.History.Skip(1).Where(Instructs).ToArray();
            return later.Length == 0 ? request : request with
            {
                History = request.History.Where((message, i) => i == 0 || !Instructs(message)).ToList(),
                Added = string.Join("\n\n", later.Select(message => message.Content)),
            };
        }

        private static string Joined(params string?[] texts) => string.Join("\n\n", texts.Where(text => !string.IsNullOrWhiteSpace(text)));

        /// <summary>The conversation under the prompt the model speaks with, and what its thoughts read: what the client has told it, and the words beside the user's
        /// speech.</summary>
        private RealtimeReplyRequest AsPrompt(RealtimeReplyRequest request)
            => request with
            {
                History = WithSpokenPrompt(request),
                ReasoningInstructions = Joined(request.ReasoningInstructions ?? request.History.Find(Instructs)?.Content, request.Added),
                WordsOf = _writer != null ? clip => WordsIn(clip, request.Language, request.LikelyLanguage) : null,
            };

        /// <summary>
        /// The reply to a turn that may be in another language than the conversation so far: then a note beside it says so
        /// (<see cref="ChatGenerationPipeline.LanguageNoteAsync"/>). It is begun as the turn began (<see cref="RealtimeReplyRequest.TurnLanguage"/>), before
        /// that is known of the whole. One that was begun without a note and has begun in the user's language anyway is given as it is: a short first turn
        /// is told only after its reply was written.
        /// </summary>
        private IAsyncEnumerable<ChatStreamUpdate> ReplyInTheirLanguageAsync(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            int turn = request.History.FindLastIndex(message => message.Role == "user");
            string? lastNote = request.History.Take(Math.Max(turn, 0)).Select(NoteOf).LastOrDefault(words => words != null);
            if (ChatGenerationPipeline.NoteForTurn(request.History, request.LastReply, lastNote, _converser!) is not { } noteFor) return Reply(request, cancellationToken);
            string? begun = request.TurnLanguage is { IsCompletedSuccessfully: true, Result: { } first } ? noteFor(first) : null, spoken = null;
            request = request with { LanguageOf = async (clip, stop) => spoken = await LanguageOfTurn(request.TurnLanguage, noteFor, clip, stop).ConfigureAwait(false) };
            RealtimeReplyRequest With(string? note) => note == null ? request : request with { History = ChatGenerationPipeline.WithNote(request.History, turn, note) };
            return ReplyUnlessChangedAsync(With(begun), async stop =>
            {
                string? note = await ChatGenerationPipeline.LanguageNoteAsync(request.History, request.LastReply, lastNote, _converser!, request.LanguageOf, _logger, stop)
                    .ConfigureAwait(false);
                return note == begun ? null : With(note);
            }, begun != null ? null : (words, whole) => SpokenLanguage.OfOpening(words, whole) is (var language, true) ? language == spoken : null,
            // (With the turn whose reply is given: what goes on from it reads the same.)
            given => { if (given.History[turn].Content != request.History[turn].Content) _changes[given.History[turn].AudioPaths[^1]] = given.History[turn].Content; },
            cancellationToken);
        }

        /// <summary>
        /// The reply to a request that may turn out to be another one once the user's turn has been looked into. It is begun at once, for that
        /// takes about as long as a reply takes to its first sound, and begun again if so, before any of it was given.
        /// </summary>
        /// <param name="change">Finds out the other request, or null: it is this one.</param>
        /// <param name="fits">Whether a reply that begins with some words is as the other request would have it, or null: they do not tell yet (nor will,
        /// where they are said to be all of them). Null: none is.</param>
        /// <param name="gives">Told of the request whose reply is given, before any of it is.</param>
        private async IAsyncEnumerable<ChatStreamUpdate> ReplyUnlessChangedAsync(RealtimeReplyRequest request,
            Func<CancellationToken, Task<RealtimeReplyRequest?>> change, Func<string, bool, bool?>? fits, Action<RealtimeReplyRequest>? gives,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            RealtimeReplyRequest? changed = null;
            try
            {
                Task<RealtimeReplyRequest?> changing = change(stop.Token);
                var held = new List<ChatStreamUpdate>();
                var words = new StringBuilder();
                bool given = false;
                await foreach (ChatStreamUpdate update in Reply(request, stop.Token).ConfigureAwait(false))
                {
                    if (!given)
                    {
                        // It goes on being written and spoken while its first words wait here.
                        held.Add(update);
                        if ((changed = await changing.WaitAsync(cancellationToken).ConfigureAwait(false)) != null)
                        {
                            bool? right = fits == null ? false : fits(words.Append(update.Piece).ToString(), false);
                            if (right == null && !update.Done && update.Audio == null) continue;
                            if ((right ?? fits!(words.ToString(), true)) != true)
                            {
                                stop.Cancel();
                                break;
                            }
                            changed = null;
                        }
                        given = true;
                        gives?.Invoke(request);
                        foreach (ChatStreamUpdate first in held) yield return first;
                        continue;
                    }
                    yield return update;
                }
            }
            finally
            {
                stop.Cancel();
            }
            if (changed == null) yield break;
            gives?.Invoke(changed);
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
                : request.Language == null && !IsAnsweredFromWords(request.LikelyLanguage)
                    ? ReplyUnlessChangedAsync(request, _ => ReadRequestAsync(), fits: null, gives: null, cancellationToken)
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

        /// <summary>What is said in a clip.</summary>
        /// <param name="language">The language it is in, or null: the model finds out.</param>
        /// <param name="likely">The language the user is known to speak, or null.</param>
        private Task<string> WordsIn(string clip, string? language, string? likely) => WritingOf(clip, language, likely).Words;

        /// <summary>What is said in a clip, which is written down once, whoever wants it first and whatever becomes of the reply it is wanted for: every
        /// later prompt has it the same.</summary>
        private Writing WritingOf(string clip, string? language, string? likely)
        {
            lock (_said)
            {
                if (_said.TryGetValue(clip, out Writing? known) && !known.Words.IsFaulted && !known.Words.IsCanceled) return known;
                return _said[clip] = new Writing(language, _ending.Token, stopped => language == null && _writer!.LanguagesToName.Count > 0
                    ? LikeliestAsync(clip, likely, stopped) : WriteDown(clip, language, stopped));
            }
        }

        private async IAsyncEnumerable<string> LikeliestAsync(string clip, string? likely, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            yield return await HearAsync(clip, likely, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>What is said in a clip, as it is being written down.</summary>
        private sealed class Writing
        {
            private readonly StringBuilder _text = new();
            private readonly CancellationTokenSource _stop;
            private TaskCompletionSource _more = new(TaskCreationOptions.RunContinuationsAsynchronously);

            public Writing(string? language, CancellationToken ending, Func<CancellationToken, IAsyncEnumerable<string>> write)
            {
                Language = language;
                _stop = CancellationTokenSource.CreateLinkedTokenSource(ending);
                CancellationToken stopped = _stop.Token;
                Words = Task.Run(async () =>
                {
                    await foreach (string piece in write(stopped).ConfigureAwait(false)) Add(piece);
                    lock (_text) return _text.ToString().Trim();
                });
            }

            /// <summary>The language the model was told it is in, or null.</summary>
            public string? Language { get; }

            /// <summary>All of it.</summary>
            public Task<string> Words { get; }

            public void Stop() => _stop.Cancel();

            private void Add(string piece)
            {
                TaskCompletionSource more;
                lock (_text)
                {
                    _text.Append(piece);
                    (more, _more) = (_more, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
                }
                more.SetResult();
            }

            /// <summary>It as it comes, from its beginning.</summary>
            public async IAsyncEnumerable<string> ReadAsync([EnumeratorCancellation] CancellationToken cancellationToken)
            {
                for (int read = 0; ;)
                {
                    bool whole = Words.IsCompleted;     // (before the look at what there is)
                    string piece;
                    Task more;
                    lock (_text) (piece, more) = (_text.ToString(read, _text.Length - read), _more.Task);
                    read += piece.Length;
                    if (piece.Length > 0) yield return piece;
                    else if (!whole) await Task.WhenAny(more, Words).WaitAsync(cancellationToken).ConfigureAwait(false);
                    else
                    {
                        await Words.ConfigureAwait(false);
                        yield break;
                    }
                }
            }
        }

        /// <summary>Someone may still read what was said in the clip.</summary>
        private bool IsWanted(string clip)
        {
            lock (_said) return !_ending.IsCancellationRequested && _said.ContainsKey(clip);
        }

        public void Forget(string clip)
        {
            Writing? writing;
            lock (_said) _said.Remove(clip, out writing);
            writing?.Stop();
            _changes.TryRemove(clip, out _);
            lock (_languages)
                if (_languages.Remove(clip, out var asked)) asked.Stop.Cancel();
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
            Writing writing = WritingOf(clip, options.Language, likely: null);
            // (Another language named makes another question, where the model asks for it.)
            IAsyncEnumerable<string> words = options.Language == null || options.Language == writing.Language
                || _writer.TranscriptionPrompt(options.Language) == _writer.TranscriptionPrompt(writing.Language) ? writing.ReadAsync(cancellationToken)
                : WriteDown(clip, options.Language, cancellationToken);
            await foreach (string piece in words.ConfigureAwait(false)) yield return piece;
        }

        public ValueTask DisposeAsync()
        {
            _ending.Cancel();
            _conversation.Dispose();
            _service.EndConversation(_session);
            return ValueTask.CompletedTask;
        }

        /// <summary>The conversation goes on with the model it began with, or not at all.</summary>
        private void RequireModel()
        {
            if (!ReferenceEquals(_service.Model, _model)) throw new ModelUnloadedException();
        }

        /// <summary>The conversation with the prompt the model speaks with: the client's, else the model's own, how to use the client's functions, and what that
        /// has told it since.</summary>
        private List<ChatMessage> WithSpokenPrompt(RealtimeReplyRequest request)
        {
            // Not the language the conversation seems to be in: the user may change it, and with another prompt the model would
            // have to read the whole conversation anew.
            string? language = request.Language;
            List<ChatMessage> history = ChatGenerationPipeline.SpokenSystemPrompt(request.History, _converser, language) is not { Length: > 0 } ? request.History
                : ChatGenerationPipeline.WithSystemPrompt(request.History, ChatGenerationPipeline.LiveSystemPrompt(_converser, language)!);
            string more = Joined(request.Tools is { Count: > 0 } ? _converser?.SpokenReplyToolsPrompt(language) : null, request.Added);
            if (more.Length == 0) return history;
            var result = new List<ChatMessage>(history);
            int system = result.FindIndex(Instructs);
            if (system < 0)
            {
                result.Insert(0, new ChatMessage { Role = "system", Content = more });
                return result;
            }
            ChatMessage with = result[system].WithRole(result[system].Role);
            with.Content = string.IsNullOrEmpty(with.Content) ? more : with.Content + "\n\n" + more;
            result[system] = with;
            return result;
        }
    }
}
