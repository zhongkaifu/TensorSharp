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
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Channels;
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
        /// <summary>What a live conversation asks of the model goes before all other requests (<see cref="SequenceState.Priority"/>), of its own first what the
        /// user waits for and then what is read ahead, or written down while they still speak. While a reply's voice has next to nothing left to say, all else waits for its next words
        /// (<see cref="SequenceState.IsWaitedFor"/>); without a voice of its own, for its first ones, about a clause (<see cref="SequenceState.UrgentTokens"/>).</summary>
        private const int LivePriority = 2, AheadPriority = 1, FirstWordsTokens = 24;

        /// <summary>A reply that may call functions, in its own words and calls.</summary>
        /// <param name="speaker">What speaks the reply. Null: nothing does.</param>
        /// <param name="pause">Has that say its words to their end.</param>
        /// <param name="said">What it goes on from, after what the request says that it has said, or null.</param>
        private delegate IAsyncEnumerable<ChatStreamUpdate> CallingReply(ReplySpeaker speaker, Action pause, string said, CancellationToken cancellationToken);

        /// <summary>
        /// A reply in a live conversation (<see cref="RealtimeSession"/>): its text with the client's functions told apart
        /// from it, and its speech where it is spoken. The model speaks it itself where it can (<see cref="SpeechReplyPath.Direct"/>);
        /// a reply that may call functions, one that goes on from words it has said, and one in a language that the model's own
        /// speech does not speak are text that is spoken as it is written. A model that thinks while it speaks does so for each reply, but for one
        /// that may call functions only once it says that it wants to (<see cref="SpokenThoughtPolicy.ThinkFunction"/>): most of those are a
        /// call, or what one brought.
        /// </summary>
        internal IAsyncEnumerable<ChatStreamUpdate> LiveReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens,
            SamplingConfig sampling, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(request);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            bool calls = request.Tools is { Count: > 0 };
            SpokenThoughtPolicy policy = (model as ISpokenThoughtModel)?.SpokenThought, thought = calls ? null : policy;
            if (calls) sampling = WithToolChoice(policy != null ? request.Sampling ?? SamplingConfig.Greedy : sampling, model, request);
            List<ToolFunction> functions = calls ? FunctionsOf(request.Tools, policy) : request.Tools;
            bool mayThink = calls && functions.Count > request.Tools.Count;
            IAsyncEnumerable<ChatStreamUpdate> Words(ReplySpeaker speaker, Action pause, string said, CancellationToken ct)
                => !calls || said != null || policy?.OnlyAnnounces == null || request.History is not [.., { Role: "user" }] ? Written(speaker, pause, said, ct)
                    : InFullAsync(Written(speaker, pause, null, ct), words => OnlyAnnouncesAsync(model, session, request, policy, request.Said + words, ct),
                        words => Written(speaker, pause, words, ct, mustGoOn: true), pause, ct);
            IAsyncEnumerable<ChatStreamUpdate> Written(ReplySpeaker speaker, Action pause, string said, CancellationToken ct, bool mustGoOn = false)
            {
                RealtimeReplyRequest asked = said == null ? request : request with { Said = request.Said + said };
                IAsyncEnumerable<ChatStreamUpdate> reply = ChatStreamWithMetricsAsync(session, request.History, maxTokens, ct, sampling, functions,
                    enableThinking: false, new ChatTurnContext
                    {
                        ReplyPrefix = asked.Said, MustGoOn = mustGoOn, IsLive = true, UrgentTokens = speaker == null ? FirstWordsTokens : 0,
                        IsWaitedFor = speaker == null ? null : () => speaker.RunsShort,
                    });
                string architecture = model.Config.Architecture;
                return calls || OutputParserFactory.IsAlwaysRequired(architecture, model.Config.ChatTemplate, sampling)
                    ? TellCallsApartAsync(reply, architecture, functions, ct, pause,
                        pause == null || policy?.CallNotice == null ? null
                            : stop => CallNoticeAsync(asked, policy.CallNotice, request.LanguageOf ?? LanguageOfSpeechOverride ?? LanguageOfSpeechAsync, _logger, stop),
                        mayThink ? policy.ThinkFunction.Name : null) : reply;
            }
            IAsyncEnumerable<ChatStreamUpdate> Text(ReplySpeaker decoder, CancellationToken ct) => Words(decoder, decoder == null ? null : decoder.Pause, null, ct);
            if (!request.Speaks)
            {
                IAsyncEnumerable<ChatStreamUpdate> ThinkThrough(string said) => ThoughtThroughReplyStreamAsync(session, request, said, maxTokens, model, policy,
                    mayThink ? Words : null, cancellationToken);
                if (thought == null && !mayThink) return Text(null, cancellationToken);
                return ConcludedInItsLanguageAsync(thought != null ? ThinkThrough(null)
                        : UntilItThinksAsync(Words(null, null, null, cancellationToken), policy, request, ThinkThrough, cancellationToken, judge: JudgeOf(model, session, request, policy)),
                    policy, request.Said, text => LanguageOfReply(request, model as ISpeechOutputModel, text), ct => LikelyLanguageAsync(request, ct), cancellationToken);
            }

            if (model is not ISpeechOutputModel { HasSpeechOutput: true } speaker)
                throw new NotSupportedException((model as ISpeechOutputModel)?.SpeechOutputUnavailableReason
                    ?? $"The loaded model ({model.Config.Architecture}) has no speech output.");
            var speech = new SpeechReplyOptions
            {
                Voice = request.Voice, Language = request.Language, LikelyLanguage = request.LikelyLanguage, Seed = request.SpeechSeed,
                Temperature = request.SpeechTemperature,
            };
            if (thought != null || mayThink)
                return ThoughtfulReplyStreamAsync(session, request, maxTokens, model, policy, speaker, speech, mayThink ? Words : null, cancellationToken);
            IAsyncEnumerable<ChatStreamUpdate> Spoken(string language, CancellationToken ct) => SpokenTextReplyAsync(Text, speaker, speech,
                // A speech decoder reads the language from the words, which know it better than a guess.
                speaker.SpeechReplyPathFor(language) == SpeechReplyPath.Streamed ? request.Language : language,
                ReplySpeaker.DefaultMaxLeadSeconds, isLive: true, onSpeech: null, ct);
            string likely = request.Language ?? request.LikelyLanguage;
            if (calls || !string.IsNullOrEmpty(request.Said) || speaker.SpeechReplyPathFor(likely) != SpeechReplyPath.Direct)
                return Spoken(likely, cancellationToken);
            IAsyncEnumerable<ChatStreamUpdate> own = ChatStreamWithMetricsAsync(session, request.History, maxTokens, cancellationToken, sampling, null,
                enableThinking: false, new ChatTurnContext { Speech = speech, IsLive = true, UrgentTokens = FirstWordsTokens });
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

        /// <summary>A reply that may call functions, and gives what it announces: where it ends without a call and its words were no more than that it is going to tell, explain or
        /// do something, it goes on from there, once. (A model that is told to say a sentence ahead of a call does so ahead of a story too, and some of these end there.)</summary>
        /// <param name="onlyAnnounces">Whether its words are no more than that.</param>
        /// <param name="goOn">What follows them.</param>
        /// <param name="pause">Has what speaks the reply say its words to their end: nobody knows yet whether more will follow.</param>
        internal static async IAsyncEnumerable<ChatStreamUpdate> InFullAsync(IAsyncEnumerable<ChatStreamUpdate> reply, Func<string, Task<bool>> onlyAnnounces,
            Func<string, IAsyncEnumerable<ChatStreamUpdate>> goOn, Action pause, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var words = new StringBuilder();
            bool called = false;
            ChatStreamUpdate? end = null;
            await foreach (ChatStreamUpdate update in reply.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                called |= update.ToolProgressPhase != null || update.ParsedToolCalls is { Count: > 0 };
                words.Append(update.Piece);
                if (update.Done && !called && update.FinishReason == "eos") end = update;
                else yield return update;
            }
            if (end is not { } ended) yield break;
            yield return ChatStreamUpdate.Text("") with { EndsWords = true };
            pause?.Invoke();
            string said = words.ToString();
            if (!await onlyAnnounces(said).ConfigureAwait(false))
            {
                yield return ended;
                yield break;
            }
            await foreach (ChatStreamUpdate update in goOn(said).WithCancellation(cancellationToken).ConfigureAwait(false))
                yield return update.Done ? update with { EvalTokens = update.EvalTokens + ended.EvalTokens } : update;
        }

        /// <summary>The functions a live reply is written with: the client's, and the one with which the model begins to think.</summary>
        internal static List<ToolFunction> FunctionsOf(List<ToolFunction> tools, SpokenThoughtPolicy policy)
            => policy?.ThinkFunction is not { } think || tools.Exists(tool => tool.Name == think.Name) ? tools : [.. tools, think];

        /// <summary>
        /// A reply that may call functions, up to where the model calls <see cref="SpokenThoughtPolicy.ThinkFunction"/>; from there on what
        /// <paramref name="thinking"/> makes of the words said so far. After another call it has nothing to think about yet: the answer to that comes first.
        /// An answer to the user that ought to have been thought about is so too (<see cref="UnthoughtAnswer"/>).
        /// </summary>
        /// <param name="pause">Has what speaks the reply say its words to their end: called where those that follow wait.</param>
        /// <param name="judge">Finds out how sure its model is that what the user wants has to be worked out: asked where the reply goes on, or states a number, and does not show it. An
        /// answer that has not is given as it comes, however long it is. Null: each that gives cause to is thought about.</param>
        /// <param name="hold">Has what speaks the reply know that the words wait for that.</param>
        internal static async IAsyncEnumerable<ChatStreamUpdate> UntilItThinksAsync(IAsyncEnumerable<ChatStreamUpdate> reply, SpokenThoughtPolicy policy,
            RealtimeReplyRequest request, Func<string, IAsyncEnumerable<ChatStreamUpdate>> thinking, [EnumeratorCancellation] CancellationToken cancellationToken,
            Action pause = null, Func<CancellationToken, Task<double>> judge = null, Action hold = null)
        {
            string think = policy.ThinkFunction.Name;
            var said = new StringBuilder();
            var answer = new UnthoughtAnswer(policy, request, asks: judge != null);
            bool called = false, thinks = answer.NeedsThought;
            int toItsEnd = 0;       // so much of what it has said is said to its end
            Task<double> judged = null;
            using var over = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            try
            {
                if (thinks && judge != null)
                {
                    answer.Judge(await judge(cancellationToken).ConfigureAwait(false));
                    thinks = answer.NeedsThought;
                }
                if (!thinks)
                    await foreach (ChatStreamUpdate update in reply.WithCancellation(cancellationToken).ConfigureAwait(false))
                    {
                        // The words before a call are none that answer: they wait no longer. But what is concluded before the thought is a guess, if there is no more
                        // than that: it waits until the function has its name.
                        if (update.ToolProgressPhase != null)
                        {
                            called |= update.ToolProgressName != null;
                            if (called || !answer.IsConclusion)
                                foreach (ChatStreamUpdate next in answer.Release())
                                {
                                    said.Append(next.Piece);
                                    yield return next;
                                }
                            continue;
                        }
                        ChatStreamUpdate told = update;
                        if (update.ParsedToolCalls is { Count: > 0 } made)
                        {
                            int at = made.TakeWhile(call => call.Name != think).Count();
                            if (at < made.Count)
                            {
                                thinks = at == 0 && !called;
                                told = update with { ParsedToolCalls = made.Where(call => call.Name != think).ToList() };
                            }
                            called = true;
                        }
                        if (thinks && answer.IsConclusion) break;
                        foreach (ChatStreamUpdate next in called ? answer.Release() : answer.Add(told))
                        {
                            if (!next.Done) said.Append(next.Piece);
                            yield return next;
                        }
                        // (Speech is made of a word once the next one is known: without that it would stand still in the middle of the last one.)
                        void ToItsEnd()
                        {
                            pause?.Invoke();
                            toItsEnd = said.Length;
                        }
                        if (!called && answer.EndsItsFirstSentence) ToItsEnd();
                        if (!called && judge != null && answer.IsUnclear)
                        {
                            // (The words that follow are being written meanwhile.)
                            if (judged == null)
                            {
                                // (Before the model is asked: that may take longer than the voice has left to say.)
                                hold?.Invoke();
                                judged = judge(over.Token);
                            }
                            if (answer.NeedsThought || judged.IsCompleted)
                            {
                                foreach (ChatStreamUpdate next in answer.Judge(await judged.ConfigureAwait(false)))
                                {
                                    if (!next.Done) said.Append(next.Piece);
                                    yield return next;
                                }
                                if (answer.EndsItsFirstSentence) ToItsEnd();
                            }
                        }
                        if (thinks |= answer.NeedsThought) break;
                        if (called) yield return told;
                    }
            }
            finally
            {
                over.Cancel();
                if (judged != null) await judged.ConfigureAwait(false);
            }
            if (!thinks) yield break;
            // (Words that are no sentence, too: "I'll work that out".)
            if (said.Length > toItsEnd) pause?.Invoke();
            await foreach (ChatStreamUpdate update in thinking(said.ToString()).WithCancellation(cancellationToken).ConfigureAwait(false)) yield return update;
        }

        /// <summary>
        /// The words of an answer to the user that its model has not asked to think about, as they are given: those that may show that it ought to have
        /// been wait until that is known. It states the result of a sum (<see cref="SpokenThoughtPolicy.WorksOut"/>); it says that it works the answer out
        /// (<see cref="SpokenThoughtPolicy.SaysItThinks"/>), or gives it (<see cref="SpokenThoughtPolicy.Answers"/>); it answers a long question at once
        /// (<see cref="SpokenThoughtPolicy.LongTurnSeconds"/>), or a short one with a number (<see cref="SpokenThoughtPolicy.StatesNumber"/>); or it explains something
        /// (<see cref="SpokenThoughtPolicy.UnthoughtSeconds"/>): that is thought about from its first sentence on. The last three are no more than a cause to ask
        /// (<see cref="IsUnclear"/>), and the number is none where nobody can be asked.
        /// </summary>
        private sealed class UnthoughtAnswer
        {
            private readonly SpokenThoughtPolicy _policy;
            private readonly List<ChatStreamUpdate> _held = new();
            private readonly StringBuilder _first, _more = new();
            private readonly bool _begins, _isLong;
            private bool _answers, _mindsNumbers, _firstIsOver, _mayGoOn, _goesOn, _isOver, _concludes, _saysItThinks, _shows;
            private int _given;

            /// <param name="asks">Its model is asked where it is unclear.</param>
            public UnthoughtAnswer(SpokenThoughtPolicy policy, RealtimeReplyRequest request, bool asks)
            {
                _policy = policy;
                string before = request.Said ?? "";
                _first = new StringBuilder(before);
                _given = before.Length;
                _answers = policy.UnthoughtSeconds > 0 && request.History is [.., { Role: "user" }];
                if (!_answers) return;
                // (One that goes on has been given so far, and may have explained something already.)
                NeedsThought = policy.SecondsOf(before) > policy.UnthoughtSeconds;
                _firstIsOver = policy.EndsPassage(before);
                _saysItThinks = SaysItThinks(before) == before.Length && before.Length > 0;
                _begins = before.Length == 0;
                // (Beside a spoken turn stands at most a note on its language.)
                double asked = request.TurnSeconds > 0 || request.History[^1].AudioPaths is { Count: > 0 } ? request.TurnSeconds : policy.SecondsOf(request.History[^1].Content ?? "");
                _isLong = _begins && policy.LongTurnSeconds > 0 && asked >= policy.LongTurnSeconds;
                _mindsNumbers = _begins && !_isLong && asks && policy.StatesNumber != null;
            }

            /// <summary>It is to be thought about before anything more of it is given.</summary>
            public bool NeedsThought { get; private set; }

            /// <summary>Some of it waits, or is to be thought about, though nothing in it shows that it works anything out: only that it goes on after its first sentence, or has
            /// answered a long question at once, or any with a number.</summary>
            public bool IsUnclear => _answers && !_shows && !_saysItThinks && (NeedsThought || _concludes || _goesOn);

            /// <summary>Its model was asked whether there is anything to work out in what the user wants. Returns what waits no longer.</summary>
            /// <param name="workedOut">How sure it is that there is.</param>
            public IReadOnlyList<ChatStreamUpdate> Judge(double workedOut)
            {
                EndsItsFirstSentence = false;
                if (workedOut < _policy.Judgement.Least)
                {
                    // It is given as it comes.
                    _answers = _concludes = NeedsThought = false;
                    return Release();
                }
                if (_mindsNumbers && _concludes && workedOut < _policy.LeastForNumber)
                {
                    // (What comes after its first sentence may still explain something.)
                    _mindsNumbers = _concludes = NeedsThought = false;
                    EndsItsFirstSentence = _firstIsOver && !_mayGoOn && !_isOver;
                    return _isOver ? Release() : Release(_first.Length);
                }
                // (What was concluded without a thought is a guess: nobody waits for the rest of it.)
                NeedsThought |= _concludes;
                return [];
            }

            /// <summary>Where the words end with which it says that it thinks; 0 without them.</summary>
            private int SaysItThinks(string text) => _policy.SaysItThinks?.Invoke(text.TrimEnd()) ?? 0;

            /// <summary>It has concluded something with its first words, none of which was given.</summary>
            public bool IsConclusion => _concludes && _given == 0;

            /// <summary>The last piece has shown that the first sentence, which was given, is over: what follows it waits.</summary>
            public bool EndsItsFirstSentence { get; private set; }

            /// <summary>What can be given once there is one more piece of it, or its end.</summary>
            public IReadOnlyList<ChatStreamUpdate> Add(ChatStreamUpdate update)
            {
                _held.Add(update);
                _isOver = update.Done || update.EndsWords;
                EndsItsFirstSentence = false;
                if (!_answers) return Release();
                if (_isOver)
                {
                    NeedsThought = _concludes || _saysItThinks;
                    return NeedsThought ? [] : Release();
                }
                if (_mayGoOn && update.Piece is { Length: > 0 } next)
                {
                    // ("3.14")
                    _firstIsOver = !char.IsLetterOrDigit(next[0]);
                    EndsItsFirstSentence = _firstIsOver && !_concludes;
                    _mayGoOn = false;
                }
                if (_firstIsOver)
                {
                    string more = _more.Append(update.Piece).ToString();
                    _goesOn = !string.IsNullOrWhiteSpace(more);
                    _shows = FindAnswer(more, _policy.Answers).IsCertain;
                    NeedsThought = _concludes ? !string.IsNullOrWhiteSpace(update.Piece) : _policy.SecondsOf(more) > _policy.UnthoughtSeconds || _shows || _saysItThinks && _goesOn;
                    return [];
                }
                string text = _first.Append(update.Piece).ToString();
                bool? worksOut = _begins && _policy.WorksOut != null ? _policy.WorksOut(text) : false;
                (int answer, bool answers) = FindAnswer(text, _policy.Answers);
                int said = SaysItThinks(text);
                _saysItThinks = said > 0;
                _shows = worksOut == true || answers;
                NeedsThought = _shows || _saysItThinks && !string.IsNullOrWhiteSpace(text[said..]);
                int announced = _isLong || _mindsNumbers ? _policy.Announces?.Invoke(text) ?? 0 : 0;
                // (One that may be the first term of a sum waits for what follows it.)
                bool? number = _mindsNumbers && worksOut != null ? _policy.StatesNumber(text[announced..]) : false;
                _concludes |= number == true || _isLong && _policy.Conclusion(text[announced..]) >= 0;
                _firstIsOver = _policy.EndsPassage(text);
                _mayGoOn = _firstIsOver && text[^1] == '.';
                EndsItsFirstSentence = _firstIsOver && !_mayGoOn && !_concludes && !NeedsThought;
                if (NeedsThought || _concludes) return [];
                return Release(_firstIsOver ? text.Length : worksOut == null || number == null ? _given : Math.Min(answer, _isLong && announced < text.Length ? _policy.Sayable(text) : text.Length));
            }

            /// <summary>Those that wait, up to a place in the first sentence.</summary>
            public IReadOnlyList<ChatStreamUpdate> Release(int upTo = int.MaxValue)
            {
                int count = 0;
                while (count < _held.Count && _given + (_held[count].Piece?.Length ?? 0) <= upTo) _given += _held[count++].Piece?.Length ?? 0;
                List<ChatStreamUpdate> given = _held.GetRange(0, count);
                _held.RemoveRange(0, count);
                return given;
            }
        }

        /// <summary>A reply that has been thought about, and then goes on as one that may call functions, for it wanted to call one: what comes of that. It
        /// has thought: nothing comes of a call for that.</summary>
        internal static async IAsyncEnumerable<ChatStreamUpdate> OnceItHasThoughtAsync(IAsyncEnumerable<ChatStreamUpdate> reply, SpokenThoughtPolicy policy,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            bool any = false;
            await foreach (ChatStreamUpdate update in reply.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                ChatStreamUpdate told = update.ParsedToolCalls is not { Count: > 0 } made ? update
                    : update with { ParsedToolCalls = made.Where(call => call.Name != policy.ThinkFunction.Name).ToList() };
                any |= !string.IsNullOrWhiteSpace(told.Piece) || told.ParsedToolCalls is { Count: > 0 };
                if ((any || told.Done) && told.ToolProgressPhase == null) yield return told;
            }
        }

        [GeneratedRegex(@"<function=\s*(?<name>[^>\s]+)\s*>|""name""\s*:\s*""(?<name>[^""]+)""")]
        private static partial Regex CalledFunction();

        /// <summary>A call that has not named its function after so many characters is told apart as any other.</summary>
        private const int MostToName = 120;

        /// <summary>A text reply with its function calls (<see cref="ChatStreamUpdate.ParsedToolCalls"/>) and its reasoning told apart
        /// from its words, each call as soon as it is whole.</summary>
        /// <param name="pause">Has what speaks the reply say its words to their end: called when a call begins, for writing that takes a while.</param>
        /// <param name="notice">What is said before a call where the model says nothing, or null.</param>
        /// <param name="think">The function with which the model begins to think, or null. If it is the first one called, the reply ends with that call as
        /// soon as its name is there, and nothing is said before it: what is thought about finds its own words.</param>
        internal static async IAsyncEnumerable<ChatStreamUpdate> TellCallsApartAsync(IAsyncEnumerable<ChatStreamUpdate> reply, string architecture,
            List<ToolFunction> tools, [EnumeratorCancellation] CancellationToken cancellationToken, Action pause = null, Func<CancellationToken, Task<string>> notice = null,
            string think = null)
        {
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            IOutputParser parser = OutputParserFactory.Create(architecture);
            parser.Init(false, tools);
            parser.StreamWithoutHolding();
            bool saysSomething = false, isNamed = false;
            string recent = "";
            // (From where the first call opens.)
            StringBuilder call = null;
            Task<string> noticing = null;
            await foreach (ChatStreamUpdate update in reply.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                if (update.RawGenerationSuffix != null && !update.Done) parser.SetGenerationPromptSuffix(update.RawGenerationSuffix);
                if (!update.Done && string.IsNullOrEmpty(update.Piece)) continue;
                ParsedOutput parsed = update.Done ? FinishReasonMapper.EndReply(parser, update.FinishReason) : parser.Add(update.Piece, false);
                if (!string.IsNullOrEmpty(parsed.Content) || !string.IsNullOrEmpty(parsed.Thinking) || parsed.ToolCalls is { Count: > 0 })
                    yield return ChatStreamUpdate.Parsed(parsed.Content, parsed.Thinking, parsed.ToolCalls);
                saysSomething |= !string.IsNullOrWhiteSpace(parsed.Content);
                if (call != null) call.Append(update.Piece);
                else if (!update.Done)
                {
                    recent = recent[Math.Max(0, recent.Length - QwenXmlToolGrammar.CallOpen.Length)..] + update.Piece;
                    int at = recent.IndexOf(QwenXmlToolGrammar.CallOpen, StringComparison.Ordinal);
                    if (at >= 0)
                    {
                        call = new StringBuilder(recent, at, recent.Length - at, 64);
                        // Its words are over, whichever function it is. (It takes about as long to find some as the model does to write that.)
                        if (think != null) yield return ChatStreamUpdate.ToolProgress("writing", null);
                        if (saysSomething) pause?.Invoke();
                        else if (notice != null) noticing = notice(stop.Token);
                    }
                }
                Match called = call == null || isNamed ? Match.Empty : CalledFunction().Match(call.ToString());
                if (call != null && !isNamed && (called.Success || call.Length > MostToName || update.Done))
                {
                    isNamed = true;
                    if (think != null && called.Groups["name"].Value == think)
                    {
                        stop.Cancel();
                        if (saysSomething) pause?.Invoke();
                        yield return ChatStreamUpdate.Parsed(null, null, [new ToolCall { Name = think, Arguments = new Dictionary<string, object>() }]);
                        yield break;
                    }
                    if (noticing != null && await noticing.ConfigureAwait(false) is { Length: > 0 } words) yield return ChatStreamUpdate.Parsed(words, null, null);
                    if (think != null) yield return ChatStreamUpdate.ToolProgress("writing", called.Groups["name"].Value);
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
            if (!string.IsNullOrEmpty(request.Said) || request.History is not [.., { Role: "user" }]) return null;
            try
            {
                return notice(await LanguageOfTurnAsync(request, languageOf, cancellationToken).ConfigureAwait(false) ?? request.LikelyLanguage ?? "en");
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
            {
                logger.LogWarning(ex, "speech.language could not be found out: a function is called without a word");
                return null;
            }
        }

        /// <summary>The language (a code) of what the user has last typed or spoken, or null: it shows none.</summary>
        /// <param name="languageOf">The language that is spoken in a clip (<see cref="LanguageOfSpeechAsync"/>).</param>
        private static async Task<string> LanguageOfTurnAsync(RealtimeReplyRequest request, Func<string, CancellationToken, Task<string>> languageOf,
            CancellationToken cancellationToken)
        {
            if (request.Language != null) return request.Language;
            ChatMessage asked = request.History?.FindLast(message => message.Role == "user");
            // (The words beside a clip may be a note about it, which is in English for most languages.)
            string spoken = asked?.AudioPaths is [.., string clip] ? await languageOf(clip, cancellationToken).ConfigureAwait(false) : null;
            return spoken ?? SpokenLanguage.Of(asked?.Content);
        }

        /// <summary>What is said in a clip of speech, as the loaded model writes it down. The prefix cache keeps nothing of it but the prompt before the
        /// clip.</summary>
        /// <param name="language">The language it is in (a code), or null: the model finds out.</param>
        /// <param name="begins">What is known to be written down first (the clip goes on from a shorter one), which the model goes on from, or null.</param>
        /// <param name="isAhead">The speaker goes on: what anybody waits for goes first.</param>
        /// <returns>What it writes after <paramref name="begins"/>.</returns>
        internal async IAsyncEnumerable<WrittenToken> WriteDownSpeechAsync(string clipPath, string language, IReadOnlyList<int> begins, int maxTokens,
            [EnumeratorCancellation] CancellationToken cancellationToken, bool isAhead = false)
        {
            ArgumentException.ThrowIfNullOrEmpty(clipPath);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            List<ChatMessage> asked = ToWriteDown(WriterOf(model), clipPath, language);
            var tokens = Channel.CreateUnbounded<(int Token, double Probability)>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
            using var driver = new SpeechWritingDriver(new SpeechWritingDriver.Contest(0), model.Tokenizer.IsEos, (token, probability) => tokens.Writer.TryWrite((token, probability)));
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            Task writing = AskAboutSpeechAsync(model, EngineOf(model), "heard", new[] { (asked, (ISequenceStepDriver)driver) }, maxTokens, stop.Token, begins: begins, isAhead: isAhead);
            _ = writing.ContinueWith(end => tokens.Writer.TryComplete(end.Exception?.InnerException), CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
            try
            {
                var text = new TokenText(model.Tokenizer);
                // (A character may be begun there and completed here.)
                foreach (int token in begins ?? Array.Empty<int>()) text.Of(token);
                await foreach ((int token, double probability) in tokens.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                    yield return new WrittenToken(token, text.Of(token), probability);
                await writing.ConfigureAwait(false);
            }
            finally
            {
                stop.Cancel();
                await Task.WhenAny(writing).ConfigureAwait(false);   // the driver is its until then
            }
        }

        /// <summary>The text that tokens complete, one after another.</summary>
        private sealed class TokenText(ITokenizer tokenizer)
        {
            private readonly List<byte> _bytes = new();

            /// <summary>What the next token completes: "" where it ends inside a character, or is no text.</summary>
            public string Of(int token)
            {
                if (tokenizer is ISpecialTokenVocabulary vocabulary && vocabulary.SpecialTokenIds.Contains(token)) return "";
                tokenizer.AppendTokenBytes(token, _bytes);
                int whole = FindValidUtf8Length(_bytes);
                string text = Encoding.UTF8.GetString(CollectionsMarshal.AsSpan(_bytes)[..whole]);
                _bytes.RemoveRange(0, whole);
                return text;
            }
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
            return drivers.Select(driver => new SpeechWriting(string.Concat(driver.Tokens.Select(new TokenText(model.Tokenizer).Of)).Trim(), driver.LogLikelihood))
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
