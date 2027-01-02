// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Spoken replies of a model that thinks while it speaks (ISpokenThoughtModel; Sophon-Realtime v2), on the engine: one request thinks about the
// user's turn, a short one writes each clause of the reply from as much of the thought as there is (ThoughtfulReply says when), and the
// model's speech decoder speaks them as they come. All of them are batched with every other request of the host.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Runtime.Logging;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Realtime;

namespace TensorSharp.Server
{
    internal sealed partial class ChatGenerationPipeline
    {
        /// <summary>A reply in a live conversation that the model thinks about while it speaks it.</summary>
        /// <param name="calling">Where it may call functions: such a reply from what it has said on (with what has its words said to their end). It is thought
        /// about only from where the model says that it wants to think (<see cref="UntilItThinksAsync"/>). Else null.</param>
        private IAsyncEnumerable<ChatStreamUpdate> ThoughtfulReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens, ModelBase model,
            SpokenThoughtPolicy policy, ISpeechOutputModel speaker, SpeechReplyOptions speech, CallingReply calling, CancellationToken cancellationToken)
        {
            ReplyVoice voice = null;
            async IAsyncEnumerable<ChatStreamUpdate> Words(ReplySpeaker decoder, [EnumeratorCancellation] CancellationToken ct)
            {
                var clock = new ReplyClock();
                voice = new ReplyVoice(() => decoder.IsWaiting, decoder.Pause, policy.SecondsOf, request.Released, clock);
                IAsyncEnumerable<ChatStreamUpdate> reply = calling == null ? Thoughtful("", decoder, clock, ct)
                    : UntilItThinksAsync(calling(decoder, voice.EndPassage, null, ct), policy, request, said => Thoughtful(said, decoder, clock, ct), ct,
                        voice.EndPassage, JudgeOf(model, session, request, policy), decoder.Hold);
                await foreach (ChatStreamUpdate update in ConcludedInItsLanguageAsync(reply, policy, request.Said, LanguageOf, LikelyAsync, ct).ConfigureAwait(false))
                {
                    if (update is { Done: false, Piece.Length: > 0 }) voice.Say(update.Piece);
                    yield return update;
                }
            }

            async IAsyncEnumerable<ChatStreamUpdate> Thoughtful(string said, ReplySpeaker decoder, ReplyClock clock, [EnumeratorCancellation] CancellationToken ct)
            {
                RealtimeReplyRequest asked = said.Length == 0 ? request : request with { Said = request.Said + said };
                await MayEncodeAsync(model, ct).ConfigureAwait(false);
                await using var writer = new ThoughtWriter(this, model, session, asked, policy, ct, isWaitedFor: () => decoder.RunsShort, judges: calling == null);
                var reply = new ThoughtfulReply(policy, writer, voice, asked.Said, request.Released, LanguageOf, LikelyAsync, maxTokens, clock,
                    isSpeaking: !string.IsNullOrWhiteSpace(said), wantsTime: calling != null && string.IsNullOrWhiteSpace(asked.Said), mayCall: calling != null);
                await foreach (string words in reply.WriteAsync(ct).ConfigureAwait(false)) yield return ChatStreamUpdate.Parsed(words, null, null);
                ChatStreamUpdate? end = null;
                if (reply.WantsToCall)
                {
                    bool any = false;
                    await foreach (ChatStreamUpdate update in OnceItHasThoughtAsync(calling(decoder, voice.EndPassage, reply.Written[(request.Said?.Length ?? 0)..], ct), policy, ct).ConfigureAwait(false))
                    {
                        if (update.Done) end = update with { ReasoningTokens = reply.ThoughtTokens };
                        else yield return update;
                        any |= !update.Done;
                    }
                    if (!any && reply.OwesAnswer)
                    {
                        end = null;
                        await foreach (string words in reply.GoOnAsync(ct).ConfigureAwait(false)) yield return ChatStreamUpdate.Parsed(words, null, null);
                    }
                }
                _logger.LogInformation(LogEventIds.ChatCompleted,
                    "speech.reply thought about while it was spoken: clauses={Clauses} fillers={Fillers} unsaid={Unsaid} heldSeconds={HeldSeconds:F1} tokens={Tokens} " +
                    "workedOut={WorkedOut:F2} thoughtTokens={ThoughtTokens} thoughtMs={ThoughtMs:F0} wordsMs={WordsMs:F0} preparedMs={PreparedMs:F0} promptTokens={PromptTokens} totalMs={TotalMs:F0}",
                    reply.Clauses, reply.Fillers, reply.Unsaid, reply.HeldSeconds, reply.Tokens, writer.WorkedOut ?? -1, reply.ThoughtTokens, reply.WholeAt * 1000 ?? -1,
                    writer.WordsMs, writer.PreparedMs, writer.PromptTokens, clock.Seconds * 1000);
                if (_logger.IsEnabled(LogLevel.Debug)) _logger.LogDebug("speech.thought {Thought}", LogContent.Of(reply.Thought.Text));
                yield return end ?? writer.End(reply.Tokens, reply.WasCut, reply.ThoughtTokens);
            }

            string LanguageOf(string text) => LanguageOfReply(request, speaker, text);
            Task<string> LikelyAsync(CancellationToken ct) => LikelyLanguageAsync(request, ct);
            return SpokenTextReplyAsync(Words, speaker, speech, request.Language, ReplySpeaker.DefaultMaxLeadSeconds, isLive: true,
                update => voice.Add(update.Audio.Length / (double)update.AudioSampleRate), cancellationToken);
        }

        /// <summary>The language (a code) that a reply is in so far, or null: its text shows none.</summary>
        private static string LanguageOfReply(RealtimeReplyRequest request, ISpeechOutputModel speaker, string text)
            => request.Language ?? speaker?.SpeechLanguageOf(text, null) ?? SpokenLanguage.Of(text) ?? (text.Any(char.IsLetter) ? "en" : null);

        /// <summary>The one it is likely to be in where that shows none (it begins with a number): its user's.</summary>
        private async Task<string> LikelyLanguageAsync(RealtimeReplyRequest request, CancellationToken cancellationToken)
        {
            try
            {
                return await LanguageOfTurnAsync(request, request.LanguageOf ?? LanguageOfSpeechOverride ?? LanguageOfSpeechAsync, cancellationToken).ConfigureAwait(false)
                    ?? request.LikelyLanguage;
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
            {
                _logger.LogWarning(ex, "speech.language could not be found out: the reply is taken to be in the conversation's");
                return request.LikelyLanguage;
            }
        }

        /// <summary>Finds out for a reply that may call functions how sure its model is that what its user wants has to be worked out (<see cref="SpokenThoughtPolicy.Judgement"/>).
        /// Null: it cannot be asked.</summary>
        private Func<CancellationToken, Task<double>> JudgeOf(ModelBase model, ChatSession session, RealtimeReplyRequest request, SpokenThoughtPolicy policy)
            => policy.Judgement == null ? null : async cancellationToken =>
            {
                try
                {
                    var watch = Stopwatch.StartNew();
                    await MayEncodeAsync(model, cancellationToken).ConfigureAwait(false);
                    await using var writer = new ThoughtWriter(this, model, session, request, policy, cancellationToken);
                    double workedOut = await writer.AskAsync(policy.Judgement, cancellationToken).ConfigureAwait(false);
                    _logger.LogInformation("speech.reply has not asked to think: workedOut={WorkedOut:F2} totalMs={TotalMs:F0}", workedOut, watch.Elapsed.TotalMilliseconds);
                    return workedOut;
                }
                catch (Exception ex)
                {
                    if (!cancellationToken.IsCancellationRequested) _logger.LogWarning(ex, "speech.reply: whether it has to be thought about could not be found out: it is");
                    return 1;
                }
            };

        /// <summary>Whether the words of a whole reply only announce what it was to give, as its model sees it (<see cref="SpokenThoughtPolicy.OnlyAnnounces"/>).</summary>
        private async Task<bool> OnlyAnnouncesAsync(ModelBase model, ChatSession session, RealtimeReplyRequest request, SpokenThoughtPolicy policy, string words,
            CancellationToken cancellationToken)
        {
            if (policy.OnlyAnnounces?.Invoke(words) is not { } judgement) return false;
            try
            {
                var watch = Stopwatch.StartNew();
                await MayEncodeAsync(model, cancellationToken).ConfigureAwait(false);
                await using var writer = new ThoughtWriter(this, model, session, request, policy, cancellationToken);
                double announces = await writer.AskAsync(judgement, cancellationToken).ConfigureAwait(false);
                _logger.LogInformation("speech.reply ends after {Seconds:F1} s and {Ends}: announces={Announces:F2} totalMs={TotalMs:F0}", policy.SecondsOf(words),
                    announces >= judgement.Least ? "has only announced something, so it goes on" : "is whole", announces, watch.Elapsed.TotalMilliseconds);
                return announces >= judgement.Least;
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
            {
                _logger.LogWarning(ex, "speech.reply: whether it is whole could not be found out: it ends");
                return false;
            }
        }

        /// <summary>The same reply as text: nobody waits for its first sound, so it is thought through first, where there is anything to think about.</summary>
        /// <param name="said">What a reply that may call functions has said before it was thought about, after what the request says.</param>
        /// <param name="calling">See <see cref="ThoughtfulReplyStreamAsync"/>.</param>
        private async IAsyncEnumerable<ChatStreamUpdate> ThoughtThroughReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, string said, int maxTokens,
            ModelBase model, SpokenThoughtPolicy policy, CallingReply calling, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await MayEncodeAsync(model, cancellationToken).ConfigureAwait(false);
            await using var writer = new ThoughtWriter(this, model, session, request, policy, cancellationToken, judges: calling == null);
            SpokenThinking thinking = writer.Think();
            await writer.Thought.WaitAsync(cancellationToken).ConfigureAwait(false);
            int tokens = 0;
            bool ended = false, any = false;
            var all = new StringBuilder(said);
            for (int attempt = 0; attempt < 2 && !any; attempt++)
            {
                bool calls = false;
                ThoughtfulReply.NotAgain again = attempt == 0 ? null : new(request.Said + said,
                    policy.Conclusion(said ?? "") >= 0 ? text => LanguageOfReply(request, model as ISpeechOutputModel, text) : null);
                await foreach (WrittenWords written in writer.WriteAsync(thinking.Now, request.Said + said, mustGoOn: attempt > 0, maxTokens, cancellationToken).ConfigureAwait(false))
                {
                    tokens += written.Tokens;
                    ended = written.Ended;
                    calls |= written.Calls;
                    string words = again?.Add(written.Text) ?? written.Text;
                    if (words.Length == 0) continue;
                    any = true;
                    all.Append(words);
                    yield return ChatStreamUpdate.Parsed(words, null, null);
                }
                if (again?.End() is { Length: > 0 } last) yield return ChatStreamUpdate.Parsed(last, null, null);
                if (!calls || calling == null) continue;
                await foreach (ChatStreamUpdate update in OnceItHasThoughtAsync(calling(null, null, all.ToString(), cancellationToken), policy, cancellationToken).ConfigureAwait(false))
                {
                    if (update.Done) continue;
                    any = true;
                    yield return update;
                }
            }
            yield return writer.End(tokens, wasCut: !ended, thinking.Count);
        }

        /// <summary>
        /// Read a live conversation as far as it has come, while nobody waits for it: the user's next turn follows it, and then the requests of its
        /// reply have only that to read. Nothing for a model whose replies are not thought about while they are spoken.
        /// </summary>
        /// <param name="another">A conversation whose instructions part from this one's somewhere, as those of others to come will (they say when it
        /// began), or null: a state is kept where they do, also in a file, for those after a restart.</param>
        internal async Task ReadAheadAsync(ChatSession session, RealtimeReplyRequest conversation, CancellationToken cancellationToken, RealtimeReplyRequest another = null)
        {
            long loadEpoch = _lifecycle.LoadEpoch;   // before the model; see ChatStreamWithMetricsAsync
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            if ((model as ISpokenThoughtModel)?.SpokenThought is not { } policy) return;
            await MayEncodeAsync(model, cancellationToken).ConfigureAwait(false);
            (List<int> Speaks, List<int> Calls, List<int> Thinks) others = default;
            if (another != null)
                await using (ThoughtWriter other = WriterOf(another)) others = await other.PromptsAsync(cancellationToken).ConfigureAwait(false);
            await using ThoughtWriter writer = WriterOf(conversation);
            await writer.ReadAsync(others, cancellationToken).ConfigureAwait(false);

            ThoughtWriter WriterOf(RealtimeReplyRequest request)
            {
                (List<ChatMessage> History, List<ToolFunction> Functions)? calling = null;
                if (request.Tools is { Count: > 0 })
                    lock (session.HistoryLock)
                        calling = (session.Transcripts.Augment(ChatHistoryPreparer.PrepareHistoryForInference(request.History, model.Config.Architecture, _logger), loadEpoch).History,
                            FunctionsOf(request.Tools, policy));
                return new ThoughtWriter(this, model, session, request, policy, cancellationToken, isAhead: true, calling);
            }
        }

        /// <summary>
        /// The requests of one reply. They have the conversation in common, with its clips, which is prepared once for those that speak and once for
        /// the one that thinks (its system message is another, and the words of the user's turns stand beside their sound:
        /// <see cref="SpokenThoughtPolicy.Heard"/>). Each names the places at which the prefix cache keeps its state: a later clause starts from
        /// where the thought had come for the one before it, and the next turn from this one's question.
        /// </summary>
        private sealed class ThoughtWriter : IThoughtfulWriter, IAsyncDisposable
        {
            /// <summary>What a reply may still need beside its thought.</summary>
            private const int RoomForReply = 1024;

            /// <summary>A conversation as a request begins with it.</summary>
            /// <param name="Id">What its clips' embeddings are prepared for.</param>
            /// <param name="Scope">What the prefix cache keeps its states for (<see cref="ChatSession.ResolveCacheScopeOf"/>).</param>
            /// <param name="Shared">How many of its first tokens a state for every client may hold: those of the instructions, or fewer.</param>
            /// <param name="Related">How many of those another client's have too, whose instructions end in another time or place
            /// (<see cref="ComputeRelatedPrefixTokens"/>), or 0.</param>
            /// <param name="Kept">Where the other requests that go on from it leave it: after the user's speech where the question about their turn does,
            /// else before the reasoning (of which the history has none).</param>
            /// <param name="LeastKept">How many tokens a state there must spare them (<see cref="SequenceState.LeastKeptTokens"/>).</param>
            private sealed record Conversation(string Id, string Scope, List<int> Tokens, IReadOnlyList<PromptMediaSpan> Clips, int Shared, int Related, int Kept, int LeastKept);

            private readonly ChatGenerationPipeline _pipeline;
            private readonly ModelBase _model;
            private readonly InferenceEngine _engine;
            private readonly SpokenThoughtPolicy _policy;
            private readonly SamplingConfig _sampling;
            private readonly int _call;                     // what opens a function call, or -1
            private readonly ChatSession _session;
            private readonly ILogger _logger;
            private readonly CancellationTokenSource _stop;
            private readonly Stopwatch _clock = Stopwatch.StartNew();
            private readonly List<Task> _ending = new();
            private readonly List<string> _prepared = new();
            private readonly Conversation _speaks, _calls;
            private readonly List<ChatMessage> _asked;       // null: nothing thinks
            private readonly Func<string, Task<string>> _wordsOf;
            private readonly bool _isAhead, _judges;
            private readonly Func<bool> _isWaitedFor;
            private readonly long _window;

            // Until the first request is submitted: it runs in one step with the question about the user's turn.
            private readonly PreparationHold _preparing;
            private int _state;
            private long _reused = -1;

            /// <param name="isAhead">There is no reply yet (<see cref="ReadAsync"/>): the user's next turn follows the conversation.</param>
            /// <param name="calling">Where the next reply may call functions, the conversation as that is written from it, with the functions
            /// (<see cref="LiveReplyStreamAsync"/>). The question about the user's turn stands in the one without them, and so does the reply once it is
            /// thought about.</param>
            /// <param name="isWaitedFor">Whether somebody waits for what is said next, and so for the thought too (<see cref="SequenceState.IsWaitedFor"/>). Null:
            /// nobody does.</param>
            /// <param name="judges">There is a thought only where the model finds something to think about (<see cref="MustBeWorkedOutAsync"/>).</param>
            public ThoughtWriter(ChatGenerationPipeline pipeline, ModelBase model, ChatSession session, RealtimeReplyRequest request, SpokenThoughtPolicy policy,
                CancellationToken cancellationToken, bool isAhead = false, (List<ChatMessage> History, List<ToolFunction> Functions)? calling = null,
                Func<bool> isWaitedFor = null, bool judges = false)
            {
                _isWaitedFor = isWaitedFor;
                _judges = judges;
                _pipeline = pipeline;
                _model = model;
                _engine = pipeline.EngineOf(model);
                _preparing = new PreparationHold(_engine, isLive: true);
                _policy = policy;
                _call = model.Tokenizer.LookupToken(QwenXmlToolGrammar.CallOpen);
                _logger = pipeline._logger;
                // What it says is what it thinks likeliest, unless the client wants it otherwise.
                _sampling = request.Sampling ?? SamplingConfig.Greedy;
                _session = session;
                _isAhead = isAhead;
                _stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                // (Where the client has a function of that name, nothing thinks.)
                if (calling is not { } with || with.Functions.Count > request.Tools.Count)
                {
                    _asked = new List<ChatMessage> { new() { Role = "system", Content = string.IsNullOrWhiteSpace(request.ReasoningInstructions) ? policy.Facts
                        : policy.Facts + "\n\n" + request.ReasoningInstructions.Trim() } };
                    _asked.AddRange(request.History.Where(message => message.Role is not ("system" or "developer")));
                    if (policy.Heard != null) _wordsOf = request.WordsOf;
                }
                try
                {
                    (_speaks, _calls) = Prepare(request.History, calling);
                }
                catch
                {
                    Forget();
                    _stop.Dispose();
                    throw;
                }
                var pool = _engine.PoolStats;
                _window = Math.Min((long)pool.totalBlocks * pool.blockSize, model.MaxContextLength > 0 ? model.MaxContextLength : int.MaxValue);
                PreparedMs = _clock.Elapsed.TotalMilliseconds;
            }

            public double PreparedMs { get; }

            /// <summary>For how long the thought waited for the words of the user's turn.</summary>
            public double WordsMs { get; private set; }

            public int PromptTokens => _speaks.Tokens.Count;

            /// <summary>How sure the model was that what the user wants has to be worked out, or null: it was not asked.</summary>
            public double? WorkedOut { get; private set; }

            /// <summary>Ends with the thought.</summary>
            public Task Thought { get; private set; } = Task.CompletedTask;

            // ================================================================ the prompts

            private List<int> Render(List<ChatMessage> messages, bool thinks, List<ToolFunction> calls, bool generates = true)
                => _pipeline._kvCacheRenderer.RenderToTokens(_model.Tokenizer, _model.Config.ChatTemplate, messages, _model.Config.Architecture,
                    addGenerationPrompt: generates, tools: calls, enableThinking: thinks);

            /// <summary>A conversation's prompt, up to the reasoning of the reply for one that speaks, which is given that; and how many tokens the
            /// reasoning is opened with.</summary>
            private (List<int> Tokens, int Opened) Begin(List<ChatMessage> messages, bool thinks, List<ToolFunction> calls)
            {
                if (_isAhead) return (BeforeNextTurn(messages, thinks, calls), 0);
                List<int> tokens = Render(messages, thinks, calls);
                int reasoning = tokens.LastIndexOf(Encode(_policy.Opening)[0]);
                if (reasoning < 0) throw new InvalidOperationException($"{_model.Config.Architecture}'s prompt opens no reasoning.");
                return (thinks ? tokens : tokens.GetRange(0, reasoning), tokens.Count - reasoning);
            }

            private List<int> BeforeNextTurn(List<ChatMessage> messages, bool thinks, List<ToolFunction> calls)
            {
                List<int> With(string words)
                {
                    var (conversation, next) = (new List<ChatMessage>(messages), new ChatMessage { Role = "user", Content = words });
                    if (!RealtimeSession.JoinShown(conversation, next)) conversation.Add(next);
                    return Render(conversation, thinks, calls, generates: false);
                }
                List<int> one = With("A"), other = With("1");
                int common = 0;
                while (common < one.Count && common < other.Count && one[common] == other[common]) common++;
                // (With one that may be another: a request computes at least the last token of its prompt, and what is kept ends before that.)
                return one.GetRange(0, common + 1);
            }

            private (Conversation Speaks, Conversation Calls) Prepare(List<ChatMessage> spoken, (List<ChatMessage> History, List<ToolFunction> Functions)? calling)
            {
                (List<int> speaks, _) = Begin(spoken, thinks: false, null);
                (List<int> calls, int closed) = calling is { } with ? Begin(with.History, thinks: false, with.Functions) : default;
                return Preparing(() => (PrepareMedia(spoken, speaks, 0, thinks: false, null),
                    calls != null ? PrepareMedia(calling.Value.History, calls, closed, thinks: false, calling.Value.Functions) : null));
            }

            /// <summary>The conversation that is thought about.</summary>
            private async Task<Conversation> PrepareThoughtAsync(CancellationToken cancellationToken)
            {
                List<ChatMessage> asked = _asked;
                if (_wordsOf != null)
                {
                    double began = _clock.Elapsed.TotalMilliseconds;
                    Task<ChatMessage[]> heard = Task.WhenAll(asked.Select(WithItsWordsAsync));
                    // Nobody else waits for them.
                    if (!heard.IsCompleted) _preparing.Release();
                    asked = [.. await heard.WaitAsync(cancellationToken).ConfigureAwait(false)];
                    WordsMs = _clock.Elapsed.TotalMilliseconds - began;
                }
                await MayEncodeAsync(_model, cancellationToken).ConfigureAwait(false);
                (List<int> tokens, int opened) = Begin(asked, thinks: true, null);
                return Preparing(() => PrepareMedia(asked, tokens, opened, thinks: true, null));
            }

            /// <summary>A spoken turn with its words beside its sound.</summary>
            private async Task<ChatMessage> WithItsWordsAsync(ChatMessage message)
            {
                if (message is not { Role: "user", AudioPaths: { Count: > 0 } clips }) return message;
                try
                {
                    string words = string.Join(" ", (await Task.WhenAll(clips.Select(_wordsOf)).ConfigureAwait(false)).Where(said => said.Length > 0));
                    if (words.Length == 0) return message;
                    ChatMessage with = message.WithRole(message.Role);
                    with.Content = string.IsNullOrEmpty(message.Content) ? _policy.Heard(words) : message.Content + "\n" + _policy.Heard(words);
                    return with;
                }
                catch (Exception ex)
                {
                    if (!_stop.IsCancellationRequested) _logger.LogWarning(ex, "speech.thought does without the words of the user's turn");
                    return message;
                }
            }

            private T Preparing<T>(Func<T> prepare)
            {
                object preparationLock = _model.MediaPreparationLock;
                GpuLockWaiters.Enter(preparationLock);
                lock (preparationLock)
                {
                    GpuLockWaiters.Exit(preparationLock);
                    _stop.Token.ThrowIfCancellationRequested();
                    return prepare();
                }
            }

            private Conversation PrepareMedia(List<ChatMessage> messages, List<int> prompt, int opened, bool thinks, List<ToolFunction> tools)
            {
                string id = $"{(thinks ? "thinks" : "speaks")}-{Guid.NewGuid():N}";
                string scope = tools != null ? _session.ResolveCacheScope(null) : _session.ResolveCacheScopeOf(thinks ? ChatSession.ThinkingLine : ChatSession.SpeakingLine);
                _prepared.Add(id);
                prompt = PrepareMediaPrompt(_model, _stop.Token, messages, prompt, id, scope);
                int shared = _pipeline.ComputeSharedPrefixTokens(_model, messages, prompt, _model.Config.Architecture, tools, enableThinking: thinks);
                IReadOnlyList<PromptMediaSpan> clips = _model.MultimodalInjector.GetPreparedMediaSpans(id);
                int related = _pipeline.ComputeRelatedPrefixTokens(_model, prompt, shared);
                // (A state that spares the next client but a few tokens more, which it hardly has, is not worth one for all.)
                if (related > 0 && shared - related < WorthAState) shared = related;
                int kept = _isAhead ? prompt.Count - 1 : !thinks && messages[^1].AudioPaths is { Count: > 0 } ? EndOfClips(clips) : prompt.Count - opened;
                return new Conversation(id, scope, prompt, clips, shared, related, kept, _isAhead ? 1 : WorthAState);
            }

            private List<int> Encode(string text) => _model.Tokenizer.Encode(text, addSpecial: false);

            /// <summary>What a request that speaks reads after the conversation: the thought, as the reasoning of its reply, and what that has said.</summary>
            /// <param name="settled">How many of the tokens stay as they are when the thought goes on.</param>
            private List<int> Reasoned(SpokenThought thought, string said, out int settled)
            {
                settled = 0;
                string open = _policy.Opening + _policy.Level, close = _policy.Closing + said;
                if (thought.Text.Length == 0) return Encode(open + close);
                List<int> tokens = Encode(open + "\n");
                tokens.AddRange(thought.Tokens);
                settled = tokens.Count;
                tokens.AddRange(Encode(thought.Rest + (thought.IsWhole ? "" : _policy.Unfinished) + close));
                return tokens;
            }

            // ================================================================ the requests

            /// <summary>The prompts, of which nothing is read.</summary>
            public async Task<(List<int> Speaks, List<int> Calls, List<int> Thinks)> PromptsAsync(CancellationToken cancellationToken)
                => (_speaks.Tokens, _calls?.Tokens, _asked == null ? null : (await PrepareThoughtAsync(cancellationToken).ConfigureAwait(false)).Tokens);

            /// <summary>Read the conversations as far as they have come, and leave their states for the next reply. The one that is thought about comes last:
            /// a user who speaks meanwhile is answered from the others first.</summary>
            /// <param name="others">The prompts of a conversation at another time: where these leave them, a file is to have the state
            /// (<see cref="SequenceState.SavedPrefixTokens"/>).</param>
            public async Task ReadAsync((List<int> Speaks, List<int> Calls, List<int> Thinks) others, CancellationToken cancellationToken)
            {
                Task speaks = Read(_speaks, others.Speaks), calls = _calls == null ? Task.CompletedTask : Read(_calls, others.Calls);
                _preparing.Release();
                await Task.WhenAll(speaks, calls).ConfigureAwait(false);
                if (_asked != null) await Read(await PrepareThoughtAsync(cancellationToken).ConfigureAwait(false), others.Thinks).ConfigureAwait(false);
                async Task Read(Conversation conversation, List<int> other)
                {
                    int saved = other == null ? 0 : Math.Min(conversation.Shared, SequenceState.RelatedPrefix(conversation.Tokens, other, conversation.Tokens.Count));
                    using var request = new Request(this, "reads ahead", saved > 0 ? conversation with { Related = saved } : conversation, new List<int>(), mostTokens: 1, settled: 0,
                        SamplingConfig.Greedy, new Silence(), cancellationToken, saved);
                    await request.EndedAsync().WaitAsync(cancellationToken).ConfigureAwait(false);
                }
            }

            public SpokenThinking Think()
            {
                var thinking = new SpokenThinking();
                Thought = Task.Run(() => ThinkAsync(thinking, _stop.Token));
                return thinking;
            }

            /// <summary>Whether what the user wants has to be worked out: the model itself says so. (It is asked in the conversation that speaks, which has been read by then
            /// as far as the question: the answer takes one step.)</summary>
            public async Task<bool> MustBeWorkedOutAsync(CancellationToken cancellationToken)
            {
                if (_policy.Judgement is not { } judgement) return true;
                WorkedOut = await AskAsync(judgement, cancellationToken).ConfigureAwait(false);
                return WorkedOut >= judgement.Least;
            }

            /// <summary>How sure the model is that something is so.</summary>
            public async Task<double> AskAsync(SpokenJudgement judgement, CancellationToken cancellationToken)
            {
                var answer = new Judgement(Encode(judgement.Yes)[0], Encode(judgement.No)[0]);
                using var request = new Request(this, "judges", _speaks, Encode(_policy.Opening + judgement.Question), mostTokens: 1, settled: 0, SamplingConfig.Greedy, answer, cancellationToken);
                _preparing.Release();
                await request.EndedAsync().WaitAsync(cancellationToken).ConfigureAwait(false);
                return answer.Yes;
            }

            private async Task ThinkAsync(SpokenThinking thinking, CancellationToken cancellationToken)
            {
                try
                {
                    if (_judges)
                    {
                        // (The words of the turn are written down meanwhile: the thought reads them, or what is read for the next one.)
                        if (_wordsOf != null) foreach (string clip in _asked[^1].AudioPaths ?? []) _ = _wordsOf(clip);
                        if (!await MustBeWorkedOutAsync(cancellationToken).ConfigureAwait(false)) return;
                    }
                    thinking.Begin();
                    int closing = Encode(_policy.ClosingToken)[0];
                    Conversation asked = await PrepareThoughtAsync(cancellationToken).ConfigureAwait(false);
                    int most = (int)Math.Clamp(_window - Math.Max(_speaks.Tokens.Count, asked.Tokens.Count) - RoomForReply, 0, _policy.MostThought);
                    if (most == 0) return;
                    using (var request = new Request(this, "thinks", asked, new List<int>(), most, settled: 0, SamplingConfig.Greedy, null, cancellationToken))
                    {
                        _preparing.Release();
                        await foreach (int token in request.Tokens.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                        {
                            if (token == closing) return;
                            thinking.Add(token, request.Text(token));
                        }
                    }
                    thinking.End(await ConcludeAsync(asked, thinking.Now, closing, cancellationToken).ConfigureAwait(false));
                }
                catch (Exception ex)
                {
                    // The reply goes on with what there is of it.
                    if (!cancellationToken.IsCancellationRequested) _logger.LogWarning(ex, "speech.thought failed after {Tokens} tokens", thinking.Count);
                }
                finally
                {
                    thinking.End();
                }
            }

            /// <summary>How a thought that is out of its budget ends.</summary>
            private async Task<string> ConcludeAsync(Conversation asked, SpokenThought thought, int closing, CancellationToken cancellationToken)
            {
                List<int> thinking = new(thought.Tokens);
                thinking.AddRange(Encode(thought.Rest + _policy.OutOfBudget));
                var conclusion = new StringBuilder();
                using (var request = new Request(this, "concludes", asked, thinking, _policy.ConclusionTokens, settled: 0, SamplingConfig.Greedy, null, cancellationToken))
                    await foreach (int token in request.Tokens.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                    {
                        if (token == closing) break;
                        conclusion.Append(request.Text(token));
                        if (conclusion.ToString().TrimStart().Contains('\n')) break;
                    }
                string words = conclusion.ToString().Trim().Split('\n')[0].Trim();
                return _policy.OutOfBudget + " " + (words.Length > 0 ? words : _policy.NoConclusion);
            }

            public async IAsyncEnumerable<WrittenWords> WriteAsync(SpokenThought thought, string said, bool mustGoOn, int mostTokens,
                [EnumeratorCancellation] CancellationToken cancellationToken)
            {
                List<int> reasoned = Reasoned(thought, said, out int settled);
                // (No clause after this one begins with a whole thought.)
                if (thought.IsWhole || settled - _state < WorthAState) settled = 0;
                using var request = new Request(this, thought.IsWhole ? "speaks on" : "speaks", _speaks, reasoned, mostTokens, settled,
                    _sampling, mustGoOn ? new NotOverYet(_model.Tokenizer, _call) : null, cancellationToken);
                _preparing.Release();
                await foreach (int token in request.Tokens.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                {
                    if (settled > 0) _state = settled;
                    // (Its instructions may speak of functions, though it has none here.)
                    bool calls = token == _call;
                    yield return new WrittenWords(calls ? "" : request.Text(token), 1, Ended: calls, calls);
                    if (calls) yield break;
                }
                if (await request.EndedAsync().ConfigureAwait(false)) yield return new WrittenWords("", 0, Ended: true);
            }

            /// <summary>The reply's last update.</summary>
            public ChatStreamUpdate End(int tokens, bool wasCut, int thoughtTokens)
                => new("", true, PromptTokens, tokens, (int)Math.Max(0, Interlocked.Read(ref _reused)), InferenceTelemetry.ToNanos(_clock.ElapsedTicks), 0, 0, wasCut ? "max_tokens" : "eos")
                {
                    ReasoningTokens = thoughtTokens,
                    IsParsed = true,
                };

            public async ValueTask DisposeAsync()
            {
                _stop.Cancel();
                await Thought.ConfigureAwait(false);
                Task[] ending;
                lock (_ending) ending = _ending.ToArray();
                await Task.WhenAll(ending).ConfigureAwait(false);
                Forget();
                _stop.Dispose();
            }

            private void Forget()
            {
                _preparing.Release();
                foreach (string id in _prepared) _model.MultimodalInjector.ClearPreparedPromptState(id);
            }

            /// <summary>One request on the engine: a conversation and what follows it. Disposed before its end it is stopped, which nobody waits
            /// for.</summary>
            private sealed class Request : IDisposable
            {
                private readonly ThoughtWriter _writer;
                private readonly InferenceRequestHandle _handle;
                private readonly TokenText _text;
                private readonly string _kind;
                private readonly double _beganMs;

                /// <param name="settled">Where in <paramref name="after"/> a state is kept for the next clause, or 0.</param>
                /// <param name="saved">Where in the instructions one goes to a file, or 0.</param>
                public Request(ThoughtWriter writer, string kind, Conversation conversation, List<int> after, int mostTokens, int settled, SamplingConfig sampling,
                    ISequenceStepDriver driver, CancellationToken cancellationToken, int saved = 0)
                {
                    _writer = writer;
                    _kind = kind;
                    _text = new TokenText(writer._model.Tokenizer);
                    _beganMs = writer._clock.Elapsed.TotalMilliseconds;
                    ModelBase model = writer._model;
                    InferenceEngine engine = writer._engine;
                    var prompt = new List<int>(conversation.Tokens.Count + after.Count);
                    prompt.AddRange(conversation.Tokens);
                    prompt.AddRange(after);
                    string id = $"{kind.Replace(' ', '-')}-{Guid.NewGuid():N}";
                    int most = (int)Math.Clamp(writer._window - prompt.Count, 1, Math.Max(1, mostTokens));
                    model.MultimodalInjector.SharePreparedPrompt(conversation.Id, id);
                    try
                    {
                        _handle = engine.SubmitRequest(new SequenceState(id, prompt, most, engine.PoolStats.blockSize, sampling,
                            mediaSpans: conversation.Clips, cacheBreakpoints: Breakpoints(conversation.Related, conversation.Shared, conversation.Kept,
                                settled > 0 ? conversation.Tokens.Count + settled : 0),
                            sharedPrefixTokens: conversation.Shared, cacheScope: conversation.Scope)
                        {
                            StepDriver = driver,
                            // (No limit but the window's: its room is reserved as it writes.)
                            OpenEndedGeneration = ServerHostingOptions.IsUnbounded(mostTokens),
                            KeptPrefixTokens = conversation.Kept,
                            LeastKeptTokens = conversation.LeastKept,
                            SavedPrefixTokens = saved,
                            IsLive = true,
                            Priority = kind == "reads ahead" ? AheadPriority : LivePriority,
                            IsWaitedFor = writer._isWaitedFor,
                        }, cancellationToken);
                    }
                    catch (Exception ex)
                    {
                        model.MultimodalInjector.ClearPreparedPromptState(id);
                        if (ex is ObjectDisposedException && (model.IsRetiring || cancellationToken.IsCancellationRequested))
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            throw new ModelUnloadedException(ex);
                        }
                        throw;
                    }
                    lock (writer._ending) writer._ending.Add(EndAsync());
                }

                public ChannelReader<int> Tokens => _handle.Tokens;

                /// <summary>The text a token completes: "" where it ends inside a character, or is no text.</summary>
                public string Text(int token) => _text.Of(token);

                /// <summary>Whether the model ended it, all of whose tokens have been read.</summary>
                public async Task<bool> EndedAsync()
                {
                    InferenceCompletion end = await _handle.StreamCompletion.ConfigureAwait(false);
                    if (end.Status == SequenceStatus.FinishedAborted)
                        throw _writer._model.IsRetiring ? new ModelUnloadedException() : new OperationCanceledException("The engine ended a request before its reply was written.");
                    return end.Status == SequenceStatus.FinishedStopped;
                }

                private async Task EndAsync()
                {
                    try
                    {
                        InferenceCompletion end = await _handle.Completion.ConfigureAwait(false);
                        Interlocked.CompareExchange(ref _writer._reused, end.PrefixCacheReusedTokens, -1);
                        if (_writer._logger.IsEnabled(LogLevel.Debug))
                            _writer._logger.LogDebug("speech.request {Kind} promptTokens={PromptTokens} reusedTokens={ReusedTokens} tokens={Tokens} beganMs={BeganMs:F0} firstMs={FirstMs:F0} endedMs={EndedMs:F0}",
                                _kind, end.PromptTokenCount, end.PrefixCacheReusedTokens, end.OutputTokenCount, _beganMs,
                                end.FirstTokenStreamedAt is DateTime first ? _beganMs + (first - end.SubmittedAt).TotalMilliseconds : -1, _writer._clock.Elapsed.TotalMilliseconds);
                    }
                    catch (Exception)
                    {
                        // Its reader is told.
                    }
                    finally
                    {
                        _writer._model.MultimodalInjector.ClearPreparedPromptState(_handle.RequestId);
                    }
                }

                public void Dispose() => _writer._engine.Abort(_handle);
            }

            /// <summary>Reads a prompt and writes nothing: what the request leaves is its conversation's state.</summary>
            private sealed class Silence : ISequenceStepDriver
            {
                public bool NextNeedsLogits => true;

                public bool NextNeedsHidden => false;

                public bool EndsWithPrompt => true;

                public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken) => DriverSlot.Stop();

                public void Dispose() { }
            }

            /// <summary>Reads from what a prompt ends with which of two tokens comes next, and writes nothing.</summary>
            private sealed class Judgement(int yes, int no) : ISequenceStepDriver
            {
                /// <summary>The probability of the one, of both together.</summary>
                public double Yes { get; private set; } = 1;

                public bool NextNeedsLogits => true;

                public bool NextNeedsHidden => false;

                public bool EndsWithPrompt => true;

                public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken)
                {
                    Yes = 1 / (1 + Math.Exp((double)logits[no] - logits[yes]));
                    return DriverSlot.Stop();
                }

                public void Dispose() { }
            }
        }

        /// <summary>Keeps a reply from ending before it has said something.</summary>
        /// <param name="call">What opens a function call, where that is no more welcome than the end, or -1.</param>
        internal sealed class NotOverYet(ITokenizer tokenizer, int call = -1) : ISequenceStepDriver
        {
            private bool _begun;

            public bool NextNeedsLogits => true;

            public bool NextNeedsHidden => false;

            public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken)
            {
                if (!_begun)
                    foreach (int end in tokenizer.EosTokenIds.Append(call))
                        if ((uint)end < (uint)logits.Length) logits[end] = float.NegativeInfinity;
                int token = drawToken();
                if (tokenizer.IsEos(token)) return DriverSlot.Stop();
                // (A line of its own is nothing yet.)
                _begun |= !string.IsNullOrWhiteSpace(tokenizer.Decode([token]));
                return DriverSlot.Text(token);
            }

            public void Dispose() { }
        }
    }
}
