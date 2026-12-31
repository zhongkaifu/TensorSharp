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
using TensorSharp.Runtime.Logging;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Realtime;

namespace TensorSharp.Server
{
    internal sealed partial class ChatGenerationPipeline
    {
        /// <summary>A reply in a live conversation that the model thinks about while it speaks it.</summary>
        private IAsyncEnumerable<ChatStreamUpdate> ThoughtfulReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens, ModelBase model,
            SpokenThoughtPolicy policy, ISpeechOutputModel speaker, SpeechReplyOptions speech, CancellationToken cancellationToken)
        {
            ReplyVoice voice = null;
            async IAsyncEnumerable<ChatStreamUpdate> Words(ReplySpeaker decoder, [EnumeratorCancellation] CancellationToken ct)
            {
                var clock = new ReplyClock();
                voice = new ReplyVoice(() => decoder.IsWaiting, decoder.Pause, policy.SecondsOf, request.Released, clock);
                await using var writer = new ThoughtWriter(this, model, session, request, policy, ct);
                var reply = new ThoughtfulReply(policy, writer, voice, request.Said, request.Released, LanguageOf, request.LikelyLanguage, maxTokens, clock);
                await foreach (string words in reply.WriteAsync(ct).ConfigureAwait(false))
                {
                    voice.Say(words);
                    yield return ChatStreamUpdate.Parsed(words, null, null);
                }
                _logger.LogInformation(LogEventIds.ChatCompleted,
                    "speech.reply thought about while it was spoken: clauses={Clauses} fillers={Fillers} unsaid={Unsaid} heldSeconds={HeldSeconds:F1} tokens={Tokens} " +
                    "thoughtTokens={ThoughtTokens} thoughtMs={ThoughtMs:F0} preparedMs={PreparedMs:F0} promptTokens={PromptTokens} totalMs={TotalMs:F0}",
                    reply.Clauses, reply.Fillers, reply.Unsaid, reply.HeldSeconds, reply.Tokens, reply.ThoughtTokens, reply.WholeAt * 1000 ?? -1,
                    writer.PreparedMs, writer.PromptTokens, clock.Seconds * 1000);
                if (_logger.IsEnabled(LogLevel.Debug)) _logger.LogDebug("speech.thought {Thought}", LogContent.Of(reply.Thought.Text));
                yield return writer.End(reply.Tokens, reply.WasCut, reply.ThoughtTokens);
            }

            string LanguageOf(string text) => request.Language ?? speaker.SpeechLanguageOf(text, null) ?? (text.Any(char.IsLetter) ? "en" : null);
            return SpokenTextReplyAsync(Words, speaker, speech, request.Language, ReplySpeaker.DefaultMaxLeadSeconds,
                update => voice.Add(update.Audio.Length / (double)update.AudioSampleRate), cancellationToken);
        }

        /// <summary>The same reply as text: nobody waits for its first sound, so it is thought through first.</summary>
        private async IAsyncEnumerable<ChatStreamUpdate> ThoughtThroughReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens, ModelBase model,
            SpokenThoughtPolicy policy, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await using var writer = new ThoughtWriter(this, model, session, request, policy, cancellationToken);
            SpokenThinking thinking = writer.Think();
            await writer.Thought.WaitAsync(cancellationToken).ConfigureAwait(false);
            int tokens = 0;
            bool ended = false, any = false;
            for (int attempt = 0; attempt < 2 && !any; attempt++)
                await foreach (WrittenWords written in writer.WriteAsync(thinking.Now, request.Said ?? "", mustGoOn: attempt > 0, maxTokens, cancellationToken).ConfigureAwait(false))
                {
                    tokens += written.Tokens;
                    ended = written.Ended;
                    if (written.Text.Length == 0) continue;
                    any = true;
                    yield return ChatStreamUpdate.Parsed(written.Text, null, null);
                }
            yield return writer.End(tokens, wasCut: !ended, thinking.Count);
        }

        /// <summary>
        /// Read a live conversation as far as it has come, while nobody waits for it: the user's next turn follows it, and then the requests of its
        /// reply have only that to read. Nothing for a model whose replies are not thought about while they are spoken.
        /// </summary>
        internal async Task ReadAheadAsync(ChatSession session, RealtimeReplyRequest conversation, CancellationToken cancellationToken)
        {
            long loadEpoch = _lifecycle.LoadEpoch;   // before the model; see ChatStreamWithMetricsAsync
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            if ((model as ISpokenThoughtModel)?.SpokenThought is not { } policy) return;
            List<ChatMessage> calling = null;
            if (conversation.Tools is { Count: > 0 })
                lock (session.HistoryLock)
                    calling = session.Transcripts.Augment(ChatHistoryPreparer.PrepareHistoryForInference(conversation.History, model.Config.Architecture, _logger), loadEpoch).History;
            await using var writer = new ThoughtWriter(this, model, session, conversation, policy, cancellationToken, isAhead: true, calling);
            await writer.ReadAsync(cancellationToken).ConfigureAwait(false);
        }

        /// <summary>
        /// The requests of one reply. They have the conversation in common, with its clips, which is prepared once for those that speak and once for
        /// the one that thinks (its system message is another). Each names the places at which the prefix cache keeps its state: a later
        /// clause starts from where the thought had come for the one before it, and the next turn from this one's question.
        /// </summary>
        private sealed class ThoughtWriter : IThoughtfulWriter, IAsyncDisposable
        {
            /// <summary>What a reply may still need beside its thought.</summary>
            private const int RoomForReply = 1024;

            /// <summary>A conversation as a request begins with it.</summary>
            /// <param name="Id">What its clips' embeddings are prepared for.</param>
            /// <param name="Shared">How many tokens every conversation has in common.</param>
            /// <param name="Kept">Where the other requests that go on from it leave it: after the user's speech, else before the reasoning (of which
            /// the history has none).</param>
            /// <param name="LeastKept">How many tokens a state there must spare them (<see cref="SequenceState.LeastKeptTokens"/>).</param>
            private sealed record Conversation(string Id, List<int> Tokens, IReadOnlyList<PromptMediaSpan> Clips, int Shared, int Kept, int LeastKept);

            private readonly ChatGenerationPipeline _pipeline;
            private readonly ModelBase _model;
            private readonly InferenceEngine _engine;
            private readonly SpokenThoughtPolicy _policy;
            private readonly SamplingConfig _sampling;
            private readonly string _scope;
            private readonly ILogger _logger;
            private readonly CancellationTokenSource _stop;
            private readonly Stopwatch _clock = Stopwatch.StartNew();
            private readonly List<Task> _ending = new();
            private readonly List<string> _prepared = new();
            private readonly Conversation _speaks, _thinks;
            private readonly long _window;
            private readonly int _mostThought;

            // Until the first request is submitted: it runs in one step with the question about the user's turn.
            private readonly PreparationHold _preparing;
            private int _state;
            private long _reused = -1;

            /// <param name="isAhead">There is no reply yet (<see cref="ReadAsync"/>): the user's next turn follows the conversation.</param>
            /// <param name="calling">Where the next reply may call functions, the conversation as that is written from it
            /// (<see cref="LiveReplyStreamAsync"/>): nothing thinks then, and the one without them is what the question about the user's turn
            /// stands in.</param>
            public ThoughtWriter(ChatGenerationPipeline pipeline, ModelBase model, ChatSession session, RealtimeReplyRequest request, SpokenThoughtPolicy policy,
                CancellationToken cancellationToken, bool isAhead = false, List<ChatMessage> calling = null)
            {
                _pipeline = pipeline;
                _model = model;
                _engine = pipeline.EngineOf(model);
                _preparing = new PreparationHold(_engine);
                _policy = policy;
                _logger = pipeline._logger;
                // What it says is what it thinks likeliest, unless the client wants it otherwise.
                _sampling = request.Sampling ?? SamplingConfig.Greedy;
                _scope = session.ResolveCacheScope(null);
                _stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                var asked = new List<ChatMessage> { new() { Role = "system", Content = policy.Facts } };
                asked.AddRange(request.History.Where(message => message.Role is not ("system" or "developer")));
                try
                {
                    (_speaks, _thinks) = Prepare(request.History, calling ?? asked, calling != null ? request.Tools : null, isAhead);
                }
                catch
                {
                    Forget();
                    _stop.Dispose();
                    throw;
                }
                var pool = _engine.PoolStats;
                _window = Math.Min((long)pool.totalBlocks * pool.blockSize, model.MaxContextLength > 0 ? model.MaxContextLength : int.MaxValue);
                _mostThought = (int)Math.Clamp(_window - Math.Max(_speaks.Tokens.Count, _thinks.Tokens.Count) - RoomForReply, 0, policy.MostThought);
                PreparedMs = _clock.Elapsed.TotalMilliseconds;
            }

            public double PreparedMs { get; }

            public int PromptTokens => _speaks.Tokens.Count;

            /// <summary>Ends with the thought.</summary>
            public Task Thought { get; private set; } = Task.CompletedTask;

            // ================================================================ the prompts

            /// <param name="tools">What the second may call: it does not think then.</param>
            private (Conversation Speaks, Conversation Thinks) Prepare(List<ChatMessage> spoken, List<ChatMessage> thought, List<ToolFunction> tools, bool isAhead)
            {
                int opening = Encode(_policy.Opening)[0];
                List<int> Render(List<ChatMessage> messages, bool thinks, List<ToolFunction> calls, bool generates = true)
                    => _pipeline._kvCacheRenderer.RenderToTokens(_model.Tokenizer, _model.Config.ChatTemplate, messages, _model.Config.Architecture,
                        addGenerationPrompt: generates, tools: calls, enableThinking: thinks);
                (List<int> Tokens, int Opened) Begin(List<ChatMessage> messages, bool thinks, List<ToolFunction> calls)
                {
                    if (isAhead) return (BeforeNextTurn(messages, thinks, calls), 0);
                    List<int> tokens = Render(messages, thinks, calls);
                    int reasoning = tokens.LastIndexOf(opening);
                    if (reasoning < 0) throw new InvalidOperationException($"{_model.Config.Architecture}'s prompt opens no reasoning.");
                    // The one that speaks is given its reasoning.
                    return (thinks ? tokens : tokens.GetRange(0, reasoning), tokens.Count - reasoning);
                }
                List<int> BeforeNextTurn(List<ChatMessage> messages, bool thinks, List<ToolFunction> calls)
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
                (List<int> speaks, _) = Begin(spoken, thinks: false, null);
                (List<int> thinks, int opened) = Begin(thought, thinks: tools == null, tools);
                object preparationLock = _model.MediaPreparationLock;
                GpuLockWaiters.Enter(preparationLock);
                lock (preparationLock)
                {
                    GpuLockWaiters.Exit(preparationLock);
                    _stop.Token.ThrowIfCancellationRequested();
                    return (PrepareMedia(spoken, speaks, 0, thinks: false, null, isAhead), PrepareMedia(thought, thinks, opened, thinks: tools == null, tools, isAhead));
                }
            }

            private Conversation PrepareMedia(List<ChatMessage> messages, List<int> prompt, int opened, bool thinks, List<ToolFunction> tools, bool isAhead)
            {
                string id = $"{(thinks ? "thinks" : "speaks")}-{Guid.NewGuid():N}";
                _prepared.Add(id);
                prompt = PrepareMediaPrompt(_model, _stop.Token, messages, prompt, id, _scope);
                int shared = _pipeline.ComputeSharedPrefixTokens(_model, messages, prompt, _model.Config.Architecture, tools, enableThinking: thinks);
                IReadOnlyList<PromptMediaSpan> clips = _model.MultimodalInjector.GetPreparedMediaSpans(id);
                int kept = isAhead ? prompt.Count - 1 : messages[^1].AudioPaths is { Count: > 0 } ? EndOfClips(clips) : prompt.Count - opened;
                return new Conversation(id, prompt, clips, shared, kept, isAhead ? 1 : WorthAState);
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

            /// <summary>Read both conversations as far as they have come, and leave their states for the next reply.</summary>
            public Task ReadAsync(CancellationToken cancellationToken)
            {
                Task reading = Task.WhenAll(Read(_speaks), Read(_thinks));
                _preparing.Release();
                return reading;
                async Task Read(Conversation conversation)
                {
                    using var request = new Request(this, "reads ahead", conversation, new List<int>(), mostTokens: 1, settled: 0, SamplingConfig.Greedy, new Silence(), cancellationToken);
                    await request.EndedAsync().WaitAsync(cancellationToken).ConfigureAwait(false);
                }
            }

            public SpokenThinking Think()
            {
                var thinking = new SpokenThinking();
                Thought = Task.Run(() => ThinkAsync(thinking, _stop.Token));
                return thinking;
            }

            private async Task ThinkAsync(SpokenThinking thinking, CancellationToken cancellationToken)
            {
                try
                {
                    int closing = Encode(_policy.ClosingToken)[0];
                    if (_mostThought == 0) return;
                    using (var request = new Request(this, "thinks", _thinks, new List<int>(), _mostThought, settled: 0, SamplingConfig.Greedy, null, cancellationToken))
                    {
                        _preparing.Release();
                        await foreach (int token in request.Tokens.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                        {
                            if (token == closing) return;
                            thinking.Add(token, request.Text(token));
                        }
                    }
                    thinking.End(await ConcludeAsync(thinking.Now, closing, cancellationToken).ConfigureAwait(false));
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
            private async Task<string> ConcludeAsync(SpokenThought thought, int closing, CancellationToken cancellationToken)
            {
                List<int> asked = new(thought.Tokens);
                asked.AddRange(Encode(thought.Rest + _policy.OutOfBudget));
                var conclusion = new StringBuilder();
                using (var request = new Request(this, "concludes", _thinks, asked, _policy.ConclusionTokens, settled: 0, SamplingConfig.Greedy, null, cancellationToken))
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
                    _sampling, mustGoOn ? new NotOverYet(_model.Tokenizer) : null, cancellationToken);
                _preparing.Release();
                await foreach (int token in request.Tokens.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                {
                    if (settled > 0) _state = settled;
                    yield return new WrittenWords(request.Text(token), 1, Ended: false);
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
                private readonly List<byte> _bytes = new();
                private readonly string _kind;
                private readonly double _beganMs;

                /// <param name="settled">Where in <paramref name="after"/> a state is kept for the next clause, or 0.</param>
                public Request(ThoughtWriter writer, string kind, Conversation conversation, List<int> after, int mostTokens, int settled, SamplingConfig sampling,
                    ISequenceStepDriver driver, CancellationToken cancellationToken)
                {
                    _writer = writer;
                    _kind = kind;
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
                            mediaSpans: conversation.Clips, cacheBreakpoints: Breakpoints(conversation.Shared, conversation.Kept, settled > 0 ? conversation.Tokens.Count + settled : 0),
                            sharedPrefixTokens: conversation.Shared, cacheScope: writer._scope)
                        {
                            StepDriver = driver,
                            // (No limit but the window's: its room is reserved as it writes.)
                            OpenEndedGeneration = ServerHostingOptions.IsUnbounded(mostTokens),
                            KeptPrefixTokens = conversation.Kept,
                            LeastKeptTokens = conversation.LeastKept,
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
                public string Text(int token)
                {
                    ITokenizer tokenizer = _writer._model.Tokenizer;
                    if (tokenizer is ISpecialTokenVocabulary vocabulary && vocabulary.SpecialTokenIds.Contains(token)) return "";
                    tokenizer.AppendTokenBytes(token, _bytes);
                    int whole = FindValidUtf8Length(_bytes);
                    string text = Encoding.UTF8.GetString(CollectionsMarshal.AsSpan(_bytes)[..whole]);
                    _bytes.RemoveRange(0, whole);
                    return text;
                }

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

            /// <summary>Keeps a reply from ending with its first token.</summary>
            private sealed class NotOverYet : ISequenceStepDriver
            {
                private readonly ITokenizer _tokenizer;
                private bool _begun;

                public NotOverYet(ITokenizer tokenizer) => _tokenizer = tokenizer;

                public bool NextNeedsLogits => true;

                public bool NextNeedsHidden => false;

                public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken)
                {
                    if (!_begun)
                        foreach (int end in _tokenizer.EosTokenIds)
                            if ((uint)end < (uint)logits.Length) logits[end] = float.NegativeInfinity;
                    _begun = true;
                    int token = drawToken();
                    return _tokenizer.IsEos(token) ? DriverSlot.Stop() : DriverSlot.Text(token);
                }

                public void Dispose() { }
            }
        }
    }
}
