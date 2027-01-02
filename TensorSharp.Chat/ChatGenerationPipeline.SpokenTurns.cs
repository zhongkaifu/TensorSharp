// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Server
{
    internal sealed partial class ChatGenerationPipeline
    {
        /// <summary>
        /// What the loaded model makes of the user's turn, having heard <paramref name="clipPath"/> (their speech so far) after it
        /// said <paramref name="lastReply"/>: a prompt of its own on the engine, batched with every other request, which ends with
        /// its answer in the prompt's logits (<see cref="SpokenTurnDriver"/>). It leaves nothing in the prefix cache.
        /// </summary>
        internal async Task<SpokenTurnState> JudgeSpokenTurnAsync(string clipPath, string language, string lastReply, CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrEmpty(clipPath);
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            SpokenTurnQuestion question = JudgeOf(model).AskAboutSpokenTurn(language, lastReply);
            return await AskAboutTurnAsync(model, question, new List<ChatMessage> { Spoken(question.Text, clipPath) }, scope: null, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>
        /// The same, asked within the conversation (<see cref="ISpokenTurnModel.AskWithinConversation"/>) of a reply that <paramref name="session"/>
        /// has begun to what the user had said so far, which <paramref name="clipPath"/> may have more of. The model reads what the two have in
        /// common once: whichever request comes first leaves its state for the other.
        /// </summary>
        internal async Task<SpokenTurnState> JudgeSpokenTurnAsync(ChatSession session, List<ChatMessage> conversation, string clipPath, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(session);
            ArgumentException.ThrowIfNullOrEmpty(clipPath);
            if (conversation is not [.., { Role: "user", AudioPaths: [_] }]) throw new ArgumentException("the user's speech ends the conversation", nameof(conversation));
            ModelBase model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            SpokenTurnQuestion question = JudgeOf(model).AskWithinConversation()
                ?? throw new NotSupportedException($"The loaded model ({model.Config.Architecture}) is not asked about a turn within a conversation.");
            ChatMessage asking = Spoken(question.Text, clipPath);
            asking.ImagePaths = conversation[^1].ImagePaths;
            var asked = new List<ChatMessage>(conversation) { [^1] = asking };
            return await AskAboutTurnAsync(model, question, asked, session.ResolveCacheScopeOf(ChatSession.SpeakingLine), cancellationToken,
                sharesClip: clipPath == conversation[^1].AudioPaths[0]).ConfigureAwait(false);
        }

        private static ISpokenTurnModel JudgeOf(ModelBase model) => model is ISpokenTurnModel { JudgesSpokenTurns: true } judge ? judge
            : throw new NotSupportedException($"The loaded model ({model.Config.Architecture}) does not judge whether its user has finished speaking.");

        private async Task<SpokenTurnState> AskAboutTurnAsync(ModelBase model, SpokenTurnQuestion question, List<ChatMessage> prompt, string scope,
            CancellationToken cancellationToken, bool sharesClip = false)
        {
            using var driver = new SpokenTurnDriver(question);
            await AskAboutSpeechAsync(model, EngineOf(model), "turn", new[] { (prompt, (ISequenceStepDriver)driver) }, maxNewTokens: 1, cancellationToken, scope, sharesClip)
                .ConfigureAwait(false);
            SpokenTurnState state = driver.Answer ?? throw new OperationCanceledException("The question about the user's turn was not answered.");
            _logger.LogDebug("speech.turn finished={Finished:F2} backchannel={Backchannel:F2}", state.Finished, state.Backchannel);
            return state;
        }

        private InferenceEngine EngineOf(ModelBase model)
            => _engineHost.TryGetEngine() ?? throw (model.IsRetiring ? new ModelUnloadedException()
                : new InvalidOperationException("The continuous-batching engine is unavailable for this model."));

        /// <summary>Fewer tokens than this that the requests of a turn have in common are read by each of them rather than kept as a state, which takes
        /// a step of its own: a prompt step of 17 to 64 rows takes a Mac the same time (Sophon-Realtime v2 on an M5 Pro: 0.15 to 0.17 s, and then a
        /// millisecond a row), and the requests run in one.</summary>
        private const int WorthAState = 64;

        /// <summary>Where the last clip of a prompt ends, or 0: it has none.</summary>
        private static int EndOfClips(IReadOnlyList<PromptMediaSpan> clips) => clips is { Count: > 0 } ? clips[^1].End : 0;

        private static int[] Breakpoints(params int[] lengths) => lengths.Where(length => length > 0).Distinct().ToArray();

        private static ChatMessage Spoken(string text, string clipPath) => new() { Role = "user", Content = text ?? "", AudioPaths = new List<string> { clipPath } };

        /// <summary>
        /// Requests of their own about clips of speech, batched with every other one: each is a prompt, and the driver that makes its
        /// answer from what the model has to say to it. Of theirs the prefix cache keeps their system prompt at most, which
        /// conversations have too: they start from its state.
        /// </summary>
        /// <param name="scope">Whose conversation the prompts are of, or null: each stands by itself.</param>
        /// <param name="sharesClip">Another request of that conversation begins with the prompt up to the end of its last clip.</param>
        /// <param name="begins">What the answers begin with (tokens), which the model goes on from, or null.</param>
        /// <param name="isAhead">Nobody waits for the answers yet: what anybody does wait for goes first.</param>
        private async Task AskAboutSpeechAsync(ModelBase model, InferenceEngine engine, string kind,
            IReadOnlyList<(List<ChatMessage> Prompt, ISequenceStepDriver Driver)> questions, int maxNewTokens, CancellationToken cancellationToken, string scope = null,
            bool sharesClip = false, IReadOnlyList<int> begins = null, bool isAhead = false)
        {
            var clock = Stopwatch.StartNew();
            var asked = new List<SequenceState>();
            var prepared = new List<string>();
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var running = new List<Task<InferenceCompletion>>();
            // Until they are submitted: they run in the same steps, and with the reply that is begun meanwhile.
            using PreparationHold preparing = isAhead ? null : new PreparationHold(engine, isLive: true);
            try
            {
                await MayEncodeAsync(model, cancellationToken).ConfigureAwait(false);
                object preparationLock = model.MediaPreparationLock;
                foreach ((List<ChatMessage> messages, ISequenceStepDriver driver) in questions)
                {
                    string requestId = $"{kind}-{Guid.NewGuid():N}";
                    List<int> prompt = _kvCacheRenderer.RenderToTokens(model.Tokenizer, model.Config.ChatTemplate, messages,
                        model.Config.Architecture, addGenerationPrompt: true, tools: null, enableThinking: false);
                    if (begins != null) prompt.AddRange(begins);
                    GpuLockWaiters.Enter(preparationLock);
                    lock (preparationLock)
                    {
                        GpuLockWaiters.Exit(preparationLock);
                        cancellationToken.ThrowIfCancellationRequested();
                        prepared.Add(requestId);
                        prompt = PrepareMediaPrompt(model, cancellationToken, messages, prompt, requestId, scope);
                        int shared = ComputeSharedPrefixTokens(model, messages, prompt, model.Config.Architecture, tools: null, enableThinking: false);
                        IReadOnlyList<PromptMediaSpan> clips = model.MultimodalInjector.GetPreparedMediaSpans(requestId);
                        int kept = sharesClip ? EndOfClips(clips) : 0;
                        asked.Add(new SequenceState(requestId, prompt, maxNewTokens, engine.PoolStats.blockSize, SamplingConfig.Greedy, mediaSpans: clips,
                            cacheBreakpoints: Breakpoints(shared, kept), sharedPrefixTokens: shared, cacheScope: scope)
                        {
                            StepDriver = driver,
                            KeptPrefixTokens = kept,
                            LeastKeptTokens = WorthAState,
                            IsLive = true,
                            Priority = isAhead ? AheadPriority : LivePriority,
                            // (A reply waits for all of a short answer, and for no part of a transcript.)
                            UrgentTokens = maxNewTokens <= SpokenLanguageDriver.MostTokens ? maxNewTokens : 0,
                        });
                    }
                }
                double preparedMs = clock.Elapsed.TotalMilliseconds;
                try
                {
                    foreach (SequenceState sequence in asked) running.Add(engine.SubmitRequest(sequence, stop.Token).Completion);
                }
                catch (ObjectDisposedException ex) when (model.IsRetiring || cancellationToken.IsCancellationRequested)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    throw new ModelUnloadedException(ex);
                }
                preparing?.Release();
                InferenceCompletion[] ended = await Task.WhenAll(running).ConfigureAwait(false);
                cancellationToken.ThrowIfCancellationRequested();
                if (Array.Exists(ended, end => end.Status == SequenceStatus.FinishedAborted))
                    throw model.IsRetiring ? new ModelUnloadedException() : new OperationCanceledException("The engine ended a request before it was answered.");
                if (_logger.IsEnabled(LogLevel.Debug))
                    _logger.LogDebug("speech.{Kind} promptTokens={PromptTokens} reusedTokens={ReusedTokens} preparedMs={PreparedMs:F0} totalMs={TotalMs:F0}",
                        kind, string.Join('/', asked.ConvertAll(sequence => sequence.PromptTokens.Count)), string.Join('/', asked.ConvertAll(sequence => sequence.PrefixCacheReusedTokens)),
                        preparedMs, clock.Elapsed.TotalMilliseconds);
            }
            finally
            {
                if (running.Exists(request => !request.IsCompleted))
                {
                    stop.Cancel();
                    await Task.WhenAny(Task.WhenAll(running)).ConfigureAwait(false);
                }
                foreach (string requestId in prepared) model.MultimodalInjector.ClearPreparedPromptState(requestId);
            }
        }
    }
}
