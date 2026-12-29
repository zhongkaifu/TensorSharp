// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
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
            var model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            if (model is not ISpokenTurnModel { JudgesSpokenTurns: true } judge)
                throw new NotSupportedException($"The loaded model ({model.Config.Architecture}) does not judge whether its user has finished speaking.");
            InferenceEngine engine = EngineOf(model);
            SpokenTurnQuestion question = judge.AskAboutSpokenTurn(language, lastReply);
            using var driver = new SpokenTurnDriver(question);
            await AskAboutSpeechAsync(model, engine, "turn", new[] { (new List<ChatMessage> { Spoken(question.Text, clipPath) }, (ISequenceStepDriver)driver) },
                maxNewTokens: 1, cancellationToken).ConfigureAwait(false);
            SpokenTurnState state = driver.Answer ?? throw new OperationCanceledException("The question about the user's turn was not answered.");
            _logger.LogDebug("speech.turn finished={Finished:F2} backchannel={Backchannel:F2}", state.Finished, state.Backchannel);
            return state;
        }

        private InferenceEngine EngineOf(ModelBase model)
            => _engineHost.TryGetEngine() ?? throw (model.IsRetiring ? new ModelUnloadedException()
                : new InvalidOperationException("The continuous-batching engine is unavailable for this model."));

        private static ChatMessage Spoken(string text, string clipPath) => new() { Role = "user", Content = text ?? "", AudioPaths = new List<string> { clipPath } };

        /// <summary>
        /// Requests of their own about clips of speech, batched with every other one: each is a prompt, and the driver that makes its
        /// answer from what the model has to say to it. Of theirs the prefix cache keeps their system prompt at most, which
        /// conversations have too: they start from its state.
        /// </summary>
        private async Task AskAboutSpeechAsync(ModelBase model, InferenceEngine engine, string kind,
            IReadOnlyList<(List<ChatMessage> Prompt, ISequenceStepDriver Driver)> questions, int maxNewTokens, CancellationToken cancellationToken)
        {
            var clock = Stopwatch.StartNew();
            var asked = new List<SequenceState>();
            var prepared = new List<string>();
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var running = new List<Task<InferenceCompletion>>();
            try
            {
                using (var preparing = new PreparationHold(engine))
                {
                    object preparationLock = model.MediaPreparationLock;
                    foreach ((List<ChatMessage> messages, ISequenceStepDriver driver) in questions)
                    {
                        string requestId = $"{kind}-{Guid.NewGuid():N}";
                        List<int> prompt = _kvCacheRenderer.RenderToTokens(model.Tokenizer, model.Config.ChatTemplate, messages,
                            model.Config.Architecture, addGenerationPrompt: true, tools: null, enableThinking: false);
                        GpuLockWaiters.Enter(preparationLock);
                        lock (preparationLock)
                        {
                            GpuLockWaiters.Exit(preparationLock);
                            cancellationToken.ThrowIfCancellationRequested();
                            prepared.Add(requestId);
                            prompt = PrepareMediaPrompt(model, cancellationToken, messages, prompt, requestId);
                            int shared = ComputeSharedPrefixTokens(model, messages, prompt, model.Config.Architecture, tools: null, enableThinking: false);
                            asked.Add(new SequenceState(requestId, prompt, maxNewTokens, engine.PoolStats.blockSize, SamplingConfig.Greedy,
                                mediaSpans: model.MultimodalInjector.GetPreparedMediaSpans(requestId),
                                cacheBreakpoints: shared > 0 ? new[] { shared } : Array.Empty<int>(), sharedPrefixTokens: shared)
                            {
                                StepDriver = driver,
                            });
                        }
                    }
                }
                double preparedMs = clock.Elapsed.TotalMilliseconds;
                try
                {
                    // Together, so that they run in the same steps.
                    foreach (SequenceState sequence in asked) running.Add(engine.SubmitRequest(sequence, stop.Token).Completion);
                }
                catch (ObjectDisposedException ex) when (model.IsRetiring || cancellationToken.IsCancellationRequested)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    throw new ModelUnloadedException(ex);
                }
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
