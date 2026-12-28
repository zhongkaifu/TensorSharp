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
            var engine = _engineHost.TryGetEngine();
            if (engine == null)
            {
                if (model.IsRetiring) throw new ModelUnloadedException();
                throw new InvalidOperationException("The continuous-batching engine is unavailable for this model.");
            }

            var clock = Stopwatch.StartNew();
            SpokenTurnQuestion question = judge.AskAboutSpokenTurn(language, lastReply);
            var message = new List<ChatMessage> { new() { Role = "user", Content = question.Text, AudioPaths = new List<string> { clipPath } } };
            string requestId = $"turn-{Guid.NewGuid():N}";
            bool prepared = false;
            try
            {
                List<int> prompt = _kvCacheRenderer.RenderToTokens(model.Tokenizer, model.Config.ChatTemplate, message,
                    model.Config.Architecture, addGenerationPrompt: true, tools: null, enableThinking: false);
                IReadOnlyList<PromptMediaSpan> spans;
                using (var preparing = new PreparationHold(engine))
                {
                    object preparationLock = model.MediaPreparationLock;
                    GpuLockWaiters.Enter(preparationLock);
                    lock (preparationLock)
                    {
                        GpuLockWaiters.Exit(preparationLock);
                        cancellationToken.ThrowIfCancellationRequested();
                        prepared = true;
                        prompt = PrepareMediaPrompt(model, cancellationToken, message, prompt, requestId);
                        spans = model.MultimodalInjector.GetPreparedMediaSpans(requestId);
                    }
                }
                double preparedMs = clock.Elapsed.TotalMilliseconds;

                using var driver = new SpokenTurnDriver(question);
                var seq = new SequenceState(requestId, prompt, maxNewTokens: 1, engine.PoolStats.blockSize, SamplingConfig.Greedy,
                    mediaSpans: spans, cacheBreakpoints: Array.Empty<int>())
                {
                    StepDriver = driver,
                };
                InferenceRequestHandle handle;
                try
                {
                    handle = engine.SubmitRequest(seq, cancellationToken);
                }
                catch (ObjectDisposedException ex) when (model.IsRetiring || cancellationToken.IsCancellationRequested)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    throw new ModelUnloadedException(ex);
                }
                await handle.Completion.ConfigureAwait(false);
                SpokenTurnState state = driver.Answer ?? throw new OperationCanceledException(cancellationToken);
                if (_logger.IsEnabled(LogLevel.Debug))
                    _logger.LogDebug("speech.turn promptTokens={PromptTokens} finished={Finished:F2} backchannel={Backchannel:F2} preparedMs={PreparedMs:F0} totalMs={TotalMs:F0}",
                        prompt.Count, state.Finished, state.Backchannel, preparedMs, clock.Elapsed.TotalMilliseconds);
                return state;
            }
            finally
            {
                if (prepared) model.MultimodalInjector.ClearPreparedPromptState(requestId);
            }
        }
    }
}
