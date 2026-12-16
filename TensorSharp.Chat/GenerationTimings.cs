// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Server
{
    /// <summary>
    /// One generation's timings as the engine served it, in the shape llama.cpp's server and Magnitude report as
    /// <c>timings</c> (OpenAI chat completions streamed with <c>timings_per_token</c>). Wall-clock times on the engine's
    /// clock, the way Magnitude's scheduler measures them (scheduler/src/owner.rs <c>RequestClock</c>): the prompt from the
    /// request's first scheduled step to its first streamed token, the decode from that token to the last one streamed.
    /// The decode rate counts the tokens after the first (the prompt's step produces the first), as Magnitude's
    /// <c>timing_values</c> does: <c>predicted_per_second = (predicted_n - 1) / predicted_ms</c>.
    /// </summary>
    /// <param name="CachedPromptTokens">Prompt tokens served from the prefix cache (<c>cache_n</c>).</param>
    /// <param name="PromptTokens">Prompt tokens the engine computed (<c>prompt_n</c>): the prompt less the cached ones.</param>
    /// <param name="PromptMs">First scheduled step to first streamed token (<c>prompt_ms</c>).</param>
    /// <param name="TimeToFirstTokenMs">The request's start in the chat pipeline to its first streamed token.</param>
    /// <param name="PredictedTokens">Tokens generated (<c>predicted_n</c>, the usage's completion tokens).</param>
    /// <param name="PredictedMs">First streamed token to last streamed token (<c>predicted_ms</c>).</param>
    /// <param name="DraftTokens">Tokens drafted, when the request speculated; else null.</param>
    /// <param name="AcceptedDraftTokens">Drafted tokens accepted, when the request speculated; else null.</param>
    public sealed record GenerationTimings(
        int CachedPromptTokens,
        int PromptTokens,
        double PromptMs,
        double TimeToFirstTokenMs,
        int PredictedTokens,
        double PredictedMs,
        long? DraftTokens,
        long? AcceptedDraftTokens)
    {
        /// <summary>Milliseconds a prompt token and prompt tokens a second; both 0 when nothing was computed.</summary>
        public (double PerTokenMs, double PerSecond) PromptRate => Throughput(PromptTokens, PromptMs);

        /// <summary>Milliseconds a decoded token and decoded tokens a second, over the tokens after the first; both 0 for
        /// a reply of one token.</summary>
        public (double PerTokenMs, double PerSecond) PredictedRate => Throughput(Math.Max(0, PredictedTokens - 1), PredictedMs);

        /// <summary>The timings of a finished engine request; null when there is no completion to read them from.</summary>
        internal static GenerationTimings Of(InferenceCompletion completion, SequenceState seq, DateTime requestStartUtc,
            int promptTokens, int cachedPromptTokens, int generatedTokens)
        {
            if (completion == null || seq == null)
                return null;
            DateTime? first = completion.FirstTokenStreamedAt;
            DateTime? last = completion.LastTokenStreamedAt;
            DateTime? scheduled = seq.FirstScheduledAt;
            SpeculationStats spec = seq.SpecStats;
            bool drafted = spec is { TokensDrafted: > 0 };
            return new GenerationTimings(
                CachedPromptTokens: cachedPromptTokens,
                PromptTokens: Math.Max(0, promptTokens - cachedPromptTokens),
                PromptMs: first.HasValue && scheduled.HasValue ? Math.Max(0, (first.Value - scheduled.Value).TotalMilliseconds) : 0,
                TimeToFirstTokenMs: first.HasValue ? Math.Max(0, (first.Value - requestStartUtc).TotalMilliseconds) : 0,
                PredictedTokens: generatedTokens,
                PredictedMs: first.HasValue && last.HasValue ? Math.Max(0, (last.Value - first.Value).TotalMilliseconds) : 0,
                DraftTokens: drafted ? spec.TokensDrafted : null,
                AcceptedDraftTokens: drafted ? spec.TokensAccepted : null);
        }

        private static (double, double) Throughput(int tokens, double ms)
            => tokens <= 0 || ms <= 0 ? (0, 0) : (ms / tokens, tokens * 1000.0 / ms);
    }
}
