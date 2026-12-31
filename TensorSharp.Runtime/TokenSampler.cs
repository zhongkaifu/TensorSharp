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
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Token sampler supporting temperature, top-k, top-p (nucleus), min-p,
    /// repetition/presence/frequency penalties, and stop sequences.
    /// </summary>
    public sealed class TokenSampler
    {
        private readonly SamplingConfig _config;
        // The reply's random numbers: its seed, and those of the token being drawn, which its place in the reply gives (DrawNoise).
        private readonly ulong _seed;
        private DrawNoise _noise;
        private long _unplaced;   // the draws made for a caller that keeps no history: their places
        private float[]? _scoreBuffer;
        private int[]? _indexBuffer;
        // Reused top-k heap. Sized k (typically 20-40), so this is only about
        // dropping one small allocation per sampled token, but the sampler runs
        // once per token for the life of the process.
        private int[]? _heapBuffer;
        private readonly Dictionary<int, int> _penaltyCounts = new();
        private int[]? _penaltyTokenBuffer;
        private float[]? _penaltyOriginalBuffer;
        private int _thinkingScanned;
        private int _thinkingLastScannedToken = -1;
        private int _thinkingClosedAt = -1;
        private int _thinkingCloseRequestedAt = -1;
        // Channel state derived from committed history (see ScanThinkingHistory).
        private bool _thinkingScanStarted;
        private bool _channelOpen;
        private int _channelStart;
        private MessageThinkingTokenBudget.Tracker? _messageThinkingTracker;
        internal bool MessageThinkingBudgetExhausted => _messageThinkingTracker?.Exhausted == true;
        /// <summary>A protocol whose reasoning is a message of its own: this sampler has begun or finished a
        /// transition to the answer (<see cref="MessageThinkingTokenBudget"/>), rather than the model turning to it.</summary>
        internal bool ReasoningTransitionForced => _messageThinkingTracker?.TransitionForced == true;
        internal bool MessageThinkingBudgetExhaustedAt(int observedOutputCount) =>
            _messageThinkingTracker?.ExhaustedAt(observedOutputCount) == true;

        public TokenSampler(SamplingConfig config)
        {
            _config = config ?? SamplingConfig.Default;
            _seed = DrawNoise.Mix(config?.Seed >= 0 ? (ulong)config.Seed : unchecked((ulong)Random.Shared.NextInt64(long.MinValue, long.MaxValue)));
            // A sampled draw reads every mask: build each one while the forward runs (GrammarConstraint.PrefetchMasks).
            // A greedy draw usually needs none (Draw), nor does one that is made first and checked.
            if (_config.Grammar is { ChecksDraws: false } && _config.Temperature > 0f)
                _config.Grammar.PrefetchMasks = true;
        }

        /// <summary>Greedy draws under a grammar that took the unmasked first largest because the grammar keeps it
        /// (<see cref="Grammar.GrammarConstraint.KeepsLogit"/>), without building the mask; and those that masked the row.</summary>
        internal int GrammarGreedyKept { get; private set; }
        internal int GrammarGreedyMasked { get; private set; }

        /// <summary>Sampled draws under a grammar that checks them (<see cref="Grammar.GrammarConstraint.ChecksDraws"/>): those
        /// it kept, and those it refused, drawn again from the masked row.</summary>
        internal int GrammarSampledKept { get; private set; }
        internal int GrammarSampledMasked { get; private set; }

        /// <summary>
        /// Sample a token from the logits array, applying all configured transformations.
        /// </summary>
        /// <param name="logits">Raw logits from the model (vocabSize elements).</param>
        /// <param name="generatedTokenIds">Previously generated token ids for penalty computation.</param>
        /// <returns>Selected token id.</returns>
        /// <summary>True when, for any step that already has at least one
        /// generated token, <see cref="Sample"/> reduces to a plain first-max
        /// argmax over the raw logits after checking TryGetForcedThinkingToken:
        /// greedy temperature, no penalties, and no grammar with a part in the next
        /// draw (one the reply brings in itself has none until then, so the answer
        /// can change from one token to the next: see <see cref="GreedyTokens"/>). The engine checks that
        /// forced-token override before consuming a device-side argmax, so
        /// ordinary greedy decoding need not materialize host logits.</summary>
        internal bool IsPlainGreedyArgmax =>
            IsGreedyArgmaxOverSuppressed && SuppressedTokens is not { Count: > 0 };

        /// <summary><see cref="IsPlainGreedyArgmax"/> but for <see cref="SuppressedTokens"/>: a first-max argmax over the
        /// raw logits with the suppressed tokens' set to -inf (a device pick that suppresses the same tokens may serve).</summary>
        internal bool IsGreedyArgmaxOverSuppressed =>
            _config.Temperature <= 0f && _config.Grammar is null or { ChecksDraws: true, IsIdle: true } && !HasPenalties()
            && _config.ThinkingBudget?.SuppressUnopenedEnd != true;

        /// <summary>
        /// How many of <paramref name="tokens"/>, the next of the reply in order, a step may forward that picks each row's
        /// token on the device: a token that brings the request's grammar in needs its row's logits
        /// (<see cref="Grammar.GrammarConstraint.CountIdle"/>), so neither it nor what follows is counted. All of them
        /// without such a grammar.
        /// </summary>
        internal int GreedyTokens(ReadOnlySpan<int> tokens) => _config.Grammar?.CountIdle(tokens) ?? tokens.Length;

        /// <summary>Tokens never drawn: their logits are set to -inf before every other stage (a model's
        /// <c>IReplyTokenPolicy</c>: media placeholders, speech switches). Null or empty for none. A sampler with some is not
        /// a plain argmax, so a device-side greedy pick (which cannot see them) is not used for it.</summary>
        public IReadOnlyList<int>? SuppressedTokens { get; init; }

        public int Sample(float[] logits, IList<int>? generatedTokenIds = null)
        {
            // The length is read first, so a null array fails as it always has.
            var row = new Span<float>(logits, 0, logits.Length);
            return CloseInsteadOfStop(generatedTokenIds, Draw(row, generatedTokenIds));
        }

        /// <summary>
        /// <see cref="Sample"/> of one row of a larger buffer, drawn where it lies: the draw may write the row (a masked
        /// token, as <see cref="Sample"/> writes its array), so the caller hands over a row nothing reads afterwards. The
        /// same draw as <see cref="Sample"/> over a copy of the row: a batched verify's rows each went through a
        /// vocab-sized copy (248,320 floats of Qwen3.8) before their draw.
        /// </summary>
        internal int SampleRow(Span<float> logits, IList<int>? generatedTokenIds)
            => CloseInsteadOfStop(generatedTokenIds, Draw(logits, generatedTokenIds));

        /// <summary>The noise and the temperature of the draws of the reply's tokens from <paramref name="place"/> on, for a drafter to
        /// propose under; none where the request's draws are greedy.</summary>
        internal NextDraws DrawsFrom(long place) => _config.Temperature > 0f ? new NextDraws(_seed, place, _config.Temperature) : default;

        private int Draw(Span<float> logits, IList<int>? generatedTokenIds)
        {
            int vocabSize = logits.Length;
            _noise = new DrawNoise(_seed, generatedTokenIds?.Count ?? _unplaced++);

            if (TryGetForcedThinkingToken(generatedTokenIds, out int thinkingEnd))
            {
                if (thinkingEnd >= vocabSize)
                    throw new InvalidOperationException("Thinking end token is outside the model vocabulary.");
                return thinkingEnd;
            }

            var suppressed = SuppressedTokens;
            if (suppressed != null)
                foreach (int id in suppressed)
                    if ((uint)id < (uint)vocabSize) logits[id] = float.NegativeInfinity;

            // A close with no open channel is masked (see ThinkingTokenBudget).
            // TryGetForcedThinkingToken has just brought the channel state up to date.
            var channelPolicy = _config.ThinkingBudget;
            if (channelPolicy is { SuppressUnopenedEnd: true } && !_channelOpen
                && channelPolicy.EndTokenId < vocabSize)
                logits[channelPolicy.EndTokenId] = float.NegativeInfinity;

            // Grammar-constrained decoding. Applied FIRST and by rewriting the
            // logits themselves, so every downstream stage — penalties, top-k,
            // top-p, min-p, temperature, and the greedy shortcut below — can only
            // ever see legal tokens. Filtering afterwards would not be equivalent:
            // top-p would compute its nucleus over a distribution including
            // tokens that cannot be emitted, and could leave nothing behind.
            var allow = _config.FirstTokenAllowList;
            bool firstTokenAllowed = allow != null && allow.Count > 0
                && (generatedTokenIds == null || generatedTokenIds.Count == 0);
            var grammar = _config.Grammar;
            if (grammar is { IsIdle: false })
            {
                bool allowEos = grammar.IsComplete;
                // A greedy draw is the first largest of the masked logits. The mask only lowers logits, so when the
                // first largest of the unmasked ones is a token the grammar keeps, it is that draw too: one token's
                // check replaces building the mask (a whole-trie walk on every grammar state the request reaches
                // first). Penalties change the same logits on both sides, finite ones keep a masked -inf at -inf, and
                // a NaN first largest (a leading NaN) leaves the masked draw to the mask. Otherwise mask and draw.
                if (_config.Temperature <= 0f && !firstTokenAllowed && PenaltiesFinite())
                {
                    int pick = GreedyPick(logits, generatedTokenIds);
                    if (!float.IsNaN(logits[pick]) && grammar.KeepsLogit(pick, vocabSize, allowEos))
                    {
                        GrammarGreedyKept++;
                        return pick;
                    }
                    GrammarGreedyMasked++;
                }
                // A grammar the reply brought in itself (a tool call): the draw is made as without it and checked, and
                // only a refused token costs a mask and a second draw (llama.cpp's common_sampler_sample).
                else if (grammar.ChecksDraws && _config.Temperature > 0f && !firstTokenAllowed)
                {
                    int drawn = DrawFromChain(logits, generatedTokenIds);
                    if (grammar.KeepsLogit(drawn, vocabSize, allowEos))
                    {
                        GrammarSampledKept++;
                        return drawn;
                    }
                    GrammarSampledMasked++;
                    _noise = _noise.Again;
                }
                grammar.ApplyMask(logits, allowEos);
            }

            // First-token constraint (structured output): pick the most probable
            // of the allowed ids. Applies only before anything has been generated;
            // later tokens sample normally.
            if (firstTokenAllowed)
            {
                int best = -1;
                foreach (int id in allow)
                {
                    if (id < 0 || id >= vocabSize) continue;
                    if (best < 0 || logits[id] > logits[best]) best = id;
                }
                if (best >= 0)
                    return best;
            }

            // Greedy (temperature <= 0) reduces to an argmax over the penalized
            // logits — top-k / top-p / min-p are never applied on this branch.
            // Penalties only adjust the handful of distinct already-generated
            // tokens, so compute it allocation-free: a plain argmax when there is
            // nothing to penalize, otherwise penalize just those positions in
            // place, take the argmax, and restore the caller's buffer. This is
            // bit-identical to the full-vocab copy path below but avoids a
            // per-token vocab-sized allocation + memcpy (~250k floats per token
            // at this vocab size — pure waste on the hot decode path).
            if (_config.Temperature <= 0f)
                return GreedyPick(logits, generatedTokenIds);

            return DrawFromChain(logits, generatedTokenIds);
        }

        /// <summary>A sampled draw (temperature above 0) over <paramref name="logits"/>, which stay as they are.</summary>
        private int DrawFromChain(Span<float> logits, IList<int>? generatedTokenIds)
        {
            int vocabSize = logits.Length;
            // Non-greedy: work on a copy to avoid mutating the caller's buffer.
            float[] scores = _scoreBuffer != null && _scoreBuffer.Length == vocabSize
                ? _scoreBuffer
                : (_scoreBuffer = new float[vocabSize]);
            logits.CopyTo(scores);

            ApplyPenalties(scores, generatedTokenIds);

            // Match llama.cpp's default sampler chain exactly: penalties ->
            // top-k -> top-p -> min-p -> temperature -> distribution.  In
            // particular, top-p must normalize the already top-k-truncated set;
            // normalizing the full vocabulary first changes the nucleus and does
            // a needless vocab-sized exp/softmax on every generated token.
            int[]? candidates = null;
            if (_config.TopK <= 0 || _config.TopK >= vocabSize)
            {
                if (_config.TopP >= 1.0f && _config.MinP <= 0f) return DrawFromWholeRow(scores);
                candidates = BestOfWholeRow(scores);
            }
            candidates ??= ApplyTopP(scores, ApplyTopK(scores));
            candidates = ApplyMinP(scores, candidates);
            ApplyTemperature(scores, candidates, _config.Temperature);

            return SampleFromCandidates(scores, candidates);
        }

        /// <summary>
        /// Apply the same decision to host sampling and pending device argmax
        /// tokens. Peeking never commits a token: only committed output history
        /// advances this scan, and a rollback causes it to be reconstructed.
        /// </summary>
        internal bool TryGetForcedThinkingToken(IList<int>? tokens, out int token)
        {
            token = -1;
            if (_config.MessageThinkingBudget is { } messageBudget)
                return (_messageThinkingTracker ??= messageBudget.CreateTracker()).TryGetForcedToken(
                    tokens, _config.Grammar?.IsActive == true, out token);
            var budget = _config.ThinkingBudget;
            if (budget == null) return false;
            int count = tokens?.Count ?? 0;
            ScanThinkingHistory(tokens, count, budget);

            // An active answer grammar must never be bypassed. A thinking
            // request installs its grammar with delayed activation instead.
            if (!_channelOpen || _config.Grammar?.IsActive == true)
                return false;
            long closingFrom;
            if (_thinkingCloseRequestedAt >= 0)
            {
                closingFrom = _thinkingCloseRequestedAt;
            }
            else
            {
                long inChannel = count - _channelStart;
                if (inChannel < budget.TokenLimit)
                    return false;
                if (budget.CloseAtBoundary != null && inChannel < 2L * budget.TokenLimit
                    && !(inChannel > 0 && budget.CloseAtBoundary(tokens![count - 1])))
                    return false;
                // Where the close began follows from the history alone, so a rollback into the
                // closing text resumes it instead of starting it again. A boundary close has no
                // text (it caps an unrequested channel), so it begins where it fires.
                closingFrom = budget.CloseAtBoundary == null ? (long)_channelStart + budget.TokenLimit : count;
            }
            // The closing text one token per step, then the end token. History that left the
            // text (tokens this sampler did not force) closes at once instead.
            IReadOnlyList<int> text = budget.ClosingTokenIds;
            long written = count - closingFrom;
            bool intact = written >= 0 && written < text.Count;
            for (int i = 0; intact && i < written; i++)
                intact = tokens![(int)closingFrom + i] == text[i];
            token = intact ? text[(int)written] : budget.EndTokenId;
            return true;
        }

        /// <summary>Whether the committed history leaves this sampler's reasoning channel open
        /// (false when it tracks none). Incremental, as every draw's scan is.</summary>
        internal bool InOpenReasoning(IList<int> tokens)
        {
            if (_config.MessageThinkingBudget is { } messageBudget)
                return (_messageThinkingTracker ??= messageBudget.CreateTracker()).IsThinkingOpen(tokens);
            var budget = _config.ThinkingBudget;
            if (budget == null)
                return false;
            ScanThinkingHistory(tokens, tokens.Count, budget);
            return _channelOpen;
        }

        /// <summary>Stop tokens this sampler turned into a reasoning close
        /// (<see cref="CloseInsteadOfStop"/>), for the engine's log.</summary>
        internal int StopsClosedInThinking { get; private set; }

        /// <summary>
        /// Apply <see cref="ThinkingTokenBudget.CloseOnStop"/> to a token drawn by any path:
        /// a stop drawn while the reasoning channel is open becomes the first token of the
        /// channel's close (the closing text, then the end token), and the close continues
        /// on the following draws as a budget close does. Every other draw is returned as
        /// it is. Device-drawn tokens (an argmax stash, a verify row) pass through here as
        /// host samples do, before anything forwards them.
        /// </summary>
        internal int CloseInsteadOfStop(IList<int>? tokens, int drawn)
        {
            var budget = _config.ThinkingBudget;
            if (drawn < 0 || budget?.CloseOnStop is not { } isStop || !isStop(drawn)
                || _config.Grammar?.IsActive == true)
                return drawn;
            int count = tokens?.Count ?? 0;
            ScanThinkingHistory(tokens, count, budget);
            if (!_channelOpen)
                return drawn;
            if (_thinkingCloseRequestedAt < 0)
            {
                _thinkingCloseRequestedAt = count;
                StopsClosedInThinking++;
            }
            return TryGetForcedThinkingToken(tokens, out int forced) ? forced : drawn;
        }

        /// <summary>Request a normal sampled closing token after a detected
        /// reasoning loop. The caller must supply only committed output history;
        /// this neither appends a token nor advances a grammar or model cache.</summary>
        internal bool TryRequestThinkingClosure(IList<int> tokens)
        {
            if (_config.MessageThinkingBudget is { } messageBudget)
                return (_messageThinkingTracker ??= messageBudget.CreateTracker()).RequestClosure(
                    tokens, _config.Grammar?.IsActive == true);
            var budget = _config.ThinkingBudget;
            if (budget?.CloseOnRepetition != true || _config.Grammar?.IsActive == true)
                return false;
            ScanThinkingHistory(tokens, tokens.Count, budget);
            if (!_channelOpen) return false;
            // A close already under way (requested, or the budget's) keeps its place:
            // requesting again would restart the closing text halfway through.
            if (_thinkingCloseRequestedAt < 0 && !TryGetForcedThinkingToken(tokens, out _))
                _thinkingCloseRequestedAt = tokens.Count;
            return true;
        }

        private void ScanThinkingHistory(IList<int>? tokens, int count, ThinkingTokenBudget budget)
        {
            if (!_thinkingScanStarted ||
                _thinkingScanned > count ||
                (_thinkingScanned > 0 && tokens![_thinkingScanned - 1] != _thinkingLastScannedToken) ||
                (_thinkingClosedAt >= 0 && (_thinkingClosedAt >= count || tokens![_thinkingClosedAt] != budget.EndTokenId)))
            {
                _thinkingScanStarted = true;
                _thinkingScanned = 0;
                _thinkingClosedAt = -1;
                _thinkingCloseRequestedAt = -1;
                _channelOpen = budget.OpenAtStart;
                _channelStart = 0;
            }
            for (int i = _thinkingScanned; i < count; i++)
            {
                int token = tokens![i];
                if (_channelOpen)
                {
                    if (token == budget.EndTokenId)
                    {
                        _channelOpen = false;
                        _thinkingClosedAt = i;
                        _thinkingCloseRequestedAt = -1;
                    }
                }
                else if (budget.OpenTokenId >= 0 && token == budget.OpenTokenId)
                {
                    // Only a family whose model opens the channel itself can reopen it;
                    // with no open token a closed channel stays closed.
                    _channelOpen = true;
                    _channelStart = i + 1;
                }
            }
            _thinkingScanned = count;
            _thinkingLastScannedToken = count > 0 ? tokens![count - 1] : -1;
        }

        /// <summary>
        /// Greedy argmax over the penalized logits, applied in place to only the
        /// distinct already-generated token positions and then restored, so the
        /// caller's buffer is left unchanged. Produces the exact same index as
        /// copying the whole vocab and running <see cref="ApplyPenalties"/> +
        /// <see cref="FirstLargest"/>, but without the per-token vocab-sized allocation
        /// and memcpy. Only called when <see cref="HasPenalties"/> and there is
        /// generation history.
        /// </summary>
        private int ArgmaxWithPenaltiesInPlace(Span<float> logits, IList<int> generatedTokenIds)
        {
            // llama.cpp bounds penalty history (64 tokens by default). Reuse a
            // sampler-owned count map so long generations stay O(last_n) and do
            // not allocate a dictionary on every decoded token.
            var counts = CollectPenaltyCounts(logits.Length, generatedTokenIds, null);
            if (counts.Count == 0)
                return FirstLargest(logits);

            float repPenalty = _config.RepetitionPenalty > 0f ? _config.RepetitionPenalty : 1.0f;
            float presPenalty = _config.PresencePenalty;
            float freqPenalty = _config.FrequencyPenalty;

            // Save originals, apply the penalty in place (same arithmetic and order
            // as ApplyPenalties), argmax, then restore the caller's buffer exactly.
            EnsurePenaltySaveCapacity(counts.Count);
            int[] tokenBuffer = _penaltyTokenBuffer!;
            float[] originalBuffer = _penaltyOriginalBuffer!;
            int si = 0;
            foreach (var (tokenId, count) in counts)
            {
                float original = logits[tokenId];
                tokenBuffer[si] = tokenId;
                originalBuffer[si] = original;
                si++;

                float v = original;
                if (repPenalty != 1.0f)
                    v = v > 0 ? v / repPenalty : v * repPenalty;
                if (presPenalty != 0f)
                    v -= presPenalty;
                if (freqPenalty != 0f)
                    v -= freqPenalty * count;
                logits[tokenId] = v;
            }

            int best = FirstLargest(logits);

            for (int i = 0; i < si; i++)
                logits[tokenBuffer[i]] = originalBuffer[i];

            return best;
        }

        /// <summary>
        /// Check whether any stop sequence has been produced, and return
        /// the trimmed decoded text and whether generation should stop.
        /// </summary>
        public (string text, bool shouldStop) CheckStopSequences(string decodedSoFar)
        {
            if (_config.StopSequences == null || _config.StopSequences.Count == 0)
                return (decodedSoFar, false);

            foreach (string stop in _config.StopSequences)
            {
                int idx = decodedSoFar.IndexOf(stop, StringComparison.Ordinal);
                if (idx >= 0)
                    return (decodedSoFar.Substring(0, idx), true);
            }
            return (decodedSoFar, false);
        }

        /// <summary>Whether <see cref="ApplyPenalties"/> can change logits (a draft head must then draft from the same
        /// penalized distribution the verify draws from).</summary>
        internal bool AdjustsDraftLogits => HasPenalties();

        /// <summary>The greedy draw over <paramref name="logits"/> as they are: the first largest, of the penalized logits
        /// where penalties apply (the caller's buffer is left as it was).</summary>
        private int GreedyPick(Span<float> logits, IList<int>? generatedTokenIds)
        {
            bool hasHistory = generatedTokenIds != null && generatedTokenIds.Count > 0;
            if (!HasPenalties() || !hasHistory)
                return FirstLargest(logits);
            return ArgmaxWithPenaltiesInPlace(logits, generatedTokenIds!);
        }

        private bool PenaltiesFinite() => float.IsFinite(_config.RepetitionPenalty)
            && float.IsFinite(_config.PresencePenalty) && float.IsFinite(_config.FrequencyPenalty);

        private bool HasPenalties()
        {
            // RepetitionPenalty <= 0 means "disabled" to operators
            // (--repeat-penalty 0); applying it literally would divide
            // positive logits by zero and infinitely boost repeats.
            return (_config.RepetitionPenalty > 0f && _config.RepetitionPenalty != 1.0f) ||
                   _config.PresencePenalty != 0f ||
                   _config.FrequencyPenalty != 0f;
        }

        #region Penalty Application

        /// <summary>
        /// Apply the configured repetition/presence/frequency penalties to
        /// <paramref name="scores"/> in place. Public so speculative decoding
        /// can penalize the MTP draft head's logits with the SAME history the
        /// verification sampler uses — without that alignment, drafting argmaxes
        /// raw logits while verification draws from penalized ones, and
        /// acceptance decays toward zero as the output history grows.
        /// <paramref name="pendingTokens"/> carries tokens drafted in the
        /// current speculative window that are not yet in
        /// <paramref name="generatedTokenIds"/>.
        /// </summary>
        public void ApplyPenalties(
            float[] scores,
            IList<int>? generatedTokenIds,
            IReadOnlyList<int>? pendingTokens = null)
        {
            bool anyHistory = (generatedTokenIds != null && generatedTokenIds.Count > 0)
                || (pendingTokens != null && pendingTokens.Count > 0);
            if (!anyHistory)
                return;
            if (!HasPenalties())
                return;

            var counts = CollectPenaltyCounts(scores.Length, generatedTokenIds, pendingTokens);
            if (counts.Count == 0)
                return;

            float repPenalty = _config.RepetitionPenalty > 0f ? _config.RepetitionPenalty : 1.0f;
            float presPenalty = _config.PresencePenalty;
            float freqPenalty = _config.FrequencyPenalty;

            foreach (var (tokenId, count) in counts)
            {
                if (tokenId < 0 || tokenId >= scores.Length)
                    continue;

                // Repetition penalty (multiplicative, as in Ctrl paper)
                if (repPenalty != 1.0f)
                {
                    if (scores[tokenId] > 0)
                        scores[tokenId] /= repPenalty;
                    else
                        scores[tokenId] *= repPenalty;
                }

                // Presence penalty (additive, applied once regardless of count)
                if (presPenalty != 0f)
                    scores[tokenId] -= presPenalty;

                // Frequency penalty (additive, proportional to count)
                if (freqPenalty != 0f)
                    scores[tokenId] -= freqPenalty * count;
            }
        }

        private Dictionary<int, int> CollectPenaltyCounts(
            int vocabSize,
            IList<int>? generatedTokenIds,
            IReadOnlyList<int>? pendingTokens)
        {
            _penaltyCounts.Clear();
            int lastN = _config.PenaltyLastN;
            if (lastN == 0)
                return _penaltyCounts;

            int remaining = lastN < 0 ? int.MaxValue : lastN;

            // Pending speculative tokens are the newest part of the combined
            // history, so they consume the window before generated tokens.
            if (pendingTokens != null && pendingTokens.Count > 0 && remaining > 0)
            {
                int take = Math.Min(pendingTokens.Count, remaining);
                int start = pendingTokens.Count - take;
                for (int i = start; i < pendingTokens.Count; i++)
                    AddPenaltyToken(pendingTokens[i], vocabSize);
                if (remaining != int.MaxValue)
                    remaining -= take;
            }

            if (generatedTokenIds != null && generatedTokenIds.Count > 0 && remaining > 0)
            {
                int take = Math.Min(generatedTokenIds.Count, remaining);
                int start = generatedTokenIds.Count - take;
                for (int i = start; i < generatedTokenIds.Count; i++)
                    AddPenaltyToken(generatedTokenIds[i], vocabSize);
            }

            return _penaltyCounts;
        }

        private void AddPenaltyToken(int tokenId, int vocabSize)
        {
            if ((uint)tokenId >= (uint)vocabSize)
                return;
            _penaltyCounts.TryGetValue(tokenId, out int count);
            _penaltyCounts[tokenId] = count + 1;
        }

        private void EnsurePenaltySaveCapacity(int count)
        {
            if (_penaltyTokenBuffer != null && _penaltyTokenBuffer.Length >= count)
                return;
            int capacity = Math.Max(16, count);
            _penaltyTokenBuffer = new int[capacity];
            _penaltyOriginalBuffer = new float[capacity];
        }

        #endregion

        #region Temperature

        /// <summary>
        /// Scale the surviving candidates by 1/temperature.
        /// <para>
        /// Only <paramref name="candidates"/> are touched. Nothing reads
        /// <paramref name="scores"/> outside that set afterwards
        /// (<see cref="SampleFromCandidates"/> indexes exclusively through the
        /// candidate list), so this is identical to scaling the whole vocabulary —
        /// it just drops a 248K-element pass per generated token.
        /// </para>
        /// </summary>
        private static void ApplyTemperature(float[] scores, int[] candidates, float temperature)
        {
            float invT = 1.0f / temperature;
            for (int i = 0; i < candidates.Length; i++)
                scores[candidates[i]] *= invT;
        }

        #endregion

        #region No top-k

        /// <summary>The best ids a draw without a top-k looks at first, and how many times more it takes when they do not do.</summary>
        private const int FirstBest = 64, MoreBest = 16;

        /// <summary>
        /// What top-p, or min-p without it, keeps of the whole row, best first. That is a few dozen of the 100 to 250 thousand
        /// ids at most steps, so the best are selected and more of them only while the kept mass lies further down: ordering
        /// every id took 12 ms a token of Qwen3's 151,936 on an M5 Pro, beside a decode step of 18 ms. Null where the row has to
        /// be ordered whole: the mass lies over much of it, or it holds values that are not numbers. Top-p is a share of the
        /// whole row's mass; min-p alone asks for nothing but the largest score, and the sum it goes without was three quarters
        /// of its draw (0.27 ms of Mistral 5's 262,144 ids on an M5 Pro).
        /// </summary>
        private int[]? BestOfWholeRow(float[] scores)
        {
            float max = scores[FirstLargest(scores)];
            double sum = _config.TopP < 1.0f ? SumOfExp(scores, max) : float.IsFinite(max) && AreNumbers(scores) ? 1d : 0d;
            if (!(sum > 0d)) return null;
            for (int k = FirstBest; k <= scores.Length / 4; k *= MoreBest)
            {
                int[] best = Best(scores, k);
                double cumulative = 0d;
                for (int i = 0; i < k; i++)
                {
                    double p = Math.Exp(scores[best[i]] - max);
                    if (_config.TopP < 1.0f)
                    {
                        cumulative += p / sum;
                        if (cumulative >= _config.TopP) return best.AsSpan(0, i + 1).ToArray();
                    }
                    else if (p < _config.MinP) return best.AsSpan(0, Math.Max(i, 1)).ToArray();
                }
            }
            return null;
        }

        /// <summary>A draw from the whole row at the temperature, nothing cut off (<see cref="Winner"/>); one that falls behind the best
        /// tokens reads the row down to its place. Where the row holds values that are not numbers, or the temperature leaves it without
        /// any, that is the best token.</summary>
        private int DrawFromWholeRow(float[] scores)
        {
            int first = FirstLargest(scores);
            if (float.IsNaN(scores[first])) return Best(scores, scores.Length)[0];
            Scale(scores, 1.0f / _config.Temperature);
            float max = scores[first];
            double sum = SumOfExp(scores, max);
            if (!(sum > 0d)) return first;
            int[] best = Best(scores, Math.Min(FirstBest, scores.Length));
            double own = 0d;
            foreach (int id in best) own += Math.Exp(scores[id] - max);
            double rest = best.Length < scores.Length ? Math.Max(0d, sum - own) : 0d;
            int won = Winner(scores, best, max, rest);
            return won >= 0 ? won : AtShare(scores, max, own + _noise.PlaceInTheRest * rest);
        }

        /// <summary>The first token, the largest score first, up to which exp(score - <paramref name="max"/>) sums to
        /// <paramref name="share"/>. The sums of a whole row round differently, so its last share may lie past them all: that is the last
        /// token with a part in them, not one that a mask took out.</summary>
        internal int AtShare(float[] scores, float max, double share)
        {
            for (int k = FirstBest; ; k *= MoreBest)
            {
                if (k > scores.Length / 4) k = scores.Length;
                int[] best = Best(scores, k);
                int last = best[0];
                double cumulative = 0d;
                foreach (int id in best)
                {
                    double part = Math.Exp(scores[id] - max);
                    if (part > 0d) last = id;
                    cumulative += part;
                    if (share <= cumulative) return id;
                }
                if (k == scores.Length) return last;
            }
        }

        /// <summary>Whether none of the scores is NaN.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool AreNumbers(ReadOnlySpan<float> scores)
        {
            int i = 0;
            Vector<int> numbers = Vector<int>.AllBitsSet;
            for (; i <= scores.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                var some = new Vector<float>(scores.Slice(i));
                numbers &= Vector.Equals(some, some);
            }
            bool all = Vector.EqualsAll(numbers, Vector<int>.AllBitsSet);
            for (; i < scores.Length; i++) all &= !float.IsNaN(scores[i]);
            return all;
        }

        /// <summary>The sum of exp(score - <paramref name="max"/>) over the row, whose largest that is; NaN where a score is.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static double SumOfExp(ReadOnlySpan<float> scores, float max)
        {
            double sum = 0d;
            int i = 0;
            if (Vector.IsHardwareAccelerated)
            {
                var top = new Vector<float>(max);
                Vector<double> sums = Vector<double>.Zero;
                for (; i <= scores.Length - Vector<float>.Count; i += Vector<float>.Count)
                {
                    Vector.Widen(new Vector<float>(scores.Slice(i)) - top, out Vector<double> low, out Vector<double> high);
                    sums += ExpOfNegative(low) + ExpOfNegative(high);
                }
                sum = Vector.Sum(sums);
            }
            for (; i < scores.Length; i++) sum += Math.Exp(scores[i] - max);
            return sum;
        }

        /// <summary>
        /// exp(<paramref name="x"/>) for x up to 0, within 1e-14 of it: 2^n exp(r) with r the rest of ln 2, its series, and n put
        /// into the exponent's bits. For the 151,936 scores of a row it takes 0.12 ms on an M5 Pro and 0.19 on an EPYC, where
        /// Math.Exp takes 0.3 and 0.85, and Vector.Exp 4 and 7 until the runtime has compiled it anew, some 40 tokens on.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector<double> ExpOfNegative(Vector<double> x)
        {
            // Adding 1.5 * 2^52 rounds to a whole number and leaves it, here with the exponent's bias, in the low bits.
            var whole = new Vector<double>(6755399441055744.0 + 1023);
            x = Vector.Max(x, new Vector<double>(-700.0));
            Vector<double> bits = Vector.MultiplyAddEstimate(x, new Vector<double>(1.4426950408889634), whole), n = bits - whole;
            Vector<double> r = Vector.MultiplyAddEstimate(n, new Vector<double>(-0.693145751953125), x);          // ln 2, its upper bits
            r = Vector.MultiplyAddEstimate(n, new Vector<double>(-1.42860682030941723212e-6), r);                // and the rest
            Vector<double> p = Vector.MultiplyAddEstimate(r, new Vector<double>(1.0 / 39916800), new Vector<double>(1.0 / 3628800));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(1.0 / 362880));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(1.0 / 40320));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(1.0 / 5040));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(1.0 / 720));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(1.0 / 120));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(1.0 / 24));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(1.0 / 6));
            p = Vector.MultiplyAddEstimate(p, r, new Vector<double>(0.5));
            p = Vector.MultiplyAddEstimate(p, r, Vector<double>.One);
            p = Vector.MultiplyAddEstimate(p, r, Vector<double>.One);
            return p * Vector.AsVectorDouble(Vector.ShiftLeft(Vector.AsVectorInt64(bits), 52));
        }

        private static void Scale(Span<float> scores, float by)
        {
            int i = 0;
            if (Vector.IsHardwareAccelerated)
                for (; i <= scores.Length - Vector<float>.Count; i += Vector<float>.Count)
                    (new Vector<float>(scores.Slice(i)) * by).CopyTo(scores.Slice(i));
            for (; i < scores.Length; i++) scores[i] *= by;
        }

        #endregion

        #region Top-K

        /// <summary>The <c>top_k</c> best token ids, or with no <c>top_k</c> every id, best first.</summary>
        private int[] ApplyTopK(float[] scores) => Best(scores, _config.TopK > 0 ? _config.TopK : scores.Length);

        /// <summary>The <paramref name="k"/> best token ids, or every id where the row has no more, best first.</summary>
        /// <remarks>
        /// Uses a bounded min-heap (O(n log k), one pass) rather than a
        /// quickselect. The quickselect this replaced picked the last element as
        /// its pivot and partitioned with <c>&gt;=</c>, which degrades to O(n²)
        /// when many scores are EQUAL: every element lands on the same side and
        /// the range shrinks by one per pass. That never showed up on raw logits,
        /// which are all distinct, but grammar-constrained decoding sets every
        /// forbidden token to -inf — ~99.9% of a 248k vocabulary — and the sampler
        /// stalled for minutes on a single token. A heap is indifferent to
        /// duplicates.
        /// <para>
        /// Ties break by ascending token id so the result is deterministic
        /// (quickselect left it dependent on the input permutation).
        /// </para>
        /// </remarks>
        private int[] Best(float[] scores, int k)
        {
            int n = scores.Length;
            if (k >= n)
            {
                // Only ordering the whole row needs the identity permutation. Filling it
                // unconditionally wrote a vocab-sized array (hundreds of thousands of ints) on
                // every sampled token and then discarded it whenever top_k was set,
                // which is the common case (the model's own recommendation is 20).
                int[] indices = _indexBuffer != null && _indexBuffer.Length == n
                    ? _indexBuffer
                    : (_indexBuffer = new int[n]);
                for (int i = 0; i < n; i++) indices[i] = i;
                Array.Sort(indices, new ScoreComparer(scores));
                return indices;
            }

            // heap[0..k) is a min-heap on (score, -id): its root is the weakest
            // member of the running top-k, so one comparison rejects most tokens.
            int[] heap = _heapBuffer != null && _heapBuffer.Length == k
                ? _heapBuffer
                : (_heapBuffer = new int[k]);
            int count = 0;
            int next = 0;
            for (; next < n && count < k; next++)
            {
                heap[count++] = next;
                if (count == k)
                    for (int j = (k >> 1) - 1; j >= 0; j--) SiftDown(heap, scores, j, k);
            }
            // A later token enters only above the root's score: every id in the heap is lower, so an equal score loses its
            // tie (and a NaN on either side compares false, as Weaker's does). A block with no score above the root's is
            // passed over whole; any other block takes the scalar test token by token, the root moving as tokens enter.
            if (count == k && Vector.IsHardwareAccelerated)
            {
                for (; next <= n - ScanBlock; next += ScanBlock)
                {
                    if (!AnyAbove(ref scores[next], scores[heap[0]]))
                        continue;
                    for (int t = next; t < next + ScanBlock; t++)
                        if (Weaker(scores, heap[0], t))
                        {
                            heap[0] = t;
                            SiftDown(heap, scores, 0, k);
                        }
                }
            }
            for (; next < n; next++)
            {
                if (Weaker(scores, heap[0], next))
                {
                    heap[0] = next;
                    SiftDown(heap, scores, 0, k);
                }
            }

            Array.Sort(heap, 0, count, new ScoreComparer(scores));
            return count == k ? heap : heap.AsSpan(0, count).ToArray();
        }

        /// <summary>True when token <paramref name="a"/> ranks below <paramref name="b"/>.</summary>
        private static bool Weaker(float[] scores, int a, int b)
        {
            float sa = scores[a], sb = scores[b];
            if (sa != sb) return sa < sb;
            return a > b;      // equal scores: lower id wins, for determinism
        }

        private static void SiftDown(int[] heap, float[] scores, int root, int count)
        {
            while (true)
            {
                int child = 2 * root + 1;
                if (child >= count) return;
                if (child + 1 < count && Weaker(scores, heap[child + 1], heap[child])) child++;
                if (!Weaker(scores, heap[child], heap[root])) return;
                (heap[root], heap[child]) = (heap[child], heap[root]);
                root = child;
            }
        }

        private sealed class ScoreComparer : IComparer<int>
        {
            private readonly float[] _scores;
            public ScoreComparer(float[] scores) => _scores = scores;
            public int Compare(int a, int b) => _scores[b].CompareTo(_scores[a]);
        }

        #endregion

        #region Top-P (Nucleus)

        /// <summary>
        /// Filter candidates to the smallest set whose cumulative probability >= topP.
        /// Input candidates must be sorted by probability descending.
        /// </summary>
        private int[] ApplyTopP(float[] scores, int[] candidates)
        {
            if (_config.TopP >= 1.0f || candidates.Length <= 1)
                return candidates;

            // candidates are already sorted by descending logit.  llama.cpp's
            // top-p sampler softmaxes this CURRENT candidate set (after top-k),
            // not the full vocabulary.
            float max = scores[candidates[0]];
            double sum = 0d;
            for (int i = 0; i < candidates.Length; i++)
                sum += Math.Exp(scores[candidates[i]] - max);
            if (!(sum > 0d))
                return new[] { candidates[0] };

            double cumulative = 0d;
            int cutoff = candidates.Length;
            for (int i = 0; i < candidates.Length; i++)
            {
                cumulative += Math.Exp(scores[candidates[i]] - max) / sum;
                if (cumulative >= _config.TopP)
                {
                    cutoff = i + 1;
                    break;
                }
            }

            if (cutoff < candidates.Length)
            {
                int[] trimmed = new int[cutoff];
                Array.Copy(candidates, trimmed, cutoff);
                return trimmed;
            }
            return candidates;
        }

        #endregion

        #region Min-P

        /// <summary>
        /// Zero out probabilities below min_p * max_probability.
        /// </summary>
        private int[] ApplyMinP(float[] scores, int[] candidates)
        {
            if (_config.MinP <= 0f || candidates.Length <= 1)
                return candidates;

            // p(token) / p(max) == exp(logit - maxLogit), so this test is
            // independent of the normalization constant and avoids another
            // softmax. Keep at least the highest-logit token, like llama.cpp.
            double minRatio = _config.MinP;
            float max = scores[candidates[0]];
            int keep = 1;
            while (keep < candidates.Length &&
                   Math.Exp(scores[candidates[keep]] - max) >= minRatio)
            {
                keep++;
            }
            if (keep == candidates.Length)
                return candidates;

            var filtered = new int[keep];
            Array.Copy(candidates, filtered, keep);
            return filtered;
        }

        #endregion

        #region Final Sampling

        private int SampleFromCandidates(float[] scores, int[] candidates)
        {
            if (candidates.Length == 0)
                return 0;
            if (candidates.Length == 1)
                return candidates[0];

            float max = scores[candidates[0]];
            double rest = 0d;
            for (int i = FirstBest; i < candidates.Length; i++)
                rest += Math.Exp(scores[candidates[i]] - max);
            int won = Winner(scores, candidates.AsSpan(0, Math.Min(FirstBest, candidates.Length)), max, rest);
            if (won >= 0) return won;

            double share = _noise.PlaceInTheRest * rest;
            int at = candidates[0];
            for (int i = FirstBest; i < candidates.Length && share >= 0d; i++)
            {
                double part = Math.Exp(scores[candidates[i]] - max);
                if (part > 0d) at = candidates[i];   // (the share may round past them all: never to a token that a mask took out)
                share -= part;
            }
            return at;
        }

        /// <summary>
        /// The draw: of <paramref name="best"/>, the best tokens in order, and of all others together, which weigh
        /// <paramref name="rest"/> times what the best one does, the one whose log weight plus noise is the largest
        /// (<see cref="DrawNoise"/>). -1 for the others. A mask's -inf is never drawn, and where nothing compares (scores that are not
        /// numbers) it is the best token.
        /// </summary>
        private int Winner(float[] scores, ReadOnlySpan<int> best, float max, double rest)
        {
            double largest = rest > 0d ? Math.Log(rest) + _noise.OfTheRest : double.NegativeInfinity;
            int won = rest > 0d ? -1 : best[0];
            foreach (int id in best)
            {
                double value = (double)scores[id] - max + _noise.Of(id);
                if (value > largest) (largest, won) = (value, id);
            }
            return won;
        }

        /// <summary>
        /// The index of the first largest of <paramref name="logits"/>: what a scan with <c>&gt;</c> from the front finds, so a
        /// NaN in front is never passed and one further on never taken. Block by block: only a block with something above the
        /// largest so far is read value by value, the rest is as fast as memory gives it (248,320 logits on an M5 Pro in
        /// 14 us, where the plain scan takes 65).
        /// </summary>
        public static int FirstLargest(ReadOnlySpan<float> logits)
        {
            int best = 0, i = 1;
            float largest = logits[0];
            if (Vector.IsHardwareAccelerated)
            {
                ref float first = ref MemoryMarshal.GetReference(logits);
                for (i = 0; i <= logits.Length - ScanBlock; i += ScanBlock)
                {
                    if (!AnyAbove(ref Unsafe.Add(ref first, i), largest))
                        continue;
                    for (int j = i; j < i + ScanBlock; j++)
                        if (logits[j] > largest) (largest, best) = (logits[j], j);
                }
            }
            for (; i < logits.Length; i++)
                if (logits[i] > largest) (largest, best) = (logits[i], i);
            return best;
        }

        /// <summary>The values a scan over the vocabulary tests at once: eight vectors.</summary>
        private static int ScanBlock => 8 * Vector<float>.Count;

        /// <summary>Whether one of the <see cref="ScanBlock"/> values from <paramref name="block"/> on is above
        /// <paramref name="bar"/> (no NaN is, and none is above one).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool AnyAbove(ref float block, float bar)
        {
            var bars = new Vector<float>(bar);
            nuint width = (nuint)Vector<float>.Count;
            var a = Vector.GreaterThan(Vector.LoadUnsafe(ref block), bars) | Vector.GreaterThan(Vector.LoadUnsafe(ref block, width), bars)
                | Vector.GreaterThan(Vector.LoadUnsafe(ref block, 2 * width), bars) | Vector.GreaterThan(Vector.LoadUnsafe(ref block, 3 * width), bars);
            var b = Vector.GreaterThan(Vector.LoadUnsafe(ref block, 4 * width), bars) | Vector.GreaterThan(Vector.LoadUnsafe(ref block, 5 * width), bars)
                | Vector.GreaterThan(Vector.LoadUnsafe(ref block, 6 * width), bars) | Vector.GreaterThan(Vector.LoadUnsafe(ref block, 7 * width), bars);
            return (a | b) != Vector<int>.Zero;
        }

        #endregion
    }
}
