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

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// Prompt lookup over one request's own tokens (its prompt and what it has emitted): where the tokens it ends with
    /// occurred before, the tokens that followed them are a proposal for what comes next. A reply that repeats its context
    /// - a file returned with one edit, a quoted tool result, a list continued - is drafted this way for free: no drafter
    /// pass, no weights, and the trunk verifies every token like any other draft.
    ///
    /// It finds the LONGEST earlier match of the last tokens, from <see cref="MinMatch"/> up to <see cref="MaxMatch"/>,
    /// among the most recent occurrences of the last <see cref="MinMatch"/> tokens (hash chains through the positions, as
    /// a dictionary coder keeps them: one integer a token, whatever the match lengths). The match length comes back with
    /// the proposal: how far a copy can be trusted is what the caller measures by it
    /// (<see cref="SpeculationYieldPolicy"/>'s acceptance by <see cref="MatchClass"/>).
    ///
    /// It is the proposal source the unified speculative step uses beside a learned drafter; the weight-free
    /// <see cref="NGramSpeculator"/> is the same idea as a speculator of its own.
    /// </summary>
    public sealed class ContextLookup
    {
        /// <summary>The shortest match that proposes anything: three tokens, under which a match is mostly coincidence.</summary>
        public const int MinMatch = 3;

        /// <summary>Match lengths are measured up to this many tokens; a longer copy is no more certain.</summary>
        public const int MaxMatch = 64;

        /// <summary>Earlier occurrences of the last <see cref="MinMatch"/> tokens examined, the most recent first.</summary>
        private const int MaxCandidates = 16;

        /// <summary>Classes of match length (<see cref="MatchClass"/>): 3, 4-7, 8-15, 16-31, 32 and up.</summary>
        public const int MatchClasses = 5;

        private readonly List<int> _tokens = new();
        // _previous[j]: the latest position before j whose MinMatch-gram (ending at j - 1) hashes as the one ending at j - 1, or -1.
        private readonly List<int> _previous = new();
        // Hash of a MinMatch-gram -> the position after its latest occurrence.
        private readonly Dictionary<ulong, int> _latest = new();

        /// <summary>Tokens indexed.</summary>
        public int Count => _tokens.Count;

        public void Reset()
        {
            _tokens.Clear();
            _previous.Clear();
            _latest.Clear();
        }

        /// <summary>Brings the index to the first <paramref name="count"/> tokens of the request, read through
        /// <paramref name="tokenAt"/>: appends what is new, and starts over when it holds more than that (a preempted
        /// request's output is computed again).</summary>
        public void Sync(int count, Func<int, int> tokenAt)
        {
            ArgumentNullException.ThrowIfNull(tokenAt);
            if (_tokens.Count > count)
                Reset();
            for (int i = _tokens.Count; i < count; i++)
                Append(tokenAt(i));
        }

        public void Append(int token)
        {
            _tokens.Add(token);
            int end = _tokens.Count;
            if (end < MinMatch)
            {
                _previous.Add(-1);
                return;
            }
            ulong key = Hash(end - MinMatch, MinMatch, -1);
            _previous.Add(_latest.TryGetValue(key, out int before) ? before : -1);
            _latest[key] = end;
        }

        /// <summary>
        /// The proposal for what follows <paramref name="anchor"/>, the token about to be appended at <see cref="Count"/>:
        /// the <paramref name="maxTokens"/> tokens that followed the longest earlier occurrence of the tokens ending with
        /// it, appended to <paramref name="proposal"/> (where they reach the end of the text, the anchor and the proposal's own
        /// first tokens follow). Returns the match length (0: no match of <see cref="MinMatch"/> tokens, nothing proposed).
        /// </summary>
        public int Propose(int anchor, int maxTokens, List<int> proposal)
        {
            ArgumentNullException.ThrowIfNull(proposal);
            int count = _tokens.Count;
            if (maxTokens < 1 || count + 1 < MinMatch + 1)
                return 0;
            // The MinMatch-gram ending with the anchor: the last MinMatch - 1 tokens and the anchor.
            ulong key = Hash(count - (MinMatch - 1), MinMatch - 1, anchor);
            if (!_latest.TryGetValue(key, out int after))
                return 0;
            int best = 0, bestAfter = -1;
            for (int tried = 0; after > 0 && tried < MaxCandidates; tried++, after = _previous[after - 1])
            {
                // Tokens [after - m, after) against the last m - 1 tokens and the anchor, backwards from the anchor.
                if (_tokens[after - 1] != anchor)
                    continue;   // a hash collision
                int m = 1;
                while (m < MaxMatch && after - 1 - m >= 0 && count - m >= 0 && _tokens[after - 1 - m] == _tokens[count - m])
                    m++;
                // (An occurrence that ends with the last token is followed by the anchor: one token over and over.)
                if (m >= MinMatch && m > best)
                {
                    best = m;
                    bestAfter = after;
                    if (m == MaxMatch) break;
                }
            }
            if (bestAfter < 0)
                return 0;
            // A copy that reaches the end of the text goes on with the anchor and with itself, as a dictionary coder's does: a line
            // that repeats lies one line back, and only that line would be proposed at a time.
            int from = proposal.Count;
            for (int i = 0; i < maxTokens; i++)
            {
                int at = bestAfter + i;
                proposal.Add(at < count ? _tokens[at] : at == count ? anchor : proposal[from + at - count - 1]);
            }
            return best;
        }

        /// <summary>The class of a match of <paramref name="length"/> tokens: 0 for <see cref="MinMatch"/>, then one class
        /// per doubling (4-7, 8-15, 16-31, 32 and up). A match twice as long is a coincidence about as often squared, so
        /// what copies are worth is learned per class.</summary>
        public static int MatchClass(int length)
        {
            if (length < 4) return 0;
            int cls = 1;
            for (int bound = 8; length >= bound && cls < MatchClasses - 1; bound <<= 1) cls++;
            return cls;
        }

        // FNV-1a over `count` tokens from `start`, then `last` when it is not negative.
        private ulong Hash(int start, int count, int last)
        {
            ulong h = 1469598103934665603UL;
            for (int i = 0; i < count; i++)
                h = Mix(h, _tokens[start + i]);
            return last >= 0 ? Mix(h, last) : h;
        }

        private static ulong Mix(ulong h, int token)
        {
            uint v = unchecked((uint)token);
            for (int b = 0; b < 4; b++)
            {
                h ^= (byte)(v >> (b * 8));
                h *= 1099511628211UL;
            }
            return h;
        }
    }
}
