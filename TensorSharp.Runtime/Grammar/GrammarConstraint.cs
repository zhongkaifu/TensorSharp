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
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace TensorSharp.Runtime.Grammar
{
    /// <summary>Immutable UTF-8 marker matcher; requests own only the matched-prefix index.</summary>
    internal sealed class GrammarByteTrigger
    {
        internal readonly string Text;
        internal readonly byte[] Bytes;
        private readonly int[] _failure;

        internal GrammarByteTrigger(string text)
        {
            Text = text;
            Bytes = System.Text.Encoding.UTF8.GetBytes(text);
            _failure = new int[Bytes.Length];
            for (int i = 1, matched = 0; i < Bytes.Length; i++)
            {
                while (matched > 0 && Bytes[i] != Bytes[matched]) matched = _failure[matched - 1];
                if (Bytes[i] == Bytes[matched]) matched++;
                _failure[i] = matched;
            }
        }

        internal int Advance(int matched, byte value)
        {
            while (matched > 0 && value != Bytes[matched]) matched = _failure[matched - 1];
            return value == Bytes[matched] ? matched + 1 : matched;
        }
    }

    /// <summary>Immutable ordered gates; text between gates is unconstrained.</summary>
    internal sealed class GrammarByteTriggers
    {
        internal readonly GrammarByteTrigger[] Items;
        internal readonly string CacheKey;

        internal GrammarByteTriggers(string[] text)
        {
            Items = new GrammarByteTrigger[text.Length];
            var key = new System.Text.StringBuilder();
            for (int i = 0; i < text.Length; i++)
            {
                if (string.IsNullOrEmpty(text[i]))
                    throw new ArgumentException("Grammar activation markers must be nonempty.", nameof(text));
                Items[i] = new GrammarByteTrigger(text[i]);
                key.Append(text[i].Length).Append(':').Append(text[i]);
            }
            CacheKey = key.ToString();
        }

        internal bool Advance(ref int stage, ref int matched, byte value)
        {
            GrammarByteTrigger marker = Items[stage];
            matched = marker.Advance(matched, value);
            if (matched != marker.Bytes.Length) return false;
            matched = 0;
            return ++stage == Items.Length;
        }
    }

    /// <summary>
    /// Per-(grammar, vocabulary) cache of everything that does not depend on a
    /// particular request: interned parser states, character transitions between
    /// them, and the token bitmask each state admits. Thread-safe and shared by
    /// every request using the same grammar.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Three layers of reuse, in increasing order of value:
    /// </para>
    /// <list type="number">
    /// <item><b>State interning</b> — equal states become the same object, so the
    /// two caches below can key on them cheaply and the mask cache actually
    /// hits.</item>
    /// <item><b>Transition memo</b> — <c>(state, code point) → state</c>. Without
    /// it the trie walk would re-derive the same character transition once per
    /// trie node; inside a JSON string that is hundreds of thousands of
    /// redundant grammar advances for a few hundred distinct characters.</item>
    /// <item><b>Mask cache</b> — <c>state → bitmask</c>. JSON generation cycles
    /// through a handful of states ("expecting a key", "inside a string", "after
    /// a comma"), so in steady state producing a mask is a dictionary lookup.
    /// This is the adaptive-cache idea from xgrammar.</item>
    /// </list>
    /// </remarks>
    public sealed class GrammarMaskCache
    {
        private readonly GrammarMatcher _matcher;
        private readonly GrammarTokenVocabulary _vocab;

        private readonly Dictionary<GrammarState, GrammarState> _interned = new();
        private readonly Dictionary<GrammarState, ulong[]> _masks = new();
        private readonly Dictionary<(GrammarState, PartialUtf8), ulong[]> _partialMasks = new();
        private readonly Dictionary<(GrammarState, PartialUtf8, string, int, int, bool), ulong[]> _delayedMasks = new();
        private readonly Dictionary<GrammarState, ulong[]> _leadingMasks = new();
        private readonly object _lock = new();

        // Transitions are memoized on the interned states themselves, by code-point class (GrammarState.Next): a walk
        // follows an edge with an array read. A dictionary keyed by the state and the code point cost a hash and a deep
        // stack comparison per trie edge, and a transition computed again for every distinct character of the vocabulary.

        /// <summary>Most classes a grammar may have for <see cref="GrammarState.Next"/> to be an array (else a dictionary).</summary>
        private const int MaxClassRow = 512;

        /// <summary>
        /// The bytes of states, transitions and masks that a cache keeps. Past them all go, and are made again as replies need
        /// them. A mask costs vocabSize/8 bytes and a state inside a string nearly as much; most replies have few of them, but
        /// one with a counted pattern has others at every character.
        /// </summary>
        private const long MostKept = 128L << 20;
        private readonly long _mostKept;
        private long _kept;

        public GrammarMaskCache(Grammar grammar, GrammarTokenVocabulary vocab) : this(grammar, vocab, MostKept)
        {
        }

        internal GrammarMaskCache(Grammar grammar, GrammarTokenVocabulary vocab, long mostKept)
        {
            if (grammar == null) throw new ArgumentNullException(nameof(grammar));
            _vocab = vocab ?? throw new ArgumentNullException(nameof(vocab));
            _mostKept = mostKept;
            _matcher = new GrammarMatcher(grammar);
            InitialState = _matcher.InitialState;
            _interned[InitialState] = InitialState;
        }

        /// <summary>About the bytes that the grammar takes, with what the cache keeps for it.</summary>
        internal long Size => Volatile.Read(ref _kept) + 8L * _matcher.Grammar.ElementCount + GrammarMatcher.TableBytes;

        /// <summary>Count <paramref name="bytes"/> about to be kept. (States that are in use stay good without the cache: a
        /// constraint goes on from its own.)</summary>
        private void Keep(long bytes)
        {
            if (_kept + bytes > _mostKept)
            {
                _interned.Clear();
                _masks.Clear();
                _partialMasks.Clear();
                _delayedMasks.Clear();
                _leadingMasks.Clear();
                InitialState.Forget();
                _interned[InitialState] = InitialState;
                _kept = 0;
            }
            Volatile.Write(ref _kept, _kept + bytes);
        }

        private ulong[] KeepMask<TKey>(Dictionary<TKey, ulong[]> masks, TKey key, ulong[] mask) where TKey : notnull
        {
            Keep(8L * mask.Length);
            return masks[key] = mask;
        }

        public GrammarState InitialState { get; }
        public GrammarTokenVocabulary Vocabulary => _vocab;
        public GrammarMatcher Matcher => _matcher;

        private GrammarState Intern(GrammarState state)
        {
            if (_interned.TryGetValue(state, out GrammarState? existing)) return existing;
            Keep(state.Size);
            _interned[state] = state;
            return state;
        }

        /// <summary>Advance one code point, memoized.</summary>
        public GrammarState Advance(GrammarState state, uint codePoint)
        {
            lock (_lock)
            {
                return AdvanceLocked(state, codePoint);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private GrammarState AdvanceLocked(GrammarState state, uint codePoint)
        {
            // Every code point of a class advances a state alike (GrammarMatcher.ClassOf).
            int cls = _matcher.ClassOf(codePoint);
            if (_matcher.ClassCount <= MaxClassRow)
            {
                if (state.Next is not { } row)
                {
                    Keep(8L * _matcher.ClassCount);
                    row = state.Next = new GrammarState?[_matcher.ClassCount];
                }
                return row[cls] ??= Intern(_matcher.AcceptCodePoint(state, codePoint));
            }

            var wide = state.WideNext ??= new Dictionary<int, GrammarState>();
            if (wide.TryGetValue(cls, out GrammarState? next)) return next;
            next = Intern(_matcher.AcceptCodePoint(state, codePoint));
            Keep(32);
            wide[cls] = next;
            return next;
        }

        /// <summary><see cref="GrammarMatcher.AcceptsPartial"/>, memoized on the state (every mid-character edge of a walk
        /// asks it: the multi-byte tokens of a large vocabulary make several hundred thousand of them).</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private bool AcceptsPartialLocked(GrammarState state, PartialUtf8 partial)
        {
            int slot = GrammarMatcher.PartialSlot(partial);
            if (slot < 0) return _matcher.AcceptsPartial(state, partial);
            bool deep = slot >= GrammarMatcher.PartialSlots;
            if (deep) slot -= GrammarMatcher.PartialSlots;
            byte[] memo = (deep ? state.PartialAcceptsDeep : state.PartialAccepts) ?? NewMemo(state, deep);
            byte known = memo[slot];
            if (known != 0) return known == 1;
            bool accepts = _matcher.AcceptsPartial(state, partial);
            memo[slot] = accepts ? (byte)1 : (byte)2;
            return accepts;
        }

        private byte[] NewMemo(GrammarState state, bool deep)
        {
            var memo = new byte[deep ? GrammarMatcher.DeepPartialSlots : GrammarMatcher.PartialSlots];
            Keep(memo.Length);
            return deep ? state.PartialAcceptsDeep = memo : state.PartialAccepts = memo;
        }

        /// <summary>The mask of <paramref name="state"/> (and <paramref name="partial"/>) if it is cached already, else null:
        /// nothing is computed.</summary>
        internal ulong[]? TryGetCachedMask(GrammarState state, PartialUtf8 partial)
        {
            lock (_lock)
            {
                if (partial.Remaining == 0)
                    return _masks.TryGetValue(state, out ulong[]? mask) ? mask : null;
                return _partialMasks.TryGetValue((state, partial), out ulong[]? partialMask) ? partialMask : null;
            }
        }

        /// <summary>
        /// Whether the mask of <paramref name="state"/> (and <paramref name="partial"/>, <see cref="GetMask(GrammarState, PartialUtf8)"/>)
        /// sets <paramref name="tokenId"/>'s bit, decided from the token's own bytes alone: the walk the mask makes down the
        /// trie, along one path. A greedy draw asks this of the one token it would pick instead of walking the whole trie
        /// for a state it has not seen (~600,000 nodes inside a JSON string of a 248K vocabulary).
        /// </summary>
        /// <param name="bytes">The token's bytes (<see cref="ITokenizer.AppendTokenBytes"/>), as the trie was built from.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal bool Admits(GrammarState state, PartialUtf8 partial, int tokenId, List<byte> bytes)
        {
            if (!_vocab.InTrie(tokenId) || bytes.Count == 0) return false;
            lock (_lock)
            {
                for (int i = 0; i < bytes.Count; i++)
                {
                    // DescendEdge, one edge at a time: a malformed byte, a dead state or a partial character the grammar
                    // cannot complete prunes the token, exactly as it prunes the subtree below that edge.
                    if (!GrammarMatcher.TryFeedByte(ref partial, bytes[i], out uint codePoint, out bool complete))
                        return false;
                    if (complete)
                    {
                        state = AdvanceLocked(state, codePoint);
                        if (state.IsDead) return false;
                    }
                    else if (!AcceptsPartialLocked(state, partial))
                        return false;
                }
                return true;
            }
        }

        /// <summary>
        /// Bitmask of the tokens admitted in <paramref name="state"/>. Bit
        /// <c>i</c> of word <c>i&gt;&gt;6</c> set means token <c>i</c> is legal.
        /// The returned array is shared and must not be modified.
        /// </summary>
        public ulong[] GetMask(GrammarState state)
        {
            lock (_lock)
            {
                if (_masks.TryGetValue(state, out ulong[]? cached)) return cached;

                var mask = new ulong[_vocab.MaskWords];
                // Walk the shared-prefix trie once, carrying the grammar state
                // down each branch and abandoning a subtree the moment its prefix
                // stops being derivable.
                Walk(state, PartialUtf8.Empty, mask);
                return KeepMask(_masks, state, mask);
            }
        }

        internal ulong[] GetMask(GrammarState state, PartialUtf8 partial)
        {
            if (partial.Remaining == 0) return GetMask(state);
            lock (_lock)
            {
                var key = (state, partial);
                if (_partialMasks.TryGetValue(key, out ulong[]? cached)) return cached;
                var mask = new ulong[_vocab.MaskWords];
                Walk(state, partial, mask);
                return KeepMask(_partialMasks, key, mask);
            }
        }

        // Before activation only tokens completing the marker with an invalid
        // grammar suffix are forbidden. Traverse shared byte prefixes once per
        // marker-prefix state, then reuse the mask across tokens and requests.
        internal ulong[] GetDelayedMask(GrammarState state, PartialUtf8 partial,
            GrammarByteTriggers trigger, int stage, int matched, ITokenizer tokenizer,
            bool skipLeadingWhitespace = false)
        {
            lock (_lock)
            {
                var key = (state, partial, trigger.CacheKey, stage, matched, skipLeadingWhitespace);
                if (_delayedMasks.TryGetValue(key, out ulong[]? cached)) return cached;
                var mask = new ulong[_vocab.MaskWords];
                Array.Fill(mask, ulong.MaxValue);
                DescendDelayed(0, state, partial, trigger, stage, matched, Phase.Dormant, skipLeadingWhitespace, mask);
                // Control tokens are absent from the grammar trie. They remain
                // free before activation, but their bytes can also complete a
                // marker and contain a suffix that must be checked.
                var bytes = new List<byte>(64);
                foreach (int id in _vocab.SpecialTokenIds)
                {
                    if ((uint)id >= (uint)_vocab.VocabSize || tokenizer.IsEos(id)) continue;
                    bytes.Clear();
                    try { tokenizer.AppendTokenBytes(id, bytes); }
                    catch { continue; }
                    int prefix = matched, nextStage = stage;
                    Phase phase = Phase.Dormant;
                    bool allowed = true;
                    GrammarState next = state;
                    PartialUtf8 utf8 = partial;
                    foreach (byte value in bytes)
                    {
                        if (phase == Phase.Dormant)
                        {
                            if (trigger.Advance(ref nextStage, ref prefix, value))
                                phase = skipLeadingWhitespace ? Phase.Leading : Phase.Active;
                        }
                        else if (phase == Phase.Leading && IsLeadingWhitespace(value)) { }
                        else
                        {
                            phase = Phase.Active;
                            if (!AdvanceByte(ref next, ref utf8, value)) { allowed = false; break; }
                        }
                    }
                    if (!allowed) mask[id >> 6] &= ~(1UL << (id & 63));
                }
                return KeepMask(_delayedMasks, key, mask);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private bool AdvanceByte(ref GrammarState state, ref PartialUtf8 partial, byte value)
        {
            if (!GrammarMatcher.TryFeedByte(ref partial, value, out uint codePoint, out bool complete)) return false;
            if (complete)
            {
                state = AdvanceLocked(state, codePoint);
                return !state.IsDead;
            }
            return AcceptsPartialLocked(state, partial);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void ClearSubtree(int node, ulong[] mask)
        {
            foreach (int token in _vocab.TokensAt(node))
                mask[token >> 6] &= ~(1UL << (token & 63));
            for (int edge = _vocab.ChildStart(node); edge < _vocab.ChildEnd(node); edge++)
                ClearSubtree(_vocab.EdgeNode(edge), mask);
        }

        /// <summary>Where a delayed constraint is along one token's bytes.</summary>
        private enum Phase { Dormant, Leading, Active }

        /// <summary>Whitespace a model may write between a trigger and the value.</summary>
        internal static bool IsLeadingWhitespace(byte value) =>
            value == (byte)' ' || value == (byte)'\t' || value == (byte)'\n' || value == (byte)'\r';

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void DescendDelayed(int node, GrammarState state, PartialUtf8 partial,
            GrammarByteTriggers trigger, int stage, int matched, Phase phase, bool skipLeadingWhitespace, ulong[] mask)
        {
            for (int edge = _vocab.ChildStart(node); edge < _vocab.ChildEnd(node); edge++)
            {
                int child = _vocab.EdgeNode(edge), prefix = matched, nextStage = stage;
                byte value = _vocab.EdgeByte(edge);
                GrammarState next = state;
                PartialUtf8 utf8 = partial;
                Phase nextPhase = phase;
                if (phase == Phase.Dormant)
                {
                    if (trigger.Advance(ref nextStage, ref prefix, value))
                        nextPhase = skipLeadingWhitespace ? Phase.Leading : Phase.Active;
                }
                else if (phase == Phase.Leading && IsLeadingWhitespace(value)) { }
                else
                {
                    nextPhase = Phase.Active;
                    if (!AdvanceByte(ref next, ref utf8, value))
                    {
                        ClearSubtree(child, mask);
                        continue;
                    }
                }
                DescendDelayed(child, next, utf8, trigger, nextStage, prefix, nextPhase, skipLeadingWhitespace, mask);
            }
        }

        /// <summary>
        /// Mask right after a trigger fired when leading whitespace is skipped: a token
        /// may be whitespace, or whitespace followed by text the grammar admits from
        /// <paramref name="state"/>. Control tokens stay forbidden, as in
        /// <see cref="GetMask(GrammarState)"/>.
        /// </summary>
        internal ulong[] GetLeadingWhitespaceMask(GrammarState state)
        {
            lock (_lock)
            {
                if (_leadingMasks.TryGetValue(state, out ulong[]? cached)) return cached;
                var mask = new ulong[_vocab.MaskWords];
                DescendLeading(0, state, mask);
                return KeepMask(_leadingMasks, state, mask);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void DescendLeading(int node, GrammarState state, ulong[] mask)
        {
            int end = _vocab.ChildEnd(node);
            for (int edge = _vocab.ChildStart(node); edge < end; edge++)
            {
                if (!IsLeadingWhitespace(_vocab.EdgeByte(edge)))
                {
                    DescendEdge(edge, state, PartialUtf8.Empty, mask);
                    continue;
                }
                int child = _vocab.EdgeNode(edge);
                foreach (int tokenId in _vocab.TokensAt(child))
                    mask[tokenId >> 6] |= 1UL << (tokenId & 63);
                DescendLeading(child, state, mask);
            }
        }

        /// <summary>
        /// The mask of <paramref name="state"/> and <paramref name="partial"/> into <paramref name="mask"/>: the trie walk
        /// of <see cref="Descend"/> from the root, as llguidance's TokTrie walks it (Magnitude's token masks). One
        /// forward loop over the pre-order nodes carries the state reached at each depth; a node whose byte is not
        /// derivable from its parent's state skips its whole subtree. Same edges, same tests, same bits as the
        /// recursion; a few nanoseconds a node instead of a chain of calls.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Walk(GrammarState state, PartialUtf8 partial, ulong[] mask)
        {
            byte[] nodeByte = _vocab.NodeBytes;
            int[] depth = _vocab.NodeDepths, end = _vocab.SubtreeEnds, token = _vocab.NodeTokens;
            var states = new GrammarState[_vocab.MaxDepth + 1];
            var partials = new PartialUtf8[_vocab.MaxDepth + 1];
            states[0] = state;
            partials[0] = partial;
            int count = nodeByte.Length;
            int node = 1;
            while (node < count)
            {
                int d = depth[node];
                GrammarState parent = states[d - 1];
                PartialUtf8 utf8 = partials[d - 1];
                byte b = nodeByte[node];
                GrammarState next;
                if (utf8.Remaining == 0 && b < 0x80)
                {
                    // ASCII outside a character: the code point is the byte (TryFeedByte), the transition memoized.
                    next = parent.Next is { } row && row[_matcher.ClassOf(b)] is { } hit ? hit : AdvanceLocked(parent, b);
                    if (next.IsDead) { node = end[node]; continue; }
                }
                else if (!GrammarMatcher.TryFeedByte(ref utf8, b, out uint codePoint, out bool complete))
                {
                    node = end[node];
                    continue;
                }
                else if (complete)
                {
                    next = parent.Next is { } row && row[_matcher.ClassOf(codePoint)] is { } hit ? hit : AdvanceLocked(parent, codePoint);
                    if (next.IsDead) { node = end[node]; continue; }
                }
                else
                {
                    if (!AcceptsPartialLocked(parent, utf8)) { node = end[node]; continue; }
                    next = parent;
                }
                int t = token[node];
                if (t >= 0) mask[t >> 6] |= 1UL << (t & 63);
                else if (t < -1)
                    foreach (int alias in _vocab.AliasList(-2 - t))
                        mask[alias >> 6] |= 1UL << (alias & 63);
                states[d] = next;
                partials[d] = utf8;
                node++;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Descend(int node, GrammarState state, PartialUtf8 partial, ulong[] mask)
        {
            int end = _vocab.ChildEnd(node);
            for (int edge = _vocab.ChildStart(node); edge < end; edge++)
                DescendEdge(edge, state, partial, mask);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void DescendEdge(int edge, GrammarState state, PartialUtf8 partial, ulong[] mask)
        {
            byte b = _vocab.EdgeByte(edge);

            PartialUtf8 nextPartial = partial;
            if (!GrammarMatcher.TryFeedByte(ref nextPartial, b, out uint codePoint, out bool complete))
                return;                         // malformed UTF-8: no token below this can be text

            GrammarState nextState;
            if (complete)
            {
                nextState = AdvanceLocked(state, codePoint);
                if (nextState.IsDead) return;   // prunes the entire subtree
            }
            else
            {
                // Mid-character: keep the branch only if some completion of
                // this partial code point could still satisfy the grammar.
                if (!AcceptsPartialLocked(state, nextPartial)) return;
                nextState = state;
            }

            int child = _vocab.EdgeNode(edge);
            // Byte-fallback tokens can end mid-character. Accept preserves
            // that UTF-8 prefix, and the next mask checks its continuation.
            foreach (int tokenId in _vocab.TokensAt(child))
                mask[tokenId >> 6] |= 1UL << (tokenId & 63);

            Descend(child, nextState, nextPartial, mask);
        }
    }

    /// <summary>
    /// Per-request grammar constraint: the live parser position plus the shared
    /// caches. One instance per sequence; not thread-safe on its own, which is
    /// fine because a sequence decodes serially.
    /// </summary>
    public sealed class GrammarConstraint
    {
        // Null only while an on-demand grammar (OnDemand) waits for its markers.
        private GrammarMaskCache? _cache;
        private GrammarState _state;
        private PartialUtf8 _partial;
        private readonly List<byte> _tokenBytes = new(64);
        private readonly ITokenizer _tokenizer;

        // --- lazy activation (see ActivateAfter) ---
        private GrammarByteTriggers? _trigger;
        private int _triggerStage;
        private int _triggerMatched;
        private bool _active = true;
        // Whitespace right after the trigger is prelude (see ActivateAfter).
        private bool _skipLeadingWhitespace;
        private bool _inLeadingWhitespace;

        // --- a grammar the reply may never need (see OnDemand) ---
        private readonly Task<GrammarMaskCache?>? _onDemand;
        // The one token that brings it in, where it is no text; else -1.
        private int _triggerToken = -1;
        /// <summary>The next token is the reply's first, and may be this one instead of the grammar's (<see cref="ActivateAfter(string, bool, string)"/>); else -1.</summary>
        private int _openingToken = -1;
        private static readonly GrammarState NothingYet = new(StackSet.Empty);
        private static readonly GrammarState NoContinuation = new(StackSet.None);

        public GrammarConstraint(Grammar grammar, ITokenizer tokenizer)
            : this(new GrammarMaskCache(grammar, GrammarTokenVocabulary.ForTokenizer(tokenizer)), tokenizer)
        {
        }

        public GrammarConstraint(GrammarMaskCache cache, ITokenizer tokenizer)
        {
            _cache = cache ?? throw new ArgumentNullException(nameof(cache));
            _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
            _state = cache.InitialState;
            _partial = PartialUtf8.Empty;
        }

        private GrammarConstraint(GrammarMaskCache? cache, ITokenizer tokenizer, Task<GrammarMaskCache?>? onDemand, GrammarState state)
        {
            _cache = cache;
            _tokenizer = tokenizer;
            _onDemand = onDemand;
            _state = state;
        }

        /// <summary>
        /// A constraint for a grammar the reply brings in itself, by writing <paramref name="triggerTexts"/> in order (a
        /// tool call the model may or may not open). Until then the request draws exactly as one without a grammar
        /// (<see cref="IsIdle"/>): no mask, the device's greedy pick, recorded steps and drafts. A grammar that applies to
        /// every reply, dormant or not, uses <see cref="ActivateAfterTriggers"/>.
        /// </summary>
        /// <param name="grammar">The grammar's shared cache, made beside the prompt so that the first token does not wait
        /// for it. Null (or a failure): the reply stays unconstrained.</param>
        public static GrammarConstraint OnDemand(Task<GrammarMaskCache?> grammar, ITokenizer tokenizer, params string[] triggerTexts)
        {
            if (grammar == null) throw new ArgumentNullException(nameof(grammar));
            if (tokenizer == null) throw new ArgumentNullException(nameof(tokenizer));
            var constraint = new GrammarConstraint(null, tokenizer, grammar, NothingYet);
            constraint.ActivateAfterTriggers(triggerTexts);
            return constraint;
        }

        /// <summary>
        /// As <see cref="OnDemand(Task{GrammarMaskCache?}, ITokenizer, string[])"/>, for a grammar that a control token of the vocabulary
        /// brings in. Its text spelled out in plain tokens, which is how a model quotes it, does not: an answer about the format of a
        /// call would otherwise be forced to go on as one.
        /// </summary>
        public static GrammarConstraint OnDemand(Task<GrammarMaskCache?> grammar, ITokenizer tokenizer, int triggerToken)
        {
            if (grammar == null) throw new ArgumentNullException(nameof(grammar));
            if (tokenizer == null) throw new ArgumentNullException(nameof(tokenizer));
            return new GrammarConstraint(null, tokenizer, grammar, NothingYet) { _active = false, _triggerToken = triggerToken };
        }

        /// <summary>
        /// Copy the current parser and delayed-trigger position for an independent
        /// request. Interned grammar states and synchronized mask caches are shared;
        /// mutable UTF-8, trigger-tail and token scratch state are request-owned.
        /// The source must not be mutated concurrently while taking the copy.
        /// </summary>
        public GrammarConstraint Fork() => new GrammarConstraint(_cache, _tokenizer, _onDemand, _state)
        {
            _partial = _partial,
            _trigger = _trigger,
            _triggerStage = _triggerStage,
            _triggerMatched = _triggerMatched,
            _triggerToken = _triggerToken,
            _openingToken = _openingToken,
            _active = _active,
            _skipLeadingWhitespace = _skipLeadingWhitespace,
            _inLeadingWhitespace = _inLeadingWhitespace,
        };

        /// <summary>
        /// Hold the constraint dormant until <paramref name="triggerText"/> has
        /// been generated, then enforce the grammar over everything after it.
        ///
        /// This is what makes structured output work on a model that speaks
        /// before it answers. GPT-OSS's harmony format opens every reply with a
        /// channel header (<c>&lt;|channel|&gt;analysis&lt;|message|&gt;…</c>),
        /// so a grammar armed from token 0 forbids the model's own first token
        /// and it is pushed straight into a JSON object it has done no reasoning
        /// for. It answers the shape and not the question — schema-valid
        /// <c>{"city":"...","population":1}</c>. Arming on the final channel's
        /// header instead lets the analysis channel run free and constrains only
        /// the answer. Mirrors llama.cpp's lazy grammar triggers.
        ///
        /// The prelude is not part of the structured output. While dormant,
        /// only a token that completes the marker with an invalid grammar
        /// suffix is masked; ordinary prelude tokens remain unrestricted.
        /// </summary>
        /// <param name="triggerText">Marker after which the grammar enforces: the control token of that text where the format tells it from
        /// text that spells it (<see cref="ReplyText.ControlToken"/>), and the dormant grammar masks nothing (<see cref="IsIdle"/>).</param>
        /// <param name="skipLeadingWhitespace">
        /// Treat whitespace between the marker and the first grammar byte as part of
        /// the prelude, as llama.cpp's <c>&lt;/think&gt;\s*</c> trigger patterns do.
        /// A vocabulary may merge the marker's last byte with the line break that
        /// follows it (Nemotron-H Reasoning's <c>&gt;\n\n</c>): with a JSON root that
        /// cannot start with whitespace that token is masked, the model's next choice
        /// (<c>}</c>) no longer spells the marker, and the grammar never arms. Only for
        /// grammars whose root does not itself begin with whitespace, such as the JSON
        /// response_format grammars.
        /// </param>
        /// <param name="openingText">
        /// The control token that opens what the marker ends, for a model that writes it itself and may leave all of that out
        /// (<see cref="ChatProtocol.GrammarOpeningToken"/>): the reply begins with this token or with the grammar's text, which is in force
        /// from there. Null: a reply that never comes to the marker stays free.
        /// </param>
        public void ActivateAfter(string triggerText, bool skipLeadingWhitespace, string? openingText = null)
        {
            if (string.IsNullOrEmpty(triggerText)) return;
            if (ReplyText.ControlToken(_tokenizer, triggerText) is >= 0 and int token)
                (_trigger, _triggerToken, _active, _inLeadingWhitespace) = (null, token, false, false);
            else
                ActivateAfterTriggers(triggerText);
            _skipLeadingWhitespace = skipLeadingWhitespace;
            _openingToken = openingText == null ? -1 : _tokenizer.LookupToken(openingText);
        }

        public void ActivateAfter(string triggerText) => ActivateAfter(triggerText, skipLeadingWhitespace: false);

        /// <summary>
        /// Activate after all markers appear in order. Each marker is matched
        /// against exact token bytes; text before and between markers is free.
        /// For example, a tool marker quoted in reasoning must not activate a
        /// tool grammar that first requires the trained reasoning-end marker.
        /// </summary>
        public void ActivateAfterTriggers(params string[] triggerTexts)
        {
            if (triggerTexts == null) throw new ArgumentNullException(nameof(triggerTexts));
            if (triggerTexts.Length == 0) throw new ArgumentException("At least one activation marker is required.", nameof(triggerTexts));
            _trigger = new GrammarByteTriggers(triggerTexts);
            _triggerStage = _triggerMatched = 0;
            _active = false;
            _skipLeadingWhitespace = _inLeadingWhitespace = false;
        }

        /// <summary>Whether the grammar is currently enforcing (see <see cref="ActivateAfter"/>).</summary>
        public bool IsActive => _active;

        /// <summary>The grammar can legally end here, so EOS is permitted.</summary>
        public bool IsComplete => (!_active && _openingToken < 0) || (_partial.Remaining == 0 && _state.CanTerminate);

        /// <summary>
        /// No continuation exists. Should not happen while the sampler honours
        /// the mask; it is the signal that something bypassed the constraint.
        /// </summary>
        public bool IsDead => _state.IsDead;

        /// <summary>
        /// The grammar has no part in the next draw: nothing it could continue is left (<see cref="IsDead"/>), or it is one
        /// the reply has not brought in (<see cref="OnDemand"/>, or a control token's: <see cref="ActivateAfter(string, bool, string)"/>).
        /// A sampler then draws as if there were none.
        /// </summary>
        public bool IsIdle => _state.IsDead || (!_active && _openingToken < 0 && (_onDemand != null || _trigger == null));

        /// <summary>Whether a sampled draw is made first and the mask built only if the grammar refuses the drawn token, as
        /// llama.cpp samples. The draws of a reply that needs no correction are then those of the reply without a
        /// grammar.</summary>
        public bool ChecksDraws => _onDemand != null;

        /// <summary>
        /// How many of <paramref name="tokens"/>, accepted in order, leave the constraint idle (<see cref="IsIdle"/>): the
        /// token that brings the grammar in is not counted, nor any after it. A step that picks tokens without the grammar
        /// may forward no more than those. Nothing is accepted.
        /// </summary>
        public int CountIdle(ReadOnlySpan<int> tokens)
        {
            if (!IsIdle) return 0;
            if (_state.IsDead) return tokens.Length;
            if (_trigger == null) return tokens.IndexOf(_triggerToken) is >= 0 and int at ? at : tokens.Length;
            int stage = _triggerStage, matched = _triggerMatched;
            for (int i = 0; i < tokens.Length; i++)
            {
                if (_tokenizer.IsEos(tokens[i])) continue;
                _tokenBytes.Clear();
                try { _tokenizer.AppendTokenBytes(tokens[i], _tokenBytes); }
                catch { continue; }   // as Accept: nothing the grammar sees
                for (int b = 0; b < _tokenBytes.Count; b++)
                    if (_trigger.Advance(ref stage, ref matched, _tokenBytes[b])) return i;
            }
            return tokens.Length;
        }

        /// <summary>Current mask; bit <c>i</c> set means token <c>i</c> is legal.</summary>
        public ulong[] CurrentMask()
        {
            if (_openingToken >= 0)
            {
                var first = (ulong[])(_skipLeadingWhitespace ? _cache!.GetLeadingWhitespaceMask(_state) : _cache!.GetMask(_state)).Clone();
                first[_openingToken >> 6] |= 1UL << (_openingToken & 63);
                return first;
            }
            if (_cache == null || (!_active && _trigger == null))
            {
                var all = new ulong[(_tokenizer.VocabSize + 63) >> 6];
                Array.Fill(all, ulong.MaxValue);
                return all;
            }
            return !_active
                ? _cache.GetDelayedMask(_state, _partial, _trigger!, _triggerStage, _triggerMatched, _tokenizer, _skipLeadingWhitespace)
                : _inLeadingWhitespace ? _cache.GetLeadingWhitespaceMask(_state)
                : _cache.GetMask(_state, _partial);
        }

        /// <summary>
        /// Whether <see cref="ApplyMask"/> over a row of <paramref name="logitsLength"/> logits, with
        /// <paramref name="allowEos"/>, leaves token <paramref name="tokenId"/>'s logit as it is (does not set it to
        /// negative infinity), decided without the whole mask where it is not cached yet: an id past the vocabulary
        /// (a padded head's tail, which the mask never touches) keeps it, an EOS id keeps it when EOS is allowed, and
        /// any other id where the mask sets its bit, which an active grammar answers from the token's own bytes
        /// (<see cref="GrammarMaskCache.Admits"/>).
        /// </summary>
        /// <remarks>
        /// A greedy draw is the first largest of the masked row. When the first largest of the unmasked row is a token
        /// whose logit the mask keeps, it is the first largest of the masked row as well (the mask only lowers others),
        /// so the draw needs this one answer and not the mask: a grammar state the request has not visited before cost a
        /// walk of the whole token trie (~12 ms inside a JSON string of Qwen's 248K vocabulary, 60-90 ms before the walk
        /// is jitted) on every such state of a structured answer.
        /// </remarks>
        public bool KeepsLogit(int tokenId, int logitsLength, bool allowEos)
        {
            if (tokenId < 0 || tokenId >= logitsLength) return false;
            if (_cache == null) return true;
            int vocab = Math.Min(logitsLength, _cache.Vocabulary.VocabSize);
            if (tokenId >= vocab) return true;
            if (allowEos && Array.IndexOf(_tokenizer.EosTokenIds, tokenId) >= 0) return true;
            ulong[]? mask = _active && !_inLeadingWhitespace ? _cache.TryGetCachedMask(_state, _partial) : CurrentMask();
            if (mask != null) return (mask[tokenId >> 6] & (1UL << (tokenId & 63))) != 0;
            _tokenBytes.Clear();
            try { _cache.Vocabulary.AppendTokenBytes(_tokenizer, tokenId, _tokenBytes); }
            catch { return false; }   // the trie leaves out what the tokenizer cannot spell (GrammarTokenVocabulary.Build)
            return _cache.Admits(_state, _partial, tokenId, _tokenBytes);
        }

        /// <summary>
        /// Compute the next state's mask on a worker as soon as <see cref="Accept"/> has advanced the parser, so it is
        /// ready (cached) when the draw after the forward asks for it: the host builds the mask while the device runs the
        /// step that produces the logits it masks, as Magnitude builds a request's selection mask beside its numerical
        /// work. For a sampler that reads every mask (a sampled draw); a greedy draw asks <see cref="KeepsLogit"/>.
        /// </summary>
        public bool PrefetchMasks { get; set; }

        /// <summary>Opaque snapshot for rollback (speculative decoding).</summary>
        public (GrammarState State, PartialUtf8 Partial) Snapshot() => (_state, _partial);

        /// <summary>Restore a snapshot taken earlier.</summary>
        public void Restore((GrammarState State, PartialUtf8 Partial) snapshot)
        {
            _state = snapshot.State;
            _partial = snapshot.Partial;
        }

        /// <summary>
        /// Advance the parser over raw UTF-8 bytes. Use when text has already
        /// been produced outside the sampler — a forced prefix, a prefilled
        /// partial response being resumed, or a tool-call envelope the server
        /// emitted itself — so the constraint stays aligned with what the client
        /// will actually see.
        /// </summary>
        public void AcceptBytes(ReadOnlySpan<byte> bytes)
        {
            foreach (byte b in bytes)
            {
                if (!AcceptByte(b)) return;
            }
        }

        private bool AcceptByte(byte value)
        {
            if (!_active)
            {
                if (_trigger == null) return false;   // brought in, and there is no grammar (TakeOver)
                if (_trigger.Advance(ref _triggerStage, ref _triggerMatched, value))
                {
                    _trigger = null;
                    _triggerMatched = 0;
                    _inLeadingWhitespace = _skipLeadingWhitespace;
                    _active = TakeOver();
                }
                return true;
            }
            if (_inLeadingWhitespace)
            {
                if (GrammarMaskCache.IsLeadingWhitespace(value)) return true;
                _inLeadingWhitespace = false;
            }
            if (!GrammarMatcher.TryFeedByte(ref _partial, value, out uint cp, out bool complete))
            {
                _state = new GrammarState(StackSet.None);
                return false;
            }
            if (complete) _state = _cache!.Advance(_state, cp);
            return !_state.IsDead;
        }

        /// <summary>The markers are complete: put the grammar in force. False when an on-demand grammar could not be made;
        /// the rest of the reply is then free. It was started beside the prompt, so waiting for it here is the exception.</summary>
        private bool TakeOver()
        {
            if (_cache != null) return true;
            try { _cache = _onDemand!.GetAwaiter().GetResult(); }
            catch (Exception) { _cache = null; }
            _state = _cache?.InitialState ?? NoContinuation;
            return _cache != null;
        }

        // Latched once a token's bytes could not be decoded in Accept(): the
        // token is emitted without advancing the parser, so warning per token
        // would spam every remaining step of the response.
        private static bool _acceptDecodeFailReported;

        /// <summary>
        /// Commit a token the sampler chose, advancing the parser. EOS and other
        /// special ids carry no text and leave the state untouched.
        /// </summary>
        public void Accept(int tokenId)
        {
            if (_tokenizer.IsEos(tokenId)) return;
            if (_openingToken >= 0)
            {
                if (tokenId != _openingToken) (_trigger, _active, _inLeadingWhitespace) = (null, true, _skipLeadingWhitespace);
                _openingToken = -1;
            }
            if (!_active && _trigger == null)
            {
                if (tokenId == _triggerToken && !_state.IsDead)
                {
                    _active = TakeOver();
                    _inLeadingWhitespace = _skipLeadingWhitespace;
                }
                return;
            }

            _tokenBytes.Clear();
            try
            {
                if (_active) _cache!.Vocabulary.AppendTokenBytes(_tokenizer, tokenId, _tokenBytes);
                else _tokenizer.AppendTokenBytes(tokenId, _tokenBytes);
            }
            catch (Exception ex)
            {
                if (!_acceptDecodeFailReported)
                {
                    _acceptDecodeFailReported = true;
                    Console.Error.WriteLine(
                        $"[GrammarConstraint] Tokenizer failed to decode the bytes of accepted token {tokenId} ({ex.Message}); " +
                        "the token is emitted without advancing the grammar parser, so constrained output may " +
                        "no longer match the grammar/schema from this point on. Reported once.");
                }
                return;
            }
            if (_tokenBytes.Count == 0) return;

            for (int i = 0; i < _tokenBytes.Count; i++)
            {
                if (!AcceptByte(_tokenBytes[i])) return;
            }
            if (PrefetchMasks) Prefetch();
        }

        /// <summary>Warm the cache with the current state's mask on the thread pool (<see cref="PrefetchMasks"/>). Only the
        /// immutable state is captured; <see cref="CurrentMask"/> later finds the mask cached, or waits on the cache's lock
        /// while the walk finishes.</summary>
        private void Prefetch()
        {
            if (!_active || _inLeadingWhitespace || _state.IsDead || _cache is not { } cache) return;
            GrammarState state = _state;
            PartialUtf8 partial = _partial;
            if (cache.TryGetCachedMask(state, partial) != null) return;
            System.Threading.ThreadPool.UnsafeQueueUserWorkItem(static s =>
            {
                // A failure is the draw's to report: CurrentMask computes the same mask again on its own thread.
                try { s.Cache.GetMask(s.State, s.Partial); }
                catch { }
            }, (Cache: cache, State: state, Partial: partial), preferLocal: false);
        }

        /// <summary>
        /// Set every token the grammar forbids to negative infinity, so any
        /// downstream sampler — greedy, top-k, top-p — can only pick a legal one.
        /// </summary>
        /// <param name="logits">Logit buffer, modified in place.</param>
        /// <param name="allowEos">
        /// Whether EOS ids may survive; callers pass <see cref="IsComplete"/>.
        /// </param>
        public void ApplyMask(float[] logits, bool allowEos)
        {
            if (logits == null) throw new ArgumentNullException(nameof(logits));
            ApplyMask(logits.AsSpan(), allowEos);
        }

        /// <summary><see cref="ApplyMask(float[], bool)"/> over one row of a larger buffer.</summary>
        public void ApplyMask(Span<float> logits, bool allowEos)
        {
            if (_cache == null) return;   // on demand, and not asked for yet
            ulong[] mask = CurrentMask();
            int vocab = Math.Min(logits.Length, _cache.Vocabulary.VocabSize);

            // EOS ids are deliberately absent from the trie, so the sweep below
            // would bury them. Save the model's own scores first and put them
            // back afterwards: whether generation should stop is a judgement the
            // grammar can only *permit*, not make. Overwriting the logit with a
            // constant would either force an early stop or suppress a wanted one.
            int[] eosIds = _tokenizer.EosTokenIds;
            Span<float> savedEos = eosIds.Length <= 8 ? stackalloc float[eosIds.Length] : new float[eosIds.Length];
            if (allowEos)
            {
                for (int i = 0; i < eosIds.Length; i++)
                    savedEos[i] = (uint)eosIds[i] < (uint)logits.Length
                        ? logits[eosIds[i]]
                        : float.NegativeInfinity;
            }

            for (int word = 0; word < mask.Length; word++)
            {
                ulong bits = mask[word];
                int baseId = word << 6;
                int limit = Math.Min(64, vocab - baseId);
                if (limit <= 0) break;
                if (bits == ulong.MaxValue && limit == 64) continue;   // every id legal
                for (int b = 0; b < limit; b++)
                {
                    if ((bits & (1UL << b)) == 0)
                        logits[baseId + b] = float.NegativeInfinity;
                }
            }

            if (allowEos)
            {
                for (int i = 0; i < eosIds.Length; i++)
                    if ((uint)eosIds[i] < (uint)logits.Length)
                        logits[eosIds[i]] = savedEos[i];
            }
        }
    }
}
