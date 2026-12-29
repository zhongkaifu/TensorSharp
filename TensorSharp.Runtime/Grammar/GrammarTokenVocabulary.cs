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
using System.Linq;
using System.Runtime.CompilerServices;

namespace TensorSharp.Runtime.Grammar
{
    /// <summary>
    /// A byte trie over every token's exact bytes, built once per tokenizer and
    /// shared by every request.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is what makes constrained decoding cheap. The obvious way to build a
    /// token mask — llama.cpp's way — is to test all V tokens against the grammar
    /// independently, which at a 256k vocabulary is 256k grammar walks <i>per
    /// generated token</i>. Sharing prefixes instead means a token's first byte
    /// is tested once for all tokens starting with it, and when a prefix is
    /// rejected the entire subtree below it is skipped. This is the same
    /// structure xgrammar uses, and the reason it and outlines are usable at
    /// production vocab sizes.
    /// </para>
    /// <para>
    /// Nodes are stored in flat arrays rather than as objects: children live in
    /// one contiguous span per node, sorted by byte, so a walk is a couple of
    /// array reads with no pointer chasing or dictionary hashing on the hot path.
    /// </para>
    /// </remarks>
    public sealed class GrammarTokenVocabulary
    {
        // Children of node i occupy [_childStart[i], _childStart[i+1]) of the
        // _childByte/_childNode pair of arrays, sorted ascending by byte.
        private readonly int[] _childStart;
        private readonly byte[] _childByte;
        private readonly int[] _childNode;

        /// <summary>Token that ends at each node: its id, -1 for none, or -2 - k for the k-th entry of
        /// <see cref="_aliasLists"/> when several ids share the node's bytes. A mask walk reads one int a node.</summary>
        private readonly int[] _nodeToken;
        private readonly int[][] _aliasLists;

        /// <summary>Whether each id is in the trie (not a control token, and spelled by at least one byte).</summary>
        private readonly bool[] _inTrie;

        /// <summary>A byte that no text has. It stands in front of the bytes of the control tokens that a grammar allows, where the vocabulary
        /// tells them from text that spells them (<see cref="Grammar.ControlMark"/>).</summary>
        internal const byte ControlByte = 0xFF;
        private readonly HashSet<int> _told;

        // The same trie as one flat pre-order sequence, the layout of llguidance's TokTrie (Magnitude's token masks):
        // node i's incoming byte, its depth, and where its subtree ends. A mask walk is a single forward loop over
        // these arrays that jumps past a subtree the moment its prefix dies (GrammarMaskCache.Walk).
        private readonly byte[] _nodeByte;
        private readonly int[] _nodeDepth;
        private readonly int[] _subtreeEnd;

        private sealed class PerTokenizer
        {
            public readonly Dictionary<string, GrammarTokenVocabulary> ByAllowedControls = new(StringComparer.Ordinal);
        }
        private static readonly ConditionalWeakTable<ITokenizer, PerTokenizer> Cache = new();

        public int VocabSize { get; }
        public int NodeCount => _nodeToken.Length;

        /// <summary>Ids excluded from grammar matching (control tokens, EOS).</summary>
        public IReadOnlyCollection<int> SpecialTokenIds { get; }

        /// <summary>Number of ulong words a full-vocabulary bitmask needs.</summary>
        public int MaskWords => (VocabSize + 63) >> 6;

        private GrammarTokenVocabulary(
            int[] childStart, byte[] childByte, int[] childNode, int[] nodeToken,
            int vocabSize, IReadOnlyCollection<int> special, int[][] aliasLists, bool[] inTrie, HashSet<int> told)
        {
            _told = told;
            _childStart = childStart;
            _childByte = childByte;
            _childNode = childNode;
            _nodeToken = nodeToken;
            VocabSize = vocabSize;
            SpecialTokenIds = special;
            _aliasLists = aliasLists;
            _inTrie = inTrie;

            // Nodes are numbered in pre-order (Build): a child follows its parent, and a node's subtree ends where
            // its last child's does.
            int nodeCount = nodeToken.Length;
            _nodeByte = new byte[nodeCount];
            _nodeDepth = new int[nodeCount];
            _subtreeEnd = new int[nodeCount];
            for (int node = 0; node < nodeCount; node++)
                for (int edge = childStart[node]; edge < childStart[node + 1]; edge++)
                {
                    int child = childNode[edge];
                    _nodeByte[child] = childByte[edge];
                    _nodeDepth[child] = _nodeDepth[node] + 1;
                    MaxDepth = Math.Max(MaxDepth, _nodeDepth[child]);
                }
            for (int node = nodeCount - 1; node >= 0; node--)
            {
                int last = childStart[node + 1] - 1;
                _subtreeEnd[node] = last >= childStart[node] ? _subtreeEnd[childNode[last]] : node + 1;
            }
        }

        /// <summary>The longest token, in bytes: the deepest node.</summary>
        internal int MaxDepth { get; }

        /// <summary>Byte on the edge into each node (pre-order; 0 for the root).</summary>
        internal byte[] NodeBytes => _nodeByte;

        /// <summary>Depth of each node (pre-order).</summary>
        internal int[] NodeDepths => _nodeDepth;

        /// <summary>One past the last node of each node's subtree (pre-order).</summary>
        internal int[] SubtreeEnds => _subtreeEnd;

        /// <summary>Token of each node: its id, -1, or -2 - k for <see cref="AliasList"/>(k).</summary>
        internal int[] NodeTokens => _nodeToken;

        internal int[] AliasList(int k) => _aliasLists[k];

        /// <summary>The bytes that this trie has for a token of the tokenizer it was built from.</summary>
        internal void AppendTokenBytes(ITokenizer tokenizer, int tokenId, List<byte> bytes)
        {
            if (_told.Contains(tokenId)) bytes.Add(ControlByte);
            tokenizer.AppendTokenBytes(tokenId, bytes);
        }

        /// <summary>
        /// Get (building on first use) the trie for <paramref name="tokenizer"/>.
        /// Cached weakly against the tokenizer, so it is built once per model and
        /// released with it.
        /// </summary>
        public static GrammarTokenVocabulary ForTokenizer(ITokenizer tokenizer,
            IReadOnlyCollection<int>? allowedControlTokens = null)
        {
            if (tokenizer == null) throw new ArgumentNullException(nameof(tokenizer));
            int[] allowed = allowedControlTokens?.Distinct().OrderBy(i => i).ToArray() ?? Array.Empty<int>();
            foreach (int id in allowed)
                if (id < 0 || id >= tokenizer.VocabSize || tokenizer.IsEos(id))
                    throw new ArgumentException("Grammar control-token allowlist contains an invalid or EOS token.", nameof(allowedControlTokens));
            string key = string.Join(",", allowed);
            var per = Cache.GetValue(tokenizer, _ => new PerTokenizer());
            lock (per)
            {
                if (!per.ByAllowedControls.TryGetValue(key, out var vocabulary))
                    per.ByAllowedControls[key] = vocabulary = Build(tokenizer, allowed);
                return vocabulary;
            }
        }

        private static GrammarTokenVocabulary Build(ITokenizer tokenizer, IReadOnlyCollection<int> allowedControlTokens)
        {
            int vocabSize = tokenizer.VocabSize;

            var special = new HashSet<int>();
            if (tokenizer is ISpecialTokenVocabulary sv)
            {
                foreach (int id in sv.SpecialTokenIds) special.Add(id);
            }
            else
            {
                foreach (int id in tokenizer.EosTokenIds) special.Add(id);
            }
            // A protocol grammar may deliberately consume a printable control
            // marker. This vocabulary is cached separately: JSON and other
            // grammars must continue to exclude it and every other control ID.
            special.ExceptWith(allowedControlTokens);
            var told = new HashSet<int>(tokenizer is ISpecialTokenVocabulary { TellsSpecialTokensFromText: true } ? allowedControlTokens : []);

            // Every token's bytes, back to back.
            var data = new List<byte>(vocabSize * 8);
            var start = new int[vocabSize];
            var length = new int[vocabSize];
            var inTrie = new bool[vocabSize];
            var members = new List<int>(vocabSize);
            var buffer = new List<byte>(64);
            for (int id = 0; id < vocabSize; id++)
            {
                if (special.Contains(id)) continue;

                buffer.Clear();
                try
                {
                    tokenizer.AppendTokenBytes(id, buffer);
                }
                catch
                {
                    // A vocabulary entry we cannot render as bytes cannot be
                    // matched against a grammar either; leaving it out of the
                    // trie means it is never unmasked, which is the safe side.
                    continue;
                }
                // (Byte-level vocabularies have a token for each byte, the control tokens' own included.)
                if (buffer.Count == 0 || (told.Count > 0 && buffer.Contains(ControlByte))) continue;
                if (told.Contains(id)) buffer.Insert(0, ControlByte);
                start[id] = data.Count;
                length[id] = buffer.Count;
                data.AddRange(buffer);
                inTrie[id] = true;
                members.Add(id);
            }

            // In byte order (ids with the same bytes by id), the tokens spell the trie's nodes in depth-first pre-order,
            // children by byte: each token adds a node for every byte past the prefix it shares with the token before it.
            // A subtree is then one contiguous run of nodes and edges, so a mask walk reads the arrays front to back.
            byte[] all = data.ToArray();
            int[] order = members.ToArray();
            Array.Sort(order, new BytesThenId(all, start, length));

            var parent = new List<int>(order.Length * 3) { -1 };
            var edgeByte = new List<byte>(order.Length * 3) { 0 };
            var tokenAt = new List<int>(order.Length * 3) { -1 };
            var aliases = new Dictionary<int, List<int>>();
            var path = new List<int> { 0 };          // node at each depth of the previous token
            ReadOnlySpan<byte> previous = default;
            foreach (int id in order)
            {
                var bytes = new ReadOnlySpan<byte>(all, start[id], length[id]);
                int shared = bytes.CommonPrefixLength(previous);
                if (shared == bytes.Length && shared == previous.Length)
                {
                    // Keep every ID with identical bytes. In particular a dormant
                    // grammar must mask every alias of an invalid trigger suffix.
                    int node = path[shared];
                    if (!aliases.TryGetValue(node, out var ids))
                        aliases[node] = ids = new List<int> { tokenAt[node] };
                    ids.Add(id);
                    continue;
                }
                // A token never precedes one it is a prefix of, so its last byte always makes a new node.
                for (int k = shared; k < bytes.Length; k++)
                {
                    int node = parent.Count;
                    parent.Add(path[k]);
                    edgeByte.Add(bytes[k]);
                    tokenAt.Add(-1);
                    if (path.Count > k + 1) path[k + 1] = node;
                    else path.Add(node);
                }
                tokenAt[path[bytes.Length]] = id;
                previous = bytes;
            }

            int nodeCount = parent.Count;
            var childStart = new int[nodeCount + 1];
            for (int node = 1; node < nodeCount; node++) childStart[parent[node] + 1]++;
            for (int node = 0; node < nodeCount; node++) childStart[node + 1] += childStart[node];
            int totalEdges = childStart[nodeCount];
            var childByte = new byte[totalEdges];
            var childNode = new int[totalEdges];
            var fill = (int[])childStart.Clone();
            for (int node = 1; node < nodeCount; node++)
            {
                // Children are made in byte order, so each node's edges come out sorted.
                int at = fill[parent[node]]++;
                childByte[at] = edgeByte[node];
                childNode[at] = node;
            }

            int[] nodeToken = tokenAt.ToArray();
            var aliasLists = new int[aliases.Count][];
            int alias = 0;
            foreach (var (aliasNode, ids) in aliases)
            {
                aliasLists[alias] = ids.ToArray();
                nodeToken[aliasNode] = -2 - alias++;
            }
            return new GrammarTokenVocabulary(
                childStart, childByte, childNode, nodeToken, vocabSize, special, aliasLists, inTrie, told);
        }

        /// <summary>Orders token ids by their bytes, then by id.</summary>
        private sealed class BytesThenId : IComparer<int>
        {
            private readonly byte[] _all;
            private readonly int[] _start, _length;
            public BytesThenId(byte[] all, int[] start, int[] length) { _all = all; _start = start; _length = length; }
            public int Compare(int a, int b)
            {
                int c = new ReadOnlySpan<byte>(_all, _start[a], _length[a]).SequenceCompareTo(new ReadOnlySpan<byte>(_all, _start[b], _length[b]));
                return c != 0 ? c : a.CompareTo(b);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal ReadOnlySpan<int> TokensAt(int node)
        {
            int token = _nodeToken[node];
            return token >= 0 ? _nodeToken.AsSpan(node, 1)
                : token == -1 ? ReadOnlySpan<int>.Empty : _aliasLists[-2 - token];
        }

        /// <summary>Whether <paramref name="tokenId"/> is in the trie: a mask can admit it only then. Control tokens
        /// (<see cref="SpecialTokenIds"/>), ids outside the vocabulary and ids with no bytes never are.</summary>
        internal bool InTrie(int tokenId) => (uint)tokenId < (uint)_inTrie.Length && _inTrie[tokenId];

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal int ChildStart(int node) => _childStart[node];

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal int ChildEnd(int node) => _childStart[node + 1];

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal byte EdgeByte(int edge) => _childByte[edge];

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal int EdgeNode(int edge) => _childNode[edge];

        /// <summary>A token that ends at <paramref name="node"/> (the first of several sharing its bytes), or -1.</summary>
        internal int TokenAt(int node)
        {
            int token = _nodeToken[node];
            return token >= -1 ? token : _aliasLists[-2 - token][0];
        }
    }
}
