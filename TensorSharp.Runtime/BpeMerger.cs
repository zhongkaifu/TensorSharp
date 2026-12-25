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
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Tasks;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// The merges of a BPE vocabulary: of a piece's adjacent pairs the one with the lowest rank merges first, the leftmost
    /// among equals, until none of them merges. Symbols are token ids and a pair's rank is one lookup of two ids.
    /// <para>A key string built for every pair and a red-black tree of the pairs took 135 ms for 32K tokens of prose with Gemma
    /// 4's vocabulary (a paragraph is one piece there, too long for the tokenizer's piece cache) and twice that where the text
    /// is the system message, whose own tokens are counted too: 0.27 of a prompt's 3.7 s before its first token.</para>
    /// </summary>
    internal sealed class BpeMerger
    {
        // A pair of symbols (its left id above its right one; Free where the slot has none), its rank and its token.
        private struct Merge
        {
            public long Pair;
            public int Rank, Token;
        }

        private const long Free = -1;

        // Below this many merges they are not worth more than one thread, or one of their own.
        private const int ManyMerges = 1 << 14;

        private readonly Dictionary<string, int>.AlternateLookup<ReadOnlySpan<char>> _tokens;
        private readonly int _vocabSize;

        // Half full at most, probed slot after slot: a lookup reads one cache line, or two.
        private readonly Merge[] _merges;
        private readonly int _shift;

        // Parts of merges that are no tokens themselves, by ids past the vocabulary's.
        private readonly Dictionary<string, int>.AlternateLookup<ReadOnlySpan<char>>? _parts;

        /// <summary>The merges of a vocabulary, made beside its caller where they are many: half a million of them (Gemma 4)
        /// take 0.1-0.2 s, which a model's load does not wait for.</summary>
        internal static Task<BpeMerger> Start(Dictionary<string, int> tokens, int vocabSize, string[] merges)
            => merges.Length < ManyMerges
                ? Task.FromResult(new BpeMerger(tokens, vocabSize, merges))
                : Task.Run(() => new BpeMerger(tokens, vocabSize, merges));

        /// <param name="tokens">The id of each token's text; every id is below <paramref name="vocabSize"/>.</param>
        /// <param name="merges">"left right", in rank order; of equal ones the first counts.</param>
        internal BpeMerger(Dictionary<string, int> tokens, int vocabSize, string[] merges)
        {
            _tokens = tokens.GetAlternateLookup<ReadOnlySpan<char>>();
            _vocabSize = vocabSize;
            var found = new (int Left, int Right, int Token)[merges.Length];
            if (merges.Length < ManyMerges)
                for (int i = 0; i < merges.Length; i++) found[i] = Find(merges[i]);
            else
                Parallel.For(0, merges.Length, i => found[i] = Find(merges[i]));

            Dictionary<string, int>? parts = null;
            _merges = new Merge[BitOperations.RoundUpToPowerOf2((uint)Math.Max(merges.Length, 8) * 2)];
            _shift = 64 - BitOperations.Log2((uint)_merges.Length);
            for (int i = 0; i < _merges.Length; i++) _merges[i].Pair = Free;
            for (int i = 0; i < merges.Length; i++)
            {
                (int left, int right, int token) = found[i];
                // Never applied: its result is no token, or it is not two parts (no symbol holds a space).
                if (token < 0) continue;
                int space = merges[i].IndexOf(' ');
                if (left < 0) left = Part(merges[i][..space]);
                if (right < 0) right = Part(merges[i][(space + 1)..]);
                ref Merge slot = ref SlotOf((long)left << 32 | (uint)right);
                if (slot.Pair == Free) slot = new Merge { Pair = (long)left << 32 | (uint)right, Rank = i, Token = token };
            }
            _parts = parts?.GetAlternateLookup<ReadOnlySpan<char>>();

            int Part(string text)
            {
                parts ??= new Dictionary<string, int>(StringComparer.Ordinal);
                if (!parts.TryGetValue(text, out int id)) parts.Add(text, id = vocabSize + parts.Count);
                return id;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private (int Left, int Right, int Token) Find(string merge)
        {
            int space = merge.IndexOf(' ');
            if (space <= 0 || space == merge.Length - 1 || merge.IndexOf(' ', space + 1) >= 0) return (-1, -1, -1);
            ReadOnlySpan<char> left = merge.AsSpan(0, space), right = merge.AsSpan(space + 1);
            char[]? rented = null;
            Span<char> joined = merge.Length <= 256 ? stackalloc char[256] : (rented = ArrayPool<char>.Shared.Rent(merge.Length));
            left.CopyTo(joined);
            right.CopyTo(joined[left.Length..]);
            int token = Id(joined[..(merge.Length - 1)]);
            if (rented != null) ArrayPool<char>.Shared.Return(rented);
            return (Id(left), Id(right), token);

            int Id(ReadOnlySpan<char> text) => _tokens.TryGetValue(text, out int id) ? id : -1;
        }

        /// <summary>The slot of <paramref name="pair"/>, or the free one it would take.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private ref Merge SlotOf(long pair)
        {
            Merge[] merges = _merges;
            for (int i = (int)((ulong)pair * 0x9E3779B97F4A7C15UL >> _shift); ; i = (i + 1) & (merges.Length - 1))
                if (merges[i].Pair == pair || merges[i].Pair == Free) return ref merges[i];
        }

        /// <summary>
        /// Append the tokens of <paramref name="text"/>. Its symbols are its code points, or with
        /// <paramref name="codePoints"/> false its UTF-16 units (a byte alphabet's). One no token spells goes to
        /// <paramref name="unknown"/>, or is left out where that is null.
        /// </summary>
        // Optimized from its first call on: a server's first prompts run it a few hundred times in all.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal void Encode(ReadOnlySpan<char> text, bool codePoints, List<int> ids, Action<string, List<int>>? unknown)
        {
            if (text.IsEmpty) return;
            // Per symbol: its id, its neighbours, where it starts, and the pair it makes with the next one: rank (-1: none, or
            // the symbol has merged into the one before it) and token.
            int[] ints = ArrayPool<int>.Shared.Rent(text.Length * 6);
            // Every merge takes one pair out and puts two in at most.
            long[] heap = ArrayPool<long>.Shared.Rent(text.Length * 2);
            try
            {
                Span<int> id = ints.AsSpan(0, text.Length), prev = ints.AsSpan(text.Length, text.Length),
                    next = ints.AsSpan(text.Length * 2, text.Length), start = ints.AsSpan(text.Length * 3, text.Length),
                    rank = ints.AsSpan(text.Length * 4, text.Length), token = ints.AsSpan(text.Length * 5, text.Length);
                int count = 0;
                for (int at = 0; at < text.Length; count++)
                {
                    int units = 1;
                    bool valid = true;
                    if (codePoints && char.IsSurrogate(text[at]))
                        valid = Rune.DecodeFromUtf16(text[at..], out _, out units) == OperationStatus.Done;
                    id[count] = SymbolId(valid ? text.Slice(at, units) : "�");
                    prev[count] = count - 1;
                    next[count] = count + 1;
                    start[count] = at;
                    at += units;
                }

                int pairs = 0;
                for (int i = 0; i < count - 1; i++)
                    if (Pair(id[i], id[i + 1], out rank[i], out token[i]))
                        heap[pairs++] = (long)rank[i] << 32 | (uint)i;
                rank[count - 1] = -1;
                for (int i = pairs / 2 - 1; i >= 0; i--) SiftDown(heap, i, pairs);

                while (pairs > 0)
                {
                    long best = heap[0];
                    heap[0] = heap[--pairs];
                    SiftDown(heap, 0, pairs);
                    int a = (int)best;
                    // A pair one of whose symbols has merged with its other neighbour since.
                    if (rank[a] != (int)(best >> 32)) continue;
                    int b = next[a], after = next[b], before = prev[a];
                    id[a] = token[a];
                    next[a] = after;
                    rank[a] = rank[b] = -1;
                    if (after < count)
                    {
                        prev[after] = a;
                        if (Pair(id[a], id[after], out rank[a], out token[a])) Push(heap, ref pairs, (long)rank[a] << 32 | (uint)a);
                    }
                    if (before >= 0 && Pair(id[before], id[a], out rank[before], out token[before]))
                        Push(heap, ref pairs, (long)rank[before] << 32 | (uint)before);
                }

                for (int i = 0; i < count; i = next[i])
                {
                    if ((uint)id[i] < (uint)_vocabSize) ids.Add(id[i]);
                    // Only single symbols: a merge's result is a token.
                    else unknown?.Invoke(codePoints ? RuneAt(text[start[i]..]).ToString() : text[start[i]].ToString(), ids);
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(ints);
                ArrayPool<long>.Shared.Return(heap);
            }

            static Rune RuneAt(ReadOnlySpan<char> text)
            {
                Rune.DecodeFromUtf16(text, out Rune rune, out _);
                return rune;
            }
        }

        private int SymbolId(ReadOnlySpan<char> symbol)
            => _tokens.TryGetValue(symbol, out int id) || _parts is { } parts && parts.TryGetValue(symbol, out id) ? id : -1;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private bool Pair(int left, int right, out int rank, out int token)
        {
            rank = token = -1;
            if (left < 0 || right < 0) return false;
            ref Merge merge = ref SlotOf((long)left << 32 | (uint)right);
            if (merge.Pair == Free) return false;
            (rank, token) = (merge.Rank, merge.Token);
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Push(long[] heap, ref int count, long pair)
        {
            int i = count++;
            while (i > 0 && heap[(i - 1) / 2] > pair)
            {
                heap[i] = heap[(i - 1) / 2];
                i = (i - 1) / 2;
            }
            heap[i] = pair;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void SiftDown(long[] heap, int i, int count)
        {
            if (i >= count) return;
            long pair = heap[i];
            for (int child; (child = 2 * i + 1) < count; i = child)
            {
                if (child + 1 < count && heap[child + 1] < heap[child]) child++;
                if (heap[child] >= pair) break;
                heap[i] = heap[child];
            }
            heap[i] = pair;
        }
    }
}
