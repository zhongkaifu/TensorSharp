// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// MiniMax-H3-Image's text prefix cache. An edit's presentation is its pictures' rows (for each, the label "Picture i: ", the
// vision start marker, a pad a merged patch, the end marker) and then the prompt's, through a causal trunk: a picture row
// sees only the rows before it, so the rows before the prompt are the same function of the same pictures whatever the
// prompt. A three-picture edit is about 3,100 picture rows and 150 prompt rows; a retry with the same pictures and a
// reworded prompt ran all of them again. The cache keeps, for the last edits' picture rows, every layer's keys and values
// (MiniMaxH3TextKeyValues) and their layer-50 rows, and an edit that starts with the same rows computes only the rest
// against them (MiniMaxH3TextEncoder.EncodeRows).
//
// Exact or not. The rows before the prompt are the same function of the pictures, but the bits a backend's kernels give a
// row can still depend on the sequence around it: the trunk's attention runs in query blocks whose size and ends follow the
// whole sequence's length (MiniMaxH3ImageConditioner.QueryChunkFor), so a row's softmax and its sum over the values span
// the keys up to its block's end, masked past the row. Measured and read from the kernels, on ggml-metal a row gets the
// same bits from any of those spans while (a) the span's length is a multiple of 4 in both or in neither (kernel_soft_max's
// float4 variant sums each thread's share in four lanes, the scalar one in one; the masked tail adds exact zeros either
// way), (b) its query block and the call's rows are more than 16 rows (the product kernels: kernel_mul_mm over its fixed
// K tiles above 16 src1 rows, few-row kernels below), and (c) the mask is the same type (F32 for the whole scores, F16 for
// blocks). A row's class records those, and a kept row stands in for a fresh encode's only where the classes agree: then
// the conditioning is the fresh encode's, byte for byte, and the reuse is on by default (ggml_metal). Elsewhere the
// products' kernels depend on the row count (ggml-cuda's MMQ splits K across blocks by the tile count, cuBLAS and its F32
// vector kernel differ for the scores), so nothing is exact and the reuse is an opt-in approximation
// (DiffusionRequest.ReuseTextEncoderKv), which on ggml_metal also reuses rows whose classes disagree.
//
// Keys. An entry is the presentation's rows before the prompt: token ids, each picture's pad span and content key
// (ContentKey.Of, which takes the picture's size and so its grid, its M-RoPE positions and its DeepStack taps), and each
// row's class. The longest common prefix of rows decides what is reused, so an edit whose first picture is the same and
// whose second is not reuses the first picture's rows. The cache belongs to one conditioner: one encoder file on one
// backend, whose weights never change (the text encoder takes no LoRA: MiniMax-H3-Image's adapters update the denoiser's
// projections only). Flash attention (a measurement seam) bypasses it.
using System;
using System.Collections.Generic;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Runtime;

namespace TensorSharp.Models.MiniMaxH3Image
{
    /// <summary>The rows of an edit's presentation the prefix cache reads: token ids, the rows before the prompt and each
    /// picture's pad span and content key.</summary>
    internal sealed class TextPresentation
    {
        public TextPresentation(int[] ids, int prefixRows, (int Start, int Count, string Key)[] pictures)
        {
            Ids = ids ?? throw new ArgumentNullException(nameof(ids));
            Pictures = pictures ?? throw new ArgumentNullException(nameof(pictures));
            if (prefixRows < 0 || prefixRows > ids.Length) throw new ArgumentOutOfRangeException(nameof(prefixRows));
            PrefixRows = prefixRows;
        }

        public int[] Ids { get; }

        /// <summary>The rows before the prompt (through the last picture's end marker).</summary>
        public int PrefixRows { get; }

        public (int Start, int Count, string Key)[] Pictures { get; }
    }

    /// <summary>One kept prefix: its rows' ids, pictures and classes, every layer's keys and values, its layer-50 rows.</summary>
    internal sealed class TextPrefixEntry : IDisposable
    {
        public TextPrefixEntry(int[] ids, (int Start, int Count, string Key)[] pictures, byte[] classes,
                               MiniMaxH3TextKeyValues keyValues, float[] hidden, int width)
        {
            Ids = ids;
            Pictures = pictures;
            Classes = classes;
            KeyValues = keyValues;
            Hidden = hidden;
            Width = width;
            if (classes.Length != ids.Length || keyValues.Rows != ids.Length || hidden.LongLength != (long)ids.Length * width)
                throw new ArgumentException("a kept prefix needs one id, class, key and value row and hidden row a row.");
        }

        public int[] Ids { get; }
        public (int Start, int Count, string Key)[] Pictures { get; }
        public byte[] Classes { get; }
        public MiniMaxH3TextKeyValues KeyValues { get; }
        /// <summary>[rows][width] layer-50 rows.</summary>
        public float[] Hidden { get; }
        public int Width { get; }
        public int Rows => Ids.Length;

        public long Bytes => KeyValues.Bytes + Hidden.LongLength * sizeof(float) + Ids.LongLength * (sizeof(int) + 1);

        public void Dispose() => KeyValues.Dispose();
    }

    /// <summary>A lookup's answer: the entry and how many of its rows stand in for this edit's (0: none), and whether they
    /// give the fresh encode's bits.</summary>
    internal readonly record struct TextPrefixMatch(TextPrefixEntry Entry, int Rows, bool Exact);

    /// <summary>The kept prefixes: a least-recently-used list bounded by entries and bytes. Not thread-safe (the conditioner
    /// encodes under its lock).</summary>
    internal sealed class MiniMaxH3ImageTextPrefix : IDisposable
    {
        /// <summary>Prefixes kept (a three-picture edit's is about 1.3 GB: 0.4 MB of keys and values a row).</summary>
        internal const int DefaultEntries = 2;
        internal const long DefaultBytes = 2L << 30;

        /// <summary>A row the kernels may give other bits next to other rows: never reused exactly.</summary>
        internal const byte Unique = 0xFF;

        /// <summary>The fewest rows a query block or a call takes ggml-metal's matrix product kernel at
        /// (kernel_mul_mm above GGML_METAL_MMA_ROWS_MAX, 16, src1 rows).</summary>
        internal const int MetalMatrixRows = 17;

        private readonly LinkedList<TextPrefixEntry> _entries = new();
        private readonly int _capacity;
        private readonly long _maxBytes;
        private long _bytes;

        public MiniMaxH3ImageTextPrefix(int capacity = DefaultEntries, long maxBytes = DefaultBytes)
        {
            if (capacity < 0) throw new ArgumentOutOfRangeException(nameof(capacity));
            _capacity = capacity;
            _maxBytes = maxBytes;
        }

        public int Count => _entries.Count;
        public long Bytes => _bytes;
        public long MaxBytes => _maxBytes;
        public long Hits { get; private set; }
        public long Misses { get; private set; }

        /// <summary>Whether an entry of <paramref name="bytes"/> could be kept at all.</summary>
        public bool Fits(long bytes) => _capacity > 0 && bytes <= _maxBytes;

        /// <summary>Whether a backend's kernels give a kept row the fresh encode's bits under the classes' rules (ggml-metal).</summary>
        internal static bool ExactOn(BackendType backend) => backend == BackendType.GgmlMetal;

        /// <summary>
        /// Each of the first <paramref name="rows"/> rows' class in a <paramref name="total"/>-row sequence whose attention runs
        /// <paramref name="queryChunk"/>-row query blocks (0, or not below total: the whole scores): bit 0 its block's key
        /// span is a multiple of 4, bit 1 the blocks' F16 masks; <see cref="Unique"/> in a block of fewer than
        /// <see cref="MetalMatrixRows"/> rows, in a call of fewer, or on a backend that is not exact.
        /// </summary>
        internal static byte[] Classes(BackendType backend, int total, int queryChunk, int rows)
        {
            var classes = new byte[rows];
            if (!ExactOn(backend) || total < MetalMatrixRows)
            {
                Array.Fill(classes, Unique);
                return classes;
            }
            bool blocks = queryChunk > 0 && queryChunk < total;
            for (int q = 0; q < rows; q++)
            {
                var (start, end) = Block(q, total, queryChunk);
                classes[q] = end - start < MetalMatrixRows ? Unique
                    : (byte)((end % 4 == 0 ? 1 : 0) | (blocks ? 2 : 0));
            }
            return classes;
        }

        /// <summary>Row <paramref name="q"/>'s query block [Start, End) (End is its key span, causal).</summary>
        internal static (int Start, int End) Block(int q, int total, int queryChunk)
        {
            if (queryChunk <= 0 || queryChunk >= total) return (0, total);
            int start = q / queryChunk * queryChunk;
            return (start, Math.Min(start + queryChunk, total));
        }

        /// <summary>
        /// The kept rows that stand in for <paramref name="presentation"/>'s (whose rows' classes, for this encode's
        /// sequence, are <paramref name="classes"/>): the entry with the most, and how many. Exactly: rows the same and of
        /// the same class, then fewer so that the rows computed take the kernels a fresh encode's take (the call and the
        /// query block it starts in above 16 rows). <paramref name="approximate"/>: every row the same (the exact count is
        /// still reported in <see cref="TextPrefixMatch.Exact"/>). No match is (null, 0, false).
        /// </summary>
        public TextPrefixMatch Find(TextPresentation presentation, byte[] classes, int queryChunk, bool approximate)
        {
            TextPrefixMatch match = Best(presentation, classes, queryChunk, approximate);
            if (match.Entry == null)
            {
                Misses++;
                return match;
            }
            Hits++;
            _entries.Remove(match.Entry);
            _entries.AddFirst(match.Entry);
            return match;
        }

        /// <summary>The rows <see cref="Find"/> would reuse, with no change to the order or the counts (the residency
        /// estimate's).</summary>
        public int Peek(TextPresentation presentation, byte[] classes, int queryChunk, bool approximate) =>
            Best(presentation, classes, queryChunk, approximate).Rows;

        private TextPrefixMatch Best(TextPresentation presentation, byte[] classes, int queryChunk, bool approximate)
        {
            ArgumentNullException.ThrowIfNull(presentation);
            ArgumentNullException.ThrowIfNull(classes);
            if (classes.Length != presentation.PrefixRows)
                throw new ArgumentException("one class a row before the prompt.", nameof(classes));
            TextPrefixEntry best = null;
            int bestRows = 0, bestExact = 0;
            foreach (TextPrefixEntry entry in _entries)
            {
                int same = SameRows(entry, presentation);
                int exact = ExactRows(entry, classes, same, presentation.Ids.Length, queryChunk);
                int rows = approximate ? same : exact;
                if (rows > bestRows)
                {
                    best = entry;
                    bestRows = rows;
                    bestExact = exact;
                }
            }
            return best == null ? new TextPrefixMatch(null, 0, false) : new TextPrefixMatch(best, bestRows, bestRows <= bestExact);
        }

        /// <summary>The leading rows <paramref name="entry"/> and <paramref name="presentation"/> share: the same ids, within
        /// the presentation's rows before the prompt, and every picture whose pads start before them the same picture.</summary>
        internal static int SameRows(TextPrefixEntry entry, TextPresentation presentation)
        {
            int limit = Math.Min(entry.Rows, presentation.PrefixRows);
            int same = 0;
            while (same < limit && entry.Ids[same] == presentation.Ids[same]) same++;
            for (int i = 0; i < entry.Pictures.Length && i < presentation.Pictures.Length; i++)
            {
                var (start, count, key) = entry.Pictures[i];
                if (start >= same) break;
                var other = presentation.Pictures[i];
                if (other.Start != start || other.Count != count || !string.Equals(other.Key, key, StringComparison.Ordinal))
                    return Math.Min(same, Math.Min(start, other.Start));
            }
            return same;
        }

        /// <summary>Of the <paramref name="same"/> shared rows, the leading ones a <paramref name="total"/>-row encode's rows
        /// get the same bits from (see <see cref="Find"/>); 0 when it would leave too few rows to compute.</summary>
        internal static int ExactRows(TextPrefixEntry entry, byte[] classes, int same, int total, int queryChunk)
        {
            int rows = 0;
            while (rows < same && classes[rows] != Unique && entry.Classes[rows] == classes[rows]) rows++;
            return KernelSafeRows(rows, total, queryChunk);
        }

        /// <summary>At most <paramref name="rows"/> past rows such that the rest of a <paramref name="total"/>-row sequence
        /// takes the matrix kernels a whole encode's rows take: the call over the rest, and the query block its first row
        /// falls in, at least <see cref="MetalMatrixRows"/> rows (a block of fewer is computed whole).</summary>
        internal static int KernelSafeRows(int rows, int total, int queryChunk)
        {
            if (total - rows < MetalMatrixRows) rows = total - MetalMatrixRows;
            if (rows <= 0) return 0;
            var (start, end) = Block(rows, total, queryChunk);
            if (rows > start && end - rows < MetalMatrixRows) rows = Math.Max(start, end - MetalMatrixRows);
            return Math.Max(rows, 0);
        }

        /// <summary>Keep <paramref name="entry"/> as the most recent; the least recent go while the bounds are passed (their
        /// memory freed). An entry over the byte bound alone is not kept (and is disposed).</summary>
        public void Add(TextPrefixEntry entry)
        {
            ArgumentNullException.ThrowIfNull(entry);
            if (!Fits(entry.Bytes))
            {
                entry.Dispose();
                return;
            }
            _entries.AddFirst(entry);
            _bytes += entry.Bytes;
            while (_entries.Count > _capacity || _bytes > _maxBytes)
            {
                TextPrefixEntry last = _entries.Last.Value;
                _entries.RemoveLast();
                _bytes -= last.Bytes;
                last.Dispose();
            }
        }

        public void Clear()
        {
            foreach (TextPrefixEntry entry in _entries) entry.Dispose();
            _entries.Clear();
            _bytes = 0;
        }

        public void Dispose() => Clear();
    }
}
