// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Models
{
    /// <summary>
    /// What the rows of a DFlash block see of the ring that keeps their request's context, whose <paramref name="RingRows"/> cells hold
    /// position q in cell q % RingRows. Row s of a block at position p sees, of the positions q before the block that the ring holds,
    /// those with (p + s) - q &lt; <paramref name="Window"/>, as the per-op drafter's window mask does (with
    /// <paramref name="BeforeAnchor"/> those with p - q &lt;= Window, the same for every row), and of the block's own rows, which the step
    /// writes over the oldest positions, all of them, or with <paramref name="Causal"/> those up to its own. It follows from the ring's
    /// bookkeeping alone, so nothing is read back.
    /// </summary>
    internal readonly record struct DFlashBlockWindow(int RingRows, int Window, bool BeforeAnchor, bool Causal)
    {
        /// <summary>The positions before a block at <paramref name="p"/> that its row <paramref name="s"/> sees, of those from
        /// <c>held.From</c> up to <c>held.End</c>.</summary>
        private (int From, int End) Before((int From, int End) held, int p, int s)
            => (Math.Max(held.From, BeforeAnchor ? p - Window : p + s - Window + 1), Math.Min(held.End, p));

        /// <summary>The additive mask [cells, b] (F16: 0 where a cell is open, else -infinity) of a block of <paramref name="b"/> rows at
        /// <paramref name="p"/> over the first <paramref name="cells"/> cells of its ring, which reach past every position in question
        /// unless they are all of them.</summary>
        public void FillMask(Span<ushort> mask, (int From, int End) held, int p, int b, int cells)
        {
            const ushort open = 0, closed = 0xFC00;
            for (int s = 0; s < b; s++)
            {
                Span<ushort> row = mask.Slice(s * cells, cells);
                row.Fill(closed);
                (int from, int end) = Before(held, p, s);
                if (end > from)
                {
                    int first = from % RingRows, ahead = Math.Min(end - from, RingRows - first);
                    row.Slice(first, ahead).Fill(open);
                    row[..(end - from - ahead)].Fill(open);
                }
                for (int i = 0; i < b; i++) row[(p + i) % RingRows] = !Causal || i <= s ? open : closed;
            }
        }

        /// <summary>The same for a whole ring as a pair a row: the first open cell, and how many are open from there on, round the ring's
        /// end. False where a row's open cells are no such run (the ring misses rows right before the block).</summary>
        public bool TryFillSpans(Span<int> spans, (int From, int End) held, int p, int b)
        {
            for (int s = 0; s < b; s++)
            {
                (int from, int end) = Before(held, p, s);
                if (end <= from) from = end = p;
                if (end < p) return false;
                from = Math.Max(from, p + b - RingRows);   // the block's rows lie over the older ones
                spans[2 * s] = from % RingRows;
                spans[2 * s + 1] = p + (Causal ? s : b - 1) - from + 1;
            }
            return true;
        }
    }
}
