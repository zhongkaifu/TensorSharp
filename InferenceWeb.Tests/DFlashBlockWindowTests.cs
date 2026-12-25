// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>What a DFlash block's rows see of their ring (<see cref="DFlashBlockWindow"/>): the mask opens the cells that the rule opens
/// cell by cell, and the spans name the same cells wherever those are one run.</summary>
public sealed class DFlashBlockWindowTests
{
    private const ushort Open = 0, Closed = 0xFC00;

    /// <summary>The rule, cell by cell: the position each cell holds, and the block's rows over them.</summary>
    private static bool Sees(DFlashBlockWindow w, (int From, int End) held, int p, int b, int s, int cell)
    {
        for (int i = 0; i < b; i++)
            if ((p + i) % w.RingRows == cell) return !w.Causal || i <= s;
        for (int q = held.From; q < held.End; q++)
            if (q % w.RingRows == cell) return q < p && (w.BeforeAnchor ? p - q <= w.Window : p + s - q < w.Window);
        return false;
    }

    [Fact]
    public void TheMaskAndTheSpansOpenTheCellsOfTheWindow()
    {
        var random = new Random(12);
        int runs = 0, broken = 0, wrapped = 0, empty = 0;
        for (int round = 0; round < 20000; round++)
        {
            int ring = random.Next(4, 40), b = random.Next(1, Math.Min(9, ring)), p = random.Next(0, 4 * ring);
            var w = new DFlashBlockWindow(ring, random.Next(1, ring + 1), random.Next(2) == 0, random.Next(2) == 0);
            // The ring's last row is right before the block, or further back (rows missing), or it holds rows of a rejected window past it.
            int end = Math.Max(0, p + (random.Next(4) switch { 0 => -random.Next(1, 5), 1 => random.Next(1, 5), _ => 0 }));
            int from = Math.Max(0, end - random.Next(0, ring + 1));
            int cells = Math.Max(end, p + b) <= ring ? random.Next(Math.Max(end, p + b), ring + 1) : ring;
            var mask = new ushort[cells * b];
            Array.Fill(mask, (ushort)0x1234);
            w.FillMask(mask, (from, end), p, b, cells);
            for (int s = 0; s < b; s++)
                for (int cell = 0; cell < cells; cell++)
                    if (mask[s * cells + cell] != (Sees(w, (from, end), p, b, s, cell) ? Open : Closed))
                        Assert.Fail($"{w}, held {from}..{end}, {b} rows at {p}: row {s}, cell {cell} of {cells} is {mask[s * cells + cell]:X4}");
            if (cells < ring) continue;
            var spans = new int[2 * b];
            if (!w.TryFillSpans(spans, (from, end), p, b))
            {
                // Rows missing before the block, some of which a row sees beyond the gap.
                Assert.True(end < p && Enumerable.Range(0, b).Any(s => Enumerable.Range(from, end - from).Any(q => w.BeforeAnchor ? p - q <= w.Window : p + s - q < w.Window)),
                    $"{w}, held {from}..{end}, {b} rows at {p}: no spans");
                broken++;
                continue;
            }
            for (int s = 0; s < b; s++)
            {
                (int first, int count) = (spans[2 * s], spans[2 * s + 1]);
                Assert.InRange(first, 0, ring - 1);
                Assert.InRange(count, 1, ring);
                for (int cell = 0; cell < ring; cell++)
                    if (((cell - first + ring) % ring < count) != (mask[s * ring + cell] == Open))
                        Assert.Fail($"{w}, held {from}..{end}, {b} rows at {p}: row {s} sees {count} cells from {first} on, but cell {cell} is {mask[s * ring + cell]:X4}");
                if (first + count > ring) wrapped++;
                if (count <= b) empty++;
            }
            runs++;
        }
        Assert.True(runs > 5000 && broken > 100 && wrapped > 5000 && empty > 100, $"{runs} runs, {broken} broken, {wrapped} round the end, {empty} without context");
    }
}
