// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;

namespace TensorSharp.Models
{
    /// <summary>
    /// Rotary positions, once for every family: the KV index of a row, or, for a family with a
    /// multi-axis rotary (Qwen-VL's interleaved M-RoPE), the (T, H, W) rows of a position table the
    /// prompt expander stages for the next forward. A media span occupies more KV rows than rotary
    /// positions, so past a table every row of the sequence rotates at KV index + a per-sequence
    /// delta, which the slot carries (and checkpoints keep), with the rows from which each delta held:
    /// a sequence cut back to before a span goes on with the delta from before it.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Rotated pairs per axis (T, H, W, extra) of a multi-axis rotary (ggml's interleaved
        /// M-RoPE), or null for scalar positions.</summary>
        protected virtual int[] RotarySections => null;

        /// <summary>From KV index <paramref name="Row"/> on, text rotates at KV index + <paramref name="Delta"/>.</summary>
        internal readonly record struct RopeOffset(int Row, int Delta);

        // The active sequence's rotary deltas in row order (see Slot.RopeOffsets) and the table staged for the next forward.
        private RopeOffset[] _ropeOffsets = [];
        private int[] _pendingPositionTable;

        /// <summary>The delta of the rows to come; null (a model without its fields, in tests) and empty: 0.</summary>
        private static int DeltaOf(RopeOffset[] offsets) => offsets is [.., var last] ? last.Delta : 0;

        private int _ropeDelta => DeltaOf(_ropeOffsets);

        /// <summary>The deltas that hold for the first <paramref name="rows"/> rows of a sequence with these.</summary>
        private static RopeOffset[] OffsetsUpTo(RopeOffset[] offsets, int rows)
            => offsets is [.., var last] && last.Row > rows ? offsets.Where(o => o.Row <= rows).ToArray() : offsets ?? [];

        /// <summary>The deltas of a sequence that goes on from row <paramref name="start"/> with the <paramref name="rows"/> rows of a
        /// position table: a new one from every text row (T = H = W) that no longer continues the last, and the one that holds
        /// after the table's last row. (A cut never falls inside a media span: what a span's own rows say of it is not used.)</summary>
        private static RopeOffset[] OffsetsAfter(RopeOffset[] offsets, ReadOnlySpan<int> table, int rows, int start)
        {
            var result = new List<RopeOffset>(OffsetsUpTo(offsets, start));
            void Note(int row, int delta)
            {
                if (delta != (result.Count == 0 ? 0 : result[^1].Delta)) result.Add(new(row, delta));
            }
            for (int i = 0; i < rows; i++)
                if (table[3 * i] == table[3 * i + 1] && table[3 * i] == table[3 * i + 2])
                    Note(start + i, table[3 * i] - (start + i));
            Note(start + rows, Qwen35RopePositions.DeltaAfterRows(table, rows, start + rows));
            return result.ToArray();
        }

        /// <summary>The active sequence's rotary delta (tests, diagnostics).</summary>
        internal int ActiveRopeDelta => _ropeDelta;

        /// <summary>Stage the flat (T, H, W) rotary positions of the next forward's rows.</summary>
        protected void StagePositionTable(int[] flatThw)
        {
            if (RotarySections == null)
                throw new NotSupportedException($"{Config.Architecture} has no multi-axis rotary.");
            _pendingPositionTable = flatThw;
        }

        /// <summary>
        /// The rotary positions of a forward of <paramref name="rows"/> rows at KV index
        /// <paramref name="start"/>, settling the sequence's delta first: with a staged table the delta
        /// becomes the one that holds after these rows (the table drives them, unless every row is
        /// text at KV index + delta: the scalar form is the same rotation); without one, a forward
        /// from index 0 starts a new history (delta 0) and any other continues the delta.
        /// </summary>
        private TokenPositions BeginRotaryPositions(int start, int rows)
        {
            int[] table = _pendingPositionTable;
            _pendingPositionTable = null;
            if (table != null && rows > 0 && table.Length >= 3 * rows)
            {
                _ropeOffsets = OffsetsAfter(start == 0 ? [] : _ropeOffsets, table, rows, start);
                if (table.Length > 3 * rows)
                    _pendingPositionTable = table[(3 * rows)..];   // the rest of a chunked prompt
                if (!Qwen35RopePositions.IsScalarContinuation(table, rows, start, _ropeDelta))
                    return TokenPositions.Contiguous(start, rows).WithRotary(0, table.Length == 3 * rows ? table : table[..(3 * rows)]);
            }
            else if (start == 0)
            {
                _ropeOffsets = [];
            }
            return TokenPositions.Contiguous(start, rows).WithRotary(_ropeDelta, null);
        }

        /// <summary>ggml_rope_multi's positions for a table: [4 * rows], one block per axis (the extra axis 0).</summary>
        private static int[] AxisMajorPositions(int[] flatThw, int rows)
        {
            var result = new int[4 * rows];
            for (int i = 0; i < rows; i++)
            {
                result[i] = flatThw[3 * i];
                result[rows + i] = flatThw[3 * i + 1];
                result[2 * rows + i] = flatThw[3 * i + 2];
            }
            return result;
        }
    }
}
