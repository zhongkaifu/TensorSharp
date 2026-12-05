// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;

namespace TensorSharp.Models;

public sealed partial class Qwen4ExpRuntimeModel
{
    /// <summary>Read and convert each distinct PLE row once, then place it back at every requested index.</summary>
    internal sealed class PleRowPlan
    {
        private readonly int[] _sourceRows;
        internal int[] UniqueIds { get; }
        internal int RequestedRows => _sourceRows.Length;

        private PleRowPlan(int[] uniqueIds, int[] sourceRows)
        {
            UniqueIds = uniqueIds;
            _sourceRows = sourceRows;
        }

        internal static PleRowPlan TryCreate(int[] ids)
        {
            if (ids.Length < PleExplicitReadMinRows) return null;

            // Keep the ordinary gather unless at least one eighth of its reads can be saved.
            int maxUnique = (int)(7L * ids.Length / 8);
            var slots = new Dictionary<int, int>();
            var sourceRows = new int[ids.Length];
            for (int i = 0; i < ids.Length; i++)
            {
                if (!slots.TryGetValue(ids[i], out int slot))
                {
                    slot = slots.Count;
                    if (slot >= maxUnique) return null;
                    slots.Add(ids[i], slot);
                }
                sourceRows[i] = slot;
            }
            var uniqueIds = new int[slots.Count];
            foreach (var (id, slot) in slots) uniqueIds[slot] = id;
            return new PleRowPlan(uniqueIds, sourceRows);
        }

        internal void Expand<T>(T[] buffer, int width)
        {
            // Unique rows occupy the front of the final buffer in first-appearance order.
            // The source slot of request i is at most i. Expanding backwards therefore never
            // overwrites a row needed by a later copy, including non-adjacent duplicates.
            for (int i = RequestedRows - 1; i >= 0; i--)
            {
                int source = _sourceRows[i];
                if (source != i)
                    buffer.AsSpan(source * width, width).CopyTo(buffer.AsSpan(i * width, width));
            }
        }
    }
}
