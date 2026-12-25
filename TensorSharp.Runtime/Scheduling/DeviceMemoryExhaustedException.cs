// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// A unified step found no device memory for its compute even after the model freed what it holds for speed (its cached
    /// graphs, kept arenas, idle slots' copies) and ran its requests in smaller pieces. <see cref="RowsRun"/> says how far
    /// each request got: a piece that found no memory ran nothing, so a request either ran its rows, some leading rows of
    /// its prompt chunk, or none. The executor completes what ran and takes the rest again at a later step (a decode row
    /// keeps the token it drew), as requests that finish free their memory. Where the step's requests are every one running and
    /// none ran, some give their slots back for the others and wait; only a request alone fails.
    /// </summary>
    public sealed class DeviceMemoryExhaustedException : InvalidOperationException
    {
        public DeviceMemoryExhaustedException(string message, Exception inner, IReadOnlyDictionary<string, int>? rowsRun = null,
            long neededBytes = -1, long freeBytes = -1)
            : base(message, inner) => (RowsRun, NeededBytes, FreeBytes) = (rowsRun, neededBytes, freeBytes);

        /// <summary>The device bytes the step's largest allocation asked for (-1: not known).</summary>
        public long NeededBytes { get; }

        /// <summary>The device bytes free when it was refused (-1: not known).</summary>
        public long FreeBytes { get; }

        /// <summary>Per request of the step, the rows of it that ran (a request it does not name ran none; -1: the step ended between
        /// two of its layers, with its recurrent state past the rows before it, so nothing may run on it again); null where the
        /// model does not say.</summary>
        public IReadOnlyDictionary<string, int>? RowsRun { get; }
    }
}
