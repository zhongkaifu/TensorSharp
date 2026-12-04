// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Graph
{
    /// <summary>An executor that keeps device copies of mutable state keyed by host address.</summary>
    public interface IHostStateGraphExecutor : IGraphExecutor
    {
        /// <summary>Whether to batch state resets for this executor. A model can opt in through its own policy.</summary>
        bool CanZeroCachedHostState(bool enabledForModel);

        /// <summary>Zero the existing device copies at these keys while preserving their bindings. The caller clears the
        /// host values after success. The next bind creates missing copies from those values. On failure the
        /// caller resets all state through its ordinary path.</summary>
        bool TryZeroCachedHostState(ReadOnlySpan<IntPtr> keys, ReadOnlySpan<long> lengths);

        /// <summary>Try to zero a whole model-owned host allocation without touching its pages. The caller invalidates
        /// any copies keyed by this storage after success.</summary>
        bool TryZeroOwnedHostStorage(Storage storage, bool enabledForModel);
    }
}
