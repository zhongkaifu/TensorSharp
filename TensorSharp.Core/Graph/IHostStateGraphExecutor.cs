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

        /// <summary>Zero the existing device copies at these keys on their own devices, any device count, through the backend's
        /// own memset (the reset of a recycled slot's states without an upload); keys without a copy are skipped. The caller
        /// clears the host values after success; on false nothing was zeroed and the caller resets through its ordinary path.</summary>
        bool TryZeroDeviceCopies(ReadOnlySpan<IntPtr> keys, ReadOnlySpan<long> lengths) => false;

        /// <summary>Whether the executor can copy several already-resident F32 state rectangles as a single operation.</summary>
        bool CanCopyResidentF32State => false;

        /// <summary>Copy all rectangles before returning. Their device copies remain authoritative. Return false only
        /// when the operation declined before writing any destination, so the caller can run its ordinary graph.</summary>
        bool TryCopyResidentF32State(ReadOnlySpan<ResidentF32StateCopy> copies) => false;
    }

    /// <summary>A rectangular copy between resident F32 state tensors. Offsets and pitches are byte counts relative to
    /// the given tensor's first element, including when the tensor is a bound view. Destinations must be disjoint.</summary>
    public readonly record struct ResidentF32StateCopy(Tensor Source, Tensor Target, long SourceOffset, long TargetOffset,
        long RowBytes, long Rows, long SourceStride, long TargetStride);
}
