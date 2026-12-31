// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Graph
{
    /// <summary>An executor that keeps device copies of mutable state keyed by host address.</summary>
    public interface IHostStateGraphExecutor : IGraphExecutor
    {
        /// <summary>Zero the existing device copies at these keys on their own devices, any device count, through the backend's
        /// own memset (the reset of a recycled slot's states without an upload), their bindings kept; keys without a copy are
        /// skipped, and their next bind takes the host's values. The caller clears those after success; on false it resets
        /// everything through its ordinary path, which writes every copy again.</summary>
        bool TryZeroDeviceCopies(ReadOnlySpan<IntPtr> keys, ReadOnlySpan<long> lengths) => false;

        /// <summary>Zero a whole host allocation without touching its pages, by giving them back to the system: for values whose
        /// device copy is the one that counts. The caller deals with the copies keyed by this storage. False: its bytes are as
        /// they were, and the caller writes the zeros.</summary>
        bool TryZeroOwnedHostStorage(Storage storage) => false;

        /// <summary>Whether the executor can copy several already-resident F32 state rectangles as a single operation.</summary>
        bool CanCopyResidentF32State => false;

        /// <summary>Copy all rectangles before returning. Their device copies remain authoritative. Return false only
        /// when the operation declined before writing any destination, so the caller can run its ordinary graph.</summary>
        bool TryCopyResidentF32State(ReadOnlySpan<ResidentF32StateCopy> copies) => false;

        /// <summary>Whether the executor commits delta-net verify windows without a program (<see cref="TryCommitDeltaNetWindows"/>).</summary>
        bool CanCommitDeltaNetWindows => false;

        /// <summary>Commit verify windows that left their states for it (<see cref="GraphFusion.DeltaNetStep"/>'s window form), any
        /// number of sequences' on any layers of one shape, as one operation: each sequence's state and convolution window after the
        /// rows its window kept, and the copies of other states that go with them (rows without gaps). Unless <paramref name="wait"/>
        /// is set the device may still be at work when this returns, as after <see cref="IGraphPlan.RunQueued"/>: what reads the
        /// states next comes after it. Return false only when nothing was written, so the caller can run its ordinary program.</summary>
        bool TryCommitDeltaNetWindows(in DeltaNetShape shape, ReadOnlySpan<DeltaNetWindowCommit> windows,
            ReadOnlySpan<ResidentF32StateCopy> copies, bool wait) => false;

        /// <summary>Whether the executor commits delta-product verify windows without a program (<see cref="TryCommitDeltaProductWindows"/>).</summary>
        bool CanCommitDeltaProductWindows => false;

        /// <summary>As <see cref="TryCommitDeltaNetWindows"/>, for verify windows over gated delta-product layers
        /// (<see cref="GraphFusion.DeltaProduct"/>). <paramref name="paths"/>: the rows that windows of branching proposals keep, each
        /// following the one before (<see cref="DeltaProductWindowCommit.Path"/>).</summary>
        bool TryCommitDeltaProductWindows(in DeltaProductShape shape, ReadOnlySpan<DeltaProductWindowCommit> windows, ReadOnlySpan<int> paths,
            bool wait) => false;
    }

    /// <summary>The heads of a gated delta-net layer, their widths and the taps of its convolution.</summary>
    public readonly record struct DeltaNetShape(int KeyDim, int KeyHeads, int ValueDim, int ValueHeads, int ConvWidth);

    /// <summary>One sequence's verify window on one gated delta-net layer, its memory by the host addresses that programs bind it by:
    /// the convolution window, the buffer that holds the state <paramref name="StateOffset"/> bytes from its start, the scan inputs
    /// the window saved (planes of <paramref name="SavedRows"/> rows) and its convolution history; the window's rows and how many of
    /// them, at least one, the sequence keeps.</summary>
    public readonly record struct DeltaNetWindowCommit(IntPtr Window, IntPtr State, IntPtr SavedInputs, IntPtr History, long StateOffset,
        int Rows, int SavedRows, int Kept);

    /// <summary>The heads of a gated delta-product layer, their widths, the updates that a token makes of its state, the taps of the
    /// convolution and the epsilon under the root of the keys' norm.</summary>
    public readonly record struct DeltaProductShape(int KeyDim, int ValueDim, int Heads, int Updates, int ConvWidth, float KeyEps);

    /// <summary>One sequence's verify window on one gated delta-product layer, as <see cref="DeltaNetWindowCommit"/> has a delta-net
    /// layer's; <paramref name="Path"/>: where the <paramref name="Kept"/> rows it keeps begin in the call's paths, or -1 where they are
    /// its first ones.</summary>
    public readonly record struct DeltaProductWindowCommit(IntPtr Window, IntPtr State, IntPtr SavedInputs, IntPtr History, long StateOffset,
        int Rows, int SavedRows, int Kept, int Path);

    /// <summary>A rectangular copy between resident F32 state tensors. Offsets and pitches are byte counts relative to
    /// the given tensor's first element, including when the tensor is a bound view. Destinations must be disjoint.</summary>
    public readonly record struct ResidentF32StateCopy(Tensor Source, Tensor Target, long SourceOffset, long TargetOffset,
        long RowBytes, long Rows, long SourceStride, long TargetStride);
}
