// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// The device holds no room for a request's slot (or for growing it) even with no other request's slot beside it: the
    /// request cannot continue on this device whatever the others do, so waiting or preempting them does not help. Thrown
    /// before the request's state changed. A request that has generated tokens fails with the numbers of what it needed
    /// (BatchExecutor); <see cref="SequenceSlotUnavailableException"/> is the shortage that other requests' slots cause.
    /// </summary>
    public class SequenceRoomExhaustedException : InvalidOperationException
    {
        public SequenceRoomExhaustedException(string message) : base(message) { }

        public SequenceRoomExhaustedException(string message, Exception inner) : base(message, inner)
            => (NeededBytes, FreeBytes) = inner is SequenceRoomExhaustedException room ? (room.NeededBytes, room.FreeBytes) : (-1, -1);

        /// <param name="neededBytes">The device bytes the request's slot, or its growth, needs.</param>
        /// <param name="freeBytes">The device bytes free once everything no running request uses was given back.</param>
        public SequenceRoomExhaustedException(string message, long neededBytes, long freeBytes, Exception? inner = null) : base(message, inner)
            => (NeededBytes, FreeBytes) = (neededBytes, freeBytes);

        /// <summary>The device bytes needed (-1: not known; the message says what is).</summary>
        public long NeededBytes { get; } = -1;

        /// <summary>The device bytes free (-1: not known).</summary>
        public long FreeBytes { get; } = -1;
    }
}
