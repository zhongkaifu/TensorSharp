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

        public SequenceRoomExhaustedException(string message, Exception inner) : base(message, inner) { }
    }
}
