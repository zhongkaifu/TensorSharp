// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// A draft head could not run this step (no device memory for its graph, after the model freed what it holds for
    /// speed). Nothing of the step ran, and the head restarts past its rows as after a gap. A draft is only a guess the
    /// target verifies, so the speculator proposes what it drafted before (possibly nothing) and the request goes on.
    /// </summary>
    public sealed class DraftHeadUnavailableException : InvalidOperationException
    {
        public DraftHeadUnavailableException(string message) : base(message) { }
    }
}
