// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Threading;

namespace TensorSharp.Models.Graph
{
    /// <summary>
    /// The pause between two programs of a split encode. An encoder runs a large input (a picture of more patches than one
    /// program should hold up the other requests for) as several programs over consecutive layer ranges, and gives its model's
    /// GPU lock away between them (<see cref="ModelBase.YieldGpuComputeLock"/>), so that concurrent requests step meanwhile.
    /// The request that takes the lock there may encode an input of its own on the same encoder - the server prepares media
    /// under that lock - so an encoder pauses here, with two rules:
    /// <list type="bullet">
    /// <item>It holds no lock of its own. The other request, holding the GPU lock, would wait for the encoder's lock, and this
    /// one, holding the encoder's lock, for the GPU lock: eight pictures sent to Muse-Glimmer at one moment stood still for
    /// good, with no error and no line in the log.</item>
    /// <item>What it goes on with is a copy. The values that pass from one program to the next lie in the first one's output
    /// arrays, which its next run rewrites (<see cref="NetworkGraph.Run"/>). Another picture of the same size is such a run:
    /// this one would go on with the other request's picture, and answer about it.</item>
    /// </list>
    /// </summary>
    internal static class SplitEncode
    {
        /// <summary>
        /// Run <paramref name="yield"/> with <paramref name="encoderLock"/> released, and take it back. Returns a copy of
        /// <paramref name="activations"/>, made before the pause, for the next program to read.
        /// The encoder may have been disposed meanwhile: it checks that before it goes on.
        /// </summary>
        /// <param name="encoderLock">The encoder's own lock, held once by the calling thread; null for an encoder without one.</param>
        /// <param name="yield">The caller's callback between the parts.</param>
        /// <param name="activations">The last program's output the next one starts from.</param>
        public static float[] Pause(object encoderLock, Action yield, float[] activations)
        {
            ArgumentNullException.ThrowIfNull(yield);
            ArgumentNullException.ThrowIfNull(activations);
            float[] carried = GC.AllocateUninitializedArray<float>(activations.Length);
            activations.AsSpan().CopyTo(carried);
            if (encoderLock == null)
            {
                yield();
                return carried;
            }
            Monitor.Exit(encoderLock);
            try { yield(); }
            finally { Monitor.Enter(encoderLock); }
            return carried;
        }
    }
}
