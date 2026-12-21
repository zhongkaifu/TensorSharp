// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Recognizes INT4 weights quantized in groups of 256 in a GGUF. GGUF has no format for them: a checkpoint trained that way
    /// (Muse-Glimmer 1.5's INT4 release) is stored losslessly as Q4_K, whose 256-value blocks hold eight (scale, min) pairs of
    /// 6-bit codes, by writing the group's one pair eight times. A quantizer that chooses the eight pairs from the weights never
    /// writes eight equal ones block after block, so equal pairs say how the weights were made, and with them that their products
    /// were trained on dynamic INT8 activations (<see cref="TensorSharp.Graph.GraphProgram.TokenInt8Activations"/>).
    /// </summary>
    internal static class GroupedInt4
    {
        /// <summary>Bytes of a Q4_K block: the F16 super-scales of scales and mins, 12 bytes of 6-bit codes, 128 of weights.</summary>
        internal const int BlockBytes = 144;

        /// <summary>The ggml type such a file stores its matrices in: Q4_K.</summary>
        internal const int GgmlType = (int)GgmlTensorType.Q4_K;

        /// <summary>Whether every Q4_K matrix of <paramref name="gguf"/> is in groups of 256, by blocks read across each (the
        /// executor that takes them reads every block of a weight once, on its device, before it does).</summary>
        internal static bool AllMatricesOf(GgufFile gguf)
        {
            bool any = false;
            foreach (GgufTensorInfo info in gguf.Tensors.Values)
            {
                if (info.Type != GgmlTensorType.Q4_K || info.Shape.Length != 2) continue;
                if (!gguf.TryGetTensorDataPointer(info, out IntPtr data) || !IsGrouped(data, info.NumElements / 256)) return false;
                any = true;
            }
            return any;
        }

        /// <summary>64 runs of 8 neighbouring blocks, spread over the matrix.</summary>
        private static unsafe bool IsGrouped(IntPtr data, long blocks)
        {
            const int runs = 64, run = 8;
            for (int r = 0; r < runs; r++)
            {
                long first = blocks <= run ? 0 : (blocks - run) * r / (runs - 1);
                for (long b = first; b < Math.Min(blocks, first + run); b++)
                    if (!OnePair(new ReadOnlySpan<byte>((byte*)data + b * BlockBytes + 4, 12))) return false;
            }
            return blocks > 0;
        }

        /// <summary>Whether a block's 12 code bytes hold one (scale, min) pair eight times (ggml's get_scale_min_k4).</summary>
        internal static bool OnePair(ReadOnlySpan<byte> codes)
        {
            int scale = codes[0] & 63, min = codes[4] & 63;
            for (int j = 0; j < 4; j++)
            {
                if ((codes[j] & 63) != scale || (codes[j + 4] & 63) != min
                    || ((codes[j + 8] & 15) | ((codes[j] >> 6) << 4)) != scale || ((codes[j + 8] >> 4) | ((codes[j + 4] >> 6) << 4)) != min)
                    return false;
            }
            return true;
        }
    }
}
