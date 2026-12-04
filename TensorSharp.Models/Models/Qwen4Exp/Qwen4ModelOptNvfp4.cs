// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Models
{
    internal static class Qwen4ModelOptNvfp4
    {
        internal const int ValuesPerBlock = 64;
        internal const int BytesPerBlock = 36;
        private const int GroupsPerBlock = 4;
        private const int WeightBytesPerGroup = 8;

        /// <summary>Repack consecutive ModelOpt FP4 nibbles and E4M3 scales into ggml NVFP4 blocks.
        /// The matrix width must be a multiple of 64. The caller stores the outer scale separately.</summary>
        internal static void Pack(ReadOnlySpan<byte> weights, ReadOnlySpan<byte> scales, Span<byte> destination)
        {
            int blocks = scales.Length / GroupsPerBlock;
            if (scales.Length % GroupsPerBlock != 0 || weights.Length != (long)scales.Length * WeightBytesPerGroup
                || destination.Length != (long)blocks * BytesPerBlock)
                throw new ArgumentException("NVFP4 packing needs 32 weight bytes, 4 scale bytes and 36 output bytes per block.");

            for (int block = 0; block < blocks; block++)
            {
                int firstGroup = block * GroupsPerBlock;
                int outputBlock = block * BytesPerBlock;
                for (int group = 0; group < GroupsPerBlock; group++)
                {
                    int input = (firstGroup + group) * WeightBytesPerGroup;
                    int output = outputBlock + GroupsPerBlock + group * WeightBytesPerGroup;
                    destination[outputBlock + group] = (byte)(scales[firstGroup + group] & 0x7f);
                    for (int pair = 0; pair < WeightBytesPerGroup / 2; pair++)
                    {
                        // ModelOpt packs adjacent values. ggml pairs value i with value i + 8 in each group.
                        byte firstHalf = weights[input + pair];
                        byte secondHalf = weights[input + pair + WeightBytesPerGroup / 2];
                        destination[output + 2 * pair] = (byte)((firstHalf & 0x0f) | ((secondHalf & 0x0f) << 4));
                        destination[output + 2 * pair + 1] = (byte)((firstHalf >> 4) | (secondHalf & 0xf0));
                    }
                }
            }
        }
    }
}
