// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class Qwen4ModelOptNvfp4Tests
{
    [Fact]
    public void PackPreservesEveryNibbleAndUnsignedScaleAcrossBlocks()
    {
        byte[] scales = [0x00, 0x81, 0x23, 0xf6, 0xd2, 0x3a, 0x09, 0x62];
        var weights = new byte[64];
        for (int i = 0; i < weights.Length; i++)
            weights[i] = (byte)(19 + i * 37);
        var packed = new byte[72];

        Qwen4ModelOptNvfp4.Pack(weights, scales, packed);

        Assert.Equal(new byte[] { 0, 1, 0x23, 0x76 }, packed[..4]);
        Assert.Equal(new byte[] { 0x52, 0x3a, 9, 0x62 }, packed[36..40]);
        for (int value = 0; value < 128; value++)
        {
            int block = value / 64;
            int group = value % 64 / 16;
            int withinGroup = value % 16;
            int from = weights[value / 2] >> (value % 2 * 4);
            int to = packed[block * 36 + 4 + group * 8 + withinGroup % 8] >> (withinGroup / 8 * 4);
            Assert.Equal(from & 0xf, to & 0xf);
        }
    }

    [Theory]
    [InlineData(24, 3, 36)]
    [InlineData(31, 4, 36)]
    [InlineData(32, 4, 35)]
    public void PackRejectsMismatchedBuffers(int weightBytes, int scaleBytes, int outputBytes)
        => Assert.Throws<ArgumentException>(() => Qwen4ModelOptNvfp4.Pack(new byte[weightBytes], new byte[scaleBytes], new byte[outputBytes]));
}
