// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class Qwen4CudaProjectionWeightTests
{
    [Fact]
    public void ConvertsTheWholePackToOneTypeAndTransfersBufferOwnership()
    {
        var weights = new Dictionary<string, QuantizedWeight>();
        using var q = Weight(GraphFormat.BF16, 0x3f00);
        using var z = Weight(GraphFormat.BF16, 0xbf00);
        using var a = Weight(GraphFormat.BF16, 0x3e00);
        using var b = new QuantizedWeight(new byte[34], GraphFormat.Q8_0, 32, 1);
        weights.Add("qkv", q);
        weights.Add("z", z);
        weights.Add("beta", b);
        weights.Add("alpha", a);
        try
        {
            Assert.Equal((3, 192L, 102L), Qwen4ExpRuntimeModel.RequantizeCudaProjectionGroup(weights,
                ["qkv", "z", "beta", "alpha"], 32));
            Assert.Same(b, weights["beta"]);
            Assert.False(q.HasHostData);
            Assert.False(z.HasHostData);
            Assert.False(a.HasHostData);
            CheckRow(weights["qkv"], 0.5f);
            CheckRow(weights["z"], -0.5f);
            CheckRow(weights["alpha"], 0.125f);
        }
        finally
        {
            foreach (QuantizedWeight weight in weights.Values)
                if (!ReferenceEquals(weight, q) && !ReferenceEquals(weight, z)
                    && !ReferenceEquals(weight, a) && !ReferenceEquals(weight, b))
                    weight.Dispose();
        }
    }

    [Fact]
    public void PreservesMixedProjectionFormatsWithoutBreakingPackingEligibility()
    {
        using var bf16 = Weight(GraphFormat.BF16, 0x3f00);
        using var f16 = Weight(GraphFormat.F16, 0x3800);
        var weights = new Dictionary<string, QuantizedWeight> { ["qkv"] = bf16, ["z"] = f16 };
        Assert.Equal(default, Qwen4ExpRuntimeModel.RequantizeCudaProjectionGroup(weights, ["qkv", "z"], 32));
        Assert.Same(bf16, weights["qkv"]);
        Assert.Same(f16, weights["z"]);
        Assert.True(bf16.HasHostData);
    }

    private static QuantizedWeight Weight(int type, ushort value)
    {
        var bits = new ushort[32];
        Array.Fill(bits, value);
        return new QuantizedWeight(MemoryMarshal.AsBytes(bits.AsSpan()).ToArray(), type, 32, 1);
    }

    private static void CheckRow(QuantizedWeight weight, float original)
    {
        Assert.Equal(GraphFormat.Q8_0, weight.GgmlType);
        Assert.Equal(34L, weight.RawBytes);
        var block = new byte[34];
        Marshal.Copy(weight.Data, block, 0, block.Length);
        float scale = (float)BitConverter.ToHalf(block);
        for (int i = 2; i < block.Length; i++)
            Assert.InRange(MathF.Abs(scale * unchecked((sbyte)block[i]) - original), 0f, 4e-4f);
    }
}
