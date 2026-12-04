// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class WeightRequantTests
{
    [Fact]
    public void ConvertsTheWholePackToOneTypeAndTransfersBufferOwnership()
    {
        var weights = new Dictionary<string, QuantizedWeight>();
        using var q = Weight(GraphFormat.BF16, 0x3f00, rows: 8);
        using var z = Weight(GraphFormat.BF16, 0xbf00, rows: 4);
        using var a = Weight(GraphFormat.BF16, 0x3e00, rows: 2);
        using var b = new QuantizedWeight(new byte[68], GraphFormat.Q8_0, 32, 2);
        weights.Add("qkv", q);
        weights.Add("z", z);
        weights.Add("beta", b);
        weights.Add("alpha", a);
        try
        {
            WeightRequant.MatrixLayout[] group = [new("qkv", 32, 8), new("z", 32, 4),
                new("beta", 32, 2), new("alpha", 32, 2)];
            Assert.Equal((3, 896L, 476L), WeightRequant.ConvertBf16GroupToQ8_0(weights, group));
            Assert.Equal(default, WeightRequant.ConvertBf16GroupToQ8_0(weights, group));
            Assert.Same(b, weights["beta"]);
            Assert.False(q.HasHostData);
            Assert.False(z.HasHostData);
            Assert.False(a.HasHostData);
            CheckRows(weights["qkv"], 8, 0.5f);
            CheckRows(weights["z"], 4, -0.5f);
            CheckRows(weights["alpha"], 2, 0.125f);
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
        Assert.Equal(default, WeightRequant.ConvertBf16GroupToQ8_0(weights, [new("qkv", 32, 1), new("z", 32, 1)]));
        Assert.Same(bf16, weights["qkv"]);
        Assert.Same(f16, weights["z"]);
        Assert.True(bf16.HasHostData);
    }

    [Theory]
    [InlineData("missing")]
    [InlineData("columns")]
    [InlineData("rows")]
    [InlineData("bytes")]
    [InlineData("scale")]
    [InlineData("alias")]
    public void DeclinesTheEntireGroupWhenOneEntryViolatesItsLayout(string mismatch)
    {
        using var first = Weight(GraphFormat.BF16, 0x3f00);
        using var second = Weight(GraphFormat.BF16, 0xbf00, extraRow: mismatch == "bytes");
        var weights = new Dictionary<string, QuantizedWeight> { ["first"] = first };
        if (mismatch != "missing")
            weights.Add("second", mismatch == "alias" ? first : second);
        if (mismatch == "scale")
            second.Scale = 0.5f;

        var layout = new WeightRequant.MatrixLayout("second", mismatch == "columns" ? 64 : 32, mismatch == "rows" ? 2 : 1);
        Assert.Equal(default, WeightRequant.ConvertBf16GroupToQ8_0(weights, [new("first", 32, 1), layout]));
        Assert.Same(first, weights["first"]);
        Assert.True(first.HasHostData);
        if (mismatch != "missing")
            Assert.Same(mismatch == "alias" ? first : second, weights["second"]);
        Assert.True(second.HasHostData);
    }

    private static QuantizedWeight Weight(int type, ushort value, int rows = 1, bool extraRow = false)
    {
        var bits = new ushort[(rows + (extraRow ? 1 : 0)) * 32];
        Array.Fill(bits, value);
        return new QuantizedWeight(MemoryMarshal.AsBytes(bits.AsSpan()).ToArray(), type, 32, rows);
    }

    private static void CheckRows(QuantizedWeight weight, int rows, float original)
    {
        Assert.Equal(GraphFormat.Q8_0, weight.GgmlType);
        Assert.Equal(32L, weight.Ne0);
        Assert.Equal(rows, weight.Ne1);
        Assert.Equal(rows * 34L, weight.RawBytes);
        var block = new byte[34];
        for (int row = 0; row < rows; row++)
        {
            Marshal.Copy(weight.Data + row * block.Length, block, 0, block.Length);
            float scale = (float)BitConverter.ToHalf(block);
            for (int i = 2; i < block.Length; i++)
                Assert.InRange(MathF.Abs(scale * unchecked((sbyte)block[i]) - original), 0f, 4e-4f);
        }
    }
}
