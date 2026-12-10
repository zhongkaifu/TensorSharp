// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp;
using TensorSharp.Cpu;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// A tensor-parallel rank's rows of a product split by output rows (GraphOp.MulMat's RowShareOf) round as the whole product's
/// rows on the managed CPU backend: CpuSgemm takes its narrow-dot or packed path for the whole product's width
/// (<see cref="CpuSgemm.DecisionColumns"/>). The two paths sum in different orders; on x86 a 64-row share of a 256-row product
/// took the dot path where the whole took the packed tile (x86's dot threshold is 64, ARM64's 7), so the ranks of a 4-way split
/// answered apart from one device. A product without a share keeps its own path. The threshold is x86's in every flow here
/// (<see cref="CpuSgemm.NarrowDotMaxNForTests"/>), so the check holds on any host.
/// </summary>
public sealed class CpuSgemmRowShareTests
{
    private readonly IAllocator _alloc = new CpuAllocator(BlasEnum.DotNet);

    /// <summary>x86's narrow dot threshold (AVX2 and AVX-512: 64) in this flow until disposed.</summary>
    internal static IDisposable X86NarrowDot()
    {
        int? previous = CpuSgemm.NarrowDotMaxNForTests.Value;
        CpuSgemm.NarrowDotMaxNForTests.Value = 64;
        return new Undo(() => CpuSgemm.NarrowDotMaxNForTests.Value = previous);
    }

    private sealed class Undo(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }

    private Tensor Random(int seed, params long[] sizes)
    {
        var t = new Tensor(_alloc, DType.Float32, sizes);
        var rng = new Random(seed);
        float[] values = new float[t.ElementCount()];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
        t.SetElementsAsFloat(values);
        return t;
    }

    /// <summary>rows [m, k] times weight [n, k] transposed, as the graph executor's dense product runs it: [m, n].</summary>
    private Tensor Product(Tensor rows, Tensor weight, int decisionColumns = 0)
    {
        var result = new Tensor(_alloc, DType.Float32, rows.Sizes[0], weight.Sizes[0]);
        using Tensor wt = weight.Transpose();
        int previous = CpuSgemm.DecisionColumns;
        CpuSgemm.DecisionColumns = decisionColumns;
        try { Ops.Addmm(result, 0, result, 1f, rows, wt); }
        finally { CpuSgemm.DecisionColumns = previous; }
        return result;
    }

    private static float[] Columns(Tensor t, long first, long count)
    {
        long m = t.Sizes[0], n = t.Sizes[1];
        float[] all = t.GetElementsAsFloat((int)(m * n)), part = new float[m * count];
        for (long i = 0; i < m; i++) Array.Copy(all, i * n + first, part, i * count, count);
        return part;
    }

    [Theory]
    [InlineData(37, 96, 256, 4)]    // a prompt chunk's rows, a 256-row product over 4 ranks (64 rows each)
    [InlineData(9, 128, 128, 2)]    // two ranks of 64
    [InlineData(64, 64, 512, 8)]    // eight ranks of 64
    public void ARowShareRoundsAsTheWholeProduct(int m, int k, int n, int ranks)
    {
        using var x86 = X86NarrowDot();
        using Tensor x = Random(1, m, k), weight = Random(2, n, k);
        using Tensor whole = Product(x, weight);
        long share = n / ranks;
        bool anyApart = false;
        for (int r = 0; r < ranks; r++)
        {
            using Tensor rows = weight.Narrow(0, r * share, share);
            using Tensor shard = Ops.NewContiguous(rows);
            float[] expected = Columns(whole, r * share, share);
            using Tensor told = Product(x, shard, decisionColumns: n);
            Assert.True(told.GetElementsAsFloat((int)told.ElementCount()).AsSpan().SequenceEqual(expected),
                $"rank {r}'s rows with the whole product's width differ from the whole product's");
            using Tensor plain = Product(x, shard);
            anyApart |= !plain.GetElementsAsFloat((int)plain.ElementCount()).AsSpan().SequenceEqual(expected);
        }
        // The share without the whole width takes the dot path, which sums in another order (the bug's premise).
        Assert.True(anyApart, "every share's own path gave the whole product's bits: the narrow dot path did not engage");
    }

    /// <summary>A product without a share (RowShareOf 0), or a share no wider than itself, keeps its own path: its bits equal
    /// the product taken with no hint at all.</summary>
    [Theory]
    [InlineData(37, 96, 64)]
    [InlineData(37, 96, 256)]
    [InlineData(3, 96, 64)]          // skinny rows: the unpacked path either way
    public void AProductWithoutAShareKeepsItsOwnPath(int m, int k, int n)
    {
        using var x86 = X86NarrowDot();
        using Tensor x = Random(3, m, k), weight = Random(4, n, k);
        using Tensor own = Product(x, weight), told = Product(x, weight, decisionColumns: n);
        Assert.True(told.GetElementsAsFloat((int)told.ElementCount()).AsSpan().SequenceEqual(own.GetElementsAsFloat((int)own.ElementCount())));
        Assert.Equal(0, CpuSgemm.DecisionColumns);
    }
}
