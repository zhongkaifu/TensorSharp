// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A weight in groups of its rows times each group's columns (GraphOp.Reshape of a weight to [inputs, rows a group, groups], then
/// MulMat with [inputs, columns, groups]: DeepSeek's grouped output LoRA as one product) on the CUDA graph executor
/// (CudaGraphExecutor.GroupedWeightProduct) equals, bit for bit, the form it replaces: each group's rows as a weight of its own
/// over its columns, the results joined, at decode sizes (1, 3 and 9 columns: pieces of 8 on the decode-once kernels) and a
/// prompt's (37 and 70 columns: the shared routing). The managed executor's group-by-group products (the base
/// TensorGraphExecutor.GroupedWeightProduct, every other tensor executor's) too.
/// </summary>
public sealed class CudaGroupedProductTests(ITestOutputHelper output)
{
    private sealed record Weight(IntPtr Data, long Ne0, long Ne1, long Bytes) : IGraphWeight
    {
        public int Format => GraphFormat.Q8_0;
        public long Ne2 => 1;
        public IntPtr CacheKey => Data;
    }

    [CudaTheory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(9)]
    [InlineData(37)]
    [InlineData(70)]
    public void GroupedProductIsTheGroupsAsWeightsOfTheirOwn(int columns)
    {
        using var allocator = new CudaAllocator();
        long served = Compare(() => new CudaGraphExecutor(allocator), columns,
            e => ((CudaGraphExecutor)e).GroupedProducts, w => CudaQuantizedOps.ReleaseQuantizedWeight(allocator, w));
        Assert.Equal(1, served);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(37)]
    public void ManagedGroupedProductIsTheGroupsAsWeightsOfTheirOwn(int columns)
        => Compare(() => new ManagedGraphExecutor(new CpuAllocator(BlasEnum.DotNet)), columns, _ => 0, _ => { });

    private long Compare(Func<TensorGraphExecutor> make, int columns, Func<TensorGraphExecutor, long> groupedCount, Action<IntPtr> release)
    {
        const int k = 512, rank = 128, groups = 8;
        const long f = sizeof(float);
        long rowBytes = k / 32 * 34, groupBytes = rank * rowBytes, bytes = groups * groupBytes;
        var rng = new Random(columns);
        var raw = new byte[bytes];
        for (long b = 0; b < bytes / 34; b++)
        {
            BitConverter.TryWriteBytes(raw.AsSpan((int)(b * 34), 2), (System.Half)(0.002 + 0.03 * rng.NextDouble()));
            for (int j = 0; j < 32; j++) raw[b * 34 + 2 + j] = (byte)(sbyte)rng.Next(-127, 128);
        }
        // The heads as the attention leaves them: [k x groups] a row (group g's inputs at g k), a row a column.
        var x = new float[(long)k * groups * columns];
        for (long i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

        IntPtr whole = Marshal.AllocHGlobal((nint)bytes);
        var parts = new IntPtr[groups];
        GCHandle hx = GCHandle.Alloc(x, GCHandleType.Pinned);
        try
        {
            Marshal.Copy(raw, 0, whole, (int)bytes);
            for (int g = 0; g < groups; g++)
            {
                parts[g] = Marshal.AllocHGlobal((nint)groupBytes);
                Marshal.Copy(raw, (int)(g * groupBytes), parts[g], (int)groupBytes);
            }
            long inputBytes = x.LongLength * f;
            float[] Run(bool grouped, out long groupedProducts)
            {
                var b = new GraphProgramBuilder(record: true);
                int input = b.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { (long)k * groups, columns }, IntPtr.Zero, inputBytes);
                int result;
                if (grouped)
                {
                    int w = b.Leaf(GraphLeafRole.Weight, GraphFormat.Q8_0, new long[] { k, (long)rank * groups }, whole, bytes,
                        handle: new Weight(whole, k, (long)rank * groups, bytes));
                    int w3 = b.Op(GraphOp.Reshape, stackalloc[] { w }, stackalloc long[] { k, rank, groups });
                    int heads = b.Op(GraphOp.Reshape, stackalloc[] { input }, stackalloc long[] { k, groups, columns });
                    int byGroup = b.Op(GraphOp.Permute, stackalloc[] { heads }, stackalloc long[] { 0, 2, 1, 3 });      // [k, columns, groups]
                    int low = b.Op(GraphOp.MulMat, w3, byGroup);                                                      // [rank, columns, groups]
                    int back = b.Op(GraphOp.Cont, b.Op(GraphOp.Permute, stackalloc[] { low }, stackalloc long[] { 0, 2, 1, 3 }));
                    result = b.Op(GraphOp.Reshape, stackalloc[] { back }, stackalloc long[] { (long)rank * groups, columns });
                }
                else
                {
                    result = -1;
                    for (int g = 0; g < groups; g++)
                    {
                        int w = b.Leaf(GraphLeafRole.Weight, GraphFormat.Q8_0, new long[] { k, rank }, parts[g], groupBytes,
                            handle: new Weight(parts[g], k, rank, groupBytes));
                        int part = b.Op(GraphOp.Cont, b.Op(GraphOp.View, stackalloc[] { input },
                            stackalloc long[] { 2, k, columns, 1, 1, (long)k * groups * f, 0, 0, (long)g * k * f }));
                        int low = b.Op(GraphOp.MulMat, w, part);
                        result = result < 0 ? low : b.Op(GraphOp.Concat, stackalloc[] { result, low }, stackalloc long[] { 0 });
                    }
                }
                b.Output(result, (long)rank * groups * columns);
                TensorGraphExecutor executor = make();
                using var disposeExecutor = executor as IDisposable;
                using IGraphPlan plan = executor.Compile(b.ToProgram(replayable: false, reorder: false));
                Assert.True(plan.Run(new[] { input }, new[] { hx.AddrOfPinnedObject() }, new[] { inputBytes }), plan.LastError);
                groupedProducts = groupedCount(executor);
                return (float[])plan.Outputs[0].Clone();
            }
            float[] split = Run(grouped: false, out _);
            float[] one = Run(grouped: true, out long served);
            int differ = 0, first = -1;
            for (int i = 0; i < split.Length; i++)
                if (BitConverter.SingleToInt32Bits(split[i]) != BitConverter.SingleToInt32Bits(one[i]))
                {
                    differ++;
                    if (first < 0) first = i;
                }
            output.WriteLine($"{groups} groups of [{k} -> {rank}] over {columns} columns: {differ} of {split.Length} values differ from the groups as weights");
            Assert.True(differ == 0, $"{columns} columns: {differ} values differ; the first, {first}: {(first >= 0 ? one[first] : 0):R} against {(first >= 0 ? split[first] : 0):R}");
            return served;
        }
        finally
        {
            hx.Free();
            release(whole);
            Marshal.FreeHGlobal(whole);
            foreach (IntPtr p in parts)
                if (p != IntPtr.Zero)
                {
                    release(p);
                    Marshal.FreeHGlobal(p);
                }
        }
    }
}
