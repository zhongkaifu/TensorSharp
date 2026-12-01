// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// Inkling 2's attention closes every row's softmax with a zero sink and adds a relative bias that differs by head, and its
/// clip is an L2 norm with eps at the clip threshold (22.6). These pin both ops on the managed executor and the pinned GGML
/// backend against a double-precision reference: <see cref="GraphOp.SoftMaxExt"/> with a mask of one plane per x plane and
/// its <c>sinks</c> operand (ggml_soft_max_add_sinks: one more logit a row, neither scaled nor masked), and
/// <see cref="GraphOp.L2Norm"/> as x / max(|x|, eps). The managed L2 norm computed x / sqrt(|x|^2 + eps^2), the same only
/// where eps is negligible.
/// </summary>
public sealed class GraphSoftMaxSinksTests
{
    private static readonly IAllocator Cpu = new CpuAllocator(BlasEnum.DotNet);

    private sealed class Managed : TensorGraphExecutor
    {
        public Managed() : base(Cpu) { }

        protected override Tensor QuantizedMatMul(IGraphWeight weight, Tensor x) => throw new NotSupportedException();
    }

    private const int Keys = 7, Rows = 3, Planes = 4;
    private const float Scale = 0.7f;

    private static IEnumerable<(string Name, IGraphExecutor Executor)> Executors()
    {
        yield return ("managed", new Managed());
        GgmlBackendType backend = TestGates.PinnedGgmlBackendType;
        GgmlBasicOps.EnsureBackendAvailable(backend);
        yield return (backend.ToString(), GgmlGraphExecutor.For(backend));
    }

    private static float[] Run(IGraphExecutor executor, GraphProgramBuilder g, int[] inputs, float[][] data)
    {
        using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
        var pins = new GCHandle[data.Length];
        try
        {
            var ptrs = new IntPtr[data.Length];
            var bytes = new long[data.Length];
            for (int i = 0; i < data.Length; i++)
            {
                pins[i] = GCHandle.Alloc(data[i], GCHandleType.Pinned);
                ptrs[i] = pins[i].AddrOfPinnedObject();
                bytes[i] = data[i].LongLength * 4;
            }
            Assert.True(plan.Run(inputs, ptrs, bytes), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            foreach (GCHandle pin in pins)
                if (pin.IsAllocated) pin.Free();
        }
    }

    [Fact]
    public void SoftMaxExt_TakesAMaskPerPlaneAndSinks()
    {
        var x = new float[Keys * Rows * Planes];
        var mask = new float[Keys * Rows * Planes];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)((i * 37 % 29) - 14) / 4f;
            mask[i] = (float)((i * 11 % 13) - 6) / 5f;
        }
        // Masked cells, and a row whose keys are all masked: its probabilities are all zero, the sink takes the row.
        mask[2] = mask[9] = float.NegativeInfinity;
        for (int k = 0; k < Keys; k++) mask[(2 * Rows + 1) * Keys + k] = float.NegativeInfinity;
        float[] sinks = { 0f, 1.5f, -2f, 0.25f };

        foreach (var (name, executor) in Executors())
        {
            var g = new GraphProgramBuilder(record: true);
            int xi = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { Keys, Rows, Planes }, IntPtr.Zero, x.Length * 4L);
            int mi = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { Keys, Rows, Planes }, IntPtr.Zero, mask.Length * 4L);
            int si = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { Planes }, IntPtr.Zero, sinks.Length * 4L);
            g.Output(g.Op(GraphOp.SoftMaxExt, stackalloc[] { xi, mi, si }, default, stackalloc[] { Scale }), x.Length);
            float[] got = Run(executor, g, new[] { xi, mi, si }, new[] { x, mask, sinks });

            for (int p = 0; p < Planes; p++)
                for (int r = 0; r < Rows; r++)
                {
                    int row = (p * Rows + r) * Keys;
                    double max = sinks[p];
                    for (int k = 0; k < Keys; k++) max = Math.Max(max, (double)x[row + k] * Scale + mask[row + k]);
                    double sum = Math.Exp(sinks[p] - max);
                    for (int k = 0; k < Keys; k++) sum += Math.Exp((double)x[row + k] * Scale + mask[row + k] - max);
                    for (int k = 0; k < Keys; k++)
                    {
                        double want = Math.Exp((double)x[row + k] * Scale + mask[row + k] - max) / sum;
                        Assert.True(Math.Abs(got[row + k] - want) <= 2e-6 + 1e-5 * want,
                            $"{name}: plane {p} row {r} key {k}: {got[row + k]} against {want}");
                    }
                }
        }
    }

    [Theory]
    [InlineData(22.627f)]   // Inkling 2's clip threshold: rows on both sides of it
    [InlineData(1e-6f)]
    public void L2Norm_IsXOverMaxOfItsNormAndEps(float eps)
    {
        const int width = 16, rows = 5;
        var x = new float[width * rows];
        for (int r = 0; r < rows; r++)
            for (int i = 0; i < width; i++)
                x[r * width + i] = (float)(((r * width + i) * 7 % 17) - 8) * (r + 1) * 0.9f;
        Array.Clear(x, 3 * width, width);                     // a zero row stays zero

        foreach (var (name, executor) in Executors())
        {
            var g = new GraphProgramBuilder(record: true);
            int xi = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { width, rows }, IntPtr.Zero, x.Length * 4L);
            g.Output(g.Op(GraphOp.L2Norm, stackalloc[] { xi }, default, stackalloc[] { eps }), x.Length);
            float[] got = Run(executor, g, new[] { xi }, new[] { x });
            for (int r = 0; r < rows; r++)
            {
                double norm = 0;
                for (int i = 0; i < width; i++) norm += (double)x[r * width + i] * x[r * width + i];
                double denominator = Math.Max(Math.Sqrt(norm), eps);
                for (int i = 0; i < width; i++)
                {
                    double want = x[r * width + i] / denominator;
                    Assert.True(Math.Abs(got[r * width + i] - want) <= 1e-6 * (1 + Math.Abs(want)),
                        $"{name} eps {eps}: row {r} col {i}: {got[r * width + i]} against {want}");
                }
            }
        }
    }
}
