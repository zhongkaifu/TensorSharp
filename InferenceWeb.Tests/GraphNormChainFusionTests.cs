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
/// A norm chain whose step reads a node of the chain beside it: n + n * scale + shift (Wan's AdaLN modulation, n = norm(x)),
/// its operands in either order, n * n, and a product added to itself, after a layer norm and an RMS norm. ggml-metal fuses
/// NORM/RMS_NORM + MUL (+ ADD) into one kernel that writes only the last node and reads each step's other operand from
/// memory; since ggml a142ec95 (llama/32300, in v1.1.1) a step may read the chain's previous node as either operand, so the
/// ADD of n + n * scale fused and read n's memory, which the fused kernel never writes (Wan's DiT steps came out 6-8% of
/// their largest value from every other lane). The graph builder refuses such a chain (ggml_ops_graph_optimize.h); an
/// ordinary chain, whose other operands are weights, still fuses. Each form against a double-precision reference on the
/// managed executor and the pinned GGML backend, and a replay of the plan against its first run.
/// </summary>
public sealed class GraphNormChainFusionTests
{
    private static readonly IAllocator Cpu = new CpuAllocator(BlasEnum.DotNet);

    private sealed class Managed : TensorGraphExecutor
    {
        public Managed() : base(Cpu) { }

        protected override Tensor QuantizedMatMul(IGraphWeight weight, Tensor x) => throw new NotSupportedException();
    }

    private const int Width = 256, Rows = 24;
    private const float Eps = 1e-6f;

    private static IEnumerable<(string Name, IGraphExecutor Executor)> Executors()
    {
        yield return ("managed", new Managed());
        GgmlBackendType backend = TestGates.PinnedGgmlBackendType;
        GgmlBasicOps.EnsureBackendAvailable(backend);
        yield return (backend.ToString(), GgmlGraphExecutor.For(backend));
    }

    /// <summary>How the chain after the norm reads it: n + n * s + t, (n * s + n) + t, n * n + t, (n * s + n * s) + t with
    /// the product added to itself, and the ordinary n * s + t whose other operands are weights.</summary>
    public enum Form { NormPlusProduct, ProductPlusNorm, NormTimesNorm, ProductTwice, Affine }

    private static int Twice(GraphProgramBuilder g, int x) => g.Op(GraphOp.Add, x, x);

    private static float[][] Run(IGraphExecutor executor, bool rms, Form form, float[] x, float[] scale, float[] shift)
    {
        var g = new GraphProgramBuilder(record: true);
        int xi = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { Width, Rows }, IntPtr.Zero, x.Length * 4L);
        int si = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { Width, 1 }, IntPtr.Zero, scale.Length * 4L);
        int ti = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { Width, 1 }, IntPtr.Zero, shift.Length * 4L);
        // A first chain writes memory the allocator hands on, so a norm output the fused kernel skips holds other values.
        int warm = g.Op(GraphOp.Add, g.Op(GraphOp.Mul, g.Op(GraphOp.ScaleBias, stackalloc[] { xi }, default, stackalloc[] { 3f, 0.5f }), si), ti);
        int n = g.Op(rms ? GraphOp.RmsNorm : GraphOp.Norm, stackalloc[] { warm }, default, stackalloc[] { Eps });
        int y = form switch
        {
            Form.NormPlusProduct => g.Op(GraphOp.Add, n, g.Op(GraphOp.Mul, n, si)),
            Form.ProductPlusNorm => g.Op(GraphOp.Add, g.Op(GraphOp.Mul, n, si), n),
            Form.NormTimesNorm => g.Op(GraphOp.Mul, n, n),
            Form.ProductTwice => Twice(g, g.Op(GraphOp.Mul, n, si)),
            _ => g.Op(GraphOp.Mul, n, si),
        };
        g.Output(g.Op(GraphOp.Add, y, ti), x.Length);
        using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
        var data = new[] { x, scale, shift };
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
            var runs = new float[2][];
            for (int run = 0; run < runs.Length; run++)
            {
                // The second run replays the plan over the memory the first left behind.
                Assert.True(plan.Run(new[] { xi, si, ti }, ptrs, bytes), plan.LastError);
                runs[run] = (float[])plan.Outputs[0].Clone();
            }
            return runs;
        }
        finally
        {
            foreach (GCHandle pin in pins)
                if (pin.IsAllocated) pin.Free();
        }
    }

    [Theory]
    [InlineData(false, Form.NormPlusProduct)]
    [InlineData(false, Form.ProductPlusNorm)]
    [InlineData(false, Form.NormTimesNorm)]
    [InlineData(false, Form.ProductTwice)]
    [InlineData(false, Form.Affine)]
    [InlineData(true, Form.NormPlusProduct)]
    [InlineData(true, Form.ProductPlusNorm)]
    [InlineData(true, Form.NormTimesNorm)]
    [InlineData(true, Form.ProductTwice)]
    [InlineData(true, Form.Affine)]
    public void ANormChainReadingItsOwnOutputMatchesTheReference(bool rms, Form form)
    {
        var x = new float[Width * Rows];
        var scale = new float[Width];
        var shift = new float[Width];
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Sin(i * 0.173f + 0.3f) * (1 + i % 7);
        for (int i = 0; i < Width; i++)
        {
            scale[i] = MathF.Cos(i * 0.071f) * 0.4f;
            shift[i] = MathF.Sin(i * 0.031f) * 0.2f;
        }

        foreach (var (name, executor) in Executors())
        {
            float[][] runs = Run(executor, rms, form, x, scale, shift);
            float[] got = runs[0];
            for (int r = 0; r < Rows; r++)
            {
                var w = new double[Width];
                for (int i = 0; i < Width; i++) w[i] = ((double)x[r * Width + i] * 3 + 0.5) * scale[i] + shift[i];
                double mean = 0, square = 0;
                if (!rms)
                {
                    for (int i = 0; i < Width; i++) mean += w[i];
                    mean /= Width;
                }
                for (int i = 0; i < Width; i++) square += (w[i] - mean) * (w[i] - mean);
                double inv = 1 / Math.Sqrt(square / Width + Eps);
                for (int i = 0; i < Width; i++)
                {
                    double n = (w[i] - mean) * inv;
                    double y = form switch
                    {
                        Form.NormPlusProduct or Form.ProductPlusNorm => n + n * scale[i],
                        Form.NormTimesNorm => n * n,
                        Form.ProductTwice => 2 * (n * scale[i]),
                        _ => n * scale[i],
                    } + shift[i];
                    Assert.True(Math.Abs(got[r * Width + i] - y) <= 1e-5 * (1 + Math.Abs(y)),
                        $"{name} {(rms ? "rms" : "layer")} norm, {form}: row {r} col {i}: {got[r * Width + i]} against {y}");
                }
            }
            Assert.Equal(got, runs[1]);
        }
    }
}
