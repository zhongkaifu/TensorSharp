// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class ExpertRoutePlanTests
{
    [Fact]
    public void PromptProductsShareTheGatherUntilRoutesAreOverwritten()
    {
        const int rows = 37, width = 8, picks = 2;

        (float[][] Values, bool Shared) Run(bool reuse)
        {
            var allocator = new CpuAllocator(BlasEnum.DotNet);
            using var input = new Tensor(allocator, DType.Float32, rows, 1, width);
            using var selected = new Tensor(allocator, DType.Int32, rows, picks);
            using var changed = new Tensor(allocator, DType.Int32, rows, picks);
            input.SetElementsAsFloat(Enumerable.Range(1, rows * width).Select(i => (float)i).ToArray());
            selected.SetElementsAsInt(Enumerable.Range(0, rows * picks).Select(i => i % 3).ToArray());
            changed.SetElementsAsInt(Enumerable.Range(0, rows * picks).Select(i => (i + 1) % 3).ToArray());

            var g = new GraphProgramBuilder(record: true);
            int x = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [width, 1, rows], IntPtr.Zero, input.ElementCount() * 4, handle: input);
            int ids = g.Leaf(GraphLeafRole.State, GraphFormat.I32, [picks, rows], IntPtr.Zero, selected.ElementCount() * 4, handle: selected);
            int updated = g.Leaf(GraphLeafRole.Weight, GraphFormat.I32, [picks, rows], IntPtr.Zero, changed.ElementCount() * 4, handle: changed);
            int stack = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [width, width, 3], IntPtr.Zero, 3 * width * width * 4,
                handle: new Experts(width));
            int gate = g.Op(GraphOp.MulMatId, [stack, x, ids]);
            int up = g.Op(GraphOp.MulMatId, [stack, x, ids]);
            int down = g.Op(GraphOp.MulMatId, [stack, up, ids]);
            g.Effect(g.Op(GraphOp.Cpy, updated, ids));
            int after = g.Op(GraphOp.MulMatId, [stack, x, ids]);
            foreach (int node in new[] { gate, up, down, after }) g.Output(node, rows * picks * width);

            var executor = new RouteExecutor(allocator, reuse);
            using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: false, reorder: false));
            Assert.True(plan.Run([], [], [], []), plan.LastError);
            Assert.Equal(4, executor.Gathers.Count);
            Assert.NotSame(executor.Gathers[0], executor.Gathers[3]);
            return (plan.Outputs.Select(row => row.ToArray()).ToArray(), ReferenceEquals(executor.Gathers[0], executor.Gathers[1]));
        }

        var reference = Run(false);
        var candidate = Run(true);
        Assert.False(reference.Shared);
        Assert.True(candidate.Shared);
        Assert.Equal(reference.Values, candidate.Values);
        Assert.NotEqual(candidate.Values[0], candidate.Values[3]);
    }

    private sealed record Experts(int Width, int Factor = 0) : IGraphExpertWeights
    {
        public int Format => GraphFormat.F32;
        public long Ne0 => Width;
        public long Ne1 => Width;
        public long Ne2 => 3;
        public IntPtr Data => IntPtr.Zero;
        public IntPtr CacheKey => IntPtr.Zero;
        public long Bytes => Width * Width * sizeof(float);
        public IGraphWeight Expert(int index) => new Experts(Width, index + 1);
    }

    private sealed class RouteExecutor(IAllocator allocator, bool reuse) : TensorGraphExecutor(allocator)
    {
        internal List<Tensor> Gathers { get; } = new();
        protected override bool ReusesExpertRoutePlans => reuse;

        protected override Tensor ExpertProducts(IGraphExpertWeights weights, Tensor rows, int[] offsets, RunState run)
        {
            Gathers.Add(rows);
            return base.ExpertProducts(weights, rows, offsets, run);
        }

        protected override Tensor QuantizedMatMul(IGraphWeight weight, Tensor x) => Ops.Mul(null, x, ((Experts)weight).Factor);
    }
}
