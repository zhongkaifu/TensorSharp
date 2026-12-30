// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The residual streams of Mistral 5 on ggml_metal and ggml_cuda (GraphFusion.WideWrite and WideRead, tsg_wide_residual.h): a block's output, one
/// tensor or a sum of two, into three streams, and the normed reads of what it leaves, one node for a write and up to two reads behind it. All of
/// them give the rule's values in double precision to a few parts in ten million, whatever joins them. The regions' own ops are NaN here, so that a
/// region an executor does not serve fails.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class WideResidualKernelTests(ITestOutputHelper output)
{
    private const int Streams = 3, Floats = sizeof(float);
    private const float Eps = 1e-5f;

    private static GgmlGraphExecutor Executor => GgmlGraphExecutor.For(TestGates.PinnedGgmlBackendType);

    private static float[] Normal(Random random, long count, double scale = 1) => Enumerable.Range(0, checked((int)count))
        .Select(_ => (float)(scale * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()))).ToArray();

    private static int Read(GraphProgramBuilder g, int streams, int gain, long n, long rows, float[] weights)
    {
        g.BeginFused(GraphFusion.WideRead, [streams, gain], [n, Streams], [.. weights, Eps]);
        int lost = g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, [g.Op(GraphOp.View, [streams], [2, n, rows, 1, 1, Streams * n * Floats, 0, 0, 0])])], [], [float.NaN]);
        g.EndFused([lost]);
        return lost;
    }

    private static int Write(GraphProgramBuilder g, int streams, int update, long n, float[] keep, float[] add)
    {
        g.BeginFused(GraphFusion.WideWrite, [streams, update], [n, Streams], [.. keep, .. add]);
        int lost = g.Op(GraphOp.Scale, [streams], [], [float.NaN]);
        g.EndFused([lost]);
        return lost;
    }

    private static double[] RuleOfRead(double[] streams, float[] gain, int n, float[] weights)
    {
        var made = new double[streams.Length / Streams];
        for (int r = 0; r < made.Length / n; r++)
        {
            double squares = 0;
            for (int i = 0; i < n; i++)
            {
                double sum = 0;
                for (int s = 0; s < Streams; s++) sum += (double)weights[s] * streams[(r * Streams + s) * n + i];
                made[r * n + i] = sum;
                squares += sum * sum;
            }
            double unit = 1 / Math.Sqrt(squares / n + Eps);
            for (int i = 0; i < n; i++) made[r * n + i] *= unit * gain[i];
        }
        return made;
    }

    private static double Error(float[] values, double[] exact)
    {
        Assert.Equal(exact.Length, values.Length);
        double worst = 0, most = 0;
        for (int i = 0; i < exact.Length; i++)
        {
            double difference = Math.Abs(values[i] - exact[i]);
            worst = Math.Max(worst, double.IsNaN(difference) ? double.PositiveInfinity : difference);
            most = Math.Max(most, Math.Abs(exact[i]));
        }
        return worst / most;
    }

    /// <summary>Two writes of <paramref name="addends"/> block outputs each and <paramref name="reads"/> reads behind each of them, and a read of the first
    /// streams, which no node wrote.</summary>
    [StepKernelsTheory(MetalKernels.DeltaNets)]
    [InlineData(3072, 1, 1, 2)]
    [InlineData(3072, 1, 2, 1)]
    [InlineData(3072, 40, 2, 2)]
    [InlineData(3072, 5, 1, 0)]
    [InlineData(256, 17, 1, 3)]
    [InlineData(4608, 3, 2, 1)]
    [InlineData(36, 9, 1, 2)]
    public void WritesAndReadsAreTheRules(int n, int rows, int addends, int reads)
    {
        var random = new Random(n + rows);
        float[] first = Normal(random, (long)Streams * n * rows), gains = Normal(random, n), read = [0.7f, -0.2f, 0.45f];
        float[][] updates = Enumerable.Range(0, 2 * addends).Select(_ => Normal(random, (long)n * rows)).ToArray();
        (float[] Keep, float[] Add)[] writes = [([1f, 0.93f, 0.4f], [0.3f, 1.2f, -0.8f]), ([0.8f, 1f, 1.1f], [1f, -0.5f, 0.25f])];
        var g = new GraphProgramBuilder(record: true);
        int Rows(long width) => g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, rows], IntPtr.Zero, Floats * width * rows);
        GCHandle weight = GCHandle.Alloc(gains, GCHandleType.Pinned);
        GCHandle[] pins = [];
        try
        {
            int streams = Rows((long)Streams * n), gain = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [n], weight.AddrOfPinnedObject(), Floats * (long)n);
            int[] from = updates.Select(_ => Rows(n)).ToArray();
            double[] exact = Array.ConvertAll(first, v => (double)v);
            var expected = new System.Collections.Generic.List<double[]>();
            void Expect(int node, double[] rule)
            {
                g.Output(node, rule.LongLength);
                expected.Add(rule);
            }
            // The reads of one stage have weights of their own: a read is told from the other by them.
            float[] Weights(int i) => [read[i % 3], read[(i + 1) % 3], read[(i + 2) % 3]];
            int next = streams;
            Expect(Read(g, next, gain, n, rows, read), RuleOfRead(exact, gains, n, read));
            for (int w = 0; w < 2; w++)
            {
                int update = addends == 1 ? from[w] : g.Op(GraphOp.Add, from[2 * w], from[2 * w + 1]);
                next = Write(g, next, update, n, writes[w].Keep, writes[w].Add);
                for (int r = 0; r < rows; r++)
                    for (int s = 0; s < Streams; s++)
                        for (int i = 0; i < n; i++)
                        {
                            double sum = 0;
                            for (int a = 0; a < addends; a++) sum += updates[w * addends + a][r * n + i];
                            ref double cell = ref exact[(r * Streams + s) * n + i];
                            cell = cell * writes[w].Keep[s] + sum * writes[w].Add[s];
                        }
                for (int i = 0; i < reads; i++) Expect(Read(g, next, gain, n, rows, Weights(w + i)), RuleOfRead(exact, gains, n, Weights(w + i)));
            }
            Expect(next, exact);
            float[][] inputs = [first, .. updates];
            pins = inputs.Select(v => GCHandle.Alloc(v, GCHandleType.Pinned)).ToArray();
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run([streams, .. from], pins.Select(p => p.AddrOfPinnedObject()).ToArray(), inputs.Select(v => (long)Floats * v.Length).ToArray()), plan.LastError);
            double worst = 0;
            for (int i = 0; i < expected.Count; i++) worst = Math.Max(worst, Error(plan.Outputs[i], expected[i]));
            output.WriteLine($"{n} wide, {rows} rows, {addends} outputs a write, {reads} reads: within {worst:E2}");
            Assert.True(worst <= 1e-6, $"{worst:E2}");
        }
        finally
        {
            Executor.Invalidate(weight.AddrOfPinnedObject());
            weight.Free();
            foreach (GCHandle pin in pins) pin.Free();
        }
    }

    /// <summary>A read that leaves the graph keeps its values although a later node reads it too and more nodes follow: the memory is that of the node it is a
    /// view of. (A drafter's last feature is such a read, which the output matrix takes too.)</summary>
    [StepKernelsTheory(MetalKernels.DeltaNets)]
    [InlineData(3072, 1, false)]
    [InlineData(3072, 40, false)]
    [InlineData(3072, 40, true)]
    [InlineData(256, 17, true)]
    public void AReadThatLeavesTheGraphOutlivesItsReaders(int n, int rows, bool written)
    {
        var random = new Random(n + rows);
        float[] first = Normal(random, (long)Streams * n * rows), update = Normal(random, (long)n * rows), gains = Normal(random, n), read = [0.7f, -0.2f, 0.45f];
        float[] keep = [1f, 0.93f, 0.4f], add = [0.3f, 1.2f, -0.8f];
        GCHandle weight = GCHandle.Alloc(gains, GCHandleType.Pinned), a = GCHandle.Alloc(first, GCHandleType.Pinned), b = GCHandle.Alloc(update, GCHandleType.Pinned);
        try
        {
            var g = new GraphProgramBuilder(record: true);
            int streams = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [(long)Streams * n, rows], IntPtr.Zero, (long)Floats * first.Length);
            int block = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [n, rows], IntPtr.Zero, (long)Floats * update.Length);
            int gain = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [n], weight.AddrOfPinnedObject(), (long)Floats * n);
            int from = written ? Write(g, streams, block, n, keep, add) : g.Op(GraphOp.Concat, [g.Op(GraphOp.View, [streams], [2, 2 * n, rows, 1, 1, Streams * n * Floats, 0, 0, 0]),
                g.Op(GraphOp.View, [streams], [2, n, rows, 1, 1, Streams * n * Floats, 0, 0, 2 * n * Floats])], [0]);
            int row = Read(g, from, gain, n, rows, read);
            g.Output(row, (long)n * rows);
            // Its reader, and nodes as wide as it and wider behind that, of other values.
            int last = g.Op(GraphOp.Scale, [row], [], [3f]);
            for (int i = 0; i < 4; i++)
            {
                last = g.Op(GraphOp.Concat, [last, last], [0]);
                last = g.Op(GraphOp.Cont, [g.Op(GraphOp.View, [last], [2, n, rows, 1, 1, 2 * n * Floats, 0, 0, 0])]);
            }
            g.Output(last, (long)n * rows);
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run([streams, block], [a.AddrOfPinnedObject(), b.AddrOfPinnedObject()], [(long)Floats * first.Length, (long)Floats * update.Length]), plan.LastError);
            double[] at = Array.ConvertAll(first, v => (double)v);
            if (written)
                for (int i = 0; i < at.Length; i++)
                {
                    int r = i / (Streams * n), s = i / n % Streams;
                    at[i] = at[i] * keep[s] + update[r * n + i % n] * (double)add[s];
                }
            double[] exact = RuleOfRead(at, gains, n, read);
            Assert.True(Error(plan.Outputs[1], Array.ConvertAll(exact, v => 3 * v)) <= 1e-6, "the nodes behind the read");
            double error = Error(plan.Outputs[0], exact);
            output.WriteLine($"{n} wide, {rows} rows: the read within {error:E2}");
            Assert.True(error <= 1e-6, $"{error:E2}");
        }
        finally
        {
            Executor.Invalidate(weight.AddrOfPinnedObject());
            foreach (GCHandle of in new[] { weight, a, b }) of.Free();
        }
    }

    /// <summary>A dense product of many rows takes a read as half rows that its node writes; where the norm weight could carry a value past a half's range
    /// it takes the floats, and rounds them in a pass that scales each row.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(1)]
    [InlineData(20000)]
    public void AProductTakesReadsOfAnySize(double size)
    {
        const int n = 3072, rows = 40, outputs = 256, q8 = 8;
        var random = new Random(7);
        float[] first = Normal(random, (long)Streams * n * rows), gains = Normal(random, n, size), read = [0.7f, -0.2f, 0.45f];
        var matrix = new MetalPromptExpertTests.Blocks(8, q8, n, outputs);
        GCHandle weight = GCHandle.Alloc(gains, GCHandleType.Pinned), values = GCHandle.Alloc(matrix.Raw, GCHandleType.Pinned), pin = GCHandle.Alloc(first, GCHandleType.Pinned);
        try
        {
            var g = new GraphProgramBuilder(record: true);
            int streams = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [(long)Streams * n, rows], IntPtr.Zero, (long)Floats * first.Length);
            int gain = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [n], weight.AddrOfPinnedObject(), (long)Floats * n);
            int w = g.Leaf(GraphLeafRole.Weight, q8, [n, outputs], values.AddrOfPinnedObject(), matrix.Raw.Length);
            g.Output(g.Op(GraphOp.MulMat, w, Read(g, streams, gain, n, rows, read)), (long)outputs * rows);
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: false, reorder: false));
            Assert.True(plan.Run([streams], [pin.AddrOfPinnedObject()], [(long)Floats * first.Length]), plan.LastError);
            double[] x = RuleOfRead(Array.ConvertAll(first, v => (double)v), gains, n, read);
            Assert.Equal(size > 1, x.Max(Math.Abs) > 65504);
            var exact = new double[outputs * rows];
            for (int o = 0; o < outputs; o++)
            {
                double[] of = matrix.Row(o);
                for (int r = 0; r < rows; r++)
                    for (int i = 0; i < n; i++) exact[r * outputs + o] += of[i] * x[r * n + i];
            }
            double error = Error(plan.Outputs[0], exact);
            output.WriteLine($"norm weights of about {size}: within {error:E2}");
            Assert.True(error <= 2e-3, $"{error:E2}");
        }
        finally
        {
            foreach (GCHandle of in new[] { weight, values, pin })
            {
                Executor.Invalidate(of.AddrOfPinnedObject());
                of.Free();
            }
        }
    }
}
