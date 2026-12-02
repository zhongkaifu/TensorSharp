// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GraphFusion.AdaLnModulate (RMSNorm form) and GatedResidual of a WideTokenProducts program over a segment table nothing
/// serves - every table on ggml_metal, and on ggml_cuda a table longer than the fused stages' eight segments (an edit's
/// packed [text | references | target]) - are lowered to the DiT offload's segment nodes (ggml_ops_graph_builder.cpp
/// try_lower_dit_segments): the norm stays ggml's RMS_NORM and MUL, and one kernel does each row's segment arithmetic in place
/// of the region's per-segment views, MULs, ADDs and CONCATs. Each case runs one DiT block's modulations and residuals both
/// ways - the same program marked WideTokenProducts (lowered) and not (the region's ops on ggml's kernels) - and requires
/// the same bits, signed zeros, subnormal products and every replay of new inputs and a new table included.
/// </summary>
public sealed class GraphDitSegmentNodeTests(ITestOutputHelper output)
{
    private sealed class Inputs : IDisposable
    {
        private readonly List<GCHandle> _pins = new();
        public readonly List<int> Nodes = new();
        public readonly List<IntPtr> Data = new();
        public readonly List<long> Bytes = new();

        public int F32(GraphProgramBuilder g, float[] values, params long[] ne) => Add(g, GraphFormat.F32, values, values.Length * 4L, ne);

        public int I32(GraphProgramBuilder g, int[] values, params long[] ne) => Add(g, GraphFormat.I32, values, values.Length * 4L, ne);

        private int Add(GraphProgramBuilder g, int format, Array values, long bytes, long[] ne)
        {
            int node = g.Leaf(GraphLeafRole.Input, format, ne, IntPtr.Zero, bytes);
            Nodes.Add(node);
            Data.Add(Pin(values));
            Bytes.Add(bytes);
            return node;
        }

        public IntPtr Pin(Array values)
        {
            GCHandle h = GCHandle.Alloc(values, GCHandleType.Pinned);
            _pins.Add(h);
            return h.AddrOfPinnedObject();
        }

        /// <summary>Input <paramref name="index"/>'s values for the next run (the same shape).</summary>
        public void Replace(int index, Array values) => Data[index] = Pin(values);

        public void Dispose()
        {
            foreach (GCHandle h in _pins) h.Free();
        }
    }

    /// <summary>An edit's table at a small scale: text runs (column 1, text at the current t) alternating with three
    /// pictures' vision rows (column 0), three references at the second timestep (column 18) that the merge joins, an empty
    /// segment, and the target (column 0).</summary>
    private static GraphSegment[] EditSegments(int rows)
    {
        int[] ends = { 37, 137, 140, 240, 250, 300, 310, 410, 500, 500, 520 };
        int[] cols = { 1, 0, 1, 0, 1, 0, 1, 18, 18, 18, 18 };
        var s = new List<GraphSegment>();
        int start = 0;
        for (int i = 0; i < ends.Length; i++)
        {
            s.Add(new GraphSegment(start, ends[i], cols[i]));
            start = ends[i];
        }
        s.Add(new GraphSegment(start, rows, 0));
        return s.ToArray();
    }

    private static GraphSegment[] ManySegments(int rows, int count)
    {
        var s = new GraphSegment[count];
        for (int i = 0; i < count; i++)
            s[i] = new GraphSegment(rows * i / count, rows * (i + 1) / count, (i % 2) * 6);
        return s;
    }

    /// <summary>Normal-ish values with exact zeros of both signs, and (with <paramref name="tiny"/>) values whose products
    /// with the modulations fall below F32's normal range.</summary>
    private static float[] Values(Random rng, long n, float scale, bool tiny)
    {
        var v = new float[n];
        for (long i = 0; i < n; i++)
        {
            double u = rng.NextDouble();
            // Tiny magnitudes 1e-25 .. 1e-15: products of two of them (1e-50 .. 1e-30) span F32's subnormals (below 1.2e-38).
            double sign = rng.NextDouble() < 0.5 ? -1 : 1;
            v[i] = u < 0.01 ? 0f : u < 0.02 ? -0f : tiny && u < 0.12 ? (float)(sign * Math.Pow(10, -15 - 10 * rng.NextDouble()))
                : (float)((rng.NextDouble() * 2 - 1) * scale);
        }
        return v;
    }

    /// <summary>One block's modulations and residuals: h1 = mod(x; 0, 1), x1 = x + h1' * gate 2, h2 = mod(x1; 3, 4),
    /// x2 = x1 + h2' * gate 5, where h' is a fixed product of h (an elementwise SCALE keeps it cheap and exact), all on one
    /// segment table and one modulation matrix [hidden, 36] (two timesteps). Outputs x2.</summary>
    private static (int Output, int Table, int X, int Mods) Block(GraphProgramBuilder g, Inputs inputs, float[] x, float[] w1, float[] w2,
        float[] mods, GraphSegment[] segments, int hidden, int rows)
    {
        const float eps = 1e-6f;
        int xn = inputs.F32(g, x, hidden, rows);
        int mn = inputs.F32(g, mods, hidden, 36);
        int table = inputs.I32(g, GraphDitRegions.SegmentTable(segments), 3, segments.Length);
        int w1n = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, new long[] { hidden }, inputs.Pin(w1), w1.Length * 4L);
        int w2n = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, new long[] { hidden }, inputs.Pin(w2), w2.Length * 4L);
        int Scale(int node, float f) => g.Op(GraphOp.Scale, stackalloc[] { node }, default, stackalloc[] { f });
        int h = GraphDitRegions.AdaLnModulate(g, xn, w1n, mn, table, segments, hidden, 0, 1, eps);
        int x1 = GraphDitRegions.GatedResidual(g, xn, Scale(h, 0.75f), -1, -1, mn, table, segments, hidden, 2);
        h = GraphDitRegions.AdaLnModulate(g, x1, w2n, mn, table, segments, hidden, 3, 4, eps);
        int x2 = GraphDitRegions.GatedResidual(g, x1, Scale(h, -1.25f), -1, -1, mn, table, segments, hidden, 5);
        return (x2, table, xn, mn);
    }

    private static int Lowered(IGraphPlan plan) => GgmlGraphExecutor.LoweredRegions(plan);

    private static void AssertSameBits(string what, float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        int differ = 0, first = -1;
        for (int i = 0; i < want.Length; i++)
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]))
            {
                if (first < 0) first = i;
                differ++;
            }
        Assert.True(differ == 0, $"{what}: {differ} of {want.Length} values differ from the ops' bits (first at {first}: ops {(first >= 0 ? want[first] : 0)}, lowered {(first >= 0 ? got[first] : 0)})");
    }

    /// <summary>Runs the block both ways over <paramref name="segments"/>, twice (the second time with new activations and
    /// modulations), and compares the bits. With <paramref name="second"/>, the lowered plan runs a third time with that
    /// table as its input (a table is read at every run), against the ops of a program built over it (the ops' views are
    /// the table they were built with). Returns the lowered program's lowered-region count.</summary>
    private int Verify(GgmlBackendType backend, GraphSegment[] segments, GraphSegment[] second, int hidden, int rows, bool tiny)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        var rng = new Random(4242 + segments.Length);
        float[] x = Values(rng, (long)hidden * rows, 3f, tiny), w1 = Values(rng, hidden, 1.5f, false), w2 = Values(rng, hidden, 1.5f, false);
        float[] mods = Values(rng, hidden * 36L, 0.5f, tiny);
        float[] x2 = Values(rng, (long)hidden * rows, 2f, tiny), mods2 = Values(rng, hidden * 36L, 0.7f, tiny);
        GraphDitRegions.CheckSegments(segments, rows, 36, 5);
        if (second != null) GraphDitRegions.CheckSegments(second, rows, 36, 5);

        // runs: (x, mods), (x2, mods2), and with `second`, (x2, mods2) over that table.
        List<float[]> Runs(bool wide, GraphSegment[] built, bool replaceTable, out int lowered)
        {
            var results = new List<float[]>();
            var g = new GraphProgramBuilder(record: true);
            if (wide) g.MarkWideTokenProducts();
            using var inputs = new Inputs();
            var (y, table, xn, mn) = Block(g, inputs, x, w1, w2, mods, built, hidden, rows);
            g.Output(y, (long)hidden * rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(g.ToProgram(replayable: true, reorder: false));
            lowered = Lowered(plan);
            int At(int node) => inputs.Nodes.IndexOf(node);
            Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
            results.Add((float[])plan.Outputs[0].Clone());
            inputs.Replace(At(xn), x2);
            inputs.Replace(At(mn), mods2);
            Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
            results.Add((float[])plan.Outputs[0].Clone());
            if (replaceTable)
            {
                inputs.Replace(At(table), GraphDitRegions.SegmentTable(second));
                Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
                results.Add((float[])plan.Outputs[0].Clone());
            }
            return results;
        }

        List<float[]> ops = Runs(false, segments, false, out int opsLowered);
        Assert.Equal(0, opsLowered);
        if (second != null)
        {
            List<float[]> opsSecond = Runs(false, second, false, out _);
            ops.Add(opsSecond[1]);
        }
        List<float[]> lowered = Runs(true, segments, second != null, out int count);
        Assert.Equal(ops.Count, lowered.Count);
        for (int i = 0; i < ops.Count; i++)
        {
            AssertSameBits($"{backend} run {i}", ops[i], lowered[i]);
            Assert.All(lowered[i], v => Assert.True(float.IsFinite(v)));
        }
        output.WriteLine($"{backend}: {segments.Length} segments, {hidden} x {rows}, {count} regions lowered, {ops.Count} runs bit-identical to the ops");
        return count;
    }

    private static GraphSegment[] Shifted(GraphSegment[] segments, int by)
    {
        // The same number of segments, boundaries moved (the next request's table): each inner boundary moved by `by` rows.
        var s = (GraphSegment[])segments.Clone();
        for (int i = 0; i < s.Length; i++)
        {
            int start = i == 0 ? 0 : s[i - 1].End;
            int end = i == s.Length - 1 ? s[i].End : Math.Max(start, s[i].End - by);
            s[i] = new GraphSegment(start, end, s[i].Column);
        }
        return s;
    }

    // ---- ggml_metal: every table is lowered

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalEditTableIsLoweredBitExact()
    {
        const int hidden = 512, rows = 777;
        GraphSegment[] s = EditSegments(rows);
        Assert.Equal(4, Verify(GgmlBackendType.Metal, s, Shifted(s, 3), hidden, rows, tiny: false));
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalTextToImageTableIsLoweredBitExact()
    {
        const int hidden = 384, rows = 300;
        var s = new[] { new GraphSegment(0, 27, 1), new GraphSegment(27, rows, 0) };
        Assert.Equal(4, Verify(GgmlBackendType.Metal, s, null, hidden, rows, tiny: false));
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalSubnormalProductsMatchTheOps()
    {
        const int hidden = 256, rows = 520;
        Assert.Equal(4, Verify(GgmlBackendType.Metal, EditSegments(rows), null, hidden, rows, tiny: true));
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalOddWidthTakesTheScalarKernelBitExact()
    {
        const int hidden = 130, rows = 600;
        Assert.Equal(4, Verify(GgmlBackendType.Metal, EditSegments(rows), null, hidden, rows, tiny: false));
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalTableLongerThanTheNodesTakeKeepsItsOps()
    {
        const int hidden = 128, rows = 650;
        Assert.Equal(0, Verify(GgmlBackendType.Metal, ManySegments(rows, 65), null, hidden, rows, tiny: false));
    }

    // ---- ggml_cuda: past the fused stages' eight segments

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaEditTableIsLoweredBitExact()
    {
        const int hidden = 512, rows = 777;
        GraphSegment[] s = EditSegments(rows);
        Assert.Equal(4, Verify(GgmlBackendType.Cuda, s, Shifted(s, 3), hidden, rows, tiny: false));
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaSubnormalProductsMatchTheOps()
    {
        const int hidden = 256, rows = 520;
        Assert.Equal(4, Verify(GgmlBackendType.Cuda, EditSegments(rows), null, hidden, rows, tiny: true));
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaOddWidthTakesTheScalarKernelBitExact()
    {
        const int hidden = 130, rows = 600;
        Assert.Equal(4, Verify(GgmlBackendType.Cuda, EditSegments(rows), null, hidden, rows, tiny: false));
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaTableLongerThanTheNodesTakeKeepsItsOps()
    {
        const int hidden = 128, rows = 650;
        Assert.Equal(0, Verify(GgmlBackendType.Cuda, ManySegments(rows, 65), null, hidden, rows, tiny: false));
    }

    // ---- timing (TS_DIT_SEGMENT_BENCH=1): one block's two modulations and two residuals at the sticker edit's size

    /// <summary>The block at MiniMax-H3-Image's width (5,376) over the 3-picture sticker edit's 10,458 rows and an edit's
    /// table, lowered and as the ops, the activations and modulations resident (weights) so a run is its compute: the mean
    /// of 8 runs after 2 warm ones. Prints only; runs when TS_DIT_SEGMENT_BENCH=1 (an on-device measurement, not a check).</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalBlockTiming() => Time(GgmlBackendType.Metal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaBlockTiming() => Time(GgmlBackendType.Cuda);

    private void Time(GgmlBackendType backend)
    {
        if (Environment.GetEnvironmentVariable("TS_DIT_SEGMENT_BENCH") != "1")
        {
            output.WriteLine("TS_DIT_SEGMENT_BENCH=1 runs the timing");
            return;
        }
        GgmlBasicOps.EnsureBackendAvailable(backend);
        const int hidden = 5376, rows = 10458;
        int[] ends = { 410, 1430, 1440, 2460, 2470, 2980, 3104, 4100, 5900, 6363 };
        int[] cols = { 1, 0, 1, 0, 1, 0, 1, 18, 18, 18 };
        var segs = new List<GraphSegment>();
        int start = 0;
        for (int i = 0; i < ends.Length; i++) { segs.Add(new GraphSegment(start, ends[i], cols[i])); start = ends[i]; }
        segs.Add(new GraphSegment(start, rows, 0));
        GraphSegment[] segments = segs.ToArray();
        var rng = new Random(77);
        float[] x = Values(rng, (long)hidden * rows, 3f, false), w1 = Values(rng, hidden, 1.5f, false), w2 = Values(rng, hidden, 1.5f, false);
        float[] mods = Values(rng, hidden * 36L, 0.5f, false);
        foreach (bool wide in new[] { false, true, false, true })
        {
            var g = new GraphProgramBuilder(record: true);
            if (wide) g.MarkWideTokenProducts();
            using var inputs = new Inputs();
            const float eps = 1e-6f;
            int Weight(float[] v, params long[] ne) => g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, ne, inputs.Pin(v), v.Length * 4L);
            int xn = Weight(x, hidden, rows), mn = Weight(mods, hidden, 36), w1n = Weight(w1, hidden), w2n = Weight(w2, hidden);
            int table = inputs.I32(g, GraphDitRegions.SegmentTable(segments), 3, segments.Length);
            int Scale(int node, float f) => g.Op(GraphOp.Scale, stackalloc[] { node }, default, stackalloc[] { f });
            int h = GraphDitRegions.AdaLnModulate(g, xn, w1n, mn, table, segments, hidden, 0, 1, eps);
            int x1 = GraphDitRegions.GatedResidual(g, xn, Scale(h, 0.75f), -1, -1, mn, table, segments, hidden, 2);
            h = GraphDitRegions.AdaLnModulate(g, x1, w2n, mn, table, segments, hidden, 3, 4, eps);
            int y = GraphDitRegions.GatedResidual(g, x1, Scale(h, -1.25f), -1, -1, mn, table, segments, hidden, 5);
            // A small output (one row) so the download does not dominate.
            int one = g.Op(GraphOp.View, stackalloc[] { y }, stackalloc long[] { 2, hidden, 1, 1, 1, hidden * 4L, 0, 0, 0 });
            g.Output(g.Op(GraphOp.Cont, one), hidden);
            using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(g.ToProgram(replayable: true, reorder: false));
            var clock = new System.Diagnostics.Stopwatch();
            for (int i = 0; i < 10; i++)
            {
                if (i == 2) clock.Restart();
                Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
            }
            output.WriteLine($"{backend} {(wide ? "lowered" : "ops    ")}: {clock.Elapsed.TotalMilliseconds / 8:F2} ms a block (2 modulations, "
                + $"2 residuals, 2 scales) at {hidden} x {rows}, {segments.Length} segments, {Lowered(plan)} lowered");
        }
    }

    // ---- ggml_cpu: no segment nodes; a wide program builds the same ops

    [GgmlFact(BackendType.GgmlCpu)]
    public void CpuKeepsTheOps()
    {
        const int hidden = 128, rows = 600;
        Assert.Equal(0, Verify(GgmlBackendType.Cpu, EditSegments(rows), null, hidden, rows, tiny: true));
    }
}
