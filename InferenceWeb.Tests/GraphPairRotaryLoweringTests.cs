// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GraphFusion.PairRotary (a rotary embedding of interleaved pairs from tables, its results half-split: Qwen-Image-2.1's q
/// and k, Wan's on the GGML backends) on the GGML executor, which lowers the region (ggml_ops_graph_builder.cpp
/// try_lower_pair_rotary) to one node of the DiT offload's, a thread a pair, on ggml_metal and, in a program marked
/// WideTokenProducts, on ggml_cuda, in place of the region's ops, whose stride-2 views hold ONE value a row (a threadgroup
/// each on ggml-metal). A ggml_metal graph that cannot hold the node (a rank's graph of a ranked run) takes rows of half a
/// head on ggml's own kernels: one copy that splits the pairs, two MULs over both halves, the SUB, the ADD and the CONCAT.
/// The other backends run the ops as fast as those rows and keep them. Each case runs the rotation three ways and
/// requires the same bits: the region as the backend runs it, the same ops
/// outside a region (ggml's kernels over the rows of one value, the graph main built), and an oracle in single precision
/// that rounds each of the four products and the two sums on its own (ggml_vulkan: within a few roundings of it, since
/// ggml 1.4.0 runs a product and the sum that reads it in one shader). Signed zeros, products below F32's normal range and
/// every replay with new values and new tables are included; the plan's census says which form ran, so a backend that fell
/// back to the ops fails here too.
/// </summary>
public sealed class GraphPairRotaryLoweringTests(ITestOutputHelper output)
{
    private sealed class Inputs : IDisposable
    {
        private readonly List<GCHandle> _pins = new();
        public readonly List<int> Nodes = new();
        public readonly List<IntPtr> Data = new();
        public readonly List<long> Bytes = new();

        public int F32(GraphProgramBuilder g, float[] values, params long[] ne)
        {
            int node = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, ne, IntPtr.Zero, values.Length * 4L);
            Nodes.Add(node);
            Data.Add(Pin(values));
            Bytes.Add(values.Length * 4L);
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

    /// <summary>Values with exact zeros of both signs and, with <paramref name="tiny"/>, magnitudes whose products with a
    /// table entry fall below F32's normal range.</summary>
    private static float[] Values(Random rng, long n, float scale, bool tiny)
    {
        var v = new float[n];
        for (long i = 0; i < n; i++)
        {
            double u = rng.NextDouble();
            double sign = rng.NextDouble() < 0.5 ? -1 : 1;
            v[i] = u < 0.01 ? 0f : u < 0.02 ? -0f : tiny && u < 0.15 ? (float)(sign * Math.Pow(10, -30 - 8 * rng.NextDouble()))
                : (float)((rng.NextDouble() * 2 - 1) * scale);
        }
        return v;
    }

    /// <summary>cos and sin [half, rows] of each pair's angle (position times a per-pair frequency, as a rotary table is
    /// made), with the exact entries a table holds at position 0 and a few zeros of both signs.</summary>
    private static (float[] Cos, float[] Sin) Tables(Random rng, int half, int rows, bool tiny)
    {
        var cos = new float[(long)half * rows];
        var sin = new float[(long)half * rows];
        double offset = rng.NextDouble() * 7;
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < half; j++)
            {
                double angle = r == 0 ? 0 : (r + offset) * Math.Pow(10000, -(double)j / half);
                long at = (long)r * half + j;
                cos[at] = (float)Math.Cos(angle);
                sin[at] = (float)Math.Sin(angle);
                double u = rng.NextDouble();
                if (u < 0.01) sin[at] = -0f;
                else if (u < 0.02) cos[at] = 0f;
                else if (tiny && u < 0.1) sin[at] = (float)Math.Pow(10, -12 - 6 * rng.NextDouble());
            }
        return (cos, sin);
    }

    /// <summary>The region's definition in single precision: each product and each sum rounded on its own.</summary>
    private static float[] Oracle(float[] x, float[] cos, float[] sin, int d, int heads, int rows)
    {
        int half = d / 2;
        var y = new float[x.Length];
        for (int r = 0; r < rows; r++)
            for (int h = 0; h < heads; h++)
            {
                long at = ((long)r * heads + h) * d;
                for (int j = 0; j < half; j++)
                {
                    float e = x[at + 2 * j], o = x[at + 2 * j + 1], c = cos[(long)r * half + j], s = sin[(long)r * half + j];
                    float ec = e * c;
                    float os = o * s;
                    float oc = o * c;
                    float es = e * s;
                    y[at + j] = ec - os;
                    y[at + half + j] = oc + es;
                }
            }
        return y;
    }

    /// <summary>The region's ops outside a region: the graph Qwen-Image-2.1's denoiser built before the lowering, which
    /// ggml's kernels run over the views' rows of one value.</summary>
    private static int PlainOps(GraphProgramBuilder g, int x, int cos, int sin, long d, long heads, long rows)
    {
        long half = d / 2;
        int View(int node, long offset) => g.Op(GraphOp.View, stackalloc[] { node },
            stackalloc long[] { 4, 1, half, heads, rows, 8, d * 4, d * heads * 4, offset });
        int Reshape(int node, params long[] ne) => g.Op(GraphOp.Reshape, stackalloc[] { node }, ne);
        int x4 = Reshape(x, 2, half, heads, rows);
        int even = View(x4, 0), odd = View(x4, 4);
        int c = Reshape(cos, 1, half, 1, rows), s = Reshape(sin, 1, half, 1, rows);
        int ep = Reshape(g.Op(GraphOp.Sub, g.Op(GraphOp.Mul, even, c), g.Op(GraphOp.Mul, odd, s)), half, heads, rows);
        int op = Reshape(g.Op(GraphOp.Add, g.Op(GraphOp.Mul, odd, c), g.Op(GraphOp.Mul, even, s)), half, heads, rows);
        return g.Op(GraphOp.Concat, stackalloc[] { ep, op }, stackalloc long[] { 0 });
    }

    /// <summary>The kernels one rotation runs (views and reshapes run none). The ops take seven: four MULs, a SUB, an ADD
    /// and a CONCAT; the rows of half a head six: the copy that splits the pairs, two MULs, the SUB, the ADD and the CONCAT.</summary>
    private const long OpsKernels = 7, RowsKernels = 6, NodeKernels = 1;

    /// <summary>What a backend's lowering builds: TensorSharp's node on ggml_metal and, in a program marked
    /// WideTokenProducts (whose run takes the DiT offload), on ggml_cuda; elsewhere the ops, which those backends run as
    /// fast as the rows.</summary>
    private static bool TakesNode(GgmlBackendType backend, bool wide) => backend == GgmlBackendType.Metal || (backend == GgmlBackendType.Cuda && wide);

    private static long LoweredKernels(GgmlBackendType backend, bool wide) => TakesNode(backend, wide) ? NodeKernels : OpsKernels;

    private static int LoweredRegions(GgmlBackendType backend, bool wide) => TakesNode(backend, wide) ? 1 : 0;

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
        Assert.True(differ == 0, $"{what}: {differ} of {want.Length} values differ (first at {first}: want {(first >= 0 ? want[first] : 0):R}, got {(first >= 0 ? got[first] : 0):R})");
    }

    /// <summary>The oracle's bits. On ggml_vulkan the rounding of one product and its sum may be one (ggml's fused shaders, off with
    /// GGML_VK_DISABLE_FUSION=1): a few units in the last place of the largest operand, for each rotation of the chain.</summary>
    private static void AssertOracle(GgmlBackendType backend, string what, float[] want, float[] got, float[] x, int rotations = 1)
    {
        if (backend != GgmlBackendType.Vulkan)
        {
            AssertSameBits(what, want, got);
            return;
        }
        Assert.Equal(want.Length, got.Length);
        float largest = 0, apart = 0;
        foreach (float v in x) largest = Math.Max(largest, Math.Abs(v));
        for (int i = 0; i < want.Length; i++) apart = Math.Max(apart, Math.Abs(want[i] - got[i]));
        Assert.True(apart <= 4 * rotations * MathF.ScaleB(largest, -23), $"{what}: {apart} apart, with operands up to {largest}");
    }

    /// <summary>One program: <paramref name="rotations"/> rotations in a chain (each reads the one before), as a region or as
    /// plain ops, run with (x, tables) and again with (x2, tables2). Returns both runs' results.</summary>
    private static List<float[]> Runs(GgmlBackendType backend, bool region, bool wide, int d, int heads, int rows, int rotations, float[] x,
        float[] cos, float[] sin, float[] x2, float[] cos2, float[] sin2, out int lowered, out long kernels)
    {
        var results = new List<float[]>();
        var g = new GraphProgramBuilder(record: true);
        if (wide) g.MarkWideTokenProducts();
        using var inputs = new Inputs();
        int half = d / 2;
        int xn = inputs.F32(g, x, d, heads, rows), cn = inputs.F32(g, cos, half, rows), sn = inputs.F32(g, sin, half, rows);
        int y = xn;
        for (int i = 0; i < rotations; i++)
            y = region ? GraphDitRegions.PairRotary(g, y, cn, sn, d, heads, rows) : PlainOps(g, y, cn, sn, d, heads, rows);
        g.Output(y, (long)d * heads * rows);
        using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(g.ToProgram(replayable: true, reorder: false));
        lowered = GgmlGraphExecutor.LoweredRegions(plan);
        Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
        results.Add((float[])plan.Outputs[0].Clone());
        kernels = ((IGraphPlanCensus)plan).Census?.Kernels ?? -1;
        inputs.Replace(0, x2);
        inputs.Replace(1, cos2);
        inputs.Replace(2, sin2);
        Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
        results.Add((float[])plan.Outputs[0].Clone());
        return results;
    }

    private void Verify(GgmlBackendType backend, int d, int heads, int rows, bool tiny, int rotations = 1, bool wide = false)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        var rng = new Random(9001 + d * 31 + heads * 7 + rows + (tiny ? 1 : 0));
        long n = (long)d * heads * rows;
        float[] x = Values(rng, n, 3f, tiny), x2 = Values(rng, n, 40f, tiny);
        var (cos, sin) = Tables(rng, d / 2, rows, tiny);
        var (cos2, sin2) = Tables(rng, d / 2, rows, tiny);

        // The ops in a program that is not marked: its run is ggml's own on every backend.
        List<float[]> ops = Runs(backend, region: false, wide: false, d, heads, rows, rotations, x, cos, sin, x2, cos2, sin2, out int opsLowered, out long opsKernels);
        List<float[]> low = Runs(backend, region: true, wide, d, heads, rows, rotations, x, cos, sin, x2, cos2, sin2, out int lowered, out long kernels);
        output.WriteLine($"{backend} d {d} heads {heads} rows {rows} x{rotations}{(tiny ? " tiny" : "")}{(wide ? " wide" : "")}: ops {opsKernels} kernels, lowered {kernels} kernels ({lowered} regions)");
        Assert.Equal(0, opsLowered);
        Assert.Equal(OpsKernels * rotations, opsKernels);
        Assert.Equal(LoweredRegions(backend, wide) * rotations, lowered);
        Assert.Equal(LoweredKernels(backend, wide) * rotations, kernels);

        float[][] xs = { x, x2 }, cs = { cos, cos2 }, ss = { sin, sin2 };
        for (int run = 0; run < 2; run++)
        {
            AssertSameBits($"{backend} run {run}: the lowered region against the ops", ops[run], low[run]);
            // A device may flush a subnormal product; the ops and the lowering then flush alike, an IEEE oracle does not.
            if (tiny && backend != GgmlBackendType.Cpu) continue;
            float[] want = xs[run];
            for (int i = 0; i < rotations; i++) want = Oracle(want, cs[run], ss[run], d, heads, rows);
            AssertOracle(backend, $"{backend} run {run}: the lowered region against the oracle", want, low[run], xs[run], rotations);
        }
    }

    /// <summary>A head of 128 values (Qwen-Image-2.1's), a half that is no multiple of four, one pair, a half past a
    /// threadgroup's width, and enough heads and rows for many threadgroups; then values whose products are subnormal, and
    /// two rotations in a chain (a lowered node's result as the next one's operand).</summary>
    private void VerifyAll(GgmlBackendType backend)
    {
        Verify(backend, d: 128, heads: 4, rows: 37, tiny: false);
        Verify(backend, d: 6, heads: 3, rows: 5, tiny: false);
        Verify(backend, d: 2, heads: 1, rows: 1, tiny: false);
        Verify(backend, d: 2, heads: 5, rows: 3, tiny: false);
        Verify(backend, d: 1026, heads: 2, rows: 9, tiny: false);
        Verify(backend, d: 128, heads: 32, rows: 131, tiny: false);
        Verify(backend, d: 128, heads: 4, rows: 37, tiny: true);
        Verify(backend, d: 10, heads: 3, rows: 7, tiny: true);
        Verify(backend, d: 64, heads: 3, rows: 19, tiny: false, rotations: 3);
        // A program marked WideTokenProducts (a diffusion transformer's: its run takes the DiT offload on ggml_cuda).
        Verify(backend, d: 128, heads: 32, rows: 131, tiny: false, wide: true);
        Verify(backend, d: 6, heads: 3, rows: 5, tiny: true, wide: true);
        Verify(backend, d: 64, heads: 3, rows: 19, tiny: false, rotations: 3, wide: true);
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void CpuLoweringIsTheOpsBitForBit() => VerifyAll(GgmlBackendType.Cpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalLoweringIsTheOpsBitForBit() => VerifyAll(GgmlBackendType.Metal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaLoweringIsTheOpsBitForBit() => VerifyAll(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void VulkanLoweringIsTheOpsBitForBit() => VerifyAll(GgmlBackendType.Vulkan);

    /// <summary>Operands that are contiguous views into larger tensors (the rows from the second on of x and of the tables):
    /// the lowering reads them where they lie.</summary>
    private void VerifyViews(GgmlBackendType backend)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        const int d = 128, heads = 3, rows = 21, half = d / 2;
        var rng = new Random(77);
        float[] x = Values(rng, d * heads * rows, 2f, false);
        var (cos, sin) = Tables(rng, half, rows, false);
        var g = new GraphProgramBuilder(record: true);
        using var inputs = new Inputs();
        int xn = inputs.F32(g, x, d, heads, rows), cn = inputs.F32(g, cos, half, rows), sn = inputs.F32(g, sin, half, rows);
        int xView = g.Op(GraphOp.View, stackalloc[] { xn }, stackalloc long[] { 3, d, heads, rows - 1, 1, d * 4, d * heads * 4, 0, d * heads * 4 });
        int cView = g.Op(GraphOp.View, stackalloc[] { cn }, stackalloc long[] { 2, half, rows - 1, 1, 1, half * 4, 0, 0, half * 4 });
        int sView = g.Op(GraphOp.View, stackalloc[] { sn }, stackalloc long[] { 2, half, rows - 1, 1, 1, half * 4, 0, 0, half * 4 });
        int y = GraphDitRegions.PairRotary(g, xView, cView, sView, d, heads, rows - 1);
        g.Output(y, (long)d * heads * (rows - 1));
        using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(g.ToProgram(replayable: true, reorder: false));
        Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
        Assert.Equal(LoweredRegions(backend, wide: false), GgmlGraphExecutor.LoweredRegions(plan));
        Assert.Equal(LoweredKernels(backend, wide: false), ((IGraphPlanCensus)plan).Census?.Kernels ?? -1);
        float[] want = Oracle(x[(d * heads)..], cos[half..], sin[half..], d, heads, rows - 1);
        AssertOracle(backend, $"{backend}: views of the rows from the second on", want, plan.Outputs[0], x);
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void CpuLoweringReadsViewsWhereTheyLie() => VerifyViews(GgmlBackendType.Cpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalLoweringReadsViewsWhereTheyLie() => VerifyViews(GgmlBackendType.Metal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaLoweringReadsViewsWhereTheyLie() => VerifyViews(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void VulkanLoweringReadsViewsWhereTheyLie() => VerifyViews(GgmlBackendType.Vulkan);

    /// <summary>One rank's graph of a ranked run executes ggml's own nodes between the ranks' sums (TSGgml_GraphRunRanked
    /// refuses a graph with DiT offload nodes): its region is lowered to the rows of half a head on ggml_metal too.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalRankGraphIsLoweredToGgmlNodes()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        const int d = 128, heads = 4, rows = 23, half = d / 2;
        var rng = new Random(31);
        float[] x = Values(rng, d * heads * rows, 2f, false);
        var (cos, sin) = Tables(rng, half, rows, false);
        var g = new GraphProgramBuilder(record: true);
        using var inputs = new Inputs();
        int xn = inputs.F32(g, x, d, heads, rows), cn = inputs.F32(g, cos, half, rows), sn = inputs.F32(g, sin, half, rows);
        g.Output(GraphDitRegions.PairRotary(g, xn, cn, sn, d, heads, rows), (long)d * heads * rows);
        using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).CompileForRank(g.ToProgram(replayable: true, reorder: false), 0);
        Assert.True(plan.Run(inputs.Nodes.ToArray(), inputs.Data.ToArray(), inputs.Bytes.ToArray()), plan.LastError);
        Assert.Equal(1, GgmlGraphExecutor.LoweredRegions(plan));
        Assert.Equal(RowsKernels, ((IGraphPlanCensus)plan).Census?.Kernels ?? -1);
        AssertSameBits("a rank's graph on ggml_metal", Oracle(x, cos, sin, d, heads, rows), plan.Outputs[0]);
    }

    // ---------------------------------------------------------------- timing (prints; asserts nothing about time)

    /// <summary>One 1024x1024 Qwen-Image-2.1 step's rotation (a head of 128, 32 heads, 4,135 rows), sixteen in a chain over
    /// operands that stay on the device, the result's first values read back: the ops against the lowering.</summary>
    private void Time(GgmlBackendType backend)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        const int d = 128, heads = 32, rows = 4135, rotations = 16, reps = 5;
        var rng = new Random(5);
        float[] x = Values(rng, (long)d * heads * rows, 1f, false);
        var (cos, sin) = Tables(rng, d / 2, rows, false);
        IGraphExecutor executor = GgmlGraphExecutor.For(backend);
        var pins = new List<GCHandle>();
        IntPtr Pin(Array a)
        {
            GCHandle h = GCHandle.Alloc(a, GCHandleType.Pinned);
            pins.Add(h);
            return h.AddrOfPinnedObject();
        }
        IntPtr xp = Pin(x), cp = Pin(cos), sp = Pin(sin);
        try
        {
            // The ops; the region; the region in a program marked WideTokenProducts (a diffusion transformer's).
            double[] ms = new double[3];
            long[] kernels = new long[3];
            float[][] heads8 = new float[3][];
            for (int form = 0; form < 3; form++)
            {
                var g = new GraphProgramBuilder(record: true);
                if (form == 2) g.MarkWideTokenProducts();
                int xn = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, new long[] { d, heads, rows }, xp, x.Length * 4L);
                int cn = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, new long[] { d / 2, rows }, cp, cos.Length * 4L);
                int sn = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, new long[] { d / 2, rows }, sp, sin.Length * 4L);
                int y = xn;
                for (int i = 0; i < rotations; i++)
                    y = form >= 1 ? GraphDitRegions.PairRotary(g, y, cn, sn, d, heads, rows) : PlainOps(g, y, cn, sn, d, heads, rows);
                int head = g.Op(GraphOp.Cont, g.Op(GraphOp.View, stackalloc[] { y }, stackalloc long[] { 1, 8, 1, 1, 1, 32, 32, 32, 0 }));
                g.Output(head, 8);
                using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
                var none = Array.Empty<int>();
                Assert.True(plan.Run(none, Array.Empty<IntPtr>(), Array.Empty<long>()), plan.LastError);
                var best = double.MaxValue;
                for (int r = 0; r < reps; r++)
                {
                    var sw = Stopwatch.StartNew();
                    Assert.True(plan.Run(none, Array.Empty<IntPtr>(), Array.Empty<long>()), plan.LastError);
                    best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                }
                ms[form] = best / rotations;
                kernels[form] = (((IGraphPlanCensus)plan).Census?.Kernels ?? 0) / rotations;
                heads8[form] = (float[])plan.Outputs[0].Clone();
            }
            output.WriteLine($"{backend}: one rotation of [{d}, {heads}, {rows}] (best of {reps} runs of {rotations}): the ops {ms[0]:F3} ms ({kernels[0]} kernels), " +
                $"the region {ms[1]:F3} ms ({kernels[1]} kernels, {ms[0] / ms[1]:F1}x), in a wide program {ms[2]:F3} ms ({kernels[2]} kernels, {ms[0] / ms[2]:F1}x)");
            AssertSameBits($"{backend}: sixteen rotations' first values", heads8[0], heads8[1]);
            AssertSameBits($"{backend}: sixteen rotations' first values in a wide program", heads8[0], heads8[2]);
        }
        finally
        {
            executor.Invalidate(xp);
            executor.Invalidate(cp);
            executor.Invalidate(sp);
            foreach (GCHandle h in pins) h.Free();
        }
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void CpuRotationTiming() => Time(GgmlBackendType.Cpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalRotationTiming() => Time(GgmlBackendType.Metal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaRotationTiming() => Time(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void VulkanRotationTiming() => Time(GgmlBackendType.Vulkan);
}
