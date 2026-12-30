// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's gated delta-net step (GraphFusion.DeltaNetStep and the executor's TryCommitDeltaNetWindows, tsg_metal_gdn_step.h): a
/// layer's mixer over one row of each of several sequences, or over their verify windows, which leave the states as they were for the
/// commit to step. The values are the recurrence's in double precision to a few parts in ten million, a row's bits are its own
/// whatever step it is in, and a commit leaves the bits that decode rows leave.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalDeltaNetStepTests(ITestOutputHelper output) : IDisposable
{
    private const int S = 128, Room = 16, Floats = sizeof(float);
    private const float Eps = 1e-6f;
    private const int EveryPart = GgmlMetalStepKernels.Dense | GgmlMetalStepKernels.Experts | GgmlMetalStepKernels.HyperConnections | GgmlMetalStepKernels.DeltaNets;

    private readonly string _dir = Directory.CreateTempSubdirectory("ts-delta-net-step-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        Directory.Delete(_dir, recursive: true);
    }

    private static GgmlGraphExecutor Executor => GgmlGraphExecutor.For(GgmlBackendType.Metal);

    [DllImport("GgmlOps", CallingConvention = CallingConvention.Cdecl)]
    private static extern int TSGgml_HostReadBarrier();
    [DllImport("GgmlOps", CallingConvention = CallingConvention.Cdecl)]
    private static extern void TSGgml_TestFailQueuedRuns(int on);

    /// <summary>A layer's shape and weights, and rows of its projections: qkv, z, alpha and beta, in blocks of their own or as the
    /// parts of one packed row (as a packed in-projection leaves them).</summary>
    private sealed class Layer
    {
        public readonly int KeyHeads, ValueHeads, K, V, Channels, HeadWidth, Taps;
        public readonly bool Sigmoid;
        public readonly float[] Kernel, Dt, A, Norm;

        public Layer(int keyHeads, int valueHeads, bool sigmoid, int headWidth = S, int taps = 4, int seed = 5)
        {
            (KeyHeads, ValueHeads, Sigmoid, HeadWidth, Taps) = (keyHeads, valueHeads, sigmoid, headWidth, taps);
            (K, V) = (keyHeads * headWidth, valueHeads * headWidth);
            Channels = 2 * K + V;
            var random = new Random(seed);
            Kernel = Normal(random, taps * Channels, 0.5);
            Dt = Normal(random, valueHeads, 1);
            A = Enumerable.Range(0, valueHeads).Select(h => -0.02f * (1 + h % 5)).ToArray();
            Norm = Normal(random, headWidth, 1);
        }

        public int Cells => V * HeadWidth;
        public int PackedRow => Channels + V + 2 * ValueHeads;
        public int Saved => Room * (Channels + 2 * ValueHeads);
        public float[][] Rows(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Normal(random, PackedRow, 1)).ToArray();
        }
    }

    private static float[] Normal(Random random, int count, double scale)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++)
            values[i] = (float)(scale * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
        return values;
    }

    /// <summary>One sequence's memory: its convolution window, its state behind the room of a window's outputs, and what a window saves
    /// for its commit.</summary>
    private sealed class Sequence : IDisposable
    {
        private readonly List<(GCHandle Pin, float[] Values)> _pins = [];
        private readonly Layer _layer;
        public readonly float[] Window, Backing, Saved, History;
        private readonly float[] _window, _backing;

        public Sequence(Layer layer, int seed)
        {
            _layer = layer;
            var random = new Random(seed);
            _window = Normal(random, (layer.Taps - 1) * layer.Channels, 1);
            _backing = new float[StateOffset + layer.Cells];
            Normal(random, layer.Cells, 0.3).CopyTo(_backing, StateOffset);
            (Window, Backing) = (new float[_window.Length], new float[_backing.Length]);
            Saved = new float[layer.Saved];
            History = new float[(layer.Taps - 1 + Room) * layer.Channels];
            foreach (float[] values in new[] { Window, Backing, Saved, History }) _pins.Add((GCHandle.Alloc(values, GCHandleType.Pinned), values));
            Reset();
        }

        public int StateOffset => Room * _layer.V;
        public float[] InitialWindow => _window;
        public float[] InitialState => _backing[StateOffset..];

        public IntPtr Address(float[] values) => _pins.Single(p => ReferenceEquals(p.Values, values)).Pin.AddrOfPinnedObject();

        /// <summary>The memory as it was made; the executor takes it anew.</summary>
        public void Reset()
        {
            _window.CopyTo(Window, 0);
            _backing.CopyTo(Backing, 0);
            foreach ((GCHandle pin, _) in _pins) Executor.Invalidate(pin.AddrOfPinnedObject());
        }

        public int WindowLeaf(GraphProgramBuilder g) => g.Leaf(GraphLeafRole.State, GraphFormat.F32, [_layer.Taps - 1, _layer.Channels], Address(Window), Floats * Window.LongLength);

        public int BackingLeaf(GraphProgramBuilder g) => g.Leaf(GraphLeafRole.State, GraphFormat.F32, [Backing.Length], Address(Backing), Floats * Backing.LongLength);

        public int SavedLeaf(GraphProgramBuilder g) => g.Leaf(GraphLeafRole.State, GraphFormat.F32, [Saved.Length], Address(Saved), Floats * Saved.LongLength);

        public int HistoryLeaf(GraphProgramBuilder g) => g.Leaf(GraphLeafRole.State, GraphFormat.F32, [_layer.Taps - 1 + Room, _layer.Channels], Address(History), Floats * History.LongLength);

        public int StateView(GraphProgramBuilder g)
        {
            long w = _layer.HeadWidth, row = w * Floats, head = w * row;
            return g.Op(GraphOp.View, [BackingLeaf(g)], [4, w, w, _layer.ValueHeads, 1, row, head, _layer.Cells * (long)Floats, StateOffset * (long)Floats]);
        }

        /// <summary>The window and the state as a later graph reads them.</summary>
        public (float[] Window, float[] State) Read()
        {
            var g = new GraphProgramBuilder(record: true);
            g.Output(g.Op(GraphOp.Cont, WindowLeaf(g)), Window.Length);
            g.Output(g.Op(GraphOp.Cont, StateView(g)), _layer.Cells);
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run([], [], []), plan.LastError);
            return ((float[])plan.Outputs[0].Clone(), (float[])plan.Outputs[1].Clone());
        }

        public void Dispose()
        {
            foreach ((GCHandle pin, _) in _pins)
            {
                Executor.Invalidate(pin.AddrOfPinnedObject());
                pin.Free();
            }
        }
    }

    /// <summary>The layer's weights in memory of the test's own.</summary>
    private sealed class Weights : IDisposable
    {
        private readonly List<GCHandle> _pins = [];
        private readonly Layer _layer;
        public Weights(Layer layer)
        {
            _layer = layer;
            foreach (float[] values in new[] { layer.Kernel, layer.Dt, layer.A, layer.Norm }) _pins.Add(GCHandle.Alloc(values, GCHandleType.Pinned));
        }

        public int[] Leaves(GraphProgramBuilder g)
        {
            int Weight(int i, float[] values, params long[] shape)
                => g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, shape, _pins[i].AddrOfPinnedObject(), Floats * values.LongLength);
            return [Weight(0, _layer.Kernel, _layer.Taps, _layer.Channels), Weight(1, _layer.Dt, 1, _layer.ValueHeads), Weight(2, _layer.A, 1, _layer.ValueHeads),
                Weight(3, _layer.Norm, _layer.HeadWidth)];
        }

        public void Dispose()
        {
            foreach (GCHandle pin in _pins)
            {
                Executor.Invalidate(pin.AddrOfPinnedObject());
                pin.Free();
            }
        }
    }

    /// <summary>Runs one step of the layer, a row of each of the sequences or a verify window of each (<paramref name="counts"/> rows, the
    /// only one's: all), and returns its rows' outputs. The region's own ops stand in for a mixer: a step that ran them returns NaN.</summary>
    /// <param name="kept">Takes the step's plan, whose disposal would wait for the device.</param>
    private static float[][] Step(Layer layer, Weights weights, Sequence[] sequences, float[][] rows, bool window, bool packed, HostTableRead late = null,
        int[] counts = null, Kept kept = null)
    {
        int n = rows.Length;
        counts ??= [n];
        var g = new GraphProgramBuilder(record: true);
        int[] widths = [layer.Channels, layer.V, layer.ValueHeads, layer.ValueHeads];
        var blocks = new int[4];
        var inputs = new List<(int Node, float[] Values)>();
        if (packed)
        {
            int all = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [layer.PackedRow, n], IntPtr.Zero, (long)Floats * layer.PackedRow * n);
            inputs.Add((all, rows.SelectMany(r => r).ToArray()));
            for (int b = 0, at = 0; b < 4; at += widths[b++])
                blocks[b] = g.Op(GraphOp.View, [all], [2, widths[b], n, 1, 1, (long)Floats * layer.PackedRow, 0, 0, (long)Floats * at]);
        }
        else
            for (int b = 0, at = 0; b < 4; at += widths[b++])
            {
                int from = at, width = widths[b];
                blocks[b] = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, n], IntPtr.Zero, (long)Floats * width * n);
                inputs.Add((blocks[b], rows.SelectMany(r => r[from..(from + width)]).ToArray()));
            }
        var operands = new List<int>(blocks);
        operands.AddRange(weights.Leaves(g));
        long w = layer.HeadWidth;
        var ip = new List<long> { w, layer.KeyHeads, w, layer.ValueHeads, layer.Sigmoid ? 1 : 0, layer.Taps, window ? sequences.Length : 0 };
        for (int i = 0; i < sequences.Length; i++)
        {
            Sequence s = sequences[i];
            operands.Add(s.WindowLeaf(g));
            operands.Add(s.StateView(g));
            if (!window) continue;
            operands.Add(s.SavedLeaf(g));
            operands.Add(g.Op(GraphOp.View, [s.HistoryLeaf(g)],
                [2, layer.Taps - 1 + counts[i], layer.Channels, 1, 1, (long)Floats * (layer.Taps - 1 + counts[i]), 0, 0, 0]));
            ip.AddRange([counts[i], Room]);
        }
        g.BeginFused(GraphFusion.DeltaNetStep, operands.ToArray(), ip.ToArray(), [Eps]);
        int none = g.Op(GraphOp.Cont, blocks[1]);
        none = g.Op(GraphOp.Scale, [none], [], [float.NaN]);
        int result = g.Op(GraphOp.Reshape, [none], [w, layer.ValueHeads, n]);
        g.EndFused([result]);
        g.Output(g.Op(GraphOp.Reshape, [result], [layer.V, n]), (long)layer.V * n);
        IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
        kept?.Plans.Add(plan);
        GCHandle[] pins = inputs.Select(i => GCHandle.Alloc(i.Values, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(inputs.Select(i => i.Node).ToArray(), pins.Select(p => p.AddrOfPinnedObject()).ToArray(),
                inputs.Select(i => (long)Floats * i.Values.Length).ToArray(), late == null ? [] : [late]), plan.LastError);
            return Enumerable.Range(0, n).Select(r => plan.Outputs[0][(r * layer.V)..((r + 1) * layer.V)]).ToArray();
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
            if (kept == null) plan.Dispose();
        }
    }

    /// <summary>Plans that live as long as their test.</summary>
    private sealed class Kept : IDisposable
    {
        public readonly List<IGraphPlan> Plans = [];

        public void Dispose() => Plans.ForEach(p => p.Dispose());
    }

    /// <summary>Matrices of ones on the diagonal, whose products are the rows of halves they are given.</summary>
    private sealed class Identities : IDisposable
    {
        private readonly Dictionary<int, GCHandle> _pins = [];

        public int Leaf(GraphProgramBuilder g, int width)
        {
            if (!_pins.TryGetValue(width, out GCHandle pin))
            {
                var ones = new float[(long)width * width];
                for (long i = 0; i < width; i++) ones[i * (width + 1)] = 1;
                _pins[width] = pin = GCHandle.Alloc(ones, GCHandleType.Pinned);
            }
            return g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [width, width], pin.AddrOfPinnedObject(), (long)Floats * width * width);
        }

        public void Dispose()
        {
            foreach (GCHandle pin in _pins.Values)
            {
                Executor.Invalidate(pin.AddrOfPinnedObject());
                pin.Free();
            }
        }
    }

    /// <summary>Runs a prompt's rows through the layer as one region (GraphFusion.DeltaNetPrompt), whose own ops return NaN and, as a
    /// model's do, hand the window and the state on. With <paramref name="products"/> its projections are products and its outputs a
    /// product's rows, as in a model.</summary>
    private static float[][] Prompt(Layer layer, Weights weights, Sequence sequence, float[][] rows, Identities products = null)
    {
        int n = rows.Length, w = layer.HeadWidth;
        var g = new GraphProgramBuilder(record: true);
        int[] widths = [layer.Channels, layer.V, layer.ValueHeads, layer.ValueHeads];
        var values = new float[4][];
        var blocks = new int[4];
        for (int b = 0, at = 0; b < 4; at += widths[b++])
        {
            int from = at, width = widths[b];
            blocks[b] = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, n], IntPtr.Zero, (long)Floats * width * n);
            values[b] = rows.SelectMany(r => r[from..(from + width)]).ToArray();
        }
        int Projected(int b) => products == null || b > 1 ? blocks[b] : g.Op(GraphOp.MulMat, [products.Leaf(g, widths[b]), blocks[b]]);
        int[] mixed = [Projected(0), Projected(1), blocks[2], blocks[3]], carried = [sequence.WindowLeaf(g), sequence.StateView(g)];
        g.BeginFused(GraphFusion.DeltaNetPrompt, [.. mixed, .. weights.Leaves(g), .. carried],
            [w, layer.KeyHeads, w, layer.ValueHeads, layer.Sigmoid ? 1 : 0, layer.Taps], [Eps]);
        foreach (int target in carried)
            g.Effect(g.Op(GraphOp.Cpy, g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, target)], [], [float.NaN]), target));
        int result = g.Op(GraphOp.Reshape, [g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, mixed[1])], [], [float.NaN])], [w, layer.ValueHeads, n]);
        g.EndFused([result]);
        int y = g.Op(GraphOp.Reshape, [result], [layer.V, n]);
        g.Output(products == null ? y : g.Op(GraphOp.MulMat, [products.Leaf(g, layer.V), y]), (long)layer.V * n);
        using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: false, reorder: false));
        GCHandle[] pins = values.Select(v => GCHandle.Alloc(v, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(blocks, pins.Select(p => p.AddrOfPinnedObject()).ToArray(), values.Select(v => (long)Floats * v.Length).ToArray()), plan.LastError);
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
        return Enumerable.Range(0, n).Select(r => plan.Outputs[0][(r * layer.V)..((r + 1) * layer.V)]).ToArray();
    }

    /// <summary>Takes the first <paramref name="kept"/> rows of each layer's last window into its state and convolution window.</summary>
    private static bool Commit(Layer layer, Sequence[] layers, int rows, int kept, bool wait = true)
        => Commit(layer, layers.Select(s => (s, rows, kept)).ToArray(), wait);

    private static bool Commit(Layer layer, (Sequence Of, int Rows, int Kept)[] windows, bool wait = true)
        => Executor.TryCommitDeltaNetWindows(new(layer.HeadWidth, layer.KeyHeads, layer.HeadWidth, layer.ValueHeads, layer.Taps),
            windows.Select(w => new DeltaNetWindowCommit(w.Of.Address(w.Of.Window), w.Of.Address(w.Of.Backing), w.Of.Address(w.Of.Saved), w.Of.Address(w.Of.History),
                w.Of.StateOffset * (long)Floats, w.Rows, Room, w.Kept)).ToArray(), [], wait);

    /// <summary>The mixer's rows one after another in double precision, from a state and a convolution window that move on.</summary>
    private sealed class Exact(Layer layer, float[] window, float[] state)
    {
        public double[] Window { get; } = Array.ConvertAll(window, v => (double)v);
        public double[] State { get; } = Array.ConvertAll(state, v => (double)v);

        public double[] Row(float[] row)
        {
            int k = layer.K, v = layer.V, channels = layer.Channels, z0 = channels, alpha0 = channels + v, beta0 = alpha0 + layer.ValueHeads;
            var c = new double[channels];
            for (int ch = 0; ch < channels; ch++)
            {
                double sum = 0;
                for (int t = 0; t < 4; t++) sum += (t < 3 ? Window[3 * ch + t] : row[ch]) * layer.Kernel[4 * ch + t];
                (Window[3 * ch], Window[3 * ch + 1], Window[3 * ch + 2]) = (Window[3 * ch + 1], Window[3 * ch + 2], row[ch]);
                c[ch] = sum / (1 + Math.Exp(-sum));
            }
            for (int head = 0; head < 2 * layer.KeyHeads; head++)
            {
                double sum = 0;
                for (int i = 0; i < S; i++) sum += c[head * S + i] * c[head * S + i];
                double unit = 1 / Math.Max(Math.Sqrt(sum), Eps);
                for (int i = 0; i < S; i++) c[head * S + i] *= unit;
            }
            var y = new double[v];
            for (int head = 0; head < layer.ValueHeads; head++)
            {
                double decay = Math.Exp(Math.Log(1 + Math.Exp((double)row[alpha0 + head] + layer.Dt[head])) * layer.A[head]);
                double beta = 1 / (1 + Math.Exp(-(double)row[beta0 + head])), square = 0;
                ReadOnlySpan<double> q = c.AsSpan(head % layer.KeyHeads * S, S), key = c.AsSpan(k + head % layer.KeyHeads * S, S);
                for (int i = 0; i < S; i++)
                {
                    Span<double> cells = State.AsSpan((head * S + i) * S, S);
                    double read = 0, sum = 0;
                    for (int d = 0; d < S; d++) read += cells[d] * key[d];
                    double delta = (c[2 * k + head * S + i] - decay * read) * beta;
                    for (int d = 0; d < S; d++)
                    {
                        cells[d] = cells[d] * decay + key[d] * delta;
                        sum += cells[d] * q[d];
                    }
                    y[head * S + i] = sum / Math.Sqrt(S);
                    square += y[head * S + i] * y[head * S + i];
                }
                double unit = 1 / Math.Sqrt(square / S + Eps);
                for (int i = 0; i < S; i++)
                {
                    double z = row[z0 + head * S + i], gate = 1 / (1 + Math.Exp(-z));
                    y[head * S + i] *= unit * layer.Norm[i] * (layer.Sigmoid ? gate : z * gate);
                }
            }
            return y;
        }
    }

    /// <summary>The largest difference relative to the largest value.</summary>
    private static double Error(float[] values, double[] exact)
    {
        double worst = 0, most = 0;
        for (int i = 0; i < exact.Length; i++)
        {
            double difference = Math.Abs(values[i] - exact[i]);
            worst = Math.Max(worst, double.IsNaN(difference) ? double.PositiveInfinity : difference);
            most = Math.Max(most, Math.Abs(exact[i]));
        }
        return worst / most;
    }

    private static void SameBits(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                Assert.Fail($"{what}: value {i} is {actual[i]:G9}, not {expected[i]:G9}");
    }

    private static long Served(GraphFusion kind, Action run)
    {
        long before = Executor.RegionsServed(kind);
        run();
        return Executor.RegionsServed(kind) - before;
    }

    /// <summary>A step of one row a sequence: every row's output, state and window are the recurrence's, over several steps, and the
    /// bits of a step of that sequence alone.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(16, 32, true, 1)]
    [InlineData(16, 32, true, 6)]
    [InlineData(16, 48, false, 3)]
    [InlineData(2, 8, true, 5)]
    [InlineData(2, 2, false, 64)]
    [InlineData(1, 1, false, 2)]
    [InlineData(3, 6, true, 17)]
    public void ARowOfEverySequenceIsTheRecurrencesRow(int keyHeads, int valueHeads, bool sigmoid, int count)
    {
        var layer = new Layer(keyHeads, valueHeads, sigmoid);
        using var weights = new Weights(layer);
        Sequence[] sequences = Enumerable.Range(0, count).Select(s => new Sequence(layer, 100 + s)).ToArray();
        try
        {
            const int steps = 3;
            float[][] rows = layer.Rows(steps * count, 11);
            var together = new float[steps][][];
            Assert.Equal(steps, Served(GraphFusion.DeltaNetStep, () =>
            {
                for (int t = 0; t < steps; t++) together[t] = Step(layer, weights, sequences, rows[(t * count)..((t + 1) * count)], window: false, packed: t % 2 == 0);
            }));
            double worst = 0, state = 0;
            for (int s = 0; s < count; s++)
            {
                (float[] Window, float[] State) after = sequences[s].Read();
                sequences[s].Reset();
                for (int t = 0; t < steps; t++)
                    SameBits(Step(layer, weights, [sequences[s]], [rows[t * count + s]], window: false, packed: t % 2 != 0)[0], together[t][s],
                        $"sequence {s} of {count}, step {t}");
                (float[] Window, float[] State) alone = sequences[s].Read();
                SameBits(alone.State, after.State, $"the state of sequence {s} of {count}");
                SameBits(alone.Window, after.Window, $"the window of sequence {s} of {count}");
                if (s >= 5) continue;   // (the double-precision rows are slow)
                var exact = new Exact(layer, sequences[s].InitialWindow, sequences[s].InitialState);
                for (int t = 0; t < steps; t++) worst = Math.Max(worst, Error(together[t][s], exact.Row(rows[t * count + s])));
                state = Math.Max(state, Error(after.State, exact.State));
                Assert.Equal(0, Error(after.Window, exact.Window));
            }
            output.WriteLine($"{keyHeads} key and {valueHeads} value heads, {count} sequences: outputs within {worst:E2}, states within {state:E2}");
            Assert.True(worst <= 2e-6, $"outputs: {worst:E2}");
            Assert.True(state <= 1e-6, $"states: {state:E2}");
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }
    }

    /// <summary>A GPU whose threadgroups take fewer threads (an M1's or M2's limit falls with the registers a kernel takes) runs the
    /// step with fewer of them on each head, to the same bits; one that has room for none of the kernels leaves it to ggml's ops.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(16, 32, true, 512, 256, 128)]
    [InlineData(16, 48, false, 768, 384, 192)]
    [InlineData(2, 2, true, 256, 128)]
    public void FewerThreadsAThreadgroupGiveTheSameRows(int keyHeads, int valueHeads, bool sigmoid, params int[] room)
    {
        var layer = new Layer(keyHeads, valueHeads, sigmoid);
        using var weights = new Weights(layer);
        using Sequence a = new(layer, 7), b = new(layer, 8);
        float[][] rows = layer.Rows(4, 11);
        List<float[]> Run(int threads, long served)
        {
            List<float[]> all = [];
            foreach (Sequence s in new[] { a, b }) s.Reset();
            using (new MetalThreads(threads, "tsg_gdn_step"))
                Assert.Equal(served, Served(GraphFusion.DeltaNetStep, () =>
                {
                    for (int t = 0; t < 2; t++) all.AddRange(Step(layer, weights, [a, b], rows[(2 * t)..(2 * t + 2)], window: false, packed: t == 0));
                }));
            foreach (Sequence s in new[] { a, b })
            {
                (float[] window, float[] state) = s.Read();
                all.Add(window);
                all.Add(state);
            }
            return all;
        }
        List<float[]> own = Run(0, 2);
        foreach (int threads in room)
            foreach (int limit in new[] { threads, 2 * threads - 1 })
            {
                List<float[]> values = Run(limit, 2);
                for (int i = 0; i < own.Count; i++) SameBits(own[i], values[i], $"{limit} threads, values {i}");
            }
        Assert.All(Run(room[^1] - 1, 0)[..4], row => Assert.All(row, v => Assert.True(float.IsNaN(v))));
    }

    /// <summary>A prompt's rows, 17 at the least: every row's output is the recurrence's after the rows before it, and the state and the
    /// convolution window they leave are what the next prompt and the steps behind it go on from. Row by row, in single precision.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(16, 32, true, 17, 40)]
    [InlineData(16, 48, false, 17, 40)]
    [InlineData(2, 4, true, 100, 33)]
    [InlineData(1, 2, false, 1100, 17)]
    [InlineData(3, 6, true, 257, 64)]
    public void APromptsRowsAreTheRecurrencesRows(int keyHeads, int valueHeads, bool sigmoid, int first, int second)
        => PromptsAreTheRecurrence(keyHeads, valueHeads, sigmoid, first, second, blocks: false, null, 0, 1e-5);

    /// <summary>The same in blocks of 16 rows whose products run on the neural accelerators, in one pass and in several, the last block
    /// full or not: keys, queries and values are rounded to halves once.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNetBlocks)]
    [InlineData(16, 32, true, 17, 40)]
    [InlineData(16, 48, false, 17, 40)]
    [InlineData(2, 4, true, 100, 33)]
    [InlineData(1, 2, true, 1300, 17)]
    [InlineData(3, 6, false, 257, 64)]
    [InlineData(4, 12, true, 48, 770)]
    [InlineData(4, 12, false, 48, 770)]
    [InlineData(2, 2, true, 32, 95)]
    public void APromptsBlocksAreTheRecurrencesRows(int keyHeads, int valueHeads, bool sigmoid, int first, int second)
        => PromptsAreTheRecurrence(keyHeads, valueHeads, sigmoid, first, second, blocks: true, null, 2, 2e-3);

    /// <summary>Between products, as in a model, the projections and the outputs are halves that no pass converts: the rows of the two
    /// projections, their products, the blocks, the outputs and their product are all the nodes there are. A SiLU gate leaves the outputs
    /// without a bound, which the halves' scale needs: they are floats, and one pass more converts them.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNetBlocks)]
    [InlineData(2, 4, true, 100, 33)]
    [InlineData(1, 2, true, 1300, 17)]
    [InlineData(3, 6, true, 49, 64)]
    [InlineData(2, 6, false, 100, 33)]
    public void APromptsBlocksPassHalvesBetweenProducts(int keyHeads, int valueHeads, bool sigmoid, int first, int second)
    {
        using var products = new Identities();
        PromptsAreTheRecurrence(keyHeads, valueHeads, sigmoid, first, second, blocks: true, products, sigmoid ? 7 : 8, 2e-3);
    }

    private void PromptsAreTheRecurrence(int keyHeads, int valueHeads, bool sigmoid, int first, int second, bool blocks, Identities products, int nodes, double bound)
    {
        var layer = new Layer(keyHeads, valueHeads, sigmoid);
        using var weights = new Weights(layer);
        using var sequence = new Sequence(layer, 7);
        float[][] rows = layer.Rows(first + second + 2, 19);
        var y = new List<float[]>();
        long before = GgmlBasicOps.TsmGdnPromptCount(), nodesBefore = GgmlMetalStepKernels.Nodes;
        using (new MetalStepParts(blocks ? EveryPart : EveryPart & ~GgmlMetalStepKernels.DeltaNets))
            Assert.Equal(2, Served(GraphFusion.DeltaNetPrompt, () =>
            {
                y.AddRange(Prompt(layer, weights, sequence, rows[..first], products));
                y.AddRange(Prompt(layer, weights, sequence, rows[first..(first + second)], products));
            }));
        Assert.Equal((2, 2 * nodes), (GgmlBasicOps.TsmGdnPromptCount() - before, GgmlMetalStepKernels.Nodes - nodesBefore));
        for (int t = first + second; t < rows.Length; t++) y.Add(Step(layer, weights, [sequence], [rows[t]], window: false, packed: false)[0]);
        (float[] Window, float[] State) after = sequence.Read();
        var exact = new Exact(layer, sequence.InitialWindow, sequence.InitialState);
        double worst = 0;
        for (int t = 0; t < rows.Length; t++) worst = Math.Max(worst, Error(y[t], exact.Row(rows[t])));
        double state = Error(after.State, exact.State), window = Error(after.Window, exact.Window);
        output.WriteLine($"{keyHeads} key and {valueHeads} value heads, {first} and {second} rows: outputs within {worst:E2}, the state within {state:E2}, the window within {window:E2}");
        Assert.True(worst <= bound && state <= bound, $"outputs {worst:E2}, state {state:E2}");
        Assert.True(products == null ? window == 0 : window <= 1e-3, $"window {window:E2}");
    }

    /// <summary>A head that falls silent after loud values, its keys all alike, forgets them only by the recurrence, and its outputs are
    /// normed: what is left of an error is as large as they are. The blocks' is no larger than what projections off by their own
    /// products' rounding (4.5e-4 of a head's values) make of the exact recurrence.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNetBlocks)]
    public void AHeadFallenSilentKeepsItsRows()
    {
        var layer = new Layer(2, 4, sigmoid: true);
        using var weights = new Weights(layer);
        using var sequence = new Sequence(layer, 7);
        var random = new Random(23);
        float[][] rows = layer.Rows(300, 19);
        float[] keys = Normal(random, 2 * layer.K, 1);
        for (int t = 0; t < rows.Length; t++)
            for (int i = 0; i < layer.Channels; i++)
                rows[t][i] = i < 2 * layer.K ? keys[i] + 1e-3f * rows[t][i] : rows[t][i] * (t % 40 == 5 ? 46 : 1e-3f);
        float[][] off = rows.Select(row =>
        {
            var moved = (float[])row.Clone();
            for (int head = 0; head < layer.Channels; head += S)
            {
                float size = MathF.Sqrt(row.Skip(head).Take(S).Sum(v => v * v) / S);
                float[] noise = Normal(random, S, 4.5e-4 * size);
                for (int i = 0; i < S; i++) moved[head + i] += noise[i];
            }
            return moved;
        }).ToArray();
        float[][] y = Prompt(layer, weights, sequence, rows);
        Exact exact = new(layer, sequence.InitialWindow, sequence.InitialState), moving = new(layer, sequence.InitialWindow, sequence.InitialState);
        double worst = 0, allowed = 0;
        for (int t = 0; t < rows.Length; t++)
        {
            double[] row = exact.Row(rows[t]);
            worst = Math.Max(worst, Error(y[t], row));
            allowed = Math.Max(allowed, Error(moving.Row(off[t]).Select(v => (float)v).ToArray(), row));
        }
        double state = Error(sequence.Read().State, exact.State), allowedState = Error(moving.State.Select(v => (float)v).ToArray(), exact.State);
        output.WriteLine($"outputs within {worst:E2} (projections off: {allowed:E2}), the state within {state:E2} ({allowedState:E2})");
        Assert.True(worst <= allowed && state <= allowedState, $"outputs {worst:E2} against {allowed:E2}, state {state:E2} against {allowedState:E2}");
    }

    /// <summary>A verify window: every row's output is the recurrence's after the rows before it, with the same bits in a window of
    /// any size, and the state and the convolution window stay as they were. The commit of its first rows then leaves what as many
    /// steps of one row leave, bit for bit, in every layer.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(16, 32, true, true)]
    [InlineData(16, 48, false, false)]
    [InlineData(2, 8, false, true)]
    [InlineData(1, 1, true, false)]
    [InlineData(3, 6, true, true)]
    public void AWindowLeavesItsStateForTheCommit(int keyHeads, int valueHeads, bool sigmoid, bool packed)
    {
        var layer = new Layer(keyHeads, valueHeads, sigmoid);
        using var weights = new Weights(layer);
        using Sequence first = new(layer, 7), second = new(layer, 8);
        Sequence[] layers = [first, second];
        float[][] rows = layer.Rows(Room, 13);
        // What decode rows give: their outputs in double precision, and after each of them the bits of the state and the window.
        var exact = new Exact(layer, first.InitialWindow, first.InitialState);
        double[][] outputs = rows.Select(exact.Row).ToArray();
        var after = layers.Select(s =>
        {
            var reached = new List<(float[] Window, float[] State)>();
            foreach (float[] row in rows)
            {
                Step(layer, weights, [s], [row], window: false, packed);
                reached.Add(s.Read());
            }
            s.Reset();
            return reached;
        }).ToArray();
        double worst = 0;
        float[][] widest = null;
        long commits = 0, cuts = 0;
        foreach (int n in new[] { 16, 2, 3, 5, 8, 9, 13 })
        {
            float[][] window = null;
            Assert.Equal(1, Served(GraphFusion.DeltaNetStep, () => window = Step(layer, weights, [first], rows[..n], window: true, packed)));
            widest ??= window;
            for (int r = 0; r < n; r++)
            {
                SameBits(widest[r], window[r], $"row {r} of a window of {n}");
                worst = Math.Max(worst, Error(window[r], outputs[r]));
            }
            (float[] w, float[] m) = first.Read();
            SameBits(first.InitialState, m, $"the state after a window of {n}");
            SameBits(first.InitialWindow, w, $"the convolution window after a window of {n}");
            foreach (int kept in new[] { 1, 2, n - 1, n }.Distinct())
            {
                cuts++;
                foreach (Sequence s in layers) s.Reset();
                foreach (Sequence s in layers) Step(layer, weights, [s], rows[..n], window: true, packed);
                if (Commit(layer, layers, n, kept)) commits++;
                for (int l = 0; l < layers.Length; l++)
                {
                    (w, m) = layers[l].Read();
                    SameBits(after[l][kept - 1].State, m, $"layer {l}: the state after {kept} rows of a window of {n}");
                    SameBits(after[l][kept - 1].Window, w, $"layer {l}: the convolution window after {kept} rows of a window of {n}");
                }
                foreach (Sequence s in layers) s.Reset();
            }
        }
        output.WriteLine($"{keyHeads} key and {valueHeads} value heads: outputs within {worst:E2}, {commits} commits");
        Assert.True(worst <= 2e-6, $"outputs: {worst:E2}");
        Assert.Equal(cuts, commits);
    }

    /// <summary>Several sequences' verify windows as one node, each of its own rows: every row, state, convolution window and commit is
    /// that of the sequence's window alone, bit for bit, and one commit takes each window's kept rows, whatever they are.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(16, 32, true, new[] { 4, 4, 4 })]
    [InlineData(16, 48, false, new[] { 2, 9, 5, 16 })]
    [InlineData(2, 8, true, new[] { 16, 2 })]
    [InlineData(1, 1, false, new[] { 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 })]
    public void WindowsOfSeveralSequencesAreEachItsOwn(int keyHeads, int valueHeads, bool sigmoid, int[] counts)
    {
        var layer = new Layer(keyHeads, valueHeads, sigmoid);
        using var weights = new Weights(layer);
        Sequence[] sequences = counts.Select((_, s) => new Sequence(layer, 40 + s)).ToArray();
        try
        {
            int total = counts.Sum();
            int[] first = counts.Select((_, s) => counts[..s].Sum()).ToArray();
            for (int turn = 0; turn < 2; turn++)
            {
                float[][] rows = layer.Rows(total, 13 + turn);
                bool packed = turn == 0;
                var windows = sequences.Select((s, i) => (Of: s, Rows: counts[i], Kept: 1 + (i * 5 + turn * 3) % counts[i])).ToArray();
                var alone = windows.Select((w, i) =>
                {
                    float[][] outputs = Step(layer, weights, [w.Of], rows[first[i]..(first[i] + w.Rows)], window: true, packed);
                    Assert.True(Commit(layer, [w]));
                    var after = w.Of.Read();
                    w.Of.Reset();
                    return (Outputs: outputs, After: after);
                }).ToArray();
                float[][] together = null;
                Assert.Equal(1, Served(GraphFusion.DeltaNetStep, () => together = Step(layer, weights, sequences, rows, window: true, packed, counts: counts)));
                for (int s = 0; s < counts.Length; s++)
                {
                    for (int r = 0; r < counts[s]; r++) SameBits(alone[s].Outputs[r], together[first[s] + r], $"turn {turn}, sequence {s}, row {r}");
                    var (window, state) = sequences[s].Read();
                    SameBits(sequences[s].InitialState, state, $"turn {turn}: the state of sequence {s} after its window");
                    SameBits(sequences[s].InitialWindow, window, $"turn {turn}: the convolution window of sequence {s} after its window");
                }
                long before = Executor.DeltaNetCommits;
                Assert.True(Commit(layer, windows));
                Assert.Equal(before + 1, Executor.DeltaNetCommits);
                for (int s = 0; s < counts.Length; s++)
                {
                    var (window, state) = sequences[s].Read();
                    SameBits(alone[s].After.State, state, $"turn {turn}: the state of sequence {s} after {windows[s].Kept} of {counts[s]} rows");
                    SameBits(alone[s].After.Window, window, $"turn {turn}: the convolution window of sequence {s} after {windows[s].Kept} of {counts[s]} rows");
                    sequences[s].Reset();
                }
            }
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }
    }

    /// <summary>A commit that is not the kernels' to run writes nothing and says so: a state that no graph has put on the device, a
    /// window with no row kept or more than it had, another layer's shape, and every commit with the part switched off.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void ACommitThatIsNotTheKernelsWritesNothing()
    {
        var layer = new Layer(4, 8, true);
        using var weights = new Weights(layer);
        using Sequence ran = new(layer, 7), never = new(layer, 8);
        Step(layer, weights, [ran], layer.Rows(4, 3), window: true, packed: true);
        long before = Executor.DeltaNetCommits;
        Assert.False(Commit(layer, [(ran, 4, 2), (never, 4, 2)]));
        Assert.False(Commit(layer, [(ran, 4, 0)]));
        Assert.False(Commit(layer, [(ran, 4, 5)]));
        Assert.False(Commit(layer, [(ran, 17, 2)]));
        Assert.False(Commit(new Layer(16, 32, true), [(ran, 4, 2)]));
        Assert.False(Commit(new Layer(4, 8, true, taps: 3), [(ran, 4, 2)]));
        using (new MetalStepParts(EveryPart & ~GgmlMetalStepKernels.DeltaNets)) Assert.False(Commit(layer, [(ran, 4, 2)]));
        Assert.Equal(before, Executor.DeltaNetCommits);
        (float[] window, float[] state) = ran.Read();
        SameBits(ran.InitialState, state, "the state");
        SameBits(ran.InitialWindow, window, "the convolution window");
        Assert.True(Commit(layer, [(ran, 4, 2)]));
        Assert.Equal(before + 1, Executor.DeltaNetCommits);
    }

    /// <summary>A commit left queued on the device: the step after it starts without the host's wait and reads what the commit left, and
    /// the host's copy of the state is taken after it. The device is held up ahead of the commit here, so whoever does not wait for it
    /// reads the state from before.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void AQueuedCommitIsWhatTheNextStepAndTheHostRead()
    {
        const int held = 60;
        var layer = new Layer(16, 32, true);
        using var weights = new Weights(layer);
        using Sequence waited = new(layer, 7), queued = new(layer, 7);
        float[][] rows = layer.Rows(9, 13);
        Step(layer, weights, [waited], rows[..8], window: true, packed: true);
        Assert.True(Commit(layer, [waited], 8, 3));
        float[] next = Step(layer, weights, [waited], [rows[8]], window: false, packed: true)[0];
        Step(layer, weights, [waited], rows[..5], window: true, packed: true);
        Assert.True(Commit(layer, [waited], 5, 5));
        (float[] window, float[] state) = waited.Read();

        Step(layer, weights, [queued], rows[..8], window: true, packed: true);
        (long runs, long behind, long ahead) = GgmlBasicOps.QueuedRunCounters();
        GgmlBasicOps.DelayQueuedRunsForTests(held);
        try
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            Assert.True(Commit(layer, [queued], 8, 3, wait: false));
            SameBits(next, Step(layer, weights, [queued], [rows[8]], window: false, packed: true)[0], "the step behind the commit");
            Assert.True(clock.ElapsedMilliseconds >= held, $"the device was held up for {held} ms and the step behind it took {clock.ElapsedMilliseconds}");
            Assert.Equal((runs + 1, behind + 1, ahead), GgmlBasicOps.QueuedRunCounters());
            Step(layer, weights, [queued], rows[..5], window: true, packed: true);
            clock.Restart();
            Assert.True(Commit(layer, [queued], 5, 5, wait: false));
            foreach (float[] values in new[] { queued.Window, queued.Backing })
                Executor.SyncToHost(queued.Address(values), Floats * values.LongLength);
            Assert.True(clock.ElapsedMilliseconds >= held, $"the device was held up for {held} ms and the host had the state after {clock.ElapsedMilliseconds}");
            SameBits(state, queued.Backing[queued.StateOffset..], "the host's state after the commit");
            SameBits(window, queued.Window, "the host's convolution window after the commit");
            Assert.Equal((runs + 2, behind + 1, ahead), GgmlBasicOps.QueuedRunCounters());
        }
        finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
    }

    /// <summary>A graph that needs none of a queued commit's states goes ahead of it, as the draft of the next window does: it is answered
    /// while the device is still held up ahead of the commit, and whoever needs the states then waits for them. Where the graph behind a
    /// commit did need them the next commit is submitted at once.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void AGraphThatNeedsNothingOfAQueuedCommitGoesAheadOfIt()
    {
        const int held = 400;
        var layer = new Layer(16, 32, true);
        using var weights = new Weights(layer);
        using Sequence waited = new(layer, 7), queued = new(layer, 7), second = new(layer, 7), alone = new(layer, 8), apart = new(layer, 8);
        using var plans = new Kept();
        float[][] rows = layer.Rows(9, 13);
        Step(layer, weights, [alone], [rows[0]], window: false, packed: true);
        float[] own = Step(layer, weights, [alone], [rows[1]], window: false, packed: true)[0];
        Step(layer, weights, [waited], rows[..8], window: true, packed: true);
        Assert.True(Commit(layer, [waited], 8, 3));
        (_, float[] committed) = waited.Read();
        float[] next = Step(layer, weights, [waited], [rows[8]], window: false, packed: true)[0];

        // One window's commit, then the graph that is behind it: the same sequence's next step, or that of another one, whose states are
        // on the device already (they would be uploaded behind the commit).
        long Behind(bool needs, bool delayed, string what)
        {
            foreach (Sequence s in new[] { queued, apart }) s.Reset();
            Step(layer, weights, [apart], [rows[0]], window: false, packed: true);
            Step(layer, weights, [queued], rows[..8], window: true, packed: true);
            GgmlBasicOps.DelayQueuedRunsForTests(delayed ? held : 0);
            try
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                Assert.True(Commit(layer, [queued], 8, 3, wait: false));
                float[] result = Step(layer, weights, [needs ? queued : apart], [rows[needs ? 8 : 1]], window: false, packed: true, kept: plans)[0];
                long took = clock.ElapsedMilliseconds;
                SameBits(needs ? next : own, result, $"{what}: {(needs ? "the step behind the commit" : "another sequence's step")}");
                return took;
            }
            finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
        }

        Behind(needs: false, delayed: false, "warming up");
        GgmlBasicOps.HostReadBarrier();
        (long runs, long behind, long ahead) = GgmlBasicOps.QueuedRunCounters();
        long took = Behind(needs: false, delayed: true, "ahead");
        Assert.True(took < held, $"the device was held up for {held} ms ahead of the commit, and a step that needs nothing of it took {took}");
        Assert.Equal((runs + 1, behind, ahead + 1), GgmlBasicOps.QueuedRunCounters());
        var rest = System.Diagnostics.Stopwatch.StartNew();
        SameBits(next, Step(layer, weights, [queued], [rows[8]], window: false, packed: true)[0], "the step behind both");
        Assert.True(took + rest.ElapsedMilliseconds >= held, $"the device was held up for {held} ms and the step behind the commit was done after {took + rest.ElapsedMilliseconds}");
        Assert.Equal((runs + 1, behind + 1, ahead + 1), GgmlBasicOps.QueuedRunCounters());

        // Behind a commit whose states the next graph needed, the one after it goes to the device at once, whatever comes behind it.
        Assert.True(Behind(needs: true, delayed: true, "needed") >= held, "a step did not wait for the commit before it");
        Assert.Equal((runs + 2, behind + 2, ahead + 1), GgmlBasicOps.QueuedRunCounters());
        Assert.True(Behind(needs: false, delayed: true, "submitted at once") >= held, "a commit was held back behind one whose states the next graph needed");
        Assert.Equal((runs + 3, behind + 3, ahead + 1), GgmlBasicOps.QueuedRunCounters());
        Assert.True(Behind(needs: false, delayed: true, "ahead again") < held, "a commit was not held back");
        Assert.Equal((runs + 4, behind + 3, ahead + 2), GgmlBasicOps.QueuedRunCounters());

        // The host reads the state behind both; and of two commits the second ends after the first.
        Executor.SyncToHost(queued.Address(queued.Backing), Floats * queued.Backing.LongLength);
        SameBits(committed, queued.Backing[queued.StateOffset..], "the host's state behind the commit");
        foreach (Sequence s in new[] { queued, second }) s.Reset();
        Step(layer, weights, [queued, second], [.. rows[..4], .. rows[..4]], window: true, packed: true, counts: [4, 4]);
        waited.Reset();
        Step(layer, weights, [waited], rows[..4], window: true, packed: true);
        Assert.True(Commit(layer, [waited], 4, 2));
        GgmlBasicOps.DelayQueuedRunsForTests(20);
        try
        {
            Assert.True(Commit(layer, [queued], 4, 2, wait: false));
            Assert.True(Commit(layer, [second], 4, 2, wait: false));
            (float[] window, float[] state) = waited.Read();
            foreach ((Sequence s, string which) in new[] { (second, "second"), (queued, "first") })
            {
                (float[] w, float[] m) = s.Read();
                SameBits(window, w, $"the convolution window of the {which} of two commits");
                SameBits(state, m, $"the state of the {which} of two commits");
            }
        }
        finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
    }

    /// <summary>A commit left queued that the device did not run. What needs its states comes back although the commit's end, which was to
    /// start it, never came, and has failed: the step behind it, the host's wait, or the step behind a graph that went ahead of it. Whoever
    /// asks next may be another request, so the backend has failed, as behind a command buffer of ggml-metal's that did.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData("a step")]
    [InlineData("the host")]
    [InlineData("a step behind another")]
    public void WhatNeedsAQueuedCommitThatFailedFails(string who)
    {
        var layer = new Layer(4, 8, true);
        using var weights = new Weights(layer);
        using Sequence sequence = new(layer, 7), apart = new(layer, 8);
        using var plans = new Kept();
        float[][] rows = layer.Rows(5, 13);
        float[] Next() => Step(layer, weights, [sequence], [rows[4]], window: false, packed: true)[0];
        float[] Apart(int row) => Step(layer, weights, [apart], [rows[row]], window: false, packed: true, kept: plans)[0];
        void Window(bool wait)
        {
            foreach (Sequence s in new[] { sequence, apart }) s.Reset();
            Apart(0);
            Step(layer, weights, [sequence], rows[..4], window: true, packed: true);
            Assert.True(Commit(layer, [sequence], 4, 2, wait));
        }
        Window(wait: true);
        float[] expected = Next(), own = Apart(1);
        // Behind a commit that a graph needed nothing of, the next one is held back for such a graph to go ahead of it.
        Window(wait: false);
        SameBits(own, Apart(1), "a step beside the commit");
        SameBits(expected, Next(), "the step behind a commit that ran");
        TSGgml_TestFailQueuedRuns(1);
        try
        {
            Window(wait: false);
            if (who == "a step behind another")
            {
                long ahead = GgmlBasicOps.QueuedRunCounters().Ahead;
                SameBits(own, Apart(1), "the step that went ahead");
                Assert.Equal(ahead + 1, GgmlBasicOps.QueuedRunCounters().Ahead);
            }
            if (who == "the host") Executor.FinishQueuedWork();
            else Assert.ThrowsAny<Xunit.Sdk.XunitException>(Next);
            Assert.True(GgmlBasicOps.HasBackendFailure());
            Assert.Contains("left queued failed", GgmlBasicOps.BackendFailureText());
        }
        finally { TSGgml_TestFailQueuedRuns(0); }
        Assert.False(GgmlBasicOps.HasBackendFailure());
        Window(wait: false);
        SameBits(expected, Next(), "the step behind a commit, the failure forgotten");
    }

    /// <summary>A buffer that a queued commit reads or writes is given back once the commit has run: a command buffer keeps no reference
    /// to it, and one that lost a buffer fails.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void WhatAQueuedCommitUsesIsGivenBackBehindIt()
    {
        const int held = 30;
        var layer = new Layer(2, 4, true);
        using var weights = new Weights(layer);
        using Sequence sequence = new(layer, 7);
        float[][] rows = layer.Rows(6, 13);
        Step(layer, weights, [sequence], rows, window: true, packed: true);
        Assert.True(Commit(layer, [sequence], 6, 4));
        (float[] window, float[] state) = sequence.Read();
        foreach ((string what, float[] values) in new[]
            { ("the convolution window", sequence.Window), ("the state", sequence.Backing), ("the saved rows", sequence.Saved), ("the history", sequence.History) })
        {
            sequence.Reset();
            Step(layer, weights, [sequence], rows, window: true, packed: true);
            GgmlBasicOps.DelayQueuedRunsForTests(held);
            try
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                Assert.True(Commit(layer, [sequence], 6, 4, wait: false));
                IntPtr address = sequence.Address(values);
                if (ReferenceEquals(values, sequence.Window) || ReferenceEquals(values, sequence.Backing)) Executor.SyncToHost(address, Floats * values.LongLength);
                Executor.Invalidate(address);
                Assert.True(clock.ElapsedMilliseconds >= held, $"{what} was given back after {clock.ElapsedMilliseconds} ms, ahead of the commit that uses it");
            }
            finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
            (float[] w, float[] m) = sequence.Read();
            SameBits(window, w, $"the convolution window, {what} given back");
            SameBits(state, m, $"the state, {what} given back");
        }
    }

    /// <summary>A step whose rows are still being read when it starts (<see cref="HostTableRead"/>) takes them as they come. Where
    /// the read fails the step fails with the read's reason, and the next one runs.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public unsafe void AStepTakesRowsThatAreStillBeingRead()
    {
        var layer = new Layer(16, 32, true);
        using var weights = new Weights(layer);
        using Sequence own = new(layer, 7), late = new(layer, 7);
        float[][] rows = layer.Rows(8, 21);
        float[] table = rows.SelectMany(r => r).ToArray();
        int[] ids = [5, 0, 7, 7, 2];
        float[][] expected = Step(layer, weights, [own], ids.Select(i => rows[i]).ToArray(), window: true, packed: true);
        fixed (float* t = table)
        {
            IntPtr at = (IntPtr)t;
            HostTableRead Read(int[] which) => new(at, (long)Floats * layer.PackedRow, 0, layer.PackedRow, which);
            (long landed, long before) = GgmlBasicOps.LateInputCounters();
            for (int turn = 0; turn < 2; turn++)
            {
                using HostTableRead read = Read(ids), wrong = Read([5, 0, -7, 7, 2]);
                float[][] got = Step(layer, weights, [late], ids.Select(_ => new float[layer.PackedRow]).ToArray(), window: true, packed: true, read);
                for (int r = 0; r < ids.Length; r++) SameBits(expected[r], got[r], $"turn {turn}, row {r}");
                var failure = Assert.ThrowsAny<Xunit.Sdk.XunitException>(
                    () => Step(layer, weights, [late], ids.Select(_ => new float[layer.PackedRow]).ToArray(), window: true, packed: true, wrong));
                Assert.Contains("a negative row", failure.Message);
            }
            Assert.Equal((landed + 2, before), GgmlBasicOps.LateInputCounters());
        }
    }

    /// <summary>What the kernels are not written for runs as the region's ops: heads of another width, another convolution, a window
    /// wider than they take or than was saved for, more value heads a key head, and every layer with the part switched off.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void OtherLayersRunAsTheirOps()
    {
        long Taken(Layer layer, int rows, bool window)
        {
            using var weights = new Weights(layer);
            Sequence[] sequences = Enumerable.Range(0, window ? 1 : rows).Select(s => new Sequence(layer, s)).ToArray();
            try
            {
                return Served(GraphFusion.DeltaNetStep, () => Step(layer, weights, sequences, layer.Rows(rows, 3), window, packed: false));
            }
            finally
            {
                foreach (Sequence s in sequences) s.Dispose();
            }
        }
        Assert.Equal(1, Taken(new Layer(4, 8, true), 4, window: true));
        Assert.Equal(1, Taken(new Layer(4, 8, true), 4, window: false));
        foreach (bool window in new[] { false, true })
        {
            Assert.Equal(0, Taken(new Layer(4, 8, true, headWidth: 64), 4, window));
            Assert.Equal(0, Taken(new Layer(4, 8, true, taps: 3), 4, window));
            Assert.Equal(0, Taken(new Layer(1, 5, true), 4, window));
            using (new MetalStepParts(EveryPart & ~GgmlMetalStepKernels.DeltaNets))
                Assert.Equal(0, Taken(new Layer(4, 8, true), 4, window));
        }
        Assert.Equal(0, Taken(new Layer(1, 1, true), 65, window: false));
    }

    /// <summary>Verify windows of a model cut at any row, accepted whole and restored, and decode rows between them. As ggml's ops,
    /// windows that leave their state for the commit answer bit for bit as windows that keep a state after every row, and so do the
    /// regions that the kernels decline; the kernels answer as the ops to rounding (some forty times a layer's in these fixtures).</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData("dense")]
    [InlineData("dense-gqa")]
    [InlineData("qwen4exp")]
    public void AModelsWindowsAnswerAsItsOps(string family)
    {
        string path = WindowModel(family);
        var kernels = RunWindows(path, family, inPlace: true, regions: true);
        var ops = RunWindows(path, family, inPlace: true, regions: false);
        // (Without the part a prompt's delta-net layers run row by row too, which rounds otherwise than the blocks do.)
        const int without = EveryPart & ~GgmlMetalStepKernels.DeltaNets;
        var declined = RunWindows(path, family, inPlace: true, regions: true, without);
        var opsWithout = RunWindows(path, family, inPlace: true, regions: false, without);
        var snapshots = RunWindows(path, family, inPlace: false, regions: false);
        Assert.True(kernels.Steps > 0 && kernels.Commits > 0, $"served: {kernels.Steps} steps, {kernels.Commits} commits");
        Assert.Equal((0L, 0L), (ops.Steps, ops.Commits));
        Assert.Equal((0L, 0L), (declined.Steps, declined.Commits));
        Assert.Equal(0, snapshots.Steps);
        Assert.True(kernels.Room == 16 && snapshots.Room == 1, $"rows of room before a state: {kernels.Room}, {snapshots.Room}");
        double Worst(List<float[]> a, List<float[]> b) => a.Zip(b).Max(pair => Distance(pair.First, pair.Second));
        double worst = Worst(kernels.Logits, ops.Logits);
        output.WriteLine($"{family}: kernels against ops {worst:E2}; {kernels.Steps} steps and {kernels.Commits} commits served");
        for (int i = 0; i < ops.Logits.Count; i++)
        {
            SameBits(snapshots.Logits[i], ops.Logits[i], $"{family}, forward {i}, a window that leaves its state");
            SameBits(opsWithout.Logits[i], declined.Logits[i], $"{family}, forward {i}, declined regions");
        }
        Assert.True(worst <= 1e-4, $"{worst:E2}");
    }

    /// <summary>The verify windows of several requests in one step, each request keeping rows of its own number, and decode rows of
    /// all of them between: one region a layer and one commit for all, and every request's rows answer as the ops do.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData("dense")]
    [InlineData("dense-gqa")]
    [InlineData("qwen4exp")]
    public void SeveralRequestsWindowsAreOneRegionALayerAndOneCommit(string family)
    {
        string path = WindowModel(family);
        var kernels = RunRequests(path, family, regions: true);
        var ops = RunRequests(path, family, regions: false);
        const int without = EveryPart & ~GgmlMetalStepKernels.DeltaNets;
        var declined = RunRequests(path, family, regions: true, without);
        var opsWithout = RunRequests(path, family, regions: false, without);
        Assert.All(kernels.Regions, step => Assert.Equal((kernels.Layers, 1L), step));
        Assert.All(ops.Regions.Concat(declined.Regions), step => Assert.Equal((0L, 0L), step));
        // (From 17 rows on a dense product rounds its inputs to halves, and a packed projection's rows by the product they are part of:
        // it is one product with the region and four without. With the Metal 4 tensor API the wide steps of either are within 1.6e-3 of the
        // managed CPU's logits, without it within 6.6e-3, so as far from each other.)
        (double Few, double Many) Apart(List<float[]> a, List<float[]> b)
        {
            double[] each = a.Zip(b, Distance).ToArray();
            return (each[..kernels.Wide].Max(), each[kernels.Wide..].Max());
        }
        var (few, many) = Apart(kernels.Logits, ops.Logits);
        var (_, manyDeclined) = Apart(declined.Logits, opsWithout.Logits);
        output.WriteLine($"{family}: kernels against ops {few:E2}, from the first wide step on {many:E2} (declined {manyDeclined:E2}); {kernels.Regions.Count} steps of {kernels.Layers} regions");
        for (int i = 0; i < kernels.Wide; i++) SameBits(opsWithout.Logits[i], declined.Logits[i], $"{family}, output {i}, declined regions");
        double rounded = GgmlMetalStepKernels.Available ? 2e-3 : 1e-2;
        Assert.True(few <= 1e-4 && many <= rounded && manyDeclined <= rounded, $"{few:E2}, {many:E2}, {manyDeclined:E2}");
    }

    /// <summary>Three requests' windows and decode rows: every row's logits, the first of them of a step of more than 16 rows, the
    /// delta-net layers of the model, and the regions that each window step and its commit had served.</summary>
    private static (List<float[]> Logits, int Wide, long Layers, List<(long Regions, long Commits)> Regions) RunRequests(string path, string family,
        bool regions, int parts = EveryPart)
    {
        using var _ = new MetalStepParts(parts);
        using Qwen35RuntimeModel model = family == "qwen4exp" ? new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal) : new Qwen35RuntimeModel(path, BackendType.GgmlMetal, 1, null, 1);
        model.DeltaNetStepRegionsDisabledForTests = !regions;
        model.CommitRegionDisabledForTests = !regions;
        var unified = (IUnifiedBatchModel)model;
        var batched = (IBatchedSpeculativeTarget)model;
        int vocab = model.Config.VocabSize;
        string[] ids = ["a", "b", "c"];
        int[] length = [20, 13, 27];
        var trace = new List<float[]>();
        var served = new List<(long, long)>();
        int wide = 0;
        var last = new float[1][];
        for (int r = 0; r < ids.Length; r++)
        {
            Assert.Equal(0, unified.EnsureSequenceSlot(ids[r], 256));
            Assert.True(unified.TryForwardUnified([ids[r]], [Enumerable.Range(0, length[r]).Select(i => 40 + (i * (r + 3)) % 90).ToArray()], [0], last));
            trace.Add((float[])last[0].Clone());
        }
        foreach ((int rows, int[] kept) in new[] { (3, new[] { 1, 3, 2 }), (2, [2, 1, 1]), (5, [4, 5, 1]), (4, [1, 2, 4]), (8, [5, 8, 1]), (16, [16, 2, 9]), (4, [4, 2, 3]) })
        {
            if (wide == 0 && ids.Length * rows > 16) wide = trace.Count;
            long steps = Executor.RegionsServed(GraphFusion.DeltaNetStep), commits = Executor.DeltaNetCommits;
            var logits = new float[ids.Length * rows * vocab];
            int[] tokens = Enumerable.Range(0, ids.Length * rows).Select(i => 60 + (trace.Count * 5 + i * 7) % 80).ToArray();
            Assert.True(batched.TryBatchedSpecVerifyLogits(ids, (int[])length.Clone(), rows, tokens, logits, null));
            batched.CommitBatchedSpecVerify(ids, (int[])length.Clone(), kept);
            served.Add((Executor.RegionsServed(GraphFusion.DeltaNetStep) - steps, Executor.DeltaNetCommits - commits));
            for (int i = 0; i < ids.Length * rows; i++) trace.Add(logits.AsSpan(i * vocab, vocab).ToArray());
            for (int r = 0; r < ids.Length; r++) length[r] += kept[r];
            var next = new float[ids.Length][];
            Assert.True(unified.TryForwardUnified(ids, Enumerable.Range(0, ids.Length).Select(r => new[] { 90 + trace.Count % 20 + r }).ToArray(), (int[])length.Clone(), next));
            for (int r = 0; r < ids.Length; r++, length[r - 1]++) trace.Add((float[])next[r].Clone());
        }
        long layers = model.SlotStatesForTests("a").SelectMany(l => l ?? []).OfType<Qwen35RuntimeModel.DeviceGdnState>().Count();
        return (trace, wide, layers, served);
    }

    private string WindowModel(string family)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string path = Path.Combine(_dir, family + ".gguf");
        _ = family switch
        {
            "dense" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(path),
            "dense-gqa" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true, SsmVHeads = 6 }.Write(path),
            _ => Qwen4ExpSyntheticModelBuilder.Write(path),
        };
        return path;
    }

    /// <summary>The script of verify windows, commits, a restore and decode rows that the model-level tests run.</summary>
    private static (List<float[]> Logits, long Steps, long Commits, int Room) RunWindows(string path, string family, bool inPlace, bool regions,
        int parts = EveryPart, bool queued = true, bool advance = true, bool? rowsFirst = null)
    {
        using var _ = new MetalStepParts(parts);
        Qwen35RuntimeModel.WindowStatesInPlaceOffForTests = !inPlace;
        Qwen35RuntimeModel created;
        try
        {
            created = family == "qwen4exp" ? new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal) : new Qwen35RuntimeModel(path, BackendType.GgmlMetal, 1, null, 1);
        }
        finally { Qwen35RuntimeModel.WindowStatesInPlaceOffForTests = false; }
        using var model = created;
        model.DeltaNetStepRegionsDisabledForTests = !regions;
        model.CommitRegionDisabledForTests = !regions;
        model.QueuedCommitsDisabledForTests = !queued;
        model.DecodeAdvanceDisabled = !advance;
        if (model is Qwen4ExpRuntimeModel hashed) hashed.PleRowsFirstForTests = rowsFirst ?? !advance;
        long steps = Executor.RegionsServed(GraphFusion.DeltaNetStep), commits = Executor.DeltaNetCommits;
        var target = (ISpeculativeTarget)model;
        int vocab = model.Config.VocabSize;
        var trace = new List<float[]>();
        void Forward(int[] tokens, bool every)
        {
            var logits = new float[(every ? tokens.Length : 1) * vocab];
            target.SpecForward(tokens, null, logits, every);
            trace.Add(logits);
        }
        Forward(Enumerable.Range(0, 20).Select(i => 40 + i % 7).ToArray(), every: false);
        // The rows of each window, and how many of them are kept past its first (-1: restored to the state before it).
        foreach ((int rows, int accepted) in new[] { (4, 3), (4, 0), (2, 1), (8, 5), (4, -1), (5, 1), (3, 2), (16, 11), (16, 15), (9, 2), (12, 0) })
        {
            Forward(Enumerable.Range(0, rows).Select(i => 60 + (trace.Count * 5 + i) % 30).ToArray(), every: true);
            if (accepted < 0) target.SpecRestoreRecurrentState();
            else target.SpecOnVerifyAccepted(accepted, rows);
            if (trace.Count % 3 == 0) Forward([50 + trace.Count], every: false);
        }
        for (int d = 0; d < 3; d++) Forward([90 + d], every: false);
        return (trace, Executor.RegionsServed(GraphFusion.DeltaNetStep) - steps, Executor.DeltaNetCommits - commits, model.WindowStateRowsForTests);
    }

    /// <summary>A model whose commits stay queued, over the same script, while the device is held up ahead of each: the bits of a
    /// model that waits for every commit, in the logits of every window, decode row and restore after them. Qwen4's rows of its
    /// n-gram table come in while the first layer runs: the bits of steps that read them first.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData("dense")]
    [InlineData("qwen4exp")]
    public void AModelRunsOnBehindItsCommits(string family)
    {
        string path = WindowModel(family);
        (long runs, long behind, _) = GgmlBasicOps.QueuedRunCounters();
        (long landed, long waited) = GgmlBasicOps.LateInputCounters();
        var reference = RunWindows(path, family, inPlace: true, regions: true, queued: false, advance: false);
        // (Its graphs still run behind the zeros of the states they are the first to write: UnwrittenStateTests.)
        Assert.Equal((runs, (landed, waited)), (GgmlBasicOps.QueuedRunCounters().Queued, GgmlBasicOps.LateInputCounters()));
        behind = GgmlBasicOps.QueuedRunCounters().Behind;
        GgmlBasicOps.LateInputNodesAhead();
        GgmlBasicOps.DelayQueuedRunsForTests(5);
        (List<float[]> Logits, long Steps, long Commits, int Room) model;
        try { model = RunWindows(path, family, inPlace: true, regions: true); }
        finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
        var after = GgmlBasicOps.QueuedRunCounters();
        (long Landed, long Waited) reads = GgmlBasicOps.LateInputCounters();
        output.WriteLine($"{family}: {after.Queued - runs} commits left queued, {after.Behind - behind} graphs started behind one, {reads.Landed - landed} reads landed in their graph");
        for (int i = 0; i < reference.Logits.Count; i++) SameBits(reference.Logits[i], model.Logits[i], $"{family}, forward {i}");
        Assert.Equal(model.Commits, after.Queued - runs);
        Assert.True(model.Commits > 0 && after.Behind > behind, $"{model.Commits} commits, {after.Behind - behind} graphs behind one");
        Assert.Equal(waited, reads.Waited);
        if (family != "qwen4exp") return;
        Assert.True(reads.Landed > landed, "no step's rows landed while it ran");
        // The whole first layer goes ahead of the rows, its experts too (58 nodes; 40 with the graph in ggml's own order).
        int ahead = GgmlBasicOps.LateInputNodesAhead();
        output.WriteLine($"at least {ahead} nodes ahead of a step's rows");
        Assert.InRange(ahead, 50, 1000);
    }

    /// <summary>A model's drafts go ahead of the commits before them, for one request and for several: the drafts, the logits and the
    /// states of a model that waits for every commit, with the device held up ahead of each.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(1)]
    [InlineData(3)]
    public void DraftsGoAheadOfTheCommitsBeforeThem(int requests)
    {
        string target = WindowModel("dense");
        string draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, hidden: Qwen35DenseSyntheticModelBuilder.Hidden, layers: 2,
            slidingWindow: 200, dflash2: true, headDim: 128);
        long ahead = GgmlBasicOps.QueuedRunCounters().Ahead;
        var reference = Run(queued: false);
        Assert.Equal(ahead, GgmlBasicOps.QueuedRunCounters().Ahead);
        GgmlBasicOps.DelayQueuedRunsForTests(5);
        List<float[]> values;
        try { values = Run(queued: true); }
        finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
        ahead = GgmlBasicOps.QueuedRunCounters().Ahead - ahead;
        output.WriteLine($"{requests} requests: {ahead} drafts went ahead of a commit");
        for (int i = 0; i < reference.Count; i++) SameBits(reference[i], values[i], $"values {i} of {reference.Count}");
        // Ten windows: the first draft has no commit before it, nor has the one behind the plain step, which needed the commit before
        // it, so that the next one is not held back.
        Assert.InRange(ahead, 6, 7);

        List<float[]> Run(bool queued)
        {
            using var model = new Qwen35RuntimeModel(target, BackendType.GgmlMetal, 1, null, 1, draft) { GraphBlockDraftOnMetalForTests = true, QueuedCommitsDisabledForTests = !queued };
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            List<float[]> all = [];
            string[] ids = new[] { "a", "b", "c" }[..requests];
            int[] length = new[] { 20, 13, 57 }[..requests];
            foreach (string id in ids) Assert.Equal(0, unified.EnsureSequenceSlot(id, 512));
            Assert.True(unified.TryForwardUnified(ids, length.Select((n, r) => Enumerable.Range(0, n).Select(i => 40 + (i * (r + 3)) % 90).ToArray()).ToArray(), new int[requests],
                new float[requests][]));
            int features = ((ISpeculativeModel)model).SpecFeatureSize, step = 0;
            foreach ((int width, int[] kept) in new[] { (3, new[] { 1, 3, 2 }), (5, [4, 5, 1]), (5, [5, 5, 5]), (2, [2, 1, 2]), (5, [3, 5, 1]), (5, [1, 2, 4]), (5, [5, 3, 5]), (3, [2, 1, 1]),
                         (5, [4, 4, 5]), (5, [5, 5, 4]) })
            {
                int Token(int i) => 60 + (step * 5 + i * 7) % 80;
                int[][] proposals = ids.Select(_ => new int[batched.BatchDraftBlockWidth]).ToArray();
                float[][] confidences = ids.Select(_ => new float[batched.BatchDraftBlockWidth]).ToArray();
                Assert.True(batched.TryDraftBatch(ids, ids.Select((_, r) => Token(r * width)).ToArray(), ids.Select(_ => new float[features]).ToArray(), (int[])length.Clone(), proposals, confidences),
                    model.BatchedBlockDraftDeclineReason);
                int[] tokens = Enumerable.Range(0, requests * width).Select(Token).ToArray();
                for (int r = 0; r < requests; r++) { all.Add(Array.ConvertAll(proposals[r], id => (float)id)); all.Add(confidences[r]); }
                var logits = new float[tokens.Length * model.Config.VocabSize];
                Assert.True(batched.TryBatchedSpecVerifyLogits(ids, (int[])length.Clone(), width, tokens, logits, null));
                batched.CommitBatchedSpecVerify(ids, (int[])length.Clone(), kept[..requests]);
                all.Add(logits);
                for (int r = 0; r < requests; r++) length[r] += kept[r];
                if (++step != 6) continue;
                var next = new float[requests][];   // a plain step needs the states at once
                Assert.True(unified.TryForwardUnified(ids, ids.Select((_, r) => new[] { 90 + r }).ToArray(), (int[])length.Clone(), next));
                for (int r = 0; r < requests; r++, length[r - 1]++) all.Add((float[])next[r].Clone());
            }
            unified.FinishQueuedWork();   // as the engine's loop does where no step follows
            Assert.Equal(0, TSGgml_HostReadBarrier());
            return all;
        }
    }

    /// <summary>Steps that cannot advance the one before them (a window of another width, a decode row after a window) start before
    /// their rows of the n-gram table are there too, whether their plan is kept or made for them: the bits of steps that read
    /// their rows first.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void EveryStepTakesItsRowsWhileItRuns()
    {
        string path = WindowModel("qwen4exp");
        long landed = GgmlBasicOps.LateInputCounters().Landed;
        var reference = RunWindows(path, "qwen4exp", inPlace: true, regions: true, advance: false);
        Assert.Equal(landed, GgmlBasicOps.LateInputCounters().Landed);
        long waited = GgmlBasicOps.LateInputCounters().Waited;
        var late = RunWindows(path, "qwen4exp", inPlace: true, regions: true, advance: false, rowsFirst: false);
        (long Landed, long Waited) reads = GgmlBasicOps.LateInputCounters();
        for (int i = 0; i < reference.Logits.Count; i++) SameBits(reference.Logits[i], late.Logits[i], $"forward {i}");
        // Every forward of the script is one graph, and none waited for its rows before it started.
        Assert.Equal((reference.Logits.Count, waited), ((int)(reads.Landed - landed), reads.Waited));
    }

    private static double Distance(float[] a, float[] b)
    {
        double difference = 0, norm = 0;
        for (int i = 0; i < a.Length; i++)
        {
            difference += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
            norm += (double)b[i] * b[i];
        }
        return double.IsFinite(difference) ? Math.Sqrt(difference / norm) : double.PositiveInfinity;
    }
}
