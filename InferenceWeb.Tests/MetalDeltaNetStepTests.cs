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
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's gated delta-net step (GraphFusion.DeltaNetStep and DeltaNetCommit, tsg_metal_gdn_step.h): a layer's mixer over one row
/// of each of several sequences, or over a verify window that leaves its state as it was for the commit to step. The values are the
/// recurrence's in double precision to a few parts in ten million, a row's bits are its own whatever step it is in, and a commit
/// leaves the bits that decode rows leave.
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

    private sealed class Parts : IDisposable
    {
        private readonly int _before = GgmlMetalStepKernels.Parts;
        public Parts(int mask) => GgmlMetalStepKernels.Parts = mask;
        public void Dispose() => GgmlMetalStepKernels.Parts = _before;
    }

    private bool KernelsRun()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        if (GgmlMetalStepKernels.DeltaNetsAvailable) return true;
        output.WriteLine("NOT RUN: this GPU does not take the delta-net step kernels");
        return false;
    }

    private static GgmlGraphExecutor Executor => GgmlGraphExecutor.For(GgmlBackendType.Metal);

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

    /// <summary>Runs one step of the layer, a row of each of the sequences or a verify window of the only one, and returns its rows'
    /// outputs. The region's own ops stand in for a mixer: a step that ran them returns NaN.</summary>
    private static float[][] Step(Layer layer, Weights weights, Sequence[] sequences, float[][] rows, bool window, bool packed, HostTableRead late = null)
    {
        int n = rows.Length;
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
        foreach (Sequence s in sequences)
        {
            operands.Add(s.WindowLeaf(g));
            operands.Add(s.StateView(g));
            if (!window) continue;
            operands.Add(s.SavedLeaf(g));
            operands.Add(g.Op(GraphOp.View, [s.HistoryLeaf(g)],
                [2, layer.Taps - 1 + n, layer.Channels, 1, 1, (long)Floats * (layer.Taps - 1 + n), 0, 0, 0]));
        }
        long w = layer.HeadWidth;
        g.BeginFused(GraphFusion.DeltaNetStep, operands.ToArray(),
            [w, layer.KeyHeads, w, layer.ValueHeads, layer.Sigmoid ? 1 : 0, layer.Taps, window ? 1 : 0, window ? Room : 0], [Eps]);
        int none = g.Op(GraphOp.Cont, blocks[1]);
        none = g.Op(GraphOp.Scale, [none], [], [float.NaN]);
        int result = g.Op(GraphOp.Reshape, [none], [w, layer.ValueHeads, n]);
        g.EndFused([result]);
        g.Output(g.Op(GraphOp.Reshape, [result], [layer.V, n]), (long)layer.V * n);
        using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
        GCHandle[] pins = inputs.Select(i => GCHandle.Alloc(i.Values, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(inputs.Select(i => i.Node).ToArray(), pins.Select(p => p.AddrOfPinnedObject()).ToArray(),
                inputs.Select(i => (long)Floats * i.Values.Length).ToArray(), late == null ? [] : [late]), plan.LastError);
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
        return Enumerable.Range(0, n).Select(r => plan.Outputs[0][(r * layer.V)..((r + 1) * layer.V)]).ToArray();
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

    /// <summary>Runs a prompt's rows through the layer as one region (GraphFusion.DeltaNetPrompt), whose own ops return NaN. With
    /// <paramref name="products"/> its projections are products and its outputs a product's rows, as in a model.</summary>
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
        int[] mixed = [Projected(0), Projected(1), blocks[2], blocks[3]];
        g.BeginFused(GraphFusion.DeltaNetPrompt, [.. mixed, .. weights.Leaves(g), sequence.WindowLeaf(g), sequence.StateView(g)],
            [w, layer.KeyHeads, w, layer.ValueHeads, layer.Sigmoid ? 1 : 0, layer.Taps], [Eps]);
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

    /// <summary>Takes the first rows of each layer's last window into its state and convolution window.</summary>
    private static void Commit(Layer layer, Sequence[] layers, int rows, int kept)
    {
        using IGraphPlan plan = CommitPlan(layer, layers, rows, kept);
        Assert.True(plan.Run([], [], []), plan.LastError);
    }

    private static IGraphPlan CommitPlan(Layer layer, Sequence[] layers, int rows, int kept)
    {
        var g = new GraphProgramBuilder(record: true);
        var operands = new List<int>();
        var ip = new List<long> { layer.HeadWidth, layer.ValueHeads, layer.KeyHeads, Room, layer.Taps - 1, layer.Channels, layer.Taps - 1 + rows, kept };
        foreach (Sequence s in layers)
        {
            int backing = s.BackingLeaf(g);
            operands.AddRange([backing, backing, s.SavedLeaf(g), s.HistoryLeaf(g), s.WindowLeaf(g)]);
            ip.AddRange([kept, s.StateOffset, s.StateOffset - (long)kept * layer.V]);
        }
        g.BeginFused(GraphFusion.DeltaNetCommit, operands.ToArray(), ip.ToArray());
        int last = g.Op(GraphOp.Cpy, g.Op(GraphOp.Scale, [operands[^1]], [], [float.NaN]), operands[^1]);
        g.Effect(last);
        g.EndFused([last]);
        return Executor.Compile(g.ToProgram(replayable: true, reorder: false));
    }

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
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(16, 32, true, 1)]
    [InlineData(16, 32, true, 6)]
    [InlineData(16, 48, false, 3)]
    [InlineData(2, 8, true, 5)]
    [InlineData(2, 2, false, 64)]
    [InlineData(1, 1, false, 2)]
    [InlineData(3, 6, true, 17)]
    public void ARowOfEverySequenceIsTheRecurrencesRow(int keyHeads, int valueHeads, bool sigmoid, int count)
    {
        if (!KernelsRun()) return;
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

    /// <summary>A prompt's rows, 17 at the least: every row's output is the recurrence's after the rows before it, and the state and the
    /// convolution window they leave are what the next prompt and the steps behind it go on from. Row by row, in single precision.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(16, 32, 17, 40)]
    [InlineData(2, 4, 100, 33)]
    [InlineData(1, 2, 1100, 17)]
    [InlineData(3, 6, 257, 64)]
    public void APromptsRowsAreTheRecurrencesRows(int keyHeads, int valueHeads, int first, int second)
        => PromptsAreTheRecurrence(keyHeads, valueHeads, first, second, blocks: false, null, 0, 1e-5);

    /// <summary>The same in blocks of 16 rows whose products run on the neural accelerators, in one pass and in several, the last block
    /// full or not: keys, queries and values are rounded to halves once.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(16, 32, 17, 40)]
    [InlineData(2, 4, 100, 33)]
    [InlineData(1, 2, 1300, 17)]
    [InlineData(3, 6, 257, 64)]
    [InlineData(4, 12, 48, 770)]
    [InlineData(2, 2, 32, 95)]
    public void APromptsBlocksAreTheRecurrencesRows(int keyHeads, int valueHeads, int first, int second)
        => PromptsAreTheRecurrence(keyHeads, valueHeads, first, second, blocks: true, null, 2, 2e-3);

    /// <summary>Between products, as in a model, the projections and the outputs are halves that no pass converts: the rows of the two
    /// projections, their products, the blocks, the outputs and their product are all the nodes there are.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(2, 4, 100, 33)]
    [InlineData(1, 2, 1300, 17)]
    [InlineData(3, 6, 49, 64)]
    public void APromptsBlocksPassHalvesBetweenProducts(int keyHeads, int valueHeads, int first, int second)
    {
        using var products = new Identities();
        PromptsAreTheRecurrence(keyHeads, valueHeads, first, second, blocks: true, products, 7, 2e-3);
    }

    private bool BlocksRun()
    {
        if (!KernelsRun()) return false;
        if (GgmlMetalStepKernels.PromptBlocksAvailable) return true;
        output.WriteLine("NOT RUN: this GPU does not take the delta-net kernels in blocks");
        return false;
    }

    private void PromptsAreTheRecurrence(int keyHeads, int valueHeads, int first, int second, bool blocks, Identities products, int nodes, double bound)
    {
        if (blocks ? !BlocksRun() : !KernelsRun()) return;
        var layer = new Layer(keyHeads, valueHeads, sigmoid: true);
        using var weights = new Weights(layer);
        using var sequence = new Sequence(layer, 7);
        float[][] rows = layer.Rows(first + second + 2, 19);
        var y = new List<float[]>();
        long before = GgmlBasicOps.TsmGdnPromptCount(), nodesBefore = GgmlMetalStepKernels.Nodes;
        using (new Parts(blocks ? EveryPart : EveryPart & ~GgmlMetalStepKernels.DeltaNets))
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
    [GgmlFact(BackendType.GgmlMetal)]
    public void AHeadFallenSilentKeepsItsRows()
    {
        if (!BlocksRun()) return;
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
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(16, 32, true, true)]
    [InlineData(16, 48, false, false)]
    [InlineData(2, 8, false, true)]
    [InlineData(1, 1, true, false)]
    [InlineData(3, 6, true, true)]
    public void AWindowLeavesItsStateForTheCommit(int keyHeads, int valueHeads, bool sigmoid, bool packed)
    {
        if (!KernelsRun()) return;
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
                commits += Served(GraphFusion.DeltaNetCommit, () => Commit(layer, layers, n, kept));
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

    /// <summary>A commit left queued on the device (<see cref="IGraphPlan.RunQueued"/>): the step after it starts without the host's
    /// wait and reads what the commit left, and the host's copy of the state is taken after it. The device is held up ahead of the
    /// commit here, so whoever does not wait for it reads the state from before.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void AQueuedCommitIsWhatTheNextStepAndTheHostRead()
    {
        if (!KernelsRun()) return;
        const int held = 60;
        var layer = new Layer(16, 32, true);
        using var weights = new Weights(layer);
        using Sequence waited = new(layer, 7), queued = new(layer, 7);
        float[][] rows = layer.Rows(9, 13);
        Step(layer, weights, [waited], rows[..8], window: true, packed: true);
        Commit(layer, [waited], 8, 3);
        float[] next = Step(layer, weights, [waited], [rows[8]], window: false, packed: true)[0];
        Step(layer, weights, [waited], rows[..5], window: true, packed: true);
        Commit(layer, [waited], 5, 5);
        (float[] window, float[] state) = waited.Read();

        Step(layer, weights, [queued], rows[..8], window: true, packed: true);
        using IGraphPlan first = CommitPlan(layer, [queued], 8, 3), second = CommitPlan(layer, [queued], 5, 5);
        (long runs, long behind) = GgmlBasicOps.QueuedRunCounters();
        GgmlBasicOps.DelayQueuedRunsForTests(held);
        try
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            Assert.True(first.RunQueued(), first.LastError);
            SameBits(next, Step(layer, weights, [queued], [rows[8]], window: false, packed: true)[0], "the step behind the commit");
            Assert.True(clock.ElapsedMilliseconds >= held, $"the device was held up for {held} ms and the step behind it took {clock.ElapsedMilliseconds}");
            Assert.Equal((runs + 1, behind + 1), GgmlBasicOps.QueuedRunCounters());
            Step(layer, weights, [queued], rows[..5], window: true, packed: true);
            clock.Restart();
            Assert.True(second.RunQueued(), second.LastError);
            foreach (float[] values in new[] { queued.Window, queued.Backing })
                Executor.SyncToHost(queued.Address(values), Floats * values.LongLength);
            Assert.True(clock.ElapsedMilliseconds >= held, $"the device was held up for {held} ms and the host had the state after {clock.ElapsedMilliseconds}");
            SameBits(state, queued.Backing[queued.StateOffset..], "the host's state after the commit");
            SameBits(window, queued.Window, "the host's convolution window after the commit");
            Assert.Equal((runs + 2, behind + 1), GgmlBasicOps.QueuedRunCounters());
        }
        finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
    }

    /// <summary>A step whose rows are still being read when it starts (<see cref="HostTableRead"/>) takes them as they come. Where
    /// the read fails the step fails with the read's reason, and the next one runs.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public unsafe void AStepTakesRowsThatAreStillBeingRead()
    {
        if (!KernelsRun()) return;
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
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherLayersRunAsTheirOps()
    {
        if (!KernelsRun()) return;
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
            using (new Parts(EveryPart & ~GgmlMetalStepKernels.DeltaNets))
                Assert.Equal(0, Taken(new Layer(4, 8, true), 4, window));
        }
        Assert.Equal(0, Taken(new Layer(1, 1, true), 65, window: false));
    }

    /// <summary>Verify windows of a model cut at any row, accepted whole and restored, and decode rows between them. As ggml's ops,
    /// windows that leave their state for the commit answer bit for bit as windows that keep a state after every row, and so do the
    /// regions that the kernels decline; the kernels answer as the ops to rounding (some forty times a layer's in these fixtures).</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("dense")]
    [InlineData("dense-gqa")]
    [InlineData("qwen4exp")]
    public void AModelsWindowsAnswerAsItsOps(string family)
    {
        if (!KernelsRun()) return;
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
        int parts = EveryPart, bool queued = true, bool advance = true)
    {
        using var _ = new Parts(parts);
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
        if (model is Qwen4ExpRuntimeModel hashed) hashed.PleRowsFirstForTests = !advance;
        long steps = Executor.RegionsServed(GraphFusion.DeltaNetStep), commits = Executor.RegionsServed(GraphFusion.DeltaNetCommit);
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
        return (trace, Executor.RegionsServed(GraphFusion.DeltaNetStep) - steps, Executor.RegionsServed(GraphFusion.DeltaNetCommit) - commits,
            model.WindowStateRowsForTests);
    }

    /// <summary>A model whose commits stay queued, over the same script, while the device is held up ahead of each: the bits of a
    /// model that waits for every commit, in the logits of every window, decode row and restore after them. Qwen4's rows of its
    /// n-gram table come in while the first layer runs: the bits of steps that read them first.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("dense")]
    [InlineData("qwen4exp")]
    public void AModelRunsOnBehindItsCommits(string family)
    {
        if (!KernelsRun()) return;
        string path = WindowModel(family);
        (long runs, long behind) = GgmlBasicOps.QueuedRunCounters();
        (long landed, long waited) = GgmlBasicOps.LateInputCounters();
        var reference = RunWindows(path, family, inPlace: true, regions: true, queued: false, advance: false);
        // (Its graphs still run behind the zeros of the states they are the first to write: UnwrittenStateTests.)
        Assert.Equal((runs, (landed, waited)), (GgmlBasicOps.QueuedRunCounters().Queued, GgmlBasicOps.LateInputCounters()));
        behind = GgmlBasicOps.QueuedRunCounters().Behind;
        GgmlBasicOps.DelayQueuedRunsForTests(5);
        (List<float[]> Logits, long Steps, long Commits, int Room) model;
        try { model = RunWindows(path, family, inPlace: true, regions: true); }
        finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
        (long Queued, long Behind) after = GgmlBasicOps.QueuedRunCounters();
        (long Landed, long Waited) reads = GgmlBasicOps.LateInputCounters();
        output.WriteLine($"{family}: {after.Queued - runs} commits left queued, {after.Behind - behind} graphs started behind one, {reads.Landed - landed} reads landed in their graph");
        for (int i = 0; i < reference.Logits.Count; i++) SameBits(reference.Logits[i], model.Logits[i], $"{family}, forward {i}");
        Assert.Equal(model.Commits, after.Queued - runs);
        Assert.True(model.Commits > 0 && after.Behind > behind, $"{model.Commits} commits, {after.Behind - behind} graphs behind one");
        Assert.True(family != "qwen4exp" || reads.Landed > landed, "no step's rows landed while it ran");
        Assert.Equal(waited, reads.Waited);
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
