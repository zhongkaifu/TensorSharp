// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The gated delta product of ggml_metal and ggml_cuda (GraphFusion.DeltaProduct and DeltaProductCommit, tsg_delta_product.h): a recurrent layer of
/// Mistral 5's over a step's rows, a prompt, one row or a verify window of each sequence, where a window leaves the memory as it was for the commit
/// to move on. Decode rows and windows give the rule's values in double precision to a few parts in ten million, whatever else is in the step, and
/// windows committed leave the state that decode rows leave. So does a prompt on ggml_cuda; ggml_metal's kernel keeps a prompt's keys and values as
/// halves and gives them to a few parts in ten thousand.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class DeltaProductKernelTests(ITestOutputHelper output)
{
    private const int K = 128, V = 64, U = 3, Taps = 4, Room = 16, Floats = sizeof(float);
    private const float KeyEps = 1e-6f, OutEps = 1e-5f;

    private static GgmlGraphExecutor Executor => GgmlGraphExecutor.For(TestGates.PinnedGgmlBackendType);
    private static bool PromptsInHalves => TestGates.PinnedGgmlBackend == BackendType.GgmlMetal;

    private static float[] Normal(Random random, int count, double scale) => Enumerable.Range(0, count)
        .Select(_ => (float)(scale * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()))).ToArray();

    /// <summary>Memory of the test's own, which the executor binds.</summary>
    private sealed class Pinned(float[] values) : IDisposable
    {
        private readonly GCHandle _pin = GCHandle.Alloc(values, GCHandleType.Pinned);
        public float[] Values => values;
        public int Leaf(GraphProgramBuilder g, GraphLeafRole role, params long[] shape)
            => g.Leaf(role, GraphFormat.F32, shape, _pin.AddrOfPinnedObject(), Floats * values.LongLength);
        public void Changed() => Executor.Invalidate(_pin.AddrOfPinnedObject());
        public IntPtr Address => _pin.AddrOfPinnedObject();
        public void Dispose()
        {
            Changed();
            _pin.Free();
        }
    }

    /// <summary>A layer's weights, and rows of its projections: q, k, v, the gate, alpha, beta.</summary>
    private sealed class Layer : IDisposable
    {
        public readonly int Heads, Channels, Inner;
        public readonly float DecayMin;
        public readonly int[] Widths;
        public readonly Pinned Kernel, Dt, A, Norm;

        public Layer(int heads, float decayMin = 0f)
        {
            (Heads, DecayMin, Channels, Inner) = (heads, decayMin, heads * (K + U * (K + V)), heads * V);
            Widths = [heads * K, heads * K * U, heads * V * U, Inner, heads, heads * U];
            var random = new Random(5);
            Kernel = new(Normal(random, Taps * Channels, 0.5));
            Dt = new(Normal(random, heads, 1));
            A = new(Enumerable.Range(0, heads).Select(h => -0.02f * (1 + h % 5)).ToArray());
            Norm = new(Normal(random, Inner, 1));
        }

        public int State => Heads * V * K;
        public float[][] Rows(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Normal(random, Widths.Sum(), 1)).ToArray();
        }

        public void Dispose()
        {
            foreach (Pinned p in new[] { Kernel, Dt, A, Norm }) p.Dispose();
        }
    }

    private sealed class Sequence : IDisposable
    {
        private readonly Layer _layer;
        private readonly float[] _window, _state;
        public readonly Pinned Window, State, Saved, History;

        public Sequence(Layer layer, int seed)
        {
            _layer = layer;
            var random = new Random(seed);
            (_window, _state) = (Normal(random, (Taps - 1) * layer.Channels, 1), Normal(random, layer.State, 0.3));
            (Window, State) = (new((float[])_window.Clone()), new((float[])_state.Clone()));
            Saved = new(new float[Room * (layer.Channels + layer.Heads * (1 + U))]);
            History = new(new float[(Taps - 1 + Room) * layer.Channels]);
        }

        public Exact Rule() => new(_layer, _window, _state);
        public void Reset()
        {
            _window.CopyTo(Window.Values, 0);
            _state.CopyTo(State.Values, 0);
            Window.Changed();
            State.Changed();
        }

        public int WindowLeaf(GraphProgramBuilder g) => Window.Leaf(g, GraphLeafRole.State, Taps - 1, _layer.Channels);
        public int StateLeaf(GraphProgramBuilder g) => State.Leaf(g, GraphLeafRole.State, K, V, _layer.Heads, 1);
        public int[] SavedLeaves(GraphProgramBuilder g, int rows)
        {
            long pitch = Taps - 1 + rows;
            return [Saved.Leaf(g, GraphLeafRole.State, Saved.Values.Length), g.Op(GraphOp.View, [History.Leaf(g, GraphLeafRole.State, Taps - 1 + Room, _layer.Channels)],
                [2, pitch, _layer.Channels, 1, 1, pitch * Floats, 0, 0, 0])];
        }

        /// <summary>The window and the state as a later graph reads them.</summary>
        public (float[] Window, float[] State) Read()
        {
            var g = new GraphProgramBuilder(record: true);
            g.Output(g.Op(GraphOp.Cont, WindowLeaf(g)), Window.Values.Length);
            g.Output(g.Op(GraphOp.Cont, StateLeaf(g)), State.Values.Length);
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run([], [], []), plan.LastError);
            return ((float[])plan.Outputs[0].Clone(), (float[])plan.Outputs[1].Clone());
        }

        public void Dispose()
        {
            foreach (Pinned p in new[] { Window, State, Saved, History }) p.Dispose();
        }
    }

    /// <summary>Runs <paramref name="counts"/>[s] rows of each sequence (all of them in <paramref name="rows"/>, one sequence's after the other) as one
    /// region, and returns their outputs. The region's own ops stand in for the rule: where the executor runs them, everything is NaN. With
    /// <paramref name="parents"/> (the row each row of a window follows, -1 for its first) the windows' rows branch.</summary>
    private static float[][] Step(Layer layer, Sequence[] sequences, int[] counts, float[][] rows, bool windows = false, int[][] parents = null)
    {
        int n = rows.Length;
        Assert.Equal(n, counts.Sum());
        var g = new GraphProgramBuilder(record: true);
        var operands = new List<int>();
        var values = new List<Array>();
        for (int b = 0, at = 0; b < layer.Widths.Length; at += layer.Widths[b++])
        {
            int from = at, width = layer.Widths[b];
            operands.Add(g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, n], IntPtr.Zero, (long)Floats * width * n));
            values.Add(rows.SelectMany(r => r[from..(from + width)]).ToArray());
        }
        List<int> inputs = [.. operands];
        int gate = inputs[3];
        operands.AddRange([layer.Kernel.Leaf(g, GraphLeafRole.Weight, Taps, layer.Channels), layer.Dt.Leaf(g, GraphLeafRole.Weight, layer.Heads),
            layer.A.Leaf(g, GraphLeafRole.Weight, layer.Heads), layer.Norm.Leaf(g, GraphLeafRole.Weight, layer.Inner)]);
        var ip = new List<long> { K, V, layer.Heads, U, Taps };
        var moved = new List<int>();
        for (int s = 0; s < sequences.Length; s++)
        {
            int[] memory = [sequences[s].WindowLeaf(g), sequences[s].StateLeaf(g)];
            operands.AddRange(memory);
            if (windows) operands.AddRange(sequences[s].SavedLeaves(g, counts[s]));
            else moved.AddRange(memory);
            ip.AddRange([counts[s], windows ? Room : 0]);
        }
        foreach (int[] of in parents ?? [])
        {
            operands.Add(g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [of.Length * Taps], IntPtr.Zero, (long)Floats * of.Length * Taps));
            inputs.Add(operands[^1]);
            values.Add(Columns(of));
        }
        g.BeginFused(GraphFusion.DeltaProduct, operands.ToArray(), ip.ToArray(), [OutEps, KeyEps, layer.DecayMin]);
        Lose(g, moved);
        int result = g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, gate)], [], [float.NaN]);
        g.EndFused([result]);
        g.Output(result, (long)layer.Inner * n);
        using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
        GCHandle[] pins = values.Select(v => GCHandle.Alloc(v, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(inputs.ToArray(), pins.Select(p => p.AddrOfPinnedObject()).ToArray(), values.Select(v => (long)Floats * v.Length).ToArray()), plan.LastError);
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
        return Enumerable.Range(0, n).Select(r => plan.Outputs[0][(r * layer.Inner)..((r + 1) * layer.Inner)]).ToArray();
    }

    /// <summary>Where a window's rows find their convolution's inputs, as columns of [the Taps - 1 before the window | its rows]: every row's
    /// oldest one, then every row's next.</summary>
    private static int[] Columns(int[] parents)
    {
        int n = parents.Length;
        var columns = new int[n * Taps];
        for (int r = 0; r < n; r++)
            for (int t = Taps - 1, column = Taps - 1 + r; t >= 0; t--)
            {
                columns[t * n + r] = column;
                column = column < Taps - 1 ? column - 1 : Taps - 1 + parents[column - (Taps - 1)];
            }
        return columns;
    }

    private static void Lose(GraphProgramBuilder g, IEnumerable<int> targets)
    {
        foreach (int target in targets) g.Effect(g.Op(GraphOp.Cpy, g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, target)], [], [float.NaN]), target));
    }

    /// <summary>Keeps the first <paramref name="kept"/>[s] rows of each window or, with <paramref name="paths"/>, those rows.</summary>
    private static void Commit(Layer layer, Sequence[] sequences, int[] rows, int[] kept, int[][] paths = null)
    {
        var g = new GraphProgramBuilder(record: true);
        var operands = new List<int>();
        var moved = new List<int>();
        var ip = new List<long> { K, V, layer.Heads, U, Taps };
        for (int s = 0; s < sequences.Length; s++)
        {
            int[] memory = [sequences[s].WindowLeaf(g), sequences[s].StateLeaf(g)];
            operands.AddRange([.. memory, .. sequences[s].SavedLeaves(g, rows[s])]);
            moved.AddRange(memory);
            ip.AddRange([rows[s], Room, kept[s]]);
        }
        paths ??= [];
        int[] inputs = [.. paths.Select(path => g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [path.Length], IntPtr.Zero, (long)Floats * path.Length))];
        operands.AddRange(inputs);
        g.BeginFused(GraphFusion.DeltaProductCommit, operands.ToArray(), ip.ToArray(), [KeyEps]);
        Lose(g, moved);
        g.EndFused(ReadOnlySpan<int>.Empty);
        using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
        GCHandle[] pins = paths.Select(path => GCHandle.Alloc(path, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(inputs, pins.Select(p => p.AddrOfPinnedObject()).ToArray(), paths.Select(path => (long)Floats * path.Length).ToArray()), plan.LastError);
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
    }

    /// <summary>The rule's rows one after another in double precision, from a window and a state that move on.</summary>
    private sealed class Exact(Layer layer, float[] window, float[] state)
    {
        public double[] Window { get; } = Array.ConvertAll(window, v => (double)v);
        public double[] State { get; } = Array.ConvertAll(state, v => (double)v);

        public double[] Row(float[] row)
        {
            int heads = layer.Heads, channels = layer.Channels, keys = heads * K, gate = channels, alpha = gate + layer.Inner, beta = alpha + heads;
            var c = new double[channels];
            for (int ch = 0; ch < channels; ch++)
            {
                double sum = 0;
                for (int t = 0; t < Taps; t++) sum += (t < Taps - 1 ? Window[(Taps - 1) * ch + t] : row[ch]) * layer.Kernel.Values[Taps * ch + t];
                (Window[3 * ch], Window[3 * ch + 1], Window[3 * ch + 2]) = (Window[3 * ch + 1], Window[3 * ch + 2], row[ch]);
                c[ch] = sum / (1 + Math.Exp(-sum));
            }
            for (int block = 0; block < heads * (1 + U); block++)
            {
                Span<double> x = c.AsSpan(block * K, K);
                double sum = 0;
                foreach (double e in x) sum += e * e;
                double unit = 1 / Math.Sqrt(sum + KeyEps);
                foreach (ref double e in x) e *= unit;
            }
            var y = new double[layer.Inner];
            for (int head = 0; head < heads; head++)
            {
                double log = Math.Log(1 + Math.Exp((double)row[alpha + head] + layer.Dt.Values[head])) * layer.A.Values[head];
                double decay = Math.Exp(layer.DecayMin < 0 ? Math.Clamp(log, layer.DecayMin, 0) : log), square = 0;
                for (int i = 0; i < V; i++)
                {
                    Span<double> cells = State.AsSpan((head * V + i) * K, K);
                    foreach (ref double cell in cells) cell *= decay;
                    for (int u = 0; u < U; u++)
                    {
                        ReadOnlySpan<double> key = c.AsSpan(keys * (1 + u) + head * K, K);
                        double read = 0;
                        for (int d = 0; d < K; d++) read += cells[d] * key[d];
                        double delta = (c[keys * (1 + U) + (u * heads + head) * V + i] - read) / (1 + Math.Exp(-(double)row[beta + u * heads + head]));
                        for (int d = 0; d < K; d++) cells[d] += key[d] * delta;
                    }
                    double sum = 0, z = row[gate + head * V + i];
                    for (int d = 0; d < K; d++) sum += cells[d] * c[head * K + d];
                    double o = sum / Math.Sqrt(K) * z / (1 + Math.Exp(-z));
                    y[head * V + i] = o;
                    square += o * o;
                }
                double norm = 1 / Math.Sqrt(square / V + OutEps);
                for (int i = 0; i < V; i++) y[head * V + i] *= norm * layer.Norm.Values[head * V + i];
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

    /// <summary>A step of one row of every sequence: each row's output, state and window are the rule's over many steps, and the bits of a step of that
    /// sequence alone.</summary>
    [StepKernelsTheory(MetalKernels.DeltaNets)]
    [InlineData(24, 1, 24, 0f)]
    [InlineData(24, 5, 3, 0f)]
    [InlineData(2, 3, 40, -0.12f)]
    [InlineData(1, 1, 3, 0f)]
    public void ARowOfEverySequenceIsTheRulesRow(int heads, int count, int steps, float decayMin)
    {
        using var layer = new Layer(heads, decayMin);
        Sequence[] sequences = Enumerable.Range(0, count).Select(s => new Sequence(layer, 100 + s)).ToArray();
        try
        {
            float[][] rows = layer.Rows(steps * count, 11);
            int[] ones = Enumerable.Repeat(1, count).ToArray();
            var together = new float[steps][][];
            for (int t = 0; t < steps; t++) together[t] = Step(layer, sequences, ones, rows[(t * count)..((t + 1) * count)]);
            double worst = 0, state = 0;
            for (int s = 0; s < count; s++)
            {
                (float[] Window, float[] State) after = sequences[s].Read();
                Exact exact = sequences[s].Rule();
                for (int t = 0; t < steps; t++) worst = Math.Max(worst, Error(together[t][s], exact.Row(rows[t * count + s])));
                state = Math.Max(state, Error(after.State, exact.State));
                Assert.Equal(0, Error(after.Window, exact.Window));
                if (count == 1) continue;
                sequences[s].Reset();
                for (int t = 0; t < steps; t++) SameBits(Step(layer, [sequences[s]], [1], [rows[t * count + s]])[0], together[t][s], $"sequence {s}, step {t}");
                SameBits(sequences[s].Read().State, after.State, $"the state of sequence {s}");
            }
            output.WriteLine($"{heads} heads, {count} sequences, {steps} steps: outputs within {worst:E2}, states within {state:E2}");
            Assert.True(worst <= 5e-6, $"outputs: {worst:E2}");
            Assert.True(state <= 2e-6, $"states: {state:E2}");
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }
    }

    /// <summary>Verify windows of several sequences leave their memory alone and give the outputs of the rows one after another; the commit of the
    /// kept rows leaves what those rows leave.</summary>
    [StepKernelsTheory(MetalKernels.DeltaNets)]
    [InlineData(24, "2", "1", 0f)]
    [InlineData(24, "8,3,5", "8,1,4", 0f)]
    [InlineData(3, "16,9", "15,2", -0.12f)]
    public void WindowsAreTheRulesRowsAndTheirCommitMovesTheMemoryOn(int heads, string rowCounts, string keptCounts, float decayMin)
    {
        int[] counts = rowCounts.Split(',').Select(int.Parse).ToArray(), kept = keptCounts.Split(',').Select(int.Parse).ToArray();
        using var layer = new Layer(heads, decayMin);
        Sequence[] sequences = counts.Select((_, s) => new Sequence(layer, 200 + s)).ToArray();
        try
        {
            float[][] rows = layer.Rows(counts.Sum(), 12);
            float[][] window = Step(layer, sequences, counts, rows, windows: true);
            double worst = 0, state = 0;
            int at = 0;
            var after = new List<double[]>();
            for (int s = 0; s < counts.Length; at += counts[s++])
            {
                Exact exact = sequences[s].Rule();
                (float[] Window, float[] State) still = sequences[s].Read();
                Assert.Equal(0, Error(still.Window, exact.Window));
                Assert.Equal(0, Error(still.State, exact.State));
                for (int r = 0; r < counts[s]; r++)
                {
                    worst = Math.Max(worst, Error(window[at + r], exact.Row(rows[at + r])));
                    if (r != kept[s] - 1) continue;
                    after.Add((double[])exact.State.Clone());
                    after.Add((double[])exact.Window.Clone());
                }
            }
            Commit(layer, sequences, counts, kept);
            for (int s = 0; s < counts.Length; s++)
            {
                (float[] Window, float[] State) moved = sequences[s].Read();
                state = Math.Max(state, Error(moved.State, after[2 * s]));
                Assert.Equal(0, Error(moved.Window, after[2 * s + 1]));
            }
            output.WriteLine($"{heads} heads, windows of {rowCounts}, kept {keptCounts}: outputs within {worst:E2}, states within {state:E2}");
            Assert.True(worst <= 5e-6, $"outputs: {worst:E2}");
            Assert.True(state <= 2e-6, $"states: {state:E2}");
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }
    }

    /// <summary>Windows whose proposals branch: a row's output is the rule's after the rows it follows, wherever they stand among the others, and
    /// the commit of one path leaves what its rows leave. A window that holds a chain gives the bits of the chain's kernels. (ggml_cuda's kernels
    /// take chains only, GraphCapabilities.BranchingDeltaProducts.)</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(24, "8", 0f)]
    [InlineData(24, "7,16,3", 0f)]
    [InlineData(3, "16,9", -0.12f)]
    [InlineData(2, "2,5,4,8,6", 0f)]
    public void WindowsThatBranchAreTheRulesRowsAlongTheirPaths(int heads, string rowCounts, float decayMin)
    {
        int[] counts = rowCounts.Split(',').Select(int.Parse).ToArray();
        using var layer = new Layer(heads, decayMin);
        Sequence[] sequences = counts.Select((_, s) => new Sequence(layer, 400 + s)).ToArray();
        var random = new Random(heads);
        try
        {
            double worst = 0, state = 0;
            for (int round = 0; round < 4; round++)
            {
                float[][] rows = layer.Rows(counts.Sum(), 20 + round);
                // The last round's windows are chains.
                int[][] parents = counts.Select(n => Enumerable.Range(0, n).Select(r => r == 0 ? -1 : round < 3 && random.Next(2) == 0 ? random.Next(r) : r - 1).ToArray()).ToArray();
                int[][] paths = parents.Select(of => Path(of, random.Next(of.Length))).ToArray();
                float[][] window = Step(layer, sequences, counts, rows, windows: true, parents);
                if (round == 3)
                {
                    float[][] chain = Step(layer, sequences, counts, rows, windows: true);
                    for (int r = 0; r < rows.Length; r++) SameBits(chain[r], window[r], $"row {r} of the chains");
                }
                Commit(layer, sequences, counts, paths.Select(path => path.Length).ToArray(), paths);
                for (int s = 0, at = 0; s < counts.Length; at += counts[s++])
                {
                    double[] y = null;
                    Exact exact = null;
                    for (int r = 0; r < counts[s]; r++)
                    {
                        exact = sequences[s].Rule();
                        foreach (int row in Path(parents[s], r)) y = exact.Row(rows[at + row]);
                        worst = Math.Max(worst, Error(window[at + r], y));
                    }
                    exact = sequences[s].Rule();
                    foreach (int row in paths[s]) exact.Row(rows[at + row]);
                    (float[] Window, float[] State) moved = sequences[s].Read();
                    state = Math.Max(state, Error(moved.State, exact.State));
                    Assert.Equal(0, Error(moved.Window, exact.Window));
                    sequences[s].Reset();
                }
            }
            output.WriteLine($"{heads} heads, branching windows of {rowCounts}: outputs within {worst:E2}, states within {state:E2}");
            Assert.True(worst <= 5e-6, $"outputs: {worst:E2}");
            Assert.True(state <= 2e-6, $"states: {state:E2}");
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }

        static int[] Path(int[] parents, int row)
        {
            var path = new List<int>();
            for (; row >= 0; row = parents[row]) path.Insert(0, row);
            return [.. path];
        }
    }

    /// <summary>The executor's own commit of windows: every sequence's rows <paramref name="keeps"/>[s], its first ones or those of a path.</summary>
    private static bool Direct(Layer layer, Sequence[] sequences, int[] rows, int[][] keeps, bool wait = true)
    {
        var paths = new List<int>();
        var windows = new List<DeltaProductWindowCommit>();
        for (int s = 0; s < sequences.Length; s++)
        {
            bool first = keeps[s].Select((row, i) => row == i).All(same => same);
            windows.Add(new(sequences[s].Window.Address, sequences[s].State.Address, sequences[s].Saved.Address, sequences[s].History.Address, 0, rows[s], Room,
                keeps[s].Length, first ? -1 : paths.Count));
            if (!first) paths.AddRange(keeps[s]);
        }
        return Executor.TryCommitDeltaProductWindows(new(K, V, layer.Heads, U, Taps, KeyEps), windows.ToArray(), paths.ToArray(), wait);
    }

    private static int[] PathTo(int[] parents, int row)
    {
        var path = new List<int>();
        for (; row >= 0; row = parents[row]) path.Insert(0, row);
        return [.. path];
    }

    /// <summary>The commit without a program is the program's, bit for bit: of one window and of several in one call, which keep their first
    /// rows, one row, all of them, or the rows of a path.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(24, "8")]
    [InlineData(24, "7,16,3,1")]
    [InlineData(2, "2,5,4,8,6,16,9")]
    public void TheExecutorsOwnCommitIsTheProgramsCommit(int heads, string rowCounts)
    {
        int[] counts = rowCounts.Split(',').Select(int.Parse).ToArray();
        using var layer = new Layer(heads);
        Sequence[] expected = counts.Select((_, s) => new Sequence(layer, 500 + s)).ToArray(), actual = counts.Select((_, s) => new Sequence(layer, 500 + s)).ToArray();
        var random = new Random(heads);
        long commits = Executor.DeltaProductCommits;
        try
        {
            for (int round = 0; round < 6; round++)
            {
                float[][] rows = layer.Rows(counts.Sum(), 40 + round);
                // Chains, windows that branch, and both in one step.
                int[][] parents = counts.Select((n, s) => Enumerable.Range(0, n)
                    .Select(r => r == 0 ? -1 : round > 0 && (round + s) % 3 != 0 && random.Next(2) == 0 ? random.Next(r) : r - 1).ToArray()).ToArray();
                int[][] keeps = parents.Select(of => PathTo(of, random.Next(of.Length))).ToArray();
                Step(layer, expected, counts, rows, windows: true, parents);
                Step(layer, actual, counts, rows, windows: true, parents);
                Commit(layer, expected, counts, keeps.Select(rows => rows.Length).ToArray(), keeps);
                Assert.True(Direct(layer, actual, counts, keeps, wait: round % 2 == 0));
                for (int s = 0; s < counts.Length; s++)
                {
                    ((float[] window, float[] state), (float[] ownWindow, float[] ownState)) = (expected[s].Read(), actual[s].Read());
                    SameBits(window, ownWindow, $"round {round}, sequence {s}: the convolution's window");
                    SameBits(state, ownState, $"round {round}, sequence {s}: the state");
                }
            }
            Assert.Equal(commits + 6, Executor.DeltaProductCommits);
        }
        finally
        {
            foreach (Sequence s in expected.Concat(actual)) s.Dispose();
        }
    }

    /// <summary>A commit left queued: the step behind it and the host's copy of the state are taken after it, and one commit's path is not the
    /// next one's while the device has not run it. The device is held up ahead of each commit, so whoever does not wait reads what was before.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void WhatFollowsAQueuedCommitComesAfterIt()
    {
        const int held = 40;
        using var layer = new Layer(24);
        using Sequence waited = new(layer, 7), queued = new(layer, 7), other = new(layer, 8);
        float[][] rows = layer.Rows(9, 13);
        int[] first = [-1, 0, 0, 1, 2, 4, 3, 5], keepFirst = PathTo(first, 7), keepSecond = PathTo(first, 6);
        float[] next = null;
        (float[] Window, float[] State) after = default;
        foreach (Sequence sequence in new[] { waited, queued })
        {
            bool wait = sequence == waited;
            GgmlBasicOps.DelayQueuedRunsForTests(wait ? 0 : held);
            try
            {
                Step(layer, [sequence], [8], rows[..8], windows: true, [first]);
                var clock = System.Diagnostics.Stopwatch.StartNew();
                Assert.True(Direct(layer, [sequence], [8], [keepFirst], wait));
                float[] step = Step(layer, [sequence], [1], [rows[8]])[0];
                Assert.True(wait || clock.ElapsedMilliseconds >= held, $"the device was held up for {held} ms and the step behind the commit took {clock.ElapsedMilliseconds}");
                // Two commits in a row, each with a path of its own.
                Step(layer, [sequence, other], [8, 8], [.. rows[..8], .. rows[..8]], windows: true, [first, first]);
                Assert.True(Direct(layer, [sequence], [8], [keepSecond], wait));
                Assert.True(Direct(layer, [other], [8], [keepFirst], wait));
                (float[] Window, float[] State) read = sequence.Read();
                if (wait) (next, after) = (step, read);
                else
                {
                    SameBits(next, step, "the step behind the commit");
                    SameBits(after.State, read.State, "the state behind two commits");
                    SameBits(after.Window, read.Window, "the convolution's window behind two commits");
                    Executor.SyncToHost(sequence.State.Address, (long)Floats * layer.State);
                    SameBits(after.State, sequence.State.Values, "the host's state");
                }
            }
            finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
        }
    }

    /// <summary>What a commit cannot take is refused with nothing written: a state that the device has no copy of, more rows than the
    /// kernels have, and rows that the window does not have.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    public void ACommitThatTheKernelsDoNotTakeWritesNothing()
    {
        using var layer = new Layer(2);
        using Sequence fresh = new(layer, 7), ran = new(layer, 7);
        Assert.False(Direct(layer, [fresh], [4], [[0, 1]]));
        Step(layer, [ran], [4], layer.Rows(4, 3), windows: true);
        Assert.False(Direct(layer, [ran, fresh], [4, 4], [[0, 1], [0, 1]]));
        Assert.False(Direct(layer, [ran], [17], [[0, 1]]));
        Assert.Throws<InvalidOperationException>(() => Direct(layer, [ran], [4], [[0, 4]]));
        (float[] window, float[] state) = ran.Read();
        SameBits(ran.Window.Values, window, "the convolution's window");
        SameBits(ran.State.Values, state, "the state");
    }

    /// <summary>A prompt's rows, of one sequence or of several of different lengths, on both sides of a block of 16 rows and of a pass of 4 blocks.</summary>
    [StepKernelsTheory(MetalKernels.DeltaNets)]
    [InlineData(24, "2")]
    [InlineData(24, "17")]
    [InlineData(2, "16,1,40")]
    [InlineData(3, "64,1,70,30")]
    [InlineData(1, "530")]
    public void APromptsRowsAreTheRules(int heads, string rowCounts)
    {
        int[] counts = rowCounts.Split(',').Select(int.Parse).ToArray();
        using var layer = new Layer(heads);
        Sequence[] sequences = counts.Select((_, s) => new Sequence(layer, 300 + s)).ToArray();
        try
        {
            float[][] rows = layer.Rows(counts.Sum(), 13);
            float[][] outputs = Step(layer, sequences, counts, rows);
            double worst = 0, state = 0;
            int at = 0;
            for (int s = 0; s < counts.Length; at += counts[s++])
            {
                Exact exact = sequences[s].Rule();
                for (int r = 0; r < counts[s]; r++) worst = Math.Max(worst, Error(outputs[at + r], exact.Row(rows[at + r])));
                (float[] Window, float[] State) after = sequences[s].Read();
                state = Math.Max(state, Error(after.State, exact.State));
                Assert.Equal(0, Error(after.Window, exact.Window));
            }
            output.WriteLine($"{heads} heads, prompts of {rowCounts}: outputs within {worst:E2}, states within {state:E2}");
            Assert.True(worst <= (PromptsInHalves ? 2e-3 : 5e-6), $"outputs: {worst:E2}");
            Assert.True(state <= (PromptsInHalves ? 1e-3 : 2e-6), $"states: {state:E2}");
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }
    }
}
