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
    /// region, and returns their outputs. The region's own ops stand in for the rule: where the executor runs them, everything is NaN.</summary>
    private static float[][] Step(Layer layer, Sequence[] sequences, int[] counts, float[][] rows, bool windows = false)
    {
        int n = rows.Length;
        Assert.Equal(n, counts.Sum());
        var g = new GraphProgramBuilder(record: true);
        var operands = new List<int>();
        var values = new List<float[]>();
        for (int b = 0, at = 0; b < layer.Widths.Length; at += layer.Widths[b++])
        {
            int from = at, width = layer.Widths[b];
            operands.Add(g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, n], IntPtr.Zero, (long)Floats * width * n));
            values.Add(rows.SelectMany(r => r[from..(from + width)]).ToArray());
        }
        int[] inputs = operands.ToArray();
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
        g.BeginFused(GraphFusion.DeltaProduct, operands.ToArray(), ip.ToArray(), [OutEps, KeyEps, layer.DecayMin]);
        Lose(g, moved);
        int result = g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, inputs[3])], [], [float.NaN]);
        g.EndFused([result]);
        g.Output(result, (long)layer.Inner * n);
        using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
        GCHandle[] pins = values.Select(v => GCHandle.Alloc(v, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(inputs, pins.Select(p => p.AddrOfPinnedObject()).ToArray(), values.Select(v => (long)Floats * v.Length).ToArray()), plan.LastError);
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
        return Enumerable.Range(0, n).Select(r => plan.Outputs[0][(r * layer.Inner)..((r + 1) * layer.Inner)]).ToArray();
    }

    private static void Lose(GraphProgramBuilder g, IEnumerable<int> targets)
    {
        foreach (int target in targets) g.Effect(g.Op(GraphOp.Cpy, g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, target)], [], [float.NaN]), target));
    }

    private static void Commit(Layer layer, Sequence[] sequences, int[] rows, int[] kept)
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
        g.BeginFused(GraphFusion.DeltaProductCommit, operands.ToArray(), ip.ToArray(), [KeyEps]);
        Lose(g, moved);
        g.EndFused(ReadOnlySpan<int>.Empty);
        using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
        Assert.True(plan.Run([], [], []), plan.LastError);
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

    /// <summary>A prompt's rows, of one sequence or of several of different lengths, on both sides of a block of 16 rows and of a pass of 32 blocks.</summary>
    [StepKernelsTheory(MetalKernels.DeltaNets)]
    [InlineData(24, "2")]
    [InlineData(24, "17")]
    [InlineData(2, "16,1,40")]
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
