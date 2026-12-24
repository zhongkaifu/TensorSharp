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
using Half = System.Half;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// One rank's graph of a ranked run (tensor parallelism) whose program is marked wide, as the diffusion transformers' are, on
/// ggml_cuda. A wide program's graph takes the DiT offload's nodes where its operands allow it, but only a run of that graph
/// alone executes them: a ranked run hands each rank's graph to ggml-cuda, which ends the process on the first one. So a rank's
/// graph keeps ggml's own operations, and a ranked run refuses a graph that has such a node with an error. One rank of one
/// device says both: nothing is summed.
/// </summary>
public sealed class GraphRankedWideProgramTests(ITestOutputHelper output)
{
    private const int Q4_K = 12;   // ggml_type

    /// <summary>Every form a wide program's nodes stand for on ggml_cuda.</summary>
    public enum Form
    {
        /// <summary>base + update * gate as a MUL and an ADD: Qwen-Image-2.1's gated residuals in a cached step.</summary>
        GatedResidualOps,
        /// <summary>A Q4_K product over the SwiGLU of [gate | value] rows.</summary>
        SwigluProduct,
        /// <summary>A Q4_K product between the scales of an int8 overflow guard, which a wide run's BF16 product needs not.</summary>
        GuardedProduct,
        AdaLnRegion,
        GatedResidualRegion,
        SwigluFfnRegion,
        TableRotaryRegion,
        PairRotaryRegion,
        LoraRegion,
    }

    private static readonly GraphWideTokenProfile s_routes = GgmlWideTokenLowering.Register(
        new GraphWideTokenProfile("test/ranked-wide-program"),
        new GgmlWideTokenRoutes(MinRows: 64, Q6K: true, StridedAttention: false, FloatWeightsOnGgml: true, Q5K: true));

    private static float[] Random(Random rng, long n, float scale = 1f)
        => Enumerable.Range(0, checked((int)n)).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();

    /// <summary>One program of a form over its own operands (the same values for the same form), its plan and its inputs.</summary>
    private sealed class Program : IDisposable
    {
        private readonly List<GCHandle> _pins = new();
        private readonly List<IntPtr> _weights = new();
        private readonly List<int> _nodes = new();
        private readonly List<IntPtr> _data = new();
        private readonly List<long> _bytes = new();
        private readonly GraphProgramBuilder _g = new(record: true);
        public readonly GgmlGraphExecutor Executor;
        public readonly IGraphPlan Plan;

        public Program(Form form, bool wide, bool forARank)
        {
            GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
            Executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
            if (wide) _g.MarkWideTokenProducts(s_routes);
            var (y, count) = Emit(form, new Random(5200 + (int)form));
            _g.Output(y, count);
            GraphProgram program = _g.ToProgram(replayable: true, reorder: false);
            Plan = forARank ? Executor.CompileForRank(program, 0) : Executor.Compile(program);
        }

        public GraphRunInputs Inputs => new(_nodes.ToArray(), _data.ToArray(), _bytes.ToArray());

        public long Kernels => ((IGraphPlanCensus)Plan).Census?.Kernels ?? throw new InvalidOperationException("the plan has no census after its run");

        /// <summary>The regions the offload's nodes compute.</summary>
        public int Served => GgmlGraphExecutor.ServedRegions(Plan);

        private IntPtr Pin(Array values)
        {
            GCHandle h = GCHandle.Alloc(values, GCHandleType.Pinned);
            _pins.Add(h);
            return h.AddrOfPinnedObject();
        }

        private int InputOf(Array values, int format, params long[] ne)
        {
            int node = _g.Leaf(GraphLeafRole.Input, format, ne, IntPtr.Zero, Buffer.ByteLength(values));
            _nodes.Add(node);
            _data.Add(Pin(values));
            _bytes.Add(Buffer.ByteLength(values));
            return node;
        }

        private int Input(float[] values, params long[] ne) => InputOf(values, GraphFormat.F32, ne);

        private int Weight(Array values, int format, params long[] ne)
        {
            IntPtr data = Pin(values);
            _weights.Add(data);
            return _g.Leaf(GraphLeafRole.Weight, format, ne, data, Buffer.ByteLength(values));
        }

        private int F16(float[] values, params long[] ne)
            => Weight(values.Select(v => BitConverter.HalfToUInt16Bits((Half)v)).ToArray(), GraphFormat.F16, ne);

        private (int Node, long Count) Emit(Form form, Random rng)
        {
            const int hidden = 256, rows = 1100, columns = 18;   // over the 1,024 rows from which a LoRA region is served
            GraphSegment[] segments = { new(0, 120, 0), new(120, 1000, 6), new(1000, rows, 12) };
            int Table() => InputOf(GraphDitRegions.SegmentTable(segments), GraphFormat.I32, 3, segments.Length);
            int Rows(int width, float scale) => Input(Random(rng, (long)width * rows, scale), width, rows);
            switch (form)
            {
                case Form.GatedResidualOps:
                {
                    int gated = _g.Op(GraphOp.Mul, Rows(hidden, 5f), Input(Random(rng, hidden), hidden, 1));
                    return (_g.Op(GraphOp.Add, Rows(hidden, 5f), gated), (long)hidden * rows);
                }
                case Form.SwigluProduct:
                {
                    int w = Weight(GraphDitServedRegionTests.Q4K(rng, hidden, 128).Bytes, Q4_K, hidden, 128);
                    return (_g.Op(GraphOp.MulMat, w, _g.Op(GraphOp.Swiglu, Rows(2 * hidden, 3f))), 128L * rows);
                }
                case Form.GuardedProduct:
                {
                    int w = Weight(GraphDitServedRegionTests.Q4K(rng, hidden, 128).Bytes, Q4_K, hidden, 128);
                    int small = _g.Op(GraphOp.Scale, stackalloc[] { Rows(hidden, 4f) }, default, stackalloc[] { 1f / 1024f });
                    return (_g.Op(GraphOp.Scale, stackalloc[] { _g.Op(GraphOp.MulMat, w, small) }, default, stackalloc[] { 1024f }), 128L * rows);
                }
                case Form.AdaLnRegion:
                {
                    int x = Rows(hidden, 3f), norm = Weight(Random(rng, hidden), GraphFormat.F32, hidden);
                    int mods = Input(Random(rng, hidden * columns, 0.5f), hidden, columns);
                    return (GraphDitRegions.AdaLnModulate(_g, x, norm, mods, Table(), segments, hidden, 3, 4, 1e-6f), (long)hidden * rows);
                }
                case Form.GatedResidualRegion:
                {
                    int b = Rows(hidden, 1f), update = Rows(hidden, 4f), mods = Input(Random(rng, hidden * columns), hidden, columns);
                    return (GraphDitRegions.GatedResidual(_g, b, update, -1, -1, mods, Table(), segments, hidden, 5), (long)hidden * rows);
                }
                case Form.SwigluFfnRegion:
                {
                    int x = Rows(hidden, 1f), up = F16(Random(rng, 2L * 512 * hidden, 0.1f), hidden, 2 * 512), down = F16(Random(rng, 512L * hidden, 0.1f), 512, hidden);
                    return (GraphDitRegions.SwigluFfn(_g, x, up, down, -1, -1), (long)hidden * rows);
                }
                case Form.TableRotaryRegion:
                {
                    const int d = 64, heads = 2, rot = 48;
                    int View(int part) => _g.Op(GraphOp.View, stackalloc[] { _qkv }, stackalloc long[]
                        { 3, d, heads, rows, 1, d * 4L, 3L * d * heads * 4, 3L * d * heads * rows * 4, part * d * heads * 4L });
                    _qkv = Rows(3 * d * heads, 2f);
                    int cos = Input(Random(rng, rot * rows), rot, rows), sin = Input(Random(rng, rot * rows), rot, rows);
                    int qn = Weight(Random(rng, d), GraphFormat.F32, d), kn = Weight(Random(rng, d), GraphFormat.F32, d);
                    return (GraphDitRegions.TableRopeQkNormAttention(_g, View(0), View(1), View(2), qn, kn, cos, sin, d, heads, rows, rot, 1e-6f,
                        1f / MathF.Sqrt(d), GraphDitRegions.FlashVScale(rows)), (long)d * heads * rows);
                }
                case Form.PairRotaryRegion:
                {
                    const int d = 128, heads = 4;
                    int x = Input(Random(rng, (long)d * heads * rows, 2f), d, heads, rows);
                    int cos = Input(Random(rng, d / 2 * rows), d / 2, rows), sin = Input(Random(rng, d / 2 * rows), d / 2, rows);
                    return (GraphDitRegions.PairRotary(_g, x, cos, sin, d, heads, rows), (long)d * heads * rows);
                }
                case Form.LoraRegion:
                {
                    const int rank = 8;
                    int x = Rows(hidden, 1f), w = Weight(GraphDitServedRegionTests.Q4K(rng, hidden, hidden).Bytes, Q4_K, hidden, hidden);
                    var part = new GraphDitRegions.LoraPart(0, F16(Random(rng, hidden * rank, 0.1f), hidden, rank), F16(Random(rng, hidden * rank, 0.1f), rank, hidden));
                    return (GraphDitRegions.LoraLinear(_g, x, w, new[] { part }, hidden, 0, rows), (long)hidden * rows);
                }
                default: throw new ArgumentOutOfRangeException(nameof(form));
            }
        }

        private int _qkv;

        /// <summary>The graph run alone (TSGgml_GraphRun).</summary>
        public float[] RunAlone()
        {
            GraphRunInputs i = Inputs;
            Assert.True(Plan.Run(i.Nodes, i.Data, i.Bytes), Plan.LastError);
            return (float[])Plan.Outputs[0].Clone();
        }

        /// <summary>The graph as the one rank of a ranked run (TSGgml_GraphRunRanked), two steps of it.</summary>
        public float[] RunRanked()
        {
            Assert.True(Executor.RunRanked(new[] { Plan }, new[] { Inputs }, exactSums: true, out string error), error);
            float[] first = (float[])Plan.Outputs[0].Clone();
            Assert.True(Executor.RunRanked(new[] { Plan }, new[] { Inputs }, exactSums: true, out error), error);
            Assert.Equal(first, Plan.Outputs[0]);
            return first;
        }

        /// <summary>A weight's device copy is keyed by the address of its host bytes and outlives the plan: dropped before the
        /// pin is freed.</summary>
        public void Dispose()
        {
            Plan?.Dispose();
            foreach (IntPtr data in _weights) Executor.Invalidate(data);
            foreach (GCHandle h in _pins) h.Free();
        }
    }

    public static IEnumerable<object[]> Forms() => Enum.GetValues<Form>().Select(f => new object[] { f });

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Forms))]
    public void ARanksGraphKeepsGgmlsOperations(Form form)
    {
        // The reference: the same operations in a program that is not wide, whose graph has ggml's nodes only.
        using var narrow = new Program(form, wide: false, forARank: false);
        float[] want = narrow.RunAlone();
        using var alone = new Program(form, wide: true, forARank: false);
        alone.RunAlone();
        using var rank = new Program(form, wide: true, forARank: true);
        float[] got = rank.RunRanked();
        output.WriteLine($"{form}: {narrow.Kernels} kernel nodes as ggml's operations, {alone.Kernels} in a wide graph of its own " +
                         $"({alone.Served} regions served), {rank.Kernels} in a rank's ({rank.Served})");
        Assert.True(alone.Kernels < narrow.Kernels || alone.Served > 0, "a wide graph of its own takes no node of the offload's here: the form tests nothing");
        Assert.Equal((narrow.Kernels, 0), (rank.Kernels, rank.Served));
        Assert.Equal(want, got);
        Assert.All(got, v => Assert.True(float.IsFinite(v)));
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void ARankedRunRefusesAGraphWithTheOffloadsNodesAndTheProcessGoesOn()
    {
        // A graph compiled to run alone, handed to a ranked run: its gated residual is the offload's node. ggml-cuda would end
        // the process ("op not supported seg-residual (CUSTOM)"), so the runner looks before it computes anything.
        using var narrow = new Program(Form.GatedResidualOps, wide: false, forARank: false);
        float[] want = narrow.RunAlone();
        using var alone = new Program(Form.GatedResidualOps, wide: true, forARank: false);
        void Refused()
        {
            Assert.False(alone.Executor.RunRanked(new[] { alone.Plan }, new[] { alone.Inputs }, exactSums: true, out string error));
            Assert.Contains("seg-residual", error);
        }
        Refused();
        Assert.Equal(want, alone.RunAlone());   // the graph itself is as good as before
        Refused();                              // and refused after a run of its own too
        using var rank = new Program(Form.GatedResidualOps, wide: true, forARank: true);
        Assert.Equal(want, rank.RunRanked());
    }
}
