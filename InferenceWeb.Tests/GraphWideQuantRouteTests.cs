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
/// The block-quantized weight types a wide-token program's routes take off ggml-cuda's own quantized kernel
/// (<see cref="GgmlWideTokenRoutes"/>: Q4_K always, Q6_K and Q5_K where the family's routes list them), on ggml_cuda's
/// cuBLAS BF16 GEMM (native tsg_cuda_quant_gemm): each product is checked against an oracle that rounds the weight and the
/// tokens to BF16 the way the route does, which ggml's kernel (int8 activations a block) cannot match, so a route that
/// silently ran on ggml's kernel fails here, and against the exact product. Also the F32 reference product
/// (TS_H3_CUDA_F32_PRODUCTS' form for a quantized weight, tsg_cuda_quant_gemm_f32) against the exact product, and the
/// SwiGLU a wide product reads through its own narrowing (one node in place of GLU then the product, the same bits).
/// Weights are random blocks decoded here independently of ggml (dequantize_row_q5_K, _q6_K, _q4_K, _q8_0's layouts).
/// </summary>
public sealed class GraphWideQuantRouteTests(ITestOutputHelper output)
{
    private const int Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14;   // ggml_type

    // ================================================================ weights

    /// <summary>Random Q5_K blocks for a [inRows, outRows] weight (ggml's block_q5_K: half d, half dmin, 12 bytes of 6-bit
    /// scales and mins, 32 bytes of fifth bits, 128 bytes of nibbles) and their values, as ggml's dequantize_row_q5_K reads
    /// them (the multiply and the subtraction each rounded; <paramref name="fused"/>: as one fused multiply-add, which is
    /// what a CUDA compiler makes of the same expression).</summary>
    private static (byte[] Bytes, float[] Values) Q5K(Random rng, int inRows, int outRows, bool fused = false)
    {
        const int Qk = 256, Block = 176;
        int blocks = inRows / Qk * outRows;
        var bytes = new byte[blocks * Block];
        var values = new float[inRows * outRows];
        static (int D, int M) ScaleMin(int j, byte[] q, int at)
            => j < 4 ? (q[at + j] & 63, q[at + j + 4] & 63)
                     : ((q[at + j + 4] & 0xF) | ((q[at + j - 4] >> 6) << 4), (q[at + j + 4] >> 4) | ((q[at + j] >> 6) << 4));
        float Value(float scale, int quant, float min) => fused ? MathF.FusedMultiplyAdd(scale, quant, -min) : scale * quant - min;
        for (int b = 0; b < blocks; b++)
        {
            int at = b * Block;
            Half d = (Half)(0.002f + 0.002f * (float)rng.NextDouble()), dmin = (Half)(0.001f * (float)rng.NextDouble());
            BitConverter.TryWriteBytes(bytes.AsSpan(at), BitConverter.HalfToUInt16Bits(d));
            BitConverter.TryWriteBytes(bytes.AsSpan(at + 2), BitConverter.HalfToUInt16Bits(dmin));
            for (int i = 4; i < Block; i++) bytes[at + i] = (byte)rng.Next(256);
            int y = b * Qk, scales = at + 4, qh = at + 16, ql = at + 48, s = 0;
            int u1 = 1, u2 = 2;
            for (int j = 0; j < Qk; j += 64, ql += 32, s += 2, u1 <<= 2, u2 <<= 2)
            {
                var (sc1, m1) = ScaleMin(s, bytes, scales);
                var (sc2, m2) = ScaleMin(s + 1, bytes, scales);
                float d1 = (float)d * sc1, mm1 = (float)dmin * m1, d2 = (float)d * sc2, mm2 = (float)dmin * m2;
                for (int l = 0; l < 32; l++) values[y++] = Value(d1, (bytes[ql + l] & 0xF) + ((bytes[qh + l] & u1) != 0 ? 16 : 0), mm1);
                for (int l = 0; l < 32; l++) values[y++] = Value(d2, (bytes[ql + l] >> 4) + ((bytes[qh + l] & u2) != 0 ? 16 : 0), mm2);
            }
        }
        return (bytes, values);
    }

    /// <summary>Q4_K blocks (<see cref="GraphDitServedRegionTests.Q4K"/>'s) with their values as one fused multiply-add
    /// each when <paramref name="fused"/>.</summary>
    private static (byte[] Bytes, float[] Values) Q4K(Random rng, int inRows, int outRows, bool fused)
    {
        var (bytes, values) = GraphDitServedRegionTests.Q4K(rng, inRows, outRows);
        if (!fused) return (bytes, values);
        const int Qk = 256, Block = 144;
        static (int D, int M) ScaleMin(int j, byte[] q, int at)
            => j < 4 ? (q[at + j] & 63, q[at + j + 4] & 63)
                     : ((q[at + j + 4] & 0xF) | ((q[at + j - 4] >> 6) << 4), (q[at + j + 4] >> 4) | ((q[at + j] >> 6) << 4));
        for (int b = 0; b < bytes.Length / Block; b++)
        {
            int at = b * Block;
            float d = (float)BitConverter.UInt16BitsToHalf(BitConverter.ToUInt16(bytes, at)), dmin = (float)BitConverter.UInt16BitsToHalf(BitConverter.ToUInt16(bytes, at + 2));
            int y = b * Qk, q = at + 16, scales = at + 4, s = 0;
            for (int j = 0; j < Qk; j += 64, q += 32, s += 2)
            {
                var (sc1, m1) = ScaleMin(s, bytes, scales);
                var (sc2, m2) = ScaleMin(s + 1, bytes, scales);
                float d1 = d * sc1, mm1 = dmin * m1, d2 = d * sc2, mm2 = dmin * m2;
                for (int l = 0; l < 32; l++) values[y++] = MathF.FusedMultiplyAdd(d1, bytes[q + l] & 0xF, -mm1);
                for (int l = 0; l < 32; l++) values[y++] = MathF.FusedMultiplyAdd(d2, bytes[q + l] >> 4, -mm2);
            }
        }
        return (bytes, values);
    }

    /// <summary>Random Q8_0 blocks (ggml's block_q8_0: half d, 32 int8) and their values.</summary>
    private static (byte[] Bytes, float[] Values) Q80(Random rng, int inRows, int outRows)
    {
        const int Qk = 32, Block = 34;
        int blocks = inRows / Qk * outRows;
        var bytes = new byte[blocks * Block];
        var values = new float[inRows * outRows];
        for (int b = 0; b < blocks; b++)
        {
            int at = b * Block;
            Half d = (Half)(0.001f + 0.001f * (float)rng.NextDouble());
            BitConverter.TryWriteBytes(bytes.AsSpan(at), BitConverter.HalfToUInt16Bits(d));
            for (int i = 0; i < Qk; i++)
            {
                bytes[at + 2 + i] = (byte)rng.Next(256);
                values[b * Qk + i] = (float)d * (sbyte)bytes[at + 2 + i];
            }
        }
        return (bytes, values);
    }

    private static (byte[] Bytes, float[] Values) Weight(int type, Random rng, int inRows, int outRows, bool fused = false) => type switch
    {
        Q4_K => Q4K(rng, inRows, outRows, fused),
        Q5_K => Q5K(rng, inRows, outRows, fused),
        Q6_K => GraphDitServedRegionTests.Q6K(rng, inRows, outRows),   // two multiplies: nothing to fuse
        Q8_0 => Q80(rng, inRows, outRows),
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };

    // ================================================================ oracles

    private static float[] Random(Random rng, long n, float scale = 1f)
        => Enumerable.Range(0, checked((int)n)).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();

    private static float Bf16(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
    }

    /// <summary>y [rows, outRows] = w [outRows, inRows] x [rows, inRows], summed in double.</summary>
    private static double[] Product(float[] w, float[] x, int inRows, int outRows, int rows)
    {
        var y = new double[(long)outRows * rows];
        System.Threading.Tasks.Parallel.For(0, rows, r =>
        {
            for (int o = 0; o < outRows; o++)
            {
                double s = 0;
                for (int i = 0; i < inRows; i++) s += (double)w[(long)o * inRows + i] * x[(long)r * inRows + i];
                y[(long)r * outRows + o] = s;
            }
        });
        return y;
    }

    /// <summary>The root-mean-square difference of two results over the root-mean-square of <paramref name="want"/>.</summary>
    private static double Rms(float[] got, double[] want)
    {
        double d = 0, n = 0;
        for (int i = 0; i < want.Length; i++)
        {
            d += (got[i] - want[i]) * (got[i] - want[i]);
            n += want[i] * want[i];
        }
        return Math.Sqrt(d / n);
    }

    private static double Rms(double[] a, double[] b) => Rms(a.Select(v => (float)v).ToArray(), b);

    // ================================================================ programs

    private sealed class Run : IDisposable
    {
        private readonly List<GCHandle> _pins = new();
        private readonly List<IntPtr> _weights = new();
        public readonly GraphProgramBuilder G = new(record: true);
        private readonly List<int> _nodes = new();
        private readonly List<IntPtr> _data = new();
        private readonly List<long> _bytes = new();

        /// <summary><paramref name="profile"/> null: a narrow program (ggml's kernels as they are).</summary>
        public Run(GraphWideTokenProfile profile)
        {
            if (profile != null) G.MarkWideTokenProducts(profile);
        }

        private IntPtr Pin(Array values)
        {
            GCHandle h = GCHandle.Alloc(values, GCHandleType.Pinned);
            _pins.Add(h);
            return h.AddrOfPinnedObject();
        }

        public int Input(float[] values, params long[] ne)
        {
            int node = G.Leaf(GraphLeafRole.Input, GraphFormat.F32, ne, IntPtr.Zero, values.Length * 4L);
            _nodes.Add(node);
            _data.Add(Pin(values));
            _bytes.Add(values.Length * 4L);
            return node;
        }

        public int Weight(int format, byte[] raw, params long[] ne)
        {
            IntPtr data = Pin(raw);
            _weights.Add(data);
            return G.Leaf(GraphLeafRole.Weight, format, ne, data, raw.LongLength);
        }

        public float[] Compute(int outputNode, long count, out GraphPlanCensus census)
        {
            G.Output(outputNode, count);
            GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Cuda).Compile(G.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run(_nodes.ToArray(), _data.ToArray(), _bytes.ToArray()), plan.LastError);
            float[] first = (float[])plan.Outputs[0].Clone();
            // A replay of the plan computes the same values.
            Assert.True(plan.Run(_nodes.ToArray(), _data.ToArray(), _bytes.ToArray()), plan.LastError);
            Assert.Equal(first, plan.Outputs[0]);
            census = ((IGraphPlanCensus)plan).Census ?? throw new InvalidOperationException("the plan has no census after its runs");
            return first;
        }

        /// <summary>A weight's device copy is keyed by the address of its host bytes and outlives the plan: dropped before the
        /// pin is freed (<see cref="GraphDitServedRegionTests"/>'s Program.Dispose).</summary>
        public void Dispose()
        {
            foreach (IntPtr data in _weights) GgmlGraphExecutor.For(GgmlBackendType.Cuda).Invalidate(data);
            foreach (GCHandle h in _pins) h.Free();
        }
    }

    /// <summary>Routes that take every type from few rows, and routes that take Q4_K alone: registered once a process (a
    /// profile lowers one way).</summary>
    private static readonly GraphWideTokenProfile s_all = GgmlWideTokenLowering.Register(
        new GraphWideTokenProfile("test/wide-quant-routes/all"),
        new GgmlWideTokenRoutes(MinRows: 64, Q6K: true, StridedAttention: false, FloatWeightsOnGgml: true, Q5K: true));

    private static readonly GraphWideTokenProfile s_q4kOnly = GgmlWideTokenLowering.Register(
        new GraphWideTokenProfile("test/wide-quant-routes/q4k-only"),
        new GgmlWideTokenRoutes(MinRows: 64, Q6K: false, StridedAttention: false, FloatWeightsOnGgml: true));

    private static float[] ProductOn(GraphWideTokenProfile profile, int type, byte[] w, float[] x, int inRows, int outRows, int rows,
        out GraphPlanCensus census)
    {
        using var p = new Run(profile);
        int y = p.G.Op(GraphOp.MulMat, p.Weight(type, w, inRows, outRows), p.Input(x, inRows, rows));
        return p.Compute(y, (long)outRows * rows, out census);
    }

    // ================================================================ the routes

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q4_K)]
    [InlineData(Q5_K)]
    [InlineData(Q6_K)]
    public void AWideProductOnTheRoutesIsTheBf16Product(int type)
    {
        const int inRows = 512, outRows = 96, rows = 300;
        var rng = new Random(4100 + type);
        var (wq, wv) = Weight(type, rng, inRows, outRows);
        float[] x = Random(rng, (long)inRows * rows, 3f);
        double[] exact = Product(wv, x, inRows, outRows, rows);
        // The route's arithmetic: the dequantized weight and the tokens each rounded to BF16 once, then exact sums. The weight
        // as the device computes it: with a fused multiply-add where ggml's expression has one, else as written.
        float[] xb = x.Select(Bf16).ToArray();
        double[] RouteOracle(bool fused) => Product(Weight(type, new Random(4100 + type), inRows, outRows, fused).Values.Select(Bf16).ToArray(), xb, inRows, outRows, rows);
        double[] plain = RouteOracle(false), fusedOracle = RouteOracle(true);

        float[] route = ProductOn(s_all, type, wq, x, inRows, outRows, rows, out _);
        float[] ggml = ProductOn(null, type, wq, x, inRows, outRows, rows, out _);
        float[] probe = GgmlCudaWideProducts.RouteProductForTests(type, inRows, outRows, rows, wq, x);

        double rounding = Math.Min(Rms(plain, exact), Rms(fusedOracle, exact));        // what BF16 operands cost
        double routeApart = Math.Min(Rms(route, plain), Rms(route, fusedOracle));       // the route against its own arithmetic
        double ggmlApart = Math.Min(Rms(ggml, plain), Rms(ggml, fusedOracle));          // ggml's kernel against the route's arithmetic
        output.WriteLine($"type {type}: BF16 rounding {rounding:E3} of the exact product; route vs its oracle {routeApart:E3}; " +
                         $"ggml's kernel vs that oracle {ggmlApart:E3}; route vs exact {Rms(route, exact):E3}, ggml vs exact {Rms(ggml, exact):E3}");
        Assert.All(route, v => Assert.True(float.IsFinite(v)));
        // The route computes its oracle up to F32 accumulation (and the rare weight a 1-ulp F32 difference rounds the other way).
        Assert.True(routeApart <= 0.05 * rounding, $"the route is {routeApart:E3} from the BF16 product, whose rounding is {rounding:E3}");
        // ggml's own kernel rounds otherwise (the tokens to int8 a block): were the route not taken, this is what it would compute.
        Assert.True(ggmlApart >= 0.5 * rounding, $"ggml's kernel is only {ggmlApart:E3} from the BF16 product ({rounding:E3}): the arms do not tell the route");
        // Both are the product within their roundings.
        Assert.True(Rms(route, exact) <= 5e-3 && Rms(ggml, exact) <= 2e-2);
        // The probe (the kernel on host data) is the graph's product, bit for bit.
        Assert.Equal(route, probe);
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q5_K)]
    [InlineData(Q6_K)]
    public void RoutesThatDoNotListATypeLeaveItToGgml(int type)
    {
        // Q5_K and Q6_K take the route only where the family's routes list them; a profile that lists neither computes
        // ggml's product for them, bit for bit, as a narrow program does.
        const int inRows = 256, outRows = 64, rows = 200;
        var rng = new Random(4200 + type);
        var (wq, _) = Weight(type, rng, inRows, outRows);
        float[] x = Random(rng, (long)inRows * rows, 3f);
        float[] narrow = ProductOn(null, type, wq, x, inRows, outRows, rows, out _);
        float[] unlisted = ProductOn(s_q4kOnly, type, wq, x, inRows, outRows, rows, out _);
        float[] listed = ProductOn(s_all, type, wq, x, inRows, outRows, rows, out _);
        Assert.Equal(narrow, unlisted);
        Assert.NotEqual(narrow, listed);
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q4_K)]
    [InlineData(Q5_K)]
    [InlineData(Q6_K)]
    public void AWideProgramDropsAPowerOfTwoGuardAroundAProductItsRoutesTake(int type)
    {
        // MiniMax-H3's q8_1 overflow guard (x / 1024, product, * 1024) around a product the program's own routes take: the
        // guard pair goes (BF16 keeps F32's exponents), so the guarded program computes the unguarded one's bytes; where the
        // routes do not list the type, the guard stays around ggml's product.
        const int inRows = 256, outRows = 128, rows = 300;
        var rng = new Random(4300 + type);
        var (wq, _) = Weight(type, rng, inRows, outRows);
        float[] x = Random(rng, (long)inRows * rows, 4f);
        (float[] Values, long Kernels) Compute(GraphWideTokenProfile profile, bool guard)
        {
            using var p = new Run(profile);
            int xn = p.Input(x, inRows, rows), w = p.Weight(type, wq, inRows, outRows);
            int y = guard
                ? p.G.Op(GraphOp.Scale, stackalloc[] { p.G.Op(GraphOp.MulMat, w, p.G.Op(GraphOp.Scale, stackalloc[] { xn }, default, stackalloc[] { 1f / 1024f })) },
                    default, stackalloc[] { 1024f })
                : p.G.Op(GraphOp.MulMat, w, xn);
            float[] values = p.Compute(y, (long)outRows * rows, out GraphPlanCensus census);
            return (values, census.Kernels);
        }
        var (plain, plainKernels) = Compute(s_all, guard: false);
        var (guarded, guardedKernels) = Compute(s_all, guard: true);
        Assert.Equal(plain, guarded);
        Assert.Equal(plainKernels, guardedKernels);   // the two scale passes are not in the graph
        if (type != Q4_K)
        {
            var (_, unlistedPlain) = Compute(s_q4kOnly, guard: false);
            var (_, unlistedGuarded) = Compute(s_q4kOnly, guard: true);
            Assert.Equal(unlistedPlain + 2, unlistedGuarded);   // ggml's kernel keeps its guard
        }
    }

    // ================================================================ the F32 reference product

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q8_0)]
    [InlineData(Q4_K)]
    [InlineData(Q5_K)]
    [InlineData(Q6_K)]
    public void TheF32ReferenceProductIsTheExactProduct(int type)
    {
        const int inRows = 512, outRows = 96, rows = 300;
        var rng = new Random(4400 + type);
        var (wq, wv) = Weight(type, rng, inRows, outRows);
        float[] x = Random(rng, (long)inRows * rows, 3f);
        double[] exact = Product(wv, x, inRows, outRows, rows);
        double[] exactFused = Product(Weight(type, new Random(4400 + type), inRows, outRows, fused: true).Values, x, inRows, outRows, rows);
        float[] reference = GgmlCudaWideProducts.ReferenceProductForTests(type, inRows, outRows, rows, wq, x);
        double apart = Math.Min(Rms(reference, exact), Rms(reference, exactFused));
        output.WriteLine($"type {type}: F32 reference vs the exact product {apart:E3}");
        // F32 weights and tokens, F32 sums of 512 terms: the accumulation's rounding alone.
        Assert.True(apart <= 2e-6, $"the F32 reference product is {apart:E3} from the exact product");
        if (type == Q8_0) return;   // no cuBLAS BF16 route of its own
        float[] route = GgmlCudaWideProducts.RouteProductForTests(type, inRows, outRows, rows, wq, x);
        double routeApart = Math.Min(Rms(route, exact), Rms(route, exactFused));
        Assert.True(apart * 50 <= routeApart, $"the reference ({apart:E3}) is not clearly nearer the exact product than the BF16 route ({routeApart:E3})");
    }

    // ================================================================ SwiGLU in the product's narrowing

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q4_K)]
    [InlineData(Q5_K)]
    [InlineData(Q6_K)]
    public void AWideProductReadsASwigluInItsNarrowing(int type)
    {
        // An MLP's down projection over ggml_swiglu of its up projection's [gate | value] rows: where the routes take the
        // product, one node computes it (the GEMM reads the SwiGLU as it narrows its input) and the GLU node is gone; the
        // values are those of the GLU then the product, bit for bit.
        const int inRows = 256, outRows = 128, rows = 300;
        var rng = new Random(4500 + type);
        var (wq, wv) = Weight(type, rng, inRows, outRows);
        float[] gv = Random(rng, 2L * inRows * rows, 3f);
        (float[] Values, long Kernels) Fused(GraphWideTokenProfile profile)
        {
            using var p = new Run(profile);
            int y = p.G.Op(GraphOp.MulMat, p.Weight(type, wq, inRows, outRows), p.G.Op(GraphOp.Swiglu, p.Input(gv, 2 * inRows, rows)));
            float[] values = p.Compute(y, (long)outRows * rows, out GraphPlanCensus census);
            return (values, census.Kernels);
        }
        // The two steps apart: the device's own SwiGLU read back, then the product of those values on the same routes.
        float[] activated;
        using (var p = new Run(s_all))
            activated = p.Compute(p.G.Op(GraphOp.Swiglu, p.Input(gv, 2 * inRows, rows)), (long)inRows * rows, out _);
        float[] apartSteps = ProductOn(s_all, type, wq, activated, inRows, outRows, rows, out GraphPlanCensus productCensus);

        var (fused, fusedKernels) = Fused(s_all);
        Assert.Equal(apartSteps, fused);
        Assert.Equal(productCensus.Kernels, fusedKernels);   // one kernel node: no GLU beside the product

        // Without the route (a narrow program) the GLU stays, and the product is ggml's.
        using var narrow = new Run(null);
        int yn = narrow.G.Op(GraphOp.MulMat, narrow.Weight(type, wq, inRows, outRows), narrow.G.Op(GraphOp.Swiglu, narrow.Input(gv, 2 * inRows, rows)));
        float[] reference = narrow.Compute(yn, (long)outRows * rows, out GraphPlanCensus narrowCensus);
        Assert.Equal(fusedKernels + 1, narrowCensus.Kernels);

        // And both are the product of the SwiGLU, within their roundings.
        var act = new float[inRows * rows];
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < inRows; j++)
            {
                double gate = gv[r * 2 * inRows + j];
                act[r * inRows + j] = (float)(gate / (1 + Math.Exp(-gate)) * gv[r * 2 * inRows + inRows + j]);
            }
        double[] exact = Product(wv, act, inRows, outRows, rows);
        output.WriteLine($"type {type}: fused vs exact {Rms(fused, exact):E3}, ggml (GLU, its own product) vs exact {Rms(reference, exact):E3}");
        Assert.True(Rms(fused, exact) <= 5e-3 && Rms(reference, exact) <= 2e-2);
    }

    // ================================================================ a gated residual written as ops

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public void AWideProgramsGatedResidualOpsAreOneNodeWithTheOpsBits(bool updateFirst)
    {
        // base + update * gate, gate one vector for every row (a shared AdaLN's gate: Qwen-Image-2.1's blocks): in a wide
        // program on ggml_cuda the MUL and the ADD are one segment node, whose kernel rounds the multiply and the add each on
        // its own: the narrow program's bits (ggml's MUL then ADD), one kernel fewer.
        const int hidden = 384, rows = 700;
        var rng = new Random(4600);
        float[] bas = Random(rng, (long)hidden * rows, 5f), update = Random(rng, (long)hidden * rows, 5f), gate = Random(rng, hidden, 1f);
        (float[] Values, long Kernels) Compute(GraphWideTokenProfile profile)
        {
            using var p = new Run(profile);
            int bn = p.Input(bas, hidden, rows), un = p.Input(update, hidden, rows), gn = p.Input(gate, hidden, 1);
            int gated = p.G.Op(GraphOp.Mul, un, gn);
            int y = updateFirst ? p.G.Op(GraphOp.Add, gated, bn) : p.G.Op(GraphOp.Add, bn, gated);
            float[] values = p.Compute(y, (long)hidden * rows, out GraphPlanCensus census);
            return (values, census.Kernels);
        }
        var (narrow, narrowKernels) = Compute(null);
        var (wide, wideKernels) = Compute(s_all);
        Assert.Equal(narrow, wide);
        Assert.Equal(narrowKernels - 1, wideKernels);
        // The ops' values: each product and each sum rounded to F32 once.
        for (int i = 0; i < narrow.Length; i += 997)
            Assert.Equal(bas[i] + update[i] * gate[i % hidden], narrow[i]);
    }
}
