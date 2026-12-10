// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.MLX;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// MLX's batched routed-expert products over IQ2_XXS, IQ2_S and IQ3_S stacks (the gate/up and down experts of unsloth's UD
/// IQ2_XXS quants; IQ2_S and IQ3_S had no batched kernel, so each decode layer routed on the host and ran its K down products
/// one at a time). Each row of the batched product is the chosen expert's own matrix-vector product, bit for bit: the same dot
/// helper and the same lane order and simdgroup sum as the per-weight kernel, at the expert's offset in the stack; the fused
/// gate/up kernel is silu(gate) * up of those products.
/// </summary>
public sealed class MlxMoeBatchedKernelTests
{
    /// <summary>Quantized blocks in page-aligned native memory (MLX may wrap them without a copy), whose cached MLX copies
    /// are released with the buffer: the cache is keyed by address.</summary>
    private sealed unsafe class Blocks : IDisposable
    {
        private readonly MlxAllocator _allocator;
        private readonly List<IntPtr> _keys = new();
        public IntPtr Data { get; }
        public long Bytes { get; }

        public Blocks(MlxAllocator allocator, byte[] bytes)
        {
            _allocator = allocator;
            Bytes = bytes.LongLength;
            Data = (IntPtr)NativeMemory.AlignedAlloc((nuint)bytes.Length, 16384);
            Marshal.Copy(bytes, 0, Data, bytes.Length);
        }

        /// <summary>The address <paramref name="offset"/> bytes in, as a cache key released on dispose.</summary>
        public IntPtr At(long offset)
        {
            IntPtr key = Data + (nint)offset;
            _keys.Add(key);
            return key;
        }

        public void Dispose()
        {
            foreach (IntPtr key in _keys) MlxQuantizedOps.ReleaseQuantizedWeight(_allocator, key);
            NativeMemory.AlignedFree((void*)Data);
        }
    }

    private static byte[] RandomStack(int ggmlType, int experts, int outDim, int inDim, Random random)
    {
        var values = new float[experts * outDim * inDim];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return Dsv41SyntheticModelBuilder.Encode(ggmlType, values, inDim);
    }

    private sealed record ExpertStack(int Format, long Ne0, long Ne1, long Ne2, IntPtr Data, long Bytes) : IGraphExpertWeights
    {
        public IntPtr CacheKey => Data;

        public IGraphWeight Expert(int index)
        {
            long bytes = Bytes / Ne2;
            return this with { Ne2 = 1, Data = Data + (nint)(index * bytes), Bytes = bytes };
        }
    }

    [MlxTheory]
    [InlineData(16, false)]   // IQ2_XXS (the UD quants' gate / up experts), one input row shared by the experts
    [InlineData(16, true)]    // input row k for expert k (down)
    [InlineData(22, false)]   // IQ2_S
    [InlineData(22, true)]
    [InlineData(21, false)]   // IQ3_S
    [InlineData(21, true)]
    public void BatchedExpertsAreEachExpertsOwnProduct(int ggmlType, bool rowed)
    {
        const int experts = 5, inDim = 512, outDim = 72;
        int[] chosen = { 3, 1, 4, 3 };
        int k = chosen.Length;
        var random = new Random(ggmlType * 31 + (rowed ? 1 : 0));
        byte[] stack = RandomStack(ggmlType, experts, outDim, inDim, random);
        long expertBytes = stack.LongLength / experts;
        var x = new float[(rowed ? k : 1) * inDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() * 4 - 2);

        using var allocator = new MlxAllocator();
        using var blocks = new Blocks(allocator, stack);
        Assert.True(MlxQuantizedOps.SupportsBatchedMoeMatmul(ggmlType));
        using var input = new Tensor(allocator, DType.Float32, rowed ? k : 1, inDim);
        input.SetElementsAsFloat(x);
        using var ids = new Tensor(allocator, DType.Int32, k);
        ids.SetElementsAsInt(chosen);
        using var batched = new Tensor(allocator, DType.Float32, k, outDim);
        IntPtr stackKey = blocks.At(0);
        Assert.True(MlxQuantizedOps.TryMoeMatmulBatched(batched, input, ids, stackKey, blocks.Data, ggmlType, inDim, outDim, experts,
            blocks.Bytes, sharedInput: !rowed));
        float[] actual = batched.GetElementsAsFloat(k * outDim);

        for (int j = 0; j < k; j++)
        {
            // Expert 0 is not chosen: its address is the stack's key, cached with the stack's extent.
            IntPtr expert = blocks.At(chosen[j] * expertBytes);
            var row = new Tensor(allocator, DType.Float32, 1, inDim);
            row.SetElementsAsFloat(x.AsSpan((rowed ? j : 0) * inDim, inDim).ToArray());
            using (row)
            using (var single = new Tensor(allocator, DType.Float32, 1, outDim))
            {
                Assert.True(MlxQuantizedOps.TryAddmmQuantizedToFloat32(single, row, expert, expert, ggmlType, inDim, outDim, expertBytes));
                float[] expected = single.GetElementsAsFloat(outDim);
                for (int c = 0; c < outDim; c++)
                    Assert.True(BitConverter.SingleToInt32Bits(expected[c]) == BitConverter.SingleToInt32Bits(actual[j * outDim + c]),
                        $"type {ggmlType} rowed {rowed}: row {j} (expert {chosen[j]}) column {c}: batched {actual[j * outDim + c]:R} vs {expected[c]:R}");
            }
        }
    }

    /// <summary>
    /// Experts in MLX's own layouts (Q4_0, Q8_0, Q4_K repacked to affine groups) run from ONE device copy of their stack: a
    /// decode row's routes as one gather_qmm (F16 activations, so the stack's F16 scales are not widened at every call), a
    /// prompt's expert products as slices of the stack. The stack is used only once the loader made it resident; each route of
    /// the gathered product is its expert's slice product within the F16 activations' rounding, for the shared input row and
    /// for a row a route.
    /// </summary>
    [MlxTheory]
    [InlineData(2)]
    [InlineData(8)]
    [InlineData(12)]
    public void GatheredExpertsAreEachExpertsSliceOfTheOneStackCopy(int ggmlType)
    {
        const int experts = 6, inDim = 512, outDim = 48;
        int[] chosen = { 5, 2, 0, 2 };
        int k = chosen.Length;
        var random = new Random(ggmlType * 101);
        byte[] stack = RandomStack(ggmlType, experts, outDim, inDim, random);
        var x = new float[k * inDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() * 2 - 1);

        using var allocator = new MlxAllocator();
        using var blocks = new Blocks(allocator, stack);
        IntPtr key = blocks.At(0);
        Assert.True(MlxQuantizedOps.IsStackedExpertFormat(ggmlType));
        Assert.False(MlxQuantizedOps.HasResidentExpertStack(allocator, key, ggmlType, inDim, outDim, experts));
        using var ids = new Tensor(allocator, DType.Int32, k);
        ids.SetElementsAsInt(chosen);
        using var shared = new Tensor(allocator, DType.Float32, 1, inDim);
        shared.SetElementsAsFloat(x.AsSpan(0, inDim).ToArray());
        using (var notYet = new Tensor(allocator, DType.Float32, k, outDim))
            Assert.False(MlxQuantizedOps.TryGatherExpertMatmul(notYet, shared, null, ids, key, blocks.Data, ggmlType, inDim, outDim, experts, blocks.Bytes));

        MlxQuantizedOps.PreloadQuantizedWeight(allocator, key, blocks.Data, ggmlType, inDim, (long)experts * outDim, blocks.Bytes);
        Assert.True(MlxQuantizedOps.HasResidentExpertStack(allocator, key, ggmlType, inDim, outDim, experts));
        using var rows = new Tensor(allocator, DType.Float32, k, inDim);
        rows.SetElementsAsFloat(x);
        using var routeRows = new Tensor(allocator, DType.Int32, k);
        routeRows.SetElementsAsInt(new[] { 0, 1, 2, 3 });
        foreach (bool rowed in new[] { false, true })
        {
            using var gathered = new Tensor(allocator, DType.Float32, k, outDim);
            Assert.True(MlxQuantizedOps.TryGatherExpertMatmul(gathered, rowed ? rows : shared, rowed ? routeRows : null, ids, key, blocks.Data,
                ggmlType, inDim, outDim, experts, blocks.Bytes));
            float[] actual = gathered.GetElementsAsFloat(k * outDim);
            for (int j = 0; j < k; j++)
            {
                using var row = new Tensor(allocator, DType.Float32, 1, inDim);
                row.SetElementsAsFloat(x.AsSpan((rowed ? j : 0) * inDim, inDim).ToArray());
                using var single = new Tensor(allocator, DType.Float32, 1, outDim);
                Assert.True(MlxQuantizedOps.TryAddmmStackedExpert(single, row, key, blocks.Data, ggmlType, inDim, outDim, experts,
                    blocks.Bytes, chosen[j]));
                float[] expected = single.GetElementsAsFloat(outDim);
                double norm = 0, diff = 0;
                for (int c = 0; c < outDim; c++)
                {
                    norm += expected[c] * (double)expected[c];
                    diff += (actual[j * outDim + c] - expected[c]) * (double)(actual[j * outDim + c] - expected[c]);
                }
                double rel = Math.Sqrt(diff / Math.Max(norm, 1e-30));
                Assert.True(rel <= 2e-3, $"type {ggmlType} rowed {rowed}: route {j} (expert {chosen[j]}) relL2 {rel:E3} against its slice product");
            }
        }
    }

    [MlxTheory]
    [InlineData(2, 17)]
    [InlineData(8, 64)]
    [InlineData(12, 512)]
    public void SortedGatheredPromptRoutesMatchGroupedExpertProducts(int ggmlType, int rows)
    {
        const int experts = 11, inDim = 512, outDim = 128, k = 8;
        int routes = rows * k;
        var random = new Random(ggmlType * 71 + rows);
        byte[] stack = RandomStack(ggmlType, experts, outDim, inDim, random);
        int[] ids = Enumerable.Range(0, routes).Select(i => i % 13 == 0 ? 10 : i % 3 == 0 ? 0 : (i * 7) % experts).ToArray();
        int[] order = Enumerable.Range(0, routes).OrderBy(i => ids[i]).ToArray();
        float[] samples = Enumerable.Range(0, rows * inDim).Select(_ => (random.NextSingle() - .5f) * 2).ToArray();
        using var allocator = new MlxAllocator();
        using var bytes = new Blocks(allocator, stack);
        nint key = bytes.At(0);
        MlxQuantizedOps.PreloadQuantizedWeight(allocator, key, bytes.Data, ggmlType, inDim, (long)experts * outDim, bytes.Bytes);
        using var input = new Tensor(allocator, DType.Float32, rows, inDim);
        input.SetElementsAsFloat(samples);
        using var sortedIds = new Tensor(allocator, DType.Int32, routes);
        sortedIds.SetElementsAsInt(order.Select(i => ids[i]).ToArray());
        using var sourceRows = new Tensor(allocator, DType.Int32, routes);
        sourceRows.SetElementsAsInt(order.Select(i => i / k).ToArray());
        using var routed = Ops.IndexSelect(null, input, sourceRows);
        using var result = new Tensor(allocator, DType.Float32, routes, outDim);
        Assert.True(MlxQuantizedOps.TryGatherExpertMatmul(result, routed, null, sortedIds, key, bytes.Data,
            ggmlType, inDim, outDim, experts, bytes.Bytes, sortedIndices: true));
        float[] actual = result.GetElementsAsFloat(routes * outDim);
        int first = 0;
        foreach (var group in order.GroupBy(i => ids[i]))
        {
            int count = group.Count();
            using var members = new Tensor(allocator, DType.Int32, count);
            members.SetElementsAsInt(group.Select(i => i / k).ToArray());
            using var selectedInput = Ops.IndexSelect(null, input, members);
            using var expectedProduct = new Tensor(allocator, DType.Float32, count, outDim);
            Assert.True(MlxQuantizedOps.TryAddmmStackedExpert(expectedProduct, selectedInput, key, bytes.Data,
                ggmlType, inDim, outDim, experts, bytes.Bytes, group.Key));
            float[] expected = expectedProduct.GetElementsAsFloat(count * outDim);
            double norm = 0, error = 0;
            for (int i = 0; i < expected.Length; ++i)
            {
                double delta = actual[first * outDim + i] - expected[i];
                error += delta * delta;
                norm += (double)expected[i] * expected[i];
            }
            Assert.InRange(Math.Sqrt(error / Math.Max(norm, 1e-30)), 0, 2e-3);
            first += count;
        }
        Assert.Equal(routes, first);
    }

    [MlxFact]
    public void SortedPromptExpertsMatchTheGroupedRegionWithSkewedRoutesAndTies()
    {
        const int rows = 48, hidden = 512, intermediate = 256, experts = 7, k = 3;
        var random = new Random(8127);
        using var allocator = new MlxAllocator();
        using var gate = new Blocks(allocator, RandomStack(12, experts, intermediate, hidden, random));
        using var up = new Blocks(allocator, RandomStack(8, experts, intermediate, hidden, random));
        using var down = new Blocks(allocator, RandomStack(2, experts, hidden, intermediate, random));
        using var input = new Tensor(allocator, DType.Float32, rows, hidden);
        using var router = new Tensor(allocator, DType.Float32, rows, experts);
        input.SetElementsAsFloat(Enumerable.Range(0, rows * hidden).Select(_ => random.NextSingle() - 0.5f).ToArray());
        var logits = new float[rows * experts];
        Array.Fill(logits, -9f);
        for (int row = 0; row < rows; row++)
        {
            int offset = row * experts;
            int winner = row % 5 == 0 ? 6 : 1, tied = 2 + row % 3;
            logits[offset + winner] = 2f + row % 7 * 0.125f;
            // Three experts tie for two remaining slots. The lower IDs must win the cutoff.
            logits[offset] = logits[offset + tied] = logits[offset + tied + 1] = 0.75f;
        }
        router.SetElementsAsFloat(logits);

        var graph = new GraphProgramBuilder(record: true);
        int a = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [hidden, rows], IntPtr.Zero, rows * hidden * sizeof(float));
        int scores = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [experts, rows], IntPtr.Zero, rows * experts * sizeof(float));
        int g = Stack(gate, 12, hidden, intermediate), u = Stack(up, 8, hidden, intermediate), d = Stack(down, 2, intermediate, hidden);
        graph.BeginFused(GraphFusion.RoutedExperts, [a, scores, g, u, d], [k, 1]);
        int probabilities = graph.Op(GraphOp.SoftMaxExt, scores);
        int chosen = graph.Op(GraphOp.TopK, [probabilities], [k]);
        int picked = graph.Op(GraphOp.GetRows, graph.Op(GraphOp.Reshape, [probabilities], [1, experts, rows]), chosen);
        picked = graph.Op(GraphOp.Reshape, [picked], [k, rows]);
        int weights = graph.Op(GraphOp.Reshape, [graph.Op(GraphOp.Div, picked, graph.Op(GraphOp.SumRows, picked))], [1, k, rows]);
        int operands = graph.Op(GraphOp.Reshape, [a], [hidden, 1, rows]);
        int silu = graph.Op(GraphOp.SwigluSplit, graph.Op(GraphOp.MulMatId, [g, operands, chosen]), graph.Op(GraphOp.MulMatId, [u, operands, chosen]));
        int weighted = graph.Op(GraphOp.Mul, graph.Op(GraphOp.MulMatId, [d, silu, chosen]), weights);
        int sum = Slice(0);
        for (int slot = 1; slot < k; slot++) sum = graph.Op(GraphOp.Add, sum, Slice(slot));
        int result = graph.Op(GraphOp.Reshape, [graph.Op(GraphOp.Cont, sum)], [hidden, rows]);
        graph.EndFused([result]);
        graph.Output(result, rows * hidden);
        GraphProgram program = graph.ToProgram(replayable: false, reorder: false);

        using var environment = new EnvScope();
        int previousHalfMinRows = MlxQuantizedOps.HalfMatmulMinRows;
        try
        {
            MlxQuantizedOps.HalfMatmulMinRows = 1;
            float[] expected = Run("0", usedSorted: 0);
            float[] actual = Run("1", usedSorted: 1);
            for (int row = 0; row < rows; row++)
            {
                double norm = 0, error = 0;
                for (int column = 0; column < hidden; column++)
                {
                    int i = row * hidden + column;
                    double delta = actual[i] - expected[i];
                    error += delta * delta;
                    norm += (double)expected[i] * expected[i];
                }
                Assert.True(norm > 0 && Math.Sqrt(error / norm) <= 5e-3,
                    $"row {row}: sorted vs grouped MoE relative L2 {Math.Sqrt(error / norm):E3}");
            }
        }
        finally { MlxQuantizedOps.HalfMatmulMinRows = previousHalfMinRows; }

        int Stack(Blocks bytes, int format, int inputWidth, int outputWidth)
        {
            nint key = bytes.At(0);
            MlxQuantizedOps.PreloadQuantizedWeight(allocator, key, bytes.Data, format, inputWidth, (long)experts * outputWidth, bytes.Bytes);
            return graph.Leaf(GraphLeafRole.Weight, format, [inputWidth, outputWidth, experts], IntPtr.Zero, bytes.Bytes,
                new ExpertStack(format, inputWidth, outputWidth, experts, key, bytes.Bytes));
        }

        int Slice(int slot) => graph.Op(GraphOp.View, [weighted],
            [2, hidden, rows, 1, 1, hidden * k * sizeof(float), 0, 0, slot * hidden * sizeof(float)]);

        float[] Run(string enabled, long usedSorted)
        {
            environment.Set("TS_MLX_SORTED_EXPERT_PREFILL", enabled);
            var executor = new MlxGraphExecutor(allocator);
            using IGraphPlan plan = executor.Compile(program);
            Assert.True(plan.Run([a, scores], [IntPtr.Zero, IntPtr.Zero],
                [rows * hidden * sizeof(float), rows * experts * sizeof(float)], [input, router]), plan.LastError);
            Assert.Equal(usedSorted, executor.SortedExpertPrefillRegions);
            return plan.Outputs[0];
        }
    }

    [MlxTheory]
    [InlineData(16)]
    [InlineData(22)]
    [InlineData(21)]
    public void FusedGateUpIsSiluOfTheGateTimesTheUp(int ggmlType)
    {
        const int experts = 4, inDim = 512, outDim = 40;
        int[] chosen = { 1, 3, 1 };
        int k = chosen.Length;
        var random = new Random(ggmlType * 17);
        byte[] gateBytes = RandomStack(ggmlType, experts, outDim, inDim, random), upBytes = RandomStack(ggmlType, experts, outDim, inDim, random);
        var x = new float[inDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() * 2 - 1);

        using var allocator = new MlxAllocator();
        using var gate = new Blocks(allocator, gateBytes);
        using var up = new Blocks(allocator, upBytes);
        IntPtr g = gate.At(0), u = up.At(0);
        using var input = new Tensor(allocator, DType.Float32, 1, inDim);
        input.SetElementsAsFloat(x);
        using var ids = new Tensor(allocator, DType.Int32, k);
        ids.SetElementsAsInt(chosen);
        using var fused = new Tensor(allocator, DType.Float32, k, outDim);
        Assert.True(MlxQuantizedOps.TryMoeFusedGateUpSilu(fused, input, ids, g, gate.Data, gate.Bytes, u, up.Data, up.Bytes, ggmlType,
            inDim, outDim, experts));
        using var gates = new Tensor(allocator, DType.Float32, k, outDim);
        using var ups = new Tensor(allocator, DType.Float32, k, outDim);
        Assert.True(MlxQuantizedOps.TryMoeMatmulBatched(gates, input, ids, g, gate.Data, ggmlType, inDim, outDim, experts, gate.Bytes, sharedInput: true));
        Assert.True(MlxQuantizedOps.TryMoeMatmulBatched(ups, input, ids, u, up.Data, ggmlType, inDim, outDim, experts, up.Bytes, sharedInput: true));
        float[] a = fused.GetElementsAsFloat(k * outDim), gv = gates.GetElementsAsFloat(k * outDim), uv = ups.GetElementsAsFloat(k * outDim);
        for (int i = 0; i < a.Length; i++)
        {
            double expected = gv[i] / (1.0 + Math.Exp(-gv[i])) * uv[i];
            Assert.True(Math.Abs(a[i] - expected) <= 1e-5 * Math.Max(1.0, Math.Abs(expected)),
                $"type {ggmlType} value {i}: fused {a[i]:R} vs silu(gate) * up {expected:R}");
        }
    }

    private static readonly float[] Iq4NlValues = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

    /// <summary>Rows of <paramref name="inDim"/> random values as IQ4_NL blocks (a half scale and the nearest of the 16
    /// codebook values for each of 32 values), with the values they decode to.</summary>
    private static (byte[] Bytes, double[] Decoded) EncodeIq4Nl(int rows, int inDim, Random random)
    {
        int blocks = inDim / 32;
        var bytes = new byte[(long)rows * blocks * 18];
        var decoded = new double[(long)rows * inDim];
        var x = new float[32];
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < blocks; b++)
            {
                float amax = 0;
                for (int j = 0; j < 32; j++) amax = Math.Max(amax, Math.Abs(x[j] = (float)(random.NextDouble() * 2 - 1)));
                System.Half dh = (System.Half)(amax / 127f);
                float d = (float)dh;
                long at = ((long)r * blocks + b) * 18;
                BitConverter.TryWriteBytes(bytes.AsSpan((int)at, 2), dh);
                for (int j = 0; j < 32; j++)
                {
                    int best = 0;
                    for (int q = 1; q < 16; q++)
                        if (Math.Abs(x[j] - d * Iq4NlValues[q]) < Math.Abs(x[j] - d * Iq4NlValues[best])) best = q;
                    int at2 = (int)at + 2 + (j & 15);
                    bytes[at2] |= (byte)(j < 16 ? best : best << 4);
                    decoded[(long)r * inDim + b * 32 + j] = (double)d * Iq4NlValues[best];
                }
            }
        return (bytes, decoded);
    }

    /// <summary>
    /// IQ4_NL experts (Inkling 2 Mini's routed experts): the batched kernel's row k is input row 0 (gate and up) or input
    /// row k (down) times expert ids[k]'s decoded matrix, within F32 summation order, at a 2,304-wide input and at the down
    /// projection's 1,152 (36 blocks a row, which the 256-value i-quant kernels do not take). And the plain product of a few
    /// rows, and of a prompt's rows through the F16 dequantized GEMM.
    /// </summary>
    [MlxTheory]
    [InlineData(false, 2304)]
    [InlineData(true, 1152)]
    public void Iq4NlBatchedExpertsAreTheirDecodedProducts(bool rowed, int inDim)
    {
        const int ggmlType = 20, experts = 5, outDim = 40;
        int[] chosen = { 3, 1, 4, 3 };
        int k = chosen.Length;
        var random = new Random(inDim + (rowed ? 7 : 0));
        (byte[] stack, double[] decoded) = EncodeIq4Nl(experts * outDim, inDim, random);
        var x = new float[(rowed ? k : 1) * inDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() * 4 - 2);

        using var allocator = new MlxAllocator();
        using var blocks = new Blocks(allocator, stack);
        Assert.True(MlxQuantizedOps.SupportsBatchedMoeMatmul(ggmlType));
        using var input = new Tensor(allocator, DType.Float32, rowed ? k : 1, inDim);
        input.SetElementsAsFloat(x);
        using var ids = new Tensor(allocator, DType.Int32, k);
        ids.SetElementsAsInt(chosen);
        using var batched = new Tensor(allocator, DType.Float32, k, outDim);
        Assert.True(MlxQuantizedOps.TryMoeMatmulBatched(batched, input, ids, blocks.At(0), blocks.Data, ggmlType, inDim, outDim, experts,
            blocks.Bytes, sharedInput: !rowed));
        float[] actual = batched.GetElementsAsFloat(k * outDim);
        for (int j = 0; j < k; j++)
            for (int c = 0; c < outDim; c++)
            {
                double want = 0, scale = 0;
                for (int i = 0; i < inDim; i++)
                {
                    double term = decoded[((long)chosen[j] * outDim + c) * inDim + i] * x[(rowed ? j : 0) * inDim + i];
                    want += term;
                    scale += Math.Abs(term);
                }
                Assert.True(Math.Abs(actual[j * outDim + c] - want) <= 1e-5 * scale,
                    $"rowed {rowed} in {inDim}: row {j} (expert {chosen[j]}) column {c}: {actual[j * outDim + c]:R} vs {want:R}");
            }

        // One expert's plain product: three rows on the per-value kernel, twelve through the F16 dequantized GEMM.
        long expertBytes = stack.LongLength / experts;
        IntPtr expert = blocks.At(2 * expertBytes);
        foreach (int rows in new[] { 3, 12 })
        {
            var xs = new float[rows * inDim];
            for (int i = 0; i < xs.Length; i++) xs[i] = (float)(random.NextDouble() * 4 - 2);
            using var rowsIn = new Tensor(allocator, DType.Float32, rows, inDim);
            rowsIn.SetElementsAsFloat(xs);
            using var product = new Tensor(allocator, DType.Float32, rows, outDim);
            Assert.True(MlxQuantizedOps.TryAddmmQuantizedToFloat32(product, rowsIn, expert, expert, ggmlType, inDim, outDim, expertBytes));
            float[] got = product.GetElementsAsFloat(rows * outDim);
            double tolerance = rows >= 8 ? 2e-3 : 1e-5;   // the GEMM takes F16 activations and weights
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < outDim; c++)
                {
                    double want = 0, scale = 0;
                    for (int i = 0; i < inDim; i++)
                    {
                        double term = decoded[((long)2 * outDim + c) * inDim + i] * xs[r * inDim + i];
                        want += term;
                        scale += Math.Abs(term);
                    }
                    Assert.True(Math.Abs(got[r * outDim + c] - want) <= tolerance * scale,
                        $"{rows} rows in {inDim}: row {r} column {c}: {got[r * outDim + c]:R} vs {want:R}");
                }
        }
    }
}
