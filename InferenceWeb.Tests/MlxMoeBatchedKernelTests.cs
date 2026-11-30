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
