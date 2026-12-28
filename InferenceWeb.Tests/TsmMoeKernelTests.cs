// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The TensorSharp Metal grouped expert kernels (tsm/tsm_moe.mm, Strata's moe.metal) on one layer: every held route's
/// silu(gate x) * up x through down, weighted and summed per row in route order, against a double-precision reference
/// over ggml's own dequantization of the same bytes. Rows share experts (the grouping), and a route the host computes
/// (slot -1) contributes nothing.
/// </summary>
public sealed class TsmMoeKernelTests
{
    private readonly ITestOutputHelper _output;
    public TsmMoeKernelTests(ITestOutputHelper output) => _output = output;

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData((int)SyntheticGguf.GgmlType.Q2_0, (int)SyntheticGguf.GgmlType.Q2_0, 1)]
    [InlineData((int)SyntheticGguf.GgmlType.Q2_0, (int)SyntheticGguf.GgmlType.Q2_0, 4)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ3_S, (int)SyntheticGguf.GgmlType.IQ4_NL, 4)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ2_XS, (int)SyntheticGguf.GgmlType.IQ4_NL, 3)]
    [InlineData((int)SyntheticGguf.GgmlType.Q4_K, (int)SyntheticGguf.GgmlType.Q5_1, 2)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ4_XS, (int)SyntheticGguf.GgmlType.Q8_0, 8)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ1_M, (int)SyntheticGguf.GgmlType.IQ1_M, 1)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ1_M, (int)SyntheticGguf.GgmlType.IQ2_XS, 5)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ2_XXS, (int)SyntheticGguf.GgmlType.IQ1_M, 2)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ2_XXS, (int)SyntheticGguf.GgmlType.IQ2_XXS, 4)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ2_XS, (int)SyntheticGguf.GgmlType.IQ2_XXS, 8)]
    public void GroupedExperts_AnswerAsTheDoublePrecisionReference(int gateTypeId, int downTypeId, int rows)
    {
        var gateType = (SyntheticGguf.GgmlType)gateTypeId;
        var downType = (SyntheticGguf.GgmlType)downTypeId;
        const int hidden = 512, nFf = 256, nExpert = 12, nUsed = 4;
        byte[] Stack(string name, SyntheticGguf.GgmlType t, int cols, int rowsPerExpert, float scale)
            => SyntheticGguf.Blocks(name, t, scale, cols, rowsPerExpert, nExpert).RawBlocks;
        byte[] gate = Stack("gate", gateType, hidden, nFf, 1.5f / MathF.Sqrt(hidden));
        byte[] up = Stack("up", gateType, hidden, nFf, 1.5f / MathF.Sqrt(hidden));
        byte[] down = Stack("down", downType, nFf, hidden, 0.5f / MathF.Sqrt(nFf));
        float[] Dequant(byte[] bytes, SyntheticGguf.GgmlType t, long n)
        {
            var f = new float[n];
            var h = GCHandle.Alloc(bytes, GCHandleType.Pinned);
            var o = GCHandle.Alloc(f, GCHandleType.Pinned);
            try { GgmlGgufTensorDequant.DequantizeToFloat32Native((int)t, h.AddrOfPinnedObject(), o.AddrOfPinnedObject(), n); }
            finally { h.Free(); o.Free(); }
            return f;
        }
        float[] gw = Dequant(gate, gateType, (long)nExpert * nFf * hidden), uw = Dequant(up, gateType, (long)nExpert * nFf * hidden);
        float[] dw = Dequant(down, downType, (long)nExpert * hidden * nFf);

        var rng = new Random(rows * 31 + (int)gateType);
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        // Routes: rows share experts (slot 3 in every row), one route per row left to the host (-1).
        var slots = new int[rows * nUsed];
        var weights = new float[rows * nUsed];
        for (int r = 0; r < rows; r++)
            for (int k = 0; k < nUsed; k++)
            {
                slots[r * nUsed + k] = k == 0 ? 3 : k == nUsed - 1 && r % 2 == 1 ? -1 : (r * 5 + k * 7) % nExpert;
                weights[r * nUsed + k] = (float)(0.1 + rng.NextDouble());
            }

        var got = new float[rows * hidden];
        Assert.True(GgmlBasicOps.TsmMoeProbe((int)gateType, (int)downType, hidden, nFf, nExpert, gate, up, down, rows, nUsed,
            slots, weights, x, got), GgmlBasicOps.LastNativeError("probe failed"));

        double maxErr = 0, maxRef = 0;
        var h = new double[nFf];
        for (int r = 0; r < rows; r++)
        {
            var y = new double[hidden];
            for (int k = 0; k < nUsed; k++)
            {
                int e = slots[r * nUsed + k];
                if (e < 0) continue;
                for (int j = 0; j < nFf; j++)
                {
                    double g = 0, u = 0;
                    long row = ((long)e * nFf + j) * hidden;
                    for (int c = 0; c < hidden; c++) { g += gw[row + c] * (double)x[r * hidden + c]; u += uw[row + c] * (double)x[r * hidden + c]; }
                    h[j] = g / (1 + Math.Exp(-g)) * u;
                }
                for (int i = 0; i < hidden; i++)
                {
                    double d = 0;
                    long row = ((long)e * hidden + i) * nFf;
                    for (int j = 0; j < nFf; j++) d += dw[row + j] * h[j];
                    y[i] += weights[r * nUsed + k] * d;
                }
            }
            for (int i = 0; i < hidden; i++)
            {
                maxRef = Math.Max(maxRef, Math.Abs(y[i]));
                maxErr = Math.Max(maxErr, Math.Abs(got[r * hidden + i] - y[i]));
            }
        }
        double rel = maxErr / Math.Max(maxRef, 1e-30);
        _output.WriteLine($"{gateType}/{downType}, {rows} rows: max |error| {maxErr:E3} of max |y| {maxRef:E3} ({rel:E3})");
        Assert.True(rel <= 2e-5, $"{gateType}/{downType}: the grouped kernels strayed {rel:E3} from the reference");
    }

    /// <summary>Strata's prompt expert GEMM (tsm::moe_mm_encode, the Metal 4 tensor API): a prompt chunk's routes sorted
    /// by expert into 16-row tiles (an expert with 1 row, one past a tile, most spanning several), gate+up+SwiGLU in one
    /// pass, down, each row's weighted sum in route order. Against a double-precision reference over ggml's own
    /// dequantization that rounds where the kernels do (x and the SwiGLU product to fp16, as the matrix units take them):
    /// within accumulation-order noise; against the unrounded reference: fp16's rounding.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(40)]
    [InlineData(301)]
    public void PromptExpertGemm_AnswersAsTheDoublePrecisionReference(int rows)
    {
        const int hidden = 512, nFf = 256, nExpert = 12, nUsed = 4;
        var q2 = SyntheticGguf.GgmlType.Q2_0;
        byte[] Stack(string name, int cols, int rowsPerExpert, float scale)
            => SyntheticGguf.Blocks(name, q2, scale, cols, rowsPerExpert, nExpert).RawBlocks;
        byte[] gate = Stack("mm-gate", hidden, nFf, 1.5f / MathF.Sqrt(hidden));
        byte[] up = Stack("mm-up", hidden, nFf, 1.5f / MathF.Sqrt(hidden));
        byte[] down = Stack("mm-down", nFf, hidden, 0.5f / MathF.Sqrt(nFf));
        float[] Dequant(byte[] bytes, long n)
        {
            var f = new float[n];
            var h = GCHandle.Alloc(bytes, GCHandleType.Pinned);
            var o = GCHandle.Alloc(f, GCHandleType.Pinned);
            try { GgmlGgufTensorDequant.DequantizeToFloat32Native((int)q2, h.AddrOfPinnedObject(), o.AddrOfPinnedObject(), n); }
            finally { h.Free(); o.Free(); }
            return f;
        }
        float[] gw = Dequant(gate, (long)nExpert * nFf * hidden), uw = Dequant(up, (long)nExpert * nFf * hidden);
        float[] dw = Dequant(down, (long)nExpert * hidden * nFf);

        var rng = new Random(rows * 17 + 5);
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        // Expert 3 in every row (several tiles), expert 11 in row 0 only (one row), the rest spread; distinct within a row.
        var ids = new int[rows * nUsed];
        var weights = new float[rows * nUsed];
        for (int r = 0; r < rows; r++)
        {
            var used = new HashSet<int> { 3 };
            ids[r * nUsed] = 3;
            for (int k = 1; k < nUsed; k++)
            {
                int e = r == 0 && k == 1 ? 11 : (r * 5 + k * 7) % 11;
                while (!used.Add(e)) e = (e + 1) % 11;
                ids[r * nUsed + k] = e;
            }
            for (int k = 0; k < nUsed; k++) weights[r * nUsed + k] = (float)(0.1 + rng.NextDouble());
        }

        var got = new float[rows * hidden];
        long before = GgmlBasicOps.TsmMoeMmCount();
        Assert.True(GgmlBasicOps.TsmMoeMmProbe(hidden, nFf, nExpert, gate, up, down, rows, nUsed, ids, weights, x, got),
            GgmlBasicOps.LastNativeError("probe failed"));
        Assert.Equal(before + 1, GgmlBasicOps.TsmMoeMmCount());

        static double F16(double v) => (double)(System.Half)(float)v;
        double maxRounded = 0, maxPlain = 0, maxRef = 0;
        var hRounded = new double[nFf];
        var hPlain = new double[nFf];
        for (int r = 0; r < rows; r++)
        {
            var yRounded = new double[hidden];
            var yPlain = new double[hidden];
            for (int k = 0; k < nUsed; k++)
            {
                int e = ids[r * nUsed + k];
                for (int j = 0; j < nFf; j++)
                {
                    double g = 0, u = 0, g16 = 0, u16 = 0;
                    long row = ((long)e * nFf + j) * hidden;
                    for (int c = 0; c < hidden; c++)
                    {
                        double xc = x[r * hidden + c], x16 = F16(xc);
                        g += gw[row + c] * xc; u += uw[row + c] * xc;
                        g16 += gw[row + c] * x16; u16 += uw[row + c] * x16;
                    }
                    hPlain[j] = g / (1 + Math.Exp(-g)) * u;
                    hRounded[j] = F16(g16 / (1 + Math.Exp(-g16)) * u16);
                }
                for (int i = 0; i < hidden; i++)
                {
                    double d = 0, d16 = 0;
                    long row = ((long)e * hidden + i) * nFf;
                    for (int j = 0; j < nFf; j++) { d += dw[row + j] * hPlain[j]; d16 += dw[row + j] * hRounded[j]; }
                    yPlain[i] += weights[r * nUsed + k] * d;
                    yRounded[i] += weights[r * nUsed + k] * d16;
                }
            }
            for (int i = 0; i < hidden; i++)
            {
                double v = got[r * hidden + i];
                Assert.True(double.IsFinite(v));
                maxRounded = Math.Max(maxRounded, Math.Abs(v - yRounded[i]));
                maxPlain = Math.Max(maxPlain, Math.Abs(v - yPlain[i]));
                maxRef = Math.Max(maxRef, Math.Abs(yPlain[i]));
            }
        }
        _output.WriteLine($"rows {rows}: max |ref| {maxRef:E3}; error vs the fp16-rounded reference {maxRounded / maxRef:E3}, "
            + $"vs the unrounded {maxPlain / maxRef:E3}");
        Assert.True(maxRounded / maxRef < 1e-4, $"vs the rounded reference: {maxRounded / maxRef:E3}");
        Assert.True(maxPlain / maxRef < 5e-3, $"vs the unrounded reference: {maxPlain / maxRef:E3}");
    }

    /// <summary>A prompt span's experts through the conveyor's passes (tsm::conveyor_*) in the formats it takes: Q2_0 (a tile a
    /// decode) and the i-quants DeepSeek V4.1 Flash 1214's files mix layer by layer, whose tiles hold up to four 16-row subtiles
    /// of one expert behind one decode (Strata's mm_gu6 / mm_down6). Experts with one row, a part of a subtile, one full tile
    /// and several; the plain and the clamped SwiGLU. Against the double-precision reference that rounds x and the SwiGLU
    /// product to fp16 as the kernels do; and in one pass or three, the same bits.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData((int)SyntheticGguf.GgmlType.Q2_0, (int)SyntheticGguf.GgmlType.Q2_0, 133, 0f)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ2_XXS, (int)SyntheticGguf.GgmlType.IQ1_M, 40, 0f)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ2_XXS, (int)SyntheticGguf.GgmlType.IQ2_XXS, 133, 0.75f)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ2_XS, (int)SyntheticGguf.GgmlType.IQ2_XS, 133, 0f)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ1_M, (int)SyntheticGguf.GgmlType.IQ1_M, 133, 0.75f)]
    [InlineData((int)SyntheticGguf.GgmlType.IQ1_M, (int)SyntheticGguf.GgmlType.IQ2_XS, 301, 0f)]
    public void ConveyedExpertGemm_AnswersAsTheDoublePrecisionReference(int gateTypeId, int downTypeId, int rows, float limit)
    {
        var gateType = (SyntheticGguf.GgmlType)gateTypeId;
        var downType = (SyntheticGguf.GgmlType)downTypeId;
        const int hidden = 512, nFf = 256, nExpert = 12, nUsed = 4;
        byte[] gate = SyntheticGguf.Blocks("cv-gate", gateType, 1.5f / MathF.Sqrt(hidden), hidden, nFf, nExpert).RawBlocks;
        byte[] up = SyntheticGguf.Blocks("cv-up", gateType, 1.5f / MathF.Sqrt(hidden), hidden, nFf, nExpert).RawBlocks;
        byte[] down = SyntheticGguf.Blocks("cv-down", downType, 0.5f / MathF.Sqrt(nFf), nFf, hidden, nExpert).RawBlocks;
        float[] Dequant(byte[] bytes, SyntheticGguf.GgmlType t, long n)
        {
            var f = new float[n];
            var h = GCHandle.Alloc(bytes, GCHandleType.Pinned);
            var o = GCHandle.Alloc(f, GCHandleType.Pinned);
            try { GgmlGgufTensorDequant.DequantizeToFloat32Native((int)t, h.AddrOfPinnedObject(), o.AddrOfPinnedObject(), n); }
            finally { h.Free(); o.Free(); }
            return f;
        }
        float[] gw = Dequant(gate, gateType, (long)nExpert * nFf * hidden), uw = Dequant(up, gateType, (long)nExpert * nFf * hidden);
        float[] dw = Dequant(down, downType, (long)nExpert * hidden * nFf);

        var rng = new Random(rows * 17 + (int)gateType);
        var x = new float[rows * hidden];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        // Expert 3 in every row (several tiles), expert 11 in row 0 only (one row), the rest spread; distinct within a row.
        var ids = new int[rows * nUsed];
        var weights = new float[rows * nUsed];
        for (int r = 0; r < rows; r++)
        {
            var used = new HashSet<int> { 3 };
            ids[r * nUsed] = 3;
            for (int k = 1; k < nUsed; k++)
            {
                int e = r == 0 && k == 1 ? 11 : (r * 5 + k * 7) % 11;
                while (!used.Add(e)) e = (e + 1) % 11;
                ids[r * nUsed + k] = e;
            }
            for (int k = 0; k < nUsed; k++) weights[r * nUsed + k] = (float)(0.1 + rng.NextDouble());
        }

        int[] types = { (int)gateType, (int)gateType, (int)downType };
        float[] Run(int passes)
        {
            var got = new float[rows * hidden];
            Assert.True(GgmlBasicOps.TsmConveyorProbe(hidden, nFf, nExpert, types, gate, up, down, rows, nUsed, ids, weights, x, limit,
                passes, 1, got, out _), GgmlBasicOps.LastNativeError("probe failed"));
            return got;
        }
        float[] one = Run(1), three = Run(3);
        Assert.True(one.AsSpan().SequenceEqual(three), "the span differs between one pass and three");

        static double F16(double v) => (double)(System.Half)(float)v;
        double maxErr = 0, maxRef = 0;
        var act = new double[nFf];
        for (int r = 0; r < rows; r++)
        {
            var want = new double[hidden];
            for (int k = 0; k < nUsed; k++)
            {
                int e = ids[r * nUsed + k];
                for (int j = 0; j < nFf; j++)
                {
                    double g = 0, u = 0;
                    long row = ((long)e * nFf + j) * hidden;
                    for (int c = 0; c < hidden; c++) { double xc = F16(x[r * hidden + c]); g += gw[row + c] * xc; u += uw[row + c] * xc; }
                    if (limit > 0) { g = Math.Min(g, limit); u = Math.Clamp(u, -limit, limit); }
                    act[j] = F16(g / (1 + Math.Exp(-g)) * u);
                }
                for (int i = 0; i < hidden; i++)
                {
                    double d = 0;
                    long row = ((long)e * hidden + i) * nFf;
                    for (int j = 0; j < nFf; j++) d += dw[row + j] * act[j];
                    want[i] += weights[r * nUsed + k] * d;
                }
            }
            for (int i = 0; i < hidden; i++)
            {
                Assert.True(float.IsFinite(one[r * hidden + i]));
                maxErr = Math.Max(maxErr, Math.Abs(one[r * hidden + i] - want[i]));
                maxRef = Math.Max(maxRef, Math.Abs(want[i]));
            }
        }
        _output.WriteLine($"{gateType}/{downType}, {rows} rows, limit {limit}: max |ref| {maxRef:E3}, error {maxErr / maxRef:E3}");
        Assert.True(maxErr / maxRef < 1e-3, $"vs the rounded reference: {maxErr / maxRef:E3}");
    }
}
