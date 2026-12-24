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

    /// <summary>The QSA prompt selection kernels (tsm_qsa_prompt.metal) against the contract of
    /// eng/tests/qwen4exp-qsa.py, on a window shaped like a prompt chunk's: every cell's value is (the heads' relu
    /// scores summed in order + the block's bias) + the mask, in F32 as ggml computes it; the kept cells are the
    /// <c>width</c> best of those the mask allows - every strictly better cell, exact cardinality - and the kernels
    /// take the cells tied at the cutoff lowest index first. Blocks share their cells' score, a forced tail of 1e9
    /// bias makes whole runs of ties, and early rows allow fewer cells than <c>width</c> (all of them kept).</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(512, 4, 4, 64, 96)]
    [InlineData(2560, 4, 4, 2048, 64)]
    [InlineData(4100, 4, 2, 2048, 40)]
    public void QsaSelection_KeepsTheBestCells_TiesLowestFirst(int cells, int ratio, int heads, int topK, int rows)
    {
        int blocks = (cells + ratio - 1) / ratio, width = Math.Min(cells, topK + ratio - 1);
        var rng = new Random(cells + rows);
        var scores = new float[rows * heads * blocks];
        for (int i = 0; i < scores.Length; i++) scores[i] = (float)(rng.NextDouble() * 4 - 1.5);
        int tail = 3;   // forced recent blocks
        var bias = new float[rows * blocks];
        var cellBlocks = new int[cells];
        for (int c = 0; c < cells; c++) cellBlocks[c] = c / ratio;
        var maskIn = new ushort[rows * cells];
        const ushort NegInf = 0xFC00, Zero = 0;
        int live = cells - 7;   // the last cells are padding
        for (int t = 0; t < rows; t++)
        {
            // Rows sit at the end of the live window; the first few rows of a short window allow few cells.
            int pos = Math.Min(live - 1, t * (live / rows) + (t % 3));
            for (int c = 0; c < cells; c++) maskIn[t * cells + c] = c <= pos ? Zero : NegInf;
            for (int b = Math.Max(0, pos / ratio - tail + 1); b <= pos / ratio; b++) bias[t * blocks + b] = 1e9f;
        }
        var maskOut = new ushort[rows * cells];
        Assert.True(GgmlBasicOps.TsmQsaSelectProbe(rows, cells, blocks, heads, width, scores, bias, cellBlocks, maskIn, maskOut),
            GgmlBasicOps.LastNativeError("probe failed"));
        int boundaryTies = 0;
        for (int t = 0; t < rows; t++)
        {
            var s = new float[blocks];
            for (int b = 0; b < blocks; b++)
            {
                float v = MathF.Max(scores[(t * heads) * blocks + b], 0f);
                for (int h = 1; h < heads; h++) v += MathF.Max(scores[(t * heads + h) * blocks + b], 0f);
                s[b] = v + bias[t * blocks + b];
            }
            var e = new float[cells];
            var eligible = new System.Collections.Generic.List<int>();
            for (int c = 0; c < cells; c++)
            {
                e[c] = s[cellBlocks[c]] + (maskIn[t * cells + c] == NegInf ? float.NegativeInfinity : 0f);
                if (float.IsFinite(e[c])) eligible.Add(c);
            }
            int take = Math.Min(width, eligible.Count);
            var sorted = eligible.ConvertAll(c => e[c]);
            sorted.Sort();
            float cutoff = take > 0 ? sorted[sorted.Count - take] : float.PositiveInfinity;
            int above = 0;
            foreach (int c in eligible) if (e[c] > cutoff) above++;
            int tiesNeeded = take - above, tiesSeen = 0, chosen = 0;
            for (int c = 0; c < cells; c++)
            {
                bool kept = maskOut[t * cells + c] != NegInf;
                bool want = float.IsFinite(e[c]) && (e[c] > cutoff || (e[c] == cutoff && tiesSeen++ < tiesNeeded));
                Assert.True(kept == want, $"row {t} cell {c}: kept {kept}, contract {want} (value {e[c]}, cutoff {cutoff})");
                if (kept) { Assert.Equal(maskIn[t * cells + c], maskOut[t * cells + c]); chosen++; }
            }
            Assert.Equal(take, chosen);
            if (tiesSeen > tiesNeeded && tiesNeeded > 0) boundaryTies++;
        }
        _output.WriteLine($"{rows} rows over {cells} cells: {boundaryTies} rows split a tie at the cutoff");
        Assert.True(boundaryTies > 0, "the fixture never split a tie at the cutoff");
    }

    // Random cell lists like a QSA selection's: blocks of 4 consecutive cells, ascending, the row's own cells last.
    private static (int[] idx, int[] cnt) QsaLists(Random rng, int rows, int cells, int width, bool shortRows)
    {
        var idx = new int[rows * width];
        var cnt = new int[rows];
        int blocks = cells / 4;
        for (int t = 0; t < rows; t++)
        {
            int n = shortRows && t % 3 == 0 ? width / 2 : width;
            var set = new SortedSet<int>();
            while (set.Count + 4 <= n) { int b = rng.Next(blocks); for (int c = 0; c < 4; c++) set.Add(b * 4 + c); }
            while (set.Count < n) set.Add(rng.Next(cells));
            int j = 0;
            foreach (int c in set) idx[t * width + j++] = c;
            for (; j < width; j++) idx[t * width + j] = -1;
            cnt[t] = n;
        }
        return (idx, cnt);
    }

    private static ushort H(float x) => BitConverter.HalfToUInt16Bits((System.Half)x);
    private static float F(ushort h) => (float)BitConverter.UInt16BitsToHalf(h);

    /// <summary>The QSA attention over the chosen cells (tsm_qsa_attn) against a double-precision softmax over the same
    /// cells, with q rounded to half as the kernel takes it: rows whose list is shorter than the width, a kv head's
    /// query heads as the rows (Flash Next's 12, and 2), the mask's value added at each chosen cell.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(6, 4, 2, 300, 40)]
    [InlineData(5, 24, 2, 600, 67)]
    public void QsaAttention_AnswersAsTheReference(int rows, int heads, int kvHeads, int cells, int width)
    {
        const int D = 256;
        var rng = new Random(rows * 7 + heads);
        var q = new float[heads * rows * D];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        var k = new ushort[kvHeads * cells * D];
        var v = new ushort[kvHeads * cells * D];
        for (int i = 0; i < k.Length; i++) { k[i] = H((float)(rng.NextDouble() * 2 - 1)); v[i] = H((float)(rng.NextDouble() * 2 - 1)); }
        var mask = new ushort[rows * cells];
        for (int i = 0; i < mask.Length; i++) mask[i] = H(rng.Next(4) == 0 ? -0.5f : 0f);
        var (idx, cnt) = QsaLists(rng, rows, cells, width, shortRows: true);
        float scale = 1f / MathF.Sqrt(D);
        var got = new float[rows * heads * D];
        Assert.True(GgmlBasicOps.TsmQsaAttnProbe(rows, heads, kvHeads, cells, width, scale, q, k, v, idx, cnt, mask, got, 0,
            out _), GgmlBasicOps.LastNativeError("probe failed"));
        int hpg = heads / kvHeads;
        double num = 0, den = 0;
        for (int t = 0; t < rows; t++)
            for (int h = 0; h < heads; h++)
            {
                int g = h / hpg, n = cnt[t];
                var s = new double[n];
                double m = double.NegativeInfinity;
                for (int j = 0; j < n; j++)
                {
                    int c = idx[t * width + j];
                    double dot = 0;
                    for (int d = 0; d < D; d++)
                        dot += (double)F(H(q[(h * rows + t) * D + d])) * F(k[(g * cells + c) * D + d]);
                    s[j] = dot * scale + F(mask[t * cells + c]);
                    m = Math.Max(m, s[j]);
                }
                double l = 0;
                for (int j = 0; j < n; j++) { s[j] = Math.Exp(s[j] - m); l += s[j]; }
                for (int d = 0; d < D; d++)
                {
                    double o = 0;
                    for (int j = 0; j < n; j++) o += s[j] * F(v[(g * cells + idx[t * width + j]) * D + d]);
                    o /= l;
                    double diff = got[(t * heads + h) * D + d] - o;
                    num += diff * diff;
                    den += o * o;
                }
            }
        double rel = Math.Sqrt(num / den);
        _output.WriteLine($"rows {rows}, {heads} heads over {kvHeads}: relative error {rel:E3}");
        Assert.True(rel < 2e-3, $"relative error {rel:E3}");
    }

    /// <summary>The QSA attention over the chosen cells at Flash Next's shapes (a 4096-token chunk, 24 query heads over
    /// 2 kv heads, a 16K window, 2051 cells a token in blocks of 4): the time of one layer's pass (a probe for tuning;
    /// the model runs 12 such layers a chunk).</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void QsaAttention_FlashNextShape_Timing()
    {
        const int rows = 4096, heads = 24, kvHeads = 2, cells = 16384, width = 2051, D = 256;
        var rng = new Random(11);
        var q = new float[heads * rows * D];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        var k = new ushort[kvHeads * cells * D];
        var v = new ushort[kvHeads * cells * D];
        for (int i = 0; i < k.Length; i++) { k[i] = H((float)(rng.NextDouble() * 0.2 - 0.1)); v[i] = H((float)(rng.NextDouble() * 2 - 1)); }
        var mask = new ushort[rows * cells];
        var (idx, cnt) = QsaLists(rng, rows, cells, width, shortRows: false);
        var got = new float[rows * heads * D];
        Assert.True(GgmlBasicOps.TsmQsaAttnProbe(rows, heads, kvHeads, cells, width, 1f / 16f, q, k, v, idx, cnt, mask, got, 5,
            out double ms), GgmlBasicOps.LastNativeError("probe failed"));
        Assert.All(got, x => Assert.True(float.IsFinite(x)));
        _output.WriteLine($"one layer: {ms:F2} ms ({ms * 12 / 1000:F2} s for the 12 QSA layers of a chunk)");
    }

    /// <summary>Strata's prompt expert GEMM (tsm::moe_mm_encode, the Metal 4 tensor API): a prompt chunk's routes sorted
    /// by expert into 16-row tiles (an expert with 1 row, one past a tile, most spanning several), gate+up+SwiGLU in one
    /// pass, down, each row's weighted sum in route order. Against a double-precision reference over ggml's own
    /// dequantization that rounds where the kernels do (x and the SwiGLU product to fp16, as the matrix units take them):
    /// within accumulation-order noise; against the unrounded reference: fp16's rounding.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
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
    [GgmlTheory(BackendType.GgmlMetal)]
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

    /// <summary>The fused hyper-connection read (tsm::hc_read_encode, the Metal 4 tensor API, after Strata's gr_norm_h /
    /// gemm_f16 / gr_epi_down / gemm_hc_up): each stream's RMS norm times gamma, the down projection and the injection
    /// weights in one GEMM, silu(down / hc), and the up projection whose epilogue mixes the streams by their sigmoid
    /// gates. Weights in the types Flash Next's come in (Q8_0 down / up and BF16 injection, as TS_Q4E_HC_Q8 makes them;
    /// F16 / F32 too), rows past a 64-row tile and past the 1,024 that share the read's scratch. Measured on an M5 Pro:
    /// within 3.1e-4 of the unrounded double reference (fp16's rounding of the operands), and within 0.6-2.3e-4 of one
    /// that rounds xn, the weights and silu(down) to fp16 where the kernels do (the matrix units' accumulation order); the
    /// injection weights within 3.2e-5 of it.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData((int)SyntheticGguf.GgmlType.Q8_0, (int)SyntheticGguf.GgmlType.BF16, (int)SyntheticGguf.GgmlType.Q8_0, 40)]
    [InlineData((int)SyntheticGguf.GgmlType.Q8_0, (int)SyntheticGguf.GgmlType.BF16, (int)SyntheticGguf.GgmlType.Q8_0, 133)]
    [InlineData((int)SyntheticGguf.GgmlType.F16, (int)SyntheticGguf.GgmlType.F32, (int)SyntheticGguf.GgmlType.BF16, 70)]
    [InlineData((int)SyntheticGguf.GgmlType.Q8_0, (int)SyntheticGguf.GgmlType.BF16, (int)SyntheticGguf.GgmlType.Q8_0, 1100)]
    public void HcRead_AnswersAsTheDoublePrecisionReference(int downTypeId, int injectTypeId, int upTypeId, int rows)
    {
        const int n = 256, hc = 4, lr = 64, wide = n * hc;
        const float eps = 1e-6f;
        var rng = new Random(rows * 31 + downTypeId);
        // ggml's bytes for a [cols] x rowsOut matrix of the type, and the values they hold (ggml's dequantization)
        (byte[] bytes, float[] values) Matrix(string name, SyntheticGguf.GgmlType t, int cols, int rowsOut, float scale)
        {
            int count = cols * rowsOut;
            if (t == SyntheticGguf.GgmlType.Q8_0)
            {
                // values of the scale, quantized as llama-quantize does (random codes would be ~64x the scale)
                var src = new float[count];
                for (int i = 0; i < count; i++) src[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
                byte[] b = SyntheticGguf.QuantizeQ8_0(src, cols);
                var f = new float[count];
                var h = GCHandle.Alloc(b, GCHandleType.Pinned);
                var o = GCHandle.Alloc(f, GCHandleType.Pinned);
                try { GgmlGgufTensorDequant.DequantizeToFloat32Native((int)t, h.AddrOfPinnedObject(), o.AddrOfPinnedObject(), count); }
                finally { h.Free(); o.Free(); }
                return (b, f);
            }
            var vals = new float[count];
            for (int i = 0; i < count; i++) vals[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
            byte[] bytes;
            switch (t)
            {
                case SyntheticGguf.GgmlType.F32:
                    bytes = new byte[count * 4];
                    Buffer.BlockCopy(vals, 0, bytes, 0, bytes.Length);
                    break;
                case SyntheticGguf.GgmlType.F16:
                    bytes = new byte[count * 2];
                    for (int i = 0; i < count; i++)
                    {
                        var hv = (System.Half)vals[i];
                        vals[i] = (float)hv;
                        BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), BitConverter.HalfToUInt16Bits(hv));
                    }
                    break;
                case SyntheticGguf.GgmlType.BF16:
                    bytes = new byte[count * 2];
                    for (int i = 0; i < count; i++)
                    {
                        ushort hi = (ushort)(BitConverter.SingleToUInt32Bits(vals[i]) >> 16);   // truncated, as the value it holds
                        vals[i] = BitConverter.UInt32BitsToSingle((uint)hi << 16);
                        BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), hi);
                    }
                    break;
                default: throw new ArgumentException(t.ToString());
            }
            return (bytes, vals);
        }
        var (wdB, wd) = Matrix("hr-down", (SyntheticGguf.GgmlType)downTypeId, wide, lr, 1.5f / MathF.Sqrt(wide));
        var (wiB, wi) = Matrix("hr-inject", (SyntheticGguf.GgmlType)injectTypeId, wide, hc, 1.5f / MathF.Sqrt(wide));
        var (wuB, wu) = Matrix("hr-up", (SyntheticGguf.GgmlType)upTypeId, lr, wide, 2.0f / MathF.Sqrt(lr));
        var gamma = new float[wide];
        for (int i = 0; i < wide; i++) gamma[i] = (float)(0.5 + rng.NextDouble());
        var res = new float[rows * wide];
        for (int i = 0; i < res.Length; i++) res[i] = (float)((rng.NextDouble() * 2 - 1) * (1 + (i / n) % 3));

        var mixed = new float[rows * n];
        var inject = new float[rows * hc];
        long before = GgmlBasicOps.TsmHcReadCount();
        Assert.True(GgmlBasicOps.TsmHcReadProbe(n, hc, lr, downTypeId, wdB, injectTypeId, wiB, upTypeId, wuB, gamma, rows, res,
            eps, mixed, inject), GgmlBasicOps.LastNativeError("probe failed"));
        Assert.Equal(before + 1, GgmlBasicOps.TsmHcReadCount());

        static double F16(double v) => (double)(System.Half)(float)v;
        double mixRounded = 0, mixPlain = 0, mixRef = 0, injRounded = 0, injPlain = 0, injRef = 0;
        var xn = new double[wide];
        var xn16 = new double[wide];
        var lo = new double[lr];
        var lo16 = new double[lr];
        for (int t = 0; t < rows; t++)
        {
            for (int c = 0; c < hc; c++)
            {
                double ss = 0;
                for (int d = 0; d < n; d++) { double v = res[t * wide + c * n + d]; ss += v * v; }
                double rs = 1.0 / Math.Sqrt(ss / n + eps);
                for (int d = 0; d < n; d++)
                {
                    int k = c * n + d;
                    xn[k] = res[t * wide + k] * rs * gamma[k];
                    xn16[k] = F16(xn[k]);
                }
            }
            for (int r = 0; r < lr + hc; r++)
            {
                double v = 0, v16 = 0;
                for (int k = 0; k < wide; k++)
                {
                    double w = r < lr ? wd[r * wide + k] : wi[(r - lr) * wide + k];
                    v += w * xn[k];
                    v16 += F16(w) * xn16[k];
                }
                if (r < lr)
                {
                    double z = v / hc, z16 = v16 / hc;
                    lo[r] = z / (1 + Math.Exp(-z));
                    lo16[r] = F16(z16 / (1 + Math.Exp(-z16)));
                }
                else
                {
                    double g = inject[t * hc + r - lr];
                    Assert.True(double.IsFinite(g));
                    injRounded = Math.Max(injRounded, Math.Abs(g - v16));
                    injPlain = Math.Max(injPlain, Math.Abs(g - v));
                    injRef = Math.Max(injRef, Math.Abs(v));
                }
            }
            for (int d = 0; d < n; d++)
            {
                double m = 0, m16 = 0;
                for (int c = 0; c < hc; c++)
                {
                    int j = c * n + d;
                    double g = 0, g16 = 0;
                    for (int q = 0; q < lr; q++) { g += wu[j * lr + q] * lo[q]; g16 += F16(wu[j * lr + q]) * lo16[q]; }
                    m += xn[j] / (1 + Math.Exp(-g));
                    m16 += xn16[j] / (1 + Math.Exp(-g16));
                }
                m /= hc; m16 /= hc;
                double got = mixed[t * n + d];
                Assert.True(double.IsFinite(got));
                mixRounded = Math.Max(mixRounded, Math.Abs(got - m16));
                mixPlain = Math.Max(mixPlain, Math.Abs(got - m));
                mixRef = Math.Max(mixRef, Math.Abs(m));
            }
        }
        _output.WriteLine($"rows {rows}: mixed max |ref| {mixRef:E3}, error vs the rounded reference {mixRounded / mixRef:E3}, "
            + $"vs the unrounded {mixPlain / mixRef:E3}; inject max |ref| {injRef:E3}, {injRounded / injRef:E3} / {injPlain / injRef:E3}");
        Assert.True(mixRounded / mixRef < 5e-4, $"mixed vs the rounded reference: {mixRounded / mixRef:E3}");
        Assert.True(injRounded / injRef < 1e-4, $"inject vs the rounded reference: {injRounded / injRef:E3}");
        Assert.True(mixPlain / mixRef < 1e-3, $"mixed vs the unrounded reference: {mixPlain / mixRef:E3}");
        Assert.True(injPlain / injRef < 1e-3, $"inject vs the unrounded reference: {injPlain / injRef:E3}");
    }
}
