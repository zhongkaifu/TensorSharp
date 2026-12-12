// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
namespace InferenceWeb.Tests;

/// <summary>
/// An independent scalar reference of the Qwen-VL vision tower over a synthetic projector
/// (<see cref="QwenVLSyntheticMmprojBuilder"/>), in double precision, written from HF transformers'
/// <c>Qwen3VLVisionModel</c> (and the per-op tower it replaced), not from the graph tower: the patches in spatial-merge block
/// order (2 x 2 blocks in raster order, (mh, mw) inside each), the conv3d patch embedding (a still image meets both temporal
/// slices), the position grid bilinearly resampled (align-corners), pre-LN blocks with the fused biased qkv, the 2-D rotary
/// (pair (i, i + d/2); the first quarter of the head turned by the row at base^(-2i / (d/2)), the second by the column),
/// full attention within the image, the GELU MLP, then post_ln and the 2 x 2 merger; DeepStack mergers after their blocks.
/// Returns [tokens, projection * (1 + taps)] rows (main then each tap), row-major.
/// </summary>
internal static class QwenVLTowerReference
{
    public static float[] Encode(QwenVLSyntheticMmprojBuilder.Spec spec, float[] first, float[] second, int height, int width,
        bool blockErf, bool mergerErf, bool withTaps, double ropeBase = 10000.0, double eps = 1e-6)
    {
        var t = QwenVLSyntheticMmprojBuilder.Tensors(spec);
        int c = spec.Hidden, heads = spec.Heads, d = c / heads, ff = spec.Intermediate, p = spec.PatchSize;
        int merge = QwenVLSyntheticMmprojBuilder.MergeSize, unit = merge * merge, side = spec.ImageSize / p;
        int gh = height / p, gw = width / p, n = gh * gw, tokens = n / unit, proj = spec.ProjectionDim;
        float[] W(string name) => t[name].Data;

        // Block order, rows and columns.
        var order = new int[n];
        var rows = new int[n];
        var cols = new int[n];
        int idx = 0;
        for (int bh = 0; bh < gh; bh += merge)
            for (int bw = 0; bw < gw; bw += merge)
                for (int mh = 0; mh < merge; mh++)
                    for (int mw = 0; mw < merge; mw++)
                    {
                        order[idx] = (bh + mh) * gw + bw + mw;
                        rows[idx] = bh + mh;
                        cols[idx] = bw + mw;
                        idx++;
                    }

        // Patch embedding: x[i, o] = b[o] + sum w0[o, c, ky, kx] f0[...] + w1[o, c, ky, kx] f1[...].
        float[] w0 = W("v.patch_embd.weight"), w1 = W("v.patch_embd.weight.1"), pb = W("v.patch_embd.bias");
        float[] f1 = second ?? first;
        var x = new double[n * c];
        for (int i = 0; i < n; i++)
        {
            int py = order[i] / gw, px = order[i] % gw;
            for (int o = 0; o < c; o++)
            {
                double acc = pb[o];
                for (int ch = 0; ch < 3; ch++)
                    for (int ky = 0; ky < p; ky++)
                        for (int kx = 0; kx < p; kx++)
                        {
                            long pix = (long)ch * height * width + (long)(py * p + ky) * width + px * p + kx;
                            int wi = ((o * 3 + ch) * p + ky) * p + kx;
                            acc += (double)w0[wi] * first[pix] + (double)w1[wi] * f1[pix];
                        }
                x[i * c + o] = acc;
            }
        }

        // Position grid, bilinear (align-corners).
        float[] pos = W("v.position_embd.weight");
        double stepH = gh > 1 ? (double)(side - 1) / (gh - 1) : 0, stepW = gw > 1 ? (double)(side - 1) / (gw - 1) : 0;
        for (int i = 0; i < n; i++)
        {
            int h = order[i] / gw, w = order[i] % gw;
            // The per-op tower and the graph tower compute the grid coordinate in float.
            float y = (float)(h * (float)stepH), xx = (float)(w * (float)stepW);
            int fy = (int)y, fx = (int)xx, cy = Math.Min(fy + 1, side - 1), cx = Math.Min(fx + 1, side - 1);
            double dy = y - fy, dx = xx - fx;
            for (int o = 0; o < c; o++)
                x[i * c + o] += (1 - dy) * (1 - dx) * pos[(fy * side + fx) * c + o] + (1 - dy) * dx * pos[(fy * side + cx) * c + o]
                    + dy * (1 - dx) * pos[(cy * side + fx) * c + o] + dy * dx * pos[(cy * side + cx) * c + o];
        }

        var taps = new List<double[]>();
        int half = d / 2, bands = half / 2;
        for (int l = 0; l < spec.Blocks; l++)
        {
            string b = $"v.blk.{l}.";
            double[] h = LayerNorm(x, n, c, W(b + "ln1.weight"), W(b + "ln1.bias"), eps);
            double[] qkv = Linear(h, n, c, W(b + "attn_qkv.weight"), W(b + "attn_qkv.bias"), 3 * c);
            for (int i = 0; i < n; i++)
                for (int part = 0; part < 2; part++)
                    for (int hd = 0; hd < heads; hd++)
                    {
                        int at = i * 3 * c + part * c + hd * d;
                        for (int j = 0; j < half; j++)
                        {
                            double angle = j < bands
                                ? rows[i] * Math.Pow(ropeBase, -2.0 * j / half)
                                : cols[i] * Math.Pow(ropeBase, -2.0 * (j - bands) / half);
                            double x0 = qkv[at + j], x1 = qkv[at + j + half], cs = Math.Cos(angle), sn = Math.Sin(angle);
                            qkv[at + j] = x0 * cs - x1 * sn;
                            qkv[at + j + half] = x0 * sn + x1 * cs;
                        }
                    }
            var attended = new double[n * c];
            double scale = 1.0 / Math.Sqrt(d);
            var scores = new double[n];
            for (int hd = 0; hd < heads; hd++)
                for (int i = 0; i < n; i++)
                {
                    double max = double.NegativeInfinity;
                    for (int j = 0; j < n; j++)
                    {
                        double s = 0;
                        for (int e = 0; e < d; e++) s += qkv[i * 3 * c + hd * d + e] * qkv[j * 3 * c + c + hd * d + e];
                        scores[j] = s * scale;
                        max = Math.Max(max, scores[j]);
                    }
                    double sum = 0;
                    for (int j = 0; j < n; j++) sum += scores[j] = Math.Exp(scores[j] - max);
                    for (int e = 0; e < d; e++)
                    {
                        double acc = 0;
                        for (int j = 0; j < n; j++) acc += scores[j] * qkv[j * 3 * c + 2 * c + hd * d + e];
                        attended[i * c + hd * d + e] = acc / sum;
                    }
                }
            double[] o1 = Linear(attended, n, c, W(b + "attn_out.weight"), W(b + "attn_out.bias"), c);
            for (int k = 0; k < x.Length; k++) x[k] += o1[k];
            h = LayerNorm(x, n, c, W(b + "ln2.weight"), W(b + "ln2.bias"), eps);
            double[] up = Linear(h, n, c, W(b + "ffn_up.weight"), W(b + "ffn_up.bias"), ff);
            for (int k = 0; k < up.Length; k++) up[k] = Gelu(up[k], blockErf);
            double[] o2 = Linear(up, n, ff, W(b + "ffn_down.weight"), W(b + "ffn_down.bias"), c);
            for (int k = 0; k < x.Length; k++) x[k] += o2[k];
            if (withTaps && Array.IndexOf(spec.DeepStack, l) >= 0)
            {
                string m = $"v.deepstack.{l}.";
                double[] merged = LayerNorm(x, tokens, c * unit, W(m + "norm.weight"), W(m + "norm.bias"), eps);
                taps.Add(Merger(merged, tokens, c * unit, W(m + "fc1.weight"), W(m + "fc1.bias"), W(m + "fc2.weight"), W(m + "fc2.bias"),
                    proj, mergerErf));
            }
        }
        double[] post = LayerNorm(x, n, c, W("v.post_ln.weight"), W("v.post_ln.bias"), eps);
        double[] main = Merger(post, tokens, c * unit, W("mm.0.weight"), W("mm.0.bias"), W("mm.2.weight"), W("mm.2.bias"), proj, mergerErf);

        int outWidth = proj * (1 + taps.Count);
        var result = new float[tokens * outWidth];
        for (int r = 0; r < tokens; r++)
        {
            for (int k = 0; k < proj; k++) result[r * outWidth + k] = (float)main[r * proj + k];
            for (int tp = 0; tp < taps.Count; tp++)
                for (int k = 0; k < proj; k++) result[r * outWidth + (1 + tp) * proj + k] = (float)taps[tp][r * proj + k];
        }
        return result;
    }

    private static double[] Merger(double[] merged, int tokens, int width, float[] fc1, float[] b1, float[] fc2, float[] b2, int proj, bool erf)
    {
        double[] a = Linear(merged, tokens, width, fc1, b1, width);
        for (int k = 0; k < a.Length; k++) a[k] = Gelu(a[k], erf);
        return Linear(a, tokens, width, fc2, b2, proj);
    }

    /// <summary>y[i, o] = b[o] + sum_k w[o, k] x[i, k] (a GGUF weight of dims [in, out]).</summary>
    private static double[] Linear(double[] x, int rows, int inDim, float[] w, float[] b, int outDim)
    {
        var y = new double[rows * outDim];
        for (int i = 0; i < rows; i++)
            for (int o = 0; o < outDim; o++)
            {
                double acc = b[o];
                for (int k = 0; k < inDim; k++) acc += (double)w[o * inDim + k] * x[i * inDim + k];
                y[i * outDim + o] = acc;
            }
        return y;
    }

    private static double[] LayerNorm(double[] x, int rows, int width, float[] w, float[] b, double eps)
    {
        var y = new double[rows * width];
        for (int i = 0; i < rows; i++)
        {
            double mean = 0, var = 0;
            for (int k = 0; k < width; k++) mean += x[i * width + k];
            mean /= width;
            for (int k = 0; k < width; k++) var += (x[i * width + k] - mean) * (x[i * width + k] - mean);
            var /= width;
            double inv = 1.0 / Math.Sqrt(var + eps);
            for (int k = 0; k < width; k++) y[i * width + k] = (x[i * width + k] - mean) * inv * w[k] + b[k];
        }
        return y;
    }

    internal static double Gelu(double v, bool erf)
        => erf ? 0.5 * v * (1 + Erf(v / Math.Sqrt(2))) : 0.5 * v * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));

    /// <summary>erf by its Maclaurin series near 0 and its continued fraction (Lentz) beyond: well under float precision.</summary>
    internal static double Erf(double z)
    {
        double a = Math.Abs(z);
        if (a < 2.5)
        {
            double sum = 0, term = a;
            for (int k = 0; k < 80; k++)
            {
                sum += term / (2 * k + 1);
                term *= -a * a / (k + 1);
                if (Math.Abs(term) < 1e-18) break;
            }
            return Math.Sign(z) * 2 / Math.Sqrt(Math.PI) * sum;
        }
        // erfc(a) = exp(-a^2) / sqrt(pi) * 1 / (a + 1/2 / (a + 1 / (a + 3/2 / (a + ...)))).
        double f = a;
        for (int k = 60; k >= 1; k--) f = a + k / 2.0 / f;
        double erfc = Math.Exp(-a * a) / Math.Sqrt(Math.PI) / f;
        return Math.Sign(z) * (1 - erfc);
    }
}
