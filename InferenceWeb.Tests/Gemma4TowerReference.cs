// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

namespace InferenceWeb.Tests;

/// <summary>
/// Gemma 4's vision towers in double precision over the synthetic projector's tensors, written from Hugging Face's
/// modeling_gemma4 (as eng/diffusiongemma-vision-oracle.py transcribes it), independent of the graph program: patches in raster
/// order, each linear its own input clamp, the 2-D rotary pairing channel j with j + d/4 inside each half of a head (the first
/// half by the patch's column, the second by its row, base 100), attention at scale one, tanh GELU, then the n x n average
/// pool, sqrt(width), the standardization, an unweighted RMSNorm and the projection. The unified embedder: LayerNorm (1e-5),
/// the biased patch product, LayerNorm, the position rows, LayerNorm, an unweighted RMSNorm and the projection.
/// </summary>
internal static class Gemma4TowerReference
{
    private const double Eps = 1e-6, LayerNormEps = 1e-5, RopeTheta = 100;

    /// <summary>[tokens, projection] rows of channel-first [3, height, width] pixels (recentered from [0, 1] where asked).</summary>
    public static float[] Encode(Gemma4SyntheticMmprojBuilder.Spec spec, float[] pixels, int width, int height, bool recenter = false)
        => Encode(spec, pixels, width, height, recenter, clamps: true);

    /// <summary>The tower without its activation clamps (a Hugging Face shard carries none).</summary>
    public static float[] EncodeWithoutClamps(Gemma4SyntheticMmprojBuilder.Spec spec, float[] pixels, int width, int height)
        => Encode(spec, pixels, width, height, recenter: false, clamps: false);

    private static float[] Encode(Gemma4SyntheticMmprojBuilder.Spec spec, float[] pixels, int width, int height, bool recenter, bool clamps)
    {
        var t = Gemma4SyntheticMmprojBuilder.Tensors(spec);
        double[] W(string name) => Array.ConvertAll(t[name].Data, v => (double)v);
        int h = spec.Hidden, unit = spec.Unified ? spec.Patch * spec.Merge : spec.Patch;
        int gw = width / unit, gh = height / unit, n = gw * gh, values = 3 * unit * unit;
        var patches = new double[n][];
        for (int py = 0; py < gh; py++)
            for (int px = 0; px < gw; px++)
            {
                var row = new double[values];
                for (int c = 0; c < 3; c++)
                    for (int ky = 0; ky < unit; ky++)
                        for (int kx = 0; kx < unit; kx++)
                        {
                            double v = pixels[(long)c * height * width + (long)(py * unit + ky) * width + px * unit + kx];
                            row[(c * unit + ky) * unit + kx] = recenter && !spec.Unified ? 2 * v - 1 : v;
                        }
                patches[py * gw + px] = row;
            }
        double[] table = W("v.position_embd.weight");
        double[] Position(int axis, int index) => table.AsSpan((axis * spec.MaxPosition + index) * h, h).ToArray();

        if (spec.Unified)
        {
            var rows = new double[n][];
            for (int i = 0; i < n; i++)
            {
                double[] x = LayerNorm(patches[i], W("v.patch_norm.1.weight"), W("v.patch_norm.1.bias"));
                x = Add(Linear(x, W("v.patch_embd.weight"), values, h), W("v.patch_embd.bias"));
                x = LayerNorm(x, W("v.patch_norm.2.weight"), W("v.patch_norm.2.bias"));
                x = Add(Add(x, Position(0, i % gw)), Position(1, i / gw));
                x = LayerNorm(x, W("v.patch_norm.3.weight"), W("v.patch_norm.3.bias"));
                rows[i] = Linear(RmsNorm(x, null), W("mm.input_projection.weight"), h, spec.Projection);
            }
            return Flatten(rows);
        }

        var hidden = new double[n][];
        for (int i = 0; i < n; i++)
            hidden[i] = Add(Add(Linear(patches[i], W("v.patch_embd.weight"), values, h), Position(0, i % gw)), Position(1, i / gw));
        int heads = spec.Heads, d = h / heads, half = d / 2, quarter = d / 4;
        for (int b = 0; b < spec.Blocks; b++)
        {
            string p = $"v.blk.{b}";
            double[] ClampedLinear(double[] x, string linear, int inputs, int outputs)
            {
                string k = $"{p}.{linear}";
                double Get(string s, double fallback) => clamps && t.TryGetValue($"{k}.{s}", out var v) ? v.Data[0] : fallback;
                double inMin = Get("input_min", double.NegativeInfinity), inMax = Get("input_max", double.PositiveInfinity);
                double outMin = Get("output_min", double.NegativeInfinity), outMax = Get("output_max", double.PositiveInfinity);
                double[] y = Linear(Array.ConvertAll(x, v => Math.Clamp(v, inMin, inMax)), W(k + ".weight"), inputs, outputs);
                return Array.ConvertAll(y, v => Math.Clamp(v, outMin, outMax));
            }
            var q = new double[n][]; var k = new double[n][]; var v = new double[n][];
            for (int i = 0; i < n; i++)
            {
                double[] x = RmsNorm(hidden[i], W($"{p}.ln1.weight"));
                q[i] = HeadNorm(ClampedLinear(x, "attn_q", h, h), W($"{p}.attn_q_norm.weight"), heads);
                k[i] = HeadNorm(ClampedLinear(x, "attn_k", h, h), W($"{p}.attn_k_norm.weight"), heads);
                v[i] = HeadNorm(ClampedLinear(x, "attn_v", h, h), null, heads);
                Rotate(q[i], i % gw, i / gw, heads, d);
                Rotate(k[i], i % gw, i / gw, heads, d);
            }
            var attended = new double[n][];
            for (int i = 0; i < n; i++) attended[i] = new double[h];
            for (int head = 0; head < heads; head++)
                for (int i = 0; i < n; i++)
                {
                    var scores = new double[n];
                    double max = double.NegativeInfinity;
                    for (int j = 0; j < n; j++)
                    {
                        double s = 0;
                        for (int c = 0; c < d; c++) s += q[i][head * d + c] * k[j][head * d + c];
                        scores[j] = s;
                        max = Math.Max(max, s);
                    }
                    double sum = 0;
                    for (int j = 0; j < n; j++) sum += scores[j] = Math.Exp(scores[j] - max);
                    for (int j = 0; j < n; j++)
                        for (int c = 0; c < d; c++) attended[i][head * d + c] += scores[j] / sum * v[j][head * d + c];
                }
            for (int i = 0; i < n; i++)
            {
                double[] x = Add(hidden[i], RmsNorm(ClampedLinear(attended[i], "attn_out", h, h), W($"{p}.attn_post_norm.weight")));
                double[] x2 = RmsNorm(x, W($"{p}.ln2.weight"));
                double[] gate = ClampedLinear(x2, "ffn_gate", h, spec.Intermediate), up = ClampedLinear(x2, "ffn_up", h, spec.Intermediate);
                var act = new double[gate.Length];
                for (int c = 0; c < act.Length; c++) act[c] = Gelu(gate[c]) * up[c];
                x = Add(x, RmsNorm(ClampedLinear(act, "ffn_down", spec.Intermediate, h), W($"{p}.ffn_post_norm.weight")));
                if (t.ContainsKey($"{p}.out_scale.weight")) x = Mul(x, W($"{p}.out_scale.weight"));
                hidden[i] = x;
            }
        }
        int m = spec.Merge, tx = gw / m, ty = gh / m;
        var tokens = new double[tx * ty][];
        double[] stdBias = W("v.std_bias"), stdScale = W("v.std_scale");
        for (int gy = 0; gy < ty; gy++)
            for (int gx = 0; gx < tx; gx++)
            {
                var pooled = new double[h];
                for (int ky = 0; ky < m; ky++)
                    for (int kx = 0; kx < m; kx++)
                    {
                        double[] r = hidden[(gy * m + ky) * gw + gx * m + kx];
                        for (int c = 0; c < h; c++) pooled[c] += r[c];
                    }
                for (int c = 0; c < h; c++) pooled[c] = (pooled[c] / (m * m) * Math.Sqrt(h) - stdBias[c]) * stdScale[c];
                tokens[gy * tx + gx] = Linear(RmsNorm(pooled, null), W("mm.input_projection.weight"), h, spec.Projection);
            }
        return Flatten(tokens);
    }

    private static void Rotate(double[] x, int column, int row, int heads, int d)
    {
        int half = d / 2, quarter = d / 4;
        for (int head = 0; head < heads; head++)
            for (int part = 0; part < 2; part++)
            {
                int at = head * d + part * half, position = part == 0 ? column : row;
                for (int j = 0; j < quarter; j++)
                {
                    double angle = position * Math.Pow(RopeTheta, -2.0 * j / half);
                    double a = x[at + j], b = x[at + j + quarter];
                    x[at + j] = a * Math.Cos(angle) - b * Math.Sin(angle);
                    x[at + j + quarter] = a * Math.Sin(angle) + b * Math.Cos(angle);
                }
            }
    }

    private static double Gelu(double x) => 0.5 * x * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));

    /// <summary>x [inputs] times the weight [outputs][inputs] (ggml extents [inputs, outputs]).</summary>
    private static double[] Linear(double[] x, double[] w, int inputs, int outputs)
    {
        var y = new double[outputs];
        for (int o = 0; o < outputs; o++)
        {
            double s = 0;
            for (int i = 0; i < inputs; i++) s += w[(long)o * inputs + i] * x[i];
            y[o] = s;
        }
        return y;
    }

    private static double[] RmsNorm(double[] x, double[] w)
    {
        double ms = 0;
        foreach (double v in x) ms += v * v;
        double r = 1 / Math.Sqrt(ms / x.Length + Eps);
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = x[i] * r * (w?[i] ?? 1);
        return y;
    }

    private static double[] HeadNorm(double[] x, double[] w, int heads)
    {
        int d = x.Length / heads;
        var y = new double[x.Length];
        for (int head = 0; head < heads; head++)
            RmsNorm(x.AsSpan(head * d, d).ToArray(), w).CopyTo(y, head * d);
        return y;
    }

    private static double[] LayerNorm(double[] x, double[] w, double[] b)
    {
        double mean = 0, var = 0;
        foreach (double v in x) mean += v;
        mean /= x.Length;
        foreach (double v in x) var += (v - mean) * (v - mean);
        double r = 1 / Math.Sqrt(var / x.Length + LayerNormEps);
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = (x[i] - mean) * r * w[i] + b[i];
        return y;
    }

    private static double[] Add(double[] a, double[] b)
    {
        var y = new double[a.Length];
        for (int i = 0; i < a.Length; i++) y[i] = a[i] + b[i];
        return y;
    }

    private static double[] Mul(double[] a, double[] b)
    {
        var y = new double[a.Length];
        for (int i = 0; i < a.Length; i++) y[i] = a[i] * b[i];
        return y;
    }

    private static float[] Flatten(double[][] rows)
    {
        int w = rows.Length == 0 ? 0 : rows[0].Length;
        var y = new float[rows.Length * w];
        for (int i = 0; i < rows.Length; i++)
            for (int c = 0; c < w; c++) y[i * w + c] = (float)rows[i][c];
        return y;
    }
}
