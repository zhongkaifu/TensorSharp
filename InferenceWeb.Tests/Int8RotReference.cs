// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.InteropServices;

namespace InferenceWeb.Tests;

/// <summary>
/// The definition of the rotated INT8 weight form of <c>--diffusion-products int8</c> (native tsg_int8_rot.h), written
/// independently of the native code, for the tests of every backend's kernels: the block Hadamard rotation as the
/// definition's butterflies (<see cref="Rotate"/>, single precision, the operations in the definition's order) and as the
/// explicit matrix in double precision (<see cref="Matrix"/>), and fixtures.
/// The rounding, the sums and the scaled product are <see cref="MetalWideInt8Tests.Int8ProductReference"/>'s, applied to the
/// rotated rows.
/// </summary>
internal static class Int8RotReference
{
    internal const int F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30;

    /// <summary>The rotation block the form uses for a weight of <paramref name="k"/> inputs: 256 where it divides k, else 64.</summary>
    internal static int Group(long k) => k % 256 == 0 ? 256 : 64;

    /// <summary>Rows [rows, cols] rotated in blocks of <paramref name="group"/>: a radix-4 pass a Kronecker factor of H4,
    /// (a, b, c, d) -> (h - d, h - c, h - b, h - a) with h = ((a + b) + (c + d)) / 2, each operation rounded to single.</summary>
    internal static float[] Rotate(float[] values, long rows, long cols, int group)
    {
        var v = (float[])values.Clone();
        for (long r = 0; r < rows; r++)
            for (int s = 1; s < group; s *= 4)
                for (long b = 0; b < cols; b += 4L * s)
                    for (int off = 0; off < s; off++)
                    {
                        long i = r * cols + b + off;
                        float a = v[i], bb = v[i + s], c = v[i + 2 * s], d = v[i + 3 * s];
                        float h = 0.5f * (float)((float)(a + bb) + (float)(c + d));
                        v[i] = (float)(h - d);
                        v[i + s] = (float)(h - c);
                        v[i + 2 * s] = (float)(h - bb);
                        v[i + 3 * s] = (float)(h - a);
                    }
        return v;
    }

    /// <summary>The normalized regular Hadamard matrix of size <paramref name="group"/> (a power of four): the Kronecker
    /// power of H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] / 2, in double precision.</summary>
    internal static double[,] Matrix(int group)
    {
        double[,] h4 = { { 1, 1, 1, -1 }, { 1, 1, -1, 1 }, { 1, -1, 1, 1 }, { -1, 1, 1, 1 } };
        var h = new double[1, 1] { { 1 } };
        for (int size = 1; size < group; size *= 4)
        {
            var next = new double[size * 4, size * 4];
            for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++)
                    for (int a = 0; a < 4; a++)
                        for (int b = 0; b < 4; b++)
                            next[i * 4 + a, j * 4 + b] = h[i, j] * h4[a, b] * 0.5;
            h = next;
        }
        return h;
    }

    /// <summary>A weight [k, n] of a ggml type and its values as ggml dequantizes them (F32 and F16 here; every other type
    /// through <see cref="MetalWideInt8Tests.Weight"/>): rows of small values, a peak far above every 37th row, row 5 zero.</summary>
    internal static (byte[] Bytes, float[] Values) Weight(int type, Random rng, long k, long n)
    {
        if (type != F32 && type != F16) return MetalWideInt8Tests.Weight(type, rng, k, n);
        var f = new float[k * n];
        for (long i = 0; i < f.Length; i++) f[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
        for (long r = 0; r < n; r += 37) f[r * k + rng.Next((int)k)] = 0.9f;
        Array.Clear(f, (int)(5 * k), (int)k);
        if (type == F32) return (MemoryMarshal.AsBytes(f.AsSpan()).ToArray(), f);
        var halves = new Half[f.Length];
        for (long i = 0; i < f.Length; i++)
        {
            halves[i] = (Half)f[i];
            f[i] = (float)halves[i];
        }
        return (MemoryMarshal.AsBytes(halves.AsSpan()).ToArray(), f);
    }

    /// <summary>Tokens [t, k] in [-3, 3]; token 7 all zero, token 11 with an outlier.</summary>
    internal static float[] Tokens(Random rng, long t, long k)
    {
        var x = new float[t * k];
        for (long i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * 3f;
        Array.Clear(x, (int)(7 * k), (int)k);
        x[11 * k + 5] = 4000f;
        return x;
    }

    /// <summary>A standard normal value.</summary>
    internal static double Normal(Random rng)
    {
        double u = 1.0 - rng.NextDouble(), v = rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * v);
    }

    /// <summary>The exact products [t, n] of weight rows [n, k] and tokens [t, k], in double precision.</summary>
    internal static double[] Exact(float[] w, float[] x, long t, long n, long k)
    {
        var y = new double[t * n];
        for (long ti = 0; ti < t; ti++)
            for (long ni = 0; ni < n; ni++)
            {
                double acc = 0;
                for (long ki = 0; ki < k; ki++) acc += (double)w[ni * k + ki] * x[ti * k + ki];
                y[ti * n + ni] = acc;
            }
        return y;
    }

    /// <summary>Signal to noise of <paramref name="got"/> against <paramref name="exact"/>, in dB.</summary>
    internal static double Snr(double[] exact, float[] got)
    {
        double signal = 0, noise = 0;
        for (long i = 0; i < exact.LongLength; i++)
        {
            signal += exact[i] * exact[i];
            double d = got[i] - exact[i];
            noise += d * d;
        }
        return 10.0 * Math.Log10(signal / Math.Max(noise, 1e-300));
    }
}
