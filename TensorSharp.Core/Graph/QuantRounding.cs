// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.CompilerServices;

namespace TensorSharp.Graph
{
    /// <summary>
    /// <see cref="GraphOp.QuantRound"/>'s arithmetic on the host: DeepSeek V4.1's trained cache rounding, a port of
    /// TensorSharp.GGML.Native/dsv41_quant.h operation for operation (BF16, a block scale, an FP8 or FP4 code, the value
    /// decoded and rounded to BF16 again). Every executor's kernel answers these bits; the conformance tests hold them to it.
    /// </summary>
    public static class QuantRounding
    {
        /// <summary>FP8 E4M3 values with an E8M0 (power of two) scale, blocks of 32 (the raw cache rows).</summary>
        public const int Fp8 = 0;

        /// <summary>MXFP4: E2M1 values with an E8M0 scale, blocks of 32 (the indexer's queries and keys).</summary>
        public const int Mxfp4 = 1;

        /// <summary>NVFP4: E2M1 values with an E4M3 scale, blocks of 16 (the compressed cache rows).</summary>
        public const int Nvfp4 = 2;

        /// <summary>The values one scale covers in <paramref name="mode"/>.</summary>
        public static int Block(int mode) => mode switch
        {
            Fp8 or Mxfp4 => 32,
            Nvfp4 => 16,
            _ => throw new ArgumentOutOfRangeException(nameof(mode), mode, "QuantRound's mode is 0 (FP8), 1 (MXFP4) or 2 (NVFP4)"),
        };

        /// <summary>Rounds to BF16 (to nearest, ties to even) and back; NaN and infinities keep their bits.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Bf16(float value)
        {
            uint bits = BitConverter.SingleToUInt32Bits(value);
            if ((bits & 0x7f800000u) != 0x7f800000u)
                bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
            return BitConverter.UInt32BitsToSingle(bits);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float RoundEvenPositive(float value)
        {
            float whole = MathF.Floor(value);
            float fraction = value - whole;
            return whole + (fraction > 0.5f || (fraction == 0.5f && ((int)whole & 1) != 0) ? 1f : 0f);
        }

        /// <summary>Finite E4M3: round to nearest, ties to even, saturating at 448 (frexp's exponent is ilogb + 1).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float E4M3(float value)
        {
            // fminf's answer: a NaN magnitude saturates too.
            float magnitude = MathF.Abs(value);
            if (!(magnitude < 448f)) magnitude = 448f;
            int exponent = MathF.ILogB(MathF.Max(magnitude, 0.015625f)) + 1;
            float step = MathF.ScaleB(1f, exponent - 4);
            return MathF.CopySign(RoundEvenPositive(magnitude / step) * step, value);
        }

        /// <summary>E2M1: magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; the inclusive boundaries alternate so a midpoint picks an even code.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float E2M1(float value)
        {
            float m = MathF.Abs(value);
            float rounded = m <= .25f ? 0f : m < .75f ? .5f :
                m <= 1.25f ? 1f : m < 1.75f ? 1.5f :
                m <= 2.5f ? 2f : m < 3.5f ? 3f :
                m <= 5.0f ? 4f : 6f;
            return MathF.CopySign(rounded, value);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float CeilPow2(float value)
        {
            uint bits = BitConverter.SingleToUInt32Bits(value);
            int exponent = (int)((bits >> 23) & 255u) - 127 + ((bits & 0x7fffffu) != 0 ? 1 : 0);
            return MathF.ScaleB(1f, exponent);
        }

        /// <summary>A block's scale from its largest BF16 magnitude (a number: NaNs are left out of it).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Scale(float amax, int mode)
        {
            if (mode == Fp8) return CeilPow2(MathF.Max(amax, 1e-4f) * (1f / 448f));
            if (mode == Mxfp4) return CeilPow2(MathF.Max(amax, 6f * MathF.ScaleB(1f, -126)) * (1f / 6f));
            return E4M3(MathF.Max(amax, 6f * MathF.ScaleB(1f, -9)) / 6f);
        }

        /// <summary>One BF16 value coded at <paramref name="scale"/>, decoded and rounded to BF16. A division, never a reciprocal:
        /// the NVFP4 scale is no power of two, and a reciprocal's rounding moves exact FP4 midpoints across a bin.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Value(float value, float scale, int mode)
        {
            float normalized = value / scale;
            float coded = mode == Fp8 ? E4M3(normalized) : E2M1(normalized);
            return Bf16(coded * scale);
        }

        /// <summary>Rounds <paramref name="values"/> in place, block by block (its length a whole number of blocks).</summary>
        public static void Round(Span<float> values, int mode)
        {
            int block = Block(mode);
            if (values.Length % block != 0)
                throw new ArgumentException($"QuantRound mode {mode} rounds whole blocks of {block} values; {values.Length} is not.", nameof(values));
            Span<float> group = stackalloc float[32];
            for (int start = 0; start < values.Length; start += block)
            {
                float amax = 0f;
                for (int i = 0; i < block; i++)
                {
                    float v = Bf16(values[start + i]);
                    group[i] = v;
                    float m = MathF.Abs(v);
                    if (m > amax) amax = m;   // fmaxf's answer: a NaN leaves the maximum alone
                }
                float scale = Scale(amax, mode);
                for (int i = 0; i < block; i++) values[start + i] = Value(group[i], scale, mode);
            }
        }
    }
}
