// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading.Tasks;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// One projection of a quantized ComfyUI checkpoint as rotated INT8 rows (the weight form of
    /// <c>--diffusion-products int8</c>, native tsg_int8_rot.h): <see cref="Codes"/> holds [<see cref="Out"/>, <see cref="In"/>]
    /// int8 values of the weight rotated by a block Hadamard matrix (<see cref="Group"/> inputs a block; 1: not rotated) and
    /// <see cref="Scales"/> a scale a row, the weight's row being <c>code * scale</c> rotated back.
    /// </summary>
    /// <param name="Name">The tensor's name in the file (<c>module.weight</c>).</param>
    /// <param name="Format">The file's <c>comfy_quant</c> format: <c>int8_tensorwise</c>, <c>asym_w4a8_int8</c>, <c>w6a8_int8</c> ...</param>
    /// <param name="Bits">The bits a weight value takes in the file (8, or the packed width the codes were decoded from).</param>
    public sealed record RotatedInt8Weight(string Name, long In, long Out, int Group, IntPtr Codes, IntPtr Scales, string Format, int Bits);

    /// <summary>
    /// The quantized projections of a ComfyUI checkpoint (a <c>*_int8_convrot</c>, <c>*_w4a8</c> or <c>*_w6a8</c> safetensors
    /// file) as rotated INT8 rows. Such a file stores, for a linear module <c>m</c>, a <c>m.comfy_quant</c> tensor (the bytes
    /// of a JSON object naming the format) beside its weight:
    /// <list type="bullet">
    /// <item><c>int8_tensorwise</c>: <c>m.weight</c> I8 [out, in] and <c>m.weight_scale</c> F32 (a scale a row, [out, 1], or
    /// one for the tensor); with <c>"convrot": true</c> the rows are those of the weight rotated in blocks of
    /// <c>convrot_groupsize</c> (256). The codes and the scales are read where the file maps them.</item>
    /// <item><c>w3a8_int8</c>, <c>asym_w4a8_int8</c>, <c>w5a8_int8</c>, <c>w6a8_int8</c>: <c>m.weight</c> I8 [out, in * bits / 8]
    /// holds 3-, 4-, 5- or 6-bit codes in bit planes (a nibble plane, even column in the low nibble; then, at 5 and 6 bits, a
    /// plane of the codes' top one or two bits; at 3 bits a 2-bit plane and a 1-bit plane), <c>m.weight_s_rel</c> a scale per
    /// <c>group_size</c> inputs of a row (E4M3), <c>m.weight_s_channel</c> F32 a scale a row, and (3 and 4 bits)
    /// <c>m.weight_codebook</c> the levels the codes index (absent at 4 bits: the uniform code - 8). A value is
    /// round(level * s_rel) clamped to +-127, which is the int8 code of the rotated weight under the row's scale: they are
    /// decoded here once, into memory this object owns. These formats imply the rotation.</item>
    /// </list>
    /// </summary>
    public sealed class ComfyQuantizedSafetensors : IDisposable
    {
        private const string QuantSuffix = ".comfy_quant";
        private readonly Dictionary<string, RotatedInt8Weight> _weights = new(StringComparer.Ordinal);
        private readonly List<IntPtr> _owned = new();
        private readonly bool _decode;
        private bool _disposed;

        /// <summary>Whether <paramref name="file"/> holds a quantized module (a <c>.comfy_quant</c> tensor).</summary>
        public static bool IsQuantized(SafetensorsFile file)
        {
            ArgumentNullException.ThrowIfNull(file);
            foreach (string name in file.Tensors.Keys)
                if (name.EndsWith(QuantSuffix, StringComparison.Ordinal)) return true;
            return false;
        }

        /// <summary>Reads every quantized module of <paramref name="file"/>, which must outlive this object (the int8 rows
        /// of an <c>int8_tensorwise</c> module stay in its mapping). Throws <see cref="NotSupportedException"/>, naming the
        /// module, for a format that is not rows of int8 codes (FP8, NVFP4, <c>convrot_w4a4</c> ...).</summary>
        /// <param name="decode">False reads the modules' shapes and formats only (a probe of the header): the rows of a
        /// grouped module, which are decoded into memory this object owns, are then null.</param>
        public ComfyQuantizedSafetensors(SafetensorsFile file, bool decode = true)
        {
            ArgumentNullException.ThrowIfNull(file);
            _decode = decode;
            try
            {
                foreach (var (name, info) in file.Tensors)
                {
                    if (!name.EndsWith(QuantSuffix, StringComparison.Ordinal)) continue;
                    string module = name[..^QuantSuffix.Length];
                    RotatedInt8Weight w = Read(file, module, info);
                    _weights[w.Name] = w;
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>The quantized projections by tensor name (<c>module.weight</c>).</summary>
        public IReadOnlyDictionary<string, RotatedInt8Weight> Weights => _weights;

        /// <summary>The names of a module's side tensors, which are not weights of their own.</summary>
        public static bool IsSideTensor(string name) =>
            name.EndsWith(QuantSuffix, StringComparison.Ordinal) || name.EndsWith(".weight_scale", StringComparison.Ordinal)
            || name.EndsWith(".weight_s_rel", StringComparison.Ordinal) || name.EndsWith(".weight_s_channel", StringComparison.Ordinal)
            || name.EndsWith(".weight_codebook", StringComparison.Ordinal);

        private RotatedInt8Weight Read(SafetensorsFile file, string module, SafetensorTensorInfo quant)
        {
            string fileName = System.IO.Path.GetFileName(file.Path);
            using JsonDocument doc = JsonDocument.Parse(file.ReadRawBytes(module + QuantSuffix));
            JsonElement root = doc.RootElement;
            string format = Text(root, "format") ?? throw new NotSupportedException($"'{fileName}': {module}{QuantSuffix} names no format.");
            int bits = format switch
            {
                "int8_tensorwise" => 8,
                "w3a8_int8" => 3,
                "asym_w4a8_int8" => 4,
                "w5a8_int8" => 5,
                "w6a8_int8" => 6,
                _ => throw new NotSupportedException(
                    $"'{fileName}' stores {module} as '{format}', a ComfyUI quantization TensorSharp does not read: it reads " +
                    "int8_tensorwise (INT8 ConvRot), asym_w4a8_int8 and w3a8/w5a8/w6a8_int8 files, bf16 safetensors and GGUF."),
            };
            string weightName = module + ".weight";
            if (!file.Tensors.TryGetValue(weightName, out SafetensorTensorInfo weight) || weight.Dtype != SafetensorDtype.I8 || weight.Shape.Length != 2)
                throw new NotSupportedException($"'{fileName}': {weightName} is not the I8 matrix its {format} module needs.");
            long n = weight.Shape[0];
            if (!file.TryGetTensorDataPointer(weight, out IntPtr stored))
                throw new NotSupportedException($"'{fileName}': {weightName} could not be mapped.");
            int rotation = (int)(Number(root, "convrot_groupsize") ?? 256);
            if (bits == 8)
            {
                long k = weight.Shape[1];
                bool convrot = Flag(root, "convrot");
                return new RotatedInt8Weight(weightName, k, n, CheckGroup(convrot ? rotation : 1, k, fileName, module), stored,
                    RowScales(file, module + ".weight_scale", n, fileName), format, 8);
            }

            // Grouped codes: decoded to int8 once.
            int groupSize = (int)(Number(root, "group_size") ?? 16);
            if (!file.Tensors.TryGetValue(module + ".weight_s_rel", out SafetensorTensorInfo rel) || rel.Shape.Length != 2 || rel.Shape[0] != n)
                throw new NotSupportedException($"'{fileName}': {module}.weight_s_rel is not the [{n}, groups] grid its {format} module needs.");
            long groups = rel.Shape[1], kk = groups * groupSize;
            if (groupSize < 4 || weight.Shape[1] * 8 != kk * bits || (bits != 4 && (kk % (bits == 6 ? 32 : 64) != 0 || groupSize % 16 != 0)))
                throw new NotSupportedException(
                    $"'{fileName}': {weightName} holds {weight.Shape[1]} bytes a row, not {bits}-bit codes of {kk} inputs in groups of {groupSize}.");
            float[] relative = Floats(file, rel, fileName);
            IntPtr channel = RowScales(file, module + ".weight_s_channel", n, fileName);
            float[] levels = null;
            if (file.Tensors.TryGetValue(module + ".weight_codebook", out SafetensorTensorInfo book))
            {
                levels = Floats(file, book, fileName);
                if (levels.Length != 1 << bits || bits > 4)
                    throw new NotSupportedException($"'{fileName}': {module}.weight_codebook holds {levels.Length} levels for {bits}-bit codes.");
            }
            else if (bits == 3)
                throw new NotSupportedException($"'{fileName}': {module} has 3-bit codes and no weight_codebook.");
            IntPtr codes = IntPtr.Zero;
            if (_decode)
            {
                codes = Own(n * kk);
                // FP8 group scales (the releases'): a table of every scale byte times every level decodes a code in one read.
                IntPtr scaleBytes = IntPtr.Zero;
                if (rel.Dtype is SafetensorDtype.F8_E4M3 or SafetensorDtype.U8) file.TryGetTensorDataPointer(rel, out scaleBytes);
                if (scaleBytes != IntPtr.Zero) DecodeByTable(stored, weight.Shape[1], n, kk, bits, groupSize, scaleBytes, levels, codes);
                else Decode(stored, weight.Shape[1], n, kk, bits, groupSize, relative, levels, codes);
            }
            return new RotatedInt8Weight(weightName, kk, n, CheckGroup(rotation, kk, fileName, module), codes, channel, format, bits);
        }

        private static int CheckGroup(int group, long k, string fileName, string module)
        {
            if (group is not (1 or 4 or 16 or 64 or 256) || k % group != 0)
                throw new NotSupportedException($"'{fileName}': {module} is rotated in blocks of {group}, which is not 4, 16, 64 or 256 dividing its {k} inputs.");
            return group;
        }

        /// <summary>A module's scale a row as F32 [n]: the file's bytes where they are that, else a copy (one scale for the
        /// tensor repeated, or another float type widened).</summary>
        private IntPtr RowScales(SafetensorsFile file, string name, long n, string fileName)
        {
            if (!file.Tensors.TryGetValue(name, out SafetensorTensorInfo info))
                throw new NotSupportedException($"'{fileName}': {name} is missing.");
            long count = info.NumElements;
            if (count != n && count != 1)
                throw new NotSupportedException($"'{fileName}': {name} holds {count} scales for {n} rows.");
            if (count == n && info.Dtype == SafetensorDtype.F32 && file.TryGetTensorDataPointer(info, out IntPtr mapped)) return mapped;
            float[] values = Floats(file, info, fileName);
            IntPtr owned = Own(n * sizeof(float));
            unsafe
            {
                float* dst = (float*)owned;
                for (long i = 0; i < n; i++) dst[i] = values[count == 1 ? 0 : i];
            }
            return owned;
        }

        private static unsafe float[] Floats(SafetensorsFile file, SafetensorTensorInfo info, string fileName)
        {
            if (!file.TryGetTensorDataPointer(info, out IntPtr ptr))
                throw new NotSupportedException($"'{fileName}': {info.Name} could not be mapped.");
            long n = info.NumElements;
            var values = new float[n];
            switch (info.Dtype)
            {
                case SafetensorDtype.F32:
                    new ReadOnlySpan<float>((void*)ptr, checked((int)n)).CopyTo(values);
                    break;
                case SafetensorDtype.F16:
                    for (long i = 0; i < n; i++) values[i] = (float)BitConverter.UInt16BitsToHalf(((ushort*)ptr)[i]);
                    break;
                case SafetensorDtype.BF16:
                    for (long i = 0; i < n; i++) values[i] = BitConverter.UInt32BitsToSingle((uint)((ushort*)ptr)[i] << 16);
                    break;
                case SafetensorDtype.F8_E4M3:
                case SafetensorDtype.U8:   // E4M3 bytes written as U8 by older exporters
                    for (long i = 0; i < n; i++) values[i] = E4M3(((byte*)ptr)[i]);
                    break;
                default:
                    throw new NotSupportedException($"'{fileName}': {info.Name} is {info.Dtype}, not a float tensor.");
            }
            return values;
        }

        /// <summary>An FP8 E4M3 value: a sign, 4 exponent bits biased by 7, 3 mantissa bits; no infinities.</summary>
        public static float E4M3(byte b)
        {
            int e = (b >> 3) & 15, m = b & 7;
            float magnitude = e == 0 ? m * (1f / 512f) : (1f + m / 8f) * MathF.Pow(2f, e - 7);
            if ((b & 0x7F) == 0x7F) return float.NaN;
            return (b & 0x80) != 0 ? -magnitude : magnitude;
        }

        /// <summary>The packed codes of a grouped module to int8 rows [n, k]: code (column c of a row) from its bit planes,
        /// its level (the codebook's, or code - 2^(bits - 1)) times the row's scale of column c's group, rounded to nearest
        /// (ties to even) and clamped to +-127.</summary>
        private static unsafe void Decode(IntPtr stored, long rowBytes, long n, long k, int bits, int groupSize, float[] relative,
            float[] levels, IntPtr codes)
        {
            long groups = k / groupSize;
            int zero = 1 << (bits - 1);
            Parallel.For(0L, n, row =>
            {
                byte* src = (byte*)stored + row * rowBytes;
                sbyte* dst = (sbyte*)codes + row * k;
                for (long c = 0; c < k; c++)
                {
                    int code;
                    switch (bits)
                    {
                        case 3:
                            code = ((src[c >> 2] >> (int)(2 * (c & 3))) & 3) | (((src[(k >> 2) + (c >> 3)] >> (int)(c & 7)) & 1) << 2);
                            break;
                        case 4:
                            code = (src[c >> 1] >> (int)(4 * (c & 1))) & 15;
                            break;
                        case 5:
                            code = ((src[c >> 1] >> (int)(4 * (c & 1))) & 15) | (((src[(k >> 1) + (c >> 3)] >> (int)(c & 7)) & 1) << 4);
                            break;
                        default:
                            code = ((src[c >> 1] >> (int)(4 * (c & 1))) & 15) | (((src[(k >> 1) + (c >> 2)] >> (int)(2 * (c & 3))) & 3) << 4);
                            break;
                    }
                    float level = levels != null ? levels[code] : code - zero;
                    float v = MathF.Round(level * relative[row * groups + c / groupSize], MidpointRounding.ToEven);
                    dst[c] = float.IsNaN(v) ? (sbyte)0 : (sbyte)Math.Clamp(v, -127f, 127f);
                }
            });
        }

        /// <summary><see cref="Decode"/> for FP8 group scales, with the same values: entry [scale byte, code] of a table is
        /// the code's level times that scale, rounded and clamped (a NaN scale byte gives 0, as the cast of a NaN does).</summary>
        private static unsafe void DecodeByTable(IntPtr stored, long rowBytes, long n, long k, int bits, int groupSize, IntPtr scaleBytes,
            float[] levels, IntPtr codes)
        {
            int count = 1 << bits, zero = 1 << (bits - 1);
            var table = new sbyte[256 * count];
            for (int scale = 0; scale < 256; scale++)
            {
                float value = E4M3((byte)scale);
                for (int code = 0; code < count; code++)
                {
                    float level = levels != null ? levels[code] : code - zero;
                    float v = MathF.Round(level * value, MidpointRounding.ToEven);
                    table[scale * count + code] = float.IsNaN(v) ? (sbyte)0 : (sbyte)Math.Clamp(v, -127f, 127f);
                }
            }
            long groups = k / groupSize;
            Parallel.For(0L, n, row =>
            {
                byte* src = (byte*)stored + row * rowBytes;
                byte* scales = (byte*)scaleBytes + row * groups;
                sbyte* dst = (sbyte*)codes + row * k;
                fixed (sbyte* all = table)
                {
                    for (long g = 0; g < groups; g++)
                    {
                        sbyte* t = all + scales[g] * count;
                        long c = g * groupSize, end = c + groupSize;
                        switch (bits)
                        {
                            case 3:
                                for (; c < end; c++)
                                    dst[c] = t[((src[c >> 2] >> (int)(2 * (c & 3))) & 3) | (((src[(k >> 2) + (c >> 3)] >> (int)(c & 7)) & 1) << 2)];
                                break;
                            case 4:
                                for (; c < end; c++) dst[c] = t[(src[c >> 1] >> (int)(4 * (c & 1))) & 15];
                                break;
                            case 5:
                                for (; c < end; c++)
                                    dst[c] = t[((src[c >> 1] >> (int)(4 * (c & 1))) & 15) | (((src[(k >> 1) + (c >> 3)] >> (int)(c & 7)) & 1) << 4)];
                                break;
                            default:
                                for (; c < end; c++)
                                    dst[c] = t[((src[c >> 1] >> (int)(4 * (c & 1))) & 15) | (((src[(k >> 1) + (c >> 2)] >> (int)(2 * (c & 3))) & 3) << 4)];
                                break;
                        }
                    }
                }
            });
        }

        private IntPtr Own(long bytes)
        {
            IntPtr p;
            unsafe { p = (IntPtr)NativeMemory.AlignedAlloc(checked((nuint)bytes), 64); }
            _owned.Add(p);
            return p;
        }

        private static string Text(JsonElement root, string key) =>
            Find(root, key) is { ValueKind: JsonValueKind.String } v ? v.GetString() : null;

        private static long? Number(JsonElement root, string key) =>
            Find(root, key) is { ValueKind: JsonValueKind.Number } v && v.TryGetInt64(out long n) ? n : null;

        private static bool Flag(JsonElement root, string key) => Find(root, key) is { ValueKind: JsonValueKind.True };

        /// <summary>A key of the quantization object, or of its <c>params</c> object (both layouts are written).</summary>
        private static JsonElement? Find(JsonElement root, string key)
        {
            if (root.ValueKind != JsonValueKind.Object) return null;
            if (root.TryGetProperty(key, out JsonElement direct)) return direct;
            if (root.TryGetProperty("params", out JsonElement nested) && nested.ValueKind == JsonValueKind.Object
                && nested.TryGetProperty(key, out JsonElement inner))
                return inner;
            return null;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            unsafe
            {
                foreach (IntPtr p in _owned) NativeMemory.AlignedFree((void*)p);
            }
            _owned.Clear();
            _weights.Clear();
        }
    }
}
