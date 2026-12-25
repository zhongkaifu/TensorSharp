// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// <see cref="ComfyQuantizedSafetensors"/>: the quantized modules of a ComfyUI checkpoint as rotated INT8 rows. The files
/// are written here from the published layouts (an <c>int8_tensorwise</c> module's I8 rows and scales; a grouped module's
/// bit planes, E4M3 group scales, row scales and codebook), independently of the reader: its codes and scales must be the
/// values the layout defines.
/// </summary>
public sealed class ComfyQuantizedSafetensorsTests
{
    private const int N = 6, K = 512;

    private static (string, string, long[], byte[]) T(string name, string dtype, long[] shape, byte[] data) => (name, dtype, shape, data);

    private static void Write(string path, IEnumerable<(string Name, string Dtype, long[] Shape, byte[] Data)> tensors)
    {
        var header = new JsonObject();
        long offset = 0;
        var blobs = new List<byte[]>();
        foreach (var (name, dtype, shape, data) in tensors)
        {
            var dims = new JsonArray();
            foreach (long d in shape) dims.Add(d);
            header[name] = new JsonObject { ["dtype"] = dtype, ["shape"] = dims, ["data_offsets"] = new JsonArray(offset, offset + data.Length) };
            offset += data.Length;
            blobs.Add(data);
        }
        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString());
        using var stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((ulong)json.Length));
        stream.Write(json);
        foreach (byte[] blob in blobs) stream.Write(blob);
    }

    private static byte[] Quant(string json) => Encoding.UTF8.GetBytes(json);

    /// <summary>A module's configuration tensor: its JSON as U8 bytes (the reader checks a tensor's bytes against its shape).</summary>
    private static (string, string, long[], byte[]) Q(string module, string json)
    {
        byte[] bytes = Quant(json);
        return T(module + ".comfy_quant", "U8", new long[] { bytes.Length }, bytes);
    }
    private static byte[] Bytes<TValue>(TValue[] values) where TValue : unmanaged => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    /// <summary>The largest E4M3 magnitudes and their values, built from the format's definition.</summary>
    private static float E4M3(byte b)
    {
        int e = (b >> 3) & 15, m = b & 7;
        double v = e == 0 ? m / 8.0 * Math.Pow(2, -6) : (1 + m / 8.0) * Math.Pow(2, e - 7);
        return (float)((b & 0x80) != 0 ? -v : v);
    }

    /// <summary>Unsigned codes [N, K] in a grouped module's bit planes: a nibble plane (even column in the low nibble),
    /// then at 5 and 6 bits a plane of the top one or two bits; at 3 bits a 2-bit plane then a 1-bit plane.</summary>
    private static byte[] Pack(int[] codes, int bits)
    {
        int rowBytes = K * bits / 8;
        var packed = new byte[N * rowBytes];
        for (int n = 0; n < N; n++)
            for (int c = 0; c < K; c++)
            {
                int code = codes[n * K + c];
                int at = n * rowBytes;
                if (bits == 3)
                {
                    packed[at + c / 4] |= (byte)((code & 3) << (2 * (c % 4)));
                    packed[at + K / 4 + c / 8] |= (byte)(((code >> 2) & 1) << (c % 8));
                    continue;
                }
                packed[at + c / 2] |= (byte)((code & 15) << (4 * (c % 2)));
                if (bits == 5) packed[at + K / 2 + c / 8] |= (byte)(((code >> 4) & 1) << (c % 8));
                if (bits == 6) packed[at + K / 2 + c / 4] |= (byte)(((code >> 4) & 3) << (2 * (c % 4)));
            }
        return packed;
    }

    [Fact]
    public void AnInt8TensorwiseModuleIsItsRowsAndScalesWhereTheFileMapsThem()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-cq-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var rng = new Random(1);
            var codes = new sbyte[N * K];
            for (int i = 0; i < codes.Length; i++) codes[i] = (sbyte)rng.Next(-128, 128);
            float[] scales = Enumerable.Range(0, N).Select(i => 0.001f * (i + 1)).ToArray();
            string path = Path.Combine(dir, "m.safetensors");
            Write(path, new[]
            {
                T("blocks.0.fc.weight", "I8", new long[] { N, K }, Bytes(codes)),
                T("blocks.0.fc.weight_scale", "F32", new long[] { N, 1 }, Bytes(scales)),
                Q("blocks.0.fc", ("{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}")),
                // No rotation, one scale for the tensor (the form's block 1; the scale repeated a row).
                T("head.weight", "I8", new long[] { N, K }, Bytes(codes)),
                T("head.weight_scale", "F32", Array.Empty<long>(), Bytes(new[] { 0.25f })),
                Q("head", ("{\"format\": \"int8_tensorwise\"}")),
                // The nested layout of the configuration, a block of 64.
                T("mid.weight", "I8", new long[] { N, K }, Bytes(codes)),
                T("mid.weight_scale", "F32", new long[] { N }, Bytes(scales)),
                Q("mid", ("{\"format\": \"int8_tensorwise\", \"params\": {\"convrot\": true, \"convrot_groupsize\": 64}}")),
                T("norm.weight", "BF16", new long[] { 4 }, new byte[8]),
            });
            using var file = new SafetensorsFile(path);
            Assert.True(ComfyQuantizedSafetensors.IsQuantized(file));
            using var quantized = new ComfyQuantizedSafetensors(file);
            Assert.Equal(new[] { "blocks.0.fc.weight", "head.weight", "mid.weight" }, quantized.Weights.Keys.OrderBy(k => k, StringComparer.Ordinal));

            RotatedInt8Weight fc = quantized.Weights["blocks.0.fc.weight"];
            Assert.Equal((K, N, 256, 8, "int8_tensorwise"), ((int)fc.In, (int)fc.Out, fc.Group, fc.Bits, fc.Format));
            Assert.Equal(codes, Read<sbyte>(fc.Codes, N * K));
            Assert.Equal(scales, Read<float>(fc.Scales, N));
            Assert.True(file.TryGetTensorDataPointer(file.Tensors["blocks.0.fc.weight"], out IntPtr mapped));
            Assert.Equal(mapped, fc.Codes);   // read where the file maps them

            RotatedInt8Weight head = quantized.Weights["head.weight"];
            Assert.Equal(1, head.Group);
            Assert.Equal(Enumerable.Repeat(0.25f, N), Read<float>(head.Scales, N));
            Assert.Equal(64, quantized.Weights["mid.weight"].Group);
            Assert.True(ComfyQuantizedSafetensors.IsSideTensor("blocks.0.fc.weight_scale"));
            Assert.False(ComfyQuantizedSafetensors.IsSideTensor("norm.weight"));
        }
        finally { Directory.Delete(dir, true); }
    }

    /// <summary>The grouped formats decode to the int8 code the layout defines: the code's level (the codebook's, or the
    /// code less half its range) times the E4M3 scale of its group, rounded to nearest even and clamped to +-127.</summary>
    [Theory]
    [InlineData("w6a8_int8", 6, 32, false)]
    [InlineData("w5a8_int8", 5, 64, false)]
    [InlineData("asym_w4a8_int8", 4, 16, true)]
    [InlineData("asym_w4a8_int8", 4, 16, false)]
    [InlineData("w3a8_int8", 3, 64, true)]
    public void AGroupedModuleDecodesToTheInt8CodesItsLayoutDefines(string format, int bits, int groupSize, bool codebook)
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-cq-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var rng = new Random(bits * 7 + groupSize);
            var codes = new int[N * K];
            for (int i = 0; i < codes.Length; i++) codes[i] = rng.Next(0, 1 << bits);
            int groups = K / groupSize;
            // Group scales over E4M3's range, a subnormal and the largest value among them: products past +-127 clamp.
            var rel = new byte[N * groups];
            for (int i = 0; i < rel.Length; i++) rel[i] = (byte)rng.Next(0x28, 0x58);
            rel[0] = 0x03;
            rel[1] = 0x7E;
            float[] channel = Enumerable.Range(0, N).Select(i => 0.002f * (i + 1)).ToArray();
            float[] levels = codebook
                ? Enumerable.Range(0, 1 << bits).Select(i => (float)Math.Tanh((i + 0.5 - (1 << (bits - 1))) / (1 << (bits - 1)) * 2.0)).ToArray()
                : null;
            var tensors = new List<(string, string, long[], byte[])>
            {
                T("blocks.0.fc.weight", "I8", new long[] { N, K * bits / 8 }, Pack(codes, bits)),
                T("blocks.0.fc.weight_s_rel", "F8_E4M3", new long[] { N, groups }, rel),
                T("blocks.0.fc.weight_s_channel", "F32", new long[] { N }, Bytes(channel)),
                Q("blocks.0.fc", ($"{{\"format\": \"{format}\", \"group_size\": {groupSize}, \"convrot\": true, \"convrot_groupsize\": 256}}")),
            };
            if (codebook) tensors.Add(T("blocks.0.fc.weight_codebook", "F32", new long[] { levels.Length }, Bytes(levels)));
            string path = Path.Combine(dir, "g.safetensors");
            Write(path, tensors);

            using var file = new SafetensorsFile(path);
            using var quantized = new ComfyQuantizedSafetensors(file);
            RotatedInt8Weight w = quantized.Weights["blocks.0.fc.weight"];
            Assert.Equal((K, N, 256, bits, format), ((int)w.In, (int)w.Out, w.Group, w.Bits, w.Format));
            Assert.Equal(channel, Read<float>(w.Scales, N));
            sbyte[] got = Read<sbyte>(w.Codes, N * K);
            int clamped = 0;
            for (int n = 0; n < N; n++)
                for (int c = 0; c < K; c++)
                {
                    int code = codes[n * K + c];
                    double level = levels != null ? levels[code] : code - (1 << (bits - 1));
                    double v = Math.Round((float)level * E4M3(rel[n * groups + c / groupSize]), MidpointRounding.ToEven);
                    if (Math.Abs(v) > 127) clamped++;
                    Assert.Equal((sbyte)Math.Clamp(v, -127, 127), got[n * K + c]);
                }
            if (levels == null) Assert.True(clamped > 0, "the largest group scale clamps some codes");
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void AFormatThatIsNotRowsOfInt8CodesIsRefusedByName()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-cq-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "n.safetensors");
            Write(path, new[]
            {
                T("blocks.0.fc.weight", "U8", new long[] { 4, 8 }, new byte[32]),
                Q("blocks.0.fc", ("{\"format\": \"nvfp4\"}")),
            });
            using var file = new SafetensorsFile(path);
            var e = Assert.Throws<NotSupportedException>(() => new ComfyQuantizedSafetensors(file));
            Assert.Contains("nvfp4", e.Message, StringComparison.Ordinal);
            Assert.Contains("blocks.0.fc", e.Message, StringComparison.Ordinal);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void E4M3ValuesAreTheFormats()
    {
        Assert.Equal(0f, ComfyQuantizedSafetensors.E4M3(0x00));
        Assert.Equal(1f, ComfyQuantizedSafetensors.E4M3(0x38));
        Assert.Equal(-1f, ComfyQuantizedSafetensors.E4M3(0xB8));
        Assert.Equal(448f, ComfyQuantizedSafetensors.E4M3(0x7E));
        Assert.Equal(1f / 512f, ComfyQuantizedSafetensors.E4M3(0x01));
        Assert.Equal(1.875f, ComfyQuantizedSafetensors.E4M3(0x3F));
        Assert.True(float.IsNaN(ComfyQuantizedSafetensors.E4M3(0x7F)));
        for (int b = 0; b < 256; b++)
            if ((b & 0x7F) != 0x7F) Assert.Equal(E4M3((byte)b), ComfyQuantizedSafetensors.E4M3((byte)b));
    }

    private static unsafe TValue[] Read<TValue>(IntPtr p, int count) where TValue : unmanaged =>
        new ReadOnlySpan<TValue>((void*)p, count).ToArray();
}
