// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;
using Tensor = TensorSharp.Tensor;

namespace InferenceWeb.Tests;

/// <summary>
/// A projector's tensors read as F32 in place by several workers (<see cref="DenseTensorReads"/>, the towers' shared loader
/// <see cref="NetworkWeights.LoadGguf"/>) hold exactly the values the one-tensor-at-a-time load gave: the whole tensor's
/// bytes read into an array and converted by one call.
/// </summary>
public sealed class DenseTensorReadsTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-dense-reads-{Guid.NewGuid():N}");
    private readonly CpuAllocator _allocator = new(BlasEnum.DotNet);

    public DenseTensorReadsTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>Tensors of every format a projector file stores, among them one of more than one piece (over 4 M values),
    /// one of a single value and one of three dimensions.</summary>
    private string WriteFile()
    {
        var tensors = new List<SyntheticGguf.Tensor>
        {
            SyntheticGguf.Gen("v.f32.weight", 0.5f, 96, 40),
            Typed(SyntheticGguf.Gen("v.f16.large.weight", 0.3f, 2048, 2304), SyntheticGguf.GgmlType.F16),
            Typed(SyntheticGguf.Gen("v.bf16.weight", 0.2f, 256, 33), SyntheticGguf.GgmlType.BF16),
            Typed(SyntheticGguf.Gen("v.q8.weight", 0.4f, 128, 65), SyntheticGguf.GgmlType.Q8_0),
            SyntheticGguf.Blocks("v.q4k.weight", SyntheticGguf.GgmlType.Q4_K, 0.1f, 512, 9),
            Typed(SyntheticGguf.Gen("v.scalar.input_min", 3f, 1), SyntheticGguf.GgmlType.F16),
            Typed(SyntheticGguf.Gen("v.conv.weight", 0.7f, 3, 3, 4, 16), SyntheticGguf.GgmlType.F16),
            SyntheticGguf.Gen("a.other.weight", 0.5f, 64, 8),
            // Three Q8_0 projections of one input width, 5.3 MB each (more than one 4 MB piece), apart in the file.
            Typed(SyntheticGguf.Gen("v.fuse.a.weight", 0.4f, 64, 2500), SyntheticGguf.GgmlType.Q8_0),
            SyntheticGguf.Gen("a.between.weight", 0.5f, 32, 4),
            Typed(SyntheticGguf.Gen("v.fuse.b.weight", 0.4f, 64, 2500), SyntheticGguf.GgmlType.Q8_0),
            Typed(SyntheticGguf.Gen("v.fuse.c.weight", 0.4f, 64, 2500), SyntheticGguf.GgmlType.Q8_0),
        };
        string path = Path.Combine(_dir, "projector.gguf");
        SyntheticGguf.Write(path, new List<SyntheticGguf.Kv> { new SyntheticGguf.Str { Key = "general.architecture", V = "clip" } }, tensors);
        return path;
    }

    private static SyntheticGguf.Tensor Typed(SyntheticGguf.Tensor tensor, SyntheticGguf.GgmlType type)
    {
        tensor.Type = type;
        return tensor;
    }

    /// <summary>The values as they were loaded before: the tensor's bytes in an array, one conversion call.</summary>
    private static float[] Reference(GgufFile file, GgufTensorInfo info)
    {
        var values = new float[info.NumElements];
        if (info.Type == GgmlTensorType.F32) file.ReadTensorDataToFloat32(info, values, values.LongLength);
        else NativeDequant.DequantizeToFloat32((int)info.Type, file.ReadTensorData(info), 0, values, 0, values.LongLength);
        return values;
    }

    private static unsafe float[] ValuesOf(Tensor tensor)
    {
        var values = new float[tensor.ElementCount()];
        new ReadOnlySpan<float>(TensorComputePrimitives.GetFloatPointer(tensor), values.Length).CopyTo(values);
        return values;
    }

    private static void AssertSameBits(float[] expected, float[] actual, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            if (BitConverter.SingleToUInt32Bits(expected[i]) != BitConverter.SingleToUInt32Bits(actual[i]))
                Assert.Fail($"{name}[{i}]: {actual[i]:R} is not {expected[i]:R}");
    }

    [Theory]
    [InlineData(true, false, 0)]
    [InlineData(true, false, 1)]
    [InlineData(false, false, 0)]
    [InlineData(true, true, 3)]
    [InlineData(false, true, 5)]
    public void EveryTensorHoldsTheValuesOfTheWholeTensorConversion(bool useMapping, bool managed, int workers)
    {
        using var file = new GgufFile(WriteFile());
        var requests = new List<DenseTensorReads.Request>();
        var tensors = new List<Tensor>();
        try
        {
            foreach (GgufTensorInfo info in file.Tensors.Values)
            {
                Tensor tensor = DenseTensorReads.NewTensorFor(_allocator, info);
                tensors.Add(tensor);
                requests.Add(new DenseTensorReads.Request(info, tensor));
            }
            DenseTensorReads.Fill(file, requests, workers, managedConversion: managed, useMapping: useMapping);

            Assert.True(requests.Count >= 8);
            foreach (DenseTensorReads.Request request in requests)
            {
                float[] expected = Reference(file, request.Info);
                AssertSameBits(expected, ValuesOf(request.Destination), request.Info.Name);
                // TensorSharp's shape: the file's extents, outermost first.
                ReadOnlySpan<long> sizes = request.Destination.Sizes;
                for (int d = 0; d < sizes.Length; d++)
                    Assert.Equal((long)request.Info.Shape[sizes.Length - 1 - d], sizes[d]);
            }
        }
        finally
        {
            foreach (Tensor tensor in tensors) tensor.Dispose();
        }
    }

    [Fact]
    public void NearestTf32RoundsAsTheWeightSetDoes()
    {
        using var file = new GgufFile(WriteFile());
        GgufTensorInfo info = file.Tensors["v.f16.large.weight"];
        using Tensor tensor = DenseTensorReads.NewTensorFor(_allocator, info);
        DenseTensorReads.Fill(file, new[] { new DenseTensorReads.Request(info, tensor, NearestTf32: true) });

        float[] expected = Reference(file, info);
        for (int i = 0; i < expected.Length; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(expected[i]);
            if ((bits & 0x7F800000u) != 0x7F800000u) expected[i] = BitConverter.UInt32BitsToSingle((bits + 0x1000u) & 0xFFFFE000u);
        }
        AssertSameBits(expected, ValuesOf(tensor), info.Name);
    }

    [Fact]
    public void ADestinationOfAnotherSizeIsRefused()
    {
        using var file = new GgufFile(WriteFile());
        GgufTensorInfo info = file.Tensors["v.f32.weight"];
        using var wrong = new Tensor(_allocator, DType.Float32, 7);
        Assert.Throws<ArgumentException>(() => DenseTensorReads.Fill(file, new[] { new DenseTensorReads.Request(info, wrong) }));
    }

    [Fact]
    public void TheSharedLoaderAddsTheSameWeightsInTheFilesOrder()
    {
        using var file = new GgufFile(WriteFile());
        // As F32 tensors (ProductsAsF32: the Gemma 4 tower's setting), and as each backend keeps them.
        foreach (bool asF32 in new[] { true, false })
        {
            using var together = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = asF32 };
            using var oneByOne = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = asF32 };
            int loaded = together.LoadGguf(file, name => name.StartsWith("v.", StringComparison.Ordinal));
            var expectedNames = new List<string>();
            foreach (GgufTensorInfo info in file.Tensors.Values)
            {
                if (!info.Name.StartsWith("v.", StringComparison.Ordinal)) continue;
                oneByOne.LoadTensor(file, info.Name);
                expectedNames.Add(info.Name);
            }

            Assert.Equal(expectedNames.Count, loaded);
            Assert.Equal(expectedNames, together.Names);
            Assert.Equal(oneByOne.DenseBytes, together.DenseBytes);
            Assert.Equal(oneByOne.QuantizedBytes, together.QuantizedBytes);
            foreach (string name in expectedNames)
            {
                NetworkWeight a = together.Get(name), b = oneByOne.Get(name);
                Assert.Equal(b.Ne, a.Ne);
                Assert.Equal(b.Quantized != null, a.Quantized != null);
                if (a.Dense != null)
                    AssertSameBits(Reference(file, file.Tensors[name]), ValuesOf(a.Dense), name);
                else
                    AssertSameBytes(file.ReadTensorData(file.Tensors[name]), a.Quantized, name);
            }
        }
    }

    private static unsafe void AssertSameBytes(byte[] expected, QuantizedWeight actual, string name)
    {
        Assert.Equal(expected.LongLength, actual.RawBytes);
        Assert.True(new ReadOnlySpan<byte>((void*)actual.Data, expected.Length).SequenceEqual(expected), $"{name}: the kept blocks are not the file's");
    }

    /// <summary>A reorder that is easy to check and its own inverse: every row of <paramref name="rowBytes"/> bytes swapped
    /// with its neighbour.</summary>
    private static void SwapRowPairs(Span<byte> raw, int rowBytes)
    {
        var swap = new byte[rowBytes];
        for (int at = 0; at + 2 * rowBytes <= raw.Length; at += 2 * rowBytes)
        {
            raw.Slice(at, rowBytes).CopyTo(swap);
            raw.Slice(at + rowBytes, rowBytes).CopyTo(raw.Slice(at, rowBytes));
            swap.CopyTo(raw.Slice(at + rowBytes, rowBytes));
        }
    }

    [Theory]
    [InlineData("v.f32.weight", true)]
    [InlineData("v.f16.large.weight", true)]
    [InlineData("v.q8.weight", true)]
    [InlineData("v.bf16.weight", false)]
    [InlineData("v.q8.weight", false)]
    public void ATransformedTensorIsWhatTheRawAddGaveForTheTransformedBytes(string name, bool asF32)
    {
        using var file = new GgufFile(WriteFile());
        GgufTensorInfo info = file.Tensors[name];
        int rowBytes = checked((int)(file.GetTensorByteCount(info) / (long)info.Shape[1]));
        using var loaded = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = asF32 };
        using var reference = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = asF32 };

        int count = loaded.LoadGguf(file, n => n == name || n == "v.conv.weight",
            n => n == name ? (RawBytesTransform)(raw => SwapRowPairs(raw, rowBytes)) : null);
        // As the towers did it: the bytes read, reordered, then added raw (an F32 tensor: as values).
        byte[] bytes = file.ReadTensorData(info);
        SwapRowPairs(bytes, rowBytes);
        if (info.Type == GgmlTensorType.F32)
        {
            var values = new float[info.NumElements];
            Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
            reference.AddF32(name, values, (long)info.Shape[0], (long)info.Shape[1]);
        }
        else reference.AddRaw(name, (int)info.Type, bytes, (long)info.Shape[0], (long)info.Shape[1]);

        Assert.Equal(2, count);
        NetworkWeight a = loaded.Get(name), b = reference.Get(name);
        Assert.Equal(b.Ne, a.Ne);
        Assert.Equal(b.Quantized != null, a.Quantized != null);
        if (a.Dense != null) AssertSameBits(ValuesOf(b.Dense), ValuesOf(a.Dense), name);
        else AssertSameBytes(bytes, a.Quantized, name);
        // The tensor beside it was read as stored.
        AssertSameBits(Reference(file, file.Tensors["v.conv.weight"]), ValuesOf(loaded.Get("v.conv.weight").Dense), "v.conv.weight");
    }

    /// <param name="workers">0 and more: filled together by that many (0: the default); -1: by asking for the bytes; -2: by
    /// asking for the key that is their address.</param>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(-1)]
    [InlineData(-2)]
    public unsafe void DeferredFusionCopiesGiveTheBytesOfTheImmediateCopy(int workers)
    {
        using var file = new GgufFile(WriteFile());
        // Views of the file's mapping that are not adjacent there (other tensors lie between them), as a layer's gate and up
        // or q, k and v are in a GGUF.
        QuantizedWeight View(string name)
        {
            GgufTensorInfo info = file.Tensors[name];
            Assert.True(file.TryGetTensorDataPointer(info, out IntPtr pointer));
            return QuantizedWeight.CreateExternalView(pointer, file.GetTensorByteCount(info), (int)info.Type, (long)info.Shape[0], (long)info.Shape[1], file);
        }
        QuantizedWeight[] sources = { View("v.fuse.c.weight"), View("v.fuse.a.weight"), View("v.fuse.b.weight") };
        Assert.False(QuantizedWeight.TryCreateConcatenatedView(out _, sources));
        Assert.True(QuantizedWeight.TryConcatDeferred(sources, out QuantizedWeight deferred));
        Assert.True(QuantizedWeight.TryConcatDeferred(sources, out QuantizedWeight released));
        using QuantizedWeight immediate = QuantizedWeight.ConcatOrCreateCopy(sources);
        using (deferred)
        {
            Assert.True(deferred.IsUnfilled);
            Assert.True(deferred.HasHostData);
            Assert.Equal(immediate.RawBytes, deferred.RawBytes);
            Assert.Equal(immediate.Ne0, deferred.Ne0);
            Assert.Equal(immediate.Ne1, deferred.Ne1);
            Assert.Equal(immediate.GgmlType, deferred.GgmlType);
            // Until it is filled its bytes are ranges of the file, one after another in the weight.
            Assert.True(deferred.TryGetFileRanges(file, out var ranges));
            Assert.Equal(sources.Select(s => s.RawBytes), ranges.Select(r => r.Bytes));
            Assert.Equal(sources.Select(s => (s.Data, s.RawBytes)), ranges.Select(r => (file.MappingsMade()[0].Base + (nint)r.Offset, r.Bytes)));
            // Weights fused together are filled together; one whose bytes something asks for first fills itself.
            if (workers >= 0) Assert.Equal(immediate.RawBytes, QuantizedWeight.FillAll(new[] { deferred, immediate }, workers));
            else if (workers == -2) Assert.Equal(deferred.HostAddress, deferred.CacheKey);
            Assert.True(new ReadOnlySpan<byte>((void*)deferred.Data, checked((int)deferred.RawBytes))
                .SequenceEqual(new ReadOnlySpan<byte>((void*)immediate.Data, checked((int)immediate.RawBytes))));
            Assert.False(deferred.IsUnfilled);
            Assert.False(deferred.TryGetFileRanges(file, out _));
            Assert.Equal(0, QuantizedWeight.FillAll(new[] { deferred, immediate }, workers));
        }
        // A key of its own (a device copy's) does not stand for the bytes: it is given without reading them. One released
        // unfilled never reads them.
        IntPtr key = released.EnsureDeviceCacheKey();
        Assert.NotEqual(released.HostAddress, key);
        Assert.Equal(key, released.CacheKey);
        Assert.True(released.IsUnfilled);
        released.ReleaseHostData();
        Assert.False(released.HasHostData);
        Assert.False(released.IsUnfilled);
        Assert.Equal(IntPtr.Zero, released.Data);
        Assert.Equal(0, QuantizedWeight.FillAll(new[] { released }, workers));
        released.Dispose();
        // A source that owns its bytes would be gone before a deferred copy ran: it is copied at once instead.
        using var owned = new QuantizedWeight(file.ReadTensorData(file.Tensors["v.fuse.a.weight"]), (int)GgmlTensorType.Q8_0, 64, 2500);
        Assert.False(QuantizedWeight.TryConcatDeferred(new[] { owned, sources[2] }, out _));
        foreach (QuantizedWeight source in sources) source.Dispose();
    }

    [Fact]
    public void ANameAlreadyLoadedFailsTheLoadAndKeepsTheSet()
    {
        using var file = new GgufFile(WriteFile());
        using var weights = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = true };
        weights.LoadTensor(file, "v.q8.weight");

        Assert.Throws<InvalidOperationException>(() => weights.LoadGguf(file, name => name.StartsWith("v.", StringComparison.Ordinal)));
        // The tensors before the repeated name were added; the set still answers for them.
        Assert.True(weights.Contains("v.q8.weight"));
        Assert.True(weights.Contains("v.f32.weight"));
        Assert.False(weights.Contains("v.conv.weight"));
    }
}
