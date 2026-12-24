// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Threading;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;
using Tensor = TensorSharp.Tensor;

namespace InferenceWeb.Tests;

/// <summary>
/// A tower made in a <see cref="CompanionReads"/> scope has its weights read in the background: the same values as one read
/// while it is made, whoever asks for a weight's bytes waits for them, the file stays open for the reads though its opener is
/// done with it, and a read that fails is reported to whoever waits (the host, before it answers; a weight's reader) and
/// nowhere else.
/// </summary>
public sealed class CompanionReadsTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-companion-reads-{Guid.NewGuid():N}");
    private readonly CpuAllocator _allocator = new(BlasEnum.DotNet);

    public CompanionReadsTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string WriteFile(string name = "projector.gguf")
    {
        static SyntheticGguf.Tensor Typed(SyntheticGguf.Tensor tensor, SyntheticGguf.GgmlType type)
        {
            tensor.Type = type;
            return tensor;
        }
        string path = Path.Combine(_dir, name);
        SyntheticGguf.Write(path, new List<SyntheticGguf.Kv> { new SyntheticGguf.Str { Key = "general.architecture", V = "clip" } },
            new List<SyntheticGguf.Tensor>
            {
                SyntheticGguf.Gen("v.f32.weight", 0.5f, 96, 40),
                Typed(SyntheticGguf.Gen("v.f16.weight", 0.3f, 512, 256), SyntheticGguf.GgmlType.F16),
                Typed(SyntheticGguf.Gen("v.q8.weight", 0.4f, 128, 64), SyntheticGguf.GgmlType.Q8_0),
                Typed(SyntheticGguf.Gen("v.conv.weight", 0.7f, 3, 3, 4, 16), SyntheticGguf.GgmlType.F16),
            });
        return path;
    }

    private static void AssertSame(NetworkWeights expected, NetworkWeights actual)
    {
        Assert.Equal(expected.Names, actual.Names);
        foreach (string name in expected.Names) Assert.Equal(expected.ReadF32(name), actual.ReadF32(name));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATowersWeightsReadInTheBackgroundAreTheSame(bool productsAsF32)
    {
        string path = WriteFile();
        using var expected = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = productsAsF32 };
        using var first = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = productsAsF32 };
        using var second = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = productsAsF32 };
        using (var file = new GgufFile(path)) expected.LoadGguf(file);

        CompanionReads reads;
        using (reads = CompanionReads.Begin())
        {
            // Two towers of one projector, each from an opening of the file its loader closes before the bytes are read.
            using (var file = new GgufFile(path)) Assert.Equal(4, first.LoadGguf(file));
            using (var file = new GgufFile(path)) second.LoadGguf(file);
        }
        // What a load outside the scope makes reads at once again.
        using (var file = new GgufFile(path))
        using (var inside = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = productsAsF32 })
        {
            inside.LoadGguf(file);
            Assert.Null(inside.Get("v.f32.weight").Reads);
        }

        Assert.Equal(expected.DenseBytes, first.DenseBytes);
        Assert.Equal(expected.QuantizedBytes, first.QuantizedBytes);
        Assert.Equal(expected.BoundBytes, first.BoundBytes);
        AssertSame(expected, first);     // whoever asks first waits
        reads.Wait();                    // and the host waits for all of them
        AssertSame(expected, second);
        File.Move(path, path + ".moved"); // (no handle left on Windows either)
    }

    [Fact]
    public void AWeightsBytesAreWaitedForAndItsExtentsAreNot()
    {
        using var gate = new ManualResetEventSlim();
        using var weights = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = true };
        float[] stored;
        CompanionReads reads;
        var file = new GgufFile(WriteFile());
        stored = new float[file.Tensors["v.f32.weight"].NumElements];
        file.ReadTensorDataToFloat32(file.Tensors["v.f32.weight"], stored, stored.LongLength);
        using (reads = CompanionReads.Begin())
            weights.LoadGguf(file, null, name => name == "v.f32.weight" ? (RawBytesTransform)(_ => gate.Wait()) : null);
        file.Dispose();
        try
        {
            // Made, with its shapes and views, while its reads are held up.
            NetworkWeight weight = weights.Get("v.f32.weight"), view = weights.Reshaped("v.f32.weight", 48), rows = weights.RowBlock("v.f32.weight", 8, 4);
            Assert.Equal(new long[] { 96, 40 }, weight.Ne);
            Assert.Equal(80, view.Rows);
            Assert.False(weight.IsQuantized);
            var asked = new[] { weight, view, rows }.Select(w => Task.Run(() => w.Dense)).ToArray();
            Task host = Task.Run(reads.Wait);
            Assert.False(Task.WaitAll(asked.Append(host).ToArray(), 200), "nothing has been read yet");
            Assert.All(asked, task => Assert.False(task.IsCompleted));
            gate.Set();
            Assert.True(Task.WaitAll(asked.Append(host).ToArray(), TimeSpan.FromSeconds(30)));
        }
        finally { gate.Set(); }
        Assert.Equal(stored, weights.ReadF32("v.f32.weight"));
        Assert.Equal(stored, weights.ReadF32("v.f32.weight@48"));
        Assert.Equal(stored.AsSpan(8 * 96, 4 * 96).ToArray(), weights.ReadF32("v.f32.weight#8+4"));
        Assert.Throws<ObjectDisposedException>(() => file.Hold());
    }

    /// <summary>What a network reads while it is made is there when its load returns, whatever the other reads still wait
    /// for.</summary>
    [Fact]
    public void TheWeightsANetworkReadsFirstDoNotWaitForTheOthers()
    {
        using var gate = new ManualResetEventSlim();
        using var weights = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = true, ReadsFirst = name => name == "v.conv.weight" };
        using var expected = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = true };
        CompanionReads reads;
        using (var file = new GgufFile(WriteFile()))
        {
            expected.LoadGguf(file);
            using (reads = CompanionReads.Begin())
                weights.LoadGguf(file, null, name => name == "v.f32.weight" ? (RawBytesTransform)(_ => gate.Wait()) : null);
        }
        try
        {
            Assert.Null(weights.Get("v.conv.weight").Reads);
            Assert.Equal(expected.ReadF32("v.conv.weight"), weights.ReadF32("v.conv.weight"));
            Assert.False(weights.Get("v.f16.weight").Reads.IsCompleted);
        }
        finally { gate.Set(); }
        reads.Wait();
        AssertSame(expected, weights);
    }

    /// <summary>A tensor loaded as F32 rows of another shape is what adding its values in that shape made.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ATensorLoadedInAnotherShapeIsItsValuesInThatShape(bool background)
    {
        using var file = new GgufFile(WriteFile());
        using var expected = new NetworkWeights(_allocator, BackendType.Cpu);
        using var loaded = new NetworkWeights(_allocator, BackendType.Cpu);
        CompanionReads reads = background ? CompanionReads.Begin() : null;
        foreach (var (name, ne) in new[] { ("v.conv.weight", new long[] { 36, 16 }), ("v.f32.weight", new long[] { 48, 2, 40 }), ("v.q8.weight", new long[] { 64, 128 }) })
        {
            GgufTensorInfo info = file.Tensors[name];
            var values = new float[info.NumElements];
            if (info.Type == GgmlTensorType.F32) file.ReadTensorDataToFloat32(info, values, values.LongLength);
            else NativeDequant.DequantizeToFloat32((int)info.Type, file.ReadTensorData(info), 0, values, 0, values.LongLength);
            NetworkWeight a = expected.AddF32(name + "#rows", values, ne), b = loaded.LoadF32(file, name, name + "#rows", ne);
            Assert.Equal(a.Ne, b.Ne);
            Assert.False(b.IsQuantized);
            Assert.Equal(a.SourceFormat, b.SourceFormat);
            Assert.Equal(a.Dense.Sizes.ToArray(), b.Dense.Sizes.ToArray());
            Assert.Equal(values, loaded.ReadF32(name + "#rows"));
        }
        reads?.Dispose();
        Assert.Equal(expected.DenseBytes, loaded.DenseBytes);
        Assert.Throws<ArgumentException>(() => loaded.LoadF32(file, "v.conv.weight", "other", 35, 16));
        Assert.False(loaded.Contains("other"));
    }

    [Fact]
    public void AReadThatFailsIsReportedToEveryoneWhoWaits()
    {
        string path = WriteFile();
        var weights = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = true };
        var after = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = true };
        CompanionReads reads;
        using (reads = CompanionReads.Begin())
        {
            using (var file = new GgufFile(path))
                weights.LoadGguf(file, null, name => name == "v.q8.weight" ? (RawBytesTransform)(_ => throw new InvalidDataException("bad block")) : null);
            using (var file = new GgufFile(path)) after.LoadGguf(file);
        }
        Assert.Equal("bad block", Assert.Throws<InvalidDataException>(reads.Wait).Message);
        Assert.Equal("bad block", Assert.Throws<InvalidDataException>(() => weights.Get("v.q8.weight").Dense).Message);
        Assert.Equal("bad block", Assert.Throws<InvalidDataException>(() => weights.Get("v.f32.weight").Dense).Message);
        // The tower queued behind it was not read: its bytes are never handed out either.
        Assert.Throws<InvalidDataException>(() => after.Get("v.f32.weight").Dense);
        // Both are released all the same.
        weights.Dispose();
        after.Dispose();
        File.Move(path, path + ".moved");
    }

    [Fact]
    public void ATowerDisposedWhileItsWeightsAreReadWaitsForTheReads()
    {
        using var gate = new ManualResetEventSlim();
        var weights = new NetworkWeights(_allocator, BackendType.Cpu) { ProductsAsF32 = true };
        bool written = false;
        using (CompanionReads.Begin())
        using (var file = new GgufFile(WriteFile()))
            weights.LoadGguf(file, null, name => name == "v.f32.weight"
                ? (RawBytesTransform)(raw => { gate.Wait(); raw.Clear(); written = true; }) : null);
        Task disposal = Task.Run(weights.Dispose);
        Assert.False(disposal.Wait(200), "the tower's memory went while its reads were writing it");
        gate.Set();
        Assert.True(disposal.Wait(TimeSpan.FromSeconds(30)));
        Assert.True(written);
    }

    /// <summary>The Gemma 4 audio tower keeps its tensors itself: what it encodes with weights read in the background is what it
    /// encodes with weights read as it is made (the encoder-free projector: frames of the waveform, normed and projected).</summary>
    [Fact]
    public void AnAudioTowerReadInTheBackgroundEncodesTheSame()
    {
        const int frame = 640, width = 32;
        string path = Path.Combine(_dir, "audio.gguf");
        SyntheticGguf.Tensor projection = SyntheticGguf.Gen("mm.a.input_projection.weight", 0.3f, frame, width);
        projection.Type = SyntheticGguf.GgmlType.F16;
        SyntheticGguf.Write(path, new List<SyntheticGguf.Kv>
        {
            new SyntheticGguf.Str { Key = "general.architecture", V = "clip" },
            new SyntheticGguf.Str { Key = "clip.audio.projector_type", V = "gemma4ua" },
            new SyntheticGguf.U32 { Key = "clip.audio.projection_dim", V = width },
        }, new List<SyntheticGguf.Tensor> { projection, SyntheticGguf.Gen("a.blk.0.conv_pw1.input_max", 2f, 1) });
        float[] samples = Enumerable.Range(0, 3 * frame - 100).Select(i => 0.1f * MathF.Sin(i * 0.17f)).ToArray();
        float[] Encode(Gemma4AudioEncoder encoder)
        {
            using Tensor embeddings = encoder.EncodeRawWaveform(samples);
            Assert.Equal(new long[] { 3, width }, embeddings.Sizes.ToArray());
            return embeddings.GetElementsAsFloat(3 * width);
        }

        float[] expected;
        using (var encoder = new Gemma4AudioEncoder(path, _allocator)) expected = Encode(encoder);
        CompanionReads reads;
        Gemma4AudioEncoder background;
        using (reads = CompanionReads.Begin()) background = new Gemma4AudioEncoder(path, _allocator);
        using (background)
        {
            Assert.Equal(expected, Encode(background));
            reads.Wait();
            Assert.Equal(expected, Encode(background));
        }
        // One nobody encodes with goes too.
        using (CompanionReads.Begin()) new Gemma4AudioEncoder(path, _allocator).Dispose();
        File.Delete(path);
    }

    [Fact]
    public void AHeldFileClosesWithItsLastHold()
    {
        var file = new GgufFile(WriteFile());
        Assert.True(file.TryGetTensorDataPointer(file.Tensors["v.f32.weight"], out IntPtr data));
        IDisposable one = file.Hold(), two = file.Hold();
        file.Dispose();
        file.Dispose();
        Assert.Throws<ObjectDisposedException>(() => file.Hold());
        one.Dispose();
        one.Dispose();
        // Still mapped for the second.
        Assert.True(file.TryResolveMapped(data, 16, out _, out _));
        two.Dispose();
        Assert.False(file.TryResolveMapped(data, 16, out _, out _));
        file.Dispose();
    }
}
