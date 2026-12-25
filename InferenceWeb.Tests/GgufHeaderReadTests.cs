// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// The GGUF header is parsed out of one large buffer (GgufFile.HeaderReader: a megabyte at a time, arrays of numbers read
/// in one piece). A header several buffers long, with strings and arrays that cross the buffer's edges, reads back as it
/// was written, and a file cut inside its header is refused as it was.
/// </summary>
public sealed class GgufHeaderReadTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-gguf-header-{Guid.NewGuid():N}");

    public GgufHeaderReadTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>xorshift32: the same header every run.</summary>
    private struct Xorshift
    {
        private uint _s;
        public Xorshift(uint seed) => _s = seed;
        public uint Next()
        {
            _s ^= _s << 13;
            _s ^= _s >> 17;
            _s ^= _s << 5;
            return _s;
        }
        public float Normalish(float scale) => (float)((Next() / 4294967296.0 + Next() / 4294967296.0 - 1.0) * scale);
    }

    private sealed class Written
    {
        public required string Path { get; init; }
        public required string[] Tokens { get; init; }
        public required float[] Scores { get; init; }
        public required int[] Types { get; init; }
        public required uint[] Ids { get; init; }
        public required ulong[] Offsets { get; init; }
        public required bool[] Flags { get; init; }
        public required List<SyntheticGguf.Tensor> Tensors { get; init; }
    }

    /// <summary>A header of about 9 MB: a vocabulary of 200,000 strings of 0 to 60 bytes (one, two and four byte code
    /// points), its scores and types, and arrays of the other element types, between scalar values.</summary>
    private Written Write()
    {
        var rng = new Xorshift(0xC0FFEE);
        var tokens = new string[200_000];
        string[] pieces = { "a", "é", "漢", "😀", " ", "</s>", "▁the", "" };
        var builder = new System.Text.StringBuilder();
        for (int i = 0; i < tokens.Length; i++)
        {
            builder.Clear();
            for (int n = (int)(rng.Next() % 12); n > 0; n--) builder.Append(pieces[rng.Next() % pieces.Length]);
            tokens[i] = builder.ToString();
        }
        // One string longer than the reader's megabyte buffer.
        tokens[777] = new string('x', 1_300_000);
        var scores = new float[tokens.Length];
        var types = new int[tokens.Length];
        for (int i = 0; i < scores.Length; i++)
        {
            scores[i] = rng.Normalish(10f);
            types[i] = (int)(rng.Next() % 7) - 1;
        }
        var ids = new uint[300_001];
        var offsets = new ulong[70_003];
        var flags = new bool[1_000_003];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next();
        for (int i = 0; i < offsets.Length; i++) offsets[i] = ((ulong)rng.Next() << 32) | rng.Next();
        for (int i = 0; i < flags.Length; i++) flags[i] = (rng.Next() & 1) != 0;

        var kv = new List<SyntheticGguf.Kv>
        {
            new SyntheticGguf.Str { Key = "general.architecture", V = "header-test" },
            new SyntheticGguf.U32 { Key = "test.count", V = 4_000_000_123u },
            new SyntheticGguf.StrArr { Key = "tokenizer.ggml.tokens", V = tokens },
            new SyntheticGguf.F32 { Key = "test.eps", V = 1e-6f },
            new SyntheticGguf.F32Arr { Key = "tokenizer.ggml.scores", V = scores },
            new SyntheticGguf.I32Arr { Key = "tokenizer.ggml.token_type", V = types },
            new SyntheticGguf.Bool { Key = "test.flag", V = true },
            new SyntheticGguf.U32Arr { Key = "test.ids", V = ids },
            new SyntheticGguf.U64Arr { Key = "test.offsets", V = offsets },
            new SyntheticGguf.BoolArr { Key = "test.flags", V = flags },
            new SyntheticGguf.Str { Key = "test.last", V = "the last value" },
        };
        var tensors = new List<SyntheticGguf.Tensor>();
        for (int i = 0; i < 300; i++)
            tensors.Add(SyntheticGguf.Gen($"blk.{i}.some.fairly.long.tensor.name.weight", 0.5f, 4 + i % 5, 3));
        string path = Path.Combine(_dir, "header.gguf");
        SyntheticGguf.Write(path, kv, tensors);
        return new Written { Path = path, Tokens = tokens, Scores = scores, Types = types, Ids = ids, Offsets = offsets, Flags = flags, Tensors = tensors };
    }

    [Fact]
    public void AHeaderSeveralBuffersLongReadsBackAsWritten()
    {
        Written written = Write();
        using var file = new GgufFile(written.Path);

        Assert.Equal("header-test", file.GetString("general.architecture"));
        Assert.Equal(4_000_000_123u, file.GetUint32("test.count", 0));
        Assert.Equal(1e-6f, file.GetFloat32("test.eps", 0f));
        Assert.Equal(true, file.Metadata["test.flag"]);
        Assert.Equal("the last value", file.GetString("test.last"));
        Assert.Equal(written.Tokens, (string[])file.Metadata["tokenizer.ggml.tokens"]);
        Assert.Equal(written.Scores, (float[])file.Metadata["tokenizer.ggml.scores"]);
        Assert.Equal(written.Types, (int[])file.Metadata["tokenizer.ggml.token_type"]);
        Assert.Equal(written.Ids, (uint[])file.Metadata["test.ids"]);
        Assert.Equal(written.Offsets, (ulong[])file.Metadata["test.offsets"]);
        Assert.Equal(written.Flags, (bool[])file.Metadata["test.flags"]);

        // The tensor table after the values, and the data it points at (the data offset follows from where the table ends).
        Assert.Equal(written.Tensors.Count, file.Tensors.Count);
        foreach (SyntheticGguf.Tensor tensor in written.Tensors)
        {
            GgufTensorInfo info = file.Tensors[tensor.Name];
            Assert.Equal(tensor.Dims, info.Shape);
            var values = new float[info.NumElements];
            file.ReadTensorDataToFloat32(info, values, values.LongLength);
            Assert.Equal(tensor.Data, values);
        }
    }

    /// <summary>The shapes a file with these dimensions in its tensor table reads as, by tensor.</summary>
    private Dictionary<string, ulong[]> ShapesOf(string name, params int[][] dims)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        var tensors = new List<SyntheticGguf.Tensor>();
        for (int i = 0; i < dims.Length; i++) tensors.Add(SyntheticGguf.Gen("t" + i, 0.5f, dims[i]));
        SyntheticGguf.Write(path, new List<SyntheticGguf.Kv> { new SyntheticGguf.Str { Key = "general.architecture", V = "header-test" } }, tensors);
        using var file = new GgufFile(path);
        foreach (SyntheticGguf.Tensor tensor in tensors)
        {
            var values = new float[file.Tensors[tensor.Name].NumElements];
            file.ReadTensorDataToFloat32(file.Tensors[tensor.Name], values, values.LongLength);
            Assert.Equal(tensor.Data, values);
        }
        return file.Tensors.ToDictionary(t => t.Key, t => t.Value.Shape);
    }

    /// <summary>ggml 1.3.0 writes all four dimensions of every tensor. A drafter converted with it ran 2.5 ms a block slower than the
    /// same weights in an older file: its matrices were not matrices to the engine, and a model's expert stacks no expert stacks.</summary>
    [Fact]
    public void InAFileGgmlPaddedToFourDimensions_TensorsHaveTheirOwn()
    {
        Dictionary<string, ulong[]> shapes = ShapesOf("padded", [8, 1, 1, 1], [8, 4, 1, 1], [8, 4, 3, 1], [4, 4, 3, 2], [8, 1, 3, 1], [1, 1, 1, 1]);
        Assert.Equal([8UL], shapes["t0"]);
        Assert.Equal([8UL, 4], shapes["t1"]);
        Assert.Equal([8UL, 4, 3], shapes["t2"]);
        Assert.Equal([4UL, 4, 3, 2], shapes["t3"]);
        Assert.Equal([8UL, 1, 3], shapes["t4"]);
        Assert.Equal([1UL], shapes["t5"]);
    }

    /// <summary>Where not every tensor has four, the file's writer chose each tensor's: a 1 at the end is part of the shape.</summary>
    [Fact]
    public void InAnyOtherFile_AOneAtTheEndStays()
    {
        Dictionary<string, ulong[]> shapes = ShapesOf("own", [8, 6, 1], [8, 4], [4, 4, 3, 1]);
        Assert.Equal([8UL, 6, 1], shapes["t0"]);
        Assert.Equal([8UL, 4], shapes["t1"]);
        Assert.Equal([4UL, 4, 3, 1], shapes["t2"]);
    }

    [Fact]
    public void ASecondOpenOfTheFileGetsItsOwnCopyOfTheVocabulary()
    {
        Written written = Write();
        string[] first, second;
        using (var file = new GgufFile(written.Path))
        {
            first = (string[])file.Metadata["tokenizer.ggml.tokens"];
            Assert.Equal(written.Tokens, first);
            // What a caller does to its array is its own business.
            first[5] = "changed by the first open's owner";
        }
        using (var file = new GgufFile(written.Path))
        {
            second = (string[])file.Metadata["tokenizer.ggml.tokens"];
            Assert.NotSame(first, second);
            Assert.Equal(written.Tokens, second);
            // Everything after the shared array is where it was: the values and the tensor table behind it.
            Assert.Equal(written.Scores, (float[])file.Metadata["tokenizer.ggml.scores"]);
            Assert.Equal("the last value", file.GetString("test.last"));
            Assert.Equal(written.Tensors.Count, file.Tensors.Count);
            GgufTensorInfo info = file.Tensors[written.Tensors[^1].Name];
            var values = new float[info.NumElements];
            file.ReadTensorDataToFloat32(info, values, values.LongLength);
            Assert.Equal(written.Tensors[^1].Data, values);
        }
        using (var file = new GgufFile(written.Path))
            Assert.Equal(written.Tokens, (string[])file.Metadata["tokenizer.ggml.tokens"]);
    }

    [Fact]
    public void AFileWrittenAgainIsReadAgain()
    {
        Written written = Write();
        using (var file = new GgufFile(written.Path))
            Assert.Equal(written.Tokens, (string[])file.Metadata["tokenizer.ggml.tokens"]);

        // Another vocabulary of as many strings at the same path (another length: another file to the reader).
        var other = new string[written.Tokens.Length];
        for (int i = 0; i < other.Length; i++) other[i] = "t" + i;
        SyntheticGguf.Write(written.Path,
            new List<SyntheticGguf.Kv>
            {
                new SyntheticGguf.Str { Key = "general.architecture", V = "header-test" },
                new SyntheticGguf.U32 { Key = "test.count", V = 4_000_000_123u },
                new SyntheticGguf.StrArr { Key = "tokenizer.ggml.tokens", V = other },
            },
            new List<SyntheticGguf.Tensor> { SyntheticGguf.Gen("w", 0.5f, 4, 3) });
        using (var file = new GgufFile(written.Path))
            Assert.Equal(other, (string[])file.Metadata["tokenizer.ggml.tokens"]);
    }

    [Fact]
    public void AFileCutInsideItsHeaderIsRefused()
    {
        Written written = Write();
        byte[] bytes = File.ReadAllBytes(written.Path);
        // Inside the first values, inside the long string, inside the arrays of numbers, inside the tensor table: found by
        // their order in the file (each array's share of the header).
        long dataStart;
        using (var whole = new GgufFile(written.Path)) dataStart = whole.DataOffset;
        foreach (double share in new[] { 0.000002, 0.0001, 0.02, 0.3, 0.55, 0.7, 0.85, 0.95, 0.999, 0.99999 })
        {
            int length = Math.Max(13, (int)(dataStart * share));
            string cut = Path.Combine(_dir, $"cut-{length}.gguf");
            File.WriteAllBytes(cut, bytes.AsSpan(0, length).ToArray());
            Exception refusal = Assert.ThrowsAny<Exception>(() => new GgufFile(cut).Dispose());
            Assert.True(refusal is EndOfStreamException or InvalidDataException, $"cut at {length}: {refusal.GetType().Name}: {refusal.Message}");
        }
    }
}
