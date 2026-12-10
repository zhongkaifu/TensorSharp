// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;
using Xunit.Sdk;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaPleUvaTests
{
    private const int Width = 128, Heads = 16;

    [PleUvaTheory]
    [InlineData(2, true)]
    [InlineData(16, true)]
    [InlineData(64, false)]
    public unsafe void LookupReadsAcrossReadOnlyShards(int sequences, bool replayable)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        byte[] firstBytes = MakeFile(11);
        byte[] secondBytes = MakeFile(59);
        using var first = new Mapping(firstBytes);
        using var second = new Mapping(secondBytes);
        nint[] shards = [first.Base + 37, second.Base + 192, first.Base + 2048];
        nint[] mappings = [first.Base, second.Base, first.Base];
        long[] rows = [5, 3, 4];
        float[] lut = new float[256];
        for (int i = 0; i < lut.Length; i++)
            lut[i] = Qwen4HuggingFacePleTable.DecodeFp8((byte)i) * 0.7f;
        using var table = GgmlPleUvaTable.TryCreate(shards, mappings, rows, lut, out string reason);
        Assert.True(table != null, reason);

        float[] output = new float[sequences * Heads * Width];
        int[] ids = new int[sequences * Heads];
        fixed (float* target = output)
        fixed (int* input = ids)
        {
            using var graph = new GgmlGraph(1024, replayable);
            int indices = graph.Leaf(GgmlLeafRole.Input, GgmlType.I32, [ids.Length], nint.Zero, 0);
            Assert.True(graph.FusedBegin((int)GraphFusion.PleUvaLookup, [indices], [table!.Id], []));
            int gathered = graph.Op(GgmlGraphOp.Cast, [indices], [GgmlType.F32]);
            graph.FusedEnd([gathered]);
            graph.Output(gathered, (nint)target, output.LongLength * sizeof(float));

            for (int replay = 0; replay < (replayable ? 4 : 1); replay++)
            {
                for (int i = 0; i < ids.Length; i++) ids[i] = (i * 5 + replay * 7) % 12;
                // A compiled graph retains the table even after the registration handle is closed.
                if (replay == (replayable ? 1 : 0)) table.Dispose();
                Assert.True(graph.Run([indices], [(nint)input], [ids.LongLength * sizeof(int)]), GgmlBasicOps.LastNativeError());
                for (int i = 0; i < ids.Length; i++)
                {
                    int id = ids[i];
                    ReadOnlySpan<byte> raw = id < 5 ? firstBytes.AsSpan(37 + id * Width, Width)
                        : id < 8 ? secondBytes.AsSpan(192 + (id - 5) * Width, Width)
                        : firstBytes.AsSpan(2048 + (id - 8) * Width, Width);
                    for (int c = 0; c < Width; c++)
                        Assert.Equal(BitConverter.SingleToInt32Bits(lut[raw[c]]), BitConverter.SingleToInt32Bits(output[i * Width + c]));
                }
            }
        }
        // Graph disposal must have finished and unregistered its ranges before the mapped views can close.
        using var secondRegistration = GgmlPleUvaTable.TryCreate(shards, mappings, rows, lut, out reason);
        Assert.True(secondRegistration != null, reason);
    }

    private static byte[] MakeFile(int seed)
    {
        byte[] bytes = new byte[4096];
        new Random(seed).NextBytes(bytes);
        return bytes;
    }

    private sealed unsafe class Mapping : IDisposable
    {
        private readonly string _path = Path.GetTempFileName();
        private readonly MemoryMappedFile _file;
        private readonly MemoryMappedViewAccessor _view;
        public nint Base { get; }

        public Mapping(byte[] bytes)
        {
            File.WriteAllBytes(_path, bytes);
            _file = MemoryMappedFile.CreateFromFile(_path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            _view = _file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* pointer = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
            Base = (nint)pointer + (nint)_view.PointerOffset;
        }

        public void Dispose()
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
            _file.Dispose();
            File.Delete(_path);
        }
    }
}

[TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
[AttributeUsage(AttributeTargets.Method)]
internal sealed class PleUvaTheoryAttribute : TheoryAttribute, ITraitAttribute
{
    public string RequiresValue => nameof(BackendType.GgmlCuda);

    public PleUvaTheoryAttribute()
    {
        Skip = TestGates.GgmlPinSkip(BackendType.GgmlCuda);
        if (!OperatingSystem.IsLinux() || Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PLE_UVA") != "1")
            Skip ??= "Set TS_Q4E_CUDA_PLE_UVA=1 on a Linux CUDA worker to validate read-only host registration.";
    }
}
