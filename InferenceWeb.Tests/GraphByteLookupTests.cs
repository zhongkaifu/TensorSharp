// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GraphByteLookupTests
{
    private const int Width = 19, Rows = 15, Count = Width * Rows, Words = (Count + 3) / 4;

    [Fact]
    public void ManagedReferenceCopiesBitsOnReplay() => Check(Managed());

    [GgmlFact(BackendType.GgmlCpu)]
    public void GgmlCpuCopiesBitsOnReplay() => CheckGgml(GgmlBackendType.Cpu);

    [GgmlFact(BackendType.GgmlCuda)]
    public void GgmlCudaCopiesBitsOnReplay() => CheckGgml(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlCuda)]
    public void GgmlCudaRefusesIncompatibleGraphRunners()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        Assert.Contains("single-device fused graph runner", Assert.Throws<NotSupportedException>(
            () => executor.Compile(Build(Words, wide: true).Program)).Message);
        Assert.Contains("single-device fused graph runner", Assert.Throws<NotSupportedException>(
            () => executor.CompileForRank(Build(Words).Program, 0)).Message);
    }

    [CudaFact]
    public void DirectCudaCopiesBitsOnReplay()
    {
        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();
        Assert.True(CudaGraphKernels.TryCreate(out CudaGraphKernels kernels, out string reason), reason);
        using (kernels) Assert.True(kernels.TakesByteLookup, "The loaded PTX must contain ByteLookup.");
        using var executor = new CudaGraphExecutor(allocator);
        Assert.True(executor.Capabilities.DeviceByteLookup);
        Check(executor);
        CheckCapturedReplay(executor, allocator);
    }

    [Fact]
    public unsafe void MissingPartialWordIsRejected()
    {
        var (program, words, lut) = Build(Words - 1);
        using var plan = Managed().Compile(program);
        fixed (int* input = new int[Words - 1])
        fixed (float* table = new float[256])
        {
            Assert.False(plan.Run([words, lut], [(nint)input, (nint)table], [(Words - 1) * sizeof(int), 256 * sizeof(float)]));
            Assert.Contains("ByteLookup requires packed I32 bytes", plan.LastError);
        }
    }

    private static ManagedGraphExecutor Managed() => new(new CpuAllocator(BlasEnum.DotNet));

    private static void CheckGgml(GgmlBackendType backend)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        Check(GgmlGraphExecutor.For(backend));
    }

    private static (GraphProgram Program, int Words, int Table) Build(int wordsCount, bool wide = false)
    {
        var builder = new GraphProgramBuilder(record: true);
        if (wide) builder.MarkWideTokenProducts();
        int words = builder.Leaf(GraphLeafRole.Input, GraphFormat.I32, [wordsCount], IntPtr.Zero, 0);
        int table = builder.Leaf(GraphLeafRole.Input, GraphFormat.F32, [256], IntPtr.Zero, 0);
        builder.Output(builder.EmitByteLookup(words, table, Width, Rows), Count);
        return (builder.ToProgram(replayable: true, reorder: false), words, table);
    }

    private static unsafe void Check(IGraphExecutor executor)
    {
        var (program, inputNode, tableNode) = Build(Words);
        using var plan = executor.Compile(program);
        for (int replay = 0; replay < 3; ++replay)
        {
            var (words, table, expected) = Inputs(replay);
            fixed (int* input = words)
            fixed (float* lookup = table)
                Assert.True(plan.Run([inputNode, tableNode], [(nint)input, (nint)lookup], [Words * sizeof(int), 256 * sizeof(float)]), plan.LastError);
            Assert.Equal(expected, plan.Outputs[0].Select(BitConverter.SingleToInt32Bits));
        }
    }

    private static void CheckCapturedReplay(CudaGraphExecutor executor, CudaAllocator allocator)
    {
        var (program, inputNode, tableNode) = Build(Words);
        using var plan = executor.Compile(program);
        using var packed = new Tensor(allocator, DType.Int32, Words);
        using var lookup = new Tensor(allocator, DType.Float32, 256);
        using var capture = new CudaPrefillGraphCache(allocator);
        var outputs = (IGraphTensorOutputs)plan;
        outputs.KeepTensors = true;
        const string key = "packed byte lookup";
        int[] Load(int replay)
        {
            var (words, table, expected) = Inputs(replay);
            packed.SetElementsAsInt(words);
            lookup.SetElementsAsFloat(table);
            ((CudaStorage)packed.Storage).EnsureDeviceCurrent();
            ((CudaStorage)lookup.Storage).EnsureDeviceCurrent();
            return expected;
        }

        int[] first = Load(0);
        Assert.True(capture.BeginCapture(key));
        try
        {
            Assert.True(plan.Run([inputNode, tableNode], [IntPtr.Zero, IntPtr.Zero], [Words * sizeof(int), 256 * sizeof(float)],
                [packed, lookup]), plan.LastError);
            using Tensor result = outputs.TakeOutput(0);
            Assert.True(capture.EndCaptureAndLaunch(key, packed, [lookup, result]));
            Assert.Equal(first, result.GetElementsAsFloat(Count).Select(BitConverter.SingleToInt32Bits));
            for (int replay = 1; replay <= 2; ++replay)
            {
                int[] expected = Load(replay);
                capture.Replay(key);
                ((CudaStorage)result.Storage).MarkDeviceModified();
                Assert.Equal(expected, result.GetElementsAsFloat(Count).Select(BitConverter.SingleToInt32Bits));
            }
        }
        finally { capture.AbortCapture(key); }
        Assert.Equal(1L, capture.CaptureCount);
        Assert.Equal(2L, capture.ReplayCount);
    }

    private static (int[] Words, float[] Table, int[] Expected) Inputs(int replay)
    {
        var lutBits = Enumerable.Range(0, 256).Select(i => 0x3f800000 + i * 3729).ToArray();
        lutBits[0] = 0;
        lutBits[1] = int.MinValue;
        lutBits[113] = 0x7fc12345;
        lutBits[125] = unchecked((int)0xffd25678);
        lutBits[253] = 0x7f800000;
        lutBits[255] = unchecked((int)0xff800000);

        int[] codes = Enumerable.Range(0, Count).Select(i => (i + 31 * replay) & 255).ToArray();
        var words = new int[Words];
        for (int i = 0; i < Count; ++i) words[i / 4] |= codes[i] << (8 * (i % 4));
        words[^1] |= unchecked((int)0xa5a5a500); // Count % 4 == 1: padding is ignored.
        lutBits[15] += replay;
        return (words, lutBits.Select(BitConverter.Int32BitsToSingle).ToArray(), codes.Select(code => lutBits[code]).ToArray());
    }
}
