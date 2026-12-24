// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>The list of the CUDA kernels a start used (StartupKernels): read back as written, for the library file it was made
/// with and no other, and loading what it names is harmless whatever it names.</summary>
public sealed class StartupKernelsTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-startup-kernels-{Guid.NewGuid():N}");

    public StartupKernelsTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void AListIsReadBackForItsOwnLibraryOnly()
    {
        string path = Path.Combine(_dir, "server-1.jitprofile.kernels");
        Assert.Null(StartupKernels.Read(path, "10 20"));
        var kernels = new long[] { 0x7f_1234_5678, 1, 0x28b2868 };
        StartupKernels.Write(path, "10 20", kernels);
        Assert.Equal(kernels, StartupKernels.Read(path, "10 20"));
        Assert.Null(StartupKernels.Read(path, "10 21"));
        // A start that used none (no CUDA) leaves the list there is; another library's start replaces it.
        StartupKernels.Write(path, "10 21", Array.Empty<long>());
        Assert.Equal(kernels, StartupKernels.Read(path, "10 20"));
        StartupKernels.Write(path, "10 21", new long[] { 5 });
        Assert.Equal(new long[] { 5 }, StartupKernels.Read(path, "10 21"));
        Assert.Single(Directory.GetFiles(_dir));
        File.WriteAllText(path, "10 21\nnot a number\n");
        Assert.Null(StartupKernels.Read(path, "10 21"));
        File.WriteAllText(path, "10 21\n");
        Assert.Null(StartupKernels.Read(path, "10 21"));
        // A directory that is not there: no list, no error.
        StartupKernels.Write(Path.Combine(_dir, "none", "x"), "10 20", kernels);
        Assert.Null(StartupKernels.Read(Path.Combine(_dir, "none", "x"), "10 20"));
    }

    [Fact]
    public void ALibraryIsToldByItsFile()
    {
        Assert.Null(StartupKernels.LibraryStamp(_dir));
        string library = Path.Combine(_dir, "libGgmlOps.so");
        File.WriteAllText(library, "one");
        string first = StartupKernels.LibraryStamp(_dir);
        Assert.Equal(first, StartupKernels.LibraryStamp(_dir));
        File.WriteAllText(library, "another");
        Assert.NotEqual(first, StartupKernels.LibraryStamp(_dir));
    }

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void TheKernelsAProcessUsedLoadAndOthersArePassedOver()
    {
        var allocator = new GgmlAllocator(new GgmlContext(new[] { 0 }, GgmlBackendType.Cuda), 0);
        using (var a = new Tensor(allocator, DType.Float32, 64, 64))
        using (var b = new Tensor(allocator, DType.Float32, 64, 64))
        using (var product = new Tensor(allocator, DType.Float32, 64, 64))
        {
            Ops.Fill(a, 1f);
            Ops.Fill(b, 2f);
            Ops.Addmm(product, 0, product, 1, a, b);
            Assert.Equal(128f, product.GetElementAsFloat(3, 5));
        }
        long[] used = GgmlBasicOps.CudaKernelsUsed();
        // (Empty where the toolkit's launch stubs do not tell: there is then nothing to load either.)
        Assert.Equal(used.Length, GgmlBasicOps.LoadCudaKernels(0, used));
        Assert.Equal(0, GgmlBasicOps.LoadCudaKernels(0, new long[] { 0, 16, 0x1000 }));
        Assert.Equal(0, GgmlBasicOps.LoadCudaKernels(990, used));
        Assert.Equal(0, GgmlBasicOps.LoadCudaKernels(0, ReadOnlySpan<long>.Empty));
    }
}
