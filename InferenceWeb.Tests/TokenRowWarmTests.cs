// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The token table where the host reads a step's rows from the file's mapping (StandardDecoderModel.WarmTokenRows): in memory once the
// warm-up is over, so that no request waits for the disk row by row.
using TensorSharp;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

public sealed class TokenRowWarmTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-token-rows-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void TheWarmUpLeavesTheTokenTableInMemory()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        string path = new GptOssSyntheticModelBuilder().Write(Path.Combine(_dir, "model.gguf"));
        using var model = new GptOssRuntimeModel(path, backend);
        (_, long bytes) = model.QuantizedWeightKeyForTests("token_embd.weight");
        Assert.True(bytes > 0);
        Assert.Equal(0, model.TokenRowsRead);

        model.WarmUpKernels();
        model.WaitHostWarmForTests();

        // (A discrete device looks the rows up in its own memory.)
        Assert.Equal(backend is BackendType.GgmlMetal or BackendType.GgmlCpu ? bytes : 0, model.TokenRowsRead);
    }

    /// <summary>A model that goes right after its warm-up takes the file's mapping with it only once the pages are left alone.</summary>
    [Fact]
    public void AModelMayGoWhileItsTokenTableIsRead()
    {
        string path = new GptOssSyntheticModelBuilder().Write(Path.Combine(_dir, "model.gguf"));
        BackendType backend = TestGates.PinnedGgmlBackend;
        for (int i = 0; i < 4; i++)
        {
            Task reads;
            using (var model = new GptOssRuntimeModel(path, backend))
            {
                model.WarmUpKernels();
                reads = model.HostWarmForTests;
            }
            Assert.Equal(backend is BackendType.GgmlMetal or BackendType.GgmlCpu, reads != null);
            Assert.True(reads == null || reads.IsCompletedSuccessfully || reads.IsCanceled, $"{reads?.Status} {reads?.Exception}");
        }
    }
}
