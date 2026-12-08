// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Models;
using TensorSharp.Models.Backends;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Two models on one multi-GPU backend session (a draft model, a media companion, a second chat model on the same devices):
/// the session owns the device group the provider made (direct CUDA's peer communicator and rank allocators, GGML's rank
/// workers and per-op dispatch), so disposing the first model leaves the second running, and the first model's weight copies
/// leave every GPU it used. Before, the first model's Dispose tore the group down under the second.
/// </summary>
[Collection(EngineEnvironmentCollection.Name)]
public sealed class SharedDeviceGroupSessionTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-shared-group-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;
    private readonly ITestOutputHelper _output;

    public SharedDeviceGroupSessionTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        _model = new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(_dir, "m.gguf"));
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static ModelPlacementOptions Tp2 => ModelPlacementOptions.Default with { TpDegree = 2 };

    private static float[] Logits(ModelBase model, int[] tokens)
    {
        model.ResetKVCache();
        return (float[])model.Forward(tokens).Clone();
    }

    private void RunSharedSession(string path, BackendType backend, int[] tokens)
    {
        float[] alone;
        using (ModelBase solo = ModelBase.Create(path, backend, Tp2))
            alone = Logits(solo, tokens);

        BackendSession session = BackendSessions.Create(new BackendSessionRequest(backend, 2, 1, null, null, Tp2));
        ITensorParallelGroup group = session.TensorParallelGroup;
        Assert.NotNull(group);
        Assert.Equal(1, session.OwnedGroups);
        ModelBase first = ModelBase.Create(path, session);
        ModelBase second = ModelBase.Create(path, session);
        int[] Resident() => backend == BackendType.Cuda
            ? Enumerable.Range(0, 2).Select(r => CudaQuantizedOps.ResidentWeightCount((CudaAllocator)group.GetAllocator(r))).ToArray()
            : Array.Empty<int>();
        try
        {
            Assert.Same(group, first.BackendSession.TensorParallelGroup);
            Assert.Equal(alone, Logits(first, tokens));
            Assert.Equal(alone, Logits(second, tokens));
            Assert.Equal(alone, Logits(first, tokens));
            int[] both = Resident();

            first.Dispose();
            int[] after = Resident();
            _output.WriteLine($"{backend}: resident weight copies per GPU with both models [{string.Join(", ", both)}], after the first " +
                $"was disposed [{string.Join(", ", after)}]");
            for (int r = 0; r < after.Length; r++)
                Assert.True(after[r] < both[r] || both[r] == 0, $"GPU rank {r} kept the disposed model's copies ({both[r]} -> {after[r]})");
            // The second model runs on the same group, as it would have alone.
            Assert.Equal(alone, Logits(second, tokens));
            Assert.Equal(alone, Logits(second, tokens));
        }
        finally
        {
            first.Dispose();
            second.Dispose();
            session.Release();
        }
        Assert.True(session.IsRetired);
    }

    // Direct CUDA runs this on real (quantized) weights below: tensor parallelism over this synthetic file's F32 matrices
    // fails on main too ("CUDA graph kernel input 1 [64, 32] lives on device 0; the executor runs on device 1", f7c3ca8f).

    [MultiCudaFact(2, GgmlBackend = BackendType.GgmlCuda)]
    public void AGgmlCudaSecondModelKeepsRunningWhenTheFirstOnItsGroupIsDisposed()
        => RunSharedSession(_model, BackendType.GgmlCuda, new[] { 1, 2, 3, 4 });

    /// <summary>The same on real weights, where the TP shards and replicas are resident quantized copies on both GPUs: the
    /// first model's copies leave both cards while the second keeps running.</summary>
    [MultiCudaFact(2, "TS_TEST_MODEL_DIR", "Ministral")]
    public void ADirectCudaRealModelLeavesBothGpusWhileTheOtherKeepsRunning()
    {
        string path = TestGates.FindGguf(Environment.GetEnvironmentVariable("TS_TEST_MODEL_DIR"), "Ministral")
            ?? throw new InvalidOperationException("no Ministral GGUF");
        RunSharedSession(path, BackendType.Cuda, new[] { 1, 1784, 1032, 4300, 1044, 1278, 5045, 1338 });
    }
}
