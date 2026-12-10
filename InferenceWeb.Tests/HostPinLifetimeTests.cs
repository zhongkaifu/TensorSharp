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
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;
using static InferenceWeb.Tests.HostExpertGroupedStreamTests;

namespace InferenceWeb.Tests;

/// <summary>
/// The page locks a prompt-width host-expert stream takes on CUDA (host_pin_range: cudaHostRegister on the expert stacks'
/// host bytes) go with the memory they lock. A model's Dispose gives them back before its mapping goes: all of them when it
/// is the process's last GGML model (TSGgml_ClearHostBufferCache), its own while another model is live
/// (TSGgml_ReleaseHostRanges over its mappings and buffers). A lock left behind outlives its pages: the driver keeps it for
/// addresses a later mapping reuses, whose next copy fails with cudaErrorInvalidValue, and its bytes stay charged to the
/// process's pin budget.
/// </summary>
public sealed class HostPinLifetimeTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-host-pins-{Guid.NewGuid():N}");

    public HostPinLifetimeTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        MoeCpuOffloadConfig.Reset();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    /// <summary>More rows than the stream threshold (128): the offloaded layers run on the device with their experts
    /// streamed, and locked, rather than on the host.</summary>
    private static readonly int[] Prompt = Enumerable.Range(0, 160).Select(i => 1 + (i * 37) % 250).ToArray();

    private string Fixture()
    {
        // Layers 2 and 3 keep their experts on the host (--n-cpu-moe 2).
        MoeCpuOffloadConfig.SetLayers(2);
        return new Qwen35MoeSyntheticModelBuilder { Layers = 4 }.Write(Path.Combine(_dir, "q35-moe.gguf"));
    }

    private static Qwen35RuntimeModel Load(string path) => new(path, BackendType.GgmlCuda);

    /// <summary>The prompt on an empty cache, then two greedy decode steps; returns every step's logits.</summary>
    private static float[][] Generate(ModelBase model)
    {
        model.ResetKVCache();
        var steps = new float[3][];
        steps[0] = (float[])model.ForwardRefill(Prompt).Clone();
        for (int i = 1; i < steps.Length; i++)
        {
            float[] last = steps[i - 1];
            int token = Array.IndexOf(last, last.Max());
            steps[i] = (float[])model.Forward(new[] { token }).Clone();
        }
        foreach (float[] logits in steps)
            Assert.All(logits, v => Assert.True(float.IsFinite(v)));
        return steps;
    }

    private static void AssertSameSteps(float[][] expected, float[][] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i]);
    }

    /// <summary>An owner's release unlocks the pages of its stacks, also the page a lock starts on before a stack's first
    /// byte (a buffer the owner allocated is not page-aligned the way a mapping is): the locked bytes come back to what they
    /// were.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda, HostPageLocks = true)]
    public void ReleasingAStacksBytesUnlocksEveryPageItsStreamLocked()
    {
        _ = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        var (x, ids, w) = Routes(4);
        long before = GgmlBasicOps.HostPinnedBytes();
        var gate = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 1), offset: 1000);
        var up = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 2), offset: 1000);
        var down = new NativeStack(Stack(Q8_0, Ff, Hidden, Experts, 3), offset: 1000);
        try
        {
            Run(Q8_0, gate, up, down, x, ids, w, 0f, -1);
            long locked = GgmlBasicOps.HostPinnedBytes() - before;
            Assert.True(locked >= (long)gate.Length + up.Length + down.Length, $"the stream locked {locked} bytes of its stacks");
        }
        finally
        {
            gate.Dispose();
            up.Dispose();
            down.Dispose();
        }
        Assert.Equal(before, GgmlBasicOps.HostPinnedBytes());
    }

    /// <summary>Load, generate, dispose, load again, generate: the model's locks are gone after each dispose, the reload
    /// locks what the first load locked and no more, and computes the same logits.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda, HostPageLocks = true)]
    public void AReloadedModelLocksWhatTheFirstLoadLockedAndNoMore()
    {
        string path = Fixture();
        long before = GgmlBasicOps.HostPinnedBytes();
        float[][] first;
        long lockedFirst;
        using (var model = Load(path))
        {
            first = Generate(model);
            lockedFirst = GgmlBasicOps.HostPinnedBytes() - before;
        }
        Assert.True(lockedFirst > 0, "the prompt streamed no locked experts");
        long afterFirst = GgmlBasicOps.HostPinnedBytes();
        Assert.True(afterFirst <= before, $"{afterFirst - before} locked bytes outlived the model");

        float[][] second;
        long lockedSecond;
        using (var model = Load(path))
        {
            second = Generate(model);
            lockedSecond = GgmlBasicOps.HostPinnedBytes() - afterFirst;
        }
        Assert.Equal(lockedFirst, lockedSecond);
        Assert.True(GgmlBasicOps.HostPinnedBytes() <= afterFirst);
        AssertSameSteps(first, second);
    }

    /// <summary>A model disposed while another is live gives back its own locks and leaves the other's: the live model keeps
    /// generating what it generated, and a model loaded in the first one's place locks what it locked.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda, HostPageLocks = true)]
    public void AModelDisposedBesideALiveOneGivesBackOnlyItsOwnLocks()
    {
        string path = Fixture();
        long before = GgmlBasicOps.HostPinnedBytes();
        using (var live = Load(path))
        {
            float[][] expected = Generate(live);
            long withLive = GgmlBasicOps.HostPinnedBytes();
            long lockedLive = withLive - before;
            Assert.True(lockedLive > 0, "the prompt streamed no locked experts");

            for (int round = 0; round < 2; round++)
            {
                using (var other = Load(path))
                {
                    AssertSameSteps(expected, Generate(other));
                    Assert.Equal(withLive + lockedLive, GgmlBasicOps.HostPinnedBytes());
                }
                Assert.Equal(withLive, GgmlBasicOps.HostPinnedBytes());
                AssertSameSteps(expected, Generate(live));
                Assert.Equal(withLive, GgmlBasicOps.HostPinnedBytes());
            }
        }
        Assert.True(GgmlBasicOps.HostPinnedBytes() <= before);
    }
}
