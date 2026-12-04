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
using TensorSharp;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A KV reset (<see cref="ModelBase.ResetKVCache"/>: the CLI's and the benchmark's path between requests) keeps the shared
/// runtime's cached graphs where the caches and recurrent states kept their device copies - GgmlCuda, GgmlMetal and GgmlVulkan,
/// the bindings the graphs read - as a pooled slot's next request replays them; the next request's replayed steps answer bit
/// for bit as steps built fresh after the same reset. Where a reset drops the device copies (the managed CPU backend, ggml-cpu,
/// direct CUDA) the reset still clears the cache. Families: a plain decoder (mistral3), sliding-window rings (Gemma 4's dense
/// layout) and DeepSeek V4.1 (compressed and indexer caches, compressor and Engram states).
/// </summary>
public sealed class KvResetGraphReuseTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("kv-reset-graphs").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private const int DecodeSteps = 6;

    private ModelBase Create(string family, BackendType backend)
    {
        string dir = Path.Combine(_dir, family);
        Directory.CreateDirectory(dir);
        return family switch
        {
            "mistral3" => ModelBase.Create(new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }
                .Write(Path.Combine(dir, "mistral3.gguf")), backend),
            "gemma4" => Gemma4Architecture.CreateRuntimeModel(new Gemma4DenseSyntheticModelBuilder().Write(Path.Combine(dir, "gemma4.gguf")), backend),
            "v41" => DeepSeek41Architecture.CreateRuntimeModel(DeepSeekGoldens.WriteFixture("v41", dir), backend),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
    }

    /// <summary>
    /// One request, a reset, a second request on <paramref name="backend"/>; the same with the cached graphs dropped after the
    /// reset (a fresh build). <paramref name="keeps"/>: the reset kept the graphs and the second request's decode steps built
    /// none; else the reset left none. Either way the two second requests are equal bit for bit.
    /// </summary>
    private void Check(string family, BackendType backend, bool keeps)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        List<float[]> kept, fresh;
        int cachedBefore, cachedAfter, decodeBuilds;
        using (ModelBase model = Create(family, backend))
        {
            var runtime = Assert.IsAssignableFrom<StandardDecoderModel>(model);
            Request(model, 1, out _);
            cachedBefore = runtime.CachedGraphCountForTests;
            model.ResetKVCache();
            cachedAfter = runtime.CachedGraphCountForTests;
            kept = Request(model, 2, out decodeBuilds);
        }
        using (ModelBase model = Create(family, backend))
        {
            var runtime = (StandardDecoderModel)model;
            Request(model, 1, out _);
            model.ResetKVCache();
            runtime.ClearGraphCacheForTests();
            fresh = Request(model, 2, out _);
        }
        output.WriteLine($"{family} on {backend}: {cachedBefore} cached graphs before the reset, {cachedAfter} after; the next request's " +
            $"decode steps built {decodeBuilds}");
        if (keeps)
        {
            Assert.True(cachedBefore > 0, $"{family} on {backend}: the first request cached no graph");
            Assert.Equal(cachedBefore, cachedAfter);
            Assert.True(decodeBuilds == 0, $"{family} on {backend}: the decode steps after the reset built {decodeBuilds} graphs");
        }
        else
            Assert.Equal(0, cachedAfter);
        Assert.Equal(fresh.Count, kept.Count);
        for (int i = 0; i < fresh.Count; i++)
            Assert.True(kept[i].AsSpan().SequenceEqual(fresh[i]), $"{family} on {backend}: step {i} after the reset differs from a fresh build's");
    }

    /// <summary>A request's prompt (its length past Gemma 4's 208-row window, so the rings wrap) and greedy decode steps: every
    /// step's logits, and how many graphs the decode steps built.</summary>
    private static List<float[]> Request(ModelBase model, int salt, out int decodeBuilds)
    {
        var runtime = (StandardDecoderModel)model;
        int[] prompt = Enumerable.Range(0, 230).Select(i => 5 + (i * 37 + salt * 11) % 200).ToArray();
        var logits = new List<float[]> { (float[])model.Forward(prompt).Clone() };
        int builds = runtime.GraphBuilds;
        for (int i = 0; i < DecodeSteps; i++)
        {
            float[] last = logits[^1];
            int token = Array.IndexOf(last, last.Max());
            logits.Add((float[])model.Forward(new[] { token }).Clone());
        }
        decodeBuilds = runtime.GraphBuilds - builds;
        return logits;
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("mistral3")]
    [InlineData("gemma4")]
    [InlineData("v41")]
    public void GgmlCudaResetKeepsTheGraphs(string family) => Check(family, BackendType.GgmlCuda, keeps: true);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("mistral3")]
    [InlineData("gemma4")]
    [InlineData("v41")]
    public void GgmlMetalResetKeepsTheGraphs(string family) => Check(family, BackendType.GgmlMetal, keeps: true);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("mistral3")]
    [InlineData("gemma4")]
    [InlineData("v41")]
    public void GgmlVulkanResetKeepsTheGraphs(string family) => Check(family, BackendType.GgmlVulkan, keeps: true);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("mistral3")]
    [InlineData("gemma4")]
    [InlineData("v41")]
    public void GgmlCpuResetClearsTheGraphs(string family) => Check(family, BackendType.GgmlCpu, keeps: false);

    [Theory]
    [InlineData("mistral3")]
    [InlineData("gemma4")]
    [InlineData("v41")]
    public void ManagedCpuResetClearsTheGraphs(string family) => Check(family, BackendType.Cpu, keeps: false);

    [CudaTheory]
    [InlineData("mistral3")]
    public void DirectCudaResetClearsTheGraphs(string family) => Check(family, BackendType.Cuda, keeps: false);
}
