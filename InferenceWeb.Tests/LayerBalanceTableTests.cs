// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The whole-layer balance's plan table (ModelBase.LayerBalanceTable with StandardDecoderModel.ExpertBalanceBytes): over the
/// MoE families' fixtures, 2 to 4 stages, no / one / two offloaded layers, on ggml_cuda and ggml_vulkan (the backends that
/// stream host experts in groups) and on the managed CPU backend, the plans are the plans the resident bytes give, except
/// where an offloaded layer streams its prompt chunks a group of experts at a time and its stacks exceed what a group
/// stages: there, and only there, the offloaded stacks weigh the group's staging bound.
/// </summary>
public sealed class LayerBalanceTableTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-balance-{Guid.NewGuid():N}");

    public LayerBalanceTableTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    private string Fixture(string family) => family switch
    {
        "qwen35moe" => new Qwen35MoeSyntheticModelBuilder { Layers = 8 }.Write(Path.Combine(_dir, "qwen35moe.gguf")),
        "gemma4moe" => new Gemma4MoeSyntheticModelBuilder().Write(Path.Combine(_dir, "gemma4moe.gguf")),
        "gptoss" => new GptOssSyntheticModelBuilder().Write(Path.Combine(_dir, "gptoss.gguf")),
        "nemotron" => new NemotronSyntheticModelBuilder().Write(Path.Combine(_dir, "nemotron.gguf")),
        "minimaxm3" => new MiniMaxM3SyntheticModelBuilder().Write(Path.Combine(_dir, "minimaxm3.gguf")),
        "deepseek41" => Dsv41SyntheticModelBuilder.Write(_dir),
        "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp.gguf")),
        "musespark" => new MuseSparkSyntheticModelBuilder().Write(Path.Combine(_dir, "musespark.gguf")),
        "inkling2" => new Inkling2SyntheticModelBuilder().Write(Path.Combine(_dir, "inkling2.gguf")),
        "glmdsa" => GlmDsaSyntheticModelBuilder.Write(Path.Combine(_dir, "glmdsa.gguf")),
        "nemochonk" => new NemoChonkSyntheticModelBuilder().Write(Path.Combine(_dir, "nemochonk.gguf")),
        _ => throw new ArgumentException(family),
    };

    private static int LayerCount(GgufFile gguf)
    {
        int count = 0;
        foreach (string name in gguf.Tensors.Keys)
            if (LayerSplitPlan.TryGetLayer(name, out int layer)) count = Math.Max(count, layer + 1);
        return count;
    }

    private static (long[] Layers, long Embedding, long Head) Table(GgufFile gguf, int layers, BackendType backend,
        MoeCpuOffloadPolicy offload, long? stagingBytes)
        => ModelBase.LayerBalanceTable(gguf, layers, info => ModelBase.ShouldStoreWeightQuantized(backend, info),
            stagingBytes is long bound
                ? (name, resident) => StandardDecoderModel.ExpertBalanceBytes(gguf.Tensors, name, resident, backend, offload, bound)
                : (name, resident) => resident,
            0);

    private static string Plan((long[] Layers, long Embedding, long Head) table, int stages)
        => ModelBase.DescribeStages(LayerSplitPlan.CreateWeighted(table.Layers, stages, 0, 1, table.Embedding, table.Head));

    /// <summary>Whether a fixture's layer takes the grouped stream's layout (separate gate and up stacks, no expert biases).</summary>
    private static bool GroupedLayout(GgufFile gguf, int layer)
        => gguf.Tensors.ContainsKey($"blk.{layer}.ffn_gate_exps.weight") && gguf.Tensors.ContainsKey($"blk.{layer}.ffn_up_exps.weight")
            && !gguf.Tensors.ContainsKey($"blk.{layer}.ffn_gate_exps.bias") && !gguf.Tensors.ContainsKey($"blk.{layer}.ffn_up_exps.bias")
            && !gguf.Tensors.ContainsKey($"blk.{layer}.ffn_down_exps.bias");

    [Theory]
    [InlineData("qwen35moe")]
    [InlineData("gemma4moe")]
    [InlineData("gptoss")]
    [InlineData("nemotron")]
    [InlineData("minimaxm3")]
    [InlineData("deepseek41")]
    [InlineData("qwen4exp")]
    [InlineData("musespark")]
    [InlineData("inkling2")]
    [InlineData("glmdsa")]
    [InlineData("nemochonk")]
    public void PlansChangeOnlyWhereOffloadedStacksStreamInGroups(string family)
    {
        using var gguf = new GgufFile(Fixture(family));
        int layers = LayerCount(gguf);
        foreach (BackendType backend in new[] { BackendType.GgmlCuda, BackendType.GgmlVulkan, BackendType.Cpu })
            foreach (int offloaded in new[] { 0, 1, 2 })
            {
                var offload = new MoeCpuOffloadPolicy(offloaded, false, offloaded > 0);
                var resident = Table(gguf, layers, backend, offload, null);
                var table = Table(gguf, layers, backend, offload, StandardDecoderModel.HostExpertGroupStagingBytes);
                // The fixtures' stacks are far within the 512 MiB staging bound: every weight weighs its resident bytes.
                Assert.Equal(resident.Layers, table.Layers);
                Assert.Equal(resident.Head, table.Head);
                // A staging bound below the fixtures' stacks: only an offloaded layer of the grouped layout on a backend that
                // streams in groups weighs less, and the other layers and the head never move.
                var bounded = Table(gguf, layers, backend, offload, 3);
                bool groupedBackend = backend is BackendType.GgmlCuda or BackendType.GgmlVulkan, streams = false;
                for (int layer = 0; layer < layers; layer++)
                {
                    if (groupedBackend && layer < offloaded && GroupedLayout(gguf, layer))
                    {
                        streams = true;
                        Assert.True(bounded.Layers[layer] < resident.Layers[layer], $"{family} layer {layer}");
                    }
                    else Assert.Equal(resident.Layers[layer], bounded.Layers[layer]);
                }
                Assert.Equal(resident.Head, bounded.Head);
                for (int stages = 2; stages <= Math.Min(4, layers); stages++)
                {
                    Assert.Equal(Plan(resident, stages), Plan(table, stages));
                    if (!streams) Assert.Equal(Plan(resident, stages), Plan(bounded, stages));
                }
            }
    }
}
