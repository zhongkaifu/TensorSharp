// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A checkpoint that carries its own draft head (a NextN / MTP block after the trunk's layers) loads it only for a run that drafts
// with it (docs/design/glm53flash-unified.md D25), and then with the trunk's weights, before the first draft step. GLM-5.3 Flash had
// the rule (Glm5NextRuntimeSpeculationTests); the families here read the block whatever the run asked for, and the load's upload put
// its routed experts on the card under --no-spec too (Nemotron 3.5 Lightning MXFP4: 780 MiB of experts, 840 MiB in all).
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class OwnDraftBlockLoadTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-own-draft-block-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The checkpoint of a family with its draft block in the trunk's file, or its twin without the block.</summary>
    private string Fixture(string family, bool block)
    {
        string path = Path.Combine(_dir, $"{family}-{(block ? "nextn" : "trunk")}.gguf");
        if (File.Exists(path)) return path;
        return family switch
        {
            "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true, NextN = block }.Write(path),
            "nemotron" => new NemotronSyntheticModelBuilder { Layout = "SMASM", NextN = block }.Write(path),
            "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(path, nextN: block),
            _ => throw new ArgumentOutOfRangeException(nameof(family), family, null),
        };
    }

    private static readonly SpeculationOptions Drafting = new() { Enabled = true };

    private static readonly (string Line, SpeculationOptions Options)[] NotDrafting =
    {
        ("no flag", SpeculationOptions.Disabled),
        ("--no-spec", new SpeculationOptions { ExplicitlyDisabled = true }),
        ("--spec --spec-type ngram", new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.NGram }),
        ("--spec --spec-type block", new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block }),
    };

    /// <summary>A load as the server and the CLI make it, their speculation handed over; null: a caller that gives none.</summary>
    private static StandardDecoderModel Load(string path, SpeculationOptions options, BackendType backend = BackendType.Cpu)
        => (StandardDecoderModel)ModelBase.Create(path, backend, ModelPlacementOptions.Default, speculation: options);

    private static string[] Block(StandardDecoderModel model)
        => model.LoadedWeightBytesForTests().Keys.Where(n => n.StartsWith($"blk.{model.Config.NumLayers}.", StringComparison.Ordinal)).ToArray();

    private static int ArgMax(float[] row) => Array.IndexOf(row, row.Max());

    /// <summary>The prompt's row and eight greedy steps.</summary>
    private static List<float[]> Answers(StandardDecoderModel model)
    {
        float[] last = (float[])model.ForwardRefill(Enumerable.Range(0, 24).Select(i => 3 + (i * 7 + 5) % 120).ToArray()).Clone();
        var rows = new List<float[]> { last };
        for (int i = 0; i < 8; i++)
            rows.Add(last = (float[])model.Forward([ArgMax(last)]).Clone());
        return rows;
    }

    /// <summary>
    /// Speculation off (no flag, <c>--no-spec</c>), or an algorithm that does not draft with a per-token head: no weight of the
    /// block is loaded, the weights are the trunk-only twin's by name and bytes, a request's rows take the same bytes, and the
    /// answers are the twin's bit for bit. <c>--spec</c>: the block is there as the draft layer. A caller that hands over no
    /// speculation (a library, a host that switches it on a loaded model) keeps the block, which it may draft with later.
    /// </summary>
    [Theory]
    [InlineData("qwen35")]
    [InlineData("nemotron")]
    [InlineData("qwen4exp")]
    public void ACheckpointsOwnDraftBlockLoadsOnlyToDraftWith(string family)
    {
        string path = Fixture(family, block: true);
        SortedDictionary<string, long> trunk;
        List<float[]> answers;
        long perToken;
        using (StandardDecoderModel twin = Load(Fixture(family, block: false), SpeculationOptions.Disabled))
        {
            trunk = twin.LoadedWeightBytesForTests();
            perToken = twin.KvCacheFootprint().BytesPerToken;
            answers = Answers(twin);
            Assert.Empty(Block(twin));
        }
        foreach ((string line, SpeculationOptions options) in NotDrafting)
        {
            using StandardDecoderModel model = Load(path, options);
            Assert.Equal(DraftHeadKind.None, model.DraftHeadKind);
            Assert.Empty(Block(model));
            Assert.Equal(trunk, model.LoadedWeightBytesForTests());
            Assert.Equal(perToken, model.KvCacheFootprint().BytesPerToken);
            List<float[]> got = Answers(model);
            for (int i = 0; i < answers.Count; i++)
                Assert.True(answers[i].AsSpan().SequenceEqual(got[i]), $"{family}, {line}: answer {i} is not the trunk-only file's");
        }
        foreach ((string line, SpeculationOptions options) in new[] { ("--spec", Drafting), ("nothing handed over", null) })
        {
            using StandardDecoderModel model = Load(path, options);
            string[] block = Block(model);
            Assert.Equal(DraftHeadKind.PerToken, model.DraftHeadKind);
            Assert.Contains($"blk.{model.Config.NumLayers}.nextn.eh_proj.weight", block);
            Assert.Equal(trunk.Keys, model.LoadedWeightBytesForTests().Keys.Except(block));
            long bytes = block.Sum(n => model.LoadedWeightBytesForTests()[n]);
            output.WriteLine($"{family}, {line}: {block.Length} weights of the block, {bytes:N0} B beside the trunk's {trunk.Values.Sum():N0} B; " +
                $"{model.KvCacheFootprint().BytesPerToken} B a token ({perToken} without it)");
        }
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("qwen35")]
    [InlineData("nemotron")]
    [InlineData("qwen4exp")]
    public void TheBlockIsOnTheDeviceAfterTheLoadOnlyToDraftWithOnGgmlCuda(string family) => OnTheDevice(family, BackendType.GgmlCuda);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("qwen35")]
    [InlineData("nemotron")]
    [InlineData("qwen4exp")]
    public void TheBlockIsOnTheDeviceAfterTheLoadOnlyToDraftWithOnGgmlVulkan(string family) => OnTheDevice(family, BackendType.GgmlVulkan);

    /// <summary>On a discrete device: under <c>--no-spec</c> the load uploads nothing of the block; under <c>--spec</c> every
    /// quantized weight of it and every routed-expert stack is resident when the load returns, before a draft step reads it.</summary>
    private void OnTheDevice(string family, BackendType backend)
    {
        string path = Fixture(family, block: true);
        using (StandardDecoderModel plain = Load(path, new SpeculationOptions { ExplicitlyDisabled = true }, backend))
            Assert.Empty(Block(plain));
        using StandardDecoderModel model = Load(path, Drafting, backend);
        int resident = 0;
        foreach (string name in Block(model))
        {
            (IntPtr key, long bytes) = model.QuantizedWeightKeyForTests(name);
            if (key == IntPtr.Zero || name.Contains("_exps.")) continue;   // an expert is a part of its stack
            Assert.True(GgmlBasicOps.HasResidentDeviceCopy(key, bytes), $"{family}: {name} ({bytes} B) is not on the device after the load");
            resident++;
        }
        (IntPtr Data, long Bytes)[] stacks = model.LayerExpertStacksForTests(model.Config.NumLayers);
        foreach ((IntPtr data, long bytes) in stacks)
            Assert.True(GgmlBasicOps.HasResidentDeviceCopy(data, bytes), $"{family}: an expert stack of the block ({bytes} B) is not on the device after the load");
        Assert.True(resident > 0, $"{family}: the block has no quantized weight");
        Assert.True(family == "qwen35" || stacks.Length > 0, $"{family}: the block has no routed experts");
        output.WriteLine($"{family} on {backend}: {resident} weights and {stacks.Length} expert stacks of the block on the device after the load");
    }
}
