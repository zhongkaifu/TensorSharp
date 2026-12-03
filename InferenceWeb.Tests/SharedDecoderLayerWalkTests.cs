// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The shared decoder's one walk over its blocks (StandardDecoderModel.EmitBlocks), which a single device's step and every
// tensor-parallel rank's step trace alike: a step's captures read the stream its block taps see, every block's partial is
// summed once over the ranks, and the ranks' streams answer as one device's, layer by layer, for a dense stack (Mistral 3),
// a KV-shared stack with per-layer embeddings (Gemma 4) and a recurrent one (Qwen 3.5). The devices are simulated
// (SimulatedDeviceGroup): functional evidence, not GPU evidence.
using TensorSharp;
using TensorSharp.Runtime.Scheduling;

using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class SharedDecoderLayerWalkTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-layer-walk-" + Guid.NewGuid().ToString("N"));
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;
    private readonly ITestOutputHelper _output;

    public SharedDecoderLayerWalkTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private string Fixture(string family) => family switch
    {
        "mistral3" => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 4 }.Write(Path.Combine(_dir, "mistral3.gguf")),
        // Layers 6 and 7 attend layers 4 and 5's caches; every layer adds its per-layer embedding.
        "gemma4" => new Gemma4DenseSyntheticModelBuilder().Write(Path.Combine(_dir, "gemma4.gguf")),
        "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "qwen35.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    private static StandardDecoderModel Create(string family, string path, SimulatedDeviceGroup group = null)
    {
        int tp = group?.Degree ?? 1;
        return family switch
        {
            "mistral3" => new Mistral3Model(path, BackendType.Cpu, tp, group),
            "gemma4" => new Gemma4RuntimeModel(path, BackendType.Cpu, tp, group),
            "qwen35" => new Qwen35RuntimeModel(path, BackendType.Cpu, tp, group),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
    }

    private static int[] Tokens(int count, int seed) => Enumerable.Range(0, count).Select(i => 40 + (i * 7 + seed * 13) % 180).ToArray();

    /// <summary>One unified step's results: every layer's input rows (the step's rows in order, rank 0's on tensor-parallel
    /// ranks) and each sequence's last-row logits.</summary>
    private sealed record StepRows(float[][] Layers, float[][] Logits);

    /// <summary>A prompt, two decode steps, then a second prompt beside the first sequence's next decode row, every step
    /// capturing every layer's input (<see cref="StandardDecoderModel.CaptureLayersForTests"/>); <paramref name="afterStep"/> runs
    /// after each step.</summary>
    private static List<StepRows> Script(StandardDecoderModel model, Action afterStep = null)
    {
        var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
        model.CaptureLayersForTests = Enumerable.Range(0, model.Config.NumLayers).ToArray();
        unified.EnsureSequenceSlot("a", 256);
        unified.EnsureSequenceSlot("b", 256);
        var steps = new List<StepRows>();
        int vocab = model.Config.VocabSize;
        int[] Step(string[] ids, int[][] tokens, int[] starts)
        {
            var logits = new float[ids.Length][];
            Assert.True(unified.TryForwardUnified(ids, tokens, starts, logits), "the unified step declined");
            steps.Add(new StepRows(model.LayerCapturesForTests.Select(c => (float[])c.Clone()).ToArray(),
                logits.Select(l => l.AsSpan(0, vocab).ToArray()).ToArray()));
            afterStep?.Invoke();
            return logits.Select(l => Argmax(l, vocab)).ToArray();
        }
        int[] prompt = Tokens(19, 1);
        int[] next = Step(new[] { "a" }, new[] { prompt }, new[] { 0 });
        int at = prompt.Length;
        for (int i = 0; i < 2; i++, at++)
            next = Step(new[] { "a" }, new[] { new[] { next[0] } }, new[] { at });
        Step(new[] { "a", "b" }, new[] { new[] { next[0] }, Tokens(7, 2) }, new[] { at, 0 });
        model.OnSequenceReleased("a");
        model.OnSequenceReleased("b");
        model.CaptureLayersForTests = null;
        return steps;
    }

    /// <summary>
    /// Tensor parallelism traces the one device's walk on each rank: every executed step sums each block's partial exactly
    /// once (a mixer's and a feed-forward's a layer, no other collective), and every layer's input rows on rank 0 are the
    /// one device's (the partials' sums meet in another order), as are the logits. Both ways the tensor executors run
    /// ranked steps: streamed as the trace emits them, and as compiled plans in lockstep.
    /// </summary>
    [Theory]
    [InlineData("mistral3", false)]
    [InlineData("mistral3", true)]
    [InlineData("gemma4", false)]
    [InlineData("gemma4", true)]
    [InlineData("qwen35", false)]
    [InlineData("qwen35", true)]
    public void RankGraphsSumEachBlockOnceAndMatchOneDeviceLayerByLayer(string family, bool compiled)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = Fixture(family);
        List<StepRows> reference;
        using (StandardDecoderModel single = Create(family, path)) reference = Script(single);

        var group = new SimulatedDeviceGroup(2);
        using StandardDecoderModel placed = Create(family, path, group);
        placed.CompiledRankedStepsForTests = compiled;
        Assert.True(placed.RunsRankGraphs, $"{family}: tensor parallelism runs no per-rank graphs");
        int blocks = 2 * placed.Config.NumLayers;   // every layer of these stacks has a mixer and a feed-forward
        var reductions = new List<int>();
        int before = 0;
        List<StepRows> actual = Script(placed, () =>
        {
            reductions.Add(group.AllReduceCount - before);
            before = group.AllReduceCount;
        });

        Assert.All(reductions, r => Assert.Equal(blocks, r));
        Assert.Equal(reference.Count, actual.Count);
        // The partials' sums meet in another order: 3.5e-7 (Mistral 3) and 6.1e-7 (Qwen 3.5) at worst here. Gemma 4's fixture
        // has Q4_0 products, whose activations the managed executor quantizes, so a changed sum can tip a rounding (6.3e-3 at
        // worst; Gemma4RuntimeTests' NoiseTolerance).
        double worst = 0, tolerance = family == "gemma4" ? 0.025 : 1e-5;
        for (int s = 0; s < reference.Count; s++)
        {
            for (int l = 0; l < reference[s].Layers.Length; l++)
            {
                double rel = RelL2(actual[s].Layers[l], reference[s].Layers[l]);
                worst = Math.Max(worst, rel);
                Assert.True(rel <= tolerance, $"{family} compiled={compiled} step {s} layer {l} input: relL2 {rel:E2}");
            }
            for (int q = 0; q < reference[s].Logits.Length; q++)
            {
                double rel = RelL2(actual[s].Logits[q], reference[s].Logits[q]);
                worst = Math.Max(worst, rel);
                Assert.True(rel <= tolerance, $"{family} compiled={compiled} step {s} sequence {q} logits: relL2 {rel:E2}");
            }
        }
        _output.WriteLine($"{family} compiled={compiled}: {reductions.Count} steps, {blocks} all-reduces each, worst relL2 {worst:E2}");
    }

    /// <summary>
    /// On one device the walk taps each block (its input, its partial and the stream after it) where the captures read the
    /// stream: the stream leaving layer l's feed-forward is, bit for bit, the input layer l + 1 captures, and every layer of a
    /// prompt step and of a decode step carries all six taps.
    /// </summary>
    [Theory]
    [InlineData("mistral3")]
    [InlineData("gemma4")]
    [InlineData("qwen35")]
    public void ADevicesBlockTapsReadTheStreamItsCapturesSee(string family)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using StandardDecoderModel model = Create(family, Fixture(family));
        model.ProductTapPrefixesForTests = new[] { "L" };
        model.DecodeAdvanceDisabled = true;   // every step traced, so each carries its taps
        int layers = model.Config.NumLayers, hidden = model.Config.HiddenSize, checkedSteps = 0;
        string[] sites = { "mixer.in", "mixer.out", "stream.mixer", "ffn.in", "ffn.out", "stream.ffn" };
        Script(model, () =>
        {
            Dictionary<string, float[]> taps = model.ProductCapturesForTests;
            float[][] inputs = model.LayerCapturesForTests;
            for (int l = 0; l < layers; l++)
                foreach (string site in sites)
                    Assert.True(taps.ContainsKey($"L{l}.{site}"), $"{family}: no tap L{l}.{site}");
            for (int l = 0; l + 1 < layers; l++)
                Assert.True(taps[$"L{l}.stream.ffn"].AsSpan(0, hidden).SequenceEqual(inputs[l + 1].AsSpan(0, hidden)),
                    $"{family}: the stream leaving layer {l} is not the input layer {l + 1} captured");
            checkedSteps++;
        });
        Assert.Equal(4, checkedSteps);
    }

    private static int Argmax(float[] x, int count)
    {
        int best = 0;
        for (int i = 1; i < count; i++) if (x[i] > x[best]) best = i;
        return best;
    }

    private static double RelL2(float[] a, float[] b)
    {
        Assert.Equal(b.Length, a.Length);
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }
}
