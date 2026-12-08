// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A sequence's decode rows in a batched unified step are the rows it decodes alone, bit for bit, whatever position the
/// sequence beside it is at: the same prompt length (every row at the same position) and a longer one (the rows apart).
/// On Qwen3.8 Flash Next on ggml_cuda, four greedy requests admitted together decoded each request's solo stream when their
/// prompts were all 256 tokens, and one stopped at 55 tokens (an end-of-text near-tie) in six of six runs when the prompts
/// were 256, 264, 272 and 280 tokens, as it did whenever a request was admitted while the others decoded.
/// </summary>
public sealed class BatchedRowsBesideOtherPositionsTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("rows-beside").FullName;
    private readonly ITestOutputHelper _output;

    public BatchedRowsBesideOtherPositionsTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private string Fixture(string family) => family switch
    {
        "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e.gguf"), indexerTopK: 64, qsa: false),
        "qwen4exp-qsa" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-qsa.gguf"), indexerTopK: 64, qsa: true),
        "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 4, UntiedOutput = true }.Write(Path.Combine(_dir, "q35.gguf")),
        "mistral3" => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(_dir, "mistral3.gguf")),
        "lfm3" => new Lfm3SyntheticModelBuilder { UntiedOutput = true }.Write(Path.Combine(_dir, "lfm3.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    /// <summary>On a GGML backend, decode-size rows as their one-row steps compute them (opt-in:
    /// <see cref="TensorSharp.GGML.GgmlBasicOps.SetRowInvariantDecode"/>), restored when disposed; nothing elsewhere.</summary>
    private static IDisposable RowInvariantGgml(BackendType backend)
    {
        if (backend is not (BackendType.GgmlCuda or BackendType.GgmlCpu or BackendType.GgmlMetal or BackendType.GgmlVulkan)) return null;
        bool before = TensorSharp.GGML.GgmlBasicOps.GetRowInvariantDecode();
        TensorSharp.GGML.GgmlBasicOps.SetRowInvariantDecode(true);
        return new Restore(() => TensorSharp.GGML.GgmlBasicOps.SetRowInvariantDecode(before));
    }

    private sealed class Restore(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }

    private static int[] Prompt(int length, int salt) => Enumerable.Range(0, length).Select(i => 30 + (i * 13 + salt * 7) % 160).ToArray();

    private static int Token(int s, int t) => 40 + (t * 31 + s * 17) % 150;

    private const int Steps = 6;

    /// <summary>Sequence a's decode rows (its prompt, then <see cref="Steps"/> teacher-forced tokens), alone or with b beside it
    /// from its first decode step (b's prompt <paramref name="otherPrompt"/> tokens long, prefilled on its own first).</summary>
    private static List<float[]> RowsOfA(ModelBase model, int otherPrompt, string tag) => RowsOfA(model, 9, otherPrompt, tag);

    private static List<float[]> RowsOfA(ModelBase model, int promptLength, int otherPrompt, string tag)
        => RowsOfA(model, promptLength, otherPrompt > 0 ? new[] { otherPrompt } : Array.Empty<int>(), tag);

    /// <summary>Sequence a's decode rows with a sequence beside it for each of <paramref name="otherPrompts"/> (that many prompt
    /// tokens, each prefilled on its own first, or with <paramref name="prefillTogether"/> every prompt in one forward, as an
    /// engine admitting them in one step runs them): a step of 1 + that many rows.</summary>
    private static List<float[]> RowsOfA(ModelBase model, int promptLength, int[] otherPrompts, string tag, bool prefillTogether = false)
    {
        var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
        var runtime = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        int n = 1 + otherPrompts.Length;
        string[] ids = Enumerable.Range(0, n).Select(s => (s == 0 ? "a" : "b" + s) + tag).ToArray();
        int[] at = new int[n];
        var rows = new List<float[]>();
        var one = new float[1][];
        int[][] prompts = Enumerable.Range(0, n).Select(s => s == 0 ? Prompt(promptLength, 0) : Prompt(otherPrompts[s - 1], s)).ToArray();
        for (int s = 0; s < n; s++)
        {
            unified.EnsureSequenceSlot(ids[s], 512);
            if (!prefillTogether) Assert.True(unified.TryForwardUnified(new[] { ids[s] }, new[] { prompts[s] }, new[] { 0 }, one));
            at[s] = prompts[s].Length;
        }
        if (prefillTogether) Assert.True(unified.TryForwardUnified(ids, prompts, new int[n], new float[n][]));
        for (int t = 0; t < Steps; t++)
        {
            int[][] tokens = Enumerable.Range(0, n).Select(s => new[] { Token(s, t) }).ToArray();
            var logits = new float[n][];
            Assert.True(unified.TryForwardUnified(ids, tokens, (int[])at.Clone(), logits));
            rows.Add((float[])logits[0].Clone());
            for (int s = 0; s < n; s++) at[s]++;
        }
        foreach (string id in ids) runtime.OnSequenceReleased(id);
        return rows;
    }

    private void AssertRowsBesideOthers(string family, BackendType backend)
    {
        string path = Fixture(family);
        using ModelBase model = ModelBase.Create(path, backend);
        using var invariant = RowInvariantGgml(backend);
        List<float[]> alone = RowsOfA(model, 0, "1");
        var failures = new List<string>();
        // One sequence beside a, then three (a step of four rows, as a four-request decode).
        foreach (int[] others in new[] { new[] { 9 }, new[] { 16 }, new[] { 30 }, new[] { 16, 30, 9 } })
        {
            List<float[]> beside = RowsOfA(model, 9, others, "o" + string.Join("-", others));
            for (int i = 0; i < Steps; i++)
            {
                if (alone[i].AsSpan().SequenceEqual(beside[i])) continue;
                double worst = 0;
                for (int v = 0; v < alone[i].Length; v++) worst = Math.Max(worst, Math.Abs(alone[i][v] - beside[i][v]));
                failures.Add($"others' prompts {string.Join("/", others)} (a's 9): a's decode row {i} differs (largest {worst:E2})");
                break;
            }
        }
        _output.WriteLine($"{family} on {backend}: " + (failures.Count == 0 ? "every row bit for bit" : string.Join("; ", failures)));
        Assert.True(failures.Count == 0, $"{family} on {backend}: " + string.Join("; ", failures));
    }

    /// <summary>On ggml_cuda with its row-invariant decode products (<see cref="TensorSharp.GGML.GgmlBasicOps.SetRowInvariantDecode"/>):
    /// without them Qwen 3.5's and LFM3's rows moved by 5e-3 and 1.3e-2 beside another sequence, at the same positions too.
    /// (ggml_cpu's products round one row unlike two, by 2e-7.)</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("qwen4exp")]
    [InlineData("qwen4exp-qsa")]
    [InlineData("qwen35")]
    [InlineData("mistral3")]
    [InlineData("lfm3")]
    public void GgmlCudaRowsBesideOtherPositionsAreTheRowsAlone(string family) => AssertRowsBesideOthers(family, BackendType.GgmlCuda);

    /// <summary>Opt-in, on the real Qwen3.8 Flash Next (TS_TEST_QWEN4EXP_MODEL) on TS_TEST_QWEN4EXP_BACKEND (default
    /// ggml_cuda): sequence a's decode rows alone and beside b, for prompt lengths around and past a 256-row window bucket.
    /// Reports each pair's first differing row and its largest difference; holds every pair to the rows alone. The expert
    /// tiers' history- and batch-dependent shortcuts are off (the route-tail skip decides per step over every row's routes,
    /// adaptive tiers move experts between kernels as the routes go), as they would part the rows by design; a's rows alone
    /// twice are the control.</summary>
    [ModelFact("TS_TEST_QWEN4EXP_MODEL")]
    public void RealFlashNextRowsBesideOtherPositions()
    {
        BackendType backend = Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_BACKEND") == "cuda" ? BackendType.Cuda : BackendType.GgmlCuda;
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "32768");
        using var native = new NativeEnvScope();
        native.Set("TS_MOE_ROUTE_TAIL_SKIP", "0");
        native.Set("TS_MOE_TIER_ADAPT", "0");
        using ModelBase model = ModelBase.Create(Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_MODEL")!, backend);
        using var invariant = RowInvariantGgml(backend);
        // TS_TEST_TRACE_EVERY_STEP=1: no decode step runs as a kept step advanced to its positions.
        if (Environment.GetEnvironmentVariable("TS_TEST_TRACE_EVERY_STEP") == "1")
            Assert.IsAssignableFrom<StandardDecoderModel>(model).DecodeAdvanceDisabled = true;
        var failures = new List<string>();
        List<float[]> first = RowsOfA(model, 256, 0, "c0"), again = RowsOfA(model, 256, 0, "c1");
        bool control = Enumerable.Range(0, Steps).All(i => first[i].AsSpan().SequenceEqual(again[i]));
        _output.WriteLine($"Flash Next on {backend}, a's rows alone twice: {(control ? "bit for bit" : "DIFFERENT")}");
        if (!control) failures.Add("the control (a alone twice) differs");
        int pair = 0;
        // One sequence beside a, then three (the four-request decode of a prompt-skewed bench: 256, 264, 272, 280).
        foreach ((int a, int[] b, bool together) in new[]
                 {
                     (9, new[] { 9 }), (9, new[] { 16 }), (256, new[] { 256 }), (256, new[] { 264 }), (264, new[] { 256 }),
                     (100, new[] { 300 }), (300, new[] { 300 }), (256, new[] { 264, 272, 280 }), (9, new[] { 16, 30, 9 }),
                 }.Select(c => (c.Item1, c.Item2, false)).Append((256, new[] { 264, 272, 280 }, true)).Append((256, new[] { 256 }, true)))
        {
            List<float[]> alone = RowsOfA(model, a, Array.Empty<int>(), "x" + pair);
            List<float[]> beside = RowsOfA(model, a, b, "y" + pair, together);
            pair++;
            string verdict = "bit for bit";
            for (int i = 0; i < Steps; i++)
            {
                if (alone[i].AsSpan().SequenceEqual(beside[i])) continue;
                double worst = 0;
                for (int v = 0; v < alone[i].Length; v++) worst = Math.Max(worst, Math.Abs(alone[i][v] - beside[i][v]));
                verdict = $"row {i} differs (largest {worst:E2})";
                // Prompts prefilled in one forward are reported, not held: a prompt forward's kernels follow its rows, and
                // the engine runs them apart only when asked (ExecutionOptions.UnifiedPromptsApart).
                if (!together) failures.Add($"a {a} / others {string.Join("/", b)}: {verdict}");
                break;
            }
            _output.WriteLine($"Flash Next on {backend}, a's prompt {a}, others' {string.Join("/", b)}{(together ? ", prefilled together" : "")}: {verdict}");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>Opt-in, on the real Qwen3.8 Flash Next: the first layer whose row of sequence a parts between a's first
    /// decode step alone and beside b (both prompts 256 tokens; the expert tiers' shortcuts off), from every layer's
    /// captured row (<see cref="StandardDecoderModel.CaptureLayersForTests"/>). Reports the layer, its largest difference,
    /// and the next few layers'; holds the rows to be the same.</summary>
    [ModelFact("TS_TEST_QWEN4EXP_MODEL")]
    public void RealFlashNextFirstLayerApart()
    {
        BackendType backend = Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_BACKEND") == "cuda" ? BackendType.Cuda : BackendType.GgmlCuda;
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "32768");
        using var native = new NativeEnvScope();
        native.Set("TS_MOE_ROUTE_TAIL_SKIP", "0");
        native.Set("TS_MOE_TIER_ADAPT", "0");
        using ModelBase model = ModelBase.Create(Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_MODEL")!, backend);
        using var invariant = RowInvariantGgml(backend);
        var runtime = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        int layers = model.Config.NumLayers, hidden = model.Config.HiddenSize;
        runtime.CaptureLayersForTests = Enumerable.Range(0, layers).ToArray();
        runtime.DecodeAdvanceDisabled = true;   // every step traced, so each carries its product taps
        // TS_TEST_TAP_FILTER: the product taps to take, by name prefix (comma-separated; "none" for the layers' rows alone).
        // A tap keeps the backend from fusing the node it reads, so a filter narrows down which fusion parts a row.
        if (Environment.GetEnvironmentVariable("TS_TEST_TAP_FILTER") is { Length: > 0 } filter)
            runtime.ProductTapPrefixesForTests = filter == "none" ? Array.Empty<string>() : filter.Split(',', StringSplitOptions.RemoveEmptyEntries);
        var products = new Dictionary<string, Dictionary<string, float[]>>();
        // TS_TEST_APART_OTHERS: the other sequences' prompt lengths (comma-separated; default one of 256 tokens).
        int[] others = (Environment.GetEnvironmentVariable("TS_TEST_APART_OTHERS") is { Length: > 0 } list
            ? list.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse) : new[] { 256 }).ToArray();
        float[][] FirstDecode(int[] besides, string tag)
        {
            var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
            int n = 1 + besides.Length;
            string[] ids = Enumerable.Range(0, n).Select(s => (s == 0 ? "a" : "b" + s) + tag).ToArray();
            int[] at = new int[n];
            var one = new float[1][];
            for (int s = 0; s < n; s++)
            {
                int length = s == 0 ? 256 : besides[s - 1];
                unified.EnsureSequenceSlot(ids[s], 512);
                Assert.True(unified.TryForwardUnified(new[] { ids[s] }, new[] { Prompt(length, s) }, new[] { 0 }, one));
                at[s] = length;
            }
            int[][] tokens = Enumerable.Range(0, n).Select(s => new[] { Token(s, 0) }).ToArray();
            var logits = new float[n][];
            Assert.True(unified.TryForwardUnified(ids, tokens, at, logits));
            float[][] rows = runtime.LayerCapturesForTests.Select(c => c.AsSpan(0, hidden).ToArray()).ToArray();
            products[tag] = runtime.ProductCapturesForTests;
            foreach (string id in ids) runtime.OnSequenceReleased(id);
            return rows.Append(logits[0]).ToArray();
        }
        float[][] alone = FirstDecode(Array.Empty<int>(), "x"), again = FirstDecode(Array.Empty<int>(), "y"), beside = FirstDecode(others, "z");
        runtime.CaptureLayersForTests = null;
        runtime.ProductTapPrefixesForTests = null;
        runtime.DecodeAdvanceDisabled = false;
        string Report(float[][] x, float[][] y)
        {
            var parts = new List<string>();
            for (int l = 0; l <= layers && parts.Count < 6; l++)
            {
                if (x[l].AsSpan().SequenceEqual(y[l])) continue;
                double worst = 0;
                for (int i = 0; i < x[l].Length; i++) worst = Math.Max(worst, Math.Abs(x[l][i] - y[l][i]));
                parts.Add($"{(l == layers ? "logits" : "layer " + l)} {worst:E2}");
            }
            return parts.Count == 0 ? "bit for bit" : string.Join(", ", parts);
        }
        string control = Report(alone, again), apart = Report(alone, beside);
        _output.WriteLine($"Flash Next on {backend}: alone twice: {control}; alone against beside {string.Join("/", others)}: {apart}");
        // The weight products whose first row parts (in emission order), with their largest difference.
        var partedProducts = new List<string>();
        if (products.TryGetValue("x", out var px) && products.TryGetValue("z", out var pz) && px != null && pz != null)
            foreach (var (name, x) in px)
            {
                if (!pz.TryGetValue(name, out float[] z) || x.AsSpan().SequenceEqual(z)) continue;
                double worst = 0;
                for (int i = 0; i < x.Length; i++) worst = Math.Max(worst, Math.Abs(x[i] - z[i]));
                partedProducts.Add($"{name} {worst:E2}");
                if (partedProducts.Count == 12) break;
            }
        if (runtime.ProductTapPrefixesForTests != null || Environment.GetEnvironmentVariable("TS_TEST_TAP_FILTER") is { Length: > 0 })
            _output.WriteLine($"Flash Next on {backend}: tapped {string.Join(" ", px?.Keys ?? Enumerable.Empty<string>())}");
        _output.WriteLine($"Flash Next on {backend}: {px?.Count ?? 0} nodes tapped; first parting: " +
            (partedProducts.Count == 0 ? "none" : string.Join(", ", partedProducts)));
        Assert.Equal("bit for bit", control);
        Assert.Equal("bit for bit", apart);
    }

    [CudaTheory]
    [InlineData("qwen4exp")]
    [InlineData("qwen4exp-qsa")]
    [InlineData("qwen35")]
    public void DirectCudaRowsBesideOtherPositionsAreTheRowsAlone(string family) => AssertRowsBesideOthers(family, BackendType.Cuda);
}
