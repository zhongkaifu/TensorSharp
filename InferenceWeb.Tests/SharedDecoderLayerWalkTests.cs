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
// a KV-shared stack with per-layer embeddings (Gemma 4) and a recurrent one (Qwen 3.5); the ranks prune the rows the
// head does not read as one device does (Gemma 4's KV-shared tail, LFM3's last feed-forward); and a prompt's steps before
// its last run none of the work nothing reads. The ranks' devices are simulated (SimulatedDeviceGroup): functional
// evidence, not GPU evidence.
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
        "lfm3" => new Lfm3SyntheticModelBuilder().Write(Path.Combine(_dir, "lfm3.gguf")),
        // Routed experts in every layer (Qwen4's between hyper-connections, the last mixer sparse attention), or in the last one.
        "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp.gguf"), indexerTopK: 8),
        "gptoss" => new GptOssSyntheticModelBuilder { SinkCenter = 2f, SinkSpread = 1f }.Write(Path.Combine(_dir, "gptoss.gguf")),
        "nemotron" => new NemotronSyntheticModelBuilder().Write(Path.Combine(_dir, "nemotron.gguf")),
        "raon" => new RaonSyntheticModelBuilder().Write(Path.Combine(_dir, "raon.gguf")),
        "glm5next" => GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(Path.Combine(_dir, "glm5next.gguf")),
        "deepseek41" => Dsv41SyntheticModelBuilder.Write(_dir),
        // Its feed-forward ends in a convolution that keeps its last rows.
        "inkling2" => new Inkling2SyntheticModelBuilder().Write(Path.Combine(_dir, "inkling2.gguf")),
        // Three streams between its blocks; a layer without a feed-forward; recurrent layers, the first and the last among them.
        "nemochonk" => new NemoChonkSyntheticModelBuilder().Write(Path.Combine(_dir, "nemochonk.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    private static StandardDecoderModel Create(string family, string path, SimulatedDeviceGroup group = null, BackendType backend = BackendType.Cpu)
    {
        int tp = group?.Degree ?? 1;
        return family switch
        {
            "mistral3" => new Mistral3Model(path, backend, tp, group),
            "gemma4" => new Gemma4RuntimeModel(path, backend, tp, group),
            "qwen35" => new Qwen35RuntimeModel(path, backend, tp, group),
            "lfm3" => new Lfm3RuntimeModel(path, backend, tp, group),
            "qwen4exp" => new Qwen4ExpRuntimeModel(path, backend, tpDegree: tp, tpGroup: group),
            "gptoss" => new GptOssRuntimeModel(path, backend, tp, group),
            "nemotron" => new NemotronRuntimeModel(path, backend, tp, group),
            "raon" => new RaonRuntimeModel(path, backend),
            "glm5next" => new Glm5NextRuntimeModel(path, backend),
            "deepseek41" => new DeepSeek41RuntimeModel(path, backend),
            "inkling2" => new Inkling2RuntimeModel(path, backend),
            "nemochonk" => new NemoChonkRuntimeModel(path, backend, tp, group),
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

    /// <summary>
    /// Tensor-parallel ranks prune the KV-shared tail as one device does (the fixture's layers 6 and 7, which attend layers 4
    /// and 5's caches): a prompt step's ranks run the tail over each sequence's last row, every rank alike, so each all-reduce
    /// of the tail sums those rows alone. A lone prompt of r rows reduces 2 x tail x (r - 1) rows fewer than the unpruned
    /// ranks; the logits are the unpruned ranks' (the kept rows' products take fewer rows) and one device's, for lone prompts
    /// (one past the 208-token window) and three in one batched step, and the decode rows after them read the same caches.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RankGraphsPruneTheKvSharedTailAsOneDevice(bool compiled)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = Fixture("gemma4");
        int[][] prompts = { Tokens(23, 3), Tokens(230, 4), Tokens(41, 5) };
        int[] decode = { 11, 12, 13 };
        List<float[]> Run(int tp, bool prune, out int prunedSteps, out long[] promptPayload, out int tail, out int hidden)
        {
            var group = tp > 1 ? new SimulatedDeviceGroup(tp) : null;
            using var model = (Gemma4RuntimeModel)Create("gemma4", path, group);
            model.KvSharedTailPruningDisabledForTests = !prune;
            model.CompiledRankedStepsForTests = compiled;
            int layers = model.Config.NumLayers;
            tail = 0;
            while (tail < layers && model.KvSourceForTests(layers - 1 - tail) != layers - 1 - tail) tail++;
            hidden = model.Config.HiddenSize;
            var rows = new List<float[]>();
            promptPayload = new long[prompts.Length];
            for (int p = 0; p < prompts.Length; p++)
            {
                model.ResetKVCache();
                long before = group?.Collectives.Snapshot().PayloadBytes ?? 0;
                rows.Add((float[])model.ForwardRefill(prompts[p]).Clone());
                promptPayload[p] = (group?.Collectives.Snapshot().PayloadBytes ?? 0) - before;
                foreach (int t in decode) rows.Add((float[])model.Forward(new[] { t }).Clone());
            }
            var slots = Assert.IsAssignableFrom<IBatchedPagedModel>(model);
            string[] ids = { "a", "b", "c" };
            foreach (string id in ids) Assert.True(slots.BindSequenceCache(id), "a new request gets a fresh slot");
            var logits = new float[ids.Length][];
            Assert.True(slots.TryForwardBatchedFusedPrefill(ids, prompts, new int[ids.Length], logits));
            rows.AddRange(logits.Select(l => (float[])l.Clone()));
            prunedSteps = model.KvSharedTailPrunedSteps;
            return rows;
        }
        List<float[]> every = Run(2, prune: false, out int none, out long[] everyPayload, out int tail, out int hidden);
        List<float[]> pruned = Run(2, prune: true, out int steps, out long[] prunedPayload, out _, out _);
        List<float[]> single = Run(1, prune: true, out _, out _, out _, out _);
        Assert.Equal(0, none);
        Assert.True(tail > 0, "the fixture has no KV-shared tail");
        Assert.True(steps >= prompts.Length + 1, $"compiled={compiled}: {steps} ranked steps pruned their KV-shared tail");
        for (int p = 0; p < prompts.Length; p++)
            Assert.Equal(2L * tail * (prompts[p].Length - 1) * hidden * sizeof(float), everyPayload[p] - prunedPayload[p]);
        // As on one device (Gemma4RuntimeTests.PrunedKvSharedTailMatchesEveryRow): the managed executor's pruned rows sit up
        // to 2.7e-3 from the unpruned ones on some prompts; a wrong tail (a mask, a position, a per-layer row) moves them 0.1 to 1.
        // Against one pruned device the ranks' partial sums tip the fixture's quantized activations (its NoiseTolerance).
        double worstCut = 0, worstDevice = 0;
        for (int i = 0; i < every.Count; i++)
        {
            double rel = RelL2(pruned[i], every[i]);
            worstCut = Math.Max(worstCut, rel);
            Assert.True(rel <= 1e-2, $"compiled={compiled} row {i}: ranks' KV-shared tail over the last rows vs every row, relL2 {rel:E3}");
            rel = RelL2(pruned[i], single[i]);
            worstDevice = Math.Max(worstDevice, rel);
            Assert.True(rel <= 0.025, $"compiled={compiled} row {i}: pruned ranks vs one pruned device, relL2 {rel:E3}");
        }
        _output.WriteLine($"compiled={compiled}: {steps} pruned steps; worst relL2 {worstCut:E2} against every row, {worstDevice:E2} against one device");
    }

    /// <summary>
    /// Under a tied head (the token embedding, which is not split by vocabulary) tensor-parallel ranks run the last layer's
    /// feed-forward on the rows the head reads, as one device does (LFM3 opts into PrunesLastLayerRows): a lone prompt of r rows
    /// reduces r - 1 rows fewer than the unpruned ranks, and the logits are theirs. Under a vocabulary-split head (an untied
    /// one) the ranks keep every row there: that head picks the sequences' last rows from the step's rows itself.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void RankGraphsPruneTheLastFeedForwardUnlessTheHeadIsSplitByVocabulary(bool untied, bool compiled)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = new Lfm3SyntheticModelBuilder { UntiedOutput = untied }.Write(Path.Combine(_dir, $"lfm3-{untied}.gguf"));
        int[][] prompts = { Tokens(23, 6), Tokens(6, 7), Tokens(13, 8) };
        List<float[]> Run(bool prune, out int prunedSteps, out long[] promptPayload, out bool vocabHead, out int hidden)
        {
            var group = new SimulatedDeviceGroup(2);
            using var model = new Lfm3RuntimeModel(path, BackendType.Cpu, 2, group);
            model.LastLayerPruningDisabledForTests = !prune;
            model.CompiledRankedStepsForTests = compiled;
            vocabHead = model.HeadSplitByVocabulary;
            hidden = model.Config.HiddenSize;
            var rows = new List<float[]>();
            promptPayload = new long[prompts.Length];
            for (int p = 0; p < prompts.Length; p++)
            {
                model.ResetKVCache();
                long before = group.Collectives.Snapshot().PayloadBytes;
                rows.Add((float[])model.ForwardRefill(prompts[p]).Clone());
                promptPayload[p] = group.Collectives.Snapshot().PayloadBytes - before;
                rows.Add((float[])model.Forward(new[] { 71 }).Clone());
            }
            var slots = Assert.IsAssignableFrom<IBatchedPagedModel>(model);
            string[] ids = { "a", "b", "c" };
            foreach (string id in ids) Assert.True(slots.BindSequenceCache(id), "a new request gets a fresh slot");
            var logits = new float[ids.Length][];
            Assert.True(slots.TryForwardBatchedFusedPrefill(ids, prompts, new int[ids.Length], logits));
            rows.AddRange(logits.Select(l => (float[])l.Clone()));
            prunedSteps = model.LastLayerPrunedSteps;
            return rows;
        }
        List<float[]> every = Run(prune: false, out int none, out long[] everyPayload, out bool vocabHead, out int hidden);
        List<float[]> pruned = Run(prune: true, out int steps, out long[] prunedPayload, out _, out _);
        Assert.Equal(0, none);
        Assert.Equal(untied, vocabHead);
        if (untied) Assert.Equal(0, steps);
        else Assert.True(steps >= prompts.Length + 1, $"compiled={compiled}: {steps} ranked steps pruned their last layer");
        for (int p = 0; p < prompts.Length; p++)
            Assert.Equal(untied ? 0 : (long)(prompts[p].Length - 1) * hidden * sizeof(float), everyPayload[p] - prunedPayload[p]);
        // The managed executor's F32 products block by rows (1.5e-6 between a row alone and in a batch).
        double worst = 0;
        for (int i = 0; i < every.Count; i++)
        {
            double rel = RelL2(pruned[i], every[i]);
            worst = Math.Max(worst, rel);
            Assert.True(rel <= 1e-5, $"untied={untied} compiled={compiled} row {i}: relL2 {rel:E3}");
        }
        _output.WriteLine($"untied={untied} compiled={compiled}: {steps} pruned steps; worst relL2 {worst:E2}");
    }

    /// <summary>
    /// A prompt's steps before its last run for the caches they write: neither the head nor what only it would read is emitted
    /// (Gemma 4's KV-shared tail, the last layer's feed-forward) in the rounds of a chunk that end no request's chunk and in a
    /// chunk the scheduler asks no logits of, and those rounds overlap on the discrete GPUs. The last chunk's logits and the
    /// decode steps' after it are, bit for bit, those of the same steps with every layer and the head emitted one after
    /// another (where the backend joins ops by their memory, within that rounding). The rings hold 32 rows a step, a prompt chunk's shape, or 8, a decode step's (Gemma 4's and LFM3's windows
    /// wrap in the first prompt), so their chunks take several rounds, the other families' one. A family whose feed-forward
    /// writes a state (Inkling 2) runs every layer.
    /// </summary>
    [Theory]
    [InlineData("gemma4", "managed")]
    [InlineData("gemma4", "ggml")]
    [InlineData("lfm3", "managed")]
    [InlineData("lfm3", "ggml")]
    [InlineData("mistral3", "managed")]
    [InlineData("mistral3", "ggml")]
    [InlineData("qwen35", "managed")]
    [InlineData("qwen35", "ggml")]
    [InlineData("qwen4exp", "managed")]
    [InlineData("qwen4exp", "ggml")]
    [InlineData("gptoss", "managed")]
    [InlineData("gptoss", "ggml")]
    [InlineData("nemotron", "managed")]
    [InlineData("nemotron", "ggml")]
    [InlineData("raon", "managed")]
    [InlineData("raon", "ggml")]
    [InlineData("glm5next", "ggml")]
    [InlineData("deepseek41", "ggml")]
    [InlineData("inkling2", "managed")]
    [InlineData("inkling2", "ggml")]
    [InlineData("nemochonk", "managed")]
    [InlineData("nemochonk", "ggml")]
    public void PromptStepsBeforeTheLastRunNothingUnread(string family, string executor)
        => AssertUnreadStepsMatch(family, executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Cpu);

    [MlxTheory]
    [InlineData("gemma4")]
    [InlineData("lfm3")]
    public void PromptStepsBeforeTheLastRunNothingUnreadOnMlx(string family) => AssertUnreadStepsMatch(family, BackendType.Mlx);

    [CudaTheory]
    [InlineData("gemma4")]
    [InlineData("lfm3")]
    [InlineData("mistral3")]
    public void PromptStepsBeforeTheLastRunNothingUnreadOnDirectCuda(string family) => AssertUnreadStepsMatch(family, BackendType.Cuda);

    private void AssertUnreadStepsMatch(string family, BackendType backend)
    {
        // (DeepSeek V4.1 replays a call's last rows at its end, which rounds of a decode step's rows cannot hold.)
        foreach (int stepRows in family == "deepseek41" ? new[] { 32 } : new[] { 32, 8 }) AssertUnreadStepsMatch(family, backend, stepRows);
    }

    private void AssertUnreadStepsMatch(string family, BackendType backend, int stepRows)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string path = Fixture(family);
        // The last steps have two and three rows, fewer than a short convolution looks back (Inkling 2's three rows before each):
        // the rows the head reads take what a step nothing read left in the last layer's window. The long prompt is alone in the
        // round of eight rows before that, the short one beside it in every step of its own.
        int[][] prompts = { Tokens(232, 1), Tokens(41, 2) };
        int[] cut = { 150, 38 };
        List<float[]> Run(bool everyLayer, out int unread)
        {
            StandardDecoderModel.RingGeometryForTests.Value = (stepRows, stepRows);
            StandardDecoderModel model;
            try { model = Create(family, path, backend: backend); }
            finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
            using var _ = model;
            Assert.True(model.SupportsUnifiedPrefillWithoutLogits);
            model.UnreadStreamPruningDisabledForTests = everyLayer;
            model.PromptOverlapDisabledForTests = everyLayer;
            var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
            int vocab = model.Config.VocabSize;
            // Ids of the fixture's own vocabulary (Inkling 2's has 61 rows: an id past them reads whatever lies behind the table).
            int[][] mine = Array.ConvertAll(prompts, prompt => Array.ConvertAll(prompt, token => token % vocab));
            string[] ids = { "a", "b" };
            foreach (string id in ids) unified.EnsureSequenceSlot(id, 320);
            var logits = new float[ids.Length][];
            int[][] first = { mine[0][..cut[0]], mine[1][..cut[1]] }, rest = { mine[0][cut[0]..], mine[1][cut[1]..] };
            if (everyLayer) Assert.True(unified.TryForwardUnified(ids, first, new[] { 0, 0 }, logits));
            else
            {
                Assert.True(unified.TryForwardUnifiedRows(ids, first, new[] { 0, 0 }, new float[2][], new bool[2], logits, new float[2][]));
                Assert.All(logits, Assert.Null);
            }
            Assert.True(unified.TryForwardUnified(ids, rest, cut, logits));
            var rows = new List<float[]>();
            int[] at = { prompts[0].Length, prompts[1].Length };
            for (int step = 0; ; step++)
            {
                rows.AddRange(logits.Select(l => l.AsSpan(0, vocab).ToArray()));
                if (step == 4) break;
                Assert.True(unified.TryForwardUnified(ids, logits.Select(l => new[] { Argmax(l, vocab) }).ToArray(), (int[])at.Clone(), logits));
                for (int s = 0; s < at.Length; s++) at[s]++;
            }
            unread = model.UnreadStreamSteps;
            return rows;
        }
        List<float[]> every = Run(everyLayer: true, out int none), pruned = Run(everyLayer: false, out int steps);
        Assert.Equal(0, none);
        // (Steps traced: a decode-shaped round may run on the graph of the one before it.)
        int least = family is "gemma4" or "lfm3" ? 5 : family == "inkling2" ? 0 : 1;
        Assert.True(steps >= least && (least > 0 || steps == 0), $"{family} {backend}: {steps} steps left out what nothing reads");
        Assert.Equal(every.Count, pruned.Count);
        // ggml-cuda and ggml-vulkan join some runs of ops into one kernel or do not, by where the allocator put their tensors, and a joined
        // run rounds otherwise. The two graphs are laid out differently, so now and then a cache entry of theirs differs in its last bit
        // (Raon on an A40: 5 of 40,960 halves, 2e-7 of a row's logits; with GGML_CUDA_DISABLE_FUSION=1 every bit is the same). A state that a
        // step left unwritten shows at 1e-3.
        double bound = backend is BackendType.GgmlCuda or BackendType.GgmlVulkan ? 1e-5 : 0;
        int apart = 0;
        for (int i = 0; i < every.Count; i++)
        {
            if (every[i].AsSpan().SequenceEqual(pruned[i])) continue;
            double rel = RelL2(pruned[i], every[i]);
            Assert.True(rel <= bound, $"{family} {backend} {stepRows}-row rounds, row {i}: relL2 {rel:E2} from the steps that emit every layer");
            apart++;
        }
        _output.WriteLine($"{family} {backend} {stepRows}-row rounds: {steps} steps left out what nothing reads; {every.Count - apart} of {every.Count} rows bit-identical");
    }

    /// <summary>
    /// The step that ends a prompt runs its last layer's routed experts, and what follows them, on the rows the head reads only.
    /// The runtime's own experts take the step's rows (Qwen4), so the step itself is cut there, for one prompt and for three of
    /// different lengths in one step. Their logits are every row's within the rounding of products of fewer rows; the decode
    /// steps after them read the caches alone, so theirs are the same bits, and so are a drafter's rings, whose target layers'
    /// rows leave the stream before the cut. A drafter that reads the stream leaving the stack keeps every row.
    /// </summary>
    [Theory]
    [InlineData("managed", null)]
    [InlineData("managed", 7)]
    [InlineData("managed", 8)]
    [InlineData("ggml", null)]
    [InlineData("ggml", 7)]
    [InlineData("ggml", 8)]
    public void TheStepThatEndsAPromptRunsItsLastExpertsForTheHeadOnly(string executor, int? drafterReads)
        => AssertLastExpertsCut(executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Cpu, drafterReads);

    [MlxTheory]
    [InlineData(null)]
    [InlineData(7)]
    public void TheStepThatEndsAPromptRunsItsLastExpertsForTheHeadOnlyOnMlx(int? drafterReads) => AssertLastExpertsCut(BackendType.Mlx, drafterReads);

    [CudaTheory]
    [InlineData(null)]
    [InlineData(7)]
    public void TheStepThatEndsAPromptRunsItsLastExpertsForTheHeadOnlyOnDirectCuda(int? drafterReads) => AssertLastExpertsCut(BackendType.Cuda, drafterReads);

    private void AssertLastExpertsCut(BackendType backend, int? drafterReads)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string path = Fixture("qwen4exp");
        string draft = drafterReads is int last ? Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5,
            layers: 2, slidingWindow: 64, causal: true, targetLayers: new[] { 2, 5, last }) : null;
        int[][] prompts = { Tokens(41, 1), Tokens(6, 2), Tokens(23, 3) };
        (List<float[]> Ends, List<float[]> After) Run(bool cut, out int steps)
        {
            using var model = new Qwen4ExpRuntimeModel(path, backend, draft);
            model.LastLayerPruningDisabledForTests = !cut;
            var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
            int vocab = model.Config.VocabSize;
            List<float[]> ends = new(), after = new();
            foreach (int[][] together in new[] { prompts[..1], prompts })
            {
                string[] ids = together.Select((_, i) => $"{together.Length} at once, {i}").ToArray();
                foreach (string id in ids) unified.EnsureSequenceSlot(id, 96);
                if (draft != null)
                    for (int s = 0; s < ids.Length; s++) model.FollowPlainPrompt(ids[s], together[s].Length);
                var logits = new float[ids.Length][];
                Assert.True(unified.TryForwardUnified(ids, together, new int[ids.Length], logits), "the unified step declined");
                ends.AddRange(logits.Select(l => l.AsSpan(0, vocab).ToArray()));
                if (draft != null)
                    foreach (string id in ids)
                        for (int layer = 0; layer < model.DFlashSettings.NumLayers; layer++)
                        {
                            var (k, v) = model.DFlashRingContextForTests(id, layer, out int first);
                            Assert.NotEmpty(k);
                            after.Add(new float[] { first });
                            after.Add(k);
                            after.Add(v);
                        }
                int[] at = together.Select(p => p.Length).ToArray();
                for (int token = 61; token < 64; token++)
                {
                    Assert.True(unified.TryForwardUnified(ids, ids.Select(_ => new[] { token }).ToArray(), (int[])at.Clone(), logits));
                    after.AddRange(logits.Select(l => l.AsSpan(0, vocab).ToArray()));
                    for (int s = 0; s < at.Length; s++) at[s]++;
                }
            }
            steps = model.LastLayerPrunedSteps;
            return (ends, after);
        }
        var every = Run(cut: false, out int none);
        var pruned = Run(cut: true, out int cuts);
        Assert.Equal(0, none);
        Assert.Equal(drafterReads == 8 ? 0 : 2, cuts);
        double worst = 0;
        for (int i = 0; i < every.Ends.Count; i++) worst = Math.Max(worst, RelL2(pruned.Ends[i], every.Ends[i]));
        _output.WriteLine($"{backend}, drafter reads {drafterReads?.ToString() ?? "nothing"}: {cuts} steps cut; worst relL2 {worst:E2}");
        Assert.True(cuts > 0 ? worst <= (backend == BackendType.Cpu ? 1e-5 : 2.5e-2) : worst == 0, $"{backend}: worst relL2 {worst:E2} from the steps that run every row");
        Assert.Equal(every.After.Count, pruned.After.Count);
        for (int i = 0; i < every.After.Count; i++)
            Assert.True(every.After[i].AsSpan().SequenceEqual(pruned.After[i]), $"{backend}: result {i} after the prompts is not the same bits");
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
