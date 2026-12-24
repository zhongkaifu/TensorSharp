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
using System.Text.Json;
using System.Threading;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The answer to a prompt with media does not depend on what else the engine is doing, or did. A Gemma 4 checkpoint without
/// per-layer embeddings (the 26B-A4B layout) reads every media row of a step from every other one, so its prompt's first
/// logits depend on which media rows shared a step. Served alone, the prompt is one scheduler step, which the model cuts
/// on its grid; served beside a request that is decoding, the scheduler prefills it in small steps (8 tokens here, 256 in
/// a server), which used to end wherever the cap fell: the rows before such an end never read the media rows after it, and
/// the request answered differently on a busy server (Gemma 4 26B-A4B: 118 of 120 image and video questions alone, 113
/// beside a decoding stream). The steps now end inside no group of media rows (<see cref="MediaStepPolicy"/>), and a prompt
/// continues no cached rows that read another prompt's media (<see cref="MediaStepPlanner.CacheSpans"/>).
///
/// <para>The engine runs the same prompt in both situations and the logits its first token is drawn from (TS_DUMP_LOGITS,
/// with the forwards that computed the prompt) are compared: bit for bit on the CPU backends where the steps are the same
/// forwards; to the fixtures' noise where their row counts differ, and on a GPU. The dump is process-wide state, so the class
/// runs alone.</para>
/// </summary>
[Collection(EngineEnvironmentCollection.Name)]
public sealed class MediaPromptBesideDecodeTests : IDisposable
{
    private const int StepRows = 16, Cap = 8, BlockSize = 16;

    /// <summary>A prompt of <paramref name="Length"/> tokens: text, and <paramref name="Images"/>' rows (the pad token, as the
    /// prompt expander writes). Two prompts hold the same text and the same image wherever they agree on what is there.</summary>
    private sealed record Prompt(int Length, params (int Start, int End)[] Images)
    {
        public List<int> Tokens => Enumerable.Range(0, Length)
            .Select(i => Images.Any(image => image.Start <= i && i < image.End) ? 0 : 3 + (i * 7 + 5) % 120).ToList();
    }

    /// <summary>Three images, each the media of one window of 16 rows: a line of the grid lies at every image's end, so the
    /// steps beside a decoding request (a group a step) are the forwards the model makes of the whole prompt.</summary>
    private static readonly Prompt s_onTheGrid = new(52, (1, 16), (16, 32), (32, 48));

    /// <summary>Three images with text around them, in the way of the grid: its lines at 16 and 32 lie inside the second and
    /// the third, so a window's group is parts of two images and the text between them.</summary>
    private static readonly Prompt s_offTheGrid = new(52, (3, 13), (15, 27), (29, 45));

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-media-beside-decode-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public MediaPromptBesideDecodeTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        FirstTokenLogitsDump.ResetForTests(FirstTokenLogitsDump.EnvironmentPath);
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    private static BackendType BackendOf(string executor) => executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Cpu;

    private static bool IsCpu(BackendType backend) => backend is BackendType.Cpu or BackendType.GgmlCpu;

    /// <summary>What the same answer may differ by where the forwards' row counts differ, or on a GPU.</summary>
    private static double Noise(BackendType backend) => RowCountRounding.GemmaFloatFixtureNoise(backend);

    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void AMediaPromptAnswersTheSameAloneAndBesideADecodingRequest(string executor)
        => AssertSameAnswer(BackendOf(executor), "on the grid", s_onTheGrid, besideSteps: new[] { 16, 16, 16, 4 },
            tightSteps: new[] { 1, 15, 16, 16, 4 }, sameForwards: true);

    [MlxFact]
    public void AMediaPromptAnswersTheSameAloneAndBesideADecodingRequestOnMlx()
        => AssertSameAnswer(BackendType.Mlx, "on the grid", s_onTheGrid, besideSteps: new[] { 16, 16, 16, 4 },
            tightSteps: new[] { 1, 15, 16, 16, 4 }, sameForwards: true);

    [CudaFact]
    public void AMediaPromptAnswersTheSameAloneAndBesideADecodingRequestOnDirectCuda()
        => AssertSameAnswer(BackendType.Cuda, "on the grid", s_onTheGrid, besideSteps: new[] { 16, 16, 16, 4 },
            tightSteps: new[] { 1, 15, 16, 16, 4 }, sameForwards: true);

    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void ImagesAcrossTheGridAnswerTheSameAloneAndBesideADecodingRequest(string executor)
        => AssertSameAnswer(BackendOf(executor), "across the grid", s_offTheGrid, besideSteps: new[] { 3, 13, 16, 13, 7 },
            tightSteps: new[] { 3, 13, 16, 13, 7 }, sameForwards: false);

    [MlxFact]
    public void ImagesAcrossTheGridAnswerTheSameAloneAndBesideADecodingRequestOnMlx()
        => AssertSameAnswer(BackendType.Mlx, "across the grid", s_offTheGrid, besideSteps: new[] { 3, 13, 16, 13, 7 },
            tightSteps: new[] { 3, 13, 16, 13, 7 }, sameForwards: false);

    [CudaFact]
    public void ImagesAcrossTheGridAnswerTheSameAloneAndBesideADecodingRequestOnDirectCuda()
        => AssertSameAnswer(BackendType.Cuda, "across the grid", s_offTheGrid, besideSteps: new[] { 3, 13, 16, 13, 7 },
            tightSteps: new[] { 3, 13, 16, 13, 7 }, sameForwards: false);

    private void AssertSameAnswer(BackendType backend, string name, Prompt prompt, int[] besideSteps, int[] tightSteps, bool sameForwards)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string label = $"{backend}, images {name}", fixture = Fixture(backend, window: 32);

        var alone = Prefill(backend, fixture, prompt, beside: false);
        var beside = Prefill(backend, fixture, prompt, beside: true);
        var tight = Prefill(backend, fixture, prompt, beside: true, budget: Cap);
        var cut = Prefill(backend, fixture, prompt, beside: true, groups: false);

        // Alone: one step for the whole prompt (the model cuts it on its grid). Beside a decoding request: a group a step, also
        // where the step's whole token budget is smaller than a group. As it was: the cap.
        Assert.Equal(new[] { prompt.Length }, alone.Steps);
        AssertSteps(besideSteps, beside.Steps);
        AssertSteps(tightSteps, tight.Steps);
        AssertSteps(new[] { 8, 8, 8, 8, 8, 8, 4 }, cut.Steps);

        double same = RelL2(beside.Logits, alone.Logits), small = RelL2(tight.Logits, alone.Logits), apart = RelL2(cut.Logits, alone.Logits);
        _output.WriteLine($"{label}: first-token logits beside a decoding request against the request alone: relL2 {same:E3} " +
            $"with groups kept whole, {small:E3} with a budget of {Cap} tokens a step, {apart:E3} with the cap's cuts");
        if (IsCpu(backend) && sameForwards)
            Assert.True(beside.Logits.AsSpan().SequenceEqual(alone.Logits),
                $"{label}: the prompt beside a decoding request answers {same:E3} from the prompt alone (the same forwards: bit for bit)");
        else
            Assert.True(same <= Noise(backend), $"{label}: the prompt beside a decoding request answers {same:E3} from the prompt alone");
        Assert.True(small <= Noise(backend), $"{label}: the prompt under a budget smaller than its groups answers {small:E3} from the prompt alone");
        Assert.True(apart > Noise(backend), $"{label}: with the cap's cuts the prompt answers as it does alone ({apart:E3}): the case does not show the defect");
    }

    /// <summary>
    /// The rows of an image that reads the media after it in its window belong to prompts with the same media there. A prompt
    /// that ends its history before another prompt's second image matches the cached tokens past the first one, but the cached
    /// rows of that first image read the second: they are computed again, and the prompt answers as on an engine that never
    /// served the other. The same goes for a prompt that adds an image to a cached one. With the same media, a longer prompt
    /// continues past them.
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void APromptDoesNotContinueRowsThatReadAnotherPromptsImage(string executor) => AssertPrefixReuse(BackendOf(executor));

    [MlxFact]
    public void APromptDoesNotContinueRowsThatReadAnotherPromptsImageOnMlx() => AssertPrefixReuse(BackendType.Mlx);

    [CudaFact]
    public void APromptDoesNotContinueRowsThatReadAnotherPromptsImageOnDirectCuda() => AssertPrefixReuse(BackendType.Cuda);

    private void AssertPrefixReuse(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string fixture = Fixture(backend, window: 128);   // (wider than the prompts: the rings hold every row, any length rewinds)
        // Rows 32-47 are one window: the first prompt has one image there, the second another one after it.
        Prompt one = new(60, (33, 41)), two = new(56, (33, 41), (43, 48)), longer = new(75, (33, 41));

        (float[] Logits, int Reused) Fresh(Prompt prompt)
        {
            using var served = new Served(backend, fixture, Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".f32"));
            return served.Run("fresh", prompt);
        }
        var freshOne = Fresh(one);
        var freshTwo = Fresh(two);
        var freshLonger = Fresh(longer);

        using (var served = new Served(backend, fixture, Path.Combine(_dir, "served.f32")))
        {
            Assert.Equal(0, served.Run("two", two).Reused);
            var after = served.Run("one after two", one);
            var again = served.Run("longer after one", longer);
            var back = served.Run("two after one", two);
            double afterRel = RelL2(after.Logits, freshOne.Logits), againRel = RelL2(again.Logits, freshLonger.Logits),
                backRel = RelL2(back.Logits, freshTwo.Logits);
            _output.WriteLine($"{backend}: one image after a prompt with a second one behind it reused {after.Reused} of {one.Length} tokens, " +
                $"relL2 {afterRel:E3} from a fresh engine; the same image and more text reused {again.Reused} of {longer.Length}, {againRel:E3}; " +
                $"the second image again reused {back.Reused} of {two.Length}, {backRel:E3}");
            // The text before the image (whole, or its full pages), and no row of the image.
            Assert.InRange(after.Reused, 32, 33);
            Assert.True(afterRel <= Noise(backend), $"{backend}: after the prompt with a second image the prompt answers {afterRel:E3} from a fresh engine");
            Assert.InRange(again.Reused, 41, one.Length + 2);   // (its two generated tokens could match too)
            Assert.True(againRel <= Noise(backend), $"{backend}: the longer prompt answers {againRel:E3} from a fresh engine");
            Assert.True(backRel <= Noise(backend), $"{backend}: the second image's prompt answers {backRel:E3} from a fresh engine");
        }

        // What continuing the matched tokens (rows 0-42) would answer: the first image's rows as the second one behind them
        // left them.
        using (Gemma4RuntimeModel model = Create(backend, fixture))
        {
            float[] Forward(string id, Prompt prompt, int from)
            {
                Prepare(model, id, prompt);
                model.MultimodalInjector.QueuePromptEmbeddingsForSlice(from, prompt.Length - from, id);
                return (float[])model.Forward(prompt.Tokens.Skip(from).ToArray()).Clone();
            }
            model.ResetKVCache();
            Forward("two", two, 0);
            Assert.True(model.TryTruncateKVCache(43));
            double staleRel = RelL2(Forward("one", one, 43), freshOne.Logits);
            _output.WriteLine($"{backend}: continuing the first image's rows that read the second one answers {staleRel:E3} from a fresh engine");
            Assert.True(staleRel > Noise(backend), $"{backend}: rows that read another prompt's image answer as the prompt's own ({staleRel:E3}): the case does not show the defect");
        }
    }

    /// <summary>The forwards the scheduler gave a prompt beside a decoding request, as the dump's sidecar lists them. The
    /// step that finishes a prompt in a step it shares with other requests' work draws the request's first token (the dump)
    /// before the step is noted, so the list may end one forward early: <paramref name="expected"/>, or it without its
    /// last.</summary>
    private static void AssertSteps(int[] expected, int[] actual)
        => Assert.True(actual.SequenceEqual(expected) || actual.SequenceEqual(expected[..^1]),
            $"the prompt's forwards were {string.Join(", ", actual)}; expected {string.Join(", ", expected)}");

    /// <summary>The 26B-A4B layout with <paramref name="window"/>-key sliding windows, float weights (no rounding of its own
    /// that comes near an effect) and attention that weighs in the answer: what a media row read shows in the logits.</summary>
    private string Fixture(BackendType backend, int window)
        => new Gemma4MoeSyntheticModelBuilder { SlidingWindow = window, FloatWeights = true, EmbeddingScale = 0.05f, AttentionPostNorm = 1f }
            .Write(Path.Combine(_dir, $"a4b-{backend}-w{window}.gguf"));

    private static Gemma4RuntimeModel Create(BackendType backend, string fixture)
    {
        StandardDecoderModel.RingGeometryForTests.Value = (StepRows, StepRows);
        try
        {
            var model = new Gemma4RuntimeModel(fixture, backend, 1, null, 1);
            Assert.Equal(MediaStepPolicy.JointWindows(StepRows), model.MediaStepPolicy);
            return model;
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
    }

    /// <summary>The spans of <paramref name="prompt"/>'s images for request <paramref name="id"/>, their rows stored as a tower
    /// would leave them.</summary>
    private static IReadOnlyList<PromptMediaSpan> Prepare(Gemma4RuntimeModel model, string id, Prompt prompt)
    {
        int hidden = model.Config.HiddenSize;
        var injector = (ModelMultimodalInjector)model.MultimodalInjector;
        injector.PrepareForTests(id, context =>
        {
            foreach (var (start, end) in prompt.Images)
            {
                string key = $"fixture-image-{start}-{end}";
                IMediaEmbedding image = context.FindEmbedding(MediaCacheKind.Image, key);
                if (image == null)
                {
                    var rows = new Tensor(model.DirectAllocatorForTelemetry, DType.Float32, end - start, hidden);
                    rows.SetElementsAsFloat(Enumerable.Range(start, end - start).SelectMany(row => MediaRow(row, hidden)).ToArray());
                    image = context.StoreEmbedding(MediaCacheKind.Image, key, key, rows);
                }
                context.AddVisionSpan(image, start, start, end);
            }
        });
        IReadOnlyList<PromptMediaSpan> spans = injector.GetPreparedMediaSpans(id);
        Assert.Equal(prompt.Images, spans.Select(span => (span.Start, span.End)));
        return spans;
    }

    /// <summary>What the dump at <paramref name="path"/> holds for <paramref name="id"/>: the logits its first token was drawn
    /// from and the tokens of each forward the scheduler gave its prompt.</summary>
    private static (float[] Logits, int[] Steps) ReadDump(string path, string id, Prompt prompt)
    {
        byte[] bytes = File.ReadAllBytes(path);
        var logits = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, logits, 0, bytes.Length);
        using JsonDocument sidecar = JsonDocument.Parse(File.ReadAllText(path + FirstTokenLogitsDump.SidecarSuffix));
        JsonElement root = sidecar.RootElement;
        Assert.Equal(id, root.GetProperty("request_id").GetString());
        Assert.Equal(prompt.Images.Length, root.GetProperty("media_spans").GetInt32());
        return (logits, root.GetProperty("prefill_steps").EnumerateArray().Select(step => step.GetProperty("tokens").GetInt32()).ToArray());
    }

    /// <summary>An engine with the prefix cache on that serves one conversation's prompts one after another.</summary>
    private sealed class Served : IDisposable
    {
        private readonly Gemma4RuntimeModel _model;
        private readonly InferenceEngine _engine;
        private readonly string _dump;
        private int _requests;

        public Served(BackendType backend, string fixture, string dump)
        {
            _dump = dump;
            _model = Create(backend, fixture);
            _engine = new InferenceEngine(_model, new SchedulerConfig
            {
                MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, NumBlocks = 64, BlockSize = BlockSize,
                EnablePrefixCaching = true, StopRepetition = false, Speculation = SpeculationOptions.Disabled,
            }, NullLogger.Instance);
        }

        public (float[] Logits, int Reused) Run(string id, Prompt prompt)
        {
            string dump = _dump + "." + _requests++;
            FirstTokenLogitsDump.ResetForTests(dump);
            var request = new SequenceState(id, prompt.Tokens, 2, BlockSize, SamplingConfig.Greedy,
                mediaSpans: Prepare(_model, id, prompt), cacheScope: "conversation");
            var handle = _engine.SubmitRequest(request);
            Assert.True(handle.Completion.Wait(TimeSpan.FromMinutes(5)), $"{id} did not finish");
            Assert.True(handle.Completion.Result.Status != SequenceStatus.FinishedError, $"{id} failed: {request.Error}");
            Assert.True(_engine.WhenStepSettledAsync().Wait(TimeSpan.FromMinutes(1)));
            _model.MultimodalInjector.ClearPreparedPromptState(id);
            return (ReadDump(dump, id, prompt).Logits, handle.Completion.Result.PrefixCacheReusedTokens);
        }

        public void Dispose()
        {
            _engine.Dispose();
            _model.Dispose();
        }
    }

    /// <summary>The prompt through a fresh engine, alone or beside a request that is decoding: the logits its first token was
    /// drawn from and the tokens of each forward the scheduler gave it. <paramref name="budget"/> is a step's token budget;
    /// without <paramref name="groups"/> the scheduler cuts as it did before (<see cref="MediaStepPolicy"/> unknown to it).</summary>
    private (float[] Logits, int[] Steps) Prefill(BackendType backend, string fixture, Prompt prompt, bool beside, bool groups = true,
        int budget = 256)
    {
        string dump = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".f32");
        using Gemma4RuntimeModel model = Create(backend, fixture);
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = budget,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = Cap,
            NumBlocks = 64,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
            StopRepetition = false,
            Speculation = SpeculationOptions.Disabled,
        };
        using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
        if (!groups) engine.SchedulerForTests.SetMediaStepPolicy(null);
        FirstTokenLogitsDump.ResetForTests(dump);

        using var stop = new CancellationTokenSource();
        InferenceRequestHandle load = null;
        if (beside)
        {
            // (Created under Suppress: the dump is the media request's, not this one's.)
            SequenceState text;
            using (FirstTokenLogitsDump.Suppress())
                text = new SequenceState("load", Enumerable.Range(0, 8).Select(i => 65 + i * 7 % 50).ToList(), 700, BlockSize,
                    SamplingConfig.Greedy);
            load = engine.SubmitRequest(text, stop.Token);
            for (int read = 0; read < 2;)   // its prompt is computed: it decodes
            {
                var more = load.Tokens.WaitToReadAsync().AsTask();
                Assert.True(more.Wait(TimeSpan.FromMinutes(2)) && more.Result, "the load request ended before it produced two tokens");
                while (load.Tokens.TryRead(out _)) read++;
            }
        }

        var handle = engine.SubmitRequest(new SequenceState("media", prompt.Tokens, 2, BlockSize, SamplingConfig.Greedy,
            mediaSpans: Prepare(model, "media", prompt)));
        Assert.True(handle.Completion.Wait(TimeSpan.FromMinutes(5)), "the media request did not finish");
        Assert.True(handle.Completion.Result.Status != SequenceStatus.FinishedError, "the media request failed");
        if (load != null)
        {
            Assert.False(load.Completion.IsCompleted, "the load request ended before the media request: its prompt was not prefilled beside a decode");
            stop.Cancel();
            try { load.Completion.Wait(TimeSpan.FromMinutes(2)); } catch (AggregateException) { }
        }
        model.MultimodalInjector.ClearPreparedPromptState("media");
        return ReadDump(dump, "media", prompt);
    }

    /// <summary>Row <paramref name="row"/>'s media values (the same in every run).</summary>
    private static float[] MediaRow(int row, int hidden)
    {
        var random = new Random(1000 + row);
        var values = new float[hidden];
        for (int i = 0; i < hidden; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return values;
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
