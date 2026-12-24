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
/// The answer to a prompt with media does not depend on what else the engine is doing. A Gemma 4 checkpoint without
/// per-layer embeddings (the 26B-A4B layout) reads every media row of a step from every other one, so its prompt's first
/// logits depend on which media rows shared a step. Served alone, the prompt is one scheduler step, which the model cuts
/// on its grid; served beside a request that is decoding, the scheduler prefills it in small steps (8 tokens here, 256 in
/// a server), which used to end wherever the cap fell: the rows before such an end never read the media rows after it, and
/// the request answered differently on a busy server (Gemma 4 26B-A4B: 118 of 120 image and video questions alone, 113
/// beside a decoding stream). The steps now end inside no group of media rows (<see cref="MediaStepPolicy"/>).
///
/// <para>Here the engine runs the same prompt alone and beside a decoding request, and the logits its first token is drawn
/// from (TS_DUMP_LOGITS, with the forwards that computed the prompt) are compared: bit for bit on the CPU backends, where
/// the steps are the same forwards; to the fixtures' noise on a GPU. With the scheduler's grouping off (the steps as they
/// were) the logits are far apart. The dump is process-wide state, so the class runs alone.</para>
/// </summary>
[Collection(EngineEnvironmentCollection.Name)]
public sealed class MediaPromptBesideDecodeTests : IDisposable
{
    private const int StepRows = 16, Cap = 8, BlockSize = 16;

    //                             0         1         2         3         4         5
    //                             0123456789012345678901234567890123456789012345678901
    private const string Layout = "TIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIITTTT";   // three images over three windows of 16 rows
    private static readonly (int Start, int End)[] Images = { (1, 16), (16, 32), (32, 48) };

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

    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void AMediaPromptAnswersTheSameAloneAndBesideADecodingRequest(string executor)
        => AssertSameAnswer(executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Cpu);

    [MlxFact]
    public void AMediaPromptAnswersTheSameAloneAndBesideADecodingRequestOnMlx() => AssertSameAnswer(BackendType.Mlx);

    private void AssertSameAnswer(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        bool cpu = backend is BackendType.Cpu or BackendType.GgmlCpu;
        double noise = cpu ? RowCountRounding.GemmaFixtureNoise : 3e-2;
        string fixture = new Gemma4MoeSyntheticModelBuilder { SlidingWindow = 32 }.Write(Path.Combine(_dir, $"a4b-{backend}.gguf"));

        var alone = Prefill(backend, fixture, beside: false, groups: true);
        var beside = Prefill(backend, fixture, beside: true, groups: true);
        var cut = Prefill(backend, fixture, beside: true, groups: false);

        // Alone: one step for the whole prompt (the model cuts it on its grid). Beside a decoding request: a group a step,
        // which are the grid's windows here (the first with the text row before it), then the text. As it was: the cap.
        Assert.Equal(new[] { Layout.Length }, alone.Steps);
        AssertSteps(new[] { 16, 16, 16, 4 }, beside.Steps);
        AssertSteps(new[] { 8, 8, 8, 8, 8, 8, 4 }, cut.Steps);

        double same = RelL2(beside.Logits, alone.Logits), apart = RelL2(cut.Logits, alone.Logits);
        _output.WriteLine($"{backend}: first-token logits beside a decoding request against the request alone: relL2 {same:E3} " +
            $"with groups kept whole, {apart:E3} with the cap's cuts");
        if (cpu)
            Assert.True(beside.Logits.AsSpan().SequenceEqual(alone.Logits),
                $"{backend}: the prompt beside a decoding request answers {same:E3} from the prompt alone (the same forwards: bit for bit)");
        else
            Assert.True(same <= noise, $"{backend}: the prompt beside a decoding request answers {same:E3} from the prompt alone");
        Assert.True(apart > noise, $"{backend}: with the cap's cuts the prompt answers as it does alone ({apart:E3}): the case does not show the defect");
    }

    /// <summary>The forwards the scheduler gave a prompt beside a decoding request, as the dump's sidecar lists them. The
    /// step that finishes a prompt in a step it shares with other requests' work draws the request's first token (the dump)
    /// before the step is noted, so the list may end one forward early: <paramref name="expected"/>, or it without its
    /// last.</summary>
    private static void AssertSteps(int[] expected, int[] actual)
        => Assert.True(actual.SequenceEqual(expected) || actual.SequenceEqual(expected[..^1]),
            $"the prompt's forwards were {string.Join(", ", actual)}; expected {string.Join(", ", expected)}");

    /// <summary>The prompt through the engine, alone or beside a request that is decoding; the logits its first token was
    /// drawn from and the tokens of each forward the scheduler gave its prompt.</summary>
    private (float[] Logits, int[] Steps) Prefill(BackendType backend, string fixture, bool beside, bool groups)
    {
        string dump = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".f32");
        Gemma4RuntimeModel model;
        StandardDecoderModel.RingGeometryForTests.Value = (StepRows, StepRows);
        try
        {
            model = new Gemma4RuntimeModel(fixture, backend, 1, null, 1);
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
        using (model)
        {
            Assert.Equal(MediaStepPolicy.JointWindows(StepRows), model.MediaStepPolicy);
            var cfg = new SchedulerConfig
            {
                MaxNumBatchedTokens = 256,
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

            int hidden = model.Config.HiddenSize;
            var injector = (ModelMultimodalInjector)model.MultimodalInjector;
            injector.PrepareForTests("media", context =>
            {
                foreach (var (start, end) in Images)
                {
                    var rows = new Tensor(model.DirectAllocatorForTelemetry, DType.Float32, end - start, hidden);
                    rows.SetElementsAsFloat(Enumerable.Range(start, end - start).SelectMany(row => MediaRow(row, hidden)).ToArray());
                    IMediaEmbedding image = context.StoreEmbedding(MediaCacheKind.Image, $"fixture-image-{start}", $"fixture-image-{start}", rows);
                    context.AddVisionSpan(image, start, start, end);
                }
            });
            IReadOnlyList<PromptMediaSpan> spans = injector.GetPreparedMediaSpans("media");
            Assert.Equal(Images.Select(image => (image.Start, image.End)), spans.Select(span => (span.Start, span.End)));
            var prompt = Layout.Select((kind, i) => kind == 'T' ? 3 + (i * 7 + 5) % 120 : 0).ToList();
            var handle = engine.SubmitRequest(new SequenceState("media", prompt, 2, BlockSize, SamplingConfig.Greedy, mediaSpans: spans));
            Assert.True(handle.Completion.Wait(TimeSpan.FromMinutes(5)), "the media request did not finish");
            Assert.True(handle.Completion.Result.Status != SequenceStatus.FinishedError, "the media request failed");
            if (load != null)
            {
                Assert.False(load.Completion.IsCompleted, "the load request ended before the media request: its prompt was not prefilled beside a decode");
                stop.Cancel();
                try { load.Completion.Wait(TimeSpan.FromMinutes(2)); } catch (AggregateException) { }
            }
            injector.ClearPreparedPromptState("media");

            byte[] bytes = File.ReadAllBytes(dump);
            var logits = new float[bytes.Length / sizeof(float)];
            Buffer.BlockCopy(bytes, 0, logits, 0, bytes.Length);
            using JsonDocument sidecar = JsonDocument.Parse(File.ReadAllText(dump + FirstTokenLogitsDump.SidecarSuffix));
            JsonElement root = sidecar.RootElement;
            Assert.Equal("media", root.GetProperty("request_id").GetString());
            Assert.Equal(Images.Length, root.GetProperty("media_spans").GetInt32());
            int[] steps = root.GetProperty("prefill_steps").EnumerateArray().Select(step => step.GetProperty("tokens").GetInt32()).ToArray();
            return (logits, steps);
        }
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
