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
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// Rows that found no device memory on a later stage of a layer split, after earlier stages had run them: they run again from their
/// start only where the states and rings still hold what they read, else their request ends. The recurrent states that take every row
/// in are PipelinedChunkRuleTests' cases; here are DeepSeek V4.1's, which hold each position's rows in its own place, and rings.
/// </summary>
public sealed class StageRepeatTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-stage-repeat-" + Guid.NewGuid().ToString("N"));

    public StageRepeatTests()
    {
        Directory.CreateDirectory(_dir);
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
    }

    public void Dispose()
    {
        StandardDecoderModel.RingGeometryForTests.Value = null;
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(3, 120)).ToArray();
    }

    /// <summary>A model over <paramref name="stages"/> stages; <c>-rings</c>: its sliding-window rings hold 32 cells.</summary>
    private StandardDecoderModel Open(string family, int stages, BackendType backend = BackendType.Cpu)
    {
        StandardDecoderModel.RingGeometryForTests.Value = family.EndsWith("-rings", StringComparison.Ordinal) ? (16, 16) : null;
        return family switch
        {
            "gemma4-rings" => new Gemma4RuntimeModel(new Gemma4DenseSyntheticModelBuilder { Window = 8 }.Write(Path.Combine(_dir, family + ".gguf")),
                BackendType.Cpu, 1, null, stages),
            "gpt-oss-rings" => new GptOssRuntimeModel(new GptOssSyntheticModelBuilder { SinkCenter = 2f, SinkSpread = 1f, SlidingWindow = 8 }
                .Write(Path.Combine(_dir, family + ".gguf")), BackendType.Cpu, 1, null, stages, null),
            "muse-glimmer-rings" => (StandardDecoderModel)MuseGlimmerArchitecture.CreateRuntimeModel(new MuseGlimmerSyntheticModelBuilder
            {
                BlockCount = 8, SlidingWindow = 8, LogitScale = 0.19612f, Softcap = 20f, HeadScale = 3f, BlockOutputScale = 0.004f,
            }.Write(Path.Combine(_dir, family + ".gguf")), BackendType.Cpu, 1, null, stages),
            "qwen4" => new Qwen4ExpRuntimeModel(Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, family + ".gguf"), contextLength: 4096, expertCount: 64),
                backend, layerSplitDegree: stages),
            "nemochonk" => new NemoChonkRuntimeModel(new NemoChonkSyntheticModelBuilder { Vocab = 128 }.Write(Path.Combine(_dir, family + ".gguf")),
                backend, layerSplitDegree: stages),
            _ => (StandardDecoderModel)DeepSeek41Architecture.CreateRuntimeModel(
                DeepSeekGoldens.WriteFixture(family.Replace("-rings", ""), Path.Combine(_dir, family)), backend, layerSplitDegree: stages),
        };
    }

    /// <summary>A step whose last stage is refused as often as it is tried: DeepSeek V4.1's slots keep a state, but each position's rows
    /// lie in its own place, so the step runs again from its first stage, to the bits of a step with room. (Taken for a recurrence, it
    /// ended its requests; with experts on the host, whose stages are tried once, at the first shortage.)</summary>
    [Theory]
    [InlineData("v41", 2, "prompt")]
    [InlineData("v41", 2, "later turn")]
    [InlineData("v41", 2, "decode")]
    [InlineData("v41", 2, "several")]
    [InlineData("v41-rings", 2, "later turn")]
    [InlineData("v41-rings", 2, "several")]
    [InlineData("v41-span", 3, "later turn")]
    [InlineData("v41-span", 3, "decode")]
    public void AStepRunsAgainWhereItsStatesLieByPosition(string family, int stages, string kind)
    {
        int[][] prompts = { Tokens(41, 5), Tokens(12, 6), Tokens(9, 7) };
        string[] ids = { "a", "b", "c" };
        List<float[]> Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, stages);
            int[] of = kind == "several" ? new[] { 1, 0, 2 } : new[] { 0 };
            int[] chunk = Tokens(Math.Min(37, model.MaxSequenceStepRows - 1), 15);   // (not as many as the steps before it: their graph)
            int[][] rows = kind == "several" ? new[] { new[] { 9 }, chunk, new[] { 17 } } : kind == "decode" ? new[] { new[] { 9 } } : new[] { chunk };
            int[] starts = kind == "several" ? new[] { prompts[1].Length, 0, prompts[2].Length } : new[] { kind == "prompt" ? 0 : prompts[0].Length };
            string[] names = of.Select(i => ids[i]).ToArray();
            for (int i = 0; i < of.Length; i++)
            {
                model.EnsureSequenceSlot(names[i], 128);
                if (starts[i] > 0) Assert.True(model.TryForwardUnified(new[] { names[i] }, new[] { prompts[of[i]] }, new[] { 0 }, new float[1][]));
            }
            var logits = new float[names.Length][];
            int graphs = 0;
            if (shortage) model.GraphAllocationFailureForTests = (_, _) => ++graphs > stages - 1 && graphs <= stages - 1 + 3;   // (the last stage's)
            Assert.True(model.TryForwardUnified(names, rows, starts, logits));
            if (shortage) Assert.True(graphs >= 2 * stages - 1 + 3, $"{graphs} graphs: the step did not run again from its first stage");
            model.GraphAllocationFailureForTests = null;
            var all = logits.Select(l => (float[])l.Clone()).ToList();
            for (int step = 0; step < 6; step++)
            {
                Assert.True(model.TryForwardUnified(names, names.Select(_ => new[] { 30 + step }).ToArray(),
                    starts.Select((at, i) => at + rows[i].Length + step).ToArray(), logits));
                all.AddRange(logits.Select(l => (float[])l.Clone()));
            }
            return all;
        }
        AssertBits(Serve(shortage: false), Serve(shortage: true), $"{family} over {stages} stages, {kind}");
    }

    /// <summary>
    /// A layer whose experts are in host memory finds no device memory for its part of a step, once the layers before it have run. DeepSeek V4.1's states
    /// hold each position's rows in its own place: the step runs again, to the bits of one with room. A hybrid's states have taken the rows in, so its
    /// request ends with the memory's error (run again on them, the step gave other logits and no message), and the next request in its slot gives the
    /// bits of a run with room.
    /// </summary>
    [Theory]
    [InlineData("v41", "prompt", false)]
    [InlineData("v41", "decode", false)]
    [InlineData("qwen4", "prompt", true)]
    [InlineData("qwen4", "decode", true)]
    [InlineData("nemochonk", "prompt", true)]
    [InlineData("nemochonk", "decode", true)]
    [InlineData("nemochonk", "media", true)]     // (a prompt chunk with media runs in the active cache, one request at a time)
    public void AStepThatEndsAtAHostedLayerRunsAgainOnlyOnStatesItLeft(string family, string kind, bool ends)
    {
        int[] prompt = Tokens(23, 5), chunk = kind == "decode" ? new[] { 9 } : Tokens(17, 6);
        using IDisposable hosted = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        List<float[]> Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, 1, TestGates.PinnedGgmlBackend);
            var logits = new float[1][];
            void Step(int[] rows, int start)
            {
                if (kind == "media" && rows.Length > 1) logits[0] = model.ForwardUnifiedMedia("a", rows, start);
                else Assert.True(model.TryForwardUnified(new[] { "a" }, new[] { rows }, new[] { start }, logits));
            }
            void Begin()
            {
                model.EnsureSequenceSlot("a", 128);
                Step(prompt, 0);
            }
            Begin();
            if (shortage)
            {
                GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.InputsUnplaced, 1);
                try
                {
                    if (ends)
                    {
                        var ex = Assert.Throws<DeviceMemoryExhaustedException>(() => Step(chunk, prompt.Length));
                        Assert.Contains("(layer ", ex.Message);
                        Assert.Equal(-1, ex.RowsRun!["a"]);
                    }
                    else Step(chunk, prompt.Length);
                }
                finally { GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.InputsUnplaced, 0); }
                if (ends)
                {
                    model.OnSequenceReleased("a");
                    Begin();
                }
            }
            if (!shortage || ends) Step(chunk, prompt.Length);
            var all = new List<float[]> { (float[])logits[0].Clone() };
            for (int step = 0; step < 3; step++)
            {
                Step(new[] { 30 + step }, prompt.Length + chunk.Length + step);
                all.Add((float[])logits[0].Clone());
            }
            return all;
        }
        AssertBits(Serve(shortage: false), Serve(shortage: true), $"{family} on {TestGates.PinnedGgmlBackend}, {kind}");
    }

    /// <summary>
    /// A pipelined prompt behind <paramref name="start"/> tokens of an earlier turn that finds no memory from wavefront
    /// <paramref name="wavefront"/> on, 12 rows a chunk. Its first rows read the positions before it: a ring of 32 cells still holds
    /// them after two chunks and not after four, whose rows lie in their places. Run again there, the prompt gave other logits and no
    /// message (Gemma 4's test model: 3.4e-2 to 9.5e-2 away); its request ends with the memory's error. Elsewhere it runs again, to the
    /// bits of a run with room, as does the next request in the slot of the one that ended. (DeepSeek V4.1's prompts do not go on in
    /// narrower chunks, as a model's with experts on the host do not; the other families' do, and find no memory for those either.)
    /// </summary>
    [Theory]
    [InlineData("gemma4-rings", 40, 2, false)]
    [InlineData("gemma4-rings", 40, 4, true)]
    [InlineData("gemma4-rings", 40, 6, true)]
    [InlineData("gemma4-rings", 0, 6, false)]    // nothing before it
    [InlineData("gpt-oss-rings", 40, 2, false)]
    [InlineData("gpt-oss-rings", 40, 4, true)]
    [InlineData("muse-glimmer-rings", 40, 2, false)]
    [InlineData("muse-glimmer-rings", 40, 4, true)]
    [InlineData("v41-rings", 41, 1, false)]
    [InlineData("v41-rings", 41, 6, true)]
    [InlineData("v41-rings", 0, 6, false)]
    [InlineData("v41", 41, 6, false)]            // its rings hold the prompt whole
    public void APipelinedPromptRunsAgainWhereItsRingsHoldTheRowsBeforeIt(string family, int start, int wavefront, bool ends)
    {
        int[] before = Tokens(Math.Max(1, start), 4), prompt = Tokens(91, 3);
        string[] id = { "a" };
        List<float[]> Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, 2);
            model.LeastNarrowedChunkForTests = 6;
            model.PipelinedPromptForTests = true;
            model.PromptChunkTokensForTests = 12;
            var logits = new float[1][];
            void Before()
            {
                model.EnsureSequenceSlot("a", 256);
                if (start > 0) Assert.True(model.TryForwardUnified(id, new[] { before }, new[] { 0 }, logits));
            }
            Before();
            int ran = model.PipelinedWavefronts;
            if (shortage)
            {
                int seen = 0;
                model.WavefrontAllocationFailureForTests = (_, _) => seen++ >= wavefront;
                var error = Assert.Throws<DeviceMemoryExhaustedException>(() => model.TryForwardUnified(id, new[] { prompt }, new[] { start }, new float[1][]));
                model.WavefrontAllocationFailureForTests = null;
                Assert.Equal(wavefront, model.PipelinedWavefronts - ran);
                Assert.Equal(ends ? -1 : 0, error.RowsRun!.GetValueOrDefault("a"));
                if (ends)
                {
                    model.OnSequenceReleased("a");
                    Before();
                }
            }
            Assert.True(model.TryForwardUnified(id, new[] { prompt }, new[] { start }, logits));
            var all = new List<float[]> { (float[])logits[0].Clone() };
            for (int step = 0; step < 4; step++)
            {
                Assert.True(model.TryForwardUnified(id, new[] { new[] { 30 + step } }, new[] { start + prompt.Length + step }, logits));
                all.Add((float[])logits[0].Clone());
            }
            return all;
        }
        AssertBits(Serve(shortage: false), Serve(shortage: true), $"{family} from {start}, no memory from wavefront {wavefront} on");
    }

    /// <summary>Two prompts of one step, and no memory once chunks of the first have run: it ends (Qwen4's recurrent states took them in);
    /// nothing of the second ran, so that one runs again from its start, to the bits of a run with room.</summary>
    [Fact]
    public void APromptThatHadNotBegunRunsAgain()
    {
        int[] first = Tokens(40, 3), second = Tokens(37, 8);
        List<float[]> Serve(bool shortage)
        {
            using StandardDecoderModel model = Open("qwen4", 2);
            model.LeastNarrowedChunkForTests = 6;
            model.PipelinedPromptForTests = true;
            model.PromptChunkTokensForTests = 12;
            foreach (string id in new[] { "a", "b" }) model.EnsureSequenceSlot(id, 128);
            var logits = new float[2][];
            var all = new List<float[]>();
            if (shortage)
            {
                int seen = 0;
                model.WavefrontAllocationFailureForTests = (_, _) => seen++ >= 2;
                var error = Assert.Throws<DeviceMemoryExhaustedException>(
                    () => model.TryForwardUnified(new[] { "a", "b" }, new[] { first, second }, new[] { 0, 0 }, new float[2][]));
                model.WavefrontAllocationFailureForTests = null;
                Assert.Equal((-1, 0), (error.RowsRun!.GetValueOrDefault("a"), error.RowsRun!.GetValueOrDefault("b")));
                model.OnSequenceReleased("a");
                model.EnsureSequenceSlot("a", 128);
            }
            Assert.True(model.TryForwardUnified(new[] { "a", "b" }, new[] { first, second }, new[] { 0, 0 }, logits));
            all.AddRange(logits.Select(l => (float[])l.Clone()));
            Assert.True(model.TryForwardUnified(new[] { "a", "b" }, new[] { new[] { 9 }, new[] { 30 } }, new[] { first.Length, second.Length }, logits));
            all.AddRange(logits.Select(l => (float[])l.Clone()));
            return all;
        }
        AssertBits(Serve(shortage: false), Serve(shortage: true), "two prompts, no memory from wavefront 2 on");
    }

    private static void AssertBits(List<float[]> expected, List<float[]> actual, string what)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
            Assert.True(expected[i].AsSpan().SequenceEqual(actual[i]),
                $"{what}: logits {i} differ (max |d| {expected[i].Zip(actual[i], (x, y) => Math.Abs(x - y)).Max():E2})");
    }
}
