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
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// How many rows the chunks of a pipelined prompt take where the model is a mixture of many routed experts
/// (StandardDecoderModel.PipelinedChunks.cs): the count of chunks that takes the least time, what bounds a chunk, which of
/// several prompts pipeline, and the logits against the same chunks one after another and against the prompt as one step.
/// </summary>
public sealed class PipelinedChunkRuleTests : IDisposable
{
    private const int Fixed = StandardDecoderModel.ExpertStepFixedRows, Widest = StandardDecoderModel.MaxExpertChunkRows;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-pipelined-chunks-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public PipelinedChunkRuleTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    /// <summary>Qwen4 with <paramref name="experts"/> experts, four a row: 64 are many (the shared rule), 16 are not.</summary>
    private string Fixture(int experts = 64, int context = 4096)
        => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4-{experts}-{context}.gguf"), contextLength: context, expertCount: experts);

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(3, 250)).ToArray();
    }

    /// <summary>The count is the one of least time over every count, for any number of stages: k chunks are k + stages - 1
    /// wavefronts of the fixed part and a chunk's rows. One stage never cuts, and a step without a fixed part cuts to the row.</summary>
    [Fact]
    public void TheChunksAreAsManyAsTakeTheLeastTime()
    {
        foreach (int stages in new[] { 1, 2, 3, 4, 8 })
            foreach (int fixedRows in new[] { 50, 384, Fixed, 1500 })
                foreach (int rows in new[] { 1, 2, 255, 561, 1088, 2059, 4089, 8178, 16383 })
                {
                    double Time(int k) => (k + stages - 1.0) * (fixedRows + (double)rows / k);
                    int count = StandardDecoderModel.PipelinedChunkCount(rows, stages, fixedRows);
                    Assert.InRange(count, 1, rows);
                    double least = Enumerable.Range(1, Math.Min(rows, 400)).Min(Time);
                    Assert.True(Time(count) <= least + 1e-6, $"{rows} rows over {stages} stages at {fixedRows}: {count} chunks take {Time(count)}, the least is {least}");
                    if (stages == 1) Assert.Equal(1, count);
                }
        Assert.Equal(12, StandardDecoderModel.PipelinedChunkCount(12, 2, 0));
    }

    /// <summary>What the rule takes over two stages at the lengths it was measured at (Qwen4-35B-A3B on two A40s): one step for
    /// the prompts of about 0.5K and 1K tokens, two chunks at 2K and 4K, four at 8K (three would be wider than the warm-up's
    /// prompt), and 256 rows where the model is no mixture of many experts or the placement was not measured.</summary>
    [Fact]
    public void TwoStagesTakeTheMeasuredChunks()
    {
        using var model = new Qwen4ExpRuntimeModel(Fixture(), BackendType.Cpu, layerSplitDegree: 2);
        Assert.Equal(256, model.PipelinedChunkRowsForTests(8178, 8178));
        model.ExpertChunkCostForTests = (Fixed, Widest);
        int Chunks(int rows) => (rows + model.PipelinedChunkRowsForTests(rows, rows) - 1) / model.PipelinedChunkRowsForTests(rows, rows);
        Assert.Equal(new[] { 1, 1, 2, 2, 4, 8 }, new[] { 561, 1088, 2059, 4089, 8178, 16383 }.Select(Chunks));
        // Evenly: no chunk of a few rows past the last full one.
        Assert.Equal(1030, model.PipelinedChunkRowsForTests(2059, 2059));
        Assert.Equal(2045, model.PipelinedChunkRowsForTests(8178, 8178));
        // TS_PIPELINED_CHUNK and a test's chunk override it.
        model.PromptChunkTokensForTests = 16;
        Assert.Equal(16, model.PipelinedChunkRowsForTests(8178, 8178));
        using var one = new Qwen4ExpRuntimeModel(Fixture(), BackendType.Cpu);
        one.ExpertChunkCostForTests = (Fixed, Widest);
        Assert.Equal(256, one.PipelinedChunkRowsForTests(8178, 8178));
    }

    /// <summary>A model whose steps may carry <see cref="MostRows"/> rows at the end of the window it asks about.</summary>
    private sealed class WindowedModel(string path) : Mistral3Model(path, BackendType.Cpu, 1, null, 2)
    {
        public int AskedEnd;
        protected override int FamilyPromptStepTokens(int start, int remaining)
        {
            AskedEnd = start + remaining;
            return AskedEnd > 1000 ? 24 : 0;
        }
    }

    /// <summary>A chunk is no wider than what the family's steps may carry at the prompt's end (Qwen4's selection holds more for a
    /// longer window), than the rows every device has room for, or than the rings take a step, and the prompt is cut evenly
    /// into the chunks that leaves.</summary>
    [Fact]
    public void AChunkFitsTheWindowTheDevicesAndTheRings()
    {
        string path = new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(_dir, "mistral3.gguf"));
        using (var model = new WindowedModel(path))
        {
            model.ExpertChunkCostForTests = (8, 64);
            int wide = model.PipelinedChunkRowsForTests(640, 640);
            Assert.Equal(640, model.AskedEnd);
            Assert.InRange(wide, 40, 64);
            Assert.InRange(model.PipelinedChunkRowsForTests(640, 2000), 20, 24);
            Assert.Equal(2000, model.AskedEnd);
        }
        using (var model = new Mistral3Model(path, BackendType.Cpu, 1, null, 2))
        {
            model.ExpertChunkCostForTests = (Fixed, Widest);
            Assert.Equal(2045, model.PipelinedChunkRowsForTests(8178, 8178));
            // 1 MB a row learned, room for 700 rows past the run floor: chunks of at most 512 rows.
            model.PromptBytesPerRowForTests = 1L << 20;
            model.GraphCacheDeviceMemoryForTests = () => ((128L << 20) + 700L * (1L << 20), 4L << 30);
            Assert.Equal(512, model.PipelinedChunkRowsForTests(8178, 8178));
            // Room for fewer rows than a prompt step is ever cut to: that step.
            model.GraphCacheDeviceMemoryForTests = () => (100L << 20, 4L << 30);
            Assert.InRange(model.PipelinedChunkRowsForTests(8178, 8178), 200, 256);
        }
        StandardDecoderModel.RingGeometryForTests.Value = (16, 16);
        try
        {
            string gemma = new Gemma4DenseSyntheticModelBuilder().Write(Path.Combine(_dir, "gemma4.gguf"));
            using var model = new Gemma4RuntimeModel(gemma, BackendType.Cpu, 1, null, 2);
            Assert.True(model.MaxSequenceStepRows <= 16, "the fixture's rings bound a step");
            model.ExpertChunkCostForTests = (Fixed, Widest);
            // A prompt that one step cannot take pipelines in steps the rings hold, whatever its length.
            Assert.InRange(model.PipelinedChunkRowsForTests(40, 40), 8, model.MaxSequenceStepRows);
            Assert.Equal(12, model.PipelinedChunkRowsForTests(12, 12));
        }
        finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
    }

    public static TheoryData<string, int> Families => new() { { "qwen4", 2 }, { "qwen4", 3 }, { "qwen3vl", 2 }, { "gemma4", 2 } };

    private StandardDecoderModel Open(string family, BackendType backend, int stages) => family switch
    {
        "qwen4" => new Qwen4ExpRuntimeModel(Fixture(), backend, layerSplitDegree: stages),
        "qwen3vl" => new Qwen3VLModel(new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3vlmoe", PreTokenizer = "qwen2", IncludeMistralControlTokens = false, IncludeQkNorms = true,
            RopeBase = 10000f, LayerCount = 4, MoeExperts = 4, MoeTopK = 2,
        }.Write(Path.Combine(_dir, "qwen3vl.gguf")), backend, 1, null, stages),
        "gemma4" => new Gemma4RuntimeModel(new Gemma4DenseSyntheticModelBuilder().Write(Path.Combine(_dir, "gemma4.gguf")), backend, 1, null, stages),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    /// <summary>
    /// A server's step of several prompts whose shares are narrower than the chunk of all their rows: each share of more rows than
    /// a chunk of its own costs is a chunk (none had pipelined below one whole chunk: four 8K prompts at once share 4,096-row
    /// steps, 1,024 rows each), a shorter one stays in the step of the last rows. The logits are those of each long prompt's
    /// rows as a step of its own, one after another, bit for bit, and the decode steps' after them.
    /// </summary>
    [Theory]
    [MemberData(nameof(Families))]
    public void SharesOfAStepPipelineAsChunksOfTheirOwn(string family, int stages)
    {
        int[][] prompts = { Tokens(21, 1), Tokens(20, 2), Tokens(19, 3), Tokens(20, 4), Tokens(7, 5) };
        string[] ids = { "a", "b", "c", "d", "short" };
        (List<float[]> Rows, int Prompts, int Wavefronts) Serve(bool pipelined)
        {
            using StandardDecoderModel model = Open(family, BackendType.Cpu, stages);
            model.ExpertChunkCostForTests = (12 * (stages - 1), 64);
            model.PipelinedPromptForTests = pipelined;
            model.PipelinedPromptDisabledForTests = !pipelined;
            foreach (string id in ids) model.EnsureSequenceSlot(id, 64);
            var one = new float[1][];
            var logits = new float[ids.Length][];
            if (pipelined) Assert.True(model.TryForwardUnified(ids, prompts, new int[ids.Length], logits));
            else
            {
                for (int i = 0; i < 4; i++) Assert.True(model.TryForwardUnified(new[] { ids[i] }, new[] { prompts[i][..^1] }, new[] { 0 }, one));
                Assert.True(model.TryForwardUnified(ids, prompts.Select((p, i) => i < 4 ? new[] { p[^1] } : p).ToArray(),
                    prompts.Select((p, i) => i < 4 ? p.Length - 1 : 0).ToArray(), logits));
            }
            var rows = logits.Select(l => (float[])l.Clone()).ToList();
            for (int step = 0; step < 2; step++)
            {
                int[][] next = rows.Skip(rows.Count - ids.Length).Select(r => new[] { Array.IndexOf(r, r.Max()) }).ToArray();
                Assert.True(model.TryForwardUnified(ids, next, prompts.Select(p => p.Length + step).ToArray(), logits));
                rows.AddRange(logits.Select(l => (float[])l.Clone()));
            }
            return (rows, model.PipelinedSlotPrompts, model.PipelinedWavefronts);
        }
        var alone = Serve(pipelined: false);
        var together = Serve(pipelined: true);
        Assert.Equal(0, alone.Prompts);
        Assert.Equal(4, together.Prompts);
        Assert.Equal(4 + stages - 1, together.Wavefronts);
        AssertBits(alone.Rows, together.Rows, $"{family} over {stages} stages");
    }

    /// <summary>How far cutting a prompt at all moves the logits (relative L2): 1e-4, the bound of the other prompt rounds; 1e-2 for
    /// Qwen4's fixture, which ONE device cuts with up to 6.4e-3 between its chunks and the prompt as one step (three prompts,
    /// chunks of 4 to 37 rows, 2026-12-24): a last-bit difference of an attention sum rounds an int8 activation the other way, and
    /// the random weights carry it on. The stages themselves change no bit.</summary>
    private static double CutTolerance(string family) => family == "qwen4" ? 1e-2 : 1e-4;

    /// <summary>The same measured where the test runs: twice the most ONE device's logits move when <paramref name="prompt"/> is cut
    /// into pieces of <paramref name="pieces"/> rows in place of one step, but <see cref="CutTolerance"/> at least. (The fixture's
    /// 3,000-token prompt on two A40s: 1.5e-2 in two chunks, with the bits of those chunks one after another.)</summary>
    private double CutToleranceOn(string family, BackendType backend, int[] prompt, params int[] pieces)
    {
        List<float[]> Serve(int piece)
        {
            using StandardDecoderModel model = Open(family, backend, 1);
            string[] id = { "r" };
            model.EnsureSequenceSlot("r", prompt.Length + 8);
            var logits = new float[1][];
            var all = new List<float[]>();
            for (int from = 0; from < prompt.Length - 1; from += piece)
                Assert.True(model.TryForwardUnified(id, new[] { prompt[from..Math.Min(prompt.Length - 1, from + piece)] }, new[] { from }, logits));
            int at = prompt.Length - 1;
            foreach (int token in new[] { prompt[^1], 9, 17, 30 })
            {
                Assert.True(model.TryForwardUnified(id, new[] { new[] { token } }, new[] { at++ }, logits));
                all.Add((float[])logits[0].Clone());
            }
            return all;
        }
        List<float[]> whole = Serve(prompt.Length);
        double most = pieces.Max(piece => Serve(piece).Select((row, i) => Apart(whole[i], row)).Max());
        _output.WriteLine($"{family} on one {backend} device: cut into pieces of {string.Join(" / ", pieces)} rows, relL2 {most:E2} from the prompt as one step");
        return Math.Max(CutTolerance(family), 2 * most);
    }

    private static double Apart(float[] expected, float[] actual)
        => Math.Sqrt(expected.Zip(actual, (x, y) => (double)(x - y) * (x - y)).Sum()) / Math.Sqrt(expected.Sum(v => (double)v * v));

    /// <summary>A lone prompt through the server's route at the rule's chunks: the logits of the same chunks one after another
    /// bit for bit, those of the prompt as one step within what cutting it changes on one device (<see cref="CutTolerance"/>),
    /// and the same decode tokens after either.</summary>
    [Theory]
    [MemberData(nameof(Families))]
    public void ALonePromptIsItsChunksOneAfterAnother(string family, int stages)
        => AssertLonePrompt(family, stages, BackendType.Cpu, Tokens(75, 7), (6, 64), CutTolerance(family));

    private void AssertLonePrompt(string family, int stages, BackendType backend, int[] prompt, (int, int)? cost, double tolerance)
    {
        (List<float[]> Rows, int Wavefronts, int Chunk) Serve(string way)
        {
            using StandardDecoderModel model = Open(family, backend, stages);
            model.ExpertChunkCostForTests = cost;
            int rows = prompt.Length - 1, chunk = model.PipelinedChunkRowsForTests(rows, rows);
            model.PipelinedPromptForTests = way == "pipelined" && backend == BackendType.Cpu;
            model.PipelinedPromptDisabledForTests = way != "pipelined";
            string[] id = { "r" };
            model.EnsureSequenceSlot("r", prompt.Length + 8);
            var logits = new float[1][];
            if (way == "chunks")
            {
                for (int from = 0; from < rows; from += chunk)
                    Assert.True(model.TryForwardUnified(id, new[] { prompt[from..Math.Min(rows, from + chunk)] }, new[] { from }, logits));
                Assert.True(model.TryForwardUnified(id, new[] { prompt[rows..] }, new[] { rows }, logits));
            }
            else Assert.True(model.TryForwardUnified(id, new[] { prompt }, new[] { 0 }, logits));
            var all = new List<float[]> { (float[])logits[0].Clone() };
            for (int i = 0; i < 3; i++)
            {
                Assert.True(model.TryForwardUnified(id, new[] { new[] { Array.IndexOf(all[^1], all[^1].Max()) } }, new[] { prompt.Length + i }, logits));
                all.Add((float[])logits[0].Clone());
            }
            return (all, model.PipelinedWavefronts, chunk);
        }
        var chunks = Serve("chunks");
        var pipelined = Serve("pipelined");
        var whole = Serve("whole");
        int pieces = (prompt.Length - 1 + chunks.Chunk - 1) / chunks.Chunk;
        Assert.True(pieces >= 2, $"the prompt is one chunk ({chunks.Chunk} rows)");
        Assert.Equal(pieces + stages - 1, pipelined.Wavefronts);
        Assert.Equal(0, whole.Wavefronts);
        AssertBits(chunks.Rows, pipelined.Rows, $"{family} on {backend} over {stages} stages in {pieces} chunks of {chunks.Chunk}");
        double most = FurthestApart(whole.Rows, pipelined.Rows);
        _output.WriteLine($"{family} on {backend} over {stages} stages: {pieces} chunks of {chunks.Chunk} rows; from the prompt as one step relL2 {most:E2}");
        Assert.True(most <= tolerance, $"{family} on {backend}: relL2 {most:E2} from the prompt as one step");
    }

    /// <summary>The startup warm-up's prompt runs as one step through the stages where the same prompt pipelines afterwards, so each
    /// stage's arena is made for as many rows as the widest chunk has.</summary>
    [Fact]
    public void TheWarmupRunsItsPromptAsOneStep()
    {
        using var model = new Qwen4ExpRuntimeModel(Fixture(), BackendType.Cpu, layerSplitDegree: 2);
        model.ExpertChunkCostForTests = (2, 16);
        model.PipelinedPromptForTests = true;
        model.WarmUpKernels();
        Assert.Equal(0, model.PipelinedWavefronts);
        model.ForwardRefill(Tokens(32, 9));
        Assert.True(model.PipelinedWavefronts > 2, "the warm-up's length pipelines in a request");
    }

    // ---------------------------------------------------------------- devices without room for a wide chunk

    public static TheoryData<string, int, int, int> Shortages()
    {
        var data = new TheoryData<string, int, int, int>();
        // Family, stages, the wavefront that first finds no memory (0: nothing ran; 1 and 2: chunks lie between the stages; the
        // last: every chunk ran but on the last stage), and how many tries in a row fail.
        foreach ((string family, int stages) in new[] { ("qwen4", 2), ("qwen4", 3), ("qwen3vl", 2), ("gemma4", 2) })
            foreach (int wavefront in new[] { 0, 1, 2, 4 })
                data.Add(family, stages, wavefront, 1);
        data.Add("qwen4", 2, 1, 3);
        data.Add("qwen4", 3, 2, 3);
        return data;
    }

    /// <summary>
    /// A wavefront that finds no device memory does not fail its prompt: the chunks between the stages go through the stages they
    /// miss and the rest pipelines in narrower chunks. No stage runs a row twice (Qwen4's recurrent states and n-gram history would
    /// count it twice), so the logits are the prompt's within what cutting it elsewhere changes, and the decode steps' after them.
    /// </summary>
    [Theory]
    [MemberData(nameof(Shortages))]
    public void AWavefrontWithoutMemoryGoesOnNarrower(string family, int stages, int wavefront, int tries)
        => AssertShortage(family, stages, BackendType.Cpu, Tokens(75, 21), wavefront, tries, (6, 24), least: 4, CutTolerance(family));

    private void AssertShortage(string family, int stages, BackendType backend, int[] prompt, int wavefront, int tries, (int, int) cost, int least, double tolerance)
    {
        (List<float[]> Rows, int Narrowed, int Failed) Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, backend, stages);
            model.ExpertChunkCostForTests = cost;
            model.LeastNarrowedChunkForTests = least;
            model.PipelinedPromptForTests = backend == BackendType.Cpu;
            int failed = 0, seen = 0;
            if (shortage)
                model.WavefrontAllocationFailureForTests = (first, rows) => seen++ >= wavefront && failed < tries && ++failed > 0;
            string[] id = { "r" };
            model.EnsureSequenceSlot("r", prompt.Length + 8);
            var logits = new float[1][];
            Assert.True(model.TryForwardUnified(id, new[] { prompt }, new[] { 0 }, logits));
            Assert.True(model.PipelinedWavefronts > 0);
            var all = new List<float[]> { (float[])logits[0].Clone() };
            for (int i = 0; i < 3; i++)
            {
                Assert.True(model.TryForwardUnified(id, new[] { new[] { Array.IndexOf(all[^1], all[^1].Max()) } }, new[] { prompt.Length + i }, logits));
                all.Add((float[])logits[0].Clone());
            }
            return (all, model.PipelinedPromptsNarrowed, failed);
        }
        var plain = Serve(shortage: false);
        var narrowed = Serve(shortage: true);
        Assert.Equal(0, plain.Narrowed);
        Assert.Equal(tries, narrowed.Failed);
        Assert.Equal(tries, narrowed.Narrowed);
        double most = FurthestApart(plain.Rows, narrowed.Rows);
        _output.WriteLine($"{family} on {backend} over {stages} stages, wavefront {wavefront} short {tries}x: relL2 {most:E2} from the prompt with room");
        Assert.True(most <= tolerance, $"{family} on {backend}, wavefront {wavefront} short {tries}x: relL2 {most:E2} from the prompt with room");
    }

    /// <summary>
    /// Several prompts of one step, a wavefront of which finds no memory: the chunks between the stages are finished, the prompt
    /// that was cut goes on where it was and the prompts after it follow, all narrower. Every request keeps its own rows: its logits
    /// are those of the step with room within what cutting a prompt elsewhere changes, and the next tokens are the same.
    /// </summary>
    [Theory]
    [InlineData("qwen4", 2, 1)]
    [InlineData("qwen4", 2, 3)]
    [InlineData("qwen4", 3, 4)]
    [InlineData("qwen3vl", 2, 2)]
    [InlineData("gemma4", 2, 4)]
    public void SeveralPromptsWithoutMemoryGoOnNarrower(string family, int stages, int wavefront)
    {
        int[][] prompts = { Tokens(41, 31), Tokens(23, 32), Tokens(37, 33), Tokens(5, 34) };
        string[] ids = { "a", "b", "c", "short" };
        (List<float[]> Rows, int Narrowed, int Pipelined) Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, BackendType.Cpu, stages);
            model.ExpertChunkCostForTests = (6 * (stages - 1), 24);   // (the short prompt stays below what pipelines alone)
            model.LeastNarrowedChunkForTests = 4;
            model.PipelinedPromptForTests = true;
            int seen = 0;
            if (shortage) model.WavefrontAllocationFailureForTests = (_, _) => seen++ == wavefront;
            foreach (string id in ids) model.EnsureSequenceSlot(id, 64);
            var logits = new float[ids.Length][];
            Assert.True(model.TryForwardUnified(ids, prompts, new int[ids.Length], logits));
            var rows = logits.Select(l => (float[])l.Clone()).ToList();
            for (int step = 0; step < 2; step++)
            {
                int[][] next = rows.Skip(rows.Count - ids.Length).Select(r => new[] { Array.IndexOf(r, r.Max()) }).ToArray();
                Assert.True(model.TryForwardUnified(ids, next, prompts.Select(p => p.Length + step).ToArray(), logits));
                rows.AddRange(logits.Select(l => (float[])l.Clone()));
            }
            return (rows, model.PipelinedPromptsNarrowed, model.PipelinedSlotPrompts);
        }
        var plain = Serve(shortage: false);
        var narrowed = Serve(shortage: true);
        Assert.Equal((0, 3), (plain.Narrowed, plain.Pipelined));
        Assert.Equal((1, 3), (narrowed.Narrowed, narrowed.Pipelined));
        double most = FurthestApart(plain.Rows, narrowed.Rows);
        _output.WriteLine($"{family} over {stages} stages, three prompts at once, wavefront {wavefront} short: relL2 {most:E2} from the step with room");
        Assert.True(most <= CutTolerance(family), $"{family}, wavefront {wavefront} short: relL2 {most:E2} from the step with room");
    }

    /// <summary>The largest relative L2 between two runs' logits; their most likely tokens must be the same.</summary>
    private static double FurthestApart(List<float[]> expected, List<float[]> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        double most = 0;
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(Array.IndexOf(expected[i], expected[i].Max()), Array.IndexOf(actual[i], actual[i].Max()));
            most = Math.Max(most, Apart(expected[i], actual[i]));
        }
        return most;
    }

    /// <summary>Memory that never comes: the prompt narrows to the least chunk, gives up idle memory once and then fails as a step without
    /// memory does, and the next request is served.</summary>
    [Fact]
    public void AWavefrontThatNeverFindsMemoryFailsItsPromptAlone()
    {
        using StandardDecoderModel model = Open("qwen4", BackendType.Cpu, 2);
        model.ExpertChunkCostForTests = (6, 24);
        model.LeastNarrowedChunkForTests = 6;
        model.PipelinedPromptForTests = true;
        model.EnsureSequenceSlot("a", 96);
        model.WavefrontAllocationFailureForTests = (_, _) => true;
        var logits = new float[1][];
        int[] prompt = Tokens(75, 3);
        Assert.Throws<TensorSharp.Runtime.Scheduling.DeviceMemoryExhaustedException>(
            () => model.TryForwardUnified(new[] { "a" }, new[] { prompt }, new[] { 0 }, logits));
        model.WavefrontAllocationFailureForTests = null;
        model.EnsureSequenceSlot("b", 96);
        Assert.True(model.TryForwardUnified(new[] { "b" }, new[] { prompt }, new[] { 0 }, logits));
        float[] after = (float[])logits[0].Clone();
        using StandardDecoderModel fresh = Open("qwen4", BackendType.Cpu, 2);
        fresh.ExpertChunkCostForTests = (6, 24);
        fresh.PipelinedPromptForTests = true;
        fresh.EnsureSequenceSlot("b", 96);
        Assert.True(fresh.TryForwardUnified(new[] { "b" }, new[] { prompt }, new[] { 0 }, logits));
        AssertBits(new List<float[]> { (float[])logits[0].Clone() }, new List<float[]> { after }, "the request after one that found no memory");
    }

    /// <summary>A model that only just fits: the warm-up's prompt finds no room as one step, so it runs in the chunks there is room for,
    /// and the startup goes on.</summary>
    [Fact]
    public void AWarmupWithoutRoomForTheWidestChunkRunsNarrower()
    {
        using var model = new Qwen4ExpRuntimeModel(Fixture(), BackendType.Cpu, layerSplitDegree: 2);
        model.ExpertChunkCostForTests = (2, 16);
        model.PipelinedPromptForTests = true;
        model.LeastNarrowedChunkForTests = 4;
        int wide = 0;
        // (Each stage's graph asks once: the second stage's finds no room, now and when it is tried again.)
        model.GraphAllocationFailureForTests = (counts, _) => counts.Sum() >= 31 && ++wide >= 2;
        model.WarmUpKernels();
        Assert.True(wide >= 2, "the warm-up's prompt did not run as one step first");
        Assert.True(model.PipelinedWavefronts > 2, "the warm-up's prompt did not run in chunks");
    }

    /// <summary>
    /// A step through the stages whose later stage finds no memory: that stage runs again once there is room, not the stages before
    /// it, whose recurrent states (Qwen4's delta nets) the step has advanced already. Every logit is that of a step with room.
    /// </summary>
    [Theory]
    [InlineData("qwen4", 2, 2)]
    [InlineData("qwen4", 3, 2)]
    [InlineData("qwen4", 3, 3)]
    [InlineData("qwen3vl", 2, 2)]
    public void AStageWithoutMemoryRunsAgainAlone(string family, int stages, int failing)
    {
        int[] prompt = Tokens(40, 5);
        List<float[]> Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, BackendType.Cpu, stages);
            model.EnsureSequenceSlot("a", 96);
            int graphs = 0;
            if (shortage) model.GraphAllocationFailureForTests = (counts, _) => counts[0] > 1 && ++graphs == failing;
            var logits = new float[1][];
            Assert.True(model.TryForwardUnified(new[] { "a" }, new[] { prompt }, new[] { 0 }, logits));
            if (shortage) Assert.True(graphs > failing, "no stage was refused");
            var all = new List<float[]> { (float[])logits[0].Clone() };
            Assert.True(model.TryForwardUnified(new[] { "a" }, new[] { new[] { 9 } }, new[] { prompt.Length }, logits));
            all.Add((float[])logits[0].Clone());
            return all;
        }
        AssertBits(Serve(shortage: false), Serve(shortage: true), $"{family} over {stages} stages, stage {failing - 1} short once");
    }

    // ---------------------------------------------------------------- two ggml_cuda GPUs, the rule by itself

    /// <summary>The same on two ggml_cuda GPUs, whose rows between the stages lie on the second device: a shortage at the first
    /// wavefront, with a chunk between the stages, and at the last.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData(0, 1)]
    [InlineData(1, 1)]
    [InlineData(2, 1)]
    [InlineData(1, 3)]
    public void AWavefrontWithoutMemoryGoesOnNarrowerOnTwoGgmlCudaGpus(int wavefront, int tries)
        => AssertShortage("qwen4", 2, BackendType.GgmlCuda, Tokens(3001, 23), wavefront, tries, (Fixed, Widest), least: 256,
            CutToleranceOn("qwen4", BackendType.GgmlCuda, Tokens(3001, 23), 256, 750, 1500));

    /// <summary>On two ggml_cuda GPUs a mixture of 64 experts, four a row, follows the rule without being told: a prompt of 3,000
    /// tokens in two chunks, the bits of the two one after another, and the prompt as one step within what cutting it changes on
    /// one of them (<see cref="CutToleranceOn"/>).</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void ALonePromptIsItsChunksOneAfterAnotherOnTwoGgmlCudaGpus()
        => AssertLonePrompt("qwen4", 2, BackendType.GgmlCuda, Tokens(3001, 11), null, CutToleranceOn("qwen4", BackendType.GgmlCuda, Tokens(3001, 11), 256, 750, 1500));

    /// <summary>Muse-Glimmer is dense and has its own measured number on ggml_cuda: 512 rows (or what its rings take a step) from
    /// 1,024 rows on, 256 below; shares of 256 rows of a step still pipeline.</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void MuseGlimmerTakesItsMeasuredChunksOnTwoGgmlCudaGpus()
    {
        string path = new MuseGlimmerSyntheticModelBuilder { SlidingWindow = 1024 }.Write(Path.Combine(_dir, "glimmer.gguf"));
        using var model = (MuseGlimmerRuntimeModel)MuseGlimmerArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda, layerSplitDegree: 2);
        Assert.Equal(Math.Min(512, model.MaxSequenceStepRows), model.PipelinedChunkRowsForTests(4096, 4096));
        Assert.Equal(256, model.PipelinedChunkRowsForTests(1023, 1023));
    }

    /// <summary>On two ggml_cuda GPUs the warm-up leaves the shared compute arenas the size of a
    /// <see cref="StandardDecoderModel.MaxExpertChunkRows"/>-row step within its window: a pipelined prompt as long as the warm-up's
    /// grows neither device's. (Pipelined, the warm-up had sized them for its own narrower chunks. A chunk further on grows them by
    /// what the longer window adds to its attention, as a step on one device does.)</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void TheWarmupLeavesTheArenasSizedForTheWidestChunkOnTwoGgmlCudaGpus()
    {
        using var model = new Qwen4ExpRuntimeModel(Fixture(context: 8192), BackendType.GgmlCuda, layerSplitDegree: 2);
        Assert.Equal(Widest, model.PipelinedChunkRowsForTests(2 * Widest, 2 * Widest));
        model.WarmUpKernels();
        Assert.Equal(0, model.PipelinedWavefronts);
        long[] warmed = Arenas();
        model.ForwardRefill(Tokens(Widest, 13));
        Assert.Equal(3, model.PipelinedWavefronts);
        model.ResetKVCache();
        long[] after = Arenas();
        model.ForwardRefill(Tokens(2 * Widest + 1, 13));
        long[] longer = Arenas();
        _output.WriteLine($"shared arenas by device after the warm-up {Kilobytes(warmed)}, after a pipelined prompt of its length {Kilobytes(after)}, " +
            $"after two chunks of {Widest} rows {Kilobytes(longer)}");
        Assert.True(warmed.All(b => b > 0), "the warm-up grew no arena: the measure sees nothing");
        Assert.Equal(warmed, after);

        static string Kilobytes(long[] bytes) => string.Join(" / ", bytes.Select(b => b >> 10)) + " KiB";
        static long[] Arenas() => new[] { 0, 1 }.Select(rank =>
        {
            var a = GgmlBasicOps.SharedArenaBytes(rank);
            return a.Prompt + a.MoeStream;
        }).ToArray();
    }

    private static void AssertBits(List<float[]> expected, List<float[]> actual, string what)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
            Assert.True(expected[i].AsSpan().SequenceEqual(actual[i]),
                $"{what}: logits {i} differ (max |d| {expected[i].Zip(actual[i], (x, y) => Math.Abs(x - y)).Max():E2})");
    }
}
