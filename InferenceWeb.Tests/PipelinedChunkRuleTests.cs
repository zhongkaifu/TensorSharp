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

    /// <summary>A step without a prompt reads no device's free memory: whether there is room to spare is a question about a prompt's
    /// rows. Asked at every decode step, on two A40s it took Qwen4-35B-A3B's from 9.7 to 9.9 ms (the median).</summary>
    [Fact]
    public void ADecodeStepReadsNoDevicesMemory()
    {
        using var model = new Qwen4ExpRuntimeModel(Fixture(), BackendType.Cpu, layerSplitDegree: 2);
        model.ExpertChunkCostForTests = (Fixed, Widest);
        model.PromptBytesPerRowForTests = 1L << 20;
        int reads = 0;
        model.GraphCacheDeviceMemoryForTests = () => { reads++; return (64L << 30, 128L << 30); };
        string[] ids = { "a", "b" };
        int[][] prompts = { Tokens(20, 3), Tokens(31, 4) };
        foreach (string id in ids) model.EnsureSequenceSlot(id, 128);
        var logits = new float[2][];
        Assert.True(model.TryForwardUnified(ids, prompts, new[] { 0, 0 }, logits));
        Assert.True(reads > 0, "the prompts' step did not ask for the room");
        for (int step = 0; step < 6; step++)
        {
            if (step == 3) reads = 0;   // (the first steps make their graphs, which are kept within the device's room)
            Assert.True(model.TryForwardUnified(ids, new[] { new[] { 30 + step }, new[] { 40 + step } },
                new[] { prompts[0].Length + step, prompts[1].Length + step }, logits));
        }
        Assert.Equal(0, reads);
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
        "qwen4-tp2" => new Qwen4ExpRuntimeModel(Fixture(), backend, layerSplitDegree: stages, tpDegree: 2, tpGroup: new SimulatedDeviceGroup(2 * stages)),
        "qwen3vl" => new Qwen3VLModel(new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3vlmoe", PreTokenizer = "qwen2", IncludeMistralControlTokens = false, IncludeQkNorms = true,
            RopeBase = 10000f, LayerCount = 4, MoeExperts = 4, MoeTopK = 2,
        }.Write(Path.Combine(_dir, "qwen3vl.gguf")), backend, 1, null, stages),
        "gemma4" => new Gemma4RuntimeModel(new Gemma4DenseSyntheticModelBuilder { FloatWeights = true }.Write(Path.Combine(_dir, "gemma4.gguf")), backend, 1, null, stages),
        "qwen35" => new Qwen35RuntimeModel(new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "qwen35.gguf")), backend, 1, null, stages),
        "nemotron" => new NemotronRuntimeModel(new NemotronSyntheticModelBuilder { Layout = "SMAMSMAM" }.Write(Path.Combine(_dir, "nemotron.gguf")), backend, 1, null, stages),
        "lfm3" => new Lfm3RuntimeModel(new Lfm3SyntheticModelBuilder { UntiedOutput = true }.Write(Path.Combine(_dir, "lfm3.gguf")), backend, 1, null, stages),
        "glm53flash" => (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(Glm5NextGoldens.WriteFixture("g5n", _dir), backend, layerSplitDegree: stages),
        "raon" => new RaonRuntimeModel(new RaonSyntheticModelBuilder().Write(Path.Combine(_dir, "raon.gguf")), backend, layerSplitDegree: stages),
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
    /// the random weights carry it on. The stages themselves change no bit. (Gemma 4's fixture has float weights here for that
    /// reason: with its quantized ones a cut moved one device's logits by 7e-3 on AVX2 and by 5e-3 on ARM64, but by less than 1e-4
    /// on AVX-512.)</summary>
    private static double CutTolerance(string family) => family == "qwen4" ? 1e-2 : 1e-4;

    /// <summary>The same measured where the test runs: twice the most ONE device's logits move between running
    /// <paramref name="prompt"/> in steps of the rows <paramref name="widths"/>[0] says and of those each other entry says, the last row a
    /// step of its own and <paramref name="tokens"/> after it, but <see cref="CutTolerance"/> at least. (On one A40 the fixture's
    /// 3,000-token prompts move by up to 1.7e-2; two stages at the same widths change no bit of that.)</summary>
    private double CutToleranceOn(string family, BackendType backend, int[] prompt, int[] tokens, params int[][] widths)
    {
        List<float[]>[] rows = Array.ConvertAll(widths, w => InSteps(family, 1, backend, prompt, w, tokens));
        double most = rows.Skip(1).Max(other => rows[0].Zip(other, Apart).Max());
        _output.WriteLine($"{family} on one {backend} device: steps of {string.Join(", or of ", widths.Select(w => string.Join(" + ", w)))} rows, relL2 {most:E2}");
        return Math.Max(CutTolerance(family), 2 * most);
    }

    /// <summary>The logits after <paramref name="prompt"/>, run in steps of <paramref name="widths"/> rows and what they leave as the last,
    /// one stage after another, and after each of <paramref name="tokens"/>.</summary>
    private List<float[]> InSteps(string family, int stages, BackendType backend, int[] prompt, IReadOnlyList<int> widths, int[] tokens)
    {
        using StandardDecoderModel model = Open(family, backend, stages);
        model.PipelinedPromptDisabledForTests = true;
        string[] id = { "r" };
        model.EnsureSequenceSlot("r", prompt.Length + 8);
        var logits = new float[1][];
        int at = 0;
        foreach (int rows in widths.Append(prompt.Length - widths.Sum()))
            Assert.True(model.TryForwardUnified(id, new[] { prompt[at..(at += rows)] }, new[] { at - rows }, logits));
        var all = new List<float[]> { (float[])logits[0].Clone() };
        foreach (int token in tokens)
        {
            Assert.True(model.TryForwardUnified(id, new[] { new[] { token } }, new[] { prompt.Length + all.Count - 1 }, logits));
            all.Add((float[])logits[0].Clone());
        }
        Assert.Equal(0, model.PipelinedWavefronts);
        return all;
    }

    private static int Best(float[] logits) => Array.IndexOf(logits, logits.Max());

    private static double Apart(float[] expected, float[] actual)
        => Math.Sqrt(expected.Zip(actual, (x, y) => (double)(x - y) * (x - y)).Sum()) / Math.Sqrt(expected.Sum(v => (double)v * v));

    /// <summary>The largest relative L2 between two runs' logits; their most likely tokens must be the same.</summary>
    private static double FurthestApart(List<float[]> expected, List<float[]> actual)
    {
        Assert.Equal(expected.Select(Best), actual.Select(Best));
        return expected.Zip(actual, Apart).Max();
    }

    /// <summary>A lone prompt through the server's route at the rule's chunks: the logits of the same chunks one after another, over the
    /// same stages and on ONE device, bit for bit, and the decode steps' after them. The prompt as one step is one device's to the
    /// bit too; between the two lies what cutting a prompt changes on one device (<see cref="CutTolerance"/>).</summary>
    [Theory]
    [MemberData(nameof(Families))]
    public void ALonePromptIsItsChunksOneAfterAnother(string family, int stages)
        => AssertLonePrompt(family, stages, BackendType.Cpu, Tokens(75, 7), (6, 64), CutTolerance(family));

    /// <summary>(Without a <paramref name="tolerance"/> the distance to the prompt as one step is one device's, reported only.)</summary>
    private void AssertLonePrompt(string family, int stages, BackendType backend, int[] prompt, (int, int)? cost, double? tolerance)
    {
        (List<float[]> Rows, int Wavefronts, int Chunk) Serve(bool pipelined, int[]? tokens)
        {
            using StandardDecoderModel model = Open(family, backend, stages);
            model.ExpertChunkCostForTests = cost;
            int rows = prompt.Length - 1, chunk = model.PipelinedChunkRowsForTests(rows, rows);
            model.PipelinedPromptForTests = pipelined && backend == BackendType.Cpu;
            model.PipelinedPromptDisabledForTests = !pipelined;
            string[] id = { "r" };
            model.EnsureSequenceSlot("r", prompt.Length + 8);
            var logits = new float[1][];
            Assert.True(model.TryForwardUnified(id, new[] { prompt }, new[] { 0 }, logits));
            var all = new List<float[]> { (float[])logits[0].Clone() };
            for (int i = 0; i < 3; i++)
            {
                Assert.True(model.TryForwardUnified(id, new[] { new[] { tokens?[i] ?? Best(all[^1]) } }, new[] { prompt.Length + i }, logits));
                all.Add((float[])logits[0].Clone());
            }
            return (all, model.PipelinedWavefronts, chunk);
        }
        var pipelined = Serve(pipelined: true, null);
        int[] tokens = pipelined.Rows.Take(3).Select(Best).ToArray();
        var whole = Serve(pipelined: false, tokens);
        int pieces = (prompt.Length - 1 + pipelined.Chunk - 1) / pipelined.Chunk;
        Assert.True(pieces >= 2, $"the prompt is one chunk ({pipelined.Chunk} rows)");
        Assert.Equal(pieces + stages - 1, pipelined.Wavefronts);
        Assert.Equal(0, whole.Wavefronts);
        int[] widths = Enumerable.Range(0, pieces).Select(i => Math.Min(pipelined.Chunk, prompt.Length - 1 - i * pipelined.Chunk)).ToArray();
        string what = $"{family} on {backend} over {stages} stages in {pieces} chunks of {pipelined.Chunk}";
        AssertBits(InSteps(family, stages, backend, prompt, widths, tokens), pipelined.Rows, $"{what}, against the same one after another");
        AssertBits(InSteps(family, 1, backend, prompt, widths, tokens), pipelined.Rows, $"{what}, against the same on one device");
        AssertBits(InSteps(family, 1, backend, prompt, Array.Empty<int>(), tokens), whole.Rows, $"{family} on {backend} over {stages} stages as one step, against one device");
        double most = FurthestApart(whole.Rows, pipelined.Rows);
        _output.WriteLine($"{what}: the bits of one device; from the prompt as one step relL2 {most:E2}");
        Assert.True(tolerance == null || most <= tolerance, $"{what}: relL2 {most:E2} from the prompt as one step");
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

    public static TheoryData<string, int, int, int, bool> Shortages()
    {
        var data = new TheoryData<string, int, int, int, bool>();
        // Family, stages, the wavefront that first finds no memory (0: nothing ran; 1 and 2: chunks lie between the stages; the
        // last: every chunk ran but on the last stage), how many tries in a row fail, and whether a chunk may be cut narrower.
        foreach ((string family, int stages) in new[] { ("qwen4", 2), ("qwen4", 3), ("qwen3vl", 2), ("gemma4", 2) })
            foreach (int wavefront in new[] { 0, 1, 2, 4 })
                foreach (bool narrower in new[] { true, false })
                    data.Add(family, stages, wavefront, 1, narrower);
        data.Add("qwen4", 2, 1, 3, true);
        data.Add("qwen4", 3, 2, 3, true);
        return data;
    }

    /// <summary>
    /// A wavefront that finds no device memory does not fail its prompt: the chunks between the stages go through the stages they
    /// miss and the rest pipelines in narrower chunks. No stage runs a row twice (Qwen4's recurrent states and n-gram history would
    /// count it twice): where the chunks stay as wide, because idle conversations gave up their memory, the logits and the decode
    /// steps' after them are those of the prompt with room, bit for bit; narrower, they are within what cutting it elsewhere changes.
    /// </summary>
    [Theory]
    [MemberData(nameof(Shortages))]
    public void AWavefrontWithoutMemoryGoesOnNarrower(string family, int stages, int wavefront, int tries, bool narrower)
        => AssertShortage(family, stages, BackendType.Cpu, Tokens(75, 21), wavefront, tries, (6, 24), narrower ? 4 : 24);

    private void AssertShortage(string family, int stages, BackendType backend, int[] prompt, int wavefront, int tries, (int, int) cost, int least)
    {
        // The rows of each stage's steps, in their order.
        (List<float[]> Rows, int Narrowed, int Failed, List<int>[] Widths) Serve(bool shortage, int[]? tokens)
        {
            using StandardDecoderModel model = Open(family, backend, stages);
            model.ExpertChunkCostForTests = cost;
            model.LeastNarrowedChunkForTests = least;
            model.PipelinedPromptForTests = backend == BackendType.Cpu;
            int failed = 0, seen = 0;
            var widths = Enumerable.Range(0, stages).Select(_ => new List<int>()).ToArray();
            model.WavefrontAllocationFailureForTests = (first, rows) =>
            {
                if (shortage && seen++ >= wavefront && failed < tries && ++failed > 0) return true;
                for (int i = 0; i < rows.Length; i++) widths[first + i].Add(rows[i]);
                return false;
            };
            string[] id = { "r" };
            model.EnsureSequenceSlot("r", prompt.Length + 8);
            var logits = new float[1][];
            Assert.True(model.TryForwardUnified(id, new[] { prompt }, new[] { 0 }, logits));
            Assert.True(model.PipelinedWavefronts > 0);
            var all = new List<float[]> { (float[])logits[0].Clone() };
            for (int i = 0; i < 3; i++)
            {
                Assert.True(model.TryForwardUnified(id, new[] { new[] { tokens?[i] ?? Best(all[^1]) } }, new[] { prompt.Length + i }, logits));
                all.Add((float[])logits[0].Clone());
            }
            return (all, model.PipelinedPromptsNarrowed, failed, widths);
        }
        var plain = Serve(shortage: false, null);
        int[] tokens = plain.Rows.Take(3).Select(Best).ToArray();
        var narrowed = Serve(shortage: true, tokens);
        Assert.Equal(0, plain.Narrowed);
        Assert.Equal(tries, narrowed.Failed);
        Assert.Equal(tries, narrowed.Narrowed);
        Assert.All(narrowed.Widths, rows => Assert.Equal(prompt.Length - 1, rows.Sum()));   // (every row once on every stage)
        string what = $"{family} on {backend} over {stages} stages, wavefront {wavefront} short {tries}x, " +
            $"steps of {string.Join(" / ", narrowed.Widths.Select(rows => string.Join(" + ", rows)))} rows by stage";
        double most = FurthestApart(plain.Rows, narrowed.Rows);
        _output.WriteLine($"{what}: relL2 {most:E2} from the prompt with room");
        if (least >= plain.Widths[0].Max())
        {
            Assert.All(narrowed.Widths, rows => Assert.Equal(plain.Widths[0], rows));
            AssertBits(plain.Rows, narrowed.Rows, what);
            return;
        }
        double tolerance = backend == BackendType.Cpu ? CutTolerance(family)
            : CutToleranceOn(family, backend, prompt, tokens, narrowed.Widths.Prepend(plain.Widths[0]).Select(rows => rows.ToArray()).ToArray());
        Assert.True(most <= tolerance, $"{what}: relL2 {most:E2} from the prompt with room, over {tolerance:E2}");
    }

    /// <summary>Memory that never comes again after some wavefronts: the prompt narrows to the least chunk, gives up idle memory once and
    /// then the step ends without memory. It says which request may run again: the reply in the same step, whose row did not run,
    /// and the prompt only where nothing of it ran, or where the model keeps no recurrent states (Qwen4's delta nets have moved on by
    /// then). Both then give the logits of a run with room, and so does the next request in the slot of the one that ended.</summary>
    [Theory]
    [InlineData("qwen4", 0)]
    [InlineData("qwen4", 1)]
    [InlineData("qwen4", 3)]
    [InlineData("qwen3vl", 1)]
    public void AWavefrontThatNeverFindsMemoryEndsItsPromptAlone(string family, int wavefront)
    {
        int[] prompt = Tokens(75, 3), started = Tokens(9, 4);
        bool ends = family == "qwen4" && wavefront > 0;
        List<float[]> Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, BackendType.Cpu, 2);
            model.ExpertChunkCostForTests = (6, 24);
            model.LeastNarrowedChunkForTests = 6;
            model.PipelinedPromptForTests = true;
            var all = new List<float[]>();
            void Step(string[] ids, int[][] rows, int[] starts)
            {
                var logits = new float[ids.Length][];
                Assert.True(model.TryForwardUnified(ids, rows, starts, logits));
                all.AddRange(logits.Select(l => (float[])l.Clone()));
            }
            model.EnsureSequenceSlot("reply", 96);
            Step(new[] { "reply" }, new[] { started }, new[] { 0 });
            model.EnsureSequenceSlot("a", 96);
            if (shortage)
            {
                int seen = 0;
                model.WavefrontAllocationFailureForTests = (_, _) => seen++ >= wavefront;
                var error = Assert.Throws<DeviceMemoryExhaustedException>(
                    () => model.TryForwardUnified(new[] { "reply", "a" }, new[] { new[] { 9 }, prompt }, new[] { started.Length, 0 }, new float[2][]));
                Assert.Equal((0, ends ? -1 : 0), (error.RowsRun!.GetValueOrDefault("reply"), error.RowsRun!.GetValueOrDefault("a")));
                model.WavefrontAllocationFailureForTests = null;
                if (ends)
                {
                    // Its request ends; the next one takes the slot from the pool.
                    model.OnSequenceReleased("a");
                    model.EnsureSequenceSlot("a", 96);
                }
            }
            Step(new[] { "reply", "a" }, new[] { new[] { 9 }, prompt }, new[] { started.Length, 0 });
            Step(new[] { "reply", "a" }, new[] { new[] { 17 }, new[] { 30 } }, new[] { started.Length + 1, prompt.Length });
            return all;
        }
        AssertBits(Serve(shortage: false), Serve(shortage: true), $"{family}, no memory from wavefront {wavefront} on");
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

    /// <summary>
    /// A later stage that finds no memory even with everything idle given back, and then there is memory again: the step ends, for
    /// good where the stages before it have moved recurrent states on (Qwen4): repeated from its first stage, as every caller does
    /// with a step without memory, it gave logits up to 5.9e-2 away and no message. Its requests say so (-1 rows ran), and the next
    /// ones in their slots give the logits of a run with room. A model without such states repeats it, to the same bits.
    /// </summary>
    [Theory]
    [InlineData("qwen4", 2, "prompt")]
    [InlineData("qwen4", 3, "prompt")]
    [InlineData("qwen4", 2, "decode")]
    [InlineData("qwen4", 3, "decode")]
    [InlineData("qwen4", 2, "several")]
    [InlineData("qwen4", 3, "several")]
    [InlineData("qwen4-tp2", 2, "prompt")]
    [InlineData("qwen4-tp2", 2, "decode")]
    [InlineData("qwen4-tp2", 2, "several")]
    [InlineData("qwen3vl", 2, "prompt")]
    [InlineData("qwen3vl", 2, "decode")]
    [InlineData("qwen3vl", 2, "several")]
    public void AStepIsNotRepeatedOnStatesAnEarlierStageMovedOn(string family, int stages, string kind)
    {
        int[][] prompts = { Tokens(40, 5), Tokens(12, 6), Tokens(9, 7) };
        string[] ids = { "a", "b", "c" };
        // A stage of one device is tried three times; a tensor-parallel group's (--tp 2 --layer-split 2) once.
        int tries = family == "qwen4-tp2" ? 1 : 3;
        (List<float[]> Rows, bool Ended) Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, BackendType.Cpu, stages);
            var all = new List<float[]>();
            bool ended = false;
            // The step's requests, their rows and where they start; "a"'s prompt, its first token, or its prompt beside two replies.
            int[] of = kind == "several" ? new[] { 1, 0, 2 } : new[] { 0 };
            int[][] rows = kind == "several" ? new[] { new[] { 9 }, prompts[0], new[] { 17 } } : kind == "decode" ? new[] { new[] { 9 } } : new[] { prompts[0] };
            int[] starts = kind == "several" ? new[] { prompts[1].Length, 0, prompts[2].Length } : new[] { kind == "decode" ? prompts[0].Length : 0 };
            string[] names = of.Select(i => ids[i]).ToArray();
            var logits = new float[names.Length][];
            void Prepare()
            {
                foreach (int i in of) model.EnsureSequenceSlot(ids[i], 96);
                if (kind != "prompt")
                    foreach (int i in of)
                        if (kind == "decode" || i != 0) Assert.True(model.TryForwardUnified(new[] { ids[i] }, new[] { prompts[i] }, new[] { 0 }, new float[1][]));
            }
            Prepare();
            if (shortage)
            {
                int graphs = 0;
                model.GraphAllocationFailureForTests = (_, _) => ++graphs > stages - 1 && graphs <= stages - 1 + tries;   // (the last stage's)
                try { Assert.True(model.TryForwardUnified(names, rows, starts, logits)); }
                catch (DeviceMemoryExhaustedException ex)
                {
                    ended = true;
                    Assert.All(names, id => Assert.Equal(-1, ex.RowsRun!.GetValueOrDefault(id)));
                }
                Assert.True(graphs >= stages - 1 + tries, $"{graphs} graphs: the stage was not refused {tries} times");
                model.GraphAllocationFailureForTests = null;
                if (ended)
                {
                    foreach (string id in names) model.OnSequenceReleased(id);
                    Prepare();
                }
            }
            if (!shortage || ended) Assert.True(model.TryForwardUnified(names, rows, starts, logits));
            all.AddRange(logits.Select(l => (float[])l.Clone()));
            for (int step = 0; step < 2; step++)
            {
                Assert.True(model.TryForwardUnified(names, names.Select(_ => new[] { 30 + step }).ToArray(),
                    starts.Select((at, i) => at + rows[i].Length + step).ToArray(), logits));
                all.AddRange(logits.Select(l => (float[])l.Clone()));
            }
            return (all, ended);
        }
        var roomy = Serve(shortage: false);
        var narrow = Serve(shortage: true);
        Assert.Equal(family != "qwen3vl", narrow.Ended);
        AssertBits(roomy.Rows, narrow.Rows, $"{family} over {stages} stages, {kind}: the last stage short {tries} times");
    }

    /// <summary>Every family with recurrent states that runs over stages, and how often the last stage of its verify finds no memory:
    /// once, twice, as often as the stage is tried (a tensor-parallel group's once), or in the verify's second run too.</summary>
    public static TheoryData<string, int, string> VerifiesWithoutMemory()
    {
        var cases = new TheoryData<string, int, string>();
        foreach (string family in new[] { "qwen4", "qwen35", "nemotron", "lfm3", "glm53flash", "raon" })
            foreach (string refused in new[] { "a try", "two tries", "a run", "for good" }) cases.Add(family, 2, refused);
        foreach (string refused in new[] { "a try", "two tries", "a run", "for good" }) cases.Add("qwen4", 3, refused);
        foreach (string refused in new[] { "a run", "for good" }) cases.Add("qwen4-tp2", 2, refused);
        return cases;
    }

    /// <summary>
    /// A draft window's verify whose last stage finds no memory. Its rows read the recurrent states and leave them as they are: what the
    /// commit takes the kept rows' states from lies in buffers of the window's own. So the stage runs again beside those of the stages
    /// before it (freed for its room, they were missing at the commit, which skipped those stages: other logits and no message), the
    /// verify runs again from its first stage, or it is declined and its requests decode plainly (they had ended with the memory's
    /// error). Every logit is that of a run with room.
    /// </summary>
    [Theory]
    [MemberData(nameof(VerifiesWithoutMemory))]
    public void AVerifyWithoutMemoryLeavesTheStatesItsWindowReads(string family, int stages, string refused)
    {
        string[] ids = { "a", "b" };
        int tries = family == "qwen4-tp2" ? 1 : 3, refusals = refused switch { "a try" => 1, "two tries" => 2, "a run" => tries, _ => 2 * tries };
        List<float[]> Serve(bool shortage)
        {
            using StandardDecoderModel model = Open(family, BackendType.Cpu, stages);
            var verifier = (IBatchedSpeculativeTarget)model;
            int[][] prompts = { Known(Tokens(20, 5)), Known(Tokens(13, 6)) };
            int[] Known(int[] tokens) => Array.ConvertAll(tokens, t => t % model.Config.VocabSize);
            var all = new List<float[]>();
            int[] at = new int[ids.Length];
            void Step(params int[][] rows)
            {
                var logits = new float[ids.Length][];
                Assert.True(model.TryForwardUnified(ids, rows, (int[])at.Clone(), logits));
                all.AddRange(logits.Select(l => (float[])l.Clone()));
                for (int i = 0; i < at.Length; i++) at[i] += rows[i].Length;
            }
            bool Verify(int window, params int[] kept)
            {
                var logits = new float[2 * window * model.Config.VocabSize];
                if (!verifier.TryBatchedSpecVerifyLogits(ids, (int[])at.Clone(), window, Enumerable.Range(60, 2 * window).ToArray(), logits, null!)) return false;
                all.Add(logits);
                verifier.CommitBatchedSpecVerify(ids, (int[])at.Clone(), kept);
                for (int i = 0; i < at.Length; i++) at[i] += kept[i];
                return true;
            }
            foreach (string id in ids) model.EnsureSequenceSlot(id, 96);
            Step(prompts);
            // (The slots of a running speculation hold their last window's buffers. The next one is wider: a window of the same rows runs in
            // the graphs of this one, which have their memory.)
            Assert.True(Verify(3, 1, 3));
            if (shortage || refused != "for good")
            {
                int graphs = 0, short_ = 0;
                if (shortage)
                    model.GraphAllocationFailureForTests = (_, snapshots) => snapshots && graphs++ % (stages - 1 + tries) >= stages - 1
                        && short_ < refusals && ++short_ > 0;
                Assert.Equal(refused != "for good", Verify(4, 2, 3));
                Assert.Equal(shortage ? refusals : 0, short_);
                model.GraphAllocationFailureForTests = null;
            }
            for (int step = 0; step < 3; step++) Step(new[] { 9 + step }, new[] { 30 + step });
            return all;
        }
        AssertBits(Serve(shortage: false), Serve(shortage: true), $"{family} over {stages} stages, its verify's last stage refused {refused}");
    }

    /// <summary>
    /// A verify of one row keeps no window: its stages move the requests' states on as a decode step's do. One whose later stage never
    /// finds memory ends its request with the memory's error; decoded plainly, it would continue from the wrong states.
    /// </summary>
    [Fact]
    public void AVerifyOfOneRowIsNotRepeatedOnStatesAnEarlierStageMovedOn()
    {
        using StandardDecoderModel model = Open("qwen4", BackendType.Cpu, 2);
        int[] prompt = Tokens(20, 5);
        model.EnsureSequenceSlot("a", 96);
        Assert.True(model.TryForwardUnified(new[] { "a" }, new[] { prompt }, new[] { 0 }, new float[1][]));
        int graphs = 0;
        model.GraphAllocationFailureForTests = (_, _) => ++graphs > 1;
        Assert.Throws<DeviceMemoryExhaustedException>(() => ((IBatchedSpeculativeTarget)model).TryBatchedSpecVerify(
            new[] { "a" }, new[] { prompt.Length }, 1, new[] { 60 }, new int[1], features: null!));
        Assert.Equal(4, graphs);   // the first stage once, the second three times
    }

    /// <summary>Where a stage's device is short of memory a prompt goes pipelined even where one step is the faster way: only a wavefront
    /// goes on narrower without repeating rows. A prompt of the narrowest step's rows or fewer stays one step.</summary>
    [Fact]
    public void APromptPipelinesWhereTheRoomIsShort()
    {
        using StandardDecoderModel model = Open("qwen4", BackendType.Cpu, 2);
        model.ExpertChunkCostForTests = (Fixed, Widest);
        long free = 64L << 30;
        model.GraphCacheDeviceMemoryForTests = () => (free, 128L << 30);
        model.PromptBytesPerRowForTests = 1L << 20;
        Assert.Equal(1000, model.PipelinedChunkRowsForTests(1000, 1000));
        Assert.Equal(1500, model.PipelinedChunkRowsForTests(3000, 3000));
        free = 2L << 30;   // (room for fewer than 2,000 rows)
        Assert.InRange(model.PipelinedChunkRowsForTests(1000, 1000), 129, 500);
        free = 0;
        Assert.InRange(model.PipelinedChunkRowsForTests(1000, 1000), 129, 256);
        Assert.InRange(model.PipelinedChunkRowsForTests(3000, 3000), 129, 256);
        Assert.Equal(200, model.PipelinedChunkRowsForTests(200, 200));
    }

    // ---------------------------------------------------------------- two ggml_cuda GPUs, the rule by itself

    /// <summary>The same on two ggml_cuda GPUs, whose rows between the stages lie on the second device: a shortage at the first
    /// wavefront, with a chunk between the stages, and at the last; the chunks as wide as before (the bits of the prompt with room)
    /// or narrower (within what the same steps change on one of the GPUs: <see cref="CutToleranceOn"/>).</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData(0, 1, 1500)]
    [InlineData(1, 1, 1500)]
    [InlineData(2, 1, 1500)]
    [InlineData(0, 1, 256)]
    [InlineData(1, 1, 256)]
    [InlineData(2, 1, 256)]
    [InlineData(1, 3, 256)]
    public void AWavefrontWithoutMemoryGoesOnNarrowerOnTwoGgmlCudaGpus(int wavefront, int tries, int least)
        => AssertShortage("qwen4", 2, BackendType.GgmlCuda, Tokens(3001, 23), wavefront, tries, (Fixed, Widest), least);

    /// <summary>On two ggml_cuda GPUs a mixture of 64 experts, four a row, follows the rule without being told: a prompt of 3,000
    /// tokens in two chunks, with the bits of the two one after another on the two GPUs and on one.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData(11)]
    [InlineData(23)]
    public void ALonePromptIsItsChunksOneAfterAnotherOnTwoGgmlCudaGpus(int seed)
        => AssertLonePrompt("qwen4", 2, BackendType.GgmlCuda, Tokens(3001, seed), null, tolerance: null);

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
