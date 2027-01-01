// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A copy of a request's own text verified up to 64 rows at a time (<see cref="IBatchedSpeculativeTarget.BatchedCopyWindow"/>), where a
/// drafter's window ends at 16: a wide verify's rows are the rows decoded one at a time, a rejected tail leaves no trace (also
/// round a sliding-window ring), the engine's replies are plain decoding's, and the blocks and the prices of such windows are there.
/// </summary>
public sealed class WideCopyWindowTests(ITestOutputHelper output) : IDisposable
{
    private const string Muse = "muse-glimmer", Gemma = "gemma4", GemmaFloat = "gemma4-float", GemmaMoeFloat = "gemma4-moe-float";

    private readonly string _dir = Directory.CreateTempSubdirectory("ts-wide-copies-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;
    private readonly Dictionary<string, (string Target, string Draft)> _files = new();

    public void Dispose()
    {
        StandardDecoderModel.RingGeometryForTests.Value = null;
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private (string Target, string Draft) Files(string family)
    {
        if (_files.TryGetValue(family, out var files)) return files;
        string dir = Path.Combine(_dir, family);
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "target.gguf");
        return _files[family] = family switch
        {
            Muse => MuseGlimmerRuntimeSpeculationTests.WriteFiles(dir),
            Gemma => (new Gemma4DenseSyntheticModelBuilder { Window = 24 }.Write(path), new Gemma4AssistantSyntheticModelBuilder().Write(Path.Combine(dir, "assistant.gguf"))),
            GemmaFloat => (new Gemma4DenseSyntheticModelBuilder { Window = 24, FloatWeights = true }.Write(path), null),
            GemmaMoeFloat => (new Gemma4MoeSyntheticModelBuilder { FloatWeights = true }.Write(path), null),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
    }

    private StandardDecoderModel Create(string family, BackendType backend, bool drafter)
    {
        var (target, draft) = Files(family);
        if (family == Muse)
            return (StandardDecoderModel)MuseGlimmerArchitecture.CreateRuntimeModel(target, backend, 1, null, 1, drafter ? draft : null);
        var model = new Gemma4RuntimeModel(target, backend, 1, null, 1);
        if (drafter) model.LoadMtpDraftWeights(draft);
        return model;
    }

    private static BackendType BackendOf(string executor) => executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Cpu;

    private static int[] Text(int count, int salt = 0) => Enumerable.Range(0, count).Select(i => 5 + (i * 37 + i / 5 + salt * 11) % 230).ToArray();

    /// <summary>
    /// Rings of 64 rows a step (a Muse-Glimmer ring of 80 cells, a Gemma 4 one of 96), which the text passes: windows of 17 to 64 rows,
    /// each keeping some of them. Every kept row's logits are those of the row decoded alone, whatever the windows before it rejected.
    /// (The Gemma files have float weights. A product with quantized ones rounds each activation to 8 bits, and that takes a row alone
    /// and the same row among others 7e-2 apart on ggml_cuda, in windows of 16 rows and fewer too, as far as a lost cache row does.)
    /// </summary>
    [Theory]
    [InlineData("managed", Muse)]
    [InlineData("managed", GemmaFloat)]
    [InlineData("managed", GemmaMoeFloat)]
    [InlineData("ggml", Muse)]
    [InlineData("ggml", GemmaFloat)]
    [InlineData("ggml", GemmaMoeFloat)]
    public void AWideWindowsRowsAreTheRowsDecodedOneAtATime(string executor, string family)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        StandardDecoderModel.RingGeometryForTests.Value = (64, 16);
        BackendType backend = BackendOf(executor);
        using StandardDecoderModel one = Create(family, backend, drafter: false), wide = Create(family, backend, drafter: false);
        // (The managed CPU's products round otherwise from nine rows on.)
        one.FloatProductsForTests = wide.FloatProductsForTests = backend == BackendType.Cpu;
        IBatchedSpeculativeTarget single = one, windows = wide;
        Assert.Equal(64, windows.BatchedCopyWindow(1));
        Assert.Equal(16, windows.BatchedSpecWindow(1));
        Assert.Equal(windows.BatchedSpecWindow(2), windows.BatchedCopyWindow(2));
        int vocab = wide.Config.VocabSize;
        int[] prompt = Text(70);
        foreach (StandardDecoderModel model in new[] { one, wide })
        {
            Assert.Equal(0, model.EnsureSequenceSlot("a", 512));
            Assert.True(model.TryForwardUnified(["a"], [prompt], [0], new float[1][]));
        }
        int at = prompt.Length;
        var apart = new List<double>();
        foreach (var (window, kept) in new[] { (64, 5), (48, 48), (17, 1), (64, 64), (32, 20), (64, 2), (16, 16), (64, 33) })
        {
            int[] rows = Text(window, salt: at);
            var logits = new float[window * vocab];
            Assert.True(windows.TryBatchedSpecVerifyLogits(["a"], [at], window, rows, logits, null), $"{window} rows at {at}");
            windows.CommitBatchedSpecVerify(["a"], [at], [kept]);
            for (int r = 0; r < kept; r++)
            {
                var row = new float[vocab];
                Assert.True(single.TryBatchedSpecVerifyLogits(["a"], [at + r], 1, [rows[r]], row, null));
                single.CommitBatchedSpecVerify(["a"], [at + r], [1]);
                apart.Add(Difference(row, logits.AsSpan(r * vocab, vocab)));
            }
            at += kept;
            Assert.Equal(at, wide.SlotLengthForTests("a"));
        }
        // A mixture's router stands at a near-tie in four rows of this text and may pick another expert there (1.8e-2 to 2.9e-2). Which of
        // them turn is a matter of the last bits: two on ggml_cuda, three on ggml_metal, three or four on ggml_vulkan. A row lost from a
        // ring moves all that attend to it.
        int[] nearTies = family == GemmaMoeFloat ? [47, 93, 106, 164] : [];
        double others = apart.Where((_, row) => !nearTies.Contains(row)).Max();
        string measured = $"{family} on {backend}: rows of wide windows within {others:E2} of the rows alone (at most {apart.Max():E2}), {at} tokens";
        output.WriteLine(measured);
        Assert.True(others <= (backend == BackendType.Cpu ? 1e-4 : 1e-2) && apart.Max() <= 5e-2, measured);
        Assert.Throws<ArgumentException>(() => RequireServed(windows, at, 65));
    }

    /// <summary>
    /// A verify writes its whole window into a DFlash drafter's ring, the rows it then rejects too. The ring holds the kept rows as one
    /// that took them four at a time does, and counts none as context whose cell a rejected row took. A window longer than the ring
    /// goes there from its features, the kept rows alone.
    /// </summary>
    [Theory]
    [InlineData("managed", 80, 96)]
    [InlineData("managed", 16, 32)]
    [InlineData("ggml", 80, 96)]
    [InlineData("ggml", 16, 32)]
    public void AWideWindowLeavesItsKeptRowsInTheDraftersRing(string executor, int slidingWindow, int ring)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        StandardDecoderModel.RingGeometryForTests.Value = (64, 16);
        BackendType backend = BackendOf(executor);
        const int block = 4, layers = 2;
        string target = Files(Muse).Target, draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, $"dflash-{slidingWindow}.gguf"),
            blockSize: block, hidden: MuseGlimmerSyntheticModelBuilder.Hidden, layers: layers, slidingWindow: slidingWindow);
        StandardDecoderModel Load() => (StandardDecoderModel)MuseGlimmerArchitecture.CreateRuntimeModel(target, backend, 1, null, 1, draft);
        using StandardDecoderModel few = Load(), wide = Load();
        few.FloatProductsForTests = wide.FloatProductsForTests = backend == BackendType.Cpu;
        Assert.Equal(ring, wide.DFlashRingRowsForTests);
        Assert.True(wide.BatchedSpecVerifyKeepsDrafter);
        int[] prompt = Text(70);
        foreach (StandardDecoderModel model in new[] { few, wide })
        {
            Assert.Equal(0, model.EnsureSequenceSlot("a", 512));
            Assert.True(model.TryForwardUnified(["a"], [prompt], [0], new float[1][]));
        }
        void Advance(StandardDecoderModel model, int start, int[] rows, int kept)
        {
            Assert.True(model.TryBatchedSpecVerifyLogits(["a"], [start], rows.Length, rows, new float[rows.Length * model.Config.VocabSize], null));
            model.CommitBatchedSpecVerify(["a"], [start], [kept]);
        }
        int at = prompt.Length, from = at, follows = 0;
        double worst = 0;
        foreach (var (window, kept) in new[] { (64, 64), (64, 40), (64, 5), (32, 1), (48, 48), (48, 3), (16, 2), (64, 33) })
        {
            int[] rows = Text(window, salt: at);
            Advance(wide, at, rows, kept);
            for (int r = 0; r < kept; r += block) Advance(few, at + r, rows[r..Math.Min(r + block, kept)], Math.Min(block, kept - r));
            if (window <= ring) follows++;
            if (window <= ring && window > kept + block) from = Math.Max(from, at + window - ring);
            at += kept;
            from = Math.Max(from, at - ring);
            Assert.Equal((from, at), wide.DFlashRingRunForTests("a"));
            for (int layer = 0; layer < layers; layer++)
            {
                var (k, v) = wide.DFlashRingContextForTests("a", layer, out int first);
                var (fewK, fewV) = few.DFlashRingContextForTests("a", layer, out int fewFirst);
                Assert.Equal((from, Math.Max(prompt.Length, at - ring)), (first, fewFirst));
                int a = k.Length / (at - from), skipped = (first - fewFirst) * a;
                worst = Math.Max(worst, Math.Max(Difference(fewK.AsSpan(skipped), k), Difference(fewV.AsSpan(skipped), v)));
            }
        }
        output.WriteLine($"{backend}, a ring of {ring}: its rows within {worst:E2}, {follows} windows followed");
        Assert.Equal(follows, wide.VerifyFollows);
        Assert.True(worst <= (backend == BackendType.Cpu ? 1e-4 : 3e-2), $"{backend}: {worst:E2}");
    }

    private static double Difference(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, size = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            difference += Math.Pow(expected[i] - actual[i], 2);
            size += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(difference / Math.Max(size, 1e-30));
    }

    // (A window past the widest is declined, not run.)
    private static void RequireServed(IBatchedSpeculativeTarget model, int at, int window)
    {
        if (!model.TryBatchedSpecVerify(["a"], [at], window, Text(window), new int[window], null)) throw new ArgumentException("declined");
    }

    /// <summary>
    /// Through the engine, with a table whose rows are nearly free: a lone request copies in windows past 16 rows, up to what a ring's
    /// step takes; several requests together keep to the drafters' windows. The replies are plain decoding's. Gemma 4's small model
    /// goes round in loops, whose copies it accepts. Muse Glimmer's, with a block drafter, copies its prompt and refuses most of a
    /// wide window; the block drafter goes on from there.
    /// </summary>
    [Theory]
    [InlineData("managed", Muse, 64)]
    [InlineData("managed", Muse, 32)]
    [InlineData("managed", Gemma, 64)]
    [InlineData("ggml", Muse, 64)]
    [InlineData("ggml", Muse, 32)]
    [InlineData("ggml", Gemma, 64)]
    public async Task ALoneRequestsCopiesTakeWideWindowsAndItsReplyIsPlainDecodings(string executor, string family, int stepRows)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        StandardDecoderModel.RingGeometryForTests.Value = (stepRows, 16);
        BackendType backend = BackendOf(executor);
        var records = new List<BatchedVerifyRecord>();
        int[][] prompts = [MuseGlimmerRuntimeSpeculationTests.LongPrompt, Text(33, 1), Text(41, 2)];
        if (family == Muse)
        {
            using StandardDecoderModel model = Create(family, backend, drafter: false);
            model.FloatProductsForTests = backend == BackendType.Cpu;
            prompts = [.. Enumerable.Range(0, 3).Select(salt => PromptThatGoesOnWithACopy(model, salt))];
        }
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() =>
            {
                StandardDecoderModel model = Create(family, backend, drafter: true);
                model.SpecCostTableForTests = CheapRows();
                model.FloatProductsForTests = backend == BackendType.Cpu;
                return model;
            }, new SpeculationOptions { Enabled = true }, $"wide copies, {family} on {backend}, {stepRows} rows a step", maxNew: 200,
            prompts: prompts, nearTie: backend == BackendType.Cpu ? 0 : 5e-2, governed: true, verifyObserver: records.Add, throughLengthLimit: true);
        int widest = records.Where(r => r.Ids.Length == 1).Max(r => r.Window);
        output.WriteLine($"{family} on {backend}: windows {string.Join(' ', records.Where(r => r.Ids.Length == 1).Select(r => $"{r.Kept[0]}/{r.Window}"))}");
        if (family == Muse) Assert.InRange(widest, 32, stepRows);
        else Assert.Contains(records, r => r.Window == stepRows && r.Kept[0] > 16);
        Assert.True(widest <= stepRows, $"{widest} rows of {stepRows}");
        Assert.All(records.Where(r => r.Window > 16), r => Assert.True(r.Ids.Length == 1 && r.Window % 16 == 0, $"{r.Ids.Length} x {r.Window}"));
    }

    /// <summary>A prompt in which the same two tokens stand before 32 different ones, and which ends with the two: one to which the model
    /// adds one of the 32, so that the reply's first token is the third of a copy.</summary>
    private static int[] PromptThatGoesOnWithACopy(StandardDecoderModel model, int salt)
    {
        for (int attempt = 0; attempt < 200; attempt++)
        {
            int first = 5 + (attempt * 3 + salt) % 230, second = 5 + (attempt * 7 + salt * 5 + 90) % 230;
            int[] third = [.. Enumerable.Range(0, 32).Select(i => 5 + (i * 37 + attempt) % 230)];
            int[] prompt = [.. third.SelectMany(token => new[] { first, second, token }), first, second];
            model.ResetKVCache();
            float[] logits = model.Forward(prompt);
            if (third.Contains(Array.IndexOf(logits, logits.Max()))) return prompt;
        }
        throw new InvalidOperationException($"no such prompt with {salt}");
    }

    /// <summary>A verify step of 10 ms and 20 us more a row; a draft pass of half a millisecond.</summary>
    private static SpeculationCostTable CheapRows()
    {
        var table = new SpeculationCostTable { Identity = "test", PlainMicros = 10_000 };
        for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++) table.StepMicros[rows] = 10_000 + 20 * (rows - 1);
        table.DraftMicros[1] = 500;
        return table;
    }

    /// <summary>A stack with a recurrence keeps to the drafters' window (its commit needs the state after every row), as does a model asked to.</summary>
    [Fact]
    public void AStackWithARecurrenceKeepsToTheDraftersWindow()
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4.gguf"), indexerTopK: 8);
        using (var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu))
            Assert.Equal(16, ((IBatchedSpeculativeTarget)model).BatchedCopyWindow(1));
        using StandardDecoderModel muse = Create(Muse, BackendType.Cpu, drafter: false);
        Assert.Equal(64, ((IBatchedSpeculativeTarget)muse).BatchedCopyWindow(1));
        muse.WideCopiesDisabledForTests = true;
        Assert.Equal(16, ((IBatchedSpeculativeTarget)muse).BatchedCopyWindow(1));
        // (So does an executor that does not say that it computes a wider step's rows as a decode step's.)
        Assert.Equal(16, new TensorSharp.Graph.GraphCapabilities().VerifyWindowRows);
    }

    /// <summary>The direct CUDA executor takes a step of more rows than a drafter's window for a prompt chunk: NVFP4 products then quantize
    /// the activations to four bits, and the attention runs on the prompt's kernels.</summary>
    [CudaFact]
    public void TheDirectCudaExecutorKeepsToTheDraftersWindow()
    {
        using StandardDecoderModel model = Create(Muse, BackendType.Cuda, drafter: false);
        Assert.Equal(16, ((IBatchedSpeculativeTarget)model).BatchedCopyWindow(1));
    }

    /// <summary>So does MLX, whose executor does not say that it computes more rows as a decode step's.</summary>
    [MlxFact]
    public void TheMlxExecutorKeepsToTheDraftersWindow()
    {
        using StandardDecoderModel model = Create(Muse, BackendType.Mlx, drafter: false);
        Assert.Equal(16, ((IBatchedSpeculativeTarget)model).BatchedCopyWindow(1));
    }

    /// <summary>A window is one step: no wider than the step a sliding window's ring has room for.</summary>
    [Fact]
    public void AWindowIsNoWiderThanARingsStep()
    {
        StandardDecoderModel.RingGeometryForTests.Value = (32, 16);
        using StandardDecoderModel model = Create(Muse, BackendType.Cpu, drafter: false);
        Assert.Equal(32, ((IBatchedSpeculativeTarget)model).BatchedCopyWindow(1));
    }

    /// <summary>
    /// Two requests at once keep to the drafters' windows: a wider one of theirs would be refused, and the step decode plainly. (Gemma 4's
    /// small model goes round in loops, so both copy from soon on; the blocks here have room for wide windows.)
    /// </summary>
    [Fact]
    public async Task TwoRequestsKeepToTheDraftersWindow()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        StandardDecoderModel.RingGeometryForTests.Value = (64, 16);
        using StandardDecoderModel model = Create(Gemma, BackendType.Cpu, drafter: true);
        model.SpecCostTableForTests = CheapRows();
        var together = new List<int>();
        int steps = 0;
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 16, BlockSize = 256,
            EnablePrefixCaching = false, Speculation = new SpeculationOptions { Enabled = true },
        }, NullLogger.Instance);
        engine.SpecVerifyObserverForTests = record => { if (record.Ids.Length == 2) together.Add(record.Window); };
        engine.ScheduledForTests = step => { if (step.ScheduledWork.Count(work => !work.IsPrefill) == 2) steps++; };
        SamplingConfig sampling = SamplingConfig.Greedy;
        sampling.IgnoreEos = true;
        sampling.StopRepetition = false;
        InferenceRequestHandle[] requests = [.. new[] { "a", "b" }.Select(id => engine.SubmitRequest(new SequenceState(id, MuseGlimmerRuntimeSpeculationTests.LongPrompt, 200, 256, sampling)))];
        await Task.WhenAll(requests.Select(async request => { await foreach (int _ in request.Tokens.ReadAllAsync()) { } }));
        output.WriteLine($"{steps} steps of two, {together.Count} of them verified: {string.Join(' ', together)}");
        Assert.True(together.Count(window => window == 16) >= 5 && together.Max() == 16, string.Join(' ', together));
        Assert.True(steps - together.Count <= steps / 4, $"{together.Count} of {steps} steps verified");
    }

    /// <summary>The token that a verify begins with is the reply's whatever becomes of the drafts after it: it is streamed before the verify,
    /// and every token once.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task WhatAVerifyBeginsWithIsStreamedBeforeIt(int requests)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using StandardDecoderModel model = Create(Gemma, BackendType.Cpu, drafter: true);
        model.SpecCostTableForTests = CheapRows();
        int[] prompt = MuseGlimmerRuntimeSpeculationTests.LongPrompt;
        SamplingConfig sampling = SamplingConfig.Greedy;
        sampling.IgnoreEos = true;
        sampling.StopRepetition = false;
        async Task<List<int>[]> Replies(bool ahead, Action<BatchedVerifyRecord, IReadOnlyDictionary<string, InferenceRequestHandle>> verified)
        {
            using var engine = new InferenceEngine(model, new SchedulerConfig
            {
                MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 256, NumBlocks = 16, BlockSize = 256,
                EnablePrefixCaching = false, Speculation = new SpeculationOptions { Enabled = true },
            }, NullLogger.Instance) { StreamAheadForTests = ahead };
            var handles = new System.Collections.Concurrent.ConcurrentDictionary<string, InferenceRequestHandle>();
            engine.SubmissionPublishedForTests = handle => handles[handle.Sequence.RequestId] = handle;
            engine.SpecVerifyObserverForTests = record => verified(record, handles);
            var submitted = Enumerable.Range(0, requests).Select(i => engine.SubmitRequest(new SequenceState($"r{i}", prompt, 96, 256, sampling))).ToList();
            return await Task.WhenAll(submitted.Select(async handle =>
            {
                var tokens = new List<int>();
                await foreach (int token in handle.Tokens.ReadAllAsync()) tokens.Add(token);
                await handle.Completion.WaitAsync(TimeSpan.FromMinutes(3));
                Assert.Equal(handle.Sequence.OutputTokens, tokens);
                return tokens;
            })).WaitAsync(TimeSpan.FromMinutes(3));
        }

        int before = 0, drafted = 0;
        List<int>[] replies = await Replies(ahead: true, (record, handles) =>
        {
            if (record.Window > 1) drafted++;
            for (int i = 0; i < record.Ids.Length; i++)
                if (handles[record.Ids[i]].PublishedTokens == record.Positions[i] - prompt.Length + 1) before++;
                else throw new InvalidOperationException($"{record.Ids[i]}: {handles[record.Ids[i]].PublishedTokens} tokens streamed at position {record.Positions[i]}");
        });
        Assert.True(before > 0 && drafted > 0, $"{before} tokens before a verify, {drafted} verifies with drafts");
        Assert.All(replies, reply => Assert.Equal(96, reply.Count));
        Assert.Equal(await Replies(ahead: false, (_, _) => { }), replies);
    }

    /// <summary>A copy's window ends with the reply at the latest, so a slot that holds the reply and a drafter's padded window has room
    /// for every one: wide windows make no slot larger.</summary>
    [Fact]
    public async Task ASlotIsNoLargerForWideWindows()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using StandardDecoderModel model = Create(Gemma, BackendType.Cpu, drafter: true);
        model.SpecCostTableForTests = CheapRows();
        var cells = new List<int?>();
        var windows = new List<int>();
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 256, NumBlocks = 16, BlockSize = 256,
            EnablePrefixCaching = false, Speculation = new SpeculationOptions { Enabled = true },
        }, NullLogger.Instance);
        engine.ScheduledForTests = step => { if (step.ScheduledWork.Any(work => !work.IsPrefill)) cells.Add(model.SlotCapacityForTests("a")); };
        engine.SpecVerifyObserverForTests = record => windows.Add(record.Window);
        SamplingConfig sampling = SamplingConfig.Greedy;
        sampling.IgnoreEos = true;
        sampling.StopRepetition = false;
        // (Slots come in steps of 256 cells: the prompt, the reply and a drafter's window fit into the first two, with a copy's they do not.)
        int[] prompt = MuseGlimmerRuntimeSpeculationTests.LongPrompt;
        InferenceRequestHandle request = engine.SubmitRequest(new SequenceState("a", prompt, 512 - 16 - prompt.Length, 256, sampling));
        await foreach (int _ in request.Tokens.ReadAllAsync()) { }
        await request.Completion.WaitAsync(TimeSpan.FromMinutes(3));
        Assert.Equal(64, windows.Max());
        Assert.All(cells, held => Assert.Equal(512, held));
    }

    /// <summary>A client's stop string is searched for once a step is done, and the tokens the step kept past it stay in the conversation: the
    /// copies of such a request keep to the drafters' window.</summary>
    [Theory]
    [InlineData(false, 64)]
    [InlineData(true, 16)]
    public async Task ARequestWithAStopStringKeepsToTheDraftersWindow(bool stops, int widest)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        StandardDecoderModel.RingGeometryForTests.Value = (64, 16);
        using StandardDecoderModel model = Create(Gemma, BackendType.Cpu, drafter: true);
        model.SpecCostTableForTests = CheapRows();
        var windows = new List<int>();
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            // (Blocks of 256 tokens: with small ones the blocks a request takes ahead would hold it to its window all the same.)
            MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 16, BlockSize = 256,
            EnablePrefixCaching = false, Speculation = new SpeculationOptions { Enabled = true },
        }, NullLogger.Instance);
        engine.SpecVerifyObserverForTests = record => windows.Add(record.Window);
        SamplingConfig sampling = SamplingConfig.Greedy;
        sampling.IgnoreEos = true;
        sampling.StopRepetition = false;
        if (stops) sampling.StopSequences = ["never written"];
        InferenceRequestHandle request = engine.SubmitRequest(new SequenceState("a", MuseGlimmerRuntimeSpeculationTests.LongPrompt, 200, 256, sampling));
        await foreach (int _ in request.Tokens.ReadAllAsync()) { }
        await request.Completion.WaitAsync(TimeSpan.FromMinutes(3));
        Assert.Equal(widest, windows.Max());
    }

    /// <summary>The copy of a prefix is made with room for the widest window that its request's first step asks for: a smaller one grew in that
    /// step, all its rows copied a second time.</summary>
    [Fact]
    public void ACopiedPrefixIsNoLargerForWideWindows()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using StandardDecoderModel model = Create(Muse, BackendType.Cpu, drafter: false);
        Assert.Equal(0, model.EnsureSequenceSlot("done", 64));
        Assert.True(model.TryForwardUnified(["done"], [Text(20)], [0], new float[1][]));
        Assert.True(model.RetainSequenceCacheAs("done", "prefix"));
        // (1,000 tokens and a drafter's window fit into 1,024 cells, as the first step asks for: ASlotIsNoLargerForWideWindows.)
        Assert.Equal(64, ((IBatchedSpeculativeTarget)model).BatchedCopyWindow(1));
        Assert.Equal(1024, ((IPrefixCacheModel)model).ResolveCloneReservationTokens("prefix", 20, 1000));
    }

    /// <summary>The load times the wide windows with the others: 32 and 64 rows, the table reading 48 between them.</summary>
    [Fact]
    public void TheCalibrationPricesTheWideWindows()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using StandardDecoderModel model = Create(Muse, TestGates.PinnedGgmlBackend, drafter: true);
        Assert.True(model.LoadOrCalibrateSpeculationCosts(new SpeculationOptions { Enabled = true }, Path.Combine(_dir, "costs")));
        SpeculationCostTable table = model.SpecCostTable;
        Assert.True(table.StepMicros[16] > 0 && table.StepMicros[32] > 0 && table.StepMicros[64] > 0, table.Describe());
        Assert.Equal(0, table.StepMicros[48]);
        Assert.True(table.StepTicks(48) > 0 && !double.IsInfinity(table.StepTicks(48)));
    }

    // ---------------------------------------------------------------- the blocks of a window

    private static SequenceState Running(ContinuousBatchScheduler scheduler, string id, int prompt, int maxNew, int blockSize)
    {
        var seq = new SequenceState(id, Enumerable.Range(1, prompt).ToArray(), maxNew, blockSize, SamplingConfig.Greedy);
        scheduler.Submit(seq);
        return seq;
    }

    private static void Step(ContinuousBatchScheduler scheduler)
    {
        SchedulerOutput plan = scheduler.Schedule();
        foreach (ScheduledSequenceWork work in plan.ScheduledWork)
        {
            work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
            if (work.Sequence.NumComputedTokens >= work.Sequence.PrefillTarget) work.Sequence.AppendOutputToken(7);
        }
    }

    /// <summary>
    /// A decode step's sequence gets the blocks its verify window reaches into while blocks are free: the whole window's, no more than its
    /// reply may still take, none where the pool would keep less than a block for every running sequence, none without a policy.
    /// </summary>
    [Theory]
    [InlineData(64, 64, 200, 64)]   // 16 rows computed: the blocks of 80 rows, five of 16
    [InlineData(64, 64, 9, 0)]      // a reply of 9 tokens: the next block holds them
    [InlineData(64, 5, 64, 0)]      // three more would leave the pool without a block for the running sequence
    [InlineData(0, 64, 200, 0)]     // no policy
    public void ADecodeStepTakesTheBlocksOfItsWindow(int verifyRows, int blocks, int maxNew, int atLeast)
    {
        var cfg = new SchedulerConfig { MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 64, NumBlocks = blocks, BlockSize = 16, EnablePrefixCaching = false };
        var pool = new BlockPool(blocks, cfg.BlockSize, blockByteSize: 64);
        var scheduler = new ContinuousBatchScheduler(cfg, pool);
        if (verifyRows > 0) scheduler.SetVerifyRowsPolicy(_ => verifyRows);
        SequenceState seq = Running(scheduler, "a", 16, maxNew, cfg.BlockSize);
        Step(scheduler);   // the prompt
        Assert.Equal(1, seq.BlockTable.NumBlocks);
        SchedulerOutput plan = scheduler.Schedule();
        Assert.False(Assert.Single(plan.ScheduledWork).IsPrefill);
        Assert.Equal(1, plan.ScheduledWork[0].NumScheduledTokens);
        if (atLeast > 0) Assert.InRange(seq.BlockTable.FreeSlotsInCurrentBlocks, atLeast, atLeast + cfg.BlockSize - 1);
        else Assert.Equal(2, seq.BlockTable.NumBlocks);
    }

    /// <summary>While another request waits, a window takes no blocks ahead of its tokens.</summary>
    [Fact]
    public void ADecodeStepTakesNoBlocksAheadWhileARequestWaits()
    {
        var cfg = new SchedulerConfig { MaxNumBatchedTokens = 256, MaxNumRunningSequences = 1, MaxPrefillChunkSize = 64, NumBlocks = 64, BlockSize = 16, EnablePrefixCaching = false };
        var scheduler = new ContinuousBatchScheduler(cfg, new BlockPool(64, cfg.BlockSize, blockByteSize: 64));
        scheduler.SetVerifyRowsPolicy(_ => 64);
        SequenceState seq = Running(scheduler, "a", 16, 200, cfg.BlockSize);
        Step(scheduler);
        SequenceState waits = Running(scheduler, "b", 16, 200, cfg.BlockSize);
        Assert.Same(seq, Assert.Single(scheduler.Schedule().ScheduledWork).Sequence);
        Assert.Equal(0, waits.BlockTable.NumBlocks);
        Assert.Equal(2, seq.BlockTable.NumBlocks);
    }
}
