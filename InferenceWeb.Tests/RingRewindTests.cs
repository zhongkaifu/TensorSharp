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
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A sliding window's ring holds the rows before the furthest one ever written, not before the conversation's end. A conversation
/// that goes back (an answer drawn again with another ending) leaves the rows it cut off in the cells of older ones, so going back a
/// second time (an earlier message edited) may ask for rows that are gone although each step back alone is short enough: it is then
/// refused, and the prompt runs again. By the length alone it was taken, and the answer read the cut-off rows without a message.
/// The rings here have 32 cells for windows of 8, so 25 rows may be gone back from the furthest one. (Rows are cut at multiples of
/// four, where a chunk's kernels give a row the same bits as another chunk's.)
/// </summary>
public sealed class RingRewindTests : IDisposable
{
    private const int Window = 8, Ring = 32, Spare = Ring - Window + 1;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-ring-rewind-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public RingRewindTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        StandardDecoderModel.RingGeometryForTests.Value = (16, 16);
    }

    public void Dispose()
    {
        StandardDecoderModel.RingGeometryForTests.Value = null;
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    private static readonly string[] Families = { "gemma4", "gpt-oss", "muse-glimmer" };

    private StandardDecoderModel Open(string family, int stages = 1, BackendType backend = BackendType.Cpu)
    {
        string path = Path.Combine(_dir, family + ".gguf");
        bool written = File.Exists(path);
        StandardDecoderModel model = family switch
        {
            "gemma4" => new Gemma4RuntimeModel(written ? path : new Gemma4DenseSyntheticModelBuilder { Window = Window }.Write(path),
                backend, 1, null, stages),
            "gpt-oss" => new GptOssRuntimeModel(written ? path
                    : new GptOssSyntheticModelBuilder { SinkCenter = 2f, SinkSpread = 1f, SlidingWindow = Window }.Write(path),
                backend, 1, null, stages, null),
            "muse-glimmer" => (StandardDecoderModel)MuseGlimmerArchitecture.CreateRuntimeModel(written ? path
                    : new MuseGlimmerSyntheticModelBuilder
                    {
                        BlockCount = 8, SlidingWindow = Window, LogitScale = 0.19612f, Softcap = 20f, HeadScale = 3f, BlockOutputScale = 0.004f,
                    }.Write(path), backend, 1, null, stages),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
        Assert.Equal(Ring, model.RingCellsForTests(0));
        return model;
    }

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(3, 120)).ToArray();
    }

    private static float[] Run(StandardDecoderModel model, string id, int[] tokens, int start)
    {
        var logits = new float[1][];
        if (start == 0) model.EnsureSequenceSlot(id, 256);
        Assert.True(model.TryForwardUnified(new[] { id }, new[] { tokens }, new[] { start }, logits));
        return (float[])logits[0].Clone();
    }

    private static double RelL2(float[] actual, float[] expected)
    {
        double d = 0, n = 0;
        for (int i = 0; i < expected.Length; i++) { d += Math.Pow((double)actual[i] - expected[i], 2); n += Math.Pow(expected[i], 2); }
        return Math.Sqrt(d / n);
    }

    public static TheoryData<string, string> FamiliesByRoute()
    {
        var all = new TheoryData<string, string>();
        foreach (string family in Families)
            foreach (string route in new[] { "slot", "donated", "clone", "checkpoint", "file" })
                all.Add(family, route);
        return all;
    }

    /// <summary>73 rows, back to 60, four more: from there back to 48 is right, for row 72 wrote over the last row its window does not
    /// read, and to 47 is not. On the slot itself, on the state the prefix cache kept and gave back, on a copy of that, on a checkpoint
    /// and on one that went through a file.</summary>
    [Theory]
    [MemberData(nameof(FamiliesByRoute))]
    public void GoingBackTwiceAsksForTheRowsWrittenBeforeTheFirst(string family, string route)
    {
        int[] told = Tokens(73, 1), edited = Tokens(4, 3);
        const int right = 73 - Spare;
        using StandardDecoderModel model = Open(family);
        var cache = (IPrefixCacheModel)model;
        Run(model, "a", told, 0);
        Assert.True(model.TryRewindSequenceState("a", 60));
        Run(model, "a", Tokens(4, 2), 60);
        switch (route)
        {
            case "slot": break;
            case "checkpoint": Assert.True(cache.TryCaptureCopy("a", "k", out _)); break;
            case "file":
                Assert.True(model.RetainSequenceCacheAs("a", "kept"));
                using (var file = new MemoryStream())
                {
                    Assert.True(model.TryExportRetainedCache("kept", file));
                    file.Position = 0;
                    Assert.True(model.TryImportRetainedCache("k", file));
                }
                break;
            default: Assert.True(model.RetainSequenceCacheAs("a", "k")); break;
        }
        bool Back(string id, int target)
        {
            if (route == "slot") return model.TryRewindSequenceState("a", target);
            if (!model.CanMaterialize("k", 64, target)) return false;
            Assert.True(cache.TryMaterialize(new MaterializeRequest(route == "donated" ? MaterializeOp.Donate : MaterializeOp.Clone, "k", id, 64, target)));
            return model.TryRewindSequenceState(id, target);
        }
        (float[] Actual, float[] Expected) Answers(string id, int target)
        {
            Run(model, "fresh" + target, told[..target], 0);
            return (Run(model, route == "slot" ? "a" : id, edited, target), Run(model, "fresh" + target, edited, target));
        }
        if (Back("b", right - 1))
        {
            (float[] wrong, float[] fresh) = Answers("b", right - 1);
            Assert.Fail($"{family} {route}: went back to {right - 1}, where a row of the window is gone: relL2 {RelL2(wrong, fresh):E2}");
        }
        Assert.True(Back("c", right), $"{family} {route}: every row the window reads at {right} is still there");
        (float[] actual, float[] expected) = Answers("c", right);
        Assert.True(actual.AsSpan().SequenceEqual(expected), $"{family} {route}: back to {right}: relL2 {RelL2(actual, expected):E2}");
    }

    /// <summary>A copy that holds only the rows its request goes on from (<see cref="CloneOfAPartTests"/>) has them in the cells of the
    /// state's ring, some of which later rows wrote over: it goes back no further than the state itself.</summary>
    [Theory]
    [InlineData("gemma4")]
    [InlineData("gpt-oss")]
    [InlineData("muse-glimmer")]
    public void ACopyOfAPartGoesBackNoFurtherThanItsState(string family)
    {
        int[] told = Tokens(73, 1), edited = Tokens(4, 3);
        const int right = 73 - Spare;
        using StandardDecoderModel model = Open(family);
        Run(model, "a", told, 0);
        Assert.True(model.RetainSequenceCacheAs("a", "k"));
        // (Asked for a part the state cannot go back to, it is a whole copy, which says so where it is cut back.)
        Assert.False(((IPrefixCacheModel)model).TryMaterialize(new MaterializeRequest(MaterializeOp.Clone, "k", "none", 73, right - 1)));
        Assert.True(model.TryCloneRetainedCache("k", "none", right - 1, 0));
        Assert.False(model.TryRewindSequenceState("none", right - 1));
        Assert.True(((IPrefixCacheModel)model).TryMaterialize(new MaterializeRequest(MaterializeOp.Clone, "k", "b", 73, right + 8)));
        Assert.False(model.TryRewindSequenceState("b", right - 1));
        Assert.True(model.TryRewindSequenceState("b", right));
        Run(model, "fresh", told[..right], 0);
        Assert.Equal(Run(model, "fresh", edited, right), Run(model, "b", edited, right));
    }

    /// <summary>The model's own cache (a conversation outside the scheduler) keeps the same rule.</summary>
    [Theory]
    [InlineData("gemma4")]
    [InlineData("gpt-oss")]
    [InlineData("muse-glimmer")]
    public void TheModelsOwnCacheGoesBackTwiceAsASlotDoes(string family)
    {
        int[] told = Tokens(73, 1);
        using StandardDecoderModel model = Open(family);
        model.ResetKVCache();
        model.ForwardRefill(told);
        Assert.True(model.TryTruncateKVCache(60));
        model.ForwardRefill(Tokens(4, 2));
        Assert.False(model.CanTruncateKVCache(64, 73 - Spare - 1));
        Assert.False(model.TryTruncateKVCache(73 - Spare - 1));
        Assert.True(model.CanTruncateKVCache(64, 73 - Spare));
        Assert.True(model.TryTruncateKVCache(73 - Spare));
        model.ResetKVCache();   // empty again: nothing written before counts
        model.ForwardRefill(told[..40]);
        Assert.True(model.TryTruncateKVCache(40 - Spare));
    }

    /// <summary>The rows of a verify window that were not kept lie in the ring as well: 65 rows and a window of 8 with one kept.</summary>
    [Theory]
    [InlineData("gemma4")]
    [InlineData("gpt-oss")]
    [InlineData("muse-glimmer")]
    public void RefusedDraftRowsCountAsWritten(string family)
    {
        int[] told = Tokens(65, 1), edited = Tokens(4, 3);
        using StandardDecoderModel model = Open(family);
        var verify = (IBatchedSpeculativeTarget)model;
        Run(model, "a", told, 0);
        Assert.True(verify.TryBatchedSpecVerifyLogits(new[] { "a" }, new[] { 65 }, 8, Tokens(8, 4), new float[8 * model.Config.VocabSize], null));
        verify.CommitBatchedSpecVerify(new[] { "a" }, new[] { 65 }, new[] { 1 });
        GoesBackAsFarAs(model, 66, 73 - Spare, told, edited);
    }

    /// <summary>A prompt that found no device memory after some of its wavefronts leaves its rows in the rings of the conversation it is
    /// given back to: 41 rows, then wavefronts of 12 more each. The wavefront that failed wrote nothing.</summary>
    [Theory]
    [InlineData(0, 41)]
    [InlineData(1, 41 + 12)]
    [InlineData(2, 41 + 24)]
    public void WavefrontsOfAPromptThatFailedCountAsWritten(int wavefronts, int written)
    {
        int[] told = Tokens(41, 4), edited = Tokens(4, 9);
        using StandardDecoderModel model = Open("gemma4", stages: 2);
        Run(model, "a", told, 0);
        model.LeastNarrowedChunkForTests = 6;
        model.PipelinedPromptForTests = true;
        model.PromptChunkTokensForTests = 12;
        int seen = 0;
        model.WavefrontAllocationFailureForTests = (_, _) => seen++ >= wavefronts;
        var error = Assert.Throws<DeviceMemoryExhaustedException>(() =>
            model.TryForwardUnified(new[] { "a" }, new[] { Tokens(91, 3) }, new[] { 41 }, new float[1][]));
        model.WavefrontAllocationFailureForTests = null;
        model.PipelinedPromptForTests = false;
        Assert.Equal(0, error.RowsRun!.GetValueOrDefault("a"));   // it may run again from its start
        GoesBackAsFarAs(model, 41, written - Spare, told, edited);
    }

    /// <summary>A step whose last stage never found memory: the first stage had written its rows (41, then the 16 a step may have).</summary>
    [Theory]
    [InlineData("gemma4")]
    [InlineData("gpt-oss")]
    [InlineData("muse-glimmer")]
    public void ARefusedStepsFirstStagesCountAsWritten(string family)
    {
        int[] told = Tokens(41, 4), edited = Tokens(4, 9);
        using StandardDecoderModel model = Open(family, stages: 2);
        Run(model, "a", told, 0);
        int graphs = 0;
        model.GraphAllocationFailureForTests = (_, _) => ++graphs > 1;
        var error = Assert.Throws<DeviceMemoryExhaustedException>(() =>
            model.TryForwardUnified(new[] { "a" }, new[] { Tokens(16, 3) }, new[] { 41 }, new float[1][]));
        model.GraphAllocationFailureForTests = null;
        Assert.Equal(0, error.RowsRun?.GetValueOrDefault("a") ?? 0);
        GoesBackAsFarAs(model, 41, 41 + 16 - Spare, told, edited);
    }

    /// <summary>Request a's state, kept with <paramref name="length"/> rows, goes back to <paramref name="right"/> of them and no further,
    /// and from there answers as a conversation that never held more.</summary>
    private static void GoesBackAsFarAs(StandardDecoderModel model, int length, int right, int[] told, int[] edited)
    {
        Assert.True(model.RetainSequenceCacheAs("a", "k"));
        Assert.False(model.CanMaterialize("k", length, right - 1));
        Assert.True(model.CanMaterialize("k", length, right));
        Assert.True(((IPrefixCacheModel)model).TryMaterialize(new MaterializeRequest(MaterializeOp.Donate, "k", "b", length, right)));
        Assert.True(model.TryRewindSequenceState("b", right));
        float[] actual = Run(model, "b", edited, right);
        Run(model, "fresh", told[..right], 0);
        float[] expected = Run(model, "fresh", edited, right);
        Assert.True(actual.AsSpan().SequenceEqual(expected), $"back to {right}: relL2 {RelL2(actual, expected):E2}");
    }

    /// <summary>A conversation that goes back leaves its caches where their newest bytes are: an accelerator's copies stay, and so do
    /// the graphs cached over them and over every other request's; the steps kept to go on from where it was go, and no other request's.
    /// (The caches had come to the host and gone back whole with the next step, and every cached graph had been dropped.) From there it
    /// answers as one that never held more.</summary>
    [Theory]
    [InlineData("gemma4")]
    [InlineData("gpt-oss")]
    [InlineData("muse-glimmer")]
    public void GoingBackLeavesTheCachesWhereTheyAre(string family)
    {
        int[] told = Tokens(60, 1), edited = Tokens(4, 3);
        using StandardDecoderModel model = Open(family, backend: TestGates.PinnedGgmlBackend);
        Run(model, "third", told[..8], 0);
        Run(model, "third", told[8..9], 8);
        Run(model, "other", told[..40], 0);
        Run(model, "a", told[..40], 0);
        Run(model, "a", told[40..], 40);
        Run(model, "a", edited[..1], 60);
        int others = model.KeptStepsForTests("third");
        Assert.True(others > 0 && model.KeptStepsForTests("a") > 0, "no step was kept");
        long[] Copies() => model.SlotCacheTensorsForTests("a")
            .Select(t => TensorSharp.GGML.GgmlBasicOps.CachedBufferBytes(TensorComputePrimitives.GetStoragePointer(t))).ToArray();
        long[] copies = Copies();
        if (TestGates.PinnedGgmlBackend != BackendType.GgmlCpu) Assert.All(copies, bytes => Assert.True(bytes > 0));
        int dropped = model.GraphCacheClears, graphs = model.CachedGraphCountForTests;
        Assert.True(model.TryRewindSequenceState("a", 40));
        Assert.Equal(copies, Copies());
        Assert.Equal((dropped, graphs), (model.GraphCacheClears, model.CachedGraphCountForTests));
        Assert.Equal((0, others), (model.KeptStepsForTests("a"), model.KeptStepsForTests("third")));
        float[] actual = Run(model, "a", edited, 40), expected = Run(model, "other", edited, 40);
        Assert.True(actual.AsSpan().SequenceEqual(expected), $"{family}: relL2 {RelL2(actual, expected):E2}");
    }

    // ---------------------------------------------------------------- through the engine and its prefix cache

    private sealed record Turn(int[] Prompt, int[] Said, int Reused, float[] LastRow);

    /// <summary>The turns of one conversation, one after the other: <paramref name="next"/> makes a turn's prompt and the length of its
    /// answer of the turns before. Each turn's last row is the last layer's (the fixtures answer the same token over and over). Prompts
    /// are cut every 16 tokens, so a prompt that goes on from a multiple of 16 has the chunks of one that runs from the start.</summary>
    private async Task<List<Turn>> Converse(string family, bool cache, int turns, Func<List<Turn>, (int[] Prompt, int Reply)> next, int shared = 0,
        bool promptEndStates = true)
    {
        using StandardDecoderModel model = Open(family);
        model.CaptureLayersForTests = new[] { model.Config.NumLayers - 1 };
        var config = new SchedulerConfig
        {
            MaxNumBatchedTokens = 16, MaxNumRunningSequences = 4, NumBlocks = 1024, BlockSize = 16, EnablePrefixCaching = cache, StopRepetition = false,
        };
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        var said = new List<Turn>();
        for (int n = 0; n < turns; n++)
        {
            (int[] prompt, int reply) = next(said);
            var request = new SequenceState($"turn-{n}", prompt, reply, 16, SamplingConfig.Greedy, cacheScope: "c", sharedPrefixTokens: shared)
                { PromptTailCheckpointOptional = !promptEndStates };
            await engine.SubmitRequest(request).Completion.WaitAsync(TimeSpan.FromMinutes(2));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromMinutes(1));
            float[] rows = model.LayerCapturesForTests[0];
            said.Add(new Turn(prompt, request.OutputTokens.ToArray(), request.PrefixCacheReusedTokens, rows[^model.Config.HiddenSize..]));
        }
        _output.WriteLine($"{family} {(cache ? "cached" : "without a cache")}: reused {string.Join(", ", said.Select(t => $"{t.Reused}/{t.Prompt.Length}"))}; " +
            $"{model.SlotCopies} slot copies");
        return said;
    }

    public static TheoryData<string, int, int, bool, int, int, int> FamiliesByCut()
    {
        var all = new TheoryData<string, int, int, bool, int, int, int>();
        foreach (string family in Families)
        {
            // A reply that goes back into the next prompt as it was (no reasoning): the conversation's own state is all there is.
            all.Add(family, 68, 1, false, 53, 0, 0);     // answered again and edited: the slot itself goes back twice, 16 rows each time
            all.Add(family, 68, 1, false, 48, 0, 0);     // ... a copy of it goes back the second time (21 rows)
            all.Add(family, 68, 1, false, 48, 32, 32);   // ... a state of the first 32 tokens (a system prompt) stands by
            // A state is kept at every prompt's end as well.
            all.Add(family, 80, 4, true, 48, 0, 0);      // the first prompt's end goes back, then the second prompt's
            all.Add(family, 72, 4, true, 48, 0, 48);     // it is near enough for both
        }
        return all;
    }

    /// <summary>An answer drawn again after the <paramref name="first"/> prompt lost its last tokens (from token 64 on), then an earlier
    /// message edited (from token <paramref name="edit"/> on): each turn is answered as in a conversation without a cache, the third one
    /// from <paramref name="reused"/> tokens.</summary>
    [Theory]
    [MemberData(nameof(FamiliesByCut))]
    public async Task AnEditAfterAnAnswerDrawnAgainIsAnsweredAsWithoutACache(string family, int first, int secondReply, bool promptEndStates, int edit,
        int shared, int reused)
    {
        int[] told = Tokens(80, 1);
        (int[], int) Next(List<Turn> said) => said.Count switch
        {
            0 => (told[..first], promptEndStates ? 4 : 12),
            1 => (told[..64].Concat(Tokens(4, 51)).ToArray(), secondReply),
            _ => (told[..edit].Concat(Tokens(4, 52)).ToArray(), 1),
        };
        List<Turn> expected = await Converse(family, cache: false, 3, Next, shared), actual = await Converse(family, cache: true, 3, Next, shared, promptEndStates);
        Assert.Equal(64, actual[1].Reused);   // the first step back is short enough
        for (int n = 1; n < 3; n++)
            Assert.True(actual[n].LastRow.AsSpan().SequenceEqual(expected[n].LastRow),
                $"{family} turn {n + 1}, {actual[n].Reused} of {actual[n].Prompt.Length} tokens reused: relL2 {RelL2(actual[n].LastRow, expected[n].LastRow):E2}");
        Assert.Equal(reused, actual[2].Reused);
    }

    /// <summary>What the rule must not cost: a conversation that only grows reuses every row it has, and one whose template drops the last
    /// answer's reasoning on every turn everything up to that answer (24 rows back each time, of the 25 there may be).</summary>
    [Theory]
    [InlineData("gemma4", false)]
    [InlineData("gemma4", true)]
    [InlineData("gpt-oss", false)]
    [InlineData("gpt-oss", true)]
    [InlineData("muse-glimmer", false)]
    [InlineData("muse-glimmer", true)]
    public async Task ConversationsThatOnlyGoOnReuseWhatTheyDid(string family, bool dropsReasoning)
    {
        const int turns = 10;
        List<Turn> said = await Converse(family, cache: true, turns, before => (before.Count == 0 ? Tokens(37, 1)
            : before[^1].Prompt.Concat(dropsReasoning ? new[] { 121 + before.Count } : before[^1].Said).Concat(Tokens(2 + before.Count % 3, 60 + before.Count)).ToArray(),
            before.Count % 2 == 0 ? 24 : 9));
        for (int n = 1; n < turns; n++)
        {
            int same = said[n - 1].Prompt.Length + (dropsReasoning ? 0 : said[n - 1].Said.Length);
            Assert.True(said[n].Reused == same, $"{family} turn {n + 1}: {said[n].Reused} of {said[n].Prompt.Length} tokens reused, {same} are the same");
        }
    }
}
