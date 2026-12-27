// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Cached plans that move from one request's caches and states to another's (StandardDecoderModel.PlanMoves.cs, IRelocatableGraphPlan):
// what they compute is what a plan built over the new ones does, bit for bit, and a request like one that has ended builds none.
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

[Collection(MetalStepKernelTests.Serial)]
public sealed class GraphPlanMoveTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-plan-moves-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        Directory.Delete(_dir, recursive: true);
    }

    private StandardDecoderModel Open(string family, BackendType backend)
    {
        string path = Path.Combine(_dir, family.Replace(' ', '-') + ".gguf");
        bool write = !File.Exists(path);
        switch (family)
        {
            case "dense":
                if (write) new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(path);
                return new Qwen35RuntimeModel(path, backend, 1, null, 1);
            // Selected cells from 512 on (none here), from 64 and from 16 on.
            case "qwen4exp 512" or "qwen4exp 64" or "qwen4exp 16":
                if (write) Qwen4ExpSyntheticModelBuilder.Write(path, indexerTopK: int.Parse(family.Split(' ')[1]));
                return new Qwen4ExpRuntimeModel(path, backend);
            case "gemma4":   // sliding windows in rings
                if (write) new Gemma4DenseSyntheticModelBuilder().Write(path);
                return (StandardDecoderModel)Gemma4Architecture.CreateRuntimeModel(path, backend);
            case "lfm3":     // convolutions' states
                if (write) new Lfm3SyntheticModelBuilder().Write(path);
                return (StandardDecoderModel)ModelBase.Create(path, backend);
            case "nemotron":
                if (write) new NemotronSyntheticModelBuilder().Write(path);
                return (StandardDecoderModel)ModelBase.Create(path, backend);
            default: throw new ArgumentOutOfRangeException(nameof(family));
        }
    }

    public static TheoryData<string, bool> Families => new()
    {
        { "dense", true }, { "qwen4exp 512", true }, { "qwen4exp 64", true }, { "qwen4exp 16", true }, { "gemma4", false }, { "lfm3", false }, { "nemotron", false },
    };

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(Families))]
    public void MovedPlansAnswerAsBuiltOnesOnMetal(string family, bool verifies) => AssertMovedPlansAnswerAsBuiltOnes(family, verifies, BackendType.GgmlMetal);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(Families))]
    public void MovedPlansAnswerAsBuiltOnesOnCpu(string family, bool verifies) => AssertMovedPlansAnswerAsBuiltOnes(family, verifies, BackendType.GgmlCpu);

    /// <summary>Requests one after another, each in caches of its own that grow at its second turn. Those after the first run on the plans it
    /// left, from its first rows over states that nothing wrote to its last ones, and answer as if each had built its own.</summary>
    private void AssertMovedPlansAnswerAsBuiltOnes(string family, bool verifies, BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        var moved = Requests(moves: true);
        var built = Requests(moves: false);
        output.WriteLine($"{family} on {backend}: built {string.Join(", ", moved.Builds)} plans a request and moved {string.Join(", ", moved.Moves)}; without moves built {string.Join(", ", built.Builds)}");
        Assert.Equal(built.Rows.Count, moved.Rows.Count);
        for (int i = 0; i < built.Rows.Count; i++) Assert.True(built.Rows[i].AsSpan().SequenceEqual(moved.Rows[i]), $"step {i} of {built.Rows.Count} differs");
        Assert.All(built.Moves, n => Assert.Equal(0, n));
        Assert.All(built.Builds, n => Assert.True(n > 0));
        Assert.All(moved.Builds.Skip(1), n => Assert.Equal(0, n));
        Assert.All(moved.Moves.Skip(1), n => Assert.True(n > 0));

        (List<float[]> Rows, List<int> Builds, List<int> Moves) Requests(bool moves)
        {
            using StandardDecoderModel model = Open(family, backend);
            model.GraphMovesDisabled = !moves;
            var unified = (IUnifiedBatchModel)model;
            var verifier = (IBatchedSpeculativeTarget)model;
            List<float[]> rows = [];
            List<int> builds = [], moved = [];
            for (int r = 0; r < 4; r++)
            {
                (int builtBefore, int movedBefore) = (model.GraphBuilds, model.GraphMoves);
                string id = "r" + r;
                int length = 0;
                int[] Tokens(int count) => Enumerable.Range(length, count).Select(i => 40 + (i * (r + 3) + r) % 90).ToArray();
                void Forward(int count)
                {
                    var logits = new float[1][];
                    Assert.True(unified.TryForwardUnified([id], [Tokens(count)], [length], logits));
                    rows.Add((float[])logits[0].Clone());
                    length += count;
                }
                void Verify(int count, int kept)
                {
                    var logits = new float[count * model.Config.VocabSize];
                    Assert.True(verifier.TryBatchedSpecVerifyLogits([id], [length], count, Tokens(count), logits, null));
                    verifier.CommitBatchedSpecVerify([id], [length], [kept]);
                    rows.Add(logits);
                    length += kept;
                }
                foreach (int reserve in new[] { 256, 1024 })   // a turn, and the next one's caches
                {
                    Assert.Equal(length, unified.EnsureSequenceSlot(id, reserve));
                    foreach (int count in new[] { 7, 1, 1, 5, 12, 1, 16, 1 }) Forward(count);
                    if (verifies)
                        foreach ((int count, int kept) in new[] { (3, 2), (8, 8), (8, 3), (5, 1), (2, 2) }) Verify(count, kept);
                    Forward(1);
                    Forward(3);
                }
                // Its caches stay until the next request has ended, so that this one has others.
                Assert.True(model.RetainSequenceCacheAs(id, "kept " + r));
                if (r > 0) model.DiscardRetainedCaches(["kept " + (r - 1)], ReleaseReason.Pressure);
                builds.Add(model.GraphBuilds - builtBefore);
                moved.Add(model.GraphMoves - movedBefore);
            }
            return (rows, builds, moved);
        }
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void ThePlansOfSeveralRequestsMoveTogetherOnMetal() => AssertPlansOfSeveralRequestsMove(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCpu)]
    public void ThePlansOfSeveralRequestsMoveTogetherOnCpu() => AssertPlansOfSeveralRequestsMove(BackendType.GgmlCpu);

    /// <summary>Three requests step together, then the same three in another order, then three others in their place: one plan a width.</summary>
    private void AssertPlansOfSeveralRequestsMove(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        var moved = Run(moves: true);
        var built = Run(moves: false);
        output.WriteLine($"{backend}: {moved.Builds} plans built and {moved.Moves} moved; without moves {built.Builds} built");
        for (int i = 0; i < built.Rows.Count; i++) Assert.True(built.Rows[i].AsSpan().SequenceEqual(moved.Rows[i]), $"step {i} of {built.Rows.Count} differs");
        Assert.Equal(0, built.Moves);
        Assert.True(moved.Moves > 0 && moved.Builds < built.Builds, $"{moved.Moves} moved, {moved.Builds} built against {built.Builds}");

        (List<float[]> Rows, int Builds, int Moves) Run(bool moves)
        {
            using StandardDecoderModel model = Open("qwen4exp 512", backend);
            model.GraphMovesDisabled = !moves;
            var unified = (IUnifiedBatchModel)model;
            var verifier = (IBatchedSpeculativeTarget)model;
            List<float[]> rows = [];
            string[] Start(params string[] ids)
            {
                foreach (string id in ids) Assert.Equal(0, unified.EnsureSequenceSlot(id, 512));
                int[][] prompts = ids.Select((id, r) => Enumerable.Range(0, 30 + 9 * r).Select(i => 40 + (i * (id[0] - 90)) % 90).ToArray()).ToArray();
                Assert.True(unified.TryForwardUnified(ids, prompts, new int[ids.Length], new float[ids.Length][]));
                return ids;
            }
            var length = new Dictionary<string, int>();
            void Steps(string[] ids, int from)
            {
                for (int step = from; step < from + 6; step++)
                {
                    int width = new[] { 4, 4, 1, 8, 1, 4 }[step - from], n = ids.Length;
                    int[] at = ids.Select(id => length[id]).ToArray(), kept = ids.Select((_, r) => 1 + (step + r) % width).ToArray();
                    int[] tokens = Enumerable.Range(0, n * width).Select(i => 60 + (step * 5 + i * 7) % 80).ToArray();
                    if (width == 1)
                    {
                        var next = new float[n][];
                        Assert.True(unified.TryForwardUnified(ids, tokens.Select(t => new[] { t }).ToArray(), at, next));
                        rows.AddRange(next.Select(l => (float[])l.Clone()));
                    }
                    else
                    {
                        var logits = new float[n * width * model.Config.VocabSize];
                        Assert.True(verifier.TryBatchedSpecVerifyLogits(ids, at, width, tokens, logits, null));
                        verifier.CommitBatchedSpecVerify(ids, at, kept);
                        rows.Add(logits);
                    }
                    for (int r = 0; r < n; r++) length[ids[r]] += kept[r];
                }
            }
            string[] first = Start("a", "b", "c");
            foreach ((string id, int r) in first.Select((id, r) => (id, r))) length[id] = 30 + 9 * r;
            Steps(first, 0);
            Steps(["c", "a", "b"], 6);
            string[] second = Start("d", "e", "f");
            foreach ((string id, int r) in second.Select((id, r) => (id, r))) length[id] = 30 + 9 * r;
            foreach (string id in first) Assert.True(model.RetainSequenceCacheAs(id, "kept " + id));
            Steps(second, 12);
            model.DiscardRetainedCaches(first.Select(id => "kept " + id).ToArray(), ReleaseReason.Pressure);
            Steps(["f", "e", "d"], 18);
            return (rows, model.GraphBuilds, model.GraphMoves);
        }
    }

    /// <summary>A drafter's plans, and the verify plans that keep its context for it, move with the rest: the next requests' drafts and rings are
    /// those of plans of their own.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(1)]
    [InlineData(3)]
    public void ADraftersPlansMove(int requests)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string target = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "target.gguf"));
        string draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, hidden: Qwen35DenseSyntheticModelBuilder.Hidden, layers: 2,
            slidingWindow: 200, dflash2: true, headDim: 128);
        var moved = Run(moves: true);
        var built = Run(moves: false);
        output.WriteLine($"{requests} at once: {moved.Builds} plans built and {moved.Moves} moved; without moves {built.Builds} built");
        for (int i = 0; i < built.Drafts.Count; i++)
        {
            Assert.Equal(built.Drafts[i].Ids, moved.Drafts[i].Ids);
            Assert.True(built.Drafts[i].Confidences.AsSpan().SequenceEqual(moved.Drafts[i].Confidences), $"draft {i}");
        }
        for (int i = 0; i < built.Rows.Count; i++) Assert.True(built.Rows[i].AsSpan().SequenceEqual(moved.Rows[i]), $"values {i} of {built.Rows.Count} differ");
        Assert.Equal(0, built.Moves);
        Assert.True(moved.Moves > 0 && moved.Builds < built.Builds, $"{moved.Moves} moved, {moved.Builds} built against {built.Builds}");

        (List<(int[] Ids, float[] Confidences)> Drafts, List<float[]> Rows, int Builds, int Moves) Run(bool moves)
        {
            using var model = new Qwen35RuntimeModel(target, BackendType.GgmlMetal, 1, null, 1, draft) { GraphBlockDraftOnMetalForTests = true, GraphMovesDisabled = !moves };
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            List<(int[], float[])> drafts = [];
            List<float[]> rows = [];
            for (int group = 0; group < 3; group++)
            {
                string[] ids = new[] { "a", "b", "c" }.Take(requests).Select(id => id + group).ToArray();
                int[] length = new[] { 20, 13, 57 }.Take(requests).ToArray();
                foreach (string id in ids) Assert.Equal(0, unified.EnsureSequenceSlot(id, 512));
                Assert.True(unified.TryForwardUnified(ids, length.Select((n, r) => Enumerable.Range(0, n).Select(i => 40 + (i * (r + 3) + group) % 90).ToArray()).ToArray(), new int[requests],
                    new float[requests][]));
                int features = ((ISpeculativeModel)model).SpecFeatureSize;
                foreach ((int width, int[] kept) in new[] { (3, new[] { 1, 3, 2 }), (5, [4, 5, 1]), (5, [5, 5, 5]), (2, [2, 1, 2]), (5, [3, 5, 1]) })
                {
                    int Token(int i) => 60 + (drafts.Count * 5 + i * 7) % 80;
                    int[][] proposals = ids.Select(_ => new int[batched.BatchDraftBlockWidth]).ToArray();
                    float[][] confidences = ids.Select(_ => new float[batched.BatchDraftBlockWidth]).ToArray();
                    Assert.True(batched.TryDraftBatch(ids, ids.Select((_, r) => Token(r * width)).ToArray(), ids.Select(_ => new float[features]).ToArray(), (int[])length.Clone(), proposals, confidences),
                        model.BatchedBlockDraftDeclineReason);
                    int[] tokens = Enumerable.Range(0, requests * width).Select(Token).ToArray();
                    for (int r = 0; r < requests; r++) drafts.Add((proposals[r], confidences[r]));
                    var logits = new float[tokens.Length * model.Config.VocabSize];
                    Assert.True(batched.TryBatchedSpecVerifyLogits(ids, (int[])length.Clone(), width, tokens, logits, null));
                    batched.CommitBatchedSpecVerify(ids, (int[])length.Clone(), kept[..requests]);
                    rows.Add(logits);
                    for (int r = 0; r < requests; r++)
                    {
                        length[r] += kept[r];
                        for (int layer = 0; layer < model.DFlashSettings.NumLayers; layer++)
                        {
                            (float[] k, float[] v) = model.DFlashRingContextForTests(ids[r], layer, out _);
                            rows.Add(k);
                            rows.Add(v);
                        }
                    }
                }
                foreach (string id in ids) Assert.True(model.RetainSequenceCacheAs(id, "kept " + id));
                if (group > 0) model.DiscardRetainedCaches(ids.Select(id => "kept " + id[0] + (group - 1)).ToArray(), ReleaseReason.Pressure);
            }
            return (drafts, rows, model.GraphBuilds, model.GraphMoves);
        }
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("dense")]
    [InlineData("qwen4exp 16")]
    public void APlanWhoseStatesWentIsBoundAgainOnMetal(string family) => AssertPlanWhoseStatesWentIsBoundAgain(family, BackendType.GgmlMetal);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("dense")]
    [InlineData("qwen4exp 16")]
    public void APlanWhoseStatesWentIsBoundAgainOnCpu(string family) => AssertPlanWhoseStatesWentIsBoundAgain(family, BackendType.GgmlCpu);

    /// <summary>A plan whose states went is no step's own any more, though they come back where they were: the next step of its request binds it to
    /// them again instead of running it over what it had, and answers as before.</summary>
    private void AssertPlanWhoseStatesWentIsBoundAgain(string family, BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        List<float[]> kept = Run(forget: false), forgot = Run(forget: true);
        for (int i = 0; i < kept.Count; i++) Assert.True(kept[i].AsSpan().SequenceEqual(forgot[i]), $"step {i} of {kept.Count} differs");

        List<float[]> Run(bool forget)
        {
            using StandardDecoderModel model = Open(family, backend);
            var unified = (IUnifiedBatchModel)model;
            List<float[]> rows = [];
            Assert.Equal(0, unified.EnsureSequenceSlot("r", 512));
            for (int step = 0, length = 0; step < 12; step++)
            {
                int count = step == 0 ? 24 : step % 3 == 2 ? 5 : 1;   // past the budget of a layer that selects its cells from 16 on
                (int builds, int moves) = (model.GraphBuilds, model.GraphMoves);
                if (forget && step == 7)
                {
                    Assert.True(model.BoundGraphCountForTests > 0);
                    model.ForgetGraphsOfForTests("r");
                    Assert.Equal(0, model.BoundGraphCountForTests);
                }
                var logits = new float[1][];
                Assert.True(unified.TryForwardUnified(["r"], [Enumerable.Range(length, count).Select(i => 40 + i * 7 % 90).ToArray()], [length], logits));
                rows.Add((float[])logits[0].Clone());
                length += count;
                if (forget && step is 7 or 8) Assert.Equal((builds, moves + 1), (model.GraphBuilds, model.GraphMoves));
            }
            return rows;
        }
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    [InlineData(true)]
    public void EndedRequestsPlansAreGivenBackOnMetal(bool warned) => AssertEndedRequestsPlansAreGivenBack(BackendType.GgmlMetal, warned);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false)]
    [InlineData(true)]
    public void EndedRequestsPlansAreGivenBackOnCpu(bool warned) => AssertEndedRequestsPlansAreGivenBack(BackendType.GgmlCpu, warned);

    /// <summary>Short of memory (the prefix cache's, or the system's warning), the plans that ended requests left go, with the compute memory each
    /// keeps. A running request's stay, and the next request builds its own and answers as the one before.</summary>
    private void AssertEndedRequestsPlansAreGivenBack(BackendType backend, bool warned)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        using StandardDecoderModel model = Open("qwen4exp 512", backend);
        var unified = (IUnifiedBatchModel)model;
        var length = new Dictionary<string, int>();
        float[] Forward(string id, int count)
        {
            int at = length[id];
            var logits = new float[1][];
            Assert.True(unified.TryForwardUnified([id], [Enumerable.Range(at, count).Select(i => 40 + i * 7 % 90).ToArray()], [at], logits));
            length[id] = at + count;
            return (float[])logits[0].Clone();
        }
        List<float[]> Request(string id)
        {
            length[id] = unified.EnsureSequenceSlot(id, 512);
            return new[] { 24, 1, 5, 1, 9, 1 }.Select(count => Forward(id, count)).ToList();
        }

        Request("running");
        int running = model.CachedGraphCountForTests, before = model.GraphBuilds;
        List<float[]> first = Request("ended");
        int both = model.CachedGraphCountForTests, built = model.GraphBuilds - before;
        Assert.True(running > 0 && both > running, $"{running} plans, then {both}");
        Assert.True(model.RetainSequenceCacheAs("ended", "kept"));   // its states stay, its plans are the next one's to take

        if (warned) model.TrimIdleMemory();
        else Assert.True(((IPrefixCacheModel)model).TryReleaseIdleScratchForPrefixCache());
        Assert.Equal((running, running), (model.CachedGraphCountForTests, model.BoundGraphCountForTests));

        int builds = model.GraphBuilds;
        foreach (int count in new[] { 1, 5, 9, 1 }) Forward("running", count);
        Assert.Equal(builds, model.GraphBuilds);
        List<float[]> next = Request("next");
        Assert.Equal(built, model.GraphBuilds - builds);
        for (int i = 0; i < first.Count; i++) Assert.True(first[i].AsSpan().SequenceEqual(next[i]), $"step {i} of {first.Count} differs");
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void NoStepRunsOnThePlansOfAFailedOneOnMetal() => AssertNoStepRunsOnThePlansOfAFailedOne(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCpu)]
    public void NoStepRunsOnThePlansOfAFailedOneOnCpu() => AssertNoStepRunsOnThePlansOfAFailedOne(BackendType.GgmlCpu);

    /// <summary>A step whose plan fails takes the cached plans with it, so that the ones after it run on plans built anew, which may be without
    /// what failed: a step on a cached plan and one that advances the last step alike.</summary>
    private void AssertNoStepRunsOnThePlansOfAFailedOne(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        using StandardDecoderModel model = Open("dense", backend);
        var unified = (IUnifiedBatchModel)model;
        List<float[]> Request(string id, params int[] failing)
        {
            Assert.Equal(0, unified.EnsureSequenceSlot(id, 512));
            List<float[]> rows = [];
            int length = 0, step = 0;
            foreach (int count in new[] { 24, 1, 1, 1, 5, 1, 1 })
            {
                bool Forward(float[][] logits)
                    => unified.TryForwardUnified([id], [Enumerable.Range(length, count).Select(i => 40 + i * 7 % 90).ToArray()], [length], logits);
                var logits = new float[1][];
                if (failing.Contains(step++))
                {
                    int failed = 0, builds = model.GraphBuilds;
                    model.GraphRunFailsForTests = _ => failed++ == 0;
                    Assert.Contains("graph step failed", Assert.Throws<InvalidOperationException>(() => Forward(new float[1][])).Message);
                    model.GraphRunFailsForTests = null;
                    Assert.Equal((1, 0), (failed, model.CachedGraphCountForTests));
                    Assert.True(Forward(logits));
                    Assert.Equal(builds + 1, model.GraphBuilds);
                }
                else Assert.True(Forward(logits));
                rows.Add((float[])logits[0].Clone());
                length += count;
            }
            Assert.True(model.RetainSequenceCacheAs(id, "kept " + id));
            return rows;
        }

        List<float[]> whole = Request("whole"), broken = Request("broken", 1, 3, 5);
        for (int i = 0; i < whole.Count; i++) Assert.True(whole[i].AsSpan().SequenceEqual(broken[i]), $"step {i} of {whole.Count} differs");
    }

    /// <summary>A device that turns out not to run a kernel fails the step that asks for it, here one row's, a verify's or the warm-up's prompt.
    /// The warm-up starts again on graphs without it and goes through: the model then answers as where those kernels never ran.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData("tsg_step_hc")]
    [InlineData("tsg_step_dense")]
    [InlineData("tsg_rows_halves")]
    public void TheWarmUpStartsAgainWithoutAKernelThatTheDeviceDoesNotRun(string kernels)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "target.gguf"), indexerTopK: 512, q8HcInject: true),
            draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, dflash2: true);
        // (Its speculation timed beforehand, into a directory of the test's own: the warm-up finds the table.)
        Qwen4ExpRuntimeModel Timed()
        {
            var model = new Qwen4ExpRuntimeModel(target, BackendType.GgmlMetal, draftModelPath: draft);
            model.PrepareSpeculation(new SpeculationOptions { Enabled = true }, Path.Combine(_dir, "costs"));
            Assert.NotNull(model.SpecCostTable);
            return model;
        }
        long WarmUp(StandardDecoderModel model)
        {
            long runs = model.GraphRuns;
            model.WarmUpKernels();
            return model.GraphRuns - runs;
        }
        List<float[]> Answers(StandardDecoderModel model)
        {
            var unified = (IUnifiedBatchModel)model;
            Assert.Equal(0, unified.EnsureSequenceSlot("a", 512));
            int length = 0;
            return new[] { 12, 1, 5, 1 }.Select(count =>
            {
                var logits = new float[1][];
                Assert.True(unified.TryForwardUnified(["a"], [Enumerable.Range(length, count).Select(i => 40 + i * 7 % 90).ToArray()], [length], logits));
                length += count;
                return (float[])logits[0].Clone();
            }).ToList();
        }

        List<float[]> without;
        long whole;
        // (A step's attention runs where the other few-row kernels do.)
        using (new MetalStepParts(GgmlMetalStepKernels.DeltaNets | GgmlMetalStepKernels.Draft | GgmlMetalStepKernels.PromptAttention))
        using (Qwen4ExpRuntimeModel model = Timed()) (whole, without) = (WarmUp(model), Answers(model));

        using Qwen4ExpRuntimeModel left = Timed();
        IGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Metal);
        Assert.Equal(0, executor.KernelsLeftOut);
        using (new MetalThreads(31, kernels))
        {
            long runs = WarmUp(left);
            Assert.Equal(1, executor.KernelsLeftOut);
            Assert.True(runs >= whole && left.SlotPoolForTests.Pooled > 0, $"the warm-up ended after {runs} graphs, a whole one runs {whole}");
            List<float[]> answers = Answers(left);
            for (int i = 0; i < without.Count; i++) Assert.True(without[i].AsSpan().SequenceEqual(answers[i]), $"step {i} of {without.Count} differs");
        }
    }

    /// <summary>With a block drafter the cache holds 64 plans, on a backend without a memory budget as well: each one more costs the oldest,
    /// not all but the last eight.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void AFullCacheLosesOnePlanAtATime()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string target = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "target.gguf"));
        string draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, hidden: Qwen35DenseSyntheticModelBuilder.Hidden, layers: 1, dflash2: true);
        using var model = new Qwen35RuntimeModel(target, BackendType.GgmlCpu, 1, null, 1, draft);
        Assert.True(model.KeepsDrafterGraphsForTests);
        var unified = (IUnifiedBatchModel)model;
        int most = 0;
        for (int r = 0; r < 6; r++)   // sixteen widths over caches of six sizes
        {
            string id = "r" + r;
            Assert.Equal(0, unified.EnsureSequenceSlot(id, 512 + 256 * r));
            for (int count = 1, length = 0; count <= 16; length += count, count++)
            {
                Assert.True(unified.TryForwardUnified([id], [Enumerable.Range(0, count).Select(i => 40 + i).ToArray()], [length], new float[1][]));
                Assert.True(model.CachedGraphCountForTests >= most, $"{most} plans cached, then {model.CachedGraphCountForTests}");
                most = model.CachedGraphCountForTests;
            }
        }
        Assert.Equal(64, most);
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void APlanTakesOnlyStatesLikeItsOwnOnMetal() => AssertPlanTakesOnlyStatesLikeItsOwn(GgmlBackendType.Metal);

    [GgmlFact(BackendType.GgmlCpu)]
    public void APlanTakesOnlyStatesLikeItsOwnOnCpu() => AssertPlanTakesOnlyStatesLikeItsOwn(GgmlBackendType.Cpu);

    /// <summary>A program that writes a row into one state and reads it through a view beside another: moved, it does so over the states it was
    /// given, and leaves the ones it had. States of another number or size, or one in two places, are refused, and it runs on as before. So is a
    /// state whose copy on the device, which alone has its last row, is of another size: the plan's would be made from the bytes behind it.</summary>
    private static void AssertPlanTakesOnlyStatesLikeItsOwn(GgmlBackendType backend)
    {
        const int Width = 64, Rows = 64;
        GgmlBasicOps.EnsureBackendAvailable(backend);
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(backend);
        Assert.True(executor.Capabilities.RelocatesPlans);
        var allocator = new GgmlAllocator(new GgmlContext([0], backend), 0);
        Tensor State(float start, int rows = Rows)
        {
            var t = new Tensor(allocator, DType.Float32, rows, Width);
            t.SetElementsAsFloat(Enumerable.Range(0, rows * Width).Select(i => start + i).ToArray());
            return t;
        }
        using Tensor a = State(0), b = State(10000), c = State(200000), d = State(3000000), small = State(0, Rows / 2), longer = State(500000, Rows * 2);
        // What the tensors hold after every write of the runs below.
        var held = new Dictionary<Tensor, float[]>(ReferenceEqualityComparer.Instance);
        foreach (Tensor t in new[] { a, b, c, d, longer }) held[t] = t.GetElementsAsFloat((int)t.ElementCount());
        int row = -1, at = -1;
        using IGraphPlan moving = Compile(a, b), other = Compile(longer, d);
        IGraphPlan plan = moving;
        var moves = Assert.IsAssignableFrom<IRelocatableGraphPlan>(plan);

        AssertRuns(a, b, 5, 1f);
        Assert.False(moves.TryRelocate([c]));
        Assert.False(moves.TryRelocate([c, small]));
        Assert.False(moves.TryRelocate([c, c]));
        AssertRuns(a, b, 6, 2f);
        foreach ((Tensor first, Tensor second, int cell) in new[] { (c, d, 7), (a, b, 5), (d, c, 1), (d, c, 8), (c, a, 4) })
        {
            Assert.True(moves.TryRelocate([first, second]), plan.LastError);
            AssertRuns(first, second, cell, 10 + cell);
        }
        plan = other;
        AssertRuns(longer, d, 6, 30f);
        plan = moving;
        if (backend == GgmlBackendType.Metal) Assert.False(moves.TryRelocate([longer, a]));
        AssertRuns(c, a, 3, 40f);
        plan = other;
        AssertRuns(longer, d, 5, 50f);

        IGraphPlan Compile(Tensor to, Tensor near)
        {
            var g = new GraphProgramBuilder(record: true);
            int Leaf(Tensor t) => g.Leaf(GraphLeafRole.State, GraphFormat.F32, [Width, t.Sizes[0]], TensorComputePrimitives.GetStoragePointer(t), t.Storage.ByteLength);
            int written = Leaf(to), beside = Leaf(near);
            row = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [Width, 1], IntPtr.Zero, Width * sizeof(float));
            at = g.Leaf(GraphLeafRole.Input, GraphFormat.I64, [1], IntPtr.Zero, sizeof(long));
            g.Effect(g.Op(GraphOp.SetRows, [written, row, at]));
            // Rows 4 to 8 of the first, beside those of the second.
            int View(int state) => g.Op(GraphOp.View, [state], [2, Width, 5, 1, 1, Width * sizeof(float), 0, 0, 4 * Width * sizeof(float)]);
            g.Output(g.Op(GraphOp.Add, [View(written), View(beside)]), Width * 5);
            return executor.Compile(g.ToProgram(replayable: true, reorder: false));
        }

        void AssertRuns(Tensor first, Tensor second, int cell, float value)
        {
            Array.Fill(held[first], value, cell * Width, Width);
            float[] values = Enumerable.Repeat(value, Width).ToArray();
            long[] cells = [cell];
            GCHandle v = GCHandle.Alloc(values, GCHandleType.Pinned), n = GCHandle.Alloc(cells, GCHandleType.Pinned);
            try
            {
                Assert.True(plan.Run([row, at], [v.AddrOfPinnedObject(), n.AddrOfPinnedObject()], [Width * sizeof(float), sizeof(long)]), plan.LastError);
            }
            finally
            {
                v.Free();
                n.Free();
            }
            Assert.Equal(Enumerable.Range(4 * Width, 5 * Width).Select(i => held[first][i] + held[second][i]).ToArray(), plan.Outputs[0]);
        }
    }
}
