// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Verify windows whose proposals branch (StandardDecoderModel.TreeVerify.cs) and the lattices they grow from (EmitDFlashLattice): every
// row of such a window is the row of the chain it ends, the commit of a branch leaves the caches and the drafter's ring as that chain's
// does, and a drafter's lattice holds the chain it would have picked.
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class DraftTreeVerifyTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-trees-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public void Dispose()
    {
        StandardDecoderModel.RingGeometryForTests.Value = null;
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private const string Muse = "muse-glimmer";
    /// <summary>Mistral 5: delta products, sparse attention and routed experts; the second one picks every expert and cell.</summary>
    private const string Nemo = "nemochonk", NemoEveryPick = "nemochonk-every-pick";

    /// <summary>A family's small model; with a <paramref name="slidingWindow"/> a DFlash2 drafter of six-row blocks over that window.</summary>
    private StandardDecoderModel Create(string family, BackendType backend, int slidingWindow = 0)
    {
        string dir = Path.Combine(_dir, family), draft = null;
        if (family is Nemo or NemoEveryPick) return CreateNemo(dir, family == NemoEveryPick, backend, slidingWindow);
        if (family != Muse) throw new ArgumentOutOfRangeException(nameof(family));
        string target = Path.Combine(dir, "muse-glimmer.gguf");
        if (!File.Exists(target)) MuseGlimmerRuntimeSpeculationTests.WriteFiles(dir);
        if (slidingWindow > 0)
        {
            draft = Path.Combine(dir, $"dflash2-{slidingWindow}.gguf");
            if (!File.Exists(draft))
                Qwen4ExpSyntheticModelBuilder.WriteDFlash(draft, blockSize: 6, hidden: MuseGlimmerSyntheticModelBuilder.Hidden, layers: 2,
                    slidingWindow: slidingWindow, dflash2: true);
        }
        var model = (StandardDecoderModel)MuseGlimmerArchitecture.CreateRuntimeModel(target, backend, 1, null, 1, draft);
        model.GraphBlockDraftOnMetalForTests = model.BranchesForTests = true;
        return model;
    }

    private static NemoChonkRuntimeModel CreateNemo(string dir, bool everyPick, BackendType backend, int slidingWindow)
    {
        Directory.CreateDirectory(dir);
        string target = Path.Combine(dir, "nemochonk.gguf"), draft = slidingWindow > 0 ? Path.Combine(dir, $"dflash2-{slidingWindow}.gguf") : null;
        if (!File.Exists(target)) new NemoChonkSyntheticModelBuilder { Vocab = 256, EveryPick = everyPick }.Write(target);
        if (draft != null && !File.Exists(draft)) NemoChonkDFlashTests.WriteDraft(draft, vocab: 256, blockSize: 6, slidingWindow);
        return new NemoChonkRuntimeModel(target, backend, draftModelPath: draft) { GraphLoweringEnabled = true, GraphBlockDraftOnMetalForTests = true, BranchesForTests = true };
    }

    private static int[] Text(int count, int salt = 0) => Enumerable.Range(0, count).Select(i => 5 + (i * 37 + i / 5 + salt * 11) % 230).ToArray();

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

    /// <summary>A window's rows as proposals branch: mostly after the row before, now and then after any earlier one, the last
    /// <paramref name="unused"/> after the anchor, as a window's unused rows are.</summary>
    private static int[] Parents(Random random, int window, int unused)
    {
        var parents = new int[window];
        parents[0] = -1;
        for (int r = 1; r < window; r++) parents[r] = r >= window - unused ? 0 : random.Next(3) == 0 ? random.Next(r) : r - 1;
        return parents;
    }

    /// <summary>The rows from the one after the anchor to <paramref name="row"/>, each following the one before.</summary>
    private static int[] PathTo(int[] parents, int row)
    {
        var path = new List<int>();
        for (; row > 0; row = parents[row]) path.Insert(0, row);
        return [.. path];
    }

    [Fact]
    public void AWindowsTreeTellsEachRowsDepthAndTheRowsItSees()
    {
        // Two windows of six: 0-1-2 with 3 after 1 and 4 after 3, 5 after the anchor; and a chain.
        var tree = new StandardDecoderModel.WindowTree(6, [-1, 0, 1, 1, 3, 0, -1, 0, 1, 2, 3, 4]);
        Assert.Equal([0, 1, 2, 2, 3, 1], Enumerable.Range(0, 6).Select(r => tree.Depth(0, r)));
        Assert.Equal([0b1UL, 0b11, 0b111, 0b1011, 0b11011, 0b100001], Enumerable.Range(0, 6).Select(r => tree.Sees(0, r)));
        Assert.Equal([0, 1, 2, 3, 4, 5], Enumerable.Range(0, 6).Select(r => tree.Depth(1, r)));
        Assert.Equal([0b1UL, 0b11, 0b111, 0b1111, 0b11111, 0b111111], Enumerable.Range(0, 6).Select(r => tree.Sees(1, r)));
        var wide = new StandardDecoderModel.WindowTree(64, [-1, .. Enumerable.Range(0, 63)]);
        Assert.Equal((63, ulong.MaxValue), (wide.Depth(0, 63), wide.Sees(0, 63)));
        Assert.Throws<ArgumentException>(() => new StandardDecoderModel.WindowTree(3, [-1, 1, 0]));        // follows itself
        Assert.Throws<ArgumentException>(() => new StandardDecoderModel.WindowTree(3, [0, 0, 1]));         // the anchor follows nothing
        Assert.Throws<ArgumentException>(() => new StandardDecoderModel.WindowTree(3, [-1, -1, 1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new StandardDecoderModel.WindowTree(65, new int[65]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new StandardDecoderModel.WindowTree(4, new int[6]));
    }

    /// <summary>
    /// Windows of random trees over one request or several, each keeping a random path. A kept row's logits are those of the row in the
    /// chain of its path, on a model that has only seen chains; so the caches after every commit hold what the chain's do, moved rows too,
    /// past the sliding windows' rings and the caches' window buckets.
    /// </summary>
    [Theory]
    [InlineData(Muse, KvCacheDtype.F16, 1, 0)]
    [InlineData(Muse, KvCacheDtype.F32, 1, 0)]
    [InlineData(Muse, KvCacheDtype.F16, 3, 0)]
    [InlineData(Muse, KvCacheDtype.F16, 1, 32)]     // (rings of 32 rows a step and an 8-row window: 48 cells, passed twice)
    [InlineData(Muse, KvCacheDtype.F32, 2, 32)]
    [InlineData(Nemo, KvCacheDtype.F16, 1, 0)]
    [InlineData(Nemo, KvCacheDtype.F32, 3, 0)]
    [InlineData(NemoEveryPick, KvCacheDtype.F16, 3, 0)]
    [InlineData(Muse, KvCacheDtype.F16, 2, 32, true)]
    [InlineData(Muse, KvCacheDtype.F32, 1, 0, true)]
    [InlineData(Nemo, KvCacheDtype.F16, 2, 0, true)]
    public void ATreesRowsAreTheRowsOfTheChainsItHolds(string family, KvCacheDtype dtype, int sequences, int ringStep, bool byProgram = false)
        => TreesRowsAreChains(TestGates.PinnedGgmlBackend, family, dtype, sequences, ringStep, byProgram);

    [CudaTheory]
    [InlineData(Muse, KvCacheDtype.F16, 1, 0)]
    [InlineData(Muse, KvCacheDtype.F16, 3, 32)]
    [InlineData(Muse, KvCacheDtype.F32, 2, 32)]
    public void ATreesRowsAreTheRowsOfTheChainsItHoldsOnCuda(string family, KvCacheDtype dtype, int sequences, int ringStep)
        => TreesRowsAreChains(BackendType.Cuda, family, dtype, sequences, ringStep, byProgram: false);

    private void TreesRowsAreChains(BackendType backend, string family, KvCacheDtype dtype, int sequences, int ringStep, bool byProgram)
    {
        // A branch's row sums the cells it attends in another order than its chain's: 1e-3 off, up to 3e-3 on ggml_cuda, where Glimmer rounds its
        // activations to INT8 (an RTX PRO 6000), and up to 7e-3 in the halves of ggml_vulkan (Mesa's software driver). A row that sees another branch is
        // 0.3 off and more. The small Mistral 5 that picks its experts makes a thousandfold of the products' rounding on the GPUs beside Metal's
        // (NemoChonkSyntheticModelBuilder.EveryPick).
        double bound = backend switch { BackendType.GgmlVulkan => 2e-2, BackendType.GgmlCuda => 6e-3, _ => 2e-3 };
        if (family == Nemo && backend is not (BackendType.GgmlMetal or BackendType.GgmlCpu)) family = NemoEveryPick;
        KvCacheDtypeConfig.RestoreForTests(dtype, true);
        if (ringStep > 0) StandardDecoderModel.RingGeometryForTests.Value = (ringStep, 16);
        using StandardDecoderModel branching = Create(family, backend).WithNarrowWindows(backend), chain = Create(family, backend).WithNarrowWindows(backend);
        branching.HostRowMovesRefusedForTests = byProgram;
        IBatchedSpeculativeTarget trees = branching, chains = chain;
        string[] ids = [.. Enumerable.Range(0, sequences).Select(s => "r" + s)];
        int[] at = [.. ids.Select((_, s) => 21 + 9 * s)];
        for (int s = 0; s < sequences; s++)
            foreach (StandardDecoderModel model in new[] { branching, chain })
            {
                model.EnsureSequenceSlot(ids[s], 512);
                Assert.True(model.TryForwardUnified([ids[s]], [Text(at[s], s)], [0], new float[1][]));
            }
        int vocab = branching.Config.VocabSize, most = trees.BatchedSpecWindow(sequences), rounds = 36;
        var random = new Random(20261229 + sequences);
        double worst = 0;
        int branched = 0;
        for (int round = 0; round < rounds; round++)
        {
            int window = new[] { most, Math.Min(8, most), Math.Min(9, most), 3, most, 5 }[round % 6], rows = sequences * window;
            var tokens = new int[rows];
            var line = new int[rows];
            var parents = new int[rows];
            var paths = new int[sequences][];
            var kept = new int[sequences];
            for (int s = 0; s < sequences; s++)
            {
                int[] own = Parents(random, window, unused: round % 4 == 1 ? 2 : 0);
                for (int r = 0; r < window; r++)
                {
                    parents[s * window + r] = own[r];
                    line[s * window + r] = tokens[s * window + r] = 5 + random.Next(230);
                }
                paths[s] = PathTo(own, random.Next(window));
                for (int d = 0; d < paths[s].Length; d++) line[s * window + d + 1] = tokens[s * window + paths[s][d]];
                kept[s] = paths[s].Length + 1;
            }
            float[] scratch = null;
            Assert.True(trees.TryBatchedSpecVerifyTree(ids, at, window, tokens, parents, null, null, ref scratch, 0, out float[] logits), $"round {round}: {window} rows declined");
            var expected = new float[rows * vocab];
            Assert.True(chains.TryBatchedSpecVerifyLogits(ids, at, window, line, expected, null));
            for (int s = 0; s < sequences; s++)
                for (int d = 0; d <= paths[s].Length; d++)
                {
                    int row = s * window + (d == 0 ? 0 : paths[s][d - 1]);
                    double apart = Difference(expected.AsSpan((s * window + d) * vocab, vocab), logits.AsSpan(row * vocab, vocab));
                    Assert.True(apart < bound, $"round {round}, {window} rows at {at[s]}: row {row - s * window} at depth {d} is {apart:E2} from the chain's");
                    worst = Math.Max(worst, apart);
                }
            if (paths.Any(path => path.Where((row, d) => row != d + 1).Any())) branched++;
            trees.CommitBatchedSpecVerifyTree(ids, at, kept, paths);
            chains.CommitBatchedSpecVerify(ids, at, kept);
            for (int s = 0; s < sequences; s++)
            {
                at[s] += kept[s];
                Assert.Equal(at[s], branching.SlotLengthForTests(ids[s]));
            }
        }
        output.WriteLine($"{family} {dtype} on {backend}, {sequences} sequences to {string.Join(' ', at)} tokens: kept rows within {worst:E2} of the chains'; " +
            $"{branched} of {rounds} commits moved rows, {branching.WindowAdvances} windows ran as a kept step, {chain.WindowAdvances} of the chains'");
        Assert.Equal(rounds, branching.TreeVerifySteps);
        Assert.True(branched > rounds / 3 && branching.TreeRowMoves >= branched, $"{branched} branches, {branching.TreeRowMoves} moves");
        Assert.Equal(byProgram || backend is BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.Cuda ? branching.TreeRowMoves : 0, branching.RowMovePrograms);
        // (A step moves on within its caches' window buckets, a tree's like a chain's.)
        Assert.True(branching.WindowAdvances >= chain.WindowAdvances - 1 && chain.WindowAdvances > 0, $"{branching.WindowAdvances} advances, {chain.WindowAdvances} of the chains'");
    }

    /// <summary>
    /// The commit of a branch leaves the drafter's ring as the commit of its chain does: where the verify wrote its rows there (they are
    /// moved with the trunk's), and where it returned their features (the kept path's are written).
    /// </summary>
    [Theory]
    [InlineData(Muse, 80, false)]
    [InlineData(Muse, 16, false)]
    [InlineData(Muse, 16, true)]
    [InlineData(Nemo, 80, false)]
    [InlineData(Nemo, 16, true)]
    [InlineData(Muse, 16, false, true)]
    [InlineData(Nemo, 80, false, true)]
    public void ABranchLeavesTheDraftersRingAsItsChainDoes(string family, int slidingWindow, bool fromFeatures, bool byProgram = false)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using StandardDecoderModel branching = Create(family, TestGates.PinnedGgmlBackend, slidingWindow), chain = Create(family, TestGates.PinnedGgmlBackend, slidingWindow);
        branching.HostRowMovesRefusedForTests = byProgram;
        IBatchedSpeculativeTarget trees = branching, chains = chain;
        int[] prompt = Text(30);
        int vocab = branching.Config.VocabSize, at = prompt.Length;
        Assert.Equal(trees.BatchedSpecWindow(1), trees.BatchedSpecTreeWindow(1));
        foreach (StandardDecoderModel model in new[] { branching, chain })
        {
            model.VerifyFollowWritesFromFeaturesForTests = fromFeatures;
            model.EnsureSequenceSlot("a", 512);
            Assert.True(model.TryForwardUnified(["a"], [prompt], [0], new float[1][]));
        }
        Assert.True(trees.BatchedSpecVerifyKeepsDrafter);
        var random = new Random(3);
        double worst = 0;
        int window = 7, moved = 0;
        for (int round = 0; round < 40; round++)
        {
            int[] tokens = [.. Enumerable.Range(0, window).Select(_ => 5 + random.Next(230))], parents = Parents(random, window, unused: 0);
            int[] path = PathTo(parents, random.Next(window)), line = (int[])tokens.Clone();
            for (int d = 0; d < path.Length; d++) line[d + 1] = tokens[path[d]];
            float[] scratch = null;
            Assert.True(trees.TryBatchedSpecVerifyTree(["a"], [at], window, tokens, parents, new int[window], null, ref scratch, 0, out _));
            Assert.True(chains.TryBatchedSpecVerify(["a"], [at], window, line, new int[window], null));
            trees.CommitBatchedSpecVerifyTree(["a"], [at], [path.Length + 1], [path]);
            chains.CommitBatchedSpecVerify(["a"], [at], [path.Length + 1]);
            at += path.Length + 1;
            if (path.Where((row, d) => row != d + 1).Any()) moved++;
            Assert.Equal(chain.DFlashRingRunForTests("a"), branching.DFlashRingRunForTests("a"));
            for (int layer = 0; layer < 2; layer++)
            {
                var (k, v) = branching.DFlashRingContextForTests("a", layer, out int first);
                var (chainK, chainV) = chain.DFlashRingContextForTests("a", layer, out int chainFirst);
                Assert.Equal(chainFirst, first);
                // The rows a block can attend: the sliding window behind the frontier. (Rows that were not kept stand in the cells of
                // positions nearly a ring's length behind it, which no window reaches.)
                int held = at - first, unread = Math.Max(0, held - slidingWindow) * (k.Length / held);
                worst = Math.Max(worst, Math.Max(Difference(chainK.AsSpan(unread), k.AsSpan(unread)), Difference(chainV.AsSpan(unread), v.AsSpan(unread))));
            }
        }
        output.WriteLine($"{family} on {TestGates.PinnedGgmlBackend}, sliding window {slidingWindow}{(fromFeatures ? ", from features" : "")}: ring rows within {worst:E2} of the chains', {moved} of 40 commits moved rows");
        Assert.True(moved > 8 && branching.TreeRowMoves == moved, $"{moved} branches, {branching.TreeRowMoves} moves");
        Assert.Equal(fromFeatures ? 0 : 40, branching.VerifyFollows);
        Assert.True(worst < 2e-3, $"{worst:E2}");
    }

    /// <summary>Requests propose branches where they were measured to gain: Glimmer's on ggml_metal, ggml_cpu and ggml_cuda, Mistral 5's where a kernel
    /// passes its states along a tree. Elsewhere they propose chains.</summary>
    [Theory]
    [InlineData(Muse)]
    [InlineData(Nemo)]
    public void RequestsProposeBranchesWhereTheyGain(string family)
        => ProposesBranches(TestGates.PinnedGgmlBackend, family, TestGates.PinnedGgmlBackend != BackendType.GgmlVulkan);

    [CudaTheory]
    [InlineData(Muse)]
    public void RequestsProposeChainsOnCuda(string family) => ProposesBranches(BackendType.Cuda, family, measured: false);

    private void ProposesBranches(BackendType backend, string family, bool measured)
    {
        using StandardDecoderModel model = Create(family, backend, slidingWindow: 16);
        model.BranchesForTests = false;
        bool branches = measured && (family == Muse || model.GraphExecutorForTests.Capabilities.BranchingDeltaProducts);
        IBatchedSpeculativeTarget target = model;
        Assert.True(target.BatchedSpecWindow(1) > 1);
        Assert.Equal(branches ? target.BatchedSpecWindow(1) : 0, target.BatchedSpecTreeWindow(1));
    }

    /// <summary>Decode steps that give every row the bits it has alone verify chains: a branch's row sums the cells it attends in another order.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Muse)]
    [InlineData(Nemo)]
    public void RowInvariantStepsVerifyChains(string family)
    {
        using StandardDecoderModel model = Create(family, BackendType.GgmlCuda, slidingWindow: 16);
        IBatchedSpeculativeTarget target = model;
        using (RowInvariantGgmlCuda.Off()) Assert.Equal(target.BatchedSpecWindow(1), target.BatchedSpecTreeWindow(1));
        using (RowInvariantGgmlCuda.On()) Assert.Equal(0, target.BatchedSpecTreeWindow(1));
        using (RowInvariantGgmlCuda.Off()) Assert.True(target.BatchedSpecTreeWindow(1) > 1);
    }

    /// <summary>
    /// Through the engine, with a drafter that knows the reply but not always as its first candidate: the proposals branch, replies leave
    /// the main chain, and each is plain decoding's, over the sliding windows' rings and the drafter's. A request alone, and three together.
    /// (Of Mistral 5 the model that picks every expert: <see cref="NemoChonkSyntheticModelBuilder.EveryPick"/>.)
    /// </summary>
    [Theory]
    [InlineData(Muse, KvCacheDtype.F16)]
    [InlineData(Muse, KvCacheDtype.F32)]
    [InlineData(NemoEveryPick, KvCacheDtype.F16)]
    public Task ARequestWhoseProposalsBranchDecodesAsPlainDecodingDoes(string family, KvCacheDtype dtype)
        => BranchingRequestsArePlainDecodings(TestGates.PinnedGgmlBackend, family, dtype);

    [CudaTheory]
    [InlineData(Muse, KvCacheDtype.F16)]
    public Task ARequestWhoseProposalsBranchDecodesAsPlainDecodingDoesOnCuda(string family, KvCacheDtype dtype)
        => BranchingRequestsArePlainDecodings(BackendType.Cuda, family, dtype);

    private async Task BranchingRequestsArePlainDecodings(BackendType backend, string family, KvCacheDtype dtype)
    {
        KvCacheDtypeConfig.RestoreForTests(dtype, true);
        StandardDecoderModel.RingGeometryForTests.Value = (32, 16);
        const int maxNew = 150;
        float[] chances = [.55f, .25f, .15f, .05f];
        int[][] prompts = [Text(40), Text(33, 1), Text(47, 2)];
        var texts = new List<List<int>>();
        foreach (int[] prompt in prompts)
        {
            var text = new List<int>(prompt);
            using StandardDecoderModel model = Create(family, backend, slidingWindow: 16);
            float[] logits = model.ForwardPrompt(prompt);
            for (int i = 0; i < maxNew + 20; i++)
            {
                text.Add(Array.IndexOf(logits, logits.Max()));
                logits = model.Forward([text[^1]]);
            }
            texts.Add(text);
        }
        var records = new List<BatchedVerifyRecord>();
        var served = new List<SequenceState>();
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() =>
            {
                StandardDecoderModel model = Create(family, backend, slidingWindow: 16);
                var table = new SpeculationCostTable { Identity = "test", PlainMicros = 10_000 };
                for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++) table.StepMicros[rows] = 10_000 + 400 * (rows - 1);
                table.DraftMicros[1] = 500;
                model.SpecCostTableForTests = table;
                model.LatticeForTests = Lattice;
                return model;
            }, new SpeculationOptions { Enabled = true, LookupDisabledForTests = true }, $"{family}: branching proposals, {dtype} on {backend}", maxNew,
            prompts, nearTie: backend == BackendType.GgmlCpu ? 1e-3 : 5e-2, log: output.WriteLine, governed: true, verifyObserver: records.Add, served: served,
            throughLengthLimit: true);
        foreach (int together in new[] { 1, prompts.Length }.Distinct())
        {
            List<BatchedVerifyRecord> steps = records.FindAll(r => r.Kept.Length == together);
            int branched = steps.Count(r => r.Parents != null), left = steps.Count(r => r.Paths != null);
            output.WriteLine($"{family} {dtype} on {backend}, {together} together: {branched} of {steps.Count} windows branched, {left} left the main chain; " +
                $"{steps.Average(r => r.Kept.Average()):F2} tokens a request and step, {steps.Max(r => r.Window * r.Ids.Length)} rows at most");
            Assert.True(branched > 20 && left > 8, $"{together} together: {branched} windows branched, {left} left the main chain");
        }
        Assert.All(served, seq => Assert.True(seq.SpecStats.TreeSteps > 10, $"{seq.SpecStats.TreeSteps} tree steps"));

        // Four candidates a position, the reply's own first, second or third among them, or none of them. (The reply is the one that has the anchor there.)
        DraftLattice Lattice(int anchor, int position, int width)
        {
            List<int> text = texts.Find(t => position < t.Count && t[position] == anchor) ?? texts[0];
            var tokens = new int[width * 4];
            var scores = new float[width * 4];
            for (int e = 0; e < width; e++)
            {
                int at = position + 1 + e, own = at < text.Count ? text[at] : 5;
                for (int c = 0; c < 4; c++) (tokens[e * 4 + c], scores[e * 4 + c]) = ((own + 1 + c * 3) % 250, MathF.Log(chances[c]));
                int rank = new[] { 0, 0, 1, 0, 2, 1, 0, 3 }[(at * 5 + at / 7) % 8];
                if (rank < 3) tokens[e * 4 + rank] = own;
            }
            return new DraftLattice(width, 4, tokens, scores, null, null);
        }
    }

    /// <summary>
    /// The recurrent states behind a window are the same however its commit is made: by a program for each request, by the executor's own
    /// call for all of them, or by that left queued, which the next window's verify then runs behind (the device is held up ahead of it
    /// here). Windows of one row, chains and branches, of requests that keep different numbers of rows.
    /// </summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.DeltaNets)]
    [InlineData(1)]
    [InlineData(3)]
    public void AWindowsCommitIsTheSameHoweverItIsMade(int sequences)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        var executor = GgmlGraphExecutor.For(GgmlBackendType.Metal);
        List<float[]> programs = Run("programs"), waited = Run("waited"), queued = Run("queued");
        for (int i = 0; i < programs.Count; i++)
        {
            Assert.True(programs[i].AsSpan().SequenceEqual(waited[i]), $"round {i}: the executor's commit");
            Assert.True(programs[i].AsSpan().SequenceEqual(queued[i]), $"round {i}: the queued commit");
        }

        List<float[]> Run(string how)
        {
            using var model = (NemoChonkRuntimeModel)Create(Nemo, TestGates.PinnedGgmlBackend);
            model.CommitProgramsForTests = how == "programs";
            model.QueuedCommitsDisabledForTests = how == "waited";
            IBatchedSpeculativeTarget trees = model;
            string[] ids = [.. Enumerable.Range(0, sequences).Select(s => "r" + s)];
            int[] at = [.. ids.Select((_, s) => 17 + 5 * s)];
            for (int s = 0; s < sequences; s++)
            {
                model.EnsureSequenceSlot(ids[s], 512);
                Assert.True(model.TryForwardUnified([ids[s]], [Text(at[s], s)], [0], new float[1][]));
            }
            var random = new Random(11);
            List<float[]> rows = [];
            (long commits, long runs) = (executor.DeltaProductCommits, GgmlBasicOps.QueuedRunCounters().Queued);
            const int rounds = 18;
            GgmlBasicOps.DelayQueuedRunsForTests(how == "queued" ? 4 : 0);
            try
            {
                for (int round = 0; round < rounds; round++)
                {
                    int window = 2 + round % 6, count = sequences * window;
                    int[] tokens = [.. Enumerable.Range(0, count).Select(_ => 5 + random.Next(230))];
                    int[] parents = [.. ids.SelectMany(_ => round % 3 == 0 ? [.. Enumerable.Range(-1, window)] : Parents(random, window, unused: 0))];
                    int[][] paths = [.. ids.Select((_, s) => PathTo(parents[(s * window)..((s + 1) * window)], random.Next(window)))];
                    float[] scratch = null;
                    Assert.True(trees.TryBatchedSpecVerifyTree(ids, at, window, tokens, parents, null, null, ref scratch, 0, out float[] logits));
                    rows.Add((float[])logits.Clone());
                    trees.CommitBatchedSpecVerifyTree(ids, at, [.. paths.Select(path => path.Length + 1)], paths);
                    for (int s = 0; s < sequences; s++) at[s] += paths[s].Length + 1;
                }
            }
            finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
            Assert.Equal(how == "programs" ? 0 : rounds, executor.DeltaProductCommits - commits);
            Assert.Equal(how == "queued" ? rounds : 0, GgmlBasicOps.QueuedRunCounters().Queued - runs);
            return rows;
        }
    }

    /// <summary>A kept step refilled with the next window's tree is the step traced for it, bit for bit, the greedy ids it takes on the
    /// device too.</summary>
    [Theory]
    [InlineData(Muse, 1, 32)]
    [InlineData(Muse, 2, 0)]
    [InlineData(Nemo, 1, 0)]
    [InlineData(NemoEveryPick, 2, 0)]
    public void ATreesKeptStepIsTheStepTracedForIt(string family, int sequences, int ringStep)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        if (ringStep > 0) StandardDecoderModel.RingGeometryForTests.Value = (ringStep, 16);
        (List<float[]> traced, int none) = Run(advance: false);
        (List<float[]> kept, int advances) = Run(advance: true);
        Assert.Equal(0, none);
        Assert.True(advances > (sequences == 1 ? 12 : 2), $"{advances} advances");
        for (int i = 0; i < traced.Count; i++) Assert.True(traced[i].AsSpan().SequenceEqual(kept[i]), $"result {i} of {traced.Count} differs");

        (List<float[]> Rows, int Advances) Run(bool advance)
        {
            using StandardDecoderModel model = Create(family, TestGates.PinnedGgmlBackend);
            model.DecodeAdvanceDisabled = !advance;
            IBatchedSpeculativeTarget trees = model;
            string[] ids = [.. Enumerable.Range(0, sequences).Select(s => "r" + s)];
            int[] at = [.. ids.Select((_, s) => 17 + 5 * s)];
            for (int s = 0; s < sequences; s++)
            {
                model.EnsureSequenceSlot(ids[s], 512);
                Assert.True(model.TryForwardUnified([ids[s]], [Text(at[s], s)], [0], new float[1][]));
            }
            var random = new Random(7);
            List<float[]> rows = [];
            for (int round = 0; round < 24; round++)
            {
                int window = round % 2 == 0 ? 5 : trees.BatchedSpecWindow(sequences), count = sequences * window;
                int[] tokens = [.. Enumerable.Range(0, count).Select(_ => 5 + random.Next(230))];
                int[] parents = [.. ids.SelectMany(_ => Parents(random, window, unused: 0))];
                int[][] paths = [.. ids.Select((_, s) => PathTo(parents[(s * window)..((s + 1) * window)], random.Next(window)))];
                float[] scratch = null;
                int[] drawn = round % 3 == 2 ? new int[count] : null;
                Assert.True(trees.TryBatchedSpecVerifyTree(ids, at, window, tokens, parents, drawn, null, ref scratch, 0, out float[] logits));
                rows.Add(drawn != null ? Array.ConvertAll(drawn, id => (float)id) : (float[])logits.Clone());
                trees.CommitBatchedSpecVerifyTree(ids, at, [.. paths.Select(path => path.Length + 1)], paths);
                for (int s = 0; s < sequences; s++) at[s] += paths[s].Length + 1;
            }
            return (rows, model.WindowAdvances);
        }
    }
}
