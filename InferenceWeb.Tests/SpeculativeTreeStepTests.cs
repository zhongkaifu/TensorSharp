// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Proposals that branch (DraftTree) in the unified speculative step: how a tree grows out of a drafter's lattice, what the policy learns
// from one, and that a step which verifies trees emits the stream plain decoding emits, greedy or sampled, from fewer steps than chains.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public partial class SpeculativeExecutionTests
{
    /// <summary>
    /// A trunk whose next token depends on every token before it, and a block drafter that knows the trunk's distribution with some noise:
    /// a row that saw another text than its own path draws other tokens. The step's caches are the texts themselves: a verify answers from
    /// the text its rows follow, a commit writes the kept rows' tokens.
    /// </summary>
    private sealed class FakeBranchingModel : FakeBatchedSpeculativeModel, IBatchedSpeculativeTarget, IDraftHead
    {
        private readonly Dictionary<string, List<int>> _texts = new(StringComparer.Ordinal);
        private string _bound = "";
        private int[] _verified = [];

        /// <summary>Candidates a position of the drafter's lattice, the noise on its scores, and whether it hands lattices over.</summary>
        public int Candidates { get; set; } = 6;
        public double Noise { get; set; } = 1.5;
        public bool HandsOverLattices { get; set; } = true;
        public int TreeRows { get; set; } = 16;
        public bool DraftsTogether { get; set; }
        public int TreeVerifies { get; private set; }
        public int BranchCommits { get; private set; }
        public int Lattices { get; private set; }

        public FakeBranchingModel()
        {
            (ResumesAfterGap, ExactVerifyWindow, CostsMeasured, SupportsBatchedSpecLogits) = (true, true, true, true);
            (PrefillSelfCatchUp, CarryOnDevice, BlockDraftSize, SoloVerifyRows) = (true, true, 8, 16);
            (VerifyCost, VerifyRowCost, PlainCost, BlockDraftCost) = (YieldStep, 3_000, YieldStep, 2_000);
        }

        public void Begin(string id, IEnumerable<int> text)
        {
            _texts[id] = [.. text];
            Start(id, _texts[id].Count);
        }

        public IReadOnlyList<int> Text(string id) => _texts[id];

        private static ulong Mix(ulong x)
        {
            x += 0x9E3779B97F4A7C15UL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
            return x ^ (x >> 31);
        }

        private static ulong Hash(IEnumerable<int> text)
        {
            ulong h = 1469598103934665603UL;
            foreach (int token in text) h = Mix(h ^ (uint)(token + 1));
            return h;
        }

        private static double Normal(ulong seed)
        {
            double sum = 0;
            for (int i = 0; i < 6; i++) sum += Mix(seed + (ulong)i * 977) / (double)ulong.MaxValue;
            return (sum - 3) * Math.Sqrt(2);
        }

        /// <summary>The next token's logits after <paramref name="text"/>: one token in two likelier than all others together.</summary>
        public static void NextLogits(IEnumerable<int> text, Span<float> into)
        {
            ulong h = Hash(text);
            for (int v = 0; v < VocabSize; v++) into[v] = (float)(5 * Normal(h ^ ((ulong)(v + 1) << 40)));
        }

        // ---- the trunk ----
        public new int BatchedSpecWindow(int sequences) => 16;
        public int BatchedSpecTreeWindow(int sequences) => HandsOverLattices ? TreeRows : 0;

        private void Rows(IReadOnlyList<string> ids, int[] positions, int window, int[] tokens, int[] parents, Action<int, float[]> row)
        {
            var logits = new float[VocabSize];
            for (int i = 0; i < ids.Count; i++)
            {
                List<int> text = _texts[ids[i]];
                if (text.Count != positions[i]) ProtocolViolations.Add($"{ids[i]} verified at {positions[i]}, its text ends at {text.Count}");
                for (int r = 0; r < window; r++)
                {
                    var path = new List<int>();
                    for (int at = r; at >= 0; at = parents == null ? at - 1 : parents[i * window + at])
                    {
                        path.Insert(0, tokens[i * window + at]);
                        if (parents != null && parents[i * window + at] >= at) throw new InvalidOperationException("a row follows a later one");
                    }
                    NextLogits(text.Concat(path), logits);
                    row(i * window + r, logits);
                }
            }
            _verified = (int[])tokens.Clone();
        }

        private bool Verify(IReadOnlyList<string> ids, int[] positions, int window, int[] tokens, int[] parents, int[] drawn, float[] logits)
        {
            Clock?.Advance(VerifyCost + VerifyRowCost * (window - 1) * ids.Count);
            Rows(ids, positions, window, tokens, parents, (row, values) =>
            {
                if (drawn != null) drawn[row] = Argmax(values);
                if (logits != null) values.CopyTo(logits, row * VocabSize);
            });
            return true;
        }

        bool IBatchedSpeculativeTarget.TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens, int[] drawn,
            float[] features, int reservedRows) => Verify(requestIds, positions, window, tokens, null, drawn, null);

        public new bool TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens, int[] drawn, float[] features)
            => Verify(requestIds, positions, window, tokens, null, drawn, null);

        public new bool TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens, float[] logits,
            float[] features) => Verify(requestIds, positions, window, tokens, null, null, logits);

        public bool TryBatchedSpecVerifyTree(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens, int[] parents,
            int[] drawn, float[] features, ref float[] scratch, long scratchLength, out float[] logits)
        {
            TreeVerifies++;
            logits = drawn == null ? scratch = scratch?.Length >= scratchLength ? scratch : new float[scratchLength] : null;
            return Verify(requestIds, positions, window, tokens, parents, drawn, logits);
        }

        public new void CommitBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int[] kept)
            => Commit(requestIds, positions, kept, null);

        public void CommitBatchedSpecVerifyTree(IReadOnlyList<string> requestIds, int[] positions, int[] kept, int[][] paths)
        {
            BranchCommits++;
            Commit(requestIds, positions, kept, paths);
        }

        private void Commit(IReadOnlyList<string> ids, int[] positions, int[] kept, int[][] paths)
        {
            int window = _verified.Length / ids.Count;
            for (int i = 0; i < ids.Count; i++)
            {
                if (paths?[i] != null && paths[i].Length != kept[i] - 1) ProtocolViolations.Add($"{ids[i]} keeps {kept[i]} rows by a path of {paths[i].Length}");
                for (int d = 0; d < kept[i]; d++)
                    _texts[ids[i]].Add(_verified[i * window + (d == 0 || paths?[i] == null ? d : paths[i][d - 1])]);
            }
            base.CommitBatchedSpecVerify(ids, positions, kept);
        }

        // ---- the drafter ----
        public new void BindDraftState(string requestId) => _bound = requestId;
        public int BatchDraftBlockWidth => DraftsTogether ? BlockDraftSize : 0;

        /// <summary>The trunk's own scores with noise on them, along the drafter's likeliest path to each candidate.</summary>
        private DraftLattice Lattice(string id, int anchor, int width)
        {
            Lattices++;
            int k = Candidates;
            var tokens = new int[width * k];
            var unary = new float[width * k];
            var first = new float[k];
            var transitions = new float[Math.Max(0, width - 1) * k * k];
            var logits = new float[VocabSize];
            int[] text = [.. _texts[id], anchor];
            void Guess(IEnumerable<int> after, Span<float> into)
            {
                NextLogits(after, into);
                ulong h = Hash(after) ^ 0x5bd1e995;
                for (int v = 0; v < VocabSize; v++) into[v] += (float)(Noise * Normal(h + (ulong)v * 131));
            }
            int[][] paths = [[]];
            for (int e = 0; e < width; e++)
            {
                // Candidates: the best after each of the two likeliest paths so far, then the next best after the first.
                var picks = new List<int>();
                var after = new float[paths.Length][];
                for (int j = 0; j < paths.Length; j++) Guess(text.Concat(paths[j]), after[j] = new float[VocabSize]);
                for (int n = 0; picks.Count < k; n++)
                    for (int j = 0; j < Math.Min(2, paths.Length) && picks.Count < k; j++)
                    {
                        int token = Enumerable.Range(0, VocabSize).OrderByDescending(v => after[j][v]).ElementAt(n);
                        if (!picks.Contains(token)) picks.Add(token);
                    }
                var next = new (int[] Path, float Score)[k];
                for (int c = 0; c < k; c++)
                {
                    tokens[e * k + c] = picks[c];
                    if (e == 0) first[c] = after[0][picks[c]];
                    else for (int j = 0; j < k; j++) transitions[((e - 1) * k + j) * k + c] = after[j][picks[c]];
                    int from = e == 0 ? 0 : Enumerable.Range(0, k).MaxBy(j => after[j][picks[c]]);
                    next[c] = ([.. paths[from], picks[c]], after[from][picks[c]]);
                }
                paths = [.. next.Select(p => p.Path)];
            }
            return new DraftLattice(width, k, tokens, unary, first, transitions);
        }

        public DraftLattice DraftBlockLattice(int lastToken, float[] hPrev, int position, int width)
        {
            Clock?.Advance(BlockDraftCost);
            return HandsOverLattices ? Lattice(_bound, lastToken, width) : null;
        }

        int IDraftHead.DraftBlock(int lastToken, float[] hPrev, int position, int[] draftOut, float[] confOut)
        {
            Clock?.Advance(BlockDraftCost);
            return Lattice(_bound, lastToken, Math.Min(BlockDraftSize, draftOut.Length)).Chain(draftOut, confOut);
        }

        public bool TryDraftBatch(IReadOnlyList<string> requestIds, int[] anchors, float[][] carries, int[] positions, int[][] tokensOut, float[][] confOut)
        {
            Clock?.Advance(BlockDraftCost);
            for (int i = 0; i < requestIds.Count; i++) Lattice(requestIds[i], anchors[i], tokensOut[i].Length).Chain(tokensOut[i], confOut[i]);
            return true;
        }

        public bool TryDraftBatchLattices(IReadOnlyList<string> requestIds, int[] anchors, float[][] carries, int[] positions, int width,
            DraftLattice[] latticesOut)
        {
            if (!HandsOverLattices) return false;
            Clock?.Advance(BlockDraftCost);
            for (int i = 0; i < requestIds.Count; i++) latticesOut[i] = Lattice(requestIds[i], anchors[i], width);
            return true;
        }
    }

    private sealed record TreeRun(FakeBranchingModel Model, List<SequenceState> Sequences, List<BatchedVerifyRecord> Records, long Ticks, int Tokens);

    /// <summary><paramref name="steps"/> unified speculative steps over <see cref="FakeBranchingModel"/>; every reply is checked against the
    /// trunk decoding one token at a time with a sampler of its own from the same seed.</summary>
    private static TreeRun RunTreeSteps(SpeculationOptions options, Func<int, SamplingConfig> sampling, int steps, int lanes = 1,
        Action<FakeBranchingModel> configure = null, int maxNew = 4000)
    {
        var clock = new SimulatedClock();
        var model = new FakeBranchingModel { Clock = clock };
        if (lanes > 1) model.MeasuredSequences = [2, 4];
        configure?.Invoke(model);
        var pool = new BlockPool(lanes * 800, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options, StopRepetition = false }, pool);
        var executor = new BatchExecutor(model, pool, scheduler) { Timestamp = clock.Read };
        var records = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = records.Add;
        var work = new List<ScheduledSequenceWork>();
        for (int lane = 0; lane < lanes; lane++)
        {
            int[] prompt = [.. Enumerable.Range(1, 6 + lane)];
            var seq = new SequenceState($"tree-{lane}", [.. prompt], maxNew, BlockSize, sampling(lane));
            foreach (var block in pool.AllocateNew(800)!) seq.BlockTable.AppendBlock(block);
            seq.AdvanceComputedTokens(prompt.Length);
            seq.Status = SequenceStatus.Running;
            seq.PendingDeviceToken = 7 + lane;
            seq.PendingDevicePosition = prompt.Length;
            model.Begin(seq.RequestId, prompt);
            work.Add(new ScheduledSequenceWork(seq, 1, false, false));
        }
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        long t0 = clock.Now;
        for (int i = 0; i < steps; i++)
        {
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!, $"step {i} was declined");
            Assert.All(results, result => Assert.Null(result.Error));
            if (work.Exists(w => w.Sequence.OutputTokens.Count >= maxNew - 40)) break;
        }
        int tokens = 0;
        for (int lane = 0; lane < lanes; lane++)
        {
            SequenceState seq = work[lane].Sequence;
            int[] prompt = [.. Enumerable.Range(1, 6 + lane)];
            SamplingConfig drawn = sampling(lane);
            var plain = new SequenceState("plain", [.. prompt], maxNew, BlockSize, drawn);
            TokenSampler sampler = plain.GetOrCreateSampler();
            var text = new List<int>(prompt);
            var logits = new float[VocabSize];
            for (int t = 0; t < seq.OutputTokens.Count; t++)
            {
                int token = 7 + lane;
                if (t > 0)
                {
                    FakeBranchingModel.NextLogits(text, logits);
                    // (A token that the reasoning budget forces is not drawn, as in the engine's plain steps.)
                    token = sampler.TryGetForcedThinkingToken(plain.OutputTokens, out int forced) ? forced
                        : drawn.Temperature > 0 || drawn.Grammar != null ? sampler.SampleRow(logits, plain.OutputTokens) : Argmax(logits);
                }
                Assert.True(token == seq.OutputTokens[t], $"lane {lane}'s token {t} is {seq.OutputTokens[t]}, plain decoding's {token}");
                plain.AppendOutputToken(token);
                text.Add(token);
            }
            // The cache holds the reply up to its last token, which the next step verifies as its anchor.
            Assert.Equal(prompt.Concat(seq.OutputTokens), model.Text(seq.RequestId));
            tokens += seq.OutputTokens.Count;
        }
        Assert.Empty(model.ProtocolViolations);
        return new TreeRun(model, work.ConvertAll(w => w.Sequence), records, clock.Now - t0, tokens);
    }

    private static SpeculationOptions TreeOptions(bool trees = true) => new()
    {
        Enabled = true, SpeculatorName = SpeculatorRegistry.Block, LookupDisabledForTests = true, TreesDisabledForTests = !trees,
    };

    private static SamplingConfig Sampled(int lane) => new() { Temperature = 1f, TopP = 0.95f, RepetitionPenalty = 1f, StopRepetition = false, Seed = 11 + lane };

    /// <summary>
    /// Requests whose proposals branch emit plain decoding's streams, greedy (rows picked on the device) and sampled (one draw a token, in
    /// the order of the text), alone and together, drafted one by one or in one pass; and they need less time for a token than chains.
    /// </summary>
    [Theory]
    [InlineData(1, false, false)]
    [InlineData(1, true, false)]
    [InlineData(2, false, false)]
    [InlineData(2, true, true)]
    [InlineData(4, false, true)]
    [InlineData(4, true, false)]
    public void TreesEmitPlainDecodingsStreams_InLessTimeThanChains(int lanes, bool sampled, bool together)
    {
        Func<int, SamplingConfig> sampling = sampled ? Sampled : _ => SamplingConfig.Greedy;
        TreeRun trees = RunTreeSteps(TreeOptions(), sampling, 200, lanes, m => m.DraftsTogether = together);
        TreeRun chains = RunTreeSteps(TreeOptions(trees: false), sampling, 200, lanes, m => m.DraftsTogether = together);
        Assert.True(trees.Model.TreeVerifies > 100, $"{trees.Model.TreeVerifies} of 200 windows branched");
        Assert.True(trees.Model.BranchCommits > 20, $"{trees.Model.BranchCommits} commits left the main chain");
        Assert.Equal((0, 0), (chains.Model.TreeVerifies, chains.Model.BranchCommits));
        Assert.All(trees.Sequences, seq => Assert.InRange(seq.SpecStats.TreeSteps, 1, seq.SpecStats.VerifySteps));
        Assert.All(chains.Sequences, seq => Assert.Equal(0, seq.SpecStats.TreeSteps));
        double treeRate = (double)trees.Tokens * YieldStep / trees.Ticks / lanes, chainRate = (double)chains.Tokens * YieldStep / chains.Ticks / lanes;
        Assert.True(treeRate > chainRate * (lanes > 2 ? 1.01 : 1.04), $"{treeRate:F3} tokens a step's time with trees, {chainRate:F3} with chains");
        foreach (BatchedVerifyRecord record in trees.Records.Where(r => r.Parents != null))
        {
            Assert.InRange(record.Window, 2, 16);
            for (int row = 0; row < record.Parents.Length; row++)
                Assert.InRange(record.Parents[row], row % record.Window == 0 ? -1 : 0, Math.Max(-1, row % record.Window - 1));
        }
        // (The observer's record of a request that kept its main chain has no path.)
        Assert.Contains(trees.Records, r => r.Paths != null);
        Assert.All(trees.Records.Where(r => r.Paths != null), r =>
            Assert.All(r.Paths.Select((path, i) => (path, i)).Where(p => p.path != null), p => Assert.Equal(r.Kept[p.i] - 1, p.path.Length)));
    }

    /// <summary>
    /// A drafter that reads the noise of a reply's draws has more of its proposals taken than one that proposes its likeliest tokens, by
    /// chains and by trees, one reply alone and several together; the replies are the same (RunTreeSteps checks each against plain
    /// decoding's).
    /// </summary>
    [Theory]
    [InlineData(1, true, false)]
    [InlineData(1, false, false)]
    [InlineData(2, true, true)]
    [InlineData(2, false, true)]
    [InlineData(4, true, false)]
    public void ProposalsUnderTheDrawsNoiseAreTakenMoreOften(int lanes, bool trees, bool together)
    {
        TreeRun Run(bool noise) => RunTreeSteps(new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.Block, LookupDisabledForTests = true, TreesDisabledForTests = !trees,
            DrawNoiseDisabledForTests = !noise,
        }, Sampled, 200, lanes, m => m.DraftsTogether = together);
        TreeRun under = Run(true), likeliest = Run(false);
        double TokensAStep(TreeRun run) => (double)run.Tokens / run.Records.Count / lanes;
        double Rate(TreeRun run) => (double)run.Tokens / run.Ticks;
        Assert.True(TokensAStep(under) > 1.04 * TokensAStep(likeliest), $"{TokensAStep(under):F2} tokens a step, {TokensAStep(likeliest):F2} without the noise");
        Assert.True(Rate(under) > 1.04 * Rate(likeliest), $"{Rate(under) / Rate(likeliest):F3} of the speed without the noise");
    }

    /// <summary>A reply that samples, whose reasoning runs out of its budget: the tokens that close it are written, not drawn, and what follows them is drawn as in plain
    /// decoding (RunTreeSteps checks it), by chains and by trees.</summary>
    [Theory]
    [InlineData(1, true)]
    [InlineData(1, false)]
    [InlineData(2, true)]
    public void AReplyWhoseReasoningIsClosedIsPlainDecodings(int lanes, bool trees)
    {
        int[] closing = [11, 12, 13, 14];
        SamplingConfig Budgeted(int lane)
        {
            SamplingConfig config = Sampled(lane);
            config.ThinkingBudget = new ThinkingTokenBudget(20 + lane, endTokenId: 3, closingTokenIds: closing);
            return config;
        }
        TreeRun run = RunTreeSteps(TreeOptions(trees), Budgeted, 60, lanes);
        for (int lane = 0; lane < lanes; lane++)
        {
            List<int> reply = [.. run.Sequences[lane].OutputTokens];
            int end = reply.IndexOf(3);
            Assert.True(end >= 0 && reply.Count > end + 40, $"{reply.Count} tokens, the reasoning's end at {end}");
            if (end == 20 + lane + closing.Length) Assert.Equal(closing, reply.Skip(20 + lane).Take(closing.Length));
        }
    }

    /// <summary>A stop token ends a reply on a branch as on a chain, and what follows it is not drawn.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStopOnABranchEndsTheReplyThere(bool sampled)
    {
        Func<int, SamplingConfig> sampling = sampled ? Sampled : _ => SamplingConfig.Greedy;
        TreeRun free = RunTreeSteps(TreeOptions(), sampling, 60);
        // A token that came off the main chain, and nowhere before.
        var reply = free.Sequences[0].OutputTokens;
        int at = 1, stop = -1;
        foreach (BatchedVerifyRecord record in free.Records)
        {
            if (record.Paths?[0] is { } path && record.Kept[0] > 1)
            {
                int off = Array.FindIndex(path, row => row != Array.IndexOf(path, row) + 1);
                int token = record.Tokens[path[off]];
                if (reply.IndexOf(token) == at + off) { (stop, at) = (token, at + off); break; }
            }
            at += record.Kept[0];
        }
        Assert.True(stop >= 0, "no token of a branch came for the first time");
        int[] ended = [.. RunToStop(stop).OutputTokens];
        Assert.Equal(reply.Take(at + 1), ended);

        SequenceState RunToStop(int token)
        {
            var clock = new SimulatedClock();
            var model = new FakeBranchingModel { Clock = clock, EosTokenId = token };
            var pool = new BlockPool(800, BlockSize, BlockSize * 4);
            var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = TreeOptions(), StopRepetition = false }, pool);
            var executor = new BatchExecutor(model, pool, scheduler) { Timestamp = clock.Read };
            var seq = new SequenceState("tree-0", Enumerable.Range(1, 6).ToList(), 4000, BlockSize, sampling(0));
            foreach (var block in pool.AllocateNew(800)!) seq.BlockTable.AppendBlock(block);
            seq.AdvanceComputedTokens(6);
            seq.Status = SequenceStatus.Running;
            (seq.PendingDeviceToken, seq.PendingDevicePosition) = (7, 6);
            model.Begin(seq.RequestId, Enumerable.Range(1, 6));
            var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
            for (int i = 0; i < 60 && !seq.OutputTokens.Contains(token); i++)
                Assert.True((bool)step.Invoke(executor, new object[] { new List<ScheduledSequenceWork> { new(seq, 1, false, false) }, new List<SequenceStepResult>(), false })!);
            Assert.Empty(model.ProtocolViolations);
            return seq;
        }
    }

    /// <summary>A grammar that the reply brings in itself (<see cref="GrammarConstraint.OnDemand"/>: a tool call opens), its marker complete with each of
    /// the reply's first tokens in turn. Rows picked on the device are drawn without it: the proposals past the marker leave the tree, with all that follow
    /// them, on whatever branch they stand, and every later token is drawn under the grammar.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void AGrammarTheReplyBringsInEndsItsBranchesAtTheMarker(int lanes)
    {
        var tokens = new SpeculativeRuntimeChecks.IdTokenizer(new FakeBranchingModel().Config.VocabSize);
        var cache = new GrammarMaskCache(GbnfParser.Parse("root ::= (\"(\" [0-9]* [02468] \")\")*"), GrammarTokenVocabulary.ForTokenizer(tokens));
        List<int>[] free = [.. RunTreeSteps(TreeOptions(), _ => SamplingConfig.Greedy, 30, lanes).Sequences.Select(seq => seq.OutputTokens.ToList())];
        int trees = 0, changed = 0;
        for (int at = 0; at < 14; at++)
        {
            SamplingConfig Config(int lane)
            {
                SamplingConfig config = SamplingConfig.Greedy;
                config.Grammar = GrammarConstraint.OnDemand(Task.FromResult(cache), tokens, [.. free[lane].Take(at + 1).Select(id => tokens.Vocab[id])]);
                return config;
            }
            TreeRun run = RunTreeSteps(TreeOptions(), Config, 30, lanes);
            trees += run.Model.TreeVerifies;
            for (int lane = 0; lane < lanes; lane++)
            {
                List<int> reply = [.. run.Sequences[lane].OutputTokens];
                Assert.Equal(free[lane].Take(at + 1), reply.Take(at + 1));
                Assert.All(reply.Skip(at + 1), id => Assert.Equal(0, id % 2));
                if (!reply.SequenceEqual(free[lane].Take(reply.Count))) changed++;
            }
        }
        Assert.True(trees > 50 && changed > 10 * lanes, $"{trees} trees, {changed} replies changed by the grammar");
    }

    /// <summary><c>--spec-draft</c> bounds the proposals of a step, a tree's as a chain's.</summary>
    [Theory]
    [InlineData(4, 1)]
    [InlineData(4, 2)]
    [InlineData(1, 1)]
    public void AnExplicitDraftLengthBoundsATreesRows(int most, int lanes)
    {
        SpeculationOptions options = TreeOptions() with { MaxDraftTokens = most, MaxDraftTokensExplicit = true };
        TreeRun run = RunTreeSteps(options, _ => SamplingConfig.Greedy, 60, lanes);
        Assert.Equal(1 + most, run.Records.Max(r => r.Window));
        Assert.Equal(most > 1, run.Model.TreeVerifies > 10);
        Assert.InRange(RunTreeSteps(TreeOptions(), _ => SamplingConfig.Greedy, 60, lanes).Records.Max(r => r.Window), 2 + most, 16);
    }

    /// <summary>Chains stay chains: where the trunk or the drafter does not take trees, under an explicit gate, and when they are turned off.</summary>
    [Fact]
    public void WhereTreesAreNotTaken_TheProposalsAreTheDraftersChain()
    {
        foreach (var (options, configure) in new (SpeculationOptions, Action<FakeBranchingModel>)[]
        {
            (TreeOptions(), m => m.TreeRows = 0),
            (TreeOptions(), m => m.HandsOverLattices = false),
            (TreeOptions(trees: false), _ => { }),
            (new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, LookupDisabledForTests = true, MinDraftProb = 0.3f, GovernorDisabledForTests = true }, _ => { }),
        })
        {
            TreeRun run = RunTreeSteps(options, _ => SamplingConfig.Greedy, 60, configure: configure);
            Assert.Equal((0, 0), (run.Model.TreeVerifies, run.Model.BranchCommits));
            Assert.Contains(run.Records, r => r.Window > 2);
        }
    }

    // ---- the lattice and the tree ----

    /// <summary>Two positions of three candidates: after the anchor .6 .3 .1; after candidate 0 .5 .4 .1, after 1 .9 .05 .05, after 2 thirds.</summary>
    private static DraftLattice SmallLattice()
    {
        static float L(double p) => (float)Math.Log(p);
        return new DraftLattice(2, 3, [10, 11, 12, 20, 21, 22], new float[6], [L(.6), L(.3), L(.1)],
            [L(.5), L(.4), L(.1), L(.9), L(.05), L(.05), L(.4), L(.4), L(.4)]);
    }

    [Fact]
    public void ALatticeGivesEachCandidatesChanceAfterTheOneBefore_AndTheChainItsDrafterProposes()
    {
        DraftLattice lattice = SmallLattice();
        var chances = new float[3];
        lattice.Chances(0, 2, chances);
        Assert.Equal([.6, .3, .1], chances.Select(p => Math.Round(p, 5)));
        lattice.Chances(1, 1, chances);
        Assert.Equal([.9, .05, .05], chances.Select(p => Math.Round(p, 5)));
        lattice.Chances(1, 2, chances);
        Assert.All(chances, p => Assert.Equal(1f / 3, p, 5));
        int[] tokens = new int[4];
        float[] confidence = new float[4];
        Assert.Equal(2, lattice.Chain(tokens, confidence));
        Assert.Equal([10, 20], tokens[..2]);
        Assert.Equal([.6, .5], confidence[..2].Select(p => Math.Round(p, 5)));
        Assert.Equal(1, lattice.Chain(tokens.AsSpan(0, 1), confidence));
        // Independent positions, and scores of the candidates' own.
        var plain = new DraftLattice(2, 2, [1, 2, 3, 4], [0f, 0f, 3f, 3f], null, null);
        plain.Chances(1, 1, chances.AsSpan(0, 2));
        Assert.Equal([.5f, .5f], chances[..2]);
        Assert.Throws<ArgumentException>(() => new DraftLattice(2, 3, new int[5], new float[6], null, null));
        Assert.Throws<ArgumentException>(() => new DraftLattice(3, 2, new int[6], new float[6], null, new float[7]));
    }

    [Fact]
    public void ATreeTakesTheProposalsLikeliestToBeReached_ItsMainChainFirst()
    {
        var tree = new DraftTree();
        tree.Grow(SmallLattice(), count: 6, depth: 2, chance: (confidence, _, _) => confidence);
        // Reached: 10 at .6, 10-20 and 11 at .3 (met first), 11-20 at .27, 10-21 at .24, 12 at .1.
        Assert.Equal([.6, .3, .3, .27, .24, .1], Enumerable.Range(0, tree.Count).Select(i => Math.Round(tree.Reach(i), 5)));
        Assert.Equal([10, 11, 20, 20, 21, 12], Enumerable.Range(0, tree.Count).Select(tree.Token));
        Assert.Equal([0, 0, 1, 2, 1, 0], Enumerable.Range(0, tree.Count).Select(tree.Parent));
        Assert.Equal([1, 1, 2, 2, 2, 1], Enumerable.Range(0, tree.Count).Select(tree.Depth));
        Assert.Equal([0, 1, 0, 0, 1, 2], Enumerable.Range(0, tree.Count).Select(tree.Rank));
        // Cut to five: the likeliest child of each row from the anchor on stands in rows 1 and 2, what follows a moved row follows it still.
        tree.Keep(5);
        Assert.Equal([10, 20, 11, 20, 21], Enumerable.Range(0, tree.Count).Select(tree.Token));
        Assert.Equal([0, 1, 0, 3, 1], Enumerable.Range(0, tree.Count).Select(tree.Parent));
        Assert.True(tree.Branches);
        Assert.Equal([1, 2, 3, 4, 5], new[] { tree.Follow(0, 10), tree.Follow(1, 20), tree.Follow(0, 11), tree.Follow(3, 20), tree.Follow(1, 21) });
        Assert.Equal([-1, -1, -1], new[] { tree.Follow(0, 20), tree.Follow(2, 20), tree.Follow(5, 10) });
        Assert.Equal([11, 20], tree.PathTo(3));
        // Without 11 nothing after it stays; without 10 only it.
        tree.Prune(node => tree.Token(node) != 11);
        Assert.Equal([10, 20, 21], Enumerable.Range(0, tree.Count).Select(tree.Token));
        Assert.Equal([0, 1, 1], Enumerable.Range(0, tree.Count).Select(tree.Parent));
        tree.Prune(node => tree.Token(node) != 21);
        Assert.False(tree.Branches);
        tree.Prune(node => tree.Token(node) != 10);
        Assert.Equal(0, tree.Count);
        // A window of two rows is the first proposal alone, whatever was grown; no deeper than asked.
        tree.Grow(SmallLattice(), 6, 1, (confidence, _, _) => confidence);
        Assert.Equal([10, 11, 12], Enumerable.Range(0, tree.Count).Select(tree.Token));
        tree.Keep(1);
        Assert.Equal((1, 10, false), (tree.Count, tree.Token(0), tree.Branches));
    }

    /// <summary>A smaller tree is the first proposals of a larger one, so a window can be cut after it grew.</summary>
    [Fact]
    public void ASmallerTreeIsTheStartOfALargerOne()
    {
        var model = new FakeBranchingModel();
        model.Begin("a", [3, 1, 4]);
        model.BindDraftState("a");
        DraftLattice lattice = model.DraftBlockLattice(5, null, 3, 8);
        var large = new DraftTree();
        large.Grow(lattice, 15, 8, (confidence, depth, rank) => confidence * (rank == 0 ? 1 : 0.8) * (depth > 3 ? 0.9 : 1));
        Assert.Equal(15, large.Count);
        for (int count = 1; count < 15; count++)
        {
            var small = new DraftTree();
            small.Grow(lattice, count, 8, (confidence, depth, rank) => confidence * (rank == 0 ? 1 : 0.8) * (depth > 3 ? 0.9 : 1));
            Assert.Equal(count, small.Count);
            for (int i = 0; i < count; i++)
                Assert.Equal((large.Token(i), large.Parent(i), large.Reach(i)), (small.Token(i), small.Parent(i), small.Reach(i)));
        }
        for (int i = 1; i < 15; i++) Assert.True(large.Reach(i) <= large.Reach(i - 1) && large.Parent(i) <= i);
    }

    // ---- the policy ----

    private static SpeculationYieldPolicy TreePolicy(long rowMicros, long draftMicros = 100)
    {
        var table = new SpeculationCostTable { Identity = "test", PlainMicros = 10_000 };
        for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++) table.StepMicros[rows] = 10_000 + rowMicros * (rows - 1);
        for (int k = 1; k <= 8; k++) table.DraftMicros[k] = draftMicros * k;
        return new SpeculationYieldPolicy { Costs = table };
    }

    /// <summary>What a proposal is worth starts at the drafter's word and follows what was accepted: its slope, its second candidates' and its
    /// later positions' own rates.</summary>
    [Fact]
    public void ThePolicyLearnsAProposalsChanceByItsConfidenceItsRankAndItsDepth()
    {
        SpeculationYieldPolicy policy = TreePolicy(500);
        foreach (float q in new[] { 0.1f, 0.5f, 0.9f }) Assert.Equal(q, policy.NodeChance(q, 1, 0), 3);
        Assert.Equal(policy.NodeChance(0.5f, 1, 0), policy.NodeChance(float.NaN, 1, 0), 6);   // no word of the drafter's: even
        Assert.True(policy.OptimisticNode(0.1f, 1, 0) > policy.NodeChance(0.1f, 1, 0));
        // First candidates come true more often than their drafter says, second ones never.
        var random = new Random(5);
        for (int i = 0; i < 300; i++)
        {
            var tree = new DraftTree();
            tree.Add(1, 0, 0.6f, rank: 0);
            tree.Add(2, 0, 0.3f, rank: 1);
            tree.Add(3, 1, 0.6f, rank: 0);
            int depth = random.Next(100) < 80 ? random.Next(100) < 80 ? 2 : 1 : 0;
            policy.RecordTree(tree, depth == 0 ? [] : depth == 1 ? [1] : [1, 3], cutShort: false);
        }
        Assert.InRange(policy.NodeChance(0.6f, 1, 0), 0.72, 0.88);
        Assert.InRange(policy.NodeChance(0.6f, 2, 0), 0.70, 0.90);
        Assert.InRange(policy.NodeChance(0.3f, 1, 1), 0.0, 0.12);
        // A reply that stopped says nothing of what would have followed.
        double before = policy.NodeChance(0.6f, 1, 0);
        for (int i = 0; i < 20; i++)
        {
            var tree = new DraftTree();
            tree.Add(1, 0, 0.6f, rank: 0);
            policy.RecordTree(tree, [], cutShort: true);
        }
        Assert.InRange(policy.NodeChance(0.6f, 1, 0), before - 0.06, before + 1e-9);
        // Proposals that were not verified make it forget.
        for (int i = 0; i < 400; i++) policy.RecordUnverified(DraftSource.Speculator);
        Assert.Equal(0.3, policy.NodeChance(0.3f, 1, 1), 2);
    }

    /// <summary>
    /// A block is drafted as deep as its trees use it, on a device where each position of the drafter's and each row of the trunk's
    /// costs time: short while a tree spends its rows near the anchor, whole once the text follows the drafter, and short again. A
    /// drafter that takes the same time for every width is always asked for all of it.
    /// </summary>
    [Theory]
    [InlineData(150, 1)]
    [InlineData(150, 2)]
    [InlineData(0, 1)]
    public void ABlockIsDraftedAsDeepAsItsTreesUseIt(long draftMicros, int lanes)
    {
        SpeculationYieldPolicy policy = TreePolicy(1_300, draftMicros);
        for (int k = 1; k <= 15; k++) policy.Costs.DraftMicros[k] = 4_000 + draftMicros * k;
        int step = lanes == 1 ? SpeculationYieldPolicy.SoloStep : lanes;
        const int Width = 4, Positions = 15;
        // Every position's first candidate has this chance, the others share the rest.
        DraftLattice Lattice(double first)
        {
            var candidates = new int[Positions * Width];
            var unary = new float[Positions * Width];
            for (int e = 0; e < Positions; e++)
                for (int c = 0; c < Width; c++)
                    (candidates[e * Width + c], unary[e * Width + c]) = (10 * e + c, (float)Math.Log(c == 0 ? first : (1 - first) / (Width - 1)));
            return new DraftLattice(Positions, Width, candidates, unary, null, null);
        }
        int planned = 0;
        double Mean(double first, int windows)
        {
            DraftLattice lattice = Lattice(first);
            var random = new Random(3);
            var plans = new List<int>();
            for (int i = 0; i < windows; i++)
            {
                planned = policy.PlanTreeTokens(step, Positions);
                var tree = new DraftTree();
                tree.Grow(lattice, 15, planned, policy.NodeChance);
                double expected = 0, worth = 0;
                int best = 1;
                for (int n = 1; n <= tree.Count; n++)
                {
                    expected += tree.Reach(n - 1);
                    double w = expected - (policy.StepCost(step, n + 1) - policy.StepCost(step, 1)) * policy.TokensPerTick(step) / lanes;
                    if (w > worth) (worth, best) = (w, n);
                }
                tree.Keep(best);
                var path = new List<int>();
                for (int row = 0; ;)
                {
                    int next = random.NextDouble() < first ? tree.Follow(row, 10 * path.Count) : -1;
                    if (next < 0) break;
                    path.Add(row = next);
                }
                policy.RecordTree(tree, path, cutShort: false, planned, step);
                policy.RecordStep(step, lanes * (1 + path.Count), 1 + tree.Count, planned, lanes);
                if (i >= windows / 2) plans.Add(planned);
            }
            return plans.Average();
        }
        double doubtful = Mean(0.55, 120), sure = Mean(0.97, 120), again = Mean(0.55, 120);
        if (draftMicros == 0)
        {
            Assert.Equal((15.0, 15.0, 15.0), (doubtful, sure, again));
            return;
        }
        Assert.InRange(doubtful, 1.5, 6.0);
        Assert.InRange(sure, 12.0, 15.0);
        Assert.InRange(again, 1.5, 6.0);
    }

    /// <summary>A tree's window is as wide as its rows are worth: narrow where a row is dear, all of it where rows are nearly free.</summary>
    [Theory]
    [InlineData(1, 20_000, 2.0, 5.0)]
    [InlineData(1, 500, 11.0, 16.0)]
    public void ATreesWindowFollowsWhatARowCosts(int lanes, long rowCost, double least, double most)
    {
        TreeRun run = RunTreeSteps(TreeOptions(), _ => SamplingConfig.Greedy, 200, lanes, m => m.VerifyRowCost = rowCost);
        Assert.InRange(run.Records.Skip(80).Average(r => (double)r.Window), least, most);
    }
}
