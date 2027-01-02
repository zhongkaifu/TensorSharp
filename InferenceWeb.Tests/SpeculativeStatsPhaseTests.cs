// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The speculative stats' phases, on a scripted clock: every simulated tick a step spends lands in exactly one phase.
// The batched step (the unified runtime's path for one request or several) had timed its verify from the start of the
// step, so a verify step's "verify" held its draft as well (counted again under draft), and no step counted its
// commit: issue #376 read 98.7 ms a verify step off that line. No test here measures real time.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using Microsoft.Extensions.Logging;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public partial class SpeculativeExecutionTests
{
    /// <summary>A clock that moves only when a fake's call says its phase took time.</summary>
    private sealed class SimulatedClock
    {
        public long Now { get; private set; } = 1_000_000_000;
        public long Read() => Now;
        public void Advance(long ticks) => Now += ticks;
    }

    private const long Draft = 1, Snapshot = 10, Verify = 100, Draw = 1_000, Accept = 10_000, Restore = 100_000,
        Rewind = 1_000_000, Reforward = 10_000_000;

    private static (FakeSpeculativeModel Model, SpeculativeExecution Exec, SimulatedClock Clock, int Pos, int Last) TimedSoloStep(
        bool persistsAcceptedKv)
    {
        var model = new FakeSpeculativeModel { PersistsAcceptedKv = persistsAcceptedKv };
        var exec = NewExec(model, maxDraftTokens: 4);
        int pos = PrefillPrompt(model, exec, promptLen: 5, out int lastToken);
        // From here on the step's calls cost simulated time; the prefill before it cost none.
        var clock = new SimulatedClock();
        exec.Timestamp = clock.Read;
        model.Clock = clock;
        (model.DraftCost, model.SnapshotCost, model.VerifyCost, model.AcceptCost) = (Draft, Snapshot, Verify, Accept);
        (model.RestoreCost, model.RewindCost, model.ForwardCost) = (Restore, Rewind, Reforward);
        return (model, exec, clock, pos, lastToken);
    }

    private static long PhaseTicks(SpeculationStats s)
        => s.DraftTicks + s.SnapshotTicks + s.VerifyTicks + s.CommitTicks + s.RollbackTicks + s.CatchUpTicks + s.PlainTicks;

    [Fact]
    public void SoloStep_WrongDraft_VerifyIsTheForward_CommitIsTheDraws_RollbackIsTheReforward()
    {
        var (model, exec, clock, pos, last) = TimedSoloStep(persistsAcceptedKv: false);
        model.DraftWrongPositions.Add(pos + 1);   // the second draft is wrong
        long t0 = clock.Now;

        var outcome = exec.DecodeStep(last, pos, kMax: 4, drawNext: logits =>
        {
            clock.Advance(Draw);
            return Argmax(logits);
        });

        Assert.Equal(1, outcome.AcceptedCount);
        var s = exec.Stats;
        Assert.Equal(4, model.DraftStepCalls);
        Assert.Equal(4 * Draft, s.DraftTicks);
        Assert.Equal(Snapshot, s.SnapshotTicks);
        Assert.Equal(Verify, s.VerifyTicks);
        // Two rows drawn (the accepted one and the correction), then the trunk told the accept count.
        Assert.Equal(2 * Draw + Accept, s.CommitTicks);
        // The trunk keeps no verified rows here: restore, rewind and the kept prefix forwarded again.
        Assert.Equal(Restore + Rewind + Reforward, s.RollbackTicks);
        Assert.Equal(1, s.RollbackSteps);
        Assert.Equal(clock.Now - t0, PhaseTicks(s));
        Assert.Empty(model.ProtocolViolations);
    }

    [Fact]
    public void SoloStep_WrongDraft_KeptInPlace_IsCommitAndNoRollbackTime()
    {
        var (model, exec, clock, pos, last) = TimedSoloStep(persistsAcceptedKv: true);
        model.DraftWrongPositions.Add(pos + 1);
        long t0 = clock.Now;

        var outcome = exec.DecodeStep(last, pos, kMax: 4, drawNext: logits =>
        {
            clock.Advance(Draw);
            return Argmax(logits);
        });

        Assert.Equal(1, outcome.AcceptedCount);
        var s = exec.Stats;
        Assert.Equal(Verify, s.VerifyTicks);
        // The verify's own rows are kept by a rewind of the position: part of the commit, not a rollback.
        Assert.Equal(2 * Draw + Accept + Rewind, s.CommitTicks);
        Assert.Equal(0, s.RollbackTicks);
        Assert.Equal(1, s.RollbackSteps);
        Assert.Equal(clock.Now - t0, PhaseTicks(s));
    }

    [Fact]
    public void SoloStep_FullAcceptance_CommitIsEveryRowsDraw()
    {
        var (model, exec, clock, pos, last) = TimedSoloStep(persistsAcceptedKv: false);
        long t0 = clock.Now;

        var outcome = exec.DecodeStep(last, pos, kMax: 4, drawNext: logits =>
        {
            clock.Advance(Draw);
            return Argmax(logits);
        });

        Assert.Equal(4, outcome.AcceptedCount);
        var s = exec.Stats;
        Assert.Equal((4 * Draft, Verify), (s.DraftTicks, s.VerifyTicks));
        Assert.Equal(5 * Draw + Accept, s.CommitTicks);   // four drafts and the bonus row
        Assert.Equal((0L, 0L), (s.RollbackTicks, s.RollbackSteps));
        Assert.Equal(clock.Now - t0, PhaseTicks(s));
    }

    [Fact]
    public void CommitBatch_VerifyStepTakesVerifyAndCommit_PlainStepIsChargedBoth()
    {
        var model = new FakeSpeculativeModel { ResumesAfterGap = true };
        var exec = NewExec(model, maxDraftTokens: 4);
        int pos = PrefillPrompt(model, exec, promptLen: 5, out int last);
        // The catch-up CommitBatch times itself reads this clock, which no call moves here: a plain step's catch-up is
        // the plain step's, so a real clock would put real time in the plain total.
        exec.Timestamp = new SimulatedClock().Read;
        var features = new float[5 * HiddenSize];
        for (int r = 0; r < 5; r++)
            Array.Fill(features, pos + r + 1, r * HiddenSize, HiddenSize);
        var drafts = new List<int> { model.ExpectedNext(pos), model.ExpectedNext(pos + 1) };

        exec.CommitBatch(last, pos, drafts, accepted: 2, features, 0, verifyTicks: 300, commitTicks: 40);
        Assert.Equal((1L, 300L, 40L, 0L), (exec.Stats.VerifySteps, exec.Stats.VerifyTicks, exec.Stats.CommitTicks, exec.Stats.PlainTicks));

        exec.CommitBatch(model.ExpectedNext(pos + 2), pos + 3, new List<int>(), accepted: 0, features, 0, verifyTicks: 200,
            commitTicks: 7);
        Assert.Equal((1L, 1L, 300L, 40L, 207L), (exec.Stats.VerifySteps, exec.Stats.PlainSteps, exec.Stats.VerifyTicks,
            exec.Stats.CommitTicks, exec.Stats.PlainTicks));
        Assert.Empty(model.ProtocolViolations);
    }

    [Fact]
    public void PlainStepCatchUp_IsThePlainStepsOnBothPaths_SoCatchUpHoldsVerifyStepsOnly()
    {
        const long catchUp = 7_000;
        // The batched second half: a verify step's catch-up is catch-up, a plain step's is the plain step's. It had been
        // catch-up too, so perVerifyMs' catch-up divided plain steps' injects by the verify steps.
        var model = new FakeSpeculativeModel { ResumesAfterGap = true };
        var exec = NewExec(model, maxDraftTokens: 4);
        int pos = PrefillPrompt(model, exec, promptLen: 5, out int last);
        var clock = new SimulatedClock();
        exec.Timestamp = clock.Read;
        (model.Clock, model.CatchUpCost) = (clock, catchUp);
        var features = new float[5 * HiddenSize];
        for (int r = 0; r < 5; r++)
            Array.Fill(features, pos + r + 1, r * HiddenSize, HiddenSize);
        var drafts = new List<int> { model.ExpectedNext(pos), model.ExpectedNext(pos + 1) };

        exec.CommitBatch(last, pos, drafts, accepted: 2, features, 0, verifyTicks: 300, commitTicks: 40);
        Assert.Equal((catchUp, 0L), (exec.Stats.CatchUpTicks, exec.Stats.PlainTicks));
        exec.CommitBatch(model.ExpectedNext(pos + 2), pos + 3, new List<int>(), accepted: 0, features, 0, verifyTicks: 200,
            commitTicks: 7);
        Assert.Equal((1L, 1L), (exec.Stats.VerifySteps, exec.Stats.PlainSteps));
        Assert.Equal((catchUp, 200L + 7L + catchUp), (exec.Stats.CatchUpTicks, exec.Stats.PlainTicks));
        Assert.Equal(exec.Stats.CatchUpMs, exec.Stats.PerVerifyStep(exec.Stats.CatchUpMs));
        Assert.Empty(model.ProtocolViolations);

        // The solo plain step: its forward and its catch-up are plain, nothing is catch-up.
        var (soloModel, solo, soloClock, soloPos, soloLast) = TimedSoloStep(persistsAcceptedKv: false);
        soloModel.CatchUpCost = catchUp;
        long t0 = soloClock.Now;
        var outcome = solo.DecodeStep(soloLast, soloPos, kMax: 0, drawNext: logits => Argmax(logits));
        Assert.False(outcome.UsedSpeculation);
        Assert.Equal((1L, Reforward + catchUp, 0L), (solo.Stats.PlainSteps, solo.Stats.PlainTicks, solo.Stats.CatchUpTicks));
        Assert.Equal(soloClock.Now - t0, PhaseTicks(solo.Stats));
        Assert.Empty(soloModel.ProtocolViolations);
    }

    [Fact]
    public void PerVerifyStep_DividesAPhaseByTheVerifySteps()
    {
        var stats = new SpeculationStats();
        Assert.Equal(0.0, stats.PerVerifyStep(120));
        stats.VerifySteps = 4;
        Assert.Equal(30.0, stats.PerVerifyStep(120));
        stats.CommitTicks = 5;
        stats.Reset();
        Assert.Equal((0L, 0L), (stats.CommitTicks, stats.VerifySteps));
    }

    /// <summary>The fake model with a per-request trunk the batched step serves (<see cref="IBatchedSpeculativeTarget"/>):
    /// a verify writes each window's draws and feature rows, a commit advances each request by its kept rows.</summary>
    private class FakeBatchedSpeculativeModel : FakeSpeculativeModel, ISpeculativeTarget, IBatchedSpeculativeTarget
    {
        private readonly Dictionary<string, int> _lengths = new(StringComparer.Ordinal);
        public long CommitCost { get; set; }
        /// <summary>What each row of a window past its anchor adds to <see cref="FakeSpeculativeModel.VerifyCost"/>.</summary>
        public long VerifyRowCost { get; set; }

        /// <summary>The fake's costs as a table (<see cref="ISpeculativeTarget.SpecCostTable"/>), when a test asks for the
        /// measured-cost policy: a verify of r rows in all at <see cref="FakeSpeculativeModel.VerifyCost"/> +
        /// <see cref="VerifyRowCost"/> x (r - 1), a draft at <see cref="FakeSpeculativeModel.BlockDraftCost"/> a pass or
        /// <see cref="FakeSpeculativeModel.DraftCost"/> a token. The fake's clock ticks are the table's microseconds x
        /// Stopwatch.Frequency / 1e6, so tests script costs in "ticks" of 1 microsecond each.</summary>
        public bool CostsMeasured { get; set; }
        /// <summary>What a plain decode step costs where it is not the one-row verify's cost (0: the same).</summary>
        public long PlainCost { get; set; }
        /// <summary>Verify widths (rows in all) the fake's device cannot run.</summary>
        public HashSet<int> UnavailableRows { get; } = new();
        /// <summary>Counts of sequences whose steps the fake's table holds as measured (<see cref="SpeculationCostTable.Batches"/>):
        /// a verify of n sequences at what the fake's clock charges it, their plain step at <see cref="PlainCost"/>.</summary>
        public int[] MeasuredSequences { get; set; } = Array.Empty<int>();
        private SpeculationCostTable _costs;
        public SpeculationCostTable SpecCostTable
        {
            get
            {
                if (!CostsMeasured) return null;
                if (_costs != null) return _costs;
                long Micros(long ticks) => Math.Max(1, (long)Math.Round(ticks * 1e6 / System.Diagnostics.Stopwatch.Frequency));
                var table = new SpeculationCostTable { DraftsPerToken = BlockDraftSize <= 0, Identity = "fake" };
                if (PlainCost > 0) table.PlainMicros = Micros(PlainCost);
                for (int rows = 1; rows <= 16; rows++)
                    table.StepMicros[rows] = UnavailableRows.Contains(rows) ? SpeculationCostTable.Unavailable
                        : Micros(VerifyCost + VerifyRowCost * (rows - 1) + CommitCost);
                if (BlockDraftSize > 0)
                {
                    if (BlockDraftCost > 0) table.DraftMicros[BlockDraftSize] = Micros(BlockDraftCost);
                }
                else if (DraftCost > 0)
                    for (int k = 1; k <= 8; k++) table.DraftMicros[k] = Micros(DraftCost * k);
                foreach (int sequences in MeasuredSequences)
                {
                    var batch = new SpeculationCostTable.Batch(sequences);
                    if (PlainCost > 0) batch.PlainMicros = Micros(PlainCost);
                    for (int rows = 1; rows <= 16; rows++)
                        batch.StepMicros[rows] = Micros(VerifyCost + VerifyRowCost * (rows - 1) * sequences + CommitCost);
                    table.Batches.Add(batch);
                }
                return _costs = table;
            }
        }
        /// <summary>What each of a window width's first <see cref="ColdVerifyRuns"/> verifies costs on top.</summary>
        public long ColdVerifyCost { get; set; }
        public int ColdVerifyRuns { get; set; } = 2;
        /// <summary>A step-to-step wobble of a verify's time: this much times 0 to 4, by the verify's number.</summary>
        public long VerifyJitter { get; set; }
        private readonly Dictionary<int, int> _widthRuns = new();
        public int BatchedVerifies { get; private set; }
        public bool BatchedSpecCostGovernor { get; set; }
        public bool ExactVerifyWindow { get; set; }
        public int SoloVerifyRows { get; set; } = 5;
        public List<int> VerifyReservations { get; } = new();
        public int VerifyPadding { get; set; }
        public bool VerifiesSunkProposal { get; set; }
        public bool BatchedSpecVerifiesSunkProposal => VerifiesSunkProposal;
        public int FreeVerifyRows { get; set; } = 1 << 20;
        public int BatchedSpecSuffixDraftTokens { get; set; }
        public bool BatchedSpecSuffixDraftsSampled { get; set; }
        public bool BatchedSpecExactWindow => ExactVerifyWindow || BatchedSpecCostGovernor || VerifyPadding > 0 || BatchedSpecSuffixDraftTokens > 0;
        public bool BatchedSpecVerifyKeepsDrafter => PrefillSelfCatchUp;
        public int SelectBatchedVerifyWindow(int requiredRows, int reservedRows, ReadOnlySpan<int> positions)
            => requiredRows + VerifyPadding;
        public bool SupportsBatchedSpecLogits { get; set; }
        public bool DeclineSampledVerify { get; set; }
        /// <summary>The token a sampled verify's rows all prefer; none by default.</summary>
        public int? SampledWinner { get; set; }
        public bool SpecTrunkFollowsBoundCache => true;
        public void Start(string requestId, int length) => _lengths[requestId] = length;
        public int Length(string requestId) => _lengths[requestId];
        public int BatchedSpecWindow(int sequences) => sequences == 1 ? Math.Max(SoloVerifyRows, 1 + BatchedSpecSuffixDraftTokens) : 5;
        public int FusedCacheSeqLen(string requestId) => _lengths[requestId];
        public int FusedCacheFreeRows(string requestId) => FreeVerifyRows;
        public IDisposable BeginBatchedSpeculation() => new Scope();
        public void BindDraftState(string requestId) { }
        public void ReleaseDraftState(string requestId) { }

        bool IBatchedSpeculativeTarget.TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, int[] drawn, float[] features, int reservedRows)
        {
            VerifyReservations.Add(reservedRows);
            return TryBatchedSpecVerify(requestIds, positions, window, tokens, drawn, features);
        }

        public bool TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens, int[] drawn,
            float[] features)
        {
            BatchedVerifies++;
            Clock?.Advance(VerifyCost + VerifyRowCost * (window - 1) * requestIds.Count);
            // A width's first runs build (and on some executors record) its graph.
            _widthRuns.TryGetValue(window, out int runs);
            _widthRuns[window] = runs + 1;
            if (runs < ColdVerifyRuns) Clock?.Advance(ColdVerifyCost);
            Clock?.Advance(VerifyJitter * (BatchedVerifies % 5));
            for (int i = 0; i < requestIds.Count; i++)
                for (int r = 0; r < window; r++)
                {
                    drawn[i * window + r] = ExpectedNext(positions[i] + r);
                    if (features != null)
                        Array.Fill(features, positions[i] + r + 1, (i * window + r) * HiddenSize, HiddenSize);
                }
            return true;
        }

        public bool TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens,
            float[] logits, float[] features)
        {
            if (DeclineSampledVerify) return false;
            // Every token is equally likely, making skipped RNG draws observable.
            Array.Clear(logits);
            if (SampledWinner is { } winner)
                for (int row = 0; row < tokens.Length; row++) logits[row * VocabSize + winner] = 9f;
            return TryBatchedSpecVerify(requestIds, positions, window, tokens, new int[tokens.Length], features);
        }

        public void CommitBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int[] kept)
        {
            Clock?.Advance(CommitCost);
            for (int i = 0; i < requestIds.Count; i++)
                _lengths[requestIds[i]] = positions[i] + kept[i];
        }

        private sealed class Scope : IDisposable
        {
            public void Dispose() { }
        }
    }

    // The last two: a suffix proposal as wide as the drafter's block still replaces it (it costs no draft pass).
    [Theory]
    [InlineData(16, 0, 4)]
    [InlineData(16, 2, 4)]
    [InlineData(16, 8, 4)]
    [InlineData(8, 8, 4)]
    [InlineData(16, 8, 8)]
    [InlineData(8, 8, 8)]
    public void BatchedSuffixVerifyRequiresLongMatchAndResumesBlockDraft(int matchingTokens, int acceptedSuffix, int blockWidth)
    {
        const int matchWidth = 16, suffixWidth = 8;
        const string id = "suffix-verify";
        int[] tail = Enumerable.Range(1, matchWidth - 1).ToArray();
        int position = tail.Length * 2 + suffixWidth + 2;
        var model = new FakeBatchedSpeculativeModel
        {
            BlockDraftSize = blockWidth, BatchedSpecSuffixDraftTokens = suffixWidth, ResumesAfterGap = true,
            PrefillSelfCatchUp = true, CarryOnDevice = true,
        };
        int anchor = model.ExpectedNext(position - 1);
        var previousContinuation = Enumerable.Range(position, suffixWidth).Select(model.ExpectedNext).ToArray();
        if (acceptedSuffix < suffixWidth)
            previousContinuation[acceptedSuffix] = (previousContinuation[acceptedSuffix] + 1) % VocabSize;
        // The pending anchor completes a match with the earlier occurrence of the tail.
        int[] earlier = (int[])tail.Clone();
        if (matchingTokens < matchWidth)
            earlier[matchWidth - matchingTokens - 1] = 47;
        var prompt = earlier.Append(anchor).Concat(previousContinuation).Append(63).Concat(tail).ToList();
        Assert.Equal(position, prompt.Count);
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = blockWidth,
            MaxDraftTokensExplicit = true, GovernorDisabledForTests = true,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var verifies = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = verifies.Add;
        var seq = new SequenceState(id, prompt, 64, BlockSize, SamplingConfig.Greedy);
        foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(position);
        seq.Status = SequenceStatus.Running;
        seq.PendingDeviceToken = anchor;
        seq.PendingDevicePosition = position;
        model.Start(id, position);

        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        void Step()
        {
            var work = new List<ScheduledSequenceWork> { new(seq, 1, isNewAdmission: false, isPrefill: false) };
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
            Assert.Null(Assert.Single(results).Error);
        }

        Step();
        bool usesSuffix = matchingTokens == matchWidth;
        int firstDrafts = usesSuffix ? suffixWidth : blockWidth;
        int firstAccepted = usesSuffix ? acceptedSuffix : blockWidth;
        int firstBlockCalls = usesSuffix ? 0 : 1;
        var firstVerify = Assert.Single(verifies);
        Assert.Equal(firstDrafts + 1, firstVerify.Window);
        Assert.Equal(previousContinuation[..firstDrafts], firstVerify.Tokens[1..]);
        Assert.Equal(1 + firstAccepted, Assert.Single(firstVerify.Kept));
        Assert.Equal(firstBlockCalls, model.BlockDraftCalls);
        Assert.Equal(((long)firstDrafts, (long)firstAccepted), (seq.SpecStats.TokensDrafted, seq.SpecStats.TokensAccepted));
        Assert.Equal(model.ExpectedNext(position + firstAccepted), seq.PendingDeviceToken);
        Assert.Equal(position + 1 + firstAccepted, model.Length(id));

        Step();
        Assert.Equal(blockWidth + 1, verifies[1].Window);
        Assert.Equal(blockWidth + 1, Assert.Single(verifies[1].Kept));
        Assert.Equal(firstBlockCalls + 1, model.BlockDraftCalls);
        Assert.Equal(((long)firstDrafts + blockWidth, (long)firstAccepted + blockWidth),
            (seq.SpecStats.TokensDrafted, seq.SpecStats.TokensAccepted));
        int emitted = 1 + firstAccepted + 1 + blockWidth;
        Assert.Equal(Enumerable.Range(position - 1, emitted).Select(model.ExpectedNext), seq.OutputTokens);
        Assert.Equal(position + emitted, model.Length(id));
        Assert.Empty(model.ProtocolViolations);
    }

    /// <summary>
    /// A request that samples takes a suffix proposal only where the model says its rows are drawn as the block's are
    /// (<see cref="IBatchedSpeculativeTarget.BatchedSpecSuffixDraftsSampled"/>); elsewhere it keeps the drafter's block.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BatchedSuffixProposalServesASampledRequestWhereTheModelAllowsIt(bool allowed)
    {
        const int matchWidth = 16, width = 4;
        const string id = "suffix-sampled";
        // One phrase three times over: every position past the first repeat completes a 16-token match.
        int[] phrase = Enumerable.Range(1, 20).ToArray();
        var prompt = phrase.Concat(phrase).Concat(phrase.Take(matchWidth - 1)).ToList();
        int position = prompt.Count;
        var model = new FakeBatchedSpeculativeModel
        {
            BlockDraftSize = width, BatchedSpecSuffixDraftTokens = width, BatchedSpecSuffixDraftsSampled = allowed,
            SupportsBatchedSpecLogits = true, ResumesAfterGap = true, PrefillSelfCatchUp = true, CarryOnDevice = true,
        };
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = width,
            MaxDraftTokensExplicit = true, GovernorDisabledForTests = true,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var verifies = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = verifies.Add;
        var seq = new SequenceState(id, prompt, 64, BlockSize, new SamplingConfig { Temperature = 1f, Seed = 11 });
        foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(position);
        seq.Status = SequenceStatus.Running;
        seq.PendingDeviceToken = phrase[matchWidth - 1];
        seq.PendingDevicePosition = position;
        model.Start(id, position);

        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var work = new List<ScheduledSequenceWork> { new(seq, 1, isNewAdmission: false, isPrefill: false) };
        var results = new List<SequenceStepResult>();
        Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
        Assert.Null(Assert.Single(results).Error);

        var verify = Assert.Single(verifies);
        Assert.Equal(width + 1, verify.Window);
        Assert.NotNull(verify.Logits);
        if (allowed)
        {
            // The tokens that followed the phrase's 16th the last time.
            Assert.Equal(phrase[matchWidth..(matchWidth + width)], verify.Tokens[1..]);
            Assert.Equal(0, model.BlockDraftCalls);
        }
        else
            Assert.Equal(1, model.BlockDraftCalls);
        Assert.Empty(model.ProtocolViolations);
    }

    /// <summary>A sampled row is drawn over its whole vocabulary, its last token too, and over no other row's: of two requests whose rows
    /// all prefer one token, each goes on with it.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(VocabSize - 1)]
    public void ASampledRowIsDrawnOverItsWholeVocabulary(int winner)
    {
        const int width = 4, promptLen = 6;
        var model = new FakeBatchedSpeculativeModel
        {
            BlockDraftSize = width, SupportsBatchedSpecLogits = true, SampledWinner = winner, ResumesAfterGap = true, PrefillSelfCatchUp = true,
            CarryOnDevice = true,
        };
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = width, MaxDraftTokensExplicit = true,
            GovernorDisabledForTests = true,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var verifies = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = verifies.Add;
        var work = new List<ScheduledSequenceWork>();
        foreach (string id in new[] { "a", "b" })
        {
            var seq = new SequenceState(id, Enumerable.Range(1, promptLen).ToList(), 64, BlockSize,
                new SamplingConfig { Temperature = 1f, TopK = 1, RepetitionPenalty = 1f, StopRepetition = false, Seed = 11 });
            foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
            seq.AdvanceComputedTokens(promptLen);
            seq.Status = SequenceStatus.Running;
            seq.PendingDeviceToken = model.ExpectedNext(promptLen - 1);
            seq.PendingDevicePosition = promptLen;
            model.Start(id, promptLen);
            work.Add(new(seq, 1, isNewAdmission: false, isPrefill: false));
        }
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        for (int i = 0; i < 2; i++)
        {
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
            Assert.All(results, result => Assert.Null(result.Error));
        }
        Assert.Equal(2, verifies.Count);
        int window = verifies[1].Window;
        Assert.Equal([winner, winner], [verifies[1].Tokens[0], verifies[1].Tokens[window]]);   // the tokens each request's second step goes on from
    }

    /// <summary>
    /// A block drafter's window padded past its gated drafts (a verify row class) verifies the block's next proposals there
    /// (Magnitude's lookahead tail): the padded row is the proposal the gate cut, not a copy of the last draft, and it is kept
    /// when it is right.
    /// </summary>
    [Fact]
    public void BatchedBlockDraftPaddingVerifiesTheBlocksLookahead()
    {
        const int promptLen = 6;
        const string id = "block-lookahead";
        var model = new FakeBatchedSpeculativeModel
        {
            ResumesAfterGap = true, VerifyPadding = 1, BlockDraftSize = 8,
            BlockConfidences = new[] { 1f, 1f, 0.1f, 1f, 1f, 1f, 1f, 1f },
        };
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 4, MaxDraftTokensExplicit = true,
            MinDraftProb = 0.5f, GovernorDisabledForTests = true,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var verifies = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = verifies.Add;
        var seq = new SequenceState(id, Enumerable.Range(1, promptLen).ToList(), 64, BlockSize, SamplingConfig.Greedy);
        foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(promptLen);
        seq.Status = SequenceStatus.Running;
        seq.PendingDeviceToken = model.ExpectedNext(promptLen - 1);
        seq.PendingDevicePosition = promptLen;
        model.Start(id, promptLen);
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        for (int i = 0; i < 2; i++)
        {
            var work = new List<ScheduledSequenceWork> { new(seq, 1, isNewAdmission: false, isPrefill: false) };
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
            Assert.Null(Assert.Single(results).Error);
        }

        BatchedVerifyRecord drafted = verifies.Last(v => v.Window > 1);
        int at = drafted.Positions[0];
        // The gate keeps two drafts; the padded fourth row verifies the third proposal, which is right and kept.
        Assert.Equal(4, drafted.Window);
        Assert.Equal(Enumerable.Range(at, 4).Select(p => p == at ? drafted.Tokens[0] : model.ExpectedNext(p - 1)), drafted.Tokens);
        Assert.Equal(4, Assert.Single(drafted.Kept));
        Assert.Equal(new[] { 0, 0 }, model.VerifyReservations);   // a block drafter's window reserves nothing (a draft head's does)
        Assert.Equal(Enumerable.Range(promptLen - 1, seq.OutputTokens.Count).Select(model.ExpectedNext), seq.OutputTokens);
        Assert.Empty(model.ProtocolViolations);
    }

    /// <summary>
    /// A step whose block drafter's gate kept none of the block it paid for verifies the block's first proposal where the
    /// target asks (BatchedSpecVerifiesSunkProposal): a two-row window, the proposal kept when right. Without it, the step
    /// verifies its anchor alone, as before.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BatchedBlockDraftVerifiesTheFirstProposalItsGateCut(bool sunk)
    {
        const int promptLen = 6;
        const string id = "sunk-proposal";
        var model = new FakeBatchedSpeculativeModel
        {
            ResumesAfterGap = true, ExactVerifyWindow = true, BlockDraftSize = 8, VerifiesSunkProposal = sunk,
            BlockConfidences = new[] { 0.1f, 1f, 1f, 1f, 1f, 1f, 1f, 1f },
        };
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 4, MaxDraftTokensExplicit = true,
            MinDraftProb = 0.5f, GovernorDisabledForTests = true,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var verifies = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = verifies.Add;
        var seq = new SequenceState(id, Enumerable.Range(1, promptLen).ToList(), 64, BlockSize, SamplingConfig.Greedy);
        foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(promptLen);
        seq.Status = SequenceStatus.Running;
        seq.PendingDeviceToken = model.ExpectedNext(promptLen - 1);
        seq.PendingDevicePosition = promptLen;
        model.Start(id, promptLen);
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        for (int i = 0; i < 2; i++)
        {
            var work = new List<ScheduledSequenceWork> { new(seq, 1, isNewAdmission: false, isPrefill: false) };
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
            Assert.Null(Assert.Single(results).Error);
        }

        BatchedVerifyRecord last = verifies[^1];
        Assert.Equal(sunk ? 2 : 1, last.Window);
        Assert.Equal(sunk ? 2 : 1, Assert.Single(last.Kept));
        if (sunk) Assert.Equal(model.ExpectedNext(last.Positions[0]), last.Tokens[1]);
        Assert.Equal(Enumerable.Range(promptLen - 1, seq.OutputTokens.Count).Select(model.ExpectedNext), seq.OutputTokens);
        Assert.Empty(model.ProtocolViolations);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void BatchedVerifyPaddingRespectsReservedRowsAndCommitsOnlyRealDrafts(int reservedRows)
    {
        const int promptLen = 6;
        const string id = "padded-verify";
        var model = new FakeBatchedSpeculativeModel { ResumesAfterGap = true, VerifyPadding = 3, FreeVerifyRows = reservedRows };
        model.LowConfidencePositions.Add(promptLen + 2);
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 4, MaxDraftTokensExplicit = true,
            MinDraftProb = 0.5f,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var verifies = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = verifies.Add;
        var seq = new SequenceState(id, Enumerable.Range(1, promptLen).ToList(), 64, BlockSize, SamplingConfig.Greedy);
        foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(promptLen);
        seq.Status = SequenceStatus.Running;
        seq.PendingDeviceToken = model.ExpectedNext(promptLen - 1);
        seq.PendingDevicePosition = promptLen;
        model.Start(id, promptLen);
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        for (int i = 0; i < 2; i++)
        {
            var work = new List<ScheduledSequenceWork> { new(seq, 1, isNewAdmission: false, isPrefill: false) };
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
            Assert.Null(Assert.Single(results).Error);
        }

        Assert.Equal(1, verifies[0].Window); // calibration still runs the one-row graph
        Assert.Equal(reservedRows, verifies[1].Window);
        Assert.Equal(2, Assert.Single(verifies[1].Kept));
        if (reservedRows == 3) Assert.Equal(verifies[1].Tokens[1], verifies[1].Tokens[2]);
        Assert.Equal(promptLen + 3, model.Length(id));
        Assert.Equal(1, seq.SpecStats.TokensDrafted);
        Assert.Equal(1, seq.SpecStats.TokensAccepted);
        Assert.Empty(model.ProtocolViolations);
    }

    [Theory]
    [InlineData(3, 16, 64, 4096, 4)]
    [InlineData(4, 16, 64, 4096, 5)]
    [InlineData(5, 16, 64, 4096, 6)]
    [InlineData(5, 2, 64, 4096, 2)]
    [InlineData(5, 16, 4, 4096, 3)]
    [InlineData(5, 16, 64, 11, 3)]
    [InlineData(64, 16, 64, 4096, 16)]
    public void BatchedDraftHeadReservesResolvedLimitWithoutWideningVerify(int draftLimit, int freeVerifyRows,
        int maxNewTokens, int maxContext, int expectedReservation)
    {
        const int promptLen = 6;
        const string id = "dynamic-verify-reservation";
        var model = new FakeBatchedSpeculativeModel
        {
            ResumesAfterGap = true, ExactVerifyWindow = true, SoloVerifyRows = 16,
            FreeVerifyRows = freeVerifyRows, ContextLimit = maxContext,
        };
        model.LowConfidencePositions.Add(promptLen + 2);
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = draftLimit,
            MaxDraftTokensExplicit = true, MinDraftProb = 0.5f, GovernorDisabledForTests = true,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler);
        var verifies = new List<BatchedVerifyRecord>();
        executor.SpecVerifyObserverForTests = verifies.Add;
        var seq = new SequenceState(id, Enumerable.Range(1, promptLen).ToList(), maxNewTokens, BlockSize, SamplingConfig.Greedy);
        foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(promptLen);
        seq.Status = SequenceStatus.Running;
        seq.PendingDeviceToken = model.ExpectedNext(promptLen - 1);
        seq.PendingDevicePosition = promptLen;
        model.Start(id, promptLen);

        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var work = new List<ScheduledSequenceWork> { new(seq, 1, isNewAdmission: false, isPrefill: false) };
        for (int i = 0; i < 2; i++)
        {
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
            Assert.Null(Assert.Single(results).Error);
        }

        Assert.Equal(new[] { 0, expectedReservation }, model.VerifyReservations);
        Assert.Equal(new[] { 1, 2 }, verifies.Select(v => v.Window));
        Assert.Equal(new[] { 1, 2 }, verifies.Select(v => Assert.Single(v.Kept)));
        Assert.Equal(Enumerable.Range(promptLen - 1, 3).Select(model.ExpectedNext), seq.OutputTokens);
        Assert.Equal(promptLen + 3, model.Length(id));
        Assert.Empty(model.ProtocolViolations);
    }

    [Fact]
    public void BatchedStep_VerifyIsTheForwardAlone_AndCommitIsItsOwnPhase()
    {
        const long verify = 100_000, commit = 10_000_000, draft = 1_000;
        var clock = new SimulatedClock();
        var model = new FakeBatchedSpeculativeModel
        {
            ResumesAfterGap = true, Clock = clock, VerifyCost = verify, CommitCost = commit, DraftCost = draft,
        };
        var options = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 4, MaxDraftTokensExplicit = true,
            MinDraftProb = 0.5f,
        };
        var pool = new BlockPool(64, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options }, pool);
        var executor = new BatchExecutor(model, pool, scheduler) { Timestamp = clock.Read };
        SequenceState Decoding(string id, int promptLen)
        {
            var seq = new SequenceState(id, Enumerable.Range(1, promptLen).ToList(), 64, BlockSize, SamplingConfig.Greedy);
            foreach (var block in pool.AllocateNew(8)!) seq.BlockTable.AppendBlock(block);
            seq.AdvanceComputedTokens(promptLen);
            seq.Status = SequenceStatus.Running;
            seq.PendingDeviceToken = model.ExpectedNext(promptLen - 1);
            seq.PendingDevicePosition = promptLen;
            model.Start(id, promptLen);
            return seq;
        }
        var a = Decoding("batched-a", 6);
        var b = Decoding("batched-b", 9);
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        void Step()
        {
            var work = new List<ScheduledSequenceWork>
            {
                new(a, 1, isNewAdmission: false, isPrefill: false),
                new(b, 1, isNewAdmission: false, isPrefill: false),
            };
            var results = new List<SequenceStepResult>();
            Assert.True((bool)step.Invoke(executor, new object[] { work, results, false })!);
            Assert.All(results, r => Assert.Null(r.Error));
        }

        // First step: armed over the committed tokens with no carried row, neither request drafts; each rides the
        // verify with its anchor and is charged its share of the forward and of the commit as a plain step.
        Step();
        Assert.Equal(1, model.BatchedVerifies);
        foreach (var seq in new[] { a, b })
        {
            var s = seq.SpecStats;
            Assert.Equal((0L, 1L, verify / 2 + commit / 2), (s.VerifySteps, s.PlainSteps, s.PlainTicks));
            Assert.Equal((0L, 0L, 0L), (s.DraftTicks, s.VerifyTicks, s.CommitTicks));
        }

        // Second step: each drafts four tokens (4,000 simulated ticks between them before the verify), all accepted.
        Step();
        Assert.Equal(2, model.BatchedVerifies);
        foreach (var seq in new[] { a, b })
        {
            var s = seq.SpecStats;
            Assert.Equal((1L, 4L, 4L), (s.VerifySteps, s.TokensDrafted, s.TokensAccepted));
            Assert.Equal(4 * draft, s.DraftTicks);
            // Its share of the verify forward, without the 8 drafts the step ran before it.
            Assert.Equal(verify / 2, s.VerifyTicks);
            Assert.Equal(commit / 2, s.CommitTicks);
            Assert.Equal(verify / 2 + commit / 2, s.PlainTicks);   // the first step's, unchanged
            Assert.Equal(s.VerifyMs, s.PerVerifyStep(s.VerifyMs));
        }
        Assert.Equal((6 + 1 + 5, 9 + 1 + 5), (model.Length("batched-a"), model.Length("batched-b")));
        Assert.Empty(model.ProtocolViolations);
    }

    private sealed class InfoLines : ILogger
    {
        public List<string> Lines { get; } = new();
        public IDisposable BeginScope<TState>(TState state) where TState : notnull => null;
        public bool IsEnabled(LogLevel logLevel) => true;
        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception exception,
            Func<TState, Exception, string> formatter)
        {
            lock (Lines) Lines.Add(formatter(state, exception));
        }
    }

    [Fact]
    public void EngineRequest_StatsLine_ReportsCommitAndPerVerifyStepPhases()
    {
        var model = new FakeSpeculativeModel();
        var log = new InfoLines();
        var seq = RunEngineRequest(model, promptLen: 5, maxNewTokens: 24, specEnabled: true, logger: log);

        Assert.True(seq.SpecStats.VerifySteps > 0);
        string line;
        lock (log.Lines) line = Assert.Single(log.Lines, l => l.StartsWith("Speculative decoding stats for ", StringComparison.Ordinal));
        Assert.Matches(@"\| phaseMs draft=\d+ verify=\d+ commit=\d+ snapshot=\d+ rollback=\d+ catchUp=\d+ plain=\d+ \|", line);
        Assert.Matches(@"\| perVerifyMs draft=[\d.]+ verify=[\d.]+ commit=[\d.]+ catchUp=[\d.]+ \| governor ", line);
    }
}
