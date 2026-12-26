// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

/// <summary>
/// Admission by KV-pool capacity and a preemption order that never lets a newer
/// sequence take an older one's blocks. Reproduces the Qwen 3.8 campaign case in
/// miniature: four long prompts against a pool that holds three of them used to
/// be admitted on their first chunk, prefill in parallel until the pool ran dry
/// and then preempt each other's nearly finished prefills (66 preemptions, one
/// request re-prefilled 15 times, waves of 700 s against 39 s solo).
/// </summary>
public class SchedulerCapacityAdmissionTests
{
    private const int BlockSize = 8;

    private static SchedulerConfig Config(int numBlocks) => new()
    {
        MaxNumBatchedTokens = 64,
        MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 16,
        SoloPrefillChunkSize = 64,
        NumBlocks = numBlocks,
        BlockSize = BlockSize,
        EnablePrefixCaching = false,
        DecodeQuantumTokens = 1,
        StopRepetition = false,
    };

    private static SequenceState Sequence(string id, int prompt, int maxNew)
        => new(id, Enumerable.Range(1, prompt).ToList(), maxNew, BlockSize, SamplingConfig.Greedy);

    private sealed record DriveStats(
        int Steps, int Preemptions, int PrefillTokensForwarded, int MaxRunning, List<string> FinishOrder);

    /// <summary>Plays the executor: forwards each scheduled token count, samples a
    /// token once a sequence has caught up with its whole token list, and finishes
    /// it at its length cap.</summary>
    private static DriveStats Drive(ContinuousBatchScheduler sched, IReadOnlyCollection<SequenceState> all, int maxSteps)
    {
        int steps = 0, preemptions = 0, prefill = 0, maxRunning = 0;
        var finished = new List<string>();
        while (steps < maxSteps && all.Any(s => !s.Status.IsFinished()))
        {
            var output = sched.Schedule();
            steps++;
            preemptions += output.PreemptedRequestIds.Count;
            maxRunning = Math.Max(maxRunning, sched.RunningCount);
            Assert.False(output.ScheduledWork.Count == 0 && sched.RunningCount > 0 && output.PreemptedRequestIds.Count == 0,
                "the scheduler returned an empty plan with running sequences (the engine would fail them as stalled)");
            foreach (var work in output.ScheduledWork)
            {
                var seq = work.Sequence;
                if (work.IsPrefill) prefill += work.NumScheduledTokens;
                seq.AdvanceComputedTokens(work.NumScheduledTokens);
                if (seq.NumComputedTokens < seq.NumTotalTokens)
                    continue;
                seq.AppendOutputToken(3);
                if (seq.ShouldStopForLength())
                {
                    sched.NotifyStop(seq, SequenceStatus.FinishedLengthCapped, "length", output);
                    finished.Add(seq.RequestId);
                }
            }
        }
        return new DriveStats(steps, preemptions, prefill, maxRunning, finished);
    }

    [Fact]
    public void LongPromptsBeyondPoolCapacity_AreAdmittedByCapacity_AndPrefillExactlyOnce()
    {
        // 32 blocks x 8 = 256 token slots. Each request needs 80 prompt + 8 output =
        // 88 slots (11 blocks): three fit, the fourth must wait for one to finish.
        var cfg = Config(numBlocks: 32);
        var pool = new BlockPool(cfg.NumBlocks, cfg.BlockSize, 0);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var seqs = Enumerable.Range(0, 4).Select(i => Sequence($"long-{i}", 80, 8)).ToArray();
        foreach (var s in seqs) sched.Submit(s);

        var stats = Drive(sched, seqs, maxSteps: 2000);

        Assert.All(seqs, s => Assert.Equal(SequenceStatus.FinishedLengthCapped, s.Status));
        Assert.All(seqs, s => Assert.Equal(8, s.OutputTokens.Count));
        Assert.Equal(0, stats.Preemptions);
        Assert.Equal(4 * 80, stats.PrefillTokensForwarded);
        Assert.Equal(3, stats.MaxRunning);
        // The waiting request runs after the first three, not in place of one of them.
        Assert.Equal("long-3", stats.FinishOrder[^1]);
        Assert.Equal(cfg.NumBlocks, pool.NumFreeBlocks);
    }

    [Fact]
    public void WaitingRequest_IsHeldUntilItsWholePromptFits()
    {
        var cfg = Config(numBlocks: 32);
        var pool = new BlockPool(cfg.NumBlocks, cfg.BlockSize, 0);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var seqs = Enumerable.Range(0, 4).Select(i => Sequence($"long-{i}", 80, 8)).ToArray();
        foreach (var s in seqs) sched.Submit(s);

        // The prompts start one after another. The first chunk of the fourth would fit beside the three, which is all it
        // once took to start; its 10 blocks are not available on top of the 30 the three still need, so it waits until
        // one of them has finished.
        int most = 0;
        for (int steps = 0; seqs.All(s => !s.Status.IsFinished()); steps++)
        {
            Assert.True(steps < 100, "no request finished");
            var output = sched.Schedule();
            most = Math.Max(most, sched.RunningCount);
            Assert.Equal(SequenceStatus.Waiting, seqs[3].Status);
            Assert.Equal(0, seqs[3].BlockTable.NumBlocks);
            foreach (var work in output.ScheduledWork)
            {
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
                if (work.Sequence.NumComputedTokens < work.Sequence.NumTotalTokens) continue;
                work.Sequence.AppendOutputToken(3);
                if (work.Sequence.ShouldStopForLength()) sched.NotifyStop(work.Sequence, SequenceStatus.FinishedLengthCapped, "length", output);
            }
        }
        Assert.Equal(3, most);
        sched.Schedule();
        Assert.Equal(SequenceStatus.Running, seqs[3].Status);
    }

    [Fact]
    public void NewerSequence_NeverPreemptsAnOlderOne_ItWaitsInstead()
    {
        // Four blocks. "old" (15-token prompt) and "new" (16-token prompt) both fit
        // exactly. At the first decode step "new" needs a third block while "old"
        // still has room in its second: "new" must wait, not evict "old".
        var cfg = Config(numBlocks: 4);
        var pool = new BlockPool(cfg.NumBlocks, cfg.BlockSize, 0);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var old = Sequence("old", 15, 8);
        var newer = Sequence("new", 16, 8);
        sched.Submit(old);
        sched.Submit(newer);

        var prefill = sched.Schedule();
        Assert.Equal(2, prefill.ScheduledWork.Count);
        foreach (var work in prefill.ScheduledWork)
        {
            work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
            work.Sequence.AppendOutputToken(3);
        }
        Assert.Equal(0, pool.NumFreeBlocks);

        var decode = sched.Schedule();

        Assert.Empty(decode.PreemptedRequestIds);
        var scheduled = Assert.Single(decode.ScheduledWork);
        Assert.Same(old, scheduled.Sequence);
        Assert.Equal(SequenceStatus.Running, old.Status);
        Assert.Equal(SequenceStatus.Running, newer.Status);
        Assert.Equal(16, newer.NumComputedTokens);
    }

    [Fact]
    public void RandomWorkloads_NeverPreemptOlderWorkForNewer_AndAlwaysFinish()
    {
        // Staggered arrivals of mixed prompt/output lengths against small pools:
        // decode growth still needs preemption, but a victim is always younger
        // than every sequence the same step serves, and nothing livelocks.
        var rng = new Random(20260916);
        int totalPreemptions = 0;
        for (int trial = 0; trial < 300; trial++)
        {
            int numBlocks = rng.Next(6, 20);
            var cfg = new SchedulerConfig
            {
                MaxNumBatchedTokens = rng.Next(9, 40),
                MaxNumRunningSequences = rng.Next(2, 6),
                MaxPrefillChunkSize = rng.Next(2, 12),
                SoloPrefillChunkSize = 32,
                NumBlocks = numBlocks,
                BlockSize = BlockSize,
                EnablePrefixCaching = false,
                DecodeQuantumTokens = 1,
                StopRepetition = false,
            };
            var pool = new BlockPool(cfg.NumBlocks, cfg.BlockSize, 0);
            var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
            int count = rng.Next(2, 7);
            var pending = new List<(int Step, SequenceState Seq)>();
            for (int i = 0; i < count; i++)
            {
                int capacity = numBlocks * BlockSize;
                int prompt = rng.Next(1, Math.Max(2, capacity / 2));
                int maxNew = rng.Next(1, Math.Max(2, capacity - prompt));
                pending.Add((rng.Next(0, 30), Sequence($"t{trial}-s{i}", prompt, maxNew)));
            }
            pending.Sort((a, b) => a.Step.CompareTo(b.Step));
            // Sn follows construction order; submit in that order too so rank == arrival.
            pending = pending.Select((p, i) => (p.Step, Sequence(p.Seq.RequestId, p.Seq.PromptTokens.Count, p.Seq.MaxNewTokens))).ToList();
            var all = pending.Select(p => p.Seq).ToList();

            int step = 0, next = 0;
            while (all.Any(s => !s.Status.IsFinished()))
            {
                Assert.True(step < 20000, $"trial {trial}: no completion after {step} steps (livelock)");
                while (next < pending.Count && pending[next].Step <= step)
                    sched.Submit(pending[next++].Seq);
                var blocksBefore = all.ToDictionary(s => s.RequestId, s => s.BlockTable.NumBlocks);
                var output = sched.Schedule();
                step++;
                totalPreemptions += output.PreemptedRequestIds.Count;
                // A preemption exists to give blocks to the sequence that needed them;
                // that sequence must outrank (be older than) the victim.
                var allocators = output.ScheduledWork
                    .Where(w => w.Sequence.BlockTable.NumBlocks > blocksBefore[w.Sequence.RequestId])
                    .Select(w => w.Sequence).ToList();
                foreach (string victimId in output.PreemptedRequestIds)
                {
                    var victim = all.Single(s => s.RequestId == victimId);
                    Assert.True(allocators.Any(a => a.Sn < victim.Sn),
                        $"trial {trial}: {victim.RequestId} (sn {victim.Sn}) was preempted for newer work " +
                        $"({string.Join(", ", allocators.Select(a => a.RequestId + " sn " + a.Sn))})");
                }
                foreach (var work in output.ScheduledWork)
                {
                    var seq = work.Sequence;
                    seq.AdvanceComputedTokens(work.NumScheduledTokens);
                    if (seq.NumComputedTokens < seq.NumTotalTokens) continue;
                    seq.AppendOutputToken(3);
                    if (seq.ShouldStopForLength())
                        sched.NotifyStop(seq, SequenceStatus.FinishedLengthCapped, "length", output);
                }
            }
            Assert.Equal(cfg.NumBlocks, pool.NumFreeBlocks);
        }
        // The workloads do exercise preemption (decode growth is never reserved).
        Assert.True(totalPreemptions > 0);
    }

    /// <summary>Plays the executor of a model whose device holds <paramref name="slots"/> requests: one that finds none free with its
    /// first rows is sent back to the queue, and one that ends gives its own up.</summary>
    private sealed class Device(ContinuousBatchScheduler sched, int slots)
    {
        private readonly HashSet<SequenceState> _holding = new();
        private int _steps, _refusedIn = -1;
        public List<string> Started { get; } = new();
        public Dictionary<string, int> StartedIn { get; } = new();
        public List<string> Refused { get; } = new();

        public void Step()
        {
            SchedulerOutput output = sched.Schedule();
            Assert.False(output.IsEmpty && sched.RunningCount > 0, "an empty plan with running requests");
            _steps++;
            var refused = new List<SequenceState>();
            foreach (ScheduledSequenceWork work in output.ScheduledWork)
            {
                if (!_holding.Contains(work.Sequence))
                {
                    if (_holding.Count == slots) { refused.Add(work.Sequence); continue; }
                    _holding.Add(work.Sequence);
                    Started.Add(work.Sequence.RequestId);
                    StartedIn[work.Sequence.RequestId] = _steps;
                }
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
            }
            sched.NoteStepTime(output, 5 + 0.1 * output.ScheduledWork.Sum(work => work.NumScheduledTokens));
            // (Several at first, when nothing is known of the room. After that one, to see whether there is more now that one has ended.)
            Assert.True(Refused.Count == 0 || refused.Count <= 1, $"{refused.Count} requests were tried for one place");
            foreach (SequenceState seq in refused)
            {
                Assert.True(_refusedIn < 0 || _refusedIn == _steps, $"{seq.RequestId} was tried again though no request had ended");
                _refusedIn = _steps;
                Refused.Add(seq.RequestId);
                sched.DeferForSequenceSlot(seq, output, contextTokens: 256);
            }
            foreach (SequenceState seq in output.ScheduledWork.Select(work => work.Sequence).Except(refused))
            {
                if (seq.NumComputedTokens < seq.NumTotalTokens) continue;
                seq.AppendOutputToken(3);
                if (!seq.ShouldStopForLength()) continue;
                sched.NotifyStop(seq, SequenceStatus.FinishedLengthCapped, "length", output);
                _holding.Remove(seq);
                _refusedIn = -1;
            }
        }
    }

    // Prompts and answers in mixed steps (a chunk size was chosen), or taking turns.
    private static ContinuousBatchScheduler Serving(bool turns, int numBlocks = 256)
    {
        SchedulerConfig cfg = !turns ? Config(numBlocks) : new SchedulerConfig
        {
            MaxNumRunningSequences = 4, SoloPrefillChunkSize = 64, NumBlocks = numBlocks, BlockSize = BlockSize, EnablePrefixCaching = false, StopRepetition = false,
        };
        return new ContinuousBatchScheduler(cfg, new BlockPool(cfg.NumBlocks, cfg.BlockSize, 0), NullLogger.Instance);
    }

    /// <summary>
    /// A device that holds fewer requests than the configuration allows. A long prompt that found no slot has the next one that is
    /// given back, however many shorter prompts come after it: whenever a request ended all of them were looked at again, the
    /// shortest took the only slot, and the long one never ran while others came. (One that was refused before it was tried may go
    /// first: it has its place at the front of the queue.) Nobody is tried again before a request ends.
    /// </summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(3, false)]
    [InlineData(3, true)]
    public void APromptTheDeviceHadNoSlotFor_IsTheNextToRun(int slots, bool turns)
    {
        ContinuousBatchScheduler sched = Serving(turns);
        var device = new Device(sched, slots);
        int arrivals = 0;
        for (int i = 0; i < slots; i++) sched.Submit(Sequence($"short-{arrivals++}", 10, 4 + 3 * i));
        device.Step();
        sched.Submit(Sequence("long", 400, 4));
        for (int steps = 0; !device.Started.Contains("long"); steps++)
        {
            Assert.True(steps < 200, $"the long prompt never runs: {device.Started.Count} others did, {device.Refused.Count} refusals");
            sched.Submit(Sequence($"short-{arrivals++}", 10, 4));
            device.Step();
        }
        Assert.InRange(device.Started.IndexOf("long"), slots, slots + 1);
        Assert.InRange(device.Refused.Count(id => id == "long"), 1, 2);

        // The others run in the order they came.
        while (sched.RunningCount + sched.WaitingCount > 0) device.Step();
        Assert.Equal(arrivals + 1, device.Started.Count);
        List<string> rest = device.Started.Where(id => id != "long").ToList();
        Assert.Equal(rest.OrderBy(id => int.Parse(id["short-".Length..])), rest);
    }

    /// <summary>The same where the K/V pool has no blocks for the long prompt beside the requests that run: none that came later starts before
    /// there are. (Then those the pool holds beside it start with it, or a step before.)</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void APromptThePoolHasNoRoomFor_IsTheNextToRun(bool turns)
    {
        ContinuousBatchScheduler sched = Serving(turns, numBlocks: 32);
        var device = new Device(sched, slots: int.MaxValue);
        int arrivals = 0;
        for (int i = 0; i < 2; i++) sched.Submit(Sequence($"short-{arrivals++}", 40, 4 + 3 * i));
        device.Step();
        sched.Submit(Sequence("long", 220, 4));   // 28 of the 32 blocks
        for (int steps = 0; !device.Started.Contains("long"); steps++)
        {
            Assert.True(steps < 200, $"the long prompt never runs: {device.Started.Count} others did");
            sched.Submit(Sequence($"short-{arrivals++}", 10, 4));
            device.Step();
        }
        Assert.InRange(device.Started.IndexOf("long"), 2, 4);
        Assert.All(device.Started.Skip(2), id => Assert.InRange(device.StartedIn["long"] - device.StartedIn[id], 0, 1));
    }

    /// <summary>The request there was no room for is aborted: those behind it, which waited with it, run beside the others in the next step.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AbortingWhatThereIsNoRoomFor_LetsTheOthersRun(bool turns)
    {
        ContinuousBatchScheduler sched = Serving(turns, numBlocks: 32);
        var device = new Device(sched, slots: int.MaxValue);
        for (int i = 0; i < 2; i++) sched.Submit(Sequence($"short-{i}", 40, 30));
        device.Step();
        sched.Submit(Sequence("long", 220, 4));
        sched.Submit(Sequence("behind", 10, 4));
        for (int steps = 0; steps < 3; steps++) device.Step();
        Assert.Equal(2, device.Started.Count);
        Assert.True(sched.Abort("long"));
        device.Step();
        Assert.Equal(new[] { "short-0", "short-1", "behind" }, device.Started);
    }

    /// <summary>Several requests the device has no slot for in one step go back to the queue as they came, and run in that order: each
    /// had been put at the front, so the last one ran first.</summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    [InlineData(2, true)]
    public void RequestsRefusedInOneStep_RunInTheOrderTheyCame(int slots, bool turns)
    {
        ContinuousBatchScheduler sched = Serving(turns);
        var device = new Device(sched, slots);
        for (int i = 0; i < 4; i++) sched.Submit(Sequence($"r{i}", 10, 4));
        device.Step();
        Assert.Equal(Enumerable.Range(slots, 4 - slots).Select(i => $"r{i}"), device.Refused);
        while (sched.RunningCount + sched.WaitingCount > 0) device.Step();
        Assert.Equal(new[] { "r0", "r1", "r2", "r3" }, device.Started);
    }

    /// <summary>
    /// A request ends in the very step in which the device has no slot for another: the slot goes back when the step is over, so the other
    /// has it in the next one. The refusal had also taken back what the end had said, and the other waited for one more to end.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ASlotGivenBackInTheStepThatRefusedARequest_IsItsNext(bool turns)
    {
        ContinuousBatchScheduler sched = Serving(turns);
        SequenceState stays = Sequence("stays", 10, 100), ends = Sequence("ends", 10, 1), next = Sequence("next", 10, 4);
        sched.Submit(stays);
        Run(sched.Schedule());
        sched.Submit(ends);
        sched.Submit(next);
        SchedulerOutput step = sched.Schedule();
        Assert.Subset(step.ScheduledWork.Select(work => work.Sequence).ToHashSet(), new HashSet<SequenceState> { ends, next });
        Run(step, refused: next);
        Assert.Equal((SequenceStatus.FinishedLengthCapped, SequenceStatus.Preempted), (ends.Status, next.Status));

        for (int steps = 0; next.NumComputedTokens == 0; steps++)
        {
            Assert.True(steps < 2, "it waits for yet another request to end");
            Run(sched.Schedule());
        }
        Assert.False(stays.Status.IsFinished());

        void Run(SchedulerOutput output, SequenceState refused = null) => Compute(sched, output, refused: refused);
    }

    /// <summary>
    /// A running answer waits for the device's memory. Until it goes on, or is gone, nothing new is admitted: not into what another request
    /// gives back, nor where one that only waited goes. A request that had come later held that room to its own end, and the next one
    /// after it. (It is not admitted beside the answers' step either: a part of its prompt that the prefix cache keeps is copied when it
    /// is admitted, before the answers ask.)
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void WhileAnAnswerLacksRoom_NothingNewIsAdmitted(bool turns, bool aborted)
    {
        ContinuousBatchScheduler sched = Serving(turns);
        SequenceState waits = Sequence("waits", 10, 100), ends = Sequence("ends", 10, 6), late = Sequence("late", 10, 4), gone = Sequence("gone", 10, 4);
        sched.Submit(waits);
        sched.Submit(ends);
        while (waits.OutputTokens.Count == 0 || ends.OutputTokens.Count == 0) Compute(sched, sched.Schedule());
        // (It finds no room in this step. The others arrive after it.)
        Compute(sched, sched.Schedule(), lacksRoom: waits);
        sched.Submit(late);
        sched.Submit(gone);
        int asked = 0;
        for (int steps = 0; steps < 12; steps++)
        {
            if (steps == 8) sched.Abort("gone");
            SchedulerOutput output = sched.Schedule();
            asked += output.ScheduledWork.Count(work => ReferenceEquals(work.Sequence, waits));
            Compute(sched, output, lacksRoom: waits);
            Assert.Equal(SequenceStatus.Waiting, late.Status);
        }
        Assert.True(ends.Status.IsFinished());
        Assert.Equal((12, 1), (asked, sched.RunningCount));

        if (aborted) sched.Abort("waits");
        else Compute(sched, sched.Schedule());
        sched.Schedule();
        Assert.Equal(SequenceStatus.Running, late.Status);
    }

    /// <summary>Plays the executor for one step.</summary>
    /// <param name="refused">The device has no slot for this one's first rows.</param>
    /// <param name="lacksRoom">This one's slot has no room to grow: it waits in its place.</param>
    private static void Compute(ContinuousBatchScheduler sched, SchedulerOutput output, SequenceState refused = null, SequenceState lacksRoom = null)
    {
        int ran = 0;
        foreach (ScheduledSequenceWork work in output.ScheduledWork)
        {
            SequenceState seq = work.Sequence;
            if (ReferenceEquals(seq, refused) || ReferenceEquals(seq, lacksRoom)) continue;
            ran++;
            seq.AdvanceComputedTokens(work.NumScheduledTokens);
            if (seq.NumComputedTokens < seq.NumTotalTokens) continue;
            seq.AppendOutputToken(3);
            if (seq.ShouldStopForLength()) sched.NotifyStop(seq, SequenceStatus.FinishedLengthCapped, "length", output);
        }
        if (refused != null) sched.DeferForSequenceSlot(refused, output, contextTokens: 256);
        sched.NoteStepTime(output, 5 + 0.1 * output.ScheduledWork.Sum(work => work.NumScheduledTokens), stalled: ran == 0 && refused == null,
            answerLacksRoom: output.ScheduledWork.Exists(work => ReferenceEquals(work.Sequence, lacksRoom)));
    }

    [Fact]
    public void OlderSequence_StillPreemptsTheNewestWhenItNeedsBlocks()
    {
        // Mirror image: the OLD sequence needs the block, so the newest yields.
        var cfg = Config(numBlocks: 4);
        var pool = new BlockPool(cfg.NumBlocks, cfg.BlockSize, 0);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var old = Sequence("old", 16, 8);
        var newer = Sequence("new", 15, 8);
        sched.Submit(old);
        sched.Submit(newer);

        var prefill = sched.Schedule();
        foreach (var work in prefill.ScheduledWork)
        {
            work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
            work.Sequence.AppendOutputToken(3);
        }

        var decode = sched.Schedule();

        Assert.Equal(new[] { "new" }, decode.PreemptedRequestIds);
        Assert.Same(old, Assert.Single(decode.ScheduledWork).Sequence);
        Assert.Equal(SequenceStatus.Preempted, newer.Status);
    }

    [Fact]
    public void NewerDecode_NeverEvictsAnOlderPrefill_ThatIsNotYetScheduled()
    {
        // Sn follows construction, not submission: build "old" first, submit it
        // second. "new" prefills alone and decodes; "old" is admitted while "new"
        // decodes and prefills in 8-token chunks (the mixed-step cap). Decode runs
        // first, so when "new" needs its third block "old" is not yet part of the
        // step - exactly where rank-blind victim selection used to evict the older
        // prefill for the newer decode.
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 64,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = 8,
            SoloPrefillChunkSize = 64,
            NumBlocks = 4,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
            DecodeQuantumTokens = 1,
            StopRepetition = false,
        };
        var pool = new BlockPool(cfg.NumBlocks, cfg.BlockSize, 0);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var old = Sequence("old", 24, 8);
        var newer = Sequence("new", 7, 16);
        Assert.True(old.Sn < newer.Sn);

        void Apply(SchedulerOutput output)
        {
            foreach (var work in output.ScheduledWork)
            {
                var seq = work.Sequence;
                seq.AdvanceComputedTokens(work.NumScheduledTokens);
                if (seq.NumComputedTokens < seq.NumTotalTokens) continue;
                seq.AppendOutputToken(3);
                if (seq.ShouldStopForLength())
                    sched.NotifyStop(seq, SequenceStatus.FinishedLengthCapped, "length", output);
            }
        }

        sched.Submit(newer);
        Apply(sched.Schedule());
        sched.Submit(old);

        SchedulerOutput contested = null;
        for (int step = 0; step < 64 && contested == null; step++)
        {
            var output = sched.Schedule();
            if (output.PreemptedRequestIds.Count > 0)
                contested = output;
            Apply(output);
        }

        Assert.NotNull(contested);
        Assert.Equal(new[] { "new" }, contested.PreemptedRequestIds);
        Assert.Contains(contested.ScheduledWork, w => ReferenceEquals(w.Sequence, old));
    }
}
