// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Steps whose graph finds no device memory beside running requests. A verify is declined and its requests decode plainly, from the
// state before its window and in the memory of its buffers; replies that find none together take turns. The failure is raised where
// the device raises it: the step is traced, its inputs are made, nothing has run.
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

public sealed class StepsWithoutRoomTests : IDisposable
{
    private static readonly string[] Ids = { "a", "b" };
    private static readonly int[][] Prompts = { new[] { 41, 57, 9, 130, 77, 63, 18 }, new[] { 90, 12, 33, 71, 25 } };
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-steps-without-room-" + Guid.NewGuid().ToString("N"));

    public StepsWithoutRoomTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [Fact]
    public void AVerifyWithoutRoomLeavesThePlainStepItsHistory() => AssertDeclinedVerifyChangesNothing(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCuda)]
    public void AVerifyWithoutRoomLeavesThePlainStepItsHistoryOnCuda() => AssertDeclinedVerifyChangesNothing(BackendType.GgmlCuda);

    /// <summary>Two requests verify and commit a window; the next one finds no memory twice and is declined. The plain steps in its
    /// place give the logits of a run that never asked for it, bit for bit.</summary>
    private void AssertDeclinedVerifyChangesNothing(BackendType backend)
    {
        List<int[]> expected = Run(backend, (_, _) => { });
        int refused = 0;
        List<int[]> actual = Run(backend, (model, positions) =>
        {
            model.GraphAllocationFailureForTests = (_, snapshots) => snapshots && ++refused > 0;
            // (Another width than the committed window's, whose graph is kept with its memory.)
            Assert.False(((IBatchedSpeculativeTarget)model).TryBatchedSpecVerify(Ids, positions, 4, [60, 61, 62, 63, 70, 71, 72, 73],
                new int[8], features: null!));
        });
        Assert.Equal(2, refused);   // the verify, and once more with everything idle given back
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void AVerifyWithoutRoomGivesItsBuffersBack() => AssertDeclinedVerifyMakesRoom(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCuda)]
    public void AVerifyWithoutRoomGivesItsBuffersBackOnCuda() => AssertDeclinedVerifyMakesRoom(BackendType.GgmlCuda);

    /// <summary>A declined verify leaves no window's buffers behind, and the same requests are not asked for one as wide again: eight
    /// rows found no room, so four in all from here on.</summary>
    private void AssertDeclinedVerifyMakesRoom(BackendType backend) => Run(backend, (model, positions) =>
    {
        var verifier = (IBatchedSpeculativeTarget)model;
        Assert.True(verifier.BatchedSpecWindow(1) > 4 && verifier.BatchedSpecWindow(2) >= 4);
        Assert.True(model.RunningWindowBufferBytesForTests > 0, "the committed window left no buffers");
        model.GraphAllocationFailureForTests = (_, snapshots) => snapshots;

        Assert.False(verifier.TryBatchedSpecVerify(Ids, positions, 4, [60, 61, 62, 63, 70, 71, 72, 73], new int[8], features: null!));

        Assert.Equal(0, model.RunningWindowBufferBytesForTests);
        Assert.Equal((2, 4), (verifier.BatchedSpecWindow(2), verifier.BatchedSpecWindow(1)));
    });

    /// <summary>Once the requests of a verify without room have ended, the next ones take their whole window again. Refused again, as
    /// many requests together wait for twice as many to end before they try (fewer do not), and a verify that ran ends that.</summary>
    [Fact]
    public void TheNextRequestsVerifyAtTheirWholeWindow()
    {
        using Qwen4ExpRuntimeModel model = Create(BackendType.Cpu);
        var verifier = (IBatchedSpeculativeTarget)model;
        (int, int) Windows() => (verifier.BatchedSpecWindow(2), verifier.BatchedSpecWindow(1));
        (int, int) whole = Windows();
        void Refused()
        {
            int[] positions = Start(model);
            model.GraphAllocationFailureForTests = (_, snapshots) => snapshots;
            Assert.False(verifier.TryBatchedSpecVerify(Ids, positions, 2, [60, 61, 70, 71], new int[4], features: null!));
            model.GraphAllocationFailureForTests = null;
            Assert.Equal((0, 2), Windows());
        }
        void End(params string[] ids)
        {
            foreach (string id in ids) model.OnSequenceReleased(id);
        }

        Refused();
        End("a");
        Assert.Equal((0, 2), Windows());
        End("b");
        Assert.Equal(whole, Windows());

        Refused();
        End("a", "b");
        Assert.Equal((0, whole.Item2), Windows());
        Start(model);
        End("a", "b");
        Assert.Equal(whole, Windows());

        int[] at = Start(model);
        Assert.True(verifier.TryBatchedSpecVerify(Ids, at, 2, [60, 61, 70, 71], new int[4], features: null!));
        verifier.CommitBatchedSpecVerify(Ids, at, [1, 1]);
        End("a", "b");
        Refused();
        End("a", "b");
        Assert.Equal(whole, Windows());
    }

    [Fact]
    public void APlainStepTakesTheVerifyBuffersOfRunningRequests() => AssertPlainStepTakesVerifyBuffers(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCuda)]
    public void APlainStepTakesTheVerifyBuffersOfRunningRequestsOnCuda() => AssertPlainStepTakesVerifyBuffers(BackendType.GgmlCuda);

    /// <summary>A plain step finds no memory while running requests keep a committed window's buffers: it takes them and runs, to
    /// the logits of a run with room.</summary>
    private void AssertPlainStepTakesVerifyBuffers(BackendType backend)
    {
        List<int[]> expected = Run(backend, (_, _) => { });
        int refused = 0;
        List<int[]> actual = Run(backend, (model, _) =>
        {
            Assert.True(model.RunningWindowBufferBytesForTests > 0, "the committed window left no buffers");
            model.GraphAllocationFailureForTests = (_, _) => model.RunningWindowBufferBytesForTests > 0 && ++refused > 0;
        });
        Assert.Equal(1, refused);
        Assert.Equal(expected, actual);
    }

    /// <summary>Three requests reply and no step of theirs finds memory, whole or in pieces, while all three hold a slot: the one
    /// admitted last gives its slot back, waits for another to finish and computes its prompt and output again. Every stream is that
    /// of a run with room, the token drawn for the step that never ran in it once. All three had failed.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public async Task RepliesWithoutRoomTogetherWaitForEachOther(int after)
    {
        const int Reply = 12;
        int[][] prompts = [.. Prompts, [12, 80, 44, 15, 99, 23]];
        async Task<(int[][] Streams, int[] Preemptions, int Refused)> Serve(bool full)
        {
            using Qwen4ExpRuntimeModel model = Create(BackendType.Cpu);
            var cfg = new SchedulerConfig
            {
                MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 64, BlockSize = 16,
                EnablePrefixCaching = false, StopRepetition = false,
            };
            SequenceState[] requests = prompts.Select((p, i) => new SequenceState($"req{i}", p, Reply, cfg.BlockSize, SamplingConfig.Greedy)).ToArray();
            int refused = 0;
            if (full)
                model.ForwardAllocationFailureForTests = (_, counts) => counts.All(c => c == 1) && requests[0].OutputTokens.Count >= after
                    && model.RunningSlotCountForTests > 2 && ++refused > 0;
            using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
            var gate = new ComputeGate();
            gate.Close();   // admitted at one step
            engine.ComputeGate = gate;
            List<InferenceRequestHandle> handles = requests.Select(r => engine.SubmitRequest(r)).ToList();
            gate.Open();
            int[][] streams = await Task.WhenAll(handles.Select(async handle =>
            {
                var tokens = new List<int>();
                await foreach (int token in handle.Tokens.ReadAllAsync()) tokens.Add(token);
                await handle.Completion;
                return tokens.ToArray();
            })).WaitAsync(TimeSpan.FromMinutes(2));
            return (streams, requests.Select(r => r.PreemptionCount).ToArray(), refused);
        }
        var plain = await Serve(full: false);
        var turns = await Serve(full: true);
        Assert.All(plain.Streams, stream => Assert.Equal(Reply, stream.Length));
        Assert.True(turns.Refused > 0, "no step was refused");
        Assert.Equal(new[] { 0, 0, 1 }, turns.Preemptions);
        Assert.Equal(plain.Streams, turns.Streams);
    }

    /// <summary>Both prompts, a verified window of which each request keeps a row, <paramref name="then"/>, and three plain steps:
    /// their logits' bits.</summary>
    private List<int[]> Run(BackendType backend, Action<Qwen4ExpRuntimeModel, int[]> then)
    {
        using Qwen4ExpRuntimeModel model = Create(backend);
        var verifier = (IBatchedSpeculativeTarget)model;
        int[] positions = Start(model);
        Assert.True(verifier.TryBatchedSpecVerify(Ids, positions, 3, [50, 51, 52, 80, 81, 82], new int[6], features: null!));
        verifier.CommitBatchedSpecVerify(Ids, positions, [1, 2]);
        positions = [positions[0] + 1, positions[1] + 2];

        then(model, (int[])positions.Clone());

        var steps = new List<int[]>();
        foreach (int[] tokens in new[] { new[] { 60, 70 }, new[] { 22, 35 }, new[] { 44, 58 } })
        {
            var logits = new float[2][];
            Assert.True(((IUnifiedBatchModel)model).TryForwardUnified(Ids, [[tokens[0]], [tokens[1]]], (int[])positions.Clone(), logits));
            steps.AddRange(logits.Select(row => row.Select(BitConverter.SingleToInt32Bits).ToArray()));
            positions = [positions[0] + 1, positions[1] + 1];
        }
        return steps;
    }

    private static int[] Start(Qwen4ExpRuntimeModel model)
    {
        var unified = (IUnifiedBatchModel)model;
        foreach (string id in Ids) Assert.Equal(0, unified.EnsureSequenceSlot(id, 128));
        Assert.True(unified.TryForwardUnified(Ids, Prompts, [0, 0], new float[2][]));
        return Prompts.Select(prompt => prompt.Length).ToArray();
    }

    private Qwen4ExpRuntimeModel Create(BackendType backend)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Path.Combine(_dir, "q4e.gguf");
        if (!File.Exists(path)) Qwen4ExpSyntheticModelBuilder.Write(path, indexerTopK: 64);
        return new Qwen4ExpRuntimeModel(path, backend);
    }
}
