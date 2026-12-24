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
