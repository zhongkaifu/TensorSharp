// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaDFlashSelectorTop16Tests
{
    private const string Flag = "TS_GGML_CUDA_DFLASH_SELECTOR_TOP16";
    private const int Vocabulary = 248320;
    private const int Picks = 16;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(8)]
    public unsafe void OrderedCandidatesMatchArgsortOnFirstRunAndReplay(int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        using var environment = new NativeEnvScope();
        using var reference = new GgmlGraph(64, replayable: true);
        using var lowered = new GgmlGraph(64, replayable: true);
        environment.Set(Flag, "0");
        (int referenceInput, int referenceOutput) = Build(reference, Vocabulary, rows, expectedLowering: false);
        environment.Set(Flag, "1");
        (int loweredInput, int loweredOutput) = Build(lowered, Vocabulary, rows, expectedLowering: true);

        var logits = new float[Vocabulary * rows];
        var expected = new float[Picks * rows];
        var actual = new float[expected.Length];
        fixed (float* source = logits, referenceResult = expected, loweredResult = actual)
        {
            reference.Output(referenceOutput, (nint)referenceResult, expected.LongLength * sizeof(float));
            lowered.Output(loweredOutput, (nint)loweredResult, actual.LongLength * sizeof(float));
            for (int run = 0; run < 4; ++run)
            {
                FillLogits(logits, rows, run);
                Assert.True(reference.Run([referenceInput], [(nint)source], [logits.LongLength * sizeof(float)]), GgmlBasicOps.LastNativeError());
                Assert.True(lowered.Run([loweredInput], [(nint)source], [logits.LongLength * sizeof(float)]), GgmlBasicOps.LastNativeError());
                // Candidate IDs are converted to F32 on download and are exactly representable.
                Assert.Equal(expected, actual);
            }
        }
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void UnrelatedShapesLeaveTopKToTheStandardGraph()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        using var environment = new NativeEnvScope();
        environment.Set(Flag, "1");
        using var otherVocabulary = new GgmlGraph(64, replayable: true);
        using var nonReplayable = new GgmlGraph(64, replayable: false);
        Build(otherVocabulary, Vocabulary - 256, 4, expectedLowering: false);
        Build(nonReplayable, Vocabulary, 4, expectedLowering: false);
    }

    private static (int Input, int Output) Build(GgmlGraph graph, int columns, int rows, bool expectedLowering)
    {
        int input = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [columns, rows], 0, (long)columns * rows * sizeof(float));
        Assert.Equal(expectedLowering, graph.FusedBegin((int)GraphFusion.DFlashSelectorTop16, [input], [], []));
        int output = graph.Op(GgmlGraphOp.Cont, graph.Op(GgmlGraphOp.TopK, [input], [Picks]));
        graph.FusedEnd([output]);
        return (input, output);
    }

    private static void FillLogits(float[] logits, int rows, int run)
    {
        Array.Fill(logits, float.NegativeInfinity);
        for (int row = 0; row < rows; ++row)
        {
            // Ties extend through the cutoff and span many tiles. Each replay and row uses different IDs.
            for (int i = 0; i < 36; ++i)
            {
                int token = (128 * row + 59 * run + i * 8191) % Vocabulary;
                logits[row * Vocabulary + token] = run switch
                {
                    0 => i % 2 == 0 ? 0f : BitConverter.Int32BitsToSingle(int.MinValue),
                    1 => i / 12,
                    2 => i - 18,
                    _ => i % 3 == 0 ? float.PositiveInfinity : BitConverter.Int32BitsToSingle(0x7fc00000 + i % 4),
                };
            }
        }
    }
}
