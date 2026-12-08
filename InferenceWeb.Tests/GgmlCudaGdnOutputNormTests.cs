// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaGdnOutputNormTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public void ReplayedGatedNormMatchesGgmlWithStridedProjection(bool sigmoid)
        => AssertGatedNormMatchesGgml(sigmoid, prefill: false);

    [GgmlFact(BackendType.GgmlCuda)]
    public void OneShotPrefillGatedNormMatchesGgmlBeyondTheDecodeLimit()
        => AssertGatedNormMatchesGgml(sigmoid: true, prefill: true);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public void OneShotPackedPrefillGatedNormMatchesGgmlWithStridedProjection(bool sigmoid)
        => AssertGatedNormMatchesGgml(sigmoid, prefill: true, packed: true);

    private static unsafe void AssertGatedNormMatchesGgml(bool sigmoid, bool prefill, bool packed = false)
    {
        const int width = 128;
        int heads = prefill ? 32 : 7, rows = packed ? 1024 : prefill ? 651 : 16, elements = width * heads * rows;
        bool strides = !prefill || packed;
        int pitch = strides ? (heads + 3) * width : heads * width, gateOffset = strides ? 2 * width : 0;
        const long elementBytes = sizeof(float);
        long size = elements * elementBytes;
        const float eps = 1e-6f;
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var scores = new float[elements];
        var projection = new float[pitch * rows];
        var gamma = new float[width];
        var actual = new float[elements];
        var expected = new float[elements];
        var random = new Random(100);
        for (int i = 0; i < gamma.Length; i++) gamma[i] = 0.75f + random.NextSingle();
        fixed (float* x = scores, z = projection, w = gamma, output = actual, reference = expected)
        {
            nint weight = (nint)w;
            using var control = new GgmlGraph(64, replayable: !prefill);
            using var candidate = new GgmlGraph(64, replayable: !prefill);
            int[] Build(GgmlGraph g, bool fuse, nint result)
            {
                int xLeaf = g.Leaf(GgmlLeafRole.Input, GgmlType.F32, [width, heads, rows], 0, size);
                int zLeaf = g.Leaf(GgmlLeafRole.Input, GgmlType.F32, [pitch, rows], 0, pitch * rows * elementBytes);
                int scale = g.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [width], weight, width * elementBytes);
                int gate = g.Op(GgmlGraphOp.View, [zLeaf], [3, width, heads, rows, 1, width * elementBytes,
                    pitch * elementBytes, 0, gateOffset * elementBytes]);
                if (fuse)
                {
                    long[] options = prefill ? [sigmoid ? 1 : 0, packed ? 2 : 1] : [sigmoid ? 1 : 0];
                    Assert.Equal(Environment.GetEnvironmentVariable("TS_GGML_CUDA_GDN_GATED_NORM") == "1",
                        g.FusedBegin((int)GraphFusion.GatedRmsNorm, [xLeaf, gate, scale], options, [eps]));
                }
                int norm = g.Op(GgmlGraphOp.Mul, g.Op(GgmlGraphOp.RmsNorm, [xLeaf], [], [eps]), scale);
                int zCont = g.Op(GgmlGraphOp.Cont, gate);
                int final = g.Op(GgmlGraphOp.Mul, norm, g.Op(sigmoid ? GgmlGraphOp.Sigmoid : GgmlGraphOp.Silu, zCont));
                if (fuse) g.FusedEnd([final]);
                g.Output(final, result, size);
                return [xLeaf, zLeaf];
            }

            int[] controlInputs = Build(control, false, (nint)reference);
            int[] candidateInputs = Build(candidate, true, (nint)output);
            for (int replay = 0; replay < (prefill ? 1 : 4); replay++)
            {
                for (int i = 0; i < scores.Length; i++) scores[i] = (random.NextSingle() - 0.5f) / (replay + 1);
                for (int i = 0; i < projection.Length; i++) projection[i] = (random.NextSingle() - 0.5f) * 8;
                Assert.True(control.Run(controlInputs, [(nint)x, (nint)z], [size, pitch * rows * elementBytes]), GgmlBasicOps.LastNativeError());
                Assert.True(candidate.Run(candidateInputs, [(nint)x, (nint)z], [size, pitch * rows * elementBytes]), GgmlBasicOps.LastNativeError());
                for (int i = 0; i < actual.Length; i++)
                    Assert.InRange(MathF.Abs(actual[i] - expected[i]), 0f, 8e-6f);
            }
        }
    }
}
