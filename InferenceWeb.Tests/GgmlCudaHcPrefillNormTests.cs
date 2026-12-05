// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaHcPrefillNormTests
{
    private const int Hidden = 2048, Groups = 4, Width = Hidden * Groups;
    private const float Epsilon = 1e-6f;

    [CudaTheory(GgmlBackend = BackendType.GgmlCuda)]
    [InlineData(127, true)]
    [InlineData(128, true)]
    [InlineData(257, true)]
    [InlineData(2048, true)]
    [InlineData(129, false)]
    public unsafe void FusedScatterAndNormMatchGgmlOnReplay(int rows, bool sameNorm)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        bool expectScatter = rows >= 128 && CudaDevice.GetDevice(0).ComputeCapabilityMajor == 12
            && Environment.GetEnvironmentVariable("TS_GGML_CUDA_HC_PREFILL_NORM") != "0"
            && Environment.GetEnvironmentVariable("TS_GGML_HC_OPS")?.StartsWith('0') != true;
        using var reference = new GgmlGraph(64, replayable: true);
        using var candidate = new GgmlGraph(64, replayable: true);
        int[] referenceInputs = Build(reference, optimized: false, out int referenceScatter, out int referenceNorm);
        int[] candidateInputs = Build(candidate, optimized: true, out int candidateScatter, out int candidateNorm);

        var residual = new float[rows * Width];
        var block = new float[rows * Hidden];
        var injection = new float[rows * Groups];
        var gamma = new float[Width];
        var before = new float[residual.Length];
        var after = new float[residual.Length];
        var normBefore = new float[residual.Length];
        var normAfter = new float[residual.Length];
        var random = new Random(448);
        void Fill(float[] values, float amplitude, float offset)
        {
            for (int i = 0; i < values.Length; i++) values[i] = offset + amplitude * (2 * random.NextSingle() - 1);
        }

        fixed (float* res = residual, b = block, inject = injection, g = gamma,
                expected = before, actual = after, expectedNorm = normBefore, actualNorm = normAfter)
        {
            long[] bytes = [4L * residual.Length, 4L * block.Length, 4L * injection.Length, 4L * gamma.Length];
            nint[] data = [(nint)res, (nint)b, (nint)inject, (nint)g];
            reference.Output(referenceScatter, (nint)expected, bytes[0]);
            reference.Output(referenceNorm, (nint)expectedNorm, bytes[0]);
            candidate.Output(candidateScatter, (nint)actual, bytes[0]);
            candidate.Output(candidateNorm, (nint)actualNorm, bytes[0]);
            for (int replay = 0; replay < 2; replay++)
            {
                Fill(residual, replay == 0 ? 3f : 0.005f, 0f);
                Fill(block, 2.4f, 0f);
                Fill(injection, 8f, 0f);
                Fill(gamma, 0.13f, 1f);
                Assert.True(reference.Run(referenceInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.True(candidate.Run(candidateInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.True(MemoryMarshal.Cast<float, int>(before.AsSpan()).SequenceEqual(MemoryMarshal.Cast<float, int>(after.AsSpan())),
                    $"F32 residual bits differ after run {replay}");
                Assert.True(MemoryMarshal.Cast<float, int>(normBefore.AsSpan()).SequenceEqual(MemoryMarshal.Cast<float, int>(normAfter.AsSpan())),
                    $"F32 normalized bits differ after run {replay}");
            }
        }

        int[] Build(GgmlGraph graph, bool optimized, out int scatter, out int norm)
        {
            graph.MarkBackendFusions();
            int Input(params long[] ne) => graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, ne, 0, 0);
            int src = Input(Width, rows), b = Input(Hidden, rows), inject = Input(Groups, rows), gamma = Input(Width);
            int Reshape(int n, params long[] ne) => graph.Op(GgmlGraphOp.Reshape, [n], ne);
            int Scale(int n, float value) => graph.Op(GgmlGraphOp.Scale, [n], [], [value]);

            Assert.Equal(optimized && expectScatter,
                graph.FusedBegin((int)GraphFusion.HcScatter, optimized ? [src, b, inject, gamma] : [src, b, inject],
                    [Hidden, Groups], [Epsilon]));
            int gate = Scale(graph.Op(GgmlGraphOp.Sigmoid, Scale(inject, 1f / Groups)), 2f);
            int scaled = graph.Op(GgmlGraphOp.MulMat, Reshape(b, 1, Hidden, rows), Reshape(gate, 1, Groups, rows));
            scatter = graph.Op(GgmlGraphOp.Add, src, Reshape(scaled, Width, rows));
            graph.FusedEnd([scatter]);

            float eps = sameNorm ? Epsilon : 0.01f;
            Assert.Equal(optimized && expectScatter && sameNorm,
                graph.FusedBegin((int)GraphFusion.HcNorm, [scatter, gamma], [Hidden, Groups], [eps]));
            int grouped = Reshape(scatter, Hidden, Groups, rows);
            int scaledRows = graph.Op(GgmlGraphOp.RmsNorm, [grouped], [], [eps]);
            norm = Reshape(graph.Op(GgmlGraphOp.Mul, scaledRows, Reshape(gamma, Hidden, Groups)), Width, rows);
            graph.FusedEnd([norm]);
            return [src, b, inject, gamma];
        }
    }
}
