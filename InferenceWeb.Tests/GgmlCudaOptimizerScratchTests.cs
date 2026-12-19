// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml-cuda's graph optimizer (ggml >= 1.3) asks for scheduler scratch (ggml_backend_graph_optimize_params.add_scratch):
/// a fused RMS_NORM -> MUL also writes its rows as q8_1 there, and the decode-size quantized products that read the MUL
/// take them instead of quantizing their input again (ggml-cuda's [TAG_CONVERT_SCRATCH]). TensorSharp's graph builder
/// allocates its graphs itself, so it places that scratch in the graph the way ggml's scheduler does
/// (ggml_ops_graph_optimize.cpp). A program that asks for the backend's fusions (GraphProgram.BackendFusions) and
/// normalizes the input of its quantized projections is the case: every DeepSeek V4.1 and gpt-oss step on ggml_cuda.
/// </summary>
public sealed class GgmlCudaOptimizerScratchTests
{
    private const int Hidden = 2048, Out = 512;
    private const float Epsilon = 1e-6f;

    private readonly ITestOutputHelper _output;

    public GgmlCudaOptimizerScratchTests(ITestOutputHelper output) => _output = output;

    /// <summary>The same program with and without the backend's fusions: the projections' bits agree on every width, the
    /// mat-vec widths that take the q8_1 rows (up to 8) and wider ones that do not, over replays with new inputs; and the
    /// fused program holds the scratch the optimizer asked for (two more nodes: the scratch before the norm, its release
    /// after the last product).</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(64)]
    public unsafe void NormalizedProjectionsKeepTheirBitsWithTheOptimizersScratch(int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var rng = new Random(1318 + rows);
        byte[] q8 = QuantizedWeight(GgmlType.Q8_0, rng), q4 = QuantizedWeight(GgmlType.Q4_0, rng), q8b = QuantizedWeight(GgmlType.Q8_0, rng);
        var x = new float[Hidden * rows];
        var gamma = new float[Hidden];
        var expected = new float[3][];
        var actual = new float[3][];
        for (int i = 0; i < 3; i++)
        {
            expected[i] = new float[Out * rows];
            actual[i] = new float[Out * rows];
        }

        fixed (byte* w0 = q8, w1 = q4, w2 = q8b)
        fixed (float* input = x, scale = gamma, e0 = expected[0], e1 = expected[1], e2 = expected[2],
               a0 = actual[0], a1 = actual[1], a2 = actual[2])
        {
            nint[] weights = [(nint)w0, (nint)w1, (nint)w2];
            try
            {
                using var reference = new GgmlGraph(64, replayable: true);
                using var candidate = new GgmlGraph(64, replayable: true);
                int[] referenceInputs = Build(reference, fusions: false, [(nint)e0, (nint)e1, (nint)e2]);
                int[] candidateInputs = Build(candidate, fusions: true, [(nint)a0, (nint)a1, (nint)a2]);
                nint[] data = [(nint)input, (nint)scale];
                long[] bytes = [x.LongLength * sizeof(float), gamma.LongLength * sizeof(float)];
                for (int replay = 0; replay < 3; replay++)
                {
                    for (int i = 0; i < x.Length; i++) x[i] = (replay == 1 ? 40f : 1.5f) * (2 * rng.NextSingle() - 1);
                    for (int i = 0; i < gamma.Length; i++) gamma[i] = 0.6f + 0.8f * rng.NextSingle();
                    Assert.True(reference.Run(referenceInputs, data, bytes), GgmlBasicOps.LastNativeError());
                    Assert.True(candidate.Run(candidateInputs, data, bytes), GgmlBasicOps.LastNativeError());
                    for (int p = 0; p < 3; p++)
                        Assert.True(MemoryMarshal.AsBytes(expected[p].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual[p].AsSpan())),
                            $"projection {p} differs with the backend's fusions at width {rows}, replay {replay}");
                }

                long[] withoutFusions = reference.Census(), withFusions = candidate.Census();
                Assert.NotNull(withoutFusions);
                Assert.NotNull(withFusions);
                _output.WriteLine($"width {rows}: 3 replays bit-equal; nodes {withFusions[0]} with the backend's fusions, " +
                    $"{withoutFusions[0]} without; compute memory {withFusions[6]:N0} / {withoutFusions[6]:N0} bytes");
                Assert.True(withFusions[0] >= withoutFusions[0] + 2,
                    $"the fused program has {withFusions[0]} nodes, the plain one {withoutFusions[0]}: no scheduler scratch was placed");
            }
            finally
            {
                foreach (nint w in weights) GgmlBasicOps.InvalidateHostBuffer(w);
            }

            int[] Build(GgmlGraph graph, bool fusions, nint[] results)
            {
                if (fusions) graph.MarkBackendFusions();
                int input = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden, rows], 0, 0);
                int gammaInput = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden], 0, 0);
                int normalized = graph.Op(GgmlGraphOp.Mul, graph.Op(GgmlGraphOp.RmsNorm, [input], [], [Epsilon]), gammaInput);
                int[] types = [GgmlType.Q8_0, GgmlType.Q4_0, GgmlType.Q8_0];
                for (int p = 0; p < 3; p++)
                {
                    long weightBytes = p == 1 ? q4.LongLength : q8.LongLength;
                    int weight = graph.Leaf(GgmlLeafRole.Weight, types[p], [Hidden, Out], weights[p], weightBytes);
                    int product = graph.Op(GgmlGraphOp.MulMat, weight, normalized);
                    graph.Output(product, results[p], (long)Out * rows * sizeof(float));
                }
                return [input, gammaInput];
            }
        }
    }

    /// <summary>Random Q8_0 (fp16 scale, 32 int8) or Q4_0 (fp16 scale, 16 bytes of nibbles) blocks with small scales.</summary>
    private static byte[] QuantizedWeight(int type, Random rng)
    {
        int blockBytes = type == GgmlType.Q8_0 ? 34 : 18;
        var data = new byte[(long)Out * Hidden / 32 * blockBytes];
        rng.NextBytes(data);
        for (int block = 0; block < data.Length / blockBytes; block++)
        {
            var d = (System.Half)(0.0005f * (1 + block % 7));
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(block * blockBytes), BitConverter.HalfToUInt16Bits(d));
        }
        return data;
    }
}
