// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_cuda's one-shot graphs share their device's reused compute memory (alloc_graph_reuse_gallocr), and a one-shot graph
/// that hands the host nothing (a whole-layer stage whose rows go on as kept outputs) returns with its work queued; a stage
/// hand-off then copies its kept output out of that memory on the device's stream. The next one-shot graph on the device
/// uploads its inputs into the same memory through a stream neither is ordered with (ggml_backend_tensor_set), so it waits
/// for both first (tsg_cuda_oneshot_wait). Here the queued run is long (a chain of exact permutation products, hundreds of
/// milliseconds on an A40) and the next graph's input covers its memory with NaN as soon as the run returns: without the wait
/// the products after that upload read NaN and so do the handed rows; with it the rows are the chain's exact values.
/// </summary>
public sealed class GgmlOneShotOrderingTests(ITestOutputHelper output)
{
    // The chain: Y <- P * Y, Products times, P a cyclic shift of N rows; Y starts as M columns of small integers, so every
    // product is exact in F32 and TF32 alike (one 1 * v and zeros a sum) and the result is V's rows shifted by Products.
    private const int N = 4096, M = 2048, Products = 256, Rounds = 3;

    [GgmlFact(BackendType.GgmlCuda)]
    public void AOneShotGraphsUploadWaitsForAKeptRunStillQueuedInTheSharedComputeMemory()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var target = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);

        var shift = new float[(long)N * N];
        for (int i = 0; i < N; i++) shift[(long)i * N + (i + 1) % N] = 1;
        var values = new float[(long)N * M];
        for (int j = 0; j < M; j++)
            for (int i = 0; i < N; i++)
                values[(long)j * N + i] = (i * 7 + j * 13) % 2001 - 1000;
        // The next graph's input is the size of the chain's inputs (it fits the memory the chain grew: no reallocation, which
        // would synchronize the device), and it lands where they are.
        var poison = new float[(long)N * (N + M)];
        Array.Fill(poison, float.NaN);

        // Round 0 also grows the shared memory and the hand-off's buffers (their first allocations may synchronize); every
        // round is held to the exact values.
        for (int round = 0; round < Rounds; round++)
        {
            var chain = new GraphProgramBuilder(record: true);
            int p = chain.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { N, N }, IntPtr.Zero, (long)N * N * sizeof(float));
            int v = chain.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { N, M }, IntPtr.Zero, (long)N * M * sizeof(float));
            int y = v;
            for (int t = 0; t < Products; t++) y = chain.Op(GraphOp.MulMat, p, y);
            chain.Output(y, (long)N * M);

            var next = new GraphProgramBuilder(record: true);
            int z = next.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { N, N + M }, IntPtr.Zero, poison.LongLength * sizeof(float));
            next.Output(next.Op(GraphOp.SumRows, z), N + M);

            // Both compiled first: nothing but the hand-off between the chain's return and the next graph's upload.
            using IGraphPlan queued = executor.Compile(chain.ToProgram(replayable: false, reorder: false));
            using IGraphPlan after = executor.Compile(next.ToProgram(replayable: false, reorder: false));
            var stage = (IGraphStageOutputs)queued;
            stage.DeviceOutputs = new[] { 0 };

            GCHandle hp = GCHandle.Alloc(shift, GCHandleType.Pinned), hv = GCHandle.Alloc(values, GCHandleType.Pinned);
            GCHandle hz = GCHandle.Alloc(poison, GCHandleType.Pinned);
            Tensor moved;
            var watch = System.Diagnostics.Stopwatch.StartNew();
            double returned, uploaded;
            try
            {
                Assert.True(queued.Run(new[] { p, v }, new[] { hp.AddrOfPinnedObject(), hv.AddrOfPinnedObject() },
                    new[] { (long)shift.Length * sizeof(float), (long)values.Length * sizeof(float) }), queued.LastError);
                returned = watch.Elapsed.TotalMilliseconds;
                using (Tensor kept = stage.TakeOutput(0))
                {
                    moved = executor.HandOff(kept, target, out GraphHandOffPath path);
                    Assert.True(moved != null, "ggml_cuda handed no rows");
                    Assert.Equal(GraphHandOffPath.SameDevice, path);
                }
                Assert.True(after.Run(new[] { z }, new[] { hz.AddrOfPinnedObject() }, new[] { poison.LongLength * sizeof(float) }),
                    after.LastError);
                uploaded = watch.Elapsed.TotalMilliseconds;
            }
            finally
            {
                hp.Free();
                hv.Free();
                hz.Free();
            }

            using (moved)
            {
                float[] got = moved.GetElementsAsFloat(N * M);
                double done = watch.Elapsed.TotalMilliseconds;
                long wrong = 0, nan = 0, first = -1;
                for (long k = 0; k < got.LongLength; k++)
                {
                    long i = k % N, j = k / N;
                    float want = values[j * N + (i + Products) % N];
                    if (BitConverter.SingleToInt32Bits(got[k]) == BitConverter.SingleToInt32Bits(want)) continue;
                    if (float.IsNaN(got[k])) nan++;
                    if (first < 0) first = k;
                    wrong++;
                }
                output.WriteLine($"round {round}: chain returned at {returned:F1} ms, next graph done at {uploaded:F1} ms, rows read at " +
                                 $"{done:F1} ms; {wrong} of {got.LongLength} values wrong ({nan} NaN)");
                Assert.True(wrong == 0,
                    $"round {round}: {wrong} of {got.LongLength} handed values differ from the chain's ({nan} NaN; first at {first}: " +
                    $"{(first >= 0 ? got[first] : 0)}, want {(first >= 0 ? values[first / N * N + (first % N + Products) % N] : 0)}): " +
                    "the next one-shot graph's upload overwrote the queued run's memory");
            }
        }
    }
}
