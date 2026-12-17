// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A ranked step's exact F32 sums over ggml_cuda devices (the per-rank graphs' <see cref="GraphOp.AllReduce"/> with exact sums:
/// GLM-5.3 Flash sums every partial so, a prompt step's too). Where the devices have no exact collective (no NCCL, no usable peer
/// path: glm-b's A40s) the sums go through pinned host memory; a partial larger than that exchange's chunk (8 MiB a rank) is
/// summed in chunks, so its pinned blocks stay that size instead of growing to the largest step's partial (GLM-5.3 Flash --tp 4:
/// 0.6 GiB of pinned host memory by a 4K-token prompt). Every rank's result is the sum in rank order, bit for bit, whatever the
/// transport and however many chunks.
/// </summary>
[Collection(Glm5NextRuntimeTensorParallelTests.Serial)]
public sealed class GgmlRankedExactSumTests(ITestOutputHelper output)
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(4_096)]           // one exchange (a decode step's size)
    [InlineData(2_097_152)]       // exactly one 8 MiB chunk a rank
    [InlineData(5_000_003)]       // two chunks and a tail of an odd length
    public unsafe void ALargeExactSumIsTheRankOrderSumOnEveryRankOnGgmlCuda(int count)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        int ranks = Math.Min(4, GgmlBasicOps.GetGpuDeviceCount(GgmlBackendType.Cuda));
        Assert.True(ranks >= 2, "the ranked sums need two CUDA devices");
        var context = new GgmlContext(Enumerable.Range(0, ranks).ToArray(), GgmlBackendType.Cuda);
        using var group = new GgmlTensorParallelGroup(context);
        try
        {
            var executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
            Assert.True(executor.RunsRanks(ranks), $"no ranked runs over {ranks} devices");
            var values = new float[ranks][];
            var expected = new float[count];
            var random = new Random(count);
            for (int r = 0; r < ranks; r++)
            {
                values[r] = new float[count];
                for (int i = 0; i < count; i++) values[r][i] = (float)(random.NextDouble() * 2 - 1) * (1 << (i % 7));
            }
            for (int i = 0; i < count; i++)
            {
                float acc = values[0][i];
                for (int r = 1; r < ranks; r++) acc += values[r][i];   // rank order, as every transport sums
                expected[i] = acc;
            }
            var plans = new IGraphPlan[ranks];
            var inputs = new GraphRunInputs[ranks];
            var handles = new System.Runtime.InteropServices.GCHandle[ranks];
            try
            {
                for (int r = 0; r < ranks; r++)
                {
                    var builder = new GraphProgramBuilder(record: true);
                    int x = builder.Leaf(GraphLeafRole.Input, GraphFormat.F32, [count], IntPtr.Zero, 0);
                    int summed = builder.EmitAllReduce(builder.EmitScale(x, 1f));
                    builder.Output(builder.EmitScale(summed, 1f), count);
                    plans[r] = executor.CompileForRank(builder.ToProgram(replayable: false, reorder: false), r);
                    handles[r] = System.Runtime.InteropServices.GCHandle.Alloc(values[r], System.Runtime.InteropServices.GCHandleType.Pinned);
                    inputs[r] = new GraphRunInputs([x], [handles[r].AddrOfPinnedObject()], [count * (long)sizeof(float)]);
                }
                long[] before = GgmlBasicOps.TensorParallelExchangeCensus();
                Assert.True(executor.RunRanked(plans, inputs, exactSums: true, out string error), error);
                long[] after = GgmlBasicOps.TensorParallelExchangeCensus();
                for (int r = 0; r < ranks; r++)
                {
                    float[] got = plans[r].Outputs[0];
                    for (int i = 0; i < count; i++)
                        if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(expected[i]))
                            Assert.Fail($"rank {r} of {ranks}, value {i} of {count}: {got[i]:R}, the rank-order sum {expected[i]:R}");
                }
                output.WriteLine($"{count} floats over {ranks} ranks: every rank the rank-order sum bit for bit; host exchanges " +
                    $"{(before != null && after != null ? (after[3] - before[3]).ToString() : "?")} (0: the devices' own collective)");
            }
            finally
            {
                foreach (IGraphPlan plan in plans) plan?.Dispose();
                foreach (var h in handles) if (h.IsAllocated) h.Free();
            }
        }
        finally
        {
            group.Dispose();
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
            context.ReleasePoolForDisposal();
        }
    }
}
