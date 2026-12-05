// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class CudaHcPrefillNormTests
{
    private const int Hidden = 2048, Groups = 4, Width = Hidden * Groups, Rank = 16;
    private const float Eps = 1e-6f;

    [CudaFact(RtxBlackwellImage = true)]
    public void ScatterNormPreservesTheResidualNormAndInjectionBits()
    {
        const int rows = 129;
        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();
        Assert.True(CudaGraphKernels.TryCreate(out CudaGraphKernels kernels, out string reason), reason);
        using (kernels)
        {
            Assert.True(kernels.TakesHcScatterNorm);
            var rng = new Random(448);
            float[] residual = Sample(rng, rows * Width, 3), block = Sample(rng, rows * Hidden, 2), injection = Sample(rng, rows * Groups, 20);
            Array.Clear(residual, 0, Width);
            Array.Clear(block, 0, Hidden);
            residual[0] = -0f;
            block[0] = -0f;
            using var x = Tensor.FromArray(allocator, residual);
            using var b = Tensor.FromArray(allocator, block);
            using var i = Tensor.FromArray(allocator, injection);
            using var gamma = Tensor.FromArray(allocator, Sample(rng, Width, 0.3f, 1));
            using var injW = Tensor.FromArray(allocator, Sample(rng, Groups * Width, 0.05f));
            using var scatter = new Tensor(allocator, DType.Float32, rows * Width);
            using var norm = new Tensor(allocator, DType.Float32, rows * Width);
            using var partial = new Tensor(allocator, DType.Float32, rows * Groups * Groups);
            using var fusedScatter = new Tensor(allocator, DType.Float32, rows * Width);
            using var fusedNorm = new Tensor(allocator, DType.Float32, rows * Width);
            using var fusedPartial = new Tensor(allocator, DType.Float32, rows * Groups * Groups);
            var outputs = new[] { scatter, norm, partial, fusedScatter, fusedNorm, fusedPartial };
            foreach (Tensor t in new[] { x, b, i, gamma, injW }.Concat(outputs)) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            IntPtr stream = allocator.Stream.Handle;
            IntPtr P(Tensor t) => ((CudaStorage)t.Storage).DevicePtrAtElement(t.StorageOffset);
            foreach (bool withInjection in new[] { false, true })
            {
                IntPtr w = withInjection ? P(injW) : IntPtr.Zero;
                kernels.LaunchHcScatter(P(x), P(b), P(i), P(scatter), rows, Hidden, Groups, stream);
                kernels.LaunchHcNorm(P(scatter), P(gamma), P(norm), rows, Hidden, Groups, Eps, stream,
                    injW: w, injPart: withInjection ? P(partial) : IntPtr.Zero);
                kernels.LaunchHcScatterNorm(P(x), P(b), P(i), P(fusedScatter), P(gamma), P(fusedNorm), w,
                    withInjection ? P(fusedPartial) : IntPtr.Zero, rows, Eps, stream);
                allocator.Stream.Synchronize();
                foreach (Tensor t in outputs) ((CudaStorage)t.Storage).MarkDeviceModified();
                SameBits(scatter.GetElementsAsFloat(rows * Width), fusedScatter.GetElementsAsFloat(rows * Width));
                SameBits(norm.GetElementsAsFloat(rows * Width), fusedNorm.GetElementsAsFloat(rows * Width));
                if (withInjection)
                    SameBits(partial.GetElementsAsFloat(rows * Groups * Groups), fusedPartial.GetElementsAsFloat(rows * Groups * Groups));
            }
        }
    }

    [CudaFact(RtxBlackwellImage = true)]
    public unsafe void ScatterNormReplaysAndAnEarlierViewMaterializesTheResidual()
    {
        using var allocator = new CudaAllocator();
        using var executor = new CudaGraphExecutor(allocator);
        IGraphExecutor graphExecutor = executor;
        Assert.Equal(Environment.GetEnvironmentVariable("TS_CUDA_HC_PREFILL_NORM") != "0", graphExecutor.TakesPrefillHyperConnectionNorm(128, Hidden, Groups));
        Assert.False(graphExecutor.TakesPrefillHyperConnectionNorm(127, Hidden, Groups));
        Assert.False(graphExecutor.TakesPrefillHyperConnectionNorm(4097, Hidden, Groups));
        Assert.False(graphExecutor.TakesPrefillHyperConnectionNorm(128, Hidden, 2));
        var rng = new Random(512);
        foreach (bool earlyView in new[] { false, true })
        {
            const int rows = 128;
            using IGraphPlan reference = Build(rows, false, earlyView, out _);
            using IGraphPlan candidate = Build(rows, true, earlyView, out int[] nodes);
            float[] x = Sample(rng, rows * Width, 2), b = Sample(rng, rows * Hidden, 0.7f), i = Sample(rng, rows * Groups, 9);
            float[] gamma = Sample(rng, Width, 0.08f, 1), down = Sample(rng, Width * Rank, 0.01f), up = Sample(rng, Rank * Width, 0.05f);
            float[] inject = Sample(rng, Width * Groups, 0.025f);
            fixed (float* xp = x, bp = b, ip = i, gp = gamma, dp = down, wp = up, injectp = inject)
            {
                nint[] pointers = [(nint)xp, (nint)bp, (nint)ip, (nint)gp, (nint)dp, (nint)wp, (nint)injectp];
                long[] bytes = [4L * x.Length, 4L * b.Length, 4L * i.Length, 4L * gamma.Length,
                    4L * down.Length, 4L * up.Length, 4L * inject.Length];
                for (int replay = 0; replay < 2; replay++)
                {
                    x[Width / 2] += replay * 0.25f;
                    long before = executor.HcScatterNorms;
                    Assert.True(reference.Run(nodes, pointers, bytes), reference.LastError);
                    Assert.True(candidate.Run(nodes, pointers, bytes), candidate.LastError);
                    bool expectFusion = !earlyView && graphExecutor.TakesPrefillHyperConnectionNorm(rows, Hidden, Groups);
                    Assert.Equal(before + (expectFusion ? 1 : 0), executor.HcScatterNorms);
                    for (int o = 0; o < reference.Outputs.Length; o++)
                    {
                        Assert.Contains(reference.Outputs[o], f => f != 0);
                        SameBits(reference.Outputs[o], candidate.Outputs[o]);
                    }
                }
            }
        }

        IGraphPlan Build(int rows, bool prepare, bool earlyView, out int[] nodes)
        {
            var graph = new GraphProgramBuilder(record: true);
            int Input(params long[] ne) => graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, ne, IntPtr.Zero, 0);
            int x = Input(Width, rows), b = Input(Hidden, rows), i = Input(Groups, rows), gamma = Input(Width);
            int down = Input(Width, Rank), up = Input(Rank, Width), inject = Input(Width, Groups);
            nodes = [x, b, i, gamma, down, up, inject];
            graph.BeginFused(GraphFusion.HcScatter, prepare ? [x, b, i, gamma] : [x, b, i], [Hidden, Groups], [Eps]);
            int scatter = graph.Op(GraphOp.Scale, [x], default, [0f]);
            graph.EndFused([scatter]);
            if (earlyView)
            {
                int view = graph.Op(GraphOp.View, [scatter], [1, Hidden, 1, 1, 1, 0, 0, 0, sizeof(float) * Hidden]);
                graph.Effect(view);
                graph.Output(view, Hidden);
            }
            graph.BeginFused(GraphFusion.HcRead, [scatter, gamma, down, inject, up], [Hidden, Groups, Rank], [Eps]);
            int mix = graph.Op(GraphOp.Scale, [b], default, [0f]), logits = graph.Op(GraphOp.Scale, [i], default, [0f]);
            graph.EndFused([mix, logits]);
            graph.Output(scatter, (long)rows * Width);
            graph.Output(mix, (long)rows * Hidden);
            graph.Output(logits, (long)rows * Groups);
            return executor.Compile(graph.ToProgram(replayable: true, reorder: false));
        }
    }

    private static float[] Sample(Random rng, int count, float scale, float offset = 0)
        => Enumerable.Range(0, count).Select(_ => offset + (2f * rng.NextSingle() - 1f) * scale).ToArray();

    private static void SameBits(float[] expected, float[] actual)
        => Assert.True(MemoryMarshal.Cast<float, int>(expected.AsSpan()).SequenceEqual(MemoryMarshal.Cast<float, int>(actual.AsSpan())),
            "F32 output differs from the separate scatter and grouped norm");
}
