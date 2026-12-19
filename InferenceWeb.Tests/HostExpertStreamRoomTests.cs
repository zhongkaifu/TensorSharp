// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;
using static InferenceWeb.Tests.HostExpertGroupedStreamTests;

namespace InferenceWeb.Tests;

/// <summary>
/// A prompt-width span of a host layer wider than 512 rows, streamed to a discrete device with its whole expert stacks
/// (moe_ffn_prefill_graph_impl), is planned before its graph is allocated, as a narrower span always was: where the plan
/// finds no room it runs in smaller batches (a batch of up to 512 rows that still does not fit, on the host) without asking
/// the device. It had allocated first and fallen back only once the device refused: DeepSeek V4.1 1214 UD-Q2_K_XL tiered on an
/// A40, four 8K prompts at once, asked ggml-vulkan for its last layer's whole stacks (5.0 GiB) for every 560-row replay span,
/// 7 refused allocations a run, each logged twice as ErrorOutOfDeviceMemory, before computing the same rows on the host.
/// </summary>
public sealed class HostExpertStreamRoomTests
{
    private const int Wide = 600;   // past the 512 rows a span may run on the host whole

    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public HostExpertStreamRoomTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    [GgmlFact(BackendType.GgmlCuda)]
    public void AWideSpanWithoutRoomRunsInBatchesWithoutAskingTheDeviceOnGgmlCuda() => WideSpanWithoutRoom(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void AWideSpanWithoutRoomRunsInBatchesWithoutAskingTheDeviceOnGgmlVulkan() => WideSpanWithoutRoom(GgmlBackendType.Vulkan);

    private void WideSpanWithoutRoom(GgmlBackendType backend)
    {
        _ = GgmlGraphExecutor.For(backend);
        using var gate = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 11));
        using var up = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 12));
        using var down = new NativeStack(Stack(Q8_0, Ff, Hidden, Experts, 13));
        var (x, ids, w) = WideRoutes(Wide, 14);
        float[] Span(int from, int rows) => RunRows(gate, up, down, x, ids, w, from, rows);
        try
        {
            GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamNoRoom, int.MaxValue);
            long refused = GgmlBasicOps.HostMoeSeamGuards()[3];
            Assert.True(refused >= 0, "the native library does not count refused MoE-stream allocations");
            float[] whole = Span(0, Wide);
            Assert.Equal(refused, GgmlBasicOps.HostMoeSeamGuards()[3]);
            Assert.All(whole, v => Assert.True(float.IsFinite(v)));
            // The batches a refused allocation had run (a quarter of the rows, at least 512): 512 rows the plan sends to the
            // host, then 88 under the stream's 128-row threshold. The host computes each row alone, so they are the same bits.
            float[] batches = Span(0, 512).Concat(Span(512, Wide - 512)).ToArray();
            Assert.Equal(batches, whole);
            _output.WriteLine($"{backend}: {Wide} rows without room ran as 512 + {Wide - 512} host rows, bit for bit; no allocation refused");
        }
        finally
        {
            GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamNoRoom, 0);
        }

        // The counter sees a refusal: the device's (here a forced one) on the same span with room.
        try
        {
            long refused = GgmlBasicOps.HostMoeSeamGuards()[3];
            GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamAllocation, 1);
            float[] whole = Span(0, Wide);
            Assert.All(whole, v => Assert.True(float.IsFinite(v)));
            Assert.Equal(refused + 1, GgmlBasicOps.HostMoeSeamGuards()[3]);
        }
        finally
        {
            GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.StreamAllocation, 0);
        }
    }

    /// <summary>Rows and routes as <see cref="HostExpertGroupedStreamTests.Routes"/> makes them, for <paramref name="rows"/> rows.</summary>
    private static (float[] X, int[] Ids, float[] W) WideRoutes(int rows, int seed)
    {
        var rng = new Random(seed);
        var x = new float[rows * Hidden];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var ids = new int[rows * Used];
        var w = new float[rows * Used];
        for (int r = 0; r < rows; r++)
        {
            var taken = new bool[Experts];
            for (int k = 0; k < Used; k++)
            {
                int e;
                do e = rng.Next(3) == 0 ? rng.Next(4) : rng.Next(Experts); while (taken[e]);
                taken[e] = true;
                ids[r * Used + k] = e;
                w[r * Used + k] = (float)(0.05 + rng.NextDouble());
            }
        }
        return (x, ids, w);
    }

    /// <summary>Rows [<paramref name="from"/>, from + <paramref name="rows"/>) through the seam's whole-stack evaluation
    /// (staging -1: moe_ffn_prefill_graph_impl, which streams a span of 128 rows or more to the device).</summary>
    private static float[] RunRows(NativeStack gate, NativeStack up, NativeStack down, float[] x, int[] ids, float[] w, int from, int rows)
    {
        float[] xs = x.AsSpan(from * Hidden, rows * Hidden).ToArray();
        int[] idss = ids.AsSpan(from * Used, rows * Used).ToArray();
        float[] ws = w.AsSpan(from * Used, rows * Used).ToArray();
        var output = new float[rows * Hidden];
        GCHandle hx = GCHandle.Alloc(xs, GCHandleType.Pinned), ho = GCHandle.Alloc(output, GCHandleType.Pinned),
            hi = GCHandle.Alloc(idss, GCHandleType.Pinned), hw = GCHandle.Alloc(ws, GCHandleType.Pinned);
        try
        {
            GgmlBasicOps.MoeHostExperts(hx.AddrOfPinnedObject(), ho.AddrOfPinnedObject(), rows, Hidden, Ff, Experts, Used,
                hi.AddrOfPinnedObject(), hw.AddrOfPinnedObject(),
                gate.Data, Q8_0, Hidden, Ff, gate.Length,
                up.Data, Q8_0, Hidden, Ff, up.Length,
                down.Data, Q8_0, Ff, Hidden, down.Length,
                0f, -1);
        }
        finally
        {
            foreach (GCHandle h in new[] { hx, ho, hi, hw }) h.Free();
        }
        return output;
    }
}
