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
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// A prompt-width offloaded MoE layer streamed to a discrete device a group of experts at a time (the host-expert seam's
/// bounded staging) computes what the whole-stack graph computes: each route's product from the same rows and expert
/// bytes, written to the route's row, and the routes summed in the whole-stack graph's own order (route 0 + route 1, then
/// + route 2, ...). One group is that graph's tile structure exactly; several groups run the same nodes on fewer routes a
/// launch.
/// </summary>
public sealed class HostExpertGroupedStreamTests
{
    private const int Q8_0 = 8;        // 34 bytes a block of 32
    private const int IQ2_XXS = 16;    // 66 bytes a block of 256

    private const int Hidden = 512, Ff = 256, Experts = 16, Used = 4, Rows = 192;

    private static byte[] Stack(int type, long ne0, long ne1, int experts, int seed)
    {
        var rng = new Random(seed);
        int block = type == Q8_0 ? 32 : 256, bytes = type == Q8_0 ? 34 : 66;
        long blocks = ne0 / block * ne1 * experts;
        var data = new byte[blocks * bytes];
        rng.NextBytes(data);
        for (long b = 0; b < blocks; b++)
        {
            // A finite, modest scale (fp16) at the head of every block; the quants stay random.
            System.Half d = (System.Half)(0.002 + rng.NextDouble() * 0.01);
            ushort bits = BitConverter.HalfToUInt16Bits(d);
            data[b * bytes] = (byte)bits;
            data[b * bytes + 1] = (byte)(bits >> 8);
        }
        return data;
    }

    private static float[] Run(int type, byte[] gate, byte[] up, byte[] down, float[] x, int[] ids, float[] w, float limit, long staging)
    {
        var output = new float[Rows * Hidden];
        GCHandle hg = GCHandle.Alloc(gate, GCHandleType.Pinned), hu = GCHandle.Alloc(up, GCHandleType.Pinned),
            hd = GCHandle.Alloc(down, GCHandleType.Pinned), hx = GCHandle.Alloc(x, GCHandleType.Pinned),
            ho = GCHandle.Alloc(output, GCHandleType.Pinned), hi = GCHandle.Alloc(ids, GCHandleType.Pinned),
            hw = GCHandle.Alloc(w, GCHandleType.Pinned);
        try
        {
            GgmlBasicOps.MoeHostExperts(hx.AddrOfPinnedObject(), ho.AddrOfPinnedObject(), Rows, Hidden, Ff, Experts, Used,
                hi.AddrOfPinnedObject(), hw.AddrOfPinnedObject(),
                hg.AddrOfPinnedObject(), type, Hidden, Ff, gate.Length,
                hu.AddrOfPinnedObject(), type, Hidden, Ff, up.Length,
                hd.AddrOfPinnedObject(), type, Ff, Hidden, down.Length,
                limit, staging);
        }
        finally
        {
            foreach (GCHandle h in new[] { hg, hu, hd, hx, ho, hi, hw }) h.Free();
        }
        return output;
    }

    [CudaTheory(GgmlBackend = BackendType.GgmlCuda)]
    [InlineData(Q8_0, 0f)]
    [InlineData(IQ2_XXS, 0f)]
    [InlineData(IQ2_XXS, 10f)]
    public void ExpertGroupsComputeTheWholeStackGraphsOutput(int type, float limit)
    {
        _ = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        byte[] gate = Stack(type, Hidden, Ff, Experts, 1), up = Stack(type, Hidden, Ff, Experts, 2), down = Stack(type, Ff, Hidden, Experts, 3);
        var rng = new Random(4);
        var x = new float[Rows * Hidden];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var ids = new int[Rows * Used];
        var w = new float[Rows * Used];
        for (int r = 0; r < Rows; r++)
        {
            // Distinct experts a row; a skew towards the low experts so the groups' route counts differ.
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
        long perExpert = (gate.Length + up.Length + down.Length) / Experts;
        long calls = GgmlBasicOps.MoeGroupedStreamCalls();

        float[] whole = Run(type, gate, up, down, x, ids, w, limit, -1);
        float[] oneGroup = Run(type, gate, up, down, x, ids, w, limit, perExpert * Experts);
        float[] fourGroups = Run(type, gate, up, down, x, ids, w, limit, perExpert * 4);
        float[] oddGroups = Run(type, gate, up, down, x, ids, w, limit, perExpert * 3);

        Assert.True(GgmlBasicOps.MoeGroupedStreamCalls() >= calls + 3, "the grouped stream did not run");
        Assert.All(whole, v => Assert.True(float.IsFinite(v)));
        Assert.Equal(whole, oneGroup);
        Assert.Equal(whole, fourGroups);
        Assert.Equal(whole, oddGroups);
    }
}
