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
    internal const int Q8_0 = 8;        // 34 bytes a block of 32
    internal const int IQ2_XXS = 16;    // 66 bytes a block of 256

    internal const int Hidden = 512, Ff = 256, Experts = 16, Used = 4, Rows = 192;

    internal static byte[] Stack(int type, long ne0, long ne1, int experts, int seed)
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

    /// <summary>A prompt's rows and routes: distinct experts a row, skewed towards the low experts so that groups of experts
    /// get different route counts.</summary>
    internal static (float[] X, int[] Ids, float[] W) Routes(int seed)
    {
        var rng = new Random(seed);
        var x = new float[Rows * Hidden];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var ids = new int[Rows * Used];
        var w = new float[Rows * Used];
        for (int r = 0; r < Rows; r++)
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

    /// <summary>
    /// An expert stack in native memory the test owns, as a model owns its experts. The streamed upload page-locks the
    /// stack's host range with the driver (host_pin_range), so the owner releases what is kept for its bytes
    /// (TSGgml_ReleaseHostRanges, as a model's Dispose does while another model is live) before the memory goes: freed while
    /// still registered, its pages would sit under a later test's host buffers, whose next copy fails (the suite's host
    /// crashed in cudaMemcpyAsync). <paramref name="offset"/> places the stack that far past a page boundary, where the
    /// lock starts before its first byte.
    /// </summary>
    internal sealed unsafe class NativeStack : IDisposable
    {
        private void* _block;

        public NativeStack(byte[] bytes, int offset = 0)
        {
            _block = NativeMemory.AlignedAlloc((nuint)(bytes.Length + offset), 4096);
            Data = (IntPtr)((byte*)_block + offset);
            Length = bytes.Length;
            Marshal.Copy(bytes, 0, Data, bytes.Length);
        }

        public IntPtr Data { get; }
        public int Length { get; }

        public void Dispose()
        {
            if (_block == null) return;
            GgmlBasicOps.ReleaseHostRanges(new[] { (Data, (long)Length) }, Array.Empty<IntPtr>());
            NativeMemory.AlignedFree(_block);
            _block = null;
        }
    }

    internal static float[] Run(int type, NativeStack gate, NativeStack up, NativeStack down,
        float[] x, int[] ids, float[] w, float limit, long staging)
    {
        var output = new float[Rows * Hidden];
        GCHandle hx = GCHandle.Alloc(x, GCHandleType.Pinned), ho = GCHandle.Alloc(output, GCHandleType.Pinned),
            hi = GCHandle.Alloc(ids, GCHandleType.Pinned), hw = GCHandle.Alloc(w, GCHandleType.Pinned);
        try
        {
            GgmlBasicOps.MoeHostExperts(hx.AddrOfPinnedObject(), ho.AddrOfPinnedObject(), Rows, Hidden, Ff, Experts, Used,
                hi.AddrOfPinnedObject(), hw.AddrOfPinnedObject(),
                gate.Data, type, Hidden, Ff, gate.Length,
                up.Data, type, Hidden, Ff, up.Length,
                down.Data, type, Ff, Hidden, down.Length,
                limit, staging);
        }
        finally
        {
            foreach (GCHandle h in new[] { hx, ho, hi, hw }) h.Free();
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
        using var gate = new NativeStack(Stack(type, Hidden, Ff, Experts, 1));
        using var up = new NativeStack(Stack(type, Hidden, Ff, Experts, 2));
        using var down = new NativeStack(Stack(type, Ff, Hidden, Experts, 3));
        var (x, ids, w) = Routes(4);
        long perExpert = ((long)gate.Length + up.Length + down.Length) / Experts;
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
