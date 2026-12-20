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
/// + route 2, ...). The products round differently, not the sums: ggml-cuda's MMQ sizes its tiles by the columns an
/// expert gets on average (routes / experts in the launch), and its stream-k split of K follows the tile count and the
/// device's SM count, so a launch over fewer experts, or over one route a column instead of a token's routes, adds the same
/// products in another order. The down product quantizes its input, the SwiGLU of those products, to 8 bits (q8_1), so
/// where a gate or up product's last bit differs, an activation at a rounding boundary moves one 8-bit step: that, not
/// the products' own rounding, sets the distance. On an A40 (84 SMs) groups of 1, 2, 3, 4 and 8 land 8.6e-8 to 9.6e-8
/// from the whole-stack graph; on an RTX PRO 4000 Blackwell (70 SMs) they all land 6.4e-5 from it (IQ2_XXS) and one
/// group, the whole stack's launch shape, 4.8e-8 on both: the distance follows the launches' shape, not which experts
/// share a group. One ulp on half of the whole-stack graph's inputs alone moves it 6.3e-5 to 6.6e-5 on the A40 and up to
/// 4.2e-5 on the Blackwell (IQ2_XXS). Each grouping is the same bits run to run; the host's own evaluation of the layer
/// is 2e-3 to 2e-2 away.
/// </summary>
public sealed class HostExpertGroupedStreamTests
{
    internal const int Q8_0 = 8;        // 34 bytes a block of 32
    internal const int IQ2_XXS = 16;    // 66 bytes a block of 256

    internal const int Hidden = 512, Ff = 256, Experts = 16, Used = 4, Rows = 192;

    // The products' order, through the down product's 8-bit rounding of its input (see above), far below what a
    // misrouted, missing or misweighted route moves (see the guard: a dropped route moves the output 2.2e-2 to 2.5e-2).
    private const double RoundingBound = 5e-4;

    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public HostExpertGroupedStreamTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    private static double RelL2(float[] actual, float[] expected)
    {
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = (double)actual[i] - expected[i];
            num += d * d;
            den += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(num / den);
    }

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
        private readonly string _path;
        private readonly System.IO.MemoryMappedFiles.MemoryMappedFile _file;
        private readonly System.IO.MemoryMappedFiles.MemoryMappedViewAccessor _view;
        private bool _disposed;

        public NativeStack(byte[] bytes, int offset = 0)
        {
            _block = NativeMemory.AlignedAlloc((nuint)(bytes.Length + offset), 4096);
            Data = (IntPtr)((byte*)_block + offset);
            Length = bytes.Length;
            Marshal.Copy(bytes, 0, Data, bytes.Length);
        }

        /// <summary>The stack in a read-only mapping of the file <paramref name="path"/> (written here), as a model's experts lie
        /// in its GGUF's mapping, <paramref name="offset"/> bytes into it.</summary>
        public NativeStack(byte[] bytes, string path, int offset)
        {
            _path = path;
            using (var f = System.IO.File.Create(path))
            {
                f.Write(new byte[offset]);
                f.Write(bytes);
            }
            _file = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path, System.IO.FileMode.Open, null, 0,
                System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
            _view = _file.CreateViewAccessor(0, 0, System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
            byte* p = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            Data = (IntPtr)(p + _view.PointerOffset + offset);
            Length = bytes.Length;
        }

        public IntPtr Data { get; }
        public int Length { get; }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            GgmlBasicOps.ReleaseHostRanges(new[] { (Data, (long)Length) }, Array.Empty<IntPtr>());
            if (_block != null)
            {
                NativeMemory.AlignedFree(_block);
                _block = null;
                return;
            }
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
            _file.Dispose();
            try { System.IO.File.Delete(_path); } catch (System.IO.IOException) { }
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
        Assert.All(whole, v => Assert.True(float.IsFinite(v)));
        foreach ((string name, long staging) in new[] { ("one group", perExpert * Experts), ("groups of 4", perExpert * 4), ("groups of 3", perExpert * 3) })
        {
            float[] grouped = Run(type, gate, up, down, x, ids, w, limit, staging);
            Assert.Equal(grouped, Run(type, gate, up, down, x, ids, w, limit, staging));
            double rel = RelL2(grouped, whole);
            _output.WriteLine($"type {type}, limit {limit}, {name}: relL2 {rel:E2} against the whole-stack graph");
            Assert.True(rel <= RoundingBound, $"{name}: relL2 {rel:E2} against the whole-stack graph");
        }
        Assert.True(GgmlBasicOps.MoeGroupedStreamCalls() >= calls + 6, "the grouped stream did not run");

        // The bound is no formality: one route of one row with no weight lands far outside it.
        float[] dropped = (float[])w.Clone();
        dropped[0] = 0f;
        double moved = RelL2(Run(type, gate, up, down, x, ids, dropped, limit, perExpert * 4), whole);
        _output.WriteLine($"type {type}, limit {limit}, route 0 dropped: relL2 {moved:E2}");
        Assert.True(moved > 20 * RoundingBound, $"dropping a route moved the output by relL2 {moved:E2} only");
    }

    /// <summary>
    /// A device with no room for a group's staging streams smaller groups, down to one expert, and computes what those
    /// groups compute: the same routes and expert bytes in more, smaller uploads. It had failed the layer instead ("MoE grouped
    /// stream: the device could not allocate the staging buffers"), so the step failed: Qwen4-35B-A3B UD-Q4_K_M at
    /// MAX_CONTEXT=262144 with 12.4 GB of an A5000 free (every routed expert on the host) answered each ~1,900-token prompt
    /// with HTTP 500, and v2026.12.07 aborted the server there (the PC Watch 16 GB repro). Only a device without room even for
    /// one expert's stacks fails the layer, with the same message.
    /// </summary>
    [CudaTheory(GgmlBackend = BackendType.GgmlCuda)]
    [InlineData(Q8_0)]
    [InlineData(IQ2_XXS)]
    public void AGroupWithoutRoomForItsStagingStreamsSmallerGroups(int type)
    {
        _ = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        using var gate = new NativeStack(Stack(type, Hidden, Ff, Experts, 21));
        using var up = new NativeStack(Stack(type, Hidden, Ff, Experts, 22));
        using var down = new NativeStack(Stack(type, Ff, Hidden, Experts, 23));
        var (x, ids, w) = Routes(24);
        long perExpert = ((long)gate.Length + up.Length + down.Length) / Experts;
        float[] whole = Run(type, gate, up, down, x, ids, w, 0f, -1);
        float[] groupsOf2 = Run(type, gate, up, down, x, ids, w, 0f, perExpert * 2);
        float[] groupsOf1 = Run(type, gate, up, down, x, ids, w, 0f, perExpert);

        foreach ((int refusals, float[] expected, string name) in new[] { (2, groupsOf2, "groups of 8 -> 4 -> 2"), (3, groupsOf1, "groups of 8 -> 4 -> 2 -> 1") })
        {
            long calls = GgmlBasicOps.MoeGroupedStreamCalls(), shrunk = GgmlBasicOps.MoeGroupedStreamShrunk();
            float[] grouped;
            GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.GroupedStagingAllocation, refusals);
            try { grouped = Run(type, gate, up, down, x, ids, w, 0f, perExpert * 8); }
            finally { GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.GroupedStagingAllocation, 0); }
            Assert.Equal(calls + 1, GgmlBasicOps.MoeGroupedStreamCalls());
            Assert.Equal(shrunk + 1, GgmlBasicOps.MoeGroupedStreamShrunk());
            // The groups it fell back to, bit for bit, and so within the rounding of the whole-stack graph.
            Assert.Equal(expected, grouped);
            double rel = RelL2(grouped, whole);
            _output.WriteLine($"type {type}, {name}: relL2 {rel:E2} against the whole-stack graph");
            Assert.True(rel <= RoundingBound, $"{name}: relL2 {rel:E2} against the whole-stack graph");
        }

        // No room for even one expert's stacks: the layer fails, as it did before for any group.
        GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.GroupedStagingAllocation, int.MaxValue);
        try
        {
            var error = Assert.Throws<InvalidOperationException>(() => Run(type, gate, up, down, x, ids, w, 0f, perExpert * 8));
            Assert.Contains("could not allocate the staging buffers", error.Message, StringComparison.Ordinal);
        }
        finally { GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.GroupedStagingAllocation, 0); }
    }
}
