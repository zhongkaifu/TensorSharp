// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A wide-token program's weight product, one route against another, on a GGML GPU backend: the measurement behind a
// family's wide routes (GgmlWideTokenRoutes: from how many rows a block-quantized weight's product is worth taking off
// ggml's own quantized kernel, and for which weight types). Each case is one program of one product, W [in, out] times
// x [in, rows], compiled twice: under a profile whose routes take every type from one row ("route": cuBLAS BF16 on
// ggml_cuda) and under one that takes nothing ("ggml": the backend's own product, optionally inside the power-of-two
// guard MiniMax-H3's programs put around it). Both operands are bound leaves, so a run uploads nothing, and the output is
// the product's first 16 values, so it downloads nothing either: the time is the product's (and the guard's two passes).
//
//   dotnet DitWideProductBench.dll [--backend ggml_cuda] [--types q4_k,q5_k,q6_k] [--shapes 4096x4096,5376x28672,...]
//       [--rows 256,512,1024,2048,4096] [--reps 15] [--guard] [--min-rows N]
//
// Weights are random blocks with sane scales (the kernels' time does not depend on the values); one JSON line a case.
// --min-rows N adds a third arm, the routes a family would register with that threshold, to show which arm a row count
// takes. Run it alone on the device (in its GPU ticket): it times.
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using TensorSharp.GGML;
using TensorSharp.Graph;

static string Arg(string[] a, string name, string fallback)
{
    int i = Array.IndexOf(a, name);
    return i >= 0 && i + 1 < a.Length ? a[i + 1] : fallback;
}

GgmlBackendType backend = Arg(args, "--backend", "ggml_cuda") switch
{
    "ggml_cuda" => GgmlBackendType.Cuda,
    "ggml_vulkan" => GgmlBackendType.Vulkan,
    "ggml_metal" => GgmlBackendType.Metal,
    "ggml_cpu" => GgmlBackendType.Cpu,
    string other => throw new ArgumentException($"unknown backend {other}"),
};
string[] types = Arg(args, "--types", "q4_k,q5_k,q6_k").Split(',', StringSplitOptions.RemoveEmptyEntries);
(int In, int Out)[] shapes = Arg(args, "--shapes", "4096x4096,4096x24576,12288x4096,5376x21504,5376x28672,14336x5376,7168x5376")
    .Split(',', StringSplitOptions.RemoveEmptyEntries)
    .Select(s => s.Split('x')).Select(p => (int.Parse(p[0], CultureInfo.InvariantCulture), int.Parse(p[1], CultureInfo.InvariantCulture))).ToArray();
int[] rowCounts = Arg(args, "--rows", "256,512,1024,2048,4096").Split(',').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
int reps = int.Parse(Arg(args, "--reps", "15"), CultureInfo.InvariantCulture);
bool guard = args.Contains("--guard");
// --outlier S: activation column 7 of every token times S (a power of two keeps it exact in BF16): a "massive
// activation" channel, as real diffusion transformers carry. The route's operands are then the same BF16 values on every
// card, so a difference between two cards' route_head is the multiply's own accumulation (a tensor core that aligns
// small products to a large partial sum and truncates them), and ref_head is the exact F32 product to hold both to.
double outlier = double.Parse(Arg(args, "--outlier", "0"), CultureInfo.InvariantCulture);
long familyMinRows = long.Parse(Arg(args, "--min-rows", "0"), CultureInfo.InvariantCulture);

GgmlBasicOps.EnsureBackendAvailable(backend);
GgmlGraphExecutor executor = GgmlGraphExecutor.For(backend);
string run = Guid.NewGuid().ToString("N")[..8];
GraphWideTokenProfile route = GgmlWideTokenLowering.Register(new GraphWideTokenProfile($"bench/{run}/route"),
    new GgmlWideTokenRoutes(MinRows: 1, Q6K: true, StridedAttention: true, FloatWeightsOnGgml: false, Q5K: true));
GraphWideTokenProfile ggml = GgmlWideTokenLowering.Register(new GraphWideTokenProfile($"bench/{run}/ggml"),
    new GgmlWideTokenRoutes(MinRows: long.MaxValue / 4, Q6K: false, StridedAttention: true, FloatWeightsOnGgml: true));
GraphWideTokenProfile family = familyMinRows > 0
    ? GgmlWideTokenLowering.Register(new GraphWideTokenProfile($"bench/{run}/family"),
        new GgmlWideTokenRoutes(MinRows: familyMinRows, Q6K: true, StridedAttention: true, FloatWeightsOnGgml: true, Q5K: true))
    : null;

unsafe
{
    foreach (string type in types)
    {
        (int ggmlType, int blockBytes, int blockValues) = type switch
        {
            "q4_k" => (12, 144, 256),
            "q5_k" => (13, 176, 256),
            "q6_k" => (14, 210, 256),
            "q8_0" => (8, 34, 32),
            _ => throw new ArgumentException($"unknown weight type {type}"),
        };
        foreach ((int inRows, int outRows) in shapes)
        {
            if (inRows % blockValues != 0) throw new ArgumentException($"{type}: {inRows} is not a multiple of {blockValues}");
            long blocks = (long)inRows / blockValues * outRows, wBytes = blocks * blockBytes;
            byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)wBytes, 64);
            var rng = new Random(20261223 + ggmlType * 131 + inRows + outRows);
            rng.NextBytes(new Span<byte>(w, checked((int)Math.Min(wBytes, int.MaxValue))));
            for (long done = int.MaxValue; done < wBytes; done += int.MaxValue)
                rng.NextBytes(new Span<byte>(w + done, (int)Math.Min(wBytes - done, int.MaxValue)));
            // Sane super-block scales (a random half may be an infinity or a NaN): d, and dmin where the type has one.
            ushort d = BitConverter.HalfToUInt16Bits((Half)0.0015f), dmin = BitConverter.HalfToUInt16Bits((Half)0.0005f);
            for (long b = 0; b < blocks; b++)
            {
                byte* block = w + b * blockBytes;
                switch (ggmlType)
                {
                    case 12: case 13: *(ushort*)block = d; *(ushort*)(block + 2) = dmin; break;
                    case 14: *(ushort*)(block + 208) = d; break;
                    default: *(ushort*)block = d; break;
                }
            }
            int maxRows = rowCounts.Max();
            float* x = (float*)NativeMemory.AlignedAlloc((nuint)((long)inRows * maxRows * sizeof(float)), 64);
            for (long i = 0, n = (long)inRows * maxRows; i < n; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            if (outlier != 0)
                for (long r = 0; r < maxRows; r++) x[r * inRows + 7] *= (float)outlier;
            try
            {
                foreach (int rows in rowCounts)
                {
                    var arms = new List<(string Name, GraphWideTokenProfile Profile, bool Guard)> { ("route", route, false), ("ggml", ggml, guard) };
                    if (family != null) arms.Add(("family", family, guard));
                    var result = new Dictionary<string, object>
                    {
                        ["backend"] = Arg(args, "--backend", "ggml_cuda"), ["type"] = type, ["in"] = inRows, ["out"] = outRows,
                        ["rows"] = rows, ["guard"] = guard, ["gflop"] = Math.Round(2.0 * inRows * outRows * rows / 1e9, 1),
                    };
                    // The arms alternate rep by rep (one after the other inside each rep), so a drift of the device's
                    // clocks falls on all of them alike.
                    var plans = new List<IGraphPlan>();
                    var times = arms.Select(_ => new List<double>()).ToArray();
                    try
                    {
                        foreach (var arm in arms)
                        {
                            var g = new GraphProgramBuilder(record: true);
                            g.MarkWideTokenProducts(arm.Profile);
                            int wn = g.Leaf(GraphLeafRole.Weight, ggmlType, new long[] { inRows, outRows }, (IntPtr)w, wBytes);
                            int xn = g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, new long[] { inRows, rows }, (IntPtr)x, (long)inRows * rows * sizeof(float));
                            int y = arm.Guard
                                ? g.Op(GraphOp.Scale, stackalloc[] { g.Op(GraphOp.MulMat, wn, g.Op(GraphOp.Scale, stackalloc[] { xn }, default, stackalloc[] { 1f / 1024f })) },
                                    default, stackalloc[] { 1024f })
                                : g.Op(GraphOp.MulMat, wn, xn);
                            int head = g.Op(GraphOp.Cont, g.Op(GraphOp.View, stackalloc[] { y }, stackalloc long[] { 2, 16, 1, 1, 1, 16 * 4, 16 * 4, 16 * 4, 0 }));
                            g.Output(head, 16);
                            plans.Add(executor.Compile(g.ToProgram(replayable: true, reorder: false)));
                        }
                        for (int rep = -3; rep < reps; rep++)   // three warm-ups a plan (first use, then ggml-cuda's graph capture)
                            for (int a = 0; a < arms.Count; a++)
                            {
                                var watch = Stopwatch.StartNew();
                                if (!plans[a].Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty))
                                    throw new InvalidOperationException($"{arms[a].Name}: {plans[a].LastError}");
                                double ms = watch.Elapsed.TotalMilliseconds;
                                if (rep >= 0) times[a].Add(ms);
                            }
                        for (int a = 0; a < arms.Count; a++)
                        {
                            times[a].Sort();
                            result[arms[a].Name + "_ms"] = Math.Round(times[a][times[a].Count / 2], 3);
                            result[arms[a].Name + "_min_ms"] = Math.Round(times[a][0], 3);
                            result[arms[a].Name + "_head"] = plans[a].Outputs[0][0];
                        }
                        if (outlier != 0 && backend == GgmlBackendType.Cuda && wBytes <= int.MaxValue)
                        {
                            // The exact F32 product and the route's own, outside a graph, at this row count: four values.
                            var wq = new byte[wBytes];
                            Marshal.Copy((IntPtr)w, wq, 0, wq.Length);
                            var xs = new float[(long)inRows * rows];
                            Marshal.Copy((IntPtr)x, xs, 0, xs.Length);
                            float[] exact = GgmlCudaWideProducts.ReferenceProductForTests(ggmlType, inRows, outRows, rows, wq, xs);
                            float[] routed = GgmlCudaWideProducts.RouteProductForTests(ggmlType, inRows, outRows, rows, wq, xs);
                            // The same products without the massive column: what the small terms alone sum to.
                            for (long r = 0; r < rows; r++) xs[r * inRows + 7] = 0f;
                            float[] small = GgmlCudaWideProducts.ReferenceProductForTests(ggmlType, inRows, outRows, rows, wq, xs);
                            double err2 = 0, small2 = 0, bias = 0;
                            for (int i = 0; i < exact.Length; i++)
                            {
                                double e = routed[i] - (double)exact[i];
                                err2 += e * e; small2 += (double)small[i] * small[i]; bias += e;
                            }
                            result["outlier"] = outlier;
                            result["ref_head"] = exact[0];
                            result["probe_head"] = routed[0];
                            result["small_head"] = small[0];
                            result["err_over_small"] = Math.Sqrt(err2 / Math.Max(small2, 1e-300));
                            result["mean_err"] = bias / exact.Length;
                        }
                    }
                    finally
                    {
                        foreach (IGraphPlan plan in plans) plan.Dispose();
                        // The next row count binds another length at this address: its device copy goes with these plans.
                        executor.Invalidate((IntPtr)x);
                    }
                    // An arm that overflowed (ggml's kernel without its guard on values past the F16 range) reports a named literal.
                    Console.WriteLine(JsonSerializer.Serialize(result, new JsonSerializerOptions
                        { NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals }));
                }
            }
            finally
            {
                executor.Invalidate((IntPtr)w);
                executor.Invalidate((IntPtr)x);
                NativeMemory.AlignedFree(w);
                NativeMemory.AlignedFree(x);
            }
        }
    }
}
GgmlBasicOps.ReleaseReuseComputeBuffers();
GgmlBasicOps.ClearHostBufferCache();
GgmlBasicOps.Shutdown();
