// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using GgmlBasicOps = TensorSharp.GGML.GgmlBasicOps;
using GgmlBackendType = TensorSharp.GGML.GgmlBackendType;
using GgmlGraphExecutor = TensorSharp.GGML.GgmlGraphExecutor;
using TensorSharp.Graph;
using System.Linq;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

/// <summary>
/// A measurement, not a gate (Category=Bench; runs only with TS_ROWINV_BENCH=1): the time of a one-row decode step and of
/// verify windows of 2 to 16 rows on ggml_cuda with ggml_cuda's row-invariant steps off and on, on a synthetic dense
/// Qwen3.5 of realistic widths (Q4_K, 2,048 wide, 16 layers), or a real GGUF (TS_ROWINV_BENCH_MODEL), after a prompt of
/// TS_ROWINV_BENCH_PROMPT tokens (512), windows of TS_ROWINV_BENCH_WIDTHS rows (2,4,8,16). Arms alternate (off, on, on, off),
/// each a fresh model. TS_ROWINV_BENCH_LAYERS / _WIDTH
/// / _FF / _TYPE (Q4_K, Q8_0, BF16) size the synthetic one.
/// </summary>
public sealed class GgmlRowInvariantCostBench : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("rowinv-bench").FullName;
    private readonly ITestOutputHelper _output;

    public GgmlRowInvariantCostBench(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static int Env(string name, int fallback) => int.TryParse(Environment.GetEnvironmentVariable(name), out int v) && v > 0 ? v : fallback;

    [GgmlFact(BackendType.GgmlCuda)]
    [Trait("Category", "Bench")]
    public void VerifyAndDecodeStepTimes()
    {
        if (Environment.GetEnvironmentVariable("TS_ROWINV_BENCH") != "1") return;
        int layers = Env("TS_ROWINV_BENCH_LAYERS", 16), width = Env("TS_ROWINV_BENCH_WIDTH", 2048), ff = Env("TS_ROWINV_BENCH_FF", 5632);
        GgmlType type = (Environment.GetEnvironmentVariable("TS_ROWINV_BENCH_TYPE") ?? "Q4_K") switch
        {
            "Q8_0" => GgmlType.Q8_0,
            "BF16" => GgmlType.BF16,
            _ => GgmlType.Q4_K,
        };
        // TS_ROWINV_BENCH_MODEL: a real GGUF in place of the synthetic model.
        string path = Environment.GetEnvironmentVariable("TS_ROWINV_BENCH_MODEL") is { Length: > 0 } real && File.Exists(real) ? real
            : new Qwen35DenseSyntheticModelBuilder
            {
                Layers = layers, UntiedOutput = true, Width = width, Ff = ff, WeightType = type, SsmVHeads = 16,
                GateProjectionType = type == GgmlType.BF16 ? null : GgmlType.Q8_0,
            }.Write(Path.Combine(_dir, "bench.gguf"));
        // TS_ROWINV_BENCH_PROMPT: the prompt the steps follow (default 512; a long one weighs the attention's keys).
        int prompt = Env("TS_ROWINV_BENCH_PROMPT", 512);
        const int decodeSteps = 48, verifies = 24;
        // TS_ROWINV_BENCH_WIDTHS: the verify widths (default 2,4,8,16).
        int[] widths = (Environment.GetEnvironmentVariable("TS_ROWINV_BENCH_WIDTHS") is { Length: > 0 } ws ? ws : "2,4,8,16")
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToArray();
        var results = new Dictionary<string, List<double>>();
        // TS_ROWINV_BENCH_ARMS: the arms in order (default off,on,on,off); one arm a process where a second load of the model
        // does not fit beside the first's leftovers.
        bool[] arms = (Environment.GetEnvironmentVariable("TS_ROWINV_BENCH_ARMS") is { Length: > 0 } list ? list : "off,on,on,off")
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(a => a == "on").ToArray();
        foreach (bool on in arms)
        {
            using IDisposable mode = on ? RowInvariantGgmlCuda.On() : null;
            using ModelBase loaded = ModelBase.Create(path, BackendType.GgmlCuda);
            var model = Assert.IsAssignableFrom<StandardDecoderModel>(loaded);
            var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
            var batched = Assert.IsAssignableFrom<IBatchedSpeculativeTarget>(model);
            int vocab = model.Config.VocabSize;
            int[] text = Enumerable.Range(0, prompt + 1024).Select(i => 3 + (i * 37 + i / 7) % (vocab - 6)).ToArray();
            string arm = on ? "on" : "off";

            // One-row decode steps.
            unified.EnsureSequenceSlot("d", prompt + decodeSteps + 64);
            var last = new float[1][];
            Assert.True(unified.TryForwardUnified(new[] { "d" }, new[] { text[..prompt] }, new[] { 0 }, last));
            for (int i = 0; i < 4; i++) Assert.True(unified.TryForwardUnified(new[] { "d" }, new[] { new[] { text[prompt + i] } }, new[] { prompt + i }, last));
            var sw = Stopwatch.StartNew();
            for (int i = 4; i < decodeSteps; i++)
                Assert.True(unified.TryForwardUnified(new[] { "d" }, new[] { new[] { text[prompt + i] } }, new[] { prompt + i }, last));
            Add($"{arm} decode ms/step", sw.Elapsed.TotalMilliseconds / (decodeSteps - 4));
            model.OnSequenceReleased("d");

            foreach (int w in widths)
            {
                string id = "v" + w;
                unified.EnsureSequenceSlot(id, prompt + verifies * w + 64);
                Assert.True(unified.TryForwardUnified(new[] { id }, new[] { text[..prompt] }, new[] { 0 }, last));
                var all = new float[w * vocab];
                int pos = prompt;
                double ms = 0;
                using (batched.BeginBatchedSpeculation())
                    for (int i = 0; i < verifies; i++)
                    {
                        var t = Stopwatch.StartNew();
                        Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { id }, new[] { pos }, w, text[pos..(pos + w)], all, null));
                        batched.CommitBatchedSpecVerify(new[] { id }, new[] { pos }, new[] { 1 });
                        if (i >= 4) ms += t.Elapsed.TotalMilliseconds;
                        pos += 1;
                    }
                Add($"{arm} verify{w} ms", ms / (verifies - 4));
                model.OnSequenceReleased(id);
            }
        }
        foreach ((string key, List<double> v) in results.OrderBy(r => r.Key))
        {
            string line = $"rowinv-bench {key}: {string.Join(" / ", v.Select(x => x.ToString("F3")))}";
            _output.WriteLine(line);
            Console.WriteLine(line);
        }

        void Add(string key, double value)
        {
            if (!results.TryGetValue(key, out List<double> list)) results[key] = list = new List<double>();
            list.Add(value);
        }
    }

    /// <summary>A chain of 8 products of a 4,096-square quantized matrix with 1 to 16 columns, mode off and on (run time a
    /// chain, median of 5 x 50 runs): what the row-invariant products cost against ggml's own kernels.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    [Trait("Category", "Bench")]
    public void ProductChainTimes()
    {
        if (Environment.GetEnvironmentVariable("TS_ROWINV_BENCH") != "1") return;
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        const int k = 4096, chain = 8;
        foreach ((string name, int type, int blockValues, int blockBytes, int[] scales) in new[]
                 { ("Q4_K", 12, 256, 144, new[] { 0, 2 }), ("Q8_0", 8, 32, 34, new[] { 0 }), ("Q6_K", 14, 256, 210, new[] { 208 }) })
        {
            var rng = new Random(77);
            var w = new byte[(long)k * k / blockValues * blockBytes];
            rng.NextBytes(w);
            for (long b = 0; b < w.Length / blockBytes; b++)
                foreach (int o in scales)
                {
                    ushort bits = BitConverter.HalfToUInt16Bits((System.Half)(0.0005 + 0.001 * rng.NextDouble()));
                    w[b * blockBytes + o] = (byte)bits;
                    w[b * blockBytes + o + 1] = (byte)(bits >> 8);
                }
            IntPtr wp = Marshal.AllocHGlobal(w.Length);
            Marshal.Copy(w, 0, wp, w.Length);
            try
            {
                foreach (int n in new[] { 1, 2, 4, 8, 16 })
                {
                    var x = new float[k * n];
                    for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
                    IntPtr xp = Marshal.AllocHGlobal(x.Length * sizeof(float));
                    Marshal.Copy(x, 0, xp, x.Length);
                    var line = new List<string>();
                    // TS_ROWINV_BENCH_ARMS: the arms in order (default off,on,on,off); one arm a process where a second load of the model
        // does not fit beside the first's leftovers.
        bool[] arms = (Environment.GetEnvironmentVariable("TS_ROWINV_BENCH_ARMS") is { Length: > 0 } list ? list : "off,on,on,off")
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(a => a == "on").ToArray();
        foreach (bool on in arms)
                    {
                        using IDisposable mode = on ? RowInvariantGgmlCuda.On() : null;
                        var b = new GraphProgramBuilder(record: true);
                        int wl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, k }, wp, w.Length);
                        int h = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { k, n }, xp, (long)x.Length * sizeof(float));
                        for (int c = 0; c < chain; c++) h = b.Op(GraphOp.MulMat, wl, h);
                        b.Output(h, (long)k * n);
                        using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Cuda).Compile(b.ToProgram(replayable: true, reorder: false));
                        for (int i = 0; i < 10; i++) Assert.True(plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty), plan.LastError);
                        var times = new List<double>();
                        for (int rep = 0; rep < 5; rep++)
                        {
                            var sw = Stopwatch.StartNew();
                            for (int i = 0; i < 50; i++) plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty);
                            times.Add(sw.Elapsed.TotalMilliseconds * 1000 / 50);
                        }
                        times.Sort();
                        line.Add($"{(on ? "on" : "off")} {times[2]:F0}");
                    }
                    string text = $"rowinv-chain {name} n={n}: us/chain {string.Join(", ", line)}";
                    _output.WriteLine(text);
                    Console.WriteLine(text);
                    GgmlBasicOps.InvalidateHostBuffer(xp);
                    Marshal.FreeHGlobal(xp);
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(wp);
                Marshal.FreeHGlobal(wp);
            }
        }
    }
}
