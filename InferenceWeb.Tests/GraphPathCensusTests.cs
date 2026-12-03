// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The executors' path census (<see cref="IGraphPathCensus"/>, summed into StandardDecoderModel.StepCensus): a product the
/// executor's kernels do not take runs on the host and says why, over how many rows and what it moved; the products the
/// benchmark models' formats take on direct CUDA never run there.
/// </summary>
public sealed class GraphPathCensusTests(ITestOutputHelper output)
{
    private static readonly IAllocator Cpu = new CpuAllocator(BlasEnum.DotNet);

    /// <summary>A tensor executor without kernels of its own: every product runs on the host, with its reason.</summary>
    private sealed class HostOnly : TensorGraphExecutor
    {
        public const string Reason = "test executor: no device product";

        public HostOnly() : base(Cpu) { }

        protected override Tensor QuantizedMatMul(IGraphWeight weight, Tensor x) => HostProduct(weight, x, Reason);
    }

    private sealed record Weight(IntPtr Data, int Format, long Ne0, long Ne1, long Bytes) : IGraphWeight
    {
        public long Ne2 => 1;
        public IntPtr CacheKey => Data;
    }

    /// <summary>Raw blocks of <paramref name="format"/> for an [<paramref name="outDim"/> x <paramref name="k"/>] weight with finite
    /// values: random codes, small positive scales.</summary>
    private static byte[] Blocks(int format, int k, int outDim, Random rng)
    {
        (int values, int bytes, int[] halves) = format switch
        {
            GraphFormat.Q8_0 => (32, 34, new[] { 0 }),
            12 => (256, 144, new[] { 0, 2 }),        // Q4_K: d, dmin first
            13 => (256, 176, new[] { 0, 2 }),        // Q5_K: d, dmin first
            14 => (256, 210, new[] { 208 }),         // Q6_K: d last
            GraphFormat.F16 => (1, 2, null),
            30 => (1, 2, null),                      // BF16
            _ => throw new ArgumentOutOfRangeException(nameof(format)),
        };
        long blocks = (long)outDim * k / values;
        var raw = new byte[blocks * bytes];
        rng.NextBytes(raw);
        for (long b = 0; b < blocks; b++)
        {
            Span<byte> block = raw.AsSpan((int)(b * bytes), bytes);
            if (format == GraphFormat.F16) BitConverter.TryWriteBytes(block, (System.Half)(rng.NextDouble() - 0.5));
            else if (format == 30) BitConverter.TryWriteBytes(block, (ushort)(BitConverter.SingleToInt32Bits((float)(rng.NextDouble() - 0.5)) >> 16));
            else foreach (int at in halves) BitConverter.TryWriteBytes(block[at..], (System.Half)(0.001 + 0.01 * rng.NextDouble()));
        }
        return raw;
    }

    /// <summary>A program of one product per row count in <paramref name="rows"/> over <paramref name="weight"/>, run once.</summary>
    private static void RunProducts(IGraphExecutor executor, IGraphWeight weight, int[] rows, Random rng)
    {
        var g = new GraphProgramBuilder(record: true);
        int w = g.Leaf(GraphLeafRole.Weight, weight.Format, new[] { weight.Ne0, weight.Ne1 }, weight.Data, weight.Bytes, handle: weight);
        var inputs = new int[rows.Length];
        var values = new float[rows.Length][];
        for (int i = 0; i < rows.Length; i++)
        {
            values[i] = Enumerable.Range(0, (int)(rows[i] * weight.Ne0)).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
            inputs[i] = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new[] { weight.Ne0, rows[i] }, IntPtr.Zero, values[i].Length * 4L);
            g.Output(g.Op(GraphOp.MulMat, w, inputs[i]), rows[i] * weight.Ne1);
        }
        using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
        var pins = values.Select(v => GCHandle.Alloc(v, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(inputs, pins.Select(p => p.AddrOfPinnedObject()).ToArray(), values.Select(v => v.Length * 4L).ToArray()),
                plan.LastError);
            Assert.All(plan.Outputs, o => Assert.All(o, v => Assert.True(float.IsFinite(v))));
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
    }

    /// <summary>A fallback the executor allows (its kernels do not take the format) is counted with its reason, its rows'
    /// range, the bytes it moved and the host wait it made; the next take starts afresh.</summary>
    [Fact]
    public void AHostProductCarriesItsReasonRowsAndBytes()
    {
        RuntimeHelpers.RunModuleConstructor(typeof(ManagedGraphExecutor).Module.ModuleHandle);
        const int k = 64, outDim = 48;
        var rng = new Random(3);
        byte[] raw = Blocks(GraphFormat.Q8_0, k, outDim, rng);
        IntPtr host = Marshal.AllocHGlobal(raw.Length);
        try
        {
            Marshal.Copy(raw, 0, host, raw.Length);
            var weight = new Weight(host, GraphFormat.Q8_0, k, outDim, raw.Length);
            var executor = new HostOnly();
            RunProducts(executor, weight, new[] { 3, 7 }, rng);
            GraphPathCounts counts = executor.TakePathCounts();
            Assert.Equal(2, counts.Products);
            Assert.Equal(2, counts.HostProducts);
            Assert.Equal(3, counts.HostProductRowsMin);
            Assert.Equal(7, counts.HostProductRowsMax);
            Assert.Equal((3 + 7) * (k + outDim) * 4L, counts.HostProductBytes);
            Assert.Equal(2, counts.HostSyncs);
            Assert.Equal(HostOnly.Reason, counts.LastFallback);
            Assert.True(counts.AnyFallback);
            Assert.Equal(0, counts.HostExpertOps);
            GraphPathCounts again = executor.TakePathCounts();
            Assert.Equal(0, again.Products);
            Assert.False(again.AnyFallback);
            Assert.Null(again.LastFallback);

            // The managed executor's own products are its kernels (it computes in host memory): no fallback.
            var managed = new ManagedGraphExecutor(Cpu);
            RunProducts(managed, weight, new[] { 1, 5 }, rng);
            GraphPathCounts own = managed.TakePathCounts();
            Assert.Equal(2, own.Products);
            Assert.False(own.AnyFallback, own.LastFallback);
        }
        finally
        {
            Marshal.FreeHGlobal(host);
        }
    }

    /// <summary>Census sums: the rows' range spans every period, the last reason wins, a period without host products leaves
    /// the range as it was.</summary>
    [Fact]
    public void PathCountsAddAcrossPeriods()
    {
        var sum = new GraphPathCounts();
        sum.Add(new GraphPathCounts { Products = 4, HostProducts = 1, HostProductRowsMin = 5, HostProductRowsMax = 5, LastFallback = "a" });
        sum.Add(new GraphPathCounts { Products = 3 });
        sum.Add(new GraphPathCounts { Products = 2, HostProducts = 2, HostProductRowsMin = 2, HostProductRowsMax = 9, LastFallback = "b",
            HostExpertOps = 1, HostExpertRows = 8 });
        Assert.Equal(9, sum.Products);
        Assert.Equal(3, sum.HostProducts);
        Assert.Equal(2, sum.HostProductRowsMin);
        Assert.Equal(9, sum.HostProductRowsMax);
        Assert.Equal("b", sum.LastFallback);
        Assert.Equal(1, sum.HostExpertOps);
        Assert.Equal(8, sum.HostExpertRows);
    }

    public static TheoryData<int> BenchmarkFormats => new() { GraphFormat.Q8_0, 12, 13, 14, GraphFormat.F16, 30 };

    /// <summary>
    /// The dense formats of the benchmark models (Ministral-3-3B Q4_K_M: Q4_K, Q5_K, Q6_K; Qwen3.5 and Gemma 4 E2B Q8_0: Q8_0,
    /// with F16 and BF16 tensors beside) at decode rows, verify windows, several sequences' steps and prompt chunks: every
    /// product on a device kernel of direct CUDA, none on the host and no op on the CPU fallback.
    /// </summary>
    [CudaTheory]
    [MemberData(nameof(BenchmarkFormats))]
    public void DirectCudaTakesTheBenchmarkFormatsOnTheDevice(int format)
    {
        const int k = 512, outDim = 256;
        int[] rows = { 1, 2, 4, 8, 16, 32, 33, 64, 300 };
        var rng = new Random(format);
        byte[] raw = Blocks(format, k, outDim, rng);
        using var allocator = new CudaAllocator();
        IntPtr host = Marshal.AllocHGlobal(raw.Length);
        try
        {
            Marshal.Copy(raw, 0, host, raw.Length);
            var weight = new Weight(host, format, k, outDim, raw.Length);
            using var executor = new CudaGraphExecutor(allocator);
            executor.TakePathCounts();
            RunProducts(executor, weight, rows, rng);
            GraphPathCounts counts = executor.TakePathCounts();
            output.WriteLine($"GGML type {format}: {counts.Products} products, {counts.HostProducts} on the host, {counts.HostOpFallbacks} op fallbacks");
            Assert.Equal(rows.Length, counts.Products);
            Assert.False(counts.AnyFallback, counts.LastFallback);
        }
        finally
        {
            CudaQuantizedOps.ReleaseQuantizedWeight(allocator, host);
            Marshal.FreeHGlobal(host);
        }
    }
}

/// <summary>
/// The benchmark models on direct CUDA, on one GPU and over two whole-layer stages (TS_TEST_MODEL_DIR holds them): a prompt and
/// greedy decode steps run every product on the device. A fallback here is a regression the step census names (its reason).
/// </summary>
[Collection(EngineEnvironmentCollection.Name)]
public sealed class DirectCudaPathCensusModelTests(ITestOutputHelper output)
{
    private const string ModelDir = "TS_TEST_MODEL_DIR";

    private readonly ITestOutputHelper _output = output;

    private const string Passage =
        "The night ferry left the harbour twenty minutes late, which surprised nobody who had taken it before. " +
        "A mechanic had been called to look at the port engine, and he walked the length of the deck twice, " +
        "listening, before he waved the captain on. The passengers were mostly students going home for the " +
        "holidays, a few lorry drivers who slept in their cabs below, and an elderly couple who sat in the " +
        "forward lounge with a thermos of tea and a map they never unfolded. Outside, the lights of the town " +
        "slid backwards and thinned out until only the lighthouse remained, turning slowly, as if it were " +
        "keeping count of something.";

    public static TheoryData<string, int> Models => new()
    {
        { "Ministral-3-3B", 1 }, { "Ministral-3-3B", 2 }, { "Qwen3.5-0.8B", 1 }, { "Qwen3.5-0.8B", 2 },
        { "Qwen3.5-9B", 1 }, { "Qwen3.5-9B", 2 }, { "gemma-4-E2B", 1 }, { "gemma-4-E2B", 2 },
    };

    [CudaTheory(ModelDir)]
    [MemberData(nameof(Models))]
    public void TheBenchmarkModelsRunNoProductOnTheHost(string pattern, int stages)
    {
        if (stages > 1 && TestGates.CudaDevicesSkip(stages) is { } skip)
        {
            _output.WriteLine(skip);
            return;
        }
        string path = TestGates.FindGguf(Environment.GetEnvironmentVariable(ModelDir), pattern);
        if (path == null)
        {
            _output.WriteLine($"no '*{pattern}*' GGUF in {ModelDir}");
            return;
        }
        var placement = new ModelPlacementOptions { LayerSplitDegree = stages, LayerSplitRequested = stages > 1 };
        using ModelBase model = ModelBase.Create(path, BackendType.Cuda, placement);
        var sdm = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        int[] prompt = model.Tokenizer.Encode(Passage, addSpecial: false).Take(120).ToArray();
        string[] ids = { "r" };
        sdm.EnsureSequenceSlot("r", 256);
        var logits = new float[1][];
        Assert.True(sdm.TryForwardUnified(ids, new[] { prompt }, new[] { 0 }, logits));
        for (int i = 0; i < 12; i++)
        {
            float[] row = logits[0];
            int next = Array.IndexOf(row, row.Max());
            Assert.True(sdm.TryForwardUnified(ids, new[] { new[] { next } }, new[] { prompt.Length + i }, logits));
        }
        StandardDecoderModel.StepCensus c = sdm.Census;
        _output.WriteLine($"{Path.GetFileName(path)} over {stages} stage(s): {c.Runs} runs ({c.PathRuns} reported paths, {c.RankedRuns} ranked, " +
            $"{c.SideRuns} side), {c.Paths.Products} products, {c.Paths.HostProducts} on the host, {c.Paths.HostOpFallbacks} op fallbacks, " +
            $"{c.Paths.HostExpertOps} host-expert ops; hand-offs: {c.DeviceHandOffs} on the devices (peer {c.PeerHandOffBytes} B, " +
            $"staged {c.StagedHandOffBytes} B), {c.HostHandOffs} through the host; recorded replays {sdm.RecordedDecodeReplays}");
        Assert.True(c.PathRuns > 0 && c.Paths.Products > 0, "the census saw no products");
        Assert.False(c.Paths.AnyFallback, $"{c.Paths.HostProducts} host products ({c.Paths.HostProductRowsMin}-{c.Paths.HostProductRowsMax} rows, " +
            $"{c.Paths.HostProductBytes} B), {c.Paths.HostOpFallbacks} op fallbacks; last: {c.Paths.LastFallback}");
        if (stages > 1) Assert.Equal(0, c.HostHandOffs);
    }
}
