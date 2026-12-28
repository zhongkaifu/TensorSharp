// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// DeepSeek V4.1 serving on the shared runtime (stage S4 of docs/design/deepseek-unified.md): the unified step's
// per-request slots over every DeepSeek state (the raw rings, the compressed and indexer caches, the compressor rings, V4.1's
// Engram history and a row replay's skipped spans), token-batched decode of any width, the slot engine's prompt chunks as calls
// of V4.1's YOCO replay, rewinds as far as the rings reach, the prefix cache (truncation the model decides, prompt-end
// checkpoints, checkpoint files), and concurrent requests through the engine. The fixtures are the frozen goldens' (S0): a
// 128-token window in 768-cell rings, the sparse selections' budgets crossed by the prompts here.
using System.Runtime.InteropServices;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Cli;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class DeepSeekRuntimeServingTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv4-serving-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, string> _fixtures = new();

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Fixture(string fixture)
    {
        if (_fixtures.TryGetValue(fixture, out string path)) return path;
        Directory.CreateDirectory(_dir);
        return _fixtures[fixture] = DeepSeekGoldens.WriteFixture(fixture, _dir);
    }

    /// <summary>The runtime family of <paramref name="fixture"/> on <paramref name="backend"/>; V4.1 with YOCO at the legacy's
    /// default (keep 140) or off (exact prefill).</summary>
    private StandardDecoderModel Create(string fixture, BackendType backend, bool yoco = false, int stages = 1, bool? engramOnHost = null)
    {
        string path = Fixture(fixture);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = yoco ? null : 0;
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = engramOnHost;
        try { return (StandardDecoderModel)DeepSeek41Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: stages); }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null;
        }
    }

    private static IDisposable KvF16() => KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);

    private static BackendType BackendOf(string executor) => executor switch
    {
        "managed" => BackendType.Cpu,
        "ggml" => TestGates.PinnedGgmlBackend,
        "ggml_cpu" => BackendType.GgmlCpu,
        "mlx" => BackendType.Mlx,
        "cuda" => BackendType.Cuda,
        _ => throw new ArgumentOutOfRangeException(nameof(executor)),
    };

    /// <summary>A prompt long enough to cross the fixture's sparse budgets: V4.1's ratio-1 selection (past 512) and its
    /// candidate filter (past 520).</summary>
    private static int LongPrompt(string fixture) => 560;

    private static int[] Tokens(int count, uint seed) => DeepSeekGoldens.Tokens(count, seed);

    private static double RelL2(float[] a, float[] b) => MuseGlimmerGoldens.Distance(a, b).RelL2;

    // ---------------------------------------------------------------- what the families declare

    /// <summary>Both families serve on the unified step with persistable checkpoints, and declare their states addressed by
    /// position: the prefix cache truncates where the model says (class P, ModelDecides, no rewind cap), not as a recurrence
    /// (class R, no truncation). A rewind reaches as far back on the compressed layers as on the raw rings: the 768-cell rings
    /// keep the 127 positions before a target and 641 rewound ones; one past that is refused.</summary>
    [Theory]
    [InlineData("v41")]
    public void TheFamiliesServeOnSlotsAndRewindAsFarAsTheRings(string fixture)
    {
        using var _ = KvF16();
        using StandardDecoderModel model = Create(fixture, BackendType.Cpu);
        Assert.True(ExecutionCapabilities.FromModel(model).SupportsUnifiedBatching, "the family must serve on the unified step");
        var slots = (IBatchedPagedModel)model;
        Assert.True(slots.SupportsPrefixCheckpoints);
        Assert.True(slots.SupportsRetainedCacheSerialization);
        PrefixCacheCapabilities caps = model.GetPrefixCacheCapabilities();
        output.WriteLine($"{fixture}: class {caps.Class}, truncation {caps.Truncation} (granularity {caps.TruncationGranularity}, cap " +
            $"{caps.RewindCapTokens}), end state {caps.EndState}, persistable {caps.Persistable}, rings {model.RingCellsForTests(0)} cells");
        Assert.Equal(FamilyClass.P, caps.Class);
        Assert.Equal(TruncationKind.ModelDecides, caps.Truncation);
        Assert.Equal(1, caps.TruncationGranularity);
        Assert.Equal(int.MaxValue, caps.RewindCapTokens);
        Assert.Equal(EndStateSupport.CopyAndDonate, caps.EndState);
        Assert.True(caps.Persistable);

        int ring = model.RingCellsForTests(0), window = 128, cached = 1500;
        Assert.Equal(768, ring);
        model.ForwardRefill(Tokens(cached, 0x51ED270Bu));
        int reach = ring - window + 1;
        foreach (int back in new[] { 1, 2, 3, 15, 16, 127, 128, 333, reach - 1, reach })
            Assert.True(model.CanTruncateKVCache(cached, cached - back), $"{fixture}: a rewind of {back} from {cached} was refused");
        Assert.False(model.CanTruncateKVCache(cached, cached - reach - 1), $"{fixture}: a rewind past the rings' reach was allowed");
        Assert.True(model.CanRewindPrimary(cached, cached - reach));
        Assert.False(model.CanRewindPrimary(cached, cached - reach - 1));
        Assert.False(model.CanRewindPrimary(cached + 1, cached), "the primary does not hold that many positions");
    }

    // ---------------------------------------------------------------- content independence

    /// <summary>
    /// A request's row in a batched step is computed from that request alone, bit for bit: the first of 8, 4 and 2 sequences
    /// of one length (prompts past the sparse budgets, so every sequence selects with its own indexer rows, V4.1's candidate
    /// filter included; then 12 fed decode tokens) has the same logits beside other requests as beside copies of itself, at
    /// every step. A leak between sequences (a slot's ring, compressed cache, compressor ring, Engram history, mask or selection
    /// read by another) fails this on every executor, whatever the executor's batched rows round like.
    /// <para>On MLX a routed product whose routes the host gives (a prompt step past 16 rows) runs per expert over the rows
    /// routed to it, so a row's bits there depend on which experts its companions picked (that product's shape), not on their
    /// values: the prompts are each a step of their own there and the decode steps batched, bit for bit (every route read on the
    /// device); the batched prompt step is held to MLX's chunking spread.</para>
    /// </summary>
    [Theory]
    [InlineData("v41", "managed")]
    [InlineData("v41", "ggml")]
    public void ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItself(string fixture, string executor)
        => AssertRowsIndependentOfCompanions(fixture, BackendOf(executor), promptsApart: false);

    /// <summary>The same over two whole-layer stages (--layer-split, the VMs' placement) on the managed executor: each stage's
    /// graph runs every sequence's rows, V4.1's stage carry and KV-source mirrors per sequence.</summary>
    [Theory]
    [InlineData("v41")]
    public void ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItselfOverStages(string fixture)
        => AssertRowsIndependentOfCompanions(fixture, BackendType.Cpu, promptsApart: false, stages: 2);

    /// <summary>The same over two whole-layer stages on ggml_cuda, a device each (the VMs' --layer-split): each stage's graph
    /// runs every sequence's rows with V4.1's stage carry and KV-source mirrors per sequence.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("v41")]
    public void ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItselfOverCudaStages(string fixture)
        => AssertRowsIndependentOfCompanions(fixture, BackendType.GgmlCuda, promptsApart: false, stages: 2);

    /// <summary>V4.1 with its Engram tables gathered on the host (the real 1017's placement: its 135 GB table never fits a
    /// device), alone and over two stages: the host gather of a batched step reads each sequence's own token history.</summary>
    [Theory]
    [InlineData("managed", 1)]
    [InlineData("ggml", 1)]
    [InlineData("managed", 2)]
    public void ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItselfWithHostEngram(string executor, int stages)
        => AssertRowsIndependentOfCompanions("v41", BackendOf(executor), promptsApart: false, stages: stages, engramOnHost: true);

    [MlxTheory]
    [InlineData("v41")]
    public void ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItselfOnMlx(string fixture)
    {
        AssertRowsIndependentOfCompanions(fixture, BackendType.Mlx, promptsApart: true, bound: 0);
        AssertRowsIndependentOfCompanions(fixture, BackendType.Mlx, promptsApart: false, bound: MlxQ8ChunkingSpread);
    }

    /// <summary>MLX's own Q8_0 chunking spread a batched prompt step's rows may round within (S2: the recorded cross-backend
    /// median the MLX lane's gates use).</summary>
    private const double MlxQ8ChunkingSpread = 2.7e-2;

    private void AssertRowsIndependentOfCompanions(string fixture, BackendType backend, bool promptsApart, double bound = 0, int stages = 1,
        bool? engramOnHost = null)
    {
        using var _ = KvF16();
        int promptLength = LongPrompt(fixture);
        const int steps = 12;
        int[][] prompts = Enumerable.Range(0, 8).Select(r => Tokens(promptLength, 0x9E3779B9u + (uint)r * 7919u)).ToArray();
        int[][] fed = Enumerable.Range(0, 8).Select(r => Tokens(steps, 0x2545F491u + (uint)r * 104729u)).ToArray();
        using StandardDecoderModel model = Create(fixture, backend, yoco: DeepSeekGoldens.IsV41(fixture), stages: stages, engramOnHost: engramOnHost);
        if (stages > 1) Assert.Equal(stages, model.Mesh.Stages);
        int run = 0;
        float[][] Decode(int[] members)
        {
            run++;
            string[] ids = members.Select((_, i) => $"run{run}-{i}").ToArray();
            foreach (string id in ids) model.EnsureSequenceSlot(id, promptLength + steps + 1);
            var logits = new float[members.Length][];
            var rows = new List<float[]>();
            if (promptsApart)
            {
                var one = new float[1][];
                for (int i = members.Length - 1; i >= 0; i--)
                {
                    Assert.True(model.TryForwardUnified(new[] { ids[i] }, new[] { prompts[members[i]] }, new[] { 0 }, one));
                    logits[i] = one[0];
                }
            }
            else
                Assert.True(model.TryForwardUnified(ids, members.Select(m => prompts[m]).ToArray(), new int[members.Length], logits));
            rows.Add((float[])logits[0].Clone());
            for (int k = 0; k < steps; k++)
            {
                Assert.True(model.TryForwardUnified(ids, members.Select(m => new[] { fed[m][k] }).ToArray(),
                    Enumerable.Repeat(promptLength + k, members.Length).ToArray(), logits));
                rows.Add((float[])logits[0].Clone());
            }
            foreach (string id in ids) model.OnSequenceReleased(id);
            return rows.ToArray();
        }
        string how = (promptsApart ? "prompts a step each, decode batched" : "prompts and decode batched") + (stages > 1 ? $", {stages} stages" : "")
            + (engramOnHost == true ? ", Engram on the host" : "");
        foreach (int width in new[] { 8, 4, 2 })
        {
            float[][] beside = Decode(Enumerable.Range(0, width).ToArray());
            float[][] copies = Decode(new int[width]);
            double worst = Enumerable.Range(0, beside.Length).Max(k => RelL2(beside[k], copies[k]));
            for (int k = 0; k < beside.Length; k++)
                Assert.True(bound > 0 ? RelL2(beside[k], copies[k]) <= bound : beside[k].AsSpan().SequenceEqual(copies[k]),
                    $"{fixture} {backend}, {width} rows a step ({how}): the first request's logits at step {k} beside other requests are " +
                    $"{RelL2(beside[k], copies[k]):E2} from its logits beside copies of itself{(bound > 0 ? $" (bound {bound:E2})" : "")}");
            output.WriteLine($"{fixture} {backend}: {width} requests a step, {beside.Length} steps (prompt {promptLength}, {how}): the first " +
                $"request's logits beside other requests vs beside copies of itself: worst relL2 {worst:E3}" + (bound > 0 ? $" (bound {bound:E2})" : ", bit for bit"));
        }
    }

    /// <summary>
    /// Batched == alone: the first request's logits served with 1, 2, 4 and 8 requests a step (the same prompt in one chunk, then
    /// decode) against the request served alone. A step's shape (its row count) may move a row's rounding on an executor whose
    /// products depend on it; the distance is printed against the lane's own chunking spread and held to it (the F32 fixture to
    /// the design's F32 bound on the managed lane).
    /// </summary>
    [Theory]
    [InlineData("v41-f32", "managed")]
    [InlineData("v41", "managed")]
    [InlineData("v41", "ggml")]
    [InlineData("v41-bf16", "managed")]
    [InlineData("v41-bf16", "ggml")]
    public void BatchedRequestsAnswerAsTheRequestAlone(string fixture, string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = KvF16();
        int promptLength = LongPrompt(fixture);
        const int steps = 8;
        int[][] prompts = Enumerable.Range(0, 8).Select(r => Tokens(promptLength + 3 * r, 0x7F4A7C15u + (uint)r * 31u)).ToArray();
        int[][] fed = Enumerable.Range(0, 8).Select(r => Tokens(steps, 0x165667B1u + (uint)r * 131u)).ToArray();
        using StandardDecoderModel model = Create(fixture, backend);
        int run = 0;
        List<float[]> Serve(int width)
        {
            run++;
            string[] ids = Enumerable.Range(0, width).Select(i => $"w{width}-{run}-{i}").ToArray();
            foreach (string id in ids) model.EnsureSequenceSlot(id, promptLength + 3 * width + steps + 1);
            var logits = new float[width][];
            var rows = new List<float[]>();
            Assert.True(model.TryForwardUnified(ids, prompts.Take(width).ToArray(), new int[width], logits));
            rows.Add((float[])logits[0].Clone());
            for (int k = 0; k < steps; k++)
            {
                Assert.True(model.TryForwardUnified(ids, Enumerable.Range(0, width).Select(m => new[] { fed[m][k] }).ToArray(),
                    Enumerable.Range(0, width).Select(m => prompts[m].Length + k).ToArray(), logits));
                rows.Add((float[])logits[0].Clone());
            }
            foreach (string id in ids) model.OnSequenceReleased(id);
            return rows;
        }
        List<float[]> alone = Serve(1);
        double bound = ChunkingBound(fixture, backend);
        foreach (int width in new[] { 2, 4, 8 })
        {
            List<float[]> batched = Serve(width);
            double worst = Enumerable.Range(0, alone.Count).Max(i => RelL2(batched[i], alone[i]));
            int bitEqual = Enumerable.Range(0, alone.Count).Count(i => batched[i].AsSpan().SequenceEqual(alone[i]));
            output.WriteLine($"{fixture} {backend}: {width} requests a step vs alone: worst relL2 {worst:E3} over {alone.Count} outputs, " +
                $"{bitEqual} bit-equal (bound {bound:E2}); per output " +
                string.Join(" ", Enumerable.Range(0, alone.Count).Select(i => RelL2(batched[i], alone[i]).ToString("E1", System.Globalization.CultureInfo.InvariantCulture))));
            AssertWithinBoundOrFlips(Enumerable.Range(0, alone.Count).Select(i => RelL2(batched[i], alone[i])).ToArray(), bound,
                RoundsByStepShape(backend), $"{fixture} {backend}: {width} requests a step answer from the request alone");
        }
    }

    /// <summary>
    /// The step shapes a server builds besides lockstep batches: (a) a decoding request whose step also runs another request's
    /// prompt chunk (a mixed step: its row is one column of the chunk's products), and (b) short prompts (40 tokens) batched 2,
    /// 4 and 8 a step (few product tiles). The first request's logits against the request alone, printed per step: bit for
    /// bit on the CPU executors (a row's products are its own there); on the GPU executors a quantized product's kernel and
    /// reduction follow the step's column count (ggml-cuda: MMVQ for few columns, few-row MMQ / MMQ past per-type counts;
    /// ggml-metal: mat-vec vs matrix kernels), so these rows round otherwise than alone (ggml_metal: a decode row beside a
    /// 300-row prompt chunk 1.2e-3, V4.1 with BF16 sparse weights 4.8e-3), which DeepSeek's cache rounding and top-k
    /// selections turn into the real-weight concurrency partings S4 measured. A batch-invariant quantized product is a kernel
    /// (S5's); the GPU lanes are held to ten times their chunking spread here, which only a wrong row would cross.
    /// <para>One CPU exception: the BF16 fixture's short prompts on ggml_cpu on x86. There ggml-cpu's own BF16 product runs (on
    /// ARM64 TensorSharp's ggml_ops_cpu_products.cpp takes every BF16 product: a row at a time, or Accelerate's sgemm from 64
    /// rows on Apple), and upstream's sgemm.cpp sends a BF16 product of two or more columns through llamafile's tinyBLAS on AVX2
    /// and AVX-512 (one column goes through ggml_vec_dot_bf16, which sums in another order). The x64 CPU job measured 9.331e-3
    /// at two prompts a step on two hosts (7 of 9 outputs bit-equal; the decode row beside a prompt chunk stayed bit for bit),
    /// so those rows are held to the lane's chunking spread (DEVELOPMENT.md, "Rounding by row count": bits only where every CI
    /// ISA has shown them).</para>
    /// </summary>
    [Theory]
    [InlineData("v41")]
    [InlineData("v41-bf16")]
    public void ARowBesideAPromptChunkOrInShortBatchedPromptsAnswersAsAlone(string fixture)
    {
        BackendType backend = BackendOf("ggml");
        using var _ = KvF16();
        int promptLength = LongPrompt(fixture);
        const int steps = 8, shortPrompt = 40;
        int[] first = Tokens(promptLength, 0x3C6EF372u), other = Tokens(300, 0xA54FF53Au);
        int[] fed = Tokens(steps, 0x510E527Fu), fedOther = Tokens(steps, 0x9B05688Cu);
        using StandardDecoderModel model = Create(fixture, backend);
        bool cpu = backend is BackendType.GgmlCpu or BackendType.Cpu;
        double bound = cpu ? 0 : 10 * ChunkingBound(fixture, backend);
        bool tinyBlasBf16 = backend == BackendType.GgmlCpu && fixture == "v41-bf16"
            && RuntimeInformation.ProcessArchitecture is Architecture.X64 or Architecture.X86;
        double shortBound = tinyBlasBf16 ? ChunkingBound(fixture, backend) : bound;
        bool shortBits = cpu && !tinyBlasBf16;
        int run = 0;
        List<float[]> Mixed(bool withOther)
        {
            run++;
            string a = $"a{run}", b = $"b{run}";
            model.EnsureSequenceSlot(a, promptLength + steps + 1);
            var one = new float[1][];
            Assert.True(model.TryForwardUnified(new[] { a }, new[] { first }, new[] { 0 }, one));
            var rows = new List<float[]> { (float[])one[0].Clone() };
            if (withOther) model.EnsureSequenceSlot(b, other.Length + steps + 1);
            for (int k = 0; k < steps; k++)
            {
                if (!withOther)
                    Assert.True(model.TryForwardUnified(new[] { a }, new[] { new[] { fed[k] } }, new[] { promptLength + k }, one));
                else
                {
                    var two = new float[2][];
                    int[] mine = k == 0 ? other : new[] { fedOther[k - 1] };
                    Assert.True(model.TryForwardUnified(new[] { a, b }, new[] { new[] { fed[k] }, mine },
                        new[] { promptLength + k, k == 0 ? 0 : other.Length + k - 1 }, two));
                    one[0] = two[0];
                }
                rows.Add((float[])one[0].Clone());
            }
            model.OnSequenceReleased(a);
            if (withOther) model.OnSequenceReleased(b);
            return rows;
        }
        List<float[]> alone = Mixed(false), mixed = Mixed(true);
        double worstMixed = Enumerable.Range(0, alone.Count).Max(i => RelL2(mixed[i], alone[i]));
        output.WriteLine($"{fixture} {backend}: a decoding request beside another's 300-token prompt chunk (then both decoding) vs alone: " +
            $"per step relL2 {string.Join(" ", Enumerable.Range(0, alone.Count).Select(i => RelL2(mixed[i], alone[i]).ToString("E1")))}, " +
            $"{Enumerable.Range(0, alone.Count).Count(i => mixed[i].AsSpan().SequenceEqual(alone[i]))} of {alone.Count} bit-equal ({(cpu ? "bit for bit required" : $"sanity bound {bound:E2}")})");
        AssertWithinBoundOrFlips(Enumerable.Range(0, alone.Count).Select(i => RelL2(mixed[i], alone[i])).ToArray(), bound, !cpu,
            $"{fixture} {backend}: beside a prompt chunk from the request alone");

        int[][] prompts = Enumerable.Range(0, 8).Select(r => Tokens(shortPrompt, 0x1F83D9ABu + (uint)r * 977u)).ToArray();
        List<float[]> Short(int width)
        {
            run++;
            string[] ids = Enumerable.Range(0, width).Select(i => $"s{run}-{i}").ToArray();
            foreach (string id in ids) model.EnsureSequenceSlot(id, shortPrompt + steps + 1);
            var logits = new float[width][];
            var rows = new List<float[]>();
            Assert.True(model.TryForwardUnified(ids, prompts.Take(width).ToArray(), new int[width], logits));
            rows.Add((float[])logits[0].Clone());
            for (int k = 0; k < steps; k++)
            {
                Assert.True(model.TryForwardUnified(ids, Enumerable.Range(0, width).Select(m => new[] { fed[(k + m) % steps] }).ToArray(),
                    Enumerable.Repeat(shortPrompt + k, width).ToArray(), logits));
                rows.Add((float[])logits[0].Clone());
            }
            foreach (string id in ids) model.OnSequenceReleased(id);
            return rows;
        }
        List<float[]> shortAlone = Short(1);
        foreach (int width in new[] { 2, 4, 8 })
        {
            List<float[]> batched = Short(width);
            double worst = Enumerable.Range(0, shortAlone.Count).Max(i => RelL2(batched[i], shortAlone[i]));
            output.WriteLine($"{fixture} {backend}: {width} {shortPrompt}-token prompts a step vs alone: prompt step relL2 " +
                $"{RelL2(batched[0], shortAlone[0]):E1}, worst {worst:E3} over {shortAlone.Count} outputs, " +
                $"{Enumerable.Range(0, shortAlone.Count).Count(i => batched[i].AsSpan().SequenceEqual(shortAlone[i]))} bit-equal " +
                $"({(shortBits ? "bit for bit required" : tinyBlasBf16 ? $"x86 BF16 tinyBLAS: chunking bound {shortBound:E2}" : $"sanity bound {shortBound:E2}")})");
            AssertWithinBoundOrFlips(Enumerable.Range(0, shortAlone.Count).Select(i => RelL2(batched[i], shortAlone[i])).ToArray(), shortBound,
                !cpu, $"{fixture} {backend}: {width} short prompts a step from the request alone");
        }
    }

    /// <summary>What a batched row may round within against the request alone: the lane's frozen legacy uneven-chunking spread
    /// (the design's chunking spreads: F32 max(10 x, 1e-4); Q8_0 the spread, the managed lane's 1e-3 floor, its legacy spread
    /// being 0 by construction).
    /// <para>Off the host a lane was frozen on, that spread was measured on another host's kernels and bounds nothing here
    /// (DEVELOPMENT.md, "Rounding by row count"). The managed lane's 0 is the M5 Pro's, where an 8-row decode step keeps a
    /// 1-row step's bits. The CPU jobs' runners, whose lanes were never frozen, round the v41 fixture's 8-row steps 1.0e-2
    /// (x64, AVX2) and 2.5e-3 (ARM64) from the request alone, with 2 and 4 rows bit for bit and a row beside other requests
    /// bit for bit with itself beside copies (<see cref="ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItself"/>):
    /// the step's row count, not another request, moves it. There the managed lane takes the fixture's widest frozen CPU
    /// spread, ggml_cpu's (2.8e-2 Q8_0, 2.6e-5 F32).</para>
    /// <para>ggml_vulkan's quantized fixtures take at least the frozen ggml_cuda lane's spread (2.8e-2): since ggml 1.3 builds
    /// its shaders with the integer dot product, ggml-vulkan gives a quantized product of 2-8 columns q8_1 activations (MMVQ)
    /// while one column keeps F32 ones on NVIDIA, so a step's rows round by their count as ggml-cuda's kernels make them (the
    /// frozen Vulkan legacy, built without integer dot, rounded one way: 1.9e-2). Measured with ggml 1.3 at 2 requests a step:
    /// A40 1.5e-2..1.8e-2 per output but one near-tie flip (<see cref="AssertWithinBoundOrFlips"/>), RTX PRO 4000 Blackwell
    /// 1.6e-2..2.0e-2; with GGML_VK_DISABLE_MMVQ=1 at most 4.2e-3 (A40) and 6.9e-3 (Blackwell). The products themselves are
    /// each column's own and within q8 rounding (GgmlFewColumnProductsTests).</para></summary>
    private static double ChunkingBound(string fixture, BackendType backend)
    {
        if (fixture == "v41-bf16") fixture = "v41";   // the same network with BF16 sparse-path weights: the Q8_0 lane's spread
        string lane = DeepSeekGoldens.LaneKey(backend);
        double spread = DeepSeekGoldens.Find($"{fixture}/sparse", lane) == null ? 0 : DeepSeek4RuntimeGoldensTests.LegacyChunkingSpread(lane, fixture);
        if (backend == BackendType.Cpu && !DeepSeekGoldens.FrozenOnThisHost(backend))
            spread = Math.Max(spread, DeepSeek4RuntimeGoldensTests.LegacyChunkingSpread(DeepSeekGoldens.LaneKey(BackendType.GgmlCpu), fixture));
        bool f32 = fixture.EndsWith("-f32", StringComparison.Ordinal);
        if (backend == BackendType.GgmlVulkan && !f32)
            spread = Math.Max(spread, DeepSeekGoldens.Lanes.Where(l => l.StartsWith("ggml_cuda|", StringComparison.Ordinal))
                .Select(l => DeepSeek4RuntimeGoldensTests.LegacyChunkingSpread(l, fixture)).DefaultIfEmpty(0).Max());
        return f32 ? Math.Max(10 * spread, 1e-4) : Math.Max(spread, 1e-3);
    }

    /// <summary>
    /// Past a GPU lane's bound, S2's allowance Q2 (GLM-5 Next's batched rows hold the same): at most two outputs or a tenth of
    /// them, none past 0.6, where a router or indexer selection at a near-tie flips with the row's rounding. Measured on
    /// ggml_vulkan with ggml 1.3 (A40, v41 and v41-bf16, 2 requests a step against alone): the row read q8_1 activations
    /// beside another (MMVQ) and F32 ones alone, layers 1-2 sat 7e-3..1e-2 apart, and at decode step 7 layer 2's router
    /// logits sat 3.5e-2 from alone and its top 2 took another expert where the second and third scores were 4.9e-3 apart:
    /// that step's logits moved 0.41 (the top token 252 -> 33), every other step's 1.5e-2..1.8e-2. With GGML_VK_DISABLE_MMVQ=1
    /// the routers' logits moved at most 3.3e-4, no expert flipped, every step stayed within 4.2e-3.
    /// </summary>
    private static void AssertWithinBoundOrFlips(IReadOnlyList<double> distances, double bound, bool flipsAllowed, string what)
    {
        int[] past = Enumerable.Range(0, distances.Count).Where(i => distances[i] > bound).ToArray();
        int allowed = flipsAllowed ? Math.Max(2, (int)Math.Ceiling(0.1 * distances.Count)) : 0;
        string pastText = string.Join(", ", past.Select(i => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"output {i} {distances[i]:E2}")));
        Assert.True(past.Length <= allowed && past.All(i => distances[i] <= 0.6),
            $"{what}: {distances.Max():E3} at worst, past the bound {bound:E2} at {(past.Length == 0 ? "none" : pastText)} " +
            $"(at most {allowed} near-tie flips, none past 0.6)");
    }

    /// <summary>The GPU lanes, whose kernels a step's shape picks (a flip at a near-tie is possible there).</summary>
    private static bool RoundsByStepShape(BackendType backend) => backend is not (BackendType.Cpu or BackendType.GgmlCpu);

    /// <summary>
    /// A row's arithmetic does not depend on its slot's capacity: the primary grown from 256 cells (inside a prompt, on a decode
    /// step, then past the rings' first lap) and a request's slot reserved for 1 token and grown by its steps give the logits of
    /// caches that never grew, bit for bit (the raw keys are read in 256-cell multiples by position, the compressed rows in
    /// 16-row multiples, whatever the tensors hold).
    /// </summary>
    [Theory]
    [InlineData("v41", "managed")]
    [InlineData("v41", "ggml")]
    public void CachesGrowingMidSequenceGiveThePresizedLogits(string fixture, string executor)
        => AssertGrowthIsExact(fixture, BackendOf(executor));

    [MlxTheory]
    [InlineData("v41")]
    public void CachesGrowingMidSequenceGiveThePresizedLogitsOnMlx(string fixture) => AssertGrowthIsExact(fixture, BackendType.Mlx);

    private void AssertGrowthIsExact(string fixture, BackendType backend)
    {
        using var _ = KvF16();
        int[] tokens = Tokens(1400, 0xDEADBEEFu);
        var plan = new List<(int From, int To)> { (0, 200), (200, 400) };
        for (int p = 400; p < 420; p++) plan.Add((p, p + 1));
        plan.Add((420, 1300));
        for (int p = 1300; p < 1312; p++) plan.Add((p, p + 1));

        List<float[]> Primary(int initial)
        {
            StandardDecoderModel.InitialCacheLengthForTests.Value = initial;
            try
            {
                using StandardDecoderModel model = Create(fixture, backend);
                // Where every request runs in a slot of its own the primary starts at a fresh slot's cells at most
                // (PrimaryCacheAllocationLength); grown before any row is written, its caches are as never grown.
                if (model.PrimaryCacheCapacityForTests < initial) model.PrepareForPrefill(initial);
                Assert.Equal(initial, model.PrimaryCacheCapacityForTests);
                return plan.Select(s => (float[])model.Forward(tokens[s.From..s.To]).Clone()).ToList();
            }
            finally { StandardDecoderModel.InitialCacheLengthForTests.Value = null; }
        }
        List<float[]> Slot(int reserve)
        {
            using StandardDecoderModel model = Create(fixture, backend);
            model.EnsureSequenceSlot("r", reserve);
            int held = model.SlotCapacityForTests("r")!.Value;
            var rows = new List<float[]>();
            var logits = new float[1][];
            foreach (var (from, to) in plan)
            {
                Assert.True(model.TryForwardUnified(new[] { "r" }, new[] { tokens[from..to] }, new[] { from }, logits));
                rows.Add((float[])logits[0].Clone());
            }
            output.WriteLine($"{fixture} {backend} slot reserved for {reserve}: {held} -> {model.SlotCapacityForTests("r")} cells");
            return rows;
        }
        void Same(List<float[]> presized, List<float[]> grown, string label)
        {
            for (int i = 0; i < plan.Count; i++)
                Assert.True(presized[i].AsSpan().SequenceEqual(grown[i]),
                    $"{label}: forward {i} (to position {plan[i].To}) {RelL2(presized[i], grown[i]):E3} apart: a growth changed a row's arithmetic");
        }
        Same(Primary(4096), Primary(256), $"{fixture} {backend} primary grown vs presized");
        Same(Slot(4096), Slot(1), $"{fixture} {backend} slot grown vs presized");
        output.WriteLine($"{fixture} {backend}: {plan.Count} forwards through growths equal the presized caches', bit for bit");
    }

    // ---------------------------------------------------------------- concurrency through the engine

    /// <summary>
    /// 2, 4 and 8 requests served together by the engine (prompts of 37-700 tokens in the scheduler's chunks beside other
    /// requests' decode rows, then batched decode) give the greedy tokens each gives served alone by the same engine, up to a
    /// near-tie where a backend's batched rows round apart from lone ones (the alone run's top-two gap at the parting).
    /// </summary>
    [Theory]
    [InlineData("v41", "managed", 4)]
    [InlineData("v41", "ggml", 2)]
    [InlineData("v41", "ggml", 4)]
    [InlineData("v41", "ggml", 8)]
    public Task ConcurrentRequestsMatchSequentialOnes(string fixture, string executor, int concurrency)
        => AssertConcurrentMatchesSequential(fixture, BackendOf(executor), concurrency);

    /// <summary>The same over two whole-layer stages on the managed executor (the VMs' --layer-split serving), the prompts
    /// one step through the stages after another or pipelined as the GPU executors run them (several requests' prompt chunks
    /// of a step one pipeline beside the shorter chunks and decode rows).</summary>
    [Theory]
    [InlineData("v41", 4, false)]
    [InlineData("v41", 4, true)]
    public Task ConcurrentRequestsMatchSequentialOnesOverStages(string fixture, int concurrency, bool pipelined)
        => AssertConcurrentMatchesSequential(fixture, BackendType.Cpu, concurrency, stages: 2, pipelined);

    [MlxTheory]
    [InlineData("v41", 4)]
    public Task ConcurrentRequestsMatchSequentialOnesOnMlx(string fixture, int concurrency)
        => AssertConcurrentMatchesSequential(fixture, BackendType.Mlx, concurrency);

    private async Task AssertConcurrentMatchesSequential(string fixture, BackendType backend, int concurrency, int stages = 1, bool pipelined = false)
    {
        using var _ = KvF16();
        const int maxNew = 24;
        int[] lengths = { 37, 700, 150, 410, 90, 620, 260, 530 };
        // (Two prompts longer than a piece that end within a round of the model's windows, 512 rows: a step carries both whole.)
        if (pipelined) lengths[2] = 450;
        int[][] prompts = Enumerable.Range(0, concurrency).Select(r => Tokens(lengths[r], 0x68E31DA4u + (uint)r * 977u)).ToArray();
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 1024, MaxNumRunningSequences = 8, MaxPrefillChunkSize = 256, NumBlocks = 512, BlockSize = 16,
            EnablePrefixCaching = false, DecodeQuantumTokens = 2, StopRepetition = false,
        };
        // Exact prefill: a lone prompt is one call of YOCO's replay and the same prompt beside others a few 256-row chunks, each a
        // call of its own, so under YOCO the two compute different rows by design (approximate); like is compared with like here.
        const bool yoco = false;
        var sequential = new int[concurrency][];
        for (int r = 0; r < concurrency; r++)
        {
            using StandardDecoderModel model = Create(fixture, backend, yoco, stages);
            model.PipelinedPromptForTests = pipelined;
            using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
            sequential[r] = (await Collect(engine.SubmitRequest(new SequenceState($"seq{r}", prompts[r], maxNew, cfg.BlockSize, SamplingConfig.Greedy))))
                .ToArray();
        }
        using StandardDecoderModel together = Create(fixture, backend, yoco, stages);
        together.PipelinedPromptForTests = pipelined;
        int[][] concurrent;
        using (var engine = new InferenceEngine(together, cfg, NullLogger.Instance))
        {
            var gate = new ComputeGate();
            gate.Close();
            engine.ComputeGate = gate;
            var handles = prompts.Select((p, r) => engine.SubmitRequest(new SequenceState($"req{r}", p, maxNew, cfg.BlockSize, SamplingConfig.Greedy)))
                .ToArray();
            // The engine reads its queue again after it was held at the gate, so every request is in its first step. Opened while the
            // engine stood between its queue and the gate, the last request came a step late, and no step had two long prompts.
            Assert.True(SpinWait.SpinUntil(() => engine.StepsHeldByGate > 0, TimeSpan.FromMinutes(1)), "the engine was not held at the gate");
            gate.Open();
            concurrent = (await Task.WhenAll(handles.Select(Collect)).WaitAsync(TimeSpan.FromMinutes(10))).Select(t => t.ToArray()).ToArray();
            Assert.True(together.MultiSequenceForwardCount > 0, "the engine must serve the requests in batched steps over their slots");
            if (pipelined) Assert.True(together.PipelinedMultiPromptSteps > 0, "no step's prompts ran pipelined together");
        }
        int identical = 0;
        var partings = new List<string>();
        for (int r = 0; r < concurrency; r++)
        {
            Assert.True(concurrent[r].Length > 0, $"request {r} produced nothing");
            int at = Enumerable.Range(0, Math.Min(concurrent[r].Length, sequential[r].Length)).FirstOrDefault(t => concurrent[r][t] != sequential[r][t], -1);
            if (at < 0 && concurrent[r].Length == sequential[r].Length)
            {
                identical++;
                continue;
            }
            Assert.True(at >= 0, $"{fixture} {backend}: request {r} ends otherwise than its sequential stream");
            (double margin, int rank) = GreedyMargin(Create(fixture, backend, yoco, stages), prompts[r], sequential[r], at, concurrent[r][at]);
            partings.Add($"request {r} at token {at} (top-two gap {margin:E2}, rank {rank})");
            Assert.True(AcceptedParting(fixture, backend, margin, rank),
                $"{fixture} {backend}: request {r} parts from its sequential stream at token {at} (top-two gap {margin:E2}, the concurrent token's rank {rank})");
        }
        output.WriteLine($"{fixture} {backend}{(stages > 1 ? $" on {stages} stages" : "")}{(pipelined ? $" (pipelined: {together.PipelinedMultiPromptSteps} steps of several prompts, {together.PipelinedSlotPrompts} chunks)" : "")}, {concurrency} concurrent requests: {identical}/{concurrency} streams identical to the sequential ones" +
            (partings.Count > 0 ? "; near-ties: " + string.Join("; ", partings) : ""));
    }

    /// <summary>The relative top-two gap at which a greedy parting between differently shaped steps (or YOCO calls) is a near-tie:
    /// twice the widest frozen legacy chunking spread of the fixture's kind (the design's near-tie rule; Q8_0 2.8e-2 on ggml_cuda,
    /// F32 7.1e-3 on Metal).</summary>
    private static double NearTie(string fixture) => fixture.EndsWith("-f32", StringComparison.Ordinal) ? 1.5e-2 : 5.6e-2;

    /// <summary>
    /// A greedy parting between two paths of other step shapes is accepted at a near-tie of the reference's logits, or, on a Q8_0
    /// fixture, at a choice that flipped inside the network (S2 allowance 3: a router or indexer selection that flips moves one
    /// output's logits by 0.2-0.33 in relative L2 on every pair of the legacy's own lanes; the managed executor's Q8 products
    /// depend on the step's rows, ggml-cuda's kernels on its shape): the other token one of the reference's top 4, within
    /// <see cref="Q8FlipGap"/> of its best. On ggml_vulkan since ggml 1.3 a flip moves one token's logit by more than the legacy
    /// lanes' flips did (a row read q8_1 activations in a several-row step and F32 ones alone; <see cref="AssertWithinBoundOrFlips"/>:
    /// on the A40 an expert flip at a 4.9e-3 score gap moved the step's logits 0.41 in relative L2, token 33 by +0.27 to the top
    /// and token 180 by about +0.6 into the top 3), so there the other token is any within Q8FlipGap of the best (A40: the
    /// streams of 2, 4 and 8 concurrent requests parted at token 20 for the 13th token, 0.175 below the best; with
    /// GGML_VK_DISABLE_MMVQ=1 the concurrent streams met the rule above).
    /// </summary>
    private static bool AcceptedParting(string fixture, BackendType backend, double margin, int rank)
        => margin <= NearTie(fixture) || (!fixture.EndsWith("-f32", StringComparison.Ordinal)
            && (rank <= 4 || backend == BackendType.GgmlVulkan) && margin <= Q8FlipGap);

    /// <summary>The relative top-two gap a flip inside the network moves (S2 allowance 3's 0.2-0.33 relative L2, the low end).</summary>
    private const double Q8FlipGap = 0.2;

    private static async Task<List<int>> Collect(InferenceRequestHandle handle)
    {
        var tokens = new List<int>();
        await foreach (int t in handle.Tokens.ReadAllAsync())
            tokens.Add(t);
        await handle.Completion;
        return tokens;
    }

    /// <summary>The relative top-two gap of greedy step <paramref name="at"/> of <paramref name="produced"/> after
    /// <paramref name="prompt"/>, read alone on <paramref name="model"/> (disposed here), and the rank there of
    /// <paramref name="other"/> (the other path's token; 1 = the best).</summary>
    private static (double Margin, int Rank) GreedyMargin(StandardDecoderModel model, int[] prompt, int[] produced, int at, int other = -1)
    {
        using (model)
        {
            float[] logits = model.ForwardRefill(prompt);
            for (int i = 0; i < at; i++) logits = model.Forward(new[] { produced[i] });
            int rank = other < 0 ? 0 : 1 + logits.Count(v => v > logits[other]);
            return (TopTwoMargin(logits), rank);
        }
    }

    private static double TopTwoMargin(float[] logits)
    {
        float first = float.NegativeInfinity, second = float.NegativeInfinity, scale = 0;
        foreach (float v in logits)
        {
            scale = Math.Max(scale, Math.Abs(v));
            if (v > first) { second = first; first = v; }
            else if (v > second) second = v;
        }
        return (first - second) / Math.Max(scale, 1e-30f);
    }

    // ---------------------------------------------------------------- rewinds

    /// <summary>
    /// Rewinds as far as the rings reach answer as a fresh prefill of the same tokens in the same calls, bit for bit: 500 rows
    /// past a 400-token prompt (every raw ring and compressor ring lapped past the target's window) rewound to an odd target
    /// and to the prompt's end; a 16-row block of which the verify keeps one (a speculative rejection); then the history again
    /// and 8 decode steps. Exact prefill (V4.1's YOCO off), so the fresh run's calls are the rewound run's.
    /// </summary>
    [Theory]
    [InlineData("v41", "managed")]
    [InlineData("v41-f32", "managed")]
    [InlineData("v41", "ggml")]
    public void RewindsAsFarAsTheRingsEqualAFreshPrefill(string fixture, string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = KvF16();
        int[] t = Tokens(900, 0x3C6EF372u);
        int[] other = Tokens(500, 0xA54FF53Au);
        int[] tail = Tokens(10, 0x510E527Fu);
        foreach (int target in new[] { 401, 400 })
        {
            List<float[]> Run(bool rewind)
            {
                using StandardDecoderModel model = Create(fixture, backend);
                var outputs = new List<float[]>();
                model.Forward(t[..400]);
                if (target > 400) model.Forward(t[400..target]);
                if (rewind)
                {
                    model.Forward(other[..(900 - target)]);                       // 500 rows past the prompt, in one call
                    Assert.False(model.TryTruncateKVCache(target - 645), $"{fixture}: a rewind past the rings' reach was taken");
                    Assert.True(model.TryTruncateKVCache(target), $"{fixture}: the rewind from 900 to {target} was refused");
                    model.Forward(other[..16]);                                   // a verify block that keeps one row
                    Assert.True(model.TryTruncateKVCache(target + 1), $"{fixture}: the verify block's rejection was refused");
                    Assert.True(model.TryTruncateKVCache(target), $"{fixture}: the rewind to {target} was refused");
                }
                outputs.Add((float[])model.Forward(tail[..2]).Clone());
                for (int i = 2; i < tail.Length; i++) outputs.Add((float[])model.Forward(new[] { tail[i] }).Clone());
                return outputs;
            }
            List<float[]> fresh = Run(rewind: false), rewound = Run(rewind: true);
            double worst = Enumerable.Range(0, fresh.Count).Max(i => RelL2(fresh[i], rewound[i]));
            output.WriteLine($"{fixture} {backend}: 900 -> {target} (and a 16-row block rejected), then 9 rows, vs a fresh prefill: worst relL2 {worst:E3}");
            Assert.True(Enumerable.Range(0, fresh.Count).All(i => fresh[i].AsSpan().SequenceEqual(rewound[i])),
                $"{fixture} {backend}: the rewound cache answers {worst:E3} from a fresh prefill of the same calls (target {target})");
        }
    }

    // ---------------------------------------------------------------- YOCO in the slot engine

    /// <summary>
    /// The slot engine's prompt chunks are calls of V4.1's YOCO replay: the long prompt in one unified step and in uneven chunks
    /// (37, 300 and the rest, each a step of its own) answers bit for bit as the model's forwards of the same calls, which S3 holds
    /// to the legacy's frozen <c>@yoco</c> outputs; the replay layers were cut in the slot steps.
    /// </summary>
    [Theory]
    [InlineData("managed", 1, false)]
    [InlineData("managed", 2, false)]
    [InlineData("ggml", 1, false)]
    public void YocoInTheSlotEnginesChunksEqualsYocoInTheModelsCalls(string executor, int stages, bool pipelined)
    {
        BackendType backend = BackendOf(executor);
        using var _ = KvF16();
        foreach (int[] cuts in new[] { Array.Empty<int>(), new[] { 37, 300 } })
        {
            int prompt = DeepSeekGoldens.LongPrompt("v41");
            int[] t = Tokens(prompt + DeepSeekGoldens.DecodeSteps, 0x2545F491u);
            var calls = new List<int[]>();
            int at = 0;
            foreach (int length in cuts) { calls.Add(t[at..(at + length)]); at += length; }
            calls.Add(t[at..prompt]);
            for (int p = prompt; p < t.Length; p++) calls.Add(new[] { t[p] });

            List<float[]> forwards;
            // The model's forwards on one device (S3: a layer split's equal them bit for bit), the slot steps on the stages.
            using (StandardDecoderModel model = Create("v41", backend, yoco: true))
                forwards = calls.Select(c => (float[])model.Forward(c).Clone()).ToList();
            List<float[]> steps;
            int cutSteps;
            int pipelinedPrompts;
            using (StandardDecoderModel model = Create("v41", backend, yoco: true, stages: stages))
            {
                // The stages' pipelined prompt (the VMs' ggml_cuda layer split runs a lone prompt so).
                model.PipelinedPromptForTests = pipelined;
                model.EnsureSequenceSlot("r", t.Length + 1);
                steps = new List<float[]>();
                int start = 0;
                var logits = new float[1][];
                foreach (int[] call in calls)
                {
                    Assert.True(model.TryForwardUnified(new[] { "r" }, new[] { call }, new[] { start }, logits));
                    steps.Add((float[])logits[0].Clone());
                    start += call.Length;
                }
                cutSteps = model.ReplayCutSteps;
                pipelinedPrompts = model.PipelinedSlotPrompts;
            }
            if (pipelined) Assert.True(pipelinedPrompts > 0, "the prompt did not run pipelined over the stages");
            string label = cuts.Length == 0 ? "one call" : "calls of 37, 300 and the rest";
            double worst = Enumerable.Range(0, steps.Count).Max(i => RelL2(steps[i], forwards[i]));
            output.WriteLine($"v41 {backend} YOCO{(stages > 1 ? $" on {stages} stages" : "")}{(pipelined ? $" (pipelined: {pipelinedPrompts} prompts)" : "")}, the long prompt in {label}: slot steps vs model forwards worst relL2 {worst:E3}; {cutSteps} steps cut");
            Assert.True(cutSteps > 0, "the slot engine's prompt steps were never cut");
            for (int i = 0; i < steps.Count; i++)
                Assert.True(steps[i].AsSpan().SequenceEqual(forwards[i]), $"v41 {backend} YOCO ({label}) output {i}: {RelL2(steps[i], forwards[i]):E3} apart");
        }
    }

    /// <summary>
    /// A lone prompt over whole-layer stages runs pipelined (the VMs' ggml_cuda layer split: wavefronts of 256-row chunks, then the
    /// last row alone) and answers bit for bit as the stages' steps one after another over the same rows (rings of 256-row steps,
    /// a 1,025-token prompt: four 256-row steps and the last row either way), exact and under YOCO: each chunk's KV-source rows
    /// reach the later stages' mirrors (the stage extra, which the pipelined wavefronts had dropped: a later stage's ratio-2
    /// layers read stale compressed rows, 8e-2 apart), and YOCO's replay cuts the chunks in the stage holding the replay layer
    /// (the pipelined steps had run every row, said once: "row replay is off for steps over layers 0..1 alone").
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ThePipelinedPromptOverStagesEqualsTheStagesStepByStep(bool yoco)
    {
        using var _ = KvF16();
        int[] t = Tokens(1025 + DeepSeekGoldens.DecodeSteps, 0x2545F491u);
        List<float[]> Run(bool pipelined, out int cuts, out int pipelinedPrompts)
        {
            StandardDecoderModel.RingGeometryForTests.Value = (256, 256);
            try
            {
                using StandardDecoderModel model = Create("v41", BackendType.Cpu, yoco, stages: 2);
                model.PipelinedPromptForTests = pipelined;
                model.EnsureSequenceSlot("r", t.Length + 1);
                var rows = new List<float[]>();
                var logits = new float[1][];
                Assert.True(model.TryForwardUnified(new[] { "r" }, new[] { t[..1025] }, new[] { 0 }, logits));
                rows.Add((float[])logits[0].Clone());
                for (int p = 1025; p < t.Length; p++)
                {
                    Assert.True(model.TryForwardUnified(new[] { "r" }, new[] { new[] { t[p] } }, new[] { p }, logits));
                    rows.Add((float[])logits[0].Clone());
                }
                cuts = model.ReplayCutSteps;
                pipelinedPrompts = model.PipelinedSlotPrompts;
                return rows;
            }
            finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
        }
        List<float[]> stepped = Run(pipelined: false, out int steppedCuts, out int steppedPrompts);
        List<float[]> pipelinedRows = Run(pipelined: true, out int pipelinedCuts, out int prompts);
        double worst = Enumerable.Range(0, stepped.Count).Max(i => RelL2(stepped[i], pipelinedRows[i]));
        output.WriteLine($"v41{(yoco ? " YOCO" : "")} on 2 stages: the pipelined prompt ({prompts} prompts, {pipelinedCuts} cut steps) vs the stages step " +
            $"by step ({steppedCuts} cut steps): worst relL2 {worst:E3} over {stepped.Count} outputs");
        Assert.True(prompts > 0 && steppedPrompts == 0, "the prompt did not run pipelined (or the stepped arm did)");
        if (yoco) Assert.True(pipelinedCuts > 0 && pipelinedCuts == steppedCuts, $"the pipelined prompt cut {pipelinedCuts} steps, the stepped {steppedCuts}");
        for (int i = 0; i < stepped.Count; i++)
            Assert.True(stepped[i].AsSpan().SequenceEqual(pipelinedRows[i]), $"output {i}: the pipelined prompt answers {RelL2(stepped[i], pipelinedRows[i]):E3} apart");
    }

    /// <summary>
    /// Several requests' prompts in one slot step over whole-layer stages (the server's even share of its step among concurrent
    /// prompts) run as one pipeline of each prompt's own chunks, then one step of the prompts' last rows beside the decode rows of
    /// a request already answering, and every request answers as it does served alone, bit for bit, exact and under YOCO (each
    /// prompt its own replay call, cut in the stage holding the replay layer): prompts of 1,025 and 700 tokens (four 256-row
    /// chunks and three, the last rows apart) beside a decoding request, then 4 decode steps of all three. The step had run as
    /// one step through the stages one after another: DeepSeek V4.1 over four A40s, eight ~3.3K-token prompts at once, 346 tok/s
    /// of prompt against the legacy's 485.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PipelinedPromptsOfSeveralRequestsOverStagesAnswerAsEachRequestAlone(bool yoco)
    {
        using var _ = KvF16();
        int[] a = Tokens(1025, 0x2545F491u), b = Tokens(700, 0x9E3779B9u), c = Tokens(40, 0x7F4A7C15u);
        int[][] fed = Enumerable.Range(0, 3).Select(r => Tokens(5, 0x165667B1u + (uint)r * 131u)).ToArray();
        (List<float[]> Rows, int Prompts, int MultiSteps, int Cuts) Serve(bool together)
        {
            StandardDecoderModel.RingGeometryForTests.Value = (256, 256);
            try
            {
                using StandardDecoderModel model = Create("v41", BackendType.Cpu, yoco, stages: 2);
                model.PipelinedPromptForTests = true;
                string[] ids = { "a", "b", "c" };
                foreach (string id in ids) model.EnsureSequenceSlot(id, a.Length + 8);
                var one = new float[1][];
                Assert.True(model.TryForwardUnified(new[] { "c" }, new[] { c }, new[] { 0 }, one));
                // Each request's logits at each step: its prompt's last row (c: its first decode row), then the fed tokens.
                var rows = new List<float[]>();
                int[] at = { 0, 0, c.Length };
                int[][] first = { a, b, new[] { fed[2][4] } };
                if (together)
                {
                    var logits = new float[3][];
                    Assert.True(model.TryForwardUnified(ids, first, (int[])at.Clone(), logits));
                    rows.AddRange(logits.Select(l => (float[])l.Clone()));
                }
                else
                    for (int r = 0; r < 3; r++)
                    {
                        Assert.True(model.TryForwardUnified(new[] { ids[r] }, new[] { first[r] }, new[] { at[r] }, one));
                        rows.Add((float[])one[0].Clone());
                    }
                for (int r = 0; r < 3; r++) at[r] += first[r].Length;
                for (int k = 0; k < 4; k++)
                {
                    if (together)
                    {
                        var logits = new float[3][];
                        Assert.True(model.TryForwardUnified(ids, Enumerable.Range(0, 3).Select(r => new[] { fed[r][k] }).ToArray(), (int[])at.Clone(), logits));
                        rows.AddRange(logits.Select(l => (float[])l.Clone()));
                    }
                    else
                        for (int r = 0; r < 3; r++)
                        {
                            Assert.True(model.TryForwardUnified(new[] { ids[r] }, new[] { new[] { fed[r][k] } }, new[] { at[r] }, one));
                            rows.Add((float[])one[0].Clone());
                        }
                    for (int r = 0; r < 3; r++) at[r]++;
                }
                return (rows, model.PipelinedSlotPrompts, model.PipelinedMultiPromptSteps, model.ReplayCutSteps);
            }
            finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
        }
        var alone = Serve(together: false);
        var together = Serve(together: true);
        int bitEqual = Enumerable.Range(0, alone.Rows.Count).Count(i => alone.Rows[i].AsSpan().SequenceEqual(together.Rows[i]));
        double worst = Enumerable.Range(0, alone.Rows.Count).Max(i => RelL2(alone.Rows[i], together.Rows[i]));
        output.WriteLine($"v41{(yoco ? " YOCO" : "")} on 2 stages: two prompts beside a decode row pipelined in one step ({together.MultiSteps} " +
            $"steps, {together.Prompts} prompts, {together.Cuts} cut steps) vs each request alone ({alone.Prompts} prompts, {alone.Cuts} " +
            $"cut steps): {bitEqual}/{alone.Rows.Count} outputs bit-equal, worst relL2 {worst:E3}");
        Assert.Equal(2, alone.Prompts);
        Assert.Equal(2, together.Prompts);
        Assert.Equal(1, together.MultiSteps);
        if (yoco) Assert.True(together.Cuts > 0 && together.Cuts == alone.Cuts, $"the pipelined prompts cut {together.Cuts} steps, alone {alone.Cuts}");
        for (int i = 0; i < alone.Rows.Count; i++)
            Assert.True(alone.Rows[i].AsSpan().SequenceEqual(together.Rows[i]),
                $"output {i} (request {"abc"[i % 3]}): together {RelL2(alone.Rows[i], together.Rows[i]):E3} from alone");
    }

    /// <summary>
    /// V4.1's index sources select by their own ratio's rows (ratio 1 past 512 positions, ratio 2 past 1,024 on the fixture), and
    /// each combination is its own graph: a prompt crossing both boundaries in rounds of one shape (1,537 tokens: three 512-row
    /// rounds and a last row; its third round the first where the ratio-2 sources select) and decode steps past a 1,025-token
    /// prompt (its last row the 1-row step before the ratio-2 sources select) answer as the same tokens in calls of other shapes,
    /// within the F32 fixture's chunking spread. The family's variant had said only "some source selects": the third round ran
    /// on the second's graph, which the managed executor's plan had freed a node of (and a cached GGML graph would have attended
    /// the ratio-2 rows densely).
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void SelectionBoundariesOfEachRatioRunTheirOwnGraphs(string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = KvF16();
        foreach (int prompt in new[] { 1537, 1025 })
        {
            int[] t = Tokens(prompt + 4, 0x1F83D9ABu);
            List<float[]> Run(int[] cuts)
            {
                using StandardDecoderModel model = Create("v41-f32", backend);
                var outputs = new List<float[]>();
                int at = 0;
                float[] last = null;
                foreach (int length in cuts.Append(prompt - cuts.Sum()))
                {
                    last = model.Forward(t[at..(at + length)]);
                    at += length;
                }
                outputs.Add((float[])last.Clone());
                for (int p = prompt; p < t.Length; p++) outputs.Add((float[])model.Forward(new[] { t[p] }).Clone());
                return outputs;
            }
            List<float[]> whole = Run(Array.Empty<int>()), other = Run(new[] { 1000, 24 });
            double worst = Enumerable.Range(0, whole.Count).Max(i => RelL2(whole[i], other[i]));
            // The F32 fixture's chunking spread: twice the lane's frozen legacy one (ggml_metal 7.1e-3), at least 5e-3; on the VM's
            // GPU lanes the runtime's own recorded one (S3: ggml_cuda 1.33e-2 with its TF32 products, ggml_vulkan 6.5e-2).
            string lane = DeepSeekGoldens.LaneKey(backend);
            double bound = Math.Max(5e-3, DeepSeekGoldens.Find("v41-f32/sparse", lane) == null ? 0
                : 2 * DeepSeek4RuntimeGoldensTests.LegacyChunkingSpread(lane, "v41-f32"));
            bound = Math.Max(bound, backend switch { BackendType.GgmlCuda => 2 * 1.33e-2, BackendType.GgmlVulkan => 2 * 6.5e-2, _ => 0 });
            output.WriteLine($"v41-f32 {backend}: a {prompt}-token prompt in one call vs calls of 1000, 24 and the rest, then 4 decode steps: worst relL2 {worst:E3} (bound {bound:E2})");
            Assert.True(worst <= bound, $"{prompt}-token prompt: {worst:E3} between the chunkings (a step on another selection's graph; bound {bound:E2})");
        }
    }

    /// <summary>A prompt chunk of the slot engine skips the replay layers' rows before its replay start, and a rewind whose next
    /// window reaches them is refused (the prefix cache's CanMaterialize too), one within the replayed tail taken.</summary>
    [Fact]
    public void ARewindIntoTheSlotEnginesSkippedRowsIsRefused()
    {
        using var _ = KvF16();
        int[] t = Tokens(600, 0x2545F491u);
        using StandardDecoderModel model = Create("v41", BackendType.Cpu, yoco: true);
        var slots = (IBatchedPagedModel)model;
        model.EnsureSequenceSlot("r", 700);
        var logits = new float[1][];
        Assert.True(model.TryForwardUnified(new[] { "r" }, new[] { t }, new[] { 0 }, logits));   // replays [460, 600)
        Assert.True(model.ReplayCutSteps > 0);
        Assert.False(model.TryRewindSequenceState("r", 500), "a rewind whose window (372, 500) reaches the skipped rows was taken");
        Assert.True(model.TryRewindSequenceState("r", 590), "a rewind within the replayed tail was refused");
        slots.BindSequenceCache("r");
        Assert.True(slots.TryCheckpointActiveCache("cp"));
        slots.RestorePrimaryCache();
        Assert.False(model.CanMaterialize("cp", 590, 500), "the prefix cache may not truncate a payload into its skipped rows");
        Assert.True(model.CanMaterialize("cp", 590, 589));
    }

    // ---------------------------------------------------------------- checkpoints and checkpoint files

    /// <summary>
    /// A checkpoint past the rings' first lap (900 positions: the rings, the compressor rings, V4.1's Engram history and, with
    /// YOCO, its skipped spans) - cloned into a request's slot, copied on the device, into a pooled slot, and written to a
    /// checkpoint file another model instance reads back - continues exactly as a fresh run of the same calls.
    /// </summary>
    [Theory]
    [InlineData("v41", "managed", false)]
    [InlineData("v41", "managed", true)]
    [InlineData("v41", "ggml", true)]
    public void CheckpointsPastTheRingsContinueExactly(string fixture, string executor, bool yoco)
    {
        BackendType backend = BackendOf(executor);
        using var _ = KvF16();
        CheckpointChecks.AssertCheckpointsContinueExactly(() => Create(fixture, backend, yoco), 0, $"{fixture} {backend}{(yoco ? " YOCO" : "")}",
            deviceCopies: backend != BackendType.Cpu && backend != BackendType.GgmlCpu, prefix: Tokens(900, 0xBB67AE85u));
    }

    [MlxTheory]
    [InlineData("v41")]
    public void CheckpointsPastTheRingsContinueExactlyOnMlx(string fixture)
    {
        using var _ = KvF16();
        CheckpointChecks.AssertCheckpointsContinueExactly(() => Create(fixture, BackendType.Mlx), 0, $"{fixture} mlx", prefix: Tokens(900, 0xBB67AE85u));
    }

    /// <summary>A clone made with more cells than its source has zeroes past the rows the copy wrote in every cache, the compressed
    /// ones too: they hold a row per 4 or 128 cells, so what is left unzeroed is the prefix's rows whatever the clone's size.
    /// Zeroed from the prefix's length in cells on, as the plain caches are, a compressed cache's rows past the source's kept what
    /// the memory held before, and a padded window reads them.</summary>
    [Fact]
    public void AClonesCompressedCachesAreZeroedPastItsRows()
    {
        using var _ = KvF16();
        int[] prompt = Tokens(600, 0x2545F491u);
        using StandardDecoderModel model = Create("v41", BackendType.Cpu);
        var slots = (IBatchedPagedModel)model;
        slots.BindSequenceCache("a");
        model.Forward(prompt);
        Assert.True(slots.TryCheckpointActiveCache("shared"));
        slots.RestorePrimaryCache();
        var kept = new List<long>();
        foreach (int cells in new[] { 1024, 4096 })
        {
            long filled = model.CacheZeroFillBytes;
            Assert.True(model.TryCloneRetainedCache("shared", $"clone-{cells}", prompt.Length, cells));
            filled = model.CacheZeroFillBytes - filled;
            Assert.Equal(cells, model.SlotCapacityForTests($"clone-{cells}"));
            kept.Add(model.SlotCacheTensorsForTests($"clone-{cells}").Sum(t => t.Storage.ByteLength) - filled);
        }
        Assert.True(kept[0] > 0);
        Assert.Equal(kept[0], kept[1]);
    }

    /// <summary>A copy that is to go on from a part of a state holds the rows of that part alone, and the compressors' and the token history's
    /// rings whole, where the part's positions have cells of their own: it answers as the whole copy that was cut back. It computes the rows
    /// behind the part itself, so it goes back among them, though YOCO skipped those positions in the state it was taken from.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void ACopyOfAPartAnswersAsTheWholeOneCutBack(string executor)
    {
        using var _ = KvF16();
        int[] told = Tokens(900, 0x3C6EF372u), tail = Tokens(240, 0x510E527Fu);
        using StandardDecoderModel model = Create("v41", BackendOf(executor), yoco: true);
        float[] Run(string id, int[] tokens, int start)
        {
            var logits = new float[1][];
            Assert.True(model.TryForwardUnified(new[] { id }, new[] { tokens }, new[] { start }, logits));
            return (float[])logits[0].Clone();
        }
        Assert.Equal(0, model.EnsureSequenceSlot("told", told.Length));
        Run("told", told[..600], 0);
        Run("told", told[600..], 600);   // YOCO skips [0, 460) and [600, 760)
        Assert.True(model.RetainSequenceCacheAs("told", "kept"));
        Assert.True(model.TryCloneRetainedCache("kept", "whole", int.MaxValue, 0));
        Assert.True(model.TryRewindSequenceState("whole", 595));
        Assert.True(model.TryCloneRetainedCache("kept", "part", 595, 0));
        Assert.True(model.SlotCapacityForTests("part") < model.SlotCapacityForTests("whole"));
        foreach (int from in new[] { 0, 120 })
            Assert.Equal(Run("whole", tail[from..(from + 120)], 595 + from), Run("part", tail[from..(from + 120)], 595 + from));
        foreach (string id in new[] { "whole", "part" }) Assert.True(model.TryRewindSequenceState(id, 820), $"{id}: did not go back");
        Assert.Equal(Run("whole", tail[..9], 820), Run("part", tail[..9], 820));
    }

    /// <summary>
    /// A V4.1 checkpoint file (format 8) carries what format 7 lost: the Engram token history (the restored slot's next n-grams
    /// hash the prompt's ids, so it answers as the in-memory clone does) and YOCO's skipped spans (a rewind into them stays
    /// refused after the file is read back). A file of the previous format (7) is refused, not read wrong.
    /// </summary>
    [Fact]
    public void V41CheckpointFilesCarryTheEngramHistoryAndTheSkippedSpans()
    {
        using var _ = KvF16();
        int[] prompt = Tokens(600, 0x2545F491u);
        int[] tail = Tokens(6, 0x9B05688Cu);
        byte[] file;
        var expected = new List<float[]>();
        using (StandardDecoderModel model = Create("v41", BackendType.Cpu, yoco: true))
        {
            var slots = (IBatchedPagedModel)model;
            slots.BindSequenceCache("a");
            model.Forward(prompt);   // one call: YOCO replays [460, 600) in layers 3..4
            Assert.True(slots.TryCheckpointActiveCache("shared"));
            foreach (int token in tail) expected.Add((float[])model.Forward(new[] { token }).Clone());
            slots.RestorePrimaryCache();
            using var stream = new MemoryStream();
            Assert.True(slots.TryExportRetainedCache("shared", stream));
            file = stream.ToArray();
            Assert.Equal(8, BitConverter.ToInt32(file, 4));
        }
        using StandardDecoderModel other = Create("v41", BackendType.Cpu, yoco: true);
        var otherSlots = (IBatchedPagedModel)other;
        Assert.True(otherSlots.TryImportRetainedCache("restored", new MemoryStream(file)), "the file was refused");
        Assert.False(other.CanMaterialize("restored", 600, 500), "the restored payload lost its skipped spans: a rewind into them was allowed");
        Assert.True(other.CanMaterialize("restored", 600, 595));
        Assert.True(otherSlots.TryCloneRetainedCache("restored", "c"));
        otherSlots.BindSequenceCache("c");
        Assert.False(other.TryTruncateKVCache(500), "the restored slot lost its skipped spans: a rewind into them was taken");
        for (int i = 0; i < tail.Length; i++)
        {
            float[] got = other.Forward(new[] { tail[i] });
            Assert.True(got.AsSpan().SequenceEqual(expected[i]), $"row {i} after the file: {RelL2(got, expected[i]):E3} from the clone's (the Engram history)");
        }
        otherSlots.RestorePrimaryCache();

        byte[] previous = (byte[])file.Clone();
        BitConverter.GetBytes(7).CopyTo(previous, 4);
        Assert.False(otherSlots.TryImportRetainedCache("previous", new MemoryStream(previous)), "a format-7 file was read");
        output.WriteLine($"v41 checkpoint file: {file.Length:N0} bytes (format 8); history and skipped spans restored; format 7 refused");
    }

    // ---------------------------------------------------------------- multi-turn prefix reuse

    /// <summary>
    /// Conversations served through the engine for four turns, the way chat templates render them:
    /// <list type="bullet">
    /// <item><b>plain</b>: each turn's prompt is the previous prompt, its reply and a new user message: a turn reuses the whole
    /// previous turn (all but the reply's last token);</item>
    /// <item><b>thinking</b>: the previous answer is rendered back without its reasoning and with the closing tag in place of the
    /// prompt's last token (DeepSeek's <c>&lt;think&gt;</c>), so the history leaves the cache one token before the previous
    /// prompt's end, and past its reply: a turn reuses the previous prompt but its last token (the prompt-end checkpoint, rewound
    /// by one), where the legacy V4 reused 0 and the legacy V4.1 that much from its own prompt-boundary checkpoint;</item>
    /// <item>an <b>identical resend</b> of the last prompt reuses all but its last token.</item>
    /// </list>
    /// Every reply is a cold run's, or leaves it only at a near-tie (a reused turn's calls are not a cold prefill's: the Q8_0
    /// fixtures' products, and V4.1's YOCO replay, depend on them).
    /// </summary>
    [Theory]
    [InlineData("v41", "managed", "plain", false)]
    [InlineData("v41", "managed", "thinking", false)]
    [InlineData("v41", "managed", "thinking", true)]
    [InlineData("v41", "ggml", "thinking", true)]
    public Task FollowUpTurnsReuseTheirConversation(string fixture, string executor, string mode, bool yoco)
        => AssertMultiTurn(fixture, BackendOf(executor), mode == "thinking", yoco);

    private async Task AssertMultiTurn(string fixture, BackendType backend, bool thinking, bool yoco)
    {
        using var _ = KvF16();
        const int turns = 4, maxNew = 20, reasoning = 6;
        const int Think = 200, EndThink = 201;
        var served = new List<(int Turn, List<int> Prompt, List<int> Reply, int Reused, int Expected)>();
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        List<int> prompt = Tokens(260, 0xC1059ED8u).Select(Plain).Append(Think).ToList();
        string label = $"{fixture} {backend} {(thinking ? "thinking" : "plain")}{(yoco ? " YOCO" : "")}";
        using (StandardDecoderModel model = Create(fixture, backend, yoco))
        {
            SchedulerConfig config = MultiTurnConfig();
            using var engine = new InferenceEngine(model, config, NullLogger.Instance);
            int expected = 0;
            for (int turn = 0; turn <= turns; turn++)
            {
                bool resend = turn == turns;
                var request = new SequenceState($"t{turn}", prompt.ToList(), maxNew, config.BlockSize, SamplingConfig.Greedy, cacheScope: "conversation");
                InferenceCompletion done = (await RunTogether(engine, new[] { request }, timeout.Token))[0];
                List<int> reply = request.OutputTokens.ToList();
                served.Add((turn, prompt.ToList(), reply, done.PrefixCacheReusedTokens, expected));
                if (resend) break;
                List<int> user = Tokens(30, 0x367CD507u + (uint)turn).Select(Plain).ToList();
                // The next turn: identical again (the resend), or the history as the template renders it.
                List<int> next = turn + 1 == turns ? prompt.ToList()
                    : thinking ? prompt.Take(prompt.Count - 1).Append(EndThink).Concat(reply.Skip(Math.Min(reasoning, reply.Count))).Concat(user).Append(Think).ToList()
                    : prompt.Concat(reply).Concat(user).ToList();
                // What the conversation's cache holds that the next prompt starts with: the identical resend all but its last
                // token; a thinking turn the previous prompt but its last; a plain turn the previous prompt and reply but the
                // reply's last token (never forwarded).
                expected = turn + 1 == turns ? prompt.Count - 1 : thinking ? prompt.Count - 1 : prompt.Count + reply.Count - 1;
                prompt = next;
            }
        }
        foreach (var (turn, p, reply, reused, expected) in served)
        {
            List<int> cold = Cold(fixture, backend, yoco, p, maxNew, timeout.Token);
            bool same = cold.SequenceEqual(reply) || (reply.Count == cold.Count + 1 && reply[^1] == Eos && cold.SequenceEqual(reply.Take(cold.Count)));
            output.WriteLine($"{label} turn {turn}{(turn == turns ? " (identical resend)" : "")}: prompt {p.Count}, reused {reused} " +
                $"(expected at least {expected}), reply {reply.Count} tokens, cold reply {(same ? "identical" : "DIFFERENT")}");
            Assert.True(reused >= expected, $"{label} turn {turn}: reused {reused}, expected at least {expected}");
            AssertSameReply(cold, reply, fixture, backend, yoco, p, $"{label} turn {turn}");
        }
    }

    /// <summary>
    /// A thinking turn whose reasoning runs past the rings' reach (a 700-token reply: no rewind from its end state reaches back
    /// to the prompt) still reuses its prompt on the next turn, from the prompt-end checkpoint the engine took when the prompt
    /// finished (rewound by one token: the closing tag replaces the prompt's last). The legacy reached it through the checkpoint
    /// its slot took at the last prompt boundary.
    /// </summary>
    [Theory]
    [InlineData("v41", "ggml")]
    public async Task AThinkingTurnPastTheRingsReachReusesItsPromptFromTheCheckpoint(string fixture, string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = KvF16();
        const int Think = 200, EndThink = 201, reply = 700;
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        List<int> first = Tokens(300, 0x6A09E667u).Select(Plain).Append(Think).ToList();
        using StandardDecoderModel model = Create(fixture, backend, yoco: DeepSeekGoldens.IsV41(fixture));
        SchedulerConfig config = MultiTurnConfig();
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        SamplingConfig untilTheLimit = SamplingConfig.Greedy;
        untilTheLimit.IgnoreEos = true;   // a reasoning reply that runs to its token limit, as a long one does
        var turn1 = new SequenceState("long0", first.ToList(), reply, config.BlockSize, untilTheLimit, cacheScope: "long");
        await RunTogether(engine, new[] { turn1 }, timeout.Token);
        List<int> answer = turn1.OutputTokens.ToList();
        Assert.Equal(reply, answer.Count);
        Assert.False(model.CanTruncateKVCache(first.Count + answer.Count - 1, first.Count - 1), "the rings still reach the prompt's end");
        List<int> second = first.Take(first.Count - 1).Append(EndThink).Concat(answer.Skip(answer.Count - 20))
            .Concat(Tokens(30, 0x3C6EF372u).Select(Plain)).Append(Think).ToList();
        var turn2 = new SequenceState("long1", second, 8, config.BlockSize, SamplingConfig.Greedy, cacheScope: "long");
        InferenceCompletion done = (await RunTogether(engine, new[] { turn2 }, timeout.Token))[0];
        output.WriteLine($"{fixture} {backend}: a {answer.Count}-token reasoning reply, then a turn that re-renders it: reused " +
            $"{done.PrefixCacheReusedTokens} of the {first.Count}-token previous prompt");
        Assert.True(done.PrefixCacheReusedTokens >= first.Count - 1,
            $"reused {done.PrefixCacheReusedTokens}, expected the previous prompt but its last token ({first.Count - 1})");
    }

    /// <summary>The fixtures' end-of-sequence token.</summary>
    private const int Eos = 1;

    /// <summary>A prompt token of the conversation (not the fixture's EOS, 1, nor the think tags 200 and 201).</summary>
    private static int Plain(int token) => token is 1 or 200 or 201 ? token + 7 : token;

    private static SchedulerConfig MultiTurnConfig() => new()
    {
        BlockSize = 16, NumBlocks = 1024, MaxNumRunningSequences = 2, MaxNumBatchedTokens = 512, SoloPrefillChunkSize = 512,
        EnablePrefixCaching = true, StopRepetition = false,
    };

    private static async Task<InferenceCompletion[]> RunTogether(InferenceEngine engine, SequenceState[] requests, CancellationToken token)
    {
        var gate = new ComputeGate();
        gate.Close();
        engine.ComputeGate = gate;
        var handles = requests.Select(r => engine.SubmitRequest(r)).ToArray();
        gate.Open();
        InferenceCompletion[] done = await Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(token);
        await engine.WhenStepSettledAsync().WaitAsync(token);
        return done;
    }

    /// <summary>The reply a fresh model with no cache gives for <paramref name="prompt"/>.</summary>
    private List<int> Cold(string fixture, BackendType backend, bool yoco, List<int> prompt, int maxNew, CancellationToken token)
    {
        using StandardDecoderModel model = Create(fixture, backend, yoco);
        var config = new SchedulerConfig { BlockSize = 16, NumBlocks = 256, MaxNumRunningSequences = 1, StopRepetition = false, SoloPrefillChunkSize = 512 };
        using var session = new CliInferenceSession(model, config, NullLogger.Instance);
        return session.Generate(prompt, maxNew, SamplingConfig.Greedy, cancellationToken: token, enablePrefixCache: false).Tokens;
    }

    /// <summary>The served reply is the cold one, or leaves it only where <see cref="AcceptedParting"/> says. (The engine's
    /// output keeps the EOS that ended it, the CLI session's reply does not.)</summary>
    private void AssertSameReply(List<int> cold, IReadOnlyList<int> served, string fixture, BackendType backend, bool yoco, List<int> prompt, string label)
    {
        if (served.Count == cold.Count + 1 && served[^1] == Eos) served = served.Take(cold.Count).ToList();
        int at = Enumerable.Range(0, Math.Min(cold.Count, served.Count)).FirstOrDefault(t => cold[t] != served[t], -1);
        if (at < 0 && cold.Count == served.Count) return;
        Assert.True(at >= 0, $"{label}: the reply differs from a cold run's ({served.Count} vs {cold.Count} tokens)");
        (double margin, int rank) = GreedyMargin(Create(fixture, backend, yoco), prompt.ToArray(), cold.ToArray(), at, served[at]);
        output.WriteLine($"{label}: parts from the cold reply at token {at} (top-two gap {margin:E2}, the served token's rank {rank})");
        Assert.True(AcceptedParting(fixture, backend, margin, rank),
            $"{label}: the reply leaves a cold run's at token {at}, where its top-two gap is {margin:E2} (the served token's rank {rank})");
    }
}
