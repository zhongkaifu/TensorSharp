// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash serving on the shared runtime (stage S4 of docs/design/glm53flash-unified.md): the unified step's per-request
// slots over every GLM state (each KDA layer's delta state and conv window, each MLA layer's K=V latent rows and its pooled
// indexer's [key | gate] rows), token-batched steps of any width with dense and selecting sequences side by side, the prefix
// cache of a recurrent stack (class R: no truncation, prompt-end checkpoints, checkpoint files, donated end states), and
// concurrent requests through the engine. The fixtures are the frozen goldens' (S0): GLM-5.3 Flash's production widths with an
// indexer top-k of 64, so a row attends densely while it sees at most 67 cells and selects pools past that.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Cli;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeServingTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-serving-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, string> _fixtures = new();

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Fixture(string fixture)
    {
        if (_fixtures.TryGetValue(fixture, out string path)) return path;
        return _fixtures[fixture] = Glm5NextGoldens.WriteFixture(fixture, _dir);
    }

    /// <summary>The runtime family of <paramref name="fixture"/> on <paramref name="backend"/> (whole-layer stages when
    /// <paramref name="stages"/> &gt; 1).</summary>
    private StandardDecoderModel Create(string fixture, BackendType backend, int stages = 1)
    {
        var model = (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(Fixture(fixture), backend, layerSplitDegree: stages);
        Assert.IsType<Glm5NextRuntimeModel>(model);
        return model;
    }

    /// <summary>The cache rows each lane runs with (the goldens': F32 on the managed lane, F16 on the others).</summary>
    private static IDisposable Kv(BackendType backend) => KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));

    private static BackendType BackendOf(string executor) => executor switch
    {
        "managed" => BackendType.Cpu,
        "ggml" => TestGates.PinnedGgmlBackend,
        "mlx" => BackendType.Mlx,
        _ => throw new ArgumentOutOfRangeException(nameof(executor)),
    };

    private static int[] Tokens(int count, uint seed) => Glm5NextGoldens.Tokens(count, seed);

    private static double RelL2(float[] a, float[] b) => MuseGlimmerGoldens.Distance(a, b).RelL2;

    /// <summary>Cells a row attends densely: past them it selects pools (top_k + kpool - 1 on the fixtures).</summary>
    private const int Budget = Glm5NextGoldens.SparseBudget;

    // ---------------------------------------------------------------- what the family declares

    /// <summary>The family serves on the unified step with persistable checkpoints, as a recurrent stack: its KDA states are not
    /// addressed by position, so the prefix cache keeps whole states (class R: no truncation, end states copied and donated,
    /// prompt-end checkpoints) and the model rewinds only to its length or to zero.</summary>
    [Fact]
    public void TheFamilyServesOnSlotsAsARecurrentStack()
    {
        using var _ = Kv(BackendType.Cpu);
        using StandardDecoderModel model = Create("g5n", BackendType.Cpu);
        Assert.True(ExecutionCapabilities.FromModel(model).SupportsUnifiedBatching, "the family must serve on the unified step");
        var slots = (IBatchedPagedModel)model;
        Assert.True(slots.SupportsPerSequenceFusedForward);
        Assert.True(slots.SupportsPrefixCheckpoints);
        Assert.True(slots.SupportsRetainedCacheSerialization);
        PrefixCacheCapabilities caps = model.GetPrefixCacheCapabilities();
        output.WriteLine($"g5n: class {caps.Class}, truncation {caps.Truncation}, end state {caps.EndState}, persistable {caps.Persistable}, " +
            $"min tail {caps.MinTailPrefillTokens}");
        Assert.Equal(FamilyClass.R, caps.Class);
        Assert.Equal(TruncationKind.None, caps.Truncation);
        Assert.Equal(EndStateSupport.CopyAndDonate, caps.EndState);
        Assert.True(caps.CanCaptureCopy);
        Assert.True(caps.Persistable);
        // The conversations below keep their prompts off the fixture's one end-of-sequence id ('Z').
        Assert.Equal(new[] { Eos }, model.Tokenizer.EosTokenIds.ToArray());

        model.ForwardRefill(Tokens(100, 0x51ED270Bu));
        Assert.True(model.CanTruncateKVCache(100, 100));
        Assert.True(model.CanTruncateKVCache(100, 0));
        Assert.False(model.CanTruncateKVCache(100, 99), "a KDA state rewound by position");
        Assert.False(model.CanTruncateKVCache(100, 60), "a KDA state rewound into the dense regime");
    }

    // ---------------------------------------------------------------- content independence and batched == alone

    /// <summary>The members of a step: prompts past the budget (selecting from their prompt), within it for the whole run, and
    /// crossing it during decode (66: at the second decode step; 60: at the eighth), so selecting and dense sequences share every
    /// step and a sequence's emission changes mode beside the others.</summary>
    private static readonly int[] MemberLengths = { 300, 40, 66, 120, 20, 60, 90, 9 };

    private const int MemberSteps = 10;

    /// <summary>The members' prompts and fed decode tokens; <paramref name="variant"/> 1 gives other tokens of the same lengths.</summary>
    private static (int[][] Prompts, int[][] Fed) Members(int variant)
    {
        uint salt = variant == 0 ? 0u : 0x5bd1e995u;
        return (MemberLengths.Select((n, r) => Tokens(n, 0x9E3779B9u + salt + (uint)r * 7919u)).ToArray(),
            MemberLengths.Select((_, r) => Tokens(MemberSteps, 0x2545F491u + salt + (uint)r * 104729u)).ToArray());
    }

    /// <summary>Each member's logits over a run: its prompt's last row, then one per fed decode token. The prompts run in one
    /// unified step (or, <paramref name="promptsApart"/>, each a step of its own), the decode rows batched.</summary>
    private static List<float[]>[] Serve(StandardDecoderModel model, string run, int[][] prompts, int[][] fed, bool promptsApart = false)
    {
        int width = prompts.Length;
        string[] ids = Enumerable.Range(0, width).Select(i => $"{run}-{i}").ToArray();
        for (int i = 0; i < width; i++) model.EnsureSequenceSlot(ids[i], prompts[i].Length + MemberSteps + 1);
        var rows = Enumerable.Range(0, width).Select(_ => new List<float[]>()).ToArray();
        var logits = new float[width][];
        if (promptsApart)
        {
            var one = new float[1][];
            for (int i = width - 1; i >= 0; i--)
            {
                Assert.True(model.TryForwardUnified(new[] { ids[i] }, new[] { prompts[i] }, new[] { 0 }, one));
                logits[i] = (float[])one[0].Clone();
            }
        }
        else
            Assert.True(model.TryForwardUnified(ids, prompts, new int[width], logits));
        for (int i = 0; i < width; i++) rows[i].Add((float[])logits[i].Clone());
        for (int k = 0; k < MemberSteps; k++)
        {
            Assert.True(model.TryForwardUnified(ids, Enumerable.Range(0, width).Select(m => new[] { fed[m][k] }).ToArray(),
                Enumerable.Range(0, width).Select(m => prompts[m].Length + k).ToArray(), logits));
            for (int i = 0; i < width; i++) rows[i].Add((float[])logits[i].Clone());
        }
        foreach (string id in ids) model.OnSequenceReleased(id);
        return rows;
    }

    /// <summary>
    /// Content independence: a request's rows in a batched step are computed from that request alone. 8, 4 and 2 sequences a step
    /// (selecting ones beside dense ones and ones crossing the budget, prompts in one unified step, then 10 batched decode steps);
    /// each member's logits are the same whatever its companions' tokens are (the same companion lengths: the same step shapes,
    /// other content). A leak between sequences (a slot's KDA state, conv window, latent or indexer rows, a pool key, a selection
    /// plan or a mask read by another) fails this: bit for bit wherever a row's products are its own (<see cref="CompanionBound"/>).
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    [InlineData("g5n-f32", "ggml")]
    public void ARowIsTheSameWhateverItsCompanionsAre(string fixture, string executor)
        => AssertRowsIndependentOfCompanions(fixture, BackendOf(executor), promptsApart: false);

    /// <summary>The same over two whole-layer stages (--layer-split, the VMs' placement) on the managed executor.</summary>
    [Fact]
    public void ARowIsTheSameWhateverItsCompanionsAreOverStages()
        => AssertRowsIndependentOfCompanions("g5n", BackendType.Cpu, promptsApart: false, stages: 2);

    /// <summary>The same over two whole-layer stages on ggml_cuda, a device each (the VMs' --layer-split; skipped elsewhere).</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void ARowIsTheSameWhateverItsCompanionsAreOverCudaStages()
        => AssertRowsIndependentOfCompanions("g5n", BackendType.GgmlCuda, promptsApart: false, stages: 2);

    /// <summary>On MLX each prompt a step of its own (bit for bit) and the prompts batched (<see cref="CompanionBound"/>).</summary>
    [MlxTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void ARowIsTheSameWhateverItsCompanionsAreOnMlx(string fixture)
    {
        AssertRowsIndependentOfCompanions(fixture, BackendType.Mlx, promptsApart: true);
        AssertRowsIndependentOfCompanions(fixture, BackendType.Mlx, promptsApart: false);
    }

    /// <summary>
    /// What a row may round within beside other companions of the same shapes: nothing, except where an executor runs a routed
    /// product per expert over the rows routed to it in a product whose rounding follows that run's length, so a row's bits follow
    /// which experts its companions picked (their routes, not their values; DeepSeek's S4 found it on MLX):
    /// <list type="bullet">
    /// <item>the managed executor's F32 experts (the F32 fixture; its Q8_0 experts' products are row for row the per-row dot
    /// products): the design's F32 floor, 1e-4 (measured 2.5e-7);</item>
    /// <item>MLX's Q8_0 experts in a prompt step past 16 rows (routes given by the host): MLX's Q8_0 chunking spread S2
    /// recorded, 3.5e-2 (measured 1.3e-4); its decode steps and every F32 step bit for bit;</item>
    /// <item>ggml_cuda's F32 experts: upstream ggml-cuda's mul_mat_id runs a float expert's routed rows as one product whose
    /// kernel follows their count (a vector kernel for a few rows, cuBLAS past them): the batched rows' bound (measured on the
    /// A40 VM, S3: 2.5e-4; its Q8_0 experts, one MMQ kernel over every expert's rows, bit for bit).</item>
    /// </list>
    /// </summary>
    internal static double CompanionBound(string fixture, BackendType backend, bool promptsApart)
    {
        bool f32 = fixture.EndsWith("-f32", StringComparison.Ordinal);
        if (backend == BackendType.GgmlCuda && f32) return BatchedBound(fixture, backend);
        // Off the host these were measured on (CI's x64 and ARM64 runners, the VMs' GPU lanes), another ISA's or device's kernels
        // may round a routed product by its run's length too: there the batched rows' bound, each bit-equal count printed.
        if (!MeasuredHere(backend)) return BatchedBound(fixture, backend);
        if (backend == BackendType.Cpu && f32) return 1e-4;
        if (backend == BackendType.Mlx && !f32 && !promptsApart) return MlxQ8ChunkingSpread;
        return 0;
    }

    /// <summary>The runtime's Q8_0 chunking spread on MLX (S2: the long prompt in one call against uneven calls).</summary>
    private const double MlxQ8ChunkingSpread = 3.5e-2;

    internal void AssertRowsIndependentOfCompanions(string fixture, BackendType backend, bool promptsApart, int stages = 1)
    {
        using var _ = Kv(backend);
        var (p, pf) = Members(0);
        var (q, qf) = Members(1);
        double bound = CompanionBound(fixture, backend, promptsApart);
        using StandardDecoderModel model = Create(fixture, backend, stages);
        if (stages > 1) Assert.Equal(stages, model.Mesh.Stages);
        string how = (promptsApart ? "prompts a step each, decode batched" : "prompts and decode batched") + (stages > 1 ? $", {stages} stages" : "");
        int run = 0;
        foreach (int width in new[] { 8, 4, 2 })
        {
            // A: every member's own tokens; B: the even members' own, the odd ones' others; C: the reverse.
            int[][] Pick(int[][] own, int[][] other, int parity) => Enumerable.Range(0, width).Select(m => m % 2 == parity ? own[m] : other[m]).ToArray();
            var a = Serve(model, $"a{++run}", p[..width], pf[..width], promptsApart);
            var b = Serve(model, $"b{run}", Pick(p, q, 0), Pick(pf, qf, 0), promptsApart);
            var c = Serve(model, $"c{run}", Pick(p, q, 1), Pick(pf, qf, 1), promptsApart);
            double worst = 0;
            int compared = 0, bitEqual = 0;
            var flips = new List<string>();
            for (int m = 0; m < width; m++)
            {
                var other = m % 2 == 0 ? b : c;
                for (int k = 0; k < a[m].Count; k++)
                {
                    double d = RelL2(a[m][k], other[m][k]);
                    bool same = a[m][k].AsSpan().SequenceEqual(other[m][k]);
                    worst = Math.Max(worst, d);
                    compared++;
                    if (same) bitEqual++;
                    if (bound > 0 && d > bound) flips.Add(string.Create(CultureInfo.InvariantCulture, $"member {m} output {k} {d:E2}"));
                    Assert.True(bound > 0 || same,
                        $"{fixture} {backend}, {width} a step ({how}): member {m} (prompt {MemberLengths[m]}) output {k} is {d:E2} from its " +
                        "logits beside other companions (bit for bit required)");
                }
            }
            // Where a bound applies, a pool or an expert at a near-tie its rounding flips (S2's Q2/M2 rule): at most two outputs or
            // a tenth past it, none past 0.6, each printed.
            int allowed = Math.Max(2, (int)Math.Ceiling(0.1 * compared));
            output.WriteLine($"{fixture} {backend}: {width} requests a step ({how}; prompts {string.Join(",", MemberLengths.Take(width))}, " +
                $"{MemberSteps} decode steps): every member beside other companions' tokens: {bitEqual}/{compared} outputs bit-equal, worst relL2 " +
                $"{worst:E3}{(bound > 0 ? $" (bound {bound:E2}{(flips.Count > 0 ? $"; past it, a near-tie flip each: {string.Join(", ", flips)}" : "")})" : " (bit for bit required)")}");
            Assert.True(flips.Count <= allowed && worst <= 0.6,
                $"{fixture} {backend}, {width} a step ({how}): {flips.Count} outputs past the bound {bound:E2} (at most {allowed}), worst {worst:E3}");
        }
    }

    /// <summary>A batched decode step that runs as the previous one advanced (every sequence's selection plan, pool members and
    /// mask refilled one position on) answers as the step traced again, bit for bit, with dense and selecting sequences side by
    /// side and sequences crossing the budget mid-run (each crossing a new trace). S2 proved it for one sequence.</summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n", "ggml")]
    public void AdvancedBatchedDecodeStepsMatchTracedOnes(string fixture, string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = Kv(backend);
        var (p, pf) = Members(0);
        (List<float[]>[] Rows, int Advances) Run(bool disabled)
        {
            using StandardDecoderModel model = Create(fixture, backend);
            model.DecodeAdvanceDisabled = disabled;
            return (Serve(model, "r", p, pf), model.DecodeAdvances);
        }
        var traced = Run(true);
        var advanced = Run(false);
        Assert.Equal(0, traced.Advances);
        Assert.True(advanced.Advances > 0, $"{backend}: no batched decode step advanced");
        for (int m = 0; m < p.Length; m++)
            for (int k = 0; k < traced.Rows[m].Count; k++)
                Assert.True(traced.Rows[m][k].AsSpan().SequenceEqual(advanced.Rows[m][k]),
                    $"{fixture} {backend}: member {m} output {k}: an advanced batched step answers {RelL2(traced.Rows[m][k], advanced.Rows[m][k]):E3} from the traced one");
        output.WriteLine($"{fixture} {backend}: 8 sequences a step, {advanced.Advances} of {MemberSteps} batched decode steps advanced: every output bit-equal to the traced steps'");
    }

    /// <summary>
    /// Batched == alone: every member served with 2, 4 and 8 sequences a step against the same member served alone (one sequence
    /// a step, the same calls). A step's row count may move a row's rounding where an executor's products depend on it; each
    /// distance is printed with its bit-equal count, and held to the lane's bound (<see cref="BatchedBound"/>).
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    [InlineData("g5n-f32", "ggml")]
    public void BatchedRequestsAnswerAsEachRequestAlone(string fixture, string executor)
        => AssertBatchedMatchesAlone(fixture, BackendOf(executor));

    [MlxTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void BatchedRequestsAnswerAsEachRequestAloneOnMlx(string fixture) => AssertBatchedMatchesAlone(fixture, BackendType.Mlx);

    private void AssertBatchedMatchesAlone(string fixture, BackendType backend)
    {
        using var _ = Kv(backend);
        var (p, pf) = Members(0);
        using StandardDecoderModel model = Create(fixture, backend);
        var alone = new List<float[]>[MemberLengths.Length];
        for (int m = 0; m < MemberLengths.Length; m++)
            alone[m] = Serve(model, $"alone{m}", new[] { p[m] }, new[] { pf[m] })[0];
        double bound = BatchedBound(fixture, backend);
        foreach (int width in new[] { 2, 4, 8 })
        {
            var batched = Serve(model, $"w{width}", p[..width], pf[..width]);
            double worst = 0;
            int bitEqual = 0, total = 0;
            var perMember = new List<string>();
            var flips = new List<string>();
            for (int m = 0; m < width; m++)
            {
                double member = 0;
                int firstApart = -1;
                for (int k = 0; k < alone[m].Count; k++)
                {
                    double d = RelL2(batched[m][k], alone[m][k]);
                    member = Math.Max(member, d);
                    if (batched[m][k].AsSpan().SequenceEqual(alone[m][k])) bitEqual++;
                    else if (firstApart < 0) firstApart = k;
                    if (d > bound) flips.Add(string.Create(CultureInfo.InvariantCulture, $"member {m} output {k} {d:E2}"));
                    total++;
                }
                worst = Math.Max(worst, member);
                perMember.Add(member.ToString("E1", CultureInfo.InvariantCulture) + (firstApart < 0 ? "" : $"@{firstApart}"));
            }
            // A pool or an expert at a near-tie that the step's rounding flips (S2's allowances Q2 and M2): at most two outputs or a
            // tenth of them past the bound, none past 0.6, each printed.
            int allowed = Math.Max(2, (int)Math.Ceiling(0.1 * total));
            output.WriteLine($"{fixture} {backend}: {width} requests a step vs each alone: worst relL2 {worst:E3} (per member, @ the first output " +
                $"apart: {string.Join(" ", perMember)}), {bitEqual}/{total} outputs bit-equal (bound {bound:E2}" +
                (flips.Count > 0 ? $"; past it, a near-tie flip each (at most {allowed}, none past 0.6): {string.Join(", ", flips)})" : ")"));
            Assert.True(flips.Count <= allowed && worst <= 0.6,
                $"{fixture} {backend}: {width} requests a step answer {worst:E3} from each request alone ({bitEqual}/{total} bit-equal; bound {bound:E2}; " +
                $"{flips.Count} outputs past it, at most {allowed})");
        }
    }

    /// <summary>
    /// The unified step's mixed shape: a decoding request (a 60-token prompt, its decode crossing the dense budget at its eighth
    /// step) whose step also runs another request's 300-token prompt chunk (selecting), then both decoding; each against itself
    /// served alone, held to <see cref="BatchedBound"/> (bit-equal counts printed; at most two near-tie flips past it).
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    [InlineData("g5n-f32", "ggml")]
    public void ADecodeRowBesideAPromptChunkAnswersAsAlone(string fixture, string executor)
        => AssertMixedStepsAnswerAsAlone(fixture, BackendOf(executor));

    [MlxTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void ADecodeRowBesideAPromptChunkAnswersAsAloneOnMlx(string fixture) => AssertMixedStepsAnswerAsAlone(fixture, BackendType.Mlx);

    private void AssertMixedStepsAnswerAsAlone(string fixture, BackendType backend)
    {
        using var _ = Kv(backend);
        const int steps = 12;
        int[] a = Tokens(60, 0x3C6EF372u), b = Tokens(300, 0xA54FF53Au);
        int[] fedA = Tokens(steps, 0x510E527Fu), fedB = Tokens(steps, 0x9B05688Cu);
        using StandardDecoderModel model = Create(fixture, backend);
        var one = new float[1][];
        List<float[]> Alone(string id, int[] prompt, int[] fed, int decode)
        {
            model.EnsureSequenceSlot(id, prompt.Length + steps + 1);
            Assert.True(model.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, one));
            var rows = new List<float[]> { (float[])one[0].Clone() };
            for (int k = 0; k < decode; k++)
            {
                Assert.True(model.TryForwardUnified(new[] { id }, new[] { new[] { fed[k] } }, new[] { prompt.Length + k }, one));
                rows.Add((float[])one[0].Clone());
            }
            model.OnSequenceReleased(id);
            return rows;
        }
        List<float[]> aloneA = Alone("a0", a, fedA, steps), aloneB = Alone("b0", b, fedB, steps - 1);
        model.EnsureSequenceSlot("a1", a.Length + steps + 1);
        model.EnsureSequenceSlot("b1", b.Length + steps + 1);
        Assert.True(model.TryForwardUnified(new[] { "a1" }, new[] { a }, new[] { 0 }, one));
        var mixedA = new List<float[]> { (float[])one[0].Clone() };
        var mixedB = new List<float[]>();
        var two = new float[2][];
        for (int k = 0; k < steps; k++)
        {
            int[] mine = k == 0 ? b : new[] { fedB[k - 1] };
            Assert.True(model.TryForwardUnified(new[] { "a1", "b1" }, new[] { new[] { fedA[k] }, mine },
                new[] { a.Length + k, k == 0 ? 0 : b.Length + k - 1 }, two));
            mixedA.Add((float[])two[0].Clone());
            mixedB.Add((float[])two[1].Clone());
        }
        double bound = BatchedBound(fixture, backend);
        foreach (var (label, alone, mixed) in new[] { ("decoding request", aloneA, mixedA), ("prompt-chunk request", aloneB, mixedB) })
        {
            double worst = Enumerable.Range(0, alone.Count).Max(i => RelL2(mixed[i], alone[i]));
            int bitEqual = Enumerable.Range(0, alone.Count).Count(i => mixed[i].AsSpan().SequenceEqual(alone[i]));
            output.WriteLine($"{fixture} {backend}: the {label} in mixed steps (a decode row beside a 300-token prompt chunk, then both decoding) " +
                $"vs alone: per output relL2 {string.Join(" ", Enumerable.Range(0, alone.Count).Select(i => RelL2(mixed[i], alone[i]).ToString("E1", CultureInfo.InvariantCulture)))}, " +
                $"{bitEqual}/{alone.Count} bit-equal (bound {bound:E2})");
            int past = Enumerable.Range(0, alone.Count).Count(i => RelL2(mixed[i], alone[i]) > bound);
            Assert.True(past <= 2 && worst <= 0.6,
                $"{fixture} {backend}: the {label} in mixed steps answers {worst:E3} from alone at worst, {past} outputs past the bound {bound:E2} " +
                "(at most two near-tie flips)");
        }
    }

    /// <summary>
    /// What a batched row may round within against the request alone (a step's row count moves the rounding of products whose
    /// kernels or reductions follow it: no leak, which <see cref="ARowIsTheSameWhateverItsCompanionsAre"/> rules out): the lane's
    /// unit of the design's §6.1, its frozen legacy uneven-chunking spread (F32 max(10 x, 1e-4); Q8_0 max(spread, 1e-3)), with
    /// two lanes measured past their own:
    /// <list type="bullet">
    /// <item>the managed lane's Q8_0 takes the widest frozen CPU spread, ggml_cpu's 7.8e-3 (DeepSeek S4's rule for the managed lane
    /// where its own is 0): at 8 requests a step two members' logits of one step are 3.7e-3 / 4.0e-3 from alone, every other
    /// output bit for bit and the next steps too (so only that step's logits moved, not a state or cache a later step reads: a
    /// product of the last layer, which no cache keeps, rounding by the step's rows, which the head's Q8_0 activation rounding
    /// turns into the S2-measured 5e-3..1e-2 from a 1e-7);</item>
    /// <item>MLX (no legacy): F32 the S2 allowance M (1.97e-3; its F32 products are TF32 tiles whose shape follows the rows),
    /// Q8_0 ggml_cpu's spread (the cross-backend rule MLX is held to).</item>
    /// <item>ggml_vulkan's Q8_0 at least the frozen ggml_cuda lane's spread: since ggml 1.3 builds its shaders with the integer
    /// dot product, ggml-vulkan gives a quantized product of 2-8 columns q8_1 activations (MMVQ) while one column keeps F32
    /// ones on NVIDIA, so a step's rows round by their count as ggml-cuda's kernels make them (the frozen Vulkan legacy, built
    /// without integer dot, rounded one way: 4.7e-4). Measured with ggml 1.3: batched rows against each request alone 3.6e-2 on
    /// the A40 and on the RTX PRO 4000 Blackwell (5.1e-2 the bound); with GGML_VK_DISABLE_MMVQ=1 within the Vulkan legacy's
    /// own bound on the A40; the products themselves are each column's own and within q8 rounding
    /// (GgmlFewColumnProductsTests).</item>
    /// </list>
    /// Off the host these were measured on, at least the runtime's widest recorded chunking spread. Past the bound, S2's Q2/M2 rule:
    /// at most two outputs or a tenth of them, none past 0.6 (a pool or an expert at a near-tie that the rounding flips), each
    /// printed.
    /// </summary>
    internal static double BatchedBound(string fixture, BackendType backend)
    {
        bool f32 = fixture.EndsWith("-f32", StringComparison.Ordinal);
        double unit;
        if (backend == BackendType.Mlx)
            unit = f32 ? Math.Max(10 * Glm5NextRuntimeGoldensTests.LegacyDenseCrossSpread(fixture), Glm5NextRuntimeGoldensTests.MlxF32Bound())
                : Math.Max(LaneSpread(BackendType.GgmlCpu, fixture), 1e-3);
        else
        {
            double spread = LaneSpread(backend, fixture);
            if (backend == BackendType.Cpu && !f32) spread = Math.Max(spread, LaneSpread(BackendType.GgmlCpu, fixture));
            if (backend == BackendType.GgmlVulkan && !f32) spread = Math.Max(spread, FrozenSpread("ggml_cuda", fixture));
            unit = f32 ? Math.Max(10 * spread, 1e-4) : Math.Max(spread, 1e-3);
        }
        // Off the host these were measured on, the runtime's own widest recorded chunking spread (S2: Q8_0 4.1e-2 on ggml_cpu;
        // F32 10 x 7.7e-5 on ggml_metal): a lane's step shapes round there as nobody here measured.
        return MeasuredHere(backend) ? unit : Math.Max(unit, f32 ? 10 * RuntimeF32ChunkingSpread : RuntimeQ8ChunkingSpread);
    }

    /// <summary>The runtime's widest chunking spreads S2 recorded on the Mac lanes (the long prompt in one call against uneven and
    /// aligned calls): Q8_0 ggml_cpu's, F32 ggml_metal's.</summary>
    private const double RuntimeQ8ChunkingSpread = 4.1e-2, RuntimeF32ChunkingSpread = 7.7e-5;

    /// <summary>The lane's frozen legacy uneven-chunking spread (the same backend's on another host when this one's was never
    /// frozen); a backend never frozen (the VMs' GPU lanes until S0-VM freezes them) takes the widest frozen lane's.</summary>
    private static double LaneSpread(BackendType backend, string fixture)
    {
        Glm5NextGoldens.Case frozen = Glm5NextGoldens.Find($"{fixture}/sparse", Glm5NextGoldens.LaneKey(backend));
        return frozen != null ? Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(frozen.Lane, fixture)
            : Glm5NextGoldens.Lanes.Max(lane => Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(lane, fixture));
    }

    /// <summary>The widest frozen legacy uneven-chunking spread of a backend's lanes (named, not queried: no device of that
    /// backend is opened).</summary>
    private static double FrozenSpread(string backendName, string fixture)
        => Glm5NextGoldens.Lanes.Where(lane => Glm5NextGoldens.BackendOf(lane) == backendName)
            .Select(lane => Glm5NextRuntimeGoldensTests.LegacyChunkingSpread(lane, fixture)).DefaultIfEmpty(0).Max();

    /// <summary>Whether the bounds here were measured on this host's lane: its frozen legacy lane is this device's (the M5 Pro's
    /// cpu, ggml_cpu and ggml_metal lanes), or MLX (no legacy lane; measured on the M5 Pro, the only Apple silicon here).</summary>
    private static bool MeasuredHere(BackendType backend)
        => backend == BackendType.Mlx || Glm5NextGoldens.Find("g5n/sparse", Glm5NextGoldens.LaneKey(backend))?.Lane == Glm5NextGoldens.LaneKey(backend);

    /// <summary>
    /// The slot contract every slot-serving model keeps (<see cref="SlotParity"/>): three requests' slots in batched steps
    /// (prompts of different lengths, then decode, a lone step on one slot through the single-sequence forward between), a
    /// request that does not continue its slot declined, every slot released; each request as alone on the primary cache.
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    public void TheSlotContractHolds(string fixture, string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = Kv(backend);
        SlotParity.AssertBatchedSlotsMatchAlone(() => Create(fixture, backend), BatchedBound(fixture, backend), $"glm5next {fixture} {backend}");
    }

    // ---------------------------------------------------------------- slot growth

    /// <summary>
    /// A row's arithmetic does not depend on its slot's capacity: the primary grown from 256 cells (inside a prompt, across the
    /// dense budget on decode steps, then past 512 in a long call) and a request's slot reserved for 1 token and grown by its steps
    /// give the logits of caches that never grew, bit for bit (the latent rows, the indexer's [key | gate] rows and the KDA states
    /// move with their slot).
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n", "ggml")]
    public void CachesGrowingMidSequenceGiveThePresizedLogits(string fixture, string executor)
        => AssertGrowthIsExact(fixture, BackendOf(executor));

    [MlxTheory]
    [InlineData("g5n")]
    public void CachesGrowingMidSequenceGiveThePresizedLogitsOnMlx(string fixture) => AssertGrowthIsExact(fixture, BackendType.Mlx);

    private void AssertGrowthIsExact(string fixture, BackendType backend)
    {
        using var _ = Kv(backend);
        int[] tokens = Tokens(1100, 0xDEADBEEFu);
        var plan = new List<(int From, int To)> { (0, 40), (40, 60) };
        for (int p = 60; p < 80; p++) plan.Add((p, p + 1));
        plan.Add((80, 700));
        for (int p = 700; p < 708; p++) plan.Add((p, p + 1));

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
        Same(Primary(2048), Primary(256), $"{fixture} {backend} primary grown vs presized");
        Same(Slot(2048), Slot(1), $"{fixture} {backend} slot grown vs presized");
        output.WriteLine($"{fixture} {backend}: {plan.Count} forwards through growths (across the {Budget}-cell budget) equal the presized caches', bit for bit");
    }

    // ---------------------------------------------------------------- checkpoints

    /// <summary>
    /// A checkpoint (class R's only rewind: the state copied at a prompt's end) cloned into a request's slot, copied on the device,
    /// into a pooled slot, and written to a checkpoint file another model instance reads back, continues exactly as a fresh
    /// prefill of the same calls: taken inside the dense budget (23 tokens), just before it with the continuation crossing it (65:
    /// the third row after it selects), and past it (300).
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed", 23)]
    [InlineData("g5n", "managed", 65)]
    [InlineData("g5n", "managed", 300)]
    [InlineData("g5n-f32", "managed", 65)]
    [InlineData("g5n", "ggml", 23)]
    [InlineData("g5n", "ggml", 65)]
    [InlineData("g5n", "ggml", 300)]
    [InlineData("g5n-f32", "ggml", 65)]
    public void CheckpointsContinueAsAFreshPrefill(string fixture, string executor, int prefix)
    {
        BackendType backend = BackendOf(executor);
        using var _ = Kv(backend);
        // Bit for bit where measured (the same calls on a copy of the same state); a GPU lane measured nowhere yet (the VMs') is held
        // to the batched rows' bound, its distance printed by the check's failure only.
        double tolerance = MeasuredHere(backend) ? 0 : BatchedBound(fixture, backend);
        CheckpointChecks.AssertCheckpointsContinueExactly(() => Create(fixture, backend), tolerance, $"{fixture} {backend} prefix {prefix}",
            deviceCopies: backend != BackendType.Cpu, prefix: Tokens(prefix, 0xBB67AE85u + (uint)prefix));
        output.WriteLine($"{fixture} {backend}: a {prefix}-token checkpoint (clone, file{(backend != BackendType.Cpu ? ", device copies, pooled slots" : "")}) " +
            $"continues {(tolerance == 0 ? "bit for bit" : $"within {tolerance:E2}")} as a fresh prefill ({(prefix + 3 > Budget ? prefix > Budget ? "selecting" : "crossing the budget" : "dense")})");
    }

    [MlxTheory]
    [InlineData("g5n", 65)]
    [InlineData("g5n", 300)]
    public void CheckpointsContinueAsAFreshPrefillOnMlx(string fixture, int prefix)
    {
        using var _ = Kv(BackendType.Mlx);
        CheckpointChecks.AssertCheckpointsContinueExactly(() => Create(fixture, BackendType.Mlx), 0, $"{fixture} mlx prefix {prefix}",
            prefix: Tokens(prefix, 0xBB67AE85u + (uint)prefix));
    }

    /// <summary>
    /// The prefix cache's checkpoints through the engine: (a) a prompt sent again resumes at its very end from the checkpoint taken
    /// after its last step, which kept that step's logits (nothing prefilled), and answers as the first request and a cold run do;
    /// (b) a second conversation that shares a public prefix with the first (its system prompt) starts from the checkpoint taken at
    /// that prefix and prefills only its own tail, answering as a cold run. The prompts and prefixes sit on both sides of the dense
    /// budget: a 60-token prompt whose decode crosses it, a 300-token one past it; a 64-token shared prefix whose tails cross it.
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    public Task PromptEndAndSharedPrefixCheckpointsAnswerAsAColdRun(string fixture, string executor)
        => AssertEngineCheckpoints(fixture, BackendOf(executor));

    [MlxTheory]
    [InlineData("g5n")]
    public Task PromptEndAndSharedPrefixCheckpointsAnswerAsAColdRunOnMlx(string fixture) => AssertEngineCheckpoints(fixture, BackendType.Mlx);

    private async Task AssertEngineCheckpoints(string fixture, BackendType backend)
    {
        using var _ = Kv(backend);
        const int maxNew = 12;
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        using StandardDecoderModel model = Create(fixture, backend);
        using var engine = new InferenceEngine(model, MultiTurnConfig(), NullLogger.Instance);

        foreach (int length in new[] { 60, 300 })
        {
            List<int> prompt = Tokens(length, 0x6A09E667u + (uint)length).Select(Plain).ToList();
            var first = new SequenceState($"first{length}", prompt, maxNew, 16, SamplingConfig.Greedy, cacheScope: $"resend{length}");
            InferenceCompletion firstDone = (await RunTogether(engine, new[] { first }, timeout.Token))[0];
            var again = new SequenceState($"again{length}", prompt, maxNew, 16, SamplingConfig.Greedy, cacheScope: $"resend{length}");
            InferenceCompletion againDone = (await RunTogether(engine, new[] { again }, timeout.Token))[0];
            List<int> cold = Cold(fixture, backend, prompt, maxNew, timeout.Token);
            output.WriteLine($"{fixture} {backend}: a {length}-token prompt sent again reused {againDone.PrefixCacheReusedTokens} (first " +
                $"{firstDone.PrefixCacheReusedTokens}); replies first [{string.Join(",", first.OutputTokens)}] again [{string.Join(",", again.OutputTokens)}] " +
                $"cold [{string.Join(",", cold)}]");
            Assert.Equal(0, firstDone.PrefixCacheReusedTokens);
            Assert.Equal(prompt.Count, againDone.PrefixCacheReusedTokens);
            Assert.Equal(first.OutputTokens.ToList(), again.OutputTokens.ToList());
            AssertSameReply(cold, first.OutputTokens.ToList(), fixture, backend, prompt, $"{fixture} {backend} {length}-token prompt");
        }

        const int shared = 64;
        List<int> system = Tokens(shared, 0xBB67AE85u).Select(Plain).ToList();
        foreach (var (scope, tail) in new[] { ("chatA", 56), ("chatB", 40) })
        {
            List<int> prompt = system.Concat(Tokens(tail, 0x3C6EF372u + (uint)tail).Select(Plain)).ToList();
            var request = new SequenceState($"{scope}-1", prompt, maxNew, 16, SamplingConfig.Greedy, sharedPrefixTokens: shared, cacheScope: scope);
            InferenceCompletion done = (await RunTogether(engine, new[] { request }, timeout.Token))[0];
            List<int> cold = Cold(fixture, backend, prompt, maxNew, timeout.Token);
            output.WriteLine($"{fixture} {backend}: conversation {scope} ({prompt.Count} tokens, {shared} shared): reused {done.PrefixCacheReusedTokens}, " +
                $"reply [{string.Join(",", request.OutputTokens)}] cold [{string.Join(",", cold)}]");
            Assert.Equal(scope == "chatA" ? 0 : shared, done.PrefixCacheReusedTokens);
            AssertSameReply(cold, request.OutputTokens.ToList(), fixture, backend, prompt, $"{fixture} {backend} {scope}");
        }
    }

    // ---------------------------------------------------------------- concurrency through the engine

    /// <summary>
    /// 2, 4 and 8 requests served together by the engine (prompts of 37-700 tokens, dense, crossing the budget while decoding and
    /// selecting, in the scheduler's 256-row chunks beside other requests' decode rows, then batched decode) give the greedy tokens
    /// each gives served alone by the same engine, up to a near-tie where a backend's batched rows round apart from lone ones.
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed", 4)]
    [InlineData("g5n-f32", "managed", 4)]
    [InlineData("g5n", "ggml", 2)]
    [InlineData("g5n", "ggml", 4)]
    [InlineData("g5n", "ggml", 8)]
    [InlineData("g5n-f32", "ggml", 4)]
    public Task ConcurrentRequestsMatchSequentialOnes(string fixture, string executor, int concurrency)
        => AssertConcurrentMatchesSequential(fixture, BackendOf(executor), concurrency);

    /// <summary>The same over two whole-layer stages on the managed executor (the VMs' --layer-split serving).</summary>
    [Fact]
    public Task ConcurrentRequestsMatchSequentialOnesOverStages() => AssertConcurrentMatchesSequential("g5n", BackendType.Cpu, 4, stages: 2);

    /// <summary>The same over two whole-layer stages on ggml_cuda, a device each (the VMs' --layer-split; skipped elsewhere).</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public Task ConcurrentRequestsMatchSequentialOnesOverCudaStages() => AssertConcurrentMatchesSequential("g5n", BackendType.GgmlCuda, 4, stages: 2);

    [MlxTheory]
    [InlineData("g5n", 4)]
    public Task ConcurrentRequestsMatchSequentialOnesOnMlx(string fixture, int concurrency)
        => AssertConcurrentMatchesSequential(fixture, BackendType.Mlx, concurrency);

    internal async Task AssertConcurrentMatchesSequential(string fixture, BackendType backend, int concurrency, int stages = 1)
    {
        using var _ = Kv(backend);
        const int maxNew = 24;
        int[] lengths = { 50, 700, 37, 410, 150, 620, 60, 530 };
        int[][] prompts = Enumerable.Range(0, concurrency).Select(r => Tokens(lengths[r], 0x68E31DA4u + (uint)r * 977u)).ToArray();
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 1024, MaxNumRunningSequences = 8, MaxPrefillChunkSize = 256, NumBlocks = 512, BlockSize = 16,
            EnablePrefixCaching = false, DecodeQuantumTokens = 2, StopRepetition = false,
        };
        var sequential = new int[concurrency][];
        for (int r = 0; r < concurrency; r++)
        {
            using StandardDecoderModel model = Create(fixture, backend, stages);
            using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
            sequential[r] = (await Collect(engine.SubmitRequest(new SequenceState($"seq{r}", prompts[r], maxNew, cfg.BlockSize, SamplingConfig.Greedy))))
                .ToArray();
        }
        using StandardDecoderModel together = Create(fixture, backend, stages);
        int[][] concurrent;
        using (var engine = new InferenceEngine(together, cfg, NullLogger.Instance))
        {
            var gate = new ComputeGate();
            gate.Close();
            engine.ComputeGate = gate;
            var handles = prompts.Select((p, r) => engine.SubmitRequest(new SequenceState($"req{r}", p, maxNew, cfg.BlockSize, SamplingConfig.Greedy)))
                .ToArray();
            gate.Open();
            concurrent = (await Task.WhenAll(handles.Select(Collect)).WaitAsync(TimeSpan.FromMinutes(10))).Select(t => t.ToArray()).ToArray();
            Assert.True(together.MultiSequenceForwardCount > 0, "the engine must serve the requests in batched steps over their slots");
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
            (double margin, int rank) = GreedyMargin(Create(fixture, backend, stages), prompts[r], sequential[r], at, concurrent[r][at]);
            partings.Add($"request {r} (prompt {lengths[r]}) at token {at} (top-two gap {margin:E2}, rank {rank})");
            Assert.True(AcceptedParting(fixture, backend, margin, rank),
                $"{fixture} {backend}: request {r} parts from its sequential stream at token {at} (top-two gap {margin:E2}, the concurrent token's rank {rank})");
        }
        output.WriteLine($"{fixture} {backend}{(stages > 1 ? $" on {stages} stages" : "")}, {concurrency} concurrent requests (prompts " +
            $"{string.Join(",", lengths.Take(concurrency))}): {identical}/{concurrency} streams identical to the sequential ones, " +
            $"{together.MultiSequenceForwardCount} multi-sequence steps" + (partings.Count > 0 ? "; near-ties: " + string.Join("; ", partings) : ""));
        if ((backend is BackendType.Cpu or BackendType.GgmlCpu) && MeasuredHere(backend))
            Assert.True(identical == concurrency, $"{fixture} {backend}: {concurrency - identical} streams part on a lane whose batched rows were measured bit for bit");
    }

    // ---------------------------------------------------------------- multi-turn prefix reuse

    /// <summary>
    /// A conversation served through the engine for four turns and an identical resend, every reply exactly
    /// <paramref name="replyTokens"/> tokens (IgnoreEos: every arm's prompts have the same lengths), rendered as GLM-5.3 Flash's
    /// template renders history (the generation prompt ends with an open <c>think</c> tag):
    /// <list type="bullet">
    /// <item><b>plain</b> (the template's <c>clear_thinking</c> default, false, with the reasoning sent back, or the server's own
    /// raw reply tokens): each turn's prompt is the previous prompt, its whole reply and a new user message: a turn reuses the whole
    /// previous turn (the end state donated to it: its prompt and its reply);</item>
    /// <item><b>thinking</b> (a client that drops the reasoning): the previous prompt (its open tag kept), the closing tag in place
    /// of the reasoning (the reply's first <paramref name="reasoningTokens"/>), the answer and the new user message: the history
    /// leaves the cached state at the previous prompt's end, which a recurrent stack reaches only through a checkpoint there;</item>
    /// <item>an <b>identical resend</b> of the last prompt (a retry), served from the prompt-end checkpoint.</item>
    /// </list>
    /// Returns the reuse per turn and each turn's prompt and reply.
    /// </summary>
    internal static async Task<(int[] Reused, List<(List<int> Prompt, List<int> Reply)> Served)> ServeConversation(ModelBase model,
        List<int> firstPrompt, Func<int, List<int>> userTurn, int think, int endThink, int replyTokens, int reasoningTokens, bool thinking,
        CancellationToken token)
    {
        const int turns = 4;
        SchedulerConfig config = MultiTurnConfig();
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        List<int> prompt = firstPrompt.ToList();
        var reused = new List<int>();
        var served = new List<(List<int> Prompt, List<int> Reply)>();
        for (int turn = 0; turn <= turns; turn++)
        {
            SamplingConfig fixedLength = SamplingConfig.Greedy;
            fixedLength.IgnoreEos = true;
            var request = new SequenceState($"t{turn}", prompt.ToList(), replyTokens, config.BlockSize, fixedLength, cacheScope: "conversation");
            InferenceCompletion done = (await RunTogether(engine, new[] { request }, token))[0];
            List<int> reply = request.OutputTokens.ToList();
            Assert.Equal(replyTokens, reply.Count);
            reused.Add(done.PrefixCacheReusedTokens);
            served.Add((prompt.ToList(), reply));
            if (turn == turns) break;
            List<int> user = userTurn(turn);
            prompt = turn + 1 == turns ? prompt.ToList()
                : thinking ? prompt.Append(endThink).Concat(reply.Skip(reasoningTokens)).Concat(user).Append(think).ToList()
                : prompt.Concat(reply).Concat(user).Append(think).ToList();
        }
        return (reused.ToArray(), served);
    }

    /// <summary>What each turn of <see cref="ServeConversation"/> reuses at least: nothing on the first, the whole previous turn on a
    /// plain turn (its prompt and reply; one token less where an engine leaves a reply's last token unforwarded), the previous
    /// prompt on a thinking turn (its prompt-end checkpoint), the whole prompt on the resend.</summary>
    internal static int ReuseFloor(List<(List<int> Prompt, List<int> Reply)> served, int turn, bool thinking)
        => turn == 0 ? 0 : turn == served.Count - 1 ? served[turn].Prompt.Count
            : thinking ? served[turn - 1].Prompt.Count : served[turn - 1].Prompt.Count + served[turn - 1].Reply.Count - 1;

    /// <summary>The synthetic conversation (the fixtures' vocabulary): a 41-token first prompt (40 plain tokens and the open tag),
    /// 40-token replies (10 of them reasoning), 30-token user messages; the prompts cross the dense budget on turn 1.</summary>
    internal static Task<(int[] Reused, List<(List<int> Prompt, List<int> Reply)> Served)> ServeConversation(ModelBase model, bool thinking,
        CancellationToken token)
        => ServeConversation(model, Tokens(40, 0xC1059ED8u).Select(Plain).Append(Think).ToList(),
            turn => Tokens(30, 0x367CD507u + (uint)turn).Select(Plain).ToList(), Think, EndThink, TurnReply, TurnReasoning, thinking, token);

    /// <summary>Tokens each conversation turn generates, of which the first <see cref="TurnReasoning"/> are its reasoning.</summary>
    internal const int TurnReply = 40, TurnReasoning = 10;

    /// <summary>
    /// Multi-turn reuse >= the legacy's: the conversations above reuse at least what the legacy model reused on the same lane, per
    /// turn (its record, <see cref="LegacyTurnReuse"/>, measured while the legacy existed),
    /// and at least the conversation's own floor (plain: the whole previous turn; the identical resend: the whole prompt); every
    /// reply is a cold run's up to a near-tie.
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed", false)]
    [InlineData("g5n", "managed", true)]
    [InlineData("g5n", "ggml", false)]
    [InlineData("g5n", "ggml", true)]
    [InlineData("g5n-f32", "ggml", false)]
    public async Task FollowUpTurnsReuseAtLeastAsMuchAsTheLegacy(string fixture, string executor, bool thinking)
    {
        BackendType backend = BackendOf(executor);
        using var _ = Kv(backend);
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        int[] reused;
        List<(List<int> Prompt, List<int> Reply)> served;
        using (StandardDecoderModel model = Create(fixture, backend))
            (reused, served) = await ServeConversation(model, thinking, timeout.Token);
        int[] legacy = LegacyTurnReuse(backend, thinking);
        string label = $"{fixture} {backend} {(thinking ? "thinking" : "plain")}";
        output.WriteLine($"{label}: prompts {string.Join(",", served.Select(s => s.Prompt.Count))}; reused per turn (last: the identical resend) " +
            $"runtime {string.Join(",", reused)}, legacy {string.Join(",", legacy)}");
        for (int turn = 0; turn < reused.Length; turn++)
        {
            Assert.True(reused[turn] >= legacy[turn], $"{label} turn {turn}: the runtime reused {reused[turn]}, the legacy {legacy[turn]}");
            int floor = ReuseFloor(served, turn, thinking);
            Assert.True(reused[turn] >= floor, $"{label} turn {turn}: reused {reused[turn]}, expected at least {floor}");
        }
        foreach (var (turn, (prompt, reply)) in served.Select((s, i) => (i, s)))
        {
            SamplingConfig fixedLength = SamplingConfig.Greedy;
            fixedLength.IgnoreEos = true;
            List<int> cold = Cold(fixture, backend, prompt, TurnReply, timeout.Token, fixedLength);
            AssertSameReply(cold, reply, fixture, backend, prompt, $"{label} turn {turn}");
        }
    }

    /// <summary>
    /// The legacy model's reuse per turn of <see cref="ServeConversation"/> (turns 0-3, then the identical resend), measured on the
    /// Mac's cpu, ggml_cpu and ggml_metal lanes on 2026-12-13 at 10117c4d by a test that ran the legacy model's own conversations
    /// (the same on every lane; deleted with the legacy at stage S11, this is the record). The legacy keeps each conversation's exact state and nothing
    /// else (prefix-cache class N, no truncation for glm5next, no checkpoints): its native executor donates each request's slot to
    /// the next turn, its managed path continues its one resident cache. So a plain turn reuses the whole previous turn, its prompt
    /// and its reply (41 + 40, 112 + 40, 183 + 40), and neither a thinking turn (the history leaves the state at the previous
    /// prompt's end, before the reply it holds) nor an identical resend (the state holds the reply past the prompt) reuses
    /// anything.
    /// </summary>
    internal static int[] LegacyTurnReuse(BackendType backend, bool thinking)
        => thinking ? new[] { 0, 0, 0, 0, 0 } : new[] { 0, 81, 152, 223, 0 };

    // ---------------------------------------------------------------- helpers

    private const int Think = 200, EndThink = 201;

    /// <summary>The fixtures' end-of-sequence token ('Z').</summary>
    private const int Eos = 90;

    /// <summary>A prompt token of a conversation: not the fixture's end-of-sequence ids, nor the think tags.</summary>
    private static int Plain(int token) => token is Eos or Think or EndThink ? token + 7 : token;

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

    private static async Task<List<int>> Collect(InferenceRequestHandle handle)
    {
        var tokens = new List<int>();
        await foreach (int t in handle.Tokens.ReadAllAsync())
            tokens.Add(t);
        await handle.Completion;
        return tokens;
    }

    /// <summary>The reply a fresh model with no cache gives for <paramref name="prompt"/>.</summary>
    private List<int> Cold(string fixture, BackendType backend, List<int> prompt, int maxNew, CancellationToken token, SamplingConfig sampling = null)
    {
        using StandardDecoderModel model = Create(fixture, backend);
        var config = new SchedulerConfig { BlockSize = 16, NumBlocks = 256, MaxNumRunningSequences = 1, StopRepetition = false, SoloPrefillChunkSize = 512 };
        using var session = new CliInferenceSession(model, config, NullLogger.Instance);
        return session.Generate(prompt, maxNew, sampling ?? SamplingConfig.Greedy, cancellationToken: token, enablePrefixCache: false).Tokens;
    }

    /// <summary>The served reply is the cold one, or leaves it only where <see cref="AcceptedParting"/> says. (The engine's
    /// output keeps the EOS that ended it, the CLI session's reply does not.)</summary>
    private void AssertSameReply(List<int> cold, List<int> served, string fixture, BackendType backend, List<int> prompt, string label)
    {
        if (served.Count == cold.Count + 1 && served[^1] == Eos) served = served.Take(cold.Count).ToList();
        int at = Enumerable.Range(0, Math.Min(cold.Count, served.Count)).FirstOrDefault(t => cold[t] != served[t], -1);
        if (at < 0 && cold.Count == served.Count) return;
        Assert.True(at >= 0, $"{label}: the reply differs from a cold run's ({served.Count} vs {cold.Count} tokens)");
        (double margin, int rank) = GreedyMargin(Create(fixture, backend), prompt.ToArray(), cold.ToArray(), at, served[at]);
        output.WriteLine($"{label}: parts from the cold reply at token {at} (top-two gap {margin:E2}, the served token's rank {rank})");
        Assert.True(AcceptedParting(fixture, backend, margin, rank),
            $"{label}: the reply leaves a cold run's at token {at}, where its top-two gap is {margin:E2} (the served token's rank {rank})");
    }

    /// <summary>A greedy parting between two paths of other step shapes is a near-tie: the other token in the reference's top 4
    /// there, its top-two gap (relative to the largest logit) within twice the lane's widest chunking spread (the design's
    /// near-tie rule: the frozen legacy's uneven-chunking spread, or the runtime's own where it is wider, S2: ggml_cpu Q8_0 4.1e-2).
    /// Never on the CPU executors' bit-for-bit paths (those callers require identical streams).</summary>
    private static bool AcceptedParting(string fixture, BackendType backend, double margin, int rank)
        => rank <= 4 && margin <= NearTie(fixture, backend);

    private static double NearTie(string fixture, BackendType backend)
    {
        bool f32 = fixture.EndsWith("-f32", StringComparison.Ordinal);
        double legacy = LaneSpread(backend == BackendType.Mlx ? BackendType.GgmlCpu : backend, fixture);
        return 2 * Math.Max(Math.Max(legacy, f32 ? RuntimeF32ChunkingSpread : RuntimeQ8ChunkingSpread), f32 ? 1e-4 : 1e-3);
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
            float first = float.NegativeInfinity, second = float.NegativeInfinity, scale = 0;
            foreach (float v in logits)
            {
                scale = Math.Max(scale, Math.Abs(v));
                if (v > first) { second = first; first = v; }
                else if (v > second) second = v;
            }
            return ((first - second) / Math.Max(scale, 1e-30f), rank);
        }
    }
}
