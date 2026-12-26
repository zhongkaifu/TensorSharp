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
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>GraphOp.FlashAttnExt of a prompt's rows over caches of halves on ggml_metal (the kernels of tsg_metal_prompt_attn.h on a
/// device with Metal's tensor API, ggml-metal's elsewhere) against the attention written out in C#: under a causal mask given by its
/// pattern or a mask of any values, and over the cells that a GraphOp.TopKMask chooses.</summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalPromptAttentionTests(ITestOutputHelper output)
{
    /// <summary>A mask's cells: a causal one, by its pattern or by its values; a sliding window's; one that adds to the scores; and one
    /// that opens cells here and there, and to some rows none.</summary>
    public enum Cells { Causal, CausalValues, Window, Added, Scattered }

    private sealed record Shape(int Width, int Heads, int Groups, int Rows, int Cells);

    private bool KernelsRun()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        if (GgmlMetalStepKernels.PromptAttentionAvailable) return true;
        output.WriteLine("NOT RUN: this GPU has no tensor API with the layout the kernels are written for");
        return false;
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(256, 16, 2, 40, 300, 200, 0, Cells.Causal, 1f)]       // eight query heads a key/value head: four rows a tile
    [InlineData(256, 16, 2, 40, 300, 200, 0, Cells.CausalValues, 1f)]
    [InlineData(256, 16, 2, 131, 131, 0, 0, Cells.Causal, 8f)]        // a prompt from its first cell on; rows that look at a few cells
    [InlineData(256, 8, 2, 50, 640, 560, 0, Cells.Window, 1f)]
    [InlineData(256, 8, 2, 50, 640, 560, 0, Cells.Scattered, 1f)]
    [InlineData(256, 24, 2, 19, 700, 650, 13, Cells.Causal, 1f)]      // twelve: two rows a tile; no row sees the first cells
    [InlineData(256, 3, 1, 50, 77, 20, 0, Cells.Added, 1f)]
    [InlineData(192, 12, 4, 29, 90, 60, 31, Cells.Causal, 1f)]
    [InlineData(192, 12, 4, 29, 90, 60, 0, Cells.Window, 4f)]
    [InlineData(128, 8, 8, 65, 1100, 1000, 0, Cells.Causal, 1f)]      // one: 32 rows a tile
    [InlineData(128, 8, 8, 65, 1100, 1000, 0, Cells.Scattered, 1f)]
    [InlineData(128, 32, 1, 18, 260, 230, 0, Cells.Causal, 1f)]       // thirty-two: a row a tile
    [InlineData(128, 16, 4, 33, 4200, 4100, 0, Cells.Causal, 8f)]
    [InlineData(64, 16, 2, 17, 33, 10, 0, Cells.Causal, 1f)]
    [InlineData(64, 4, 4, 100, 100, 0, 0, Cells.Added, 1f)]
    [InlineData(64, 8, 4, 37, 41, 4, 9, Cells.Causal, 1f)]            // rows that see nothing yet
    public void EveryRowAttendsWhatItsMaskLeavesIt(int width, int heads, int groups, int rows, int cells, int start, int floor, Cells kind, float peaks)
    {
        if (!KernelsRun()) return;
        var s = new Shape(width, heads, groups, rows, cells);
        var pattern = new CausalMaskInput(cells, start, rows, floor);
        Half[] mask = MaskOf(s, pattern, kind);
        float scale = peaks / MathF.Sqrt(width);
        foreach (bool together in new[] { false, true })
        {
            Operands x = OperandsOf(s, mask, rows * 31 + cells, together, spoiled: kind == Cells.Causal);
            float[] got = null;
            using (new MetalStepParts(GgmlMetalStepKernels.PromptAttention))
                Assert.Equal((1, 0), Taken(() => got = Run(s, x, mask, kind == Cells.Causal ? pattern : null, scale)));
            double worst = Worst(s, x, mask, scale, got);
            string line = $"{s}, {kind} from {start}, a cell's heads {(together ? "together" : "apart")}, peaks {peaks}: {worst:E2} off the exact row at worst";
            output.WriteLine(line);
            // (The queries go in as halves: a score is off by a part of its size.)
            Assert.True(worst < 1.5e-3 * Math.Max(1, peaks), line);
        }
    }

    /// <summary>What a selection leaves open: the cells of the pools that a row picks with a score above -inf, and its further ones,
    /// where the mask below is open. Picks and cells out of range, picks named twice, picks a row has no use for and picks a stride
    /// apart are all among them, and rows that keep nothing. No mask of the selection is computed.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(256, 16, 2, 40, 1200, 4, 40, true, true)]
    [InlineData(256, 16, 2, 40, 1200, 4, 40, false, true)]
    [InlineData(256, 24, 2, 21, 603, 3, 20, true, true)]       // pools that lie across two blocks of four
    [InlineData(256, 24, 2, 21, 603, 3, 20, false, false)]
    [InlineData(256, 4, 1, 33, 500, 0, 90, true, true)]        // a pick is a cell itself
    [InlineData(192, 6, 6, 18, 260, 4, 65, true, false)]       // one query head a key/value head
    [InlineData(128, 32, 2, 50, 900, 8, 16, false, true)]
    [InlineData(64, 8, 4, 100, 30000, 4, 300, true, true)]     // more blocks than a pass over them takes
    public void ASelectionsCellsAreAttendedWithoutItsMask(int width, int heads, int groups, int rows, int cells, int poolCells, int picks, bool pattern,
        bool extras)
    {
        if (!KernelsRun()) return;
        var s = new Shape(width, heads, groups, rows, cells);
        var causal = new CausalMaskInput(cells, cells - rows, rows, 3);
        Half[] below = MaskOf(s, causal, pattern ? Cells.Causal : Cells.Added);
        Selection choice = SelectionOf(s, poolCells, picks, extras);
        Half[] open = choice.Over(s, below);
        Operands x = OperandsOf(s, open, rows + cells, together: true, spoiled: true);
        float scale = 2f / MathF.Sqrt(width);
        float[] ours = null, ggmls = null;
        (long all, long chosen) = (0, 0);
        using (new MetalStepParts(GgmlMetalStepKernels.PromptAttention))
            (all, chosen) = Taken(() => ours = Run(s, x, below, pattern ? causal : null, scale, choice));
        Assert.Equal((1, 1), (all, chosen));
        // ggml's attention reads every cell: it gets the same operands without the spoiled ones.
        using (var native = new NativeEnvScope())
        using (new MetalStepParts(0))
        {
            native.Set("TS_METAL_QSA_ATTN", "0");
            Assert.Equal((0, 0), Taken(() => ggmls = Run(s, x.Mended(), below, pattern ? causal : null, scale, choice)));
        }
        double worst = Worst(s, x, open, scale, ours), theirs = Worst(s, x.Mended(), open, scale, ggmls, empty: false);
        string line = $"{s}, {picks} picks of {poolCells} cells, mask by its {(pattern ? "pattern" : "values")}: {worst:E2} off the exact row at worst, ggml's {theirs:E2}";
        output.WriteLine(line);
        Assert.True(worst < 3e-3, line);
        Assert.True(theirs < 3e-3, line);   // the selection written out here is what the op's mask leaves open
    }

    /// <summary>A plan's run gives the mask's pattern or its values, whatever the run before it gave.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void EachRunHasItsOwnMask()
    {
        if (!KernelsRun()) return;
        var s = new Shape(128, 8, 2, 40, 256);
        using var _ = new MetalStepParts(GgmlMetalStepKernels.PromptAttention);
        (CausalMaskInput Pattern, Cells Kind)[] runs =
        [
            (new(s.Cells, 5, s.Rows, 0), Cells.Causal), (new(s.Cells, 200, s.Rows, 60), Cells.Causal), (new(s.Cells, 90, s.Rows, 0), Cells.Window),
            (new(s.Cells, 30, s.Rows, 7), Cells.Causal), (new(s.Cells, 216, s.Rows, 0), Cells.Added), (new(s.Cells, 50, s.Rows, 2, blockSize: 4), Cells.Causal),
        ];
        float scale = 1f / MathF.Sqrt(s.Width);
        Half[][] masks = [.. runs.Select(r => MaskOf(s, r.Pattern, r.Kind))];
        Operands x = OperandsOf(s, null, 77, together: true, spoiled: false);
        float[][] got = RunMany(s, x, [.. masks.Zip(runs, (m, r) => (m, r.Kind == Cells.Causal ? r.Pattern : null))], scale, null);
        for (int i = 0; i < runs.Length; i++)
        {
            double worst = Worst(s, x, masks[i], scale, got[i]);
            output.WriteLine($"run {i}, {runs[i].Kind}: {worst:E2}");
            Assert.True(worst < 1.5e-3, $"run {i}: {worst:E2}");
        }
    }

    /// <summary>What stays with ggml's kernels: the few rows of a decoder's step, caches in F32, other widths, scores that saturate, F32
    /// all the way, and everything when the kernels are off.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherAttentionsStayGgmls()
    {
        if (!KernelsRun()) return;
        long Nodes(Shape s, bool halves = true, long precision = GraphAttentionPrecision.F32Accumulation, float softcap = 0)
        {
            var pattern = new CausalMaskInput(s.Cells, s.Cells - s.Rows, s.Rows, 0);
            Half[] mask = MaskOf(s, pattern, Cells.CausalValues);
            Operands x = OperandsOf(s, mask, 3, together: true, spoiled: false);
            float scale = 1f / MathF.Sqrt(s.Width);
            float[] got = null;
            long nodes = Taken(() => got = Run(s, x, mask, null, scale, null, halves, precision, softcap)).All;
            if (softcap == 0) Assert.True(Worst(s, x, mask, scale, got) < 3e-3, $"{s}, halves {halves}, precision {precision}");
            return nodes;
        }
        var prompt = new Shape(128, 8, 2, 60, 200);
        using (new MetalStepParts(GgmlMetalStepKernels.PromptAttention))
        {
            Assert.Equal(1, Nodes(prompt));
            Assert.Equal(1, Nodes(prompt with { Rows = 17 }));
            Assert.Equal(0, Nodes(prompt with { Rows = 16 }));
            Assert.Equal(0, Nodes(prompt, halves: false));
            Assert.Equal(0, Nodes(prompt with { Width = 96 }));
            Assert.Equal(0, Nodes(prompt with { Width = 512 }));
            Assert.Equal(0, Nodes(prompt with { Width = 64, Heads = 64, Groups = 1 }));
            Assert.Equal(0, Nodes(prompt, softcap: 30f));
            Assert.Equal(0, Nodes(prompt, precision: GraphAttentionPrecision.ExactF32));
        }
        using (new MetalStepParts(GgmlMetalStepKernels.FullAttention))
            Assert.Equal(0, Nodes(prompt));
    }

    /// <summary>A prompt through the shared decoder of each family whose heads the kernels take, against the same prompt on ggml's
    /// attention, and the steps behind it.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("qwen3.5 moe")]
    [InlineData("gemma4")]          // sliding windows; its global heads are 512 wide
    [InlineData("lfm3")]
    [InlineData("nemotron")]
    [InlineData("muse-glimmer")]
    public void DecodersAnswerAsOnGgmlsAttention(string family)
    {
        if (!KernelsRun()) return;
        using IDisposable cache = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        DirectoryInfo folder = Directory.CreateTempSubdirectory("ts-prompt-attention");
        try
        {
            string path = Path.Combine(folder.FullName, "model.gguf");
            _ = family switch
            {
                "qwen3.5 moe" => new Qwen35MoeSyntheticModelBuilder().Write(path),
                "gemma4" => new Gemma4DenseSyntheticModelBuilder().Write(path),
                "lfm3" => new Lfm3SyntheticModelBuilder().Write(path),
                "nemotron" => new NemotronSyntheticModelBuilder { AttentionHeadDim = 64 }.Write(path),
                _ => new MuseGlimmerSyntheticModelBuilder().Write(path),
            };
            float[][] Answer(int parts, out long nodes)
            {
                using var _ = new MetalStepParts(parts);
                long before = GgmlMetalStepKernels.PromptAttentionNodes();
                using ModelBase model = ModelBase.Create(path, BackendType.GgmlMetal);
                int Token(int i) => 3 + (i * 37 + i / 7) % 240;
                var rows = new List<float[]> { (float[])model.Forward([.. Enumerable.Range(0, 200).Select(Token)]).Clone() };
                rows.Add((float[])model.Forward([.. Enumerable.Range(200, 45).Select(Token)]).Clone());
                for (int i = 245; i < 248; i++) rows.Add((float[])model.Forward([Token(i)]).Clone());
                nodes = GgmlMetalStepKernels.PromptAttentionNodes() - before;
                return [.. rows];
            }
            const int others = ~GgmlMetalStepKernels.PromptAttention & 0xff;
            float[][] theirs = Answer(others, out long none), ours = Answer(others | GgmlMetalStepKernels.PromptAttention, out long nodes);
            double[] errors = Qwen4ExpRuntimeTests.RowErrors(theirs, ours);
            output.WriteLine($"{family}: {nodes} nodes; rows apart from ggml's attention by {string.Join(" ", errors.Select(e => e.ToString("E1")))}");
            Assert.Equal(0, none);
            Assert.True(nodes >= 2, $"{family}: {nodes} nodes in two prompt steps");
            Qwen4ExpRuntimeTests.AssertClose(theirs, ours, 3e-3, family);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    private static (long All, long Chosen) Taken(Action run)
    {
        long all = GgmlMetalStepKernels.PromptAttentionNodes(), chosen = GgmlMetalStepKernels.PromptAttentionNodes(chosenCells: true);
        run();
        return (GgmlMetalStepKernels.PromptAttentionNodes() - all, GgmlMetalStepKernels.PromptAttentionNodes(chosenCells: true) - chosen);
    }

    /// <summary>Queries [width, rows, heads], keys and values [width, cells, groups], or with the heads of a token together.</summary>
    private sealed record Operands(float[] Q, Half[] K, Half[] V, bool Together)
    {
        public Operands Mended()
        {
            static Half[] Finite(Half[] x) => Array.ConvertAll(x, v => Half.IsNaN(v) ? (Half)0.25f : v);
            return this with { K = Finite(K), V = Finite(V) };
        }
    }

    private static int At(Shape s, bool together, int heads, int rows, int row, int head) => (together ? row * heads + head : head * rows + row) * s.Width;

    /// <summary>With <paramref name="spoiled"/>, the cells that no row sees hold no numbers.</summary>
    private static Operands OperandsOf(Shape s, Half[] mask, int seed, bool together, bool spoiled)
    {
        var rng = new Random(seed);
        float Normal() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        float[] q = [.. Enumerable.Range(0, s.Width * s.Rows * s.Heads).Select(_ => Normal())];
        Half[] k = [.. Enumerable.Range(0, s.Width * s.Cells * s.Groups).Select(_ => (Half)Normal())], v = Array.ConvertAll(k, _ => (Half)Normal());
        if (spoiled)
            for (int c = 0; c < s.Cells; c++)
                if (!Enumerable.Range(0, s.Rows).Any(r => !Half.IsNegativeInfinity(mask[r * s.Cells + c])))
                    for (int g = 0; g < s.Groups; g++)
                    {
                        int at = At(s, together, s.Groups, s.Cells, c, g);
                        k.AsSpan(at, s.Width).Fill(Half.NaN);
                        v.AsSpan(at, s.Width).Fill(Half.NaN);
                    }
        return new(q, k, v, together);
    }

    private static Half[] MaskOf(Shape s, CausalMaskInput pattern, Cells kind)
    {
        var bits = new ushort[s.Rows * s.Cells];
        pattern.FillF16(bits);
        Half[] mask = MemoryMarshal.Cast<ushort, Half>(bits.AsSpan()).ToArray();
        var rng = new Random(s.Rows + s.Cells);
        for (int r = 0; r < s.Rows; r++)
            for (int c = 0; c < s.Cells; c++)
            {
                ref Half cell = ref mask[r * s.Cells + c];
                if (Half.IsNegativeInfinity(cell)) continue;
                cell = kind switch
                {
                    Cells.Window when pattern.Start + r - c >= 37 => Half.NegativeInfinity,
                    Cells.Added => (Half)(rng.Next(5) * 0.375f - 1f),
                    Cells.Scattered when rng.Next(9) != 0 || c < 11 || r is 5 or > 32 and < 41 => Half.NegativeInfinity,
                    _ => cell,
                };
            }
        return mask;
    }

    private sealed record Selection(int Stride, int Top, int[] Picks, float[] Scores, int[] Pools, int PoolCells, int Extra, int[] Extras)
    {
        /// <summary>The mask <paramref name="below"/> with every cell closed that the selection does not keep.</summary>
        public Half[] Over(Shape s, Half[] below)
        {
            var mask = new Half[below.Length];
            Array.Fill(mask, Half.NegativeInfinity);
            int pools = Scores.Length / s.Rows;
            for (int r = 0; r < s.Rows; r++)
            {
                void Keep(int cell) { if (cell >= 0 && cell < s.Cells) mask[r * s.Cells + cell] = below[r * s.Cells + cell]; }
                foreach (int pick in Picks.AsSpan(r * Stride, Top))
                {
                    if (pick < 0 || pick >= pools || !(Scores[r * pools + pick] > float.NegativeInfinity)) continue;
                    if (Pools == null) Keep(pick);
                    else foreach (int cell in Pools.AsSpan(pick * PoolCells, PoolCells)) Keep(cell);
                }
                for (int i = 0; i < Extra; i++) Keep(Extras[r * Extra + i]);
            }
            return mask;
        }
    }

    private static Selection SelectionOf(Shape s, int poolCells, int top, bool extras)
    {
        var rng = new Random(s.Cells * 3 + top);
        int count = poolCells == 0 ? s.Cells : s.Cells / poolCells + 2, stride = top + 5;   // (the last pools name cells past the window)
        int[] pools = poolCells == 0 ? null : [.. Enumerable.Range(0, count * poolCells).Select(i => i % 17 == 16 ? -1 : i)];
        var picks = new int[s.Rows * stride];
        var scores = new float[s.Rows * count];
        for (int r = 0; r < s.Rows; r++)
        {
            for (int i = 0; i < count; i++) scores[r * count + i] = rng.Next(6) switch { 0 => float.NegativeInfinity, 1 => float.PositiveInfinity, 2 => float.NaN, _ => rng.NextSingle() };
            int near = rng.Next(count);   // (neighbouring rows and picks share blocks)
            for (int i = 0; i < stride; i++)
                picks[r * stride + i] = rng.Next(20) switch { 0 => -1, 1 => count + rng.Next(3), < 8 => (near + i) % count, _ => rng.Next(count) };
            if (r is >= 8 and < 16) picks.AsSpan(r * stride, stride).Fill(-1);   // rows with nothing but their further cells, or nothing
        }
        const int extra = 3;
        int[] further = extras ? [.. Enumerable.Range(0, s.Rows * extra).Select(i => i / extra is >= 12 and < 16 ? -1 : s.Cells - s.Rows + i / extra - i % extra)] : null;
        return new(stride, top, picks, scores, pools, poolCells, extras ? extra : 0, further);
    }

    /// <summary>The largest distance of a row [width] of a head from the exact one, over its size: 0 for a row that sees nothing and gets
    /// zeros (with <paramref name="empty"/>; else such rows are not looked at).</summary>
    private static double Worst(Shape s, Operands x, Half[] mask, float scale, float[] got, bool empty = true)
    {
        float[] q = Array.ConvertAll(x.Q, v => (float)(Half)v);
        var worst = new double[s.Rows];
        Parallel.For(0, s.Rows, t =>
        {
            int[] seen = [.. Enumerable.Range(0, s.Cells).Where(c => !Half.IsNegativeInfinity(mask[t * s.Cells + c]))];
            var score = new double[seen.Length];
            var y = new double[s.Width];
            for (int h = 0; h < s.Heads; h++)
            {
                int group = h / (s.Heads / s.Groups), query = At(s, x.Together, s.Heads, s.Rows, t, h);
                ReadOnlySpan<float> result = got.AsSpan((t * s.Heads + h) * s.Width, s.Width);
                if (seen.Length == 0)
                {
                    if (empty) foreach (float value in result) worst[t] = Math.Max(worst[t], value == 0 ? 0 : double.PositiveInfinity);
                    continue;
                }
                double top = double.NegativeInfinity, sum = 0, error = 0, size = 0;
                for (int i = 0; i < seen.Length; i++)
                {
                    int key = At(s, x.Together, s.Groups, s.Cells, seen[i], group);
                    double dot = 0;
                    for (int d = 0; d < s.Width; d++) dot += q[query + d] * (double)(float)x.K[key + d];
                    top = Math.Max(top, score[i] = dot * scale + (float)mask[t * s.Cells + seen[i]]);
                }
                Array.Clear(y);
                for (int i = 0; i < seen.Length; i++)
                {
                    int value = At(s, x.Together, s.Groups, s.Cells, seen[i], group);
                    double p = Math.Exp(score[i] - top);
                    sum += p;
                    for (int d = 0; d < s.Width; d++) y[d] += p * (float)x.V[value + d];
                }
                for (int d = 0; d < s.Width; d++)
                {
                    double want = y[d] / sum, e = result[d] - want;
                    (error, size) = (error + e * e, size + want * want);
                }
                worst[t] = Math.Max(worst[t], double.IsNaN(error) ? double.PositiveInfinity : Math.Sqrt(error / size));
            }
        });
        return worst.Max();
    }

    private static float[] Run(Shape s, Operands x, Half[] mask, CausalMaskInput pattern, float scale, Selection choice = null, bool halves = true,
        long precision = GraphAttentionPrecision.F32Accumulation, float softcap = 0)
        => RunMany(s, x, [(mask, pattern)], scale, choice, halves, precision, softcap)[0];

    private static float[][] RunMany(Shape s, Operands x, (Half[] Values, CausalMaskInput Pattern)[] masks, float scale, Selection choice, bool halves = true,
        long precision = GraphAttentionPrecision.F32Accumulation, float softcap = 0)
    {
        var pins = new List<GCHandle>();
        var (inputs, data, sizes) = (new List<int>(), new List<IntPtr>(), new List<long>());
        var g = new GraphProgramBuilder(record: true);
        int Leaf(int format, long[] ne, Array values)
        {
            GCHandle pin = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(pin);
            long bytes = (format == GraphFormat.F16 ? 2L : 4L) * values.Length;
            int leaf = g.Leaf(GraphLeafRole.Input, format, ne, IntPtr.Zero, bytes);
            inputs.Add(leaf);
            data.Add(pin.AddrOfPinnedObject());
            sizes.Add(bytes);
            return leaf;
        }
        int By(int format, int rows, int heads, Array values)
            => x.Together ? g.Op(GraphOp.Permute, [Leaf(format, [s.Width, heads, rows], values)], [0, 2, 1, 3]) : Leaf(format, [s.Width, rows, heads], values);
        int Cache(Half[] values) => halves ? By(GraphFormat.F16, s.Cells, s.Groups, values) : By(GraphFormat.F32, s.Cells, s.Groups, Array.ConvertAll(values, v => (float)v));
        try
        {
            int q = By(GraphFormat.F32, s.Rows, s.Heads, x.Q), k = Cache(x.K), v = Cache(x.V);
            int slot = inputs.Count, mask = Leaf(GraphFormat.F16, [s.Cells, s.Rows], masks[0].Values), seen = mask, kept = 0;
            if (choice != null)
            {
                int picks = g.Op(GraphOp.View, [Leaf(GraphFormat.I32, [choice.Stride, s.Rows], choice.Picks)], [2, choice.Top, s.Rows, 1, 1, choice.Stride * sizeof(int), 0, 0, 0]);
                var sources = new List<int> { mask, picks, Leaf(GraphFormat.F32, [choice.Scores.Length / s.Rows, s.Rows], choice.Scores) };
                if (choice.Pools != null) sources.Add(Leaf(GraphFormat.I32, [choice.PoolCells, choice.Pools.Length / choice.PoolCells], choice.Pools));
                if (choice.Extras != null) sources.Add(Leaf(GraphFormat.I32, [choice.Extra, s.Rows], choice.Extras));
                seen = g.Op(GraphOp.TopKMask, sources.ToArray(), [1, choice.Pools != null ? 1 : 0, choice.Extras != null ? 1 : 0]);
                kept = choice.Top * Math.Max(choice.PoolCells, 1) + choice.Extra;
            }
            g.Output(g.Op(GraphOp.FlashAttnExt, [q, k, v, seen], [precision, kept], [scale, 0f, softcap]), s.Width * s.Heads * s.Rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            var results = new List<float[]>();
            foreach ((Half[] values, CausalMaskInput pattern) in masks)
            {
                GCHandle pin = GCHandle.Alloc(values, GCHandleType.Pinned);
                pins.Add(pin);
                data[slot] = pattern != null ? IntPtr.Zero : pin.AddrOfPinnedObject();
                var handles = new object[inputs.Count];
                handles[slot] = pattern;
                Assert.True(plan.Run(inputs.ToArray(), data.ToArray(), sizes.ToArray(), handles), plan.LastError);
                results.Add((float[])plan.Outputs[0].Clone());
            }
            return [.. results];
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
    }
}
