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
using TensorSharp.GGML;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// MiniMax-H3-Image's text prefix cache (MiniMaxH3ImageTextPrefix): an edit that presents the same pictures reuses their rows'
/// keys and values and computes only the rest. On a tiny two-layer GQA text encoder (F32 and Q4_K projections, two synthetic
/// pictures with DeepStack taps): keeping the keys and values leaves an encode's bytes unchanged; on ggml_metal the rows the
/// classes allow give a fresh encode's bits, with the whole scores and with query blocks, for a longer and a shorter prompt
/// and for a changed second picture; the opt-in reuse of every shared row stays near a fresh encode everywhere. The cache's
/// rules (shared rows, classes, the rows a call must compute, its bounds) without a backend.
/// </summary>
public sealed class MiniMaxH3ImageTextPrefixTests(ITestOutputHelper output)
{
    private const int Hidden = 256, Heads = 4, KvHeads = 2, HeadDim = 64, Ffn = 512, Vocab = 40, Layers = 2;
    private const int Start = 4, Pad = 5, End = 6;

    // ---- the rules, no backend

    private static TextPrefixEntry Entry(int[] ids, (int, int, string)[] pictures, byte[] classes, int kvDim = 4, int width = 2) =>
        new(ids, pictures, classes, new MiniMaxH3TextKeyValues(1, ids.Length, kvDim), new float[ids.Length * width], width);

    /// <summary>Shared rows: the same ids within the presentation's rows before the prompt, cut at the first picture that is
    /// not the same picture (another key or span), even where its pads' ids agree.</summary>
    [Fact]
    public void SharedRowsAreTheSameIdsAndPictures()
    {
        int[] kept = { 1, 2, Start, Pad, Pad, Pad, End, 3, Start, Pad, Pad, End };
        var pictures = new[] { (3, 3, "a"), (9, 2, "b") };
        using TextPrefixEntry entry = Entry(kept, pictures, new byte[kept.Length]);
        int[] prompt = { 8, 9, 10 };
        TextPresentation Same(string second, params int[] tail) =>
            new(kept.Concat(tail).ToArray(), kept.Length, new[] { (3, 3, "a"), (9, 2, second) });
        Assert.Equal(12, MiniMaxH3ImageTextPrefix.SameRows(entry, Same("b", prompt)));
        // The second picture's pads have the same ids, but it is another picture: the rows end before its pads.
        Assert.Equal(9, MiniMaxH3ImageTextPrefix.SameRows(entry, Same("c", prompt)));
        // A first picture of another size: its label and start marker are shared, its pads are not.
        int[] other = { 1, 2, Start, Pad, Pad, End, 3, Start, Pad, Pad, End, 8 };
        Assert.Equal(3, MiniMaxH3ImageTextPrefix.SameRows(entry, new TextPresentation(other, 11, new[] { (3, 2, "x"), (8, 2, "b") })));
        // The shared rows never reach the prompt's: a presentation with fewer picture rows shares at most those.
        int[] one = { 1, 2, Start, Pad, Pad, Pad, End, 3, Start, 7 };
        Assert.Equal(7, MiniMaxH3ImageTextPrefix.SameRows(entry, new TextPresentation(one, 7, new[] { (3, 3, "a") })));
    }

    /// <summary>A row's class on ggml_metal: its block's key span a multiple of 4 (bit 0), the blocks' F16 masks (bit 1),
    /// unique in a block of fewer than 17 rows; every row unique on a backend that is not exact.</summary>
    [Fact]
    public void RowClassesFollowTheirQueryBlocks()
    {
        byte[] whole = MiniMaxH3ImageTextPrefix.Classes(BackendType.GgmlMetal, 82, 0, 60);
        Assert.All(whole, c => Assert.Equal(0, c));                          // 82 keys: not a multiple of 4, F32 mask
        Assert.All(MiniMaxH3ImageTextPrefix.Classes(BackendType.GgmlMetal, 84, 100, 60), c => Assert.Equal(1, c));
        byte[] blocks = MiniMaxH3ImageTextPrefix.Classes(BackendType.GgmlMetal, 82, 30, 82);
        Assert.Equal(2, blocks[0]);                                           // [0, 30): 30 keys
        Assert.Equal(3, blocks[30]);                                          // [30, 60): 60 keys
        Assert.Equal(2, blocks[60]);                                          // [60, 82): 82 keys
        byte[] small = MiniMaxH3ImageTextPrefix.Classes(BackendType.GgmlMetal, 70, 30, 70);
        Assert.Equal(MiniMaxH3ImageTextPrefix.Unique, small[60]);             // [60, 70): 10 rows
        Assert.All(MiniMaxH3ImageTextPrefix.Classes(BackendType.GgmlCuda, 82, 30, 60), c => Assert.Equal(MiniMaxH3ImageTextPrefix.Unique, c));
        Assert.All(MiniMaxH3ImageTextPrefix.Classes(BackendType.GgmlCpu, 82, 0, 60), c => Assert.Equal(MiniMaxH3ImageTextPrefix.Unique, c));
    }

    /// <summary>The rows a call computes take the kernels a whole encode's rows take: at least 17 in the call, and in the
    /// query block its first row falls in (a block of fewer is computed whole).</summary>
    [Fact]
    public void ACallKeepsSeventeenRowsInItsFirstBlock()
    {
        Assert.Equal(60, MiniMaxH3ImageTextPrefix.KernelSafeRows(60, 100, 0));
        Assert.Equal(83, MiniMaxH3ImageTextPrefix.KernelSafeRows(90, 100, 0));     // the call: 17 rows
        Assert.Equal(43, MiniMaxH3ImageTextPrefix.KernelSafeRows(50, 100, 30));    // block [30, 60) from 50: 10 rows -> 17
        Assert.Equal(23, MiniMaxH3ImageTextPrefix.KernelSafeRows(35, 100, 40));    // block [0, 40) from 35: 5 rows -> 17
        // The call needs 17 rows (53), then the block [30, 60) from 53 does (43); the last block [60, 70) of 10 rows is
        // computed whole, as a whole encode's.
        Assert.Equal(43, MiniMaxH3ImageTextPrefix.KernelSafeRows(65, 70, 30));
        Assert.Equal(3, MiniMaxH3ImageTextPrefix.KernelSafeRows(10, 20, 0));
        Assert.Equal(0, MiniMaxH3ImageTextPrefix.KernelSafeRows(10, 16, 0));
    }

    /// <summary>The exact rows stop at the first row whose class differs, or that is unique; the opt-in takes every shared
    /// row and says whether they were exact. The best entry wins and becomes the most recent; a peek changes nothing.</summary>
    [Fact]
    public void FindTakesTheEntryWithTheMostRows()
    {
        int[] ids = Enumerable.Range(0, 60).Select(i => i % 7).ToArray();
        int[] request = ids.Concat(Enumerable.Range(0, 30)).ToArray();
        var pictures = Array.Empty<(int, int, string)>();
        byte[] classes = new byte[60];
        byte[] differ = (byte[])classes.Clone();
        differ[40] = 1;
        using var cache = new MiniMaxH3ImageTextPrefix(2, long.MaxValue);
        cache.Add(Entry(ids[..50], pictures, new byte[50]));
        cache.Add(Entry(ids, pictures, differ));
        var presentation = new TextPresentation(request, 60, pictures);
        Assert.Equal(50, cache.Peek(presentation, classes, 0, approximate: false));
        Assert.Equal((0L, 0L), (cache.Hits, cache.Misses));
        TextPrefixMatch exact = cache.Find(presentation, classes, 0, approximate: false);
        Assert.Equal((50, true), (exact.Rows, exact.Exact));
        TextPrefixMatch approximate = cache.Find(presentation, classes, 0, approximate: true);
        Assert.Equal((60, false), (approximate.Rows, approximate.Exact));
        Assert.Equal(2L, cache.Hits);
        Assert.Equal(0, cache.Find(new TextPresentation(Enumerable.Repeat(9, 90).ToArray(), 60, pictures), classes, 0, true).Rows);
        Assert.Equal(1L, cache.Misses);
    }

    /// <summary>The cache keeps at most its entries and bytes, dropping (and freeing) the least recent; an entry over the byte
    /// bound alone is not kept; Clear empties it.</summary>
    [Fact]
    public void TheCacheIsBoundedByEntriesAndBytes()
    {
        var pictures = Array.Empty<(int, int, string)>();
        TextPrefixEntry Sized(int rows) => Entry(Enumerable.Repeat(1, rows).ToArray(), pictures, new byte[rows]);
        long perRow;
        using (TextPrefixEntry probe = Sized(10)) perRow = probe.Bytes / 10;
        using var cache = new MiniMaxH3ImageTextPrefix(2, perRow * 25);
        TextPrefixEntry a = Sized(10), b = Sized(10), c = Sized(10);
        cache.Add(a);
        cache.Add(b);
        cache.Add(c);                                 // three entries: the oldest goes
        Assert.Equal(2, cache.Count);
        Assert.True(a.KeyValues.IsDisposed);
        Assert.False(b.KeyValues.IsDisposed);
        cache.Add(Sized(20));                         // 20 + 10 rows pass 25: only the newest stays
        Assert.Equal(1, cache.Count);
        Assert.False(cache.Fits(perRow * 26));
        cache.Add(Sized(30));                         // over the bound alone: not kept
        Assert.Equal(1, cache.Count);
        cache.Clear();
        Assert.Equal((0, 0L), (cache.Count, cache.Bytes));
    }

    // ---- the trunk

    [GgmlFact(BackendType.GgmlCpu)]
    public void KeptRowsStandInForAFreshEncodeOnGgmlCpu() => KeptRowsStandInForAFreshEncode(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void KeptRowsStandInForAFreshEncodeOnGgmlMetal() => KeptRowsStandInForAFreshEncode(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void KeptRowsStandInForAFreshEncodeOnGgmlCuda() => KeptRowsStandInForAFreshEncode(BackendType.GgmlCuda);

    private void KeptRowsStandInForAFreshEncode(BackendType backend)
    {
        GgmlBasicOps.EnsureBackendAvailable(TestGates.GgmlBackendTypeOf(backend));
        bool exactBackend = MiniMaxH3ImageTextPrefix.ExactOn(backend);
        foreach (int weights in new[] { MiniMaxH3ImageFixture.F32, MiniMaxH3ImageFixture.Q4_K })
        {
            string dir = Path.Combine(Path.GetTempPath(), "ts-h3prefix-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(dir);
            try
            {
                using var te = new MiniMaxH3TextEncoder(TinyEncoder(dir, weights), dir, backend, null);
                var rng = new Random(11);
                MiniMaxH3VisionOutput first = Vision(rng, 4, 6), second = Vision(rng, 5, 5), other = Vision(rng, 5, 5);
                // Picture 1 (24 pads) and picture 2 (25), then the prompt: 59 picture rows.
                (int[] Ids, MiniMaxH3PromptImage[] Images, int PrefixRows) Edit(MiniMaxH3VisionOutput two, int promptRows, int seed)
                {
                    var ids = new List<int> { 1, 2, 3, Start };
                    int s1 = ids.Count;
                    ids.AddRange(Enumerable.Repeat(Pad, first.TokenCount));
                    ids.AddRange(new[] { End, 1, 2, 7, Start });
                    int s2 = ids.Count;
                    ids.AddRange(Enumerable.Repeat(Pad, two.TokenCount));
                    ids.Add(End);
                    int prefix = ids.Count;
                    var r = new Random(seed);
                    for (int i = 0; i < promptRows; i++) ids.Add(8 + r.Next(Vocab - 8));
                    return (ids.ToArray(), new[]
                    {
                        new MiniMaxH3PromptImage { TokenIndex = s1, Vision = first },
                        new MiniMaxH3PromptImage { TokenIndex = s2, Vision = two },
                    }, prefix);
                }
                var a = Edit(second, 23, 1);
                Assert.Equal(59, a.PrefixRows);
                (int, int, string)[] Pictures(MiniMaxH3PromptImage[] images, string secondKey) =>
                    new[] { (images[0].TokenIndex, first.TokenCount, "p1"), (images[1].TokenIndex, second.TokenCount, secondKey) };

                foreach (int chunkA in new[] { 0, 32 })
                {
                    // Keeping the picture rows leaves the encode's bytes as they were.
                    float[] whole = te.Encode(a.Ids, a.Images, queryChunk: chunkA);
                    using var cache = new MiniMaxH3ImageTextPrefix(4, long.MaxValue);
                    var kept = new MiniMaxH3TextKeyValues(Layers, a.PrefixRows, KvHeads * HeadDim);
                    float[] captured = te.EncodeRows(a.Ids, a.Images, chunkA, null, 0, kept, a.PrefixRows);
                    Assert.True(whole.SequenceEqual(captured), $"{backend} {Name(weights)} chunk {chunkA}: keeping the keys and values changed the encode");
                    cache.Add(new TextPrefixEntry(a.Ids[..a.PrefixRows], Pictures(a.Images, "p2"),
                        MiniMaxH3ImageTextPrefix.Classes(backend, a.Ids.Length, chunkA, a.PrefixRows), kept, whole[..(a.PrefixRows * Hidden)], Hidden));

                    // Other prompts (other lengths, so other key spans in the last block) over the same pictures, and a
                    // changed second picture.
                    foreach (var (name, b, key) in new[]
                    {
                        ("longer", Edit(second, 29, 2), "p2"), ("shorter", Edit(second, 19, 3), "p2"),
                        ("same class", Edit(second, 27, 4), "p2"), ("picture 2 changed", Edit(other, 23, 5), "p2'"),
                    })
                    {
                        int chunkB = chunkA;
                        var presentation = new TextPresentation(b.Ids, b.PrefixRows, Pictures(b.Images, key));
                        byte[] classes = MiniMaxH3ImageTextPrefix.Classes(backend, b.Ids.Length, chunkB, b.PrefixRows);
                        float[] fresh = te.Encode(b.Ids, b.Images, queryChunk: chunkB);
                        TextPrefixMatch exact = cache.Find(presentation, classes, chunkB, approximate: false);
                        if (exact.Rows > 0)
                        {
                            float[] reused = Continue(te, b.Ids, b.Images, chunkB, exact);
                            Assert.True(exact.Exact);
                            Assert.True(reused.SequenceEqual(fresh),
                                $"{backend} {Name(weights)} chunk {chunkA} {name}: {exact.Rows} exact rows reused, {Compare(reused, fresh)}");
                        }
                        TextPrefixMatch all = cache.Find(presentation, classes, chunkB, approximate: true);
                        float[] approximate = Continue(te, b.Ids, b.Images, chunkB, all);
                        string diff = Compare(approximate, fresh);
                        output.WriteLine($"{backend} {Name(weights)} chunk {chunkA} {name}: {b.Ids.Length} rows, {exact.Rows} exact, " +
                                         $"{all.Rows} shared ({(all.Exact ? "exact" : "approximate")}): {diff}");
                        if (all.Exact) Assert.True(approximate.SequenceEqual(fresh), $"{backend} {name}: {diff}");
                        double rel = RelL2(approximate, fresh);
                        Assert.True(rel < 2e-2, $"{backend} {Name(weights)} chunk {chunkA} {name}: the opt-in reuse is {diff}");
                        if (key == "p2") Assert.Equal(b.PrefixRows, all.Rows);
                        else Assert.Equal(b.Images[1].TokenIndex, all.Rows);
                    }
                    // On ggml_metal the rule reuses rows somewhere in these cases (else this would test nothing there).
                    if (exactBackend) Assert.True(cache.Hits > 0);
                }
            }
            finally
            {
                try { Directory.Delete(dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            }
        }
    }

    /// <summary>The kept rows a match stands for, then the rest computed against their keys and values.</summary>
    private static float[] Continue(MiniMaxH3TextEncoder te, int[] ids, MiniMaxH3PromptImage[] images, int chunk, TextPrefixMatch match)
    {
        float[] rows = te.EncodeRows(ids, images, chunk, match.Entry.KeyValues, match.Rows, null, 0);
        return match.Entry.Hidden[..(match.Rows * Hidden)].Concat(rows).ToArray();
    }

    private static string Name(int weights) => MiniMaxH3ImageFixture.Name(weights);

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < b.Length; i++)
        {
            double d = (double)a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private static string Compare(float[] a, float[] b)
    {
        int differ = 0;
        double max = 0;
        for (int i = 0; i < b.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i])) continue;
            differ++;
            max = Math.Max(max, Math.Abs((double)a[i] - b[i]));
        }
        return differ == 0 ? "identical" : $"{differ} of {b.Length} values differ, max |diff| {max:E2}, rel L2 {RelL2(a, b):E2}";
    }

    /// <summary>A vision output of a <paramref name="rows"/> x <paramref name="columns"/> merged grid: its rows and three
    /// DeepStack taps, of order one.</summary>
    private static MiniMaxH3VisionOutput Vision(Random rng, int rows, int columns)
    {
        int tokens = rows * columns;
        float[] Values() => Enumerable.Range(0, tokens * Hidden).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        return new MiniMaxH3VisionOutput
        {
            Merged = Values(),
            DeepStack = new[] { Values(), Values(), Values() },
            TokenCount = tokens,
            GridHeight = rows * MiniMaxH3VisionEncoder.SpatialMerge,
            GridWidth = columns * MiniMaxH3VisionEncoder.SpatialMerge,
        };
    }

    /// <summary>A two-layer Qwen3-VL text encoder (hidden 256, 4 heads and 2 kv heads of 64, FFN 512) with
    /// <paramref name="weights"/> projections, and its tokenizer files.</summary>
    private static string TinyEncoder(string dir, int weights)
    {
        var rng = new Random(77);
        var tensors = new List<MiniMaxH3ImageFixture.T>();
        void Add(string name, int type, float scale, float offset, params long[] shape) =>
            tensors.Add(new MiniMaxH3ImageFixture.T(name, shape, type,
                Enumerable.Range(0, checked((int)shape.Aggregate(1L, (x, y) => x * y)))
                    .Select(_ => offset + scale * (float)(rng.NextDouble() * 2 - 1)).ToArray()));
        Add("model.embed_tokens.weight", MiniMaxH3ImageFixture.F32, 1f, 0f, Hidden, Vocab);
        for (int l = 0; l < Layers; l++)
        {
            string p = $"model.layers.{l}.";
            Add(p + "input_layernorm.weight", MiniMaxH3ImageFixture.F32, 0.2f, 1f, Hidden);
            Add(p + "post_attention_layernorm.weight", MiniMaxH3ImageFixture.F32, 0.2f, 1f, Hidden);
            Add(p + "self_attn.q_norm.weight", MiniMaxH3ImageFixture.F32, 0.2f, 1f, HeadDim);
            Add(p + "self_attn.k_norm.weight", MiniMaxH3ImageFixture.F32, 0.2f, 1f, HeadDim);
            Add(p + "self_attn.q_proj.weight", weights, 0.12f, 0f, Hidden, Heads * HeadDim);
            Add(p + "self_attn.q_proj.bias", MiniMaxH3ImageFixture.F32, 0.05f, 0f, Heads * HeadDim);
            Add(p + "self_attn.k_proj.weight", weights, 0.12f, 0f, Hidden, KvHeads * HeadDim);
            Add(p + "self_attn.k_proj.bias", MiniMaxH3ImageFixture.F32, 0.05f, 0f, KvHeads * HeadDim);
            Add(p + "self_attn.v_proj.weight", weights, 0.12f, 0f, Hidden, KvHeads * HeadDim);
            Add(p + "self_attn.v_proj.bias", MiniMaxH3ImageFixture.F32, 0.05f, 0f, KvHeads * HeadDim);
            Add(p + "self_attn.o_proj.weight", weights, 0.1f, 0f, Heads * HeadDim, Hidden);
            Add(p + "mlp.gate_proj.weight", weights, 0.1f, 0f, Hidden, Ffn);
            Add(p + "mlp.up_proj.weight", weights, 0.1f, 0f, Hidden, Ffn);
            Add(p + "mlp.down_proj.weight", weights, 0.07f, 0f, Ffn, Hidden);
        }
        string path = Path.Combine(dir, "te-tiny.gguf");
        MiniMaxH3ImageFixture.Write(path, tensors);
        File.WriteAllText(Path.Combine(dir, "vocab.json"), "{" + string.Join(",", Enumerable.Range(0, Vocab).Select(i => $"\"t{i}\":{i}")) + "}");
        File.WriteAllText(Path.Combine(dir, "merges.txt"), "#version: 0.2\n");
        return path;
    }
}
