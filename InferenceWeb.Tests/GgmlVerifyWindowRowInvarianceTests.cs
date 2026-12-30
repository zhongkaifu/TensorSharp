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
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

/// <summary>
/// With ggml_cuda's row-invariant steps on (TS_GGML_ROW_INVARIANT_DECODE=1), a verify window's rows are the decode rows at
/// their positions, bit for bit: each row's logits for every width the shared runtime verifies (2 to 16 rows), every row kept
/// or a prefix kept (the first computation of a row past the kept prefix included), and the state the windows leave (the
/// logits of the plain steps after them). Speculative decoding then answers as plain greedy decoding whatever drafts it was
/// given. The windows run across the 256-key bucket. Before (A40, ggml v1.3.0) the mode held 2- to 4-row windows only: 5- to
/// 8-row windows parted in the attention (all but Qwen4Exp) and wider ones everywhere, and without it the rows parted at
/// every width (up to 0.97 in qwen35moe's logits). The direct CUDA twin is VerifyWindowRowInvarianceTests.
/// </summary>
public sealed class GgmlVerifyWindowRowInvarianceTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ggml-window-rows").FullName;
    private readonly ITestOutputHelper _output;

    public GgmlVerifyWindowRowInvarianceTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private const int PromptLength = 250, Tokens = 40, Follow = 2;

    /// <summary>Windows of a width keeping every row (Keep 0) or their first Keep rows.</summary>
    private static readonly (int Width, int Keep)[] Windows =
        { (2, 0), (3, 0), (4, 0), (5, 0), (8, 0), (9, 0), (16, 0), (4, 3), (8, 5), (16, 11) };

    private string Fixture(string family) => family switch
    {
        // BF16 projections (float products), Gated DeltaNet and gated attention (head dim 256, GQA 4).
        "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true, Width = 1024 }
            .Write(Path.Combine(_dir, "q35.gguf")),
        // The same with 16 value heads over the 2 key heads (a delta net's grouped values, its output over rows of 2,048).
        "qwen35-v16" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true, Width = 1024, SsmVHeads = 16 }
            .Write(Path.Combine(_dir, "q35-v16.gguf")),
        // Routed experts (IQ3_S / IQ4_XS, top-4 of 16), a shared expert, Q8_0 projections and a Q6_K head.
        "qwen35moe" => new Qwen35MoeSyntheticModelBuilder { Layers = 4 }.Write(Path.Combine(_dir, "q35moe.gguf")),
        // Q4_0 / Q8_0 weights, sliding-window and global attention (head dims 256 and 512), shared KV layers.
        "gemma4" => new Gemma4DenseSyntheticModelBuilder().Write(Path.Combine(_dir, "gemma4.gguf")),
        // F32 weights, plain GQA attention (head dim 128).
        "mistral3" => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2, KeyLength = 128 }
            .Write(Path.Combine(_dir, "mistral3.gguf")),
        // Qwen4Exp (Qwen3.8 Flash Next, Qwen4-35B-A3B): hyper-connections, per-layer embeddings, routed experts, Gated
        // DeltaNet, and full attention with or without its selected keys (QSA).
        "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e.gguf"), indexerTopK: 64, qsa: false),
        "qwen4exp-qsa" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-qsa.gguf"), indexerTopK: 64, qsa: true),
        // Mistral 5: residual streams, gated delta products, multi-query attention over an indexer's picks, routed experts without a gate matrix.
        "nemochonk" => new NemoChonkSyntheticModelBuilder().Write(Path.Combine(_dir, "nemochonk.gguf")),
        // The same over block-quantized matrices and experts as wide as TensorSharp's kernels take them (tsg_routed_experts.h, tsg_grouped_products.h).
        "nemochonk-q" => new NemoChonkSyntheticModelBuilder
        {
            Vocab = 128, Hidden = 256, HeadDim = 64, IndexerTopK = 64, ProductHeads = 4, DenseFf = 512, Latent = 512, ExpertFf = 512, WeightType = GgmlType.Q4_K, ExpertType = GgmlType.IQ2_XXS,
        }.Write(Path.Combine(_dir, "nemochonk-q.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("qwen35")]
    [InlineData("qwen35-v16")]
    [InlineData("qwen35moe")]
    [InlineData("gemma4")]
    [InlineData("mistral3")]
    [InlineData("qwen4exp")]
    [InlineData("qwen4exp-qsa")]
    [InlineData("nemochonk")]
    [InlineData("nemochonk-q")]
    public void WindowRowsAreTheDecodeRowsBitForBit(string family)
    {
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        using ModelBase loaded = ModelBase.Create(Fixture(family), BackendType.GgmlCuda);
        var model = Assert.IsAssignableFrom<StandardDecoderModel>(loaded);
        var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
        var batched = Assert.IsAssignableFrom<IBatchedSpeculativeTarget>(model);
        int vocab = model.Config.VocabSize;
        int[] text = Enumerable.Range(0, PromptLength + Tokens + Follow).Select(i => 3 + (i * 37 + i / 7) % (vocab - 6)).ToArray();

        // Plain decoding: the prompt, then a token a step.
        var recomputed = new List<string>();
        Dictionary<int, float[]> plainRows = null;
        (Dictionary<int, float[]> plain, List<float[]> plainAfter) = Run("plain", 1, 0);
        plainRows = plain;
        var failures = new List<string>();
        foreach ((int width, int keep) in Windows)
        {
            (Dictionary<int, float[]> rows, List<float[]> after) = Run($"w{width}k{keep}", width, keep);
            int differ = rows.Count(r => !r.Value.AsSpan().SequenceEqual(plain[r.Key]));
            int afterDiffer = after.Where((a, i) => !a.AsSpan().SequenceEqual(plainAfter[i])).Count();
            int first = rows.Where(r => !r.Value.AsSpan().SequenceEqual(plain[r.Key])).Select(r => r.Key).DefaultIfEmpty(-1).Min();
            double worst = rows.Max(r => MaxAbs(r.Value, plain[r.Key]));
            string line = $"{family} {width}-row windows{(keep > 0 ? $" keeping {keep}" : "")}: {rows.Count - differ} of {rows.Count} rows " +
                $"the decode rows' bits{(first >= 0 ? $" (first apart at position {first}, largest {worst:E2})" : "")}; " +
                $"{Follow - afterDiffer} of {Follow} steps after them the same";
            _output.WriteLine(line);
            if (differ > 0 || afterDiffer > 0) failures.Add(line);
        }
        foreach (string line in recomputed) _output.WriteLine(line);
        failures.AddRange(recomputed);
        Assert.True(failures.Count == 0, string.Join("\n", failures));

        // Every row a window computed (a row past a kept prefix is computed again by the next window: both are compared) and
        // the plain steps after the last window.
        (Dictionary<int, float[]> Rows, List<float[]> After) Run(string id, int width, int keep)
        {
            unified.EnsureSequenceSlot(id, PromptLength + Tokens + 32);
            var last = new float[1][];
            Assert.True(unified.TryForwardUnified(new[] { id }, new[] { text[..PromptLength] }, new[] { 0 }, last));
            var rows = new Dictionary<int, float[]>();
            int pos = PromptLength;
            using (batched.BeginBatchedSpeculation())
            {
                while (pos < PromptLength + Tokens)
                {
                    int n = Math.Min(width, PromptLength + Tokens - pos);
                    if (n == 1)
                    {
                        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { new[] { text[pos] } }, new[] { pos }, last));
                        rows[pos++] = (float[])last[0].Clone();
                        continue;
                    }
                    var all = new float[n * vocab];
                    Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { id }, new[] { pos }, n, text[pos..(pos + n)], all, null),
                        $"{id}: verify at {pos}");
                    for (int r = 0; r < n; r++)
                    {
                        float[] row = all.AsSpan(r * vocab, vocab).ToArray();
                        // A row past a kept prefix is computed again by the next window: the first computation is held to the
                        // decode row too (it was the row the speculator read).
                        if (rows.TryGetValue(pos + r, out float[] earlier) && !earlier.AsSpan().SequenceEqual(row))
                            recomputed.Add($"{id}: position {pos + r} computed again rounds apart (first {(plainRows != null && earlier.AsSpan().SequenceEqual(plainRows[pos + r]) ? "=" : "!=")} decode, " +
                                $"again {(plainRows != null && row.AsSpan().SequenceEqual(plainRows[pos + r]) ? "=" : "!=")} decode)");
                        rows[pos + r] = row;
                    }
                    int kept = keep > 0 && n > keep ? keep : n;
                    batched.CommitBatchedSpecVerify(new[] { id }, new[] { pos }, new[] { kept });
                    pos += kept;
                }
            }
            var after = new List<float[]>();
            for (int i = 0; i < Follow; i++, pos++)
            {
                Assert.True(unified.TryForwardUnified(new[] { id }, new[] { new[] { text[pos] } }, new[] { pos }, last));
                after.Add((float[])last[0].Clone());
            }
            model.OnSequenceReleased(id);
            return (rows, after);
        }
    }

    private static double MaxAbs(float[] a, float[] b)
    {
        double worst = 0;
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        return worst;
    }
}

/// <summary>ggml_cuda's row-invariant steps (<see cref="TensorSharp.GGML.GgmlBasicOps.SetRowInvariantDecode"/>,
/// TS_GGML_ROW_INVARIANT_DECODE=1) on (or off) for a test, as they were before when disposed.</summary>
internal static class RowInvariantGgmlCuda
{
    public static IDisposable On() => Set(true);

    /// <summary>Off: a test of the default arithmetic in a suite run with the switch on (the row-invariant steps keep a
    /// decode row off kernels and fusions its verify window does not take).</summary>
    public static IDisposable Off() => Set(false);

    private static IDisposable Set(bool on)
    {
        bool before = TensorSharp.GGML.GgmlBasicOps.GetRowInvariantDecode();
        TensorSharp.GGML.GgmlBasicOps.SetRowInvariantDecode(on);
        return new Restore(() => TensorSharp.GGML.GgmlBasicOps.SetRowInvariantDecode(before));
    }

    private sealed class Restore(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }
}
