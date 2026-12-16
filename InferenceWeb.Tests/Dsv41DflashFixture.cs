// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A tiny DeepSeek V4.1 DSpark drafter in llama.cpp's `dflash` export layout (the layout of Unsloth's
// dspark-DeepSeek-V4.1-Flash-1017 drafters, the migration's real-weight V4.1 drafter) for Dsv41PrefillSplitFixture's target
// written with `dsparkTarget` (its `deepseek41.dspark.*` record: the noise token and the Markov rank a dflash export reads from
// the target where the target has it; Write's `ownNoiseToken` records the drafter's own, for targets with none). `dflash.*` geometry keys, `blk.{s}.*` stage tensors, the heads under llama.cpp's DFlash names (`fc` =
// main_proj, `enc.output_norm` = main_norm, `output_norm` = the drafter's norm, `markov_w1/w2`, `conf_proj`). Two V4.1 stages
// whose MoE has 3 routed experts top-2 (the trunk has 4: a drafter's own expert counts) in MXFP4 (as the 1017 drafter's), Q8_0
// projections, BF16 Markov tables, F32 elsewhere; block size 4, Markov rank 16. One target layer, 4: after the target's YOCO
// replay layer (3), so the legacy keeps YOCO on with this drafter, as with the 1017's (targets 37-39 after replay layer 20).
// Values are seeded noise that depends only on each tensor's name; Write is deterministic.
using System;
using System.Collections.Generic;
using System.IO;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

internal static class Dsv41DflashFixture
{
    public const int BlockSize = 4;
    public const int Stages = 2;
    public const int Experts = 3;
    public const int ExpertsUsed = 2;
    public const int MarkovRank = 16;
    public const int NoiseToken = 251;
    public static readonly int[] TargetLayers = { 4 };

    /// <summary>The target's record of this drafter (<c>deepseek41.dspark.*</c>).</summary>
    public static List<Kv> TargetMetadata() => new()
    {
        new U32 { Key = "deepseek41.dspark.block_size", V = BlockSize },
        new U32 { Key = "deepseek41.dspark.noise_token_id", V = NoiseToken },
        new I32Arr { Key = "deepseek41.dspark.target_layers", V = TargetLayers },
        new U32 { Key = "deepseek41.dspark.markov_rank", V = MarkovRank },
        new U32 { Key = "deepseek41.dspark.expert_count", V = Experts },
        new U32 { Key = "deepseek41.dspark.expert_used_count", V = ExpertsUsed },
    };

    /// <summary>Writes the drafter into <paramref name="dir"/>; returns its path. <paramref name="quantized"/> false writes every
    /// tensor F32 (its experts' F32 values seeded alike), for the F32 target. <paramref name="ownNoiseToken"/> records the
    /// drafter's own noise token (<c>tokenizer.ggml.mask_token_id</c>, as Unsloth's dflash exports do, so it loads beside a
    /// target with no <c>deepseek41.dspark.*</c> record); <paramref name="markovRank"/> sizes its Markov tables (and so the
    /// rank llama.cpp reads from <c>markov_w1</c>). The defaults write the frozen fixture, byte for byte.</summary>
    public static string Write(string dir, bool quantized = true, int? ownNoiseToken = null, int markovRank = MarkovRank,
        Fp8 fp8 = Fp8.None)
    {
        Directory.CreateDirectory(dir);
        string name = "deepseek41-dflash-synthetic" + (quantized ? "" : "-f32") + (ownNoiseToken is { } n ? $"-noise{n}" : "")
            + (markovRank == MarkovRank ? "" : $"-r{markovRank}") + (fp8 == Fp8.None ? "" : fp8 == Fp8.Codes ? "-fp8" : "-fp8-f16") + ".gguf";
        string path = Path.Combine(dir, name);
        List<Kv> metadata = Metadata();
        if (ownNoiseToken is { } noise) metadata.Add(new U32 { Key = "tokenizer.ggml.mask_token_id", V = (uint)noise });
        SyntheticGguf.Write(path, metadata, Tensors(quantized, markovRank, fp8));
        return path;
    }

    /// <summary>The projections' format beside Q8_0: <see cref="Codes"/> as magnitudedev's 1017 DSpark export stores them
    /// (F8_E4M3 codes <c>X.weight</c> beside an I8 grid <c>X.scale</c> of UE8M0 exponents, one per 32 x 32 tile; scale
    /// 2^ceil(log2(amax / 448)), codes rounded to nearest), <see cref="AsF16"/> the same products written as F16 (each one an
    /// F16 value): the two drafters hold the same weights.</summary>
    public enum Fp8 { None, Codes, AsF16 }

    private const int Fp8Tile = 32;

    /// <summary><paramref name="x"/>'s values as E4M3 codes under per-tile UE8M0 scales: the codes, the grid's bytes [ne0 / 32,
    /// ne1 / 32], and each value's product (code x scale).</summary>
    private static (byte[] Codes, byte[] Grid, float[] Products) QuantizeFp8(Tensor x)
    {
        int ne0 = (int)x.Dims[0], ne1 = (int)x.Dims[1], g0 = ne0 / Fp8Tile, g1 = ne1 / Fp8Tile;
        if (ne0 % Fp8Tile != 0 || ne1 % Fp8Tile != 0 || x.Dims.Length != 2)
            throw new ArgumentException($"FP8 tiles need two extents that are multiples of {Fp8Tile}: '{x.Name}'.");
        var e4m3 = new float[127];   // the positive codes 0x00..0x7E
        for (int b = 0; b < 127; b++)
        {
            int exp = b >> 3, man = b & 7;
            e4m3[b] = exp == 0 ? MathF.ScaleB(man / 8f, -6) : MathF.ScaleB(1f + man / 8f, exp - 7);
        }
        var codes = new byte[ne0 * ne1];
        var grid = new byte[g0 * g1];
        var products = new float[ne0 * ne1];
        for (int t1 = 0; t1 < g1; t1++)
            for (int t0 = 0; t0 < g0; t0++)
            {
                float amax = 0;
                for (int r = 0; r < Fp8Tile; r++)
                    for (int c = 0; c < Fp8Tile; c++)
                        amax = Math.Max(amax, Math.Abs(x.Data[(t1 * Fp8Tile + r) * ne0 + t0 * Fp8Tile + c]));
                int exponent = amax > 0 ? (int)MathF.Ceiling(MathF.Log2(amax / 448f)) : 0;
                float scale = MathF.ScaleB(1f, exponent);
                grid[t1 * g0 + t0] = (byte)(exponent + 127);
                for (int r = 0; r < Fp8Tile; r++)
                    for (int c = 0; c < Fp8Tile; c++)
                    {
                        int i = (t1 * Fp8Tile + r) * ne0 + t0 * Fp8Tile + c;
                        float v = x.Data[i] / scale, a = Math.Abs(v);
                        int best = 0;
                        for (int b = 1; b < 127; b++)
                            if (Math.Abs(e4m3[b] - a) < Math.Abs(e4m3[best] - a)) best = b;
                        codes[i] = (byte)(best | (v < 0 ? 0x80 : 0));
                        products[i] = (v < 0 ? -e4m3[best] : e4m3[best]) * scale;
                    }
            }
        return (codes, grid, products);
    }

    private static List<Kv> Metadata()
    {
        const string a = "dflash.";
        return new List<Kv>
        {
            new Str { Key = "general.architecture", V = "dflash" },
            new Str { Key = "general.name", V = "Synthetic DeepSeek V4.1 DSpark dflash export" },
            new U32 { Key = a + "block_count", V = Stages },
            new U32 { Key = a + "embedding_length", V = Dsv41PrefillSplitFixture.Hidden },
            new U32 { Key = a + "feed_forward_length", V = Dsv41PrefillSplitFixture.ExpertFf },
            new U32 { Key = a + "attention.head_count", V = Dsv41PrefillSplitFixture.Heads },
            new U32 { Key = a + "attention.head_count_kv", V = 1 },
            new U32 { Key = a + "attention.key_length", V = Dsv41PrefillSplitFixture.HeadDim },
            new U32 { Key = a + "attention.value_length", V = Dsv41PrefillSplitFixture.HeadDim },
            new U32 { Key = a + "attention.sliding_window", V = Dsv41PrefillSplitFixture.SlidingWindow },
            new U32 { Key = a + "expert_count", V = Experts },
            new U32 { Key = a + "expert_used_count", V = ExpertsUsed },
            new U32 { Key = a + "expert_feed_forward_length", V = Dsv41PrefillSplitFixture.ExpertFf },
            new U32 { Key = a + "attention.q_lora_rank", V = Dsv41PrefillSplitFixture.QLoraRank },
            new U32 { Key = a + "attention.output_group_count", V = Dsv41PrefillSplitFixture.OGroups },
            new U32 { Key = a + "attention.output_lora_rank", V = Dsv41PrefillSplitFixture.OLoraRank },
            new U32 { Key = a + "rope.dimension_count", V = Dsv41PrefillSplitFixture.RopeDims },
            new F32 { Key = a + "rope.freq_base", V = 10000f },
            new F32 { Key = a + "attention.layer_norm_rms_epsilon", V = 1e-6f },
            new I32Arr { Key = a + "attention.compress_ratios", V = new int[Stages] },
            new U32 { Key = a + "expert_shared_count", V = 1 },
            new F32 { Key = a + "expert_weights_scale", V = 1.5f },
            new Bool { Key = a + "expert_weights_norm", V = true },
            new U32 { Key = a + "expert_gating_func", V = 4 },
            new F32Arr { Key = a + "swiglu_clamp_exp", V = new[] { 10f, 10f } },
            new F32Arr { Key = a + "swiglu_clamp_shexp", V = new[] { 10f, 10f } },
            new U32 { Key = a + "hyper_connection.count", V = Dsv41PrefillSplitFixture.Hc },
            new U32 { Key = a + "hyper_connection.sinkhorn_iterations", V = 20 },
            new F32 { Key = a + "hyper_connection.epsilon", V = 1e-6f },
            new Bool { Key = a + "hyper_connection.single_pass", V = true },
            new U32 { Key = a + "block_size", V = BlockSize },
            new I32Arr { Key = a + "target_layers", V = TargetLayers },
            new Bool { Key = a + "sample_from_anchor", V = true },
            new Bool { Key = a + "has_confidence_head", V = true },
        };
    }

    private static List<Tensor> Tensors(bool quantized, int markovRank, Fp8 fp8 = Fp8.None)
    {
        const int hidden = Dsv41PrefillSplitFixture.Hidden, head = Dsv41PrefillSplitFixture.HeadDim;
        const int heads = Dsv41PrefillSplitFixture.Heads, hc = Dsv41PrefillSplitFixture.Hc;
        const int qRank = Dsv41PrefillSplitFixture.QLoraRank, oRank = Dsv41PrefillSplitFixture.OLoraRank;
        const int groups = Dsv41PrefillSplitFixture.OGroups, ff = Dsv41PrefillSplitFixture.ExpertFf;
        const int vocab = Dsv41PrefillSplitFixture.Vocab;
        int mix = (2 + hc) * hc;
        Tensor Normal(string name, float std, params int[] dims) => Gen(name, std * 1.7320508f, dims);
        Tensor Float(string name, params int[] dims) => Normal(name, 1f / MathF.Sqrt(dims[0]), dims);
        var grids = new List<Tensor>();
        Tensor Proj(string name, params int[] dims)
        {
            Tensor t = Float(name, dims);
            t.Type = quantized ? GgmlType.Q8_0 : GgmlType.F32;
            if (fp8 == Fp8.None) return t;
            var (codes, grid, products) = QuantizeFp8(t);
            if (fp8 == Fp8.AsF16)
                return new Tensor { Name = name, Dims = t.Dims, Data = products, Type = GgmlType.F16 };
            grids.Add(new Tensor { Name = name[..^".weight".Length] + ".scale", Type = GgmlType.I8, RawBlocks = grid,
                Dims = new[] { t.Dims[0] / Fp8Tile, t.Dims[1] / Fp8Tile } });
            return new Tensor { Name = name, Dims = t.Dims, Type = GgmlType.F8_E4M3, RawBlocks = codes };
        }
        Tensor Norm(string name, params int[] dims) => GenAround(name, 1f, 0.02f * 1.7320508f, dims);
        Tensor Brain(string name, float std, params int[] dims)
        {
            Tensor t = Normal(name, std, dims);
            t.Type = quantized ? GgmlType.BF16 : GgmlType.F32;
            return t;
        }
        Tensor Expert(string name, params int[] dims)
            => quantized ? Blocks(name, GgmlType.MXFP4, 1f / MathF.Sqrt(dims[0]), dims) : Float(name, dims);

        var t = new List<Tensor>();
        for (int s = 0; s < Stages; s++)
        {
            string p = $"blk.{s}.";
            t.Add(Norm(p + "attn_norm.weight", hidden));
            t.Add(Norm(p + "attn_q_a_norm.weight", qRank));
            t.Add(Norm(p + "attn_kv_a_norm.weight", head));
            t.Add(Normal(p + "attn_sinks.weight", 0.2f, heads));
            t.Add(Proj(p + "attn_q_a.weight", hidden, qRank));
            t.Add(Proj(p + "attn_q_b.weight", qRank, head * heads));
            t.Add(Proj(p + "attn_kv.weight", hidden, head));
            t.Add(Proj(p + "attn_output_a.weight", head * heads / groups, groups * oRank));
            t.Add(Proj(p + "attn_output_b.weight", oRank * groups, hidden));
            foreach (string part in new[] { "attn", "ffn" })
            {
                t.Add(Float(p + $"hc_{part}_fn.weight", hc * hidden, mix));
                t.Add(new Tensor { Name = p + $"hc_{part}_scale.weight", Dims = new ulong[] { 3 }, Data = new[] { 0.25f, 0.35f, 0.3f } });
                t.Add(Normal(p + $"hc_{part}_base.weight", 0.2f, mix));
            }
            t.Add(Norm(p + "ffn_norm.weight", hidden));
            t.Add(Float(p + "ffn_gate_inp.weight", hidden, Experts));
            t.Add(Normal(p + "exp_probs_b.bias", 0.1f, Experts));
            t.Add(Expert(p + "ffn_gate_exps.weight", hidden, ff, Experts));
            t.Add(Expert(p + "ffn_up_exps.weight", hidden, ff, Experts));
            t.Add(Expert(p + "ffn_down_exps.weight", ff, hidden, Experts));
            t.Add(Proj(p + "ffn_gate_shexp.weight", hidden, ff));
            t.Add(Proj(p + "ffn_up_shexp.weight", hidden, ff));
            t.Add(Proj(p + "ffn_down_shexp.weight", ff, hidden));
        }
        t.Add(Proj("fc.weight", hidden * TargetLayers.Length, hidden));
        t.Add(Norm("enc.output_norm.weight", hidden));
        t.Add(Norm("output_norm.weight", hidden));
        t.Add(Brain("markov_w1.weight", 0.05f, markovRank, vocab));
        t.Add(Brain("markov_w2.weight", 0.05f, markovRank, vocab));
        t.Add(Normal("conf_proj.weight", 0.03f, hidden + markovRank, 1));
        t.AddRange(grids);
        return t;
    }
}
