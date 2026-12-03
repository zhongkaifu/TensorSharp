// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A tiny DeepSeek V4 DSpark drafter (`deepseek4-dspark`) for Dsv4SyntheticFixture's target, in the spelling of the published
// bleysg/DeepSeek-V4-Flash-DSpark-drafter GGUFs (the real-weight drafter of the migration's VM gates): `deepseek4.dspark.*`
// keys (no expert-used count: the trunk's), `dspark.{s}.*` stage tensors, `dspark.*` heads (main_proj, main_norm, the Markov
// tables in F16, conf_proj, V4's hc_head mixer, norm). Two V4 stages (hyper-connections, the 512-wide K=V attention with sinks
// and the grouped output LoRA, the trunk's 4 routed experts top-2 plus a shared expert) read the target layers 2, 3 and 4's
// OUTPUTS (4 is the last layer: the stream leaving the stack) through main_proj; block size 5, Markov rank 32. Projections and
// experts Q8_0 (the published drafter's experts are Q2_K, the projections Q8_0), every other tensor F32. Values are seeded
// noise that depends only on each tensor's name; Write is deterministic.
using System;
using System.Collections.Generic;
using System.IO;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

internal static class Dsv4DsparkFixture
{
    public const int BlockSize = 5;
    public const int Stages = 2;
    public const int MarkovRank = 32;
    public const int NoiseToken = 250;
    public static readonly int[] TargetLayers = { 2, 3, 4 };

    /// <summary>Writes the drafter into <paramref name="dir"/>; returns its path. <paramref name="quantized"/> false writes its
    /// Q8_0 projections and experts and its F16 tables as F32 (the same values before rounding), for the F32 target.</summary>
    public static string Write(string dir, bool quantized = true)
    {
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, quantized ? "deepseek4-dspark-synthetic.gguf" : "deepseek4-dspark-synthetic-f32.gguf");
        SyntheticGguf.Write(path, Metadata(), Tensors(quantized));
        return path;
    }

    private static List<Kv> Metadata() => new()
    {
        new Str { Key = "general.architecture", V = "deepseek4-dspark" },
        new Str { Key = "general.name", V = "Synthetic DeepSeek V4 DSpark fixture" },
        new U32 { Key = "deepseek4.dspark.layer_count", V = Stages },
        new U32 { Key = "deepseek4.dspark.block_size", V = BlockSize },
        new U32 { Key = "deepseek4.dspark.markov_rank", V = MarkovRank },
        new U32 { Key = "deepseek4.dspark.noise_token_id", V = NoiseToken },
        new U32 { Key = "deepseek4.dspark.expert_count", V = Dsv4SyntheticFixture.Experts },
        new I32Arr { Key = "deepseek4.dspark.target_layers", V = TargetLayers },
    };

    private static List<Tensor> Tensors(bool quantized)
    {
        const int hidden = Dsv4SyntheticFixture.Hidden, head = Dsv4SyntheticFixture.HeadDim, heads = Dsv4SyntheticFixture.Heads;
        const int hc = Dsv4SyntheticFixture.Hc, qRank = Dsv4SyntheticFixture.QLoraRank, oRank = Dsv4SyntheticFixture.OLoraRank;
        const int groups = Dsv4SyntheticFixture.OGroups, ff = Dsv4SyntheticFixture.ExpertFf, vocab = Dsv4SyntheticFixture.Vocab;
        const int experts = Dsv4SyntheticFixture.Experts;
        int mix = (2 + hc) * hc;
        Tensor Normal(string name, float std, params int[] dims) => Gen(name, std * 1.7320508f, dims);
        Tensor Float(string name, params int[] dims) => Normal(name, 1f / MathF.Sqrt(dims[0]), dims);
        Tensor Proj(string name, params int[] dims)
        {
            Tensor t = Float(name, dims);
            t.Type = quantized ? GgmlType.Q8_0 : GgmlType.F32;
            return t;
        }
        Tensor Norm(string name, params int[] dims) => GenAround(name, 1f, 0.02f * 1.7320508f, dims);
        Tensor Half(string name, float std, params int[] dims)
        {
            Tensor t = Normal(name, std, dims);
            t.Type = quantized ? GgmlType.F16 : GgmlType.F32;
            return t;
        }

        var t = new List<Tensor>();
        for (int s = 0; s < Stages; s++)
        {
            string p = $"dspark.{s}.";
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
                t.Add(new Tensor { Name = p + $"hc_{part}_scale.weight", Dims = new ulong[] { 3 }, Data = new[] { 0.2f, 0.3f, 0.4f } });
                t.Add(Normal(p + $"hc_{part}_base.weight", 0.2f, mix));
            }
            t.Add(Norm(p + "ffn_norm.weight", hidden));
            t.Add(Float(p + "ffn_gate_inp.weight", hidden, experts));
            t.Add(Normal(p + "exp_probs_b.bias", 0.1f, experts));
            t.Add(Proj(p + "ffn_gate_exps.weight", hidden, ff, experts));
            t.Add(Proj(p + "ffn_up_exps.weight", hidden, ff, experts));
            t.Add(Proj(p + "ffn_down_exps.weight", ff, hidden, experts));
            t.Add(Proj(p + "ffn_gate_shexp.weight", hidden, ff));
            t.Add(Proj(p + "ffn_up_shexp.weight", hidden, ff));
            t.Add(Proj(p + "ffn_down_shexp.weight", ff, hidden));
        }
        t.Add(Proj("dspark.main_proj.weight", hidden * TargetLayers.Length, hidden));
        t.Add(Norm("dspark.main_norm.weight", hidden));
        t.Add(Norm("dspark.norm.weight", hidden));
        t.Add(Half("dspark.markov_w1.weight", 0.05f, MarkovRank, vocab));
        t.Add(Half("dspark.markov_w2.weight", 0.05f, MarkovRank, vocab));
        t.Add(Normal("dspark.conf_proj.weight", 0.03f, hidden + MarkovRank, 1));
        t.Add(Float("dspark.hc_head_fn.weight", hc * hidden, hc));
        t.Add(Normal("dspark.hc_head_base.weight", 0.2f, hc));
        t.Add(new Tensor { Name = "dspark.hc_head_scale.weight", Dims = new ulong[] { 1 }, Data = new[] { 0.3f } });
        return t;
    }
}
