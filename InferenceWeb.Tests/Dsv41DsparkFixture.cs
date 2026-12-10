// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A tiny DeepSeek V4.1 DSpark block drafter (`deepseek41-dspark`) for Dsv41PrefillSplitFixture's target, written in
// process so the drafter goldens need no Python (the removed eng/tests/dsv41-dspark-inference.py wrote the same layout
// for the Python fixture's target). Three V4.1-geometry stages (`mtp.{s}.*`: hyper-connections, the 512-wide K=V attention
// with sinks and the grouped output LoRA, a 3-expert MoE with a shared expert) read the target's attention inputs of
// layers 1, 3 and 4 through `main_proj`; the last stage carries the Markov head and the confidence head; block size 5.
// Values are seeded noise that depends only on each tensor's name; every tensor is F32, as the Python writer's are.
using System;
using System.Collections.Generic;
using System.IO;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

internal static class Dsv41DsparkFixture
{
    public const int BlockSize = 5;
    public const int Stages = 3;
    public const int Experts = 3;
    public const int ExpertsUsed = 2;
    public const int MarkovRank = 32;
    public const int NoiseToken = 250;
    public static readonly int[] TargetLayers = { 1, 3, 4 };

    /// <summary>Writes the drafter into <paramref name="dir"/>; returns its path. <paramref name="architecture"/> names another
    /// layout over the same tensors (a target's refusal of a layout it does not serve).</summary>
    public static string Write(string dir, string architecture = "deepseek41-dspark")
    {
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, architecture + "-synthetic.gguf");
        SyntheticGguf.Write(path, Metadata(architecture), Tensors());
        return path;
    }

    private static List<Kv> Metadata(string architecture) => new()
    {
        new Str { Key = "general.architecture", V = architecture },
        new Str { Key = "general.name", V = "Synthetic DeepSeek V4.1 DSpark fixture" },
        new Str { Key = "dspark.target_architecture", V = "deepseek41" },
        new U32 { Key = "dspark.block_size", V = BlockSize },
        new U32 { Key = "dspark.markov_rank", V = MarkovRank },
        new U32 { Key = "dspark.noise_token_id", V = NoiseToken },
        new U32 { Key = "dspark.stage_count", V = Stages },
        new U32 { Key = "dspark.expert_count", V = Experts },
        new U32 { Key = "dspark.expert_used_count", V = ExpertsUsed },
        new I32Arr { Key = "dspark.target_layer_ids", V = TargetLayers },
    };

    private static List<Tensor> Tensors()
    {
        const int hidden = Dsv41PrefillSplitFixture.Hidden, head = Dsv41PrefillSplitFixture.HeadDim;
        const int heads = Dsv41PrefillSplitFixture.Heads, hc = Dsv41PrefillSplitFixture.Hc;
        const int qRank = Dsv41PrefillSplitFixture.QLoraRank, oRank = Dsv41PrefillSplitFixture.OLoraRank;
        const int groups = Dsv41PrefillSplitFixture.OGroups, ff = Dsv41PrefillSplitFixture.ExpertFf;
        const int vocab = Dsv41PrefillSplitFixture.Vocab;
        int mix = (2 + hc) * hc;
        Tensor Normal(string name, float std, params int[] dims) => Gen(name, std * 1.7320508f, dims);
        Tensor Proj(string name, params int[] dims) => Normal(name, 1f / MathF.Sqrt(dims[0]), dims);
        Tensor Norm(string name, params int[] dims) => GenAround(name, 1f, 0.02f * 1.7320508f, dims);

        var t = new List<Tensor>();
        for (int s = 0; s < Stages; s++)
        {
            string p = $"mtp.{s}.";
            t.Add(Norm(p + "attn_norm.weight", hidden));
            t.Add(Norm(p + "attn_q_a_norm.weight", qRank));
            t.Add(Norm(p + "attn_kv_a_norm.weight", head));
            t.Add(Normal(p + "attn_sinks.weight", 0.2f, heads));
            t.Add(Proj(p + "attn_q_a.weight", hidden, qRank));
            t.Add(Proj(p + "attn_q_b.weight", qRank, head * heads));
            t.Add(Proj(p + "attn_kv.weight", hidden, head));
            // The Python writer stores the grouped LoRA as [heads*head/groups, groups*rank], the target's 3-D tensor's bytes.
            t.Add(Proj(p + "attn_output_a.weight", head * heads / groups, groups * oRank));
            t.Add(Proj(p + "attn_output_b.weight", oRank * groups, hidden));
            foreach (string part in new[] { "attn", "ffn" })
            {
                t.Add(Proj(p + $"hc_{part}_fn.weight", hc * hidden, mix));
                t.Add(new Tensor { Name = p + $"hc_{part}_scale.weight", Dims = new ulong[] { 3 }, Data = new[] { 0.2f, 0.3f, 0.4f } });
                t.Add(Normal(p + $"hc_{part}_base.weight", 0.2f, mix));
            }
            t.Add(Norm(p + "ffn_norm.weight", hidden));
            t.Add(Proj(p + "ffn_gate_inp.weight", hidden, Experts));
            t.Add(Normal(p + "exp_probs_b.bias", 0.1f, Experts));
            t.Add(Proj(p + "ffn_gate_exps.weight", hidden, ff, Experts));
            t.Add(Proj(p + "ffn_up_exps.weight", hidden, ff, Experts));
            t.Add(Proj(p + "ffn_down_exps.weight", ff, hidden, Experts));
            t.Add(Proj(p + "ffn_gate_shexp.weight", hidden, ff));
            t.Add(Proj(p + "ffn_up_shexp.weight", hidden, ff));
            t.Add(Proj(p + "ffn_down_shexp.weight", ff, hidden));
        }
        t.Add(new Tensor { Name = "mtp.0.main_norm.weight", Dims = new ulong[] { hidden }, Data = Ones(hidden) });
        t.Add(Proj("mtp.0.main_proj.weight", hidden * TargetLayers.Length, hidden));
        t.Add(new Tensor { Name = $"mtp.{Stages - 1}.norm.weight", Dims = new ulong[] { hidden }, Data = Ones(hidden) });
        t.Add(Normal($"mtp.{Stages - 1}.markov_head.markov_w1.weight", 0.05f, MarkovRank, vocab));
        t.Add(Normal($"mtp.{Stages - 1}.markov_head.markov_w2.weight", 0.05f, MarkovRank, vocab));
        t.Add(Normal($"mtp.{Stages - 1}.confidence_head.proj.weight", 0.03f, hidden + MarkovRank, 1));
        return t;
    }

    private static float[] Ones(int n)
    {
        var values = new float[n];
        Array.Fill(values, 1f);
        return values;
    }
}
