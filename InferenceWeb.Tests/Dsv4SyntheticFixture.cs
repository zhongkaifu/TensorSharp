// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A tiny DeepSeek V4 (`deepseek4`) checkpoint, the V4 counterpart of Dsv41PrefillSplitFixture: the released
// Flash attention head (one 512-wide shared K=V head with sinks, a low-rank query, a grouped output LoRA) and
// every V4 mechanism the V4.1 fixture does not have:
//   * CSA layers (compress ratio 4): an overlapping compressor (coff 2, absolute-position embedding) for the
//     main keys and a second one for the lightning indexer's keys, then the indexer's top-k selection;
//   * an HCA layer (compress ratio 128): a non-overlapping compressor whose rows every query sees;
//   * a hash-routed MoE layer (hash_layer_count 1: experts picked by token id through ffn_gate_tid2eid);
//   * the hyper-connection head mixer (output_hc_fn/base/scale), which V4.1 replaced with delayed gates;
//   * the per-head weightless query RMS norm.
// Topology: ratios [0, 4, 128, 4, 0]; 5 layers, 256 hidden, 4 heads, 4 experts (2 used) plus a shared expert,
// a 128-token window, 8 indexer heads of 128, top-k 32 (so CSA layers select from 4 x 32 = 128 tokens on).
// Projections are Q8_0, compressor, router and hyper-connection weights F32, as in the V4.1 fixture. It is an
// engine fixture, not a language model: values are seeded noise that depends only on each tensor's name, so
// the bytes are a pure function of this file (Write is deterministic; the frozen goldens hold its SHA-256). Block outputs are
// scaled by OutputGain so the stack contracts.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

internal static class Dsv4SyntheticFixture
{
    public const int Layers = 5;
    public const int Hidden = 256;
    public const int Vocab = 256;
    public const int Heads = 4;
    public const int HeadDim = 512;
    public const int RopeDims = 64;
    public const int QLoraRank = 64;
    public const int OLoraRank = 64;
    public const int OGroups = 2;
    public const int Experts = 4;
    public const int ExpertsUsed = 2;
    public const int ExpertFf = 256;
    public const int SlidingWindow = 128;
    public const int IndexerHeads = 8;
    public const int IndexerDim = 128;
    public const int IndexerTopK = 32;
    public const int HashLayers = 1;
    public const int Hc = 4;
    public const int ContextLength = 4096;
    public const int CsaRatio = 4;
    public const int HcaRatio = 128;

    public static readonly int[] Ratios = { 0, CsaRatio, HcaRatio, CsaRatio, 0 };

    /// <summary>The scale of every block's output projections (attn_output_b, ffn_down_exps, ffn_down_shexp): the residual stack
    /// contracts, so rounding differences between engines stay near their own size instead of compounding.</summary>
    public const float OutputGain = 0.25f;

    /// <summary>Writes the checkpoint into <paramref name="dir"/>; returns its path. <paramref name="quantized"/> false writes the
    /// Q8_0 projections as F32 (the same values before quantization), so engines that agree in arithmetic agree to float
    /// rounding. <paramref name="outputGroups"/>: the grouped output projection's groups (<see cref="OGroups"/>; 4 gives each
    /// head its own group, so 4 tensor-parallel ranks split them).</summary>
    public static string Write(string dir, bool quantized = true, int outputGroups = OGroups)
    {
        Directory.CreateDirectory(dir);
        string path = System.IO.Path.Combine(dir, (quantized ? "deepseek4-synthetic" : "deepseek4-synthetic-f32")
            + (outputGroups == OGroups ? "" : $"-g{outputGroups}") + ".gguf");
        SyntheticGguf.Write(path, Metadata(outputGroups), Tensors(quantized, outputGroups));
        return path;
    }

    /// <summary>The experts a hash layer routes token <paramref name="token"/> to: two distinct experts that every
    /// token id maps to deterministically (V4's ffn_gate_tid2eid lookup table).</summary>
    public static int[] HashExperts(int token)
    {
        int first = token % Experts;
        int second = (first + 1 + token / Experts % (Experts - 1)) % Experts;
        return new[] { first, second };
    }

    private static List<Kv> Metadata(int outputGroups)
    {
        const string a = "deepseek4.";
        return new List<Kv>
        {
            new Str { Key = "general.architecture", V = "deepseek4" },
            new Str { Key = "general.name", V = "Synthetic DeepSeek V4 fixture" },
            new U32 { Key = a + "block_count", V = Layers },
            new U32 { Key = a + "context_length", V = ContextLength },
            new U32 { Key = a + "embedding_length", V = Hidden },
            new U32 { Key = a + "attention.head_count", V = Heads },
            new U32 { Key = a + "attention.head_count_kv", V = 1 },
            new U32 { Key = a + "attention.key_length", V = HeadDim },
            new U32 { Key = a + "attention.value_length", V = HeadDim },
            new U32 { Key = a + "rope.dimension_count", V = RopeDims },
            new U32 { Key = a + "attention.q_lora_rank", V = QLoraRank },
            new U32 { Key = a + "attention.output_lora_rank", V = OLoraRank },
            new U32 { Key = a + "attention.output_group_count", V = (uint)outputGroups },
            new U32 { Key = a + "attention.sliding_window", V = SlidingWindow },
            new U32 { Key = a + "expert_count", V = Experts },
            new U32 { Key = a + "expert_used_count", V = ExpertsUsed },
            new U32 { Key = a + "expert_shared_count", V = 1 },
            new U32 { Key = a + "expert_feed_forward_length", V = ExpertFf },
            new U32 { Key = a + "expert_gating_func", V = 4 },
            new F32 { Key = a + "expert_weights_scale", V = 1.5f },
            new Bool { Key = a + "expert_weights_norm", V = true },
            new U32 { Key = a + "hash_layer_count", V = HashLayers },
            new U32 { Key = a + "attention.indexer.head_count", V = IndexerHeads },
            new U32 { Key = a + "attention.indexer.key_length", V = IndexerDim },
            new U32 { Key = a + "attention.indexer.top_k", V = IndexerTopK },
            new I32Arr { Key = a + "attention.compress_ratios", V = Ratios },
            new U32 { Key = a + "hyper_connection.count", V = Hc },
            new U32 { Key = a + "hyper_connection.sinkhorn_iterations", V = 20 },
            new F32 { Key = a + "hyper_connection.epsilon", V = 1e-6f },
            new F32 { Key = a + "attention.layer_norm_rms_epsilon", V = 1e-6f },
            new F32 { Key = a + "rope.freq_base", V = 10000f },
            new F32 { Key = a + "attention.compress_rope_freq_base", V = 160000f },
            new Str { Key = a + "rope.scaling.type", V = "yarn" },
            new F32 { Key = a + "rope.scaling.factor", V = 2f },
            new U32 { Key = a + "rope.scaling.original_context_length", V = 2048 },
            new F32 { Key = a + "rope.scaling.yarn_beta_fast", V = 32f },
            new F32 { Key = a + "rope.scaling.yarn_beta_slow", V = 1f },
            new F32Arr { Key = a + "swiglu_clamp_exp", V = Enumerable.Repeat(10f, Layers).ToArray() },
            new F32Arr { Key = a + "swiglu_clamp_shexp", V = Enumerable.Repeat(10f, Layers).ToArray() },
            // Token ids only; a byte-level vocabulary needs a merges array to load.
            new Str { Key = "tokenizer.ggml.model", V = "gpt2" },
            new Str { Key = "tokenizer.ggml.pre", V = "joyai-llm" },
            new StrArr { Key = "tokenizer.ggml.tokens", V = Enumerable.Range(0, Vocab).Select(i => "t" + i).ToArray() },
            new I32Arr { Key = "tokenizer.ggml.token_type", V = Enumerable.Repeat(1, Vocab).ToArray() },
            new StrArr { Key = "tokenizer.ggml.merges", V = new[] { "a b" } },
            new U32 { Key = "tokenizer.ggml.bos_token_id", V = 0 },
            new U32 { Key = "tokenizer.ggml.eos_token_id", V = 1 },
            new Bool { Key = "tokenizer.ggml.add_bos_token", V = false },
            new Bool { Key = "tokenizer.ggml.add_eos_token", V = false },
        };
    }

    private static List<Tensor> Tensors(bool quantized, int outputGroups)
    {
        var t = new List<Tensor>();
        // The V4.1 fixture's value scales: a projection's standard deviation is 1/sqrt(fan-in);
        // Normalish(scale) has a standard deviation of 0.577 * scale.
        Tensor Normal(string name, float std, params int[] dims) => Gen(name, std * 1.7320508f, dims);
        Tensor Q8(string name, float std, params int[] dims)
        {
            Tensor tensor = Normal(name, std, dims);
            tensor.Type = quantized ? GgmlType.Q8_0 : GgmlType.F32;
            return tensor;
        }
        Tensor Proj(string name, params int[] dims) => Q8(name, 1f / MathF.Sqrt(dims[0]), dims);
        Tensor OutProj(string name, params int[] dims) => Q8(name, OutputGain / MathF.Sqrt(dims[0]), dims);
        Tensor Float(string name, params int[] dims) => Normal(name, 1f / MathF.Sqrt(dims[0]), dims);
        Tensor Norm(string name, params int[] dims) => GenAround(name, 1f, 0.02f * 1.7320508f, dims);

        int head = HeadDim, mix = (2 + Hc) * Hc;
        t.Add(Q8("token_embd.weight", 0.3f, Hidden, Vocab));
        t.Add(Norm("output_norm.weight", Hidden));
        t.Add(Proj("output.weight", Hidden, Vocab));
        // V4's head mixer: pre = sigmoid(output_hc_fn . rms(streams) * scale + base) + eps, then the streams collapse.
        t.Add(Float("output_hc_fn.weight", Hc * Hidden, Hc));
        t.Add(Normal("output_hc_base.weight", 0.2f, Hc));
        t.Add(new Tensor { Name = "output_hc_scale.weight", Dims = new ulong[] { 1 }, Data = new[] { 0.3f } });
        for (int il = 0; il < Layers; il++)
        {
            string p = $"blk.{il}.";
            int ratio = Ratios[il];
            foreach (string part in new[] { "attn", "ffn" })
            {
                t.Add(Norm(p + part + "_norm.weight", Hidden));
                t.Add(Float(p + $"hc_{part}_fn.weight", Hc * Hidden, mix));
                t.Add(Normal(p + $"hc_{part}_base.weight", 0.2f, mix));
                t.Add(new Tensor { Name = p + $"hc_{part}_scale.weight", Dims = new ulong[] { 3 }, Data = new[] { 0.2f, 0.3f, 0.4f } });
            }
            t.Add(Proj(p + "attn_q_a.weight", Hidden, QLoraRank));
            t.Add(Norm(p + "attn_q_a_norm.weight", QLoraRank));
            t.Add(Proj(p + "attn_q_b.weight", QLoraRank, head * Heads));
            t.Add(Proj(p + "attn_kv.weight", Hidden, head));
            t.Add(Norm(p + "attn_kv_a_norm.weight", head));
            t.Add(Proj(p + "attn_output_a.weight", head * Heads / outputGroups, OLoraRank, outputGroups));
            t.Add(OutProj(p + "attn_output_b.weight", OLoraRank * outputGroups, Hidden));
            t.Add(Normal(p + "attn_sinks.weight", 0.2f, Heads));
            if (ratio != 0)
            {
                // CSA compresses overlapping windows: each token projects a [previous block | current block] pair.
                int width = ratio == CsaRatio ? 2 * head : head;
                t.Add(Float(p + "attn_compressor_kv.weight", Hidden, width));
                t.Add(Float(p + "attn_compressor_gate.weight", Hidden, width));
                t.Add(Normal(p + "attn_compressor_ape.weight", 0.2f, width, ratio));
                t.Add(Norm(p + "attn_compressor_norm.weight", head));
            }
            if (ratio == CsaRatio)
            {
                t.Add(Proj(p + "indexer.attn_q_b.weight", QLoraRank, IndexerHeads * IndexerDim));
                t.Add(Proj(p + "indexer.proj.weight", Hidden, IndexerHeads));
                t.Add(Float(p + "indexer_compressor_kv.weight", Hidden, 2 * IndexerDim));
                t.Add(Float(p + "indexer_compressor_gate.weight", Hidden, 2 * IndexerDim));
                t.Add(Normal(p + "indexer_compressor_ape.weight", 0.2f, 2 * IndexerDim, CsaRatio));
                t.Add(Norm(p + "indexer_compressor_norm.weight", IndexerDim));
            }
            t.Add(Float(p + "ffn_gate_inp.weight", Hidden, Experts));
            if (il < HashLayers)
                t.Add(Tid2Eid(p + "ffn_gate_tid2eid.weight"));
            else
                t.Add(Normal(p + "exp_probs_b.bias", 0.1f, Experts));
            t.Add(Proj(p + "ffn_gate_exps.weight", Hidden, ExpertFf, Experts));
            t.Add(Proj(p + "ffn_up_exps.weight", Hidden, ExpertFf, Experts));
            t.Add(OutProj(p + "ffn_down_exps.weight", ExpertFf, Hidden, Experts));
            t.Add(Proj(p + "ffn_gate_shexp.weight", Hidden, ExpertFf));
            t.Add(Proj(p + "ffn_up_shexp.weight", Hidden, ExpertFf));
            t.Add(OutProj(p + "ffn_down_shexp.weight", ExpertFf, Hidden));
        }
        return t;
    }

    /// <summary>The hash layer's lookup table, I32 [experts used, vocabulary] (<see cref="HashExperts"/>).</summary>
    private static Tensor Tid2Eid(string name)
    {
        var raw = new byte[Vocab * ExpertsUsed * sizeof(int)];
        for (int token = 0; token < Vocab; token++)
        {
            int[] experts = HashExperts(token);
            for (int j = 0; j < ExpertsUsed; j++)
                BitConverter.TryWriteBytes(raw.AsSpan((token * ExpertsUsed + j) * sizeof(int)), experts[j]);
        }
        return new Tensor { Name = name, Dims = new ulong[] { ExpertsUsed, Vocab }, Type = GgmlType.I32, RawBlocks = raw };
    }
}
