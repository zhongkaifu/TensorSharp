// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A tiny qwen4exp (Qwen3.8-Flash-Next) checkpoint with the real file's layout: the same tensor
// names, shapes and storage types (Q8_0 dense projections, F32 norms/router/decays, BF16 indexer
// projections, IQ3_S / IQ4_XS gate+up and IQ4_NL / Q8_0 down experts, a Q6_K head and an IQ4_NL
// n-gram table), shrunk to a 256-wide model. Layer 1 carries the PLE block, every 4th layer is
// full attention with QSA at ratio 4, and the indexer keeps 16 cells, so a prompt of a few dozen
// tokens already runs the sparse selection the real model reaches past 2048.
//
// It is an engine fixture, not a language model: the weights are seeded noise of a size that keeps
// every activation well conditioned. Both engines under comparison read the same bytes.
using System.Collections.Generic;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

internal static class Qwen4ExpSyntheticModelBuilder
{
    public const int Layers = 8;
    public const int Hidden = 256;
    public const int Vocab = 256;
    public const int Hc = 4;
    public const int HcLowRank = 64;
    public const int Heads = 4;
    public const int KvHeads = 2;
    public const int HeadDim = 256;
    public const int RopeDims = 64;
    public const int Experts = 16;
    public const int ExpertsUsed = 4;
    public const int ExpertFf = 128;
    public const int SharedFf = 128;
    public const int ConvKernel = 4;
    public const int StateSize = 128;
    public const int KHeads = 2;
    public const int VHeads = 4;
    public const int IndexerHeads = 2;
    public const int IndexerDim = 128;
    public const int CompressRatio = 4;
    public const int PleNgram = 3;
    public const int PleHeadsPerNgram = 4;
    public const int PleHeadDim = 32;
    public const int PleLayer = 1;
    public const int EosToken = 255;
    public const int BosToken = 254;

    /// <summary>The layer types: GDN everywhere but every 4th layer.</summary>
    public static bool IsRecurrent(int il) => (il + 1) % 4 != 0;

    private static readonly ulong[] PleVocab = { 101, 103, 107, 109, 113, 127, 131, 137 };

    /// <summary>Write the checkpoint to <paramref name="path"/>; returns the path.
    /// <paramref name="q2kxlExperts"/> stores the experts as the UD-Q2_K_XL file does instead:
    /// IQ2_XS gate/up (IQ3_XXS in layer 2) over IQ4_NL down. Convolution types and
    /// <paramref name="matrixNormType"/> exercise converter differences for coefficients
    /// consumed as F32; a matrix norm preserves the ordinary flat scale values.
    /// Optional expert counts exercise router reductions at the trained model's width.
    /// <paramref name="q4kxlExperts"/> stores them as the UD-Q4_K_XL file does: Q4_K gate/up over Q5_1 down;
    /// <paramref name="expertGateUpType"/> and <paramref name="expertDownType"/> then override every layer's
    /// gate/up and down projections, and
    /// <paramref name="expertDownGain"/> scales the routed down projection's update (a quarter by default,
    /// as every block's output projection). <paramref name="expertFf"/> widens the experts (a multiple of
    /// 256 lets the down projection take a 256-value block format).
    /// <paramref name="recurrentGateType"/> can match the QKV and Z projection type to exercise their single packed product.
    /// <paramref name="nextN"/> appends <see cref="WriteMtp"/>'s block to the trunk's own file, as Qwen4 35B-A3B ships its head.</summary>
    public static string Write(string path, int indexerTopK = 16, int contextLength = 4096, bool q2kxlExperts = false,
        GgmlType pleConvType = GgmlType.F32, GgmlType ssmConvType = GgmlType.F32,
        GgmlType? matrixNormType = null, bool qsa = true, int expertCount = Experts, int expertUsedCount = ExpertsUsed,
        int hiddenSize = Hidden, bool q4kxlExperts = false, bool tiedOutput = false, GgmlType? expertDownType = null,
        float expertDownGain = 0.25f, GgmlType? expertGateUpType = null, int expertFf = ExpertFf, GgmlType routerType = GgmlType.F32,
        GgmlType projectionType = GgmlType.Q8_0, GgmlType recurrentGateType = GgmlType.F32, int indexerHeads = IndexerHeads,
        bool packedHcInputs = false, GgmlType embeddingType = GgmlType.Q8_0, int pleVocabScale = 1, bool q8HcInject = false,
        bool nextN = false)
    {
        if (nextN && (hiddenSize != Hidden || !qsa))
            throw new System.ArgumentException("The NextN block is written at the default width, with the indexer's keys.", nameof(nextN));
        if (expertCount < 1 || expertUsedCount < 1 || expertUsedCount > expertCount)
            throw new System.ArgumentOutOfRangeException(nameof(expertUsedCount), "Expert counts must be positive, and selected experts cannot exceed total experts.");
        if (hiddenSize < 256 || hiddenSize % 256 != 0)
            throw new System.ArgumentOutOfRangeException(nameof(hiddenSize), "Hidden size must contain complete 256-value quantization blocks.");
        int hcDim = Hc * hiddenSize;
        int pleHeadDim = hiddenSize / ((PleNgram - 1) * PleHeadsPerNgram);
        const int keyDim = StateSize * KHeads, valueDim = StateSize * VHeads, convDim = 2 * keyDim + valueDim;
        // Block-quantized rows must contain a whole block; the ordinary floating-point
        // fixtures retain the shipped four-tap convolution layout.
        int pleConvKernel = pleConvType == GgmlType.Q8_0 ? 32 : ConvKernel;
        int ssmConvKernel = ssmConvType == GgmlType.Q8_0 ? 32 : ConvKernel;
        var t = new List<Tensor>();

        // A projection y[out] = W[out, in] x[in] of unit-sized outputs for unit-sized inputs; a block's
        // output projection writes a small update into the residual (gain 0.25), as a trained model's
        // do, so rounding differences between engines stay the size they start at instead of
        // compounding through a chaotic stack.
        Tensor Proj(string name, int inDim, int outDim, GgmlType? explicitType = null, float gain = 1f)
        {
            GgmlType type = explicitType ?? projectionType;
            float s = gain * 1.5f / System.MathF.Sqrt(inDim);
            if (type is GgmlType.Q8_0 or GgmlType.F32 or GgmlType.BF16)
            {
                var w = Gen(name, s, inDim, outDim);
                w.Type = type;
                return w;
            }
            return Blocks(name, type, gain * 0.8f / System.MathF.Sqrt(inDim), inDim, outDim);
        }
        Tensor Experts3(string name, int inDim, int outDim, GgmlType type, float gain = 1f)
        {
            if (type is GgmlType.Q8_0 or GgmlType.BF16)
            {
                var w = Gen(name, gain * 1.5f / System.MathF.Sqrt(inDim), inDim, outDim, expertCount);
                w.Type = type;
                return w;
            }
            return Blocks(name, type, gain * 0.8f / System.MathF.Sqrt(inDim), inDim, outDim, expertCount);
        }
        const float OutGain = 0.25f;
        Tensor Norm(string name, int n)
        {
            Tensor norm = GenAround(name, 1f, 0.1f, n);
            if (matrixNormType is { } type)
            {
                norm.Type = type;
                norm.Dims = n == hcDim ? new ulong[] { (ulong)hiddenSize, Hc } : new ulong[] { (ulong)n, 1 };
            }
            return norm;
        }
        Tensor Conv(string name, GgmlType type, int kernel, int channels)
        {
            Tensor conv = Gen(name, 0.5f, kernel, channels);
            conv.Type = type;
            return conv;
        }

        var embd = embeddingType is GgmlType.IQ4_NL or GgmlType.Q5_K ? Blocks("token_embd.weight", embeddingType, 1.0f, hiddenSize, Vocab)
            : Gen("token_embd.weight", 1.0f, hiddenSize, Vocab);
        embd.Type = embeddingType;
        t.Add(embd);
        if (!tiedOutput)
            t.Add(Blocks("output.weight", GgmlType.Q6_K, 1.2f / System.MathF.Sqrt(hiddenSize), hiddenSize, Vocab));
        t.Add(Norm("output_hc_norm.weight", hcDim));
        t.Add(Proj("output_hc_down.weight", hcDim, HcLowRank));
        t.Add(Proj("output_hc_up.weight", HcLowRank, hcDim));

        // pleVocabScale > 1: a per-layer embedding table that outweighs the layers (as Flash Next's 28.8 GB), for placement checks.
        ulong[] pleVocab = PleVocab.Select(v => v * (ulong)pleVocabScale).ToArray();
        ulong pleRows = 0;
        foreach (ulong v in pleVocab) pleRows += v;
        t.Add(Blocks("per_layer_token_embd.weight", GgmlType.IQ4_NL, 0.5f, pleHeadDim, (int)pleRows));

        for (int il = 0; il < Layers; il++)
        {
            string p = $"blk.{il}.";
            foreach (string part in new[] { "attn", "ffn" })
            {
                t.Add(Norm(p + $"hc_{part}_norm.weight", hcDim));
                if (packedHcInputs)
                    t.Add(Proj(p + $"hc_{part}_down_inject.weight", hcDim, HcLowRank + Hc, GgmlType.Q8_0));
                else
                    t.Add(Proj(p + $"hc_{part}_down.weight", hcDim, HcLowRank));
                // q8HcInject: the inject rows as Q8_0 right after the down rows, as Unsloth's UD packs store them (their
                // alphabetical order puts down and inject together), so a CUDA load can bind the two as one.
                if (q8HcInject && !packedHcInputs)
                    t.Add(Proj(p + $"hc_{part}_inject.weight", hcDim, Hc, GgmlType.Q8_0));
                t.Add(Proj(p + $"hc_{part}_up.weight", HcLowRank, hcDim));
                if (!packedHcInputs && !q8HcInject)
                    t.Add(Gen(p + $"hc_{part}_inject.weight", 1.5f / System.MathF.Sqrt(hcDim), hcDim, Hc));
            }

            if (IsRecurrent(il))
            {
                t.Add(Proj(p + "attn_qkv.weight", hiddenSize, convDim));
                t.Add(Proj(p + "attn_gate.weight", hiddenSize, valueDim));
                t.Add(Proj(p + "ssm_alpha.weight", hiddenSize, VHeads, recurrentGateType));
                t.Add(Proj(p + "ssm_beta.weight", hiddenSize, VHeads, recurrentGateType));
                t.Add(Conv(p + "ssm_conv1d.weight", ssmConvType, ssmConvKernel, convDim));
                t.Add(Gen(p + "ssm_dt.bias", 0.5f, VHeads));
                // ssm_a ships pre-negated (-exp(A_log)): the recurrence decays.
                t.Add(GenAround(p + "ssm_a", -0.9f, 0.3f, VHeads));
                t.Add(Norm(p + "ssm_norm.weight", StateSize));
                t.Add(Proj(p + "ssm_out.weight", valueDim, hiddenSize, gain: OutGain));
            }
            else
            {
                t.Add(Proj(p + "attn_q.weight", hiddenSize, Heads * 2 * HeadDim));
                t.Add(Proj(p + "attn_k.weight", hiddenSize, KvHeads * HeadDim));
                t.Add(Proj(p + "attn_v.weight", hiddenSize, KvHeads * HeadDim));
                t.Add(Norm(p + "attn_q_norm.weight", HeadDim));
                t.Add(Norm(p + "attn_k_norm.weight", HeadDim));
                t.Add(Proj(p + "attn_output.weight", Heads * HeadDim, hiddenSize, gain: OutGain));
                t.Add(Proj(p + "indexer.k_proj.weight", hiddenSize, IndexerDim, GgmlType.BF16));
                t.Add(Proj(p + "indexer.q_proj.weight", hiddenSize, indexerHeads * IndexerDim, GgmlType.BF16));
                t.Add(Norm(p + "indexer.k_norm.weight", IndexerDim));
                t.Add(Norm(p + "indexer.q_norm.weight", IndexerDim));
            }

            if (il == PleLayer)
            {
                t.Add(Conv(p + "ple_conv1d.weight", pleConvType, pleConvKernel, hcDim));
                t.Add(Proj(p + "ple_key.weight", hiddenSize, hcDim));
                t.Add(Proj(p + "ple_value.weight", hiddenSize, hiddenSize, gain: OutGain));
                t.Add(Norm(p + "ple_norm_key.weight", hcDim));
                t.Add(Norm(p + "ple_norm_query.weight", hcDim));
                t.Add(Norm(p + "ple_norm_conv.weight", hcDim));
            }

            // The shipped file's mix: IQ3_S gate/up with IQ4_NL down, one layer of IQ4_XS gate/up,
            // and a few layers of Q8_0 down.
            GgmlType gateUp = il == 2 ? GgmlType.IQ4_XS : GgmlType.IQ3_S;
            GgmlType down = il is 2 or 6 ? GgmlType.Q8_0 : GgmlType.IQ4_NL;
            if (q2kxlExperts)
            {
                gateUp = il == 2 ? GgmlType.IQ3_XXS : GgmlType.IQ2_XS;
                down = GgmlType.IQ4_NL;
            }
            if (q4kxlExperts)
            {
                gateUp = GgmlType.Q4_K;
                down = GgmlType.Q5_1;
            }
            if (expertGateUpType is { } gateUpOverride)
                gateUp = gateUpOverride;
            if (expertDownType is { } downOverride)
                down = downOverride;
            t.Add(Proj(p + "ffn_gate_inp.weight", hiddenSize, expertCount, routerType));
            t.Add(Experts3(p + "ffn_gate_exps.weight", hiddenSize, expertFf, gateUp));
            t.Add(Experts3(p + "ffn_up_exps.weight", hiddenSize, expertFf, gateUp));
            t.Add(Experts3(p + "ffn_down_exps.weight", expertFf, hiddenSize, down, gain: expertDownGain));
            t.Add(Gen(p + "ffn_gate_inp_shexp.weight", 1.5f / System.MathF.Sqrt(hiddenSize), hiddenSize));
            t.Add(Proj(p + "ffn_gate_shexp.weight", hiddenSize, SharedFf));
            t.Add(Proj(p + "ffn_up_shexp.weight", hiddenSize, SharedFf));
            t.Add(Proj(p + "ffn_down_shexp.weight", SharedFf, hiddenSize, gain: OutGain));
        }

        var kv = Metadata(Layers + (nextN ? 1 : 0), indexerTopK, contextLength, qsa, expertCount, expertUsedCount, hiddenSize, expertFf,
            pleHeadDim, pleConvKernel, ssmConvKernel, indexerHeads, pleVocab);
        if (nextN)
        {
            t.AddRange(MtpTensors());
            kv.Add(new U32 { Key = "qwen4exp.nextn_predict_layers", V = 1 });
        }
        SyntheticGguf.Write(path, kv, t);
        return path;
    }

    /// <summary>The checkpoint's metadata, <paramref name="blockCount"/> blocks (a NextN file counts its block).</summary>
    private static List<Kv> Metadata(int blockCount, int indexerTopK, int contextLength, bool qsa, int expertCount,
        int expertUsedCount, int hiddenSize, int expertFf, int pleHeadDim, int pleConvKernel, int ssmConvKernel,
        int indexerHeads = IndexerHeads, ulong[] pleVocab = null)
    {
        pleVocab ??= PleVocab;
        const int valueDim = StateSize * VHeads;
        const string a = "qwen4exp.";
        var ratios = new int[blockCount];
        var pleOffsets = new ulong[pleVocab.Length];
        for (int il = 0; il < Layers; il++) ratios[il] = IsRecurrent(il) ? 0 : CompressRatio;
        for (int h = 1; h < pleVocab.Length; h++) pleOffsets[h] = pleOffsets[h - 1] + pleVocab[h - 1];
        var kv = new List<Kv>
        {
            new Str { Key = "general.architecture", V = "qwen4exp" },
            new Str { Key = "general.name", V = "Synthetic qwen4exp engine fixture" },
            new U32 { Key = a + "block_count", V = (uint)blockCount },
            new U32 { Key = a + "context_length", V = (uint)contextLength },
            new U32 { Key = a + "embedding_length", V = (uint)hiddenSize },
            new U32 { Key = a + "attention.head_count", V = Heads },
            new U32 { Key = a + "attention.head_count_kv", V = KvHeads },
            new I32Arr { Key = a + "rope.dimension_sections", V = new[] { 11, 11, 10, 0 } },
            new F32 { Key = a + "rope.freq_base", V = 1e7f },
            new F32 { Key = a + "attention.layer_norm_rms_epsilon", V = 1e-6f },
            new U32 { Key = a + "expert_count", V = (uint)expertCount },
            new U32 { Key = a + "expert_used_count", V = (uint)expertUsedCount },
            new U32 { Key = a + "attention.key_length", V = HeadDim },
            new U32 { Key = a + "attention.value_length", V = HeadDim },
            new U32 { Key = a + "expert_feed_forward_length", V = (uint)expertFf },
            new U32 { Key = a + "expert_shared_feed_forward_length", V = SharedFf },
            new U32 { Key = a + "ssm.conv_kernel", V = (uint)ssmConvKernel },
            new U32 { Key = a + "ssm.state_size", V = StateSize },
            new U32 { Key = a + "ssm.group_count", V = KHeads },
            new U32 { Key = a + "ssm.time_step_rank", V = VHeads },
            new U32 { Key = a + "ssm.inner_size", V = valueDim },
            new U32 { Key = a + "full_attention_interval", V = 4 },
            new U32 { Key = a + "rope.dimension_count", V = RopeDims },
            new U32 { Key = a + "hyper_connection.count", V = Hc },
            new U32 { Key = a + "hyper_connection.low_rank", V = HcLowRank },
            new U32 { Key = a + "attention.indexer.head_count", V = (uint)indexerHeads },
            new U32 { Key = a + "attention.indexer.key_length", V = IndexerDim },
            new U32 { Key = a + "attention.indexer.top_k", V = (uint)indexerTopK },
            new I32Arr { Key = a + "attention.compress_ratios", V = qsa ? ratios : new int[blockCount] },
            new I32Arr { Key = a + "ple.layers", V = new[] { PleLayer } },
            new U32 { Key = a + "ple.ngram_size", V = PleNgram },
            new U32 { Key = a + "ple.heads_per_ngram", V = PleHeadsPerNgram },
            new U32 { Key = a + "ple.conv_kernel", V = (uint)pleConvKernel },
            new U32 { Key = a + "ple.eos_token_id", V = EosToken },
            new U32 { Key = a + "embedding_length_per_layer_input", V = (uint)pleHeadDim },
            // The shipped multipliers: the hash is exercised at its real 64-bit width.
            new U64Arr { Key = a + "ple.layer_multipliers", V = new ulong[] { 23703573157769, 20109073645365, 8052911324071 } },
            new U64Arr { Key = a + "ple.head_offsets", V = pleOffsets },
            new U64Arr { Key = a + "ple.head_vocab_sizes", V = pleVocab },
        };
        AddByteTokenizer(kv, Vocab, BosToken, EosToken);
        return kv;
    }

    /// <summary>
    /// A shared-target MTP (NextN) file for the checkpoint <see cref="Write"/> writes with its defaults: block
    /// <see cref="Layers"/> with the published head's 32 tensors (Q8_0 matrices, F32 norms, the inactive BF16
    /// indexer), and the checkpoint's metadata and tokenizer, as the shipped head carries them.
    /// </summary>
    public static string WriteMtp(string path, int indexerTopK = 16, int contextLength = 4096)
    {
        int pleHeadDim = Hidden / ((PleNgram - 1) * PleHeadsPerNgram);
        var kv = Metadata(Layers + 1, indexerTopK, contextLength, qsa: true, Experts, ExpertsUsed, Hidden, ExpertFf,
            pleHeadDim, ConvKernel, ConvKernel);
        kv.Add(new Bool { Key = "qwen4exp.nextn_shared_target_tensors", V = true });
        kv.Add(new U32 { Key = "qwen4exp.nextn_predict_layers", V = 1 });
        SyntheticGguf.Write(path, kv, MtpTensors());
        return path;
    }

    /// <summary>The NextN block's tensors (blk.{<see cref="Layers"/>}), of a separate head or of the trunk's own.</summary>
    private static List<Tensor> MtpTensors()
    {
        const int hiddenSize = Hidden, hcDim = Hc * Hidden;
        string p = $"blk.{Layers}.";
        var t = new List<Tensor>();
        Tensor Proj(string name, int inDim, int outDim, GgmlType type = GgmlType.Q8_0, float gain = 1f)
        {
            var w = Gen(name, gain * 1.5f / System.MathF.Sqrt(inDim), inDim, outDim);
            w.Type = type;
            return w;
        }
        Tensor Norm(string name, int n) => GenAround(name, 1f, 0.1f, n);
        const float OutGain = 0.25f;
        t.Add(Norm(p + "nextn.enorm.weight", hiddenSize));
        t.Add(Norm(p + "nextn.hnorm.weight", hcDim));
        t.Add(Proj(p + "nextn.eh_proj.weight", 2 * hiddenSize, hiddenSize));
        t.Add(Norm(p + "nextn.hc_head_norm.weight", hcDim));
        t.Add(Proj(p + "nextn.hc_head_down.weight", hcDim, HcLowRank));
        t.Add(Proj(p + "nextn.hc_head_up.weight", HcLowRank, hcDim));
        foreach (string part in new[] { "attn", "ffn" })
        {
            t.Add(Norm(p + $"hc_{part}_norm.weight", hcDim));
            t.Add(Proj(p + $"hc_{part}_down.weight", hcDim, HcLowRank));
            t.Add(Proj(p + $"hc_{part}_up.weight", HcLowRank, hcDim));
            t.Add(Proj(p + $"hc_{part}_inject.weight", hcDim, Hc));
        }
        t.Add(Proj(p + "attn_q.weight", hiddenSize, Heads * 2 * HeadDim));
        t.Add(Proj(p + "attn_k.weight", hiddenSize, KvHeads * HeadDim));
        t.Add(Proj(p + "attn_v.weight", hiddenSize, KvHeads * HeadDim));
        t.Add(Norm(p + "attn_q_norm.weight", HeadDim));
        t.Add(Norm(p + "attn_k_norm.weight", HeadDim));
        t.Add(Proj(p + "attn_output.weight", Heads * HeadDim, hiddenSize, gain: OutGain));
        t.Add(Proj(p + "indexer.k_proj.weight", hiddenSize, IndexerDim, GgmlType.BF16));
        t.Add(Proj(p + "indexer.q_proj.weight", hiddenSize, IndexerHeads * IndexerDim, GgmlType.BF16));
        t.Add(Norm(p + "indexer.k_norm.weight", IndexerDim));
        t.Add(Norm(p + "indexer.q_norm.weight", IndexerDim));
        t.Add(Proj(p + "ffn_gate_inp.weight", hiddenSize, Experts, GgmlType.F32));
        var gate = Gen(p + "ffn_gate_exps.weight", 1.5f / System.MathF.Sqrt(hiddenSize), hiddenSize, ExpertFf, Experts);
        var up = Gen(p + "ffn_up_exps.weight", 1.5f / System.MathF.Sqrt(hiddenSize), hiddenSize, ExpertFf, Experts);
        var down = Gen(p + "ffn_down_exps.weight", 0.25f * 1.5f / System.MathF.Sqrt(ExpertFf), ExpertFf, hiddenSize, Experts);
        gate.Type = up.Type = down.Type = GgmlType.Q8_0;
        t.Add(gate); t.Add(up); t.Add(down);
        t.Add(Gen(p + "ffn_gate_inp_shexp.weight", 1.5f / System.MathF.Sqrt(hiddenSize), hiddenSize));
        t.Add(Proj(p + "ffn_gate_shexp.weight", hiddenSize, SharedFf));
        t.Add(Proj(p + "ffn_up_shexp.weight", hiddenSize, SharedFf));
        t.Add(Proj(p + "ffn_down_shexp.weight", SharedFf, hiddenSize, gain: OutGain));
        return t;
    }

    /// <summary>A one-layer DFlash drafter for the checkpoint <see cref="Write"/> writes: it reads the stream entering
    /// layers [2, 5, 7], as Flash Next's DFlash2 reads [6, 16, 26, 36, 46], and borrows the trunk's embedding and head.
    /// <paramref name="hidden"/>: another trunk's width (a Qwen 3.5 synthetic checkpoint's). <paramref name="dflash2"/>
    /// adds DFlash2's grouped dynamic convolution (2 taps, groups of 16) and candidate selector (rank 32, top 8) with the
    /// target's logit transform (scale 0.5, softcap 30); <paramref name="codebookType"/> stores the selector's codebooks
    /// in that format. <paramref name="slidingWindow"/> short of the context makes the window slide and the ring wrap.
    /// <paramref name="kQuantProjections"/> stores the encoder and K projections as Q4_K and the V projections as Q6_K, as
    /// Qwen3.8-27B's DFlash2 Q4_K_M has them (the width must be a multiple of 256).</summary>
    /// <param name="slidingWindow">The drafter's window; 0 writes no window key (a full-attention drafter, the Nemotron-3.5
    /// DFlash module's layout).</param>
    /// <param name="dspark">The Nemotron-3.5 DSpark module's layout: a Markov head (markov_w1 BF16 [rank, vocab], markov_w2
    /// with a .scale sidecar), per-head attention sinks (blk.N.attn_sinks.weight), a block-causal mask and a bonus anchor
    /// (dflash.sample_from_anchor = false, as a bool).</param>
    /// <param name="yarnFactor">&gt; 1: a YaRN-scaled rotary over <paramref name="yarnOriginalContext"/> positions.</param>
    /// <param name="targetLayers">The trunk layers the encoder reads (id = layer count: the stream leaving the stack).</param>
    /// <param name="ownEmbedding">The drafter ships its own token embedding (BF16 [hidden, vocab]), which it reads.</param>
    /// <param name="perLayer">Magnitude's per-layer exports (Qwen3.5-4B's DFlash drafter): dflash.attention.causal as an
    /// ARRAY&lt;BOOL&gt; (<see cref="DFlashLayout.Causal"/>), a sliding_window_pattern whose false entries are full-attention
    /// layers, dflash.rope.dimension_sections, dflash.context_length, dflash.sample_from_anchor = false, an embedding scale;
    /// null writes none of them (the fixtures' bytes as they were).</param>
    /// <param name="edit">Changes the keys and tensors last (refusal fixtures).</param>
    /// <param name="headDim">The attention heads' width (128: what ggml_metal's step attention takes).</param>
    public static string WriteDFlash(string path, int blockSize = 4, int hidden = Hidden, int layers = 1, int slidingWindow = 4096,
        bool dflash2 = false, GgmlType codebookType = GgmlType.F32, bool kQuantProjections = false, int convTaps = 2,
        bool dspark = false, float yarnFactor = 0f, int yarnOriginalContext = 0, int[] targetLayers = null, bool ownEmbedding = false,
        bool causal = false, DFlashLayout perLayer = null, System.Action<List<Kv>, List<Tensor>> edit = null, int vocab = Vocab, int headDim = 64)
    {
        // The target's head rows: the selector's codebooks and the Markov head span them, the mask token sits below its vocabulary.
        int Vocab = vocab;
        const int heads = 4, kvHeads = 2, ffn = 512;
        const int convGroup = 16, selectorRank = 32, selectorTopK = 8, markovRank = 32;
        int Hidden = hidden;
        int[] taps = targetLayers ?? new[] { 2, 5, 7 };
        var kv = new List<Kv>
        {
            new Str { Key = "general.architecture", V = "dflash" },
            new U32 { Key = "dflash.block_count", V = (uint)layers },
            new U32 { Key = "dflash.embedding_length", V = (uint)Hidden },
            new U32 { Key = "dflash.feed_forward_length", V = ffn },
            new U32 { Key = "dflash.attention.head_count", V = heads },
            new U32 { Key = "dflash.attention.head_count_kv", V = kvHeads },
            new U32 { Key = "dflash.attention.key_length", V = (uint)headDim },
            new U32 { Key = "dflash.attention.value_length", V = (uint)headDim },
            new F32 { Key = "dflash.rope.freq_base", V = 1e7f },
            new F32 { Key = "dflash.attention.layer_norm_rms_epsilon", V = 1e-6f },
            new U32 { Key = "dflash.block_size", V = (uint)blockSize },
            new I32Arr { Key = "dflash.target_layers", V = taps },
            new U32 { Key = "dflash.attention.sliding_window", V = (uint)slidingWindow },
            new U32 { Key = "tokenizer.ggml.mask_token_id", V = (uint)Vocab - 3 },
        };
        // A full-attention drafter carries no window key (the default layout's keys keep their order: fixtures pin its bytes).
        if (slidingWindow <= 0)
            kv.RemoveAll(k => k.Key == "dflash.attention.sliding_window");
        if (yarnFactor > 1f)
        {
            kv.Add(new Str { Key = "dflash.rope.scaling.type", V = "yarn" });
            kv.Add(new F32 { Key = "dflash.rope.scaling.factor", V = yarnFactor });
            kv.Add(new U32 { Key = "dflash.rope.scaling.original_context_length", V = (uint)yarnOriginalContext });
        }
        if (dspark || causal)
            kv.Add(new Bool { Key = "dflash.attention.causal", V = true });
        if (perLayer != null)
        {
            if (perLayer.Causal != null) kv.Add(new BoolArr { Key = "dflash.attention.causal", V = perLayer.Causal });
            if (perLayer.Sliding != null) kv.Add(new BoolArr { Key = "dflash.attention.sliding_window_pattern", V = perLayer.Sliding });
            if (perLayer.RopeSections != null) kv.Add(new I32Arr { Key = "dflash.rope.dimension_sections", V = perLayer.RopeSections });
            if (perLayer.ContextLength > 0) kv.Add(new U32 { Key = "dflash.context_length", V = (uint)perLayer.ContextLength });
            if (perLayer.EmbeddingScale > 0f) kv.Add(new F32 { Key = "dflash.embedding_scale", V = perLayer.EmbeddingScale });
            if (perLayer.MaskSlots) kv.Add(new Bool { Key = "dflash.sample_from_anchor", V = false });
        }
        if (dspark)
            kv.Add(new Bool { Key = "dflash.sample_from_anchor", V = false });
        if (dflash2)
        {
            kv.Add(new U32 { Key = "dflash.conv_kernel_size", V = (uint)convTaps });
            kv.Add(new U32 { Key = "dflash.conv_group_size", V = convGroup });
            kv.Add(new U32 { Key = "dflash.selector_rank", V = selectorRank });
            kv.Add(new U32 { Key = "dflash.selector_top_k", V = selectorTopK });
            kv.Add(new F32 { Key = "dflash.logit_scale", V = 0.5f });
            kv.Add(new F32 { Key = "dflash.final_logit_softcapping", V = 30f });
        }
        float S(int inDim) => 1.5f / System.MathF.Sqrt(inDim);
        Tensor Typed(Tensor tensor, GgmlType type)
        {
            if (kQuantProjections) tensor.Type = type;
            return tensor;
        }
        var t = new List<Tensor>
        {
            Typed(Gen("fc.weight", S(taps.Length * Hidden), taps.Length * Hidden, Hidden), GgmlType.Q4_K),
            GenAround("enc.output_norm.weight", 1f, 0.1f, Hidden),
            GenAround("output_norm.weight", 1f, 0.1f, Hidden),
        };
        for (int l = 0; l < layers; l++)
        {
            string p = $"blk.{l}.";
            t.Add(GenAround(p + "attn_norm.weight", 1f, 0.1f, Hidden));
            t.Add(Gen(p + "attn_q.weight", S(Hidden), Hidden, heads * headDim));
            t.Add(Typed(Gen(p + "attn_k.weight", S(Hidden), Hidden, kvHeads * headDim), GgmlType.Q4_K));
            t.Add(Typed(Gen(p + "attn_v.weight", S(Hidden), Hidden, kvHeads * headDim), GgmlType.Q6_K));
            t.Add(Gen(p + "attn_output.weight", 0.25f * S(heads * headDim), heads * headDim, Hidden));
            t.Add(GenAround(p + "attn_q_norm.weight", 1f, 0.1f, headDim));
            t.Add(GenAround(p + "attn_k_norm.weight", 1f, 0.1f, headDim));
            t.Add(GenAround(p + "ffn_norm.weight", 1f, 0.1f, Hidden));
            t.Add(Gen(p + "ffn_gate.weight", S(Hidden), Hidden, ffn));
            t.Add(Gen(p + "ffn_up.weight", S(Hidden), Hidden, ffn));
            t.Add(Gen(p + "ffn_down.weight", 0.25f * S(ffn), ffn, Hidden));
            // Sinks near the scores' scale, so they take a visible share of each row's mass.
            if (dspark) t.Add(GenAround(p + "attn_sinks.weight", 0.5f, 1f, heads));
            if (!dflash2) continue;
            // The static kernel near the identity's scale, each token's delta a small correction to it.
            foreach (string part in new[] { "attn", "ffn" })
            {
                t.Add(GenAround(p + part + "_conv_base", 0.5f, 0.2f, Hidden, convTaps, 2));
                t.Add(Gen(p + part + "_conv_proj.weight", 0.2f * S(Hidden), Hidden, 2 * convTaps * (Hidden / convGroup)));
            }
        }
        if (dspark)
        {
            Tensor w1 = Gen("markov_w1.weight", 1f, markovRank, Vocab);
            w1.Type = GgmlType.BF16;
            t.Add(w1);
            // A bias the size of the head's logits, so the chain moves the drafts; w2 quantized with a per-tensor scale.
            Tensor w2 = Gen("markov_w2.weight", 2f * S(markovRank), markovRank, Vocab);
            w2.Type = GgmlType.Q8_0;
            t.Add(w2);
            t.Add(GenAround("markov_w2.scale", 1.25f, 0f, 1));
        }
        if (ownEmbedding)
        {
            Tensor embedding = Gen("token_embd.weight", 1f, Hidden, Vocab);
            embedding.Type = GgmlType.BF16;
            t.Add(embedding);
        }
        if (dflash2)
        {
            t.Add(Gen("selector_hidden.weight", S(Hidden), Hidden, selectorRank));
            foreach (string table in new[] { "selector_predecessor.weight", "selector_successor.weight" })
            {
                Tensor codebook = Gen(table, 1f, selectorRank, Vocab);
                codebook.Type = codebookType;
                t.Add(codebook);
            }
        }
        edit?.Invoke(kv, t);
        SyntheticGguf.Write(path, kv, t);
        return path;
    }

    /// <summary>The per-layer header keys of Magnitude's DFlash exports (<see cref="WriteDFlash"/>).</summary>
    public sealed class DFlashLayout
    {
        /// <summary>dflash.attention.causal, one entry per draft layer.</summary>
        public bool[] Causal { get; init; }
        /// <summary>dflash.attention.sliding_window_pattern; false = a full-attention layer.</summary>
        public bool[] Sliding { get; init; }
        /// <summary>dflash.rope.dimension_sections ([head_dim / 2, 0, 0, 0] for Qwen3.5's drafters).</summary>
        public int[] RopeSections { get; init; }
        /// <summary>dflash.context_length (0: none).</summary>
        public int ContextLength { get; init; }
        /// <summary>dflash.embedding_scale (0: none).</summary>
        public float EmbeddingScale { get; init; }
        /// <summary>dflash.sample_from_anchor = false.</summary>
        public bool MaskSlots { get; init; }

        /// <summary>Qwen3.5-4B's DFlash drafter's shape over <paramref name="layers"/> layers: causal sliding layers and a
        /// bidirectional global last layer, one text rotary axis over the 64-wide heads, a 40960-token training context.</summary>
        public static DFlashLayout Qwen35(int layers)
        {
            var causal = new bool[layers];
            for (int l = 0; l < layers - 1; l++) causal[l] = true;
            return new DFlashLayout
            {
                Causal = causal, Sliding = (bool[])causal.Clone(), RopeSections = new[] { 32, 0, 0, 0 }, ContextLength = 40960, MaskSlots = true,
            };
        }
    }
}
