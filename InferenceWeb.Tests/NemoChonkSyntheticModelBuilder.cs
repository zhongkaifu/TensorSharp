// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

/// <summary>
/// A small Mistral 5 checkpoint (GGUF <c>nemochonk</c>) with the real one's tensor names, shapes (ne0 first) and metadata keys and kinds
/// (llama.cpp's src/models/nemochonk.cpp and conversion/nemochonk.py): three residual streams, gated delta products of three updates a token,
/// position-free multi-query attention with a lightning indexer, dense, absent and routed feed-forwards in one stack, the routed experts in
/// a latent space, and optionally the MTP block, in the file or as a head of its own (<see cref="WriteHead"/>).
/// <para>
/// llama.cpp loads the default dims (it asks for a state of 128, values of 64 and four conv taps). A prompt of ~20 tokens reaches every
/// mechanism: the indexer's top-k (8) selects from position 8, the up projections pass the activation's bound (16) on some values and not on
/// others, and the selection bias changes some routes. Weights depend only on their names and <see cref="Seed"/>.
/// </para>
/// </summary>
internal sealed class NemoChonkSyntheticModelBuilder
{
    public int Hidden { get; init; } = 64;
    public int Streams { get; init; } = 3;
    /// <summary>The attention layers' query heads and their width (one key/value head).</summary>
    public int Heads { get; init; } = 4;
    public int HeadDim { get; init; } = 32;
    public int IndexerHeads { get; init; } = 2;
    public int IndexerDim { get; init; } = 32;
    public int IndexerTopK { get; init; } = 8;
    /// <summary>The delta products' heads, the widths of a head's keys and values, the updates a token and the conv's taps.</summary>
    public int ProductHeads { get; init; } = 2;
    public int KeyDim { get; init; } = 128;
    public int ValueDim { get; init; } = 64;
    public int Updates { get; init; } = 3;
    public int ConvKernel { get; init; } = 4;
    /// <summary><c>ssm.decay_min</c>; 0 leaves the key out, as the published checkpoint does.</summary>
    public float DecayMin { get; init; }
    public int Latent { get; init; } = 32;
    public int Experts { get; init; } = 8;
    public int ExpertsUsed { get; init; } = 3;
    public int ExpertFf { get; init; } = 64;
    public int DenseFf { get; init; } = 128;
    public float ExpertWeightsScale { get; init; } = 3.16f;
    /// <summary><c>router_bias_space</c>: the bias joins the sigmoids ("score") or the logits ("logit").</summary>
    public string BiasSpace { get; init; } = "score";
    public int Vocab { get; init; } = 64;
    public float RmsEps { get; init; } = 1e-5f;
    public float NormEps { get; init; } = 1e-6f;
    public uint ContextLength { get; init; } = 8192;

    /// <summary>The trunk, one word a layer: its mixer (p: delta product, a: attention) and its feed-forward (d: dense, m: experts, -: none).</summary>
    public string Layout { get; init; } = "pd p- am pm am p- pm pd";
    /// <summary>The trunk's file also holds the MTP block.</summary>
    public bool Mtp { get; init; }
    /// <summary>The MTP block has the norm its experts read the block's input through (llama.cpp takes a head without it).</summary>
    public bool MtpRoutedNorm { get; init; } = true;

    /// <summary>The type of the large matrices (projections, dense and shared feed-forwards) and of the expert stacks.</summary>
    public GgmlType WeightType { get; init; } = GgmlType.F32;
    public GgmlType ExpertType { get; init; } = GgmlType.F16;
    public int Seed { get; init; }

    /// <summary>Every expert and every cell is picked, so the logits follow a product's rounding smoothly: for tests that compare greedy streams on
    /// ggml_vulkan, ggml_metal and ggml_cuda. Products of several rows round their operands to half precision on the first two (cooperative matrices; on
    /// Metal those of more than 8 rows of routed experts and of more than 16 rows of any matrix, ggml's kernels like TensorSharp's), and on ggml_cuda
    /// they sum in another order than a lone row's, as the GPU's generation has them, and these random checkpoints make a thousandfold of that: a near-tied expert or cell then goes the other way, and the stream with it. Which experts and cells a step
    /// picks is the business of the tests against <see cref="NemoChonkReference"/>, over tokens that decide it.</summary>
    public bool EveryPick
    {
        init
        {
            if (value) (ExpertsUsed, IndexerTopK) = (Experts, 256);
        }
    }

    public uint Bos { get; init; } = 1;
    public uint Eos { get; init; } = 2;

    private string[] Kinds => Layout.Split(' ', StringSplitOptions.RemoveEmptyEntries);
    public int Layers => Kinds.Length;
    public bool IsAttention(int l) => l >= Layers || Kinds[l][0] == 'a';
    /// <summary>'d', 'm' or '-'.</summary>
    public char FeedForward(int l) => l >= Layers ? 'm' : Kinds[l][1];
    public int Inner => ProductHeads * ValueDim;
    public int Channels => ProductHeads * (KeyDim + Updates * (KeyDim + ValueDim));

    /// <summary>The trunk's tensors, then the MTP block's where the file has it.</summary>
    public List<Tensor> Tensors()
    {
        var t = new List<Tensor>
        {
            G("token_embd.weight", 1f, Hidden, Vocab), GA("output_norm.weight", 1f, 0.1f, Hidden), G("output.weight", 0.5f, Hidden, Vocab),
            GA("hc_head_read.weight", 0.5f, 0.2f, Streams),
        };
        for (int l = 0; l < Layers; l++) Block(t, l);
        if (Mtp) Block(t, Layers);
        return t;
    }

    /// <summary>The tensors of a head's own file: the MTP block, and the trunk's embedding and output matrices again.</summary>
    public List<Tensor> HeadTensors()
    {
        var t = new List<Tensor> { G("token_embd.weight", 1f, Hidden, Vocab), G("output.weight", 0.5f, Hidden, Vocab) };
        Block(t, Layers);
        return t;
    }

    private void Block(List<Tensor> t, int l)
    {
        string p = $"blk.{l}.";
        bool draft = l >= Layers;
        int H = Hidden;
        t.Add(GA(p + "attn_norm.weight", 1f, 0.1f, H));
        if (draft)
        {
            t.Add(W(p + "nextn.eh_proj.weight", 0.15f, 2 * H, H));
            t.Add(GA(p + "nextn.enorm.weight", 1f, 0.1f, H));
            t.Add(GA(p + "nextn.hnorm.weight", 1f, 0.1f, H));
            t.Add(GA(p + "nextn.shared_head_norm.weight", 1f, 0.1f, H));
        }
        else Site(t, p + "hc_attn");
        if (IsAttention(l))
        {
            t.Add(W(p + "attn_q.weight", 0.3f, H, Heads * HeadDim));
            t.Add(W(p + "attn_k.weight", 0.3f, H, HeadDim));
            t.Add(W(p + "attn_v.weight", 0.3f, H, HeadDim));
            t.Add(W(p + "attn_output.weight", 0.2f, Heads * HeadDim, H));
            t.Add(W(p + "indexer.attn_k.weight", 0.3f, H, IndexerDim));
            t.Add(W(p + "indexer.attn_q_b.weight", 0.3f, H, IndexerHeads * IndexerDim));
            t.Add(GA(p + "indexer.k_norm.weight", 1f, 0.2f, IndexerDim));
            t.Add(G(p + "indexer.k_norm.bias", 0.2f, IndexerDim));
            t.Add(GA(p + "indexer.q_norm.weight", 1f, 0.2f, H));
            t.Add(G(p + "indexer.q_norm.bias", 0.2f, H));
            t.Add(G(p + "indexer.proj.weight", 0.3f, H, IndexerHeads));
        }
        else
        {
            int heads = ProductHeads;
            t.Add(W(p + "attn_q.weight", 0.3f, H, heads * KeyDim));
            t.Add(W(p + "attn_k.weight", 0.3f, H, heads * KeyDim * Updates));
            t.Add(W(p + "attn_v.weight", 0.3f, H, heads * ValueDim * Updates));
            t.Add(W(p + "attn_gate.weight", 0.3f, H, Inner));
            t.Add(W(p + "attn_output.weight", 0.2f, Inner, H));
            t.Add(G(p + "ssm_conv1d.weight", 0.6f, ConvKernel, Channels));
            t.Add(W(p + "ssm_alpha.weight", 0.2f, H, heads));
            t.Add(W(p + "ssm_beta.weight", 0.3f, H, heads * Updates));
            t.Add(GA(p + "ssm_a.weight", -0.6f, 0.2f, heads));
            t.Add(GA(p + "ssm_dt.bias", -1f, 0.5f, heads));
            t.Add(GA(p + "ssm_norm.weight", 1f, 0.2f, Inner));
        }
        char ffn = FeedForward(l);
        if (ffn == '-') return;
        t.Add(GA(p + "ffn_norm.weight", 1f, 0.1f, H));
        if (!draft) Site(t, p + "hc_ffn");
        // The up projections' values pass the activation's bound (16) now and then; its square makes the down projections small.
        if (ffn == 'd')
        {
            t.Add(W(p + "ffn_up.weight", 1.5f, H, DenseFf));
            t.Add(W(p + "ffn_down.weight", 0.004f, DenseFf, H));
            return;
        }
        if (!draft) t.Add(GA(p + "hc_moe_read.weight", 0.5f, 0.2f, Streams));
        if (!draft || MtpRoutedNorm) t.Add(GA(p + "ffn_pre_exp_norm.weight", 1f, 0.1f, H));
        t.Add(G(p + "ffn_gate_inp.weight", 0.3f, H, Experts));
        t.Add(G(p + "exp_probs_b.bias", 0.15f, Experts));
        t.Add(W(p + "ffn_latent_down.weight", 0.3f, H, Latent));
        t.Add(W(p + "ffn_latent_up.weight", 0.2f, Latent, H));
        t.Add(GA(p + "ffn_routed_norm.weight", 1f, 0.1f, Latent));
        t.Add(E(p + "ffn_up_exps.weight", 1f, Latent, ExpertFf, Experts));
        t.Add(E(p + "ffn_down_exps.weight", 0.02f, ExpertFf, Latent, Experts));
        t.Add(W(p + "ffn_up_shexp.weight", 1.2f, H, ExpertFf));
        t.Add(W(p + "ffn_down_shexp.weight", 0.004f, ExpertFf, H));
    }

    /// <summary>A block's read, write and diagonal mix of the streams.</summary>
    private void Site(List<Tensor> t, string site)
    {
        t.Add(GA(site + "_read.weight", 0.5f, 0.2f, Streams));
        t.Add(GA(site + "_write.weight", 0.6f, 0.2f, Streams));
        Tensor diagonal = GA(site + "_mix.weight", 0.9f, 0.05f, Streams, Streams);
        for (int i = 0; i < diagonal.Data.Length; i++)
            if (i % (Streams + 1) != 0) diagonal.Data[i] = 0f;
        t.Add(diagonal);
    }

    private Tensor G(string name, float scale, params int[] dims) => Named(Gen(Salted(name), scale, dims), name);
    private Tensor GA(string name, float center, float scale, params int[] dims) => Named(GenAround(Salted(name), center, scale, dims), name);
    private string Salted(string name) => Seed == 0 ? name : $"{name}#seed{Seed}";
    private static Tensor Named(Tensor tensor, string name)
    {
        tensor.Name = name;
        return tensor;
    }

    private Tensor W(string name, float scale, params int[] dims) => Typed(name, WeightType, scale, dims);
    private Tensor E(string name, float scale, params int[] dims) => Typed(name, ExpertType, scale, dims);

    private Tensor Typed(string name, GgmlType type, float scale, int[] dims)
    {
        if (type is not (GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.Q8_0)) return Named(Blocks(Salted(name), type, scale, dims), name);
        Tensor t = G(name, scale, dims);
        t.Type = type;
        if (type == GgmlType.F16) t.Data = Array.ConvertAll(t.Data, v => (float)(Half)v);
        return t;
    }

    /// <summary>The metadata, keyed and typed as the converter writes the published checkpoint.</summary>
    public List<Kv> Metadata(bool mtp)
    {
        const string a = "nemochonk";
        int blocks = Layers + (mtp ? 1 : 0);
        int[] PerBlock(Func<int, int> value) => Enumerable.Range(0, blocks).Select(value).ToArray();
        var kv = new List<Kv>
        {
            new Str { Key = "general.architecture", V = a },
            new U32 { Key = $"{a}.block_count", V = (uint)blocks },
            new U32 { Key = $"{a}.context_length", V = ContextLength },
            new U32 { Key = $"{a}.embedding_length", V = (uint)Hidden },
            new I32Arr { Key = $"{a}.feed_forward_length", V = PerBlock(l => FeedForward(l) == 'd' ? DenseFf : 0) },
            new U32 { Key = $"{a}.attention.head_count", V = (uint)Heads },
            new I32Arr { Key = $"{a}.attention.head_count_kv", V = PerBlock(l => IsAttention(l) ? 1 : 0) },
            new F32 { Key = $"{a}.rope.freq_base", V = 10000f },
            new F32 { Key = $"{a}.attention.layer_norm_rms_epsilon", V = RmsEps },
            new U32 { Key = $"{a}.attention.key_length", V = (uint)HeadDim },
            new U32 { Key = $"{a}.attention.value_length", V = (uint)HeadDim },
            new U32 { Key = $"{a}.expert_count", V = (uint)Experts },
            new U32 { Key = $"{a}.expert_used_count", V = (uint)ExpertsUsed },
            new U32 { Key = $"{a}.expert_shared_count", V = 1 },
            new I32Arr { Key = $"{a}.expert_feed_forward_length", V = PerBlock(l => FeedForward(l) == 'm' ? ExpertFf : 0) },
            new F32 { Key = $"{a}.expert_weights_scale", V = ExpertWeightsScale },
            new Bool { Key = $"{a}.expert_weights_norm", V = true },
            new U32 { Key = $"{a}.expert_gating_func", V = 2 },
            new U32 { Key = $"{a}.moe_latent_size", V = (uint)Latent },
            new U32 { Key = $"{a}.attention.indexer.head_count", V = (uint)IndexerHeads },
            new U32 { Key = $"{a}.attention.indexer.key_length", V = (uint)IndexerDim },
            new U32 { Key = $"{a}.attention.indexer.top_k", V = (uint)IndexerTopK },
            new F32 { Key = $"{a}.attention.layer_norm_epsilon", V = NormEps },
            new U32 { Key = $"{a}.ssm.conv_kernel", V = (uint)ConvKernel },
            new U32 { Key = $"{a}.ssm.group_count", V = (uint)ProductHeads },
            new U32 { Key = $"{a}.ssm.state_size", V = (uint)KeyDim },
            new U32 { Key = $"{a}.ssm.time_step_rank", V = (uint)ProductHeads },
            new U32 { Key = $"{a}.ssm.inner_size", V = (uint)Inner },
            new Str { Key = $"{a}.router_bias_space", V = BiasSpace },
            new U32 { Key = $"{a}.hyper_connection.count", V = (uint)Streams },
            new U32 { Key = $"{a}.vocab_size", V = (uint)Vocab },
        };
        if (DecayMin != 0) kv.Add(new F32 { Key = $"{a}.ssm.decay_min", V = DecayMin });
        if (mtp) kv.Add(new U32 { Key = $"{a}.nextn_predict_layers", V = 1 });
        AddByteTokenizer(kv, Vocab, Bos, Eos);
        return kv;
    }

    public string Write(string path)
    {
        SyntheticGguf.Write(path, Metadata(Mtp), Tensors());
        return path;
    }

    /// <summary>The MTP block as a GGUF of its own (<c>--draft-model</c>), as the published one ships.</summary>
    public string WriteHead(string path)
    {
        SyntheticGguf.Write(path, Metadata(mtp: true), HeadTensors());
        return path;
    }
}
