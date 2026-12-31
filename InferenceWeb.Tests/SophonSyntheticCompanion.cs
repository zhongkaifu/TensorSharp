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
using System.Text;
using System.Text.Json;
using T = InferenceWeb.Tests.MiniMaxH3ImageFixture.T;

namespace InferenceWeb.Tests;

/// <summary>
/// Sophon-Realtime's files at toy sizes, in the published tree: a thinker (GGUF <c>qwen3</c>, 64 wide, with the control tokens
/// its prompts use), the ear, the talker with its code predictor, the codec and two voices (safetensors, the real files' names,
/// types and layouts). What the code fixes stays real: the talker's 3,072 codes and the text table's 151,936 rows, 16 codebooks
/// of 2,048, 1,920 samples a frame, heads of 64 (ear, codec) and 128 (predictor). Values depend on the tensor's name alone.
/// </summary>
public class SophonSyntheticCompanion : IDisposable
{
    internal const int Hidden = DenseDecoderSyntheticModelBuilder.Hidden;

    private const int F32 = MiniMaxH3ImageFixture.F32, BF16 = MiniMaxH3ImageFixture.BF16;
    private const int EarWidth = 128, EarChannels = 8, EarMlp = 192, EarMid = 96, Ffn = 96, Layers = 2;
    private const int Entry = 8, Latent = 32, CodecWidth = 64, Codes = 2048;
    private const int VoiceChannels = 32, VoiceGate = 8, VoiceFeatures = 48;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-sophon-" + Guid.NewGuid().ToString("N"));

    private const int SightWidth = 128, SightMlp = 192, SightGrid = 4;

    private static readonly string[] s_controls = { "<|audio|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    private static readonly string[] s_pictures = { "<|vision_start|>", "<|image_pad|>", "<|vision_end|>" };

    public SophonSyntheticCompanion() : this(v2: false)
    {
    }

    /// <param name="v2">The files of the second release: a Qwen 3.5 thinker (GGUF <c>qwen35</c>), and the talker's own vocabulary in place of voices.</param>
    private protected SophonSyntheticCompanion(bool v2)
    {
        foreach (string folder in new[] { "ear", "voices", "talker/speech_tokenizer" }) Directory.CreateDirectory(Path.Combine(_dir, folder));
        string thinker = Path.Combine(_dir, "thinker.gguf");
        Thinker = !v2 ? new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3", PreTokenizer = "qwen2", IncludeQkNorms = true, KeyLength = 64, ControlTokens = s_controls,
        }.Write(thinker) : new Qwen35DenseSyntheticModelBuilder
        {
            Width = Hidden, Ff = Ffn, UntiedOutput = true, ControlTokens = [.. s_pictures, .. s_controls], ContextLength = 8192, Tags = new[] { "duplexjev", "speech-to-decision" },
            NextNIsMissing = true,
            // It writes ASCII, with a mark now and then: words, for whoever cuts them into clauses.
            Transform = (name, values) => name != "output.weight" ? null
                : values.Select((value, i) => i / Hidden is >= ' ' and < 127 or '\n' ? value * (i / Hidden is ' ' or ',' or '.' ? 1.5f : 1) : 0).ToArray(),
        }.Write(thinker);
        Ear = Path.Combine(_dir, "ear", "ear.safetensors");
        MiniMaxH3ImageFixture.WriteSafetensors(Ear, EarTensors());
        MiniMaxH3ImageFixture.WriteSafetensors(Path.Combine(_dir, "talker", "model.safetensors"), TalkerTensors());
        File.WriteAllText(Path.Combine(_dir, "talker", "config.json"), $$"""
            {"talker_config": {"num_hidden_layers": {{Layers}}, "max_position_embeddings": 32768, "hidden_size": {{Hidden}},
             "intermediate_size": {{Ffn}}, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "rms_norm_eps": 1e-06,
             "rope_theta": 1000000, "vocab_size": 3072}
            }
            """);
        MiniMaxH3ImageFixture.WriteSafetensors(Path.Combine(_dir, "talker", "speech_tokenizer", "model.safetensors"), CodecTensors());
        if (v2)
        {
            File.WriteAllText(Path.Combine(_dir, "talker", "vocab.json"),
                JsonSerializer.Serialize(SyntheticGguf.ByteTokens(256).Select((token, id) => (token, id)).ToDictionary(t => t.token, t => t.id)));
            File.WriteAllText(Path.Combine(_dir, "talker", "merges.txt"), "#version: 0.2\n");
            Directory.CreateDirectory(Path.Combine(_dir, "vision"));
            MiniMaxH3ImageFixture.WriteSafetensors(Path.Combine(_dir, "vision", "visual.safetensors"), PictureTensors());
            return;
        }
        foreach (string voice in new[] { "chelsie_zh", "chelsie_en", "brand_en" })
            WriteNpy(Path.Combine(_dir, "voices", voice + ".npy"), Values("voices/" + voice, Hidden, 0.8f));
    }

    /// <summary>The thinker's GGUF.</summary>
    internal string Thinker { get; }

    /// <summary>The ear's file; the talker, the codec and the voices lie beside its folder.</summary>
    internal string Ear { get; }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>A clip of speech-like sound (a few drifting tones), 16 kHz.</summary>
    internal static float[] Clip(double seconds, int seed = 7) => Clip(seconds, seed, 16000);

    internal static float[] Clip(double seconds, int seed, int rate)
    {
        var rng = new Random(seed);
        double[] tones = Enumerable.Range(0, 5).Select(_ => 120 + 2400 * rng.NextDouble()).ToArray();
        var samples = new float[(int)(seconds * rate)];
        for (int i = 0; i < samples.Length; i++)
        {
            double t = i / (double)rate, v = 0.01 * (rng.NextDouble() - 0.5);
            for (int k = 0; k < tones.Length; k++) v += Math.Sin(2 * Math.PI * tones[k] * t * (1 + 0.02 * Math.Sin(3 * t + k))) * (0.5 + 0.5 * Math.Sin(7 * t + 2 * k)) / 12;
            samples[i] = (float)v;
        }
        return samples;
    }

    // ================================================================ tensors (shapes innermost first)

    private static List<T> EarTensors()
    {
        var t = new List<T>();
        const string tower = "audio_tower.", projector = "multi_modal_projector.";
        Bias(t, tower + "conv2d1.bias", BF16, EarChannels);
        t.Add(Gen(tower + "conv2d1.weight", BF16, 0.6f, 0, 3, 3, 1, EarChannels));
        foreach (int c in new[] { 2, 3 })
        {
            Bias(t, $"{tower}conv2d{c}.bias", BF16, EarChannels);
            t.Add(Gen($"{tower}conv2d{c}.weight", BF16, 0.25f, 0, 3, 3, EarChannels, EarChannels));
        }
        Matrix(t, tower + "conv_out.weight", BF16, EarChannels * 16, EarWidth);
        for (int l = 0; l < Layers; l++)
        {
            string p = $"{tower}layers.{l}.";
            foreach (string norm in new[] { "self_attn_layer_norm", "final_layer_norm" })
            {
                Norm(t, p + norm + ".weight", BF16, EarWidth);
                Bias(t, p + norm + ".bias", BF16, EarWidth);
            }
            foreach (string m in new[] { "q_proj", "k_proj", "v_proj", "out_proj" })
            {
                Matrix(t, $"{p}self_attn.{m}.weight", BF16, EarWidth, EarWidth);
                Bias(t, $"{p}self_attn.{m}.bias", BF16, EarWidth);
            }
            Matrix(t, p + "fc1.weight", BF16, EarWidth, EarMlp);
            Bias(t, p + "fc1.bias", BF16, EarMlp);
            Matrix(t, p + "fc2.weight", BF16, EarMlp, EarWidth);
            Bias(t, p + "fc2.bias", BF16, EarWidth);
        }
        Norm(t, tower + "ln_post.weight", BF16, EarWidth);
        Bias(t, tower + "ln_post.bias", BF16, EarWidth);
        Norm(t, projector + "ln_pre.weight", BF16, 2 * EarWidth);
        Matrix(t, projector + "linear_1.weight", BF16, 2 * EarWidth, 2 * EarMid);
        Norm(t, projector + "ln_mid.weight", BF16, EarMid);
        Matrix(t, projector + "linear_2.weight", BF16, EarMid, Hidden);
        return t;
    }

    private static List<T> TalkerTensors()
    {
        var t = new List<T>();
        void Decoder(string prefix, int width, int queries, int keys, int head)
        {
            for (int l = 0; l < Layers; l++)
            {
                string p = $"{prefix}layers.{l}.";
                Norm(t, p + "input_layernorm.weight", BF16, width);
                Norm(t, p + "post_attention_layernorm.weight", BF16, width);
                Norm(t, p + "self_attn.q_norm.weight", BF16, head);
                Norm(t, p + "self_attn.k_norm.weight", BF16, head);
                Matrix(t, p + "self_attn.q_proj.weight", BF16, width, queries);
                Matrix(t, p + "self_attn.k_proj.weight", BF16, width, keys);
                Matrix(t, p + "self_attn.v_proj.weight", BF16, width, keys);
                Matrix(t, p + "self_attn.o_proj.weight", BF16, queries, width);
                Matrix(t, p + "mlp.gate_proj.weight", BF16, width, Ffn);
                Matrix(t, p + "mlp.up_proj.weight", BF16, width, Ffn);
                Matrix(t, p + "mlp.down_proj.weight", BF16, Ffn, width);
            }
            Norm(t, prefix + "norm.weight", BF16, width);
        }
        Decoder("talker.model.", Hidden, queries: 128, keys: 64, head: 64);
        t.Add(Gen("talker.model.codec_embedding.weight", BF16, 0.5f, 0, Hidden, 3072));
        Matrix(t, "talker.codec_head.weight", BF16, Hidden, 3072);
        t.Add(Gen("talker.model.text_embedding.weight", BF16, 0.5f, 0, Hidden, 151936));
        foreach (int layer in new[] { 1, 2 })
        {
            Matrix(t, $"talker.text_projection.linear_fc{layer}.weight", BF16, Hidden, Hidden);
            Bias(t, $"talker.text_projection.linear_fc{layer}.bias", BF16, Hidden);
        }
        const string predictor = "talker.code_predictor.";
        Decoder(predictor + "model.", Hidden, queries: 256, keys: 128, head: 128);
        Matrix(t, predictor + "small_to_mtp_projection.weight", BF16, Hidden, Hidden);
        Bias(t, predictor + "small_to_mtp_projection.bias", BF16, Hidden);
        for (int s = 0; s < 15; s++)
        {
            t.Add(Gen($"{predictor}model.codec_embedding.{s}.weight", BF16, 0.5f, 0, Hidden, Codes));
            Matrix(t, $"{predictor}lm_head.{s}.weight", BF16, Hidden, Codes);
        }
        VoiceEncoder(t);
        return t;
    }

    private static List<T> PictureTensors()
    {
        var t = new List<T>();
        const string p = "model.visual.";
        void Layer(string name, int from, int to)
        {
            Matrix(t, p + name + ".weight", BF16, from, to);
            Bias(t, p + name + ".bias", BF16, to);
        }
        void LayerNorm(string name)
        {
            Norm(t, p + name + ".weight", BF16, SightWidth);
            Bias(t, p + name + ".bias", BF16, SightWidth);
        }
        t.Add(Gen(p + "patch_embed.proj.weight", BF16, 0.05f, 0, 16, 16, 2, 3, SightWidth));
        Bias(t, p + "patch_embed.proj.bias", BF16, SightWidth);
        t.Add(Gen(p + "pos_embed.weight", BF16, 0.3f, 0, SightWidth, SightGrid * SightGrid));
        for (int l = 0; l < Layers; l++)
        {
            LayerNorm($"blocks.{l}.norm1");
            LayerNorm($"blocks.{l}.norm2");
            Layer($"blocks.{l}.attn.qkv", SightWidth, 3 * SightWidth);
            Layer($"blocks.{l}.attn.proj", SightWidth, SightWidth);
            Layer($"blocks.{l}.mlp.linear_fc1", SightWidth, SightMlp);
            Layer($"blocks.{l}.mlp.linear_fc2", SightMlp, SightWidth);
        }
        LayerNorm("merger.norm");
        Layer("merger.linear_fc1", 4 * SightWidth, 4 * SightWidth);
        Layer("merger.linear_fc2", 4 * SightWidth, Hidden);
        return t;
    }

    private static void VoiceEncoder(List<T> t)
    {
        const string p = "speaker_encoder.";
        void Conv(string name, int taps, int from, int to, float gain = 1.7f)
        {
            t.Add(Gen(p + name + ".weight", BF16, gain / MathF.Sqrt(taps * from), 0, taps, from, to));
            Bias(t, p + name + ".bias", BF16, to);
        }
        Conv("blocks.0.conv", 5, 128, VoiceChannels, gain: 0.3f);
        for (int b = 1; b <= 3; b++)
        {
            Conv($"blocks.{b}.tdnn1.conv", 1, VoiceChannels, VoiceChannels);
            for (int i = 0; i < 7; i++) Conv($"blocks.{b}.res2net_block.blocks.{i}.conv", 3, VoiceChannels / 8, VoiceChannels / 8);
            Conv($"blocks.{b}.tdnn2.conv", 1, VoiceChannels, VoiceChannels);
            Conv($"blocks.{b}.se_block.conv1", 1, VoiceChannels, VoiceGate);
            Conv($"blocks.{b}.se_block.conv2", 1, VoiceGate, VoiceChannels);
        }
        Conv("mfa.conv", 1, 3 * VoiceChannels, VoiceFeatures);
        Conv("asp.tdnn.conv", 1, 3 * VoiceFeatures, VoiceGate);
        Conv("asp.conv", 1, VoiceGate, VoiceFeatures);
        Conv("fc", 1, 2 * VoiceFeatures, Hidden);
    }

    private static List<T> CodecTensors()
    {
        var t = new List<T>();
        const string p = "decoder.";
        void Conv(string name, int taps, int from, int to, float gain = 1)
        {
            t.Add(Gen(p + name + ".weight", F32, gain * 1.7f / MathF.Sqrt(taps * from), 0, taps, from, to));
            Bias(t, p + name + ".bias", F32, to);
        }
        void Transposed(string name, int taps, int from, int to)
        {
            t.Add(Gen(p + name + ".weight", F32, 1.7f / MathF.Sqrt(from), 0, taps, to, from));
            Bias(t, p + name + ".bias", F32, to);
        }
        void Snake(string name, int channels)
        {
            t.Add(Gen(p + name + ".alpha", F32, 0.5f, 0, channels));
            t.Add(Gen(p + name + ".beta", F32, 0.5f, 0.5f, channels));
        }
        foreach (string part in new[] { "rvq_first", "rvq_rest" })
        {
            t.Add(Gen($"{p}quantizer.{part}.output_proj.weight", F32, 0.6f, 0, 1, Entry, Latent));
            for (int c = 0; c < (part == "rvq_first" ? 1 : 15); c++)
            {
                string book = $"{p}quantizer.{part}.vq.layers.{c}._codebook.";
                t.Add(Gen(book + "embedding_sum", F32, part == "rvq_first" ? 6f : 2f, 0, Entry, Codes));
                t.Add(Gen(book + "cluster_usage", F32, 1f, 5f, Codes));
            }
        }
        Conv("pre_conv.conv", 3, Latent, Latent);
        Matrix(t, p + "pre_transformer.input_proj.weight", F32, Latent, CodecWidth);
        Bias(t, p + "pre_transformer.input_proj.bias", F32, CodecWidth);
        for (int l = 0; l < Layers; l++)
        {
            string layer = $"{p}pre_transformer.layers.{l}.";
            Norm(t, layer + "input_layernorm.weight", F32, CodecWidth);
            Norm(t, layer + "post_attention_layernorm.weight", F32, CodecWidth);
            t.Add(Gen(layer + "self_attn_layer_scale.scale", F32, 0.2f, 0.5f, CodecWidth));
            t.Add(Gen(layer + "mlp_layer_scale.scale", F32, 0.2f, 0.5f, CodecWidth));
            foreach (string m in new[] { "q_proj", "k_proj", "v_proj" }) Matrix(t, $"{layer}self_attn.{m}.weight", F32, CodecWidth, 128);
            Matrix(t, layer + "self_attn.o_proj.weight", F32, 128, CodecWidth);
            Matrix(t, layer + "mlp.gate_proj.weight", F32, CodecWidth, Ffn);
            Matrix(t, layer + "mlp.up_proj.weight", F32, CodecWidth, Ffn);
            Matrix(t, layer + "mlp.down_proj.weight", F32, Ffn, CodecWidth);
        }
        Norm(t, p + "pre_transformer.norm.weight", F32, CodecWidth);
        Matrix(t, p + "pre_transformer.output_proj.weight", F32, CodecWidth, Latent);
        Bias(t, p + "pre_transformer.output_proj.bias", F32, Latent);
        for (int u = 0; u < 2; u++)
        {
            string up = $"upsample.{u}.";
            Transposed(up + "0.conv", 2, Latent, Latent);
            t.Add(Gen($"{p}{up}1.dwconv.conv.weight", F32, 0.6f, 0, 7, 1, Latent));
            Bias(t, $"{p}{up}1.dwconv.conv.bias", F32, Latent);
            Norm(t, $"{p}{up}1.norm.weight", F32, Latent);
            Bias(t, $"{p}{up}1.norm.bias", F32, Latent);
            Matrix(t, $"{p}{up}1.pwconv1.weight", F32, Latent, 2 * Latent);
            Bias(t, $"{p}{up}1.pwconv1.bias", F32, 2 * Latent);
            Matrix(t, $"{p}{up}1.pwconv2.weight", F32, 2 * Latent, Latent);
            Bias(t, $"{p}{up}1.pwconv2.bias", F32, Latent);
            t.Add(Gen($"{p}{up}1.gamma", F32, 0.2f, 0.4f, Latent));
        }
        int channels = 64;
        Conv("decoder.0.conv", 7, Latent, channels);
        int[] rates = { 8, 5, 4, 3 };
        for (int r = 0; r < rates.Length; r++)
        {
            string block = $"decoder.{r + 1}.block.";
            Snake(block + "0", channels);
            Transposed(block + "1.conv", 2 * rates[r], channels, channels / 2);
            channels /= 2;
            for (int u = 2; u < 5; u++)
            {
                Snake($"{block}{u}.act1", channels);
                Conv($"{block}{u}.conv1.conv", 7, channels, channels);
                Snake($"{block}{u}.act2", channels);
                Conv($"{block}{u}.conv2.conv", 1, channels, channels, gain: 0.3f);
            }
        }
        Snake("decoder.5", channels);
        Conv("decoder.6.conv", 7, channels, 1, gain: 0.02f);
        return t;
    }

    private static void Matrix(List<T> t, string name, int type, int from, int to) => t.Add(Gen(name, type, 1.7f / MathF.Sqrt(from), 0, from, to));

    private static void Norm(List<T> t, string name, int type, int width) => t.Add(Gen(name, type, 0.2f, 1f, width));

    private static void Bias(List<T> t, string name, int type, int width) => t.Add(Gen(name, type, 0.05f, 0, width));

    private static T Gen(string name, int type, float scale, float offset, params long[] shape)
        => new(name, shape, type, Values(name, shape.Aggregate(1L, (a, b) => a * b), scale, offset));

    /// <summary>Uniform values in offset ± scale, from a generator seeded by the name.</summary>
    private static float[] Values(string name, long count, float scale, float offset = 0)
    {
        uint state = 0x811c9dc5;
        foreach (byte b in Encoding.UTF8.GetBytes(name)) state = unchecked((state ^ b) * 0x01000193);
        var values = new float[count];
        for (long i = 0; i < count; i++)
        {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            values[i] = offset + scale * ((state & 0xFFFFFF) / 8388608f - 1f);
        }
        return values;
    }

    internal static void WriteNpy(string path, float[] values)
    {
        string header = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({values.Length},), }}";
        header += new string(' ', 63 - (10 + header.Length) % 64) + "\n";
        using var stream = File.Create(path);
        stream.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0 });
        stream.Write(BitConverter.GetBytes((ushort)header.Length));
        stream.Write(Encoding.ASCII.GetBytes(header));
        stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
    }
}

/// <summary>Sophon-Realtime v2's files at the same sizes.</summary>
public sealed class SophonV2SyntheticCompanion : SophonSyntheticCompanion
{
    public SophonV2SyntheticCompanion() : base(v2: true)
    {
    }
}
