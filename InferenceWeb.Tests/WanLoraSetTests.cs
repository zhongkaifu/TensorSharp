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
using System.Text.Json;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.Models.WanVideo;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Wan's LoRA plug-ins, applied unmerged (<see cref="WanLoraSet"/>): the published key spellings parse to the DiT's modules, a
/// plug-in's update equals the same update merged into the weights in F32 (a synthetic rank-4 ComfyUI-style plug-in over every
/// projection, with bias and norm differences, on the synthetic F32 DiT), an A14B plug-in adapts the expert its name says,
/// and a plug-in for another checkpoint is refused at load.
/// </summary>
public sealed class WanLoraSetTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "tensorsharp-wan-lora-" + Guid.NewGuid().ToString("N"));

    public WanLoraSetTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Theory]
    [InlineData("diffusion_model.blocks.3.self_attn.q.lora_down.weight", "blocks.3.self_attn.q", "down")]
    [InlineData("diffusion_model.blocks.0.ffn.2.lora_up.weight", "blocks.0.ffn.2", "up")]
    [InlineData("diffusion_model.blocks.0.cross_attn.k.alpha", "blocks.0.cross_attn.k", "alpha")]
    [InlineData("diffusion_model.blocks.7.norm3.diff_b", "blocks.7.norm3", "diff_b")]
    [InlineData("diffusion_model.blocks.7.self_attn.norm_q.diff", "blocks.7.self_attn.norm_q", "diff")]
    [InlineData("diffusion_model.head.head.lora_A.weight", "head.head", "down")]
    [InlineData("diffusion_model.time_projection.1.lora_B.weight", "time_projection.1", "up")]
    [InlineData("transformer.blocks.2.attn1.to_out.0.lora_A.weight", "blocks.2.self_attn.o", "down")]
    [InlineData("transformer.blocks.2.attn2.to_v.lora_B.weight", "blocks.2.cross_attn.v", "up")]
    [InlineData("transformer.blocks.5.ffn.net.0.proj.lora_A.weight", "blocks.5.ffn.0", "down")]
    [InlineData("transformer.condition_embedder.time_proj.lora_A.weight", "time_projection.1", "down")]
    [InlineData("transformer.proj_out.lora_B.weight", "head.head", "up")]
    [InlineData("lora_unet_blocks_12_cross_attn_o.lora_down.weight", "blocks.12.cross_attn.o", "down")]
    [InlineData("lora_unet_blocks_12_ffn_0.alpha", "blocks.12.ffn.0", "alpha")]
    [InlineData("lora_unet_text_embedding_2.lora_up.weight", "text_embedding.2", "up")]
    public void PublishedKeysNameTheDitsModules(string key, string module, string role)
    {
        var parsed = WanLoraSet.ParseKey(key);
        Assert.NotNull(parsed);
        Assert.Equal(module, parsed.Value.Module);
        Assert.Equal(role, parsed.Value.Role);
    }

    [Theory]
    [InlineData("/m/lora/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors", 0)]
    [InlineData("/m/lora/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors", 1)]
    [InlineData("/m/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_rank_64.safetensors", 0)]
    [InlineData("/m/Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_rank_64.safetensors", 1)]
    [InlineData("/m/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors", null)]
    public void AnA14bPluginAdaptsTheExpertItsNameSays(string path, int? expert) => Assert.Equal(expert, WanLoraSet.ExpertOf(path));

    // ---------------------------------------------------------------- the synthetic plug-in

    private const int Rank = 4;
    private const float Strength = 0.75f, Alpha = 2f;

    private static readonly string[] Projections =
        { "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2" };

    /// <summary>The plug-in's tensors: rank-4 F32 factors (and an alpha) on every block projection and the head, bias
    /// differences on q and ffn.2, and norm differences on norm_q and norm3 (ComfyUI's spelling).</summary>
    private static List<(string Name, int[] Shape, float[] Values)> PluginTensors(WanDenoiserWeights w)
    {
        var tensors = new List<(string, int[], float[])>();
        int seed = 1;
        float[] Wave(int n, float step, float amp) { int s = seed++; return Enumerable.Range(0, n).Select(i => MathF.Sin(i * step + s) * amp).ToArray(); }
        void Factors(string module, WanLinear target)
        {
            int @in = (int)target.Weight.Ne0, @out = (int)target.Weight.Ne1;
            tensors.Add(($"diffusion_model.{module}.lora_down.weight", new[] { Rank, @in }, Wave(Rank * @in, .37f, .2f)));
            tensors.Add(($"diffusion_model.{module}.lora_up.weight", new[] { @out, Rank }, Wave(@out * Rank, .23f, .1f)));
            tensors.Add(($"diffusion_model.{module}.alpha", Array.Empty<int>(), new[] { Alpha }));
        }
        for (int b = 0; b < w.Layers; b++)
        {
            WanBlock blk = w.Blocks[b];
            WanLinear[] linears = { blk.SelfQ, blk.SelfK, blk.SelfV, blk.SelfO, blk.CrossQ, blk.CrossK, blk.CrossV, blk.CrossO, blk.Ffn0, blk.Ffn2 };
            for (int p = 0; p < Projections.Length; p++) Factors($"blocks.{b}.{Projections[p]}", linears[p]);
            tensors.Add(($"diffusion_model.blocks.{b}.self_attn.q.diff_b", new[] { w.Dim }, Wave(w.Dim, .11f, .05f)));
            tensors.Add(($"diffusion_model.blocks.{b}.ffn.2.diff_b", new[] { w.Dim }, Wave(w.Dim, .13f, .05f)));
            tensors.Add(($"diffusion_model.blocks.{b}.self_attn.norm_q.diff", new[] { w.Dim }, Wave(w.Dim, .17f, .05f)));
            tensors.Add(($"diffusion_model.blocks.{b}.norm3.diff", new[] { w.Dim }, Wave(w.Dim, .19f, .05f)));
        }
        Factors("head.head", w.Head);
        return tensors;
    }

    private static void WriteSafetensors(string path, List<(string Name, int[] Shape, float[] Values)> tensors)
    {
        var header = new Dictionary<string, object>();
        long offset = 0;
        foreach (var t in tensors)
        {
            long bytes = t.Values.LongLength * 4;
            header[t.Name] = new { dtype = "F32", shape = t.Shape, data_offsets = new[] { offset, offset + bytes } };
            offset += bytes;
        }
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
        int padded = (json.Length + 7) / 8 * 8;
        using var output = new BinaryWriter(File.Create(path));
        output.Write((ulong)padded);
        output.Write(json);
        for (int i = json.Length; i < padded; i++) output.Write((byte)' ');
        foreach (var t in tensors) foreach (float v in t.Values) output.Write(v);
    }

    /// <summary>The F32 fixture with the plug-in merged into its weights in double precision: W + strength alpha / rank up down,
    /// the biases and norms plus their differences times the strength.</summary>
    private static void WriteMerged(string merged, List<(string Name, int[] Shape, float[] Values)> plugin)
    {
        var byName = plugin.ToDictionary(t => t.Name, t => t.Values);
        var f = WanDenoiserGoldens.Fixtures.Single(x => x.Name == "t2v-f32");
        f.Write(merged, (name, values) =>
        {
            string module = name.EndsWith(".weight") ? name[..^".weight".Length] : name.EndsWith(".bias") ? name[..^".bias".Length] : name;
            if (name.EndsWith(".weight") && byName.TryGetValue($"diffusion_model.{module}.lora_down.weight", out float[] down))
            {
                float[] up = byName[$"diffusion_model.{module}.lora_up.weight"];
                int @in = down.Length / Rank, @out = up.Length / Rank;
                double scale = Strength * Alpha / Rank;
                var result = new float[values.Length];
                for (int o = 0; o < @out; o++)
                    for (int i = 0; i < @in; i++)
                    {
                        double sum = 0;
                        for (int r = 0; r < Rank; r++) sum += (double)up[o * Rank + r] * down[r * @in + i];
                        result[(long)o * @in + i] = (float)(values[(long)o * @in + i] + scale * sum);
                    }
                return result;
            }
            string diff = name.EndsWith(".bias") ? $"diffusion_model.{module}.diff_b" : name.EndsWith(".weight") ? $"diffusion_model.{module}.diff" : null;
            if (diff != null && byName.TryGetValue(diff, out float[] d))
                return values.Select((x, i) => x + Strength * d[i]).ToArray();
            return values;
        });
    }

    private void UnmergedEqualsMerged(BackendType backend, IAllocator allocator, double bound)
    {
        var f = WanDenoiserGoldens.Fixtures.Single(x => x.Name == "t2v-f32");
        string fixture = Path.Combine(_dir, "base.gguf"), merged = Path.Combine(_dir, "merged.gguf"), lora = Path.Combine(_dir, "plugin.safetensors");
        f.Write(fixture);
        List<(string, int[], float[])> plugin;
        using (var gguf = new GgufFile(fixture))
        using (var w = new WanDenoiserWeights(gguf))
            plugin = PluginTensors(w);
        WriteSafetensors(lora, plugin);
        WriteMerged(merged, plugin);

        WanDenoiserGoldens.StepCase c = WanDenoiserGoldens.Cases.Single(x => x.Name == "t2v-f32-t937");
        var rope = WanRope.Build(WanDenoiserGoldens.StepCase.LatentFrames, WanDenoiserGoldens.StepCase.HLen, WanDenoiserGoldens.StepCase.WLen);
        int seq = WanDenoiserGoldens.StepCase.Seq;
        float[] adapted, reference, plain;
        using (var gguf = new GgufFile(fixture))
        {
            WanLoraSet set;
            using (var shapes = new WanDenoiserWeights(gguf))
                set = WanLoraSet.Load(new[] { new LoraSpec(lora, Strength) }, new[] { shapes });
            using (set)
            using (var dit = new WanTransformer(gguf, backend, allocator, null))
            {
                plain = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, seq, 0, 0f, null);
                adapted = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, seq, 0, 0f, set.For(0, dit.Weights, dit.F16Factors));
                // Dropping the set gives the checkpoint's own prediction again (its plan and copies released).
                dit.ReleaseLora(set);
                float[] after = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, seq, 0, 0f, null);
                Assert.Equal(plain.Select(BitConverter.SingleToInt32Bits), after.Select(BitConverter.SingleToInt32Bits));
            }
        }
        using (var gguf = new GgufFile(merged))
        using (var dit = new WanTransformer(gguf, backend, allocator, null))
            reference = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, seq, 0, 0f, null);
        double Rel(float[] a, float[] b)
        {
            double num = 0, den = 0;
            for (int i = 0; i < a.Length; i++) { num += Math.Pow(a[i] - b[i], 2); den += (double)b[i] * b[i]; }
            return Math.Sqrt(num / den);
        }
        double change = Rel(plain, reference), error = Rel(adapted, reference);
        _output.WriteLine($"{backend}: the plug-in moves the velocity by {change:E3} (relative L2); unmerged vs merged {error:E3}");
        Assert.True(change > 1e-2, "the synthetic plug-in should change the prediction");
        Assert.True(error < bound, $"unmerged LoRA {error:E3} from the merged weights (bound {bound:E1})");
    }

    [Fact]
    public void GgmlUnmergedEqualsMergedWeights() => UnmergedEqualsMerged(TestGates.PinnedGgmlBackend, null,
        TestGates.PinnedGgmlBackend == BackendType.GgmlCpu ? 1e-5 : 2e-3);

    [Fact]
    public void ManagedUnmergedEqualsMergedWeights() => UnmergedEqualsMerged(BackendType.Cpu, new CpuAllocator(BlasEnum.DotNet), 1e-5);

    [CudaFact]
    public void CudaUnmergedEqualsMergedWeights()
    {
        using var cuda = new CudaAllocator();
        UnmergedEqualsMerged(BackendType.Cuda, cuda, 1e-4);
    }

    /// <summary>
    /// The F16 factors (the GGML GPU backends') are narrowed by the vectorized IEEE conversion, which gives the scalar cast's
    /// bits (round to nearest even, subnormals and the ties at half's limit included), and a factor is kept F32 exactly where
    /// a value would narrow to an infinity or a NaN.
    /// </summary>
    [Fact]
    public void HalfFactorsNarrowAsTheScalarConversion()
    {
        var random = new Random(7);
        var values = new List<float> { 0f, -0f, 1e-8f, -6.1e-5f, 5.96e-8f, 2.98e-8f, 65504f, 65519.99f, -65519.99f, 1.00048828f, 2049f, 2051f };
        for (int i = 0; i < 20000; i++) values.Add((float)((random.NextDouble() - 0.5) * Math.Pow(2, random.Next(-30, 17))));
        float[] a = values.ToArray();
        var vectorized = new System.Half[a.Length];
        System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(a, vectorized.AsSpan());
        for (int i = 0; i < a.Length; i++)
            Assert.True(BitConverter.HalfToUInt16Bits((System.Half)a[i]) == BitConverter.HalfToUInt16Bits(vectorized[i]), $"{a[i]:R}");

        static bool ScalarFits(float[] v) => v.All(x => float.IsFinite((float)(System.Half)x));
        static bool Fits(float[] v)
        {
            float most = System.Numerics.Tensors.TensorPrimitives.MaxMagnitude(v);
            return !float.IsNaN(most) && Math.Abs(most) < 65520f;
        }
        foreach (float[] v in new[] { a, new[] { 1f, 65520f }, new[] { -65520f }, new[] { 1f, float.NaN }, new[] { float.PositiveInfinity }, new[] { 65519.996f } })
            Assert.Equal(ScalarFits(v), Fits(v));
    }

    /// <summary>
    /// A plug-in's strength is the spec's (<c>--lora-scale</c>), else its <c>wan-lora</c> config's <c>"scale"</c>, else 1, as
    /// the other families' plug-ins take it. A scale that is not a finite number is refused, naming the config.
    /// </summary>
    [Fact]
    public void AConfigsScaleIsTheStrengthUnlessTheSpecNamesOne()
    {
        var f = WanDenoiserGoldens.Fixtures.Single(x => x.Name == "t2v-f32");
        string fixture = Path.Combine(_dir, "base.gguf"), lora = Path.Combine(_dir, "plugin.safetensors");
        f.Write(fixture);
        using var gguf = new GgufFile(fixture);
        using var shapes = new WanDenoiserWeights(gguf);
        WriteSafetensors(lora, PluginTensors(shapes));
        string Config(string scale)
        {
            string path = Path.Combine(_dir, $"plugin-{Guid.NewGuid():N}.json");
            File.WriteAllText(path, "{ \"type\": \"wan-lora\", \"name\": \"test\", \"weights\": \"plugin.safetensors\"" +
                                    (scale == null ? "" : ", \"scale\": " + scale) + " }");
            return path;
        }
        float StrengthOf(LoraSpec spec)
        {
            using WanLoraSet set = WanLoraSet.Load(new[] { spec }, new[] { shapes });
            return Assert.Single(set.AdapterSet.Adapters).Scale;
        }
        string half = Config("0.5");
        Assert.Equal(0.5f, StrengthOf(new LoraSpec(lora, null, half)));
        Assert.Equal(0.25f, StrengthOf(new LoraSpec(lora, 0.25f, half)));
        Assert.Equal(1f, StrengthOf(new LoraSpec(lora, null, Config(null))));
        Assert.Equal(1f, StrengthOf(new LoraSpec(lora)));
        // The form a host resolves a config named as --lora into keeps the config's strength too.
        Assert.Equal(0.5f, StrengthOf(Assert.Single(LoraCliFlags.Resolve(new[] { new LoraSpec(half) }))));
        var refused = Assert.Throws<ArgumentException>(() => WanLoraConfig.Load(Config("\"loud\"")));
        Assert.EndsWith("\"scale\" must be a finite number.", refused.Message);
    }

    [Fact]
    public void APluginForAnotherCheckpointIsRefused()
    {
        var f = WanDenoiserGoldens.Fixtures.Single(x => x.Name == "t2v-f32");
        string fixture = Path.Combine(_dir, "base.gguf"), lora = Path.Combine(_dir, "wrong.safetensors");
        f.Write(fixture);
        WriteSafetensors(lora, new List<(string, int[], float[])>
        {
            ("diffusion_model.blocks.0.self_attn.q.lora_down.weight", new[] { 2, 5120 }, new float[2 * 5120]),
            ("diffusion_model.blocks.0.self_attn.q.lora_up.weight", new[] { 5120, 2 }, new float[5120 * 2]),
        });
        using var gguf = new GgufFile(fixture);
        using var shapes = new WanDenoiserWeights(gguf);
        var e = Assert.Throws<InvalidDataException>(() => WanLoraSet.Load(new[] { new LoraSpec(lora) }, new[] { shapes }));
        Assert.Contains("do not fit the checkpoint", e.Message);
        WriteSafetensors(lora, new List<(string, int[], float[])> { ("diffusion_model.blocks.0.attn.img_emb.diff", new[] { 4 }, new float[4]) });
        Assert.Throws<InvalidDataException>(() => WanLoraSet.Load(new[] { new LoraSpec(lora) }, new[] { shapes }));
    }
}
