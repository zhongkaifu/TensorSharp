// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using static InferenceWeb.Tests.SyntheticGguf;
using Tensor = InferenceWeb.Tests.SyntheticGguf.Tensor;

namespace InferenceWeb.Tests;

/// <summary>
/// The drafter headers Magnitude's DFlash exports carry (magnitudedev's Qwen3.5-4B / Qwen3.6-35B-A3B / Qwen3.8-27B /
/// Nemotron-3.5-Bolt-E4B drafters), read as Magnitude reads them (inference/engine/families/dflash), and the ones TensorSharp
/// does not execute refused with a reason, never an exception of another kind:
/// <list type="bullet">
/// <item>dflash.attention.causal as an ARRAY&lt;BOOL&gt; (one entry per layer; the shipped Qwen3.5-4B drafter's
/// [T,T,T,T,T,F] escaped as an InvalidCastException from GgufFile.GetBool and crashed the server's load);</item>
/// <item>sliding_window_pattern false entries: full-attention layers, bounded by dflash.context_length;</item>
/// <item>dflash.rope.dimension_sections = one text axis over the head; dflash.sample_from_anchor = false (mask slots);
/// dflash.embedding_scale;</item>
/// <item>every other dflash.* key, a lilicorr.* corrector, a mistyped value, and tensors the drafter never reads.</item>
/// </list>
/// </summary>
public sealed class DFlashDraftAdmissionTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dflash-admission-" + Guid.NewGuid().ToString("N"));

    public DFlashDraftAdmissionTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private string Draft(string name, int layers = 3, Qwen4ExpSyntheticModelBuilder.DFlashLayout layout = null, bool dflash2 = false,
        bool dspark = false, int slidingWindow = 16, Action<List<Kv>, List<Tensor>> edit = null)
        => Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, name + ".gguf"), blockSize: 4, hidden: Qwen4ExpSyntheticModelBuilder.Hidden,
            layers: layers, slidingWindow: slidingWindow, dflash2: dflash2, dspark: dspark, perLayer: layout, edit: edit);

    private static DFlashConfig Parse(string path)
    {
        using var gguf = new GgufFile(path);
        return DFlashConfig.FromGguf(gguf);
    }

    private static string Unread(string path)
    {
        using var gguf = new GgufFile(path);
        return DFlashConfig.FromGguf(gguf).UnreadTensors(gguf);
    }

    private static void Replace(List<Kv> kv, Kv value)
    {
        kv.RemoveAll(k => k.Key == value.Key);
        kv.Add(value);
    }

    [Fact]
    public void Qwen35PerLayerHeaderIsReadAsMagnitudeReadsIt()
    {
        var cfg = Parse(Draft("qwen35", layers: 6, layout: Qwen4ExpSyntheticModelBuilder.DFlashLayout.Qwen35(6)));
        Assert.Equal(new[] { true, true, true, true, true, false }, cfg.CausalLayers);
        Assert.False(cfg.CausalBlock);
        Assert.True(cfg.AnyCausalLayer);
        Assert.False(cfg.UniformBlockAttention);
        Assert.Equal(new[] { false, false, false, false, false, true }, cfg.FullLayers);
        Assert.False(cfg.FullAttention);
        Assert.Equal(40960, cfg.DraftContextLength);
        // Mask slots: rows 1 .. b - 1 draft.
        Assert.Equal(cfg.BlockSize - 1, cfg.MaxDraftTokens);
        // The sliding layers keep their span; the global layer is served with the cap until the trunk's context narrows it.
        Assert.Equal(16, cfg.LayerWindow(0));
        Assert.Equal(DFlashConfig.FullAttentionWindowCap, cfg.LayerWindow(5));
        Assert.Equal(DFlashConfig.FullAttentionWindowCap, cfg.SlidingWindow);
        cfg.ServeFullAttention(1000);
        Assert.Equal(16, cfg.LayerWindow(4));
        Assert.Equal(1000, cfg.LayerWindow(5));
        Assert.Equal(1000, cfg.SlidingWindow);
        Assert.Equal((1000 + cfg.BlockSize + 1 + 31) / 32 * 32, cfg.RingRows);
        Assert.Contains("causal block in layers 111110", cfg.ToString());
        Assert.Contains("swa=16 with full attention (window 1000) in layers 5", cfg.ToString());
        Assert.Null(Unread(Draft("qwen35-tensors", layers: 6, layout: Qwen4ExpSyntheticModelBuilder.DFlashLayout.Qwen35(6))));
    }

    [Fact]
    public void AFullLayerNeverReadsPastTheDraftersTrainedContext()
    {
        var cfg = Parse(Draft("short", layout: new() { Sliding = new[] { true, true, false }, ContextLength = 48 }));
        cfg.ServeFullAttention(65536);
        Assert.Equal(48, cfg.LayerWindow(2));
        Assert.Equal(16, cfg.LayerWindow(0));
        Assert.False(cfg.AnyCausalLayer);
    }

    [Fact]
    public void ScalarCausalityBroadcastsAndUniformDraftersKeepOneMask()
    {
        var causal = Parse(Draft("causal", layout: new() { Causal = new[] { true, true, true } }));
        Assert.True(causal.CausalBlock);
        Assert.True(causal.UniformBlockAttention);
        var plain = Parse(Draft("plain"));
        Assert.False(plain.CausalBlock);
        Assert.False(plain.AnyCausalLayer);
        Assert.True(plain.UniformBlockAttention);
        Assert.False(plain.HasFullLayers);
        Assert.Equal(16, plain.LayerWindow(2));
        Assert.Equal(1f, plain.EmbeddingScale);
        // The description of a drafter every layer of which attends alike is what it was.
        Assert.DoesNotContain(" in layers", plain.ToString());
    }

    [Fact]
    public void EmbeddingScaleAndSectionsAreRead()
    {
        var cfg = Parse(Draft("scaled", layout: new() { EmbeddingScale = 50.59644f, RopeSections = new[] { 32, 0, 0, 0 } }));
        Assert.Equal(50.59644f, cfg.EmbeddingScale);
        Assert.Contains("embedding x50.5964", cfg.ToString());
    }

    /// <summary>Each refused header: its edit of the fixture, and a fragment of the refusal.</summary>
    private static readonly Dictionary<string, (Action<List<Kv>, List<Tensor>> Edit, string Reason)> RefusalCases = new()
    {
        // A causality array of another length, or a causality that is no BOOL at all.
        ["causal-length"] = ((kv, _) => Replace(kv, new BoolArr { Key = "dflash.attention.causal", V = new[] { true, false } }), "has 2 entries for 3 draft layers"),
        ["causal-u32"] = ((kv, _) => Replace(kv, new U32 { Key = "dflash.attention.causal", V = 1 }), "dflash.attention.causal is a UInt32"),
        // M-RoPE sections, a partial rotary, sections beside a scaling.
        ["sections"] = ((kv, _) => Replace(kv, new I32Arr { Key = "dflash.rope.dimension_sections", V = new[] { 11, 11, 10, 0 } }), "is not one text axis"),
        ["partial"] = ((kv, _) => Replace(kv, new U32 { Key = "dflash.rope.dimension_count", V = 32 }), "a partial rotary"),
        ["sections-yarn"] = ((kv, _) =>
        {
            Replace(kv, new I32Arr { Key = "dflash.rope.dimension_sections", V = new[] { 32, 0, 0, 0 } });
            Replace(kv, new Str { Key = "dflash.rope.scaling.type", V = "yarn" });
        }, "either sectioned"),
        // Keys this drafter does not execute: unknown ones, a LiLiCorr corrector, Markov keys without the head.
        ["unknown"] = ((kv, _) => kv.Add(new U32 { Key = "dflash.lookahead_rows", V = 4 }), "dflash.lookahead_rows"),
        ["lilicorr"] = ((kv, _) => kv.Add(new U32 { Key = "lilicorr.hidden_size", V = 64 }), "LiLiCorr"),
        ["anchor-first"] = ((kv, _) => Replace(kv, new Bool { Key = "dflash.sample_from_anchor", V = true }), "anchor-first"),
        ["markov-rank"] = ((kv, _) => kv.Add(new U32 { Key = "dflash.markov_rank", V = 32 }), "without a Markov head"),
        ["confidence"] = ((kv, _) => kv.Add(new Bool { Key = "dflash.has_confidence_head", V = true }), "without a Markov head"),
        ["embedding-scale"] = ((kv, _) => kv.Add(new F32 { Key = "dflash.embedding_scale", V = -1f }), "positive finite"),
        ["mask-string"] = ((kv, _) => Replace(kv, new Str { Key = "tokenizer.ggml.mask_token_id", V = "248077" }), "tokenizer.ggml.mask_token_id is a String"),
        ["softcap-mode-no-selector"] = ((kv, _) => kv.Add(new Str { Key = "dflash.selector_softcap_mode", V = "before_correction" }), "without a candidate selector"),
    };

    public static IEnumerable<object[]> Refusals() => RefusalCases.Keys.Select(k => new object[] { k });

    [Theory]
    [MemberData(nameof(Refusals))]
    public void HeadersTheDrafterDoesNotExecuteAreRefusedNamingWhy(string name)
    {
        var (edit, reason) = RefusalCases[name];
        string path = Draft(name, edit: edit);
        var e = Assert.Throws<NotSupportedException>(() => Parse(path));
        Assert.Contains(reason, e.Message);
    }

    [Fact]
    public void TheSelectorsSoftcapModesAreRead()
    {
        Assert.True(Parse(Draft("before", dflash2: true, edit: (kv, _) => kv.Add(new Str { Key = "dflash.selector_softcap_mode", V = "before_correction" }))).HasSelector);
        Assert.Equal(30f, Parse(Draft("plain-cap", dflash2: true)).FinalLogitSoftcap);
        // A cap over the corrected score leaves the greedy walk's choices and its softmax ranking as the uncapped score's.
        var after = Parse(Draft("after", dflash2: true, edit: (kv, _) => kv.Add(new Str { Key = "dflash.selector_softcap_mode", V = "after_correction" })));
        Assert.Equal(0f, after.FinalLogitSoftcap);
        string other = Draft("other", dflash2: true, edit: (kv, _) => kv.Add(new Str { Key = "dflash.selector_softcap_mode", V = "during" }));
        Assert.Contains("during", Assert.Throws<NotSupportedException>(() => Parse(other)).Message);
        // A DFlash2 drafter whose layers differ in causality is not one TensorSharp's graphs run.
        string mixed = Draft("mixed-dflash2", dflash2: true, layout: new() { Causal = new[] { true, true, false } });
        Assert.Contains("differ in block causality", Assert.Throws<NotSupportedException>(() => Parse(mixed)).Message);
    }

    [Fact]
    public void TensorsTheDrafterNeverReadsAreNamed()
    {
        // A learned mask embedding (Inkling 2's DSpark), and a layer past block_count (a LiLiCorr corrector's).
        string extra = Draft("extra", edit: (kv, t) =>
        {
            t.Add(GenAround("mask_embd.weight", 0f, 1f, Qwen4ExpSyntheticModelBuilder.Hidden));
            t.Add(GenAround("blk.3.attn_norm.weight", 1f, 0.1f, Qwen4ExpSyntheticModelBuilder.Hidden));
        });
        string unread = Unread(extra);
        Assert.Contains("mask_embd.weight", unread);
        Assert.Contains("blk.3.attn_norm.weight", unread);
        // The DSpark layout's Markov head, sinks and sidecar scale are read.
        Assert.Null(Unread(Draft("dspark", layers: 2, dspark: true)));
        Assert.Null(Unread(Draft("dflash2", layers: 2, dflash2: true)));
    }

    /// <summary>Qwen4-35B-A3B's causal DFlash2 companion in its two numberings: llama.cpp's export (foobarbif's, the taps the
    /// streams entering [20, 24, 28, 32, 36]) runs as recorded, magnitudedev's export of the same checkpoint ([19, 23, 27,
    /// 31, 35], read by Magnitude's qwen4exp family as the streams leaving those layers) moves up one; any other drafter, or
    /// another target, is not the companion. A header that says which state of a layer it reads (llama.cpp's converter since
    /// then) is the companion by that, whatever it was trained from.</summary>
    [Fact]
    public void Qwen4CompanionIsAdmittedInBothNumberings()
    {
        string Companion(string name, int[] targets, bool repo, string tap = null) => Draft(name, layers: 2, dflash2: true, edit: (kv, _) =>
        {
            Replace(kv, new U32 { Key = "dflash.selector_rank", V = 256 });
            Replace(kv, new U32 { Key = "dflash.selector_top_k", V = 16 });
            Replace(kv, new I32Arr { Key = "dflash.target_layers", V = targets });
            if (repo) kv.Add(new Str { Key = "general.base_model.0.repo_url", V = "https://huggingface.co/Qwen/Qwen4-35B-A3B" });
            if (tap != null) kv.Add(new Str { Key = "dflash.target_feature_tap", V = tap });
        });
        int Offset(string path, int hidden = 2048, int layers = 40)
        {
            using var gguf = new GgufFile(path);
            return Qwen4ExpRuntimeModel.CausalDFlash2CompanionOffset(hidden, layers, gguf);
        }
        string llama = Companion("llama", new[] { 20, 24, 28, 32, 36 }, repo: true);
        string magnitude = Companion("magnitude", new[] { 19, 23, 27, 31, 35 }, repo: false);
        Assert.Equal(0, Offset(llama));
        Assert.Equal(1, Offset(magnitude));
        Assert.Equal(-1, Offset(magnitude, hidden: 4096));
        Assert.Equal(-1, Offset(Companion("unpinned", new[] { 20, 24, 28, 32, 36 }, repo: false)));
        Assert.Equal(-1, Offset(Companion("other", new[] { 2, 5, 7 }, repo: true)));
        Assert.Equal(0, Offset(Companion("says-mixer", new[] { 20, 24, 28, 32, 36 }, repo: false, tap: "attn_input")));
        Assert.Equal(-1, Offset(Companion("says-layer", new[] { 20, 24, 28, 32, 36 }, repo: true, tap: "layer_input")));
        Assert.Equal(-1, Offset(Companion("says-else", new[] { 20, 24, 28, 32, 36 }, repo: true, tap: "attn_output")));
        Assert.Equal(-1, Offset(Companion("says-and-leaves", new[] { 19, 23, 27, 31, 35 }, repo: false, tap: "attn_input")));
        var cfg = Parse(magnitude);
        cfg.UseTargetLayers(Array.ConvertAll(cfg.TargetLayerIds, id => id + 1));
        Assert.Equal(new[] { 20, 24, 28, 32, 36 }, cfg.TargetLayerIds);
    }

    /// <summary>dflash.target_feature_tap: the stream entering a layer is what every drafter without the key reads; a mixer's
    /// input is read by a causal DFlash2 on a target that gives it, and refused elsewhere, as is a state of another name.</summary>
    [Fact]
    public void TheStateADrafterWasTrainedOnIsReadFromItsHeader()
    {
        string Tapping(string name, string tap, bool causal) => Draft(name, layers: 2, dflash2: true, edit: (kv, _) =>
        {
            if (tap != null) kv.Add(new Str { Key = "dflash.target_feature_tap", V = tap });
            kv.RemoveAll(k => k.Key == "dflash.attention.causal");
            kv.Add(new Bool { Key = "dflash.attention.causal", V = causal });
        });
        DFlashConfig Read(string path, bool gives)
        {
            using var gguf = new GgufFile(path);
            return DFlashConfig.FromGguf(gguf, allowCausalDFlash2: gives);
        }
        Assert.True(Read(Tapping("mixer", "attn_input", causal: true), gives: true).MixerInputTaps);
        Assert.False(Read(Tapping("layer", "layer_input", causal: false), gives: false).MixerInputTaps);
        foreach (var (name, tap, causal, gives, reason) in new[]
        {
            ("mixer-elsewhere", "attn_input", false, false, "dflash.target_feature_tap = attn_input"),
            ("mixer-not-causal", "attn_input", false, true, "dflash.target_feature_tap = attn_input"),
            ("unknown", "attn_output", true, true, "'attn_output' is neither layer_input nor attn_input"),
        })
            Assert.Contains(reason, Assert.Throws<NotSupportedException>(() => Read(Tapping(name, tap, causal), gives)).Message);
    }

    /// <summary>Through a target's load: a header the drafter cannot run is a refusal (ModelLoadRefusal: exit 2, one line),
    /// whatever exception its parse raised, and a drafter of another vocabulary than the target's is refused.</summary>
    [Fact]
    public void ATargetsLoadRefusesTheDrafterAsARefusal()
    {
        string target = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "target.gguf"));
        int hidden = Qwen35DenseSyntheticModelBuilder.Hidden;
        string Write(string name, Action<List<Kv>, List<Tensor>> edit)
            => Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, name + ".gguf"), blockSize: 4, hidden: hidden, slidingWindow: 16, edit: edit);
        foreach (var (name, edit, reason) in new (string, Action<List<Kv>, List<Tensor>>, string)[]
        {
            ("causal-string", (kv, _) => Replace(kv, new Str { Key = "dflash.attention.causal", V = "true" }), "dflash.attention.causal is a String"),
            // A missing mask token was an InvalidOperationException (a stack trace at the host): now a refusal.
            ("no-mask", (kv, _) => kv.RemoveAll(k => k.Key == "tokenizer.ggml.mask_token_id"), "mask_token_id is missing"),
            ("vocab", (kv, _) => kv.Add(new U32 { Key = "dflash.vocab_size", V = 1000 }), "dflash.vocab_size 1000"),
            ("tensor", (kv, t) => t.Add(Gen("markov_rnn_proj.weight", 1f, 4, 4)), "markov_rnn_proj.weight"),
        })
        {
            string draft = Write(name, edit);
            Exception e = Record.Exception(() => new Qwen35RuntimeModel(target, BackendType.Cpu, 1, null, 1, draft).Dispose());
            Assert.NotNull(e);
            Assert.True(ModelLoadRefusal.TryDescribe(e, out string line), $"{name}: {e.GetType().Name} is not a refusal: {e}");
            Assert.Contains(reason, line);
        }
    }
}
