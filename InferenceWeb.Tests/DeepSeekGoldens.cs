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
using System.Text.Json.Nodes;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Frozen = InferenceWeb.Tests.MuseGlimmerGoldens.Frozen;

namespace InferenceWeb.Tests;

/// <summary>
/// The legacy DeepSeek V4.1 (<c>deepseek41</c>) model's outputs on synthetic fixtures, frozen per lane
/// in stage S0 of the unified-runtime migration (docs/design/deepseek-unified.md section 5), before any stage changes shared
/// code: one file per lane (backend, runtime identifier and device) under Fixtures/DeepSeek/LegacyGoldens. A case is a
/// fixture and a script over one cache (a prompt past the window, a prompt past the sparse selection's budget in one call and
/// in uneven and micro-batch-aligned calls, a rewind, greedy decoding, DSpark drafting and verification); its outputs are the
/// logits every call returned, each kept whole (base64 of the float bits) with its SHA-256, plus the tokens a greedy or
/// speculative case chose. The fixtures are written in process (<see cref="Dsv41PrefillSplitFixture"/>,
/// <see cref="Dsv41DsparkFixture"/>, <see cref="Dsv41DflashFixture"/>) and held to the SHA-256 the outputs were frozen from, so a
/// missing or changed fixture fails instead of skipping. (V4's cases left with V4, 2026-12-04: D16.)
///
/// <para>V4.1 runs YOCO bounded replay by default on the GGML executor (<c>TS_DSV41_YOCO_KEEP</c> unset: keep 140): it is
/// approximate by design, so every V4.1 case on a GGML lane is frozen twice, exact (<c>TS_DSV41_YOCO_KEEP=0</c>, the case's
/// name) and as served by default (<c>name@yoco</c>). The managed executor has no YOCO.</para>
///
/// <para>The lane-to-lane, run-to-run and chunking spreads measured at the freeze are what later stages' bounds derive from
/// (<see cref="DeepSeekFrozenGoldensTests"/> prints them).</para>
/// </summary>
internal static class DeepSeekGoldens
{
    internal const string ResourcePrefix = "InferenceWeb.Tests.Fixtures.DeepSeek.LegacyGoldens.";

    /// <summary>The suffix of a case frozen under V4.1's default YOCO bounded replay.</summary>
    internal const string YocoSuffix = "@yoco";

    // ---------------------------------------------------------------- fixtures

    /// <summary>The fixtures: V4.1 with Q8_0 projections (the GGML lanes run them on their quantized-activation products, as real
    /// checkpoints), and the same values in F32 (<c>-f32</c>), where engines that agree in arithmetic agree to float rounding, so a
    /// later stage's bounds can be tight there.</summary>
    internal static readonly string[] Fixtures = { "v41", "v41-f32", "v41-dflash", "v41-f32-dflash", "v41v" };

    internal static string Architecture(string fixture) => "deepseek41";

    /// <summary>The fixture whose weights (and frozen spreads) <paramref name="fixture"/> has: a <c>-dflash</c> variant differs in
    /// metadata only.</summary>
    internal static string WeightsFixture(string fixture) => fixture.EndsWith("-dflash", StringComparison.Ordinal) ? fixture[..^"-dflash".Length] : fixture;

    internal static bool IsV41(string fixture) => fixture.StartsWith("v41", StringComparison.Ordinal);

    /// <summary>Writes the fixture into <paramref name="dir"/> and returns its path.</summary>
    internal static string WriteFixture(string fixture, string dir) => fixture switch
    {
        "v41" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain),
        "v41-f32" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, quantized: false),
        // The 1017's last KV-source group in miniature (Dsv41PrefillSplitFixture.Geometry.HybridSpan): placement checks only.
        "v41-hybspan" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, geometry: Dsv41PrefillSplitFixture.Geometry.HybridSpan),
        "v41-hybspan-f32" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, quantized: false, geometry: Dsv41PrefillSplitFixture.Geometry.HybridSpan),
        // v41 with the 1214 IQ2_XXS files' expert types: the pinned window's checks only.
        "v41-iq" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, iqExperts: true),
        // The v41 fixture with its record of a dflash-export drafter (deepseek41.dspark.*): metadata only, v41's weights.
        "v41-dflash" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, dsparkTarget: true),
        "v41-f32-dflash" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, quantized: false, dsparkTarget: true),
        // Serving checks only (not a goldens fixture): the 1017's BF16 compressors and indexer projections.
        "v41-bf16" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, bf16Sparse: true),
        // Layer-split checks only: seven layers whose ratio-1 KV source is read two stages on (Dsv41PrefillSplitFixture.Geometry.Span).
        "v41-span" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, geometry: Dsv41PrefillSplitFixture.Geometry.Span),
        "v41v" => Dsv41PrefillSplitFixture.Write(dir, V41OutputGain, quantized: true, vision: true),
        _ => throw new ArgumentOutOfRangeException(nameof(fixture)),
    };

    /// <summary>Writes a vision case's companion (<see cref="Dsv41VisionFixture"/>) into <paramref name="dir"/>.</summary>
    internal static string WriteCompanion(Dsv41VisionFixture.Kind kind, string dir) => Dsv41VisionFixture.Write(dir, kind);

    /// <summary>The V4.1 fixture's block output scale (<see cref="Dsv41PrefillSplitFixture.Write"/>): with the released attention
    /// geometry kept, a contracting stack keeps the lanes' and engines' rounding near its own size.</summary>
    internal const float V41OutputGain = 0.25f;

    /// <summary>The DSpark drafters, by layout: V4.1's <c>deepseek41-dspark</c> (<see cref="Dsv41DsparkFixture"/>) and the 1017's
    /// <c>dflash</c> export (<see cref="Dsv41DflashFixture"/>, for the <c>v41-dflash</c> target).</summary>
    internal const string V41Drafter = "deepseek41-dspark", DflashDrafter = "dflash";

    /// <summary>The F32 dflash drafter for the F32 target (<c>-f32</c>: the same values unrounded; V4.1's deepseek41-dspark fixture
    /// is F32 already).</summary>
    internal const string DflashDrafterF32 = "dflash-f32";

    /// <summary>V4's layout name over V4.1's drafter tensors: V4 left the project, and a V4.1 target refuses the layout by name.</summary>
    internal const string RefusedV4Layout = "deepseek4-dspark";

    internal static readonly string[] DrafterLayouts = { V41Drafter, DflashDrafter, DflashDrafterF32 };

    /// <summary>The dflash drafter recording its own noise token (<c>tokenizer.ggml.mask_token_id</c>, as Unsloth's 1017 export
    /// does): it loads beside the plain <c>v41</c> target, which records no drafter (as V4.1 GGUFs from other publishers).
    /// Loader checks only, not frozen.</summary>
    internal const string DflashDrafterOwnNoise = "dflash-own-noise";

    /// <summary>A dflash drafter whose own noise token, or Markov rank, disagrees with the <c>v41-dflash</c> target's record:
    /// refused. Loader checks only.</summary>
    internal const string DflashDrafterOtherNoise = "dflash-other-noise", DflashDrafterOtherRank = "dflash-other-rank";

    /// <summary>The own-noise dflash drafter with its projections as magnitudedev's 1017 DSpark export stores them: F8_E4M3
    /// codes beside I8 grids of UE8M0 scales (32 x 32 tiles); and the same products written as F16. Not frozen.</summary>
    internal const string DflashDrafterFp8 = "dflash-fp8", DflashDrafterFp8AsF16 = "dflash-fp8-f16";

    internal static string WriteDrafter(string dir, string layout = V41Drafter) => layout switch
    {
        V41Drafter => Dsv41DsparkFixture.Write(dir),
        DflashDrafter => Dsv41DflashFixture.Write(dir),
        DflashDrafterF32 => Dsv41DflashFixture.Write(dir, quantized: false),
        DflashDrafterOwnNoise => Dsv41DflashFixture.Write(dir, ownNoiseToken: Dsv41DflashFixture.NoiseToken),
        DflashDrafterOtherNoise => Dsv41DflashFixture.Write(dir, ownNoiseToken: Dsv41DflashFixture.NoiseToken + 1),
        DflashDrafterOtherRank => Dsv41DflashFixture.Write(dir, ownNoiseToken: Dsv41DflashFixture.NoiseToken,
            markovRank: Dsv41DflashFixture.MarkovRank / 2),
        DflashDrafterFp8 => Dsv41DflashFixture.Write(dir, ownNoiseToken: Dsv41DflashFixture.NoiseToken, fp8: Dsv41DflashFixture.Fp8.Codes),
        DflashDrafterFp8AsF16 => Dsv41DflashFixture.Write(dir, ownNoiseToken: Dsv41DflashFixture.NoiseToken, fp8: Dsv41DflashFixture.Fp8.AsF16),
        RefusedV4Layout => Dsv41DsparkFixture.Write(dir, RefusedV4Layout),
        _ => throw new ArgumentOutOfRangeException(nameof(layout)),
    };

    /// <summary>The prompt that crosses every sparse budget: V4.1's ratio-1 indexer keeps 512 of 1,100 rows and its candidate
    /// filter (65 blocks of 8) prunes.</summary>
    internal static int LongPrompt(string fixture) => 1100;

    // ---------------------------------------------------------------- cases

    /// <summary>What one script returns: the logits of every call in order, and the tokens a greedy or speculative script chose
    /// (and, for DSpark, the drafter's confidences).</summary>
    internal sealed record Result(List<float[]> Outputs, int[] Tokens = null, float[] Extra = null);

    /// <summary>A frozen case: the fixture, whether it loads a DSpark drafter (and which layout's), the lanes the legacy model
    /// serves it on, the script of calls over one cache, a vision case's companion, and whether a DSpark case is frozen under
    /// V4.1's YOCO default too (its drafter reads only layers after the replay layer, so the legacy keeps YOCO on with it).</summary>
    internal sealed record CaseSpec(string Name, string Fixture, bool Drafter, Func<BackendType, bool> RunsOn, Func<ModelBase, Result> Script,
        Dsv41VisionFixture.Kind? Companion = null, string DrafterLayout = V41Drafter, bool DrafterKeepsYoco = false)
    {
        /// <summary>Whether a V4.1 case is frozen twice on a GGML lane (exact, and as served by default).</summary>
        public bool HasYocoVariant => IsV41(Fixture) && (!Drafter || DrafterKeepsYoco);
    }

    private static bool Everywhere(BackendType _) => true;
    private static bool GgmlOnly(BackendType b) => b != BackendType.Cpu;
    private static bool GgmlCpuOnly(BackendType b) => b == BackendType.GgmlCpu;
    /// <summary>The F32 fixtures: the legacy's direct-CUDA engine (deleted in stage S11) refused F32 routed experts ("cannot run 15
    /// routed-expert tensor(s) ... is F32 (GPU-resident)"), so the cuda lane holds the Q8_0 fixtures only.</summary>
    private static bool NotDirectCuda(BackendType b) => b != BackendType.Cuda;
    private static bool GgmlNotDirectCuda(BackendType b) => GgmlOnly(b) && b != BackendType.Cuda;
    /// <summary>The vision cases: legacy V4.1's companion runs on ggml_cpu, ggml_metal and ggml_cuda only (its managed and
    /// direct-CUDA executors throw ObjectDisposedException in LoadVisionEncoder: no native text handle; on ggml_vulkan its encoder
    /// asks for F32 operands, which ggml-vulkan's supports_op refuses: "backend does not support MUL_MAT";
    /// docs/design/deepseek-unified.md D13).</summary>
    private static bool VisionLanes(BackendType b) => b is BackendType.GgmlCpu or BackendType.GgmlMetal or BackendType.GgmlCuda;

    /// <summary>
    /// The cases (positions are absolute; the V4.1 window is 128 and its micro-batch 256 on every Mac lane):
    /// <list type="bullet">
    /// <item><c>decode</c>: a 200-token prompt (past the window) in one call, then 8 decode steps.</item>
    /// <item><c>sparse</c>: <see cref="LongPrompt"/> tokens in one call, then 8 decode steps over the selecting caches.</item>
    /// <item><c>steps-uneven</c>: the same tokens in calls of 37, 300 and the rest (calls end inside micro-batches), then the same
    /// decode steps; against <c>sparse</c> it is the chunking spread.</item>
    /// <item><c>steps-aligned</c> (V4.1): the same tokens in calls of 256, 512 and the rest (every call but the last ends on a
    /// micro-batch); the legacy promised these equal <c>sparse</c> bit for bit on GGML.</item>
    /// <item><c>rewind</c> (V4.1, GGML only: the managed executor cannot truncate): 300 tokens and 4 decode steps, a truncation to
    /// 290 (V4.1's alignment is 2), the 10 rows again, then 4 decode steps.</item>
    /// <item><c>greedy</c>: a 48-token prompt, then 40 greedy steps (the tokens are part of the frozen case).</item>
    /// <item><c>dspark</c> (V4.1 on ggml_cpu, with <see cref="Dsv41DsparkFixture"/>: DSpark is refused on the managed executor and
    /// on Metal): a 40-token prompt, then six speculation rounds by hand - the block drafted from the greedy anchor (tokens and
    /// confidences), the verify window's logits, the greedy acceptance, the rewind of the rejected tail.</item>
    /// <item><c>dspark-greedy</c>: the shared block speculator over the same model, 24 tokens, which must be plain greedy.</item>
    /// </list>
    /// </summary>
    internal static readonly CaseSpec[] Cases =
    {
        new("v41/decode", "v41", false, Everywhere, DecodeScript),
        new("v41/sparse", "v41", false, Everywhere, m => LongScript(m, "v41", null)),
        new("v41/steps-uneven", "v41", false, Everywhere, m => LongScript(m, "v41", new[] { 37, 300 })),
        new("v41/steps-aligned", "v41", false, Everywhere, m => LongScript(m, "v41", new[] { 256, 512 })),
        new("v41/rewind", "v41", false, GgmlOnly, RewindScript),
        new("v41/greedy", "v41", false, Everywhere, GreedyScript),
        new("v41/dspark", "v41", true, GgmlCpuOnly, m => DsparkScript(m, Dsv41DsparkFixture.BlockSize, 40)),
        new("v41/dspark-greedy", "v41", true, GgmlCpuOnly, m => DsparkGreedyScript(m, Dsv41DsparkFixture.BlockSize)),
        // Stage S6 (the runtime's DSpark): the 1017's dflash export (its targets after the YOCO replay layer, a 200-token prompt
        // past YOCO's keep).
        new("v41/dflash", "v41-dflash", true, GgmlCpuOnly, m => DsparkScript(m, Dsv41DflashFixture.BlockSize, 200), DrafterLayout: DflashDrafter, DrafterKeepsYoco: true),
        new("v41/dflash-greedy", "v41-dflash", true, GgmlCpuOnly, m => DsparkGreedyScript(m, Dsv41DflashFixture.BlockSize, 200), DrafterLayout: DflashDrafter,
            DrafterKeepsYoco: true),
        // The drafter alone, each block after a fresh prefill of a fixed context in one call: an engine's drafts after a verify
        // follow its trunk's verify-call numerics (the legacy's ring row of a position written by a 6-row verify or a 1-row step
        // is not the one a prompt call writes: 2e-2 chunking spread), so these hold the drafter where both engines read the
        // same call.
        new("v41/dspark-fresh", "v41", true, GgmlCpuOnly, m => DsparkFreshScript(m, Dsv41DsparkFixture.BlockSize, 40)),
        new("v41/dflash-fresh", "v41-dflash", true, GgmlCpuOnly, m => DsparkFreshScript(m, Dsv41DflashFixture.BlockSize, 200), DrafterLayout: DflashDrafter,
            DrafterKeepsYoco: true),
        // The same over the F32 targets and drafters, where engines that agree in arithmetic agree to float rounding: the drafter
        // gate's strict lane (on Q8_0 the trunks' own ~2e-2 apart move the drafter's features, and its choices with them).
        new("v41-f32/dspark-fresh", "v41-f32", true, GgmlCpuOnly, m => DsparkFreshScript(m, Dsv41DsparkFixture.BlockSize, 40)),
        new("v41-f32/dflash-fresh", "v41-f32-dflash", true, GgmlCpuOnly, m => DsparkFreshScript(m, Dsv41DflashFixture.BlockSize, 200),
            DrafterLayout: DflashDrafterF32, DrafterKeepsYoco: true),
        new("v41-f32/decode", "v41-f32", false, NotDirectCuda, DecodeScript),
        new("v41-f32/sparse", "v41-f32", false, NotDirectCuda, m => LongScript(m, "v41-f32", null)),
        new("v41-f32/steps-uneven", "v41-f32", false, NotDirectCuda, m => LongScript(m, "v41-f32", new[] { 37, 300 })),
        new("v41-f32/steps-aligned", "v41-f32", false, NotDirectCuda, m => LongScript(m, "v41-f32", new[] { 256, 512 })),
        new("v41-f32/rewind", "v41-f32", false, GgmlNotDirectCuda, RewindScript),
        new("v41v/tower-f32", "v41v", false, VisionLanes, TowerScript, Dsv41VisionFixture.Kind.CompanionF32),
        new("v41v/tower-bf16", "v41v", false, VisionLanes, TowerScript, Dsv41VisionFixture.Kind.CompanionBf16),
        new("v41v/tower-mmproj", "v41v", false, VisionLanes, TowerScript, Dsv41VisionFixture.Kind.Mmproj),
        new("v41v/image", "v41v", false, VisionLanes, ImageScript, Dsv41VisionFixture.Kind.Mmproj),
        new("v41v/image-companion", "v41v", false, VisionLanes, ImageScript, Dsv41VisionFixture.Kind.CompanionBf16),
        new("v41v/image-f32", "v41v", false, VisionLanes, ImageScript, Dsv41VisionFixture.Kind.CompanionF32),
        new("v41v/image-greedy", "v41v", false, VisionLanes, ImageGreedyScript, Dsv41VisionFixture.Kind.Mmproj),
        new("v41v/image-calls", "v41v", false, VisionLanes, ImageCallsScript, Dsv41VisionFixture.Kind.Mmproj),
        new("v41v/image-rewind", "v41v", false, VisionLanes, ImageRewindScript, Dsv41VisionFixture.Kind.Mmproj),
    };

    internal const int DecodeSteps = 8;

    /// <summary>Deterministic token ids over the 256-token vocabulary (xorshift; no model's argmax, so a near-tie cannot change
    /// what a later call reads).</summary>
    internal static int[] Tokens(int count, uint seed)
    {
        var ids = new int[count];
        uint state = seed;
        for (int i = 0; i < count; i++)
        {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            ids[i] = (int)(state % 256);
        }
        return ids;
    }

    private static float[] Keep(float[] logits) => (float[])logits.Clone();

    internal static int ArgMax(float[] row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++)
            if (row[i] > row[best]) best = i;
        return best;
    }

    private static Result DecodeScript(ModelBase model)
    {
        int[] t = Tokens(200 + DecodeSteps, 0x9E3779B9u);
        model.ResetKVCache();
        var outputs = new List<float[]> { Keep(model.Forward(t[..200])) };
        for (int p = 200; p < t.Length; p++) outputs.Add(Keep(model.Forward(new[] { t[p] })));
        return new Result(outputs);
    }

    /// <summary>The long prompt, in one call (<paramref name="cuts"/> null) or in calls ending at <paramref name="cuts"/>'
    /// running sums and then the rest, then the decode steps. Every variant reads the same tokens.</summary>
    private static Result LongScript(ModelBase model, string fixture, int[] cuts)
    {
        int prompt = LongPrompt(fixture);
        int[] t = Tokens(prompt + DecodeSteps, 0x2545F491u);
        model.ResetKVCache();
        var outputs = new List<float[]>();
        int at = 0;
        foreach (int length in cuts ?? Array.Empty<int>())
        {
            outputs.Add(Keep(model.Forward(t[at..(at + length)])));
            at += length;
        }
        outputs.Add(Keep(model.Forward(t[at..prompt])));
        for (int p = prompt; p < t.Length; p++) outputs.Add(Keep(model.Forward(new[] { t[p] })));
        return new Result(outputs);
    }

    private static Result RewindScript(ModelBase model)
    {
        int[] t = Tokens(300, 0x85EBCA6Bu);
        int[] extra = Tokens(8, 0xC2B2AE35u);
        model.ResetKVCache();
        var outputs = new List<float[]> { Keep(model.Forward(t)) };
        for (int i = 0; i < 4; i++) outputs.Add(Keep(model.Forward(new[] { extra[i] })));
        Assert.True(model.TryTruncateKVCache(290), "the rewind to 290 was refused");
        outputs.Add(Keep(model.Forward(t[290..300])));
        for (int i = 4; i < 8; i++) outputs.Add(Keep(model.Forward(new[] { extra[i] })));
        return new Result(outputs);
    }

    internal const int GreedySteps = 40;

    private static Result GreedyScript(ModelBase model)
    {
        int[] t = Tokens(48, 0x1B873593u);
        model.ResetKVCache();
        float[] last = Keep(model.Forward(t));
        var outputs = new List<float[]> { last };
        var tokens = new int[GreedySteps];
        for (int i = 0; i < GreedySteps; i++)
        {
            tokens[i] = ArgMax(last);
            last = Keep(model.Forward(new[] { tokens[i] }));
            outputs.Add(last);
        }
        return new Result(outputs, tokens);
    }

    internal const int DsparkRounds = 6;

    /// <summary>Speculation by hand on the legacy drafter (<see cref="ISpeculativeModel"/>): each round drafts a block from the
    /// greedy anchor, verifies [anchor, drafts] in one call with every row's logits, accepts the drafts the verify rows' argmax
    /// confirm and rewinds the rest. Tokens: per round the anchor, the drafts and the accepted count; Extra: the confidences.</summary>
    internal static Result DsparkScript(ModelBase model, int blockSize, int promptTokens)
    {
        var spec = (ISpeculativeModel)model;
        Assert.True(spec.HasDraftHead, "the DSpark drafter did not attach");
        int block = spec.DraftBlockSize;
        Assert.Equal(blockSize, block);
        int vocab = model.Config.VocabSize;
        int[] prompt = Tokens(promptTokens, 0x6C8E9CF5u);
        model.ResetKVCache();
        var outputs = new List<float[]>();
        var hidden = new float[Math.Max(1, spec.SpecFeatureSize)];
        var prefill = new float[vocab];
        spec.SpecForward(prompt, hidden, prefill, false);
        float[] last = Keep(prefill);
        outputs.Add(last);
        var tokens = new List<int>();
        var confidences = new List<float>();
        int length = prompt.Length;
        for (int round = 0; round < DsparkRounds; round++)
        {
            int anchor = ArgMax(last);
            var drafts = new int[block];
            var conf = new float[block];
            int drafted = spec.DraftBlock(anchor, hidden, length, drafts, conf);
            Assert.InRange(drafted, 1, block);
            int window = Math.Min(drafted, spec.SpecMaxDraftTokens);
            int[] verify = new[] { anchor }.Concat(drafts.Take(window)).ToArray();
            var rows = new float[verify.Length * vocab];
            spec.SpecForward(verify, new float[verify.Length * Math.Max(1, spec.SpecFeatureSize)], rows, true);
            int accepted = 0;
            while (accepted < window && ArgMax(rows[(accepted * vocab)..((accepted + 1) * vocab)]) == drafts[accepted]) accepted++;
            for (int r = 0; r < verify.Length; r++) outputs.Add(rows[(r * vocab)..((r + 1) * vocab)]);
            tokens.Add(anchor);
            tokens.AddRange(drafts.Take(drafted));
            tokens.Add(accepted);
            confidences.AddRange(conf.Take(drafted));
            length += 1 + accepted;
            if (accepted < window) spec.SpecRewindCache(length);
            last = rows[(accepted * vocab)..((accepted + 1) * vocab)];
        }
        return new Result(outputs, tokens.ToArray(), confidences.ToArray());
    }

    /// <summary>The contexts of <see cref="DsparkFreshScript"/>: a prompt of <paramref name="promptTokens"/> tokens, then
    /// <see cref="DsparkRounds"/> contexts each a few tokens longer (fixed ids, no model's choice); the anchor after each.</summary>
    internal static (int[] Context, int Anchor)[] DsparkFreshContexts(int promptTokens)
    {
        int[] tail = Tokens(DsparkRounds * 6 + 1, 0x3C6EF372u);
        var contexts = new (int[], int)[DsparkRounds];
        int[] prompt = Tokens(promptTokens, 0x6C8E9CF5u);
        for (int r = 0; r < DsparkRounds; r++)
        {
            int extra = r * 6 - r % 2;   // 0, 5, 12, 17, 24, 29
            contexts[r] = (prompt.Concat(tail.Take(extra)).ToArray(), tail[extra]);
        }
        return contexts;
    }

    /// <summary>
    /// The drafter after a fresh prefill: per context of <see cref="DsparkFreshContexts"/>, the cache reset, the context forwarded
    /// in one speculative call (its last row's features the carry), then one block drafted from the anchor. Outputs: each
    /// prefill's last logits; Tokens: each block's drafts; Extra: their confidences.
    /// </summary>
    internal static Result DsparkFreshScript(ModelBase model, int blockSize, int promptTokens)
    {
        var spec = (ISpeculativeModel)model;
        Assert.True(spec.HasDraftHead, "the DSpark drafter did not attach");
        Assert.Equal(blockSize, spec.DraftBlockSize);
        int vocab = model.Config.VocabSize, feat = Math.Max(1, spec.SpecFeatureSize);
        var outputs = new List<float[]>();
        var tokens = new List<int>();
        var confidences = new List<float>();
        foreach (var (context, anchor) in DsparkFreshContexts(promptTokens))
        {
            model.ResetKVCache();
            var carry = new float[feat];
            var logits = new float[vocab];
            spec.SpecForward(context, carry, logits, false);
            outputs.Add(Keep(logits));
            var drafts = new int[blockSize];
            var conf = new float[blockSize];
            Assert.Equal(blockSize, spec.DraftBlock(anchor, carry, context.Length, drafts, conf));
            tokens.AddRange(drafts);
            confidences.AddRange(conf);
        }
        return new Result(outputs, tokens.ToArray(), confidences.ToArray());
    }

    internal const int DsparkGreedyTokens = 24;

    /// <summary>The shared block speculator (<see cref="SpeculativeDecoder"/>) over the legacy drafter: its output must be plain
    /// greedy (asserted here, against a plain run on the same model). Outputs: the plain run's logits; Tokens: the tokens, then
    /// drafted and accepted counts.</summary>
    internal static Result DsparkGreedyScript(ModelBase model, int blockSize, int promptTokens = 40)
    {
        var spec = (ISpeculativeModel)model;
        int[] prompt = Tokens(promptTokens, 0x6C8E9CF5u);
        model.ResetKVCache();
        float[] last = Keep(model.Forward(prompt));
        var outputs = new List<float[]> { last };
        var plain = new List<int>();
        for (int i = 0; i < DsparkGreedyTokens; i++)
        {
            plain.Add(ArgMax(last));
            if (i + 1 < DsparkGreedyTokens)
            {
                last = Keep(model.Forward(new[] { plain[^1] }));
                outputs.Add(last);
            }
        }
        model.ResetKVCache();
        var decoder = new SpeculativeDecoder(spec, new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.Block,
            MaxDraftTokens = blockSize - 1, MaxDraftTokensExplicit = true, MinDraftProb = 0f,
        }) { AdaptiveSpeculation = false, PrefillChunkSize = 32 };
        List<int> speculative = decoder.GenerateGreedy(prompt, DsparkGreedyTokens, isStopToken: _ => false);
        Assert.True(decoder.TokensDrafted > 0, "the block speculator drafted nothing");
        Assert.Equal(plain, speculative);
        return new Result(outputs, plain.Concat(new[] { (int)decoder.TokensDrafted, (int)decoder.TokensAccepted }).ToArray());
    }

    // ---------------------------------------------------------------- vision (stage S7)

    /// <summary>What a vision script needs from the model under test: the tower's span rows of an image's patches (START, each
    /// merged row and a NEWLINE, END; [rows * text width]) and the queueing of span rows at a forward row. The legacy and the
    /// runtime models register theirs (<see cref="VisionOf"/>).</summary>
    internal sealed record VisionAccess(Func<float[], int, int, float[]> Encode, Action<float[], int, int> Queue);

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ModelBase, VisionAccess> s_vision = new();

    internal static void RegisterVision(ModelBase model, VisionAccess access) => s_vision.AddOrUpdate(model, access);

    private static VisionAccess VisionOf(ModelBase model)
        => s_vision.TryGetValue(model, out VisionAccess access) ? access
            : throw new InvalidOperationException($"{model.GetType().Name} has no vision access registered for a vision case");

    /// <summary>The text ids' logits (ids 0..255): the vision fixture's other ids have zero output rows, so their logits are
    /// exactly 0 (checked) and these are the whole answer.</summary>
    internal static float[] TextLogits(float[] logits)
    {
        if (logits.Length == Dsv41PrefillSplitFixture.Vocab) return (float[])logits.Clone();
        Assert.Equal(Dsv41PrefillSplitFixture.VisionVocab, logits.Length);
        for (int i = Dsv41PrefillSplitFixture.Vocab; i < logits.Length; i++)
            if (logits[i] != 0f) Assert.Fail($"logit {i} is {logits[i]}: the vision fixture's ids past {Dsv41PrefillSplitFixture.Vocab} have zero output rows");
        return logits[..Dsv41PrefillSplitFixture.Vocab];
    }

    /// <summary>A forward of <paramref name="tokens"/> whose image placeholders carry <paramref name="images"/>' span rows,
    /// each queued at its offset in this call; returns the text logits.</summary>
    private static float[] ForwardWithImages(ModelBase model, int[] tokens, params (int Offset, float[] Rows)[] images)
    {
        VisionAccess vision = VisionOf(model);
        foreach (var (offset, rows) in images)
        {
            int count = rows.Length / Dsv41VisionFixture.TextDim;
            for (int i = 0; i < count; i++) Assert.Equal(Dsv41PrefillSplitFixture.ImageToken, tokens[offset + i]);
            vision.Queue(rows, count, offset);
        }
        return TextLogits(model.Forward(tokens));
    }

    /// <summary>Text ids, then <paramref name="spanRows"/> image placeholders, then text ids: (tokens, the span's offset).</summary>
    private static (int[] Tokens, int Offset) WithSpan(int[] before, int spanRows, int[] after)
    {
        var tokens = new int[before.Length + spanRows + after.Length];
        before.CopyTo(tokens, 0);
        Array.Fill(tokens, Dsv41PrefillSplitFixture.ImageToken, before.Length, spanRows);
        after.CopyTo(tokens, before.Length + spanRows);
        return (tokens, before.Length);
    }

    private static float[] EncodeImage(ModelBase model, int index)
    {
        var (rows, columns, seed) = Dsv41VisionFixture.Images[index];
        float[] span = VisionOf(model).Encode(Dsv41VisionFixture.Patches(rows, columns, seed), rows, columns);
        Assert.Equal(Dsv41VisionFixture.SpanRows(rows, columns) * Dsv41VisionFixture.TextDim, span.Length);
        Assert.All(span, v => Assert.True(float.IsFinite(v), "a non-finite image row value"));
        return span;
    }

    /// <summary><c>tower-*</c>: every test image's span rows (each row an output of the text width).</summary>
    private static Result TowerScript(ModelBase model)
    {
        var outputs = new List<float[]>();
        for (int i = 0; i < Dsv41VisionFixture.Images.Length; i++)
        {
            float[] span = EncodeImage(model, i);
            for (int r = 0; r < span.Length / Dsv41VisionFixture.TextDim; r++)
                outputs.Add(span[(r * Dsv41VisionFixture.TextDim)..((r + 1) * Dsv41VisionFixture.TextDim)]);
        }
        return new Result(outputs);
    }

    /// <summary>The image prompt: 20 text ids, the first image's span, 12 text ids.</summary>
    private static (int[] Tokens, int Offset, float[] Span) ImagePrompt(ModelBase model)
    {
        float[] span = EncodeImage(model, 0);
        var (tokens, offset) = WithSpan(Tokens(20, 0x27D4EB2Fu), span.Length / Dsv41VisionFixture.TextDim, Tokens(12, 0x165667B1u));
        return (tokens, offset, span);
    }

    /// <summary><c>image*</c>: the image prompt in one call, then 8 decode steps.</summary>
    private static Result ImageScript(ModelBase model)
    {
        var (tokens, offset, span) = ImagePrompt(model);
        int[] decode = Tokens(DecodeSteps, 0xD3A2646Cu);
        model.ResetKVCache();
        var outputs = new List<float[]> { ForwardWithImages(model, tokens, (offset, span)) };
        foreach (int t in decode) outputs.Add(TextLogits(model.Forward(new[] { t })));
        return new Result(outputs);
    }

    /// <summary><c>image-greedy</c>: the image prompt, then 24 greedy steps over the text ids.</summary>
    private static Result ImageGreedyScript(ModelBase model)
    {
        var (tokens, offset, span) = ImagePrompt(model);
        model.ResetKVCache();
        float[] last = ForwardWithImages(model, tokens, (offset, span));
        var outputs = new List<float[]> { last };
        var chosen = new int[24];
        for (int i = 0; i < chosen.Length; i++)
        {
            chosen[i] = ArgMax(last);
            last = TextLogits(model.Forward(new[] { chosen[i] }));
            outputs.Add(last);
        }
        return new Result(outputs, chosen);
    }

    /// <summary><c>image-greedy</c> teacher-forced: the image prompt, then <paramref name="tokens"/> one at a time (the frozen
    /// greedy tokens), every logit row kept; Tokens are <paramref name="tokens"/>.</summary>
    internal static Result ImageGreedyTeacherForced(ModelBase model, int[] tokens)
    {
        var (prompt, offset, span) = ImagePrompt(model);
        model.ResetKVCache();
        var outputs = new List<float[]> { ForwardWithImages(model, prompt, (offset, span)) };
        foreach (int t in tokens) outputs.Add(TextLogits(model.Forward(new[] { t })));
        return new Result(outputs, tokens);
    }

    /// <summary><c>image-calls</c>: a 200-token text call (past YOCO's keep), then a call of the second image's span and 30 text
    /// ids, then a call of 6 text ids, the third image's span and 4 text ids, then 6 decode steps: image spans after text, in
    /// later calls, and the Engram history across them.</summary>
    private static Result ImageCallsScript(ModelBase model)
    {
        float[] second = EncodeImage(model, 1), third = EncodeImage(model, 2);
        int[] text = Tokens(200, 0x9E3779B9u);
        var (call2, at2) = WithSpan(Array.Empty<int>(), second.Length / Dsv41VisionFixture.TextDim, Tokens(30, 0x7FEB352Du));
        var (call3, at3) = WithSpan(Tokens(6, 0x846CA68Bu), third.Length / Dsv41VisionFixture.TextDim, Tokens(4, 0x2545F491u));
        model.ResetKVCache();
        var outputs = new List<float[]>
        {
            TextLogits(model.Forward(text)),
            ForwardWithImages(model, call2, (at2, second)),
            ForwardWithImages(model, call3, (at3, third)),
        };
        foreach (int t in Tokens(6, 0x1B873593u)) outputs.Add(TextLogits(model.Forward(new[] { t })));
        return new Result(outputs);
    }

    /// <summary><c>image-rewind</c>: 30 text ids, the first image's span and 40 text ids in one call, 4 decode steps; a rewind to
    /// 30 (before the span); the span again with 8 other text ids in one call, then 4 decode steps.</summary>
    private static Result ImageRewindScript(ModelBase model)
    {
        float[] span = EncodeImage(model, 0);
        int spanRows = span.Length / Dsv41VisionFixture.TextDim;
        int[] before = Tokens(30, 0x85EBCA6Bu);
        var (prompt, offset) = WithSpan(before, spanRows, Tokens(40, 0xC2B2AE35u));
        var (again, againOffset) = WithSpan(Array.Empty<int>(), spanRows, Tokens(8, 0x27D4EB2Fu));
        int[] decode = Tokens(8, 0x165667B1u);
        model.ResetKVCache();
        var outputs = new List<float[]> { ForwardWithImages(model, prompt, (offset, span)) };
        for (int i = 0; i < 4; i++) outputs.Add(TextLogits(model.Forward(new[] { decode[i] })));
        Assert.True(model.TryTruncateKVCache(before.Length), $"the rewind to {before.Length} (before the image span) was refused");
        outputs.Add(ForwardWithImages(model, again, (againOffset, span)));
        for (int i = 4; i < 8; i++) outputs.Add(TextLogits(model.Forward(new[] { decode[i] })));
        return new Result(outputs);
    }

    /// <summary>The KV cache type every case runs with (flow-scoped, so no other test sees it); legacy DeepSeek stores F16.</summary>
    internal const KvCacheDtype CaseKvDtype = KvCacheDtype.F16;

    // ---------------------------------------------------------------- the store

    /// <summary>A frozen case on one lane: the fixture (and drafter) it ran on, the KV cache type, its outputs and tokens.</summary>
    internal sealed record Case(string Lane, string FixtureSha256, string DrafterSha256, string KvDtype, Frozen[] Outputs, int[] Tokens, float[] Extra,
        string CompanionSha256 = null);

    internal static JsonObject CaseJson(string fixtureSha, string drafterSha, Result result, string companionSha = null) => new()
    {
        ["fixtureSha256"] = fixtureSha,
        ["drafterSha256"] = drafterSha,
        ["companionSha256"] = companionSha,
        ["kvDtype"] = CaseKvDtype.ToString(),
        ["tokens"] = result.Tokens == null ? null : new JsonArray(result.Tokens.Select(t => (JsonNode)t).ToArray()),
        ["extra"] = result.Extra == null ? null : new JsonArray(result.Extra.Select(v => (JsonNode)(double)v).ToArray()),
        ["outputs"] = new JsonArray(result.Outputs.Select(o => (JsonNode)Frozen.Of(o).ToJson()).ToArray()),
    };

    private static readonly Lazy<Dictionary<string, Dictionary<string, Case>>> s_lanes = new(Load);

    private static Dictionary<string, Dictionary<string, Case>> Load()
    {
        var lanes = new Dictionary<string, Dictionary<string, Case>>(StringComparer.Ordinal);
        var asm = typeof(DeepSeekGoldens).Assembly;
        foreach (string name in asm.GetManifestResourceNames().Where(n => n.StartsWith(ResourcePrefix, StringComparison.Ordinal)))
        {
            using Stream s = asm.GetManifestResourceStream(name)!;
            using JsonDocument doc = JsonDocument.Parse(s);
            string lane = doc.RootElement.GetProperty("lane").GetString();
            lanes[lane] = ParseCases(lane, doc.RootElement.GetProperty("cases"));
        }
        return lanes;
    }

    internal static Dictionary<string, Case> ParseCases(string lane, JsonElement cases)
    {
        var parsed = new Dictionary<string, Case>(StringComparer.Ordinal);
        foreach (JsonProperty c in cases.EnumerateObject())
        {
            JsonElement v = c.Value;
            int[] tokens = v.TryGetProperty("tokens", out JsonElement tk) && tk.ValueKind == JsonValueKind.Array
                ? tk.EnumerateArray().Select(x => x.GetInt32()).ToArray() : null;
            float[] extra = v.TryGetProperty("extra", out JsonElement ex) && ex.ValueKind == JsonValueKind.Array
                ? ex.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray() : null;
            string drafter = v.TryGetProperty("drafterSha256", out JsonElement d) && d.ValueKind == JsonValueKind.String ? d.GetString() : null;
            string companion = v.TryGetProperty("companionSha256", out JsonElement cs) && cs.ValueKind == JsonValueKind.String ? cs.GetString() : null;
            parsed[c.Name] = new Case(lane, v.GetProperty("fixtureSha256").GetString(), drafter, v.GetProperty("kvDtype").GetString(),
                v.GetProperty("outputs").EnumerateArray().Select(Frozen.FromJson).ToArray(), tokens, extra, companion);
        }
        return parsed;
    }

    internal static IReadOnlyCollection<string> Lanes => s_lanes.Value.Keys;

    internal static IReadOnlyDictionary<string, Case> CasesOf(string lane) => s_lanes.Value[lane];

    /// <summary>The lane a backend runs on here (<see cref="MuseGlimmerGoldens.LaneKey"/>). Legacy DeepSeek runs ggml_metal from a
    /// process pinned to ggml_cpu, where the Metal device cannot be named; on Apple silicon the Metal device is the chip, which
    /// is the CPU's name.</summary>
    internal static string LaneKey(BackendType backend)
    {
        string lane = MuseGlimmerGoldens.LaneKey(backend);
        if (backend == BackendType.GgmlMetal && lane.EndsWith("|?", StringComparison.Ordinal) && OperatingSystem.IsMacOS())
            lane = lane[..^1] + MuseGlimmerGoldens.LaneKey(BackendType.Cpu).Split('|')[2];
        return lane;
    }

    /// <summary>The backend part of a lane key (<c>cpu</c>, <c>ggml_cpu</c>, <c>ggml_metal</c>, ...).</summary>
    internal static string BackendOf(string lane) => lane.Split('|')[0];

    /// <summary>Whether <paramref name="backend"/>'s lane was frozen on this host (its key, runtime identifier and device
    /// included). Elsewhere <see cref="Find"/> answers with the same backend's lane from another host - the PR lane's linux-x64
    /// and linux-arm64 runners, which were never frozen (the legacy that froze the lanes left with stage S11) - so a spread
    /// read from it was measured on another host's kernels.</summary>
    internal static bool FrozenOnThisHost(BackendType backend) => s_lanes.Value.ContainsKey(LaneKey(backend));

    /// <summary>The names a lane must hold: every case its backend serves, and on a GGML lane every V4.1 case but DSpark's
    /// again under YOCO's default (DSpark's drafter reads layers YOCO would skip, so the loader turns YOCO off with it). The
    /// managed and the direct-CUDA executors have no YOCO: their lanes hold the exact runs only.</summary>
    internal static IEnumerable<string> RequiredNames(BackendType backend)
    {
        foreach (CaseSpec spec in Cases.Where(c => c.RunsOn(backend)))
        {
            yield return spec.Name;
            if (HasYoco(backend) && spec.HasYocoVariant)
                yield return spec.Name + YocoSuffix;
        }
    }

    /// <summary>Whether legacy V4.1 runs YOCO bounded replay on <paramref name="backend"/> (the native GGML executor only).</summary>
    internal static bool HasYoco(BackendType backend) => backend is not (BackendType.Cpu or BackendType.Cuda);

    internal static BackendType BackendTypeOf(string backendName) => backendName switch
    {
        "cpu" => BackendType.Cpu,
        "ggml_cpu" => BackendType.GgmlCpu,
        "ggml_metal" => BackendType.GgmlMetal,
        "ggml_cuda" => BackendType.GgmlCuda,
        "ggml_vulkan" => BackendType.GgmlVulkan,
        "cuda" => BackendType.Cuda,
        "mlx" => BackendType.Mlx,
        _ => throw new ArgumentOutOfRangeException(nameof(backendName)),
    };

    /// <summary>The frozen case for this lane; where this lane was never frozen, the same backend's on this runtime identifier
    /// first, then the same backend's on another one. Never another backend's: lanes are not compared with each other (each
    /// backend rounds its own way, docs/design/deepseek-unified.md section 6). Null when the backend was never frozen.</summary>
    internal static Case Find(string caseName, string lane)
    {
        var all = s_lanes.Value;
        if (all.TryGetValue(lane, out var mine) && mine.TryGetValue(caseName, out Case exact)) return exact;
        string[] parts = lane.Split('|');
        foreach (var (key, cases) in all.Where(kv => kv.Key.Split('|')[0] == parts[0])
                     .OrderBy(kv => kv.Key.Split('|').ElementAtOrDefault(1) == parts.ElementAtOrDefault(1) ? 0 : 1)
                     .ThenBy(kv => kv.Key, StringComparer.Ordinal))
            if (cases.TryGetValue(caseName, out Case c)) return c;
        return null;
    }

    /// <summary>
    /// Holds <paramref name="got"/> to the frozen case: byte for byte when <paramref name="bytes"/>, else every output within
    /// <paramref name="bound"/> in relative L2 and in largest difference over the largest frozen magnitude; a greedy or
    /// speculative case's tokens must be the frozen ones (a later stage that compares a different engine applies the near-tie
    /// rule of docs/design/deepseek-unified.md section 6.1 instead, from the frozen logits). Returns a line saying what was
    /// checked.
    /// </summary>
    internal static string Check(Case frozen, string caseName, string fixtureSha, string drafterSha, Result got, bool bytes, double bound,
        string companionSha = null)
    {
        Assert.True(frozen != null, $"no frozen legacy output for {caseName} on this backend (lanes: {string.Join("; ", Lanes)}); " +
            "the legacy engines that froze the lanes were removed, so a lane without goldens cannot be frozen any more");
        Assert.True(frozen.FixtureSha256 == fixtureSha,
            $"{caseName}: the synthetic fixture is not the one the legacy outputs were frozen from ({fixtureSha} vs {frozen.FixtureSha256}); " +
            "a fixture generator change needs new reference outputs");
        Assert.True(frozen.DrafterSha256 == drafterSha, $"{caseName}: the drafter is not the one the outputs were frozen with");
        Assert.True(frozen.CompanionSha256 == companionSha, $"{caseName}: the vision companion is not the one the outputs were frozen with");
        Assert.Equal(frozen.Outputs.Length, got.Outputs.Count);
        double worstL2 = 0, worstMax = 0;
        for (int i = 0; i < got.Outputs.Count; i++)
        {
            Frozen want = frozen.Outputs[i];
            Assert.All(got.Outputs[i], v => Assert.True(float.IsFinite(v), $"{caseName} output {i}: a non-finite logit"));
            if (bytes)
            {
                Assert.True(want.Sha256 == MuseGlimmerGoldens.Sha(got.Outputs[i]),
                    $"{caseName} output {i}: not the bytes frozen on {frozen.Lane} (relL2 {MuseGlimmerGoldens.Distance(want.Values, got.Outputs[i]).RelL2:E3})");
                continue;
            }
            var (relL2, relMax) = MuseGlimmerGoldens.Distance(want.Values, got.Outputs[i]);
            worstL2 = Math.Max(worstL2, relL2);
            worstMax = Math.Max(worstMax, relMax);
            Assert.True(relL2 <= bound && relMax <= bound,
                $"{caseName} output {i}: relL2 {relL2:E3}, largest difference {relMax:E3} of the largest frozen value, from the " +
                $"outputs frozen on {frozen.Lane}; bound {bound:E1}");
        }
        if (frozen.Tokens != null || got.Tokens != null)
            Assert.True(frozen.Tokens != null && got.Tokens != null && frozen.Tokens.SequenceEqual(got.Tokens),
                $"{caseName}: tokens {Show(got.Tokens)} are not the ones frozen on {frozen.Lane}: {Show(frozen.Tokens)}");
        if (bytes && frozen.Extra != null)
            Assert.True(got.Extra != null && frozen.Extra.SequenceEqual(got.Extra), $"{caseName}: the drafter's confidences moved");
        return bytes
            ? $"{caseName}: {got.Outputs.Count} outputs byte for byte the ones frozen on this lane"
            : $"{caseName}: {got.Outputs.Count} outputs within {bound:E1} of the ones frozen on {frozen.Lane} (worst relL2 {worstL2:E3}, largest difference {worstMax:E3})";
    }

    private static string Show(int[] tokens) => tokens == null ? "(none)" : string.Join(",", tokens);
}
