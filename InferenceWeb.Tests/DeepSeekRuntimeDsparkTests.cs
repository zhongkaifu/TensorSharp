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
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// DSpark on the runtime families (stage S6 of docs/design/deepseek-unified.md): the shared block drafter's family-block
/// backbone over the three drafter layouts (V4's <c>deepseek4-dspark</c>, V4.1's <c>deepseek41-dspark</c> and the 1017's
/// <c>dflash</c> export), held to
/// <list type="bullet">
/// <item>the legacy's frozen drafter goldens (<see cref="DeepSeekGoldens"/>' <c>dspark</c> cases, frozen on ggml_cpu, the only
/// Mac lane the legacy drafts on): each round teacher-forced on the frozen anchor and drafts, the prefill and verify rows by the
/// section 6.1 Q8_0 gates, our drafts equal to the frozen ones up to a near-tie of our drafter's own column, and the
/// confidences close;</item>
/// <item>the runtime's own plain greedy on every lane (lossless: bit for bit where a verify row is a decode row on the lane, else
/// equal up to a near-tie), alone and several requests at once through the engine (the batched verify);</item>
/// <item>a verify's rejected rows leaving no trace: the rows after a rejection are a fresh prefill's;</item>
/// <item>the loader's refusals (a layout another target's, a dflash export without the target's record) and V4.1's YOCO rule.</item>
/// </list>
/// </summary>
public sealed class DeepSeekRuntimeDsparkTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv4-dspark-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The runtime family over <paramref name="fixture"/>'s checkpoint with the <paramref name="layout"/> drafter,
    /// V4.1's YOCO at the legacy's default (<paramref name="yoco"/>) or off.</summary>
    internal static StandardDecoderModel Create(string fixture, string layout, BackendType backend, string dir, bool yoco = false,
        int layerSplit = 1)
    {
        Directory.CreateDirectory(dir);
        string path = DeepSeekGoldens.WriteFixture(fixture, Path.Combine(dir, fixture));
        string drafter = layout == null ? null : DeepSeekGoldens.WriteDrafter(Path.Combine(dir, layout), layout);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = yoco ? null : 0;
        try
        {
            ModelBase model = DeepSeekGoldens.IsV41(fixture)
                ? DeepSeek41Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: layerSplit, draftModelPath: drafter)
                : DeepSeek4Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: layerSplit, draftModelPath: drafter);
            return (StandardDecoderModel)model;
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
        }
    }

    // ---------------------------------------------------------------- the frozen drafter goldens

    /// <summary>The frozen DSpark cases (the drafting scripts', not the greedy one's) a backend's lane holds, exact and YOCO.</summary>
    private static TheoryData<string, bool> DsparkCasesOn(BackendType backend)
    {
        var data = new TheoryData<string, bool>();
        string lane = DeepSeekGoldens.LaneKey(backend);
        foreach (var c in DeepSeekGoldens.Cases.Where(c => c.Drafter && !c.Name.EndsWith("-greedy", StringComparison.Ordinal)))
        {
            if (DeepSeekGoldens.Find(c.Name, lane) is { } exact && exact.Lane == lane) data.Add(c.Name, false);
            if (DeepSeekGoldens.Find(c.Name + DeepSeekGoldens.YocoSuffix, lane) is { } yoco && yoco.Lane == lane) data.Add(c.Name, true);
        }
        return data;
    }

    public static TheoryData<string, bool> GgmlCpuDsparkCases() => DsparkCasesOn(BackendType.GgmlCpu);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(GgmlCpuDsparkCases))]
    public void DrafterOnGgmlCpuMatchesFrozenLegacy(string caseName, bool yoco) => VerifyDrafter(BackendType.GgmlCpu, caseName, yoco);

    private void VerifyDrafter(BackendType backend, string caseName, bool yoco)
    {
        DeepSeekGoldens.CaseSpec spec = DeepSeek4RuntimeGoldensTests.Spec(caseName);
        int prompt = caseName.Contains("/dflash", StringComparison.Ordinal) ? 200 : 40;
        // The F32 fixtures hold the drafter strictly (their trunks agree to float rounding); on Q8_0 the trunks' own ~2e-2 apart
        // move the drafter's features, so its choices there are reported, the outputs gated.
        bool strict = DeepSeekGoldens.WeightsFixture(spec.Fixture).EndsWith("-f32", StringComparison.Ordinal);
        bool fresh = caseName.EndsWith("-fresh", StringComparison.Ordinal);
        var notes = new List<string>();
        DeepSeek4RuntimeGoldensTests.VerifyCase(output, backend, caseName, yoco ? caseName + DeepSeekGoldens.YocoSuffix : caseName,
            (fixture, b, script) =>
            {
                using StandardDecoderModel model = Create(fixture, spec.DrafterLayout, b, _dir, yoco);
                Assert.True(model.HasDFlash && model.DFlashSettings.FamilyBlocks, $"{caseName}: no family-block drafter attached");
                var result = script(model);
                Assert.Null(model.GraphBlockDraftDeclineReason);
                return (MuseGlimmerGoldens.FileSha(DeepSeekGoldens.WriteFixture(fixture, Path.Combine(_dir, fixture))), result);
            },
            scriptOf: frozen => fresh
                ? m => FreshDrafts(m, frozen, prompt, DrafterTie(backend, spec.Fixture), notes, strict)
                : m => TeacherForcedDspark(m, frozen, prompt, DrafterTie(backend, spec.Fixture), notes),
            // V4.1's F32 trunk outputs over these 200-229-token prompts: within S3's measured runtime-vs-legacy worst on this lane
            // (1.0e-3 at v41-f32/sparse and steps-uneven, its allowance 5); these outputs are the trunk's, the drafter's are its drafts.
            f32Floor: DeepSeekGoldens.IsV41(spec.Fixture) ? 1.1e-3 : 0);
        foreach (string note in notes) output.WriteLine(note);
    }

    /// <summary>The near-tie bound of a drafter column on a lane: twice the lane's legacy chunking spread times the column's
    /// largest magnitude (section 6.1's synthetic rule), as a share.</summary>
    private static double DrafterTie(BackendType backend, string fixture)
        => 2 * DeepSeek4RuntimeGoldensTests.LegacyChunkingSpread(DeepSeekGoldens.LaneKey(backend), DeepSeekGoldens.WeightsFixture(fixture));

    /// <summary>
    /// The legacy's DSpark script (<see cref="DeepSeekGoldens.DsparkScript"/>) teacher-forced on the frozen rounds: the prompt
    /// through the speculative forward (its last row's features the carry), then each round our drafter's block from the frozen
    /// anchor (compared with the frozen drafts up to a near-tie of our column, which <paramref name="notes"/> record), the frozen
    /// window verified, the frozen accepted rows committed into the drafter's ring (their feature rows, the shared speculator's
    /// catch-up) and the rest rewound. Outputs: the prefill's logits and every verify row's, as the legacy's.
    /// </summary>
    private static DeepSeekGoldens.Result TeacherForcedDspark(ModelBase model, DeepSeekGoldens.Case frozen, int promptTokens, double tie,
        List<string> notes)
    {
        var spec = (ISpeculativeModel)model;
        var runtime = (StandardDecoderModel)model;
        runtime.DFlashTraceForTests = true;
        int block = spec.DraftBlockSize, vocab = model.Config.VocabSize, feat = spec.SpecFeatureSize;
        int[] prompt = DeepSeekGoldens.Tokens(promptTokens, 0x6C8E9CF5u);
        model.ResetKVCache();
        var carry = new float[feat];
        var prefill = new float[vocab];
        spec.SpecForward(prompt, carry, prefill, false);
        var outputs = new List<float[]> { (float[])prefill.Clone() };
        var tokens = new List<int>();
        var confidences = new List<float>();
        int length = prompt.Length, at = 0, compared = 0, equal = 0, later = 0, laterEqual = 0;
        double worstConfidence = 0;
        for (int round = 0; round < DeepSeekGoldens.DsparkRounds; round++)
        {
            int anchor = frozen.Tokens[at];
            int[] wantDrafts = frozen.Tokens[(at + 1)..(at + 1 + block)];
            int accepted = frozen.Tokens[at + 1 + block];
            float[] wantConf = frozen.Extra[(round * block)..((round + 1) * block)];
            at += block + 2;

            var drafts = new int[block];
            var conf = new float[block];
            int drafted = spec.DraftBlock(anchor, carry, length, drafts, conf);
            Assert.Equal(block, drafted);
            var trace = runtime.LastDFlashTraceForTests;
            // After the first verify the legacy's ring rows are its verify call's (the legacy's rows of one position from a
            // 6-row verify, a 1-row step and a prompt call differ by its chunking spread, and its drafter's choices with them;
            // the runtime's do not): those rounds are reported, and DsparkFreshScript's cases hold the drafter there.
            if (round > 0)
            {
                later += block;
                laterEqual += drafts.Zip(wantDrafts, (x, y) => x == y ? 1 : 0).Sum();
            }
            for (int e = 0; e < block && round == 0; e++)
            {
                compared++;
                if (drafts[e] == wantDrafts[e])
                {
                    equal++;
                    worstConfidence = Math.Max(worstConfidence, Math.Abs(conf[e] - wantConf[e]));
                    continue;
                }
                float[] column = trace[e].Logits;
                float largest = column.Max(Math.Abs);
                float apart = column[drafts[e]] - column[wantDrafts[e]];
                int rank = column.Count(v => v > column[wantDrafts[e]]);
                notes.Add($"  round {round} draft {e}: ours {drafts[e]}, frozen {wantDrafts[e]} (rank {rank} in our column, {apart:E2} below ours, " +
                    $"{apart / largest:E2} of its largest; bound {tie:E2})");
                Assert.True(rank < 4 && apart <= tie * largest,
                    $"round {round} draft {e}: our drafter took {drafts[e]} where the legacy took {wantDrafts[e]} ({apart:E3} apart in our column, " +
                    $"{apart / largest:E3} of its largest, rank {rank}), not a near-tie (bound {tie:E2})");
                break;   // the rest of the block chains from a different token
            }
            tokens.Add(anchor);
            tokens.AddRange(drafts);
            tokens.Add(accepted);
            confidences.AddRange(conf);

            int window = Math.Min(block, spec.SpecMaxDraftTokens);
            int[] verify = new[] { anchor }.Concat(wantDrafts.Take(window)).ToArray();
            var rows = new float[verify.Length * vocab];
            var features = new float[verify.Length * feat];
            spec.SpecForward(verify, features, rows, true);
            for (int r = 0; r < verify.Length; r++) outputs.Add(rows[(r * vocab)..((r + 1) * vocab)]);
            spec.SpecOnVerifyAccepted(accepted, verify.Length);
            // The accepted rows into the drafter's ring (row k pairs token k with the features of the row before it), as the
            // shared speculator commits them; the next carry is the last accepted row's features.
            int kept = accepted + 1;
            var commitRows = new float[kept * feat];
            Array.Copy(carry, 0, commitRows, 0, feat);
            Array.Copy(features, 0, commitRows, feat, (kept - 1) * feat);
            spec.DraftCatchUp(verify[..kept], commitRows, length);
            Array.Copy(features, accepted * feat, carry, 0, feat);
            length += kept;
            if (accepted < window) spec.SpecRewindCache(length);
        }
        notes.Insert(0, $"{frozen.Lane}: the first block (after the prompt call, as the legacy's): {equal} of {compared} drafts equal the " +
            $"frozen ones before any parting, their confidences at most {worstConfidence:E2} from the frozen; after verifies (the legacy's " +
            $"call-shaped ring rows): {laterEqual} of {later} drafts equal the frozen");
        Assert.True(worstConfidence <= 2e-2, $"a drafted position's confidence is {worstConfidence:E3} from the frozen one");
        return new DeepSeekGoldens.Result(outputs, tokens.ToArray(), confidences.ToArray());
    }

    /// <summary>
    /// <see cref="DeepSeekGoldens.DsparkFreshScript"/> on the runtime with the drafter's choices held to the frozen ones: each
    /// block's drafts equal the frozen ones up to a near-tie of our drafter's column (the rest of that block then chains from
    /// another token), their confidences close.
    /// </summary>
    private static DeepSeekGoldens.Result FreshDrafts(ModelBase model, DeepSeekGoldens.Case frozen, int promptTokens, double tie, List<string> notes,
        bool strict)
    {
        var spec = (ISpeculativeModel)model;
        var runtime = (StandardDecoderModel)model;
        runtime.DFlashTraceForTests = true;
        int block = spec.DraftBlockSize, vocab = model.Config.VocabSize, feat = spec.SpecFeatureSize;
        var outputs = new List<float[]>();
        var tokens = new List<int>();
        var confidences = new List<float>();
        int compared = 0, equal = 0, round = 0;
        double worstConfidence = 0;
        foreach (var (context, anchor) in DeepSeekGoldens.DsparkFreshContexts(promptTokens))
        {
            model.ResetKVCache();
            var carry = new float[feat];
            var logits = new float[vocab];
            spec.SpecForward(context, carry, logits, false);
            outputs.Add((float[])logits.Clone());
            var drafts = new int[block];
            var conf = new float[block];
            Assert.Equal(block, spec.DraftBlock(anchor, carry, context.Length, drafts, conf));
            int[] want = frozen.Tokens[(round * block)..((round + 1) * block)];
            float[] wantConf = frozen.Extra[(round * block)..((round + 1) * block)];
            var trace = runtime.LastDFlashTraceForTests;
            for (int e = 0; e < block; e++)
            {
                compared++;
                if (drafts[e] == want[e])
                {
                    equal++;
                    worstConfidence = Math.Max(worstConfidence, Math.Abs(conf[e] - wantConf[e]));
                    continue;
                }
                float[] column = trace[e].Logits;
                float largest = column.Max(Math.Abs), apart = column[drafts[e]] - column[want[e]];
                int rank = column.Count(v => v > column[want[e]]);
                notes.Add($"  context {round} draft {e}: ours {drafts[e]}, frozen {want[e]} (rank {rank} in our column, {apart / largest:E2} " +
                    $"of its largest below ours; bound {tie:E2}){(strict ? "" : " - reported (Q8_0)")}");
                Assert.True(!strict || (rank < 4 && apart <= tie * largest),
                    $"context {round} draft {e}: our drafter took {drafts[e]} where the legacy took {want[e]} ({apart / largest:E3} of our " +
                    $"column's largest apart, rank {rank}), not a near-tie (bound {tie:E2})");
                break;
            }
            tokens.AddRange(drafts);
            confidences.AddRange(conf);
            round++;
        }
        notes.Insert(0, $"{frozen.Lane}: {equal} of {compared} drafts equal the frozen ones before any parting; their confidences at most " +
            $"{worstConfidence:E2} from the frozen");
        // F32: V4 within 1e-6, V4.1 within a few 1e-3 (its trunk rounds every cache commit to FP8/MXFP4/NVFP4 bins, a step function
        // that moves a long prompt's features past float rounding: S3's allowance 5); the bound 5e-3 is the measured 2.5e-3 x 2.
        Assert.True(!strict || worstConfidence <= 5e-3, $"a drafted position's confidence is {worstConfidence:E3} from the frozen one");
        return new DeepSeekGoldens.Result(outputs, tokens.ToArray(), confidences.ToArray());
    }

    // ---------------------------------------------------------------- lossless on every lane

    /// <summary>The drafter fixtures: the target fixture, the drafter layout, YOCO (the dflash drafter keeps it).</summary>
    public static TheoryData<string, string, bool> Drafters() => new()
    {
        { "v4", DeepSeekGoldens.V4Drafter, false },
        { "v41", DeepSeekGoldens.V41Drafter, false },
        { "v41-dflash", DeepSeekGoldens.DflashDrafter, false },
        { "v41-dflash", DeepSeekGoldens.DflashDrafter, true },
    };

    /// <summary>Prompts whose greedy continuations on the V4 and V4.1 fixtures hold no end-of-sequence id (1) for 24 tokens on
    /// ggml_cpu (the shared checks' default prompts end at once on these fixtures).</summary>
    private static readonly int[][] Prompts = new uint[] { 1, 2, 5 }.Select(seed => DeepSeekGoldens.Tokens(20 + (int)seed % 9, 0x1000u + seed * 7919u)).ToArray();

    /// <summary>The share of the plain logit a stream may part at on a lane whose verify rows round apart from decode rows:
    /// ggml_cpu's products give a row its bits whatever rows share its step (bit for bit there); the managed executor's
    /// multi-row products (a verify window, a prompt) and the GPU kernels round apart from one row's, so a near-tie may flip.
    /// The managed lane takes 0.1: three V4 requests at once parted at their 20th token by 8.1e-2 of the largest logit (its
    /// recomputed context's: a prompt forward, itself ~2e-2 from decode rows there), a route flip inside the network between
    /// its verify window's multi-row products and the decode rows (stage S6's report, open for the coordinator).</summary>
    private static double LosslessTie(BackendType backend) => backend == BackendType.GgmlCpu ? 0 : backend == BackendType.Cpu ? 0.1 : 5e-2;

    private void Lossless(BackendType backend, string fixture, string layout, bool yoco)
    {
        string label = $"{fixture}+{layout} {(yoco ? "yoco" : "exact")} on {backend}";
        StandardDecoderModel Make() => Create(fixture, layout, backend, _dir, yoco);
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(Make, label, maxNew: 24, tieTolerance: LosslessTie(backend),
            reference: () => Create(fixture, null, backend, _dir, yoco), prompt: Prompts[0]);
        // The trunk's own verify and rewind with drafts accepted and rejected (the random drafter's are mostly rejected).
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(Make, label + " scripted", maxNew: 24, tieTolerance: LosslessTie(backend),
            reference: () => Create(fixture, null, backend, _dir, yoco));
        output.WriteLine($"{label}: speculative greedy equals plain greedy (block drafter and scripted drafts)");
    }

    [Theory]
    [MemberData(nameof(Drafters))]
    public void DsparkIsPlainGreedyOnTheManagedBackend(string fixture, string layout, bool yoco) => Lossless(BackendType.Cpu, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(Drafters))]
    public void DsparkIsPlainGreedyOnGgmlCpu(string fixture, string layout, bool yoco) => Lossless(BackendType.GgmlCpu, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(Drafters))]
    public void DsparkIsPlainGreedyOnGgmlMetal(string fixture, string layout, bool yoco) => Lossless(BackendType.GgmlMetal, fixture, layout, yoco);

    [MlxTheory]
    [MemberData(nameof(Drafters))]
    public void DsparkIsPlainGreedyOnMlx(string fixture, string layout, bool yoco) => Lossless(BackendType.Mlx, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Drafters))]
    public void DsparkIsPlainGreedyOnGgmlCuda(string fixture, string layout, bool yoco) => Lossless(BackendType.GgmlCuda, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(Drafters))]
    public void DsparkIsPlainGreedyOnGgmlVulkan(string fixture, string layout, bool yoco) => Lossless(BackendType.GgmlVulkan, fixture, layout, yoco);

    [CudaTheory]
    [MemberData(nameof(Drafters))]
    public void DsparkIsPlainGreedyOnCuda(string fixture, string layout, bool yoco) => Lossless(BackendType.Cuda, fixture, layout, yoco);

    // ---------------------------------------------------------------- several requests at once (the batched verify)

    private Task Engine(BackendType backend, string fixture, string layout, bool yoco)
    {
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 3, MinDraftProb = 0 };
        return SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() => Create(fixture, layout, backend, _dir, yoco), options,
            $"{fixture}+{layout} {(yoco ? "yoco" : "exact")} on {backend}", prompts: Prompts, nearTie: LosslessTie(backend));
    }

    [Theory]
    [MemberData(nameof(Drafters))]
    public Task EngineSpeculationIsPlainOnTheManagedBackend(string fixture, string layout, bool yoco) => Engine(BackendType.Cpu, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(Drafters))]
    public Task EngineSpeculationIsPlainOnGgmlCpu(string fixture, string layout, bool yoco) => Engine(BackendType.GgmlCpu, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(Drafters))]
    public Task EngineSpeculationIsPlainOnGgmlMetal(string fixture, string layout, bool yoco) => Engine(BackendType.GgmlMetal, fixture, layout, yoco);

    [MlxTheory]
    [MemberData(nameof(Drafters))]
    public Task EngineSpeculationIsPlainOnMlx(string fixture, string layout, bool yoco) => Engine(BackendType.Mlx, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Drafters))]
    public Task EngineSpeculationIsPlainOnGgmlCuda(string fixture, string layout, bool yoco) => Engine(BackendType.GgmlCuda, fixture, layout, yoco);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(Drafters))]
    public Task EngineSpeculationIsPlainOnGgmlVulkan(string fixture, string layout, bool yoco) => Engine(BackendType.GgmlVulkan, fixture, layout, yoco);

    [CudaTheory]
    [MemberData(nameof(Drafters))]
    public Task EngineSpeculationIsPlainOnCuda(string fixture, string layout, bool yoco) => Engine(BackendType.Cuda, fixture, layout, yoco);

    // ---------------------------------------------------------------- a rejection leaves no trace

    /// <summary>
    /// A verify window whose drafts are rejected after the first one: the rows after the rewind (the accepted prefix's next
    /// decode rows, and the drafter's next block) are those of a fresh prefill of the same tokens in the same calls (the
    /// prompt, then the anchor and the accepted draft as one call): no cache, compressor ring or drafter ring keeps a rejected
    /// row.
    /// </summary>
    private void RejectionLeavesNoTrace(BackendType backend, string fixture, string layout)
    {
        int[] prompt = DeepSeekGoldens.Tokens(150, 0x51ED27u);
        int[] window = DeepSeekGoldens.Tokens(6, 0x2F6B1Du);   // an anchor and five drafts (the drafter's block or fewer)
        int[] after = DeepSeekGoldens.Tokens(6, 0x7A3C55u);
        (List<float[]> Rows, int[] Drafts) Run(bool verify)
        {
            using StandardDecoderModel model = Create(fixture, layout, backend, _dir);
            var spec = (ISpeculativeModel)model;
            int vocab = model.Config.VocabSize, feat = spec.SpecFeatureSize;
            var carry = new float[feat];
            spec.SpecForward(prompt, carry, new float[vocab], false);
            int length = prompt.Length;
            if (verify)
            {
                int w = Math.Min(window.Length - 1, spec.SpecMaxDraftTokens) + 1;
                var features = new float[w * feat];
                spec.SpecForward(window[..w], features, new float[w * vocab], true);
                spec.SpecOnVerifyAccepted(1, w);
                var commit = new float[2 * feat];
                Array.Copy(carry, commit, feat);
                Array.Copy(features, 0, commit, feat, feat);
                spec.DraftCatchUp(window[..2], commit, length);
                Array.Copy(features, feat, carry, 0, feat);
                spec.SpecRewindCache(length + 2);
            }
            else
            {
                var features = new float[2 * feat];
                spec.SpecForward(window[..2], features, new float[2 * vocab], true);
                var commit = new float[2 * feat];
                Array.Copy(carry, commit, feat);
                Array.Copy(features, 0, commit, feat, feat);
                spec.DraftCatchUp(window[..2], commit, length);
                Array.Copy(features, feat, carry, 0, feat);
            }
            length += 2;
            var drafts = new int[spec.DraftBlockSize];
            spec.DraftBlock(after[0], carry, length, drafts, new float[drafts.Length]);
            var rows = new List<float[]>();
            foreach (int t in after) rows.Add((float[])model.Forward(new[] { t }).Clone());
            return (rows, drafts);
        }
        var fresh = Run(verify: false);
        var rewound = Run(verify: true);
        double worst = 0;
        for (int i = 0; i < fresh.Rows.Count; i++)
        {
            var (l2, max) = MuseGlimmerGoldens.Distance(fresh.Rows[i], rewound.Rows[i]);
            worst = Math.Max(worst, Math.Max(l2, max));
        }
        output.WriteLine($"{fixture}+{layout} on {backend}: after a 6-row verify kept 2 and rewound, the next block " +
            $"[{string.Join(",", rewound.Drafts)}] (fresh [{string.Join(",", fresh.Drafts)}]) and 6 decode rows {worst:E3} from a fresh prefill's");
        Assert.Equal(fresh.Drafts, rewound.Drafts);
        // Bit for bit on the CPU lanes. On ggml_metal V4's products of the kept rows ran in a 6-row step there and in a 2-row step
        // in the fresh run (Metal's matrix and vector kernels round apart; V4.1 takes its float rows exactly): S4's measured V4
        // batched-vs-alone spread there is 1.4e-5, the bound 1e-4 (a leaked rejected row moves the outputs by 1e-2 and more).
        double bound = backend == BackendType.GgmlMetal ? 1e-4 : 0;
        Assert.True(worst <= bound, $"{fixture}+{layout}: the rows after the rewind are {worst:E3} from a fresh prefill's (bound {bound:E1})");
    }

    public static TheoryData<string, string> RejectionDrafters() => new()
    {
        { "v4", DeepSeekGoldens.V4Drafter },
        { "v41", DeepSeekGoldens.V41Drafter },
        { "v41-dflash", DeepSeekGoldens.DflashDrafter },
    };

    [Theory]
    [MemberData(nameof(RejectionDrafters))]
    public void RejectionLeavesNoTraceOnTheManagedBackend(string fixture, string layout) => RejectionLeavesNoTrace(BackendType.Cpu, fixture, layout);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(RejectionDrafters))]
    public void RejectionLeavesNoTraceOnGgmlCpu(string fixture, string layout) => RejectionLeavesNoTrace(BackendType.GgmlCpu, fixture, layout);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(RejectionDrafters))]
    public void RejectionLeavesNoTraceOnGgmlMetal(string fixture, string layout) => RejectionLeavesNoTrace(BackendType.GgmlMetal, fixture, layout);

    // ---------------------------------------------------------------- the loader

    /// <summary>Each target takes its own layouts: V4 a V4.1 drafter no, V4.1 a V4 drafter no, a dflash export only with the
    /// target's record of its noise token and Markov rank (the v41 fixture has none); each refusal names why.</summary>
    [Theory]
    [InlineData("v4", DeepSeekGoldens.V41Drafter, "not a deepseek4 DSpark drafter")]
    [InlineData("v4", DeepSeekGoldens.DflashDrafter, "not a deepseek4 DSpark drafter")]
    [InlineData("v41", DeepSeekGoldens.V4Drafter, "not a deepseek41 DSpark drafter")]
    [InlineData("v41", DeepSeekGoldens.DflashDrafter, "deepseek41.dspark.")]
    public void ADrafterOfAnotherLayoutIsRefused(string fixture, string layout, string because)
    {
        var e = Assert.ThrowsAny<NotSupportedException>(() => Create(fixture, layout, BackendType.Cpu, _dir).Dispose());
        output.WriteLine(e.Message);
        Assert.Contains(because, e.Message, StringComparison.Ordinal);
    }

    /// <summary>V4.1's YOCO with a drafter (the legacy's rule): off when the drafter reads a layer at or before the replay layer
    /// (the deepseek41-dspark fixture reads 1, 3 and 4; the replay layer is 3), kept when every target is after it (the dflash
    /// fixture reads 4).</summary>
    [Fact]
    public void YocoStaysOnOnlyWhenTheDrafterReadsLaterLayers()
    {
        using (StandardDecoderModel early = Create("v41", DeepSeekGoldens.V41Drafter, BackendType.Cpu, _dir, yoco: true))
            Assert.False(((DeepSeek41RuntimeModel)early).RowReplayActiveForTests);
        using (StandardDecoderModel late = Create("v41-dflash", DeepSeekGoldens.DflashDrafter, BackendType.Cpu, _dir, yoco: true))
            Assert.True(((DeepSeek41RuntimeModel)late).RowReplayActiveForTests);
    }
}
