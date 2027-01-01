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
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// DSpark on the runtime family (stage S6 of docs/design/deepseek-unified.md): the shared block drafter's family-block
/// backbone over V4.1's two drafter layouts (<c>deepseek41-dspark</c> and the 1017's <c>dflash</c> export; V4 left the
/// project with its <c>deepseek4-dspark</c>), held to
/// <list type="bullet">
/// <item>the legacy's frozen drafter goldens (<see cref="DeepSeekGoldens"/>' <c>dspark</c> cases, frozen on ggml_cpu, the only
/// Mac lane the legacy drafts on): each round teacher-forced on the frozen anchor and drafts, the prefill and verify rows by the
/// section 6.1 Q8_0 gates, our drafts equal to the frozen ones up to a near-tie of our drafter's own column, and the
/// confidences close;</item>
/// <item>the runtime's own plain greedy on every lane (lossless: bit for bit where a verify row is a decode row on the lane, else
/// equal up to a near-tie), alone and several requests at once through the engine (the batched verify);</item>
/// <item>a verify's rejected rows leaving no trace: the rows after a rejection are a fresh prefill's;</item>
/// <item>the loader's refusals (a layout another target's, a dflash export with no noise token, or one that disagrees with the
/// target's record), a dflash export's own noise token and Markov rank beside a target that records none, and V4.1's YOCO
/// rule.</item>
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
            return (StandardDecoderModel)DeepSeek41Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: layerSplit, draftModelPath: drafter);
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
        }
    }

    // ---------------------------------------------------------------- the frozen drafter goldens

    /// <summary>The frozen DSpark cases (the drafting scripts', not the greedy one's) a backend's lane holds, exact and YOCO: only
    /// a lane frozen on this host, so none on a host whose lane was never frozen (<see cref="FrozenDsparkTheoryAttribute"/>).</summary>
    internal static TheoryData<string, bool> DsparkCasesOn(BackendType backend)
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

    [FrozenDsparkTheory(BackendType.GgmlCpu)]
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
        // F32: within a few 1e-3 (V4.1's trunk rounds every cache commit to FP8/MXFP4/NVFP4 bins, a step function that moves a long
        // prompt's features past float rounding: S3's allowance 5); the bound 5e-3 is the measured 2.5e-3 x 2.
        Assert.True(!strict || worstConfidence <= 5e-3, $"a drafted position's confidence is {worstConfidence:E3} from the frozen one");
        return new DeepSeekGoldens.Result(outputs, tokens.ToArray(), confidences.ToArray());
    }

    // ---------------------------------------------------------------- lossless on every lane

    /// <summary>The drafter fixtures: the target fixture, the drafter layout, YOCO (the dflash drafter keeps it). The last: the
    /// dflash drafter beside a target that records no drafter (its own noise token and Markov rank).</summary>
    public static TheoryData<string, string, bool> Drafters() => new()
    {
        { "v41", DeepSeekGoldens.V41Drafter, false },
        { "v41-dflash", DeepSeekGoldens.DflashDrafter, false },
        { "v41-dflash", DeepSeekGoldens.DflashDrafter, true },
        { "v41", DeepSeekGoldens.DflashDrafterOwnNoise, true },
        { "v41", DeepSeekGoldens.DflashDrafterFp8, true },
    };

    /// <summary>Prompts whose greedy continuations on the V4.1 fixtures hold no end-of-sequence id (1) for 24 tokens on
    /// ggml_cpu (the shared checks' default prompts end at once on these fixtures).</summary>
    private static readonly int[][] Prompts = new uint[] { 1, 2, 5 }.Select(seed => DeepSeekGoldens.Tokens(20 + (int)seed % 9, 0x1000u + seed * 7919u)).ToArray();

    /// <summary>The share of the plain logit a stream may part at on a lane whose verify rows round apart from decode rows:
    /// ggml_cpu's products give a row its bits whatever rows share its step, but V4.1's exact F32 attention of a single query
    /// row runs as explicit F32 products there (S4's 3a23de82) and a verify window's as the flash kernel, so its verify rows
    /// part from its decode rows by F32 rounding, which a near-tie route or argmax may amplify (the GPU lanes' 5e-2; over host
    /// experts with a binding clamp it parted at 1.05e-2); the managed executor's multi-row products (a verify window, a
    /// prompt) and the GPU kernels round apart from one row's, so a near-tie may flip. The managed lane takes 0.1 (S6-7,
    /// accepted): three requests at once parted at their 20th token by 8.1e-2 of the largest logit (V4's fixture, measured
    /// before V4 left the project: its recomputed context's, a prompt forward itself ~2e-2 from decode rows there), a route
    /// flip inside the network between its verify window's multi-row products and the decode rows.</summary>
    private static double LosslessTie(BackendType backend) => backend == BackendType.Cpu ? 0.1 : 5e-2;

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

    // ---------------------------------------------------------------- block-scaled FP8 drafter weights

    /// <summary>
    /// magnitudedev's DSpark export stores the drafter's projections as F8_E4M3 codes beside I8 grids of UE8M0 tile scales
    /// (<see cref="DeepSeekGoldens.DflashDrafterFp8"/>); the loader widens each product exactly. The drafter then drafts what the
    /// same products written as F16 draft, bit for bit: the same drafts, confidences and verify logits.
    /// </summary>
    private void Fp8DrafterIsItsProducts(BackendType backend)
    {
        (int[] Drafts, float[] Confidence, float[] Logits) Run(string layout)
        {
            using StandardDecoderModel model = Create("v41", layout, backend, _dir, true);
            var spec = (ISpeculativeModel)model;
            int vocab = model.Config.VocabSize, feat = spec.SpecFeatureSize;
            var carry = new float[feat];
            var logits = new float[vocab];
            int[] context = Prompts[0][..^1];
            spec.SpecForward(context, carry, logits, false);
            var drafts = new int[spec.DraftBlockSize];
            var conf = new float[drafts.Length];
            spec.DraftBlock(Prompts[0][^1], carry, context.Length, drafts, conf);
            return (drafts, conf, logits);
        }
        var fp8 = Run(DeepSeekGoldens.DflashDrafterFp8);
        var f16 = Run(DeepSeekGoldens.DflashDrafterFp8AsF16);
        output.WriteLine($"FP8 drafter on {backend}: drafts [{string.Join(",", fp8.Drafts)}], its F16 products' [{string.Join(",", f16.Drafts)}]");
        Assert.Equal(f16.Drafts, fp8.Drafts);
        Assert.Equal(f16.Confidence, fp8.Confidence);
        Assert.Equal(f16.Logits, fp8.Logits);
    }

    [Fact]
    public void Fp8DrafterIsItsProductsOnTheManagedBackend() => Fp8DrafterIsItsProducts(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCpu)]
    public void Fp8DrafterIsItsProductsOnGgmlCpu() => Fp8DrafterIsItsProducts(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void Fp8DrafterIsItsProductsOnGgmlMetal() => Fp8DrafterIsItsProducts(BackendType.GgmlMetal);

    [MlxFact]
    public void Fp8DrafterIsItsProductsOnMlx() => Fp8DrafterIsItsProducts(BackendType.Mlx);

    [GgmlFact(BackendType.GgmlCuda)]
    public void Fp8DrafterIsItsProductsOnGgmlCuda() => Fp8DrafterIsItsProducts(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void Fp8DrafterIsItsProductsOnGgmlVulkan() => Fp8DrafterIsItsProducts(BackendType.GgmlVulkan);

    [CudaFact]
    public void Fp8DrafterIsItsProductsOnCuda() => Fp8DrafterIsItsProducts(BackendType.Cuda);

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
        int[] windowA = DeepSeekGoldens.Tokens(6, 0x2F6B1Du);   // an anchor and five drafts (the drafter's block or fewer)
        int[] after = DeepSeekGoldens.Tokens(6, 0x7A3C55u);
        // The same anchor and first draft, other rejected drafts: what was rejected must not matter at all.
        int[] otherWindow = windowA[..2].Concat(DeepSeekGoldens.Tokens(4, 0x13579Bu)).ToArray();
        (List<float[]> Rows, int[] Drafts) Run(bool verify, int[] verified = null)
        {
            int[] window = verified ?? windowA;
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
        static double Worst(List<float[]> a, List<float[]> b)
        {
            double worst = 0;
            for (int i = 0; i < a.Count; i++)
            {
                var (l2, max) = MuseGlimmerGoldens.Distance(a[i], b[i]);
                worst = Math.Max(worst, Math.Max(l2, max));
            }
            return worst;
        }
        var fresh = Run(verify: false);
        var rewound = Run(verify: true);
        var otherRejected = Run(verify: true, otherWindow);
        double worst = Worst(fresh.Rows, rewound.Rows), leak = Worst(otherRejected.Rows, rewound.Rows);
        output.WriteLine($"{fixture}+{layout} on {backend}: after a 6-row verify kept 2 and rewound, the next block " +
            $"[{string.Join(",", rewound.Drafts)}] (fresh [{string.Join(",", fresh.Drafts)}], other rejected drafts " +
            $"[{string.Join(",", otherRejected.Drafts)}]) and 6 decode rows {worst:E3} from a fresh prefill's, {leak:E3} from the run that " +
            "rejected other drafts");
        // What was rejected leaves no trace, bit for bit on every lane: the kept rows ran in the same 6-row call either way.
        Assert.Equal(rewound.Drafts, otherRejected.Drafts);
        Assert.True(leak == 0, $"{fixture}+{layout}: the rows after the rewind depend on the rejected drafts ({leak:E3})");
        // Against a fresh 2-row call: bit for bit where a row's arithmetic does not follow its call's width (ggml_cpu; the managed
        // executor on arm64). On ggml_metal a quantized product of the kept rows runs in a 6-row step there and in a 2-row step in
        // the fresh run (Metal's matrix and vector kernels round apart; V4.1 takes its float rows exactly): the bound 1e-4 (S4's
        // measured batched-vs-alone spread there, 1.4e-5). The managed executor's x64 kernels block multi-row products (1.3e-2 on
        // the A40 VM's x64 host, where the rejected-drafts check above holds bit for bit): reported there.
        bool widthFree = backend == BackendType.GgmlCpu
            || (backend == BackendType.Cpu && System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture == System.Runtime.InteropServices.Architecture.Arm64);
        if (widthFree || backend == BackendType.GgmlMetal)
        {
            Assert.Equal(fresh.Drafts, rewound.Drafts);
            double bound = backend == BackendType.GgmlMetal ? 1e-4 : 0;
            Assert.True(worst <= bound, $"{fixture}+{layout}: the rows after the rewind are {worst:E3} from a fresh prefill's (bound {bound:E1})");
        }
    }

    public static TheoryData<string, string> RejectionDrafters() => new()
    {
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

    [MlxTheory]
    [MemberData(nameof(RejectionDrafters))]
    public void RejectionLeavesNoTraceOnMlx(string fixture, string layout) => RejectionLeavesNoTrace(BackendType.Mlx, fixture, layout);

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(RejectionDrafters))]
    public void RejectionLeavesNoTraceOnGgmlCuda(string fixture, string layout) => RejectionLeavesNoTrace(BackendType.GgmlCuda, fixture, layout);

    // ---------------------------------------------------------------- the steps replay their graphs

    /// <summary>One teacher-forced DSpark request's steps on the engine's unified-slot path: each step's window rows, the drafts,
    /// every row's greedy id (or its logits), and the graphs the step built.</summary>
    private sealed record ForcedStep(int Position, int[] Window, int[] Drawn, float[] Logits, int Builds);

    /// <summary>
    /// A lone request's speculative steps as the engine's batched speculative step runs them
    /// (BatchExecutor.TryBatchedSpeculativeDecode): the prompt through its slot with the drafter following it, then per step the
    /// drafter's block under the server's gate, the verify window (the anchor alone when the drafter proposes nothing), the
    /// commit of the anchor and of the drafts equal to <paramref name="text"/>, whose next token every row is forced to.
    /// <paramref name="logits"/>: the sampled requests' verify (every row's logits) in place of the greedy one (an id a row).
    /// </summary>
    private static List<ForcedStep> ForcedSpeculation(StandardDecoderModel model, int[] prompt, int[] text, string id, bool logits)
    {
        var spec = (ISpeculativeModel)model;
        var batched = (IBatchedSpeculativeTarget)model;
        var unified = (IUnifiedBatchModel)model;
        int vocab = model.Config.VocabSize, feat = spec.SpecFeatureSize;
        var steps = new List<ForcedStep>();
        var speculator = new BlockDraftSpeculator(spec, spec.DraftBlockSize, spec.DraftBlockSize);
        using var exec = new SpeculativeExecution(spec, speculator) { AdaptiveSpeculation = false };
        try
        {
            unified.EnsureSequenceSlot(id, prompt.Length + text.Length + 2 * spec.DraftBlockSize + 8);
            exec.SeedCommitted(Array.Empty<int>());
            spec.FollowPlainPrompt(id, prompt.Length);
            Assert.True(unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, new[] { new float[vocab] }), "the prompt's step declined");
            exec.CatchUp(prompt, 0);
            var drafts = new List<int>();
            int anchor = text[0], position = prompt.Length, at = 1;
            while (at < text.Length)
            {
                int builds = model.GraphBuilds;
                int[] window, drawn = null;
                float[] rows = null;
                int m = 0;
                using (batched.BeginBatchedSpeculation())
                {
                    batched.BindDraftState(id);
                    exec.ProposeForBatch(anchor, position, Math.Min(spec.DraftBlockSize, text.Length - at - 1), drafts);
                    window = new[] { anchor }.Concat(drafts).ToArray();
                    float[] features = batched.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)window.Length * feat];
                    if (logits)
                    {
                        rows = new float[(long)window.Length * vocab];
                        Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { id }, new[] { position }, window.Length, window, rows, features),
                            $"the verify of {window.Length} rows at {position} declined");
                    }
                    else
                    {
                        drawn = new int[window.Length];
                        Assert.True(batched.TryBatchedSpecVerify(new[] { id }, new[] { position }, window.Length, window, drawn, features),
                            $"the verify of {window.Length} rows at {position} declined");
                    }
                    while (m < drafts.Count && drafts[m] == text[at + m]) m++;
                    batched.CommitBatchedSpecVerify(new[] { id }, new[] { position }, new[] { m + 1 });
                    batched.BindDraftState(id);
                    exec.CommitBatch(anchor, position, drafts, m, features, 0, 0);
                }
                steps.Add(new ForcedStep(position, window, drawn, rows, model.GraphBuilds - builds));
                anchor = text[at + m];
                position += m + 1;
                at += m + 1;
            }
        }
        finally
        {
            batched.ReleaseDraftState(id);
            unified.ReleaseSequenceState(id);
        }
        return steps;
    }

    /// <summary>
    /// A speculating request's steps replay the graphs the decoder compiled for them, as plain decoding's do: the same
    /// teacher-forced DSpark request a second time builds no graph - the one-row steps a drafter that proposes nothing takes
    /// among them - and its rows equal the first request's bit for bit (whose steps compiled the graphs they ran), greedy
    /// (an id a row) and sampled (every row's logits). Over two whole-layer stages on ggml_cuda: one budget for every stage
    /// had held fewer graphs than a DSpark request steps through on a split, and its least used steps compiled again each time.
    /// </summary>
    private void StepsReplay(BackendType backend, int layerSplit)
    {
        using StandardDecoderModel model = Create("v41", DeepSeekGoldens.V41Drafter, backend, _dir, layerSplit: layerSplit);
        Assert.Equal(layerSplit, model.Mesh.Stages);
        int[] prompt = Prompts[0];
        int[] text = DeepSeekGoldens.Tokens(32, 0x5EED11u);
        foreach (bool logits in new[] { false, true })
        {
            string kind = logits ? "sampled" : "greedy";
            List<ForcedStep> cold = ForcedSpeculation(model, prompt, text, kind + "-cold", logits);
            List<ForcedStep> warm = ForcedSpeculation(model, prompt, text, kind + "-warm", logits);
            output.WriteLine($"{backend} x{layerSplit} {kind}: {cold.Count} steps ({cold.Count(s => s.Window.Length == 1)} of one row), windows " +
                $"[{string.Join(",", cold.Select(s => s.Window.Length))}]; graphs built {cold.Sum(s => s.Builds)} the first time, " +
                $"{warm.Sum(s => s.Builds)} the second");
            Assert.Contains(cold, s => s.Window.Length == 1);
            Assert.Contains(cold, s => s.Window.Length > 2);
            Assert.Equal(cold.Count, warm.Count);
            for (int i = 0; i < cold.Count; i++)
            {
                Assert.Equal(cold[i].Window, warm[i].Window);
                Assert.True(warm[i].Builds == 0, $"{kind} step {i} ({warm[i].Window.Length} rows at {warm[i].Position}) built {warm[i].Builds} graphs again");
                if (logits)
                    Assert.True(cold[i].Logits.AsSpan().SequenceEqual(warm[i].Logits), $"{kind} step {i}: the replayed rows differ from the compiled step's");
                else
                    Assert.Equal(cold[i].Drawn, warm[i].Drawn);
            }
        }
    }

    /// <summary>
    /// The graph cache's bound with a block drafter: a stage keeps every graph a request steps through (up to 64) while its device
    /// has spare bytes past the memory budget's headroom, and 8 when it has none (the graphs keep their own compute memory
    /// there); a model without a drafter keeps its graphs by count alone (32 in all), as before, whatever its device's room.
    /// </summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void TheGraphCacheIsBoundedByTheDevicesRoomWithADrafter()
    {
        int[] text = DeepSeekGoldens.Tokens(32, 0x5EED11u);
        // A 48 GiB device: 40 GiB free is room; one MiB inside the budget's headroom (a sixteenth of the device) is none.
        const long total = 48L << 30;
        long inside = total / 16 - (1L << 20);
        int Cached(StandardDecoderModel model, long free)
        {
            model.GraphCacheDeviceMemoryForTests = () => (free, total);
            ForcedSpeculation(model, Prompts[0], text, "greedy", logits: false);
            ForcedSpeculation(model, Prompts[0], text, "sampled", logits: true);
            return model.CachedGraphsForTests(0);
        }
        int roomy, short_;
        using (StandardDecoderModel model = Create("v41", DeepSeekGoldens.V41Drafter, BackendType.GgmlCpu, _dir))
            roomy = Cached(model, 40L << 30);
        using (StandardDecoderModel model = Create("v41", DeepSeekGoldens.V41Drafter, BackendType.GgmlCpu, _dir))
            short_ = Cached(model, inside);
        int plain;
        using (StandardDecoderModel model = Create("v41", null, BackendType.GgmlCpu, _dir))
        {
            model.GraphCacheDeviceMemoryForTests = () => (inside, total);
            var spec = (ISpeculativeTarget)model;
            spec.SpecForward(Prompts[0], null, new float[model.Config.VocabSize], false);
            // 200 decode rows: their graphs change with the compressed rows' view every 16 positions.
            for (int i = 0; i < 200; i++) spec.SpecForward(new[] { text[i % text.Length] }, null, new float[model.Config.VocabSize], false);
            plain = model.CachedGraphsForTests(0);
        }
        output.WriteLine($"cached graphs with the drafter: {roomy} with room, {short_} without; without a drafter (no room either): {plain}");
        Assert.InRange(roomy, 9, 64);
        Assert.Equal(8, short_);
        Assert.InRange(plain, 9, 32);
    }

    /// <summary>
    /// A request's slot outranks the graphs a block drafter's cache keeps: with the device short of room for another slot, the
    /// cache drops to its minimum (8 a stage) before the request is told to wait (ggml_metal, the device's reading stood in for).
    /// </summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void ASlotShortOfRoomReleasesTheDraftersCachedGraphs()
    {
        using StandardDecoderModel model = Create("v41", DeepSeekGoldens.V41Drafter, BackendType.GgmlMetal, _dir);
        int[] text = DeepSeekGoldens.Tokens(32, 0x5EED11u);
        ForcedSpeculation(model, Prompts[0], text, "warm", logits: false);
        int warm = model.CachedGraphsForTests(0);
        var unified = (IUnifiedBatchModel)model;
        unified.EnsureSequenceSlot("held", 64);   // takes the pooled slot the warm request left
        model.DeviceMemoryProbe = () => (0, 48L << 30);
        Assert.Throws<SequenceSlotUnavailableException>(() => unified.EnsureSequenceSlot("next", 64));
        int after = model.CachedGraphsForTests(0);
        output.WriteLine($"cached graphs {warm} after a DSpark request, {after} once a slot found no room");
        Assert.True(warm > 8, $"the request cached {warm} graphs");
        Assert.Equal(8, after);
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void DsparkStepsReplayTheirGraphsOnGgmlCpu() => StepsReplay(BackendType.GgmlCpu, 1);

    [GgmlFact(BackendType.GgmlMetal)]
    public void DsparkStepsReplayTheirGraphsOnGgmlMetal() => StepsReplay(BackendType.GgmlMetal, 1);

    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void DsparkStepsReplayTheirGraphsOverTwoStagesOnGgmlCuda() => StepsReplay(BackendType.GgmlCuda, 2);

    // ---------------------------------------------------------------- over whole-layer stages (the VMs' placement)

    /// <summary>
    /// Over two whole-layer stages on the managed executor (--layer-split, the real-weight placement): the drafter's programs,
    /// rings and heads on the head's stage, its follow tapped there, and speculative greedy is plain greedy over the same
    /// stages (alone and three requests at once), with the drafter where the one-device model has it. A drafter reading a
    /// layer of an earlier stage is refused, naming the layer.
    /// </summary>
    [Theory]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafter)]
    public async Task DsparkOverTwoStagesIsPlainGreedy(string fixture, string layout)
    {
        string label = $"{fixture}+{layout} over 2 stages";
        StandardDecoderModel Make()
        {
            StandardDecoderModel model = Create(fixture, layout, BackendType.Cpu, _dir, layerSplit: 2);
            Assert.Equal(2, model.Mesh.Stages);
            return model;
        }
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(Make, label, maxNew: 24, tieTolerance: LosslessTie(BackendType.Cpu),
            reference: () => Create(fixture, null, BackendType.Cpu, _dir, layerSplit: 2), prompt: Prompts[0]);
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 3, MinDraftProb = 0 };
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(Make, options, label, prompts: Prompts, nearTie: LosslessTie(BackendType.Cpu));
        output.WriteLine($"{label}: speculative greedy equals plain greedy (alone and through the engine)");
    }

    /// <summary>The split keeps a drafter's first target layer on the head's stage (V4.1's drafter reads layer 1: over two stages
    /// the head's stage starts there, and DSpark is plain greedy); a split that cannot is refused before any device memory.</summary>
    [Fact]
    public void TheSplitKeepsTheDraftersTargetsOnTheHeadsStage()
    {
        StandardDecoderModel Make()
        {
            StandardDecoderModel model = Create("v41", DeepSeekGoldens.V41Drafter, BackendType.Cpu, _dir, layerSplit: 2);
            Assert.True(model.HasDFlash && model.DFlashSettings.FamilyBlocks);
            return model;
        }
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(Make, "v41+deepseek41-dspark over 2 stages", maxNew: 24,
            tieTolerance: LosslessTie(BackendType.Cpu), reference: () => Create("v41", null, BackendType.Cpu, _dir, layerSplit: 2), prompt: Prompts[0]);
        // Three stages cannot all start at or before layer 1.
        var e = Assert.ThrowsAny<Exception>(() => Create("v41", DeepSeekGoldens.V41Drafter, BackendType.Cpu, _dir, layerSplit: 3).Dispose());
        output.WriteLine(e.Message);
        Assert.Contains("cannot be placed", e.Message, StringComparison.Ordinal);
    }

    // ---------------------------------------------------------------- over host experts (the legacy's V4.1 DSpark placement)

    /// <summary>
    /// Routed experts at host seams (--cpu-moe for the models this flow loads; the legacy measured V4.1 DSpark at --n-cpu-moe 2):
    /// DeepSeek's clamped SwiGLU computed on the host (<c>MoeHostExperts</c> activation 4) answers as the device's experts do,
    /// under a clamp that binds (0.5 on every layer: the fixtures' own 10 never does, so the clamp is shown to matter first),
    /// and DSpark over host experts is plain greedy over them. On ggml_metal and ggml_vulkan V4.1's own graph ops (QuantRound,
    /// PoolMax1d) run inside the slices between the host-expert pauses (TensorSharp's Metal kernels queued between a slice's
    /// stretches; the host's code on ggml_vulkan).
    /// </summary>
    [Theory]
    [InlineData("v41")]
    public void ClampedHostExpertsMatchTheDeviceOnTheManagedBackend(string fixture) => ClampedHostExperts(BackendType.Cpu, fixture);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v41")]
    public void ClampedHostExpertsMatchTheDeviceOnGgmlCpu(string fixture) => ClampedHostExperts(BackendType.GgmlCpu, fixture);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("v41")]
    public void ClampedHostExpertsMatchTheDeviceOnGgmlMetal(string fixture) => ClampedHostExperts(BackendType.GgmlMetal, fixture);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("v41")]
    public void ClampedHostExpertsMatchTheDeviceOnGgmlVulkan(string fixture) => ClampedHostExperts(BackendType.GgmlVulkan, fixture);

    [MlxTheory]
    [InlineData("v41")]
    public void ClampedHostExpertsMatchTheDeviceOnMlx(string fixture) => ClampedHostExperts(BackendType.Mlx, fixture);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("v41")]
    public void ClampedHostExpertsMatchTheDeviceOnGgmlCuda(string fixture) => ClampedHostExperts(BackendType.GgmlCuda, fixture);

    /// <summary>The direct CUDA executor: the clamped experts take its own expert paths (the decode rows on the doorbell, their
    /// routes on the MoE engine's clamped SwiGLU - the experts outside the tier read in place from their packed pinned copies,
    /// or computed clamped by the host where they have none; the prompt streams its experts to the grouped kernels), none its
    /// generic path, which had computed every route one expert at a time and failed on released host copies.</summary>
    [CudaTheory]
    [InlineData("v41")]
    public void ClampedHostExpertsMatchTheDeviceOnCuda(string fixture) => ClampedHostExperts(BackendType.Cuda, fixture, model =>
    {
        var executor = (TensorSharp.Cuda.CudaGraphExecutor)model.GraphExecutorForTests;
        output.WriteLine($"{fixture} on cuda: {executor.DoorbellCalls} doorbell calls, {executor.HostExpertFallbacks} generic-path calls, "
            + $"{model.ExpertHostCountsForTests.HostRoutes} host routes");
        Assert.True(executor.DoorbellCalls > 0, $"{fixture} on cuda: no doorbell call");
        Assert.Equal(0, executor.HostExpertFallbacks);
        // The executor's staging arenas leave the room a request's slot is admitted with (the headroom, the narrowest prompt
        // step, the slot reserve), not only its own 1 GiB.
        var allocator = (TensorSharp.Cuda.CudaAllocator)model.DirectAllocatorForTelemetry;
        Assert.True(allocator.TryGetDeviceMemory(out _, out long total) && total > 0);
        Assert.Equal(model.CudaStagingFloorBytes(total), executor.StagingFreeFloorBytes);
        Assert.True(executor.StagingFreeFloorBytes > (1L << 30) + Math.Max(1L << 30, total / 32),
            $"{fixture} on cuda: staging floor {executor.StagingFreeFloorBytes >> 20} MiB");
    });

    /// <summary>
    /// The direct CUDA executor stages a prompt's host experts from where they lie when no packed copy holds them (their file
    /// ranges). Where a chunk's routes come back to the host (the host-planned staging), a pageable source goes through the
    /// conveyor (read from the model's files into page-locked halves, then DMA; CudaExpertConveyor), a locked one as it is:
    /// the same bytes reach the same kernels, so the rows equal those of each expert copied from its mapping one at a time.
    /// That staging is pinned here: where the load locked the file ranges and mapped them into the device's address space, a
    /// chunk keeps its routes on the device instead (TryDeviceStagedExperts: its copy kernels read the mapped pages), and
    /// takes the host-planned staging only where a host expert is not mapped (a driver that page-locks no read-only mapping
    /// and no remap: the containers this was written on). The chunk's own choice is checked last: the route the mapping
    /// state calls for, and the same rows.
    /// </summary>
    [CudaFact]
    public void PromptExpertsThroughTheConveyorAnswerAsCopiedOnCuda()
    {
        int[] prompt = DeepSeekGoldens.Tokens(200, 0x5E1D7u);
        int[] next = DeepSeekGoldens.Tokens(2, 0x2C7A1u);
        DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = BindingClamp;
        IDisposable scope = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        try
        {
            List<float[]> Rows(bool conveyor, bool hostPlanned, out (long Conveyed, long Direct, long MappedFallback) counts,
                out (long DeviceStaged, long HostPlanned, int Unmapped) route)
            {
                using StandardDecoderModel model = Create("v41", null, BackendType.Cuda, _dir);
                model.DropHostExpertCopiesForTests();
                var executor = (TensorSharp.Cuda.CudaGraphExecutor)model.GraphExecutorForTests;
                executor.ExpertConveyor = conveyor;
                executor.HostPlannedStagingForTests = hostPlanned;
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int t in next) rows.Add((float[])model.Forward(new[] { t }).Clone());
                counts = executor.ConveyorCountsForTests;
                route = (executor.DeviceStagedLayers, executor.HostPlannedLayers, executor.UnmappedHostExpertsForTests());
                return rows;
            }
            List<float[]> copied = Rows(conveyor: false, hostPlanned: true, out _, out _),
                conveyed = Rows(conveyor: true, hostPlanned: true, out var counts, out _);
            output.WriteLine($"v41 on cuda: the conveyor moved {counts.Conveyed} bytes through its halves ({counts.MappedFallback} of them copied "
                + $"from the mapping where the model's files could not be read), {counts.Direct} bytes from locked ranges as they are");
            Assert.True(counts.Conveyed + counts.Direct > 0, "v41 on cuda: the prompt staged no host expert");
            for (int i = 0; i < copied.Count; i++)
                Assert.True(copied[i].AsSpan().SequenceEqual(conveyed[i]), $"v41 on cuda: row {i} differs between the conveyor and the copies "
                    + $"(relL2 {RelL2(conveyed[i], copied[i]):E3})");

            List<float[]> chosen = Rows(conveyor: true, hostPlanned: false, out _, out var route);
            output.WriteLine($"v41 on cuda, the chunk's own route: {route.DeviceStaged} layers staged on the device, {route.HostPlanned} "
                + $"host-planned; {route.Unmapped} host experts not mapped");
            if (route.Unmapped == 0)
                Assert.True(route.DeviceStaged > 0 && route.HostPlanned == 0, "v41 on cuda: mapped host experts, yet the routes came back to the host");
            else
                Assert.True(route.HostPlanned > 0, "v41 on cuda: unmapped host experts, yet no layer took the host-planned staging");
            for (int i = 0; i < copied.Count; i++)
                Assert.True(copied[i].AsSpan().SequenceEqual(chosen[i]), $"v41 on cuda: row {i} differs between the chunk's own route and the copies "
                    + $"(relL2 {RelL2(chosen[i], copied[i]):E3})");
        }
        finally
        {
            scope.Dispose();
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
        }
    }

    [Theory]
    [InlineData("v41", DeepSeekGoldens.V41Drafter)]
    public void DsparkOverHostExpertsIsPlainGreedyOnTheManagedBackend(string fixture, string layout)
        => DsparkOverHostExperts(BackendType.Cpu, fixture, layout);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("v41", DeepSeekGoldens.V41Drafter)]
    public void DsparkOverHostExpertsIsPlainGreedyOnGgmlCpu(string fixture, string layout) => DsparkOverHostExperts(BackendType.GgmlCpu, fixture, layout);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("v41", DeepSeekGoldens.V41Drafter)]
    public void DsparkOverHostExpertsIsPlainGreedyOnGgmlCuda(string fixture, string layout) => DsparkOverHostExperts(BackendType.GgmlCuda, fixture, layout);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("v41", DeepSeekGoldens.V41Drafter)]
    public void DsparkOverHostExpertsIsPlainGreedyOnGgmlMetal(string fixture, string layout) => DsparkOverHostExperts(BackendType.GgmlMetal, fixture, layout);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("v41", DeepSeekGoldens.V41Drafter)]
    public void DsparkOverHostExpertsIsPlainGreedyOnGgmlVulkan(string fixture, string layout) => DsparkOverHostExperts(BackendType.GgmlVulkan, fixture, layout);

    [MlxTheory]
    [InlineData("v41", DeepSeekGoldens.V41Drafter)]
    public void DsparkOverHostExpertsIsPlainGreedyOnMlx(string fixture, string layout) => DsparkOverHostExperts(BackendType.Mlx, fixture, layout);

    /// <summary>
    /// Accelerator expert tiers over V4.1's clamped layers (every layer at a host seam with a tier, ggml_ops_moe_hot_tier.cpp),
    /// under the binding clamp: with a window wide enough for every route the accelerator computes every decode route from the
    /// tier's slots - ggml's MUL_MAT_ID with the clamps as ggml ops, and on ggml_metal Strata's tier kernels with the limit in
    /// their arguments, on the event seams with V4.1's own graph ops queued between their chunks - and answers as the device
    /// does; with fixed slots for half the experts and no window the host computes the rest. Before, a clamped layer took no
    /// tier (the host computed every route).
    /// </summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void ClampedTiersAnswerAsTheDeviceOnGgmlMetal() => ClampedTiers(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void ClampedTiersAnswerAsTheDeviceOnGgmlCuda() => ClampedTiers(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ClampedTiersAnswerAsTheDeviceOnGgmlVulkan() => ClampedTiers(BackendType.GgmlVulkan);

    private void ClampedTiers(BackendType backend)
    {
        // A prompt of decode-class width, so the prompt runs on the tier too: at 21 rows the device's own experts and the tier's
        // take different ggml-metal kernels (2.6e-3 apart on an M5 Pro with or without the clamp: not the tier's arithmetic).
        int[] prompt = DeepSeekGoldens.Tokens(6, 0x51A7u);
        int[] next = DeepSeekGoldens.Tokens(6, 0x7A11E5u);
        // tiers: (fixed, window) slots a layer, or null for no offload (the device's experts).
        List<float[]> Rows((int Fixed, int Window)? tiers, float? clamp, string metalMoe)
        {
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = clamp;
            using var env = new NativeEnvScope();
            env.Set("TS_METAL_MOE", metalMoe);
            IDisposable scope = tiers != null ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            try
            {
                using StandardDecoderModel model = Create("v41", null, backend, _dir);
                if (tiers is { } t && t.Fixed + t.Window > 0)
                    Assert.True(model.RegisterExpertTiersForTests(t.Fixed, t.Window) > 0, $"v41 on {backend}: no layer took a tier");
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                return rows;
            }
            finally
            {
                scope?.Dispose();
                DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
            }
        }
        int experts = Dsv41PrefillSplitFixture.Experts;
        // A window needs slots the host writes in place (unified memory: ggml_metal); a discrete device's tier keeps its
        // fixed slots only (ggml_ops_moe_hot_tier.cpp), and binds no accelerator part below the layer's routes a row (2).
        bool unified = backend == BackendType.GgmlMetal;
        (int Fixed, int Window) every = unified ? (experts / 4, experts) : (experts, 0);
        List<float[]> device = Rows(null, BindingClamp, null), unclamped = Rows(null, null, null);
        long[] before = GgmlBasicOps.MoeOffloadCounters();
        List<float[]> wide = Rows(every, BindingClamp, "0");
        long[] after = GgmlBasicOps.MoeOffloadCounters();
        Assert.True(after[0] - before[0] >= next.Length, $"v41 on {backend}: the tier held {after[0] - before[0]} routes over {next.Length} decode steps");
        List<float[]> fixedOnly = Rows((experts / 2, 0), BindingClamp, "0");
        var failures = new List<string>();
        void Check(string label, List<float[]> rows, List<float[]> reference, double bound, int from = 1)
        {
            double worst = 0, clampEffect = double.MaxValue;
            var each = new List<string>();
            for (int i = from; i < rows.Count; i++)
            {
                double rel = RelL2(rows[i], reference[i]);
                each.Add(rel.ToString("E2"));
                worst = Math.Max(worst, rel);
                clampEffect = Math.Min(clampEffect, RelL2(unclamped[i], device[i]));
            }
            output.WriteLine($"v41 on {backend}, {label}: {worst:E3} from the reference (bound {bound:E1}; rows {string.Join(" ", each)}); "
                + $"the clamp moves a row by {clampEffect:E3}");
            if (!(clampEffect > 0.3)) failures.Add($"the clamp {BindingClamp} moves a row by only {clampEffect:E3}");
            if (!(worst <= bound)) failures.Add($"{label}: {worst:E3} from the reference (bound {bound:E1})");
        }
        // Every route on the accelerator's products over the tier's slots, summed per route: the device's arithmetic but for the
        // order of the experts' sums, which the fixture's gain and the binding clamp carry to 1.1e-4..3.4e-4 (M5 Pro). Fixed slots
        // for half the experts meet the host's arithmetic, which may flip a near-tied route (5.5e-2 at one row on an M5 Pro;
        // ClampedHostExperts' bound).
        // ggml_vulkan: since ggml 1.4.0 the device's experts get fused shaders (gate and up at once, down with the routes' sum), a tier's
        // part the single products, and the two round differently: 1.5e-2 on an A40, where both are 2.2e-2..3.0e-2 from the managed
        // executor. With GGML_VK_DISABLE_FUSION=1 they are the same bits, as they were before 1.4.0.
        Check("tier, window covers every route (MUL_MAT_ID)", wide, device, backend == BackendType.GgmlVulkan ? 3e-2 : 1e-3, from: 0);
        Check("tier, fixed slots for half the experts", fixedOnly, device, 0.1);
        // The host's own arithmetic at the same decode steps (every layer's routes on the host): the bound's measure.
        Check("host experts, no tier", Rows((0, 0), BindingClamp, "0"), device, 0.1);
        if (backend != BackendType.GgmlMetal)
        {
            Assert.True(failures.Count == 0, $"v41 on {backend}: " + string.Join("; ", failures));
            return;
        }
        // Strata's tier kernels (tsm/kernels/moe.metal) with the limit, on the event seams: the same routes in another order.
        long passes = GgmlBasicOps.TsmSeamPasses();
        List<float[]> tsm = Rows((experts / 4, experts), BindingClamp, "1");
        Assert.True(GgmlBasicOps.TsmSeamPasses() - passes >= next.Length, "v41 on ggml_metal: the decode steps did not run on the event seams");
        Check("tier on tsm's kernels and the event seams vs MUL_MAT_ID", tsm, wide, 1e-4);
        Check("tier on tsm's kernels, fixed slots for half the experts", Rows((experts / 2, 0), BindingClamp, "1"), device, 0.1);
        Assert.True(failures.Count == 0, $"v41 on {backend}: " + string.Join("; ", failures));
    }

    /// <summary>
    /// The pinned window (ggml_ops_moe_pinned_window.cpp) under V4.1's binding clamp, one device and a layer split over two: one
    /// expert of a layer's four in a fixed slot and window slots for two more, so a 200-row prompt streams experts past the window and
    /// decode steps copy and exchange theirs. The device computes every route with the clamp: 2.5e-2 from its own experts
    /// (Qwen4ExpExpertOffloadTests' bound for ggml-cuda, whose MMQ quantizes the activations of an expert's batch of more than 8
    /// routes and not of a smaller one, and a span's stream batches other routes than the whole layer; measured 1.16e-2, and 0
    /// with a slot for every expert; the host's arithmetic takes 0.1, ClampedTiers).
    /// v41-iq: the experts in the 1214 files' types, whose spans TensorSharp's routed-expert kernels compute, the clamp theirs.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 1, 1, "v41")]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, 2, "v41")]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 1, 1, "v41-iq")]
    [GgmlDevicesInlineData(BackendType.GgmlCuda, 2, 2, "v41-iq")]
    public void ClampedPinnedWindowAnswersAsTheDeviceOnGgmlCuda(int stages, string fixture)
    {
        const BackendType backend = BackendType.GgmlCuda;
        int[] prompt = DeepSeekGoldens.Tokens(200, 0x9F1C3u), next = DeepSeekGoldens.Tokens(24, 0x7A11E5u);
        List<float[]> Rows(bool pinned, float? clamp, bool slotForEach = false)
        {
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = clamp;
            IDisposable scope = pinned ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            try
            {
                using StandardDecoderModel model = Create(fixture, null, backend, _dir, layerSplit: stages);
                if (pinned)
                {
                    Assert.Equal(Dsv41PrefillSplitFixture.Layers, model.RegisterExpertTiersForTests(slotForEach ? Dsv41PrefillSplitFixture.Experts : 1, slotForEach ? 0 : 2));
                    Assert.True(slotForEach || model.HasPinnedExpertsForTests, "no layer's experts were packed into page-locked memory");
                }
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                return rows;
            }
            finally
            {
                scope?.Dispose();
                DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
            }
        }
        List<float[]> device = Rows(false, BindingClamp), unclamped = Rows(false, null), slots = Rows(true, BindingClamp, slotForEach: true);
        var before = GgmlBasicOps.MoePinnedWindowCounters();
        List<float[]> window = Rows(true, BindingClamp);
        var after = GgmlBasicOps.MoePinnedWindowCounters();
        double worst = window.Zip(device, (a, b) => RelL2(a, b)).Max(), clampEffect = unclamped.Zip(device, (a, b) => RelL2(a, b)).Min();
        output.WriteLine($"{fixture} over {stages} stage(s): {worst:E3} from the device's experts; {after.Fills - before.Fills} window fills, "
            + $"{after.Exchanges - before.Exchanges} exchanges, {after.Spans - before.Spans} spans streamed, {after.KernelSpans - before.KernelSpans} on the routed-expert kernels; the clamp moves a row by {clampEffect:E3}; "
            + $"rows {string.Join(" ", window.Zip(device, (a, b) => RelL2(a, b).ToString("E1")))}; every expert in a slot {string.Join(" ", slots.Zip(device, (a, b) => RelL2(a, b).ToString("E1")))}");
        Assert.True(clampEffect > 0.1, $"the clamp moves a row by only {clampEffect:E3}");
        Assert.True(after.Fills > before.Fills && after.Spans > before.Spans, "no expert was copied, or no span streamed");
        Assert.True(worst <= 2.5e-2, $"{worst:E3} from the device's experts");
        // v41's Q8_0 experts are ggml's products everywhere, the same bits; the kernels' sums of v41-iq's round otherwise.
        bool kernels = fixture == "v41-iq";
        Assert.Equal(kernels ? after.Spans - before.Spans : 0, after.KernelSpans - before.KernelSpans);
        double slotsWorst = slots.Zip(device, (a, b) => RelL2(a, b)).Max();
        Assert.True(kernels ? slotsWorst <= 2.5e-2 : slotsWorst == 0, $"a slot for every expert: {slotsWorst:E3} from the device's own rows");
    }

    /// <summary>The binding clamp of the host-expert checks.</summary>
    private const float BindingClamp = 0.5f;

    /// <summary>
    /// A prompt-width span (from the stream threshold, 128 rows) of tiered layers on a discrete device: the tier keeps its routes
    /// and the cold ones are computed each expert once, on the host, streamed to the device, or split between them by measured
    /// cost (ggml_ops_moe.cpp, prompt_cold_routes_impl; Magnitude's device/host miss split), under V4.1's binding clamp. Before,
    /// such a span left the tier unused (the host computed every route of the layer). Each mode answers as the device's own
    /// experts do: the device mode's prompt row with the device's products (summed per route, 1e-2), the host and split modes'
    /// within the host arithmetic's near-tie bound (ClampedTiers'), as are the decode rows after the prompt in every mode.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void PromptWidthTierSplitAnswersAsTheDeviceOnGgmlCuda() => PromptWidthTierSplit(BackendType.GgmlCuda);

    /// <summary><see cref="PromptWidthTierSplitAnswersAsTheDeviceOnGgmlCuda"/> on ggml_vulkan: the conveyor's pinned host staging
    /// is ggml-vulkan's host buffer type, its uploads the transfer queue's copies.</summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void PromptWidthTierSplitAnswersAsTheDeviceOnGgmlVulkan() => PromptWidthTierSplit(BackendType.GgmlVulkan);

    private void PromptWidthTierSplit(BackendType backend)
    {
        int[] prompt = DeepSeekGoldens.Tokens(200, 0x9F1C3u);
        int[] next = DeepSeekGoldens.Tokens(3, 0x4B7D1u);
        int experts = Dsv41PrefillSplitFixture.Experts;
        List<float[]> Rows(int? mode, float? clamp)
        {
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = clamp;
            IDisposable scope = mode != null ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            try
            {
                using StandardDecoderModel model = Create("v41", null, backend, _dir);
                if (mode is int m)
                {
                    Assert.True(model.RegisterExpertTiersForTests(experts / 2, 0) > 0, $"v41 on {backend}: no layer took a tier");
                    Assert.True(model.SetExpertTierPromptModeForTests(m) > 0, $"v41 on {backend}: no tier took the prompt mode");
                }
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                return rows;
            }
            finally
            {
                scope?.Dispose();
                DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
            }
        }
        List<float[]> device = Rows(null, BindingClamp), unclamped = Rows(null, null);
        var failures = new List<string>();
        // The prompt's row (its last row's logits) is where the modes differ: the device mode runs every route on the device's
        // products (the device's arithmetic but for the order of a row's route sums), the host and split modes some on the host's.
        // The decode rows after it take the tier's decode path in every mode (half the experts in slots, the rest on the host's
        // decode kernel), so they carry the host arithmetic's near-tie bound (ClampedTiers').
        foreach (var (mode, label, promptBound) in new[] { (3, "device", 1e-2), (2, "host", 0.1), (1, "split", 0.1) })
        {
            long[] before = GgmlBasicOps.MoePromptColdCounters();
            List<float[]> rows = Rows(mode, BindingClamp);
            long[] after = GgmlBasicOps.MoePromptColdCounters();
            long spans = after[0] - before[0], hostRoutes = after[1] - before[1], deviceRoutes = after[2] - before[2];
            double promptRow = RelL2(rows[0], device[0]), decodeRows = 0, clampEffect = double.MaxValue;
            for (int i = 0; i < rows.Count; i++)
            {
                if (i > 0) decodeRows = Math.Max(decodeRows, RelL2(rows[i], device[i]));
                clampEffect = Math.Min(clampEffect, RelL2(unclamped[i], device[i]));
            }
            output.WriteLine($"v41 on {backend}, prompt cold routes {label}: {spans} spans, {hostRoutes} host routes, {deviceRoutes} device " +
                $"routes; the prompt's row {promptRow:E3} from the device's experts (bound {promptBound:E1}), the decode rows {decodeRows:E3} " +
                $"(bound 1.0E-001); the clamp moves a row by {clampEffect:E3}");
            if (spans <= 0) failures.Add($"{label}: the prompt's spans did not take the split");
            if (mode == 3 && (hostRoutes != 0 || deviceRoutes <= 0)) failures.Add($"device: {hostRoutes} host routes, {deviceRoutes} device routes");
            if (mode == 2 && (deviceRoutes != 0 || hostRoutes <= 0)) failures.Add($"host: {hostRoutes} host routes, {deviceRoutes} device routes");
            if (!(promptRow <= promptBound)) failures.Add($"{label}: the prompt's row is {promptRow:E3} from the device's experts (bound {promptBound:E1})");
            if (!(decodeRows <= 0.1)) failures.Add($"{label}: a decode row is {decodeRows:E3} from the device's experts (bound 1.0E-001)");
        }
        Assert.True(failures.Count == 0, $"v41 on {backend}: " + string.Join("; ", failures));
    }

    /// <summary>
    /// The per-span choice between the whole-stack stream and the prompt conveyor (ggml_ops_moe.cpp, prompt_cold_span_impl;
    /// TS_HOST_MOE_PROMPT_COLD unset, a tier's mode 4) never sends a span the stream cannot run whole to the host. DeepSeek
    /// V4.1's stacks did not fit beside its tier on an A40 (3.0-3.7 GB a layer, 2.5 GB free): here the stream's memory plan
    /// finding no room (the StreamNoRoom fault) or its stacks not locking (StreamUnpinned) leaves every span to the conveyor,
    /// bit for bit as the explicit device mode, even with rates that favour the stream; with room, those rates give every span
    /// to the stream, whose prompt row answers as the device's experts do (1e-2: the device's products but for the order of a
    /// row's route sums), as the conveyor's.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TieredPromptSpansKeepTheConveyorWhereTheStreamCannotRunOnGgmlCuda()
    {
        const BackendType backend = BackendType.GgmlCuda;
        int[] prompt = DeepSeekGoldens.Tokens(200, 0x9F1C3u);
        int[] next = DeepSeekGoldens.Tokens(3, 0x4B7D1u);
        int experts = Dsv41PrefillSplitFixture.Experts;
        List<float[]> Rows(int? mode, GgmlBasicOps.HostMoeSeamFault? fault, out long[] choice, out long conveyed)
        {
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = BindingClamp;
            IDisposable scope = mode != null ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            GgmlBasicOps.MoePromptStreamRatesForTests(0.01, 1.0);   // the stream measured 100x faster
            if (fault is { } f) GgmlBasicOps.HostMoeInjectSeamFaults(f, int.MaxValue);
            long[] choiceBefore = GgmlBasicOps.MoePromptStreamChoiceCounters();
            long conveyedBefore = GgmlBasicOps.MoePromptColdCounters()[0];
            try
            {
                using StandardDecoderModel model = Create("v41", null, backend, _dir);
                if (mode is int m)
                {
                    Assert.True(model.RegisterExpertTiersForTests(experts / 2, 0) > 0, "v41: no layer took a tier");
                    Assert.True(model.SetExpertTierPromptModeForTests(m) > 0, "v41: no tier took the prompt mode");
                }
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                choice = GgmlBasicOps.MoePromptStreamChoiceCounters().Zip(choiceBefore, (a, b) => a - b).ToArray();
                conveyed = GgmlBasicOps.MoePromptColdCounters()[0] - conveyedBefore;
                return rows;
            }
            finally
            {
                if (fault is { } g) GgmlBasicOps.HostMoeInjectSeamFaults(g, 0);
                GgmlBasicOps.MoePromptStreamRatesForTests(0, 0);
                scope?.Dispose();
                DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
            }
        }
        List<float[]> device = Rows(null, null, out _, out _);
        List<float[]> conveyor = Rows(3, null, out long[] deviceChoice, out long deviceConveyed);
        List<float[]> streamed = Rows(4, null, out long[] streamChoice, out long streamConveyed);
        List<float[]> noRoom = Rows(4, GgmlBasicOps.HostMoeSeamFault.StreamNoRoom, out long[] noRoomChoice, out long noRoomConveyed);
        List<float[]> unlocked = Rows(4, GgmlBasicOps.HostMoeSeamFault.StreamUnpinned, out long[] unlockedChoice, out long unlockedConveyed);
        string Counts(long[] c, long n) => $"{c[0]} spans chosen: {c[1]} streamed, {c[2]} conveyed, {c[3]} no room, {c[4]} unlocked; {n} conveyor spans";
        double streamRow = RelL2(streamed[0], device[0]), conveyorRow = RelL2(conveyor[0], device[0]);
        output.WriteLine($"v41 on {backend}: device mode {Counts(deviceChoice, deviceConveyed)}; by measure {Counts(streamChoice, streamConveyed)}; " +
            $"no room {Counts(noRoomChoice, noRoomConveyed)}; not locked {Counts(unlockedChoice, unlockedConveyed)}; the prompt row from the " +
            $"device's experts: streamed {streamRow:E3}, conveyed {conveyorRow:E3} (bound 1.0E-002)");
        var failures = new List<string>();
        if (!(deviceChoice[0] == 0 && deviceConveyed > 0)) failures.Add($"device mode: {Counts(deviceChoice, deviceConveyed)}");
        if (!(streamChoice[0] > 0 && streamChoice[1] == streamChoice[0] && streamConveyed == 0))
            failures.Add($"by measure: {Counts(streamChoice, streamConveyed)} (want every span streamed)");
        if (!(noRoomChoice[0] > 0 && noRoomChoice[3] == noRoomChoice[0] && noRoomChoice[1] == 0 && noRoomConveyed == noRoomChoice[0]))
            failures.Add($"no room: {Counts(noRoomChoice, noRoomConveyed)} (want every span conveyed)");
        if (!(unlockedChoice[0] > 0 && unlockedChoice[4] == unlockedChoice[0] && unlockedChoice[1] == 0 && unlockedConveyed == unlockedChoice[0]))
            failures.Add($"not locked: {Counts(unlockedChoice, unlockedConveyed)} (want every span conveyed)");
        for (int i = 0; i < conveyor.Count; i++)
        {
            if (!noRoom[i].AsSpan().SequenceEqual(conveyor[i])) failures.Add($"no room: row {i} differs from the device mode's");
            if (!unlocked[i].AsSpan().SequenceEqual(conveyor[i])) failures.Add($"not locked: row {i} differs from the device mode's");
        }
        if (!(streamRow <= 1e-2)) failures.Add($"the streamed prompt row is {streamRow:E3} from the device's experts (bound 1.0E-002)");
        if (!(conveyorRow <= 1e-2)) failures.Add($"the conveyed prompt row is {conveyorRow:E3} from the device's experts (bound 1.0E-002)");
        for (int i = 1; i < streamed.Count; i++)
            if (!(RelL2(streamed[i], device[i]) <= 0.1)) failures.Add($"streamed: decode row {i} is {RelL2(streamed[i], device[i]):E3} from the device's (bound 1.0E-001)");
        Assert.True(failures.Count == 0, $"v41 on {backend}: " + string.Join("; ", failures));
    }

    /// <summary>
    /// A whole host layer's prompt-width span takes the prompt conveyor as a tier with no hot part: every routed expert read
    /// once from its file and computed on the device's grouped products (ggml_ops_moe.cpp, moe_whole_layer_prompt_conveyor).
    /// V4.1 with every layer's experts on the host, a 200-token prompt: on, the conveyor counts the prompt's spans and the
    /// prompt's row answers as the device's own experts do (1e-2: the device's products but for the order of a row's route
    /// sums), the decode rows after it (the host's kernels) within the host arithmetic's near-tie bound (ClampedTiers'); off,
    /// no span takes it and the rows are the old path's. The test seam turns it on and off for every whole host layer; by
    /// default only the layers a model marks take it, on ggml_vulkan (<see cref="WholeHostLayersTakeTheConveyorWhereThePageCacheCannotHoldThemOnGgmlVulkan"/>).
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void WholeHostLayerPromptSpansTakeTheConveyorOnGgmlCuda() => WholeHostLayerPromptConveyor(BackendType.GgmlCuda);

    /// <summary><see cref="WholeHostLayerPromptSpansTakeTheConveyorOnGgmlCuda"/> on ggml_vulkan (DeepSeek V4.1's whole-layer plan on
    /// an A40 whose host cannot cache the tiered plan's host experts).</summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void WholeHostLayerPromptSpansTakeTheConveyorOnGgmlVulkan() => WholeHostLayerPromptConveyor(BackendType.GgmlVulkan);

    private void WholeHostLayerPromptConveyor(BackendType backend)
    {
        int[] prompt = DeepSeekGoldens.Tokens(200, 0x9F1C3u);
        int[] next = DeepSeekGoldens.Tokens(3, 0x4B7D1u);
        List<float[]> Rows(int? conveyor, out long spans)
        {
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = BindingClamp;
            IDisposable scope = conveyor != null ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            try
            {
                using StandardDecoderModel model = Create("v41", null, backend, _dir);
                if (conveyor is int mode) GgmlBasicOps.MoeWholeLayerPromptModeForTests(mode);
                long before = GgmlBasicOps.MoePromptColdCounters()[0];
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                spans = GgmlBasicOps.MoePromptColdCounters()[0] - before;
                return rows;
            }
            finally
            {
                GgmlBasicOps.MoeWholeLayerPromptModeForTests(-1);
                scope?.Dispose();
                DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
            }
        }
        List<float[]> device = Rows(null, out _);
        List<float[]> on = Rows(1, out long onSpans), off = Rows(0, out long offSpans);
        double onPrompt = RelL2(on[0], device[0]), offPrompt = RelL2(off[0], device[0]), onDecode = 0, offDecode = 0;
        for (int i = 1; i < on.Count; i++)
        {
            onDecode = Math.Max(onDecode, RelL2(on[i], device[i]));
            offDecode = Math.Max(offDecode, RelL2(off[i], device[i]));
        }
        output.WriteLine($"v41 on {backend}, whole host layers: the conveyor took {onSpans} prompt spans on, {offSpans} off; the prompt's row "
            + $"{onPrompt:E3} from the device's experts on (bound 1.0E-002), {offPrompt:E3} off; the decode rows {onDecode:E3} on, {offDecode:E3} off "
            + "(bound 1.0E-001)");
        Assert.True(onSpans > 0, $"v41 on {backend}: no whole host layer's prompt span took the conveyor");
        Assert.True(offSpans == 0, $"v41 on {backend}: {offSpans} prompt spans took the conveyor with it off");
        Assert.True(onPrompt <= 1e-2, $"v41 on {backend}: the conveyed prompt's row is {onPrompt:E3} from the device's experts (bound 1.0E-002)");
        Assert.True(onDecode <= 0.1 && offDecode <= 0.1,
            $"v41 on {backend}: a decode row is {Math.Max(onDecode, offDecode):E3} from the device's experts (bound 1.0E-001)");
    }

    /// <summary>
    /// By default a whole host layer's prompt spans take the conveyor on a discrete ggml_vulkan device only where the host's page
    /// cache cannot hold the host experts (the model marks those layers at load): there each routed expert's read from disk is
    /// the cost, and the conveyor's parallel preads halved DeepSeek V4.1's prompts on an A40; where the cache holds them the
    /// stream path's uploads from cached pages were faster (Qwen3.8 Flash Next, --n-cpu-moe 18: an 8K prompt 13.4 s against
    /// 20.2). Never by default on ggml_cuda. V4.1 with every layer's experts on the host, a 200-token prompt; the host's memory
    /// is a test seam.
    /// </summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void WholeHostLayersTakeTheConveyorWhereThePageCacheCannotHoldThemOnGgmlVulkan() => WholeLayerConveyorByHostMemory(BackendType.GgmlVulkan);

    /// <summary><see cref="WholeHostLayersTakeTheConveyorWhereThePageCacheCannotHoldThemOnGgmlVulkan"/> on ggml_cuda, which keeps
    /// the stream path (its rows are the resident layers' exactly) whatever the host's memory.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void WholeHostLayersKeepTheStreamPathOnGgmlCuda() => WholeLayerConveyorByHostMemory(BackendType.GgmlCuda);

    private void WholeLayerConveyorByHostMemory(BackendType backend)
    {
        int[] prompt = DeepSeekGoldens.Tokens(200, 0x9F1C3u);
        long Spans(long hostMemory)
        {
            StandardDecoderModel.HostMemoryAvailableForTests.Value = hostMemory;
            IDisposable scope = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
            try
            {
                using StandardDecoderModel model = Create("v41", null, backend, _dir);
                if (GgmlBasicOps.IsActiveDeviceIntegrated())
                    return -1;   // an integrated device shares the host's memory: nothing is marked
                long before = GgmlBasicOps.MoePromptColdCounters()[0];
                model.Forward(prompt);
                return GgmlBasicOps.MoePromptColdCounters()[0] - before;
            }
            finally
            {
                scope.Dispose();
                StandardDecoderModel.HostMemoryAvailableForTests.Value = null;
            }
        }
        long noRoom = Spans(1L << 20), room = Spans(1L << 50);
        output.WriteLine($"v41 on {backend}, whole host layers: {noRoom} conveyor spans where the page cache cannot hold the host experts, "
            + $"{room} where it can");
        if (noRoom < 0)
            return;
        if (backend == BackendType.GgmlVulkan)
            Assert.True(noRoom > 0, $"v41 on {backend}: no prompt span took the conveyor where the page cache cannot hold the host experts");
        else
            Assert.True(noRoom == 0, $"v41 on {backend}: {noRoom} prompt spans took the conveyor by default");
        Assert.True(room == 0, $"v41 on {backend}: {room} prompt spans took the conveyor where the page cache holds the host experts");
    }

    /// <summary>
    /// The prompt conveyor reads a mapped expert with pread on the file behind the mapping, its file source cached by address.
    /// A later mapping placed over a released one's addresses is another file (or the same file at another base): the cached
    /// source must not answer for it. Before, it did: a whole-layer V4.1 model and then a tiered one in one process on
    /// ggml_vulkan computed the second model's experts from the first mapping's offsets (rows 1.5 relL2 from the reference in
    /// every other run). Two files of different bytes, mapped one after the other (Linux, where the conveyor preads).
    /// </summary>
    [Fact]
    public unsafe void TheConveyorsFileSourceFollowsTheMappingNowAtAnAddress()
    {
        if (!OperatingSystem.IsLinux())
            return;
        Directory.CreateDirectory(_dir);
        const int bytes = 1 << 20;
        string a = Path.Combine(_dir, "conveyor-source-a.bin"), b = Path.Combine(_dir, "conveyor-source-b.bin");
        File.WriteAllBytes(a, Enumerable.Range(0, bytes).Select(i => (byte)(i * 7 + 1)).ToArray());
        File.WriteAllBytes(b, Enumerable.Range(0, bytes).Select(i => (byte)(i * 13 + 5)).ToArray());
        var reused = 0;
        IntPtr previous = IntPtr.Zero;
        foreach (string path in new[] { a, b, a, b })
        {
            using var file = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0,
                System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
            using var view = file.CreateViewAccessor(0, 0, System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
            byte* basePtr = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref basePtr);
            try
            {
                var at = (IntPtr)(basePtr + view.PointerOffset + 4096);
                var read = new byte[256];
                Assert.Equal(1, GgmlBasicOps.MoeMappedSourceReadForTests(at, read));
                Assert.True(new ReadOnlySpan<byte>((void*)at, read.Length).SequenceEqual(read),
                    $"the conveyor read {Path.GetFileName(path)}'s mapping from another file's bytes");
                if (at == previous) reused++;
                previous = at;
            }
            finally { view.SafeMemoryMappedViewHandle.ReleasePointer(); }
        }
        output.WriteLine($"{reused} of 3 mappings landed on the previous one's address");
    }

    /// <summary>
    /// The automatic plan is the same whatever the host's page cache can hold, on a discrete ggml_vulkan device as on ggml_cuda.
    /// From 9e420d1d a Vulkan host that could not cache the experts a tier leaves it took whole layers instead; once the tier's
    /// adaptive swaps took only resident experts and copied them on the device's copy engine, the tier won there too (DeepSeek
    /// V4.1 GSQ-RCO IQ2_XXS on an A40 in a 55 GB cgroup, ABBA x3: decode 5.85 against 4.05 tok/s, an 8K prompt 76.6 against
    /// 102.0 s), so the check was retired. The host's memory and the device's resident layers are test seams; an explicit
    /// offload is left as named.
    /// </summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void AutoPlanIsTheSameWhateverTheHostsMemoryOnGgmlVulkan() => AutoPlanHostMemory(BackendType.GgmlVulkan);

    /// <summary><see cref="AutoPlanIsTheSameWhateverTheHostsMemoryOnGgmlVulkan"/> on ggml_cuda, where only a tier with a pinned window reads it (SplitPinnedWindow); these layers' experts are too few for
    /// one.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void AutoPlanIsTheSameWhateverTheHostsMemoryOnGgmlCuda() => AutoPlanHostMemory(BackendType.GgmlCuda);

    private void AutoPlanHostMemory(BackendType backend)
    {
        const int resident = 2;
        StandardDecoderModel.PlanResidentExpertLayersForTests.Value = resident;
        try
        {
            bool[] Plan(long hostMemory, bool explicitOffload)
            {
                StandardDecoderModel.HostMemoryAvailableForTests.Value = hostMemory;
                using IDisposable scope = explicitOffload ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
                using StandardDecoderModel model = Create("v41", null, backend, _dir);
                return model.ExpertOnHostForTests?.ToArray();
            }
            // 1 MiB available: past the process's headroom, no room for any host expert; then room for every one.
            bool[] noRoom = Plan(1L << 20, false), room = Plan(1L << 50, false);
            Assert.NotNull(noRoom);
            Assert.True(noRoom.SequenceEqual(room), $"{backend}: the host's memory changed the automatic plan");
            output.WriteLine($"{backend}: experts on the host by layer, either way: {string.Join("", noRoom.Select(h => h ? '1' : '0'))}");
            // An explicit offload is left as named: no automatic plan is made.
            Assert.True(Plan(1L << 20, true) == null, $"{backend}: the automatic plan changed an explicit offload");
        }
        finally
        {
            StandardDecoderModel.PlanResidentExpertLayersForTests.Value = null;
            StandardDecoderModel.HostMemoryAvailableForTests.Value = null;
        }
    }

    /// <summary>
    /// A host-expert pause runs only where its step reads the layer's result. A step that reads nothing past the last layer
    /// leaves that layer's output unread: a prompt piece before its request's last (it runs no head), or a piece before YOCO's
    /// replay start, which runs the later layers over one kept row for their caches. ggml leaves such a layer's device nodes
    /// out of the step, but the graph builder expanded every pause regardless, so the host computed the last MoE layer for
    /// nothing: every route, its tier part being unreached too ("the tier part is not in the step's graph; the seam computes
    /// the layer untiered" - DeepSeek V4.1's layer 39 on its YOCO pieces, Qwen3.8 Flash Next's layer 47 on the first 4,096
    /// rows of a longer prompt), and before the seams checked their tensors' memory it wrote slots the allocator had not
    /// placed (DeepSeek V4.1 aborted the server on an A40 at four concurrent requests). Here every layer runs at a host seam,
    /// tiered and untiered, and a 700-token prompt runs as two pieces (512 and 188 rows), or under YOCO as a cut piece and
    /// its replay: the pieces drop the last layer's pause where nothing reads it, so its seams route the final piece's rows
    /// only (YOCO: the replay's, not the cut piece's kept row) while every other layer routes all of its rows, every decode
    /// step routes on every layer, no layer is computed untiered, and the answers stay the device-resident model's. The walk leaves
    /// an unread last layer's experts out before a graph is built, so the pieces emit no such pause, and drop one only with that
    /// switched off (<see cref="StandardDecoderModel.UnreadStreamPruningDisabledForTests"/>).
    /// </summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void AnUnreadLastLayerRunsNoHostSeamOnGgmlCpu() => AnUnreadLastLayerRunsNoHostSeam(BackendType.GgmlCpu);

    /// <summary><see cref="AnUnreadLastLayerRunsNoHostSeamOnGgmlCpu"/> on ggml_metal, whose decode-width tiers compute their
    /// held routes at the seam (tsm).</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void AnUnreadLastLayerRunsNoHostSeamOnGgmlMetal() => AnUnreadLastLayerRunsNoHostSeam(BackendType.GgmlMetal);

    /// <summary><see cref="AnUnreadLastLayerRunsNoHostSeamOnGgmlCpu"/> on ggml_cuda, whose tiers take prompt spans too.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void AnUnreadLastLayerRunsNoHostSeamOnGgmlCuda() => AnUnreadLastLayerRunsNoHostSeam(BackendType.GgmlCuda);

    /// <summary><see cref="AnUnreadLastLayerRunsNoHostSeamOnGgmlCpu"/> on ggml_vulkan, whose tiered prompt spans take the same
    /// seams and conveyor as ggml_cuda's.</summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void AnUnreadLastLayerRunsNoHostSeamOnGgmlVulkan() => AnUnreadLastLayerRunsNoHostSeam(BackendType.GgmlVulkan);

    private void AnUnreadLastLayerRunsNoHostSeam(BackendType backend)
    {
        // Pieces of 512 rows on every backend: steps that stream experts are wider by default and would take the prompt whole.
        StandardDecoderModel.RingGeometryForTests.Value = (StandardDecoderModel.RingStepRows, StandardDecoderModel.RingAlignment);
        try { UnreadLastLayerRunsNoHostSeam(backend); }
        finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
    }

    private void UnreadLastLayerRunsNoHostSeam(BackendType backend)
    {
        int[] prompt = DeepSeekGoldens.Tokens(700, 0x5E1D7u);
        int[] next = DeepSeekGoldens.Tokens(3, 0x2C4B9u);
        const int last = Dsv41PrefillSplitFixture.Layers - 1;
        const long used = Dsv41PrefillSplitFixture.ExpertsUsed;
        var failures = new List<string>();
        foreach (bool yoco in new[] { false, true })
        {
            // Rows of the prompt and each decode step; each layer's host routes over the prompt and over the steps.
            List<float[]> Rows(bool hosted, bool tiered, bool emitted, out long[] promptRoutes, out long[] stepRoutes, out int pieceRows)
            {
                using IDisposable scope = hosted ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
                using StandardDecoderModel model = Create("v41", null, backend, _dir, yoco);
                model.UnreadStreamPruningDisabledForTests = emitted;
                if (tiered) Assert.True(model.RegisterExpertTiersForTests(Dsv41PrefillSplitFixture.Experts / 2, 0) > 0, "no layer took a tier");
                long[] Routes() => Enumerable.Range(0, last + 1).Select(l => model.RoutingCountsForTests(l) is { } counts
                    ? (long)counts.Aggregate(0UL, (a, b) => a + b) : 0).ToArray();
                pieceRows = model.MaxSequenceStepRows;
                long[] start = Routes();
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                long[] afterPrompt = Routes();
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                long[] end = Routes();
                promptRoutes = afterPrompt.Zip(start, (x, y) => x - y).ToArray();
                stepRoutes = end.Zip(afterPrompt, (x, y) => x - y).ToArray();
                return rows;
            }
            List<float[]> device = Rows(hosted: false, tiered: false, emitted: false, out _, out _, out _);
            foreach (var (tiered, emitted) in new[] { (false, false), (true, false), (false, true), (true, true) })
            {
                long[] guards = GgmlBasicOps.HostMoeSeamGuards();
                List<float[]> rows = Rows(hosted: true, tiered, emitted, out long[] routes, out long[] steps, out int pieceRows);
                long untiered = GgmlBasicOps.HostMoeSeamGuards()[0] - guards[0], dropped = GgmlBasicOps.HostMoeSeamGuards()[1] - guards[1];
                double worst = 0;
                for (int i = 0; i < rows.Count; i++)
                    worst = rows[i].All(float.IsFinite) ? Math.Max(worst, RelL2(rows[i], device[i])) : double.PositiveInfinity;
                string run = $"{(yoco ? "yoco" : "pieces")}, {(tiered ? "tiered" : "untiered")}{(emitted ? ", the last layer emitted" : "")}";
                output.WriteLine($"v41 {run} on {backend}: prompt routes by layer {string.Join(", ", routes)}; decode {string.Join(", ", steps)}; " +
                    $"{dropped} pause(s) dropped, {untiered} seam(s) computed untiered; rows {worst:E3} from the device-resident model's");
                if (dropped > 0 != emitted) failures.Add($"{run}: {dropped} pause(s) dropped");
                if (untiered != 0) failures.Add($"{run}: {untiered} seam(s) computed a layer untiered");
                // The pieces: every layer but the last routes every prompt row (no pause a later layer reads is dropped), the last
                // only the final piece's. YOCO: the layers before its replay route every row; the replay layers the replay's rows
                // and, in the cut piece, one kept row - which the last layer, whose result that piece does not read, leaves out.
                long final = prompt.Length - (prompt.Length - 1) / pieceRows * pieceRows;
                for (int l = 0; l < (yoco ? last - 1 : last); l++)
                    if (routes[l] != used * prompt.Length) failures.Add($"{run}: layer {l} took {routes[l]} prompt routes, not {used * prompt.Length}");
                if (!yoco && routes[last] != used * final)
                    failures.Add($"{run}: the last layer took {routes[last]} prompt routes, not the final piece's {used * final}");
                if (yoco && !(routes[last] > 0 && routes[last] < routes[last - 1]))
                    failures.Add($"{run}: the last layer took {routes[last]} prompt routes, the replay layer before it {routes[last - 1]}");
                if (steps.Any(r => r != used * next.Length))
                    failures.Add($"{run}: decode routes {string.Join(", ", steps)}, not {used * next.Length} on every layer");
                if (!(worst <= 0.1)) failures.Add($"{run}: rows {worst:E3} from the device-resident model's (bound 1.0E-001)");
            }
        }
        Assert.True(failures.Count == 0, $"v41 on {backend}: " + string.Join("; ", failures));
    }

    /// <summary>
    /// On a discrete ggml_vulkan device a tiered pass's seams queue their transfers through pinned memory (ggml_ops_moe.cpp,
    /// HostMoeSeamIo): a seam's ids, input and weights read behind its segment and waited for with it, the tier plan's slots and
    /// weights and moe_out's upload written in front of the nodes that read them, the tier part submitted without a wait beside
    /// the host's routes - where each transfer had waited on a fence of its own. The same bytes move, so V4.1's prompt and
    /// decode rows with fixed slots for half the experts (the host computing the other routes, V4.1's own graph ops on the host
    /// between the slices) are bit for bit those of the synchronous transfers they fall back to without pinned memory (the
    /// PinnedUnavailable fault), and every step queued them. The tier's slots were filled through pinned memory on the copy
    /// engine in one run and by the synchronous writes in the other, so the rows also hold the two fills to the same bytes.
    /// </summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void TieredSeamsQueueTheirTransfersBitForBitOnGgmlVulkan() => TieredSeamsQueueTheirTransfersBitForBit(BackendType.GgmlVulkan);

    /// <summary>The same on ggml_cuda, whose page-locked memory serves every device.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TieredSeamsQueueTheirTransfersBitForBitOnGgmlCuda() => TieredSeamsQueueTheirTransfersBitForBit(BackendType.GgmlCuda);

    private void TieredSeamsQueueTheirTransfersBitForBit(BackendType backend)
    {
        int[] prompt = DeepSeekGoldens.Tokens(6, 0x51A7u);
        int[] next = DeepSeekGoldens.Tokens(6, 0x7A11E5u);
        bool integrated = false;
        List<float[]> Rows(bool queued, out long passes)
        {
            if (!queued) GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.PinnedUnavailable, int.MaxValue);
            try
            {
                using IDisposable scope = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
                using StandardDecoderModel model = Create("v41", null, backend, _dir);
                Assert.True(model.RegisterExpertTiersForTests(Dsv41PrefillSplitFixture.Experts / 2, 0) > 0, "no layer took a tier");
                integrated = GgmlBasicOps.IsActiveDeviceIntegrated();
                long before = GgmlBasicOps.HostMoeSeamIoPasses();
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                passes = before < 0 ? -1 : GgmlBasicOps.HostMoeSeamIoPasses() - before;
                return rows;
            }
            finally
            {
                if (!queued) GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.PinnedUnavailable, 0);
            }
        }
        List<float[]> queuedRows = Rows(true, out long queuedPasses);
        List<float[]> waitedRows = Rows(false, out long waitedPasses);
        output.WriteLine($"v41 on {backend} (integrated {integrated}): {queuedPasses} passes queued their seams' transfers over "
            + $"{1 + next.Length} steps; without pinned memory {waitedPasses}");
        // An integrated device's memory is the host's: its transfers are plain copies, so nothing is queued there.
        if (queuedPasses >= 0 && !integrated)
        {
            Assert.True(queuedPasses >= 1 + next.Length, $"only {queuedPasses} passes queued their transfers over {1 + next.Length} steps");
            Assert.Equal(0, waitedPasses);
        }
        for (int i = 0; i < queuedRows.Count; i++)
            Assert.True(queuedRows[i].AsSpan().SequenceEqual(waitedRows[i]),
                $"row {i} differs between queued and synchronous seam transfers (relL2 {RelL2(queuedRows[i], waitedRows[i]):E3})");
    }

    /// <summary>
    /// Decode steps of a tiered V4.1 whose Engram table stays on the host take its rows while they run: the graph starts before
    /// the rows are read and lands them right before the first node that reads them, inside the pass that pauses for the experts.
    /// The logits are the traced steps' (which read the rows first), bit for bit. Without host experts, the run waits for them.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(true)]
    [InlineData(false)]
    public void EngramRowsLandWhileTheStepRunsBitForBitOnGgmlCuda(bool hostExperts)
    {
        int[] prompt = DeepSeekGoldens.Tokens(40, 0x3C6EF372u);
        int[] next = DeepSeekGoldens.Tokens(12, 0xA54FF53Au);
        List<float[]> Rows(bool advance, out long landed, out long waited, out int advances)
        {
            using IDisposable scope = hostExperts ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            DeepSeek41RuntimeModel.EngramOnHostForTests.Value = true;
            try
            {
                using StandardDecoderModel model = Create("v41", null, BackendType.GgmlCuda, _dir);
                if (hostExperts) Assert.True(model.RegisterExpertTiersForTests(Dsv41PrefillSplitFixture.Experts / 2, 0) > 0, "no layer took a tier");
                model.DecodeAdvanceDisabled = !advance;
                (long Landed, long Waited) before = GgmlBasicOps.LateInputCounters();
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
                (long Landed, long Waited) after = GgmlBasicOps.LateInputCounters();
                (landed, waited, advances) = (after.Landed - before.Landed, after.Waited - before.Waited, model.DecodeAdvances);
                return rows;
            }
            finally { DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null; }
        }
        List<float[]> traced = Rows(false, out long tracedLanded, out long tracedWaited, out int none);
        List<float[]> advanced = Rows(true, out long landed, out long waited, out int advances);
        output.WriteLine($"host experts {hostExperts}: {advances} of {next.Length} steps advanced, {landed} Engram inputs landed in their pass, {waited} waited for before it");
        Assert.Equal((0, 0L, 0L), (none, tracedLanded, tracedWaited));
        Assert.True(advances >= next.Length / 2, $"{advances} of {next.Length} steps advanced");
        Assert.Equal(hostExperts ? (advances, 0L) : (0L, advances), (landed, waited));
        for (int i = 0; i < traced.Count; i++)
            Assert.True(traced[i].AsSpan().SequenceEqual(advanced[i]), $"row {i} differs (relL2 {RelL2(advanced[i], traced[i]):E3})");
    }

    /// <summary>
    /// Forced allocation and placement failures at the host-MoE seams (TSGgml_HostMoeInjectSeamFaults) of a tiered V4.1
    /// prompt and its decode steps on ggml_cuda: a step graph without the tier part, the prompt conveyor's device staging
    /// and the MoE-stream graphs failing to allocate each take their fallback and answer as the unhindered model does
    /// (within the host arithmetic's near-tie bound, ClampedTiers'); a seam whose inputs have no memory fails its step with
    /// the graph-allocation error the runtime retries ("failed to allocate the graph's compute memory"), not an abort, and
    /// the model serves the next request.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void HostSeamAllocationFailuresFallBackOrFailCleanlyOnGgmlCuda() => HostSeamAllocationFailures(BackendType.GgmlCuda);

    /// <summary><see cref="HostSeamAllocationFailuresFallBackOrFailCleanlyOnGgmlCuda"/> on ggml_vulkan: its tiered prompt spans
    /// stage their cold experts through the same conveyor, whose staging may find no device memory.</summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void HostSeamAllocationFailuresFallBackOrFailCleanlyOnGgmlVulkan() => HostSeamAllocationFailures(BackendType.GgmlVulkan);

    private void HostSeamAllocationFailures(BackendType backend)
    {
        int[] prompt = DeepSeekGoldens.Tokens(200, 0x9F1C3u);
        int[] next = DeepSeekGoldens.Tokens(3, 0x4B7D1u);
        StandardDecoderModel Tiered(IDisposable[] scope)
        {
            scope[0] = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
            StandardDecoderModel model = Create("v41", null, backend, _dir);
            Assert.True(model.RegisterExpertTiersForTests(Dsv41PrefillSplitFixture.Experts / 2, 0) > 0, "no layer took a tier");
            return model;
        }
        List<float[]> Serve(StandardDecoderModel model)
        {
            model.ResetKVCache();
            var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
            foreach (int token in next) rows.Add((float[])model.Forward(new[] { token }).Clone());
            return rows;
        }
        var scope = new IDisposable[1];
        try
        {
            List<float[]> reference;
            try
            {
                using StandardDecoderModel model = Tiered(scope);
                reference = Serve(model);
            }
            finally { scope[0]?.Dispose(); }
            var failures = new List<string>();
            foreach (var fault in new[] { GgmlBasicOps.HostMoeSeamFault.TierUnplaced, GgmlBasicOps.HostMoeSeamFault.StagingAllocation,
                         GgmlBasicOps.HostMoeSeamFault.StreamAllocation })
            {
                long[] guardsBefore = GgmlBasicOps.HostMoeSeamGuards();
                List<float[]> rows;
                try
                {
                    using StandardDecoderModel model = Tiered(scope);
                    GgmlBasicOps.HostMoeInjectSeamFaults(fault, int.MaxValue);
                    rows = Serve(model);
                }
                finally { GgmlBasicOps.HostMoeInjectSeamFaults(fault, 0); scope[0]?.Dispose(); }
                long untiered = GgmlBasicOps.HostMoeSeamGuards()[0] - guardsBefore[0];
                double worst = 0;
                for (int i = 0; i < rows.Count; i++)
                {
                    if (!rows[i].All(float.IsFinite)) failures.Add($"{fault}: row {i} is not finite");
                    worst = Math.Max(worst, RelL2(rows[i], reference[i]));
                }
                output.WriteLine($"{fault}: rows {worst:E3} from the unhindered model's; {untiered} seam(s) computed untiered");
                if (!(worst <= 0.1)) failures.Add($"{fault}: rows {worst:E3} from the unhindered model's (bound 1.0E-001)");
                if (fault == GgmlBasicOps.HostMoeSeamFault.TierUnplaced && untiered <= 0) failures.Add("TierUnplaced: no seam computed untiered");
            }

            try
            {
                using StandardDecoderModel model = Tiered(scope);
                {
                    long failedBefore = GgmlBasicOps.HostMoeSeamGuards()[2];
                    model.ResetKVCache();
                    GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.InputsUnplaced, 1);
                    InvalidOperationException error;
                    try { error = Assert.ThrowsAny<InvalidOperationException>(() => model.Forward(prompt)); }
                    finally { GgmlBasicOps.HostMoeInjectSeamFaults(GgmlBasicOps.HostMoeSeamFault.InputsUnplaced, 0); }
                    output.WriteLine($"InputsUnplaced: {error.Message}");
                    if (!error.Message.Contains("failed to allocate the graph's compute memory", StringComparison.Ordinal))
                        failures.Add($"InputsUnplaced: the step failed with \"{error.Message}\", not as a graph's compute allocation");
                    if (GgmlBasicOps.HostMoeSeamGuards()[2] <= failedBefore) failures.Add("InputsUnplaced: no seam reported the failure");
                    List<float[]> after = Serve(model);
                    double worst = 0;
                    for (int i = 0; i < after.Count; i++) worst = Math.Max(worst, RelL2(after[i], reference[i]));
                    output.WriteLine($"InputsUnplaced: the next request's rows {worst:E3} from the unhindered model's");
                    if (!(worst <= 0.1)) failures.Add($"InputsUnplaced: the next request's rows {worst:E3} from the unhindered model's");
                }
            }
            finally { scope[0]?.Dispose(); }
            Assert.True(failures.Count == 0, $"v41 seams on {backend}: " + string.Join("; ", failures));
        }
        finally
        {
            foreach (GgmlBasicOps.HostMoeSeamFault fault in Enum.GetValues<GgmlBasicOps.HostMoeSeamFault>())
                GgmlBasicOps.HostMoeInjectSeamFaults(fault, 0);
        }
    }

    private void ClampedHostExperts(BackendType backend, string fixture, Action<StandardDecoderModel> onHostRun = null)
    {
        int[] prompt = Prompts[0];
        int[] next = DeepSeekGoldens.Tokens(4, 0x3C1A5Bu);
        List<float[]> Rows(bool host, float? clamp)
        {
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = clamp;
            IDisposable scope = host ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            try
            {
                using StandardDecoderModel model = Create(fixture, null, backend, _dir);
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int t in next) rows.Add((float[])model.Forward(new[] { t }).Clone());
                if (host)
                {
                    // The tensor executors ran host-expert ops (the managed one computes their routes where its device is, host
                    // memory; MLX's expert host computes them on the host kernel); GGML's seams count the routes they computed.
                    // The direct CUDA executor runs the op on its own paths, which the census does not count: the prompt's steps
                    // stream their experts (the expert host counts them), and a decode row's experts outside the tier are read
                    // in place from their packed pinned copies or computed by the host behind the doorbell.
                    bool ran = backend == BackendType.Cuda
                        ? model.ExpertHostCountsForTests.HostRoutes + model.ExpertHostCountsForTests.StreamedSteps > 0
                        : backend is BackendType.Cpu or BackendType.Mlx
                        ? model.Census.Paths.HostExpertOps > 0 && (backend == BackendType.Cpu || model.ExpertHostCountsForTests.HostRoutes > 0)
                        : model.RoutingCountsForTests(model.Config.NumLayers - 1) is { } routes && routes.Any(r => r > 0);
                    string detail = model.GraphExecutorForTests is TensorSharp.Cuda.CudaGraphExecutor cuda
                        ? $" (host routes {model.ExpertHostCountsForTests.HostRoutes}, streamed steps {model.ExpertHostCountsForTests.StreamedSteps}, "
                          + $"doorbell calls {cuda.DoorbellCalls}, generic-path calls {cuda.HostExpertFallbacks})"
                        : "";
                    Assert.True(ran, $"{fixture} on {backend}: no route ran on the host{detail}");
                    onHostRun?.Invoke(model);
                }
                return rows;
            }
            finally
            {
                scope?.Dispose();
                DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
            }
        }
        List<float[]> device = Rows(host: false, BindingClamp), hosted = Rows(host: true, BindingClamp), unclamped = Rows(host: false, null);
        // The host kernels round the activations to the experts' 8 bits, as ggml-cpu's products do (ggml_cpu: the same sums, 0
        // apart; the managed executor computes these routes with its own device products: 0 apart too). The GPU lanes' device
        // products keep other bits (MLX: F32 activations), 1.6e-3 to 2.6e-3 from the host's rows on MLX, and that rounding may
        // flip a near-tied route in a later layer: 5.1e-2 at V4.1's first decode row on MLX (M5 Pro). A missing or wrong
        // clamp moves every row by more than 0.5 (checked first), so 0.1 still holds the clamp.
        double bound = backend is BackendType.GgmlCpu or BackendType.Cpu ? 0 : 0.1;
        double worst = 0, clampEffect = double.MaxValue;
        for (int i = 0; i < device.Count; i++)
        {
            double rel = RelL2(hosted[i], device[i]);
            worst = Math.Max(worst, rel);
            clampEffect = Math.Min(clampEffect, RelL2(unclamped[i], device[i]));
            output.WriteLine($"{fixture} on {backend} row {i}: host experts {rel:E3} from the device's (clamp {BindingClamp}); the clamp moves "
                + $"the row by {RelL2(unclamped[i], device[i]):E3}");
        }
        Assert.True(clampEffect > 0.3, $"{fixture} on {backend}: the clamp {BindingClamp} moves a row by only {clampEffect:E3}");
        Assert.True(worst <= bound, $"{fixture} on {backend}: host experts {worst:E3} from the device's (bound {bound:E1})");
    }

    private void DsparkOverHostExperts(BackendType backend, string fixture, string layout)
    {
        DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = BindingClamp;
        IDisposable scope = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        try
        {
            Lossless(backend, fixture, layout, yoco: false);
            output.WriteLine($"{fixture}+{layout} on {backend}: over host experts (every layer, clamp {BindingClamp})");
        }
        finally
        {
            scope.Dispose();
            DeepSeek4RuntimeModel.RoutedExpertClampForTests.Value = null;
        }
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = (double)a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>The prompt step of a load whose routed experts stay on the host: wider where every step copies or reads each
    /// missed expert once (ggml_cuda, ggml_metal), llama.cpp's ubatch where the experts are on the device or the host computes
    /// them.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(BackendType.GgmlCuda, StandardDecoderModel.StreamedExpertsRingStepRows)]
    public void PromptStepsAreWiderWhereExpertsStreamOnGgmlCuda(BackendType backend, int rows) => StepWidths(backend, rows);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlMetal, StandardDecoderModel.MetalStreamedExpertsRingStepRows)]
    public void PromptStepsAreWiderWhereExpertsStreamOnGgmlMetal(BackendType backend, int rows) => StepWidths(backend, rows);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlCpu, StandardDecoderModel.RingStepRows)]
    public void PromptStepsKeepTheirWidthOnGgmlCpu(BackendType backend, int rows) => StepWidths(backend, rows);

    private void StepWidths(BackendType backend, int hosted)
    {
        using (StandardDecoderModel resident = Create("v41", null, backend, _dir))
            Assert.Equal(StandardDecoderModel.RingStepRows, resident.RingStepRowsInUse);
        using IDisposable scope = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        using StandardDecoderModel model = Create("v41", null, backend, _dir);
        Assert.Equal(hosted, model.RingStepRowsInUse);
    }

    /// <summary>The DSpark drafter drafts for greedy requests on a timing-free schedule (no cost governor: its verdicts follow the
    /// clock, and on the GPU lanes the text follows the schedule); the trunk alone keeps the default.</summary>
    [Fact]
    public void GreedyDsparkRunsOnATimingFreeSchedule()
    {
        using (StandardDecoderModel model = Create("v41", DeepSeekGoldens.V41Drafter, BackendType.Cpu, _dir))
            Assert.True(((ISpeculativeTarget)model).SpecGreedyScheduleIsTimingFree);
        using (StandardDecoderModel plain = Create("v41", null, BackendType.Cpu, _dir))
            Assert.False(((ISpeculativeTarget)plain).SpecGreedyScheduleIsTimingFree);
    }

    // ---------------------------------------------------------------- the loader

    /// <summary>V4.1 takes its own layouts: V4's <c>deepseek4-dspark</c> no (V4 left the project); a dflash export only with a
    /// noise token and Markov rank (the target's record, else the drafter's own: the plain dflash fixture records none beside
    /// the v41 fixture, which records none either), and only one that agrees with the target's record; each refusal names
    /// why.</summary>
    [Theory]
    [InlineData("v41", DeepSeekGoldens.RefusedV4Layout, "not a deepseek41 DSpark drafter")]
    [InlineData("v41", DeepSeekGoldens.DflashDrafter, "tokenizer.ggml.mask_token_id")]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafterOtherNoise, "deepseek41.dspark.noise_token_id")]
    [InlineData("v41-dflash", DeepSeekGoldens.DflashDrafterOtherRank, "deepseek41.dspark.markov_rank")]
    public void ADrafterOfAnotherLayoutIsRefused(string fixture, string layout, string because)
    {
        var e = Assert.ThrowsAny<NotSupportedException>(() => Create(fixture, layout, BackendType.Cpu, _dir).Dispose());
        output.WriteLine(e.Message);
        Assert.Contains(because, e.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// A dflash export beside a V4.1 target that records no drafter (GGUFs from publishers other than Unsloth: the
    /// EngramQ5-Q2_K shards) takes its own noise token (<c>tokenizer.ggml.mask_token_id</c>) and Markov rank (<c>markov_w1</c>'s
    /// rows), as llama.cpp does: the same drafter configuration, and the same drafts and confidences bit for bit, as beside the
    /// target that records them; beside a target whose record agrees it loads alike.
    /// </summary>
    [Fact]
    public void ADflashDrafterBringsItsOwnNoiseTokenWhereTheTargetRecordsNone()
    {
        int[] prompt = DeepSeekGoldens.Tokens(150, 0x51ED27u);
        int anchor = DeepSeekGoldens.Tokens(1, 0x7A3C55u)[0];
        (DFlashConfig Settings, int[] Drafts, float[] Confidences) Draft(string fixture, string layout)
        {
            using StandardDecoderModel model = Create(fixture, layout, BackendType.Cpu, _dir);
            Assert.True(model.HasDFlash && model.DFlashSettings.FamilyBlocks, $"{fixture}+{layout}: no family-block drafter attached");
            // The prompt, then its last two rows committed into the drafter's ring (the catch-up), then a block from the anchor.
            var spec = (ISpeculativeModel)model;
            int vocab = model.Config.VocabSize, feat = spec.SpecFeatureSize;
            var carry = new float[feat];
            spec.SpecForward(prompt[..^2], carry, new float[vocab], false);
            var features = new float[2 * feat];
            spec.SpecForward(prompt[^2..], features, new float[2 * vocab], true);
            var commit = new float[2 * feat];
            Array.Copy(carry, commit, feat);
            Array.Copy(features, 0, commit, feat, feat);
            spec.DraftCatchUp(prompt[^2..], commit, prompt.Length - 2);
            Array.Copy(features, feat, carry, 0, feat);
            var drafts = new int[spec.DraftBlockSize];
            var confidences = new float[drafts.Length];
            spec.DraftBlock(anchor, carry, prompt.Length, drafts, confidences);
            return (model.DFlashSettings, drafts, confidences);
        }
        var recorded = Draft("v41-dflash", DeepSeekGoldens.DflashDrafter);
        var own = Draft("v41", DeepSeekGoldens.DflashDrafterOwnNoise);
        var both = Draft("v41-dflash", DeepSeekGoldens.DflashDrafterOwnNoise);
        output.WriteLine($"target's record: {recorded.Settings} drafts [{string.Join(",", recorded.Drafts)}]");
        output.WriteLine($"drafter's own:   {own.Settings} drafts [{string.Join(",", own.Drafts)}]");
        Assert.Equal(Dsv41DflashFixture.NoiseToken, own.Settings.MaskTokenId);
        Assert.Equal(Dsv41DflashFixture.MarkovRank, own.Settings.MarkovRank);
        foreach (var other in new[] { own, both })
        {
            Assert.Equal(recorded.Settings.ToString(), other.Settings.ToString());
            Assert.Equal(recorded.Settings.MaskTokenId, other.Settings.MaskTokenId);
            Assert.Equal(recorded.Settings.MarkovRank, other.Settings.MarkovRank);
            Assert.Equal(recorded.Drafts, other.Drafts);
            Assert.Equal(recorded.Confidences, other.Confidences);
        }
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

/// <summary>
/// [GgmlTheory] over the DSpark goldens frozen on this host's own lane (<see cref="DeepSeekRuntimeDsparkTests.DsparkCasesOn"/>).
/// It skips visibly on a host whose lane holds none: the PR lane's linux-x64 and linux-arm64 runners, whose lanes were never
/// frozen (the legacy that froze them left with stage S11). A plain theory fails there, because xunit v2 fails a theory whose
/// data has no row ("No data found") instead of skipping it.
/// </summary>
[Xunit.Sdk.TraitDiscoverer("InferenceWeb.Tests.RequiresTraitDiscoverer", "InferenceWeb.Tests")]
[AttributeUsage(AttributeTargets.Method)]
internal sealed class FrozenDsparkTheoryAttribute : TheoryAttribute, Xunit.Sdk.ITraitAttribute
{
    public string RequiresValue { get; }

    public FrozenDsparkTheoryAttribute(BackendType backend)
    {
        RequiresValue = backend.ToString();
        Skip = TestGates.GgmlPinSkip(backend);
        if (Skip == null && !DeepSeekRuntimeDsparkTests.DsparkCasesOn(backend).Any())
            Skip = $"No DSpark goldens were frozen on {DeepSeekGoldens.LaneKey(backend)}: the drafter is held to its own host's lane only, " +
                "and the legacy that froze the lanes is gone (stage S11).";
    }
}
