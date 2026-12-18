// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash speculation on the shared runtime (stage S5 of docs/design/glm53flash-unified.md): the weight-free n-gram drafter
// and the checkpoint's NextN (MTP) head through the runtime's one implementation of each (the speculative decoder, the engine's
// batched verify, the shared draft layer), verify windows over the KDA layers committed from their saved inputs (decision D3's
// KDA commit) or, for comparison, from snapshots, rollbacks across the pooled selection's dense budget, and the NextN draft step
// held to an independent float64 reference (eng/validation/glm5next-nextn-oracle.py). Fixtures: the frozen goldens' (S0; top-k 64,
// so a row attends densely while it sees at most 67 cells) and the same trunk with the NextN block appended (g5n-mtp, its F32
// twin g5n-mtp-f32).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeSpeculationTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-spec-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, string> _fixtures = new();

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    // ---------------------------------------------------------------- fixtures and models

    /// <summary>The frozen fixtures, and the same trunk with the NextN block appended (<c>-mtp</c>).</summary>
    internal static string WriteFixture(string fixture, string dir)
    {
        if (!fixture.StartsWith("g5n-mtp", StringComparison.Ordinal)) return Glm5NextGoldens.WriteFixture(fixture, dir);
        Directory.CreateDirectory(dir);
        return GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(Path.Combine(dir, fixture + ".gguf"), Glm5NextGoldens.ContextLength,
            Glm5NextGoldens.IndexerTopK, float32Matrices: fixture.EndsWith("-f32", StringComparison.Ordinal), nextn: true);
    }

    private string Fixture(string fixture)
    {
        if (_fixtures.TryGetValue(fixture, out string path)) return path;
        return _fixtures[fixture] = WriteFixture(fixture, _dir);
    }

    /// <summary>The speculation <c>--spec</c> resolves to (on, auto): it drafts with a per-token head, so the NextN block loads
    /// (decision D25). The gates below run their models with it, as S5's ran with the block always loaded.</summary>
    internal static readonly SpeculationOptions Drafting = new() { Enabled = true };

    private Glm5NextRuntimeModel Create(string fixture, BackendType backend, bool snapshots = false, SpeculationOptions speculation = null)
        => new(Fixture(fixture), backend, speculation: speculation ?? Drafting, kdaVerifySnapshotsForTests: snapshots);

    private static IDisposable Kv(BackendType backend) => KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));

    private static BackendType BackendOf(string executor) => executor switch
    {
        "managed" => BackendType.Cpu,
        "ggml" => TestGates.PinnedGgmlBackend,
        "mlx" => BackendType.Mlx,
        _ => throw new ArgumentOutOfRangeException(nameof(executor)),
    };

    /// <summary>Cells a row attends densely: past them it selects pools (top_k + kpool - 1 = 67 on the fixtures).</summary>
    private const int Budget = Glm5NextGoldens.SparseBudget;

    /// <summary>The fixtures' one end-of-sequence id ('Z'): the prompts keep off it.</summary>
    private const int Eos = 'Z';

    /// <summary>A prompt of <paramref name="length"/> tokens repeating a <paramref name="period"/>-token phrase (an n-gram drafter
    /// finds its continuations), off the end-of-sequence id.</summary>
    private static int[] Repeating(int length, int period, int first)
        => Enumerable.Range(0, length).Select(i => { int t = first + (i % period) * 3; return t == Eos ? t + 1 : t; }).ToArray();

    /// <summary>The single-request prompts: crossing the 67-cell budget while decoding (54 tokens: the scripted rounds keep 1, 2,
    /// 3, 4 rows from position 54, so the windows from 64 and 65, which straddle the budget, keep 1 and 2 of their 4 rows), and
    /// past it from the prompt (100).</summary>
    private static readonly int[][] DecoderPrompts = { Repeating(54, 6, 40), Repeating(100, 5, 120) };

    /// <summary>The engine's requests: crossing the budget at their ~10th and ~2nd decode steps, selecting from the prompt, and
    /// dense throughout, so selecting and dense windows verify side by side.</summary>
    private static readonly int[][] EnginePrompts = { Repeating(57, 6, 40), Repeating(65, 5, 60), Repeating(90, 4, 120), Repeating(30, 7, 160) };

    private const int DecoderNew = 32;
    private const int EngineNew = 28;

    // ---------------------------------------------------------------- the NextN block

    /// <summary>The NextN block loads as the draft layer (a per-token head over the trunk's final-normed rows, the trunk
    /// following the prompt into it), and changes nothing of the trunk: the g5n-mtp fixtures' greedy outputs are the frozen
    /// fixtures', bit for bit, and a fixture without the block has no head.</summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    [InlineData("g5n-f32", "ggml")]
    public void TheNextNBlockIsTheDraftLayerAndLeavesTheTrunkAlone(string fixture, string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = Kv(backend);
        List<float[]> trunk, withHead;
        using (Glm5NextRuntimeModel plain = Create(fixture, backend))
        {
            Assert.Equal(DraftHeadKind.None, plain.DraftHeadKind);
            trunk = Greedy(plain);
        }
        using (Glm5NextRuntimeModel model = Create(fixture.Replace("g5n", "g5n-mtp"), backend))
        {
            Assert.Null(model.SpeculationRefusal);
            Assert.Equal(DraftHeadKind.PerToken, model.DraftHeadKind);
            Assert.Equal(model.Config.HiddenSize, model.SpecFeatureSize);
            Assert.True(model.DraftSelfCatchUp, "the trunk must follow the prompt into the head");
            Assert.Equal(4, model.Config.NumLayers);
            withHead = Greedy(model);
        }
        for (int i = 0; i < trunk.Count; i++)
            Assert.True(trunk[i].AsSpan().SequenceEqual(withHead[i]), $"{fixture} {executor}: output {i} changed with the NextN block loaded");
        output.WriteLine($"{fixture} {executor}: {trunk.Count} outputs bit for bit with and without the NextN block");

        static List<float[]> Greedy(ModelBase model)
        {
            int[] prompt = Glm5NextGoldens.Tokens(48, 0x1B873593u);
            float[] last = (float[])model.ForwardRefill(prompt).Clone();
            var outputs = new List<float[]> { last };
            for (int i = 0; i < 30; i++)
            {
                last = (float[])model.Forward(new[] { Glm5NextGoldens.ArgMax(last) }).Clone();
                outputs.Add(last);
            }
            return outputs;
        }
    }

    // ---------------------------------------------------------------- the NextN block loads only to draft with (D25)

    /// <summary>The speculations that do not draft with the NextN head: none (no <c>--spec</c>), an explicit <c>--no-spec</c>,
    /// the weight-free n-gram algorithm, a block drafter's (the head is per-token), and <c>--spec-type draft-head</c> without
    /// <c>--spec</c>.</summary>
    private static readonly (string Label, SpeculationOptions Options)[] NotDrafting =
    {
        ("none", SpeculationOptions.Disabled),
        ("--no-spec", new SpeculationOptions { ExplicitlyDisabled = true }),
        ("--spec --spec-type ngram", new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.NGram }),
        ("--spec --spec-type block", new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block }),
        ("--spec-type draft-head", new SpeculationOptions { SpeculatorName = SpeculatorRegistry.DraftHead }),
    };

    /// <summary>The speculations that draft with it: <c>--spec</c> (auto) and <c>--spec --spec-type draft-head</c>.</summary>
    private static readonly (string Label, SpeculationOptions Options)[] DraftingWithTheHead =
    {
        ("--spec", Drafting),
        ("--spec --spec-type draft-head", new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead }),
    };

    /// <summary>
    /// Decision D25: the checkpoint's NextN block loads only when the run drafts with it. With a speculation that does not, the
    /// <c>-mtp</c> fixture loads exactly as its trunk-only twin (the frozen fixture: the same trunk bytes, no block): the same
    /// weights by name and bytes (none of <c>blk.{trunk layers}</c>), the same K/V bytes a token in a slot, no draft head, and the
    /// trunk's 31 greedy outputs bit for bit. With one that does, the block is the draft layer: its weights besides the trunk's
    /// (every one under <c>blk.{trunk layers}</c>) and one more MLA layer's rows a token (the trunk's per MLA layer, K = V latent
    /// and indexer rows).
    /// </summary>
    [Theory]
    [InlineData("g5n-mtp", "managed")]
    [InlineData("g5n-mtp-f32", "managed")]
    [InlineData("g5n-mtp", "ggml")]
    [InlineData("g5n-mtp-f32", "ggml")]
    public void TheNextNBlockLoadsOnlyToDraftWith(string fixture, string executor) => NextNLoadsOnlyToDraftWith(fixture, BackendOf(executor));

    [MlxTheory]
    [InlineData("g5n-mtp")]
    [InlineData("g5n-mtp-f32")]
    public void TheNextNBlockLoadsOnlyToDraftWithOnMlx(string fixture) => NextNLoadsOnlyToDraftWith(fixture, BackendType.Mlx);

    private void NextNLoadsOnlyToDraftWith(string fixture, BackendType backend)
    {
        using var _ = Kv(backend);
        string label = $"{fixture} {MuseGlimmerGoldens.BackendName(backend)}";
        Footprint trunk;
        int layers, mla;
        using (Glm5NextRuntimeModel model = Create(fixture.Replace("g5n-mtp", "g5n"), backend, speculation: SpeculationOptions.Disabled))
        {
            Assert.Equal(DraftHeadKind.None, model.DraftHeadKind);
            trunk = Measure(model);
            layers = model.Config.NumLayers;
            mla = layers - model.KdaStateBytesForTests().Layers;
        }
        Assert.True(mla > 0 && trunk.KvPerToken > 0 && trunk.KvPerToken % mla == 0, $"{label}: {trunk.KvPerToken} B a token over {mla} MLA layers");
        string head = $"blk.{layers}.";
        Assert.DoesNotContain(trunk.Weights.Keys, n => n.StartsWith(head, StringComparison.Ordinal));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{label}: trunk-only twin: {trunk.Weights.Count} weights, {trunk.WeightBytes:N0} B; K/V {trunk.KvPerToken:N0} B a token ({mla} MLA layers)"));

        foreach ((string name, SpeculationOptions options) in NotDrafting)
        {
            using Glm5NextRuntimeModel model = Create(fixture, backend, speculation: options);
            Assert.Equal(DraftHeadKind.None, model.DraftHeadKind);
            Footprint got = Measure(model);
            Assert.Equal(trunk.Weights, got.Weights);
            Assert.Equal(trunk.KvPerToken, got.KvPerToken);
            for (int i = 0; i < trunk.Outputs.Count; i++)
                Assert.True(trunk.Outputs[i].AsSpan().SequenceEqual(got.Outputs[i]), $"{label} {name}: output {i} differs from the trunk-only model's");
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{label} {name}: no head; {got.Weights.Count} weights, {got.WeightBytes:N0} B; K/V {got.KvPerToken:N0} B a token; " +
                $"{got.Outputs.Count} outputs bit for bit the trunk's"));
        }

        foreach ((string name, SpeculationOptions options) in DraftingWithTheHead)
        {
            using Glm5NextRuntimeModel model = Create(fixture, backend, speculation: options);
            Assert.Equal(DraftHeadKind.PerToken, model.DraftHeadKind);
            Footprint got = Measure(model);
            foreach ((string weight, long bytes) in trunk.Weights)
                Assert.True(got.Weights.TryGetValue(weight, out long have) && have == bytes, $"{label} {name}: trunk weight {weight} changed");
            string[] added = got.Weights.Keys.Except(trunk.Weights.Keys).ToArray();
            Assert.NotEmpty(added);
            Assert.All(added, n => Assert.StartsWith(head, n));
            Assert.Contains(head + "nextn.eh_proj.weight", added);
            Assert.Equal(trunk.KvPerToken + trunk.KvPerToken / mla, got.KvPerToken);
            for (int i = 0; i < trunk.Outputs.Count; i++)
                Assert.True(trunk.Outputs[i].AsSpan().SequenceEqual(got.Outputs[i]), $"{label} {name}: output {i} differs from the trunk-only model's");
            long addedBytes = got.WeightBytes - trunk.WeightBytes;
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{label} {name}: per-token head; +{added.Length} weights, +{addedBytes:N0} B ({100.0 * addedBytes / trunk.WeightBytes:F1}%); " +
                $"K/V {got.KvPerToken:N0} B a token (+{got.KvPerToken - trunk.KvPerToken:N0}, " +
                $"{100.0 * (got.KvPerToken - trunk.KvPerToken) / trunk.KvPerToken:F1}%); outputs bit for bit the trunk's"));
        }
    }

    /// <summary>The loader's resolved speculation (<c>ModelCreateContext.Speculation</c>, what the hosts and the library API hand
    /// it) decides the load through the descriptor's factory: drafting with the head loads it, n-gram does not.</summary>
    [Fact]
    public void TheCreateContextsSpeculationDecidesTheLoad()
    {
        using var _ = Kv(BackendType.Cpu);
        string path = Fixture("g5n-mtp-f32");
        foreach ((SpeculationOptions options, DraftHeadKind want) in new[]
                 {
                     (Drafting, DraftHeadKind.PerToken),
                     (new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.NGram }, DraftHeadKind.None),
                     (SpeculationOptions.Disabled, DraftHeadKind.None),
                 })
        {
            var context = new TensorSharp.Models.Architecture.ModelCreateContext(path, BackendType.Cpu, probe: null) { Speculation = options };
            using var model = Assert.IsType<Glm5NextRuntimeModel>(GlmDsaArchitecture.CreateRuntimeModel(context));
            Assert.Equal(want, model.DraftHeadKind);
        }
    }

    private sealed record Footprint(SortedDictionary<string, long> Weights, long KvPerToken, List<float[]> Outputs)
    {
        public long WeightBytes => Weights.Values.Sum();
    }

    /// <summary>The load's weights, its K/V bytes a token in the slot, and the trunk's 31 greedy outputs on a 48-token prompt.</summary>
    private static Footprint Measure(Glm5NextRuntimeModel model)
    {
        int[] prompt = Glm5NextGoldens.Tokens(48, 0x1B873593u);
        float[] last = (float[])model.ForwardRefill(prompt).Clone();
        var outputs = new List<float[]> { last };
        for (int i = 0; i < 30; i++)
        {
            last = (float[])model.Forward(new[] { Glm5NextGoldens.ArgMax(last) }).Clone();
            outputs.Add(last);
        }
        return new Footprint(model.LoadedWeightBytesForTests(), model.KvCacheFootprint().BytesPerToken, outputs);
    }

    // ---------------------------------------------------------------- lossless through the speculative decoder

    /// <summary>Greedy speculation with weight-free drafts (the plain stream's continuation, rounds drafting 0, 1, 2 and 3 right
    /// tokens before wrong ones) emits the plain greedy tokens, with verify windows that straddle the dense budget and roll back
    /// part of themselves there, on prompts crossing the budget while decoding and past it from the prompt.</summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    [InlineData("g5n-f32", "ggml")]
    public void NGramSpeculationMatchesPlainGreedy(string fixture, string executor) => DraftedMatchesPlain(fixture, BackendOf(executor), headDrafts: false);

    [MlxTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void NGramSpeculationMatchesPlainGreedyOnMlx(string fixture) => DraftedMatchesPlain(fixture, BackendType.Mlx, headDrafts: false);

    /// <summary>Greedy speculation through the NextN head (every step drafting its whole window: gate 0) emits the plain greedy
    /// tokens. The synthetic head rarely agrees with the trunk, so nearly every window rolls back to its anchor: windows at every
    /// position, across the budget too.</summary>
    [Theory]
    [InlineData("g5n-mtp", "managed")]
    [InlineData("g5n-mtp-f32", "managed")]
    [InlineData("g5n-mtp", "ggml")]
    [InlineData("g5n-mtp-f32", "ggml")]
    public void NextNSpeculationMatchesPlainGreedy(string fixture, string executor) => DraftedMatchesPlain(fixture, BackendOf(executor), headDrafts: true);

    [MlxTheory]
    [InlineData("g5n-mtp")]
    [InlineData("g5n-mtp-f32")]
    public void NextNSpeculationMatchesPlainGreedyOnMlx(string fixture) => DraftedMatchesPlain(fixture, BackendType.Mlx, headDrafts: true);

    private void DraftedMatchesPlain(string fixture, BackendType backend, bool headDrafts)
    {
        using var _ = Kv(backend);
        foreach (int[] prompt in DecoderPrompts)
        {
            List<int> plain;
            using (Glm5NextRuntimeModel reference = Create(fixture, backend))
                plain = PlainGreedy(reference, prompt, DecoderNew);

            using Glm5NextRuntimeModel model = Create(fixture, backend);
            ISpeculator speculator = headDrafts
                ? new DraftHeadSpeculator(model, model.Config.VocabSize, model.SpecFeatureSize, 3) { MinDraftProb = 0 }
                : new ScriptedDrafts(prompt.Concat(plain).ToArray(), model.Config.VocabSize);
            var decoder = new SpeculativeDecoder(model, speculator) { AdaptiveSpeculation = false };
            List<int> drafted = decoder.GenerateGreedy(prompt, DecoderNew);
            string label = $"{fixture} {backend} {(headDrafts ? "nextn" : "n-gram")} prompt {prompt.Length}";
            output.WriteLine($"{label}: drafted {decoder.TokensDrafted}, accepted {decoder.TokensAccepted}, verify steps {decoder.VerifySteps}, " +
                $"rollbacks {decoder.RollbackSteps}, plain steps {decoder.PlainSteps}");
            // Exact on the Mac lanes. On the GGML GPU lanes a verify window's rows take other products than a decode step's one
            // row (ggml-cuda picks its kernels by the rows a product has), so the stream may part at a near tie, as the engine's
            // streams below may (EngineNearTie). On the RTX PRO 4000 Blackwell the windows' rows sat 3.5e-3 to 8.5e-3 (relative
            // L2) from the decode rows of the same positions on g5n and 2.0e-4 to 3.0e-4 on g5n-f32, and prompt 100's streams
            // parted at token 5, where plain decoding's top two (61, 237) were 1.1e-3 of the top logit apart; the F32 twin's plain
            // and drafted streams both take 237 there.
            SpeculativeRuntimeChecks.AssertPartsOnlyAtANearTie(() => Create(fixture, backend), prompt, plain, drafted, DecoderNew,
                EngineNearTie(fixture, backend), label, output.WriteLine);
            Assert.True(decoder.VerifySteps > 0 && decoder.TokensDrafted > decoder.TokensAccepted, $"{label}: no window rolled back");
            if (speculator is ScriptedDrafts scripted)
            {
                Assert.True(decoder.TokensAccepted > 0, $"{label}: no draft was accepted");
                var straddling = scripted.Windows.Where(w => w.Position + 1 <= Budget && w.Position + w.Drafted + 1 > Budget).ToList();
                if (prompt.Length < Budget)
                {
                    output.WriteLine($"  windows straddling the budget: {string.Join(", ", straddling.Select(w => $"{w.Position}+{w.Drafted} (right {w.Right})"))}");
                    Assert.Contains(straddling, w => w.Right < w.Drafted);
                }
            }
            else if (prompt.Length < Budget)
            {
                // Rolled back to its anchor nearly every step: every position verified, the straddling ones included.
                Assert.True(decoder.VerifySteps >= Budget - prompt.Length, $"{label}: {decoder.VerifySteps} windows");
            }
            if (model.KdaStateBytesForTests() is { Verify: > 0 } bytes)
                output.WriteLine($"  KDA layers {bytes.Layers}: live states {bytes.Live:N0} B, verify buffers {bytes.Verify:N0} B");
        }
    }

    private static List<int> PlainGreedy(ModelBase model, int[] prompt, int maxNew)
    {
        var tokens = new List<int>();
        float[] logits = model.ForwardRefill(prompt);
        for (int i = 0; i < maxNew; i++)
        {
            tokens.Add(Glm5NextGoldens.ArgMax(logits));
            logits = model.Forward(new[] { tokens[^1] });
        }
        return tokens;
    }

    /// <summary>Drafts the plain stream's continuation: round r drafts r mod 4 right tokens, then wrong ones (the right token + 1);
    /// records each window (its anchor's position, its drafts, the right ones).</summary>
    private sealed class ScriptedDrafts(int[] stream, int vocab) : ISpeculator
    {
        private int _calls;
        public readonly List<(int Position, int Drafted, int Right)> Windows = new();

        public string Name => "glm5next-scripted";
        public int MaxDraftTokens => 3;
        public float MinDraftProb { get; set; }
        public float DefaultMinDraftProb => 0f;
        public bool NeedsHiddenState => false;
        public bool HandlesOwnPrefill => false;

        public int Propose(in DraftContext ctx, List<int> draftOut)
        {
            int p = ctx.Position;
            if (p + 1 >= stream.Length || stream[p] != ctx.LastToken) return 0;
            int count = Math.Min(Math.Min(ctx.MaxTokens, MaxDraftTokens), stream.Length - p - 1);
            int right = Math.Min(_calls++ % 4, count);
            for (int i = 0; i < count; i++) draftOut.Add(i < right ? stream[p + 1 + i] : (stream[p + 1 + i] + 1) % vocab);
            Windows.Add((p, count, right));
            return count;
        }

        public void Commit(int[] tokens, float[] hRows, int startPos) { }
        public void Reset() { }
        public void Dispose() { }
    }

    // ---------------------------------------------------------------- lossless through the engine: one request and four at once

    /// <summary>Speculation through the engine's unified step, one request and four at once (each window verified in one forward
    /// over the requests' slots, a batched commit of each KDA layer's kept rows), gives the plain streams: n-gram drafts on the frozen
    /// fixtures, the NextN head on the -mtp ones.</summary>
    [Theory]
    [InlineData("g5n", "managed", SpeculatorRegistry.NGram)]
    [InlineData("g5n-f32", "managed", SpeculatorRegistry.NGram)]
    [InlineData("g5n-mtp", "managed", SpeculatorRegistry.DraftHead)]
    [InlineData("g5n-mtp-f32", "managed", SpeculatorRegistry.DraftHead)]
    [InlineData("g5n", "ggml", SpeculatorRegistry.NGram)]
    [InlineData("g5n-f32", "ggml", SpeculatorRegistry.NGram)]
    [InlineData("g5n-mtp", "ggml", SpeculatorRegistry.DraftHead)]
    [InlineData("g5n-mtp-f32", "ggml", SpeculatorRegistry.DraftHead)]
    public Task EngineSpeculationMatchesPlain(string fixture, string executor, string speculator)
        => EngineMatches(fixture, BackendOf(executor), speculator);

    [MlxTheory]
    [InlineData("g5n", SpeculatorRegistry.NGram)]
    [InlineData("g5n-f32", SpeculatorRegistry.NGram)]
    [InlineData("g5n-mtp", SpeculatorRegistry.DraftHead)]
    [InlineData("g5n-mtp-f32", SpeculatorRegistry.DraftHead)]
    public Task EngineSpeculationMatchesPlainOnMlx(string fixture, string speculator) => EngineMatches(fixture, BackendType.Mlx, speculator);

    private async Task EngineMatches(string fixture, BackendType backend, string speculator)
    {
        using var _ = Kv(backend);
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = speculator, MaxDraftTokens = 3, MinDraftProb = 0 };
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() => Create(fixture, backend), options,
            $"glm5next {fixture} {backend} {speculator}", EngineNew, EnginePrompts, EngineNearTie(fixture, backend), output.WriteLine);
    }

    /// <summary>0 on the Mac lanes: every stream is plain decoding's, token for token (measured on the managed CPU, ggml_cpu,
    /// ggml_metal and MLX). On the GGML GPU lanes a verify window's rows, plain decoding's batched rows and a prompt's rows each
    /// take other products (ggml-cuda picks its matrix kernel by the rows a product has), so a stream may part only at a
    /// near-tie: the lane's batched-rows bound (<see cref="Glm5NextRuntimeServingTests.BatchedBound"/>) of the largest logit.
    /// Measured on the A40 VM (S3): batched rows against each request alone up to 4.0e-2 relative L2 on the Q8_0 fixture and
    /// 1.4e-3 on the F32 one (bounds 5.1e-2 and 5.5e-3), and one C = 4 NextN stream on the Q8_0 fixture parting where the two
    /// tokens' logits are 3.1e-3 of the largest apart. On ggml_vulkan since ggml 1.3 the same (a window's quantized products
    /// read q8_1 activations, a decode step's one row F32 ones; BatchedBound's ggml_vulkan item): on the A40 the n-gram and
    /// NextN streams of prompt 54 part at token 20, where the two tokens' logits are 3.6e-2 of the largest apart (5.1e-2 the
    /// bound). Elsewhere twice the widest Mac batched-rows distance (S4: 9.5e-4 F32 on MLX).</summary>
    private static double EngineNearTie(string fixture, BackendType backend)
        => backend is BackendType.Cpu or BackendType.GgmlCpu or BackendType.GgmlMetal or BackendType.Mlx ? 0
            // The -mtp fixtures are the frozen fixtures' trunk plus the NextN block: the trunk's frozen spreads are theirs.
            : backend is BackendType.GgmlCuda or BackendType.GgmlVulkan
                ? Glm5NextRuntimeServingTests.BatchedBound(fixture.Replace("-mtp", "", StringComparison.Ordinal), backend)
            : 2 * 9.5e-4;

    /// <summary>Several requests drafting through the NextN head at once chain their heads in one pass a step (the executors that
    /// read a draft's top ids on the device run it: ggml_cuda, ggml_vulkan, the CUDA executor, on the VM; here the managed CPU
    /// through its test seam): their streams are plain decoding's and each request's drafts are those it drafts alone.</summary>
    [Fact]
    public async Task BatchedNextNChainsDraftAsEachRequest()
    {
        using var _ = Kv(BackendType.Cpu);
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0 };
        await SpeculativeRuntimeChecks.AssertBatchedDraftChainsDraftAsEachRequest(() =>
        {
            Glm5NextRuntimeModel model = Create("g5n-mtp-f32", BackendType.Cpu);
            model.DraftChainForTests = true;
            return model;
        }, options, "glm5next g5n-mtp-f32 managed");
    }

    // ---------------------------------------------------------------- the NextN layer's state in slots and checkpoints

    /// <summary>The NextN layer's K = V rows and indexer rows ride every checkpoint as the trunk's do (a slot's entries, its extra
    /// caches): with the block loaded, a checkpoint cloned, copied on the device and written to a file another instance reads
    /// continues exactly as a fresh prefill, inside the budget and across it.</summary>
    [Theory]
    [InlineData("g5n-mtp", "managed", 23)]
    [InlineData("g5n-mtp", "managed", 65)]
    [InlineData("g5n-mtp", "ggml", 65)]
    [InlineData("g5n-mtp", "ggml", 300)]
    public void CheckpointsWithTheNextNLayerContinueExactly(string fixture, string executor, int prefix)
    {
        BackendType backend = BackendOf(executor);
        using var _ = Kv(backend);
        CheckpointChecks.AssertCheckpointsContinueExactly(() => Create(fixture, backend), 0, $"{fixture} {backend} prefix {prefix}",
            deviceCopies: backend != BackendType.Cpu, prefix: Glm5NextGoldens.Tokens(prefix, 0xBB67AE85u + (uint)prefix));
    }

    /// <summary>
    /// Through the engine with the prefix cache and the NextN head drafting: a prompt sent again resumes at its end from the
    /// checkpoint its first run left (the trunk's and the head's rows in it) and both replies are a plain cold run's; so does a
    /// second conversation sharing a 64-token prefix (the head restarts above the reused rows, as after any gap). Prompts of 60
    /// (decode crossing the budget) and 300 tokens. On the GGML GPU lanes a reply may part from the cold run only at a near tie
    /// (<see cref="EngineNearTie"/>: a verify window's rows round otherwise than a decode step's one row there).
    /// </summary>
    [Theory]
    [InlineData("g5n-mtp", "managed")]
    [InlineData("g5n-mtp", "ggml")]
    public async Task SpeculatingRequestsReuseCheckpoints(string fixture, string executor)
    {
        BackendType backend = BackendOf(executor);
        using var _ = Kv(backend);
        const int maxNew = 16;
        var cfg = new SchedulerConfig
        {
            BlockSize = 16, NumBlocks = 1024, MaxNumRunningSequences = 2, MaxNumBatchedTokens = 512, SoloPrefillChunkSize = 512,
            EnablePrefixCaching = true, StopRepetition = false,
            Speculation = new SpeculationOptions
            {
                Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0, GovernorDisabledForTests = true,
            },
        };
        using Glm5NextRuntimeModel model = Create(fixture, backend);
        using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
        int Plain(int t) => t == Eos ? t + 1 : t;
        foreach (int length in new[] { 60, 300 })
        {
            List<int> prompt = Glm5NextGoldens.Tokens(length, 0x6A09E667u + (uint)length).Select(Plain).ToList();
            var first = new SequenceState($"first{length}", prompt, maxNew, 16, SamplingConfig.Greedy, cacheScope: $"resend{length}");
            InferenceCompletion firstDone = await Run(engine, first);
            var again = new SequenceState($"again{length}", prompt, maxNew, 16, SamplingConfig.Greedy, cacheScope: $"resend{length}");
            InferenceCompletion againDone = await Run(engine, again);
            List<int> cold;
            using (Glm5NextRuntimeModel reference = Create(fixture, backend))
                cold = PlainGreedy(reference, prompt.ToArray(), maxNew);
            output.WriteLine($"{fixture} {backend}: {length}-token prompt sent again reused {againDone.PrefixCacheReusedTokens}; drafted " +
                $"{first.SpecStats?.TokensDrafted}/{again.SpecStats?.TokensDrafted}, verify steps {first.SpecStats?.VerifySteps}/{again.SpecStats?.VerifySteps}");
            Assert.Equal(prompt.Count, againDone.PrefixCacheReusedTokens);
            Assert.True(first.SpecStats?.VerifySteps > 0, "the first request must speculate");
            AssertColdStream(prompt, cold, first.OutputTokens.ToList(), $"{length}-token prompt, first");
            AssertColdStream(prompt, cold, again.OutputTokens.ToList(), $"{length}-token prompt, sent again");
        }
        const int shared = 64;
        List<int> system = Glm5NextGoldens.Tokens(shared, 0xBB67AE85u).Select(Plain).ToList();
        foreach (var (scope, tail) in new[] { ("chatA", 56), ("chatB", 40) })
        {
            List<int> prompt = system.Concat(Glm5NextGoldens.Tokens(tail, 0x3C6EF372u + (uint)tail).Select(Plain)).ToList();
            var request = new SequenceState($"{scope}-1", prompt, maxNew, 16, SamplingConfig.Greedy, sharedPrefixTokens: shared, cacheScope: scope);
            InferenceCompletion done = await Run(engine, request);
            List<int> cold;
            using (Glm5NextRuntimeModel reference = Create(fixture, backend))
                cold = PlainGreedy(reference, prompt.ToArray(), maxNew);
            output.WriteLine($"{fixture} {backend}: conversation {scope} reused {done.PrefixCacheReusedTokens}, drafted {request.SpecStats?.TokensDrafted}");
            Assert.Equal(scope == "chatA" ? 0 : shared, done.PrefixCacheReusedTokens);
            AssertColdStream(prompt, cold, request.OutputTokens.ToList(), $"conversation {scope}");
        }

        void AssertColdStream(List<int> prompt, List<int> cold, List<int> got, string what)
            => SpeculativeRuntimeChecks.AssertPartsOnlyAtANearTie(() => Create(fixture, backend), prompt.ToArray(), cold, got, maxNew,
                EngineNearTie(fixture, backend), $"{fixture} {backend} {what}", output.WriteLine);

        static async Task<InferenceCompletion> Run(InferenceEngine engine, SequenceState request)
        {
            InferenceCompletion done = await engine.SubmitRequest(request).Completion.WaitAsync(TimeSpan.FromMinutes(5));
            await engine.WhenStepSettledAsync();
            return done;
        }
    }

    // ---------------------------------------------------------------- the KDA commit (D3)

    /// <summary>
    /// The KDA commit from saved inputs (the family's) and from snapshots (Raon's form) answer alike: the frozen speculative
    /// rollback script (S0's: a 100-token prompt, six verify windows accepting 0, 1, 2, 3, 0, 1 drafts, restores, re-forwards, then
    /// four decode steps) gives the same outputs bit for bit, and the n-gram decoder the same tokens. A saved-input verify
    /// allocates no snapshot buffer.
    /// </summary>
    [Theory]
    [InlineData("g5n", "managed")]
    [InlineData("g5n-f32", "managed")]
    [InlineData("g5n", "ggml")]
    [InlineData("g5n-f32", "ggml")]
    public void SavedInputCommitMatchesSnapshots(string fixture, string executor) => CommitFormsMatch(fixture, BackendOf(executor));

    [MlxTheory]
    [InlineData("g5n")]
    [InlineData("g5n-f32")]
    public void SavedInputCommitMatchesSnapshotsOnMlx(string fixture) => CommitFormsMatch(fixture, BackendType.Mlx);

    private void CommitFormsMatch(string fixture, BackendType backend)
    {
        using var _ = Kv(backend);
        Glm5NextGoldens.Result saved, snapshots;
        (long Live, long Verify, int Layers) savedBytes, snapshotBytes;
        using (Glm5NextRuntimeModel model = Create(fixture, backend))
        {
            saved = Glm5NextGoldens.SpecRollbackScript(model);
            savedBytes = model.KdaStateBytesForTests();
        }
        using (Glm5NextRuntimeModel model = Create(fixture, backend, snapshots: true))
        {
            snapshots = Glm5NextGoldens.SpecRollbackScript(model);
            snapshotBytes = model.KdaStateBytesForTests();
        }
        Assert.Equal(snapshots.Tokens, saved.Tokens);
        Assert.Equal(snapshots.Outputs.Count, saved.Outputs.Count);
        for (int i = 0; i < saved.Outputs.Count; i++)
        {
            if (snapshots.Outputs[i].AsSpan().SequenceEqual(saved.Outputs[i])) continue;
            // Where they part: how far (relative L2 and the largest difference) and how many values differ.
            float[] a = saved.Outputs[i], b = snapshots.Outputs[i];
            int differing = 0;
            double largest = 0;
            for (int k = 0; k < a.Length; k++)
                if (a[k] != b[k]) { differing++; largest = Math.Max(largest, Math.Abs((double)a[k] - b[k])); }
            Assert.Fail($"{fixture} {backend}: output {i} differs between the commit forms: {differing} of {a.Length} values, " +
                $"relL2 {MuseGlimmerGoldens.Distance(a, b).RelL2:E2}, largest difference {largest:E2}");
        }
        output.WriteLine($"{fixture} {backend}: spec-rollback {saved.Outputs.Count} outputs bit for bit; rounds accepted " +
            $"{string.Join(",", Enumerable.Range(0, Glm5NextGoldens.SpecRounds).Select(r => saved.Tokens[r * (Glm5NextGoldens.SpecDrafts + 2) + Glm5NextGoldens.SpecDrafts + 1]))}; " +
            $"verify buffers: saved inputs {savedBytes.Verify:N0} B, snapshots {snapshotBytes.Verify:N0} B over {savedBytes.Layers} KDA layers");
        Assert.True(savedBytes.Verify > 0 && savedBytes.Verify < snapshotBytes.Verify, "the saved-input form must keep less than the snapshots");
    }

    /// <summary>
    /// Decision D3's memory gate, measured: a speculating slot's KDA verify state at the family's default window (an anchor and
    /// three drafts: a capacity of four rows) in both forms, per KDA layer on the fixture (where the runtime allocates it), checked
    /// against the closed forms, then the closed forms at GLM-5.3 Flash's geometry (34 KDA layers of 64 heads of 128, conv 4; 11
    /// MLA layers of 512 + 2 x 128 F16 values a cell, and the NextN block's one more) for C = 4 speculating slots against the
    /// legacy's (each slot's live states and K/V, and one snapshot arena of a slot's KDA states that every slot shares,
    /// ggml_ops_glm_dsa.cpp kda_snapshot): the gate is speculating slots within the legacy's + 5% at C = 4.
    /// </summary>
    [Fact]
    public void KdaVerifyStateMeetsTheMemoryGate()
    {
        using var _ = Kv(BackendType.Cpu);
        var measured = new Dictionary<bool, (long Live, long Verify, int Layers, long KvPerToken)>();
        foreach (bool snapshots in new[] { false, true })
        {
            using Glm5NextRuntimeModel model = Create("g5n-f32", BackendType.Cpu, snapshots);
            int[] prompt = Repeating(40, 6, 40);
            List<int> plain;
            using (Glm5NextRuntimeModel reference = Create("g5n-f32", BackendType.Cpu))
                plain = PlainGreedy(reference, prompt, 12);
            var decoder = new SpeculativeDecoder(model, new ScriptedDrafts(prompt.Concat(plain).ToArray(), model.Config.VocabSize))
                { AdaptiveSpeculation = false };
            Assert.Equal(plain, decoder.GenerateGreedy(prompt, 12));
            var (mLive, mVerify, mLayers) = model.KdaStateBytesForTests();
            measured[snapshots] = (mLive, mVerify, mLayers, model.KvCacheFootprint().BytesPerToken);
        }

        // The fixture: 2 KDA layers of 2 heads of 128, conv 4 (3 rows kept): the closed forms per layer at a 4-row capacity.
        const int cap = 4;
        static long LivePerLayer(long heads, long d, long conv) => 4 * (3 * heads * d * (conv - 1) + heads * d + heads * d * d);
        static long SavedPerLayer(long heads, long d, long conv) => 4 * (cap * (4 * heads * d + heads) + 3 * heads * d * (conv - 1 + cap));
        static long SnapshotsPerLayer(long heads, long d, long conv) => 4 * (cap * (heads * d + heads * d * d) + 3 * heads * d * (conv - 1 + cap));
        Assert.Equal(2, measured[false].Layers);
        Assert.Equal(2 * LivePerLayer(2, 128, 4), measured[false].Live);
        Assert.Equal(2 * SavedPerLayer(2, 128, 4), measured[false].Verify);
        Assert.Equal(2 * SnapshotsPerLayer(2, 128, 4), measured[true].Verify);
        output.WriteLine($"fixture (2 KDA layers of 2 x 128): live {measured[false].Live:N0} B; verify state saved inputs {measured[false].Verify:N0} B, " +
            $"snapshots {measured[true].Verify:N0} B; K/V {measured[false].KvPerToken:N0} B a token (2 MLA layers, F32 rows)");

        // GLM-5.3 Flash (UD-Q3_K_XL's metadata): KDA 34 x 64 heads of 128, conv 4; MLA 11 layers, latent 512, indexer [key | gate] 2 x 128.
        const long kdaLayers = 34, heads = 64, d = 128, conv = 4;
        long legacyLive = kdaLayers * 4 * (3 * heads * d * (conv - 1) + heads * d * d);   // the legacy keeps no output row in front
        long live = kdaLayers * LivePerLayer(heads, d, conv);
        long saved = kdaLayers * SavedPerLayer(heads, d, conv), snapshot = kdaLayers * SnapshotsPerLayer(heads, d, conv);
        const long kvPerToken = 11 * (512 + 256) * 2, nextnPerToken = (512 + 256) * 2;
        output.WriteLine($"GLM-5.3 Flash a slot: KDA live {live / 1048576.0:F1} MiB (legacy {legacyLive / 1048576.0:F1}); verify state: saved inputs " +
            $"{saved / 1048576.0:F1} MiB, snapshots {snapshot / 1048576.0:F1} MiB; legacy arena {legacyLive / 1048576.0:F1} MiB shared by every slot");
        output.WriteLine("context | legacy C=4 | runtime saved inputs | ratio | + NextN K/V | ratio | snapshots | ratio");
        foreach (long context in new long[] { 512, 4096, 16384, 32768 })
        {
            double legacy = 4 * (kvPerToken * context + legacyLive) + legacyLive;
            double runtime = 4 * (kvPerToken * context + live + saved);
            double withHead = runtime + 4 * nextnPerToken * context;
            double snapshots = 4 * (kvPerToken * context + live + snapshot);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{context,7} | {legacy / 1048576:F0} MiB | {runtime / 1048576:F0} MiB | {runtime / legacy:F3} | {withHead / 1048576:F0} MiB | " +
                $"{withHead / legacy:F3} | {snapshots / 1048576:F0} MiB | {snapshots / legacy:F3}"));
            Assert.True(runtime <= 1.05 * legacy, $"at {context} tokens the saved-input form's speculating slots take {runtime / legacy:F3} x the legacy's");
            Assert.True(snapshots > 1.05 * legacy, "the snapshot form was expected to fail the gate (D3's premise)");
        }
    }

    // ---------------------------------------------------------------- the NextN draft step against its reference

    /// <summary>
    /// The NextN head's draft steps against an independent float64 reference of the model's definition
    /// (eng/validation/glm5next-nextn-oracle.py over the g5n-mtp-f32 fixture, Fixtures/Glm5Next/NextNOracle/nextn-oracle.json):
    /// the head's history of P rows caught up (tokens and conditioning rows both sides make the same way), the first draft step at
    /// P and a second chained from its own normed row, at P = 40 (both dense), 66 (the chained step the first to select) and 103
    /// (both select over the head's own rows; the reference prints each selection's top-k boundary gap, 5.5e-2 at the least). The
    /// fixture is regenerated and held to the SHA-256 the reference read. Bounds (relative L2 and largest difference over the
    /// largest reference value, logits and the chained row): on the CPU lanes 1e-5 (F32 rounding of sums of at most 2,048 products;
    /// measured 2.7e-7 and 3.6e-7), elsewhere the lane's F32 bound against its frozen legacy (S2: ggml_metal 9.2e-4, whose products
    /// over more than 16 rows round their operands to F16; MLX allowance M, 1.97e-3: TF32 products), the head being one more layer
    /// of the trunk's ops in the same arithmetic; and the draft token the reference's wherever its top-two margin is above that bound
    /// times the largest logit. Every K/V and indexer row is F32 here (the reference keeps exact rows).
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void NextNDraftStepMatchesTheReference(string executor) => HeadMatchesReference(BackendOf(executor));

    [MlxFact]
    public void NextNDraftStepMatchesTheReferenceOnMlx() => HeadMatchesReference(BackendType.Mlx);

    internal const string OracleResource = "InferenceWeb.Tests.Fixtures.Glm5Next.NextNOracle.nextn-oracle.json";

    /// <summary>The directory <see cref="WriteTheNextNReferenceFixture"/> writes the reference's fixture into (unset: skipped).</summary>
    internal const string OracleFixtureDirEnv = "TS_TEST_GLM5NEXT_NEXTN_FIXTURE_DIR";

    /// <summary>
    /// Writes the g5n-mtp-f32 fixture where the reference script reads it. Regenerate the reference with:
    /// <code>
    /// TS_TEST_GLM5NEXT_NEXTN_FIXTURE_DIR=$dir dotnet test InferenceWeb.Tests -c Release --filter FullyQualifiedName~WriteTheNextNReferenceFixture
    /// python3 eng/validation/glm5next-nextn-oracle.py $dir/g5n-mtp-f32.gguf InferenceWeb.Tests/Fixtures/Glm5Next/NextNOracle/nextn-oracle.json
    /// </code>
    /// </summary>
    [ModelFact(OracleFixtureDirEnv)]
    public void WriteTheNextNReferenceFixture()
    {
        string dir = Environment.GetEnvironmentVariable(OracleFixtureDirEnv);
        string path = WriteFixture("g5n-mtp-f32", dir);
        output.WriteLine($"{path}: sha256 {Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant()}");
    }

    private void HeadMatchesReference(BackendType backend)
    {
        using JsonDocument oracle = ReadOracle();
        JsonElement root = oracle.RootElement;
        string path = Fixture("g5n-mtp-f32");
        string sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();
        Assert.Equal(root.GetProperty("fixtureSha256").GetString(), sha);
        uint tokenSeed = root.GetProperty("tokenSeed").GetUInt32(), rowSeed = root.GetProperty("rowSeed").GetUInt32();
        double bound = backend switch
        {
            // F32 products over at most 2,048 terms against float64: a few 1e-7 (measured 2.7e-7 / 3.6e-7), 30x below this.
            BackendType.Cpu or BackendType.GgmlCpu => 1e-5,
            BackendType.GgmlMetal => 9.2e-4,
            BackendType.Mlx => Glm5NextRuntimeGoldensTests.MlxF32Bound(),
            _ => 9.2e-4,
        };
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using Glm5NextRuntimeModel model = Create("g5n-mtp-f32", backend);
        int hidden = model.Config.HiddenSize, vocab = model.Config.VocabSize;
        double worst = 0;
        foreach (JsonElement c in root.GetProperty("cases").EnumerateArray())
        {
            int p = c.GetProperty("history").GetInt32();
            int[] tokens = Glm5NextGoldens.Tokens(p + 2, tokenSeed);
            Assert.Equal(c.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()), tokens);
            float[] rows = ConditioningRows(p + 1, hidden, rowSeed);
            model.ResetKVCache();
            model.DraftCatchUp(tokens[..p], rows[..(p * hidden)], 0);
            float[] h = rows[(p * hidden)..];
            int position = p;
            foreach (JsonElement step in c.GetProperty("steps").EnumerateArray())
            {
                Assert.Equal(position, step.GetProperty("position").GetInt32());
                var logits = new float[vocab];
                var next = new float[hidden];
                model.DraftStep(tokens[position], h, position, logits, next);
                double[] wantLogits = Doubles(step.GetProperty("logits")), wantHidden = Doubles(step.GetProperty("hidden"));
                (double lr, double lm) = Distance(wantLogits, logits);
                (double hr, double hm) = Distance(wantHidden, next);
                int want = ArgMax(wantLogits), got = Glm5NextGoldens.ArgMax(logits);
                double[] sorted = wantLogits.OrderByDescending(v => v).ToArray();
                double margin = sorted[0] - sorted[1], largest = wantLogits.Max(Math.Abs);
                string selection = step.GetProperty("selects").GetBoolean()
                    ? $"selects {step.GetProperty("picked").GetArrayLength()} pools (top-k boundary gap {Gap(step)})" : "dense";
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"{backend} P={p} step at {position} ({selection}): logits rel L2 {lr:E2}, rel max {lm:E2}; chained row {hr:E2} / {hm:E2}; " +
                    $"draft {got} (reference {want}, margin {margin / largest:E2} of the largest)"));
                worst = Math.Max(worst, Math.Max(Math.Max(lr, lm), Math.Max(hr, hm)));
                Assert.True(lr <= bound && lm <= bound && hr <= bound && hm <= bound,
                    $"{backend} step at {position}: {lr:E2}/{lm:E2}, row {hr:E2}/{hm:E2} past {bound:E2}");
                if (margin > bound * largest) Assert.Equal(want, got);
                h = next;
                position++;
            }
        }
        output.WriteLine($"{backend}: worst {worst:E2} (bound {bound:E2})");

        static string Gap(JsonElement step)
            => step.TryGetProperty("boundaryGap", out JsonElement g) && g.ValueKind == JsonValueKind.Number
                ? (g.GetDouble() / Math.Max(step.GetProperty("boundaryScale").GetDouble(), 1e-30)).ToString("E2", CultureInfo.InvariantCulture) + " of the largest score"
                : "none: every complete pool kept";
    }

    internal static JsonDocument ReadOracle()
    {
        using Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(OracleResource)
            ?? throw new InvalidOperationException($"missing embedded {OracleResource} (eng/validation/glm5next-nextn-oracle.py writes it)");
        return JsonDocument.Parse(stream);
    }

    /// <summary>The conditioning rows both sides make: the fixture builder's xorshift (seeded, a normalish value: the sum of four
    /// uniforms, centred), row-major.</summary>
    internal static float[] ConditioningRows(int count, int width, uint seed)
    {
        uint state = seed == 0 ? 0x9E3779B9u : seed;
        var rows = new float[count * width];
        for (int i = 0; i < rows.Length; i++)
        {
            double acc = 0;
            for (int k = 0; k < 4; k++)
            {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                acc += state / 4294967296.0;
            }
            rows[i] = (float)(acc - 2.0);
        }
        return rows;
    }

    private static double[] Doubles(JsonElement base64)
    {
        byte[] bytes = Convert.FromBase64String(base64.GetString());
        var values = new double[bytes.Length / sizeof(double)];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }

    private static (double RelL2, double RelMax) Distance(double[] want, float[] got)
    {
        double num = 0, den = 0, max = 0, scale = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double diff = got[i] - want[i];
            num += diff * diff;
            den += want[i] * want[i];
            max = Math.Max(max, Math.Abs(diff));
            scale = Math.Max(scale, Math.Abs(want[i]));
        }
        return (Math.Sqrt(num / Math.Max(den, 1e-300)), max / Math.Max(scale, 1e-300));
    }

    private static int ArgMax(double[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++) if (values[i] > values[best]) best = i;
        return best;
    }
}
