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
/// The legacy GLM-5.3-Flash (<c>glm5next</c>) model's outputs on synthetic fixtures, frozen per lane in stage S0 of the
/// unified-runtime migration (docs/design/glm53flash-unified.md section 5), before any stage changes shared code: one file per
/// lane (backend, runtime identifier and device) under Fixtures/Glm5Next/LegacyGoldens. A case is a fixture and a script over
/// one cache (a prompt and decode steps in the dense regime, a prompt past the pooled sparse selection's budget in one call and
/// in uneven and micro-batch-aligned calls, greedy decoding, and a speculative verify / rollback script); its outputs are the
/// logits every call returned, each kept whole (base64 of the float bits) with its SHA-256, plus the tokens a greedy or
/// speculative case chose. The fixtures are written in process (<see cref="GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture"/>)
/// and held to the SHA-256 the outputs were frozen from, so a missing or changed fixture fails instead of skipping.
///
/// <para>The legacy was the GlmDsaModel class: the managed per-op path on <c>--backend cpu</c>, the native whole-model executor
/// (<c>ggml_ops_glm_dsa.cpp</c>'s GLM-5.3 Flash graph) on the GGML backends and the direct-CUDA engine on <c>--backend cuda</c>; its
/// GLM-5.3 Flash code was deleted at stage S11, so the files are the record. Lanes are never held to each other: each backend
/// rounds its own way, and the legacy's managed path was a different algorithm past the sparse budget (section 5.1 of the
/// design).</para>
/// </summary>
internal static class Glm5NextGoldens
{
    internal const string ResourcePrefix = "InferenceWeb.Tests.Fixtures.Glm5Next.LegacyGoldens.";

    // ---------------------------------------------------------------- fixtures

    /// <summary>The fixtures: GLM-5.3-Flash's production widths (<see cref="GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture"/>:
    /// KDA heads of 128, a 512-wide NoPE MLA latent, a 16-head x 128 pooled indexer in pools of 4, 4 Sinkhorn hyper-connection
    /// streams, 8 sigmoid-routed experts top 2 with a shared expert and a clamp of 10; layers KDA + dense FFN, MLA, KDA, MLA) with
    /// Q8_0 matrices as the published checkpoints (<c>g5n</c>), and the same values in F32 (<c>g5n-f32</c>), where engines that
    /// agree in arithmetic agree to float rounding.</summary>
    internal static readonly string[] Fixtures = { "g5n", "g5n-f32" };

    /// <summary>The indexer's top-k: the pooled selection keeps 16 pools of 4 once more than
    /// <see cref="SparseBudget"/> cells are cached.</summary>
    internal const int IndexerTopK = 64;

    /// <summary>Cells a query attends densely before the pooled selection starts: top_k + kpool - 1.</summary>
    internal const int SparseBudget = IndexerTopK + 4 - 1;

    internal const int ContextLength = 2048;

    internal static string WriteFixture(string fixture, string dir)
    {
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, fixture + ".gguf");
        return fixture switch
        {
            "g5n" => GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path, ContextLength, IndexerTopK),
            "g5n-f32" => GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path, ContextLength, IndexerTopK, float32Matrices: true),
            _ => throw new ArgumentOutOfRangeException(nameof(fixture)),
        };
    }

    // ---------------------------------------------------------------- cases

    /// <summary>What one script returns: the logits of every call in order, and the tokens a greedy or speculative script chose
    /// (for the speculative script, per round: the anchor, the drafts and the accepted count).</summary>
    internal sealed record Result(List<float[]> Outputs, int[] Tokens = null);

    /// <summary>A frozen case: the fixture, the lanes the legacy serves it on, and the script of calls over one cache.</summary>
    internal sealed record CaseSpec(string Name, string Fixture, Func<BackendType, bool> RunsOn, Func<ModelBase, Result> Script);

    private static bool Everywhere(BackendType _) => true;

    /// <summary>The lanes the legacy serves a fixture on. The direct-CUDA engine (<c>--backend cuda</c>) decodes quantized
    /// expert matrices only (its expert kernels take no F32: it refuses the load by name), so the F32 fixture has no case on
    /// that lane; the runtime's CUDA lane has no legacy reference there.</summary>
    internal static Func<BackendType, bool> Serves(string fixture) =>
        fixture == "g5n-f32" ? (BackendType b) => b != BackendType.Cuda : Everywhere;

    /// <summary>The long prompt: past the sparse budget (67 cells) many times over and past the native executor's 1,024-row
    /// micro-batch (<c>TS_GLM_UBATCH</c>'s default), within the fixture's 2,048-token context.</summary>
    internal const int LongPrompt = 1100;

    internal const int DecodeSteps = 8;

    /// <summary>
    /// The cases (positions are absolute):
    /// <list type="bullet">
    /// <item><c>decode</c>: a 48-token prompt in one call, then 8 decode steps: every query attends densely (56 cells < 67).</item>
    /// <item><c>sparse</c>: <see cref="LongPrompt"/> tokens in one call, then 8 decode steps over the selecting caches.</item>
    /// <item><c>steps-uneven</c>: the same tokens in calls of 37, 300 and the rest, then the same decode steps; against
    /// <c>sparse</c> it is the chunking spread.</item>
    /// <item><c>steps-aligned</c>: the same tokens in calls of 1,024 (one native micro-batch) and the rest.</item>
    /// <item><c>greedy</c>: a 48-token prompt, then 40 greedy steps (the tokens are part of the frozen case).</item>
    /// <item><c>spec-rollback</c>: a 100-token prompt (past the budget), then six rounds of the speculative protocol by hand
    /// (<see cref="SpecRollbackScript"/>): snapshot the recurrent state, verify [anchor, 3 drafts] in one call with every row's
    /// logits, accept the drafts the rows' argmax confirm, restore + rewind + re-forward the accepted prefix on a partial
    /// rejection; then 4 decode steps.</item>
    /// </list>
    /// glm5next refuses KV truncation other than to 0 or to the head (its KDA state cannot rewind by position), so there is no
    /// plain rewind case: the speculative script's snapshot rollback is the legacy's only exact rewind.
    /// </summary>
    internal static readonly CaseSpec[] Cases = Fixtures.SelectMany(f => new CaseSpec[]
    {
        new($"{f}/decode", f, Serves(f), DecodeScript),
        new($"{f}/sparse", f, Serves(f), m => LongScript(m, null)),
        new($"{f}/steps-uneven", f, Serves(f), m => LongScript(m, new[] { 37, 300 })),
        new($"{f}/steps-aligned", f, Serves(f), m => LongScript(m, new[] { 1024 })),
        new($"{f}/greedy", f, Serves(f), GreedyScript),
        new($"{f}/spec-rollback", f, Serves(f), SpecRollbackScript),
    }).ToArray();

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

    internal static int ArgMax(float[] row, int offset = 0, int count = -1)
    {
        if (count < 0) count = row.Length - offset;
        int best = 0;
        for (int i = 1; i < count; i++)
            if (row[offset + i] > row[offset + best]) best = i;
        return best;
    }

    private static Result DecodeScript(ModelBase model)
    {
        int[] t = Tokens(48 + DecodeSteps, 0x9E3779B9u);
        model.ResetKVCache();
        var outputs = new List<float[]> { Keep(model.Forward(t[..48])) };
        for (int p = 48; p < t.Length; p++) outputs.Add(Keep(model.Forward(new[] { t[p] })));
        return new Result(outputs);
    }

    /// <summary>The long prompt, in one call (<paramref name="cuts"/> null) or in calls ending at <paramref name="cuts"/>'
    /// running sums and then the rest, then the decode steps. Every variant reads the same tokens.</summary>
    private static Result LongScript(ModelBase model, int[] cuts)
    {
        int[] t = Tokens(LongPrompt + DecodeSteps, 0x2545F491u);
        model.ResetKVCache();
        var outputs = new List<float[]>();
        int at = 0;
        foreach (int length in cuts ?? Array.Empty<int>())
        {
            outputs.Add(Keep(model.Forward(t[at..(at + length)])));
            at += length;
        }
        outputs.Add(Keep(model.Forward(t[at..LongPrompt])));
        for (int p = LongPrompt; p < t.Length; p++) outputs.Add(Keep(model.Forward(new[] { t[p] })));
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

    internal const int SpecPrompt = 100;
    internal const int SpecRounds = 6;
    internal const int SpecDrafts = 3;

    /// <summary>
    /// The speculative protocol of <see cref="ISpeculativeTarget"/> by hand, as <c>SpeculativeDecoder</c> runs it on a target
    /// whose verify does not keep the accepted rows (<c>SpecVerifyPersistsAcceptedKv</c> false: glm5next's KDA state advances
    /// over the whole window). First a plain greedy run of the prompt fixes the drafts: round r drafts the plain stream's next
    /// <c>r mod 4</c> tokens and then wrong ones (the plain token + 1), so the rounds accept 0, 1, 2 and 3 drafts where the verify
    /// rows' argmax agree with the plain stream. Per round: the snapshot, the verify window [anchor, drafts] with every row's
    /// logits (one output of 4 x 256), and on a partial rejection the restore, the rewind and the accepted prefix forwarded again
    /// (its logits one output). Then 4 plain decode steps over the state the rollbacks left. Tokens: per round the anchor, the 3
    /// drafts and the accepted count.
    /// </summary>
    internal static Result SpecRollbackScript(ModelBase model)
    {
        var target = Assert.IsAssignableFrom<ISpeculativeTarget>(model);
        int vocab = model.Config.VocabSize;
        int[] prompt = Tokens(SpecPrompt, 0x68E31DA4u);

        model.ResetKVCache();
        float[] last = Keep(model.Forward(prompt));
        var plain = new List<int>();
        for (int i = 0; i < SpecRounds * (SpecDrafts + 1) + 8; i++)
        {
            plain.Add(ArgMax(last));
            last = Keep(model.Forward(new[] { plain[^1] }));
        }

        model.ResetKVCache();
        last = Keep(model.Forward(prompt));
        var outputs = new List<float[]> { last };
        var tokens = new List<int>();
        int emitted = 0;
        for (int round = 0; round < SpecRounds; round++)
        {
            int anchor = ArgMax(last);
            int right = round % (SpecDrafts + 1);
            var window = new int[SpecDrafts + 1];
            window[0] = anchor;
            for (int d = 1; d <= SpecDrafts; d++)
            {
                int expected = plain[Math.Min(emitted + d, plain.Count - 1)];
                window[d] = d <= right ? expected : (expected + 1) % vocab;
            }

            int position = target.CacheSeqLen;
            target.SpecEnsureCapacity(position + window.Length);
            target.SpecSnapshotRecurrentState();
            var verify = new float[window.Length * vocab];
            target.SpecForward(window, null, verify, allLogitsRows: true);
            outputs.Add(verify);

            int accepted = 0;
            while (accepted < SpecDrafts && ArgMax(verify, accepted * vocab, vocab) == window[accepted + 1]) accepted++;
            tokens.AddRange(window);
            tokens.Add(accepted);
            emitted += accepted + 1;

            if (accepted == SpecDrafts)
            {
                last = new float[vocab];
                Array.Copy(verify, SpecDrafts * vocab, last, 0, vocab);
                continue;
            }
            target.SpecRestoreRecurrentState();
            target.SpecRewindCache(position);
            Assert.Equal(position, target.CacheSeqLen);
            last = new float[vocab];
            target.SpecForward(window[..(accepted + 1)], null, last, allLogitsRows: false);
            outputs.Add(Keep(last));
        }
        for (int i = 0; i < 4; i++)
        {
            int next = ArgMax(last);
            tokens.Add(next);
            last = Keep(model.Forward(new[] { next }));
            outputs.Add(last);
        }
        return new Result(outputs, tokens.ToArray());
    }

    // ---------------------------------------------------------------- the store

    /// <summary>The cache rows the legacy keeps on <paramref name="backend"/>: F16 in the native executor, F32 on the managed
    /// path (neither read KV_CACHE_DTYPE).</summary>
    internal static string CacheRows(BackendType backend) => backend == BackendType.Cpu ? "F32" : "F16";

    /// <summary>A frozen case on one lane: the fixture it ran on, the legacy's cache rows, its outputs and tokens.</summary>
    internal sealed record Case(string Lane, string FixtureSha256, string CacheRows, Frozen[] Outputs, int[] Tokens);

    internal static JsonObject CaseJson(string fixtureSha, string cacheRows, Result result) => new()
    {
        ["fixtureSha256"] = fixtureSha,
        ["cacheRows"] = cacheRows,
        ["tokens"] = result.Tokens == null ? null : new JsonArray(result.Tokens.Select(t => (JsonNode)t).ToArray()),
        ["outputs"] = new JsonArray(result.Outputs.Select(o => (JsonNode)Frozen.Of(o).ToJson()).ToArray()),
    };

    private static readonly Lazy<Dictionary<string, Dictionary<string, Case>>> s_lanes = new(Load);

    private static Dictionary<string, Dictionary<string, Case>> Load()
    {
        var lanes = new Dictionary<string, Dictionary<string, Case>>(StringComparer.Ordinal);
        var asm = typeof(Glm5NextGoldens).Assembly;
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
            parsed[c.Name] = new Case(lane, v.GetProperty("fixtureSha256").GetString(), v.GetProperty("cacheRows").GetString(),
                v.GetProperty("outputs").EnumerateArray().Select(Frozen.FromJson).ToArray(), tokens);
        }
        return parsed;
    }

    internal static IReadOnlyCollection<string> Lanes => s_lanes.Value.Keys;

    internal static IReadOnlyDictionary<string, Case> CasesOf(string lane) => s_lanes.Value[lane];

    /// <summary>The lane a backend runs on here (<see cref="MuseGlimmerGoldens.LaneKey"/>); where ggml cannot name the Metal
    /// device, the Apple chip (the CPU's name) names it.</summary>
    internal static string LaneKey(BackendType backend)
    {
        string lane = MuseGlimmerGoldens.LaneKey(backend);
        if (backend == BackendType.GgmlMetal && lane.EndsWith("|?", StringComparison.Ordinal) && OperatingSystem.IsMacOS())
            lane = lane[..^1] + MuseGlimmerGoldens.LaneKey(BackendType.Cpu).Split('|')[2];
        return lane;
    }

    /// <summary>The backend part of a lane key (<c>cpu</c>, <c>ggml_cpu</c>, <c>ggml_metal</c>, ...).</summary>
    internal static string BackendOf(string lane) => lane.Split('|')[0];

    internal static BackendType BackendTypeOf(string backendName) => DeepSeekGoldens.BackendTypeOf(backendName);

    /// <summary>The names a lane must hold: every case its backend serves.</summary>
    internal static IEnumerable<string> RequiredNames(BackendType backend) => Cases.Where(c => c.RunsOn(backend)).Select(c => c.Name);

    /// <summary>The frozen case for this lane; where this lane was never frozen, the same backend's on this runtime identifier
    /// first, then on another one. Never another backend's (lanes are not compared with each other). Null when the backend was
    /// never frozen.</summary>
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
    /// speculative case's tokens must be the frozen ones (a later stage comparing another engine applies the design's near-tie
    /// rule instead, from the frozen logits). Returns a line saying what was checked.
    /// </summary>
    internal static string Check(Case frozen, string caseName, string fixtureSha, Result got, bool bytes, double bound)
    {
        Assert.True(frozen != null, $"no frozen legacy output for {caseName} on this backend (lanes: {string.Join("; ", Lanes)})");
        Assert.True(frozen.FixtureSha256 == fixtureSha,
            $"{caseName}: the synthetic fixture is not the one the legacy outputs were frozen from ({fixtureSha} vs {frozen.FixtureSha256}); " +
            "a fixture generator change needs new reference outputs");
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
        return bytes
            ? $"{caseName}: {got.Outputs.Count} outputs byte for byte the ones frozen on this lane"
            : $"{caseName}: {got.Outputs.Count} outputs within {bound:E1} of the ones frozen on {frozen.Lane} (worst relL2 {worstL2:E3}, largest difference {worstMax:E3})";
    }

    private static string Show(int[] tokens) => tokens == null ? "(none)" : string.Join(",", tokens);
}
