// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash serving on real weights (the VM part of stage S4 of docs/design/glm53flash-unified.md), in process: the runtime
// family (Glm5NextRuntimeModel) on ggml_cuda over every visible device as whole-layer stages (the campaign's 4x A40 VM:
// --layer-split 4), held to the legacy model's recorded numbers on the same lane (its arms ran here until stage S11 deleted the
// legacy). Gated on the ggml_cuda pin and TS_TEST_GLM53_GGUF (the first shard of a GLM-5.3 Flash GGUF; decision D6: UD-Q3_K_XL);
// no checkpoint fits the Mac. eng/validation/glm5next-serving-vm.sh runs it with MAX_CONTEXT set.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeRealWeightServingTests(ITestOutputHelper output)
{
    internal const string EnvModel = "TS_TEST_GLM53_GGUF";

    private static string ModelPath => Environment.GetEnvironmentVariable(EnvModel);

    /// <summary>Whole-layer stages over every visible ggml_cuda device.</summary>
    private static int Stages => Math.Max(1, TestGates.GgmlDeviceCount);

    private static StandardDecoderModel Runtime()
    {
        var model = (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(ModelPath, BackendType.GgmlCuda, layerSplitDegree: Stages);
        Assert.IsType<Glm5NextRuntimeModel>(model);
        return model;
    }

    // ---------------------------------------------------------------- prompts

    /// <summary>A deterministic document of about <paramref name="sentences"/> x 20 tokens.</summary>
    private static string Document(int sentences, int seed)
    {
        string[] colors = { "red", "amber", "green", "blue", "violet", "grey", "white", "black" };
        string[] things = { "lantern", "river", "ledger", "orchard", "bridge", "engine", "harbor", "library", "comet", "garden" };
        string[] places = { "north gate", "old mill", "market square", "eastern ridge", "harbor wall", "lower field", "clock tower" };
        var sb = new StringBuilder();
        uint state = (uint)(0x9E3779B9 ^ seed);
        uint Next() { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
        for (int i = 0; i < sentences; i++)
            sb.Append(CultureInfo.InvariantCulture, $"Entry {i + 1}: the {colors[Next() % colors.Length]} {things[Next() % things.Length]} near the " +
                $"{places[Next() % places.Length]} was counted {Next() % 1000} times before noon. ");
        return sb.ToString();
    }

    /// <summary>A GLM-5.3 Flash chat prompt (the template's first turn: the effort line, the user message, the open tag).</summary>
    private static List<int> ChatPrompt(ModelBase model, string user)
        => model.Tokenizer.Encode("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>" + user + "<|assistant|><think>", addSpecial: false);

    private static int SpecialToken(ModelBase model, string text)
    {
        List<int> ids = model.Tokenizer.Encode(text, addSpecial: false);
        Assert.True(ids.Count == 1, $"'{text}' encodes as {ids.Count} tokens, not one special token");
        return ids[0];
    }

    // ---------------------------------------------------------------- C = 4 == sequential

    /// <summary>
    /// Four requests served together by the engine (prompts of about 200, 900, 2,600 and 3,500 tokens: two past the 2,051-cell
    /// dense budget, so pooled selection runs beside dense rows; 256-row prompt chunks beside decode rows) give the greedy tokens
    /// each gives served alone by the same engine, or part from them no more often and no wider than the legacy's second
    /// arithmetic parts from its own greedy streams on the lane (D33, <see cref="Glm5NextSecondArithmetic"/>; each parting's gap
    /// teacher-forced on the sequential stream).
    /// </summary>
    [ModelFact(EnvModel, GgmlBackend = BackendType.GgmlCuda)]
    public Task ConcurrentRequestsMatchSequentialOnesOnRealWeights() => AssertConcurrentMatchesSequential(Runtime, gate: true);

    private async Task AssertConcurrentMatchesSequential(Func<ModelBase> create, bool gate)
    {
        const int maxNew = 64;
        int[] sentences = { 10, 45, 130, 175 };
        using ModelBase model = create();
        string arm = model.GetType().Name;
        int[][] prompts = sentences.Select((n, r) => ChatPrompt(model, Document(n, r) + $"\nQuestion {r}: which entry was counted most often?").ToArray()).ToArray();
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 1024, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 256, NumBlocks = 1024, BlockSize = 16,
            EnablePrefixCaching = false, DecodeQuantumTokens = 2, StopRepetition = false,
        };
        var sequential = new int[prompts.Length][];
        int[][] concurrent;
        using (var engine = new InferenceEngine(model, cfg, NullLogger.Instance))
        {
            for (int r = 0; r < prompts.Length; r++)
                sequential[r] = (await Collect(engine.SubmitRequest(new SequenceState($"seq{r}", prompts[r], maxNew, cfg.BlockSize, SamplingConfig.Greedy))))
                    .ToArray();
            var computeGate = new ComputeGate();
            computeGate.Close();
            engine.ComputeGate = computeGate;
            var handles = prompts.Select((p, r) => engine.SubmitRequest(new SequenceState($"req{r}", p, maxNew, cfg.BlockSize, SamplingConfig.Greedy)))
                .ToArray();
            computeGate.Open();
            concurrent = (await Task.WhenAll(handles.Select(Collect)).WaitAsync(TimeSpan.FromMinutes(60))).Select(t => t.ToArray()).ToArray();
        }
        int identical = 0;
        var partings = new List<string>();
        var gaps = new List<(string, double)>();
        var ends = new List<string>();
        for (int r = 0; r < prompts.Length; r++)
        {
            Assert.True(concurrent[r].Length > 0, $"{arm}: request {r} produced nothing");
            int at = Enumerable.Range(0, Math.Min(concurrent[r].Length, sequential[r].Length)).FirstOrDefault(t => concurrent[r][t] != sequential[r][t], -1);
            if (at < 0 && concurrent[r].Length == sequential[r].Length)
            {
                identical++;
                continue;
            }
            if (at < 0)
            {
                ends.Add($"request {r} ends otherwise ({concurrent[r].Length} vs {sequential[r].Length} tokens)");
                continue;
            }
            (double gap, int rank) = Gap(model, prompts[r], sequential[r], at, concurrent[r][at]);
            partings.Add(string.Create(CultureInfo.InvariantCulture,
                $"request {r} (prompt {prompts[r].Length}) at token {at}: {gap:F4} nat below the sequential token (rank {rank})"));
            gaps.Add(($"request {r} at {at}", gap));
        }
        output.WriteLine($"{arm} on ggml_cuda over {Stages} stages, 4 concurrent requests (prompts {string.Join(",", prompts.Select(p => p.Length))}): " +
            $"{identical}/4 streams identical to the sequential ones" + (partings.Count > 0 ? "; partings: " + string.Join("; ", partings) : ""));
        if (!gate) return;
        Assert.True(ends.Count == 0, $"{arm}: {string.Join("; ", ends)}");
        Glm5NextSecondArithmetic.AssertFirstPartings(BackendType.GgmlCuda, $"{arm} C = 4 against sequential", prompts.Length, gaps, output);
    }

    /// <summary>How far (nats) <paramref name="other"/> sits below the reference's token at step <paramref name="at"/> of
    /// <paramref name="produced"/> after <paramref name="prompt"/>, teacher-forced, and its rank there (1 = the best).</summary>
    private static (double Gap, int Rank) Gap(ModelBase model, int[] prompt, int[] produced, int at, int other)
    {
        model.ResetKVCache();
        float[] logits = model.ForwardRefill(prompt.Concat(produced.Take(at)).ToArray());
        int rank = 1 + logits.Count(v => v > logits[other]);
        return (logits[produced[at]] - logits[other], rank);
    }

    private static async Task<List<int>> Collect(InferenceRequestHandle handle)
    {
        var tokens = new List<int>();
        await foreach (int t in handle.Tokens.ReadAllAsync())
            tokens.Add(t);
        await handle.Completion;
        return tokens;
    }

    // ---------------------------------------------------------------- multi-turn reuse >= the legacy's

    /// <summary>
    /// The synthetic suite's conversation (<see cref="Glm5NextRuntimeServingTests.ServeConversation"/>: four turns and an
    /// identical resend, plain and with the reasoning dropped) on real weights: a first prompt of about 2,000 tokens, so every
    /// later turn's prompt is past the 2,051-cell dense budget, 64-token replies (16 of reasoning), 100-token user messages. The
    /// runtime reuses at least the legacy's per turn (its record, <see cref="LegacyTurnReuse"/>) and at least the conversation's own
    /// floor; each runtime reply is a cold run's of the same prompt or parts from it no more often and no wider than the legacy's
    /// second arithmetic parts from its own greedy streams on the lane (D33, <see cref="Glm5NextSecondArithmetic"/>).
    /// </summary>
    [ModelTheory(EnvModel, GgmlBackend = BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task FollowUpTurnsReuseAtLeastAsMuchAsTheLegacyOnRealWeights(bool thinking)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(120));
        const int reply = 64, reasoning = 16;
        Task<(int[] Reused, List<(List<int> Prompt, List<int> Reply)> Served)> Conversation(ModelBase model)
        {
            int think = SpecialToken(model, "<think>"), endThink = SpecialToken(model, "</think>");
            List<int> first = ChatPrompt(model, Document(95, 7) + "\nSummarize the entries above in two sentences.");
            List<int> User(int turn)
                => model.Tokenizer.Encode($"<|user|>{Document(4, 100 + turn)} Which of these entries matter most, and why?<|assistant|>", addSpecial: false);
            return Glm5NextRuntimeServingTests.ServeConversation(model, first, User, think, endThink, reply, reasoning, thinking, timeout.Token);
        }
        (int[] Reused, List<(List<int> Prompt, List<int> Reply)> Served) runtime;
        var colds = new List<string>();
        var gaps = new List<(string, double)>();
        using (StandardDecoderModel model = Runtime())
        {
            runtime = await Conversation(model);
            foreach (var (turn, (prompt, served)) in runtime.Served.Select((s, i) => (i, s)))
            {
                var cfg = new SchedulerConfig { BlockSize = 16, NumBlocks = 1024, MaxNumRunningSequences = 1, StopRepetition = false, EnablePrefixCaching = false };
                SamplingConfig fixedLength = SamplingConfig.Greedy;
                fixedLength.IgnoreEos = true;
                List<int> cold;
                using (var engine = new InferenceEngine(model, cfg, NullLogger.Instance))
                    cold = await Collect(engine.SubmitRequest(new SequenceState($"cold{turn}", prompt, reply, cfg.BlockSize, fixedLength)));
                int at = Enumerable.Range(0, Math.Min(cold.Count, served.Count)).FirstOrDefault(t => cold[t] != served[t], -1);
                if (at < 0) { colds.Add($"turn {turn} identical"); continue; }
                (double gap, int rank) = Gap(model, prompt.ToArray(), cold.ToArray(), at, served[at]);
                string line = string.Create(CultureInfo.InvariantCulture, $"turn {turn} parts at token {at} ({gap:F4} nat, rank {rank})");
                colds.Add(line);
                gaps.Add(($"turn {turn} at {at}", gap));
            }
        }
        int[] legacy = LegacyTurnReuse(runtime.Served, thinking);
        string label = $"GLM-5.3 Flash ggml_cuda over {Stages} stages, {(thinking ? "reasoning dropped" : "plain")}";
        output.WriteLine($"{label}: prompts {string.Join(",", runtime.Served.Select(s => s.Prompt.Count))}; reused per turn (last: the " +
            $"identical resend) runtime {string.Join(",", runtime.Reused)}, legacy (record) {string.Join(",", legacy)}; runtime replies vs " +
            $"cold: {string.Join("; ", colds)}");
        for (int turn = 0; turn < runtime.Reused.Length; turn++)
        {
            int floor = Glm5NextRuntimeServingTests.ReuseFloor(runtime.Served, turn, thinking);
            Assert.True(runtime.Reused[turn] >= floor, $"{label} turn {turn}: the runtime reused {runtime.Reused[turn]}, expected at least {floor}");
            Assert.True(runtime.Reused[turn] >= legacy[turn], $"{label} turn {turn}: the runtime reused {runtime.Reused[turn]}, the legacy {legacy[turn]}");
        }
        Glm5NextSecondArithmetic.AssertFirstPartings(BackendType.GgmlCuda, $"{label}, reused turns against cold runs", runtime.Served.Count, gaps, output);
    }

    /// <summary>
    /// The legacy model's reuse per turn of this conversation, as it measured on the lane (stage S3, the 4x A40, ggml_cuda over four
    /// stages, design section 7.6: plain 0, 1,968, 2,124, 2,279, then 0 on the identical resend; reasoning dropped 0 every turn) and
    /// as its design fixes it: it kept each conversation's exact state and nothing else, so a plain turn reused the whole previous
    /// turn (its prompt and its fixed-length reply) and neither a reasoning-dropped turn nor the identical resend reused anything.
    /// The rule over <paramref name="served"/>'s turns (fixed-length replies: the legacy's prompts had the same lengths). Its own
    /// arm ran here until the legacy was deleted (stage S11).
    /// </summary>
    internal static int[] LegacyTurnReuse(List<(List<int> Prompt, List<int> Reply)> served, bool thinking)
        => Enumerable.Range(0, served.Count)
            .Select(turn => thinking || turn == 0 || turn == served.Count - 1 ? 0 : served[turn - 1].Prompt.Count + served[turn - 1].Reply.Count)
            .ToArray();
}
