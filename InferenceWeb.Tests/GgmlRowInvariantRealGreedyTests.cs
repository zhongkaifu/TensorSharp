// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A measurement on real weights, not a gate (TS_ROWINV_REAL_MODEL; the GGML pin, ggml_cuda for the row-invariant steps):
/// each prompt served through the engine plainly, speculatively with the cost governor off (every step drafts) and with it
/// on (the default), and the four prompts plainly together (C=4). Reported: whether each speculative stream and each
/// request of the batched step is the plain stream token for token (else where it parts), the drafts accepted, and each
/// run's decode rate. The row-invariant steps are the process's (TS_GGML_ROW_INVARIANT_DECODE): a script runs the test once
/// with them off and once on. TS_ROWINV_REAL_DRAFT: a drafter loaded beside the model; TS_ROWINV_REAL_SPEC: the speculator
/// (draft-head, block, ngram; default auto); TS_ROWINV_REAL_DRAFTS: an explicit draft count (default: the model's);
/// TS_ROWINV_REAL_TOKENS: tokens a request (default 160, end of text ignored); TS_ROWINV_REAL_GOVERNED=0 / TS_ROWINV_REAL_FORCED=0:
/// skip the governed / forced runs; TS_ROWINV_REAL_PROMPTS: prompt indices (default 0,1,2,3); TS_ROWINV_REAL_PROMPT_REPEAT:
/// each prompt's text repeated (longer prompts); TS_ROWINV_REAL_REPLAY=1: a
/// speculative stream that parts is replayed without its drafter (where it parts then). MAX_CONTEXT bounds the slots. TS_ROWINV_REAL_TRACE: a file the progress is appended to.
/// </summary>
public sealed class GgmlRowInvariantRealGreedyTests(ITestOutputHelper output)
{
    private static readonly string[] Prompts =
    {
        "Explain in a few sentences why the sky is blue, then list three common misconceptions about it.",
        "Write a Python function that merges two sorted lists into one sorted list, with a short docstring and two tests.",
        "The harbor log below records each boat. Copy it exactly, then add one more line in the same format.\n" +
            string.Concat(Enumerable.Range(1, 12).Select(i => $"Boat {i}: arrived {6 + i % 5}:{(i * 7) % 60:D2}, cargo {i * 13} crates, berth {i % 4 + 1}.\n")),
        "请用三段话介绍光合作用的过程和意义。",
    };

    [ModelFact("TS_ROWINV_REAL_MODEL")]
    public async Task SpeculativeAndBatchedGreedyAgainstPlain()
    {
        string path = Environment.GetEnvironmentVariable("TS_ROWINV_REAL_MODEL")!;
        string draft = Environment.GetEnvironmentVariable("TS_ROWINV_REAL_DRAFT");
        if (string.IsNullOrEmpty(draft) || !File.Exists(draft)) draft = null;
        string speculator = Environment.GetEnvironmentVariable("TS_ROWINV_REAL_SPEC") is { Length: > 0 } s ? s : SpeculatorRegistry.Auto;
        int drafts = int.TryParse(Environment.GetEnvironmentVariable("TS_ROWINV_REAL_DRAFTS"), out int d) && d > 0 ? d : 0;
        int tokens = int.TryParse(Environment.GetEnvironmentVariable("TS_ROWINV_REAL_TOKENS"), out int t) && t > 0 ? t : 160;
        // TS_ROWINV_REAL_GOVERNED=0: no runs with the cost governor on.
        bool governedRuns = Environment.GetEnvironmentVariable("TS_ROWINV_REAL_GOVERNED") != "0";
        // TS_ROWINV_REAL_FORCED=0: no runs with the governor off (and no speculative warm-up).
        bool forcedRuns = Environment.GetEnvironmentVariable("TS_ROWINV_REAL_FORCED") != "0";
        using ModelBase model = ModelBase.Create(path, TestGates.PinnedGgmlBackend, draftModelPath: draft);
        // The GGML context applies TS_GGML_ROW_INVARIANT_DECODE: read the flag after the load.
        string mode = TensorSharp.GGML.GgmlBasicOps.GetRowInvariantDecode() ? "on" : "off";
        // TS_ROWINV_REAL_PROMPTS: the prompts to serve, by index (default all).
        int[] chosen = Environment.GetEnvironmentVariable("TS_ROWINV_REAL_PROMPTS") is { Length: > 0 } pick
            ? pick.Split(',').Select(int.Parse).ToArray() : Enumerable.Range(0, Prompts.Length).ToArray();
        // TS_ROWINV_REAL_PROMPT_REPEAT: each prompt's text this many times (longer prompts, default 1).
        int repeat = int.TryParse(Environment.GetEnvironmentVariable("TS_ROWINV_REAL_PROMPT_REPEAT"), out int rp) && rp > 1 ? rp : 1;
        int[][] prompts = chosen.Select(i => model.Tokenizer.Encode(string.Concat(Enumerable.Repeat(Prompts[i] + "\n", repeat)), addSpecial: true).ToArray()).ToArray();
        string tag = $"rowinv-real {Path.GetFileName(path)}{(draft != null ? "+" + Path.GetFileName(draft) : "")} spec={speculator}" +
            $"{(drafts > 0 ? "x" + drafts : "")} mode={mode}";
        var lines = new List<string>();
        void Emit(string line)
        {
            lines.Add(line);
            Trace(line);
        }
        // Plain twice: the first pass warms the graphs and the host tables a fresh load still copies in the background; the
        // second is the reference and the plain rate, and must be the first token for token.
        var plain = new Served[prompts.Length];
        var first = new Served[prompts.Length];
        for (int i = 0; i < prompts.Length; i++) first[i] = (await Serve(model, new[] { prompts[i] }, null, tokens))[0];
        for (int i = 0; i < prompts.Length; i++) plain[i] = (await Serve(model, new[] { prompts[i] }, null, tokens))[0];
        Emit($"{tag} plain run twice: " + string.Join(", ", plain.Select((p, i) => $"p{i} {Compare(first[i], p)}")));
        // Warm the speculative graphs once (their first runs are traced and recorded), then the measured runs.
        if (forcedRuns) await Serve(model, new[] { prompts[0] }, Speculation(speculator, drafts, governor: false), 32);
        Trace($"{tag} plain done");
        for (int i = 0; i < prompts.Length; i++)
        {
            Trace($"{tag} p{i} speculative");
            string line = $"{tag} p{i}: plain {plain[i].Rate:F1} tok/s";
            if (forcedRuns)
            {
                Served forced = (await Serve(model, new[] { prompts[i] }, Speculation(speculator, drafts, governor: false), tokens))[0];
                line += $"; spec(all steps) {Compare(plain[i], forced)} {forced.Rate:F1} tok/s {Accepted(forced)}{Parting(plain[i], forced)}";
                if (Compare(plain[i], forced) != "IDENTICAL" && model is IUnifiedBatchModel u && model is IBatchedSpeculativeTarget b
                    && Environment.GetEnvironmentVariable("TS_ROWINV_REAL_REPLAY") == "1")
                {
                    Trace($"{tag} p{i}: {line} -> replay");
                    line += Replay(model, u, b, prompts[i], forced, plain[i].Tokens);
                }
            }
            if (governedRuns)
            {
                Served governed = (await Serve(model, new[] { prompts[i] }, Speculation(speculator, drafts, governor: true), tokens))[0];
                line += $"; spec(governed) {Compare(plain[i], governed)} {governed.Rate:F1} tok/s {Accepted(governed)}";
            }
            Emit(line);
        }
        Trace($"{tag} C=4");
        Served[] together = await Serve(model, prompts, null, tokens);
        double aggregate = together.Sum(r => r.Tokens.Length - 1) / together.Max(r => r.Last - together.Min(x => x.First));
        Emit($"{tag} C=4 plain: {aggregate:F1} tok/s aggregate, first tokens {together.Min(r => r.First) * 1000:F0} to {together.Max(r => r.First) * 1000:F0} ms, " +
            $"all done {together.Max(r => r.Last) * 1000:F0} ms; " +
            string.Join(", ", together.Select((r, i) => $"p{i} {Compare(plain[i], r)}")));
        Emit($"{tag} C=1 plain decode: {string.Join(" / ", plain.Select(p => p.Rate.ToString("F1")))} tok/s");
        if (model is IUnifiedBatchModel unified)
        {
            // The engine's C=4 run also prefills the four prompts in one step. Here each prompt is prefilled alone and only
            // the decode steps run together: the batched decode rows against the same prompts' lone decode steps.
            Trace($"{tag} C=4 decode only");
            int[][] solo = prompts.Select((p, i) => Decode(model, unified, new[] { p }, tokens, "s" + i)[0]).ToArray();
            int[][] four = Decode(model, unified, prompts, tokens, "b");
            Emit($"{tag} C=4 decode only (lone prefills): lone vs engine plain " +
                string.Join(", ", solo.Select((t, i) => $"p{i} {Compare(plain[i].Tokens, t)}")) + "; four vs lone " +
                string.Join(", ", four.Select((t, i) => $"p{i} {Compare(solo[i], t)}")));
            if (model is ISpeculativeTarget target && target.SpecFeatureSize > 0)
            {
                int[][] featured = prompts.Select((p, i) => Decode(model, unified, new[] { p }, tokens, "f" + i, target.SpecFeatureSize)[0]).ToArray();
                Emit($"{tag} lone, prompt forwarded with its rows' drafter features, vs lone: " +
                    string.Join(", ", featured.Select((t, i) => $"p{i} {Compare(solo[i], t)}")));
            }
        }
        foreach (string line in lines) output.WriteLine(line);
    }

    /// <summary>Progress, also appended to TS_ROWINV_REAL_TRACE when set: a crashed test host loses its console.</summary>
    private static void Trace(string line)
    {
        Console.WriteLine(line);
        if (Environment.GetEnvironmentVariable("TS_ROWINV_REAL_TRACE") is { Length: > 0 } file)
            File.AppendAllText(file, $"{DateTime.UtcNow:HH:mm:ss} {line}\n");
    }

    private static string Compare(Served plain, Served other) => Compare(plain.Tokens, other.Tokens);

    private static string Compare(int[] reference, int[] other)
    {
        int n = Math.Min(reference.Length, other.Length), at = 0;
        while (at < n && reference[at] == other[at]) at++;
        return at == reference.Length && reference.Length == other.Length ? "IDENTICAL" : $"PARTS@{at}";
    }

    /// <summary>Greedy streams through the model's unified forward: each prompt prefilled alone, then every request's
    /// decode token in one step.</summary>
    private static int[][] Decode(ModelBase model, IUnifiedBatchModel unified, int[][] prompts, int count, string prefix,
        int featureSize = 0)
    {
        int vocab = model.Config.VocabSize;
        string[] ids = prompts.Select((_, i) => prefix + i).ToArray();
        var last = new float[prompts.Length][];
        var streams = prompts.Select(_ => new List<int>()).ToArray();
        try
        {
            for (int i = 0; i < prompts.Length; i++)
            {
                unified.EnsureSequenceSlot(ids[i], prompts[i].Length + count + 64);
                var one = new float[1][];
                // featureSize: the prompt forwarded as a speculating request's is, its rows' drafter features captured.
                float[][] features = featureSize > 0 ? new[] { new float[(long)prompts[i].Length * featureSize] } : null;
                Assert.True(unified.TryForwardUnified(new[] { ids[i] }, new[] { prompts[i] }, new[] { 0 }, one, features));
                last[i] = one[0].ToArray();
            }
            for (int step = 0; step < count; step++)
            {
                var next = new int[prompts.Length][];
                var starts = new int[prompts.Length];
                for (int i = 0; i < prompts.Length; i++)
                {
                    int best = 0;
                    for (int v = 1; v < vocab; v++)
                        if (last[i][v] > last[i][best]) best = v;
                    streams[i].Add(best);
                    next[i] = new[] { best };
                    starts[i] = prompts[i].Length + step;
                }
                if (step + 1 == count) break;
                var rows = new float[prompts.Length][];
                Assert.True(unified.TryForwardUnified(ids, next, starts, rows));
                for (int i = 0; i < prompts.Length; i++) last[i] = rows[i].ToArray();
            }
        }
        finally
        {
            if (model is IBatchedPagedModel paged)
                foreach (string id in ids) paged.OnSequenceReleased(id);
        }
        return streams.Select(s => s.ToArray()).ToArray();
    }

    /// <summary>Where a speculative stream parts from the plain one: the verify whose row drew the parting token (its
    /// position, rows and kept rows, the row, the plain and drawn tokens) and the verify before it.</summary>
    private static string Parting(Served plain, Served run)
    {
        int n = Math.Min(plain.Tokens.Length, run.Tokens.Length), d = 0;
        while (d < n && plain.Tokens[d] == run.Tokens[d]) d++;
        if (d == n || run.Steps == null) return "";
        int index = 0;
        BatchedVerifyRecord previous = null;
        foreach (BatchedVerifyRecord step in run.Steps)
        {
            int r = d - (step.Positions[0] + 1 - run.PromptLength);
            if (r >= 0 && r < step.Window)
                return $" [token {d} drawn by verify {index} at {step.Positions[0]}: {step.Window} rows, kept {step.Kept[0]}, row {r}, " +
                    $"drawn {(step.Drawn != null ? step.Drawn[r].ToString() : "?")} vs plain {plain.Tokens[d]}; previous verify " +
                    (previous == null ? "none" : $"at {previous.Positions[0]}: {previous.Window} rows, kept {previous.Kept[0]}") + "]";
            previous = step;
            index++;
        }
        return $" [token {d}: no verify drew it ({run.Steps.Count} verifies)]";
    }

    /// <summary>The speculative run's verifies again through the model's own verify and commit, with no drafter between
    /// them (the run's windows, tokens and kept rows; its one-row steps between verifies as one-row forwards): the first row
    /// whose greedy id is not the run's token, and the first whose id is not the plain token.</summary>
    private static string Replay(ModelBase model, IUnifiedBatchModel unified, IBatchedSpeculativeTarget batched, int[] prompt,
        Served run, int[] plain)
    {
        const string id = "replay";
        int feat = ((ISpeculativeTarget)model).SpecFeatureSize, widest = run.Steps.Max(s => s.Window);
        string vsRun = null, vsPlain = null;
        int L = prompt.Length;
        var stream = new List<int>(prompt);
        stream.AddRange(run.Tokens);
        int Token(int position) => position < stream.Count ? stream[position] : -1;
        try
        {
            unified.EnsureSequenceSlot(id, L + run.Tokens.Length + widest + 64);
            var last = new float[1][];
            Assert.True(unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, last, new[] { new float[(long)L * feat] }));
            int at = L;
            using (batched.BeginBatchedSpeculation())
            {
                batched.BindDraftState(id);
                foreach (BatchedVerifyRecord step in run.Steps)
                {
                    int pos = step.Positions[0];
                    for (; at < pos; at++)
                        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { new[] { Token(at) } }, new[] { at }, last,
                            new[] { new float[feat] }));
                    int w = step.Window;
                    var drawn = new int[w];
                    Assert.True(batched.TryBatchedSpecVerify(new[] { id }, new[] { pos }, w, step.Tokens[..w], drawn,
                        new float[(long)w * feat], widest), $"replay verify at {pos}");
                    for (int r = 0; r < step.Kept[0]; r++)
                    {
                        int g = pos + r + 1 - L;
                        if (g >= run.Tokens.Length) break;
                        vsRun ??= drawn[r] != run.Tokens[g] ? $"token {g} (verify at {pos}, row {r}): {drawn[r]} vs run {run.Tokens[g]}" : null;
                        vsPlain ??= g < plain.Length && drawn[r] != plain[g] ? $"token {g} (verify at {pos}, row {r}): {drawn[r]} vs plain {plain[g]}" : null;
                    }
                    batched.CommitBatchedSpecVerify(new[] { id }, new[] { pos }, new[] { step.Kept[0] });
                    at = pos + step.Kept[0];
                }
            }
        }
        catch (Exception ex)
        {
            return $" [replay failed: {ex.GetType().Name}: {ex.Message}]";
        }
        finally
        {
            batched.ReleaseDraftState(id);
            if (model is IBatchedPagedModel paged) paged.OnSequenceReleased(id);
        }
        return $" [replay without drafter: vs run {vsRun ?? "all kept rows equal"}; vs plain {vsPlain ?? "all kept rows equal"}]";
    }

    private static string Accepted(Served run)
        => run.Stats is { } s ? $"({s.TokensAccepted}/{s.TokensDrafted} accepted, {s.VerifySteps} verifies)" : "(no stats)";

    private static SpeculationOptions Speculation(string speculator, int drafts, bool governor) => new()
    {
        Enabled = true,
        SpeculatorName = speculator,
        MaxDraftTokens = drafts > 0 ? drafts : SpeculationOptions.DefaultMaxDraftTokens,
        MaxDraftTokensExplicit = drafts > 0,
        GovernorDisabledForTests = !governor,
    };

    private sealed record Served(int[] Tokens, double First, double Last, SpeculationStats Stats, int PromptLength = 0,
        List<BatchedVerifyRecord> Steps = null)
    {
        /// <summary>Decode rate: the tokens after the first over the time from the first to the last.</summary>
        public double Rate => Tokens.Length > 1 && Last > First ? (Tokens.Length - 1) / (Last - First) : 0;
    }

    private static int s_requests;

    private static async Task<Served[]> Serve(ModelBase model, int[][] prompts, SpeculationOptions speculation, int maxNew)
    {
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 4096,
            MaxNumRunningSequences = prompts.Length,
            MaxPrefillChunkSize = 2048,
            NumBlocks = 512,
            BlockSize = 16,
            EnablePrefixCaching = false,
            Speculation = speculation ?? new SpeculationOptions { Enabled = false },
        };
        Trace($"serve {prompts.Length} prompt(s) of {string.Join("/", prompts.Select(p => p.Length))} tokens, " +
            $"{(speculation == null ? "plain" : speculation.SpeculatorName + (speculation.GovernorDisabledForTests ? " forced" : " governed"))}, {maxNew} new");
        using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
        var steps = new List<BatchedVerifyRecord>();
        if (speculation != null)
            engine.SpecVerifyObserverForTests = record =>
            {
                lock (steps) steps.Add(record with { Logits = null });
            };
        var sampling = SamplingConfig.Greedy;
        sampling.IgnoreEos = true;
        sampling.StopRepetition = false;
        var clock = Stopwatch.StartNew();
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(20));
        var runs = prompts.Select(async (prompt, i) =>
        {
            // A fresh id a request, as a server gives (TS_ROWINV_REAL_SAME_IDS=1: "r0".. again in every engine).
            string id = Environment.GetEnvironmentVariable("TS_ROWINV_REAL_SAME_IDS") == "1" ? "r" + i : $"r{i}-{Interlocked.Increment(ref s_requests)}";
            var seq = new SequenceState(id, prompt, maxNew, cfg.BlockSize, sampling);
            var handle = engine.SubmitRequest(seq, timeout.Token);
            var tokens = new List<int>();
            double first = 0, last = 0;
            await foreach (int t in handle.Tokens.ReadAllAsync(timeout.Token))
            {
                last = clock.Elapsed.TotalSeconds;
                if (tokens.Count == 0) first = last;
                tokens.Add(t);
            }
            await handle.Completion.WaitAsync(timeout.Token);
            return new Served(tokens.ToArray(), first, last, seq.SpecStats, prompt.Length, steps);
        }).ToArray();
        return await Task.WhenAll(runs);
    }
}
