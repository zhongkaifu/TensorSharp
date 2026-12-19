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
using System.Text;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A measurement on real weights, not a gate: how far a speculative verify window's rows round from the plain decode rows at
/// the same positions (the same prefix, the same tokens). Plain greedy decoding writes a reference trace (each step's logits);
/// then windows of each width are teacher-forced over that trace, every row kept, and each row's logits are compared with the
/// decode row's: relative L2, the largest absolute difference, top-1 agreement, and for every row whose top-1 differs the
/// decode row's top-1/top-2 margin (a near-tie, or a real parting). Where a backend's window rows are the decode rows bit for
/// bit (direct CUDA, VerifyWindowRowInvarianceTests) every line reads 0; on a GGML backend a window's matmuls and attention
/// take multi-row kernels whose partial sums round apart, and a greedy reply drafted with them parts from the plain one at
/// the near-ties this prints.
///
/// TS_VERIFY_ROWS_MODEL: the GGUF (skips without it); TS_VERIFY_ROWS_DRAFT: a drafter loaded beside it (its verify windows
/// then keep the drafter's rings in their own program, the serving path); TS_VERIFY_ROWS_PROMPT_FILE: the prompt text;
/// TS_VERIFY_ROWS_TOKENS: decode steps (default 96); TS_VERIFY_ROWS_WIDTHS: widths (default 2,4,8); TS_VERIFY_ROWS_RESERVED:
/// rows reserved for the widest window, passed with each verify as the engine does (default none); TS_VERIFY_ROWS_KEEP: rows
/// each verify keeps, the rest rejected (default all). The backend is the
/// process's GGML pin (TS_TEST_GGML_BACKEND).
/// </summary>
public sealed class VerifyRowNumericsTests(ITestOutputHelper output)
{
    private const string DefaultPrompt =
        "Write a detailed explanation of how a city's public transport network is planned: demand estimates, corridor " +
        "selection, frequency and capacity, the trade-offs between coverage and ridership, fares, and how planners measure " +
        "whether a new line succeeded. Use concrete numbers where they help.";

    [ModelFact("TS_VERIFY_ROWS_MODEL")]
    public void VerifyWindowRowsAgainstDecodeRows()
    {
        string path = Environment.GetEnvironmentVariable("TS_VERIFY_ROWS_MODEL");
        string draft = Environment.GetEnvironmentVariable("TS_VERIFY_ROWS_DRAFT");
        if (string.IsNullOrEmpty(draft) || !File.Exists(draft)) draft = null;
        string promptFile = Environment.GetEnvironmentVariable("TS_VERIFY_ROWS_PROMPT_FILE");
        string text = !string.IsNullOrEmpty(promptFile) && File.Exists(promptFile) ? File.ReadAllText(promptFile) : DefaultPrompt;
        int tokens = int.TryParse(Environment.GetEnvironmentVariable("TS_VERIFY_ROWS_TOKENS"), out int t) && t > 0 ? t : 96;
        int[] widths = (Environment.GetEnvironmentVariable("TS_VERIFY_ROWS_WIDTHS") ?? "2,4,8")
            .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        // TS_VERIFY_ROWS_RESERVED: the rows the engine reserves for its widest window, passed with each verify (what lets a
        // model hold its verify snapshots on one allocation, Qwen4-35B-A3B's MTP head among them); 0, the default, none.
        int reserved = int.TryParse(Environment.GetEnvironmentVariable("TS_VERIFY_ROWS_RESERVED"), out int rv) && rv > 0 ? rv : 0;
        // TS_VERIFY_ROWS_KEEP: rows each verify keeps (its window's first rows; the next window starts after them), as a
        // verify that rejected the rest of its drafts does; 0, the default, keeps the whole window.
        int keep = int.TryParse(Environment.GetEnvironmentVariable("TS_VERIFY_ROWS_KEEP"), out int kv) && kv > 0 ? kv : 0;

        BackendType backend = TestGates.PinnedGgmlBackend;
        using ModelBase loaded = ModelBase.Create(path, backend, draftModelPath: draft);
        var model = Assert.IsAssignableFrom<StandardDecoderModel>(loaded);
        var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
        var batched = Assert.IsAssignableFrom<IBatchedSpeculativeTarget>(model);
        int vocab = model.Config.VocabSize;
        int[] prompt = model.Tokenizer.Encode(text, addSpecial: true).ToArray();
        int p = prompt.Length;

        // Plain greedy decoding: the reference rows and the tokens they chose.
        var trace = new int[p + tokens + 1];
        Array.Copy(prompt, trace, p);
        var plain = new Dictionary<int, float[]>();
        unified.EnsureSequenceSlot("plain", p + tokens + 32);
        var last = new float[1][];
        Assert.True(unified.TryForwardUnified(new[] { "plain" }, new[] { prompt }, new[] { 0 }, last));
        trace[p] = ArgMax(last[0], vocab);
        for (int pos = p; pos < p + tokens; pos++)
        {
            Assert.True(unified.TryForwardUnified(new[] { "plain" }, new[] { new[] { trace[pos] } }, new[] { pos }, last));
            plain[pos] = (float[])last[0].Clone();
            trace[pos + 1] = ArgMax(last[0], vocab);
        }
        model.OnSequenceReleased("plain");

        var report = new StringBuilder();
        report.AppendLine($"verify-rows model={Path.GetFileName(path)} draft={(draft == null ? "none" : Path.GetFileName(draft))} backend={backend} " +
            $"prompt={p} tokens={tokens}{(reserved > 0 ? $" reserved={reserved}" : "")}{(keep > 0 ? $" keep={keep}" : "")}");
        foreach (int width in widths)
        {
            string id = $"w{width}";
            unified.EnsureSequenceSlot(id, p + tokens + 32);
            Assert.True(unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, last));
            var rows = new Dictionary<int, float[]>();
            using (batched.BeginBatchedSpeculation())
            {
                batched.BindDraftState(id);
                for (int pos = p; pos < p + tokens;)
                {
                    int n = Math.Min(width, p + tokens - pos);
                    var all = new float[(long)n * vocab];
                    if (n == 1)
                    {
                        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { new[] { trace[pos] } }, new[] { pos }, last));
                        rows[pos++] = (float[])last[0].Clone();
                        continue;
                    }
                    float[] features = batched.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)n * model.SpecFeatureSize];
                    if (reserved > 0)
                    {
                        float[] scratch = null;
                        Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { id }, new[] { pos }, n, trace[pos..(pos + n)], features,
                            ref scratch, (long)n * vocab, out float[] held, Math.Max(reserved, n)), $"{id}: verify at {pos}");
                        Array.Copy(held, all, (long)n * vocab);
                    }
                    else
                        Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { id }, new[] { pos }, n, trace[pos..(pos + n)], all, features),
                            $"{id}: verify at {pos}");
                    int kept = keep > 0 ? Math.Min(keep, n) : n;
                    for (int r = 0; r < kept; r++)
                        rows[pos + r] = all.AsSpan(r * vocab, vocab).ToArray();
                    batched.CommitBatchedSpecVerify(new[] { id }, new[] { pos }, new[] { kept });
                    pos += kept;
                }
            }
            model.ReleaseDraftState(id);
            model.OnSequenceReleased(id);

            double sumRel = 0, maxRel = 0, maxAbs = 0;
            int agree = 0, exact = 0;
            var partings = new List<string>();
            foreach ((int pos, float[] row) in rows.OrderBy(r => r.Key))
            {
                float[] reference = plain[pos];
                double rel = RelL2(row, reference);
                sumRel += rel;
                maxRel = Math.Max(maxRel, rel);
                for (int v = 0; v < vocab; v++) maxAbs = Math.Max(maxAbs, Math.Abs(row[v] - reference[v]));
                if (row.AsSpan().SequenceEqual(reference)) exact++;
                int a = ArgMax(row, vocab), b = ArgMax(reference, vocab);
                if (a == b) agree++;
                else partings.Add($"pos {pos} (row {(pos - p) % width} of its window): window top-1 {a}, decode top-1 {b}, " +
                    $"decode margin {Margin(reference, vocab):G4}, window margin {Margin(row, vocab):G4}");
            }
            report.AppendLine($"  width {width}: rows {rows.Count}, bit-exact {exact}, top-1 agree {agree}/{rows.Count}, relL2 mean " +
                $"{sumRel / Math.Max(1, rows.Count):E3} max {maxRel:E3}, max |diff| {maxAbs:G4}");
            foreach (string parting in partings) report.AppendLine("    " + parting);
        }
        output.WriteLine(report.ToString());
        Console.WriteLine(report.ToString());
    }

    private static int ArgMax(float[] row, int vocab)
    {
        int best = 0;
        for (int v = 1; v < vocab; v++)
            if (row[v] > row[best]) best = v;
        return best;
    }

    private static double Margin(float[] row, int vocab)
    {
        float first = float.NegativeInfinity, second = float.NegativeInfinity;
        for (int v = 0; v < vocab; v++)
        {
            if (row[v] > first) { second = first; first = row[v]; }
            else if (row[v] > second) second = row[v];
        }
        return first - second;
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
}
