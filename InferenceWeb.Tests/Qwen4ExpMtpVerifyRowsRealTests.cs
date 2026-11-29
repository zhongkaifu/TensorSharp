// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Opt-in, on the real Qwen3.8 Flash Next (TS_TEST_QWEN4EXP_MODEL) with its shared MTP head (TS_TEST_QWEN4EXP_MTP), on
/// TS_TEST_QWEN4EXP_BACKEND (default <c>cuda</c>): each prompt served through the engine plainly and with the MTP head (the
/// cost governor off, so every step speculates and the run does not depend on the machine's timing), then the MTP stream
/// teacher-forced through plain one-row decode. Reported: where the streams part and the plain model's margin there, the
/// share of the MTP stream's positions where one-row decode takes the same token, the positions where it does not (with
/// the margin in nats: a near-tie is rounding, a wide one is not), and whether every token the MTP stream took is the argmax
/// of the verify row that drew it. Held to the parity tests' standard (<see cref="VerifyWindowLog.MinAgreement"/>, and
/// greedy-lossless rows). Set TS_Q4E_HC_Q8 / TS_Q4E_MTP_EXPERTS as the preset does to measure the preset.
/// </summary>
[Collection("Qwen4Exp MTP integration")]
public sealed class Qwen4ExpMtpVerifyRowsRealTests(ITestOutputHelper output)
{
    private const int MaxNew = 160;

    [ModelFact("TS_TEST_QWEN4EXP_MODEL")]
    public async Task TheMtpStreamAgainstPlainOneRowDecode()
    {
        string path = Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_MODEL")!;
        string mtp = Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_MTP");
        Assert.False(string.IsNullOrEmpty(mtp) || !File.Exists(mtp), "TS_TEST_QWEN4EXP_MTP must name the shared MTP head's GGUF");
        BackendType backend = (Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_BACKEND") ?? "cuda") switch
        {
            "ggml_cuda" => BackendType.GgmlCuda,
            "ggml_metal" => BackendType.GgmlMetal,
            _ => BackendType.Cuda,
        };
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "32768");
        env.ClearSpeculationVars();
        using var model = new Qwen4ExpRuntimeModel(path, backend, draftModelPath: mtp);
        int[] Chat(string user) => model.Tokenizer.Encode(
            "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", addSpecial: false).ToArray();
        var prompts = new (string Name, int[] Ids)[]
        {
            ("sky", Chat("Explain in a few sentences why the sky is blue, then list three common misconceptions about it.")),
            ("code", Chat("Write a Python function that merges two sorted lists into one sorted list, with a short docstring and two tests.")),
            ("zh", Chat("请用三段话介绍光合作用的过程和意义。")),
        };
        var speculation = new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0.5f, GovernorDisabledForTests = true,
        };
        int vocab = model.Config.VocabSize;
        var failures = new List<string>();
        foreach ((string name, int[] prompt) in prompts)
        {
            (int[] plain, _) = await Serve(model, prompt, null);
            (int[] drafted, List<BatchedVerifyRecord> steps) = await Serve(model, prompt, speculation);
            (int[] again, _) = await Serve(model, prompt, speculation);
            int d = 0;
            while (d < plain.Length && d < drafted.Length && plain[d] == drafted[d]) d++;

            // The MTP stream through plain one-row steps: the plain model's pick and margin at every position.
            model.ResetKVCache();
            float[] logits = model.ForwardPrompt(prompt);
            var picks = new int[drafted.Length];
            var gaps = new double[drafted.Length];
            for (int i = 0; i < drafted.Length; i++)
            {
                (int best, double gap) = Pick(logits, vocab, drafted[i]);
                picks[i] = best;
                gaps[i] = gap;
                if (i + 1 < drafted.Length) logits = model.Forward(new[] { drafted[i] });
            }
            int agree = picks.Where((p, i) => p == drafted[i]).Count();
            var apart = Enumerable.Range(0, drafted.Length).Where(i => picks[i] != drafted[i])
                .Select(i => $"@{i} plain {picks[i]} vs mtp {drafted[i]}: {gaps[i]:F4} nat").ToList();

            // Greedy-lossless: each kept row's token is the device argmax of the verify row that drew it.
            int rows = 0, lossless = 0;
            foreach (BatchedVerifyRecord step in steps)
            {
                if (step.Drawn == null) continue;
                for (int r = 0; r < step.Kept[0] && r < step.Window; r++)
                {
                    int g = step.Positions[0] + r + 1 - prompt.Length;
                    if (g < 0 || g >= drafted.Length) continue;
                    rows++;
                    if (step.Drawn[r] == drafted[g]) lossless++;
                }
            }
            string line = $"{name}: prompt {prompt.Length}, plain {plain.Length} / mtp {drafted.Length} tokens, " +
                (d == plain.Length && plain.Length == drafted.Length ? "identical" : $"part at {d}" + (d < drafted.Length ? $" ({gaps[d]:F4} nat)" : "")) +
                $"; mtp run twice {(drafted.SequenceEqual(again) ? "identical" : "DIFFERENT")}; one-row decode agrees at {agree}/{drafted.Length}; " +
                $"verify rows lossless {lossless}/{rows} over {steps.Count} verifies";
            output.WriteLine(line);
            foreach (string a in apart.Take(20)) output.WriteLine("    " + a);
            if (lossless != rows) failures.Add($"{name}: {rows - lossless} kept rows are not their verify row's argmax");
            if (agree < VerifyWindowLog.MinAgreement * drafted.Length) failures.Add($"{name}: one-row decode agrees at {agree}/{drafted.Length}");
            Assert.True(steps.Count > 0, $"{name}: no verify ran");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    private static (int Best, double Gap) Pick(float[] logits, int vocab, int token)
    {
        int best = 0;
        double max = double.NegativeInfinity;
        for (int v = 0; v < vocab; v++)
            if (logits[v] > max) { max = logits[v]; best = v; }
        return (best, (double)logits[best] - logits[token]);
    }

    private static async Task<(int[] Tokens, List<BatchedVerifyRecord> Steps)> Serve(ModelBase model, int[] prompt, SpeculationOptions speculation)
    {
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 4096,
            MaxNumRunningSequences = 1,
            MaxPrefillChunkSize = 2048,
            NumBlocks = 512,
            BlockSize = 16,
            EnablePrefixCaching = false,
            Speculation = speculation ?? new SpeculationOptions { Enabled = false },
        };
        var steps = new List<BatchedVerifyRecord>();
        using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
        engine.SpecVerifyObserverForTests = record =>
        {
            // A sampled verify's rows live only during the callback: keep each row's argmax.
            if (record.Logits is { } all)
                record = record with
                {
                    Logits = null,
                    Drawn = Enumerable.Range(0, record.Ids.Length * record.Window)
                        .Select(i => Pick(all.AsSpan(i * record.Vocab, record.Vocab).ToArray(), record.Vocab, 0).Best).ToArray(),
                };
            lock (steps) steps.Add(record);
        };
        var seq = new SequenceState("probe", prompt, MaxNew, cfg.BlockSize, SamplingConfig.Greedy);
        var handle = engine.SubmitRequest(seq);
        var tokens = new List<int>();
        await foreach (int t in handle.Tokens.ReadAllAsync()) tokens.Add(t);
        await handle.Completion.WaitAsync(TimeSpan.FromMinutes(10));
        return (tokens.ToArray(), steps);
    }
}
