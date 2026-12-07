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
/// Opt-in, on real Qwen4-family weights (TS_TEST_QWEN4EXP_MODEL), using an embedded MTP head or the separately supplied
/// shared head (TS_TEST_QWEN4EXP_MTP), on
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

    [ModelFact("TS_TEST_QWEN4_35B_MODEL", GgmlBackend = BackendType.GgmlCuda)]
    public async Task Qwen435BEmbeddedMtpMatchesCanonicalGreedy()
    {
        string path = Environment.GetEnvironmentVariable("TS_TEST_QWEN4_35B_MODEL")!;
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "8192");
        env.ClearSpeculationVars();
        env.Set("TS_QWEN4_CUDA_GREEDY_PARITY", "1");
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda);
        Assert.Equal(1024, model.CanonicalGreedyPrefillChunk);

        int[] prompt = Chat(model, string.Concat(Enumerable.Repeat(
            "The harbor clock marks the end of each shift. The log records each boat and the state of the tide.\n", 128)) +
            "Continue this harbor log as a short story about the first boat to arrive after midnight.");
        Assert.InRange(prompt.Length, 1025, 8000);
        const int maxNew = 128;
        Served plain = await Serve(model, prompt, null, maxNew, ignoreEos: true);
        Served drafted = await Serve(model, prompt, Mtp(4), maxNew, ignoreEos: true);

        Assert.Null(plain.Stats);
        Assert.Equal(0, plain.Completion.PrefixCacheReusedTokens);
        Assert.Equal(0, drafted.Completion.PrefixCacheReusedTokens);
        Assert.Equal("max_tokens", plain.Completion.FinishReason);
        Assert.Equal(plain.Completion.FinishReason, drafted.Completion.FinishReason);
        Assert.Equal(maxNew, plain.Tokens.Length);
        Assert.Equal(plain.Tokens, drafted.Tokens);
        var stats = Assert.IsType<SpeculationStats>(drafted.Stats);
        Assert.True(stats.TokensDrafted > 0 && stats.TokensAccepted > 0 && stats.VerifySteps > 0,
            "The embedded MTP head must propose and accept drafts.");
        output.WriteLine($"{prompt.Length} prompt tokens, {maxNew} identical output tokens, " +
            $"{stats.TokensAccepted}/{stats.TokensDrafted} drafts accepted in {stats.VerifySteps} verify steps.");
    }

    [ModelFact("TS_TEST_QWEN4_35B_MODEL", GgmlBackend = BackendType.GgmlCuda)]
    public async Task Qwen435BMtpDraftPipelineMatchesReference()
    {
        const string deviceSetting = "TS_Q4E_CUDA_MTP_DEVICE_CHAIN";
        string path = Environment.GetEnvironmentVariable("TS_TEST_QWEN4_35B_MODEL")!;
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "8192");
        env.ClearSpeculationVars();
        env.Set("TS_QWEN4_CUDA_GREEDY_PARITY", "0");
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);

        var reference = await Run(device: false);
        var candidate = await Run(device: true);
        Assert.Equal(0, reference.DeviceSteps);
        Assert.True(candidate.DeviceSteps > 0, "The candidate must execute device-resident draft continuations.");

        foreach ((Served control, Served optimized) in reference.Requests.Zip(candidate.Requests))
        {
            Assert.Equal(128, optimized.Tokens.Length);
            Assert.Equal(control.Tokens, optimized.Tokens);
            Assert.Equal(control.Completion.FinishReason, optimized.Completion.FinishReason);
            var controlStats = Assert.IsType<SpeculationStats>(control.Stats);
            var optimizedStats = Assert.IsType<SpeculationStats>(optimized.Stats);
            Assert.True(optimizedStats.TokensAccepted > 0);
            Assert.Equal(controlStats.TokensDrafted, optimizedStats.TokensDrafted);
            Assert.Equal(controlStats.TokensAccepted, optimizedStats.TokensAccepted);
            Assert.Equal(control.Steps.Count, optimized.Steps.Count);
            foreach ((BatchedVerifyRecord before, BatchedVerifyRecord after) in control.Steps.Zip(optimized.Steps))
            {
                Assert.Equal(before.Window, after.Window);
                Assert.Equal(before.Positions, after.Positions);
                Assert.Equal(before.Tokens, after.Tokens);
                Assert.Equal(before.Kept, after.Kept);
            }
        }
        output.WriteLine($"Two exact 128-token MTP streams and verify traces, {candidate.DeviceSteps} device continuation steps.");

        async Task<(Served[] Requests, int DeviceSteps)> Run(bool device)
        {
            env.Set(deviceSetting, device ? "1" : "0");
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda);
            string records = string.Concat(Enumerable.Repeat(
                "The weather station records wind, pressure and visibility at six each morning. The archive keeps the oldest entries first.\n",
                128));
            int[] prose = Chat(model, records + "Continue the journal with a story about the station's final observation.");
            int[] code = Chat(model, "Write a Python function that merges overlapping sorted intervals and include three unit tests.");
            Served proseRun = await Serve(model, prose, Mtp(4), 128, ignoreEos: true);
            Served codeRun = await Serve(model, code, Mtp(4), 128, ignoreEos: true);
            return ([proseRun, codeRun], model.DeviceDraftChainSteps);
        }
    }

    [ModelFact("TS_TEST_QWEN4EXP_MODEL")]
    public async Task TheMtpStreamAgainstPlainOneRowDecode()
    {
        string path = Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_MODEL")!;
        string? mtp = Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_MTP");
        if (!string.IsNullOrEmpty(mtp))
            Assert.True(File.Exists(mtp), "TS_TEST_QWEN4EXP_MTP must name the shared MTP head's GGUF");
        BackendType backend = (Environment.GetEnvironmentVariable("TS_TEST_QWEN4EXP_BACKEND") ?? "cuda") switch
        {
            "ggml_cuda" => BackendType.GgmlCuda,
            "ggml_metal" => BackendType.GgmlMetal,
            _ => BackendType.Cuda,
        };
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "32768");
        env.ClearSpeculationVars();
        env.Set("TS_QWEN4_CUDA_GREEDY_PARITY", "0");
        using var model = new Qwen4ExpRuntimeModel(path, backend, draftModelPath: mtp);
        var prompts = new (string Name, int[] Ids)[]
        {
            ("sky", Chat(model, "Explain in a few sentences why the sky is blue, then list three common misconceptions about it.")),
            ("code", Chat(model, "Write a Python function that merges two sorted lists into one sorted list, with a short docstring and two tests.")),
            ("zh", Chat(model, "请用三段话介绍光合作用的过程和意义。")),
        };
        SpeculationOptions speculation = Mtp(3);
        int vocab = model.Config.VocabSize;
        var failures = new List<string>();
        foreach ((string name, int[] prompt) in prompts)
        {
            int[] plain = (await Serve(model, prompt, null, MaxNew)).Tokens;
            Served mtpRun = await Serve(model, prompt, speculation, MaxNew);
            int[] drafted = mtpRun.Tokens;
            List<BatchedVerifyRecord> steps = mtpRun.Steps;
            int[] again = (await Serve(model, prompt, speculation, MaxNew)).Tokens;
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

    private static int[] Chat(ModelBase model, string user) => model.Tokenizer.Encode(
        "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", addSpecial: false).ToArray();

    private static SpeculationOptions Mtp(int maxDraft) => new()
    {
        Enabled = true,
        SpeculatorName = SpeculatorRegistry.DraftHead,
        MaxDraftTokens = maxDraft,
        MinDraftProb = 0.5f,
        GovernorDisabledForTests = true,
    };

    private static (int Best, double Gap) Pick(float[] logits, int vocab, int token)
    {
        int best = 0;
        double max = double.NegativeInfinity;
        for (int v = 0; v < vocab; v++)
            if (logits[v] > max) { max = logits[v]; best = v; }
        return (best, (double)logits[best] - logits[token]);
    }

    private sealed record Served(int[] Tokens, List<BatchedVerifyRecord> Steps, InferenceCompletion Completion, SpeculationStats? Stats);

    private static async Task<Served> Serve(ModelBase model, int[] prompt, SpeculationOptions? speculation, int maxNew, bool ignoreEos = false)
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
        var sampling = SamplingConfig.Greedy;
        sampling.IgnoreEos = ignoreEos;
        if (ignoreEos)
            sampling.StopRepetition = false;
        var seq = new SequenceState("probe", prompt, maxNew, cfg.BlockSize, sampling);
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        var handle = engine.SubmitRequest(seq, timeout.Token);
        var tokens = new List<int>();
        await foreach (int t in handle.Tokens.ReadAllAsync(timeout.Token)) tokens.Add(t);
        var completion = await handle.Completion.WaitAsync(timeout.Token);
        return new Served(tokens.ToArray(), steps, completion, seq.SpecStats);
    }
}
