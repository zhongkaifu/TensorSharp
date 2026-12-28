// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Runtime.Scheduling;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Diagnostic reproduction of the PR #439 synthetic conformance scenario. These are managed CPU
/// tests with simulated TP=2, even in a ggml_cuda test lane. Admissions are placed at step boundaries
/// instead of depending on host load. A mismatch reports the first differing sample's logits while
/// the compared prefixes still agree; later autoregressive divergence is not useful error evidence.
/// </summary>
public sealed class SharedRuntimeConcurrencyDiagnosticsTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-concurrency-diagnostics-" + Guid.NewGuid().ToString("N"));
    private const int MaxNewTokens = 8;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    public static TheoryData<string, int> AdmissionCases()
    {
        var cases = new TheoryData<string, int>();
        foreach (string family in SharedRuntimeConformanceTests.FamilyIds)
            foreach (int submitDuringStep in new[] { 0, 1, 2 })
                cases.Add(family, submitDuringStep);
        return cases;
    }

    public static TheoryData<string, bool> OwnershipCases()
    {
        var cases = new TheoryData<string, bool>();
        foreach (string family in SharedRuntimeConformanceTests.FamilyIds)
            foreach (bool captureFeatures in new[] { false, true })
                cases.Add(family, captureFeatures);
        return cases;
    }

    [Theory]
    [MemberData(nameof(OwnershipCases))]
    public void SingletonForwardDoesNotOverwriteAnotherRequestsLogits(string family, bool captureFeatures)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        Directory.CreateDirectory(_dir);
        string path = Fixture(family);
        using var model = Create(family, path, tp: 2);
        var runtime = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        Assert.True(runtime.RunsRankGraphs);
        Assert.True(runtime.HeadSplitByVocabulary);
        if (captureFeatures) runtime.CaptureLayersForTests = new[] { 0 };
        int[] firstPrompt = Enumerable.Range(0, 19).Select(i => 65 + (i * 7) % 50).ToArray();
        int[] laterPrompt = Enumerable.Range(0, 27).Select(i => 97 + (i * 5) % 26).ToArray();
        runtime.EnsureSequenceSlot("first", firstPrompt.Length + MaxNewTokens);
        runtime.EnsureSequenceSlot("later", laterPrompt.Length + MaxNewTokens);
        var first = new float[1][];
        var later = new float[1][];
        Assert.True(runtime.TryForwardUnified(new[] { "first" }, new[] { firstPrompt }, new[] { 0 }, first));
        float[] saved = (float[])first[0].Clone();
        // Two singleton forwards have the same joined-vocabulary buffer size, even though
        // they belong to different requests. Advancing "later" must leave "first"'s pending
        // sampling row unchanged until "first" itself advances.
        Assert.True(runtime.TryForwardUnified(new[] { "later" }, new[] { laterPrompt }, new[] { 0 }, later));
        Assert.NotSame(first[0], later[0]);
        Assert.Equal(saved, first[0]);
        // Repeat after a decode, so preserving the first token alone cannot satisfy the contract.
        int token = ArgMax(saved);
        Assert.True(runtime.TryForwardUnified(new[] { "first" }, new[] { new[] { token } }, new[] { firstPrompt.Length }, first));
        saved = (float[])first[0].Clone();
        token = ArgMax(later[0]);
        Assert.True(runtime.TryForwardUnified(new[] { "later" }, new[] { new[] { token } }, new[] { laterPrompt.Length }, later));
        Assert.NotSame(first[0], later[0]);
        Assert.Equal(saved, first[0]);
    }

    [Theory]
    [MemberData(nameof(AdmissionCases))]
    public Task ControlledAdmissionsMatchSingleDeviceGreedy(string family, int submitDuringStep)
        => RunControlledAdmissions(family, submitDuringStep, requests: 3);

    /// <summary>Lending is the engine's choice for a step that forwards one request: off by default (each request's
    /// logits are its own), on it hands back the step's own buffer, which the next singleton forward reuses.</summary>
    [Fact]
    public void LoneStepLendingIsOptInAndHandsBackTheStepsBuffer()
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        Directory.CreateDirectory(_dir);
        using var model = Create("mistral3", Fixture("mistral3"), tp: 2);
        var runtime = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        Assert.False(runtime.LendsLoneLogits);
        int[] firstPrompt = Enumerable.Range(0, 19).Select(i => 65 + (i * 7) % 50).ToArray();
        int[] laterPrompt = Enumerable.Range(0, 27).Select(i => 97 + (i * 5) % 26).ToArray();
        runtime.EnsureSequenceSlot("first", firstPrompt.Length + MaxNewTokens);
        runtime.EnsureSequenceSlot("later", laterPrompt.Length + MaxNewTokens);
        var first = new float[1][];
        var later = new float[1][];
        runtime.LendsLoneLogits = true;
        Assert.True(runtime.TryForwardUnified(new[] { "first" }, new[] { firstPrompt }, new[] { 0 }, first));
        Assert.True(runtime.TryForwardUnified(new[] { "later" }, new[] { laterPrompt }, new[] { 0 }, later));
        // The joined-vocabulary buffer: "first"'s row is gone, which is why the engine copies it before such a step.
        Assert.Same(first[0], later[0]);
        Assert.Equal(2, runtime.LentLogitsForwards);
        runtime.LendsLoneLogits = false;
        Assert.True(runtime.TryForwardUnified(new[] { "first" }, new[] { new[] { 11 } }, new[] { firstPrompt.Length }, first));
        Assert.True(runtime.TryForwardUnified(new[] { "later" }, new[] { new[] { 21 } }, new[] { laterPrompt.Length }, later));
        Assert.NotSame(first[0], later[0]);
        Assert.Equal(2, runtime.LentLogitsForwards);
    }

    public static TheoryData<string, int> LoneDecodeThenArrivalCases()
    {
        var cases = new TheoryData<string, int>();
        foreach (string family in SharedRuntimeConformanceTests.FamilyIds)
            foreach (int submitDuringStep in new[] { 2, 3, 4 })
                cases.Add(family, submitDuringStep);
        return cases;
    }

    /// <summary>req0 runs alone through its prompt and lone decode steps, whose logits stay in the model's own buffer
    /// (<see cref="TensorSharp.Runtime.Scheduling.IUnifiedBatchModel.LendsLoneLogits"/>: a lone step copies nothing), then
    /// ONE request arrives. Its prompt is a singleton forward whose joined vocabulary has the size of req0's pending row,
    /// so it reuses that buffer: the engine must give req0 its own copy before that step runs. Two arrivals together
    /// (<see cref="ControlledAdmissionsMatchSingleDeviceGreedy"/>) join into a buffer of another size and cannot show it.</summary>
    [Theory]
    [MemberData(nameof(LoneDecodeThenArrivalCases))]
    public async Task OneArrivalAfterLoneDecodeStepsMatchesSingleDeviceGreedy(string family, int submitDuringStep)
    {
        int lent = await RunControlledAdmissions(family, submitDuringStep, requests: 2);
        Assert.True(lent > 0, "req0's lone steps must keep their logits in the model's buffer (no per-token copy)");
    }

    /// <summary>Returns the lone slot forwards whose logits were the model's own buffer.</summary>
    private async Task<int> RunControlledAdmissions(string family, int submitDuringStep, int requests)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        Directory.CreateDirectory(_dir);
        string path = Fixture(family);
        int[][] prompts = new[]
        {
            Enumerable.Range(0, 19).Select(i => 65 + (i * 7) % 50).ToArray(),
            Enumerable.Range(0, 27).Select(i => 97 + (i * 5) % 26).ToArray(),
            Enumerable.Range(0, 13).Select(i => 48 + (i * 3) % 10).ToArray(),
        }[..requests];
        var expected = new List<int[]>();
        var referenceLogits = new List<float[]>[prompts.Length];
        using (var reference = Create(family, path, tp: 1))
        {
            for (int request = 0; request < prompts.Length; request++)
            {
                reference.ResetKVCache();
                float[] logits = reference.ForwardRefill(prompts[request]);
                var tokens = new List<int>();
                referenceLogits[request] = new List<float[]>();
                for (int i = 0; i < MaxNewTokens; i++)
                {
                    referenceLogits[request].Add((float[])logits.Clone());
                    int token = ArgMax(logits);
                    // The engine consumes EOS but does not publish it to the channel.
                    if (reference.Tokenizer.IsEos(token)) break;
                    tokens.Add(token);
                    if (i + 1 < MaxNewTokens) logits = reference.Forward(new[] { token });
                }
                expected.Add(tokens.ToArray());
            }
        }

        using var model = Create(family, path, tp: 2);
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 256,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = 8,
            NumBlocks = 32,
            BlockSize = 16,
            EnablePrefixCaching = true,
            DecodeQuantumTokens = 2,
            StopRepetition = false,
            ExecutionOptions = ExecutionOptions.Default,
        };
        var gate = new ComputeGate();
        gate.Close();
        using var engine = new InferenceEngine(model, cfg, NullLogger.Instance) { ComputeGate = gate };
        var handles = new InferenceRequestHandle[prompts.Length];
        var samples = Enumerable.Range(0, prompts.Length).Select(_ => new List<Sample>()).ToArray();
        var schedule = new List<string>();
        var siblingsSubmitted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int step = 0;
        void SubmitSiblings()
        {
            for (int i = 1; i < prompts.Length; i++)
                handles[i] = engine.SubmitRequest(new SequenceState($"req{i}", prompts[i], MaxNewTokens, cfg.BlockSize, SamplingConfig.Greedy));
            siblingsSubmitted.TrySetResult();
        }
        engine.ScheduledForTests = scheduled =>
        {
            step++;
            schedule.Add($"step {step}: " + string.Join("; ", scheduled.ScheduledWork.Select(w =>
                $"{w.Sequence.RequestId} {(w.IsPrefill ? "prefill" : "decode")} start={w.Sequence.NumComputedTokens} rows={w.NumScheduledTokens}")));
            foreach (var work in scheduled.ScheduledWork)
            {
                if (work.IsPrefill || work.Sequence.LastLogits == null) continue;
                int request = int.Parse(work.Sequence.RequestId.AsSpan(3));
                samples[request].Add(new Sample(work.Sequence.OutputTokens.Count, (float[])work.Sequence.LastLogits.Clone()));
            }
            // These commands enter the next scheduler iteration, after this step completes.
            // 1: join immediately after the first prompt; 2: join after its first decode.
            if (step == submitDuringStep) SubmitSiblings();
        };
        handles[0] = engine.SubmitRequest(new SequenceState("req0", prompts[0], MaxNewTokens, cfg.BlockSize, SamplingConfig.Greedy));
        if (submitDuringStep == 0) SubmitSiblings();
        gate.Open();

        await siblingsSubmitted.Task.WaitAsync(TimeSpan.FromMinutes(2));
        var actual = await Task.WhenAll(handles.Select(Read)).WaitAsync(TimeSpan.FromMinutes(2));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromMinutes(2));

        output.WriteLine($"family={family}; backend=Cpu; group=SimulatedDeviceGroup; tp=2; submitDuringStep={submitDuringStep}");
        output.WriteLine(string.Join(Environment.NewLine, schedule));
        for (int request = 0; request < prompts.Length; request++)
        {
            int firstDifference = FirstDifference(expected[request], actual[request]);
            double minimumMargin = referenceLogits[request].Min(Margin);
            output.WriteLine($"req{request}: expected=[{string.Join(",", expected[request])}] actual=[{string.Join(",", actual[request])}] minimum reference top2 margin={minimumMargin:R}");
            if (firstDifference < 0) continue;
            var observed = samples[request].FirstOrDefault(s => s.OutputCount == firstDifference);
            string detail = $"family={family}, tp=2, submitDuringStep={submitDuringStep}, req{request}, firstDifference={firstDifference}, " +
                $"expected length={expected[request].Length}, actual length={actual[request].Length}";
            if (observed != null && firstDifference < referenceLogits[request].Count)
                // The observer runs BEFORE the step's prompt forward. If this row matches
                // the oracle but the emitted token does not, check whether that prompt
                // overwrote a borrowed logits array before the decode sampler read it.
                detail += "; pre-step logits: " + Compare(referenceLogits[request][firstDifference], observed.Logits);
            output.WriteLine(detail);
            Assert.Fail(detail + Environment.NewLine + string.Join(Environment.NewLine, schedule));
        }
        return ((StandardDecoderModel)model).LentLogitsForwards;

        static async Task<int[]> Read(InferenceRequestHandle handle)
        {
            var tokens = new List<int>();
            await foreach (int token in handle.Tokens.ReadAllAsync()) tokens.Add(token);
            InferenceCompletion completion = await handle.Completion;
            Assert.Contains(completion.Status, new[] { SequenceStatus.FinishedStopped, SequenceStatus.FinishedLengthCapped });
            return tokens.ToArray();
        }
    }

    private sealed record Sample(int OutputCount, float[] Logits);

    private static int FirstDifference(int[] expected, int[] actual)
    {
        int common = Math.Min(expected.Length, actual.Length);
        for (int i = 0; i < common; i++) if (expected[i] != actual[i]) return i;
        return expected.Length == actual.Length ? -1 : common;
    }

    private static int ArgMax(float[] logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    private static double Margin(float[] logits)
    {
        int best = ArgMax(logits);
        float second = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++) if (i != best && logits[i] > second) second = logits[i];
        return (double)logits[best] - second;
    }

    private static string Compare(float[] expected, float[] actual)
    {
        int expectedToken = ArgMax(expected), actualToken = ArgMax(actual);
        double error = 0, norm = 0, maxAbsolute = 0;
        int nonFinite = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double difference = (double)actual[i] - expected[i];
            error += difference * difference;
            norm += (double)expected[i] * expected[i];
            maxAbsolute = Math.Max(maxAbsolute, Math.Abs(difference));
            if (!float.IsFinite(expected[i]) || !float.IsFinite(actual[i])) nonFinite++;
        }
        return $"reference argmax={expectedToken}, actual argmax={actualToken}, " +
            $"reference top2 margin={Margin(expected):R}, actual top2 margin={Margin(actual):R}, " +
            $"maxAbs={maxAbsolute:R}, relL2={Math.Sqrt(error / Math.Max(norm, 1e-30)):R}, nonFinite={nonFinite}";
    }

    private string Fixture(string family) => (family switch
    {
        "mistral3" => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 6 },
        "hunyuan-dense" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "hunyuan-dense", PreTokenizer = "hunyuan-dense", IncludeMistralControlTokens = false,
            IncludeQkNorms = true, RopeBase = 10000f, LayerCount = 6,
        },
        "qwen3" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3", PreTokenizer = "qwen2", IncludeMistralControlTokens = false,
            IncludeQkNorms = true, RopeBase = 10000f, LayerCount = 6,
        },
        "qwen3vl" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3vlmoe", PreTokenizer = "qwen2", IncludeMistralControlTokens = false,
            IncludeQkNorms = true, RopeBase = 10000f, LayerCount = 6, MoeExperts = 4, MoeTopK = 2,
        },
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    }).Write(Path.Combine(_dir, family + ".gguf"));

    private static ModelBase Create(string family, string path, int tp)
    {
        ITensorParallelGroup group = tp > 1 ? new SimulatedDeviceGroup(tp) : null;
        return family switch
        {
            "mistral3" => new Mistral3Model(path, BackendType.Cpu, tp, group, 1),
            "hunyuan-dense" => new HunyuanDenseModel(path, BackendType.Cpu, tp, group, 1),
            "qwen3" => new Qwen3Model(path, BackendType.Cpu, tp, group, 1),
            "qwen3vl" => new Qwen3VLModel(path, BackendType.Cpu, tp, group, 1),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
    }
}
