// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// GLM-5.3 Flash speculation on real weights (the VM part of stage S5 of docs/design/glm53flash-unified.md): the runtime family
// over every visible device as whole-layer stages (the campaign's 4x A40 VM, --layer-split 4; decision D6: UD-Q3_K_XL), plain
// greedy decoding against the n-gram drafter and the checkpoint's NextN head, in process, ABBA rounds on one load: each arm's
// decode tok/s, acceptance (accepted / drafted), tokens a verify step, and its stream against plain decoding's (lossless up to a
// near-tie, classified by teacher forcing on the plain stream). Then the same through the engine at C = 1 and C = 4 (batched
// verify over the requests' slots). The legacy's own n-gram arm on the same lane is context (the legacy has no NextN head).
// Gated on TS_TEST_GLM53_GGUF (the GGUF's first shard) and the ggml_cuda pin; TS_TEST_GLM53_SPEC_BACKEND=cuda runs the CUDA
// graph executor (BackendType.Cuda) instead of ggml_cuda. eng/validation/glm5next-spec-vm.sh runs it; nothing here sets the
// environment.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextRuntimeRealWeightSpeculationTests(ITestOutputHelper output)
{
    private const string EnvModel = Glm5NextRuntimeRealWeightServingTests.EnvModel;

    /// <summary>A parting on real weights is a near-tie at most this far (nats) below plain decoding's token (§6.1's rule).</summary>
    private const double NearTieNats = 0.05;

    private const int MaxNew = 256;
    private const int Rounds = 3;

    private static BackendType Backend => Environment.GetEnvironmentVariable("TS_TEST_GLM53_SPEC_BACKEND") == "cuda" ? BackendType.Cuda : BackendType.GgmlCuda;

    private static int Stages => Math.Max(1, TestGates.GgmlDeviceCount);

    private static StandardDecoderModel Runtime()
    {
        // Loaded to draft with the NextN head (--spec: decision D25 loads the block only then); the plain and n-gram arms run on
        // the same load.
        var model = (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(
            Environment.GetEnvironmentVariable(EnvModel), Backend, layerSplitDegree: Stages, speculation: Glm5NextRuntimeSpeculationTests.Drafting);
        Assert.IsType<Glm5NextRuntimeModel>(model);
        return model;
    }

    /// <summary>Two prompts whose answers quote their input (n-gram's case: an edit, a list restated) and two free ones.</summary>
    private static readonly string[] Users =
    {
        "Rewrite this Python function with type hints and a docstring, keeping every line of its body as it is:\n\n" +
            "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n" +
            "            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n" +
            "    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n",
        "Here is a list: alpha 17, bravo 4, charlie 29, delta 11, echo 8, foxtrot 23, golf 2, hotel 31, india 15, juliet 6. " +
            "Restate the list sorted by number, one item a line, in the same 'name number' form.",
        "Explain in a few paragraphs how a hash table resolves collisions, and when open addressing beats chaining.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    };

    private static int[] Prompt(ModelBase model, string user)
        => model.Tokenizer.Encode("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>" + user + "<|assistant|><think>", addSpecial: false).ToArray();

    /// <summary>Plain, n-gram and NextN greedy decoding of four prompts, ABBA x <see cref="Rounds"/> on one load: per arm its
    /// decode rate (median over rounds of the four prompts' tokens over their decode time), acceptance and tokens a verify
    /// step; every speculative stream plain decoding's or parting at a near-tie.</summary>
    [ModelFact(EnvModel, GgmlBackend = BackendType.GgmlCuda)]
    public void SpeculationIsLosslessAndMeasuredOnRealWeights()
    {
        using StandardDecoderModel model = Runtime();
        Measure(model, gate: true);
    }

    /// <summary>The legacy model's plain and n-gram arms on the same lane and prompts (context: §6.2's n-gram band and acceptance
    /// within 2 points are read against it; only errors fail). The legacy builds no NextN head. ggml_cuda only (its direct-CUDA
    /// engine is the descriptor's on --backend cuda).</summary>
    [ModelFact(EnvModel, GgmlBackend = BackendType.GgmlCuda)]
    public void LegacyNGramOnRealWeights()
    {
        if (Backend != BackendType.GgmlCuda) return;
        using ModelBase model = ModelBase.Create(Environment.GetEnvironmentVariable(EnvModel), BackendType.GgmlCuda, layerSplitDegree: Stages);
        Assert.IsType<GlmDsaModel>(model);
        Measure(model, gate: false);
    }

    private void Measure(ModelBase model, bool gate)
    {
        var spec = Assert.IsAssignableFrom<ISpeculativeModel>(model);
        Assert.Null(spec.SpeculationRefusal);
        output.WriteLine($"{model.GetType().Name} on {Backend}, {Stages} stage(s); draft head {spec.DraftHeadKind}, preferred window {spec.SpecPreferredDraftWindow}");
        int[][] prompts = Users.Select(u => Prompt(model, u)).ToArray();
        string[] arms = spec.DraftHeadKind == DraftHeadKind.PerToken ? new[] { "plain", "ngram", "nextn" } : new[] { "plain", "ngram" };
        var rates = arms.ToDictionary(a => a, _ => new List<double>());
        var stats = arms.ToDictionary(a => a, _ => (Drafted: 0L, Accepted: 0L, Verify: 0L));
        var streams = new Dictionary<(string, int), int[]>();
        for (int round = 0; round < Rounds; round++)
        {
            IEnumerable<string> order = round % 2 == 0 ? arms : arms.Reverse();
            foreach (string arm in order.Concat(order.Reverse()))
            {
                long tokens = 0;
                double seconds = 0;
                for (int p = 0; p < prompts.Length; p++)
                {
                    model.ResetKVCache();
                    List<int> stream;
                    var watch = new Stopwatch();
                    if (arm == "plain")
                    {
                        float[] logits = model.ForwardRefill(prompts[p]);
                        stream = new List<int>();
                        watch.Start();
                        for (int i = 0; i < MaxNew; i++)
                        {
                            stream.Add(Glm5NextGoldens.ArgMax(logits));
                            if (i + 1 < MaxNew) logits = model.Forward(new[] { stream[^1] });
                        }
                        watch.Stop();
                        seconds += watch.Elapsed.TotalSeconds;
                    }
                    else
                    {
                        var decoder = new SpeculativeDecoder(spec, new SpeculationOptions
                        {
                            Enabled = true, SpeculatorName = arm == "ngram" ? SpeculatorRegistry.NGram : SpeculatorRegistry.DraftHead,
                        });
                        stream = decoder.GenerateGreedy(prompts[p], MaxNew);
                        seconds += decoder.LastDecodeSeconds;
                        var s = stats[arm];
                        stats[arm] = (s.Drafted + decoder.TokensDrafted, s.Accepted + decoder.TokensAccepted, s.Verify + decoder.VerifySteps);
                    }
                    tokens += stream.Count;
                    streams.TryAdd((arm, p), stream.ToArray());
                }
                rates[arm].Add(tokens / seconds);
            }
        }
        foreach (string arm in arms)
        {
            double median = rates[arm].OrderBy(r => r).ElementAt(rates[arm].Count / 2);
            var s = stats[arm];
            double plainMedian = rates["plain"].OrderBy(r => r).ElementAt(rates["plain"].Count / 2);
            string rounds = string.Join(", ", rates[arm].Select(r => r.ToString("F2", CultureInfo.InvariantCulture)));
            string drafts = arm == "plain" ? "" : string.Create(CultureInfo.InvariantCulture,
                $"acceptance {(s.Drafted == 0 ? 0 : 100.0 * s.Accepted / s.Drafted):F1}% ({s.Accepted}/{s.Drafted}), " +
                $"{(s.Verify == 0 ? 0 : (double)(s.Accepted + s.Verify) / s.Verify):F2} tokens a verify step; x{median / plainMedian:F3} of plain");
            output.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{arm,-6}: decode {median:F2} tok/s (rounds {rounds}); {drafts}"));
        }
        // Lossless: each speculative stream is plain decoding's, or parts at a near-tie of plain decoding's logits there.
        if (!gate) return;
        var hard = new List<string>();
        foreach (string arm in arms.Where(a => a != "plain"))
            for (int p = 0; p < prompts.Length; p++)
                AssertSameOrNearTie(model, prompts[p], streams[("plain", p)], streams[(arm, p)], $"{arm} prompt {p}", hard);
        Assert.True(hard.Count == 0, $"{hard.Count} partings past the near-tie bound: {string.Join("; ", hard)}");
    }

    /// <param name="hard">Where given, a parting past the bound is added to it (the caller asserts once every arm has been
    /// measured) instead of failing at once.</param>
    private void AssertSameOrNearTie(ModelBase model, int[] prompt, int[] plain, int[] drafted, string label, List<string> hard = null)
    {
        int at = Enumerable.Range(0, Math.Min(plain.Length, drafted.Length)).FirstOrDefault(i => plain[i] != drafted[i], -1);
        if (at < 0)
        {
            Assert.Equal(plain.Length, drafted.Length);
            output.WriteLine($"{label}: identical ({plain.Length} tokens)");
            return;
        }
        model.ResetKVCache();
        float[] logits = model.ForwardRefill(prompt.Concat(plain.Take(at)).ToArray());
        double gap = LogSoftmax(logits, plain[at]) - LogSoftmax(logits, drafted[at]);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{label}: parts at token {at}: plain {plain[at]}, speculative {drafted[at]}, {gap:F4} nat apart"));
        string message = string.Create(CultureInfo.InvariantCulture, $"{label}: parts at token {at} by {gap:F4} nat (near-tie bound {NearTieNats})");
        if (hard != null)
        {
            if (!(gap <= NearTieNats)) hard.Add(message);
            return;
        }
        Assert.True(gap <= NearTieNats, message);
    }

    private static double LogSoftmax(float[] logits, int token)
    {
        double max = logits.Max(), sum = 0;
        foreach (float v in logits) sum += Math.Exp(v - max);
        return logits[token] - max - Math.Log(sum);
    }

    /// <summary>Through the engine at C = 1 and C = 4 (four requests' windows verified in one forward over their slots): each
    /// arm's aggregate tok/s and per-request streams; the speculative streams plain decoding's or parting at a near-tie.</summary>
    [ModelFact(EnvModel, GgmlBackend = BackendType.GgmlCuda)]
    public async Task EngineSpeculationOnRealWeights()
    {
        using StandardDecoderModel model = Runtime();
        int[][] prompts = Users.Select(u => Prompt(model, u)).ToArray();
        string[] arms = model.DraftHeadKind == DraftHeadKind.PerToken
            ? new[] { "plain", SpeculatorRegistry.NGram, SpeculatorRegistry.DraftHead } : new[] { "plain", SpeculatorRegistry.NGram };
        var hard = new List<string>();
        foreach (int concurrent in new[] { 1, 4 })
        {
            var plainStreams = new int[prompts.Length][];
            foreach (string arm in arms)
            {
                var cfg = new SchedulerConfig
                {
                    MaxNumBatchedTokens = 1024, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 256, NumBlocks = 1024, BlockSize = 16,
                    EnablePrefixCaching = false, StopRepetition = false,
                    Speculation = arm == "plain" ? new SpeculationOptions { Enabled = false }
                        : new SpeculationOptions { Enabled = true, SpeculatorName = arm },
                };
                var watch = Stopwatch.StartNew();
                long tokens = 0;
                var streams = new int[prompts.Length][];
                // The engine owns the model until it is disposed (its worker releases the requests' slots and their recorded
                // steps after the last token): the teacher forcing below runs on the model only after that.
                using (var engine = new InferenceEngine(model, cfg, NullLogger.Instance))
                {
                    for (int first = 0; first < prompts.Length; first += concurrent)
                    {
                        int[] batch = Enumerable.Range(first, Math.Min(concurrent, prompts.Length - first)).ToArray();
                        var gate = new ComputeGate();
                        gate.Close();
                        engine.ComputeGate = gate;
                        var handles = batch.Select(r => engine.SubmitRequest(new SequenceState($"{arm}-{concurrent}-{r}", prompts[r], MaxNew, cfg.BlockSize,
                            SamplingConfig.Greedy))).ToArray();
                        gate.Open();
                        int[][] got = await Task.WhenAll(handles.Select(async h =>
                        {
                            var list = new List<int>();
                            await foreach (int t in h.Tokens.ReadAllAsync()) list.Add(t);
                            await h.Completion;
                            return list.ToArray();
                        })).WaitAsync(TimeSpan.FromMinutes(60));
                        for (int i = 0; i < batch.Length; i++)
                        {
                            streams[batch[i]] = got[i];
                            tokens += got[i].Length;
                        }
                    }
                    watch.Stop();
                }
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"C={concurrent} {arm,-10}: {tokens} tokens in {watch.Elapsed.TotalSeconds:F1} s ({tokens / watch.Elapsed.TotalSeconds:F2} tok/s, prompts included); " +
                    $"batched verify steps {model.BatchedSpecVerifySteps}"));
                if (arm == "plain") Array.Copy(streams, plainStreams, streams.Length);
                else
                    for (int r = 0; r < prompts.Length; r++)
                        AssertSameOrNearTie(model, prompts[r], plainStreams[r], streams[r], $"C={concurrent} {arm} request {r}", hard);
            }
        }
        Assert.True(hard.Count == 0, $"{hard.Count} partings past the near-tie bound: {string.Join("; ", hard)}");
    }
}
