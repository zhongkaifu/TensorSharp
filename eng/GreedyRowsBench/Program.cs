// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Decode traffic of concurrent requests that draw differently, served by the engine (outputs belong in ignored artifacts/):
//   GreedyRowsBench MODEL BACKEND TRAFFIC [--requests N] [--prompt P] [--new T] [--reps R] [--greedy-heads] [--tokens FILE]
//     N requests (8) of a P-token prompt each (64; distinct texts), admitted together, each generating exactly T tokens (128,
//     EOS ignored) on the unified runtime; one untimed warm-up run, then R timed runs (3), each a fresh engine on the loaded
//     model. TRAFFIC: all-greedy | all-random | seven-plus-one (request 3 samples, the others are greedy; with N requests,
//     one sampler among them). Per run: total output tok/s (submission to the last token), decode tok/s (each request's
//     tokens after its first, over the window from the last first token to the last token), the pooled inter-token
//     intervals' p50 / p95 / max (each request's tokens after its first, as its stream receives them), and over the decode
//     window the model's step census (StandardDecoderModel.Census, read by reflection: whole-forward runs, results read back
//     to the host) as bytes a step; then each metric's median over the runs, and a digest of every request's tokens.
//     --greedy-heads turns the greedy-id heads on where the executor lowers them without declaring them (GGML's CPU and
//     Metal: StandardDecoderModel.GreedyIdHeadsForTests, set by reflection; a build without it refuses the flag).
//     --tokens writes each request's tokens (one line a request) for comparing builds. The engine reads TS_* options from
//     the environment: TS_UNIFIED_GREEDY_ROWS=0 serves a step of greedy and sampled requests as before (every row's logits).
//     Members a build may not have are reached by reflection, so the same source builds against an older checkout.
// BACKEND: ggml_metal | ggml_cpu | cpu | mlx | ggml_cuda | ggml_vulkan | cuda
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

if (args.Length < 3) return Usage();
BackendType backend = args[1] switch
{
    "ggml_metal" => BackendType.GgmlMetal, "ggml_cpu" => BackendType.GgmlCpu, "cpu" => BackendType.Cpu, "mlx" => BackendType.Mlx,
    "ggml_cuda" => BackendType.GgmlCuda, "ggml_vulkan" => BackendType.GgmlVulkan, "cuda" => BackendType.Cuda,
    _ => throw new ArgumentException("unknown backend " + args[1]),
};
string traffic = args[2];
if (traffic is not ("all-greedy" or "all-random" or "seven-plus-one")) return Usage();
string Option(string name, string fallback)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : fallback;
}
int requests = int.Parse(Option("--requests", "8"), CultureInfo.InvariantCulture);
int promptTokens = int.Parse(Option("--prompt", "64"), CultureInfo.InvariantCulture);
int newTokens = int.Parse(Option("--new", "128"), CultureInfo.InvariantCulture);
int reps = int.Parse(Option("--reps", "3"), CultureInfo.InvariantCulture);
string? tokensFile = Array.IndexOf(args, "--tokens") >= 0 ? Option("--tokens", "") : null;
bool greedyHeads = args.Contains("--greedy-heads");
if (requests < 2 || promptTokens < 1 || newTokens < 2 || reps < 1) return Usage();
const int SampledRequest = 3;

KvCacheDtypeConfig.ConfigureFromEnvironment();
using ModelBase model = ModelBase.Create(args[0], backend);
if (model is not StandardDecoderModel runtime || model is not IUnifiedBatchModel { SupportsUnifiedBatching: true } unified)
{
    Console.Error.WriteLine($"{model.Config.Architecture} on {backend} is not served on the unified runtime");
    return 1;
}
if (greedyHeads)
{
    PropertyInfo? seam = typeof(StandardDecoderModel).GetProperty("GreedyIdHeadsForTests", BindingFlags.Instance | BindingFlags.NonPublic);
    if (seam == null)
    {
        Console.Error.WriteLine("--greedy-heads: this build has no StandardDecoderModel.GreedyIdHeadsForTests");
        return 2;
    }
    seam.SetValue(runtime, true);
}
object census = typeof(StandardDecoderModel).GetProperty("Census", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(runtime)!;
FieldInfo runsField = census.GetType().GetField("Runs")!, bytesField = census.GetType().GetField("OutputBytes")!;
(long Runs, long Bytes) Census() => ((long)runsField.GetValue(census)!, (long)bytesField.GetValue(census)!);

int vocab = model.Config.VocabSize;
string[] topics =
{
    "the history of the printing press", "how a refrigerator moves heat", "the rules of chess for a beginner",
    "why the sky looks blue", "the life cycle of a star", "how vaccines train the immune system",
    "the causes of ocean tides", "how a compiler turns code into machine instructions", "the water cycle",
    "how bees make honey", "the invention of the telephone", "plate tectonics and earthquakes",
};
int[][] prompts = Enumerable.Range(0, requests).Select(i =>
{
    string text = $"Write a long, detailed explanation of {topics[i % topics.Length]}. ";
    var ids = new List<int>(model.Tokenizer.Encode(text, addSpecial: true));
    string filler = $"Cover {topics[(i + 5) % topics.Length]} too, with examples and numbers. ";
    while (ids.Count < promptTokens) ids.AddRange(model.Tokenizer.Encode(filler, addSpecial: false));
    return ids.Take(promptTokens).ToArray();
}).ToArray();

SamplingConfig Sampling(int i)
{
    bool sampled = traffic == "all-random" || (traffic == "seven-plus-one" && i == SampledRequest % requests);
    return sampled
        ? new SamplingConfig { Temperature = 0.8f, TopK = 40, TopP = 0.95f, MinP = 0f, RepetitionPenalty = 1f, Seed = 1000 + i, IgnoreEos = true, StopRepetition = false }
        : new SamplingConfig { Temperature = 0f, TopK = 0, TopP = 1f, RepetitionPenalty = 1f, IgnoreEos = true, StopRepetition = false };
}

var cfg = new SchedulerConfig
{
    MaxNumRunningSequences = requests, MaxNumBatchedTokens = Math.Max(2048, requests * promptTokens), MaxPrefillChunkSize = 512,
    BlockSize = 16, NumBlocks = Math.Max(256, requests * ((promptTokens + newTokens) / 16 + 4) * 2), EnablePrefixCaching = false,
    StopRepetition = false,
};
Console.WriteLine(FormattableString.Invariant(
    $"greedy-rows bench: {model.Config.Architecture} {Path.GetFileName(args[0])} on {backend}; {traffic}; {requests} requests x {promptTokens} prompt + {newTokens} new tokens; vocab {vocab}; ")
    + $"device greedy ids {unified.SupportsUnifiedGreedyIds}, greedy rows {typeof(IUnifiedBatchModel).GetProperty("SupportsUnifiedGreedyRows")?.GetValue(unified)?.ToString() ?? "n/a (this build has none)"}; overrides: {ExecutionOptions.FromEnvironment().DescribeOverrides()}");

async Task<Run> RunOnce()
{
    var gate = new ComputeGate();
    gate.Close();
    var engine = new InferenceEngine(model, cfg, NullLogger.Instance) { ComputeGate = gate };
    var seqs = Enumerable.Range(0, requests)
        .Select(i => new SequenceState($"g{i}", prompts[i], newTokens, cfg.BlockSize, Sampling(i))).ToArray();
    var stamps = seqs.Select(_ => new List<long>(newTokens)).ToArray();
    var handles = seqs.Select(s => engine.SubmitRequest(s)).ToArray();
    long secondAll = 0;
    (long Runs, long Bytes) windowStart = default;
    int withTwo = 0;
    var gateLock = new object();
    long submitted = Stopwatch.GetTimestamp();
    gate.Open();
    await Task.WhenAll(handles.Select((h, i) => Task.Run(async () =>
    {
        await foreach (int _ in h.Tokens.ReadAllAsync())
        {
            stamps[i].Add(Stopwatch.GetTimestamp());
            if (stamps[i].Count == 2)
                lock (gateLock)
                    if (++withTwo == requests)
                    {
                        secondAll = Stopwatch.GetTimestamp();
                        windowStart = Census();
                    }
        }
        await h.Completion;
    }))).WaitAsync(TimeSpan.FromMinutes(20));
    // The worker stops (its last step's cleanup done) before the census is read.
    engine.Dispose();
    (long Runs, long Bytes) end = Census();
    foreach (SequenceState s in seqs)
        if (s.Error != null) throw new InvalidOperationException($"{s.RequestId} failed", s.Error);
    long last = stamps.Max(s => s[^1]), firstAll = stamps.Max(s => s[0]);
    double F = Stopwatch.Frequency;
    var intervals = new List<double>();
    foreach (List<long> s in stamps)
        for (int t = 1; t < s.Count; t++) intervals.Add((s[t] - s[t - 1]) * 1000.0 / F);
    intervals.Sort();
    int total = stamps.Sum(s => s.Count);
    int decodeTokens = stamps.Sum(s => s.Count - 1);
    long steps = end.Runs - windowStart.Runs;
    return new Run
    {
        TokPerSec = total / ((last - submitted) / F),
        DecodeTokPerSec = decodeTokens / Math.Max(1e-9, (last - firstAll) / F),
        P50 = Percentile(intervals, 0.50), P95 = Percentile(intervals, 0.95), Max = intervals[^1],
        BytesPerStep = steps > 0 ? (end.Bytes - windowStart.Bytes) / (double)steps : 0, Steps = steps,
        Tokens = seqs.Select(s => s.OutputTokens.ToArray()).ToArray(),
    };
}

static double Percentile(List<double> sorted, double p)
{
    if (sorted.Count == 0) return 0;
    double at = p * (sorted.Count - 1);
    int lo = (int)Math.Floor(at), hi = Math.Min(sorted.Count - 1, lo + 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
}

static string Digest(int[][] tokens)
{
    ulong h = 14695981039346656037UL;
    foreach (int[] t in tokens)
    {
        foreach (int id in t) h = (h ^ (uint)id) * 1099511628211UL;
        h = (h ^ 0xFFFFFFFFu) * 1099511628211UL;
    }
    return h.ToString("x16");
}

Run warm = await RunOnce();
Console.WriteLine($"warm-up done (digest {Digest(warm.Tokens)})");
var runs = new List<Run>();
for (int r = 0; r < reps; r++)
{
    Run run = await RunOnce();
    runs.Add(run);
    Console.WriteLine(FormattableString.Invariant(
        $"RUN {r} tok/s {run.TokPerSec:F1} decode_tok/s {run.DecodeTokPerSec:F1} itl_ms p50 {run.P50:F2} p95 {run.P95:F2} max {run.Max:F2} bytes/step {run.BytesPerStep:F0} steps {run.Steps} digest {Digest(run.Tokens)}"));
    if (Digest(run.Tokens) != Digest(warm.Tokens))
        Console.WriteLine("  (tokens differ from the warm-up run's)");
}
double Median(Func<Run, double> f)
{
    double[] v = runs.Select(f).OrderBy(x => x).ToArray();
    return v.Length % 2 == 1 ? v[v.Length / 2] : (v[v.Length / 2 - 1] + v[v.Length / 2]) / 2;
}
double Spread(Func<Run, double> f)
{
    double[] v = runs.Select(f).ToArray();
    double med = Median(f);
    return med == 0 ? 0 : (v.Max() - v.Min()) / med * 100;
}
Console.WriteLine(FormattableString.Invariant(
    $"RESULT {traffic} tok/s {Median(r => r.TokPerSec):F1} (spread {Spread(r => r.TokPerSec):F1}%) decode_tok/s {Median(r => r.DecodeTokPerSec):F1} (spread {Spread(r => r.DecodeTokPerSec):F1}%) ")
    + FormattableString.Invariant($"p95_itl_ms {Median(r => r.P95):F2} (spread {Spread(r => r.P95):F1}%) p50_itl_ms {Median(r => r.P50):F2} bytes/step {Median(r => r.BytesPerStep):F0} digest {Digest(runs[0].Tokens)}"));
if (tokensFile != null)
    File.WriteAllLines(tokensFile, runs[0].Tokens.Select(t => string.Join(" ", t)));
return 0;

static int Usage()
{
    Console.Error.WriteLine("usage: GreedyRowsBench MODEL BACKEND all-greedy|all-random|seven-plus-one [--requests N] [--prompt P] [--new T] [--reps R] [--greedy-heads] [--tokens FILE]");
    return 2;
}

sealed class Run
{
    public double TokPerSec, DecodeTokPerSec, P50, P95, Max, BytesPerStep;
    public long Steps;
    public int[][] Tokens = Array.Empty<int[]>();
}
