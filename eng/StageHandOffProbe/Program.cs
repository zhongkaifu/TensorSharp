// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Stage hand-off probe: a lone request over whole-layer stages as the server's engine drives it (IUnifiedBatchModel: the
// prompt as one solo step, then greedy decode steps, device ids where the model gives them), timed, with the step census's
// hand-off and output counters around the prompt and around the decode steps. It reads the census by reflection so the same
// source builds against trees that predate any counter (missing counters print as absent): run it from each tree and compare.
//
//   StageHandOffProbe MODEL [--backend cuda] [--stages 2] [--tp T] [--prompt P] [--decode D] [--repeats R] [--warm-prompt W] [--seed S]
//                     [--plain] [--step-marks] [--tests-dll PATH]
//
// --tp T: T tensor-parallel ranks a stage (with --stages, the hybrid). The census includes the tensor-parallel exchanges of
// GGML's ranked runs (RankExchanges, ... RankHostUpNs). --backend: cuda, ggml_cuda, ggml_vulkan, ggml_metal, ggml_cpu, mlx, cpu.
// MODEL "fixture:NAME" (v41, v41-f32, v41-bf16, ...): DeepSeek V4.1's synthetic goldens fixture, written by the test assembly
// (--tests-dll PATH: InferenceWeb.Tests.dll, its internal DeepSeekGoldens.WriteFixture by reflection) into a temporary
// directory, for the Mac lanes' speed (Metal, MLX) on the fixtures every gate runs.
//
// Each repeat takes a fresh slot and its own pseudo-random prompt (no prefix reuse between repeats); one untimed warm-up
// request of W prompt tokens and 8 decode steps runs first. Output lines (outputs belong in ignored artifacts/):
//   REPEAT r ttft_ms=.. itl_median_ms=.. itl_p90_ms=.. itl_mean_ms=.. decode_tok_s=.. prompt_alloc_kb=.. decode_alloc_kb_per_step=..
//   CENSUS r prompt <counter>=<delta> ...      (the prompt step's census delta)
//   CENSUS r decode <counter>=<delta per step> ...
//   SYNCS r prompt|decode <kind>=<count> ...   (with TS_CUDA_PROFILE=1: CudaProfileCounters' host<->device syncs)
//   RESULT <name> <median> <min> <max>         (over the repeats)
//   MARK <request> prompt_begin|prompt_end|decode_begin|step<i>|decode_end <UTC ns>   (to cut a profiler's trace into the
//                                              phases; step<i> with --step-marks)
//   STEPS <request> <kinds> <ms> ...           (each decode step: r replayed or advanced, B built; its milliseconds)
// bench.sh runs it as an A/B between two trees on a quiet box; summarize.py tabulates a bench directory.
using System.Collections;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Text;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

if (args.Length < 1 || args[0].StartsWith("--", StringComparison.Ordinal))
{
    Console.Error.WriteLine("usage: StageHandOffProbe MODEL [--backend cuda] [--stages 2] [--tp T] [--prompt P] [--decode D] [--repeats R] [--warm-prompt W] [--seed S] [--plain] [--step-marks] [--tests-dll PATH]");
    return 2;
}
// --deepseek-runtime selected DeepSeek's unified-runtime family while the legacy model was the default; the runtime is the only
// DeepSeek V4.1 implementation since stage S10, so the flag is refused: exit 2 and one stderr line.
if (args.Contains("--deepseek-runtime"))
{
    Console.Error.WriteLine("--deepseek-runtime was removed: DeepSeek V4.1 always loads as the unified-runtime family; drop the flag.");
    return 2;
}
string modelPath = args[0];
if (modelPath.StartsWith("fixture:", StringComparison.Ordinal))
{
    int at = Array.IndexOf(args, "--tests-dll");
    string tests = at >= 0 && at + 1 < args.Length ? Path.GetFullPath(args[at + 1]) : throw new ArgumentException("fixture: needs --tests-dll PATH (InferenceWeb.Tests.dll)");
    // Written once (writing it initializes ggml's CPU backend, which a later backend of this process could not replace): the
    // first run writes it and exits; runs after it read it.
    string name = modelPath["fixture:".Length..], dir = Path.Combine(Path.GetTempPath(), "stage-handoff-probe", name);
    string[] written = Directory.Exists(dir) ? Directory.GetFiles(dir, "*.gguf") : Array.Empty<string>();
    if (written.Length == 0)
    {
        Directory.CreateDirectory(dir);
        var goldens = Assembly.LoadFrom(tests).GetType("InferenceWeb.Tests.DeepSeekGoldens", throwOnError: true)!;
        string path = (string)goldens.GetMethod("WriteFixture", BindingFlags.Static | BindingFlags.NonPublic)!
            .Invoke(null, new object[] { name, dir })!;
        Console.WriteLine($"INFO fixture written: {path}; run again to probe it");
        return 0;
    }
    modelPath = written[0];
    Console.WriteLine($"INFO fixture {modelPath}");
}
string Arg(string name, string fallback)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : fallback;
}
var inv = CultureInfo.InvariantCulture;
BackendType backend = Arg("--backend", "cuda") switch
{
    "cuda" => BackendType.Cuda, "ggml_cuda" => BackendType.GgmlCuda, "cpu" => BackendType.Cpu, "ggml_vulkan" => BackendType.GgmlVulkan,
    "ggml_metal" => BackendType.GgmlMetal, "mlx" => BackendType.Mlx, "ggml_cpu" => BackendType.GgmlCpu,
    var b => throw new ArgumentException("unknown backend " + b),
};
int stages = int.Parse(Arg("--stages", "2"), inv), promptTokens = int.Parse(Arg("--prompt", "64"), inv);
int decodeSteps = int.Parse(Arg("--decode", "64"), inv), repeats = int.Parse(Arg("--repeats", "3"), inv);
int warmPrompt = int.Parse(Arg("--warm-prompt", Math.Min(promptTokens, 256).ToString(inv)), inv), seed = int.Parse(Arg("--seed", "7"), inv);

int tp = int.Parse(Arg("--tp", "1"), inv);
// --plain: the CLI's path (ModelBase.Forward over the model's own sequence, as --benchmark decodes) instead of the server's
// slots (IUnifiedBatchModel).
bool plain = args.Contains("--plain");
// --step-marks: a MARK line before each decode step too (step<i>), so a profiler's trace splits into the steps.
bool stepMarks = args.Contains("--step-marks");
var placement = new ModelPlacementOptions { LayerSplitDegree = stages, LayerSplitRequested = stages > 1, TpDegree = tp };
var load = Stopwatch.StartNew();
using ModelBase model = ModelBase.Create(modelPath, backend, placement);
Console.WriteLine(string.Create(inv, $"INFO loaded {Path.GetFileName(modelPath)} on {backend}, {stages} stage(s) x {tp} rank(s), in {load.Elapsed.TotalSeconds:F1} s"));
if (model is not IUnifiedBatchModel unified || !unified.SupportsUnifiedBatching)
{
    Console.Error.WriteLine($"{model.Config.Architecture} does not batch over slots (IUnifiedBatchModel)");
    return 1;
}
int vocab = model.Config.VocabSize;
bool deviceIds = unified.SupportsUnifiedGreedyIds;
Console.WriteLine($"INFO greedy decode through {(deviceIds ? "device ids (TryForwardUnifiedGreedy)" : "host argmax over logits")}");

int[] Prompt(int length, int which)
{
    var rng = new Random(seed * 7919 + which);
    // Ordinary ids (the low ids are often control tokens).
    int lo = vocab > 2000 ? 1000 : 0;   // a synthetic fixture's small vocabulary: every id
    return Enumerable.Range(0, length).Select(_ => rng.Next(lo, Math.Max(lo + 1, Math.Min(vocab, 30000)))).ToArray();
}

(double TtftMs, List<double> ItlMs, long PromptAlloc, long DecodeAlloc, Dictionary<string, long> PromptCensus, Dictionary<string, long> DecodeCensus,
    Dictionary<string, long> PromptSyncs, Dictionary<string, long> DecodeSyncs) Request(string id, int[] prompt, int steps)
{
    if (plain) model.ResetKVCache();
    else unified.EnsureSequenceSlot(id, prompt.Length + steps + 8);
    var logits = new float[1][];
    var next = new int[1];
    try
    {
        Dictionary<string, long> c0 = Census(model), s0 = Syncs();
        long a0 = GC.GetAllocatedBytesForCurrentThread();
        Mark(id, "prompt_begin");
        long t0 = Stopwatch.GetTimestamp();
        if (plain) logits[0] = model.Forward(prompt);
        else if (!unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, logits))
            throw new InvalidOperationException("the prompt step declined");
        long t1 = Stopwatch.GetTimestamp();
        Mark(id, "prompt_end");
        long a1 = GC.GetAllocatedBytesForCurrentThread();
        Dictionary<string, long> c1 = Census(model), s1 = Syncs();
        int token = ArgMax(logits[0]);
        var itl = new List<double>(steps);
        // Each decode step's kind (r: a replayed or advanced plan, B: built) and its milliseconds (STEPS line).
        var kinds = new StringBuilder(steps);
        int lastReplays = Counter(model, "GraphReplays");
        long a2 = GC.GetAllocatedBytesForCurrentThread();
        Mark(id, "decode_begin");
        for (int i = 0; i < steps; i++)
        {
            if (stepMarks) Mark(id, string.Create(inv, $"step{i}"));
            long d0 = Stopwatch.GetTimestamp();
            bool ok = plain ? (logits[0] = model.Forward(new[] { token })) != null
                : deviceIds
                ? unified.TryForwardUnifiedGreedy(new[] { id }, new[] { new[] { token } }, new[] { prompt.Length + i }, next)
                : unified.TryForwardUnified(new[] { id }, new[] { new[] { token } }, new[] { prompt.Length + i }, logits);
            if (!ok) throw new InvalidOperationException($"decode step {i} declined");
            token = deviceIds && !plain ? next[0] : ArgMax(logits[0]);
            itl.Add((Stopwatch.GetTimestamp() - d0) * 1000.0 / Stopwatch.Frequency);
            int replays = Counter(model, "GraphReplays");
            kinds.Append(replays > lastReplays ? 'r' : 'B');
            lastReplays = replays;
        }
        Console.WriteLine(string.Create(inv, $"STEPS {id} {kinds} {string.Join(' ', itl.Select(v => v.ToString("F1", inv)))}"));
        Mark(id, "decode_end");
        long a3 = GC.GetAllocatedBytesForCurrentThread();
        Dictionary<string, long> c2 = Census(model), s2 = Syncs();
        return ((t1 - t0) * 1000.0 / Stopwatch.Frequency, itl, a1 - a0, a3 - a2, Delta(c0, c1), Delta(c1, c2), Delta(s0, s1), Delta(s1, s2));
    }
    finally
    {
        if (!plain) unified.ReleaseSequenceState(id);
    }
}

// MARK lines: the request phases' wall clock (UTC ns since the epoch), so a profiler's trace (nsys's session start is UTC too)
// can be cut into the prompt step and the decode steps.
void Mark(string id, string phase)
    => Console.WriteLine(string.Create(inv, $"MARK {id} {phase} {(DateTime.UtcNow - DateTime.UnixEpoch).Ticks * 100L}"));

var warm = Stopwatch.StartNew();
Request("warm", Prompt(warmPrompt, -1), 8);
Console.WriteLine(string.Create(inv, $"INFO warm-up ({warmPrompt} prompt tokens, 8 decode steps) in {warm.Elapsed.TotalSeconds:F1} s"));

var ttft = new List<double>();
var itlMedian = new List<double>();
var itlMean = new List<double>();
var decodeTps = new List<double>();
for (int r = 0; r < repeats; r++)
{
    var x = Request($"r{r}", Prompt(promptTokens, r), decodeSteps);
    List<double> sorted = x.ItlMs.OrderBy(v => v).ToList();
    double median = Percentile(sorted, 0.5), p90 = Percentile(sorted, 0.9), mean = x.ItlMs.Count > 0 ? x.ItlMs.Average() : 0;
    ttft.Add(x.TtftMs);
    itlMedian.Add(median);
    itlMean.Add(mean);
    decodeTps.Add(mean > 0 ? 1000.0 / mean : 0);
    Console.WriteLine(string.Create(inv, $"REPEAT {r} ttft_ms={x.TtftMs:F2} itl_median_ms={median:F3} itl_p90_ms={p90:F3} itl_mean_ms={mean:F3} ") +
        string.Create(inv, $"decode_tok_s={(mean > 0 ? 1000.0 / mean : 0):F1} prompt_alloc_kb={x.PromptAlloc / 1024.0:F1} ") +
        string.Create(inv, $"decode_alloc_kb_per_step={(decodeSteps > 0 ? x.DecodeAlloc / 1024.0 / decodeSteps : 0):F2}"));
    Console.WriteLine($"CENSUS {r} prompt {Format(x.PromptCensus, 1)}");
    Console.WriteLine($"CENSUS {r} decode {Format(x.DecodeCensus, Math.Max(1, decodeSteps))}");
    if (x.PromptSyncs.Count > 0 || x.DecodeSyncs.Count > 0)
    {
        Console.WriteLine($"SYNCS {r} prompt {Format(x.PromptSyncs, 1)}");
        Console.WriteLine($"SYNCS {r} decode {Format(x.DecodeSyncs, Math.Max(1, decodeSteps))}");
    }
}
Result("ttft_ms", ttft);
Result("itl_median_ms", itlMedian);
Result("itl_mean_ms", itlMean);
Result("decode_tok_s", decodeTps);
return 0;

void Result(string name, List<double> values)
{
    List<double> s = values.OrderBy(v => v).ToList();
    Console.WriteLine(string.Create(inv, $"RESULT {name} {Percentile(s, 0.5):F3} {s[0]:F3} {s[^1]:F3}"));
}

static double Percentile(List<double> sorted, double q)
{
    if (sorted.Count == 0) return 0;
    double at = q * (sorted.Count - 1);
    int lo = (int)Math.Floor(at), hi = (int)Math.Ceiling(at);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
}

static int ArgMax(float[] row)
{
    int best = 0;
    for (int i = 1; i < row.Length; i++) if (row[i] > row[best]) best = i;
    return best;
}

static Dictionary<string, long> Delta(Dictionary<string, long> before, Dictionary<string, long> after)
{
    var d = new Dictionary<string, long>(StringComparer.Ordinal);
    foreach ((string key, long value) in after)
        d[key] = key.EndsWith("RowsMin", StringComparison.Ordinal) || key.EndsWith("RowsMax", StringComparison.Ordinal)
            ? value : value - before.GetValueOrDefault(key);
    return d;
}

static string Format(Dictionary<string, long> counters, int per)
{
    var inv = CultureInfo.InvariantCulture;
    return string.Join(" ", counters.Where(kv => kv.Value != 0).OrderBy(kv => kv.Key, StringComparer.Ordinal)
        .Select(kv => per == 1 ? $"{kv.Key}={kv.Value}" : string.Create(inv, $"{kv.Key}={kv.Value / (double)per:0.###}")));
}

// The model's step census (StandardDecoderModel.Census, internal) and its graph counters, by reflection: every long field,
// a struct field's long fields under its name.
static Dictionary<string, long> Census(object model)
{
    const BindingFlags any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
    var result = new Dictionary<string, long>(StringComparer.Ordinal);
    object census = model.GetType().GetProperty("Census", any)?.GetValue(model);
    if (census != null)
        foreach (FieldInfo f in census.GetType().GetFields(BindingFlags.Instance | BindingFlags.Public))
        {
            object value = f.GetValue(census);
            if (value is long l) result[f.Name] = l;
            else if (value != null && f.FieldType.IsValueType && !f.FieldType.IsPrimitive)
                foreach (FieldInfo g in f.FieldType.GetFields(BindingFlags.Instance | BindingFlags.Public))
                    if (g.GetValue(value) is long m) result[$"{f.Name}.{g.Name}"] = m;
        }
    foreach (string name in new[] { "GraphRuns", "GraphBuilds", "GraphReplays", "DecodeRecordings", "RecordedDecodeReplays", "DecodeAdvances", "PipelinedWavefronts" })
        if (model.GetType().GetProperty(name, any)?.GetValue(model) is int i) result[name] = i;
    return result;
}

static int Counter(object model, string name)
    => model.GetType().GetProperty(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)?.GetValue(model) is int i ? i : 0;

// CudaProfileCounters' host<->device syncs by kind (TS_CUDA_PROFILE=1), by reflection; empty without the profiler.
static Dictionary<string, long> Syncs()
{
    var result = new Dictionary<string, long>(StringComparer.Ordinal);
    Type counters = Type.GetType("TensorSharp.Cuda.CudaProfileCounters, TensorSharp.Backends.Cuda");
    if (counters?.GetField("Enabled", BindingFlags.Static | BindingFlags.NonPublic)?.GetValue(null) is not true) return result;
    if (counters.GetField("Syncs", BindingFlags.Static | BindingFlags.NonPublic)?.GetValue(null) is not IDictionary syncs) return result;
    foreach (DictionaryEntry e in syncs)
        if (e.Value?.GetType().GetField("Count")?.GetValue(e.Value) is long count) result[(string)e.Key] = count;
    return result;
}
