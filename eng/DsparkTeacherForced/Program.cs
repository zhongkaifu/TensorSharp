// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Teacher-forced block speculation over fixed texts, with each step's cost: a block drafter's acceptance and per-step costs
// measured over the SAME text in two engines (a legacy model and the runtime's), so neither engine's own greedy text decides
// how predictable its answer was.
//
// Each case's continuation is forced: the speculation loop runs as the serving engine runs it (drafter, verify window,
// commit, rewind), but every row draws the text's next token in place of the target's argmax, so the kept rows, the trunk's
// caches and the drafter's context are the text's in both engines. Per step: the drafts proposed (the server's confidence
// gate), how many equal the text (acceptance), whether the target's own argmax agrees with the text on each drawn row, and
// the step's costs (draft, the verify forward of 1 + k rows, its commit), plus a teacher-forced plain decode of the text for
// reference.
//
// The step runs on the path the engine's server runs for one request:
//   - a model that verifies on its unified per-request slots (IBatchedSpeculativeTarget: the runtime's StandardDecoderModel)
//     through those slots, as the engine's batched speculative step does for a lone request (draft, verify window with the
//     anchor alone when nothing is drafted, commit);
//   - any other model through SpeculativeExecution.DecodeStep on the linear trunk (the legacy server's "trunk=linear").
// --linear forces the second for a model that has both.
//
// usage: DsparkTeacherForced MODEL DRAFTER BACKEND CASES OUT [--runtime] [--linear] [--passes 2] [--gate 0.35]
//                            [--max-draft 5] [--no-plain] [--concurrent 2]
//   CASES: [{"name", "prompt" (raw text incl. special tokens), "text" (the continuation to force)}], or "prompt_ids" and
//   "text_ids" (token ids) in place of the texts
//   BACKEND: ggml_cuda | ggml_vulkan | ggml_cpu | ggml_metal | cuda | cpu | mlx. Layer split from TENSORSHARP_LAYER_SPLIT_DEGREE,
//   host experts from TS_N_CPU_MOE (MoeCpuOffloadConfig). --runtime loads DeepSeek's runtime family (CreateRuntimeModel);
//   otherwise ModelBase.Create. Every pass runs every case; the last pass's times are the ones to read (the first builds
//   and records the graphs), and each pass's acceptance must be the same (a determinism check). --concurrent 2 (the unified-slot
//   path only) adds a pass of the cases two at a time, each step verifying both requests' windows in one forward as the engine
//   does (its per-step costs and peak memory: "concurrent" in the output).
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

if (args.Length < 5)
{
    Console.Error.WriteLine("usage: DsparkTeacherForced MODEL DRAFTER BACKEND CASES OUT [--runtime] [--linear] [--passes 2] [--gate 0.35] [--max-draft 5] [--no-plain] [--concurrent 2]");
    return 2;
}
string modelPath = args[0], drafterPath = args[1], backendName = args[2], casesPath = args[3], outPath = Path.GetFullPath(args[4]);
string? Opt(string n) { int a = Array.IndexOf(args, n); return a < 0 || a + 1 >= args.Length ? null : args[a + 1]; }
int passes = int.Parse(Opt("--passes") ?? "2", CultureInfo.InvariantCulture);
float gate = float.Parse(Opt("--gate") ?? "0.35", CultureInfo.InvariantCulture);
int maxDraft = int.Parse(Opt("--max-draft") ?? "5", CultureInfo.InvariantCulture);
bool plainPass = !args.Contains("--no-plain");
Gate.Value = gate;
Gate.MaxDraft = maxDraft;
BackendType backend = backendName switch
{
    "ggml_cuda" => BackendType.GgmlCuda, "ggml_vulkan" => BackendType.GgmlVulkan, "ggml_cpu" => BackendType.GgmlCpu,
    "ggml_metal" => BackendType.GgmlMetal, "cuda" => BackendType.Cuda, "cpu" => BackendType.Cpu, "mlx" => BackendType.Mlx,
    _ => throw new ArgumentException("unknown backend " + backendName),
};
int split = int.TryParse(Environment.GetEnvironmentVariable("TENSORSHARP_LAYER_SPLIT_DEGREE"), out int ls) && ls > 1 ? ls : 1;
KvCacheDtypeConfig.ConfigureFromEnvironment();
MoeCpuOffloadConfig.ConfigureFromEnvironment();

var loadSw = Stopwatch.StartNew();
using ModelBase model = args.Contains("--runtime") ? CreateRuntime(modelPath, backend, split, drafterPath)
    : ModelBase.Create(modelPath, backend, 1, null, drafterPath, split);
loadSw.Stop();
var spec = (ISpeculativeModel)model;
if (spec.DraftHeadKind != DraftHeadKind.Block || spec.SpeculationRefusal != null)
    throw new InvalidOperationException($"no block drafter: kind {spec.DraftHeadKind}, refusal {spec.SpeculationRefusal}");
bool fused = !args.Contains("--linear") && model is IBatchedSpeculativeTarget && model is IUnifiedBatchModel { SupportsUnifiedBatching: true };
Console.WriteLine($"[dstf] loaded in {loadSw.Elapsed.TotalSeconds:F1}s {model.Config.Architecture} {backendName} split {split} " +
    $"block {spec.DraftBlockSize} path {(fused ? "fused (unified slots)" : "linear (DecodeStep)")}");

var cases = JsonSerializer.Deserialize<List<JsonElement>>(File.ReadAllText(casesPath))!;
var output = new Dictionary<string, object>
{
    ["model"] = Path.GetFileName(modelPath), ["drafter"] = Path.GetFileName(drafterPath), ["backend"] = backendName,
    ["layer_split"] = split, ["n_cpu_moe"] = Environment.GetEnvironmentVariable("TS_N_CPU_MOE") ?? "", ["runtime"] = args.Contains("--runtime"),
    ["path"] = fused ? "fused" : "linear", ["gate"] = gate, ["max_draft"] = maxDraft, ["load_seconds"] = loadSw.Elapsed.TotalSeconds,
};
var passResults = new List<object>();
output["passes"] = passResults;
int seq = 0;
var cased = new List<(string Name, int[] Prompt, int[] Text, bool PrefixOk)>();
foreach (var c in cases)
{
    string name = c.GetProperty("name").GetString()!;
    int[] prompt, text;
    bool prefixOk = true;
    if (c.TryGetProperty("prompt_ids", out JsonElement pi) && c.TryGetProperty("text_ids", out JsonElement ti))
    {
        prompt = pi.EnumerateArray().Select(e => e.GetInt32()).ToArray();
        text = ti.EnumerateArray().Select(e => e.GetInt32()).ToArray();
    }
    else
    {
        string promptText = c.GetProperty("prompt").GetString()!, forced = c.GetProperty("text").GetString()!;
        prompt = model.Tokenizer.Encode(promptText, addSpecial: false).ToArray();
        int[] all = model.Tokenizer.Encode(promptText + forced, addSpecial: false).ToArray();
        prefixOk = all.Length > prompt.Length && all.AsSpan(0, prompt.Length).SequenceEqual(prompt);
        text = prefixOk ? all[prompt.Length..] : model.Tokenizer.Encode(forced, addSpecial: false).ToArray();
    }
    if (prompt.Length == 0 || text.Length < 2)
        throw new InvalidDataException($"case {name}: {prompt.Length} prompt and {text.Length} text tokens");
    cased.Add((name, prompt, text, prefixOk));
}
for (int pass = 1; pass <= passes; pass++)
{
    var caseResults = new List<object>();
    passResults.Add(new { pass, cases = caseResults });
    foreach (var (name, prompt, text, prefixOk) in cased)
    {
        var sw = Stopwatch.StartNew();
        CaseRun run = fused ? RunFused(model, prompt, text, $"dstf{seq++}") : RunLinear(model, prompt, text);
        int plainDisagrees = -1;
        double[]? plainMs = plainPass ? PlainDecode(model, prompt, text, fused, $"dstf{seq++}", out plainDisagrees) : null;
        sw.Stop();
        run.PlainDisagrees = plainDisagrees;
        caseResults.Add(Summarize(name, prompt, text, prefixOk, run, plainMs, sw.Elapsed.TotalSeconds));
        File.WriteAllText(outPath, JsonSerializer.Serialize(output, JsonOut.Options));
        Console.WriteLine($"[dstf] pass {pass} {name}: {text.Length} tokens, drafted {run.Drafted} accepted {run.Accepted} " +
            $"({(run.Drafted > 0 ? (double)run.Accepted / run.Drafted : 0):F3}), verify steps {run.Steps.Count(s => s.K > 0)}, " +
            $"plain steps {run.Steps.Count(s => s.K == 0)}, target != text on {run.TargetDisagrees} rows (plain decode {run.PlainDisagrees}), graph builds " +
            $"{run.Steps.Sum(s => Math.Max(0, s.Builds))} (cached {run.Cached} = stage:count {run.CachedByStage}; first builds {run.Steps.Sum(s => Math.Max(0, s.Novel))}, " +
            $"again {run.Steps.Sum(s => Math.Max(0, s.Again))}, cache clears {run.Clears} + {run.ClearsBefore} before the request)");
    }
}
int concurrent = int.Parse(Opt("--concurrent") ?? "1", CultureInfo.InvariantCulture);
if (concurrent == 2 && fused)
{
    // Two requests at once, in pairs of the cases (the last one with the first when their number is odd).
    Console.WriteLine($"[dstf] concurrent pass starts at {DateTimeOffset.UtcNow.ToUnixTimeSeconds()} (unix seconds)");
    var pairResults = new List<object>();
    output["concurrent"] = pairResults;
    for (int i = 0; i < cased.Count; i += 2)
    {
        var a = cased[i];
        var b = cased[(i + 1) % cased.Count];
        CaseRun[] runs;
        try
        {
            runs = RunFusedTogether(model, new[] { a.Prompt, b.Prompt }, new[] { a.Text, b.Text }, new[] { $"dstf{seq++}", $"dstf{seq++}" });
        }
        catch (SequenceSlotUnavailableException e)
        {
            // The engine would hold the second request until the first finished: two at once do not fit this placement.
            pairResults.Add(new { pair = $"{a.Name}+{b.Name}", refused = e.Message });
            File.WriteAllText(outPath, JsonSerializer.Serialize(output, JsonOut.Options));
            Console.WriteLine($"[dstf] concurrent {a.Name}+{b.Name}: no slot for the second request ({e.Message})");
            continue;
        }
        pairResults.Add(new { pair = $"{a.Name}+{b.Name}", requests = new[] { Summarize(a.Name, a.Prompt, a.Text, a.PrefixOk, runs[0], null, 0),
            Summarize(b.Name, b.Prompt, b.Text, b.PrefixOk, runs[1], null, 0) } });
        File.WriteAllText(outPath, JsonSerializer.Serialize(output, JsonOut.Options));
        Console.WriteLine($"[dstf] concurrent {a.Name}+{b.Name}: accepted {runs[0].Accepted}/{runs[0].Drafted} and {runs[1].Accepted}/{runs[1].Drafted}, " +
            $"steps {runs[0].Steps.Count}, graph builds {runs[0].Steps.Sum(s => Math.Max(0, s.Builds))}");
    }
}
output["complete"] = true;
File.WriteAllText(outPath, JsonSerializer.Serialize(output, JsonOut.Options));
return 0;

static ModelBase CreateRuntime(string path, BackendType backend, int split, string drafter)
{
    string arch;
    using (var g = new GgufFile(path)) arch = g.GetString("general.architecture") ?? "deepseek4";
    string family = arch == "deepseek41" ? "DeepSeek41Architecture" : "DeepSeek4Architecture";
    var type = typeof(ModelBase).Assembly.GetType("TensorSharp.Models." + family, throwOnError: true)!;
    var create = type.GetMethod("CreateRuntimeModel", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic
        | System.Reflection.BindingFlags.Public) ?? throw new MissingMethodException(family + ".CreateRuntimeModel");
    var parameters = create.GetParameters();
    var values = new object?[parameters.Length];
    values[0] = path;
    values[1] = backend;
    for (int i = 2; i < values.Length; i++)
        values[i] = parameters[i].Name switch
        {
            "layerSplitDegree" => split,
            "draftModelPath" => drafter,
            _ => parameters[i].HasDefaultValue ? parameters[i].DefaultValue : null,
        };
    return (ModelBase)create.Invoke(null, values)!;
}

static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;

// The runtime decoder's graph counters (internal: read by reflection; absent on a legacy model): graphs built (traced and
// compiled) and replayed so far, and the compiled graphs it keeps.
static (int Builds, int Replays, int Cached) Graphs(ModelBase model)
{
    var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public;
    int Prop(string name) => model.GetType().GetProperty(name, flags)?.GetValue(model) is int v ? v : -1;
    int cached = -1;
    for (Type? t = model.GetType(); t != null && cached < 0; t = t.BaseType)
        if (t.GetField("_graphCache", flags)?.GetValue(model) is System.Collections.ICollection c) cached = c.Count;
    return (Prop("GraphBuilds"), Prop("GraphReplays"), cached);
}

// Which graphs came into the runtime decoder's cache since the last look: built for the first time in this process (a
// signature never cached before) or built again (cached before, then evicted by the cache's bound or dropped by a clear of
// the whole cache), and the clears in between (ClearGraphCache bumps _graphEpoch). Read by reflection; -1 on a legacy model.
static (int Novel, int Again, int Clears) ObserveGraphKeys(ModelBase model)
{
    var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public;
    System.Collections.IDictionary? cache = null;
    long epoch = -1;
    for (Type? t = model.GetType(); t != null; t = t.BaseType)
    {
        cache ??= t.GetField("_graphCache", flags)?.GetValue(model) as System.Collections.IDictionary;
        if (t.GetField("_graphEpoch", flags)?.GetValue(model) is long e) epoch = e;
    }
    if (cache == null) return (-1, -1, -1);
    var now = new HashSet<(ulong, ulong)>();
    foreach (object key in cache.Keys) now.Add(((ulong, ulong))key);
    int novel = 0, again = 0;
    foreach (var key in now)
        if (!GraphKeys.Last.Contains(key))
        {
            if (GraphKeys.Seen.Add(key)) novel++;
            else again++;
        }
    int clears = GraphKeys.Epoch < 0 || epoch < 0 ? 0 : (int)(epoch - GraphKeys.Epoch);
    GraphKeys.Last = now;
    GraphKeys.Epoch = epoch;
    return (novel, again, clears);
}

static int ArgMax(float[] logits, int vocab)
{
    int best = 0;
    for (int v = 1; v < vocab; v++)
        if (logits[v] > logits[best]) best = v;
    return best;
}

// One request's teacher-forced speculation on the engine's unified-slot path (BatchExecutor.TryBatchedSpeculativeDecode for a
// lone request): the prompt through the slot with the drafter following it, then per step the draft, the verify window
// (the anchor alone when nothing is drafted), the commit of the anchor and the drafts equal to the text.
static CaseRun RunFused(ModelBase model, int[] prompt, int[] text, string id)
{
    var spec = (ISpeculativeModel)model;
    var batched = (IBatchedSpeculativeTarget)model;
    var unified = (IUnifiedBatchModel)model;
    int vocab = model.Config.VocabSize;
    var run = new CaseRun();
    var speculator = new BlockDraftSpeculator(spec, spec.DraftBlockSize, Gate.MaxDraft) { MinDraftProb = Gate.Value };
    using var exec = new SpeculativeExecution(spec, speculator) { AdaptiveSpeculation = false };
    // Clears since the last request's last step (its release, the plain decode pass between): S8's per-request reset question.
    run.ClearsBefore = Math.Max(0, ObserveGraphKeys(model).Clears);
    try
    {
        unified.EnsureSequenceSlot(id, prompt.Length + text.Length + 2 * spec.DraftBlockSize + 8);
        exec.SeedCommitted(Array.Empty<int>());
        spec.FollowPlainPrompt(id, prompt.Length);
        var last = new float[1][] { new float[vocab] };
        long t0 = Stopwatch.GetTimestamp();
        if (!unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, last))
            throw new InvalidOperationException("the prompt's unified step declined");
        run.PrefillMs = Ms(Stopwatch.GetTimestamp() - t0);
        // The holder's tokens before the first draft (the engine's TryGetFusedSpecContext over the plain prompt).
        exec.CatchUp(prompt, 0);
        run.TargetDisagrees += ArgMax(last[0], vocab) != text[0] ? 1 : 0;

        int feat = spec.SpecFeatureSize;
        var drafts = new List<int>();
        int anchor = text[0], position = prompt.Length, at = 1;
        while (at < text.Length)
        {
            // Every row drawn is a text row: the window's last row draws text[at + k].
            int kMax = Math.Min(Gate.MaxDraft, text.Length - at - 1);
            var step = new Step { Position = position };
            run.Clears += Math.Max(0, ObserveGraphKeys(model).Clears);
            var g0 = Graphs(model);
            using (batched.BeginBatchedSpeculation())
            {
                batched.BindDraftState(id);
                long d0 = Stopwatch.GetTimestamp();
                exec.ProposeForBatch(anchor, position, kMax, drafts);
                long d1 = Stopwatch.GetTimestamp();
                int k = drafts.Count, window = 1 + k;
                var tokens = new int[window];
                tokens[0] = anchor;
                for (int i = 0; i < k; i++) tokens[i + 1] = drafts[i];
                float[]? features = batched.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)window * feat];
                var drawn = new int[window];
                if (!batched.TryBatchedSpecVerify(new[] { id }, new[] { position }, window, tokens, drawn, features!))
                    throw new InvalidOperationException($"the verify of {window} rows at {position} declined");
                long v1 = Stopwatch.GetTimestamp();
                int m = 0;
                while (m < k && drafts[m] == text[at + m]) m++;
                for (int r = 0; r <= m; r++)
                    if (drawn[r] != text[at + r]) run.TargetDisagrees++;
                batched.CommitBatchedSpecVerify(new[] { id }, new[] { position }, new[] { m + 1 });
                batched.BindDraftState(id);
                exec.CommitBatch(anchor, position, drafts, m, features, 0, v1 - d1, 0);
                long c1 = Stopwatch.GetTimestamp();
                step.K = k;
                step.Accepted = m;
                step.Drafts = drafts.ToArray();
                step.DraftMs = Ms(d1 - d0);
                step.ForwardMs = Ms(v1 - d1);
                step.CommitMs = Ms(c1 - v1);
                step.TotalMs = Ms(c1 - d0);
                run.Drafted += k;
                run.Accepted += m;
                anchor = text[at + m];
                position += m + 1;
                at += m + 1;
            }
            var g1 = Graphs(model);
            step.Builds = g1.Builds - g0.Builds;
            step.Replays = g1.Replays - g0.Replays;
            (step.Novel, step.Again, step.Clears) = ObserveGraphKeys(model);
            run.Clears += Math.Max(0, step.Clears);
            run.Cached = g1.Cached;
            run.Steps.Add(step);
        }
        run.CachedByStage = GraphKeys.ByStage(model);
    }
    finally
    {
        batched.ReleaseDraftState(id);
        unified.ReleaseSequenceState(id);
    }
    return run;
}

// Several requests' teacher-forced speculation at once on the unified-slot path (BatchExecutor.TryBatchedSpeculativeDecode):
// each request drafts its block over its own drafter state, one forward verifies every window (1 + the longest draft rows a
// request, a shorter window padded with its last token), and each request keeps its anchor and the drafts equal to its text.
// A request whose text ends leaves; the rest go on. Each request's steps carry the shared step's costs.
static CaseRun[] RunFusedTogether(ModelBase model, int[][] prompts, int[][] texts, string[] ids)
{
    var spec = (ISpeculativeModel)model;
    var batched = (IBatchedSpeculativeTarget)model;
    var unified = (IUnifiedBatchModel)model;
    int n = ids.Length, vocab = model.Config.VocabSize, feat = spec.SpecFeatureSize;
    var runs = new CaseRun[n];
    var execs = new SpeculativeExecution[n];
    var anchors = new int[n];
    var positions = new int[n];
    var at = new int[n];
    try
    {
        for (int r = 0; r < n; r++)
        {
            runs[r] = new CaseRun();
            execs[r] = new SpeculativeExecution(spec, new BlockDraftSpeculator(spec, spec.DraftBlockSize, Gate.MaxDraft) { MinDraftProb = Gate.Value })
                { AdaptiveSpeculation = false };
            unified.EnsureSequenceSlot(ids[r], prompts[r].Length + texts[r].Length + 2 * spec.DraftBlockSize + 8);
            execs[r].SeedCommitted(Array.Empty<int>());
            spec.FollowPlainPrompt(ids[r], prompts[r].Length);
            var last = new float[1][] { new float[vocab] };
            if (!unified.TryForwardUnified(new[] { ids[r] }, new[] { prompts[r] }, new[] { 0 }, last))
                throw new InvalidOperationException("the prompt's unified step declined");
            execs[r].CatchUp(prompts[r], 0);
            anchors[r] = texts[r][0];
            positions[r] = prompts[r].Length;
            at[r] = 1;
        }
        var drafts = Enumerable.Range(0, n).Select(_ => new List<int>()).ToArray();
        while (true)
        {
            int[] live = Enumerable.Range(0, n).Where(r => at[r] < texts[r].Length).ToArray();
            if (live.Length == 0) break;
            int builds0 = Graphs(model).Builds;
            using (batched.BeginBatchedSpeculation())
            {
                long d0 = Stopwatch.GetTimestamp();
                foreach (int r in live)
                {
                    batched.BindDraftState(ids[r]);
                    execs[r].ProposeForBatch(anchors[r], positions[r], Math.Min(Gate.MaxDraft, texts[r].Length - at[r] - 1), drafts[r]);
                }
                long d1 = Stopwatch.GetTimestamp();
                int window = 1 + live.Max(r => drafts[r].Count);
                var tokens = new int[live.Length * window];
                for (int j = 0; j < live.Length; j++)
                {
                    int r = live[j], lastToken = anchors[r];
                    for (int t = 0; t < window; t++)
                    {
                        if (t == 0) tokens[j * window] = anchors[r];
                        else if (t - 1 < drafts[r].Count) lastToken = tokens[j * window + t] = drafts[r][t - 1];
                        else tokens[j * window + t] = lastToken;
                    }
                }
                float[]? features = batched.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)live.Length * window * feat];
                var drawn = new int[live.Length * window];
                string[] liveIds = live.Select(r => ids[r]).ToArray();
                int[] livePositions = live.Select(r => positions[r]).ToArray();
                if (!batched.TryBatchedSpecVerify(liveIds, livePositions, window, tokens, drawn, features!))
                    throw new InvalidOperationException($"the verify of {live.Length} x {window} rows declined");
                long v1 = Stopwatch.GetTimestamp();
                var kept = new int[live.Length];
                var accepted = new int[live.Length];
                for (int j = 0; j < live.Length; j++)
                {
                    int r = live[j], m = 0;
                    while (m < drafts[r].Count && drafts[r][m] == texts[r][at[r] + m]) m++;
                    for (int row = 0; row <= m; row++)
                        if (drawn[j * window + row] != texts[r][at[r] + row]) runs[r].TargetDisagrees++;
                    accepted[j] = m;
                    kept[j] = m + 1;
                }
                batched.CommitBatchedSpecVerify(liveIds, livePositions, kept);
                for (int j = 0; j < live.Length; j++)
                {
                    int r = live[j];
                    batched.BindDraftState(ids[r]);
                    execs[r].CommitBatch(anchors[r], positions[r], drafts[r], accepted[j], features, (long)j * window * feat, (v1 - d1) / live.Length, 0);
                }
                long c1 = Stopwatch.GetTimestamp();
                int builds = Graphs(model).Builds - builds0;
                for (int j = 0; j < live.Length; j++)
                {
                    int r = live[j], m = accepted[j];
                    runs[r].Steps.Add(new Step
                    {
                        Position = positions[r], K = drafts[r].Count, Accepted = m, Drafts = drafts[r].ToArray(), DraftMs = Ms(d1 - d0),
                        ForwardMs = Ms(v1 - d1), CommitMs = Ms(c1 - v1), TotalMs = Ms(c1 - d0), Builds = builds,
                    });
                    runs[r].Drafted += drafts[r].Count;
                    runs[r].Accepted += m;
                    anchors[r] = texts[r][at[r] + m];
                    positions[r] += m + 1;
                    at[r] += m + 1;
                }
            }
        }
    }
    finally
    {
        for (int r = 0; r < n; r++)
        {
            execs[r]?.Dispose();
            batched.ReleaseDraftState(ids[r]);
            unified.ReleaseSequenceState(ids[r]);
        }
    }
    return runs;
}

// One request's teacher-forced speculation through SpeculativeExecution.DecodeStep on the linear trunk (the legacy server's
// path), with the trunk's and the drafter's calls timed.
static CaseRun RunLinear(ModelBase model, int[] prompt, int[] text)
{
    var spec = (ISpeculativeModel)model;
    int vocab = model.Config.VocabSize;
    var run = new CaseRun();
    var trunk = new TimedTrunk(new LinearSpecTrunk(spec));
    var speculator = new TimedSpeculator(new BlockDraftSpeculator(spec, spec.DraftBlockSize, Gate.MaxDraft) { MinDraftProb = Gate.Value });
    using var exec = new SpeculativeExecution(spec, speculator, trunk) { AdaptiveSpeculation = false };
    model.ResetKVCache();
    exec.Reset();
    int chunk = exec.PrefillSelfCatchUp ? prompt.Length : Math.Max(1, spec.SpecPrefillChunkSize > 0 ? spec.SpecPrefillChunkSize : prompt.Length);
    long t0 = Stopwatch.GetTimestamp();
    float[] logits = null!;
    for (int off = 0; off < prompt.Length; off += chunk)
    {
        int n = Math.Min(chunk, prompt.Length - off);
        logits = exec.PrefillStep(prompt[off..(off + n)], off, prompt.Length);
    }
    run.PrefillMs = Ms(Stopwatch.GetTimestamp() - t0);
    run.TargetDisagrees += ArgMax(logits, vocab) != text[0] ? 1 : 0;
    int anchor = text[0], position = prompt.Length, at = 1;
    while (at < text.Length)
    {
        int kMax = Math.Min(Gate.MaxDraft, text.Length - at - 1);
        int row = 0;
        int baseAt = at;
        int Draw(float[] rowLogits)
        {
            int forced = text[baseAt + row];
            if (ArgMax(rowLogits, vocab) != forced) run.TargetDisagrees++;
            row++;
            return forced;
        }
        trunk.Clear();
        speculator.Clear();
        var g0 = Graphs(model);
        long s0 = Stopwatch.GetTimestamp();
        SpeculativeStepOutcome outcome = exec.DecodeStep(anchor, position, kMax, Draw);
        long s1 = Stopwatch.GetTimestamp();
        var step = new Step
        {
            Position = position, K = speculator.LastProposed, Drafts = speculator.LastDrafts, DraftMs = speculator.ProposeMs,
            ForwardMs = trunk.ForwardMs, CommitMs = trunk.RewindMs + speculator.CommitMs, TotalMs = Ms(s1 - s0),
        };
        int m;
        if (outcome.UsedSpeculation)
        {
            m = outcome.AcceptedCount;
        }
        else
        {
            // A plain step: its logits are the anchor's row; the next token is the text's.
            m = 0;
            if (ArgMax(outcome.NextLogits!, vocab) != text[at]) run.TargetDisagrees++;
        }
        var g1 = Graphs(model);
        step.Builds = g1.Builds - g0.Builds;
        step.Replays = g1.Replays - g0.Replays;
        run.Cached = g1.Cached;
        step.Accepted = m;
        run.Drafted += step.K;
        run.Accepted += m;
        run.Steps.Add(step);
        anchor = text[at + m];
        position += m + 1;
        at += m + 1;
    }
    return run;
}

// The text decoded plainly one token a step (no drafter), teacher-forced: each step's time. The runtime's lone request runs
// its unified slot step (the server's plain decode); a model without one runs Forward.
static double[] PlainDecode(ModelBase model, int[] prompt, int[] text, bool fused, string id, out int disagrees)
{
    var times = new List<double>();
    int vocab = model.Config.VocabSize;
    disagrees = 0;
    if (fused)
    {
        var unified = (IUnifiedBatchModel)model;
        try
        {
            unified.EnsureSequenceSlot(id, prompt.Length + text.Length + 8);
            var last = new float[1][] { new float[vocab] };
            if (!unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, last)) throw new InvalidOperationException("plain prompt declined");
            disagrees += ArgMax(last[0], vocab) != text[0] ? 1 : 0;
            for (int i = 0; i + 1 < text.Length; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                if (!unified.TryForwardUnified(new[] { id }, new[] { new[] { text[i] } }, new[] { prompt.Length + i }, last))
                    throw new InvalidOperationException("plain decode declined");
                times.Add(Ms(Stopwatch.GetTimestamp() - t0));
                disagrees += ArgMax(last[0], vocab) != text[i + 1] ? 1 : 0;
            }
        }
        finally
        {
            unified.ReleaseSequenceState(id);
        }
        return times.ToArray();
    }
    model.ResetKVCache();
    disagrees += ArgMax(model.ForwardPrompt(prompt), vocab) != text[0] ? 1 : 0;
    for (int i = 0; i + 1 < text.Length; i++)
    {
        long t0 = Stopwatch.GetTimestamp();
        float[] logits = model.Forward(new[] { text[i] });
        times.Add(Ms(Stopwatch.GetTimestamp() - t0));
        disagrees += ArgMax(logits, vocab) != text[i + 1] ? 1 : 0;
    }
    return times.ToArray();
}

static object Summarize(string name, int[] prompt, int[] text, bool prefixOk, CaseRun run, double[]? plainMs, double seconds)
{
    static double Median(IEnumerable<double> xs)
    {
        var a = xs.OrderBy(x => x).ToArray();
        return a.Length == 0 ? double.NaN : a.Length % 2 == 1 ? a[a.Length / 2] : (a[a.Length / 2 - 1] + a[a.Length / 2]) / 2;
    }
    // Past the first quarter of the text: the first steps record graphs (a pass of their own covers that too).
    var steady = run.Steps.Where(s => s.Position >= prompt.Length + 8).ToList();
    var byWindow = steady.GroupBy(s => s.K).OrderBy(g => g.Key).Select(g => new
    {
        drafts = g.Key, rows = g.Key + 1, steps = g.Count(),
        forward_ms = Median(g.Select(s => s.ForwardMs)), commit_ms = Median(g.Select(s => s.CommitMs)),
        step_ms = Median(g.Select(s => s.ForwardMs + s.CommitMs)), draft_ms = Median(g.Select(s => s.DraftMs)),
        mean_step_ms = g.Average(s => s.ForwardMs + s.CommitMs), builds = g.Sum(s => Math.Max(0, s.Builds)),
        steps_that_built = g.Count(s => s.Builds > 0),
    }).ToArray();
    return new
    {
        name, prompt_tokens = prompt.Length, text_tokens = text.Length, prefix_ok = prefixOk, seconds,
        drafted = run.Drafted, accepted = run.Accepted, acceptance = run.Drafted > 0 ? (double)run.Accepted / run.Drafted : 0,
        verify_steps = run.Steps.Count(s => s.K > 0), plain_steps = run.Steps.Count(s => s.K == 0),
        target_disagrees = run.TargetDisagrees, plain_target_disagrees = run.PlainDisagrees, prefill_ms = run.PrefillMs,
        draft_ms = Median(steady.Select(s => s.DraftMs)), mean_draft_ms = steady.Count > 0 ? steady.Average(s => s.DraftMs) : double.NaN,
        by_window = byWindow, graph_builds = run.Steps.Sum(s => Math.Max(0, s.Builds)), graphs_cached = run.Cached,
        graph_builds_first = run.Steps.Sum(s => Math.Max(0, s.Novel)), graph_builds_again = run.Steps.Sum(s => Math.Max(0, s.Again)),
        graph_cache_clears = run.Clears, graph_cache_clears_before = run.ClearsBefore,
        graphs_cached_by_stage = run.CachedByStage,
        plain_decode_ms = plainMs == null ? double.NaN : Median(plainMs.Skip(8)),
        steps = run.Steps.Select(s => new { p = s.Position, k = s.K, m = s.Accepted, d = s.Drafts, dms = Math.Round(s.DraftMs, 3),
            fms = Math.Round(s.ForwardMs, 3), cms = Math.Round(s.CommitMs, 3), tms = Math.Round(s.TotalMs, 3), b = s.Builds, r = s.Replays,
            nb = s.Novel, ab = s.Again, cl = s.Clears }).ToArray(),
    };
}

static class Gate
{
    public static float Value = 0.35f;
    public static int MaxDraft = 5;
}

// A median of no steps (a window width a request never took, the plain decode --no-plain skips) is NaN: written as null.
static class JsonOut
{
    public static readonly JsonSerializerOptions Options = new() { Converters = { new FiniteDoubles() } };

    sealed class FiniteDoubles : System.Text.Json.Serialization.JsonConverter<double>
    {
        public override double Read(ref Utf8JsonReader reader, Type type, JsonSerializerOptions options)
            => reader.TokenType == JsonTokenType.Null ? double.NaN : reader.GetDouble();

        public override void Write(Utf8JsonWriter writer, double value, JsonSerializerOptions options)
        {
            if (double.IsFinite(value)) writer.WriteNumberValue(value);
            else writer.WriteNullValue();
        }
    }
}

static class GraphKeys
{
    // The cached graphs a whole-layer stage keeps (CachedGraph.Stage), stage by stage: "64,8,64,64".
    public static string ByStage(ModelBase model)
    {
        var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public;
        for (Type? t = model.GetType(); t != null; t = t.BaseType)
            if (t.GetField("_graphCache", flags)?.GetValue(model) is System.Collections.IDictionary cache)
            {
                var counts = new SortedDictionary<int, int>();
                foreach (object entry in cache.Values)
                {
                    int stage = entry.GetType().GetProperty("Stage", flags)?.GetValue(entry) is int v ? v : -1;
                    counts[stage] = counts.GetValueOrDefault(stage) + 1;
                }
                return string.Join(",", counts.Select(kv => $"{kv.Key}:{kv.Value}"));
            }
        return "";
    }

    public static readonly HashSet<(ulong, ulong)> Seen = new();
    public static HashSet<(ulong, ulong)> Last = new();
    public static long Epoch = -1;
}

sealed class CaseRun
{
    public List<Step> Steps { get; } = new();
    public long Drafted, Accepted;
    public int TargetDisagrees, Cached = -1, PlainDisagrees = -1, Clears, ClearsBefore;
    public double PrefillMs;
    public string CachedByStage = "";
}

sealed class Step
{
    public int Position, K, Accepted, Builds, Replays, Novel = -1, Again = -1, Clears = -1;
    public int[] Drafts = Array.Empty<int>();
    public double DraftMs, ForwardMs, CommitMs, TotalMs;
}

/// <summary>The linear trunk with its forwards and rewinds timed (one DecodeStep's).</summary>
sealed class TimedTrunk(ISpecTrunk inner) : ISpecTrunk
{
    public double ForwardMs, RewindMs;

    public void Clear() => ForwardMs = RewindMs = 0;

    private static double Since(long t0) => (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;

    public void Forward(int[] tokens, float[]? hAllOut, float[] logitsOut, bool allLogitsRows)
    {
        long t0 = Stopwatch.GetTimestamp();
        inner.Forward(tokens, hAllOut, logitsOut, allLogitsRows);
        ForwardMs += Since(t0);
    }

    public void ForwardPrompt(int[] tokens, float[]? hAllOut, float[] logitsOut) => inner.ForwardPrompt(tokens, hAllOut, logitsOut);

    public bool TryForwardGreedyVerify(int[] tokens, float[]? hAllOut, int[] drawnOut)
    {
        long t0 = Stopwatch.GetTimestamp();
        bool ran = inner.TryForwardGreedyVerify(tokens, hAllOut, drawnOut);
        ForwardMs += Since(t0);
        return ran;
    }

    public void ForwardPlain(int token, float[] logitsOut, bool parked)
    {
        long t0 = Stopwatch.GetTimestamp();
        inner.ForwardPlain(token, logitsOut, parked);
        ForwardMs += Since(t0);
    }

    public bool HasCheapPlainStep => inner.HasCheapPlainStep;

    public void SnapshotRecurrentState() => inner.SnapshotRecurrentState();

    public void OnVerifyAccepted(int acceptedRows, int verifyRows) => inner.OnVerifyAccepted(acceptedRows, verifyRows);

    public void Rollback(int position)
    {
        long t0 = Stopwatch.GetTimestamp();
        inner.Rollback(position);
        RewindMs += Since(t0);
    }

    public bool TryCommitVerifiedPrefix(int newPosition)
    {
        long t0 = Stopwatch.GetTimestamp();
        bool done = inner.TryCommitVerifiedPrefix(newPosition);
        RewindMs += Since(t0);
        return done;
    }
}

/// <summary>A speculator with its proposals and commits (the drafter's catch-up) timed.</summary>
sealed class TimedSpeculator(ISpeculator inner) : ISpeculator
{
    public double ProposeMs, CommitMs;
    public int LastProposed;
    public int[] LastDrafts = Array.Empty<int>();

    public void Clear()
    {
        ProposeMs = CommitMs = 0;
        LastProposed = 0;
        LastDrafts = Array.Empty<int>();
    }

    private static double Since(long t0) => (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;

    public string Name => inner.Name;
    public string Describe() => inner.Describe();
    public int MaxDraftTokens => inner.MaxDraftTokens;
    public float MinDraftProb { get => inner.MinDraftProb; set => inner.MinDraftProb = value; }
    public float DefaultMinDraftProb => inner.DefaultMinDraftProb;
    public bool NeedsHiddenState => inner.NeedsHiddenState;
    public bool HandlesOwnPrefill => inner.HandlesOwnPrefill;
    public int PrefillContextRows => inner.PrefillContextRows;
    public bool ConditionsOnPrompt => inner.ConditionsOnPrompt;
    public bool CanArmAfterPrefixReuse => inner.CanArmAfterPrefixReuse;
    public bool TryTakeHeldCarry(int position, float[] carry) => inner.TryTakeHeldCarry(position, carry);

    public int Propose(in DraftContext ctx, List<int> draftOut)
    {
        long t0 = Stopwatch.GetTimestamp();
        int n = inner.Propose(ctx, draftOut);
        ProposeMs += Since(t0);
        LastProposed = draftOut.Count;
        LastDrafts = draftOut.ToArray();
        return n;
    }

    public void Commit(int[] tokens, float[]? hRows, int startPos)
    {
        long t0 = Stopwatch.GetTimestamp();
        inner.Commit(tokens, hRows, startPos);
        CommitMs += Since(t0);
    }

    public void Reset() => inner.Reset();
    public void Dispose() => inner.Dispose();
}
