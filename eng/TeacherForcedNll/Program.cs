// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
// Teacher-forced NLL over fixed text windows, through ModelBase only (any family, any backend), keeping
// every scored position: target NLL in double, the top-K ids and log-probabilities, so two runs (a frozen
// legacy and a candidate) can be compared chunk by chunk AND token by token without storing full logits.
// Protocol = benchmarks/ParityHarness --ppl ... prefill (llama-perplexity's: score the second half of each
// n_ctx window; the first ctx/2-1 tokens are one prompt forward, the rest one token at a time), but the
// per-chunk sums are printed at full precision (ParityHarness prints a 4-decimal running PPL).
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

if (args.Length < 4)
{
    Console.Error.WriteLine("usage: TeacherForcedNll MODEL BACKEND OUT_DIR TEXT_FILE [--ctx 4608] [--chunks 20] [--topk 10] [--first-chunk 0] [--no-prefill] [--bos]");
    Console.Error.WriteLine("       [--append] [--cases FILE [--block N]] [--window N [--keep K | --tree PERCENT]] [--prompt-products f16|int8]");
    Console.Error.WriteLine("  --bos: the first token of every window is replaced by BOS, as llama-perplexity does for a vocabulary that adds one.");
    Console.Error.WriteLine("  --window N: the scored half runs as a drafted reply's verify windows of N rows (every row scored); --keep K: each window");
    Console.Error.WriteLine("    keeps its first K rows and the next one starts after them, as when the drafts past them were refused.");
    Console.Error.WriteLine("  --tree PERCENT: the windows hold that share of other tokens, each following any row before it: the text's rows lie among them,");
    Console.Error.WriteLine("    as in a verify whose drafts branch, and are scored and kept (0: the same steps without branches).");
    Console.Error.WriteLine("  --prompt-products f16|int8: how the prompt forward rounds the rows of its quantized products on ggml_metal, as the CLI's flag does.");
    Console.Error.WriteLine("  BACKEND: ggml_cuda | ggml_vulkan | ggml_cpu | ggml_metal | cuda | cpu | mlx; layer split / TP from");
    Console.Error.WriteLine("  TENSORSHARP_LAYER_SPLIT_DEGREE / TENSORSHARP_TP_DEGREE. Writes summary.json (complete=false until the");
    Console.Error.WriteLine("  end), targets.i32, nll.f64, topk_ids.i32, topk_lp.f32 (row-major, one row per scored position).");
    return 2;
}
string modelPath = args[0], backendName = args[1], outDir = Path.GetFullPath(args[2]), textPath = args[3];
string? Opt(string n) { int a = Array.IndexOf(args, n); return a < 0 ? null : args[a + 1]; }
int ctx = int.Parse(Opt("--ctx") ?? "4608", CultureInfo.InvariantCulture);
int maxChunks = int.Parse(Opt("--chunks") ?? "20", CultureInfo.InvariantCulture);
int topK = int.Parse(Opt("--topk") ?? "10", CultureInfo.InvariantCulture);
int firstChunk = int.Parse(Opt("--first-chunk") ?? "0", CultureInfo.InvariantCulture);
bool prefill = !args.Contains("--no-prefill");
int window = int.Parse(Opt("--window") ?? "1", CultureInfo.InvariantCulture), keep = int.Parse(Opt("--keep") ?? Opt("--window") ?? "1", CultureInfo.InvariantCulture);
if (window < 1 || keep < 1 || keep > window) { Console.Error.WriteLine("[tfnll] --window N and --keep K need 1 <= K <= N"); return 2; }
// A recurrent layer keeps the state behind every row for windows of up to 16: of a wider one the rows are all kept.
if (window > 16 && keep != window) { Console.Error.WriteLine("[tfnll] --keep K below N needs --window N <= 16"); return 2; }
int tree = int.Parse(Opt("--tree") ?? "-1", CultureInfo.InvariantCulture);
if (tree > 90 || (tree >= 0 && (window < 2 || keep != window))) { Console.Error.WriteLine("[tfnll] --tree PERCENT needs 0 <= PERCENT <= 90, --window N > 1 and no --keep"); return 2; }
if (Opt("--prompt-products") is string products)
{
    // By name: a tree from before the switch builds this tool too (-p:TsTree).
    Type? config = typeof(ModelBase).Assembly.GetType("TensorSharp.Models.PromptProductsConfig");
    object?[] parsed = [products, null];
    if (config?.GetMethod("TryParse")?.Invoke(null, parsed) is not true)
    {
        Console.Error.WriteLine($"[tfnll] --prompt-products {products}: " + (config == null ? "this tree has no such switch" : "f16 or int8"));
        return 2;
    }
    config.GetMethod("Set")!.Invoke(null, [parsed[1]]);
}
BackendType backend = backendName switch
{
    "ggml_cuda" => BackendType.GgmlCuda, "ggml_vulkan" => BackendType.GgmlVulkan, "ggml_cpu" => BackendType.GgmlCpu,
    "ggml_metal" => BackendType.GgmlMetal, "cuda" => BackendType.Cuda, "cpu" => BackendType.Cpu, "mlx" => BackendType.Mlx,
    _ => throw new ArgumentException("unknown backend " + backendName)
};
Directory.CreateDirectory(outDir);
string summaryPath = Path.Combine(outDir, "summary.json");
if (args.Contains("--append") && File.Exists(summaryPath))
    File.Move(summaryPath, Path.Combine(outDir, "summary.prev.json"), overwrite: true);
File.Delete(summaryPath);
int tp = int.TryParse(Environment.GetEnvironmentVariable("TENSORSHARP_TP_DEGREE"), out int t) && t > 1 ? t : 1;
KvCacheDtypeConfig.ConfigureFromEnvironment();
MoeCpuOffloadConfig.ConfigureFromEnvironment();
// --runtime selected DeepSeek's unified-runtime family while the legacy model was the default; the runtime is the only DeepSeek
// V4.1 implementation since stage S10 (docs/design/deepseek-unified.md), so the flag is refused: exit 2 and one stderr line.
if (args.Contains("--runtime"))
{
    Console.Error.WriteLine("[tfnll] --runtime was removed: DeepSeek V4.1 always loads as the unified-runtime family; drop the flag.");
    return 2;
}
// ggml-metal aborts the process at exit while a buffer is alive: the backend is freed first (the model is disposed by then).
if (backendName.StartsWith("ggml_", StringComparison.Ordinal))
    AppDomain.CurrentDomain.ProcessExit += (_, _) => TensorSharp.GGML.GgmlBasicOps.Shutdown();
var loadSw = Stopwatch.StartNew();
using var model = ModelBase.Create(modelPath, backend, tp);
loadSw.Stop();
Console.WriteLine($"[tfnll] loaded in {loadSw.Elapsed.TotalSeconds:F1}s backend={backendName} arch={model.Config.Architecture} family={model.GetType().Name} vocab={model.Config.VocabSize}");
// --cases FILE: teacher-force recorded continuations (e.g. a server's greedy answers) after their prompts instead of
// scoring a corpus: [{"name", "prompt" (raw text incl. special tokens), "continuation"}] -> cases.json with, per
// continuation token, its log-probability and rank, the top-K ids/log-probabilities and the top-2 logit margin.
if (Opt("--cases") is string casesFile)
{
    var cs = JsonSerializer.Deserialize<List<Dictionary<string, string>>>(File.ReadAllText(casesFile))!;
    var outCases = new List<object>();
    int V = model.Config.VocabSize;
    foreach (var c in cs)
    {
        var sw = Stopwatch.StartNew();
        int[] p = model.Tokenizer.Encode(c["prompt"], addSpecial: false).ToArray();
        int[] f = model.Tokenizer.Encode(c["prompt"] + c["continuation"], addSpecial: false).ToArray();
        bool prefixOk = f.Length >= p.Length && f.AsSpan(0, p.Length).SequenceEqual(p);
        int[] cont = prefixOk ? f[p.Length..] : model.Tokenizer.Encode(c["continuation"], addSpecial: false).ToArray();
        model.ResetKVCache();
        float[] logits = model.ForwardPrompt(p);
        var rows = new List<object>();
        int agree = 0;
        // --block N: after the prompt, feed the continuation N tokens per forward (a verify-shaped multi-row step) and
        // record only each block's last row, i.e. the positions 0, N, 2N, ...; N = 1 is plain one-token decode.
        int block = int.Parse(Opt("--block") ?? "1", CultureInfo.InvariantCulture);
        for (int j = 0; j < cont.Length;)
        {
            double max = double.NegativeInfinity;
            for (int v = 0; v < V; v++) if (logits[v] > max) max = logits[v];
            double sum = 0;
            for (int v = 0; v < V; v++) sum += Math.Exp(logits[v] - max);
            double logZ = max + Math.Log(sum);
            var order = new int[topK];
            for (int k = 0; k < topK; k++) order[k] = -1;
            for (int v = 0; v < V; v++)
            {
                float x = logits[v];
                if (order[topK - 1] >= 0 && x <= logits[order[topK - 1]]) continue;
                int q = topK - 1;
                while (q > 0 && (order[q - 1] < 0 || x > logits[order[q - 1]])) { order[q] = order[q - 1]; q--; }
                order[q] = v;
            }
            int tok = cont[j], rank = 1;
            for (int v = 0; v < V; v++) if (logits[v] > logits[tok]) rank++;
            if (rank == 1) agree++;
            rows.Add(new { pos = j, t = tok, lp = Math.Round(logits[tok] - logZ, 6), rank, margin = Math.Round(logits[order[0]] - logits[order[1]], 6),
                top = order, top_lp = order.Select(o => Math.Round(logits[o] - logZ, 5)).ToArray() });
            int n = Math.Min(Math.Max(1, block), cont.Length - j);
            if (j + n < cont.Length) logits = model.Forward(cont[j..(j + n)]);
            j += n;
        }
        outCases.Add(new { name = c["name"], prompt_tokens = p, continuation_tokens = cont, prefix_ok = prefixOk,
            argmax_agrees = agree, rows, seconds = sw.Elapsed.TotalSeconds });
        File.WriteAllText(Path.Combine(outDir, "cases.json"), JsonSerializer.Serialize(new { complete = false, cases = outCases }));
        Console.WriteLine($"[tfnll] case {c["name"]}: {cont.Length} forced tokens, prefix_ok={prefixOk}");
    }
    File.WriteAllText(Path.Combine(outDir, "cases.json"), JsonSerializer.Serialize(new { complete = true, model = Path.GetFileName(modelPath),
        backend = backendName, tp, layer_split = Environment.GetEnvironmentVariable("TENSORSHARP_LAYER_SPLIT_DEGREE"),
        load_seconds = loadSw.Elapsed.TotalSeconds, topk = topK, block = Opt("--block") ?? "1", cases = outCases }));
    return 0;
}
string text = File.ReadAllText(textPath);
List<int> ids = model.Tokenizer.Encode(text, addSpecial: true);
// --append: continue an earlier run in OUT_DIR (same model/backend/ctx) up to --chunks in total; every chunk it already
// scored must cover the same tokens in this text (per-chunk SHA-256), so a corpus that only grew at its end can be extended.
bool append = args.Contains("--append");
var chunkRows = new List<object>();
double nllAll = 0; long scoredAll = 0, top1All = 0; bool finite = true;
double priorSeconds = 0;
int startChunk = firstChunk;
string summaryPathEarly = Path.Combine(outDir, "summary.json");
if (append && File.Exists(Path.Combine(outDir, "summary.prev.json")))
{
    using var prev = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "summary.prev.json")));
    var root = prev.RootElement;
    if (root.GetProperty("ctx").GetInt32() != ctx) throw new InvalidOperationException("--append: different ctx");
    firstChunk = root.GetProperty("first_chunk").GetInt32();
    startChunk = firstChunk;
    foreach (var row in root.GetProperty("chunk_rows").EnumerateArray())
    {
        int ch = row.GetProperty("chunk").GetInt32();
        string want = row.GetProperty("tokens_sha256").GetString()!;
        string got = Convert.ToHexString(SHA256.HashData(IdBytesStatic(ids.GetRange(ch * ctx, ctx)))).ToLowerInvariant();
        if (want != got) throw new InvalidOperationException($"--append: chunk {ch} covers different tokens in this text");
        chunkRows.Add(row.Clone());
        nllAll += row.GetProperty("nll_sum").GetDouble();
        scoredAll += row.GetProperty("scored").GetInt64();
        top1All += row.GetProperty("top1").GetInt64();
        startChunk = Math.Max(startChunk, ch + 1);
    }
    priorSeconds = root.GetProperty("seconds").GetDouble();
    Console.WriteLine($"[tfnll] appending after {chunkRows.Count} chunks (tokens verified), from chunk {startChunk}");
}
static byte[] IdBytesStatic(List<int> v) { var l = v.ToArray(); var b = new byte[l.Length * 4]; Buffer.BlockCopy(l, 0, b, 0, b.Length); return b; }
int chunks = Math.Min(maxChunks, ids.Count / ctx - firstChunk);
int toRun = chunks - (startChunk - firstChunk);
if (chunks <= 0) { Console.Error.WriteLine($"[tfnll] {ids.Count} tokens: too few for ctx {ctx}"); return 1; }
bool bos = args.Contains("--bos");
if (bos)
    for (int c = 0; c < chunks; c++) ids[(firstChunk + c) * ctx] = model.Tokenizer.BosTokenId;
int first = ctx / 2;
string Sha(byte[] b) => Convert.ToHexString(SHA256.HashData(b)).ToLowerInvariant();
byte[] IdBytes(IEnumerable<int> v) { var l = v.ToArray(); var b = new byte[l.Length * 4]; Buffer.BlockCopy(l, 0, b, 0, b.Length); return b; }
var envKeys = Environment.GetEnvironmentVariables().Keys.Cast<string>()
    .Where(k => k.StartsWith("TS_") || k.StartsWith("TSG_") || k.StartsWith("TENSORSHARP_") || k is "MAX_CONTEXT" or "KV_CACHE_DTYPE" or "CUDA_VISIBLE_DEVICES")
    .OrderBy(k => k).ToDictionary(k => k, k => Environment.GetEnvironmentVariable(k));
FileStream Out(string n, int bytesPerRow)
{
    if (!(append && chunkRows.Count > 0)) return File.Create(Path.Combine(outDir, n));
    var fs = new FileStream(Path.Combine(outDir, n), FileMode.OpenOrCreate, FileAccess.Write);
    long want = scoredAll * bytesPerRow;   // drop whatever a failed earlier append left past the verified rows
    if (fs.Length < want) throw new InvalidOperationException($"--append: {n} is shorter than the verified rows");
    fs.SetLength(want);
    fs.Seek(0, SeekOrigin.End);
    return fs;
}
using var fTargets = new BinaryWriter(Out("targets.i32", 4));
using var fNll = new BinaryWriter(Out("nll.f64", 8));
using var fIds = new BinaryWriter(Out("topk_ids.i32", 4 * topK));
using var fLp = new BinaryWriter(Out("topk_lp.f32", 4 * topK));
var all = Stopwatch.StartNew();
void Write(bool complete) => File.WriteAllText(summaryPath, JsonSerializer.Serialize(new
{
    complete, model = Path.GetFileName(modelPath), arch = model.Config.Architecture, family = model.GetType().Name, backend = backendName, tp,
    layer_split = Environment.GetEnvironmentVariable("TENSORSHARP_LAYER_SPLIT_DEGREE"), load_seconds = loadSw.Elapsed.TotalSeconds,
    text = Path.GetFileName(textPath), text_sha256 = Sha(File.ReadAllBytes(textPath)), text_tokens = ids.Count,
    text_token_ids_sha256 = Sha(IdBytes(ids)), ctx, bos, first_chunk = firstChunk, chunks_planned = chunks, prefill,
    prefill_tokens = prefill ? first - 1 : 0, scored_per_chunk = ctx - first, topk = topK, window, keep, tree,
    ppl = scoredAll > 0 ? Math.Exp(nllAll / scoredAll) : (double?)null, nll_sum = nllAll, scored = scoredAll,
    top1_accuracy = scoredAll > 0 ? (double)top1All / scoredAll : (double?)null, all_finite = finite,
    seconds = priorSeconds + all.Elapsed.TotalSeconds, appended = append && priorSeconds > 0, env = envKeys, chunk_rows = chunkRows
}, new JsonSerializerOptions { WriteIndented = true }));
Write(false);
int vocab = model.Config.VocabSize;
var idx = new int[topK]; var lp = new float[topK];
var verifier = window > 1 ? model as ISpeculativeModel : null;
if (window > 1 && verifier is not { SpeculationProfitable: true })
{
    Console.Error.WriteLine($"[tfnll] --window: {model.Config.Architecture} on {backendName} verifies no windows ({verifier?.SpeculationRefusal ?? "not a speculative model"})");
    return 2;
}
var windowLogits = window > 1 ? new float[(long)window * vocab] : null;
var branching = tree >= 0 ? model as IBatchedSpeculativeTarget : null;
if (tree >= 0 && (branching == null || branching.BatchedSpecWindow(1) < window))
{
    Console.Error.WriteLine($"[tfnll] --tree: {model.Config.Architecture} on {backendName} verifies windows of {branching?.BatchedSpecWindow(1) ?? 0} rows for a request");
    return 2;
}
long treeRows = 0, treeWindows = 0;
for (int c = startChunk - firstChunk; c < chunks; c++)
{
    var sw = Stopwatch.StartNew();
    model.ResetKVCache();
    int b = (firstChunk + c) * ctx;
    int start = 0;
    double nll = 0; int scored = 0, top1 = 0;
    if (branching != null) Branches(ids.GetRange(b, ctx).ToArray(), "chunk" + c, new Random(20261229 + c));
    else if (prefill && first > 1)
    {
        model.ForwardPrompt(ids.GetRange(b, first - 1).ToArray());
        start = first - 1;
    }
    for (int i = start; branching == null && i < ctx - 1;)
    {
        // The rows this forward scores: one, or a window's kept ones (the last window of a chunk is as wide as its tokens).
        int rows = Math.Min(window, ctx - 1 - i), kept = Math.Min(keep, rows);
        if (rows == 1)
        {
            float[] logits = model.Forward(new[] { ids[b + i] });
            if (logits.Length != vocab) throw new InvalidOperationException("logit width " + logits.Length);
            Score(logits, i);
        }
        else
        {
            verifier!.SpecSnapshotRecurrentState();
            verifier.SpecForward(ids.GetRange(b + i, rows).ToArray(), null, windowLogits!, allLogitsRows: true);
            for (int r = 0; r < kept; r++) Score(windowLogits.AsSpan(r * vocab, vocab), i + r);
            verifier.SpecOnVerifyAccepted(kept - 1, rows);
            if (kept < rows) verifier.SpecRewindCache(i + kept);
        }
        i += kept;
    }
    // The window as a request's of a batched step: the prompt in chunks, then steps of `window` rows in which the text goes on after
    // its last row or a token from elsewhere in the text follows any row so far.
    void Branches(int[] text, string id, Random random)
    {
        const int promptRows = 256;
        var slots = (IUnifiedBatchModel)model;
        slots.EnsureSequenceSlot(id, ctx + window);
        for (int at = 0; at < first - 1; at += promptRows)
            if (!slots.TryForwardUnified([id], [text[at..Math.Min(first - 1, at + promptRows)]], [at], new float[1][]))
                throw new InvalidOperationException("--tree: a prompt step was refused");
        float[]? scratch = null;
        for (int at = first - 1; at + window < ctx;)
        {
            int[] tokens = new int[window], parents = new int[window];
            var path = new List<int>();
            (tokens[0], parents[0]) = (text[at], -1);
            for (int r = 1; r < window; r++)
            {
                bool other = random.Next(100) < tree;
                parents[r] = other ? random.Next(r) : path.Count == 0 ? 0 : path[^1];
                tokens[r] = other ? text[random.Next(ctx)] : text[at + path.Count + 1];
                if (!other) path.Add(r);
            }
            float[]? logits = windowLogits;
            bool ran = tree > 0
                ? branching.TryBatchedSpecVerifyTree([id], [at], window, tokens, parents, null, null, ref scratch, 0, out logits)
                : branching.TryBatchedSpecVerifyLogits([id], [at], window, tokens, windowLogits!, null);
            if (!ran) throw new InvalidOperationException($"--tree: a window of {window} rows at {at} was refused");
            Score(logits.AsSpan(0, vocab), at);
            for (int k = 0; k < path.Count; k++) Score(logits.AsSpan(path[k] * vocab, vocab), at + k + 1);
            if (tree > 0) branching.CommitBatchedSpecVerifyTree([id], [at], [path.Count + 1], [[.. path]]);
            else branching.CommitBatchedSpecVerify([id], [at], [window]);
            at += path.Count + 1;
            treeRows += path.Count + 1;
            treeWindows++;
        }
        ((ISequenceStateStore)model).ReleaseSequenceState(id);
    }
    void Score(ReadOnlySpan<float> logits, int i)
    {
        if (i + 1 < first) return;
        int target = ids[b + i + 1];
        double max = double.NegativeInfinity;
        for (int v = 0; v < vocab; v++) if (logits[v] > max) max = logits[v];
        double sum = 0;
        for (int v = 0; v < vocab; v++) sum += Math.Exp(logits[v] - max);
        double logZ = max + Math.Log(sum);
        double tnll = -(logits[target] - logZ);
        if (!double.IsFinite(tnll)) finite = false;
        // top-K by value, ties broken by lower id
        for (int k = 0; k < topK; k++) { idx[k] = -1; }
        for (int v = 0; v < vocab; v++)
        {
            float x = logits[v];
            if (idx[topK - 1] >= 0 && x <= logits[idx[topK - 1]]) continue;
            int p = topK - 1;
            while (p > 0 && (idx[p - 1] < 0 || x > logits[idx[p - 1]])) { idx[p] = idx[p - 1]; p--; }
            idx[p] = v;
        }
        for (int k = 0; k < topK; k++) lp[k] = (float)(logits[idx[k]] - logZ);
        if (idx[0] == target) top1++;
        nll += tnll; scored++;
        fTargets.Write(target); fNll.Write(tnll);
        foreach (int x in idx) fIds.Write(x);
        foreach (float x in lp) fLp.Write(x);
    }
    nllAll += nll; scoredAll += scored; top1All += top1;
    chunkRows.Add(new { chunk = firstChunk + c, scored, nll_sum = nll, ppl = Math.Exp(nll / scored), top1 = top1,
        tokens_sha256 = Sha(IdBytes(ids.GetRange(b, ctx))), seconds = sw.Elapsed.TotalSeconds });
    fTargets.Flush(); fNll.Flush(); fIds.Flush(); fLp.Flush();
    Write(false);
    Console.WriteLine($"[tfnll] chunk {c + 1}/{chunks} nll_sum={nll:R} ppl={Math.Exp(nll / scored):F6} top1={top1}/{scored} running_ppl={Math.Exp(nllAll / scoredAll):F6} ({all.Elapsed.TotalSeconds:F0}s)");
}
Write(true);
if (treeWindows > 0) Console.WriteLine($"[tfnll] --tree {tree}: {treeWindows} windows of {window} rows, {(double)treeRows / treeWindows:F2} of them the text's");
Console.WriteLine($"[tfnll] final ppl={Math.Exp(nllAll / scoredAll):F6} over {scoredAll} tokens in {chunks} chunks of {ctx}; top1={(double)top1All / scoredAll:F4}");
return finite ? 0 : 1;
