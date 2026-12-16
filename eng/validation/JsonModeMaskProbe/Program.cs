// JSON-mode token-mask probe: the host cost a response_format json_object request pays per token, on a real
// GGUF vocabulary (metadata only; no weights, no backend).
//   dotnet run --project eng/validation/JsonModeMaskProbe -c Release -p:EngineBin=<bin> -- <model.gguf> <report.json> [rounds]
// Replays a JSON answer token by token through a constraint over a FRESH mask cache (what the first json_object
// request of a server process pays: the trie, then each new grammar state's mask), then again over the warm cache,
// timing CurrentMask, ApplyMask and a host argmax over a vocabulary-sized row.
using System.Diagnostics;
using System.Numerics;
using System.Text;
using System.Text.Json;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Grammar;

if (args.Length < 2)
    throw new ArgumentException("Usage: JsonModeMaskProbe <model.gguf> <report.json> [rounds]");
int rounds = args.Length > 2 ? int.Parse(args[2]) : 3;
ITokenizer tokenizer;
using (var gguf = new GgufFile(args[0])) tokenizer = ModelBase.CreateTokenizerFromGguf(gguf);

string[] answers =
{
    "{\n  \"name\": \"Mars\",\n  \"diameter_km\": 6779,\n  \"has_moons\": true\n}",
    "{\"city\": \"Paris\", \"population\": 2148000, \"landmarks\": [\"Eiffel Tower\", \"Louvre\"], \"capital\": true, \"area\": 105.4}",
};

var report = new Dictionary<string, object?>
{
    ["model"] = Path.GetFileName(args[0]),
    ["vocab"] = tokenizer.VocabSize,
    ["framework"] = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
    ["arch"] = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString(),
    ["cores"] = Environment.ProcessorCount,
};
long t = Stopwatch.GetTimestamp();
var spelled = new List<byte>(256);
for (int pass = 0; pass < 2; pass++)
{
    // The trie's input alone: every token's bytes (twice; the second pass is JIT-warm).
    t = Stopwatch.GetTimestamp();
    for (int id = 0; id < tokenizer.VocabSize; id++)
    {
        spelled.Clear();
        try { tokenizer.AppendTokenBytes(id, spelled); } catch { }
    }
    report[$"append_bytes_ms_{pass}"] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
}
t = Stopwatch.GetTimestamp();
var vocabulary = GrammarTokenVocabulary.ForTokenizer(tokenizer);
report["trie_build_ms"] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
report["trie_nodes"] = vocabulary.NodeCount;
report["trie_depth"] = typeof(GrammarTokenVocabulary).GetProperty("MaxDepth",
    System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)?.GetValue(vocabulary);

if (args.Length > 3 && args[3] == "walk")
{
    // The cold walk of a few states, each over a fresh mask cache, after a warm-up: what a first visit costs
    // a JIT-warm process (a state inside a JSON string is a walk of nearly the whole trie).
    var grammarSource = Grammar.Parse(JsonSchemaGrammarCompiler.JsonObjectGrammar);
    var walks = new List<object>();
    foreach (string prefix in new[] { "{\"name\": \"", "{\"name\": \"Mars\", \"", "{\"n\": 67", "{" })
    {
        var times = new List<double>();
        string digest = "";
        for (int rep = 0; rep < 12; rep++)
        {
            var fresh = new GrammarMaskCache(grammarSource, vocabulary);
            var c = GrammarLibrary.NewConstraint(fresh, tokenizer);
            c.AcceptBytes(Encoding.UTF8.GetBytes(prefix));
            long w = Stopwatch.GetTimestamp();
            ulong[] m = c.CurrentMask();
            times.Add(Stopwatch.GetElapsedTime(w).TotalMilliseconds);
            digest = Digest(m);
        }
        var steady = times.Skip(2).OrderBy(x => x).ToList();
        long allowed = 0;
        {
            var c = GrammarLibrary.NewConstraint(new GrammarMaskCache(grammarSource, vocabulary), tokenizer);
            c.AcceptBytes(Encoding.UTF8.GetBytes(prefix));
            foreach (ulong word in c.CurrentMask()) allowed += BitOperations.PopCount(word);
        }
        walks.Add(new { prefix, allowed, digest, first_ms = Math.Round(times[0], 2), median_ms = Math.Round(steady[steady.Count / 2], 2),
            min_ms = Math.Round(steady[0], 2) });
        Console.WriteLine($"walk {JsonSerializer.Serialize(prefix),-24} allowed {allowed,7}: first {times[0],7:F2} ms, median {steady[steady.Count / 2],7:F2} ms, min {steady[0],7:F2} ms");
    }
    report["walks"] = walks;
    File.WriteAllText(args[1], JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
    return;
}

var rng = new Random(1234);
var logits = new float[tokenizer.VocabSize];
var work = new float[logits.Length];
for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rng.NextDouble() * 20 - 10);

// The greedy draw's single-token check (GrammarConstraint.KeepsLogit), where the build has it.
var keepsLogit = typeof(GrammarConstraint).GetMethod("KeepsLogit");
report["keeps_logit"] = keepsLogit != null;
var runs = new List<object>();
for (int round = 0; round < rounds; round++)
{
    foreach (string answer in answers)
    {
        // A fresh cache per round: every round is a first request of its process.
        var cache = new GrammarMaskCache(Grammar.Parse(JsonSchemaGrammarCompiler.JsonObjectGrammar), vocabulary);
        int[] ids = tokenizer.Encode(answer, false).ToArray();
        if (keepsLogit != null)
        {
            // A greedy request's first visit: one token checked a step over a FRESH cache, no mask built.
            var greedyCache = new GrammarMaskCache(Grammar.Parse(JsonSchemaGrammarCompiler.JsonObjectGrammar), vocabulary);
            var greedy = GrammarLibrary.NewConstraint(greedyCache, tokenizer);
            double keepUs = 0, keepMax = 0;
            foreach (int id in ids)
            {
                long s = Stopwatch.GetTimestamp();
                bool kept = (bool)keepsLogit.Invoke(greedy, new object[] { id, logits.Length, greedy.IsComplete })!;
                double us = Stopwatch.GetElapsedTime(s).TotalMicroseconds;
                if (!kept) throw new InvalidOperationException($"KeepsLogit rejected token {id} of the answer");
                keepUs += us; keepMax = Math.Max(keepMax, us);
                greedy.Accept(id);
            }
            runs.Add(new { round, answer = answer.Length, tokens = ids.Length, phase = "greedy-check",
                check_ms_total = Math.Round(keepUs / 1000, 3), check_us_max = Math.Round(keepMax, 1) });
            Console.WriteLine($"round {round} answer {answer.Length,3}c {ids.Length,2} tokens greedy check: {keepUs / 1000,8:F3} ms (max {keepMax:F1} us)");
        }
        foreach (string phase in new[] { "cold", "warm" })
        {
            var constraint = GrammarLibrary.NewConstraint(cache, tokenizer);
            double maskUs = 0, applyUs = 0, argmaxUs = 0, maxMaskUs = 0;
            var perToken = new List<double>(ids.Length);
            var digests = new List<string>(ids.Length);
            foreach (int id in ids)
            {
                long s = Stopwatch.GetTimestamp();
                ulong[] mask = constraint.CurrentMask();
                double us = Stopwatch.GetElapsedTime(s).TotalMicroseconds;
                if ((mask[id >> 6] & (1UL << (id & 63))) == 0)
                    throw new InvalidOperationException($"token {id} of the answer is masked");
                maskUs += us; maxMaskUs = Math.Max(maxMaskUs, us); perToken.Add(Math.Round(us, 1));
                digests.Add(Digest(mask));
                Array.Copy(logits, work, logits.Length);
                s = Stopwatch.GetTimestamp();
                constraint.ApplyMask(work, constraint.IsComplete);
                applyUs += Stopwatch.GetElapsedTime(s).TotalMicroseconds;
                s = Stopwatch.GetTimestamp();
                int best = 0;
                for (int v = 1; v < work.Length; v++) if (work[v] > work[best]) best = v;
                argmaxUs += Stopwatch.GetElapsedTime(s).TotalMicroseconds;
                GC.KeepAlive(best);
                constraint.Accept(id);
            }
            if (!constraint.IsComplete) throw new InvalidOperationException("the answer did not complete the grammar");
            runs.Add(new
            {
                round, answer = answer.Length, tokens = ids.Length, phase,
                mask_ms_total = Math.Round(maskUs / 1000, 2), mask_us_max = Math.Round(maxMaskUs, 1),
                mask_us_mean = Math.Round(maskUs / ids.Length, 1),
                apply_us_mean = Math.Round(applyUs / ids.Length, 1), argmax_us_mean = Math.Round(argmaxUs / ids.Length, 1),
                per_token_mask_us = phase == "cold" ? perToken : null,
                mask_digest = Digest(digests),
            });
            Console.WriteLine($"round {round} answer {answer.Length,3}c {ids.Length,2} tokens {phase}: mask {maskUs / 1000,8:F2} ms " +
                $"(max {maxMaskUs / 1000:F2} ms), apply {applyUs / ids.Length,7:F1} us/token, argmax {argmaxUs / ids.Length,7:F1} us/token");
        }
    }
}
report["runs"] = runs;
File.WriteAllText(args[1], JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));

static string Digest(object value)
{
    byte[] bytes = value switch
    {
        ulong[] words => System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()).ToArray(),
        List<string> list => Encoding.UTF8.GetBytes(string.Join(",", list)),
        _ => throw new ArgumentException(nameof(value)),
    };
    return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes))[..16];
}
