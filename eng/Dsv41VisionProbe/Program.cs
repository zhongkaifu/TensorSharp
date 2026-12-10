// DeepSeek V4.1 vision probe (docs/design/deepseek-unified.md §7.3, stage S7's real-weight evidence). prompts.json:
// {"images":[{"id","file","text","expect_regex"}]}; images are preprocessed as the server does (DeepSeek41ImageProcessor).
//   answers <model> <mmproj> <prompts.json> <out.json> [--reps 2] [--max 64]
//       the runtime family (layer split from TENSORSHARP_LAYER_SPLIT_DEGREE) with the companion on ggml_cuda: each image
//       prompt rendered as the server renders it (thinking off), greedy, content + top-2 margins per step.
// The modes that compared the runtime tower with the legacy native encoder (towers, legacy-lanes, trace, relayout) went with
// the legacy in stage S11.
using System.Diagnostics;
using System.Reflection;
using System.Text.Json;
using System.Text.RegularExpressions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;

string mode = args[0];
string Opt(string name, string def) { int i = Array.IndexOf(args, name); return i >= 0 && i + 1 < args.Length ? args[i + 1] : def; }
var prompts = JsonDocument.Parse(File.ReadAllText(args[3])).RootElement.GetProperty("images");
var items = prompts.EnumerateArray().Select(e => (Id: e.GetProperty("id").GetString(), File: e.GetProperty("file").GetString(),
    Text: e.GetProperty("text").GetString(), Regex: e.GetProperty("expect_regex").GetString())).ToList();
var json = new JsonSerializerOptions { WriteIndented = true };

if (mode == "answers")
{
    string modelPath = args[1], mmproj = args[2], outPath = args[4];
    int reps = int.Parse(Opt("--reps", "2")), max = int.Parse(Opt("--max", "64"));
    KvCacheDtypeConfig.ConfigureFromEnvironment();
    var sw = Stopwatch.StartNew();
    var type = typeof(ModelBase).Assembly.GetType("TensorSharp.Models.DeepSeek41Architecture", throwOnError: true)!;
    var create = type.GetMethod("CreateRuntimeModel", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public)!;
    int split = int.TryParse(Environment.GetEnvironmentVariable("TENSORSHARP_LAYER_SPLIT_DEGREE"), out int s) && s > 1 ? s : 1;
    using var model = (ModelBase)create.Invoke(null, new object[] { modelPath, BackendType.GgmlCuda, 1, null, split })!;
    Console.WriteLine($"[probe] runtime model loaded in {sw.Elapsed.TotalSeconds:F1} s");
    var vision = (TensorSharp.Models.Architecture.IVisionCapableModel)model;
    sw.Restart();
    vision.LoadVisionEncoder(mmproj);
    Console.WriteLine($"[probe] companion loaded in {sw.Elapsed.TotalSeconds:F1} s");
    var encode = model.GetType().GetMethod("EncodeImage", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!;
    int imageId = (int)model.GetType().GetProperty("ImageTokenId")!.GetValue(model)!;
    var results = new List<object>();
    foreach (var it in items)
        for (int rep = 1; rep <= reps; rep++)
        {
            var history = new List<ChatMessage> { new() { Role = "user", Content = it.Text, ImagePaths = new List<string> { it.File } } };
            string rendered = ChatTemplate.RenderDeepSeek41(history);
            List<int> tokens = model.Tokenizer.Encode(rendered, addSpecial: false);
            int at = tokens.IndexOf(imageId);
            string error = null, content = null;
            var margins = new List<double>(); var ids = new List<int>();
            double encodeMs = 0, prefillMs = 0;
            int prompt = 0;
            try
            {
                var t = Stopwatch.StartNew();
                using var rows = (Tensor)encode.Invoke(model, new object[] { it.File })!;
                encodeMs = t.Elapsed.TotalMilliseconds;
                int n = (int)rows.Sizes[0];
                var expanded = tokens.Take(at).Concat(Enumerable.Repeat(imageId, n)).Concat(tokens.Skip(at + 1)).ToArray();
                prompt = expanded.Length;
                model.ResetKVCache();
                vision.SetVisionEmbeddings(rows.CopyRef(), at);
                t.Restart();
                float[] logits = (float[])model.ForwardRefill(expanded).Clone();
                prefillMs = t.Elapsed.TotalMilliseconds;
                for (int k = 0; k < max; k++)
                {
                    int best = 0, second = -1;
                    for (int i = 1; i < logits.Length; i++)
                        if (logits[i] > logits[best]) { second = best; best = i; }
                        else if (second < 0 || logits[i] > logits[second]) second = i;
                    margins.Add(logits[best] - logits[second]);
                    if (model.Tokenizer.IsEos(best)) break;
                    ids.Add(best);
                    logits = (float[])model.Forward(new[] { best }).Clone();
                }
                content = model.Tokenizer.Decode(ids).Trim();
            }
            catch (Exception e) { error = (e.InnerException ?? e).GetType().Name + ": " + (e.InnerException ?? e).Message; }
            bool match = content != null && Regex.IsMatch(content, it.Regex);
            Console.WriteLine($"[probe] {it.Id} rep {rep}: prompt {prompt} tokens, encode {encodeMs:F0} ms, prefill {prefillMs:F0} ms: \"{content}\" " +
                $"(match {match}){(error == null ? "" : " ERROR " + error)}");
            results.Add(new { id = it.Id, rep, prompt_tokens = prompt, content, ids, margins, match, encode_ms = encodeMs, prefill_ms = prefillMs, error });
        }
    File.WriteAllText(outPath, JsonSerializer.Serialize(new { model = modelPath, mmproj, split, results }, json));
    return;
}
Console.Error.WriteLine("usage: answers <model> <mmproj> <prompts.json> <out.json> [--reps 2] [--max 64]");
return;
