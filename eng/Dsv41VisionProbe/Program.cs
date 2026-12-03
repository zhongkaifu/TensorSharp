// DeepSeek V4.1 vision probe (docs/design/deepseek-unified.md §7.3, stage S7's real-weight evidence). prompts.json:
// {"images":[{"id","file","text","expect_regex"}]}; images are preprocessed as the server does (DeepSeek41ImageProcessor).
//   towers <mmproj> <prompts.json> <out.json> [--backend ggml_cuda|ggml_vulkan|ggml_cpu|ggml_metal|mlx] [--rounds N]
//          [--save DIR] [--budget-mib N] [--only id,id]
//       the legacy native encoder (TSGgml_Dsv41VisionLoad) and the runtime tower (DeepSeek41VisionTower) on the same
//       patches, with and without the hi/lo probability split, ABBA x N rounds after a warm-up of each: encode ms (median)
//       and the span rows' summed 1 - cos against the legacy (MLX: the runtime on MLX against the legacy on Metal).
//   legacy-lanes <mmproj> <prompts.json> <out.json> <A> <B> [--save DIR]: the legacy encoder on two registry backends (CPU,
//       MTL, CUDA, Vulkan): its own cross-lane spread, the bound the real-weight tower gate scales.
//   trace <mmproj> <prompts.json> <dir> <id> [--backend B] [--layers N] [--repeat]: the legacy's per-block traces
//       (TS_DSV41_VISION_TRACE_DIR, set it in the shell: native getenv) against the runtime after 0..N blocks.
//   relayout <mmproj> <prompts.json> <x> <idA> <idB> [--backend B]: does A's span move when B (another grid) runs between?
//   answers <model> <mmproj> <prompts.json> <out.json> [--reps 2] [--max 64]
//       the runtime family (layer split from TENSORSHARP_LAYER_SPLIT_DEGREE) with the companion on ggml_cuda: each image
//       prompt rendered as the server renders it (thinking off), greedy, content + top-2 margins per step.
using System.Diagnostics;
using System.Reflection;
using System.Text.Json;
using System.Text.RegularExpressions;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;

string mode = args[0];
string Opt(string name, string def) { int i = Array.IndexOf(args, name); return i >= 0 && i + 1 < args.Length ? args[i + 1] : def; }
var prompts = JsonDocument.Parse(File.ReadAllText(args[mode is "towers" or "legacy-lanes" or "trace" or "relayout" ? 2 : 3])).RootElement.GetProperty("images");
var items = prompts.EnumerateArray().Select(e => (Id: e.GetProperty("id").GetString(), File: e.GetProperty("file").GetString(),
    Text: e.GetProperty("text").GetString(), Regex: e.GetProperty("expect_regex").GetString())).ToList();
var json = new JsonSerializerOptions { WriteIndented = true };

if (mode == "towers")
{
    string mmproj = args[1], outPath = args[3];
    int rounds = int.Parse(Opt("--rounds", "3"));
    BackendType backend = Opt("--backend", "ggml_cuda") switch { "ggml_vulkan" => BackendType.GgmlVulkan, "ggml_cpu" => BackendType.GgmlCpu, "ggml_metal" => BackendType.GgmlMetal, "mlx" => BackendType.Mlx, _ => BackendType.GgmlCuda };
    GgmlBackendType g = backend switch { BackendType.GgmlVulkan => GgmlBackendType.Vulkan, BackendType.GgmlCpu => GgmlBackendType.Cpu, BackendType.GgmlMetal or BackendType.Mlx => GgmlBackendType.Metal, _ => GgmlBackendType.Cuda };
    // MLX (a new lane): the runtime tower on MLX against the legacy encoder on Metal.
    IAllocator allocator = backend == BackendType.Mlx ? new TensorSharp.MLX.MlxAllocator() : new GgmlAllocator(new GgmlContext([0], g), 0);
    var sw = Stopwatch.StartNew();
    using var tower = new DeepSeek41VisionTower(mmproj, allocator, backend);
    if (Opt("--budget-mib", null) is string budget) tower.AttentionScoreBudgetBytes = long.Parse(budget) << 20;
    if (Opt("--only", null) is string only) items = items.Where(x => only.Split(',').Contains(x.Id)).ToList();
    Console.WriteLine($"[probe] runtime tower loaded in {sw.Elapsed.TotalSeconds:F1} s: {tower.Layers} layers of {tower.Dim}, bf16 activations {tower.Bf16Activations}");
    sw.Restart();
    IntPtr legacy = GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionLoad(mmproj, backend switch { BackendType.GgmlVulkan => "Vulkan", BackendType.GgmlCpu => "CPU", BackendType.GgmlMetal or BackendType.Mlx => "MTL", _ => "CUDA" }, 0, 32);
    if (legacy == IntPtr.Zero) throw new InvalidOperationException("the legacy encoder did not load");
    Console.WriteLine($"[probe] legacy encoder loaded in {sw.Elapsed.TotalSeconds:F1} s");
    var processor = tower.CreateImageProcessor();
    var results = new List<object>();
    foreach (var it in items)
    {
        var (patches, grid) = processor.ProcessImage(it.File);
        int span = tower.SpanRows(grid.PatchRows, grid.PatchColumns), width = tower.TextDim;
        float[] Legacy()
        {
            var o = new float[(long)span * width];
            int got = GgmlDeepSeek41VisionNative.Encode(legacy, patches, grid.PatchRows, grid.PatchColumns, o);
            if (got != span) throw new InvalidOperationException($"legacy returned {got} rows for {span}: {GgmlBasicOps.LastNativeError()}");
            return o;
        }
        bool defaultSplit = tower.SplitsProbabilities;
        float[] Runtime(bool split) { tower.SplitsProbabilities = split; return tower.EncodeSpan(patches, grid.PatchRows, grid.PatchColumns); }
        string error = null;
        float[] a = null;
        var ta = new List<double>(); var ts = new List<double>(); var tn = new List<double>();
        try { a = Legacy(); } catch (Exception e) { error = "legacy: " + e.Message; }
        float[] bs = Runtime(true), bn = Runtime(false);
        // ABBA over three arms: legacy (A), the runtime with the probability split (S) and without (N): A S N N S A a round.
        for (int r = 0; r < rounds; r++)
            foreach (char arm in "ASNNSA")
            {
                if (arm == 'A' && a == null) continue;
                var t = Stopwatch.StartNew();
                if (arm == 'A') Legacy(); else Runtime(arm == 'S');
                (arm == 'A' ? ta : arm == 'S' ? ts : tn).Add(t.Elapsed.TotalMilliseconds);
            }
        tower.SplitsProbabilities = defaultSplit;
        double Med(List<double> v) { var s = v.OrderBy(x => x).ToArray(); return s.Length == 0 ? 0 : s[s.Length / 2]; }
        object Rows(float[] b)
        {
            if (a == null) return null;
            double summed = 0, worst = 1, worstL2 = 0; int bitEqual = 0;
            for (int r = 0; r < span; r++)
            {
                double ab = 0, aa = 0, bb = 0, d = 0;
                bool equal = true;
                for (int i = 0; i < width; i++)
                {
                    double x = a[(long)r * width + i], y = b[(long)r * width + i];
                    ab += x * y; aa += x * x; bb += y * y; d += (x - y) * (x - y);
                    equal &= BitConverter.SingleToInt32Bits(a[(long)r * width + i]) == BitConverter.SingleToInt32Bits(b[(long)r * width + i]);
                }
                double c = aa == 0 && bb == 0 ? 1 : ab / Math.Sqrt(aa * bb);
                summed += 1 - c; worst = Math.Min(worst, c); worstL2 = Math.Max(worstL2, aa == 0 ? 0 : Math.Sqrt(d / aa));
                if (equal) bitEqual++;
            }
            return new { rows_bit_equal = bitEqual, summed_one_minus_cos = summed, worst_cos = worst, worst_rel_l2 = worstL2 };
        }
        var rs = Rows(bs); var rn = Rows(bn);
        if (Opt("--save", null) is string save)
        {
            Directory.CreateDirectory(save);
            void Save(string name, float[] v) { if (v == null) return; var bytes = new byte[v.Length * 4]; Buffer.BlockCopy(v, 0, bytes, 0, bytes.Length); File.WriteAllBytes(Path.Combine(save, name), bytes); }
            Save($"{it.Id}.legacy.f32", a); Save($"{it.Id}.runtime.f32", bn); Save($"{it.Id}.runtime-split.f32", bs);
        }
        var res = new
        {
            id = it.Id, file = it.File, grid = new[] { grid.PatchRows, grid.PatchColumns }, span, error, default_split = defaultSplit,
            legacy_ms = ta, split_ms = ts, nosplit_ms = tn, legacy_median_ms = Med(ta), split_median_ms = Med(ts), nosplit_median_ms = Med(tn),
            split_ratio = ta.Count > 0 ? Med(ts) / Med(ta) : (double?)null, nosplit_ratio = ta.Count > 0 ? Med(tn) / Med(ta) : (double?)null,
            split_rows = rs, nosplit_rows = rn,
        };
        Console.WriteLine($"[probe] {it.Id}: {grid.PatchRows}x{grid.PatchColumns} patches, {span} rows; legacy {Med(ta):F1} ms, runtime split {Med(ts):F1} ms " +
            $"(x{(ta.Count > 0 ? Med(ts) / Med(ta) : double.NaN):F3}), no split {Med(tn):F1} ms (x{(ta.Count > 0 ? Med(tn) / Med(ta) : double.NaN):F3}); " +
            $"rows split {JsonSerializer.Serialize(rs)} no split {JsonSerializer.Serialize(rn)}{(error == null ? "" : "; " + error)}");
        results.Add(res);
    }
    GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionFree(legacy);
    File.WriteAllText(outPath, JsonSerializer.Serialize(new { mmproj, backend = backend.ToString(), rounds, results }, json));
    return;
}

if (mode == "trace")
{
    // trace <mmproj> <prompts.json> <dir> <image id> [--backend B] [--layers N]: the legacy encoder's traces
    // (TS_DSV41_VISION_TRACE_DIR: the patch linear and every block's output) against the runtime tower's activations after
    // 0..N blocks, on one image: the first block where they part.
    string mmproj = args[1], dir = args[3], id = args[4];
    int layersMax = int.Parse(Opt("--layers", "32"));
    BackendType backend = Opt("--backend", "ggml_metal") switch { "ggml_cpu" => BackendType.GgmlCpu, "ggml_cuda" => BackendType.GgmlCuda, _ => BackendType.GgmlMetal };
    GgmlBackendType g = backend switch { BackendType.GgmlCpu => GgmlBackendType.Cpu, BackendType.GgmlCuda => GgmlBackendType.Cuda, _ => GgmlBackendType.Metal };
    Directory.CreateDirectory(dir);
    Environment.SetEnvironmentVariable("TS_DSV41_VISION_TRACE_DIR", dir);
    var allocator = new GgmlAllocator(new GgmlContext([0], g), 0);
    using var tower = new DeepSeek41VisionTower(mmproj, allocator, backend);
    IntPtr legacy = GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionLoad(mmproj, backend switch { BackendType.GgmlCpu => "CPU", BackendType.GgmlCuda => "CUDA", _ => "MTL" }, 0, 32);
    var it = items.Single(x => x.Id == id);
    var (patches, grid) = tower.CreateImageProcessor().ProcessImage(it.File);
    var o = new float[(long)tower.SpanRows(grid.PatchRows, grid.PatchColumns) * tower.TextDim];
    GgmlDeepSeek41VisionNative.Encode(legacy, patches, grid.PatchRows, grid.PatchColumns, o);
    Environment.SetEnvironmentVariable("TS_DSV41_VISION_TRACE_DIR", null);
    if (args.Contains("--repeat"))
    {
        // Run-to-run: the legacy encoder and the runtime tower each twice on the same patches.
        var o2 = new float[o.LongLength];
        GgmlDeepSeek41VisionNative.Encode(legacy, patches, grid.PatchRows, grid.PatchColumns, o2);
        int ld = Enumerable.Range(0, o.Length).Count(i => BitConverter.SingleToInt32Bits(o[i]) != BitConverter.SingleToInt32Bits(o2[i]));
        float[] r1 = tower.EncodeSpan(patches, grid.PatchRows, grid.PatchColumns), r2 = tower.EncodeSpan(patches, grid.PatchRows, grid.PatchColumns);
        int rd = Enumerable.Range(0, r1.Length).Count(i => BitConverter.SingleToInt32Bits(r1[i]) != BitConverter.SingleToInt32Bits(r2[i]));
        Console.WriteLine($"[probe] {id} run-to-run: legacy {ld} of {o.Length} span values differ between two encodes; runtime {rd}");
    }
    for (int l = 0; l <= Math.Min(layersMax, tower.Layers); l++)
    {
        string file = Path.Combine(dir, l == 0 ? "vision.patch_embed.f32" : $"vision.blocks.{l - 1}.f32");
        byte[] raw = File.ReadAllBytes(file);
        var want = new float[raw.Length / 4];
        Buffer.BlockCopy(raw, 0, want, 0, raw.Length);
        float[] got = (float[])typeof(DeepSeek41VisionTower).GetMethod("BlocksForTests", BindingFlags.Instance | BindingFlags.NonPublic)!
            .Invoke(tower, new object[] { patches, grid.PatchRows, grid.PatchColumns, l })!;
        int differ = 0; double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < want.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i])) differ++;
            ab += (double)want[i] * got[i]; aa += (double)want[i] * want[i]; bb += (double)got[i] * got[i];
        }
        Console.WriteLine($"[probe] {id} after {l} blocks: {differ} of {want.Length} values differ, cos {ab / Math.Sqrt(aa * bb):F9}");
        if (differ > 0 && differ < 1000)
        {
            int dim = tower.Dim;
            var at = Enumerable.Range(0, want.Length).Where(i => BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i])).ToArray();
            Console.WriteLine($"[probe]   patches {string.Join(",", at.Select(i => i / dim).Distinct().Take(40))}; channels {string.Join(",", at.Select(i => i % dim).Distinct().OrderBy(c => c).Take(40))}");
            foreach (int i in at.Take(6))
                Console.WriteLine($"[probe]   [{i / dim},{i % dim}] legacy {want[i]:R} runtime {got[i]:R}");
            break;
        }
    }
    return;
}

if (mode == "relayout")
{
    // relayout <mmproj> <prompts.json> <x> <idA> <idB> [--backend B]: each encoder on image A, then B (another grid: a new
    // graph and allocation), then A again: does A's span move with the allocation?
    string mmproj = args[1], idA = args[4], idB = args[5];
    BackendType backend = Opt("--backend", "ggml_metal") switch { "ggml_cpu" => BackendType.GgmlCpu, "ggml_cuda" => BackendType.GgmlCuda, _ => BackendType.GgmlMetal };
    GgmlBackendType g = backend switch { BackendType.GgmlCpu => GgmlBackendType.Cpu, BackendType.GgmlCuda => GgmlBackendType.Cuda, _ => GgmlBackendType.Metal };
    using var tower = new DeepSeek41VisionTower(mmproj, new GgmlAllocator(new GgmlContext([0], g), 0), backend);
    IntPtr legacy = GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionLoad(mmproj, backend switch { BackendType.GgmlCpu => "CPU", BackendType.GgmlCuda => "CUDA", _ => "MTL" }, 0, 32);
    var proc = tower.CreateImageProcessor();
    var (pa, ga) = proc.ProcessImage(items.Single(x => x.Id == idA).File);
    var (pb, gb) = proc.ProcessImage(items.Single(x => x.Id == idB).File);
    float[] L(float[] p, DeepSeek41ImageProcessor.Grid gr) { var o = new float[(long)tower.SpanRows(gr.PatchRows, gr.PatchColumns) * tower.TextDim]; GgmlDeepSeek41VisionNative.Encode(legacy, p, gr.PatchRows, gr.PatchColumns, o); return o; }
    int Diff(float[] x, float[] y) => Enumerable.Range(0, x.Length).Count(i => BitConverter.SingleToInt32Bits(x[i]) != BitConverter.SingleToInt32Bits(y[i]));
    var la1 = L(pa, ga); L(pb, gb); var la2 = L(pa, ga);
    var ra1 = tower.EncodeSpan(pa, ga.PatchRows, ga.PatchColumns); tower.EncodeSpan(pb, gb.PatchRows, gb.PatchColumns); var ra2 = tower.EncodeSpan(pa, ga.PatchRows, ga.PatchColumns);
    Console.WriteLine($"[probe] {idA} across a {idB} encode: legacy {Diff(la1, la2)} values moved, runtime {Diff(ra1, ra2)}; legacy vs runtime {Diff(la1, ra1)} / {Diff(la2, ra2)}");
    return;
}

if (mode == "legacy-lanes")
{
    // legacy-lanes <mmproj> <prompts.json> <out.json> <backendA> <backendB>: the legacy encoder on two backends (registry
    // names, e.g. CPU and MTL), the same patches: the legacy's own cross-lane spread of the span rows (summed 1 - cos).
    string mmproj = args[1], outPath = args[3], na = args[4], nb = args[5];
    IntPtr ea = GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionLoad(mmproj, na, 0, 32), eb = GgmlDeepSeek41VisionNative.TSGgml_Dsv41VisionLoad(mmproj, nb, 0, 32);
    if (ea == IntPtr.Zero || eb == IntPtr.Zero) throw new InvalidOperationException("a legacy encoder did not load");
    int[] info = GgmlDeepSeek41VisionNative.Info(ea);
    var processor = new DeepSeek41ImageProcessor(info[0], info[1], info[4], info[3], info[5]);
    int width = info[2];
    var results = new List<object>();
    foreach (var it in items)
    {
        var (patches, grid) = processor.ProcessImage(it.File);
        int span = (grid.PatchRows + info[1] - 1) / info[1] * ((grid.PatchColumns + info[1] - 1) / info[1] + 1) + 2;
        var a = new float[(long)span * width]; var b = new float[a.LongLength];
        string error = null;
        try
        {
            if (GgmlDeepSeek41VisionNative.Encode(ea, patches, grid.PatchRows, grid.PatchColumns, a) != span) throw new InvalidOperationException(na + " failed: " + GgmlBasicOps.LastNativeError());
            if (GgmlDeepSeek41VisionNative.Encode(eb, patches, grid.PatchRows, grid.PatchColumns, b) != span) throw new InvalidOperationException(nb + " failed: " + GgmlBasicOps.LastNativeError());
        }
        catch (Exception e) { error = e.Message; }
        if (Opt("--save", null) is string save && error == null)
        {
            Directory.CreateDirectory(save);
            void Save(string name, float[] v) { var bytes = new byte[v.Length * 4]; Buffer.BlockCopy(v, 0, bytes, 0, bytes.Length); File.WriteAllBytes(Path.Combine(save, name), bytes); }
            Save($"{it.Id}.legacy-{na}.f32", a); Save($"{it.Id}.legacy-{nb}.f32", b);
        }
        double summed = 0, worst = 1; int equal = 0;
        if (error == null)
            for (int r = 0; r < span; r++)
            {
                double ab = 0, aa = 0, bb = 0; bool same = true;
                for (int i = 0; i < width; i++)
                {
                    double x = a[(long)r * width + i], y = b[(long)r * width + i];
                    ab += x * y; aa += x * x; bb += y * y;
                    same &= BitConverter.SingleToInt32Bits(a[(long)r * width + i]) == BitConverter.SingleToInt32Bits(b[(long)r * width + i]);
                }
                double c = aa == 0 && bb == 0 ? 1 : ab / Math.Sqrt(aa * bb);
                summed += 1 - c; worst = Math.Min(worst, c); if (same) equal++;
            }
        Console.WriteLine($"[probe] {it.Id}: {grid.PatchRows}x{grid.PatchColumns} patches, {span} rows; legacy {na} vs {nb}: summed 1-cos {summed:E3}, worst cos {worst:F8}, {equal} rows bit-equal{(error == null ? "" : "; " + error)}");
        results.Add(new { id = it.Id, span, lanes = $"{na}~{nb}", summed_one_minus_cos = summed, worst_cos = worst, rows_bit_equal = equal, error });
    }
    File.WriteAllText(outPath, JsonSerializer.Serialize(new { mmproj, results }, json));
    return;
}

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
Console.Error.WriteLine("usage: towers <mmproj> <prompts.json> <out.json> | answers <model> <mmproj> <prompts.json> <out.json>");
return;
