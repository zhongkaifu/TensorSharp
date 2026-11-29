// A/B probe for Wan video generation through the public model API only (ModelBase.Create and
// IVideoGenerationModel.GenerateVideo), so the same source builds against any tree: the retired WanVideoPipeline and
// the diffusion runtime alike. Each case records the decoded frames' SHA-256 (their F32 bits, frame-major), the
// phase events and the timings in a JSON report; --dump writes the frames' F32 RGB (frame-major HWC) for PSNR.
//
//   dotnet run -c Release --project eng/validation/WanAbProbe -- run --model <dit.gguf> --backend ggml_cuda
//       --cases cases.json --output <dir> [--label legacy] [--repeats 1] [--only name,name] [--dump 1]
//   dotnet run -c Release --project eng/validation/WanAbProbe -- compare --a <a.f32> --b <b.f32>
//
// cases.json: [{ "name": "t2v", "prompt": "...", "width": 832, "height": 480, "frames": 33, "seed": 7, "steps": 4,
//               "cfg": 0, "cfg2": 0, "shift": 0, "sampler": null, "image": null, "negativePrompt": null,
//               "cfgCacheStride": 0 }]
// LoRA plug-ins come from TS_LORAS (the environment channel every host uses). On CUDA each case also records the device
// allocator's peak live bytes (peak_live_mib: allocated, not the pool's cached free blocks nvidia-smi also counts).
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using TensorSharp.Models;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;

string mode = args.Length > 0 ? args[0] : throw new ArgumentException("run | compare");
var options = new Dictionary<string, string>(StringComparer.Ordinal);
for (int i = 1; i < args.Length; i += 2)
    if (i + 1 >= args.Length || !args[i].StartsWith("--") || !options.TryAdd(args[i][2..], args[i + 1]))
        throw new ArgumentException("Expected unique --option value pairs.");
string Required(string name) => options.GetValueOrDefault(name) ?? throw new ArgumentException("Missing --" + name);

if (mode == "compare") return Compare(Required("a"), Required("b"));
if (mode != "run") throw new ArgumentException("run | compare");

string model = Path.GetFullPath(Required("model"));
BackendType backend = Enum.Parse<BackendType>(Required("backend").Replace("_", ""), true);
string outputDir = Path.GetFullPath(Required("output"));
string label = options.GetValueOrDefault("label", "run");
int repeats = int.Parse(options.GetValueOrDefault("repeats", "1"), CultureInfo.InvariantCulture);
bool dump = options.GetValueOrDefault("dump", "0") == "1";
var only = options.TryGetValue("only", out string? names) ? names.Split(',').ToHashSet(StringComparer.Ordinal) : null;
Directory.CreateDirectory(outputDir);
var cases = JsonNode.Parse(File.ReadAllText(Required("cases")))!.AsArray();
static string? Str(JsonNode? n) => n?.GetValue<string>();
static int Int(JsonNode? n, int fallback) => n == null ? fallback : n.GetValue<int>();
static float Flt(JsonNode? n) => n == null ? 0f : n.GetValue<float>();

var clock = Stopwatch.StartNew();
using ModelBase loaded = ModelBase.Create(model, backend);
double factoryMs = clock.Elapsed.TotalMilliseconds;
if (loaded is not IVideoGenerationModel video) throw new InvalidOperationException("Not a video model: " + loaded.GetType().Name);
Console.WriteLine($"[ab] {label}: {loaded.GetType().FullName} on {backend}, factory {factoryMs:F0} ms");
// The model's device allocator (ModelBase's own field, read by reflection so the probe builds against any tree): on CUDA its live
// bytes (allocated, not the pool's cached free blocks, which nvidia-smi counts too) are sampled while each case runs.
object allocator = typeof(ModelBase).GetField("_allocator", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?.GetValue(loaded);
var liveBytes = allocator?.GetType().GetProperty("LiveBytes");
var report = new JsonObject
{
    ["label"] = label, ["model"] = model, ["backend"] = backend.ToString(), ["factory_ms"] = factoryMs,
    ["loras"] = Environment.GetEnvironmentVariable("TS_LORAS") ?? "", ["started_utc"] = DateTimeOffset.UtcNow.ToString("O"),
    ["runs"] = new JsonArray(),
};
void Save() => File.WriteAllText(Path.Combine(outputDir, label + ".json"), report.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
Save();
for (int repeat = 0; repeat < repeats; repeat++)
foreach (JsonNode? node in cases)
{
    var c = node!.AsObject();
    string name = Str(c["name"]) ?? throw new ArgumentException("a case needs a name");
    if (only != null && !only.Contains(name)) continue;
    var p = new VideoGenerationParams
    {
        Width = Int(c["width"], 0), Height = Int(c["height"], 0), Frames = Int(c["frames"], 0), Fps = Int(c["fps"], 0),
        Seed = c["seed"]?.GetValue<long>() ?? 7, Steps = Int(c["steps"], 0), CfgScale = Flt(c["cfg"]), CfgScale2 = Flt(c["cfg2"]),
        FlowShift = Flt(c["shift"]), Sampler = Str(c["sampler"])!, ImagePath = Str(c["image"])!, NegativePrompt = Str(c["negativePrompt"])!,
        CfgCacheStride = Int(c["cfgCacheStride"], 0),
    };
    var events = new JsonArray();
    var phaseStart = new Dictionary<string, double>(StringComparer.Ordinal);
    long peakLive = 0;
    using var sampling = new CancellationTokenSource();
    Thread sampler = null;
    if (liveBytes != null)
    {
        sampler = new Thread(() =>
        {
            while (!sampling.IsCancellationRequested)
            {
                try { peakLive = Math.Max(peakLive, (long)liveBytes.GetValue(allocator)!); } catch { }
                Thread.Sleep(10);
            }
        }) { IsBackground = true };
        sampler.Start();
    }
    var run = Stopwatch.StartNew();
    double firstStep = -1, lastStep = -1;
    p.OnStep = (step, total) =>
    {
        double t = run.Elapsed.TotalSeconds;
        if (step == 1) firstStep = t;
        lastStep = t;
    };
    p.OnProgress = e =>
    {
        if (e.Heartbeat) return;
        if (!phaseStart.ContainsKey(e.Phase)) phaseStart[e.Phase] = run.Elapsed.TotalSeconds;
        if (e.Phase != "denoise" || e.Detail == "step done")
            events.Add(new JsonObject { ["t"] = run.Elapsed.TotalSeconds, ["phase"] = e.Phase, ["step"] = e.Step, ["detail"] = e.Detail });
    };
    Console.WriteLine($"[ab] {label} {name} (repeat {repeat + 1}/{repeats})");
    var result = video.GenerateVideo(Str(c["prompt"]) ?? "", p);
    sampling.Cancel();
    sampler?.Join();
    double wall = run.Elapsed.TotalSeconds;
    using var sha = SHA256.Create();
    long values = 0;
    FileStream? raw = null;
    string rawPath = Path.Combine(outputDir, $"{label}.{name}.r{repeat}.f32");
    if (dump) raw = File.Create(rawPath);
    foreach (var frame in result.Frames)
    {
        byte[] bytes = new byte[frame.Pixels.Length * sizeof(float)];
        Buffer.BlockCopy(frame.Pixels, 0, bytes, 0, bytes.Length);
        sha.TransformBlock(bytes, 0, bytes.Length, null, 0);
        raw?.Write(bytes);
        values += frame.Pixels.Length;
    }
    sha.TransformFinalBlock(Array.Empty<byte>(), 0, 0);
    raw?.Dispose();
    double Phase(string phase) => phaseStart.TryGetValue(phase, out double t) ? t : -1;
    var entry = new JsonObject
    {
        ["name"] = name, ["repeat"] = repeat, ["wall_s"] = wall, ["frames"] = result.Frames.Length,
        ["width"] = result.Frames[0].Width, ["height"] = result.Frames[0].Height, ["fps"] = result.Fps, ["seed"] = result.Seed,
        ["sha256"] = Convert.ToHexStringLower(sha.Hash!), ["values"] = values,
        ["text_encode_at_s"] = Phase("text-encode"), ["image_encode_at_s"] = Phase("image-encode"),
        ["first_step_at_s"] = firstStep, ["last_step_at_s"] = lastStep, ["decode_at_s"] = Phase("vae-decode"),
        ["denoise_s"] = lastStep >= 0 && firstStep >= 0 ? lastStep - Math.Max(Phase("image-encode"), Phase("text-encode")) : -1,
        ["decode_s"] = Phase("vae-decode") >= 0 ? wall - Phase("vae-decode") : -1,
        ["raw"] = dump ? rawPath : null, ["peak_live_mib"] = liveBytes != null ? peakLive >> 20 : null, ["events"] = events,
    };
    report["runs"]!.AsArray().Add(entry);
    Save();
    Console.WriteLine($"[ab] {label} {name}: {wall:F2}s, sha {entry["sha256"]}");
}
return 0;

static int Compare(string a, string b)
{
    using var fa = File.OpenRead(a);
    using var fb = File.OpenRead(b);
    if (fa.Length != fb.Length) { Console.WriteLine($"size differs: {fa.Length} vs {fb.Length}"); return 1; }
    var ba = new byte[1 << 22]; var bb = new byte[1 << 22];
    double se = 0, maxAbs = 0; long n = 0, differ = 0;
    int read;
    while ((read = fa.Read(ba, 0, ba.Length)) > 0)
    {
        fb.ReadExactly(bb, 0, read);
        for (int i = 0; i < read; i += 4)
        {
            float x = BitConverter.ToSingle(ba, i), y = BitConverter.ToSingle(bb, i);
            if (BitConverter.SingleToInt32Bits(x) != BitConverter.SingleToInt32Bits(y)) differ++;
            double d = Math.Clamp(x, 0f, 1f) - Math.Clamp(y, 0f, 1f);
            se += d * d; maxAbs = Math.Max(maxAbs, Math.Abs(d)); n++;
        }
    }
    double mse = se / Math.Max(1, n);
    double psnr = mse == 0 ? double.PositiveInfinity : 10 * Math.Log10(1.0 / mse);
    Console.WriteLine(JsonSerializer.Serialize(new { values = n, differing = differ, psnr_db = double.IsInfinity(psnr) ? 999 : psnr, max_abs = maxAbs }));
    return 0;
}
