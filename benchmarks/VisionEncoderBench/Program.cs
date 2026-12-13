// Standalone vision-encoder benchmark + correctness checksum harness.
//
// Loads a single model's vision encoder (no language model), preprocesses a test
// image, runs the encoder Encode() N times and reports per-encode latency plus a
// reproducible output checksum so an optimization can be proven equivalent.
//
// The encoder is built on a GGML CPU allocator, which is what TensorSharp uses
// for the ggml_cpu / ggml_cuda backends (allocator is GgmlAllocator =>
// _useNativeAttention = true). The scalar CPU loops we optimize (patch-embed
// conv, RoPE, pooling) run on the CPU regardless of backend, so this isolates
// exactly the work being optimized.
//
// Env knobs:
//   TS_VBENCH_TYPE    gemma4 | mistral3 | qwen35 | muse-glimmer (gemma4, qwen35 and muse-glimmer: the towers as graph
//                     programs on the allocator's executor) (default gemma4; TS_VBENCH_PRECISE=1 runs the Gemma 4 tower
//                     with EmbeddingGemma 2's F32 arithmetic)
//   TS_VBENCH_MMPROJ  path to the mmproj .gguf
//   TS_VBENCH_IMAGE   path to a test image (default imgs/banner_1.png)
//   TS_VBENCH_ITERS   timed iterations (default 5)
//   TS_VBENCH_WARMUP  warmup iterations (default 1)
//   TS_VBENCH_QWEN3VL 1: the qwen35 tower (QwenVLVisionTower, graph programs on the allocator's executor) as Qwen3-VL
//                     runs it (DeepStack taps, exact-GELU mergers)
//   minimax-h3        TS_VBENCH_TYPE=minimax-h3: MiniMax-H3's vision tower (TS_VBENCH_MMPROJ is its text-encoder GGUF,
//                     which stores the tower) through MiniMaxH3VisionEncoder; the output is each token's merged row, then
//                     its three DeepStack rows (TS_QWEN_VISION_DUMP's layout). TS_VBENCH_PIXELS_OUT and TS_VBENCH_DUMP feed
//                     eng/minimax-h3-vision-reference.py and eng/validation/compare-vision-embeddings.py (--width 5120).
using System.Diagnostics;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.MLX;
using TensorSharp.Models;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Models.QwenImage;
using TensorSharp.Runtime;

static string Env(string k, string fallback)
{
    string s = Environment.GetEnvironmentVariable(k);
    return string.IsNullOrEmpty(s) ? fallback : s;
}
static int EnvInt(string k, int fallback)
{
    string s = Environment.GetEnvironmentVariable(k);
    return !string.IsNullOrEmpty(s) && int.TryParse(s, out int v) ? v : fallback;
}

string type = Env("TS_VBENCH_TYPE", "gemma4").ToLowerInvariant();
string image = Env("TS_VBENCH_IMAGE", @"C:\Works\TensorSharp\imgs\banner_1.png");
int iters = EnvInt("TS_VBENCH_ITERS", 5);
int warmup = EnvInt("TS_VBENCH_WARMUP", 1);

string mmproj = Env("TS_VBENCH_MMPROJ", type switch
{
    "mistral3" => @"C:\Works\models\Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf",
    "qwen35" => @"C:\Works\models\Qwen3.6-35B-A3B-mmproj-F16.gguf",
    "muse-glimmer" or "muse_glimmer" => @"C:\Works\models\muse-glimmer\mmproj-Muse-Glimmer-30B-Q8_0.gguf",
    _ => @"C:\Works\models\mmproj-Gemma4-F16.gguf",
});

Console.WriteLine($"[vbench] type={type} mmproj={Path.GetFileName(mmproj)} image={Path.GetFileName(image)} iters={iters} warmup={warmup}");
if (!File.Exists(mmproj)) { Console.WriteLine($"[vbench] missing mmproj: {mmproj}"); return; }
if (!File.Exists(image)) { Console.WriteLine($"[vbench] missing image: {image}"); return; }

// TS_VBENCH_BACKEND selects the allocator the encoder is built on:
//   cpu        (default) GGML CPU allocator      — the ggml_cpu backend
//   ggml_metal           GGML Metal allocator     — the ggml_metal backend
//   ggml_cuda            GGML CUDA allocator     — the ggml_cuda backend
//   ggml_vulkan          GGML Vulkan allocator   — the ggml_vulkan backend
//   cuda                 direct CudaAllocator    — TensorSharp's own CUDA backend
//   mlx                  MlxAllocator            — the mlx backend
//   managed              CpuAllocator            — the managed cpu backend
// "cuda" is what `--backend cuda` gives the server; the GGML choices give
// _useNativeAttention = true and go through the fused GGML graph. Comparing the
// checksums across these backends proves the optimized encoders are equivalent.
string backendName = Env("TS_VBENCH_BACKEND", "cpu").ToLowerInvariant();
IAllocator allocator;
GgmlContext context = null;
BackendType backendType;
if (backendName == "cuda")
{
    Console.WriteLine("[vbench] backend = direct CUDA (CudaAllocator)");
    allocator = new CudaAllocator(0);
    backendType = BackendType.Cuda;
}
else if (backendName == "mlx")
{
    Console.WriteLine("[vbench] backend = MLX (MlxAllocator)");
    allocator = new MlxAllocator();
    backendType = BackendType.Mlx;
}
else if (backendName == "managed")
{
    Console.WriteLine("[vbench] backend = managed (CpuAllocator)");
    allocator = new CpuAllocator(BlasEnum.DotNet);
    backendType = BackendType.Cpu;
}
else
{
    var ggmlBackend = backendName switch
    {
        "cpu" or "ggml_cpu" or "ggmlcpu" => GgmlBackendType.Cpu,
        "ggml_metal" or "ggmlmetal" or "metal" => GgmlBackendType.Metal,
        "ggml_cuda" or "ggmlcuda" => GgmlBackendType.Cuda,
        "ggml_vulkan" or "ggmlvulkan" => GgmlBackendType.Vulkan,
        _ => throw new ArgumentException(
            $"Unknown TS_VBENCH_BACKEND '{backendName}'. Expected cpu, ggml_metal, ggml_cuda, ggml_vulkan, cuda, mlx or managed."),
    };
    Console.WriteLine($"[vbench] ggml backend = {ggmlBackend}");
    context = new GgmlContext(new[] { 0 }, ggmlBackend);
    allocator = new GgmlAllocator(context, 0);
    backendType = ggmlBackend switch
    {
        GgmlBackendType.Metal => BackendType.GgmlMetal,
        GgmlBackendType.Cuda => BackendType.GgmlCuda,
        GgmlBackendType.Vulkan => BackendType.GgmlVulkan,
        _ => BackendType.GgmlCpu,
    };
}

// Each model's encoder exposes a uniform Encode(pixels, dimA, dimB) -> Tensor.
// We wrap construction + preprocessing per type and return a closure that runs
// one encode, plus a label describing the geometry.
Func<Tensor> encodeOnce;
string geom;
IDisposable encoder = null;
float[] lastPixels = null;

switch (type)
{
    case "muse-glimmer":
    case "muse_glimmer":
    {
        using var gguf = new GgufFile(mmproj);
        var enc = new MuseGlimmerVisionTower(gguf, allocator, backendType);
        encoder = enc;
        var (pixels, w, h) = enc.ImageProcessor.ProcessImage(image);
        int rawPatches = (w / enc.PatchSize) * (h / enc.PatchSize);
        geom = $"{w}x{h}, patch={enc.PatchSize}, merge={enc.MergeSize}, rawPatches={rawPatches}, " +
            $"mergedTokens={rawPatches / (enc.MergeSize * enc.MergeSize)}, executor={enc.Graph.Executor.GetType().Name}";
        encodeOnce = () => enc.Encode(pixels, w, h);
        break;
    }
    case "minimax-h3":
    case "minimax_h3":
    {
        var gguf = new GgufFile(mmproj);   // the tower's weights stay in this file's mapping: open for the run
        var enc = new MiniMaxH3VisionEncoder(gguf, backendType, allocator);
        encoder = new DisposeAll(enc, gguf);
        RgbImage fitted = MiniMaxH3VisionEncoder.FitForVision(ImageIO.Load(image));
        lastPixels = MiniMaxH3VisionEncoder.TowerPixels(fitted);
        int tokens = fitted.Width / MiniMaxH3VisionEncoder.Factor * (fitted.Height / MiniMaxH3VisionEncoder.Factor);
        geom = $"{fitted.Width}x{fitted.Height}, patch={MiniMaxH3VisionEncoder.PatchSize}, blocks={enc.NumBlocks}, tokens={tokens}";
        var host = new CpuAllocator(BlasEnum.DotNet);
        encodeOnce = () =>
        {
            MiniMaxH3VisionOutput o = enc.Encode(fitted);
            int width = enc.OutDim, parts = 1 + o.DeepStack.Length;
            var rows = new float[(long)o.TokenCount * width * parts];
            for (int t = 0; t < o.TokenCount; t++)
            {
                Array.Copy(o.Merged, (long)t * width, rows, (long)t * parts * width, width);
                for (int d = 0; d < o.DeepStack.Length; d++)
                    Array.Copy(o.DeepStack[d], (long)t * width, rows, ((long)t * parts + 1 + d) * width, width);
            }
            var result = new Tensor(host, DType.Float32, o.TokenCount, (long)width * parts);
            result.SetElementsAsFloat(rows);
            return result;
        };
        break;
    }
    case "mistral3":
    {
        var enc = new Mistral3VisionEncoder(mmproj, allocator);
        encoder = enc;
        var proc = new Mistral3ImageProcessor(enc.ImageSize, enc.PatchSize);
        var (pixels, w, h) = proc.ProcessImage(image);
        geom = $"{w}x{h}, patch={enc.PatchSize}, merge={enc.SpatialMergeSize}";
        encodeOnce = () => enc.Encode(pixels, w, h);
        break;
    }
    case "qwen35":
    {
        // TS_VBENCH_QWEN3VL=1: the tower as the Qwen3-VL chat models run it (exact-GELU mergers, the DeepStack taps
        // concatenated to the output).
        bool qwen3vl = Env("TS_VBENCH_QWEN3VL", "0") == "1";
        var enc = new QwenVLVisionTower(mmproj, allocator, backendType, mergerGeluErf: qwen3vl);
        if (qwen3vl)
        {
            enc.ConcatenateDeepStack = true;
        }
        encoder = enc;
        var proc = new Qwen35ImageProcessor(enc.PatchSize, enc.SpatialMergeSize);
        var (pixels, resH, resW) = proc.ProcessImage(image);
        geom = $"{resW}x{resH}, patch={enc.PatchSize}, merge={enc.SpatialMergeSize}, executor={enc.Graph.Executor.GetType().Name}";
        encodeOnce = () => enc.Encode(pixels, resH, resW);
        // TS_VBENCH_PAIRS=N: N video pairs through EncodeVideoPairs (pair k: the image rolled right by 32k and 32k + 16
        // columns), returned as one [N * tokens, width] tensor; TS_QWEN_VISION_BATCH_PATCHES sets the patches stacked a
        // program, as it does for the server.
        int pairs = EnvInt("TS_VBENCH_PAIRS", 0);
        if (pairs > 0)
        {
            float[] Roll(int columns)
            {
                var rolled = new float[pixels.Length];
                for (int c = 0; c < 3; c++)
                    for (int y = 0; y < resH; y++)
                    {
                        int row = (c * resH + y) * resW;
                        for (int x = 0; x < resW; x++)
                            rolled[row + (x + columns) % resW] = pixels[row + x];
                    }
                return rolled;
            }
            var firsts = Enumerable.Range(0, pairs).Select(k => Roll(32 * k)).ToList();
            var seconds = Enumerable.Range(0, pairs).Select(k => Roll(32 * k + 16)).ToList();
            geom += $", {pairs} video pairs";
            encodeOnce = () =>
            {
                Tensor[] parts = enc.EncodeVideoPairs(firsts, seconds, resH, resW);
                long tokens = parts[0].Sizes[0];
                var all = new Tensor(allocator, DType.Float32, tokens * pairs, parts[0].Sizes[1]);
                for (int k = 0; k < pairs; k++)
                {
                    using (Tensor rows = all.Narrow(0, k * tokens, tokens))
                        Ops.Copy(rows, parts[k]);
                    parts[k].Dispose();
                }
                return all;
            };
        }
        break;
    }
    default: // gemma4
    {
        // TS_VBENCH_PRECISE=1: EmbeddingGemma 2's arithmetic ([0, 1] pixels, F32 products and attention).
        bool precise = Env("TS_VBENCH_PRECISE", "0") == "1";
        var enc = new Gemma4VisionTower(mmproj, allocator, inputPixelsInZeroToOneRange: precise, requireValidatedFloat32Precision: precise);
        encoder = enc;
        var proc = precise ? new Gemma4ImageProcessor(imageMean: new float[] { 0, 0, 0 }, imageStd: new float[] { 1, 1, 1 })
            : enc.IsUnified ? new Gemma4ImageProcessor(imageMean: enc.ImageMean, imageStd: enc.ImageStd) : new Gemma4ImageProcessor();
        var (pixels, w, h) = proc.ProcessImage(image);
        geom = $"{w}x{h}, unified={enc.IsUnified}, precise={precise}, executor={enc.Graph.Executor.GetType().Name}";
        lastPixels = pixels;
        encodeOnce = () => enc.Encode(pixels, w, h);
        break;
    }
}

Console.WriteLine($"[vbench] geometry: {geom}");
// TS_VBENCH_PIXELS_OUT=<file>: the pixels the encoder read (channel-first F32), for an independent reference.
if (Environment.GetEnvironmentVariable("TS_VBENCH_PIXELS_OUT") is { Length: > 0 } pixelsOut && lastPixels != null)
{
    using var stream = File.Create(pixelsOut);
    stream.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(lastPixels.AsSpan()));
    Console.WriteLine($"[vbench] pixels: {lastPixels.Length} values -> {pixelsOut}");
}

// Warmup (also builds caches: rope tables, transposed weights, position embd).
Tensor last = null;
for (int i = 0; i < warmup; i++)
{
    last?.Dispose();
    last = encodeOnce();
}

// Checksum the last warmup output for correctness comparison across versions.
using (var contig = Ops.NewContiguous(last))
{
    int n = (int)contig.ElementCount();
    float[] data = contig.GetElementsAsFloat(n);
    double sum = 0, sumsq = 0; float min = float.MaxValue, max = float.MinValue;
    for (int i = 0; i < n; i++)
    {
        float v = data[i];
        sum += v; sumsq += (double)v * v;
        if (v < min) min = v;
        if (v > max) max = v;
    }
    string shape = string.Join("x", contig.Sizes.ToArray());
    Console.WriteLine($"[vbench] output shape: {shape}  ({n} elems)");
    Console.WriteLine($"[vbench] CHECKSUM sum={sum:R} sumsq={sumsq:R} min={min:R} max={max:R}");
    Console.Write("[vbench] first8: ");
    for (int i = 0; i < Math.Min(8, n); i++) Console.Write($"{data[i]:R} ");
    Console.WriteLine();

    // TS_VBENCH_DUMP=<path> writes the raw f32 output so two backends can be
    // compared element-wise (cosine similarity / max abs delta) offline.
    string dumpPath = Environment.GetEnvironmentVariable("TS_VBENCH_DUMP");
    if (!string.IsNullOrEmpty(dumpPath))
    {
        using var fs = File.Create(dumpPath);
        using var bw = new BinaryWriter(fs);
        bw.Write(n);
        for (int i = 0; i < n; i++) bw.Write(data[i]);
        Console.WriteLine($"[vbench] wrote {n} floats to {dumpPath}");
    }
}
last?.Dispose();

// Timed iterations. Reading one output element forces the backend to drain
// (CudaStorage syncs its stream on host access); without it a device backend
// only queues work and the loop measures launch cost, not encode time.
var times = new List<double>();
for (int i = 0; i < iters; i++)
{
    var sw = Stopwatch.StartNew();
    var outp = encodeOnce();
    _ = outp.Storage.GetElementAsFloat(outp.StorageOffset);
    sw.Stop();
    outp.Dispose();
    times.Add(sw.Elapsed.TotalMilliseconds);
    Console.WriteLine($"[vbench] iter {i + 1}: {sw.Elapsed.TotalMilliseconds:F1} ms");
}
times.Sort();
double median = times[times.Count / 2];
double mean = times.Sum() / times.Count;
Console.WriteLine($"[vbench] RESULT median={median:F1} ms  mean={mean:F1} ms  min={times[0]:F1} ms  max={times[^1]:F1} ms");
encoder?.Dispose();
// Some optimized encoder paths hand short-lived tensors to finalizable storage
// wrappers. Drain those before ggml-metal's process-wide device destructor checks
// that its residency sets are empty; otherwise a successful benchmark exits 134.
encodeOnce = null;
GC.Collect();
GC.WaitForPendingFinalizers();
GC.Collect();
if (context != null)
    GgmlBasicOps.Shutdown();

/// <summary>Disposes its members in order (an encoder, then the file it reads).</summary>
sealed class DisposeAll(params IDisposable[] members) : IDisposable
{
    public void Dispose()
    {
        foreach (IDisposable m in members) m.Dispose();
    }
}
