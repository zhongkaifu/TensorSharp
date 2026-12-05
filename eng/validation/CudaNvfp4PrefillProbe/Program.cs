// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Graph;

// Synchronized graph diagnostic, not a model benchmark or a CUDA-event kernel timer.
var options = new Dictionary<string, string>(StringComparer.Ordinal);
for (int i = 0; i < args.Length; i += 2)
{
    if (i + 1 >= args.Length || !args[i].StartsWith("--", StringComparison.Ordinal))
        throw new ArgumentException("Expected --rows 1024,4096 --warmup 5 --pairs 7 --device 0 --output PATH.");
    if (!options.TryAdd(args[i][2..], args[i + 1])) throw new ArgumentException("Duplicate option " + args[i]);
}
foreach (string name in options.Keys)
    if (name is not ("rows" or "warmup" or "pairs" or "device" or "output"))
        throw new ArgumentException("Unknown option --" + name);
int Number(string name, int fallback) => int.Parse(options.GetValueOrDefault(name, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
int warmup = Number("warmup", 5), pairs = Number("pairs", 7), device = Number("device", 0);
int[] rowCounts = options.GetValueOrDefault("rows", "1024,4096").Split(',').Select(value => int.Parse(value, CultureInfo.InvariantCulture)).ToArray();
if (warmup < 5 || pairs < 7 || device < 0 || rowCounts.Length == 0 || rowCounts.Any(rows => rows is < 32 or > 4096))
    throw new ArgumentOutOfRangeException(nameof(args), "Require at least five warmup pairs, seven measured pairs, and 32–4096 rows.");
string outputPath = Path.GetFullPath(options.GetValueOrDefault("output", "artifacts/cuda-nvfp4-prefill/results.json"));
Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);

const int experts = 256, used = 8, width = 2048, output = 512, nvfp4 = 40;
var cases = new List<object>();
using var allocator = new CudaAllocator(device) { Nvfp4PromptActivations = Nvfp4PromptActivations.Fp4 };
var members = new ExpertWeight[experts];
using var weightsHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
try
{
    for (int expert = 0; expert < experts; expert++)
    {
        byte[] bytes = Nvfp4Rows(output, width, expert + 901);
        weightsHash.AppendData(bytes);
        IntPtr pointer = Marshal.AllocHGlobal(bytes.Length);
        members[expert] = new ExpertWeight(pointer, width, output, bytes.Length);
        Marshal.Copy(bytes, 0, pointer, bytes.Length);
        CudaQuantizedOps.PreloadQuantizedWeight(allocator, pointer, pointer, nvfp4, width, output, bytes.Length);
    }
    string weightSha256 = Convert.ToHexString(weightsHash.GetHashAndReset()).ToLowerInvariant();
    var weights = new ExpertStack(members);
    foreach (int rows in rowCounts)
    {
        using var input = new Tensor(allocator, DType.Float32, rows, 1, width);
        using var logits = new Tensor(allocator, DType.Float32, rows, experts);
        var random = new Random(7181 + rows);
        input.SetElementsAsFloat(Enumerable.Range(0, rows * width).Select(_ => random.NextSingle() * 2f - 1f).ToArray());
        input.Storage.EnsureDeviceCurrent();
        var graph = new GraphProgramBuilder(record: true);
        int w = graph.Leaf(GraphLeafRole.Weight, nvfp4, [width, output, experts], IntPtr.Zero, weights.Bytes, weights);
        int x = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, 1, rows], IntPtr.Zero, input.ElementCount() * 4);
        int scores = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [experts, rows], IntPtr.Zero, logits.ElementCount() * 4);
        graph.BeginFused(GraphFusion.MoeSelect, [scores], [used, 0]);
        int probabilities = graph.Op(GraphOp.SoftMaxExt, scores);
        int ids = graph.Op(GraphOp.TopK, [probabilities], [used]);
        int table = graph.Op(GraphOp.Reshape, [probabilities], [1, experts, rows]);
        int routeWeights = graph.Op(GraphOp.GetRows, table, ids);
        graph.EndFused([ids, routeWeights]);
        graph.Output(graph.Op(GraphOp.MulMatId, [w, x, ids]), (long)rows * used * output);
        GraphProgram program = graph.ToProgram(replayable: false, reorder: false);
        using var off = Executor(allocator, false);
        using var on = Executor(allocator, true);
        using var offPlan = off.Compile(program);
        using var onPlan = on.Compile(program);
        ((IGraphTensorOutputs)offPlan).KeepTensors = true;
        ((IGraphTensorOutputs)onPlan).KeepTensors = true;
        var measurements = new List<object>();
        var offTimes = new List<double>();
        var onTimes = new List<double>();
        for (int pair = -warmup; pair < pairs; pair++)
        {
            // Upload once before either arm and vary routes between pairs. Both arms see the same resident inputs.
            logits.SetElementsAsFloat(Enumerable.Range(0, rows * experts).Select(_ => random.NextSingle() * 4f - 2f).ToArray());
            logits.Storage.EnsureDeviceCurrent();
            allocator.Synchronize();
            bool onFirst = ((pair + warmup) & 1) != 0;
            var first = Run(onFirst ? onPlan : offPlan);
            var second = Run(onFirst ? offPlan : onPlan);
            using Tensor firstOutput = first.Result;
            using Tensor secondOutput = second.Result;
            float[] expected = firstOutput.GetElementsAsFloat(checked(rows * used * output));
            float[] actual = secondOutput.GetElementsAsFloat(expected.Length);
            for (int i = 0; i < expected.Length; i++)
                if (!float.IsFinite(expected[i]) || BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                    throw new InvalidOperationException($"rows={rows}, pair={pair}, output={i}: outputs differ or are non-finite ({expected[i]:R}, {actual[i]:R}).");
            long expectedCalls = pair + warmup + 1;
            if (Counter(on, "DeviceNvfp4PrefillProducts") != expectedCalls || Counter(on, "DeviceNvfp4PrefillPlans") != expectedCalls
                || Counter(off, "DeviceNvfp4PrefillProducts") != 0 || Counter(on, "MoeSelectRegions") != expectedCalls
                || Counter(off, "MoeSelectRegions") != expectedCalls)
                throw new InvalidOperationException("The requested device routing/product path did not execute exactly once per graph.");
            if (pair >= 0)
            {
                double offMs = onFirst ? second.Milliseconds : first.Milliseconds, onMs = onFirst ? first.Milliseconds : second.Milliseconds;
                offTimes.Add(offMs); onTimes.Add(onMs);
                measurements.Add(new { pair, order = onFirst ? "on,off" : "off,on", off_ms = offMs, on_ms = onMs, bitwise_equal = true });
                Console.WriteLine($"rows={rows} pair={pair} off={offMs:F4}ms on={onMs:F4}ms bitwise_equal=true");
            }
        }
        cases.Add(new { rows, experts, selected_experts = used, input_width = width, output_width = output,
            input_seed = 7181 + rows, router_distribution = "independent uniform random logits; not a traced model distribution",
            warmup_pairs = warmup, measured_pairs = pairs, off_median_ms = Median(offTimes), on_median_ms = Median(onTimes),
            median_speedup = Median(offTimes) / Median(onTimes), measurements,
            device_prefill_products = Counter(on, "DeviceNvfp4PrefillProducts"), device_prefill_plans = Counter(on, "DeviceNvfp4PrefillPlans"),
            all_outputs_bitwise_equal = true, synthetic_weight_sha256 = weightSha256 });

        (Tensor Result, double Milliseconds) Run(IGraphPlan plan)
        {
            var watch = Stopwatch.StartNew();
            if (!plan.Run([x, scores], [IntPtr.Zero, IntPtr.Zero], [input.ElementCount() * 4, logits.ElementCount() * 4], [input, logits]))
                throw new InvalidOperationException(plan.LastError);
            Tensor result = ((IGraphTensorOutputs)plan).TakeOutput(0);
            allocator.Synchronize();
            watch.Stop();
            return (result, watch.Elapsed.TotalMilliseconds);
        }
    }
    var report = new { status = "ok", protocol = "synthetic_nvfp4_routed_product", device,
        scope = "Synchronized graph wall time: GPU router, routing, gather, activation quantization, one expert projection, and row restoration. Excludes weight/input upload and output readback validation. No CUDA graph capture. Not a model TTFT, pure-kernel time, or model-quality result.",
        utc = DateTimeOffset.UtcNow,
        environment = new[] { "TS_CUDA_NVFP4_GROUPED_EXPERTS", "TS_CUDA_NVFP4_GROUPED_SHORT", "TS_CUDA_NVFP4_GROUPED_REUSE_INPUT", "TS_CUDA_NVFP4_DEVICE_EXPERTS", "TENSORSHARP_CUDA_POOL_LARGE_MB" }
            .ToDictionary(name => name, Environment.GetEnvironmentVariable), cases };
    File.WriteAllText(outputPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }) + "\n");
    Console.WriteLine(outputPath);
}
finally
{
    foreach (ExpertWeight? member in members)
        if (member != null) { CudaQuantizedOps.ReleaseQuantizedWeight(allocator, member.CacheKey); Marshal.FreeHGlobal(member.Data); }
}

static CudaGraphExecutor Executor(CudaAllocator allocator, bool enabled)
{
    string? previous = Environment.GetEnvironmentVariable("TS_CUDA_NVFP4_DEVICE_PREFILL");
    try
    {
        Environment.SetEnvironmentVariable("TS_CUDA_NVFP4_DEVICE_PREFILL", enabled ? "1" : "0");
        return new CudaGraphExecutor(allocator);
    }
    finally { Environment.SetEnvironmentVariable("TS_CUDA_NVFP4_DEVICE_PREFILL", previous); }
}
static long Counter(CudaGraphExecutor executor, string name)
    => (long)(typeof(CudaGraphExecutor).GetProperty(name, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(executor)
        ?? throw new MissingMemberException(typeof(CudaGraphExecutor).FullName, name));
static double Median(IEnumerable<double> values)
{
    double[] sorted = values.Order().ToArray();
    return (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
}
static byte[] Nvfp4Rows(int rows, int columns, int seed)
{
    var bytes = new byte[checked(rows * (columns / 64) * 36)];
    uint state = unchecked(0x9e3779b9u * (uint)seed);
    for (int i = 0; i < bytes.Length; i++) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; bytes[i] = (byte)state; }
    for (int block = 0; block < bytes.Length; block += 36)
        for (int scale = 0; scale < 4; scale++) bytes[block + scale] = (byte)(((4 + bytes[block + scale] % 7) << 3) | (bytes[block + scale] & 7));
    return bytes;
}
sealed record ExpertWeight(IntPtr Data, long Ne0, long Ne1, long Bytes) : IGraphWeight
{
    public int Format => 40;
    public long Ne2 => 1;
    public IntPtr CacheKey => Data;
}
sealed record ExpertStack(ExpertWeight[] Members) : IGraphExpertWeights
{
    public int Format => 40;
    public long Ne0 => Members[0].Ne0;
    public long Ne1 => Members[0].Ne1;
    public long Ne2 => Members.Length;
    public long Bytes => Members[0].Bytes * Ne2;
    public IntPtr Data => IntPtr.Zero;
    public IntPtr CacheKey => Members[0].CacheKey;
    public IGraphWeight Expert(int index) => Members[index];
}
