// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's vision encode time (docs/design/glm53flash-unified.md stage S7: the runtime's tower at most the legacy's x
/// 1.02), ABBA: the legacy <see cref="GlmNextVisionEncoder"/> (A) against the graph tower
/// (<see cref="QwenVLVisionTower.FromGlmOcr(string, IAllocator, BackendType)"/>, B) on the same backend, three rounds of A B B A
/// per image size after one warm-up encode each, median and range per arm, and the rows' distance from the legacy's. The tower
/// is the published mmproj's geometry (<see cref="QwenVLSyntheticMmprojBuilder.GlmOcrSpec.Production"/>: 24 blocks of 1024,
/// 16 heads of 64, FFN 4096, the merger to 6144 through 6144, BF16 matrices; synthetic values: the timing does not depend on
/// them) or the real mmproj where TS_TEST_GLM53_MMPROJ names it (the VM). Candidates of the tower's precision policy run by name
/// (the default is the policy the tower ships). Bench: run by eng/validation/glm5next-vision-mac.sh and -vm.sh.
/// </summary>
[Trait("Category", "Bench")]
public sealed class Glm5NextVisionSpeedTests(ITestOutputHelper output) : IDisposable
{
    internal const string EnvMmproj = "TS_TEST_GLM53_MMPROJ";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-vision-speed-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>Canvas sizes (multiples of 28): 1,024, 3,072 and 6,912 patches (256, 768 and 1,728 rows).</summary>
    private static readonly (int Height, int Width)[] Sizes = { (448, 448), (672, 896), (1008, 1344) };

    private const int Rounds = 3;

    /// <summary>The mmproj every bench of the process reads: the real one where named, else the production-width synthetic one,
    /// written once a process (deleted at exit).</summary>
    private static readonly Lazy<string> s_mmproj = new(() =>
    {
        string real = Environment.GetEnvironmentVariable(EnvMmproj);
        if (!string.IsNullOrEmpty(real))
        {
            Assert.True(File.Exists(real), $"{EnvMmproj} names no file: {real}");
            return real;
        }
        string dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-vision-speed-" + Guid.NewGuid().ToString("N"));
        string path = QwenVLSyntheticMmprojBuilder.WriteGlmOcr(Path.Combine(dir, "glm-ocr-production.gguf"),
            QwenVLSyntheticMmprojBuilder.GlmOcrSpec.Production());
        AppDomain.CurrentDomain.ProcessExit += (_, _) => { try { Directory.Delete(dir, recursive: true); } catch (IOException) { } };
        return path;
    });

    private string Mmproj() => s_mmproj.Value;

    /// <summary>
    /// The legacy encoder, one a process and backend, kept for the process: the legacy leaves its native device-copy cache
    /// entries behind when disposed (its tensors' host bytes freed without releasing their wrapped buffers), so on ggml_metal a
    /// legacy encoder loaded again in the same process reads some of the freed pages (6.0e-3 relative L2 from its first load
    /// at the production widths; recorded by Glm5NextRuntimeVisionTests' reload test). Its first load is the oracle.
    /// </summary>
    private static readonly Dictionary<string, GlmNextVisionEncoder> s_legacy = new();

    private static GlmNextVisionEncoder Legacy(string path, IAllocator allocator)
    {
        lock (s_legacy)
        {
            string key = allocator is GgmlAllocator g ? $"ggml-{g.Context.BackendType}" : allocator.GetType().Name;
            if (!s_legacy.TryGetValue(key, out GlmNextVisionEncoder e)) s_legacy[key] = e = new GlmNextVisionEncoder(path, allocator);
            return e;
        }
    }

    /// <summary>The policy candidates by name: the shipped default for the backend and its variants.</summary>
    internal static QwenVLVisionTower.GlmOcrPolicy PolicyOf(string name, BackendType backend)
    {
        var d = QwenVLVisionTower.GlmOcrPolicy.For(backend);
        return name switch
        {
            "default" => d,
            "halfkv" => d with { HalfKv = true },
            "f32kv" => d with { HalfKv = false },
            "file" => d with { F32Weights = false },
            "f32" => d with { F32Weights = true },
            "file-halfkv" => d with { F32Weights = false, HalfKv = true },
            "f32-operands" => d with { ProductAccumulation = NetworkBuilder.PrecisionF32Value, ProductOperands = NetworkBuilder.PrecisionF32Value },
            // ggml_cuda: the legacy's arithmetic (ggml's own F32 products, the attention as F32-accumulated products); the shipped
            // default there since D27.
            "legacy" => new QwenVLVisionTower.GlmOcrPolicy { AttentionByProducts = true },
            // ggml_cuda: every product and the attention's two products exact F32 (Gemma 4's; the default until D27).
            "exact" => new QwenVLVisionTower.GlmOcrPolicy
            {
                AttentionByProducts = true, AttentionProductOperands = GraphProductPrecision.F32Operands,
                ProductAccumulation = NetworkBuilder.PrecisionF32Value, ProductOperands = NetworkBuilder.PrecisionF32Value,
            },
            // ggml_cuda: the Qwen-VL towers' (F16 operands, F32 sums; TensorSharp's tensor-core attention; BF16 as F16).
            "tensor-cores" => new QwenVLVisionTower.GlmOcrPolicy
            {
                F32Weights = false, BFloat16AsF16 = true, AttentionPrecision = GraphAttentionPrecision.TensorCores,
                ProductAccumulation = NetworkBuilder.PrecisionF32Value, ProductOperands = NetworkBuilder.PrecisionF16Value,
            },
            // MLX: F32 weights as they are (no nearest-TF32 rounding).
            "plain" => d with { NearestTf32 = false },
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "an unknown policy candidate"),
        };
    }

    [Glm5NextVisionBenchTheory(BackendType.GgmlCpu)]
    [InlineData("default", 2)]
    [InlineData("f32", 2)]
    public void EncodeTimeOnGgmlCpu(string policy, int sizes)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cpu), 0);
        Measure(BackendType.GgmlCpu, policy, allocator, allocator, sizes);
    }

    [Glm5NextVisionBenchTheory(BackendType.GgmlMetal)]
    [InlineData("default", 3)]
    [InlineData("f32kv", 3)]
    [InlineData("file-halfkv", 3)]
    [InlineData("f32-operands", 3)]
    public void EncodeTimeOnGgmlMetal(string policy, int sizes)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Metal), 0);
        Measure(BackendType.GgmlMetal, policy, allocator, allocator, sizes);
    }

    /// <summary>MLX (no legacy: the legacy refused it) against the legacy's Metal encoder on the same Mac.</summary>
    [Glm5NextVisionBenchTheory(BackendType.GgmlMetal)]
    [InlineData("default", 3)]
    [InlineData("plain", 3)]
    public void MlxEncodeTimeAgainstTheLegacyMetalEncoder(string policy, int sizes)
    {
        if (TestGates.MlxSkip != null) throw new InvalidOperationException($"MLX is unavailable: {TestGates.MlxSkip}");
        var metal = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Metal), 0);
        Measure(BackendType.Mlx, policy, metal, new TensorSharp.MLX.MlxAllocator(), sizes);
    }

    /// <summary>ggml_cuda (VM): the shipped policy and the candidates.</summary>
    [Glm5NextVisionBenchTheory(BackendType.GgmlCuda)]
    [InlineData("default", 3)]
    [InlineData("exact", 3)]
    [InlineData("tensor-cores", 3)]
    public void EncodeTimeOnGgmlCuda(string policy, int sizes)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        Measure(BackendType.GgmlCuda, policy, allocator, allocator, sizes);
    }

    /// <summary>Direct CUDA (VM): the legacy encoded on the managed CPU path there (its direct-CUDA engine had no tower), so one
    /// size (each legacy encode takes the managed CPU path's time).</summary>
    [Glm5NextVisionBenchTheory(BackendType.Cuda)]
    [InlineData("default", 1)]
    public void EncodeTimeOnDirectCuda(string policy, int sizes)
        => Measure(BackendType.Cuda, policy, new CpuAllocator(BlasEnum.DotNet), new TensorSharp.Cuda.CudaAllocator(0), sizes);

    private void Measure(BackendType backend, string policyName, IAllocator legacyAllocator, IAllocator allocator, int sizes)
    {
        string path = Mmproj();
        QwenVLVisionTower.GlmOcrPolicy policy = PolicyOf(policyName, backend);
        GlmNextVisionEncoder legacy = Legacy(path, legacyAllocator);
        using var tower = QwenVLVisionTower.FromGlmOcr(path, allocator, backend, executor: null, policy);
        output.WriteLine($"{Glm5NextGoldens.LaneKey(backend)}: policy '{policyName}' = {tower.Policy}; legacy on {legacyAllocator.GetType().Name}");
        foreach (var (h, w) in Sizes.Take(sizes))
        {
            float[] pixels = new Glm5NextVisionGoldens.Picture("speed", h, w, 7).Pixels();
            float[] Encode(Func<float[], int, int, Tensor> encode, out double ms)
            {
                long t0 = Stopwatch.GetTimestamp();
                using Tensor rows = encode(pixels, h, w);
                float[] values = rows.GetElementsAsFloat(checked((int)rows.ElementCount()));
                ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                return values;
            }
            float[] legacyRows = Encode(legacy.Encode, out double legacyWarm);
            float[] towerRows = Encode(tower.Encode, out double towerWarm);
            var a = new List<double>();
            var b = new List<double>();
            for (int r = 0; r < Rounds; r++)
            {
                Encode(legacy.Encode, out double ms); a.Add(ms);
                Encode(tower.Encode, out ms); b.Add(ms);
                Encode(tower.Encode, out ms); b.Add(ms);
                Encode(legacy.Encode, out ms); a.Add(ms);
            }
            double ma = Median(a), mb = Median(b);
            double spread = (a.Max() - a.Min()) / ma;
            var d = Glm5NextVisionGoldens.TowerDistance(new[] { legacyRows }, new[] { towerRows }, tower.ProjectionDim);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  {h}x{w} ({h / 14 * (w / 14)} patches, {legacyRows.Length / tower.ProjectionDim} rows): legacy {ma:F1} ms ({a.Min():F1}..{a.Max():F1}; " +
                $"spread {spread:P1}), runtime {mb:F1} ms ({b.Min():F1}..{b.Max():F1}): x{mb / ma:F3} " +
                $"({(mb <= 1.02 * ma ? "PASS" : "FAIL")} at x1.02); warm-up {legacyWarm:F0} / {towerWarm:F0} ms; rows vs the legacy's: min cos " +
                $"{d.MinCos:F9}, summed 1-cos {d.Summed:E3}, relL2 {d.WorstRelL2:E3}"));
        }
    }

    private static double Median(List<double> values)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        return sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
    }
}

/// <summary>
/// A GLM-5.3 Flash vision encode-time bench: runs on <paramref name="backend"/>'s lane (the GGML pin, or a CUDA device for
/// direct CUDA) and only when asked (TS_TEST_GLM53_VISION_BENCH=1, or TS_TEST_GLM53_MMPROJ naming the real mmproj): it writes a
/// 1.2 GB tower and keeps the legacy encoder of the production widths for its class, which the full suites should not carry.
/// Run by eng/validation/glm5next-vision-mac.sh and -vm.sh.
/// </summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class Glm5NextVisionBenchTheoryAttribute : TheoryAttribute
{
    public Glm5NextVisionBenchTheoryAttribute(BackendType backend)
    {
        bool asked = Environment.GetEnvironmentVariable("TS_TEST_GLM53_VISION_BENCH") == "1"
            || !string.IsNullOrEmpty(Environment.GetEnvironmentVariable(Glm5NextVisionSpeedTests.EnvMmproj));
        Skip = (backend == BackendType.Cuda ? TestGates.CudaSkip : TestGates.GgmlPinSkip(backend))
            ?? (asked ? null : "An encode-time bench: runs when TS_TEST_GLM53_VISION_BENCH=1 or TS_TEST_GLM53_MMPROJ is set (eng/validation/glm5next-vision-*.sh).");
    }
}

