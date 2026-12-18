// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// Products of rows that are not normalized, past F16's 65504 (<see cref="TensorSharp.Graph.GraphCapabilities.HalfOperandProducts"/>:
/// ggml-vulkan's products of several rows read F32 operands as F16, where such a value is infinite and the product's row NaN).
/// Each fixture's first feed-forward reads a SwiGLU past 65504 (about 1e5 to 1e6 at the largest), as a real model's outlier
/// rows may: the dense fixture's gate and up projections are scaled by <see cref="Boost"/> (F32 weights: the other GGML
/// backends keep F32 operands for them, so every lane answers as the managed backend); the MoE fixture's layer-0 FFN norm is,
/// so the routed experts' (F16 stacks, a real checkpoint's kind) and the shared expert's SwiGLU pass F16's range.
/// </summary>
public sealed class HalfOperandProductTests : IDisposable
{
    private const float Boost = 512f;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-half-operands-" + Guid.NewGuid().ToString("N"));

    public HalfOperandProductTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static float[] Boosted(float[] values) => values.Select(v => v * Boost).ToArray();

    private string Fixture(string kind) => kind switch
    {
        "dense" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "mistral3", LayerCount = 2,
            Transform = (name, values) => name is "blk.0.ffn_gate.weight" or "blk.0.ffn_up.weight" ? Boosted(values) : null,
        }.Write(Path.Combine(_dir, "dense.gguf")),
        "moe" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3vlmoe", PreTokenizer = "qwen2", IncludeMistralControlTokens = false, IncludeQkNorms = true,
            RopeBase = 10000f, LayerCount = 2, MoeExperts = 4, MoeTopK = 2, MoeSharedExpert = true,
            Transform = (name, values) => name == "blk.0.ffn_norm.weight" ? Boosted(values) : null,
        }.Write(Path.Combine(_dir, "moe.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    /// <summary>A 16-row prompt (a matrix-matrix product on ggml-vulkan, which takes matrix-vector products up to 8 rows), then
    /// two decode rows over its cache.</summary>
    private static List<float[]> Script(ModelBase model)
    {
        var logits = new List<float[]> { (float[])model.Forward(Enumerable.Range(0, 16).Select(i => 40 + (i * 13) % 150).ToArray()).Clone() };
        foreach (int token in new[] { 70, 71 }) logits.Add((float[])model.Forward(new[] { token }).Clone());
        return logits;
    }

    /// <summary>The pinned GGML backend's logits are the managed backend's: finite (on ggml-vulkan the boosted SwiGLU rows
    /// enter their down projections scaled to an L2 norm of 4096, StandardDecoderModel.HalfSafeRows; read as F16 they were
    /// infinite and every logit NaN) and within the lane's operand rounding.</summary>
    [Fact]
    public void PinnedGgmlBackendMatchesTheManagedBackend() => MatchesTheManagedBackend("dense", TestGates.PinnedGgmlBackend);

    /// <summary>The MoE fixture on ggml-vulkan: the routed experts' down projection (a MulMatId over F16 stacks) and the shared
    /// expert's read their SwiGLU through HalfSafeRows, and the logits are the managed backend's. ggml-vulkan only: an F16 weight's
    /// product rounds its rows to F16 on ggml-cpu, ggml-cuda and ggml-metal as well (their vec_dot / cuBLAS / half tiles),
    /// where no executor guards them (<see cref="TensorSharp.Graph.GraphCapabilities.HalfOperandProducts"/> is ggml-vulkan's).</summary>
    [GgmlFact(BackendType.GgmlVulkan)]
    public void VulkanExpertsMatchTheManagedBackend() => MatchesTheManagedBackend("moe", BackendType.GgmlVulkan);

    private void MatchesTheManagedBackend(string kind, BackendType pinned)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = Fixture(kind);
        List<float[]> Run(BackendType backend)
        {
            using ModelBase model = ModelBase.Create(path, backend);
            return Script(model);
        }
        List<float[]> managed = Run(BackendType.Cpu), ggml = Run(pinned);
        double tolerance = pinned == BackendType.GgmlCpu ? 1e-4 : 2e-2;
        for (int i = 0; i < managed.Count; i++)
        {
            Assert.True(managed[i].All(float.IsFinite), $"{kind} step {i}: managed logits not finite");
            Assert.True(ggml[i].All(float.IsFinite), $"{kind} step {i}: {pinned} logits not finite");
            double rel = RelL2(ggml[i], managed[i]);
            Assert.True(rel <= tolerance, $"{kind} step {i}: {pinned} relL2 {rel:E2} > {tolerance:E0}");
        }
    }

    /// <summary>The managed executor told to guard its products as on ggml-vulkan divides the boosted rows by their scale and
    /// multiplies it back (into the routes' weights for the experts) and answers as it does plainly, within F32 rounding.</summary>
    [Theory]
    [InlineData("dense")]
    [InlineData("moe")]
    public void RowScaledProductsAnswerAsThePlainOnes(string kind)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = Fixture(kind);
        List<float[]> Run(bool scaled)
        {
            using var model = (StandardDecoderModel)ModelBase.Create(path, BackendType.Cpu);
            var executor = Assert.IsType<ManagedGraphExecutor>(model.GraphExecutorForTests);
            executor.HalfOperandProductsForTests = scaled;
            Assert.Equal(scaled, executor.Capabilities.HalfOperandProducts);
            return Script(model);
        }
        List<float[]> plain = Run(false), scaled = Run(true);
        Assert.False(plain[0].AsSpan().SequenceEqual(scaled[0]), "the prompt step took no scaled products");
        for (int i = 0; i < plain.Count; i++)
        {
            double rel = RelL2(scaled[i], plain[i]);
            Assert.True(rel <= 1e-5, $"{kind} step {i}: relL2 {rel:E2}");
        }
    }

    private static double RelL2(float[] a, float[] b)
    {
        Assert.Equal(b.Length, a.Length);
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }
}
