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
using TensorSharp;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The shared runtime's clamp on dense feed-forwards (<c>StandardDecoderModel.DenseSwigluLimit</c>, GLM-5.3 Flash's clamped SwiGLU
/// on its leading dense layers; docs/design/glm53flash-unified.md G5) through a family that declares it: the Mistral 3 synthetic
/// fixture with every dense FFN clamped, layer 0 stored F16 and kept as separate gate and up products, layer 1 F32, whose gate
/// and up fuse into one [gate | up] weight at load (the clamp reads that product's halves). A limit no activation reaches computes
/// the unclamped model; a limit that binds moves the logits, alike on every executor and on tensor-parallel ranks. The clamp's
/// arithmetic itself is <see cref="GraphGlm5NextOpsConformanceTests"/>' (1e-6 on every executor).
/// </summary>
public sealed class SharedRuntimeDenseSwigluClampTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dense-clamp-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>Mistral 3 with every dense FFN clamped at <see cref="Limit"/>, graphs only (the clamp's contract).</summary>
    private sealed class ClampedDenseMistral3 : Mistral3Model
    {
        private const int F16 = 1;   // ggml's type id
        private readonly float _limit;

        public ClampedDenseMistral3(string path, BackendType backend, float limit, int tp = 1, ITensorParallelGroup group = null)
            : base(path, backend, tp, group, 1) => _limit = limit;

        protected override bool RequiresGraphs => true;

        protected override float DenseSwigluLimit(int layer) => _limit;

        /// <summary>The F16 layer keeps gate and up as two products (the F32 layer's fuse at load).</summary>
        protected override bool KeepsGateUpApart(int gateType, int upType) => gateType == F16;

        internal bool GateUpFused(int layer) => HasWeight(LayerName(layer, "ffn_gate_up.weight"));
    }

    private string Fixture()
    {
        Directory.CreateDirectory(_dir);
        return new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2, HalfPrecisionLayer = 0 }
            .Write(Path.Combine(_dir, "mistral3-clamp.gguf"));
    }

    private static List<float[]> Script(ModelBase model)
    {
        var rows = new List<float[]>();
        int[] prompt = Enumerable.Range(0, 17).Select(i => 40 + (i * 11) % 150).ToArray();
        rows.Add((float[])model.ForwardRefill(prompt).Clone());
        foreach (int token in new[] { 71, 72, 73, 74 })
            rows.Add((float[])model.Forward(new[] { token }).Clone());
        return rows;
    }

    private static double RelL2(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private List<float[]> Run(string path, BackendType backend, float? limit, int tp = 1)
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        ITensorParallelGroup group = tp > 1 ? new SimulatedDeviceGroup(tp) : null;
        using ModelBase model = limit is float l ? new ClampedDenseMistral3(path, backend, l, tp, group) : new Mistral3Model(path, backend, tp, group, 1);
        var decoder = (StandardDecoderModel)model;
        if (model is ClampedDenseMistral3 clamped)
            Assert.True(!clamped.GateUpFused(0) && clamped.GateUpFused(1),
                $"layer 0 (F16) keeps gate and up apart, layer 1 (F32) fuses them; fused: {clamped.GateUpFused(0)}, {clamped.GateUpFused(1)}");
        List<float[]> rows = Script(model);
        Assert.True(decoder.GraphRuns > 0, "the steps ran as graphs");
        return rows;
    }

    /// <summary>The binding limit: the fixture's gate and up products spread about 0.6, so a fifth to a third are clamped.</summary>
    private const float Binding = 0.25f;

    /// <summary>Executors' bounds against the managed one, as the shared-runtime conformance tests' (CompareBackend: ggml-metal
    /// stages a prompt's products as F16, MLX's kernels round alike).</summary>
    private static double Tolerance(BackendType backend) => backend switch
    {
        BackendType.Mlx => 5e-3,
        BackendType.GgmlCuda or BackendType.GgmlMetal or BackendType.GgmlVulkan => 2.5e-3,
        _ => 1e-3,
    };

    /// <summary>How far an unreached clamp may move the logits: the clamped graph takes the ops path while the plain one may run a
    /// fused SwiGLU region, the same arithmetic on the CPU lanes, ggml-metal and MLX (measured 0 there, held to 1e-5), not on the
    /// CUDA lanes, where a fused region and the ops path round apart (the A40, stage S3 of docs/design/glm53flash-unified.md:
    /// ggml_cuda 1.55e-4 and the CUDA executor 2.25e-5 at one step of five, 0 at the others): a tenth of the lane's executor
    /// bound there.</summary>
    private static double UnreachedBound(BackendType backend)
        => backend is BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.Cuda ? Tolerance(backend) / 10 : 1e-5;

    private void Check(BackendType backend)
    {
        string path = Fixture();
        List<float[]> plain = Run(path, backend, null), open = Run(path, backend, 1e30f), clamped = Run(path, backend, Binding);
        List<float[]> managed = backend == BackendType.Cpu ? clamped : Run(path, BackendType.Cpu, Binding);
        for (int i = 0; i < plain.Count; i++)
        {
            // A clamp no value reaches: the ops path computes the plain model (which may run a SwigluFfn region).
            double same = RelL2(open[i], plain[i]);
            double moved = RelL2(clamped[i], plain[i]);
            double across = RelL2(clamped[i], managed[i]);
            output.WriteLine($"{backend} row {i}: unreached clamp vs plain {same:E2}, binding clamp vs plain {moved:E2}, vs managed {across:E2}");
            Assert.True(same <= UnreachedBound(backend), $"{backend} row {i}: an unreached clamp moved the logits {same:E2}");
            Assert.True(moved >= 1e-2, $"{backend} row {i}: a binding clamp moved the logits only {moved:E2}");
            Assert.True(across <= Tolerance(backend), $"{backend} row {i}: the clamped model is {across:E2} from the managed executor's");
        }
    }

    [Fact]
    public void ClampedDenseFfnOnTheManagedBackend() => Check(BackendType.Cpu);

    [Fact]
    public void ClampedDenseFfnOnThePinnedGgmlBackend() => Check(TestGates.PinnedGgmlBackend);

    [MlxFact]
    public void ClampedDenseFfnOnMlx() => Check(BackendType.Mlx);

    [CudaFact]
    public void ClampedDenseFfnOnDirectCuda() => Check(BackendType.Cuda);

    /// <summary>Tensor parallelism: each rank clamps its share of the gate and up columns (a fused weight's [gate_r | up_r]
    /// halves), which is the whole clamp: the ranks' logits are one device's.</summary>
    [Fact]
    public void ClampedDenseFfnOnTensorParallelRanksMatchesOneDevice()
    {
        string path = Fixture();
        List<float[]> one = Run(path, BackendType.Cpu, Binding), ranks = Run(path, BackendType.Cpu, Binding, tp: 2);
        for (int i = 0; i < one.Count; i++)
        {
            double rel = RelL2(ranks[i], one[i]);
            output.WriteLine($"tp 2 row {i}: {rel:E2}");
            Assert.True(rel <= 1e-5, $"row {i}: two ranks are {rel:E2} from one device");
        }
    }
}
