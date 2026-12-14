// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's host memory on the GGML backends (stage S9 of docs/design/glm53flash-unified.md): the MLA layers' absorbed
/// per-head weights (<c>attn_k_b</c>, <c>attn_v_b</c>, F32 by decision D19) are made on their devices from the checkpoint's rows
/// (Glm5NextRuntimeModel.Absorbed.cs) instead of living as F32 host tensors beside their device copies (738 MB of anonymous
/// host memory on GLM-5.3 Flash). The values are the host dequantization's, so every output equals the host-tensor path's bit
/// for bit: one device, tensor-parallel ranks, the speculative rollback script and the NextN draft layer.
/// </summary>
[Collection(Glm5NextRuntimeTensorParallelTests.Serial)]
public sealed class Glm5NextRuntimeMemoryTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-mem-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private Glm5NextGoldens.Result Run(string caseName, BackendType backend, bool onDevice, int tp, out int absorbed)
    {
        Glm5NextGoldens.CaseSpec spec = Glm5NextGoldens.Cases.Single(c => c.Name == caseName);
        string path = Glm5NextGoldens.WriteFixture(spec.Fixture, _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));
        Glm5NextRuntimeModel.AbsorbedOnDeviceForTests.Value = onDevice;
        try
        {
            using var loopback = tp > 1 && backend is BackendType.GgmlMetal or BackendType.GgmlCpu
                ? new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(backend == BackendType.GgmlMetal ? GgmlBackendType.Metal : GgmlBackendType.Cpu, tp))
                : null;
            using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, backend, tp, loopback);
            var family = Assert.IsType<Glm5NextRuntimeModel>(model);
            absorbed = family.AbsorbedOnDeviceCountForTests;
            return spec.Script(model);
        }
        finally
        {
            Glm5NextRuntimeModel.AbsorbedOnDeviceForTests.Value = null;
        }
    }

    private void Compare(BackendType backend, string caseName, int tp)
    {
        Glm5NextGoldens.Result host = Run(caseName, backend, onDevice: false, tp, out int none);
        Glm5NextGoldens.Result device = Run(caseName, backend, onDevice: true, tp, out int made);
        Assert.Equal(0, none);
        Assert.Equal(2 * 2, made);   // the fixture's two MLA layers, k_b and v_b each
        Assert.Equal(host.Outputs.Count, device.Outputs.Count);
        for (int i = 0; i < host.Outputs.Count; i++)
            Assert.True(MuseGlimmerGoldens.Sha(host.Outputs[i]) == MuseGlimmerGoldens.Sha(device.Outputs[i]),
                $"{caseName} on {backend} tp {tp} output {i}: the device-made absorbed weights answer " +
                $"{MuseGlimmerGoldens.Distance(host.Outputs[i], device.Outputs[i]).RelL2:E3} from the host tensors'");
        if (host.Tokens != null) Assert.Equal(host.Tokens, device.Tokens);
        output.WriteLine($"{caseName} on {backend} tp {tp}: {made} absorbed weights made on the devices, {host.Outputs.Count} outputs bit-equal to the host tensors'");
    }

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n/sparse", 1)]
    [InlineData("g5n-f32/spec-rollback", 1)]
    [InlineData("g5n/decode", 2)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlCpu(string caseName, int tp) => Compare(BackendType.GgmlCpu, caseName, tp);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("g5n/sparse", 1)]
    [InlineData("g5n-f32/spec-rollback", 1)]
    [InlineData("g5n/decode", 2)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlMetal(string caseName, int tp) => Compare(BackendType.GgmlMetal, caseName, tp);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("g5n/sparse", 1)]
    [InlineData("g5n-f32/spec-rollback", 1)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlCuda(string caseName, int tp) => Compare(BackendType.GgmlCuda, caseName, tp);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [InlineData("g5n/sparse", 1)]
    public void AbsorbedWeightsMadeOnTheDeviceAnswerAsHostTensorsOnGgmlVulkan(string caseName, int tp) => Compare(BackendType.GgmlVulkan, caseName, tp);

    /// <summary>The managed executor keeps its F32 host tensors (its device is host memory).</summary>
    [Fact]
    public void TheManagedBackendKeepsTheAbsorbedWeightsAsHostTensors()
    {
        Run("g5n/decode", BackendType.Cpu, onDevice: true, 1, out int made);
        Assert.Equal(0, made);
    }
}
