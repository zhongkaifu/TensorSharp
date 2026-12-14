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

    /// <summary>
    /// With speculation on (D25: the NextN block loads as the draft layer) its routed experts go to their device from the model
    /// file at load, with the trunk's (the shared loader). Left to the first draft step's binding they were read through the
    /// mapping instead (GLM-5.3 Flash UD-Q3_K_XL, ggml_cuda --layer-split 4 --spec: 3.8 GiB of model pages in the process for
    /// its life, and the first request's page faults).
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TheDraftLayersExpertsAreResidentAtLoadOnGgmlCuda()
    {
        string path = Glm5NextRuntimeSpeculationTests.WriteFixture("g5n-mtp", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        using var model = new Glm5NextRuntimeModel(path, BackendType.GgmlCuda, speculation: Glm5NextRuntimeSpeculationTests.Drafting);
        int draft = model.Config.NumLayers;
        (IntPtr Data, long Bytes)[] stacks = model.LayerExpertStacksForTests(draft);
        Assert.True(stacks.Length > 0, "the fixture's NextN block has no routed experts");
        foreach (var (data, bytes) in stacks)
            Assert.True(GgmlBasicOps.HasResidentDeviceCopy(data, bytes), $"a draft-layer expert stack ({bytes} bytes) is not resident after the load");
        output.WriteLine($"draft layer {draft}: {stacks.Length} expert stacks resident at load");
    }

    /// <summary>
    /// A reset of the KDA states (a slot taken again: the device copies authoritative, the host bytes never read) gives their host
    /// pages back on ggml_cuda (Linux) instead of writing zeros into them (DeviceGdnState's lazyHostReset): after a prompt and a
    /// reset no page of the states' host allocations holds memory of the process (pagemap: present and exclusively mapped; a page
    /// read again after it was given back maps the shared zero page, which mincore counts and RSS does not), where clearing them on
    /// the host made every page resident
    /// (GLM-5.3 Flash: 4 MiB a KDA layer a slot). The next request answers as the first, bit for bit, either way.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(true)]
    [InlineData(false)]
    public void AResetGivesTheKdaStatesHostPagesBackOnGgmlCuda(bool lazy)
    {
        Assert.True(OperatingSystem.IsLinux(), "the pages are given back on Linux only");
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        Glm5NextRuntimeModel.LazyHostResetForTests.Value = lazy;
        try
        {
            using var model = (Glm5NextRuntimeModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCuda);
            int[] prompt = Glm5NextGoldens.Tokens(48, 0x9E3779B9u);
            float[] first = (float[])model.Forward(prompt).Clone();
            model.ResetKVCache();
            (long resident, long pages) = ResidentPages(model.KdaStateHostTensorsForTests);
            float[] again = (float[])model.Forward(prompt).Clone();
            Assert.True(MuseGlimmerGoldens.Sha(first) == MuseGlimmerGoldens.Sha(again), "the request after the reset answers otherwise");
            output.WriteLine($"lazyHostReset {lazy}: after a reset {resident} of the KDA states' {pages} host pages resident; the next request bit for bit the first");
            if (lazy) Assert.Equal(0, resident);
            else Assert.True(resident > 0, "clearing the states on the host made no page resident: the measure sees nothing");
        }
        finally
        {
            Glm5NextRuntimeModel.LazyHostResetForTests.Value = null;
        }
    }

    /// <summary>The tensors' host pages that hold memory of their own: present and mapped by this process alone
    /// (/proc/self/pagemap bits 63 and 56). A given-back page that is read again maps the shared zero page, which is present but
    /// holds no memory of the process (mincore counts it resident; RSS does not).</summary>
    private static (long Resident, long Pages) ResidentPages(System.Collections.Generic.IEnumerable<Tensor> tensors)
    {
        const long page = 4096;
        long resident = 0, pages = 0;
        using var map = new FileStream("/proc/self/pagemap", FileMode.Open, FileAccess.Read);
        var entry = new byte[8];
        foreach (Tensor t in tensors)
        {
            long start = (long)TensorComputePrimitives.GetStoragePointer(t), bytes = t.Storage.ByteLength;
            for (long p = start & ~(page - 1); p < start + bytes; p += page)
            {
                map.Position = p / page * 8;
                Assert.Equal(8, map.Read(entry, 0, 8));
                ulong bits = BitConverter.ToUInt64(entry, 0);
                pages++;
                if ((bits >> 63 & 1) != 0 && (bits >> 56 & 1) != 0) resident++;
            }
        }
        return (resident, pages);
    }

    /// <summary>The managed executor keeps its F32 host tensors (its device is host memory).</summary>
    [Fact]
    public void TheManagedBackendKeepsTheAbsorbedWeightsAsHostTensors()
    {
        Run("g5n/decode", BackendType.Cpu, onDevice: true, 1, out int made);
        Assert.Equal(0, made);
    }
}
