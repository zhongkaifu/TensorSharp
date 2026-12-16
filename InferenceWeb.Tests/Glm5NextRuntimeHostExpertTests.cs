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
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's routed experts on the host (<c>--n-cpu-moe</c> / <c>--cpu-moe</c>, stage S8 of docs/design/glm53flash-unified.md,
/// G6): the clamped SwiGLU experts run as the runtime's <c>MoeHostExperts</c> activation 4 (the limit its parameter; decision D7: no
/// accelerator tier serves a clamped layer, every route of an offloaded layer is computed on the host, as the legacy computes its
/// host experts on its CPU lane; the CUDA executor's expert paths read them in place from host memory), held to the same model with
/// every expert on the device. The synthetic fixture's activations
/// stay below the checkpoint's clamp of 10, so the check runs with a clamp of 0.25 that binds. The host kernels round the
/// activations to the experts' 8 bits as ggml-cpu's products do: on the CPU lanes the host routes equal the device's bit for
/// bit; the GPU lanes' device products keep other bits (MLX: 1.8e-3..2.4e-3 a row at a clamp of 0.5), held to 1e-2 a row but one,
/// which may flip a near-tied route of a later layer (MLX: 0.107; none past 0.6). The clamp must move every row by more than four
/// times the distance allowed (and 1e-2): a missing or wrong clamp, route or weight would show.
/// </summary>
public sealed class Glm5NextRuntimeHostExpertTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-hostexp-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The binding clamp of the host-expert checks.</summary>
    private const float BindingClamp = 0.25f;

    [Theory]
    [InlineData("g5n", 0)]
    [InlineData("g5n", 2)]
    public void ClampedHostExpertsMatchTheDeviceOnTheManagedBackend(string fixture, int layers) => ClampedHostExperts(BackendType.Cpu, fixture, layers);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n", 0)]
    [InlineData("g5n", 2)]
    public void ClampedHostExpertsMatchTheDeviceOnGgmlCpu(string fixture, int layers) => ClampedHostExperts(BackendType.GgmlCpu, fixture, layers);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("g5n", 0)]
    public void ClampedHostExpertsMatchTheDeviceOnGgmlMetal(string fixture, int layers) => ClampedHostExperts(BackendType.GgmlMetal, fixture, layers);

    [MlxTheory]
    [InlineData("g5n", 0)]
    public void ClampedHostExpertsMatchTheDeviceOnMlx(string fixture, int layers) => ClampedHostExperts(BackendType.Mlx, fixture, layers);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("g5n", 0)]
    [InlineData("g5n", 2)]
    public void ClampedHostExpertsMatchTheDeviceOnGgmlCuda(string fixture, int layers) => ClampedHostExperts(BackendType.GgmlCuda, fixture, layers);

    /// <summary>The CUDA graph executor (<c>--backend cuda</c>): host experts are a capability the legacy's direct-CUDA engine
    /// lacked (decision D10). The clamped layers take the executor's own expert paths (the doorbell, the staged experts), not its
    /// generic path (decision D7).</summary>
    [CudaTheory]
    [InlineData("g5n", 0)]
    public void ClampedHostExpertsMatchTheDeviceOnCuda(string fixture, int layers) => ClampedHostExperts(BackendType.Cuda, fixture, layers);

    /// <summary>Host experts on one whole-layer stage of two (ggml_cuda's devices): the hosted layer's stage hands its rows on as
    /// the resident one does.</summary>
    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("g5n", 2)]
    public void ClampedHostExpertsBesideAStageSplitMatchTheDeviceOnGgmlCuda(string fixture, int layers)
        => ClampedHostExperts(BackendType.GgmlCuda, fixture, layers, stages: 2);

    /// <summary>
    /// A hosted layer's multi-row graph on the host (ggml_ops_moe.cpp, moe_ffn_execute_on_cpu: the CPU lanes' prompt steps, and
    /// every prompt width under ggml_cuda's tensor parallelism) places its intermediates with a graph allocator, each over the
    /// bytes of nodes it no longer needs: its scratch holds at most three [n_ff, n_used, T] products and one [hidden, n_used, T]
    /// (the clamped SwiGLU's widest moments). Every intermediate in a place of its own came to five and two, plus the route
    /// sums: GLM-5.3 Flash's hosted layer at --tp 4 --n-cpu-moe 4 took 2,752 MiB of fresh host memory a 4,096-row call, the
    /// serving session's peak RSS (design §7.10, D77).
    /// </summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData("g5n")]
    public void AHostedLayersGraphKeepsOnlyItsLiveIntermediates(string fixture)
    {
        string path = Glm5NextGoldens.WriteFixture(fixture, _dir);
        long hidden, ff, used;
        using (var gguf = new GgufFile(path))
        {
            hidden = gguf.GetUint32("glm5next.embedding_length");
            ff = gguf.GetUint32("glm5next.expert_feed_forward_length");
            used = gguf.GetUint32("glm5next.expert_used_count");
        }
        using var scope = MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests();
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(BackendType.GgmlCpu));
        using var model = (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.GgmlCpu);
        model.Forward(Glm5NextGoldens.Tokens(90, 0x51ED27u));
        long[] counters = TensorSharp.GGML.GgmlBasicOps.MoeOffloadCounters();
        long scratch = counters[9], rows = counters[10];
        Assert.True(scratch > 0 && rows > 1, $"{fixture}: no multi-row host-expert graph ran on the host");
        long products = ff * used * rows * sizeof(float), sums = hidden * used * rows * sizeof(float);
        long live = 3 * products + sums + 2 * used * rows * sizeof(float) + 4096;
        long separate = 5 * products + 2 * sums;
        output.WriteLine($"{fixture} on GgmlCpu: a {rows}-row host-expert graph (hidden {hidden}, n_ff {ff}, top {used}) held {scratch} B of scratch; "
            + $"its live intermediates at most {live} B, every intermediate in its own place at least {separate} B");
        Assert.True(scratch <= live, $"{fixture}: the host-expert graph's scratch is {scratch} B, past its live intermediates' {live} B");
    }

    /// <summary>Runs a prompt and four decode steps with every expert on the device, then with the experts of the first
    /// <paramref name="layers"/> layers on the host (<c>--n-cpu-moe</c>: layer 0 is the fixture's dense layer, so 2 hosts one MoE
    /// layer; 0: <c>--cpu-moe</c>, every layer), and with the device's experts unclamped.</summary>
    private void ClampedHostExperts(BackendType backend, string fixture, int layers, int stages = 1)
    {
        int[] prompt = Glm5NextGoldens.Tokens(90, 0x51ED27u);   // past the selection's budget (67 cells)
        int[] next = Glm5NextGoldens.Tokens(4, 0x3C1A5Bu);
        List<float[]> Rows(bool host, float? clamp)
        {
            Glm5NextRuntimeModel.RoutedExpertClampForTests.Value = clamp;
            IDisposable scope = !host ? null : layers == 0 ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests()
                : MoeCpuOffloadConfig.LayersForCurrentFlowInTests(layers);
            try
            {
                string path = Glm5NextGoldens.WriteFixture(fixture, _dir);
                using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(Glm5NextRuntimeGoldensTests.CacheDtype(backend));
                using var model = (StandardDecoderModel)GlmDsaArchitecture.CreateRuntimeModel(path, backend, layerSplitDegree: stages);
                var rows = new List<float[]> { (float[])model.Forward(prompt).Clone() };
                foreach (int t in next) rows.Add((float[])model.Forward(new[] { t }).Clone());
                if (host)
                {
                    int offloaded = Enumerable.Range(0, model.Config.NumLayers).Count(model.IsExpertLayerOffloadedForTests);
                    Assert.True(offloaded > 0 && (layers == 0 || offloaded == layers), $"{fixture} on {backend}: {offloaded} layers' experts on the host");
                    // The tensor executors ran host-expert ops (the managed one computes their routes where its device is, host
                    // memory; MLX's expert host computes them on the host kernel; CUDA: below); GGML's seams count the routes they
                    // computed (the last hosted layer that has experts: the fixture's layer 0 is dense).
                    int last = Enumerable.Range(1, model.Config.NumLayers - 1).Last(model.IsExpertLayerOffloadedForTests);
                    if (backend == BackendType.Cuda)
                    {
                        // The CUDA executor runs a clamped layer's host experts on its own expert paths (decision D7): a decode
                        // row on the doorbell's grouped kernels, which read the routes outside the tier in place from their
                        // packed pinned copies (the host computes, clamped, only routes without one), a prompt chunk on the
                        // staged experts. Its generic path, which computed each route one expert at a time, never runs.
                        var executor = (TensorSharp.Cuda.CudaGraphExecutor)model.GraphExecutorForTests;
                        output.WriteLine($"{fixture} on {backend}: {executor.DoorbellCalls} doorbell calls, {executor.HostExpertFallbacks} "
                            + $"generic-path calls, {model.ExpertHostCountsForTests.HostRoutes} host routes, staged layers "
                            + $"{executor.PrefetchedLayers} prefetched / {executor.DeviceStagedLayers} device / {executor.HostPlannedLayers} host-planned");
                        Assert.True(model.Census.Paths.HostExpertOps > 0, $"{fixture} on {backend}: no host-expert op");
                        Assert.True(executor.DoorbellCalls > 0, $"{fixture} on {backend}: no doorbell call");
                        Assert.Equal(0, executor.HostExpertFallbacks);
                    }
                    else
                    {
                        bool ran = backend is BackendType.Cpu or BackendType.Mlx
                            ? model.Census.Paths.HostExpertOps > 0 && (backend == BackendType.Cpu || model.ExpertHostCountsForTests.HostRoutes > 0)
                            : model.RoutingCountsForTests(last) is { } routes && routes.Any(r => r > 0);
                        Assert.True(ran, $"{fixture} on {backend}: no route ran on the host");
                    }
                }
                return rows;
            }
            finally
            {
                scope?.Dispose();
                Glm5NextRuntimeModel.RoutedExpertClampForTests.Value = null;
            }
        }
        List<float[]> device = Rows(host: false, BindingClamp), hosted = Rows(host: true, BindingClamp), unclamped = Rows(host: false, null);
        bool cpu = backend is BackendType.GgmlCpu or BackendType.Cpu;
        double bound = cpu ? 0 : 1e-2;
        var distances = new double[device.Count];
        double clampEffect = double.MaxValue;
        for (int i = 0; i < device.Count; i++)
        {
            distances[i] = MuseGlimmerGoldens.Distance(device[i], hosted[i]).RelL2;
            double effect = MuseGlimmerGoldens.Distance(device[i], unclamped[i]).RelL2;
            clampEffect = Math.Min(clampEffect, effect);
            output.WriteLine($"{fixture} on {backend} (the first {(layers == 0 ? "every" : layers.ToString())} layer(s)' experts hosted, {stages} stage(s)) row {i}: " +
                $"host experts {distances[i]:E3} from the device's (clamp {BindingClamp}); the clamp moves the row by {effect:E3}");
        }
        double[] sorted = distances.OrderBy(d => d).ToArray();
        // A GPU lane may flip one near-tied route of a later layer (its device products keep other bits than the host's).
        double worst = cpu ? sorted[^1] : sorted[^2], flip = sorted[^1];
        Assert.True(worst <= bound && flip <= 0.6, $"{fixture} on {backend}: host experts {worst:E3} from the device's (bound {bound:E1}), the widest {flip:E3}");
        Assert.True(clampEffect > Math.Max(1e-2, 4 * Math.Max(bound, worst)),
            $"{fixture} on {backend}: the clamp {BindingClamp} moves a row by only {clampEffect:E3} (it would not show past the bound)");
    }
}
