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
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.Models.WanVideo;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Wan's denoiser on the diffusion runtime against the retired DiT's steps, frozen before it was deleted
/// (<see cref="WanDenoiserGoldens"/>): on a lane a case was frozen on, the runtime's prediction is the legacy bytes (the GGML
/// lanes' programs are the native graph node for node; the tensor executors' serve the retired direct DiT's kernels); against
/// every other frozen lane (another backend or device, whose kernels round otherwise) it stays within a bound.
/// </summary>
public sealed class WanDenoiserTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "tensorsharp-wan-denoiser-" + Guid.NewGuid().ToString("N"));

    public WanDenoiserTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string FixturePath(string name)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        if (!File.Exists(path)) WanDenoiserGoldens.Fixtures.Single(f => f.Name == name).Write(path);
        return path;
    }

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (WanDenoiserGoldens.StepCase c in WanDenoiserGoldens.Cases) data.Add(c.Name);
        return data;
    }

    /// <summary>Cross-lane bound, a sanity check beside the same-lane bytes: the largest sampled difference over the output's
    /// largest magnitude. The retired lanes differ from each other by up to 1.35e-2 of it on the Q4_K fixture (ggml-cuda and
    /// ggml-cpu quantize a product's activations, the direct engines keep them F32 or round them otherwise), 3.2e-3 on the Q8_0
    /// one and 2.6e-5 on the F32 and F16 ones.</summary>
    private const double CrossLaneBound = 5e-2;

    private void Check(string caseName, BackendType backend, IAllocator allocator)
    {
        WanDenoiserGoldens.StepCase c = WanDenoiserGoldens.Cases.Single(x => x.Name == caseName);
        string path = FixturePath(c.FixtureName);
        string sha = MiniMaxH3ImageGoldens.FileSha(path);
        var frozen = WanDenoiserGoldens.Everywhere(caseName, sha).ToList();
        Assert.NotEmpty(frozen);
        string lane = WanDenoiserGoldens.LaneKey(backend);
        using var gguf = new GgufFile(path);
        using var dit = new WanTransformer(gguf, backend, allocator, null);
        var rope = WanRope.Build(WanDenoiserGoldens.StepCase.LatentFrames, WanDenoiserGoldens.StepCase.HLen, WanDenoiserGoldens.StepCase.WLen);
        float[] v = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, WanDenoiserGoldens.StepCase.Seq, c.Seq0, c.Timestep0, null);
        // A second prediction replays the plan: the same bytes.
        float[] again = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, WanDenoiserGoldens.StepCase.Seq, c.Seq0, c.Timestep0, null);
        Assert.Equal(1, dit.Compiles);
        Assert.Equal(v.Select(BitConverter.SingleToInt32Bits), again.Select(BitConverter.SingleToInt32Bits));
        // The tensor executors work in place where the retired direct DiT did: each linear's bias added on its product, q and
        // k rotated where their norms wrote them, and (CUDA) the residual stream gated in place.
        if (dit.Executor is TensorSharp.Graph.TensorGraphExecutor tensors)
        {
            Assert.True(tensors.RowAddsInPlace > 0, $"{caseName}: no bias row was added in place");
            Assert.True(tensors.RegionInputsDonated > 0, $"{caseName}: no region input was donated");
            if (tensors is TensorSharp.Models.Graph.ManagedGraphExecutor managed)
                Assert.True(managed.RotariesInPlaceForTests > 0, $"{caseName}: q and k were copied to rotate");
            if (tensors is CudaGraphExecutor cudaExecutor)
            {
                Assert.True(cudaExecutor.RotariesInPlaceForTests > 0, $"{caseName}: q and k were copied to rotate");
                Assert.True(cudaExecutor.ResidualsInPlaceForTests > 0, $"{caseName}: the residual stream was copied");
            }
            _output.WriteLine($"{caseName}: {tensors.RowAddsInPlace} bias rows added and {tensors.RegionInputsDonated} region inputs donated in place");
        }
        bool exact = false;
        foreach (WanDenoiserGoldens.Case f in frozen)
        {
            if (f.Lane == lane)
            {
                // Every frozen lane is marked bit-exact (the runtime gave its bytes there when it was validated).
                Assert.True(f.RuntimeBitExact, $"{caseName} on {lane} is frozen without the runtime's bytes");
                Assert.Equal(f.Velocity.Sha256, MiniMaxH3ImageGoldens.Sha(v));
                exact = true;
                _output.WriteLine($"{caseName} on {lane}: the legacy bytes");
            }
            else
            {
                double d = WanDenoiserGoldens.SampledRelative(f.Velocity, v);
                _output.WriteLine($"{caseName} against {f.Lane}: sampled max diff / max |v| = {d:E3}");
                Assert.True(d < CrossLaneBound, $"{caseName}: {d:E3} from the legacy {f.Lane}");
            }
        }
        if (WanDenoiserGoldens.Lanes.Contains(lane)) Assert.True(exact, $"{caseName} was not frozen on {lane}");
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void GgmlStepsGiveTheRetiredNativeGraphsBytes(string caseName) => Check(caseName, TestGates.PinnedGgmlBackend, null);

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void ManagedStepsGiveTheRetiredDirectDitsBytes(string caseName)
    {
        var cpu = new CpuAllocator(BlasEnum.DotNet);
        Check(caseName, BackendType.Cpu, cpu);
    }

    [CudaTheory]
    [MemberData(nameof(CaseNames))]
    public void CudaStepsGiveTheRetiredDirectDitsBytes(string caseName)
    {
        using var cuda = new CudaAllocator();
        Check(caseName, BackendType.Cuda, cuda);
    }

    /// <summary>
    /// Later predictions of a geometry rerun the plan (on the tensor executors, the trace that ran it, the step's values
    /// written into the arrays it binds): another step's tokens, conditioning and timestep on the same plan give a fresh
    /// denoiser's bytes for them, and the first step's again give its bytes.
    /// </summary>
    private void RerunWritesTheNewValues(BackendType backend, IAllocator allocator)
    {
        WanDenoiserGoldens.StepCase c = WanDenoiserGoldens.Cases.Single(x => x.Name == "ti2v-q8_0-seq0-t625");
        using var gguf = new GgufFile(FixturePath(c.FixtureName));
        var rope = WanRope.Build(WanDenoiserGoldens.StepCase.LatentFrames, WanDenoiserGoldens.StepCase.HLen, WanDenoiserGoldens.StepCase.WLen);
        int seq = WanDenoiserGoldens.StepCase.Seq;
        float[] tokens = c.Tokens.Select(v => v * -0.5f + 0.1f).ToArray();
        float[] context = c.Context.Select(v => v * 0.75f).ToArray();
        float[] fresh;
        using (var other = new WanTransformer(gguf, backend, allocator, null))
            fresh = other.Predict(tokens, context, 400f, rope, seq, c.Seq0, 37f, null);
        using var dit = new WanTransformer(gguf, backend, allocator, null);
        float[] first = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, seq, c.Seq0, c.Timestep0, null);
        float[] other2 = dit.Predict(tokens, context, 400f, rope, seq, c.Seq0, 37f, null);
        float[] again = dit.Predict(c.Tokens, c.Context, c.Timestep, rope, seq, c.Seq0, c.Timestep0, null);
        Assert.Equal(1, dit.Compiles);
        Assert.NotEqual(first.Select(BitConverter.SingleToInt32Bits), other2.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(fresh.Select(BitConverter.SingleToInt32Bits), other2.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(first.Select(BitConverter.SingleToInt32Bits), again.Select(BitConverter.SingleToInt32Bits));
    }

    [Fact]
    public void GgmlRerunsWriteTheNewStepsValues() => RerunWritesTheNewValues(TestGates.PinnedGgmlBackend, null);

    [Fact]
    public void ManagedRerunsWriteTheNewStepsValues() => RerunWritesTheNewValues(BackendType.Cpu, new CpuAllocator(BlasEnum.DotNet));

    [CudaFact]
    public void CudaRerunsWriteTheNewStepsValues()
    {
        using var cuda = new CudaAllocator();
        RerunWritesTheNewValues(BackendType.Cuda, cuda);
    }
}
