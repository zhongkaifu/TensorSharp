// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

// The rank partition of GLM-5.3 Flash (glm5next) tensor parallelism on the shared decoder runtime's family
// (Glm5NextRuntimeModel; ported from the legacy native loader's checks at stage S11 of docs/design/glm53flash-unified.md).
// The real GLM-5.3-Flash checkpoint is over 100 GB; these tests use a one-layer KDA fixture that keeps the relevant
// quantization-block / head geometry, on the managed backend's simulated devices.
using System;
using System.IO;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextNativeTensorParallelTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-tp-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static EnvScope Environment()
    {
        var env = new EnvScope();
        env.ClearSpeculationVars();
        env.Set("MAX_CONTEXT", "256");
        return env;
    }

    /// <summary>Two ranks of a fixture whose KDA heads (16 wide, two to a Q8_0 block of the quantized output projection) split
    /// on block boundaries answer as one device: refill, decode, and a reset that clears every rank's KDA states.</summary>
    [Fact]
    public void TwoAlignedRanksAnswerAsOneDevice_AndAResetClearsEveryRanksStates()
    {
        Directory.CreateDirectory(_dir);
        string path = GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture(
            Path.Combine(_dir, "aligned.gguf"), numHeads: 4, quantizeAttentionOutput: true);
        using EnvScope env = Environment();
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using ModelBase single = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu);
        var group = new SimulatedDeviceGroup(2);
        using ModelBase parallel = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 2, group);
        Assert.True(Assert.IsType<Glm5NextRuntimeModel>(parallel).RunsRankGraphs);
        Assert.Equal("glm5next", parallel.Config.Architecture);
        Assert.Equal(4, parallel.Config.NumHeads);

        int[] prompt = { 65, 66, 67 };
        float[] singleRefill = (float[])single.ForwardRefill(prompt).Clone();
        float[] parallelRefill = (float[])parallel.ForwardRefill(prompt).Clone();
        AssertLogitsClose(singleRefill, parallelRefill, 2e-4f);

        int next = ArgMax(singleRefill);
        float[] singleDecode = (float[])single.Forward(new[] { next }).Clone();
        float[] parallelDecode = (float[])parallel.Forward(new[] { next }).Clone();
        AssertLogitsClose(singleDecode, parallelDecode, 2e-4f);
        Assert.True(group.AllReduceCount > 0, "the ranks never reduced");

        // Every rank keeps its heads' KDA conv and delta states: a reset clears all of them, not rank 0's only.
        parallel.ResetKVCache();
        float[] afterReset = (float[])parallel.ForwardRefill(prompt).Clone();
        AssertLogitsClose(parallelRefill, afterReset, 1e-6f);
    }

    /// <summary>A split that would cut a quantization block of a sharded weight (two 16-wide KDA heads in one 32-value Q8_0
    /// block of the output projection's input, over two ranks) is refused at load, naming the reason; the fixture itself
    /// loads on one device.</summary>
    [Fact]
    public void ASplitThatCutsAQuantizationBlockIsRefused()
    {
        Directory.CreateDirectory(_dir);
        string path = GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture(
            Path.Combine(_dir, "unaligned.gguf"), numHeads: 2, quantizeAttentionOutput: true);
        using EnvScope env = Environment();
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        using (ModelBase single = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu))
            Assert.Equal("glm5next", single.Config.Architecture);

        Exception error = Record.Exception(() =>
        {
            using ModelBase model = GlmDsaArchitecture.CreateRuntimeModel(path, BackendType.Cpu, 2, new SimulatedDeviceGroup(2));
        });
        Assert.NotNull(error);
        output.WriteLine($"{error.GetType().Name}: {error.Message}");
        Assert.IsAssignableFrom<NotSupportedException>(error);
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    private static void AssertLogitsClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        Assert.Equal(ArgMax(expected), ArgMax(actual));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(expected[i]) && float.IsFinite(actual[i]),
                $"non-finite logit at {i}: expected={expected[i]}, actual={actual[i]}");
            Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0.0f, tolerance);
        }
    }
}
