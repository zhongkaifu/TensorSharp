// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp.Cuda;
using TensorSharp.Cuda.Interop;
using TensorSharp.Runtime;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed unsafe class Qwen35ArgmaxTests
{
    private readonly ITestOutputHelper _output;
    public Qwen35ArgmaxTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void CpuOracleIncludesFirstNaNAndFirstMaximumSemantics()
    {
        var sampler = new TokenSampler(SamplingConfig.Greedy);
        Assert.Equal(0, sampler.Sample(new[] { float.NaN, float.PositiveInfinity }));
        Assert.Equal(2, sampler.Sample(new[] { -1f, float.NaN, 2f, 2f }));
        Assert.Equal(0, sampler.Sample(new[] { BitConverter.Int32BitsToSingle(int.MinValue), 0f }));
        Assert.Equal(0, sampler.Sample(new[] { float.NegativeInfinity, float.NegativeInfinity }));
        Assert.Equal(0, sampler.Sample(new[] { float.NaN, float.NaN }));
    }
}
