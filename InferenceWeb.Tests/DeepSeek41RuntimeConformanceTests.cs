// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// DeepSeek V4.1's dedicated conformance suite (<see cref="SharedRuntimeConformanceTests.DedicatedSuites"/>): one test per
/// mechanism its <c>ServingContract.SharedRuntime</c> claims, each run by the family's own synthetic suites on the managed
/// backend, on fixtures whose sliding-window and compressor rings lap (the shared script's fixtures have neither rings, the
/// compressors nor Engram): tensor parallelism, whole-layer stages and their hybrid against one device
/// (<see cref="DeepSeekRuntimeTensorParallelTests"/>, <see cref="DeepSeek41RuntimeGoldensTests"/>), batched slots, continuous
/// batching and checkpoints (<see cref="DeepSeekRuntimeServingTests"/>), and host experts and DSpark speculation
/// (<see cref="DeepSeekRuntimeDsparkTests"/>). The family runs only as graphs (DeepSeek4RuntimeModel.RequiresGraphs), so there is
/// no per-op path to compare them with (<see cref="SharedRuntimeConformanceTests.GraphOnlyFamilies"/>). The GPU lanes are those
/// suites' own.
/// </summary>
public sealed class DeepSeek41RuntimeConformanceTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    [InlineData(2, 2)]
    public void PlacementMatchesOneDevice(int tp, int stages)
    {
        if (stages == 1)
        {
            using var suite = new DeepSeekRuntimeTensorParallelTests(output);
            suite.RanksMatchOneDeviceOnTheManagedBackend("v41/decode", tp, groups: 2);
        }
        else if (tp == 1)
        {
            using var suite = new DeepSeek41RuntimeGoldensTests(output);
            suite.StagesMatchOneDeviceOnTheManagedBackend("v41/sparse", stages, yoco: true);
        }
        else
        {
            using var suite = new DeepSeekRuntimeTensorParallelTests(output);
            suite.HybridMatchesOneDeviceOnTheManagedBackend("v41/sparse", yoco: true);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void SlotBatchesMatchEachSequenceAlone(int stages)
    {
        using var suite = new DeepSeekRuntimeServingTests(output);
        if (stages == 1)
            suite.ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItself("v41", "managed");
        else
            suite.ABatchedRowIsTheSameBesideOtherRequestsAsBesideCopiesOfItselfOverStages("v41");
    }

    [Fact]
    public async Task ConcurrentRequestsAreBatched()
    {
        using var suite = new DeepSeekRuntimeServingTests(output);
        await suite.ConcurrentRequestsMatchSequentialOnes("v41", "managed", 4);
    }

    [Fact]
    public void HostExpertsMatchDeviceExperts()
    {
        using var suite = new DeepSeekRuntimeDsparkTests(output);
        suite.ClampedHostExpertsMatchTheDeviceOnTheManagedBackend("v41");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CheckpointsContinueExactly(bool yoco)
    {
        using var suite = new DeepSeekRuntimeServingTests(output);
        suite.CheckpointsPastTheRingsContinueExactly("v41", "managed", yoco);
    }

    [Fact]
    public void SpeculativeDecodingMatchesPlainGreedy()
    {
        using var suite = new DeepSeekRuntimeDsparkTests(output);
        suite.DsparkIsPlainGreedyOnTheManagedBackend("v41", DeepSeekGoldens.V41Drafter, yoco: false);
    }
}
