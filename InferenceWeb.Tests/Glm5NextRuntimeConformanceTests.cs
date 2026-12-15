// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's dedicated conformance suite (<see cref="SharedRuntimeConformanceTests.DedicatedSuites"/>): the <c>glm5next</c>
/// descriptor builds the family with <c>ServingContract.SharedRuntime</c> (docs/design/glm53flash-unified.md stage S10), so every
/// mechanism the shared runtime claims is declared here. The family runs only as graphs (Glm5NextRuntimeModel's RequiresGraphs),
/// so there is no per-op path to compare them with (<see cref="SharedRuntimeConformanceTests.GraphOnlyFamilies"/>). Each mechanism
/// runs the family's own synthetic suites on the managed backend, on the frozen goldens' fixtures (S0), whose pooled selection
/// starts past 67 cached cells:
/// <list type="bullet">
/// <item>placements (S2, S8): whole-layer stages, tensor-parallel ranks and their hybrid against one device
/// (<see cref="PlacementMatchesOneDevice"/>, through the KDA state, the pooled selection's caches and the hyper-connection
/// streams crossing the stages, every rank's heads summed);</item>
/// <item>serving (S4, <see cref="Glm5NextRuntimeServingTests"/>): batched slots (the shared slot contract, and every row the same
/// whatever its companions are, selecting sequences beside dense ones, on one device and over two stages), continuous batching
/// (concurrent requests through the engine == each alone, on one device and over two stages) and checkpoints (class R's only
/// rewind: clones, files and pooled slots continue as a fresh prefill, taken inside the dense budget, just before it and past
/// it);</item>
/// <item>host experts (S8, <see cref="Glm5NextRuntimeHostExpertTests"/>): the clamped SwiGLU experts of offloaded layers on the
/// host == the same model with every expert on the device (<see cref="HostExpertsMatchDeviceExperts"/>);</item>
/// <item>speculation (S5, <see cref="Glm5NextRuntimeSpeculationTests"/>): n-gram drafts and the NextN head emit plain greedy
/// decoding's tokens (<see cref="SpeculativeDecodingMatchesPlainGreedy"/>).</item>
/// </list>
/// The GPU lanes are those suites' own.
/// </summary>
public sealed class Glm5NextRuntimeConformanceTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(2, 1)]
    [InlineData(1, 2)]
    [InlineData(1, 4)]
    [InlineData(2, 2)]
    public void PlacementMatchesOneDevice(int tp, int stages)
    {
        if (tp == 1)
        {
            using var suite = new Glm5NextRuntimeGoldensTests(output);
            suite.StagesMatchOneDeviceOnTheManagedBackend(stages == 2 ? "g5n-f32/sparse" : "g5n/sparse", stages);
        }
        else if (stages == 1)
        {
            using var suite = new Glm5NextRuntimeTensorParallelTests(output);
            suite.RanksMatchOneDeviceOnTheManagedBackend("g5n/sparse");
        }
        else
        {
            using var suite = new Glm5NextRuntimeTensorParallelTests(output);
            suite.HybridMatchesOneDeviceOnTheManagedBackend("g5n-f32/sparse");
        }
    }

    /// <summary>Stage S8: offloaded layers' clamped experts on the host answer as the device's (two layers hosted).</summary>
    [Fact]
    public void HostExpertsMatchDeviceExperts()
    {
        using var suite = new Glm5NextRuntimeHostExpertTests(output);
        suite.ClampedHostExpertsMatchTheDeviceOnTheManagedBackend("g5n", 2);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void SlotBatchesMatchEachSequenceAlone(int stages)
    {
        using var suite = new Glm5NextRuntimeServingTests(output);
        if (stages == 1)
        {
            suite.TheSlotContractHolds("g5n", "managed");
            suite.ARowIsTheSameWhateverItsCompanionsAre("g5n", "managed");
        }
        else
            suite.ARowIsTheSameWhateverItsCompanionsAreOverStages();
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task ConcurrentRequestsAreBatched(int stages)
    {
        using var suite = new Glm5NextRuntimeServingTests(output);
        await suite.AssertConcurrentMatchesSequential("g5n", BackendType.Cpu, 4, stages);
    }

    /// <summary>Stage S5: greedy speculation emits plain greedy decoding's tokens, with n-gram drafts on the frozen fixture and
    /// through the checkpoint's NextN head on its twin with the block (<see cref="Glm5NextRuntimeSpeculationTests"/>), on prompts
    /// whose verify windows straddle the pooled selection's dense budget and roll back there, and past it from the prompt.</summary>
    [Fact]
    public void SpeculativeDecodingMatchesPlainGreedy()
    {
        using var suite = new Glm5NextRuntimeSpeculationTests(output);
        suite.NGramSpeculationMatchesPlainGreedy("g5n", "managed");
        suite.NextNSpeculationMatchesPlainGreedy("g5n-mtp", "managed");
    }

    [Theory]
    [InlineData(23)]
    [InlineData(65)]
    [InlineData(300)]
    public void CheckpointsContinueExactly(int prefix)
    {
        using var suite = new Glm5NextRuntimeServingTests(output);
        suite.CheckpointsContinueAsAFreshPrefill("g5n", "managed", prefix);
    }
}
