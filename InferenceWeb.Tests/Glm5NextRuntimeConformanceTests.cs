// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's dedicated conformance suite (<see cref="SharedRuntimeConformanceTests.DedicatedSuites"/>), as far as its
/// migration has come (docs/design/glm53flash-unified.md section 7). The family runs only as graphs (Glm5NextRuntimeModel's
/// RequiresGraphs), so there is no per-op path to compare them with (<see cref="SharedRuntimeConformanceTests.GraphOnlyFamilies"/>).
/// Each mechanism runs the family's own synthetic suites on the managed backend, on the frozen goldens' fixtures (S0), whose
/// pooled selection starts past 67 cached cells:
/// <list type="bullet">
/// <item>stage S2 (one device): whole-layer stages against one device (<see cref="PlacementMatchesOneDevice"/>, through the KDA
/// state, the pooled selection's caches and the hyper-connection streams crossing the stages);</item>
/// <item>stage S4 (serving, <see cref="Glm5NextRuntimeServingTests"/>): batched slots (the shared slot contract, and every row
/// the same whatever its companions are, selecting sequences beside dense ones, on one device and over two stages), continuous
/// batching (concurrent requests through the engine == each alone, on one device and over two stages) and checkpoints (class R's
/// only rewind: clones, files and pooled slots continue as a fresh prefill, taken inside the dense budget, just before it and
/// past it);</item>
/// <item>stage S5 (speculation, <see cref="Glm5NextRuntimeSpeculationTests"/>): n-gram drafts and the NextN head emit plain greedy
/// decoding's tokens (<see cref="SpeculativeDecodingMatchesPlainGreedy"/>).</item>
/// </list>
/// The other mechanisms the shared runtime's contract claims are later stages' and are declared here by them, before stage S10
/// switches the <c>glm5next</c> descriptor to <c>ServingContract.SharedRuntime</c> (when
/// <see cref="ServingContractConformanceTests.EverySharedRuntimeFamilyHasAConformanceFixture"/> starts requiring every one):
/// tensor parallelism and host experts (S8). The GPU lanes are the serving and speculation suites' own.
/// </summary>
public sealed class Glm5NextRuntimeConformanceTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(1, 2)]
    [InlineData(1, 4)]
    public void PlacementMatchesOneDevice(int tp, int stages)
    {
        Assert.Equal(1, tp);   // tensor parallelism is stage S8's
        using var suite = new Glm5NextRuntimeGoldensTests(output);
        suite.StagesMatchOneDeviceOnTheManagedBackend(stages == 2 ? "g5n-f32/sparse" : "g5n/sparse", stages);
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
