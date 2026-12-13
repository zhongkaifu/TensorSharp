// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's dedicated conformance suite (<see cref="SharedRuntimeConformanceTests.DedicatedSuites"/>), as far as its
/// migration has come (docs/design/glm53flash-unified.md section 7). The family runs only as graphs (Glm5NextRuntimeModel's
/// RequiresGraphs), so there is no per-op path to compare them with (<see cref="SharedRuntimeConformanceTests.GraphOnlyFamilies"/>).
/// Stage S2 (one device) proves whole-layer stages against one device on the managed executor
/// (<see cref="PlacementMatchesOneDevice"/>, through the KDA state, the pooled selection's caches and the hyper-connection streams
/// crossing the stages). The other mechanisms the shared runtime's contract claims are later stages' and are declared here by
/// them, before stage S10 switches the <c>glm5next</c> descriptor to <c>ServingContract.SharedRuntime</c> (when
/// <see cref="ServingContractConformanceTests.EverySharedRuntimeFamilyHasAConformanceFixture"/> starts requiring every one):
/// batched slots, continuous batching and checkpoints (S4), speculative decoding (S5; S2's frozen speculative rollback script
/// already runs the verify, restore and rewind), tensor parallelism and host experts (S8).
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
}
