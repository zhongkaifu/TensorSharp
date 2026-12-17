// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Whether GLM-5.3-Flash (glm5next) is ELIGIBLE for speculation, and what the
// engine does with a request that asks for it, on the shared decoder runtime's
// family (Glm5NextRuntimeModel; ported from the legacy GlmDsaModel at stage S11
// of docs/design/glm53flash-unified.md). The rollback itself - the KDA verify
// window committing its kept rows' saved inputs (decision D3) - is proven in
// Glm5NextSpeculativeRollbackTests and Glm5NextRuntimeSpeculationTests; this file
// pins the contract the executor plans against: the trunk is profitable, its
// verify persists the accepted prefix, and a served request produces exactly the
// plain stream with speculation actually armed.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class Glm5NextSpeculationEligibilityTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "ts-glm5next-spec-" + Guid.NewGuid().ToString("N"));
    public Glm5NextSpeculationEligibilityTests() => Directory.CreateDirectory(_directory);
    public void Dispose() { try { Directory.Delete(_directory, true); } catch (IOException) { } }

    private string Fixture() => GlmDsaSyntheticModelBuilder.WriteGlm5NextTpFixture(
        Path.Combine(_directory, "kda.gguf"), numHeads: 4, quantizeAttentionOutput: false,
        kdaHeadDim: Glm5NextTpFixtureLane.KdaHeadDim);

    private static EnvScope EnvironmentForFixture()
    {
        var env = new EnvScope();
        env.ClearSpeculationVars();
        env.Set("MAX_CONTEXT", "256");
        return env;
    }

    private static BackendType BackendOf(string executor) => executor switch
    {
        "managed" => BackendType.Cpu,
        "ggml" => TestGates.PinnedGgmlBackend,
        _ => throw new ArgumentOutOfRangeException(nameof(executor)),
    };

    [Fact]
    public void ActualKdaCheckpoint_IsEligibleForNgram_OnTheRecurrentContract_PinnedGgml() => ActualKdaCheckpoint_IsEligibleForNgram_OnTheRecurrentContract("ggml");

    [Theory]
    [InlineData("managed")]
    public void ActualKdaCheckpoint_IsEligibleForNgram_OnTheRecurrentContract(string executor)
    {
        using var env = EnvironmentForFixture();
        using var model = GlmDsaArchitecture.CreateRuntimeModel(Fixture(), BackendOf(executor));
        var target = Assert.IsAssignableFrom<ISpeculativeTarget>(model);
        Assert.Equal("glm5next", model.Config.Architecture);
        // No NextN head is built for glm5next, so `auto` declines and only the
        // weight-free algorithm arms.
        Assert.Equal(DraftHeadKind.None, Assert.IsAssignableFrom<IDraftHead>(model).DraftHeadKind);
        Assert.False(SpeculatorRegistry.RequiresDraftHead(SpeculatorRegistry.NGram));
        using var algorithm = SpeculatorRegistry.Create(target, new SpeculationOptions
        {
            Enabled = true, SpeculatorName = SpeculatorRegistry.NGram, MaxDraftTokens = 3,
        }, out string decline);
        Assert.NotNull(algorithm);
        Assert.Null(decline);

        // The recurrent contract on the runtime: profitable, and the verify's writes
        // ARE the accepted prefix's (each KDA layer commits its kept rows' saved
        // inputs, decision D3), so the executor keeps them instead of re-forwarding.
        Assert.True(target.SpeculationProfitable);
        Assert.True(target.SpecVerifyPersistsAcceptedKv);
        Assert.Equal(3, target.SpecPreferredDraftWindow);   // a hybrid stack without a block drafter

        var caps = ExecutionCapabilities.FromModel(model);
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default,
            new SchedulerConfig { Speculation = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.NGram } },
            new ExecutionStepFeatures { SequenceCount = 1 });
        // The runtime plans speculation inside its unified step (each verify window a request's rows of the step).
        Assert.Contains(ExecutionPathKind.Unified, plan.Candidates);
    }

    [Fact]
    public Task SchedulerRequestedNgram_ArmsAndPreservesThePlainStream_PinnedGgml() => SchedulerRequestedNgram_ArmsAndPreservesThePlainStream("ggml");

    [Theory]
    [InlineData("managed")]
    public async Task SchedulerRequestedNgram_ArmsAndPreservesThePlainStream(string executor)
    {
        BackendType backend = BackendOf(executor);
        using var env = EnvironmentForFixture();
        string fixture = Fixture();
        async Task<(int[] tokens, string finish, SequenceState sequence)> Run(bool speculate)
        {
            using var model = GlmDsaArchitecture.CreateRuntimeModel(fixture, backend);
            var config = new SchedulerConfig
            {
                MaxNumBatchedTokens = 32, MaxNumRunningSequences = 1,
                MaxPrefillChunkSize = 16, SoloPrefillChunkSize = 16,
                NumBlocks = 16, BlockSize = 16, EnablePrefixCaching = false,
                Speculation = new SpeculationOptions
                {
                    Enabled = speculate, SpeculatorName = SpeculatorRegistry.NGram, MaxDraftTokens = 3,
                },
            };
            using var engine = new InferenceEngine(model, config, NullLogger.Instance);
            var sequence = new SequenceState("kda-" + speculate,
                new List<int> {65, 66, 65, 66, 65, 66, 65, 66}, 12, 16, SamplingConfig.Greedy);
            var handle = engine.SubmitRequest(sequence);
            var tokens = new List<int>();
            await foreach (int token in handle.Tokens.ReadAllAsync()) tokens.Add(token);
            var completion = await handle.Completion;
            Assert.NotEqual("error", completion.FinishReason);
            Assert.NotEmpty(tokens);
            return (tokens.ToArray(), completion.FinishReason, sequence);
        }
        var plain = await Run(false);
        var requested = await Run(true);
        Assert.Equal(plain.tokens, requested.tokens);
        Assert.Equal(plain.finish, requested.finish);
        Assert.Null(plain.sequence.SpecStats);
        // Speculation actually armed for the served request (it used to be
        // declined outright on this architecture).
        Assert.NotNull(requested.sequence.SpecStats);
    }

    [Fact]
    public void OrdinaryGlmDsa_RetainsItsSpeculativeTrunk()
    {
        using var env = EnvironmentForFixture();
        string path = GlmDsaSyntheticModelBuilder.Write(Path.Combine(_directory, "glm-dsa.gguf"));
        using var model = ModelBase.Create(path, BackendType.Cpu);
        var target = Assert.IsAssignableFrom<ISpeculativeTarget>(model);
        Assert.Equal("glm-dsa", model.Config.Architecture);
        Assert.True(target.SpeculationProfitable);
        Assert.True(target.SpecVerifyPersistsAcceptedKv);
        Assert.Equal(0, target.SpecPreferredDraftWindow);
    }
}
