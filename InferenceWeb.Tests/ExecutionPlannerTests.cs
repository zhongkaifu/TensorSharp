// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Linq;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

/// <summary>
/// Unit tests for <see cref="ExecutionPlanner"/> — the single decision point
/// that maps (model+backend capabilities, operator overrides, engine config,
/// step features) to an execution plan. Because the planner is a pure
/// function, every path combination that used to be emergent control flow in
/// BatchExecutor.ExecuteStep is directly assertable here, without a model.
/// </summary>
[Collection(EngineEnvironmentCollection.Name)]
public class ExecutionPlannerTests
{
    private static readonly SchedulerConfig PlainConfig = new();
    private static readonly SchedulerConfig SpecConfig =
        new() { Speculation = new SpeculationOptions { Enabled = true } };

    /// <summary>A model+backend that supports the full batched contract
    /// (like Qwen 3.5 on CUDA), used as the baseline for the tests.</summary>
    private static ExecutionCapabilities BatchedCaps() => new()
    {
        SupportsBatchedPagedAttention = true,
        BatchedForwardAvailable = true,
        SupportsBatchedMultimodal = false,
        SupportsPerSequenceFusedForward = false,
        SupportsKvStateSnapshot = true,
        SupportsCrossSequenceKvReuse = true,
    };

    private static ExecutionStepFeatures Seqs(int count) => new() { SequenceCount = count };

    [Theory]
    [InlineData(false, false, ExecutionPathKind.PerSequence)]
    [InlineData(true, false, ExecutionPathKind.SpeculativePerSequence)]
    [InlineData(false, true, ExecutionPathKind.SpeculativePerSequence)]
    public void LinearSpeculation_MediaPrefillRequiresOptIn_ButDecodeDoesNot(
        bool supportsMediaPrefill, bool isDecode, ExecutionPathKind expected)
    {
        var caps = new ExecutionCapabilities
        {
            SupportsSpeculativeTrunk = true,
            HasDraftHead = true,
            SpeculationProfitable = true,
            SupportsSpeculativeMultimodalPrefill = supportsMediaPrefill,
        };
        var features = Seqs(1) with
        {
            MultimodalPendingCount = 1,
            SoloHasPendingMultimodal = true,
            SoloIsDecode = isDecode,
        };

        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, SpecConfig, features);

        Assert.Equal(expected, plan.Selected);
    }

    // ----- batched vs fallback -----

    [Fact]
    public void MultiSequenceTextStep_SelectsBatchedPaged_WithPerSeqFallback()
    {
        var plan = ExecutionPlanner.PlanStep(BatchedCaps(), ExecutionOptions.Default, PlainConfig, Seqs(3));

        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
        // BatchedPaged is declinable (migration failure / model refusal), so
        // the chain must terminate in the universal per-seq fallback.
        Assert.Equal(ExecutionPathKind.PerSequence, plan.Candidates[^1]);
    }

    [Fact]
    public void NonBatchedModel_AlwaysSelectsPerSequence()
    {
        var caps = new ExecutionCapabilities { SupportsKvStateSnapshot = true };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, PlainConfig, Seqs(2));

        Assert.Equal(ExecutionPathKind.PerSequence, plan.Selected);
        Assert.Single(plan.Candidates);
    }

    [Fact]
    public void BatchedPathDisabledOverride_ForcesPerSequence_AndRecordsReason()
    {
        var options = ExecutionOptions.Default with { BatchedPathDisabled = true };
        var plan = ExecutionPlanner.PlanStep(BatchedCaps(), options, PlainConfig, Seqs(3));

        Assert.Equal(ExecutionPathKind.PerSequence, plan.Selected);
        var rejection = Assert.Single(plan.Rejections, r => r.Path == ExecutionPathKind.BatchedPaged);
        Assert.Contains("TS_SCHED_DISABLE_BATCHED", rejection.Reason);
    }

    [Fact]
    public void ModelDeclaredBatchedOptOut_SkipsBatchedPaged_WithoutExceptionFallback()
    {
        // A model whose batched path is unavailable (e.g. Gemma 4 with a q8_0 KV
        // cache) declares BatchedForwardAvailable=false; the planner must route
        // straight to per-seq instead of relying on ForwardBatch throwing.
        var caps = BatchedCaps() with { BatchedForwardAvailable = false };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, PlainConfig, Seqs(2));

        Assert.Equal(ExecutionPathKind.PerSequence, plan.Selected);
        Assert.Contains(plan.Rejections, r => r.Path == ExecutionPathKind.BatchedPaged);
    }

    [Fact]
    public void EmptyStep_SelectsPerSequence()
    {
        var plan = ExecutionPlanner.PlanStep(BatchedCaps(), ExecutionOptions.Default, PlainConfig, Seqs(0));
        Assert.Equal(ExecutionPathKind.PerSequence, plan.Selected);
    }

    // ----- a solo sequence on a batched model -----

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void SoloSequence_OnABatchedModel_SelectsBatchedPaged_WithPerSeqFallback(bool pagedStorage, bool ownershipSwap)
    {
        // No model migrates a linear cache into paged storage any more, so there is no N=1 fast path: a solo
        // sequence takes the batched path, which sends a linear-only history to the per-sequence route.
        var features = Seqs(1) with { SoloKvInPagedStorage = pagedStorage, SoloRequiresOwnershipSwap = ownershipSwap };
        var plan = ExecutionPlanner.PlanStep(BatchedCaps(), ExecutionOptions.Default, PlainConfig, features);

        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
        Assert.Equal(new[] { ExecutionPathKind.BatchedPaged, ExecutionPathKind.PerSequence }, plan.Candidates);
        Assert.Empty(plan.Rejections);
    }

    // ----- per-sequence fused concurrency -----

    [Fact]
    public void FusedCapableModel_ConcurrentStep_SelectsPerSequenceFused()
    {
        var caps = BatchedCaps() with { SupportsPerSequenceFusedForward = true };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, PlainConfig, Seqs(4));

        Assert.Equal(ExecutionPathKind.PerSequenceFused, plan.Selected);
        Assert.Single(plan.Candidates);
    }

    [Fact]
    public void FusedResidentSoloSequence_MustStayFused()
    {
        // A sequence whose tail K/V lives only in its per-request fused holder
        // cannot drop back to the single-stream or batched paths.
        var caps = BatchedCaps() with { SupportsPerSequenceFusedForward = true };
        var features = Seqs(1) with { SoloHasFusedCache = true };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, PlainConfig, features);

        Assert.Equal(ExecutionPathKind.PerSequenceFused, plan.Selected);
    }

    [Fact]
    public void FusedCapableSoloOwnershipSwap_UsesPerRequestHolder()
    {
        var caps = BatchedCaps() with
        {
            SupportsPerSequenceFusedForward = true,
            SupportsCrossSequenceKvReuse = false,
        };
        var features = Seqs(1) with { SoloRequiresOwnershipSwap = true };

        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, PlainConfig, features);

        Assert.Equal(ExecutionPathKind.PerSequenceFused, plan.Selected);
    }

    [Fact]
    public void FusedCapableModel_NeverFusedSolo_TakesTheBatchedPath()
    {
        var caps = BatchedCaps() with { SupportsPerSequenceFusedForward = true };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, PlainConfig, Seqs(1));

        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
    }

    [Fact]
    public void PerSeqFusedDisabledOverride_FallsBackToBatchedPaged()
    {
        var caps = BatchedCaps() with { SupportsPerSequenceFusedForward = true };
        var options = ExecutionOptions.Default with { PerSeqFusedEnabled = false };
        var plan = ExecutionPlanner.PlanStep(caps, options, PlainConfig, Seqs(3));

        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
        var rejection = Assert.Single(plan.Rejections, r => r.Path == ExecutionPathKind.PerSequenceFused);
        Assert.Contains("TS_PER_SEQ_FUSED", rejection.Reason);
    }

    // ----- multimodal routing -----

    [Fact]
    public void MixedMultimodalAndTextStep_SelectsSplit()
    {
        var features = Seqs(3) with { MultimodalPendingCount = 1 };
        var plan = ExecutionPlanner.PlanStep(BatchedCaps(), ExecutionOptions.Default, PlainConfig, features);

        Assert.Equal(ExecutionPathKind.MixedMultimodalSplit, plan.Selected);
    }

    [Fact]
    public void AllMultimodalStep_WithoutBatchedMultimodal_FallsBackToPerSequence()
    {
        var features = Seqs(2) with { MultimodalPendingCount = 2 };
        var plan = ExecutionPlanner.PlanStep(BatchedCaps(), ExecutionOptions.Default, PlainConfig, features);

        Assert.Equal(ExecutionPathKind.PerSequence, plan.Selected);
        Assert.Contains(plan.Rejections, r => r.Path == ExecutionPathKind.BatchedPaged);
    }

    [Fact]
    public void BatchedMultimodalModel_KeepsMultimodalInBatchedPath()
    {
        // Qwen 3.5-style: SupportsBatchedMultimodal means no split; the whole
        // step (multimodal + text) goes through ForwardBatch.
        var caps = BatchedCaps() with { SupportsBatchedMultimodal = true };
        var features = Seqs(3) with { MultimodalPendingCount = 1 };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, PlainConfig, features);

        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
    }

    // ----- unified batching -----

    /// <summary>A model serving every request from its own slot runs every step on the unified path: solo or
    /// concurrent, speculating (its windows verify inside the step) or not, with media pending, whatever the
    /// per-sequence switches say.</summary>
    [Theory]
    [InlineData(1, false, false)]
    [InlineData(3, false, false)]
    [InlineData(1, true, false)]
    [InlineData(4, true, false)]
    [InlineData(2, false, true)]
    public void SlotModel_EveryStepIsUnified(int sequences, bool speculate, bool mediaPending)
    {
        var caps = SpecLinearCaps() with { SupportsUnifiedBatching = true, SupportsPerSequenceFusedForward = true };
        var features = Seqs(sequences) with { MultimodalPendingCount = mediaPending ? 1 : 0 };
        var options = ExecutionOptions.Default with { BatchedPathDisabled = true, PerSeqFusedEnabled = false };

        var plan = ExecutionPlanner.PlanStep(caps, options, speculate ? SpecConfig : PlainConfig, features);

        Assert.Equal(ExecutionPathKind.Unified, plan.Selected);
        Assert.Single(plan.Candidates);
    }

    // ----- speculative decoding (NextN/MTP) -----

    private static ExecutionCapabilities SpecLinearCaps() => BatchedCaps() with
    {
        SupportsSpeculativeTrunk = true,
        HasDraftHead = true,
        SpeculationProfitable = true,
    };

    [Fact]
    public void SpecRequested_LinearTrunkModel_RoutesSoloThroughSpecPerSequence()
    {
        var plan = ExecutionPlanner.PlanStep(SpecLinearCaps(), ExecutionOptions.Default, SpecConfig, Seqs(1));

        Assert.Equal(ExecutionPathKind.SpeculativePerSequence, plan.Selected);
        Assert.Single(plan.Candidates); // terminal: plain per-seq serves if arming fails
    }

    [Fact]
    public void SpecRequested_MultiSequenceStep_ServesNormalPaths()
    {
        var plan = ExecutionPlanner.PlanStep(SpecLinearCaps(), ExecutionOptions.Default, SpecConfig, Seqs(2));

        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
        Assert.Contains(plan.Rejections, r => r.Path == ExecutionPathKind.SpeculativePerSequence
            && r.Code == TensorSharp.Runtime.Speculative.SpeculationDeclineReason.MultiSequence);
    }

    [Fact]
    public void SpecRequested_SoloKvInPagedStorage_LinearTrunkDeclines()
    {
        var features = Seqs(1) with { SoloKvInPagedStorage = true };
        var plan = ExecutionPlanner.PlanStep(SpecLinearCaps(), ExecutionOptions.Default, SpecConfig, features);

        // Forward would attend against an empty linear cache; must stay batched.
        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
        Assert.Contains(plan.Rejections, r => r.Path == ExecutionPathKind.SpeculativePerSequence
            && r.Code == TensorSharp.Runtime.Speculative.SpeculationDeclineReason.PagedStorage);
    }

    /// <summary>
    /// One request's step while others run (a prompt's, where prompts and answers take turns). Where every request can have a cache of
    /// its own on the device it gets one: speculating on the primary cache it put the request there out of the model, and that one
    /// put it out in turn at its next step.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SpecRequested_SoloBesideOthers_GetsACacheOfItsOwn(bool batchedForward)
    {
        var caps = SpecLinearCaps() with { SupportsPerSequenceFusedForward = true, BatchedForwardAvailable = batchedForward };
        var features = Seqs(1) with { SoloRequiresOwnershipSwap = true };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, SpecConfig, features);

        Assert.Equal(ExecutionPathKind.PerSequenceFused, plan.Selected);
        Assert.Contains(plan.Rejections, r => r.Path == ExecutionPathKind.SpeculativePerSequence
            && r.Code == TensorSharp.Runtime.Speculative.SpeculationDeclineReason.MultiSequence);
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void SpecRequested_SoloBesideOthers_WithoutSuchCaches_SpeculatesOnThePrimaryOne(bool supported, bool enabled)
    {
        var caps = SpecLinearCaps() with { SupportsPerSequenceFusedForward = supported };
        var features = Seqs(1) with { SoloRequiresOwnershipSwap = true };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default with { PerSeqFusedEnabled = enabled }, SpecConfig, features);

        Assert.Equal(ExecutionPathKind.SpeculativePerSequence, plan.Selected);
    }

    [Fact]
    public void SpecRequested_ButUnprofitableOnBackend_FlagsNoticeAndServesStandardDecode()
    {
        var caps = SpecLinearCaps() with { SpeculationProfitable = false };
        var plan = ExecutionPlanner.PlanStep(caps, ExecutionOptions.Default, SpecConfig, Seqs(1));

        Assert.True(plan.SpeculationUnprofitable);
        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
        Assert.Contains(plan.Rejections, r => r.Path == ExecutionPathKind.SpeculativePerSequence
            && r.Code == TensorSharp.Runtime.Speculative.SpeculationDeclineReason.Unprofitable);
    }

    [Fact]
    public void SpecRequested_NoDraftHead_ServesStandardDecodeWithoutNotice()
    {
        var plan = ExecutionPlanner.PlanStep(BatchedCaps(), ExecutionOptions.Default, SpecConfig, Seqs(1));

        Assert.False(plan.SpeculationUnprofitable);
        Assert.Equal(ExecutionPathKind.BatchedPaged, plan.Selected);
    }

    // ----- plan invariants and reporting -----

    [Fact]
    public void EveryPlan_TerminatesWithANonDecliningCandidate()
    {
        // Exhaustively sweep the boolean feature/capability space (bounded:
        // this is exactly the combination explosion the planner exists to
        // make enumerable) and assert the chain always ends in a terminal
        // path, so no step can ever go unserved.
        foreach (var batchedImpl in new[] { false, true })
        foreach (var available in new[] { false, true })
        foreach (var fusedCap in new[] { false, true })
        foreach (var snapshot in new[] { false, true })
        foreach (var mtp in new[] { false, true })
        foreach (var disabled in new[] { false, true })
        foreach (var count in new[] { 0, 1, 2 })
        foreach (var mmCount in new[] { 0, 1 })
        {
            if (mmCount > count) continue;
            var caps = new ExecutionCapabilities
            {
                SupportsBatchedPagedAttention = batchedImpl,
                BatchedForwardAvailable = batchedImpl && available,
                SupportsPerSequenceFusedForward = batchedImpl && fusedCap,
                SupportsKvStateSnapshot = snapshot,
                SupportsCrossSequenceKvReuse = snapshot,
                SupportsSpeculativeTrunk = mtp,
                HasDraftHead = mtp,
                SpeculationProfitable = mtp,
            };
            var options = ExecutionOptions.Default with { BatchedPathDisabled = disabled };
            var features = new ExecutionStepFeatures
            {
                SequenceCount = count,
                MultimodalPendingCount = mmCount,
                SoloHasPendingMultimodal = count == 1 && mmCount == 1,
            };
            var plan = ExecutionPlanner.PlanStep(caps, options, SpecConfig, features);

            Assert.NotEmpty(plan.Candidates);
            var last = plan.Candidates[^1];
            Assert.True(last != ExecutionPathKind.BatchedPaged,
                $"plan may end with declinable path {last}: {plan.Describe()}");
            // No duplicate candidates (each path tried at most once).
            Assert.Equal(plan.Candidates.Count, plan.Candidates.Distinct().Count());
        }
    }

    [Fact]
    public void PlanDescribe_ListsSelectedFallbacksAndRejections()
    {
        var caps = BatchedCaps() with { SupportsPerSequenceFusedForward = true };
        var options = ExecutionOptions.Default with { PerSeqFusedEnabled = false };
        var plan = ExecutionPlanner.PlanStep(caps, options, PlainConfig, Seqs(3));

        string desc = plan.Describe();
        Assert.Contains("BatchedPaged", desc);
        Assert.Contains("PerSequence", desc);
        Assert.Contains("TS_PER_SEQ_FUSED=0", desc);
    }

    [Fact]
    public void CapabilityReport_ExplainsUnavailablePaths()
    {
        var caps = new ExecutionCapabilities { SupportsKvStateSnapshot = true };
        string report = ExecutionPlanner.BuildCapabilityReport(caps, ExecutionOptions.Default, PlainConfig);

        Assert.Contains("does not implement IBatchedPagedModel", report);
        Assert.Contains("off (not requested)", report);
    }

    [Fact]
    public void ExecutionOptions_FromEnvironment_ParsesLooseBooleans()
    {
        string prevDisable = Environment.GetEnvironmentVariable("TS_SCHED_DISABLE_BATCHED");
        string prevFused = Environment.GetEnvironmentVariable("TS_BATCHED_FUSED_DECODE");
        try
        {
            Environment.SetEnvironmentVariable("TS_SCHED_DISABLE_BATCHED", "1");
            // Token-batched fused decode is on by default; only "0"/"false"
            // turns it off.
            Environment.SetEnvironmentVariable("TS_BATCHED_FUSED_DECODE", "yes");

            var options = ExecutionOptions.FromEnvironment();
            Assert.True(options.BatchedPathDisabled);
            Assert.True(options.BatchedFusedDecodeEnabled);

            Environment.SetEnvironmentVariable("TS_BATCHED_FUSED_DECODE", "0");
            Assert.False(ExecutionOptions.FromEnvironment().BatchedFusedDecodeEnabled);
        }
        finally
        {
            Environment.SetEnvironmentVariable("TS_SCHED_DISABLE_BATCHED", prevDisable);
            Environment.SetEnvironmentVariable("TS_BATCHED_FUSED_DECODE", prevFused);
        }
    }

    [Fact]
    public void ExecutionOptions_DescribeOverrides_ReportsOnlyNonDefaults()
    {
        Assert.Empty(ExecutionOptions.Default.DescribeOverrides());

        string description = (ExecutionOptions.Default with
        {
            BatchedFusedDecodeEnabled = false,
        }).DescribeOverrides();

        Assert.Contains("TS_BATCHED_FUSED_DECODE=0", description);
        Assert.DoesNotContain("TS_BATCHED_FUSED_DECODE=1", description);
    }

    // The three K/V memory knobs a memory-constrained host sets (see
    // TensorAgent's EngineMemoryPolicy): they must parse, default to "engine policy",
    // and show up in the override summary so a log line names what is in force.
    [Fact]
    public void ExecutionOptions_KvMemoryKnobs_ParseAndDescribe()
    {
        string prevInitial = Environment.GetEnvironmentVariable("TS_KV_INITIAL_TOKENS");
        string prevReserve = Environment.GetEnvironmentVariable("TS_KV_GENERATION_RESERVE_MAX");
        string prevPool = Environment.GetEnvironmentVariable("TS_KV_HOLDER_POOL_MAX");
        try
        {
            Environment.SetEnvironmentVariable("TS_KV_INITIAL_TOKENS", null);
            Environment.SetEnvironmentVariable("TS_KV_GENERATION_RESERVE_MAX", null);
            Environment.SetEnvironmentVariable("TS_KV_HOLDER_POOL_MAX", null);
            ExecutionOptions defaults = ExecutionOptions.FromEnvironment();
            Assert.Equal(0, defaults.KvInitialTokens);
            Assert.Equal(0, defaults.KvGenerationReserveMax);
            Assert.Equal(64, defaults.KvHolderPoolMax);
            Assert.DoesNotContain("TS_KV_", defaults.DescribeOverrides());

            Environment.SetEnvironmentVariable("TS_KV_INITIAL_TOKENS", "2048");
            Environment.SetEnvironmentVariable("TS_KV_GENERATION_RESERVE_MAX", "1024");
            Environment.SetEnvironmentVariable("TS_KV_HOLDER_POOL_MAX", "0");
            ExecutionOptions phone = ExecutionOptions.FromEnvironment();
            Assert.Equal(2048, phone.KvInitialTokens);
            Assert.Equal(1024, phone.KvGenerationReserveMax);
            Assert.Equal(0, phone.KvHolderPoolMax);
            string description = phone.DescribeOverrides();
            Assert.Contains("TS_KV_INITIAL_TOKENS=2048", description);
            Assert.Contains("TS_KV_GENERATION_RESERVE_MAX=1024", description);
            Assert.Contains("TS_KV_HOLDER_POOL_MAX=0", description);
        }
        finally
        {
            Environment.SetEnvironmentVariable("TS_KV_INITIAL_TOKENS", prevInitial);
            Environment.SetEnvironmentVariable("TS_KV_GENERATION_RESERVE_MAX", prevReserve);
            Environment.SetEnvironmentVariable("TS_KV_HOLDER_POOL_MAX", prevPool);
        }
    }
}
