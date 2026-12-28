// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Text;

using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// The single decision point for which execution path serves a scheduler
    /// step:
    ///
    ///     model+backend capabilities (<see cref="ExecutionCapabilities"/>)
    ///   + operator overrides        (<see cref="ExecutionOptions"/>)
    ///   + engine config             (<see cref="SchedulerConfig"/>)
    ///   + step request features     (<see cref="ExecutionStepFeatures"/>)
    ///   → <see cref="ExecutionPlan"/> (selected path, fallback chain,
    ///     rejection reasons)
    ///
    /// Pure function of its inputs — no model calls, no environment reads, no
    /// executor state — so every path combination is unit-testable without a
    /// model, and the plan (including why fast paths were rejected) can be
    /// logged verbatim. The executor keeps only the DYNAMIC gates that depend
    /// on its private state (MTP arming/continuity, migration success, a model
    /// declining a specific batch): those paths are "declinable" candidates
    /// and fall through to the next entry in the plan's chain, so
    /// exception-driven fallback is confined to the two model-declined cases
    /// instead of being the routing mechanism.
    /// </summary>
    public static class ExecutionPlanner
    {
        /// <summary>
        /// The admission plan of a request (D01): which state route its state is stored and read on, and so which reused
        /// states it can resume (a slot is read only by the per-request route, a paged end state only by the batched route).
        /// The step plan (<see cref="PlanStep"/>) then picks each step's path under it; both read the same capabilities and
        /// options, so what admission reuses is what execution can read. The prefix cache coordinator consumes this plan
        /// instead of predicting the route itself.
        /// </summary>
        public static AdmissionPlan PlanAdmission(ExecutionCapabilities caps, ExecutionOptions options)
        {
            System.ArgumentNullException.ThrowIfNull(caps);
            System.ArgumentNullException.ThrowIfNull(options);
            bool batchedEnabled = !options.BatchedPathDisabled;
            // A unified model reads every request's slot, whatever the per-sequence switches say (PlanStep's Unified branch).
            if (caps.SupportsUnifiedBatching)
                return new AdmissionPlan(AdmissionRoute.Slots, BatchedPagedOnMiss: false, BatchedPagedTakesMedia: false,
                    PagedEndStatesReadable: false, SlotEndStatesReadable: true);
            bool perSequence = batchedEnabled && options.PerSeqFusedEnabled && caps.SupportsBatchedPagedAttention
                && caps.SupportsPerSequenceFusedForward;
            bool batchedPaged = batchedEnabled && caps.BatchedForwardAvailable;
            return new AdmissionPlan(perSequence ? AdmissionRoute.Slots : AdmissionRoute.Primary,
                BatchedPagedOnMiss: !perSequence && batchedPaged, BatchedPagedTakesMedia: caps.SupportsBatchedMultimodal,
                PagedEndStatesReadable: batchedPaged, SlotEndStatesReadable: perSequence);
        }

        public static ExecutionPlan PlanStep(
            ExecutionCapabilities caps,
            ExecutionOptions options,
            SchedulerConfig config,
            ExecutionStepFeatures features)
        {
            var candidates = new List<ExecutionPathKind>(3);
            var rejections = new List<ExecutionPathRejection>();
            bool mtpUnprofitable = false;
            string? speculationRefusal = null;

            // ---- Unified batching: the only path of a model built on per-request slots (speculating requests
            // verify their windows together inside it).
            if (caps.SupportsUnifiedBatching)
            {
                candidates.Add(ExecutionPathKind.Unified); // terminal
                return Build(candidates, rejections, mtpUnprofitable, speculationRefusal);
            }

            bool batchedEnabled = !options.BatchedPathDisabled;
            bool batchedImpl = caps.SupportsBatchedPagedAttention;
            bool solo = features.SequenceCount == 1;
            // A solo sequence resident in a per-request fused cache must stay
            // on the fused path (tail K/V not reconstructable elsewhere).
            bool fusedResident = caps.SupportsPerSequenceFusedForward && features.SoloHasFusedCache;

            // Multimodal split: models that handle multimodal in their batched
            // path keep everything together; others get multimodal sequences
            // peeled onto the per-sequence path.
            bool batchedModalSafe = batchedImpl && caps.SupportsBatchedMultimodal;
            int multimodalCount = batchedModalSafe ? 0 : features.MultimodalPendingCount;
            int textCount = features.SequenceCount - multimodalCount;

            // ---- Speculative decoding ----
            // The linear-trunk route engages whether or not the batched path is
            // switched off; the batched paged trunk is a batched route, so with
            // the batched path off (--no-continuous-batching) a model that has one
            // speculates on its linear trunk instead.
            if (config.Speculation.Enabled)
            {
                if (features.AdapterActive)
                {
                    // Neither the drafters nor the verify trunks apply a request adapter,
                    // so an adapter step decodes plainly (see BatchExecutor's arming gate).
                    rejections.Add(new ExecutionPathRejection(
                        ExecutionPathKind.SpeculativePerSequence, "a LoRA adapter is active for this step",
                        SpeculationDeclineReason.Adapter));
                }
                else if (!caps.SupportsSpeculativeTrunk)
                {
                    rejections.Add(new ExecutionPathRejection(
                        ExecutionPathKind.SpeculativePerSequence,
                        "requested (--spec) but this architecture has no speculative trunk "
                        + "(it cannot verify a draft window in one pass)",
                        SpeculationDeclineReason.NoTrunk));
                }
                else if (!caps.HasDraftHead
                         && SpeculatorRegistry.RequiresDraftHead(config.Speculation.SpeculatorName))
                {
                    rejections.Add(new ExecutionPathRejection(
                        ExecutionPathKind.SpeculativePerSequence,
                        $"requested (--spec) but the loaded weights have no draft head; "
                        + $"--spec-type {SpeculatorRegistry.NGram} needs none",
                        SpeculationDeclineReason.NoDraftHead));
                }
                else if (caps.SpeculationRefusal != null)
                {
                    speculationRefusal = caps.SpeculationRefusal;
                    rejections.Add(new ExecutionPathRejection(
                        ExecutionPathKind.SpeculativePerSequence,
                        "refused by the model: " + caps.SpeculationRefusal,
                        SpeculationDeclineReason.RefusedByModel));
                }
                else if (!caps.SpeculationProfitable)
                {
                    // Serving standard decode is faster than per-op speculative
                    // verify/draft on this backend; executor logs a one-time notice.
                    mtpUnprofitable = true;
                    rejections.Add(new ExecutionPathRejection(
                        ExecutionPathKind.SpeculativePerSequence,
                        "speculation unprofitable on this backend; serving standard decode",
                        SpeculationDeclineReason.Unprofitable));
                }
                else
                {
                    // Linear-trunk speculation requires the per-sequence route.
                    if (!solo)
                        rejections.Add(new ExecutionPathRejection(
                            ExecutionPathKind.SpeculativePerSequence, "multi-sequence step",
                            SpeculationDeclineReason.MultiSequence));
                    else if (features.SoloKvInPagedStorage)
                        rejections.Add(new ExecutionPathRejection(
                            ExecutionPathKind.SpeculativePerSequence, "sequence K/V lives in paged storage; linear cache would be empty",
                            SpeculationDeclineReason.PagedStorage));
                    else if (features.SoloHasPendingMultimodal && !features.SoloIsDecode
                             && !caps.SupportsSpeculativeMultimodalPrefill)
                        rejections.Add(new ExecutionPathRejection(
                            ExecutionPathKind.SpeculativePerSequence, "pending multimodal embeddings need Forward's inject hook",
                            SpeculationDeclineReason.PendingMultimodal));
                    else if (fusedResident)
                        rejections.Add(new ExecutionPathRejection(
                            ExecutionPathKind.SpeculativePerSequence, "sequence lives in a per-request fused cache (the fused path speculates on it itself when the trunk follows the bound holder)",
                            SpeculationDeclineReason.FusedCache));
                    else if (features.SoloRequiresOwnershipSwap && batchedEnabled && batchedImpl
                             && caps.SupportsPerSequenceFusedForward && options.PerSeqFusedEnabled)
                        // (Prompts and answers take turns, so a step of one request is common beside others: on the primary cache
                        // each such step would put the state of the request before it out of the model, and back.)
                        rejections.Add(new ExecutionPathRejection(
                            ExecutionPathKind.SpeculativePerSequence, "other requests run beside it: it gets a per-request cache of its own instead of the primary one",
                            SpeculationDeclineReason.MultiSequence));
                    else
                    {
                        candidates.Add(ExecutionPathKind.SpeculativePerSequence); // terminal
                        return Build(candidates, rejections, mtpUnprofitable, speculationRefusal);
                    }
                }
            }

            // ---- Per-sequence fused decode (N>=2, a fused-resident solo, or
            // a solo request beside others that run). The last case moves the
            // primary cache of one that ran alone until now into a per-request
            // holder instead of serializing a potentially enormous
            // hybrid recurrent state through managed paged slabs, and a request
            // there is no room for waits (a holder is refused as the request's
            // own error, the primary cache as the whole step's).
            if (batchedEnabled && batchedImpl && caps.SupportsPerSequenceFusedForward)
            {
                bool wanted = features.SequenceCount >= 2
                    || fusedResident
                    || features.SoloRequiresOwnershipSwap;
                if (!wanted)
                {
                    // Solo never-fused sequences intentionally fall through to
                    // the batched path / per-sequence route — not a rejection
                    // worth logging.
                }
                else if (!options.PerSeqFusedEnabled)
                {
                    rejections.Add(new ExecutionPathRejection(
                        ExecutionPathKind.PerSequenceFused, "disabled via TS_PER_SEQ_FUSED=0"));
                }
                else
                {
                    candidates.Add(ExecutionPathKind.PerSequenceFused); // terminal
                    return Build(candidates, rejections, mtpUnprofitable, speculationRefusal);
                }
            }

            // ---- Mixed multimodal/text step: split across both paths ----
            if (batchedEnabled && batchedImpl && multimodalCount > 0 && textCount > 0)
            {
                candidates.Add(ExecutionPathKind.MixedMultimodalSplit); // terminal
                return Build(candidates, rejections, mtpUnprofitable, speculationRefusal);
            }

            // ---- Batched paged path ----
            if (batchedEnabled && batchedImpl && multimodalCount == 0 && features.SequenceCount > 0)
            {
                if (caps.BatchedForwardAvailable)
                {
                    // Declinable: a sequence whose K/V lives only in the linear
                    // cache goes to the per-sequence route, and the model may
                    // refuse this specific batch (NotSupportedException).
                    candidates.Add(ExecutionPathKind.BatchedPaged);
                }
                else
                {
                    rejections.Add(new ExecutionPathRejection(
                        ExecutionPathKind.BatchedPaged,
                        "model declares its batched path unavailable (per-model opt-out or unsupported layer/KV format)"));
                }
            }
            else if (batchedImpl && !batchedEnabled)
            {
                rejections.Add(new ExecutionPathRejection(
                    ExecutionPathKind.BatchedPaged, "disabled via TS_SCHED_DISABLE_BATCHED"));
            }
            else if (batchedImpl && multimodalCount > 0)
            {
                rejections.Add(new ExecutionPathRejection(
                    ExecutionPathKind.BatchedPaged,
                    "all scheduled sequences have pending multimodal embeddings and the model lacks batched multimodal support"));
            }

            // ---- Universal fallback ----
            candidates.Add(ExecutionPathKind.PerSequence);
            return Build(candidates, rejections, mtpUnprofitable, speculationRefusal);
        }

        /// <summary>Startup capability report: which paths are statically
        /// available for the loaded model under the current configuration, and
        /// why the unavailable ones are unavailable. Logged once by
        /// <see cref="InferenceEngine"/> so operators see the path landscape
        /// without decoding per-step logs or env-var archaeology.</summary>
        public static string BuildCapabilityReport(
            ExecutionCapabilities caps,
            ExecutionOptions options,
            SchedulerConfig config)
        {
            var sb = new StringBuilder();

            // The unified contract serves every step on its own (PlanStep's first branch): the legacy paths below are not
            // reached for such a model.
            sb.Append("unified execution contract: ")
                .Append(caps.SupportsUnifiedBatching ? "serving (every step one batched forward over per-request slots)" : "not served")
                .Append('\n');
            sb.Append("batched paged attention: ");
            if (!caps.SupportsBatchedPagedAttention)
                sb.Append("unavailable (model does not implement IBatchedPagedModel)");
            else if (options.BatchedPathDisabled)
                sb.Append("disabled (TS_SCHED_DISABLE_BATCHED)");
            else if (!caps.BatchedForwardAvailable)
                sb.Append("unavailable (model opt-out or unsupported layer/KV format)");
            else
                sb.Append("available").Append(caps.SupportsBatchedMultimodal
                    ? " (including multimodal)"
                    : " (multimodal peels off to per-sequence)");

            sb.Append("\nper-sequence fused concurrent decode: ");
            if (!caps.SupportsPerSequenceFusedForward)
                sb.Append("unavailable (model/backend does not opt in)");
            else if (!options.PerSeqFusedEnabled)
                sb.Append("disabled (TS_PER_SEQ_FUSED=0)");
            else
                sb.Append(options.BatchedFusedDecodeEnabled
                    ? "available (+ token-batched fused decode)"
                    : "available");

            sb.Append("\nSpeculative decoding: ");
            if (!config.Speculation.Enabled)
                sb.Append("off (not requested)");
            else if (!caps.SupportsSpeculativeTrunk)
                sb.Append("requested but unavailable (architecture has no speculative trunk)");
            else if (!caps.HasDraftHead
                     && SpeculatorRegistry.RequiresDraftHead(config.Speculation.SpeculatorName))
            {
                sb.Append("requested but unavailable (no draft head in weights; --spec-type ")
                  .Append(SpeculatorRegistry.NGram).Append(" needs none)");
            }
            else if (caps.SpeculationRefusal != null)
                sb.Append("requested but refused by the model (serving standard decode): ").Append(caps.SpeculationRefusal);
            else if (!caps.SpeculationProfitable)
                sb.Append("requested but unprofitable on this backend (serving standard decode)");
            else
            {
                sb.Append("available (algorithm=").Append(config.Speculation.SpeculatorName).Append(')');
            }

            sb.Append("\nKV snapshot/swap fallback: ");
            if (!caps.SupportsKvStateSnapshot)
                sb.Append("unavailable (no block snapshot; per-seq swaps force re-prefill)");
            else if (!caps.SupportsCrossSequenceKvReuse)
                sb.Append("snapshot only (no cross-sequence reuse)");
            else if (caps.MaxReusablePrefixTokens != int.MaxValue)
                sb.Append("available (prefix reuse capped at ").Append(caps.MaxReusablePrefixTokens).Append(" tokens)");
            else
                sb.Append("available (unbounded prefix reuse)");

            sb.Append("\nretained fused-cache continuation: ");
            if (!caps.SupportsPerSequenceFusedForward)
                sb.Append("n/a for this model");
            else if (!caps.SupportsRetainedFusedCache)
                sb.Append("unavailable (model does not support retained holders)");
            else if (options.RetainedFusedCacheBudget == 0)
                sb.Append("off (TS_RETAINED_FUSED_CACHE_MAX=0)");
            else
                sb.Append("on (budget=").Append(options.RetainedFusedCacheBudgetFor(config.MaxNumRunningSequences)).Append(')');

            string overrides = options.DescribeOverrides();
            if (!string.IsNullOrEmpty(overrides))
                sb.Append("\nactive TS_* overrides: ").Append(overrides);

            return sb.ToString();
        }

        private static ExecutionPlan Build(
            List<ExecutionPathKind> candidates,
            List<ExecutionPathRejection> rejections,
            bool mtpUnprofitable,
            string? speculationRefusal = null)
        {
            // A plan whose last candidate can decline would leave the step
            // unserved; PerSequence never declines, SpeculativePerSequence /
            // PerSequenceFused / MixedMultimodalSplit
            // are terminal by construction.
            if (candidates.Count == 0 || candidates[^1] == ExecutionPathKind.BatchedPaged)
            {
                candidates.Add(ExecutionPathKind.PerSequence);
            }
            return new ExecutionPlan
            {
                Candidates = candidates,
                Rejections = rejections,
                SpeculationUnprofitable = mtpUnprofitable,
                SpeculationRefusal = speculationRefusal,
            };
        }
    }
}
