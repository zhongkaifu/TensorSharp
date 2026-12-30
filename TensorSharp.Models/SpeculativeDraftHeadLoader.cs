// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.IO;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// Attaches SPECULATOR WEIGHTS that ship as their own file to the target
    /// model that was just loaded — layer 3 of the speculative stack, and the
    /// one part that is unavoidably model-specific.
    ///
    /// Most checkpoints carry their drafter inside the trunk GGUF (Qwen 3.6 and
    /// GLM-5.2 embed a NextN block), so nothing happens here. Gemma 4's draft
    /// head ships separately as <c>gemma4-assistant</c> and has to be loaded
    /// onto the target before <see cref="IDraftHead.HasDraftHead"/> turns on.
    ///
    /// Shared by the CLI and the server so a <c>--draft-model</c> means the
    /// same thing in both. It used to live only in the server, which made the
    /// CLI accept the flag and silently ignore it.
    /// </summary>
    public static class SpeculativeDraftHeadLoader
    {
        /// <summary>
        /// Path of the separate draft-head GGUF the operator configured, or null.
        /// </summary>
        public static string ConfiguredDraftHeadPath()
        {
            string path = Environment.GetEnvironmentVariable(SpeculationEnvVars.DraftModel);
            return string.IsNullOrWhiteSpace(path) ? null : path.Trim();
        }

        /// <summary>
        /// Load the configured draft-head GGUF onto <paramref name="model"/>.
        /// Returns true when there was nothing to do or the head attached
        /// successfully; false with <paramref name="error"/> set to an
        /// operator-facing explanation otherwise. Never throws: a drafter is an
        /// optimization, and failing to attach one must degrade to plain
        /// decoding rather than fail the load.
        /// </summary>
        public static bool TryAttachConfiguredDraftHead(ModelBase model, out string error)
            => TryAttachConfiguredDraftHead(model, out error, out _);

        /// <summary>
        /// As <see cref="TryAttachConfiguredDraftHead(ModelBase, out string)"/>, also saying
        /// whether the decline is the loaded model's own - true when no other draft file
        /// could have attached (a trunk that refuses speculation, or a DFlash drafter on a
        /// tensor-parallel trunk), so a host's remedy is to drop <c>--draft-model</c> or
        /// <c>--tp</c>, never to find a "matching" draft GGUF.
        /// </summary>
        public static bool TryAttachConfiguredDraftHead(ModelBase model, out string error, out bool refusedByModel)
        {
            error = null;
            refusedByModel = false;
            string draftPath = ConfiguredDraftHeadPath();
            if (draftPath == null)
                return true;

            // A trunk that refuses speculation for correctness refuses every
            // drafter too; say so instead of loading weights nothing may use.
            if (model is ISpeculativeTarget { SpeculationRefusal: { } refusal })
            {
                error = $"--draft-model '{Path.GetFileName(draftPath)}' is not attached: {refusal}";
                refusedByModel = true;
                return false;
            }

            // Block drafters have to participate in model construction so their
            // weights are included in device placement/layer splitting. If the
            // factory already produced a usable one (DSpark or DFlash), the
            // attach-after-load phase is complete. Without this guard a valid
            // DSpark is misrouted as a Gemma-style head and logged as disabled.
            if (model is IDraftHead
                {
                    HasDraftHead: true,
                    DraftHeadKind: DraftHeadKind.Block,
                })
            {
                return true;
            }
            // Likewise a per-token head the constructor attached itself: Qwen3.8-Flash-Next's shared MTP block loads with
            // the model (the runtime's draft layer).
            if (model is Qwen4ExpRuntimeModel { DraftHeadKind: DraftHeadKind.PerToken }
                or NemotronRuntimeModel { DraftHeadKind: DraftHeadKind.PerToken }
                or NemoChonkRuntimeModel { DraftHeadKind: DraftHeadKind.PerToken })
                return true;

            if (!File.Exists(draftPath))
            {
                error = $"Draft-head model file not found: {draftPath}";
                return false;
            }

            // A DFlash / DFlash2 drafter is architecture-agnostic on this side: any
            // target that can tap the residuals its encoder reads can host one, and
            // the file says which it is. --draft-model may already have attached it
            // during construction, in which case there is nothing to do.
            if (IsDFlashDrafter(draftPath))
            {
                if (model == null)
                {
                    error = "No model is loaded to attach a DFlash drafter to.";
                    return false;
                }
                if (model.HasDFlash)
                    return true;
                // The constructors that host DFlash (Qwen 3.5/3.8, Muse-Glimmer)
                // decline it under --tp N: the drafter borrows the trunk's LM head
                // and token embedding, which tensor parallelism shards, and its
                // residual capture runs the single-device verify. Attaching it here
                // would undo that decline, so HasDFlash==false is not "not yet
                // loaded" on a tensor-parallel trunk.
                if (model.TensorParallelActive)
                {
                    error = $"--draft-model '{Path.GetFileName(draftPath)}' is a DFlash drafter, which is not "
                            + "supported under tensor parallelism (--tp N): it borrows the trunk's LM head and "
                            + "token embedding, both sharded across the GPUs, and its residual capture runs the "
                            + "single-device verify. It was not attached; run without --tp to draft with it.";
                    refusedByModel = true;
                    return false;
                }
                try
                {
                    model.LoadDFlashDraftWeights(draftPath);
                }
                catch (Exception ex)
                {
                    error = $"Failed to load DFlash drafter '{Path.GetFileName(draftPath)}': {ex.Message}";
                    return false;
                }
                if (!model.HasDFlash)
                {
                    error = $"DFlash drafter '{Path.GetFileName(draftPath)}' loaded but is incomplete "
                            + "(required draft tensors missing).";
                    return false;
                }
                return true;
            }

            if (model is not IAttachableDraftHead gemma4)
            {
                // A draft GGUF was named but this architecture does not consume a
                // separate draft file (Qwen 3.6 embeds its NextN block in the
                // trunk), or its constructor found nothing to draft from in this one.
                // Say so rather than leave the operator wondering why their flag was ignored.
                error = model?.DraftFileNeeds is { } needs
                    ? $"--draft-model '{Path.GetFileName(draftPath)}' holds no draft for this model: it has to hold {needs}."
                    : $"--draft-model was given but the loaded model architecture "
                        + $"'{model?.Config?.Architecture ?? "unknown"}' does not use a separate draft GGUF.";
                return false;
            }

            try
            {
                gemma4.LoadMtpDraftWeights(draftPath);
            }
            catch (Exception ex)
            {
                error = $"Failed to load draft head '{Path.GetFileName(draftPath)}': {ex.Message}";
                return false;
            }

            if (!gemma4.HasDraftHead)
            {
                error = $"Draft head '{Path.GetFileName(draftPath)}' loaded but is incomplete "
                        + "(required draft tensors missing).";
                return false;
            }
            return true;
        }

        /// <summary>True when the file at <paramref name="path"/> declares itself a
        /// DFlash drafter. Read from the GGUF rather than inferred from the name:
        /// the same flag also names MTP-only assistant files.</summary>
        internal static bool IsDFlashDrafter(string path)
        {
            // A trainer's safetensors file: its config.json says (another one is refused by the loader, naming what it needs).
            if (DFlashSafetensorsDraft.IsSafetensors(path)) return true;
            try
            {
                using var probe = new GgufFile(path);
                return string.Equals(probe.GetString("general.architecture"),
                    DFlashConfig.ArchName, StringComparison.Ordinal);
            }
            catch (Exception ex)
            {
                // Routing is unchanged (per-token draft head), but say the probe
                // failed: a truncated/unreadable DFlash file would otherwise be
                // misclassified without a trace. Once per path.
                bool firstForPath;
                lock (_probeFailureWarned)
                    firstForPath = _probeFailureWarned.Add(path);
                if (firstForPath)
                {
                    Console.Error.WriteLine(
                        $"WARNING: Could not read general.architecture from draft model {path} " +
                        $"({ex.Message}); treating it as a per-token draft head. Reported once.");
                }
                return false;
            }
        }

        private static readonly System.Collections.Generic.HashSet<string> _probeFailureWarned = new(StringComparer.Ordinal);
    }

    public abstract partial class ModelBase
    {
        /// <summary>True when this model runs on a live tensor-parallel group. Exposed for
        /// <see cref="SpeculativeDraftHeadLoader"/>, which attaches drafters AFTER the
        /// constructor and must honour the tensor-parallel exclusions the constructors apply.</summary>
        internal bool TensorParallelActive => IsTensorParallel;

        /// <summary>What a draft file has to hold for a family whose constructor reads its own draft block from one
        /// (null: the family takes no such file). The constructor leaves a file without that block to
        /// <see cref="SpeculativeDraftHeadLoader"/>, which says so.</summary>
        internal virtual string DraftFileNeeds => null;
    }

    /// <summary>A target that attaches a separate per-token draft GGUF after its load (Gemma 4's gemma4-assistant head).</summary>
    internal interface IAttachableDraftHead
    {
        void LoadMtpDraftWeights(string draftGgufPath);

        bool HasDraftHead { get; }
    }
}
