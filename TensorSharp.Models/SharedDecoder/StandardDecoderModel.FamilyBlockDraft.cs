// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// The shared block drafter's family-block backbone (docs/design/deepseek-unified.md G10): a DSpark drafter whose stages are
    /// the TARGET family's own blocks (<see cref="DFlashConfig.FamilyBlocks"/>; DeepSeek V4's <c>deepseek4-dspark</c>, V4.1's
    /// <c>deepseek41-dspark</c> and the 1017's <c>dflash</c> export), drafted by the same programs, rings, follows, verify and
    /// rewinds as a DFlash drafter (StandardDecoderModel.BlockDraft.cs), with three pieces of its own:
    ///
    ///   context  the feature rows (the family's capture rows at the drafter's target layers, joined) through <c>fc</c>
    ///            (main_proj) and <c>enc.output_norm</c> (main_norm), then each stage's ring key from the family
    ///            (<see cref="EmitFamilyDraftKey"/>: DeepSeek's <c>attn_kv</c>, its norm, the rotary at the rows' positions, the
    ///            cache's rounding) written into the stage's ring at position % ringRows. The key is the value (one K=V head).
    ///   block    [anchor, noise x (b - 1)] through the family's stream input, then each stage as the family's own layer
    ///            <c>NumLayers + s</c> (its weights are loaded under those names): its block input (hyper-connection gates), its
    ///            attention projections and rotary, the block's keys written into the ring's future slots, the family's
    ///            attention (<see cref="EmitFamilyDraftAttention"/>) over the whole ring under the block's mask (the window
    ///            before the anchor and the whole block, non-causal), its attention output and projection, its block output;
    ///            then its feed-forward block (the shared MoE with the drafter's expert counts).
    ///   head     the family's collapse of the last stage's streams (<see cref="EmitFamilyDraftHeadInput"/>), the drafter's
    ///            norm, the trunk's LM head, the Markov chain (every row a draft, chained from the anchor) and each draft's
    ///            confidence from the confidence projection over [the collapsed row ; w1[prev]].
    ///
    /// Inkling 2's family drafter (StandardDecoderModel.FamilyDraft.cs) is a family-owned drafter and is not this.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        // ---------------------------------------------------------------- the family's hooks

        /// <summary>The trunk geometry and drafter layouts of a family whose blocks a drafter's stages are (null: the family
        /// emits no drafter stages, and a family-block drafter is refused).</summary>
        protected virtual DFlashConfig.FamilyShape FamilyDrafterShape => null;

        /// <summary>The drafter's stage weights are loaded as layers <paramref name="firstLayer"/> .. + <paramref name="stages"/>:
        /// the family checks them and prepares what its block emission reads beside the weights (host scalars, split weights);
        /// throws <see cref="NotSupportedException"/> naming what is missing.</summary>
        protected virtual void PrepareFamilyDrafterWeights(int firstLayer, int stages) { }

        /// <summary>The ring key rows [head_dim, 1, rows] of draft stage <paramref name="layer"/> from the drafter's encoded rows
        /// <paramref name="encoded"/> [hidden, rows] at <paramref name="positions"/> (I32 [rows]), as the family's cache keeps a
        /// key (its norm, rotary and rounding). The key is also the value.</summary>
        protected virtual int EmitFamilyDraftKey(GraphStep step, int layer, int encoded, int rows, int positions)
            => throw new NotSupportedException($"{Config.Architecture} emits no drafter ring keys.");

        /// <summary>Draft stage <paramref name="layer"/>'s attention: queries <paramref name="q"/> [d, rows, heads] over the
        /// ring's keys <paramref name="keys"/> [d, ringRows, 1] (also its values) under <paramref name="mask"/> [ringRows, rows]
        /// (F16), with the family's sinks and precision; returns [d, heads, rows].</summary>
        protected virtual int EmitFamilyDraftAttention(GraphStep step, int layer, int q, int keys, int mask, float scale)
            => throw new NotSupportedException($"{Config.Architecture} emits no drafter attention.");

        /// <summary>The drafter's head input from the last stage's stream [StreamWidth, rows]: the family's collapse of it,
        /// before the drafter's norm [hidden, rows] (the confidence projection reads it).</summary>
        protected virtual int EmitFamilyDraftHeadInput(GraphStep step, int stream)
            => throw new NotSupportedException($"{Config.Architecture} emits no drafter head.");

        /// <summary>A block drafter's captured rows are the stream entering a layer after its prologue (DeepSeek V4.1: the
        /// attention input after Engram), not before it.</summary>
        protected virtual bool CapturesFollowLayerPrologue => false;

        // ---------------------------------------------------------------- attach

        /// <summary>The family-block drafter's file, open for the model's life (its stages' weights may be views of it).</summary>
        private GgufFile _familyDrafterFile;

        /// <summary>The drafter's head weights (<see cref="DFlashConfig.WeightPrefix"/>) are placed with the head (the drafter's
        /// programs run on the head's stage): set for a family-block drafter before its weights load.</summary>
        private bool _drafterWeightsWithHead;

        /// <summary>True when the attached drafter is a family-block drafter.</summary>
        private bool HasFamilyDrafter => DFlashSettings is { FamilyBlocks: true };

        /// <summary>The first trunk layer a family-block drafter named for this load reads its features at (the head's stage
        /// must hold it: no whole-layer stage starts after it), until the drafter attaches; -1 without one.</summary>
        private int _pendingDraftFirstLayer = -1;

        /// <summary>The target layers of a family-block drafter named for this load (null: none), until the drafter attaches.</summary>
        private int[] _pendingDraftTargets;

        /// <summary>
        /// Before the placement (a drafter attaches after it, on the head's stage): what a drafter named for this load needs
        /// there - its bytes (<see cref="_pendingDraftBytes"/>, which the whole-layer balance and the expert plans count on that
        /// stage) and, for a family-block drafter, the first layer it reads (<see cref="_pendingDraftFirstLayer"/>). A drafter
        /// that does not parse here is left to the attach, which refuses it naming why.
        /// </summary>
        private protected void PlanPendingDraftModel(string draftModelPath)
        {
            ClearPendingDraftModel();
            if (string.IsNullOrWhiteSpace(draftModelPath)) return;
            _pendingDraftBytes = ExpertPlacementPlanner.PendingDFlashDraftBytes(draftModelPath);
            if (FamilyDrafterShape is not { } shape) return;
            try
            {
                using var draft = new GgufFile(draftModelPath);
                int[] targets = DFlashConfig.FromFamilyDrafter(draft, _gguf, shape).TargetLayerIds;
                if (targets.Length > 0) _pendingDraftFirstLayer = Math.Min(targets.Min(), Config.NumLayers - 1);
                _pendingDraftTargets = targets.Length > 0 ? (int[])targets.Clone() : null;
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                _pendingDraftFirstLayer = -1;
                _pendingDraftTargets = null;
            }
        }

        private protected void ClearPendingDraftModel()
        {
            _pendingDraftBytes = 0;
            _pendingDraftFirstLayer = -1;
            _pendingDraftTargets = null;
        }

        /// <summary>The layer index of draft stage <paramref name="stage"/>: the stages follow the stack.</summary>
        private int DraftStageLayer(int stage) => Config.NumLayers + stage;

        private protected override void AttachFamilyBlockDrafter(GgufFile draft)
        {
            if (FamilyDrafterShape is not { } shape)
            {
                base.AttachFamilyBlockDrafter(draft);
                return;
            }
            if (HasDFlash) throw new InvalidOperationException($"{Config.Architecture} already has a drafter.");
            DFlashConfig cfg = DFlashConfig.FromFamilyDrafter(draft, _gguf, shape);
            if (FamilyDrafterPlacementRefusal(cfg) is { } placement)
                throw new NotSupportedException($"{Config.Architecture}: the DSpark drafter does not run here ({placement}).");
            int first = Config.NumLayers, stages = cfg.NumLayers;
            // The stage weights as layers past the stack under the trunk's names: none may exist already (a draft layer's).
            foreach (string stored in draft.Tensors.Keys)
                if (DFlashConfig.FamilyTensorName(stored, stages, first) is { } name && (_weights.ContainsKey(name) || _quantWeights.ContainsKey(name)))
                    throw new NotSupportedException($"{Config.Architecture}: the drafter's {stored} would take {name}, which the trunk holds.");
            _drafterWeightsWithHead = true;
            LoadAdditionalWeights(draft, stored => DFlashConfig.FamilyTensorName(stored, stages, first));
            string prefix = DFlashConfig.WeightPrefix;
            foreach (string head in new[] { "fc.weight", "enc.output_norm.weight", "output_norm.weight", "markov_w1.weight", "markov_w2.weight" })
                if (!HasWeight(prefix + head))
                    throw new NotSupportedException($"{Config.Architecture}: the DSpark drafter has no {head} (its {(head == "fc.weight" ? "main_proj" : head == "enc.output_norm.weight" ? "main_norm" : head)}).");
            if (cfg.HasConfidenceHead && !HasWeight(prefix + "conf_proj.weight"))
                throw new NotSupportedException($"{Config.Architecture}: the DSpark drafter's confidence projection is missing.");
            for (int s = 0; s < stages; s++)
                foreach (string suffix in new[] { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" })
                    if (!_stackedExpertWeights.TryGetValue(LayerName(first + s, suffix), out StackedExpertWeights stack) || stack.NumExperts != cfg.ExpertCount)
                        throw new NotSupportedException($"{Config.Architecture}: the DSpark drafter's stage {s} has no {suffix} stack of {cfg.ExpertCount} experts.");
            PrepareFamilyDrafterWeights(first, stages);

            _dflash = cfg;
            _dflashLayerNames = new string[stages][];
            for (int s = 0; s < stages; s++)
            {
                var names = new string[DfLayerNameCount];
                names[DfAttnK] = LayerName(first + s, "attn_kv.weight");
                names[DfAttnSinks] = LayerName(first + s, "attn_sinks.weight");
                _dflashLayerNames[s] = names;
            }
            _familyDrafterFile = draft;
            CompleteDFlashAttach();
        }

        /// <summary>Where a family-block drafter cannot run its programs (null: it can): one device, a whole-layer split on
        /// this process's devices whose head stage holds every target layer, or per-rank graphs (tensor parallelism, the hybrid's
        /// stages): the drafter runs as one device's programs on the head stage's first rank (the legacy's ran on one device),
        /// reading the taps that rank's verify steps write, its weights whole there; not a multi-node pipeline.</summary>
        private string FamilyDrafterPlacementRefusal(DFlashConfig cfg)
        {
            if (GraphUnsupportedReason() is { } reason) return $"no whole-forward graphs: {reason}";
            if (_mesh.TensorParallel > 1 && !_rankGraphs) return "tensor parallelism off per-rank graphs";
            // A multi-node pipeline as graphs: the drafter on the head's node (the driver), every target on its last stage.
            if (IsMultiNodePipeline && !RunsNodeGraphs) return "a multi-node pipeline off whole-forward graphs";
            if (!_mesh.IsSingleDevice || IsMultiNodePipeline)
                foreach (int target in cfg.TargetLayerIds)
                {
                    int stage = PipelineStageOf(Math.Min(target, Config.NumLayers - 1));
                    if (stage != _mesh.Stages - 1)
                        return stage < 0 ? $"target layer {target} is on another node, not the head's"
                            : $"target layer {target} is on stage {stage}, not the head's stage {_mesh.Stages - 1}";
                }
            return null;
        }

        /// <summary>A family-block drafter's rings live on the head's stage (its programs' device; its first rank under tensor
        /// parallelism) on several devices.</summary>
        private protected override IAllocator DFlashRingAllocator
            => HasFamilyDrafter && _mesh != null && !_mesh.IsSingleDevice ? _mesh.Allocator(_mesh.Stages - 1, 0) : base.DFlashRingAllocator;

        /// <summary>The stage the drafter's programs run on: the head's for a family-block drafter, else the current one.</summary>
        private int DraftProgramStage => HasFamilyDrafter && _mesh != null && !_mesh.IsSingleDevice ? _mesh.Stages - 1 : -1;

        private protected override string FamilyBlockDrafterDeclined(string what)
            => $"{Config.Architecture}: the DSpark drafter's graph program ({what}) did not run ({GraphBlockDraftRefusal() ?? "the step declined"}); " +
               "a drafter whose stages are the family's own blocks has no other path.";

        private void DisposeFamilyDrafter()
        {
            _familyDrafterFile?.Dispose();
            _familyDrafterFile = null;
        }

        // ---------------------------------------------------------------- the context rows

        /// <summary>Draft layer <paramref name="il"/>'s ring rows of the encoded rows <paramref name="g"/> [hidden, n] at
        /// <paramref name="positions"/> (I32 [n]; -1: the step's positions): K and V [head_dim, kv heads, n] (a family-block
        /// drafter's key is its value: V is -1).</summary>
        private (int K, int V) EmitDFlashContextKv(GraphStep step, int il, int g, int n, int positions)
        {
            DFlashConfig cfg = DFlashSettings;
            if (cfg.FamilyBlocks)
                return (EmitFamilyDraftKey(step, DraftStageLayer(il), g, n, positions >= 0 ? positions : step.Positions), -1);
            string[] names = _dflashLayerNames[il];
            int k = EmitDFlashHeads(step, names[DfAttnK], names[DfAttnKBias], g, cfg.NumKVHeads, n, names[DfAttnKNorm], positions);
            int v = step.Reshape(DFlashProjection(step, names[DfAttnV], names[DfAttnVBias], g), cfg.HeadDim, cfg.NumKVHeads, n);
            return (k, v);
        }

        // ---------------------------------------------------------------- the block

        /// <summary>
        /// A family-block drafter's block program (see the file's summary): its outputs (<see cref="StepOutputs.Draft"/>) are the
        /// b drafted ids as F32 values, then their confidences, in block order.
        /// </summary>
        private StepOutputs EmitFamilyDraftBlock(GraphStep step, Tensor embedded, int b)
        {
            DFlashConfig cfg = DFlashSettings;
            int hidden = Config.HiddenSize, hd = cfg.HeadDim, heads = cfg.NumHeads;
            var positions = new int[b];
            for (int i = 0; i < b; i++) positions[i] = step.Starts[0] + i;
            step.SetPositions(positions);
            int ringRows = DFlashRingRowsInput(step, b);
            int mask = DFlashBlockMaskInput(step, b);
            float scale = 1f / MathF.Sqrt(hd);
            int x = EmitStreamInput(step, step.HiddenInput(embedded, hidden, b));
            for (int s = 0; s < cfg.NumLayers; s++)
            {
                int layer = DraftStageLayer(s);
                int normed = EmitBlockInput(step, layer, x, BlockSite.Mixer, out int context);
                if (!EmitAttentionProjections(step, layer, normed, out int q, out int k, out _))
                    throw new NotSupportedException($"{Config.Architecture}: the drafter's stage {s} has no attention projections of the family's.");
                EmitQueryKey(step, layer, ref q, ref k);
                EmitDFlashRingWrite(step, s, k, -1, b, ringRows, out int ring, out _);
                int attn = EmitFamilyDraftAttention(step, layer, step.Permute(q, 0, 2, 1, 3), ring, mask, scale);   // [d, heads, b]
                attn = AttentionOutputProjection(step, layer, EmitAttentionOutput(step, layer, normed, step.Reshape(step.Cont(attn), (long)heads * hd, b)));
                x = EmitBlockOutput(step, layer, x, BlockSite.Mixer, context, attn);
                normed = EmitBlockInput(step, layer, x, BlockSite.Ffn, out context);
                x = EmitBlockOutput(step, layer, x, BlockSite.Ffn, context, EmitMoe(step, layer, normed));
            }
            int h = EmitFamilyDraftHeadInput(step, x);                                                    // [hidden, b]
            int cur = step.RmsNorm(h, step.Weight(DFlashConfig.WeightPrefix + "output_norm.weight"), cfg.Eps);
            var trace = DFlashTraceForTests ? new List<int>() : null;
            return new StepOutputs
            {
                Logits = -1, Final = -1, Hidden = -1,
                Draft = EmitDFlashMarkov(step, cur, b, trace, cfg.HasConfidenceHead ? h : -1),
                Trace = trace?.ToArray(),
            };
        }

        /// <summary>A draft's confidence from the confidence projection: sigmoid(conf_proj · [<paramref name="row"/> ;
        /// <paramref name="embedded"/>]) of the collapsed row [hidden, 1] and the Markov embedding of its predecessor [rank, 1].</summary>
        private int EmitDFlashConfidence(GraphStep step, int row, int embedded)
        {
            int joined = step.Op(GraphOp.Concat, stackalloc[] { row, embedded }, stackalloc long[] { 0 });
            return step.Op(GraphOp.Sigmoid, step.MatMul(DFlashConfig.WeightPrefix + "conf_proj.weight", joined, 1));   // [1, 1]
        }

        // ---------------------------------------------------------------- the routed experts of a draft stage

        /// <summary>The routed experts layer <paramref name="layer"/> holds: the drafter's own for a family-block drafter's
        /// stage, the trunk's elsewhere.</summary>
        private int ExpertCountOf(int layer) => layer >= Config.NumLayers && HasFamilyDrafter ? DFlashSettings.ExpertCount : _numExperts;

        /// <summary>The experts a row of layer <paramref name="layer"/> takes (see <see cref="ExpertCountOf"/>).</summary>
        private int ExpertsUsedOf(int layer) => layer >= Config.NumLayers && HasFamilyDrafter ? DFlashSettings.ExpertsUsed : _expertsUsed;
    }
}
