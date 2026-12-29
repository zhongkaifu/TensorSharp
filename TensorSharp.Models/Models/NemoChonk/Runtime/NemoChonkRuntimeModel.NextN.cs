// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Mistral 5's MTP head as the runtime's draft layer (StandardDecoderModel.Draft.cs), block <c>blk.{trunk layers}</c> of the checkpoint or
    /// of a head shipped as its own GGUF (<c>--draft-model</c>):
    /// <list type="bullet">
    /// <item><b>Input</b>: <c>nextn.eh_proj [RMS(e) enorm | RMS(h) hnorm]</c>, e the next token's embedding and h the trunk's last normed row
    /// (what its output matrix reads): <see cref="StandardDecoderModel.EmitDraftInput"/>.</item>
    /// <item><b>Block</b>: one stream with plain residuals, the trunk's multi-query attention with its own cache and indexer, and experts that
    /// read the block's input through <c>ffn_pre_exp_norm</c> (the normed feed-forward row where a head has no such norm).</item>
    /// <item><b>Head</b>: <c>nextn.shared_head_norm</c>, then the trunk's output matrix; the normed row is the next draft step's h.</item>
    /// </list>
    /// It loads only where the run drafts with it: the block is 1.6 to 3.5 GB of weights and one more layer of cache in every slot.
    /// </summary>
    internal sealed partial class NemoChonkRuntimeModel
    {
        /// <summary>The block's weights besides its expert stacks, which the runtime checks before it drafts.</summary>
        protected override string[] DraftLayerWeights { get; } =
        {
            "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight",
            "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.proj.weight", "indexer.k_norm.weight", "indexer.k_norm.bias",
            "indexer.q_norm.weight", "indexer.q_norm.bias",
            "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_routed_norm.weight",
            "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        };

        // ---------------------------------------------------------------- DFlash2 drafters

        /// <summary>The published drafters read the family's readouts: the normed row that a tapped layer's mixer takes, and past the stack the row
        /// that the output matrix takes (<see cref="EmitStreamOutput"/>). Nothing else of three streams is one row of the hidden size.</summary>
        private protected override bool AllowsCausalDFlash2(GgufFile draft) => DFlashConfig.FeatureTap(draft) == DFlashConfig.MixerInputTap;

        /// <summary>A drafter's trainer numbers its taps as Mistral's own code numbers the model's layers, where a mixer and a feed-forward are a
        /// layer each (NemoChonk Nano: 40 + 32 = 72, <c>dflash.target_layer_count</c>); a GGUF block holds both. The count itself is the
        /// readout past the stack.</summary>
        private protected override int[] DFlashTapLayers(GgufFile draft, int[] ids)
        {
            if (!AllowsCausalDFlash2(draft))
                throw new NotSupportedException($"{Family} gives a DFlash drafter the rows that its layers' mixers read and the output matrix's " +
                    $"(dflash.target_feature_tap = {DFlashConfig.MixerInputTap}); this drafter does not say that it was trained on them.");
            uint count = draft.GetUint32("dflash.target_layer_count", (uint)Spec.Layers);
            if (count == Spec.Layers) return ids;
            var mixers = new Dictionary<int, int>();
            int layers = 0;
            for (int l = 0; l < Spec.Layers; l++)
            {
                mixers[layers++] = l;
                if (LayerHasFeedForward(l)) layers++;
            }
            mixers[layers] = Spec.Layers;
            if (count != layers) throw new NotSupportedException($"This drafter was trained on a target of {count} layers; this model has {layers}.");
            return Array.ConvertAll(ids, id => mixers.TryGetValue(id, out int layer) ? layer
                : throw new NotSupportedException($"This drafter reads layer {id} of its target, which is a feed-forward of {Family}, not a mixer."));
        }

        /// <summary>Past the stack a drafter reads the output matrix's row (a tapped layer's is its mixer's input, which the runtime takes).</summary>
        protected override int EmitCaptureRow(GraphStep step, int stream, int layer)
            => layer >= Spec.Layers ? EmitStreamOutput(step, stream) : throw new InvalidOperationException($"{Family} has no row of its streams for layer {layer}.");
    }
}
