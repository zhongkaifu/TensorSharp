// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

namespace TensorSharp.Models
{
    /// <summary>
    /// GLM-5.3 Flash's NextN (MTP) head (docs/design/glm53flash-unified.md G13, stage S5): the checkpoint's block
    /// <c>blk.{trunk layers}</c> (<c>nextn_predict_layers</c> 1; blk.45 of the published files) as the shared runtime's draft
    /// layer (StandardDecoderModel.Draft.cs: one implementation of the NextN head for every family), as the model defines it
    /// (transformers' <c>Glm5NextForConditionalGeneration</c>, read through Magnitude's <c>glm5next</c> family, Apache-2.0):
    /// <list type="bullet">
    /// <item><b>Input</b>: <c>nextn.eh_proj · [RMS(e) · enorm ‖ RMS(h) · hnorm]</c>, e the next token's embedding (the trunk's
    /// table) and h the trunk's final-normed row, <c>output_norm</c> over the hyper-connection streams' mean (what the trunk's
    /// head reads; the block has no <c>hc_*</c> site, so the four streams enter it as that one row): the shared
    /// <see cref="StandardDecoderModel.EmitDraftInput"/>, the draft layer reading the trunk's final rows
    /// (<see cref="StandardDecoderModel.DraftChainsStream"/> false).</item>
    /// <item><b>Block</b>: one plain-residual layer (<c>attn_norm</c> / <c>ffn_norm</c> pre-norms, residual adds:
    /// <see cref="EmitBlockInput"/> and <see cref="EmitBlockOutput"/> take the runtime's defaults there) of the trunk's NoPE MLA
    /// with K = V latent rows and its own pooled DSA indexer, and the routed MoE (sigmoid router with its bias, the shared
    /// expert, the clamps), through the trunk's own emission.</item>
    /// <item><b>Head</b>: <c>nextn.shared_head_norm</c>, then the trunk's <c>output.weight</c>; the normed row chains the next
    /// draft step (Magnitude's <c>HeadChain::Output</c>).</item>
    /// <item><b>State</b>: its own history in the request's slot, as every layer's: the K = V latent rows
    /// (<see cref="ValueIsKey"/> holds for it) and the indexer's <c>[key | gate]</c> rows (an extra cache of the draft layer), so
    /// slots, checkpoints and rewinds carry them. The trunk's forwards follow the prompt into them
    /// (StandardDecoderModel.Draft.cs DraftSelfCatchUp).</item>
    /// </list>
    /// <c>attention.indexer.index_share_mtp</c> (true in GLM-5.3 Flash) allows chained draft steps after the first to reuse the
    /// first one's pool selection; the head selects with its own indexer on every step instead (as Magnitude does), which the
    /// flag allows and which leaves the target's outputs unchanged (only the drafts can differ).
    /// </summary>
    internal sealed partial class Glm5NextRuntimeModel
    {
        /// <summary>The first NextN block is the draft layer (later ones, none in the published files, are not read).</summary>
        protected override int DraftLayerCount => Spec.NextN > 0 ? 1 : 0;

        /// <summary>Whether <paramref name="layer"/> is the NextN block (past the trunk).</summary>
        private bool IsNextNLayer(int layer) => layer >= Spec.Layers;

        /// <summary>The NextN block's weights besides its experts (suffixes of <c>blk.{trunk layers}</c>).</summary>
        private static readonly string[] NextNWeights =
        {
            "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight",
            "attn_norm.weight", "ffn_norm.weight", "attn_output.weight",
            "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight",
            "attn_k_b.weight", "attn_v_b.weight", "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.k_norm.weight",
            "indexer.k_norm.bias", "indexer.proj.weight", "indexer_compressor_gate.weight", "indexer_compressor_ape.weight",
            "ffn_gate_inp.weight", "exp_probs_b.bias",
        };

        protected override string[] DraftLayerWeights => NextNWeights;

        /// <summary>Tests: the active request's KDA states' bytes: the live ones (conv windows and delta states) and a verify
        /// window's buffers (saved inputs or snapshots, and the conv history), over its KDA layers.</summary>
        internal (long Live, long Verify, int Layers) KdaStateBytesForTests()
        {
            long live = 0, verify = 0;
            int layers = 0;
            foreach (RecurrentState state in ActiveRecurrentStates())
            {
                if (state is not Qwen35RuntimeModel.DeviceGdnState kda) continue;
                live += kda.StateBytes - kda.SpecBufferBytes;
                verify += kda.SpecBufferBytes;
                layers++;
            }
            return (live, verify, layers);
        }
    }
}
