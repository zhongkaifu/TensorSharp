// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System;
using TensorSharp.Runtime.Speculative;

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
    /// <para>
    /// <b>Loaded only to draft with</b> (decision D25): the block is one more MLA + 288-expert layer of weights (about 2-3% of the
    /// real model) and (512 + 256) x 2 more bytes of K = V and indexer rows a token in every slot (+9.1% of the trunk's), which a
    /// run that never drafts with it must not pay (design §6.3: KV per token at most the legacy's). It loads when the operator's
    /// speculation drafts with a per-token head (<see cref="SpeculationOptions.DraftsWith"/>: <c>--spec</c>, <c>--spec-type</c>
    /// <c>auto</c> or <c>draft-head</c>); otherwise none of its tensors are read and no slot holds its rows, and the model is the
    /// trunk alone, as a checkpoint without the block would load.
    /// </para>
    /// </summary>
    internal sealed partial class Glm5NextRuntimeModel
    {
        /// <summary>Whether the operator's speculation drafts with a per-token head (D25): the NextN block loads only then.</summary>
        private readonly bool _draftsWithNextN;

        /// <summary>The first NextN block is the draft layer when the run drafts with it (later ones, none in the published files,
        /// are not read); none otherwise (D25).</summary>
        protected override int DraftLayerCount => Spec.NextN > 0 && _draftsWithNextN ? 1 : 0;

        /// <summary>The model line's account of the NextN block: loaded as the draft layer, or left unread and why (a later
        /// speculation request that wants the head declines and points here).</summary>
        private string NextNLoadNote(Glm5NextSpec p)
            => p.NextN <= 0 ? ""
                : DraftLayerCount > 0 ? $"; NextN block {p.Layers} (draft layer)"
                : $"; NextN block {p.Layers} not loaded (no speculation drafts with it; --spec with --spec-type auto or draft-head " +
                  "loads it)";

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

        /// <summary>The draft layer's weights the runtime checks are loaded: the absorbed MLA weights made on the devices
        /// (Glm5NextRuntimeModel.Absorbed.cs) are the family's own, checked by its weight validation.</summary>
        protected override string[] DraftLayerWeights => AbsorbedOnDevice ? Array.FindAll(NextNWeights, w => !IsAbsorbedName("." + w)) : NextNWeights;

        /// <summary>Tests (D25): every weight the load kept, by name, with its bytes (a host or device tensor's storage, a quantized
        /// weight's or an expert stack's raw bytes).</summary>
        internal System.Collections.Generic.SortedDictionary<string, long> LoadedWeightBytesForTests()
        {
            var bytes = new System.Collections.Generic.SortedDictionary<string, long>(System.StringComparer.Ordinal);
            foreach (var (name, tensor) in _weights) bytes[name] = tensor.Storage.ByteLength;
            foreach (var (name, weight) in _quantWeights) bytes[name] = weight.RawBytes;
            foreach (var (name, stack) in _stackedExpertWeights) bytes[name] = stack.TotalRawBytes;
            return bytes;
        }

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
