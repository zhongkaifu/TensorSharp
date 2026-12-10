// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;

namespace TensorSharp.Models
{
    public partial class Qwen35RuntimeModel
    {
        // Text LoRA on one device, in the whole-forward graphs: GraphStep.MatMul adds the step's adapter's delta to every product
        // of a weight it adapts. Those are a full-attention layer's projections (attn_q, whose rows are the queries and their
        // gates, attn_k and attn_v, or attn_qkv where they were fused at load, and attn_output), a dense layer's SwiGLU
        // (ffn_gate and ffn_up, or ffn_gate_up, and ffn_down; the SwigluFfn region is left unopened while one of them is adapted,
        // since its kernel reads the weights itself) and an untied LM head. A Gated DeltaNet layer's in-projection runs as row
        // blocks of its packed weight (MatMulRows) and routed and shared experts as MulMatId and concurrent branches, which take
        // no delta, so their weights are refused rather than adapted on some paths only.
        private static readonly HashSet<string> s_textLoraAttention = new(StringComparer.Ordinal)
        {
            "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output",
        };

        private static readonly HashSet<string> s_textLoraDenseFfn = new(StringComparer.Ordinal)
        {
            "ffn_gate", "ffn_up", "ffn_gate_up", "ffn_down",
        };

        protected override bool SupportsTextLora => true;

        protected override bool AppliesTextLoraInGraphs => true;

        protected override string TextLoraWeightRefusal(string weightName)
        {
            // PRISM files store the projections Hadamard-rotated, which a delta on the checkpoint's weights is not.
            if (BonsaiHadamard != null)
                return "is stored Hadamard-rotated (PRISM), and a LoRA delta is not";
            if (weightName == "output.weight")
                return null;
            if (IsDecoderLayerProjection(weightName, s_textLoraDenseFfn))
                return null;
            if (IsDecoderLayerProjection(weightName, s_textLoraAttention))
                return IsAttentionLayer(LayerOf(weightName))
                    ? null
                    : "belongs to a Gated DeltaNet layer, whose packed in-projection runs as row blocks that take no LoRA delta";
            return "is not one of the projections qwen35 applies a LoRA delta to";
        }

        /// <summary>N of <c>blk.N.*</c> (the name has passed <see cref="ModelBase.IsDecoderLayerProjection"/>).</summary>
        private static int LayerOf(string weightName)
        {
            int dot = weightName.IndexOf('.', 4);
            return int.Parse(weightName.AsSpan(4, dot - 4), NumberStyles.None, CultureInfo.InvariantCulture);
        }
    }
}
