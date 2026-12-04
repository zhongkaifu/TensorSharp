// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek's DSpark drafter on the runtime (docs/design/deepseek-unified.md G10): the shared block drafter's family-block
    /// backbone (StandardDecoderModel.FamilyBlockDraft.cs) runs the drafter's stages as this family's layers past the stack
    /// (raw layers: compress ratio 0, the raw rotary, no indexer, no Engram), with the hooks below, as the legacy native engine
    /// ran them (ggml_ops_deepseek4.cpp build_dspark_*):
    /// <list type="bullet">
    /// <item><b>Features</b>: the mean of the hyper-connection streams (<c>hc_mean</c>) at each target layer: V4's targets are
    /// layer outputs (the stream entering the next layer), V4.1's the attention inputs after Engram
    /// (<see cref="StandardDecoderModel.CapturesFollowLayerPrologue"/>).</item>
    /// <item><b>Ring keys</b>: <c>attn_kv</c> over the encoded rows, its norm, the raw rotary at the rows' positions, the cache's
    /// rounding (V4.1 FP8) and the F16 store's.</item>
    /// <item><b>Attention</b>: the stage's queries over the ring and the block (the key is the value) with the sinks, at the
    /// trunk's precision (V4.1 exact F32).</item>
    /// <item><b>Head</b>: V4 mixes the last stage's streams with the drafter's <c>hc_head_*</c>, V4.1 collapses them with the
    /// last feed-forward block's delayed gate; then the drafter's norm and the trunk's head.</item>
    /// </list>
    /// </summary>
    internal partial class DeepSeek4RuntimeModel
    {
        /// <summary>V4.1's drafters name attention inputs after Engram and record their experts; V4's name layer outputs.</summary>
        private protected virtual bool DrafterTargetsLayerInputs => false;

        /// <summary>The trunk's attention precision on the drafter's stages (V4.1: exact F32, as its trunk).</summary>
        private protected virtual bool ExactF32Attention => false;

        protected override DFlashConfig.FamilyShape FamilyDrafterShape => new()
        {
            TargetArchitecture = Config.Architecture,
            Layouts = DrafterTargetsLayerInputs ? new[] { "deepseek41-dspark", DFlashConfig.ArchName }
                : new[] { "deepseek4-dspark", "deepseek_v4_flash_dspark_draft", "" },
            HiddenSize = Config.HiddenSize,
            NumHeads = Config.NumHeads,
            HeadDim = _headDim,
            SlidingWindow = _window,
            Eps = Config.Eps,
            RopeDims = _ropeDims,
            HyperConnections = _hc,
            NumLayers = Config.NumLayers,
            VocabSize = Config.VocabSize,
            ExpertsUsed = ExpertsUsed,
            TargetsAreLayerOutputs = !DrafterTargetsLayerInputs,
            DrafterRecordsExperts = DrafterTargetsLayerInputs,
        };

        /// <summary>The drafter's head mixer's scale (V4's <c>hc_head_scale</c>).</summary>
        private float[] _draftHeadScale;

        protected override void PrepareFamilyDrafterWeights(int firstLayer, int stages)
        {
            string[] required =
            {
                "attn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv.weight", "attn_kv_a_norm.weight",
                "attn_sinks.weight", "attn_output_a.weight", "attn_output_b.weight", "ffn_norm.weight", "ffn_gate_inp.weight",
                "exp_probs_b.bias", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight", "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight",
            };
            for (int l = firstLayer; l < firstLayer + stages; l++)
            {
                foreach (string suffix in required)
                    if (!HasWeight(LayerName(l, suffix)))
                        throw new NotSupportedException($"{Family}: the DSpark drafter's stage {l - firstLayer} has no {suffix}.");
                SplitGroupedOutput(l);
                foreach (string part in new[] { "attn", "ffn" })
                {
                    string name = LayerName(l, $"hc_{part}_scale.weight");
                    _hcScales[name] = HostFloats(name, 3);
                }
            }
            if (!HasHeadMixer) return;
            string prefix = DFlashConfig.WeightPrefix;
            foreach (string part in new[] { "hc_head_fn.weight", "hc_head_scale.weight", "hc_head_base.weight" })
                if (!HasWeight(prefix + part))
                    throw new NotSupportedException($"{Family}: the DSpark drafter has no {part} (V4's head mixer).");
            _draftHeadScale = HostFloats(prefix + "hc_head_scale.weight", 1);
        }

        /// <summary>The mean of the hyper-connection streams of a captured row [hc·n, rows]: [n, rows] (the legacy's hc_mean:
        /// the streams added in order, then scaled by 1/hc).</summary>
        protected override int EmitCaptureRow(GraphStep step, int stream)
        {
            int rows = step.Rows;
            long n = Config.HiddenSize;
            const long f = sizeof(float);
            int flat = step.Cont(stream);
            int sum = -1;
            for (int c = 0; c < _hc; c++)
            {
                int part = step.Cont(step.View2(flat, n, rows, _hc * n * f, c * n * f));
                sum = sum < 0 ? part : step.Op(GraphOp.Add, sum, part);
            }
            return step.Op(GraphOp.Scale, stackalloc[] { sum }, default, stackalloc[] { 1f / _hc });
        }

        protected override int EmitFamilyDraftKey(GraphStep step, int layer, int encoded, int rows, int positions)
        {
            // (rows: the encoded rows' count, which a follow's may not be the step's)
            int k = step.RmsNorm(step.MatMul(LayerName(layer, "attn_kv.weight"), encoded, rows), LayerName(layer, "attn_kv_a_norm.weight"));
            k = RoundKey(step, RotateTail(step, step.Cont(step.Reshape(k, _headDim, 1, rows)), _headDim, 1, rows, RotaryOf(layer), positions));
            return step.Op(GraphOp.Cast, stackalloc[] { step.Op(GraphOp.Cast, stackalloc[] { k }, stackalloc long[] { GraphFormat.F16 }) },
                stackalloc long[] { GraphFormat.F32 });
        }

        protected override int EmitFamilyDraftAttention(GraphStep step, int layer, int q, int keys, int mask, float scale)
            => step.FlashAttention(q, keys, keys, mask, scale, sinks: step.Weight(LayerName(layer, "attn_sinks.weight")), exactF32: ExactF32Attention);

        /// <summary>V4: the drafter's head mixer (<c>hc_head_*</c>) over the last stage's streams, the trunk head's recipe without
        /// the output norm.</summary>
        protected override int EmitFamilyDraftHeadInput(GraphStep step, int stream)
            => HeadCollapse(step, stream, DFlashConfig.WeightPrefix + "hc_head_fn.weight", DFlashConfig.WeightPrefix + "hc_head_base.weight", _draftHeadScale);

        /// <summary>The streams collapsed by the head mixer <paramref name="fn"/> / <paramref name="baseW"/> / <paramref name="scale"/>:
        /// pre = sigmoid(fn · rms(streams) · s + b) + eps, then the weighted sum of the streams [n, rows].</summary>
        private protected int HeadCollapse(GraphStep step, int stream, string fn, string baseW, float[] scale)
        {
            int rows = step.Rows;
            long n = Config.HiddenSize;
            if (scale.Length >= _hc)
                throw new NotSupportedException($"{Family}: a per-stream head scale ({scale.Length} values) is not supported.");
            int mixes = HcMixes(step, stream, fn);                                                           // [hc, rows]
            int pre = step.Op(GraphOp.Scale, stackalloc[] { mixes }, default, stackalloc[] { scale[0] });
            pre = step.Op(GraphOp.Add, pre, step.Weight(baseW));
            pre = step.Op(GraphOp.ScaleBias, stackalloc[] { step.Op(GraphOp.Sigmoid, pre) }, default, stackalloc[] { 1f, _hcEps });
            return HcPre(step, step.Reshape(step.Cont(stream), n, _hc, rows), pre);
        }

        /// <summary>The drafter's stages are raw layers past the stack: their SwiGLU clamps are the last layer's (the legacy
        /// padded its per-layer clamps with the last value).</summary>
        private float ClampOf(float[] clamps, int layer)
        {
            if (clamps.Length == 0) return 0f;
            float limit = clamps[Math.Min(layer, clamps.Length - 1)];
            return limit > 1e-6f ? limit : 0f;
        }
    }
}
