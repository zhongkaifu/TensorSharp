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
using System.Linq;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Hyper-parameters of a DFlash speculative drafter GGUF
    /// (general.architecture = "dflash"), the block drafter that ships alongside a
    /// target model (Muse-Glimmer, Qwen 3.8, ...). Parsed from the drafter file
    /// only; every tensor the drafter needs beyond its own blocks (token_embd,
    /// output) is borrowed from the target model.
    ///
    /// TWO GENERATIONS share this architecture id, and which one a file is comes
    /// from the keys it carries, not from its name:
    ///
    ///   DFlash  - plain block diffusion. Each block position's token is the
    ///             argmax of the target LM head over that position's draft hidden
    ///             state, chosen INDEPENDENTLY of its neighbours.
    ///   DFlash2 - the same backbone plus two additions
    ///             (<see cref="HasConv"/> / <see cref="HasSelector"/>):
    ///               * a grouped dynamic depthwise K-tap convolution wrapped
    ///                 around every attention and every FFN sublayer
    ///                 (dflash.conv_kernel_size / dflash.conv_group_size), whose
    ///                 taps are produced per token by a projection of that
    ///                 sublayer's own input and masked at the block boundary, and
    ///               * a CANDIDATE SELECTOR (dflash.selector_rank /
    ///                 dflash.selector_top_k): instead of an independent argmax,
    ///                 the top-K candidates of adjacent positions are scored
    ///                 pairwise through two low-rank [vocab, r] codebooks and the
    ///                 block is read off as a walk through that lattice, so a
    ///                 position's token is conditioned on the one before it.
    ///             Both are no-ops when their keys are absent, which is what lets
    ///             one code path serve both generations.
    ///
    /// DFlash runs three passes (llama.cpp src/models/dflash.cpp):
    ///   A. ENCODE  - the target's per-layer INPUT residuals at
    ///                <see cref="TargetLayerIds"/>, concatenated into one
    ///                <see cref="FeatureSize"/>-wide row per committed position,
    ///                projected by fc.weight and RMS-normed by enc.output_norm.
    ///   B. INJECT  - that row feeds attn_k / attn_v of every draft layer; the
    ///                keys get a per-head RMSNorm + NeoX RoPE at the target
    ///                position and land in the drafter's own KV ring. No Q, no
    ///                attention, no FFN.
    ///   C. DRAFT   - [anchor, MASK x (block_size-1)] runs the 5 draft blocks
    ///                non-causally over [ring window | the block's own keys] and
    ///                the TARGET's LM head turns the result into
    ///                <see cref="BlockSize"/> rows of logits. Row 0 is the
    ///                anchor's own prediction and is discarded.
    /// </summary>
    public sealed class DFlashConfig
    {
        /// <summary>general.architecture of a DFlash drafter GGUF.</summary>
        public const string ArchName = "dflash";

        /// <summary>Name prefix under which the drafter's tensors are merged into
        /// the target model's shared weight dictionaries (mirrors Gemma 4's
        /// "mtp." prefix).</summary>
        public const string WeightPrefix = "dflash.";

        /// <summary>ggml GGML_ROPE_TYPE_NEOX. llama.cpp maps LLM_ARCH_DFLASH to
        /// LLAMA_ROPE_TYPE_NEOX, i.e. the split-halves flavour -- NOT the
        /// interleaved-pair (NORM, mode 0) RoPE the Muse-Glimmer target uses.</summary>
        public const int RopeTypeNeoX = 2;

        /// <summary>dflash.block_count (draft decoder blocks).</summary>
        public int NumLayers { get; private set; }

        /// <summary>dflash.embedding_length; must equal the target's hidden size.</summary>
        public int HiddenSize { get; private set; }

        /// <summary>dflash.feed_forward_length.</summary>
        public int IntermediateSize { get; private set; }

        /// <summary>dflash.attention.head_count (draft query heads).</summary>
        public int NumHeads { get; private set; }

        /// <summary>dflash.attention.head_count_kv. Note this is the DRAFTER's own
        /// GQA ratio (8 kv heads for Muse-Glimmer's dflash) and is unrelated to the
        /// target's (2) -- the drafter keeps a KV cache of its own.</summary>
        public int NumKVHeads { get; private set; }

        /// <summary>dflash.attention.key_length == value_length.</summary>
        public int HeadDim { get; private set; }

        /// <summary>dflash.rope.freq_base.</summary>
        public float RopeBase { get; private set; }

        /// <summary>dflash.attention.layer_norm_rms_epsilon. Every RMSNorm in the
        /// drafter (encoder, per-head Q/K, pre-attention, pre-FFN, final) uses it.</summary>
        public float Eps { get; private set; }

        /// <summary>dflash.block_size: the WIDTH of one draft block, including the
        /// anchor row. The number of usable drafts is <see cref="MaxDraftTokens"/>.</summary>
        public int BlockSize { get; private set; }

        /// <summary>dflash.target_layers: the target layers whose INPUT residual
        /// feeds the encoder, in the order they are concatenated. The converter
        /// already shifted these by +1, so id L means "the hidden state entering
        /// 0-based target layer L" == "the output of target layer L-1".</summary>
        public int[] TargetLayerIds { get; private set; } = Array.Empty<int>();

        /// <summary>dflash.attention.sliding_window (the drafter's own SWA span,
        /// applied against its KV ring).</summary>
        public int SlidingWindow { get; private set; }

        /// <summary>dflash.attention.sliding_window_pattern, one bool per draft
        /// layer (all true for the shipped drafter).</summary>
        public bool[] SwaPattern { get; private set; } = Array.Empty<bool>();

        /// <summary>tokenizer.ggml.mask_token_id: the id filling every draft slot
        /// past the anchor.</summary>
        public int MaskTokenId { get; private set; } = -1;

        /// <summary>dflash.conv_kernel_size: taps of the grouped dynamic
        /// convolution (2 for the shipped DFlash2 drafters). 0 = no convolution,
        /// i.e. a first-generation DFlash file.</summary>
        public int ConvKernelSize { get; private set; }

        /// <summary>dflash.conv_group_size: channels sharing one dynamic tap
        /// coefficient (16). The STATIC part of the kernel is per channel
        /// (blk.N.attn_conv_base); only the per-token delta is per group.</summary>
        public int ConvGroupSize { get; private set; }

        /// <summary>dflash.selector_rank: width of the two [vocab, r] transition
        /// codebooks. 0 = no selector (plain DFlash).</summary>
        public int SelectorRank { get; private set; }

        /// <summary>dflash.selector_top_k: candidates kept per block position
        /// before the lattice walk (16).</summary>
        public int SelectorTopK { get; private set; }

        /// <summary>Channel groups of the dynamic convolution
        /// (<see cref="HiddenSize"/> / <see cref="ConvGroupSize"/>).</summary>
        public int ConvNumGroups => ConvGroupSize > 0 ? HiddenSize / ConvGroupSize : 0;

        /// <summary>Columns of one conv_proj output row: both sides (the sublayer's
        /// input and its output) x taps x groups.</summary>
        public int ConvProjOutSize => 2 * ConvKernelSize * ConvNumGroups;

        /// <summary>True when this drafter wraps its sublayers in the DFlash2
        /// grouped dynamic convolution.</summary>
        public bool HasConv => ConvKernelSize > 0 && ConvGroupSize > 0;

        /// <summary>True when this drafter picks its block through the DFlash2
        /// candidate-selector lattice instead of a per-position argmax.</summary>
        public bool HasSelector => SelectorRank > 0 && SelectorTopK > 0;

        /// <summary>dflash.markov_rank: width of the DSpark Markov head (w1 rows /
        /// w2 columns) that conditions every draft position on the one before it,
        /// like the DSV4 DSpark head. 0 = no Markov head (a plain DFlash / DFlash2
        /// drafter). The Nemotron-3.5 DSpark drafter ships rank 512; llama.cpp
        /// derives it from the markov_w1.weight tensor shape rather than a key,
        /// which is why the shipped GGUF carries no dflash.markov_rank.</summary>
        public int MarkovRank { get; private set; }

        /// <summary>dflash.sample_from_anchor (llama.cpp's build_dspark_markov_head): true when EVERY block row is a
        /// draft and takes the Markov bias, the chain seeded by the anchor; false (SpecForge's "bonus anchor", the
        /// Nemotron-3.5 DSpark export) when row 0 is the anchor's own slot, which passes unbiased and is not a draft:
        /// drafting starts at row 1 with the chain seeded by the anchor, so a block of B rows proposes B - 1. llama.cpp
        /// treats a missing key as true; the key may be stored as a bool or as the string "true" / "false".</summary>
        public bool SampleFromAnchor { get; private set; } = true;

        /// <summary>True when this drafter carries a per-head attention-sink logit (blk.N.attn_sinks.weight, as
        /// llama.cpp names it, or a bare blk.N.attn_sinks; e.g. the Nemotron-3.5 DSpark module): one extra logit per head
        /// in every query's softmax (ggml_soft_max_add_sinks), which takes part in the normalization and weighs no value.</summary>
        public bool HasAttentionSinks { get; private set; }

        /// <summary>
        /// dflash.logit_scale: the multiplier the TARGET applies to its LM-head
        /// output. Only the DFlash2 selector needs it, and it needs it badly: the
        /// lattice ADDS the unary logit to a transition score, so an unscaled unary
        /// term is simply the wrong size and swamps the transition it is supposed to
        /// compete with. (Plain DFlash takes an argmax, which is invariant under a
        /// positive scale, which is why llama.cpp's DFlash graph can ignore it and
        /// why this key only appears on a DFlash2 file whose target has one -
        /// Muse-Glimmer's 0.196, against Qwen 3.8's absent = 1.0.)
        /// </summary>
        public float LogitScale { get; private set; } = 1f;

        /// <summary>dflash.final_logit_softcapping: the target's tanh softcap, applied
        /// to the selector's unary term after <see cref="LogitScale"/>. 0 = none.
        /// Same reasoning as <see cref="LogitScale"/>: monotonic, so it cannot change
        /// which candidates the top-k picks, but it very much changes how they weigh
        /// against the transition scores.</summary>
        public float FinalLogitSoftcap { get; private set; }

        /// <summary>True when the selector's unary term needs the target's logit
        /// transform applied before it enters the lattice.</summary>
        public bool HasUnaryLogitTransform => LogitScale != 1f || FinalLogitSoftcap > 0f;

        /// <summary>dflash.rope.scaling.*: YaRN context scaling of the drafter's rotary (the Nemotron-3.5 DFlash module:
        /// factor 128 over an original context of 8192). <see cref="RopeFreqScale"/> is 1 / factor (1 = none); the YaRN
        /// terms default as llama.cpp's do (extrapolation 1, attention factor 1, beta fast 32, beta slow 1), so the rotary
        /// carries ggml's magnitude 1 + 0.1 ln(factor).</summary>
        public float RopeFreqScale { get; private set; } = 1f;

        public int RopeOriginalContext { get; private set; }

        public float YarnExtFactor { get; private set; }

        public float YarnAttnFactor { get; private set; } = 1f;

        public float YarnBetaFast { get; private set; } = 32f;

        public float YarnBetaSlow { get; private set; } = 1f;

        /// <summary>True when the drafter's rotary is YaRN-scaled.</summary>
        public bool HasYarn => YarnExtFactor != 0f;

        /// <summary>
        /// True for a drafter whose layers attend the whole history (no dflash.attention.sliding_window: the Nemotron-3.5
        /// DFlash module). TensorSharp's drafter keeps its history in a ring, so such a drafter is served with a window of
        /// the trunk's context, at most <see cref="FullAttentionWindowCap"/> positions (<see cref="ServeFullAttention"/>):
        /// past that many positions of context a draft sees the latest ones. A draft is verified by the target, so the
        /// window changes how many drafts are accepted, never the output.
        /// </summary>
        public bool FullAttention { get; private set; }

        /// <summary>The widest window a full-attention drafter is served with (its ring holds this many positions plus a
        /// block: 98 MB of F32 K/V for the Nemotron-3.5 DFlash module's six layers).</summary>
        public const int FullAttentionWindowCap = 8192;

        /// <summary>A full-attention drafter (<see cref="FullAttention"/>) attends the last
        /// min(<paramref name="contextLength"/>, <see cref="FullAttentionWindowCap"/>) positions (the cap when the
        /// trunk's context is not known); no-op for a sliding-window drafter.</summary>
        public void ServeFullAttention(int contextLength)
        {
            if (!FullAttention) return;
            SlidingWindow = contextLength > 0 ? Math.Min(contextLength, FullAttentionWindowCap) : FullAttentionWindowCap;
        }

        /// <summary>dflash.attention.causal: block row i attends to block rows 0..i only.
        /// False (or absent) for DFlash / DFlash2, which draft non-causally inside the
        /// block; true for a DSpine drafter and for the Nemotron-3.5 DSpark module (its
        /// llama.cpp context keeps the causal mask over the block's keys).</summary>
        public bool CausalBlock { get; private set; }

        /// <summary>The admitted causal DFlash2 companion reads the target's prepared mixer inputs.</summary>
        internal bool MixerInputTaps { get; private set; }

        /// <summary>dflash.dspine.version: the layout of a DSpine export (eng/dspine-to-gguf.py
        /// writes 1). 0 = not a DSpine drafter. DSpine (Tencent) is a DFlash block drafter with
        /// block-causal attention and a code bridge written into the residual stream after
        /// every layer; its block is read off an exact-sender refinement of the last write
        /// (see ModelBase.DSpine.cs).</summary>
        public int DSpineVersion { get; private set; }

        /// <summary>dflash.dspine.code_size: width of the bridge's token codes (C).</summary>
        public int DSpineCodeSize { get; private set; }

        /// <summary>dflash.dspine.rank: width of the bridge's gated messages (R).</summary>
        public int DSpineRank { get; private set; }

        /// <summary>dflash.dspine.eps: the bridge's normalization epsilon.</summary>
        public float DSpineEps { get; private set; }

        /// <summary>dflash.dspine.head_topk: candidates per block row of the refinement lattice (K).</summary>
        public int DSpineTopK { get; private set; }

        /// <summary>True for a DSpine drafter.</summary>
        public bool IsDSpine => DSpineVersion > 0;

        // ---------------------------------------------------------------- the family-block backbone

        /// <summary>
        /// True for a drafter whose stages are the TARGET family's own blocks (DeepSeek V4.1 DSpark: hyper-connections, the
        /// family's attention over the drafter's ring and the block, its MoE), not the dense DFlash layer: the shared block
        /// drafter emits each stage with the family's block emission (StandardDecoderModel.FamilyBlockDraft.cs). Its context
        /// path is DFlash's (features -> <c>fc</c> = main_proj -> <c>enc.output_norm</c> = main_norm -> each stage's ring key),
        /// its head the family's stream collapse, the drafter's norm, the trunk's head, the Markov chain and, where the file has
        /// one, the confidence projection (<see cref="HasConfidenceHead"/>).
        /// </summary>
        public bool FamilyBlocks { get; private set; }

        /// <summary>The family-block drafter's file layout: <c>deepseek41-dspark</c> (its stages spelled <c>mtp.*</c> or
        /// <c>dspark.*</c>) or <c>dflash</c> (llama.cpp's export of the V4.1 1017 drafter); null otherwise.</summary>
        public string FamilyLayout { get; private set; }

        /// <summary>A family-block drafter's routed experts per stage and the experts each row takes (its file's, else the
        /// trunk's).</summary>
        public int ExpertCount { get; private set; }

        public int ExpertsUsed { get; private set; }

        /// <summary>A confidence projection (<c>conf_proj</c>, [hidden + Markov rank, 1]): each draft's confidence is
        /// sigmoid(conf_proj · [h ; w1[prev]]) of the head's collapsed row h before the drafter's norm, not the softmax of its
        /// column.</summary>
        public bool HasConfidenceHead { get; private set; }

        /// <summary>Every block row sees the same committed window: the <see cref="SlidingWindow"/> positions before the anchor
        /// (DeepSeek's DSpark mask), not a window ending at the row's own position.</summary>
        public bool WindowBeforeAnchor { get; private set; }

        /// <summary>A family whose blocks a drafter's stages are tells the parser the trunk geometry the stages share, the drafter
        /// layouts it serves and how their target layers are named (<see cref="FromFamilyDrafter"/>).</summary>
        public sealed record FamilyShape
        {
            /// <summary>The trunk's architecture (<c>deepseek41</c>); its <c>{arch}.dspark.*</c> keys, where a target has them,
            /// record a <c>dflash</c> export's noise token and Markov rank (the drafter's own say them otherwise).</summary>
            public required string TargetArchitecture { get; init; }
            /// <summary>The drafter architectures the family serves.</summary>
            public required string[] Layouts { get; init; }
            public required int HiddenSize { get; init; }
            public required int NumHeads { get; init; }
            public required int HeadDim { get; init; }
            public required int SlidingWindow { get; init; }
            public required float Eps { get; init; }
            public required int RopeDims { get; init; }
            public required int HyperConnections { get; init; }
            public required int NumLayers { get; init; }
            public required int VocabSize { get; init; }
            /// <summary>The trunk's experts a row takes.</summary>
            public required int ExpertsUsed { get; init; }
        }

        /// <summary>Whether <paramref name="draft"/> is a family-block drafter: a DeepSeek DSpark file in one of its layouts (V4's
        /// <c>deepseek4-dspark</c> and unnamed exports among them, which a V4.1 target then refuses by name).</summary>
        public static bool IsFamilyBlockDrafter(GgufFile draft)
        {
            ArgumentNullException.ThrowIfNull(draft);
            string arch = draft.GetString("general.architecture") ?? string.Empty;
            if (arch is "deepseek4-dspark" or "deepseek41-dspark" or "deepseek_v4_flash_dspark_draft") return true;
            if (arch == ArchName) return draft.Tensors.ContainsKey("blk.0.hc_attn_fn.weight");
            return arch.Length == 0 && (draft.Tensors.ContainsKey("mtp.0.hc_attn_fn.weight") || draft.Tensors.ContainsKey("dspark.0.hc_attn_fn.weight"));
        }

        /// <summary>
        /// A family-block drafter's configuration (DeepSeek V4.1 DSpark, the legacy dsv4_scan_dspark's rules): the layout from its
        /// architecture; block size, stage count, Markov rank, noise token, target layers and experts from its <c>dspark.*</c>
        /// keys (a <c>dflash</c> export's geometry under <c>dflash.*</c>, its noise token and Markov rank from the target's
        /// <c>{arch}.dspark.*</c> where the target records its drafter, else from the drafter's own
        /// <c>tokenizer.ggml.mask_token_id</c> and <c>markov_w1</c> rows, as llama.cpp reads them; a target's record must agree
        /// with the drafter). The target layers name the stream entering the layer after its
        /// prologue (V4.1's attention input after Engram), which the runtime captures there. Refuses a layout the family does
        /// not serve, a geometry other than the trunk's, a drafter that does not record its experts, and a bonus-anchor or
        /// multi-pass export, naming why.
        /// </summary>
        public static DFlashConfig FromFamilyDrafter(GgufFile draft, GgufFile target, FamilyShape shape)
        {
            ArgumentNullException.ThrowIfNull(draft);
            ArgumentNullException.ThrowIfNull(shape);
            string arch = draft.GetString("general.architecture") ?? string.Empty;
            if (Array.IndexOf(shape.Layouts, arch) < 0)
                throw new NotSupportedException(
                    $"A '{(arch.Length == 0 ? "(no architecture)" : arch)}' drafter is not a {shape.TargetArchitecture} DSpark drafter " +
                    $"(this target takes {string.Join(" or ", shape.Layouts)}).");
            bool dflash = arch == ArchName;
            string tp = shape.TargetArchitecture + ".dspark.";
            int U(string[] keys, int fallback)
            {
                foreach (string k in keys)
                    if (draft.Metadata.ContainsKey(k)) return (int)draft.GetUint32(k);
                return fallback;
            }
            int[] A(params string[] keys)
            {
                foreach (string k in keys)
                    if (draft.GetInt32Array(k) is { } v) return v;
                return null;
            }
            int TargetU(string key) => target != null && target.Metadata.ContainsKey(tp + key) ? (int)target.GetUint32(tp + key) : -1;

            var cfg = new DFlashConfig { FamilyBlocks = true, FamilyLayout = arch };
            int[] targets;
            if (dflash)
            {
                cfg.BlockSize = U(new[] { "dflash.block_size" }, 0);
                cfg.NumLayers = U(new[] { "dflash.block_count" }, 0);
                targets = A("dflash.target_layers");
                cfg.ExpertCount = U(new[] { "dflash.expert_count" }, 0);
                cfg.ExpertsUsed = U(new[] { "dflash.expert_used_count" }, 0);
                // The noise token and Markov rank: the target's record of its drafter where it has one (unsloth's 1017 GGUFs),
                // else the drafter's own, as llama.cpp reads every dflash export (tokenizer.ggml.mask_token_id, markov_w1's
                // rows): a target from another publisher records no drafter. Where both say, they must agree.
                const string maskKey = "tokenizer.ggml.mask_token_id";
                int ownNoise = draft.Metadata.ContainsKey(maskKey) ? (int)draft.GetUint32(maskKey) : -1;
                int ownRank = FamilyHeadTensor(draft, cfg.NumLayers, "markov_w1.weight") is { } w1 ? (int)draft.Tensors[w1].Shape[0] : 0;
                int recordedNoise = TargetU("noise_token_id"), recordedRank = TargetU("markov_rank");
                if (recordedNoise >= 0 && ownNoise >= 0 && recordedNoise != ownNoise)
                    throw new NotSupportedException($"The dflash drafter's noise token {ownNoise} ({maskKey}) does not match the target's " +
                        $"{tp}noise_token_id {recordedNoise}.");
                if (recordedRank > 0 && ownRank > 0 && recordedRank != ownRank)
                    throw new NotSupportedException($"The dflash drafter's Markov rank {ownRank} (markov_w1) does not match the target's " +
                        $"{tp}markov_rank {recordedRank}.");
                cfg.MaskTokenId = recordedNoise >= 0 ? recordedNoise : ownNoise;
                cfg.MarkovRank = recordedRank > 0 ? recordedRank : ownRank;
                if (cfg.MaskTokenId < 0 || cfg.MarkovRank <= 0)
                    throw new NotSupportedException($"A dflash DSpark export takes its noise token and Markov rank from the target's {tp}* " +
                        $"metadata or from its own {maskKey} and markov_w1; this pair records no " +
                        $"{(cfg.MaskTokenId < 0 ? "noise token" : "Markov rank")}.");
                if (draft.Metadata.TryGetValue("dflash.sample_from_anchor", out object anchor) && anchor is false)
                    throw new NotSupportedException("dflash.sample_from_anchor=false (bonus-anchor drafters) is not implemented for a family-block drafter.");
                if (draft.Metadata.TryGetValue("dflash.hyper_connection.single_pass", out object single) && single is false)
                    throw new NotSupportedException($"dflash.hyper_connection.single_pass=false is not a {shape.TargetArchitecture} drafter.");
                void Same(string key, int want)
                {
                    if (draft.Metadata.ContainsKey(key) && (int)draft.GetUint32(key) != want)
                        throw new NotSupportedException($"The dflash drafter's {key} {draft.GetUint32(key)} does not match the target's {want}.");
                }
                Same("dflash.embedding_length", shape.HiddenSize);
                Same("dflash.attention.head_count", shape.NumHeads);
                Same("dflash.attention.key_length", shape.HeadDim);
                Same("dflash.hyper_connection.count", shape.HyperConnections);
                int[] recorded = target?.GetInt32Array(tp + "target_layers");
                if ((TargetU("block_size") >= 0 && TargetU("block_size") != cfg.BlockSize)
                    || (TargetU("expert_count") >= 0 && TargetU("expert_count") != cfg.ExpertCount)
                    || (TargetU("expert_used_count") >= 0 && TargetU("expert_used_count") != cfg.ExpertsUsed)
                    || (recorded != null && targets != null && !recorded.AsSpan().SequenceEqual(targets)))
                    throw new NotSupportedException($"The dflash drafter does not match the target's {tp}* metadata.");
            }
            else
            {
                cfg.BlockSize = U(new[] { "dspark.block_size" }, 0);
                cfg.MarkovRank = U(new[] { "dspark.markov_rank" }, 0);
                cfg.MaskTokenId = U(new[] { "dspark.noise_token_id" }, -1);
                cfg.NumLayers = U(new[] { "dspark.n_layers", "dspark.stage_count", "dspark.layer_count" }, 0);
                targets = A("dspark.target_layer_ids", "dspark.target_layers");
                cfg.ExpertCount = U(new[] { "dspark.expert_count" }, 0);
                cfg.ExpertsUsed = U(new[] { "dspark.expert_used_count" }, 0);
            }
            if (cfg.ExpertsUsed <= 0 || cfg.ExpertCount <= 0)
                throw new NotSupportedException($"A {cfg.FamilyLayout} drafter must record its expert count and the experts a row takes.");
            if (targets == null || targets.Length == 0 || cfg.BlockSize <= 0 || cfg.BlockSize > 64 || cfg.NumLayers <= 0 || cfg.NumLayers > 16
                || cfg.MarkovRank <= 0 || cfg.MaskTokenId < 0 || cfg.MaskTokenId >= shape.VocabSize || cfg.ExpertCount <= 0
                || cfg.ExpertsUsed > cfg.ExpertCount)
                throw new NotSupportedException($"The {cfg.FamilyLayout} drafter is missing dspark.* metadata (block {cfg.BlockSize}, stages " +
                    $"{cfg.NumLayers}, Markov rank {cfg.MarkovRank}, noise token {cfg.MaskTokenId}, experts {cfg.ExpertsUsed} of {cfg.ExpertCount}, " +
                    $"target layers {(targets == null ? "none" : string.Join(",", targets))}).");
            for (int i = 0; i < targets.Length; i++)
                if (targets[i] < 0 || targets[i] >= shape.NumLayers || (i > 0 && targets[i] <= targets[i - 1]))
                    throw new NotSupportedException($"The {cfg.FamilyLayout} drafter's target layers [{string.Join(",", targets)}] are not ascending layers of " +
                        $"the target's {shape.NumLayers}.");
            cfg.TargetLayerIds = (int[])targets.Clone();

            cfg.HiddenSize = shape.HiddenSize;
            cfg.NumHeads = shape.NumHeads;
            cfg.NumKVHeads = 1;
            cfg.HeadDim = shape.HeadDim;
            cfg.Eps = shape.Eps;
            cfg.SlidingWindow = shape.SlidingWindow;
            cfg.SwaPattern = Enumerable.Repeat(true, cfg.NumLayers).ToArray();
            cfg.IntermediateSize = draft.Tensors.TryGetValue(StageTensor(draft, 0, "ffn_gate_exps.weight"), out GgufTensorInfo gate) ? (int)gate.Shape[1] : 0;
            cfg.SampleFromAnchor = true;
            cfg.HasAttentionSinks = true;
            cfg.WindowBeforeAnchor = true;
            cfg.HasConfidenceHead = FamilyHeadTensor(draft, cfg.NumLayers, "conf") != null;
            cfg.ValidateSelfConsistent(allowCausalDFlash2: false);
            return cfg;
        }

        /// <summary>The stored name of stage <paramref name="stage"/>'s <paramref name="suffix"/> tensor in a family-block drafter
        /// file (<c>blk.{s}.</c> in a dflash export, <c>mtp.{s}.</c> or <c>dspark.{s}.</c> in the others), or the
        /// <c>mtp.</c> spelling when the file has none.</summary>
        public static string StageTensor(GgufFile draft, int stage, string suffix)
        {
            foreach (string p in new[] { "mtp.", "dspark.", "blk." })
                if (draft.Tensors.ContainsKey($"{p}{stage}.{suffix}")) return $"{p}{stage}.{suffix}";
            return $"mtp.{stage}.{suffix}";
        }

        /// <summary>
        /// The name a family-block drafter's tensor takes in the model (null: not the drafter's): stage s's tensors as layer
        /// <paramref name="numLayers"/> + s of the stack (<c>blk.{NumLayers + s}.</c>, the trunk's own names, so the family's
        /// block emission reads them), the heads under <see cref="WeightPrefix"/>: <c>fc</c> (main_proj), <c>enc.output_norm</c>
        /// (main_norm), <c>output_norm</c> (the drafter's norm), <c>markov_w1</c>/<c>markov_w2</c> and <c>conf_proj</c>. Every
        /// published spelling maps (the ds4 builder's <c>mtp.*</c>, the <c>dspark.*</c> exports, llama.cpp's dflash).
        /// </summary>
        public static string FamilyTensorName(string stored, int stages, int numLayers)
        {
            foreach (string p in new[] { "mtp.", "dspark.", "blk." })
            {
                if (!stored.StartsWith(p, StringComparison.Ordinal)) continue;
                string rest = stored[p.Length..];
                int dot = rest.IndexOf('.');
                if (dot <= 0 || !int.TryParse(rest.AsSpan(0, dot), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int s)
                    || s < 0 || s >= stages)
                    break;
                string suffix = rest[(dot + 1)..];
                string head = suffix switch
                {
                    "main_proj.weight" => "fc.weight",
                    "main_norm.weight" => "enc.output_norm.weight",
                    "norm.weight" => "output_norm.weight",
                    "markov_head.markov_w1.weight" => "markov_w1.weight",
                    "markov_head.markov_w2.weight" => "markov_w2.weight",
                    "confidence_head.proj.weight" => "conf_proj.weight",
                    _ => null,
                };
                return head != null ? WeightPrefix + head : $"blk.{numLayers + s}.{suffix}";
            }
            string bare = stored.StartsWith("dspark.", StringComparison.Ordinal) ? stored["dspark.".Length..] : stored;
            return bare switch
            {
                "main_proj.weight" or "fc.weight" => WeightPrefix + "fc.weight",
                "main_norm.weight" or "enc.output_norm.weight" => WeightPrefix + "enc.output_norm.weight",
                "norm.weight" or "output_norm.weight" => WeightPrefix + "output_norm.weight",
                "markov_w1.weight" or "markov_w2.weight" or "conf_proj.weight" => WeightPrefix + bare,
                "confidence_head.weight" => WeightPrefix + "conf_proj.weight",
                _ => null,
            };
        }

        /// <summary>The stored name of a family-block drafter's head tensor of <paramref name="kind"/> ("conf"), or null.</summary>
        private static string FamilyHeadTensor(GgufFile draft, int stages, string kind)
        {
            foreach (string name in draft.Tensors.Keys)
                if (FamilyTensorName(name, stages, 0) == WeightPrefix + (kind == "conf" ? "conf_proj.weight" : kind)) return name;
            return null;
        }

        /// <summary>The DSpine export layout this TensorSharp reads.</summary>
        public const int SupportedDSpineVersion = 1;

        /// <summary>True for a second-generation drafter (either extension
        /// present). Descriptive only - every code path keys on
        /// <see cref="HasConv"/> / <see cref="HasSelector"/> individually.</summary>
        public bool IsDFlash2 => HasConv || HasSelector;

        /// <summary>Width of one encoder input row = TargetLayerIds.Length * HiddenSize
        /// (33280 for the Muse-Glimmer drafter). This is what the model reports as
        /// ISpeculativeModel.SpecFeatureSize.</summary>
        public int FeatureSize => TargetLayerIds.Length * HiddenSize;

        /// <summary>Tokens a block actually proposes. Plain DFlash / DFlash2:
        /// the block is [anchor, MASK x (BlockSize-1)] and row 0 (the anchor's own
        /// prediction) is discarded. A DSpark (Markov-head) drafter with
        /// <see cref="SampleFromAnchor"/> drafts every row, so the whole block width is
        /// usable; with a bonus anchor its row 0 is not a draft either.</summary>
        public int MaxDraftTokens => DraftsFromAnchorRow ? BlockSize : BlockSize - 1;

        /// <summary>True when block row 0 is a draft (a DSpark Markov head that samples from the anchor): the block's
        /// rows are its drafts. Otherwise rows 1 .. b - 1 are.</summary>
        public bool DraftsFromAnchorRow => MarkovRank > 0 && SampleFromAnchor;

        /// <summary>Rows of the drafter's KV ring: the SWA span plus one whole
        /// block plus the anchor, rounded up to 32 so a wrapped write never aliases
        /// a row the same pass still reads (same sizing rule as the legacy direct-CUDA
        /// DeepSeek engine's DSpark ring).</summary>
        public int RingRows => Pad(SlidingWindow + BlockSize + 1, 32);

        private static int Pad(int value, int alignment)
            => ((value + alignment - 1) / alignment) * alignment;

        /// <summary>Reads every "dflash.*" key from an opened drafter GGUF.</summary>
        public static DFlashConfig FromGguf(GgufFile gguf) => FromGguf(gguf, allowCausalDFlash2: false);

        internal static DFlashConfig FromGguf(GgufFile gguf, bool allowCausalDFlash2)
        {
            ArgumentNullException.ThrowIfNull(gguf);

            string arch = gguf.GetString("general.architecture") ?? string.Empty;
            if (!string.Equals(arch, ArchName, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"Expected a '{ArchName}' GGUF for the Muse-Glimmer DFlash drafter but got '{arch}'.");
            }

            int keyLength = (int)gguf.GetUint32($"{ArchName}.attention.key_length");
            int valueLength = (int)gguf.GetUint32($"{ArchName}.attention.value_length", (uint)keyLength);
            if (keyLength != valueLength)
            {
                throw new NotSupportedException(
                    $"DFlash key_length {keyLength} != value_length {valueLength}; only square head dims are supported.");
            }

            var cfg = new DFlashConfig
            {
                NumLayers = (int)gguf.GetUint32($"{ArchName}.block_count"),
                HiddenSize = (int)gguf.GetUint32($"{ArchName}.embedding_length"),
                IntermediateSize = (int)gguf.GetUint32($"{ArchName}.feed_forward_length"),
                NumHeads = (int)gguf.GetUint32($"{ArchName}.attention.head_count"),
                NumKVHeads = (int)gguf.GetUint32($"{ArchName}.attention.head_count_kv"),
                HeadDim = keyLength,
                RopeBase = gguf.GetFloat32($"{ArchName}.rope.freq_base", 10000f),
                Eps = gguf.GetFloat32($"{ArchName}.attention.layer_norm_rms_epsilon", 1e-5f),
                BlockSize = (int)gguf.GetUint32($"{ArchName}.block_size"),
                TargetLayerIds = gguf.GetInt32Array($"{ArchName}.target_layers") ?? Array.Empty<int>(),
                // DSpark files (llama.cpp's export of the Nemotron-3.5 DSpark
                // module) omit these keys entirely: the drafter is SWA-1024 with
                // every layer sliding. SlidingWindow is resolved below once the
                // Markov head (the DSpark discriminator) is known.
                SlidingWindow = (int)gguf.GetUint32($"{ArchName}.attention.sliding_window", 0),
                SwaPattern = gguf.GetBoolArray($"{ArchName}.attention.sliding_window_pattern") ?? Array.Empty<bool>(),
                // A missing key yields uint.MaxValue, which casts to -1 and is
                // rejected by ValidateSelfConsistent below.
                MaskTokenId = (int)gguf.GetUint32("tokenizer.ggml.mask_token_id", uint.MaxValue),
                // DFlash2 extensions. Absent in a first-generation file, and a zero
                // there means the same thing as absent: the feature is off.
                ConvKernelSize = (int)gguf.GetUint32($"{ArchName}.conv_kernel_size", 0),
                ConvGroupSize = (int)gguf.GetUint32($"{ArchName}.conv_group_size", 0),
                SelectorRank = (int)gguf.GetUint32($"{ArchName}.selector_rank", 0),
                SelectorTopK = (int)gguf.GetUint32($"{ArchName}.selector_top_k", 0),
                LogitScale = gguf.GetFloat32($"{ArchName}.logit_scale", 1f),
                FinalLogitSoftcap = gguf.GetFloat32($"{ArchName}.final_logit_softcapping", 0f),
                CausalBlock = gguf.GetBool($"{ArchName}.attention.causal", false),
                DSpineVersion = (int)gguf.GetUint32($"{ArchName}.dspine.version", 0),
                DSpineCodeSize = (int)gguf.GetUint32($"{ArchName}.dspine.code_size", 0),
                DSpineRank = (int)gguf.GetUint32($"{ArchName}.dspine.rank", 0),
                DSpineEps = gguf.GetFloat32($"{ArchName}.dspine.eps", 0f),
                DSpineTopK = (int)gguf.GetUint32($"{ArchName}.dspine.head_topk", 0),
            };

            // DSpark Markov head. The GGUF carries no dflash.markov_rank key
            // (llama.cpp derives the rank from the markov_w1.weight shape) and its
            // TENSOR names are bare ("markov_w1.weight") - the "dflash." prefix is
            // applied when the loader merges them into the weight dictionaries, so
            // the probes below look at the raw file, not the merged names.
            if (gguf.Tensors.TryGetValue("markov_w1.weight", out var markovW1))
                cfg.MarkovRank = (int)markovW1.Shape[0];
            cfg.SampleFromAnchor = !gguf.Metadata.TryGetValue($"{ArchName}.sample_from_anchor", out object sampleAnchor) || sampleAnchor switch
            {
                bool b => b,
                string text => string.Equals(text.Trim(), "true", StringComparison.OrdinalIgnoreCase),
                _ => true,
            };
            cfg.HasAttentionSinks = gguf.Tensors.ContainsKey("blk.0.attn_sinks.weight") || gguf.Tensors.ContainsKey("blk.0.attn_sinks");

            // YaRN (llama.cpp's LLM_KV_ROPE_SCALING_*; the extrapolation mix defaults to 1 for a YaRN file, as
            // llama_context's yarn_ext_factor < 0 does).
            string scaling = gguf.GetString($"{ArchName}.rope.scaling.type");
            float factor = gguf.GetFloat32($"{ArchName}.rope.scaling.factor", 0f);
            if (string.Equals(scaling, "yarn", StringComparison.OrdinalIgnoreCase) && factor > 1f)
            {
                cfg.RopeFreqScale = 1f / factor;
                cfg.RopeOriginalContext = (int)gguf.GetUint32($"{ArchName}.rope.scaling.original_context_length", 0);
                cfg.YarnExtFactor = gguf.GetFloat32($"{ArchName}.rope.scaling.yarn_ext_factor", 1f);
                cfg.YarnAttnFactor = gguf.GetFloat32($"{ArchName}.rope.scaling.attn_factor", 1f);
                cfg.YarnBetaFast = gguf.GetFloat32($"{ArchName}.rope.scaling.yarn_beta_fast", 32f);
                cfg.YarnBetaSlow = gguf.GetFloat32($"{ArchName}.rope.scaling.yarn_beta_slow", 1f);
                if (cfg.RopeOriginalContext <= 0)
                    throw new InvalidOperationException($"{ArchName}.rope.scaling.type = yarn needs {ArchName}.rope.scaling.original_context_length.");
            }
            else if (scaling != null && !string.Equals(scaling, "none", StringComparison.OrdinalIgnoreCase)
                && !(string.Equals(scaling, "yarn", StringComparison.OrdinalIgnoreCase) && factor <= 1f))
            {
                throw new NotSupportedException($"{ArchName}.rope.scaling.type '{scaling}' is not supported for a drafter (none or yarn).");
            }
            if (cfg.MarkovRank == 0 && cfg.SlidingWindow == 0 && !cfg.IsDSpine)
            {
                // No window: every layer attends the whole history (the Nemotron-3.5 DFlash module), served through the
                // ring with the trunk's context (ServeFullAttention narrows it at attach).
                cfg.FullAttention = true;
                cfg.SlidingWindow = FullAttentionWindowCap;
            }
            if (cfg.MarkovRank > 0 && cfg.SlidingWindow == 0)
            {
                // DSpark convention: the Nemotron-3.5 module trains with a 1024-token
                // sliding window and the export omits the key. The mask is a no-op
                // until the context passes 1024 tokens, so a wrong default is
                // low-stakes, but matching the trained window is the faithful choice.
                cfg.SlidingWindow = 1024;
                Console.WriteLine("  DFlash: dflash.attention.sliding_window missing; defaulting to 1024 (DSpark convention).");
            }
            if (cfg.SwaPattern.Length == 0)
                cfg.SwaPattern = Enumerable.Repeat(true, cfg.NumLayers).ToArray();

            cfg.MixerInputTaps = cfg.CausalBlock && allowCausalDFlash2;
            cfg.ApplyDiagnosticOverrides();
            cfg.ValidateSelfConsistent(allowCausalDFlash2);
            return cfg;
        }

        /// <summary>
        /// TS_DFLASH_SELECTOR=0 / TS_DFLASH_CONV=0 turn off a DFlash2 extension and
        /// run the checkpoint as a first-generation DFlash drafter.
        ///
        /// DIAGNOSTIC ONLY. Neither is a supported way to run the model: the weights
        /// were trained WITH both, so switching one off changes what the drafter
        /// predicts. What they are for is attribution - how much of the acceptance
        /// rate comes from the selector, how much from the convolution, and what each
        /// costs per draft step - which is otherwise unanswerable without a second
        /// checkpoint.
        /// </summary>
        private void ApplyDiagnosticOverrides()
        {
            if (IsDisabled("TS_DFLASH_SELECTOR") && HasSelector)
            {
                Console.WriteLine("  DFlash: TS_DFLASH_SELECTOR=0 - drafting with per-position argmax instead of the candidate lattice (diagnostic).");
                SelectorRank = 0;
                SelectorTopK = 0;
            }
            if (IsDisabled("TS_DFLASH_CONV") && HasConv)
            {
                Console.WriteLine("  DFlash: TS_DFLASH_CONV=0 - drafting without the grouped dynamic convolution (diagnostic).");
                ConvKernelSize = 0;
                ConvGroupSize = 0;
            }
        }

        private static bool IsDisabled(string envVar)
            => string.Equals(Environment.GetEnvironmentVariable(envVar), "0", StringComparison.Ordinal);

        private void ValidateSelfConsistent(bool allowCausalDFlash2)
        {
            if (NumLayers <= 0)
                throw new InvalidOperationException($"{ArchName}.block_count is missing or zero.");
            if (HiddenSize <= 0)
                throw new InvalidOperationException($"{ArchName}.embedding_length is missing or zero.");
            if (IntermediateSize <= 0)
                throw new InvalidOperationException($"{ArchName}.feed_forward_length is missing or zero.");
            if (NumHeads <= 0 || NumKVHeads <= 0 || NumHeads % NumKVHeads != 0)
            {
                throw new InvalidOperationException(
                    $"DFlash head counts do not group: head_count={NumHeads}, head_count_kv={NumKVHeads}.");
            }
            if (HeadDim <= 0 || (HeadDim & 1) != 0)
                throw new InvalidOperationException($"DFlash head dim {HeadDim} must be positive and even (NeoX RoPE splits it in half).");
            if (BlockSize < 2)
                throw new InvalidOperationException($"{ArchName}.block_size {BlockSize} must be at least 2 (anchor + one draft).");
            if (TargetLayerIds.Length == 0)
                throw new InvalidOperationException($"{ArchName}.target_layers is missing or empty.");
            if (SlidingWindow <= 0)
                throw new InvalidOperationException($"{ArchName}.attention.sliding_window {SlidingWindow} must be positive.");
            if (MaskTokenId < 0)
                throw new InvalidOperationException("tokenizer.ggml.mask_token_id is missing from the DFlash GGUF; the block draft has no mask id to fill its slots with.");
            // Both DFlash2 extensions are all-or-nothing: half a convolution, or a
            // rank with no top-k, describes a file we cannot execute, and quietly
            // ignoring the half that IS present would draft from a different model
            // than the one that was trained.
            if ((ConvKernelSize > 0) != (ConvGroupSize > 0))
            {
                throw new InvalidOperationException(
                    "DFlash grouped convolution needs conv_kernel_size and conv_group_size together "
                    + $"(got {ConvKernelSize} / {ConvGroupSize}).");
            }
            if (HasConv)
            {
                if (HiddenSize % ConvGroupSize != 0)
                {
                    throw new InvalidOperationException(
                        $"{ArchName}.conv_group_size {ConvGroupSize} must divide embedding_length {HiddenSize}.");
                }
                if (ConvKernelSize > BlockSize)
                {
                    // Tap t is masked out for the first t positions of a block, so a
                    // kernel wider than the block silently reduces to a narrower one -
                    // a shape the trained weights were never meant to run in.
                    throw new NotSupportedException(
                        $"{ArchName}.conv_kernel_size {ConvKernelSize} exceeds block_size {BlockSize}.");
                }
            }
            if ((SelectorRank > 0) != (SelectorTopK > 0))
            {
                throw new InvalidOperationException(
                    "DFlash selector needs selector_rank and selector_top_k together "
                    + $"(got {SelectorRank} / {SelectorTopK}).");
            }
            if (!IsDSpine && CausalBlock && (HasConv || HasSelector) && !allowCausalDFlash2)
                throw new NotSupportedException(
                    $"A block-causal DFlash2 drafter ({ArchName}.attention.causal = true) requires a target that supports its capture format.");
            ValidateDSpine();
            if (SwaPattern.Length != NumLayers)
            {
                throw new InvalidOperationException(
                    $"{ArchName}.attention.sliding_window_pattern has {SwaPattern.Length} entries for {NumLayers} layers.");
            }
            for (int il = 0; il < NumLayers; il++)
            {
                if (!SwaPattern[il])
                {
                    // The drafter's history lives in a RingRows-row ring sized for
                    // the SWA span; a full-attention draft layer would have to read
                    // arbitrarily far back, which the ring cannot serve.
                    throw new NotSupportedException(
                        $"DFlash draft layer {il} is not a sliding-window layer; the drafter's KV ring only holds {RingRows} positions.");
                }
            }
        }

        /// <summary>
        /// A DSpine file is all-or-nothing, like the DFlash2 extensions: a bridge without the
        /// causal block, a causal block without a bridge, or a bridge next to a DFlash2/DSpark
        /// head describes a drafter no TensorSharp graph runs as trained, so each is refused
        /// rather than run as something else.
        /// </summary>
        private void ValidateDSpine()
        {
            if (!IsDSpine) return;
            if (DSpineVersion != SupportedDSpineVersion)
            {
                throw new NotSupportedException(
                    $"{ArchName}.dspine.version {DSpineVersion} is not supported (this TensorSharp reads version "
                    + $"{SupportedDSpineVersion}); reconvert with eng/dspine-to-gguf.py.");
            }
            if (!CausalBlock)
                throw new NotSupportedException($"A DSpine drafter must have {ArchName}.attention.causal = true.");
            if (HasConv || HasSelector || MarkovRank > 0 || HasAttentionSinks)
            {
                throw new NotSupportedException(
                    "A DSpine drafter carries no DFlash2 convolution or selector and no DSpark Markov head or attention sinks.");
            }
            if (DSpineCodeSize <= 0 || DSpineRank <= 0 || !(DSpineEps > 0f))
            {
                throw new InvalidOperationException(
                    $"DSpine bridge geometry is invalid (code_size {DSpineCodeSize}, rank {DSpineRank}, eps {DSpineEps}).");
            }
            int k = DSpineTopK;
            if (k < 2 || k > 64 || (k & (k - 1)) != 0)
                throw new InvalidOperationException($"{ArchName}.dspine.head_topk {k} must be a power of two in [2, 64].");
        }

        public override string ToString()
            => FamilyBlocks
                ? $"dspark/{FamilyLayout}(stages={NumLayers} of the target's blocks, hidden={HiddenSize}, heads={NumHeads}x{HeadDim}, experts " +
                  $"{ExpertsUsed} of {ExpertCount}, block={BlockSize}, drafts={MaxDraftTokens}, window={SlidingWindow} before the anchor, " +
                  $"ring={RingRows}, targets=[{string.Join(",", TargetLayerIds)}], feature={FeatureSize}, noise={MaskTokenId}, markov=r{MarkovRank}" +
                  $"{(HasConfidenceHead ? ", confidence head" : "")})"
                : $"{(IsDSpine ? "dspine" : MarkovRank > 0 ? "dspark" : IsDFlash2 ? "dflash2" : "dflash")}(layers={NumLayers}, hidden={HiddenSize}, " +
               $"ffn={IntermediateSize}, heads={NumHeads}/{NumKVHeads}x{HeadDim}, " +
               $"block={BlockSize}, drafts={MaxDraftTokens}, {(FullAttention ? "full attention (window " + SlidingWindow + ")" : "swa=" + SlidingWindow)}, ring={RingRows}, " +
               $"targets=[{string.Join(",", TargetLayerIds)}], feature={FeatureSize}, mask={MaskTokenId}" +
               (MarkovRank > 0 ? $", markov=r{MarkovRank}{(SampleFromAnchor ? "" : ", bonus-anchor")}" : string.Empty) +
               (HasAttentionSinks ? ", attn-sinks" : string.Empty) +
               (CausalBlock && !IsDSpine ? ", causal block" : string.Empty) +
               (HasYarn ? $", yarn x{1f / RopeFreqScale:G4}/{RopeOriginalContext}" : string.Empty) +
               (HasConv ? $", conv={ConvKernelSize}x{ConvGroupSize}({ConvNumGroups}g)" : string.Empty) +
               (HasSelector ? $", selector=r{SelectorRank}/k{SelectorTopK}" : string.Empty) +
               (IsDSpine ? $", causal block, bridge=c{DSpineCodeSize}/r{DSpineRank}, refine k{DSpineTopK}" : string.Empty) +
               (LogitScale != 1f ? $", logit_scale={LogitScale:G6}" : string.Empty) +
               (FinalLogitSoftcap > 0f ? $", softcap={FinalLogitSoftcap:G6}" : string.Empty) + ")";
    }
}
