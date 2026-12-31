// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
namespace TensorSharp.GGML
{
    /// <summary>
    /// TensorSharp's kernels for the steps of a graph on ggml_metal: rows times quantized weights on the neural accelerators of
    /// an M5-class GPU (tsg_metal_step.h), exact products for a decode or verify step's up to 16 rows, products of halves for a
    /// prompt's, and on every Apple GPU a gated delta-net layer's whole mixer in a decode or verify step, one pass over its
    /// recurrent state (tsg_metal_gdn_step.h), and the small stages of a DFlash2 drafter's block (tsg_metal_draft.h). Attention without
    /// a mask, a picture tower's, has its kernels too (tsg_metal_full_attn.h), and so has a prompt's over the caches
    /// (tsg_metal_prompt_attn.h) with the index that chooses its cells (tsg_metal_prompt_picks.h). The graph builder uses them by
    /// itself; this is for tests and measurements.
    /// </summary>
    public static class GgmlMetalStepKernels
    {
        /// <summary>Products with dense matrices: Q8_0 ones for up to 16 rows, and Q8_0, F32, F16 and BF16 ones past them.</summary>
        public const int Dense = 1;

        /// <summary>Whole expert layers of a step of up to 16 rows: the router, its picks, the routed experts of K-quants and a
        /// dense shared expert.</summary>
        public const int Experts = 2;

        /// <summary>Hyper-connection reads and writes, whose weights may be of the types <see cref="Dense"/> takes, and the n-gram
        /// layer that adds to a prompt's streams.</summary>
        public const int HyperConnections = 4;

        /// <summary>Gated delta-net layers: a step's whole mixer and a verify window's commit, and a prompt's rows in blocks. An
        /// executor created without them has its verify windows keep a state after every row.</summary>
        public const int DeltaNets = 8;

        /// <summary>A DFlash2 drafter's convolutions and its walk through the candidates.</summary>
        public const int Draft = 16;

        /// <summary>The attention of a step's few rows over dense caches, every sequence's at once, and the keys of an index of
        /// blocks.</summary>
        public const int Attention = 32;

        /// <summary>Attention of many rows over every key, without a mask, whose keys and values are halves: the towers of pictures
        /// and sound.</summary>
        public const int FullAttention = 64;

        /// <summary>The attention of a prompt's rows over caches of halves: a causal one, or one over the cells chosen for each
        /// row.</summary>
        public const int PromptAttention = 128;

        /// <summary>The cells that <see cref="PromptAttention"/> reads for each row, where an index scores their pools: the scores and
        /// the best of them.</summary>
        public const int PromptPicks = 256;

        /// <summary>A prompt's products with dense Q4_K, Q5_K and IQ4_XS matrices over rows rounded to INT8, in the programs that
        /// ask for it (<see cref="TensorSharp.Graph.GraphProgram.PromptInt8Activations"/>).</summary>
        public const int PromptInt8 = 512;

        /// <summary>All of them.</summary>
        public const int All = 1023;

        /// <summary>The parts of a step the kernels take, a mask of the constants above; 0 none, -1 the default (all of them,
        /// or what TS_METAL_STEP_KERNELS says). A graph compiled before a change keeps the nodes it was built with.</summary>
        public static int Parts
        {
            get => GgmlNative.TSGgml_GetMetalStepKernels();
            set => GgmlNative.TSGgml_SetMetalStepKernels(value);
        }

        /// <summary>Whether the first three run on the initialized backend's GPU, whatever <see cref="Parts"/> says.</summary>
        public static bool Available => GgmlNative.TSGgml_MetalStepKernelsRun() != 0;

        /// <summary>Whether the kernels of <see cref="DeltaNets"/> run on the initialized backend's GPU, whatever
        /// <see cref="Parts"/> says.</summary>
        public static bool DeltaNetsAvailable => GgmlNative.TSGgml_MetalDeltaNetStepRuns(1) != 0;

        /// <summary>Whether the kernels of <see cref="Attention"/> run on the initialized backend's GPU, whatever
        /// <see cref="Parts"/> says.</summary>
        public static bool AttentionAvailable => GgmlNative.TSGgml_MetalStepAttentionRuns(1) != 0;

        /// <summary>Whether the kernels of <see cref="FullAttention"/> run on the initialized backend's GPU, whatever
        /// <see cref="Parts"/> says.</summary>
        public static bool FullAttentionAvailable => GgmlNative.TSGgml_MetalFullAttentionRuns(1) != 0;

        /// <summary>Whether the kernels of <see cref="PromptAttention"/> run on the initialized backend's GPU, whatever
        /// <see cref="Parts"/> says.</summary>
        public static bool PromptAttentionAvailable => GgmlNative.TSGgml_MetalPromptAttentionRuns(1) != 0;

        /// <summary>The nodes those encoded since the process started: all of them, or those over chosen cells alone.</summary>
        public static long PromptAttentionNodes(bool chosenCells = false) => GgmlNative.TSGgml_MetalPromptAttentionNodes(chosenCells ? 1 : 0);

        /// <summary>The nodes that the kernels of <see cref="PromptPicks"/> encoded since the process started.</summary>
        public static long PromptPicksNodes => GgmlNative.TSGgml_MetalPromptAttentionNodes(2);

        /// <summary>Whether a prompt's delta-net layers can run in blocks of rows on the initialized backend's GPU, with
        /// <see cref="DeltaNets"/> among the parts; elsewhere they run row by row.</summary>
        public static bool PromptBlocksAvailable => GgmlNative.TSGgml_MetalDeltaNetBlocksRun() != 0;

        /// <summary>The nodes they encoded since the process started.</summary>
        public static long Nodes => GgmlNative.TSGgml_MetalStepNodes(0);

        /// <summary>The prompts' n-gram layers among them.</summary>
        public static long NgramLayerNodes => GgmlNative.TSGgml_MetalStepNodes(1);

        /// <summary>The products of a few rows and a Q4_K, Q5_K or Q6_K matrix among them.</summary>
        public static long KQuantProducts => GgmlNative.TSGgml_MetalStepNodes(2);

        /// <summary>The products of <see cref="PromptInt8"/> among them.</summary>
        public static long Int8Products => GgmlNative.TSGgml_MetalStepNodes(3);

        /// <summary>The matrices that chunks of many rows unpacked for those products, once for all of a chunk's, since the process started.</summary>
        public static long Int8Matrices => GgmlNative.TSGgml_MetalStepNodes(9);

        /// <summary>The products of more than 64 rows with INT4 weights of groups of 256 (<see cref="TensorSharp.Graph.GraphProgram.TokenInt8Activations"/>)
        /// that ran as tiles of both operands in the accelerators' registers since the process started.</summary>
        public static long GroupedInt4Tiles => GgmlNative.TSGgml_MetalStepNodes(10);

        /// <summary>The layers of routed experts that <see cref="PromptInt8"/> computed since the process started (among
        /// <see cref="GgmlMetalPromptExperts.Layers"/>, not among <see cref="Nodes"/>).</summary>
        public static long Int8ExpertLayers => GgmlNative.TSGgml_MetalStepNodes(4);

        /// <summary>The routers of a few rows among <see cref="Nodes"/>: product, picks and weights in one (GraphFusion.MoeSelect).</summary>
        public static long Routers => GgmlNative.TSGgml_MetalStepNodes(5);

        /// <summary>What the encoder that TensorSharp's kernels share did since the process started: the kernels, the phases they ran in (those of one
        /// side by side), and how many of them bound memory they had not named, which run by themselves (none should).</summary>
        public static (long Kernels, long Phases, long Undeclared) Encoder
            => (GgmlNative.TSGgml_MetalStepNodes(6), GgmlNative.TSGgml_MetalStepNodes(7), GgmlNative.TSGgml_MetalStepNodes(8));
    }
}
