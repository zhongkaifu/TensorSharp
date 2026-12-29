// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Models
{
    /// <summary>
    /// Qwen3's dense decoder (GGUF <c>qwen3</c>) on the shared runtime, which serves its single-sequence and batched forwards,
    /// tensor parallelism, layer split and their hybrid. Matches llama.cpp's qwen3 graph and Hugging Face's <c>Qwen3Model</c>
    /// (the layer: <see cref="Qwen3DecoderModel"/>), with a tied or separate output head.
    /// <para>
    /// Sophon-Realtime's thinker is this decoder with speech at both ends, loaded from its companion files
    /// (<see cref="Sophon.SophonCompanion"/>): its ear turns a clip into input rows (Qwen3Model.Audio.cs), and its talker, a
    /// second decoder of the same layer, speaks the reply's text as it is written (Qwen3Model.Speech.cs).
    /// </para>
    /// </summary>
    public partial class Qwen3Model : Qwen3DecoderModel
    {
        public const string ArchitectureId = "qwen3";

        public Qwen3Model(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1)
            : base(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree)
        {
            string arch = _gguf.GetString("general.architecture") ?? ArchitectureId;
            Config = new ModelConfig { Architecture = arch };
            ParseBaseConfig();
            ParseTokenizer();
            InitializeQwen3(arch);
            Console.WriteLine($"Model: {arch}, Layers={Config.NumLayers}, Hidden={Config.HiddenSize}, " +
                $"Heads={Config.NumHeads}, KVHeads={Config.NumKVHeads}, HeadDim={HeadWidth}, Vocab={Config.VocabSize}");
            Console.WriteLine($"  RoPE dims={HeadWidth} base={Config.RopeBase} scale={Config.RopeScale}" +
                $"{(GraphRotary.ExtFactor != 0f ? $" by YaRN from {GraphRotary.OriginalContext} positions" : "")} (NeoX, after QK-norm)");
        }

        // Text LoRA: every projection of a decoder layer and the output head, as in Hunyuan dense.
        private static readonly HashSet<string> s_textLoraProjections = new(StringComparer.Ordinal)
            { "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output", "ffn_gate", "ffn_up", "ffn_gate_up", "ffn_down" };

        protected override bool SupportsTextLora => true;

        protected override string TextLoraWeightRefusal(string weightName)
            => weightName == "output.weight" || IsDecoderLayerProjection(weightName, s_textLoraProjections)
                ? null
                : "is not one of the projections qwen3 applies a LoRA delta to";

        protected override string FingerprintExtras => $"|qwen3|{RotaryIdentity}";

        public override void Dispose()
        {
            DisposeSpeech();
            DisposeEar();
            base.Dispose();
        }
    }
}
