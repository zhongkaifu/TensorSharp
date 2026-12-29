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
    /// <summary>
    /// Qwen3's dense layer on the shared runtime, for every decoder built from it (<see cref="Qwen3Model"/>, Sophon-Realtime's
    /// talker): RMSNorm -> separate Q/K/V projections (the runtime fuses them) -> per-head Q/K RMSNorm -> full-width NeoX
    /// rotary -> GQA attention -> SwiGLU.
    /// </summary>
    public abstract class Qwen3DecoderModel : StandardDecoderModel
    {
        private RotarySpec _rotary;

        private protected Qwen3DecoderModel(string ggufPath, BackendType backend, int tpDegree, ITensorParallelGroup tpGroup,
            int layerSplitDegree)
            : base(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree)
        {
        }

        private protected Qwen3DecoderModel(string path, BackendType backend, TensorSharp.Runtime.GgufFile mappedCheckpoint)
            : base(path, backend, 1, null, 1, mappedCheckpoint)
        {
        }

        /// <summary>Width of one attention head (Qwen3 names it in the metadata; it is not hidden / heads in every size).</summary>
        protected int HeadWidth { get; private set; }

        /// <summary>The rotary's term in the caches' identity: its width, and YaRN's parameters where the file names it.</summary>
        private protected string RotaryIdentity { get; private set; }

        /// <summary>Reads the layer's geometry from <see cref="ModelBase.Config"/> (parsed by the caller), then loads the weights
        /// and makes the caches.</summary>
        private protected void InitializeQwen3(string arch)
        {
            int key = Config.KeyLength > 0 ? Config.KeyLength : Config.HeadDim;
            int value = Config.ValueLength > 0 ? Config.ValueLength : key;
            if (key != value)
            {
                Dispose();
                throw new NotSupportedException($"{arch} expects equal key/value head dims, got key={key} value={value}.");
            }
            HeadWidth = key;
            string yarn;
            try { _rotary = RotaryOfMetadata(key, neoX: true, out yarn); }
            catch (NotSupportedException)
            {
                Dispose();
                throw;
            }
            if (yarn.Length > 0) yarn = "|" + yarn;
            RotaryIdentity = $"rope={key}{yarn}";
            InitializeDecoder(key, key, string.Create(CultureInfo.InvariantCulture,
                $"{arch}|{Config.NumHeads}|{Config.NumKVHeads}|{key}|{Config.Eps:R}|{Config.RopeBase:R}|{Config.RopeScale:R}{yarn}"));
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (OwnsLayer(l) && (!_weights.ContainsKey($"blk.{l}.attn_q_norm.weight") || !_weights.ContainsKey($"blk.{l}.attn_k_norm.weight")))
                {
                    Dispose();
                    throw new InvalidOperationException($"{arch} layer {l} is missing attn_q_norm / attn_k_norm weights.");
                }
            }
        }

        protected override IEnumerable<string> ReplicatedLayerWeights(int layer)
            => new[] { $"blk.{layer}.attn_q_norm.weight", $"blk.{layer}.attn_k_norm.weight" };

        protected override RotarySpec GraphRotary => _rotary;

        protected override void EmitQueryKey(GraphStep step, int layer, ref int q, ref int k)
        {
            q = step.Rope(step.RmsNorm(q, LayerName(layer, "attn_q_norm.weight")), _rotary);
            k = step.Rope(step.RmsNorm(k, LayerName(layer, "attn_k_norm.weight")), _rotary);
        }

        /// <summary>Per-head Q/K RMSNorm, then the NeoX rotary (Qwen's order; Hunyuan's is the reverse).</summary>
        protected override void RotateQueryKey(RankScope rank, int layer, ref Tensor q, ref Tensor k, TokenPositions positions)
        {
            string p = $"blk.{layer}.";
            bool hostDecode = positions.Count == 1 && positions.IsContiguous && HostDecodeOps;
            HeadNorm(q, Replica(_weights[p + "attn_q_norm.weight"], rank.Stage, rank.Rank), rank.LocalHeads, positions.Count, hostDecode);
            HeadNorm(k, Replica(_weights[p + "attn_k_norm.weight"], rank.Stage, rank.Rank), rank.LocalKvHeads, positions.Count, hostDecode);
            Rotate(q, rank.LocalHeads, KeyDim, positions, _rotary);
            Rotate(k, rank.LocalKvHeads, KeyDim, positions, _rotary);
        }

        private void HeadNorm(Tensor data, Tensor alpha, int heads, int tokens, bool onHost)
        {
            if (onHost)
            {
                RMSNormInPlaceCpu(data, alpha, heads, KeyDim, Config.Eps);
                HostWritten(data);
                return;
            }
            using Tensor rows = data.View(tokens * heads, KeyDim);
            Ops.RMSNorm(rows, rows, alpha, null, Config.Eps);
        }
    }
}
