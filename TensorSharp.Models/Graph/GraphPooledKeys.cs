// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Graph;

namespace TensorSharp.Models.Graph
{
    /// <summary>
    /// A pooled sparse-attention indexer's pool keys as graph ops every executor runs. A pool is <c>ratio</c> consecutive cells
    /// (its members); its key summarizes its members' indexer keys, and the selection scores pools by it (the shared runtime's
    /// pooled selection, <c>StandardDecoderModel.PooledSelection.cs</c>, which keeps a pool's key in its last member's cache
    /// row once the pool completes). Qwen 3.8's QSA pools by the mean (its family code); GLM-5.3 Flash by a per-channel softmax
    /// over its members' compressor gates (<see cref="SoftmaxGated"/>).
    /// </summary>
    public static class GraphPooledKeys
    {
        /// <summary>
        /// GLM-5.3 Flash's pool keys (the legacy's build_indexer_g5n, docs/design/glm53flash-unified.md G3): over each pool's
        /// members, per channel c, <c>key[c] = Σ_m key_m[c] · softmax_m(gate_m[c] + ape[c, m])</c>, m the member's slot in its
        /// pool (its position mod ratio). <paramref name="members"/> is [2 · <paramref name="dim"/>, ratio · pools] F32, a member a
        /// row [key | gate] and a pool's members consecutive in slot order; <paramref name="ape"/> is the per-slot position
        /// embedding [dim, ratio] (<c>indexer_compressor_ape</c>, F32). Returns [dim, pools] F32. The ops are the legacy's in its
        /// order (the members' keys and gates moved slot-major, the embedding added, one softmax over the slots, the weighted
        /// keys summed), so an executor computes what the legacy's graph did on it.
        /// </summary>
        public static int SoftmaxGated(GraphEmitter e, int members, long dim, long ratio, long pools, int ape)
        {
            if (dim <= 0 || ratio <= 0 || pools <= 0)
                throw new ArgumentOutOfRangeException(nameof(pools), $"pooled keys of {pools} pools of {ratio} members, {dim} wide");
            const long f = sizeof(float);
            long row = 2 * dim * f;
            int keys = e.View3(members, dim, ratio, pools, row, row * ratio, 0);                           // [dim, ratio, pools]
            int gates = e.View3(members, dim, ratio, pools, row, row * ratio, dim * f);
            int keysBySlot = e.Cont(e.Permute(keys, 1, 0, 2, 3));                                          // [ratio, dim, pools]
            int gatesBySlot = e.Cont(e.Permute(gates, 1, 0, 2, 3));
            int slotEmbedding = e.Cont(e.Transpose(ape));                                                  // [ratio, dim]
            gatesBySlot = e.Op(GraphOp.Add, gatesBySlot, e.Reshape(slotEmbedding, ratio, dim, 1));
            int probs = e.Op(GraphOp.SoftMaxExt, gatesBySlot);
            int pooled = e.Op(GraphOp.SumRows, e.Op(GraphOp.Mul, keysBySlot, probs));                      // [1, dim, pools]
            return e.Reshape(e.Cont(pooled), dim, pools);
        }
    }
}
