// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>The hyper-connection mixing operations: the IR's HcComb, HcPre and HcPost (ggml.h's <c>ggml_dsv4_hc_comb</c>,
    /// <c>_pre</c> and <c>_post</c>, which the GGML executor lowers to and the tensor executors run as their own kernels).</summary>
    internal partial class DeepSeek4RuntimeModel
    {
        /// <summary>The Sinkhorn-normalized stream mix [hc(dst), hc(src), rows] from the block's mixes [(2 + hc) hc, rows], its
        /// three scales <paramref name="scale"/> and its base [(2 + hc) hc]: a softmax over dst plus eps, a normalization over
        /// src, then (iterations - 1) times over dst and over src (each sum plus eps).</summary>
        private int HcComb(GraphStep step, int mixes, int scale, int baseW) => step.EmitHcComb(mixes, scale, baseW, _sinkhornIters, _hcEps);

        /// <summary>The streams x [n, hc, rows] summed with the weights [hc, rows]: [n, rows].</summary>
        private protected static int HcPre(GraphStep step, int x, int weights) => step.EmitHcPre(x, weights);

        /// <summary>x [n, rows] post[dst] + sum over src of residual [n, src, rows] comb[dst, src]: [n, hc, rows].</summary>
        private protected static int HcPost(GraphStep step, int x, int residual, int post, int comb) => step.EmitHcPost(x, residual, post, comb);
    }
}
