// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

namespace TensorSharp.Graph
{
    /// <summary>
    /// How a routed-expert layer's router turns its logits into the scores it ranks experts by and weighs the picked ones
    /// with (<see cref="GraphFusion.RoutedExperts"/>' and <see cref="GraphFusion.MoeSelect"/>' Ip[2]).
    /// </summary>
    public enum GraphMoeGating
    {
        /// <summary>softmax over the experts (Mixtral, Qwen MoE): the regions' default.</summary>
        Softmax = 0,
        /// <summary>sigmoid of each logit (DeepSeek V3, GLM).</summary>
        Sigmoid = 1,
        /// <summary>sqrt(softplus(logit)) (DeepSeek V4 / V4.1), in F32.</summary>
        SqrtSoftplus = 2,
    }

    /// <summary>
    /// The parameters of the routing regions (<see cref="GraphFusion.RoutedExperts"/>, <see cref="GraphFusion.MoeSelect"/>) past
    /// their first two (K, renormalize). A region of the default router (softmax, no selection bias, routed by the top K, the
    /// weights as they are, plain SwiGLU) carries the two only; any other router carries all five Ip and both Fp, and an
    /// executor that does not run that router declines the region (its ops run).
    /// </summary>
    public static class GraphMoeRoutingParams
    {
        /// <summary>Ip[2]: the <see cref="GraphMoeGating"/>.</summary>
        public const int Gating = 2;

        /// <summary>Ip[3]: 1 when the region's input after the experts (RoutedExperts) or after the logits (MoeSelect) is a
        /// selection bias [E] (or one per row, [E, rows]: DeepSeek V4.1's image rows), added to the scores to rank them only (the
        /// weights are the unbiased scores); 2 when it is added to the logits, by which the experts then rank.</summary>
        public const int SelectionBias = 3;

        /// <summary>Ip[4]: 1 when the routes are given (hash-routed layers: I32 [K, rows], the region's last input) instead of
        /// the top K of the scores.</summary>
        public const int GivenRoutes = 4;

        /// <summary>Ip[5], MoeSelect only, where the region says it: 1 when the experts that read the routes run on the device, so the
        /// routes and weights may be memory of the executor's own kernels; 0 where the host reads them.</summary>
        public const int DeviceRoutes = 5;

        /// <summary>Fp[0]: the multiplier of the picked weights after any renormalization (1: none).</summary>
        public const int WeightScale = 0;

        /// <summary>Fp[1]: the SwiGLU clamp of the routed experts (RoutedExperts only): gate = min(gate, limit),
        /// up = clamp(up, -limit, limit) before silu(gate) * up; 0 for none.</summary>
        public const int SwigluLimit = 1;

        /// <summary>Whether a region's parameters are the default router's (<paramref name="ip"/> of two, no Fp).</summary>
        public static bool IsDefault(System.ReadOnlySpan<long> ip, System.ReadOnlySpan<float> fp) => ip.Length <= 2 && fp.Length == 0;
    }
}
