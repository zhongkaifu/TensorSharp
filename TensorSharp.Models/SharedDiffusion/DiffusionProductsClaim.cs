// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models.SharedDiffusion
{
    /// <summary>
    /// A diffusion load's claim on the process's wide-products choice (D04: process scope, <see cref="DiffusionProductsConfig"/>).
    /// The native ggml_cuda and ggml_metal products read <c>TS_DIFFUSION_PRODUCTS</c> once, at their first wide product, and keep
    /// it for the process; a load on either (Qwen-Image-2.1, MiniMax-H3, MiniMax-H3-Image) claims the value they will run once it has
    /// succeeded, before any of its products runs (a refused load claims nothing). When the process already took another value (a host's <c>--diffusion-products</c>, an earlier
    /// load under another variable value), the load still runs - the first value stays in force, as it always did - and the
    /// conflict is reported with who took the first value, instead of passing it off as this load's choice.
    /// </summary>
    internal static class DiffusionProductsClaim
    {
        /// <summary>Claims the products for a load of <paramref name="family"/> on <paramref name="backend"/> (only ggml_cuda's
        /// and ggml_metal's products read the choice). False, with the conflict printed, when the process took another value first.</summary>
        internal static bool ForLoad(BackendType backend, string family)
        {
            if (backend != BackendType.GgmlCuda && backend != BackendType.GgmlMetal) return true;
            DiffusionProductsPath products = DiffusionProductsConfig.NativeChoice(
                Environment.GetEnvironmentVariable(DiffusionProductsConfig.EnvironmentVariable));
            if (DiffusionProductsConfig.TryClaim(products, $"a {family} load", out ProcessSettingConflictException conflict))
                return true;
            Console.Error.WriteLine($"[{family}] WARNING: {conflict.Message} This load's products run as {conflict.Setting}={conflict.HeldValue}.");
            return false;
        }
    }
}
