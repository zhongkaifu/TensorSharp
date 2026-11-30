// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Backend-selection seam for Wan's text encoder: a GGML whole-graph implementation (WanTextEncoder) and a direct Cuda/Cpu one
// (WanDirectT5). The VAE's seam is the WanVaeBase class (it carries shared pixel-pipeline logic, not just a contract); the DiT
// runs on the diffusion runtime (WanDenoiser).
using System;

namespace TensorSharp.Models.WanVideo
{
    internal interface IWanTextEncoder : IDisposable
    {
        /// <summary>Encode a prompt to the Wan conditioning: [512, 4096] hidden
        /// states, zero at padded positions.</summary>
        float[] Encode(string text);
    }
}
