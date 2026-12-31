// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

internal static class NarrowWindows
{
    /// <summary>The model with attention windows on ggml_metal whose end a short run crosses, where a kept step is traced again: 64 cells
    /// instead of GraphCapabilities.DecodeWindowRows, which ggml-cuda's attention needs.</summary>
    internal static T WithNarrowWindows<T>(this T model, BackendType backend) where T : StandardDecoderModel
    {
        if (backend == BackendType.GgmlMetal) model.DecodeWindowRowsForTests = 64;
        return model;
    }
}
