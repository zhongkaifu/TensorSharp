// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models.Architecture;

namespace TensorSharp.Models
{
    /// <summary>Qwen3 dense text models, and Sophon-Realtime (a Qwen3 thinker with its own ear and talker) architecture plug-in.</summary>
    internal static class Qwen3Architecture
    {
        public static ModelArchitectureDescriptor Descriptor { get; } = new()
        {
            Id = Qwen3Model.ArchitectureId,
            DisplayName = "Qwen3 (dense), Sophon-Realtime",
            Aliases = [Qwen3Model.ArchitectureId],
            Factory = c => new Qwen3Model(c.GgufPath, c.Backend, c.TpDegree, c.TpGroup, c.LayerSplitDegree),
            // Sophon-Realtime's companion (its ear, with the talker, codec and voices beside it): SophonCompanion.
            ProjectorFileHints = Sophon.SophonCompanion.ProjectorFileHints,
            Serving = ServingContract.SharedRuntime(hasRoutedExperts: false),
        };
    }
}
