// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Text.Json;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Architecture
{
    /// <summary>A registered family maps a Safetensors directory into the shared decoder's metadata and weights.</summary>
    public sealed record SafetensorsSnapshotAdapter(
        Func<JsonElement, bool> RecognizesConfig,
        Action<string, string> ValidateFiles,
        Func<string, string, GgufFile> OpenLayout,
        Func<ModelCreateContext, GgufFile, ModelBase> CreateModel,
        Action<BackendType> ValidateBackend = null);

    internal sealed record SafetensorsSnapshot(
        ModelArchitectureDescriptor Architecture, string Directory, string Source)
    {
        internal SafetensorsSnapshotAdapter Adapter => Architecture.SafetensorsSnapshot;
    }
}
