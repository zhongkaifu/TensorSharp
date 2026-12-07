// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Models;

public sealed partial class Qwen4ExpRuntimeModel
{
    protected override bool DeviceDraftChainEnabled { get; } =
        Environment.GetEnvironmentVariable("TS_Q4E_CUDA_MTP_DEVICE_CHAIN") == "1";

    protected override bool UseCudaPackedRecurrentDecode =>
        Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PACKED_GDN_DECODE") == "1";

    protected override string? CudaQ8RecurrentProjectionLabel =>
        _gguf.Metadata.ContainsKey(Qwen4HuggingFaceCheckpoint.PleScaleKey)
        && Environment.GetEnvironmentVariable("TS_Q4E_CUDA_Q8_RECURRENT") == "1" ? "Qwen4" : null;
}
