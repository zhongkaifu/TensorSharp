// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Models;

public sealed partial class Qwen4ExpRuntimeModel
{
    private static readonly bool s_legacyFastSlotReset =
        Environment.GetEnvironmentVariable("TS_Q4E_CUDA_FAST_SLOT_RESET") == "1";
    private static readonly bool s_legacyLazyRecurrentState =
        Environment.GetEnvironmentVariable("TS_Q4E_CUDA_LAZY_REC_STATE") == "1";

    protected override bool EnableCachedStateReset => s_legacyFastSlotReset;
    protected override bool EnableLazyHostStateZero => s_legacyLazyRecurrentState;
}
