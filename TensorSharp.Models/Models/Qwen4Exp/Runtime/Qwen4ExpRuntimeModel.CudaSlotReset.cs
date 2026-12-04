// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp.GGML;

namespace TensorSharp.Models;

public sealed partial class Qwen4ExpRuntimeModel
{
    private static readonly bool UseCudaFastSlotReset =
        Environment.GetEnvironmentVariable("TS_Q4E_CUDA_FAST_SLOT_RESET") == "1";
    private static readonly bool UseCudaLazyRecurrentState =
        Environment.GetEnvironmentVariable("TS_Q4E_CUDA_LAZY_REC_STATE") == "1";

    protected override unsafe bool TryResetRecurrentStatesInPlace(RecurrentState[][] states)
    {
        if (!UseCudaFastSlotReset || _backend != BackendType.GgmlCuda || !Mesh.IsSingleDevice || LayerSplitGroup != null
            || GraphExecutor is not { Capabilities: { BindsHostPointers: true, SeparateDeviceCopies: true } })
            return false;

        var keys = new IntPtr[states.Length * 4];
        var lengths = new long[keys.Length];
        int count = 0;
        void Add(Tensor tensor)
        {
            keys[count] = TensorComputePrimitives.GetStoragePointer(tensor);
            lengths[count++] = tensor.ElementCount() * sizeof(float);
        }

        foreach (RecurrentState[] layer in states)
        {
            if (layer == null) continue;
            if (layer is not [DeviceGdnState state]) return false;
            Add(state.Conv);
            // The state aliases the backing on the host but can have its own device copy.
            Add(state.Backing);
            Add(state.Ssm);
            if (state is PleGdnState ple) Add(ple.PleConv);
        }
        if (count == 0 || !GgmlBasicOps.TryZeroCachedCudaCopies(keys.AsSpan(0, count), lengths.AsSpan(0, count)))
            return false;

        foreach (RecurrentState[] layer in states)
        {
            if (layer == null) continue;
            var state = (DeviceGdnState)layer[0];
            ClearHost(state.Conv);
            ClearHost(state.Backing);
            if (state is PleGdnState ple)
            {
                ClearHost(ple.PleConv);
                ple.ResetTokenHistory();
            }
        }
        return true;

        static void ClearHost(Tensor tensor)
            => new Span<float>((float*)TensorComputePrimitives.GetStoragePointer(tensor), checked((int)tensor.ElementCount())).Clear();
    }
}
