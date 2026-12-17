// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.GGML;

namespace TensorSharp.Models
{
    /// <summary>
    /// The glm-dsa whole-model executor: the native ggml executor (<c>--backend ggml_cuda</c>,
    /// <c>ggml_vulkan</c>, ...), which keeps every weight and cache itself; the model's slot,
    /// prefix-cache and batched-decode logic runs over this contract. Forward, reset, rewind and
    /// the head act on the ACTIVE slot.
    /// </summary>
    internal interface IGlmExecutor : IDisposable
    {
        /// <summary>"native", for the KV-state fingerprint and diagnostics.</summary>
        string Kind { get; }
        int VocabSize { get; }
        int ContextSize { get; }
        /// <summary>Head of the active slot.</summary>
        int NPast { get; }
        /// <summary>The NextN/MTP draft block loaded and usable.</summary>
        bool HasDraftHead { get; }

        /// <summary>Evaluate <paramref name="tokens"/> at the active slot's head; the last token's logits.</summary>
        bool Forward(int[] tokens, float[] logitsOut);
        /// <summary>Empty the active slot; true when it is usable at position 0.</summary>
        bool ResetChecked();
        /// <summary>Move the active slot's head back; false when refused (a target past the head).</summary>
        bool Rewind(int nPast);

        /// <summary>A new, empty slot, not made active; -1 when the devices are full.</summary>
        int SlotAlloc();
        bool SetActiveSlot(int slot);
        /// <summary>Free a slot's caches; the active slot cannot be freed.</summary>
        bool SlotFree(int slot);
        /// <summary>Replace the retained slots, oldest first, that a step which does not fit may free.</summary>
        bool SetReclaimableSlots(int[] slots);
        /// <summary>Retained slots freed since the last call, into <paramref name="buffer"/>; how many.</summary>
        int TakeReclaimedSlots(int[] buffer);
        /// <summary>One token for each of several slots at their heads; false when declined.</summary>
        bool ForwardBatchedDecode(int[] slots, int[] tokens, int[] positions, float[] logits);

        // ---- NextN/MTP speculative decoding (executors without a draft block decline) ----
        bool SpecForward(int[] tokens, float[] hOut, float[] logitsOut, bool allLogitsRows);
        bool DraftStep(int token, float[] hPrev, int pos, float[] logitsOut, float[] hOut);
        bool DraftCatchUp(int[] tokens, float[] hRows, int startPos);
    }

    /// <summary>The native ggml executor behind <see cref="IGlmExecutor"/>.</summary>
    internal sealed class NativeGlmExecutor : IGlmExecutor
    {
        private IntPtr _handle;

        public NativeGlmExecutor(IntPtr handle) => _handle = handle;

        public string Kind => "native";
        public int VocabSize => GgmlGlmNative.VocabSize(_handle);
        public int ContextSize => GgmlGlmNative.CtxSize(_handle);
        public int NPast => GgmlGlmNative.NPast(_handle);
        public bool HasDraftHead => GgmlGlmNative.HasDraftHead(_handle);

        public bool Forward(int[] tokens, float[] logitsOut) => GgmlGlmNative.Forward(_handle, tokens, logitsOut);
        public bool ResetChecked() => GgmlGlmNative.ResetChecked(_handle);
        public bool Rewind(int nPast) => GgmlGlmNative.Rewind(_handle, nPast);
        public int SlotAlloc() => GgmlGlmNative.SlotAlloc(_handle);
        public bool SetActiveSlot(int slot) => GgmlGlmNative.SetActiveSlot(_handle, slot);
        public bool SlotFree(int slot) => GgmlGlmNative.SlotFree(_handle, slot);
        public bool SetReclaimableSlots(int[] slots) => GgmlGlmNative.SetReclaimableSlots(_handle, slots);
        public int TakeReclaimedSlots(int[] buffer) => GgmlGlmNative.TakeReclaimedSlots(_handle, buffer);
        public bool ForwardBatchedDecode(int[] slots, int[] tokens, int[] positions, float[] logits)
            => GgmlGlmNative.ForwardBatchedDecode(_handle, slots, tokens, positions, logits);
        public bool SpecForward(int[] tokens, float[] hOut, float[] logitsOut, bool allLogitsRows)
            => GgmlGlmNative.SpecForward(_handle, tokens, hOut, logitsOut, allLogitsRows);
        public bool DraftStep(int token, float[] hPrev, int pos, float[] logitsOut, float[] hOut)
            => GgmlGlmNative.DraftStep(_handle, token, hPrev, pos, logitsOut, hOut);
        public bool DraftCatchUp(int[] tokens, float[] hRows, int startPos) => GgmlGlmNative.DraftCatchUp(_handle, tokens, hRows, startPos);

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                GgmlGlmNative.Free(_handle);
                _handle = IntPtr.Zero;
            }
        }
    }
}
