// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models.Architecture;

namespace TensorSharp.Models
{
    /// <summary>
    /// The KV cache dtype rules of DeepSeek V4.1 (<see cref="DeepSeek41Architecture"/>). DeepSeek V4 (<c>deepseek4</c>) itself is no
    /// longer an architecture: its support was removed on 2026-12-04 (docs/design/deepseek-unified.md D16), and a <c>deepseek4</c>
    /// GGUF is refused at load (<see cref="ModelArchitectureRegistry.RemovedArchitectures"/>).
    /// </summary>
    internal static class DeepSeek4Architecture
    {
        /// <summary>
        /// Why a block-quantized (<c>q8_0</c> / <c>q4_0</c>) K/V cache is refused (<see cref="DeepSeek4RuntimeModel"/> refuses it
        /// at construction, before a weight is read). The family's attention caches are not the per-layer K/V tensors the shared
        /// families hand to the flash-attention kernels: they are the MLA latent rows (K doubles as V at the latent width) in a
        /// sliding-window ring plus compressed and indexer rows, kept as F16 rows the family's own attention, gather and
        /// compressor steps read with no dequantize step (design D7). For V4.1 the checkpoint's own trained cache quantization
        /// (FP8 E4M3 raw rows, MXFP4 indexer rows, NVFP4 compressed rows) is reproduced before every F16 store besides, so the
        /// F16 cache already holds fewer distinct values than a q8_0 block would. The wording is the legacy executors', kept.
        /// </summary>
        internal static string BlockQuantizedKvCacheError(string family, KvCacheDtype requested, bool v41)
            => $"KV_CACHE_DTYPE={requested.ToShortString()} is not supported by {family}. Its executors keep every " +
               "persistent attention cache (the MLA latent K=V rows in the sliding-window ring, the compressed and " +
               "indexer rows, the rewind-checkpoint shadows and the DSpark draft rings) as F16 tensors that the " +
               "architecture's own attention, gather and compressor kernels read directly, with no block-dequantize " +
               "step" +
               (v41 ? "; the checkpoint's trained cache quantization (FP8 raw rows, MXFP4 indexer rows, NVFP4 " +
                      "compressed rows) is already applied before each F16 store, so a q8_0 block would not shrink " +
                      "the cache's information content either"
                    : string.Empty) +
               ". Unset KV_CACHE_DTYPE or set it to f16; a smaller cache is not available for this family.";

        /// <summary>
        /// The notice printed when <c>f32</c> was asked for explicitly: the caches are F16 on every backend, and saying so beats
        /// reporting a dtype the model does not use. The wording is the legacy executors', kept.
        /// </summary>
        internal static string DescribeF32KvCacheRequest(string family)
            => $"[dsv4] KV_CACHE_DTYPE=f32 requested, but {family} keeps its attention caches in F16 on every " +
               "executor (native ggml, direct CUDA and pure C#); running with kvCacheDtype=f16.";
    }
}
