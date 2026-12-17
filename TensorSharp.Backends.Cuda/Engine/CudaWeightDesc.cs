// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The direct-CUDA weight descriptors (a weight's bytes, shape and source) and the resident-weight record the CUDA expert and
// matmul kernels read. The arena that streamed whole-model engines' weights into one block a device was deleted with the last
// such engine, GLM-5.3 Flash's, and its three loader settings joined the removed-names registry (docs/design/glm53flash-unified.md
// stage S11, D103).
using System;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// Random-access byte source an engine streams weights from during load. Lets a
    /// multi-hundred-GB model go GGUF shard -> pinned chunk -> VRAM without ever staging
    /// the whole thing in host RAM.
    /// </summary>
    /// <remarks>
    /// Implementations are called concurrently from every loader thread and must be
    /// thread-safe (positional reads, no shared file cursor).
    /// </remarks>
    public interface ICudaWeightSource
    {
        /// <summary>Reads exactly <paramref name="bytes"/> bytes at <paramref name="offset"/>
        /// into <paramref name="dst"/>, or throws.</summary>
        void Read(long offset, IntPtr dst, long bytes);
    }

    /// <summary>
    /// Optional capability of an <see cref="ICudaWeightSource"/>: hand out a stable read-only
    /// pointer into a file mapping of the shard. Weights that stay in host RAM for the engine's
    /// lifetime (the <c>--n-cpu-moe</c> routed experts) borrow the mapping instead of taking a
    /// private copy: file-backed pages are page cache the kernel can evict and re-read, so
    /// experts that outweigh the host's memory allowance (the cgroup limit on containers,
    /// where a private 137 GiB copy is a silent OOM SIGKILL) degrade to storage speed instead
    /// of killing the process.
    /// </summary>
    public interface ICudaMappedWeightSource : ICudaWeightSource
    {
        /// <summary>
        /// Maps <c>[offset, offset+bytes)</c> of the shard read-only. The pointer stays valid
        /// until the source is disposed, which therefore must not happen before the engine that
        /// borrowed it. False when the platform or filesystem cannot map; callers fall back to
        /// a copy.
        /// </summary>
        bool TryMapRange(long offset, long bytes, out IntPtr ptr);
    }

    /// <summary>A packed ggml-quantized weight as the loader describes it: where its bytes come
    /// from and the shape they encode.</summary>
    public struct CudaWeightDesc
    {
        /// <summary>Host staging pointer. Zero when the weight streams straight from
        /// <see cref="Source"/> into VRAM.</summary>
        public IntPtr HostPtr;
        /// <summary>Byte source the upload reads from when <see cref="HostPtr"/> is zero (the
        /// GGUF shard, normally).</summary>
        public ICudaWeightSource Source;
        public long SourceOffset;
        public int GgmlType;
        public int Ne0;
        public int Ne1;
        public int Ne2;
        public long RowBytes;
        public string Name;
        /// <summary>The decode-size matmul keeps the decode-once dense kernels for this weight whatever else could take
        /// it (an engine's Q8_0 copy of a BF16 matrix, a draft block's weights; see <see cref="DeviceWeight.DecodeOnce"/>).</summary>
        public bool DecodeOnce;
        public bool IsValid => HostPtr != IntPtr.Zero || Source != null;
        public long TotalBytes => (long)Ne1 * Math.Max(1, Ne2) * RowBytes;
    }

    /// <summary>A weight resident in a device arena: its address and the shape the matmul
    /// routing needs.</summary>
    internal struct DeviceWeight
    {
        public IntPtr Ptr;
        public int Type;
        public int Ne0;
        public int Ne1;
        public long RowBytes;
        /// <summary>An engine's optional F16 copy for prefill-size GEMMs (zero when it has none).</summary>
        public IntPtr PrefillF16;
        /// <summary>Decode-size calls keep the decode-once dense kernels (Dsv4Kernels.DenseQ81Rows) for this weight at every
        /// row count, so its arithmetic is one whatever the window or batch (from <see cref="CudaWeightDesc.DecodeOnce"/>).</summary>
        public bool DecodeOnce;
        /// <summary>A stacked expert weight whose experts do not all sit in one device block: a device
        /// table of one address per expert (a VRAM slot or pinned host memory the GPU reads over the
        /// bus). Zero means <see cref="Ptr"/> is the whole stack.</summary>
        public IntPtr Table;
        /// <summary>A Q8_0 dense matrix's packed copy for the pair's swapped tensor-core kernel
        /// (CudaKernels.LaunchQ80PairPack), or zero.</summary>
        public IntPtr PairPacked;
    }
}
