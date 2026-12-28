// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using TensorSharp;

namespace TensorSharp.GGML
{
    [Serializable]
    public class GgmlStorage : Storage
    {
        private IntPtr buffer;

        public GgmlStorage(GgmlAllocator allocator, GgmlContext context, DType elementType, long elementCount)
            : base(allocator, elementType, elementCount)
        {
            Context = context ?? throw new ArgumentNullException(nameof(context));
            buffer = context.MemoryPool.AllocateReportingZero(ByteLength, out allocatedZero);
        }

        // Whether the pool handed out a fresh mapping (all zero), and whether
        // TakeAllocationZeroGuarantee was asked.
        private bool allocatedZero, zeroGuaranteeTaken;

        /// <summary><inheritdoc/> A block another storage gave back is zero too where nothing ever
        /// wrote it: a cache whose rows only lived on the device leaves its host pages untouched
        /// (<see cref="GgmlBasicOps.NeverWritten"/>). Filling such a block writes each page for the
        /// first time: about 70 ms for a 115 MB slot of Gemma 4 26B-A4B, inside the first step of
        /// the request that got it.</summary>
        public override bool TakeAllocationZeroGuarantee()
        {
            if (zeroGuaranteeTaken) return false;
            zeroGuaranteeTaken = true;
            return allocatedZero || GgmlBasicOps.NeverWritten(buffer, ByteLength);
        }

        /// <summary>Clear all host bytes of an owned mapping by discarding its pages, where the device has copies of its own
        /// (ggml_cuda and ggml_vulkan) and the system hands discarded pages out as zeros (Linux).
        /// The caller owns the whole storage and must invalidate any device-side copies separately.</summary>
        public bool TryZeroHostPages()
        {
            if (!OperatingSystem.IsLinux() || Context.BackendType is not (GgmlBackendType.Cuda or GgmlBackendType.Vulkan))
                return false;
            EnsureHostReadable();
            return Context.MemoryPool.TryZeroAnonymousPages(buffer, ByteLength);
        }

        public GgmlContext Context { get; }

        public int DeviceId => ((GgmlAllocator)Allocator).DeviceId;

        protected override void Destroy()
        {
            if (buffer != IntPtr.Zero)
            {
                // Note: under async compute, a freshly disposed pool block may be
                // reused for the next allocation while a previous GPU op is still
                // writing to it. That's safe in two ways:
                //   1) If the next GPU op uses the recycled block via zero-copy
                //      bind, Metal's command queue is FIFO so the previous op's
                //      writes complete before the next op's reads/writes begin.
                //   2) If host code writes to the recycled block via
                //      TensorComputePrimitives.GetFloatPointer, EnsureHostReadable()
                //      drains pending work first.
                if (Finalizing) Context.MemoryPool.FreeFromFinalizer(buffer, ByteLength);
                else Context.MemoryPool.Free(buffer, ByteLength);
                buffer = IntPtr.Zero;
            }
        }

        public override string LocationDescription()
        {
            return $"GGML:{DeviceId}";
        }

        /// <summary>
        /// Drain any pending GGML async compute targeting this storage's host
        /// memory before the caller reads/writes it. Cheap when no work is pending
        /// (two atomic loads on the C++ side); when there is pending work it
        /// performs one ggml_backend_synchronize to wait for the Metal command
        /// queue to drain, or waits for the one another thread is already running.
        ///
        /// This is what makes the lazy-sync optimisation (see
        /// <see cref="GgmlBasicOps.SetAsyncCompute"/>) safe: the per-op GPU
        /// kernels return without waiting on the Metal command buffer, so by the
        /// time host code reaches <see cref="TensorComputePrimitives.GetFloatPointer"/>
        /// the GPU may still be writing to this storage's bytes; this call
        /// guarantees we synchronize before returning the raw pointer. A graph
        /// left queued on device state (a recurrent state's commit) is waited
        /// for only by whoever takes that state's bytes.
        /// </summary>
        public override void EnsureHostReadable()
        {
            GgmlBasicOps.HostReadBarrier(buffer, ByteLength);
        }

        public override IntPtr PtrAtElement(long index)
        {
            // Block-quantized types (Q8_0 / Q4_0) cannot be addressed at element
            // granularity. Native kernels always pass index = 0 (the buffer base)
            // so we honour that; anything else is a bug in the caller.
            if (ElementType == DType.Q8_0 || ElementType == DType.Q4_0)
            {
                if (index != 0)
                    throw new NotSupportedException(
                        $"{ElementType} storage does not support element-level addressing (index={index}).");
                return buffer;
            }
            return new IntPtr(buffer.ToInt64() + (index * ElementType.Size()));
        }

        public override int[] GetElementsAsInt(long index, int length)
        {
            EnsureHostReadable();
            unsafe
            {
                if (ElementType == DType.Int32)
                {
                    int* p = (int*)buffer.ToPointer();
                    int[] array = new int[length];

                    for (int i = 0; i < length; i++)
                    {
                        array[i] = *(p + index + i);
                    }

                    return array;
                }

                throw new NotSupportedException("Element type " + ElementType + " not supported");
            }
        }

        public override float GetElementAsFloat(long index)
        {
            EnsureHostReadable();
            unsafe
            {
                if (ElementType == DType.Float32)
                {
                    return ((float*)buffer.ToPointer())[index];
                }
                else if (ElementType == DType.Float16)
                {
                    return (float)System.BitConverter.UInt16BitsToHalf(((ushort*)buffer.ToPointer())[index]);
                }
                else if (ElementType == DType.Float64)
                {
                    return (float)((double*)buffer.ToPointer())[index];
                }
                else if (ElementType == DType.Int32)
                {
                    return ((int*)buffer.ToPointer())[index];
                }
                else if (ElementType == DType.UInt8)
                {
                    return ((byte*)buffer.ToPointer())[index];
                }

                throw new NotSupportedException("Element type " + ElementType + " not supported");
            }
        }

        public override float[] GetElementsAsFloat(long index, int length)
        {
            EnsureHostReadable();
            unsafe
            {
                if (ElementType == DType.Float32)
                {
                    // A block copy, not an element loop: the loop cost a few ns a float on
                    // Mono (the Mac and iOS apps' runtime), 87 ms for one 70 MB activation.
                    float[] array = new float[length];
                    new ReadOnlySpan<float>((float*)buffer.ToPointer() + index, length).CopyTo(array);
                    return array;
                }

                throw new NotSupportedException("Element type " + ElementType + " not supported");
            }
        }

        public override void SetElementAsFloat(long index, float value)
        {
            EnsureHostReadable();
            unsafe
            {
                if (ElementType == DType.Float32)
                {
                    ((float*)buffer.ToPointer())[index] = value;
                }
                else if (ElementType == DType.Float16)
                {
                    ((ushort*)buffer.ToPointer())[index] = System.BitConverter.HalfToUInt16Bits((System.Half)value);
                }
                else if (ElementType == DType.Float64)
                {
                    ((double*)buffer.ToPointer())[index] = value;
                }
                else if (ElementType == DType.Int32)
                {
                    ((int*)buffer.ToPointer())[index] = (int)value;
                }
                else if (ElementType == DType.UInt8)
                {
                    ((byte*)buffer.ToPointer())[index] = (byte)value;
                }
                else
                {
                    throw new NotSupportedException("Element type " + ElementType + " not supported");
                }
            }
        }

        public override void SetElementsAsInt(long index, int[] value)
        {
            EnsureHostReadable();
            unsafe
            {
                if (ElementType == DType.Int32)
                {
                    for (int i = 0; i < value.Length; i++)
                    {
                        ((int*)buffer.ToPointer())[index + i] = value[i];
                    }
                }
                else
                {
                    throw new NotSupportedException("Element type " + ElementType + " not supported");
                }
            }
        }

        public override void SetElementsAsFloat(long index, float[] value)
        {
            EnsureHostReadable();
            unsafe
            {
                if (ElementType == DType.Float32)
                {
                    value.AsSpan().CopyTo(new Span<float>((float*)buffer.ToPointer() + index, value.Length));
                }
                else
                {
                    throw new NotSupportedException("Element type " + ElementType + " not supported");
                }
            }
        }

        public override void SetElementsAsHalf(long index, half[] value)
        {
            throw new NotSupportedException("GGML backends currently support Float32 tensors only. Disable AMP to use this backend.");
        }

        public override void CopyToStorage(long storageIndex, IntPtr src, long byteCount)
        {
            // Drain pending async GPU writes before this CPU memcpy targets the
            // backing store, otherwise the write could race with an in-flight
            // zero-copy GPU write to the same host memory.
            EnsureHostReadable();
            IntPtr dstPtr = PtrAtElement(storageIndex);
            unsafe
            {
                Buffer.MemoryCopy(src.ToPointer(), dstPtr.ToPointer(), byteCount, byteCount);
            }
        }

        public override void CopyFromStorage(IntPtr dst, long storageIndex, long byteCount)
        {
            // Drain pending async GPU writes so the CPU memcpy reads complete data.
            EnsureHostReadable();
            IntPtr srcPtr = PtrAtElement(storageIndex);
            unsafe
            {
                Buffer.MemoryCopy(srcPtr.ToPointer(), dst.ToPointer(), byteCount, byteCount);
            }
        }
    }
}
