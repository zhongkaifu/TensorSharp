using System;
using System.Collections.Generic;
using TensorSharp.Cpu;

namespace TensorSharp.Cuda
{
    internal static class CudaCpuFallback
    {
        private static readonly CpuAllocator CpuAllocator = new CpuAllocator(BlasEnum.DotNet);

        // Ops that have already reported their CPU fallback (once per op name per process).
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> WarnedOps =
            new(StringComparer.Ordinal);

        [ThreadStatic] private static long _threadCalls;
        [ThreadStatic] private static string _threadLastOp;

        /// <summary>Host fallbacks this thread has run (a test reads it around the ops it runs; the graph executor's path census
        /// counts the ones its runs caused).</summary>
        internal static long ThreadCalls => _threadCalls;

        /// <summary>The op of this thread's last host fallback (null: none yet).</summary>
        internal static string ThreadLastOp => _threadLastOp;

        internal static void WarnFallback(string opName)
        {
            // A host computation inside a CUDA graph capture runs once, at recording: every replay would reuse what it
            // computed then (a recorded decode step replayed the recording's rotary positions).
            if (CudaGraphCapture.AnyCapturing)
                throw new CudaGraphCaptureAbortedException($"CUDA op '{opName}' has no device kernel for these arguments; a recorded step cannot run it on the host.");
            _threadCalls++;
            _threadLastOp = opName;
            if (!WarnedOps.TryAdd(opName, true))
                return;

            try
            {
                Console.Error.WriteLine(
                    $"WARNING: TensorSharp CUDA op '{opName}' has no GPU implementation for these arguments; " +
                    "it runs on the element-by-element CPU fallback (device-to-host round-trip, orders of " +
                    "magnitude slower). Reported once per op.");
                // TS_CUDA_PROFILE (an observer): where the fallback was reached, to find the caller to give a device route.
                if (CudaProfileCounters.Enabled)
                    Console.Error.WriteLine(Environment.StackTrace);
            }
            catch
            {
                // Diagnostics must never break op dispatch.
            }
        }

        public static Tensor InvokeTensor(string opName, Tensor resultTensor, params object[] args)
        {
            object returnValue = Invoke(opName, args, out Dictionary<Tensor, Tensor> mappedTensors);

            try
            {
                if (resultTensor != null)
                {
                    Tensor cpuResult = mappedTensors[resultTensor];
                    CopyLogical(resultTensor, cpuResult);
                    return resultTensor;
                }

                if (returnValue is Tensor cpuReturn)
                {
                    Tensor cudaReturn = CreateCudaLike(cpuReturn, args);
                    CopyLogical(cudaReturn, cpuReturn);
                    return cudaReturn;
                }

                return null;
            }
            finally
            {
                DisposeMapped(mappedTensors, returnValue as Tensor);
            }
        }

        public static void InvokeVoid(string opName, Tensor modifiedTensor, params object[] args)
        {
            object returnValue = Invoke(opName, args, out Dictionary<Tensor, Tensor> mappedTensors);
            try
            {
                if (modifiedTensor != null)
                    CopyLogical(modifiedTensor, mappedTensors[modifiedTensor]);
            }
            finally
            {
                DisposeMapped(mappedTensors, returnValue as Tensor);
            }
        }

        private static object Invoke(string opName, object[] args, out Dictionary<Tensor, Tensor> mappedTensors)
        {
            WarnFallback(opName);
            long t0 = CudaProfileCounters.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            try
            {
                return InvokeCore(opName, args, out mappedTensors);
            }
            finally
            {
                if (CudaProfileCounters.Enabled)
                    CudaProfileCounters.RecordFallback(opName, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
            }
        }

        private static object InvokeCore(string opName, object[] args, out Dictionary<Tensor, Tensor> mappedTensors)
        {
            mappedTensors = new Dictionary<Tensor, Tensor>(ReferenceEqualityComparer.Instance);
            object[] cpuArgs = new object[args.Length];

            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] is Tensor tensor)
                {
                    if (!mappedTensors.TryGetValue(tensor, out Tensor cpuTensor))
                    {
                        cpuTensor = ToCpuTensor(tensor);
                        mappedTensors.Add(tensor, cpuTensor);
                    }

                    cpuArgs[i] = cpuTensor;
                }
                else
                {
                    cpuArgs[i] = args[i];
                }
            }

            return OpRegistry.Invoke(opName, cpuArgs);
        }

        private static Tensor ToCpuTensor(Tensor source)
        {
            Tensor cpu = new Tensor(CpuAllocator, source.ElementType, source.Sizes);
            CopyLogical(cpu, source);
            return cpu;
        }

        private static Tensor CreateCudaLike(Tensor source, object[] originalArgs)
        {
            IAllocator allocator = null;
            foreach (object arg in originalArgs)
            {
                if (arg is Tensor tensor && tensor.Storage is CudaStorage)
                {
                    allocator = tensor.Allocator;
                    break;
                }
            }

            allocator ??= new CudaAllocator();
            return new Tensor(allocator, source.ElementType, source.Sizes);
        }

        internal static void CopyLogical(Tensor destination, Tensor source)
        {
            if (destination.ElementCount() != source.ElementCount())
                throw new InvalidOperationException("Source and destination tensors must have the same number of elements.");

            if (destination.DimensionCount != source.DimensionCount)
                throw new InvalidOperationException("Source and destination tensors must have the same rank.");

            for (int i = 0; i < source.DimensionCount; i++)
            {
                if (destination.Sizes[i] != source.Sizes[i])
                    throw new InvalidOperationException("Source and destination tensors must have the same shape.");
            }

            if (source.DimensionCount == 0)
            {
                CopyElement(destination, destination.StorageOffset, source, source.StorageOffset);
                return;
            }

            CopyRecursive(destination, source, 0, destination.StorageOffset, source.StorageOffset);
        }

        private static void CopyRecursive(Tensor destination, Tensor source, int dimension, long destinationOffset, long sourceOffset)
        {
            if (dimension == source.DimensionCount)
            {
                CopyElement(destination, destinationOffset, source, sourceOffset);
                return;
            }

            long size = source.Sizes[dimension];
            long sourceStride = source.Strides[dimension];
            long destinationStride = destination.Strides[dimension];
            for (long i = 0; i < size; i++)
            {
                CopyRecursive(
                    destination,
                    source,
                    dimension + 1,
                    destinationOffset + i * destinationStride,
                    sourceOffset + i * sourceStride);
            }
        }

        private static void CopyElement(Tensor destination, long destinationOffset, Tensor source, long sourceOffset)
        {
            if (destination.ElementType != source.ElementType)
                throw new InvalidOperationException("Source and destination tensors must have the same element type.");

            switch (source.ElementType)
            {
                case DType.Float32:
                case DType.Float64:
                case DType.Int32:
                case DType.UInt8:
                case DType.Float16:
                    destination.Storage.SetElementAsFloat(destinationOffset, source.Storage.GetElementAsFloat(sourceOffset));
                    break;
                default:
                    throw new NotSupportedException($"CUDA CPU fallback does not support {source.ElementType} tensors.");
            }
        }

        private static void DisposeMapped(Dictionary<Tensor, Tensor> mappedTensors, Tensor returnedTensor)
        {
            var disposed = new HashSet<Tensor>(ReferenceEqualityComparer.Instance);
            foreach (Tensor tensor in mappedTensors.Values)
            {
                if (disposed.Add(tensor))
                    tensor.Dispose();
            }

            if (returnedTensor != null && disposed.Add(returnedTensor))
                returnedTensor.Dispose();
        }
    }
}
