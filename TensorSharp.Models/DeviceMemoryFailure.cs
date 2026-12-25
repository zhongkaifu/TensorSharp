// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Globalization;
using System.Text.RegularExpressions;

using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models
{
    /// <summary>
    /// Tells a device that had no memory for an allocation from every other failure, in the words of whichever backend refused it:
    /// a graph's compute memory or weights (ggml_ops_graph_builder.cpp, the per-op kernels' "failed to allocate"), direct CUDA's
    /// error 2. Such a failure ran nothing and is worth another attempt once memory was given back.
    /// </summary>
    internal static class DeviceMemoryFailure
    {
        private const int CudaOutOfMemory = 2;

        private static readonly Regex AllocationMiB = new(@"allocating ([0-9]+(?:\.[0-9]+)?) MiB", RegexOptions.CultureInvariant);

        /// <summary>Whether <paramref name="ex"/>, or an exception it carries, is such a failure.</summary>
        internal static bool Is(Exception ex)
        {
            for (; ex != null; ex = ex.InnerException)
                if (ex is DeviceMemoryExhaustedException or TensorSharp.Cuda.Interop.CudaException { ErrorCode: CudaOutOfMemory }
                    || (ex is InvalidOperationException && Is(ex.Message)))
                    return true;
            return false;
        }

        /// <summary>Whether an executor's error is such a failure.</summary>
        internal static bool Is(string error)
            => error != null && (error.Contains("failed to allocate", StringComparison.OrdinalIgnoreCase)
                || error.Contains("out of memory", StringComparison.OrdinalIgnoreCase));

        /// <summary>The largest allocation a failure's message names, as the backend logged it (0: none).</summary>
        internal static long LargestAllocationAsked(string message)
        {
            double most = 0;
            foreach (Match m in AllocationMiB.Matches(message ?? ""))
                if (double.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double mib)) most = Math.Max(most, mib);
            return (long)(most * 1048576.0);
        }
    }
}
