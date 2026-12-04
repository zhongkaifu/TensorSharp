// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#nullable enable

using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace TensorSharp.GGML;

/// <summary>Read-only CUDA view of PLE files. The caller owns the file mappings until both the graphs and this view are released.</summary>
public sealed partial class GgmlPleUvaTable : IDisposable
{
    private long _id;
    private GgmlPleUvaTable(long id) => _id = id;
    public long Id => Interlocked.Read(ref _id);

    public static unsafe GgmlPleUvaTable? TryCreate(IntPtr[] shards, IntPtr[] mappings, long[] rows, float[] lut, out string reason)
    {
        reason = "read-only mapped PLE is unavailable";
        if (shards.Length == 0 || shards.Length != mappings.Length || shards.Length != rows.Length || lut.Length != 256)
            return null;
        fixed (IntPtr* s = shards, m = mappings)
        fixed (long* n = rows)
        fixed (float* values = lut)
        {
            try
            {
                long id = TSGgml_PleUvaCreate(s, m, n, rows.Length, values);
                if (id != 0) return new GgmlPleUvaTable(id);
                reason = GgmlBasicOps.LastNativeError(reason);
                return null;
            }
            catch (EntryPointNotFoundException)
            {
                return null;
            }
        }
    }

    public void Dispose()
    {
        long id = Interlocked.Exchange(ref _id, 0);
        if (id != 0) TSGgml_PleUvaRelease(id);
    }

    [LibraryImport("GgmlOps")]
    private static unsafe partial long TSGgml_PleUvaCreate(IntPtr* shards, IntPtr* mappings, long* rows, int count, float* lut);

    [LibraryImport("GgmlOps")]
    private static partial void TSGgml_PleUvaRelease(long id);
}
