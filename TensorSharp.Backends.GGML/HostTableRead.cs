// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.GGML
{
    /// <summary>
    /// Rows of a table that stays in its file, being read in the background (<see cref="GgmlBasicOps.HostTableRows"/>'s read on a
    /// thread of its own). As a graph input's handle (<see cref="GgmlGraph.SetLateInputs"/>) its rows are the input's values: a
    /// graph that pauses for host experts on ggml_cuda, and one with nodes of TensorSharp's own on ggml_metal, starts while they
    /// are read and takes them right before the first node that reads them. The table must stay mapped until
    /// <see cref="Dispose"/>, which waits for the read.
    /// </summary>
    public sealed class HostTableRead : IDisposable
    {
        internal IntPtr Handle { get; private set; }

        private readonly long _values;

        /// <param name="after">Rows that are needed before these: their read ends first.</param>
        public unsafe HostTableRead(IntPtr table, long rowBytes, int ggmlType, int dim, ReadOnlySpan<int> ids, HostTableRead after = null)
        {
            _values = (long)ids.Length * dim;
            fixed (int* i = ids)
                Handle = GgmlNative.TSGgml_HostTableRowsBegin(table, rowBytes, ggmlType, dim, i, ids.Length, after?.Handle ?? IntPtr.Zero);
            GC.KeepAlive(after);
            if (Handle == IntPtr.Zero)
                throw new InvalidOperationException($"Reading a host table's rows failed: {GgmlBasicOps.LastNativeError()}");
        }

        /// <summary>How many of the table's rows <paramref name="ids"/> an earlier read left in memory; 0 on a system where none stay.</summary>
        public static unsafe int RowsInMemory(IntPtr table, long rowBytes, ReadOnlySpan<int> ids)
        {
            fixed (int* i = ids)
                return GgmlNative.TSGgml_HostTableRowsHeld(table, rowBytes, i, ids.Length);
        }

        /// <summary>Wait for the rows and copy them out.</summary>
        public unsafe void CopyTo(Span<float> rows)
        {
            ObjectDisposedException.ThrowIf(Handle == IntPtr.Zero, this);
            if (rows.Length < _values) throw new ArgumentException("The destination is smaller than the rows.", nameof(rows));
            fixed (float* r = rows)
                if (GgmlNative.TSGgml_HostTableRowsTake(Handle, r, _values) == 0)
                    throw new InvalidOperationException($"Reading a host table's rows failed: {GgmlBasicOps.LastNativeError()}");
            GC.KeepAlive(this);
        }

        public void Dispose()
        {
            Free();
            GC.SuppressFinalize(this);
        }

        ~HostTableRead() => Free();

        private void Free()
        {
            if (Handle != IntPtr.Zero) GgmlNative.TSGgml_HostTableRowsFree(Handle);
            Handle = IntPtr.Zero;
        }
    }
}
