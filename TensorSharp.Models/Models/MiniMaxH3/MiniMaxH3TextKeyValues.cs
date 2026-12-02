// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The keys and values the MiniMax-H3 text encoder's trunk made for a sequence's leading rows, every layer's, on the host:
// what a later call over a sequence that starts with the same rows reads instead of computing them
// (MiniMaxH3TextEncoder.EncodeRows; MiniMax-H3-Image's text prefix cache, MiniMaxH3ImageTextPrefix). F32 as the trunk's
// materialized attention holds them, after the per-head norm and RoPE. Native memory, so a cache that drops an entry gives
// its bytes back at once instead of at the next full collection.
using System;
using System.Runtime.InteropServices;

namespace TensorSharp.Models.MiniMaxH3
{
    /// <summary>Rows [0, <see cref="Rows"/>) of every layer's keys and values: [layers][rows][kvHeads * headDim] F32 each.</summary>
    internal sealed unsafe class MiniMaxH3TextKeyValues : IDisposable
    {
        private float* _keys;
        private float* _values;

        public MiniMaxH3TextKeyValues(int layers, int rows, int kvDim)
        {
            if (layers <= 0 || rows <= 0 || kvDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(rows), "keys and values need layers, rows and a width.");
            Layers = layers;
            Rows = rows;
            KvDim = kvDim;
            nuint bytes = (nuint)ArrayBytes;
            _keys = (float*)NativeMemory.Alloc(bytes);
            try { _values = (float*)NativeMemory.Alloc(bytes); }
            catch { NativeMemory.Free(_keys); _keys = null; throw; }
        }

        public int Layers { get; }
        public int Rows { get; }
        public int KvDim { get; }

        /// <summary>The bytes of the keys or of the values.</summary>
        public long ArrayBytes => (long)Layers * Rows * KvDim * sizeof(float);

        /// <summary>The bytes of both.</summary>
        public long Bytes => 2 * ArrayBytes;

        public bool IsDisposed => _keys == null;

        public float* Keys => _keys != null ? _keys : throw new ObjectDisposedException(nameof(MiniMaxH3TextKeyValues));
        public float* Values => _values != null ? _values : throw new ObjectDisposedException(nameof(MiniMaxH3TextKeyValues));

        /// <summary>Layer <paramref name="layer"/>'s row <paramref name="row"/> of the keys (a pointer into them).</summary>
        public float* KeyRow(int layer, int row) => Keys + ((long)layer * Rows + row) * KvDim;
        public float* ValueRow(int layer, int row) => Values + ((long)layer * Rows + row) * KvDim;

        /// <summary>Copy rows [0, <paramref name="rows"/>) of every layer from <paramref name="source"/> (same layers and width).</summary>
        public void CopyLeadingRowsFrom(MiniMaxH3TextKeyValues source, int rows)
        {
            ArgumentNullException.ThrowIfNull(source);
            if (source.Layers != Layers || source.KvDim != KvDim || rows < 0 || rows > source.Rows || rows > Rows)
                throw new ArgumentException("the keys and values do not match.", nameof(source));
            long bytes = (long)rows * KvDim * sizeof(float);
            for (int l = 0; l < Layers; l++)
            {
                Buffer.MemoryCopy(source.KeyRow(l, 0), KeyRow(l, 0), bytes, bytes);
                Buffer.MemoryCopy(source.ValueRow(l, 0), ValueRow(l, 0), bytes, bytes);
            }
        }

        public void Dispose()
        {
            if (_keys != null) NativeMemory.Free(_keys);
            if (_values != null) NativeMemory.Free(_values);
            _keys = null;
            _values = null;
        }
    }
}
