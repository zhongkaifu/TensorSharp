// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;

using TensorSharp.Models.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// The talker's text input: a thinker token's row, its embedding (a table of the thinker's vocabulary, 622 MB, read row by
    /// row from the file's mapping and never copied) through the text projection, two products with a SiLU between them.
    /// A reply reads one row a frame; the rows of the tokens every reply uses (its frame of control tokens, punctuation) are
    /// kept.
    /// </summary>
    internal sealed class SophonTextRows : IDisposable
    {
        /// <summary>Rows projected a run: one program whatever the count (unused rows are zero).</summary>
        private const int RowsPerRun = 8;

        /// <summary>Projected rows kept (16 MB).</summary>
        private const int KeptRows = 2048;

        private const string Embedding = "talker.model.text_embedding.weight", Projection = "talker.text_projection.linear_fc";

        private readonly NetworkWeights _weights;
        private readonly NetworkGraph _graph;
        private readonly GgufFile _file;
        private readonly GgufTensorInfo _table;
        private readonly long _rowBytes;
        private readonly Dictionary<int, float[]> _kept = new();
        private readonly float[] _batch;

        private SophonTextRows(NetworkWeights weights, GgufFile file, GgufTensorInfo table, int width)
        {
            _weights = weights;
            _file = file;
            _table = table;
            Width = width;
            Vocabulary = checked((int)(table.NumElements / width));
            _rowBytes = file.GetTensorByteCount(table) / Vocabulary;
            _batch = new float[RowsPerRun * width];
            _graph = new NetworkGraph(weights, "sophon text rows");
        }

        /// <summary>Values in a row (the talker's hidden size).</summary>
        public int Width { get; }

        /// <summary>Tokens the table has rows for.</summary>
        public int Vocabulary { get; }

        /// <param name="file">The talker's mapped view (<see cref="SophonCompanion.OpenTalker"/>), which must outlive the rows.</param>
        internal static SophonTextRows Load(GgufFile file, IAllocator allocator, BackendType backend)
        {
            if (!file.Tensors.TryGetValue(Embedding, out GgufTensorInfo table))
                throw new InvalidDataException($"Sophon-Realtime's talker has no tensor '{Embedding}'");
            int width = checked((int)table.Shape[0]);
            var weights = new NetworkWeights(allocator, backend);
            try
            {
                foreach (int layer in new[] { 1, 2 })
                {
                    float[] matrix = SophonCompanion.ReadValues(file, $"{Projection}{layer}.weight", out long[] ne);
                    if (ne.Length != 2 || ne[0] != width || ne[1] != width)
                        throw new InvalidDataException($"Sophon-Realtime's text projection is {string.Join("x", ne)}, its rows {width} wide");
                    var half = new System.Half[matrix.Length];
                    System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(matrix, half);
                    weights.AddRaw($"{Projection}{layer}.weight", (int)GgmlTensorType.F16, MemoryMarshal.AsBytes(half.AsSpan()), ne[0], ne[1]);
                    weights.LoadTensor(file, $"{Projection}{layer}.bias");
                }
                return new SophonTextRows(weights, file, table, width);
            }
            catch
            {
                weights.Dispose();
                throw;
            }
        }

        /// <summary>The rows of <paramref name="tokens"/>, in order. They are shared: read only.</summary>
        public float[][] Rows(IReadOnlyList<int> tokens)
        {
            var rows = new float[tokens.Count][];
            var missing = new List<int>();
            for (int i = 0; i < rows.Length; i++)
                if (!_kept.ContainsKey(tokens[i]) && !missing.Contains(tokens[i])) missing.Add(tokens[i]);
            if (_kept.Count + missing.Count > KeptRows) Forget(tokens, missing);
            for (int at = 0; at < missing.Count; at += RowsPerRun)
            {
                int count = Math.Min(RowsPerRun, missing.Count - at);
                Array.Clear(_batch);
                for (int i = 0; i < count; i++) ReadEmbedding(missing[at + i], _batch.AsSpan(i * Width, Width));
                float[] projected = _graph.Run(b => b.Output(b.Linear(
                    b.Silu(b.Linear(b.Input(_batch, Width, RowsPerRun), Projection + "1.weight", Projection + "1.bias")),
                    Projection + "2.weight", Projection + "2.bias")))[0];
                for (int i = 0; i < count; i++) _kept[missing[at + i]] = projected.AsSpan(i * Width, Width).ToArray();
            }
            for (int i = 0; i < rows.Length; i++) rows[i] = _kept[tokens[i]];
            return rows;
        }

        /// <summary>Room for <paramref name="missing"/>: every kept row goes but this call's.</summary>
        private void Forget(IReadOnlyList<int> tokens, List<int> missing)
        {
            var stay = new Dictionary<int, float[]>();
            foreach (int token in tokens)
                if (_kept.TryGetValue(token, out float[] row)) stay[token] = row;
            _kept.Clear();
            foreach ((int token, float[] row) in stay) _kept[token] = row;
        }

        private unsafe void ReadEmbedding(int token, Span<float> row)
        {
            if ((uint)token >= (uint)Vocabulary) throw new ArgumentOutOfRangeException(nameof(token), $"text token {token} of {Vocabulary}");
            var values = new float[Width];
            if (_file.TryGetTensorDataPointer(_table, out IntPtr mapped) && mapped != IntPtr.Zero)
                NativeDequant.DequantizeToFloat32((int)_table.Type, mapped + (nint)(token * _rowBytes), values, 0, Width);
            else
            {
                var stored = new byte[_rowBytes];
                fixed (byte* p = stored) _file.ReadTensorBytesAt(_table, token * _rowBytes, (IntPtr)p, _rowBytes, 0);
                NativeDequant.DequantizeToFloat32((int)_table.Type, stored, 0, values, 0, Width);
            }
            values.CopyTo(row);
        }

        public void Dispose()
        {
            _graph.Dispose();
            _weights.Dispose();
        }
    }
}
