// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models;

/// <summary>The PLE lookup table stays sharded and file-backed in a Hugging Face snapshot.</summary>
internal sealed class Qwen4HuggingFacePleTable
{
    private readonly record struct Shard(IntPtr Data, long LastRow);

    private readonly Shard[] _shards;
    private readonly int _width;
    private readonly GgmlTensorType _type;
    private readonly float[] _fp8Values;

    internal Qwen4HuggingFacePleTable(GgufFile file)
    {
        var shards = new List<Shard>();
        long rows = 0;
        while (file.Tensors.TryGetValue(Qwen4HuggingFaceCheckpoint.PleShardPrefix + shards.Count, out var tensor))
        {
            if (!file.TryGetTensorDataPointer(tensor, out var pointer))
                throw new InvalidOperationException("Qwen4 PLE tensor could not be mapped.");
            _width = checked((int)tensor.Shape[0]);
            _type = tensor.Type;
            rows = checked(rows + (long)tensor.Shape[1]);
            shards.Add(new Shard(pointer, rows));
        }
        if (shards.Count == 0) throw new InvalidDataException("Qwen4 PLE table is empty.");
        _shards = shards.ToArray();
        if (_type == GgmlTensorType.I8)
        {
            float factor = file.GetFloat32(Qwen4HuggingFaceCheckpoint.PleScaleKey);
            _fp8Values = new float[256];
            for (int i = 0; i < _fp8Values.Length; i++)
                _fp8Values[i] = DecodeFp8((byte)i) * factor;
        }
    }

    internal float[] ReadRows(int[] ids, float[] destination = null, int? outputRows = null)
    {
        int capacity = outputRows ?? ids.Length;
        ArgumentOutOfRangeException.ThrowIfLessThan(capacity, ids.Length);
        long elements = (long)capacity * _width;
        if (destination != null && destination.LongLength != elements)
            throw new ArgumentException("The PLE destination must hold exactly the requested rows.", nameof(destination));
        var output = destination ?? new float[elements];
        ValidateIds(ids);
        // Decode refills already hold their destination. Walk their small batches directly on
        // the scheduling thread to avoid ThreadPool dispatch between successive graph launches.
        if (destination != null && ids.Length <= 256)
            for (int i = 0; i < ids.Length; i++) CopyRow(ids[i], output.AsSpan(i * _width, _width));
        else if (ids.Length > 1)
            Parallel.For(0, ids.Length, i => CopyRow(ids[i], output.AsSpan(i * _width, _width)));
        else if (ids.Length == 1)
            CopyRow(ids[0], output);
        return output;
    }

    // The same scale-adjusted table used by CopyRow and UVA. Bound as a read-only graph input.
    internal float[] Fp8Lookup => _fp8Values;

    internal bool SupportsPackedRows => _fp8Values != null && _width % sizeof(int) == 0 && BitConverter.IsLittleEndian;

    internal unsafe int[] ReadPackedRows(int[] ids, int? outputRows = null)
    {
        if (!SupportsPackedRows) throw new InvalidOperationException("This PLE table cannot supply packed FP8 rows.");
        int capacity = outputRows ?? ids.Length;
        ArgumentOutOfRangeException.ThrowIfLessThan(capacity, ids.Length);
        ValidateIds(ids);
        int wordsPerRow = _width / sizeof(int);
        var words = new int[checked(capacity * wordsPerRow)];
        Parallel.For(0, ids.Length, i =>
        {
            var (data, index) = RowLocation(ids[i]);
            var source = new ReadOnlySpan<byte>((byte*)data + index, _width);
            source.CopyTo(MemoryMarshal.AsBytes(words.AsSpan(i * wordsPerRow, wordsPerRow)));
        });
        return words;
    }

    internal void ValidateIds(ReadOnlySpan<int> ids)
    {
        foreach (int id in ids)
            if (id < 0 || id >= _shards[^1].LastRow)
                throw new InvalidDataException($"Qwen4 PLE row {id} is outside the table.");
    }

    internal GgmlPleUvaTable TryCreateUva(GgufFile file, out string reason)
    {
        reason = "only width-128 FP8 PLE table mappings are supported";
        if (_fp8Values == null || _width != 128) return null;

        long available = MappedTableWarm.HostMemoryAvailable();
        long maximumMappedBytes = checked(_shards[^1].LastRow * _width + 2L * Environment.SystemPageSize * _shards.Length);
        if (available - MappedTableWarm.Headroom < maximumMappedBytes)
        {
            reason = "the mapped PLE table exceeds available host memory after reserving model headroom";
            return null;
        }

        var regions = file.MappedRegions();
        var shards = new IntPtr[_shards.Length];
        var mappings = new IntPtr[_shards.Length];
        var rows = new long[_shards.Length];
        long previous = 0;
        for (int i = 0; i < _shards.Length; i++)
        {
            var shard = _shards[i];
            shards[i] = shard.Data;
            rows[i] = shard.LastRow - previous;
            previous = shard.LastRow;
            long bytes = checked(rows[i] * _width);
            foreach (var region in regions)
            {
                if (region.Base == IntPtr.Zero || (ulong)shard.Data.ToInt64() < (ulong)region.Base.ToInt64()) continue;
                long offset = shard.Data.ToInt64() - region.Base.ToInt64();
                if (offset > region.Length || bytes > region.Length - offset) continue;
                mappings[i] = region.Base;
                break;
            }
            if (mappings[i] == IntPtr.Zero)
            {
                reason = "a PLE shard is outside its file mapping";
                return null;
            }
        }
        return GgmlPleUvaTable.TryCreate(shards, mappings, rows, _fp8Values, out reason);
    }

    private (IntPtr Data, long Index) RowLocation(int id)
    {
        int low = 0, high = _shards.Length - 1;
        while (low < high)
        {
            int mid = (low + high) / 2;
            if (id < _shards[mid].LastRow) high = mid;
            else low = mid + 1;
        }
        long row = id - (low == 0 ? 0 : _shards[low - 1].LastRow);
        return (_shards[low].Data, row * _width);
    }

    private unsafe void CopyRow(int id, Span<float> destination)
    {
        var (address, index) = RowLocation(id);
        var data = (byte*)address;
        if (_type == GgmlTensorType.I8)
        {
            byte* source = data + index;
            for (int i = 0; i < _width; i++) destination[i] = _fp8Values[source[i]];
            return;
        }
        fixed (float* output = destination)
        {
            if (_type == GgmlTensorType.BF16)
                SafetensorsKernels.Bf16ToF32((ushort*)data + index, output, _width);
            else if (_type == GgmlTensorType.F16)
                SafetensorsKernels.F16ToF32((ushort*)data + index, output, _width);
            else
                new ReadOnlySpan<float>((float*)data + index, _width).CopyTo(destination);
        }
    }

    internal static float DecodeFp8(byte code)
    {
        int significand = code & 7;
        int exponent = (code >> 3) & 15;
        if (exponent == 15 && significand == 7) return float.NaN;
        float magnitude = exponent == 0 ? MathF.ScaleB(significand, -9)
            : MathF.ScaleB(1f + significand / 8f, exponent - 7);
        return (code & 128) == 0 ? magnitude : -magnitude;
    }
}
