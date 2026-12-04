// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;

namespace TensorSharp.Runtime;

public partial class GgufFile
{
    /// <summary>
    /// llama.cpp's converter stores some projections that read the same input as ONE matrix, the rows of the parts
    /// one after the other (gguf-py MODEL_TENSOR.ATTN_QKV_GATE, SSM_BETA_ALPHA_CAT, HC_ATTN_DOWN_INJECT,
    /// HC_FFN_DOWN_INJECT; conversion/qwen.py and qwen4exp.py since llama.cpp #31028 / #32102):
    /// <list type="bullet">
    /// <item><c>attn_qkv_gate</c> = [attn_qkv | attn_gate] (Gated DeltaNet; the gate is <c>ssm.inner_size</c> rows),</item>
    /// <item><c>ssm_beta_alpha</c> = [ssm_beta | ssm_alpha] (one row per value head each, <c>ssm.time_step_rank</c>),</item>
    /// <item><c>hc_attn_down_inject</c> / <c>hc_ffn_down_inject</c> = [hc_*_down | hc_*_inject] (the inject is
    /// <c>hyper_connection.count</c> rows).</item>
    /// </list>
    /// A row of a quantized matrix is whole blocks, so each part is a contiguous byte range of the merged tensor:
    /// this registers each part under its own name, at its offset inside the merged one (no bytes are copied, the
    /// parts read the same file and mapping), and drops the merged name. Readers that know only the separate
    /// tensors (and the ones that pack them again, such as the runtime's Gated DeltaNet in-projection) then load
    /// either layout. Returns the number of merged tensors split.
    /// </summary>
    public int SplitMergedProjections()
    {
        string arch = GetString("general.architecture");
        if (string.IsNullOrEmpty(arch)) return 0;
        uint inner = GetUint32($"{arch}.ssm.inner_size");
        uint valueHeads = GetUint32($"{arch}.ssm.time_step_rank");
        uint streams = GetUint32($"{arch}.hyper_connection.count");
        var merged = new List<(string Name, string First, string Second, ulong SecondRows)>();
        foreach (string name in Tensors.Keys)
        {
            if (!name.StartsWith("blk.", StringComparison.Ordinal)) continue;
            if (name.EndsWith(".attn_qkv_gate.weight", StringComparison.Ordinal) && inner > 0)
                merged.Add((name, Replace(name, "attn_qkv_gate", "attn_qkv"), Replace(name, "attn_qkv_gate", "attn_gate"), inner));
            else if (name.EndsWith(".ssm_beta_alpha.weight", StringComparison.Ordinal) && valueHeads > 0)
                merged.Add((name, Replace(name, "ssm_beta_alpha", "ssm_beta"), Replace(name, "ssm_beta_alpha", "ssm_alpha"), valueHeads));
            else if (name.EndsWith("_down_inject.weight", StringComparison.Ordinal) && streams > 0)
                merged.Add((name, Replace(name, "_down_inject", "_down"), Replace(name, "_down_inject", "_inject"), streams));
        }
        int split = 0;
        foreach (var (name, first, second, secondRows) in merged)
        {
            GgufTensorInfo info = Tensors[name];
            if (info.Shape.Length != 2 || info.Shape[1] <= secondRows || Tensors.ContainsKey(first) || Tensors.ContainsKey(second))
                throw new InvalidDataException(
                    $"GGUF tensor '{name}' [{string.Join(", ", info.Shape)}] cannot be split into {first} and {second} ({secondRows} rows).");
            ulong rows = info.Shape[1], firstRows = rows - secondRows;
            ulong rowBytes = (ulong)GetRowByteCount(info.Type, (long)info.Shape[0]);
            Tensors.Remove(name);
            Register(first, info, firstRows, info.Offset);
            Register(second, info, secondRows, info.Offset + firstRows * rowBytes);
            if (_tensorOwner.Remove(name, out GgufFile owner))
            {
                _tensorOwner[first] = owner;
                _tensorOwner[second] = owner;
            }
            split++;
        }
        return split;

        static string Replace(string name, string from, string to)
        {
            int at = name.LastIndexOf(from, StringComparison.Ordinal);
            return name[..at] + to + name[(at + from.Length)..];
        }

        void Register(string part, GgufTensorInfo source, ulong rows, ulong offset)
            => Tensors[part] = new GgufTensorInfo { Name = part, Shape = new[] { source.Shape[0], rows }, Type = source.Type, Offset = offset };
    }

    /// <summary>Bytes of one row of <paramref name="ne0"/> elements of <paramref name="type"/> (whole blocks).</summary>
    private static long GetRowByteCount(GgmlTensorType type, long ne0)
    {
        long block = GetBlockSize(type);
        if (block <= 0 || ne0 % block != 0)
            throw new InvalidDataException($"A {type} row of {ne0} elements is not whole blocks of {block}.");
        return ne0 / block * GetTypeSize(type);
    }
}
