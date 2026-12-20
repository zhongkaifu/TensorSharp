// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Concurrent;

namespace TensorSharp.Models;

/// <summary>
/// The qwen4exp one-row decode layouts on ggml_cuda that are on by default. Each one is on unless its variable is <c>0</c>,
/// the native graph builder reads <see cref="GdnQ5Matvec"/> and <see cref="GdnC1Batch"/> the same way
/// (<c>qwen4_cuda_decode_option</c> in ggml_ops_graph_builder.cpp), and they do nothing on any other backend or family:
/// <list type="bullet">
/// <item><see cref="PackedHcDecode"/>: a hyper-connection's adjacent Q8_0 down and inject rows as one binding, one product
/// at a decode row.</item>
/// <item><see cref="PackedGdnDecode"/>: a Gated DeltaNet layer's adjacent Q5_K QKV/gate and Q8_0 beta/alpha projections as
/// one binding each.</item>
/// <item><see cref="GdnQ5Matvec"/>: those two products from one shared Q8_1 activation (the kernel serves cc 12.0 only;
/// elsewhere the two products run as before).</item>
/// <item><see cref="GdnC1Batch"/>: a lone sequence's decode convolutions and scans as one dispatch each.</item>
/// </list>
/// Measured (RTX A5000, Qwen4-35B-A3B UD-Q4_K_M, every expert resident): decode 105.7 tok/s with the four on against
/// 96.2-98.1 off, prefill flat, greedy text byte-identical.
/// </summary>
internal static class Qwen4ExpCudaDecodeOptions
{
    internal const string PackedHcDecode = "TS_Q4E_CUDA_PACKED_HC_DECODE";
    internal const string PackedGdnDecode = "TS_Q4E_CUDA_PACKED_GDN_DECODE";
    internal const string GdnQ5Matvec = "TS_Q4E_CUDA_GDN_Q5_MATVEC";
    internal const string GdnC1Batch = "TS_Q4E_CUDA_GDN_C1_BATCH";

    internal static readonly string[] All = [PackedHcDecode, PackedGdnDecode, GdnQ5Matvec, GdnC1Batch];

    private static readonly ConcurrentDictionary<string, string> s_warned = new(StringComparer.Ordinal);

    /// <summary>On unless the variable is <c>0</c>: unset, empty or <c>1</c> is on; any other value warns once and keeps
    /// the default.</summary>
    internal static bool IsOn(string name) => Parse(name, Environment.GetEnvironmentVariable(name));

    internal static bool Parse(string name, string? value)
    {
        if (string.IsNullOrEmpty(value) || value == "1") return true;
        if (value == "0") return false;
        if (s_warned.TryAdd(name, value))
            Console.Error.WriteLine($"[qwen4exp] WARNING: {name}={value} is not 0 or 1; it stays on (the default). " +
                $"Set {name}=0 to turn it off.");
        return true;
    }
}
