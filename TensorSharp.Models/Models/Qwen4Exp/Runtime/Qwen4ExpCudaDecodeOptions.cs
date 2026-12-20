// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Concurrent;

namespace TensorSharp.Models;

/// <summary>
/// The qwen4exp one-row decode layouts on ggml_cuda. Three are on by default (<see cref="DefaultOn"/>: on unless the variable
/// is <c>0</c>); <see cref="GdnC1Batch"/> stays opt-in (<c>1</c>). The native graph builder reads <see cref="GdnQ5Matvec"/>
/// and <see cref="GdnC1Batch"/> the same way (<c>qwen4_cuda_decode_option</c> in ggml_ops_graph_builder.cpp). None of them
/// does anything on another backend or family:
/// <list type="bullet">
/// <item><see cref="PackedHcDecode"/>: a hyper-connection's adjacent Q8_0 down and inject rows as one binding, one product
/// at a decode row.</item>
/// <item><see cref="PackedGdnDecode"/>: a Gated DeltaNet layer's adjacent Q5_K QKV/gate and Q8_0 beta/alpha projections as
/// one binding each, where the file stores each pair in that order.</item>
/// <item><see cref="GdnQ5Matvec"/>: those two products from one shared Q8_1 activation (the kernel serves cc 12.0 only;
/// elsewhere the two products run as before).</item>
/// <item><see cref="GdnC1Batch"/>: a lone sequence's decode convolutions and scans as one dispatch each. Opt-in: on an RTX
/// 4090 it raised decode 5%, but with it on a 14.5K prompt prefilled 13% slower and steps beside four requests at once were
/// refused compute memory on the 24 GB card, each in 5 of 6 launches (0 of 6 without).</item>
/// </list>
/// </summary>
internal static class Qwen4ExpCudaDecodeOptions
{
    internal const string PackedHcDecode = "TS_Q4E_CUDA_PACKED_HC_DECODE";
    internal const string PackedGdnDecode = "TS_Q4E_CUDA_PACKED_GDN_DECODE";
    internal const string GdnQ5Matvec = "TS_Q4E_CUDA_GDN_Q5_MATVEC";
    internal const string GdnC1Batch = "TS_Q4E_CUDA_GDN_C1_BATCH";

    /// <summary>On unless the variable is 0.</summary>
    internal static readonly string[] DefaultOn = [PackedHcDecode, PackedGdnDecode, GdnQ5Matvec];

    internal static readonly string[] All = [PackedHcDecode, PackedGdnDecode, GdnQ5Matvec, GdnC1Batch];

    private static readonly ConcurrentDictionary<string, string> s_warned = new(StringComparer.Ordinal);

    internal static bool IsDefaultOn(string name) => Array.IndexOf(DefaultOn, name) >= 0;

    /// <summary>The variable's setting: <c>1</c> on, <c>0</c> off, unset or empty the default (<see cref="DefaultOn"/>); any
    /// other value warns once and keeps the default.</summary>
    internal static bool IsOn(string name) => Parse(name, Environment.GetEnvironmentVariable(name));

    internal static bool Parse(string name, string? value)
    {
        bool fallback = IsDefaultOn(name);
        if (string.IsNullOrEmpty(value)) return fallback;
        if (value == "1") return true;
        if (value == "0") return false;
        if (s_warned.TryAdd(name, value))
            Console.Error.WriteLine($"[qwen4exp] WARNING: {name}={value} is not 0 or 1; it stays {(fallback ? "on" : "off")} " +
                $"(the default). Set {name}={(fallback ? 0 : 1)} to turn it {(fallback ? "off" : "on")}.");
        return fallback;
    }
}
