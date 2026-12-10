// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Graph
{
    /// <summary>The arithmetic of a diffusion model's wide weight products on <c>ggml_cuda</c> (MiniMax-H3-Image, MiniMax-H3
    /// video and Qwen-Image 2.1, where their projections take cuBLAS) and <c>ggml_metal</c> (the same models' DiT products in
    /// their WideTokenProducts programs, on an M5-class GPU).</summary>
    public enum DiffusionProductsPath
    {
        /// <summary><c>bf16</c>: the products as the backend runs them (BF16 weights and Q4_K projections on cuBLAS BF16, the
        /// VAE's F16 projections on cuBLAS F16, other quantizations on ggml's kernels). The default.</summary>
        Bf16,

        /// <summary><c>int8</c>: the DiT's wide projections on int8 matrix units, each weight row and each token rounded to
        /// 8 bits against its own peak, exact int32 sums, F32 result: cuBLASLt's int8 tensor cores on ggml_cuda, the Metal 4
        /// tensor API on ggml_metal (an M5-class GPU; Q4_K, Q5_K, Q6_K, Q8_0 and BF16 weights). Faster, and it changes the
        /// output.</summary>
        Int8,

        /// <summary><c>int8-all</c>: <see cref="Int8"/> plus the VAE decoders' F16 projections (MiniMax-H3's video VAE and
        /// MiniMax-H3-Image's), whose int8 rows stay on the device between tiles. On ggml_metal the VAE runs as stored.</summary>
        Int8All,
    }

    /// <summary>
    /// The process-wide diffusion products choice (design D4, docs/design/diffusion-runtime.md):
    /// <c>--diffusion-products &lt;bf16|int8|int8-all&gt;</c> on the CLI and the server, the <c>diffusion-products</c> key of a
    /// <c>--config</c> file. The hosts publish it as <see cref="EnvironmentVariable"/>, which the native CUDA products read
    /// (tsg_cuda_q4k_gemm.cu, tsg_metal_w8a8.mm); the flag wins over an inherited value. It replaces <c>TS_H3_INT8_MATMUL</c>
    /// (<c>1</c> is <c>int8</c>, <c>all</c> is <c>int8-all</c>), which is refused by name (RemovedCliFlags). The int8 routes are
    /// ggml_cuda's and ggml_metal's: elsewhere the products run as stored, as the earlier variable's did, and the hosts say so
    /// once.
    /// <para>It is a process-scope setting (D04, <see cref="ProcessSettings"/>): the native library reads the variable once,
    /// at its first wide product, and keeps that value for the process. A host that publishes its flag claims it
    /// (<see cref="Claim"/>), and every diffusion load on ggml_cuda claims the value the native library will run
    /// (<see cref="NativeChoice"/>), so a later load that finds another value is told who took the first one instead of
    /// silently running it.</para>
    /// <para>On ggml_metal (tsg_metal_w8a8.mm) the route runs where the Metal 4 tensor API does (an M5-class GPU); elsewhere
    /// the native library says once that the products run as stored. Measured on an M5 Pro, MiniMax-H3-Image's wide products
    /// run at 59-61 TOPS on it, against 20-24 TFLOP/s for ggml-metal's Q4_K, Q6_K and Q8_0 products
    /// (docs/models/minimax-h3-image.md).</para>
    /// </summary>
    public static class DiffusionProductsConfig
    {
        /// <summary>The flag both hosts accept (a config file's <c>diffusion-products</c> key).</summary>
        public const string Flag = "--diffusion-products";

        /// <summary>The environment variable the flag sets and the native products read.</summary>
        public const string EnvironmentVariable = "TS_DIFFUSION_PRODUCTS";

        /// <summary>The products when nothing is chosen.</summary>
        public const DiffusionProductsPath Default = DiffusionProductsPath.Bf16;

        /// <summary>The accepted values, in <see cref="DiffusionProductsPath"/> order (one spelling each).</summary>
        public static readonly string[] Values = { "bf16", "int8", "int8-all" };

        /// <summary>The value's name as the flag and the variable spell it.</summary>
        public static string Name(DiffusionProductsPath path) => Values[(int)path];

        /// <summary>Parses one of <see cref="Values"/> (case-insensitive, surrounding blanks ignored).</summary>
        public static bool TryParse(string value, out DiffusionProductsPath path)
        {
            path = Default;
            if (string.IsNullOrWhiteSpace(value)) return false;
            string trimmed = value.Trim();
            for (int i = 0; i < Values.Length; i++)
                if (string.Equals(trimmed, Values[i], StringComparison.OrdinalIgnoreCase))
                {
                    path = (DiffusionProductsPath)i;
                    return true;
                }
            return false;
        }

        /// <summary>The error for a value that is not one of <see cref="Values"/>, naming where it came from.</summary>
        public static string InvalidValueMessage(string source, string value)
            => $"Unknown {source} value '{value}'. Valid: {string.Join(", ", Values)} (default: bf16).";

        /// <summary>The chosen products: <see cref="EnvironmentVariable"/> (which the hosts' flag sets) when present, else null
        /// (nothing chosen: <see cref="Default"/>). A value that is not one of <see cref="Values"/> throws
        /// <see cref="ArgumentException"/>: a deployment that asked for a route must not run another one without a word.</summary>
        public static DiffusionProductsPath? FromEnvironment() => FromValue(Environment.GetEnvironmentVariable(EnvironmentVariable));

        /// <summary><see cref="FromEnvironment"/> for a given variable value (tests read it without the process environment).</summary>
        public static DiffusionProductsPath? FromValue(string? value)
        {
            if (string.IsNullOrWhiteSpace(value)) return null;
            if (!TryParse(value, out DiffusionProductsPath path))
                throw new ArgumentException(InvalidValueMessage(EnvironmentVariable, value));
            return path;
        }

        /// <summary>The <see cref="ProcessSettings"/> name of the choice (the variable the native library latches).</summary>
        public const string ProcessSetting = EnvironmentVariable;

        /// <summary>The products the native library runs for <paramref name="value"/> (the variable as its C runtime sees it):
        /// <c>int8</c> and <c>int8-all</c> spelled exactly, in any letter case; anything else (unset included) is bf16.</summary>
        public static DiffusionProductsPath NativeChoice(string value)
        {
            if (string.Equals(value, Values[(int)DiffusionProductsPath.Int8], StringComparison.OrdinalIgnoreCase))
                return DiffusionProductsPath.Int8;
            if (string.Equals(value, Values[(int)DiffusionProductsPath.Int8All], StringComparison.OrdinalIgnoreCase))
                return DiffusionProductsPath.Int8All;
            return DiffusionProductsPath.Bf16;
        }

        /// <summary>Claims <paramref name="path"/> (null: <see cref="Default"/>) for the process on behalf of
        /// <paramref name="owner"/>; throws <see cref="ProcessSettingConflictException"/>, naming the first owner, when the
        /// process already took another value.</summary>
        public static void Claim(DiffusionProductsPath? path, string owner) =>
            ProcessSettings.Claim(ProcessSetting, Name(path ?? Default), owner);

        /// <summary><see cref="Claim"/> that returns the conflict (the first value stays in force) instead of throwing it.</summary>
        public static bool TryClaim(DiffusionProductsPath? path, string owner, [System.Diagnostics.CodeAnalysis.NotNullWhen(false)] out ProcessSettingConflictException? conflict) =>
            ProcessSettings.TryClaim(ProcessSetting, Name(path ?? Default), owner, out conflict);

        /// <summary>Whether a backend has an int8 route for the DiT's products (ggml_cuda, ggml_metal).</summary>
        public static bool HasInt8Route(string backend) =>
            string.Equals(backend, "ggml_cuda", StringComparison.OrdinalIgnoreCase)
            || string.Equals(backend, "ggml_metal", StringComparison.OrdinalIgnoreCase);

        /// <summary>The line a host prints when an int8 route was chosen for a backend that has none (null when it applies):
        /// the products then run as stored, as they did with <c>TS_H3_INT8_MATMUL</c>. On ggml_metal, <c>int8-all</c>'s VAE
        /// part is ggml_cuda's only (the DiT's products take int8 there), and a GPU without the Metal 4 tensor API is reported
        /// by the native library when the first product would run.</summary>
        public static string? IgnoredOn(DiffusionProductsPath? chosen, string backend)
        {
            if (chosen is not ({ } path) || path == DiffusionProductsPath.Bf16) return null;
            if (string.Equals(backend, "ggml_cuda", StringComparison.OrdinalIgnoreCase)) return null;
            if (string.Equals(backend, "ggml_metal", StringComparison.OrdinalIgnoreCase))
                return path == DiffusionProductsPath.Int8All
                    ? $"WARNING: {Flag} {Name(path)}: on {backend} the DiT's products take int8 and the VAE decoders' " +
                      "projections run as stored (their int8 route is ggml_cuda's)."
                    : null;
            return $"WARNING: {Flag} {Name(path)} takes effect on --backend ggml_cuda and ggml_metal only; on {backend} a " +
                   "diffusion model's products run as stored (bf16).";
        }
    }
}
