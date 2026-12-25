// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Graph;

namespace TensorSharp.GGML
{
    /// <summary>
    /// The routes a wide-token program's products and attentions take on ggml_cuda (the DiT offload,
    /// ggml_ops_dit_offload.cpp; native <c>TSGgml_GraphWideTokenRoutes</c>), as the family that emits it measured them. A
    /// program without them takes MiniMax-H3's: Q4_K and BF16 weights' products of at least TS_H3_CUBLAS_MIN_ROWS (1024) rows
    /// on cuBLAS BF16, and cuDNN for attentions whose queries are contiguous. Only ggml_cuda reads them; the other GGML
    /// backends hold them unused.
    /// </summary>
    /// <param name="MinRows">A product takes the cuBLAS BF16 route from this many rows (positive).</param>
    /// <param name="Q6K">Q6_K weights take it as well as Q4_K.</param>
    /// <param name="StridedAttention">cuDNN's attention also takes queries that are a strided view (a permutation of [D, H, S]).</param>
    /// <param name="FloatWeightsOnGgml">BF16 weights keep ggml's own products.</param>
    /// <param name="Q5K">Q5_K weights take it too (the tensors a Q5_K_S or Q4_K_M file keeps at five bits).</param>
    public sealed record GgmlWideTokenRoutes(long MinRows, bool Q6K, bool StridedAttention, bool FloatWeightsOnGgml, bool Q5K = false)
    {
        /// <summary>The flag word <c>TSGgml_GraphWideTokenRoutes</c> reads: bit 0 Q6_K, bit 1 strided queries on cuDNN, bit 2
        /// BF16 weights on ggml's products, bit 3 Q5_K.</summary>
        public int Flags => (Q6K ? 1 : 0) | (StridedAttention ? 2 : 0) | (FloatWeightsOnGgml ? 4 : 0) | (Q5K ? 8 : 0);
    }

    /// <summary>
    /// The GGML backend's lowering policy for wide-token programs (D07): the IR carries a family's measured tuning only as a
    /// key (<see cref="GraphProgram.WideTokenProfile"/>), and this maps the key to the native routes. A family registers its
    /// routes here, through the GGML backend, when its profile is first made (its static initializer), so no program can carry
    /// the profile before its routes exist. A program whose profile has no registration, or that carries none (MiniMax-H3,
    /// MiniMax-H3-Image, LTX-2.5), is marked wide alone and takes the offload's defaults.
    /// <para>
    /// A profile lowers one way for the life of the process: registering it again with other routes, registering a profile
    /// after a program carrying it was lowered without routes, or registering one whose key another registered profile already
    /// has, is refused. A program's signature carries the profile's key, so two programs that share a signature (and so a
    /// cached plan) lower alike, and a plan cached by signature is the plan a fresh compile would make.
    /// </para>
    /// <para>
    /// The policy chooses kernels, not numerics the program declares: it sees the profile alone, never the program's
    /// entries, so an op's declared accumulation precision (MulMat's and FlashAttnExt's <c>AccPrecision</c> slots) reaches
    /// the native builder as the program states it, routes or none.
    /// </para>
    /// </summary>
    public static class GgmlWideTokenLowering
    {
        private static readonly object s_lock = new();
        private static readonly Dictionary<string, GgmlWideTokenRoutes> s_routes = new(StringComparer.Ordinal);
        private static readonly Dictionary<long, string> s_keys = new();
        // Profiles a program carried while they had no routes: registering one now would change how that signature lowers.
        private static readonly HashSet<string> s_loweredWithout = new(StringComparer.Ordinal);

        /// <summary>Registers <paramref name="routes"/> as how <paramref name="profile"/>'s programs lower on the GGML backends
        /// (ggml_cuda reads them), and returns the profile. Registering the same routes again is a no-op.</summary>
        public static GraphWideTokenProfile Register(GraphWideTokenProfile profile, GgmlWideTokenRoutes routes)
        {
            ArgumentNullException.ThrowIfNull(profile);
            ArgumentNullException.ThrowIfNull(routes);
            if (routes.MinRows <= 0)
                throw new ArgumentOutOfRangeException(nameof(routes), "A wide-token route starts at a positive row count.");
            lock (s_lock)
            {
                if (s_routes.TryGetValue(profile.Name, out GgmlWideTokenRoutes registered))
                {
                    if (registered == routes) return profile;
                    throw new InvalidOperationException(
                        $"Wide-token profile '{profile.Name}' already lowers to {registered} on the GGML backends; a profile lowers one way.");
                }
                if (s_loweredWithout.Contains(profile.Name))
                    throw new InvalidOperationException(
                        $"Wide-token profile '{profile.Name}' was lowered without routes already; register it before any program carries it.");
                if (s_keys.TryGetValue(profile.Key, out string other))
                    throw new InvalidOperationException(
                        $"Wide-token profiles '{other}' and '{profile.Name}' share a signature key; rename one.");
                s_routes[profile.Name] = routes;
                s_keys[profile.Key] = profile.Name;
                return profile;
            }
        }

        /// <summary>The routes <paramref name="profile"/> lowers to on the GGML backends, or null (no profile, or none
        /// registered: the offload's defaults).</summary>
        public static GgmlWideTokenRoutes RoutesFor(GraphWideTokenProfile profile)
        {
            if (profile == null) return null;
            lock (s_lock)
            {
                if (s_routes.TryGetValue(profile.Name, out GgmlWideTokenRoutes routes)) return routes;
                s_loweredWithout.Add(profile.Name);
                return null;
            }
        }

        /// <summary>The routes <paramref name="program"/> lowers to: those of its profile when it is a wide-token program,
        /// else null.</summary>
        public static GgmlWideTokenRoutes Lower(GraphProgram program)
        {
            ArgumentNullException.ThrowIfNull(program);
            return program.WideTokenProducts ? RoutesFor(program.WideTokenProfile) : null;
        }
    }
}
