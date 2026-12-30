// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    public abstract partial class StandardDecoderModel
    {
        /// <summary>The runtime's expert host on the tensor executors, one a stage of a layer split (its executor's layers, tiers and
        /// trades are its own), each made at its stage's first offloaded layer (null on the GGML backends, whose plugin runs its
        /// own host seams natively).</summary>
        private ModelExpertHost[] _expertHosts;

        /// <summary>
        /// Expert offload for every tensor executor (direct CUDA, MLX, the managed CPU), one implementation whatever the
        /// backend: an offloaded layer's routed experts stay in host memory (the GGUF mapping, read through the explicit
        /// SSD reader where it is registered), its tier's experts are kept on the executor's device, and the host computes
        /// the routes the tier does not hold with ggml's CPU kernels (the kernel, dot products and summation order of an
        /// offloaded GGML layer). A step wider than the host kernel takes - a prompt chunk - runs every route on the
        /// device, the experts outside the tier read in for it and dropped after.
        /// </summary>
        private sealed class ModelExpertHost : IGraphExpertHost
        {
            /// <summary>Rows one host call computes (TSGgml_HostExpertRows' bound): a wider step streams its experts.</summary>
            internal const int HostRowsPerCall = 16;

            private readonly StandardDecoderModel _m;
            private readonly bool _deviceIsHost;
            private readonly bool[][] _tier;
            private readonly int _from, _to;   // the layers served: the model's, or a stage's

            private readonly int _tailRank, _tailMaxCachedPercent;

            public ModelExpertHost(StandardDecoderModel model, bool deviceIsHost, int from, int to)
            {
                _m = model;
                (_from, _to) = (from, to);
                _deviceIsHost = deviceIsHost;
                _tier = new bool[model.Config.NumLayers][];
                _recent = new float[model.Config.NumLayers][];
                (_tailRank, _tailMaxCachedPercent) = model.RouteTailSkip;
            }

            /// <summary>Off where every expert is the device's or the layer's tier holds the switch's share of them (the
            /// misses are rare there, and the skip would only cost quality).</summary>
            public int TailSkipRank(int layer)
            {
                if (_deviceIsHost || _tailRank <= 0) return 0;
                if (_tier[layer] is { } held)
                {
                    int count = 0;
                    foreach (bool h in held) if (h) count++;
                    if (count * 100L >= (long)_tailMaxCachedPercent * held.Length) return 0;
                }
                return _tailRank;
            }

            public int MostHostExperts
            {
                get
                {
                    if (_deviceIsHost) return 0;
                    int most = 0;
                    for (int l = _from; l < _to; l++)
                    {
                        if (!_m.IsExpertLayerOffloaded(l)) continue;
                        int host = _m._numExperts;
                        if (_tier[l] is { } held)
                            foreach (bool h in held) if (h) host--;
                        most = Math.Max(most, host);
                    }
                    return most;
                }
            }

            /// <summary>Keep <paramref name="experts"/> of <paramref name="layer"/> on the executor's device.</summary>
            public void SetTier(int layer, int[] experts)
            {
                if (experts == null || experts.Length == 0) { _tier[layer] = null; return; }
                var held = new bool[_m._numExperts];
                foreach (int e in experts)
                    if (e >= 0 && e < held.Length) held[e] = true;
                _tier[layer] = held;
            }

            /// <summary>On an executor whose device is the host every expert is where the device reads it.</summary>
            public bool IsResident(int layer, int expert)
                => _deviceIsHost || (_tier[layer] is { } held && expert >= 0 && expert < held.Length && held[expert]);

            public bool StreamsStep(int layer, int rows)
            {
                bool stream = !_deviceIsHost && rows > HostRowsPerCall;
                if (stream) System.Threading.Interlocked.Increment(ref StreamedSteps);
                return stream;
            }

            /// <summary>Routes the host computed and steps whose experts were streamed (tests).</summary>
            internal long HostRoutes, StreamedSteps;

            public void Record(int layer, ReadOnlySpan<int> ids, float adaptWeight = 1f)
            {
                if (_m.TryGetLayerExperts(layer, out StackedExpertWeights gate, out _, out _))
                    GgmlBasicOps.MoeRoutingCount(gate.Data, _m._numExperts, ids);
                if (!_adapt || _tier[layer] == null) return;
                lock (_recentSync)
                {
                    float[] recent = _recent[layer] ??= new float[_m._numExperts];
                    foreach (int e in ids)
                        if (e >= 0 && e < recent.Length) recent[e] += adaptWeight;
                }
            }

            // ---- adaptive tiers: each tiered layer's decayed recent route counts (decode steps count one a route, a prompt
            // chunk's routes PromptAdaptRows rows' worth in all, as the Qwen3.8 engines weighed them).

            private readonly bool _adapt = Environment.GetEnvironmentVariable("TS_MOE_TIER_ADAPT") != "0";
            private readonly float[][] _recent;
            private readonly object _recentSync = new();

            /// <summary>A copy of <paramref name="layer"/>'s recent route counts, or null before its first recorded route
            /// (tests).</summary>
            internal float[] RecentForTests(int layer)
            {
                lock (_recentSync) return (float[])_recent[layer]?.Clone();
            }

            /// <summary>A prompt chunk's selections weigh as this many rows' worth of decode selections.</summary>
            internal const float PromptAdaptRows = 128f;

            /// <summary>
            /// What a round leaves of the recent counts: the Qwen3.8 engines' 0.75 (DecayAdaptCounts), with their round every
            /// four steps (the CUDA executor's AdaptEvery). A route then weighs half after about ten steps (after twelve at the
            /// 0.5 a round this had while the executor's rounds came every twelve steps).
            /// </summary>
            internal const float RoundDecay = 0.75f;

            /// <summary>Routes an expert outside the tier needs lately to trade in at all (the engines' BestTrade).</summary>
            internal const float MinTradeRoutes = 2f;

            private readonly List<int> _hot = new(), _cold = new();

            public IReadOnlyList<(int Layer, int Out, int In)> ProposeSwaps(int budget)
            {
                var trades = new List<(float Gain, int Layer, int Out, int In)>();
                if (!_adapt || budget <= 0) return Array.Empty<(int, int, int)>();
                lock (_recentSync)
                {
                    for (int l = 0; l < _tier.Length; l++)
                    {
                        bool[] held = _tier[l];
                        float[] recent = _recent[l];
                        if (held == null || recent == null) continue;
                        // The layer's hottest experts outside the tier against its coldest members, pairwise, while the hot one
                        // was routed more than twice as often and at least twice (the Qwen3.8 engines' trade: a prompt's
                        // fractional counts alone do not move an expert). Only experts hotter than twice the coldest member can
                        // pair, so one pass finds them and only they are sorted (sorting both whole lists cost 2-7 ms a round
                        // over 48 layers of 512 experts, on the decode thread).
                        float coldest = float.PositiveInfinity;
                        int members = 0;
                        for (int e = 0; e < held.Length; e++)
                            if (held[e])
                            {
                                members++;
                                if (recent[e] < coldest) coldest = recent[e];
                            }
                        float bar = 2f * coldest + 1f;
                        _hot.Clear();
                        for (int e = 0; e < held.Length; e++)
                            if (!held[e] && recent[e] > bar && recent[e] >= MinTradeRoutes) _hot.Add(e);
                        if (members > 0 && _hot.Count > 0)
                        {
                            _hot.Sort((a, b) => recent[b] != recent[a] ? recent[b].CompareTo(recent[a]) : a.CompareTo(b));
                            // The hot ones' partners: the as many coldest members, coldest first.
                            _cold.Clear();
                            for (int e = 0; e < held.Length; e++) if (held[e]) _cold.Add(e);
                            int need = Math.Min(_hot.Count, _cold.Count);
                            if (need * 8 >= _cold.Count)
                                _cold.Sort((a, b) => recent[a] != recent[b] ? recent[a].CompareTo(recent[b]) : a.CompareTo(b));
                            else
                                for (int i = 0; i < need; i++)
                                {
                                    // The few coldest by selection (a lower id first among equals, as the sort orders them).
                                    int best = i;
                                    for (int j = i + 1; j < _cold.Count; j++)
                                    {
                                        float rj = recent[_cold[j]], rb = recent[_cold[best]];
                                        if (rj < rb || (rj == rb && _cold[j] < _cold[best])) best = j;
                                    }
                                    (_cold[i], _cold[best]) = (_cold[best], _cold[i]);
                                }
                            for (int i = 0; i < Math.Min(_hot.Count, _cold.Count); i++)
                            {
                                float hot = recent[_hot[i]], cold = recent[_cold[i]];
                                if (hot <= 2f * cold + 1f) break;
                                trades.Add((hot - cold, l, _cold[i], _hot[i]));
                            }
                        }
                        // Decayed each round: recent routing outweighs old.
                        for (int e = 0; e < recent.Length; e++) recent[e] *= RoundDecay;
                    }
                }
                trades.Sort((a, b) => b.Gain.CompareTo(a.Gain));
                var result = new List<(int, int, int)>(Math.Min(budget, trades.Count));
                for (int i = 0; i < trades.Count && result.Count < budget; i++)
                    result.Add((trades[i].Layer, trades[i].Out, trades[i].In));
                return result;
            }

            public void CommitSwap(int layer, int outOf, int into)
            {
                if (_tier[layer] is not { } held) return;
                held[outOf] = false;
                held[into] = true;
                System.Threading.Interlocked.Increment(ref Swaps);
            }

            /// <summary>Trades adaptive tiers made (tests, telemetry).</summary>
            internal long Swaps;

            public unsafe bool Compute(int layer, ReadOnlySpan<float> x, ReadOnlySpan<int> ids, ReadOnlySpan<float> weights,
                ReadOnlySpan<byte> skip, int rows, Span<float> output)
            {
                if (!_m.TryGetLayerExperts(layer, out StackedExpertWeights gate, out StackedExpertWeights up, out StackedExpertWeights down))
                    return ComputeFused(layer, x, ids, weights, skip, rows, output);
                int hidden = (int)gate.PerExpertNe0, ff = (int)gate.PerExpertNe1, k = ids.Length / rows;
                long hostRoutes = 0;
                foreach (byte s in skip) if (s == 0) hostRoutes++;
                System.Threading.Interlocked.Add(ref HostRoutes, hostRoutes);
                // The packed copies where every route computed here has a place (the ids then index the places; a route the
                // device runs reads place 0, never computed): the same bytes, so the same sums. A route without one (an expert
                // traded into the tier while the step that rang for it was queued) reads every expert from the mapping.
                HostExpertCopies copies = Copies(layer);
                Span<int> places = copies != null ? stackalloc int[ids.Length] : default;
                for (int i = 0; copies != null && i < ids.Length; i++)
                {
                    places[i] = skip[i] != 0 ? 0 : copies.PlaceOf(ids[i]);
                    if (places[i] < 0) copies = null;
                }
                IntPtr gateBytes = copies?.Stack(0) ?? gate.Data, upBytes = copies?.Stack(1) ?? up.Data, downBytes = copies?.Stack(2) ?? down.Data;
                int stackExperts = copies?.Places ?? _m._numExperts;
                ReadOnlySpan<int> experts = copies != null ? places : ids;
                fixed (float* xp = x, wp = weights, op = output)
                fixed (int* ip = experts)
                fixed (byte* sp = skip)
                {
                    for (int r0 = 0; r0 < rows; r0 += HostRowsPerCall)
                    {
                        int n = Math.Min(HostRowsPerCall, rows - r0);
                        if (!GgmlBasicOps.HostExpertRows(gateBytes, upBytes, downBytes, gate.GgmlType, up.GgmlType, down.GgmlType,
                                stackExperts, hidden, ff, k, n, xp + (long)r0 * hidden, ip + (long)r0 * k, wp + (long)r0 * k,
                                sp + (long)r0 * k, op + (long)r0 * hidden))
                            return false;
                    }
                }
                return true;
            }

            /// <summary>A layer of fused [gate | up] experts (Gemma 4's <c>ffn_gate_up_exps</c>) at the family's activation
            /// (<see cref="StandardDecoderModel.HostExpertActivation"/>), read from the model's mapping.</summary>
            private unsafe bool ComputeFused(int layer, ReadOnlySpan<float> x, ReadOnlySpan<int> ids, ReadOnlySpan<float> weights,
                ReadOnlySpan<byte> skip, int rows, Span<float> output)
            {
                if (!_m._stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_gate_up_exps.weight", out StackedExpertWeights fused)
                    || !_m._stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_down_exps.weight", out StackedExpertWeights down))
                    return false;
                int hidden = (int)fused.PerExpertNe0, ff = (int)fused.PerExpertNe1 / 2, k = ids.Length / rows;
                long hostRoutes = 0;
                foreach (byte s in skip) if (s == 0) hostRoutes++;
                System.Threading.Interlocked.Add(ref HostRoutes, hostRoutes);
                fixed (float* xp = x, wp = weights, op = output)
                fixed (int* ip = ids)
                fixed (byte* sp = skip)
                {
                    for (int r0 = 0; r0 < rows; r0 += HostRowsPerCall)
                    {
                        int n = Math.Min(HostRowsPerCall, rows - r0);
                        if (!GgmlBasicOps.HostExpertRows(fused.Data, IntPtr.Zero, down.Data, fused.GgmlType, 0, down.GgmlType,
                                _m._numExperts, hidden, ff, k, n, xp + (long)r0 * hidden, ip + (long)r0 * k, wp + (long)r0 * k,
                                sp + (long)r0 * k, op + (long)r0 * hidden, _m.HostExpertActivation))
                            return false;
                    }
                }
                return true;
            }

            /// <summary>A layer of one-projection experts (Nemotron-H's and Mistral 5's <c>ffn_up_exps</c> and <c>ffn_down_exps</c>, no
            /// gate): relu(s up x)^2, bounded by <paramref name="limit"/> tanh(· / limit) before the square where that is above zero, then
            /// down, s each route's up scale (empty: 1), read from the model's mapping.</summary>
            public unsafe bool ComputeReluSquared(int layer, ReadOnlySpan<float> x, ReadOnlySpan<int> ids, ReadOnlySpan<float> weights,
                ReadOnlySpan<float> upScales, ReadOnlySpan<byte> skip, int rows, Span<float> output, float limit = 0f)
            {
                if (!_m._stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_up_exps.weight", out StackedExpertWeights up)
                    || !_m._stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_down_exps.weight", out StackedExpertWeights down))
                    return false;
                int hidden = (int)up.PerExpertNe0, ff = (int)up.PerExpertNe1, k = ids.Length / rows;
                if (!upScales.IsEmpty && upScales.Length != ids.Length) return false;
                long hostRoutes = 0;
                foreach (byte s in skip) if (s == 0) hostRoutes++;
                System.Threading.Interlocked.Add(ref HostRoutes, hostRoutes);
                bool scaled = !upScales.IsEmpty;
                fixed (float* xp = x, wp = weights, op = output, up0 = upScales)
                fixed (int* ip = ids)
                fixed (byte* sp = skip)
                {
                    for (int r0 = 0; r0 < rows; r0 += HostRowsPerCall)
                    {
                        int n = Math.Min(HostRowsPerCall, rows - r0);
                        if (!GgmlBasicOps.HostExpertRowsReluSquared(up.Data, down.Data, up.GgmlType, down.GgmlType, (int)up.NumExperts,
                                hidden, ff, k, n, xp + (long)r0 * hidden, ip + (long)r0 * k, wp + (long)r0 * k,
                                scaled ? up0 + (long)r0 * k : null, sp + (long)r0 * k, op + (long)r0 * hidden, limit))
                            return false;
                    }
                }
                return true;
            }

            /// <summary>Each layer's expert biases as host values (gate, up, down), read once.</summary>
            private readonly System.Collections.Concurrent.ConcurrentDictionary<int, float[][]> _oaiBiases = new();

            /// <summary>GPT-OSS's biased experts with the clamped SwiGLU, read from the model's mapping (the packed copies index
            /// places, the biases experts).</summary>
            public unsafe bool ComputeOai(int layer, ReadOnlySpan<float> x, ReadOnlySpan<int> ids, ReadOnlySpan<float> weights,
                ReadOnlySpan<byte> skip, int rows, Span<float> output, float alpha, float limit, bool downBias = true)
            {
                if (!_m.TryGetLayerExperts(layer, out StackedExpertWeights gate, out StackedExpertWeights up, out StackedExpertWeights down))
                    return false;
                float[][] b = _oaiBiases.GetOrAdd(layer, l => new[]
                {
                    _m.HostFloatsOf($"blk.{l}.ffn_gate_exps.bias"), _m.HostFloatsOf($"blk.{l}.ffn_up_exps.bias"), _m.HostFloatsOf($"blk.{l}.ffn_down_exps.bias"),
                });
                if (b[0] == null || b[1] == null || b[2] == null) return false;
                int hidden = (int)gate.PerExpertNe0, ff = (int)gate.PerExpertNe1, k = ids.Length / rows;
                long hostRoutes = 0;
                foreach (byte s in skip) if (s == 0) hostRoutes++;
                System.Threading.Interlocked.Add(ref HostRoutes, hostRoutes);
                fixed (float* xp = x, wp = weights, op = output, gb = b[0], ub = b[1], db = b[2])
                fixed (int* ip = ids)
                fixed (byte* sp = skip)
                {
                    // Rows the one-token decode kernel takes a call (no ggml backend is needed for them).
                    for (int r0 = 0; r0 < rows; r0 += HostRowsPerCall)
                    {
                        int n = Math.Min(HostRowsPerCall, rows - r0);
                        if (!GgmlBasicOps.HostExpertRowsOai(gate.Data, up.Data, down.Data, gate.GgmlType, up.GgmlType, down.GgmlType,
                                (int)gate.NumExperts, hidden, ff, k, n, xp + (long)r0 * hidden, ip + (long)r0 * k, wp + (long)r0 * k,
                                sp + (long)r0 * k, op + (long)r0 * hidden, gb, ub, downBias ? db : null, alpha, limit))
                            return false;
                    }
                }
                return true;
            }

            /// <summary>DeepSeek V4.1's clamped SwiGLU experts (separate gate and up stacks, no biases), read from the packed copies
            /// where every route computed here has a place, as <see cref="Compute"/> reads them, else from the model's mapping.
            /// Read from the mapping beside the copies, the host experts took a memory cgroup twice.</summary>
            public unsafe bool ComputeClamped(int layer, ReadOnlySpan<float> x, ReadOnlySpan<int> ids, ReadOnlySpan<float> weights,
                ReadOnlySpan<byte> skip, int rows, Span<float> output, float limit)
            {
                if (!(limit > 0f)
                    || !_m.TryGetLayerExperts(layer, out StackedExpertWeights gate, out StackedExpertWeights up, out StackedExpertWeights down))
                    return false;
                int hidden = (int)gate.PerExpertNe0, ff = (int)gate.PerExpertNe1, k = ids.Length / rows;
                long hostRoutes = 0;
                foreach (byte s in skip) if (s == 0) hostRoutes++;
                System.Threading.Interlocked.Add(ref HostRoutes, hostRoutes);
                HostExpertCopies copies = Copies(layer);
                Span<int> places = copies != null ? stackalloc int[ids.Length] : default;
                for (int i = 0; copies != null && i < ids.Length; i++)
                {
                    places[i] = skip[i] != 0 ? 0 : copies.PlaceOf(ids[i]);
                    if (places[i] < 0) copies = null;
                }
                IntPtr gateBytes = copies?.Stack(0) ?? gate.Data, upBytes = copies?.Stack(1) ?? up.Data, downBytes = copies?.Stack(2) ?? down.Data;
                int stackExperts = copies?.Places ?? (int)gate.NumExperts;
                fixed (float* xp = x, wp = weights, op = output)
                fixed (int* ip = copies != null ? places : ids)
                fixed (byte* sp = skip)
                {
                    for (int r0 = 0; r0 < rows; r0 += HostRowsPerCall)
                    {
                        int n = Math.Min(HostRowsPerCall, rows - r0);
                        if (!GgmlBasicOps.HostExpertRowsClamped(gateBytes, upBytes, downBytes, gate.GgmlType, up.GgmlType, down.GgmlType,
                                stackExperts, hidden, ff, k, n, xp + (long)r0 * hidden, ip + (long)r0 * k, wp + (long)r0 * k,
                                sp + (long)r0 * k, op + (long)r0 * hidden, limit))
                            return false;
                    }
                }
                return true;
            }

            /// <summary>The layer's packed host experts (<see cref="StandardDecoderModel.TryPackHostExperts"/>), or null.</summary>
            public HostExpertCopies Copies(int layer) => _m._hostCopies is { } all && (uint)layer < (uint)all.Length ? all[layer] : null;

            /// <summary>The model's files read with explicit parallel reads into the executor's staging (<see cref="TensorSharp.Runtime.GgufFile.TryCopyMappedRanges"/>);
            /// false where a source is in none of its views.</summary>
            public bool ReadMapped(IReadOnlyList<(IntPtr Source, long Bytes, IntPtr Destination)> reads)
            {
                try { return _m._gguf is { } gguf && gguf.TryCopyMappedRanges(reads, ConveyorReaders); }
                catch (System.IO.IOException) { return false; }
            }

            /// <summary>Reads a conveyor keeps in flight: Magnitude's pread pool (16) and the A40 VM's NVMe knee (4 MB reads on 16
            /// threads 11.3 GB/s cold, ioprobe in dsv41-gaps-report.md).</summary>
            private const int ConveyorReaders = 16;
        }

        /// <summary>The route-tail skip's rank (0 off) and the tier share past which a layer computes every route
        /// (TS_MOE_ROUTE_TAIL_SKIP, default 7; TS_MOE_TAIL_SKIP_MAX_CACHED, default 90 percent): the switches ggml's tiers
        /// read. Tests that compare exact sums pass their own.</summary>
        private (int Rank, int MaxCachedPercent) RouteTailSkip
        {
            get
            {
                if (RouteTailSkipForTests is { } fixedSkip) return fixedSkip;
                static int Env(string name, int fallback)
                    => int.TryParse(Environment.GetEnvironmentVariable(name), out int v) ? v : fallback;
                return (Math.Max(0, Env("TS_MOE_ROUTE_TAIL_SKIP", 7)), Math.Clamp(Env("TS_MOE_TAIL_SKIP_MAX_CACHED", 90), 0, 100));
            }
        }

        /// <summary>Test seam: the route-tail skip this model's expert host applies (set before the first offloaded step).</summary>
        internal (int Rank, int MaxCachedPercent)? RouteTailSkipForTests { get; set; }

        /// <summary>The executor the model's graphs run on (a test sets a backend executor's own thresholds).</summary>
        internal TensorSharp.Graph.IGraphExecutor GraphExecutorForTests => GraphExecutor;

        /// <summary>An F32 weight's values on the host (null when the model holds none of that name).</summary>
        private float[] HostFloatsOf(string name)
            => _weights.TryGetValue(name, out Tensor t) ? t.GetElementsAsFloat(checked((int)t.ElementCount())) : null;

        /// <summary>The routed experts' activation where the host computes them (<see cref="GraphOp.MoeHostExperts"/>): 0 silu(gate) * up
        /// (the default), 2 gelu_tanh(gate) * up (Gemma 4), 5 relu(limit tanh(up / limit))^2 (Mistral 5).</summary>
        private protected virtual int HostExpertActivation => 0;

        /// <summary>The expert host of an offloaded <paramref name="layer"/> on a tensor executor, or null (a resident layer,
        /// or the GGML backends).</summary>
        private ModelExpertHost HostFor(int layer)
        {
            // (A family-block drafter's stages, past the stack's layers, keep their experts on the device.)
            if (IsGgmlBackend || !_anyMoe || layer >= _moeLayer.Length || !_moeLayer[layer] || !IsExpertLayerOffloaded(layer)) return null;
            int stage = _mesh is { Stages: > 1 } ? _mesh.StageOf(layer) : 0;
            _expertHosts ??= new ModelExpertHost[Math.Max(1, _mesh?.Stages ?? 1)];
            if (_expertHosts[stage] is not { } host)
            {
                (int from, int to) = _expertHosts.Length > 1 ? StageLayers(stage) : (0, Config.NumLayers);
                host = _expertHosts[stage] = new ModelExpertHost(this, deviceIsHost: _backend == BackendType.Cpu, from, to);
                // An executor that records host experts waits for them inside its steps: the team is sized for that.
                if (_backend != BackendType.Cpu && GraphExecutor?.Capabilities.RecordsHostExperts == true)
                    MoeCpuOffloadConfig.SizeTeamForDoorbell();
                // The planned tiers (TryPlanTensorExecutorTiers), resident since the preload.
                for (int l = from; _placedTierExperts != null && l < to; l++)
                    host.SetTier(l, _placedTierExperts[l]);
            }
            return host;
        }

        /// <summary>Routes the expert host computed on the host, and steps it streamed to the device (tests).</summary>
        internal (long HostRoutes, long StreamedSteps) ExpertHostCountsForTests
            => _expertHosts == null ? (0, 0) : (_expertHosts.Sum(h => h?.HostRoutes ?? 0), _expertHosts.Sum(h => h?.StreamedSteps ?? 0));

        /// <summary>The expert host of <paramref name="layer"/> (tests).</summary>
        internal IGraphExpertHost ExpertHostForTests(int layer) => HostFor(layer);

        /// <summary>The adaptive tier's recent route counts of a tiered <paramref name="layer"/> as its expert host holds them
        /// (a copy), or null before any (tests).</summary>
        internal float[] ExpertRecentRoutesForTests(int layer) => (HostFor(layer) as ModelExpertHost)?.RecentForTests(layer);

        /// <summary>Test seam: keep <paramref name="experts"/> of <paramref name="layer"/> in the executor's tier.</summary>
        internal void SetExpertTierForTests(int layer, int[] experts) => (HostFor(layer) ?? throw new InvalidOperationException(
            $"layer {layer} is not an offloaded layer on a tensor executor")).SetTier(layer, experts);

        /// <summary>A layer's stacked experts as the graph reads them, carrying the model's expert host.</summary>
        private sealed class HostedExpertSet : IGraphHostedExperts
        {
            private readonly StackedExpertWeights _w;
            private readonly QuantizedWeight[] _members;

            public HostedExpertSet(StackedExpertWeights w, QuantizedWeight[] members, IGraphExpertHost host)
            {
                _w = w;
                _members = members;
                Host = host;
            }

            public IGraphExpertHost Host { get; }
            public int Format => _w.GgmlType;
            public long Ne0 => _w.PerExpertNe0;
            public long Ne1 => _w.PerExpertNe1;
            public long Ne2 => _w.NumExperts;
            public IntPtr Data => _w.Data;
            public IntPtr CacheKey => _w.CacheKey;
            public long Bytes => _w.TotalRawBytes;

            public IGraphWeight Expert(int index) => _members[index]
                ?? throw new NotSupportedException($"expert {index} has no member weight");
        }
    }
}
