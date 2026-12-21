// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Grouped-query attention on ggml_metal (tsg_metal_gqa_attn.mm): softmax(Q K^T * scale + mask) V over an F16 cache, where
// several query heads share a key/value head. ggml-metal's tensor-API attention gives every query head its own threadgroups,
// 32 of its tokens each, and every one of them reads the whole cache: at 16 query heads a key/value head (Muse-Glimmer) the
// same keys and values stream 16 times a tile of tokens, and an attention over a long cache takes as long as the memory needs
// to deliver them. Its few-query kernel, which a verify window gets, reads them once a query. Here a threadgroup's queries are
// the heads of one key/value head over a few tokens, so a pass over the cache serves them all.
//
// The structure follows ggml's kernel (kernels/fa_tensor.metal: Q K^T and P V as matmul2d over the threadgroup's simdgroups,
// the online softmax with lazy rescaling, the result in a cooperative tensor scaled a row at a time), with the queries as F16
// from a buffer (tsg_gqa_queries) and the weights written over the scores. A cache may be cut in shares, one a threadgroup,
// where a window has too few queries to fill the GPU: each writes its result, its largest score and its sum of weights, and
// tsg_gqa_merge joins them.
// Compiled with the tensor-API prelude (tsm/tsm_embed.cmake -DMPP=1).

struct TsgGqaArgs
{
    int T, H, HKV;          // tokens, query heads, key/value heads
    int cells;              // cache rows attended (a multiple of 64)
    int shares;             // the cache's parts, one a threadgroup
    int has_mask;
    float scale;
    int pad;
    ulong q1, q2;           // bytes between q's tokens and between its heads
    ulong k1, k2, v1, v2;   // elements between the cache's cells and between its heads
    ulong m1;               // bytes between the mask's tokens
};

// One threadgroup a (token, key/value head): its H / HKV query heads as rows [kv][t][h][D], F16, the scale folded in.
template <int D>
kernel void tsg_gqa_queries(device const char* q [[buffer(0)]], device half* out [[buffer(1)]], constant TsgGqaArgs& a [[buffer(2)]],
                            uint2 g [[threadgroup_position_in_grid]], ushort2 tid [[thread_position_in_threadgroup]],
                            ushort2 ntg [[threads_per_threadgroup]])
{
    const int hg = a.H / a.HKV, t = int(g.x), kv = int(g.y);
    device half4* to = (device half4*) (out + (long(kv) * a.T + t) * hg * D);
    for (int i = tid.x; i < hg * D / 4; i += ntg.x)
    {
        const int h = i / (D / 4);
        device const float4* from = (device const float4*) (q + t * a.q1 + (kv * hg + h) * a.q2);
        to[i] = half4(from[i % (D / 4)] * a.scale);
    }
}

// grid (query tiles, key/value heads, shares), 32 NSG threads. NQ queries a threadgroup, C cells a turn.
template <int D, int NQ, int C, int NSG>
kernel void tsg_gqa_attn(device half* q [[buffer(0)]], device half* k [[buffer(1)]], device half* v [[buffer(2)]],
                         device const char* mask [[buffer(3)]], device float* out [[buffer(4)]], device float* tails [[buffer(5)]],
                         constant TsgGqaArgs& a [[buffer(6)]], threadgroup float* ss [[threadgroup(0)]],
                         uint3 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int NR = NQ / NSG, NC = C / 32;   // rows a simdgroup, columns a lane
    const int hg = a.H / a.HKV, kv = int(g.y), share = int(g.z);
    const int rows = a.T * hg, row0 = int(g.x) * NQ, live = min(NQ, rows - row0);   // the key/value head's queries, token by token
    threadgroup half* sp = (threadgroup half*) ss;            // [NQ][2 C]: the weights over the scores, a row in its row
    threadgroup float* sr = ss + NQ * C;                      // [NQ] a rescale
    threadgroup atomic_int* moved = (threadgroup atomic_int*) (sr + NQ);   // the last turn that rescaled
    threadgroup atomic_int* seen = moved + 1;                              // the last turn a query attends
    q += long(kv) * rows * D;
    k += kv * a.k2;
    v += kv * a.v2;

    matmul2d<matmul2d_descriptor(NQ, C, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> score;
    matmul2d<matmul2d_descriptor(NQ, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> weigh;
    auto tq = tensor(q + long(row0) * D, dextents<int32_t, 2>(D, max(live, 1)));
    auto ts = tensor(ss, dextents<int32_t, 2>(C, NQ));
    auto tp = tensor(sp, dextents<int32_t, 2>(C, NQ), array<int, 2>({1, 2 * C}));
    auto tv0 = tensor(v, dextents<int32_t, 2>(D, C), array<int, 2>({1, int(a.v1)}));
    auto o = weigh.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o.get_capacity(); ++i) o[i] = 0.0f;

    float M[NR], S[NR];
    device const half* pm[NR];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < NR; j++)
    {
        M[j] = -FLT_MAX / 2;
        S[j] = 0.0f;
        const int token = min(row0 + j * NSG + sg, rows - 1) / hg;
        pm[j] = (device const half*) (mask + token * a.m1);
    }
    if (sg == 0 && lane == 0)
    {
        atomic_store_explicit(moved, -1, memory_order_relaxed);
        atomic_store_explicit(seen, -1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int turns = a.cells / C, from = share * turns / a.shares, to = (share + 1) * turns / a.shares;
    for (int turn = from; turn < to; turn++)
    {
        const int c0 = turn * C;
        if (a.has_mask)
        {
            // A turn no query of the tile may attend (the window's cells ahead of it, a ring's stale ones) is no work.
            bool any = false;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < NR; j++)
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < NC; c++) any |= pm[j][c0 + c * 32 + lane] > -HALF_MAX / 2;
            if (simd_any(any) && lane == 0) atomic_store_explicit(seen, turn, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(seen, memory_order_relaxed) != turn) continue;
        }
        auto tk = tensor(k + long(c0) * a.k1, dextents<int32_t, 2>(D, C), array<int, 2>({1, int(a.k1)}));
        score.run(tq, tk, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < NR; j++)
        {
            const int r = j * NSG + sg;
            float s[NC];
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NC; c++)
            {
                s[c] = ss[r * C + c * 32 + lane];
                if (a.has_mask) s[c] += float(pm[j][c0 + c * 32 + lane]);
            }
            float m = M[j];
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NC; c++) m = max(m, s[c]);
            m = simd_max(m);
            // The running largest score moves only when it grows by more than 8 (e^8 fits in F16).
            float ms = 1.0f;
            if (m > M[j] + 8.0f)
            {
                ms = exp(M[j] - m);
                M[j] = m;
                if (lane == 0) atomic_store_explicit(moved, turn, memory_order_relaxed);
            }
            float sum = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NC; c++)
            {
                const half p = half(exp(s[c] - M[j]));   // the sum takes the values P V does
                sp[r * 2 * C + c * 32 + lane] = p;
                sum += float(p);
            }
            S[j] = S[j] * ms + simd_sum(sum);
            if (lane == 0) sr[r] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(moved, memory_order_relaxed) == turn)
        {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i)
                if (o.is_valid_element(i)) o[i] *= sr[o.get_multidimensional_index(i)[1]];
        }
        auto tv = tensor(v + long(c0) * a.v1, dextents<int32_t, 2>(D, C), array<int, 2>({1, int(a.v1)}));
        weigh.run(tp, tv, o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // One share: the result, [T][H][D]. More: each share's sums, [share][kv][row][D], and its rows' largest score and sum.
    const bool whole = a.shares == 1;
    device float* tail = tails + (long(share) * a.HKV + kv) * rows * 2;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < NR; j++)
    {
        const int r = j * NSG + sg;
        if (lane != 0) continue;
        sr[r] = whole ? (S[j] == 0.0f ? 0.0f : 1.0f / S[j]) : 1.0f;
        if (!whole && r < live)
        {
            tail[(row0 + r) * 2] = M[j];
            tail[(row0 + r) * 2 + 1] = S[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* base = whole ? out : out + (long(share) * a.HKV + kv) * rows * D;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
    {
        if (!o.is_valid_element(i)) continue;
        auto ids = o.get_multidimensional_index(i);
        const int r = ids[1], row = row0 + r;
        if (r >= live) continue;
        const long at = whole ? (long(row / hg) * a.H + kv * hg + row % hg) * D : long(row) * D;
        base[at + ids[0]] = o[i] * sr[r];
    }
}

// One thread a value of the result: the shares' sums, each at its own largest score, at the row's.
template <int D>
kernel void tsg_gqa_merge(device const float* part [[buffer(0)]], device const float* tails [[buffer(1)]], device float* out [[buffer(2)]],
                          constant TsgGqaArgs& a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
                          ushort2 tid [[thread_position_in_threadgroup]], ushort2 ntg [[threads_per_threadgroup]])
{
    const int hg = a.H / a.HKV, rows = a.T * hg, row = int(g.x), kv = int(g.y);
    float m = -FLT_MAX / 2;
    for (int s = 0; s < a.shares; s++) m = max(m, tails[((long(s) * a.HKV + kv) * rows + row) * 2]);
    float w[16], sum = 0.0f;
    for (int s = 0; s < a.shares; s++)
    {
        const long at = ((long(s) * a.HKV + kv) * rows + row) * 2;
        w[s] = exp(tails[at] - m);
        sum += w[s] * tails[at + 1];
    }
    const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
    device float4* to = (device float4*) (out + (long(row / hg) * a.H + kv * hg + row % hg) * D);
    for (int i = tid.x; i < D / 4; i += ntg.x)
    {
        float4 v = 0.0f;
        for (int s = 0; s < a.shares; s++)
            v += w[s] * ((device const float4*) (part + ((long(s) * a.HKV + kv) * rows + row) * D))[i];
        to[i] = v * inv;
    }
}

template [[host_name("tsg_gqa_queries_d128")]] kernel void tsg_gqa_queries<128>(device const char*, device half*, constant TsgGqaArgs&, uint2,
    ushort2, ushort2);
template [[host_name("tsg_gqa_attn_d128")]] kernel void tsg_gqa_attn<128, 64, 64, 8>(device half*, device half*, device half*, device const char*,
    device float*, device float*, constant TsgGqaArgs&, threadgroup float*, uint3, ushort, ushort);
template [[host_name("tsg_gqa_merge_d128")]] kernel void tsg_gqa_merge<128>(device const float*, device const float*, device float*,
    constant TsgGqaArgs&, uint2, ushort2, ushort2);
