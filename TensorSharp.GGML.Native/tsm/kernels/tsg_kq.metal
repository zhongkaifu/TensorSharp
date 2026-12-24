// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Routed experts of few rows on ggml_metal (tsg_metal_kq.mm): ggml_mul_mat_id over a stack of Q8_0, Q4_K, Q5_K or Q6_K
// experts, read as the GGUF holds them, for the 2 to 16 rows of a verify window or a batched decode step. ggml-metal's
// mat-vec kernels read an expert once for every (row, route) pair that picks it; here every expert a step picks is read
// once for all its pairs. The arithmetic is ggml's F32 one, and a pair's bits do not depend on the pairs beside it
// (eng/metal-kquant-bench, MetalBlockQuantExpertsTests).
// No tensor API: compiled with the plain prelude (tsm/tsm_embed.cmake).

// ---- formats: the four int8 codes at columns k .. k + 3 (k a multiple of 4) of the weight row at `row`, and the
// (scale, offset) of the step of Step columns that starts at column k.

// A unit of Unit columns (one or two steps) decoded at once, for the kernel whose lanes own a weight row: its codes as
// floats in runs of four, and each of its steps' (scale, offset). The generic form reads them through codes and coef.
template <typename F>
static inline void tsg_kq_unit(device const uchar* row, int k, thread float4* q, thread float2* co)
{
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < int(F::Unit) / 4; i++) q[i] = float4(F::codes(row, k + 4 * i));
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < int(F::Unit) / int(F::Step); s++) co[s] = F::coef(row, k + s * int(F::Step));
}

struct TsgKqQ8_0
{
    enum { Step = 32, Offset = 0, Unit = 32 };
    static inline void unit(device const uchar* row, int k, thread float4* q, thread float2* co) { tsg_kq_unit<TsgKqQ8_0>(row, k, q, co); }
    static inline char4 codes(device const uchar* row, int k)
    {
        return as_type<char4>(uchar4(*(device const packed_uchar4*) (row + (k >> 5) * 34 + 2 + (k & 31))));
    }
    static inline float2 coef(device const uchar* row, int k)
    {
        return float2(float(*(device const half*) (row + (k >> 5) * 34)), 0.0f);
    }
};

// ggml's get_scale_min_k4: sub-block s of a block whose 12 packed bytes start at `sc`.
static inline float2 tsg_kq_k4(device const uchar* sc, int s, float2 d)
{
    uint scale, mn;
    if (s < 4)
    {
        scale = sc[s] & 63u;
        mn = sc[s + 4] & 63u;
    }
    else
    {
        scale = (sc[s + 4] & 15u) | ((uint(sc[s - 4]) >> 6) << 4);
        mn = (uint(sc[s + 4]) >> 4) | ((uint(sc[s]) >> 6) << 4);
    }
    return float2(d.x * float(scale), d.y * float(mn));
}

// The two steps that share 32 bytes of 4-bit codes (their low and their high nibbles), from two 16-byte loads; `high`: a
// fifth bit of each code (Q5_K: bit `s` of the bytes at `high`), or null.
static inline void tsg_kq_nibbles(device const uchar* qs, device const uchar* high, int s, thread float4* q)
{
    const uint4 a = uint4(*(device const packed_uint4*) qs), b = uint4(*(device const packed_uint4*) (qs + 16));
    uint4 ha = uint4(0u), hb = uint4(0u);
    if (high != nullptr)
    {
        ha = uint4(*(device const packed_uint4*) high);
        hb = uint4(*(device const packed_uint4*) (high + 16));
    }
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; i++)
    {
        const uint lo = a[i], hi = b[i], hl = ha[i], hh = hb[i];
        q[i] = float4(as_type<uchar4>((lo & 0x0F0F0F0Fu) | (((hl >> uint(s)) & 0x01010101u) << 4)));
        q[4 + i] = float4(as_type<uchar4>((hi & 0x0F0F0F0Fu) | (((hh >> uint(s)) & 0x01010101u) << 4)));
        q[8 + i] = float4(as_type<uchar4>(((lo >> 4) & 0x0F0F0F0Fu) | (((hl >> uint(s + 1)) & 0x01010101u) << 4)));
        q[12 + i] = float4(as_type<uchar4>(((hi >> 4) & 0x0F0F0F0Fu) | (((hh >> uint(s + 1)) & 0x01010101u) << 4)));
    }
}

struct TsgKqQ4_K
{
    enum { Step = 32, Offset = 1, Unit = 64 };
    static inline void unit(device const uchar* row, int k, thread float4* q, thread float2* co)
    {
        device const uchar* b = row + (k >> 8) * 144;
        const int s = (k & 255) >> 5;   // even: the unit's first step
        tsg_kq_nibbles(b + 16 + 32 * (s >> 1), nullptr, s, q);
        const float2 d = float2(half2(*(device const packed_half2*) b));
        co[0] = tsg_kq_k4(b + 4, s, d);
        co[1] = tsg_kq_k4(b + 4, s + 1, d);
    }
    static inline char4 codes(device const uchar* row, int k)
    {
        device const uchar* b = row + (k >> 8) * 144;
        const int s = (k & 255) >> 5;
        const uchar4 v = uchar4(*(device const packed_uchar4*) (b + 16 + 32 * (s >> 1) + (k & 31)));
        return as_type<char4>((s & 1) != 0 ? uchar4(v >> uchar4(4)) : uchar4(v & uchar4(15)));
    }
    static inline float2 coef(device const uchar* row, int k)
    {
        device const uchar* b = row + (k >> 8) * 144;
        return tsg_kq_k4(b + 4, (k & 255) >> 5, float2(half2(*(device const packed_half2*) b)));
    }
};

struct TsgKqQ5_K
{
    enum { Step = 32, Offset = 1, Unit = 64 };
    static inline void unit(device const uchar* row, int k, thread float4* q, thread float2* co)
    {
        device const uchar* b = row + (k >> 8) * 176;
        const int s = (k & 255) >> 5;
        tsg_kq_nibbles(b + 48 + 32 * (s >> 1), b + 16, s, q);
        const float2 d = float2(half2(*(device const packed_half2*) b));
        co[0] = tsg_kq_k4(b + 4, s, d);
        co[1] = tsg_kq_k4(b + 4, s + 1, d);
    }
    static inline char4 codes(device const uchar* row, int k)
    {
        device const uchar* b = row + (k >> 8) * 176;
        const int s = (k & 255) >> 5, l = k & 31;
        const uchar4 lo = uchar4(*(device const packed_uchar4*) (b + 48 + 32 * (s >> 1) + l));
        const uchar4 hb = uchar4(*(device const packed_uchar4*) (b + 16 + l));
        const uchar4 nib = (s & 1) != 0 ? uchar4(lo >> uchar4(4)) : uchar4(lo & uchar4(15));
        return as_type<char4>(uchar4(nib | (((hb >> uchar4(uchar(s))) & uchar4(1)) << uchar4(4))));
    }
    static inline float2 coef(device const uchar* row, int k)
    {
        device const uchar* b = row + (k >> 8) * 176;
        return tsg_kq_k4(b + 4, (k & 255) >> 5, float2(half2(*(device const packed_half2*) b)));
    }
};

struct TsgKqQ6_K
{
    enum { Step = 16, Offset = 0, Unit = 16 };
    static inline void unit(device const uchar* row, int k, thread float4* q, thread float2* co) { tsg_kq_unit<TsgKqQ6_K>(row, k, q, co); }
    static inline char4 codes(device const uchar* row, int k)
    {
        device const uchar* b = row + (k >> 8) * 210;
        const int e = k & 255, ip = e >> 7, c = (e & 127) >> 5, l = e & 31;
        const uchar4 ql = uchar4(*(device const packed_uchar4*) (b + ip * 64 + (c & 1) * 32 + l));
        const uchar4 qh = uchar4(*(device const packed_uchar4*) (b + 128 + ip * 32 + l));
        const uchar4 nib = (c & 2) != 0 ? uchar4(ql >> uchar4(4)) : uchar4(ql & uchar4(15));
        const uchar4 q = uchar4(nib | (((qh >> uchar4(uchar(2 * c))) & uchar4(3)) << uchar4(4)));
        return as_type<char4>(q) - char4(32);
    }
    static inline float2 coef(device const uchar* row, int k)
    {
        device const uchar* b = row + (k >> 8) * 210;
        const float d = float(*(device const half*) (b + 208));
        return float2(d * float(as_type<char>(b[192 + ((k & 255) >> 4)])), 0.0f);
    }
};

// ---- routed experts (ggml_mul_mat_id of few rows): dst[n, r, m] = W[ids[r, m]] x[r or 0, m], every expert that the step's
// (row, route) pairs pick read once for all the pairs that pick it. A threadgroup is a tile of 32 weight rows and a pair
// p = m * routes + r. Its simdgroups find the pairs that pick p's expert (simd_ballot over the step's ids, at most 128
// pairs); the pair works for the R pairs from itself on when it is the first of them, or the first after a multiple of R of
// them, and every other pair's threadgroup leaves at once. A lane owns a weight row: it decodes a unit of its codes once (the
// steps one load covers; a step = the 32 columns that share a scale, Q6_K 16) and multiplies it into each pair's
// activations, an F32 chain of four lanes a step (fma), then the step's sum times its scale. A pair's operations are the same whatever the pairs beside it.
struct TsgKqIdArgs
{
    int M, N, K;          // activation rows, an expert's weight rows and columns
    int routes;           // experts a row picks: ids [routes, M]
    int ld_ids;           // ints between rows of ids
    int x_routes;         // 1: a row's one input serves its routes; else an input a route
    int ld_xr, ld_xm;     // floats between the routes and between the rows of x
    int ld_yr, ld_ym;     // floats between the routes and between the rows of dst
    int row_bytes;        // bytes between an expert's weight rows
    int experts;          // experts in the stack (an id outside it picks nothing: its pair's values are zeros)
    ulong expert_bytes;   // bytes between experts
};

template <typename F, int R>
kernel void tsg_kq_experts(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                           constant TsgKqIdArgs& a [[buffer(3)]], device const int* ids [[buffer(4)]],
                           threadgroup float* part [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                           uint2 nt [[threads_per_threadgroup]])
{
    constexpr int Step = F::Step, Q = Step / 4, Unit = F::Unit, US = Unit / Step;
    const int SG = int(nt.x) / 32, units = a.K / Unit, pairs = a.M * a.routes;
    const int p = int(tg.y), n = int(tg.x) * 32 + lane;
    const int e = ids[(p / a.routes) * a.ld_ids + p % a.routes];
    // The pairs of this expert, in order: bit i of mask[c] is pair 32 c + i.
    uint mask[4];
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < 4; c++)
    {
        const int at = 32 * c + lane;
        const bool same = at < pairs && ids[(at / a.routes) * a.ld_ids + at % a.routes] == e;
        mask[c] = uint(ulong(simd_ballot(same)));
    }
    // p's place among them: it works when that is a multiple of R.
    int before = 0;
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < 4; c++)
        before += popcount(c < (p >> 5) ? mask[c] : c == (p >> 5) ? mask[c] & ((1u << (p & 31)) - 1u) : 0u);
    if (before % R != 0) return;
    // Its pairs from p on (at most R): their activations and where their values go.
    device const float* x[R];
    device float* y[R];
    int count = 0;
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < 4; c++)
    {
        uint m = c < (p >> 5) ? 0u : c == (p >> 5) ? mask[c] & ~((1u << (p & 31)) - 1u) : mask[c];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < R; j++)
        {
            if (m == 0u || count >= R) break;
            const int at = 32 * c + int(ctz(m));
            m &= m - 1u;
            const int row = at / a.routes, route = at % a.routes;
            x[count] = X + long(row) * a.ld_xm + long(a.x_routes == 1 ? 0 : route) * a.ld_xr;
            y[count] = C + long(row) * a.ld_ym + long(route) * a.ld_yr;
            count++;
        }
    }
    const bool known = e >= 0 && e < a.experts;
    device const uchar* row = W + ulong(known ? e : 0) * a.expert_bytes + long(min(n, a.N - 1)) * a.row_bytes;
    float sum[R];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; r++) sum[r] = 0.0f;
    for (int u = sg; known && u < units; u += SG)
    {
        const int k = u * Unit;
        float4 q[Unit / 4];
        float2 co[US];
        F::unit(row, k, q, co);
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; r++)
        {
            if (r >= count) continue;
            device const packed_float4* xr = (device const packed_float4*) (x[r] + k);
            float o = sum[r];
            _Pragma("clang loop unroll(full)")
            for (int st = 0; st < US; st++)
            {
                float4 v = float4(xr[st * Q]);
                float4 s = q[st * Q] * v, t = v;
                _Pragma("clang loop unroll(full)")
                for (int i = 1; i < Q; i++)
                {
                    v = float4(xr[st * Q + i]);
                    s = fma(q[st * Q + i], v, s);
                    if (F::Offset != 0) t += v;
                }
                o = fma(co[st].x, (s.x + s.y) + (s.z + s.w), o);
                if (F::Offset != 0) o = fma(-co[st].y, (t.x + t.y) + (t.z + t.w), o);
            }
            sum[r] = o;
        }
    }
    if (SG > 1)
    {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; r++) part[(sg * R + r) * 32 + lane] = sum[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
    }
    if (n >= a.N) return;
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; r++)
    {
        if (r >= count) continue;
        float s = sum[r];
        for (int j = 1; j < SG; j++) s += part[(j * R + r) * 32 + lane];
        y[r][n] = s;
    }
}

#define TSG_KQ_EXPERTS(FMT, F, R) \
    template [[host_name("tsg_kq_" FMT "_experts" #R)]] kernel void tsg_kq_experts<F, R>(device const float*, device const uchar*, \
        device float*, constant TsgKqIdArgs&, device const int*, threadgroup float*, uint2, ushort, ushort, uint2);
#define TSG_KQ_EXPERTSS(FMT, F) TSG_KQ_EXPERTS(FMT, F, 1) TSG_KQ_EXPERTS(FMT, F, 2) TSG_KQ_EXPERTS(FMT, F, 4) TSG_KQ_EXPERTS(FMT, F, 8) \
    TSG_KQ_EXPERTS(FMT, F, 16)
TSG_KQ_EXPERTSS("q8_0", TsgKqQ8_0)
TSG_KQ_EXPERTSS("q4_k", TsgKqQ4_K)
TSG_KQ_EXPERTSS("q5_k", TsgKqQ5_K)
TSG_KQ_EXPERTSS("q6_k", TsgKqQ6_K)

// ---- the same routed experts on simdgroup matrices, for up to eight pairs of an expert at the cost of one: a simdgroup
// multiplies 8 weight rows by 8 columns of K into 8 pairs in one step (512 fused multiply-adds), so an expert that several
// rows of a window pick is read once and costs little more than for one row. The arithmetic is ggml-metal's few-row one:
// F32 weights (the block's values, each rounded once: fma(q, s, -o)), F32 activations, F32 sums.
//
// A lane holds two elements of every 8 x 8 matrix: row fm, columns fn and fn + 1 (tsg_kq_lanes checks it on the device).
// A chunk of 64 columns is eight steps; step s multiplies the chunk's columns 16 (j / 2) + 8 (j % 2) + s, j = 0..7. So a
// lane decodes 16 consecutive weights of its row once a chunk (columns 16 (fn / 2) on: one scale in every format), and
// reads two float4 of each of its two pairs' activations. NT tiles of 8 weight rows share the activations.
static inline ushort tsg_kq_fm(ushort lane) { return ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3); }
static inline ushort tsg_kq_fn(ushort lane) { return ((lane >> 3) & 1) * 4 + (lane & 1) * 2; }

template <typename F>
kernel void tsg_kq_experts_mma(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                               constant TsgKqIdArgs& a [[buffer(3)]], device const int* ids [[buffer(4)]],
                               threadgroup float* part [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                               uint2 nt [[threads_per_threadgroup]])
{
    constexpr int NT = 4, R = 8;
    const int SG = int(nt.x) / 32, chunks = a.K / 64, pairs = a.M * a.routes;
    const int p = int(tg.y), n_base = int(tg.x) * 32;
    const ushort fm = tsg_kq_fm(lane), fn = tsg_kq_fn(lane);
    const int e = ids[(p / a.routes) * a.ld_ids + p % a.routes];
    uint mask[4];
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < 4; c++)
    {
        const int at = 32 * c + lane;
        const bool same = at < pairs && ids[(at / a.routes) * a.ld_ids + at % a.routes] == e;
        mask[c] = uint(ulong(simd_ballot(same)));
    }
    int before = 0;
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < 4; c++)
        before += popcount(c < (p >> 5) ? mask[c] : c == (p >> 5) ? mask[c] & ((1u << (p & 31)) - 1u) : 0u);
    if (before % R != 0) return;
    // This lane's two pairs of the (at most eight) from p on: their activations and where their values go.
    device const float* x[2] = { X, X };
    device float* y[2] = { C, C };
    bool live[2] = { false, false };
    int count = 0;
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < 4; c++)
    {
        uint m = c < (p >> 5) ? 0u : c == (p >> 5) ? mask[c] & ~((1u << (p & 31)) - 1u) : mask[c];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < R; j++)
        {
            if (m == 0u || count >= R) break;
            const int at = 32 * c + int(ctz(m));
            m &= m - 1u;
            const int row = at / a.routes, route = at % a.routes;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; i++)
                if (count == fn + i)
                {
                    x[i] = X + long(row) * a.ld_xm + long(a.x_routes == 1 ? 0 : route) * a.ld_xr;
                    y[i] = C + long(row) * a.ld_ym + long(route) * a.ld_yr;
                    live[i] = true;
                }
            count++;
        }
    }
    const bool known = e >= 0 && e < a.experts;
    device const uchar* rows[NT];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < NT; t++)
        rows[t] = W + ulong(known ? e : 0) * a.expert_bytes + long(min(n_base + 8 * t + int(fm), a.N - 1)) * a.row_bytes;
    // The steps accumulate in the simdgroup's matrices, read once at the end (reading a matrix's elements in the loop costs
    // more than the steps).
    simdgroup_float8x8 mc[NT];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < NT; t++) mc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const int xk = 16 * (fm / 2) + 8 * (fm % 2);
    for (int g = sg; known && g < chunks; g += SG)
    {
        simdgroup_float8x8 mb[8];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; i++)
        {
            device const packed_float4* xr = (device const packed_float4*) (x[i] + 64 * g + xk);
            const float4 lo = live[i] ? float4(xr[0]) : float4(0.0f), hi = live[i] ? float4(xr[1]) : float4(0.0f);
            _Pragma("clang loop unroll(full)")
            for (int st = 0; st < 4; st++)
            {
                mb[st].thread_elements()[i] = lo[st];
                mb[st + 4].thread_elements()[i] = hi[st];
            }
        }
        const int k = 64 * g + 16 * (fn / 2);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < NT; t++)
        {
            const float2 co = F::coef(rows[t], k & ~(int(F::Step) - 1));
            float w[16];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; i++)
            {
                const float4 q = float4(F::codes(rows[t], k + 4 * i));
                const float4 v = F::Offset != 0 ? fma(q, float4(co.x), float4(-co.y)) : q * co.x;
                w[4 * i] = v.x;
                w[4 * i + 1] = v.y;
                w[4 * i + 2] = v.z;
                w[4 * i + 3] = v.w;
            }
            _Pragma("clang loop unroll(full)")
            for (int st = 0; st < 8; st++)
            {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[st];
                ma.thread_elements()[1] = w[8 + st];
                simdgroup_multiply_accumulate(mc[t], ma, mb[st], mc[t]);
            }
        }
    }
    float acc[NT][2];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < NT; t++)
    {
        acc[t][0] = mc[t].thread_elements()[0];
        acc[t][1] = mc[t].thread_elements()[1];
    }
    if (SG > 1)
    {
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < NT; t++)
        {
            part[((sg * NT + t) * 32 + lane) * 2] = acc[t][0];
            part[((sg * NT + t) * 32 + lane) * 2 + 1] = acc[t][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
    }
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < NT; t++)
    {
        const int n = n_base + 8 * t + fm;
        if (n >= a.N) continue;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; i++)
        {
            if (!live[i]) continue;
            float s = acc[t][i];
            for (int j = 1; j < SG; j++) s += part[((j * NT + t) * 32 + lane) * 2 + i];
            y[i][n] = s;
        }
    }
}

#define TSG_KQ_EXPERTS_MMA(FMT, F) \
    template [[host_name("tsg_kq_" FMT "_experts_mma")]] kernel void tsg_kq_experts_mma<F>(device const float*, device const uchar*, \
        device float*, constant TsgKqIdArgs&, device const int*, threadgroup float*, uint2, ushort, ushort, uint2);
TSG_KQ_EXPERTS_MMA("q8_0", TsgKqQ8_0)
TSG_KQ_EXPERTS_MMA("q4_k", TsgKqQ4_K)
TSG_KQ_EXPERTS_MMA("q5_k", TsgKqQ5_K)
TSG_KQ_EXPERTS_MMA("q6_k", TsgKqQ6_K)

// The lanes' elements of an 8 x 8 simdgroup matrix, for the host's check before the matrix kernels are used: with
// A[i][j] = 1 + 8 i + j and B the columns of the identity moved three to the left, every lane's two elements of A B must be
// A[fm][(fn + e + 3) % 8]. out[lane] = 1 where they are.
kernel void tsg_kq_lanes(device int* out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (sg != 0) return;
    const ushort fm = tsg_kq_fm(lane), fn = tsg_kq_fn(lane);
    simdgroup_float8x8 ma, mb;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    bool ok = true;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; i++)
    {
        ma.thread_elements()[i] = float(1 + 8 * fm + fn + i);
        mb.thread_elements()[i] = fm == (fn + i + 3) % 8 ? 1.0f : 0.0f;
    }
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; i++) ok = ok && mc.thread_elements()[i] == float(1 + 8 * fm + (fn + i + 3) % 8);
    out[lane] = ok ? 1 : 0;
}
