// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Routed experts of few rows on ggml_metal (tsg_metal_kq.mm): ggml_mul_mat_id over a stack of Q6_K experts, read as the GGUF
// holds them, for the at most 16 rows of a verify window or a batched step. ggml-metal runs a mat-vec for every (row, route)
// pair; here an expert that several rows of the step pick is read and decoded once for two of the pairs. That changes no value:
// a pair's operations are kernel_mul_mv_q6_K_f32_impl's (kernels/mul_mv.metal), expression by expression, in ggml-metal's lanes
// and order, so its values are ggml-metal's bit for bit (MetalBlockQuantExpertsTests).
//
// More than two pairs a pass do not fit a thread's registers (measured: slower than ggml-metal's), and Q4_K, Q5_K and Q8_0 gain
// nothing (eng/metal-kquant-bench).
struct TsgKqArgs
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

#define TSG_KQ_UNROLL _Pragma("clang loop unroll(full)")

// The pairs a threadgroup of pair p computes: itself and the next pair of the same expert, or none (an earlier pair's
// threadgroups do it).
struct TsgKqPlan
{
    int count;
    int pair[2];
    int expert;
};

// A threadgroup a pair (at most 128): the pairs that pick its expert, by a ballot over the step's ids; it computes when an even
// number of them comes before it.
kernel void tsg_kq_plan(constant TsgKqArgs& a [[buffer(0)]], device const int* ids [[buffer(1)]], device TsgKqPlan* plan [[buffer(2)]],
                        uint p [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    const int pairs = a.M * a.routes;
    const int e = ids[(int(p) / a.routes) * a.ld_ids + int(p) % a.routes];
    uint mask[4] = { 0u, 0u, 0u, 0u };
    for (int c = 0; 32 * c < pairs; c++)
    {
        const int at = 32 * c + lane;
        mask[c] = uint(ulong(simd_ballot(at < pairs && ids[(at / a.routes) * a.ld_ids + at % a.routes] == e)));
    }
    if (lane != 0) return;
    const int word = int(p >> 5);
    const uint bit = 1u << (p & 31);
    int before = popcount(mask[word] & (bit - 1u));
    for (int c = 0; c < word; c++) before += popcount(mask[c]);
    TsgKqPlan o = { 0, { int(p), int(p) }, e };
    if (before % 2 == 0)
    {
        o.count = 1;
        for (int c = word; 32 * c < pairs && o.count == 1; c++)
        {
            const uint later = c == word ? mask[c] & ~(bit | (bit - 1u)) : mask[c];
            if (later != 0u)
            {
                o.pair[1] = 32 * c + int(ctz(later));
                o.count = 2;
            }
        }
    }
    plan[p] = o;
}

// A weight row's Q6_K block into the sums of P pairs: y[p] is where the lane's columns of the block begin in pair p's activations.
template <int P>
static inline void tsg_kq_q6_k_block(device const uchar* x, ushort lane, thread device const float* const* y, thread float* sumf)
{
    constexpr uchar kmask1 = 0x03;
    constexpr uchar kmask2 = 0x0C;
    constexpr uchar kmask3 = 0x30;
    constexpr uchar kmask4 = 0xC0;
    const short tid = lane / 2;
    const short ip = tid / 8;
    const short l0 = 4 * (tid % 8);
    device const uchar* q1 = x + 64 * ip + l0;
    device const uchar* q2 = q1 + 32;
    device const uchar* qh = x + 128 + 32 * ip + l0;
    device const char* sc = (device const char*) (x + 192) + 8 * ip + l0 / 16;
    device const half* dh = (device const half*) (x + 208);

    float4 sums[P];
    TSG_KQ_UNROLL
    for (short p = 0; p < P; ++p) sums[p] = {0.f, 0.f, 0.f, 0.f};
    TSG_KQ_UNROLL
    for (short l = 0; l < 4; ++l)
    {
        const float c0 = ((char)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
        const float c1 = ((char)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
        const float c2 = ((char)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
        const float c3 = ((char)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p)
        {
            sums[p][0] = fma(y[p][l + 0], c0, sums[p][0]);
            sums[p][1] = fma(y[p][l + 32], c1, sums[p][1]);
            sums[p][2] = fma(y[p][l + 64], c2, sums[p][2]);
            sums[p][3] = fma(y[p][l + 96], c3, sums[p][3]);
        }
    }
    // sumf += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]), in the order the Metal compiler
    // gives ggml-metal's kernel: with two pairs side by side it would choose another. (Found by comparing single lanes'
    // sums with every order; eng/metal-kquant-bench/expert-kernels.mm repeats the comparison of the products.)
    const float s0 = sc[0], s1 = sc[2], s2 = sc[4], s3 = sc[6], d = dh[0];
    TSG_KQ_UNROLL
    for (short p = 0; p < P; ++p)
        sumf[p] = fma(fma(sums[p][3], s3, fma(sums[p][1], s1, fma(sums[p][0], s0, sums[p][2] * s2))), d, sumf[p]);
}

// P pairs of one expert over the weight rows [n0, n0 + NR). A lane reads 16 columns of every second block.
template <int P, int NR>
static inline void tsg_kq_rows(device const uchar* expert, constant TsgKqArgs& a, thread device const float* const* x,
                               thread device float* const* dst, int n0, ushort lane)
{
    const int offset = 128 * (lane / 16) + 4 * (lane / 2 % 8);
    float sumf[NR][P];
    TSG_KQ_UNROLL
    for (short r = 0; r < NR; ++r)
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p) sumf[r][p] = 0.f;
    for (int ib = lane % 2; ib < a.K / 256; ib += 2)
    {
        device const float* y[P];
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p) y[p] = x[p] + ib * 256 + offset;
        device const uchar* block = expert + ulong(n0) * a.row_bytes + ib * 210;
        TSG_KQ_UNROLL
        for (short r = 0; r < NR; ++r)
        {
            if (n0 + r < a.N) tsg_kq_q6_k_block<P>(block, lane, y, sumf[r]);
            block += a.row_bytes;
        }
    }
    TSG_KQ_UNROLL
    for (short r = 0; r < NR; ++r)
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p)
        {
            const float tot = simd_sum(sumf[r][p]);
            if (lane == 0 && n0 + r < a.N) dst[p][n0 + r] = tot;
        }
}

// Grid (tiles of four weight rows a simdgroup, pairs).
kernel void tsg_kq_q6_k(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                        constant TsgKqArgs& a [[buffer(3)]], device const TsgKqPlan* plan [[buffer(4)]], device const int* ids [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]])
{
    constexpr int rows = 4;
    // A step of one row picks an expert once: every pair is on its own, and no plan is made.
    TsgKqPlan o = { 1, { int(tg.y), int(tg.y) }, 0 };
    if (a.M > 1) o = plan[tg.y];
    else o.expert = ids[tg.y];
    const int count = o.count, e = o.expert, n0 = (int(tg.x) * nsg + sg) * rows;
    if (count == 0 || n0 >= a.N) return;
    device const float* x[2];
    device float* dst[2];
    TSG_KQ_UNROLL
    for (short i = 0; i < 2; ++i)
    {
        const int row = o.pair[i] / a.routes, route = o.pair[i] % a.routes;
        x[i] = X + long(row) * a.ld_xm + long(a.x_routes == 1 ? 0 : route) * a.ld_xr;
        dst[i] = C + long(row) * a.ld_ym + long(route) * a.ld_yr;
    }
    if (e < 0 || e >= a.experts)
    {
        if (lane < rows && n0 + lane < a.N)
            for (short i = 0; i < count; ++i) dst[i][n0 + lane] = 0.f;
        return;
    }
    device const uchar* expert = W + ulong(e) * a.expert_bytes;
    if (count == 1) tsg_kq_rows<1, rows>(expert, a, x, dst, n0, lane);
    else tsg_kq_rows<2, rows>(expert, a, x, dst, n0, lane);
}
