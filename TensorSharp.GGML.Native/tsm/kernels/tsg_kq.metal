// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Routed experts of few rows on ggml_metal (tsg_metal_kq.mm): ggml_mul_mat_id over a stack of Q5_K or Q6_K experts, read as the
// GGUF holds them, for the 1 to 16 rows of a decode step, a verify window or a batched step. ggml-metal runs a mat-vec for
// every (row, route) pair. Two things are done differently here, neither of which changes a value:
//   - a row of at most two Q5_K blocks (K = 512: a narrow expert's down projection) keeps half of ggml-metal's lanes idle, as
//     each of its four block lanes finds a block only every fourth: the idle half computes other weight rows here, and its
//     values are put where ggml-metal's lanes have them before the simdgroup adds them;
//   - an expert that several rows of the step pick is read and decoded once for two of the pairs.
// A pair's operations are kernel_mul_mv_q5_K_f32_impl's and kernel_mul_mv_q6_K_f32_impl's (kernels/mul_mv.metal), expression by
// expression, in ggml-metal's lanes and order, so its values are ggml-metal's bit for bit (MetalBlockQuantExpertsTests).
//
// More than two pairs a pass do not fit a thread's registers (measured: slower than ggml-metal's), and Q4_K, Q8_0 and rows of
// one block gain nothing (eng/metal-kquant-bench).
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

// ---- formats. A lane reads the columns [offset, ...) of every `Stride`th block from `first` on. sums: what a pair keeps for a
// block. row: one weight row's block into P pairs' sums, the activations y[p] read where the block's columns begin.
struct TsgKqQ5_K
{
    enum { Bytes = 176, Stride = 4, Half = 2 };
    struct Sums { float4 y; };
    static inline int first(ushort lane) { return lane % 4; }
    static inline int offset(ushort lane) { return 64 * (lane / 16) + 8 * (lane / 4 % 4); }
    static inline void sums(device const float* y1, thread Sums& s)
    {
        device const float* y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        TSG_KQ_UNROLL
        for (short l = 0; l < 8; ++l)
        {
            sumy[0] += y1[l + 0];
            sumy[1] += y1[l + 32];
            sumy[2] += y2[l + 0];
            sumy[3] += y2[l + 32];
        }
        s.y = sumy;
    }
    template <int P>
    static inline void row(device const uchar* x, ushort lane, thread device const float* const* y, thread const Sums* s, thread float* sumf)
    {
        constexpr ushort kmask1 = 0x3f3f;
        constexpr ushort kmask2 = 0x0f0f;
        constexpr ushort kmask3 = 0xc0c0;
        const short tid = lane / 4;
        const short iq = tid / 4;
        const short l0 = 8 * (tid % 4);
        const uchar hm1 = 1u << (2 * iq);
        const uchar hm2 = hm1 << 1;
        const uchar hm3 = hm1 << 4;
        const uchar hm4 = hm2 << 4;
        device const half* dh = (device const half*) x;
        device const ushort* a = (device const ushort*) (x + 4) + iq;
        device const uchar* qh = x + 16 + l0;
        device const uchar* q1 = x + 48 + 32 * iq + l0;
        device const uchar* q2 = q1 + 64;

        ushort sc16[4];
        thread const uchar* sc8 = (thread const uchar*) sc16;
        sc16[0] = a[0] & kmask1;
        sc16[1] = a[2] & kmask1;
        sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
        sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

        float4 acc1[P];
        float4 acc2[P];
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p)
        {
            acc1[p] = {0.f, 0.f, 0.f, 0.f};
            acc2[p] = {0.f, 0.f, 0.f, 0.f};
        }
        TSG_KQ_UNROLL
        for (short l = 0; l < 8; ++l)
        {
            const uchar h = qh[l];
            const float c0 = q1[l] & 0x0F, c1 = q1[l] & 0xF0, c2 = q2[l] & 0x0F, c3 = q2[l] & 0xF0;
            TSG_KQ_UNROLL
            for (short p = 0; p < P; ++p)
            {
                const float y0 = y[p][l + 0], y1 = y[p][l + 32], y2 = y[p][l + 128], y3 = y[p][l + 160];
                acc1[p][0] += y0 * c0;
                acc1[p][1] += y1 * c1;
                acc1[p][2] += y2 * c2;
                acc1[p][3] += y3 * c3;
                acc2[p][0] += h & hm1 ? y0 : 0.f;
                acc2[p][1] += h & hm2 ? y1 : 0.f;
                acc2[p][2] += h & hm3 ? y2 : 0.f;
                acc2[p][3] += h & hm4 ? y3 : 0.f;
            }
        }
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p)
            sumf[p] += dh[0] * (sc8[0] * (acc1[p][0]      + 16.f*acc2[p][0]) +
                                sc8[1] * (acc1[p][1]/16.f + 16.f*acc2[p][1]) +
                                sc8[4] * (acc1[p][2]      + 16.f*acc2[p][2]) +
                                sc8[5] * (acc1[p][3]/16.f + 16.f*acc2[p][3])) -
                       dh[1] * (s[p].y[0] * sc8[2] + s[p].y[1] * sc8[3] + s[p].y[2] * sc8[6] + s[p].y[3] * sc8[7]);
    }
};

struct TsgKqQ6_K
{
    enum { Bytes = 210, Stride = 2, Half = 1 };
    struct Sums { char none; };
    static inline int first(ushort lane) { return lane % 2; }
    static inline int offset(ushort lane) { return 128 * (lane / 16) + 4 * (lane / 2 % 8); }
    static inline void sums(device const float*, thread Sums&) {}
    template <int P>
    static inline void row(device const uchar* x, ushort lane, thread device const float* const* y, thread const Sums*, thread float* sumf)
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
};

// P pairs of one expert over weight rows from n0 on: NR of them, or with SPLIT 2 (a row of at most half a stride of blocks) NR
// for the lanes that have ggml-metal's blocks and the next NR for the others.
template <typename F, int P, int NR, int SPLIT>
static inline void tsg_kq_rows(device const uchar* expert, constant TsgKqArgs& a, thread device const float* const* x,
                               thread device float* const* dst, int n0, ushort lane)
{
    const int nb = a.K / 256;
    const int ix = F::first(lane) % (int(F::Stride) / SPLIT);
    const bool own = SPLIT == 1 || F::first(lane) < int(F::Stride) / 2;   // the lanes whose blocks ggml-metal reads there
    const int r0 = n0 + (own ? 0 : NR);
    const int offset = F::offset(lane);
    float sumf[NR][P];
    TSG_KQ_UNROLL
    for (short r = 0; r < NR; ++r)
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p) sumf[r][p] = 0.f;
    for (int ib = ix; ib < nb; ib += int(F::Stride))
    {
        device const float* y[P];
        typename F::Sums s[P];
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p)
        {
            y[p] = x[p] + ib * 256 + offset;
            F::sums(y[p], s[p]);
        }
        device const uchar* block = expert + ulong(r0) * a.row_bytes + ib * int(F::Bytes);
        TSG_KQ_UNROLL
        for (short r = 0; r < NR; ++r)
        {
            if (r0 + r < a.N) F::template row<P>(block, lane, y, s, sumf[r]);
            block += a.row_bytes;
        }
    }
    TSG_KQ_UNROLL
    for (short r = 0; r < NR; ++r)
        TSG_KQ_UNROLL
        for (short p = 0; p < P; ++p)
        {
            const float tot = simd_sum(own ? sumf[r][p] : 0.f);
            if (lane == 0 && n0 + r < a.N) dst[p][n0 + r] = tot;
            if (SPLIT == 2)
            {
                const float other = simd_sum(own ? simd_shuffle_down(sumf[r][p], ushort(F::Half)) : 0.f);
                if (lane == 0 && n0 + NR + r < a.N) dst[p][n0 + NR + r] = other;
            }
        }
}

// Grid (tiles of NR * SPLIT weight rows a simdgroup, pairs).
template <typename F, int NR, int SPLIT>
kernel void tsg_kq_experts(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                           constant TsgKqArgs& a [[buffer(3)]], device const TsgKqPlan* plan [[buffer(4)]],
                           device const int* ids [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]])
{
    // A step of one row picks an expert once: every pair is on its own, and no plan is made.
    TsgKqPlan o = { 1, { int(tg.y), int(tg.y) }, 0 };
    if (a.M > 1) o = plan[tg.y];
    else o.expert = ids[tg.y];
    const int count = o.count, e = o.expert, n0 = (int(tg.x) * nsg + sg) * NR * SPLIT;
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
        for (int r = lane; r < NR * SPLIT; r += 32)
            for (short i = 0; i < count; ++i)
                if (n0 + r < a.N) dst[i][n0 + r] = 0.f;
        return;
    }
    device const uchar* expert = W + ulong(e) * a.expert_bytes;
    if (count == 1) tsg_kq_rows<F, 1, NR, SPLIT>(expert, a, x, dst, n0, lane);
    else tsg_kq_rows<F, 2, NR, SPLIT>(expert, a, x, dst, n0, lane);
}

#define TSG_KQ_EXPERTS(NAME, F, NR, SPLIT) \
    template [[host_name(NAME)]] kernel void tsg_kq_experts<F, NR, SPLIT>(device const float*, device const uchar*, device float*, \
        constant TsgKqArgs&, device const TsgKqPlan*, device const int*, uint2, ushort, ushort, ushort);
TSG_KQ_EXPERTS("tsg_kq_q5_k", TsgKqQ5_K, 2, 1)
TSG_KQ_EXPERTS("tsg_kq_q5_k_narrow", TsgKqQ5_K, 2, 2)
TSG_KQ_EXPERTS("tsg_kq_q6_k", TsgKqQ6_K, 4, 1)
