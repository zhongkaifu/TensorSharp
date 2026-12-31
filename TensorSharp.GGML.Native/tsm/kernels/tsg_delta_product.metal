// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A gated delta-product layer (Mistral 5's recurrent layers) from its projections to its gated, normed output, for the sequences of a step
// (TSG_DELTA_PRODUCT, TSG_DELTA_PRODUCT_COMMIT; tsg_metal_delta_product.mm runs them). Of a head, with the state S [64 values, 128
// keys], a token decays S by g and makes three updates of it, then reads it:
//   S = g S;   S = S + b_u (v_u - S k_u) k_u^T for u = 1, 2, 3;   o = S q / sqrt(128),   y = rms_norm(o silu(z)) w
// where [q | k_1 k_2 k_3 | v_1 v_2 v_3] are the projections behind a causal convolution of four taps and a SiLU, q and the keys divided by
// sqrt(|x|^2 + eps), g = exp(softplus(alpha + dt) a) and b = sigmoid(beta).
//
// Three forms: a row of each of several sequences, whose window and state move on in place; verify windows, which read the state once and
// leave it as it was; a prompt's rows. A window's row r needs S_r q_r, and S_r is S_-1 behind the updates of the rows up to it. Going back
// over them from x = q_r, c = b (k . x) is what an update adds of its value, x - c k what is left to read before it, and g x before the
// token's decay; so S_r q_r = S_-1 x + sum c v, and all rows take one pass over the state. The commit makes the kept rows' updates. Where a
// window's proposals branch (TREE), the rows up to r are those it follows.
// (A prompt's scan with the state in registers, and the tokens of a head in order, follow DwarfStar's kernel_m5_gdp_scan_simd, MIT.)

constexpr constant uint TSG_DP_K = 128;       // a head's query and keys
constexpr constant uint TSG_DP_V = 64;        // its values
constexpr constant uint TSG_DP_U = 3;         // the updates of a token
constexpr constant uint TSG_DP_BLOCK = 16;    // a prompt's tokens a block
constexpr constant uint TSG_DP_STEPS = TSG_DP_BLOCK * TSG_DP_U;

struct tsg_dp_args
{
    uint heads;
    uint rows;              // of a prompt: its sequence's
    uint from, blocks;      // of a prompt's pass: the first row and the blocks
    uint ld[6];             // floats between two rows of the queries, keys, values, gates, alphas, betas
    float key_eps, out_eps, decay_min;
};

// A sequence's memory (tsg_delta_product_sequence): the convolution's window [3, channels] and the state [128, 64, heads], and of a verify window the
// planes of its saved operands and its history [3 + rows, channels], and what its rows follow where they branch; its first row of the step,
// its rows, the rows each plane has room for and, in a commit, the rows kept. Channels: the queries of every head, then each update's keys,
// then each update's values.
struct tsg_dp_sequence
{
    device float* window;
    device float* state;
    device float* saved;
    device float* history;
    device const int* follows;
    uint first, rows, saved_rows, kept;
};

inline uint tsg_dp_channels(uint heads) { return heads * (TSG_DP_K * (1 + TSG_DP_U) + TSG_DP_V * TSG_DP_U); }

// ln(1 + exp(x)), precise where exp(x) vanishes beside one too (tsg_gdn_step.metal).
inline float tsg_dp_softplus(float x)
{
    const float e = exp(-fabs(x)), s = e / (2.0f + e), q = s * s;
    const float series = 1.0f + q * (1.0f / 3 + q * (1.0f / 5 + q * (1.0f / 7 + q * (1.0f / 9 + q * (1.0f / 11 + q * (1.0f / 13 + q * (1.0f / 15)))))));
    return max(x, 0.0f) + 2.0f * s * series;
}
// A token's decay before its exponential; `least` < 0 bounds it.
inline float tsg_dp_log_decay(float alpha, float dt, float a, float least)
{
    const float g = tsg_dp_softplus(alpha + dt) * a;
    return least < 0.0f ? clamp(g, least, 0.0f) : g;
}
inline float4 tsg_dp_silu(float4 x) { return x / (1.0f + exp(-x)); }
inline float4 tsg_dp_load(device const float* p) { return float4(*(device const packed_float4*) p); }
inline void tsg_dp_store(device float* p, float4 v) { *(device packed_float4*) p = packed_float4(v); }

// Element `e` of four channels' windows, each a run of three, the newest last.
inline float4 tsg_dp_window(device const float* window, uint channel, uint e)
{
    device const float* w = window + 3 * channel + e;
    return float4(w[0], w[3], w[6], w[9]);
}
// silu of four channels' convolution over their four newest inputs, the newest last: one order of its terms in every kernel.
inline float4 tsg_dp_conv(thread const float4 (&x)[4], device const float* taps, uint channel)
{
#pragma clang fp reassociate(off)
    device const float* c = taps + 4 * channel;
    float4 sum = x[0] * float4(c[0], c[4], c[8], c[12]);
    sum = fma(x[1], float4(c[1], c[5], c[9], c[13]), sum);
    sum = fma(x[2], float4(c[2], c[6], c[10], c[14]), sum);
    return tsg_dp_silu(fma(x[3], float4(c[3], c[7], c[11], c[15]), sum));
}

// Where a lane's four channels of a head lie. Parts 0 to 3: its query, then the keys of each update; 4 and 5: the values of the updates, two
// a part (none in the last lanes). `operand` 0 to 2: the queries, keys, values.
constexpr constant uint TSG_DP_PARTS = 6;
struct tsg_dp_place { uint channel, operand, column; bool live; };
inline tsg_dp_place tsg_dp_at(uint part, uint lane, uint head, uint heads)
{
    const uint K = heads * TSG_DP_K;
    if (part < 1 + TSG_DP_U)
    {
        const uint of = head * TSG_DP_K + 4 * lane;
        return { part * K + of, part == 0 ? 0u : 1u, (part == 0 ? 0 : (part - 1) * K) + of, true };
    }
    const uint u = 2 * (part - 1 - TSG_DP_U) + lane / 16, of = (u * heads + head) * TSG_DP_V + 4 * (lane & 15);
    return { (1 + TSG_DP_U) * K + of, 2, of, u < TSG_DP_U };
}

// R values' rows of a head's state, 32 / R lanes a row, with 4 R of its columns each: a product's sum takes two or three shuffles for all
// of them, where a sum over a simdgroup's lanes takes some twenty cycles of the core for one (tsg_gdn_step.metal).
template <ushort R>
struct tsg_dp_cells
{
    float4 s[R];
    inline void load(device const float* cells) thread
    {
#pragma unroll
        for (ushort i = 0; i < R; ++i) s[i] = tsg_dp_load(cells + 4 * i);
    }
    inline void store(device float* cells) const thread
    {
#pragma unroll
        for (ushort i = 0; i < R; ++i) tsg_dp_store(cells + 4 * i, s[i]);
    }
    template <typename P> inline float product(P x) const thread
    {
        float p = 0.0f;
#pragma unroll
        for (ushort i = 0; i < R; ++i) p += dot(s[i], float4(x[i]));
        p += simd_shuffle_xor(p, 1);
        p += simd_shuffle_xor(p, 2);
        return R == 8 ? p : p + simd_shuffle_xor(p, 4);
    }
    inline void decay(float g) thread
    {
#pragma unroll
        for (ushort i = 0; i < R; ++i) s[i] *= g;
    }
    // One update, with the key x * unit: s = s + b (v - s . k) k.
    template <typename P> inline void update(P x, float unit, float value, float beta) thread
    {
#pragma clang fp reassociate(off)
        const float d = (value - product(x) * unit) * beta * unit;
#pragma unroll
        for (ushort i = 0; i < R; ++i) s[i] = fma(float4(x[i]), float4(d), s[i]);
    }
};

// ---- a row of each of several sequences. Grid {heads, sequences}, eight simdgroups.

struct tsg_dp_row
{
    float4 x[1 + TSG_DP_U][32];   // the query and the keys, normed
    float4 v[4][16];              // the values (the fourth: lanes without any)
    float4 y[16];
    float decay, beta[TSG_DP_U];
};

kernel void tsg_dp_step_rows(constant tsg_dp_args& a [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]],
                             device const float* v [[buffer(3)]], device const float* z [[buffer(4)]], device const float* alpha [[buffer(5)]],
                             device const float* betas [[buffer(6)]], device const float* taps [[buffer(7)]], device const float* dt [[buffer(8)]],
                             device const float* scale [[buffer(9)]], device const float* norm [[buffer(10)]],
                             constant tsg_dp_sequence* sequences [[buffer(11)]], device float* out [[buffer(12)]],
                             threadgroup tsg_dp_row& t [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constant tsg_dp_sequence& of = sequences[tg.y];
    const uint head = tg.x;
    const ulong row = of.first;
    if (sg < TSG_DP_PARTS)
    {
        const tsg_dp_place at = tsg_dp_at(sg, lane, head, a.heads);
        float4 c = 0.0f;
        if (at.live)
        {
            device const float* input = at.operand == 0 ? q + row * a.ld[0] : at.operand == 1 ? k + row * a.ld[1] : v + row * a.ld[2];
            device float* w = of.window + 3 * at.channel;
            const float4 x[4] = { tsg_dp_window(w, 0, 0), tsg_dp_window(w, 0, 1), tsg_dp_window(w, 0, 2), tsg_dp_load(input + at.column) };
            c = tsg_dp_conv(x, taps, at.channel);
#pragma unroll
            for (ushort i = 0; i < 4; ++i)
#pragma unroll
                for (ushort e = 0; e < 3; ++e) w[3 * i + e] = x[e + 1][i];
        }
        if (sg < 1 + TSG_DP_U) t.x[sg][lane] = c * rsqrt(simd_sum(dot(c, c)) + a.key_eps);
        else t.v[2 * (sg - 1 - TSG_DP_U) + lane / 16][lane & 15] = c;
    }
    else if (sg == TSG_DP_PARTS && lane < 1 + TSG_DP_U)
    {
        if (lane == 0) t.decay = exp(tsg_dp_log_decay(alpha[row * a.ld[4] + head], dt[head], scale[head], a.decay_min));
        else t.beta[lane - 1] = 1.0f / (1.0f + exp(-betas[row * a.ld[5] + (lane - 1) * a.heads + head]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint cell = 8 * sg + lane / 4, column = lane % 4;
        device float* cells = of.state + ulong(head * TSG_DP_V + cell) * TSG_DP_K + 32 * column;
        tsg_dp_cells<8> s;
        s.load(cells);
        s.decay(t.decay);
#pragma unroll
        for (ushort u = 0; u < TSG_DP_U; ++u) s.update(t.x[1 + u] + 8 * column, 1.0f, ((threadgroup const float*) t.v[u])[cell], t.beta[u]);
        s.store(cells);
        const float y = s.product(t.x[0] + 8 * column);
        if (column == 0) ((threadgroup float*) t.y)[cell] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const uint column = head * TSG_DP_V + 4 * (lane & 15);
    const float4 y = lane < 16 ? t.y[lane] * (1.0f / sqrt(float(TSG_DP_K))) * tsg_dp_silu(tsg_dp_load(z + row * a.ld[3] + column)) : float4(0.0f);
    const float inverse = rsqrt(simd_sum(dot(y, y)) / float(TSG_DP_V) + a.out_eps);
    if (lane < 16) tsg_dp_store(out + row * (a.heads * TSG_DP_V) + column, y * inverse * tsg_dp_load(norm + column));
}

// ---- the verify windows of the step's sequences. Grid {heads, sequences}: eight simdgroups, a row each (two of a window of up to 16).

// The column of its window's history where row `r` finds the input of tap `tap`, and the row that it follows (below 0: none of the window).
template <bool TREE> inline uint tsg_dp_column(constant tsg_dp_sequence& of, uint r, uint tap) { return TREE ? uint(of.follows[tap * of.rows + r]) : r + tap; }
template <bool TREE> inline int tsg_dp_before(constant tsg_dp_sequence& of, uint r) { return int(tsg_dp_column<TREE>(of, r, 2)) - 3; }

template <ushort R>
struct tsg_dp_window_shared
{
    float4 x[R * 32];              // what of the state each row reads
    float4 y[R * 16];              // its products with the state
    float c[R][R * TSG_DP_U];      // what a row adds of the values up to it
    float unit[R][TSG_DP_U];       // what the rows' keys are multiplied by
    float beta[R][TSG_DP_U], decay[R];
};

// An input of four channels into the history, whose channels lie `pitch` floats apart.
inline void tsg_dp_keep(device float* h, uint pitch, float4 x)
{
    h[0] = x.x;
    h[pitch] = x.y;
    h[2 * pitch] = x.z;
    h[3 * pitch] = x.w;
}

template <ushort R, bool TREE>
kernel void tsg_dp_step_window(constant tsg_dp_args& a [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]],
                               device const float* v [[buffer(3)]], device const float* z [[buffer(4)]], device const float* alpha [[buffer(5)]],
                               device const float* betas [[buffer(6)]], device const float* taps [[buffer(7)]], device const float* dt [[buffer(8)]],
                               device const float* scale [[buffer(9)]], device const float* norm [[buffer(10)]],
                               constant tsg_dp_sequence* sequences [[buffer(11)]], device float* out [[buffer(12)]],
                               threadgroup tsg_dp_window_shared<R>& t [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr ushort G = 8, passes = R / G;
    constant tsg_dp_sequence& of = sequences[tg.y];
    const uint head = tg.x, rows = of.rows, pitch = 3 + rows, K = a.heads * TSG_DP_K, channels = tsg_dp_channels(a.heads);
    device const float* window = of.window;
    device float* history = of.history;
    device float* saved = of.saved;
    device float* saved_g = saved + ulong(of.saved_rows) * channels;
    device float* saved_b = saved_g + ulong(of.saved_rows) * a.heads;
    q += ulong(of.first) * a.ld[0];
    k += ulong(of.first) * a.ld[1];
    v += ulong(of.first) * a.ld[2];
    z += ulong(of.first) * a.ld[3];
    alpha += ulong(of.first) * a.ld[4];
    betas += ulong(of.first) * a.ld[5];
    out += ulong(of.first) * (a.heads * TSG_DP_V);
    if (sg < TSG_DP_PARTS)
    {
        const tsg_dp_place at = tsg_dp_at(sg, lane, head, a.heads);
        if (at.live)
#pragma unroll
            for (ushort e = 0; e < 3; ++e) tsg_dp_keep(history + ulong(at.channel) * pitch + e, pitch, tsg_dp_window(window, at.channel, e));
    }

    // The rows' convolutions, saved for the commit; the queries normed, and the norms of the keys.
    float4 query[passes];
#pragma unroll
    for (ushort pass = 0; pass < passes; ++pass)
    {
        // A simdgroup past the window's rows computes the last one again and keeps nothing of it.
        const uint own = sg + pass * G, r = min(own, rows - 1);
        const bool keep = own < rows;
        const uint4 column = uint4(tsg_dp_column<TREE>(of, r, 0), tsg_dp_column<TREE>(of, r, 1), tsg_dp_column<TREE>(of, r, 2), r + 3);
#pragma unroll
        for (ushort part = 0; part < TSG_DP_PARTS; ++part)
        {
            const tsg_dp_place at = tsg_dp_at(part, lane, head, a.heads);
            float4 c = 0.0f;
            if (at.live)
            {
                device const float* input = (at.operand == 0 ? q : at.operand == 1 ? k : v) + at.column;
                const uint ld = a.ld[at.operand];
                float4 x[4];
#pragma unroll
                for (ushort tap = 0; tap < 4; ++tap)
                    x[tap] = column[tap] >= 3 ? tsg_dp_load(input + ulong(column[tap] - 3) * ld) : tsg_dp_window(window, at.channel, column[tap]);
                c = tsg_dp_conv(x, taps, at.channel);
                if (keep)
                {
                    tsg_dp_keep(history + ulong(at.channel) * pitch + 3 + r, pitch, x[3]);
                    tsg_dp_store(saved + ulong(r) * channels + at.channel, c);
                }
            }
            if (part > TSG_DP_U) continue;
            const float unit = rsqrt(simd_sum(dot(c, c)) + a.key_eps);
            if (part == 0) query[pass] = c * unit;
            else if (keep && lane == 0) t.unit[r][part - 1] = unit;
        }
        if (keep && lane <= TSG_DP_U)
        {
            if (lane == 0)
            {
                const float g = tsg_dp_log_decay(alpha[ulong(r) * a.ld[4] + head], dt[head], scale[head], a.decay_min);
                t.decay[r] = exp(g);
                saved_g[ulong(r) * a.heads + head] = g;
            }
            else
            {
                const uint of_beta = (lane - 1) * a.heads + head;
                const float b = 1.0f / (1.0f + exp(-betas[ulong(r) * a.ld[5] + of_beta]));
                t.beta[r][lane - 1] = b;
                saved_b[ulong(r) * (a.heads * TSG_DP_U) + of_beta] = b;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Back over each row's updates: what of the state it reads, and what it adds of their values.
    uint seen[passes];   // the rows it follows and its own, a bit each
#pragma unroll
    for (ushort pass = 0; pass < passes; ++pass)
    {
        const uint r = sg + pass * G;
        float4 x = r < rows ? query[pass] : float4(0.0f);
        seen[pass] = 0;
        for (int j = r < rows ? int(r) : -1; j >= 0; j = min(tsg_dp_before<TREE>(of, uint(j)), j - 1))   // (a row follows one before it)
        {
            seen[pass] |= 1u << j;
            device const float* keys = saved + ulong(j) * channels + head * TSG_DP_K + 4 * lane;
#pragma unroll
            for (short u = TSG_DP_U - 1; u >= 0; --u)
            {
                const float4 key = tsg_dp_load(keys + (1 + u) * K) * t.unit[j][u];
                const float c = t.beta[j][u] * simd_sum(dot(key, x));
                x = fma(key, float4(-c), x);
                if (lane == 0) t.c[r][uint(j) * TSG_DP_U + u] = c;
            }
            x *= t.decay[j];
        }
        t.x[r * 32 + lane] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One pass over the state, eight of its rows by eight of the window's at a time.
    {
        device const float* cells = of.state + ulong(head * TSG_DP_V + 8 * sg) * TSG_DP_K;
        simdgroup_float8x8 y[passes];
#pragma unroll
        for (ushort i = 0; i < passes; ++i) y[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (ushort c = 0; c < TSG_DP_K; c += 8)
        {
            simdgroup_float8x8 s, x;
            simdgroup_load(s, cells + c, TSG_DP_K);
#pragma unroll
            for (ushort i = 0; i < passes; ++i)
            {
                simdgroup_load(x, (threadgroup const float*) t.x + 8 * i * TSG_DP_K + c, TSG_DP_K, ulong2(0), true);
                simdgroup_multiply_accumulate(y[i], s, x, y[i]);
            }
        }
#pragma unroll
        for (ushort i = 0; i < passes; ++i) simdgroup_store(y[i], (threadgroup float*) t.y + 8 * i * TSG_DP_V + 8 * sg, TSG_DP_V, ulong2(0), true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort pass = 0; pass < passes; ++pass)
    {
        const uint r = sg + pass * G;
        if (r >= rows) continue;
        const uint column = head * TSG_DP_V + 4 * (lane & 15);
        float4 y = 0.0f;
        if (lane < 16)
        {
            y = t.y[r * 16 + lane];
            for (uint j = 0; j <= r; ++j)
            {
                if (TREE && (seen[pass] >> j & 1u) == 0) continue;
#pragma unroll
                for (ushort u = 0; u < TSG_DP_U; ++u)
                    y = fma(tsg_dp_load(saved + ulong(j) * channels + (1 + TSG_DP_U) * K + u * a.heads * TSG_DP_V + column), float4(t.c[r][j * TSG_DP_U + u]), y);
            }
            y *= (1.0f / sqrt(float(TSG_DP_K))) * tsg_dp_silu(tsg_dp_load(z + ulong(r) * a.ld[3] + column));
        }
        const float inverse = rsqrt(simd_sum(dot(y, y)) / float(TSG_DP_V) + a.out_eps);
        if (lane < 16) tsg_dp_store(out + ulong(r) * (a.heads * TSG_DP_V) + column, y * inverse * tsg_dp_load(norm + column));
    }
}
template [[host_name("tsg_dp_step_window_8")]] kernel decltype(tsg_dp_step_window<8, false>) tsg_dp_step_window<8, false>;
template [[host_name("tsg_dp_step_window_16")]] kernel decltype(tsg_dp_step_window<16, false>) tsg_dp_step_window<16, false>;
template [[host_name("tsg_dp_step_window_8_tree")]] kernel decltype(tsg_dp_step_window<8, true>) tsg_dp_step_window<8, true>;
template [[host_name("tsg_dp_step_window_16_tree")]] kernel decltype(tsg_dp_step_window<16, true>) tsg_dp_step_window<16, true>;

// ---- the commit of windows, of any sequences: the state over the kept rows of its saved operands, and the convolution's window after them.
// The kept rows are the window's first ones or, of a window that branched, those `follows` names. Grid {heads, windows}, eight simdgroups.

template <bool TREE>
kernel void tsg_dp_step_fold(constant tsg_dp_args& a [[buffer(0)]], constant tsg_dp_sequence* sequences [[buffer(1)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]])
{
    constant tsg_dp_sequence& of = sequences[tg.y];
    const uint head = tg.x, K = a.heads * TSG_DP_K, V = a.heads * TSG_DP_V, channels = tsg_dp_channels(a.heads), cell = head * TSG_DP_V + 8 * sg + lane / 4;
    device const float* saved = of.saved;
    device const float* saved_g = saved + ulong(of.saved_rows) * channels;
    device const float* saved_b = saved_g + ulong(of.saved_rows) * a.heads;
    device float* cells = of.state + ulong(cell) * TSG_DP_K + 32 * (lane % 4);
    tsg_dp_cells<8> s;
    s.load(cells);
    for (uint n = 0; n < of.kept; ++n)
    {
        const uint r = TREE ? uint(of.follows[n]) : n;
        device const float* row = saved + ulong(r) * channels;
        s.decay(exp(saved_g[ulong(r) * a.heads + head]));
#pragma unroll
        for (ushort u = 0; u < TSG_DP_U; ++u)
        {
            device const packed_float4* key = (device const packed_float4*) (row + (1 + u) * K + head * TSG_DP_K + 32 * (lane % 4));
            float squares = 0.0f;
#pragma unroll
            for (ushort i = 0; i < 8; ++i) squares += dot(float4(key[i]), float4(key[i]));
            squares += simd_shuffle_xor(squares, 1);
            squares += simd_shuffle_xor(squares, 2);
            s.update(key, rsqrt(squares + a.key_eps), row[(1 + TSG_DP_U) * K + u * V + cell], saved_b[(ulong(r) * TSG_DP_U + u) * a.heads + head]);
        }
    }
    s.store(cells);
    if (sg >= TSG_DP_PARTS) return;
    const tsg_dp_place at = tsg_dp_at(sg, lane, head, a.heads);
    if (!at.live) return;
    // The last three of the inputs before the window and the kept rows', by their columns of the history.
    const uint pitch = 3 + of.rows;
    uint3 column = of.kept + uint3(0, 1, 2);
#pragma unroll
    for (uint e = 0; e < 3; ++e)
        if (TREE && column[e] >= 3) column[e] = 3 + uint(of.follows[column[e] - 3]);
#pragma unroll
    for (uint channel = at.channel; channel < at.channel + 4; ++channel)
#pragma unroll
        for (uint e = 0; e < 3; ++e) of.window[3 * channel + e] = of.history[ulong(channel) * pitch + column[e]];
}
template [[host_name("tsg_dp_step_fold")]] kernel decltype(tsg_dp_step_fold<false>) tsg_dp_step_fold<false>;
template [[host_name("tsg_dp_step_fold_tree")]] kernel decltype(tsg_dp_step_fold<true>) tsg_dp_step_fold<true>;

// ---- a prompt's rows, of one sequence, in blocks of 16 tokens and passes of some blocks.
//   keys    [block][head][48 steps' keys (token, then update), then 16 queries][128], normed
//   values  [block][head][64][48 steps]
//   gates   [block][head][16 decays, then 48 steps' betas]
//   outputs [block][head][64][16 tokens]
// Tokens past the sequence's last leave the state as it is and have no output.

// The convolution over a block's tokens, a channel a lane. Grid {6 heads, blocks}, 128 threads: a head's query, its three keys, the values of
// two updates, those of the third and the gates.
template <typename X>
kernel void tsg_dp_prompt_inputs(constant tsg_dp_args& a [[buffer(0)]], device const X* q [[buffer(1)]], device const X* k [[buffer(2)]],
                                 device const X* v [[buffer(3)]], device const float* window [[buffer(4)]], device const float* alpha [[buffer(5)]],
                                 device const float* betas [[buffer(6)]], device const float4* taps [[buffer(7)]], device const float* dt [[buffer(8)]],
                                 device const float* scale [[buffer(9)]], device half* keys [[buffer(10)]], device half* values [[buffer(11)]],
                                 device float* gates [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 part[4][4];
    const uint head = tg.x / TSG_DP_PARTS, kind = tg.x % TSG_DP_PARTS, first = a.from + tg.y * TSG_DP_BLOCK, live = min(a.rows - first, TSG_DP_BLOCK);
    const ulong at = ulong(tg.y) * a.heads + head;
    if (kind == 5 && tid >= 64)
    {
        const uint e = tid - 64;
        float g;
        if (e < TSG_DP_BLOCK) g = e < live ? exp(tsg_dp_log_decay(alpha[ulong(first + e) * a.ld[4] + head], dt[head], scale[head], a.decay_min)) : 1.0f;
        else
        {
            const uint t = (e - TSG_DP_BLOCK) / TSG_DP_U, u = (e - TSG_DP_BLOCK) % TSG_DP_U;
            g = t < live ? 1.0f / (1.0f + exp(-betas[ulong(first + t) * a.ld[5] + u * a.heads + head])) : 0.0f;
        }
        gates[at * 64 + e] = g;
        return;
    }
    const uint K = a.heads * TSG_DP_K, u = 2 * (kind - 4) + tid / 64;   // (of values)
    const bool key = kind < 1 + TSG_DP_U;
    const uint column = key ? (kind == 0 ? 0 : (kind - 1) * K) + head * TSG_DP_K + tid : (u * a.heads + head) * TSG_DP_V + tid % 64;
    const uint channel = key ? kind * K + head * TSG_DP_K + tid : (1 + TSG_DP_U) * K + column;
    device const X* input = (kind == 0 ? q : key ? k : v) + column;
    const ulong ld = a.ld[kind == 0 ? 0 : key ? 1 : 2];
    float x[TSG_DP_BLOCK + 3];
#pragma unroll
    for (uint n = 0; n < TSG_DP_BLOCK + 3; ++n) x[n] = first + n < 3 ? window[channel * 3 + first + n] : n < 3 + live ? float(input[ulong(first + n - 3) * ld]) : 0.0f;
    const float4 c = taps[channel];
    float4 y[4];
#pragma unroll
    for (uint b = 0; b < 4; ++b)
    {
        float4 s = c.x * float4(x[4 * b], x[4 * b + 1], x[4 * b + 2], x[4 * b + 3]);
        s = fma(c.y, float4(x[4 * b + 1], x[4 * b + 2], x[4 * b + 3], x[4 * b + 4]), s);
        s = fma(c.z, float4(x[4 * b + 2], x[4 * b + 3], x[4 * b + 4], x[4 * b + 5]), s);
        s = fma(c.w, float4(x[4 * b + 3], x[4 * b + 4], x[4 * b + 5], x[4 * b + 6]), s);
        y[b] = select(float4(0.0f), tsg_dp_silu(s), uint4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3) < live);
    }
    if (key)
    {
#pragma unroll
        for (uint b = 0; b < 4; ++b)
        {
            const float4 s = simd_sum(y[b] * y[b]);
            if ((tid & 31) == 0) part[sg][b] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint row0 = kind == 0 ? TSG_DP_STEPS : kind - 1, stride = kind == 0 ? 1 : TSG_DP_U;
        device half* to = keys + (at * (TSG_DP_STEPS + TSG_DP_BLOCK) + row0) * TSG_DP_K + tid;
#pragma unroll
        for (uint b = 0; b < 4; ++b)
        {
            const float4 total = (part[0][b] + part[1][b]) + (part[2][b] + part[3][b]);
            const half4 unit = half4(y[b] * rsqrt(total + a.key_eps));
#pragma unroll
            for (uint n = 0; n < 4; ++n) to[ulong((4 * b + n) * stride) * TSG_DP_K] = unit[n];
        }
        return;
    }
    device half* to = values + (at * TSG_DP_V + tid % 64) * TSG_DP_STEPS + u;
#pragma unroll
    for (uint b = 0; b < 4; ++b)
    {
        const half4 h = half4(clamp(y[b], -65504.0f, 65504.0f));
#pragma unroll
        for (uint n = 0; n < 4; ++n) to[(4 * b + n) * TSG_DP_U] = h[n];
    }
}
template [[host_name("tsg_dp_prompt_inputs_f32")]] kernel decltype(tsg_dp_prompt_inputs<float>) tsg_dp_prompt_inputs<float>;
template [[host_name("tsg_dp_prompt_inputs_f16")]] kernel decltype(tsg_dp_prompt_inputs<half>) tsg_dp_prompt_inputs<half>;

// The convolution's window after a sequence's rows, a channel a thread. Grid (channels), 256 threads.
template <typename X>
kernel void tsg_dp_prompt_window(constant tsg_dp_args& a [[buffer(0)]], device const X* q [[buffer(1)]], device const X* k [[buffer(2)]],
                                 device const X* v [[buffer(3)]], device float* window [[buffer(4)]], uint channel [[thread_position_in_grid]])
{
    const uint K = a.heads * TSG_DP_K;
    device const X* input = channel < K ? q + channel : channel < (1 + TSG_DP_U) * K ? k + (channel - K) : v + (channel - (1 + TSG_DP_U) * K);
    const ulong ld = a.ld[channel < K ? 0 : channel < (1 + TSG_DP_U) * K ? 1 : 2];
    device float* w = window + 3 * channel;
    float x[3];
#pragma unroll
    for (uint e = 0; e < 3; ++e) x[e] = a.rows + e < 3 ? w[a.rows + e] : float(input[ulong(a.rows + e - 3) * ld]);
#pragma unroll
    for (uint e = 0; e < 3; ++e) w[e] = x[e];
}
template [[host_name("tsg_dp_prompt_window_f32")]] kernel decltype(tsg_dp_prompt_window<float>) tsg_dp_prompt_window<float>;
template [[host_name("tsg_dp_prompt_window_f16")]] kernel decltype(tsg_dp_prompt_window<half>) tsg_dp_prompt_window<half>;

// (#pragma unroll is a hint, which the compiler does not take for the scan's two loops: they stay loops, their arrays go to memory, and the scan
// takes 5.4 ms instead of 3.2. The other kernels here gain nothing by it.)
#define TSG_DP_UNROLL _Pragma("clang loop unroll(full)")

// The state over a pass, four of a head's values a simdgroup, which works alone and keeps their rows in its registers. Grid (8 heads), two
// simdgroups. (4,096 rows of 24 heads on an M5 Pro: 3.2 ms; eight values a simdgroup 3.4 to 3.6, two 3.7.)
kernel void tsg_dp_prompt_scan(constant tsg_dp_args& a [[buffer(0)]], device const half* keys [[buffer(1)]], device const half* values [[buffer(2)]],
                               device const float* gates [[buffer(3)]], device float* state [[buffer(4)]], device half* outputs [[buffer(5)]],
                               uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]])
{
    const uint part = 2 * tg + sg, head = part / 16, cell = 4 * (part % 16) + lane / 8, column = 16 * (lane % 8);
    device float* cells = state + ulong(head * TSG_DP_V + cell) * TSG_DP_K + column;
    tsg_dp_cells<4> s;
    s.load(cells);
    for (uint b = 0; b < a.blocks; ++b)
    {
        const ulong at = ulong(b) * a.heads + head;
        device const half* key = keys + at * (TSG_DP_STEPS + TSG_DP_BLOCK) * TSG_DP_K + column;
        device const half* query = key + TSG_DP_STEPS * TSG_DP_K;
        device const half* value = values + (at * TSG_DP_V + cell) * TSG_DP_STEPS;
        device const float* gate = gates + at * 64;
        device half* out = outputs + (at * TSG_DP_V + cell) * TSG_DP_BLOCK;
        for (uint t = 0; t < TSG_DP_BLOCK; ++t)
        {
            s.decay(gate[t]);
            TSG_DP_UNROLL for (ushort u = 0; u < TSG_DP_U; ++u)
            {
                const uint n = t * TSG_DP_U + u;
                device const packed_half4* from = (device const packed_half4*) (key + n * TSG_DP_K);
                half4 k[4];   // (read once: an update uses it twice, and the scan waits for its keys as much as for its sums)
                TSG_DP_UNROLL for (ushort i = 0; i < 4; ++i) k[i] = half4(from[i]);
                s.update(k, 1.0f, float(value[n]), gate[TSG_DP_BLOCK + n]);
            }
            const float y = s.product((device const packed_half4*) (query + t * TSG_DP_K));
            if (lane % 8 == 0) out[t] = half(clamp(y, -65504.0f, 65504.0f));
        }
    }
    s.store(cells);
}

// y = rms_norm(o silu(z)) w, with o the scan's over sqrt(128): F32 rows, or halves with a scale of one a row as a dense product takes them
// (tsg_step_rows.metal), whole tiles of 32 rows. Grid {heads, blocks}, 64 threads.
inline void tsg_dp_put(device float* y, float v) { *y = v; }
inline void tsg_dp_put(device half* y, float v) { *y = half(clamp(v, -65504.0f, 65504.0f)); }
template <typename Z, typename Y>
kernel void tsg_dp_prompt_outputs(constant tsg_dp_args& a [[buffer(0)]], device const half4* o [[buffer(1)]], device const Z* z [[buffer(2)]],
                                  device const float* norm [[buffer(3)]], device Y* y [[buffer(4)]], device float* scale [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 part[2][4];
    constexpr bool halves = is_same_v<Y, half>;
    const uint first = a.from + tg.y * TSG_DP_BLOCK, live = first < a.rows ? min(a.rows - first, TSG_DP_BLOCK) : 0;
    const uint width = a.heads * TSG_DP_V, column = tg.x * TSG_DP_V + tid;
    if (halves)
    {
        for (uint n = live; n < TSG_DP_BLOCK; ++n) y[ulong(first + n) * width + column] = 0;
        if (tg.x == 0 && tid < live) scale[first + tid] = 1.0f;
    }
    if (live == 0) return;
    device const half4* from = o + ((ulong(tg.y) * a.heads + tg.x) * TSG_DP_V + tid) * (TSG_DP_BLOCK / 4);
    float4 r[4];
#pragma unroll
    for (uint b = 0; b < 4; ++b)
    {
        float4 g = 0.0f;
#pragma unroll
        for (uint n = 0; n < 4; ++n)
            if (4 * b + n < live) g[n] = float(z[ulong(first + 4 * b + n) * a.ld[3] + column]);
        r[b] = float4(from[b]) * (1.0f / sqrt(float(TSG_DP_K))) * tsg_dp_silu(g);
        const float4 s = simd_sum(r[b] * r[b]);
        if ((tid & 31) == 0) part[sg][b] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float w = norm[column];
#pragma unroll
    for (uint b = 0; b < 4; ++b)
    {
        const float4 u = r[b] * rsqrt((part[0][b] + part[1][b]) / float(TSG_DP_V) + a.out_eps) * w;
#pragma unroll
        for (uint n = 0; n < 4; ++n)
            if (4 * b + n < live) tsg_dp_put(y + ulong(first + 4 * b + n) * width + column, u[n]);
    }
}
#define TSG_DP_OUTPUTS(name, Z, Y) template [[host_name("tsg_dp_prompt_outputs_" name)]] kernel decltype(tsg_dp_prompt_outputs<Z, Y>) tsg_dp_prompt_outputs<Z, Y>;
TSG_DP_OUTPUTS("f32", float, float)
TSG_DP_OUTPUTS("f16", half, float)
TSG_DP_OUTPUTS("f32_halves", float, half)
TSG_DP_OUTPUTS("f16_halves", half, half)
