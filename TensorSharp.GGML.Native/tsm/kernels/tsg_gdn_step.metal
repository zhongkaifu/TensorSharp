// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A gated delta-net layer's mixer in a step of few rows, from its projections to its gated output, in one dispatch (TSG_METAL_GDN_ROWS,
// TSG_METAL_GDN_WINDOWS; tsg_metal_gdn_step.mm runs them): the causal convolution and its SiLU, the norms of q and k, the gates, the
// delta rule and the gated norm. A threadgroup is a value head (or those of one key head), which hands its phases their operands in
// threadgroup memory. With S_j the state [128, 128] after row j, k_j and v_j the row's key and value, g its decay and b its beta:
//   S_j = g S_j-1 + b (v_j - g S_j-1 k_j) k_j^T,   the row's output S_j q_j / sqrt(128).
// A step of one row a sequence advances the sequence's state and convolution window in place. A verify window reads the state that
// it leaves as it was: with z = q_r and, up the row's path, c = b (k_j . z) and z = g (z - c k_j), the output of row r is
// S_-1 z + sum_j c_j v_j, so all of its rows take one pass over the state and none is written; the rows' scan inputs and convolution
// inputs are saved, and the commit advances the state over the accepted ones (metal_gdn_step_commit), with the arithmetic of a row's
// step. A row's bits depend on the rows of its path alone. (The transform is the one of block Householder products; Splash 1.9.1,
// Apache-2.0, reads its verify rows with it too.)

constexpr constant uint TSG_GDN_S = 128;          // a head's keys and values, a multiple of 32 lanes by four

struct tsg_gdn_step_args
{
    uint rows;                              // of the step, every sequence's one after another
    uint key_heads, value_heads;            // value head h reads key head h % key_heads
    uint ld_qkv, ld_z, ld_alpha, ld_beta;   // floats between two rows
    uint sigmoid_gate;                      // the output's gate: sigmoid(z), else silu(z)
    float l2_eps, rms_eps;
};

// A sequence's memory (tsg_metal_gdn_layer): its convolution window and state and, of a verify window, the planes of its saved inputs
// and its history; its rows of the step, the rows that each plane has room for and, in a commit, the rows of the path.
struct tsg_gdn_step_sequence
{
    device float* window;
    device float* state;
    device float* saved;
    device float* history;
    uint first, rows, saved_rows, kept;
};

// ln(1 + exp(x)), precise where exp(x) vanishes beside one too: the logarithm's series in e / (2 + e).
inline float tsg_gdn_softplus(float x)
{
    const float e = exp(-fabs(x)), s = e / (2.0f + e), q = s * s;
    const float series = 1.0f + q * (1.0f / 3 + q * (1.0f / 5 + q * (1.0f / 7 + q * (1.0f / 9 + q * (1.0f / 11 + q * (1.0f / 13 + q * (1.0f / 15)))))));
    return max(x, 0.0f) + 2.0f * s * series;
}

inline float4 tsg_gdn_silu(float4 x) { return x / (1.0f + exp(-x)); }

inline float4 tsg_gdn_load(device const float* p) { return float4(*(device const packed_float4*) p); }

// Element `e` of four channels' windows, each a run of three, the newest last.
inline float4 tsg_gdn_window(device const float* window, uint channel, uint e)
{
    device const float* w = window + 3 * channel + e;
    return float4(w[0], w[3], w[6], w[9]);
}

// silu of four channels' convolution over their four newest inputs, the newest last: one order of its terms in every kernel.
inline float4 tsg_gdn_conv(thread const float4 (&x)[4], device const float* taps, uint channel)
{
#pragma clang fp reassociate(off)
    device const float* c = taps + 4 * channel;
    float4 sum = x[0] * float4(c[0], c[4], c[8], c[12]);
    sum = fma(x[1], float4(c[1], c[5], c[9], c[13]), sum);
    sum = fma(x[2], float4(c[2], c[6], c[10], c[14]), sum);
    return tsg_gdn_silu(fma(x[3], float4(c[3], c[7], c[11], c[15]), sum));
}

// A unit row of four columns a lane, by ggml's l2_norm.
inline float4 tsg_gdn_unit(float4 x, float eps) { return x * (1.0f / max(sqrt(simd_sum(dot(x, x))), eps)); }

// Eight rows of a state, four lanes a row, with 32 columns each: a product's sum takes two shuffles for the eight of them, where a sum
// over a simdgroup's lanes takes some twenty cycles of the core for one.
struct tsg_gdn_cells
{
    float4 s[8];
    inline void load(device const float* cells) thread
    {
#pragma unroll
        for (ushort i = 0; i < 8; ++i) s[i] = tsg_gdn_load(cells + 4 * i);
    }
    inline void store(device float* cells) const thread
    {
#pragma unroll
        for (ushort i = 0; i < 8; ++i) *(device packed_float4*)(cells + 4 * i) = packed_float4(s[i]);
    }
    // The rows times x, whose columns of this lane begin at `x`.
    template <typename P> inline float product(P x) const thread
    {
        float p = 0.0f;
#pragma unroll
        for (ushort i = 0; i < 8; ++i) p += dot(s[i], float4(x[i]));
        p += simd_shuffle_xor(p, 1);
        return p + simd_shuffle_xor(p, 2);
    }
    // One row of the rule: s = g s + b (v - g s . k) k, each cell rounded once.
    template <typename P> inline void advance(P key, float value, float decay, float beta) thread
    {
#pragma clang fp reassociate(off)
        const float d = (value - decay * product(key)) * beta;
#pragma unroll
        for (ushort i = 0; i < 8; ++i) s[i] = fma(s[i], float4(decay), float4(key[i]) * d);
    }
};

inline float4 tsg_gdn_gate(float4 z, bool sigmoid) { const float4 g = 1.0f / (1.0f + exp(-z)); return sigmoid ? g : z * g; }

// ---- one row of each of `rows` sequences. Grid {key heads, sequences}: the value heads of a key head, G simdgroups each. Eight where a
// threadgroup has room for them; an M1 or M2 gives a kernel fewer threads the more registers it uses. The results are the same bits.

struct tsg_gdn_step_shared
{
    float4 q[32], k[32];
    float4 v[4][32], y[4][32];
    float decay[4], beta[4];
};

template <ushort G>
kernel void tsg_gdn_step_rows(constant tsg_gdn_step_args& a [[buffer(0)]], device const float* qkv [[buffer(1)]], device const float* z [[buffer(2)]],
                              device const float* alpha [[buffer(3)]], device const float* betas [[buffer(4)]], device const float* taps [[buffer(5)]],
                              device const float* dt [[buffer(6)]], device const float* scale [[buffer(7)]], device const float* norm [[buffer(8)]],
                              constant tsg_gdn_step_sequence* sequences [[buffer(9)]], device float* out [[buffer(10)]],
                              threadgroup tsg_gdn_step_shared& t [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint key_head = tg.x, row = tg.y, K = a.key_heads * TSG_GDN_S, ratio = a.value_heads / a.key_heads;
    if (sg < 2 + ratio)
    {
        // q, k, then the v of each value head: four channels a lane, whose window moves on past the row.
        const uint head = sg < 2 ? key_head : key_head + (sg - 2) * a.key_heads;
        const uint channel = min(uint(sg), 2u) * K + head * TSG_GDN_S + 4 * lane;
        device float* w = sequences[row].window + 3 * channel;
        const float4 x[4] = { tsg_gdn_window(w, 0, 0), tsg_gdn_window(w, 0, 1), tsg_gdn_window(w, 0, 2), tsg_gdn_load(qkv + ulong(row) * a.ld_qkv + channel) };
        const float4 c = tsg_gdn_conv(x, taps, channel);
#pragma unroll
        for (ushort i = 0; i < 4; ++i)
#pragma unroll
            for (ushort e = 0; e < 3; ++e) w[3 * i + e] = x[e + 1][i];
        if (sg == 0) t.q[lane] = tsg_gdn_unit(c, a.l2_eps);
        else if (sg == 1) t.k[lane] = tsg_gdn_unit(c, a.l2_eps);
        else
        {
            t.v[sg - 2][lane] = c;
            if (lane == 0)
            {
                t.decay[sg - 2] = exp(tsg_gdn_softplus(alpha[ulong(row) * a.ld_alpha + head] + dt[head]) * scale[head]);
                t.beta[sg - 2] = 1.0f / (1.0f + exp(-betas[ulong(row) * a.ld_beta + head]));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr ushort share = TSG_GDN_S / G;   // the rows of its head's state that a simdgroup moves on
    const uint m = sg / G, part = sg % G, head = key_head + m * a.key_heads;
    for (uint first = share * part; first < share * part + share; first += 8)
    {
        const uint cell = first + lane / 4;
        device float* cells = sequences[row].state + (ulong(head) * TSG_GDN_S + cell) * TSG_GDN_S + 32 * (lane % 4);
        tsg_gdn_cells s;
        s.load(cells);
        s.advance(t.k + 8 * (lane % 4), ((threadgroup const float*) t.v[m])[cell], t.decay[m], t.beta[m]);
        s.store(cells);
        const float y = s.product(t.q + 8 * (lane % 4));
        if (lane % 4 == 0) ((threadgroup float*) t.y[m])[cell] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    const float4 y = t.y[m][lane] * (1.0f / sqrt(float(TSG_GDN_S)));
    const float inverse = 1.0f / sqrt(simd_sum(dot(y, y)) / float(TSG_GDN_S) + a.rms_eps);
    const uint column = head * TSG_GDN_S + 4 * lane;
    const float4 gate = tsg_gdn_gate(tsg_gdn_load(z + ulong(row) * a.ld_z + column), a.sigmoid_gate != 0);
    *(device packed_float4*)(out + ulong(row) * (a.value_heads * TSG_GDN_S) + column) = packed_float4(y * inverse * tsg_gdn_load(norm + 4 * lane) * gate);
}
template [[host_name("tsg_gdn_step_rows_8")]] kernel decltype(tsg_gdn_step_rows<8>) tsg_gdn_step_rows<8>;
template [[host_name("tsg_gdn_step_rows_4")]] kernel decltype(tsg_gdn_step_rows<4>) tsg_gdn_step_rows<4>;
template [[host_name("tsg_gdn_step_rows_2")]] kernel decltype(tsg_gdn_step_rows<2>) tsg_gdn_step_rows<2>;

// ---- the verify windows of the step's sequences. Grid {value heads, sequences}: eight simdgroups, a row each (two of a window of up
// to 16).

template <ushort R>
struct tsg_gdn_window_shared
{
    float4 x[R * 32];   // what of the state each row reads
    float4 y[R * 32];   // its products with the state
    float c[R * R];     // row r's coefficients of its path's values
    float decay[R], beta[R];
};

// An input of four channels into the history, whose channels lie `pitch` floats apart.
inline void tsg_gdn_keep(device float* h, uint pitch, float4 x)
{
    h[0] = x.x;
    h[pitch] = x.y;
    h[2 * pitch] = x.z;
    h[3 * pitch] = x.w;
}

template <ushort R, ushort G>
kernel void tsg_gdn_step_window(constant tsg_gdn_step_args& a [[buffer(0)]], device const float* qkv [[buffer(1)]], device const float* z [[buffer(2)]],
                                device const float* alpha [[buffer(3)]], device const float* betas [[buffer(4)]], device const float* taps [[buffer(5)]],
                                device const float* dt [[buffer(6)]], device const float* scale [[buffer(7)]], device const float* norm [[buffer(8)]],
                                constant tsg_gdn_step_sequence* sequences [[buffer(9)]], device float* out [[buffer(10)]], constant uint* paths [[buffer(11)]],
                                threadgroup tsg_gdn_window_shared<R>& t [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr ushort passes = R / G, share = TSG_GDN_S / G;
    constant tsg_gdn_step_sequence& of = sequences[tg.y];
    const uint head = tg.x, key_head = head % a.key_heads, K = a.key_heads * TSG_GDN_S, V = a.value_heads * TSG_GDN_S, rows = of.rows;
    const bool keys = head < a.key_heads;   // the first value head of a key head saves what they share
    const uint pitch = 3 + rows;            // a channel of the history: its window, then its rows
    device const float* window = of.window;
    device const float* state = of.state;
    device float* history = of.history;
    device float* saved = of.saved;
    device float* saved_k = saved + ulong(of.saved_rows) * K;
    device float* saved_v = saved_k + ulong(of.saved_rows) * K;
    device float* saved_g = saved_v + ulong(of.saved_rows) * V;
    device float* saved_b = saved_g + ulong(of.saved_rows) * a.value_heads;
    qkv += ulong(of.first) * a.ld_qkv;
    z += ulong(of.first) * a.ld_z;
    alpha += ulong(of.first) * a.ld_alpha;
    betas += ulong(of.first) * a.ld_beta;
    out += ulong(of.first) * V;
    device float* keys_of = out + ulong(a.rows) * V;   // the node's rows past its results
    const uint column = head * TSG_GDN_S + 4 * lane;
    const uint channels[3] = { key_head * TSG_GDN_S + 4 * lane, K + key_head * TSG_GDN_S + 4 * lane, 2 * K + column };
    if (sg < 3)
        for (ushort i = keys ? 0 : 2; i < 3; ++i) tsg_gdn_keep(history + ulong(channels[i]) * pitch + sg, pitch, tsg_gdn_window(window, channels[i], sg));

    float4 query[passes];
#pragma unroll
    for (ushort pass = 0; pass < passes; ++pass)
    {
        // A simdgroup past the window's rows computes the last one again and keeps nothing of it.
        const uint own = sg + pass * G, r = min(own, rows - 1), depth = popcount(paths[r]) - 1;
        const bool keep = own < rows;
        uint from[4], up = paths[r];
#pragma unroll
        for (short tap = 3; tap >= 0; --tap)
        {
            from[tap] = up != 0 ? 31 - clz(up) : ~0u;
            if (up != 0) up &= ~(1u << from[tap]);
        }
        float4 c[3];
#pragma unroll
        for (ushort i = 0; i < 3; ++i)
        {
            float4 x[4];
#pragma unroll
            for (ushort tap = 0; tap < 4; ++tap)
                x[tap] = from[tap] != ~0u ? tsg_gdn_load(qkv + ulong(from[tap]) * a.ld_qkv + channels[i]) : tsg_gdn_window(window, channels[i], depth + tap);
            if (keep && (keys || i == 2)) tsg_gdn_keep(history + ulong(channels[i]) * pitch + 3 + r, pitch, x[3]);
            c[i] = tsg_gdn_conv(x, taps, channels[i]);
        }
        query[pass] = tsg_gdn_unit(c[0], a.l2_eps);
        const float4 k = tsg_gdn_unit(c[1], a.l2_eps);
        if (!keep) continue;
        *(device packed_float4*)(keys_of + ulong(r) * V + column) = packed_float4(k);
        if (keys)
        {
            *(device packed_float4*)(saved + ulong(r) * K + channels[0]) = packed_float4(query[pass]);
            *(device packed_float4*)(saved_k + ulong(r) * K + channels[0]) = packed_float4(k);
        }
        *(device packed_float4*)(saved_v + ulong(r) * V + column) = packed_float4(c[2]);
        if (lane == 0)
        {
            const float g = tsg_gdn_softplus(alpha[ulong(r) * a.ld_alpha + head] + dt[head]) * scale[head];
            const float b = 1.0f / (1.0f + exp(-betas[ulong(r) * a.ld_beta + head]));
            t.decay[r] = exp(g);
            t.beta[r] = b;
            saved_g[ulong(r) * a.value_heads + head] = g;
            saved_b[ulong(r) * a.value_heads + head] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Up each row's path: what of the state it reads, and its coefficients of the path's values.
#pragma unroll
    for (ushort pass = 0; pass < passes; ++pass)
    {
        const uint r = sg + pass * G;
        float4 x = r < rows ? query[pass] : float4(0.0f);
        float mine = 0.0f;
        for (uint up = r < rows ? paths[r] : 0; up != 0;)
        {
            const uint j = 31 - clz(up);
            up &= ~(1u << j);
            const float4 k = tsg_gdn_load(keys_of + ulong(j) * V + column);
            const float c = t.beta[j] * simd_sum(dot(k, x));
            x = t.decay[j] * fma(k, float4(-c), x);
            if (lane == j) mine = c;
        }
        t.x[r * 32 + lane] = x;
        if (lane < R) t.c[r * R + lane] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One pass over the state, eight of its rows by eight of the window's at a time. Matrix products, as a sum over a simdgroup's
    // lanes takes some twenty cycles of the core; and nothing kept in registers, whose number decides how many heads a core holds.
    {
        device const float* cells = state + (ulong(head) * TSG_GDN_S + share * sg) * TSG_GDN_S;
        for (ushort n = 0; n < share / 8; ++n)
        {
            simdgroup_float8x8 y[R / 8];
#pragma unroll
            for (ushort i = 0; i < R / 8; ++i) y[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (ushort c = 0; c < TSG_GDN_S; c += 8)
            {
                simdgroup_float8x8 s, x;
                simdgroup_load(s, cells + 8 * uint(n) * TSG_GDN_S + c, TSG_GDN_S);
#pragma unroll
                for (ushort i = 0; i < R / 8; ++i)
                {
                    simdgroup_load(x, (threadgroup const float*) t.x + 8 * i * TSG_GDN_S + c, TSG_GDN_S, ulong2(0), true);
                    simdgroup_multiply_accumulate(y[i], s, x, y[i]);
                }
            }
#pragma unroll
            for (ushort i = 0; i < R / 8; ++i) simdgroup_store(y[i], (threadgroup float*) t.y + 8 * i * TSG_GDN_S + share * sg + 8 * n, TSG_GDN_S, ulong2(0), true);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort pass = 0; pass < passes; ++pass)
    {
        const uint own = sg + pass * G, r = min(own, rows - 1);
        float4 y = t.y[r * 32 + lane];
        for (uint up = paths[r]; up != 0; up &= up - 1)
        {
            const uint j = ctz(up);
            y = fma(tsg_gdn_load(saved_v + ulong(j) * V + column), float4(t.c[r * R + j]), y);
        }
        y *= 1.0f / sqrt(float(TSG_GDN_S));
        const float inverse = 1.0f / sqrt(simd_sum(dot(y, y)) / float(TSG_GDN_S) + a.rms_eps);
        const float4 gate = tsg_gdn_gate(tsg_gdn_load(z + ulong(r) * a.ld_z + column), a.sigmoid_gate != 0);
        if (own < rows) *(device packed_float4*)(out + ulong(r) * V + column) = packed_float4(y * inverse * tsg_gdn_load(norm + 4 * lane) * gate);
    }
}
template [[host_name("tsg_gdn_step_window_8")]] kernel decltype(tsg_gdn_step_window<8, 8>) tsg_gdn_step_window<8, 8>;
template [[host_name("tsg_gdn_step_window_16")]] kernel decltype(tsg_gdn_step_window<16, 8>) tsg_gdn_step_window<16, 8>;

// ---- the commit of windows, of any layers and sequences: the state over the kept rows of its saved inputs, in the order of the path,
// and the convolution window after them. Grid {value heads, windows}, eight simdgroups.

kernel void tsg_gdn_step_fold(constant tsg_gdn_step_args& a [[buffer(0)]], constant tsg_gdn_step_sequence* sequences [[buffer(1)]],
                              constant uint* path [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constant tsg_gdn_step_sequence& of = sequences[tg.y];
    const uint head = tg.x, key_head = head % a.key_heads, K = a.key_heads * TSG_GDN_S, V = a.value_heads * TSG_GDN_S, kept = of.kept;
    device float* state = of.state;
    device float* window = of.window;
    device const float* history = of.history;
    device const float* saved = of.saved;
    device const float* saved_k = saved + ulong(of.saved_rows) * K;
    device const float* saved_v = saved_k + ulong(of.saved_rows) * K;
    device const float* saved_g = saved_v + ulong(of.saved_rows) * V;
    device const float* saved_b = saved_g + ulong(of.saved_rows) * a.value_heads;
    for (uint first = 16 * sg; first < 16u * sg + 16; first += 8)
    {
        const uint cell = head * TSG_GDN_S + first + lane / 4;
        device float* cells = state + ulong(cell) * TSG_GDN_S + 32 * (lane % 4);
        tsg_gdn_cells s;
        s.load(cells);
        for (uint i = 0; i < kept; ++i)
        {
            const ulong r = path[i];
            s.advance((device const packed_float4*)(saved_k + r * K + key_head * TSG_GDN_S + 32 * (lane % 4)), saved_v[r * V + cell],
                      exp(saved_g[r * a.value_heads + head]), saved_b[r * a.value_heads + head]);
        }
        s.store(cells);
    }
    // The three newest inputs of [the window before | the path's rows], a simdgroup for q's channels, k's and the head's v.
    if (sg >= 3 || (sg < 2 && head >= a.key_heads)) return;
    const uint pitch = 3 + of.rows, first = sg * K + (sg < 2 ? key_head : head) * TSG_GDN_S + 4 * lane;
#pragma unroll
    for (uint channel = first; channel < first + 4; ++channel)
#pragma unroll
        for (uint e = 0; e < 3; ++e)
        {
            const uint at = kept + e;
            window[3 * channel + e] = history[ulong(channel) * pitch + (at < 3 ? at : 3 + path[at - 3])];
        }
}

// ---- floats of one state to another's cells. Grid {groups of 1,024, copies}, 256 threads.

struct tsg_gdn_step_copy
{
    device const float* from;
    device float* to;
    ulong floats;   // a multiple of 4
};

kernel void tsg_gdn_step_copies(constant tsg_gdn_step_copy* copies [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort thread_index [[thread_index_in_threadgroup]])
{
    constant tsg_gdn_step_copy& c = copies[tg.y];
    const ulong at = ulong(tg.x) * 1024 + 4 * thread_index;
    if (at < c.floats) *(device packed_float4*)(c.to + at) = *(device const packed_float4*)(c.from + at);
}
