// A QSA layer's attention for a prompt's rows over each row's chosen cells alone, for devices without the tensor API (TensorSharp's;
// TSG_METAL_SELECTED_ATTENTION, tsm_moe.h; tsg_prompt_attn.metal is the one with it): the choice as ascending lists of cells
// (tsm_qsa_compact from its attention mask, tsm_qsa_compact_picks from what it was chosen from), the queries in halves
// (tsm_qsa_q_half), then the attention (tsm_qsa_attn).

constant constexpr uint kQsaThreads = 256;

// A selection given as its attention mask (the runtime's GraphOp.TopKMask: the chosen cells keep the mask's value,
// the rest are -inf) as tsm_qsa_attn's lists: idx [T][width] = each token's finite cells in ascending order, cnt [T] =
// their number (at most width). grid (T), 256 threads.
struct TsmQsaCompactArgs {
    uint n_tok;
    uint n_cells;
    uint width;
    uint pad;
};

kernel void tsm_qsa_compact(device const half* mask [[buffer(0)]], device int* idx [[buffer(1)]], device int* cnt [[buffer(2)]],
                            constant TsmQsaCompactArgs& a [[buffer(3)]],
                            uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_kept[kQsaThreads / 32];
    const uint n = a.n_cells;
    device const half* row = mask + ulong(t) * n;
    device int* irow = idx + ulong(t) * a.width;
    uint base = 0;
    for (uint c0 = 0; c0 < n; c0 += kQsaThreads) {
        const uint c = c0 + tid;
        const uint keep = (c < n && isfinite(float(row[c]))) ? 1u : 0u;
        const uint before_in_sg = simd_prefix_exclusive_sum(keep);
        const uint sg_total = simd_sum(keep);
        if (lane == 0) sg_kept[sg] = sg_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = base + before_in_sg, tile = 0;
        for (uint i = 0; i < kQsaThreads / 32; ++i) {
            if (i < sg) before += sg_kept[i];
            tile += sg_kept[i];
        }
        if (keep != 0u && before < a.width) irow[before] = int(c);
        base += tile;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) cnt[t] = int(min(base, a.width));
}

struct TsmQsaCompactPicksArgs {
    uint n_cells, width, n_top, n_pick, n_block, n_extra, words;
    uint pick_stride, score_stride, block_stride, extra_stride;
};

static inline void tsm_qsa_keep_cell(threadgroup atomic_uint* kept, device const half* mask,
                                     int cell, uint first, uint end) {
    if (uint(cell) >= first && uint(cell) < end && isfinite(float(mask[cell]))) {
        const uint offset = uint(cell) - first;
        atomic_fetch_or_explicit(kept + offset / 32, 1u << (offset % 32), memory_order_relaxed);
    }
}

// Expand the live picks of ggml's TopKMask directly into the ascending list consumed by attention.
// The bitset deduplicates picks, overlapping blocks, and extra cells before the width is applied.
kernel void tsm_qsa_compact_picks(device const half* mask [[buffer(0)]], device const int* picks [[buffer(1)]],
                                 device const float* scores [[buffer(2)]], device const int* blocks [[buffer(3)]],
                                 device const int* extra [[buffer(4)]], device int* idx [[buffer(5)]],
                                 device int* cnt [[buffer(6)]], constant TsmQsaCompactPicksArgs& a [[buffer(7)]],
                                 threadgroup atomic_uint* kept [[threadgroup(0)]],
                                 uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_kept[kQsaThreads / 32];
    device const half* mrow = mask + ulong(t) * a.n_cells;
    device const int* prow = picks + ulong(t) * a.pick_stride;
    device const float* srow = scores + ulong(t) * a.score_stride;
    device const int* erow = extra + ulong(t) * a.extra_stride;
    device int* irow = idx + ulong(t) * a.width;
    uint base = 0;
    for (uint first = 0; first < a.n_cells && base < a.width; first += a.words * 32) {
        const uint end = min(a.n_cells, first + a.words * 32);
        const uint words = (end - first + 31) / 32;
        for (uint word = tid; word < words; word += kQsaThreads)
            atomic_store_explicit(kept + word, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < a.n_top; i += kQsaThreads) {
            const int pick = prow[i];
            // Metal TopKMask keeps +inf scores and drops NaN and -inf.
            if (uint(pick) >= a.n_pick || (a.score_stride && !(srow[pick] > -INFINITY))) continue;
            if (a.n_block) {
                device const int* block = blocks + ulong(pick) * a.block_stride;
                for (uint j = 0; j < a.n_block; ++j) tsm_qsa_keep_cell(kept, mrow, block[j], first, end);
            } else {
                tsm_qsa_keep_cell(kept, mrow, pick, first, end);
            }
        }
        for (uint i = tid; i < a.n_extra; i += kQsaThreads)
            tsm_qsa_keep_cell(kept, mrow, erow[i], first, end);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint words_per_thread = (words + kQsaThreads - 1) / kQsaThreads;
        const uint lo = min(uint(tid) * words_per_thread, words), hi = min(lo + words_per_thread, words);
        uint mine = 0;
        for (uint word = lo; word < hi; ++word) mine += popcount(atomic_load_explicit(kept + word, memory_order_relaxed));
        uint before = base + simd_prefix_exclusive_sum(mine);
        const uint sg_total = simd_sum(mine);
        if (lane == 0) sg_kept[sg] = sg_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint group = 0; group < kQsaThreads / 32; ++group) {
            if (group < sg) before += sg_kept[group];
            base += sg_kept[group];
        }
        for (uint word = lo; word < hi && before < a.width; ++word) {
            uint bits = atomic_load_explicit(kept + word, memory_order_relaxed);
            for (; bits && before < a.width; bits &= bits - 1)
                irow[before++] = int(first + word * 32 + ctz(bits));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) cnt[t] = int(min(base, a.width));
}

// ---- tsm_qsa_attn: a QSA layer's attention for a prompt chunk over each token's selected cells only (the list
// tsm_qsa_compact writes), instead of every cell of the window. One threadgroup per (token, kv head), 4 simdgroups: the
// kv head's query heads are the rows of the products (up to 16; Flash Next has 12), the cells come 32 at a time,
// gathered from the cache into threadgroup memory:
//   S[16 x 32] = Q . K^T (half operands, float accumulation), s = S * scale + mask, online softmax in float,
//   O[16 x 256] = diag(alpha) . O + P . V (P half), O in each simdgroup's registers (64 columns each)
// q [D][T][H] (ggml's [D, T, H], F32), the cache [D, cells, kv heads] (F16, strides in elements), idx [T][W] and cnt [T],
// the mask [T][cells] (F16), out [T][H][D] (ggml's flash-attention layout [D, H, T]).
struct TsmQsaAttnArgs {
    uint n_tok;
    uint n_head;
    uint n_head_kv;
    uint n_cells;        // the mask's row length
    uint width;          // idx's row length
    uint k_row, k_head;  // K's strides in elements (cell, kv head)
    uint v_row, v_head;
    float scale;
    uint pad0, pad1;
};

constant constexpr short kAttnD = 256, kAttnC = 32, kAttnR = 16;

// The queries as the attention kernels read them: half, per (token, kv head) 16 rows (its query heads, then zeros),
// qh[t][g][r][d]. grid (16, T, kv heads), 256 threads (D = 256).
kernel void tsm_qsa_q_half(device const float* q [[buffer(0)]], device half* qh [[buffer(1)]],
                           constant TsmQsaAttnArgs& a [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    const uint r = tg.x, t = tg.y, g = tg.z, T = a.n_tok, hpg = a.n_head / a.n_head_kv;
    qh[((ulong(t) * a.n_head_kv + g) * 16 + r) * 256 + tid] =
        r < hpg ? half(q[(ulong(g * hpg + r) * T + t) * 256 + tid]) : half(0.0f);
}

kernel void tsm_qsa_attn(device const half* qd [[buffer(0)]], device const half* kc [[buffer(1)]],
                         device const half* vc [[buffer(2)]], device const int* idx [[buffer(3)]],
                         device const int* cnt [[buffer(4)]], device const half* mask [[buffer(5)]],
                         device float* out [[buffer(6)]], constant TsmQsaAttnArgs& a [[buffer(7)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half kv[kAttnC * kAttnD];          // 16 KB: K, then V, then O's rows at the end (as float)
    threadgroup float st[kAttnR * kAttnC];         //  2 KB: S
    threadgroup half pt[kAttnR * kAttnC];          //  1 KB: P
    threadgroup float dg[2 * 64];                  //  diag(alpha) for the two row tiles
    threadgroup int cells[kAttnC];
    threadgroup float lsum[kAttnR];
    threadgroup int rescale;

    const uint t = tg.x, g = tg.y, H = a.n_head, hpg = H / a.n_head_kv, T = a.n_tok;
    const int n_sel = cnt[t];

    // Q tiles straight from the half copy (L1-resident across the chunks): the (token, kv head)'s 16 rows.
    device const half* qrow = qd + (ulong(t) * a.n_head_kv + g) * kAttnR * kAttnD;
    const ulong qstride = kAttnD;
    for (uint i = tid; i < 2 * 64; i += 128) dg[i] = 0.0f;

    // Each simdgroup owns O columns [64 sg, 64 sg + 64): 2 row tiles x 8 column tiles.
    simdgroup_float8x8 o[2][8];
    for (short r = 0; r < 2; ++r)
        for (short j = 0; j < 8; ++j) o[r][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Softmax lanes: row = tid / 8 (this simdgroup's rows 4 sg .. 4 sg + 3), columns (tid % 8) * 4 .. + 3.
    const ushort srow = tid >> 3, scol = (tid & 7) * 4;
    const bool row_valid = srow < hpg;
    float m_run = -INFINITY, l_run = 0.0f;

    device const int* row_idx = idx + ulong(t) * a.width;
    device const half* mrow = mask + ulong(t) * a.n_cells;
    device const half* kbase = kc + ulong(g) * a.k_head;
    device const half* vbase = vc + ulong(g) * a.v_head;

    for (int c0 = 0; c0 < n_sel; c0 += kAttnC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < kAttnC) cells[tid] = c0 + int(tid) < n_sel ? row_idx[c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // K rows: 4 threads a row, 64 halves each (cells past the list are zero).
        {
            const ushort r = tid >> 2, part = (tid & 3) * 64;
            const int cell = cells[r];
            threadgroup half4* dst = (threadgroup half4*)(kv + r * kAttnD + part);
            if (cell >= 0) {
                device const half4* src = (device const half4*)(kbase + ulong(cell) * a.k_row + part);
                for (short i = 0; i < 16; ++i) dst[i] = src[i];
            } else {
                for (short i = 0; i < 16; ++i) dst[i] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S: simdgroup sg computes cell tile sg for both row tiles.
        {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (short d0 = 0; d0 < kAttnD; d0 += 8) {
                simdgroup_half8x8 kt, q0, q1;
                simdgroup_load(kt, kv + (sg * 8) * kAttnD + d0, kAttnD, ulong2(0, 0), true);
                simdgroup_load(q0, qrow + d0, qstride);
                simdgroup_load(q1, qrow + 8 * qstride + d0, qstride);
                simdgroup_multiply_accumulate(s0, q0, kt, s0);
                simdgroup_multiply_accumulate(s1, q1, kt, s1);
            }
            simdgroup_store(s0, st + 0 * kAttnC + sg * 8, kAttnC);
            simdgroup_store(s1, st + 8 * kAttnC + sg * 8, kAttnC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Online softmax over this chunk's 32 cells. The reference max moves only when a row's max passes it by more
        // than 8 (P = exp(s - m) <= e^8 stays in half's range): most chunks then leave O as it is (no rescale).
        if (tid == 0) rescale = 0;
        {
            float x[4];
            float mx = -INFINITY;
            for (short j = 0; j < 4; ++j) {
                const int cell = cells[scol + j];
                float v = -INFINITY;
                if (row_valid && cell >= 0) v = st[srow * kAttnC + scol + j] * a.scale + float(mrow[cell]);
                x[j] = v;
                mx = max(mx, v);
            }
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const bool move = mx > m_run + 8.0f;
            const float m_new = move ? mx : m_run;
            const float alpha = move ? exp(m_run - m_new) : 1.0f;   // m_run = -inf: 0 (O is still zero)
            float ps = 0.0f;
            for (short j = 0; j < 4; ++j) {
                const float p = m_new == -INFINITY ? 0.0f : exp(x[j] - m_new);
                pt[srow * kAttnC + scol + j] = half(p);
                ps += p;
            }
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            l_run = l_run * alpha + ps;
            m_run = m_new;
            if ((tid & 7) == 0) {
                dg[(srow / 8) * 64 + (srow % 8) * 9] = alpha;   // diagonal entry (srow % 8, srow % 8)
                if (move) rescale = 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // V rows into the same buffer.
        {
            const ushort r = tid >> 2, part = (tid & 3) * 64;
            const int cell = cells[r];
            threadgroup half4* dst = (threadgroup half4*)(kv + r * kAttnD + part);
            if (cell >= 0) {
                device const half4* src = (device const half4*)(vbase + ulong(cell) * a.v_row + part);
                for (short i = 0; i < 16; ++i) dst[i] = src[i];
            } else {
                for (short i = 0; i < 16; ++i) dst[i] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // O = diag(alpha) . O + P . V over this simdgroup's 64 columns.
        {
            simdgroup_float8x8 d0m, d1m;
            simdgroup_load(d0m, dg + 0, 8);
            simdgroup_load(d1m, dg + 64, 8);
            simdgroup_half8x8 p0[4], p1[4];
            for (short k = 0; k < 4; ++k) {
                simdgroup_load(p0[k], pt + 0 * kAttnC + k * 8, kAttnC);
                simdgroup_load(p1[k], pt + 8 * kAttnC + k * 8, kAttnC);
            }
            const bool scale_o = rescale != 0;
            for (short j = 0; j < 8; ++j) {
                const short col = sg * 64 + j * 8;
                simdgroup_float8x8 a0 = o[0][j], a1 = o[1][j];
                if (scale_o) {
                    simdgroup_multiply(a0, d0m, o[0][j]);
                    simdgroup_multiply(a1, d1m, o[1][j]);
                }
                for (short k = 0; k < 4; ++k) {
                    simdgroup_half8x8 vt;
                    simdgroup_load(vt, kv + (k * 8) * kAttnD + col, kAttnD);
                    simdgroup_multiply_accumulate(a0, p0[k], vt, a0);
                    simdgroup_multiply_accumulate(a1, p1[k], vt, a1);
                }
                o[0][j] = a0;
                o[1][j] = a1;
            }
        }
    }
    // O / l into out[t][head][d].
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 7) == 0) lsum[srow] = l_run;
    threadgroup float* of = (threadgroup float*)kv;   // 16 x 256 floats = 16 KB
    for (short j = 0; j < 8; ++j) {
        simdgroup_store(o[0][j], of + 0 * kAttnD + sg * 64 + j * 8, kAttnD);
        simdgroup_store(o[1][j], of + 8 * kAttnD + sg * 64 + j * 8, kAttnD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < hpg * kAttnD; i += 128) {
        const uint r = i / kAttnD, d = i % kAttnD;
        const float l = lsum[r];
        out[(ulong(t) * H + g * hpg + r) * kAttnD + d] = l > 0.0f ? of[r * kAttnD + d] / l : 0.0f;
    }
}
