// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The n-gram layer of a prompt's rows (TSG_GRAPH_STEP_NGRAM), behind the products that make a row's value v, one vector of n floats, and
// its key k, a vector for each of its hc streams x, out of its n-grams' embeddings. For every stream, with gammas of its own for each norm:
//   score = <normed k, normed x> / sqrt(n),   gate = sigmoid(sign(score) sqrt(max(|score|, floor))),   u = normed(v gate),
//   x + v gate + silu(sum over the taps i of tap_i * u of the row (taps - 1 - i) * distance before).
// The rows before a sequence's first in the step are its history, kept as u. v gate is v up to a factor, and so is its norm: a row's gate
// and the factor of its u are all that the second pass needs of the first. That one writes the new streams, and from the same values what
// the next read makes of them first (tsg_step_rows.metal, tsg_rows_hc_write_normed); beside it the rows go that will be the history.
struct TsgNgramArgs { uint n, hc, first, rows, taps, distance, past; float eps, floor, next_eps; };

static inline float4 tsg_ngram_four(device const float* p) { return float4(*(device const packed_float4*)p); }

// One stream of a row a threadgroup of 256, as in the write.
kernel void tsg_ngram_gates(constant TsgNgramArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* value [[buffer(2)]],
                            device const float* key [[buffer(3)]], device const float* key_gamma [[buffer(4)]], device const float* x_gamma [[buffer(5)]],
                            device float2* gates [[buffer(6)]], threadgroup float4* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint stream = tg.y * a.hc + tg.x;
    float4 sums = 0.0f;   // of the squares of x and of k, of their products under the gammas, of the squares of v
    for (uint i = uint(tid) * 4; i < a.n; i += 1024)
    {
        const float4 p = tsg_ngram_four(x + ulong(stream) * a.n + i), q = tsg_ngram_four(key + ulong(stream) * a.n + i), v = tsg_ngram_four(value + ulong(tg.y) * a.n + i);
        sums += float4(dot(p, p), dot(q, q), dot(p * tsg_ngram_four(x_gamma + tg.x * a.n + i), q * tsg_ngram_four(key_gamma + tg.x * a.n + i)), dot(v, v));
    }
    sums = simd_sum(sums);
    if (lane == 0) parts[sg] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    sums = 0.0f;
#pragma unroll
    for (ushort q = 0; q < 8; ++q) sums += parts[q];
    const float n = float(a.n), score = sums.z / (sqrt(sums.x / n + a.eps) * sqrt(sums.y / n + a.eps)) / sqrt(n);
    const float gate = 1.0f / (1.0f + exp(-sign(score) * sqrt(max(abs(score), a.floor))));
    gates[stream] = float2(gate, gate / sqrt(gate * gate * (sums.w / n) + a.eps));
}

// The rows of one sequence, those of the step from `first` on: one stream of a row a threadgroup of 256, `Q` quads of it a thread.
template <ushort Q>
kernel void tsg_ngram_rows(constant TsgNgramArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* value [[buffer(2)]],
                           device const float2* gates [[buffer(3)]], device const float* gamma [[buffer(4)]], device const float* taps [[buffer(5)]],
                           device const float* past [[buffer(6)]], device float* out [[buffer(7)]], device const float* next [[buffer(8)]], device half* normed [[buffer(9)]],
                           threadgroup float* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint t = a.first + tg.y, width = a.hc * a.n;
    const ulong stream = (ulong(t) * a.hc + tg.x) * a.n;
    const float gate = gates[t * a.hc + tg.x].x;
    float4 v[Q];
    float sum = 0.0f;
#pragma unroll
    for (ushort q = 0; q < Q; ++q)
    {
        const uint i = uint(tid) * 4 + 1024 * q, channel = tg.x * a.n + i;
        if (i >= a.n) continue;
        const float4 scale = tsg_ngram_four(gamma + channel);
        float4 c = 0.0f;
        for (uint k = 0; k < a.taps; ++k)
        {
            const uint back = (a.taps - 1 - k) * a.distance;
            const float4 u = tg.y >= back ? tsg_ngram_four(value + ulong(t - back) * a.n + i) * gates[(t - back) * a.hc + tg.x].y * scale
                                          : tsg_ngram_four(past + ulong(a.past + tg.y - back) * width + channel);
            c += u * tsg_ngram_four(taps + k * width + channel);
        }
        v[q] = tsg_ngram_four(x + stream + i) + (tsg_ngram_four(value + ulong(t) * a.n + i) * gate + c / (1.0f + exp(-c)));
        *(device packed_float4*)(out + stream + i) = packed_float4(v[q]);
        sum += dot(v[q], v[q]);
    }
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
#pragma unroll
    for (ushort q = 0; q < 8; ++q) sum += parts[q];
    const float factor = 1.0f / sqrt(sum / float(a.n) + a.next_eps);
#pragma unroll
    for (ushort q = 0; q < Q; ++q)
    {
        const uint i = uint(tid) * 4 + 1024 * q;
        if (i < a.n) *(device half4*)(normed + stream + i) = half4(v[q] * factor * tsg_ngram_four(next + tg.x * a.n + i));
    }
}
template [[host_name("tsg_ngram_rows_2")]] kernel decltype(tsg_ngram_rows<2>) tsg_ngram_rows<2>;
template [[host_name("tsg_ngram_rows_4")]] kernel decltype(tsg_ngram_rows<4>) tsg_ngram_rows<4>;
template [[host_name("tsg_ngram_rows_8")]] kernel decltype(tsg_ngram_rows<8>) tsg_ngram_rows<8>;

// The last `past` rows of [history | the sequence's rows], four floats of one a thread: beside the pass that still reads the history, so
// not yet in its place, where tsg_ngram_kept puts them.
kernel void tsg_ngram_past(constant TsgNgramArgs& a [[buffer(0)]], device const float* value [[buffer(1)]], device const float2* gates [[buffer(2)]],
                           device const float* gamma [[buffer(3)]], device const float* past [[buffer(4)]], device float* out [[buffer(5)]], uint2 at [[thread_position_in_grid]])
{
    const uint channel = at.x * 4, c = channel / a.n, width = a.hc * a.n, row = a.rows + at.y;
    const uint t = a.first + row - a.past;
    *(device packed_float4*)(out + at.y * width + channel) = packed_float4(row >= a.past
        ? tsg_ngram_four(value + ulong(t) * a.n + (channel - c * a.n)) * gates[t * a.hc + c].y * tsg_ngram_four(gamma + channel)
        : tsg_ngram_four(past + row * width + channel));
}
kernel void tsg_ngram_kept(device const packed_float4* rows [[buffer(0)]], device packed_float4* past [[buffer(1)]], uint at [[thread_position_in_grid]])
{
    past[at] = rows[at];
}
