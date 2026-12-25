// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The small stages of a DFlash2 drafter's block, each one dispatch (TSG_GRAPH_DRAFT_CONV, TSG_GRAPH_DRAFT_WALK; tsg_metal_draft.mm runs
// them). As ggml's operators a block of eight rows is some 250 kernels of a few microseconds, most of them waiting for the one before.

inline float4 tsg_draft_load(device const float* p) { return float4(*(device const packed_float4*) p); }

struct tsg_draft_conv_args { uint hidden, block, taps, group, stride; };

// The dynamic grouped convolution over the rows of one or more blocks: row r is the sum over the taps t, up to the block's first row, of
// x[r - t] * base[t] + x[r - t] * delta[r][t][channel / group], with the operators' roundings.
kernel void tsg_draft_conv(constant tsg_draft_conv_args& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* deltas [[buffer(2)]],
                           device const float* base [[buffer(3)]], device float* out [[buffer(4)]], uint2 at [[thread_position_in_grid]])
{
#pragma clang fp contract(off) reassociate(off)
    const uint i = at.x * 4, row = at.y % a.block;
    device const float* delta = deltas + ulong(at.y) * a.stride + i / a.group;
    float4 sum = 0.0f;
    for (uint t = 0; t < a.taps && t <= row; ++t)
    {
        const float4 v = tsg_draft_load(x + ulong(at.y - t) * a.hidden + i);
        const float4 term = v * tsg_draft_load(base + t * a.hidden + i) + v * delta[t * (a.hidden / a.group)];
        sum = t == 0 ? term : sum + term;
    }
    *(device packed_float4*)(out + ulong(at.y) * a.hidden + i) = packed_float4(sum);
}

struct tsg_draft_walk_args { uint k, rank, positions, requests; };

// The greedy walk through the candidates' lattice of one request a threadgroup, a simdgroup of 32 lanes: at every position the score of
// candidate c is unary[c] + <predecessor * hidden, successor[c]>, the predecessor being the candidate that the position before chose (the
// block's anchor at the first). The first candidate of the highest score is chosen; out holds every position's token id, then every
// position's probability of its choice. The rows of a position are its requests', in order. A candidate's sum takes 32 / k lanes.
kernel void tsg_draft_walk(constant tsg_draft_walk_args& a [[buffer(0)]], device const float* unary [[buffer(1)]], device const float* ids [[buffer(2)]],
                           device const float* successors [[buffer(3)]], device const float* predecessors [[buffer(4)]], device const float* hidden [[buffer(5)]],
                           device const float* anchors [[buffer(6)]], device float* out [[buffer(7)]], uint request [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]])
{
    const uint c = lane % a.k, part = lane / a.k * 4, stride = 32 / a.k * 4;
    device const float* from = anchors + request * a.rank;
    for (uint e = 0; e < a.positions; ++e)
    {
        const uint row = e * a.requests + request;
        device const float *h = hidden + row * a.rank, *to = successors + (row * a.k + c) * a.rank;
        float edge = 0.0f;
        for (uint j = part; j < a.rank; j += stride) edge += dot(tsg_draft_load(from + j) * tsg_draft_load(h + j), tsg_draft_load(to + j));
        for (ushort d = a.k; d < 32; d *= 2) edge += simd_shuffle_xor(edge, d);
        const float score = unary[row * a.k + c] + edge, best = simd_max(score);
        const uint chosen = min(simd_min(score == best ? c : a.k), a.k - 1);
        const float mass = simd_sum(lane < a.k ? exp(score - best) : 0.0f);
        if (lane == 0)
        {
            out[row] = ids[row * a.k + chosen];
            out[a.positions * a.requests + row] = 1.0f / mass;
        }
        from = predecessors + (row * a.k + chosen) * a.rank;
    }
}
