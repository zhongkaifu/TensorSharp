// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A decode step's K and V rows into each sequence's own F16 caches (tsg_metal_decode_attn.mm): ggml-metal's kernel_set_rows_f
// (kernels/quantize.metal) for every sequence, head and cache in one dispatch.
struct tsg_kv_lane
{
    device half * k;
    device half * v;
    device const int64_t * row;   // the cell the row goes to
    uint64_t cells;               // cells between two heads of the caches
};

struct tsg_kv_args
{
    int32_t dk, dv, heads;
    int32_t pad;
};

// Grid (columns, heads, sequences), a thread a column of both rows.
kernel void tsg_decode_kv_store(
        constant tsg_kv_args & a       [[buffer(0)]],
        constant tsg_kv_lane * lanes   [[buffer(1)]],
        device const float * k         [[buffer(2)]],   // [dk, heads, sequences]
        device const float * v         [[buffer(3)]],   // [dv, heads, sequences]
        uint3 at [[thread_position_in_grid]])
{
    constant tsg_kv_lane & lane = lanes[at.z];
    const uint64_t cell = (uint64_t) lane.row[0] + at.y*lane.cells;
    const uint64_t from = (uint64_t) at.z*a.heads + at.y;
    if ((int) at.x < a.dk) lane.k[cell*a.dk + at.x] = (half) k[from*a.dk + at.x];
    if ((int) at.x < a.dv) lane.v[cell*a.dv + at.x] = (half) v[from*a.dv + at.x];
}
