// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A decode step's rows into and out of each sequence's own F16 caches (tsg_metal_decode_attn.mm): ggml-metal's
// kernel_set_rows_f (kernels/quantize.metal) and F16 kernel_get_rows for every sequence in one dispatch.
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

struct tsg_row_lane
{
    device half * cache;            // rows of cache_width values
    device const char * cells;      // I64 [1] the row written, or I32 [rows] the rows read
};

struct tsg_row_args
{
    int32_t width;                  // the values of a row written or read
    int32_t cache_width;
    int32_t column;                 // the cache column they begin at (writes)
    int32_t rows;                   // a sequence's rows read
};

// Grid (width, 1, sequences): rows [width, sequences] into each sequence's cache.
kernel void tsg_decode_row_write(
        constant tsg_row_args & a      [[buffer(0)]],
        constant tsg_row_lane * lanes  [[buffer(1)]],
        device const float * rows      [[buffer(2)]],
        uint3 at [[thread_position_in_grid]])
{
    constant tsg_row_lane & lane = lanes[at.z];
    const uint64_t cell = (uint64_t) ((device const int64_t *) lane.cells)[0];
    lane.cache[cell*a.cache_width + a.column + at.x] = (half) rows[(uint64_t) at.z*a.width + at.x];
}

// Grid (width, rows, sequences): each sequence's cells, from the cache's first column on -> [width, rows * sequences].
kernel void tsg_decode_row_read(
        constant tsg_row_args & a      [[buffer(0)]],
        constant tsg_row_lane * lanes  [[buffer(1)]],
        device float * dst             [[buffer(2)]],
        uint3 at [[thread_position_in_grid]])
{
    constant tsg_row_lane & lane = lanes[at.z];
    const uint64_t cell = (uint64_t) ((device const int32_t *) lane.cells)[at.y];
    dst[((uint64_t) at.z*a.rows + at.y)*a.width + at.x] = lane.cache[cell*a.cache_width + at.x];
}
