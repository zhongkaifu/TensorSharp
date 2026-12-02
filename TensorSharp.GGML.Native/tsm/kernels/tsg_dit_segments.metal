// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A diffusion transformer's per-segment AdaLN modulation and gated residual on ggml_metal (tsg_metal_dit_segments.mm), in
// place of the ops GraphDitRegions records for them: per segment of the packed sequence a view, a MUL and two ADDs (one ADD
// for the residual) and the segments joined by CONCATs. One threadgroup a row reads its segment's modulation rows and
// writes the row once:
//
//   modulate   out = (n + n * mods[col + scale]) + mods[col + shift]      n: RMSNorm(x) * w, ggml's nodes
//   residual   out = base + u * mods[col + gate]
//
// with each multiply and each add rounded on its own, in the ops' order (ggml-metal's kernel_bin computes one of them a
// kernel, so nothing there is contracted). Compiled in safe math and with contraction off, so the results are the ops'
// bit for bit. The segment table holds {start, end, column, 0} rows, sorted and covering every row.

struct tsg_dit_seg_args
{
    int64_t hidden;     // a row's length, in elements of the kernel's type (float or float4); so are the strides
    int64_t a_rs;       // n's (modulate) or base's (residual) row stride
    int64_t m_rs;       // the modulation matrix's row (column of mods) stride
    int64_t u_rs;       // the residual's update row stride (unused by the modulation)
    int64_t o_rs;       // the result's row stride
    int32_t nseg;
    int32_t i0;         // modulate: shift; residual: gate
    int32_t i1;         // modulate: scale
    int32_t pad;
};

static inline int tsg_dit_seg_col(constant int4* segs, int nseg, int row)
{
    int col = segs[nseg - 1].z;
    for (int i = 0; i < nseg; i++)
        if (row >= segs[i].x && row < segs[i].y) { col = segs[i].z; break; }
    return col;
}

template <typename T>
kernel void tsg_dit_seg_modulate(
        constant tsg_dit_seg_args & args [[buffer(0)]],
        device const char * n            [[buffer(1)]],
        device const char * mods         [[buffer(2)]],
        device       char * out          [[buffer(3)]],
        constant int4  * segs            [[buffer(4)]],
        uint   row [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]])
{
#pragma clang fp contract(off)
    const int col = tsg_dit_seg_col(segs, args.nseg, int(row));
    device const T * x  = (device const T *) n + int64_t(row) * args.a_rs;
    device const T * sh = (device const T *) mods + int64_t(col + args.i0) * args.m_rs;
    device const T * sc = (device const T *) mods + int64_t(col + args.i1) * args.m_rs;
    device       T * y  = (device       T *) out + int64_t(row) * args.o_rs;
    for (int64_t c = tid; c < args.hidden; c += ntg)
    {
        const T v = x[c];
        const T p = v * sc[c];
        const T s = v + p;
        y[c] = s + sh[c];
    }
}

template <typename T>
kernel void tsg_dit_seg_residual(
        constant tsg_dit_seg_args & args [[buffer(0)]],
        device const char * base         [[buffer(1)]],
        device const char * mods         [[buffer(2)]],
        device       char * out          [[buffer(3)]],
        constant int4  * segs            [[buffer(4)]],
        device const char * u            [[buffer(5)]],
        uint   row [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]])
{
#pragma clang fp contract(off)
    const int col = tsg_dit_seg_col(segs, args.nseg, int(row));
    device const T * b = (device const T *) base + int64_t(row) * args.a_rs;
    device const T * d = (device const T *) u + int64_t(row) * args.u_rs;
    device const T * g = (device const T *) mods + int64_t(col + args.i0) * args.m_rs;
    device       T * y = (device       T *) out + int64_t(row) * args.o_rs;
    for (int64_t c = tid; c < args.hidden; c += ntg)
    {
        const T p = d[c] * g[c];
        y[c] = b[c] + p;
    }
}

typedef decltype(tsg_dit_seg_modulate<float>) tsg_dit_seg_modulate_t;
typedef decltype(tsg_dit_seg_residual<float>) tsg_dit_seg_residual_t;
template [[host_name("tsg_dit_seg_modulate_f32")]]   kernel tsg_dit_seg_modulate_t tsg_dit_seg_modulate<float>;
template [[host_name("tsg_dit_seg_modulate_f32_4")]] kernel tsg_dit_seg_modulate_t tsg_dit_seg_modulate<float4>;
template [[host_name("tsg_dit_seg_residual_f32")]]   kernel tsg_dit_seg_residual_t tsg_dit_seg_residual<float>;
template [[host_name("tsg_dit_seg_residual_f32_4")]] kernel tsg_dit_seg_residual_t tsg_dit_seg_residual<float4>;
