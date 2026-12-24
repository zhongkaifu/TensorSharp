// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// eng/metal-kquant-bench's probe kernels, compiled behind TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal (its formats):
// dense few-row products W x of a block-quantized weight in one pass over the weight, a lane a weight row, an F32 chain a
// row of activations. Not used by TensorSharp: ggml-metal v1.3.0's few-row kernels read a dense weight as fast or faster at
// every row count on an M5 Pro (README.md); the routed-expert kernel's pairs are checked against the one-row kernel here.

struct TsgKqArgs
{
    int M, N, K;       // activation rows, weight rows, weight columns
    int ld_x, ld_y;    // floats between rows of x and of dst
    int row_bytes;     // bytes between weight rows
};

// ---- dst for up to R rows: a threadgroup a tile of 32 weight rows, a lane a weight row, which decodes a step's codes once
// and multiplies them into each row of activations: an F32 chain of four lanes a step (fma), then the step's sum times its
// scale. The simdgroups take the steps in turn and add their sums in order (their number is the product's own, a function of
// K: tsg_metal_kq.mm).
template <typename F, int R>
kernel void tsg_kq_gemv(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                        constant TsgKqArgs& a [[buffer(3)]], threadgroup float* part [[threadgroup(0)]],
                        uint tile [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort nt [[threads_per_threadgroup]])
{
    constexpr int Step = F::Step, Q = Step / 4, Unit = F::Unit, US = Unit / Step;
    const int SG = nt / 32, units = a.K / Unit;
    const int n = int(tile) * 32 + lane;
    device const uchar* row = W + long(min(n, a.N - 1)) * a.row_bytes;   // a last tile's lanes past N repeat row N - 1
    float sum[R];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; r++) sum[r] = 0.0f;
    for (int u = sg; u < units; u += SG)
    {
        const int k = u * Unit;
        float4 q[Unit / 4];
        float2 co[US];
        F::unit(row, k, q, co);
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; r++)
        {
            if (r >= a.M) continue;
            device const packed_float4* xr = (device const packed_float4*) (X + long(r) * a.ld_x + k);
            float o = sum[r];
            _Pragma("clang loop unroll(full)")
            for (int st = 0; st < US; st++)
            {
                float4 v = float4(xr[st * Q]);
                float4 s = q[st * Q] * v, t = v;
                _Pragma("clang loop unroll(full)")
                for (int i = 1; i < Q; i++)
                {
                    v = float4(xr[st * Q + i]);
                    s = fma(q[st * Q + i], v, s);
                    if (F::Offset != 0) t += v;
                }
                o = fma(co[st].x, (s.x + s.y) + (s.z + s.w), o);
                if (F::Offset != 0) o = fma(-co[st].y, (t.x + t.y) + (t.z + t.w), o);
            }
            sum[r] = o;
        }
    }
    if (SG > 1)
    {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; r++) part[(sg * R + r) * 32 + lane] = sum[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
    }
    if (n >= a.N) return;
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; r++)
    {
        if (r >= a.M) continue;
        float s = sum[r];
        for (int j = 1; j < SG; j++) s += part[(j * R + r) * 32 + lane];
        C[long(r) * a.ld_y + n] = s;
    }
}

#define TSG_KQ_GEMV(FMT, F, R) \
    template [[host_name("tsg_kq_" FMT "_gemv" #R)]] kernel void tsg_kq_gemv<F, R>(device const float*, device const uchar*, device float*, \
        constant TsgKqArgs&, threadgroup float*, uint, ushort, ushort, ushort);
#define TSG_KQ_GEMVS(FMT, F) TSG_KQ_GEMV(FMT, F, 1) TSG_KQ_GEMV(FMT, F, 2) TSG_KQ_GEMV(FMT, F, 4) TSG_KQ_GEMV(FMT, F, 8) TSG_KQ_GEMV(FMT, F, 16)
TSG_KQ_GEMVS("q8_0", TsgKqQ8_0)
TSG_KQ_GEMVS("q4_k", TsgKqQ4_K)
TSG_KQ_GEMVS("q5_k", TsgKqQ5_K)
TSG_KQ_GEMVS("q6_k", TsgKqQ6_K)
