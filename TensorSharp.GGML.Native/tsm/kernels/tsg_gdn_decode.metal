// A gated delta-net layer's decode step over several sequences at once on ggml-metal (tsg_gdn_batch.h's
// TSG_GDN_DECODE_CONVS and TSG_GDN_DECODE_SCANS; tsg_metal_gdn.mm runs them). Each sequence's conv window and recurrent
// state is a tensor of its own, reached through a table of device addresses, so one dispatch serves every sequence
// where ggml's ssm_conv and gated_delta_net (which read one contiguous state per batch) ran some twenty kernels a
// sequence and layer. The arithmetic is ggml-metal's at the build revision, statement for statement, and the library is
// compiled with ggml-metal's options (fast math), so the results equal its per-sequence kernels' bit for bit:
//   the convolution = kernel_ssm_conv_f32_f32_4 (ssm.metal; taps a multiple of 4) or kernel_ssm_conv_f32_f32,
//   the scan        = kernel_gated_delta_net_impl<S_v / 32> (gated_delta_net.metal) for one token, a scalar gate (G = 1),
//                     one state slot (K = 1) and no replay, its state read from and written back to the sequence's own.
// ggml (MIT, ggml-org/ggml) is used through its public kernels' arithmetic only; nothing of it is modified.

#define TSG_GDN_BATCH_MAX 64

// ggml-metal's (kernels/common.h)
#ifndef FOR_UNROLL
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
#endif

// The sequences' windows or states (tsg_gdn_batch's leaves), in sequence order.
struct tsg_gdn_table
{
    device float * p[TSG_GDN_BATCH_MAX];
};

constant int   FC_tsg_gdn_taps [[function_constant(0)]];   // the convolution's taps
constant short FC_tsg_gdn_sv   [[function_constant(1)]];   // S_v (= S_k), a multiple of 32

struct tsg_gdn_conv_args
{
    uint64_t x_row;      // floats between two sequences' rows of x
    int32_t  channels;
    int32_t  n;
};

// A thread a channel of a sequence's row: the convolution over [its window | the row], then the window advanced past the
// row in place (each window element is read and written by its own thread).
kernel void tsg_gdn_decode_conv(
        constant tsg_gdn_conv_args & args [[buffer(0)]],
        device const float * x            [[buffer(1)]],
        device const float * kw           [[buffer(2)]],
        device       float * y            [[buffer(3)]],
        constant tsg_gdn_table & windows  [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint2 tpitg [[thread_position_in_threadgroup]],
        uint2   ntg [[threads_per_threadgroup]])
{
    const int nc = FC_tsg_gdn_taps;
    const int hist = nc - 1;
    const int ir = tgpig.x * ntg.x + tpitg.x;   // the channel
    const int s = tgpig.y;                      // the sequence
    if (ir >= args.channels) return;

    device float * w = windows.p[s] + (uint64_t) ir * hist;
    float in[8];
    for (int j = 0; j < hist; ++j) in[j] = w[j];
    in[hist] = x[(uint64_t) s * args.x_row + ir];

    float sumf = 0.0f;
    if (nc % 4 == 0) {
        // kernel_ssm_conv_f32_f32_4
        device const float4 * c = (device const float4 *) (kw + (uint64_t) ir * nc);
        FOR_UNROLL (int i0 = 0; i0 < nc/4; ++i0) {
            sumf += dot(float4(in[4*i0 + 0], in[4*i0 + 1], in[4*i0 + 2], in[4*i0 + 3]), c[i0]);
        }
    } else {
        // kernel_ssm_conv_f32_f32
        device const float * c = kw + (uint64_t) ir * nc;
        FOR_UNROLL (int i0 = 0; i0 < nc; ++i0) {
            sumf += in[i0] * c[i0];
        }
    }
    y[(uint64_t) s * args.channels + ir] = sumf;

    for (int j = 0; j < hist; ++j) w[j] = in[j + 1];
}

struct tsg_gdn_scan_args
{
    // Strides in floats: a head and a sequence of each operand.
    int64_t q_head, q_seq;
    int64_t k_head, k_seq;
    int64_t v_head, v_seq;
    int64_t g_head, g_seq;
    int64_t b_head, b_seq;
    int32_t k_heads;
    int32_t v_heads;
};

// Grid (S_v / NSG, vHeads, sequences), threadgroup (32, NSG): kernel_gated_delta_net_impl's, one simdgroup a state row
// (the transposed state's: M[i20][is] = S[is][i20], contiguous), each lane NSG of its values.
template<short NSG>
kernel void tsg_gdn_decode_scan_impl(
        constant tsg_gdn_scan_args & args [[buffer(0)]],
        device const float * q            [[buffer(1)]],
        device const float * k            [[buffer(2)]],
        device const float * v            [[buffer(3)]],
        device const float * g            [[buffer(4)]],
        device const float * b            [[buffer(5)]],
        device       float * dst          [[buffer(6)]],
        constant tsg_gdn_table & states   [[buffer(7)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
#define S_v FC_tsg_gdn_sv

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // the sequence
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.k_heads;

    const float scale = 1.0f / sqrt((float)S_v);

    // the sequence's state [S_v, S_v, H], stored transposed: row i20 is contiguous
    const uint state_base = i21*S_v*S_v + i20*S_v;
    device float * s_ptr = states.p[i23] + state_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = dst + (i23*args.v_heads + i21)*S_v + i20;

    device const float * q_ptr = q + i23*args.q_seq + i01*args.q_head;
    device const float * k_ptr = k + i23*args.k_seq + i01*args.k_head;
    device const float * v_ptr = v + i23*args.v_seq + i21*args.v_head;

    device const float * b_ptr = b + i23*args.b_seq + i21*args.b_head;
    device const float * g_ptr = g + i23*args.g_seq + i21*args.g_head;

    {
        float s_k = 0.0f;

        const float g_exp = exp(g_ptr[0]);

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] *= g_exp;

            s_k += ls[j]*k_ptr[is];
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[0] = y*scale;
        }
    }

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        s_ptr[is] = ls[j];
    }

#undef S_v
}

typedef decltype(tsg_gdn_decode_scan_impl<4>) tsg_gdn_decode_scan_t;

template [[host_name("tsg_gdn_decode_scan_1")]] kernel tsg_gdn_decode_scan_t tsg_gdn_decode_scan_impl<1>;
template [[host_name("tsg_gdn_decode_scan_2")]] kernel tsg_gdn_decode_scan_t tsg_gdn_decode_scan_impl<2>;
template [[host_name("tsg_gdn_decode_scan_4")]] kernel tsg_gdn_decode_scan_t tsg_gdn_decode_scan_impl<4>;
