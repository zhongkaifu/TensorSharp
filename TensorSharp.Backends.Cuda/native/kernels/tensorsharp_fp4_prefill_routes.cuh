// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
// Included after the existing FP4 product bodies. Only grouping and dispatch change: each expert's
// actual row count still selects its original Q8 GEMV, split-K 32/64 GEMM, or 128/256 TMA GEMM.

extern "C" __global__ void ts_fp4_prefill_count(const int* ids, int* counts, int routes, int experts)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < routes && (unsigned int)ids[i] < (unsigned int)experts)
        atomicAdd(counts + ids[i], 1);
}

// All metadata is integer arithmetic. Upper bounds are routes / tileRows + experts, so the host
// can launch fixed grids without reading a count back. meta = [tiles128, tiles256, short32, short64, smallRows].
extern "C" __global__ void ts_fp4_prefill_offsets(const int* counts, int* offsets, int* meta,
    TsFp4TmaExpertTile* tiles128, TsFp4TmaExpertTile* tiles256, int* short32, int* short64,
    int2* smallRows, int experts, int matvecRows, int wideRows)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int offset = 0, n128 = 0, n256 = 0, n32 = 0, n64 = 0, nSmall = 0;
    for (int e = 0; e < experts; ++e)
    {
        const int count = counts[e];
        offsets[e] = offset;
        if (count > matvecRows)
        {
            if (count <= 32) short32[n32++] = e;
            else if (count <= 64) short64[n64++] = e;
            else if (count < wideRows)
                for (int first = offset; first < offset + count; first += 128)
                    tiles128[n128++] = { e, first, offset + count };
            else
                for (int first = offset; first < offset + count; first += 256)
                    tiles256[n256++] = { e, first, offset + count };
        }
        else
            for (int row = 0; row < count; ++row) smallRows[nSmall++] = make_int2(e, offset + row);
        offset += count;
    }
    offsets[experts] = offset;
    meta[0] = n128; meta[1] = n256; meta[2] = n32; meta[3] = n64;
    meta[4] = nSmall;
}

// One CTA per expert scans the route IDs in ascending order. Ballot ranks preserve the CPU
// ExpertRoutePlan's stable partition, including skewed distributions and partial final tiles.
extern "C" __global__ void ts_fp4_prefill_scatter(const int* ids, const int* offsets, int* inverse,
    int* tokenRows, int* slotRows, int routes, int used)
{
    __shared__ int warpCounts[8], first;
    const int expert = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (offsets[expert] == offsets[expert + 1]) return;
    if (threadIdx.x == 0) first = offsets[expert];
    __syncthreads();
    for (int start = 0; start < routes; start += 256)
    {
        const int route = start + threadIdx.x;
        const bool hit = route < routes && ids[route] == expert;
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) warpCounts[warp] = __popc(mask);
        __syncthreads();
        int rank = __popc(mask & ((1u << lane) - 1u));
        for (int w = 0; w < warp; ++w) rank += warpCounts[w];
        if (hit)
        {
            const int at = first + rank;
            inverse[route] = at;
            tokenRows[at] = route / used;
            slotRows[at] = route;
        }
        __syncthreads();
        if (threadIdx.x == 0)
            for (int w = 0; w < 8; ++w) first += warpCounts[w];
        __syncthreads();
    }
}

// Q8 scratch reserves at most matvecRows rows per expert, independently of prompt length.
// The arithmetic is ts_fp4_quantize_q81_f32's, with only its source row changed.
extern "C" __global__ void ts_fp4_prefill_q81(const float* x, const int2* smallRows, const int* meta,
    int8_t* xq, float* xd, int k)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks = k >> 5;
    for (int job = warp; job < meta[4] * blocks; job += gridDim.x * (blockDim.x / 32))
    {
        const int target = job / blocks, b = job % blocks;
        const long long source = smallRows[target].y;
        const float v = x[source * k + b * 32 + lane];
        const float amax = ts_fp4_warp_max(fabsf(v));
        const float d = amax / 127.0f;
        const int q = amax == 0.0f ? 0 : __float2int_rn(v / d);
        xq[(long long)target * k + b * 32 + lane] = (int8_t)q;
        if (lane == 0) xd[(long long)target * blocks + b] = d;
    }
}

extern "C" __global__ void ts_fp4_prefill_gemv(const uint8_t* const* planes, const int2* smallRows,
    const int* meta, const int8_t* xq, const float* xd, float* y, int outDim, int k)
{
    const int tiles = (outDim + 3) / 4;
    // Persistent CTAs avoid launching experts * matvecRows * outputTiles empty blocks when most
    // experts take GEMM. Their jobs contain only the dynamically selected small rows.
    for (int job = blockIdx.x; job < meta[4] * tiles; job += gridDim.x)
    {
        const int input = job / tiles, tile = job % tiles;
        const int2 row = smallRows[input];
        const uint8_t* weights = planes[row.x];
        ts_fp4_gemv_nvfp4<1, 1>(weights, weights + (long long)outDim * k / 2, outDim, k,
            xq + (long long)input * k, xd + (long long)input * (k / 32), 1.0f, y + (long long)row.y * outDim, tile);
    }
}

#define TS_FP4_DEVICE_EXPERT_TMA(NAME, BM, META) \
    extern "C" __global__ __launch_bounds__(256 + (BM == 256 ? 128 : 32), 1) void NAME( \
        const __grid_constant__ TsFp4TmaOperand activation, const TsFp4TmaOperand* weights, \
        const TsFp4TmaExpertTile* tiles, const int* meta, int outDim, int k, const float* rowScale, float* y) \
    { \
        if (blockIdx.x >= meta[META]) return; \
        const TsFp4TmaExpertTile tile = tiles[blockIdx.x]; \
        const TsFp4TmaOperand& expert = weights[tile.expert]; \
        ts_fp4_gemm_w4a4_tma<BM, 3>(activation.codes, activation.scales, expert.codes, expert.scales, outDim, k, \
            rowScale, tile.firstToken, tile.endToken, 1.0f, y); \
    }
TS_FP4_DEVICE_EXPERT_TMA(ts_fp4_prefill_tma128, 128, 0)
TS_FP4_DEVICE_EXPERT_TMA(ts_fp4_prefill_tma256, 256, 1)

// A bounded number of short experts reuse the same scratch in successive launches. The per-expert
// count, tile width and K partition are exactly those of ts_fp4_short_experts. No row is promoted
// from GEMV to FP4 merely to make the grouped launch uniform.
template <int BN, int WM, int WN>
__device__ __forceinline__ void ts_fp4_prefill_short(const uint8_t* const* weights, const int* counts,
    const int* offsets, const int* expertIds, const int* meta, int firstExpert, int outDim, int k,
    const uint8_t* xCodes, const uint8_t* xScales, const float* rowScale, float* y, float* partial, int* counters)
{
    const int slot = firstExpert + blockIdx.y;
    if (slot >= meta[BN == 32 ? 2 : 3]) return;
    const int expert = expertIds[slot], first = offsets[expert], rows = counts[expert], splits = gridDim.z;
    if (splits > 1)
    {
        partial += (long long)blockIdx.y * BN * splits * outDim;
        counters += blockIdx.y * gridDim.x;
    }
    const uint8_t* w = weights[expert];
    const long long xBase = (long long)first * k;
    ts_fp4_gemm_w4a4<BN, WM, WN, 3>(w, w + (long long)outDim * k / 2, outDim, k,
        xCodes + xBase / 2, xScales + xBase / 16, rowScale + first, rows, 1.0f,
        y + (long long)first * outDim, partial, counters, blockIdx.x * TS_FP4_BM, 0, blockIdx.z, splits, blockIdx.x);
}
#define TS_FP4_DEVICE_EXPERT_SHORT(NAME, BN, WM, WN) \
    extern "C" __global__ __launch_bounds__(256) void NAME(const uint8_t* const* weights, const int* counts, \
        const int* offsets, const int* expertIds, const int* meta, int firstExpert, int outDim, int k, \
        const uint8_t* xCodes, const uint8_t* xScales, const float* rowScale, float* y, float* partial, int* counters) \
    { ts_fp4_prefill_short<BN, WM, WN>(weights, counts, offsets, expertIds, meta, firstExpert, outDim, k, \
        xCodes, xScales, rowScale, y, partial, counters); }
TS_FP4_DEVICE_EXPERT_SHORT(ts_fp4_prefill_short32, 32, 8, 1)
TS_FP4_DEVICE_EXPERT_SHORT(ts_fp4_prefill_short64, 64, 4, 2)
