// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_kv_store_batch.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"

#include <cstdint>
#include <cstring>

namespace
{
    constexpr int head_width = 256, kv_heads = 2;

    struct KvArgs
    {
        struct Slot
        {
            half* key_cache;
            half* value_cache;
            const std::int64_t* write_row;
            std::int64_t capacity;
        };
        const float* key;
        const float* value;
        float* effect;
        Slot slots[TSG_KV_STORE_SEQUENCES];
    };

    __global__ void batched_decode_kv_store(KvArgs args)
    {
        const int sequence = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
        const KvArgs::Slot& slot = args.slots[sequence];
        if (sequence == 0 && head == 0 && d == 0) *args.effect = 0.0f;
        const std::int64_t row = *slot.write_row;
        if (row < 0 || row >= slot.capacity) return;
        const std::int64_t target = (head * slot.capacity + row) * head_width + d;
        const int source = (sequence * kv_heads + head) * head_width + d;
        slot.key_cache[target] = __float2half_rn(args.key[source]);
        slot.value_cache[target] = __float2half_rn(args.value[source]);
    }
}

void tsg_kv_store_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const auto* batch = static_cast<const tsg_kv_store_batch*>(desc->object);
    KvArgs args{};
    args.key = static_cast<const float*>(dst->src[0]->data);
    args.value = static_cast<const float*>(dst->src[1]->data);
    args.effect = static_cast<float*>(dst->data);
    for (int i = 0; i < batch->sequences; i++)
    {
        const auto& slot = batch->slots[i];
        GGML_ASSERT(slot.key_cache->data != nullptr && slot.value_cache->data != nullptr && slot.write_row->data != nullptr);
        args.slots[i] = { static_cast<half*>(slot.key_cache->data), static_cast<half*>(slot.value_cache->data),
            static_cast<const std::int64_t*>(slot.write_row->data), slot.key_cache->ne[1] };
    }
    batched_decode_kv_store<<<dim3(batch->sequences, kv_heads), head_width, 0, context->stream(context->device, 0)>>>(args);
    CUDA_CHECK(cudaGetLastError());
}
