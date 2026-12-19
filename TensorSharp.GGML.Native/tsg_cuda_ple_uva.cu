// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_ple_uva.h"
#include "ggml_h3_weight_upload.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"
#include "tsg_host_mapping.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace
{
    constexpr int head_width = 128;
    constexpr int lut_size = 256;

    struct Shard
    {
        const std::uint8_t* data;
        std::int64_t upper_row;
    };

    struct Range
    {
        std::uintptr_t start, end, mapping;
    };

    std::mutex registry_mutex;
    std::atomic<std::size_t> registered_total{0};
    std::unordered_map<std::int64_t, std::shared_ptr<tsg_ple_uva_table>> registry;
    std::int64_t next_id = 1;

    int device_of(ggml_backend_t backend)
    {
        return static_cast<ggml_backend_cuda_context*>(backend->context)->device;
    }

    void checked(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            (void)cudaGetLastError();
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    void require_attribute(int device, cudaDeviceAttr attribute)
    {
        int value = 0;
        checked(cudaDeviceGetAttribute(&value, attribute, tsg_cuda_ordinal(device)));
        if (value == 0) throw std::runtime_error("device does not support read-only mapped host memory");
    }

    __global__ void ple_uva_lookup(const std::int32_t* ids, const Shard* shards, int count, const float* lut,
                                   float* dst)
    {
        const int row = blockIdx.x;
        const int column = threadIdx.x;
        const std::int32_t id = ids[row];
        if (id < 0 || id >= shards[count - 1].upper_row)
        {
            dst[row * head_width + column] = 0.0f;
            return;
        }
        int low = 0;
        int high = count - 1;
        while (low < high)
        {
            const int middle = low + (high - low) / 2;
            if (id < shards[middle].upper_row) high = middle;
            else low = middle + 1;
        }
        const std::int64_t offset = id - (low == 0 ? 0 : shards[low - 1].upper_row);
        const std::uint8_t value = shards[low].data[offset * head_width + column];
        dst[row * head_width + column] = lut[value];
    }
}

struct tsg_ple_uva_table
{
    int device = 0;
    int count = 0;
    std::size_t bytes = 0;
    Shard* shards = nullptr;
    float* lut = nullptr;
    std::vector<void*> registered;

    ~tsg_ple_uva_table()
    {
        (void)tsg_cuda_set_device(device);
        if (shards != nullptr) (void)cudaFree(shards);
        if (lut != nullptr) (void)cudaFree(lut);
        for (void* base : registered) (void)cudaHostUnregister(base);
        registered_total.fetch_sub(bytes);
    }
};

std::int64_t tsg_ple_uva_create(ggml_backend_t backend, const void* const* shards, const void* const* mappings,
    const std::int64_t* rows, int count, const float* lut)
{
#if defined(__linux__)
    if (backend == nullptr || shards == nullptr || mappings == nullptr || rows == nullptr || lut == nullptr
        || count < 1 || count > 4096) return 0;
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return 0;
    const auto page_size = static_cast<std::uintptr_t>(page);
    const std::size_t budget = tsg::h3_upload_detail::host_memory_limit() / 2;
    const int device = device_of(backend);
    checked(tsg_cuda_set_device(device));
    require_attribute(device, cudaDevAttrHostRegisterSupported);
    require_attribute(device, cudaDevAttrHostRegisterReadOnlySupported);
    require_attribute(device, cudaDevAttrCanMapHostMemory);
    require_attribute(device, cudaDevAttrUnifiedAddressing);

    std::vector<Range> ranges;
    std::vector<Range> merged;
    std::int64_t total_rows = 0;
    for (int i = 0; i < count; i++)
    {
        const auto address = reinterpret_cast<std::uintptr_t>(shards[i]);
        const auto mapping = reinterpret_cast<std::uintptr_t>(mappings[i]);
        if (mapping == 0 || mapping % page_size != 0 || address < mapping || rows[i] < 1
            || rows[i] > INT32_MAX - total_rows) return 0;
        const auto bytes = static_cast<std::uintptr_t>(rows[i]) * head_width;
        if (address > UINTPTR_MAX - bytes - page_size) return 0;
        const auto end = address + bytes;
        ranges.push_back({address - address % page_size, (end + page_size - 1) / page_size * page_size, mapping});
        total_rows += rows[i];
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.start < b.start; });
    for (const Range& range : ranges)
    {
        if (!merged.empty() && range.start <= merged.back().end && range.mapping == merged.back().mapping)
            merged.back().end = std::max(merged.back().end, range.end);
        else
        {
            if (!merged.empty() && range.start < merged.back().end) return 0;
            merged.push_back(range);
        }
    }
    std::size_t bytes = 0;
    for (const Range& range : merged)
    {
        if (range.end - range.start > budget - bytes) throw std::runtime_error("PLE page-locked ranges exceed half the host memory limit");
        bytes += range.end - range.start;
    }

    const std::lock_guard<std::mutex> lock(registry_mutex);
    if (registered_total.load() > budget - bytes) throw std::runtime_error("existing PLE registrations leave insufficient host memory");
    auto table = std::make_shared<tsg_ple_uva_table>();
    table->device = device;
    table->count = count;
    table->registered.reserve(merged.size());
    registered_total.fetch_add(bytes);
    table->bytes = bytes;
    std::vector<const std::uint8_t*> aliases;
    aliases.reserve(merged.size());
    for (const Range& range : merged)
    {
        void* start = reinterpret_cast<void*>(range.start);
        cudaError_t locked = cudaHostRegister(start, range.end - range.start, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (locked == cudaErrorNotSupported)
        {
            // A driver that locks no read-only mapping: the file's mapping made writable (private), then locked read-only.
            (void)cudaGetLastError();
            if (tsg::host_mapping_make_registrable(start, range.end - range.start))
                locked = cudaHostRegister(start, range.end - range.start, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        }
        checked(locked);
        table->registered.push_back(start);
        void* alias = nullptr;
        checked(cudaHostGetDevicePointer(&alias, start, 0));
        aliases.push_back(static_cast<const std::uint8_t*>(alias));
    }
    std::vector<Shard> descriptors;
    descriptors.reserve(count);
    std::int64_t upper = 0;
    for (int i = 0; i < count; i++)
    {
        const auto address = reinterpret_cast<std::uintptr_t>(shards[i]);
        auto range = std::upper_bound(merged.begin(), merged.end(), address,
            [](std::uintptr_t value, const Range& candidate) { return value < candidate.start; });
        --range;
        upper += rows[i];
        descriptors.push_back({aliases[range - merged.begin()] + (address - range->start), upper});
    }
    checked(cudaMalloc(&table->shards, descriptors.size() * sizeof(Shard)));
    checked(cudaMalloc(&table->lut, lut_size * sizeof(float)));
    checked(cudaMemcpy(table->shards, descriptors.data(), descriptors.size() * sizeof(Shard), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(table->lut, lut, lut_size * sizeof(float), cudaMemcpyHostToDevice));
    const auto id = next_id++;
    registry.emplace(id, std::move(table));
    return id;
#else
    (void)backend; (void)shards; (void)mappings; (void)rows; (void)count; (void)lut;
    return 0;
#endif
}

void tsg_ple_uva_release(std::int64_t id)
{
    std::shared_ptr<tsg_ple_uva_table> table;
    {
        const std::lock_guard<std::mutex> lock(registry_mutex);
        auto entry = registry.find(id);
        if (entry == registry.end()) return;
        table = std::move(entry->second);
        registry.erase(entry);
    }
}

std::shared_ptr<tsg_ple_uva_table> tsg_ple_uva_find(std::int64_t id, ggml_backend_t backend)
{
    const std::lock_guard<std::mutex> lock(registry_mutex);
    const auto entry = registry.find(id);
    return entry != registry.end() && entry->second->device == device_of(backend) ? entry->second : nullptr;
}

void tsg_ple_uva_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const auto* table = static_cast<const tsg_ple_uva_table*>(desc->object);
    const auto* ids = static_cast<const std::int32_t*>(dst->src[0]->data);
    ple_uva_lookup<<<dst->src[0]->ne[0], head_width, 0, context->stream(context->device, 0)>>>(
        ids, table->shards, table->count, table->lut, static_cast<float*>(dst->data));
    CUDA_CHECK(cudaGetLastError());
}
