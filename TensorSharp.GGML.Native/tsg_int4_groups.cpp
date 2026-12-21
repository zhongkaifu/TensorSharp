// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_int4_groups.h.
#include "tsg_int4_groups.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#if defined(TSG_GGML_USE_METAL)
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#include "tsg_metal_w4a8.h"
#endif
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>
#include <tuple>

namespace
{
    constexpr std::size_t kBlockBytes = 144;   // Q4_K: d, dmin (F16), 12 bytes of 6-bit codes, 128 of 4-bit codes

    using Key = std::tuple<const void*, std::int64_t, std::int64_t, ggml_backend_dev_t>;
    struct Store
    {
        std::mutex mu;
        std::map<Key, std::shared_ptr<const tsg::Int4Groups>> weights;   // null: not one to pack
        bool said_no_room = false;
    };
    Store& store() { static Store s; return s; }

    // Whether a block's eight sub-blocks share one scale and one min code (ggml's get_scale_min_k4).
    bool one_pair(const std::uint8_t* codes)
    {
        const std::uint8_t s = codes[0] & 63, m = codes[4] & 63;
        for (int j = 0; j < 4; j++)
        {
            const std::uint8_t lo = codes[j], hi = codes[j + 4], rest = codes[j + 8];
            if ((lo & 63) != s || (hi & 63) != m || ((rest & 15) | ((lo >> 6) << 4)) != s || ((rest >> 4) | ((hi >> 6) << 4)) != m)
                return false;
        }
        return true;
    }

    // Tile `t` of the matrix into `out`; false when a block is not one group.
    bool pack_tile(const std::uint8_t* q4k, std::int64_t groups, std::int64_t t, std::uint8_t* out)
    {
        for (std::int64_t g = 0; g < groups; g++, out += tsg::kInt4ChunkBytes)
            for (int r = 0; r < tsg::kInt4TileRows; r++)
            {
                const std::uint8_t* block = q4k + ((t * tsg::kInt4TileRows + r) * groups + g) * kBlockBytes;
                if (!one_pair(block + 4)) return false;
                std::memcpy(out + r * 4, block, 4);
                const std::uint8_t* codes = block + 16;
                std::uint32_t sum = 0;
                for (int i = 0; i < 128; i++) sum += (codes[i] & 15u) + (codes[i] >> 4);
                out[128 + r * 3] = static_cast<std::uint8_t>((block[4] & 63) | (sum & 3) << 6);
                out[128 + r * 3 + 1] = static_cast<std::uint8_t>((block[8] & 63) | (sum >> 2 & 3) << 6);
                out[128 + r * 3 + 2] = static_cast<std::uint8_t>(sum >> 4);
                std::memcpy(out + 224 + r * 128, codes, 128);
            }
        return true;
    }

    // The buffer's bytes where the host writes them itself; null: they go through the backend.
    std::uint8_t* host_view(ggml_backend_t backend, ggml_backend_buffer_t buffer)
    {
#if defined(TSG_GGML_USE_METAL)
        if (ggml_backend_is_metal(backend) && ggml_metal_buffer_is_shared(static_cast<ggml_metal_buffer_t>(buffer->context)))
            return static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(buffer));
#else
        (void) backend;
        (void) buffer;
#endif
        return nullptr;
    }

    // The source's pages, before they are read and once they are not needed again (advice: the bytes stay valid).
    void advise(const void* data, std::size_t bytes, bool soon)
    {
#if !defined(_WIN32)
        const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
        const auto a = (reinterpret_cast<std::uintptr_t>(data) + page - 1) & ~(page - 1);
        const auto b = (reinterpret_cast<std::uintptr_t>(data) + bytes) & ~(page - 1);
        if (b > a) (void) posix_madvise(reinterpret_cast<void*>(a), b - a, soon ? POSIX_MADV_WILLNEED : POSIX_MADV_DONTNEED);
#else
        (void) data; (void) bytes; (void) soon;
#endif
    }

    // Null without a word when the matrix is not all groups of 256; `no_room` when the device has none for it.
    std::shared_ptr<const tsg::Int4Groups> pack(ggml_backend_t backend, const std::uint8_t* q4k, std::int64_t K, std::int64_t N, bool& no_room)
    {
        const std::int64_t groups = K / 256, tiles = N / tsg::kInt4TileRows;
        const std::size_t tile_bytes = static_cast<std::size_t>(groups) * tsg::kInt4ChunkBytes;
        {
            // The first tile says what almost every other weight's quantizer wrote, before anything is allocated.
            std::vector<std::uint8_t> first(tile_bytes);
            if (!pack_tile(q4k, groups, 0, first.data())) return nullptr;
        }
        auto out = std::make_shared<tsg::Int4Groups>();
        out->K = K;
        out->N = N;
        out->bytes = tile_bytes * static_cast<std::size_t>(tiles);
        out->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), out->bytes);
        if (out->buffer == nullptr)
        {
            no_room = true;
            return nullptr;
        }
        ggml_backend_buffer_set_usage(out->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_tensor whole{};
        whole.type = GGML_TYPE_I8;
        whole.ne[0] = static_cast<std::int64_t>(out->bytes);
        whole.ne[1] = whole.ne[2] = whole.ne[3] = 1;
        whole.nb[0] = 1;
        whole.nb[1] = whole.nb[2] = whole.nb[3] = out->bytes;
        whole.buffer = out->buffer;
        whole.data = ggml_backend_buffer_get_base(out->buffer);

        std::uint8_t* direct = host_view(backend, out->buffer);
        const std::size_t source_bytes = static_cast<std::size_t>(N) * static_cast<std::size_t>(groups) * kBlockBytes;
        advise(q4k, source_bytes, true);
        std::atomic<std::int64_t> next{0};
        std::atomic<bool> grouped{true};
        const auto work = [&]()
        {
            std::vector<std::uint8_t> staging(direct == nullptr ? tile_bytes : 0);
            for (std::int64_t t; grouped.load(std::memory_order_relaxed) && (t = next.fetch_add(1)) < tiles;)
            {
                const std::size_t at = static_cast<std::size_t>(t) * tile_bytes;
                if (!pack_tile(q4k, groups, t, direct != nullptr ? direct + at : staging.data()))
                    grouped.store(false, std::memory_order_relaxed);
                else if (direct == nullptr)
                    ggml_backend_tensor_set(&whole, staging.data(), at, tile_bytes);
            }
        };
        std::vector<std::thread> helpers;
        const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        for (unsigned i = 1; i < threads && static_cast<std::int64_t>(i) < tiles; i++)
        {
            try { helpers.emplace_back(work); }
            catch (const std::system_error&) { break; }   // the threads there are do it
        }
        work();
        for (std::thread& h : helpers) h.join();
        advise(q4k, source_bytes, false);
        return grouped.load() ? out : nullptr;
    }
}

namespace tsg
{
Int4Groups::~Int4Groups()
{
    if (buffer != nullptr) ggml_backend_buffer_free(buffer);
}

bool int4_groups_available(ggml_backend* backend)
{
#if defined(TSG_GGML_USE_METAL)
    if (metal_w4a8_available(backend)) return true;
#endif
    (void) backend;
    return false;
}

std::shared_ptr<const Int4Groups> int4_groups_of(ggml_backend* backend, const void* key, std::int64_t K, std::int64_t N)
{
    if (backend == nullptr || key == nullptr || K <= 0 || N <= 0 || K % 256 != 0 || N % kInt4TileRows != 0) return nullptr;
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    const Key at{ key, K, N, ggml_backend_get_device(backend) };
    if (auto it = s.weights.find(at); it != s.weights.end()) return it->second;
    bool no_room = false;
    std::shared_ptr<const Int4Groups> made = pack(backend, static_cast<const std::uint8_t*>(resolve_upload_source(key)), K, N, no_room);
    if (no_room && !s.said_no_room)
    {
        s.said_no_room = true;
        std::fprintf(stderr, "[int4 products] no device memory for an INT4 weight's packed copy ([%lld, %lld]): it runs as Q4_K.\n",
                     static_cast<long long>(K), static_cast<long long>(N));
    }
    s.weights.emplace(at, made);
    return made;
}

void int4_groups_forget(const void* key)
{
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto it = s.weights.lower_bound(Key{ key, INT64_MIN, INT64_MIN, nullptr }); it != s.weights.end() && std::get<0>(it->first) == key;)
        it = s.weights.erase(it);
}

void int4_groups_forget_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans)
{
    HostRanges ranges;
    ranges.spans = spans;
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto it = s.weights.begin(); it != s.weights.end();)
        it = ranges.contains(std::get<0>(it->first)) ? s.weights.erase(it) : std::next(it);
}

void int4_groups_clear()
{
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    s.weights.clear();
}
} // namespace tsg
