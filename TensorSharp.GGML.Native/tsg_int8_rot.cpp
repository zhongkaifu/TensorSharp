// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_int8_rot.h.
#include "tsg_int8_rot.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#if defined(TSG_GGML_USE_CUDA)
#include "tsg_cuda_int8_rot.h"
extern "C" bool tsg_cuda_int8_dit_products(void);
#endif
#if defined(TSG_GGML_USE_METAL)
#include "ggml-metal.h"
#include "tsg_metal_w8a8.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>
#include <tuple>

namespace
{
    using Key = std::tuple<const void*, std::int64_t, std::int64_t, ggml_backend_dev_t>;
    struct Store
    {
        std::mutex mu;
        std::map<Key, std::shared_ptr<const tsg::Int8Rot>> weights;   // null: not one to make
        bool said_no_room = false;
        double seconds = 0.0;
    };
    Store& store() { static Store s; return s; }

    // Published codes by the address of their first row.
    struct Published
    {
        const float* scales = nullptr;
        int group = 0;
        std::int64_t K = 0, N = 0;
    };
    struct Registry
    {
        std::mutex mu;
        std::map<std::uintptr_t, Published> codes;
    };
    Registry& registry() { static Registry r; return r; }

    // body(i) for i in [0, count) on up to 16 threads.
    template <typename F>
    void parallel_for(std::int64_t count, F body)
    {
        std::atomic<std::int64_t> next{0};
        const auto work = [&]() { for (std::int64_t i; (i = next.fetch_add(1)) < count;) body(i); };
        std::vector<std::thread> helpers;
        const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
        for (unsigned i = 1; i < threads && static_cast<std::int64_t>(i) < count; i++)
        {
            try { helpers.emplace_back(work); }
            catch (const std::system_error&) { break; }   // the threads there are do it
        }
        work();
        for (std::thread& h : helpers) h.join();
    }

    std::size_t peaks_at(std::int64_t K, std::int64_t N) { return (static_cast<std::size_t>(K) * static_cast<std::size_t>(N) + 63) / 64 * 64; }

    std::shared_ptr<tsg::Int8Rot> allocate(ggml_backend_t backend, std::int64_t K, std::int64_t N, int group)
    {
        auto out = std::make_shared<tsg::Int8Rot>();
        out->K = K;
        out->N = N;
        out->group = group;
        out->bytes = peaks_at(K, N) + static_cast<std::size_t>(N) * sizeof(std::uint32_t);
        out->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), out->bytes);
        if (out->buffer == nullptr) return nullptr;
        ggml_backend_buffer_set_usage(out->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        out->codes = ggml_backend_buffer_get_base(out->buffer);
        out->peaks = static_cast<char*>(out->codes) + peaks_at(K, N);
        return out;
    }

    // `bytes` of a buffer as one tensor, for the backend's copies.
    ggml_tensor span_of(ggml_backend_buffer_t buffer, std::size_t bytes)
    {
        ggml_tensor whole{};
        whole.type = GGML_TYPE_I8;
        whole.ne[0] = static_cast<std::int64_t>(bytes);
        whole.ne[1] = whole.ne[2] = whole.ne[3] = 1;
        whole.nb[0] = 1;
        whole.nb[1] = whole.nb[2] = whole.nb[3] = bytes;
        whole.buffer = buffer;
        whole.data = ggml_backend_buffer_get_base(buffer);
        return whole;
    }

    // Bytes of a stored row [K] of `type`.
    std::size_t row_bytes(int type, std::int64_t K) { return ggml_row_size(static_cast<ggml_type>(type), K); }

    bool is_cpu(ggml_backend_t backend)
    {
        return backend != nullptr && ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    }

    // The host makes the rows and they go to the buffer (written in place where the buffer is host memory).
    std::shared_ptr<const tsg::Int8Rot> make_on_host(ggml_backend_t backend, const tsg::Int8RotSource& source, std::int64_t K,
                                                     std::int64_t N, int group, bool& no_room)
    {
        std::shared_ptr<tsg::Int8Rot> out = allocate(backend, K, N, group);
        if (out == nullptr) { no_room = true; return nullptr; }
        const bool direct = ggml_backend_buffer_is_host(out->buffer);
        std::vector<std::int8_t> staged_codes;
        std::vector<float> staged_peaks;
        std::int8_t* codes = static_cast<std::int8_t*>(out->codes);
        float* peaks = static_cast<float*>(out->peaks);
        if (!direct)
        {
            staged_codes.resize(static_cast<std::size_t>(K) * static_cast<std::size_t>(N));
            staged_peaks.resize(static_cast<std::size_t>(N));
            codes = staged_codes.data();
            peaks = staged_peaks.data();
        }
        if (!tsg::int8_rot_convert_host(source, K, N, group, codes, peaks)) return nullptr;
        if (!direct)
        {
            ggml_tensor whole = span_of(out->buffer, out->bytes);
            ggml_backend_tensor_set(&whole, staged_codes.data(), 0, staged_codes.size());
            ggml_backend_tensor_set(&whole, staged_peaks.data(), peaks_at(K, N), staged_peaks.size() * sizeof(float));
        }
        return out;
    }

#if defined(TSG_GGML_USE_CUDA)
    // The stored bytes go to the device while its kernels read them; the rows are made there.
    std::shared_ptr<const tsg::Int8Rot> make_on_cuda(ggml_backend_t backend, const tsg::Int8RotSource& source, std::int64_t K,
                                                     std::int64_t N, int group, bool& no_room)
    {
        const std::size_t source_bytes = row_bytes(source.type, K) * static_cast<std::size_t>(N);
        std::shared_ptr<tsg::Int8Rot> out = allocate(backend, K, N, group);
        if (out == nullptr) { no_room = true; return nullptr; }
        const tsg::BufferHandle stored(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), source_bytes));
        if (stored.value == nullptr) { no_room = true; return nullptr; }
        ggml_tensor whole = span_of(stored.value, source_bytes);
        ggml_backend_tensor_set(&whole, source.data, 0, source_bytes);
        if (!tsg::cuda_int8_rot_convert(backend, source.type, whole.data, K, N, group, out->codes, out->peaks)) return nullptr;
        return out;
    }
#endif

    std::shared_ptr<const tsg::Int8Rot> make(ggml_backend_t backend, const tsg::Int8RotSource& source, std::int64_t K, std::int64_t N,
                                             bool& no_room)
    {
        const int group = source.type == tsg::kInt8RotCodes ? (source.group > 0 ? source.group : 256) : tsg::int8_rot_group(K);
        if (group <= 0 || source.data == nullptr) return nullptr;
#if defined(TSG_GGML_USE_CUDA)
        if (source.type != tsg::kInt8RotCodes && tsg::cuda_int8_rot_available(backend) && tsg::cuda_int8_rot_converts(source.type))
            return make_on_cuda(backend, source, K, N, group, no_room);
#endif
        return make_on_host(backend, source, K, N, group, no_room);
    }
}

namespace tsg
{
Int8Rot::~Int8Rot()
{
    if (buffer != nullptr) ggml_backend_buffer_free(buffer);
}

int int8_rot_group(std::int64_t K)
{
    if (K <= 0 || K % kInt8RotStep != 0) return 0;
    return K % 256 == 0 ? 256 : 64;
}

bool int8_rot_takes(int type, std::int64_t K, std::int64_t N)
{
    if (N <= 0 || int8_rot_group(K) == 0 || K > 131072 || N > 0x7fffffffLL) return false;
    if (type == kInt8RotCodes) return true;
    if (type < 0 || type >= GGML_TYPE_COUNT) return false;
    const ggml_type t = static_cast<ggml_type>(type);
    if (t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) return true;
    if (!ggml_is_quantized(t)) return false;
    const ggml_type_traits* traits = ggml_get_type_traits(t);
    return traits != nullptr && traits->to_float != nullptr && traits->blck_size > 0 && K % traits->blck_size == 0;
}

bool int8_rot_available(ggml_backend* backend)
{
    if (backend == nullptr) return false;
#if defined(TSG_GGML_USE_CUDA)
    if (cuda_int8_rot_available(backend)) return true;
#endif
#if defined(TSG_GGML_USE_METAL)
    if (ggml_backend_is_metal(backend)) return metal_int8_rot_available(backend);
#endif
    return is_cpu(backend);
}

bool int8_rot_shape(ggml_backend* backend, std::int64_t K, std::int64_t N, std::int64_t T)
{
    if (backend == nullptr) return false;
#if defined(TSG_GGML_USE_CUDA)
    if (cuda_int8_rot_available(backend)) return K <= cuda_int8_rot_max_k(backend);
#endif
#if defined(TSG_GGML_USE_METAL)
    if (ggml_backend_is_metal(backend)) return metal_int8_rot_shape(K, N, T > 0 ? T : 64);
#endif
    (void) N; (void) T;
    return is_cpu(backend) && K <= 131072;
}

bool int8_rot_chosen(ggml_backend* backend)
{
    if (backend == nullptr) return false;
#if defined(TSG_GGML_USE_CUDA)
    if (cuda_int8_rot_available(backend)) return tsg_cuda_int8_dit_products();
#endif
#if defined(TSG_GGML_USE_METAL)
    // Chosen, and the tensor-API kernels run here (it says once why not when they do not).
    if (ggml_backend_is_metal(backend)) return metal_wide_int8_enabled(backend);
#endif
    return false;
}

std::shared_ptr<const Int8Rot> int8_rot_of(ggml_backend* backend, const void* key, const Int8RotSource& source, std::int64_t K,
                                           std::int64_t N)
{
    if (backend == nullptr || key == nullptr || !int8_rot_takes(source.type, K, N) || !int8_rot_available(backend)) return nullptr;
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    const Key at{ key, K, N, ggml_backend_get_device(backend) };
    if (auto it = s.weights.find(at); it != s.weights.end()) return it->second;
    bool no_room = false;
    const auto t0 = std::chrono::steady_clock::now();
    Int8RotSource resolved = source;
    if (source.type != kInt8RotCodes) resolved.data = resolve_upload_source(source.data);
    std::shared_ptr<const Int8Rot> made = make(backend, resolved, K, N, no_room);
    s.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (no_room && !s.said_no_room)
    {
        s.said_no_room = true;
        std::fprintf(stderr, "[diffusion-products] no device memory for a weight's rotated int8 rows ([%lld, %lld]): its products "
                             "run as stored.\n", static_cast<long long>(K), static_cast<long long>(N));
    }
    // A weight there was no room for is asked again (memory may have been released since); one the form does not take is not.
    if (made != nullptr || !no_room) s.weights.emplace(at, made);
    return made;
}

void int8_rot_make_batch(ggml_backend* backend, const Int8RotBatchItem* items, std::size_t count, Int8RotUpload upload, void* context,
                         char* made)
{
    // Published rows: the codes go from where the file maps them into the form's buffers through the uploader (direct
    // reads or prefaulted parallel copies, not a staged copy a weight), the scales follow as peaks.
    if (backend != nullptr && upload != nullptr && int8_rot_available(backend))
    {
        Store& s = store();
        std::lock_guard<std::mutex> lock(s.mu);
        const ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const auto t0 = std::chrono::steady_clock::now();
        struct Pending
        {
            std::size_t item;
            std::shared_ptr<Int8Rot> rows;
        };
        std::vector<Pending> pending;
        for (std::size_t i = 0; i < count; i++)
        {
            const Int8RotBatchItem& it = items[i];
            if (it.key == nullptr || it.source.type != kInt8RotCodes || it.source.data == nullptr || it.source.scales == nullptr
                || !int8_rot_takes(it.source.type, it.K, it.N) || s.weights.count(Key{ it.key, it.K, it.N, dev }) != 0)
                continue;
            std::shared_ptr<Int8Rot> rows = allocate(backend, it.K, it.N, it.source.group > 0 ? it.source.group : 256);
            if (rows == nullptr) break;   // no room: the rest is asked for one by one below, which says so
            pending.push_back({ i, std::move(rows) });
        }
        if (!pending.empty())
        {
            std::vector<ggml_tensor> spans(pending.size());
            std::vector<ggml_tensor*> tensors(pending.size());
            std::vector<const void*> data(pending.size());
            std::vector<std::size_t> sizes(pending.size());
            for (std::size_t j = 0; j < pending.size(); j++)
            {
                const Int8RotBatchItem& it = items[pending[j].item];
                sizes[j] = static_cast<std::size_t>(it.K) * static_cast<std::size_t>(it.N);
                spans[j] = span_of(pending[j].rows->buffer, sizes[j]);
                tensors[j] = &spans[j];
                data[j] = it.source.data;
            }
            upload(context, tensors.data(), data.data(), sizes.data(), tensors.size());
            std::vector<float> peaks;
            for (std::size_t j = 0; j < pending.size(); j++)
            {
                const Int8RotBatchItem& it = items[pending[j].item];
                peaks.resize(static_cast<std::size_t>(it.N));
                for (std::int64_t n = 0; n < it.N; n++) peaks[static_cast<std::size_t>(n)] = it.source.scales[n] * 127.0f;
                ggml_tensor whole = span_of(pending[j].rows->buffer, pending[j].rows->bytes);
                ggml_backend_tensor_set(&whole, peaks.data(), peaks_at(it.K, it.N), peaks.size() * sizeof(float));
                s.weights.emplace(Key{ it.key, it.K, it.N, dev }, std::move(pending[j].rows));
            }
        }
        s.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    std::vector<std::size_t> batched;
#if defined(TSG_GGML_USE_CUDA)
    if (backend != nullptr && upload != nullptr && cuda_int8_rot_available(backend))
    {
        Store& s = store();
        std::lock_guard<std::mutex> lock(s.mu);
        const ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        for (std::size_t i = 0; i < count; i++)
        {
            const Int8RotBatchItem& it = items[i];
            if (it.key == nullptr || it.source.type == kInt8RotCodes || it.source.data == nullptr || !int8_rot_takes(it.source.type, it.K, it.N)
                || !cuda_int8_rot_converts(it.source.type) || it.K > cuda_int8_rot_max_k(backend)
                || s.weights.count(Key{ it.key, it.K, it.N, dev }) != 0)
                continue;
            batched.push_back(i);
        }
        const auto t0 = std::chrono::steady_clock::now();
        constexpr std::size_t kChunk = std::size_t(2) << 30;
        auto aligned = [](std::size_t b) { return (b + 255) & ~std::size_t(255); };
        for (std::size_t at = 0; at < batched.size();)
        {
            // A chunk: weights whose stored bytes fit the transient memory together (one weight alone if it is larger).
            std::size_t end = at, total = 0;
            while (end < batched.size())
            {
                const Int8RotBatchItem& it = items[batched[end]];
                const std::size_t bytes = aligned(row_bytes(it.source.type, it.K) * static_cast<std::size_t>(it.N));
                if (end > at && total + bytes > kChunk) break;
                total += bytes;
                end++;
            }
            const tsg::BufferHandle stored(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), total));
            if (stored.value == nullptr) break;   // no room for the transient copy: the rest is made one by one below
            std::vector<ggml_tensor> spans(end - at);
            std::vector<ggml_tensor*> tensors(end - at);
            std::vector<const void*> data(end - at);
            std::vector<std::size_t> sizes(end - at);
            std::size_t offset = 0;
            for (std::size_t j = at; j < end; j++)
            {
                const Int8RotBatchItem& it = items[batched[j]];
                const std::size_t bytes = row_bytes(it.source.type, it.K) * static_cast<std::size_t>(it.N);
                ggml_tensor& t = spans[j - at];
                t = span_of(stored.value, bytes);
                t.data = static_cast<char*>(t.data) + offset;
                tensors[j - at] = &t;
                data[j - at] = it.source.data;
                sizes[j - at] = bytes;
                offset += aligned(bytes);
            }
            upload(context, tensors.data(), data.data(), sizes.data(), tensors.size());
            for (std::size_t j = at; j < end; j++)
            {
                const Int8RotBatchItem& it = items[batched[j]];
                const int group = int8_rot_group(it.K);
                std::shared_ptr<Int8Rot> out = allocate(backend, it.K, it.N, group);
                if (out == nullptr) continue;   // asked again below, which says that there was no room
                if (!cuda_int8_rot_convert(backend, it.source.type, spans[j - at].data, it.K, it.N, group, out->codes, out->peaks)) continue;
                s.weights.emplace(Key{ it.key, it.K, it.N, dev }, std::move(out));
            }
            at = end;
        }
        s.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
#else
    (void) upload;
    (void) context;
#endif
    for (std::size_t i = 0; i < count; i++)
    {
        const Int8RotBatchItem& it = items[i];
        const bool held = int8_rot_of(backend, it.key, it.source, it.K, it.N) != nullptr;
        if (made != nullptr) made[i] = held ? 1 : 0;
    }
}

void int8_rot_register_codes(const void* codes, const float* scales, int group, std::int64_t K, std::int64_t N)
{
    if (codes == nullptr || scales == nullptr || K <= 0 || N <= 0) return;
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.codes[reinterpret_cast<std::uintptr_t>(codes)] = Published{ scales, group > 0 ? group : 256, K, N };
}

void int8_rot_unregister_codes(const void* codes)
{
    {
        Registry& r = registry();
        std::lock_guard<std::mutex> lock(r.mu);
        r.codes.erase(reinterpret_cast<std::uintptr_t>(codes));
    }
    int8_rot_forget(codes);
}

bool int8_rot_registered(const void* rows, std::int64_t K, std::int64_t N, Int8RotSource& source)
{
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    const auto at = reinterpret_cast<std::uintptr_t>(rows);
    auto it = r.codes.upper_bound(at);
    if (it == r.codes.begin()) return false;
    --it;
    const Published& p = it->second;
    const std::uintptr_t offset = at - it->first;
    if (p.K != K || offset % static_cast<std::uintptr_t>(K) != 0) return false;
    const std::int64_t first = static_cast<std::int64_t>(offset / static_cast<std::uintptr_t>(K));
    if (first + N > p.N) return false;
    source.type = kInt8RotCodes;
    source.data = rows;
    source.scales = p.scales + first;
    source.group = p.group;
    return true;
}

std::shared_ptr<const Int8Rot> int8_rot_held(ggml_backend* backend, const void* key, std::int64_t K, std::int64_t N)
{
    if (backend == nullptr || key == nullptr) return nullptr;
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.weights.find(Key{ key, K, N, ggml_backend_get_device(backend) });
    return it != s.weights.end() ? it->second : nullptr;
}

void int8_rot_forget(const void* key)
{
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto it = s.weights.lower_bound(Key{ key, INT64_MIN, INT64_MIN, nullptr }); it != s.weights.end() && std::get<0>(it->first) == key;)
        it = s.weights.erase(it);
}

void int8_rot_forget_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans)
{
    HostRanges ranges;
    ranges.spans = spans;
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto it = s.weights.begin(); it != s.weights.end();)
        it = ranges.contains(std::get<0>(it->first)) ? s.weights.erase(it) : std::next(it);
}

void int8_rot_clear()
{
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    s.weights.clear();
}

int int8_rot_census(std::int64_t& bytes, double& seconds)
{
    Store& s = store();
    std::lock_guard<std::mutex> lock(s.mu);
    int copies = 0;
    bytes = 0;
    seconds = s.seconds;
    for (const auto& [key, weight] : s.weights)
        if (weight != nullptr) { copies++; bytes += static_cast<std::int64_t>(weight->bytes); }
    return copies;
}

std::int64_t int8_rot_tokens_bytes(std::int64_t K, std::int64_t T)
{
    return int8_rot_tokens_peaks_at(K, T) + (T * static_cast<std::int64_t>(sizeof(std::uint32_t)) + 63) / 64 * 64;
}

// ---- the host reference ----

void int8_rot_rotate(float* row, std::int64_t K, int group)
{
    // One radix-4 stage a Kronecker factor: (a, b, c, d) -> H4 (a, b, c, d), with h = (a + b + c + d) / 2.
    for (int s = 1; s < group; s *= 4)
        for (std::int64_t base = 0; base < K; base += 4 * static_cast<std::int64_t>(s))
            for (int off = 0; off < s; off++)
            {
                float* p = row + base + off;
                const float a = p[0], b = p[s], c = p[2 * s], d = p[3 * s];
                const float h = 0.5f * ((a + b) + (c + d));
                p[0] = h - d;
                p[s] = h - c;
                p[2 * s] = h - b;
                p[3 * s] = h - a;
            }
}

float int8_rot_round(const float* row, std::int64_t K, std::int8_t* codes)
{
    float peak = 0.0f;
    for (std::int64_t k = 0; k < K; k++) peak = std::fmax(peak, std::fabs(row[k]));
    const float inv = peak > 0.0f && peak <= 3.0e38f ? 127.0f / peak : 0.0f;
    for (std::int64_t k = 0; k < K; k++)
        codes[k] = static_cast<std::int8_t>(static_cast<int>(std::fmin(std::fmax(std::nearbyint(row[k] * inv), -127.0f), 127.0f)));
    return peak;
}

bool int8_rot_convert_host(const Int8RotSource& source, std::int64_t K, std::int64_t N, int group, std::int8_t* codes, float* peaks)
{
    if (source.type == kInt8RotCodes)
    {
        if (source.scales == nullptr) return false;
        std::memcpy(codes, source.data, static_cast<std::size_t>(K) * static_cast<std::size_t>(N));
        for (std::int64_t n = 0; n < N; n++) peaks[n] = source.scales[n] * 127.0f;
        return true;
    }
    if (!int8_rot_takes(source.type, K, N)) return false;
    const ggml_type type = static_cast<ggml_type>(source.type);
    const ggml_type_traits* traits = ggml_get_type_traits(type);
    const std::size_t stride = row_bytes(source.type, K);
    const auto* base = static_cast<const std::uint8_t*>(source.data);
    // Rows in runs, so a thread takes a few megabytes at a time.
    const std::int64_t run = std::max<std::int64_t>(1, (1 << 20) / K);
    parallel_for((N + run - 1) / run, [&](std::int64_t r)
    {
        std::vector<float> row(static_cast<std::size_t>(K));
        for (std::int64_t n = r * run; n < std::min(N, (r + 1) * run); n++)
        {
            const std::uint8_t* src = base + static_cast<std::size_t>(n) * stride;
            if (type == GGML_TYPE_F32) std::memcpy(row.data(), src, static_cast<std::size_t>(K) * sizeof(float));
            else traits->to_float(src, row.data(), K);
            int8_rot_rotate(row.data(), K, group);
            peaks[n] = int8_rot_round(row.data(), K, codes + static_cast<std::size_t>(n) * static_cast<std::size_t>(K));
        }
    });
    return true;
}

void int8_rot_tokens_host(const float* x, std::int64_t stride, bool swiglu, std::int64_t K, std::int64_t T, int group,
                          std::int8_t* codes, float* peaks)
{
    const std::int64_t run = std::max<std::int64_t>(1, (1 << 18) / K);
    parallel_for((T + run - 1) / run, [&](std::int64_t r)
    {
        std::vector<float> row(static_cast<std::size_t>(K));
        for (std::int64_t t = r * run; t < std::min(T, (r + 1) * run); t++)
        {
            const float* src = x + t * stride;
            if (swiglu)
                for (std::int64_t k = 0; k < K; k++)
                {
                    const float g = src[k];
                    row[static_cast<std::size_t>(k)] = (g / (1.0f + std::exp(-g))) * src[K + k];
                }
            else
                std::memcpy(row.data(), src, static_cast<std::size_t>(K) * sizeof(float));
            int8_rot_rotate(row.data(), K, group);
            peaks[t] = int8_rot_round(row.data(), K, codes + static_cast<std::size_t>(t) * static_cast<std::size_t>(K));
        }
    });
}

void int8_rot_product_host(const std::int8_t* xq, const float* xpeak, std::int64_t T, const std::int8_t* wq, const float* wpeak,
                           std::int64_t N, std::int64_t K, float* dst, std::int64_t ld)
{
    parallel_for(T, [&](std::int64_t t)
    {
        const std::int8_t* a = xq + t * K;
        const float sx = xpeak[t] * (1.0f / (127.0f * 127.0f));
        float* out = dst + t * ld;
        for (std::int64_t n = 0; n < N; n++)
        {
            const std::int8_t* b = wq + n * K;
            std::int32_t sum = 0;
            for (std::int64_t k = 0; k < K; k++) sum += static_cast<std::int32_t>(a[k]) * static_cast<std::int32_t>(b[k]);
            out[n] = static_cast<float>(sum) * (wpeak[n] * sx);
        }
    });
}

bool int8_rot_tokens_cpu(ggml_tensor* node, int group, bool swiglu)
{
    const ggml_tensor* x = node->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || x->data == nullptr || node->data == nullptr) return false;
    const std::int64_t K = swiglu ? x->ne[0] / 2 : x->ne[0], T = x->ne[1];
    auto* codes = static_cast<std::int8_t*>(node->data);
    auto* peaks = reinterpret_cast<float*>(codes + int8_rot_tokens_peaks_at(K, T));
    int8_rot_tokens_host(static_cast<const float*>(x->data), static_cast<std::int64_t>(x->nb[1] / sizeof(float)), swiglu, K, T, group,
                         codes, peaks);
    return true;
}

bool int8_rot_gemm_cpu(ggml_tensor* node, const Int8Rot* weight)
{
    const ggml_tensor* tokens = node->src[0];
    if (weight == nullptr || tokens == nullptr || tokens->data == nullptr || node->data == nullptr) return false;
    const std::int64_t K = weight->K, N = weight->N, T = node->ne[1];
    const auto* xq = static_cast<const std::int8_t*>(tokens->data);
    const auto* xpeak = reinterpret_cast<const float*>(xq + int8_rot_tokens_peaks_at(K, T));
    int8_rot_product_host(xq, xpeak, T, static_cast<const std::int8_t*>(weight->codes), static_cast<const float*>(weight->peaks), N, K,
                          static_cast<float*>(node->data), static_cast<std::int64_t>(node->nb[1] / sizeof(float)));
    return true;
}
} // namespace tsg
