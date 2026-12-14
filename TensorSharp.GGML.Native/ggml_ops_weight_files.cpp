// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Weights made resident on their devices straight from the model files (TSGgml_PreloadWeightFiles).
//
// A runtime weight is bound as a pointer into the mapped GGUF, and a graph that binds one the device has no copy of
// uploads it out of the mapping: every page is a fault served through the page cache inside the copy, one weight after
// another on the graph's thread, and the pages stay mapped into the process afterwards. DeepSeek V4's 86 GiB of routed
// experts went to its four A40s that way during the first step's warm-up: 31 s (2.7 GiB/s), and 86 GiB of the process's
// resident memory for the rest of its life (the legacy loader: 90 GiB in 8.9 s, 2.2 GiB resident).
//
// Here the same device copies (the host-buffer cache entries a graph's WEIGHT leaf of the same host bytes binds, as
// TSGgml_GraphPreloadWeights makes them) are written from the files themselves, the removed DeepSeek V4.1 native
// loader's way (its dsv4_upload_parallel): the byte ranges are cut into 64 MiB jobs sorted by file and offset,
// each reader thread takes ONE CONTIGUOUS RUN of them by bytes (per-descriptor read-ahead stays sequential; strided
// jobs read 1.2 GiB/s where contiguous ones read 2.2 on a network mount) and steals from the back of the furthest-behind
// run when done, reads each job with pread into its own staging buffer and writes it to the job's device
// (ggml_backend_tensor_set: ggml-cuda copies on the thread's own stream, ggml-vulkan under the device's lock), so reads
// and uploads to every device overlap. The mapping is never touched.
//
// Page cache: a job's file pages are dropped once its bytes are on the device exactly when the upload, plus the host-
// mapped bytes the model reads afterwards (host-only tables, host experts: the caller's `mapped_bytes`), plus 8 GiB do
// not fit the host's memory allowance (the cgroup limit; page cache is charged to it), and kept otherwise and whenever
// the allowance is unknown (tsg_load_page_cache.h).
#include "ggml_ops_internal.h"
#include "tsg_file_reads.h"
#include "tsg_load_page_cache.h"
#include "ggml_h3_weight_upload.h"
#if defined(TSG_GGML_USE_CUDA)
#include "ggml_ops_dit_offload.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <string>
#endif

#if defined(__linux__)
#include <fcntl.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace tsg;

namespace tsg
{
    // ggml_ops_core.cpp: what an opaque cache key stands for (its host bytes), so that a re-upload from the key reads them.
    void register_cache_key(const void* cache_key, const void* host_data, std::size_t bytes);
}

// One weight TSGgml_PreloadWeightFiles makes resident: the key of its device copy (as a graph's WEIGHT leaf binds it:
// its host bytes, or a quantized weight's opaque cache key), its host bytes, their count, the ggml type and extents, the
// device slot (rank) that holds it, and where the bytes are in the model files (`path` indexes the call's paths; -1:
// copied from `host` itself, a weight no file holds as is).
struct TSGgmlFileWeight
{
    void* key;
    void* host;
    std::int64_t bytes;
    std::int32_t type;
    std::int32_t nd;
    std::int64_t ne[4];
    std::int32_t rank;
    std::int32_t path;
    std::int64_t offset;
};
static_assert(sizeof(TSGgmlFileWeight) == 80, "TSGgmlFileWeight must match the managed layout");

namespace
{
    constexpr std::size_t kJobBytes = std::size_t{64} << 20;

    struct Upload
    {
        ggml_tensor* tensor;
        const TSGgmlFileWeight* weight;
        std::size_t bytes;
    };

    struct Job
    {
        std::size_t upload;
        std::size_t tensor_offset;
        std::size_t length;
        int path;
        std::uint64_t file_offset;
    };

    // Device copies bound and not yet written, on their own ranks: dropped unless the upload completes.
    struct PendingCopies
    {
        std::vector<std::pair<int, void*>> keys;
        bool committed = false;
        ~PendingCopies()
        {
            if (committed) return;
            for (const auto& [rank, key] : keys)
            {
                ScopedRank scoped(rank);
                try { invalidate_cached_buffer(key); }
                catch (...) {}
            }
        }
    };

    // A model file opened for reading. The managed side hands UTF-8 paths: on Windows they are widened (fopen would read
    // them in the ANSI code page), with the extended-length prefix past MAX_PATH.
    FILE* open_for_reading(const char* utf8)
    {
#if defined(_WIN32)
        const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
        if (n <= 1) return nullptr;
        std::wstring wide(static_cast<std::size_t>(n), L'\0');
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, &wide[0], n) != n) return nullptr;
        wide.resize(static_cast<std::size_t>(n) - 1);
        if (wide.size() >= 248 && wide.size() > 2 && wide[1] == L':' && wide.compare(0, 4, L"\\\\?\\") != 0)
            wide.insert(0, L"\\\\?\\");
        return _wfopen(wide.c_str(), L"rb");
#else
        return std::fopen(utf8, "rb");
#endif
    }

    // The host's memory allowance (the cgroup limit, else physical memory), 0 when unknown.
    std::uint64_t host_allowance()
    {
        const std::size_t limit = h3_upload_detail::host_memory_limit();
        return limit == std::numeric_limits<std::size_t>::max() ? 0 : static_cast<std::uint64_t>(limit);
    }

    // The legacy loader's split of jobs over threads: equal-byte contiguous runs, a finished thread taking the last
    // job of the run with the most left (at least two, so its owner's next claim never names the same job).
    class Runs
    {
    public:
        Runs(const std::vector<Job>& jobs, int threads) : runs_(static_cast<std::size_t>(threads))
        {
            std::size_t total = 0;
            for (const Job& j : jobs) total += j.length;
            std::size_t at = 0, acc = 0;
            for (int k = 0; k < threads; k++)
            {
                const std::size_t target = static_cast<std::size_t>(static_cast<double>(total) * (k + 1) / threads);
                const std::size_t begin = at;
                while (at < jobs.size() && (acc < target || k == threads - 1))
                {
                    acc += jobs[at].length;
                    at++;
                    if (k == threads - 1 ? at == jobs.size() : acc >= target) break;
                }
                runs_[static_cast<std::size_t>(k)].next.store(begin, std::memory_order_relaxed);
                runs_[static_cast<std::size_t>(k)].end.store(at, std::memory_order_relaxed);
            }
            runs_[static_cast<std::size_t>(threads) - 1].end.store(jobs.size(), std::memory_order_relaxed);
        }

        bool claim(int k, std::size_t& out)
        {
            const std::size_t own = runs_[static_cast<std::size_t>(k)].next.fetch_add(1, std::memory_order_relaxed);
            if (own < runs_[static_cast<std::size_t>(k)].end.load(std::memory_order_acquire)) { out = own; return true; }
            std::lock_guard<std::mutex> lock(steal_);
            int victim = -1;
            std::size_t most = 0;
            for (std::size_t v = 0; v < runs_.size(); v++)
            {
                const std::size_t next = runs_[v].next.load(std::memory_order_relaxed);
                const std::size_t end = runs_[v].end.load(std::memory_order_relaxed);
                const std::size_t left = end > next ? end - next : 0;
                if (left > most) { most = left; victim = static_cast<int>(v); }
            }
            if (victim < 0 || most < 2) return false;
            const std::size_t take = runs_[static_cast<std::size_t>(victim)].end.load(std::memory_order_relaxed) - 1;
            runs_[static_cast<std::size_t>(victim)].end.store(take, std::memory_order_release);
            out = take;
            return true;
        }

    private:
        struct Run { std::atomic<std::size_t> next{0}; std::atomic<std::size_t> end{0}; };
        std::vector<Run> runs_;
        std::mutex steal_;
    };
}

// Make `count` weights resident on their devices (each on its `rank`'s backend), written from the model files `paths`
// by up to `threads` readers (see the top of this file). A weight the device already holds is left as it is; one its
// device cache does not take (a zero-copy host wrap, a buffer past the device's limit, a device-copy budget) is left to
// the graphs that bind it. Outputs (each nullable): per weight whether its device holds it now (`resident`, count
// entries), how many weights and bytes were written now, and whether the uploaded ranges' page cache was dropped.
// 1 on success; 0 with the error set, every copy it bound dropped again.
TSG_EXPORT int TSGgml_PreloadWeightFiles(const TSGgmlFileWeight* items, int count, const char* const* paths, int path_count,
    int threads, std::int64_t mapped_bytes, const char* tag, std::int32_t* resident, int* uploaded, std::int64_t* uploaded_bytes,
    int* dropped_cache)
{
    try
    {
        if (resident != nullptr) for (int i = 0; i < count; i++) resident[i] = 0;
        if (uploaded != nullptr) *uploaded = 0;
        if (uploaded_bytes != nullptr) *uploaded_bytes = 0;
        if (dropped_cache != nullptr) *dropped_cache = 0;
        const char* name = tag != nullptr ? tag : "weight files";
        if (count < 0 || (count > 0 && items == nullptr) || path_count < 0 || (path_count > 0 && paths == nullptr))
            throw std::runtime_error(std::string(name) + ": bad weight file upload list");
        if (count == 0) { clear_last_error(); return 1; }
        const int devices = std::max(1, g_device_count.load(std::memory_order_acquire));

        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * static_cast<std::size_t>(count) + 1024;
        params.no_alloc = true;
        ContextHandle ctx(ggml_init(params));
        if (ctx.value == nullptr) throw std::runtime_error(std::string(name) + ": the upload's context could not be made");

        const auto bind_begin = std::chrono::steady_clock::now();
        std::vector<Upload> uploads;
        PendingCopies pending;
        std::vector<bool> ranks(static_cast<std::size_t>(devices), false);
        std::vector<ggml_tensor*> tensors(static_cast<std::size_t>(count), nullptr);
        for (int i = 0; i < count; i++)
        {
            const TSGgmlFileWeight& w = items[i];
            const std::string which = std::string(name) + ": weight " + std::to_string(i);
            if (w.key == nullptr || w.host == nullptr || w.nd < 1 || w.nd > 4 || w.type < 0 || w.type >= GGML_TYPE_COUNT)
                throw std::runtime_error(which + " is not a weight");
            if (w.rank < 0 || w.rank >= devices) throw std::runtime_error(which + " names device slot " + std::to_string(w.rank));
            if (w.path < -1 || w.path >= path_count || (w.path >= 0 && (paths[w.path] == nullptr || w.offset < 0)))
                throw std::runtime_error(which + " names no file range");
            // A key that is not the host bytes resolves to them for any upload from the key (TSGgml_PreloadQuantizedWeight's
            // rule), registered before anything may hand the key to an op.
            if (w.key != w.host) register_cache_key(w.key, w.host, static_cast<std::size_t>(w.bytes));
            ggml_tensor* t = ggml_new_tensor(ctx.value, static_cast<ggml_type>(w.type), w.nd, w.ne);
            if (t == nullptr) throw std::runtime_error(which + " could not be made");
            if (w.bytes < 0 || static_cast<std::size_t>(w.bytes) < ggml_nbytes(t))
                throw std::runtime_error(which + " has fewer host bytes than its tensor");
            tensors[static_cast<std::size_t>(i)] = t;
            if (!ranks[static_cast<std::size_t>(w.rank)])
            {
                ScopedRank scoped(w.rank);
                if (!ensure_backend() || g_backend == nullptr) throw std::runtime_error(which + ": its device has no backend");
                // A bind below may replace a cached buffer queued work still reads.
                host_read_barrier();
                ranks[static_cast<std::size_t>(w.rank)] = true;
            }
        }

        // Each device's new copies as slices of a few shared buffers (one per run up to the buffer type's limit), the
        // way TSGgml_ZeroDeviceCopies places a slot's caches: one allocation per weight cost DeepSeek V4 0731 ~0.9 ms
        // each, 0.7 s for its 791 other weights over four A40s. A weight its device already holds, one past the limit
        // alone and every weight under a device-copy budget take the per-weight bind below; so does a run whose buffer
        // could not be allocated (that bind says whether the device is out of memory).
        std::vector<bool> fresh(static_cast<std::size_t>(count), false);
        int shared_buffers = 0;
        for (int r = 0; r < devices; r++)
        {
            if (!ranks[static_cast<std::size_t>(r)]) continue;
            ScopedRank scoped(r);
            ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
            if (dev == nullptr || buft == nullptr || !prefers_device_local_cache(dev)) continue;
            const std::size_t alignment = std::max<std::size_t>(ggml_backend_buft_get_alignment(buft), 256);
            const std::size_t max_size = ggml_backend_buft_get_max_size(buft);
            auto align_up = [alignment](std::size_t v) { return (v + alignment - 1) / alignment * alignment; };
            struct Group
            {
                std::size_t total = 0;
                std::vector<std::pair<int, std::size_t>> members;   // item, offset
            };
            std::vector<int> candidates;
            {
                std::lock_guard<std::mutex> preloaded(g_preloaded_buffer_cache_mutex);
                for (int i = 0; i < count; i++)
                    if (items[i].rank == r && g_preloaded_buffer_cache.count(items[i].key) == 0) candidates.push_back(i);
            }
            std::vector<Group> groups;
            {
                std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
                if (g_device_copy_budget_bytes > 0) continue;
                for (int i : candidates)
                {
                    if (g_host_buffer_cache.count(items[i].key) != 0) continue;
                    const std::size_t size = align_up(ggml_backend_buft_get_alloc_size(buft, tensors[static_cast<std::size_t>(i)]));
                    if (size > max_size) continue;
                    if (groups.empty() || groups.back().total + size > max_size) groups.emplace_back();
                    groups.back().members.emplace_back(i, groups.back().total);
                    groups.back().total += size;
                }
            }
            for (Group& g : groups)
            {
                ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, g.total);
                if (buffer == nullptr)
                {
                    std::fprintf(stderr, "[%s] device slot %d could not allocate %.2f GiB for %zu weights in one buffer; "
                        "each takes its own\n", name, r, static_cast<double>(g.total) / static_cast<double>(std::uint64_t{1} << 30),
                        g.members.size());
                    std::fflush(stderr);
                    continue;
                }
                ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                shared_buffers++;
                std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
                int owners = 0;
                for (std::size_t m = 0; m < g.members.size(); m++)
                {
                    const auto [i, offset] = g.members[m];
                    const std::size_t end = m + 1 < g.members.size() ? g.members[m + 1].second : g.total;
                    CachedHostBuffer entry;
                    entry.buffer = buffer;
                    entry.bytes = ggml_nbytes(tensors[static_cast<std::size_t>(i)]);
                    entry.buffer_size = end - offset;
                    entry.mode = CachedBufferMode::DeviceCopy;
                    entry.offset = offset;
                    g_host_buffer_cache[items[i].key] = entry;
                    g_device_copy_resident_bytes += static_cast<std::int64_t>(entry.buffer_size);
                    // Unwritten until the reads below land: dropped again unless the upload completes.
                    pending.keys.emplace_back(r, items[i].key);
                    fresh[static_cast<std::size_t>(i)] = true;
                    ++owners;
                }
                g_shared_buffer_refs[buffer] = owners;
            }
        }

        for (int i = 0; i < count; i++)
        {
            const TSGgmlFileWeight& w = items[i];
            ggml_tensor* t = tensors[static_cast<std::size_t>(i)];
            const std::size_t bytes = ggml_nbytes(t);
            ScopedRank scoped(w.rank);
            bool needs = false;
            if (!try_bind_cached_tensor(g_backend, ggml_backend_get_device(g_backend), t, w.key, bytes, needs,
                    GGML_BACKEND_BUFFER_USAGE_WEIGHTS))
            {
                const std::string which = std::string(name) + ": weight " + std::to_string(i);
                if (fresh[static_cast<std::size_t>(i)])
                    throw std::runtime_error(which + ": its slice of a shared device buffer could not be bound");
                // Not taken: a buffer past the device's single-buffer limit (ggml-vulkan's maxBufferSize) or a device-copy
                // budget leaves the weight to its graphs (the caller keeps its host bytes); anything else is the device
                // out of memory, said here rather than at the first step that binds it.
                ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
                const std::size_t alloc = buft != nullptr ? ggml_backend_buft_get_alloc_size(buft, t) : 0;
                std::int64_t budget = 0;
                {
                    std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
                    budget = g_device_copy_budget_bytes;
                }
                if (buft != nullptr && alloc <= ggml_backend_buft_get_max_size(buft) && budget <= 0)
                    throw std::runtime_error(which + ": its device (slot " + std::to_string(w.rank) + ") could not allocate " +
                        std::to_string(alloc) + " bytes for it (out of device memory)");
                continue;
            }
            if (resident != nullptr) resident[i] = 1;
            if (fresh[static_cast<std::size_t>(i)])
            {
                uploads.push_back({ t, &w, bytes });
                continue;
            }
            if (!needs) continue;
            pending.keys.emplace_back(w.rank, w.key);
            uploads.push_back({ t, &w, bytes });
        }
        const double bind_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - bind_begin).count();

        std::vector<Job> jobs;
        std::uint64_t file_bytes = 0, copy_bytes = 0;
        for (std::size_t u = 0; u < uploads.size(); u++)
        {
            const TSGgmlFileWeight& w = *uploads[u].weight;
            if (w.path < 0) { copy_bytes += uploads[u].bytes; continue; }
            for (std::size_t at = 0; at < uploads[u].bytes; at += kJobBytes)
                jobs.push_back({ u, at, std::min(kJobBytes, uploads[u].bytes - at), w.path,
                    static_cast<std::uint64_t>(w.offset) + at });
            file_bytes += uploads[u].bytes;
        }
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b)
        {
            return a.path != b.path ? a.path < b.path : a.file_offset < b.file_offset;
        });

        const std::uint64_t allowance = host_allowance();
        tsg_files::drop_cache_decision drop = tsg_files::decide_drop_cache(nullptr, file_bytes,
            mapped_bytes > 0 ? static_cast<std::uint64_t>(mapped_bytes) : 0, allowance);
#if !defined(__linux__)
        // Only Linux drops a range's page cache (posix_fadvise DONTNEED): elsewhere the uploaded pages stay cached, and the
        // OS gives them up under pressure as any clean page (macOS has whole-descriptor F_NOCACHE only; Windows none here).
        const bool exceeds = drop.drop;
        drop.drop = false;
#else
        const bool exceeds = drop.drop;
#endif

        const auto begin = std::chrono::steady_clock::now();
        int readers = std::max(1, std::min(threads > 0 ? threads : 16, static_cast<int>(std::max<std::size_t>(jobs.size(), 1))));
        if (!jobs.empty())
        {
            Runs runs(jobs, readers);
            std::atomic<bool> failed(false);
            std::mutex error_mutex;
            std::string error;
            auto fail = [&](const std::string& message)
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (error.empty()) error = message;
                failed.store(true, std::memory_order_relaxed);
            };
            auto worker = [&](int k)
            {
                std::vector<FILE*> files(static_cast<std::size_t>(path_count), nullptr);
                std::vector<unsigned char> staging;
                try
                {
                    std::size_t i = 0;
                    while (!failed.load(std::memory_order_relaxed) && runs.claim(k, i))
                    {
                        const Job& j = jobs[i];
                        FILE*& f = files[static_cast<std::size_t>(j.path)];
                        if (f == nullptr && (f = open_for_reading(paths[j.path])) == nullptr)
                        {
                            fail(std::string(name) + ": cannot open " + paths[j.path] + " (" + std::strerror(errno) + ")");
                            break;
                        }
                        if (staging.size() < j.length) staging.resize(j.length);
                        const Upload& u = uploads[j.upload];
                        const auto read = tsg_files::read_range_exact(staging.data(), j.length, j.file_offset,
                            [&](std::uint64_t offset, void* data, std::size_t length)
                            {
#if defined(_WIN32)
                                return tsg_files::fread_at(f, offset, data, length);
#else
                                return tsg_files::pread_at(fileno(f), offset, data, length);
#endif
                            },
                            [&](const tsg_files::exact_read_retry& retry)
                            {
                                std::fprintf(stderr, "[%s] read retry %u/5 in %s at offset %llu: errno=%d (%s)\n", name,
                                    retry.number, paths[j.path], static_cast<unsigned long long>(retry.offset), retry.error,
                                    std::strerror(retry.error));
                            });
                        if (!read.ok)
                        {
                            fail(std::string(name) + ": " + paths[j.path] + ": " +
                                tsg_files::exact_read_failure(read, j.length, j.file_offset));
                            break;
                        }
                        ggml_backend_tensor_set(u.tensor, staging.data(), j.tensor_offset, j.length);
#if defined(__linux__)
                        if (drop.drop)
                            posix_fadvise(fileno(f), static_cast<off_t>(j.file_offset), static_cast<off_t>(j.length), POSIX_FADV_DONTNEED);
#endif
                    }
                }
                catch (const std::exception& ex) { fail(std::string(name) + ": " + ex.what()); }
                catch (...) { fail(std::string(name) + ": the upload failed"); }
                for (FILE* f : files) if (f != nullptr) std::fclose(f);
            };
            // Every reader on a thread of its own: a copy makes its device current on the calling thread (ggml-cuda's
            // set_tensor), and the caller's current device must stay as it was.
            std::vector<std::thread> pool;
            pool.reserve(static_cast<std::size_t>(readers));
            try
            {
                for (int k = 0; k < readers; k++) pool.emplace_back(worker, k);
            }
            catch (...)
            {
                fail(std::string(name) + ": the reader threads could not be started");
            }
            for (std::thread& th : pool) th.join();
            if (failed.load()) throw std::runtime_error(error);
        }
        // Weights no file holds as they are: written from their host bytes, each on a thread of its own (a host-sourced copy is a
        // pageable copy the calling thread waits for, so the devices take theirs at the same time: the rank expert stacks of a
        // tensor-parallel load are one such weight a rank).
        {
            std::vector<std::size_t> host_uploads;
            for (std::size_t u = 0; u < uploads.size(); u++)
                if (uploads[u].weight->path < 0) host_uploads.push_back(u);
            if (host_uploads.size() <= 1)
            {
                for (std::size_t u : host_uploads) ggml_backend_tensor_set(uploads[u].tensor, uploads[u].weight->host, 0, uploads[u].bytes);
            }
            else
            {
                std::atomic<std::size_t> next(0);
                std::atomic<bool> failed(false);
                std::string error;
                std::mutex error_mutex;
                const int writers = std::max(1, std::min(threads > 0 ? threads : 16, static_cast<int>(host_uploads.size())));
                std::vector<std::thread> pool;
                pool.reserve(static_cast<std::size_t>(writers));
                for (int k = 0; k < writers; k++)
                    pool.emplace_back([&]()
                    {
                        try
                        {
                            for (std::size_t i; !failed.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < host_uploads.size();)
                            {
                                const Upload& u = uploads[host_uploads[i]];
                                ggml_backend_tensor_set(u.tensor, u.weight->host, 0, u.bytes);
                            }
                        }
                        catch (const std::exception& ex)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (error.empty()) error = std::string(name) + ": " + ex.what();
                            failed.store(true);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (error.empty()) error = std::string(name) + ": a host-sourced upload failed";
                            failed.store(true);
                        }
                    });
                for (std::thread& th : pool) th.join();
                if (failed.load()) throw std::runtime_error(error);
            }
        }
        for (int r = 0; r < devices; r++)
            if (ranks[static_cast<std::size_t>(r)])
            {
                ScopedRank scoped(r);
                sync_backend(g_backend);
            }
        pending.committed = true;
#if defined(TSG_GGML_USE_CUDA)
        // The int8 and FP8 routes keep what they derive from a weight by its device address (TSGgml_GraphPreloadWeights).
        if (!uploads.empty())
        {
            tsg_cuda_q4k_gemm_forget_weights();
            tsg_cuda_f16_gemm_forget_weights();
        }
#endif
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        const double gib = static_cast<double>(file_bytes + copy_bytes) / static_cast<double>(std::uint64_t{1} << 30);
        if (!uploads.empty())
        {
            std::fprintf(stderr, "[%s] %zu weights bound in %.2fs (%d shared device buffers), %.1f GiB written to the devices "
                "from the model files in %.1fs (%.1f GiB/s, %d readers); their page cache %s (%.1f GiB uploaded + %.1f GiB "
                "host-mapped + 8 GiB headroom %s the %.1f GiB host allowance)\n", name, uploads.size(), bind_seconds,
                shared_buffers, gib, seconds, seconds > 0 ? gib / seconds : 0.0, jobs.empty() ? 0 : readers,
                drop.drop ? "dropped" : "kept",
                static_cast<double>(file_bytes) / static_cast<double>(std::uint64_t{1} << 30),
                static_cast<double>(std::max<std::int64_t>(mapped_bytes, 0)) / static_cast<double>(std::uint64_t{1} << 30),
                !drop.allowance_known ? "against an unknown" : exceeds ? "exceed" : "fit",
                static_cast<double>(allowance) / static_cast<double>(std::uint64_t{1} << 30));
            std::fflush(stderr);
        }
        if (uploaded != nullptr) *uploaded = static_cast<int>(uploads.size());
        if (uploaded_bytes != nullptr) *uploaded_bytes = static_cast<std::int64_t>(file_bytes + copy_bytes);
        if (dropped_cache != nullptr) *dropped_cache = drop.drop && !jobs.empty() ? 1 : 0;
        clear_last_error();
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
    catch (...)
    {
        set_last_error("weight file upload failed");
        return 0;
    }
}
