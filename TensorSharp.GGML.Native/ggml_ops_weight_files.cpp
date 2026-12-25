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
// run when done, reads each job with pread into its own staging memory and writes it to the job's device
// (ggml_backend_tensor_set: ggml-cuda copies on the thread's own stream, ggml-vulkan under the device's lock), so reads
// and uploads to every device overlap. The mapping is never touched.
//
// The staging is memory the device reads itself (its host buffer type: page-locked for ggml-cuda, a mapped Vulkan buffer
// for ggml-vulkan), a slice for each reader. Ordinary memory is not: the CUDA driver copied every job a second time, through
// staging of its own and one job after another, and ggml-vulkan did the same under its device's lock, so the readers waited
// there for each other (Qwen4-35B-A3B from a warm page cache on an A40, PCIe 4.0 x16: 21.7 GiB at 6.0 GiB/s with eight
// readers). On a CUDA device a reader fills one half of its slice while the other half is on its way
// (tsg_cuda_slice_copies.h); a Vulkan copy is waited for, so there it takes a larger slice whole.
// A weight no file holds as it is (a fused projection, a converted copy) is written from its host bytes the same way, by
// the same readers.
//
// Page cache: a job's file pages are dropped once its bytes are on the device exactly when the upload, plus the host-
// mapped bytes the model reads afterwards (host-only tables, host experts: the caller's `mapped_bytes`), plus 8 GiB do
// not fit the host's memory allowance (the cgroup limit; page cache is charged to it), and kept otherwise and whenever
// the allowance is unknown (tsg_load_page_cache.h).
#include "ggml_ops_internal.h"
#include "tsg_file_reads.h"
#include "tsg_load_page_cache.h"
#include "ggml_h3_weight_upload.h"
#include "tsg_int4_groups.h"
#if defined(TSG_GGML_USE_CUDA)
#include "ggml_ops_dit_offload.h"
#include "tsg_cuda_slice_copies.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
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
// copied from `host` itself, a weight no file holds as is). `packed`: its graphs read it as the packed copy of an INT4 matrix
// in groups of 256 alone (tsg_int4_groups.h), so that copy is made in the weight's place where the device's kernels and the
// matrix are such ones.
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
    std::int32_t packed;
    std::int32_t reserved;
};
static_assert(sizeof(TSGgmlFileWeight) == 88, "TSGgmlFileWeight must match the managed layout");

// One piece of a weight TSGgml_PreloadWeightFilePieces assembles on its device (a weight whose `path` is -2): `length` bytes
// land at `tensor_offset` of weight `item`'s device copy, read from file `path` at `file_offset`, contiguous
// (`source_row` 0) or as rows of `row_bytes` each `source_row` bytes apart in the file (a column slice of a row-major
// weight: a tensor-parallel rank's input columns). The pieces of one `group` are served by ONE read of the file range
// they span (every rank's slice of an expert: its rows read once, cut for each rank), so a group spans at most
// kGroupBytes and one file; a single contiguous piece (a part of a weight fused at load) is read as a file weight's
// range is, whatever its length.
struct TSGgmlFilePiece
{
    std::int32_t item;
    std::int32_t path;
    std::int64_t file_offset;
    std::int64_t tensor_offset;
    std::int64_t length;
    std::int64_t source_row;
    std::int64_t row_bytes;
    std::int64_t group;
};
static_assert(sizeof(TSGgmlFilePiece) == 56, "TSGgmlFilePiece must match the managed layout");

namespace
{
    constexpr std::size_t kJobBytes = std::size_t{64} << 20;
    // A reader's slice of the staging memory: so many parts of so many bytes, each filled and copied by itself.
    struct StagingSlice
    {
        int parts;
        std::size_t part_bytes;
        std::size_t bytes() const { return part_bytes * static_cast<std::size_t>(parts); }
    };
    constexpr StagingSlice kAsyncSlice{ 2, std::size_t{2} << 20 };   // one part under way while the other is filled
    constexpr StagingSlice kSyncSlice{ 1, std::size_t{8} << 20 };
    // The widest file range one group of pieces may span (one read serves the group).
    constexpr std::uint64_t kGroupBytes = std::uint64_t{256} << 20;

    struct Upload
    {
        ggml_tensor* tensor;
        const TSGgmlFileWeight* weight;
        std::size_t bytes;
        int packing = -1;   // the Packing whose device bytes it goes to; -1: its tensor is bound
    };

    // Device memory for the bytes of weights that are packed once they are all there: a weight takes a buffer with its first
    // write and gives it back after its last. The readers work through contiguous runs of the file, so there are about as many
    // at a time as readers.
    class PackingMemory
    {
    public:
        ~PackingMemory() { for (const auto& [rank, buffer] : free_) ggml_backend_buffer_free(buffer); }

        // For `tensor` on `rank`, the active one: with the padding its backend puts behind a quantized matrix's rows.
        ggml_backend_buffer_t take(int rank, const ggml_tensor* tensor)
        {
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
            const std::size_t bytes = ggml_backend_buft_get_alloc_size(buft, tensor);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (std::size_t i = 0; i < free_.size(); i++)
                {
                    const std::size_t size = ggml_backend_buffer_get_size(free_[i].second);
                    if (free_[i].first != rank || size < bytes || size > 2 * bytes) continue;
                    ggml_backend_buffer_t buffer = free_[i].second;
                    free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(i));
                    return buffer;
                }
            }
            return ggml_backend_buft_alloc_buffer(buft, bytes);
        }

        void give(int rank, ggml_backend_buffer_t buffer)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            free_.emplace_back(rank, buffer);
        }

    private:
        std::mutex mutex_;
        std::vector<std::pair<int, ggml_backend_buffer_t>> free_;
    };

    // A weight on its way to its packed copy.
    struct Packing
    {
        std::mutex mutex;
        ggml_backend_buffer_t buffer = nullptr;   // where its bytes go until they are packed
        std::atomic<std::size_t> left{0};         // bytes not written yet
        ~Packing() { if (buffer != nullptr) ggml_backend_buffer_free(buffer); }
    };

    // Host memory a device reads itself, a slice for each reader (see the top of this file).
    class UploadStaging
    {
    public:
        UploadStaging() = default;
        UploadStaging(const UploadStaging&) = delete;
        UploadStaging& operator=(const UploadStaging&) = delete;
        ~UploadStaging() { if (buffer_ != nullptr) ggml_backend_buffer_free(buffer_); }

        // From the host buffer type of the active rank's device (one is every device's: ggml-cuda's page-locked memory is
        // locked for all of them; a Vulkan device the buffer does not belong to copies out of it as out of ordinary memory).
        // Nothing where the device has none or cannot give it: the readers then stage in memory of their own.
        void allocate(int readers, StagingSlice slice)
        {
            slice_ = slice;
            ggml_backend_dev_t dev = g_backend != nullptr ? ggml_backend_get_device(g_backend) : nullptr;
            ggml_backend_buffer_type_t host = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (host == nullptr || readers <= 0) return;
            buffer_ = ggml_backend_buft_alloc_buffer(host, slice.bytes() * static_cast<std::size_t>(readers));
            if (buffer_ != nullptr) base_ = static_cast<unsigned char*>(ggml_backend_buffer_get_base(buffer_));
        }

        // Reader `k`'s slice, or null.
        unsigned char* slice(int k) const { return base_ != nullptr ? base_ + slice_.bytes() * static_cast<std::size_t>(k) : nullptr; }

    private:
        StagingSlice slice_{};
        ggml_backend_buffer_t buffer_ = nullptr;
        unsigned char* base_ = nullptr;
    };

    struct Job
    {
        std::size_t upload;
        std::size_t tensor_offset;
        std::size_t length;          // bytes read (a group: the range its pieces span)
        int path;                    // -1: from the weight's host bytes, at tensor_offset
        std::uint64_t file_offset;
        std::size_t piece_begin = 0; // a group's pieces: [piece_begin, piece_end) of the sorted pieces (none: a plain range)
        std::size_t piece_end = 0;
    };

    // A piece's last byte in the file, past its first.
    std::uint64_t piece_span(const TSGgmlFilePiece& p)
    {
        if (p.source_row == 0) return static_cast<std::uint64_t>(p.length);
        const std::uint64_t rows = static_cast<std::uint64_t>(p.length / p.row_bytes);
        return (rows - 1) * static_cast<std::uint64_t>(p.source_row) + static_cast<std::uint64_t>(p.row_bytes);
    }

    // Device copies bound and not yet written (or packed), on their own ranks: dropped unless the upload completes.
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
static int preload_weight_files(const TSGgmlFileWeight* items, int count, const TSGgmlFilePiece* pieces_in, int piece_count,
    const char* const* paths, int path_count, int threads, std::int64_t mapped_bytes, const char* tag, std::int32_t* resident,
    int* uploaded, std::int64_t* uploaded_bytes, int* dropped_cache)
{
    try
    {
        if (resident != nullptr) for (int i = 0; i < count; i++) resident[i] = 0;
        if (uploaded != nullptr) *uploaded = 0;
        if (uploaded_bytes != nullptr) *uploaded_bytes = 0;
        if (dropped_cache != nullptr) *dropped_cache = 0;
        const char* name = tag != nullptr ? tag : "weight files";
        if (count < 0 || (count > 0 && items == nullptr) || path_count < 0 || (path_count > 0 && paths == nullptr)
            || piece_count < 0 || (piece_count > 0 && pieces_in == nullptr))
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
        PackingMemory packing_memory;
        std::deque<Packing> packings;
        std::vector<bool> ranks(static_cast<std::size_t>(devices), false);
        std::vector<ggml_tensor*> tensors(static_cast<std::size_t>(count), nullptr);
        for (int i = 0; i < count; i++)
        {
            const TSGgmlFileWeight& w = items[i];
            const std::string which = std::string(name) + ": weight " + std::to_string(i);
            if (w.key == nullptr || w.host == nullptr || w.nd < 1 || w.nd > 4 || w.type < 0 || w.type >= GGML_TYPE_COUNT)
                throw std::runtime_error(which + " is not a weight");
            if (w.rank < 0 || w.rank >= devices) throw std::runtime_error(which + " names device slot " + std::to_string(w.rank));
            if (w.path < -2 || w.path >= path_count || (w.path >= 0 && (paths[w.path] == nullptr || w.offset < 0)))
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

        // The pieces, by group then file offset: each pieced weight's are in range and add up to its bytes; a group is one file
        // and spans at most kGroupBytes.
        std::vector<TSGgmlFilePiece> pieces(pieces_in, pieces_in + piece_count);
        {
            std::vector<std::uint64_t> covered(static_cast<std::size_t>(count), 0);
            for (std::size_t k = 0; k < pieces.size(); k++)
            {
                const TSGgmlFilePiece& p = pieces[k];
                const std::string which = std::string(name) + ": piece " + std::to_string(k);
                if (p.item < 0 || p.item >= count || items[p.item].path != -2)
                    throw std::runtime_error(which + " names no pieced weight");
                if (p.path < 0 || p.path >= path_count || paths[p.path] == nullptr || p.file_offset < 0 || p.tensor_offset < 0
                    || p.length <= 0 || p.source_row < 0 || (p.source_row > 0 && (p.row_bytes <= 0 || p.row_bytes > p.source_row
                    || p.length % p.row_bytes != 0)))
                    throw std::runtime_error(which + " names no file range");
                const std::size_t nbytes = ggml_nbytes(tensors[static_cast<std::size_t>(p.item)]);
                if (static_cast<std::uint64_t>(p.tensor_offset) + static_cast<std::uint64_t>(p.length) > nbytes)
                    throw std::runtime_error(which + " lands past its weight's end");
                covered[static_cast<std::size_t>(p.item)] += static_cast<std::uint64_t>(p.length);
            }
            for (int i = 0; i < count; i++)
                if (items[i].path == -2 && covered[static_cast<std::size_t>(i)] != ggml_nbytes(tensors[static_cast<std::size_t>(i)]))
                    throw std::runtime_error(std::string(name) + ": weight " + std::to_string(i) + "'s pieces hold " +
                        std::to_string(covered[static_cast<std::size_t>(i)]) + " of its " +
                        std::to_string(ggml_nbytes(tensors[static_cast<std::size_t>(i)])) + " bytes");
            std::sort(pieces.begin(), pieces.end(), [](const TSGgmlFilePiece& a, const TSGgmlFilePiece& b)
            {
                return a.group != b.group ? a.group < b.group : a.file_offset < b.file_offset;
            });
        }

        // Each device's new copies as slices of a few shared buffers (one per run up to the buffer type's limit), the
        // way TSGgml_ZeroDeviceCopies places a slot's caches: one allocation per weight cost DeepSeek V4 0731 ~0.9 ms
        // each, 0.7 s for its 791 other weights over four A40s. A weight its device already holds, one past the limit
        // alone and every weight under a device-copy budget take the per-weight bind below; so does a run whose buffer
        // could not be allocated (that bind says whether the device is out of memory).
        std::vector<bool> fresh(static_cast<std::size_t>(count), false);
        // Weights that go to the device as packed INT4 copies: their Q4_K bytes are bound nowhere.
        std::vector<bool> packed(static_cast<std::size_t>(count), false);
        for (int i = 0; i < count; i++)
        {
            const TSGgmlFileWeight& w = items[i];
            if (w.packed == 0 || w.nd > 2) continue;
            ScopedRank scoped(w.rank);
            packed[static_cast<std::size_t>(i)] = int4_groups_takes_device_bytes(g_backend, w.type, w.ne[0], w.nd > 1 ? w.ne[1] : 1);
        }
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
                    if (items[i].rank == r && !packed[static_cast<std::size_t>(i)] && g_preloaded_buffer_cache.count(items[i].key) == 0)
                        candidates.push_back(i);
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
            if (packed[static_cast<std::size_t>(i)])
            {
                packings.emplace_back();
                packings.back().left.store(bytes, std::memory_order_relaxed);
                uploads.push_back({ t, &w, bytes, static_cast<int>(packings.size()) - 1 });
                pending.keys.emplace_back(w.rank, w.key);
                if (resident != nullptr) resident[i] = 1;
                continue;
            }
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
        // `length` bytes at `offset` of upload `u`'s weight. A weight to be packed is, by the writer of its last bytes; one that
        // turns out not to be all groups of 256 (or has no room for the copy beside its bytes) is bound as it is, from them.
        auto write = [&](std::size_t u, const void* from, std::size_t offset, std::size_t length)
        {
            Upload& up = uploads[u];
            if (up.packing < 0)
            {
                ggml_backend_tensor_set(up.tensor, from, offset, length);
                return;
            }
            const TSGgmlFileWeight& w = *up.weight;
            const std::string which = std::string(name) + ": weight " + std::to_string(up.weight - items);
            ScopedRank scoped(w.rank);
            Packing& p = packings[static_cast<std::size_t>(up.packing)];
            {
                std::lock_guard<std::mutex> lock(p.mutex);
                if (p.buffer == nullptr)
                {
                    p.buffer = packing_memory.take(w.rank, up.tensor);
                    if (p.buffer == nullptr
                        || ggml_backend_tensor_alloc(p.buffer, up.tensor, ggml_backend_buffer_get_base(p.buffer)) != GGML_STATUS_SUCCESS)
                        throw std::runtime_error(which + ": its device (slot " + std::to_string(w.rank) + ") could not allocate " +
                            std::to_string(up.bytes) + " bytes to pack it (out of device memory)");
                }
            }
            ggml_backend_tensor_set(up.tensor, from, offset, length);
            if (p.left.fetch_sub(length, std::memory_order_acq_rel) != length) return;
            if (!int4_groups_from_device_bytes(g_backend, w.key, w.ne[0], w.nd > 1 ? w.ne[1] : 1, up.tensor->data))
            {
                ggml_tensor bound = *up.tensor;
                bound.buffer = nullptr;
                bound.data = nullptr;
                bool needs = false;
                if (!try_bind_cached_tensor(g_backend, ggml_backend_get_device(g_backend), &bound, w.key, up.bytes, needs,
                        GGML_BACKEND_BUFFER_USAGE_WEIGHTS))
                    throw std::runtime_error(which + ": its device (slot " + std::to_string(w.rank) + ") could not allocate " +
                        std::to_string(up.bytes) + " bytes for it (out of device memory)");
                ggml_backend_tensor_copy(up.tensor, &bound);
            }
            std::lock_guard<std::mutex> lock(p.mutex);
            packing_memory.give(w.rank, p.buffer);
            p.buffer = nullptr;
        };
        const double bind_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - bind_begin).count();

        std::vector<Job> jobs;
        std::uint64_t file_bytes = 0, copy_bytes = 0;
        // A pieced weight's upload, by item (none: resident already, or left to its graphs).
        std::vector<std::size_t> upload_of(static_cast<std::size_t>(count), SIZE_MAX);
        for (std::size_t u = 0; u < uploads.size(); u++)
            if (uploads[u].weight->path == -2) upload_of[static_cast<std::size_t>(uploads[u].weight - items)] = u;
        for (std::size_t k = 0; k < pieces.size();)
        {
            std::size_t end = k;
            std::uint64_t first = UINT64_MAX, last = 0;
            bool any = false;
            for (; end < pieces.size() && pieces[end].group == pieces[k].group; end++)
            {
                const TSGgmlFilePiece& p = pieces[end];
                if (p.path != pieces[k].path)
                    throw std::runtime_error(std::string(name) + ": a group of pieces reads two files");
                first = std::min(first, static_cast<std::uint64_t>(p.file_offset));
                last = std::max(last, static_cast<std::uint64_t>(p.file_offset) + piece_span(p));
                any = any || upload_of[static_cast<std::size_t>(p.item)] != SIZE_MAX;
            }
            const bool whole = end - k == 1 && pieces[k].source_row == 0;
            if (!whole && last - first > kGroupBytes)
                throw std::runtime_error(std::string(name) + ": a group of pieces spans " + std::to_string(last - first) + " bytes");
            if (any && whole)
            {
                const TSGgmlFilePiece& p = pieces[k];
                const std::size_t length = static_cast<std::size_t>(p.length);
                for (std::size_t at = 0; at < length; at += kJobBytes)
                    jobs.push_back({ upload_of[static_cast<std::size_t>(p.item)], static_cast<std::size_t>(p.tensor_offset) + at,
                        std::min(kJobBytes, length - at), p.path, first + at });
                file_bytes += length;
            }
            else if (any)
            {
                Job job{ SIZE_MAX, 0, static_cast<std::size_t>(last - first), pieces[k].path, first, k, end };
                jobs.push_back(job);
                file_bytes += last - first;
            }
            k = end;
        }
        for (std::size_t u = 0; u < uploads.size(); u++)
        {
            const TSGgmlFileWeight& w = *uploads[u].weight;
            if (w.path == -2) continue;
            for (std::size_t at = 0; at < uploads[u].bytes; at += kJobBytes)
                jobs.push_back({ u, at, std::min(kJobBytes, uploads[u].bytes - at), w.path < 0 ? -1 : w.path,
                    (w.path < 0 ? 0 : static_cast<std::uint64_t>(w.offset)) + at });
            (w.path < 0 ? copy_bytes : file_bytes) += uploads[u].bytes;
        }
        // In file order; the weights written from host bytes first, one after another.
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b)
        {
            if (a.path != b.path) return a.path < b.path;
            if (a.path < 0 && a.upload != b.upload) return a.upload < b.upload;
            return a.file_offset < b.file_offset;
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
#if defined(TSG_GGML_USE_CUDA)
            // Only where the devices are CUDA's: any CUDA call would open a context beside a Vulkan device's.
            const bool cuda = g_backend_type == BACKEND_TYPE_CUDA;
#else
            constexpr bool cuda = false;
#endif
            const StagingSlice staged = cuda ? kAsyncSlice : kSyncSlice;
            UploadStaging pinned;
            {
                ScopedRank scoped(uploads.empty() ? 0 : uploads.front().weight->rank);
                pinned.allocate(readers, staged);
            }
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
                std::vector<unsigned char> staging, compact;
                unsigned char* const slice = pinned.slice(k);
                int turn = 0;
#if defined(TSG_GGML_USE_CUDA)
                // (Declared after what the copies read and before anything that may throw: they are over when it goes.)
                CudaSliceCopies copies(staged.parts);
#endif
                // `length` bytes that `fill` puts, a part at a time, into the reader's staging memory, to `offset` of upload
                // `u`'s weight; false once `fill` failed.
                auto stage = [&](std::size_t u, std::size_t offset, std::size_t length, auto&& fill)
                {
                    for (std::size_t at = 0; at < length; at += staged.part_bytes)
                    {
                        const std::size_t n = std::min(staged.part_bytes, length - at);
                        const int part = turn;
                        turn = (turn + 1) % staged.parts;
                        unsigned char* const bytes = slice + staged.part_bytes * static_cast<std::size_t>(part);
#if defined(TSG_GGML_USE_CUDA)
                        copies.wait(part);
#endif
                        if (!fill(bytes, at, n)) return false;
#if defined(TSG_GGML_USE_CUDA)
                        // (A weight to be packed there is by whoever writes its last bytes: `write` counts them.)
                        const Upload& up = uploads[u];
                        if (cuda && up.packing < 0 && copies.start(part, static_cast<char*>(up.tensor->data) + offset + at, bytes, n))
                            continue;
#endif
                        write(u, bytes, offset + at, n);
                    }
                    return true;
                };
                // `length` host bytes to `offset` of upload `u`'s weight, through the reader's staging memory where it has some.
                auto send = [&](std::size_t u, const unsigned char* from, std::size_t offset, std::size_t length)
                {
                    if (slice == nullptr) { write(u, from, offset, length); return; }
                    stage(u, offset, length, [&](unsigned char* bytes, std::size_t at, std::size_t n)
                    {
                        std::memcpy(bytes, from + at, n);
                        return true;
                    });
                };
                try
                {
                    std::size_t i = 0;
                    while (!failed.load(std::memory_order_relaxed) && runs.claim(k, i))
                    {
                        const Job& j = jobs[i];
                        if (j.path < 0)
                        {
                            send(j.upload, static_cast<const unsigned char*>(uploads[j.upload].weight->host) + j.tensor_offset,
                                j.tensor_offset, j.length);
                            continue;
                        }
                        FILE*& f = files[static_cast<std::size_t>(j.path)];
                        if (f == nullptr && (f = open_for_reading(paths[j.path])) == nullptr)
                        {
                            fail(std::string(name) + ": cannot open " + paths[j.path] + " (" + std::strerror(errno) + ")");
                            break;
                        }
                        // `length` bytes at `offset` of the job's range; false once the failure is recorded.
                        auto read = [&](unsigned char* into, std::size_t offset, std::size_t length)
                        {
                            const auto done = tsg_files::read_range_exact(into, length, j.file_offset + offset,
                                [&](std::uint64_t from, void* data, std::size_t bytes)
                                {
#if defined(_WIN32)
                                    return tsg_files::fread_at(f, from, data, bytes);
#else
                                    return tsg_files::pread_at(fileno(f), from, data, bytes);
#endif
                                },
                                [&](const tsg_files::exact_read_retry& retry)
                                {
                                    std::fprintf(stderr, "[%s] read retry %u/5 in %s at offset %llu: errno=%d (%s)\n", name,
                                        retry.number, paths[j.path], static_cast<unsigned long long>(retry.offset), retry.error,
                                        std::strerror(retry.error));
                                });
                            if (!done.ok)
                                fail(std::string(name) + ": " + paths[j.path] + ": " +
                                    tsg_files::exact_read_failure(done, length, j.file_offset + offset));
                            return done.ok;
                        };
                        if (j.piece_end > j.piece_begin)
                        {
                            if (staging.size() < j.length) staging.resize(j.length);
                            if (!read(staging.data(), 0, j.length)) break;
                            for (std::size_t m = j.piece_begin; m < j.piece_end; m++)
                            {
                                const TSGgmlFilePiece& p = pieces[m];
                                const std::size_t u = upload_of[static_cast<std::size_t>(p.item)];
                                if (u == SIZE_MAX) continue;
                                const unsigned char* from = staging.data() + (static_cast<std::uint64_t>(p.file_offset) - j.file_offset);
                                if (p.source_row == 0)
                                {
                                    send(u, from, static_cast<std::size_t>(p.tensor_offset), static_cast<std::size_t>(p.length));
                                    continue;
                                }
                                const std::size_t rows = static_cast<std::size_t>(p.length / p.row_bytes);
                                const std::size_t row = static_cast<std::size_t>(p.row_bytes), stride = static_cast<std::size_t>(p.source_row);
                                if (compact.size() < static_cast<std::size_t>(p.length)) compact.resize(static_cast<std::size_t>(p.length));
                                for (std::size_t r = 0; r < rows; r++) std::memcpy(compact.data() + r * row, from + r * stride, row);
                                send(u, compact.data(), static_cast<std::size_t>(p.tensor_offset), static_cast<std::size_t>(p.length));
                            }
                        }
                        else if (slice != nullptr)
                        {
                            if (!stage(j.upload, j.tensor_offset, j.length, read)) break;
                        }
                        else
                        {
                            if (staging.size() < j.length) staging.resize(j.length);
                            if (!read(staging.data(), 0, j.length)) break;
                            write(j.upload, staging.data(), j.tensor_offset, j.length);
                        }
#if defined(__linux__)
                        if (drop.drop)
                            posix_fadvise(fileno(f), static_cast<off_t>(j.file_offset), static_cast<off_t>(j.length), POSIX_FADV_DONTNEED);
#endif
                    }
#if defined(TSG_GGML_USE_CUDA)
                    copies.finish();
#endif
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
            char repacked[64] = "";
            if (!packings.empty()) std::snprintf(repacked, sizeof(repacked), ", %zu packed there as INT4 groups", packings.size());
            std::fprintf(stderr, "[%s] %zu weights bound in %.2fs (%d shared device buffers%s), %.1f GiB written to the devices "
                "from the model files in %.1fs (%.1f GiB/s, %d readers); their page cache %s (%.1f GiB uploaded + %.1f GiB "
                "host-mapped + 8 GiB headroom %s the %.1f GiB host allowance)\n", name, uploads.size(), bind_seconds,
                shared_buffers, repacked, gib, seconds, seconds > 0 ? gib / seconds : 0.0, jobs.empty() ? 0 : readers,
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

// Make `count` weights resident on their devices (see preload_weight_files); every weight is a file range (`path` >= 0) or
// its host bytes (-1).
TSG_EXPORT int TSGgml_PreloadWeightFiles(const TSGgmlFileWeight* items, int count, const char* const* paths, int path_count,
    int threads, std::int64_t mapped_bytes, const char* tag, std::int32_t* resident, int* uploaded, std::int64_t* uploaded_bytes,
    int* dropped_cache)
{
    for (int i = 0; i < count && items != nullptr; i++)
        if (items[i].path == -2)
        {
            set_last_error("weight file upload: a pieced weight needs TSGgml_PreloadWeightFilePieces");
            return 0;
        }
    return preload_weight_files(items, count, nullptr, 0, paths, path_count, threads, mapped_bytes, tag, resident, uploaded,
        uploaded_bytes, dropped_cache);
}

// As TSGgml_PreloadWeightFiles, where a weight whose `path` is -2 is assembled on its device from `pieces` (TSGgmlFilePiece):
// a tensor-parallel rank's slice of a weight the model files hold whole (its expert stack, its input columns), written
// straight from the files with no host copy of it.
TSG_EXPORT int TSGgml_PreloadWeightFilePieces(const TSGgmlFileWeight* items, int count, const TSGgmlFilePiece* pieces,
    int piece_count, const char* const* paths, int path_count, int threads, std::int64_t mapped_bytes, const char* tag,
    std::int32_t* resident, int* uploaded, std::int64_t* uploaded_bytes, int* dropped_cache)
{
    return preload_weight_files(items, count, pieces, piece_count, paths, path_count, threads, mapped_bytes, tag, resident,
        uploaded, uploaded_bytes, dropped_cache);
}

// Read `length` bytes at `offset` of `key`'s device copy on device slot `rank` into `dst`: one rank's copy in a multi-device
// process (TSGgml_DownloadDeviceCopyRanges reads a single device's), for validation (a copy assembled from file pieces held
// against one written from host bytes). 1 read; 0 when the rank holds no device copy of the key covering the range; -1 failure.
TSG_EXPORT int TSGgml_ReadRankDeviceCopy(int rank, const void* key, void* dst, std::int64_t offset, std::int64_t length)
{
    try
    {
        if (key == nullptr || dst == nullptr || offset < 0 || length <= 0) return 0;
        if (rank < 0 || rank >= std::max(1, g_device_count.load(std::memory_order_acquire))) return 0;
        ScopedRank scoped(rank);
        if (!ensure_backend() || g_backend == nullptr) return -1;
        host_read_barrier();
        ggml_backend_buffer_t buffer = nullptr;
        std::size_t buffer_offset = 0, bytes = 0;
        CachedBufferMode mode = CachedBufferMode::HostPtr;
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(const_cast<void*>(key));
            if (it == g_host_buffer_cache.end()) return 0;
            buffer = it->second.buffer;
            buffer_offset = it->second.offset;
            bytes = it->second.bytes;
            mode = it->second.mode;
        }
        if (mode != CachedBufferMode::DeviceCopy || buffer == nullptr
            || static_cast<std::uint64_t>(offset) + static_cast<std::uint64_t>(length) > bytes)
            return 0;
        char* base = static_cast<char*>(ggml_backend_buffer_get_base(buffer));
        if (base == nullptr) return -1;
        ggml_init_params params{ ggml_tensor_overhead() * 2, nullptr, /*no_alloc=*/true };
        ContextHandle ctx(ggml_init(params));
        if (ctx.value == nullptr) return -1;
        ggml_tensor* tensor = ggml_new_tensor_1d(ctx.value, GGML_TYPE_I8, static_cast<std::int64_t>(bytes));
        if (tensor == nullptr || ggml_backend_tensor_alloc(buffer, tensor, base + buffer_offset) != GGML_STATUS_SUCCESS) return -1;
        ggml_backend_tensor_get(tensor, dst, static_cast<std::size_t>(offset), static_cast<std::size_t>(length));
        return 1;
    }
    catch (...) { return -1; }
}
