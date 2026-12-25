// ============================================================================
// ggml_ops_host_table.cpp - rows of a table that stays in its file.
//
// A hashed embedding table larger than memory (DeepSeek V4.1's Engram tables,
// 103 GiB of 256-wide rows) is read a few thousand scattered rows a prompt step.
// Read through the mapping, every row not in the page cache is a page fault its
// thread sleeps on, and the runtime's thread pool runs one thread a CPU. Here a
// step's distinct rows are read once each, in file order, with 32 preads in
// flight (a file whose descriptor is not known is read through its mapping by the
// same threads), then dequantized to F32.
// ============================================================================

#include "ggml_ops_internal.h"
#include "dsv41_engram_io.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace
{
    // out[i] = row ids[i] of the table at `table` (rows of `row_bytes` bytes, `type`, `dim` values). What went wrong, or "".
    std::string read_rows(const void* table, long long row_bytes, int type, int dim, const int* ids, int count, float* out)
    {
        using namespace tsg;
        const auto t = static_cast<ggml_type>(type);
        if (table == nullptr || ids == nullptr || out == nullptr || count < 0 || dim <= 0 || type < 0 || type >= GGML_TYPE_COUNT
            || dim % ggml_blck_size(t) != 0 || row_bytes != static_cast<long long>(ggml_row_size(t, dim)))
            return "invalid table or row layout.";
        const ggml_to_float_t to_float = ggml_get_type_traits(t)->to_float;
        if (to_float == nullptr && t != GGML_TYPE_F32) return "the table's type has no F32 conversion.";
        std::vector<int> order(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i)
        {
            if (ids[i] < 0) return "a negative row.";
            order[static_cast<std::size_t>(i)] = i;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] != ids[b] ? ids[a] < ids[b] : a < b; });
        std::vector<int> first;   // where each distinct row's entries start in `order`
        for (int i = 0; i < count; ++i)
            if (i == 0 || ids[order[static_cast<std::size_t>(i)]] != ids[order[static_cast<std::size_t>(i - 1)]]) first.push_back(i);
        first.push_back(count);

        const auto* base = static_cast<const std::uint8_t*>(table);
        // The mapping's file: found through /proc on Linux; on Apple the one the model registered for its explicit expert reads.
        // 32 readers of cold 110-byte rows on an M5 Pro: 257K rows/s with pread, 64K faulting an MADV_RANDOM mapping.
        auto [fd, at] = moe_mapped_source(table);
        if (fd < 0 && count > 0)
            std::tie(fd, at) = host_expert_io_source(table, (static_cast<std::size_t>(ids[order.back()]) + 1) * static_cast<std::size_t>(row_bytes));
        const std::size_t rows = first.size() - 1;
#if defined(__APPLE__)
        if (fd < 0 && rows < 1024)
        {
            // A decode step's few dozen rows: their pages are asked for together, then read through the mapping on this thread.
            // 128 rows of a cold table took 0.60 ms so and 0.96 ms as page faults on every core (M5 Pro), and rows the page
            // cache holds wake no other thread.
            const std::uintptr_t page = static_cast<std::uintptr_t>(getpagesize());
            std::uintptr_t asked = 0;
            for (std::size_t r = 0; r < rows; ++r)
            {
                const auto row = reinterpret_cast<std::uintptr_t>(base) + static_cast<std::uintptr_t>(ids[order[static_cast<std::size_t>(first[r])]]) * static_cast<std::uintptr_t>(row_bytes);
                for (std::uintptr_t p = row & ~(page - 1); p < row + static_cast<std::uintptr_t>(row_bytes); p += page)
                    if (p > asked) madvise(reinterpret_cast<void*>(asked = p), page, MADV_WILLNEED);
            }
            for (std::size_t r = 0; r < rows; ++r)
            {
                const int begin = first[r], stop = first[r + 1];
                const std::uint8_t* row = base + static_cast<std::size_t>(ids[order[static_cast<std::size_t>(begin)]]) * static_cast<std::size_t>(row_bytes);
                float* to = out + static_cast<std::size_t>(order[static_cast<std::size_t>(begin)]) * dim;
                if (t == GGML_TYPE_F32) std::memcpy(to, row, static_cast<std::size_t>(row_bytes));
                else to_float(row, to, dim);
                for (int i = begin + 1; i < stop; ++i)
                    std::memcpy(out + static_cast<std::size_t>(order[static_cast<std::size_t>(i)]) * dim, to, static_cast<std::size_t>(dim) * sizeof(float));
            }
            return {};
        }
#endif
        const std::size_t per_task = rows >= 1024 ? 16 : 1;   // a decode step's few dozen rows: one read a thread
        // Two pools: a step reads two tables side by side, and a pool serializes its callers.
        static tsg_dsv41::engram_io_pool s_pools[2] = { tsg_dsv41::engram_io_pool(32), tsg_dsv41::engram_io_pool(32) };
        static std::atomic<unsigned> s_turn{ 0 };
        s_pools[s_turn.fetch_add(1, std::memory_order_relaxed) % 2].run((rows + per_task - 1) / per_task, [&, fd = fd, at = at](std::size_t task) {
            static thread_local std::vector<std::uint8_t> s_row;
            s_row.resize(static_cast<std::size_t>(row_bytes));
            for (std::size_t r = task * per_task, end = std::min(rows, r + per_task); r < end; ++r)
            {
                const int begin = first[r], stop = first[r + 1];
                const std::size_t offset = static_cast<std::size_t>(ids[order[static_cast<std::size_t>(begin)]]) * static_cast<std::size_t>(row_bytes);
                const std::uint8_t* row = base + offset;
#if !defined(_WIN32)
                if (fd >= 0 && pread(fd, s_row.data(), s_row.size(), static_cast<off_t>(at + offset)) == static_cast<ssize_t>(s_row.size()))
                    row = s_row.data();
#endif
                float* to = out + static_cast<std::size_t>(order[static_cast<std::size_t>(begin)]) * dim;
                if (t == GGML_TYPE_F32) std::memcpy(to, row, static_cast<std::size_t>(row_bytes));
                else to_float(row, to, dim);
                for (int i = begin + 1; i < stop; ++i)
                    std::memcpy(out + static_cast<std::size_t>(order[static_cast<std::size_t>(i)]) * dim, to, static_cast<std::size_t>(dim) * sizeof(float));
            }
        });
        return {};
    }

    // Rows being read in the background (TSGgml_HostTableRowsBegin).
    struct RowsRead
    {
        std::vector<int> ids;
        std::vector<float> rows;
        std::future<std::string> done;
        std::string error;
    };

    RowsRead* landed(void* read)
    {
        auto* r = static_cast<RowsRead*>(read);
        if (r->done.valid()) r->error = r->done.get();
        return r;
    }
}

namespace tsg
{
    const std::vector<float>* host_table_rows_wait(void* read)
    {
        const RowsRead* r = landed(read);
        if (r->error.empty()) return &r->rows;
        set_last_error("Host table rows: " + r->error);
        return nullptr;
    }
}

TSG_EXPORT int TSGgml_HostTableRows(const void* table, long long row_bytes, int type, int dim, const int* ids, int count, float* out)
{
    using namespace tsg;
    try
    {
        const std::string error = read_rows(table, row_bytes, type, dim, ids, count, out);
        if (error.empty()) { clear_last_error(); return 1; }
        set_last_error("Host table rows: " + error);
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string("Host table rows: ") + e.what());
    }
    return 0;
}

// Start reading the rows on a thread of their own: a handle for TSGgml_GraphLateInputs and TSGgml_HostTableRowsTake, which
// TSGgml_HostTableRowsFree ends (waiting for the read); null on failure. The table stays mapped until then.
TSG_EXPORT void* TSGgml_HostTableRowsBegin(const void* table, long long row_bytes, int type, int dim, const int* ids, int count)
{
    using namespace tsg;
    try
    {
        if (ids == nullptr || count < 0 || dim <= 0) throw std::runtime_error("invalid table or row layout.");
        auto read = std::make_unique<RowsRead>();
        read->ids.assign(ids, ids + count);
        read->rows.resize(static_cast<std::size_t>(count) * dim);
        read->done = std::async(std::launch::async, [=, r = read.get()]() -> std::string {
            try { return read_rows(table, row_bytes, type, dim, r->ids.data(), count, r->rows.data()); }
            catch (const std::exception& e) { return e.what(); }
        });
        clear_last_error();
        return read.release();
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string("Host table rows: ") + e.what());
        return nullptr;
    }
}

// Wait for a read and copy its rows out (`count` floats). 1 on success.
TSG_EXPORT int TSGgml_HostTableRowsTake(void* read, float* out, long long count)
{
    using namespace tsg;
    if (read == nullptr || out == nullptr) { set_last_error("Host table rows: no read."); return 0; }
    const std::vector<float>* rows = host_table_rows_wait(read);
    if (rows == nullptr) return 0;
    if (count != static_cast<long long>(rows->size())) { set_last_error("Host table rows: the destination is not the rows' size."); return 0; }
    std::memcpy(out, rows->data(), rows->size() * sizeof(float));
    clear_last_error();
    return 1;
}

TSG_EXPORT void TSGgml_HostTableRowsFree(void* read)
{
    delete static_cast<RowsRead*>(read);   // an std::async future waits for its thread
}
