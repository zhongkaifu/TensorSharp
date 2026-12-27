// ============================================================================
// ggml_ops_host_table.cpp - rows of a table that stays in its file.
//
// A hashed embedding table larger than memory (DeepSeek V4.1's Engram tables,
// 103 GiB of 256-wide rows) is read a few thousand scattered rows a prompt step.
// Read through the mapping, every row not in the page cache is a page fault its
// thread sleeps on, and the runtime's thread pool runs one thread a CPU. Here a
// step's distinct rows are read once each, in file order, with 32 preads in
// flight (a file whose descriptor is not known is read through its mapping by the
// same threads), then dequantized to F32. On macOS a registered file
// (TSGgml_HostExpertIoRegister) is read past the page cache, and the rows last read
// are kept here.
// ============================================================================

#include "ggml_ops_internal.h"
#include "dsv41_engram_io.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace
{
#if defined(__APPLE__)
    // A thread's buffer for whole blocks of a file, on a page of its own as uncached reads want it.
    struct Blocks
    {
        std::uint8_t* data = nullptr;
        std::size_t bytes = 0;
        ~Blocks() { std::free(data); }
        std::uint8_t* of(std::size_t need)
        {
            if (need <= bytes) return data;
            std::free(data);
            void* p = nullptr;
            bytes = posix_memalign(&p, static_cast<std::size_t>(getpagesize()), need) == 0 ? need : 0;
            return data = bytes != 0 ? static_cast<std::uint8_t*>(p) : nullptr;
        }
    };

    // [offset, offset + n) of a file read uncached, by the whole blocks it lies in: they go straight to the buffer, a row at its
    // own offset through a page of the cache's. 1,056 cold rows took 4.4 ms so and 6.0 at their own offsets, 6,304 rows 26 and
    // 29 (32 readers, M5 Pro).
    bool read_blocks(int fd, std::uint64_t offset, std::size_t n, std::uint8_t* to)
    {
        constexpr std::uint64_t kBlock = 4096;
        static thread_local Blocks s_blocks;
        const std::uint64_t from = offset & ~(kBlock - 1), end = (offset + n + kBlock - 1) & ~(kBlock - 1), lead = offset - from;
        std::uint8_t* blocks = s_blocks.of(static_cast<std::size_t>(end - from));
        if (blocks == nullptr) return false;
        const ssize_t got = pread(fd, blocks, static_cast<std::size_t>(end - from), static_cast<off_t>(from));
        if (got < static_cast<ssize_t>(lead + n)) return false;   // (more: the file may end inside the last block)
        std::memcpy(to, blocks + lead, n);
        return true;
    }

    // The rows last read from tables whose file is read uncached: the page cache holds none of them, and would hold a page of
    // 16 KB for a row of 72 bytes. A row has one place, by its number: the rows of an n-gram table are numbered by hashes.
    class RecentRows
    {
    public:
        // Copies the kept ones of `rows` to their places in `packed`, and lists the others' places.
        void take(const std::uint8_t* table, std::size_t row_bytes, const std::vector<int>& rows, std::uint8_t* packed, std::vector<int>& missing)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            const auto at = m_tables.find(table);
            const Table* kept = at != m_tables.end() && at->second.row_bytes == row_bytes ? &at->second : nullptr;
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                const std::size_t place = kept != nullptr ? static_cast<std::size_t>(rows[i]) & kept->mask : 0;
                if (kept != nullptr && kept->row[place] == rows[i]) std::memcpy(packed + i * row_bytes, kept->bytes.get() + place * row_bytes, row_bytes);
                else missing.push_back(static_cast<int>(i));
            }
            m_taken += static_cast<long long>(rows.size() - missing.size());
            m_read += static_cast<long long>(missing.size());
        }

        void keep(const std::uint8_t* table, std::size_t row_bytes, const std::vector<int>& rows, const std::uint8_t* packed, const std::vector<int>& which)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            Table& kept = m_tables[table];
            if (kept.row_bytes != row_bytes)
            {
                // (19 MB for Qwen4-35B-A3B's rows, some 16K tokens of text; its pages come as rows are kept.) A table that finds
                // no memory for its places holds nothing (row_bytes 0), and the step fails as any other that finds none.
                std::size_t places = 1;
                while (places * 2 * row_bytes <= kTableBytes) places *= 2;
                kept = Table{};
                kept.row.assign(places, -1);
                kept.bytes.reset(new std::uint8_t[places * row_bytes]);
                kept.mask = places - 1;
                kept.row_bytes = row_bytes;
            }
            for (const int i : which)
            {
                const std::size_t place = static_cast<std::size_t>(rows[static_cast<std::size_t>(i)]) & kept.mask;
                kept.row[place] = rows[static_cast<std::size_t>(i)];
                std::memcpy(kept.bytes.get() + place * row_bytes, packed + static_cast<std::size_t>(i) * row_bytes, row_bytes);
            }
        }

        // The mapping [base, base + bytes) goes, and with it what its tables' addresses mean.
        void forget(const std::uint8_t* base, std::size_t bytes)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            for (auto at = m_tables.begin(); at != m_tables.end();)
                at = at->first >= base && at->first < base + bytes ? m_tables.erase(at) : std::next(at);
        }

        int held(const std::uint8_t* table, std::size_t row_bytes, const int* rows, int count)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            const auto at = m_tables.find(table);
            if (at == m_tables.end() || at->second.row_bytes != row_bytes) return 0;
            const Table& kept = at->second;
            return static_cast<int>(std::count_if(rows, rows + count, [&](int row) { return kept.row[static_cast<std::size_t>(row) & kept.mask] == row; }));
        }

        void counts(long long* taken, long long* read)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            *taken = m_taken;
            *read = m_read;
        }

    private:
        static constexpr std::size_t kTableBytes = std::size_t{ 32 } << 20;
        struct Table
        {
            std::size_t row_bytes = 0, mask = 0;
            std::vector<int> row;                   // each place's (-1: none)
            std::unique_ptr<std::uint8_t[]> bytes;
        };
        std::mutex m_mutex;
        std::unordered_map<const std::uint8_t*, Table> m_tables;
        long long m_taken = 0, m_read = 0;
    };
    RecentRows& recent_rows()
    {
        static RecentRows* rows = new RecentRows();   // (reads may end after the statics)
        return *rows;
    }
#endif

    // Threads for the reads of tables in their files. Two pools: a step reads two tables side by side, and a pool serializes
    // its callers.
    tsg_dsv41::engram_io_pool& reader_pool()
    {
        static tsg_dsv41::engram_io_pool s_pools[2] = { tsg_dsv41::engram_io_pool(32), tsg_dsv41::engram_io_pool(32) };
        static std::atomic<unsigned> s_turn{ 0 };
        return s_pools[s_turn.fetch_add(1, std::memory_order_relaxed) % 2];
    }

    // Reads a task: a decode step's few dozen rows go one a task, a prompt's in eight tasks a thread or more, so that none is
    // left with the last ones, and at most 16 a task.
    std::size_t reads_per_task(std::size_t rows) { return std::clamp<std::size_t>(rows / 256, 1, 16); }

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
            std::tie(fd, at) = host_expert_io_source(table, (static_cast<std::size_t>(ids[order.back()]) + 1) * static_cast<std::size_t>(row_bytes),
                                                    /*table =*/ true);
        const std::size_t rows = first.size() - 1;
        auto id_of = [&](std::size_t r) { return ids[order[static_cast<std::size_t>(first[r])]]; };
        // Distinct row r's entries, from its bytes.
        auto give = [&](std::size_t r, const std::uint8_t* row)
        {
            const int begin = first[r], stop = first[r + 1];
            float* to = out + static_cast<std::size_t>(order[static_cast<std::size_t>(begin)]) * dim;
            if (t == GGML_TYPE_F32) std::memcpy(to, row, static_cast<std::size_t>(row_bytes));
            else to_float(row, to, dim);
            for (int i = begin + 1; i < stop; ++i)
                std::memcpy(out + static_cast<std::size_t>(order[static_cast<std::size_t>(i)]) * dim, to, static_cast<std::size_t>(dim) * sizeof(float));
        };
#if defined(__APPLE__)
        const std::size_t bytes = static_cast<std::size_t>(row_bytes);
        if (fd >= 0)
        {
            std::vector<int> wanted(rows), missing;
            for (std::size_t r = 0; r < rows; ++r) wanted[r] = id_of(r);
            const std::unique_ptr<std::uint8_t[]> packed(new std::uint8_t[rows * bytes]);
            recent_rows().take(base, bytes, wanted, packed.get(), missing);
            if (!missing.empty())
            {
                const std::size_t per_task = reads_per_task(missing.size());
                reader_pool().run((missing.size() + per_task - 1) / per_task, [&, fd = fd, at = at](std::size_t task) {
                    for (std::size_t m = task * per_task, end = std::min(missing.size(), m + per_task); m < end; ++m)
                    {
                        const auto r = static_cast<std::size_t>(missing[m]);
                        const std::size_t offset = static_cast<std::size_t>(wanted[r]) * bytes;
                        if (!read_blocks(fd, at + offset, bytes, packed.get() + r * bytes)) std::memcpy(packed.get() + r * bytes, base + offset, bytes);
                    }
                });
                recent_rows().keep(base, bytes, wanted, packed.get(), missing);
                host_expert_io_count_read(missing.size() * bytes);
            }
            constexpr std::size_t kRowsPerTask = 256;
            if (rows <= 2 * kRowsPerTask)
                for (std::size_t r = 0; r < rows; ++r) give(r, packed.get() + r * bytes);
            else
                reader_pool().run((rows + kRowsPerTask - 1) / kRowsPerTask, [&](std::size_t task) {
                    for (std::size_t r = task * kRowsPerTask, end = std::min(rows, r + kRowsPerTask); r < end; ++r) give(r, packed.get() + r * bytes);
                });
            return {};
        }
        if (rows < 1024)
        {
            // A decode step's few dozen rows: their pages are asked for together, then read through the mapping on this thread.
            // 128 rows of a cold table took 0.60 ms so and 0.96 ms as page faults on every core (M5 Pro), and rows the page
            // cache holds wake no other thread.
            const std::uintptr_t page = static_cast<std::uintptr_t>(getpagesize());
            std::uintptr_t asked = 0;
            for (std::size_t r = 0; r < rows; ++r)
            {
                const auto row = reinterpret_cast<std::uintptr_t>(base) + static_cast<std::uintptr_t>(id_of(r)) * bytes;
                for (std::uintptr_t p = row & ~(page - 1); p < row + bytes; p += page)
                    if (p > asked) madvise(reinterpret_cast<void*>(asked = p), page, MADV_WILLNEED);
            }
            for (std::size_t r = 0; r < rows; ++r) give(r, base + static_cast<std::size_t>(id_of(r)) * bytes);
            return {};
        }
#endif
        const std::size_t per_task = reads_per_task(rows);
        reader_pool().run((rows + per_task - 1) / per_task, [&, fd = fd, at = at](std::size_t task) {
            static thread_local std::vector<std::uint8_t> s_row;
            s_row.resize(static_cast<std::size_t>(row_bytes));
            for (std::size_t r = task * per_task, end = std::min(rows, r + per_task); r < end; ++r)
            {
                const std::size_t offset = static_cast<std::size_t>(id_of(r)) * static_cast<std::size_t>(row_bytes);
                const std::uint8_t* row = base + offset;
#if !defined(_WIN32)
                if (fd >= 0 && pread(fd, s_row.data(), s_row.size(), static_cast<off_t>(at + offset)) == static_cast<ssize_t>(s_row.size()))
                    row = s_row.data();
#endif
                give(r, row);
            }
        });
        return {};
    }

    // Rows being read in the background (TSGgml_HostTableRowsBegin).
    struct RowsRead
    {
        std::vector<int> ids;
        std::unique_ptr<float[]> rows;   // made by the reading thread: the pages of a prompt chunk's 33 MB are first written there
        std::size_t count = 0;
        std::string error;               // what the reading thread left before `done`
        std::shared_future<void> done;

        // A read behind this one may hold the future too, so letting go of it would not wait for the thread.
        ~RowsRead() { if (done.valid()) done.wait(); }
    };

    const RowsRead& landed(const void* read)
    {
        const auto& r = *static_cast<const RowsRead*>(read);
        r.done.wait();
        return r;
    }
}

namespace tsg
{
    void host_table_forget(const void* base, std::size_t bytes)
    {
#if defined(__APPLE__)
        recent_rows().forget(static_cast<const std::uint8_t*>(base), bytes);
#else
        (void)base; (void)bytes;
#endif
    }

    HostTableRowsRead host_table_rows_wait(const void* read)
    {
        const RowsRead& r = landed(read);
        if (r.error.empty()) return { r.rows.get(), r.count };
        set_last_error("Host table rows: " + r.error);
        return {};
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
// TSGgml_HostTableRowsFree ends (waiting for the read); null on failure. The table stays mapped until then. `after` (another
// handle, or null): that read goes first, so that the two do not share the disk.
TSG_EXPORT void* TSGgml_HostTableRowsBegin(const void* table, long long row_bytes, int type, int dim, const int* ids, int count, const void* after)
{
    using namespace tsg;
    try
    {
        if (ids == nullptr || count < 0 || dim <= 0) throw std::runtime_error("invalid table or row layout.");
        auto read = std::make_unique<RowsRead>();
        read->ids.assign(ids, ids + count);
        read->count = static_cast<std::size_t>(count) * dim;
        const std::shared_future<void> first = after != nullptr ? static_cast<const RowsRead*>(after)->done : std::shared_future<void>();
        read->done = std::async(std::launch::async, [=, r = read.get()] {
            try
            {
                if (first.valid()) first.wait();
                r->rows.reset(new float[r->count]);
                r->error = read_rows(table, row_bytes, type, dim, r->ids.data(), count, r->rows.get());
            }
            catch (const std::exception& e) { r->error = e.what(); }
        }).share();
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
    const HostTableRowsRead rows = host_table_rows_wait(read);
    if (rows.data == nullptr) return 0;
    if (count != static_cast<long long>(rows.count)) { set_last_error("Host table rows: the destination is not the rows' size."); return 0; }
    std::memcpy(out, rows.data, rows.count * sizeof(float));
    clear_last_error();
    return 1;
}

TSG_EXPORT void TSGgml_HostTableRowsFree(void* read)
{
    delete static_cast<RowsRead*>(read);
}

// How many of the table's rows `ids` are in memory from an earlier read (0 where none are kept: macOS alone keeps them).
TSG_EXPORT int TSGgml_HostTableRowsHeld(const void* table, long long row_bytes, const int* ids, int count)
{
    if (table == nullptr || row_bytes <= 0 || ids == nullptr || count <= 0) return 0;
#if defined(__APPLE__)
    return recent_rows().held(static_cast<const std::uint8_t*>(table), static_cast<std::size_t>(row_bytes), ids, count);
#else
    return 0;
#endif
}

// Tests: the rows of registered tables that were kept from an earlier read, and those read from their file (macOS).
TSG_EXPORT void TSGgml_HostTableRowCounters(long long* counters2)
{
    counters2[0] = counters2[1] = 0;
#if defined(__APPLE__)
    recent_rows().counts(&counters2[0], &counters2[1]);
#endif
}
