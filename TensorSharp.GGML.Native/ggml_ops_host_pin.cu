// Page-locking (pinning) of host weight ranges for MoE CPU offload.
//
// `--n-cpu-moe N` keeps a layer's experts in system RAM and, for a
// prefill-sized batch, streams them to the accelerator for one graph
// (moe_offload_stream_batch_threshold). That stream is a pure PCIe transfer of
// hundreds of MB per layer per ubatch, so its bandwidth IS the offloaded
// prefill throughput.
//
// The experts live in the GGUF mmap, which is PAGEABLE memory. A cudaMemcpy
// from pageable memory cannot DMA: the driver copies through its own small
// pinned staging buffer, and the measured cost is brutal. On the benchmark host
// (RTX PRO 6000 Blackwell, PCIe 5.0 x16, 1 GiB transfers):
//
//   mmap, pageable          9.3 GB/s
//   mmap, cudaHostRegister  55.6 GB/s     (6.0x)
//   cudaHostAlloc           55.6 GB/s     (the ceiling for this link)
//
// Registering the pages the experts already occupy therefore buys the full link
// speed with NO extra host memory (unlike staging through a pinned mirror,
// which would need a second copy of every offloaded expert) and costs ~65 ms
// per GiB, once, on the first ubatch that streams the layer.
//
// llama.cpp does not do this — `ggml_backend_cuda_register_host_buffer` exists
// in ggml but nothing in llama.cpp calls it, so its `-ncmoe` prefill pays the
// pageable rate. This is where TensorSharp's offloaded prefill overtakes it.
//
// Safety rails, because pinned pages are unswappable and unevictable:
//   * a budget (default 60% of the cgroup/host memory limit) that the
//     registered total may not exceed;
//   * interval bookkeeping, since cudaHostRegister REJECTS a range that
//     overlaps an existing registration and adjacent expert tensors in one
//     mmap share a page after alignment;
//   * every failure is non-fatal — the caller just gets the pageable copy.
//
// TS_HOST_MOE_PIN=0 disables it, TS_HOST_MOE_PIN_MAX_MB overrides the budget.
//
// Some drivers refuse to register a mapping the process cannot write (NVIDIA
// 595.112.07 on Linux 6.8: cudaErrorNotSupported for every read-only file
// mapping, even with cudaHostRegisterReadOnly). There the GGUF mapping is
// remapped in place as a writable private mapping of the same file
// (tsg::host_mapping_make_registrable), which registers read-only - and the
// kernel copies every page it locks into anonymous memory (a long-term pin of
// a private mapping's page-cache page unshares it). The copies are the locked
// bytes the budget counts, and they go with their locks
// (tsg::host_mapping_drop_copies): unregistered alone they would stay until the
// mapping goes.

#include "ggml_ops_internal.h"
#include "tsg_host_mapping.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace
{
    constexpr std::size_t kPageSize = 4096;

    std::mutex g_pin_mutex;
    // base -> end of every range known to be locked, kept disjoint and sorted
    // so a new request can be split into the gaps between them. g_owned is the
    // subset THIS module registered and may therefore unregister.
    std::map<std::uintptr_t, std::uintptr_t> g_pinned;
    std::map<std::uintptr_t, std::uintptr_t> g_owned;
    std::size_t g_pinned_bytes = 0;
    bool g_pin_disabled = false;
    std::atomic<long long> g_pin_budget_override{ -1 };   // tests (host_pin_budget_for_tests): bytes, or -1 the default

    bool pin_enabled()
    {
        static const bool s_on = []() {
            const char* e = std::getenv("TS_HOST_MOE_PIN");
            return !(e != nullptr && e[0] == '0');
        }();
        return s_on;
    }

    // Bytes this process may hold pinned. Defaults to 60% of the memory the
    // process is actually allowed (cgroup limit when there is one, MemTotal
    // otherwise): pinning is unswappable, so overshooting it does not slow the
    // machine down, it OOM-kills it.
    std::size_t pin_budget_bytes()
    {
        const long long forced = g_pin_budget_override.load(std::memory_order_relaxed);
        if (forced >= 0)
            return static_cast<std::size_t>(forced);
        static const std::size_t s_budget = []() -> std::size_t {
            if (const char* e = std::getenv("TS_HOST_MOE_PIN_MAX_MB"))
            {
                const long long mb = std::atoll(e);
                if (mb >= 0)
                    return static_cast<std::size_t>(mb) * 1024ull * 1024ull;
            }

            std::size_t limit = 0;
#ifdef __linux__
            if (FILE* f = std::fopen("/sys/fs/cgroup/memory.max", "r"))   // cgroup v2
            {
                char v[64] = { 0 };
                if (std::fscanf(f, "%63s", v) == 1 && std::strcmp(v, "max") != 0)
                    limit = static_cast<std::size_t>(std::atoll(v));
                std::fclose(f);
            }
            if (limit == 0)
            {
                if (FILE* f = std::fopen("/sys/fs/cgroup/memory/memory.limit_in_bytes", "r"))
                {
                    long long v = 0;
                    if (std::fscanf(f, "%lld", &v) == 1 && v > 0 && v < (1ll << 62))
                        limit = static_cast<std::size_t>(v);
                    std::fclose(f);
                }
            }
            if (limit == 0)
            {
                if (FILE* f = std::fopen("/proc/meminfo", "r"))
                {
                    long long kb = 0;
                    if (std::fscanf(f, "MemTotal: %lld kB", &kb) == 1 && kb > 0)
                        limit = static_cast<std::size_t>(kb) * 1024ull;
                    std::fclose(f);
                }
            }
#endif
            if (limit == 0)
                return 0;   // unknown: refuse to guess, stay pageable
            return limit / 10 * 6;
        }();
        return s_budget;
    }

    // Free memory right now, as the kernel sees it (0 = unknown). Locking pages
    // takes them out of reclaim, so a range worth pinning on a 1.5 TB host can
    // be the difference between "slower prefill" and "OOM killer" on a laptop
    // that is already tight. The budget above bounds the TOTAL; this bounds any
    // single registration against what is actually free at the time.
    std::size_t available_bytes()
    {
#ifdef __linux__
        if (FILE* f = std::fopen("/proc/meminfo", "r"))
        {
            char line[256];
            while (std::fgets(line, sizeof(line), f) != nullptr)
            {
                long long kb = 0;
                if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1 && kb > 0)
                {
                    std::fclose(f);
                    return static_cast<std::size_t>(kb) * 1024ull;
                }
            }
            std::fclose(f);
        }
#endif
        return 0;
    }

#ifdef __linux__
    // One mapping of /proc/self/maps.
    struct Mapping
    {
        std::uintptr_t start = 0, end = 0;
        unsigned long long offset = 0, inode = 0;
        bool writable = false, shared = false;
        std::string path;
    };

    // The mappings overlapping [base, end), in address order.
    std::vector<Mapping> mappings_over(std::uintptr_t base, std::uintptr_t end)
    {
        std::vector<Mapping> found;
        FILE* f = std::fopen("/proc/self/maps", "re");
        if (f == nullptr)
            return found;
        char* line = nullptr;
        std::size_t cap = 0;
        while (getline(&line, &cap, f) > 0)
        {
            unsigned long s = 0, e = 0;
            unsigned long long offset = 0, inode = 0;
            unsigned major = 0, minor = 0;
            char perms[8] = { 0 };
            int consumed = 0;
            if (std::sscanf(line, "%lx-%lx %7s %llx %x:%x %llu %n", &s, &e, perms, &offset, &major, &minor, &inode, &consumed) < 7)
                continue;
            if (e <= base)
                continue;
            if (s >= end)
                break;
            Mapping m;
            m.start = s;
            m.end = e;
            m.offset = offset;
            m.inode = inode;
            m.writable = perms[1] == 'w';
            m.shared = perms[3] == 's';
            m.path = line + consumed;
            while (!m.path.empty() && (m.path.back() == '\n' || m.path.back() == ' '))
                m.path.pop_back();
            found.push_back(std::move(m));
        }
        std::free(line);
        std::fclose(f);
        return found;
    }

    // The VmFlags of the mapping that starts at `start` (/proc/self/smaps), with a space before and after each; empty when
    // not found.
    std::string vm_flags_of(std::uintptr_t start)
    {
        std::string flags;
        FILE* f = std::fopen("/proc/self/smaps", "re");
        if (f == nullptr)
            return flags;
        char* line = nullptr;
        std::size_t cap = 0;
        bool in = false;
        while (getline(&line, &cap, f) > 0)
        {
            unsigned long s = 0, e = 0;
            if (std::sscanf(line, "%lx-%lx ", &s, &e) == 2)
            {
                in = s == start;
                continue;
            }
            if (in && std::strncmp(line, "VmFlags:", 8) == 0)
            {
                flags = std::string(line + 8);
                for (char& c : flags)
                    if (c == '\n') c = ' ';
                flags += ' ';
                break;
            }
        }
        std::free(line);
        std::fclose(f);
        return flags;
    }

    bool has_flag(const std::string& flags, const char* flag)
    {
        return flags.find(std::string(" ") + flag + " ") != std::string::npos;
    }

    // vm.overcommit_memory = 2 (strict, or not readable): MAP_NORESERVE is ignored there, so a remap would charge the whole
    // mapping, and a MAP_FIXED that fails to may already have unmapped what it replaces.
    bool overcommit_strict()
    {
        static const bool s_strict = []() {
            FILE* f = std::fopen("/proc/sys/vm/overcommit_memory", "re");
            if (f == nullptr)
                return true;
            int mode = 2;
            if (std::fscanf(f, "%d", &mode) != 1)
                mode = 2;
            std::fclose(f);
            return mode == 2;
        }();
        return s_strict;
    }

    std::mutex g_remap_mutex;

    // The mappings remapped (remap_writable), each [start, end) with its file's inode, under g_remap_mutex: only their
    // pages are copies host_mapping_drop_copies may drop.
    struct Remapped
    {
        std::uintptr_t start, end;
        unsigned long long inode;
    };
    std::vector<Remapped> g_remapped;

    // A read-only file mapping remapped in place as a writable private mapping of the same file (see
    // tsg::host_mapping_make_registrable); false, with nothing changed, where it is not that file's or cannot be.
    bool remap_writable(const Mapping& m)
    {
        if (m.inode == 0 || m.path.empty() || m.path[0] != '/')
            return false;
        static const std::string deleted = " (deleted)";
        if (m.path.size() > deleted.size() && m.path.compare(m.path.size() - deleted.size(), deleted.size(), deleted) == 0)
            return false;
        // Locked, I/O or special mappings keep what they are; the advice a mapping carries is given to its replacement.
        const std::string flags = vm_flags_of(m.start);
        if (flags.empty() || has_flag(flags, "lo") || has_flag(flags, "io") || has_flag(flags, "pf") || has_flag(flags, "um")
            || has_flag(flags, "uw"))
            return false;
        const std::size_t len = static_cast<std::size_t>(m.end - m.start);
        const int fd = open(m.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            return false;
        // The same file: its inode (an overlay's device number differs between the mapping and the path), its size, and the
        // bytes of the mapping's first and last pages.
        struct stat st {};
        bool same = fstat(fd, &st) == 0 && static_cast<unsigned long long>(st.st_ino) == m.inode
            && static_cast<unsigned long long>(st.st_size) > m.offset;
        const long page = sysconf(_SC_PAGESIZE);
        std::vector<char> bytes(static_cast<std::size_t>(page));
        for (int k = 0; same && k < 2; k++)
        {
            const std::size_t at = k == 0 ? 0 : len - static_cast<std::size_t>(page);
            const unsigned long long file_at = m.offset + at;
            if (file_at >= static_cast<unsigned long long>(st.st_size))
                continue;
            const std::size_t n = static_cast<std::size_t>(std::min<unsigned long long>(page, st.st_size - file_at));
            same = pread(fd, bytes.data(), n, static_cast<off_t>(file_at)) == static_cast<ssize_t>(n)
                && std::memcmp(bytes.data(), reinterpret_cast<const void*>(m.start + at), n) == 0;
        }
        void* p = MAP_FAILED;
        if (same)
            p = mmap(reinterpret_cast<void*>(m.start), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE, fd,
                static_cast<off_t>(m.offset));
        close(fd);
        if (p != reinterpret_cast<void*>(m.start))
            return false;
        const struct { const char* flag; int advice; } advices[] = {
            { "rr", MADV_RANDOM }, { "sr", MADV_SEQUENTIAL }, { "hg", MADV_HUGEPAGE }, { "nh", MADV_NOHUGEPAGE },
            { "dd", MADV_DONTDUMP }, { "dc", MADV_DONTFORK },
        };
        for (const auto& a : advices)
            if (has_flag(flags, a.flag))
                (void)madvise(p, len, a.advice);
        g_remapped.push_back({ m.start, m.end, m.inode });
        static bool s_logged = false;
        if (!s_logged)
        {
            s_logged = true;
            std::fprintf(stderr, "[host-pin] the driver page-locks no read-only mapping: %s (%.1f GiB) remapped as a private "
                "writable mapping of the same file, which it locks read-only; each locked page is copied into anonymous "
                "memory (counted as locked bytes, freed with its lock).\n", m.path.c_str(), len / 1073741824.0);
            std::fflush(stderr);
        }
        return true;
    }
#endif

    // Register [base, end) after the caller has established it overlaps nothing
    // already registered. Read-only + portable when the driver takes it (it
    // lets the driver skip write-tracking for a mapping the device only reads);
    // plain registration otherwise.
    bool register_locked(std::uintptr_t base, std::uintptr_t end)
    {
        void* p = reinterpret_cast<void*>(base);
        const std::size_t len = static_cast<std::size_t>(end - base);

        cudaError_t err = cudaHostRegister(p, len, cudaHostRegisterReadOnly | cudaHostRegisterPortable);
        if (err == cudaErrorHostMemoryAlreadyRegistered)
        {
            // Someone else (ggml, or a previous load in this process) already
            // owns these pages. Record the range so we stop asking, but not as
            // OURS: teardown must not unregister what it did not register.
            cudaGetLastError();
            g_pinned.emplace(base, end);
            return true;
        }
        if (err == cudaErrorNotSupported)
        {
            // A driver that locks no read-only mapping: the file's mapping made writable (private), then locked read-only.
            cudaGetLastError();
            if (tsg::host_mapping_make_registrable(p, len))
                err = cudaHostRegister(p, len, cudaHostRegisterReadOnly | cudaHostRegisterPortable);
        }
        if (err != cudaSuccess)
        {
            // ReadOnly needs a recent driver and a mapping it accepts; fall back
            // rather than give up the bandwidth.
            cudaGetLastError();
            err = cudaHostRegister(p, len, cudaHostRegisterPortable);
        }
        if (err != cudaSuccess)
        {
            cudaGetLastError();
            err = cudaHostRegister(p, len, cudaHostRegisterDefault);
        }
        if (err != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }

        g_pinned.emplace(base, end);
        g_owned.emplace(base, end);
        g_pinned_bytes += len;
        return true;
    }
}

namespace tsg
{
    bool host_mapping_make_registrable(const void* ptr, std::size_t bytes)
    {
#ifdef __linux__
        if (ptr == nullptr || bytes == 0 || overcommit_strict())
            return false;
        const std::uintptr_t page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
        const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr) & ~(page - 1);
        const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(ptr) + bytes + page - 1) & ~(page - 1);
        std::lock_guard<std::mutex> lock(g_remap_mutex);
        std::uintptr_t at = base;
        for (const Mapping& m : mappings_over(base, end))
        {
            if (m.start > at)
                return false;   // a hole in the range
            at = m.end;
            if (!m.writable && !remap_writable(m))
                return false;
        }
        return at >= end;
#else
        (void)ptr;
        (void)bytes;
        return false;
#endif
    }

    void host_mapping_drop_copies(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& ranges)
    {
#ifdef __linux__
        if (ranges.empty())
            return;
        std::lock_guard<std::mutex> lock(g_remap_mutex);
        if (g_remapped.empty())
            return;
        std::uintptr_t lo = ranges.front().first, hi = ranges.front().second;
        for (const auto& r : ranges)
        {
            lo = std::min(lo, r.first);
            hi = std::max(hi, r.second);
        }
        // What is mapped there now: a remapped mapping may have gone (and its addresses been reused, by anonymous memory
        // that MADV_DONTNEED would zero), so a range is dropped only where it still lies in a writable private mapping of the
        // file this module remapped there.
        const std::vector<Mapping> now = mappings_over(lo, hi);
        for (const auto& r : ranges)
        {
            const Remapped* owner = nullptr;
            for (const Remapped& m : g_remapped)
                if (m.start <= r.first && r.second <= m.end) { owner = &m; break; }
            if (owner == nullptr)
                continue;
            std::uintptr_t at = r.first;
            for (const Mapping& m : now)
            {
                if (m.end <= at || m.start >= r.second) continue;
                if (m.start > at || !m.writable || m.shared || m.inode != owner->inode) break;
                at = m.end;
            }
            if (at >= r.second)
                (void)madvise(reinterpret_cast<void*>(r.first), r.second - r.first, MADV_DONTNEED);
        }
        // Remapped mappings no longer there (nothing of the file privately mapped in their place) are forgotten.
        const std::vector<Mapping> all = mappings_over(0, ~std::uintptr_t(0));
        g_remapped.erase(std::remove_if(g_remapped.begin(), g_remapped.end(), [&](const Remapped& r) {
            for (const Mapping& m : all)
                if (m.start < r.end && r.start < m.end && m.inode == r.inode && m.writable && !m.shared) return false;
            return true;
        }), g_remapped.end());
#else
        (void)ranges;
#endif
    }

    bool host_pin_range(const void* ptr, std::size_t bytes)
    {
        if (ptr == nullptr || bytes == 0 || !pin_enabled())
            return false;

        std::lock_guard<std::mutex> lock(g_pin_mutex);
        if (g_pin_disabled)
            return false;

        const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(ptr);
        const std::uintptr_t want_base = raw & ~static_cast<std::uintptr_t>(kPageSize - 1);
        const std::uintptr_t want_end = (raw + bytes + kPageSize - 1) & ~static_cast<std::uintptr_t>(kPageSize - 1);

        const std::size_t budget = pin_budget_bytes();
        if (budget == 0)
            return false;

        // Never lock a range the host cannot spare right now. Half of
        // MemAvailable leaves room for the page cache the rest of the model is
        // still being read through.
        const std::size_t avail = available_bytes();
        if (avail != 0 && (want_end - want_base) > avail / 2)
            return false;

        // Walk the gaps between the ranges already registered. cudaHostRegister
        // fails on ANY overlap, and after page alignment the expert tensors of
        // one mmap routinely share their boundary pages.
        bool all = true;
        std::uintptr_t cursor = want_base;
        while (cursor < want_end)
        {
            auto it = g_pinned.upper_bound(cursor);
            std::uintptr_t next_base = want_end;
            if (it != g_pinned.end() && it->first < want_end)
                next_base = it->first;

            // Skip over a range that already covers the cursor.
            if (it != g_pinned.begin())
            {
                auto prev = std::prev(it);
                if (prev->second > cursor)
                {
                    cursor = prev->second;
                    continue;
                }
            }

            if (next_base > cursor)
            {
                const std::size_t len = static_cast<std::size_t>(next_base - cursor);
                if (g_pinned_bytes + len > budget)
                {
                    // Out of budget: stop trying for the rest of the run rather
                    // than repeating a failing syscall on every ubatch.
                    g_pin_disabled = true;
                    std::fprintf(stderr,
                        "[moe-offload] host pinning stopped at %.1f GiB (budget %.1f GiB); "
                        "the remaining expert streams use pageable copies.\n",
                        g_pinned_bytes / 1073741824.0, budget / 1073741824.0);
                    std::fflush(stderr);
                    return false;
                }
                if (!register_locked(cursor, next_base))
                    all = false;
                cursor = next_base;
            }
        }
        return all;
    }

    void host_pin_split(const void* ptr, std::size_t bytes,
                        std::vector<std::pair<std::size_t, std::size_t>>& pieces)
    {
        pieces.clear();
        const std::uintptr_t start = reinterpret_cast<std::uintptr_t>(ptr), end = start + bytes;
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        std::uintptr_t cursor = start;
        while (cursor < end)
        {
            // Inside a registration: the piece ends where it does. In a gap: the
            // piece ends where the next registration begins.
            std::uintptr_t piece_end = end;
            auto it = g_pinned.upper_bound(cursor);
            if (it != g_pinned.begin() && std::prev(it)->second > cursor)
                piece_end = std::min(end, std::prev(it)->second);
            else if (it != g_pinned.end() && it->first < end)
                piece_end = it->first;
            pieces.emplace_back(static_cast<std::size_t>(cursor - start), static_cast<std::size_t>(piece_end - cursor));
            cursor = piece_end;
        }
    }

    std::size_t host_pinned_bytes()
    {
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        return g_pinned_bytes;
    }

    bool host_pin_covers(const void* ptr, std::size_t bytes)
    {
        if (ptr == nullptr || bytes == 0)
            return false;
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        std::uintptr_t cursor = reinterpret_cast<std::uintptr_t>(ptr);
        const std::uintptr_t end = cursor + bytes;
        // The registrations are disjoint and sorted: follow the one holding the cursor to its end, then the next.
        while (cursor < end)
        {
            auto it = g_pinned.upper_bound(cursor);
            if (it == g_pinned.begin())
                return false;
            auto holding = std::prev(it);
            if (holding->second <= cursor)
                return false;
            cursor = holding->second;
        }
        return true;
    }

    void host_pin_budget_for_tests(long long bytes)
    {
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        g_pin_budget_override.store(bytes < 0 ? -1 : bytes, std::memory_order_relaxed);
        g_pin_disabled = false;
    }

    void host_pin_release_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& ranges)
    {
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        // A registration goes when it OVERLAPS a released range, not only when it starts inside one: host_pin_range rounds
        // the start down to a page, so a stack in a buffer the owner allocated (not page-aligned, unlike a mapping) is
        // registered from before its first byte. Left registered, the pages outlive their memory: a later allocation at
        // those addresses fails its next copy with cudaErrorInvalidValue. `ranges` is sorted and disjoint, so the last
        // range starting before a registration's end is the only one that can reach back into it.
        auto overlaps = [&](std::uintptr_t a, std::uintptr_t b)
        {
            auto s = std::lower_bound(ranges.begin(), ranges.end(), std::make_pair(b, std::uintptr_t(0)));
            return s != ranges.begin() && std::prev(s)->second > a;
        };
        bool freed = false;
        std::vector<std::pair<std::uintptr_t, std::uintptr_t>> unlocked;
        for (auto it = g_pinned.begin(); it != g_pinned.end();)
        {
            if (!overlaps(it->first, it->second)) { ++it; continue; }
            // Only what this module registered is unregistered and counted (see register_locked).
            auto owned = g_owned.find(it->first);
            if (owned != g_owned.end())
            {
                cudaHostUnregister(reinterpret_cast<void*>(owned->first));
                cudaGetLastError();
                g_pinned_bytes -= std::min<std::size_t>(g_pinned_bytes, static_cast<std::size_t>(owned->second - owned->first));
                unlocked.emplace_back(owned->first, owned->second);
                g_owned.erase(owned);
                freed = true;
            }
            it = g_pinned.erase(it);
        }
        // A lock in a remapped mapping held a copy of its pages: it goes with the lock.
        host_mapping_drop_copies(unlocked);
        // A budget stop (host_pin_range) was the whole process's; once bytes come back, the live models may pin again.
        if (freed)
            g_pin_disabled = false;
    }

    void host_pin_release_all()
    {
        std::lock_guard<std::mutex> lock(g_pin_mutex);
        std::vector<std::pair<std::uintptr_t, std::uintptr_t>> unlocked(g_owned.begin(), g_owned.end());
        for (const auto& kv : g_owned)
        {
            cudaHostUnregister(reinterpret_cast<void*>(kv.first));
            cudaGetLastError();
        }
        host_mapping_drop_copies(unlocked);
        g_owned.clear();
        g_pinned.clear();
        g_pinned_bytes = 0;
        g_pin_disabled = false;
    }
}
