// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Host memory nothing has written yet, told by the page table.
//
// A new K/V cache or recurrent state is a fresh anonymous mapping: zeros, with no page behind them. Its first device copy was
// those zeros copied up from pageable memory after every page had been faulted in to be read: 552 MiB for Gemma 4 E4B's slot of
// 32,768 cells, on the thread that runs the first step, and as much again for every slot a request adds. The kernel knows a
// page that was never written: in a private anonymous mapping, one that has been is present or in swap
// (/proc/self/pagemap); on macOS, in core or paged out (mincore; the compressor counts as paged out). A state no page of which
// is either is zeroed on the device instead (ggml_ops_graph_builder.cpp): the same bytes, and its host pages stay away. On
// ggml_metal, whose states have device copies too, each new request of Qwen4-35B-A3B copied 87 MB of zeros so, 7 ms on an
// M5 Pro, and left as much host memory behind it.
//
// Only the mappings the managed allocator made and still holds count (TSGgml_NoteAnonymousMapping): a page of a file mapping
// that nobody read is not present either, and holds the file's bytes. Linux and macOS; elsewhere every state is copied.
#include "ggml_ops_internal.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace
{
    // The mappings by their first address (never destroyed: memory may be released as the process ends).
    struct AnonymousMappings
    {
        std::mutex mutex;
        std::map<std::uintptr_t, std::size_t> bytes_by_start;
    };

    AnonymousMappings& anonymous_mappings()
    {
        static auto* mappings = new AnonymousMappings;
        return *mappings;
    }

#if defined(__linux__) || defined(__APPLE__)
    bool inside_one_mapping(std::uintptr_t begin, std::size_t bytes)
    {
        AnonymousMappings& mappings = anonymous_mappings();
        std::lock_guard<std::mutex> lock(mappings.mutex);
        auto it = mappings.bytes_by_start.upper_bound(begin);
        if (it == mappings.bytes_by_start.begin()) return false;
        --it;
        const std::size_t offset = begin - it->first;
        return offset < it->second && bytes <= it->second - offset;
    }
#endif
}

namespace tsg
{
    bool never_written(const void* data, std::size_t bytes)
    {
#if defined(__linux__)
        const auto begin = reinterpret_cast<std::uintptr_t>(data);
        if (data == nullptr || bytes == 0 || !inside_one_mapping(begin, bytes)) return false;
        static const int pagemap = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
        static const long page = sysconf(_SC_PAGESIZE);
        if (pagemap < 0 || page <= 0) return false;
        // One 64-bit entry a page: bit 63, present; bit 62, in swap (a page being moved too).
        constexpr std::uint64_t kWritten = std::uint64_t{3} << 62;
        const std::uintptr_t last = (begin + bytes - 1) / static_cast<std::uintptr_t>(page);
        std::uintptr_t at = begin / static_cast<std::uintptr_t>(page);
        std::vector<std::uint64_t> entries(static_cast<std::size_t>(std::min<std::uintptr_t>(last - at + 1, 4096)));
        while (at <= last)
        {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uintptr_t>(last - at + 1, entries.size()));
            const ssize_t want = static_cast<ssize_t>(n * sizeof(std::uint64_t));
            if (pread(pagemap, entries.data(), static_cast<std::size_t>(want), static_cast<off_t>(at * sizeof(std::uint64_t))) != want)
                return false;
            for (std::size_t i = 0; i < n; i++)
                if ((entries[i] & kWritten) != 0) return false;
            at += n;
        }
        return true;
#elif defined(__APPLE__)
        const auto begin = reinterpret_cast<std::uintptr_t>(data);
        if (data == nullptr || bytes == 0 || !inside_one_mapping(begin, bytes)) return false;
        static const long size = sysconf(_SC_PAGESIZE);
        if (size <= 0) return false;
        const auto page = static_cast<std::uintptr_t>(size);
        const std::uintptr_t last = (begin + bytes - 1) / page;
        std::uintptr_t at = begin / page;
        std::vector<char> entries(static_cast<std::size_t>(std::min<std::uintptr_t>(last - at + 1, 4096)));
        while (at <= last)
        {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uintptr_t>(last - at + 1, entries.size()));
            if (mincore(reinterpret_cast<void*>(at * page), n * page, entries.data()) != 0) return false;
            for (std::size_t i = 0; i < n; i++)
                if ((entries[i] & (MINCORE_INCORE | MINCORE_PAGED_OUT)) != 0) return false;
            at += n;
        }
        return true;
#else
        (void)data; (void)bytes;
        return false;
#endif
    }
}

// The managed allocator made a private anonymous mapping of `bytes` at `start`, or is about to unmap it (0).
TSG_EXPORT void TSGgml_NoteAnonymousMapping(void* start, std::int64_t bytes)
{
    if (start == nullptr || bytes < 0) return;
    try
    {
        AnonymousMappings& mappings = anonymous_mappings();
        std::lock_guard<std::mutex> lock(mappings.mutex);
        const auto key = reinterpret_cast<std::uintptr_t>(start);
        if (bytes == 0) mappings.bytes_by_start.erase(key);
        else mappings.bytes_by_start[key] = static_cast<std::size_t>(bytes);
    }
    catch (...) {}   // (not noted: its states are copied)
}

// Whether the `bytes` at `data` lie in one noted mapping and nothing has written (or read) any page of them (tests).
TSG_EXPORT int TSGgml_NeverWritten(const void* data, std::int64_t bytes)
{
    try { return bytes > 0 && tsg::never_written(data, static_cast<std::size_t>(bytes)) ? 1 : 0; }
    catch (...) { return 0; }
}
