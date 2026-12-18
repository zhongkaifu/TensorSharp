// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace tsg
{
    // A driver that will not page-lock a mapping the process cannot write (NVIDIA 595.112.07 on Linux 6.8: every read-only
    // file mapping - a model file's .NET view, the native PROT_READ maps - refused with cudaErrorNotSupported, even with
    // cudaHostRegisterReadOnly; anonymous memory and a writable private mapping of the same file register) leaves the
    // weights it should stream at DMA speed pageable. This remaps, in place, each read-only file mapping that
    // [ptr, ptr + bytes) lies in as a writable private mapping of the same file at the same offset (the same bytes at the
    // same addresses), which the driver then registers read-only. Registering is copying there: the kernel unshares each
    // page-cache page a long-term pin of a private mapping takes, so every locked page becomes a page of anonymous memory
    // (measured on an A40 VM, 5 GiB locked in 64 MiB ranges: RssAnon and the mapping's Anonymous +5.00 GiB, 0.49 s/GiB to
    // register, then 24.7 GB/s from it against 10.5 pageable from the page cache). Those are the locked bytes the lock
    // budget counts; the page cache's copies are no longer mapped and are reclaimed like any other. Pages not locked stay
    // the page cache's. The whole mapping is remapped at once, so the process's mapping count does not grow with the
    // ranges it registers, with MAP_NORESERVE (no commit charge) unless the kernel's overcommit is strict, where nothing is
    // remapped. A locked mapping, an anonymous one, a file that has gone or been replaced are left alone. Linux only;
    // true when every byte of the range then lies in a writable mapping.
    bool host_mapping_make_registrable(const void* ptr, std::size_t bytes);

    // The copies a remapped mapping holds in `ranges` (locks just given back) dropped, so the memory goes with the lock: the
    // pages read from the file again. Only where the range still lies in a mapping host_mapping_make_registrable remapped.
    void host_mapping_drop_copies(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& ranges);
}
