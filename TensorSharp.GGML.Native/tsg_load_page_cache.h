// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Whether a load drops the page cache of the bytes it uploaded to its devices once they are there: exactly when the
// upload, plus the host-mapped bytes the model reads afterwards (host-only tables, host experts), plus `headroom` do not
// fit the host's memory allowance (the cgroup limit: page cache is charged to it), so every later read would compete with
// reclaim; kept otherwise, and whenever the allowance is unknown (0), so that a reload of a model that fits is not cold.
// The legacy DeepSeek loader's measured rule (dsv4_file_warm.h takes it from here with its TS_DSV4_LOAD_DROP_CACHE as
// `value`); the shared weight-file upload (ggml_ops_weight_files.cpp) passes no value.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace tsg_files {

constexpr uint64_t page_cache_gib = uint64_t(1) << 30;

struct drop_cache_decision
{
    bool drop = false;
    bool automatic = false;      // decided by the rule rather than by the variable
    bool allowance_known = false;
};

inline drop_cache_decision decide_drop_cache(const char * value, uint64_t upload_bytes, uint64_t mapped_bytes,
                                             uint64_t allowance, uint64_t headroom = 8 * page_cache_gib)
{
    drop_cache_decision d;
    d.allowance_known = allowance > 0;
    if (value && *value)
    {
        d.drop = std::atoi(value) != 0;
        return d;
    }
    d.automatic = true;
    d.drop = allowance > 0 && upload_bytes + mapped_bytes + headroom > allowance;
    return d;
}

} // namespace tsg_files
