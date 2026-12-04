// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <memory>

constexpr int TSG_PLE_UVA_LOOKUP = 106;
struct tsg_ple_uva_table;

std::int64_t tsg_ple_uva_create(ggml_backend_t backend, const void* const* shards, const void* const* mappings,
    const std::int64_t* rows, int count, const float* lut);
void tsg_ple_uva_release(std::int64_t id);
std::shared_ptr<tsg_ple_uva_table> tsg_ple_uva_find(std::int64_t id, ggml_backend_t backend);
void tsg_ple_uva_compute(ggml_tensor* dst, ggml_backend_t backend);
