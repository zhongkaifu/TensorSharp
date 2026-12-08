// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ggml-backend.h"

inline constexpr int TSG_CUDA_Q6_GREEDY_HIDDEN = 2048;
inline constexpr int TSG_CUDA_Q6_GREEDY_VOCAB = 248320;

// Raw and packed bytes are the two immutable weight inputs. Packing writes into caller-owned storage.
std::size_t tsg_cuda_q6_greedy_screen_bytes();
bool tsg_cuda_q6_greedy_screen_pack(const void* raw, std::size_t raw_bytes, void* packed, std::size_t packed_bytes);

// I32 slots are graph-owned scratch. Slot zero holds the final token id.
std::int64_t tsg_cuda_q6_greedy_screen_slots();
bool tsg_cuda_q6_greedy_screen_supported(ggml_backend_t backend);
bool tsg_cuda_q6_greedy_screen_supported(ggml_backend_t backend, const ggml_tensor* weights, const ggml_tensor* input);
void tsg_cuda_q6_greedy_screen_compute(ggml_tensor* dst, ggml_backend_t backend);
