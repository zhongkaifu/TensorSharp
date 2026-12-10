// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the root of this repository.

#pragma once

#include "ggml-backend.h"

enum
{
    TSG_SHARED_EXPERT_FORK = 98,
    TSG_SHARED_EXPERT_JOIN = 99,
};

struct TsgSharedExpertOverlap;

TsgSharedExpertOverlap* tsg_shared_expert_overlap_new(ggml_backend_t main_backend);
void tsg_shared_expert_overlap_free(TsgSharedExpertOverlap* overlap);

// The branch's tensors occupy the fork result's first rows and workspace tail.
// The join retains both that allocation and the branch input until both streams finish.
void* tsg_shared_expert_overlap_add(TsgSharedExpertOverlap* overlap, ggml_tensor* x, ggml_tensor* gate,
                                    ggml_tensor* up, ggml_tensor* down);
void tsg_shared_expert_overlap_compute(ggml_tensor* result, ggml_backend_t backend);
