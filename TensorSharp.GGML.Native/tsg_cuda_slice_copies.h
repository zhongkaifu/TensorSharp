// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Host to device copies that go on while their thread fills the next slice of its staging memory (the weight-file upload,
// ggml_ops_weight_files.cpp). ggml_backend_tensor_set waits for its copy, on a CUDA device by spinning: eight readers spent
// 6 cores of a 7.65-core container that way and 9 of each 24 ms not reading, where the link was busy half the time.
#pragma once

#include <cstddef>

namespace tsg
{
    // One thread's copies out of `slices` slices of its staging memory. Every call from that thread. Nothing of CUDA is touched
    // before the first start().
    class CudaSliceCopies
    {
    public:
        explicit CudaSliceCopies(int slices);
        ~CudaSliceCopies();   // finish()
        CudaSliceCopies(const CudaSliceCopies&) = delete;
        CudaSliceCopies& operator=(const CudaSliceCopies&) = delete;

        // Start copying `bytes` from `from`, inside slice `slice` of page-locked host memory, to device memory `to`. False, and
        // nothing started, where that is not possible (no CUDA memory, a failed call): the caller copies by itself.
        bool start(int slice, void* to, const void* from, std::size_t bytes);

        // Until the slice's last copy has read it: it may be filled again. Throws where the copy failed.
        void wait(int slice);

        // Until every copy is on its device. Throws where one failed.
        void finish();

    private:
        struct State;
        State* state_;
    };
}
