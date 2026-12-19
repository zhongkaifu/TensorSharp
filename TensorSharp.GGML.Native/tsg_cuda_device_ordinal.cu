// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// tsg::cuda_device_ordinal (ggml_ops_internal.h) for C++ sources, which cannot include tsg_cuda_device.cuh. It is compiled
// with the cuMemSetAccess guard (ggml_ops_cuda_vmm_peer_guard.cpp, tsg_add_cuda_vmm_peer_guard in CMakeLists.txt), which
// calls it, into GgmlOps and into every native test executable that links ggml-cuda itself.

#include "tsg_cuda_device.cuh"

namespace tsg
{
    int cuda_device_ordinal(int device)
    {
        return tsg_cuda_ordinal(device);
    }
}
