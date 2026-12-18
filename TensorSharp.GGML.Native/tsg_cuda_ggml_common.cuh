#pragma once

// ggml-cuda's shared declarations, as TensorSharp's CUDA sources use them. ggml 1.3.0 (llama/34725, llama/34513) split
// ggml-cuda/common.cuh into common.cuh (the base macros and types) and common-*.cuh: the backend context, device info and
// error checks (common-context), architecture checks (common-arch), math and reductions (common-math, common-reduce),
// float conversions (common-float), launch helpers (common-launch) and fast division (common-fastdiv). TensorSharp's
// kernels and hand-offs read the backend context, the device info and the warp helpers, so they include the whole set the
// old common.cuh provided.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/common-float.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-math.cuh"
#include "ggml-cuda/common-reduce.cuh"

// ggml-cuda's ggml_cuda_should_use_mmq_few reads the product node (since ggml 1.3.0) for its src1 precision request
// (ggml_prec_get_src(dst, 1)). A TensorSharp check made before that node exists asks for a product with no request:
// a MUL_MAT whose op params are all zero (GGML_PREC_UNDEFINED).
inline const ggml_tensor* tsg_cuda_product_without_precision_request()
{
    static const ggml_tensor product = []
    {
        ggml_tensor t{};
        t.op = GGML_OP_MUL_MAT;
        return t;
    }();
    return &product;
}
