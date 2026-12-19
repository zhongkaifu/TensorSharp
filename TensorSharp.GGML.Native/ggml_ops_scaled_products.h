#pragma once

// TensorSharp's products under ggml's weight-scale API (ggml >= 1.2.0, llama/28898).
//
// ggml gives a matrix whose type needs a scale (ggml_needs_scale: NVFP4 and F8_E4M3) a weight-scale operand:
// ggml_mul_mat / ggml_mul_mat_id abort on such a matrix ("requires a scale ... use ggml_mul_mat_ext"), and every backend
// multiplies a product by the scale set on it. TensorSharp keeps a weight's multipliers outside its products - the NVFP4
// sidecar of a dense weight (QuantizedWeight.Scale) is applied by the model, the per-expert scales by the MoE builders - so its
// products of these types are the block products alone, which is what ggml computed for them before 1.2.0.
//
// tsg_mul_mat / tsg_mul_mat_id build every TensorSharp product. For other types they are ggml_mul_mat / ggml_mul_mat_id. For a
// type that needs a scale they build the node with ggml_mul_mat_ext / ggml_mul_mat_id_ext, so ggml's own shape and type checks
// run, and leave the scale operand unset: the backends read an unset operand as no scale (ggml_get_src_scale returns NULL and
// the CPU, Metal, CUDA and Vulkan scale passes return early). A unit scale tensor would not be free: ggml-metal applies a set
// scale in a separate pass behind a barrier, and ggml-vulkan does not fuse a scaled product.
// GgmlScaledProductsTests (InferenceWeb.Tests) checks both against a dequantized reference on the test's backend.

#include "ggml.h"

namespace tsg
{
    // Stands in for a per-tensor F32 scale while ggml_mul_mat_ext / _id_ext validate their operands; the builders below
    // clear it from the node, so it is never part of a graph and its data is never read.
    inline ggml_tensor* unscaled_product_marker()
    {
        static ggml_tensor marker = []
        {
            ggml_tensor t{};
            t.type = GGML_TYPE_F32;
            for (int i = 0; i < GGML_MAX_DIMS; ++i)
            {
                t.ne[i] = 1;
                t.nb[i] = sizeof(float);
            }
            return t;
        }();
        return &marker;
    }
}

// a [K, M] x b [K, N] -> [M, N]: the block product of `a`, without the weight scale a NVFP4 or F8_E4M3 matrix carries in ggml.
inline ggml_tensor* tsg_mul_mat(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b)
{
    if (!ggml_needs_scale(a->type)) return ggml_mul_mat(ctx, a, b);
    ggml_tensor* product = ggml_mul_mat_ext(ctx, a, b, tsg::unscaled_product_marker(), nullptr);
    product->src[2] = nullptr;   // MUL_MAT: src[2] is the weight scale (ggml-impl.h ggml_get_src_scale)
    return product;
}

// The indirect product (experts `as` [K, M, E] selected by `ids`), likewise without a weight scale.
inline ggml_tensor* tsg_mul_mat_id(ggml_context* ctx, ggml_tensor* as, ggml_tensor* b, ggml_tensor* ids)
{
    if (!ggml_needs_scale(as->type)) return ggml_mul_mat_id(ctx, as, b, ids);
    ggml_tensor* product = ggml_mul_mat_id_ext(ctx, as, b, ids, tsg::unscaled_product_marker(), nullptr);
    product->src[3] = nullptr;   // MUL_MAT_ID: src[2] is ids, src[3] the weight scale
    return product;
}
