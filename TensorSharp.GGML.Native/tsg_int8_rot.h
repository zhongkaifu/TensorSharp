// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Rotated INT8 weights ("ConvRot"): the weight form of --diffusion-products int8.
//
// A projection y = W x (W [N, K], x a token of K values) runs as an int8 product of a rotated weight and the rotated
// token. R is the block-diagonal regular Hadamard rotation: every `group` (256, or 64 / 16 / 4 where 256 does not divide
// K) consecutive inputs are multiplied by the normalized Kronecker power of
//
//        [ 1  1  1 -1 ]
//   H4 = [ 1  1 -1  1 ] / 2
//        [ 1 -1  1  1 ]
//        [-1  1  1  1 ]
//
// which is symmetric and orthogonal (R R = I), so (W R)(R x) = W x. What the rotation buys is the rounding: it spreads a
// row's (and a token's) few large values over their group, so the peak a row is rounded against is a few times its RMS
// instead of tens of times, and the 7 bits land where the values are.
//
//   weight (once, when the model loads)   Wr = W R            rowpeak[n] = max_k |Wr[n, k]|
//                                         Wq[n, k] = clamp(rint(Wr[n, k] * 127 / rowpeak[n]), -127, 127)
//   token (each product)                  xr = R x            tokpeak[t] = max_k |xr[t, k]|
//                                         xq[t, k] = clamp(rint(xr[t, k] * 127 / tokpeak[t]), -127, 127)
//   product                               y[t, n] = float(sum_k xq[t, k] Wq[n, k]) * (rowpeak[n] * (tokpeak[t] / 127^2))
//
// The sum is exact in int32 (K * 127 * 128 stays below 2^31 to K = 132,000). This is the arithmetic of ComfyUI's
// int8_tensorwise + convrot checkpoints and of stable-diffusion.cpp's --linear-type i8 (its docs/guides/int8_convrot.md),
// so a published *_int8_convrot.safetensors weight (codes and a scale a row, scale = rowpeak / 127) is this form as it is.
//
// A weight's rotated rows are made ONCE and kept on the device in the weight's place (as tsg_int4_groups.h keeps packed
// INT4 copies): nothing of the stored (Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16 ...) bytes stays there, and no product rounds a
// weight row again. On ggml_cuda the stored bytes go to the device only while its kernels read them (dequantize, rotate,
// round: tsg_cuda_int8_rot.cu); elsewhere the host makes the rows (ggml's own dequantizer for every type) and they are
// uploaded.
//
// The graph builder emits two nodes of the DiT offload for the form (ggml_ops_dit_offload.h): H3_FUSED_I8ROT_TOKENS
// rotates and rounds the tokens of one input once for every product that reads it (q, k and v read one), and
// H3_FUSED_I8ROT_GEMM multiplies them by a weight's rows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_tensor;

namespace tsg
{
// A source that is the form already: `data` holds int8 codes [N, K] and `scales` a scale a row (value = code * scale).
constexpr int kInt8RotCodes = -8;

// The weight rows the kernels' tiles take whole: K a multiple of this.
constexpr int kInt8RotStep = 64;

struct Int8Rot
{
    std::int64_t K = 0, N = 0;
    int group = 0;                           // the rotation's block: 256, 64, 16, 4, or 1 (codes published without one)
    ggml_backend_buffer* buffer = nullptr;   // codes [N, K], then (64-byte aligned) the rows' peaks, F32 bits [N]
    std::size_t bytes = 0;
    void* codes = nullptr;                   // the buffer's base (a device address on ggml_cuda)
    void* peaks = nullptr;

    Int8Rot() = default;
    Int8Rot(const Int8Rot&) = delete;
    Int8Rot& operator=(const Int8Rot&) = delete;
    ~Int8Rot();
};

// What a weight's rows are made from.
struct Int8RotSource
{
    int type = 0;                    // the ggml type of `data` ([K, N], rows whole), or kInt8RotCodes
    const void* data = nullptr;      // host bytes
    const float* scales = nullptr;   // kInt8RotCodes: [N]
    int group = 0;                   // kInt8RotCodes: the rotation the codes carry (0: 256)
};

// The rotation block of a weight of K inputs made here: 256 where it divides K, else 64; 0 for a K the form does not take
// (not whole kInt8RotStep tiles).
int int8_rot_group(std::int64_t K);

// Whether a stored weight of this ggml type and shape can be made into the form (any type ggml can dequantize, rows whole).
bool int8_rot_takes(int type, std::int64_t K, std::int64_t N);

// Whether this backend has the form's kernels (ggml_cuda on sm_80 or newer; ggml_metal where the Metal 4 tensor API runs,
// an M5-class GPU; the CPU backend's reference).
bool int8_rot_available(ggml_backend* backend);

// Whether the backend's kernels take a product of a weight [K, N] over T tokens (T 0: any count): ggml_cuda a K that a
// block's shared memory holds for the rotation; ggml_metal whole tiles of its tensor-API product (K % 128, N % 64, at
// least 64 tokens); the CPU backend anything.
bool int8_rot_shape(ggml_backend* backend, std::int64_t K, std::int64_t N, std::int64_t T);

// Whether the process's --diffusion-products choice (TS_DIFFUSION_PRODUCTS, or a test's override) asks this backend for the
// form: int8 or int8-all, on a backend that has an int8 route (ggml_cuda, ggml_metal) and the kernels.
bool int8_rot_chosen(ggml_backend* backend);

// The form of the weight a graph's leaf binds under `key` (its host bytes, or a cache key that resolves to them), made on
// first use and kept until it is forgotten. Null (said once) where the device has no room for it or the weight is not one
// the form takes: the product then runs as the backend runs the stored weight.
std::shared_ptr<const Int8Rot> int8_rot_of(ggml_backend* backend, const void* key, const Int8RotSource& source,
                                           std::int64_t K, std::int64_t N);

// Published rotated INT8 rows (a ComfyUI int8_tensorwise + convrot weight, or a W4A8 / W6A8 one decoded to int8): the
// host bytes `codes` ([N, K] int8, which a weight leaf of ggml type I8 binds as its data) are rows rounded under a rotation
// of blocks of `group` (1: none) with a scale a row (value = code * scale). A product of such a leaf is the form's alone.
// The registration lasts until it is withdrawn (the bytes are the caller's, and stay where they are meanwhile).
void int8_rot_register_codes(const void* codes, const float* scales, int group, std::int64_t K, std::int64_t N);
void int8_rot_unregister_codes(const void* codes);
// The source of the rows [N, K] at `rows` (registered codes, or whole rows of some), or false.
bool int8_rot_registered(const void* rows, std::int64_t K, std::int64_t N, Int8RotSource& source);

// The form of `key` if it was made already (no conversion).
std::shared_ptr<const Int8Rot> int8_rot_held(ggml_backend* backend, const void* key, std::int64_t K, std::int64_t N);

// The weights under these keys were released, or their bytes changed. A graph that still holds a copy keeps it alive.
void int8_rot_forget(const void* key);
void int8_rot_forget_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans);
void int8_rot_clear();
// The copies held, their device bytes, and how long making them took in all (seconds).
int int8_rot_census(std::int64_t& bytes, double& seconds);

// A preload's weights made into the form together. Where the rows are made on the device from the stored bytes
// (ggml_cuda), the stored bytes of the items not yet held are uploaded by `upload` (the caller's batched weight uploader:
// direct reads or prefaulted parallel copies) into transient device memory, at most about 2 GiB of it at a time,
// converted there and the memory released; every other item is made as int8_rot_of makes it. made[i] is 1 for each item
// the form holds afterwards. `upload` receives the transient tensors (I8 spans of the stored sizes) and the host bytes.
struct Int8RotBatchItem
{
    const void* key = nullptr;
    Int8RotSource source;
    std::int64_t K = 0, N = 0;
};
using Int8RotUpload = void (*)(void* context, ggml_tensor* const* tensors, const void* const* data, const std::size_t* bytes,
                               std::size_t count);
void int8_rot_make_batch(ggml_backend* backend, const Int8RotBatchItem* items, std::size_t count, Int8RotUpload upload, void* context,
                         char* made);

// Bytes of the codes of T tokens of K values: H3_FUSED_I8ROT_TOKENS's I8 result (codes [T, K], then, 64-byte aligned, the
// tokens' peaks as F32 bits [T]).
std::int64_t int8_rot_tokens_bytes(std::int64_t K, std::int64_t T);
inline std::int64_t int8_rot_tokens_peaks_at(std::int64_t K, std::int64_t T) { return (K * T + 63) / 64 * 64; }

// ---- the host reference (every backend's definition; the CPU backend's kernels; the tests' oracle) ----

// row (K values) rotated in place, in blocks of `group`.
void int8_rot_rotate(float* row, std::int64_t K, int group);
// row rounded against its peak: codes [K], returns the peak (0 for a row of zeros or one that is not finite).
float int8_rot_round(const float* row, std::int64_t K, std::int8_t* codes);
// A stored weight [K, N] (or codes with scales) as the form on the host: codes [N, K], peaks [N] (F32). False for a type
// ggml cannot dequantize.
bool int8_rot_convert_host(const Int8RotSource& source, std::int64_t K, std::int64_t N, int group, std::int8_t* codes,
                           float* peaks);
// Tokens x [T rows of `stride` floats] (with `swiglu`, rows of [gate | value], 2K floats) as codes [T, K] and peaks [T].
void int8_rot_tokens_host(const float* x, std::int64_t stride, bool swiglu, std::int64_t K, std::int64_t T, int group,
                          std::int8_t* codes, float* peaks);
// dst[t * ld + n] = float(sum_k xq[t, k] wq[n, k]) * (wpeak[n] * (xpeak[t] * (1 / 127^2))), each multiplication rounded once.
void int8_rot_product_host(const std::int8_t* xq, const float* xpeak, std::int64_t T, const std::int8_t* wq,
                           const float* wpeak, std::int64_t N, std::int64_t K, float* dst, std::int64_t ld);

// The nodes on the CPU backend (their sources and results are host memory there): the reference above.
bool int8_rot_tokens_cpu(ggml_tensor* node, int group, bool swiglu);
bool int8_rot_gemm_cpu(ggml_tensor* node, const Int8Rot* weight);
} // namespace tsg
