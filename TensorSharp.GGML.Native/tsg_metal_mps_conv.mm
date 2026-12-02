// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Wan VAE convolutions on MetalPerformanceShadersGraph.
//
// ggml lowers a 2D convolution to im2col + mul_mat. For the Wan video VAE that
// is the single most expensive thing in a generation: a decode profile
// (benchmarks/WanVideoBench, 640x480x9f) attributes 44.4% of the graph to
// MUL_MAT and a further 30.2% to IM2COL alone -- 74.6% in the convolution, with
// im2col moving 865 MB per node at ~57 GB/s, a fifth of the machine's
// bandwidth. The lowering is pure overhead: a 3x3 conv materialises 9x its
// input before the GEMM ever starts.
//
// Apple ships a tuned convolution in MPSGraph. Measured on an M5 Pro at the
// shapes the Wan 2.2 decoder actually runs (ggml im2col+GEMM vs MPSGraph):
//
//     512->512 k3 320x240 t9    666 ms -> 108 ms   6.2x
//     256->256 k3 640x480 t9    947 ms -> 110 ms   8.6x
//     160->160 k3 640x480 t9    491 ms ->  47 ms  10.4x
//     512->512 k1 320x240 t9    184 ms ->  14 ms  13.9x
//
// MPS reaches ~30 TFLOP/s where ggml's Metal GEMM gets ~4.9. Critically it does
// so WITHOUT ggml's mul_mm kernel -- the one whose Metal 4 tensor path corrupts
// this exact graph into black frames (see wan_vae_gemm_budget). This buys the
// matrix-unit throughput while stepping around that defect entirely.
//
// Layout costs nothing: ggml's activation [W,H,C,T] and kernel [KW,KH,IC,OC]
// are, byte for byte, MPS NCHW and OIHW. NCHW measured as fast as NHWC here, so
// no transpose is inserted on either side.
//
// Numerics are unchanged: ggml already runs these convolutions with F16 kernels
// and F16 im2col, accumulating to F32. MPS does the same (the graph casts the
// F32 activation to F16, convolves, and casts back), and the two agree to
// relL2 2.07e-4 / max rel err 4.8e-4 on random data -- F16 rounding.
//
// TS_WAN_VAE_MPS_CONV=0 falls back to ggml's im2col+GEMM.
#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>

namespace {

struct MpsState
{
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    bool probed = false;
    bool usable = false;
    std::mutex mu;

    // One compiled MPSGraph per (kw,kh,ic,oc,stride,pad) -- the shape-independent
    // part. Activation extents are placeholders so a graph is reused across the
    // decoder's temporal chunks and band sizes.
    struct Key
    {
        int kw, kh, ic, oc, stride, pad, w, h, t, wf16;
        bool operator<(const Key& o) const
        {
            return std::tie(kw, kh, ic, oc, stride, pad, w, h, t, wf16) <
                   std::tie(o.kw, o.kh, o.ic, o.oc, o.stride, o.pad, o.w, o.h, o.t, o.wf16);
        }
    };
    struct Entry
    {
        MPSGraph* graph;
        MPSGraphTensor* x;
        MPSGraphTensor* w;
        MPSGraphTensor* y;
    };
    std::map<Key, Entry> cache;

    // Staging buffers, grown on demand and reused: ggml's tensor storage is not
    // guaranteed page-aligned, which newBufferWithBytesNoCopy requires, so the
    // operands are staged. At the shapes that matter the copies are ~3% of what
    // the convolution itself costs.
    id<MTLBuffer> bufX = nil, bufW = nil, bufY = nil;
    std::size_t capX = 0, capW = 0, capY = 0;

    // The last convolution committed on ggml-metal's queue (tsg_mps_conv2d_tensors_queued).
    id<MTLCommandBuffer> last = nil;
};

MpsState& state()
{
    static MpsState s;
    return s;
}

bool ensure_device(MpsState& s)
{
    if (s.probed) return s.usable;
    s.probed = true;
    if (const char* e = std::getenv("TS_WAN_VAE_MPS_CONV"); e != nullptr && e[0] == '0')
        return s.usable = false;
    s.device = MTLCreateSystemDefaultDevice();
    if (s.device == nil) return s.usable = false;
    s.queue = [s.device newCommandQueue];
    if (s.queue == nil) return s.usable = false;
    // MPSGraph convolution2D needs macOS 12.0+ / iOS 15.0+.
    if (@available(macOS 12.0, iOS 15.0, *)) { s.usable = true; }
    else { s.usable = false; }
    return s.usable;
}

id<MTLBuffer> ensure_buffer(MpsState& s, id<MTLBuffer> __strong& buf, std::size_t& cap, std::size_t need)
{
    if (buf != nil && cap >= need) return buf;
    buf = [s.device newBufferWithLength:need options:MTLResourceStorageModeShared];
    cap = (buf != nil) ? need : 0;
    return buf;
}

// The compiled graph of one convolution shape (made on first use and kept).
MpsState::Entry* graph_for(MpsState& s, int kw, int kh, int ic, int oc, int W, int H, int T, int stride, int pad, int wIsF16)
{
    MpsState::Key key{ kw, kh, ic, oc, stride, pad, W, H, T, wIsF16 };
    auto it = s.cache.find(key);
    if (it == s.cache.end())
    {
        MPSGraph* g = [MPSGraph new];
        // ggml [W,H,C,T] == NCHW(T,C,H,W); ggml [KW,KH,IC,OC] == OIHW(OC,IC,KH,KW).
        MPSShape* xs = @[ @(T), @(ic), @(H), @(W) ];
        MPSShape* ws = @[ @(oc), @(ic), @(kh), @(kw) ];
        MPSGraphTensor* xt = [g placeholderWithShape:xs dataType:MPSDataTypeFloat32 name:@"x"];
        const MPSDataType wdt = wIsF16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        MPSGraphTensor* wt = [g placeholderWithShape:ws dataType:wdt name:@"w"];
        MPSGraphConvolution2DOpDescriptor* d =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:stride strideInY:stride
                                                       dilationRateInX:1 dilationRateInY:1
                                                                groups:1
                                                           paddingLeft:pad paddingRight:pad
                                                            paddingTop:pad paddingBottom:pad
                                                          paddingStyle:MPSGraphPaddingStyleExplicit
                                                            dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                         weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        if (d == nil) return nullptr;
        // Match the precision ggml would have used for this node: an F16
        // kernel means ggml lowered through an F16 im2col, so convolve in F16
        // and hand back F32; an F32 kernel (Qwen-Image's VAE) stays F32
        // end to end. Either way this is a drop-in for the node it replaces.
        MPSGraphTensor* yt;
        if (wIsF16)
        {
            MPSGraphTensor* xh = [g castTensor:xt toType:MPSDataTypeFloat16 name:@"xh"];
            MPSGraphTensor* yh = [g convolution2DWithSourceTensor:xh weightsTensor:wt descriptor:d name:nil];
            yt = [g castTensor:yh toType:MPSDataTypeFloat32 name:@"y"];
        }
        else
        {
            yt = [g convolution2DWithSourceTensor:xt weightsTensor:wt descriptor:d name:nil];
        }
        it = s.cache.emplace(key, MpsState::Entry{ g, xt, wt, yt }).first;
    }
    return &it->second;
}
} // namespace

extern "C" {

// True when MPSGraph convolutions can be used for the Wan VAE on this process.
bool tsg_mps_conv2d_available(void)
{
    MpsState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return ensure_device(s);
}

// One convolution. Activation `x` is F32 [W,H,IC,T] and kernel `w` is F16
// [KW,KH,IC,OC], both in ggml's memory order; `dst` receives F32
// [OW,OH,OC,T]. Returns false when the shape is unsupported, in which case the
// caller must fall back to the ggml path.
bool tsg_mps_conv2d(
    const void* w, int wIsF16, int kw, int kh, int ic, int oc,
    const float* x, int W, int H, int T,
    int stride, int pad,
    float* dst, int OW, int OH)
{
    if (w == nullptr || x == nullptr || dst == nullptr) return false;
    if (kw <= 0 || kh <= 0 || ic <= 0 || oc <= 0 || W <= 0 || H <= 0 || T <= 0) return false;
    if (stride <= 0 || pad < 0 || OW <= 0 || OH <= 0) return false;

    MpsState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_device(s)) return false;

    @autoreleasepool {
        const std::size_t nx = (std::size_t)W * H * ic * T * sizeof(float);
        const std::size_t nw = (std::size_t)kw * kh * ic * oc * (wIsF16 ? sizeof(std::uint16_t) : sizeof(float));
        const std::size_t ny = (std::size_t)OW * OH * oc * T * sizeof(float);

        id<MTLBuffer> bx = ensure_buffer(s, s.bufX, s.capX, nx);
        id<MTLBuffer> bw = ensure_buffer(s, s.bufW, s.capW, nw);
        id<MTLBuffer> by = ensure_buffer(s, s.bufY, s.capY, ny);
        if (bx == nil || bw == nil || by == nil) return false;

        std::memcpy(bx.contents, x, nx);
        std::memcpy(bw.contents, w, nw);

        MpsState::Entry* entry = graph_for(s, kw, kh, ic, oc, W, H, T, stride, pad, wIsF16);
        if (entry == nullptr) return false;
        MpsState::Entry& e = *entry;

        MPSGraphTensorData* xd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx
                                                                        shape:@[ @(T), @(ic), @(H), @(W) ]
                                                                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* wd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bw
                                                                        shape:@[ @(oc), @(ic), @(kh), @(kw) ]
                                                                     dataType:(wIsF16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32)];
        MPSGraphTensorData* yd = [[MPSGraphTensorData alloc] initWithMTLBuffer:by
                                                                        shape:@[ @(T), @(oc), @(OH), @(OW) ]
                                                                     dataType:MPSDataTypeFloat32];
        if (xd == nil || wd == nil || yd == nil) return false;

        [e.graph runWithMTLCommandQueue:s.queue
                                  feeds:@{ e.x : xd, e.w : wd }
                       targetOperations:nil
                      resultsDictionary:@{ e.y : yd }];

        std::memcpy(dst, by.contents, ny);
        return true;
    }
}

// The MTLBuffer and offset ggml-metal keeps `t` in, or false when it is not in one of the process backend's Metal
// buffers (tsm_moe.mm reads tensors the same way, through ggml-metal's own header; ggml stays unchanged).
static bool metal_buffer_of(ggml_backend_t backend, const ggml_tensor* t, ggml_metal_buffer_id& id)
{
    ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
    if (backend == nullptr || buffer == nullptr || buffer->buft == nullptr) return false;
    if (!ggml_backend_dev_supports_buft(ggml_backend_get_device(backend), buffer->buft)) return false;
    id = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), t);
    return id.metal != nullptr;
}

static MPSGraphTensorData* ndarray_data(id<MTLBuffer> buffer, std::size_t offset, MPSDataType type, NSArray<NSNumber*>* shape)
    API_AVAILABLE(macos(13.0), ios(16.0))
{
    MPSNDArrayDescriptor* desc = [MPSNDArrayDescriptor descriptorWithDataType:type shape:shape];
    if (desc == nil) return nil;
    // ggml's rows are packed; an MPSNDArray pads its rows unless asked not to (and then reads past ggml's tensor).
    desc.preferPackedRows = YES;
    MPSNDArray* array = [[MPSNDArray alloc] initWithBuffer:buffer offset:offset descriptor:desc];
    if (array == nil) return nil;
    return [[MPSGraphTensorData alloc] initWithMPSNDArray:array];
}

// tsg_mps_conv2d on the operands where ggml-metal holds them: the kernel [KW,KH,IC,OC] (F16 or F32), the activation
// [W,H,IC,T] F32 and the result [OW,OH,OC,T] F32 bound as MPSNDArrays over ggml's own buffers, so nothing is staged
// through the host (a 256-pixel tile's first-level activation is 33.5 MB each way; staging cost more than its
// convolution). The same compiled graph, so the same values as the staged path. The caller has synchronized ggml's
// queue; the run waits for its own. False when an operand is not in a Metal buffer or the OS lacks MPSNDArray
// offsets (the caller then stages).
bool tsg_mps_conv2d_tensors(ggml_backend_t backend, const ggml_tensor* kern, const ggml_tensor* act, ggml_tensor* dst,
                            int stride, int pad)
{
    if (@available(macOS 13.0, iOS 16.0, *))
    {
        if (kern == nullptr || act == nullptr || dst == nullptr) return false;
        const bool f16 = kern->type == GGML_TYPE_F16;
        const int kw = (int) kern->ne[0], kh = (int) kern->ne[1], ic = (int) kern->ne[2], oc = (int) kern->ne[3];
        const int W = (int) act->ne[0], H = (int) act->ne[1], T = (int) act->ne[3];
        const int OW = (int) dst->ne[0], OH = (int) dst->ne[1];
        ggml_metal_buffer_id kb{}, ab{}, ob{};
        if (!metal_buffer_of(backend, kern, kb) || !metal_buffer_of(backend, act, ab) || !metal_buffer_of(backend, dst, ob))
            return false;
        MpsState& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        if (!ensure_device(s)) return false;
        @autoreleasepool {
            MpsState::Entry* entry = graph_for(s, kw, kh, ic, oc, W, H, T, stride, pad, f16 ? 1 : 0);
            if (entry == nullptr) return false;
            MPSGraphTensorData* xd = ndarray_data((__bridge id<MTLBuffer>) ab.metal, ab.offs, MPSDataTypeFloat32,
                                                  @[ @(T), @(ic), @(H), @(W) ]);
            MPSGraphTensorData* wd = ndarray_data((__bridge id<MTLBuffer>) kb.metal, kb.offs,
                                                  f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32, @[ @(oc), @(ic), @(kh), @(kw) ]);
            MPSGraphTensorData* yd = ndarray_data((__bridge id<MTLBuffer>) ob.metal, ob.offs, MPSDataTypeFloat32,
                                                  @[ @(T), @(oc), @(OH), @(OW) ]);
            if (xd == nil || wd == nil || yd == nil) return false;
            [entry->graph runWithMTLCommandQueue:s.queue
                                           feeds:@{ entry->x : xd, entry->w : wd }
                                targetOperations:nil
                               resultsDictionary:@{ entry->y : yd }];
            return true;
        }
    }
    return false;
}

// tsg_mps_conv2d_tensors encoded on ggml-metal's own command queue behind the work already submitted there, and committed
// without a wait: the graph's next stretch is queued behind it (the queue and the buffers' hazard tracking order the
// two), so the device does not idle between a stretch, the host's encode of the convolution and the next stretch. The same
// compiled graph over the same operands, so the same values. tsg_mps_conv2d_queued_finish waits for the last one.
bool tsg_mps_conv2d_tensors_queued(ggml_backend_t backend, const ggml_tensor* kern, const ggml_tensor* act, ggml_tensor* dst,
                                   int stride, int pad)
{
    if (@available(macOS 13.0, iOS 16.0, *))
    {
        if (kern == nullptr || act == nullptr || dst == nullptr) return false;
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return false;
        const bool f16 = kern->type == GGML_TYPE_F16;
        const int kw = (int) kern->ne[0], kh = (int) kern->ne[1], ic = (int) kern->ne[2], oc = (int) kern->ne[3];
        const int W = (int) act->ne[0], H = (int) act->ne[1], T = (int) act->ne[3];
        const int OW = (int) dst->ne[0], OH = (int) dst->ne[1];
        ggml_metal_buffer_id kb{}, ab{}, ob{};
        if (!metal_buffer_of(backend, kern, kb) || !metal_buffer_of(backend, act, ab) || !metal_buffer_of(backend, dst, ob))
            return false;
        MpsState& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        if (!ensure_device(s)) return false;
        ggml_metal_device_t dev = static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
        if (queue == nil || queue.device != s.device) return false;
        @autoreleasepool {
            MpsState::Entry* entry = graph_for(s, kw, kh, ic, oc, W, H, T, stride, pad, f16 ? 1 : 0);
            if (entry == nullptr) return false;
            MPSGraphTensorData* xd = ndarray_data((__bridge id<MTLBuffer>) ab.metal, ab.offs, MPSDataTypeFloat32,
                                                  @[ @(T), @(ic), @(H), @(W) ]);
            MPSGraphTensorData* wd = ndarray_data((__bridge id<MTLBuffer>) kb.metal, kb.offs,
                                                  f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32, @[ @(oc), @(ic), @(kh), @(kw) ]);
            MPSGraphTensorData* yd = ndarray_data((__bridge id<MTLBuffer>) ob.metal, ob.offs, MPSDataTypeFloat32,
                                                  @[ @(T), @(oc), @(OH), @(OW) ]);
            if (xd == nil || wd == nil || yd == nil) return false;
            MPSCommandBuffer* cb = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
            [entry->graph encodeToCommandBuffer:cb
                                          feeds:@{ entry->x : xd, entry->w : wd }
                               targetOperations:nil
                              resultsDictionary:@{ entry->y : yd }
                            executionDescriptor:nil];
            [cb commit];
            s.last = cb.rootCommandBuffer;
            return true;
        }
    }
    return false;
}

// Waits for the last queued convolution; false when it failed on the device.
bool tsg_mps_conv2d_queued_finish(void)
{
    MpsState& s = state();
    id<MTLCommandBuffer> last = nil;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        last = s.last;
        s.last = nil;
    }
    if (last == nil) return true;
    [last waitUntilCompleted];
    return last.status != MTLCommandBufferStatusError;
}

// Drop every cached graph and staging buffer (called when the VAE hands back its
// device residency between generations).
void tsg_mps_conv2d_release(void)
{
    MpsState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.cache.clear();
    s.bufX = s.bufW = s.bufY = nil;
    s.capX = s.capW = s.capY = 0;
}

} // extern "C"

#endif // __APPLE__
