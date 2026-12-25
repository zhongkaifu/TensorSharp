// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// metal-prompt-bench: a prompt step's routed experts on TensorSharp's kernels (TensorSharp.GGML.Native/tsm/kernels/tsg_prompt_experts.metal,
// dispatched as tsg_metal_prompt_experts.mm does) against ggml-metal's ops for the same weights, rows and routes, without a model.
// GPU time: the union of the command buffers' GPU intervals.
//
//   metal-prompt-bench time|check GATE_FORMAT DOWN_FORMAT HIDDEN INNER EXPERTS ROWS[,ROWS...]
//
// Formats: q8_0, q4_0, q4_K, q5_K, q6_K. A layer of 8 routes a row: gate, up, SwiGLU, down, route weights, the routes' sum, in the order
// TensorSharp's decoder runtime gives ggml-metal's nodes (so that ggml-metal fuses the weights and the sum into one kernel).
// `time` runs a chain of layers, each on the rows of the one before, long enough (0.2 s) for the GPU to reach the clock it has in a
// model's step, and prints one layer's share: the median of three chains after a first one, alone on the machine. Single launches of
// a few ms run at a lower clock and flatter the kernel that waits for memory less. `check` runs one layer on normal rows and
// prints how many of the results have ggml-metal's bits.
//
// Build, from the repository root, after TensorSharp.GGML.Native has been built:
//   B=TensorSharp.GGML.Native/build; clang++ -std=c++17 -O2 -fobjc-arc -IExternalProjects/ggml/include \
//     eng/metal-prompt-bench/metal-prompt-bench.mm $B/libggml.a $B/libggml-metal.a $B/libggml-cpu.a $B/libggml-base.a \
//     -framework Metal -framework Foundation -framework Accelerate -framework MetalKit -o artifacts/metal-prompt-bench
// Run it there too: the kernels are read from TensorSharp.GGML.Native/tsm/kernels (or from the file METAL_PROMPT_KERNELS names).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

namespace
{
    constexpr int kRoutes = 8, kRepeats = 3;   // the routes a row; timed chains

    // ---- the GPU time of ggml-metal's command buffers: -[commit] of their class gets a completion handler first
    std::mutex g_mutex;
    std::vector<std::pair<double, double>> g_intervals;
    std::atomic<int> g_pending{0};
    IMP g_commit = nullptr;

    void timed_commit(id self, SEL cmd)
    {
        g_pending++;
        [(id<MTLCommandBuffer>) self addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            std::lock_guard<std::mutex> lock(g_mutex);
            g_intervals.emplace_back(cb.GPUStartTime, cb.GPUEndTime);
            g_pending--;
        }];
        ((void (*)(id, SEL)) g_commit)(self, cmd);
    }

    double gpu_ms(void (^work)())
    {
        const auto drain = [] { while (g_pending.load() > 0) usleep(50); };
        drain();
        { std::lock_guard<std::mutex> lock(g_mutex); g_intervals.clear(); }
        work();
        drain();
        std::lock_guard<std::mutex> lock(g_mutex);
        std::sort(g_intervals.begin(), g_intervals.end());
        double busy = 0, end = -1;
        for (const auto& i : g_intervals)
        {
            if (i.first > end) busy += i.second - i.first;
            else if (i.second > end) busy += i.second - end;
            end = std::max(end, i.second);
        }
        return busy * 1e3;
    }

    double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

    // How many layers of `flop` operations are chained: 0.2 s at 20 TFLOP/s.
    int chained(bool check, double flop) { return check ? 1 : std::clamp(static_cast<int>(std::ceil(4e12 / flop)), 2, 400) / 2 * 2; }

    // Three runs after a first one that compiles and faults the buffers in; one run for a check.
    double timed(bool check, void (^work)())
    {
        std::vector<double> ms;
        for (int i = 0; i <= (check ? 0 : kRepeats); i++)
        {
            const double t = gpu_ms(work);
            if (i > 0 || check) ms.push_back(t);
        }
        return median(ms);
    }

    // ---- TensorSharp's kernels
    struct Args
    {
        std::int64_t gate_expert, down_expert;
        std::int32_t H, F, T, routes, experts, gate_row, down_row, ids_ld, activation;
        float limit;
        std::int32_t again, pad;
    };

    id<MTLDevice> g_device;
    id<MTLCommandQueue> g_queue;

    // `two`: the kernels for tiles of two fragments (TSG_PE_TWO).
    id<MTLComputePipelineState> pipeline(int format, const char* name, bool two)
    {
        static std::map<int, id<MTLLibrary>> libraries;
        static std::map<std::string, id<MTLComputePipelineState>> pipelines;
        const std::string key = std::to_string(format) + name + (two ? "2" : "1");
        if (pipelines.count(key)) return pipelines[key];
        NSError* error = nil;
        if (!libraries.count(format))
        {
            const char* file = std::getenv("METAL_PROMPT_KERNELS");
            NSString* path = @(file != nullptr ? file : "TensorSharp.GGML.Native/tsm/kernels/tsg_prompt_experts.metal");
            NSString* kernels = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
            if (kernels == nil) { std::printf("no kernels at %s (run from the repository root)\n", path.UTF8String); std::exit(1); }
            NSString* source = [@"#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                                 "using namespace metal;\nusing namespace mpp::tensor_ops;\n#line 1\n" stringByAppendingString:kernels];
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion4_0;
            options.preprocessorMacros = @{ @"TSG_PE_FMT" : @(format) };
            id<MTLLibrary> library = [g_device newLibraryWithSource:source options:options error:&error];
            if (library == nil) { std::printf("format %d: %.2000s\n", format, error.localizedDescription.UTF8String); std::exit(1); }
            libraries[format] = library;
        }
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&two type:MTLDataTypeBool atIndex:0];
        id<MTLFunction> f = [libraries[format] newFunctionWithName:@(name) constantValues:constants error:&error];
        id<MTLComputePipelineState> p = f != nil ? [g_device newComputePipelineStateWithFunction:f error:&error] : nil;
        if (p == nil) { std::printf("%s: %s\n", name, error.localizedDescription.UTF8String); std::exit(1); }
        return pipelines[key] = p;
    }

    id<MTLBuffer> buffer(const void* data, std::size_t bytes)
    {
        return data != nullptr ? [g_device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]
                               : [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }

    using Buffers = std::vector<id<MTLBuffer>>;

    // One command buffer of kernel launches, those past a barrier behind those before it.
    struct Pass
    {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        void barrier() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        void set(int format, const char* name, const Args& a, const Buffers& buffers, bool two = false)
        {
            [enc setComputePipelineState:pipeline(format, name, two)];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            for (std::size_t i = 0; i < buffers.size(); i++) [enc setBuffer:buffers[i] offset:0 atIndex:i + 1];
        }
        void groups(std::int64_t count, NSUInteger threads)
        {
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        void tiled(id<MTLBuffer> grids, NSUInteger at)
        {
            [enc setThreadgroupMemoryLength:4096 atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:grids indirectBufferOffset:at threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        void run()
        {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error != nil) { std::printf("command buffer: %s\n", cb.error.localizedDescription.UTF8String); std::exit(1); }
        }
    };

    // ---- data
    ggml_type format_of(const std::string& name)
    {
        for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) if (name == ggml_type_name(t)) return t;
        std::printf("no format %s: q8_0, q4_0, q4_K, q5_K or q6_K\n", name.c_str());
        std::exit(1);
    }

    // `rows` quantized rows of K normal values, 4,096 different ones.
    std::vector<std::uint8_t> weights(ggml_type t, int K, std::int64_t rows, std::mt19937& rng)
    {
        const std::size_t row = ggml_row_size(t, K);
        const std::int64_t distinct = std::min<std::int64_t>(rows, 4096);
        std::vector<std::uint8_t> w(row * rows);
        std::normal_distribution<float> normal(0.0f, 0.02f);
        std::vector<float> values(static_cast<std::size_t>(K * distinct));
        for (float& v : values) v = normal(rng);
        ggml_quantize_chunk(t, values.data(), w.data(), 0, distinct, K, nullptr);
        for (std::size_t at = row * distinct; at < w.size(); at += row * distinct) std::memcpy(w.data() + at, w.data(), std::min<std::size_t>(row * distinct, w.size() - at));
        return w;
    }

    std::vector<float> normals(std::int64_t n, float scale, std::mt19937& rng)
    {
        std::normal_distribution<float> normal(0.0f, scale);
        std::vector<float> x(static_cast<std::size_t>(n));
        for (float& v : x) v = normal(rng);
        return x;
    }

    // Eight different experts a row, popular ones more often, the popularity drawn again every 64 rows: neighbouring rows of a text
    // share experts.
    std::vector<std::int32_t> routes(int T, int experts, std::mt19937& rng)
    {
        std::vector<std::int32_t> ids;
        std::vector<double> popularity(experts);
        std::uniform_real_distribution<double> uniform;
        for (int t = 0; t < T; t++)
        {
            if (t % 64 == 0)
            {
                std::vector<int> order(experts);
                for (int i = 0; i < experts; i++) order[i] = i;
                std::shuffle(order.begin(), order.end(), rng);
                for (int i = 0; i < experts; i++) popularity[order[i]] = 1.0 / (4.0 + i);
            }
            std::vector<double> left = popularity;
            for (int k = 0; k < kRoutes; k++)
            {
                double sum = 0;
                for (double v : left) sum += v;
                double at = uniform(rng) * sum;
                int e = 0;
                while (e < experts - 1 && (at -= left[e]) > 0) e++;
                while (left[e] == 0) e = (e + 1) % experts;
                ids.push_back(e);
                left[e] = 0;
            }
        }
        return ids;
    }

    // ---- a graph of ggml's ops on one backend
    struct Graph
    {
        ggml_backend_t backend;
        ggml_context* ctx;
        ggml_backend_buffer_t leaves = nullptr;
        ggml_gallocr_t allocator = nullptr;
        ggml_cgraph* graph = nullptr;
        explicit Graph(ggml_backend_t b) : backend(b)
        {
            ctx = ggml_init({ 16384 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr, true });
        }
        ~Graph() { ggml_gallocr_free(allocator); ggml_backend_buffer_free(leaves); ggml_free(ctx); }
        void allocate_leaves() { leaves = ggml_backend_alloc_ctx_tensors(ctx, backend); graph = ggml_new_graph_custom(ctx, 16384, false); }
        void add(ggml_tensor* node) { ggml_build_forward_expand(graph, node); }
        void build()
        {
            allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ggml_gallocr_alloc_graph(allocator, graph);
        }
        void compute() { ggml_backend_graph_compute(backend, graph); }
    };

    std::vector<int> rows_of(const char* list)
    {
        std::vector<int> rows;
        std::stringstream s(list);
        for (std::string t; std::getline(s, t, ',');) rows.push_back(std::atoi(t.c_str()));
        return rows;
    }

    void layers(ggml_backend_t metal, bool check, ggml_type gate_type, ggml_type down_type, int H, int F, int E, const std::vector<int>& row_counts, std::mt19937& rng)
    {
        const auto gate = weights(gate_type, H, std::int64_t(F) * E, rng), up = weights(gate_type, H, std::int64_t(F) * E, rng),
                   down = weights(down_type, F, std::int64_t(H) * E, rng);
        id<MTLBuffer> wg = buffer(gate.data(), gate.size()), wu = buffer(up.data(), up.size()), wd = buffer(down.data(), down.size());
        for (int T : row_counts)
        {
            const std::int64_t entries = std::int64_t(T) * kRoutes, blocks = (entries + 255) / 256;
            const double flop = 6.0 * entries * H * F;
            const int chain = chained(check, flop);
            const std::vector<float> x = normals(std::int64_t(H) * T, 4.0f, rng);
            const std::vector<std::int32_t> ids = routes(T, E, rng);
            std::vector<float> share(entries), theirs(std::int64_t(H) * T);
            std::uniform_real_distribution<float> uniform(0.0f, 0.25f);
            for (float& v : share) v = uniform(rng);
            double their_ms = 0;
            {
                Graph g(metal);
                ggml_context* c = g.ctx;
                ggml_tensor *a1 = ggml_new_tensor_3d(c, gate_type, H, F, E), *a2 = ggml_new_tensor_3d(c, gate_type, H, F, E), *a3 = ggml_new_tensor_3d(c, down_type, F, H, E),
                            *in = ggml_new_tensor_3d(c, GGML_TYPE_F32, H, 1, T), *id = ggml_new_tensor_2d(c, GGML_TYPE_I32, kRoutes, T),
                            *w = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, kRoutes, T);
                g.allocate_leaves();
                ggml_tensor* out = in;
                for (int i = 0; i < chain; i++)
                {
                    ggml_tensor* rows = ggml_reshape_3d(c, out, H, 1, T);
                    ggml_tensor* y = ggml_mul(c, ggml_mul_mat_id(c, a3, ggml_swiglu_split(c, ggml_mul_mat_id(c, a1, rows, id), ggml_mul_mat_id(c, a2, rows, id)), id), w);
                    ggml_tensor* route[kRoutes];
                    for (int k = 0; k < kRoutes; k++) g.add(route[k] = ggml_view_2d(c, y, H, T, y->nb[2], k * y->nb[1]));
                    out = route[0];
                    for (int k = 1; k < kRoutes; k++) out = ggml_add(c, out, route[k]);
                    g.add(out);
                }
                g.build();
                ggml_backend_tensor_set(a1, gate.data(), 0, gate.size());
                ggml_backend_tensor_set(a2, up.data(), 0, up.size());
                ggml_backend_tensor_set(a3, down.data(), 0, down.size());
                ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
                ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * sizeof(std::int32_t));
                ggml_backend_tensor_set(w, share.data(), 0, share.size() * sizeof(float));
                Graph* gp = &g;
                their_ms = timed(check, ^{ gp->compute(); }) / chain;
                ggml_backend_tensor_get(out, theirs.data(), 0, theirs.size() * sizeof(float));
            }
            id<MTLBuffer> in = buffer(x.data(), x.size() * sizeof(float)), h = buffer(nullptr, std::int64_t(T) * H * 2), scale = buffer(nullptr, T * 4),
                          id = buffer(ids.data(), ids.size() * sizeof(std::int32_t)), w = buffer(share.data(), share.size() * sizeof(float)),
                          counts = buffer(nullptr, blocks * E * 4), full = buffer(nullptr, (entries / 17 + 1) * 12), small = buffer(nullptr, E * 12), grids = buffer(nullptr, 72),
                          order = buffer(nullptr, entries * 4), peak = buffer(nullptr, entries * 4), inner = buffer(nullptr, entries * F * 2), products = buffer(nullptr, entries * H * 4),
                          y = buffer(nullptr, theirs.size() * sizeof(float));
            const Args a{ (std::int64_t) ggml_row_size(gate_type, H) * F, (std::int64_t) ggml_row_size(down_type, F) * H, H, F, T, kRoutes, E,
                          (std::int32_t) ggml_row_size(gate_type, H), (std::int32_t) ggml_row_size(down_type, F), kRoutes, 0, 0.0f, 0, 0 };
            Args again = a;
            again.again = 1;
            const double ms = timed(check, ^{
                Pass p;
                for (int i = 0; i < chain; i++)
                {
                    // A list of tiles: those of two fragments, then those of one, with their grids 36 bytes on.
                    const auto over = [&](const char* kernel, int format, const Args& args, Buffers buffers, int tiles, int grid, NSUInteger at) {
                        for (int list = 0; list < 2; list++)
                        {
                            buffers[tiles] = list == 0 ? full : small;
                            p.set(format, kernel, args, buffers, list == 0);
                            if (grid >= 0) [p.enc setBufferOffset:36 * list atIndex:grid + 1];
                            p.tiled(grids, 36 * list + at);
                        }
                        p.barrier();
                    };
                    p.set(0, "tsg_pe_half_rows", a, { i % 2 != 0 ? y : in, h, scale });
                    p.groups(T, 256);
                    p.set(0, "tsg_pe_count", a, { id, counts });
                    p.groups(blocks, 256);
                    p.barrier();
                    p.set(0, "tsg_pe_tiles", a, { counts, full, small, grids });
                    p.groups(1, 1024);
                    p.barrier();
                    p.set(0, "tsg_pe_sort", a, { id, counts, order, peak });
                    p.groups(blocks, 256);
                    p.barrier();
                    over("tsg_pe_gated", gate_type, a, { h, scale, wg, wu, full, order, inner, peak, grids }, 4, 8, 0);
                    over("tsg_pe_gated", gate_type, again, { h, scale, wg, wu, full, order, inner, peak, grids }, 4, 8, 24);
                    over("tsg_pe_down", down_type, a, { inner, wd, full, order, peak, products }, 2, -1, 12);
                    p.set(0, "tsg_pe_sum", a, { products, w, i % 2 != 0 ? in : y });
                    [p.enc dispatchThreads:MTLSizeMake(H / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, H / 4), 1, 1)];
                    p.barrier();
                }
                p.run();
            }) / chain;
            std::printf("%s / %s %d -> %d x %d, %4d rows: ggml-metal %7.3f ms (%4.1f TFLOP/s), TensorSharp %7.3f (%4.1f): %.2fx", ggml_type_name(gate_type),
                        ggml_type_name(down_type), H, F, E, T, their_ms, flop / their_ms / 1e9, ms, flop / ms / 1e9, their_ms / ms);
            if (check)
            {
                const float* ours = static_cast<const float*>(y.contents);
                std::size_t same = 0;
                double error = 0, mass = 0;
                for (std::size_t i = 0; i < theirs.size(); i++)
                {
                    same += ours[i] == theirs[i];
                    error += (double(ours[i]) - theirs[i]) * (double(ours[i]) - theirs[i]);
                    mass += double(theirs[i]) * theirs[i];
                }
                std::printf("; %.2f%% of the results have ggml-metal's bits, relative difference %.2g", 100.0 * same / theirs.size(), std::sqrt(error / mass));
            }
            std::printf("\n");
        }
    }
}

int main(int argc, char** argv)
{
    @autoreleasepool
    {
        const std::string what = argc == 8 ? argv[1] : "";
        if (what != "check" && what != "time")
        {
            std::printf("metal-prompt-bench time|check GATE_FORMAT DOWN_FORMAT HIDDEN INNER EXPERTS ROWS[,ROWS...]\n");
            return 2;
        }
        ggml_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
        g_device = MTLCreateSystemDefaultDevice();
        g_queue = [g_device newCommandQueue];
        Method commit = class_getInstanceMethod(object_getClass([g_queue commandBuffer]), @selector(commit));
        g_commit = method_setImplementation(commit, (IMP) timed_commit);
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::mt19937 rng(3);
        ggml_backend_t metal = ggml_backend_metal_init();
        layers(metal, what == "check", format_of(argv[2]), format_of(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]), rows_of(argv[7]), rng);
        ggml_backend_free(metal);
    }
    return 0;
}
